//! Bank-scoped knowledge document storage. Publication is atomic and fenced by the
//! document's content hash and immutable source key, independent of provider I/O.
use std::collections::BTreeMap;

use hs_core::{Error, Result, WorkerClaim};
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::{FromRow, Postgres, QueryBuilder};

use crate::{PgStore, PgTx, Schema, db, http_reads::BrowseTimestamp, tags::TagFilter};

#[derive(Clone, Debug, Serialize, FromRow)]
pub struct KnowledgeDocument {
    pub document_id: String,
    pub filename: Option<String>,
    pub content_type: String,
    pub media_type: String,
    pub size_bytes: i64,
    #[serde(skip)]
    pub storage_key: Option<String>,
    #[serde(skip)]
    pub content_hash: String,
    pub status: String,
    pub error: Option<String>,
    pub passage_count: i32,
    pub tags: Vec<String>,
    pub created_at: BrowseTimestamp,
    pub updated_at: BrowseTimestamp,
    pub source_document_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, FromRow)]
pub struct KnowledgePassage {
    #[sqlx(rename = "idx")]
    pub index: i32,
    pub text: Option<String>,
    pub page: Option<i32>,
    pub start_ms: Option<i32>,
    pub end_ms: Option<i32>,
    #[serde(skip)]
    pub media_key: Option<String>,
}

#[derive(Debug)]
pub struct PassageWrite {
    pub passage: KnowledgePassage,
    pub modality: String,
    pub embedding: Vec<f32>,
    pub tokens: usize,
    pub asset: Option<Vec<u8>>,
    pub extra_vectors: Vec<(String, i32, Vec<f32>)>,
}

#[derive(FromRow)]
struct PreviousSource {
    document_id: String,
    storage_key: Option<String>,
    content_hash: String,
    status: String,
    tags: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KnowledgeSource {
    pub document_id: String,
    pub filename: String,
    pub content_type: String,
    pub media_type: String,
    pub size_bytes: i64,
    pub storage_key: String,
    pub content_hash: String,
    pub tags: Vec<String>,
}

#[derive(Debug, Serialize, FromRow)]
pub struct KnowledgeBankStats {
    pub bank_id: String,
    pub created_at: BrowseTimestamp,
    pub document_count: i64,
    pub passage_count: i64,
    pub ready_count: i64,
    pub pending_count: i64,
    pub failed_count: i64,
    pub last_document_at: Option<BrowseTimestamp>,
    #[sqlx(json)]
    pub documents_by_media_type: BTreeMap<String, i64>,
}

#[derive(Clone, Debug, FromRow)]
pub struct KnowledgeCandidate {
    pub document_id: String,
    pub filename: Option<String>,
    pub media_type: String,
    pub tags: Vec<String>,
    pub idx: i32,
    pub text: Option<String>,
    pub page: Option<i32>,
    pub start_ms: Option<i32>,
    pub end_ms: Option<i32>,
    pub media_key: Option<String>,
    pub vector_score: f64,
    pub keyword_score: f64,
    pub primary_score: f64,
    #[sqlx(json)]
    pub role_scores: BTreeMap<String, f64>,
    pub document_score: f64,
    pub ranking_score: f64,
    #[sqlx(json)]
    pub keyword_terms: BTreeMap<String, f64>,
}

const DOC_COLUMNS: &str = "document_id,filename,content_type,media_type,size_bytes,storage_key,content_hash,status,error,passage_count,tags,created_at,updated_at,source_document_id";
const PASSAGE_COLUMNS: &str = "idx,text,page,start_ms,end_ms,media_key";

fn stats_query(s: &Schema<'_>) -> String {
    let banks = s.qualify("banks");
    let docs = s.qualify("kb_documents");
    format!("SELECT b.bank_id,b.created_at, statistics.*, COALESCE((SELECT jsonb_object_agg(media_type,n) FROM (SELECT media_type,count(*) n FROM {docs} WHERE bank_id=b.bank_id GROUP BY media_type) media), '{{}}'::jsonb) AS documents_by_media_type
        FROM {banks} b CROSS JOIN LATERAL (SELECT count(*) AS document_count,COALESCE(sum(passage_count),0)::bigint AS passage_count,
        count(*) FILTER(WHERE status='ready') AS ready_count,count(*) FILTER(WHERE status IN ('pending','processing')) AS pending_count,
        count(*) FILTER(WHERE status='failed') AS failed_count,max(updated_at) AS last_document_at FROM {docs} WHERE bank_id=b.bank_id) statistics WHERE b.kind='knowledge'")
}

// Publication owns all vectors. Move each into pgvector while keeping borrowed
// passage fields alive until SQLx has encoded the batch.
async fn write_passages(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    document: &str,
    passages: &mut [PassageWrite],
) -> Result<()> {
    let table_pass = s.qualify("kb_passages");
    let mut remaining = passages;
    while !remaining.is_empty() {
        let count = crate::files::payload_batch_len(remaining, |item| {
            item.passage
                .text
                .as_ref()
                .map_or(0, String::len)
                .saturating_add(item.embedding.len().saturating_mul(size_of::<f32>()))
        });
        let (batch, rest) = remaining.split_at_mut(count);
        remaining = rest;
        let mut insert = QueryBuilder::new(format!(
            "INSERT INTO {table_pass}(bank_id,document_id,idx,modality,text,page,start_ms,end_ms,media_key,embedding,search_vector) "
        ));
        // The search column and stored passage share one text parameter.
        insert
            .push("SELECT ")
            .push_bind(bank)
            .push(",")
            .push_bind(document)
            .push(",p.*,to_tsvector('simple',coalesce(p.text,'')) FROM (");
        insert.push_values(batch, |mut row, value| {
            let p = &value.passage;
            row.push_bind(p.index)
                .push_bind(&value.modality)
                .push_bind(&p.text)
                .push_bind(p.page)
                .push_bind(p.start_ms)
                .push_bind(p.end_ms)
                .push_bind(&p.media_key)
                .push_bind(Vector::from(std::mem::take(&mut value.embedding)));
        });
        insert.push(") AS p(idx,modality,text,page,start_ms,end_ms,media_key,embedding)");
        insert.build().execute(&mut **tx).await.map_err(db)?;
    }
    Ok(())
}
async fn write_extra_vectors(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    document: &str,
    passages: &mut [PassageWrite],
) -> Result<()> {
    let vector_table = s.qualify("kb_passage_vectors");
    let mut vectors = passages.iter_mut().flat_map(|item| {
        let index = item.passage.index;
        item.extra_vectors
            .drain(..)
            .map(move |(role, n, embedding)| (index, role, n, embedding))
    });
    let mut batch = Vec::with_capacity(128);
    loop {
        batch.extend(vectors.by_ref().take(128));
        if batch.is_empty() {
            break;
        }
        let mut query = QueryBuilder::new(format!(
            "INSERT INTO {vector_table}(bank_id,document_id,idx,role,n,embedding) "
        ));
        query.push_values(batch.drain(..), |mut row, (idx, role, n, embedding)| {
            row.push_bind(bank)
                .push_bind(document)
                .push_bind(idx)
                .push_bind(role)
                .push_bind(n)
                .push_bind(Vector::from(embedding));
        });
        query.build().execute(&mut **tx).await.map_err(db)?;
    }
    Ok(())
}

impl PgStore {
    /// Create a knowledge bank in the same name namespace as memory banks.
    /// # Errors
    /// Rejects aliases and memory bank collisions.
    pub async fn create_knowledge_bank(&self, s: &Schema<'_>, bank: &str) -> Result<()> {
        crate::banks::validate_new_bank_id(bank)?;
        crate::bank_commit!(self, s,bank,async |tx| {
            sqlx::query("SELECT pg_advisory_xact_lock(hashtext($1),hashtext($2))").bind(s.as_str()).bind(bank).execute(&mut **tx).await.map_err(db)?;
            let (banks,aliases)=(s.qualify("banks"),s.qualify("bank_aliases"));
            let alias:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {aliases} WHERE alias=$1)"))).bind(bank).fetch_one(&mut **tx).await.map_err(db)?;
            if alias { return Err(Error::Conflict(format!("'{bank}' is an alias"))); }
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {banks}(bank_id,name,kind) VALUES($1,$1,'knowledge') ON CONFLICT(bank_id) DO NOTHING"))).bind(bank).execute(&mut **tx).await.map_err(db)?;
            let kind:String=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT kind FROM {banks} WHERE bank_id=$1"))).bind(bank).fetch_one(&mut **tx).await.map_err(db)?;
            if kind!="knowledge" { return Err(Error::Conflict(format!("'{bank}' is already a memory bank"))); }
            Ok(())
        }).await
    }

    /// Read statistics for one knowledge bank.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_bank_stats(
        &self,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Option<KnowledgeBankStats>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "{} AND b.bank_id=$1",
            stats_query(s)
        )))
        .bind(bank)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)
    }
    /// List matching bank IDs for authorization before reading statistics.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_bank_ids(
        &self,
        s: &Schema<'_>,
        q: Option<&str>,
        allowed: Option<&[String]>,
    ) -> Result<Vec<String>> {
        let banks = s.qualify("banks");
        let mut conn = self.acquire().await?;
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT bank_id FROM {banks} WHERE kind='knowledge' AND ($1::text IS NULL OR strpos(lower(bank_id),lower($1))>0) AND ($2::text[] IS NULL OR bank_id=ANY($2)) ORDER BY bank_id")))
            .bind(q)
            .bind(allowed)
            .fetch_all(&mut *conn)
            .await
            .map_err(db)
    }
    /// Page knowledge banks independently of memory banks.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_banks(
        &self,
        s: &Schema<'_>,
        q: Option<&str>,
        limit: i64,
        offset: i64,
        allowed: Option<&[String]>,
    ) -> Result<(Vec<KnowledgeBankStats>, i64)> {
        let mut conn = self.acquire().await?;
        let banks = s.qualify("banks");
        let total=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {banks} WHERE kind='knowledge' AND ($1::text IS NULL OR strpos(lower(bank_id),lower($1))>0) AND ($2::text[] IS NULL OR bank_id=ANY($2))"))).bind(q).bind(allowed).fetch_one(&mut *conn).await.map_err(db)?;
        let rows=sqlx::query_as(sqlx::AssertSqlSafe(format!("{} AND ($1::text IS NULL OR strpos(lower(b.bank_id),lower($1))>0) AND ($4::text[] IS NULL OR b.bank_id=ANY($4)) ORDER BY b.bank_id LIMIT $2 OFFSET $3",stats_query(s)))).bind(q).bind(limit).bind(offset).bind(allowed).fetch_all(&mut *conn).await.map_err(db)?;
        Ok((rows, total))
    }
    /// Read a knowledge bank's raw override configuration.
    /// # Errors
    /// Returns missing bank or database errors.
    pub async fn knowledge_config(&self, s: &Schema<'_>, bank: &str) -> Result<Value> {
        let mut conn = self.acquire().await?;
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT config FROM {} WHERE bank_id=$1 AND kind='knowledge'",
            s.qualify("banks")
        )))
        .bind(bank)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .ok_or_else(|| Error::NotFound(format!("Knowledge bank '{bank}' not found")))
    }
    /// Compare-and-swap ingest config, preserving non-knowledge fields.
    /// # Errors
    /// Propagates database errors.
    pub async fn replace_knowledge_config(
        &self,
        s: &Schema<'_>,
        bank: &str,
        old: &Value,
        new: &Value,
    ) -> Result<bool> {
        crate::bank_commit!(self, s,bank,async |tx| {
            Ok(sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET config=$3,updated_at=now() WHERE bank_id=$1 AND kind='knowledge' AND config=$2",s.qualify("banks")))).bind(bank).bind(old).bind(new).execute(&mut **tx).await.map_err(db)?.rows_affected()!=0)
        }).await
    }
    /// Read an individual knowledge document.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<KnowledgeDocument>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {DOC_COLUMNS} FROM {} WHERE bank_id=$1 AND document_id=$2",
            s.qualify("kb_documents")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)
    }
    /// Look up one authorized document's media key without loading text or other passages.
    /// # Errors
    /// Propagates storage failures.
    pub async fn passage_media_key(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        index: i32,
    ) -> Result<Option<String>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT media_key FROM {} WHERE bank_id=$1 AND document_id=$2 AND idx=$3 AND media_key IS NOT NULL",s.qualify("kb_passages"))))
            .bind(bank).bind(id).bind(index).fetch_optional(&mut *self.acquire().await?).await.map_err(db)
    }

    /// Read passages in source order.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_passages(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Vec<KnowledgePassage>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {PASSAGE_COLUMNS} FROM {} WHERE bank_id=$1 AND document_id=$2 ORDER BY idx",
            s.qualify("kb_passages")
        )))
        .bind(bank)
        .bind(id)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)
    }
    /// Page knowledge documents with status and media filters.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &KnowledgeListFilter<'_>,
        limit: i64,
        offset: i64,
    ) -> Result<(Vec<KnowledgeDocument>, i64)> {
        let mut conn = self.acquire().await?;
        let mut count = QueryBuilder::new(format!(
            "SELECT count(*) FROM {} d WHERE d.bank_id=",
            s.qualify("kb_documents")
        ));
        count.push_bind(bank);
        filter.push(&mut count)?;
        let total = count
            .build_query_scalar()
            .fetch_one(&mut *conn)
            .await
            .map_err(db)?;
        let mut query = QueryBuilder::new(format!(
            "SELECT {DOC_COLUMNS} FROM {} d WHERE d.bank_id=",
            s.qualify("kb_documents")
        ));
        query.push_bind(bank);
        filter.push(&mut query)?;
        query
            .push(" ORDER BY updated_at DESC,document_id LIMIT ")
            .push_bind(limit)
            .push(" OFFSET ")
            .push_bind(offset);
        let docs = query
            .build_query_as()
            .fetch_all(&mut *conn)
            .await
            .map_err(db)?;
        Ok((docs, total))
    }
    /// Register sources in a single metadata read and upsert under the commit lock.
    /// Returns changed flags and replaced storage keys in request order.
    /// # Errors
    /// Rejects stale authorization, missing banks, or database errors.
    pub async fn register_knowledge_sources_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        sources: &[&KnowledgeSource],
        ctx: &hs_core::RequestContext,
    ) -> Result<Vec<(bool, Option<String>)>> {
        let table = s.qualify("kb_documents");
        let existing: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND kind='knowledge')",
            s.qualify("banks")
        )))
        .bind(bank)
        .fetch_one(&mut **tx)
        .await
        .map_err(db)?;
        if !existing {
            return Err(Error::NotFound(format!(
                "Knowledge bank '{bank}' not found"
            )));
        }
        let ids: Vec<_> = sources
            .iter()
            .map(|source| source.document_id.as_str())
            .collect();
        let prior:Vec<PreviousSource>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT document_id,storage_key,content_hash,status,tags FROM {table} WHERE bank_id=$1 AND document_id=ANY($2)"))).bind(bank).bind(&ids).fetch_all(&mut **tx).await.map_err(db)?;
        let prior: std::collections::HashMap<_, _> = prior
            .into_iter()
            .map(|row| (row.document_id.clone(), row))
            .collect();
        let mut changed = Vec::with_capacity(sources.len());
        let mut result = Vec::with_capacity(sources.len());
        for source in sources {
            hs_core::scopes::check_write_tags(ctx, &source.tags)?;
            if let Some(previous) = prior.get(&source.document_id) {
                let tags = &previous.tags;
                if !TagFilter::matches_groups(&ctx.tag_scope, Some(tags)) {
                    return Err(Error::NotFound("Knowledge document not found".into()));
                }
                hs_core::scopes::check_write_tags(ctx, tags)?;
                if previous.content_hash == source.content_hash && previous.status == "ready" {
                    result.push((false, None));
                    continue;
                }
                result.push((true, previous.storage_key.clone()));
            } else {
                result.push((true, None));
            }
            changed.push(*source);
        }
        if !changed.is_empty() {
            let mut upsert = QueryBuilder::new(format!(
                "INSERT INTO {table}(bank_id,document_id,filename,content_type,media_type,size_bytes,storage_key,content_hash,tags,status) "
            ));
            upsert.push_values(changed, |mut row, source| {
                row.push_bind(bank)
                    .push_bind(&source.document_id)
                    .push_bind(&source.filename)
                    .push_bind(&source.content_type)
                    .push_bind(&source.media_type)
                    .push_bind(source.size_bytes)
                    .push_bind(&source.storage_key)
                    .push_bind(&source.content_hash)
                    .push_bind(&source.tags)
                    .push("'pending'");
            });
            upsert.push(" ON CONFLICT(bank_id,document_id) DO UPDATE SET filename=EXCLUDED.filename,content_type=EXCLUDED.content_type,media_type=EXCLUDED.media_type,size_bytes=EXCLUDED.size_bytes,storage_key=EXCLUDED.storage_key,content_hash=EXCLUDED.content_hash,tags=EXCLUDED.tags,status='pending',error=NULL,updated_at=now()");
            upsert.build().execute(&mut **tx).await.map_err(db)?;
        }
        Ok(result)
    }

    /// Read metadata for preflight authorization without loading passage bodies.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_sources(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[&str],
    ) -> Result<Vec<(String, Vec<String>)>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT document_id,tags FROM {} WHERE bank_id=$1 AND document_id=ANY($2)",
            s.qualify("kb_documents")
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)
    }
    /// Remove replaced native originals in the same transaction as metadata publication.
    /// # Errors
    /// Propagates database errors.
    pub async fn retire_knowledge_files_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        keys: &[String],
    ) -> Result<()> {
        if !keys.is_empty() {
            for key in keys {
                crate::validate_scoped_file_key(s, bank, key)?;
            }
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE storage_key=ANY($1)",
                s.qualify("file_storage")
            )))
            .bind(keys)
            .execute(&mut **tx)
            .await
            .map_err(db)?;
            Self::queue_cloud_cleanup_in(tx, s, bank, keys).await?;
        }
        Ok(())
    }
    /// Publish a precisely identified source atomically, leaving its former passages visible until commit.
    /// # Errors
    /// Rejects a stale worker claim or database errors.
    pub async fn publish_knowledge_source(
        &self,
        s: &Schema<'_>,
        bank: &str,
        source: &KnowledgeSource,
        mut passages: Vec<PassageWrite>,
        claim: Option<&WorkerClaim>,
    ) -> Result<(bool, Vec<String>)> {
        crate::bank_commit!(self, s,bank,async |tx| {
            Self::require_worker_claim_in(tx,s,bank,claim).await?;
            let table=s.qualify("kb_documents");
            let current:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {table} WHERE bank_id=$1 AND document_id=$2 AND content_hash=$3 AND storage_key=$4)"))).bind(bank).bind(&source.document_id).bind(&source.content_hash).bind(&source.storage_key).fetch_one(&mut **tx).await.map_err(db)?;
            if !current { return Ok((false,Vec::new())); }
            let retired:Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT DISTINCT media_key FROM {} WHERE bank_id=$1 AND document_id=$2 AND media_key IS NOT NULL",s.qualify("kb_passages")))).bind(bank).bind(&source.document_id).fetch_all(&mut **tx).await.map_err(db)?;
            let files:Vec<_>=passages.iter().filter_map(|p|Some((p.passage.media_key.as_deref()?,p.asset.as_deref()?))).collect();
            Self::put_files_in(tx,s,&files).await?;
            let delete = std::time::Instant::now();
            for name in ["kb_passages","kb_staged_passages"] {
                sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE bank_id=$1 AND document_id=$2",s.qualify(name)))).bind(bank).bind(&source.document_id).execute(&mut **tx).await.map_err(db)?;
            }
            hs_core::telemetry::OperationTrace::phase("publish.delete",delete.elapsed().as_secs_f64());
            let primary = std::time::Instant::now();
            write_passages(tx,s,bank,&source.document_id,&mut passages).await?;
            hs_core::telemetry::OperationTrace::phase("publish.primary",primary.elapsed().as_secs_f64());
            let extra = std::time::Instant::now();
            write_extra_vectors(tx,s,bank,&source.document_id,&mut passages).await?;
            hs_core::telemetry::OperationTrace::phase("publish.extra",extra.elapsed().as_secs_f64());
            if !retired.is_empty(){
                sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE storage_key=ANY($1)",s.qualify("file_storage")))).bind(&retired).execute(&mut **tx).await.map_err(db)?;
            }
            Self::queue_cloud_cleanup_in(tx,s,bank,&retired).await?;
            let tokens:i64=passages.iter().map(|row|i64::try_from(row.tokens).unwrap_or(i64::MAX)).fold(0,i64::saturating_add);
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='ready',error=NULL,passage_count=$3,content_tokens=$4,updated_at=now() WHERE bank_id=$1 AND document_id=$2"))).bind(bank).bind(&source.document_id).bind(i32::try_from(passages.len()).map_err(anyhow::Error::from)?).bind(tokens).execute(&mut **tx).await.map_err(db)?;
            Ok((true,retired))
        }).await
    }
    /// Persist a terminal failure without affecting a newer source.
    /// # Errors
    /// Rejects stale worker claims or database errors.
    pub async fn fail_knowledge_source(
        &self,
        s: &Schema<'_>,
        bank: &str,
        source: &KnowledgeSource,
        message: &str,
        claim: Option<&WorkerClaim>,
    ) -> Result<bool> {
        crate::bank_commit!(self, s,bank,async |tx| {
            Self::require_worker_claim_in(tx,s,bank,claim).await?;
            let table=s.qualify("kb_documents");
            let changed=sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='failed',error=$5,storage_key=NULL,updated_at=now() WHERE bank_id=$1 AND document_id=$2 AND content_hash=$3 AND storage_key=$4"))).bind(bank).bind(&source.document_id).bind(&source.content_hash).bind(&source.storage_key).bind(message).execute(&mut **tx).await.map_err(db)?.rows_affected()!=0;
            if changed {
                sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE storage_key=$1",s.qualify("file_storage")))).bind(&source.storage_key).execute(&mut **tx).await.map_err(db)?;
                Self::queue_cloud_cleanup_in(tx,s,bank,std::slice::from_ref(&source.storage_key)).await?;
            }
            Ok(changed)
        }).await
    }
    /// Delete a source and its passages, returning the keys of removed media.
    /// # Errors
    /// Propagates database errors.
    pub async fn delete_knowledge_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ctx: &hs_core::RequestContext,
    ) -> Result<Option<Vec<String>>> {
        crate::bank_commit!(self, s,bank,async |tx| {
            let current:Option<Vec<String>>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT tags FROM {} WHERE bank_id=$1 AND document_id=$2",s.qualify("kb_documents")))).bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
            let Some(tags)=current else{return Ok(None);};
            if !TagFilter::matches_groups(&ctx.tag_scope,Some(&tags)){return Ok(None);}
            hs_core::scopes::check_write_tags(ctx,&tags)?;
            let mut keys:Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT DISTINCT media_key FROM {} WHERE bank_id=$1 AND document_id=$2 AND media_key IS NOT NULL",s.qualify("kb_passages")))).bind(bank).bind(id).fetch_all(&mut **tx).await.map_err(db)?;
            let deleted:Option<Option<String>>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE bank_id=$1 AND document_id=$2 RETURNING storage_key",s.qualify("kb_documents")))).bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
            let Some(key)=deleted else{return Ok(None);};
            keys.extend(key);
            if !keys.is_empty(){sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE storage_key=ANY($1)",s.qualify("file_storage")))).bind(&keys).execute(&mut **tx).await.map_err(db)?;}
            Self::queue_cloud_cleanup_in(tx,s,bank,&keys).await?;
            Ok(Some(keys))
        }).await
    }
    /// Delete a knowledge bank and all native files under its scoped prefix.
    /// # Errors
    /// Returns missing bank or database errors.
    pub async fn delete_knowledge_bank(&self, s: &Schema<'_>, bank: &str) -> Result<Vec<String>> {
        crate::bank_commit!(self, s,bank,async |tx| {
            let docs=s.qualify("kb_documents");let passages=s.qualify("kb_passages");
            let keys:Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT storage_key FROM {docs} WHERE bank_id=$1 AND storage_key IS NOT NULL UNION SELECT media_key FROM {passages} WHERE bank_id=$1 AND media_key IS NOT NULL"))).bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
            let result=sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE bank_id=$1 AND kind='knowledge'",s.qualify("banks")))).bind(bank).execute(&mut **tx).await.map_err(db)?;
            if result.rows_affected()==0 {return Err(Error::NotFound(format!("Knowledge bank '{bank}' not found")));}
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE bank_id=$1",s.qualify("llm_requests")))).bind(bank).execute(&mut **tx).await.map_err(db)?;
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE starts_with(storage_key,$1)",s.qualify("file_storage")))).bind(crate::file_key_prefix(s,bank)).execute(&mut **tx).await.map_err(db)?;
            Self::queue_cloud_cleanup_in(tx,s,bank,&keys).await?;
            Ok(keys)
        }).await
    }
    /// Rank vector and lexical matches using one bounded candidate projection.
    /// # Errors
    /// Rejects invalid tag predicates and propagates database errors.
    pub async fn knowledge_candidates(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &KnowledgeSearchFilter<'_>,
        rank: &KnowledgeRankQuery<'_>,
    ) -> Result<Vec<KnowledgeCandidate>> {
        let KnowledgeRankQuery {
            embedding,
            terms,
            weight,
            text_weight,
            limit,
            trace,
        } = *rank;
        let mut conn = self.acquire().await?;
        let docs = s.qualify("kb_documents");
        let passages = s.qualify("kb_passages");
        let extra = s.qualify("kb_passage_vectors");
        let mut q = QueryBuilder::new("WITH input AS (SELECT ");
        q.push_bind(Vector::from(embedding.to_vec()))
            .push("::vector AS query,")
            .push_bind(i32::try_from(embedding.len()).map_err(anyhow::Error::from)?)
            .push("::int AS dims,")
            .push_bind(bank)
            .push("::text AS bank,")
            .push_bind(terms)
            .push("::text[] AS words,")
            .push_bind(weight)
            .push("::float8 AS keyword_weight,")
            .push_bind(text_weight)
            .push("::float8 AS text_weight,")
            .push_bind(trace)
            .push("::bool AS trace), ");
        // Group auxiliary vectors by scoped passage once instead of probing the
        // same bank-wide vector table from every candidate row.
        q.push(format!("scoped AS MATERIALIZED (SELECT p.document_id,p.idx,p.embedding,p.search_vector,p.text IS NOT NULL AS has_text FROM {passages} p JOIN {docs} d USING(bank_id,document_id) CROSS JOIN input WHERE p.bank_id=input.bank"));
        filter.tags.push_sql(&mut q, "d.tags::varchar[]")?;
        if let Some(ids) = filter.document_ids.filter(|ids| !ids.is_empty()) {
            q.push(" AND d.document_id=ANY(").push_bind(ids).push(")");
        }
        if let Some(types) = filter.media_types.filter(|types| !types.is_empty()) {
            q.push(" AND d.media_type=ANY(").push_bind(types).push(")");
        }
        q.push(format!("), role_best AS (
                SELECT v.document_id,v.idx,v.role,max(NULLIF(1-(v.embedding <=> i.query),'NaN'::float8)) AS value
                FROM {extra} v JOIN scoped p USING(document_id,idx) CROSS JOIN input i
                WHERE v.bank_id=i.bank AND vector_dims(v.embedding)=i.dims
                GROUP BY v.document_id,v.idx,v.role
            ), roles AS (
                SELECT document_id,idx,max(value) FILTER (WHERE role='band') AS band,
                    max(value) FILTER (WHERE role IN ('unit','page_text','sentence')) AS text_score,
                    max(value) FILTER (WHERE role='window') AS window_score
                FROM role_best GROUP BY document_id,idx
            ), counts AS (SELECT count(*)::float8 AS n FROM scoped),
            freq AS (
                SELECT term,count(*)::float8 AS df FROM scoped p CROSS JOIN input i CROSS JOIN LATERAL unnest(i.words) term
                WHERE p.search_vector @@ to_tsquery('simple',quote_literal(term))
                GROUP BY term
            ), idf AS (
                SELECT term,ln(1+(greatest(n-df,0)+0.5)/(df+0.5)) AS value FROM freq CROSS JOIN counts
            ), terms AS (
                SELECT term,value FROM idf WHERE value>=least(0.5*(SELECT max(value) FROM idf),2.0)
            ), base AS (
                SELECT p.document_id,p.idx,p.has_text,COALESCE(CASE WHEN vector_dims(p.embedding)=i.dims THEN NULLIF(1-(p.embedding <=> i.query),'NaN'::float8) END,0) AS primary_score,
                    roles.band,roles.text_score,roles.window_score,
                    coalesce((SELECT sum(value) FROM terms WHERE p.search_vector @@ to_tsquery('simple',quote_literal(term))),0)::float8 AS keyword_score
                FROM scoped p CROSS JOIN input i LEFT JOIN roles USING(document_id,idx)
            ), sides AS (
                SELECT base.*, CASE WHEN band IS NOT NULL THEN (primary_score+band)/2 ELSE primary_score END AS image_score
                FROM base
            ), scored AS (
                SELECT sides.*,CASE WHEN window_score IS NOT NULL THEN greatest(primary_score,window_score)
                    WHEN text_score IS NULL THEN image_score ELSE (1-i.text_weight)*image_score+i.text_weight*text_score END AS vector_score
                FROM sides CROSS JOIN input i
            ), prior AS (
                SELECT scored.*,(vector_score+max(vector_score) OVER(PARTITION BY document_id))/2 AS document_score FROM scored
            ), scaled AS (
                SELECT prior.*,max(keyword_score) OVER() AS max_key,min(keyword_score) OVER() AS min_key,
                       max(document_score) OVER() AS max_doc,min(document_score) OVER() AS min_doc FROM prior
            ), normalized AS (
                SELECT scaled.*,coalesce((document_score-min_doc)/nullif(max_doc-min_doc,0),1) AS dense,
                       coalesce((keyword_score-min_key)/nullif(max_key-min_key,0),1) AS lexical FROM scaled
            ), ranked AS (
                SELECT normalized.*,CASE WHEN i.keyword_weight<=0 OR max_key<=0 THEN document_score WHEN has_text THEN (1-i.keyword_weight)*dense+i.keyword_weight*lexical ELSE dense END AS ranking_score
                FROM normalized CROSS JOIN input i ORDER BY ranking_score DESC,document_id,idx LIMIT "));
        q.push_bind(limit);
        q.push(format!("), ranked_roles AS (
            SELECT v.document_id,v.idx,jsonb_object_agg(v.role,v.value) AS scores FROM role_best v JOIN ranked r USING(document_id,idx) WHERE v.value IS NOT NULL GROUP BY v.document_id,v.idx
        ) SELECT r.document_id,d.filename,d.media_type,d.tags,r.idx,p.text,p.page,p.start_ms,p.end_ms,p.media_key,r.vector_score,r.keyword_score,r.primary_score,coalesce(rr.scores,'{{}}'::jsonb) AS role_scores,r.document_score,r.ranking_score,
            CASE WHEN i.trace THEN coalesce((SELECT jsonb_object_agg(term,value) FROM terms),'{{}}'::jsonb) ELSE '{{}}'::jsonb END AS keyword_terms
            FROM ranked r CROSS JOIN input i JOIN {passages} p ON p.bank_id=i.bank AND p.document_id=r.document_id AND p.idx=r.idx
            JOIN {docs} d ON d.bank_id=i.bank AND d.document_id=r.document_id LEFT JOIN ranked_roles rr ON rr.document_id=r.document_id AND rr.idx=r.idx ORDER BY r.ranking_score DESC,r.document_id,r.idx"));
        q.build_query_as().fetch_all(&mut *conn).await.map_err(db)
    }
    /// Read the requested candidate windows in one query.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_windows(
        &self,
        s: &Schema<'_>,
        bank: &str,
        documents: &[String],
        indices: &[i32],
    ) -> Result<Vec<(String, i32, String)>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT DISTINCT p.document_id,p.idx,coalesce(p.text,'') AS text FROM {} p JOIN unnest($2::text[],$3::int[]) keys(document_id,idx) ON p.document_id=keys.document_id AND p.idx BETWEEN keys.idx-1 AND keys.idx+1 WHERE p.bank_id=$1 ORDER BY p.document_id,p.idx",s.qualify("kb_passages")))).bind(bank).bind(documents).bind(indices).fetch_all(&mut *conn).await.map_err(db)
    }
    /// List document tag counts.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_tags(
        &self,
        s: &Schema<'_>,
        bank: &str,
        pattern: Option<&str>,
        limit: i64,
        offset: i64,
    ) -> Result<(Vec<(String, i64)>, i64)> {
        let mut conn = self.acquire().await?;
        let docs = s.qualify("kb_documents");
        let pattern = pattern.map(crate::tags::tag_pattern);
        let base = format!(
            "SELECT tag,count(*)::bigint AS count FROM {docs} d CROSS JOIN LATERAL (SELECT DISTINCT unnest(d.tags) AS tag) t WHERE bank_id=$1 AND ($2::text IS NULL OR tag ILIKE $2) GROUP BY tag"
        );
        let total = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT count(*) FROM ({base}) t"
        )))
        .bind(bank)
        .bind(&pattern)
        .fetch_one(&mut *conn)
        .await
        .map_err(db)?;
        let rows = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "{base} ORDER BY count DESC,tag LIMIT $3 OFFSET $4"
        )))
        .bind(bank)
        .bind(&pattern)
        .bind(limit)
        .bind(offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok((rows, total))
    }
    /// Count knowledge documents and their current passages in date buckets.
    /// # Errors
    /// Propagates database errors.
    pub async fn knowledge_timeseries(
        &self,
        s: &Schema<'_>,
        bank: &str,
        days: i32,
        trunc: &str,
        media: Option<&str>,
    ) -> Result<Vec<(BrowseTimestamp, i64, i64)>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT date_trunc($3,created_at) AS time,count(*)::bigint,coalesce(sum(passage_count),0)::bigint FROM {} WHERE bank_id=$1 AND created_at >= now()-make_interval(days=>$2) AND ($4::text IS NULL OR media_type=$4) GROUP BY time ORDER BY time",s.qualify("kb_documents")))).bind(bank).bind(days).bind(trunc).bind(media).fetch_all(&mut *conn).await.map_err(db)
    }
}

pub struct KnowledgeListFilter<'a> {
    pub status: Option<&'a str>,
    pub media_type: Option<&'a str>,
    pub query: Option<&'a str>,
    pub tags: TagFilter,
}
impl KnowledgeListFilter<'_> {
    fn push(&self, q: &mut QueryBuilder<Postgres>) -> Result<()> {
        if let Some(status) = self.status {
            q.push(" AND d.status=").push_bind(status);
        }
        if let Some(media) = self.media_type {
            q.push(" AND d.media_type=").push_bind(media);
        }
        if let Some(text) = self.query {
            q.push(" AND (strpos(lower(d.document_id),lower(")
                .push_bind(text)
                .push("))>0 OR strpos(lower(coalesce(d.filename,'')),lower(")
                .push_bind(text)
                .push("))>0)");
        }
        self.tags.push_sql(q, "d.tags::varchar[]")
    }
}
pub struct KnowledgeRankQuery<'a> {
    pub embedding: &'a [f32],
    pub terms: &'a [String],
    pub weight: f64,
    pub text_weight: f64,
    pub limit: i64,
    pub trace: bool,
}
pub struct KnowledgeSearchFilter<'a> {
    pub tags: TagFilter,
    pub document_ids: Option<&'a [String]>,
    pub media_types: Option<&'a [String]>,
}
