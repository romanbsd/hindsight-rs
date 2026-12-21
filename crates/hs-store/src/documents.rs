use hs_core::{
    Error, Result,
    types::{Chunk, Document, MemoryId},
};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use sqlx::{PgConnection, QueryBuilder, Row, postgres::PgRow, types::Json};
use std::collections::{BTreeMap, HashSet};

use crate::{
    Page, Paged, PgStore, PgTx, Schema, db,
    tags::TagFilter,
    types::{moment, optional_json, to_pg_time},
};

/// SQL for the units reached directly or through legacy chunk references.
/// Callers provide a trusted projection, a `selected(id)` relation and bind
/// the bank as `$1`. `UNION` ensures units reached both ways are counted once.
pub(crate) fn affected_document_units_sql(s: &Schema<'_>, projection: &str) -> String {
    let units = s.qualify("memory_units");
    let chunks = s.qualify("chunks");
    format!("SELECT {projection} FROM selected d JOIN {units} m ON m.document_id=d.id WHERE m.bank_id=$1
        UNION SELECT {projection} FROM selected d JOIN {chunks} c ON c.bank_id=$1 AND c.document_id=d.id JOIN {units} m ON m.bank_id=$1 AND m.chunk_id=c.chunk_id")
}

/// Filters for document listing.
#[derive(Clone, Debug, Default)]
pub struct DocumentListFilter {
    pub tags: TagFilter,
    pub id_prefix: Option<String>,
}

/// Lightweight version used to guard retain commits and recovery.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentVersion {
    pub content_hash: Option<String>,
    pub updated_at: Timestamp,
}

impl From<&Document> for DocumentVersion {
    fn from(doc: &Document) -> Self {
        Self {
            content_hash: doc.content_hash.clone(),
            updated_at: doc.updated_at,
        }
    }
}

/// Stored chunk metadata. Source text is fetched only for append's tail.
#[derive(sqlx::FromRow)]
pub struct RetainChunk {
    pub id: String,
    pub index: i32,
    pub hash: Option<String>,
    pub has_text: bool,
    pub text: Option<String>,
}

/// Borrowed chunk data to write, scoped by the enclosing document.
pub struct ChunkWrite<'a> {
    pub id: &'a str,
    pub index: i32,
    pub hash: Option<&'a str>,
    pub text: &'a str,
}

impl PgStore {
    /// Recheck a planned document hash while the bank commit lock is held (D-030).
    ///
    /// # Errors
    ///
    /// Returns `Replan` if the document appeared, disappeared, or changed.
    pub async fn require_document_version(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        expected: Option<Option<&str>>,
    ) -> Result<()> {
        let current: Option<Option<String>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT content_hash FROM {} WHERE bank_id=$1 AND id=$2 FOR UPDATE",
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(document)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?;
        if current.as_ref().map(Option::as_deref) != expected {
            return Err(Error::Replan);
        }
        Ok(())
    }

    /// Write a document through the bank's commit lock.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn upsert_document(&self, s: &Schema<'_>, document: &Document) -> Result<Document> {
        self.with_bank_commit(s, &document.bank_id, async |tx| {
            Self::upsert_document_in(tx, s, document).await
        })
        .await
    }

    /// Write a document within an existing bank transaction.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn upsert_document_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        doc: &Document,
    ) -> Result<Document> {
        decode_document(&Self::write_document_in(tx, s, doc, None, "*").await?)
    }

    /// Write only once per retain plan and return its small version.
    ///
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn upsert_retain_document_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        doc: &Document,
    ) -> Result<DocumentVersion> {
        let row = Self::write_document_in(tx, s, doc, None, "content_hash, updated_at").await?;
        decode_version(&row)
    }

    /// Write the imported document header and its original creation timestamp together.
    /// # Errors
    /// Propagates database or timestamp conversion errors.
    pub async fn write_transfer_document_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        doc: &Document,
    ) -> Result<()> {
        Self::write_document_in(tx, s, doc, Some(doc.created_at), "id").await?;
        Ok(())
    }

    /// Write a bounded transfer batch with its original header timestamps and chunk identities.
    /// # Errors
    /// Rejects cross-bank rows and chunk identity collisions, or propagates storage errors.
    pub async fn write_transfer_documents_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        docs: &[Document],
        chunks: &[Chunk],
    ) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let ids: Vec<_> = docs.iter().map(|doc| doc.id.as_str()).collect();
        let targets: HashSet<_> = ids.iter().copied().collect();
        if targets.len() != docs.len() || docs.iter().any(|doc| doc.bank_id != bank) {
            return Err(Error::BadRequest("Invalid transfer document scope".into()));
        }
        let mut keys = HashSet::new();
        if chunks.iter().any(|chunk| {
            chunk.bank_id != bank
                || !targets.contains(chunk.document_id.as_str())
                || chunk.chunk_index < 0
                || chunk.chunk_id != format!("{bank}_{}_{}", chunk.document_id, chunk.chunk_index)
                || !keys.insert(chunk.chunk_id.as_str())
        }) {
            return Err(Error::BadRequest(
                "Invalid or duplicate document chunk".into(),
            ));
        }
        let table = s.qualify("documents");
        let created = docs
            .iter()
            .map(|doc| to_pg_time(doc.created_at))
            .collect::<Result<Vec<_>>>()?;
        let mut query = QueryBuilder::new(format!(
            "INSERT INTO {table} AS d(id,bank_id,original_text,content_hash,retain_params,tags,created_at) "
        ));
        query.push_values(docs.iter().zip(created), |mut row, (doc, created)| {
            row.push_bind(&doc.id)
                .push_bind(bank)
                .push_bind(doc.original_text.as_deref())
                .push_bind(doc.content_hash.as_deref())
                .push_bind(doc.retain_params.as_ref())
                .push_bind(&doc.tags)
                .push_bind(created);
        });
        query.push(" ON CONFLICT(id,bank_id) DO UPDATE SET original_text=EXCLUDED.original_text,content_hash=EXCLUDED.content_hash,retain_params=EXCLUDED.retain_params,tags=EXCLUDED.tags,file_storage_key=NULL,file_original_name=NULL,file_content_type=NULL,updated_at=clock_timestamp(),created_at=EXCLUDED.created_at");
        query.build().execute(&mut **tx).await.map_err(db)?;
        let chunk_table = s.qualify("chunks");
        if !chunks.is_empty() {
            let chunk_ids: Vec<_> = chunks.iter().map(|c| c.chunk_id.as_str()).collect();
            let documents: Vec<_> = chunks.iter().map(|c| c.document_id.as_str()).collect();
            let positions: Vec<_> = chunks.iter().map(|c| c.chunk_index).collect();
            let texts: Vec<_> = chunks.iter().map(|c| c.chunk_text.as_str()).collect();
            let hashes: Vec<_> = chunks.iter().map(|c| c.content_hash.as_deref()).collect();
            let updated=sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {chunk_table} AS current(bank_id,document_id,chunk_id,chunk_index,chunk_text,content_hash) SELECT $1,document,id,position,text,hash FROM unnest($2::text[],$3::text[],$4::int[],$5::text[],$6::text[]) u(document,id,position,text,hash) ON CONFLICT(chunk_id) DO UPDATE SET chunk_text=EXCLUDED.chunk_text,content_hash=EXCLUDED.content_hash WHERE current.bank_id=EXCLUDED.bank_id AND current.document_id=EXCLUDED.document_id")))
                .bind(bank).bind(documents).bind(chunk_ids).bind(positions).bind(texts).bind(hashes).execute(&mut **tx).await.map_err(db)?.rows_affected();
            if usize::try_from(updated).ok() != Some(chunks.len()) {
                return Err(Error::Conflict(
                    "Chunk identity collides with a different document".into(),
                ));
            }
        }
        let kept: Vec<_> = chunks.iter().map(|chunk| chunk.chunk_id.as_str()).collect();
        sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {chunk_table} WHERE bank_id=$1 AND document_id=ANY($2) AND NOT(chunk_id=ANY($3))"))).bind(bank).bind(&ids).bind(kept).execute(&mut **tx).await.map_err(db)?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {table} SET updated_at=clock_timestamp() WHERE bank_id=$1 AND id=ANY($2)"
        )))
        .bind(bank)
        .bind(ids)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn write_document_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        doc: &Document,
        created_at: Option<Timestamp>,
        projection: &str,
    ) -> Result<PgRow> {
        let table = s.qualify("documents");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} AS d
             (id, bank_id, original_text, content_hash, retain_params, tags,
              file_storage_key, file_original_name, file_content_type, created_at)
             SELECT $1,$2,$3,$4,$5,$6,$7,$8,$9,coalesce($10,now()) WHERE EXISTS (SELECT 1 FROM {} WHERE bank_id = $2)
             ON CONFLICT (id, bank_id) DO UPDATE SET
              original_text=EXCLUDED.original_text, content_hash=EXCLUDED.content_hash,
              retain_params=EXCLUDED.retain_params, tags=EXCLUDED.tags,
              file_storage_key=EXCLUDED.file_storage_key, file_original_name=EXCLUDED.file_original_name,
              file_content_type=EXCLUDED.file_content_type, updated_at=clock_timestamp(),
              created_at=coalesce($10,d.created_at)
             RETURNING {projection}", s.qualify("banks"),
        )))
        .bind(&doc.id).bind(&doc.bank_id).bind(&doc.original_text).bind(&doc.content_hash)
        .bind(doc.retain_params.as_ref().map(Json)).bind(&doc.tags)
        .bind(&doc.file_storage_key).bind(&doc.file_original_name).bind(&doc.file_content_type)
        .bind(created_at.map(crate::to_pg_time).transpose()?)
        .fetch_optional(&mut **tx).await.map_err(db)?
        .ok_or_else(|| Error::NotFound("Bank does not exist".into()))
    }

    /// Advance the locked document version without rewriting its body.
    ///
    /// # Errors
    /// Propagates database errors or a missing document.
    pub async fn touch_retain_document_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<DocumentVersion> {
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET updated_at=clock_timestamp() WHERE bank_id=$1 AND id=$2 RETURNING content_hash,updated_at",
            s.qualify("documents")
        ))).bind(bank).bind(id).fetch_one(&mut **tx).await.map_err(db)?;
        decode_version(&row)
    }

    /// Fetch planning metadata and the source body only when appending.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn get_retain_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        load_text: bool,
    ) -> Result<Option<(Document, bool)>> {
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT id,bank_id,content_hash,created_at,updated_at,retain_params,tags,
             file_storage_key,file_original_name,file_content_type,
             CASE WHEN $3 THEN original_text END AS original_text,
             original_text IS NOT NULL AS has_text
             FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(id)
        .bind(load_text)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        row.as_ref()
            .map(|row| Ok((decode_document(row)?, row.try_get("has_text").map_err(db)?)))
            .transpose()
    }

    /// Fetch chunk identities and hashes, including at most two tail texts for append.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn get_retain_chunks(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        load_tail: bool,
    ) -> Result<Vec<RetainChunk>> {
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT chunk_id AS id,chunk_index AS index,content_hash AS hash,
             octet_length(chunk_text)>0 AS has_text,
             CASE WHEN $3 AND chunk_index >= max(chunk_index) OVER () - 1 THEN chunk_text END AS text
             FROM {} WHERE bank_id=$1 AND document_id=$2 ORDER BY chunk_index",
            s.qualify("chunks")
        ))).bind(bank).bind(document).bind(load_tail).fetch_all(&mut *self.acquire().await?).await.map_err(db)
    }

    /// Read a document in its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<Document>> {
        let mut conn = self.acquire().await?;
        get_document_in(&mut conn, s, bank, id).await
    }

    /// Read document details and their exact fact counts in one snapshot.
    /// # Errors
    /// Propagates database and decoding failures.
    pub async fn document_details(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<(Document, BTreeMap<String, i64>)>> {
        self.document_details_scoped(s, bank, id, &TagFilter::default())
            .await
    }

    /// Read a visible document and scope its memory counts in the same statement.
    /// # Errors
    /// Propagates invalid filter and database errors.
    pub async fn document_details_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        scope: &TagFilter,
    ) -> Result<Option<(Document, BTreeMap<String, i64>)>> {
        let docs = s.qualify("documents");
        let units = s.qualify("memory_units");
        let mut query = QueryBuilder::new(format!(
            "SELECT d.*, (SELECT coalesce(jsonb_object_agg(fact_type,n),'{{}}'::jsonb) FROM (SELECT fact_type,count(*) n FROM {units} m WHERE m.bank_id=d.bank_id AND m.document_id=d.id"
        ));
        scope.push_sql(&mut query, "m.tags")?;
        query
            .push(format!(
                " GROUP BY fact_type) counts) AS facts FROM {docs} d WHERE d.bank_id="
            ))
            .push_bind(bank)
            .push(" AND d.id=")
            .push_bind(id);
        scope.push_sql(&mut query, "d.tags")?;
        let row = query
            .build()
            .fetch_optional(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        row.as_ref()
            .map(|row| Ok((decode_document(row)?, crate::types::json(row, "facts")?)))
            .transpose()
    }

    /// List documents with stable ordering and the shared tags predicate.
    ///
    /// # Errors
    ///
    /// Propagates invalid filter and database errors.
    pub async fn list_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &DocumentListFilter,
        page: Page,
    ) -> Result<Paged<Document>> {
        let mut sql = QueryBuilder::new(format!(
            "SELECT d.* FROM {} d WHERE d.bank_id = ",
            s.qualify("documents")
        ));
        sql.push_bind(bank);
        if let Some(prefix) = &filter.id_prefix {
            sql.push(" AND starts_with(d.id, ")
                .push_bind(prefix)
                .push(")");
        }
        filter.tags.push_sql(&mut sql, "d.tags")?;
        sql.push(" ORDER BY d.id LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_document).collect::<Result<_>>()?))
    }

    /// Delete one document and return the IDs of its affected units.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Vec<MemoryId>> {
        self.delete_documents(s, bank, &[id.to_owned()]).await
    }

    /// Delete documents together, returning the affected unit IDs.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<Vec<MemoryId>> {
        Ok(self.delete_documents_counted(s, bank, ids).await?.1)
    }

    /// Delete a document with its presence and affected memories counted in one transaction.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn delete_document_counted(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<Vec<MemoryId>>> {
        let (deleted, affected) = self
            .delete_documents_counted(s, bank, &[id.to_owned()])
            .await?;
        Ok((deleted > 0).then_some(affected))
    }

    async fn delete_documents_counted(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<(u64, Vec<MemoryId>)> {
        self.delete_documents_scoped(s, bank, ids, None, false, None)
            .await
            .map(|(deleted, affected, _)| (deleted, affected))
    }

    /// Authorize and delete a document under the same bank commit lock.
    /// # Errors
    /// Returns scope or storage errors.
    pub async fn delete_document_counted_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ctx: &hs_core::RequestContext,
    ) -> Result<Option<Vec<MemoryId>>> {
        let (deleted, affected, _) = self
            .delete_documents_scoped(s, bank, &[id.to_owned()], Some(ctx), false, None)
            .await?;
        Ok((deleted > 0).then_some(affected))
    }

    /// Delete a visible document and return its retired cloud file keys from the same commit.
    /// # Errors
    /// Returns scope or storage errors.
    pub async fn delete_document_counted_with_files(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ctx: &hs_core::RequestContext,
    ) -> Result<(Option<Vec<MemoryId>>, Vec<String>)> {
        self.delete_document_counted_with_files_configured(s, bank, id, ctx, None)
            .await
    }

    /// Delete a visible document with the caller's resolved observations setting.
    /// # Errors
    /// Returns scope or storage errors.
    pub async fn delete_document_counted_with_files_configured(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ctx: &hs_core::RequestContext,
        enable_observations: Option<bool>,
    ) -> Result<(Option<Vec<MemoryId>>, Vec<String>)> {
        let (deleted, affected, keys) = self
            .delete_documents_scoped(
                s,
                bank,
                &[id.to_owned()],
                Some(ctx),
                true,
                enable_observations,
            )
            .await?;
        Ok(((deleted > 0).then_some(affected), keys))
    }

    async fn delete_documents_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        ctx: Option<&hs_core::RequestContext>,
        collect_cloud_files: bool,
        enable_observations: Option<bool>,
    ) -> Result<(u64, Vec<MemoryId>, Vec<String>)> {
        if ids.is_empty() {
            return Ok((0, Vec::new(), Vec::new()));
        }
        if self.llm_trace_delete_with_document == crate::pool::TraceDeletion::WithDocument {
            self.flush_observability().await?;
        }
        let (deleted, affected, keys) = self
            .with_bank_commit(s, bank, async |tx| {
                if let Some(ctx) = ctx {
                    for id in ids {
                        if !Self::document_write_visible_in(tx, s, bank, id, ctx).await? {
                            return Ok((0, Vec::new(), Vec::new()));
                        }
                    }
                }
                let affected = Self::affected_document_units_in(tx, s, bank, ids).await?;
                let keys = if collect_cloud_files && !self.native_file_storage {
                    Self::document_file_keys_in(tx, s, bank, ids).await?
                } else {
                    Vec::new()
                };
                let deleted = Self::delete_document_ids_in(tx, s, bank, ids, &affected).await?;
                if self.llm_trace_delete_with_document == crate::pool::TraceDeletion::WithDocument
                    && deleted > 0
                {
                    Self::delete_document_traces_in(tx, s, bank, ids, &affected).await?;
                }
                Self::queue_cloud_cleanup_in(tx, s, bank, &keys).await?;
                Ok((deleted, affected, keys))
            })
            .await?;
        if !affected.is_empty()
            && let Err(error) = self
                .queue_retracted_mental_models_configured(s, bank, enable_observations)
                .await
        {
            tracing::warn!(%error, "Could not queue mental models after document deletion");
        }
        Ok((deleted, affected, keys))
    }

    pub(crate) async fn affected_document_units_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<Vec<MemoryId>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let affected = affected_document_units_sql(s, "m.id");
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "WITH selected AS (SELECT unnest($2::text[]) AS id) {affected} ORDER BY id"
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(&mut **tx)
        .await
        .map_err(db)
    }

    pub(crate) async fn delete_document_ids_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        affected: &[MemoryId],
    ) -> Result<u64> {
        Self::delete_document_ids_with_stale_in(tx, s, bank, ids, affected, None).await
    }

    pub(crate) async fn delete_document_ids_with_stale_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        affected: &[MemoryId],
        stale: Option<&[MemoryId]>,
    ) -> Result<u64> {
        Self::queue_graph_victims_in(tx, s, bank, affected).await?;
        if let Some(stale) = stale {
            crate::retain::invalidate_known_observations(tx, s, bank, stale).await?;
        } else {
            crate::retain::invalidate_retain_observations(tx, s, bank, affected).await?;
        }
        Self::delete_document_attachments_in(tx, s, bank, ids).await?;
        let docs = s.qualify("documents");
        let files = s.qualify("file_storage");
        sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {files} f WHERE f.storage_key IN (SELECT file_storage_key FROM {docs} WHERE bank_id=$1 AND id=ANY($2)) AND NOT EXISTS(SELECT 1 FROM {docs} d WHERE d.file_storage_key=f.storage_key AND (d.bank_id<>$1 OR NOT(d.id=ANY($2))))")))
            .bind(bank).bind(ids).execute(&mut **tx).await.map_err(db)?;
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {docs} WHERE bank_id=$1 AND id=ANY($2)"
        )))
        .bind(bank)
        .bind(ids)
        .execute(&mut **tx)
        .await
        .map_err(db)?
        .rows_affected())
    }

    /// Check a document and its existing memories against trusted scope under the bank lock.
    /// # Errors
    /// Returns a forbidden error for an unwritable tag and propagates database errors.
    pub async fn document_write_visible_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ctx: &hs_core::RequestContext,
    ) -> Result<bool> {
        if !ctx.has_tag_scope() {
            return Ok(true);
        }
        let tags: Option<Vec<String>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT coalesce(tags,ARRAY[]::varchar[]) FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?;
        let Some(tags) = tags else {
            return Ok(false);
        };
        if !TagFilter::matches_groups(&ctx.tag_scope, Some(&tags)) {
            return Ok(false);
        }
        hs_core::scopes::check_write_tags(ctx, &tags)?;
        // Read visibility is decided by PostgreSQL. Only the union of
        // written tags needs to cross the wire for glob authorization.
        let mut query = QueryBuilder::new(format!(
            "WITH selected AS (SELECT id FROM {} WHERE bank_id=",
            s.qualify("documents")
        ));
        query
            .push_bind(bank)
            .push(" AND id=")
            .push_bind(id)
            .push("), affected AS (")
            .push(affected_document_units_sql(s, "m.tags"))
            .push(") SELECT ");
        if ctx.has_read_scope() {
            query.push("NOT EXISTS(SELECT 1 FROM affected WHERE NOT (TRUE");
            TagFilter::push_groups_sql(&ctx.tag_scope, &mut query, "tags")?;
            query.push("))");
        } else {
            query.push("TRUE");
        }
        if ctx.has_write_scope() {
            query.push(", ARRAY(SELECT DISTINCT tag FROM affected CROSS JOIN LATERAL unnest(tags) AS value(tag))");
        } else {
            query.push(", ARRAY[]::varchar[]");
        }
        let (visible, tags): (bool, Vec<String>) = query
            .build_query_as()
            .fetch_one(&mut **tx)
            .await
            .map_err(db)?;
        if !visible {
            return Err(Error::Forbidden(
                "Document contains memories outside the caller's scope".into(),
            ));
        }
        hs_core::scopes::check_write_tags(ctx, &tags)?;
        Ok(true)
    }

    /// Get the ordered chunks of a bank document.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_chunks_for_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Vec<Chunk>> {
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id = $1 AND document_id = $2 ORDER BY chunk_index",
            s.qualify("chunks")
        )))
        .bind(bank)
        .bind(id)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        rows.iter().map(decode_chunk).collect()
    }

    /// Find one chunk within its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_chunk(
        &self,
        s: &Schema<'_>,
        bank: &str,
        chunk: &str,
    ) -> Result<Option<Chunk>> {
        let mut conn = self.acquire().await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id = $1 AND chunk_id = $2",
            s.qualify("chunks")
        )))
        .bind(bank)
        .bind(chunk)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_chunk)
        .transpose()
    }

    /// Replace a document's chunks while preserving rows whose IDs are retained.
    ///
    /// # Errors
    ///
    /// Rejects duplicate or out-of-scope chunk identities and propagates database errors.
    pub async fn replace_chunks(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        chunks: &[Chunk],
    ) -> Result<()> {
        self.with_bank_commit(s, bank, async |tx| {
            Self::replace_chunks_in(tx, s, bank, document, chunks).await
        })
        .await
    }

    /// Replace chunks within a caller's bank transaction.
    ///
    /// # Errors
    ///
    /// Propagates invalid chunk identities and database errors.
    pub async fn replace_chunks_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        chunks: &[Chunk],
    ) -> Result<()> {
        if chunks
            .iter()
            .any(|chunk| chunk.bank_id != bank || chunk.document_id != document)
        {
            return Err(Error::BadRequest("Invalid document chunk scope".into()));
        }
        let writes: Vec<_> = chunks
            .iter()
            .map(|chunk| ChunkWrite {
                id: &chunk.chunk_id,
                index: chunk.chunk_index,
                hash: chunk.content_hash.as_deref(),
                text: &chunk.chunk_text,
            })
            .collect();
        Self::upsert_retain_chunks_in(tx, s, bank, document, &writes).await?;
        let ids: Vec<_> = writes.iter().map(|chunk| chunk.id).collect();
        Self::prune_retain_chunks_in(tx, s, bank, document, &ids).await?;
        // D-066: independent chunk mutations invalidate concurrent retain plans.
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET updated_at=clock_timestamp() WHERE bank_id=$1 AND id=$2",
            s.qualify("documents"),
        )))
        .bind(bank)
        .bind(document)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }

    /// Remove obsolete chunks while retaining the planned identities.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn prune_retain_chunks_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        ids: &[&str],
    ) -> Result<()> {
        let table = s.qualify("chunks");
        sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {table} WHERE bank_id = $1 AND document_id = $2 AND NOT(chunk_id = ANY($3))")))
            .bind(bank).bind(document).bind(ids).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Delete only the obsolete chunk identities from a validated retain plan.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn remove_retain_chunks_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        ids: &[String],
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE bank_id=$1 AND document_id=$2 AND chunk_id=ANY($3)",
            s.qualify("chunks"),
        )))
        .bind(bank)
        .bind(document)
        .bind(ids)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }

    /// Upsert changed chunks without rewriting unchanged source text.
    ///
    /// # Errors
    /// Propagates invalid chunk identities and database errors.
    pub async fn upsert_retain_chunks_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        chunks: &[ChunkWrite<'_>],
    ) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        let mut indices = HashSet::with_capacity(chunks.len());
        for chunk in chunks {
            if chunk.index < 0
                || chunk.id != format!("{bank}_{document}_{}", chunk.index)
                || !indices.insert(chunk.index)
            {
                return Err(Error::BadRequest(
                    "Invalid or duplicate document chunk".into(),
                ));
            }
        }
        let table = s.qualify("chunks");
        let ids: Vec<_> = chunks.iter().map(|chunk| chunk.id).collect();
        let positions: Vec<_> = chunks.iter().map(|chunk| chunk.index).collect();
        let texts: Vec<_> = chunks.iter().map(|chunk| chunk.text).collect();
        let hashes: Vec<_> = chunks.iter().map(|chunk| chunk.hash).collect();
        let updated = sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} AS current (bank_id, document_id, chunk_id, chunk_index, chunk_text, content_hash)
             SELECT $1, $2, id, position, text, hash FROM unnest($3::text[], $4::int[], $5::text[], $6::text[]) u(id,position,text,hash)
             ON CONFLICT (chunk_id) DO UPDATE SET chunk_text = EXCLUDED.chunk_text, content_hash = EXCLUDED.content_hash
             WHERE current.bank_id = $1 AND current.document_id = $2",
        ))).bind(bank).bind(document).bind(&ids).bind(positions).bind(texts).bind(hashes)
            .execute(&mut **tx).await.map_err(db)?.rows_affected();
        if usize::try_from(updated).ok() != Some(chunks.len()) {
            return Err(Error::Conflict(
                "Chunk identity collides with a different document".into(),
            ));
        }
        Ok(())
    }

    /// Fetch only the hashes and positions needed for delta planning.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn document_chunk_hashes(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
    ) -> Result<BTreeMap<i32, Option<String>>> {
        let mut conn = self.acquire().await?;
        let hashes: Vec<(i32, Option<String>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT chunk_index, content_hash FROM {} WHERE bank_id = $1 AND document_id = $2",
            s.qualify("chunks"),
        )))
        .bind(bank)
        .bind(document)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(hashes.into_iter().collect())
    }
}

pub(crate) async fn get_document_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    id: &str,
) -> Result<Option<Document>> {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "SELECT * FROM {} WHERE bank_id = $1 AND id = $2",
        s.qualify("documents")
    )))
    .bind(bank)
    .bind(id)
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .as_ref()
    .map(decode_document)
    .transpose()
}

pub(crate) fn decode_version(row: &PgRow) -> Result<DocumentVersion> {
    Ok(DocumentVersion {
        content_hash: row.try_get("content_hash").map_err(db)?,
        updated_at: moment(row, "updated_at")?,
    })
}

fn decode_document(row: &PgRow) -> Result<Document> {
    Ok(Document {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        original_text: row.try_get("original_text").map_err(db)?,
        content_hash: row.try_get("content_hash").map_err(db)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
        retain_params: optional_json(row, "retain_params")?,
        tags: row.try_get("tags").map_err(db)?,
        file_storage_key: row.try_get("file_storage_key").map_err(db)?,
        file_original_name: row.try_get("file_original_name").map_err(db)?,
        file_content_type: row.try_get("file_content_type").map_err(db)?,
    })
}

pub(crate) fn decode_chunk(row: &PgRow) -> Result<Chunk> {
    Ok(Chunk {
        chunk_id: row.try_get("chunk_id").map_err(db)?,
        document_id: row.try_get("document_id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        chunk_index: row.try_get("chunk_index").map_err(db)?,
        chunk_text: row.try_get("chunk_text").map_err(db)?,
        created_at: moment(row, "created_at")?,
        content_hash: row.try_get("content_hash").map_err(db)?,
    })
}
