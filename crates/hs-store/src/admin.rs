//! PostgreSQL administrative changes and backup/restore (D-111).
mod backup;
pub use backup::{BackupColumn, BackupManifest, BackupTable};

use crate::{PgStore, Schema, db, quote_ident, types::moment, validate_new_bank_id, vectors};
use hs_core::{Error, Result, types::MemoryId};
use serde::Serialize;
use sqlx::{PgConnection, Row};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use uuid::Uuid;

const EXCLUDED_TABLES: &[&str] = &[
    "alembic_version",
    "_sqlx_migrations",
    "bank_stats_cache",
    "cloud_file_cleanup",
];

async fn catalog_tables(conn: &mut PgConnection, s: &Schema<'_>) -> Result<Vec<String>> {
    let tables:Vec<String>=sqlx::query_scalar("SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relkind='r' ORDER BY c.relname").bind(s.as_str()).fetch_all(&mut *conn).await.map_err(db)?;
    let all: BTreeSet<String> = tables
        .into_iter()
        .filter(|t| !EXCLUDED_TABLES.contains(&t.as_str()))
        .collect();
    let edges:Vec<(String,String)>=sqlx::query_as("SELECT child.relname,parent.relname FROM pg_constraint fk JOIN pg_class child ON child.oid=fk.conrelid JOIN pg_class parent ON parent.oid=fk.confrelid JOIN pg_namespace n ON n.oid=child.relnamespace JOIN pg_namespace p ON p.oid=parent.relnamespace WHERE fk.contype='f' AND n.nspname=$1 AND p.nspname=$1 AND child.oid<>parent.oid").bind(s.as_str()).fetch_all(conn).await.map_err(db)?;
    let mut remaining = all.clone();
    let mut out = Vec::with_capacity(all.len());
    while !remaining.is_empty() {
        let next = remaining
            .iter()
            .find(|t| {
                !edges
                    .iter()
                    .any(|(child, parent)| child == *t && remaining.contains(parent))
            })
            .cloned()
            .ok_or_else(|| {
                Error::Conflict("Backup schema contains a cyclic foreign-key dependency".into())
            })?;
        remaining.remove(&next);
        out.push(next);
    }
    Ok(out)
}

#[derive(Clone, Debug, Serialize)]
pub struct ReleasedWorker {
    pub worker_id: Option<String>,
    pub count: i64,
}
#[derive(Debug, Serialize)]
pub struct WorkerTask {
    pub worker_id: Option<String>,
    pub operation_id: Uuid,
    pub operation_type: String,
    pub bank_id: String,
    pub claimed_at: Option<jiff::Timestamp>,
    pub updated_at: jiff::Timestamp,
}

#[derive(Debug, Default, Serialize)]
pub struct BankRepair {
    pub indexes_present: u64,
    pub indexes_created: u64,
    pub indexes_dropped: u64,
    pub orphan_observations: u64,
    pub unreferenced_attachments: u64,
    #[serde(skip)]
    pub retired_cloud_keys: Vec<String>,
}
#[derive(Debug, Default, Serialize)]
pub struct RenameResult {
    pub rows: BTreeMap<String, u64>,
    pub native_files: u64,
    pub indexes_rebuilt: u64,
    #[serde(skip)]
    pub moved_cloud_keys: Vec<String>,
}

const FILE_FIELDS: [(&str, &str); 4] = [
    ("documents", "file_storage_key"),
    ("attachments", "storage_key"),
    ("kb_documents", "storage_key"),
    ("kb_passages", "media_key"),
];
const STAGED_FILE_FIELD: (&str, &str) = ("kb_staged_passages", "media_key");

impl PgStore {
    /// List currently processing worker tasks.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn admin_worker_status(&self, s: &Schema<'_>) -> Result<Vec<WorkerTask>> {
        let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT worker_id,operation_id,operation_type,bank_id,claimed_at,updated_at FROM {} WHERE status='processing' ORDER BY worker_id,claimed_at,operation_id",s.qualify("async_operations")))).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        rows.iter()
            .map(|r| {
                Ok(WorkerTask {
                    worker_id: r.try_get("worker_id").map_err(db)?,
                    operation_id: r.try_get("operation_id").map_err(db)?,
                    operation_type: r.try_get("operation_type").map_err(db)?,
                    bank_id: r.try_get("bank_id").map_err(db)?,
                    claimed_at: crate::types::optional_moment(r, "claimed_at")?,
                    updated_at: moment(r, "updated_at")?,
                })
            })
            .collect()
    }
    /// Release exactly the active claims selected by the operator.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn admin_decommission(
        &self,
        s: &Schema<'_>,
        worker: Option<&str>,
    ) -> Result<Vec<ReleasedWorker>> {
        let table = s.qualify("async_operations");
        let mut tx = self.pool.begin().await.map_err(db)?;
        let rows:Vec<(Option<String>,i64)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH selected AS MATERIALIZED(SELECT operation_id,worker_id FROM {table} WHERE status='processing' AND ($1::text IS NULL OR worker_id=$1) FOR UPDATE),recovered AS(UPDATE {table} o SET status='pending',worker_id=NULL,claimed_at=NULL,updated_at=clock_timestamp(),completed_at=NULL FROM selected s WHERE o.operation_id=s.operation_id RETURNING s.worker_id) SELECT worker_id,count(*) FROM recovered GROUP BY worker_id ORDER BY worker_id"))).bind(worker).fetch_all(&mut *tx).await.map_err(db)?;
        if !rows.is_empty() {
            crate::operations::notify_work(&mut tx, s).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|(worker_id, count)| ReleasedWorker { worker_id, count })
            .collect())
    }
    /// List canonical memory banks for administrative maintenance.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn admin_bank_ids(&self, s: &Schema<'_>) -> Result<Vec<String>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT bank_id FROM {} WHERE kind='memory' ORDER BY bank_id",
            s.qualify("banks")
        )))
        .fetch_all(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }
    /// Repair PostgreSQL memory-bank derived state and optional leaked attachments.
    /// # Errors
    /// Propagates PostgreSQL and conflicting bank errors.
    pub async fn admin_repair_bank(
        &self,
        s: &Schema<'_>,
        bank: &str,
        dry: bool,
        attachments: bool,
    ) -> Result<BankRepair> {
        let mut result = self.admin_repair_indexes(s, bank, dry).await?;
        let units = s.qualify("memory_units");
        let a = s.qualify("attachments");
        let orphan_sql = format!(
            "SELECT m.id,m.source_memory_ids FROM {units} m WHERE m.bank_id=$1 AND m.fact_type='observation' AND EXISTS(SELECT 1 FROM unnest(m.source_memory_ids) id WHERE NOT EXISTS(SELECT 1 FROM {units} f WHERE f.bank_id=$1 AND f.id=id)) ORDER BY m.id"
        );
        let attachment_sql = format!(
            "SELECT attachment_hash,storage_key,document_id FROM {a} a WHERE a.bank_id=$1 AND NOT {} AND NOT EXISTS(SELECT 1 FROM {} o WHERE o.bank_id=$1 AND o.status IN ('pending','processing') AND (o.serialization_key=a.document_id OR o.task_payload->>'storage_key'=a.storage_key))",
            crate::files::attachment_reference(s, "a"),
            s.qualify("async_operations")
        );
        crate::bank_commit!(self, s,bank,async|tx|{
            let rows:Vec<(Uuid,Option<Vec<Uuid>>)>=sqlx::query_as(sqlx::AssertSqlSafe(orphan_sql.clone())).bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
            result.orphan_observations=u64::try_from(rows.len()).map_err(anyhow::Error::from)?;
            if !dry&&!rows.is_empty(){
                let victims=rows.iter().map(|(id,_)|*id).collect::<Vec<_>>();
                let sources=rows.into_iter().flat_map(|(_,s)|s.unwrap_or_default()).collect::<HashSet<MemoryId>>().into_iter().collect::<Vec<_>>();
                Self::queue_graph_victims_in(tx,s,bank,&victims).await?;
                self.delete_observations(tx,s,bank,&victims).await?;
                Self::reset_consolidation_in(tx,s,bank,&sources).await?;
                Self::enqueue_consolidation_in(tx,s,bank,&crate::ConsolidationTask::default()).await?;
            }
            if attachments{
                let rows:Vec<(String,String,String)>=sqlx::query_as(sqlx::AssertSqlSafe(attachment_sql.clone())).bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
                result.unreferenced_attachments=u64::try_from(rows.len()).map_err(anyhow::Error::from)?;
                if !dry&&!rows.is_empty(){
                    let hashes=rows.iter().map(|(h,_,_)|h).collect::<Vec<_>>();
                    let docs=rows.iter().map(|(_,_,d)|d).collect::<Vec<_>>();
                    let keys=rows.iter().map(|(_,k,_)|k.clone()).collect::<Vec<_>>();
                    sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {a} a USING unnest($2::text[],$3::text[]) d(hash,doc) WHERE a.bank_id=$1 AND a.attachment_hash=d.hash AND a.document_id=d.doc")))
                        .bind(bank).bind(hashes).bind(docs).execute(&mut **tx).await.map_err(db)?;
                    let unreferenced=Self::unreferenced_file_keys_in(tx,s,bank,&keys).await?;
                    if self.native_file_storage{sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE storage_key=ANY($1)",s.qualify("file_storage")))).bind(&unreferenced).execute(&mut **tx).await.map_err(db)?;}
                    else{Self::queue_cloud_cleanup_in(tx,s,bank,&unreferenced).await?;result.retired_cloud_keys=unreferenced;}
                }
            }
            Ok(())
        }).await?;
        Ok(result)
    }

    /// Reconcile valid per-bank vector index coverage using the native threshold.
    /// # Errors
    /// Propagates invalid bank state and PostgreSQL errors.
    pub async fn admin_repair_indexes(
        &self,
        s: &Schema<'_>,
        bank: &str,
        dry: bool,
    ) -> Result<BankRepair> {
        let mut conn = self.acquire().await?;
        conn.close_on_drop();
        let lock_key = format!("vector-index:{}:{bank}", s.as_str());
        sqlx::query("SELECT pg_advisory_lock(hashtext($1))")
            .bind(lock_key)
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        let Some((id, kind)) = sqlx::query_as::<_, (Uuid, String)>(sqlx::AssertSqlSafe(format!(
            "SELECT internal_id,kind FROM {} WHERE bank_id=$1",
            s.qualify("banks")
        )))
        .bind(bank)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        else {
            return Err(Error::NotFound(format!("Bank '{bank}' not found")));
        };
        let mut result = BankRepair::default();
        if kind != "memory" {
            return Ok(result);
        }
        let hnsw = vectors::supports_hnsw(&mut conn, s).await?;
        let relation = s.qualify("memory_units");
        let facts = vectors::FACT_TYPES.map(hs_core::types::FactType::as_str);
        let names = vectors::FACT_TYPES.map(|fact| s.qualify(&vectors::bank_index_name(fact, id)));
        let plan: Vec<(crate::PgFactType,bool,bool,bool)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT f.fact, i.indexrelid IS NOT NULL,
             coalesce(i.indisvalid AND i.indrelid=to_regclass($4) AND am.amname='hnsw'
               AND pg_get_expr(i.indpred,i.indrelid)=format('((fact_type = %L::text) AND (bank_id = %L::text))',f.fact,$1::text)
               AND pg_get_indexdef(i.indexrelid,1,true)='embedding'
               AND op.opcname='vector_cosine_ops',false),
             CASE WHEN NOT $5::bool THEN false WHEN $6::bigint=0 THEN true ELSE
               (SELECT count(*) FROM (SELECT 1 FROM {relation}
                WHERE bank_id=$1 AND fact_type=f.fact AND embedding IS NOT NULL LIMIT $6) q) >= $6 END
             FROM unnest($2::text[],$3::text[]) f(fact,idx_name)
             LEFT JOIN pg_index i ON i.indexrelid=to_regclass(f.idx_name)
             LEFT JOIN pg_class c ON c.oid=i.indexrelid
             LEFT JOIN pg_am am ON am.oid=c.relam
             LEFT JOIN pg_opclass op ON op.oid=i.indclass[0]"
        ))).bind(bank).bind(&facts[..]).bind(&names[..]).bind(&relation).bind(hnsw).bind(self.vector_index_min_rows).fetch_all(&mut *conn).await.map_err(db)?;
        for (crate::PgFactType(fact), present, valid, expected) in plan {
            let qualified = s.qualify(&vectors::bank_index_name(fact, id));
            if expected && valid {
                result.indexes_present += 1;
                continue;
            }
            if present {
                result.indexes_dropped += 1;
                if !dry {
                    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
                        "DROP INDEX CONCURRENTLY IF EXISTS {qualified}"
                    )))
                    .execute(&mut *conn)
                    .await
                    .map_err(db)?;
                }
            }
            if expected {
                result.indexes_created += 1;
                if !dry {
                    vectors::create_index(&mut conn, s, bank, id, fact, true).await?;
                }
            }
        }
        Ok(result)
    }
    /// Drop derived memory-bank indexes whose internal UUID no longer exists.
    /// # Errors
    /// Propagates catalog and index DDL failures.
    pub async fn admin_drop_orphan_indexes(&self, s: &Schema<'_>, dry: bool) -> Result<u64> {
        let mut conn = self.acquire().await?;
        let indexes:Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid WHERE i.indrelid=to_regclass($1) AND c.relname ~ '^idx_mu_emb_(worl|expr|obsv)_[0-9a-f]{{16}}$' AND NOT EXISTS(SELECT 1 FROM {} b WHERE right(c.relname,16)=left(replace(b.internal_id::text,'-',''),16))",s.qualify("banks")))).bind(s.qualify("memory_units")).fetch_all(&mut *conn).await.map_err(db)?;
        if !dry {
            for name in &indexes {
                sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
                    "DROP INDEX CONCURRENTLY IF EXISTS {}",
                    s.qualify(name)
                )))
                .execute(&mut *conn)
                .await
                .map_err(db)?;
            }
        }
        u64::try_from(indexes.len()).map_err(|e| anyhow::Error::from(e).into())
    }
    /// Rebuild the supported native knowledge text index, preserving all vectors.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn admin_repair_knowledge(&self, s: &Schema<'_>, dry: bool) -> Result<u64> {
        let table = s.qualify("kb_passages");
        let mut tx = self.pool.begin().await.map_err(db)?;
        let present: bool = sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
            .bind(&table)
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
        if !present {
            return Ok(0);
        }
        let count: i64 =
            sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {table}")))
                .fetch_one(&mut *tx)
                .await
                .map_err(db)?;
        if dry {
            tx.rollback().await.map_err(db)?;
        } else {
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET search_vector=to_tsvector('simple',coalesce(text,'')) WHERE search_vector IS DISTINCT FROM to_tsvector('simple',coalesce(text,''))"))).execute(&mut *tx).await.map_err(db)?;
            let idx = s.qualify("idx_kb_passages_search");
            let valid: Option<bool> = sqlx::query_scalar(
                "SELECT indisvalid FROM pg_index WHERE indexrelid=to_regclass($1)",
            )
            .bind(&idx)
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
            if valid != Some(true) {
                sqlx::query(sqlx::AssertSqlSafe(format!("DROP INDEX IF EXISTS {idx}")))
                    .execute(&mut *tx)
                    .await
                    .map_err(db)?;
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "CREATE INDEX idx_kb_passages_search ON {table} USING gin(search_vector)"
                )))
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
            tx.commit().await.map_err(db)?;
        }
        u64::try_from(count).map_err(|e| anyhow::Error::from(e).into())
    }

    /// Enumerate referenced storage keys under the bank prefix for a rename.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn admin_rename_keys(&self, s: &Schema<'_>, bank: &str) -> Result<Vec<String>> {
        let mut conn = self.acquire().await?;
        rename_keys(&mut conn, s, bank).await
    }
    /// Rename canonical bank data and native storage keys transactionally.
    /// A cloud caller stages copies of every referenced key before commit.
    /// # Errors
    /// Rejects collisions, active operations or changed cloud references and propagates PostgreSQL failures.
    #[allow(clippy::too_many_lines)] // One transaction keeps catalog FKs, bank identity, indexes and file references atomic.
    pub async fn admin_rename_bank(
        &self,
        s: &Schema<'_>,
        old: &str,
        new: &str,
        dry: bool,
        cloud_copies: Option<&[String]>,
    ) -> Result<RenameResult> {
        validate_new_bank_id(new)?;
        if old == new {
            return Err(Error::BadRequest("--to must differ from --from".into()));
        }
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query("SET LOCAL lock_timeout='5s'")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let mut names = [old, new];
        names.sort_unstable();
        for name in names {
            sqlx::query("SELECT pg_advisory_xact_lock(hashtext('bank:'||$1||':'||$2))")
                .bind(s.as_str())
                .bind(name)
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            crate::banks::lock_bank_name(&mut tx, s, name).await?;
        }
        let banks = s.qualify("banks");
        let aliases = s.qualify("bank_aliases");
        let ops = s.qualify("async_operations");
        let Some((internal, kind)) = sqlx::query_as::<_, (Uuid, String)>(sqlx::AssertSqlSafe(
            format!("SELECT internal_id,kind FROM {banks} WHERE bank_id=$1 FOR UPDATE"),
        ))
        .bind(old)
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        else {
            return Err(Error::NotFound(format!("Bank '{old}' not found")));
        };
        let exists: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {banks} WHERE bank_id=$1)"
        )))
        .bind(new)
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if exists {
            return Err(Error::Conflict(format!("Bank '{new}' already exists")));
        }
        let owner: Option<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT bank_id FROM {aliases} WHERE alias=$1"
        )))
        .bind(new)
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if let Some(owner) = owner {
            if owner != old {
                return Err(Error::Conflict(format!(
                    "'{new}' is an alias of bank '{owner}'"
                )));
            }
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {aliases} WHERE alias=$1"
            )))
            .bind(new)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        let active:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {ops} WHERE bank_id=$1 AND status IN ('pending','processing'))"))).bind(old).fetch_one(&mut *tx).await.map_err(db)?;
        if active {
            return Err(Error::Conflict(format!(
                "Bank '{old}' has pending or processing operations"
            )));
        }
        let cloud_keys = if self.native_file_storage || dry {
            Vec::new()
        } else {
            let keys = rename_keys(&mut tx, s, old).await?;
            let copied = cloud_copies
                .ok_or_else(|| Error::Conflict("Cloud rename requires staged copies".into()))?;
            if keys.iter().any(|k| !copied.contains(k)) {
                return Err(Error::Conflict(
                    "Bank file references changed during rename; retry".into(),
                ));
            }
            keys
        };
        let old_prefix = crate::file_key_prefix(s, old);
        let new_prefix = crate::file_key_prefix(s, new);
        let fks:Vec<(String,String)>=sqlx::query_as("SELECT c.relname,con.conname FROM pg_constraint con JOIN pg_class c ON c.oid=con.conrelid JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND con.contype='f' AND NOT con.condeferrable AND EXISTS(SELECT 1 FROM unnest(con.conkey) k JOIN pg_attribute a ON a.attrelid=c.oid AND a.attnum=k WHERE a.attname='bank_id') ORDER BY c.relname,con.conname").bind(s.as_str()).fetch_all(&mut *tx).await.map_err(db)?;
        for (table, name) in &fks {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "ALTER TABLE {} ALTER CONSTRAINT {} DEFERRABLE INITIALLY IMMEDIATE",
                s.qualify(table),
                quote_ident(name)
            )))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        sqlx::query("SET CONSTRAINTS ALL DEFERRED")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let tables:Vec<String>=sqlx::query_scalar("SELECT table_name FROM information_schema.columns WHERE table_schema=$1 AND column_name='bank_id' AND table_name IN (SELECT table_name FROM information_schema.tables WHERE table_schema=$1 AND table_type='BASE TABLE') ORDER BY table_name").bind(s.as_str()).fetch_all(&mut *tx).await.map_err(db)?;
        let mut result = RenameResult {
            moved_cloud_keys: cloud_keys,
            ..Default::default()
        };
        if kind == "memory" {
            for fact in vectors::FACT_TYPES {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DROP INDEX IF EXISTS {}",
                    s.qualify(&vectors::bank_index_name(fact, internal))
                )))
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
        }
        for table in tables {
            if table == "cloud_file_cleanup" {
                // Retired keys retain their original bank scope across a rename.
                continue;
            }
            let relation = s.qualify(&table);
            if table == "bank_stats_cache" {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DELETE FROM {relation} WHERE bank_id IN($1,$2)"
                )))
                .bind(old)
                .bind(new)
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                continue;
            }
            let n = sqlx::query(sqlx::AssertSqlSafe(format!(
                "UPDATE {relation} SET bank_id=$2 WHERE bank_id=$1"
            )))
            .bind(old)
            .bind(new)
            .execute(&mut *tx)
            .await
            .map_err(db)?
            .rows_affected();
            if n > 0 {
                result.rows.insert(table, n);
            }
        }
        let storage = s.qualify("file_storage");
        result.native_files=sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {storage} SET storage_key=$2||substring(storage_key FROM char_length($1)+1) WHERE starts_with(storage_key,$1)"))).bind(&old_prefix).bind(&new_prefix).execute(&mut *tx).await.map_err(db)?.rows_affected();
        for (table, col) in FILE_FIELDS.into_iter().chain([STAGED_FILE_FIELD]) {
            let relation = s.qualify(table);
            let col = quote_ident(col);
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {relation} SET {col}=$3||substring({col} FROM char_length($2)+1) WHERE bank_id=$1 AND starts_with({col},$2)"))).bind(new).bind(&old_prefix).bind(&new_prefix).execute(&mut *tx).await.map_err(db)?;
        }
        // Terminal operations may be retried after an operator rename.
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {ops} SET task_payload=CASE WHEN task_payload->>'bank_id'=$2 THEN jsonb_set(task_payload,'{{bank_id}}',to_jsonb($1::text)) ELSE task_payload END WHERE bank_id=$1 AND task_payload IS NOT NULL")))
            .bind(new).bind(old).execute(&mut *tx).await.map_err(db)?;
        sqlx::query("SET CONSTRAINTS ALL IMMEDIATE")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        Self::queue_cloud_cleanup_in(&mut tx, s, old, &result.moved_cloud_keys).await?;
        for (table, name) in &fks {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "ALTER TABLE {} ALTER CONSTRAINT {} NOT DEFERRABLE",
                s.qualify(table),
                quote_ident(name)
            )))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        if dry {
            tx.rollback().await.map_err(db)?;
        } else {
            tx.commit().await.map_err(db)?;
            if kind == "memory" {
                match self.admin_repair_indexes(s, new, false).await {
                    Ok(repair) => result.indexes_rebuilt = repair.indexes_created,
                    Err(error) => {
                        tracing::warn!(%error, "Bank rename committed; repair-bank can retry vector index creation");
                    }
                }
            }
        }
        Ok(result)
    }
}
async fn rename_keys(conn: &mut PgConnection, s: &Schema<'_>, bank: &str) -> Result<Vec<String>> {
    let prefix = crate::file_key_prefix(s, bank);
    let mut keys = BTreeSet::new();
    for (table, col) in FILE_FIELDS.into_iter().chain([STAGED_FILE_FIELD]) {
        let relation = s.qualify(table);
        let col = quote_ident(col);
        let rows: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT DISTINCT {col} FROM {relation} WHERE bank_id=$1 AND starts_with({col},$2)"
        )))
        .bind(bank)
        .bind(&prefix)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        keys.extend(rows);
    }
    Ok(keys.into_iter().collect())
}
