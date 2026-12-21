use hs_core::{Error, Result, types::JsonObject};
use jiff::Timestamp;
use serde::Serialize;
use serde_json::Value;
use sqlx::{Connection, PgConnection, QueryBuilder, types::Json};
use tokio::{sync::mpsc, task::JoinHandle};
use uuid::Uuid;

use crate::{
    PgStore, Schema, db,
    operations::{
        RETIRED_OPERATION_FILES, RetiredOperationFiles, remove_native_operation_files_in,
    },
    to_pg_time,
};

/// Audit data selected by the transport's logging policy.
#[derive(Clone, Serialize)]
pub struct AuditRecord {
    pub id: Uuid,
    pub action: String,
    pub transport: String,
    pub bank_id: Option<String>,
    pub started_at: Timestamp,
    pub ended_at: Option<Timestamp>,
    pub request: Option<Value>,
    pub response: Option<Value>,
    pub metadata: JsonObject,
}

pub use hs_core::telemetry::TraceRecord as LlmRequest;
mod backlog;
pub(crate) use backlog::BacklogMonitor;
mod writer;
pub(crate) use writer::ObservabilityWriter;

/// A supported append-only table with timestamp-based retention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetentionTable {
    AuditLog,
    LlmRequests,
    Operations,
    SessionTurns,
    SessionMoments,
}

impl RetentionTable {
    fn name(self) -> &'static str {
        match self {
            Self::AuditLog => "audit_log",
            Self::LlmRequests => "llm_requests",
            Self::Operations => "async_operations",
            Self::SessionTurns => "session_turns",
            Self::SessionMoments => "session_moments",
        }
    }
    fn timestamp_column(self) -> &'static str {
        match self {
            Self::AuditLog | Self::LlmRequests => "started_at",
            Self::Operations => "updated_at",
            Self::SessionTurns => "created_at",
            Self::SessionMoments => "at",
        }
    }
}

/// Bounded asynchronous writer for one schema's LLM requests (D-035).
pub struct LlmRequestWriter {
    sender: mpsc::Sender<LlmRequest>,
    task: JoinHandle<Result<()>>,
}

impl LlmRequestWriter {
    /// Enqueue without stalling the request.
    ///
    /// # Errors
    ///
    /// Returns an overload error when the buffer is full or the writer has stopped.
    pub fn try_send(&self, request: LlmRequest) -> Result<()> {
        self.sender
            .try_send(request)
            .map_err(|_| Error::Overloaded("LLM request log writer is unavailable".into()))
    }

    /// Flush accepted rows and report any writer failure.
    ///
    /// # Errors
    ///
    /// Propagates the background database or task error.
    pub async fn shutdown(self) -> Result<()> {
        drop(self.sender);
        self.task.await.map_err(anyhow::Error::from)?
    }
}

impl PgStore {
    pub(crate) async fn delete_document_traces_in(
        tx: &mut crate::PgTx,
        s: &Schema<'_>,
        bank: &str,
        documents: &[String],
        memories: &[uuid::Uuid],
    ) -> Result<()> {
        let memories: Vec<_> = memories.iter().map(uuid::Uuid::to_string).collect();
        let table = s.qualify("llm_requests");
        sqlx::query(sqlx::AssertSqlSafe(format!("WITH target AS (SELECT id FROM {table} WHERE bank_id=$1 AND (metadata->>'document_id'=ANY($2) OR metadata->'memory_ids' ?| $3 OR metadata->'source_memory_ids' ?| $3) ORDER BY id FOR UPDATE) DELETE FROM {table} t USING target WHERE t.id=target.id")))
            .bind(bank).bind(documents).bind(memories).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }
    /// Write a completed audit entry.
    ///
    /// # Errors
    ///
    /// Propagates invalid timestamps and PostgreSQL errors.
    pub async fn insert_audit(&self, s: &Schema<'_>, audit: &AuditRecord) -> Result<()> {
        let mut conn = self.acquire().await?;
        Self::insert_audit_in(&mut conn, s, audit).await
    }

    pub(crate) async fn insert_audit_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        audit: &AuditRecord,
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {} (id,action,transport,bank_id,started_at,ended_at,request,response,metadata)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)", s.qualify("audit_log"),
        ))).bind(audit.id).bind(&audit.action).bind(&audit.transport).bind(&audit.bank_id)
            .bind(to_pg_time(audit.started_at)?).bind(audit.ended_at.map(to_pg_time).transpose()?)
            .bind(audit.request.as_ref().map(Json)).bind(audit.response.as_ref().map(Json)).bind(Json(&audit.metadata))
            .execute(conn).await.map_err(db)?;
        Ok(())
    }

    /// Write a single LLM log entry synchronously.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn insert_llm_request(&self, s: &Schema<'_>, request: &LlmRequest) -> Result<()> {
        self.insert_llm_requests(s, std::slice::from_ref(request))
            .await
    }

    /// Write an LLM log batch in one statement.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn insert_llm_requests(&self, s: &Schema<'_>, requests: &[LlmRequest]) -> Result<()> {
        if requests.is_empty() {
            return Ok(());
        }
        let mut conn = self.acquire().await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {} (id,bank_id,operation,scope,trace_id,span_id,parent_span_id,provider,model,status,
              started_at,ended_at,duration_ms,input_tokens,output_tokens,cached_tokens,total_tokens,thoughts_tokens,
              input,output,error,llm_info,metadata)
             SELECT * FROM jsonb_to_recordset($1) r(
              id uuid,bank_id text,operation text,scope text,trace_id text,span_id text,parent_span_id text,
              provider text,model text,status text,started_at timestamptz,ended_at timestamptz,duration_ms int,
              input_tokens int,output_tokens int,cached_tokens int,total_tokens int,thoughts_tokens int,
              input jsonb,output jsonb,error text,llm_info jsonb,metadata jsonb)
             ON CONFLICT(id) DO NOTHING", s.qualify("llm_requests"),
        ))).bind(Json(requests)).execute(&mut *conn).await.map_err(db)?;
        Ok(())
    }

    /// Start a bounded background writer in the current Tokio runtime.
    ///
    /// # Errors
    ///
    /// Rejects a zero capacity or a call outside a Tokio runtime.
    pub fn llm_request_writer(&self, s: &Schema<'_>, capacity: usize) -> Result<LlmRequestWriter> {
        if capacity == 0 || capacity > 65_536 {
            return Err(Error::BadRequest("Invalid LLM log queue capacity".into()));
        }
        let runtime = tokio::runtime::Handle::try_current().map_err(anyhow::Error::from)?;
        let schema = s.as_str().to_owned();
        let store = self.clone();
        let (sender, mut receiver) = mpsc::channel::<LlmRequest>(capacity);
        let task = runtime.spawn(async move {
            let s = Schema::new(&schema)?;
            let mut batch = Vec::with_capacity(256);
            while receiver.recv_many(&mut batch, 256).await > 0 {
                if let Err(error) = store.insert_llm_requests(&s, &batch).await {
                    tracing::error!("Failed to persist the LLM request batch");
                    return Err(error);
                }
                batch.clear();
            }
            Ok(())
        });
        Ok(LlmRequestWriter { sender, task })
    }

    /// Discover candidate schemas for the retention sweep.
    ///
    /// A tenant-only migration can omit the public discovery functions. In
    /// that case scan migrated tenant schemas and let the indexed pruning
    /// statement determine which rows are expired (D-092).
    ///
    /// Nonpositive retention keeps all rows and returns an empty list.
    ///
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn schemas_with_expired_rows(
        &self,
        table: RetentionTable,
        days: i32,
    ) -> Result<Vec<String>> {
        if days <= 0 {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        let query = match table {
            RetentionTable::Operations => {
                sqlx::query_scalar("SELECT public.schemas_with_expired_operations($1)").bind(days)
            }
            _ => sqlx::query_scalar("SELECT public.schemas_with_expired_rows($1, $2, $3)")
                .bind(table.name())
                .bind(table.timestamp_column())
                .bind(days),
        };
        let result = query.fetch_all(&mut *conn).await;
        if matches!(&result, Err(sqlx::Error::Database(error)) if error.code().is_some_and(|code| code == "42883"))
        {
            drop(conn);
            return self.worker_schemas().await;
        }
        result.map_err(db)
    }

    /// Discover schemas for all active retention policies in one sweep.
    /// Existing public helpers keep their DDL-safe table probes. Tenant-only
    /// deployments share one catalog discovery across unavailable helpers.
    /// # Errors
    /// Propagates PostgreSQL and schema discovery errors.
    pub async fn retention_candidates(
        &self,
        policies: &[(RetentionTable, i32)],
    ) -> Result<Vec<(RetentionTable, i32, Vec<String>)>> {
        let mut groups: Vec<_> = policies
            .iter()
            .filter(|(_, days)| *days > 0)
            .map(|&(table, days)| (table, days, Vec::new()))
            .collect();
        if groups.is_empty() {
            return Ok(groups);
        }
        let mut conn = self.acquire().await?;
        let (operations, other):(bool,bool) = sqlx::query_as("SELECT to_regprocedure('public.schemas_with_expired_operations(integer)') IS NOT NULL,to_regprocedure('public.schemas_with_expired_rows(text,text,integer)') IS NOT NULL")
            .fetch_one(&mut *conn).await.map_err(db)?;
        let mut query = QueryBuilder::new("");
        let mut has_query = false;
        let mut fallback = Vec::new();
        for (index, (table, days, _)) in groups.iter().enumerate() {
            let available = match table {
                RetentionTable::Operations => operations,
                _ => other,
            };
            if !available {
                fallback.push(index);
                continue;
            }
            if has_query {
                query.push(" UNION ALL ");
            }
            has_query = true;
            query
                .push("SELECT ")
                .push_bind(i64::try_from(index).map_err(anyhow::Error::from)?)
                .push("::bigint AS policy,schema_name FROM ");
            match table {
                RetentionTable::Operations => {
                    query
                        .push("public.schemas_with_expired_operations(")
                        .push_bind(*days)
                        .push(") AS schema_name");
                }
                _ => {
                    query
                        .push("public.schemas_with_expired_rows(")
                        .push_bind(table.name())
                        .push(",")
                        .push_bind(table.timestamp_column())
                        .push(",")
                        .push_bind(*days)
                        .push(") AS schema_name");
                }
            }
        }
        if has_query {
            let rows = query
                .build_query_as::<(i64, String)>()
                .fetch_all(&mut *conn)
                .await;
            // A public helper may disappear after the catalog check.
            if matches!(&rows, Err(sqlx::Error::Database(error)) if error.code().is_some_and(|code|code=="42883"))
            {
                drop(conn);
                for (table, days, names) in &mut groups {
                    *names = self.schemas_with_expired_rows(*table, *days).await?;
                }
                return Ok(groups);
            }
            for (index, name) in rows.map_err(db)? {
                let index = usize::try_from(index).map_err(anyhow::Error::from)?;
                groups
                    .get_mut(index)
                    .ok_or_else(|| anyhow::anyhow!("Invalid retention policy index"))?
                    .2
                    .push(name);
            }
        }
        drop(conn);
        if !fallback.is_empty() {
            let names = self.worker_schemas().await?;
            for index in fallback {
                groups[index].2.clone_from(&names);
            }
        }
        Ok(groups)
    }

    /// Probe retention candidates in only the authorized, migrated schemas.
    /// # Errors
    /// Propagates database and invalid schema errors.
    pub async fn scoped_retention_candidates(
        &self,
        schemas: &[String],
        policies: &[(RetentionTable, i32)],
    ) -> Result<Vec<(RetentionTable, i32, Vec<String>)>> {
        self.retention_policy_groups(schemas, policies, false).await
    }

    /// Prepare the cleanup plan with a single cutoff snapshot and schema order.
    /// Bounded UNION batches avoid relation locks across the entire catalog (D-101).
    /// # Errors
    /// Propagates database and invalid schema errors.
    pub async fn scoped_retention_plan(
        &self,
        schemas: &[String],
        policies: &[(RetentionTable, i32)],
    ) -> Result<std::collections::BTreeMap<String, Vec<(RetentionTable, Timestamp)>>> {
        let policies = retention_cutoffs(policies)?;
        let groups = self
            .probe_retention_groups(schemas, &policies, false)
            .await?;
        let mut result = std::collections::BTreeMap::<String, Vec<_>>::new();
        for (policy, names) in policies.into_iter().zip(groups) {
            for name in names {
                result.entry(name).or_default().push(policy);
            }
        }
        Ok(result)
    }

    #[cfg(test)]
    pub(crate) async fn scoped_retention_candidates_separate(
        &self,
        schemas: &[String],
        policies: &[(RetentionTable, i32)],
    ) -> Result<Vec<(RetentionTable, i32, Vec<String>)>> {
        self.retention_policy_groups(schemas, policies, true).await
    }

    async fn retention_policy_groups(
        &self,
        schemas: &[String],
        policies: &[(RetentionTable, i32)],
        separate: bool,
    ) -> Result<Vec<(RetentionTable, i32, Vec<String>)>> {
        let cutoffs = retention_cutoffs(policies)?;
        let groups = self
            .probe_retention_groups(schemas, &cutoffs, separate)
            .await?;
        Ok(policies
            .iter()
            .filter(|(_, days)| *days > 0)
            .zip(groups)
            .map(|(&(table, days), names)| (table, days, names))
            .collect())
    }

    async fn probe_retention_groups(
        &self,
        schemas: &[String],
        policies: &[(RetentionTable, Timestamp)],
        separate: bool,
    ) -> Result<Vec<Vec<String>>> {
        for name in schemas {
            Schema::new(name)?;
        }
        let mut groups = vec![Vec::new(); policies.len()];
        if policies.is_empty() {
            return Ok(groups);
        }
        if schemas.len() <= 1 {
            for names in &mut groups {
                names.extend_from_slice(schemas);
            }
            return Ok(groups);
        }
        for chunk in schemas.chunks(32) {
            if !separate {
                match self.probe_retention_chunk(chunk, policies).await {
                    Ok(rows) => {
                        for (index, name) in rows {
                            let index = usize::try_from(index).map_err(anyhow::Error::from)?;
                            groups
                                .get_mut(index)
                                .ok_or_else(|| anyhow::anyhow!("Invalid retention policy index"))?
                                .push(name);
                        }
                        continue;
                    }
                    Err(error) if retention_probe_retry(&error) => {}
                    Err(error) => return Err(error),
                }
            }
            // Use the same query, cutoff and lock timeout for each policy if a
            // multi-policy probe encounters a concurrent schema change.
            for (policy, group) in policies.iter().zip(&mut groups) {
                match self
                    .probe_retention_chunk(chunk, std::slice::from_ref(policy))
                    .await
                {
                    Ok(rows) => group.extend(rows.into_iter().map(|(_, name)| name)),
                    Err(error) if retention_probe_missing(&error) => group.extend_from_slice(chunk),
                    Err(error) if retention_probe_retry(&error) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(groups)
    }

    async fn probe_retention_chunk(
        &self,
        schemas: &[String],
        policies: &[(RetentionTable, Timestamp)],
    ) -> Result<Vec<(i32, String)>> {
        let mut query = QueryBuilder::new("");
        let mut first = true;
        for (index, &(table, cutoff)) in policies.iter().enumerate() {
            let cutoff = to_pg_time(cutoff)?;
            let index = i32::try_from(index).map_err(anyhow::Error::from)?;
            for name in schemas {
                if !first {
                    query.push(" UNION ALL ");
                }
                first = false;
                let schema = Schema::new(name)?;
                query
                    .push("SELECT ")
                    .push_bind(index)
                    .push("::integer, ")
                    .push_bind(name.as_str())
                    .push("::text WHERE EXISTS (SELECT 1 FROM ")
                    .push(schema.qualify(table.name()))
                    .push(" expired WHERE ");
                if table == RetentionTable::Operations {
                    query.push("expired.status IN ('completed','failed','cancelled') AND ");
                }
                query
                    .push("expired.")
                    .push(table.timestamp_column())
                    .push(" < ")
                    .push_bind(cutoff);
                if table == RetentionTable::SessionTurns {
                    // A session may still need old turns to save its document. Probe the same
                    // eligibility predicate as the deletion, avoiding leases for unsaved-only tenants.
                    query.push(format!(" AND EXISTS (SELECT 1 FROM {} s WHERE s.bank_id=expired.bank_id AND s.session_id=expired.session_id AND (expired.seq<=s.saved_seq OR coalesce((s.settings->>'document')::boolean,true)=false))", schema.qualify("sessions")));
                }
                query.push(")");
            }
        }
        let mut conn = self.acquire().await?;
        let mut tx = conn.begin_with("BEGIN READ ONLY").await.map_err(db)?;
        sqlx::query("SET LOCAL lock_timeout = '250ms'")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let result = query
            .build_query_as::<(i32, String)>()
            .persistent(false)
            .fetch_all(&mut *tx)
            .await;
        match result {
            Ok(rows) => {
                tx.commit().await.map_err(db)?;
                Ok(rows)
            }
            Err(error) => {
                tx.rollback().await.map_err(db)?;
                Err(db(error))
            }
        }
    }

    /// Delete rows older than a retention cutoff in bounded batches.
    ///
    /// # Errors
    ///
    /// Rejects invalid limits and propagates PostgreSQL errors.
    pub async fn delete_expired_rows(
        &self,
        s: &Schema<'_>,
        table: RetentionTable,
        cutoff: Timestamp,
        limit: i64,
    ) -> Result<u64> {
        if !(1..=10_000).contains(&limit) {
            return Err(Error::BadRequest("Invalid retention batch size".into()));
        }
        if matches!(
            table,
            RetentionTable::SessionTurns | RetentionTable::SessionMoments
        ) {
            return self
                .prune_session_rows(s, cutoff, limit, table == RetentionTable::SessionTurns)
                .await;
        }
        if table == RetentionTable::Operations {
            return u64::try_from(
                self.prune_operations_with_archives(s, cutoff, limit)
                    .await?
                    .len(),
            )
            .map_err(anyhow::Error::from)
            .map_err(Error::from);
        }
        let name = s.qualify(table.name());
        let sql = format!(
            "DELETE FROM {name} WHERE id IN (SELECT id FROM {name} WHERE started_at < $1
             ORDER BY started_at, id LIMIT $2 FOR UPDATE SKIP LOCKED)"
        );
        let mut conn = self.acquire().await?;
        Ok(sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(to_pg_time(cutoff)?)
            .bind(limit)
            .execute(&mut *conn)
            .await
            .map_err(db)?
            .rows_affected())
    }
    /// Prune terminal operations and native files atomically, returning cloud export keys.
    /// # Errors
    /// Rejects invalid limits and propagates storage errors.
    pub async fn prune_operations_with_archives(
        &self,
        s: &Schema<'_>,
        cutoff: Timestamp,
        limit: i64,
    ) -> Result<Vec<(String, Option<String>)>> {
        if !(1..=10_000).contains(&limit) {
            return Err(Error::BadRequest("Invalid retention batch size".into()));
        }
        let sql = format!(
            "{} RETURNING {RETIRED_OPERATION_FILES}",
            prune_operations(&s.qualify("async_operations"))
        );
        let mut tx = self.pool().begin().await.map_err(db)?;
        let rows: Vec<RetiredOperationFiles> = sqlx::query_as(sqlx::AssertSqlSafe(sql.clone()))
            .bind(to_pg_time(cutoff)?)
            .bind(limit)
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        remove_native_operation_files_in(&mut tx, s, &rows).await?;
        tx.commit().await.map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let key = if self.native_file_storage {
                    None
                } else {
                    row.export_key
                };
                (row.bank_id, key)
            })
            .collect())
    }
}

fn retention_cutoffs(
    policies: &[(RetentionTable, i32)],
) -> Result<Vec<(RetentionTable, Timestamp)>> {
    let now = hs_core::time::utc_now();
    policies
        .iter()
        .filter(|(_, days)| *days > 0)
        .map(|&(table, days)| {
            let seconds = u64::try_from(days).map_err(anyhow::Error::from)? * 86400;
            let cutoff = now
                .checked_sub(std::time::Duration::from_secs(seconds))
                .map_err(anyhow::Error::from)?;
            Ok((table, cutoff))
        })
        .collect()
}

fn retention_probe_missing(error: &Error) -> bool {
    crate::worker::database_error_code(error)
        .is_some_and(|code| matches!(code.as_ref(), "42P01" | "3F000" | "42703"))
}

fn retention_probe_retry(error: &Error) -> bool {
    retention_probe_missing(error) || crate::worker::probe_lock_conflict(error)
}

fn prune_operations(table: &str) -> String {
    // Completed and failed children can still be needed by a parent. A cancelled
    // child can be removed once its cancellation has been recorded on a pending parent.
    format!(
        "WITH candidates AS (
           SELECT child.operation_id, child.bank_id, child.status, link.parent_id
           FROM {table} child
           CROSS JOIN LATERAL (
             SELECT CASE WHEN pg_input_is_valid(child.result_metadata->>'parent_operation_id', 'uuid')
                         THEN (child.result_metadata->>'parent_operation_id')::uuid END AS parent_id
           ) link
           WHERE child.status IN ('completed','failed','cancelled') AND child.updated_at < $1
             AND (child.status = 'cancelled' OR NOT EXISTS (
               SELECT 1 FROM {table} parent
               WHERE parent.operation_id = link.parent_id AND parent.bank_id = child.bank_id
             ))
           ORDER BY child.updated_at, child.operation_id LIMIT $2 FOR UPDATE OF child SKIP LOCKED
         ), cancelled_parents AS (
           UPDATE {table} parent SET status = 'cancelled', updated_at = now(),
             completed_at = coalesce(parent.completed_at, now()),
             error_message = coalesce(parent.error_message, 'Cancelled because a child operation was cancelled')
           FROM candidates WHERE candidates.status = 'cancelled' AND parent.status = 'pending'
             AND parent.operation_id = candidates.parent_id AND parent.bank_id = candidates.bank_id
         )
         DELETE FROM {table} WHERE operation_id IN (SELECT operation_id FROM candidates)"
    )
}
