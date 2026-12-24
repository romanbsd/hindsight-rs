use hs_core::{Error, Result, types::JsonObject};
use jiff::Timestamp;
use serde::Serialize;
use serde_json::Value;
use sqlx::{Connection, PgConnection, QueryBuilder, types::Json};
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
        let groups = self.probe_retention_groups(schemas, &policies).await?;
        let mut result = std::collections::BTreeMap::<String, Vec<_>>::new();
        for (policy, names) in policies.into_iter().zip(groups) {
            for name in names {
                result.entry(name).or_default().push(policy);
            }
        }
        Ok(result)
    }

    async fn probe_retention_groups(
        &self,
        schemas: &[String],
        policies: &[(RetentionTable, Timestamp)],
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
