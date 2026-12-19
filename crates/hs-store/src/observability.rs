use hs_core::{Error, Result, types::JsonObject};
use jiff::Timestamp;
use serde::Serialize;
use serde_json::Value;
use sqlx::{PgConnection, types::Json};
use tokio::{sync::mpsc, task::JoinHandle};
use uuid::Uuid;

use crate::{PgStore, Schema, db, to_pg_time};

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

/// One LLM call as selected by the caller's tracing policy.
#[derive(Clone, Serialize)]
pub struct LlmRequest {
    pub id: Uuid,
    pub bank_id: Option<String>,
    pub operation: Option<String>,
    pub scope: Option<String>,
    pub trace_id: Option<String>,
    pub span_id: Option<String>,
    pub parent_span_id: Option<String>,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub status: String,
    pub started_at: Timestamp,
    pub ended_at: Option<Timestamp>,
    pub duration_ms: Option<i32>,
    pub input_tokens: Option<i32>,
    pub output_tokens: Option<i32>,
    pub cached_tokens: Option<i32>,
    pub total_tokens: Option<i32>,
    pub thoughts_tokens: Option<i32>,
    pub input: Option<Value>,
    pub output: Option<Value>,
    pub error: Option<String>,
    pub llm_info: JsonObject,
    pub metadata: JsonObject,
}

/// A supported append-only table with timestamp-based retention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetentionTable {
    AuditLog,
    LlmRequests,
    Operations,
}

impl RetentionTable {
    fn name(self) -> &'static str {
        match self {
            Self::AuditLog => "audit_log",
            Self::LlmRequests => "llm_requests",
            Self::Operations => "async_operations",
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
        sqlx::query(&format!(
            "INSERT INTO {} (id,action,transport,bank_id,started_at,ended_at,request,response,metadata)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)", s.qualify("audit_log"),
        )).bind(audit.id).bind(&audit.action).bind(&audit.transport).bind(&audit.bank_id)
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
        sqlx::query(&format!(
            "INSERT INTO {} (id,bank_id,operation,scope,trace_id,span_id,parent_span_id,provider,model,status,
              started_at,ended_at,duration_ms,input_tokens,output_tokens,cached_tokens,total_tokens,thoughts_tokens,
              input,output,error,llm_info,metadata)
             SELECT * FROM jsonb_to_recordset($1) r(
              id uuid,bank_id text,operation text,scope text,trace_id text,span_id text,parent_span_id text,
              provider text,model text,status text,started_at timestamptz,ended_at timestamptz,duration_ms int,
              input_tokens int,output_tokens int,cached_tokens int,total_tokens int,thoughts_tokens int,
              input jsonb,output jsonb,error text,llm_info jsonb,metadata jsonb)
             ON CONFLICT(id) DO NOTHING", s.qualify("llm_requests"),
        )).bind(Json(requests)).execute(&mut *conn).await.map_err(db)?;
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

    /// Discover schemas with rows eligible for the retention sweep.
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
            RetentionTable::AuditLog | RetentionTable::LlmRequests => {
                sqlx::query_scalar("SELECT public.schemas_with_expired_rows($1, 'started_at', $2)")
                    .bind(table.name())
                    .bind(days)
            }
        };
        query.fetch_all(&mut *conn).await.map_err(db)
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
        let name = s.qualify(table.name());
        let sql = match table {
            RetentionTable::AuditLog | RetentionTable::LlmRequests => format!(
                "DELETE FROM {name} WHERE id IN (SELECT id FROM {name} WHERE started_at < $1
                 ORDER BY started_at, id LIMIT $2 FOR UPDATE SKIP LOCKED)",
            ),
            RetentionTable::Operations => prune_operations(&name),
        };
        let mut conn = self.acquire().await?;
        Ok(sqlx::query(&sql)
            .bind(to_pg_time(cutoff)?)
            .bind(limit)
            .execute(&mut *conn)
            .await
            .map_err(db)?
            .rows_affected())
    }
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
