//! Single bounded schema-tagged telemetry queue shared by HTTP and worker.
use super::{AuditRecord, LlmRequest};
use crate::Schema;
use hs_core::{
    Error, Result,
    telemetry::{Telemetry, TraceSink},
};
use serde::Serialize;
use sqlx::PgPool;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot},
    task::JoinHandle,
};

const MAX_ROWS: usize = 200;
const QUEUE_CAPACITY: usize = 2048;
const BYTE_CAPACITY: u32 = 32 * 1024 * 1024;
const FLUSH: Duration = Duration::from_millis(250);

#[derive(Serialize)]
struct MemoryPatch {
    trace_id: String,
    document_id: String,
    memory_ids: Vec<uuid::Uuid>,
}
#[derive(Clone, Copy)]
enum Kind {
    Llm,
    Audit,
    Patch,
}
impl Kind {
    const fn drop_metric(self) -> &'static str {
        match self {
            Self::Audit => "hindsight_audit_log_dropped_total",
            Self::Llm | Self::Patch => "hindsight_llm_trace_dropped_total",
        }
    }
}
struct Entry {
    schema: String,
    kind: Kind,
    row: String,
    _bytes: OwnedSemaphorePermit,
}
enum Pending {
    Entry(Box<Entry>),
    Flush(oneshot::Sender<()>),
}

/// Bounded background writer for audit and LLM request rows (D-035, D-109).
pub(crate) struct ObservabilityWriter {
    sender: Mutex<Option<mpsc::Sender<Pending>>>,
    task: Mutex<Option<JoinHandle<()>>>,
    bytes: Arc<Semaphore>,
    telemetry: Arc<Telemetry>,
}
impl ObservabilityWriter {
    pub(crate) fn start(pool: PgPool, telemetry: Arc<Telemetry>) -> Arc<Self> {
        let (sender, receiver) = mpsc::channel(QUEUE_CAPACITY);
        let task = tokio::spawn(run(pool, telemetry.clone(), receiver));
        Arc::new(Self {
            sender: Mutex::new(Some(sender)),
            task: Mutex::new(Some(task)),
            bytes: Arc::new(Semaphore::new(BYTE_CAPACITY as usize)),
            telemetry,
        })
    }
    fn enqueue_row(&self, schema: &str, kind: Kind, row: &impl Serialize) -> bool {
        let metric = kind.drop_metric();
        let accepted = self.try_enqueue(schema, kind, row).is_some();
        if !accepted {
            self.telemetry.counter(metric, &[], 1);
        }
        accepted
    }
    fn try_enqueue(&self, schema: &str, kind: Kind, row: &impl Serialize) -> Option<()> {
        Schema::new(schema).ok()?;
        // Serialize once for both the actual queue byte charge and SQL JSONB encoding.
        let row = serde_json::to_string(row).ok()?;
        let bytes = u32::try_from(row.len()).ok()?.max(1);
        let permit = self.bytes.clone().try_acquire_many_owned(bytes).ok()?;
        let sender = self
            .sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        sender
            .as_ref()?
            .try_send(Pending::Entry(Box::new(Entry {
                schema: schema.to_owned(),
                kind,
                row,
                _bytes: permit,
            })))
            .ok()
    }
    pub(crate) fn audit(&self, schema: &str, row: &AuditRecord) -> bool {
        self.enqueue_row(schema, Kind::Audit, row)
    }
    pub(crate) async fn flush(&self) -> Result<()> {
        let sender = self
            .sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let Some(sender) = sender else { return Ok(()) };
        let (reply, wait) = oneshot::channel();
        sender
            .send(Pending::Flush(reply))
            .await
            .map_err(|_| Error::Overloaded("Observability writer stopped".into()))?;
        wait.await.map_err(anyhow::Error::from)?;
        Ok(())
    }
    pub(crate) async fn shutdown(&self) -> Result<()> {
        self.sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let task = self
            .task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(task) = task {
            task.await.map_err(anyhow::Error::from)?;
        }
        Ok(())
    }
}
impl TraceSink for ObservabilityWriter {
    fn enqueue(&self, schema: &str, row: LlmRequest) {
        self.enqueue_row(schema, Kind::Llm, &row);
    }
    fn attach_memory_ids(&self, schema: &str, trace: &str, document: &str, ids: &[uuid::Uuid]) {
        self.enqueue_row(
            schema,
            Kind::Patch,
            &MemoryPatch {
                trace_id: trace.to_owned(),
                document_id: document.to_owned(),
                memory_ids: ids.to_vec(),
            },
        );
    }
}
async fn run(pool: PgPool, telemetry: Arc<Telemetry>, mut receiver: mpsc::Receiver<Pending>) {
    let mut batch = Vec::with_capacity(MAX_ROWS);
    while let Some(item) = receiver.recv().await {
        let deadline = tokio::time::Instant::now() + FLUSH;
        match item {
            Pending::Entry(entry) => batch.push(entry),
            Pending::Flush(reply) => {
                let _ = reply.send(());
                continue;
            }
        }
        let mut flush = None;
        while batch.len() < MAX_ROWS {
            match tokio::time::timeout_at(deadline, receiver.recv()).await {
                Ok(Some(Pending::Entry(entry))) => batch.push(entry),
                Ok(Some(Pending::Flush(reply))) => {
                    flush = Some(reply);
                    break;
                }
                _ => break,
            }
        }
        persist(&pool, &telemetry, &batch).await;
        batch.clear();
        if let Some(reply) = flush {
            let _ = reply.send(());
        }
    }
}
#[derive(Default)]
struct Group<'a> {
    llm: Vec<&'a str>,
    audit: Vec<&'a str>,
    patches: Vec<&'a str>,
}
async fn persist(pool: &PgPool, telemetry: &Telemetry, batch: &[Box<Entry>]) {
    let mut groups: BTreeMap<&str, Group<'_>> = BTreeMap::new();
    for entry in batch {
        let group = groups.entry(&entry.schema).or_default();
        match entry.kind {
            Kind::Llm => group.llm.push(&entry.row),
            Kind::Audit => group.audit.push(&entry.row),
            Kind::Patch => group.patches.push(&entry.row),
        }
    }
    for (schema, group) in groups {
        let Ok(schema) = Schema::new(schema) else {
            continue;
        };
        if !group.llm.is_empty()
            && let Err(error) = insert_llm(pool, &schema, &group.llm).await
        {
            tracing::warn!(schema=schema.as_str(),error_type=?error.as_database_error().and_then(sqlx::error::DatabaseError::code),"LLM trace batch write failed");
            telemetry.counter(
                "hindsight_llm_trace_dropped_total",
                &[],
                group.llm.len() as u64,
            );
        }
        if !group.audit.is_empty()
            && let Err(error) = insert_audit(pool, &schema, &group.audit).await
        {
            tracing::warn!(schema=schema.as_str(),error_type=?error.as_database_error().and_then(sqlx::error::DatabaseError::code),"Audit batch write failed");
            telemetry.counter(
                "hindsight_audit_log_dropped_total",
                &[],
                group.audit.len() as u64,
            );
        }
        if !group.patches.is_empty()
            && let Err(error) = attach_memories(pool, &schema, &group.patches).await
        {
            tracing::warn!(schema=schema.as_str(),error_type=?error.as_database_error().and_then(sqlx::error::DatabaseError::code),"LLM trace memory association failed");
            telemetry.counter(
                "hindsight_llm_trace_dropped_total",
                &[],
                group.patches.len() as u64,
            );
        }
    }
}
// Rows are complete JSON values produced by serde_json. Joining with JSON array
// punctuation preserves exact content and avoids parsing/encoding each row twice.
fn batch_json(rows: &[&str]) -> String {
    let capacity = rows.iter().map(|row| row.len()).sum::<usize>() + rows.len() + 2;
    let mut result = String::with_capacity(capacity);
    result.push('[');
    for (index, row) in rows.iter().enumerate() {
        if index != 0 {
            result.push(',');
        }
        result.push_str(row);
    }
    result.push(']');
    result
}
async fn attach_memories(pool: &PgPool, s: &Schema<'_>, patches: &[&str]) -> sqlx::Result<()> {
    sqlx::query(sqlx::AssertSqlSafe(format!("WITH patches AS (SELECT * FROM jsonb_to_recordset($1::jsonb) r(trace_id text,document_id text,memory_ids jsonb)), target AS (SELECT t.id,p.memory_ids FROM {} t JOIN patches p ON p.trace_id=t.trace_id AND t.metadata->>'document_id'=p.document_id ORDER BY t.id FOR UPDATE OF t) UPDATE {} t SET metadata=jsonb_set(t.metadata,'{{memory_ids}}',target.memory_ids) FROM target WHERE t.id=target.id",s.qualify("llm_requests"),s.qualify("llm_requests")))).bind(batch_json(patches)).execute(pool).await?;
    Ok(())
}
async fn insert_llm(pool: &PgPool, s: &Schema<'_>, rows: &[&str]) -> sqlx::Result<()> {
    // D-109: fence by captured bank UUID (legacy timestamp fallback) and row lock. A deleted bank's
    // late calls cannot revive its trace rows, including after recreation.
    sqlx::query(sqlx::AssertSqlSafe(format!("WITH input AS MATERIALIZED (SELECT * FROM jsonb_to_recordset($1::jsonb) r(
      id uuid,bank_id text,operation text,scope text,trace_id text,span_id text,parent_span_id text,
      provider text,model text,status text,started_at timestamptz,ended_at timestamptz,duration_ms int,
      input_tokens int,output_tokens int,cached_tokens int,total_tokens int,thoughts_tokens int,
      input jsonb,output jsonb,error text,llm_info jsonb,metadata jsonb)),
      banks AS MATERIALIZED (SELECT b.bank_id,b.created_at,b.internal_id FROM {} b WHERE b.bank_id IN(SELECT bank_id FROM input) ORDER BY b.bank_id FOR KEY SHARE)
      INSERT INTO {} (id,bank_id,operation,scope,trace_id,span_id,parent_span_id,provider,model,status,
      started_at,ended_at,duration_ms,input_tokens,output_tokens,cached_tokens,total_tokens,thoughts_tokens,input,output,error,llm_info,metadata)
      SELECT i.* FROM input i LEFT JOIN banks b ON b.bank_id=i.bank_id WHERE i.bank_id IS NULL OR (b.bank_id IS NOT NULL AND CASE WHEN i.metadata ? 'bank_internal_id' THEN i.metadata->>'bank_internal_id'=b.internal_id::text ELSE i.started_at>=b.created_at END)
      ON CONFLICT(id) DO NOTHING",s.qualify("banks"),s.qualify("llm_requests")))).bind(batch_json(rows)).execute(pool).await?;
    Ok(())
}
async fn insert_audit(pool: &PgPool, s: &Schema<'_>, rows: &[&str]) -> sqlx::Result<()> {
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {} (id,action,transport,bank_id,started_at,ended_at,request,response,metadata)
      SELECT * FROM jsonb_to_recordset($1::jsonb) r(id uuid,action text,transport text,bank_id text,started_at timestamptz,ended_at timestamptz,request jsonb,response jsonb,metadata jsonb)
      ON CONFLICT(id) DO NOTHING",s.qualify("audit_log")))).bind(batch_json(rows)).execute(pool).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "release benchmark for queue byte accounting and batched serialization"]
    fn benchmark_serialization_once() {
        use serde_json::json;
        use std::{hint::black_box, time::Instant};
        let payload=(0..200).map(|i|json!({"id":i,"input":[{"role":"system","content":"Instructions for extracting facts. ".repeat(300)},{"role":"user","content":"A short document"}],"output":"A model response. ".repeat(30)})).collect::<Vec<_>>();
        let expected = serde_json::to_vec(&payload).unwrap();
        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            for _ in 0..30 {
                for row in &payload {
                    black_box(serde_json::to_vec(row).unwrap().len());
                }
                let batch = serde_json::to_vec(&payload).unwrap();
                assert_eq!(batch, expected);
                black_box(batch);
            }
            old.push(start.elapsed());
            let start = Instant::now();
            for _ in 0..30 {
                let rows = payload
                    .iter()
                    .map(|row| serde_json::to_string(row).unwrap())
                    .collect::<Vec<_>>();
                for row in &rows {
                    black_box(row.len());
                }
                let refs = rows.iter().map(String::as_str).collect::<Vec<_>>();
                let batch = super::batch_json(&refs);
                assert_eq!(batch.as_bytes(), expected);
                black_box(batch);
            }
            new.push(start.elapsed());
        }
        old.sort_unstable();
        new.sort_unstable();
        eprintln!(
            "telemetry 200 x 30 row encoding: {:?} -> {:?}",
            old[2], new[2]
        );
    }
}
