use futures_util::TryStreamExt;
use hs_core::{
    Error, Result, WorkerClaim,
    types::{AsyncOperation, JsonObject, OperationId, OperationStatus},
};
use jiff::Timestamp;
use serde::{Deserialize, Serialize, de::value::StrDeserializer};
use serde_json::Value;
use sqlx::{PgConnection, QueryBuilder, Row, postgres::PgRow, types::Json};

use crate::{
    Page, Paged, PgStore, PgTx, Schema, db, to_pg_time,
    types::{json, moment, optional_json, optional_moment},
};

/// Metadata required to remove terminal operations' native files in the same transaction.
#[derive(sqlx::FromRow)]
pub(crate) struct RetiredOperationFiles {
    pub(crate) bank_id: String,
    operation_id: OperationId,
    pub(crate) export_key: Option<String>,
    file_conversion: bool,
}

pub(crate) const RETIRED_OPERATION_FILES: &str = "bank_id,operation_id,
    CASE WHEN operation_type IN ('export_documents','export_bank') THEN result_metadata->>'storage_key' END AS export_key,
    operation_type='file_convert_retain' AS file_conversion";

pub(crate) async fn remove_native_operation_files_in(
    tx: &mut PgTx,
    s: &Schema<'_>,
    rows: &[RetiredOperationFiles],
) -> Result<()> {
    let mut keys = Vec::new();
    let mut cloud_keys = std::collections::BTreeMap::<&str, Vec<String>>::new();
    for row in rows {
        if let Some(key) = &row.export_key
            && crate::validate_scoped_file_key(s, &row.bank_id, key).is_ok()
        {
            keys.push(key.clone());
            cloud_keys
                .entry(&row.bank_id)
                .or_default()
                .push(key.clone());
        }
        if row.file_conversion {
            keys.push(crate::file_conversion_checkpoint_key(
                s,
                &row.bank_id,
                row.operation_id,
            ));
        }
    }
    for (bank, keys) in cloud_keys {
        PgStore::queue_cloud_cleanup_in(tx, s, bank, &keys).await?;
    }
    if !keys.is_empty() {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE storage_key=ANY($1)",
            s.qualify("file_storage")
        )))
        .bind(keys)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
    }
    Ok(())
}

/// Public operation fields. Task payloads can contain credentials in legacy rows
/// and are never returned through the operations service.
#[derive(Debug, Clone, Serialize)]
pub struct OperationView {
    pub operation_id: OperationId,
    pub operation_type: String,
    pub status: OperationStatus,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub started_at: Option<Timestamp>,
    pub completed_at: Option<Timestamp>,
    pub error_message: Option<String>,
    pub retry_count: i32,
    pub next_retry_at: Option<Timestamp>,
    pub result_metadata: JsonObject,
}
fn view_fields(expose_body: bool) -> String {
    let metadata = if expose_body {
        "result_metadata - 'file_conversion_checkpoint' AS result_metadata"
    } else {
        "CASE WHEN operation_type='webhook_delivery' THEN result_metadata - 'last_response_body' ELSE result_metadata - 'file_conversion_checkpoint' END AS result_metadata"
    };
    format!("{VIEW_COLUMNS},{metadata}")
}

// Only the HTTP compatibility projection reads the known public submission metadata
// of older Rust operations. The general worker view remains payload-free and avoids
// fetching or parsing the potentially large task body.
const VIEW_COLUMNS: &str = "operation_id,operation_type,status,created_at,updated_at,claimed_at,completed_at,error_message,retry_count,next_retry_at";
const LEGACY_HTTP_METADATA: &str = "jsonb_strip_nulls(jsonb_build_object(
    'is_parent',CASE WHEN operation_type='batch_retain' AND task_payload IS NULL THEN true END,
    'items_count',CASE WHEN operation_type='retain' AND jsonb_typeof(task_payload->'contents')='array' THEN jsonb_array_length(task_payload->'contents') END,
    'document_id',CASE WHEN operation_type IN ('retain','file_convert_retain') THEN serialization_key END,
    'original_filename',CASE WHEN operation_type='file_convert_retain' THEN task_payload->>'original_filename' END,
    'mental_model_id',CASE WHEN operation_type='refresh_mental_model' THEN task_payload->>'mental_model_id' END
))";

fn http_view_fields(expose_body: bool) -> String {
    let metadata = if expose_body {
        "result_metadata - 'file_conversion_checkpoint'"
    } else {
        "CASE WHEN operation_type='webhook_delivery' THEN result_metadata - 'last_response_body' ELSE result_metadata - 'file_conversion_checkpoint' END"
    };
    format!("{VIEW_COLUMNS},{LEGACY_HTTP_METADATA} || ({metadata}) AS result_metadata")
}

// Preserve explicitly stored null values and legacy submission fallbacks.
// List responses never expose the arbitrary result metadata or response body.
fn http_list_fields() -> String {
    format!("{VIEW_COLUMNS},{LEGACY_HTTP_METADATA} || coalesce(
        (SELECT jsonb_object_agg(key,value) FROM jsonb_each(result_metadata)
        WHERE key IN ('progress','mental_model_id','outcome','failure_reason','items_count','document_id','original_filename')),
        '{{}}'::jsonb) AS result_metadata")
}

const CHILD_ITEMS_COUNT: &str =
    "CASE WHEN c.result_metadata ? 'items_count' THEN c.result_metadata->'items_count'
    WHEN c.operation_type='retain' AND jsonb_typeof(c.task_payload->'contents')='array'
    THEN to_jsonb(jsonb_array_length(c.task_payload->'contents')) END";

/// Narrow child summary for parent operation responses.
#[derive(Debug, Serialize)]
pub struct OperationChild {
    pub operation_id: OperationId,
    pub status: OperationStatus,
    pub sub_batch_index: Option<Value>,
    pub items_count: Option<Value>,
    pub error_message: Option<String>,
    #[serde(skip_serializing)]
    pub started_at: Option<Timestamp>,
}

/// A pending operation to persist.
#[derive(Clone, Debug)]
pub struct NewOperation {
    pub id: OperationId,
    pub operation_type: String,
    pub payload: Value,
    pub serialization_key: Option<String>,
}

impl NewOperation {
    pub(crate) fn maintenance(bank: &str, kind: &str) -> Self {
        let id = uuid::Uuid::new_v4();
        Self {
            id,
            operation_type: kind.into(),
            serialization_key: Some(kind.into()),
            payload: serde_json::json!({"type":kind,"bank_id":bank,"operation_id":id}),
        }
    }
}

/// Result of a bank-scoped terminal operation deletion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteOperationOutcome {
    Deleted,
    Protected,
    Missing,
}

/// A terminal or retry transition requested by a worker that owns the claim.
#[derive(Clone, Debug)]
pub enum OperationOutcome {
    Completed(JsonObject),
    Failed(String),
    Cancelled(String),
    Retry {
        at: Timestamp,
        message: Option<String>,
        consume_retry: bool,
    },
}

impl PgStore {
    /// Enqueue a task and emit a transaction-bound worker notification.
    ///
    /// # Errors
    ///
    /// Propagates invalid task data and PostgreSQL errors.
    pub async fn insert_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: &NewOperation,
    ) -> Result<AsyncOperation> {
        self.with_bank_commit(s, bank, async |tx| {
            Self::insert_operation_in(tx, s, bank, operation).await
        })
        .await
    }

    /// Enqueue within an existing transaction.
    ///
    /// # Errors
    ///
    /// Rejects null payloads and propagates PostgreSQL errors.
    pub async fn insert_operation_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: &NewOperation,
    ) -> Result<AsyncOperation> {
        let rows =
            insert_operations(tx, s, bank, std::slice::from_ref(operation), None, true).await?;
        decode_operation(
            rows.first()
                .ok_or_else(|| Error::Upstream("Operation insert returned no row".into()))?,
        )
    }

    /// Enqueue a batch under the bank commit lock, returning identities without
    /// retransmitting task bodies. A single notification wakes the worker.
    ///
    /// # Errors
    /// Rejects invalid tasks and propagates PostgreSQL errors.
    pub async fn insert_operations_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operations: &[NewOperation],
    ) -> Result<Vec<OperationId>> {
        insert_operations(tx, s, bank, operations, None, false).await?;
        Ok(operations.iter().map(|operation| operation.id).collect())
    }

    /// Create a parent batch and all runnable document children atomically.
    /// # Errors
    /// Rejects an empty batch and propagates database errors.
    pub async fn insert_batch_retain_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        parent: OperationId,
        children: &[NewOperation],
    ) -> Result<()> {
        Self::insert_batch_retain_receipt_in(tx, s, bank, parent, children)
            .await
            .map(|_| ())
    }

    /// Create or replay a batch retain, returning its persisted accepted item count.
    /// Legacy parent rows can have no count.
    /// # Errors
    /// Rejects an empty batch or conflicting operation ID and propagates database errors.
    pub async fn insert_batch_retain_receipt_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        parent: OperationId,
        children: &[NewOperation],
    ) -> Result<Option<u64>> {
        if children.is_empty() {
            return Err(Error::BadRequest(
                "Batch retain requires at least one document".into(),
            ));
        }
        let table = s.qualify("async_operations");
        let items_count: usize = children
            .iter()
            .map(|child| child.payload["contents"].as_array().map_or(0, Vec::len))
            .sum();
        let inserted = sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(operation_id,bank_id,operation_type,result_metadata) VALUES($1,$2,'batch_retain',jsonb_build_object('is_parent',true,'total_batches',$3::bigint,'items_count',$4::bigint)) ON CONFLICT(operation_id) DO NOTHING")))
            .bind(parent)
            .bind(bank)
            .bind(i64::try_from(children.len()).map_err(anyhow::Error::from)?)
            .bind(i64::try_from(items_count).map_err(anyhow::Error::from)?)
            .execute(&mut **tx).await.map_err(db)?.rows_affected();
        if inserted == 0 {
            let replay: Option<Option<Value>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT result_metadata->'items_count' FROM {table} WHERE operation_id=$1 AND bank_id=$2 AND operation_type='batch_retain' AND task_payload IS NULL")))
                .bind(parent).bind(bank).fetch_optional(&mut **tx).await.map_err(db)?;
            return replay
                .map(|count| count.and_then(|count| count.as_u64()))
                .ok_or_else(|| {
                    Error::Conflict("Operation ID belongs to a different operation".into())
                });
        }
        insert_operations(tx, s, bank, children, Some(parent), false).await?;
        Ok(Some(
            u64::try_from(items_count).map_err(anyhow::Error::from)?,
        ))
    }

    /// Enqueue one knowledge ingest parent and runnable children atomically.
    /// # Errors
    /// Rejects empty batches and propagates database errors.
    pub async fn insert_knowledge_batch_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        parent: OperationId,
        children: &[NewOperation],
    ) -> Result<()> {
        if children.is_empty() {
            return Err(Error::BadRequest(
                "Knowledge batch must contain a child".into(),
            ));
        }
        let table = s.qualify("async_operations");
        let ids: Vec<_> = children
            .iter()
            .flat_map(|child| {
                child.payload["sources"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|source| source["document_id"].as_str())
            })
            .collect();
        let count = i64::try_from(children.len()).map_err(anyhow::Error::from)?;

        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(operation_id,bank_id,operation_type,result_metadata) VALUES($1,$2,'knowledge_ingest',jsonb_build_object('is_parent',true,'total_batches',$3::bigint,'num_sub_batches',$3::bigint,'document_ids',to_jsonb($4::text[])))")))
            .bind(parent).bind(bank).bind(count).bind(&ids).execute(&mut **tx).await.map_err(db)?;
        insert_operations(tx, s, bank, children, Some(parent), false).await?;
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET result_metadata=result_metadata || jsonb_build_object('sub_batch_index',(result_metadata->>'sub_batch_index')::bigint+1,'total_sub_batches',$3::bigint,'document_ids',coalesce((SELECT jsonb_agg(source->>'document_id') FROM jsonb_array_elements(task_payload->'sources') source),'[]'::jsonb)) WHERE bank_id=$1 AND result_metadata @> jsonb_build_object('parent_operation_id',$2::text)")))
            .bind(bank).bind(parent.to_string()).bind(count).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Claim ready tasks in one schema, skipping locked rows and respecting bank-scoped FIFO keys.
    ///
    /// # Errors
    ///
    /// Rejects invalid claim parameters and propagates PostgreSQL errors.
    pub async fn claim_batch(
        &self,
        s: &Schema<'_>,
        worker: &str,
        types: &[String],
        limit: i64,
    ) -> Result<Vec<AsyncOperation>> {
        let names: Vec<_> = types.iter().map(String::as_str).collect();
        self.claim_batch_prioritized(s, worker, &names, limit, &std::collections::BTreeMap::new())
            .await
    }

    /// Claim with optional consolidation bank priority patterns. FIFO serialization
    /// remains bank-scoped, regardless of the priority of its head operation.
    /// # Errors
    /// Rejects invalid claim limits and propagates database errors.
    pub async fn claim_batch_prioritized(
        &self,
        s: &Schema<'_>,
        worker: &str,
        types: &[&str],
        limit: i64,
        priority: &std::collections::BTreeMap<String, i64>,
    ) -> Result<Vec<AsyncOperation>> {
        if worker.is_empty() || !(1..=1000).contains(&limit) {
            return Err(Error::BadRequest("Invalid worker claim parameters".into()));
        }
        let table = s.qualify("async_operations");
        let mut conn = self.acquire().await?;
        // Keep the measured-equivalent serialization predicate, while the
        // common unprioritized path can use a plain FIFO order and three binds.
        let order = if priority.is_empty() {
            "a.created_at,a.operation_id"
        } else {
            "CASE WHEN a.operation_type='consolidation' THEN coalesce((SELECT max(p.value::bigint) FROM jsonb_each_text($4::jsonb) p WHERE p.key<>'*' AND a.bank_id LIKE replace(p.key,'*','%')),($4::jsonb->>'*')::bigint,1) ELSE 1 END DESC,a.created_at,a.operation_id"
        };
        let sql = format!(
            "WITH ready AS (
               SELECT a.operation_id FROM {table} a
               WHERE a.status='pending' AND a.task_payload IS NOT NULL
                 AND (a.next_retry_at IS NULL OR a.next_retry_at <= now())
                 AND (cardinality($2::text[])=0 OR a.operation_type=ANY($2))
                 AND ((a.serialization_key IS NULL AND a.operation_type<>'consolidation') OR NOT EXISTS (
                    SELECT 1 FROM {table} p WHERE p.bank_id=a.bank_id AND
                    coalesce(p.serialization_key,CASE WHEN p.operation_type='consolidation' THEN 'consolidation' END)=
                    coalesce(a.serialization_key,CASE WHEN a.operation_type='consolidation' THEN 'consolidation' END)
                    AND (p.status='processing' OR (p.status='pending' AND p.task_payload IS NOT NULL
                     AND (p.created_at,p.operation_id)<(a.created_at,a.operation_id)))
                 ))
               ORDER BY {order} LIMIT $3 FOR UPDATE OF a SKIP LOCKED
             ), claimed AS (
               UPDATE {table} a SET status='processing',worker_id=$1,claimed_at=clock_timestamp(),
                updated_at=clock_timestamp() FROM ready WHERE a.operation_id=ready.operation_id RETURNING a.*
             ) SELECT * FROM claimed ORDER BY created_at,operation_id"
        );
        let query = sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(worker)
            .bind(types)
            .bind(limit);
        let query = if priority.is_empty() {
            query
        } else {
            query.bind(Json(priority))
        };
        let rows = query.fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter().map(decode_operation).collect()
    }

    /// Apply a guarded transition to an operation still owned by the worker.
    ///
    /// # Errors
    ///
    /// Propagates invalid values and database errors.
    pub async fn finish_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        worker: &str,
        outcome: &OperationOutcome,
    ) -> Result<bool> {
        self.finish_claim_in_scope(
            s,
            bank,
            id,
            worker,
            None,
            outcome.clone(),
            JsonObject::new(),
        )
        .await
    }

    /// Apply an exact worker transition, consuming its result and metadata.
    /// # Errors
    /// Propagates database and timestamp errors.
    pub async fn finish_owned_claim(
        &self,
        s: &Schema<'_>,
        bank: &str,
        claim: &WorkerClaim,
        outcome: OperationOutcome,
        metadata: JsonObject,
    ) -> Result<bool> {
        self.finish_claim_in_scope(
            s,
            bank,
            claim.operation_id,
            &claim.worker_id,
            Some(claim.claimed_at),
            outcome,
            metadata,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)] // Legacy completion and fenced worker completion share one transition.
    async fn finish_claim_in_scope(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        worker: &str,
        claimed_at: Option<Timestamp>,
        outcome: OperationOutcome,
        mut metadata: JsonObject,
    ) -> Result<bool> {
        let (status, message, retry_at, consume) = match outcome {
            OperationOutcome::Completed(result) => {
                if metadata.is_empty() {
                    metadata = result;
                } else {
                    metadata.extend(result);
                }
                ("completed", None, None, false)
            }
            OperationOutcome::Failed(message) => ("failed", Some(message), None, false),
            OperationOutcome::Cancelled(message) => ("cancelled", Some(message), None, false),
            OperationOutcome::Retry {
                at,
                message,
                consume_retry,
            } => {
                if consume_retry && let Some(message) = &message {
                    metadata.insert("last_retry_error".into(), Value::String(message.clone()));
                }
                ("pending", message, Some(to_pg_time(at)?), consume_retry)
            }
        };
        let expected = claimed_at.map(to_pg_time).transpose()?;
        self.with_bank_commit(s,bank,async |tx| {
            let table=s.qualify("async_operations");
            let parent:Option<Option<String>>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status=$4,result_metadata=result_metadata || $5::jsonb,error_message=$6,
                next_retry_at=$7,retry_count=retry_count+CASE WHEN $8 THEN 1 ELSE 0 END,
                claimed_at=CASE WHEN $4='pending' THEN NULL ELSE claimed_at END,
                worker_id=CASE WHEN $4='pending' THEN NULL ELSE worker_id END,
                completed_at=CASE WHEN $4='pending' THEN NULL ELSE clock_timestamp() END,
                updated_at=clock_timestamp()
                WHERE bank_id=$1 AND operation_id=$2 AND worker_id=$3 AND status='processing'
                AND ($9::timestamptz IS NULL OR claimed_at=$9)
                AND NOT ($4='completed' AND operation_type IN ('retain','batch_retain','file_convert_retain') AND coalesce(result_metadata->'retain_ann_pending','{{}}'::jsonb) <> '{{}}'::jsonb)
                RETURNING result_metadata->>'parent_operation_id'")))
                .bind(bank).bind(id).bind(worker).bind(status).bind(Json(metadata)).bind(message).bind(retry_at).bind(consume).bind(expected).fetch_optional(&mut **tx).await.map_err(db)?;
            let Some(parent)=parent else { return Ok(false) };
            if status != "pending" { update_parent(tx,s,bank,parent.as_deref()).await?; }
            Ok(true)
        }).await
    }

    /// Check whether a stamped worker claim is still owned.
    /// # Errors
    /// Propagates database and timestamp errors.
    pub async fn worker_claim_is_live(
        &self,
        s: &Schema<'_>,
        bank: &str,
        claim: &WorkerClaim,
    ) -> Result<bool> {
        let mut conn = self.acquire().await?;
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND operation_id=$2 AND status='processing' AND worker_id=$3 AND claimed_at=$4)",s.qualify("async_operations"))))
            .bind(bank).bind(claim.operation_id).bind(&claim.worker_id).bind(to_pg_time(claim.claimed_at)?).fetch_one(&mut *conn).await.map_err(db)
    }

    /// Complete a claim and store its result.
    ///
    /// Returns false if the claim is no longer owned or the retain ANN refresh
    /// is pending (D-067). The worker must retry the latter claim.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn complete_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        worker: &str,
        result: JsonObject,
    ) -> Result<bool> {
        self.finish_claim_in_scope(
            s,
            bank,
            id,
            worker,
            None,
            OperationOutcome::Completed(result),
            JsonObject::new(),
        )
        .await
    }

    /// Mark a claim as failed.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn fail_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        worker: &str,
        error: String,
    ) -> Result<bool> {
        self.finish_claim_in_scope(
            s,
            bank,
            id,
            worker,
            None,
            OperationOutcome::Failed(error),
            JsonObject::new(),
        )
        .await
    }

    /// Requeue a worker claim at the requested retry time.
    ///
    /// # Errors
    ///
    /// Propagates database and timestamp errors.
    pub async fn retry_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        worker: &str,
        at: Timestamp,
    ) -> Result<bool> {
        self.finish_claim_in_scope(
            s,
            bank,
            id,
            worker,
            None,
            OperationOutcome::Retry {
                at,
                message: None,
                consume_retry: true,
            },
            JsonObject::new(),
        )
        .await
    }

    /// Cancel an operation that is pending or processing.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn cancel_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<bool> {
        self.with_bank_commit(s,bank,async |tx| {
            let table=s.qualify("async_operations");
            let row=sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='cancelled',next_retry_at=NULL,completed_at=clock_timestamp(),updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2 AND status IN ('pending','processing') RETURNING operation_type,result_metadata->>'parent_operation_id' AS parent_id,result_metadata @> '{{\"is_parent\":true}}'::jsonb AS is_parent")))
                .bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
            let Some(row)=row else { return Ok(false) };
            if row.try_get::<String,_>("operation_type").map_err(db)? == "batch_retain" || row.try_get::<bool,_>("is_parent").map_err(db)? {
                sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='cancelled',next_retry_at=NULL,completed_at=clock_timestamp(),updated_at=clock_timestamp() WHERE bank_id=$1 AND result_metadata @> jsonb_build_object('parent_operation_id',$2::text) AND status IN ('pending','processing')")))
                    .bind(bank).bind(id.to_string()).execute(&mut **tx).await.map_err(db)?;
            }
            update_parent(tx,s,bank,row.try_get::<Option<String>,_>("parent_id").map_err(db)?.as_deref()).await?;
            Ok(true)
        }).await
    }

    /// Requeue a failed, cancelled or deferred operation, preserving checkpoints.
    /// For a payload-less batch parent, revive only incomplete runnable children.
    /// # Errors
    /// Propagates storage errors.
    pub async fn retry_operation_now(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<bool> {
        self.with_bank_commit(s,bank,async |tx| {
            let table = s.qualify("async_operations");
            let reset = "SET status='pending',worker_id=NULL,claimed_at=NULL,next_retry_at=NULL,retry_count=0,error_message=NULL,completed_at=NULL,updated_at=clock_timestamp()";
            let retryable = "task_payload IS NOT NULL AND (status IN ('failed','cancelled') OR (status='pending' AND next_retry_at>now()))";
            let row: Option<Option<String>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("UPDATE {table} {reset} WHERE bank_id=$1 AND operation_id=$2 AND {retryable} RETURNING result_metadata->>'parent_operation_id'")))
                .bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
            if let Some(parent) = row {
                if let Some(parent) = parent.and_then(|parent| uuid::Uuid::parse_str(&parent).ok()) {
                    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} {reset} WHERE bank_id=$1 AND operation_id=$2 AND (operation_type='batch_retain' OR result_metadata @> '{{\"is_parent\":true}}'::jsonb) AND task_payload IS NULL AND status IN ('failed','cancelled')")))
                        .bind(bank).bind(parent).execute(&mut **tx).await.map_err(db)?;
                }
            } else {
                let parent: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {table} WHERE bank_id=$1 AND operation_id=$2 AND (operation_type='batch_retain' OR result_metadata @> '{{\"is_parent\":true}}'::jsonb) AND task_payload IS NULL)")))
                    .bind(bank).bind(id).fetch_one(&mut **tx).await.map_err(db)?;
                if !parent { return Ok(false); }
                sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} {reset} WHERE bank_id=$1 AND result_metadata @> jsonb_build_object('parent_operation_id',$2::text) AND {retryable}")))
                    .bind(bank).bind(id.to_string()).execute(&mut **tx).await.map_err(db)?;
                let revived = sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} {reset} WHERE bank_id=$1 AND operation_id=$2 AND EXISTS(SELECT 1 FROM {table} child WHERE child.bank_id=$1 AND child.result_metadata @> jsonb_build_object('parent_operation_id',$3::text) AND child.status<>'completed' AND child.task_payload IS NOT NULL)")))
                    .bind(bank).bind(id).bind(id.to_string()).execute(&mut **tx).await.map_err(db)?.rows_affected();
                if revived == 0 { return Ok(false); }
            }
            notify_work(tx,s).await?;
            Ok(true)
        }).await
    }

    /// Delete a terminal operation. Preserve children of an active batch.
    /// # Errors
    /// Propagates storage errors.
    pub async fn delete_terminal_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<DeleteOperationOutcome> {
        self.delete_terminal_operation_with_archive(s, bank, id)
            .await
            .map(|(outcome, _)| outcome)
    }

    /// Delete a terminal operation and its native files, returning any cloud export key.
    /// # Errors
    /// Propagates storage errors.
    pub async fn delete_terminal_operation_with_archive(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<(DeleteOperationOutcome, Option<String>)> {
        self.with_bank_commit(s,bank,async |tx| {
            let table=s.qualify("async_operations");
            let deleted:Option<RetiredOperationFiles>=sqlx::query_as(sqlx::AssertSqlSafe(format!("DELETE FROM {table} o WHERE o.bank_id=$1 AND o.operation_id=$2 AND o.status IN ('completed','failed','cancelled') AND NOT EXISTS(SELECT 1 FROM {table} p WHERE p.bank_id=o.bank_id AND p.operation_id::text=o.result_metadata->>'parent_operation_id' AND p.status IN ('pending','processing')) RETURNING {RETIRED_OPERATION_FILES}")))
                .bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
            if let Some(row)=deleted {
                remove_native_operation_files_in(tx,s,std::slice::from_ref(&row)).await?;
                let key=if self.native_file_storage { None } else { row.export_key };
                return Ok((DeleteOperationOutcome::Deleted,key));
            }
            let exists:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {table} WHERE bank_id=$1 AND operation_id=$2)" ))).bind(bank).bind(id).fetch_one(&mut **tx).await.map_err(db)?;
            Ok((if exists { DeleteOperationOutcome::Protected } else { DeleteOperationOutcome::Missing },None))
        }).await
    }

    /// Read a batch's children in stable submission order.
    /// # Errors
    /// Propagates storage and row decoding errors.
    pub async fn operation_children(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        page: Page,
    ) -> Result<Paged<AsyncOperation>> {
        let rows = self.operation_child_rows(s, bank, id, page, "*").await?;
        Ok(page.finish(rows.iter().map(decode_operation).collect::<Result<_>>()?))
    }

    /// List children without loading their private task payloads.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn operation_child_views(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        page: Page,
        expose_body: bool,
    ) -> Result<Paged<OperationView>> {
        let rows = self
            .operation_child_rows(s, bank, id, page, &view_fields(expose_body))
            .await?;
        Ok(page.finish(
            rows.iter()
                .map(decode_operation_view)
                .collect::<Result<_>>()?,
        ))
    }

    async fn operation_child_rows(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        page: Page,
        projection: &str,
    ) -> Result<Vec<PgRow>> {
        let mut conn = self.acquire().await?;
        let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT {projection} FROM {} WHERE bank_id=$1 AND result_metadata @> jsonb_build_object('parent_operation_id',$2::text) ORDER BY created_at,operation_id LIMIT $3 OFFSET $4",s.qualify("async_operations"))))
            .bind(bank).bind(id.to_string()).bind(page.limit+1).bind(page.offset).fetch_all(&mut *conn).await.map_err(db)?;
        Ok(rows)
    }

    /// Load the live consolidation payload, including a persisted round outcome.
    /// # Errors
    /// Rejects missing or invalid tasks and propagates database errors.
    pub async fn consolidation_task_payload(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<(OperationStatus, Value)> {
        let row = self
            .operation_row(s, bank, id, "operation_type,status,task_payload")
            .await?
            .ok_or(Error::Cancelled)?;
        if row.try_get::<&str, _>("operation_type").map_err(db)? != "consolidation" {
            return Err(Error::BadRequest("Operation is not consolidation".into()));
        }
        let payload = optional_json(&row, "task_payload")?
            .ok_or_else(|| Error::BadRequest("Consolidation operation has no payload".into()))?;
        Ok((decode_status(&row)?, payload))
    }

    /// Fetch a bank-scoped operation.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn get_operation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<Option<AsyncOperation>> {
        self.operation_row(s, bank, id, "*")
            .await?
            .as_ref()
            .map(decode_operation)
            .transpose()
    }

    /// Read a single operation without transferring its task payload.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn get_operation_view(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        expose_body: bool,
    ) -> Result<Option<OperationView>> {
        self.operation_row(s, bank, id, &view_fields(expose_body))
            .await?
            .as_ref()
            .map(decode_operation_view)
            .transpose()
    }

    /// Read a public operation and its child summaries in one statement snapshot.
    /// # Errors
    /// Propagates storage and decoding errors.
    pub async fn operation_http_detail(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        expose_body: bool,
    ) -> Result<Option<(OperationView, Option<Vec<OperationChild>>)>> {
        let table = s.qualify("async_operations");
        let fields = http_view_fields(expose_body);
        // Stream the narrow child rows alongside the parent. A JSON aggregate of
        // all children was slower and required building the entire array in PostgreSQL.
        let sql = format!("WITH parent AS MATERIALIZED (SELECT {fields} FROM {table}
            WHERE bank_id=$1 AND operation_id=$2)
            SELECT p.*, NULL::jsonb AS sub_batch_index, NULL::jsonb AS items_count, true AS root
            FROM parent p
            UNION ALL
            SELECT c.operation_id,NULL,c.status,c.created_at,NULL,c.claimed_at,NULL,c.error_message,
                NULL,NULL,NULL,c.result_metadata->'sub_batch_index',{CHILD_ITEMS_COUNT},false
            FROM {table} c JOIN parent p ON
                (p.operation_type='batch_retain' OR p.result_metadata @> '{{\"is_parent\":true}}'::jsonb)
            WHERE c.bank_id=$1 AND c.result_metadata @> jsonb_build_object('parent_operation_id',$2::uuid::text)
            ORDER BY root DESC,created_at,operation_id");
        let mut conn = self.acquire().await?;
        let mut rows = sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(bank)
            .bind(id)
            .fetch(&mut *conn);
        let Some(row) = rows.try_next().await.map_err(db)? else {
            return Ok(None);
        };
        let parent = decode_operation_view(&row)?;
        let is_parent = parent.operation_type == "batch_retain"
            || parent
                .result_metadata
                .get("is_parent")
                .and_then(Value::as_bool)
                == Some(true);
        let children = if is_parent {
            let mut children = Vec::new();
            while let Some(row) = rows.try_next().await.map_err(db)? {
                children.push(decode_child(&row)?);
            }
            Some(children)
        } else {
            None
        };
        Ok(Some((parent, children)))
    }

    /// Check an operation's existence without loading its task or result metadata.
    /// # Errors
    /// Propagates database errors.
    pub async fn operation_exists(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<bool> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND operation_id=$2)",
            s.qualify("async_operations")
        )))
        .bind(bank)
        .bind(id)
        .fetch_one(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }

    /// Stream child summaries in creation order using one statement snapshot.
    /// # Errors
    /// Propagates storage and decoding errors.
    #[cfg(test)]
    async fn operation_http_children(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
    ) -> Result<Vec<OperationChild>> {
        let mut conn = self.acquire().await?;
        let sql = format!("SELECT operation_id,status,claimed_at,error_message,
            result_metadata->'sub_batch_index' AS sub_batch_index,
            {CHILD_ITEMS_COUNT} AS items_count
            FROM {} c WHERE bank_id=$1 AND result_metadata @> jsonb_build_object('parent_operation_id',$2::text)
            ORDER BY created_at,operation_id", s.qualify("async_operations"));
        let mut rows = sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(bank)
            .bind(id.to_string())
            .fetch(&mut *conn);
        let mut children = Vec::new();
        while let Some(row) = rows.try_next().await.map_err(db)? {
            children.push(decode_child(&row)?);
        }
        Ok(children)
    }

    async fn operation_row(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: OperationId,
        projection: &str,
    ) -> Result<Option<PgRow>> {
        let mut conn = self.acquire().await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT {projection} FROM {} WHERE bank_id=$1 AND operation_id=$2",
            s.qualify("async_operations")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)
    }

    /// List operations ordered by creation time and identity.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn list_operations(
        &self,
        s: &Schema<'_>,
        bank: &str,
        status: Option<OperationStatus>,
        page: Page,
    ) -> Result<Paged<AsyncOperation>> {
        self.list_operations_filtered(s, bank, status, None, page)
            .await
    }

    /// List bank operations with status and type filters.
    /// # Errors
    /// Propagates storage and decoding errors.
    pub async fn list_operations_filtered(
        &self,
        s: &Schema<'_>,
        bank: &str,
        status: Option<OperationStatus>,
        kind: Option<&str>,
        page: Page,
    ) -> Result<Paged<AsyncOperation>> {
        let rows = self
            .filtered_operation_rows(s, bank, status, kind, page, "*")
            .await?;
        Ok(page.finish(rows.iter().map(decode_operation).collect::<Result<_>>()?))
    }

    /// List public operation fields, excluding private task payloads.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn list_operation_views(
        &self,
        s: &Schema<'_>,
        bank: &str,
        status: Option<OperationStatus>,
        kind: Option<&str>,
        page: Page,
        expose_body: bool,
    ) -> Result<Paged<OperationView>> {
        let rows = self
            .filtered_operation_rows(s, bank, status, kind, page, &view_fields(expose_body))
            .await?;
        Ok(page.finish(
            rows.iter()
                .map(decode_operation_view)
                .collect::<Result<_>>()?,
        ))
    }

    /// Read an exact filtered count and one page from the same database snapshot (D-098).
    ///
    /// # Errors
    /// Propagates database and row decoding errors.
    pub async fn operation_http_page(
        &self,
        s: &Schema<'_>,
        bank: &str,
        status: Option<&str>,
        kind: Option<&str>,
        exclude_parents: bool,
        page: Page,
    ) -> Result<(i64, Vec<OperationView>)> {
        let table = s.qualify("async_operations");
        let predicate = "bank_id=$1 AND ($2::text IS NULL OR status=$2) AND ($3::text IS NULL OR operation_type=$3) AND (NOT $4 OR (operation_type<>'batch_retain' AND NOT result_metadata @> '{\"is_parent\":true}'::jsonb))";
        let fields = http_list_fields();
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT c.total,p.*,p.operation_id IS NOT NULL AS present FROM
            (SELECT count(*) AS total FROM {table} WHERE {predicate}) c
            LEFT JOIN (SELECT {fields} FROM {table} WHERE {predicate}
                ORDER BY created_at DESC,operation_id DESC LIMIT $5 OFFSET $6) p ON true
            ORDER BY p.created_at DESC,p.operation_id DESC"
        )))
        .bind(bank)
        .bind(status)
        .bind(kind)
        .bind(exclude_parents)
        .bind(page.limit)
        .bind(page.offset)
        .fetch_all(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        let page = crate::http_reads::decode_counted_page(&rows, decode_operation_view)?;
        Ok((page.total, page.items))
    }

    async fn filtered_operation_rows(
        &self,
        s: &Schema<'_>,
        bank: &str,
        status: Option<OperationStatus>,
        kind: Option<&str>,
        page: Page,
        projection: &str,
    ) -> Result<Vec<PgRow>> {
        let mut conn = self.acquire().await?;
        let mut query = QueryBuilder::new(format!(
            "SELECT {projection} FROM {} WHERE bank_id=",
            s.qualify("async_operations")
        ));
        query.push_bind(bank);
        if let Some(status) = status {
            query.push(" AND status=").push_bind(status_text(status));
        }
        if let Some(kind) = kind {
            query.push(" AND operation_type=").push_bind(kind);
        }
        query
            .push(" ORDER BY created_at DESC,operation_id DESC LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        query.build().fetch_all(&mut *conn).await.map_err(db)
    }

    /// Move this worker's surviving processing operations back to pending at startup.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn recover_own_tasks(&self, s: &Schema<'_>, worker: &str) -> Result<u64> {
        let mut conn = self.acquire().await?;
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET status='pending',worker_id=NULL,claimed_at=NULL,updated_at=clock_timestamp()
             WHERE worker_id=$1 AND status='processing'", s.qualify("async_operations"),
        ))).bind(worker).execute(&mut *conn).await.map_err(db)?.rows_affected())
    }
}

pub(crate) async fn update_parent(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    parent: Option<&str>,
) -> Result<()> {
    let Some(parent) = parent.and_then(|id| uuid::Uuid::parse_str(id).ok()) else {
        return Ok(());
    };
    let table = s.qualify("async_operations");
    let parent_kind:Option<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT operation_type FROM {table} WHERE bank_id=$1 AND operation_id=$2 AND (operation_type='batch_retain' OR result_metadata @> '{{\"is_parent\":true}}'::jsonb) AND status IN ('pending','processing') FOR UPDATE")))
        .bind(bank).bind(parent).fetch_optional(&mut *conn).await.map_err(db)?;
    let Some(parent_kind) = parent_kind else {
        return Ok(());
    };
    let child_filter = "bank_id=$1 AND result_metadata @> $2::jsonb";
    let parent_key = Json(serde_json::json!({"parent_operation_id":parent}));
    // An active child short-circuits the materialized aggregate. The final
    // update only reads sibling rows once and transfers three error messages.
    let (total, failures, cancelled, messages, units, extraction_errors): (i64, i64, i64, Vec<String>, i64, i64) = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "WITH active AS MATERIALIZED (
            SELECT EXISTS(SELECT 1 FROM {table} WHERE {child_filter} AND status IN ('pending','processing')) AS found
         ), children AS MATERIALIZED (
            SELECT status,error_message,created_at,operation_id,result_metadata FROM {table}
            WHERE {child_filter} AND NOT (SELECT found FROM active)
         )
         SELECT count(*),count(*) FILTER (WHERE status='failed'),count(*) FILTER (WHERE status='cancelled'),
            ARRAY(SELECT error_message FROM children WHERE status='failed' AND error_message IS NOT NULL
              ORDER BY created_at,operation_id LIMIT 3),
            coalesce(sum(CASE WHEN jsonb_typeof(result_metadata->'unit_ids_count')='number' THEN (result_metadata->>'unit_ids_count')::bigint ELSE 0 END),0)::bigint,
            coalesce(sum(CASE WHEN jsonb_typeof(result_metadata->'extraction_errors_count')='number' THEN (result_metadata->>'extraction_errors_count')::bigint ELSE 0 END),0)::bigint
         FROM children"
    ))).bind(bank).bind(parent_key).fetch_one(&mut *conn).await.map_err(db)?;
    if total == 0 {
        return Ok(());
    }
    let (status, error) = if failures > 0 {
        let messages = messages.join("; ");
        (
            "failed",
            Some(format!(
                "{failures} sub-batch(es) failed{}",
                if messages.is_empty() {
                    String::new()
                } else {
                    format!(": {messages}")
                }
            )),
        )
    } else if cancelled > 0 {
        ("cancelled", None)
    } else {
        ("completed", None)
    };
    let metadata = if parent_kind == "batch_retain" {
        serde_json::json!({"is_parent":true,"unit_ids_count":units,"extraction_errors_count":extraction_errors})
    } else {
        serde_json::json!({})
    };
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status=$3,error_message=$4,result_metadata=result_metadata || $5::jsonb,completed_at=clock_timestamp(),updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2 AND status IN ('pending','processing')")))
        .bind(bank).bind(parent).bind(status).bind(error).bind(Json(metadata)).execute(conn).await.map_err(db)?;
    Ok(())
}

async fn insert_operations(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    operations: &[NewOperation],
    parent: Option<OperationId>,
    return_row: bool,
) -> Result<Vec<PgRow>> {
    if operations.is_empty() {
        return Ok(Vec::new());
    }
    if operations
        .iter()
        .any(|operation| operation.payload.is_null() || operation.operation_type.is_empty())
    {
        return Err(Error::BadRequest(
            "An operation needs a type and non-null payload".into(),
        ));
    }
    let ids: Vec<_> = operations.iter().map(|operation| operation.id).collect();
    let types: Vec<_> = operations
        .iter()
        .map(|operation| operation.operation_type.as_str())
        .collect();
    let payloads: Vec<_> = operations
        .iter()
        .map(|operation| Json(&operation.payload))
        .collect();
    let keys: Vec<_> = operations
        .iter()
        .map(|operation| operation.serialization_key.as_deref())
        .collect();
    let table = s.qualify("async_operations");
    let projection = if return_row {
        "RETURNING *) SELECT inserted.* FROM inserted CROSS JOIN (SELECT pg_notify('hs_work',$7)) notified"
    } else {
        ") SELECT pg_notify('hs_work',$7)"
    };
    let sql = format!(
        "WITH base AS MATERIALIZED (
            SELECT greatest(clock_timestamp(),(SELECT max(created_at) FROM {table} WHERE bank_id=$1)) AS at
         ), inserted AS (
         INSERT INTO {table} (operation_id,bank_id,operation_type,task_payload,serialization_key,created_at,updated_at,result_metadata)
         SELECT id,$1,kind,payload,key,base.at + position * interval '1 microsecond',base.at + position * interval '1 microsecond',
           CASE WHEN $6::uuid IS NULL THEN '{{}}'::jsonb ELSE jsonb_build_object('parent_operation_id',$6::text,'sub_batch_index',position-1) END
         FROM unnest($2::uuid[],$3::text[],$4::jsonb[],$5::text[]) WITH ORDINALITY AS input(id,kind,payload,key,position)
         CROSS JOIN base {projection}"
    );
    let query = sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
        .bind(bank)
        .bind(ids)
        .bind(types)
        .bind(payloads)
        .bind(keys)
        .bind(parent)
        .bind(s.as_str());
    let rows = if return_row {
        query.fetch_all(&mut **tx).await.map_err(db)?
    } else {
        query.execute(&mut **tx).await.map_err(db)?;
        Vec::new()
    };
    Ok(rows)
}

pub(crate) async fn notify_work(conn: &mut PgConnection, s: &Schema<'_>) -> Result<()> {
    sqlx::query("SELECT pg_notify('hs_work',$1)")
        .bind(s.as_str())
        .execute(conn)
        .await
        .map_err(db)?;
    Ok(())
}

fn status_text(value: OperationStatus) -> &'static str {
    match value {
        OperationStatus::Pending => "pending",
        OperationStatus::Processing => "processing",
        OperationStatus::Completed => "completed",
        OperationStatus::Failed => "failed",
        OperationStatus::Cancelled => "cancelled",
    }
}

fn decode_child(row: &PgRow) -> Result<OperationChild> {
    Ok(OperationChild {
        operation_id: row.try_get("operation_id").map_err(db)?,
        status: decode_status(row)?,
        sub_batch_index: optional_json(row, "sub_batch_index")?,
        items_count: optional_json(row, "items_count")?,
        error_message: row.try_get("error_message").map_err(db)?,
        started_at: optional_moment(row, "claimed_at")?,
    })
}

fn decode_status(row: &PgRow) -> Result<OperationStatus> {
    let raw_status: &str = row.try_get("status").map_err(db)?;
    OperationStatus::deserialize(StrDeserializer::<serde::de::value::Error>::new(raw_status))
        .map_err(|error| Error::Db(Box::new(error)))
}

fn decode_operation_view(row: &PgRow) -> Result<OperationView> {
    let operation_type: String = row.try_get("operation_type").map_err(db)?;
    let result_metadata: JsonObject = json(row, "result_metadata")?;
    Ok(OperationView {
        operation_id: row.try_get("operation_id").map_err(db)?,
        operation_type,
        status: decode_status(row)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
        started_at: optional_moment(row, "claimed_at")?,
        completed_at: optional_moment(row, "completed_at")?,
        error_message: row.try_get("error_message").map_err(db)?,
        retry_count: row.try_get("retry_count").map_err(db)?,
        next_retry_at: optional_moment(row, "next_retry_at")?,
        result_metadata,
    })
}

fn decode_operation(row: &PgRow) -> Result<AsyncOperation> {
    Ok(AsyncOperation {
        operation_id: row.try_get("operation_id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        operation_type: row.try_get("operation_type").map_err(db)?,
        status: decode_status(row)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
        completed_at: optional_moment(row, "completed_at")?,
        error_message: row.try_get("error_message").map_err(db)?,
        result_metadata: json(row, "result_metadata")?,
        worker_id: row.try_get("worker_id").map_err(db)?,
        claimed_at: optional_moment(row, "claimed_at")?,
        retry_count: row.try_get("retry_count").map_err(db)?,
        task_payload: optional_json(row, "task_payload")?,
        next_retry_at: optional_moment(row, "next_retry_at")?,
        serialization_key: row.try_get("serialization_key").map_err(db)?,
    })
}

#[cfg(test)]
mod http_pass_benchmark {
    use super::*;
    use hs_core::config::HindsightConfig;
    use std::time::Instant;

    #[tokio::test]
    #[ignore = "release benchmark with disposable PostgreSQL 18"]
    async fn benchmark_http_operation_reads() {
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_http_bench_{}", uuid::Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let table = schema.qualify("async_operations");
        let parent = uuid::Uuid::new_v4();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,status,created_at,task_payload,result_metadata)
            SELECT 'bank','retain',CASE WHEN i%3=0 THEN 'pending' ELSE 'completed' END,
              now()+i*interval '1 second',jsonb_build_object('contents',jsonb_build_array(repeat(md5(i::text),64))),
              jsonb_build_object('parent_operation_id',CASE WHEN i<=2500 THEN $1::text ELSE 'other' END,'sub_batch_index',i,'details',repeat(md5(i::text),64))
            FROM generate_series(1,20000)i")))
            .bind(parent.to_string()).execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
            .execute(store.pool())
            .await
            .unwrap();
        bench_page(&store, &schema).await;
        bench_children(&store, &schema, parent).await;
        store
            .insert_operation(
                &schema,
                "bank",
                &NewOperation {
                    id: parent,
                    operation_type: "batch_retain".into(),
                    payload: serde_json::json!({}),
                    serialization_key: None,
                },
            )
            .await
            .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET claimed_at=created_at WHERE result_metadata @> jsonb_build_object('parent_operation_id',$1::text) AND status='completed'")))
            .bind(parent.to_string()).execute(store.pool()).await.unwrap();
        bench_parent_detail(&store, &schema, parent).await;
        bench_hooks(&store, &schema).await;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    async fn bench_page(store: &PgStore, schema: &Schema<'_>) {
        let table = schema.qualify("async_operations");
        let fields = http_list_fields();
        let mut baseline = Vec::new();
        let mut candidate = Vec::new();
        for round in 0..13 {
            let mut expected = None;
            for old in [true, false] {
                let start = Instant::now();
                let (count, rows) = if old {
                    let mut tx = store.pool().begin().await.unwrap();
                    sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                        .execute(&mut *tx)
                        .await
                        .unwrap();
                    let count = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                        "SELECT count(*) FROM {table} WHERE bank_id='bank' AND status='completed'"
                    )))
                    .fetch_one(&mut *tx)
                    .await
                    .unwrap();
                    let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT {fields} FROM {table} WHERE bank_id='bank' AND status='completed' ORDER BY created_at DESC,operation_id DESC LIMIT 100 OFFSET 0"))).fetch_all(&mut *tx).await.unwrap();
                    tx.commit().await.unwrap();
                    (
                        count,
                        rows.iter()
                            .map(decode_operation_view)
                            .collect::<Result<Vec<_>>>()
                            .unwrap(),
                    )
                } else {
                    store
                        .operation_http_page(
                            schema,
                            "bank",
                            Some("completed"),
                            None,
                            false,
                            Page::new(0, 100).unwrap(),
                        )
                        .await
                        .unwrap()
                };
                let elapsed = start.elapsed();
                let value = (count, serde_json::to_value(rows).unwrap());
                if old {
                    expected = Some(value);
                    if round > 1 {
                        baseline.push(elapsed);
                    }
                } else {
                    assert_eq!(Some(value), expected);
                    if round > 1 {
                        candidate.push(elapsed);
                    }
                }
            }
        }
        baseline.sort();
        candidate.sort();
        eprintln!(
            "13 operation page client median: {:?} -> {:?}",
            baseline[5], candidate[5]
        );
        let (total, rows) = store
            .operation_http_page(
                schema,
                "bank",
                Some("completed"),
                None,
                false,
                Page::new(50000, 100).unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(total, 13334);
        assert!(rows.is_empty());
    }

    async fn bench_children(store: &PgStore, schema: &Schema<'_>, parent: OperationId) {
        let fields = http_view_fields(false);
        let mut baseline = Vec::new();
        let mut candidate = Vec::new();
        for round in 0..9 {
            let start = Instant::now();
            let mut previous = Vec::new();
            let mut offset = 0;
            loop {
                let page = Page::new(offset, 1000).unwrap();
                let rows = store
                    .operation_child_rows(schema, "bank", parent, page, &fields)
                    .await
                    .unwrap();
                let paged = page.finish(
                    rows.iter()
                        .map(decode_operation_view)
                        .collect::<Result<Vec<_>>>()
                        .unwrap(),
                );
                previous.extend(paged.items.into_iter().map(|v| {
                    serde_json::json!({
                        "operation_id":v.operation_id,"status":v.status,
                        "sub_batch_index":v.result_metadata.get("sub_batch_index"),
                        "items_count":v.result_metadata.get("items_count"),
                        "error_message":v.error_message
                    })
                }));
                match paged.next_offset {
                    Some(next) => offset = next,
                    None => break,
                }
            }
            let old = start.elapsed();
            let start = Instant::now();
            let children = store
                .operation_http_children(schema, "bank", parent)
                .await
                .unwrap();
            let new = start.elapsed();
            assert_eq!(
                serde_json::to_value(children).unwrap(),
                serde_json::json!(previous)
            );
            if round > 1 {
                baseline.push(old);
                candidate.push(new);
            }
        }
        baseline.sort();
        candidate.sort();
        eprintln!(
            "13 child summary client median: {:?} -> {:?}",
            baseline[3], candidate[3]
        );
    }

    async fn bench_parent_detail(store: &PgStore, schema: &Schema<'_>, parent: OperationId) {
        let fields = http_view_fields(false);
        let mut baseline = Vec::new();
        let mut candidate = Vec::new();
        for round in 0..9 {
            let start = Instant::now();
            let old_parent = store
                .operation_row(schema, "bank", parent, &fields)
                .await
                .unwrap()
                .unwrap();
            let old_parent = decode_operation_view(&old_parent).unwrap();
            let children = store
                .operation_http_children(schema, "bank", parent)
                .await
                .unwrap();
            let old = start.elapsed();
            let start = Instant::now();
            let (detail, new_children) = store
                .operation_http_detail(schema, "bank", parent, false)
                .await
                .unwrap()
                .unwrap();
            let new = start.elapsed();
            let new_children = new_children.unwrap();
            assert_eq!(
                serde_json::to_value(detail).unwrap(),
                serde_json::to_value(old_parent).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&new_children).unwrap(),
                serde_json::to_value(&children).unwrap()
            );
            assert!(
                children
                    .iter()
                    .zip(&new_children)
                    .all(|(old, new)| old.started_at == new.started_at)
            );
            if round > 1 {
                baseline.push(old);
                candidate.push(new);
            }
        }
        baseline.sort_unstable();
        candidate.sort_unstable();
        eprintln!(
            "3 parent plus children read: {:?} -> {:?}",
            baseline[3], candidate[3]
        );
    }

    async fn bench_hooks(store: &PgStore, schema: &Schema<'_>) {
        let hooks = schema.qualify("webhooks");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {hooks}(bank_id,url,created_at) SELECT 'bank','https://example.com',now()+i*interval '1 second' FROM generate_series(1,4000)i")))
            .execute(store.pool()).await.unwrap();
        let mut baseline = Vec::new();
        let mut candidate = Vec::new();
        for round in 0..13 {
            let start = Instant::now();
            let mut tx = store.pool().begin().await.unwrap();
            sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                .execute(&mut *tx)
                .await
                .unwrap();
            let count: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT count(*) FROM {hooks} WHERE bank_id='bank'"
            )))
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            let old_rows = sqlx::query(sqlx::AssertSqlSafe(format!(
                "SELECT * FROM {hooks} WHERE bank_id='bank' ORDER BY created_at,id LIMIT 100"
            )))
            .fetch_all(&mut *tx)
            .await
            .unwrap();
            let ids = old_rows
                .iter()
                .map(|row| row.get::<uuid::Uuid, _>("id"))
                .collect::<Vec<_>>();
            tx.commit().await.unwrap();
            let old = start.elapsed();
            let start = Instant::now();
            let (total, rows) = store
                .webhook_http_page(schema, "bank", 100, 0)
                .await
                .unwrap();
            let new = start.elapsed();
            assert_eq!(count, total);
            assert_eq!(ids, rows.iter().map(|row| row.id).collect::<Vec<_>>());
            if round > 1 {
                baseline.push(old);
                candidate.push(new);
            }
        }
        baseline.sort();
        candidate.sort();
        eprintln!(
            "13 webhook page client median: {:?} -> {:?}",
            baseline[5], candidate[5]
        );
        let (total, rows) = store
            .webhook_http_page(schema, "bank", 100, 5000)
            .await
            .unwrap();
        assert_eq!(total, 4000);
        assert_eq!(rows.len(), 0);
    }
}
