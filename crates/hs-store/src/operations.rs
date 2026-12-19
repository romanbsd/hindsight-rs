use hs_core::{
    Error, Result,
    types::{AsyncOperation, JsonObject, OperationId, OperationStatus},
};
use jiff::Timestamp;
use serde::{Deserialize, de::value::StrDeserializer};
use serde_json::Value;
use sqlx::{PgConnection, Row, postgres::PgRow, types::Json};

use crate::{
    Page, Paged, PgStore, PgTx, Schema, db, to_pg_time,
    types::{json, moment, optional_json, optional_moment},
};

/// A pending operation to persist.
#[derive(Clone, Debug)]
pub struct NewOperation {
    pub id: OperationId,
    pub operation_type: String,
    pub payload: Value,
    pub serialization_key: Option<String>,
}

/// A terminal or retry transition requested by a worker that owns the claim.
#[derive(Clone, Debug)]
pub enum OperationOutcome {
    Completed(JsonObject),
    Failed(String),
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
        let rows = insert_operations(tx, s, bank, std::slice::from_ref(operation), "*").await?;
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
        insert_operations(tx, s, bank, operations, "operation_id").await?;
        Ok(operations.iter().map(|operation| operation.id).collect())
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
        if worker.is_empty() || !(1..=1000).contains(&limit) {
            return Err(Error::BadRequest("Invalid worker claim parameters".into()));
        }
        let table = s.qualify("async_operations");
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(&format!(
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
               ORDER BY a.created_at,a.operation_id LIMIT $3 FOR UPDATE OF a SKIP LOCKED
             ), claimed AS (
               UPDATE {table} a SET status='processing',worker_id=$1,claimed_at=clock_timestamp(),
                updated_at=clock_timestamp() FROM ready WHERE a.operation_id=ready.operation_id RETURNING a.*
             ) SELECT * FROM claimed ORDER BY created_at,operation_id",
        )).bind(worker).bind(types).bind(limit).fetch_all(&mut *conn).await.map_err(db)?;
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
        let (status, metadata, message, retry_at, consume) = match outcome {
            OperationOutcome::Completed(metadata) => {
                ("completed", Some(metadata), None, None, false)
            }
            OperationOutcome::Failed(message) => {
                ("failed", None, Some(message.as_str()), None, false)
            }
            OperationOutcome::Retry {
                at,
                message,
                consume_retry,
            } => (
                "pending",
                None,
                message.as_deref(),
                Some(to_pg_time(*at)?),
                *consume_retry,
            ),
        };
        let mut conn = self.acquire().await?;
        let changed = sqlx::query(&format!(
            "UPDATE {} SET status=$4,result_metadata=coalesce($5,result_metadata),error_message=$6,
             next_retry_at=$7,retry_count=retry_count+CASE WHEN $8 THEN 1 ELSE 0 END,
             claimed_at=CASE WHEN $4='pending' THEN NULL ELSE claimed_at END,
             worker_id=CASE WHEN $4='pending' THEN NULL ELSE worker_id END,
             completed_at=CASE WHEN $4='pending' THEN NULL ELSE clock_timestamp() END,
             updated_at=clock_timestamp()
             WHERE bank_id=$1 AND operation_id=$2 AND worker_id=$3 AND status='processing'
               AND NOT ($4='completed' AND operation_type='retain'
                 AND coalesce(result_metadata->'retain_ann_pending','{{}}'::jsonb) <> '{{}}'::jsonb)",
            s.qualify("async_operations"),
        ))
        .bind(bank)
        .bind(id)
        .bind(worker)
        .bind(status)
        .bind(metadata.map(Json))
        .bind(message)
        .bind(retry_at)
        .bind(consume)
        .execute(&mut *conn)
        .await
        .map_err(db)?
        .rows_affected();
        Ok(changed > 0)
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
        self.finish_operation(s, bank, id, worker, &OperationOutcome::Completed(result))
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
        self.finish_operation(s, bank, id, worker, &OperationOutcome::Failed(error))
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
        self.finish_operation(
            s,
            bank,
            id,
            worker,
            &OperationOutcome::Retry {
                at,
                message: None,
                consume_retry: true,
            },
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
        let mut conn = self.acquire().await?;
        Ok(sqlx::query(&format!(
            "UPDATE {} SET status='cancelled',next_retry_at=NULL,completed_at=clock_timestamp(),updated_at=clock_timestamp()
             WHERE bank_id=$1 AND operation_id=$2 AND status IN ('pending','processing')", s.qualify("async_operations"),
        )).bind(bank).bind(id).execute(&mut *conn).await.map_err(db)?.rows_affected() > 0)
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
        let mut conn = self.acquire().await?;
        sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND operation_id=$2",
            s.qualify("async_operations")
        ))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_operation)
        .transpose()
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
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND ($2::text IS NULL OR status=$2)
             ORDER BY created_at DESC,operation_id DESC LIMIT $3 OFFSET $4",
            s.qualify("async_operations"),
        ))
        .bind(bank)
        .bind(status.map(status_text))
        .bind(page.limit + 1)
        .bind(page.offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_operation).collect::<Result<_>>()?))
    }

    /// Move this worker's surviving processing operations back to pending at startup.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn recover_own_tasks(&self, s: &Schema<'_>, worker: &str) -> Result<u64> {
        let mut conn = self.acquire().await?;
        Ok(sqlx::query(&format!(
            "UPDATE {} SET status='pending',worker_id=NULL,claimed_at=NULL,updated_at=clock_timestamp()
             WHERE worker_id=$1 AND status='processing'", s.qualify("async_operations"),
        )).bind(worker).execute(&mut *conn).await.map_err(db)?.rows_affected())
    }
}

pub(crate) async fn insert_operations(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    operations: &[NewOperation],
    returning: &str,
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
    let rows = sqlx::query(&format!(
        "WITH base AS MATERIALIZED (
            SELECT greatest(clock_timestamp(),(SELECT max(created_at) FROM {table} WHERE bank_id=$1)) AS at
         )
         INSERT INTO {table} (operation_id,bank_id,operation_type,task_payload,serialization_key,created_at,updated_at)
         SELECT id,$1,kind,payload,key,base.at + position * interval '1 microsecond',base.at + position * interval '1 microsecond'
         FROM unnest($2::uuid[],$3::text[],$4::jsonb[],$5::text[]) WITH ORDINALITY AS input(id,kind,payload,key,position)
         CROSS JOIN base RETURNING {returning}"
    )).bind(bank).bind(ids).bind(types).bind(payloads).bind(keys).fetch_all(&mut **tx).await.map_err(db)?;
    notify_work(tx, s).await?;
    Ok(rows)
}

async fn notify_work(conn: &mut PgConnection, s: &Schema<'_>) -> Result<()> {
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

fn decode_operation(row: &PgRow) -> Result<AsyncOperation> {
    let raw_status: &str = row.try_get("status").map_err(db)?;
    let status =
        OperationStatus::deserialize(StrDeserializer::<serde::de::value::Error>::new(raw_status))
            .map_err(|error| Error::Db(Box::new(error)))?;
    Ok(AsyncOperation {
        operation_id: row.try_get("operation_id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        operation_type: row.try_get("operation_type").map_err(db)?,
        status,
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
