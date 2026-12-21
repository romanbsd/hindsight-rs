use hs_core::{
    Error, Result,
    types::{AsyncOperation, JsonObject, OperationId, Webhook},
};
use serde_json::Value;
use sqlx::{PgConnection, Row, postgres::PgRow, types::Json};
use std::collections::BTreeMap;
use uuid::Uuid;

use crate::{
    NewOperation, Page, Paged, PgStore, PgTx, Schema, db,
    types::{json, moment},
};

/// Current delivery settings for an enabled webhook.
pub struct WebhookDestination {
    pub url: String,
    pub secret: Option<String>,
    pub http_config: JsonObject,
}

/// Atomic partial webhook update.
#[derive(Default)]
pub struct WebhookPatch {
    pub url: Option<String>,
    pub secret: Option<Option<String>>,
    pub event_types: Option<Vec<String>>,
    pub enabled: Option<bool>,
    pub http_config: Option<JsonObject>,
}

/// Public projection of a delivery. The persisted task and signing secret are private.
#[derive(serde::Serialize)]
pub struct WebhookDeliveryView {
    pub id: Uuid,
    pub event_id: Option<String>,
    pub webhook_id: Uuid,
    pub url: String,
    pub event_type: String,
    pub status: String,
    pub attempts: i32,
    pub next_retry_at: Option<jiff::Timestamp>,
    pub last_error: Option<String>,
    pub last_response_status: Option<Value>,
    pub last_response_body: Option<String>,
    pub last_attempt_at: Option<String>,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
}

pub(crate) struct WebhookEvent<'a> {
    pub name: &'a str,
    pub data: &'a Value,
    status: &'a str,
    empty_source: bool,
}

impl<'a> WebhookEvent<'a> {
    pub(crate) fn new(name: &'a str, data: &'a Value) -> Self {
        Self {
            name,
            data,
            status: "completed",
            empty_source: false,
        }
    }

    fn defense(action: &'a str, data: &'a Value) -> Self {
        Self {
            name: "memory_defense.triggered",
            data,
            status: action,
            empty_source: true,
        }
    }
}

enum WebhookRecipient {
    Subscription(Uuid),
    Global,
}

impl PgStore {
    /// List webhook subscriptions belonging to the requested bank or global scope.
    ///
    /// # Errors
    ///
    /// Propagates database and decoding errors.
    pub async fn list_webhooks(
        &self,
        s: &Schema<'_>,
        bank: Option<&str>,
        page: Page,
    ) -> Result<Paged<Webhook>> {
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id IS NOT DISTINCT FROM $1
            ORDER BY id LIMIT $2 OFFSET $3",
            s.qualify("webhooks")
        )))
        .bind(bank)
        .bind(page.limit + 1)
        .bind(page.offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_webhook).collect::<Result<_>>()?))
    }

    /// Exact-count webhook page in registration order.
    ///
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn webhook_http_page(
        &self,
        s: &Schema<'_>,
        bank: &str,
        limit: i64,
        offset: i64,
    ) -> Result<(i64, Vec<Webhook>)> {
        let table = s.qualify("webhooks");
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!("SELECT c.total,p.*,p.id IS NOT NULL AS present FROM
            (SELECT count(*) AS total FROM {table} WHERE bank_id=$1) c
            LEFT JOIN (SELECT * FROM {table} WHERE bank_id=$1 ORDER BY created_at,id LIMIT $2 OFFSET $3) p ON true
            ORDER BY p.created_at,p.id")))
            .bind(bank).bind(limit).bind(offset).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        let page = crate::http_reads::decode_counted_page(&rows, decode_webhook)?;
        Ok((page.total, page.items))
    }

    /// Apply a partial update without resurrecting a concurrent deletion or losing another patch.
    ///
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn patch_webhook(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
        patch: &WebhookPatch,
    ) -> Result<Option<Webhook>> {
        let mut conn = self.acquire().await?;
        let row = sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET url=coalesce($3,url),secret=CASE WHEN $4 THEN $5 ELSE secret END,event_types=coalesce($6,event_types),enabled=coalesce($7,enabled),http_config=coalesce($8,http_config),updated_at=clock_timestamp() WHERE bank_id=$1 AND id=$2 RETURNING *",s.qualify("webhooks"))))
            .bind(bank).bind(id).bind(&patch.url).bind(patch.secret.is_some())
            .bind(patch.secret.as_ref().and_then(|value|value.as_ref()))
            .bind(&patch.event_types).bind(patch.enabled).bind(patch.http_config.as_ref().map(Json))
            .fetch_optional(&mut *conn).await.map_err(db)?;
        row.as_ref().map(decode_webhook).transpose()
    }

    /// Delivery history, projecting only public task fields (D-091).
    ///
    /// # Errors
    /// Propagates database and decoding errors including a missing webhook.
    #[allow(clippy::too_many_arguments)] // The public projection has independently configurable filters.
    pub async fn webhook_delivery_page(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
        limit: i64,
        cursor: Option<jiff::Timestamp>,
        expose_body: bool,
    ) -> Result<Vec<WebhookDeliveryView>> {
        let body = if expose_body {
            "result_metadata->>'last_response_body'"
        } else {
            "NULL::text"
        };
        let table = s.qualify("async_operations");
        let hooks = s.qualify("webhooks");
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!("SELECT deliveries.* FROM {hooks} h LEFT JOIN LATERAL (
            SELECT operation_id,task_payload->>'event_id' AS event_id,coalesce(task_payload->>'url',h.url) AS url,
            coalesce(task_payload->>'event_type',task_payload->>'event','') AS event_type,status,retry_count,next_retry_at,error_message,
            result_metadata->'last_status_code' AS last_status_code,{body} AS last_response_body,
            result_metadata->>'last_attempt_at' AS last_attempt_at,created_at,updated_at
            FROM {table} WHERE bank_id=$1 AND operation_type='webhook_delivery' AND task_payload->>'webhook_id'=$2::uuid::text
            AND ($3::timestamptz IS NULL OR created_at<$3) ORDER BY created_at DESC,operation_id DESC LIMIT $4
            ) deliveries ON true WHERE h.bank_id=$1 AND h.id=$2 ORDER BY deliveries.created_at DESC,deliveries.operation_id DESC")))
            .bind(bank).bind(id).bind(cursor.map(crate::to_pg_time).transpose()?).bind(limit)
            .fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        if rows.is_empty() {
            return Err(Error::NotFound("Webhook not found".into()));
        }
        let mut deliveries = Vec::with_capacity(rows.len());
        for row in &rows {
            if row
                .try_get::<Option<Uuid>, _>("operation_id")
                .map_err(db)?
                .is_none()
            {
                continue;
            }
            deliveries.push(WebhookDeliveryView {
                id: row.try_get("operation_id").map_err(db)?,
                event_id: row.try_get("event_id").map_err(db)?,
                webhook_id: id,
                url: row.try_get("url").map_err(db)?,
                event_type: row.try_get("event_type").map_err(db)?,
                status: row.try_get("status").map_err(db)?,
                attempts: row
                    .try_get::<i32, _>("retry_count")
                    .map_err(db)?
                    .saturating_add(1),
                next_retry_at: crate::types::optional_moment(row, "next_retry_at")?,
                last_error: row.try_get("error_message").map_err(db)?,
                last_response_status: crate::types::optional_json(row, "last_status_code")?,
                last_response_body: row.try_get("last_response_body").map_err(db)?,
                last_attempt_at: row.try_get("last_attempt_at").map_err(db)?,
                created_at: moment(row, "created_at")?,
                updated_at: moment(row, "updated_at")?,
            });
        }
        Ok(deliveries)
    }

    /// Get a webhook within the requested scope.
    ///
    /// # Errors
    ///
    /// Propagates database and decoding errors.
    pub async fn get_webhook(
        &self,
        s: &Schema<'_>,
        bank: Option<&str>,
        id: Uuid,
    ) -> Result<Option<Webhook>> {
        let mut conn = self.acquire().await?;
        get_webhook_in(&mut conn, s, bank, id).await
    }

    /// Resolve one enabled subscription visible from a bank, including schema-wide hooks.
    /// # Errors
    /// Propagates PostgreSQL and decoding errors.
    pub async fn delivery_webhook(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
    ) -> Result<Option<WebhookDestination>> {
        let mut conn = self.acquire().await?;
        let row: Option<(String, Option<String>, Json<JsonObject>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT url,secret,http_config FROM {} WHERE id=$1 AND enabled AND (bank_id=$2 OR bank_id IS NULL)",
            s.qualify("webhooks")
        )))
        .bind(id).bind(bank).fetch_optional(&mut *conn).await.map_err(db)?;
        Ok(
            row.map(|(url, secret, Json(http_config))| WebhookDestination {
                url,
                secret,
                http_config,
            }),
        )
    }

    /// Create or update a webhook without allowing an ID to change scope.
    ///
    /// # Errors
    ///
    /// Propagates webhook conflicts and PostgreSQL errors.
    pub async fn upsert_webhook(&self, s: &Schema<'_>, hook: &Webhook) -> Result<Webhook> {
        let mut conn = self.acquire().await?;
        upsert_webhook_in(&mut conn, s, hook).await
    }

    /// Register a bank subscription, creating the bank atomically on its first write.
    ///
    /// # Errors
    /// Propagates bank and webhook validation, conflict, and database errors.
    pub async fn create_bank_webhook(
        &self,
        s: &Schema<'_>,
        hook: &Webhook,
    ) -> Result<(Webhook, Option<uuid::Uuid>)> {
        let bank = hook
            .bank_id
            .as_deref()
            .ok_or_else(|| Error::BadRequest("A bank webhook requires a bank ID".into()))?;
        self.with_bank_commit(s, bank, async |tx| {
            let (row, created) = self
                .ensure_bank_in(tx, s, bank, &crate::BankDefaults::default())
                .await?;
            if row.kind != "memory" {
                return Err(Error::BadRequest("Expected a memory bank".into()));
            }
            Ok((
                upsert_webhook_in(tx, s, hook).await?,
                created.then_some(row.internal_id),
            ))
        })
        .await
    }

    /// Delete a webhook in the requested scope.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_webhook(
        &self,
        s: &Schema<'_>,
        bank: Option<&str>,
        id: Uuid,
    ) -> Result<bool> {
        let mut conn = self.acquire().await?;
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE bank_id IS NOT DISTINCT FROM $1 AND id=$2",
            s.qualify("webhooks")
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut *conn)
        .await
        .map_err(db)?
        .rows_affected()
            > 0)
    }

    /// Queue delivery for a live subscription using its ID (D-034).
    ///
    /// # Errors
    ///
    /// Returns `NotFound` for a missing or disabled subscription and propagates database errors.
    pub async fn enqueue_webhook_delivery(
        &self,
        s: &Schema<'_>,
        bank: &str,
        subscription_scope: Option<&str>,
        webhook: Uuid,
        event: &str,
        data: Value,
    ) -> Result<AsyncOperation> {
        if subscription_scope.is_some_and(|scope| scope != bank) {
            return Err(Error::NotFound("Webhook does not exist in the bank".into()));
        }
        self.with_bank_commit(s, bank, async |tx| {
            let subscription = get_webhook_in(tx, s, subscription_scope, webhook)
                .await?
                .filter(|hook| {
                    hook.enabled
                        && (hook.event_types.is_empty()
                            || hook.event_types.iter().any(|ty| ty == event))
                })
                .ok_or_else(|| Error::NotFound("Webhook is not subscribed to the event".into()))?;
            let operation = delivery_task(
                bank,
                &serde_json::json!(subscription.id),
                &WebhookEvent::new(event, &data),
                Uuid::new_v4(),
                None,
                hs_core::time::utc_now(),
            );
            Self::insert_operation_in(tx, s, bank, &operation).await
        })
        .await
    }
    // Build one stable event identity across subscriptions without placing any
    // secret or destination URL in durable tasks (D-034).
    pub(crate) async fn webhook_delivery_tasks_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        events: &[WebhookEvent<'_>],
        source: Option<OperationId>,
    ) -> Result<Vec<Vec<NewOperation>>> {
        let names = events.iter().map(|event| event.name).collect::<Vec<_>>();
        let recipients = self
            .matching_webhook_recipients(tx, s, bank, &names)
            .await?;
        Ok(delivery_tasks(
            bank,
            events,
            &recipients,
            source,
            hs_core::time::utc_now(),
        ))
    }

    async fn matching_webhook_recipients<'a>(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        names: &[&'a str],
    ) -> Result<BTreeMap<&'a str, Vec<WebhookRecipient>>> {
        let mut groups: BTreeMap<_, Vec<_>> =
            names.iter().map(|&name| (name, Vec::new())).collect();
        let distinct: Vec<_> = groups.keys().copied().collect();
        let rows: Vec<(String, Uuid)> = sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT input.event,w.id FROM unnest($2::text[]) input(event) JOIN {} w ON w.enabled AND (w.bank_id IS NULL OR w.bank_id=$1) AND (cardinality(w.event_types)=0 OR input.event=ANY(w.event_types)) ORDER BY input.event,w.id",s.qualify("webhooks"))))
            .bind(bank).bind(&distinct).fetch_all(&mut **tx).await.map_err(db)?;
        for (name, id) in rows {
            groups
                .get_mut(name.as_str())
                .ok_or_else(|| anyhow::anyhow!("Invalid event name"))?
                .push(WebhookRecipient::Subscription(id));
        }
        if let Some(global) = &self.global_webhook_events {
            for (name, group) in &mut groups {
                if global.iter().any(|kind| kind == name) {
                    group.push(WebhookRecipient::Global);
                }
            }
        }
        Ok(groups)
    }

    /// Queue a memory-defense decision without retaining the matched raw values.
    /// # Errors
    /// Propagates storage failures; the screening caller treats delivery as best effort.
    pub async fn queue_memory_defense_event(
        &self,
        s: &Schema<'_>,
        bank: &str,
        action: &str,
        data: &Value,
        source: Option<OperationId>,
    ) -> Result<()> {
        self.queue_memory_defense_events(s, bank, &[(action, data)], source)
            .await
    }

    /// Queue a bounded group of defense decisions in one bank transaction.
    /// Each event retains its own identity and all matching subscribers.
    /// # Errors
    /// Propagates database and insertion errors.
    pub async fn queue_memory_defense_events<T: serde::Serialize + Sync>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        decisions: &[(&str, T)],
        source: Option<OperationId>,
    ) -> Result<()> {
        if decisions.is_empty() {
            return Ok(());
        }
        self.with_bank_commit(s, bank, async |tx| {
            const MAX_DELIVERY_ROWS: usize = 512;
            const DELIVERY_BYTES: usize = 4 * 1024 * 1024;
            let name = "memory_defense.triggered";
            let recipients = self
                .matching_webhook_recipients(tx, s, bank, &[name])
                .await?;
            let group = &recipients[name];
            if group.is_empty() {
                return Ok(());
            }
            let at = hs_core::time::utc_now();
            let mut tasks = Vec::new();
            let mut bytes = 0usize;
            for (action, decision) in decisions {
                let data = serde_json::to_value(decision).map_err(anyhow::Error::from)?;
                let mut remaining = DELIVERY_BYTES;
                let cost = if hs_core::cpu::charge_value(&mut remaining, &data) {
                    (DELIVERY_BYTES - remaining).saturating_add(512)
                } else {
                    DELIVERY_BYTES
                };
                let event = WebhookEvent::defense(action, &data);
                for task in event_delivery_tasks(bank, &event, group, source, at) {
                    if !tasks.is_empty()
                        && (tasks.len() >= MAX_DELIVERY_ROWS
                            || bytes.saturating_add(cost) > DELIVERY_BYTES)
                    {
                        Self::insert_operations_in(tx, s, bank, &tasks).await?;
                        tasks.clear();
                        bytes = 0;
                    }
                    tasks.push(task);
                    bytes = bytes.saturating_add(cost);
                }
            }
            Self::insert_operations_in(tx, s, bank, &tasks).await?;
            Ok(())
        })
        .await
    }

    /// Persist document-retain events in the same transaction as its final fact checkpoint.
    /// # Errors
    /// Propagates storage failures.
    pub async fn queue_retain_events_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        tags: &[String],
        source: Option<OperationId>,
    ) -> Result<()> {
        self.queue_retain_events_batch_in(tx, s, bank, &[(document, tags)], source)
            .await
    }

    /// Persist the existing retain event pair for each transferred document.
    /// # Errors
    /// Propagates storage errors.
    pub async fn queue_retain_events_batch_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        documents: &[(&str, &[String])],
        source: Option<OperationId>,
    ) -> Result<()> {
        if documents.is_empty() {
            return Ok(());
        }
        let names = ["retain.extract_and_embed", "retain.completed"];
        let recipients = self
            .matching_webhook_recipients(tx, s, bank, &names)
            .await?;
        if recipients.values().all(Vec::is_empty) {
            return Ok(());
        }
        // Async retain exposes its parent receipt. Correlate delivery to that
        // receipt while leaving the child operation's durable commit fence intact.
        let source = if let Some(id) = source {
            let parent:Option<Option<String>>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT result_metadata->>'parent_operation_id' FROM {} WHERE bank_id=$1 AND operation_id=$2",s.qualify("async_operations")))).bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
            parent
                .flatten()
                .and_then(|value| Uuid::parse_str(&value).ok())
                .or(Some(id))
        } else {
            None
        };
        let ids: Vec<_> = documents.iter().map(|(id, _)| *id).collect();
        let counts:std::collections::HashMap<String,i64>=sqlx::query_as::<_,(String,i64)>(sqlx::AssertSqlSafe(format!("SELECT document_id,count(*) FROM {} WHERE bank_id=$1 AND document_id=ANY($2) GROUP BY document_id",s.qualify("memory_units")))).bind(bank).bind(ids).fetch_all(&mut **tx).await.map_err(db)?.into_iter().collect();
        let mut tasks = Vec::new();
        let mut bytes = 0usize;
        for (document, tags) in documents {
            let count = counts.get(*document).copied().unwrap_or(0);
            let data =
                serde_json::json!({"document_id":document,"tags":tags,"memory_unit_count":count});
            let at = hs_core::time::utc_now();
            let mut remaining = 4 * 1024 * 1024;
            let cost = if hs_core::cpu::charge_value(&mut remaining, &data) {
                (4 * 1024 * 1024 - remaining).saturating_add(512)
            } else {
                4 * 1024 * 1024
            };
            for name in names {
                let event = WebhookEvent::new(name, &data);
                for task in event_delivery_tasks(bank, &event, &recipients[name], source, at) {
                    if !tasks.is_empty()
                        && (tasks.len() >= 512 || bytes.saturating_add(cost) > 4 * 1024 * 1024)
                    {
                        Self::insert_operations_in(tx, s, bank, &tasks).await?;
                        tasks.clear();
                        bytes = 0;
                    }
                    tasks.push(task);
                    bytes = bytes.saturating_add(cost);
                }
            }
        }
        Self::insert_operations_in(tx, s, bank, &tasks).await?;
        Ok(())
    }
}

fn delivery_tasks(
    bank: &str,
    events: &[WebhookEvent<'_>],
    recipients: &BTreeMap<&str, Vec<WebhookRecipient>>,
    source: Option<OperationId>,
    at: jiff::Timestamp,
) -> Vec<Vec<NewOperation>> {
    events
        .iter()
        .map(|event| {
            event_delivery_tasks(bank, event, &recipients[event.name], source, at).collect()
        })
        .collect()
}

fn event_delivery_tasks<'a>(
    bank: &'a str,
    event: &'a WebhookEvent<'_>,
    group: &'a [WebhookRecipient],
    source: Option<OperationId>,
    at: jiff::Timestamp,
) -> impl Iterator<Item = NewOperation> + 'a {
    let event_id = Uuid::new_v4();
    group.iter().map(move |recipient| {
        let id = match recipient {
            WebhookRecipient::Subscription(id) => serde_json::json!(id),
            WebhookRecipient::Global => serde_json::json!("global"),
        };
        delivery_task(bank, &id, event, event_id, source, at)
    })
}

fn delivery_task(
    bank: &str,
    webhook_id: &Value,
    event: &WebhookEvent<'_>,
    event_id: Uuid,
    source: Option<OperationId>,
    at: jiff::Timestamp,
) -> NewOperation {
    let id = Uuid::new_v4();
    let source = if event.empty_source && source.is_none() {
        serde_json::json!("")
    } else {
        serde_json::json!(source.unwrap_or(event_id))
    };
    NewOperation {
        id,
        operation_type: "webhook_delivery".into(),
        serialization_key: None,
        payload: serde_json::json!({"type":"webhook_delivery","operation_id":id,"bank_id":bank,"webhook_id":webhook_id,"event":event.name,"data":event.data,"event_id":event_id,"source_operation_id":source,"timestamp":at,"status":event.status}),
    }
}

async fn upsert_webhook_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    hook: &Webhook,
) -> Result<Webhook> {
    let table = s.qualify("webhooks");
    let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} AS current (id,bank_id,url,secret,event_types,enabled,http_config)
             VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT(id) DO UPDATE SET url=EXCLUDED.url,secret=EXCLUDED.secret,
             event_types=EXCLUDED.event_types,enabled=EXCLUDED.enabled,http_config=EXCLUDED.http_config,
             updated_at=clock_timestamp()
             WHERE current.bank_id IS NOT DISTINCT FROM EXCLUDED.bank_id RETURNING *",
        ))).bind(hook.id).bind(&hook.bank_id).bind(&hook.url).bind(&hook.secret).bind(&hook.event_types)
            .bind(hook.enabled).bind(Json(&hook.http_config)).fetch_optional(conn).await.map_err(db)?
            .ok_or_else(|| Error::Conflict("Webhook ID is already in use".into()))?;
    decode_webhook(&row)
}

async fn get_webhook_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: Option<&str>,
    id: Uuid,
) -> Result<Option<Webhook>> {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "SELECT * FROM {} WHERE bank_id IS NOT DISTINCT FROM $1 AND id=$2",
        s.qualify("webhooks")
    )))
    .bind(bank)
    .bind(id)
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .as_ref()
    .map(decode_webhook)
    .transpose()
}

fn decode_webhook(row: &PgRow) -> Result<Webhook> {
    Ok(Webhook {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        url: row.try_get("url").map_err(db)?,
        secret: row.try_get("secret").map_err(db)?,
        event_types: row.try_get("event_types").map_err(db)?,
        enabled: row.try_get("enabled").map_err(db)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
        http_config: json(row, "http_config")?,
    })
}

#[cfg(test)]
mod pass2_bench {
    use super::*;
    use hs_core::config::HindsightConfig;
    use std::time::Instant;

    #[tokio::test]
    #[ignore = "release benchmark, disposable PostgreSQL 18 database"]
    async fn doc13_pass2_benchmark_distinct_webhook_recipients() {
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs13p2_hook_{}", Uuid::new_v4().simple());
        let s = Schema::new(&name).unwrap();
        let table = s.qualify("webhooks");
        sqlx::raw_sql(sqlx::AssertSqlSafe(format!("CREATE SCHEMA {}; CREATE TABLE {table} (id uuid, enabled bool, bank_id text, event_types text[])",crate::quote_ident(&name)))).execute(store.pool()).await.unwrap();
        let names = vec!["memory_defense.triggered"; 256];
        let data = vec!["fixture detector"; 20];
        for recipient_count in [0, 2, 10] {
            sqlx::query(sqlx::AssertSqlSafe(format!("TRUNCATE {table}")))
                .execute(store.pool())
                .await
                .unwrap();
            for _ in 0..recipient_count {
                sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table} VALUES(gen_random_uuid(),true,'bench',ARRAY['memory_defense.triggered'])"))).execute(store.pool()).await.unwrap();
            }
            let mut samples = [vec![], vec![]];
            for round in 0..7 {
                for new in [round % 2 == 0, round % 2 != 0] {
                    let mut tx = store.pool().begin().await.unwrap();
                    let start = Instant::now();
                    let matched = if new {
                        let groups = store
                            .matching_webhook_recipients(&mut tx, &s, "bench", &names)
                            .await
                            .unwrap();
                        let matched = groups.values().map(Vec::len).sum::<usize>() * names.len();
                        if matched > 0 {
                            for _ in &names {
                                std::hint::black_box(serde_json::to_value(&data).unwrap());
                            }
                        }
                        matched
                    } else {
                        for _ in &names {
                            std::hint::black_box(serde_json::to_value(&data).unwrap());
                        }
                        let rows:Vec<(i64,Uuid)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT input.position,w.id FROM unnest($2::text[]) WITH ORDINALITY input(event,position) JOIN {table} w ON w.enabled AND (w.bank_id IS NULL OR w.bank_id=$1) AND (cardinality(w.event_types)=0 OR input.event=ANY(w.event_types)) ORDER BY input.position,w.id")))
                            .bind("bench").bind(&names).fetch_all(&mut *tx).await.unwrap();
                        rows.len()
                    };
                    samples[usize::from(new)].push(start.elapsed());
                    assert_eq!(matched, recipient_count * names.len());
                    tx.rollback().await.unwrap();
                }
            }
            for values in &mut samples {
                values.sort_unstable();
            }
            eprintln!(
                "doc13 pass2 15 256 defense events, {recipient_count} recipients: {:?} -> {:?}",
                samples[0][3], samples[1][3]
            );
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    async fn previous_defense_queue(
        store: &PgStore,
        s: &Schema<'_>,
        decisions: &[(&str, Value)],
    ) -> Result<()> {
        store
            .with_bank_commit(s, "bench", async |tx| {
                let name = "memory_defense.triggered";
                let recipients = store
                    .matching_webhook_recipients(tx, s, "bench", &[name])
                    .await?;
                let group = &recipients[name];
                let at = hs_core::time::utc_now();
                let mut tasks = Vec::new();
                for (action, data) in decisions {
                    let data = serde_json::to_value(data).map_err(anyhow::Error::from)?;
                    let event = WebhookEvent::defense(action, &data);
                    tasks.extend(event_delivery_tasks("bench", &event, group, None, at));
                }
                PgStore::insert_operations_in(tx, s, "bench", &tasks).await?;
                Ok(())
            })
            .await
    }

    #[tokio::test]
    #[ignore = "release benchmark, disposable PostgreSQL 18 database"]
    async fn doc13_pass3_benchmark_webhook_delivery_chunks() {
        use hs_core::types::Webhook;
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs13p3_hook_{}", Uuid::new_v4().simple());
        let s = Schema::new(&name).unwrap();
        store.migrate(&s).await.unwrap();
        store
            .ensure_bank(&s, "bench", &crate::BankDefaults::default())
            .await
            .unwrap();
        let at = hs_core::time::utc_now();
        for _ in 0..8 {
            store
                .upsert_webhook(
                    &s,
                    &Webhook {
                        id: Uuid::new_v4(),
                        bank_id: Some("bench".into()),
                        url: "https://example.invalid/hook".into(),
                        secret: None,
                        event_types: vec!["memory_defense.triggered".into()],
                        enabled: true,
                        created_at: at,
                        updated_at: at,
                        http_config: hs_core::types::JsonObject::new(),
                    },
                )
                .await
                .unwrap();
        }
        let operations = s.qualify("async_operations");
        for count in [16, 256] {
            let decisions: Vec<_>=(0..count).map(|i|("block",serde_json::json!({"document_id":format!("doc-{i}"),"message":"safe fixture".repeat(30)}))).collect();
            let mut samples = [vec![], vec![]];
            for round in 0..7 {
                for new in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    if new {
                        store
                            .queue_memory_defense_events(&s, "bench", &decisions, None)
                            .await
                            .unwrap();
                    } else {
                        previous_defense_queue(&store, &s, &decisions)
                            .await
                            .unwrap();
                    }
                    samples[usize::from(new)].push(start.elapsed());
                    let (rows,events):(i64,i64)=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT count(*),count(DISTINCT task_payload->>'event_id') FROM {operations}"))).fetch_one(store.pool()).await.unwrap();
                    assert_eq!((rows, events), (i64::from(count) * 8, i64::from(count)));
                    sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {operations}")))
                        .execute(store.pool())
                        .await
                        .unwrap();
                }
            }
            for sample in &mut samples {
                sample.sort_unstable();
            }
            eprintln!(
                "doc13 pass3 17 {count} events x 8 recipients: {:?} -> {:?}; maximum task rows {} -> {}",
                samples[0][3],
                samples[1][3],
                count * 8,
                (count * 8).min(512)
            );
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}
