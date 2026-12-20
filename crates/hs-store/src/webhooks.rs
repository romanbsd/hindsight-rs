use hs_core::{
    Error, Result,
    types::{AsyncOperation, JsonObject, OperationId, Webhook},
};
use serde_json::Value;
use sqlx::{PgConnection, Row, postgres::PgRow, types::Json};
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

pub(crate) struct WebhookEvent<'a> {
    pub name: &'a str,
    pub data: &'a Value,
}

impl<'a> WebhookEvent<'a> {
    pub(crate) fn new(name: &'a str, data: &'a Value) -> Self {
        Self { name, data }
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
        let rows = sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id IS NOT DISTINCT FROM $1
            ORDER BY id LIMIT $2 OFFSET $3",
            s.qualify("webhooks")
        ))
        .bind(bank)
        .bind(page.limit + 1)
        .bind(page.offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_webhook).collect::<Result<_>>()?))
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
        let row: Option<(String, Option<String>, Json<JsonObject>)> = sqlx::query_as(&format!(
            "SELECT url,secret,http_config FROM {} WHERE id=$1 AND enabled AND (bank_id=$2 OR bank_id IS NULL)",
            s.qualify("webhooks")
        ))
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
        let table = s.qualify("webhooks");
        let row = sqlx::query(&format!(
            "INSERT INTO {table} AS current (id,bank_id,url,secret,event_types,enabled,http_config)
             VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT(id) DO UPDATE SET url=EXCLUDED.url,secret=EXCLUDED.secret,
             event_types=EXCLUDED.event_types,enabled=EXCLUDED.enabled,http_config=EXCLUDED.http_config,
             updated_at=clock_timestamp()
             WHERE current.bank_id IS NOT DISTINCT FROM EXCLUDED.bank_id RETURNING *",
        )).bind(hook.id).bind(&hook.bank_id).bind(&hook.url).bind(&hook.secret).bind(&hook.event_types)
            .bind(hook.enabled).bind(Json(&hook.http_config)).fetch_optional(&mut *conn).await.map_err(db)?
            .ok_or_else(|| Error::Conflict("Webhook ID is already in use".into()))?;
        decode_webhook(&row)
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
        Ok(sqlx::query(&format!(
            "DELETE FROM {} WHERE bank_id IS NOT DISTINCT FROM $1 AND id=$2",
            s.qualify("webhooks")
        ))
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
                event,
                &data,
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
            recipients,
            source,
            hs_core::time::utc_now(),
        ))
    }

    async fn matching_webhook_recipients(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        names: &[&str],
    ) -> Result<Vec<Vec<WebhookRecipient>>> {
        let rows:Vec<(i64,Uuid)>=sqlx::query_as(&format!("SELECT input.position,w.id FROM unnest($2::text[]) WITH ORDINALITY input(event,position) JOIN {} w ON w.enabled AND (w.bank_id IS NULL OR w.bank_id=$1) AND (cardinality(w.event_types)=0 OR input.event=ANY(w.event_types)) ORDER BY input.position,w.id",s.qualify("webhooks")))
            .bind(bank).bind(names).fetch_all(&mut **tx).await.map_err(db)?;
        let mut groups: Vec<Vec<WebhookRecipient>> = names.iter().map(|_| Vec::new()).collect();
        for (position, id) in rows {
            let index = usize::try_from(position - 1).map_err(anyhow::Error::from)?;
            let group = groups
                .get_mut(index)
                .ok_or_else(|| anyhow::anyhow!("Invalid event position"))?;
            group.push(WebhookRecipient::Subscription(id));
        }
        if let Some(global) = &self.global_webhook_events {
            for (name, group) in names.iter().zip(&mut groups) {
                if global.iter().any(|kind| kind == name) {
                    group.push(WebhookRecipient::Global);
                }
            }
        }
        Ok(groups)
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
        let names = ["retain.extract_and_embed", "retain.completed"];
        let recipients = self
            .matching_webhook_recipients(tx, s, bank, &names)
            .await?;
        if recipients.iter().all(Vec::is_empty) {
            return Ok(());
        }
        let at = hs_core::time::utc_now();
        let count: i64 = sqlx::query_scalar(&format!(
            "SELECT count(*) FROM {} WHERE bank_id=$1 AND document_id=$2",
            s.qualify("memory_units")
        ))
        .bind(bank)
        .bind(document)
        .fetch_one(&mut **tx)
        .await
        .map_err(db)?;
        let data =
            serde_json::json!({"document_id":document,"tags":tags,"memory_unit_count":count});
        let events = names.map(|name| WebhookEvent::new(name, &data));
        let tasks = delivery_tasks(bank, &events, recipients, source, at)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        Self::insert_operations_in(tx, s, bank, &tasks).await?;
        Ok(())
    }
}

fn delivery_tasks(
    bank: &str,
    events: &[WebhookEvent<'_>],
    recipients: Vec<Vec<WebhookRecipient>>,
    source: Option<OperationId>,
    at: jiff::Timestamp,
) -> Vec<Vec<NewOperation>> {
    events
        .iter()
        .zip(recipients)
        .map(|(event, group)| {
            if group.is_empty() {
                return Vec::new();
            }
            let event_id = Uuid::new_v4();
            group
                .into_iter()
                .map(|recipient| {
                    let id = match recipient {
                        WebhookRecipient::Subscription(id) => serde_json::json!(id),
                        WebhookRecipient::Global => serde_json::json!("global"),
                    };
                    delivery_task(bank, &id, event.name, event.data, event_id, source, at)
                })
                .collect()
        })
        .collect()
}

fn delivery_task(
    bank: &str,
    webhook_id: &Value,
    event: &str,
    data: &Value,
    event_id: Uuid,
    source: Option<OperationId>,
    at: jiff::Timestamp,
) -> NewOperation {
    let id = Uuid::new_v4();
    NewOperation {
        id,
        operation_type: "webhook_delivery".into(),
        serialization_key: None,
        payload: serde_json::json!({"type":"webhook_delivery","operation_id":id,"bank_id":bank,"webhook_id":webhook_id,"event":event,"data":data,"event_id":event_id,"source_operation_id":source.unwrap_or(event_id),"timestamp":at,"status":"completed"}),
    }
}

async fn get_webhook_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: Option<&str>,
    id: Uuid,
) -> Result<Option<Webhook>> {
    sqlx::query(&format!(
        "SELECT * FROM {} WHERE bank_id IS NOT DISTINCT FROM $1 AND id=$2",
        s.qualify("webhooks")
    ))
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
