//! Bounded, redacted audit events shared between the API and background worker.
use hs_core::{RequestContext, config::HindsightConfig, types::JsonObject};
use hs_store::{AuditRecord, PgStore, Schema};
use jiff::Timestamp;
use serde_json::{Value, json};
use std::borrow::Cow;
use uuid::Uuid;

/// The maximum approximate size of each recorded audit body (D-112).
/// Regular in-limit JSON remains intact after removing secret fields.
pub const MAX_AUDIT_BODY_BYTES: usize = 2 * 1024 * 1024;

/// The globally configured action allowlist. An empty list allows all actions.
#[must_use]
pub fn allowed(config: &HindsightConfig, action: &str) -> bool {
    config.audit_log_actions.is_empty()
        || config.audit_log_actions.iter().any(|value| value == action)
}

/// Operations that always leave an INFO breadcrumb, even with audit recording disabled.
#[must_use]
pub fn destructive(action: &str) -> bool {
    matches!(
        action,
        "delete_bank"
            | "clear_memories"
            | "delete_document"
            | "delete_documents"
            | "delete_mental_model"
            | "clear_mental_model"
            | "delete_page_node"
            | "delete_directive"
            | "delete_bank_alias"
            | "delete_webhook"
            | "clear_observations"
            | "clear_memory_observations"
            | "import_bank_template"
            | "import_documents"
            | "import_bank_transfer"
    )
}

fn retained_input(action: &str) -> bool {
    matches!(
        action,
        "retain" | "batch_retain" | "file_retain" | "file_convert_retain" | "update_memory"
    )
}

/// One transport or background operation's audit lifecycle. A dropped operation is
/// recorded as cancelled, and queue backpressure never delays the actual request.
pub struct Event {
    store: PgStore,
    schema: String,
    record: Option<AuditRecord>,
    bank: String,
    action: String,
    transport: &'static str,
    tenant: Option<String>,
    key: Option<String>,
    started: Timestamp,
    destructive: bool,
    completed: bool,
    request_omission: Option<&'static str>,
}

impl Event {
    /// Begin recording after resolving the effective per-bank configuration.
    #[must_use]
    pub fn begin(
        store: &PgStore,
        schema: &Schema<'_>,
        config: &HindsightConfig,
        bank: &str,
        action: &str,
        transport: &'static str,
        ctx: &RequestContext,
    ) -> Option<Self> {
        let enabled = config.audit_log_enabled && allowed(config, action);
        let destructive = destructive(action);
        if !enabled && !destructive {
            return None;
        }
        let started = Timestamp::now();
        let tenant = ctx.tenant_id.as_deref().map(str::to_owned);
        let key = ctx.api_key_id.as_deref().map(str::to_owned);
        let record = enabled.then(|| {
            let mut metadata = JsonObject::new();
            if let Some(tenant) = &tenant {
                metadata.insert("tenant_id".into(), json!(tenant));
            }
            if let Some(key) = &key {
                metadata.insert("api_key_id".into(), json!(key));
            }
            if let Some(operation) = ctx.operation_id {
                metadata.insert("operation_id".into(), json!(operation));
            }
            AuditRecord {
                id: Uuid::new_v4(),
                action: action.into(),
                transport: transport.into(),
                bank_id: Some(bank.into()),
                started_at: started,
                ended_at: None,
                request: None,
                response: None,
                metadata,
            }
        });
        Some(Self {
            store: store.clone(),
            schema: schema.as_str().into(),
            record,
            bank: bank.into(),
            action: action.into(),
            transport,
            tenant,
            key,
            started,
            destructive,
            completed: false,
            request_omission: (retained_input(action)
                && config
                    .memory_defense
                    .as_ref()
                    .is_some_and(|v| v.get("enabled").and_then(Value::as_bool).unwrap_or(false)))
            .then_some("memory defense enabled"),
        })
    }

    /// Whether this event will store bodies, as opposed to the destructive-operation breadcrumb.
    #[must_use]
    pub fn recording(&self) -> bool {
        self.record.is_some()
    }

    /// Record extra identifiers as metadata.
    pub fn metadata(&mut self, key: &str, value: Value) {
        if let Some(record) = &mut self.record {
            record.metadata.insert(key.into(), value);
        }
    }

    /// Capture an operation's validated JSON request under the recording policy.
    pub fn request(&mut self, value: &Value) {
        if let Some(record) = &mut self.record {
            record.request = Some(if let Some(reason) = self.request_omission {
                json!({"_omitted":true,"reason":reason})
            } else {
                capture(value)
            });
        }
    }

    /// Capture a borrowed MCP object without first cloning all its arguments.
    pub fn request_object(&mut self, value: &JsonObject) {
        if let Some(record) = &mut self.record {
            record.request = Some(if let Some(reason) = self.request_omission {
                json!({"_omitted":true,"reason":reason})
            } else {
                copy_object(value, &mut { MAX_AUDIT_BODY_BYTES }, 0)
                    .map_or_else(truncated, Value::Object)
            });
        }
    }

    /// Capture the successful JSON response under the recording policy.
    pub fn response(&mut self, value: &Value) {
        if let Some(record) = &mut self.record {
            record.response = Some(capture(value));
        }
    }

    /// Capture an already-owned JSON response without copying its data a second time.
    pub fn response_owned(&mut self, value: Value) {
        if let Some(record) = &mut self.record {
            record.response = Some(capture_owned(value));
        }
    }

    /// Finish the event once, regardless of whether the operation succeeded.
    pub fn finish(mut self, status: &str) {
        self.complete(status);
    }

    fn complete(&mut self, status: &str) {
        if self.completed {
            return;
        }
        self.completed = true;
        let ended = Timestamp::now();
        if self.destructive {
            tracing::info!(action=%self.action,bank=%self.bank,transport=self.transport,tenant=?self.tenant,schema=%self.schema,api_key_id=?self.key,status,duration_ms=(ended.as_millisecond()-self.started.as_millisecond()),"destructive_op");
        }
        if let Some(mut record) = self.record.take() {
            record.ended_at = Some(ended);
            record.metadata.insert("status".into(), json!(status));
            // The schema came from the validated request/worker context.
            if let Ok(schema) = Schema::new(&self.schema) {
                let _ = self.store.enqueue_audit(&schema, &record);
            }
        }
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        self.complete("cancelled");
    }
}

fn is_secret(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    matches!(
        key.as_str(),
        "authorization"
            | "api_key"
            | "token"
            | "access_token"
            | "secret"
            | "password"
            | "credentials"
            | "cookie"
            | "headers"
            | "extra_headers"
            | "_extra_headers"
            | "base64"
            | "content_base64"
            | "data_base64"
            | "image_base64"
            | "data_url"
    ) || key.ends_with("_api_key")
        || key.ends_with("_secret")
        || key.ends_with("_password")
}

fn copy_member(
    key: &str,
    value: Cow<'_, Value>,
    remaining: &mut usize,
    depth: usize,
) -> Option<Value> {
    charge(remaining, key.len().saturating_mul(2).saturating_add(16))?;
    if is_secret(key) {
        charge(remaining, 16)?;
        Some(json!("[redacted]"))
    } else {
        copy_body(value, remaining, depth + 1)
    }
}
fn copy_object(values: &JsonObject, remaining: &mut usize, depth: usize) -> Option<JsonObject> {
    values
        .iter()
        .map(|(key, value)| {
            let copied = copy_member(key, Cow::Borrowed(value), remaining, depth)?;
            Some((key.clone(), copied))
        })
        .collect()
}
fn truncated() -> Value {
    json!({"_truncated":true,"reason":"audit body exceeds capture budget"})
}
fn charge(remaining: &mut usize, amount: usize) -> Option<()> {
    *remaining = remaining.checked_sub(amount)?;
    Some(())
}

// Charge before allocating or retaining a value, and move already-owned response data.
// An oversized body is replaced as a whole to avoid creating malformed partial JSON.
fn copy_body(value: Cow<'_, Value>, remaining: &mut usize, depth: usize) -> Option<Value> {
    charge(remaining, 16)?;
    if depth > 128 {
        return None;
    }
    Some(match value {
        Cow::Borrowed(Value::Object(values)) => {
            Value::Object(copy_object(values, remaining, depth)?)
        }
        Cow::Owned(Value::Object(mut values)) => {
            for (key, value) in &mut values {
                *value = copy_member(key, Cow::Owned(std::mem::take(value)), remaining, depth)?;
            }
            Value::Object(values)
        }
        Cow::Borrowed(Value::Array(values)) => Value::Array(
            values
                .iter()
                .map(|v| copy_body(Cow::Borrowed(v), remaining, depth + 1))
                .collect::<Option<Vec<_>>>()?,
        ),
        Cow::Owned(Value::Array(mut values)) => {
            for value in &mut values {
                *value = copy_body(Cow::Owned(std::mem::take(value)), remaining, depth + 1)?;
            }
            Value::Array(values)
        }
        scalar => {
            if let Value::String(value) = scalar.as_ref() {
                charge(remaining, value.len().saturating_mul(2))?;
            }
            scalar.into_owned()
        }
    })
}

/// Scrub secrets and cap the queued body without copying oversized JSON.
#[must_use]
pub fn capture(value: &Value) -> Value {
    copy_body(Cow::Borrowed(value), &mut { MAX_AUDIT_BODY_BYTES }, 0).unwrap_or_else(truncated)
}

/// Reuse the owned JSON allocations while applying the same recording policy.
#[must_use]
pub fn capture_owned(value: Value) -> Value {
    copy_body(Cow::Owned(value), &mut { MAX_AUDIT_BODY_BYTES }, 0).unwrap_or_else(truncated)
}

impl crate::MemoryEngine {
    /// Resolve the bank audit policy before starting an HTTP or worker event.
    pub async fn begin_audit(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        action: &str,
        transport: &'static str,
        ctx: &RequestContext,
    ) -> Option<Event> {
        if !allowed(&self.config, action) && !destructive(action) {
            return None;
        }
        let (config, unavailable) = if allowed(&self.config, action) {
            match self.resolver.resolve(bank, ctx).await {
                Ok(config) => (config, false),
                Err(error) => {
                    tracing::warn!(%bank,%error,"Audit configuration resolution failed; using deployment default");
                    (self.config.clone(), true)
                }
            }
        } else {
            (self.config.clone(), false)
        };
        Event::begin(&self.store, schema, &config, bank, action, transport, ctx).map(|mut event| {
            // A missing effective config must not expose unscreened retain content.
            if unavailable && retained_input(action) {
                event.request_omission = Some("bank configuration unavailable");
            }
            event
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_regular_bodies_scrubs_secrets_and_bounds_copy() {
        let value = json!({"items":[{"content":"Alice moved to Berlin"}],"api_key":"secret","nested":{"secret":"also secret","count":4},"image_base64":"image"});
        assert_eq!(capture_owned(value.clone()), capture(&value));
        assert_eq!(
            capture(&value),
            json!({"items":[{"content":"Alice moved to Berlin"}],"api_key":"[redacted]","nested":{"secret":"[redacted]","count":4},"image_base64":"[redacted]"})
        );
        assert_eq!(
            capture(&json!({"content":"x".repeat(MAX_AUDIT_BODY_BYTES)}))["_truncated"],
            true
        );
        assert!(destructive("delete_bank"));
        assert!(!destructive("retain"));
    }
    #[test]
    #[ignore = "release benchmark"]
    fn doc16_pass2_benchmark_audit_response_capture() {
        use std::{hint::black_box, time::Instant};
        let items=(0..50).map(|i|json!({"id":i,"content":"Paris is a city. ".repeat(500),"metadata":{"api_key":"redacted","tags":["sample"]}})).collect::<Vec<_>>();
        let body = serde_json::to_vec(&json!({"items":items})).unwrap();
        let expected = capture(&serde_json::from_slice(&body).unwrap());
        assert_eq!(
            capture_owned(serde_json::from_slice(&body).unwrap()),
            expected
        );
        let mut timings = [Vec::new(), Vec::new()];
        for round in 0..9 {
            for owned in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..200 {
                    let parsed = serde_json::from_slice(black_box(&body)).unwrap();
                    black_box(if owned {
                        capture_owned(parsed)
                    } else {
                        capture(&parsed)
                    });
                }
                timings[usize::from(owned)].push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        for t in &mut timings {
            t.sort_by(f64::total_cmp);
        }
        eprintln!(
            "400 KiB JSON x 200: borrowed copy {:.3} ms, owned scrub {:.3} ms",
            timings[0][4], timings[1][4]
        );
    }
}
