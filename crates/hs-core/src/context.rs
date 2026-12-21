use std::{borrow::Cow, collections::BTreeMap, fmt, sync::Arc};

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::{Error, Result, types::OperationId};

/// The origin of an operation, for audit logging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    #[default]
    Http,
    Mcp,
    System,
}

/// Exact worker ownership of a persisted operation.
#[derive(Clone, Debug)]
pub struct WorkerClaim {
    pub operation_id: OperationId,
    pub worker_id: String,
    pub claimed_at: jiff::Timestamp,
}

/// Operation and timestamp within a worker's schema-specific claim registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClaimStamp {
    pub operation_id: OperationId,
    pub claimed_at: jiff::Timestamp,
}

impl WorkerClaim {
    /// Identify this claim within its worker and schema.
    #[must_use]
    pub fn stamp(&self) -> ClaimStamp {
        ClaimStamp {
            operation_id: self.operation_id,
            claimed_at: self.claimed_at,
        }
    }

    /// Extract ownership only when both the worker and timestamp are present.
    #[must_use]
    pub fn from_operation(operation: &crate::types::AsyncOperation) -> Option<Self> {
        Some(Self {
            operation_id: operation.operation_id,
            worker_id: operation.worker_id.clone()?,
            claimed_at: operation.claimed_at?,
        })
    }
}

/// Credentials, tenant scope, and cooperative cancellation for an operation.
// These are independent protocol flags, including for background user requests.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Default)]
pub struct RequestContext {
    pub api_key: Option<Arc<str>>,
    pub api_key_id: Option<Arc<str>>,
    pub tenant_id: Option<Arc<str>>,
    /// PostgreSQL schema. An unset value uses the default schema.
    pub schema: Option<String>,
    pub internal: bool,
    pub mcp_authenticated: bool,
    pub transport: Transport,
    /// Forwarded headers keyed by lowercase header name.
    pub extra_headers: Arc<BTreeMap<String, String>>,
    pub cancel: CancellationToken,
    pub user_agent: Option<Arc<str>>,
    pub user_initiated: bool,
    pub sub_operation: bool,
    pub retry_count: u32,
    pub operation_id: Option<OperationId>,
    /// Validated W3C caller trace parent, persisted for user-initiated async work.
    pub traceparent: Option<String>,
    pub request_id: Option<Arc<str>>,
    /// Canonical bank and incarnation observed by the trusted transport.
    pub trace_bank_identity: Option<(String, uuid::Uuid)>,
    /// Creation receipt for applying server-owned template resources to this bank incarnation.
    pub template_bank_identity: Option<(String, uuid::Uuid)>,
    pub worker_claim: Option<WorkerClaim>,
    /// Trusted AND-ed scope from the compiled validator, never from a request body.
    pub tag_scope: Arc<[crate::types::TagGroup]>,
    pub write_tag_scope: Option<crate::scopes::WriteTagScope>,
    pub resolved_access: Option<Arc<ResolvedAccess>>,
}

/// The authenticated request and bank operation for which scope resolution ran.
/// Credentials and passthrough headers are shared and excluded from debug output.
#[derive(Clone)]
pub struct ResolvedAccess {
    schema: String,
    bank: String,
    operation: String,
    tenant_id: Option<Arc<str>>,
    api_key_id: Option<Arc<str>>,
    api_key: Option<Arc<str>>,
    user_agent: Option<Arc<str>>,
    headers: Arc<BTreeMap<String, String>>,
    transport: Transport,
}

impl ResolvedAccess {
    /// Record the identity and resource after successful scope resolution.
    #[must_use]
    pub fn new(ctx: &RequestContext, schema: String, bank: &str, operation: &str) -> Self {
        Self {
            schema,
            bank: bank.to_owned(),
            operation: operation.to_owned(),
            tenant_id: ctx.tenant_id.clone(),
            api_key_id: ctx.api_key_id.clone(),
            api_key: ctx.api_key.clone(),
            user_agent: ctx.user_agent.clone(),
            headers: ctx.extra_headers.clone(),
            transport: ctx.transport,
        }
    }

    /// A same-bank child can inherit the parent scope; other operations need
    /// their own resolution. Changed authentication inputs invalidate the snapshot.
    #[must_use]
    pub fn covers(&self, ctx: &RequestContext, schema: &str, bank: &str, operation: &str) -> bool {
        self.schema == schema
            && self.bank == bank
            && self.tenant_id == ctx.tenant_id
            && self.api_key_id == ctx.api_key_id
            && self.api_key == ctx.api_key
            && self.user_agent == ctx.user_agent
            && Arc::ptr_eq(&self.headers, &ctx.extra_headers)
            && self.transport == ctx.transport
            && (ctx.sub_operation || self.operation == operation)
    }
}

/// Trusted tenant identity and restrictions persisted with asynchronous work.
/// The field names match existing Rust and legacy task payloads (D-103).
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct QueuedAuthorization<'a> {
    #[serde(rename = "_tenant_id")]
    tenant: Option<Cow<'a, str>>,
    #[serde(rename = "_api_key_id")]
    key: Option<Cow<'a, str>>,
    #[serde(rename = "_tag_scope")]
    read: Cow<'a, [crate::types::TagGroup]>,
    #[serde(rename = "_write_tag_scope")]
    write: Option<Cow<'a, [String]>>,
    #[serde(rename = "_traceparent", skip_serializing_if = "Option::is_none")]
    traceparent: Option<Cow<'a, str>>,
    #[serde(
        rename = "_trace_bank_identity",
        skip_serializing_if = "Option::is_none"
    )]
    bank_identity: Option<(Cow<'a, str>, uuid::Uuid)>,
}

impl<'a> From<&'a RequestContext> for QueuedAuthorization<'a> {
    fn from(ctx: &'a RequestContext) -> Self {
        Self {
            tenant: ctx.tenant_id.as_deref().map(Cow::Borrowed),
            key: ctx.api_key_id.as_deref().map(Cow::Borrowed),
            read: Cow::Borrowed(&ctx.tag_scope),
            write: ctx
                .write_tag_scope
                .as_ref()
                .map(|scope| Cow::Borrowed(scope.patterns())),
            traceparent: ctx.traceparent.as_deref().map(Cow::Borrowed),
            bank_identity: ctx
                .trace_bank_identity
                .as_ref()
                .map(|(bank, id)| (Cow::Borrowed(bank.as_str()), *id)),
        }
    }
}

impl QueuedAuthorization<'_> {
    /// Serialize identity and scopes alongside the existing task fields.
    /// # Errors
    /// Rejects non-object task payloads or serialization failures.
    pub fn attach(ctx: &RequestContext, payload: serde_json::Value) -> Result<serde_json::Value> {
        let serde_json::Value::Object(mut payload) = payload else {
            return Err(Error::BadRequest(
                "Queued task payload must be an object".into(),
            ));
        };
        let serde_json::Value::Object(authorization) =
            serde_json::to_value(QueuedAuthorization::from(ctx)).map_err(anyhow::Error::from)?
        else {
            return Err(anyhow::anyhow!("Invalid queued authorization encoding").into());
        };
        payload.extend(authorization);
        Ok(serde_json::Value::Object(payload))
    }

    /// Restore the trusted identity and scopes from a task, including older tasks
    /// without auth metadata. Called only by the worker after verifying its claim.
    /// # Errors
    /// Rejects malformed stored authorization metadata.
    pub fn restore(payload: Option<&serde_json::Value>, ctx: &mut RequestContext) -> Result<()> {
        let authorization = match payload {
            Some(payload) if payload.is_object() => {
                Self::deserialize(payload).map_err(anyhow::Error::from)?
            }
            Some(_) => {
                return Err(Error::BadRequest(
                    "Queued task payload must be an object".into(),
                ));
            }
            None => Self::default(),
        };
        crate::types::TagGroup::validate_trusted_groups(&authorization.read)?;
        ctx.tenant_id = authorization.tenant.map(|value| Arc::from(value.as_ref()));
        ctx.api_key_id = authorization.key.map(|value| Arc::from(value.as_ref()));
        ctx.tag_scope = authorization.read.into_owned().into();
        ctx.write_tag_scope = authorization
            .write
            .map(|patterns| patterns.into_owned().into());
        ctx.traceparent = authorization
            .traceparent
            .as_deref()
            .and_then(crate::telemetry::parse_traceparent);
        ctx.trace_bank_identity = authorization
            .bank_identity
            .map(|(bank, id)| (bank.into_owned(), id));
        ctx.resolved_access = None;
        Ok(())
    }

    /// Restore a claimed task's authorization and its background origin.
    /// # Errors
    /// Rejects malformed or overly complex stored authorization.
    pub fn worker_context(
        payload: Option<&serde_json::Value>,
        ctx: &RequestContext,
        operation_id: OperationId,
        user_initiated: bool,
    ) -> Result<RequestContext> {
        let mut ctx = ctx.derive(|ctx| {
            ctx.internal = true;
            ctx.user_initiated = user_initiated;
            ctx.transport = Transport::System;
            ctx.mcp_authenticated = false;
            ctx.operation_id = Some(operation_id);
            ctx.api_key = None;
            ctx.extra_headers = Arc::default();
            ctx.user_agent = None;
        });
        Self::restore(payload, &mut ctx)?;
        Ok(ctx)
    }
}

impl fmt::Debug for RequestContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestContext")
            .field("transport", &self.transport)
            .field("internal", &self.internal)
            .field("operation_id", &self.operation_id)
            .field("retry_count", &self.retry_count)
            .finish_non_exhaustive()
    }
}

impl RequestContext {
    /// Create a trusted background operation scoped to one tenant schema.
    #[must_use]
    pub fn internal(schema: impl Into<String>) -> Self {
        Self {
            schema: Some(schema.into()),
            internal: true,
            transport: Transport::System,
            ..Self::default()
        }
    }

    /// Whether a validator supplied a restrictive read scope.
    #[must_use]
    pub fn has_read_scope(&self) -> bool {
        !self.tag_scope.is_empty()
    }

    /// Whether a validator supplied a write allowlist, including an empty list.
    #[must_use]
    pub fn has_write_scope(&self) -> bool {
        self.write_tag_scope.is_some()
    }

    /// Whether the caller is subject to either trusted tag-scope restriction.
    #[must_use]
    pub fn has_tag_scope(&self) -> bool {
        self.has_read_scope() || self.has_write_scope()
    }

    /// Copy the context, sharing its cancellation signal, and apply changes.
    #[must_use]
    pub fn derive(&self, update: impl FnOnce(&mut Self)) -> Self {
        let mut derived = self.clone();
        update(&mut derived);
        derived
    }

    /// Check whether the caller has cancelled the operation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] once the token has been cancelled.
    pub fn check_cancelled(&self) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_context_shares_cancellation_and_hides_credentials() {
        let original = RequestContext {
            api_key: Some("sensitive-value".into()),
            ..RequestContext::default()
        };
        let derived = original.derive(|context| context.sub_operation = true);
        assert!(!original.sub_operation);
        assert!(derived.sub_operation);
        assert!(derived.check_cancelled().is_ok());
        original.cancel.cancel();
        assert!(matches!(derived.check_cancelled(), Err(Error::Cancelled)));
        assert!(!format!("{derived:?}").contains("sensitive-value"));
    }
    #[test]
    fn queued_context_rejects_large_scope_and_restores_origin() {
        let ctx = RequestContext {
            api_key: Some("fixture-credential".into()),
            tenant_id: Some("fixture-user".into()),
            ..Default::default()
        };
        let id = uuid::Uuid::new_v4();
        let payload = QueuedAuthorization::attach(
            &ctx,
            serde_json::json!({"contents":[{"content":"fixture"}],"_tenant_id":"old"}),
        )
        .unwrap();
        assert_eq!(payload["contents"][0]["content"], "fixture");
        let worker = QueuedAuthorization::worker_context(Some(&payload), &ctx, id, true).unwrap();
        assert!(worker.internal && worker.user_initiated);
        assert_eq!(worker.operation_id, Some(id));
        assert!(worker.api_key.is_none());
        assert_eq!(worker.tenant_id.as_deref(), Some("fixture-user"));
        let oversized = serde_json::json!({"_tag_scope":vec![serde_json::json!({"tags":["allowed"]});crate::types::MAX_TAG_FILTER_NODES+1]});
        assert!(QueuedAuthorization::worker_context(Some(&oversized), &ctx, id, true).is_err());
        assert!(
            QueuedAuthorization::worker_context(Some(&serde_json::json!(42)), &ctx, id, true)
                .is_err()
        );
    }
    #[test]
    fn queued_authorization_preserves_scope_and_legacy_defaults() {
        let mut ctx = RequestContext::internal("tenant");
        ctx.tenant_id = Some("user".into());
        ctx.api_key_id = Some("key-id".into());
        ctx.api_key = Some("raw-secret".into());
        ctx.tag_scope = vec![
            serde_json::from_value(serde_json::json!({"tags":["allowed"],"match":"all_strict"}))
                .unwrap(),
        ]
        .into();
        ctx.write_tag_scope = Some(Vec::new().into());
        let payload =
            QueuedAuthorization::attach(&ctx, serde_json::json!({"type":"retain"})).unwrap();
        assert_eq!(payload["type"], "retain");
        assert_eq!(payload["_tenant_id"], "user");
        assert_eq!(payload["_api_key_id"], "key-id");
        assert!(!payload.to_string().contains("raw-secret"));
        let mut restored = RequestContext::internal("tenant");
        QueuedAuthorization::restore(Some(&payload), &mut restored).unwrap();
        assert_eq!(restored.tag_scope, ctx.tag_scope);
        assert_eq!(
            restored.write_tag_scope.as_ref().unwrap().patterns(),
            &[] as &[String]
        );
        assert!(restored.has_read_scope() && restored.has_write_scope());
        QueuedAuthorization::restore(Some(&serde_json::json!({"type":"retain"})), &mut restored)
            .unwrap();
        assert!(!restored.has_tag_scope());
        assert!(restored.tenant_id.is_none());
        assert!(
            QueuedAuthorization::restore(
                Some(&serde_json::json!({"_tag_scope": "bad"})),
                &mut restored
            )
            .is_err()
        );
        assert!(
            QueuedAuthorization::restore(
                Some(&serde_json::json!({"_tag_scope":[{"tags":["allowed"],"resolve":"fuzzy"}]})),
                &mut restored,
            )
            .is_err()
        );
        assert!(QueuedAuthorization::attach(&ctx, serde_json::json!(42)).is_err());
    }
}

#[cfg(test)]
mod pass2_bench {
    use super::*;
    use std::{hint::black_box, time::Instant};

    #[test]
    #[ignore = "release benchmark"]
    fn doc13_pass2_benchmark_context_clone() {
        for count in [0, 4, 64] {
            let tag_scope: Vec<crate::types::TagGroup> = (0..count)
                .map(|i| {
                    serde_json::from_value(
                        serde_json::json!({"tags":[format!("scope:{i}")],"match":"all_strict"}),
                    )
                    .unwrap()
                })
                .collect();
            let headers = (0..count)
                .map(|i| (format!("x-header-{i}"), "sample header value".to_owned()))
                .collect::<BTreeMap<_, _>>();
            let patterns = (0..count)
                .map(|i| format!("scope:{i}*"))
                .collect::<Vec<_>>();
            let ctx = RequestContext {
                api_key: Some("example-key".into()),
                api_key_id: Some("abc123".into()),
                tenant_id: Some("tenant_example".into()),
                user_agent: Some("example-agent".into()),
                schema: Some("tenant".into()),
                extra_headers: Arc::new(headers.clone()),
                tag_scope: tag_scope.clone().into(),
                write_tag_scope: Some(patterns.clone().into()),
                ..Default::default()
            };
            let old_identity = (
                ctx.api_key.as_deref().map(str::to_owned),
                ctx.api_key_id.as_deref().map(str::to_owned),
                ctx.tenant_id.as_deref().map(str::to_owned),
                ctx.user_agent.as_deref().map(str::to_owned),
                ctx.schema.clone(),
                ctx.cancel.clone(),
                headers,
                tag_scope,
                Some(patterns),
            );
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..7 {
                for new in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    for _ in 0..20_000 {
                        if new {
                            black_box(black_box(&ctx).clone());
                        } else {
                            black_box(black_box(&old_identity).clone());
                        }
                    }
                    times[usize::from(new)].push(start.elapsed());
                }
            }
            for values in &mut times {
                values.sort_unstable();
            }
            eprintln!(
                "doc13 pass2 9 20000 derived contexts, {count} groups/headers: {:?} -> {:?}",
                times[0][3], times[1][3]
            );
        }
    }
}
