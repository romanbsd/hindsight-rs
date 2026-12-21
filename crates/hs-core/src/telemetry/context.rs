use super::{Telemetry, TraceDetail};
use crate::{Error, RequestContext, Result, Transport, types::JsonObject};
use jiff::Timestamp;
use metrics::Label;
use opentelemetry::{Context, propagation::TextMapPropagator, trace::TraceContextExt};
use opentelemetry_sdk::propagation::TraceContextPropagator;
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::HashMap, future::Future, sync::Arc, time::Instant};
use tracing::{Instrument, Span};
use tracing_opentelemetry::OpenTelemetrySpanExt;
use uuid::Uuid;

/// Database-compatible provider call row. Payloads contain only selected content.
#[derive(Clone, Serialize)]
pub struct TraceRecord {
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

/// An asynchronous, non-blocking destination owned by the storage runtime.
pub trait TraceSink: Send + Sync {
    fn enqueue(&self, schema: &str, row: TraceRecord);
    fn attach_memory_ids(&self, schema: &str, trace: &str, document: &str, ids: &[Uuid]);
}

/// Calls issued while an implicit bank is being prepared. The final committed
/// identity is supplied before enqueueing, so no trace can attach to a different
/// incarnation. Keep the deferred path bounded just like the runtime writer.
pub struct DeferredTrace {
    inner: Arc<DeferredRows>,
    sink: Arc<dyn TraceSink>,
}
struct DeferredRows {
    rows: std::sync::Mutex<(usize, Vec<(String, TraceRecord)>)>,
    telemetry: Arc<Telemetry>,
}
impl TraceSink for DeferredRows {
    fn enqueue(&self, schema: &str, row: TraceRecord) {
        let size = serde_json::to_vec(&row).map_or(usize::MAX, |bytes| bytes.len());
        let mut pending = self
            .rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pending.1.len() < 200 && size <= 32 * 1024 * 1024usize - pending.0 {
            pending.0 += size;
            pending.1.push((schema.to_owned(), row));
        } else {
            self.telemetry
                .counter("hindsight_llm_trace_dropped_total", &[], 1);
        }
    }
    fn attach_memory_ids(&self, _: &str, _: &str, _: &str, _: &[Uuid]) {}
}
impl DeferredTrace {
    pub fn publish(self, identity: Uuid) {
        let mut pending = self
            .inner
            .rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (schema, mut row) in pending.1.drain(..) {
            row.metadata
                .insert("bank_internal_id".into(), json!(identity));
            self.sink.enqueue(&schema, row);
        }
    }
}

/// Numeric provider usage. Missing provider data remains missing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelUsage {
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub cached: Option<u64>,
    pub total: Option<u64>,
    pub thoughts: Option<u64>,
}
impl ModelUsage {
    /// Aggregate reported counters across physical provider batches.
    pub fn merge(&mut self, other: Self) {
        fn sum(a: Option<u64>, b: Option<u64>) -> Option<u64> {
            match (a, b) {
                (Some(a), Some(b)) => Some(a.saturating_add(b)),
                (a, None) => a,
                (None, b) => b,
            }
        }
        self.input = sum(self.input, other.input);
        self.output = sum(self.output, other.output);
        self.cached = sum(self.cached, other.cached);
        self.total = sum(self.total, other.total);
        self.thoughts = sum(self.thoughts, other.thoughts);
    }
    /// Split a shared provider batch by cumulative input weight; rounding
    /// preserves the original aggregate exactly (D-109).
    #[must_use]
    pub fn share(self, start: u64, end: u64, total: u64) -> Self {
        let share = |count: Option<u64>| {
            count.map(|count| {
                let denom = u128::from(total.max(1));
                let count = u128::from(count);
                u64::try_from(count * u128::from(end) / denom - count * u128::from(start) / denom)
                    .unwrap_or(u64::MAX)
            })
        };
        Self {
            input: share(self.input),
            output: share(self.output),
            cached: share(self.cached),
            total: share(self.total),
            thoughts: share(self.thoughts),
        }
    }
}

/// Parse a W3C traceparent even when no exporter or sampled trace is configured.
#[must_use]
pub fn parse_traceparent(value: &str) -> Option<String> {
    let context = parent_context(value);
    context.span().span_context().is_valid().then(|| {
        // Normalize before persisting and preserve the sampling flag.
        let span = context.span();
        let span = span.span_context();
        format!(
            "00-{}-{}-{:02x}",
            span.trace_id(),
            span.span_id(),
            span.trace_flags().to_u8()
        )
    })
}
fn parent_context(value: &str) -> Context {
    TraceContextPropagator::new().extract(&HashMap::from([(
        "traceparent".to_owned(),
        value.to_owned(),
    )]))
}
/// Attach a validated caller parent to a native tracing span.
pub fn trace_span(span: &Span, ctx: &RequestContext) {
    if let Some(parent) = ctx.traceparent.as_deref() {
        let _ = span.set_parent(parent_context(parent));
    }
}

#[derive(Clone)]
pub struct OperationTrace {
    telemetry: Arc<Telemetry>,
    sink: Arc<dyn TraceSink>,
    schema: String,
    bank: String,
    operation: &'static str,
    trace_operation: &'static str,
    budget: Option<crate::types::Budget>,
    max_tokens: Option<i64>,
    trace_id: Arc<str>,
    span_id: Arc<str>,
    metadata: JsonObject,
    labels: Vec<Label>,
}
tokio::task_local! { static ACTIVE: Arc<OperationTrace>; }

impl OperationTrace {
    /// Attach the committed memories to every trace row for this retained document.
    pub fn created_memories(document: &str, ids: &[Uuid]) {
        let _ = ACTIVE.try_with(|ctx| {
            if ctx.telemetry.trace_detail != TraceDetail::Disabled && !ids.is_empty() {
                ctx.sink
                    .attach_memory_ids(&ctx.schema, &ctx.trace_id, document, ids);
            }
        });
    }
    /// Associate consolidated source memory IDs with subsequent model calls.
    pub async fn source_memories<F: Future>(ids: &[Uuid], future: F) -> F::Output {
        if let Some(ctx) = Self::current() {
            let mut ctx = (*ctx).clone();
            ctx.metadata.insert("source_memory_ids".into(), json!(ids));
            ctx.scope(future).await
        } else {
            future.await
        }
    }
    #[must_use]
    pub fn new(
        telemetry: Arc<Telemetry>,
        sink: Arc<dyn TraceSink>,
        bank: &str,
        operation: &'static str,
        ctx: &RequestContext,
    ) -> Self {
        let mut metadata = JsonObject::new();
        if let Some(id) = ctx.operation_id {
            metadata.insert("operation_id".into(), json!(id));
        }
        if let Some(traceparent) = ctx.traceparent.as_deref() {
            let parent = parent_context(traceparent);
            let span = parent.span();
            if span.span_context().is_valid() {
                metadata.insert(
                    "otel_trace_id".into(),
                    json!(span.span_context().trace_id().to_string()),
                );
            }
        }
        if let Some((resolved, id)) = &ctx.trace_bank_identity
            && resolved == bank
        {
            metadata.insert("bank_internal_id".into(), json!(id));
        }
        let labels = telemetry.tenant_labels(ctx);
        let inherited = Self::current();
        let enclosing = inherited
            .as_ref()
            .filter(|parent| parent.belongs_to(ctx.schema.as_deref().unwrap_or("public"), bank));
        let trace_operation = enclosing
            .filter(|parent| {
                matches!(
                    parent.trace_operation,
                    "refresh_mental_model" | "dry_run_refresh_mental_model"
                )
            })
            .map_or(operation, |parent| parent.trace_operation);
        if let Some(identity) = enclosing.and_then(|parent| parent.metadata.get("bank_internal_id"))
        {
            metadata
                .entry("bank_internal_id")
                .or_insert_with(|| identity.clone());
        }
        Self {
            telemetry,
            sink,
            schema: ctx.schema.clone().unwrap_or_else(|| "public".to_owned()),
            bank: bank.to_owned(),
            operation,
            trace_operation,
            budget: None,
            max_tokens: None,
            trace_id: inherited.as_ref().map_or_else(
                || Arc::from(Uuid::new_v4().to_string()),
                |parent| parent.trace_id.clone(),
            ),
            span_id: inherited.as_ref().map_or_else(
                || Arc::from(Uuid::new_v4().to_string()),
                |parent| parent.span_id.clone(),
            ),
            metadata,
            labels,
        }
    }
    #[must_use]
    pub fn belongs_to(&self, schema: &str, bank: &str) -> bool {
        self.schema == schema && self.bank == bank
    }
    #[must_use]
    pub fn defer_uncreated(mut self) -> (Self, Option<DeferredTrace>) {
        if self.metadata.contains_key("bank_internal_id")
            || self.telemetry.trace_detail == TraceDetail::Disabled
        {
            return (self, None);
        }
        let inner = Arc::new(DeferredRows {
            rows: std::sync::Mutex::new((0, Vec::new())),
            telemetry: self.telemetry.clone(),
        });
        let sink = std::mem::replace(&mut self.sink, inner.clone());
        (self, Some(DeferredTrace { inner, sink }))
    }
    /// Use an already-resolved bank incarnation to fence deferred model rows.
    #[must_use]
    pub fn with_identity(mut self, id: Uuid) -> Self {
        self.metadata
            .entry("bank_internal_id")
            .or_insert_with(|| json!(id));
        self
    }
    /// Scope calls to a committed plan or source bank incarnation.
    pub async fn identified<F: Future>(id: Uuid, future: F) -> F::Output {
        if let Some(ctx) = Self::current() {
            (*ctx).clone().with_identity(id).scope(future).await
        } else {
            future.await
        }
    }
    #[must_use]
    pub fn with_budget(mut self, budget: crate::types::Budget, max_tokens: Option<i64>) -> Self {
        self.budget = Some(budget);
        self.max_tokens = max_tokens;
        self
    }
    #[must_use]
    pub fn current() -> Option<Arc<Self>> {
        ACTIVE.try_with(Clone::clone).ok()
    }
    pub async fn scope<F: Future>(self, future: F) -> F::Output {
        ACTIVE.scope(Arc::new(self), future).await
    }
    /// Keep all nested model calls attributable while measuring terminal outcome.
    /// # Errors
    /// Propagates the operation result unchanged.
    pub async fn run<T>(
        mut self,
        ctx: &RequestContext,
        future: impl Future<Output = Result<T>>,
    ) -> Result<T> {
        let mut labels = self.telemetry.operation_labels(&self.bank, ctx);
        labels.push(Label::new("operation", self.operation));
        labels.push(Label::new(
            "budget",
            match self.budget {
                Some(crate::types::Budget::Low) => "low",
                Some(crate::types::Budget::Mid) => "mid",
                Some(crate::types::Budget::High) => "high",
                None => "",
            },
        ));
        labels.push(Label::new(
            "max_tokens",
            self.max_tokens.map_or_else(String::new, |n| n.to_string()),
        ));
        labels.push(Label::new(
            "source",
            if ctx.internal {
                "worker"
            } else {
                match ctx.transport {
                    Transport::Mcp => "mcp",
                    _ => "api",
                }
            },
        ));
        let span = tracing::info_span!("hindsight.operation", operation=self.operation, bank_id=%self.bank, request_id=ctx.request_id.as_deref().unwrap_or_default());
        if Self::current().is_none_or(|parent| {
            parent.metadata.get("otel_trace_id") != self.metadata.get("otel_trace_id")
        }) {
            trace_span(&span, ctx);
        }
        let cx = span.context();
        if cx.span().span_context().is_valid() {
            self.metadata.insert(
                "otel_trace_id".into(),
                json!(cx.span().span_context().trace_id().to_string()),
            );
        }
        let mut metric = ctx.worker_claim.is_none().then(|| OperationMetric {
            telemetry: self.telemetry.clone(),
            labels,
            start: Instant::now(),
            outcome: "cancelled",
        });
        let result = self.scope(future.instrument(span)).await;
        if let Some(metric) = &mut metric {
            metric.outcome = match &result {
                Ok(_) => "true",
                Err(Error::Cancelled) => "cancelled",
                Err(Error::Rejected { .. } | Error::Forbidden(_) | Error::Unauthorized(..)) => {
                    "rejected"
                }
                Err(_) => "false",
            };
        }
        result
    }
    /// Bind per-document metadata for an asynchronous extraction subtask.
    pub async fn document<F: Future>(id: Option<&str>, future: F) -> F::Output {
        if let Some(ctx) = Self::current() {
            let mut ctx = (*ctx).clone();
            if let Some(id) = id {
                ctx.metadata.insert("document_id".into(), json!(id));
            }
            ctx.scope(future).await
        } else {
            future.await
        }
    }
    pub fn phase(name: &'static str, seconds: f64) {
        let _ = ACTIVE.try_with(|ctx| {
            if name == "pg.acquire" && ctx.operation != "retain" {
                return;
            }
            let mut labels = ctx.labels.clone();
            labels.push(Label::new("phase", name));
            let (duration, calls) = match ctx.operation {
                "retain" => (
                    {
                        labels.push(Label::new("store", "PostgresMemories"));
                        "hindsight_retain_phase_duration_seconds"
                    },
                    Some("hindsight_retain_phase_calls_total"),
                ),
                "recall" | "reflect" => {
                    labels.push(Label::new("diagnostic", "false"));
                    ("hindsight_recall_phase_duration_seconds", None)
                }
                "knowledge_ingest" => (
                    "hindsight_knowledge_ingest_phase_duration_seconds",
                    Some("hindsight_knowledge_ingest_phase_calls_total"),
                ),
                "knowledge_search" => ("hindsight_knowledge_search_phase_duration_seconds", None),
                _ => return,
            };
            ctx.telemetry.histogram(duration, &labels, seconds);
            if let Some(calls) = calls {
                ctx.telemetry.counter(calls, &labels, 1);
            }
        });
    }
}
struct OperationMetric {
    telemetry: Arc<Telemetry>,
    labels: Vec<Label>,
    start: Instant,
    outcome: &'static str,
}
impl Drop for OperationMetric {
    fn drop(&mut self) {
        self.labels.push(Label::new("success", self.outcome));
        self.telemetry
            .counter("hindsight_operation_operations_total", &self.labels, 1);
        self.telemetry.histogram(
            "hindsight_operation_duration_seconds",
            &self.labels,
            self.start.elapsed().as_secs_f64(),
        );
    }
}

/// Own one provider call's bounded content and timing. Dropping an unfinished
/// call records cancellation without retaining arbitrary upstream payloads.
pub struct ModelCall {
    context: Option<Arc<OperationTrace>>,
    detail: TraceDetail,
    scope: String,
    provider: String,
    model: String,
    start: Instant,
    started_at: Timestamp,
    input: Option<Value>,
    info: JsonObject,
    finished: bool,
}
impl ModelCall {
    #[must_use]
    pub fn start(scope: &str, provider: &str, model: &str, input_count: Option<usize>) -> Self {
        let mut info = JsonObject::new();
        if let Some(count) = input_count {
            info.insert("input_count".into(), json!(count));
        }
        let context = OperationTrace::current();
        let detail = context
            .as_ref()
            .filter(|ctx| ctx.telemetry.trace_scope(scope))
            .map_or(TraceDetail::Disabled, |ctx| ctx.telemetry.trace_detail);
        Self {
            context,
            detail,
            scope: scope.into(),
            provider: provider.into(),
            model: model.into(),
            start: Instant::now(),
            started_at: Timestamp::now(),
            input: None,
            info,
            finished: false,
        }
    }
    #[must_use]
    pub fn full_limit(&self) -> Option<usize> {
        self.context
            .as_ref()
            .filter(|_| self.detail == TraceDetail::Full)
            .map(|ctx| ctx.telemetry.trace_max_chars)
    }
    pub fn capture_input(&mut self, capture: impl FnOnce(usize) -> Value) {
        if let Some(limit) = self.full_limit() {
            self.input = Some(truncate(capture(limit), limit));
        }
    }
    pub fn info(&mut self, name: &str, value: impl FnOnce() -> Value) {
        if self.full_limit().is_some() {
            self.info.insert(name.to_owned(), value());
        }
    }
    pub fn finish(
        &mut self,
        success: bool,
        usage: ModelUsage,
        output: impl FnOnce(usize) -> Value,
    ) {
        let output = self
            .full_limit()
            .filter(|_| success)
            .map(|limit| truncate(output(limit), limit));
        self.record(
            success,
            usage,
            output,
            if success {
                None
            } else {
                Some("Provider call failed")
            },
        );
    }
    fn record(
        &mut self,
        success: bool,
        usage: ModelUsage,
        output: Option<Value>,
        error: Option<&str>,
    ) {
        self.finished = true;
        let Some(ctx) = self.context.take() else {
            return;
        };
        let mut labels = ctx.labels.clone();
        labels.extend([
            Label::new("provider", self.provider.clone()),
            Label::new("model", self.model.clone()),
            Label::new("scope", self.scope.clone()),
            Label::new("success", if success { "true" } else { "false" }),
        ]);
        let seconds = self.start.elapsed().as_secs_f64();
        ctx.telemetry
            .histogram("hindsight_llm_duration_seconds", &labels, seconds);
        ctx.telemetry
            .counter("hindsight_llm_calls_total", &labels, 1);
        for (name, count) in [
            ("hindsight_llm_tokens_input_tokens_total", usage.input),
            ("hindsight_llm_tokens_output_tokens_total", usage.output),
            (
                "hindsight_llm_tokens_cached_input_tokens_total",
                usage.cached,
            ),
            ("hindsight_llm_tokens_thoughts_tokens_total", usage.thoughts),
        ] {
            if let Some(count) = count.filter(|n| *n > 0) {
                labels.push(Label::new("token_bucket", bucket(count)));
                ctx.telemetry.counter(name, &labels, count);
                labels.pop();
            }
        }
        if self.detail == TraceDetail::Disabled {
            return;
        }
        let num = |n: Option<u64>| n.and_then(|n| i32::try_from(n).ok()).filter(|n| *n > 0);
        let total = usage.total.or_else(|| {
            Some(
                usage
                    .input
                    .unwrap_or_default()
                    .saturating_add(usage.output.unwrap_or_default()),
            )
        });
        ctx.sink.enqueue(
            &ctx.schema,
            TraceRecord {
                id: Uuid::new_v4(),
                bank_id: Some(ctx.bank.clone()),
                operation: Some(ctx.trace_operation.into()),
                scope: Some(std::mem::take(&mut self.scope)),
                trace_id: Some(ctx.trace_id.to_string()),
                span_id: Some(Uuid::new_v4().to_string()),
                parent_span_id: Some(ctx.span_id.to_string()),
                provider: Some(std::mem::take(&mut self.provider)),
                model: Some(std::mem::take(&mut self.model)),
                status: if success {
                    "success".into()
                } else {
                    "error".into()
                },
                started_at: self.started_at,
                ended_at: Some(Timestamp::now()),
                duration_ms: Some(
                    i32::try_from(self.start.elapsed().as_millis()).unwrap_or(i32::MAX),
                ),
                input_tokens: num(usage.input),
                output_tokens: num(usage.output),
                cached_tokens: num(usage.cached),
                total_tokens: num(total),
                thoughts_tokens: num(usage.thoughts),
                input: self.input.take(),
                output,
                error: error
                    .filter(|_| ctx.telemetry.trace_detail == TraceDetail::Full)
                    .map(str::to_owned),
                llm_info: std::mem::take(&mut self.info),
                metadata: ctx.metadata.clone(),
            },
        );
    }
}
impl Drop for ModelCall {
    fn drop(&mut self) {
        if !self.finished {
            self.record(false, ModelUsage::default(), None, Some("Cancelled"));
        }
    }
}
fn bucket(n: u64) -> &'static str {
    match n {
        0..=99 => "0-100",
        100..=499 => "100-500",
        500..=999 => "500-1k",
        1000..=4999 => "1k-5k",
        5000..=9999 => "5k-10k",
        10_000..=49_999 => "10k-50k",
        _ => "50k+",
    }
}
fn truncate(value: Value, limit: usize) -> Value {
    let serialized = value.to_string();
    let mut chars = serialized.char_indices();
    if let Some((end, _)) = chars.nth(limit) {
        json!({"_truncated":true,"_original_chars":limit+1+chars.count(),"preview":&serialized[..end]})
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    #[derive(Default)]
    struct Sink(Mutex<Vec<TraceRecord>>);
    impl TraceSink for Sink {
        fn enqueue(&self, _: &str, row: TraceRecord) {
            self.0.lock().unwrap().push(row);
        }
        fn attach_memory_ids(&self, _: &str, _: &str, _: &str, _: &[Uuid]) {}
    }
    #[tokio::test]
    async fn scoped_metadata_retains_usage_and_w3c_without_content() {
        let config = crate::config::HindsightConfig {
            llm_trace_detail: "metadata".into(),
            llm_trace_exclude_scopes: vec!["decision_*".into()],
            ..Default::default()
        };
        let telemetry = Arc::new(Telemetry::new(&config).unwrap());
        let sink = Arc::new(Sink::default());
        let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00";
        let ctx = RequestContext {
            schema: Some("tenant".into()),
            traceparent: parse_traceparent(traceparent),
            operation_id: Some(Uuid::new_v4()),
            ..Default::default()
        };
        assert_eq!(ctx.traceparent.as_deref(), Some(traceparent));
        assert!(
            parse_traceparent("00-00000000000000000000000000000000-00f067aa0ba902b7-00").is_none()
        );
        OperationTrace::new(telemetry.clone(), sink.clone(), "bank", "retain", &ctx)
            .run(&ctx, async {
                OperationTrace::document(Some("doc"), async {
                    let mut call =
                        ModelCall::start("embedding_document", "openai", "test", Some(2));
                    call.capture_input(|_| panic!("metadata must not capture input"));
                    call.info("request", || panic!("metadata must not capture request"));
                    call.finish(
                        true,
                        ModelUsage {
                            input: Some(13),
                            ..Default::default()
                        },
                        |_| panic!("metadata must not capture output"),
                    );
                    let mut excluded =
                        ModelCall::start("decision_question", "openai", "test", None);
                    excluded.finish(true, ModelUsage::default(), |_| {
                        panic!("excluded scope must not capture content")
                    });
                })
                .await;
                Ok(())
            })
            .await
            .unwrap();
        let rows = sink.0.lock().unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.metadata["document_id"], "doc");
        assert_eq!(
            row.metadata["otel_trace_id"],
            "4bf92f3577b34da6a3ce929d0e0e4736"
        );
        assert_eq!(row.metadata["operation_id"], json!(ctx.operation_id));
        assert!(row.input.is_none() && row.output.is_none() && row.error.is_none());
        assert_eq!(row.input_tokens, Some(13));
        assert_eq!(row.llm_info["input_count"], 2);
        let metrics = telemetry.render();
        assert!(metrics.contains("hindsight_llm_tokens_input_tokens_total"));
        assert!(metrics.contains("hindsight_operation_operations_total"));
        assert!(!metrics.contains("bank_id=\"bank\""));
    }
    #[tokio::test]
    async fn reflect_calls_join_the_enclosing_refresh_label_and_identity() {
        let telemetry =
            Arc::new(Telemetry::new(&crate::config::HindsightConfig::default()).unwrap());
        let sink = Arc::new(Sink::default());
        let ctx = RequestContext::default();
        let bank_identity = Uuid::new_v4();
        for label in ["refresh_mental_model", "dry_run_refresh_mental_model"] {
            let trace = OperationTrace::new(telemetry.clone(), sink.clone(), "bank", label, &ctx)
                .with_identity(bank_identity);
            trace
                .run(&ctx, async {
                    let mut outer = ModelCall::start("embedding_document", "fixture", "test", None);
                    outer.finish(true, ModelUsage::default(), |_| Value::Null);
                    OperationTrace::new(telemetry.clone(), sink.clone(), "bank", "reflect", &ctx)
                        .run(&ctx, async {
                            let mut inner = ModelCall::start("reflect", "fixture", "test", None);
                            inner.finish(true, ModelUsage::default(), |_| Value::Null);
                            Ok(())
                        })
                        .await
                })
                .await
                .unwrap();
        }
        let rows = sink.0.lock().unwrap();
        assert_eq!(rows.len(), 4);
        for (pair, label) in rows
            .as_chunks::<2>()
            .0
            .iter()
            .zip(["refresh_mental_model", "dry_run_refresh_mental_model"])
        {
            assert!(
                pair.iter()
                    .all(|row| row.operation.as_deref() == Some(label)
                        && row.metadata["bank_internal_id"] == json!(bank_identity))
            );
            assert_eq!(pair[0].trace_id, pair[1].trace_id);
        }
        assert!(telemetry.render().contains("operation=\"reflect\""));
    }
    #[test]
    fn usage_shares_preserve_counts_and_truncation_is_unicode_safe() {
        let usage = ModelUsage {
            input: Some(101),
            total: Some(101),
            ..Default::default()
        };
        let mut actual = usage.share(0, 50, 101);
        actual.merge(usage.share(50, 101, 101));
        assert_eq!(actual, usage);
        let value = truncate(json!("🦀abc"), 2);
        assert_eq!(value["_truncated"], true);
        assert_eq!(value["preview"], "\"🦀");
    }
}

#[cfg(test)]
mod context_benchmarks {
    use super::*;
    struct Sink;
    impl TraceSink for Sink {
        fn enqueue(&self, _: &str, _: TraceRecord) {}
        fn attach_memory_ids(&self, _: &str, _: &str, _: &str, _: &[Uuid]) {}
    }
    #[test]
    #[ignore = "release benchmark for shared model-call attribution metadata"]
    fn benchmark_shared_context_metadata() {
        use std::hint::black_box;
        let config = crate::config::HindsightConfig {
            llm_trace_enabled: false,
            ..Default::default()
        };
        let metrics = Arc::new(Telemetry::new(&config).unwrap());
        let mut context = OperationTrace::new(
            metrics,
            Arc::new(Sink),
            "bank",
            "consolidation",
            &RequestContext::default(),
        );
        context.metadata.insert(
            "source_memory_ids".into(),
            json!((0..1000).map(|_| Uuid::new_v4()).collect::<Vec<_>>()),
        );
        let context = Arc::new(context);
        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            for _ in 0..20_000 {
                black_box((*context).clone());
            }
            old.push(start.elapsed());
            let start = Instant::now();
            for _ in 0..20_000 {
                black_box(context.clone());
            }
            new.push(start.elapsed());
        }
        old.sort_unstable();
        new.sort_unstable();
        assert_eq!(context.metadata, (*context).clone().metadata);
        eprintln!(
            "telemetry 20k model attribution snapshots w/1000 source IDs: {:?} -> {:?}",
            old[2], new[2]
        );
    }
}
