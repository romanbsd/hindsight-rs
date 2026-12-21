//! Per-runtime metrics and operation-scoped model-call telemetry (D-109).
mod context;
mod runtime;
pub use context::{
    DeferredTrace, ModelCall, ModelUsage, OperationTrace, TraceRecord, TraceSink,
    parse_traceparent, trace_span,
};
pub use runtime::RuntimeMonitor;

use crate::{Error, RequestContext, Result, config::HindsightConfig};
use metrics::{Key, Label, Level, Metadata, Recorder};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusRecorder};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

const META: Metadata<'static> = Metadata::new("hindsight", Level::INFO, Some(module_path!()));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TraceDetail {
    Disabled,
    Metadata,
    Full,
}

/// The single metrics registry for a service or worker runtime.
pub struct Telemetry {
    recorder: Arc<PrometheusRecorder>,
    pub(crate) include_bank: bool,
    pub(crate) include_tenant: bool,
    pub(crate) trace_detail: TraceDetail,
    pub(crate) trace_max_chars: usize,
    pub(crate) scopes: Vec<String>,
    pub(crate) exclude: Vec<String>,
    waiting: Arc<AtomicUsize>,
    acquire_wait: metrics::Histogram,
}

fn build_recorder() -> Result<PrometheusRecorder> {
    // Reference scrape at Doc16 pinned names and explicit histogram buckets (D-110).
    const DEFAULT: &[f64] = &[
        0., 5., 10., 25., 50., 75., 100., 250., 500., 750., 1000., 2500., 5000., 7500., 10000.,
    ];
    const PHASE: &[f64] = &[
        0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1., 2.5, 5., 10.,
    ];
    let mut builder = PrometheusBuilder::new();
    for (name, buckets) in [
        (
            "hindsight_http_duration_seconds",
            &[
                0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5., 10., 30.,
            ][..],
        ),
        (
            "hindsight_operation_duration_seconds",
            &[
                0.1, 0.25, 0.5, 0.75, 1., 2., 3., 5., 7.5, 10., 15., 20., 30., 60., 120.,
            ][..],
        ),
        (
            "hindsight_llm_duration_seconds",
            &[0.1, 0.25, 0.5, 1., 2., 3., 5., 10., 15., 30., 60., 120.][..],
        ),
        (
            "hindsight_event_loop_lag_seconds",
            &[
                0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1., 2., 5.,
            ][..],
        ),
        ("hindsight_recall_phase_duration_seconds", PHASE),
        ("hindsight_knowledge_search_phase_duration_seconds", PHASE),
        ("hindsight_event_loop_stall_duration_seconds", DEFAULT),
        ("hindsight_db_pool_acquire_wait_seconds", DEFAULT),
        ("hindsight_retain_phase_duration_seconds", DEFAULT),
        ("hindsight_knowledge_ingest_phase_duration_seconds", DEFAULT),
        ("hindsight_validator_phase_duration_seconds", DEFAULT),
    ] {
        builder = builder
            .set_buckets_for_metric(Matcher::Full(name.into()), buckets)
            .map_err(anyhow::Error::from)?;
    }
    Ok(builder.build_recorder())
}

impl Telemetry {
    /// Validate static telemetry settings and construct an isolated recorder.
    /// # Errors
    /// Returns invalid trace or watchdog settings.
    pub fn new(config: &HindsightConfig) -> Result<Self> {
        let trace_max_chars = usize::try_from(config.llm_trace_max_chars)
            .ok()
            .filter(|n| (1..=1_000_000).contains(n))
            .ok_or_else(|| {
                Error::BadRequest("LLM_TRACE_MAX_CHARS must be between 1 and 1000000".into())
            })?;
        if !matches!(config.llm_trace_detail.as_str(), "full" | "metadata")
            || config.loop_watchdog_stall_threshold_ms <= 0
            || config.loop_watchdog_poll_interval_ms <= 0
            || !config.loop_lag_report_seconds.is_finite()
            || config.loop_lag_report_seconds < 0.
            || config.retention_sweep_interval_seconds < 0
        {
            return Err(Error::BadRequest("Invalid telemetry configuration".into()));
        }
        let recorder = build_recorder()?;
        let acquire_wait = recorder.register_histogram(
            &Key::from_name("hindsight_db_pool_acquire_wait_seconds"),
            &META,
        );
        Ok(Self {
            recorder: Arc::new(recorder),
            acquire_wait,
            include_bank: config.metrics_include_bank_id,
            include_tenant: config.metrics_include_tenant,
            trace_detail: match (config.llm_trace_enabled, config.llm_trace_detail.as_str()) {
                (true, "full") => TraceDetail::Full,
                (true, _) => TraceDetail::Metadata,
                (false, _) => TraceDetail::Disabled,
            },
            trace_max_chars,
            scopes: config
                .llm_trace_scopes
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            exclude: config
                .llm_trace_exclude_scopes
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            waiting: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Reuse the HTTP recorder handles without a process-global recorder.
    #[must_use]
    pub fn recorder(&self) -> Arc<PrometheusRecorder> {
        self.recorder.clone()
    }
    #[must_use]
    pub fn render(&self) -> String {
        self.recorder.handle().render()
    }
    pub fn counter(&self, name: &'static str, labels: &[Label], value: u64) {
        self.recorder
            .register_counter(&Key::from_parts(name, labels.to_vec()), &META)
            .increment(value);
    }
    pub fn gauge(&self, name: &'static str, labels: &[Label], value: f64) {
        self.recorder
            .register_gauge(&Key::from_parts(name, labels.to_vec()), &META)
            .set(value);
    }
    pub fn histogram(&self, name: &'static str, labels: &[Label], value: f64) {
        self.recorder
            .register_histogram(&Key::from_parts(name, labels.to_vec()), &META)
            .record(value);
    }
    pub(crate) fn register_watchdog_metrics(&self) {
        self.counter("hindsight_event_loop_stalls_total", &[], 0);
        let _ = self.recorder.register_histogram(
            &Key::from_name("hindsight_event_loop_stall_duration_seconds"),
            &META,
        );
    }
    /// A cancellation-safe pool wait measurement.
    #[must_use]
    pub fn pool_wait(&self) -> PoolWait {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        PoolWait {
            waiting: self.waiting.clone(),
            histogram: self.acquire_wait.clone(),
            start: Instant::now(),
        }
    }
    #[must_use]
    pub fn pool_waiting(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }
    #[must_use]
    pub fn tenant_labels(&self, ctx: &RequestContext) -> Vec<Label> {
        if self.include_tenant {
            vec![Label::new(
                "tenant",
                ctx.schema.as_deref().unwrap_or("public").to_owned(),
            )]
        } else {
            Vec::new()
        }
    }
    pub(crate) fn operation_labels(&self, bank: &str, ctx: &RequestContext) -> Vec<Label> {
        let mut labels = self.tenant_labels(ctx);
        if self.include_bank {
            labels.push(Label::new("bank_id", bank.to_owned()));
        }
        labels
    }
    pub fn retained_document(&self, bank: &str, ctx: &RequestContext, memory_count: usize) {
        let mut labels = self.operation_labels(bank, ctx);
        labels.push(Label::new(
            "outcome",
            if memory_count > 0 {
                "facts"
            } else {
                "no_facts"
            },
        ));
        self.counter("hindsight_retain_documents_total", &labels, 1);
    }
    /// Record the outcome of a worker task only after its terminal transition commits.
    pub fn worker_operation_result(
        &self,
        bank: &str,
        operation: &str,
        ctx: &RequestContext,
        outcome: &'static str,
        seconds: f64,
    ) {
        let mut labels = self.operation_labels(bank, ctx);
        labels.extend([
            Label::new("operation", operation.to_owned()),
            Label::new("source", "worker"),
            Label::new("budget", ""),
            Label::new("max_tokens", ""),
            Label::new("success", outcome),
        ]);
        self.counter("hindsight_operation_operations_total", &labels, 1);
        self.histogram("hindsight_operation_duration_seconds", &labels, seconds);
    }
    pub fn validator_phase(
        &self,
        ctx: &RequestContext,
        operation: &str,
        hook: &'static str,
        seconds: f64,
    ) {
        let mut labels = self.tenant_labels(ctx);
        labels.extend([
            Label::new("operation", operation.to_owned()),
            Label::new("hook", hook),
        ]);
        self.histogram(
            "hindsight_validator_phase_duration_seconds",
            &labels,
            seconds,
        );
    }

    pub(crate) fn trace_scope(&self, scope: &str) -> bool {
        fn matches(pattern: &str, scope: &str) -> bool {
            pattern
                .strip_suffix('*')
                .map_or(pattern == scope, |prefix| scope.starts_with(prefix))
        }
        self.trace_detail != TraceDetail::Disabled
            && !self.exclude.iter().any(|p| matches(p, scope))
            && (self.scopes.is_empty() || self.scopes.iter().any(|p| matches(p, scope)))
    }
}

pub struct PoolWait {
    waiting: Arc<AtomicUsize>,
    histogram: metrics::Histogram,
    start: Instant,
}
impl Drop for PoolWait {
    fn drop(&mut self) {
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let duration = self.start.elapsed().as_secs_f64();
        self.histogram.record(duration);
        OperationTrace::phase("pg.acquire", duration);
    }
}

#[cfg(test)]
mod benchmarks {
    use super::*;
    use std::hint::black_box;
    #[test]
    #[ignore = "release comparison of pool-wait metric overhead"]
    fn benchmark_cached_pool_wait_handles() {
        let config = HindsightConfig::default();
        let n = 200_000;
        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..5 {
            let baseline = Telemetry::new(&config).unwrap();
            let candidate = Telemetry::new(&config).unwrap();
            let start = Instant::now();
            for _ in 0..n {
                let start = Instant::now();
                let gauge = baseline
                    .recorder
                    .register_gauge(&Key::from_name("hindsight_db_pool_waiting"), &META);
                gauge.increment(1.);
                baseline.waiting.fetch_add(1, Ordering::Relaxed);
                baseline.waiting.fetch_sub(1, Ordering::Relaxed);
                gauge.decrement(1.);
                baseline
                    .recorder
                    .register_histogram(
                        &Key::from_name("hindsight_db_pool_acquire_wait_seconds"),
                        &META,
                    )
                    .record(start.elapsed().as_secs_f64());
            }
            old.push(start.elapsed());
            let start = Instant::now();
            for _ in 0..n {
                drop(black_box(candidate.pool_wait()));
            }
            new.push(start.elapsed());
            assert_eq!(candidate.pool_waiting(), 0);
            assert_eq!(baseline.pool_waiting(), 0);
            let count = |telemetry: &Telemetry| {
                telemetry
                    .render()
                    .lines()
                    .find(|line| line.starts_with("hindsight_db_pool_acquire_wait_seconds_count "))
                    .unwrap()
                    .to_owned()
            };
            assert_eq!(count(&baseline), count(&candidate));
        }
        old.sort_unstable();
        new.sort_unstable();
        eprintln!("telemetry {n} pool waits: {:?} -> {:?}", old[2], new[2]);
    }
}
