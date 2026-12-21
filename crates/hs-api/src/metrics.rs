use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
    time::Instant,
};

use metrics::{Counter, Gauge, Histogram, Key, Level, Metadata, Recorder};
#[cfg(test)]
use metrics_exporter_prometheus::PrometheusBuilder;
use metrics_exporter_prometheus::PrometheusRecorder;

const META: Metadata<'static> = Metadata::new("hs_api", Level::INFO, Some(module_path!()));

type Routes = HashMap<String, HashMap<String, Arc<RouteMetrics>>>;

pub(crate) struct HttpMetrics {
    recorder: Arc<PrometheusRecorder>,
    routes: RwLock<Routes>,
}

struct RouteMetrics {
    labels: Vec<(&'static str, String)>,
    gauge: Gauge,
    canonical_gauge: Gauge,
    responses: RwLock<HashMap<u16, (Counter, Histogram)>>,
}

impl HttpMetrics {
    #[cfg(test)]
    pub fn new() -> Self {
        Self::shared(Arc::new(
            PrometheusBuilder::new()
                .set_buckets(&[
                    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5., 10., 30.,
                ])
                .expect("constant histogram buckets are valid")
                .build_recorder(),
        ))
    }

    pub fn shared(recorder: Arc<PrometheusRecorder>) -> Self {
        Self {
            recorder,
            routes: RwLock::new(HashMap::new()),
        }
    }

    fn register_route(
        &self,
        method: &str,
        endpoint: &str,
        tenant: Option<&str>,
    ) -> Arc<RouteMetrics> {
        let mut labels = vec![
            ("method", method.to_owned()),
            ("endpoint", endpoint.to_owned()),
        ];
        if let Some(tenant) = tenant {
            labels.push(("tenant", tenant.to_owned()));
        }
        let canonical_gauge = self.recorder.register_gauge(
            &Key::from_parts("hindsight_http_requests_in_progress_requests", &labels),
            &META,
        );
        let gauge = self.recorder.register_gauge(
            &Key::from_parts("hindsight_http_requests_in_progress", &labels),
            &META,
        );
        Arc::new(RouteMetrics {
            labels,
            gauge,
            canonical_gauge,
            responses: RwLock::new(HashMap::new()),
        })
    }

    pub fn request(&self, method: &str, endpoint: &str) -> RequestMetric<'_> {
        self.request_scoped(method, endpoint, None)
    }
    pub fn request_scoped(
        &self,
        method: &str,
        endpoint: &str,
        tenant: Option<&str>,
    ) -> RequestMetric<'_> {
        // HTTP extensions may contain arbitrary method names. Only standard
        // methods use the cache, whose remaining keys are fixed route templates.
        let route = if tenant.is_none()
            && matches!(
                method,
                "GET" | "HEAD" | "POST" | "PATCH" | "PUT" | "DELETE" | "OPTIONS"
            ) {
            let existing = self
                .routes
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(method)
                .and_then(|by_path| by_path.get(endpoint))
                .cloned();
            existing.unwrap_or_else(|| {
                self.routes
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .entry(method.to_owned())
                    .or_default()
                    .entry(endpoint.to_owned())
                    .or_insert_with(|| self.register_route(method, endpoint, None))
                    .clone()
            })
        } else {
            self.register_route(method, endpoint, tenant)
        };
        route.gauge.increment(1.0);
        route.canonical_gauge.increment(1.0);
        RequestMetric {
            metrics: self,
            started: Instant::now(),
            route,
            status: 499,
        }
    }

    #[cfg(test)]
    pub fn render(&self) -> String {
        self.recorder.handle().render()
    }
}

pub(crate) struct RequestMetric<'a> {
    metrics: &'a HttpMetrics,
    started: Instant,
    route: Arc<RouteMetrics>,
    pub status: u16,
}

impl Drop for RequestMetric<'_> {
    fn drop(&mut self) {
        self.route.gauge.decrement(1.0);
        self.route.canonical_gauge.decrement(1.0);
        let existing = self
            .route
            .responses
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&self.status)
            .cloned();
        let (counter, histogram) = existing.unwrap_or_else(|| {
            self.route
                .responses
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(self.status)
                .or_insert_with(|| {
                    let mut labels = self.route.labels.clone();
                    labels.push(("status_code", self.status.to_string()));
                    labels.push(("status_class", format!("{}xx", self.status / 100)));
                    (
                        self.metrics.recorder.register_counter(
                            &Key::from_parts("hindsight_http_requests_total", &labels),
                            &META,
                        ),
                        self.metrics.recorder.register_histogram(
                            &Key::from_parts("hindsight_http_duration_seconds", &labels),
                            &META,
                        ),
                    )
                })
                .clone()
        });
        counter.increment(1);
        histogram.record(self.started.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;

    fn previous(metrics: &HttpMetrics, method: &str, endpoint: &str, status: u16) {
        let mut labels = vec![
            ("method", method.to_owned()),
            ("endpoint", endpoint.to_owned()),
        ];
        let gauge = metrics.recorder.register_gauge(
            &Key::from_parts("hindsight_http_requests_in_progress", &labels),
            &META,
        );
        gauge.increment(1.);
        let started = Instant::now();
        gauge.decrement(1.);
        labels.push(("status_code", status.to_string()));
        labels.push(("status_class", format!("{}xx", status / 100)));
        metrics
            .recorder
            .register_counter(
                &Key::from_parts("hindsight_http_requests_total", &labels),
                &META,
            )
            .increment(1);
        metrics
            .recorder
            .register_histogram(
                &Key::from_parts("hindsight_http_duration_seconds", &labels),
                &META,
            )
            .record(started.elapsed().as_secs_f64());
    }

    #[test]
    fn cached_handles_preserve_labels_and_cancellation() {
        let metrics = HttpMetrics::new();
        for status in [200, 200, 422, 499] {
            let mut request = metrics.request("GET", "/live");
            request.status = status;
        }
        let baseline = HttpMetrics::new();
        for status in [200, 200, 422, 499] {
            previous(&baseline, "GET", "/live", status);
        }
        let counts = |text: String| {
            text.lines()
                .filter(|line| {
                    line.starts_with("hindsight_http_requests_total{")
                        || line.starts_with("hindsight_http_requests_in_progress{")
                })
                .map(str::to_owned)
                .collect::<std::collections::BTreeSet<_>>()
        };
        assert_eq!(counts(metrics.render()), counts(baseline.render()));
        assert!(metrics.render().contains("status_code=\"499\""));
        assert!(
            metrics
                .render()
                .contains("hindsight_http_requests_in_progress_requests{")
        );
    }

    #[test]
    #[ignore = "release benchmark for cached HTTP metrics"]
    fn benchmark_http_metrics() {
        let old = HttpMetrics::new();
        let new = HttpMetrics::new();
        let start = Instant::now();
        for i in 0..100_000 {
            let status = if i % 10 == 0 { 422 } else { 200 };
            previous(
                black_box(&old),
                "GET",
                "/v1/default/banks/{bank_id}/memories/list",
                status,
            );
        }
        let baseline = start.elapsed();
        let start = Instant::now();
        for i in 0..100_000 {
            let mut metric =
                black_box(&new).request("GET", "/v1/default/banks/{bank_id}/memories/list");
            metric.status = if i % 10 == 0 { 422 } else { 200 };
        }
        eprintln!(
            "17 cached metric handles: {baseline:?} -> {:?}",
            start.elapsed()
        );
    }
}

#[cfg(test)]
mod pass2_benchmarks {
    use super::*;
    use std::sync::{Barrier, Mutex};

    struct MutexRoute {
        gauge: Gauge,
        labels: Vec<(&'static str, String)>,
        statuses: Mutex<HashMap<u16, (Counter, Histogram)>>,
    }

    struct MutexMetrics {
        recorder: Arc<PrometheusRecorder>,
        routes: Mutex<HashMap<String, HashMap<String, Arc<MutexRoute>>>>,
    }

    impl MutexMetrics {
        fn new() -> Self {
            let recorder = HttpMetrics::new().recorder;
            Self {
                recorder,
                routes: Mutex::new(HashMap::new()),
            }
        }
        fn record(&self, method: &str, endpoint: &str, status: u16) {
            let route = {
                let mut routes = self.routes.lock().unwrap();
                if let Some(route) = routes.get(method).and_then(|paths| paths.get(endpoint)) {
                    route.clone()
                } else {
                    let labels = vec![
                        ("method", method.to_owned()),
                        ("endpoint", endpoint.to_owned()),
                    ];
                    let gauge = self.recorder.register_gauge(
                        &Key::from_parts("hindsight_http_requests_in_progress", &labels),
                        &META,
                    );
                    let route = Arc::new(MutexRoute {
                        gauge,
                        labels,
                        statuses: Mutex::new(HashMap::new()),
                    });
                    routes
                        .entry(method.into())
                        .or_default()
                        .insert(endpoint.into(), route.clone());
                    route
                }
            };
            route.gauge.increment(1.);
            let start = Instant::now();
            route.gauge.decrement(1.);
            let (counter, histogram) = route
                .statuses
                .lock()
                .unwrap()
                .entry(status)
                .or_insert_with(|| {
                    let mut labels = route.labels.clone();
                    labels.push(("status_code", status.to_string()));
                    labels.push(("status_class", format!("{}xx", status / 100)));
                    (
                        self.recorder.register_counter(
                            &Key::from_parts("hindsight_http_requests_total", &labels),
                            &META,
                        ),
                        self.recorder.register_histogram(
                            &Key::from_parts("hindsight_http_duration_seconds", &labels),
                            &META,
                        ),
                    )
                })
                .clone();
            counter.increment(1);
            histogram.record(start.elapsed().as_secs_f64());
        }
    }

    fn concurrent(threads: usize, record: impl Fn(&str, u16) + Sync) -> std::time::Duration {
        let start = Instant::now();
        let barrier = Barrier::new(threads);
        std::thread::scope(|scope| {
            for worker in 0..threads {
                let barrier = &barrier;
                let record = &record;
                scope.spawn(move || {
                    barrier.wait();
                    for i in 0..10_000 {
                        let path = if (i + worker) % 5 == 0 {
                            "/health"
                        } else {
                            "/v1/default/banks/{bank_id}/memories/list"
                        };
                        record(path, if i % 10 == 0 { 422 } else { 200 });
                    }
                });
            }
        });
        start.elapsed()
    }

    fn counts(text: &str) -> std::collections::BTreeSet<String> {
        text.lines()
            .filter(|line| {
                line.starts_with("hindsight_http_requests_total{")
                    || line.starts_with("hindsight_http_requests_in_progress{")
            })
            .map(str::to_owned)
            .collect()
    }

    #[test]
    #[ignore = "release concurrent metrics comparison"]
    fn benchmark_http_pass2_metrics() {
        for threads in [1, 4, 16, 32] {
            let mut baseline = Vec::new();
            let mut candidate = Vec::new();
            for trial in 0..3 {
                let old = MutexMetrics::new();
                let new = HttpMetrics::new();
                for before in [trial % 2 == 0, trial % 2 != 0] {
                    if before {
                        baseline.push(concurrent(threads, |path, status| {
                            old.record("GET", path, status);
                        }));
                    } else {
                        candidate.push(concurrent(threads, |path, status| {
                            let mut metric = new.request("GET", path);
                            metric.status = status;
                        }));
                    }
                }
                assert_eq!(
                    counts(&old.recorder.handle().render()),
                    counts(&new.render())
                );
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            eprintln!(
                "17 metrics threads={threads}: {:?} -> {:?}",
                baseline[1], candidate[1]
            );
        }
    }
}
