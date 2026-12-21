//! Runtime-wide readiness lag and an out-of-runtime watchdog (D-013).
use super::Telemetry;
use crate::{Error, Result, config::HindsightConfig};
use std::{
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;

/// Activity is isolated from the measured runtime and explicitly drained.
pub struct RuntimeMonitor {
    stop: CancellationToken,
    watchdog: Option<thread::JoinHandle<()>>,
    lag: Option<tokio::task::JoinHandle<()>>,
}
impl RuntimeMonitor {
    /// Start optional lag and watchdog probes on the current runtime.
    /// # Errors
    /// Rejects invalid startup intervals or thread creation failure.
    pub fn start(telemetry: Arc<Telemetry>, config: &HindsightConfig) -> Result<Self> {
        let stop = CancellationToken::new();
        let runtime = Handle::try_current().map_err(anyhow::Error::from)?;
        let millis = |value: i64| {
            u64::try_from(value)
                .ok()
                .filter(|value| *value > 0)
                .map(Duration::from_millis)
                .ok_or_else(|| Error::BadRequest("Invalid runtime watchdog interval".into()))
        };
        let poll = millis(config.loop_watchdog_poll_interval_ms)?;
        let threshold = millis(config.loop_watchdog_stall_threshold_ms)?;
        let watchdog = if config.loop_watchdog_enabled {
            telemetry.register_watchdog_metrics();
            let stop = stop.clone();
            let metrics = telemetry.clone();
            Some(
                thread::Builder::new()
                    .name("hindsight-watchdog".into())
                    .spawn(move || watch(&runtime, &metrics, &stop, poll, threshold))
                    .map_err(anyhow::Error::from)?,
            )
        } else {
            None
        };
        let lag = if config.loop_lag_metric || config.loop_lag_report_seconds > 0. {
            let stop = stop.clone();
            let metrics = telemetry;
            let report = config.loop_lag_report_seconds;
            let record = config.loop_lag_metric;
            Some(tokio::spawn(async move {
                lag_probe(metrics, stop, record, report).await;
            }))
        } else {
            None
        };
        Ok(Self {
            stop,
            watchdog,
            lag,
        })
    }
    pub async fn shutdown(mut self) {
        self.stop.cancel();
        if let Some(task) = self.lag.take() {
            let _ = task.await;
        }
        if let Some(thread) = self.watchdog.take() {
            let _ = tokio::task::spawn_blocking(move || thread.join()).await;
        }
    }
}
impl Drop for RuntimeMonitor {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}
fn watch(
    runtime: &Handle,
    metrics: &Telemetry,
    stop: &CancellationToken,
    poll: Duration,
    threshold: Duration,
) {
    while !stop.is_cancelled() {
        let (send, recv) = mpsc::sync_channel(1);
        let started = Instant::now();
        let ping = runtime.spawn(async move {
            let _ = send.send(started.elapsed());
        });
        let mut warned = false;
        loop {
            if stop.is_cancelled() {
                ping.abort();
                return;
            }
            match recv.recv_timeout(poll.min(Duration::from_millis(100))) {
                Ok(elapsed) => {
                    if elapsed >= threshold {
                        metrics.counter("hindsight_event_loop_stalls_total", &[], 1);
                        metrics.histogram(
                            "hindsight_event_loop_stall_duration_seconds",
                            &[],
                            elapsed.as_secs_f64(),
                        );
                    }
                    break;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if !warned && started.elapsed() >= threshold {
                        tracing::warn!(elapsed=?started.elapsed(),"Runtime-wide scheduling stall detected");
                        warned = true;
                    }
                }
            }
        }
        let until = Instant::now() + poll;
        while !stop.is_cancelled() && Instant::now() < until {
            thread::sleep(
                Duration::from_millis(50).min(until.saturating_duration_since(Instant::now())),
            );
        }
    }
}
async fn lag_probe(
    metrics: Arc<Telemetry>,
    stop: CancellationToken,
    record: bool,
    report_seconds: f64,
) {
    let interval = Duration::from_millis(250);
    let report = Duration::try_from_secs_f64(report_seconds).unwrap_or_default();
    let mut last = Instant::now();
    let mut n = 0u32;
    let mut sum = 0.;
    let mut max = 0_f64;
    loop {
        let started = Instant::now();
        tokio::select! {()=stop.cancelled()=>return,()=tokio::time::sleep(interval)=>{}}
        let lag = started.elapsed().saturating_sub(interval).as_secs_f64();
        if record {
            metrics.histogram("hindsight_event_loop_lag_seconds", &[], lag);
        }
        if !report.is_zero() {
            n = n.saturating_add(1);
            sum += lag;
            max = max.max(lag);
            if last.elapsed() >= report {
                tracing::info!(
                    samples = n,
                    avg_seconds = sum / f64::from(n),
                    max_seconds = max,
                    "Runtime scheduling lag"
                );
                last = Instant::now();
                n = 0;
                sum = 0.;
                max = 0.;
            }
        }
    }
}

impl Telemetry {
    /// Update cheap runtime and process gauges immediately before scraping.
    #[allow(clippy::cast_precision_loss)] // Prometheus gauges are f64; process counters are observational.
    pub fn refresh_runtime_gauges(&self) {
        if let Ok(runtime) = Handle::try_current() {
            let metrics = runtime.metrics();
            self.gauge(
                "hindsight_runtime_workers",
                &[],
                metrics.num_workers() as f64,
            );
            self.gauge(
                "hindsight_runtime_alive_tasks",
                &[],
                metrics.num_alive_tasks() as f64,
            );
            self.gauge(
                "hindsight_runtime_global_queue_depth",
                &[],
                metrics.global_queue_depth() as f64,
            );
        }
        #[cfg(unix)]
        self.process_gauges();
    }
    #[cfg(unix)]
    #[allow(clippy::cast_precision_loss)] // Prometheus gauges use f64; metrics can round.
    fn process_gauges(&self) {
        use metrics::Label;
        use nix::sys::{
            resource::{UsageWho, getrusage},
            time::TimeValLike,
        };
        if let Ok(usage) = getrusage(UsageWho::RUSAGE_SELF) {
            self.gauge(
                "hindsight_process_cpu_seconds",
                &[Label::new("type", "user")],
                usage.user_time().num_microseconds() as f64 / 1_000_000.,
            );
            self.gauge(
                "hindsight_process_cpu_seconds",
                &[Label::new("type", "system")],
                usage.system_time().num_microseconds() as f64 / 1_000_000.,
            );
            let rss = usage.max_rss() as f64 * if cfg!(target_os = "linux") { 1024. } else { 1. };
            self.gauge(
                "hindsight_process_memory_bytes",
                &[Label::new("type", "rss_max")],
                rss,
            );
        }
        if let Some(fds) = open_fd_count() {
            self.gauge("hindsight_process_open_fds", &[], fds as f64);
        }
        if let Ok(threads) = std::fs::read_dir("/proc/self/task") {
            self.gauge("hindsight_process_threads", &[], threads.count() as f64);
        }
    }
}

#[cfg(unix)]
fn open_fd_count() -> Option<usize> {
    let dir = if cfg!(target_os = "linux") {
        "/proc/self/fd"
    } else {
        "/dev/fd"
    };
    // The directory enumeration itself may show its live descriptor.
    let entries = std::fs::read_dir(dir).ok()?;
    Some(
        entries
            .filter_map(std::result::Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.parse::<u32>().is_ok())
            })
            .count()
            .saturating_sub(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    #[test]
    fn open_fds_reports_real_descriptor_count() {
        if open_fd_count().is_none() {
            return;
        }
        let metrics = Telemetry::new(&HindsightConfig::default()).unwrap();
        let scrape = || {
            metrics.refresh_runtime_gauges();
            metrics
                .render()
                .lines()
                .find_map(|line| line.strip_prefix("hindsight_process_open_fds "))
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        let before = scrape();
        let files: Vec<_> = (0..8)
            .map(|_| std::fs::File::open("/dev/null").unwrap())
            .collect();
        let after = scrape();
        assert!(after >= before + 4., "{before} -> {after}");
        eprintln!("process open FDs on local scrape: {before} -> {after}");
        drop(files);
    }
    #[tokio::test(flavor = "current_thread")]
    async fn watchdog_detects_stall_and_shuts_down() {
        let config = HindsightConfig {
            loop_watchdog_poll_interval_ms: 5,
            loop_watchdog_stall_threshold_ms: 15,
            ..Default::default()
        };
        let metrics = Arc::new(Telemetry::new(&config).unwrap());
        let monitor = RuntimeMonitor::start(metrics.clone(), &config).unwrap();
        // Intentionally block the sole executor thread while the watchdog pings it.
        tokio::time::sleep(Duration::from_millis(10)).await;
        std::thread::sleep(Duration::from_millis(70));
        tokio::time::sleep(Duration::from_millis(50)).await;
        monitor.shutdown().await;
        let rendered = metrics.render();
        assert!(
            rendered.contains("hindsight_event_loop_stalls_total"),
            "{rendered}"
        );
        assert!(rendered.contains("hindsight_event_loop_stall_duration_seconds_count"));
    }
}
