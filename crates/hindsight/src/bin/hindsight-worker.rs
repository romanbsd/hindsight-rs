//! Standalone PostgreSQL worker, with health and Prometheus-format metrics.
use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, header},
    response::IntoResponse,
    routing::get,
};
use clap::{Arg, ArgMatches, Command, value_parser};
use hs_core::{Error, Result, config::HindsightConfig};
use hs_engine::worker::{Worker, WorkerStatus};
use hs_store::PgStore;
use serde_json::json;
use std::{process::ExitCode, sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

#[derive(Clone)]
struct Service {
    store: Arc<PgStore>,
    status: Arc<WorkerStatus>,
    id: String,
}
async fn health(State(state): State<Service>) -> impl IntoResponse {
    let db = tokio::time::timeout(Duration::from_secs(2), state.store.ping())
        .await
        .is_ok_and(|result| result.is_ok());
    let ready = db && state.status.ready();
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(
            json!({"status":if ready{"healthy"}else{"unhealthy"},"database":if db{"healthy"}else{"unhealthy"},"worker_id":state.id,"is_shutdown":!state.status.ready()}),
        ),
    )
}
async fn live() -> impl IntoResponse {
    Json(json!({"status":"healthy"}))
}
async fn metrics(State(state): State<Service>) -> impl IntoResponse {
    let telemetry = state.store.telemetry();
    telemetry.gauge(
        "hindsight_worker_active_tasks",
        &[],
        f64::from(u32::try_from(state.status.active()).unwrap_or(u32::MAX)),
    );
    telemetry.gauge(
        "hindsight_worker_max_slots",
        &[],
        f64::from(u32::try_from(state.status.capacity()).unwrap_or(u32::MAX)),
    );
    telemetry.gauge(
        "hindsight_worker_ready",
        &[],
        f64::from(u8::from(state.status.ready())),
    );
    let body = state.store.render_metrics();
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

fn cli() -> Command {
    Command::new("hindsight-worker")
        .about("Hindsight distributed task processor")
        .arg(
            Arg::new("worker-id")
                .long("worker-id")
                .help("Worker identifier"),
        )
        .arg(
            Arg::new("poll-interval")
                .long("poll-interval")
                .value_parser(value_parser!(i64))
                .help("Poll interval in milliseconds"),
        )
        .arg(
            Arg::new("http-port")
                .long("http-port")
                .value_parser(value_parser!(u16))
                .help("Metrics and health HTTP port"),
        )
        .arg(
            Arg::new("http-host")
                .long("http-host")
                .default_value("0.0.0.0")
                .help("HTTP host to bind"),
        )
        .arg(Arg::new("max-retries").long("max-retries").hide(true))
        .arg(Arg::new("log-level").long("log-level").hide(true))
}
fn apply_cli(config: &mut HindsightConfig, args: &ArgMatches) {
    if let Some(id) = args.get_one::<String>("worker-id") {
        config.worker_id = Some(id.clone());
    }
    if let Some(interval) = args.get_one::<i64>("poll-interval") {
        config.worker_poll_interval_ms = *interval;
    }
    if let Some(port) = args.get_one::<u16>("http-port") {
        config.worker_http_port = i64::from(*port);
    }
    if config.otel_service_name.is_none() {
        config.otel_service_name = Some("hindsight-worker".into());
    }
    for (flag, setting) in [
        ("max-retries", "HINDSIGHT_API_WORKER_MAX_RETRIES"),
        ("log-level", "HINDSIGHT_API_LOG_LEVEL"),
    ] {
        if args.get_one::<String>(flag).is_some() {
            eprintln!("--{flag} is ignored: set {setting} instead.");
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    match Box::pin(run()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Worker failed: {error}");
            ExitCode::FAILURE
        }
    }
}
async fn run() -> Result<()> {
    let args = cli().get_matches();
    let mut config = HindsightConfig::from_env()?;
    apply_cli(&mut config, &args);
    let config = Arc::new(config);
    hindsight::initialize_logging(&config)?;
    let runtime = hindsight::initialize_engine(config.clone()).await?;
    let worker = Worker::new(runtime.engine.clone())?;
    let store = runtime.store;
    store.start_runtime_monitor(&config)?;
    let port = u16::try_from(config.worker_http_port)
        .map_err(|_| Error::BadRequest("Invalid worker HTTP port".into()))?;
    let host = args
        .get_one::<String>("http-host")
        .map_or("0.0.0.0", String::as_str);
    let listener = tokio::net::TcpListener::bind((host, port))
        .await
        .map_err(anyhow::Error::from)?;
    let state = Service {
        store: store.clone(),
        status: worker.status(),
        id: worker.id().into(),
    };
    let router = Router::new()
        .route("/health", get(health))
        .route("/health/ready", get(health))
        .route("/health/live", get(live))
        .route("/metrics", get(metrics))
        .with_state(state);
    let shutdown = CancellationToken::new();
    let signal = tokio::spawn(hindsight::wait_signal(shutdown.clone()));
    let server_shutdown = shutdown.clone();
    let mut server = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(server_shutdown.cancelled_owned())
            .await
    });
    let worker_run = worker.run(shutdown.clone());
    tokio::pin!(worker_run);
    let result = tokio::select! {
        result=&mut worker_run=>{shutdown.cancel();result},
        result=&mut server=>{shutdown.cancel();worker_run.await?;result.map_err(anyhow::Error::from)?.map_err(anyhow::Error::from).map_err(Error::from)},
    };
    shutdown.cancel();
    signal.abort();
    if !server.is_finished() {
        let _ = server.await;
    }
    runtime.engine.drain_extensions().await;
    let cleanup = store.shutdown_observability().await;
    hindsight::shutdown_tracing().await;
    store.pool().close().await;
    result.and(cleanup)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worker_flags_override_environment_and_retired_flags_are_ignored() {
        let mut config = HindsightConfig::default();
        let retries = config.worker_max_retries;
        let log = config.log_level.clone();
        let args = cli()
            .try_get_matches_from([
                "hindsight-worker",
                "--worker-id",
                "fixture",
                "--poll-interval",
                "17",
                "--http-port",
                "34567",
                "--http-host",
                "127.0.0.1",
                "--max-retries",
                "9",
                "--log-level",
                "debug",
            ])
            .unwrap();
        apply_cli(&mut config, &args);
        assert_eq!(config.worker_id.as_deref(), Some("fixture"));
        assert_eq!(config.worker_poll_interval_ms, 17);
        assert_eq!(config.worker_http_port, 34567);
        assert_eq!(
            args.get_one::<String>("http-host").map(String::as_str),
            Some("127.0.0.1")
        );
        assert_eq!(config.worker_max_retries, retries);
        assert_eq!(config.log_level, log);
    }
}
