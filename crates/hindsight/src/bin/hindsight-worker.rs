//! Standalone PostgreSQL worker, with health and Prometheus-format metrics.
use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, header},
    response::IntoResponse,
    routing::get,
};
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
    let body = format!(
        "# TYPE hindsight_worker_active_tasks gauge\nhindsight_worker_active_tasks {}\n# TYPE hindsight_worker_max_slots gauge\nhindsight_worker_max_slots {}\n# TYPE hindsight_worker_ready gauge\nhindsight_worker_ready {}\n",
        state.status.active(),
        state.status.capacity(),
        u8::from(state.status.ready())
    );
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Worker failed: {error}");
            ExitCode::FAILURE
        }
    }
}
async fn run() -> Result<()> {
    let config = Arc::new(HindsightConfig::from_env()?);
    hindsight::initialize_logging(&config)?;
    let runtime = hindsight::initialize_engine(config.clone()).await?;
    let worker = Worker::new(runtime.engine.clone())?;
    let store = runtime.store;
    let port = u16::try_from(config.worker_http_port)
        .map_err(|_| Error::BadRequest("Invalid worker HTTP port".into()))?;
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::UNSPECIFIED, port))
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
    store.pool().close().await;
    result
}
