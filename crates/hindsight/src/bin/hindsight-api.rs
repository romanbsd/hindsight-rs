//! Hindsight HTTP API and optional embedded operation worker.

use hs_core::{Error, Result, config::HindsightConfig};
use std::{process::ExitCode, sync::Arc};
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("API startup or service failed: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<()> {
    let config = Arc::new(HindsightConfig::from_env()?);
    let hindsight::ServiceRuntime {
        state,
        store,
        worker,
    } = hindsight::initialize_service(config.clone(), !config.lazy_reranker).await?;
    let router = hs_api::router(state.clone())?;
    let listener =
        tokio::net::TcpListener::bind((config.host.as_deref().unwrap_or("0.0.0.0"), config.port))
            .await
            .map_err(anyhow::Error::from)?;
    tracing::info!(address=%listener.local_addr().map_err(anyhow::Error::from)?,"Hindsight API listening");
    let shutdown = CancellationToken::new();
    let drain = shutdown.clone();
    let service = async {
        axum::serve(listener, router)
            .with_graceful_shutdown(drain.cancelled_owned())
            .await
            .map_err(anyhow::Error::from)
            .map_err(Error::from)
    };
    hindsight::supervise_service(&state, &store, worker, shutdown, service).await
}
