//! Hindsight HTTP API and optional embedded operation worker.

use hs_core::{Error, Result, config::HindsightConfig};
use hs_engine::worker::Worker;
use std::{future, process::ExitCode, sync::Arc, time::Duration};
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
    hindsight::initialize_logging(&config)?;
    let runtime = hindsight::initialize_engine(config.clone()).await?;
    if !config.lazy_reranker {
        let timeout = Duration::try_from_secs_f64(config.model_init_timeout)
            .map_err(|_| Error::BadRequest("Invalid model initialization timeout".into()))?;
        tokio::time::timeout(timeout, runtime.engine.warm_reranker())
            .await
            .map_err(|_| Error::Upstream("Reranker initialization timed out".into()))??;
    }
    let mut state = hs_api::AppState::new(
        runtime.store.clone(),
        runtime.engine.clone(),
        config.clone(),
        runtime.resolver,
    )?;
    let worker = config
        .worker_enabled
        .then(|| Worker::new(runtime.engine))
        .transpose()?;
    if let Some(worker) = &worker {
        state = state.with_worker_status(worker.status());
    }
    let state = Arc::new(state);
    let router = hs_api::router(state.clone())?;
    let listener =
        tokio::net::TcpListener::bind((config.host.as_deref().unwrap_or("0.0.0.0"), config.port))
            .await
            .map_err(anyhow::Error::from)?;
    tracing::info!(address=%listener.local_addr().map_err(anyhow::Error::from)?,"Hindsight API listening");
    let shutdown = CancellationToken::new();
    let signal = tokio::spawn(hindsight::wait_signal(shutdown.clone()));
    let mut server = tokio::spawn(
        axum::serve(listener, router)
            .with_graceful_shutdown(shutdown.clone().cancelled_owned())
            .into_future(),
    );
    let worker_run = async {
        if let Some(worker) = &worker {
            worker.run(shutdown.clone()).await
        } else {
            future::pending().await
        }
    };
    tokio::pin!(worker_run);
    let result = tokio::select! {
        output=&mut server=>{
            shutdown.cancel();
            if worker.is_some() {worker_run.await?;}
            output.map_err(anyhow::Error::from)?.map_err(anyhow::Error::from).map_err(Error::from)
        },
        output=&mut worker_run=>{
            shutdown.cancel();
            server.await.map_err(anyhow::Error::from)?.map_err(anyhow::Error::from)?;
            output
        }
    };
    signal.abort();
    state.shutdown().await?;
    runtime.store.pool().close().await;
    result
}
