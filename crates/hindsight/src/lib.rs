//! Shared storage initialization for the server and worker entry points.

use hs_core::{
    Error, Result,
    config::{DEFAULT_EMBEDDING_DIMENSION, HindsightConfig},
};
use hs_store::{PgStore, Schema};

/// Initialize PostgreSQL using the configured embedding dimension or reference default.
///
/// # Errors
///
/// Propagates configuration and storage startup errors.
pub async fn initialize_storage() -> Result<PgStore> {
    let config = HindsightConfig::from_env()?;
    let configured = match config.embeddings_provider.as_str() {
        "openai" | "openrouter" | "requesty" => config.embeddings_openai_dimensions,
        "gemini" => config.embeddings_gemini_output_dimensionality,
        "cohere" => config.embeddings_cohere_output_dimensions,
        "local" => config.embeddings_onnx_dimensions,
        _ => None,
    };
    let dimensions = configured
        .map(usize::try_from)
        .transpose()
        .map_err(|_| Error::BadRequest("Invalid embedding dimension".into()))?
        .unwrap_or(DEFAULT_EMBEDDING_DIMENSION);
    PgStore::start(&config, &Schema::public(), dimensions).await
}

use hs_core::config::ConfigResolver;
use hs_engine::MemoryEngine;
use std::{sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

/// Initialized resources shared by HTTP and standalone worker runtimes.
pub struct EngineRuntime {
    pub store: Arc<PgStore>,
    pub engine: Arc<MemoryEngine>,
    pub resolver: Arc<ConfigResolver>,
}

/// Initialize model and transactional storage resources before serving requests.
/// # Errors
/// Propagates initialization errors and invalid configuration.
pub async fn initialize_engine(config: Arc<HindsightConfig>) -> Result<EngineRuntime> {
    let timeout = Duration::try_from_secs_f64(config.model_init_timeout)
        .map_err(|_| Error::BadRequest("Invalid model initialization timeout".into()))?;
    let embedder = tokio::time::timeout(timeout, hs_models::embed::from_config(&config))
        .await
        .map_err(|_| Error::Upstream("Embedding model initialization timed out".into()))??;
    let store = Arc::new(
        PgStore::start(
            &config,
            &Schema::new(&config.database_schema)?,
            embedder.dimension(),
        )
        .await?,
    );
    let engine = Arc::new(MemoryEngine::new(store.clone(), config, embedder)?);
    let resolver = engine.config_resolver();
    Ok(EngineRuntime {
        store,
        engine,
        resolver,
    })
}

/// Initialize process-level tracing according to the configured format and level.
/// # Errors
/// Invalid log filters or a subscriber initialization failure.
pub fn initialize_logging(config: &HindsightConfig) -> Result<()> {
    let level = if config.log_level == "warning" {
        "warn"
    } else {
        &config.log_level
    };
    let filter = tracing_subscriber::EnvFilter::try_new(level).map_err(anyhow::Error::from)?;
    let builder = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr);
    if config.log_format == "json" {
        builder.json().try_init()
    } else {
        builder.try_init()
    }
    .map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(())
}

/// Cancel the runtime shutdown token after SIGINT or SIGTERM.
pub async fn wait_signal(shutdown: CancellationToken) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            tokio::select! {_=tokio::signal::ctrl_c()=>{},_=terminate.recv()=>{},()=shutdown.cancelled()=>return}
            shutdown.cancel();
            return;
        }
    }
    tokio::select! {_=tokio::signal::ctrl_c()=>{},()=shutdown.cancelled()=>return}
    shutdown.cancel();
}
