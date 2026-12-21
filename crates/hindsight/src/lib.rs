//! Shared storage initialization for the server and worker entry points.

use hs_core::{
    Error, Result,
    config::{DEFAULT_EMBEDDING_DIMENSION, HindsightConfig},
};
use hs_store::{PgStore, Schema};
mod otel;
pub use otel::shutdown as shutdown_tracing;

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
    initialize_engine_with_extensions(config, hs_engine::ext::ExtensionSet::default()).await
}

/// Initialize resources for a custom compiled extension set.
/// # Errors
/// Propagates startup errors.
pub async fn initialize_engine_with_extensions(
    config: Arc<HindsightConfig>,
    extensions: hs_engine::ext::ExtensionSet,
) -> Result<EngineRuntime> {
    hs_engine::ext::validate_extension_settings(&config)?;
    if extensions.tenant.is_none() {
        hs_engine::ext::built_in_tenant(&config)?;
    }
    let timeout = Duration::try_from_secs_f64(config.model_init_timeout)
        .map_err(|_| Error::BadRequest("Invalid model initialization timeout".into()))?;
    let embedder = tokio::time::timeout(timeout, hs_models::embed::from_config(&config))
        .await
        .map_err(|_| Error::Upstream("Embedding model initialization timed out".into()))??;
    let model = embedder.describe().storage_model_id();
    let store = Arc::new(PgStore::connect_with_embedding_model(&config, Some(&model)).await?);
    let engine = Arc::new(MemoryEngine::with_extensions(
        store.clone(),
        config,
        embedder,
        extensions,
    )?);
    engine.initialize_tenants().await?;
    let resolver = engine.config_resolver();
    Ok(EngineRuntime {
        store,
        engine,
        resolver,
    })
}

/// Engine and optional embedded worker for the two service transports.
pub struct ServiceRuntime {
    pub state: Arc<hs_api::AppState>,
    pub store: Arc<PgStore>,
    pub worker: Option<hs_engine::worker::Worker>,
}

/// Initialize the shared service. The HTTP entry point can request eager
/// reranker initialization according to its startup policy.
///
/// # Errors
/// Propagates logging, model, storage, worker and admission initialization failures.
pub async fn initialize_service(
    config: Arc<HindsightConfig>,
    warm_reranker: bool,
) -> Result<ServiceRuntime> {
    initialize_service_with_extensions(
        config,
        warm_reranker,
        hs_engine::ext::ExtensionSet::default(),
    )
    .await
}

/// Start a service with compiled policy implementations.
/// # Errors
/// Propagates model, storage, logging, and worker startup errors.
pub async fn initialize_service_with_extensions(
    config: Arc<HindsightConfig>,
    warm_reranker: bool,
    extensions: hs_engine::ext::ExtensionSet,
) -> Result<ServiceRuntime> {
    initialize_logging(&config)?;
    let runtime = initialize_engine_with_extensions(config.clone(), extensions).await?;
    if warm_reranker {
        let timeout = Duration::try_from_secs_f64(config.model_init_timeout)
            .map_err(|_| Error::BadRequest("Invalid model initialization timeout".into()))?;
        tokio::time::timeout(timeout, runtime.engine.warm_reranker())
            .await
            .map_err(|_| Error::Upstream("Reranker initialization timed out".into()))??;
    }
    let worker = config
        .worker_enabled
        .then(|| hs_engine::worker::Worker::new(runtime.engine.clone()))
        .transpose()?;
    let mut state = hs_api::AppState::new(
        runtime.store.clone(),
        runtime.engine,
        config,
        runtime.resolver,
    )?;
    if let Some(worker) = &worker {
        state = state.with_worker_status(worker.status());
    }
    Ok(ServiceRuntime {
        state: Arc::new(state),
        store: runtime.store,
        worker,
    })
}

/// Initialize process-level tracing according to the configured format and level.
/// # Errors
/// Invalid log filters or a subscriber initialization failure.
pub fn initialize_logging(config: &HindsightConfig) -> Result<()> {
    use tracing_subscriber::{Layer, layer::SubscriberExt, util::SubscriberInitExt};
    let level = if config.log_level == "warning" {
        "warn"
    } else {
        &config.log_level
    };
    let filter = tracing_subscriber::EnvFilter::try_new(level).map_err(anyhow::Error::from)?;
    let otel =
        otel::tracer(config).map(|tracer| tracing_opentelemetry::layer().with_tracer(tracer));
    let registry = tracing_subscriber::registry().with(otel);
    let writer = tracing_subscriber::fmt::layer().with_writer(std::io::stderr);
    if config.log_format == "json" {
        registry.with(writer.json().with_filter(filter)).try_init()
    } else {
        registry.with(writer.with_filter(filter)).try_init()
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

/// Supervise a server and optional embedded worker until either exits or a
/// termination signal arrives. Drain the service and worker before closing storage.
///
/// # Errors
/// Propagates service, worker, and executor shutdown failures.
pub async fn supervise_service(
    state: &hs_api::AppState,
    store: &PgStore,
    worker: Option<hs_engine::worker::Worker>,
    shutdown: CancellationToken,
    service: impl std::future::Future<Output = Result<()>>,
) -> Result<()> {
    let signal = tokio::spawn(wait_signal(shutdown.clone()));
    let worker_run = async {
        if let Some(worker) = &worker {
            worker.run(shutdown.clone()).await
        } else {
            std::future::pending().await
        }
    };
    tokio::pin!(worker_run, service);
    let stop = || {
        shutdown.cancel();
        state.stop_mcp();
    };
    // The HTTP request drain and the worker hand-back share the signal time.
    // After the reference server's five-second HTTP grace, abandon slow requests
    // without spending the worker's independent drain budget.
    let drain_http = async |mut service: std::pin::Pin<&mut _>| {
        tokio::select! {
            result=&mut service=>result,
            ()=tokio::time::sleep(Duration::from_secs(5))=>{
                state.cancel_http();
                service.await
            }
        }
    };
    let result = tokio::select! {
        result = &mut service => {
            stop();
            let worker_result = if worker.is_some() { worker_run.await } else { Ok(()) };
            result.and(worker_result)
        }
        result = &mut worker_run => {
            stop();
            let service_result = drain_http(service.as_mut()).await;
            result.and(service_result)
        }
        () = shutdown.cancelled() => {
            stop();
            if worker.is_some() {
                let (result, worker_result) = tokio::join!(drain_http(service.as_mut()), worker_run);
                result.and(worker_result)
            } else {
                drain_http(service.as_mut()).await
            }
        }
    };
    signal.abort();
    let cleanup = state.shutdown().await;
    shutdown_tracing().await;
    store.pool().close().await;
    result.and(cleanup)
}

/// Run the native HTTP and MCP server with compiled extension implementations.
/// # Errors
/// Propagates configuration, startup and service failures.
pub async fn run(extensions: hs_engine::ext::ExtensionSet) -> Result<()> {
    let config = Arc::new(HindsightConfig::from_env()?);
    let ServiceRuntime {
        state,
        store,
        worker,
    } = initialize_service_with_extensions(config.clone(), !config.lazy_reranker, extensions)
        .await?;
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
    supervise_service(&state, &store, worker, shutdown, service).await
}
