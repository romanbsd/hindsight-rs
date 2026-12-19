//! Shared memory engine resources and construction.
use hs_core::{
    Error, RequestContext, Result,
    config::{ConfigResolver, HindsightConfig},
};
use hs_models::{
    embed::{CoalescingEmbedder, Embedder},
    llm::LlmModels,
};
use hs_store::{PgStore, Schema};
use std::{sync::Arc, time::Duration};
use tokio::sync::Semaphore;

/// The shared bank engine. Later pipeline slices use the same model registry and store.
pub struct MemoryEngine {
    pub(crate) store: Arc<PgStore>,
    pub(crate) config: Arc<HindsightConfig>,
    pub(crate) resolver: ConfigResolver,
    pub(crate) models: LlmModels,
    pub(crate) embedder: Arc<dyn Embedder>,
    pub(crate) recall_models: crate::recall::RecallModels,
    pub(crate) llm_slots: Semaphore,
    pub(crate) db_slots: Semaphore,
}

impl MemoryEngine {
    /// Assemble the engine with an initialized store and embedding provider.
    ///
    /// # Errors
    /// Returns invalid limits, invalid model settings or a missing Tokio runtime.
    pub fn new(
        store: Arc<PgStore>,
        config: Arc<HindsightConfig>,
        embedder: Arc<dyn Embedder>,
    ) -> Result<Self> {
        let resolver = ConfigResolver::new(config.clone(), store.clone(), None);
        Self::with_resolver(store, config, embedder, resolver)
    }

    /// Assemble the engine with a configured tenant- and bank-aware resolver.
    ///
    /// # Errors
    /// Returns invalid limits, invalid model settings or a missing Tokio runtime.
    pub fn with_resolver(
        store: Arc<PgStore>,
        config: Arc<HindsightConfig>,
        embedder: Arc<dyn Embedder>,
        resolver: ConfigResolver,
    ) -> Result<Self> {
        let models = LlmModels::from_config(&config)?;
        let embedder = Arc::new(CoalescingEmbedder::new(
            embedder,
            positive(config.retain_chunk_batch_size, "RETAIN_CHUNK_BATCH_SIZE")?
                .try_into()
                .map_err(|_| Error::BadRequest("Invalid retain coalescing batch".into()))?,
            Duration::from_millis(2),
        )?);
        let llm_slots = semaphore(
            config.retain_llm_max_concurrent,
            "RETAIN_LLM_MAX_CONCURRENT",
        )?;
        let db_slots = semaphore(config.retain_max_concurrent, "RETAIN_MAX_CONCURRENT")?;
        Ok(Self {
            store,
            config,
            resolver,
            models,
            embedder,
            recall_models: crate::recall::RecallModels::default(),
            llm_slots,
            db_slots,
        })
    }

    pub(crate) fn context(&self, ctx: &RequestContext) -> RequestContext {
        ctx.derive(|ctx| {
            if ctx.schema.is_none() {
                ctx.schema = Some(self.config.database_schema.clone());
            }
        })
    }

    pub(crate) fn schema<'a>(&'a self, ctx: &'a RequestContext) -> Result<Schema<'a>> {
        Schema::new(
            ctx.schema
                .as_deref()
                .unwrap_or(&self.config.database_schema),
        )
    }
}

fn semaphore(value: i64, name: &str) -> Result<Semaphore> {
    let size = positive(value, name)?;
    if size > Semaphore::MAX_PERMITS {
        return Err(Error::BadRequest(format!("{name} is too large")));
    }
    Ok(Semaphore::new(size))
}

pub(crate) fn positive(value: i64, setting: &str) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|v| *v > 0)
        .ok_or_else(|| Error::BadRequest(format!("{setting} must be positive")))
}
