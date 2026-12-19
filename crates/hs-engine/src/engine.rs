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
use std::{collections::HashMap, sync::Arc, time::Duration};
use tokio::sync::{Mutex, OnceCell, Semaphore};

pub(crate) use hs_core::cpu::{CPU_WORK_BYTES, bounded_cpu};

/// The shared bank engine. Later pipeline slices use the same model registry and store.
pub struct MemoryEngine {
    pub(crate) store: Arc<PgStore>,
    pub(crate) config: Arc<HindsightConfig>,
    pub(crate) resolver: ConfigResolver,
    pub(crate) models: LlmModels,
    pub(crate) embedder: Arc<dyn Embedder>,
    pub(crate) structured_schemas: crate::reflect::StructuredSchemaCache,
    pub(crate) recall_models: crate::recall::RecallModels,
    pub(crate) cpu_slots: Arc<Semaphore>,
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
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        Ok(Self {
            store,
            config,
            resolver,
            models,
            embedder,
            structured_schemas: crate::reflect::structured_schema_cache(),
            recall_models: crate::recall::RecallModels::default(),
            cpu_slots: Arc::new(Semaphore::new(workers)),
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

/// Request-local successful model analyses. Retrieval still uses the live store.
#[derive(Default)]
pub(crate) struct QueryAnalysis {
    queries: Mutex<HashMap<String, Arc<QueryEntry>>>,
}

type DateCell = Arc<OnceCell<Option<hs_models::dates::TemporalWindow>>>;

#[derive(Default)]
pub(crate) struct QueryEntry {
    embedding: OnceCell<Arc<Vec<f32>>>,
    dates: Mutex<HashMap<jiff::civil::Date, DateCell>>,
}

impl QueryAnalysis {
    pub(crate) async fn entry(&self, query: &str) -> Arc<QueryEntry> {
        let mut queries = self.queries.lock().await;
        if let Some(entry) = queries.get(query) {
            entry.clone()
        } else {
            queries.entry(query.to_owned()).or_default().clone()
        }
    }
}

impl QueryEntry {
    pub(crate) async fn embedding(
        &self,
        embedder: &dyn Embedder,
        query: &str,
    ) -> Result<Arc<Vec<f32>>> {
        self.embedding
            .get_or_try_init(async || embedder.embed_query(query).await.map(Arc::new))
            .await
            .cloned()
    }

    pub(crate) async fn temporal<
        Fut: Future<Output = Result<Option<hs_models::dates::TemporalWindow>>>,
    >(
        &self,
        date: jiff::civil::Date,
        analyze: impl FnOnce() -> Fut,
    ) -> Result<Option<hs_models::dates::TemporalWindow>> {
        let cell = self.dates.lock().await.entry(date).or_default().clone();
        cell.get_or_try_init(analyze).await.copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn temporal_analysis_shares_successes_by_query_and_day_but_retries_errors() {
        let cache = QueryAnalysis::default();
        let date = "2026-12-19".parse::<jiff::civil::Date>().unwrap();
        let next = "2026-12-20".parse::<jiff::civil::Date>().unwrap();
        let calls = AtomicUsize::new(0);
        let analyze = || async {
            calls.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(Duration::from_millis(10)).await;
            Ok(None)
        };
        let (first, second) = tokio::join!(cache.entry("today"), cache.entry("today"));
        assert!(Arc::ptr_eq(&first, &second));
        let (a, b) = tokio::join!(
            first.temporal(date, analyze),
            second.temporal(date, analyze)
        );
        assert_eq!(a.unwrap(), None);
        assert_eq!(b.unwrap(), None);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            cache
                .entry("today")
                .await
                .temporal(next, analyze)
                .await
                .unwrap(),
            None
        );
        assert_eq!(
            cache
                .entry("tomorrow")
                .await
                .temporal(date, analyze)
                .await
                .unwrap(),
            None
        );
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert!(
            cache
                .entry("retry")
                .await
                .temporal(date, || async {
                    Err(Error::BadRequest("temporary".into()))
                })
                .await
                .is_err()
        );
        let window = hs_models::dates::TemporalWindow {
            start: date.at(0, 0, 0, 0),
            end: date.at(23, 59, 59, 0),
        };
        assert_eq!(
            cache
                .entry("retry")
                .await
                .temporal(date, || async { Ok(Some(window)) })
                .await
                .unwrap(),
            Some(window)
        );
        assert_eq!(
            cache
                .entry("retry")
                .await
                .temporal(date, || async { panic!("already cached") })
                .await
                .unwrap(),
            Some(window)
        );
    }
}
