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
    pub(crate) file_storage: tokio::sync::OnceCell<Option<Arc<dyn object_store::ObjectStore>>>,
    pub(crate) file_parser_client: OnceCell<reqwest::Client>,
    pub(crate) knowledge_embedding_client: OnceCell<hs_models::http::ModelHttp>,
    pub(crate) knowledge_reranker_client: OnceCell<hs_models::http::ModelHttp>,
    pub(crate) knowledge_slots: Semaphore,
    pub(crate) tenants: crate::ext::TenantRuntime,
    pub(crate) defense: Arc<dyn crate::ext::MemoryDefense>,
    pub(crate) validator: Option<Arc<dyn crate::ext::OperationValidator>>,
    pub(crate) post_slots: Arc<Semaphore>,
    pub(crate) config: Arc<HindsightConfig>,
    pub(crate) resolver: Arc<ConfigResolver>,
    pub(crate) models: LlmModels,
    pub(crate) embedder: Arc<dyn Embedder>,
    pub(crate) consolidation_decision: OnceCell<Option<hs_models::decide::DecisionModel>>,
    pub(crate) session_decision: OnceCell<Option<hs_models::decide::DecisionModel>>,
    pub(crate) structured_schemas: crate::reflect::StructuredSchemaCache,
    pub(crate) recall_models: crate::recall::RecallModels,
    pub(crate) cpu_slots: Arc<Semaphore>,
    buffer_budget: Option<Arc<Semaphore>>,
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
        let tenant = crate::ext::built_in_tenant(&config)?;
        Self::assemble(
            store,
            config,
            embedder,
            resolver,
            tenant,
            crate::ext::ExtensionSet::default(),
        )
    }

    /// Construct the engine with compiled extensions and shared configuration hooks.
    /// # Errors
    /// Propagates invalid server or model configuration.
    pub fn with_extensions(
        store: Arc<PgStore>,
        config: Arc<HindsightConfig>,
        embedder: Arc<dyn Embedder>,
        mut extensions: crate::ext::ExtensionSet,
    ) -> Result<Self> {
        let custom = extensions.tenant.take();
        let provider = custom.as_ref().map(|tenant| {
            Arc::new(crate::ext::ConfigProvider(tenant.clone()))
                as Arc<dyn hs_core::config::TenantConfigProvider>
        });
        let tenant = match custom {
            Some(tenant) => tenant,
            None => crate::ext::built_in_tenant(&config)?,
        };
        let resolver = ConfigResolver::new(config.clone(), store.clone(), provider);
        Self::assemble(store, config, embedder, resolver, tenant, extensions)
    }

    fn assemble(
        store: Arc<PgStore>,
        config: Arc<HindsightConfig>,
        embedder: Arc<dyn Embedder>,
        resolver: ConfigResolver,
        tenant: Arc<dyn crate::ext::TenantExtension>,
        extensions: crate::ext::ExtensionSet,
    ) -> Result<Self> {
        crate::ext::validate_extension_settings(&config)?;
        crate::knowledge::validate_config(&config)?;
        let tenants = crate::ext::TenantRuntime::new(tenant, embedder.dimension());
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
        let knowledge_slots = semaphore(
            if config.enable_kb {
                config.kb_embeddings_max_in_flight
            } else {
                1
            },
            "KB_EMBEDDINGS_MAX_IN_FLIGHT",
        )?;
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        let cpu_slots = Arc::new(Semaphore::new(workers));
        let buffer_budget = usize::try_from(config.process_buffer_budget_mb)
            .ok()
            .filter(|limit| *limit <= Semaphore::MAX_PERMITS && u32::try_from(*limit).is_ok())
            .ok_or_else(|| Error::BadRequest("Invalid PROCESS_BUFFER_BUDGET_MB".into()))?;
        Ok(Self {
            file_storage: tokio::sync::OnceCell::new(),
            file_parser_client: OnceCell::new(),
            knowledge_embedding_client: OnceCell::new(),
            knowledge_reranker_client: OnceCell::new(),
            knowledge_slots,
            store,
            tenants,
            defense: extensions
                .memory_defense
                .unwrap_or_else(|| Arc::new(crate::ext::RegexDefense::new(cpu_slots.clone()))),
            validator: extensions.validator,
            post_slots: Arc::new(Semaphore::new(32)),
            config,
            resolver: Arc::new(resolver),
            models,
            embedder,
            consolidation_decision: OnceCell::new(),
            session_decision: OnceCell::new(),
            structured_schemas: crate::reflect::structured_schema_cache(),
            recall_models: crate::recall::RecallModels::default(),
            cpu_slots,
            buffer_budget: (buffer_budget > 0).then(|| Arc::new(Semaphore::new(buffer_budget))),
            llm_slots,
            db_slots,
        })
    }

    /// Reserve an estimated number of bytes from the shared process buffer budget (D-116).
    /// # Errors
    /// Returns overload if the request exceeds the budget or the admission deadline.
    pub async fn reserve_buffers(
        &self,
        bytes: usize,
        wait: Option<Duration>,
        ctx: &RequestContext,
    ) -> Result<Option<tokio::sync::OwnedSemaphorePermit>> {
        let Some(slots) = &self.buffer_budget else {
            return Ok(None);
        };
        if bytes == 0 {
            return Ok(None);
        }
        let units = u32::try_from(bytes.div_ceil(1024 * 1024))
            .ok()
            .filter(|units| {
                u64::from(*units)
                    <= u64::try_from(self.config.process_buffer_budget_mb).unwrap_or_default()
            })
            .ok_or_else(|| Error::Overloaded("Work exceeds the process buffer budget".into()))?;
        let acquire = async {
            match wait {
                Some(wait) => tokio::time::timeout(wait, slots.clone().acquire_many_owned(units))
                    .await
                    .map_err(|_| Error::Overloaded("Process buffer budget is busy".into()))?,
                None => slots.clone().acquire_many_owned(units).await,
            }
            .map(Some)
            .map_err(|_| Error::Cancelled)
        };
        tokio::select! {()=ctx.cancel.cancelled()=>Err(Error::Cancelled),result=acquire=>result}
    }

    /// Initialize configured, already-provisioned tenant schemas before serving requests.
    /// # Errors
    /// Propagates migration and storage errors.
    pub async fn initialize_tenants(&self) -> Result<()> {
        self.tenants.initialize(&self.store, &self.config).await
    }

    /// Authenticate and provision a transport request's tenant.
    /// # Errors
    /// Rejects invalid credentials, schema names or failed provisioning.
    pub async fn authenticate_context(&self, ctx: &mut RequestContext) -> Result<()> {
        self.authenticate_identity(ctx).await?;
        self.provision_context(ctx).await
    }

    /// Authenticate credentials before provisioning the request schema.
    /// # Errors
    /// Rejects invalid credentials or schema names.
    pub async fn authenticate_identity(&self, ctx: &mut RequestContext) -> Result<()> {
        self.tenants.authenticate_identity(ctx).await
    }

    /// Whether the authenticated tenant already completed schema provisioning.
    #[must_use]
    pub fn tenant_ready(&self, ctx: &RequestContext) -> bool {
        self.tenants.ready(ctx)
    }

    /// Provision a previously authenticated context's schema (D-101).
    /// # Errors
    /// Propagates migration or storage errors.
    pub async fn provision_context(&self, ctx: &RequestContext) -> Result<()> {
        self.tenants.provision(&self.store, &self.config, ctx).await
    }

    pub(crate) fn may_discover_schema(&self, name: &str) -> bool {
        self.tenants.may_discover_schema(name)
    }
    pub(crate) async fn worker_schemas(&self) -> Result<Vec<String>> {
        self.tenants.worker_schemas(&self.store).await
    }

    /// Shared resolver for transport-level bank configuration operations.
    #[must_use]
    pub fn config_resolver(&self) -> Arc<ConfigResolver> {
        self.resolver.clone()
    }

    /// Run owned CPU work on the engine's shared bounded pool when the
    /// estimated payload reaches the offload threshold.
    /// # Errors
    /// Propagates pool cancellation or worker join failure.
    pub async fn cpu_work<T: Send + 'static>(
        &self,
        bytes: usize,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T> {
        hs_core::cpu::bounded_cpu_if_large(&self.cpu_slots, bytes, work).await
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
    embedding_gate: Mutex<()>,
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

// Each role has a separate, bounded cache for consolidation rounds.
// Queries and documents can use different model prefixes.
#[derive(Default)]
pub(crate) struct RoundEmbeddingCache {
    cache: Mutex<RoundEmbeddingEntries>,
    query_role: bool,
}

#[derive(Default)]
struct RoundEmbeddingEntries {
    vectors: HashMap<String, Arc<QueryEntry>>,
    reserved_bytes: usize,
}

impl RoundEmbeddingCache {
    pub(crate) fn queries() -> Self {
        Self {
            query_role: true,
            ..Self::default()
        }
    }

    pub(crate) async fn embeddings(
        &self,
        embedder: &dyn Embedder,
        texts: &[&str],
    ) -> Result<Vec<Arc<Vec<f32>>>> {
        const MAX_BYTES: usize = 16 * 1024 * 1024;
        let (entries, ordered) = {
            let mut cache = self.cache.lock().await;
            collect_embedding_entries(texts, |text| {
                if let Some(entry) = cache.vectors.get(text) {
                    return entry.clone();
                }
                let entry = Arc::new(QueryEntry::default());
                let bytes = text
                    .len()
                    .saturating_add(
                        embedder
                            .dimension()
                            .saturating_mul(std::mem::size_of::<f32>()),
                    )
                    .saturating_add(
                        std::mem::size_of::<QueryEntry>() + std::mem::size_of::<String>(),
                    );
                if cache.reserved_bytes.saturating_add(bytes) <= MAX_BYTES {
                    cache.reserved_bytes += bytes;
                    cache.vectors.insert(text.to_owned(), entry.clone());
                }
                entry
            })
        };
        embed_entries(embedder, entries, ordered, !self.query_role).await
    }
}

type LexicalEntries<'a> = std::collections::BTreeMap<&'a str, Arc<QueryEntry>>;
fn collect_embedding_entries<'a>(
    texts: &[&'a str],
    mut entry: impl FnMut(&str) -> Arc<QueryEntry>,
) -> (LexicalEntries<'a>, Vec<Arc<QueryEntry>>) {
    let mut entries = LexicalEntries::new();
    let mut ordered = Vec::with_capacity(texts.len());
    for &text in texts {
        let entry = entries.entry(text).or_insert_with(|| entry(text));
        ordered.push(entry.clone());
    }
    (entries, ordered)
}

async fn embed_entries(
    embedder: &dyn Embedder,
    entries: LexicalEntries<'_>,
    ordered: Vec<Arc<QueryEntry>>,
    document: bool,
) -> Result<Vec<Arc<Vec<f32>>>> {
    let mut guards = Vec::new();
    let mut missing = Vec::new();
    for (&query, entry) in &entries {
        if entry.embedding.get().is_none() {
            let guard = entry.embedding_gate.lock().await;
            if entry.embedding.get().is_none() {
                guards.push(guard);
                missing.push((query, entry));
            }
        }
    }
    if !missing.is_empty() {
        let texts: Vec<_> = missing
            .iter()
            .map(|(query, _)| (*query).to_owned())
            .collect();
        let vectors = if document {
            embedder.embed_documents_owned(texts).await?
        } else {
            embedder.embed_queries(&texts).await?
        };
        if vectors.len() != missing.len()
            || vectors.iter().any(|vector| {
                vector.len() != embedder.dimension()
                    || vector.iter().any(|value| !value.is_finite())
            })
        {
            return Err(Error::Upstream(
                if document {
                    "Invalid consolidation embeddings"
                } else {
                    "Invalid batch query embeddings"
                }
                .into(),
            ));
        }
        for ((_, entry), vector) in missing.into_iter().zip(vectors) {
            entry
                .embedding
                .get_or_init(|| async { Arc::new(vector) })
                .await;
        }
    }
    drop(guards);
    ordered
        .into_iter()
        .map(|entry| {
            entry
                .embedding
                .get()
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("Missing embedding after batch analysis").into())
        })
        .collect()
}

impl QueryEntry {
    pub(crate) async fn embedding(
        &self,
        embedder: &dyn Embedder,
        query: &str,
    ) -> Result<Arc<Vec<f32>>> {
        if let Some(vector) = self.embedding.get() {
            return Ok(vector.clone());
        }
        let _guard = self.embedding_gate.lock().await;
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

    #[derive(Default)]
    struct QueryFixture {
        calls: std::sync::Mutex<Vec<Vec<String>>>,
        fail: std::sync::atomic::AtomicBool,
        malformed: std::sync::atomic::AtomicBool,
    }
    #[async_trait::async_trait]
    impl Embedder for QueryFixture {
        fn dimension(&self) -> usize {
            1
        }
        async fn embed_documents(&self, _: &[String]) -> Result<Vec<Vec<f32>>> {
            panic!("Expected query-role embeddings")
        }
        async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
            Ok(self.embed_queries(&[text.to_owned()]).await?.remove(0))
        }
        async fn embed_queries(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.calls.lock().unwrap().push(texts.to_vec());
            tokio::time::sleep(Duration::from_millis(5)).await;
            if self.fail.swap(false, Ordering::Relaxed) {
                return Err(Error::Upstream("fixture".into()));
            }
            if self.malformed.swap(false, Ordering::Relaxed) {
                return Ok(Vec::new());
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(texts.iter().map(|text| vec![text.len() as f32]).collect())
        }
        fn describe(&self) -> hs_models::embed::ProviderInfo {
            hs_models::embed::ProviderInfo {
                provider: "fixture",
                model: "query".into(),
                dimension: 1,
            }
        }
    }
    #[tokio::test]
    async fn batch_query_analysis_shares_overlapping_queries_and_retries_failures() {
        let cache = RoundEmbeddingCache::queries();
        let embedder = QueryFixture::default();
        let (left, right) = tokio::join!(
            cache.embeddings(&embedder, &["bb", "a", "bb"]),
            cache.embeddings(&embedder, &["ccc", "a"])
        );
        let left = left.unwrap();
        let right = right.unwrap();
        assert_eq!(
            (left[0].as_slice(), left[1].as_slice(), right[0].as_slice()),
            (&[2.0][..], &[1.0][..], &[3.0][..])
        );
        assert!(Arc::ptr_eq(&left[0], &left[2]));
        assert!(Arc::ptr_eq(&left[1], &right[1]));
        assert!(Arc::ptr_eq(
            &left[0],
            &cache.embeddings(&embedder, &["bb"]).await.unwrap()[0]
        ));
        let calls = embedder.calls.lock().unwrap().clone();
        assert_eq!(calls.iter().flatten().count(), 3);
        embedder.fail.store(true, Ordering::Relaxed);
        assert!(cache.embeddings(&embedder, &["new", "a"]).await.is_err());
        let retry = cache.embeddings(&embedder, &["new", "a"]).await.unwrap();
        assert_eq!(retry[0].as_slice(), &[3.0]);
        assert!(Arc::ptr_eq(&retry[1], &left[1]));
        assert_eq!(
            &embedder.calls.lock().unwrap()[2..],
            &[vec!["new"], vec!["new"]]
        );
        embedder.malformed.store(true, Ordering::Relaxed);
        assert!(cache.embeddings(&embedder, &["invalid"]).await.is_err());
        assert_eq!(
            cache.embeddings(&embedder, &["invalid"]).await.unwrap()[0].as_slice(),
            &[7.0]
        );
    }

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

#[cfg(test)]
mod document_benchmark {
    use super::*;
    use serde_json::{Value, json};
    use std::{
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        time::Instant,
    };
    use wiremock::{
        Mock, MockServer, Request, ResponseTemplate,
        matchers::{method, path},
    };

    #[derive(Default)]
    struct RoleEmbedder {
        documents: AtomicUsize,
        queries: AtomicUsize,
        invalid: AtomicBool,
    }
    #[async_trait::async_trait]
    impl Embedder for RoleEmbedder {
        fn dimension(&self) -> usize {
            2
        }
        async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.documents.fetch_add(texts.len(), Ordering::Relaxed);
            if self.invalid.load(Ordering::Relaxed) {
                return Ok(vec![vec![f32::NAN, 0.0]; texts.len()]);
            }
            Ok(texts
                .iter()
                .map(|text| vec![if text == "alpha" { 1.0 } else { 2.0 }, 0.0])
                .collect())
        }
        async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
            self.queries.fetch_add(1, Ordering::Relaxed);
            Ok(vec![0.0, 1.0])
        }
        fn describe(&self) -> hs_models::embed::ProviderInfo {
            hs_models::embed::ProviderInfo {
                provider: "fixture",
                model: "roles".into(),
                dimension: 2,
            }
        }
    }

    #[tokio::test]
    async fn document_cache_reuses_successful_vectors_within_its_role_and_budget() {
        let documents = RoundEmbeddingCache::default();
        let queries = RoundEmbeddingCache::queries();
        let embedder = RoleEmbedder::default();
        let vectors = documents
            .embeddings(&embedder, &["beta", "alpha", "beta"])
            .await
            .unwrap();
        assert_eq!(vectors[0].as_slice(), &[2.0, 0.0]);
        assert_eq!(vectors[1].as_slice(), &[1.0, 0.0]);
        assert!(Arc::ptr_eq(&vectors[0], &vectors[2]));
        assert_eq!(
            queries.embeddings(&embedder, &["alpha"]).await.unwrap()[0].as_slice(),
            &[0.0, 1.0]
        );
        assert!(Arc::ptr_eq(
            &vectors[1],
            &documents.embeddings(&embedder, &["alpha"]).await.unwrap()[0]
        ));
        assert_eq!(embedder.documents.load(Ordering::Relaxed), 2);
        assert_eq!(embedder.queries.load(Ordering::Relaxed), 1);
        embedder.invalid.store(true, Ordering::Relaxed);
        assert!(documents.embeddings(&embedder, &["retry"]).await.is_err());
        embedder.invalid.store(false, Ordering::Relaxed);
        assert!(documents.embeddings(&embedder, &["retry"]).await.is_ok());
        documents.cache.lock().await.reserved_bytes = 16 * 1024 * 1024;
        let first = documents
            .embeddings(&embedder, &["over budget", "over budget"])
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&first[0], &first[1]));
        let second = documents
            .embeddings(&embedder, &["over budget"])
            .await
            .unwrap();
        assert_eq!(first[0], second[0]);
        assert!(!Arc::ptr_eq(&first[0], &second[0]));
        assert_eq!(embedder.documents.load(Ordering::Relaxed), 6);
        queries.cache.lock().await.reserved_bytes = 16 * 1024 * 1024;
        let one = queries.embeddings(&embedder, &["uncached"]).await.unwrap();
        let two = queries.embeddings(&embedder, &["uncached"]).await.unwrap();
        assert_eq!(one[0], two[0]);
        assert!(!Arc::ptr_eq(&one[0], &two[0]));
        assert_eq!(embedder.queries.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    #[ignore = "release document-role embedding cache benchmark"]
    async fn benchmark_document_embedding_reuse() {
        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let measuring = Arc::new(AtomicBool::new(false));
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with({
                let calls = calls.clone();
                let measuring = measuring.clone();
                move |request: &Request| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    let body: Value = serde_json::from_slice(&request.body).unwrap();
                    if measuring.load(Ordering::Relaxed) {
                        assert_eq!(body["model"], "document-role");
                    }
                    let data: Vec<_> = body["input"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .enumerate()
                        .rev()
                        .map(|(index, input)| {
                            let text = input.as_str().unwrap();
                            if measuring.load(Ordering::Relaxed) {
                                assert!(text.starts_with("d: "));
                            }
                            json!({"index":index,"embedding":[text.len(),1]})
                        })
                        .collect();
                    ResponseTemplate::new(200)
                        .set_body_json(json!({"data":data}))
                        .set_delay(Duration::from_millis(12))
                }
            })
            .mount(&server)
            .await;
        let cfg:HindsightConfig=serde_json::from_value(json!({"embeddings_provider":"openai","embeddings_openai_base_url":format!("{}/v1",server.uri()),
            "embeddings_openai_api_key":"fixture","embeddings_openai_dimensions":2,"embeddings_openai_batch_size":32,
            "embeddings_openai_model":"document-role","query_embeddings_openai_model":"query-role","embeddings_passage_prefix":"d: ","embeddings_query_prefix":"q: "})).unwrap();
        let embedder = hs_models::embed::from_config(&cfg).await.unwrap();
        measuring.store(true, Ordering::Relaxed);
        for repeated in [false, true] {
            let input: Vec<Vec<_>> = (0..4)
                .map(|pass| {
                    (0..8)
                        .map(|n| {
                            format!(
                                "document {} revision {}",
                                "x".repeat(n + 1),
                                "r".repeat(if repeated { 1 } else { pass + 1 })
                            )
                        })
                        .collect()
                })
                .collect();
            let mut old = Vec::new();
            let mut new = Vec::new();
            let mut expected = None;
            for trial in 0..7 {
                for cached in [trial % 2 == 0, trial % 2 != 0] {
                    let analysis = RoundEmbeddingCache::default();
                    let before = calls.load(Ordering::Relaxed);
                    let start = Instant::now();
                    let mut vectors = Vec::new();
                    for batch in &input {
                        if cached {
                            let texts: Vec<_> = batch.iter().map(String::as_str).collect();
                            vectors.extend(
                                analysis
                                    .embeddings(embedder.as_ref(), &texts)
                                    .await
                                    .unwrap()
                                    .into_iter()
                                    .map(|vector| vector.as_ref().clone()),
                            );
                        } else {
                            vectors.extend(embedder.embed_documents(batch).await.unwrap());
                        }
                    }
                    assert_eq!(&vectors, expected.get_or_insert_with(|| vectors.clone()));
                    assert_eq!(
                        calls.load(Ordering::Relaxed) - before,
                        if repeated && cached { 1 } else { 4 }
                    );
                    if trial > 0 {
                        if cached {
                            new.push(start.elapsed());
                        } else {
                            old.push(start.elapsed());
                        }
                    }
                }
            }
            old.sort_unstable();
            new.sort_unstable();
            eprintln!(
                "document cache repeated={repeated}: {:?} -> {:?}",
                old[3], new[3]
            );
        }
    }
}
