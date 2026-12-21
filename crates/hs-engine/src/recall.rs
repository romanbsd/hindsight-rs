//! Hybrid recall, ranking and response construction.
mod decision;
mod rank;
mod response;
mod retrieve;
mod tags;
mod types;

pub use types::*;

use std::{collections::HashMap, sync::Arc, time::Instant};

use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{Budget, FactType, TagGroup, TagsMatch},
};
use hs_models::{
    dates::Text2Date,
    rerank::{self, DecisionReranker, Reranker},
};
use hs_store::{Schema, recall::RecallFilter, tags::TagFilter};
use jiff::{Timestamp, tz::TimeZone};
use tokio::sync::OnceCell;
#[cfg(test)]
use tokio::sync::Semaphore;

use self::{
    rank::{Boosts, Ranked},
    retrieve::Search,
};
use crate::MemoryEngine;

pub(crate) struct RecallModels {
    reranker: OnceCell<Arc<dyn Reranker>>,
    dates: OnceCell<Text2Date>,
    decision: OnceCell<Option<DecisionReranker>>,
}

impl Default for RecallModels {
    fn default() -> Self {
        Self {
            reranker: OnceCell::new(),
            dates: OnceCell::new(),
            decision: OnceCell::new(),
        }
    }
}

/// Resolved bank settings and visibility shared by a request's nested searches.
pub(crate) struct RecallScope<'a> {
    pub schema: &'a Schema<'a>,
    pub bank: &'a str,
    pub config: &'a HindsightConfig,
    pub filter: &'a RecallFilter,
    pub queries: Option<&'a crate::engine::QueryAnalysis>,
}

/// The request visibility fields shared by recall and reflect.
pub(crate) fn requested_filter(
    tags: Option<&[String]>,
    mode: TagsMatch,
    groups: Option<&[TagGroup]>,
    updated_after: Option<Timestamp>,
    updated_before: Option<Timestamp>,
) -> RecallFilter {
    RecallFilter {
        tags: TagFilter {
            tags: tags.unwrap_or_default().to_vec(),
            mode,
            groups: groups.unwrap_or_default().to_vec(),
        },
        updated_after,
        updated_before,
    }
}

impl MemoryEngine {
    /// Search a bank with semantic, keyword, graph and temporal retrieval.
    ///
    /// # Errors
    /// Returns invalid request or configuration, model, storage or cancellation errors.
    pub async fn recall(
        &self,
        bank: &str,
        request: RecallRequest,
        ctx: &RequestContext,
    ) -> Result<RecallResponse> {
        self.recall_with_inputs(bank, request, ctx, None).await
    }

    /// Recall with the bank configuration already resolved for the current request.
    ///
    /// # Errors
    /// Returns the same validation, provider, storage and cancellation errors as recall.
    pub async fn recall_with_config(
        &self,
        bank: &str,
        request: RecallRequest,
        ctx: &RequestContext,
        config: &HindsightConfig,
    ) -> Result<RecallResponse> {
        self.recall_with_inputs(bank, request, ctx, Some(config))
            .await
    }

    async fn recall_with_inputs(
        &self,
        bank: &str,
        mut request: RecallRequest,
        ctx: &RequestContext,
        config: Option<&HindsightConfig>,
    ) -> Result<RecallResponse> {
        let telemetry_context = self.context(ctx);
        self.operation_trace(bank, "recall", &telemetry_context)
            .with_budget(request.budget, Some(request.max_tokens))
            .run(
                &telemetry_context,
                Box::pin(async {
                    let mut ctx = self.context(ctx);
                    self.resolve_access(bank, "recall", &mut ctx).await?;
                    if let Some(validator) = self.validator()
                        && !ctx.internal
                        && !ctx.sub_operation
                        && let Some(filter) = validator
                            .validate_recall(
                                crate::ext::BankAccess {
                                    bank,
                                    operation: "recall",
                                    ctx: &ctx,
                                },
                                &request,
                            )
                            .await
                            .accepted()?
                    {
                        request.tags = Some(filter.tags);
                        request.tags_match = filter.mode;
                        request.tag_groups = Some(filter.groups);
                    }
                    if ctx.has_read_scope() {
                        request
                            .tag_groups
                            .get_or_insert_with(Vec::new)
                            .extend(ctx.tag_scope.iter().cloned());
                    }
                    let result = tokio::select! {
                        () = ctx.cancel.cancelled() => Err(Error::Cancelled),
                        result = self.recall_inner(bank, request, &ctx, config) => result,
                    };
                    if let (Some(validator), Ok(response)) = (self.validator(), &result)
                        && !ctx.internal
                        && !ctx.sub_operation
                    {
                        self.post(|| {
                            let validator = validator.clone();
                            let ctx = ctx.clone();
                            let bank = bank.to_owned();
                            let response = response.clone();
                            async move {
                                validator
                                    .on_recall_complete(
                                        crate::ext::BankAccess {
                                            bank: &bank,
                                            operation: "recall",
                                            ctx: &ctx,
                                        },
                                        &response,
                                    )
                                    .await
                            }
                        })
                        .await;
                    }
                    result
                }),
            )
            .await
    }

    async fn recall_inner(
        &self,
        bank: &str,
        request: RecallRequest,
        ctx: &RequestContext,
        config: Option<&HindsightConfig>,
    ) -> Result<RecallResponse> {
        let started = Instant::now();
        let schema = self.schema(ctx)?;
        let owned_config;
        let config = if let Some(config) = config {
            config
        } else {
            owned_config = self.resolver.resolve(bank, ctx).await?;
            &owned_config
        };
        let params = Parameters::new(&request, config)?;
        if params.is_empty() {
            return Ok(response::empty(&request.include));
        }
        let filter = self
            .resolve_recall_filter(
                &schema,
                bank,
                requested_filter(
                    request.tags.as_deref(),
                    request.tags_match,
                    request.tag_groups.as_deref(),
                    request.created_after,
                    request.created_before,
                ),
            )
            .await?;
        self.recall_prepared(
            RecallScope {
                schema: &schema,
                bank,
                config,
                filter: &filter,
                queries: None,
            },
            request,
            params,
            started,
            false,
        )
        .await
    }

    /// Run nested reflect retrieval using its resolved scope and only the
    /// recall payload fields needed for presentation and citations.
    pub(crate) async fn recall_for_reflect(
        &self,
        scope: RecallScope<'_>,
        request: RecallRequest,
        types: Vec<FactType>,
    ) -> Result<RecallResponse> {
        let started = Instant::now();
        let params = Parameters::with_types(&request, scope.config, Some(types))?;
        if params.is_empty() {
            return Ok(response::empty(&request.include));
        }
        self.recall_prepared(scope, request, params, started, true)
            .await
    }

    #[allow(clippy::too_many_lines)] // Phase boundaries measure the existing single recall flow.
    async fn recall_prepared(
        &self,
        scope: RecallScope<'_>,
        mut request: RecallRequest,
        params: Parameters,
        started: Instant,
        for_reflect: bool,
    ) -> Result<RecallResponse> {
        let RecallScope {
            schema,
            bank,
            config,
            filter,
            queries,
        } = scope;
        let provided_embedding = request.query_embedding.take();
        let analysis = if let Some(cache) = queries {
            Some(cache.entry(&params.query).await)
        } else {
            None
        };
        let embed = async {
            if let Some(vector) = provided_embedding {
                Ok(Arc::new(vector))
            } else if let Some(cache) = &analysis {
                cache.embedding(self.embedder.as_ref(), &params.query).await
            } else {
                self.embedder.embed_query(&params.query).await.map(Arc::new)
            }
        };
        let (embedding, window) = tokio::try_join!(
            embed,
            self.recall_window(&request, &params, config, analysis.as_deref())
        )?;
        let prepared = started.elapsed();
        let rows = Search {
            store: &self.store,
            schema,
            bank,
            config,
            params: &params,
            embedding: &embedding,
            filter,
            window,
        }
        .retrieve()
        .await?;
        let retrieved = started.elapsed();
        let (fused, merged_count) = rank::fuse_and_trim(
            rows,
            params.reranking == Reranking::Interleave,
            params.source_cap,
            params.rerank_cap,
            &params.boosts,
        );
        let mut items = self
            .hydrate_candidates(schema, bank, fused, filter, params.chunk_hints)
            .await?;
        let hydrated = started.elapsed();
        let provider = self
            .rank_recall(schema, bank, &mut items, &params, config, window)
            .await?;
        if params.prefer_observations {
            rank::prefer_observations(&mut items);
        }
        items.truncate(params.top_limit);
        let ranked = started.elapsed();
        let mut result = response::assemble(
            &self.store,
            schema,
            bank,
            items,
            &request,
            filter,
            config.tokenizer_encoding,
            &self.cpu_slots,
            for_reflect,
        )
        .await?;
        let elapsed = started.elapsed();
        for (phase, duration) in [
            ("prepare", prepared),
            ("parallel_retrieval", retrieved.saturating_sub(prepared)),
            ("hydrate_results", hydrated.saturating_sub(retrieved)),
            ("reranking", ranked.saturating_sub(hydrated)),
            ("response", elapsed.saturating_sub(ranked)),
        ] {
            hs_core::telemetry::OperationTrace::phase(phase, duration.as_secs_f64());
        }
        tracing::debug!(?prepared,?retrieved,?hydrated,?ranked,?elapsed,merged_count,results=result.results.len(),%provider,"Recall phases");
        // Detailed SearchTrace stages belong to P1 (D-080).
        if request.trace {
            let mut trace = serde_json::json!({
                "query": params.query, "num_results":result.results.len(),
                "candidate_count":merged_count,
                "timings_ms": {
                    "prepare":prepared.as_secs_f64()*1000.0,
                    "retrieval":retrieved.saturating_sub(prepared).as_secs_f64()*1000.0,
                    "hydrate":hydrated.saturating_sub(retrieved).as_secs_f64()*1000.0,
                    "ranking":ranked.saturating_sub(hydrated).as_secs_f64()*1000.0,
                    "response":elapsed.saturating_sub(ranked).as_secs_f64()*1000.0,
                    "total":elapsed.as_secs_f64()*1000.0
                }
            });
            if config.recall_trace_reranker_provider {
                trace["reranker_provider"] = provider.into();
            }
            result.trace = trace.as_object_mut().map(std::mem::take);
        }
        Ok(result)
    }

    async fn hydrate_candidates(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        fused: Vec<rank::Fused>,
        filter: &RecallFilter,
        chunk_hints: bool,
    ) -> Result<Vec<Ranked>> {
        let ids: Vec<_> = fused.iter().map(|item| item.id).collect();
        let mut data: HashMap<_, _> = self
            .store
            .recall_units(
                schema,
                bank,
                &ids,
                chunk_hints && ids.len() > response::MIN_CHUNK_BATCH_REFS,
            )
            .await?
            .into_iter()
            .map(|row| (row.id, row))
            .collect();
        let items: Vec<_> = fused
            .into_iter()
            .filter_map(|item| {
                let data = data.remove(&item.id)?;
                filter.matches_rank(&data).then_some(Ranked {
                    fused: item,
                    unit: data,
                })
            })
            .collect();
        Ok(items)
    }

    /// Resolve a browse endpoint's compound tag filter using the same bank vocabulary as recall.
    /// # Errors
    /// Invalid, oversized, or unresolvable filters and database errors.
    pub async fn resolve_browse_tags(
        &self,
        bank: &str,
        tags: TagFilter,
        ctx: &RequestContext,
    ) -> Result<TagFilter> {
        let schema = self.schema(ctx)?;
        Ok(self
            .resolve_recall_filter(
                &schema,
                bank,
                RecallFilter {
                    tags: crate::ext::scoped_filter(ctx, tags),
                    ..Default::default()
                },
            )
            .await?
            .tags)
    }

    pub(crate) async fn resolve_recall_filter(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        mut filter: RecallFilter,
    ) -> Result<RecallFilter> {
        filter.tags.validate()?;
        if filter.tags.groups.iter().any(tags::needs_resolution) {
            let vocabulary = self.store.recall_tag_vocabulary(schema, bank).await?;
            let mut vocabulary = tags::Vocabulary::new(&vocabulary);
            filter.tags.groups = filter
                .tags
                .groups
                .into_iter()
                .map(|group| tags::resolve(group, &mut vocabulary))
                .collect::<Result<_>>()?;
        }
        Ok(filter)
    }

    async fn recall_window(
        &self,
        request: &RecallRequest,
        params: &Parameters,
        config: &HindsightConfig,
        analysis_cache: Option<&crate::engine::QueryEntry>,
    ) -> Result<Option<TemporalWindow>> {
        if !config.enable_temporal_retrieval {
            return Ok(None);
        }
        if request.temporal_window.is_some() {
            return Ok(request.temporal_window);
        }
        // Python's parser uses the caller's civil date, with the resulting
        // inclusive day boundaries interpreted as UTC by PostgreSQL.
        let zone = TimeZone::UTC;
        // D-060: missing pinned weights are an initialization error.
        let model = self
            .recall_models
            .dates
            .get_or_try_init(Text2Date::from_environment)
            .await?;
        let analyze = || model.analyze(params.query.clone(), params.anchor_date, "UTC".into());
        let analysis = if let Some(cache) = analysis_cache {
            cache.temporal(params.anchor_date, analyze).await
        } else {
            analyze().await
        };
        let window = match analysis {
            Ok(window) => window,
            Err(error) => {
                tracing::warn!(%error,"Temporal query analysis failed; continuing without a window");
                None
            }
        };
        window
            .map(|window| {
                let start = zone
                    .to_timestamp(window.start)
                    .map_err(|error| Error::BadRequest(error.to_string()))?;
                let end = zone
                    .to_timestamp(window.end)
                    .map_err(|error| Error::BadRequest(error.to_string()))?;
                Ok(TemporalWindow { start, end })
            })
            .transpose()
    }
}

struct Parameters {
    query: String,
    types: Vec<FactType>,
    budget: i64,
    top_limit: usize,
    source_cap: usize,
    rerank_cap: usize,
    reranking: Reranking,
    now: Timestamp,
    anchor_date: jiff::civil::Date,
    floors: MinScores,
    boosts: Boosts,
    chunk_hints: bool,
    prefer_observations: bool,
    decision: DecisionOptions,
}

struct DecisionOptions {
    prune: bool,
    dedup: bool,
}

/// Share Recall's configured candidate budget with the consolidation batch search.
pub(crate) fn consolidation_budget(config: &HindsightConfig) -> Result<i64> {
    let budget = match config.consolidation_recall_budget.as_str() {
        "low" => Budget::Low,
        "mid" => Budget::Mid,
        "high" => Budget::High,
        _ => {
            return Err(Error::BadRequest(
                "Invalid consolidation recall budget".into(),
            ));
        }
    };
    Ok(Parameters::new(
        &RecallRequest {
            query: "consolidation".into(),
            types: Some(vec!["observation".into()]),
            budget,
            max_tokens: config.consolidation_max_tokens,
            reranking: Reranking::Interleave,
            ..RecallRequest::default()
        },
        config,
    )?
    .budget)
}

impl Parameters {
    fn is_empty(&self) -> bool {
        self.types.is_empty()
            || !self
                .query
                .chars()
                .any(|ch| ch.is_alphanumeric() || ch == '_')
    }

    fn new(request: &RecallRequest, config: &HindsightConfig) -> Result<Self> {
        Self::with_types(request, config, None)
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn with_types(
        request: &RecallRequest,
        config: &HindsightConfig,
        types: Option<Vec<FactType>>,
    ) -> Result<Self> {
        if request.query.trim().is_empty()
            || (request.tags.is_some() && request.tag_groups.is_some())
            || request.max_tokens < 0
            || request.temporal_window.is_some_and(|w| w.start > w.end)
        {
            return Err(Error::Rejected {
                status: 422,
                reason: "Invalid recall query, token budget, tag filters or temporal window".into(),
            });
        }
        response::validate_include(&request.include)?;
        let types = types.map_or_else(|| request_types(request), Ok)?;
        let floors = request.min_scores.unwrap_or_default();
        let reranking = if config.enable_reranking {
            request.reranking
        } else {
            Reranking::Rrf
        };
        validate_scores(floors, reranking, config)?;
        let (fixed, ratio, override_cap) = match request.budget {
            Budget::Low => (
                config.recall_budget_fixed_low,
                config.recall_budget_adaptive_low,
                config.reranker_max_candidates_low,
            ),
            Budget::Mid => (
                config.recall_budget_fixed_mid,
                config.recall_budget_adaptive_mid,
                config.reranker_max_candidates_mid,
            ),
            Budget::High => (
                config.recall_budget_fixed_high,
                config.recall_budget_adaptive_high,
                config.reranker_max_candidates_high,
            ),
        };
        let budget = if config
            .recall_budget_function
            .eq_ignore_ascii_case("adaptive")
        {
            if config.recall_budget_min > config.recall_budget_max {
                return Err(Error::BadRequest("Invalid adaptive recall budget".into()));
            }
            ((request.max_tokens as f64 * ratio).round_ties_even() as i64)
                .clamp(config.recall_budget_min, config.recall_budget_max)
        } else {
            fixed
        };
        let cap = if override_cap > 0 {
            override_cap
        } else {
            config.reranker_max_candidates
        };
        let size = |value: i64| {
            usize::try_from(value)
                .map_err(|_| Error::BadRequest("Invalid recall configuration limit".into()))
        };
        if !(1..=10_000).contains(&budget) || cap <= 0 || config.recall_max_query_tokens <= 0 {
            return Err(Error::BadRequest(
                "Invalid recall configuration limit".into(),
            ));
        }
        let (now, anchor_date) = if let Some(value) = request.query_timestamp.as_deref() {
            hs_core::time::parse_iso_with_date(value, &TimeZone::UTC)?
        } else {
            let now = Timestamp::now();
            (now, now.to_zoned_datetime(TimeZone::UTC).date())
        };
        let query = config
            .tokenizer_encoding
            .truncate(
                &request.query.replace('\0', ""),
                size(config.recall_max_query_tokens)?,
            )
            .to_owned();
        let rerank = request.rerank.unwrap_or_default();
        Ok(Self {
            query,
            types,
            budget,
            top_limit: size(budget)? * 2,
            source_cap: size(config.recall_max_candidates_per_source)?,
            rerank_cap: size(cap)?,
            reranking,
            now,
            anchor_date,
            floors,
            boosts: Boosts::from_config(config),
            chunk_hints: request
                .include
                .chunks
                .is_some_and(|chunks| chunks.max_tokens > 0),
            prefer_observations: request
                .prefer_observations
                .unwrap_or(config.recall_prefer_observations),
            decision: DecisionOptions {
                prune: rerank.prune.unwrap_or(config.recall_decision_model_prune),
                dedup: rerank.dedup.unwrap_or(config.recall_decision_model_dedup),
            },
        })
    }
}

fn request_types(request: &RecallRequest) -> Result<Vec<FactType>> {
    Ok(if let Some(types) = &request.types {
        let mut result = Vec::new();
        for fact in types {
            let fact = match fact.as_str() {
                "world" => FactType::World,
                "experience" => FactType::Experience,
                "observation" => FactType::Observation,
                "opinion" => continue,
                _ => {
                    return Err(Error::Rejected {
                        status: 422,
                        reason: format!("Invalid fact type: {fact}"),
                    });
                }
            };
            if !result.contains(&fact) {
                result.push(fact);
            }
        }
        result
    } else {
        vec![FactType::World, FactType::Experience, FactType::Observation]
    })
}

fn validate_scores(
    floors: MinScores,
    reranking: Reranking,
    config: &HindsightConfig,
) -> Result<()> {
    if reranking == Reranking::CrossEncoder
        && floors.reranker.is_some()
        && rerank::recall_score_kind(config) == rerank::ScoreKind::Rank
    {
        return Err(Error::BadRequest(
            "min_scores.reranker is not supported by rank-only rerankers".into(),
        ));
    }
    if floors.semantic.is_some_and(|s| !(-1.0..=1.0).contains(&s))
        || [floors.keyword, floors.reranker, floors.r#final]
            .into_iter()
            .flatten()
            .any(|s| !s.is_finite() || s < 0.0)
    {
        return Err(Error::BadRequest("Invalid recall score floor".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Benchmark a fixed ranking snapshot only. Production requests may have
    // different adaptive pools, ranking timestamps, and provider evaluations.
    async fn benchmark_ranked_pool(
        store: &hs_store::PgStore,
        schema: &Schema<'_>,
        config: &HindsightConfig,
        params: &Parameters,
        filter: &RecallFilter,
    ) -> Vec<Ranked> {
        let rows = Search {
            store,
            schema,
            bank: "bank",
            config,
            params,
            embedding: &[1., 0., 0.],
            filter,
            window: None,
        }
        .retrieve()
        .await
        .unwrap();
        let (fused, _) = rank::fuse_and_trim(
            rows,
            false,
            params.source_cap,
            params.rerank_cap,
            &params.boosts,
        );
        let ids: Vec<_> = fused.iter().map(|item| item.id).collect();
        let mut data: HashMap<_, _> = store
            .recall_units(schema, "bank", &ids, false)
            .await
            .unwrap()
            .into_iter()
            .map(|unit| (unit.id, unit))
            .collect();
        let mut items: Vec<_> = fused
            .into_iter()
            .filter_map(|fused| {
                let unit = data.remove(&fused.id)?;
                filter.matches_rank(&unit).then_some(Ranked { fused, unit })
            })
            .collect();
        rank::apply_scores(
            &mut items,
            &rank::RankingOutput::Rrf,
            params.now,
            params.floors,
            config,
            None,
            &params.boosts,
        )
        .unwrap();
        items.truncate(params.top_limit);
        items
    }

    async fn ranking_fixture(config: &HindsightConfig) -> (hs_store::PgStore, String) {
        use hs_store::{BankDefaults, NewUnit, PgStore, Vector};
        use uuid::Uuid;
        let store = PgStore::connect(config).await.unwrap();
        let name = format!("hs_reflect_rank_share_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store.ensure_embedding_dimension(&schema, 3).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &BankDefaults::default())
            .await
            .unwrap();
        let facts: Vec<_> = (0..600u16)
            .map(|n| {
                let mut unit = NewUnit::new(
                    format!("compiler evidence {n}. ").repeat(20),
                    FactType::World,
                );
                unit.embedding = Some(Vector::from(vec![1., f32::from(n) / 100., 0.]));
                unit
            })
            .collect();
        store
            .with_bank_commit(&schema, "bank", async |tx| {
                store.insert_facts_batch(tx, &schema, "bank", &facts).await
            })
            .await
            .unwrap();
        (store, name)
    }

    #[tokio::test]
    #[ignore = "release-mode PostgreSQL 18 fixed-snapshot recall-sharing benchmark"]
    async fn benchmark_compatible_recall_ranking() {
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            db_pool_max_size: 8,
            vector_index_min_rows: 0,
            enable_reranking: false,
            enable_text_search: false,
            enable_graph_retrieval: false,
            recency_alpha: 0.0,
            ..Default::default()
        };
        let (store, name) = ranking_fixture(&config).await;
        let schema = Schema::new(&name).unwrap();
        let requests: Vec<_> = [1000, 2000, 4000, 8000]
            .into_iter()
            .map(|max_tokens| RecallRequest {
                query: "compiler".into(),
                max_tokens,
                budget: Budget::Low,
                types: Some(vec!["world".into()]),
                query_timestamp: Some("2026-12-19T00:00:00Z".into()),
                ..Default::default()
            })
            .collect();
        let params: Vec<_> = requests
            .iter()
            .map(|req| Parameters::new(req, &config).unwrap())
            .collect();
        assert!(
            params
                .iter()
                .all(|p| p.budget == params[0].budget && p.top_limit == params[0].top_limit)
        );
        let filter = RecallFilter::default();
        let slots = Arc::new(Semaphore::new(4));
        let mut times = [Vec::new(), Vec::new()];
        for trial in 0..7 {
            let mut outputs = Vec::new();
            for index in [trial % 2, 1 - trial % 2] {
                let start = Instant::now();
                let shared = if index == 1 {
                    Some(benchmark_ranked_pool(&store, &schema, &config, &params[0], &filter).await)
                } else {
                    None
                };
                let results = futures_util::future::join_all(requests.iter().zip(&params).map(
                    |(request, params)| {
                        let (store, schema, config, filter, slots, shared) =
                            (&store, &schema, &config, &filter, &slots, &shared);
                        async move {
                            let ranked = if let Some(shared) = shared {
                                shared
                                    .iter()
                                    .map(|item| Ranked {
                                        fused: item.fused.clone(),
                                        unit: item.unit.clone(),
                                    })
                                    .collect()
                            } else {
                                benchmark_ranked_pool(store, schema, config, params, filter).await
                            };
                            response::assemble(
                                store,
                                schema,
                                "bank",
                                ranked,
                                request,
                                filter,
                                config.tokenizer_encoding,
                                slots,
                                true,
                            )
                            .await
                            .unwrap()
                        }
                    },
                ))
                .await;
                times[index].push(start.elapsed());
                outputs.push(serde_json::to_value(results).unwrap());
            }
            assert_eq!(outputs[0], outputs[1]);
        }
        for sample in &mut times {
            sample.sort_unstable();
        }
        println!(
            "fixed ranking 4 token budgets: independent {:?}, shared {:?}",
            times[0][3], times[1][3]
        );
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    #[test]
    fn request_defaults_and_validation() {
        let config = HindsightConfig::default();
        let mut req = RecallRequest::new("compiler");
        let params = Parameters::new(&req, &config).unwrap();
        assert_eq!(params.budget, 300);
        assert_eq!(
            params.types,
            vec![FactType::World, FactType::Experience, FactType::Observation]
        );
        assert_eq!(params.top_limit, 600);
        req.types = Some(vec!["opinion".into()]);
        assert_eq!(
            Parameters::new(&req, &config).unwrap().types,
            Vec::<FactType>::new()
        );
        req.types = Some(vec!["invalid".into()]);
        assert!(matches!(
            Parameters::new(&req, &config),
            Err(Error::Rejected { status: 422, .. })
        ));
        req.types = None;
        req.tags = Some(vec![]);
        req.tag_groups = Some(vec![]);
        assert!(matches!(
            Parameters::new(&req, &config),
            Err(Error::Rejected { status: 422, .. })
        ));
        req.tags = None;
        req.tag_groups = None;
        req.query = " ".into();
        assert!(matches!(
            Parameters::new(&req, &config),
            Err(Error::Rejected { status: 422, .. })
        ));
    }

    #[test]
    fn adaptive_budget_rounds_clamps_and_uses_budget_override() {
        let config = HindsightConfig {
            recall_budget_function: "adaptive".into(),
            reranker_max_candidates_low: 12,
            ..HindsightConfig::default()
        };
        let mut req = RecallRequest::new("compiler");
        req.budget = Budget::Low;
        req.max_tokens = 0;
        let params = Parameters::new(&req, &config).unwrap();
        assert_eq!((params.budget, params.rerank_cap), (20, 12));
        req.max_tokens = 1020;
        assert_eq!(Parameters::new(&req, &config).unwrap().budget, 26);
        req.max_tokens = 1000;
        assert_eq!(Parameters::new(&req, &config).unwrap().budget, 25);
        req.budget = Budget::High;
        req.max_tokens = 100_000;
        assert_eq!(Parameters::new(&req, &config).unwrap().budget, 2000);
    }
    #[test]
    fn normalized_rank_provider_validation() {
        let floors = MinScores {
            reranker: Some(0.2),
            ..Default::default()
        };
        let mut config = HindsightConfig {
            decision_model_provider: " none ".into(),
            reranker_provider: " rrf ".into(),
            ..Default::default()
        };
        assert!(validate_scores(floors, Reranking::CrossEncoder, &config).is_ok());
        config.reranker_provider = " typesafe ".into();
        assert!(validate_scores(floors, Reranking::CrossEncoder, &config).is_err());
        config.reranker_provider = "rrf".into();
        config.recall_decision_model_provider = Some(" hindsight ".into());
        assert!(validate_scores(floors, Reranking::CrossEncoder, &config).is_err());
        assert!(validate_scores(floors, Reranking::Rrf, &config).is_ok());
    }
}
