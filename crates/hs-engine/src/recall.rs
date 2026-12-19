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
    types::{Budget, FactType},
};
use hs_models::{
    dates::Text2Date,
    rerank::{self, DecisionReranker, Reranker},
};
use hs_store::{Schema, recall::RecallFilter, tags::TagFilter};
use jiff::{Timestamp, tz::TimeZone};
use tokio::sync::{OnceCell, Semaphore};

use self::{
    rank::{Boosts, Ranked},
    retrieve::Search,
};
use crate::MemoryEngine;

pub(crate) struct RecallModels {
    reranker: OnceCell<Arc<dyn Reranker>>,
    dates: OnceCell<Text2Date>,
    decision: OnceCell<Option<DecisionReranker>>,
    cpu_slots: Arc<Semaphore>,
}

impl Default for RecallModels {
    fn default() -> Self {
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        Self {
            reranker: OnceCell::new(),
            dates: OnceCell::new(),
            decision: OnceCell::new(),
            cpu_slots: Arc::new(Semaphore::new(workers)),
        }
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
        let ctx = self.context(ctx);
        tokio::select! {
            () = ctx.cancel.cancelled() => Err(Error::Cancelled),
            result = self.recall_inner(bank, request, &ctx) => result,
        }
    }

    async fn recall_inner(
        &self,
        bank: &str,
        mut request: RecallRequest,
        ctx: &RequestContext,
    ) -> Result<RecallResponse> {
        let started = Instant::now();
        let schema = self.schema(ctx)?;
        let config = self.resolver.resolve(bank, ctx).await?;
        let params = Parameters::new(&request, &config)?;
        if params.types.is_empty()
            || !params
                .query
                .chars()
                .any(|ch| ch.is_alphanumeric() || ch == '_')
        {
            return Ok(response::empty(&request.include));
        }
        let filter = self.recall_filter(&schema, bank, &request).await?;
        let provided_embedding = request.query_embedding.take();
        let embed = async {
            if let Some(vector) = provided_embedding {
                Ok(vector)
            } else {
                self.embedder.embed_query(&params.query).await
            }
        };
        let (embedding, window) =
            tokio::try_join!(embed, self.recall_window(&request, &params, &config))?;
        let prepared = started.elapsed();
        let rows = Search {
            store: &self.store,
            schema: &schema,
            bank,
            config: &config,
            params: &params,
            embedding: &embedding,
            filter: &filter,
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
            .hydrate_candidates(&schema, bank, fused, &filter, params.chunk_hints)
            .await?;
        let hydrated = started.elapsed();
        let provider = self
            .rank_recall(&schema, bank, &mut items, &params, &config, window)
            .await?;
        if params.prefer_observations {
            rank::prefer_observations(&mut items);
        }
        items.truncate(params.top_limit);
        let ranked = started.elapsed();
        let mut result = response::assemble(
            &self.store,
            &schema,
            bank,
            items,
            &request,
            &filter,
            config.tokenizer_encoding,
            &self.recall_models.cpu_slots,
        )
        .await?;
        let elapsed = started.elapsed();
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

    async fn recall_filter(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        request: &RecallRequest,
    ) -> Result<RecallFilter> {
        let mut filter = RecallFilter {
            tags: TagFilter {
                tags: request.tags.clone().unwrap_or_default(),
                mode: request.tags_match,
                groups: request.tag_groups.clone().unwrap_or_default(),
            },
            updated_after: request.created_after,
            updated_before: request.created_before,
        };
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
        let window = match model
            .analyze(params.query.clone(), params.anchor_date, "UTC".into())
            .await
        {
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

impl Parameters {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn new(request: &RecallRequest, config: &HindsightConfig) -> Result<Self> {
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
        let types = request_types(request)?;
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
