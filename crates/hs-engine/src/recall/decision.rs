//! Recall model orchestration and repeat-pair selection.
use hs_core::{
    Error, Result,
    config::HindsightConfig,
    types::{FactType, MemoryId},
};
use hs_models::{
    decide::{DecisionModel, DecisionOperation},
    rerank::{self, DecisionReranker, RerankResult},
};
use hs_store::Schema;
use jiff::tz::TimeZone;
use std::sync::Arc;
use std::{cell::OnceCell, collections::HashMap, fmt::Write};

use super::{
    Parameters, Reranking, TemporalWindow,
    rank::{self, Ranked, RankingOutput},
};
use crate::MemoryEngine;

const PRUNED_VECTOR_FETCH_THRESHOLD: usize = 1024;

impl MemoryEngine {
    pub(super) async fn rank_recall(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        items: &mut Vec<Ranked>,
        params: &Parameters,
        config: &HindsightConfig,
        window: Option<TemporalWindow>,
    ) -> Result<String> {
        if items.is_empty() {
            return Ok("none".into());
        }
        let output = match params.reranking {
            Reranking::Interleave => RankingOutput::Interleave,
            Reranking::Rrf => RankingOutput::Rrf,
            Reranking::CrossEncoder => {
                let decision = self
                    .recall_models
                    .decision
                    .get_or_try_init(|| async {
                        Ok::<_, Error>(
                            DecisionModel::from_config(&self.config, DecisionOperation::Recall)?
                                .map(|model| DecisionReranker::new(model, false, "decision_model")),
                        )
                    })
                    .await?;
                if let Some(decision) = decision {
                    match self
                        .decision_rank(schema, bank, decision, items, params)
                        .await
                    {
                        Ok(result) => RankingOutput::Model(result),
                        Err(error)
                            if config.recall_decision_model_fallback
                                && !matches!(error, Error::Cancelled) =>
                        {
                            tracing::debug!(
                                "Decision reranking failed; trying configured reranker"
                            );
                            RankingOutput::Model(self.cross_encoder(items, params).await?)
                        }
                        Err(Error::Rejected { status, reason }) => {
                            return Err(Error::Upstream(format!(
                                "Decision provider returned HTTP {status}: {reason}"
                            )));
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    RankingOutput::Model(self.cross_encoder(items, params).await?)
                }
            }
        };
        rank::apply_scores(
            items,
            &output,
            params.now,
            params.floors,
            config,
            window,
            &params.boosts,
        )?;
        Ok(output.provider().to_owned())
    }

    /// Initialize the configured reranker during startup if requested.
    /// # Errors
    /// Returns model initialization errors.
    pub async fn warm_reranker(&self) -> Result<()> {
        self.reranker().await.map(|_| ())
    }

    async fn reranker(&self) -> Result<&Arc<dyn rerank::Reranker>> {
        self.recall_models
            .reranker
            .get_or_try_init(|| rerank::from_config(&self.config))
            .await
    }

    async fn cross_encoder(&self, items: &[Ranked], params: &Parameters) -> Result<RerankResult> {
        let model = self.reranker().await?;
        if model.is_passthrough() {
            return model.rerank(&params.query, &[]).await;
        }
        let docs = items
            .iter()
            .map(|item| document(item, false, false))
            .collect::<Vec<_>>();
        model.rerank(&params.query, &docs).await
    }

    async fn decision_rank(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        model: &DecisionReranker,
        items: &[Ranked],
        params: &Parameters,
    ) -> Result<RerankResult> {
        let mut contexts = items
            .iter()
            .filter_map(|item| item.unit.context.as_deref())
            .filter(|context| !context.is_empty());
        let context = contexts
            .next()
            .filter(|first| contexts.all(|context| context == *first));
        let mut shared = format!(
            "Current date: {}",
            params.now.to_zoned_datetime(TimeZone::UTC).date()
        );
        if let Some(context) = context {
            shared.push_str("\n\n");
            shared.push_str(context);
        }
        let docs: Vec<_> = items
            .iter()
            .map(|item| document(item, true, context.is_some()))
            .collect();
        let docs = model.prepare_documents(&docs);
        let prune = params.decision.prune;
        let rank = model.rank(&params.query, &docs, Some(&shared), prune);
        if items.len() < 2 || !params.decision.dedup {
            return rank.await;
        }
        let identities = items
            .iter()
            .map(|item| {
                let unit = &item.unit;
                (
                    unit.id,
                    unit.fact_type,
                    unit.occurred_start
                        .or(unit.mentioned_at)
                        .map(|date| date.to_zoned_datetime(TimeZone::UTC).date()),
                )
            })
            .collect::<Vec<_>>();
        let (mut result, vectors) = if prune && items.len() >= PRUNED_VECTOR_FETCH_THRESHOLD {
            // Large pruned pools benefit from reduced vector transfer even though
            // the smaller database read follows the rank call.
            let result = rank.await?;
            let ids = eligible_vector_ids(&identities, Some(&result.scores));
            if ids.len() < 2 {
                return Ok(result);
            }
            let vectors = self.store.recall_embeddings(schema, bank, &ids).await?;
            (result, vectors)
        } else {
            let ids = eligible_vector_ids(&identities, None);
            if ids.len() < 2 {
                return rank.await;
            }
            tokio::try_join!(rank, self.store.recall_embeddings(schema, bank, &ids))?
        };
        if vectors.len() < 2 {
            return Ok(result);
        }
        let permit = self
            .cpu_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| Error::Cancelled)?;
        let scores = std::mem::take(&mut result.scores);
        let (scores, pairs) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let pairs = repeat_pairs(&identities, &scores, &vectors);
            (scores, pairs)
        })
        .await
        .map_err(anyhow::Error::from)?;
        result.scores = scores;
        model
            .deduplicate(
                &params.query,
                Some(&shared),
                &docs,
                &pairs,
                &mut result.scores,
            )
            .await?;
        Ok(result)
    }
}

fn document(item: &Ranked, decision: bool, pooled_context: bool) -> String {
    let unit = &item.unit;
    let mut text = String::new();
    if let Some(date) = unit
        .occurred_start
        .or(if decision { unit.mentioned_at } else { None })
    {
        let date = date.to_zoned_datetime(TimeZone::UTC);
        let _ = write!(
            text,
            "[Date: {} ({})] ",
            date.strftime("%B %d, %Y"),
            date.date()
        );
    }
    if !pooled_context
        && let Some(context) = &unit.context
        && !context.is_empty()
    {
        if let Some((offset, _)) = context.char_indices().nth(200) {
            text.push_str(&context[..offset]);
            text.push_str("...");
        } else {
            text.push_str(context);
        }
        text.push_str(": ");
    }
    text.push_str(&unit.text);
    text
}

struct RankedVector<'a> {
    slot: usize,
    kind: FactType,
    date: Option<jiff::civil::Date>,
    vector: &'a [f32],
    norm_sq: OnceCell<f64>,
    score: f64,
}

type DecisionIdentity = (MemoryId, FactType, Option<jiff::civil::Date>);

/// A vector is useful only if another eligible candidate has the same type
/// and compatible date. An absent date matches every date of that type.
fn eligible_vector_ids(identities: &[DecisionIdentity], scores: Option<&[f64]>) -> Vec<MemoryId> {
    let active =
        |index| scores.is_none_or(|scores| scores.get(index).is_some_and(|&score| score > 0.0));
    let mut types = HashMap::<FactType, (usize, bool)>::new();
    let mut dates = HashMap::new();
    for (index, &(_, kind, date)) in identities.iter().enumerate() {
        if active(index) {
            let (count, undated) = types.entry(kind).or_default();
            *count += 1;
            if let Some(date) = date {
                *dates.entry((kind, date)).or_insert(0_usize) += 1;
            } else {
                *undated = true;
            }
        }
    }
    identities
        .iter()
        .enumerate()
        .filter_map(|(index, &(id, kind, date))| {
            if !active(index) {
                return None;
            }
            let &(count, undated) = types.get(&kind)?;
            (count > 1
                && (undated
                    || date.is_some_and(|date| {
                        dates.get(&(kind, date)).is_some_and(|&count| count > 1)
                    })))
            .then_some(id)
        })
        .collect()
}

fn ranked_vectors<'a>(
    identities: &[DecisionIdentity],
    scores: &[f64],
    vectors: &'a HashMap<MemoryId, Vec<f32>>,
) -> Vec<RankedVector<'a>> {
    let mut ranked: Vec<_> = identities
        .iter()
        .zip(scores)
        .enumerate()
        .filter_map(|(slot, ((id, kind, date), score))| {
            if score.is_nan() || *score <= 0.0 {
                return None;
            }
            let vector = vectors.get(id)?.as_slice();
            Some(RankedVector {
                slot,
                kind: *kind,
                date: *date,
                vector,
                norm_sq: OnceCell::new(),
                score: *score,
            })
        })
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    ranked
}

/// Pick similar pairs in score order, using one squared norm per candidate.
fn repeat_pairs(
    identities: &[DecisionIdentity],
    scores: &[f64],
    vectors: &HashMap<MemoryId, Vec<f32>>,
) -> Vec<(usize, usize)> {
    let ranked = ranked_vectors(identities, scores, vectors);
    repeat_ranked_pairs(&ranked)
}

fn repeat_ranked_pairs(ranked: &[RankedVector<'_>]) -> Vec<(usize, usize)> {
    if ranked.len() >= 512 && ranked.iter().all(|candidate| candidate.date.is_some()) {
        repeat_pairs_grouped(ranked)
    } else {
        repeat_pairs_linear(ranked)
    }
}

impl RankedVector<'_> {
    fn squared_norm(&self) -> f64 {
        *self
            .norm_sq
            .get_or_init(|| self.vector.iter().map(|&v| f64::from(v).powi(2)).sum())
    }
}

fn similar_vectors(a: &RankedVector<'_>, b: &RankedVector<'_>) -> bool {
    if a.vector.len() != b.vector.len() {
        return false;
    }
    let dot = a
        .vector
        .iter()
        .zip(b.vector)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>();
    dot / (a.squared_norm() * b.squared_norm()).sqrt().max(1e-12) >= 0.65
}

fn repeat_pairs_linear(ranked: &[RankedVector<'_>]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (position, b) in ranked.iter().enumerate() {
        for a in &ranked[..position] {
            if a.kind == b.kind
                && !matches!((a.date,b.date),(Some(a),Some(b)) if a!=b)
                && similar_vectors(a, b)
            {
                pairs.push((a.slot, b.slot));
                if pairs.len() == 100 {
                    return pairs;
                }
            }
        }
    }
    pairs
}

/// Group known-date candidates in rank order. Undated candidates use the linear
/// path because the reference treats their date as a wildcard.
fn repeat_pairs_grouped(ranked: &[RankedVector<'_>]) -> Vec<(usize, usize)> {
    let mut groups = HashMap::<(FactType, Option<jiff::civil::Date>), Vec<usize>>::new();
    let mut pairs = Vec::new();
    for (position, b) in ranked.iter().enumerate() {
        let group = groups.entry((b.kind, b.date)).or_default();
        for &above in group.iter() {
            let a = &ranked[above];
            if similar_vectors(a, b) {
                pairs.push((a.slot, b.slot));
                if pairs.len() == 100 {
                    return pairs;
                }
            }
        }
        group.push(position);
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dedup_comparisons_keep_score_order_date_and_type_rules() {
        let ids = (0..5).map(|_| uuid::Uuid::new_v4()).collect::<Vec<_>>();
        let day = "2025-01-01".parse().unwrap();
        let next = "2025-01-02".parse().unwrap();
        let identities = [
            (ids[0], FactType::World, Some(day)),
            (ids[1], FactType::World, Some(day)),
            (ids[2], FactType::World, Some(next)),
            (ids[3], FactType::Experience, Some(day)),
            (ids[4], FactType::World, None),
        ];
        let vectors: HashMap<_, _> = ids.iter().copied().map(|id| (id, vec![2.0, 1.0])).collect();
        assert_eq!(
            repeat_pairs(&identities, &[0.2, 1.0, 0.5, 0.6, 0.1], &vectors),
            vec![(1, 0), (1, 4), (2, 4), (0, 4)]
        );
    }

    #[test]
    fn dedup_caps_comparisons_and_skips_unusable_vectors() {
        let identities: Vec<_> = (0..20)
            .map(|_| (uuid::Uuid::new_v4(), FactType::World, None))
            .collect();
        let mut vectors: HashMap<_, _> = identities
            .iter()
            .map(|(id, _, _)| (*id, vec![1.0, 0.0]))
            .collect();
        vectors.remove(&identities[0].0);
        vectors.insert(identities[1].0, vec![1.0]);
        let mut scores = vec![1.0; identities.len()];
        scores[2] = f64::NAN;
        scores[3] = 0.0;
        let pairs = repeat_pairs(&identities, &scores, &vectors);
        let expected: Vec<_> = (4..20)
            .flat_map(|b| (4..b).map(move |a| (a, b)))
            .take(100)
            .collect();
        assert_eq!(pairs, expected);
    }

    struct DedupFixture {
        identities: Vec<(MemoryId, FactType, Option<jiff::civil::Date>)>,
        scores: Vec<f64>,
        vectors: HashMap<MemoryId, Vec<f32>>,
    }

    fn dedup_fixture(count: usize, diverse: bool, undated: bool) -> DedupFixture {
        let mut identities = Vec::new();
        let scores = vec![1.0; count];
        let mut vectors = HashMap::new();
        for index in 0..count {
            let id = uuid::Uuid::from_u128(index as u128);
            let kind = [FactType::World, FactType::Experience, FactType::Observation][index % 3];
            let date = if diverse {
                (!undated || index % 17 != 0).then(|| {
                    format!(
                        "{:04}-{:02}-{:02}",
                        2000 + index / 336,
                        index / 28 % 12 + 1,
                        index % 28 + 1
                    )
                    .parse()
                    .unwrap()
                })
            } else {
                Some("2025-01-01".parse().unwrap())
            };
            identities.push((id, kind, date));
            let mut vector = vec![0.0; 384];
            vector[if diverse { index % 384 } else { 0 }] = 1.0;
            vectors.insert(id, vector);
        }
        DedupFixture {
            identities,
            scores,
            vectors,
        }
    }

    #[test]
    fn grouped_repeat_pairs_preserve_rank_and_wildcard_date_order() {
        for (diverse, undated) in [(false, false), (true, false), (true, true)] {
            let mut fixture = dedup_fixture(800, diverse, undated);
            if !diverse {
                let vector = fixture.vectors.get_mut(&fixture.identities[0].0).unwrap();
                vector[0] = 0.0;
                vector[1] = 1.0;
            }
            let ranked = ranked_vectors(&fixture.identities, &fixture.scores, &fixture.vectors);
            let expected = repeat_pairs_linear(&ranked);
            if !undated {
                assert_eq!(repeat_pairs_grouped(&ranked), expected);
            }
            assert_eq!(
                repeat_pairs(&fixture.identities, &fixture.scores, &fixture.vectors),
                expected
            );
        }
    }

    #[test]
    fn lazy_norms_match_eager_pairs_and_skip_unused_vectors() {
        for (diverse, undated) in [(false, false), (true, false), (true, true)] {
            let fixture = dedup_fixture(1200, diverse, undated);
            let ranked = ranked_vectors(&fixture.identities, &fixture.scores, &fixture.vectors);
            assert!(ranked.iter().all(|row| row.norm_sq.get().is_none()));
            let lazy = repeat_ranked_pairs(&ranked);
            let used = ranked
                .iter()
                .filter(|row| row.norm_sq.get().is_some())
                .count();
            for row in &ranked {
                row.squared_norm();
            }
            assert_eq!(lazy, repeat_ranked_pairs(&ranked));
            if !diverse {
                assert_eq!(lazy.len(), 100);
                assert!(used < 40);
            } else if !undated {
                assert_eq!(used, 0);
            }
        }
    }

    #[test]
    #[ignore = "release-mode lazy norm benchmark"]
    fn lazy_norm_benchmark() {
        use std::time::Instant;
        for count in [300, 1200, 3000] {
            for (label, diverse, undated) in [
                ("dense", false, false),
                ("separate dates", true, false),
                ("wildcard", true, true),
            ] {
                let fixture = dedup_fixture(count, diverse, undated);
                let expected = repeat_pairs(&fixture.identities, &fixture.scores, &fixture.vectors);
                let mut samples = [Vec::new(), Vec::new()];
                let mut used = 0;
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let start = Instant::now();
                        let ranked =
                            ranked_vectors(&fixture.identities, &fixture.scores, &fixture.vectors);
                        if which == 0 {
                            for row in &ranked {
                                std::hint::black_box(row.squared_norm());
                            }
                        }
                        let pairs = repeat_ranked_pairs(&ranked);
                        samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
                        assert_eq!(pairs, expected);
                        if which == 1 {
                            used = ranked
                                .iter()
                                .filter(|row| row.norm_sq.get().is_some())
                                .count();
                        }
                    }
                }
                for sample in &mut samples {
                    sample.sort_by(f64::total_cmp);
                }
                println!(
                    "lazy norms {count}, {label}, {used} computed: {:.3} ms -> {:.3} ms",
                    samples[0][10], samples[1][10]
                );
            }
        }
    }

    #[test]
    fn eligible_vectors_preserve_pairs_with_dates_and_pruning() {
        for (diverse, undated) in [(false, false), (true, false), (true, true)] {
            let mut fixture = dedup_fixture(800, diverse, undated);
            for (slot, score) in fixture.scores.iter_mut().enumerate() {
                if slot % 4 == 0 {
                    *score = 0.0;
                }
            }
            let expected = repeat_pairs(&fixture.identities, &fixture.scores, &fixture.vectors);
            for scores in [None, Some(fixture.scores.as_slice())] {
                let ids = eligible_vector_ids(&fixture.identities, scores);
                if diverse && !undated {
                    assert_eq!(ids, [] as [MemoryId; 0]);
                }
                let filtered = ids
                    .into_iter()
                    .map(|id| (id, fixture.vectors[&id].clone()))
                    .collect();
                assert_eq!(
                    repeat_pairs(&fixture.identities, &fixture.scores, &filtered),
                    expected
                );
            }
        }
        let fixture = dedup_fixture(10, true, false);
        let mut identities = fixture.identities;
        identities[3].2 = identities[0].2;
        assert_eq!(
            eligible_vector_ids(&identities, None),
            [identities[0].0, identities[3].0]
        );
        identities[0].2 = None;
        assert_eq!(
            eligible_vector_ids(&identities, None),
            [
                identities[0].0,
                identities[3].0,
                identities[6].0,
                identities[9].0
            ]
        );
        let mut scores = vec![1.0; 10];
        scores[0] = 0.0;
        assert_eq!(
            eligible_vector_ids(&identities, Some(&scores)),
            [] as [MemoryId; 0]
        );
    }

    #[test]
    #[ignore = "release-mode decision vector eligibility benchmark"]
    fn eligible_vector_benchmark() {
        use std::{hint::black_box, time::Instant};
        for count in [300, 1200, 3000] {
            for (label, diverse, undated) in [
                ("dense", false, false),
                ("separate dates", true, false),
                ("wildcards", true, true),
                ("10 percent eligible", true, false),
            ] {
                let mut fixture = dedup_fixture(count, diverse, undated);
                if label == "10 percent eligible" {
                    for identity in fixture.identities.iter_mut().step_by(10) {
                        identity.2 = Some("1999-01-01".parse().unwrap());
                    }
                }
                let ids = eligible_vector_ids(&fixture.identities, None);
                let selected: HashMap<_, _> = ids
                    .iter()
                    .map(|id| (*id, fixture.vectors[id].clone()))
                    .collect();
                let expected = repeat_pairs(&fixture.identities, &fixture.scores, &fixture.vectors);
                assert_eq!(
                    repeat_pairs(&fixture.identities, &fixture.scores, &selected),
                    expected
                );
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let start = Instant::now();
                        let pairs = if which == 0 {
                            repeat_pairs(&fixture.identities, &fixture.scores, &fixture.vectors)
                        } else if black_box(eligible_vector_ids(&fixture.identities, None))
                            .is_empty()
                        {
                            Vec::new()
                        } else {
                            repeat_pairs(&fixture.identities, &fixture.scores, &selected)
                        };
                        assert_eq!(pairs, expected);
                        times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                for sample in &mut times {
                    sample.sort_by(f64::total_cmp);
                }
                println!(
                    "eligible vectors {count}, {label}, {} fetched: {:.3} ms -> {:.3} ms",
                    ids.len(),
                    times[0][10],
                    times[1][10]
                );
            }
        }
    }

    #[test]
    #[ignore = "release-mode decision deduplication benchmark"]
    fn grouped_repeat_pairs_benchmark() {
        use std::{hint::black_box, time::Instant};
        for count in [300, 1200, 3000] {
            for (label, diverse, undated) in [
                ("dense", false, false),
                ("separate dates", true, false),
                ("wildcard dates", true, true),
            ] {
                let fixture = dedup_fixture(count, diverse, undated);
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let start = Instant::now();
                        let pairs = if which == 0 {
                            repeat_pairs_linear(&ranked_vectors(
                                &fixture.identities,
                                &fixture.scores,
                                &fixture.vectors,
                            ))
                        } else {
                            repeat_pairs(&fixture.identities, &fixture.scores, &fixture.vectors)
                        };
                        black_box(pairs);
                        times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                for sample in &mut times {
                    sample.sort_by(f64::total_cmp);
                }
                println!(
                    "repeat pairs {count}, {label}: {:.3} ms -> {:.3} ms",
                    times[0][10], times[1][10]
                );
            }
        }
    }
}
