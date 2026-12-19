//! Pure fusion, score calculation, and token-budget packing.
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use hs_core::{config::HindsightConfig, tokens::Encoding, types::MemoryId};
use hs_models::rerank::{RerankResult, ScoreKind};
use hs_store::recall::{RecallCandidate, RecallRankUnit, RecallSource, TemporalCandidate};
use jiff::{Timestamp, tz::TimeZone};
use tokio::sync::Semaphore;

use super::{RecallScores, TemporalWindow};

const ARMS: [&str; 4] = ["semantic", "bm25", "graph", "temporal"];
const BLOCKING_PACK_BYTES: usize = 256 * 1024;

#[derive(Clone, Debug)]
pub(super) struct Fused {
    pub id: MemoryId,
    pub ranks: [Option<usize>; 4],
    pub rrf: f64,
    pub scores: RecallScores,
}

pub(super) fn arm(source: RecallSource) -> usize {
    match source {
        RecallSource::Semantic => 0,
        RecallSource::Keyword => 1,
        RecallSource::Graph => 2,
        RecallSource::Temporal => 3,
    }
}

#[allow(clippy::cast_precision_loss)] // Retrieval pools have bounded integer sizes.
fn merge(rows: Vec<RecallCandidate>, interleave: bool, cap: usize) -> Vec<Fused> {
    let mut arms: [Vec<RecallCandidate>; 4] = Default::default();
    for row in rows {
        arms[arm(row.source)].push(row);
    }
    for rows in &mut arms {
        rows.sort_by(|a, b| b.score.total_cmp(&a.score));
        if cap > 0 {
            rows.truncate(cap);
        }
    }
    let mut merged: Vec<Fused> = Vec::new();
    let mut index = HashMap::new();
    let mut add = |row: &RecallCandidate, arm: usize, rank: usize| {
        let slot = *index.entry(row.id).or_insert_with(|| {
            merged.push(Fused {
                id: row.id,
                ranks: [None; 4],
                rrf: 0.0,
                scores: RecallScores::default(),
            });
            merged.len() - 1
        });
        let item = &mut merged[slot];
        if item.ranks[arm].is_none() {
            item.ranks[arm] = Some(rank);
            item.rrf += 1.0 / (60.0 + rank as f64);
        }
        match row.source {
            RecallSource::Semantic => item.scores.semantic = Some(row.score),
            RecallSource::Keyword => item.scores.keyword = Some(row.score),
            _ => {}
        }
    };
    if interleave {
        for rank in 0..arms.iter().map(Vec::len).max().unwrap_or_default() {
            for (arm, rows) in arms.iter().enumerate() {
                if let Some(row) = rows.get(rank) {
                    add(row, arm, rank + 1);
                }
            }
        }
        let n = merged.len();
        for (position, item) in merged.iter_mut().enumerate() {
            item.rrf = (n - position) as f64;
        }
    } else {
        for (arm, rows) in arms.iter().enumerate() {
            for (rank, row) in rows.iter().enumerate() {
                add(row, arm, rank + 1);
            }
        }
    }
    merged
}

/// Fuse and select the reranker head before sorting, preserving the old stable
/// score, RRF and first-seen ordering.
pub(super) fn fuse_and_trim(
    rows: Vec<RecallCandidate>,
    interleave: bool,
    source_cap: usize,
    rerank_cap: usize,
    boosts: &Boosts,
) -> (Vec<Fused>, usize) {
    let mut items = merge(rows, interleave, source_cap);
    let count = items.len();
    if count <= rerank_cap || interleave && !boosts.active() {
        if !interleave {
            items.sort_by(|a, b| b.rrf.total_cmp(&a.rrf));
        }
        items.truncate(rerank_cap);
        return (items, count);
    }
    let boosted = boosts.active();
    let mut keyed: Vec<_> = items
        .into_iter()
        .enumerate()
        .map(|(index, item)| {
            let score = if boosted {
                boosted_score(&item, boosts)
            } else {
                item.rrf
            };
            (score, index, item)
        })
        .collect();
    let compare = |a: &(f64, usize, Fused), b: &(f64, usize, Fused)| {
        b.0.total_cmp(&a.0)
            .then(b.2.rrf.total_cmp(&a.2.rrf))
            .then(a.1.cmp(&b.1))
    };
    keyed.select_nth_unstable_by(rerank_cap, compare);
    keyed.truncate(rerank_cap);
    keyed.sort_unstable_by(compare);
    (keyed.into_iter().map(|(_, _, item)| item).collect(), count)
}

#[cfg(test)]
fn fuse(rows: Vec<RecallCandidate>, interleave: bool, cap: usize) -> Vec<Fused> {
    let mut items = merge(rows, interleave, cap);
    if !interleave {
        items.sort_by(|a, b| b.rrf.total_cmp(&a.rrf));
    }
    items
}

/// Resolve the strategy settings once per request, in retrieval-arm order.
pub(super) struct Boosts([(f64, f64); 4]);

impl Boosts {
    pub(super) fn from_config(config: &HindsightConfig) -> Self {
        Self(ARMS.map(|arm| {
            match config
                .recall_strategy_boosts
                .get(arm)
                .and_then(serde_json::Value::as_str)
            {
                Some("low") => (2.0, 0.05),
                Some("medium") => (4.0, 0.2),
                Some("high") => (8.0, 0.5),
                _ => (1.0, 0.0),
            }
        }))
    }

    fn active(&self) -> bool {
        self.0.iter().any(|(_, additive)| *additive > 0.0)
    }
}

#[cfg(test)]
fn trim(items: &mut Vec<Fused>, cap: usize, boosts: &Boosts) {
    if items.len() > cap && boosts.active() {
        // Use the original fused order as the tie breaker for selection and sorting.
        let mut keyed: Vec<_> = items
            .drain(..)
            .enumerate()
            .map(|(index, item)| (boosted_score(&item, boosts), index, item))
            .collect();
        let compare = |a: &(f64, usize, Fused), b: &(f64, usize, Fused)| {
            b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
        };
        keyed.select_nth_unstable_by(cap, compare);
        keyed.truncate(cap);
        keyed.sort_unstable_by(compare);
        items.extend(keyed.into_iter().map(|(_, _, item)| item));
    } else {
        items.truncate(cap);
    }
}

#[allow(clippy::cast_precision_loss)]
fn boosted_score(item: &Fused, boosts: &Boosts) -> f64 {
    item.rrf
        + item
            .ranks
            .iter()
            .zip(&boosts.0)
            .filter_map(|(rank, (divisor, _))| {
                let rank = (*rank)? as f64;
                Some(1.0 / (60.0 + rank / divisor) - 1.0 / (60.0 + rank))
            })
            .sum::<f64>()
}

#[allow(clippy::cast_precision_loss)]
fn additive(item: &Fused, boosts: &Boosts) -> f64 {
    item.ranks
        .iter()
        .zip(&boosts.0)
        .enumerate()
        .filter_map(|(arm, (rank, (divisor, additive)))| {
            let rank = (*rank)? as f64;
            Some(if arm == 3 {
                *additive
            } else {
                additive * divisor / (divisor + rank - 1.0)
            })
        })
        .sum()
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn seconds(a: Timestamp, b: Timestamp) -> f64 {
    a.as_second() as f64 - b.as_second() as f64
        + f64::from(a.subsec_nanosecond() - b.subsec_nanosecond()) / 1_000_000_000.0
}

fn effective(unit: &RecallRankUnit) -> Option<Timestamp> {
    unit.occurred_start
        .or(unit.mentioned_at)
        .or(unit.occurred_end)
}

fn coarse(start: Timestamp, end: Timestamp) -> bool {
    let date = start.to_zoned_datetime(TimeZone::UTC).date();
    let span = seconds(end, start);
    let month = f64::from(date.days_in_month()) * 86_400.0;
    let year = f64::from(date.days_in_year()) * 86_400.0;
    [month, year]
        .into_iter()
        .any(|period| span >= period - 86_400.0 && span <= period)
}

pub(super) fn recency(unit: &RecallRankUnit, now: Timestamp, config: &HindsightConfig) -> f64 {
    let decay = |at| {
        let days = seconds(now, at) / 86_400.0;
        match config.recency_decay_function.as_str() {
            "none" => 0.5,
            "exponential" => 0.5_f64.powf(days.max(0.0) / config.recency_decay_halflife_days),
            _ => (1.0 - days / config.recency_decay_linear_window_days).clamp(0.1, 1.0),
        }
    };
    if let (Some(start), Some(end)) = (unit.occurred_start, unit.occurred_end)
        && coarse(start, end)
    {
        return decay(end).min(0.5);
    }
    effective(unit).map_or(0.5, decay)
}

pub(super) fn proximity(
    start: Option<Timestamp>,
    end: Option<Timestamp>,
    mentioned: Option<Timestamp>,
    window: TemporalWindow,
) -> Option<f64> {
    let at = match (start, end) {
        (Some(start), Some(end)) => {
            if start <= window.end && end >= window.start {
                return Some(1.0);
            }
            if end < window.start { end } else { start }
        }
        _ => start.or(end).or(mentioned)?,
    };
    if at >= window.start && at <= window.end {
        return Some(1.0);
    }
    let half = seconds(window.end, window.start) / 2.0;
    let edge = if at < window.start {
        window.start
    } else {
        window.end
    };
    Some(if half <= 0.0 {
        0.0
    } else {
        1.0 - (seconds(at, edge).abs() / half).min(1.0)
    })
}

pub(super) fn combined(
    base: f64,
    unit: &RecallRankUnit,
    now: Timestamp,
    temporal: Option<f64>,
    config: &HindsightConfig,
) -> f64 {
    let proof = unit
        .proof_count
        .filter(|&n| n >= 1)
        .map_or(0.5, |n| (0.5 + f64::from(n).ln() / 10.0).min(1.0));
    base * (1.0 + config.recency_alpha * (recency(unit, now, config) - 0.5))
        * (1.0 + 0.2 * (temporal.unwrap_or(0.5) - 0.5))
        * (1.0 + 0.1 * (proof - 0.5))
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(super) fn coverage(
    pool: Vec<TemporalCandidate>,
    window: TemporalWindow,
    limit: usize,
) -> Vec<TemporalCandidate> {
    if pool.len() <= limit {
        return pool;
    }
    let span = seconds(window.end, window.start);
    let mut buckets = [0_usize; 8];
    let mut ranked: Vec<_> = pool
        .into_iter()
        .map(|row| {
            let date = row.occurred_start.or(row.mentioned_at).or(row.occurred_end);
            let bucket = if span > 0.0 {
                date.map_or(0, |at| {
                    (8.0 * seconds(at, window.start) / span).clamp(0.0, 7.0) as usize
                })
            } else {
                0
            };
            let tier = buckets[bucket];
            buckets[bucket] += 1;
            (tier, row)
        })
        .collect();
    // Stable sorting retains the similarity order within each tier.
    ranked.sort_by_key(|(tier, _)| *tier);
    ranked.into_iter().take(limit).map(|(_, row)| row).collect()
}

pub(super) struct Ranked {
    pub fused: Fused,
    pub unit: RecallRankUnit,
}

pub(super) fn prefer_observations(items: &mut Vec<Ranked>) {
    let sources: HashSet<_> = items
        .iter()
        .filter(|item| item.unit.fact_type == hs_core::types::FactType::Observation)
        .flat_map(|item| item.unit.source_memory_ids.iter().flatten().copied())
        .collect();
    items.retain(|item| {
        item.unit.fact_type == hs_core::types::FactType::Observation
            || !sources.contains(&item.fused.id)
    });
}

/// Pack complete facts, skipping oversized ones and returning the first whole if none fit.
pub(super) fn pack(items: &[Ranked], encoding: Encoding, budget: usize) -> Vec<bool> {
    let mut selected = vec![false; items.len()];
    if budget == 0 {
        return selected;
    }
    let mut remaining = budget;
    let mut any_fit = false;
    for (item, keep) in items.iter().zip(&mut selected) {
        if let Some(count) = encoding.count_at_most(&item.unit.text, remaining) {
            *keep = true;
            any_fit = true;
            remaining -= count;
        }
    }
    if !any_fit && let Some(first) = selected.first_mut() {
        *first = true;
    }
    selected
}

/// Keep large fact-token scans off the async executor. Move the ranking pool
/// to a bounded worker and return it with its selection to avoid copying text.
pub(super) async fn pack_owned(
    items: Vec<Ranked>,
    encoding: Encoding,
    budget: usize,
    slots: &Arc<Semaphore>,
) -> hs_core::Result<(Vec<Ranked>, Vec<bool>)> {
    let bytes = items
        .iter()
        .map(|item| item.unit.text.len())
        .fold(0_usize, usize::saturating_add);
    if budget == 0 || bytes <= BLOCKING_PACK_BYTES {
        let packed = pack(&items, encoding, budget);
        return Ok((items, packed));
    }
    let permit = slots
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| hs_core::Error::Cancelled)?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let packed = pack(&items, encoding, budget);
        (items, packed)
    })
    .await
    .map_err(|error| anyhow::Error::from(error).into())
}

pub(super) enum RankingOutput {
    Rrf,
    Interleave,
    Model(RerankResult),
}

impl RankingOutput {
    pub(super) fn provider(&self) -> &str {
        match self {
            Self::Rrf => "rrf",
            Self::Interleave => "interleave",
            Self::Model(result) => &result.provider,
        }
    }
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn apply_scores(
    items: &mut Vec<Ranked>,
    output: &RankingOutput,
    now: Timestamp,
    floors: super::MinScores,
    config: &HindsightConfig,
    window: Option<TemporalWindow>,
    boosts: &Boosts,
) -> hs_core::Result<()> {
    let (kind, scores) = match output {
        RankingOutput::Interleave => {
            items.sort_by(|a, b| b.fused.rrf.total_cmp(&a.fused.rrf));
            items.retain_mut(|item| {
                item.fused.scores.reranker = None;
                item.fused.scores.r#final = item.fused.rrf;
                floors.reranker.is_none_or(|floor| 0.0 >= floor)
                    && floors.r#final.is_none_or(|floor| item.fused.rrf >= floor)
            });
            return Ok(());
        }
        RankingOutput::Rrf => (ScoreKind::Passthrough, &[][..]),
        RankingOutput::Model(result) => (result.kind, result.scores.as_slice()),
    };
    let passthrough = kind == ScoreKind::Passthrough;
    let decision = kind == ScoreKind::Rank;
    if !passthrough
        && (scores.len() != items.len() || scores.iter().any(|score| !(0.0..=1.0).contains(score)))
    {
        return Err(hs_core::Error::Upstream(
            "Reranker returned invalid candidate scores".into(),
        ));
    }
    if passthrough {
        items.sort_by(|a, b| b.fused.rrf.total_cmp(&a.fused.rrf));
    }
    let denominator = items.len().saturating_sub(1).max(1) as f64;
    let mut index = 0;
    items.retain_mut(|item| {
        let score = if passthrough {
            1.0 - 0.9 * index as f64 / denominator
        } else {
            f64::from(scores[index])
        };
        index += 1;
        if (decision && score <= 0.0)
            || floors
                .reranker
                .is_some_and(|floor| !decision && score < floor)
        {
            return false;
        }
        item.fused.scores.reranker = (!decision && !passthrough).then_some(score);
        item.fused.scores.r#final = if decision {
            score
        } else {
            let unit = &item.unit;
            let temporal = if item.fused.ranks[3].is_some() {
                window.map(|window| {
                    proximity(
                        unit.occurred_start,
                        unit.occurred_end,
                        unit.mentioned_at,
                        window,
                    )
                    .unwrap_or(0.3)
                })
            } else {
                None
            };
            combined(score, unit, now, temporal, config)
                + if passthrough {
                    0.0
                } else {
                    additive(&item.fused, boosts)
                }
        };
        floors
            .r#final
            .is_none_or(|floor| item.fused.scores.r#final >= floor)
    });
    items.sort_by(|a, b| b.fused.scores.r#final.total_cmp(&a.fused.scores.r#final));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hs_core::types::FactType;
    use uuid::Uuid;

    fn hit(id: Uuid, source: RecallSource, score: f64) -> RecallCandidate {
        RecallCandidate {
            id,
            fact_type: FactType::World,
            source,
            score,
        }
    }

    fn unit(id: Uuid, text: &str) -> Ranked {
        let now: Timestamp = "2025-01-01T00:00:00Z".parse().unwrap();
        let unit = RecallRankUnit {
            id,
            fact_type: FactType::World,
            text: text.into(),
            context: None,
            occurred_start: None,
            occurred_end: None,
            mentioned_at: None,
            updated_at: now,
            tags: Vec::new(),
            proof_count: None,
            source_memory_ids: None,
            chunk_hint: None,
        };
        Ranked {
            fused: Fused {
                id,
                ranks: [None; 4],
                rrf: 0.0,
                scores: RecallScores::default(),
            },
            unit,
        }
    }

    #[tokio::test]
    async fn owned_packing_preserves_selection_on_both_paths() {
        let slots = Arc::new(Semaphore::new(1));
        for text in ["fact".to_owned(), "long text 中文 ".repeat(24_000)] {
            let items = vec![unit(Uuid::new_v4(), &text), unit(Uuid::new_v4(), "fits")];
            let expected = pack(&items, Encoding::O200kBase, 4);
            let ids: Vec<_> = items.iter().map(|item| item.fused.id).collect();
            let (items, actual) = pack_owned(items, Encoding::O200kBase, 4, &slots)
                .await
                .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(
                items.iter().map(|item| item.fused.id).collect::<Vec<_>>(),
                ids
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "release-mode concurrent token packing benchmark"]
    async fn concurrent_pack_benchmark() {
        use futures_util::future::join_all;
        use std::time::{Duration, Instant};
        for (label, text, count) in [
            ("short", "ordinary fact".repeat(8), 60),
            ("long uncut", "x".repeat(8192), 64),
        ] {
            let slots = Arc::new(Semaphore::new(2));
            let encoding = Encoding::O200kBase;
            let expected = pack(
                &(0..count)
                    .map(|_| unit(Uuid::new_v4(), &text))
                    .collect::<Vec<_>>(),
                encoding,
                16,
            );
            let mut elapsed = [Vec::new(), Vec::new()];
            let mut stalls = [Vec::new(), Vec::new()];
            for trial in 0..8 {
                for which in [trial % 2, 1 - trial % 2] {
                    let requests: Vec<_> = (0..4)
                        .map(|_| {
                            (0..count)
                                .map(|_| unit(Uuid::new_v4(), &text))
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    let (done, mut stop) = tokio::sync::oneshot::channel::<()>();
                    let heartbeat = tokio::spawn(async move {
                        let mut last = Instant::now();
                        let mut peak = Duration::ZERO;
                        loop {
                            tokio::select! {
                                () = tokio::time::sleep(Duration::from_millis(1)) => {
                                    peak = peak.max(last.elapsed());
                                    last = Instant::now();
                                }
                                _ = &mut stop => return peak.max(last.elapsed()),
                            }
                        }
                    });
                    tokio::task::yield_now().await;
                    let start = Instant::now();
                    let result = join_all(requests.into_iter().map(|items| {
                        let slots = &slots;
                        async move {
                            if which == 0 {
                                pack(&items, encoding, 16)
                            } else {
                                pack_owned(items, encoding, 16, slots).await.unwrap().1
                            }
                        }
                    }))
                    .await;
                    elapsed[which].push(start.elapsed().as_secs_f64() * 1000.0);
                    done.send(()).unwrap();
                    stalls[which].push(heartbeat.await.unwrap().as_secs_f64() * 1000.0);
                    assert!(result.iter().all(|selection| *selection == expected));
                }
            }
            for samples in elapsed.iter_mut().chain(stalls.iter_mut()) {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "four concurrent {label} recall pools: elapsed {:.3} ms -> {:.3} ms; heartbeat gap {:.3} ms -> {:.3} ms",
                elapsed[0][4], elapsed[1][4], stalls[0][4], stalls[1][4]
            );
        }
    }

    #[test]
    fn stable_fusion_and_arm_scores() {
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        let c = Uuid::new_v4();
        let rows = vec![
            hit(a, RecallSource::Semantic, 0.9),
            hit(b, RecallSource::Semantic, 0.7),
            hit(b, RecallSource::Keyword, 3.0),
            hit(a, RecallSource::Keyword, 2.0),
            hit(c, RecallSource::Graph, 0.8),
        ];
        let fused = fuse(rows.clone(), false, 0);
        assert_eq!(
            fused.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![a, b, c]
        );
        assert!((fused[0].rrf - (1.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-12);
        assert_eq!(fused[0].scores.semantic, Some(0.9));
        assert_eq!(fused[2].scores.keyword, None);
        let fused = fuse(rows, true, 1);
        assert_eq!(
            fused.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![a, b, c]
        );
        assert_eq!(fused[0].rrf, 3.0);
    }

    #[test]
    fn strategy_boost_protects_graph_head_and_decays() {
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        let mut fused = fuse(
            vec![
                hit(a, RecallSource::Semantic, 0.9),
                hit(b, RecallSource::Graph, 0.8),
            ],
            false,
            0,
        );
        let config: HindsightConfig =
            serde_json::from_value(serde_json::json!({"recall_strategy_boosts":{"graph":"high"}}))
                .unwrap();
        let boosts = Boosts::from_config(&config);
        trim(&mut fused, 1, &boosts);
        assert_eq!(fused[0].id, b);
        assert!((additive(&fused[0], &boosts) - 0.5).abs() < 1e-12);
    }

    fn full_trim(items: &mut Vec<Fused>, cap: usize, boosts: &Boosts) {
        let mut keyed: Vec<_> = items
            .drain(..)
            .map(|item| (boosted_score(&item, boosts), item))
            .collect();
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
        items.extend(keyed.into_iter().take(cap).map(|(_, item)| item));
    }

    #[allow(clippy::cast_precision_loss)]
    fn trim_fixture(count: usize) -> Vec<Fused> {
        (0..count)
            .map(|index| {
                // Repeated keys exercise both the original RRF order and stable ties.
                let rank = index % 300 + 1;
                Fused {
                    id: Uuid::from_u128(index as u128),
                    ranks: [Some(rank), None, Some(rank / 3 + 1), None],
                    rrf: 1.0 / (60.0 + rank as f64),
                    scores: RecallScores::default(),
                }
            })
            .collect()
    }

    #[test]
    fn partial_trim_preserves_stable_full_sort_order() {
        let boosts = Boosts([(2.0, 0.05), (1.0, 0.0), (8.0, 0.5), (1.0, 0.0)]);
        let items = trim_fixture(1_200);
        for cap in [0, 1, 25, 300, 1199, 1200] {
            let mut expected = items.clone();
            let mut actual = items.clone();
            full_trim(&mut expected, cap, &boosts);
            trim(&mut actual, cap, &boosts);
            if cap == items.len() {
                expected = items.clone();
            }
            assert_eq!(
                actual.iter().map(|item| item.id).collect::<Vec<_>>(),
                expected.iter().map(|item| item.id).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    #[ignore = "release-mode ranking benchmark"]
    fn partial_trim_benchmark() {
        use std::{hint::black_box, time::Instant};
        let boosts = Boosts([(2.0, 0.05), (1.0, 0.0), (8.0, 0.5), (1.0, 0.0)]);
        for count in [1_200, 12_000] {
            let items = trim_fixture(count);
            let mut samples = [Vec::new(), Vec::new()];
            for iteration in 0..20 {
                for which in [iteration % 2, 1 - iteration % 2] {
                    let mut rows = items.clone();
                    let start = Instant::now();
                    if which == 0 {
                        full_trim(&mut rows, 300, &boosts);
                    } else {
                        trim(&mut rows, 300, &boosts);
                    }
                    black_box(rows);
                    samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            for sample in &mut samples {
                sample.sort_by(f64::total_cmp);
            }
            println!(
                "trim {count} -> 300: {:.3} ms -> {:.3} ms",
                samples[0][10], samples[1][10]
            );
        }
    }

    fn fusion_fixture(count: usize) -> Vec<RecallCandidate> {
        (0..count)
            .flat_map(|index| {
                let id = Uuid::from_u128(index as u128);
                let score = f64::from(u32::try_from(index % 129).unwrap()) / 129.0;
                [
                    hit(id, RecallSource::Semantic, score),
                    hit(
                        Uuid::from_u128((index + count / 2) as u128),
                        RecallSource::Graph,
                        score,
                    ),
                    hit(id, RecallSource::Keyword, score * 0.5),
                ]
            })
            .collect()
    }

    #[test]
    fn fused_top_k_matches_previous_order() {
        let mut rows = fusion_fixture(500);
        rows.push(rows[0].clone());
        let active = Boosts([(2.0, 0.05), (1.0, 0.0), (8.0, 0.5), (1.0, 0.0)]);
        let plain = Boosts([(1.0, 0.0); 4]);
        for interleave in [false, true] {
            for source_cap in [0, 50] {
                for cap in [0, 1, 25, 300, 1000] {
                    for boosts in [&active, &plain] {
                        let mut original = fuse(rows.clone(), interleave, source_cap);
                        let count = original.len();
                        trim(&mut original, cap, boosts);
                        let (selected, total) =
                            fuse_and_trim(rows.clone(), interleave, source_cap, cap, boosts);
                        assert_eq!(count, total);
                        assert_eq!(
                            original
                                .iter()
                                .map(|f| (f.id, f.ranks, f.rrf))
                                .collect::<Vec<_>>(),
                            selected
                                .iter()
                                .map(|f| (f.id, f.ranks, f.rrf))
                                .collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "release-mode fusion benchmark"]
    fn fused_top_k_benchmark() {
        use std::{hint::black_box, time::Instant};
        let rows = fusion_fixture(8_000);
        for (label, boosts) in [
            ("plain", Boosts([(1.0, 0.0); 4])),
            (
                "boosted",
                Boosts([(2.0, 0.05), (1.0, 0.0), (8.0, 0.5), (1.0, 0.0)]),
            ),
        ] {
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..20 {
                for which in [trial % 2, 1 - trial % 2] {
                    let input = rows.clone();
                    let start = Instant::now();
                    if which == 0 {
                        let mut output = fuse(input, false, 0);
                        trim(&mut output, 300, &boosts);
                        black_box(output);
                    } else {
                        black_box(fuse_and_trim(input, false, 0, 300, &boosts));
                    }
                    times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            for sample in &mut times {
                sample.sort_by(f64::total_cmp);
            }
            println!(
                "fusion + top-K {label}: {:.3} ms -> {:.3} ms",
                times[0][10], times[1][10]
            );
        }
    }

    #[test]
    fn coarse_recency_overlap_and_proof_boost() {
        let now = "2025-01-15T00:00:00Z".parse().unwrap();
        let mut item = unit(Uuid::new_v4(), "test");
        item.unit.occurred_start = Some("2025-01-01T00:00:00Z".parse().unwrap());
        item.unit.occurred_end = Some("2025-01-31T00:00:00Z".parse().unwrap());
        let mut config = HindsightConfig::default();
        assert!((recency(&item.unit, now, &config) - 0.5).abs() < 1e-12);
        let window = TemporalWindow {
            start: "2025-01-12T00:00:00Z".parse().unwrap(),
            end: now,
        };
        assert_eq!(
            proximity(
                item.unit.occurred_start,
                item.unit.occurred_end,
                None,
                window
            ),
            Some(1.0)
        );
        item.unit.proof_count = Some(150);
        assert!((combined(1.0, &item.unit, now, Some(1.0), &config) - 1.155).abs() < 1e-12);
        item.unit.occurred_end = None;
        config.recency_decay_function = "exponential".into();
        assert!((recency(&item.unit, now, &config) - 0.5_f64.powf(14.0 / 90.0)).abs() < 1e-12);
        config.recency_decay_function = "none".into();
        assert!((recency(&item.unit, now, &config) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn pack_skips_oversize_and_keeps_first_if_none_fit() {
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        let items = vec![
            unit(a, "a very long memory that exceeds the token budget"),
            unit(b, "short"),
        ];
        let encoding = Encoding::O200kBase;
        assert_eq!(pack(&items, encoding, 1), vec![false, true]);
        assert_eq!(pack(&items[..1], encoding, 1), vec![true]);
        assert_eq!(pack(&items, encoding, 0), vec![false, false]);
        let empty = vec![unit(a, "x"), unit(b, "too long"), unit(Uuid::new_v4(), "")];
        assert_eq!(pack(&empty, encoding, 1), vec![true, false, true]);
    }
    #[test]
    fn temporal_coverage_prefers_distinct_slices() {
        let dates = [
            "2025-01-01T00:00:00Z",
            "2025-01-01T01:00:00Z",
            "2025-01-02T00:00:00Z",
            "2025-01-08T00:00:00Z",
        ];
        let pool: Vec<_> = dates
            .iter()
            .map(|date| TemporalCandidate {
                candidate: hit(Uuid::new_v4(), RecallSource::Temporal, 1.0),
                occurred_start: Some(date.parse().unwrap()),
                occurred_end: None,
                mentioned_at: None,
                parent: None,
                weight: 1.0,
            })
            .collect();
        let ids: Vec<_> = pool.iter().map(|row| row.candidate.id).collect();
        let selected = coverage(
            pool,
            TemporalWindow {
                start: dates[0].parse().unwrap(),
                end: "2025-01-09T00:00:00Z".parse().unwrap(),
            },
            3,
        );
        assert_eq!(
            selected
                .iter()
                .map(|row| row.candidate.id)
                .collect::<Vec<_>>(),
            vec![ids[0], ids[2], ids[3]]
        );
    }
    #[test]
    fn decision_rank_semantics_do_not_depend_on_provider_name() {
        let first = Uuid::new_v4();
        let second = Uuid::new_v4();
        let mut items = vec![unit(first, "first"), unit(second, "second")];
        let config = HindsightConfig::default();
        let boosts = Boosts::from_config(&config);
        let output = RankingOutput::Model(RerankResult {
            provider: "custom-rank".into(),
            scores: vec![0.0, 1.0],
            normalized: true,
            kind: ScoreKind::Rank,
        });
        apply_scores(
            &mut items,
            &output,
            "2025-01-01T00:00:00Z".parse().unwrap(),
            super::super::MinScores::default(),
            &config,
            None,
            &boosts,
        )
        .unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].unit.id, second);
        assert_eq!(items[0].fused.scores.reranker, None);
        assert_eq!(items[0].fused.scores.r#final, 1.0);
    }
}
