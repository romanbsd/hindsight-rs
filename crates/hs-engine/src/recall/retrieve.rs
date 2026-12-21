use std::{
    collections::{HashMap, VecDeque, hash_map::Entry},
    time::Duration,
};

use futures_util::{StreamExt, TryStreamExt, stream};
use hs_core::{
    Result,
    config::HindsightConfig,
    types::{FactType, MemoryId},
};
use hs_store::{
    PgStore, Schema,
    recall::{
        CombinedRecall, LinkExpansion, RecallCandidate, RecallFilter, RecallSource,
        TemporalCandidate, TemporalQuery, retryable_recall_error,
    },
};

use super::{Parameters, TemporalWindow, rank};

const GRAPH_SEED_LIMIT: usize = 20;
const TEMPORAL_POOL_LIMIT: i64 = 60;
const TEMPORAL_ENTRY_LIMIT: usize = 10;
const TEMPORAL_FRONTIER_LIMIT: usize = 20;
const TEMPORAL_MAX_ROUNDS: usize = 5;

pub(super) struct Search<'a> {
    pub store: &'a PgStore,
    pub schema: &'a Schema<'a>,
    pub bank: &'a str,
    pub config: &'a HindsightConfig,
    pub params: &'a Parameters,
    pub embedding: &'a [f32],
    pub filter: &'a RecallFilter,
    pub window: Option<TemporalWindow>,
}

impl Search<'_> {
    // D-079: retry only retry-safe database retrieval reads.
    pub async fn retrieve(&self) -> Result<Vec<RecallCandidate>> {
        for attempt in 0..3 {
            match self.once().await {
                Err(error) if attempt < 2 && retryable_recall_error(&error) => {
                    tracing::debug!(
                        attempt,
                        "Retrying recall retrieval after transient database error"
                    );
                    tokio::time::sleep(Duration::from_millis(100 << attempt)).await;
                }
                result => return result,
            }
        }
        unreachable!("the final attempt always returns")
    }

    async fn once(&self) -> Result<Vec<RecallCandidate>> {
        let dense_and_graph = async {
            let min_semantic = self
                .params
                .floors
                .semantic
                .unwrap_or(self.config.semantic_min_similarity);
            // Graph entry points have their own similarity floor. A caller's
            // stricter semantic floor must not turn otherwise-seeded facts into
            // graph neighbors (and thereby reintroduce those filtered facts).
            let fetch_floor = if self.config.enable_graph_retrieval {
                min_semantic.min(self.config.graph_seed_min_similarity)
            } else {
                min_semantic
            };
            let mut rows = self
                .store
                .semantic_bm25_capped(
                    self.schema,
                    self.bank,
                    &CombinedRecall {
                        embedding: Some(self.embedding),
                        text: self
                            .config
                            .enable_text_search
                            .then_some(self.params.query.as_str()),
                        fact_types: &self.params.types,
                        filter: self.filter,
                        limit_per_type: self.params.budget,
                        min_semantic: fetch_floor,
                        min_keyword: self
                            .params
                            .floors
                            .keyword
                            .unwrap_or(self.config.bm25_min_score),
                    },
                    self.params.source_cap,
                    if self.config.enable_graph_retrieval {
                        GRAPH_SEED_LIMIT
                    } else {
                        0
                    },
                )
                .await?;
            if !self.config.enable_graph_retrieval {
                return Ok(rows);
            }
            let graphs = self.expand_graph(&rows).await?;
            if fetch_floor < min_semantic {
                rows.retain(|row| {
                    row.source != RecallSource::Semantic || row.score >= min_semantic
                });
            }
            if usize::try_from(self.params.budget).unwrap_or_default() < GRAPH_SEED_LIMIT {
                let mut semantic_counts = HashMap::new();
                rows.retain(|row| {
                    if row.source != RecallSource::Semantic {
                        return true;
                    }
                    let count = semantic_counts.entry(row.fact_type).or_insert(0);
                    if *count >= self.params.budget {
                        return false;
                    }
                    *count += 1;
                    true
                });
            }
            rows.extend(graphs.into_iter().flatten());
            Ok::<_, hs_core::Error>(rows)
        };
        let temporal = async {
            let Some(window) = self.window else {
                return Ok(Vec::new());
            };
            self.temporal(window).await
        };
        let (mut rows, dates) = tokio::try_join!(dense_and_graph, temporal)?;
        rows.extend(dates);
        Ok(rows)
    }

    async fn expand_graph(&self, rows: &[RecallCandidate]) -> Result<Vec<Vec<RecallCandidate>>> {
        let timeout = Duration::try_from_secs_f64(self.config.link_expansion_timeout)
            .map_err(|_| hs_core::Error::BadRequest("Invalid link expansion timeout".into()))?;
        stream::iter(self.params.types.iter().copied())
            .map(|fact_type| {
                let seeds: Vec<_> = rows
                    .iter()
                    .filter(|row| {
                        row.source == RecallSource::Semantic
                            && row.fact_type == fact_type
                            && row.score >= self.config.graph_seed_min_similarity
                    })
                    .take(GRAPH_SEED_LIMIT)
                    .map(|row| row.id)
                    .collect();
                async move {
                    let mut graph = self
                        .store
                        .link_expansion_with_timeout(
                            self.schema,
                            self.bank,
                            &LinkExpansion {
                                seeds: &seeds,
                                fact_type,
                                per_entity_limit: self.config.link_expansion_per_entity_limit,
                                limit: self.params.budget,
                                filter: self.filter,
                            },
                            timeout,
                        )
                        .await?;
                    if self.params.source_cap > 0 {
                        graph.truncate(self.params.source_cap);
                    }
                    Ok::<_, hs_core::Error>(graph)
                }
            })
            .buffered(3)
            .try_collect()
            .await
    }

    async fn temporal(&self, window: TemporalWindow) -> Result<Vec<RecallCandidate>> {
        let query = TemporalQuery {
            start: window.start,
            end: window.end,
            embedding: self.embedding,
            min_similarity: self.config.temporal_semantic_min_similarity,
            limit: TEMPORAL_POOL_LIMIT,
            filter: self.filter,
        };
        let mut pools = group_temporal(
            self.store
                .temporal_pools(self.schema, self.bank, &query, &self.params.types)
                .await?,
        );
        let mut walks: Vec<_> = self
            .params
            .types
            .iter()
            .map(|&fact_type| {
                let pool = pools.remove(&fact_type).unwrap_or_default();
                TemporalWalk::new(
                    fact_type,
                    rank::coverage(pool, window, TEMPORAL_ENTRY_LIMIT),
                    window,
                )
            })
            .collect();
        let budget = usize::try_from(self.params.budget).unwrap_or_default();
        for _ in 0..TEMPORAL_MAX_ROUNDS {
            let batch: Vec<_> = walks
                .iter_mut()
                .flat_map(|walk| walk.batch(budget))
                .collect();
            if batch.is_empty() {
                break;
            }
            let mut neighbors = group_temporal(
                self.store
                    .temporal_neighbor_batch(self.schema, self.bank, &query, &batch)
                    .await?,
            );
            for walk in &mut walks {
                if let Some(rows) = neighbors.remove(&walk.fact_type) {
                    walk.advance(rows, budget, window);
                }
            }
        }
        Ok(walks
            .into_iter()
            .flat_map(|mut walk| {
                if self.params.source_cap > 0 && walk.results.len() > self.params.source_cap {
                    // Propagation uses the full traversal budget; only the finished
                    // arm's output is capped, preserving original tie order.
                    walk.results.sort_by(|a, b| b.score.total_cmp(&a.score));
                    walk.results.truncate(self.params.source_cap);
                }
                walk.results
            })
            .collect())
    }
}

fn group_temporal(rows: Vec<TemporalCandidate>) -> HashMap<FactType, Vec<TemporalCandidate>> {
    let mut groups = HashMap::<_, Vec<_>>::new();
    for row in rows {
        groups.entry(row.candidate.fact_type).or_default().push(row);
    }
    groups
}

struct TemporalWalk {
    fact_type: FactType,
    visited: HashMap<MemoryId, f64>,
    frontier: VecDeque<MemoryId>,
    results: Vec<RecallCandidate>,
}

impl TemporalWalk {
    fn new(fact_type: FactType, entries: Vec<TemporalCandidate>, window: TemporalWindow) -> Self {
        let mut walk = Self {
            fact_type,
            visited: HashMap::new(),
            frontier: VecDeque::new(),
            results: Vec::new(),
        };
        for mut entry in entries {
            entry.candidate.score = rank::proximity(
                entry.occurred_start,
                entry.occurred_end,
                entry.mentioned_at,
                window,
            )
            .unwrap_or(0.5);
            walk.visited.insert(entry.candidate.id, 1.0);
            walk.frontier.push_back(entry.candidate.id);
            walk.results.push(entry.candidate);
        }
        walk
    }

    fn batch(&mut self, budget: usize) -> impl Iterator<Item = (MemoryId, FactType)> + '_ {
        let size = if self.results.len() >= budget {
            0
        } else {
            self.frontier.len().min(TEMPORAL_FRONTIER_LIMIT)
        };
        self.frontier.drain(..size).map(|id| (id, self.fact_type))
    }

    fn advance(
        &mut self,
        neighbors: Vec<TemporalCandidate>,
        budget: usize,
        window: TemporalWindow,
    ) {
        let mut best: HashMap<MemoryId, (f64, TemporalCandidate)> = HashMap::new();
        for row in neighbors {
            if self.visited.contains_key(&row.candidate.id) {
                continue;
            }
            let propagated = row
                .parent
                .and_then(|parent| self.visited.get(&parent))
                .copied()
                .unwrap_or(0.5)
                * row.weight
                * 0.7;
            match best.entry(row.candidate.id) {
                Entry::Vacant(hit) => {
                    hit.insert((propagated, row));
                }
                Entry::Occupied(mut hit) if propagated > hit.get().0 => {
                    hit.insert((propagated, row));
                }
                Entry::Occupied(_) => {}
            }
        }
        let mut best: Vec<_> = best.into_values().collect();
        best.sort_by(|(a, ar), (b, br)| b.total_cmp(a).then(ar.candidate.id.cmp(&br.candidate.id)));
        for (propagated, mut row) in best
            .into_iter()
            .take(budget.saturating_sub(self.results.len()))
        {
            let proximity = rank::proximity(
                row.occurred_start,
                row.occurred_end,
                row.mentioned_at,
                window,
            )
            .unwrap_or(0.3);
            let score = propagated.max(proximity);
            self.visited.insert(row.candidate.id, score);
            if score > 0.2 {
                self.frontier.push_back(row.candidate.id);
            }
            row.candidate.score = score;
            self.results.push(row.candidate);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn temporal_walk_keeps_best_path_and_respects_its_budget() {
        let ids: Vec<_> = (0..4).map(|_| Uuid::new_v4()).collect();
        let window = TemporalWindow {
            start: "2025-01-01T00:00:00Z".parse().unwrap(),
            end: "2025-01-02T00:00:00Z".parse().unwrap(),
        };
        let row = |id, parent, weight, date| TemporalCandidate {
            candidate: RecallCandidate {
                id,
                fact_type: FactType::World,
                source: RecallSource::Temporal,
                score: 1.0,
            },
            occurred_start: Some(date),
            occurred_end: None,
            mentioned_at: None,
            parent,
            weight,
        };
        let mut walk = TemporalWalk::new(
            FactType::World,
            vec![
                row(ids[0], None, 1.0, window.start),
                row(ids[1], None, 1.0, window.start),
            ],
            window,
        );
        assert_eq!(
            walk.batch(3).collect::<Vec<_>>(),
            vec![(ids[0], FactType::World), (ids[1], FactType::World)]
        );
        let outside = "2025-01-05T00:00:00Z".parse().unwrap();
        walk.advance(
            vec![
                row(ids[2], Some(ids[0]), 0.3, outside),
                row(ids[2], Some(ids[1]), 0.8, outside),
                row(ids[2], Some(ids[0]), 0.5, outside),
                row(ids[3], Some(ids[0]), 0.4, outside),
                row(ids[0], Some(ids[1]), 1.0, outside),
            ],
            3,
            window,
        );
        assert_eq!(walk.results.len(), 3);
        assert_eq!(walk.results[2].id, ids[2]);
        assert!((walk.results[2].score - 0.56).abs() < 1e-12);
        assert!(walk.batch(3).next().is_none());
        assert!(!walk.visited.contains_key(&ids[3]));
    }
}
