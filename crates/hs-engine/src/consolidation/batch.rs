//! Prepare an observation scope pass outside database locks, then commit it atomically.
use super::{BatchIndex, Unit};
use super::{
    RoundDelta, Run,
    llm::{BatchError, BatchResult, Calls},
    normalize::{Actions, AnswerContext, Write},
    prompt,
    scope::ScopeSettings,
};
use futures_util::{StreamExt, stream};
use hs_core::{
    Error, Result,
    config::HindsightConfig,
    types::{FactType, MemoryId},
};
use hs_store::{
    ConsolidationEvidence, ConsolidationProbe, ConsolidationSearch, ConsolidationTwinProbe,
    NewUnit, ObservationRewrite, PgStore, Vector, recall::RecallSource,
};
use indexmap::{IndexMap, IndexSet};
use jiff::tz::TimeZone;
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct Pool {
    observations: Vec<Unit>,
    closest: Arc<HashMap<MemoryId, Vec<MemoryId>>>,
    index: Arc<BatchIndex>,
}

struct PreparedWrite {
    target: Option<MemoryId>,
    unit: NewUnit,
}
struct Prepared {
    writes: Vec<PreparedWrite>,
    deleted: Vec<MemoryId>,
    reset: Vec<MemoryId>,
}

struct EncodedWrites {
    creates: hs_store::EncodedFactBatch<'static>,
    updates: hs_store::EncodedObservationRewrites<'static>,
    entities: Vec<Vec<hs_core::types::EntityId>>,
    create_count: u64,
    update_count: u64,
    history: Vec<hs_store::ObservationHistoryChange>,
}

fn prepared_write_bytes(writes: &[PreparedWrite]) -> usize {
    writes
        .iter()
        .map(|write| {
            let unit = &write.unit;
            unit.text
                .len()
                .saturating_add(
                    unit.embedding
                        .as_ref()
                        .map_or(0, |vector| std::mem::size_of_val(vector.as_slice())),
                )
                .saturating_add(std::mem::size_of_val(unit.source_memory_ids.as_slice()))
                .saturating_add(
                    unit.tags
                        .iter()
                        .map(String::len)
                        .fold(0usize, usize::saturating_add),
                )
        })
        .fold(0usize, usize::saturating_add)
}

fn encode_writes(
    store: &PgStore,
    bank: &str,
    writes: Vec<PreparedWrite>,
    history_limit: Option<i64>,
) -> Result<EncodedWrites> {
    let (updates, creates): (Vec<_>, Vec<_>) =
        writes.into_iter().partition(|write| write.target.is_some());
    let create_count = u64::try_from(creates.len()).map_err(anyhow::Error::from)?;
    let update_count = u64::try_from(updates.len()).map_err(anyhow::Error::from)?;
    let rows: Vec<_> = creates
        .iter()
        .map(|write| hs_store::FactWrite::from(&write.unit))
        .collect();
    let batch = hs_store::FactBatch::observations(&rows)?;
    let encoded_creates = store.encode_fact_batch(bank, &batch)?.into_owned();
    let rewrites: Vec<_> = updates
        .iter()
        .filter_map(|write| {
            write.target.map(|id| ObservationRewrite {
                id,
                unit: &write.unit,
            })
        })
        .collect();
    let encoded_updates = store
        .encode_observation_rewrites(bank, &rewrites, history_limit)?
        .into_owned();
    let mut history = Vec::with_capacity(creates.len() + updates.len());
    let mut entities = Vec::with_capacity(creates.len());
    for (write, id) in creates.into_iter().zip(encoded_creates.ids()) {
        history.push(hs_store::ObservationHistoryChange {
            id: *id,
            sources: write.unit.source_memory_ids,
            kind: hs_store::ObservationHistoryKind::Created,
        });
        entities.push(write.unit.entity_ids);
    }
    for write in updates {
        if let Some(id) = write.target {
            history.push(hs_store::ObservationHistoryChange {
                id,
                sources: write.unit.source_memory_ids,
                kind: hs_store::ObservationHistoryKind::Updated,
            });
        }
    }
    Ok(EncodedWrites {
        creates: encoded_creates,
        updates: encoded_updates,
        entities,
        create_count,
        update_count,
        history,
    })
}

impl Run<'_> {
    pub async fn scope_pass(
        &self,
        facts: &[Unit],
        tags: &[String],
        settings: &ScopeSettings,
        final_pass: bool,
    ) -> BatchResult<(RoundDelta, Vec<MemoryId>)> {
        self.context.check_cancelled()?;
        // A deleted or edited fact must never be represented by an old answer.
        self.engine
            .store
            .check_consolidation_sources(self.schema, self.bank, facts)
            .await
            .map_err(|error| {
                if matches!(error, Error::Replan) {
                    BatchError::StaleSources
                } else {
                    BatchError::Fatal(error)
                }
            })?;
        let calls = Calls {
            slot: &self.engine.models.consolidation,
            config: self.config,
            context: self.context,
            permits: &self.engine.llm_slots,
            cpu_slots: &self.engine.cpu_slots,
        };
        let (
            Pool {
                mut observations,
                index,
                ..
            },
            mut actions,
        ) = self.scope_actions(facts, tags, settings, &calls).await?;
        let unaddressed = std::mem::take(&mut actions.unaddressed);
        let mut prepared = self
            .prepare(facts, tags, &mut observations, &index, actions, &calls)
            .await?;
        self.review_actions(&mut prepared).await?;
        drop(index);
        let accepted = if unaddressed.is_empty() {
            std::borrow::Cow::Borrowed(facts)
        } else {
            let omitted: HashSet<_> = unaddressed.iter().copied().collect();
            std::borrow::Cow::Owned(
                facts
                    .iter()
                    .filter(|fact| !omitted.contains(&fact.id))
                    .cloned()
                    .collect(),
            )
        };
        if accepted.is_empty() && prepared.writes.is_empty() && prepared.deleted.is_empty() {
            return Ok((RoundDelta::default(), unaddressed));
        }
        let delta = self
            .apply(
                &accepted,
                tags,
                &observations,
                prepared,
                final_pass,
                settings,
            )
            .await?;
        Ok((delta, unaddressed))
    }

    async fn scope_actions(
        &self,
        facts: &[Unit],
        tags: &[String],
        settings: &ScopeSettings,
        calls: &Calls<'_>,
    ) -> BatchResult<(Pool, Actions)> {
        let mut pool = self.pool(facts, tags, self.config).await?;
        let cap = self
            .scope_capacity(tags, settings.max_observations_per_scope)
            .await?;
        let triage = self
            .triage(
                facts,
                &pool.observations,
                &pool.closest,
                &pool.index,
                settings
                    .observations_mission
                    .as_ref()
                    .is_some_and(|mission| !mission.is_empty()),
            )
            .await?;
        let llm_facts = if triage.is_empty() {
            std::borrow::Cow::Borrowed(facts)
        } else {
            std::borrow::Cow::Owned(
                facts
                    .iter()
                    .filter(|fact| !triage.contains_key(&fact.id))
                    .cloned()
                    .collect(),
            )
        };
        let mut actions = if llm_facts.is_empty() {
            Actions::default()
        } else {
            // The prompt numbers only the facts sent to the writer. Restore
            // the full index before gathering the triaged and written evidence.
            let index = if triage.is_empty() {
                None
            } else {
                let llm_index = Arc::new(BatchIndex::new(&llm_facts, &pool.observations));
                Some(std::mem::replace(&mut pool.index, llm_index))
            };
            let (mut prompted, prompt) = self
                .prepare_prompt(&llm_facts, pool, settings, &self.zone, cap)
                .await?;
            let actions = calls
                .answer(
                    &prompt,
                    &AnswerContext {
                        facts: &llm_facts,
                        observations: &prompted.observations,
                        closest: &prompted.closest,
                        index: &prompted.index,
                        zone: &self.zone,
                        no_capacity: cap == Some(0),
                        scope_tags: tags,
                    },
                )
                .await?;
            if let Some(index) = index {
                prompted.index = index;
            }
            pool = prompted;
            actions
        };
        super::triage::apply(triage, &mut actions, &pool.observations, &pool.index);
        if let Some(cap) = cap {
            let mut available = usize::try_from(cap).unwrap_or_default();
            actions.writes.retain(|write| {
                if write.target.is_some() {
                    true
                } else if available > 0 {
                    available -= 1;
                    true
                } else {
                    false
                }
            });
        }
        Ok((pool, actions))
    }

    async fn scope_capacity(&self, tags: &[String], maximum: i64) -> Result<Option<i64>> {
        if tags.is_empty() || maximum < 0 {
            Ok(None)
        } else if maximum == 0 {
            Ok(Some(0))
        } else {
            let count = self
                .engine
                .store
                .consolidation_scope_count(self.schema, self.bank, tags, maximum)
                .await?;
            Ok(Some((maximum - count).max(0)))
        }
    }

    async fn review_actions(&self, prepared: &mut Prepared) -> BatchResult<()> {
        if let Some(validator) = self.engine.validator() {
            let actions = prepared
                .writes
                .iter()
                .map(|write| crate::ext::ReviewedAction {
                    target: write.target,
                    text: &write.unit.text,
                    tags: &write.unit.tags,
                })
                .collect::<Vec<_>>();
            if let Some(reviews) = validator
                .filter_consolidation_actions(
                    crate::ext::BankAccess {
                        bank: self.bank,
                        operation: "consolidate",
                        ctx: self.context,
                    },
                    &actions,
                )
                .await
                .map_err(BatchError::Fatal)?
            {
                if reviews.len() != prepared.writes.len() {
                    return Err(BatchError::Fatal(Error::BadRequest(
                        "Consolidation review must return one verdict per write".into(),
                    )));
                }
                // If a merged survivor is rejected, keep the old observations so
                // the rejected replacement cannot implicitly delete their evidence.
                if reviews.iter().any(|review| !review.keep) {
                    prepared.deleted.clear();
                    prepared.reset.clear();
                }
                prepared.writes = std::mem::take(&mut prepared.writes)
                    .into_iter()
                    .zip(reviews)
                    .filter_map(|(mut write, review)| {
                        if let Some(mut tags) = review.tags {
                            tags.sort_unstable();
                            tags.dedup();
                            write.unit.tags = tags;
                        }
                        review.keep.then_some(write)
                    })
                    .collect();
            }
        }
        Ok(())
    }

    async fn prepare_prompt(
        &self,
        facts: &[Unit],
        pool: Pool,
        settings: &ScopeSettings,
        zone: &TimeZone,
        cap: Option<i64>,
    ) -> Result<(Pool, prompt::BatchPrompt)> {
        let mut seen_sources = HashSet::new();
        let source_ids: Vec<_> = pool
            .observations
            .iter()
            .flat_map(|unit| unit.source_memory_ids.iter().flatten())
            .filter_map(|id| seen_sources.insert(*id).then_some(*id))
            .collect();
        let sources = self.hydrate_evidence(&source_ids, settings).await?;
        let bytes = facts
            .iter()
            .chain(&pool.observations)
            .map(|unit| unit.text.len())
            .chain(
                pool.observations
                    .iter()
                    .flat_map(|unit| unit.source_memory_ids.iter().flatten())
                    .filter_map(|id| sources.get(id))
                    .map(|unit| unit.text.len()),
            )
            .fold(0usize, usize::saturating_add);
        if bytes < hs_core::cpu::CPU_WORK_BYTES {
            let prompt = prompt::build(
                self.config,
                settings,
                &self.templates,
                prompt::PromptInputs {
                    facts,
                    observations: &pool.observations,
                    closest: &pool.closest,
                    sources: &sources,
                    index: &pool.index,
                },
                zone,
                cap,
            )?;
            return Ok((pool, prompt));
        }
        let facts = facts.to_vec();
        let config = self.config.clone();
        let settings = settings.clone();
        let templates = self.templates.clone();
        let zone = zone.clone();
        hs_core::cpu::bounded_cpu(&self.engine.cpu_slots, move || {
            let prompt = prompt::build(
                &config,
                &settings,
                &templates,
                prompt::PromptInputs {
                    facts: &facts,
                    observations: &pool.observations,
                    closest: &pool.closest,
                    sources: &sources,
                    index: &pool.index,
                },
                &zone,
                cap,
            )?;
            Ok((pool, prompt))
        })
        .await?
    }

    async fn pool(
        &self,
        facts: &[Unit],
        tags: &[String],
        config: &HindsightConfig,
    ) -> Result<Pool> {
        let budget = usize::try_from(config.consolidation_max_tokens)
            .map_err(|_| Error::BadRequest("Invalid consolidation token budget".into()))?;
        if budget == 0 {
            return Ok(Pool {
                observations: Vec::new(),
                closest: Arc::default(),
                index: Arc::new(BatchIndex::new(facts, &[])),
            });
        }
        // D-032: use the provider query role and reuse vectors on repeated scope passes.
        let queries: Vec<_> = facts.iter().map(|fact| fact.text.as_str()).collect();
        let vectors = self
            .analysis
            .embeddings(self.engine.embedder.as_ref(), &queries)
            .await?;
        let mut representatives = HashMap::new();
        let mut probes = Vec::with_capacity(facts.len());
        let mut fact_ids = Vec::with_capacity(facts.len());
        for (fact, embedding) in facts.iter().zip(&vectors) {
            let representative = *representatives
                .entry(fact.text.as_str())
                .or_insert_with(|| {
                    probes.push(ConsolidationProbe {
                        id: fact.id,
                        text: &fact.text,
                        embedding,
                    });
                    fact.id
                });
            fact_ids.push((fact.id, representative));
        }
        let hits = self
            .engine
            .store
            .consolidation_candidates(
                self.schema,
                self.bank,
                &ConsolidationSearch {
                    scope: tags,
                    probes: &probes,
                    limit: crate::recall::consolidation_budget(config)?,
                    min_semantic: config.semantic_min_similarity,
                    min_keyword: config.bm25_min_score,
                    keywords: config.enable_text_search,
                },
            )
            .await?;
        let mut seen = HashSet::new();
        let ids: Vec<_> = hits
            .iter()
            .filter_map(|hit| seen.insert(hit.observation).then_some(hit.observation))
            .collect();
        let rows = self
            .engine
            .store
            .consolidation_units(self.schema, self.bank, &ids)
            .await?;
        let by_id: HashMap<_, _> = rows
            .into_iter()
            .filter(|unit| unit.fact_type == FactType::Observation && in_scope(unit, tags))
            .map(|unit| (unit.id, std::sync::Arc::new(unit)))
            .collect();
        let bytes = by_id
            .values()
            .map(|unit| unit.text.len())
            .fold(0usize, usize::saturating_add);
        let encoding = config.tokenizer_encoding;
        let (observations, closest) =
            hs_core::cpu::bounded_cpu_if_large(&self.engine.cpu_slots, bytes, move || {
                select_pool(fact_ids, hits, by_id, encoding, budget)
            })
            .await?;
        let index = Arc::new(BatchIndex::new(facts, &observations));
        Ok(Pool {
            observations,
            index,
            closest: Arc::new(closest),
        })
    }

    async fn hydrate_evidence(
        &self,
        ids: &[MemoryId],
        settings: &ScopeSettings,
    ) -> Result<HashMap<MemoryId, ConsolidationEvidence>> {
        let budget = usize::try_from(settings.consolidation_source_facts_max_tokens)
            .unwrap_or(usize::MAX)
            .min(
                usize::try_from(settings.consolidation_source_facts_max_tokens_per_observation)
                    .unwrap_or(usize::MAX),
            );
        // Prefix transfer is worthwhile for bounded small evidence budgets.
        // Large/unlimited budgets avoid a costly second scan or hydration.
        if budget == 0 {
            return Ok(self
                .engine
                .store
                .consolidation_empty_evidence(self.schema, self.bank, ids)
                .await?
                .into_iter()
                .map(|row| (row.id, row))
                .collect());
        }
        if budget > 256 || ids.len() < 20 {
            return Ok(self
                .engine
                .store
                .consolidation_evidence(self.schema, self.bank, ids)
                .await?
                .into_iter()
                .map(|row| (row.id, row))
                .collect());
        }
        // Scale transfer with the small token budget, leaving enough lookahead
        // for a tokenizer-safe rejection. Unresolved rows still hydrate fully.
        let chars = i32::try_from(budget).map_err(anyhow::Error::from)? * 8 + 1024;
        let prefixes = self
            .engine
            .store
            .consolidation_evidence_prefixes(self.schema, self.bank, ids, chars)
            .await?;
        let bytes = prefixes
            .iter()
            .map(|prefix| prefix.evidence.text.len())
            .fold(0usize, usize::saturating_add);
        let encoding = self.config.tokenizer_encoding;
        let (mut complete, unresolved) =
            hs_core::cpu::bounded_cpu_if_large(&self.engine.cpu_slots, bytes, move || {
                let mut complete = HashMap::new();
                let mut unresolved = Vec::new();
                for prefix in prefixes {
                    if prefix.complete {
                        complete.insert(prefix.evidence.id, prefix.evidence);
                    } else if !encoding.prefix_exceeds_budget(&prefix.evidence.text, budget) {
                        unresolved.push(prefix.evidence.id);
                    }
                }
                (complete, unresolved)
            })
            .await?;
        complete.extend(
            self.engine
                .store
                .consolidation_evidence(self.schema, self.bank, &unresolved)
                .await?
                .into_iter()
                .map(|row| (row.id, row)),
        );
        Ok(complete)
    }

    async fn prepare(
        &self,
        facts: &[Unit],
        tags: &[String],
        observations: &mut Vec<Unit>,
        index: &BatchIndex,
        actions: Actions,
        calls: &Calls<'_>,
    ) -> BatchResult<Prepared> {
        let MergeInputs {
            writes,
            mut deleted,
            reset,
            merged_away,
        } = prepare_merges(actions, observations, &index.observations);
        if writes.is_empty() {
            return Ok(Prepared {
                writes: Vec::new(),
                deleted,
                reset,
            });
        }
        let texts: Vec<_> = writes.iter().map(|write| write.text.as_str()).collect();
        let mut embeddings = self.embed(&texts).await?;
        let mut prepared = Vec::with_capacity(writes.len());
        let targets: HashSet<_> = writes
            .iter()
            .filter_map(|write| write.target)
            .chain(deleted.iter().copied())
            .collect();
        let twins = if calls.config.consolidation_dedup_threshold < 1.0 {
            let probes: Vec<_> = writes
                .iter()
                .zip(&embeddings)
                .map(|(write, embedding)| ConsolidationTwinProbe {
                    embedding,
                    exclude: write.target,
                })
                .collect();
            self.engine
                .store
                .consolidation_twins(
                    self.schema,
                    self.bank,
                    tags,
                    &probes,
                    calls.config.consolidation_dedup_threshold,
                )
                .await?
        } else {
            std::iter::repeat_with(|| None).take(writes.len()).collect()
        };
        let judgments = adjudicate_twins(&writes, &twins, &targets, |new, existing| {
            calls.dedup(new, existing)
        })
        .await?;
        let mut merged_positions = Vec::new();
        for ((write, twin), judgment) in writes.into_iter().zip(twins).zip(judgments) {
            let mut target = write.target;
            let (mut unit, mut evidence) =
                gather_write(write, tags, facts, observations, index, &merged_away);
            if let (Some(twin), Some(merged)) = (twin, judgment) {
                if let Some(id) = target {
                    deleted.push(id);
                }
                target = Some(twin.id);
                widen(&mut unit, &mut evidence, &twin);
                if merged != unit.text {
                    unit.text = merged;
                    merged_positions.push(prepared.len());
                }
                if !index.observations.contains_key(&twin.id) {
                    observations.push(Arc::new(twin));
                }
            }
            unit.source_memory_ids = evidence.into_iter().collect();
            unit.tags.sort_unstable();
            unit.tags.dedup();
            prepared.push(PreparedWrite { target, unit });
        }
        if !merged_positions.is_empty() {
            let texts: Vec<_> = merged_positions
                .iter()
                .map(|&position| prepared[position].unit.text.as_str())
                .collect();
            let merged_embeddings = self.embed(&texts).await?;
            for (position, embedding) in merged_positions.into_iter().zip(merged_embeddings) {
                embeddings[position] = embedding;
            }
        }
        // Only materialize the final vector, after any deduplication rewrite.
        for (write, embedding) in prepared.iter_mut().zip(embeddings) {
            write.unit.embedding = Some(Vector::from(Arc::unwrap_or_clone(embedding)));
        }
        Ok(Prepared {
            writes: prepared,
            deleted,
            reset,
        })
    }

    async fn embed(&self, texts: &[&str]) -> Result<Vec<Arc<Vec<f32>>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        tokio::select! {
            ()=self.context.cancel.cancelled()=>Err(Error::Cancelled),
            result=self.documents.embeddings(self.engine.embedder.as_ref(),texts)=>result,
        }
    }

    #[allow(clippy::too_many_lines)] // One guarded transaction applies the whole round.
    async fn apply(
        &self,
        facts: &[Unit],
        tags: &[String],
        observations: &[Unit],
        prepared: Prepared,
        final_pass: bool,
        settings: &ScopeSettings,
    ) -> Result<RoundDelta> {
        let Prepared {
            writes,
            deleted,
            reset,
        } = prepared;
        let bytes = prepared_write_bytes(&writes);
        let store = self.engine.store.clone();
        let bank = self.bank.to_owned();
        let history_limit = self
            .config
            .enable_observation_history
            .then_some(self.config.observation_history_max_entries);
        let EncodedWrites {
            creates,
            updates,
            entities,
            create_count,
            update_count,
            mut history,
        } = hs_core::cpu::bounded_cpu_if_large(&self.engine.cpu_slots, bytes, move || {
            encode_writes(&store, &bank, writes, history_limit)
        })
        .await??;
        for observation in observations
            .iter()
            .filter(|observation| deleted.contains(&observation.id))
        {
            history.push(hs_store::ObservationHistoryChange {
                id: observation.id,
                sources: observation.source_memory_ids.clone().unwrap_or_default(),
                kind: hs_store::ObservationHistoryKind::Removed,
            });
        }
        let entities: Vec<_> = entities.iter().map(Vec::as_slice).collect();
        let capacity = (!tags.is_empty() && settings.max_observations_per_scope >= 0)
            .then_some((tags, settings.max_observations_per_scope));
        let (mut guard, tags_persisted) = self
            .begin_checked_commit((!tags.is_empty()).then_some(tags))
            .await?;
        let result = async {
            let tx = &mut guard;
            let mut delta = RoundDelta {
                deleted: self
                    .engine
                    .store
                    .commit_consolidation_observation_writes(
                        tx,
                        self.schema,
                        self.bank,
                        updates,
                        creates,
                        hs_store::ConsolidationCommit {
                            facts,
                            observations,
                            deleted: &deleted,
                            capacity,
                            entities: &entities,
                        },
                    )
                    .await?,
                created: create_count,
                updated: update_count,
                ..RoundDelta::default()
            };
            PgStore::append_consolidation_document_events_in(
                tx,
                self.schema,
                self.bank,
                self.operation,
                &history,
            )
            .await?;
            if !reset.is_empty() {
                PgStore::reset_consolidation_in(tx, self.schema, self.bank, &reset).await?;
            }
            if final_pass {
                let ids = facts.iter().map(|unit| unit.id).collect::<Vec<_>>();
                delta.consolidated = self
                    .engine
                    .store
                    .mark_consolidated(tx, self.schema, self.bank, &ids)
                    .await?;
            }
            if delta.created + delta.updated + delta.deleted > 0 || final_pass {
                if !tags_persisted {
                    PgStore::save_consolidation_refresh_tags(
                        tx,
                        self.schema,
                        self.bank,
                        self.operation,
                        tags,
                    )
                    .await?;
                }
                delta.tags.extend(tags.iter().cloned());
            }
            Ok(delta)
        }
        .await;
        PgStore::finish_bank_commit(guard, result).await
    }
}

/// Each twin is owned by the first successful merge in action order. Distinct
/// twins can be judged concurrently because their ownership is independent.
async fn adjudicate_twins<'a, F>(
    writes: &'a [Write],
    twins: &'a [Option<hs_store::ConsolidationUnit>],
    targets: &HashSet<MemoryId>,
    judge: impl Fn(&'a str, &'a str) -> F,
) -> BatchResult<Vec<Option<String>>>
where
    F: Future<Output = BatchResult<Option<String>>>,
{
    let mut groups = IndexMap::<MemoryId, Vec<_>>::new();
    for (position, (write, twin)) in writes.iter().zip(twins).enumerate() {
        if let Some(twin) = twin.as_ref().filter(|twin| !targets.contains(&twin.id)) {
            groups.entry(twin.id).or_default().push((
                position,
                write.text.as_str(),
                twin.text.as_str(),
            ));
        }
    }
    let mut decisions = vec![None; writes.len()];
    let cutoff = AtomicUsize::new(usize::MAX);
    let cutoff = &cutoff;
    let judge = &judge;
    // Collect the lazy futures: a borrowing closure inside the stream would make it non-Send.
    let jobs: Vec<_> = groups
        .into_values()
        .map(|positions| async move {
            for (position, new, existing) in positions {
                // Finish earlier actions to preserve the sequential error choice.
                // An observed failure makes all later judgments unnecessary.
                if position >= cutoff.load(Ordering::Relaxed) {
                    break;
                }
                match judge(new, existing).await {
                    Ok(None) => (),
                    Ok(Some(merged)) => return Ok(Some((position, merged))),
                    Err(error) => {
                        cutoff.fetch_min(position, Ordering::Relaxed);
                        return Err((position, error));
                    }
                }
            }
            Ok(None)
        })
        .collect();
    let mut jobs = stream::iter(jobs).buffer_unordered(4);
    let mut first_error = None;
    while let Some(result) = jobs.next().await {
        match result {
            Ok(Some((position, merged))) => decisions[position] = Some(merged),
            Ok(None) => (),
            Err((position, error)) => {
                if first_error
                    .as_ref()
                    .is_none_or(|(first, _)| position < *first)
                {
                    first_error = Some((position, error));
                }
            }
        }
    }
    if let Some((_, error)) = first_error {
        return Err(error);
    }
    Ok(decisions)
}

struct MergeInputs {
    writes: Vec<Write>,
    deleted: Vec<MemoryId>,
    reset: Vec<MemoryId>,
    merged_away: HashMap<MemoryId, Vec<MemoryId>>,
}
fn prepare_merges(
    actions: Actions,
    observations: &[Unit],
    positions: &HashMap<MemoryId, usize>,
) -> MergeInputs {
    let mut writes = actions.writes;
    let deleted: Vec<_> = actions.deletes.iter().map(|delete| delete.id).collect();
    if !actions.deletes.iter().any(|delete| delete.is_merge) {
        return MergeInputs {
            writes,
            deleted,
            reset: Vec::new(),
            merged_away: HashMap::new(),
        };
    }
    let mut reset = IndexSet::new();
    let mut merged_away: HashMap<MemoryId, Vec<MemoryId>> = HashMap::new();
    let deleted_ids: HashSet<_> = deleted.iter().copied().collect();
    let mut write_positions: HashMap<_, _> = writes
        .iter()
        .enumerate()
        .filter_map(|(index, write)| write.target.map(|id| (id, index)))
        .collect();
    // A merge transfers evidence after the answer's own rewrite of its survivor.
    for delete in actions.deletes {
        if !delete.is_merge {
            continue;
        }
        let Some(&index) = positions.get(&delete.id) else {
            continue;
        };
        let prior_sources = observations[index]
            .source_memory_ids
            .as_deref()
            .unwrap_or_default();
        if let Some(target) = delete
            .merged_into
            .filter(|target| !deleted_ids.contains(target))
        {
            merged_away.entry(target).or_default().push(delete.id);
            if let Some(position) = positions.get(&target) {
                let index = *write_positions.entry(target).or_insert_with(|| {
                    let index = writes.len();
                    writes.push(Write {
                        target: Some(target),
                        text: observations[*position].text.clone(),
                        sources: IndexSet::new(),
                    });
                    index
                });
                writes[index].sources.extend(prior_sources.iter().copied());
            }
        } else {
            reset.extend(prior_sources.iter().copied());
        }
    }
    for ids in merged_away.values_mut() {
        ids.sort_by_key(|id| positions.get(id).copied());
    }
    MergeInputs {
        writes,
        deleted,
        reset: reset.into_iter().collect(),
        merged_away,
    }
}

type PoolSelection = (Vec<Unit>, HashMap<MemoryId, Vec<MemoryId>>);
fn select_pool(
    facts: Vec<(MemoryId, MemoryId)>,
    hits: Vec<hs_store::ConsolidationHit>,
    mut by_id: HashMap<MemoryId, Unit>,
    encoding: hs_core::tokens::Encoding,
    budget: usize,
) -> PoolSelection {
    let mut closest = HashMap::<MemoryId, Vec<MemoryId>>::new();
    let mut ordered = Vec::new();
    let mut selected = HashSet::new();
    let mut grouped: HashMap<MemoryId, [Vec<MemoryId>; 2]> = HashMap::new();
    for hit in hits {
        let arm = usize::from(hit.source != RecallSource::Semantic);
        grouped.entry(hit.fact).or_default()[arm].push(hit.observation);
    }
    let mut counts = HashMap::new();
    for (fact, representative) in facts {
        if let Some(head) = closest.get(&representative).cloned() {
            closest.insert(fact, head);
            continue;
        }
        let kept = grouped.get(&representative).map_or_else(Vec::new, |arms| {
            pack_related(arms, &by_id, encoding, budget, &mut counts)
        });
        for &id in &kept {
            if selected.insert(id) {
                ordered.push(id);
            }
        }
        closest.insert(
            fact,
            kept.into_iter()
                .take(super::triage::MAX_CANDIDATES)
                .collect(),
        );
    }
    let observations = ordered
        .into_iter()
        .filter_map(|id| by_id.remove(&id))
        .collect();
    (observations, closest)
}

fn pack_related(
    arms: &[Vec<MemoryId>; 2],
    by_id: &HashMap<MemoryId, Unit>,
    encoding: hs_core::tokens::Encoding,
    budget: usize,
    counts: &mut HashMap<MemoryId, Option<usize>>,
) -> Vec<MemoryId> {
    let mut semantic = arms[0].iter().copied();
    let mut keyword = arms[1].iter().copied();
    let mut ranked = Vec::new();
    let mut dedup = HashSet::new();
    loop {
        let pair = [semantic.next(), keyword.next()];
        if pair.iter().all(Option::is_none) {
            break;
        }
        for id in pair.into_iter().flatten() {
            if by_id.contains_key(&id) && dedup.insert(id) {
                ranked.push(id);
            }
        }
    }
    let selected = hs_core::tokens::pack_complete(ranked.len(), budget, |index, remaining| {
        let id = ranked[index];
        let count = *counts
            .entry(id)
            .or_insert_with(|| encoding.count_at_most(&by_id[&id].text, budget));
        count.filter(|count| *count <= remaining)
    });
    ranked
        .into_iter()
        .zip(selected)
        .filter_map(|(id, keep)| keep.then_some(id))
        .collect()
}

#[cfg(test)]
fn streaming_pack_related(
    arms: &[Vec<MemoryId>; 2],
    by_id: &HashMap<MemoryId, Unit>,
    encoding: hs_core::tokens::Encoding,
    budget: usize,
    counts: &mut HashMap<MemoryId, Option<usize>>,
) -> Vec<MemoryId> {
    let mut dedup = HashSet::new();
    let ranked = (0..arms[0].len().max(arms[1].len()))
        .flat_map(|i| {
            [arms[0].get(i), arms[1].get(i)]
                .into_iter()
                .flatten()
                .copied()
        })
        .filter_map(|id| {
            by_id
                .get(&id)
                .filter(|_| dedup.insert(id))
                .map(|unit| (id, unit))
        });
    let mut kept = Vec::new();
    pack_complete_candidate(
        ranked,
        budget,
        |(id, unit), _remaining| {
            *counts
                .entry(id)
                .or_insert_with(|| encoding.count_at_most(&unit.text, budget))
        },
        |(id, _)| kept.push(id),
    );
    kept
}

#[cfg(test)]
fn pack_complete_candidate<T: Copy>(
    rows: impl IntoIterator<Item = T>,
    budget: usize,
    mut cost: impl FnMut(T, usize) -> Option<usize>,
    mut keep: impl FnMut(T),
) {
    if budget == 0 {
        return;
    }
    let mut rows = rows.into_iter();
    let Some(first) = rows.next() else { return };
    let mut remaining = budget;
    let mut any = false;
    for row in std::iter::once(first).chain(rows) {
        if let Some(tokens) = cost(row, remaining).filter(|tokens| *tokens <= remaining) {
            remaining -= tokens;
            keep(row);
            any = true;
        }
    }
    if !any {
        keep(first);
    }
}

fn in_scope(unit: &hs_store::ConsolidationUnit, tags: &[String]) -> bool {
    if tags.is_empty() {
        unit.tags.is_empty()
    } else {
        tags.iter().all(|tag| unit.tags.contains(tag))
    }
}
fn gather_write(
    write: Write,
    tags: &[String],
    facts: &[Unit],
    observations: &[Unit],
    index: &BatchIndex,
    merged_away: &HashMap<MemoryId, Vec<MemoryId>>,
) -> (NewUnit, IndexSet<MemoryId>) {
    let mut unit = NewUnit::new(write.text, FactType::Observation);
    unit.tags = tags.to_vec();
    let mut evidence = IndexSet::new();
    if let Some(current) = write.target.and_then(|id| {
        index
            .observations
            .get(&id)
            .map(|&position| &observations[position])
    }) {
        widen(&mut unit, &mut evidence, current);
    }
    for id in write.sources {
        if let Some(&position) = index.facts.get(&id) {
            widen_dates(&mut unit, &facts[position]);
        }
        evidence.insert(id);
    }
    // Only the named survivor inherits the removed observation's bounds.
    if let Some(ids) = write.target.and_then(|id| merged_away.get(&id)) {
        for old in ids.iter().filter_map(|id| {
            index
                .observations
                .get(id)
                .map(|&position| &observations[position])
        }) {
            widen(&mut unit, &mut evidence, old);
        }
    }
    (unit, evidence)
}

fn widen_dates(unit: &mut NewUnit, prior: &hs_store::ConsolidationUnit) {
    unit.event_date = unit.event_date.into_iter().chain(prior.event_date).min();
    unit.occurred_start = unit
        .occurred_start
        .into_iter()
        .chain(prior.occurred_start)
        .min();
    unit.occurred_end = unit.occurred_end.max(prior.occurred_end);
    unit.mentioned_at = unit.mentioned_at.max(prior.mentioned_at);
}
fn widen(
    unit: &mut NewUnit,
    evidence: &mut IndexSet<MemoryId>,
    prior: &hs_store::ConsolidationUnit,
) {
    widen_dates(unit, prior);
    evidence.extend(prior.source_memory_ids.iter().flatten().copied());
    unit.tags.extend(prior.tags.iter().cloned());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidation::{normalize::Delete, test_fact};

    #[tokio::test]
    #[ignore = "release write encoding comparison against PostgreSQL 18"]
    async fn benchmark_write_encoding_worker() {
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = Arc::new(PgStore::connect(&config).await.unwrap());
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        for (count, size) in [(4, 256), (32, 64 * 1024), (128, 64 * 1024)] {
            let mut inline = Vec::new();
            let mut worker = Vec::new();
            let mut inline_delay = Vec::new();
            let mut worker_delay = Vec::new();
            for trial in 0..9 {
                for blocking in [trial % 2 == 0, trial % 2 != 0] {
                    let writes: Vec<_> = (0..count)
                        .map(|i| {
                            let mut unit =
                                NewUnit::new("text ".repeat(size / 5), FactType::Observation);
                            unit.embedding = Some(Vector::from(vec![0.1; 1536]));
                            unit.source_memory_ids = vec![uuid::Uuid::new_v4(); 8];
                            PreparedWrite {
                                target: (i % 2 == 0).then(uuid::Uuid::new_v4),
                                unit,
                            }
                        })
                        .collect();
                    let store = store.clone();
                    let task = async {
                        let start = std::time::Instant::now();
                        let result = if blocking {
                            hs_core::cpu::bounded_cpu(&slots, move || {
                                encode_writes(&store, "bank", writes, Some(2))
                            })
                            .await
                            .unwrap()
                            .unwrap()
                        } else {
                            encode_writes(&store, "bank", writes, Some(2)).unwrap()
                        };
                        let elapsed = start.elapsed();
                        assert_eq!(
                            result.create_count + result.update_count,
                            u64::try_from(count).unwrap()
                        );
                        assert_eq!(result.creates.len(), count / 2);
                        assert_eq!(result.entities.len(), count / 2);
                        elapsed
                    };
                    let heartbeat = async {
                        let deadline =
                            tokio::time::Instant::now() + std::time::Duration::from_millis(1);
                        tokio::time::sleep_until(deadline).await;
                        deadline.elapsed()
                    };
                    let (delay, elapsed) = tokio::join!(heartbeat, task);
                    if trial > 0 {
                        if blocking {
                            worker.push(elapsed);
                            worker_delay.push(delay);
                        } else {
                            inline.push(elapsed);
                            inline_delay.push(delay);
                        }
                    }
                }
            }
            for values in [
                &mut inline,
                &mut worker,
                &mut inline_delay,
                &mut worker_delay,
            ] {
                values.sort_unstable();
            }
            eprintln!(
                "encoding {count}x{size}: inline {:?}, worker {:?}; heartbeat delay {:?} -> {:?}",
                inline[4], worker[4], inline_delay[4], worker_delay[4]
            );
        }
    }

    #[test]
    #[ignore = "release related observation packing comparison"]
    fn benchmark_related_packing() {
        use std::{hint::black_box, time::Instant};
        let encoding = hs_core::tokens::Encoding::default();
        for count in [32, 256, 1024] {
            let rows: Vec<_> = (0..count)
                .map(|n| test_fact(&"word ".repeat(n % 32 + 1), &[], FactType::Observation))
                .collect();
            let by_id: HashMap<_, _> = rows.iter().map(|row| (row.id, row.clone())).collect();
            let arms = [
                rows.iter().map(|row| row.id).collect(),
                rows.iter().rev().step_by(2).map(|row| row.id).collect(),
            ];
            let mut cost_cache = HashMap::new();
            let expected = pack_related(&arms, &by_id, encoding, 512, &mut cost_cache);
            assert_eq!(
                expected,
                streaming_pack_related(&arms, &by_id, encoding, 512, &mut cost_cache)
            );
            let mut baseline = Vec::new();
            let mut candidate = Vec::new();
            for trial in 0..9 {
                for streaming in [trial % 2 == 0, trial % 2 != 0] {
                    let start = Instant::now();
                    for _ in 0..1000 {
                        let output = if streaming {
                            streaming_pack_related(&arms, &by_id, encoding, 512, &mut cost_cache)
                        } else {
                            pack_related(&arms, &by_id, encoding, 512, &mut cost_cache)
                        };
                        black_box(output);
                    }
                    if trial > 0 {
                        (if streaming {
                            &mut candidate
                        } else {
                            &mut baseline
                        })
                        .push(start.elapsed() / 1000);
                    }
                }
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            eprintln!(
                "related packing {count}: baseline {:?}, candidate {:?}",
                baseline[4], candidate[4]
            );
        }
    }

    #[test]
    fn merge_evidence_moves_only_to_the_named_survivor() {
        let source = test_fact("A", &[], FactType::World);
        let mut removed = test_fact("Removed", &["a"], FactType::Observation);
        std::sync::Arc::make_mut(&mut removed).source_memory_ids = Some(vec![source.id]);
        let target = test_fact("Survivor", &["a"], FactType::Observation);
        let other = test_fact("Other", &["b"], FactType::Observation);
        let actions = Actions {
            deletes: vec![Delete {
                id: removed.id,
                merged_into: Some(target.id),
                is_merge: true,
            }],
            ..Default::default()
        };
        let rows = [removed.clone(), target.clone(), other];
        let inputs = prepare_merges(actions, &rows, &BatchIndex::new(&[], &rows).observations);
        assert_eq!(inputs.deleted, [removed.id]);
        assert_eq!(inputs.writes.len(), 1);
        assert_eq!(inputs.writes[0].target, Some(target.id));
        assert_eq!(
            inputs.writes[0].sources.iter().copied().collect::<Vec<_>>(),
            [source.id]
        );
        assert_eq!(inputs.merged_away[&target.id], [removed.id]);
        assert_eq!(inputs.reset, [] as [MemoryId; 0]);
        let plain_delete = rows[2].id;
        let mixed = prepare_merges(
            Actions {
                writes: vec![Write {
                    target: Some(target.id),
                    text: "Revised survivor".into(),
                    sources: IndexSet::new(),
                }],
                deletes: vec![
                    Delete {
                        id: plain_delete,
                        merged_into: None,
                        is_merge: false,
                    },
                    Delete {
                        id: removed.id,
                        merged_into: Some(target.id),
                        is_merge: true,
                    },
                ],
                ..Default::default()
            },
            &rows,
            &BatchIndex::new(&[], &rows).observations,
        );
        assert_eq!(mixed.deleted, [plain_delete, removed.id]);
        assert_eq!(mixed.writes.len(), 1);
        assert_eq!(mixed.writes[0].text, "Revised survivor");
        assert_eq!(
            mixed.writes[0].sources.iter().copied().collect::<Vec<_>>(),
            [source.id]
        );
        assert_eq!(mixed.merged_away[&target.id], [removed.id]);
        assert_eq!(mixed.reset, [] as [MemoryId; 0]);
        let rows = [removed.clone()];
        let unresolved = prepare_merges(
            Actions {
                deletes: vec![Delete {
                    id: removed.id,
                    merged_into: None,
                    is_merge: true,
                }],
                ..Default::default()
            },
            &rows,
            &BatchIndex::new(&[], &rows).observations,
        );
        assert_eq!(unresolved.reset, [source.id]);
        assert_eq!(unresolved.writes.len(), 0);
    }

    #[test]
    fn interleave_retains_semantic_head_and_skips_oversized_rows() {
        let first = test_fact("a", &[], FactType::Observation);
        let oversized = test_fact(&"long text ".repeat(100), &[], FactType::Observation);
        let small = test_fact("b", &[], FactType::Observation);
        let arms = [vec![first.id, oversized.id], vec![oversized.id, small.id]];
        let rows = HashMap::from([
            (first.id, first.clone()),
            (oversized.id, oversized.clone()),
            (small.id, small.clone()),
        ]);
        let encoding = hs_core::tokens::Encoding::default();
        assert_eq!(
            pack_related(&arms, &rows, encoding, 2, &mut HashMap::new()),
            [first.id, small.id]
        );
        assert_eq!(
            pack_related(
                &[vec![oversized.id], vec![]],
                &rows,
                encoding,
                1,
                &mut HashMap::new()
            ),
            [oversized.id]
        );
        assert_eq!(
            pack_related(&arms, &rows, encoding, 0, &mut HashMap::new()),
            [] as [MemoryId; 0]
        );
    }
    #[test]
    fn repeated_probe_reuses_pool_and_preserves_each_fact_id() {
        let a = test_fact("duplicate", &[], FactType::World);
        let b = test_fact("duplicate", &[], FactType::World);
        let obs = test_fact("observation", &[], FactType::Observation);
        let (rows, closest) = select_pool(
            vec![(a.id, a.id), (b.id, a.id)],
            vec![hs_store::ConsolidationHit {
                fact: a.id,
                observation: obs.id,
                source: RecallSource::Semantic,
            }],
            HashMap::from([(obs.id, obs.clone())]),
            hs_core::tokens::Encoding::default(),
            20,
        );
        assert_eq!(rows.iter().map(|row| row.id).collect::<Vec<_>>(), [obs.id]);
        assert_eq!(closest[&a.id], [obs.id]);
        assert_eq!(closest[&b.id], [obs.id]);
    }

    fn twin_fixture(
        count: usize,
        repeated: bool,
    ) -> (Vec<Write>, Vec<Option<hs_store::ConsolidationUnit>>) {
        let observations: Vec<_> = (0..if repeated { count.div_ceil(2) } else { count })
            .map(|n| test_fact(&format!("Twin {n}"), &[], FactType::Observation))
            .collect();
        let writes = (0..count)
            .map(|n| Write {
                target: None,
                text: format!(
                    "{} {n}",
                    if repeated && n % 2 == 0 {
                        "keep"
                    } else {
                        "merge"
                    }
                ),
                sources: IndexSet::new(),
            })
            .collect();
        let twins = (0..count)
            .map(|n| {
                Some(
                    observations[if repeated { n / 2 } else { n }]
                        .as_ref()
                        .clone(),
                )
            })
            .collect();
        (writes, twins)
    }

    #[tokio::test]
    async fn independent_twin_judgments_preserve_first_merge_and_excluded_targets() {
        let (writes, mut twins) = twin_fixture(6, true);
        // A successful earlier merge prevents a later judgment for this twin.
        twins[4] = twins[0].clone();
        let excluded = HashSet::from([twins[2].as_ref().unwrap().id]);
        let calls = std::sync::Mutex::new(Vec::new());
        let decisions = adjudicate_twins(&writes, &twins, &excluded, async |new, _| {
            calls.lock().unwrap().push(new.to_owned());
            Ok((!new.starts_with("keep")).then(|| new.to_owned()))
        })
        .await
        .unwrap();
        assert_eq!(
            decisions,
            [
                None,
                Some("merge 1".into()),
                None,
                None,
                None,
                Some("merge 5".into())
            ]
        );
        let mut called = calls.into_inner().unwrap();
        called.sort_unstable();
        assert_eq!(called, ["keep 0", "merge 1", "merge 5"]);
    }

    #[tokio::test]
    async fn independent_twin_judgments_can_make_progress_concurrently() {
        let (writes, twins) = twin_fixture(2, false);
        let barrier = tokio::sync::Barrier::new(2);
        let decisions = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            adjudicate_twins(&writes, &twins, &HashSet::new(), async |new, _| {
                barrier.wait().await;
                Ok(Some(new.to_owned()))
            }),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(decisions, [Some("merge 0".into()), Some("merge 1".into())]);
    }

    #[tokio::test]
    async fn parallel_twin_errors_keep_action_order() {
        let (writes, twins) = twin_fixture(2, false);
        let barrier = tokio::sync::Barrier::new(2);
        let result = adjudicate_twins(&writes, &twins, &HashSet::new(), async |new, _| {
            barrier.wait().await;
            if new == "merge 0" {
                tokio::task::yield_now().await;
                Err(BatchError::Input(Error::Upstream("first action".into())))
            } else {
                Err(BatchError::Outage(Error::Upstream("second action".into())))
            }
        })
        .await;
        assert!(matches!(result, Err(BatchError::Input(_))));
    }

    #[tokio::test]
    async fn failed_twin_does_not_dispatch_later_groups() {
        let (writes, twins) = twin_fixture(12, false);
        let calls = AtomicUsize::new(0);
        let result = adjudicate_twins(&writes, &twins, &HashSet::new(), async |new, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            if new == "merge 0" {
                Err(BatchError::Outage(Error::Upstream(
                    "provider outage".into(),
                )))
            } else {
                tokio::task::yield_now().await;
                Ok(Some(new.to_owned()))
            }
        })
        .await;
        assert!(matches!(result, Err(BatchError::Outage(_))));
        assert!(calls.load(Ordering::Relaxed) <= 4);
    }

    #[tokio::test]
    #[ignore = "release independent semantic dedup adjudication benchmark"]
    async fn benchmark_parallel_twin_judgments() {
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};
        use wiremock::{
            Mock, MockServer, Request, ResponseTemplate,
            matchers::{method, path},
        };
        let server = MockServer::start().await;
        let requests = Arc::new(AtomicUsize::new(0));
        Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with({
            let requests = requests.clone();
            move |request: &Request| {
                requests.fetch_add(1, Ordering::Relaxed);
                let body = String::from_utf8_lossy(&request.body);
                let new = body.split_once("[NEW] ").unwrap().1.split(r"\n").next().unwrap();
                let answer = if new.starts_with("keep") {
                    json!({"action":"keep","reason":"distinct","text":""})
                } else {
                    json!({"action":"merge","reason":"same","text":new})
                };
                ResponseTemplate::new(200).set_body_json(json!({"id":"fixture","object":"chat.completion","created":0,"model":"fixture","choices":[{"index":0,"message":{"role":"assistant","content":answer.to_string()},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}})).set_delay(Duration::from_millis(12))
            }
        }).mount(&server).await;
        let config: HindsightConfig=serde_json::from_value(json!({"llm":{"provider":"none"},"consolidation_llm":{"provider":"openai","base_url":format!("{}/v1",server.uri()),"api_key":"fixture","model":"fixture","max_retries":0},"consolidation_max_attempts":1})).unwrap();
        let models = hs_models::llm::LlmModels::from_config(&config).unwrap();
        let context = hs_core::RequestContext::default();
        let permits = tokio::sync::Semaphore::new(8);
        let cpu_slots = Arc::new(tokio::sync::Semaphore::new(4));
        let calls = Calls {
            slot: &models.consolidation,
            config: &config,
            context: &context,
            permits: &permits,
            cpu_slots: &cpu_slots,
        };
        for (count, repeated) in [(1, false), (8, false), (32, false), (32, true)] {
            let (writes, twins) = twin_fixture(count, repeated);
            let mut baseline = Vec::new();
            let mut candidate = Vec::new();
            let judge = |new, existing| calls.dedup(new, existing);
            let mut expected = None;
            for trial in 0..7 {
                for parallel in [trial % 2 == 0, trial % 2 != 0] {
                    let before = requests.load(Ordering::Relaxed);
                    let start = Instant::now();
                    let decisions = if parallel {
                        adjudicate_twins(&writes, &twins, &HashSet::new(), judge)
                            .await
                            .unwrap()
                    } else {
                        let mut claimed = HashSet::new();
                        let mut result = Vec::new();
                        for (write, twin) in writes.iter().zip(&twins) {
                            let twin = twin.as_ref().unwrap();
                            let value = if claimed.contains(&twin.id) {
                                None
                            } else {
                                judge(&write.text, &twin.text).await.unwrap()
                            };
                            if value.is_some() {
                                claimed.insert(twin.id);
                            }
                            result.push(value);
                        }
                        result
                    };
                    assert_eq!(requests.load(Ordering::Relaxed) - before, count);
                    assert_eq!(
                        &decisions,
                        expected.get_or_insert_with(|| decisions.clone())
                    );
                    if trial > 0 {
                        if parallel {
                            candidate.push(start.elapsed());
                        } else {
                            baseline.push(start.elapsed());
                        }
                    }
                }
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            eprintln!(
                "dedup judgments n={count} repeated={repeated}: {:?} -> {:?}",
                baseline[3], candidate[3]
            );
        }
    }
}
