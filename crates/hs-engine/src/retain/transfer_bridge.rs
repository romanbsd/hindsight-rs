//! Deterministic retain components reused by transfer without network extraction.
use super::{
    EntityPlan, FactDates, MemoryEngine, PreparedFact, augment, build_links,
    normalize::{Fact, Mention},
    plan::hash,
};
use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    time::parse_iso,
    types::{Chunk, Document, FactType, LinkType, MemoryId},
};
use hs_store::{
    NewUnit, PgStore, PgTx, Schema, Vector,
    transfer::{RestoreLifecycle, TransferChunk, TransferDocument, TransferFact},
};
use jiff::{Timestamp, tz::TimeZone};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

pub(crate) fn transfer_date(raw: Option<&str>) -> Result<Option<Timestamp>> {
    let Some(raw) = raw else { return Ok(None) };
    if raw.starts_with("0001-")
        || raw.starts_with("9999-")
        || matches!(raw, "infinity" | "-infinity")
    {
        return Ok(None);
    }
    parse_iso(raw, &TimeZone::UTC).map(Some)
}

pub(crate) struct PreparedTransferDocument {
    pub(crate) id: String,
    original_text: Option<String>,
    retain_params: Option<Value>,
    tags: Vec<String>,
    created_at: Option<String>,
    chunks: Vec<TransferChunk>,
    facts: Vec<PreparedTransferFact>,
    entities: EntityPlan,
}
struct PreparedTransferFact {
    fact: PreparedFact,
    source_id: Option<MemoryId>,
    context: Option<String>,
    metadata: BTreeMap<String, String>,
    tags: Vec<String>,
    observation_scopes: Option<Value>,
    chunk_index: Option<i32>,
    lifecycle: RestoreLifecycle,
}
impl PreparedTransferFact {
    fn new(fact: PreparedFact, raw: TransferFact) -> Self {
        Self {
            fact,
            source_id: raw.source_id,
            context: raw.context,
            metadata: raw.metadata,
            tags: raw.tags,
            observation_scopes: raw.observation_scopes,
            chunk_index: raw.chunk_index,
            lifecycle: RestoreLifecycle {
                created_at: raw.created_at,
                consolidated_at: raw.consolidated_at,
                consolidation_failed_at: raw.consolidation_failed_at,
                proof_count: None,
            },
        }
    }
    fn into_write(
        self,
        target: &str,
        chunk_ids: &HashMap<i32, &str>,
        entity_ids: Vec<hs_core::types::EntityId>,
    ) -> (NewUnit, PreparedFact, RestoreLifecycle) {
        let PreparedTransferFact {
            mut fact,
            context,
            metadata,
            tags,
            observation_scopes,
            chunk_index,
            lifecycle: stamp,
            ..
        } = self;
        let mut unit = NewUnit::new(std::mem::take(&mut fact.fact.text), fact.fact.kind);
        unit.document_id = Some(target.to_owned());
        unit.embedding = Some(std::mem::replace(
            &mut fact.vector,
            Vector::from(Vec::new()),
        ));
        unit.context = context;
        unit.event_date = fact.dates.at;
        unit.mentioned_at = fact.dates.mentioned;
        unit.occurred_start = fact.dates.start;
        unit.occurred_end = fact.dates.end;
        unit.metadata = metadata
            .into_iter()
            .map(|(key, value)| (key, Value::String(value)))
            .collect();
        unit.chunk_id = chunk_index
            .and_then(|index| chunk_ids.get(&index))
            .map(|id| (*id).to_owned());
        unit.tags = tags;
        unit.observation_scopes = observation_scopes;
        unit.entity_ids = entity_ids;
        unit.text_signals = fact.fact.text_signals();
        (unit, fact, stamp)
    }
}
fn prepare_archived_fact(
    raw: &mut TransferFact,
    fact_count: usize,
    zone: &TimeZone,
) -> Result<(PreparedFact, String)> {
    if raw.fact_type == FactType::Observation || raw.text.contains('\0') {
        return Err(Error::BadRequest(
            "Invalid extracted fact in transfer".into(),
        ));
    }
    let mentioned = transfer_date(raw.mentioned_at.as_deref())?;
    let start = transfer_date(raw.occurred_start.as_deref())?;
    let end = transfer_date(raw.occurred_end.as_deref())?;
    let at = transfer_date(raw.event_date.as_deref())?
        .or(start)
        .or(mentioned);
    let dates = FactDates {
        at,
        mentioned,
        start,
        end,
    };
    let causal = raw
        .causal_relations
        .iter()
        .map(|relation| {
            if !matches!(
                relation.relation_type,
                LinkType::Causes | LinkType::CausedBy | LinkType::Enables | LinkType::Prevents
            ) || relation.target_fact_index >= fact_count
            {
                return Err(Error::BadRequest(
                    "Invalid causal relation in transfer".into(),
                ));
            }
            Ok((relation.target_fact_index, relation.relation_type))
        })
        .collect::<Result<Vec<_>>>()?;
    let fact = Fact {
        text: std::mem::take(&mut raw.text),
        kind: raw.fact_type,
        start,
        end,
        entities: std::mem::take(&mut raw.entities)
            .into_iter()
            .map(|text| Mention {
                text,
                label: false,
                resolve: true,
            })
            .collect(),
        causal,
        attachments: vec![],
        attachment_positions: Vec::new(),
        reviewed_tags: None,
    };
    let text = augment(&fact, &dates, zone);
    let prepared = PreparedFact {
        fact,
        dates,
        item: 0,
        chunk: 0,
        vector: Vector::from(Vec::new()),
    };
    Ok((prepared, text))
}

impl MemoryEngine {
    /// Re-embed transfer facts across document boundaries in bounded provider batches.
    pub(crate) async fn prepare_transfer_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        documents: Vec<TransferDocument>,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<Vec<PreparedTransferDocument>> {
        let zone = TimeZone::get(&config.default_timezone).map_err(anyhow::Error::from)?;
        let mut prepared = Vec::with_capacity(documents.len());
        let mut texts = Vec::with_capacity(128);
        let mut slots = Vec::with_capacity(128);
        for mut document in documents {
            let raw = std::mem::take(&mut document.facts);
            let count = raw.len();
            let index = prepared.len();
            prepared.push((document, Vec::with_capacity(count)));
            for (ordinal, mut raw) in raw.into_iter().enumerate() {
                ctx.check_cancelled()?;
                let (fact, text) = prepare_archived_fact(&mut raw, count, &zone)?;
                prepared[index].1.push(PreparedTransferFact::new(fact, raw));
                slots.push((index, ordinal));
                texts.push(text);
                if texts.len() == 128 {
                    self.assign_transfer_vectors(&mut prepared, &mut slots, &mut texts, ctx)
                        .await?;
                }
            }
        }
        self.assign_transfer_vectors(&mut prepared, &mut slots, &mut texts, ctx)
            .await?;
        let entity_inputs = prepared
            .iter()
            .map(|(_, facts)| {
                facts
                    .iter()
                    .map(|row| (row.fact.fact.entities.as_slice(), row.fact.dates.at))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let plans = EntityPlan::read_many(
            &self.store,
            s,
            bank,
            &entity_inputs,
            config,
            &self.cpu_slots,
        )
        .await?;
        let mut result = Vec::with_capacity(prepared.len());
        for ((document, facts), entities) in prepared.into_iter().zip(plans) {
            result.push(PreparedTransferDocument {
                id: document.id,
                original_text: document.original_text,
                retain_params: document.retain_params,
                tags: document.tags,
                created_at: document.created_at,
                chunks: document.chunks,
                facts,
                entities,
            });
        }
        Ok(result)
    }

    async fn assign_transfer_vectors(
        &self,
        prepared: &mut [(TransferDocument, Vec<PreparedTransferFact>)],
        slots: &mut Vec<(usize, usize)>,
        texts: &mut Vec<String>,
        ctx: &RequestContext,
    ) -> Result<()> {
        if texts.is_empty() {
            return Ok(());
        }
        let batch = std::mem::replace(texts, Vec::with_capacity(128));
        let vectors = self.checked_document_embeddings(batch, ctx).await?;
        for ((document, ordinal), vector) in slots.drain(..).zip(vectors) {
            prepared[document].1[ordinal].fact.vector = Vector::from(vector);
        }
        Ok(())
    }
}
impl PreparedTransferDocument {
    pub(crate) fn fact_refs(&self) -> impl Iterator<Item = (Option<MemoryId>, FactType)> + '_ {
        self.facts
            .iter()
            .map(|row| (row.source_id, row.fact.fact.kind))
    }
    pub(crate) fn fact_count(&self) -> usize {
        self.facts.len()
    }
    pub(crate) fn byte_size(&self) -> usize {
        self.original_text
            .as_ref()
            .map_or(0, String::len)
            .saturating_add(
                self.chunks
                    .iter()
                    .map(|chunk| chunk.chunk_text.len())
                    .sum::<usize>(),
            )
            .saturating_add(
                self.facts
                    .iter()
                    .map(|row| {
                        row.fact
                            .fact
                            .text
                            .len()
                            .saturating_add(row.fact.vector.as_slice().len().saturating_mul(4))
                    })
                    .sum::<usize>(),
            )
    }
    /// Persist one bounded group of documents, retaining the per-document fact
    /// order and link calculations while batching inserts and entity updates.
    pub(crate) async fn write_many(
        store: &PgStore,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        docs: Vec<(String, Self)>,
        store_text: bool,
    ) -> Result<Vec<(Vec<MemoryId>, Vec<String>)>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let mut headers = Vec::with_capacity(docs.len());
        let mut all_chunks = Vec::new();
        let mut plans = Vec::with_capacity(docs.len());
        let mut prepared = Vec::with_capacity(docs.len());
        for (target, document) in docs {
            let Self {
                original_text,
                retain_params,
                tags,
                created_at,
                chunks,
                facts,
                entities,
                ..
            } = document;
            let now = Timestamp::now();
            let content_hash = original_text.as_deref().map(hash);
            headers.push(Document {
                id: target.clone(),
                bank_id: bank.into(),
                original_text: store_text.then_some(original_text).flatten(),
                content_hash,
                created_at: transfer_date(created_at.as_deref())?.unwrap_or(now),
                updated_at: now,
                retain_params,
                tags,
                file_storage_key: None,
                file_original_name: None,
                file_content_type: None,
            });
            let start = all_chunks.len();
            for chunk in chunks {
                let content_hash = Some(hash(&chunk.chunk_text));
                all_chunks.push(Chunk {
                    chunk_id: format!("{bank}_{target}_{}", chunk.chunk_index),
                    document_id: target.clone(),
                    bank_id: bank.into(),
                    chunk_index: chunk.chunk_index,
                    chunk_text: if store_text {
                        chunk.chunk_text
                    } else {
                        String::new()
                    },
                    created_at: now,
                    content_hash,
                });
            }
            prepared.push((target, facts, start..all_chunks.len()));
            plans.push(entities);
        }
        PgStore::write_transfer_documents_in(tx, s, bank, &headers, &all_chunks).await?;
        let entity_ids = EntityPlan::apply_many(plans, store, tx, s, bank).await?;
        let mut entity_ids = entity_ids.into_iter();
        let mut units = Vec::new();
        let mut lifecycle = Vec::new();
        let mut link_inputs = Vec::with_capacity(prepared.len());
        for (target, facts, range) in prepared {
            let chunk_ids: HashMap<_, _> = all_chunks[range]
                .iter()
                .map(|chunk| (chunk.chunk_index, chunk.chunk_id.as_str()))
                .collect();
            let mut link_facts = Vec::with_capacity(facts.len());
            for row in facts {
                let (unit, fact, stamp) =
                    row.into_write(&target, &chunk_ids, entity_ids.next().ok_or(Error::Replan)?);
                units.push(unit);
                lifecycle.push(stamp);
                link_facts.push(fact);
            }
            link_inputs.push(link_facts);
        }
        if entity_ids.next().is_some() {
            return Err(Error::Replan);
        }
        let ids = store
            .insert_transfer_facts_in(tx, s, bank, &units, &lifecycle, false)
            .await?;
        let mut start = 0;
        let mut links = Vec::new();
        let mut results = Vec::with_capacity(headers.len());
        for (header, facts) in headers.into_iter().zip(link_inputs) {
            let end = start + facts.len();
            let group = ids.get(start..end).ok_or(Error::Replan)?;
            links.extend(build_links(&facts, group, &[], vec![]));
            results.push((group.to_vec(), header.tags));
            start = end;
        }
        PgStore::insert_retain_links_in(tx, s, bank, &links).await?;
        Ok(results)
    }
}

#[cfg(test)]
mod allocation_benchmarks {
    use super::*;
    use hs_store::transfer::TransferCausalRelation;
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };

    fn clone_archived_fact(
        raw: &TransferFact,
        fact_count: usize,
        zone: &TimeZone,
    ) -> Result<(PreparedFact, String)> {
        if raw.fact_type == FactType::Observation || raw.text.contains('\0') {
            return Err(Error::BadRequest(
                "Invalid extracted fact in transfer".into(),
            ));
        }
        let mentioned = transfer_date(raw.mentioned_at.as_deref())?;
        let start = transfer_date(raw.occurred_start.as_deref())?;
        let end = transfer_date(raw.occurred_end.as_deref())?;
        let at = transfer_date(raw.event_date.as_deref())?
            .or(start)
            .or(mentioned);
        let dates = FactDates {
            at,
            mentioned,
            start,
            end,
        };
        let causal = raw
            .causal_relations
            .iter()
            .map(|relation| {
                if !matches!(
                    relation.relation_type,
                    LinkType::Causes | LinkType::CausedBy | LinkType::Enables | LinkType::Prevents
                ) || relation.target_fact_index >= fact_count
                {
                    return Err(Error::BadRequest(
                        "Invalid causal relation in transfer".into(),
                    ));
                }
                Ok((relation.target_fact_index, relation.relation_type))
            })
            .collect::<Result<Vec<_>>>()?;
        let fact = Fact {
            text: raw.text.clone(),
            kind: raw.fact_type,
            start,
            end,
            entities: raw
                .entities
                .iter()
                .map(|text| Mention {
                    text: text.clone(),
                    label: false,
                    resolve: true,
                })
                .collect(),
            causal,
            attachments: vec![],
            attachment_positions: Vec::new(),
            reviewed_tags: None,
        };
        let text = augment(&fact, &dates, zone);
        let prepared = PreparedFact {
            fact,
            dates,
            item: 0,
            chunk: 0,
            vector: Vector::from(Vec::new()),
        };
        Ok((prepared, text))
    }

    fn fixture(index: usize) -> TransferFact {
        let entities = if index.is_multiple_of(5) {
            Vec::new()
        } else {
            (0..4)
                .map(|n| format!("Entity {index}-{n} {}", "long entity name ".repeat(3)))
                .collect()
        };
        TransferFact {
            text: format!(
                "Fact {index}: {}",
                "The transfer fixture preserves the original extracted content. ".repeat(32)
            ),
            source_id: None,
            fact_type: FactType::World,
            context: Some("fixture context".into()),
            event_date: Some("2025-04-13T10:30:00Z".into()),
            occurred_start: Some("2025-04-13T10:30:00Z".into()),
            occurred_end: None,
            mentioned_at: None,
            metadata: std::collections::BTreeMap::new(),
            tags: vec!["fixture".into()],
            observation_scopes: None,
            chunk_index: Some(0),
            entities,
            causal_relations: vec![TransferCausalRelation {
                relation_type: LinkType::Causes,
                target_fact_index: 0,
            }],
            created_at: None,
            consolidated_at: None,
            consolidation_failed_at: None,
        }
    }

    fn same_fact(left: &(PreparedFact, String), right: &(PreparedFact, String)) {
        let (left, left_input) = left;
        let (right, right_input) = right;
        assert_eq!(left_input, right_input);
        assert_eq!(left.fact.text, right.fact.text);
        assert_eq!(left.fact.kind, right.fact.kind);
        assert_eq!(left.fact.causal, right.fact.causal);
        assert!(
            left.fact
                .entities
                .iter()
                .map(|entity| (&entity.text, entity.label, entity.resolve))
                .eq(right.fact.entities.iter().map(|entity| (
                    &entity.text,
                    entity.label,
                    entity.resolve
                )))
        );
        assert_eq!(left.dates.at, right.dates.at);
        assert_eq!(left.dates.start, right.dates.start);
        assert_eq!(left.dates.end, right.dates.end);
        assert_eq!(left.dates.mentioned, right.dates.mentioned);
    }

    fn retained_text_bytes(facts: &[TransferFact]) -> usize {
        facts
            .iter()
            .map(|fact| {
                fact.text.capacity() + fact.entities.iter().map(String::capacity).sum::<usize>()
            })
            .sum()
    }

    fn median(times: &mut [Duration]) -> Duration {
        times.sort_unstable();
        times[times.len() / 2]
    }

    #[test]
    #[ignore = "paired release benchmark for transfer fact ownership"]
    fn benchmark_transfer_fact_ownership() {
        let count = 12_000;
        let fixture: Vec<_> = (0..count).map(fixture).collect();
        let zone = TimeZone::UTC;
        let expected: Vec<_> = fixture
            .iter()
            .map(|raw| clone_archived_fact(raw, count, &zone).unwrap())
            .collect();
        let mut before = Vec::new();
        let mut after = Vec::new();
        let mut previous_bytes = 0;
        let mut revised_bytes = 0;
        for round in 0..7 {
            for moved in [round % 2 == 0, round % 2 != 0] {
                let mut input = fixture.clone();
                let start = Instant::now();
                let prepared: Vec<_> = if moved {
                    input
                        .iter_mut()
                        .map(|raw| prepare_archived_fact(raw, count, &zone).unwrap())
                        .collect()
                } else {
                    input
                        .iter()
                        .map(|raw| clone_archived_fact(raw, count, &zone).unwrap())
                        .collect()
                };
                let elapsed = start.elapsed();
                black_box((&input, &prepared));
                for ((actual, expected), raw) in prepared.iter().zip(&expected).zip(&fixture) {
                    same_fact(actual, expected);
                    assert_eq!(
                        actual.0.fact.text_signals(),
                        (!raw.entities.is_empty()).then(|| raw.entities.join(" "))
                    );
                }
                let bytes = retained_text_bytes(&input);
                if moved {
                    assert_eq!(bytes, 0);
                    revised_bytes = bytes;
                    if round > 0 {
                        after.push(elapsed);
                    }
                } else {
                    assert!(bytes > 0);
                    previous_bytes = bytes;
                    if round > 0 {
                        before.push(elapsed);
                    }
                }
            }
        }
        println!(
            "TRANSFER #17 {count} facts: median {:?} -> {:?}; duplicate retained text/mention buffer bytes {previous_bytes} -> {revised_bytes}",
            median(&mut before),
            median(&mut after)
        );
    }
}
