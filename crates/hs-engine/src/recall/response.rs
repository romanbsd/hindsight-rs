use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};

use hs_core::{
    Error, Result,
    tokens::Encoding,
    types::{FactType, MemoryId},
};
use hs_store::{
    PgStore, Schema,
    recall::{
        ChunkFetch, HydrateOptions, HydratedAttachment, HydratedChunk, HydrationTarget,
        RecallFilter, RecallHydratedUnit, ResponseHydration, SourceFetch, SourceSelection,
        SourceTexts,
    },
};

// Use the ranking-stage size hints to avoid extra round trips for small payloads.
const CHUNK_INLINE_BYTES: usize = 256 * 1024;
const CHUNK_UNKNOWN_THRESHOLD: usize = 64;
const MIN_SOURCE_SELECTION_REFS: usize = 128;
const SHARED_RELATION_REFS: usize = 64;
pub(super) const MIN_CHUNK_BATCH_REFS: usize = 16;

use super::{
    Attachment, ChunkData, EntityState, IncludeOptions, RecallRequest, RecallResponse,
    RecallResult, RecallScores, SourceFactsIncludeOptions,
    rank::{self, Ranked},
};

pub(super) fn validate_include(include: &IncludeOptions) -> Result<()> {
    if include.entities.is_some_and(|i| i.max_tokens < 0)
        || include.chunks.is_some_and(|i| i.max_tokens < 0)
        || include
            .source_facts
            .is_some_and(|i| i.max_tokens < -1 || i.max_tokens_per_observation < -1)
    {
        return Err(Error::Rejected {
            status: 422,
            reason: "Invalid recall include token budget".into(),
        });
    }
    Ok(())
}

pub(super) fn empty(include: &IncludeOptions) -> RecallResponse {
    RecallResponse {
        entities: include.entities.map(|_| BTreeMap::new()),
        chunks: include.chunks.map(|_| BTreeMap::new()),
        source_facts: include.source_facts.map(|_| BTreeMap::new()),
        source_facts_truncated: include.source_facts.map(|_| false),
        ..Default::default()
    }
}

fn size(value: i64) -> usize {
    usize::try_from(value).unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn assemble(
    store: &PgStore,
    schema: &Schema<'_>,
    bank: &str,
    items: Vec<Ranked>,
    request: &RecallRequest,
    filter: &RecallFilter,
    encoding: Encoding,
    cpu_slots: &Arc<tokio::sync::Semaphore>,
    for_reflect: bool,
) -> Result<RecallResponse> {
    let mut response = empty(&request.include);
    if for_reflect {
        // Reflect only presents the entities on each fact, not the summary map.
        response.entities = None;
    }
    let (items, packed) =
        rank::pack_owned(items, encoding, size(request.max_tokens), cpu_slots).await?;
    let chunk_budget = request
        .include
        .chunks
        .map_or(0, |include| size(include.max_tokens));
    let wants_chunks = chunk_budget > 0;
    // Chunks are independent of fact packing. The store expands both source roles
    // from the final observation rows, and loads expensive relations only for results.
    let targets: Vec<_> = items
        .iter()
        .zip(&packed)
        .filter_map(|(item, &result)| {
            let id = item.fused.id;
            (result || wants_chunks).then_some(HydrationTarget {
                id,
                result,
                chunk: wants_chunks,
            })
        })
        .collect();
    let include = HydrateOptions {
        entities: request.include.entities.is_some(),
        chunks: wants_chunks.then(|| filter.tags.clone()),
        source_facts: request.include.source_facts.is_some(),
        attachments: true,
    };
    let attachment_base = attachment_base(bank);
    let mut remaining = chunk_budget;
    let chunk_fetch = match (
        wants_chunks && use_chunk_batches(&items, chunk_budget),
        for_reflect,
    ) {
        (true, true) => ChunkFetch::BatchedText,
        (true, false) => ChunkFetch::Batched,
        (false, true) => ChunkFetch::InlineText,
        (false, false) => ChunkFetch::Inline,
    };
    let mut select = request.include.source_facts.map(|options| {
        move |groups: &[&[MemoryId]], texts: SourceTexts<'_>| {
            select_sources(groups, |id| texts.get(id), encoding, options)
        }
    });
    let source_fetch = match &mut select {
        Some(select)
            if request
                .include
                .source_facts
                .is_some_and(|options| use_source_selection(&items, &packed, options)) =>
        {
            SourceFetch::SelectPayloads(select)
        }
        Some(select) => SourceFetch::SelectInline(select),
        None => SourceFetch::All,
    };
    let hydrated = store
        .hydrate_response(
            schema,
            bank,
            ResponseHydration {
                targets: &targets,
                include: &include,
                filter,
                chunk_fetch,
                shared_relations: use_shared_relations(&items, &packed),
                source_fetch,
            },
            |chunk| {
                response.chunks.as_mut().is_some_and(|chunks| {
                    append_chunk(chunks, chunk, &attachment_base, encoding, &mut remaining)
                })
            },
        )
        .await?;
    let units = hydrated.units;
    let visible: Vec<_> = items
        .into_iter()
        .zip(packed)
        .filter_map(|(item, packed)| {
            (packed
                && units
                    .get(&item.fused.id)
                    .is_some_and(|data| filter.matches_response(data)))
            .then_some(item)
        })
        .collect();
    build_results(
        &mut response,
        visible,
        units,
        hydrated.sources,
        &attachment_base,
        include.entities,
        for_reflect,
    )?;
    Ok(response)
}

fn use_shared_relations(items: &[Ranked], packed: &[bool]) -> bool {
    let results = items
        .iter()
        .zip(packed)
        .filter(|(_, keep)| **keep)
        .map(|(item, _)| item);
    let mut sources = results
        .clone()
        .filter(|item| item.unit.fact_type == FactType::Observation)
        .flat_map(|item| item.unit.source_memory_ids.iter().flatten())
        .peekable();
    if sources.peek().is_none() {
        return false;
    }
    let mut seen: HashSet<_> = results.map(|item| &item.fused.id).collect();
    sources
        .filter(|id| !seen.insert(id))
        .nth(SHARED_RELATION_REFS - 1)
        .is_some()
}

fn use_source_selection(
    items: &[Ranked],
    packed: &[bool],
    options: SourceFactsIncludeOptions,
) -> bool {
    let groups = items
        .iter()
        .zip(packed)
        .filter(|(item, keep)| **keep && item.unit.fact_type == FactType::Observation)
        .filter_map(|(item, _)| item.unit.source_memory_ids.as_deref());
    if options.max_tokens_per_observation >= 0 {
        let threshold =
            MIN_SOURCE_SELECTION_REFS.max(size(options.max_tokens_per_observation) / 16);
        return groups.into_iter().any(|ids| ids.len() > threshold);
    }
    if options.max_tokens < 0 {
        return false;
    }
    let threshold = MIN_SOURCE_SELECTION_REFS.max(size(options.max_tokens) / 16);
    let mut sources = HashSet::new();
    groups
        .flatten()
        .any(|id| sources.insert(id) && sources.len() > threshold)
}

fn use_chunk_batches(items: &[Ranked], budget: usize) -> bool {
    let mut chunks = HashSet::new();
    let bytes = items
        .iter()
        .filter_map(|item| item.unit.chunk_hint.as_ref())
        .filter(|(id, _)| chunks.insert(id))
        .fold(0_usize, |total, (_, bytes)| {
            total.saturating_add(usize::try_from(*bytes).unwrap_or_default())
        });
    if chunks.len() > MIN_CHUNK_BATCH_REFS
        && bytes > CHUNK_INLINE_BYTES.max(budget.saturating_mul(16))
    {
        return true;
    }
    let ranked: HashSet<_> = items.iter().map(|item| item.fused.id).collect();
    let mut unestimated_sources = HashSet::new();
    items
        .iter()
        .filter(|item| item.unit.fact_type == FactType::Observation)
        .flat_map(|item| item.unit.source_memory_ids.iter().flatten())
        .any(|id| {
            !ranked.contains(id)
                && unestimated_sources.insert(id)
                && unestimated_sources.len() > CHUNK_UNKNOWN_THRESHOLD
        })
}

fn build_results(
    response: &mut RecallResponse,
    items: Vec<Ranked>,
    mut units: HashMap<MemoryId, RecallHydratedUnit>,
    source_selection: Option<SourceSelection>,
    attachment_base: &str,
    include_entities: bool,
    for_reflect: bool,
) -> Result<()> {
    if let Some(SourceSelection { ids, truncated }) = source_selection {
        let result_ids: HashSet<_> = items.iter().map(|item| item.fused.id).collect();
        let mut facts = BTreeMap::new();
        for id in ids {
            // A fact appearing in both response maps requires two owned payloads.
            let row = if result_ids.contains(&id) {
                units.get(&id).map(|row| RecallHydratedUnit {
                    id: row.id,
                    fact_type: row.fact_type,
                    chunk_id: row.chunk_id.clone(),
                    tags: row.tags.clone(),
                    updated_at: row.updated_at,
                    fact: row.fact.clone(),
                    source_memory_ids: None,
                    entities: Vec::new(),
                    attachments: Vec::new(),
                })
            } else {
                units.remove(&id)
            };
            if let Some(row) = row {
                facts.insert(id, memory(row, attachment_base, None, false, false, false)?);
            }
        }
        response.source_facts = Some(facts);
        response.source_facts_truncated = Some(truncated);
    }
    for item in items {
        let Some(data) = units.remove(&item.fused.id) else {
            continue;
        };
        if let Some(entities) = &mut response.entities {
            for entity in &data.entities {
                entities
                    .entry(entity.canonical_name.clone())
                    .or_insert_with(|| EntityState {
                        entity_id: entity.id,
                        canonical_name: entity.canonical_name.clone(),
                        observations: Vec::new(),
                    });
            }
        }
        response.results.push(memory(
            data,
            attachment_base,
            (!for_reflect).then_some(item.fused.scores),
            include_entities,
            response.source_facts.is_some(),
            true,
        )?);
    }
    Ok(())
}

fn memory(
    data: RecallHydratedUnit,
    attachment_base: &str,
    scores: Option<RecallScores>,
    entities: bool,
    source_facts: bool,
    include_attachments: bool,
) -> Result<RecallResult> {
    let observation = data.fact_type == FactType::Observation;
    let fact = data
        .fact
        .ok_or_else(|| anyhow::anyhow!("Missing recall fact payload"))?;
    let proof_count = if observation { fact.proof_count } else { None };
    let mut memory =
        RecallResult::from_fact(data.id, data.fact_type, data.chunk_id, data.tags, fact);
    memory.entities = (entities && !data.entities.is_empty()).then(|| {
        data.entities
            .into_iter()
            .map(|e| e.canonical_name)
            .collect()
    });
    memory.source_fact_ids =
        (source_facts && observation).then(|| data.source_memory_ids.unwrap_or_default());
    memory.proof_count = proof_count;
    memory.scores = scores;
    if include_attachments {
        memory.attachments = attachments(data.attachments, attachment_base, None);
    }
    Ok(memory)
}

fn chunk_data(
    mut chunk: HydratedChunk,
    attachment_base: &str,
    encoding: Encoding,
    budget: usize,
) -> (ChunkData, usize) {
    let (text, count) = encoding.truncate_and_count(&chunk.chunk_text, budget);
    let prefix_len = text.len();
    let truncated = prefix_len != chunk.chunk_text.len();
    let used = if truncated { budget } else { count };
    chunk.chunk_text.truncate(prefix_len);
    let attachments = attachments(chunk.attachments, attachment_base, Some(&chunk.chunk_text));
    (
        ChunkData {
            id: chunk.chunk_id,
            text: chunk.chunk_text,
            chunk_index: chunk.chunk_index,
            truncated,
            attachments,
        },
        used,
    )
}

fn attachments(
    rows: Vec<HydratedAttachment>,
    attachment_base: &str,
    visible_text: Option<&str>,
) -> Vec<Attachment> {
    let mut seen = HashSet::new();
    rows.into_iter()
        .filter(|row| {
            visible_text.is_none_or(|text| text.contains(&format!("⟦hs-att:{}⟧", row.short_id)))
                && seen.insert(row.short_id.clone())
        })
        .map(|row| Attachment {
            url: format!("{attachment_base}{}", row.short_id),
            id: row.short_id,
            hash: row.attachment_hash,
            kind: row.kind,
            media_type: row.media_type,
            byte_size: row.byte_size,
            filename: row.filename,
        })
        .collect()
}

fn attachment_base(bank: &str) -> String {
    format!("/v1/default/banks/{}/attachments/", path_segment(bank))
}

fn path_segment(value: &str) -> String {
    use std::fmt::Write;
    let mut result = String::new();
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            result.push(char::from(byte));
        } else {
            let _ = write!(result, "%{byte:02X}");
        }
    }
    result
}

fn select_sources<'a>(
    groups: &[&[MemoryId]],
    text: impl Fn(&MemoryId) -> Option<&'a str>,
    encoding: Encoding,
    options: SourceFactsIncludeOptions,
) -> SourceSelection {
    let per_observation = options.max_tokens_per_observation >= 0;
    let budget = if per_observation {
        options.max_tokens_per_observation
    } else {
        options.max_tokens
    };
    let mut remaining = usize::try_from(budget).unwrap_or(usize::MAX);
    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    let mut skipped = HashSet::new();
    let mut counts = HashMap::new();
    for group in groups {
        if per_observation {
            remaining = size(budget);
        }
        for id in *group {
            // The shared budget can only decrease, so a rejected fact cannot
            // fit in any later observation's share of that budget.
            if !per_observation && (seen.contains(id) || skipped.contains(id)) {
                continue;
            }
            let Some(text) = text(id) else {
                continue;
            };
            let count = if budget < 0 {
                Some(0)
            } else if per_observation {
                let count = *counts
                    .entry(*id)
                    .or_insert_with(|| encoding.count_at_most(text, size(budget)));
                count.filter(|&count| count <= remaining)
            } else {
                encoding.count_at_most(text, remaining)
            };
            let Some(count) = count else {
                skipped.insert(*id);
                continue;
            };
            remaining -= count;
            if seen.insert(*id) {
                selected.push(*id);
            }
        }
    }
    SourceSelection {
        ids: selected,
        truncated: skipped.iter().any(|id| !seen.contains(id)),
    }
}

fn append_chunk(
    chunks: &mut BTreeMap<String, ChunkData>,
    chunk: HydratedChunk,
    attachment_base: &str,
    encoding: Encoding,
    remaining: &mut usize,
) -> bool {
    let (data, used) = chunk_data(chunk, attachment_base, encoding, *remaining);
    chunks.insert(data.id.clone(), data);
    *remaining -= used;
    *remaining > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_budget_caches_oversized_sources_without_losing_later_matches() {
        let encoding = Encoding::O200kBase;
        let long = "long mixed evidence 中文 ".repeat(400);
        let ids: Vec<_> = (1..=5).map(uuid::Uuid::from_u128).collect();
        let text = HashMap::from([
            (ids[0], "tea"),
            (ids[1], "apple"),
            (ids[2], long.as_str()),
            (ids[3], ""),
        ]);
        let first = [ids[0], ids[1], ids[2], ids[4]];
        let second = [ids[1], ids[2], ids[3]];
        let groups: &[&[MemoryId]] = &[&first, &second];
        let selected = select_sources(
            groups,
            |id| text.get(id).copied(),
            encoding,
            SourceFactsIncludeOptions {
                max_tokens: 0,
                max_tokens_per_observation: 1,
            },
        );
        assert_eq!(
            selected,
            SourceSelection {
                ids: vec![ids[0], ids[1], ids[3]],
                truncated: true
            }
        );
        let unlimited = select_sources(
            groups,
            |id| text.get(id).copied(),
            encoding,
            SourceFactsIncludeOptions {
                max_tokens: -1,
                max_tokens_per_observation: -1,
            },
        );
        assert_eq!(
            unlimited,
            SourceSelection {
                ids: vec![ids[0], ids[1], ids[2], ids[3]],
                truncated: false
            }
        );
    }

    #[test]
    fn chunk_batch_selection_uses_distinct_byte_hints_and_budget() {
        let mut ranked: Vec<_> = (0..80)
            .map(|index| {
                let id = uuid::Uuid::from_u128(index);
                Ranked {
                    fused: rank::Fused {
                        id,
                        ranks: [None; 4],
                        rrf: 0.0,
                        scores: RecallScores::default(),
                    },
                    unit: hs_store::recall::RecallRankUnit {
                        id,
                        fact_type: FactType::World,
                        text: "fact".into(),
                        context: None,
                        occurred_start: None,
                        occurred_end: None,
                        mentioned_at: None,
                        updated_at: jiff::Timestamp::UNIX_EPOCH,
                        tags: Vec::new(),
                        proof_count: None,
                        source_memory_ids: None,
                        chunk_hint: Some((format!("c{index}"), 64)),
                    },
                }
            })
            .collect();
        assert!(!use_chunk_batches(&ranked, 8192));
        for item in &mut ranked {
            item.unit.chunk_hint.as_mut().unwrap().1 = 20_000;
        }
        assert!(use_chunk_batches(&ranked, 8192));
        assert!(!use_chunk_batches(&ranked, 200_000));
        for item in &mut ranked {
            item.unit.chunk_hint = Some(("shared".into(), 20_000));
        }
        assert!(!use_chunk_batches(&ranked, 8192));
        ranked[0].unit.fact_type = FactType::Observation;
        ranked[0].unit.source_memory_ids = Some((100..180).map(uuid::Uuid::from_u128).collect());
        assert!(use_chunk_batches(&ranked, 8192));
    }

    #[test]
    fn chunk_attachments_only_include_visible_placeholders() {
        let attachment = HydratedAttachment {
            short_id: "123456789abc".into(),
            attachment_hash: "hash".into(),
            media_type: "image/png".into(),
            storage_key: "internal".into(),
            kind: "image".into(),
            byte_size: 64,
            filename: Some("image.png".into()),
        };
        let chunk = HydratedChunk {
            chunk_id: "chunk".into(),
            document_id: "document".into(),
            chunk_index: 1,
            chunk_text: "hello ⟦hs-att:123456789abc⟧".into(),
            attachments: vec![attachment.clone(), attachment],
        };
        let base = attachment_base("team/日本");
        let (short, used) = chunk_data(chunk.clone(), &base, Encoding::O200kBase, 1);
        assert_eq!(used, 1);
        assert!(short.truncated);
        assert_eq!(short.attachments.len(), 0);
        let (full, _) = chunk_data(chunk, &base, Encoding::O200kBase, 100);
        assert_eq!(full.attachments.len(), 1);
        assert!(!full.truncated);
        assert_eq!(
            full.attachments[0].url,
            "/v1/default/banks/team%2F%E6%97%A5%E6%9C%AC/attachments/123456789abc"
        );
    }
}
