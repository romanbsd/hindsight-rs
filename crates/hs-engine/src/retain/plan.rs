use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap},
    ops::Range,
    sync::Arc,
};

use hs_core::{
    Error, Result,
    types::{Document, MemoryId},
};
use hs_store::{
    DocumentVersion, PgStore, RetainChunk, RetainPartCheckpoint, RetainedChunkUnits, Schema,
};
use jiff::Timestamp;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::{
    chunk::{chunks, chunks_parsed, join_pair, join_parts},
    types::{Item, TimestampArg, UpdateMode, positive},
};

pub(super) struct Plan {
    pub(super) prior: Option<Document>,
    pub(super) document: Document,
    pub(super) chunks: Vec<PlannedChunk>,
    pub(super) remove: Vec<MemoryId>,
    pub(super) obsolete_chunks: Vec<String>,
    pub(super) fingerprint: Option<String>,
    pub(super) mutated: bool,
    pub(super) document_changed: bool,
    pub(super) text_policy_changed: bool,
    pub(super) recovered: usize,
    pub(super) resume_end: usize,
    pub(super) chunk_batch: usize,
    pub(super) windows: Vec<Range<usize>>,
    pub(super) context_tokens: Option<Vec<usize>>,
    inherited_append_tags: Option<(Vec<String>, usize)>,
}

pub(super) struct PlannedChunk {
    pub(super) id: String,
    pub(super) index: i32,
    pub(super) hash: String,
    pub(super) text: Option<String>,
    pub(super) write_text: bool,
    text_policy_changed: bool,
    pub(super) item: usize,
    pub(super) tokens: usize,
    pub(super) facts: ChunkFacts,
    remove_end: usize,
}

pub(super) enum ChunkFacts {
    Reuse(Vec<MemoryId>),
    Extract(Option<Timestamp>),
}

impl PlannedChunk {
    pub(super) fn kept(&self) -> bool {
        matches!(self.facts, ChunkFacts::Reuse(_))
    }
    pub(super) fn retained(&self) -> &[MemoryId] {
        match &self.facts {
            ChunkFacts::Reuse(ids) => ids,
            ChunkFacts::Extract(_) => &[],
        }
    }
    pub(super) fn date(&self) -> Option<Timestamp> {
        match self.facts {
            ChunkFacts::Extract(at) => at,
            ChunkFacts::Reuse(_) => None,
        }
    }
}

pub(super) struct DocumentInput<'a> {
    pub(super) bank: &'a str,
    pub(super) id: &'a str,
    pub(super) items: &'a Arc<[Item]>,
    pub(super) document_tags: &'a [String],
    pub(super) embedding: &'a hs_models::embed::ProviderInfo,
    pub(super) reprocess: Option<Timestamp>,
    pub(super) now: Timestamp,
}

impl Plan {
    pub(super) async fn read(
        store: &PgStore,
        s: &Schema<'_>,
        input: &DocumentInput<'_>,
        checkpoint: Option<RetainPartCheckpoint>,
        bank_identity: Uuid,
        slots: &Arc<tokio::sync::Semaphore>,
    ) -> Result<Self> {
        let append = input.items[0].input.update_mode == Some(UpdateMode::Append);
        let prior = store
            .get_retain_document(s, input.bank, input.id, append)
            .await?;
        let (prior, has_text) =
            prior.map_or((None, false), |(doc, has_text)| (Some(doc), has_text));
        let (old, retained) = if prior.is_some() {
            tokio::try_join!(
                store.get_retain_chunks(s, input.bank, input.id, append),
                store.retained_chunk_units(s, input.bank, input.id),
            )?
        } else {
            (Vec::new(), Vec::new())
        };
        Self::build_bounded(
            input,
            prior,
            has_text,
            old,
            retained,
            checkpoint.filter(|part| part.bank_identity == bank_identity),
            slots,
        )
        .await
    }

    async fn build_bounded(
        input: &DocumentInput<'_>,
        prior: Option<Document>,
        has_text: bool,
        old: Vec<RetainChunk>,
        retained: Vec<RetainedChunkUnits>,
        checkpoint: Option<RetainPartCheckpoint>,
        slots: &Arc<tokio::sync::Semaphore>,
    ) -> Result<Self> {
        let work =
            input
                .items
                .iter()
                .map(|item| {
                    item.text()
                        .len()
                        .saturating_add(item.input.context.as_ref().map_or(0, String::len))
                })
                .chain(
                    prior
                        .as_ref()
                        .and_then(|doc| doc.original_text.as_ref())
                        .map(String::len),
                )
                .chain(old.iter().map(|chunk| {
                    96usize.saturating_add(chunk.text.as_ref().map_or(0, String::len))
                }))
                .chain(retained.iter().map(|row| row.ids.len().saturating_mul(16)))
                .fold(0usize, usize::saturating_add);
        if work < hs_core::cpu::CPU_WORK_BYTES {
            return Self::build(input, prior, has_text, &old, retained, checkpoint.as_ref());
        }
        let (bank, id, items, tags, embedding, reprocess, now) = (
            input.bank.to_owned(),
            input.id.to_owned(),
            Arc::clone(input.items),
            input.document_tags.to_vec(),
            input.embedding.clone(),
            input.reprocess,
            input.now,
        );
        hs_core::cpu::bounded_cpu(slots, move || {
            let input = DocumentInput {
                bank: &bank,
                id: &id,
                items: &items,
                document_tags: &tags,
                embedding: &embedding,
                reprocess,
                now,
            };
            Self::build(&input, prior, has_text, &old, retained, checkpoint.as_ref())
        })
        .await?
    }

    fn build(
        input: &DocumentInput<'_>,
        prior: Option<Document>,
        has_text: bool,
        old: &[RetainChunk],
        retained: Vec<RetainedChunkUnits>,
        checkpoint: Option<&RetainPartCheckpoint>,
    ) -> Result<Self> {
        let first = input
            .items
            .first()
            .ok_or_else(|| Error::BadRequest("Retain document has no items".into()))?;
        let append = first.input.update_mode == Some(UpdateMode::Append);
        let (body, pieces, frozen_append) =
            document_pieces(input, first, prior.as_ref(), old, append)?;
        let mut params = retain_params(first).into_owned();
        if let Some(old) = prior
            .as_ref()
            .and_then(|doc| doc.retain_params.as_ref())
            .filter(|_| append)
        {
            // The stored prefix already has its own retain metadata.
            if let Some(event) = old.get("event_date") {
                params["event_date"] = event.clone();
            }
        }

        let delta = input.reprocess.is_none()
            && !old.is_empty()
            && old.iter().all(|chunk| chunk.hash.is_some())
            && (append
                || input.items.len() == 1
                    && prior
                        .as_ref()
                        .and_then(|doc| doc.retain_params.as_ref())
                        .is_some_and(|old| same_extraction(old, &params)));
        let body_hash = match pieces.as_slice() {
            [piece] if piece.text.as_deref() == Some(body.as_str()) => piece.hash.clone(),
            _ => hash(&body),
        };
        // D-066: only reuse a multi-item prefix when the same operation, bank,
        // document version, and source/metadata/extraction plan still agree.
        let fingerprint = first
            .profile
            .fingerprint
            .as_ref()
            .map(|_| plan_fingerprint(input, &body_hash, &pieces))
            .transpose()?;
        let valid_checkpoint = fingerprint.as_deref().and_then(|fingerprint| {
            resume_prefix(checkpoint, prior.as_ref(), fingerprint, input, &pieces, old)
        });
        let resume = valid_checkpoint
            .and_then(|part| usize::try_from(part.end).ok())
            .unwrap_or_default();
        let same_body =
            prior.as_ref().and_then(|doc| doc.content_hash.as_ref()) == Some(&body_hash);
        let (mut planned, remove) =
            plan_chunks(input, pieces, old, retained, delta, resume, same_body)?;
        let chunk_batch = positive(
            first.profile.config.retain_chunk_batch_size,
            "RETAIN_CHUNK_BATCH_SIZE",
        )?;
        let token_batch = positive(
            first.profile.config.retain_batch_tokens,
            "RETAIN_BATCH_TOKENS",
        )?;
        let windows = extraction_windows(&planned, resume, chunk_batch, token_batch);
        // The reference falls back to full retain when no chunk matches,
        // except for a validated frozen append or a resumed operation.
        let accounted = valid_checkpoint.is_some()
            || (delta && (frozen_append || planned.iter().any(PlannedChunk::kept)));
        let context_tokens = accounted.then(|| extraction_context_tokens(input, &planned));
        prune_unused_texts(&mut planned, input.items);
        let document = document_row(input, prior.as_ref(), body, body_hash, params, append);
        let document_changed = prior.as_ref().is_none_or(|old| {
            old.content_hash != document.content_hash
                || old.retain_params != document.retain_params
                || old.tags != document.tags
                || has_text != document.original_text.is_some()
        });
        // Text-policy transitions are applied atomically across the document.
        let text_policy_changed = prior.is_some()
            && (has_text != document.original_text.is_some()
                || planned.iter().any(|chunk| chunk.text_policy_changed));
        let recovered = valid_checkpoint
            .and_then(|part| part.written)
            .unwrap_or_else(|| {
                planned[..resume]
                    .iter()
                    .map(|chunk| chunk.retained().len())
                    .sum()
            });
        let mutated = valid_checkpoint.is_some_and(|part| part.mutated || recovered > 0);
        let inherited_append_tags = inherited_append_tags(input, prior.as_ref(), append)?;
        Ok(Self {
            prior,
            document,
            obsolete_chunks: obsolete_chunks(old, &planned),
            chunks: planned,
            remove,
            fingerprint,
            mutated,
            document_changed,
            text_policy_changed,
            recovered,
            resume_end: resume,
            chunk_batch,
            windows,
            context_tokens,
            inherited_append_tags,
        })
    }

    // Omitted append tags belong to the same prior document snapshot checked at
    // commit, including on retries after a concurrent retag.
    pub(super) fn tags_for<'a>(&'a self, item: &'a Item) -> &'a [String] {
        if item.input.tags.is_none()
            && let Some((tags, _)) = &self.inherited_append_tags
        {
            return tags;
        }
        &item.tags
    }

    pub(super) fn tag_bytes_for(&self, item: &Item) -> usize {
        if item.input.tags.is_none()
            && let Some((_, bytes)) = self.inherited_append_tags.as_ref()
        {
            return *bytes;
        }
        item.tag_bytes
    }

    /// Obsolete IDs are ordered by chunk, followed by any unmatched old tail.
    /// The commit and neighbor phases can borrow the same array without copying.
    pub(super) fn removals(&self, range: std::ops::Range<usize>) -> &[MemoryId] {
        let start = self.removal_offset(range.start);
        let end = if range.end == self.chunks.len() {
            self.remove.len()
        } else {
            self.removal_offset(range.end)
        };
        &self.remove[start..end]
    }

    pub(super) fn remaining_removals(&self, start: usize) -> &[MemoryId] {
        &self.remove[self.removal_offset(start)..]
    }

    fn removal_offset(&self, index: usize) -> usize {
        index
            .checked_sub(1)
            .map_or(0, |previous| self.chunks[previous].remove_end)
    }
}

// Reused chunks travel with a contiguous write window for stable output order
// and checkpoints, but consume neither extraction slots nor source tokens.
/// Keep source text only when a write or a dirty chunk's prompt needs it.
fn prune_unused_texts(chunks: &mut [PlannedChunk], items: &[Item]) {
    for index in 0..chunks.len() {
        if !chunks[index].kept() {
            continue;
        }
        let needs_neighbor = |neighbor: &PlannedChunk| {
            !neighbor.kept()
                && items[neighbor.item]
                    .profile
                    .config
                    .retain_chunk_context_tokens
                    > 0
        };
        let needed = chunks[index].write_text
            && items[chunks[index].item].profile.config.store_document_text
            || index
                .checked_sub(1)
                .and_then(|previous| chunks.get(previous))
                .is_some_and(needs_neighbor)
            || chunks.get(index + 1).is_some_and(needs_neighbor);
        if !needed {
            chunks[index].text = None;
        }
    }
}

fn obsolete_chunks(old: &[RetainChunk], planned: &[PlannedChunk]) -> Vec<String> {
    let ids: std::collections::HashSet<_> = planned.iter().map(|chunk| chunk.id.as_str()).collect();
    old.iter()
        .filter(|chunk| !ids.contains(chunk.id.as_str()))
        .map(|chunk| chunk.id.clone())
        .collect()
}

fn extraction_windows(
    chunks: &[PlannedChunk],
    resume: usize,
    chunk_batch: usize,
    token_batch: usize,
) -> Vec<Range<usize>> {
    let mut windows = Vec::new();
    let mut start = resume;
    let mut count = 0;
    let mut tokens = 0_usize;
    for (index, chunk) in chunks.iter().enumerate().skip(resume) {
        if chunk.kept() {
            continue;
        }
        if count > 0 && (count == chunk_batch || tokens.saturating_add(chunk.tokens) > token_batch)
        {
            windows.push(start..index);
            start = index;
            count = 0;
            tokens = 0;
        }
        count += 1;
        tokens = tokens.saturating_add(chunk.tokens);
    }
    if start < chunks.len() {
        windows.push(start..chunks.len());
    }
    windows
}

fn extraction_context_tokens(input: &DocumentInput<'_>, planned: &[PlannedChunk]) -> Vec<usize> {
    let mut tokens = vec![None; input.items.len()];
    for chunk in planned.iter().filter(|chunk| !chunk.kept()) {
        tokens[chunk.item].get_or_insert_with(|| input.items[chunk.item].context_tokens());
    }
    tokens.into_iter().map(Option::unwrap_or_default).collect()
}

fn inherited_append_tags(
    input: &DocumentInput<'_>,
    prior: Option<&Document>,
    append: bool,
) -> Result<Option<(Vec<String>, usize)>> {
    let Some(doc) = prior.filter(|doc| {
        append && !doc.tags.is_empty() && input.items.iter().any(|item| item.input.tags.is_none())
    }) else {
        return Ok(None);
    };
    let tags: Vec<_> = doc
        .tags
        .iter()
        .chain(input.document_tags)
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let bytes = serde_json::to_vec(&tags)
        .map_err(anyhow::Error::from)?
        .len();
    Ok(Some((tags, bytes)))
}

fn plan_chunks(
    input: &DocumentInput<'_>,
    pieces: Vec<Piece>,
    old: &[RetainChunk],
    retained: Vec<RetainedChunkUnits>,
    delta: bool,
    resume: usize,
    same_body: bool,
) -> Result<(Vec<PlannedChunk>, Vec<MemoryId>)> {
    let mut by_chunk = HashMap::with_capacity(retained.len());
    let mut unassigned = Vec::new();
    for units in retained {
        if let Some(id) = units.chunk_id {
            by_chunk.insert(id, (units.ids, units.at));
        } else {
            unassigned.extend(units.ids);
        }
    }
    let mut dates: HashMap<&str, Timestamp> = HashMap::new();
    for chunk in old {
        if let Some(hash) = chunk.hash.as_deref()
            && let Some(at) = by_chunk.get(&chunk.id).and_then(|(_, at)| *at)
        {
            dates
                .entry(hash)
                .and_modify(|previous| *previous = (*previous).min(at))
                .or_insert(at);
        }
    }
    let fallback = same_body.then(|| dates.values().copied().max()).flatten();
    let append_date = old
        .last()
        .and_then(|chunk| by_chunk.get(&chunk.id))
        .and_then(|(_, at)| *at);
    let mut remove = Vec::new();
    let mut planned = Vec::with_capacity(pieces.len());
    for (index, piece) in pieces.into_iter().enumerate() {
        let chunk_index = i32::try_from(index)
            .map_err(|_| Error::BadRequest("Too many chunks in retain document".into()))?;
        let chunk_id = format!("{}_{}_{index}", input.bank, input.id);
        let old = old
            .binary_search_by_key(&chunk_index, |chunk| chunk.index)
            .ok()
            .map(|i| &old[i])
            .filter(|chunk| chunk.id == chunk_id);
        let changed = old.is_none_or(|chunk| chunk.hash.as_ref() != Some(&piece.hash));
        let kept = !changed && (delta || index < resume);
        // The desired text policy is independent of whether the content hash changed.
        let store_text = input.items[piece.item].profile.config.store_document_text;
        let has_text = store_text
            && piece.text.as_ref().map_or_else(
                || old.is_some_and(|chunk| chunk.has_text),
                |text| !text.is_empty(),
            );
        let storage_changed = old.is_some_and(|chunk| chunk.has_text != has_text);
        let write_text = changed || storage_changed;
        let text_policy_changed = storage_changed && (!changed || !store_text);
        let ids = by_chunk
            .remove(&chunk_id)
            .map_or_else(Vec::new, |(ids, _)| ids);
        let item = &input.items[piece.item];
        let facts = if kept {
            ChunkFacts::Reuse(ids)
        } else {
            // Python keeps the first date of a matching chunk (or the stored
            // tail for a default-dated recut append); explicit dates win.
            let at = if matches!(item.input.timestamp, TimestampArg::Now) {
                dates
                    .get(piece.hash.as_str())
                    .copied()
                    .or(if piece.recut_tail { append_date } else { None })
                    .or(fallback)
                    .or(item.at)
            } else {
                item.at
            };
            remove.extend(ids);
            ChunkFacts::Extract(at)
        };
        let tokens = if kept {
            0
        } else {
            input.items[piece.item]
                .profile
                .config
                .tokenizer_encoding
                .count(piece.text.as_deref().ok_or(Error::Replan)?)
        };
        planned.push(PlannedChunk {
            id: chunk_id,
            index: chunk_index,
            hash: piece.hash,
            text: piece.text,
            write_text,
            text_policy_changed,
            item: piece.item,
            tokens,
            facts,
            remove_end: remove.len(),
        });
    }
    remove.extend(by_chunk.into_values().flat_map(|(ids, _)| ids));
    remove.extend(unassigned);
    Ok((planned, remove))
}

fn resume_prefix<'a>(
    checkpoint: Option<&'a RetainPartCheckpoint>,
    prior: Option<&Document>,
    fingerprint: &str,
    input: &DocumentInput<'_>,
    pieces: &[Piece],
    old: &[RetainChunk],
) -> Option<&'a RetainPartCheckpoint> {
    checkpoint.filter(|part| {
        prior.map(DocumentVersion::from).as_ref() == Some(&part.version)
            && part.fingerprint == fingerprint
            && usize::try_from(part.end).is_ok_and(|end| {
                end > 0
                    && end <= pieces.len()
                    && end <= old.len()
                    && pieces[..end].iter().zip(&old[..end]).enumerate().all(
                        |(index, (piece, chunk))| {
                            chunk.index == i32::try_from(index).unwrap_or(-1)
                                && chunk.id == format!("{}_{}_{index}", input.bank, input.id)
                                && chunk.hash.as_ref() == Some(&piece.hash)
                        },
                    )
            })
    })
}

struct Piece {
    item: usize,
    hash: String,
    text: Option<String>,
    recut_tail: bool,
}

impl Piece {
    fn new(item: usize, text: String) -> Self {
        Self {
            item,
            hash: hash(&text),
            text: Some(text),
            recut_tail: false,
        }
    }
}

fn document_pieces(
    input: &DocumentInput<'_>,
    first: &Item,
    prior: Option<&Document>,
    old: &[RetainChunk],
    append: bool,
) -> Result<(String, Vec<Piece>, bool)> {
    let stored = if append {
        prior
            .map(|doc| {
                doc.original_text.as_deref().ok_or_else(|| {
                    Error::Conflict(
                        "Cannot append when the original document text is unavailable".into(),
                    )
                })
            })
            .transpose()?
    } else {
        None
    };
    let mut parts = Vec::with_capacity(input.items.len() + usize::from(stored.is_some()));
    parts.extend(stored);
    parts.extend(input.items.iter().map(Item::text));
    let (body, mut parsed) = if let [text] = parts.as_slice() {
        ((*text).into(), vec![None])
    } else {
        join_parts(&parts)
    };
    let mut parsed_items = parsed.split_off(usize::from(stored.is_some())).into_iter();
    let stored_parsed = parsed.pop().flatten();
    let first_parsed = parsed_items.next().flatten();
    let mut pieces = Vec::new();
    let tail = stored.and_then(|stored| frozen_tail(stored, old, input, stored_parsed.as_deref()));
    if let Some(stored) = stored {
        if let Some(last) = tail {
            // D-066: only the final two stored chunk texts are loaded for append.
            for chunk in &old[..old.len() - 1] {
                pieces.push(Piece {
                    item: 0,
                    hash: chunk.hash.clone().ok_or(Error::Replan)?,
                    text: chunk.text.clone(),
                    recut_tail: false,
                });
            }
            let old_pieces = if matches!(first.input.timestamp, TimestampArg::Now) {
                chunk_text(last, first)?.len()
            } else {
                0
            };
            let (text, parsed) = join_pair(last, first.text(), None, first_parsed);
            pieces.extend(
                chunk_text_parsed(&text, first, parsed)?
                    .into_iter()
                    .enumerate()
                    .map(|(index, text)| {
                        let mut piece = Piece::new(0, text);
                        piece.recut_tail = index < old_pieces;
                        piece
                    }),
            );
        } else {
            let (text, parsed) = join_pair(stored, first.text(), stored_parsed, first_parsed);
            pieces.extend(
                chunk_text_parsed(&text, first, parsed)?
                    .into_iter()
                    .map(|text| Piece::new(0, text)),
            );
        }
    } else {
        pieces.extend(
            chunk_text_parsed(first.text(), first, first_parsed.map(Value::Array))?
                .into_iter()
                .map(|text| Piece::new(0, text)),
        );
    }
    for (i, item) in input.items.iter().enumerate().skip(1) {
        pieces.extend(
            chunk_text_parsed(
                item.text(),
                item,
                parsed_items.next().flatten().map(Value::Array),
            )?
            .into_iter()
            .map(|text| Piece::new(i, text)),
        );
    }
    Ok((body, pieces, tail.is_some()))
}

fn frozen_tail<'a>(
    stored: &str,
    old: &'a [RetainChunk],
    input: &DocumentInput<'_>,
    stored_parsed: Option<&[Value]>,
) -> Option<&'a str> {
    let tail = old.last()?.text.as_deref()?;
    let valid = old.iter().enumerate().all(|(index, chunk)| {
        usize::try_from(chunk.index).ok() == Some(index)
            && chunk.id == format!("{}_{}_{index}", input.bank, input.id)
            && chunk.hash.is_some()
            && (index + 2 < old.len()
                || chunk
                    .text
                    .as_ref()
                    .is_some_and(|text| chunk.hash.as_deref() == Some(hash(text).as_str())))
    });
    (valid
        && ends_body(
            stored,
            tail,
            old.len()
                .checked_sub(2)
                .and_then(|index| old.get(index))
                .and_then(|chunk| chunk.text.as_deref()),
            stored_parsed,
        ))
    .then_some(tail)
}

fn plan_fingerprint(
    input: &DocumentInput<'_>,
    body_hash: &str,
    pieces: &[Piece],
) -> Result<String> {
    let mut digest = Sha256::new();
    digest.update(
        serde_json::to_vec(&(
            body_hash,
            input.document_tags,
            input.embedding.provider,
            &input.embedding.model,
            input.embedding.dimension,
        ))
        .map_err(anyhow::Error::from)?,
    );
    for item in input.items.iter() {
        digest.update(
            serde_json::to_vec(&(retain_params(item), &item.profile.fingerprint))
                .map_err(anyhow::Error::from)?,
        );
    }
    for piece in pieces {
        digest.update(piece.item.to_le_bytes());
        digest.update(piece.hash.as_bytes());
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn document_row(
    input: &DocumentInput<'_>,
    prior: Option<&Document>,
    body: String,
    body_hash: String,
    params: Value,
    append: bool,
) -> Document {
    let mut tags = input.document_tags.iter().cloned().collect::<BTreeSet<_>>();
    tags.extend(
        input
            .items
            .iter()
            .flat_map(|item| item.input.tags.iter().flatten().cloned()),
    );
    if let Some(old) = prior.filter(|_| append) {
        tags.extend(old.tags.iter().cloned());
    }
    Document {
        id: input.id.into(),
        bank_id: input.bank.into(),
        original_text: input
            .items
            .iter()
            .all(|item| item.profile.config.store_document_text)
            .then_some(body),
        content_hash: Some(body_hash),
        created_at: prior.map_or(input.now, |doc| doc.created_at),
        updated_at: prior.map_or(input.now, |doc| doc.updated_at),
        retain_params: Some(params),
        tags: tags.into_iter().collect(),
        file_storage_key: prior.and_then(|doc| doc.file_storage_key.clone()),
        file_original_name: prior.and_then(|doc| doc.file_original_name.clone()),
        file_content_type: prior.and_then(|doc| doc.file_content_type.clone()),
    }
}

pub(super) fn chunk_text(text: &str, item: &Item) -> Result<Vec<String>> {
    chunk_text_parsed(text, item, None)
}

fn chunk_text_parsed(text: &str, item: &Item, parsed: Option<Value>) -> Result<Vec<String>> {
    let config = &item.profile.config;
    let limit = positive(config.retain_chunk_size, "RETAIN_CHUNK_SIZE")?;
    let structured = config
        .retain_structured_chunk_size
        .map(|n| positive(n, "RETAIN_STRUCTURED_CHUNK_SIZE"))
        .transpose()?
        .unwrap_or(limit);
    let images = positive(
        config.retain_max_attachments_per_chunk,
        "RETAIN_MAX_ATTACHMENTS_PER_CHUNK",
    )?;
    Ok(if let Some(parsed) = parsed {
        chunks_parsed(text, limit, structured, images, Some(parsed))
    } else {
        chunks(text, limit, structured, images)
    })
}

pub(super) fn hash(text: &str) -> String {
    format!("{:x}", Sha256::digest(text))
}

fn json_tail_of(chunk: &Value, body: &Value) -> bool {
    match (chunk, body) {
        (Value::String(chunk), Value::String(body)) => !chunk.is_empty() && body.ends_with(chunk),
        (Value::Array(chunk), Value::Array(body)) => chunk
            .last()
            .zip(body.last())
            .is_some_and(|(chunk, body)| json_tail_of(chunk, body)),
        (Value::Object(chunk), Value::Object(body)) => chunk.iter().all(|(key, value)| {
            body.get(key)
                .is_some_and(|original| value == original || json_tail_of(value, original))
        }),
        _ => chunk == body,
    }
}

fn json_entries_end(chunk: &[Value], body: &[Value]) -> bool {
    let Some(tail) = body
        .len()
        .checked_sub(chunk.len())
        .and_then(|start| body.get(start..))
    else {
        return false;
    };
    !chunk.is_empty()
        && chunk
            .iter()
            .zip(tail)
            .enumerate()
            .all(|(i, (value, original))| {
                value == original
                    || ((i == 0 || i + 1 == chunk.len()) && json_tail_of(value, original))
            })
}

fn ends_body(body: &str, tail: &str, previous: Option<&str>, parsed: Option<&[Value]>) -> bool {
    let as_entries = |text: &str| -> Option<Vec<Value>> {
        let entries = match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(entries)) => entries,
            Ok(value @ Value::Object(_)) => vec![value],
            Err(_) => text
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(serde_json::from_str)
                .collect::<std::result::Result<_, _>>()
                .ok()?,
            _ => return None,
        };
        (!entries.is_empty()).then_some(entries)
    };
    if let Some(tail) = as_entries(tail) {
        let entries;
        let body = if let Some(body) = parsed {
            body
        } else {
            let Some(parsed) = as_entries(body) else {
                return false;
            };
            entries = parsed;
            &entries
        };
        if !json_entries_end(&tail, body) {
            return false;
        }
        let start = body.len() - tail.len();
        if body.get(start) == tail.first()
            && let Some(previous) = previous.and_then(as_entries)
        {
            return json_entries_end(&previous, &body[..start]);
        }
        return true;
    }
    // Legacy chunkers may have cut a serialized string between entries.
    if body.trim_end().ends_with(tail.trim_end()) {
        return true;
    }
    let alnum_tail = |text: &str| {
        text.chars()
            .rev()
            .take(4000)
            .filter(|c| c.is_alphanumeric())
            .take(200)
            .collect::<Vec<_>>()
    };
    let tail = alnum_tail(tail);
    !tail.is_empty() && alnum_tail(body).starts_with(&tail)
}

fn retain_params(item: &Item) -> Cow<'_, Value> {
    if item.profile.fingerprint.is_some() {
        Cow::Borrowed(
            item.recovery_params
                .get_or_init(|| build_retain_params(&item.input)),
        )
    } else {
        Cow::Owned(build_retain_params(&item.input))
    }
}

fn build_retain_params(input: &super::RetainItem) -> Value {
    let mut params = json!({});
    if let Some(context) = &input.context {
        params["context"] = json!(context);
    }
    if let Some(metadata) = &input.metadata {
        params["metadata"] = json!(metadata);
    }
    if let Some(tags) = &input.tags {
        params["tags"] = json!(tags);
    }
    if let Some(scopes) = &input.observation_scopes {
        params["observation_scopes"] = json!(scopes);
    }
    if let Some(strategy) = &input.strategy {
        params["strategy"] = json!(strategy);
    }
    if let Some(entities) = &input.entities {
        params["entities"] = json!(entities);
    }
    if !input.resolve_entities {
        params["resolve_entities"] = json!(false);
    }
    match &input.timestamp {
        TimestampArg::At(text) => params["event_date"] = json!(text),
        TimestampArg::Unset => params["event_date"] = Value::Null,
        TimestampArg::Now => {}
    }
    params
}

fn same_extraction(old: &Value, new: &Value) -> bool {
    [
        "context",
        "event_date",
        "entities",
        "resolve_entities",
        "strategy",
    ]
    .iter()
    .all(|key| old.get(key) == new.get(key))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_items(text: &str, config: hs_core::config::HindsightConfig) -> Arc<[Item]> {
        let item =
            serde_json::from_value(json!({"content":text,"context":"Compiler project"})).unwrap();
        super::super::prepare_items(
            vec![("doc".into(), vec![(0, item)])],
            &Arc::new(config),
            Timestamp::UNIX_EPOCH,
            &[],
            true,
        )
        .unwrap()
        .pop()
        .unwrap()
        .1
    }

    fn fixture_embedding() -> hs_models::embed::ProviderInfo {
        hs_models::embed::ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 3,
        }
    }

    #[test]
    fn frozen_structured_tail_matches_split_entry_and_checks_repeated_turn_boundary() {
        let body = r#"[{"role":"user","content":"continue"},{"role":"assistant","content":"a long answer with final words"},{"role":"user","content":"continue"}]"#;
        let partial = r#"[{"role":"assistant","content":"final words"},{"role":"user","content":"continue"}]"#;
        let whole = r#"[{"role":"user","content":"continue"}]"#;
        let wrong = r#"[{"role":"user","content":"continue"}]"#;
        let anchor = r#"[{"role":"assistant","content":"final words"}]"#;
        assert!(ends_body(body, partial, None, None));
        assert!(!ends_body(body, whole, Some(wrong), None));
        assert!(ends_body(body, whole, Some(anchor), None));
        let body = "{\"role\":\"user\",\"content\":\"hello\"}\n{\"role\":\"assistant\",\"content\":\"long ending\"}";
        assert!(ends_body(
            body,
            r#"{"role":"assistant","content":"ending"}"#,
            None,
            None
        ));
        assert!(!ends_body(
            body,
            r#"{"role":"assistant","content":"not ending"}"#,
            None,
            None
        ));
    }

    #[test]
    fn retained_text_keeps_only_writes_and_neighbor_context() {
        let items = fixture_items(
            "source",
            hs_core::config::HindsightConfig {
                retain_chunk_context_tokens: 5,
                retain_extraction_mode: "chunks".into(),
                ..Default::default()
            },
        );
        let mut chunks = (0..7)
            .map(|index| PlannedChunk {
                id: index.to_string(),
                index,
                hash: String::new(),
                text: Some(index.to_string()),
                write_text: index == 6,
                text_policy_changed: false,
                item: 0,
                tokens: 0,
                facts: if index == 3 {
                    ChunkFacts::Extract(None)
                } else {
                    ChunkFacts::Reuse(Vec::new())
                },
                remove_end: 0,
            })
            .collect::<Vec<_>>();
        prune_unused_texts(&mut chunks, &items);
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.text.as_deref())
                .collect::<Vec<_>>(),
            [None, None, Some("2"), Some("3"), Some("4"), None, Some("6")]
        );
        let (first, second) = (retain_params(&items[0]), retain_params(&items[0]));
        assert!(std::ptr::eq(first.as_ref(), second.as_ref()));
        assert!(items[0].recovery_params.get().is_some());
    }

    #[tokio::test]
    async fn bounded_planning_uses_workers_only_for_large_inputs() {
        let slots = Arc::new(tokio::sync::Semaphore::new(0));
        slots.close();
        let embedding = fixture_embedding();
        for (text, large) in [
            ("compiler".into(), false),
            ("long source ".repeat(32_000), true),
        ] {
            let items = fixture_items(
                &text,
                hs_core::config::HindsightConfig {
                    retain_extraction_mode: "chunks".into(),
                    ..Default::default()
                },
            );
            let input = DocumentInput {
                bank: "bank",
                id: "doc",
                items: &items,
                document_tags: &[],
                embedding: &embedding,
                now: Timestamp::UNIX_EPOCH,
                reprocess: None,
            };
            let result =
                Plan::build_bounded(&input, None, false, Vec::new(), Vec::new(), None, &slots)
                    .await;
            if large {
                assert!(matches!(result, Err(Error::Cancelled)));
            } else {
                assert_eq!(result.unwrap().chunks[0].hash, hash("compiler"));
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "release-mode retain planning scheduler benchmark"]
    async fn benchmark_plan_worker() {
        use std::time::Instant;
        let slots = Arc::new(tokio::sync::Semaphore::new(4));
        for repeats in [30, 10_000, 60_000] {
            let items = fixture_items(
                &"Compiler evidence and context. 中華.\n".repeat(repeats),
                hs_core::config::HindsightConfig {
                    retain_extraction_mode: "chunks".into(),
                    ..Default::default()
                },
            );
            let embedding = fixture_embedding();
            let input = DocumentInput {
                bank: "bank",
                id: "doc",
                items: &items,
                document_tags: &[],
                embedding: &embedding,
                reprocess: None,
                now: Timestamp::UNIX_EPOCH,
            };
            let reference = Plan::build(&input, None, false, &[], Vec::new(), None).unwrap();
            let mut times = [Vec::new(), Vec::new()];
            let mut delays = [Vec::new(), Vec::new()];
            for round in 0..7 {
                for which in [round % 2, 1 - round % 2] {
                    let now = Instant::now();
                    let pulse = tokio::spawn(async move { now.elapsed() });
                    let plan = if which == 0 {
                        Plan::build(&input, None, false, &[], Vec::new(), None).unwrap()
                    } else {
                        Plan::build_bounded(
                            &input,
                            None,
                            false,
                            Vec::new(),
                            Vec::new(),
                            None,
                            &slots,
                        )
                        .await
                        .unwrap()
                    };
                    times[which].push(now.elapsed());
                    delays[which].push(pulse.await.unwrap());
                    assert_eq!(plan.document.content_hash, reference.document.content_hash);
                    assert_eq!(plan.fingerprint, reference.fingerprint);
                    assert_eq!(
                        plan.chunks
                            .iter()
                            .map(|c| (&c.id, &c.hash, &c.text, c.tokens))
                            .collect::<Vec<_>>(),
                        reference
                            .chunks
                            .iter()
                            .map(|c| (&c.id, &c.hash, &c.text, c.tokens))
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(plan.windows, reference.windows);
                }
            }
            for sample in times.iter_mut().chain(&mut delays) {
                sample.sort_unstable();
            }
            println!(
                "plan bytes={} chunks={}: inline {:?}, bounded {:?}, scheduler {:?}->{:?}",
                items[0].text().len(),
                reference.chunks.len(),
                times[0][3],
                times[1][3],
                delays[0][3],
                delays[1][3]
            );
        }
    }

    #[test]
    fn windows_bound_dirty_count_and_tokens_with_reused_prefixes_and_tails() {
        let chunks: Vec<_> = [
            None,
            Some(3),
            None,
            Some(4),
            None,
            Some(12),
            None,
            Some(2),
            None,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, tokens)| PlannedChunk {
            id: index.to_string(),
            index: i32::try_from(index).unwrap(),
            hash: String::new(),
            text: None,
            write_text: false,
            text_policy_changed: false,
            item: 0,
            tokens: tokens.unwrap_or_default(),
            facts: tokens.map_or_else(
                || ChunkFacts::Reuse(Vec::new()),
                |_| ChunkFacts::Extract(None),
            ),
            remove_end: 0,
        })
        .collect();
        assert_eq!(extraction_windows(&chunks, 0, 2, 10), [0..5, 5..7, 7..9]);
        assert_eq!(
            extraction_windows(&chunks, 3, 4, 20),
            std::slice::from_ref(&(3..9))
        );
        assert_eq!(
            extraction_windows(&chunks, 8, 1, 1),
            std::slice::from_ref(&(8..9))
        );
        assert_eq!(
            extraction_windows(&chunks, 9, 1, 1),
            Vec::<Range<usize>>::new()
        );
    }
}
