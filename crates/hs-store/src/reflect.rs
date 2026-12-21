//! Scoped, narrow source reads for reflect.
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};
use tokio::sync::Semaphore;

use futures_util::TryStreamExt;
use hs_core::{
    Result,
    cpu::{CPU_WORK_BYTES, bounded_cpu, charge, charge_object, charge_value},
    tokens::Encoding,
    types::{FactType, MemoryId},
};
use serde_json::Value;
use sqlx::{Connection, QueryBuilder, Row};

use crate::{
    PgFactType, PgStore, Schema, db,
    recall::{RecallHydratedFact, decode_recall_fact},
    tags::TagFilter,
    types::optional_json,
};

/// Visible memory payload and source visibility from a single snapshot.
pub struct ReflectMemory {
    pub id: MemoryId,
    pub fact_type: FactType,
    pub chunk_id: Option<String>,
    pub tags: Vec<String>,
    pub fact: RecallHydratedFact,
    pub document_visible: bool,
}

/// Document fields needed by expansion, fetched once per distinct visible document.
struct ReflectDocument {
    retain_params: Option<Value>,
}

struct ReflectChunk {
    id: String,
    document_id: String,
    index: i32,
}

/// The largest text-token allowance available to an expansion. Source prefixes
/// are speculative until the tokenizer proves they cover the remaining budget.
#[derive(Clone, Copy)]
pub struct ReflectSourceBudget<'a> {
    pub encoding: Encoding,
    pub tokens: usize,
    pub cpu_slots: Option<&'a Arc<Semaphore>>,
}

impl ReflectSourceBudget<'_> {
    fn probe_chars(self) -> i32 {
        // Larger probes on every source regressed at the maximum tool budget.
        // Bound speculative reads and complete only sources still needed.
        const MAX_PROBE_CHARS: i32 = 9024;
        i32::try_from(self.tokens.saturating_mul(8).saturating_add(1024))
            .unwrap_or(MAX_PROBE_CHARS)
            .min(MAX_PROBE_CHARS)
    }
}

/// An expansion's sources share the snapshot's owned text. Byte ends were
/// produced by exactly one token-budget pass in request order.
#[derive(Default)]
pub struct ReflectExpansions {
    memories: HashMap<MemoryId, PackedMemory>,
    documents: HashMap<String, SourceEntry<ReflectDocument>>,
    chunks: HashMap<String, SourceEntry<ReflectChunk>>,
}

struct PackedMemory {
    memory: ReflectMemory,
    document: Option<(String, Option<usize>)>,
    chunk: Option<(String, usize)>,
}

pub struct PackedDocument<'a> {
    pub text: Option<&'a str>,
    pub retain_params: Option<&'a Value>,
}

pub struct PackedChunk<'a> {
    pub id: &'a str,
    pub text: &'a str,
    pub document_id: &'a str,
    pub index: i32,
}

pub struct ReflectExpansion<'a> {
    pub memory: ReflectMemory,
    pub document: Option<PackedDocument<'a>>,
    pub chunk: Option<PackedChunk<'a>>,
}

impl ReflectExpansions {
    /// Estimate the work of projecting the packed expansion, including the
    /// repeated source prefixes and metadata that will be copied per memory.
    #[must_use]
    pub fn fits_projection(&self, mut remaining: usize) -> bool {
        self.memories.values().all(|packed| {
            let fact = &packed.memory.fact;
            charge(&mut remaining, 128)
                && charge(&mut remaining, fact.text.len())
                && charge(&mut remaining, fact.context.as_ref().map_or(0, String::len))
                && charge_object(&mut remaining, &fact.metadata)
                && packed
                    .memory
                    .tags
                    .iter()
                    .all(|tag| charge(&mut remaining, tag.len().saturating_add(1)))
                && charge(
                    &mut remaining,
                    fact.document_id.as_ref().map_or(0, String::len),
                )
                && charge(
                    &mut remaining,
                    packed.memory.chunk_id.as_ref().map_or(0, String::len),
                )
                && packed.document.as_ref().is_none_or(|(key, end)| {
                    charge(&mut remaining, key.len().saturating_add(end.unwrap_or(0)))
                        && self
                            .documents
                            .get(key)
                            .and_then(|source| source.metadata.retain_params.as_ref())
                            .is_none_or(|params| {
                                charge_value(&mut remaining, params)
                                    && params
                                        .get("metadata")
                                        .is_none_or(|value| charge_value(&mut remaining, value))
                            })
                })
                && packed.chunk.as_ref().is_none_or(|(key, end)| {
                    charge(&mut remaining, key.len().saturating_add(*end))
                        && self.chunks.get(key).is_none_or(|source| {
                            charge(&mut remaining, source.metadata.document_id.len())
                        })
                })
        })
    }

    /// Consume a visible memory and borrow only its already-packed source texts.
    /// # Errors
    /// Returns an error if an internal packed source range is inconsistent.
    pub fn remove(&mut self, id: MemoryId) -> Result<Option<ReflectExpansion<'_>>> {
        let Some(PackedMemory {
            memory,
            document,
            chunk,
        }) = self.memories.remove(&id)
        else {
            return Ok(None);
        };
        let document = document
            .map(|(key, end)| {
                let source = self
                    .documents
                    .get(&key)
                    .ok_or_else(|| anyhow::anyhow!("Missing packed document"))?;
                let text = match (&source.text.value, end) {
                    (Some(text), Some(end)) => Some(packed_slice(text, end)?),
                    (None, None) => None,
                    _ => return Err(anyhow::anyhow!("Missing packed document text").into()),
                };
                Ok::<_, hs_core::Error>(PackedDocument {
                    text,
                    retain_params: source.metadata.retain_params.as_ref(),
                })
            })
            .transpose()?;
        let chunk = chunk
            .map(|(key, end)| {
                let source = self
                    .chunks
                    .get(&key)
                    .ok_or_else(|| anyhow::anyhow!("Missing packed chunk"))?;
                let text = source
                    .text
                    .value
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("Missing packed chunk text"))?;
                Ok::<_, hs_core::Error>(PackedChunk {
                    id: &source.metadata.id,
                    text: packed_slice(text, end)?,
                    document_id: &source.metadata.document_id,
                    index: source.metadata.index,
                })
            })
            .transpose()?;
        Ok(Some(ReflectExpansion {
            memory,
            document,
            chunk,
        }))
    }
}

fn packed_slice(text: &str, end: usize) -> Result<&str> {
    text.get(..end)
        .ok_or_else(|| anyhow::anyhow!("Invalid packed reflect source range").into())
}

impl PgStore {
    /// Return visible source expansions with the text budget applied exactly
    /// once. Incomplete probes are completed only when they are needed.
    /// # Errors
    /// Propagates invalid tag predicates and database errors.
    pub async fn reflect_sources_bounded(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
        filter: &TagFilter,
        include_documents: bool,
        budget: ReflectSourceBudget<'_>,
    ) -> Result<ReflectExpansions> {
        if ids.is_empty() {
            return Ok(ReflectExpansions::default());
        }
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let mut sources = load_sources(
            &mut tx,
            s,
            bank,
            ids,
            filter,
            include_documents,
            InitialProbe {
                chars: budget.probe_chars(),
                window: Some(i64::from(INITIAL_PREFIX_WINDOW)),
            },
        )
        .await?;
        let memories = pack_sources(&mut tx, s, bank, ids, &mut sources, budget).await?;
        tx.commit().await.map_err(db)?;
        // All byte endpoints are known, so unreferenced suffixes cannot
        // affect any subsequent tokenization. Release them before projection.
        sources.compact();
        Ok(ReflectExpansions {
            memories,
            documents: sources.documents,
            chunks: sources.chunks,
        })
    }
}

struct SourceEntry<T> {
    metadata: T,
    text: SourceText,
}

struct SourceText {
    value: Option<String>,
    needs_verification: bool,
    bytes: usize,
    complete_tokens: Option<usize>,
    packed_end: usize,
    #[cfg(test)]
    last_use: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextPacking {
    Absent,
    Packed(usize),
    NeedsMore,
}

impl SourceText {
    fn new(value: Option<String>, bytes: usize) -> Self {
        let needs_verification = value.as_ref().is_some_and(|text| text.len() != bytes);
        Self {
            value,
            needs_verification,
            bytes,
            complete_tokens: None,
            packed_end: 0,
            #[cfg(test)]
            last_use: 0,
        }
    }

    fn large(&self) -> bool {
        const STAGED_MIN_BYTES: usize = 2 * 1024 * 1024;
        self.bytes >= STAGED_MIN_BYTES
    }

    fn needs_initial_probe(&self) -> bool {
        self.needs_verification && self.value.as_ref().is_some_and(String::is_empty)
    }

    fn can_stage(&self, encoding: Encoding, remaining: usize) -> bool {
        remaining <= 1_000
            && self.large()
            && self
                .value
                .as_deref()
                .is_some_and(|text| encoding.can_extend_prefix(text, remaining))
    }

    fn replace(&mut self, text: Option<String>) {
        self.needs_verification = text.as_ref().is_some_and(|text| text.len() != self.bytes);
        self.complete_tokens = None;
        self.value = text;
    }

    async fn pack(
        &mut self,
        budget: ReflectSourceBudget<'_>,
        remaining: &mut usize,
    ) -> Result<TextPacking> {
        let Some(text) = self.value.as_mut() else {
            return Ok(TextPacking::Absent);
        };
        if *remaining == 0 {
            return Ok(TextPacking::Packed(0));
        }
        if let Some(cost) = self.complete_tokens
            && cost <= *remaining
        {
            *remaining -= cost;
            self.packed_end = text.len();
            return Ok(TextPacking::Packed(text.len()));
        }
        let before = *remaining;
        let end = if let Some(slots) = budget.cpu_slots.filter(|_| text.len() >= CPU_WORK_BYTES) {
            let input = std::mem::take(text);
            let mut tokens = *remaining;
            let incomplete = self.needs_verification;
            let encoding = budget.encoding;
            let (input, end, tokens) = bounded_cpu(slots, move || {
                let end = pack_text(&input, incomplete, encoding, &mut tokens);
                (input, end, tokens)
            })
            .await?;
            *text = input;
            *remaining = tokens;
            end
        } else {
            pack_text(text, self.needs_verification, budget.encoding, remaining)
        };
        let Some(end) = end else {
            return Ok(TextPacking::NeedsMore);
        };
        if end == self.bytes && end == text.len() {
            self.complete_tokens = Some(before - *remaining);
        }
        self.packed_end = self.packed_end.max(end);
        // A verified prefix covers all subsequent smaller budgets.
        self.needs_verification = false;
        Ok(TextPacking::Packed(end))
    }

    fn compact(&mut self) {
        if let Some(text) = self.value.as_mut() {
            if self.packed_end == 0 {
                *text = String::new();
            } else {
                text.truncate(self.packed_end);
                if text.capacity() > self.packed_end.saturating_mul(2).max(65_536) {
                    text.shrink_to_fit();
                }
            }
        }
    }
}

#[derive(Default)]
struct SourceSnapshot {
    #[cfg(test)]
    transferred_bytes: usize,
    #[cfg(test)]
    peak_capacity: usize,
    #[cfg(test)]
    early_compaction: bool,
    memories: HashMap<MemoryId, ReflectMemory>,
    documents: HashMap<String, SourceEntry<ReflectDocument>>,
    chunks: HashMap<String, SourceEntry<ReflectChunk>>,
}

impl SourceSnapshot {
    fn eligible_key<'a>(&self, kind: SourceKind, memory: &'a ReflectMemory) -> Option<&'a str> {
        let key = kind.id(memory)?;
        match kind {
            SourceKind::Document => self.documents.contains_key(key).then_some(key),
            SourceKind::Chunk => self
                .chunks
                .get(key)
                .filter(|chunk| {
                    Some(chunk.metadata.document_id.as_str()) == memory.fact.document_id.as_deref()
                })
                .map(|_| key),
        }
    }

    fn text(&self, kind: SourceKind, key: &str) -> Option<&SourceText> {
        match kind {
            SourceKind::Document => self.documents.get(key).map(|entry| &entry.text),
            SourceKind::Chunk => self.chunks.get(key).map(|entry| &entry.text),
        }
    }

    fn text_mut(&mut self, kind: SourceKind, key: &str) -> Result<&mut SourceText> {
        match kind {
            SourceKind::Document => self.documents.get_mut(key).map(|entry| &mut entry.text),
            SourceKind::Chunk => self.chunks.get_mut(key).map(|entry| &mut entry.text),
        }
        .ok_or_else(|| anyhow::anyhow!("Missing eligible reflect source").into())
    }

    #[cfg(test)]
    fn mark_last_uses(&mut self, ids: &[MemoryId]) {
        let mut seen = HashSet::new();
        for (index, id) in ids.iter().enumerate() {
            if !seen.insert(id) {
                continue;
            }
            let Some(memory) = self
                .memories
                .get(id)
                .filter(|memory| memory.document_visible)
            else {
                continue;
            };
            if let Some(document) = memory
                .fact
                .document_id
                .as_deref()
                .and_then(|key| self.documents.get_mut(key))
            {
                document.text.last_use = index;
            }
            if let Some(chunk) = memory
                .chunk_id
                .as_deref()
                .and_then(|key| self.chunks.get_mut(key))
                .filter(|chunk| {
                    Some(chunk.metadata.document_id.as_str()) == memory.fact.document_id.as_deref()
                })
            {
                chunk.text.last_use = index;
            }
        }
    }

    #[cfg(test)]
    fn measure_peak(&mut self) {
        let capacity = self
            .documents
            .values()
            .map(|entry| &entry.text)
            .chain(self.chunks.values().map(|entry| &entry.text))
            .map(|text| text.value.as_ref().map_or(0, String::capacity))
            .sum();
        self.peak_capacity = self.peak_capacity.max(capacity);
    }

    fn compact(&mut self) {
        for text in self
            .documents
            .values_mut()
            .map(|entry| &mut entry.text)
            .chain(self.chunks.values_mut().map(|entry| &mut entry.text))
        {
            text.compact();
        }
    }
}

// The hybrid window retains eager reads for small sources and requests.
const INITIAL_PREFIX_WINDOW: u16 = 8;
const EAGER_SOURCE_BYTES: i64 = 1024;

#[derive(Clone, Copy)]
struct InitialProbe {
    chars: i32,
    window: Option<i64>,
}

async fn load_sources(
    tx: &mut sqlx::PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
    filter: &TagFilter,
    include_documents: bool,
    probe: InitialProbe,
) -> Result<SourceSnapshot> {
    let mut sources = SourceSnapshot {
        memories: load_reflect_memories(tx, s, bank, ids, filter).await?,
        ..SourceSnapshot::default()
    };
    let visible = || {
        ids.iter()
            .filter_map(|id| sources.memories.get(id))
            .filter(|m| m.document_visible)
    };
    if include_documents {
        let mut seen = HashSet::new();
        let docs: Vec<_> = visible()
            .filter_map(|m| m.fact.document_id.as_deref())
            .filter(|id| seen.insert(*id))
            .collect();
        sources.documents = load_reflect_documents(tx, s, bank, &docs, probe).await?;
    }
    let mut seen = HashSet::new();
    let (chunk_ids, document_ids): (Vec<_>, Vec<_>) = visible()
        .filter_map(|m| Some((m.chunk_id.as_deref()?, m.fact.document_id.as_deref()?)))
        .filter(|pair| seen.insert(*pair))
        .unzip();
    if !chunk_ids.is_empty() {
        let window = probe
            .window
            .filter(|&window| usize::try_from(window).is_ok_and(|window| chunk_ids.len() > window));
        let text = if window.is_some() {
            format!(
                "left(c.chunk_text,CASE WHEN wanted.position<=$5 OR octet_length(c.chunk_text)<={EAGER_SOURCE_BYTES} THEN $4 ELSE 0 END)"
            )
        } else {
            "left(c.chunk_text,$4)".to_owned()
        };
        let wanted = if window.is_some() {
            "unnest($2::text[],$3::text[]) WITH ORDINALITY AS wanted(chunk_id,document_id,position)"
        } else {
            "unnest($2::text[],$3::text[]) AS wanted(chunk_id,document_id)"
        };
        let query = format!(
            "SELECT c.chunk_id,c.document_id,c.chunk_index,
                {text} AS chunk_text,
                octet_length(c.chunk_text) AS text_bytes FROM {} c
            JOIN {wanted}
              ON wanted.chunk_id=c.chunk_id AND wanted.document_id=c.document_id
            WHERE c.bank_id=$1",
            s.qualify("chunks")
        );
        let mut query = sqlx::query(sqlx::AssertSqlSafe(query.clone()))
            .bind(bank)
            .bind(&chunk_ids)
            .bind(&document_ids)
            .bind(probe.chars);
        if let Some(window) = window {
            query = query.bind(window);
        }
        let mut rows = query.fetch(&mut *tx);
        while let Some(row) = rows.try_next().await.map_err(db)? {
            let chunk = ReflectChunk {
                id: row.try_get("chunk_id").map_err(db)?,
                document_id: row.try_get("document_id").map_err(db)?,
                index: row.try_get("chunk_index").map_err(db)?,
            };
            let text: String = row.try_get("chunk_text").map_err(db)?;
            let bytes: i32 = row.try_get("text_bytes").map_err(db)?;
            let bytes = usize::try_from(bytes).map_err(anyhow::Error::from)?;
            sources.chunks.insert(
                chunk.id.clone(),
                SourceEntry {
                    metadata: chunk,
                    text: SourceText::new(Some(text), bytes),
                },
            );
        }
    }
    #[cfg(test)]
    {
        sources.transferred_bytes = sources
            .documents
            .values()
            .map(|entry| &entry.text)
            .chain(sources.chunks.values().map(|entry| &entry.text))
            .map(|text| text.value.as_ref().map_or(0, String::len))
            .sum();
    }
    #[cfg(test)]
    sources.measure_peak();
    Ok(sources)
}

async fn load_reflect_documents(
    tx: &mut sqlx::PgConnection,
    s: &Schema<'_>,
    bank: &str,
    docs: &[&str],
    probe: InitialProbe,
) -> Result<HashMap<String, SourceEntry<ReflectDocument>>> {
    let mut documents = HashMap::new();
    if docs.is_empty() {
        return Ok(documents);
    }
    let window = probe
        .window
        .filter(|&window| usize::try_from(window).is_ok_and(|window| docs.len() > window));
    let query = if window.is_some() {
        format!(
            "SELECT d.id,left(d.original_text,CASE WHEN wanted.position<=$4 OR octet_length(d.original_text)<={EAGER_SOURCE_BYTES} THEN $3 ELSE 0 END)
                AS original_text,octet_length(d.original_text) AS text_bytes,d.retain_params
                FROM {} d JOIN unnest($2::text[]) WITH ORDINALITY wanted(id,position)
                ON d.id=wanted.id WHERE d.bank_id=$1",
            s.qualify("documents")
        )
    } else {
        format!(
            "SELECT id,left(original_text,$3) AS original_text,
            octet_length(original_text) AS text_bytes,retain_params FROM {} WHERE bank_id=$1 AND id=ANY($2)",
            s.qualify("documents")
        )
    };
    let mut query = sqlx::query(sqlx::AssertSqlSafe(query.clone()))
        .bind(bank)
        .bind(docs)
        .bind(probe.chars);
    if let Some(window) = window {
        query = query.bind(window);
    }
    let mut rows = query.fetch(&mut *tx);
    while let Some(row) = rows.try_next().await.map_err(db)? {
        let id: String = row.try_get("id").map_err(db)?;
        let original_text: Option<String> = row.try_get("original_text").map_err(db)?;
        let bytes: Option<i32> = row.try_get("text_bytes").map_err(db)?;
        let bytes = usize::try_from(bytes.unwrap_or(0)).map_err(anyhow::Error::from)?;
        documents.insert(
            id,
            SourceEntry {
                metadata: ReflectDocument {
                    retain_params: optional_json(&row, "retain_params")?,
                },
                text: SourceText::new(original_text, bytes),
            },
        );
    }
    Ok(documents)
}

async fn load_reflect_memories(
    tx: &mut sqlx::PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
    filter: &TagFilter,
) -> Result<HashMap<MemoryId, ReflectMemory>> {
    let mut sql = QueryBuilder::new(format!(
        "SELECT m.id,m.fact_type,m.chunk_id,m.tags,m.text,m.context,m.document_id,
         m.occurred_start,m.occurred_end,m.mentioned_at,m.proof_count,m.metadata,
         d.id IS NOT NULL AS document_visible
         FROM {} m LEFT JOIN {} d ON d.bank_id=m.bank_id AND d.id=m.document_id",
        s.qualify("memory_units"),
        s.qualify("documents")
    ));
    filter.push_sql(&mut sql, "d.tags")?;
    sql.push(" WHERE m.bank_id=")
        .push_bind(bank)
        .push(" AND m.id=ANY(")
        .push_bind(ids)
        .push(")");
    filter.push_sql(&mut sql, "m.tags")?;
    let mut rows = sql.build().fetch(&mut *tx);
    let mut memories = HashMap::new();
    while let Some(row) = rows.try_next().await.map_err(db)? {
        let memory = ReflectMemory {
            id: row.try_get("id").map_err(db)?,
            fact_type: row.try_get::<PgFactType, _>("fact_type").map_err(db)?.0,
            chunk_id: row.try_get("chunk_id").map_err(db)?,
            tags: row.try_get("tags").map_err(db)?,
            fact: decode_recall_fact(&row, row.try_get("text").map_err(db)?)?,
            document_visible: row.try_get("document_visible").map_err(db)?,
        };
        memories.insert(memory.id, memory);
    }
    Ok(memories)
}

#[derive(Clone, Copy)]
enum SourceKind {
    Document,
    Chunk,
}

impl SourceKind {
    fn id(self, memory: &ReflectMemory) -> Option<&str> {
        if !memory.document_visible {
            return None;
        }
        match self {
            Self::Document => memory.fact.document_id.as_deref(),
            Self::Chunk => memory.chunk_id.as_deref(),
        }
    }
}

async fn pack_sources(
    tx: &mut sqlx::PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
    sources: &mut SourceSnapshot,
    budget: ReflectSourceBudget<'_>,
) -> Result<HashMap<MemoryId, PackedMemory>> {
    #[cfg(test)]
    if sources.early_compaction {
        sources.mark_last_uses(ids);
    }
    let mut remaining = budget.tokens;
    let mut packed = HashMap::with_capacity(sources.memories.len());
    let mut reader = SourceReader {
        tx,
        schema: s,
        bank,
        budget,
        prefetch: false,
    };
    for (index, id) in ids.iter().enumerate() {
        let Some(memory) = sources.memories.remove(id) else {
            continue;
        };
        let mut entry = PackedMemory {
            memory,
            document: None,
            chunk: None,
        };
        for kind in [SourceKind::Document, SourceKind::Chunk] {
            let Some(key) = sources.eligible_key(kind, &entry.memory).map(str::to_owned) else {
                continue;
            };
            let packing = reader
                .pack(sources, &ids[index + 1..], kind, &key, &mut remaining)
                .await?;
            let end = match packing {
                TextPacking::Absent => None,
                TextPacking::Packed(end) => Some(end),
                TextPacking::NeedsMore => {
                    return Err(anyhow::anyhow!("Missing completed reflect source").into());
                }
            };
            #[cfg(test)]
            if sources.early_compaction {
                let text = sources.text_mut(kind, &key)?;
                if text.last_use == index {
                    text.compact();
                }
            }
            match kind {
                SourceKind::Document => entry.document = Some((key, end)),
                SourceKind::Chunk => {
                    entry.chunk = Some((
                        key,
                        end.ok_or_else(|| anyhow::anyhow!("Missing packed chunk text"))?,
                    ));
                }
            }
        }
        packed.insert(*id, entry);
    }
    Ok(packed)
}

/// One snapshot reader keeps the staged read policy and adaptive prefetch
/// state together while packing documents and chunks in their original order.
struct SourceReader<'a, 's> {
    tx: &'a mut sqlx::PgConnection,
    schema: &'a Schema<'s>,
    bank: &'a str,
    budget: ReflectSourceBudget<'a>,
    prefetch: bool,
}

impl SourceReader<'_, '_> {
    async fn pack(
        &mut self,
        sources: &mut SourceSnapshot,
        later: &[MemoryId],
        kind: SourceKind,
        current: &str,
        remaining: &mut usize,
    ) -> Result<TextPacking> {
        if *remaining > 0
            && sources
                .text(kind, current)
                .is_some_and(SourceText::needs_initial_probe)
        {
            let keys = source_batch(
                sources,
                later,
                kind,
                current,
                usize::from(INITIAL_PREFIX_WINDOW),
                SourceText::needs_initial_probe,
            );
            self.read(sources, kind, keys, Some(self.budget.probe_chars()))
                .await?;
        }
        let mut packing = sources
            .text_mut(kind, current)?
            .pack(self.budget, remaining)
            .await?;
        if packing == TextPacking::NeedsMore
            && sources
                .text(kind, current)
                .is_some_and(|text| text.can_stage(self.budget.encoding, *remaining))
        {
            self.read(sources, kind, vec![current.to_owned()], Some(262_144))
                .await?;
            packing = sources
                .text_mut(kind, current)?
                .pack(self.budget, remaining)
                .await?;
        }
        if packing == TextPacking::NeedsMore {
            let before = *remaining;
            let keys = if self.prefetch {
                source_batch(sources, later, kind, current, 4, |text| {
                    text.needs_verification && !text.large() && !text.needs_initial_probe()
                })
            } else {
                vec![current.to_owned()]
            };
            self.read(sources, kind, keys, None).await?;
            packing = sources
                .text_mut(kind, current)?
                .pack(self.budget, remaining)
                .await?;
            self.prefetch = *remaining > before / 2;
        }
        Ok(packing)
    }

    async fn read(
        &mut self,
        sources: &mut SourceSnapshot,
        kind: SourceKind,
        keys: Vec<String>,
        probe: Option<i32>,
    ) -> Result<()> {
        read_sources(self.tx, self.schema, self.bank, sources, kind, keys, probe).await
    }
}

fn source_batch(
    sources: &SourceSnapshot,
    ids: &[MemoryId],
    kind: SourceKind,
    current: &str,
    limit: usize,
    eligible: impl Fn(&SourceText) -> bool,
) -> Vec<String> {
    let mut keys = vec![current.to_owned()];
    for key in ids
        .iter()
        .filter_map(|id| sources.memories.get(id))
        .filter_map(|memory| sources.eligible_key(kind, memory))
    {
        if sources.text(kind, key).is_some_and(&eligible) && !keys.iter().any(|id| id == key) {
            keys.push(key.to_owned());
            if keys.len() == limit {
                break;
            }
        }
    }
    keys
}

async fn read_sources(
    tx: &mut sqlx::PgConnection,
    s: &Schema<'_>,
    bank: &str,
    sources: &mut SourceSnapshot,
    kind: SourceKind,
    keys: Vec<String>,
    probe: Option<i32>,
) -> Result<()> {
    let sql = match kind {
        SourceKind::Document => format!(
            "SELECT id,CASE WHEN $3::int IS NULL THEN original_text ELSE left(original_text,$3) END FROM {} WHERE bank_id=$1 AND id=ANY($2)",
            s.qualify("documents")
        ),
        SourceKind::Chunk => format!(
            "SELECT c.chunk_id,CASE WHEN $4::int IS NULL THEN c.chunk_text ELSE left(c.chunk_text,$4) END FROM {} c JOIN unnest($2::text[],$3::text[]) wanted(chunk_id,document_id) ON c.chunk_id=wanted.chunk_id AND c.document_id=wanted.document_id WHERE c.bank_id=$1",
            s.qualify("chunks")
        ),
    };
    let mut query = sqlx::query_as::<_, (String, Option<String>)>(sqlx::AssertSqlSafe(sql.clone()))
        .bind(bank)
        .bind(&keys);
    if matches!(kind, SourceKind::Chunk) {
        let documents = keys
            .iter()
            .map(|key| {
                sources
                    .chunks
                    .get(key)
                    .map(|c| c.metadata.document_id.clone())
                    .ok_or_else(|| anyhow::anyhow!("Missing eligible chunk"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        query = query.bind(documents);
    }
    let mut rows = query.bind(probe).fetch(&mut *tx);
    let mut count = 0;
    while let Some((key, text)) = rows.try_next().await.map_err(db)? {
        #[cfg(test)]
        {
            sources.transferred_bytes += text.as_ref().map_or(0, String::len);
        }
        if matches!(kind, SourceKind::Chunk) && text.is_none() {
            return Err(anyhow::anyhow!("Missing chunk text").into());
        }
        sources.text_mut(kind, &key)?.replace(text);
        #[cfg(test)]
        sources.measure_peak();
        count += 1;
    }
    if count != keys.len() {
        return Err(anyhow::anyhow!("Missing reflect source in snapshot").into());
    }
    Ok(())
}

fn pack_text(
    text: &str,
    partial: bool,
    encoding: Encoding,
    remaining: &mut usize,
) -> Option<usize> {
    let (prefix, count) = if partial {
        encoding.truncate_prefix_and_count(text, *remaining)?
    } else {
        encoding.truncate_and_count(text, *remaining)
    };
    *remaining -= count;
    Some(prefix.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };

    type WindowRows = Vec<(MemoryId, Option<String>, Option<String>)>;

    async fn window_fixture(
        store: &PgStore,
        schema: &Schema<'_>,
        ids: &[MemoryId],
        budget: ReflectSourceBudget<'_>,
        window: Option<i64>,
        early_compaction: bool,
    ) -> (Duration, usize, WindowRows, usize) {
        let started = Instant::now();
        let mut conn = store.acquire().await.unwrap();
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .unwrap();
        let mut sources = load_sources(
            &mut tx,
            schema,
            "bank",
            ids,
            &TagFilter::default(),
            true,
            InitialProbe {
                chars: budget.probe_chars(),
                window,
            },
        )
        .await
        .unwrap();
        sources.early_compaction = early_compaction;
        let memories = pack_sources(&mut tx, schema, "bank", ids, &mut sources, budget)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        sources.compact();
        let bytes = sources.transferred_bytes;
        let peak = sources.peak_capacity;
        let mut expansions = ReflectExpansions {
            memories,
            documents: sources.documents,
            chunks: sources.chunks,
        };
        let rows = ids
            .iter()
            .filter_map(|id| {
                expansions.remove(*id).unwrap().map(|row| {
                    (
                        row.memory.id,
                        row.document.and_then(|doc| doc.text.map(str::to_owned)),
                        row.chunk.map(|chunk| chunk.text.to_owned()),
                    )
                })
            })
            .collect();
        (started.elapsed(), bytes, rows, peak)
    }

    #[tokio::test]
    #[ignore = "release-mode PostgreSQL 18 prefix window measurement"]
    async fn benchmark_demand_driven_prefixes() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_reflect_window_{}", uuid::Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let docs = schema.qualify("documents");
        let chunks = schema.qualify("chunks");
        let units = schema.qualify("memory_units");
        for (kind, repeats) in [("long", 4500), ("short", 4), ("medium", 60)] {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {docs}(id,bank_id,original_text) SELECT $1||n,'bank',repeat('Compiler evidence and source provenance. 中華. ',$2) FROM generate_series(1,100) n")))
                .bind(kind).bind(repeats).execute(store.pool()).await.unwrap();
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {chunks}(chunk_id,document_id,bank_id,chunk_index,chunk_text) SELECT 'c'||$1||n,$1||n,'bank',0,repeat('Compiler evidence and chunk. 中華. ',least($2,200)) FROM generate_series(1,100) n")))
                .bind(kind).bind(repeats).execute(store.pool()).await.unwrap();
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,document_id,chunk_id,text,fact_type) SELECT md5($1||n)::uuid,'bank',$1||n,'c'||$1||n,'fixture','world' FROM generate_series(1,100) n")))
                .bind(kind).execute(store.pool()).await.unwrap();
        }
        for table in [docs, chunks, units] {
            sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
                .execute(store.pool())
                .await
                .unwrap();
        }
        for (kind, count, tokens) in [
            ("long", 1, 1000),
            ("long", 20, 1000),
            ("long", 100, 1000),
            ("long", 100, 16000),
            ("short", 1, 16000),
            ("short", 20, 16000),
            ("short", 100, 16000),
            ("medium", 100, 16000),
        ] {
            let ids: Vec<MemoryId> =
                sqlx::query_scalar("SELECT md5($1||n)::uuid FROM generate_series(1,$2) n")
                    .bind(kind)
                    .bind(count)
                    .fetch_all(store.pool())
                    .await
                    .unwrap();
            let budget = ReflectSourceBudget {
                encoding: Encoding::default(),
                tokens,
                cpu_slots: None,
            };
            // Warm both shapes before alternating measurements.
            let eager = window_fixture(&store, &schema, &ids, budget, None, false).await;
            let staged = window_fixture(&store, &schema, &ids, budget, Some(8), false).await;
            assert_eq!(eager.2, staged.2);
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for index in [trial % 2, 1 - trial % 2] {
                    let window = (index == 1).then_some(8);
                    let run = window_fixture(&store, &schema, &ids, budget, window, false).await;
                    assert_eq!(run.2, eager.2);
                    times[index].push(run.0);
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "{kind} n={count} tokens={tokens}: eager {:?} {} bytes, demand {:?} {} bytes",
                times[0][3], eager.1, times[1][3], staged.1
            );
        }
        benchmark_last_use_compaction(&store, &schema).await;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    async fn benchmark_last_use_compaction(store: &PgStore, schema: &Schema<'_>) {
        // Large compressed source texts exercise full and staged completion.
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,original_text) SELECT 'compress'||n,'bank',repeat(' ',250000) FROM generate_series(1,20) n", schema.qualify("documents")))).execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,document_id,text,fact_type) SELECT md5('compress'||n)::uuid,'bank','compress'||n,'fixture','world' FROM generate_series(1,20) n", schema.qualify("memory_units")))).execute(store.pool()).await.unwrap();
        for (kind, count, tokens) in [
            ("long", 100, 1000),
            ("medium", 100, 16000),
            ("short", 100, 16000),
            ("compress", 20, 16000),
        ] {
            let mut ids: Vec<MemoryId> =
                sqlx::query_scalar("SELECT md5($1||n)::uuid FROM generate_series(1,$2) n")
                    .bind(kind)
                    .bind(count)
                    .fetch_all(store.pool())
                    .await
                    .unwrap();
            ids.push(ids[0]); // a repeated root is removed only once
            let budget = ReflectSourceBudget {
                encoding: Encoding::default(),
                tokens,
                cpu_slots: None,
            };
            let baseline = window_fixture(store, schema, &ids, budget, Some(8), false).await;
            let candidate = window_fixture(store, schema, &ids, budget, Some(8), true).await;
            assert_eq!((baseline.1, &baseline.2), (candidate.1, &candidate.2));
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for index in [trial % 2, 1 - trial % 2] {
                    let result =
                        window_fixture(store, schema, &ids, budget, Some(8), index == 1).await;
                    assert_eq!((result.1, &result.2), (baseline.1, &baseline.2));
                    times[index].push(result.0);
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "last-use compaction {kind} n={count} tokens={tokens}: deferred {:?} peak {} B, early {:?} peak {} B",
                times[0][3], baseline.3, times[1][3], candidate.3
            );
        }
    }

    #[test]
    fn projection_estimate_charges_shared_prefixes_per_memory_and_metadata() {
        let mut sources = ReflectExpansions::default();
        let text = "x".repeat(10_000);
        sources.documents.insert(
            "doc".into(),
            SourceEntry {
                metadata: ReflectDocument {
                    retain_params: Some(
                        serde_json::json!({"metadata":{"note":"x".repeat(20_000)}}),
                    ),
                },
                text: SourceText::new(Some(text), 10_000),
            },
        );
        for i in 1..=4 {
            let id = uuid::Uuid::from_u128(i);
            sources.memories.insert(
                id,
                PackedMemory {
                    memory: ReflectMemory {
                        id,
                        fact_type: FactType::World,
                        chunk_id: None,
                        tags: Vec::new(),
                        document_visible: true,
                        fact: RecallHydratedFact {
                            text: "Compiler".into(),
                            context: None,
                            document_id: Some("doc".into()),
                            occurred_start: None,
                            occurred_end: None,
                            mentioned_at: None,
                            proof_count: None,
                            metadata: hs_core::types::JsonObject::new(),
                        },
                    },
                    document: Some(("doc".into(), Some(10_000))),
                    chunk: None,
                },
            );
        }
        assert!(sources.fits_projection(CPU_WORK_BYTES));
        assert!(!sources.fits_projection(100_000));
        let id = uuid::Uuid::from_u128(1);
        let _ = sources.remove(id).unwrap().unwrap();
        assert!(sources.fits_projection(200_000));
        assert!(ReflectExpansions::default().fits_projection(0));
    }

    #[tokio::test]
    async fn exhausted_budget_and_null_source_do_not_acquire_a_worker() {
        let slots = Arc::new(Semaphore::new(0));
        slots.close();
        let budget = ReflectSourceBudget {
            encoding: Encoding::default(),
            tokens: 0,
            cpu_slots: Some(&slots),
        };
        let mut large = SourceText::new(Some("x".repeat(CPU_WORK_BYTES)), CPU_WORK_BYTES);
        assert_eq!(
            large.pack(budget, &mut 0).await.unwrap(),
            TextPacking::Packed(0)
        );
        large.compact();
        assert_eq!(large.value.as_deref(), Some(""));
        let mut missing = SourceText::new(None, 0);
        assert_eq!(
            missing.pack(budget, &mut 0).await.unwrap(),
            TextPacking::Absent
        );
    }

    #[tokio::test]
    async fn source_cache_and_compaction_preserve_exact_endpoints() {
        for encoding in [Encoding::O200kBase, Encoding::Cl100kBase] {
            for text in ["source 中華 evidence. ".repeat(80), " ".repeat(20_000)] {
                for budget in [100, 1000, 16_000] {
                    let mut source = SourceText::new(Some(text.clone()), text.len());
                    let options = ReflectSourceBudget {
                        encoding,
                        tokens: budget,
                        cpu_slots: None,
                    };
                    let mut baseline_remaining = budget;
                    let mut remaining = budget;
                    let mut ends = Vec::new();
                    for _ in 0..12 {
                        let expected =
                            pack_text(&text, false, encoding, &mut baseline_remaining).unwrap();
                        assert_eq!(
                            source.pack(options, &mut remaining).await.unwrap(),
                            TextPacking::Packed(expected)
                        );
                        assert_eq!(remaining, baseline_remaining);
                        ends.push(expected);
                    }
                    source.compact();
                    for end in ends {
                        assert_eq!(source.value.as_deref().unwrap().get(..end), text.get(..end));
                    }
                }
            }
        }
    }

    #[tokio::test]
    #[ignore = "release-mode source cache and allocation benchmark"]
    async fn benchmark_source_cache_and_compaction() {
        let encoding = Encoding::default();
        let text = "Compiler evidence and provenance: release changes. 中華. ".repeat(30);
        let budget = 16_000;
        let options = ReflectSourceBudget {
            encoding,
            tokens: budget,
            cpu_slots: None,
        };
        let mut baseline_times = Vec::new();
        let mut cache_times = Vec::new();
        for trial in 0..7 {
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            for cache in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                for _ in 0..40 {
                    let mut remaining = budget;
                    if cache {
                        let mut source = SourceText::new(Some(text.clone()), text.len());
                        for _ in 0..100 {
                            actual.push(black_box(
                                source.pack(options, &mut remaining).await.unwrap(),
                            ));
                        }
                    } else {
                        let owned = text.clone();
                        for _ in 0..100 {
                            expected.push(TextPacking::Packed(black_box(
                                pack_text(&owned, false, encoding, &mut remaining).unwrap(),
                            )));
                        }
                    }
                }
                if cache {
                    cache_times.push(start.elapsed());
                } else {
                    baseline_times.push(start.elapsed());
                }
            }
            assert_eq!(actual, expected);
        }
        baseline_times.sort_unstable();
        cache_times.sort_unstable();
        println!(
            "40 batches × 100 shared source references median: uncached {:?}, cached {:?}",
            baseline_times[3], cache_times[3]
        );

        let large = "Compiler evidence and provenance. ".repeat(32_768);
        let mut elapsed = Duration::ZERO;
        let mut before = 0;
        let mut after = 0;
        for _ in 0..5 {
            let mut sources: Vec<_> = (0..12)
                .map(|_| SourceText::new(Some(large.clone()), large.len()))
                .collect();
            let mut remaining = 1000;
            let mut ends = Vec::new();
            for source in &mut sources {
                let TextPacking::Packed(end) = source.pack(options, &mut remaining).await.unwrap()
                else {
                    panic!("complete source must pack")
                };
                ends.push(end);
            }
            before = sources
                .iter()
                .map(|source| source.value.as_ref().unwrap().capacity())
                .sum::<usize>();
            let start = Instant::now();
            sources.iter_mut().for_each(SourceText::compact);
            elapsed += start.elapsed();
            after = sources
                .iter()
                .map(|source| source.value.as_ref().unwrap().capacity())
                .sum::<usize>();
            for (source, end) in sources.iter().zip(ends) {
                assert_eq!(source.value.as_deref().unwrap(), &large[..end]);
            }
        }
        println!(
            "post-packing retained source capacity {before} -> {after} bytes; mean compaction {:?}",
            elapsed / 5
        );
    }
}
