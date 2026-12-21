use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
    io::{self, Write},
    sync::LazyLock,
};

use hs_core::{
    cpu::{charge, charge_object, charge_value},
    types::{FactType, JsonObject},
};
use indexmap::IndexMap;
use jiff::tz::TimeZone;
use regex::Regex;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::{BasedOn, DirectiveEvidence, MentalModelEvidence, ReflectFact, protocol::Call};
use crate::recall::RecallResult;

#[derive(Clone, Default)]
pub(super) struct ToolOutput {
    pub data: JsonObject,
    pub memories: Vec<ReflectFact>,
    pub pages: Vec<MentalModelEvidence>,
    pub primary: Option<PrimaryRows>,
    pub source_facts: Option<SourceFacts>,
    pub knowledge_pictures: Vec<super::history::KnowledgePicture>,
    // Raw UUID visibility extracted from terminal expansion text before it is discarded.
    pub terminal_uuids: Option<HashSet<Uuid>>,
}

#[derive(Clone)]
pub(super) struct SourceFacts {
    pub citations: bool,
    pub facts: BTreeMap<Uuid, RecallResult>,
}

#[derive(Clone)]
pub(super) enum PrimaryRows {
    Facts(PrimaryFacts),
    Pages(Vec<PageRow>),
}

impl PrimaryRows {
    fn key(&self) -> &'static str {
        match self {
            Self::Facts(facts) => facts.key(),
            Self::Pages(_) => "mental_models",
        }
    }
}

/// Full page text is held by its citation until presentation needs it.
#[derive(Clone)]
pub(super) struct PageRow {
    pub item: Value,
    pub citation: Option<MentalModelEvidence>,
}

impl PageRow {
    fn materialize(mut self) -> (Value, Option<MentalModelEvidence>) {
        if let Some(page) = &self.citation {
            self.item["content"] = Value::String(page.text.clone());
        }
        (self.item, self.citation)
    }
}

#[derive(Clone)]
pub(super) struct PrimaryFacts {
    pub observations: bool,
    pub citations: bool,
    pub facts: Vec<RecallResult>,
}

impl PrimaryFacts {
    pub fn key(&self) -> &'static str {
        if self.observations {
            "observations"
        } else {
            "memories"
        }
    }
}

fn charge_attachment(remaining: &mut usize, attachment: &crate::recall::Attachment) -> bool {
    charge(remaining, 32)
        && [
            &attachment.id,
            &attachment.hash,
            &attachment.kind,
            &attachment.media_type,
            &attachment.url,
        ]
        .into_iter()
        .chain(attachment.filename.iter())
        .all(|text| charge(remaining, text.len()))
}

fn charge_fact(
    remaining: &mut usize,
    text: &str,
    context: Option<&str>,
    metadata: &JsonObject,
    tags: &[String],
    attachments: &[crate::recall::Attachment],
) -> bool {
    charge(remaining, 64)
        && charge(remaining, text.len())
        && charge(remaining, context.map_or(0, str::len))
        && charge_object(remaining, metadata)
        && tags
            .iter()
            .all(|tag| charge(remaining, tag.len().saturating_add(1)))
        && attachments
            .iter()
            .all(|attachment| charge_attachment(remaining, attachment))
}

fn charge_primary(remaining: &mut usize, fact: &RecallResult) -> bool {
    charge_fact(
        remaining,
        &fact.text,
        fact.context.as_deref(),
        &fact.metadata,
        &fact.tags,
        &fact.attachments,
    ) && fact
        .entities
        .iter()
        .flatten()
        .all(|text| charge(remaining, text.len().saturating_add(1)))
        && charge(remaining, fact.document_id.as_ref().map_or(0, String::len))
        && charge(remaining, fact.chunk_id.as_ref().map_or(0, String::len))
        && charge(
            remaining,
            fact.source_fact_ids
                .as_ref()
                .map_or(0, |ids| ids.len().saturating_mul(36)),
        )
}

fn charge_page(remaining: &mut usize, page: &MentalModelEvidence) -> bool {
    charge(remaining, 32)
        && charge(remaining, page.text.len())
        && charge(remaining, page.id.len())
        && charge(remaining, page.context.as_ref().map_or(0, String::len))
}

impl ToolOutput {
    pub fn fits_payload(&self, remaining: &mut usize) -> bool {
        self.knowledge_pictures
            .iter()
            .all(|picture| charge(remaining, picture.jpeg.len()))
            && self.primary.as_ref().is_none_or(|primary| match primary {
                PrimaryRows::Facts(facts) => facts
                    .facts
                    .iter()
                    .all(|fact| charge_primary(remaining, fact)),
                PrimaryRows::Pages(pages) => pages.iter().all(|row| {
                    charge_value(remaining, &row.item)
                        && row
                            .citation
                            .as_ref()
                            .is_none_or(|page| charge_page(remaining, page))
                }),
            })
            && self.source_facts.as_ref().is_none_or(|source| {
                source
                    .facts
                    .values()
                    .all(|fact| charge_primary(remaining, fact))
            })
            && charge_object(remaining, &self.data)
            && self.memories.iter().all(|fact| {
                charge_fact(
                    remaining,
                    &fact.text,
                    fact.context.as_deref(),
                    &fact.metadata,
                    &fact.tags,
                    &fact.attachments,
                ) && charge(remaining, fact.document_id.as_ref().map_or(0, String::len))
                    && charge(remaining, fact.chunk_id.as_ref().map_or(0, String::len))
            })
            && self.pages.iter().all(|page| charge_page(remaining, page))
            && self
                .terminal_uuids
                .as_ref()
                .is_none_or(|ids| charge(remaining, ids.len().saturating_mul(16)))
    }

    #[cfg(test)]
    pub fn payload_bytes(&self) -> usize {
        let mut remaining = usize::MAX;
        self.fits_payload(&mut remaining);
        usize::MAX - remaining
    }

    /// Raw traces require every primary and auxiliary row, including repeated ones.
    pub fn materialize_raw(&mut self) {
        match self.primary.take() {
            Some(PrimaryRows::Facts(primary)) => {
                let key = primary.key();
                let items = if primary.citations {
                    let items = primary.facts.iter().map(compact_fact).collect();
                    let mut memories: Vec<_> =
                        primary.facts.into_iter().map(ReflectFact::from).collect();
                    memories.append(&mut self.memories);
                    self.memories = memories;
                    items
                } else {
                    primary.facts.into_iter().map(compact_fact_owned).collect()
                };
                self.data.insert(key.into(), Value::Array(items));
            }
            Some(PrimaryRows::Pages(pages)) => {
                let mut items = Vec::with_capacity(pages.len());
                for row in pages {
                    let (item, citation) = row.materialize();
                    items.push(item);
                    self.pages.extend(citation);
                }
                self.data
                    .insert("mental_models".into(), Value::Array(items));
            }
            None => {}
        }
        if let Some(source) = self.source_facts.take() {
            let mut rows = JsonObject::new();
            for (id, fact) in source.facts {
                let item = if source.citations {
                    let item = compact_fact(&fact);
                    self.memories.push(fact.into());
                    item
                } else {
                    compact_fact_owned(fact)
                };
                rows.insert(id.to_string(), item);
            }
            self.data.insert("source_facts".into(), Value::Object(rows));
        }
    }
}

static UUIDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
        .expect("constant UUID pattern")
});
static ALIASES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[fopc][0-9]+").expect("constant evidence handle pattern"));

#[derive(Default)]
pub(super) struct Evidence {
    aliases: HashMap<String, String>,
    seen_uuids: HashSet<Uuid>,
    ids: HashMap<String, String>,
    counters: HashMap<&'static str, usize>,
    shown: HashSet<(&'static str, String, bool)>,
    auxiliary: HashMap<(&'static str, String), [u8; 32]>,
    memories: IndexMap<Uuid, ReflectFact>,
    pages: IndexMap<String, MentalModelEvidence>,
}

/// Terminal batches register evidence without rendering another model turn.
#[derive(Clone, Copy)]
pub(super) struct EvidenceMode<'a> {
    pub zone: Option<&'a TimeZone>,
    pub scan_ids: bool,
}

/// Digests for the auxiliary projections of one shared native-read result.
/// Their wire order is stable, including multiple truncations of one source.
#[derive(Default)]
pub(super) struct AuxiliaryReplay {
    digests: Vec<[u8; 32]>,
    cursor: usize,
}

impl AuxiliaryReplay {
    pub fn rewind(&mut self) {
        self.cursor = 0;
    }

    fn cached(&mut self) -> Option<[u8; 32]> {
        let digest = *self.digests.get(self.cursor)?;
        self.cursor += 1;
        Some(digest)
    }

    fn record(&mut self, digest: [u8; 32]) {
        self.digests.push(digest);
        self.cursor += 1;
    }
}

impl Evidence {
    pub fn into_answer_state(self) -> (HashMap<String, String>, HashSet<Uuid>) {
        (self.ids, self.seen_uuids)
    }

    pub fn see(&mut self, text: &str) {
        if text.len() < 36 {
            return;
        }
        self.seen_uuids.extend(
            UUIDS
                .find_iter(text)
                .filter_map(|id| Uuid::parse_str(id.as_str()).ok()),
        );
    }

    pub(super) fn see_value(&mut self, value: &Value) {
        match value {
            Value::String(text) => self.see(text),
            Value::Array(items) => items.iter().for_each(|item| self.see_value(item)),
            Value::Object(fields) => fields.iter().for_each(|(key, value)| {
                self.see(key);
                self.see_value(value);
            }),
            _ => {}
        }
    }

    fn alias(&mut self, id: &str, prefix: &'static str) -> String {
        if let Some(alias) = self.aliases.get(id) {
            return alias.clone();
        }
        let next = self.counters.entry(prefix).or_default();
        *next += 1;
        let alias = format!("{prefix}{next}");
        self.aliases.insert(id.into(), alias.clone());
        self.ids.insert(alias.clone(), id.into());
        alias
    }

    pub fn resolve<'a>(&'a self, id: &'a str) -> &'a str {
        self.ids.get(id).map_or(id, String::as_str)
    }

    pub fn resolve_call(&self, mut call: Call) -> Call {
        for key in ["memory_ids", "mental_model_ids", "observation_ids"] {
            match call.arguments.get_mut(key) {
                Some(Value::String(id)) => {
                    if let Some(real) = self.ids.get(id) {
                        *id = real.clone();
                    }
                }
                Some(Value::Array(ids)) => {
                    for value in ids {
                        if let Value::String(id) = value
                            && let Some(real) = self.ids.get(id)
                        {
                            *id = real.clone();
                        }
                    }
                }
                _ => {}
            }
        }
        call
    }

    #[cfg(test)]
    pub fn present(&mut self, output: ToolOutput, zone: &TimeZone, scan_ids: bool) -> JsonObject {
        self.present_owned(
            output,
            EvidenceMode {
                zone: Some(zone),
                scan_ids,
            },
            None,
        )
    }

    pub fn present_owned(
        &mut self,
        output: ToolOutput,
        mode: EvidenceMode<'_>,
        replay: Option<&mut AuxiliaryReplay>,
    ) -> JsonObject {
        if let Some(ids) = output.terminal_uuids {
            debug_assert!(mode.zone.is_none());
            if mode.scan_ids {
                self.seen_uuids.extend(ids);
            }
        }
        let shown = self.present_fields(
            output
                .data
                .into_iter()
                .map(|(key, value)| (key, Cow::Owned(value))),
            output.primary.map(Cow::Owned),
            output.source_facts.map(Cow::Owned),
            mode,
            replay,
        );
        self.remember(
            output.memories.into_iter().map(Cow::Owned),
            output.pages.into_iter().map(Cow::Owned),
        );
        shown
    }

    #[cfg(test)]
    pub fn present_borrowed(
        &mut self,
        output: &ToolOutput,
        zone: &TimeZone,
        scan_ids: bool,
    ) -> JsonObject {
        self.present_shared_borrowed(
            output,
            EvidenceMode {
                zone: Some(zone),
                scan_ids,
            },
            None,
        )
    }

    #[cfg(test)]
    fn present_shared_borrowed(
        &mut self,
        output: &ToolOutput,
        mode: EvidenceMode<'_>,
        replay: Option<&mut AuxiliaryReplay>,
    ) -> JsonObject {
        self.present_shared(
            output,
            output.memories.iter().map(Cow::Borrowed),
            mode,
            replay,
        )
    }

    /// Transfer first-write-wins memory citations while borrowing shared rows
    /// and page citations, whose most recent presentation wins.
    pub fn present_shared<'a>(
        &mut self,
        output: &'a ToolOutput,
        memories: impl Iterator<Item = Cow<'a, ReflectFact>>,
        mode: EvidenceMode<'_>,
        replay: Option<&mut AuxiliaryReplay>,
    ) -> JsonObject {
        if let Some(ids) = &output.terminal_uuids {
            debug_assert!(mode.zone.is_none());
            if mode.scan_ids {
                self.seen_uuids.extend(ids.iter().copied());
            }
        }
        let shown = self.present_fields(
            output
                .data
                .iter()
                .map(|(key, value)| (key.clone(), Cow::Borrowed(value))),
            output.primary.as_ref().map(Cow::Borrowed),
            output.source_facts.as_ref().map(Cow::Borrowed),
            mode,
            replay,
        );
        self.remember(memories, output.pages.iter().map(Cow::Borrowed));
        shown
    }

    /// Preserve raw fields for a trace while transferring its owned citations.
    pub fn present_traced(
        &mut self,
        output: ToolOutput,
        mode: EvidenceMode<'_>,
        replay: Option<&mut AuxiliaryReplay>,
    ) -> (JsonObject, JsonObject) {
        let ToolOutput {
            data,
            memories,
            pages,
            primary,
            source_facts,
            knowledge_pictures: _,
            terminal_uuids,
        } = output;
        debug_assert!(
            terminal_uuids.is_none(),
            "raw traces require complete expansion data"
        );
        let shown = self.present_fields(
            data.iter()
                .map(|(key, value)| (key.clone(), Cow::Borrowed(value))),
            primary.map(Cow::Owned),
            source_facts.map(Cow::Owned),
            mode,
            replay,
        );
        self.remember(
            memories.into_iter().map(Cow::Owned),
            pages.into_iter().map(Cow::Owned),
        );
        (shown, data)
    }

    fn remember_fact(&mut self, id: Uuid, fact: impl FnOnce() -> ReflectFact) {
        self.memories.entry(id).or_insert_with(fact);
    }

    fn remember<'a>(
        &mut self,
        memories: impl Iterator<Item = Cow<'a, ReflectFact>>,
        pages: impl Iterator<Item = Cow<'a, MentalModelEvidence>>,
    ) {
        for memory in memories {
            self.remember_fact(memory.id, || memory.into_owned());
        }
        for page in pages {
            self.pages.insert(page.id.clone(), page.into_owned());
        }
    }

    fn present_fields<'a>(
        &mut self,
        fields: impl Iterator<Item = (String, Cow<'a, Value>)>,
        mut primary: Option<Cow<'a, PrimaryRows>>,
        mut source_facts: Option<Cow<'a, SourceFacts>>,
        mode: EvidenceMode<'_>,
        mut replay: Option<&mut AuxiliaryReplay>,
    ) -> JsonObject {
        let mut result = JsonObject::new();
        let mut already = JsonObject::new();
        for (key, value) in fields {
            if mode.scan_ids {
                self.see(&key);
                self.see_value(&value);
            }
            let prefix = match key.as_str() {
                "memories" => Some("f"),
                "observations" => Some("o"),
                "mental_models" => Some("p"),
                _ => None,
            };
            if let Some(prefix) = prefix {
                let (presented, duplicates) = if let Some(primary) =
                    primary.take_if(|primary| primary.key() == key)
                {
                    self.present_typed_primary(primary, prefix, mode)
                } else {
                    match value {
                        Cow::Owned(Value::Array(items)) => {
                            self.present_list(items.into_iter().map(Cow::Owned), prefix, mode.zone)
                        }
                        Cow::Borrowed(Value::Array(items)) => {
                            self.present_list(items.iter().map(Cow::Borrowed), prefix, mode.zone)
                        }
                        value => {
                            if mode.zone.is_some() {
                                result.insert(key, value.into_owned());
                            }
                            continue;
                        }
                    }
                };
                if mode.zone.is_some() {
                    if !duplicates.is_empty() {
                        already.insert(key.clone(), Value::Array(duplicates));
                    }
                    if !presented.is_empty() || !already.contains_key(&key) {
                        result.insert(key, Value::Array(presented));
                    }
                }
            } else if matches!(key.as_str(), "chunks" | "source_facts") {
                let prefix = if key == "chunks" { "c" } else { "f" };
                let (items, duplicates) = if key == "source_facts"
                    && let Some(source) = source_facts.take()
                {
                    self.present_typed_source_facts(source, mode, replay.as_deref_mut())
                } else {
                    match value {
                        Cow::Owned(Value::Object(raw)) => self.present_auxiliary(
                            raw.into_iter().map(|(id, item)| (id, Cow::Owned(item))),
                            prefix,
                            mode.zone,
                            replay.as_deref_mut(),
                        ),
                        Cow::Borrowed(Value::Object(raw)) => self.present_auxiliary(
                            raw.iter()
                                .map(|(id, item)| (id.clone(), Cow::Borrowed(item))),
                            prefix,
                            mode.zone,
                            replay.as_deref_mut(),
                        ),
                        _ => (JsonObject::new(), Vec::new()),
                    }
                };
                if mode.zone.is_some() {
                    if !duplicates.is_empty() {
                        already.insert(key.clone(), Value::Array(duplicates));
                    }
                    if !items.is_empty() || !already.contains_key(&key) {
                        result.insert(key, Value::Object(items));
                    }
                }
            } else if key == "results" {
                if let Some(zone) = mode.zone {
                    let mut value = value.into_owned();
                    if let Some(items) = value.as_array_mut() {
                        for item in items {
                            self.present_expansion(item, zone, replay.as_deref_mut());
                        }
                    }
                    result.insert(key, value);
                } else if let Some(items) = value.as_array() {
                    for item in items {
                        self.observe_expansion(item);
                    }
                }
            } else if mode.zone.is_some() && key != "count" {
                result.insert(key, value.into_owned());
            }
        }
        if !already.is_empty() {
            result.insert("already_shown".into(), Value::Object(already));
        }
        result
    }

    fn present_auxiliary<'a>(
        &mut self,
        rows: impl Iterator<Item = (String, Cow<'a, Value>)>,
        prefix: &'static str,
        zone: Option<&TimeZone>,
        mut replay: Option<&mut AuxiliaryReplay>,
    ) -> (JsonObject, Vec<Value>) {
        let mut items = JsonObject::new();
        let mut duplicates = Vec::new();
        for (id, item) in rows {
            let alias = self.alias(&id, prefix);
            let Some(zone) = zone else {
                self.observe_item_aliases(&item);
                continue;
            };
            if let Some(item) =
                self.render_auxiliary(prefix, id, &alias, zone, replay.as_deref_mut(), || {
                    item.into_owned()
                })
            {
                items.insert(alias, item);
            } else {
                duplicates.push(Value::String(alias));
            }
        }
        (items, duplicates)
    }

    fn present_typed_source_facts(
        &mut self,
        source: Cow<'_, SourceFacts>,
        mode: EvidenceMode<'_>,
        replay: Option<&mut AuxiliaryReplay>,
    ) -> (JsonObject, Vec<Value>) {
        match source {
            Cow::Owned(source) => self.present_source_facts(
                source
                    .facts
                    .into_iter()
                    .map(|(id, fact)| (id, Cow::Owned(fact))),
                source.citations,
                mode,
                replay,
            ),
            Cow::Borrowed(source) => self.present_source_facts(
                source
                    .facts
                    .iter()
                    .map(|(&id, fact)| (id, Cow::Borrowed(fact))),
                source.citations,
                mode,
                replay,
            ),
        }
    }

    /// Compact a source fact only if its payload must actually be shown.
    fn present_source_facts<'a>(
        &mut self,
        rows: impl Iterator<Item = (Uuid, Cow<'a, RecallResult>)>,
        citations: bool,
        mode: EvidenceMode<'_>,
        mut replay: Option<&mut AuxiliaryReplay>,
    ) -> (JsonObject, Vec<Value>) {
        let mut items = JsonObject::new();
        let mut duplicates = Vec::new();
        for (id, fact) in rows {
            let mut buf = Uuid::encode_buffer();
            let id_text = id.hyphenated().encode_lower(&mut buf);
            if mode.scan_ids {
                self.seen_uuids.insert(id);
                self.see_primary_fact(&fact);
            }
            let alias = self.alias(id_text, "f");
            if let Some(zone) = mode.zone {
                if citations {
                    self.remember_primary(Cow::Borrowed(&fact));
                }
                if let Some(item) = self.render_auxiliary(
                    "f",
                    id_text.to_owned(),
                    &alias,
                    zone,
                    replay.as_deref_mut(),
                    || match fact {
                        Cow::Owned(fact) => compact_fact_owned(fact),
                        Cow::Borrowed(fact) => compact_fact(fact),
                    },
                ) {
                    items.insert(alias, item);
                } else {
                    duplicates.push(Value::String(alias));
                }
            } else {
                for source in fact.source_fact_ids.iter().flatten() {
                    self.alias(
                        source.hyphenated().encode_lower(&mut Uuid::encode_buffer()),
                        "f",
                    );
                }
                if citations {
                    self.remember_primary(fact);
                }
            }
        }
        (items, duplicates)
    }

    fn render_auxiliary(
        &mut self,
        prefix: &'static str,
        id: String,
        alias: &str,
        zone: &TimeZone,
        mut replay: Option<&mut AuxiliaryReplay>,
        materialize: impl FnOnce() -> Value,
    ) -> Option<Value> {
        let cached = replay.as_deref_mut().and_then(AuxiliaryReplay::cached);
        if let Some(digest) = cached {
            // Compare against the latest digest, even with interleaved groups.
            if self.auxiliary.insert((prefix, id.clone()), digest) == Some(digest) {
                return None;
            }
        }
        let mut item = materialize();
        self.present_item(&mut item, alias, zone);
        if cached.is_none() && self.repeated_payload(prefix, id, &item, replay) {
            None
        } else {
            Some(item)
        }
    }

    fn primary_alias(&mut self, prefix: &'static str, id: &str, full: bool) -> (String, bool) {
        let alias = self.alias(id, prefix);
        let fresh = self.shown.insert((prefix, id.into(), full));
        (alias, fresh)
    }

    fn present_typed_primary(
        &mut self,
        primary: Cow<'_, PrimaryRows>,
        prefix: &'static str,
        mode: EvidenceMode<'_>,
    ) -> (Vec<Value>, Vec<Value>) {
        match primary {
            Cow::Owned(PrimaryRows::Facts(facts)) => self.present_primary_rows(
                facts.facts.into_iter().map(Cow::Owned),
                facts.citations,
                prefix,
                mode,
            ),
            Cow::Borrowed(PrimaryRows::Facts(facts)) => self.present_primary_rows(
                facts.facts.iter().map(Cow::Borrowed),
                facts.citations,
                prefix,
                mode,
            ),
            Cow::Owned(PrimaryRows::Pages(rows)) => {
                self.present_pages(rows.into_iter().map(Cow::Owned), mode)
            }
            Cow::Borrowed(PrimaryRows::Pages(rows)) => {
                self.present_pages(rows.iter().map(Cow::Borrowed), mode)
            }
        }
    }

    fn present_primary_rows<'a>(
        &mut self,
        facts: impl Iterator<Item = Cow<'a, RecallResult>>,
        citations: bool,
        prefix: &'static str,
        mode: EvidenceMode<'_>,
    ) -> (Vec<Value>, Vec<Value>) {
        let mut presented = Vec::new();
        let mut duplicates = Vec::new();
        for fact in facts {
            let mut buf = Uuid::encode_buffer();
            let id = fact.id.hyphenated().encode_lower(&mut buf);
            let (alias, fresh) = self.primary_alias(prefix, id, false);
            if mode.scan_ids {
                self.see_primary_fact(&fact);
            }
            let Some(zone) = mode.zone else {
                if fresh {
                    for source in fact.source_fact_ids.iter().flatten() {
                        let mut source_buf = Uuid::encode_buffer();
                        self.alias(source.hyphenated().encode_lower(&mut source_buf), "f");
                    }
                }
                if citations {
                    self.remember_primary(fact);
                }
                continue;
            };
            if !fresh {
                duplicates.push(Value::String(alias));
                if citations {
                    self.remember_primary(fact);
                }
                continue;
            }
            let mut item = if citations && !self.memories.contains_key(&fact.id) {
                let item = compact_fact(&fact);
                self.remember_primary(fact);
                item
            } else {
                match fact {
                    Cow::Owned(fact) => compact_fact_owned(fact),
                    Cow::Borrowed(fact) => compact_fact(fact),
                }
            };
            self.present_item(&mut item, &alias, zone);
            if prefix == "o"
                && let Some(item) = item.as_object_mut()
            {
                item.remove("type");
            }
            presented.push(item);
        }
        (presented, duplicates)
    }

    fn remember_primary(&mut self, fact: Cow<'_, RecallResult>) {
        self.remember_fact(fact.id, || match fact {
            Cow::Owned(fact) => fact.into(),
            Cow::Borrowed(fact) => fact.into(),
        });
    }

    /// Scan exactly the raw compact projection's UUID-bearing values without
    /// walking its materialized JSON projection.
    pub(super) fn see_primary_fact(&mut self, fact: &RecallResult) {
        self.seen_uuids.insert(fact.id);
        self.see(&fact.text);
        if let Some(context) = hs_core::prompt::truncate_context_for_prompt(fact.context.as_deref())
        {
            self.see(&context);
        }
        for text in fact.tags.iter().chain(fact.entities.iter().flatten()) {
            self.see(text);
        }
        if let Some(ids) = &fact.source_fact_ids {
            self.seen_uuids.extend(ids.iter().copied());
        }
        for (key, value) in &fact.metadata {
            self.see(key);
            self.see_value(value);
        }
        for attachment in &fact.attachments {
            for text in [
                &attachment.id,
                &attachment.hash,
                &attachment.kind,
                &attachment.media_type,
                &attachment.url,
            ] {
                self.see(text);
            }
            if let Some(filename) = &attachment.filename {
                self.see(filename);
            }
        }
    }

    fn present_pages<'a>(
        &mut self,
        rows: impl Iterator<Item = Cow<'a, PageRow>>,
        mode: EvidenceMode<'_>,
    ) -> (Vec<Value>, Vec<Value>) {
        let mut presented = Vec::new();
        let mut duplicates = Vec::new();
        for row in rows {
            if mode.scan_ids {
                self.see_value(&row.item);
                if let Some(page) = &row.citation {
                    self.see(&page.text);
                }
            }
            // PagePacking always constructs a string ID for this typed row.
            let (alias, fresh) = self.primary_alias(
                "p",
                row.item["id"].as_str().expect("typed page id"),
                row.item.get("content").is_some(),
            );
            let citation = if let Some(zone) = mode.zone.filter(|_| fresh) {
                let (mut item, citation) = row.into_owned().materialize();
                self.present_item(&mut item, &alias, zone);
                presented.push(item);
                citation
            } else {
                if mode.zone.is_some() {
                    duplicates.push(Value::String(alias));
                }
                match row {
                    Cow::Owned(row) => row.citation,
                    Cow::Borrowed(row) => row.citation.clone(),
                }
            };
            if let Some(page) = citation {
                self.pages.insert(page.id.clone(), page);
            }
        }
        (presented, duplicates)
    }

    fn present_list<'a>(
        &mut self,
        items: impl Iterator<Item = Cow<'a, Value>>,
        prefix: &'static str,
        zone: Option<&TimeZone>,
    ) -> (Vec<Value>, Vec<Value>) {
        let mut presented = Vec::new();
        let mut duplicates = Vec::new();
        for item in items {
            let Some(id) = item["id"].as_str() else {
                if zone.is_some() {
                    presented.push(item.into_owned());
                }
                continue;
            };
            let (alias, fresh) = self.primary_alias(prefix, id, item.get("content").is_some());
            if !fresh {
                if zone.is_some() {
                    duplicates.push(Value::String(alias));
                }
                continue;
            }
            let Some(zone) = zone else {
                self.observe_item_aliases(&item);
                continue;
            };
            let mut item = item.into_owned();
            self.present_item(&mut item, &alias, zone);
            if prefix == "o"
                && let Some(item) = item.as_object_mut()
            {
                item.remove("type");
            }
            presented.push(item);
        }
        (presented, duplicates)
    }

    fn present_expansion(
        &mut self,
        item: &mut Value,
        zone: &TimeZone,
        mut replay: Option<&mut AuxiliaryReplay>,
    ) {
        if let Some(id) = item["memory"]["id"].as_str() {
            let prefix = if item["memory"]["type"] == "observation" {
                "o"
            } else {
                "f"
            };
            let alias = self.alias(id, prefix);
            item["memory_id"] = json!(alias);
            self.present_item(&mut item["memory"], &alias, zone);
        } else if let Some(id) = item["memory_id"].as_str() {
            item["memory_id"] = json!(self.aliases.get(id).map_or(id, String::as_str));
        }
        if let Some(id) = item["chunk"]["id"].as_str() {
            let alias = self.alias(id, "c");
            self.present_item(&mut item["chunk"], &alias, zone);
            if self.repeated_payload(
                "expanded_chunk",
                alias.clone(),
                &item["chunk"],
                replay.as_deref_mut(),
            ) {
                item["chunk"] = json!({"id":alias,"already_shown":true});
            }
        }
        if let Some(id) = item["document"]["id"].as_str()
            && self.repeated_payload("document", id.to_owned(), &item["document"], replay)
        {
            item["document"] = json!({"id":id,"already_shown":true});
        }
    }

    fn observe_item_aliases(&mut self, item: &Value) {
        if let Some(ids) = item.get("source_fact_ids").and_then(Value::as_array) {
            for raw in ids.iter().filter_map(Value::as_str) {
                self.alias(raw, "f");
            }
        }
        if let Some(raw) = item.get("chunk_id").and_then(Value::as_str) {
            self.alias(raw, "c");
        }
    }

    fn observe_expansion(&mut self, item: &Value) {
        if let Some(id) = item["memory"]["id"].as_str() {
            let prefix = if item["memory"]["type"] == "observation" {
                "o"
            } else {
                "f"
            };
            self.alias(id, prefix);
            self.observe_item_aliases(&item["memory"]);
        }
        if let Some(id) = item["chunk"]["id"].as_str() {
            self.alias(id, "c");
            self.observe_item_aliases(&item["chunk"]);
        }
    }

    // D-084: only byte-identical presented payloads are elided. A change in
    // text, truncation, date, or source metadata is presented again.
    fn repeated_payload(
        &mut self,
        kind: &'static str,
        id: String,
        item: &Value,
        mut replay: Option<&mut AuxiliaryReplay>,
    ) -> bool {
        let digest = if let Some(digest) = replay.as_deref_mut().and_then(AuxiliaryReplay::cached) {
            digest
        } else {
            let mut writer = DigestWriter(Sha256::new());
            // JSON Value serialization into this infallible writer cannot fail.
            serde_json::to_writer(&mut writer, item).expect("JSON value digest writer");
            let digest = writer.0.finalize().into();
            if let Some(replay) = replay {
                replay.record(digest);
            }
            digest
        };
        self.auxiliary.insert((kind, id), digest) == Some(digest)
    }

    fn present_item(&mut self, item: &mut Value, alias: &str, zone: &TimeZone) {
        let Some(fields) = item.as_object_mut() else {
            return;
        };
        if let Some(id) = fields.get_mut("id") {
            *id = Value::String(alias.to_owned());
        }
        if let Some(ids) = fields
            .get_mut("source_fact_ids")
            .and_then(Value::as_array_mut)
        {
            for id in ids {
                if let Some(raw) = id.as_str() {
                    *id = Value::String(self.alias(raw, "f"));
                }
            }
        }
        if let Some(id) = fields.get_mut("chunk_id")
            && let Some(raw) = id.as_str()
        {
            *id = Value::String(self.alias(raw, "c"));
        }
        for key in [
            "mentioned_at",
            "occurred_start",
            "occurred_end",
            "updated_at",
            "created_at",
        ] {
            if let Some(value) = fields.get_mut(key)
                && let Some(time) = value
                    .as_str()
                    .and_then(|s| s.parse::<jiff::Timestamp>().ok())
            {
                *value = json!(
                    time.to_zoned_datetime(zone.clone())
                        .strftime("%Y-%m-%d %H:%M")
                        .to_string()
                );
            }
        }
        if fields.get("occurred_start") == fields.get("occurred_end") {
            fields.remove("occurred_end");
        }
    }

    pub fn based_on(&mut self, done: Option<&Call>, directives: Vec<DirectiveEvidence>) -> BasedOn {
        let mut available_memories = std::mem::take(&mut self.memories);
        let mut available_pages = std::mem::take(&mut self.pages);
        if let Some(done) = done {
            // The reference uses an empty or entirely invalid ID selection as
            // all retrieved evidence in that category, not as no grounding.
            let selected = |key, observation| {
                ids(&done.arguments, key)
                    .filter_map(|id| canonical_uuid(self.resolve(id)))
                    .filter(|id| {
                        available_memories.get(id).is_some_and(|fact| {
                            (fact.fact_type == FactType::Observation) == observation
                        })
                    })
                    .collect::<HashSet<_>>()
            };
            let memories = selected("memory_ids", false);
            let observations = selected("observation_ids", true);
            if !memories.is_empty() || !observations.is_empty() {
                available_memories.retain(|id, fact| {
                    let selection = if fact.fact_type == FactType::Observation {
                        &observations
                    } else {
                        &memories
                    };
                    selection.is_empty() || selection.contains(id)
                });
            }
            let pages: HashSet<_> = ids(&done.arguments, "mental_model_ids")
                .map(|id| self.resolve(id))
                .filter(|id| available_pages.contains_key(*id))
                .collect();
            if !pages.is_empty() {
                available_pages.retain(|id, _| pages.contains(id.as_str()));
            }
        }
        BasedOn {
            memories: available_memories.into_values().collect(),
            mental_models: available_pages.into_values().collect(),
            directives,
        }
    }
}

pub(super) fn resolve_text(ids: &HashMap<String, String>, text: String) -> String {
    if ids.is_empty() {
        return text;
    }
    let word = |ch: char| ch.is_alphanumeric() || ch == '_';
    let mut result = None;
    let mut end = 0;
    for alias in ALIASES.find_iter(&text) {
        let before = text[..alias.start()].chars().next_back();
        let mut after = text[alias.end()..].chars();
        let embedded = before.is_some_and(|ch| word(ch) || "./:@-".contains(ch))
            || after.next().is_some_and(|ch| {
                word(ch)
                    || "/@-".contains(ch)
                    || ".:".contains(ch) && after.next().is_some_and(word)
            });
        if !embedded && let Some(id) = ids.get(alias.as_str()) {
            let result = result.get_or_insert_with(|| String::with_capacity(text.len()));
            result.push_str(&text[end..alias.start()]);
            result.push_str(id);
            end = alias.end();
        }
    }
    if let Some(mut result) = result {
        result.push_str(&text[end..]);
        result
    } else {
        text
    }
}

pub(super) fn drop_unseen_ids(seen: &HashSet<Uuid>, text: String) -> String {
    if text.len() < 36 {
        return text;
    }
    let mut result = None;
    let mut end = 0;
    for id in UUIDS.find_iter(&text) {
        if !Uuid::parse_str(id.as_str()).is_ok_and(|id| seen.contains(&id)) {
            let result = result.get_or_insert_with(|| String::with_capacity(text.len()));
            result.push_str(&text[end..id.start()]);
            result.push_str("[unverified id]");
            end = id.end();
        }
    }
    if let Some(mut result) = result {
        result.push_str(&text[end..]);
        result
    } else {
        text
    }
}

/// Preserve canonical wire UUID matching without allocating a lowercase string.
pub(super) fn canonical_uuid(text: &str) -> Option<Uuid> {
    let id = Uuid::parse_str(text).ok()?;
    (id.hyphenated().encode_lower(&mut Uuid::encode_buffer()) == text).then_some(id)
}

struct DigestWriter(Sha256);

impl Write for DigestWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn ids<'a>(arguments: &'a JsonObject, name: &str) -> impl Iterator<Item = &'a str> {
    arguments
        .get(name)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

pub(super) fn compact_fact(fact: &RecallResult) -> Value {
    compact_projection(
        fact,
        fact.text.clone(),
        fact.metadata.clone(),
        fact.entities.clone(),
        fact.tags.clone(),
    )
}

pub(super) fn compact_fact_owned(mut fact: RecallResult) -> Value {
    let text = std::mem::take(&mut fact.text);
    let metadata = std::mem::take(&mut fact.metadata);
    let entities = fact.entities.take();
    let tags = std::mem::take(&mut fact.tags);
    compact_projection(&fact, text, metadata, entities, tags)
}

fn strings_value(strings: Vec<String>) -> Value {
    Value::Array(strings.into_iter().map(Value::String).collect())
}

fn compact_projection(
    fact: &RecallResult,
    text: String,
    metadata: JsonObject,
    entities: Option<Vec<String>>,
    tags: Vec<String>,
) -> Value {
    // Keep the reference projection's existing field order (including the
    // optional attachment case) without inserting fields only to remove them.
    let mut object = JsonObject::new();
    object.insert("id".into(), json!(fact.id));
    object.insert("text".into(), Value::String(text));
    object.extend([
        ("type".into(), json!(fact.fact_type)),
        (
            "entities".into(),
            entities.map_or(Value::Null, strings_value),
        ),
        (
            "context".into(),
            json!(hs_core::prompt::truncate_context_for_prompt(
                fact.context.as_deref()
            )),
        ),
        ("occurred_start".into(), json!(fact.occurred_start)),
        ("occurred_end".into(), json!(fact.occurred_end)),
        ("mentioned_at".into(), json!(fact.mentioned_at)),
    ]);
    if fact.attachments.is_empty() {
        object.insert("source_fact_ids".into(), json!(fact.source_fact_ids));
        object.insert("metadata".into(), Value::Object(metadata));
        object.insert("proof_count".into(), json!(fact.proof_count));
        object.insert("tags".into(), strings_value(tags));
    } else {
        object.insert("proof_count".into(), json!(fact.proof_count));
        object.insert("metadata".into(), Value::Object(metadata));
        object.insert("attachments".into(), json!(fact.attachments));
        object.insert("tags".into(), strings_value(tags));
        object.insert("source_fact_ids".into(), json!(fact.source_fact_ids));
    }
    object.retain(|_, v| {
        !(v.is_null()
            || v.as_str() == Some("")
            || v.as_array().is_some_and(Vec::is_empty)
            || v.as_object().is_some_and(JsonObject::is_empty))
    });
    Value::Object(object)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recall::{Attachment, RecallScores};
    use hs_store::recall::RecallHydratedFact;

    #[test]
    fn done_citations_filter_each_category_only_when_a_valid_id_was_selected() {
        let fact_ids = [Uuid::from_u128(1), Uuid::from_u128(2), Uuid::from_u128(3)];
        let fixture = || {
            let mut evidence = Evidence::default();
            for (id, fact_type) in fact_ids.into_iter().zip([
                FactType::World,
                FactType::Experience,
                FactType::Observation,
            ]) {
                evidence.memories.insert(
                    id,
                    ReflectFact {
                        id,
                        fact_type,
                        text: id.to_string(),
                        context: None,
                        occurred_start: None,
                        occurred_end: None,
                        mentioned_at: None,
                        document_id: None,
                        chunk_id: None,
                        tags: vec![],
                        metadata: JsonObject::new(),
                        attachments: vec![],
                    },
                );
            }
            for id in ["first", "second"] {
                evidence.pages.insert(
                    id.into(),
                    MentalModelEvidence {
                        id: id.into(),
                        text: id.into(),
                        context: None,
                    },
                );
            }
            evidence.ids.insert("f1".into(), fact_ids[0].to_string());
            evidence.ids.insert("o1".into(), fact_ids[2].to_string());
            evidence
        };
        let done = |arguments: Value| Call {
            name: super::super::protocol::ToolName::Done,
            arguments: arguments.as_object().unwrap().clone(),
        };
        for args in [
            json!({}),
            json!({"memory_ids":["o1","unknown"],"observation_ids":["f1"],"mental_model_ids":["unknown"]}),
        ] {
            let result = fixture().based_on(Some(&done(args)), Vec::new());
            assert_eq!(
                result
                    .memories
                    .iter()
                    .map(|fact| fact.id)
                    .collect::<Vec<_>>(),
                fact_ids
            );
            assert_eq!(result.mental_models.len(), 2);
        }
        let result = fixture().based_on(
            Some(&done(
                json!({"memory_ids":["f1","f1","unknown"],"mental_model_ids":["second"]}),
            )),
            Vec::new(),
        );
        assert_eq!(
            result
                .memories
                .iter()
                .map(|fact| fact.id)
                .collect::<Vec<_>>(),
            [fact_ids[0], fact_ids[2]]
        );
        assert_eq!(result.mental_models[0].id, "second");
        assert_eq!(result.mental_models.len(), 1);
    }

    fn benchmark_output(count: usize, repeats: usize, version: usize) -> ToolOutput {
        let mut chunks = JsonObject::new();
        let mut source_facts = JsonObject::new();
        let mut facts = Vec::new();
        let mut expanded = Vec::new();
        let date = "2026-12-19T10:30:00Z";
        let text = format!("Compiler evidence version {version}. 中華. ").repeat(repeats);
        for index in 0..count {
            let id = Uuid::from_u128(1000 + index as u128);
            let source = Uuid::from_u128(2000 + index as u128);
            let chunk = format!("chunk-{index}");
            let mut fact = RecallResult::from_fact(
                id,
                FactType::Observation,
                Some(chunk.clone()),
                vec!["team".into()],
                RecallHydratedFact {
                    text: text.clone(),
                    context: Some("Compiler".into()),
                    document_id: Some("doc".into()),
                    occurred_start: None,
                    occurred_end: None,
                    mentioned_at: Some(date.parse().unwrap()),
                    proof_count: None,
                    metadata: JsonObject::from_iter([(
                        "uuid".into(),
                        json!(Uuid::from_u128(10 + version as u128)),
                    )]),
                },
            );
            fact.source_fact_ids = Some(vec![source]);
            facts.push(fact);
            chunks.insert(
                chunk.clone(),
                json!({"chunk_text":text,"mentioned_at":date}),
            );
            source_facts.insert(
                source.to_string(),
                json!({"id":source,"text":text,"mentioned_at":date,"chunk_id":chunk}),
            );
            expanded.push(json!({"memory_id":id,"memory":{"id":id,"type":"observation","source_fact_ids":[source]},"chunk":{"id":chunk,"text":text,"mentioned_at":date},"document":{"id":"doc","full_text":format!("{text}{index}")}}));
        }
        ToolOutput {
            data: JsonObject::from_iter([
                ("query".into(), json!("compiler")),
                ("observations".into(), json!([])),
                ("chunks".into(), Value::Object(chunks)),
                ("source_facts".into(), Value::Object(source_facts)),
                ("results".into(), Value::Array(expanded)),
                (
                    "mental_models".into(),
                    json!([{"id":"page","content":text}]),
                ),
            ]),
            primary: Some(PrimaryRows::Facts(PrimaryFacts {
                observations: true,
                citations: true,
                facts,
            })),
            pages: vec![MentalModelEvidence {
                id: "page".into(),
                text,
                context: Some("Compiler".into()),
            }],
            ..Default::default()
        }
    }

    fn source_fixture(count: usize, repeats: usize, version: usize, citations: bool) -> ToolOutput {
        let mut fixture = benchmark_output(count, repeats, version);
        let Some(PrimaryRows::Facts(facts)) = fixture.primary.take() else {
            unreachable!()
        };
        let facts = facts
            .facts
            .into_iter()
            .map(|mut fact| {
                fact.id = Uuid::from_u128(fact.id.as_u128() + 1000);
                fact.fact_type = FactType::World;
                (fact.id, fact)
            })
            .collect();
        ToolOutput {
            data: JsonObject::from_iter([("source_facts".into(), json!({}))]),
            source_facts: Some(SourceFacts { citations, facts }),
            ..ToolOutput::default()
        }
    }

    #[test]
    fn typed_source_facts_preserve_raw_rendered_and_terminal_evidence() {
        for citations in [false, true] {
            let a = source_fixture(3, 4, 1, citations);
            let b = source_fixture(3, 4, 2, citations);
            let mut eager = [a.clone(), b.clone()];
            for output in &mut eager {
                output.materialize_raw();
            }
            for mode in [Some(&TimeZone::UTC), None] {
                let mut expected = Evidence::default();
                let mut actual = Evidence::default();
                let mut replay = [AuxiliaryReplay::default(), AuxiliaryReplay::default()];
                for index in [0, 0, 1, 0] {
                    replay[index].rewind();
                    let mode = EvidenceMode {
                        zone: mode,
                        scan_ids: true,
                    };
                    let shown = expected.present_shared_borrowed(&eager[index], mode, None);
                    let typed = actual.present_shared_borrowed(
                        if index == 0 { &a } else { &b },
                        mode,
                        Some(&mut replay[index]),
                    );
                    assert_eq!(
                        serde_json::to_string(&typed).unwrap(),
                        serde_json::to_string(&shown).unwrap()
                    );
                }
                assert_same_answer_state(expected, actual);
            }
            let mut expected = Evidence::default();
            let mut actual = Evidence::default();
            let mode = EvidenceMode {
                zone: Some(&TimeZone::UTC),
                scan_ids: true,
            };
            assert_eq!(
                expected.present_owned(eager[0].clone(), mode, None),
                actual.present_owned(a, mode, None)
            );
            assert_same_answer_state(expected, actual);
        }
    }

    #[test]
    fn first_shared_memory_citation_moves_and_keeps_first_value() {
        let mut first = source_fixture(1, 4, 1, true);
        first.materialize_raw();
        let original = first.memories[0].text.clone();
        let pointer = first.memories[0].text.as_ptr();
        let mut second = source_fixture(1, 4, 2, true);
        second.materialize_raw();
        let mode = EvidenceMode {
            zone: None,
            scan_ids: true,
        };
        let mut state = Evidence::default();
        let memories = std::mem::take(&mut first.memories);
        state.present_shared(&first, memories.into_iter().map(Cow::Owned), mode, None);
        state.present_owned(second, mode, None);
        state.present_owned(first, mode, None);
        let based = state.based_on(None, Vec::new());
        assert_eq!(based.memories[0].text, original);
        assert_eq!(based.memories[0].text.as_ptr(), pointer);
    }

    #[test]
    #[ignore = "release-mode typed auxiliary projection benchmark"]
    fn benchmark_typed_source_facts() {
        use std::{hint::black_box, time::Instant};
        for (count, repeats) in [(4, 4), (32, 400)] {
            let fixture = source_fixture(count, repeats, 1, true);
            for (label, zone, presentations) in [
                ("terminal", None, 1),
                ("novel", Some(&TimeZone::UTC), 1),
                ("repeated", Some(&TimeZone::UTC), 12),
            ] {
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..7 {
                    let mut states = [Evidence::default(), Evidence::default()];
                    let mut results = [Vec::new(), Vec::new()];
                    for index in [trial % 2, 1 - trial % 2] {
                        let output = fixture.clone();
                        let start = Instant::now();
                        let mut output = output;
                        if index == 0 {
                            output.materialize_raw();
                        }
                        let mut replay = AuxiliaryReplay::default();
                        for call in 0..presentations {
                            replay.rewind();
                            let mode = EvidenceMode {
                                zone,
                                scan_ids: call == 0,
                            };
                            let shown = states[index].present_shared_borrowed(
                                &output,
                                mode,
                                Some(&mut replay),
                            );
                            results[index].push(black_box(shown));
                        }
                        times[index].push(start.elapsed());
                    }
                    assert_eq!(results[0], results[1]);
                    let [old, new] = states;
                    assert_same_answer_state(old, new);
                }
                for time in &mut times {
                    time.sort_unstable();
                }
                println!(
                    "source {label} n={count} bytes={}: eager {:?}, typed {:?}",
                    fixture.payload_bytes(),
                    times[0][3],
                    times[1][3]
                );
            }
        }
    }

    fn assert_same_answer_state(mut expected: Evidence, mut actual: Evidence) {
        assert_eq!(actual.aliases, expected.aliases);
        assert_eq!(actual.ids, expected.ids);
        assert_eq!(actual.seen_uuids, expected.seen_uuids);
        assert_eq!(actual.shown, expected.shown);
        assert_eq!(
            serde_json::to_value(actual.based_on(None, Vec::new())).unwrap(),
            serde_json::to_value(expected.based_on(None, Vec::new())).unwrap()
        );
    }

    #[test]
    fn last_trace_moves_citations_and_terminal_registration_matches_rendering() {
        let mut output = benchmark_output(3, 2, 1);
        output.materialize_raw();
        let fact_ptr = output.memories[0].text.as_ptr();
        let page_ptr = output.pages[0].text.as_ptr();
        let mut evidence = Evidence::default();
        let (shown, raw) = evidence.present_traced(
            output,
            EvidenceMode {
                zone: Some(&TimeZone::UTC),
                scan_ids: true,
            },
            None,
        );
        assert_eq!(
            raw["observations"][0]["id"],
            Uuid::from_u128(1000).to_string()
        );
        assert_eq!(shown["observations"][0]["id"], "o1");
        let cited = evidence.based_on(None, Vec::new());
        assert_eq!(cited.memories[0].text.as_ptr(), fact_ptr);
        assert_eq!(cited.mental_models[0].text.as_ptr(), page_ptr);
        for raw in [false, true] {
            for borrowed in [false, true] {
                let mut first = benchmark_output(3, 2, 1);
                let mut second = benchmark_output(3, 2, 2);
                if raw {
                    first.materialize_raw();
                    second.materialize_raw();
                }
                let mut expected = Evidence::default();
                let mut actual = Evidence::default();
                for result in [&first, &second, &first] {
                    if borrowed {
                        expected.present_borrowed(result, &TimeZone::UTC, true);
                        assert_eq!(
                            actual.present_shared_borrowed(
                                result,
                                EvidenceMode {
                                    zone: None,
                                    scan_ids: true
                                },
                                None
                            ),
                            JsonObject::new()
                        );
                    } else {
                        expected.present(result.clone(), &TimeZone::UTC, true);
                        actual.present_owned(
                            result.clone(),
                            EvidenceMode {
                                zone: None,
                                scan_ids: true,
                            },
                            None,
                        );
                    }
                }
                assert_same_answer_state(expected, actual);
            }
        }
        let output = page_output(3, "visible UUID 00000000-0000-0000-0000-000000000001", true);
        let mut expected = Evidence::default();
        let mut actual = Evidence::default();
        expected.present(output.clone(), &TimeZone::UTC, true);
        actual.present_owned(
            output,
            EvidenceMode {
                zone: None,
                scan_ids: true,
            },
            None,
        );
        assert_same_answer_state(expected, actual);
    }

    #[test]
    fn auxiliary_replay_preserves_interleaved_changes_and_expansion_order() {
        let a = benchmark_output(3, 2, 1);
        let b = benchmark_output(3, 2, 2);
        let mut expected = Evidence::default();
        let mut actual = Evidence::default();
        let mut replay = [AuxiliaryReplay::default(), AuxiliaryReplay::default()];
        for index in [0, 0, 1, 0, 1, 1] {
            let output = if index == 0 { &a } else { &b };
            replay[index].rewind();
            let before = expected.present_borrowed(output, &TimeZone::UTC, true);
            let after = actual.present_shared_borrowed(
                output,
                EvidenceMode {
                    zone: Some(&TimeZone::UTC),
                    scan_ids: true,
                },
                Some(&mut replay[index]),
            );
            assert_eq!(
                serde_json::to_string(&after).unwrap(),
                serde_json::to_string(&before).unwrap()
            );
        }
        assert_eq!(expected.auxiliary, actual.auxiliary);
        assert_same_answer_state(expected, actual);
    }

    #[test]
    #[ignore = "release-mode terminal registration and auxiliary replay benchmarks"]
    fn benchmark_terminal_registration_and_auxiliary_replay() {
        use std::{hint::black_box, time::Instant};
        for (count, repeats) in [(4, 4), (32, 400)] {
            let a = benchmark_output(count, repeats, 1);
            let b = benchmark_output(count, repeats, 2);
            for raw in [false, true] {
                let mut a = a.clone();
                let mut b = b.clone();
                if raw {
                    a.materialize_raw();
                    b.materialize_raw();
                }
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..7 {
                    let mut states = [Evidence::default(), Evidence::default()];
                    for index in [trial % 2, 1 - trial % 2] {
                        let now = Instant::now();
                        for _ in 0..8 {
                            let mut state = Evidence::default();
                            for result in [&a, &b, &a] {
                                black_box(state.present_shared_borrowed(
                                    result,
                                    EvidenceMode {
                                        zone: (index == 0).then_some(&TimeZone::UTC),
                                        scan_ids: true,
                                    },
                                    None,
                                ));
                            }
                            states[index] = state;
                        }
                        times[index].push(now.elapsed());
                    }
                    let [old, new] = states;
                    assert_same_answer_state(old, new);
                }
                for runs in &mut times {
                    runs.sort_unstable();
                }
                println!(
                    "terminal n={count} bytes={} raw={raw} 8 × 3 results: rendered {:?}, state only {:?}",
                    a.payload_bytes(),
                    times[0][3],
                    times[1][3]
                );
            }
            for interleaved in [false, true] {
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..7 {
                    let mut outputs = [Vec::new(), Vec::new()];
                    for index in [trial % 2, 1 - trial % 2] {
                        let now = Instant::now();
                        let mut state = Evidence::default();
                        let mut replay = [AuxiliaryReplay::default(), AuxiliaryReplay::default()];
                        for i in 0..12 {
                            let group = usize::from(interleaved && i % 3 == 1);
                            replay[group].rewind();
                            let shown = state.present_shared_borrowed(
                                if group == 0 { &a } else { &b },
                                EvidenceMode {
                                    zone: Some(&TimeZone::UTC),
                                    scan_ids: i < 2,
                                },
                                (index == 1).then_some(&mut replay[group]),
                            );
                            outputs[index].push(black_box(shown));
                        }
                        times[index].push(now.elapsed());
                    }
                    assert_eq!(outputs[0], outputs[1]);
                }
                for runs in &mut times {
                    runs.sort_unstable();
                }
                println!(
                    "auxiliary replay n={count} bytes={} interleaved={interleaved} 12 calls: independent {:?}, reused {:?}",
                    a.payload_bytes(),
                    times[0][3],
                    times[1][3]
                );
            }
        }
    }

    fn digest_payload(item: &Value, buffered: bool) -> [u8; 32] {
        let writer = DigestWriter(Sha256::new());
        if buffered {
            let mut writer = std::io::BufWriter::with_capacity(8192, writer);
            serde_json::to_writer(&mut writer, item).unwrap();
            writer
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)
                .unwrap()
                .0
                .finalize()
                .into()
        } else {
            let mut writer = writer;
            serde_json::to_writer(&mut writer, item).unwrap();
            writer.0.finalize().into()
        }
    }

    #[test]
    #[ignore = "release-mode paired SHA-256 JSON streaming benchmark"]
    fn benchmark_buffered_digest() {
        use std::{hint::black_box, time::Instant};
        let fixtures = [
            (
                "ordinary",
                json!({"id":"c1","chunk_text":"Compiler evidence and source provenance. 中華. ".repeat(1200),"metadata":{"index":1,"keep":true}}),
            ),
            (
                "escape-heavy",
                json!({"id":"c1","chunk_text":"a\"b\nc\td\\e 中華. ".repeat(5000)}),
            ),
            (
                "small fields",
                json!(
                    (0..1000)
                        .map(|index| json!({"index":index,"id":"c1","name":"compiler"}))
                        .collect::<Vec<_>>()
                ),
            ),
            (
                "small source",
                json!({"id":"c1","chunk_text":"Compiler evidence.","metadata":{"index":1,"keep":true}}),
            ),
        ];
        for (name, item) in fixtures {
            let expected = digest_payload(&item, false);
            assert_eq!(digest_payload(&item, true), expected);
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for index in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    for _ in 0..200 {
                        assert_eq!(
                            black_box(digest_payload(black_box(&item), index == 1)),
                            expected
                        );
                    }
                    times[index].push(start.elapsed());
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "digest {name} {} bytes x 200: direct {:?}, buffered {:?}",
                item.to_string().len(),
                times[0][3],
                times[1][3]
            );
        }
    }

    fn page_output(count: usize, text: &str, deferred: bool) -> ToolOutput {
        let rows = (0..count).map(|index| PageRow {
            item: json!({"id":format!("page-{index}"),"name":"Compiler page","tags":["team"],"updated_at":"2025-01-01T00:00:00Z","content":null}),
            citation: Some(MentalModelEvidence { id: format!("page-{index}"), text: text.to_owned(), context: Some("Compiler page".into()) }),
        }).collect();
        let mut output = ToolOutput {
            data: JsonObject::from_iter([("mental_models".into(), json!([]))]),
            primary: Some(PrimaryRows::Pages(rows)),
            ..Default::default()
        };
        if !deferred {
            output.materialize_raw();
        }
        output
    }

    #[test]
    fn deferred_pages_match_raw_presentation_and_latest_citations() {
        for borrowed in [false, true] {
            let mut baseline = Evidence::default();
            let mut actual = Evidence::default();
            for index in 0..3 {
                let text = format!("Compiler {}", Uuid::from_u128(index + 1));
                let mut eager = page_output(3, &text, false);
                let lazy = page_output(3, &text, true);
                let mut raw = lazy.clone();
                raw.materialize_raw();
                assert_eq!(
                    serde_json::to_string(&eager.data).unwrap(),
                    serde_json::to_string(&raw.data).unwrap()
                );
                let (expected, shown) = if borrowed {
                    (
                        baseline.present_borrowed(&eager, &TimeZone::UTC, true),
                        actual.present_borrowed(&lazy, &TimeZone::UTC, true),
                    )
                } else {
                    (
                        baseline.present(std::mem::take(&mut eager), &TimeZone::UTC, true),
                        actual.present(lazy, &TimeZone::UTC, true),
                    )
                };
                assert_eq!(
                    serde_json::to_string(&shown).unwrap(),
                    serde_json::to_string(&expected).unwrap()
                );
                assert_eq!(actual.seen_uuids, baseline.seen_uuids);
            }
            assert_eq!(
                serde_json::to_value(actual.based_on(None, Vec::new())).unwrap(),
                serde_json::to_value(baseline.based_on(None, Vec::new())).unwrap()
            );
        }
    }

    #[test]
    #[ignore = "release-mode paired lazy full-page projection benchmark"]
    fn benchmark_deferred_pages() {
        use std::{hint::black_box, time::Instant};
        for (name, count, text, repeats) in [
            ("small", 4, "Compiler evidence. ".repeat(8), 30),
            (
                "large repeated",
                8,
                "Compiler evidence. ".repeat(10_000),
                30,
            ),
            ("large first", 8, "Compiler evidence. ".repeat(10_000), 1),
        ] {
            let eager = page_output(count, &text, false).payload_bytes();
            let lazy = page_output(count, &text, true).payload_bytes();
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                let mut outputs = [Vec::new(), Vec::new()];
                for index in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    let mut evidence = Evidence::default();
                    for _ in 0..repeats {
                        outputs[index].push(black_box(evidence.present(
                            page_output(count, &text, index == 1),
                            &TimeZone::UTC,
                            true,
                        )));
                    }
                    times[index].push(start.elapsed());
                }
                assert_eq!(outputs[0], outputs[1]);
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "pages {name} n={count} repeats={repeats}: eager {:?} ({eager} estimated bytes), lazy {:?} ({lazy} estimated bytes)",
                times[0][3], times[1][3]
            );
        }
    }

    #[test]
    fn payload_estimate_stops_on_shape_and_repeated_trace_copies() {
        let output = ToolOutput {
            data: JsonObject::from_iter([("items".into(), json!([[], {}, ""]))]),
            ..Default::default()
        };
        let cost = output.payload_bytes();
        let mut remaining = cost * 3 - 1;
        assert!(output.fits_payload(&mut remaining));
        assert!(output.fits_payload(&mut remaining));
        assert!(!output.fits_payload(&mut remaining));
        assert_eq!(remaining, 0);
        assert!(cost >= 4 * 8);
        let mut output = output;
        output.pages.push(MentalModelEvidence {
            id: "page".into(),
            text: "x".repeat(300_000),
            context: None,
        });
        let mut remaining = hs_core::cpu::CPU_WORK_BYTES;
        assert!(!output.fits_payload(&mut remaining));
    }

    #[test]
    fn repeated_group_skips_rescanning_but_restores_changed_auxiliary_and_page_citations() {
        let id = Uuid::from_u128(1);
        let first_uuid = Uuid::from_u128(2);
        let second_uuid = Uuid::from_u128(3);
        let output = |text: Uuid| ToolOutput {
            data: JsonObject::from_iter([
                ("memories".into(), json!([])),
                (
                    "chunks".into(),
                    json!({"chunk":{"chunk_text":text.to_string()}}),
                ),
                (
                    "mental_models".into(),
                    json!([{"id":"page","content":text.to_string()}]),
                ),
            ]),
            primary: Some(PrimaryRows::Facts(PrimaryFacts {
                observations: false,
                citations: true,
                facts: vec![RecallResult::from_fact(
                    id,
                    FactType::World,
                    None,
                    Vec::new(),
                    RecallHydratedFact {
                        text: text.to_string(),
                        context: None,
                        document_id: None,
                        occurred_start: None,
                        occurred_end: None,
                        mentioned_at: None,
                        proof_count: None,
                        metadata: JsonObject::new(),
                    },
                )],
            })),
            pages: vec![MentalModelEvidence {
                id: "page".into(),
                text: text.to_string(),
                context: None,
            }],
            ..Default::default()
        };
        let a = output(first_uuid);
        let b = output(second_uuid);
        let mut baseline = Evidence::default();
        let mut optimized = Evidence::default();
        for (result, scan) in [(&a, true), (&b, true), (&a, false)] {
            let expected = baseline.present_borrowed(result, &TimeZone::UTC, true);
            let actual = optimized.present_borrowed(result, &TimeZone::UTC, scan);
            assert_eq!(
                serde_json::to_string(&actual).unwrap(),
                serde_json::to_string(&expected).unwrap()
            );
            if !scan {
                assert_eq!(actual["chunks"]["c1"]["chunk_text"], first_uuid.to_string());
            }
        }
        assert_eq!(optimized.seen_uuids, baseline.seen_uuids);
        let cited = optimized.based_on(None, Vec::new());
        assert_eq!(cited.memories[0].text, first_uuid.to_string());
        assert_eq!(cited.mental_models[0].text, first_uuid.to_string());
    }

    #[test]
    fn trace_presentation_avoids_repeated_primary_payload_clones() {
        let data = JsonObject::from_iter([("memories".into(), json!((1..=100).map(|i| json!({"id":Uuid::from_u128(i), "text":"Compiler details and evidence. ".repeat(1000)})).collect::<Vec<_>>()))]);
        let output = ToolOutput {
            data,
            ..Default::default()
        };
        let mut baseline = Evidence::default();
        let mut borrowed = Evidence::default();
        assert_eq!(
            baseline.present(output.clone(), &TimeZone::UTC, true),
            borrowed.present_borrowed(&output, &TimeZone::UTC, true)
        );
        let start = std::time::Instant::now();
        let expected: Vec<_> = (0..4)
            .map(|_| baseline.present(output.clone(), &TimeZone::UTC, true))
            .collect();
        let before = start.elapsed();
        let start = std::time::Instant::now();
        let actual: Vec<_> = (0..4)
            .map(|_| borrowed.present_borrowed(&output, &TimeZone::UTC, true))
            .collect();
        println!(
            "trace repeat presentation: {before:?} -> {:?}; avoided cloning {} raw payload bytes per turn",
            start.elapsed(),
            output.payload_bytes()
        );
        assert_eq!(actual, expected);
        assert_eq!(
            actual[0]["already_shown"]["memories"]
                .as_array()
                .unwrap()
                .len(),
            100
        );
        assert_eq!(
            output.data["memories"][0]["text"].as_str().unwrap().len(),
            31000
        );
    }

    #[test]
    fn lazy_primary_projection_matches_materialized_rows_and_retains_new_raw_ids() {
        let facts: Vec<_> = (1..=100)
            .map(|i| {
                RecallResult::from_fact(
                    Uuid::from_u128(i),
                    FactType::World,
                    None,
                    vec!["team".into()],
                    RecallHydratedFact {
                        text: "Compiler evidence for the release. ".repeat(1000),
                        context: None,
                        document_id: None,
                        occurred_start: None,
                        occurred_end: None,
                        mentioned_at: None,
                        proof_count: None,
                        metadata: JsonObject::new(),
                    },
                )
            })
            .collect();
        let mut lazy = ToolOutput {
            data: JsonObject::from_iter([
                ("query".into(), json!("compiler")),
                ("memories".into(), json!([])),
                ("chunks".into(), json!({})),
            ]),
            primary: Some(PrimaryRows::Facts(PrimaryFacts {
                observations: false,
                citations: true,
                facts,
            })),
            ..ToolOutput::default()
        };
        let mut baseline_evidence = Evidence::default();
        let mut lazy_evidence = Evidence::default();
        let mut materialized = lazy.clone();
        materialized.materialize_raw();
        assert_eq!(
            baseline_evidence.present(materialized, &TimeZone::UTC, true),
            lazy_evidence.present_borrowed(&lazy, &TimeZone::UTC, true)
        );
        let new_id = Uuid::from_u128(12345);
        let before_bytes = lazy.payload_bytes();
        let Some(PrimaryRows::Facts(primary)) = lazy.primary.as_mut() else {
            panic!("expected facts")
        };
        let fact = &mut primary.facts[0];
        fact.text.push(' ');
        fact.text.push_str(&new_id.to_string());
        let ids: Vec<_> = (20_000..20_011).map(Uuid::from_u128).collect();
        fact.context = Some(ids[0].to_string());
        fact.entities = Some(vec![ids[1].to_string()]);
        fact.tags = vec![ids[2].to_string()];
        fact.source_fact_ids = Some(vec![ids[3]]);
        fact.metadata
            .insert(ids[4].to_string(), json!([ids[5].to_string()]));
        fact.attachments = vec![Attachment {
            id: ids[6].to_string(),
            hash: ids[7].to_string(),
            kind: "image".into(),
            media_type: "image/png".into(),
            byte_size: 12,
            filename: Some(ids[8].to_string()),
            url: format!("https://example.invalid/{}", ids[9]),
        }];
        fact.document_id = Some(ids[10].to_string());
        assert!(lazy.payload_bytes() >= before_bytes + 10 * 36);
        let inputs: Vec<_> = (0..6).map(|_| lazy.clone()).collect();
        let other = inputs.clone();
        let start = std::time::Instant::now();
        let expected: Vec<_> = inputs
            .into_iter()
            .map(|mut raw| {
                raw.materialize_raw();
                baseline_evidence.present(raw, &TimeZone::UTC, true)
            })
            .collect();
        let before = start.elapsed();
        let start = std::time::Instant::now();
        let actual: Vec<_> = other
            .into_iter()
            .map(|row| lazy_evidence.present(row, &TimeZone::UTC, true))
            .collect();
        println!(
            "six repeated 100-fact projections: materialized {before:?}, lazy {:?}",
            start.elapsed()
        );
        assert_eq!(actual, expected);
        assert_eq!(lazy_evidence.seen_uuids, baseline_evidence.seen_uuids);
        assert!(lazy_evidence.seen_uuids.contains(&new_id));
        assert!(
            ids[..10]
                .iter()
                .all(|id| lazy_evidence.seen_uuids.contains(id))
        );
        assert!(!lazy_evidence.seen_uuids.contains(&ids[10]));
        assert_eq!(
            serde_json::to_value(lazy_evidence.based_on(None, vec![])).unwrap(),
            serde_json::to_value(baseline_evidence.based_on(None, vec![])).unwrap()
        );
    }

    #[test]
    fn compact_fact_preserves_previous_json_order_and_fields() {
        let mut fact = RecallResult::from_fact(
            uuid::Uuid::from_u128(42),
            FactType::Observation,
            Some("chunk".into()),
            vec!["tag".into()],
            RecallHydratedFact {
                text: "A fact".into(),
                context: Some("中".repeat(250)),
                document_id: Some("doc".into()),
                occurred_start: Some(jiff::Timestamp::UNIX_EPOCH),
                occurred_end: None,
                mentioned_at: Some(jiff::Timestamp::UNIX_EPOCH),
                proof_count: Some(2),
                metadata: JsonObject::from_iter([("key".into(), json!(1))]),
            },
        );
        fact.entities = Some(vec!["Compiler".into()]);
        fact.source_fact_ids = Some(vec![uuid::Uuid::from_u128(11)]);
        fact.proof_count = Some(2);
        fact.scores = Some(RecallScores::default());
        for attachments in [
            Vec::new(),
            vec![Attachment {
                id: "img".into(),
                hash: "hash".into(),
                kind: "image".into(),
                media_type: "image/png".into(),
                byte_size: 1,
                filename: None,
                url: "url".into(),
            }],
        ] {
            fact.attachments = attachments;
            let mut previous = serde_json::to_value(&fact).unwrap();
            let object = previous.as_object_mut().unwrap();
            for key in ["scores", "chunk_id", "document_id"] {
                object.remove(key);
            }
            object.insert(
                "context".into(),
                json!(hs_core::prompt::truncate_context_for_prompt(
                    fact.context.as_deref()
                )),
            );
            object.retain(|_, v| {
                !(v.is_null()
                    || v.as_str() == Some("")
                    || v.as_array().is_some_and(Vec::is_empty)
                    || v.as_object().is_some_and(JsonObject::is_empty))
            });
            assert_eq!(compact_fact(&fact).to_string(), previous.to_string());
            let owned = fact.clone();
            let text_ptr = owned.text.as_ptr();
            let projected = compact_fact_owned(owned);
            assert_eq!(projected.to_string(), previous.to_string());
            assert_eq!(projected["text"].as_str().unwrap().as_ptr(), text_ptr);
        }
    }

    #[test]
    fn repeated_expansion_preserves_metadata_and_resends_changed_text() {
        let mut evidence = Evidence::default();
        let mut data = JsonObject::from_iter([(
            "results".into(),
            json!([{
                "memory_id":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "memory":{"id":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","text":"Fact","type":"world"},
                "document":{"id":"doc","full_text":"Detailed compiler evidence. ".repeat(500),"metadata":{"version":1}},
                "chunk":{"id":"chunk","text":"Compiler details. ".repeat(200),"document_id":"doc","index":0}
            }]),
        )]);
        let first = evidence.present(
            ToolOutput {
                data: data.clone(),
                ..Default::default()
            },
            &TimeZone::UTC,
            true,
        );
        let repeated = evidence.present(
            ToolOutput {
                data: data.clone(),
                ..Default::default()
            },
            &TimeZone::UTC,
            true,
        );
        let encoding = hs_core::tokens::Encoding::default();
        let before = encoding.count(&Value::Object(first).to_string());
        let after = encoding.count(&Value::Object(repeated.clone()).to_string());
        println!("repeated expansion evidence: {before} -> {after} tokens");
        assert_eq!(
            repeated["results"][0]["document"],
            json!({"id":"doc","already_shown":true})
        );
        assert_eq!(
            repeated["results"][0]["chunk"],
            json!({"id":"c1","already_shown":true})
        );
        assert!(after * 10 < before);
        data["results"][0]["document"]["metadata"]["version"] = json!(2);
        data["results"][0]["chunk"]["text"] = json!("Changed chunk");
        let changed = evidence.present(
            ToolOutput {
                data,
                ..Default::default()
            },
            &TimeZone::UTC,
            true,
        );
        assert_eq!(changed["results"][0]["document"]["metadata"]["version"], 2);
        assert_eq!(changed["results"][0]["chunk"]["text"], "Changed chunk");
    }
    #[test]
    fn aliases_resolve_only_at_citation_boundaries_and_unseen_uuids_are_removed() {
        let mut evidence = Evidence::default();
        let id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
        evidence.see(id);
        assert_eq!(evidence.alias(id, "f"), "f1");
        let (ids, seen) = evidence.into_answer_state();
        assert_eq!(
            resolve_text(&ids, "See f1. Keep src/f1/x and f1.example.".into()),
            format!("See {id}. Keep src/f1/x and f1.example.")
        );
        assert_eq!(
            drop_unseen_ids(&seen, format!("{id}, bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")),
            format!("{id}, [unverified id]")
        );
        let text = "No citations here.".to_owned();
        let pointer = text.as_ptr();
        let text = drop_unseen_ids(&seen, resolve_text(&ids, text));
        assert_eq!(text.as_ptr(), pointer);
    }
    #[test]
    fn repeated_auxiliary_evidence_reuses_handles_and_changes_resurface() {
        let encoding = hs_core::tokens::Encoding::default();
        let mut evidence = Evidence::default();
        let mut data = JsonObject::from_iter([
            (
                "chunks".into(),
                json!({"chunk":{"chunk_text":"Detailed compiler evidence. ".repeat(300)}}),
            ),
            (
                "source_facts".into(),
                json!({"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa":{"id":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","text":"Fact source. ".repeat(200)}}),
            ),
        ]);
        let first = evidence.present(
            ToolOutput {
                data: data.clone(),
                ..ToolOutput::default()
            },
            &TimeZone::UTC,
            true,
        );
        let repeated = evidence.present(
            ToolOutput {
                data: data.clone(),
                ..ToolOutput::default()
            },
            &TimeZone::UTC,
            true,
        );
        let before = encoding.count(&Value::Object(first).to_string());
        let after = encoding.count(&Value::Object(repeated.clone()).to_string());
        println!("repeated auxiliary evidence: {before} -> {after} tokens");
        assert!(after * 10 < before);
        assert_eq!(repeated["already_shown"]["chunks"], json!(["c1"]));
        assert_eq!(repeated["already_shown"]["source_facts"], json!(["f1"]));
        data["chunks"]["chunk"]["chunk_text"] = json!("An updated chunk.");
        let changed = evidence.present(
            ToolOutput {
                data,
                ..ToolOutput::default()
            },
            &TimeZone::UTC,
            true,
        );
        assert_eq!(changed["chunks"]["c1"]["chunk_text"], "An updated chunk.");
    }

    #[test]
    fn terminal_registration_preserves_world_expansion_handles_and_missing_rows() {
        let world = Uuid::from_u128(8);
        let related = Uuid::from_u128(9);
        let missing = Uuid::from_u128(10);
        let output = ToolOutput {
            data: JsonObject::from_iter([(
                "results".into(),
                json!([
                    {"memory_id":world,"memory":{"id":world,"type":"world","source_fact_ids":[related],"chunk_id":"chunk"},"chunk":{"id":"chunk","text":"Compiler"}},
                    {"memory_id":missing,"error":"Memory not found"}
                ]),
            )]),
            ..Default::default()
        };
        let mut expected = Evidence::default();
        let mut actual = Evidence::default();
        expected.present(output.clone(), &TimeZone::UTC, true);
        actual.present_owned(
            output,
            EvidenceMode {
                zone: None,
                scan_ids: true,
            },
            None,
        );
        assert_eq!(actual.resolve("f1"), world.to_string());
        assert_eq!(actual.resolve("f2"), related.to_string());
        assert_eq!(actual.resolve("c1"), "chunk");
        assert!(actual.seen_uuids.contains(&missing));
        assert!(!actual.aliases.contains_key(&missing.to_string()));
        assert_same_answer_state(expected, actual);
    }
}
