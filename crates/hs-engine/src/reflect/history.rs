//! Pack complete evidence entries into bounded synthesis passes.
use hs_core::types::JsonObject;
use hs_core::{Error, Result, tokens::Encoding};
use hs_models::llm::Message;
use rig_core::message::{ImageMediaType, UserContent};
use serde_json::Value;
use std::{io::Write as _, ops::Range, sync::Arc};

use super::protocol::ToolName;

struct BlockRange {
    tool: ToolName,
    json: Range<usize>,
}

pub const MAX_KNOWLEDGE_PICTURES: usize = 8;
#[derive(Clone)]
pub(super) struct KnowledgePicture {
    pub label: String,
    pub jpeg: Arc<[u8]>,
}

/// A user turn and the byte ranges of its tool results. The same owned Rig
/// message backs reasoning history and fallback synthesis.
#[derive(Default)]
pub(super) struct TurnText {
    pub text: String,
    blocks: Vec<BlockRange>,
    pictures: Vec<KnowledgePicture>,
}

/// Serialize result JSON directly into the eventual user-message buffer.
#[derive(Default)]
pub(super) struct TurnBuilder {
    bytes: Vec<u8>,
    blocks: Vec<BlockRange>,
    pictures: Vec<KnowledgePicture>,
}

impl TurnBuilder {
    pub fn push_result(&mut self, tool: ToolName, result: &impl serde::Serialize) -> Result<()> {
        if !self.blocks.is_empty() {
            self.bytes.extend_from_slice(b"\n\n");
        }
        writeln!(self.bytes, "Result of `{tool}`:").map_err(anyhow::Error::from)?;
        let start = self.bytes.len();
        serde_json::to_writer(&mut self.bytes, result).map_err(anyhow::Error::from)?;
        self.blocks.push(BlockRange {
            tool,
            json: start..self.bytes.len(),
        });
        Ok(())
    }

    pub fn add_pictures(&mut self, pictures: Vec<KnowledgePicture>) {
        let remaining = MAX_KNOWLEDGE_PICTURES.saturating_sub(self.pictures.len());
        self.pictures.extend(pictures.into_iter().take(remaining));
    }

    pub fn finish(self) -> Result<TurnText> {
        Ok(TurnText {
            text: String::from_utf8(self.bytes).map_err(anyhow::Error::from)?,
            blocks: self.blocks,
            pictures: self.pictures,
        })
    }
}

impl TurnText {
    pub fn new(text: String) -> Self {
        Self {
            text,
            blocks: Vec::new(),
            pictures: Vec::new(),
        }
    }

    pub fn append(&mut self, other: Self) {
        let remaining = MAX_KNOWLEDGE_PICTURES.saturating_sub(self.pictures.len());
        self.pictures
            .extend(other.pictures.into_iter().take(remaining));
        let offset = self.text.len();
        self.text.push_str(&other.text);
        self.blocks
            .extend(other.blocks.into_iter().map(|block| BlockRange {
                tool: block.tool,
                json: block.json.start + offset..block.json.end + offset,
            }));
    }

    /// Conservatively account for each bounded image at 1024 context tokens.
    pub fn image_tokens(&self) -> usize {
        self.pictures.len() * 1024
    }

    /// Consume the text into the same message used by the Rig request and replay.
    pub fn into_message(self) -> (Arc<Message>, Vec<HistoryBlock>) {
        let message = if self.pictures.is_empty() {
            Message::user(self.text)
        } else {
            let mut content = vec![UserContent::text(self.text)];
            for picture in self.pictures {
                content.push(UserContent::text(picture.label));
                content.push(UserContent::image_raw(
                    picture.jpeg.to_vec(),
                    Some(ImageMediaType::JPEG),
                    None,
                ));
            }
            Message::from(content)
        };
        let message = Arc::new(message);
        let blocks = self
            .blocks
            .into_iter()
            .map(|block| HistoryBlock {
                tool: block.tool,
                message: message.clone(),
                json: block.json,
            })
            .collect();
        (message, blocks)
    }
}

#[derive(Clone)]
pub(super) struct HistoryBlock {
    tool: ToolName,
    message: Arc<Message>,
    json: Range<usize>,
}

impl HistoryBlock {
    fn json(&self) -> Result<&str> {
        let Message::User { content } = self.message.as_ref() else {
            return Err(anyhow::anyhow!("Reflect history block must be a user message").into());
        };
        content
            .first()
            .and_then(|content| content.as_text())
            .and_then(|text| text.get(self.json.clone()))
            .ok_or_else(|| anyhow::anyhow!("Invalid reflect history range").into())
    }
}

/// Keep the serialized JSON range and tool name with the rendered evidence so
/// a retry can reuse it without recovering structure from Markdown fences.
#[derive(Debug, PartialEq, Eq)]
enum MapContent {
    Evidence {
        tool: ToolName,
        rendered: String,
        json: Range<usize>,
    },
    Claim(String),
}

impl MapContent {
    fn evidence(tool: ToolName, json: &str) -> Self {
        Self::with_json(tool, json.len(), |out| out.push_str(json))
    }

    fn with_json(tool: ToolName, capacity: usize, write: impl FnOnce(&mut String)) -> Self {
        let mut rendered = format!("\n### From {tool}:\n```json\n");
        rendered.reserve(capacity.saturating_add(4));
        let start = rendered.len();
        write(&mut rendered);
        let end = rendered.len();
        rendered.push_str("\n```");
        Self::Evidence {
            tool,
            rendered,
            json: start..end,
        }
    }

    fn evidence_json(&self) -> Result<&str> {
        match self {
            Self::Evidence { rendered, json, .. } => rendered
                .get(json.clone())
                .ok_or_else(|| anyhow::anyhow!("Invalid packed reflect range").into()),
            Self::Claim(_) => Err(anyhow::anyhow!("Claim has no evidence JSON").into()),
        }
    }

    pub fn text(&self) -> &str {
        match self {
            Self::Evidence { rendered, .. } => rendered,
            Self::Claim(text) => text,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct MapEntry {
    content: MapContent,
    tokens: usize,
}

impl MapEntry {
    pub fn text(&self) -> &str {
        self.content.text()
    }
}

#[derive(Debug, PartialEq, Eq, Default)]
pub(super) struct PackedGroup {
    pub entries: Vec<MapEntry>,
    pub tokens: usize,
}

impl PackedGroup {
    fn bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|item| item.text().len())
            .fold(0, usize::saturating_add)
    }
}

/// Split oversized results at complete evidence entries.
pub(super) fn split(
    blocks: &[HistoryBlock],
    encoding: Encoding,
    budget: usize,
) -> Result<Vec<PackedGroup>> {
    let mut packer = Packer::new(encoding, budget);
    for block in blocks {
        packer.block(block.tool, block.json()?)?;
    }
    Ok(packer.finish())
}

fn repack(group: PackedGroup, encoding: Encoding, budget: usize) -> Result<Vec<PackedGroup>> {
    let mut packer = Packer::new(encoding, budget);
    for block in group.entries {
        if block.tokens <= budget {
            packer.append(block.content, block.tokens);
            continue;
        }
        match block.content {
            MapContent::Evidence {
                tool,
                rendered,
                json,
            } => {
                let text = rendered
                    .get(json)
                    .ok_or_else(|| anyhow::anyhow!("Invalid packed reflect range"))?;
                packer.split_block(tool, text)?;
            }
            MapContent::Claim(text) => packer.split_claim(&text)?,
        }
    }
    Ok(packer.finish())
}

/// Move complete claims into groups, splitting only oversized lines.
pub(super) fn pack_claims(
    claims: Vec<String>,
    encoding: Encoding,
    budget: usize,
) -> Result<Vec<PackedGroup>> {
    let mut packer = Packer::new(encoding, budget);
    for claim in claims {
        packer.claim(claim)?;
    }
    Ok(packer.finish())
}

pub(super) async fn pack_claims_bounded(
    claims: Vec<String>,
    encoding: Encoding,
    budget: usize,
    slots: &Arc<tokio::sync::Semaphore>,
) -> Result<Vec<PackedGroup>> {
    let bytes = claims
        .iter()
        .map(String::len)
        .fold(0, usize::saturating_add);
    hs_core::cpu::bounded_cpu_if_large(slots, bytes, move || pack_claims(claims, encoding, budget))
        .await?
}

pub(super) async fn repack_bounded(
    group: PackedGroup,
    encoding: Encoding,
    budget: usize,
    slots: &Arc<tokio::sync::Semaphore>,
) -> Result<Vec<PackedGroup>> {
    hs_core::cpu::bounded_cpu_if_large(slots, group.bytes(), move || {
        repack(group, encoding, budget)
    })
    .await?
}

/// Tokenize and serialize large histories on the shared bounded CPU workers.
pub(super) async fn split_bounded(
    blocks: &[HistoryBlock],
    encoding: Encoding,
    budget: usize,
    slots: &Arc<tokio::sync::Semaphore>,
) -> Result<Vec<PackedGroup>> {
    let bytes = blocks
        .iter()
        .map(|block| block.json.len())
        .fold(0usize, usize::saturating_add);
    if bytes <= crate::engine::CPU_WORK_BYTES {
        return split(blocks, encoding, budget);
    }
    let blocks = blocks.to_vec();
    crate::engine::bounded_cpu(slots, move || split(&blocks, encoding, budget)).await?
}

fn serialize(value: &impl serde::Serialize) -> Result<String> {
    serde_json::to_string(value).map_err(|err| anyhow::Error::from(err).into())
}

struct Packer {
    encoding: Encoding,
    budget: usize,
    groups: Vec<PackedGroup>,
    current: PackedGroup,
    #[cfg(test)]
    materialized_collections: bool,
    #[cfg(test)]
    collection_peak_bytes: usize,
}

impl Packer {
    fn new(encoding: Encoding, budget: usize) -> Self {
        Self {
            encoding,
            budget,
            groups: Vec::new(),
            current: PackedGroup::default(),
            #[cfg(test)]
            materialized_collections: false,
            #[cfg(test)]
            collection_peak_bytes: 0,
        }
    }

    fn finish(mut self) -> Vec<PackedGroup> {
        if !self.current.entries.is_empty() {
            self.groups.push(self.current);
        }
        self.groups
    }

    fn block(&mut self, tool: ToolName, json: &str) -> Result<()> {
        let rendered = MapContent::evidence(tool, json);
        if let Some(cost) = self.encoding.count_at_most(rendered.text(), self.budget) {
            self.append(rendered, cost);
            return Ok(());
        }
        // Release the failed rendering before splitting the materialized object.
        drop(rendered);
        self.split_block(tool, json)
    }

    fn split_block(&mut self, tool: ToolName, json: &str) -> Result<()> {
        let output: JsonObject = serde_json::from_str(json).map_err(anyhow::Error::from)?;
        let serialized_query = output.get("query").map(serialize).transpose()?;
        let query = serialized_query.as_deref();
        for (key, value) in &output {
            if key == "query" {
                continue;
            }
            match value {
                Value::Array(items) if !items.is_empty() => {
                    self.collection(tool, key, query, ('[', ']'), items.iter().map(serialize))?;
                }
                Value::Object(items) if !items.is_empty() => {
                    let entries = items
                        .iter()
                        .map(|(id, item)| Ok(format!("{}:{}", serialize(id)?, serialize(item)?)));
                    self.collection(tool, key, query, ('{', '}'), entries)?;
                }
                _ => {
                    let mut partial = JsonObject::from_iter([(key.clone(), value.clone())]);
                    if let Some(query) = output.get("query") {
                        partial.insert("query".into(), query.clone());
                    }
                    self.fit(tool, MapContent::evidence(tool, &serialize(&partial)?))?;
                }
            }
        }
        if output.len() == usize::from(query.is_some()) {
            self.fit_oversized(tool, json)?;
        }
        Ok(())
    }

    fn append(&mut self, rendered: MapContent, cost: usize) {
        if !self.current.entries.is_empty()
            && cost > self.budget.saturating_sub(self.current.tokens)
        {
            self.groups.push(std::mem::take(&mut self.current));
        }
        self.current.entries.push(MapEntry {
            content: rendered,
            tokens: cost,
        });
        self.current.tokens = self.current.tokens.saturating_add(cost);
    }

    fn claim(&mut self, claim: String) -> Result<()> {
        if let Some(cost) = self.encoding.count_at_most(&claim, self.budget) {
            self.append(MapContent::Claim(claim), cost);
            return Ok(());
        }
        self.split_claim(&claim)
    }

    fn split_claim(&mut self, claim: &str) -> Result<()> {
        for mut line in claim.split_inclusive('\n') {
            while !line.is_empty() {
                let (part, cost) = self.encoding.truncate_and_count(line, self.budget);
                if part.is_empty() {
                    return Err(Error::BadRequest(
                        "Reflect context is too small for claim reduction".into(),
                    ));
                }
                self.append(MapContent::Claim(part.to_owned()), cost);
                line = &line[part.len()..];
            }
        }
        Ok(())
    }

    fn collection(
        &mut self,
        tool: ToolName,
        key: &str,
        query: Option<&str>,
        delimiters: (char, char),
        entries: impl Iterator<Item = Result<String>>,
    ) -> Result<()> {
        let (open, close) = delimiters;
        let prefix = format!("{{{}:{open}", serialize(&key)?);
        let suffix = query.map_or_else(
            || format!("{close}}}"),
            |query| format!("{close},\"query\":{query}}}"),
        );
        let framing = self
            .encoding
            .count(MapContent::evidence(tool, &format!("{prefix}{suffix}")).text());
        #[cfg(test)]
        if self.materialized_collections {
            let entries = entries.collect::<Result<Vec<_>>>()?;
            self.collection_peak_bytes = self
                .collection_peak_bytes
                .max(entries.iter().map(String::capacity).sum());
            return self.materialized_collection(tool, &prefix, &suffix, framing, &entries);
        }

        let mut pending = Vec::new();
        let mut estimate = framing;
        #[cfg(test)]
        let mut pending_bytes = 0usize;
        for entry in entries {
            let entry = entry?;
            let cost = self
                .encoding
                .count_at_most(&entry, self.budget)
                .unwrap_or(self.budget)
                .saturating_add(1);
            #[cfg(test)]
            {
                self.collection_peak_bytes = self
                    .collection_peak_bytes
                    .max(pending_bytes.saturating_add(entry.capacity()));
            }
            if !pending.is_empty() && estimate.saturating_add(cost) > self.budget {
                self.emit(tool, &prefix, &suffix, &pending)?;
                pending.clear();
                estimate = framing;
                #[cfg(test)]
                {
                    pending_bytes = 0;
                }
            }
            estimate = estimate.saturating_add(cost);
            #[cfg(test)]
            {
                pending_bytes = pending_bytes.saturating_add(entry.capacity());
            }
            pending.push(entry);
        }
        if !pending.is_empty() {
            self.emit(tool, &prefix, &suffix, &pending)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn materialized_collection(
        &mut self,
        tool: ToolName,
        prefix: &str,
        suffix: &str,
        framing: usize,
        entries: &[String],
    ) -> Result<()> {
        let mut start = 0;
        let mut estimate = framing;
        for (i, entry) in entries.iter().enumerate() {
            let cost = self
                .encoding
                .count_at_most(entry, self.budget)
                .unwrap_or(self.budget)
                .saturating_add(1);
            if i > start && estimate.saturating_add(cost) > self.budget {
                self.emit(tool, prefix, suffix, &entries[start..i])?;
                start = i;
                estimate = framing;
            }
            estimate = estimate.saturating_add(cost);
        }
        self.emit(tool, prefix, suffix, &entries[start..])
    }

    // BPE token counts across JSON separators are not additive. Verify the
    // rendered group; bisect only if the independent-entry estimate undershot.
    fn emit(
        &mut self,
        tool: ToolName,
        prefix: &str,
        suffix: &str,
        entries: &[String],
    ) -> Result<()> {
        let capacity = entries
            .iter()
            .map(|entry| entry.len().saturating_add(1))
            .fold(
                prefix.len().saturating_add(suffix.len()),
                usize::saturating_add,
            );
        let rendered = MapContent::with_json(tool, capacity, |out| {
            out.push_str(prefix);
            for (i, entry) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(entry);
            }
            out.push_str(suffix);
        });
        if let Some(cost) = self.encoding.count_at_most(rendered.text(), self.budget) {
            self.append(rendered, cost);
        } else if entries.len() > 1 {
            let (left, right) = entries.split_at(entries.len() / 2);
            self.emit(tool, prefix, suffix, left)?;
            self.emit(tool, prefix, suffix, right)?;
        } else {
            self.fit_oversized(tool, rendered.evidence_json()?)?;
        }
        Ok(())
    }

    fn fit(&mut self, tool: ToolName, rendered: MapContent) -> Result<()> {
        if let Some(cost) = self.encoding.count_at_most(rendered.text(), self.budget) {
            self.append(rendered, cost);
            return Ok(());
        }
        self.fit_oversized(tool, rendered.evidence_json()?)
    }

    fn fit_oversized(&mut self, tool: ToolName, json: &str) -> Result<()> {
        let mut allowance = self.budget;
        loop {
            let text = self.encoding.truncate(json, allowance);
            let cut = serde_json::json!({"truncated":true,"content":text});
            let rendered = MapContent::evidence(tool, &serialize(&cut)?);
            if let Some(cost) = self.encoding.count_at_most(rendered.text(), self.budget) {
                self.append(rendered, cost);
                return Ok(());
            }
            if allowance == 0 {
                return Err(Error::BadRequest(
                    "Reflect context is too small for evidence framing".into(),
                ));
            }
            allowance = allowance.saturating_mul(3) / 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn streamed_collections_match_materialized_groups() {
        let output = json!({"query":"compiler \"UTF-8\"","memories":[{"text":"Compiler evidence 中華. ".repeat(120)},{"text":"other"},{"text": "escaped \\ evidence".repeat(30)}],"chunks":{"c1":{"text":"source ".repeat(70)},"c2":{"text":"short"}},"empty":[]});
        let json = output.to_string();
        for encoding in [Encoding::O200kBase, Encoding::Cl100kBase] {
            for budget in [60, 200, 1000] {
                let mut baseline = Packer::new(encoding, budget);
                baseline.materialized_collections = true;
                baseline.block(ToolName::Recall, &json).unwrap();
                let mut streaming = Packer::new(encoding, budget);
                streaming.block(ToolName::Recall, &json).unwrap();
                assert_eq!(baseline.finish(), streaming.finish());
            }
        }
    }

    #[test]
    #[ignore = "release-mode history packing and staged allocation benchmark"]
    fn benchmark_streaming_history() {
        use std::time::Instant;
        let output = json!({"query":"compiler \"UTF-8\"","memories":(0..100).map(|i|json!({"id":i,"text":"Evidence about compiler 中華. ".repeat(1100),"date":null,"score":1.025})).collect::<Vec<_>>(),"chunks":{"c1":{"text":"chunk ".repeat(600)},"escaped\"key":{"text":"chunk two"}},"empty":[],"status":true});
        let json = output.to_string();
        let mut times = [Vec::new(), Vec::new()];
        let mut peak = [0, 0];
        for trial in 0..7 {
            let mut groups = [None, None];
            for index in [trial % 2, 1 - trial % 2] {
                let mut packer = Packer::new(Encoding::default(), 4000);
                packer.materialized_collections = index == 0;
                let start = Instant::now();
                packer.block(ToolName::Recall, &json).unwrap();
                times[index].push(start.elapsed());
                peak[index] = peak[index].max(packer.collection_peak_bytes);
                groups[index] = Some(packer.finish());
            }
            assert_eq!(groups[0], groups[1]);
        }
        for runs in &mut times {
            runs.sort_unstable();
        }
        println!(
            "{} bytes history: median {:?} -> {:?}; peak serialized entry staging {} -> {} bytes",
            json.len(),
            times[0][3],
            times[1][3],
            peak[0],
            peak[1]
        );
    }

    #[test]
    fn claim_packing_preserves_complete_text_at_token_boundaries() {
        let encoding = Encoding::default();
        let claims = [
            "[first] Confirmed deployment.\n".repeat(6),
            "[second] 中華 evidence and provenance. ".repeat(30),
            "[third] Conflicting deployment.\n".into(),
        ];
        let groups = pack_claims(claims.to_vec(), encoding, 20).unwrap();
        assert!(groups.len() > 1);
        assert!(groups.iter().all(|group| {
            group
                .entries
                .iter()
                .map(|part| encoding.count(part.text()))
                .sum::<usize>()
                == group.tokens
                && group.tokens <= 20
        }));
        assert_eq!(
            groups
                .iter()
                .flat_map(|group| &group.entries)
                .map(MapEntry::text)
                .collect::<String>(),
            claims.concat()
        );
        assert!(pack_claims(vec!["🌈".into()], encoding, 0).is_err());
    }

    #[tokio::test]
    async fn large_claims_and_retries_match_inline_groups_and_keep_text() {
        let encoding = Encoding::default();
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let claims = vec![
            "[f1] 中華 evidence. ".repeat(17000),
            "[f2] Other evidence.".into(),
        ];
        let expected = pack_claims(claims.clone(), encoding, 4000).unwrap();
        let actual = pack_claims_bounded(claims.clone(), encoding, 4000, &slots)
            .await
            .unwrap();
        assert_eq!(actual, expected);
        let large = pack_claims(claims.clone(), encoding, 200_000)
            .unwrap()
            .pop()
            .unwrap();
        assert!(large.bytes() > crate::engine::CPU_WORK_BYTES);
        let repacked = repack_bounded(large, encoding, 4000, &slots).await.unwrap();
        assert_eq!(repacked, expected);
        assert_eq!(
            repacked
                .iter()
                .flat_map(|group| &group.entries)
                .map(MapEntry::text)
                .collect::<String>(),
            claims.concat()
        );
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn large_history_worker_matches_inline_and_keeps_timer_responsive() {
        use std::time::{Duration, Instant};
        let data = json!({"memories": (1..=100).map(|i| json!({"id":i, "text":"Compiler evidence and provenance. 中華 ".repeat(350)})).collect::<Vec<_>>()});
        let mut builder = TurnBuilder::default();
        builder.push_result(ToolName::Recall, &data).unwrap();
        let (_, blocks) = builder.finish().unwrap().into_message();
        let encoding = Encoding::default();
        let timer = || {
            tokio::spawn(async {
                let start = Instant::now();
                tokio::time::sleep(Duration::from_millis(2)).await;
                start.elapsed()
            })
        };
        let ping = timer();
        tokio::task::yield_now().await;
        let expected = split(&blocks, encoding, 4000).unwrap();
        let inline_delay = ping.await.unwrap();
        let ping = timer();
        tokio::task::yield_now().await;
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let actual = split_bounded(&blocks, encoding, 4000, &slots)
            .await
            .unwrap();
        let worker_delay = ping.await.unwrap();
        println!("history packing timer delay: inline {inline_delay:?}, worker {worker_delay:?}");
        assert_eq!(actual, expected);
        assert_eq!(slots.available_permits(), 1);
    }

    #[test]
    fn tool_ranges_share_replayed_text_and_preserve_pending_results() {
        let output = json!({"results":[{"text":"Compiler evidence 中華. ".repeat(5000)}]});
        let evidence = output.to_string();
        let mut builder = TurnBuilder::default();
        builder.push_result(ToolName::Recall, &output).unwrap();
        builder
            .push_result(ToolName::SearchObservations, &output)
            .unwrap();
        let mut turn = builder.finish().unwrap();
        turn.text.push_str("\nCorrective instruction.");
        let mut pending = TurnBuilder::default();
        pending.push_result(ToolName::Expand, &output).unwrap();
        turn.append(pending.finish().unwrap());
        turn.text.push_str("\n\nChoose a function.");
        let old_payload_bytes = turn.text.len() + 3 * evidence.len();
        let new_payload_bytes = turn.text.len();
        let (message, blocks) = turn.into_message();
        assert_eq!(blocks.len(), 3);
        for block in &blocks {
            assert!(Arc::ptr_eq(&message, &block.message));
            assert_eq!(block.json().unwrap(), evidence);
        }
        assert_eq!(
            blocks.iter().map(|block| block.tool).collect::<Vec<_>>(),
            [
                ToolName::Recall,
                ToolName::SearchObservations,
                ToolName::Expand
            ]
        );
        println!(
            "retained conversation/evidence payload: {old_payload_bytes} -> {new_payload_bytes} bytes"
        );
        assert!(new_payload_bytes * 100 < old_payload_bytes * 51);
    }

    #[test]
    fn oversize_history_preserves_items_and_large_siblings() {
        let output = json!({"query":"test", "memories": (0..20).map(|i| json!({"id":format!("f{i}"),"text":"Evidence about a system with both facts and observations."})).collect::<Vec<_>>(),
            "chunks":{"c1":{"chunk_text":"long evidence ".repeat(100)},"c2":{"chunk_text":"second chunk"}}});
        let mut turn = TurnBuilder::default();
        turn.push_result(ToolName::Recall, &output).unwrap();
        let (_, blocks) = turn.finish().unwrap().into_message();
        let encoding = Encoding::default();
        let groups = split(&blocks, encoding, 180).unwrap();
        assert!(groups.len() > 1);
        assert!(groups.iter().all(|group| {
            group
                .entries
                .iter()
                .map(|s| encoding.count(s.text()))
                .sum::<usize>()
                == group.tokens
                && group.tokens <= 180
        }));
        let outputs = groups
            .into_iter()
            .flat_map(|group| group.entries)
            .map(|entry| {
                let (_, body) = entry.text().split_once("```json\n").unwrap();
                serde_json::from_str::<Value>(body.strip_suffix("\n```").unwrap()).unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            outputs
                .iter()
                .filter_map(|item| item.get("memories"))
                .map(|items| items.as_array().unwrap().len())
                .sum::<usize>(),
            20
        );
        assert!(outputs.iter().any(|item| {
            item["memories"]
                .as_array()
                .is_some_and(|items| items.len() > 1)
        }));
        assert!(outputs.iter().any(|item| item["truncated"] == true));
        assert!(
            outputs
                .iter()
                .any(|item| item["chunks"]["c2"]["chunk_text"] == "second chunk")
        );
    }
}
