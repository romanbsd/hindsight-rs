//! Lossless Markdown blocks with the reference's stable v2 section and block IDs.
use hs_core::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha1::{Digest, Sha1};
use std::{
    collections::{HashMap, HashSet},
    sync::LazyLock,
};

static HEADING: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(#{1,6})\s+(.*\S)\s*$").expect("static heading expression"));
static FENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(```+|~~~+)").expect("static fence expression"));
static SLUG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^a-z0-9]+").expect("static slug expression"));
static LINE_BREAK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\r\n|[\n\r\x0b\x0c\x1c-\x1e\x85\u{2028}\u{2029}]")
        .expect("static line break expression")
});

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Block {
    pub id: String,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Section {
    pub id: String,
    #[serde(default)]
    pub heading: String,
    #[serde(default = "default_level")]
    pub level: u8,
    #[serde(default)]
    pub blocks: Vec<Block>,
}

const fn default_level() -> u8 {
    2
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Document {
    pub version: u8,
    #[serde(default)]
    pub sections: Vec<Section>,
}

impl Default for Document {
    fn default() -> Self {
        Self {
            version: 2,
            sections: Vec::new(),
        }
    }
}

impl Document {
    pub fn from_stored(stored: Option<&Value>, markdown: &str) -> Self {
        if let Some(value) = stored
            && let Ok(doc) = Self::deserialize(value)
            && doc.version == 2
            && doc.sections.iter().all(|s| (1..=6).contains(&s.level))
        {
            return doc;
        }
        Self::split(markdown)
    }

    pub fn split(markdown: &str) -> Self {
        let mut sections = Vec::new();
        let mut section_ids = IdAllocator::default();
        let mut block_ids = IdAllocator::default();
        let mut current: Option<Section> = None;
        let mut lines = Vec::new();
        let mut fence = None;
        for line in LINE_BREAK.split(markdown) {
            let marker = toggle_fence(line, &mut fence);
            if !marker && fence.is_none() {
                if let Some(heading) = HEADING.captures(line) {
                    if let Some(mut section) = current.take() {
                        push_block(&mut lines, &mut block_ids, &mut section.blocks);
                        sections.push(section);
                    }
                    let name = heading[2].trim().to_owned();
                    current = Some(Section {
                        id: section_ids.allocate(&slug(&name)),
                        heading: name,
                        level: u8::try_from(heading[1].len()).unwrap_or(2),
                        blocks: Vec::new(),
                    });
                    continue;
                }
                if line.trim().is_empty() {
                    if let Some(section) = &mut current {
                        push_block(&mut lines, &mut block_ids, &mut section.blocks);
                    }
                    continue;
                }
            }
            if current.is_none() {
                current = Some(Section {
                    id: section_ids.allocate("preamble"),
                    heading: String::new(),
                    level: 2,
                    blocks: Vec::new(),
                });
            }
            lines.push(line);
        }
        if let Some(mut section) = current {
            push_block(&mut lines, &mut block_ids, &mut section.blocks);
            sections.push(section);
        }
        Self {
            version: 2,
            sections,
        }
    }

    #[cfg(test)]
    fn split_legacy(markdown: &str) -> Self {
        let mut sections = Vec::new();
        let mut section_ids = IdAllocator::default();
        let mut block_ids = IdAllocator::default();
        let mut current = None;
        let mut pending = Vec::new();
        let mut fence = None;
        for line in LINE_BREAK.split(markdown) {
            if toggle_fence(line, &mut fence) {
                pending.push(line);
                continue;
            }
            let heading = if fence.is_none() {
                HEADING.captures(line)
            } else {
                None
            };
            if let Some(heading) = heading {
                close_section(
                    current.take(),
                    &mut pending,
                    &mut section_ids,
                    &mut block_ids,
                    &mut sections,
                );
                let name = heading[2].trim().to_owned();
                let id = section_ids.allocate(&slug(&name));
                current = Some(Section {
                    id,
                    heading: name,
                    level: u8::try_from(heading[1].len()).unwrap_or(2),
                    blocks: Vec::new(),
                });
            } else {
                pending.push(line);
            }
        }
        close_section(
            current,
            &mut pending,
            &mut section_ids,
            &mut block_ids,
            &mut sections,
        );
        Self {
            version: 2,
            sections,
        }
    }

    pub fn render(&self) -> String {
        let mut markdown = String::new();
        let mut append = |text: &str| {
            if !markdown.is_empty() {
                markdown.push_str("\n\n");
            }
            markdown.push_str(text);
        };
        for section in &self.sections {
            let heading = section.heading.trim();
            if !heading.is_empty() {
                append(&format!(
                    "{} {heading}",
                    "#".repeat(usize::from(section.level))
                ));
            }
            for block in &section.blocks {
                if !block.text.trim().is_empty() {
                    append(&block.text);
                }
            }
        }
        if !markdown.is_empty() {
            markdown.push('\n');
        }
        markdown
    }

    pub fn block_ids(&self) -> IdAllocator {
        IdAllocator::from_ids(
            self.sections
                .iter()
                .flat_map(|s| s.blocks.iter().map(|b| b.id.clone())),
        )
    }
    pub fn section_ids(&self) -> IdAllocator {
        IdAllocator::from_ids(self.sections.iter().map(|s| s.id.clone()))
    }

    pub fn promote_headings(&mut self, reserved: &mut IdAllocator) {
        if !self
            .sections
            .iter()
            .flat_map(|s| &s.blocks)
            .any(|b| b.text.lines().any(|line| HEADING.is_match(line)))
        {
            return;
        }
        let mut section_ids = self.section_ids();
        let mut sections = Vec::new();
        for mut section in std::mem::take(&mut self.sections) {
            let blocks = std::mem::take(&mut section.blocks);
            for block in blocks {
                if !block.text.lines().any(|line| HEADING.is_match(line)) {
                    section.blocks.push(block);
                    continue;
                }
                let parsed = Self::split(&block.text);
                if parsed.sections.iter().all(|s| s.heading.is_empty()) {
                    section.blocks.push(block);
                    continue;
                }
                for part in parsed.sections {
                    if !part.heading.is_empty() {
                        sections.push(section);
                        let id = section_ids.allocate(&part.id);
                        section = Section {
                            id,
                            heading: part.heading,
                            level: part.level,
                            blocks: Vec::new(),
                        };
                    }
                    for piece in part.blocks {
                        section.blocks.push(new_block(&piece.text, reserved));
                    }
                }
            }
            sections.push(section);
        }
        self.sections = sections;
    }
}

#[cfg(test)]
fn close_section(
    current: Option<Section>,
    pending: &mut Vec<&str>,
    section_ids: &mut IdAllocator,
    block_ids: &mut IdAllocator,
    sections: &mut Vec<Section>,
) {
    let mut section = if let Some(section) = current {
        section
    } else if pending.iter().any(|line| !line.trim().is_empty()) {
        let id = section_ids.allocate("preamble");
        Section {
            id,
            heading: String::new(),
            level: 2,
            blocks: Vec::new(),
        }
    } else {
        pending.clear();
        return;
    };
    let mut lines = Vec::new();
    let mut fence = None;
    for line in pending.drain(..) {
        if !toggle_fence(line, &mut fence) && fence.is_none() && line.trim().is_empty() {
            push_block(&mut lines, block_ids, &mut section.blocks);
        } else {
            lines.push(line);
        }
    }
    push_block(&mut lines, block_ids, &mut section.blocks);
    sections.push(section);
}

fn push_block(lines: &mut Vec<&str>, ids: &mut IdAllocator, blocks: &mut Vec<Block>) {
    if lines.iter().any(|line| !line.trim().is_empty()) {
        blocks.push(new_block(&lines.join("\n"), ids));
    }
    lines.clear();
}

fn toggle_fence(line: &str, fence: &mut Option<u8>) -> bool {
    if let Some(marker) = FENCE.captures(line) {
        let marker = marker[1].as_bytes()[0]; // The regex guarantees an ASCII fence marker.
        if fence.is_none() {
            *fence = Some(marker);
        } else if *fence == Some(marker) {
            *fence = None;
        }
        true
    } else {
        false
    }
}

pub(super) fn normalize(text: &str) -> String {
    let mut start = 0;
    for line in text.split_inclusive('\n') {
        if !line.trim().is_empty() {
            break;
        }
        start += line.len();
    }
    if start == text.len() {
        return String::new();
    }
    let mut end = text.len();
    for line in text[start..].rsplit('\n') {
        if !line.trim().is_empty() {
            break;
        }
        end -= line.len() + 1;
    }
    text[start..end].to_owned()
}

pub(super) fn slug(heading: &str) -> String {
    let value = SLUG
        .replace_all(&heading.trim().to_lowercase(), "-")
        .trim_matches('-')
        .to_owned();
    if value.is_empty() {
        "section".into()
    } else {
        value
    }
}

/// Reserve IDs across a document edit. Repeated identical blocks and headings
/// advance a suffix cursor instead of rescanning all previous collisions.
#[derive(Default)]
pub(super) struct IdAllocator {
    ids: HashSet<String>,
    next: HashMap<String, usize>,
}
impl IdAllocator {
    fn from_ids(ids: impl IntoIterator<Item = String>) -> Self {
        Self {
            ids: ids.into_iter().collect(),
            next: HashMap::new(),
        }
    }
    pub fn allocate(&mut self, base: &str) -> String {
        if !self.ids.contains(base) {
            let id = base.to_owned();
            self.ids.insert(id.clone());
            return id;
        }
        let suffix = self.next.entry(base.to_owned()).or_insert(2);
        loop {
            let candidate = format!("{base}-{suffix}");
            *suffix += 1;
            if self.ids.insert(candidate.clone()) {
                return candidate;
            }
        }
    }
    pub fn remove(&mut self, id: &str) {
        if self.ids.remove(id) {
            self.next.clear();
        } // Deletions may reopen an earlier suffix.
    }
}

pub(super) fn new_block(text: &str, ids: &mut IdAllocator) -> Block {
    let text = normalize(text);
    // SHA-1 is used solely for reference-compatible deterministic block identifiers.
    let digest = Sha1::digest(text.as_bytes());
    let id = ids.allocate(&format!(
        "b{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    ));
    Block { id, text }
}

pub(super) fn canonical_document(markdown: &str) -> Result<(String, Value)> {
    let doc = Document::split(markdown);
    Ok((
        doc.render(),
        serde_json::to_value(doc).map_err(anyhow::Error::from)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_markdown_matches_legacy_document() {
        let samples = [
            "",
            "\n \t\n",
            "intro\r\n\r\n## Head\nbody\n\nbody\n## Head\n",
            "  ```rust\n# hidden\n\n~~~\n```\n# shown\n",
            "## preamble\ntext\x0btext\u{2028}# title\rtext\n",
            "\n~~~~\n# unclosed\n\nbody\n",
            "# title\n\n# title\n# title\n",
        ];
        for sample in samples {
            assert_eq!(
                Document::split(sample),
                Document::split_legacy(sample),
                "{sample:?}"
            );
        }
    }

    #[test]
    #[ignore = "paired release-mode Markdown parsing benchmark"]
    fn benchmark_single_pass_markdown() {
        use std::fmt::Write as _;
        use std::{hint::black_box, time::Instant};
        let mut markdown = String::new();
        for n in 0..600 {
            write!(markdown,"## Section {n}\r\n\r\nContext café 中文 🌍\n\n~~~rust\n# inside fence\n\ncode\n~~~\n\n- Item {n}\n").unwrap();
        }
        let expected = Document::split_legacy(&markdown);
        assert_eq!(Document::split(&markdown), expected);
        for _ in 0..3 {
            let start = Instant::now();
            for _ in 0..20 {
                black_box(Document::split_legacy(black_box(&markdown)));
            }
            let previous = start.elapsed();
            let start = Instant::now();
            for _ in 0..20 {
                black_box(Document::split(black_box(&markdown)));
            }
            eprintln!(
                "600 sections, 20 parses: {previous:?} vs {:?}",
                start.elapsed()
            );
        }
    }

    #[test]
    fn cached_suffixes_reuse_first_gap_after_removal() {
        let mut ids = IdAllocator::from_ids(["topic".into(), "topic-3".into()]);
        assert_eq!(ids.allocate("topic"), "topic-2");
        assert_eq!(ids.allocate("topic"), "topic-4");
        ids.remove("topic-3");
        assert_eq!(ids.allocate("topic"), "topic-3");
        assert_eq!(ids.allocate("topic"), "topic-5");
    }
    #[test]
    #[ignore = "paired release-mode duplicate ID allocation benchmark"]
    fn benchmark_duplicate_document_ids() {
        use std::time::Instant;
        let start = Instant::now();
        let mut old = HashSet::new();
        let expected = (0..3000)
            .map(|_| {
                let id = if old.contains("topic") {
                    (2..=old.len() + 2)
                        .map(|n| format!("topic-{n}"))
                        .find(|id| !old.contains(id))
                        .unwrap()
                } else {
                    "topic".to_owned()
                };
                old.insert(id.clone());
                id
            })
            .collect::<Vec<_>>();
        let scanning = start.elapsed();
        let start = Instant::now();
        let mut ids = IdAllocator::default();
        let actual = (0..3000).map(|_| ids.allocate("topic")).collect::<Vec<_>>();
        let cached = start.elapsed();
        assert_eq!(actual, expected);
        eprintln!("3000 duplicate IDs: scanning {scanning:?}, cached suffix {cached:?}");
    }

    #[test]
    fn markdown_round_trip_preserves_fences_tables_and_duplicate_ids() {
        let markdown = "Intro  \n\n## Topic\n\nSame\n\nSame\n\n```md\n\n# Inside fence\n```\n\n## Topic\n\n| A | B |\n|---|---|\n| 1 | 2 |\n";
        let doc = Document::split(markdown);
        assert_eq!(doc.render(), markdown);
        assert_eq!(
            doc.sections
                .iter()
                .map(|s| s.id.as_str())
                .collect::<Vec<_>>(),
            ["preamble", "topic", "topic-2"]
        );
        assert_eq!(doc.sections[1].blocks[0].id, "bb76aee97");
        assert_eq!(doc.sections[1].blocks[1].id, "bb76aee97-2");
        assert_eq!(Document::split(&doc.render()), doc);
        assert_eq!(
            Document::from_stored(Some(&serde_json::json!({"version":1})), markdown),
            doc
        );
    }
}
