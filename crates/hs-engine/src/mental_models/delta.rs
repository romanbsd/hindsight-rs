//! Validate a complete operation list before editing stable document IDs.
use super::document::{Document, IdAllocator, Section, new_block, normalize, slug};
use hs_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Operation {
    AppendBlock {
        section_id: String,
        text: String,
    },
    InsertBlock {
        section_id: String,
        #[serde(default)]
        after_block_id: Option<String>,
        text: String,
    },
    ReplaceBlock {
        section_id: String,
        block_id: String,
        text: String,
    },
    RemoveBlock {
        section_id: String,
        block_id: String,
    },
    AddSection {
        heading: String,
        #[serde(default = "default_level")]
        level: u8,
        #[serde(default)]
        blocks: Vec<String>,
        #[serde(default)]
        after_section_id: Option<String>,
        #[serde(default)]
        new_id: Option<String>,
    },
    RemoveSection {
        section_id: String,
    },
    ReplaceSectionBlocks {
        section_id: String,
        #[serde(default)]
        blocks: Vec<String>,
    },
    RenameSection {
        section_id: String,
        new_heading: String,
    },
}
const fn default_level() -> u8 {
    2
}

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Envelope {
    operations: Vec<Operation>,
}

pub(super) fn schema() -> Result<schemars::Schema> {
    static SCHEMA: std::sync::LazyLock<std::result::Result<schemars::Schema, String>> =
        std::sync::LazyLock::new(|| build_schema().map_err(|error| error.to_string()));
    SCHEMA
        .as_ref()
        .cloned()
        .map_err(|error| anyhow::anyhow!("{error}").into())
}

fn build_schema() -> Result<schemars::Schema> {
    fn provider_union(value: &mut Value) {
        match value {
            Value::Object(object) => {
                if let Some(union) = object.remove("oneOf") {
                    object.insert("anyOf".into(), union);
                }
                object.remove("discriminator");
                object.values_mut().for_each(provider_union);
            }
            Value::Array(items) => items.iter_mut().for_each(provider_union),
            _ => {}
        }
    }
    let mut value =
        serde_json::to_value(schemars::schema_for!(Envelope)).map_err(anyhow::Error::from)?;
    provider_union(&mut value);
    schemars::Schema::try_from(value).map_err(|error| anyhow::anyhow!(error).into())
}

pub(super) fn parse(text: &str) -> Result<Vec<Operation>> {
    if text.len() > 16 * 1024 * 1024 {
        return Err(invalid("delta response exceeds the parsing limit"));
    }
    let text = text.trim();
    // Native schema-shaped responses can deserialize their operations directly.
    // The legacy parser remains authoritative for fenced/malformed replies and
    // the older object-shaped block representation.
    let direct = if text.starts_with('[') {
        serde_json::from_str::<Vec<Operation>>(text)
    } else {
        serde_json::from_str::<Envelope>(text).map(|envelope| envelope.operations)
    };
    if let Ok(operations) = direct {
        return validate_operations(operations);
    }
    parse_legacy(text)
}
fn parse_legacy(text: &str) -> Result<Vec<Operation>> {
    let raw = serde_json::from_str::<Value>(text)
        .or_else(|_| {
            let start = text.find(['{', '[']).unwrap_or(text.len());
            let mut values =
                serde_json::Deserializer::from_str(&text[start..]).into_iter::<Value>();
            values
                .next()
                .unwrap_or_else(|| serde_json::from_str::<Value>(""))
        })
        .map_err(|e| invalid(&e.to_string()))?;
    let operations = match raw {
        Value::Array(items) => items,
        Value::Object(mut obj) if obj.len() == 1 => match obj.remove("operations") {
            Some(Value::Array(items)) => items,
            _ => return Err(invalid("expected an operations array")),
        },
        _ => {
            return Err(invalid(
                "expected an object containing only operations, or an operations array",
            ));
        }
    };
    let mut operations = operations;
    for value in &mut operations {
        if let Some(blocks) = value.get_mut("blocks").and_then(Value::as_array_mut) {
            for block in blocks {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    *block = Value::String(text.to_string());
                }
            }
        }
    }
    let operations: Vec<Operation> =
        serde_json::from_value(Value::Array(operations)).map_err(|e| invalid(&e.to_string()))?;
    validate_operations(operations)
}
fn validate_operations(operations: Vec<Operation>) -> Result<Vec<Operation>> {
    if operations
        .iter()
        .any(|op| matches!(op,Operation::AddSection{level,..} if !(1..=6).contains(level)))
    {
        return Err(invalid("section level must be 1 through 6"));
    }
    Ok(operations)
}

fn invalid(detail: &str) -> Error {
    Error::Upstream(format!("Invalid delta operations: {detail}"))
}

impl Operation {
    fn section(&self) -> Option<&str> {
        match self {
            Self::AppendBlock { section_id, .. }
            | Self::InsertBlock { section_id, .. }
            | Self::ReplaceBlock { section_id, .. }
            | Self::RemoveBlock { section_id, .. }
            | Self::RemoveSection { section_id }
            | Self::ReplaceSectionBlocks { section_id, .. }
            | Self::RenameSection { section_id, .. } => Some(section_id),
            Self::AddSection { .. } => None,
        }
    }
    pub fn adds_content(&self) -> bool {
        matches!(
            self,
            Self::AppendBlock { .. } | Self::InsertBlock { .. } | Self::AddSection { .. }
        )
    }
    fn summary(&self) -> Value {
        match self {
            Self::AppendBlock { section_id, .. } => {
                json!({"op":"append_block","section_id":section_id})
            }
            Self::InsertBlock {
                section_id,
                after_block_id,
                ..
            } => {
                json!({"op":"insert_block","section_id":section_id,"after_block_id":after_block_id})
            }
            Self::ReplaceBlock {
                section_id,
                block_id,
                ..
            } => json!({"op":"replace_block","section_id":section_id,"block_id":block_id}),
            Self::RemoveBlock {
                section_id,
                block_id,
            } => json!({"op":"remove_block","section_id":section_id,"block_id":block_id}),
            Self::AddSection {
                heading,
                level,
                after_section_id,
                new_id,
                ..
            } => {
                json!({"op":"add_section","heading":heading,"level":level,"after_section_id":after_section_id,"new_id":new_id})
            }
            Self::RemoveSection { section_id } => {
                json!({"op":"remove_section","section_id":section_id})
            }
            Self::ReplaceSectionBlocks { section_id, .. } => {
                json!({"op":"replace_section_blocks","section_id":section_id})
            }
            Self::RenameSection {
                section_id,
                new_heading,
            } => json!({"op":"rename_section","section_id":section_id,"new_heading":new_heading}),
        }
    }
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct DeltaOperations {
    pub applied: Vec<Value>,
    pub skipped: Vec<Value>,
}

pub(super) fn apply(doc: &mut Document, ops: &[Operation]) -> DeltaOperations {
    let mut result = DeltaOperations::default();
    let mut reserved = doc.block_ids();
    let mut section_ids = doc.section_ids();
    let mut added = HashMap::new();
    for op in ops {
        let mut entry = op.summary();
        match apply_one(
            doc,
            op,
            &mut reserved,
            &mut section_ids,
            &mut added,
            &mut entry,
        ) {
            Ok(()) => result.applied.push(entry),
            Err(reason) => {
                entry["reason"] = json!(reason);
                result.skipped.push(entry);
            }
        }
    }
    doc.promote_headings(&mut reserved);
    result
}

#[allow(clippy::too_many_lines)] // Keep the exhaustive operation dispatch and ID validation together.
fn apply_one(
    doc: &mut Document,
    op: &Operation,
    reserved: &mut IdAllocator,
    section_ids: &mut IdAllocator,
    added: &mut HashMap<String, String>,
    entry: &mut Value,
) -> std::result::Result<(), String> {
    if let Operation::AddSection {
        heading,
        level,
        blocks,
        after_section_id,
        new_id,
    } = op
    {
        let id = section_ids.allocate(&new_id.clone().unwrap_or_else(|| slug(heading)));
        let section = Section {
            id: id.clone(),
            heading: heading.clone(),
            level: *level,
            blocks: blocks
                .iter()
                .filter(|text| !text.trim().is_empty())
                .map(|text| new_block(text, reserved))
                .collect(),
        };
        if let Some(anchor) = after_section_id {
            let Some(anchor_index) = resolve_anchor(doc, anchor, added) else {
                section_ids.remove(&id);
                return Err(format!("unknown after_section_id: {anchor}"));
            };
            let mut index = anchor_index + 1;
            while index < doc.sections.len()
                && added.values().any(|value| value == &doc.sections[index].id)
            {
                index += 1;
            }
            doc.sections.insert(index, section);
        } else {
            doc.sections.push(section);
        }
        entry["assigned_id"] = json!(id);
        added.insert(heading.clone(), id.clone());
        if let Some(new_id) = new_id {
            added.insert(new_id.clone(), id);
        }
        return Ok(());
    }
    let section_id = op
        .section()
        .ok_or_else(|| "missing section_id".to_owned())?;
    let index = doc
        .sections
        .iter()
        .position(|s| s.id == section_id)
        .ok_or_else(|| format!("unknown section_id: {section_id}"))?;
    let block_position = |block_id: &str| {
        doc.sections[index]
            .blocks
            .iter()
            .position(|b| b.id == block_id)
            .ok_or_else(|| {
                doc.sections
                    .iter()
                    .find(|s| s.blocks.iter().any(|b| b.id == block_id))
                    .map_or_else(
                        || format!("unknown block_id: {block_id}"),
                        |owner| {
                            format!(
                                "block_id {block_id} belongs to section {}, not {section_id}",
                                owner.id
                            )
                        },
                    )
            })
    };
    match op {
        Operation::AppendBlock { text, .. } => {
            let section = &mut doc.sections[index];
            let pos = section.blocks.len();
            insert_block(section, pos, text, reserved, entry)?;
        }
        Operation::InsertBlock {
            after_block_id,
            text,
            ..
        } => {
            let pos = after_block_id
                .as_deref()
                .map(block_position)
                .transpose()?
                .map_or(0, |p| p + 1);
            insert_block(&mut doc.sections[index], pos, text, reserved, entry)?;
        }
        Operation::ReplaceBlock { block_id, text, .. } => {
            if text.trim().is_empty() {
                return Err("block text is empty".into());
            }
            let pos = block_position(block_id)?;
            doc.sections[index].blocks[pos].text = normalize(text);
        }
        Operation::RemoveBlock { block_id, .. } => {
            let pos = block_position(block_id)?;
            doc.sections[index].blocks.remove(pos);
        }
        Operation::RemoveSection { .. } => {
            let removed = doc.sections.remove(index);
            if !doc.sections.iter().any(|section| section.id == removed.id) {
                section_ids.remove(&removed.id);
            }
        }
        Operation::ReplaceSectionBlocks { blocks, .. } => {
            doc.sections[index].blocks = blocks
                .iter()
                .filter(|text| !text.trim().is_empty())
                .map(|text| new_block(text, reserved))
                .collect();
        }
        Operation::RenameSection { new_heading, .. } => {
            doc.sections[index].heading.clone_from(new_heading);
        }
        Operation::AddSection { .. } => unreachable!("handled above"),
    }
    Ok(())
}

fn resolve_anchor(doc: &Document, anchor: &str, added: &HashMap<String, String>) -> Option<usize> {
    doc.sections
        .iter()
        .position(|s| s.id == anchor)
        .or_else(|| {
            added
                .get(anchor)
                .and_then(|id| doc.sections.iter().position(|s| &s.id == id))
        })
        .or_else(|| {
            let id = slug(anchor);
            doc.sections.iter().position(|s| s.id == id)
        })
        .or_else(|| doc.sections.iter().position(|s| s.heading == anchor))
}

fn table_rows(text: &str) -> bool {
    !text.is_empty() && text.lines().all(|line| line.trim_start().starts_with('|'))
}
fn separator(line: &str) -> bool {
    line.contains("--")
        && line
            .chars()
            .all(|c| c.is_whitespace() || matches!(c, '|' | ':' | '-'))
}
fn insert_block(
    section: &mut Section,
    pos: usize,
    text: &str,
    reserved: &mut IdAllocator,
    entry: &mut Value,
) -> std::result::Result<(), String> {
    if text.trim().is_empty() {
        return Err("block text is empty".into());
    }
    if pos > 0 && table_rows(text) && !text.lines().any(separator) {
        let previous = &mut section.blocks[pos - 1];
        if table_rows(&previous.text) && previous.text.lines().any(separator) {
            previous.text.push('\n');
            previous.text.push_str(&normalize(text));
            entry["merged_into_block_id"] = json!(previous.id);
            return Ok(());
        }
    }
    section.blocks.insert(pos, new_block(text, reserved));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    // Benchmark-only candidate for the replacement-heavy fixture. A lazily
    // built first-match block index has no invalidation work in this fixture.
    fn indexed_replacements(doc: &mut Document, ops: &[Operation]) -> DeltaOperations {
        let mut result = DeltaOperations::default();
        let mut reserved = doc.block_ids();
        let _section_ids = doc.section_ids();
        let mut sections = HashMap::new();
        for (i, section) in doc.sections.iter().enumerate() {
            sections.entry(section.id.clone()).or_insert(i);
        }
        let mut blocks = HashMap::<usize, HashMap<String, usize>>::new();
        for op in ops {
            let Operation::ReplaceBlock {
                section_id,
                block_id,
                text,
            } = op
            else {
                panic!("replacement fixture");
            };
            let section = sections[section_id];
            let position = blocks.entry(section).or_insert_with(|| {
                let mut result = HashMap::new();
                for (i, block) in doc.sections[section].blocks.iter().enumerate() {
                    result.entry(block.id.clone()).or_insert(i);
                }
                result
            })[block_id];
            doc.sections[section].blocks[position].text = normalize(text);
            result.applied.push(op.summary());
        }
        doc.promote_headings(&mut reserved);
        result
    }

    #[test]
    #[ignore = "paired release-mode indexed delta benchmark"]
    fn benchmark_indexed_delta_application() {
        use std::{hint::black_box, time::Instant};
        // Large stable document, replacements spread over its block positions.
        use std::fmt::Write as _;
        let mut markdown = String::new();
        for section in 0..50 {
            write!(markdown, "## Section {section}\n\n").unwrap();
            for block in 0..100 {
                write!(markdown, "Paragraph {section}:{block} with evidence.\n\n").unwrap();
            }
        }
        let doc = Document::split(&markdown);
        let ops = (0..700)
            .map(|n| {
                let section = &doc.sections[(n * 37) % doc.sections.len()];
                Operation::ReplaceBlock {
                    section_id: section.id.clone(),
                    block_id: section.blocks[(n * 47) % section.blocks.len()].id.clone(),
                    text: format!("Updated {n}"),
                }
            })
            .collect::<Vec<_>>();
        for operations in [&ops[..10], &ops[..]] {
            let mut expected = doc.clone();
            let old = apply(&mut expected, operations);
            let mut actual = doc.clone();
            let candidate = indexed_replacements(&mut actual, operations);
            assert_eq!(actual, expected);
            assert_eq!(json!(candidate), json!(old));
            for _ in 0..3 {
                let start = Instant::now();
                for _ in 0..30 {
                    let mut copy = doc.clone();
                    black_box(apply(&mut copy, operations));
                }
                let previous = start.elapsed();
                let start = Instant::now();
                for _ in 0..30 {
                    let mut copy = doc.clone();
                    black_box(indexed_replacements(&mut copy, operations));
                }
                eprintln!(
                    "{} ops, 30 edits: {previous:?} vs {:?}",
                    operations.len(),
                    start.elapsed()
                );
            }
        }
    }

    #[test]
    fn typed_parse_preserves_legacy_operation_shape() {
        let values = json!({"operations":[{"op":"add_section","heading":"Topic","blocks":["text"]},{"op":"replace_block","section_id":"s","block_id":"b","text":"updated"}]});
        for text in [values.to_string(),values["operations"].to_string(),format!("```json\n{values}\n```"),r#"{"operations":[{"op":"add_section","heading":"Topic","blocks":[{"text":"legacy"}]}]}"#.to_string()] {
            assert_eq!(json!(parse(&text).unwrap()),json!(parse_legacy(&text).unwrap()));
        }
    }
    #[test]
    #[ignore = "paired release-mode delta parsing benchmark"]
    fn benchmark_typed_delta_parsing() {
        let text=json!({"operations":(0..700).map(|i|json!({"op":"replace_block","section_id":"section","block_id":i.to_string(),"text":"Updated supporting evidence café 中文 🌍. ".repeat(24)})).collect::<Vec<_>>()}).to_string();
        let start = std::time::Instant::now();
        let expected = parse_legacy(&text).unwrap();
        let baseline = start.elapsed();
        let start = std::time::Instant::now();
        let actual = parse(&text).unwrap();
        let direct = start.elapsed();
        assert_eq!(json!(expected), json!(actual));
        eprintln!("700 typed operations: value parser {baseline:?}, direct parser {direct:?}");
    }

    #[test]
    fn compact_summaries_keep_all_non_content_fields() {
        let operations = parse(
            &json!([
                {"op":"append_block","section_id":"s","text":"large text"},
                {"op":"insert_block","section_id":"s","after_block_id":"b","text":"large text"},
                {"op":"replace_block","section_id":"s","block_id":"b","text":"large text"},
                {"op":"remove_block","section_id":"s","block_id":"b"},
                {"op":"add_section","heading":"Section","new_id":"new","blocks":["large text"]},
                {"op":"remove_section","section_id":"s"},
                {"op":"replace_section_blocks","section_id":"s","blocks":["large text"]},
                {"op":"rename_section","section_id":"s","new_heading":"Updated"}
            ])
            .to_string(),
        )
        .unwrap();
        for operation in operations {
            let mut expected = json!(operation);
            let fields = expected.as_object_mut().unwrap();
            fields.remove("text");
            fields.remove("blocks");
            assert_eq!(operation.summary(), expected);
        }
    }
    #[test]
    fn consecutive_operations_preserve_identity_order_and_reject_wrong_references() {
        let mut doc = Document::split("## First\n\nAlpha\n\n## Second\n\nBeta\n");
        let id = doc.sections[0].blocks[0].id.clone();
        let ops=parse(&json!({"operations":[{"op":"replace_block","section_id":"first","block_id":id,"text":"Updated"},{"op":"remove_block","section_id":"second","block_id":id},{"op":"add_section","heading":"Other","after_section_id":"first","blocks":[{"id":"foreign","text":"New"}]},{"op":"add_section","heading":"Last","after_section_id":"first"}]}).to_string()).unwrap();
        let result = apply(&mut doc, &ops);
        assert_eq!(result.applied.len(), 3);
        assert_eq!(result.skipped.len(), 1);
        assert_eq!(doc.sections[0].blocks[0].id, id);
        assert_eq!(
            doc.sections
                .iter()
                .map(|s| s.heading.as_str())
                .collect::<Vec<_>>(),
            ["First", "Other", "Last", "Second"]
        );
        assert!(doc.render().contains("Updated"));
    }
    #[test]
    fn invalid_batch_is_atomic_and_empty_requires_explicit_operations() {
        for invalid in [
            "",
            "{}",
            "{\"operations\":[],\"op\":\"remove_block\"}",
            "{\"operations\":[{\"op\":\"append_block\",\"section_id\":\"a\"}]}",
        ] {
            assert!(parse(invalid).is_err(), "{invalid}");
        }
        assert!(
            parse("```json\n{\"operations\":[]}\n```")
                .unwrap()
                .is_empty()
        );
    }
    #[test]
    fn ordered_insert_rename_replace_and_remove_sections() {
        let mut doc = Document::split("## First\n\nAlpha\n\n## Second\n\nBeta\n");
        let original = doc.sections[0].blocks[0].id.clone();
        let ops=parse(&json!({"operations":[
            {"op":"insert_block","section_id":"first","after_block_id":original,"text":"Next"},
            {"op":"rename_section","section_id":"first","new_heading":"First renamed"},
            {"op":"replace_section_blocks","section_id":"second","blocks":["Updated","Another"]},
            {"op":"remove_section","section_id":"second"},
            {"op":"remove_block","section_id":"first","block_id":original},
            {"op":"insert_block","section_id":"first","text":"Start"}
        ]}).to_string()).unwrap();
        let result = apply(&mut doc, &ops);
        assert_eq!(result.applied.len(), 6);
        assert_eq!(doc.sections[0].id, "first");
        assert_eq!(doc.render(), "## First renamed\n\nStart\n\nNext\n");
    }

    #[test]
    fn table_and_embedded_heading_are_preserved() {
        let mut doc = Document::split("## Table\n\n| A |\n|---|\n| 1 |\n");
        let original = doc.sections[0].blocks[0].id.clone();
        let result=apply(&mut doc,&parse(r####"[{"op":"append_block","section_id":"table","text":"| 2 |"},{"op":"append_block","section_id":"table","text":"### Sub\n\nNew"}]"####).unwrap());
        assert_eq!(result.applied.len(), 2);
        assert_eq!(doc.sections[0].blocks[0].id, original);
        assert!(doc.render().contains("| 1 |\n| 2 |"));
        assert_eq!(doc.sections[1].heading, "Sub");
    }
}

#[cfg(test)]
#[path = "delta_golden.rs"]
mod golden;
