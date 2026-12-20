//! Provider-free rendering of the actual operation prompts.
use axum::{Json, extract::State};
use hs_core::{
    Result,
    config::{BankProfile, CONFIGURABLE_FIELDS, HindsightConfig, apply_strategy},
    prompt::output_language_directive,
};
use hs_engine::{
    consolidation,
    prompts::{
        consolidation as consolidation_prompt, reflect as reflect_prompt, retain as retain_prompt,
    },
    reflect,
    retain::{ChunkPrompt, Content, RetainItem, TimestampArg, build_chunk_prompt_parts},
};
use hs_store::tags::TagFilter;
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::{
    ApiResult, AppState,
    contract::Routes,
    extract::{ApiJson, BankPath},
};

pub(crate) fn register(routes: &mut Routes) {
    routes.post("/v1/default/banks/{bank_id}/prompts/preview", preview);
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Operation {
    #[default]
    Retain,
    Consolidation,
    Reflect,
}
#[derive(Deserialize)]
struct PreviewRequest {
    #[serde(default)]
    operation: Operation,
    strategy: Option<String>,
}

#[derive(Serialize)]
struct Block {
    text: String,
    source: &'static str,
    field: &'static str,
    section: &'static str,
    heading: String,
    active: bool,
    value: Option<String>,
    kind: &'static str,
    choices: Option<&'static [&'static str]>,
    editable: bool,
}
impl Block {
    fn builtin(text: String) -> Self {
        let heading = heading(&text);
        Self {
            text,
            source: "builtin",
            field: "",
            section: "",
            heading,
            active: true,
            value: None,
            kind: "text",
            choices: None,
            editable: false,
        }
    }
    fn config(field: &'static str, text: &str, value: Option<String>, kind: &'static str) -> Self {
        Self {
            text: text.into(),
            source: "config",
            field,
            section: "",
            heading: String::new(),
            active: !text.is_empty(),
            value,
            kind,
            choices: None,
            editable: CONFIGURABLE_FIELDS.contains(&field),
        }
    }
    fn named(section: &'static str, text: &str) -> Self {
        let mut block = Self::builtin(text.into());
        block.section = section;
        block.active = !text.is_empty();
        block
    }
    fn mode(&mut self, mode: &str) {
        self.field = "retain_extraction_mode";
        self.value = Some(mode.into());
        self.kind = "choice";
        self.choices = Some(&["concise", "verbose", "custom", "verbatim", "chunks"]);
        self.editable = CONFIGURABLE_FIELDS.contains(&self.field);
    }
}
fn heading(text: &str) -> String {
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let line = line.trim();
        let candidate = if line.starts_with("##") {
            Some(line.trim_start_matches('#').trim())
        } else if !line.is_empty() && line.chars().all(|ch| ch == '═') {
            lines.next().map(str::trim)
        } else {
            None
        };
        let Some(name) = candidate.filter(|name| !name.is_empty() && !name.starts_with('═'))
        else {
            continue;
        };
        let end = [" - ", " – ", " ("]
            .iter()
            .filter_map(|separator| name.find(separator))
            .min()
            .unwrap_or(name.len());
        let name = &name[..end];
        let mut chars = name.chars();
        return chars.next().map_or_else(String::new, |first| {
            first
                .to_uppercase()
                .chain(chars.flat_map(char::to_lowercase))
                .collect()
        });
    }
    String::new()
}

fn add_gap(blocks: &mut Vec<Block>, gap: &str) {
    if gap.is_empty() {
        return;
    }
    if gap.trim().is_empty()
        && let Some(previous) = blocks.iter_mut().rev().find(|block| block.active)
    {
        previous.text.push_str(gap);
    } else {
        blocks.push(Block::builtin(gap.into()));
    }
}

/// Partition only pieces found verbatim in the actual renderer output. Pieces
/// that contribute no text still describe the editable setting. All unmatched
/// text remains in the built-in blocks, preserving the exact message.
fn partition(text: &str, pieces: Vec<Block>) -> Vec<Block> {
    let mut matched = Vec::<(usize, usize, Block)>::new();
    let mut inactive = Vec::<(usize, Block)>::new();
    let mut cursor = 0;
    for mut piece in pieces {
        let position = (!piece.text.is_empty())
            .then(|| {
                text[cursor..]
                    .find(&piece.text)
                    .map(|p| cursor + p)
                    .or_else(|| text.find(&piece.text))
            })
            .flatten();
        if let Some(start) = position {
            let end = start + piece.text.len();
            if !matched.iter().any(|(a, b, _)| start < *b && *a < end) {
                matched.push((start, end, piece));
                cursor = end;
                continue;
            }
        }
        piece.active = false;
        piece.text.clear();
        inactive.push((cursor, piece));
    }
    matched.sort_by_key(|(start, _, _)| *start);
    inactive.sort_by_key(|(end, _)| *end);
    let mut inactive = inactive.into_iter().peekable();
    let mut blocks = Vec::new();
    let mut cursor = 0;
    for (start, end, piece) in matched {
        while inactive.peek().is_some_and(|(anchor, _)| *anchor <= cursor) {
            if let Some((_, block)) = inactive.next() {
                blocks.push(block);
            }
        }
        add_gap(&mut blocks, &text[cursor..start]);
        blocks.push(piece);
        cursor = end;
    }
    add_gap(&mut blocks, &text[cursor..]);
    blocks.extend(inactive.map(|(_, block)| block));
    blocks
}

#[derive(Serialize)]
struct Message {
    role: &'static str,
    blocks: Vec<Block>,
}
#[derive(Serialize)]
struct RunSetting {
    field: &'static str,
    value: Option<String>,
    kind: &'static str,
    editable: bool,
}
impl RunSetting {
    fn integer(field: &'static str, value: Option<i64>) -> Self {
        Self {
            field,
            value: value.map(|n| n.to_string()),
            kind: "text",
            editable: CONFIGURABLE_FIELDS.contains(&field),
        }
    }
}
#[derive(Default, Serialize)]
struct Preview {
    messages: Vec<Message>,
    strategy: Option<String>,
    strategies: Vec<String>,
    run_settings: Vec<RunSetting>,
    response_schema: Option<Value>,
    skipped_reason: Option<&'static str>,
}
fn language(config: &HindsightConfig, default_rule: &str) -> Vec<Block> {
    match config
        .llm_output_language
        .as_deref()
        .filter(|lang| !lang.is_empty())
    {
        Some(lang) => vec![Block::config(
            "llm_output_language",
            output_language_directive(Some(lang)).trim(),
            Some(lang.into()),
            "text",
        )],
        None if !default_rule.is_empty() => vec![Block::config(
            "llm_output_language",
            default_rule.trim(),
            None,
            "text",
        )],
        None => Vec::new(),
    }
}
fn retain_settings(config: &HindsightConfig) -> Vec<RunSetting> {
    vec![
        RunSetting::integer("retain_chunk_size", Some(config.retain_chunk_size)),
        RunSetting::integer(
            "retain_structured_chunk_size",
            config.retain_structured_chunk_size,
        ),
    ]
}
fn retain_preview(
    resolved: &HindsightConfig,
    strategy: Option<String>,
    now: Timestamp,
) -> Result<Preview> {
    let strategy = strategy.filter(|name| !name.is_empty());
    let config = apply_strategy(resolved, strategy.as_deref())?;
    let mut strategies = json!(config.retain_strategies)
        .as_object()
        .map_or_else(Vec::new, |obj| obj.keys().cloned().collect::<Vec<_>>());
    strategies.sort();
    let mut preview = Preview {
        strategy: strategy.or_else(|| config.retain_default_strategy.clone()),
        strategies,
        run_settings: retain_settings(&config),
        ..Default::default()
    };
    let content = "«the text being retained»";
    let input = RetainItem {
        content: Content::Text(content.into()),
        timestamp: TimestampArg::Now,
        context: Some("«context supplied with the document»".into()),
        metadata: None,
        document_id: None,
        entities: None,
        resolve_entities: true,
        tags: None,
        observation_scopes: None,
        strategy: None,
        update_mode: None,
    };
    let chunk = ChunkPrompt {
        text: content,
        index: 0,
        total: 1,
        before: "",
        after: "",
    };
    let mode = config.retain_extraction_mode.as_str();
    let Some(parts) = build_chunk_prompt_parts(&config, &input, chunk, now)? else {
        let mut block = Block::config("retain_extraction_mode", "", Some(mode.into()), "choice");
        block.mode(mode);
        preview.messages.push(Message {
            role: "system",
            blocks: vec![block],
        });
        preview.skipped_reason = Some(
            "Chunks mode stores each chunk verbatim as its own memory and never calls an LLM, so retain sends no prompt at all. Entity labels, the mission and the custom instructions have no effect in this mode. Switch to concise, verbose, verbatim or custom to see a prompt.",
        );
        return Ok(preview);
    };
    preview.messages = retain_messages(&config, &parts.system, &parts.user);
    preview.response_schema = Some(json!(parts.schema));
    Ok(preview)
}
fn retain_messages(config: &HindsightConfig, system: &str, user: &str) -> Vec<Message> {
    let mode = config.retain_extraction_mode.as_str();
    let mut pieces = language(config, retain_prompt::DEFAULT_LANGUAGE_RULE);
    if mode == "custom" {
        pieces.push(Block::config(
            "retain_custom_instructions",
            config
                .retain_custom_instructions
                .as_deref()
                .unwrap_or_default(),
            config.retain_custom_instructions.clone(),
            "text",
        ));
    }
    pieces.push(Block::config(
        "retain_extract_causal_links",
        if config.retain_extract_causal_links && mode != "verbatim" {
            retain_prompt::CAUSAL_RELATIONSHIPS_SECTION.trim()
        } else {
            ""
        },
        Some(config.retain_extract_causal_links.to_string()),
        "boolean",
    ));
    let entities = [
        retain_prompt::ENTITIES_SECTION,
        retain_prompt::VERBOSE_ENTITIES_SECTION,
        retain_prompt::VERBATIM_ENTITIES_RULE,
    ]
    .into_iter()
    .find(|text| system.contains(text.trim()))
    .unwrap_or_default()
    .trim();
    pieces.push(Block::config(
        "entities_allow_free_form",
        entities,
        Some(config.entities_allow_free_form.to_string()),
        "boolean",
    ));
    let labels = config
        .entity_labels
        .as_ref()
        .map(|labels| json!(labels).to_string());
    let label_text = section_text(
        system,
        "ENTITY LABELS",
        &[
            retain_prompt::OPTIONAL_DIMENSIONS_SECTION.trim(),
            output_language_directive(config.llm_output_language.as_deref()).trim(),
        ],
    );
    pieces.push(Block::config(
        "entity_labels",
        label_text,
        labels,
        "complex",
    ));
    pieces.push(Block::config(
        "retain_optional_fact_dimensions",
        if config.retain_optional_fact_dimensions && mode != "verbatim" {
            retain_prompt::OPTIONAL_DIMENSIONS_SECTION.trim()
        } else {
            ""
        },
        Some(config.retain_optional_fact_dimensions.to_string()),
        "boolean",
    ));
    let mut system_blocks = partition(system, pieces);
    for block in &mut system_blocks {
        if block.source == "builtin" {
            block.mode(mode);
        }
    }
    let user_blocks = partition(
        user,
        vec![Block::config(
            "retain_mission",
            config.retain_mission.as_deref().unwrap_or_default(),
            config.retain_mission.clone(),
            "text",
        )],
    );
    vec![
        Message {
            role: "system",
            blocks: system_blocks,
        },
        Message {
            role: "user",
            blocks: user_blocks,
        },
    ]
}
fn section_text<'a>(prompt: &'a str, heading: &str, next: &[&str]) -> &'a str {
    let Some(start) = prompt.find(heading) else {
        return "";
    };
    let tail = &prompt[start..];
    let end = next
        .iter()
        .filter(|needle| !needle.is_empty())
        .filter_map(|needle| tail.find(needle))
        .min()
        .unwrap_or(tail.len());
    tail[..end].trim_end()
}
fn consolidation_preview(config: &HindsightConfig) -> Result<Preview> {
    let (system, user) = consolidation::render_prompt_preview(config)?;
    let mission = section_text(&user, "## MISSION", &["## TIMEZONE", "## INPUT"]);
    let timezone = section_text(&user, "## TIMEZONE", &["## INPUT"]);
    Ok(Preview {
        messages: vec![
            Message {
                role: "system",
                blocks: partition(
                    &system,
                    language(config, consolidation_prompt::DEFAULT_LANGUAGE_RULE),
                ),
            },
            Message {
                role: "user",
                blocks: partition(
                    &user,
                    vec![
                        Block::config(
                            "observations_mission",
                            mission,
                            config.observations_mission.clone(),
                            "text",
                        ),
                        Block::config(
                            "default_timezone",
                            timezone,
                            Some(config.default_timezone.clone()),
                            "text",
                        ),
                    ],
                ),
            },
        ],
        ..Default::default()
    })
}
async fn reflect_preview(
    state: &AppState,
    path: &BankPath,
    config: &HindsightConfig,
) -> ApiResult<Preview> {
    let schema = state.schema(&path.ctx)?;
    let filter = TagFilter::default();
    let (profile, directives) = tokio::try_join!(
        state.store.get_bank_profile(&schema, &path.bank),
        state
            .store
            .reflect_directives(&schema, &path.bank, &filter, false)
    )?;
    let profile = profile
        .unwrap_or_else(|| BankProfile {
            bank_id: path.bank.clone(),
            name: None,
            disposition: hs_core::types::Disposition::default(),
            mission: None,
        })
        .apply_config(config);
    let parts = reflect::render_prompt_preview(
        config,
        &profile,
        directives.into_iter().map(Into::into).collect(),
        Timestamp::now(),
    )?;
    let mission = || {
        Block::config(
            "reflect_mission",
            profile.mission.as_deref().unwrap_or_default(),
            config.reflect_mission.clone(),
            "text",
        )
    };
    let default_rule = if parts.directives.is_empty() {
        reflect_prompt::TOOLS_LANGUAGE_RULE
    } else {
        reflect_prompt::TOOLS_LANGUAGE_RULE_WITH_DIRECTIVES
    };
    let mut system_pieces = vec![Block::named("directives", &parts.directives), mission()];
    system_pieces.extend(language(config, default_rule));
    system_pieces.extend([
        Block::named("bank_identity", &parts.bank_identity),
        Block::named("disposition", &parts.disposition),
    ]);
    let mut user_pieces = vec![mission()];
    user_pieces.extend(language(config, ""));
    Ok(Preview {
        messages: vec![
            Message {
                role: "system",
                blocks: partition(&parts.system, system_pieces),
            },
            Message {
                role: "user",
                blocks: partition(&parts.user, user_pieces),
            },
        ],
        ..Default::default()
    })
}
async fn preview(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(request): ApiJson<PreviewRequest>,
) -> ApiResult<Json<Preview>> {
    let config = state.resolver.resolve(&path.bank, &path.ctx).await?;
    let result = match request.operation {
        Operation::Retain => retain_preview(&config, request.strategy, Timestamp::now())?,
        Operation::Consolidation => consolidation_preview(&config)?,
        Operation::Reflect => reflect_preview(&state, &path, &config).await?,
    };
    Ok(Json(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pieces_reproduce_exact_text_and_inactive_settings() {
        let blocks = partition(
            "Intro\nMission!\nDone",
            vec![
                Block::config(
                    "retain_mission",
                    "Mission!",
                    Some("Mission!".into()),
                    "text",
                ),
                Block::config("retain_custom_instructions", "", None, "text"),
            ],
        );
        assert_eq!(
            blocks
                .iter()
                .filter(|block| block.active)
                .map(|b| b.text.as_str())
                .collect::<String>(),
            "Intro\nMission!\nDone"
        );
        assert!(blocks.iter().any(|block| !block.active
            && block.text.is_empty()
            && block.field == "retain_custom_instructions"));
    }
    #[test]
    fn chunks_mode_exposes_strategy_and_no_active_message() {
        let config = HindsightConfig {
            retain_extraction_mode: "chunks".into(),
            ..Default::default()
        };
        let preview = retain_preview(&config, None, Timestamp::UNIX_EPOCH).unwrap();
        assert!(preview.skipped_reason.is_some());
        assert!(
            preview
                .messages
                .iter()
                .flat_map(|m| &m.blocks)
                .all(|b| !b.active)
        );
        assert_eq!(preview.run_settings.len(), 2);
    }
}
