use std::{
    borrow::Cow,
    fmt::Write,
    sync::{Arc, LazyLock},
};

use hs_core::{
    Error, RequestContext, Result,
    config::{HindsightConfig, LlmProvider},
    prompt::{default_language_section, output_language_directive},
    types::TokenUsage,
};
use hs_models::llm::{FinishReason, ModelSlot};
use jiff::{Timestamp, tz::TimeZone};
use rig_core::completion::{CachePoint, Message, Usage};
use schemars::Schema;
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::prompts::retain as prompt;

use super::{
    BudgetReservation, MemoryBudget,
    chunk::{dumps, width},
    normalize::{self, Fact},
    types::{Item, RetainItem, merge_usage, positive},
};

const ENVELOPE: &str = "Your reply was not a JSON object with a top-level \"facts\" array. Reply again with exactly {\"facts\": [...]} following the schema, with no wrapper object around it. If the text holds no facts, reply {\"facts\": []}.";
const BORDER: &str = "══════════════════════════════════════════════════════════════════════════";
const NEIGHBOUR_RULE: &str = "CONTEXT ONLY — NOT part of this chunk. Its facts are extracted from its own chunk, so extracting them here stores them twice. Use it only to understand what the Content refers to: a reply to a question or a list, a choice between options, a pronoun or a name.";
const NEIGHBOUR_REMINDER: &str = "\n\nExtract facts ONLY from what the Content says. Anything that appears only in the CONTEXT ONLY sections is not a fact of this chunk, even when it is about the user. Write each fact from the Content so it makes sense on its own, naming what it refers to (the option chosen, the item approved, the person meant) instead of 'option 1', 'the cheaper one', or 'her'.";

static SCHEMAS: LazyLock<std::result::Result<Value, serde_json::Error>> =
    LazyLock::new(|| serde_json::from_str(include_str!("schemas.json")));

pub(super) struct ExtractionPrompt {
    pub(super) system: String,
    pub(super) schema: Schema,
    expected: Vec<String>,
    pub(super) custom: bool,
}

impl ExtractionPrompt {
    pub(super) fn build(
        config: &HindsightConfig,
        labels: &normalize::LabelRules,
    ) -> Result<Option<Self>> {
        let mode = config.retain_extraction_mode.as_str();
        if mode == "chunks" {
            return Ok(None);
        }
        let language = config.llm_output_language.as_deref();
        let language_section = default_language_section(prompt::DEFAULT_LANGUAGE_RULE, language);
        let custom = config
            .retain_custom_instructions
            .as_deref()
            .filter(|text| !text.is_empty() && mode == "custom");
        let mut values = vec![
            ("language_section", language_section.as_str()),
            ("retain_mission_section", ""),
        ];
        let template = match mode {
            "verbose" => prompt::VERBOSE_FACT_EXTRACTION_PROMPT_TEMPLATE,
            "verbatim" => prompt::VERBATIM_FACT_EXTRACTION_PROMPT_TEMPLATE,
            "custom" if custom.is_some() => {
                values.push(("custom_instructions", custom.unwrap_or_default()));
                prompt::CUSTOM_FACT_EXTRACTION_PROMPT_TEMPLATE
            }
            "custom" | "concise" => prompt::CONCISE_FACT_EXTRACTION_PROMPT_TEMPLATE,
            _ => {
                return Err(Error::BadRequest(format!(
                    "Unknown retain extraction mode {mode}"
                )));
            }
        };
        let mut system = template.render(&values).map_err(anyhow::Error::from)?;
        let schema_key = if mode == "verbatim" {
            "verbatim"
        } else if !config.retain_extract_causal_links {
            "no_causal"
        } else if mode == "verbose" {
            "verbose"
        } else {
            "concise"
        };
        if config.retain_extract_causal_links && mode != "verbatim" {
            system.push_str(prompt::CAUSAL_RELATIONSHIPS_SECTION);
        }
        let mut schema = SCHEMAS
            .as_ref()
            .map_err(|err| Error::Upstream(format!("Invalid bundled retain schema: {err}")))?
            [schema_key]
            .clone();
        let reference = schema
            .pointer("/properties/facts/items/$ref")
            .and_then(Value::as_str)
            .and_then(|path| path.strip_prefix('#'))
            .ok_or_else(|| Error::Upstream("Missing retain fact schema".into()))?
            .to_owned();
        let fact = schema
            .pointer_mut(&reference)
            .ok_or_else(|| Error::Upstream("Missing retain schema definition".into()))?;
        if let Some(label_schema) = labels.schema() {
            let _ = write!(
                system,
                "\n\n{BORDER}\nENTITY LABELS\n{BORDER}\nClassify the fact using the structured labels field. Use only applicable fields.\n{label_schema}"
            );
            fact["properties"]["labels"] = label_schema;
        }
        if !config.entities_allow_free_form {
            for block in [
                prompt::ENTITIES_SECTION,
                prompt::VERBOSE_ENTITIES_SECTION,
                prompt::VERBATIM_ENTITIES_RULE,
            ] {
                system = system.replace(block, "");
            }
            if let Some(properties) = fact["properties"].as_object_mut() {
                properties.remove("entities");
            }
        }
        if config.retain_optional_fact_dimensions && mode != "verbatim" {
            system = system.replace("\"N/A\"", "null").replace("'N/A'", "null");
            system.push_str(prompt::OPTIONAL_DIMENSIONS_SECTION);
            for name in ["when", "where", "who", "why"] {
                let field = &mut fact["properties"][name];
                *field = json!({"anyOf":[field.take(),{"type":"null"}]});
            }
        }
        system.push_str(&output_language_directive(language));
        let mut expected: Vec<_> = fact["properties"]
            .as_object()
            .into_iter()
            .flat_map(|p| p.keys().cloned())
            .collect();
        expected.sort();
        let schema = Schema::try_from(schema).map_err(anyhow::Error::from)?;
        Ok(Some(Self {
            system,
            schema,
            expected,
            custom: custom.is_some(),
        }))
    }
}

/// Source chunk and read-only neighbor context for retain prompt rendering.
#[derive(Clone, Copy)]
pub struct ChunkPrompt<'a> {
    pub text: &'a str,
    pub index: usize,
    pub total: usize,
    pub before: &'a str,
    pub after: &'a str,
}

impl ChunkPrompt<'_> {
    pub(super) fn user_message(
        &self,
        config: &HindsightConfig,
        input: &RetainItem,
        zone: &TimeZone,
        at: Option<Timestamp>,
        custom: bool,
    ) -> String {
        let mut message = String::new();
        if let Some(mission) = config
            .retain_mission
            .as_ref()
            .filter(|text| !text.is_empty())
        {
            let _ = write!(
                message,
                "{BORDER}\nFOCUS — What to retain for this bank (takes priority over the general guidelines)\n{BORDER}\n\n{mission}\n\n"
            );
        }
        let date = at.map_or_else(
            || "Unknown".into(),
            |at| {
                let at = at.to_zoned_datetime(zone.clone());
                format!(
                    "{} ({})",
                    at.strftime("%A, %B %d, %Y"),
                    at.strftime("%Y-%m-%dT%H:%M:%S%:z")
                )
            },
        );
        let context = input
            .context
            .as_deref()
            .filter(|context| !context.is_empty())
            .unwrap_or("none");
        let _ = write!(
            message,
            "Extract facts from the following chunk.\n\nChunk: {}/{}\nEvent Date: {date}\nContext: {context}",
            self.index + 1,
            self.total
        );
        if let Some(metadata) = input.metadata.as_ref().filter(|fields| !fields.is_empty()) {
            message.push_str("\nMetadata:");
            for (key, value) in metadata {
                let _ = write!(message, "\n  {key}: {value}");
            }
        }
        let limit = usize::try_from(config.retain_chunk_context_tokens).unwrap_or_default();
        let encoding = config.tokenizer_encoding;
        if limit > 0 && !self.before.is_empty() {
            let before = &self.before[encoding
                .truncate(
                    self.before,
                    encoding.count(self.before).saturating_sub(limit),
                )
                .len()..];
            let _ = write!(
                message,
                "\n\nBEFORE THIS CHUNK (the end of the previous chunk of the same document). {NEIGHBOUR_RULE}\n<<<\n{before}\n>>>"
            );
        }
        let _ = write!(message, "\n\nContent:\n{}", self.text);
        if limit > 0 && !self.after.is_empty() {
            let after = encoding.truncate(self.after, limit);
            let _ = write!(
                message,
                "\n\nAFTER THIS CHUNK (the start of the next chunk of the same document). {NEIGHBOUR_RULE}\n<<<\n{after}\n>>>"
            );
        }
        if limit > 0 && !(self.before.is_empty() && self.after.is_empty()) {
            message.push_str(NEIGHBOUR_REMINDER);
        }
        let rule = default_language_section(
            prompt::LANGUAGE_REMINDER,
            config.llm_output_language.as_deref(),
        );
        for reminder in [
            rule.trim_end(),
            if custom {
                prompt::CUSTOM_INSTRUCTIONS_REMINDER
            } else {
                ""
            },
        ] {
            if !reminder.is_empty() {
                let _ = write!(message, "\n\n{reminder}");
            }
        }
        message
    }
}

pub(super) struct Extractor<'a> {
    pub(super) model: &'a ModelSlot,
    pub(super) permits: &'a Semaphore,
    pub(super) ctx: &'a RequestContext,
    pub(super) budget: &'a MemoryBudget,
}

impl<'a> Extractor<'a> {
    pub(super) async fn extract(
        &self,
        chunk: &ChunkPrompt<'_>,
        item: &Item,
        at: Option<Timestamp>,
        prompt: Option<&ExtractionPrompt>,
    ) -> Result<(Vec<Fact>, TokenUsage, BudgetReservation<'a>)> {
        let mut reservation = self.budget.reserve(0)?;
        let Some(prompt) = prompt else {
            let fact = Fact::chunk(chunk.text);
            reservation.add(fact.owned_bytes())?;
            return Ok((vec![fact], TokenUsage::default(), reservation));
        };
        let mut todo = vec![Cow::Borrowed(chunk.text)];
        let mut facts = Vec::new();
        let mut usage = TokenUsage::default();
        while let Some(part) = todo.pop() {
            let piece = ChunkPrompt {
                text: &part,
                ..*chunk
            };
            if let Some((mut entries, charge)) = self
                .extract_once(&piece, item, at, prompt, &mut usage)
                .await?
            {
                reservation.merge(charge);
                let offset = facts.len();
                for fact in &mut entries {
                    for (target, _) in &mut fact.causal {
                        *target += offset;
                    }
                }
                facts.extend(entries);
            } else {
                let [left, right] = split(&part).ok_or_else(|| {
                    Error::Upstream(
                        "Retain model exhausted the output limit on an unsplittable chunk".into(),
                    )
                })?;
                todo.extend([Cow::Owned(right), Cow::Owned(left)]);
            }
        }
        if item.profile.config.retain_extraction_mode == "verbatim" && !facts.is_empty() {
            let mut fact = facts.remove(0);
            let whole = Fact::chunk(chunk.text);
            fact.text = whole.text;
            fact.attachments = whole.attachments;
            fact.entities
                .extend(facts.into_iter().flat_map(|entry| entry.entities));
            facts = vec![fact];
            // The whole source can be larger than the model's individual fact text.
            reservation.release(reservation.bytes);
            reservation.add(facts[0].owned_bytes())?;
        }
        Ok((facts, usage, reservation))
    }

    async fn extract_once(
        &self,
        chunk: &ChunkPrompt<'_>,
        item: &Item,
        at: Option<Timestamp>,
        prompt: &ExtractionPrompt,
        usage: &mut TokenUsage,
    ) -> Result<Option<(Vec<Fact>, BudgetReservation<'a>)>> {
        // D-042/D-043: call Rig directly; repair only at the retain boundary.
        let model = self.model.model().ok_or_else(|| {
            Error::BadRequest("Retain extraction requires a configured LLM".into())
        })?;
        let retries = usize::try_from(item.profile.config.retain_llm_max_retries)
            .ok()
            .filter(|count| *count <= 10)
            .ok_or_else(|| {
                Error::BadRequest("RETAIN_LLM_MAX_RETRIES must be between 0 and 10".into())
            })?;
        let max_tokens = u64::try_from(positive(
            item.profile.config.retain_max_completion_tokens,
            "RETAIN_MAX_COMPLETION_TOKENS",
        )?)
        .map_err(|_| Error::BadRequest("Invalid retain completion budget".into()))?;
        let user = chunk.user_message(
            &item.profile.config,
            &item.input,
            &item.zone,
            at,
            prompt.custom,
        );
        let mut correction = String::new();
        for attempt in 0..=retries {
            let mut request = self
                .model
                .request(user.clone())
                .preamble(&prompt.system)
                .max_tokens(max_tokens)
                .output_schema(prompt.schema.clone());
            if self.model.provider() == LlmProvider::Anthropic {
                request.cache_points.push(CachePoint::System);
            }
            if !correction.is_empty() {
                request
                    .chat_history
                    .push(Arc::new(Message::user(&correction)));
            }
            let response = tokio::select! {
                () = self.ctx.cancel.cancelled() => return Err(Error::Cancelled),
                result = async {
                    let _permit = self.permits.acquire().await.map_err(|_| Error::Cancelled)?;
                    model.call(request).await.map_err(|err| Error::Other(anyhow::Error::new(err).context("Retain completion failed")))
                } => result?,
            };
            merge_usage(usage, token_usage(&response.usage));
            if response.finish_reason() == Some(FinishReason::Length) {
                return Ok(None);
            }
            let body = response.text();
            // Bound local parsing and buffering immediately after Rig decodes the response.
            let _response = self.budget.reserve(body.len().saturating_mul(2))?;
            if let Some(raw) = parse_envelope(&body) {
                let mut reservation = self.budget.reserve(0)?;
                let parsed = normalize::parse(
                    &raw,
                    chunk.text,
                    item,
                    at,
                    &prompt.expected,
                    &mut reservation,
                )?;
                if parsed.malformed == 0 {
                    return Ok(Some((parsed.facts, reservation)));
                }
                correction = format!(
                    "Your previous answer was discarded. {} of {} facts had an unreadable shape. Keys outside the schema: {}. Valid keys for each fact: {}. Answer again with the same facts in a top-level facts array, with the statement in what.",
                    parsed.malformed,
                    parsed.total,
                    parsed
                        .foreign_keys
                        .into_iter()
                        .collect::<Vec<_>>()
                        .join(", "),
                    prompt.expected.join(", ")
                );
                if attempt == retries {
                    return Err(Error::Upstream(
                        "Retain LLM returned malformed facts".into(),
                    ));
                }
            } else {
                ENVELOPE.clone_into(&mut correction);
            }
        }
        Err(Error::Upstream(
            "Retain LLM did not return a facts array".into(),
        ))
    }
}

fn parse_envelope(content: &str) -> Option<Vec<Value>> {
    let content = content.trim();
    let content = content
        .strip_prefix("```json")
        .or_else(|| content.strip_prefix("```"))
        .and_then(|text| text.strip_suffix("```"))
        .unwrap_or(content);
    match serde_json::from_str::<Value>(content).ok()? {
        Value::Object(mut object) => match object.remove("facts")? {
            Value::Array(entries) => Some(entries),
            _ => None,
        },
        Value::Array(entries) if entries.iter().all(Value::is_object) => Some(entries),
        _ => None,
    }
}

fn split(text: &str) -> Option<[String; 2]> {
    let text = text.trim();
    let count = width(text);
    if count <= 500 {
        return None;
    }
    if let Ok(Value::Array(mut turns)) = serde_json::from_str::<Value>(text) {
        if turns.len() > 1 {
            let tail = turns.split_off(turns.len() / 2);
            return Some([dumps(&Value::Array(turns)), dumps(&Value::Array(tail))]);
        }
        let [Value::Object(turn)] = turns.as_mut_slice() else {
            return None;
        };
        let content = turn.get("content")?.as_str()?;
        let (left, right) = content.split_at(byte_index(content, width(content) / 2));
        if left.is_empty() || right.is_empty() {
            return None;
        }
        let mut tail = turn.clone();
        let left = left.to_owned();
        tail.insert("content".into(), json!(right));
        turn.insert("content".into(), json!(left));
        return Some([
            dumps(&Value::Array(turns)),
            dumps(&Value::Array(vec![Value::Object(tail)])),
        ]);
    }
    let mid = count / 2;
    let region = count / 5;
    let (start, end) = (
        byte_index(text, mid - region),
        byte_index(text, mid + region),
    );
    let split = [". ", "! ", "? ", "\n\n"]
        .iter()
        .find_map(|end_marker| {
            text[start..end]
                .rfind(end_marker)
                .map(|at| start + at + end_marker.len())
        })
        .unwrap_or_else(|| byte_index(text, mid));
    let (left, right) = text.split_at(split);
    let (left, right) = (left.trim(), right.trim());
    (!left.is_empty() && !right.is_empty()).then(|| [left.into(), right.into()])
}

fn byte_index(text: &str, chars: usize) -> usize {
    text.char_indices()
        .nth(chars)
        .map_or(text.len(), |(at, _)| at)
}

fn token_usage(usage: &Usage) -> TokenUsage {
    let input = usage.input_tokens.unwrap_or_default();
    let output = usage.output_tokens.unwrap_or_default();
    TokenUsage {
        input_tokens: input,
        output_tokens: output,
        total_tokens: usage
            .total_tokens
            .unwrap_or_else(|| input.saturating_add(output)),
        cached_tokens: usage.cached_input_tokens,
        thoughts_tokens: usage.reasoning_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extraction_modes_use_the_corresponding_schema() {
        for mode in ["concise", "verbose", "custom", "verbatim"] {
            let config:HindsightConfig = serde_json::from_value(json!({
                "retain_extraction_mode":mode, "retain_custom_instructions":"Keep customer feedback.",
                "retain_optional_fact_dimensions":true,
                "entity_labels":[{"key":"topic","type":"multi-text","tag":true}],
                "entities_allow_free_form":false,
            })).unwrap();
            let prompt = ExtractionPrompt::build(
                &config,
                &normalize::LabelRules::compile(config.entity_labels.as_ref()),
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                prompt.system.contains("Keep customer feedback."),
                mode == "custom"
            );
            assert_eq!(prompt.expected.contains(&"what".into()), mode != "verbatim");
            assert!(prompt.expected.contains(&"labels".into()));
            assert!(!prompt.expected.contains(&"entities".into()));
            assert_ne!(prompt.system, "");
        }
    }

    #[test]
    fn length_retries_keep_conversation_roles_and_stop_at_the_floor() {
        let content = "Old note. ".repeat(100);
        let json = dumps(&json!([{"role":"user","content":content}]));
        let [left, right] = split(&json).unwrap();
        let [left, right] = [left, right].map(|part| serde_json::from_str::<Value>(&part).unwrap());
        assert_eq!(left[0]["role"], "user");
        assert_eq!(right[0]["role"], "user");
        assert_eq!(
            format!(
                "{}{}",
                left[0]["content"].as_str().unwrap(),
                right[0]["content"].as_str().unwrap()
            ),
            content
        );
        assert!(split(&"x".repeat(500)).is_none());
    }

    #[test]
    fn envelopes_distinguish_empty_extraction_from_a_missing_field() {
        assert_eq!(parse_envelope(r#"{"facts":[]}"#), Some(Vec::<Value>::new()));
        assert!(parse_envelope(r#"{"data":{"facts":[]}}"#).is_none());
        assert_eq!(
            parse_envelope(r#"[{"what":"Saw a boat"}]"#).unwrap()[0]["what"],
            "Saw a boat"
        );
    }
}
