use std::{
    borrow::Cow,
    fmt::Write,
    ops::Range,
    sync::{Arc, LazyLock, OnceLock},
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

// Only finite, uncustomized combinations use a process-wide cache.
static STATIC_PROMPTS: [OnceLock<Arc<ExtractionPrompt>>; 24] = [const { OnceLock::new() }; 24];

pub(super) struct ExtractionPrompt {
    pub(super) system: String,
    pub(super) schema: Schema,
    expected: Vec<String>,
    pub(super) custom: bool,
}

impl ExtractionPrompt {
    pub(super) fn shared(
        config: &HindsightConfig,
        labels: &normalize::LabelRules,
    ) -> Result<Option<Arc<Self>>> {
        let mode = match config.retain_extraction_mode.as_str() {
            "chunks" => return Ok(None),
            "concise" => Some(0),
            "verbose" => Some(1),
            "verbatim" => Some(2),
            _ => None,
        };
        let slot = mode
            .filter(|_| config.llm_output_language.is_none() && config.entity_labels.is_none())
            .map(|mode| {
                &STATIC_PROMPTS[mode * 8
                    + usize::from(config.retain_extract_causal_links)
                    + usize::from(config.entities_allow_free_form) * 2
                    + usize::from(config.retain_optional_fact_dimensions) * 4]
            });
        if let Some(prompt) = slot.and_then(OnceLock::get) {
            return Ok(Some(Arc::clone(prompt)));
        }
        let prompt = Self::build(config, labels)?.map(Arc::new);
        Ok(match (slot, prompt) {
            (Some(slot), Some(prompt)) => Some(Arc::clone(slot.get_or_init(|| prompt))),
            (_, prompt) => prompt,
        })
    }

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

/// A rendered chunk prompt with the exact byte range of its own content.
struct ChunkMessage {
    message: String,
    content: Range<usize>,
}

impl ChunkMessage {
    fn with_content(&self, text: &str) -> Cow<'_, str> {
        if text == &self.message[self.content.clone()] {
            Cow::Borrowed(&self.message)
        } else {
            let mut message =
                String::with_capacity(self.message.len() - self.content.len() + text.len());
            message.push_str(&self.message[..self.content.start]);
            message.push_str(text);
            message.push_str(&self.message[self.content.end..]);
            Cow::Owned(message)
        }
    }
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
        self.chunk_message(config, input, zone, at, custom).message
    }

    fn chunk_message(
        &self,
        config: &HindsightConfig,
        input: &RetainItem,
        zone: &TimeZone,
        at: Option<Timestamp>,
        custom: bool,
    ) -> ChunkMessage {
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
        message.push_str("\n\nContent:\n");
        let start = message.len();
        message.push_str(self.text);
        let content_range = start..message.len();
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
        ChunkMessage {
            message,
            content: content_range,
        }
    }
}

pub(super) struct Extractor<'a> {
    pub(super) attachments: Option<&'a super::attachments::AttachmentReader<'a>>,
    pub(super) model: &'a ModelSlot,
    pub(super) permits: &'a Semaphore,
    pub(super) ctx: &'a RequestContext,
    pub(super) budget: &'a Arc<MemoryBudget>,
    pub(super) cpu_slots: &'a Arc<Semaphore>,
}

impl Extractor<'_> {
    pub(super) async fn extract(
        &self,
        chunk: &ChunkPrompt<'_>,
        items: &Arc<[Item]>,
        item_index: usize,
        at: Option<Timestamp>,
    ) -> Result<(Vec<Fact>, TokenUsage, BudgetReservation)> {
        let mut reservation = self.budget.reserve(0)?;
        let item = &items[item_index];
        let Some(prompt) = item.profile.prompt.as_deref() else {
            let fact = Fact::chunk(chunk.text);
            reservation.add(fact.owned_bytes())?;
            return Ok((vec![fact], TokenUsage::default(), reservation));
        };
        let frame = chunk.chunk_message(
            &item.profile.config,
            &item.input,
            &item.zone,
            at,
            prompt.custom,
        );
        let mut todo = vec![Cow::Borrowed(chunk.text)];
        let mut facts = Vec::new();
        let mut usage = TokenUsage::default();
        let mut attachment_offset = 0;
        while let Some(part) = todo.pop() {
            if let Some((mut entries, charge)) = self
                .extract_once(&part, &frame, items, item_index, at, &mut usage)
                .await?
            {
                reservation.merge(charge);
                let offset = facts.len();
                for fact in &mut entries {
                    for (target, _) in &mut fact.causal {
                        *target += offset;
                    }
                    for position in &mut fact.attachment_positions {
                        *position += attachment_offset;
                    }
                }
                attachment_offset += super::chunk::placeholders(&part).count();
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
            fact.attachment_positions = whole.attachment_positions;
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
        text: &str,
        frame: &ChunkMessage,
        items: &Arc<[Item]>,
        item_index: usize,
        at: Option<Timestamp>,
        usage: &mut TokenUsage,
    ) -> Result<Option<(Vec<Fact>, BudgetReservation)>> {
        let item = &items[item_index];
        let prompt = item
            .profile
            .prompt
            .as_ref()
            .ok_or_else(|| Error::BadRequest("Missing retain extraction prompt".into()))?;
        // D-042/D-043: call Rig directly; repair only at the retain boundary.
        let reader = self
            .attachments
            .filter(|_| super::chunk::placeholders(text).next().is_some());
        let slot = reader.map_or(self.model, super::attachments::AttachmentReader::vision);
        if reader.is_some() && slot.vision() == Some(false) {
            return Err(Error::BadRequest(
                "Retain attachments require a vision-capable LLM".into(),
            ));
        }
        let model = slot.model().ok_or_else(|| {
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
        let user = frame.with_content(text);
        let (message, attachment_charge) = self.input_message(reader, frame, text, &user).await?;
        let mut base = slot
            .request(message)
            .preamble(&prompt.system)
            .max_tokens(max_tokens)
            .output_schema(prompt.schema.clone());
        if slot.provider() == LlmProvider::Anthropic {
            base.cache_points.push(CachePoint::System);
        }
        let wire_bytes = attachment_charge
            .as_ref()
            .map(|charge| charge.bytes.saturating_mul(2));
        let mut correction = String::new();
        for attempt in 0..=retries {
            // Rig shares each native message via Arc; retries only clone request metadata.
            let mut request = base.clone();
            let wire_charge = wire_bytes
                .map(|bytes| self.budget.reserve(bytes))
                .transpose()?;
            if !correction.is_empty() {
                request
                    .chat_history
                    .push(Arc::new(Message::user(&correction)));
            }
            let response = tokio::select! {
                () = self.ctx.cancel.cancelled() => return Err(Error::Cancelled),
                result = async {
                    let _permit = self.permits.acquire().await.map_err(|_| Error::Cancelled)?;
                    hs_models::llm::model_call(model, "retain_extract_facts", request).await.map_err(hs_models::llm::classify_provider_error)
                } => result?,
            };
            drop(wire_charge);
            merge_usage(usage, token_usage(&response.usage));
            hs_models::llm::completion_policy(&response)?;
            if response.finish_reason() == Some(FinishReason::Length) {
                return Ok(None);
            }
            let body = response.text();
            let parsed = self
                .parse_reply(body, text, items, item_index, at, prompt)
                .await?;
            if let Some((parsed, reservation)) = parsed {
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

    async fn input_message(
        &self,
        reader: Option<&super::attachments::AttachmentReader<'_>>,
        frame: &ChunkMessage,
        text: &str,
        user: &str,
    ) -> Result<(Message, Option<BudgetReservation>)> {
        if let Some(reader) = reader {
            let (message, charge) = reader
                .message(
                    &user[..frame.content.start],
                    text,
                    &user[frame.content.start + text.len()..],
                    self.budget,
                )
                .await?;
            Ok((message, Some(charge)))
        } else {
            Ok((Message::user(user), None))
        }
    }

    async fn parse_reply(
        &self,
        body: String,
        text: &str,
        items: &Arc<[Item]>,
        item_index: usize,
        at: Option<Timestamp>,
        prompt: &Arc<ExtractionPrompt>,
    ) -> Result<Option<(normalize::Parsed, BudgetReservation)>> {
        // Bound local parsing and buffering immediately after Rig decodes the response.
        let response_charge = self.budget.reserve(body.len().saturating_mul(2))?;
        if body.len() >= hs_core::cpu::CPU_WORK_BYTES {
            let items = Arc::clone(items);
            let text = text.to_owned();
            let prompt = Arc::clone(prompt);
            let budget = Arc::clone(self.budget);
            hs_core::cpu::bounded_cpu(self.cpu_slots, move || {
                let _response = response_charge;
                parse_response(
                    &body,
                    &text,
                    &items[item_index],
                    at,
                    &prompt.expected,
                    &budget,
                )
            })
            .await?
        } else {
            let _response = response_charge;
            parse_response(
                &body,
                text,
                &items[item_index],
                at,
                &prompt.expected,
                self.budget,
            )
        }
    }
}

fn parse_response(
    body: &str,
    text: &str,
    item: &Item,
    at: Option<Timestamp>,
    expected: &[String],
    budget: &Arc<MemoryBudget>,
) -> Result<Option<(normalize::Parsed, BudgetReservation)>> {
    let Some(raw) = parse_envelope(body) else {
        return Ok(None);
    };
    let mut reservation = budget.reserve(0)?;
    let parsed = normalize::parse(&raw, text, item, at, expected, &mut reservation)?;
    Ok(Some((parsed, reservation)))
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
    let split = super::chunk::placeholders(text)
        .find_map(|(start, token, _)| {
            (start < split && split < start + token.len()).then_some(start)
        })
        .unwrap_or(split);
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

    fn normalization_fixture() -> Arc<[Item]> {
        let item: RetainItem =
            serde_json::from_value(json!({"content":"Compiler source","context":"Context"}))
                .unwrap();
        let config = Arc::new(HindsightConfig::default());
        super::super::prepare_items(
            vec![("doc".into(), vec![(0, item)])],
            &config,
            Timestamp::UNIX_EPOCH,
            &[],
            false,
        )
        .unwrap()
        .pop()
        .unwrap()
        .1
    }

    fn borrowed_row_response(
        body: &str,
        item: &Item,
        budget: &Arc<MemoryBudget>,
    ) -> Result<Option<(normalize::Parsed, BudgetReservation)>> {
        #[derive(serde::Deserialize)]
        struct Envelope<'a> {
            #[serde(borrow)]
            facts: Vec<&'a serde_json::value::RawValue>,
        }
        let Ok(envelope) = serde_json::from_str::<Envelope<'_>>(body) else {
            return Ok(None);
        };
        let expected = &item.profile.prompt.as_ref().unwrap().expected;
        let mut reservation = budget.reserve(0)?;
        let parsed = normalize::parse_rows(
            envelope.facts.into_iter().map(|value| {
                Cow::Owned(serde_json::from_str(value.get()).expect("valid benchmark row"))
            }),
            item.text(),
            item,
            None,
            expected,
            &mut reservation,
        )?;
        Ok(Some((parsed, reservation)))
    }

    fn normalization_signature(
        parsed: &normalize::Parsed,
    ) -> (String, usize, usize, std::collections::BTreeSet<String>) {
        (
            format!("{:?}", parsed.facts),
            parsed.malformed,
            parsed.total,
            parsed.foreign_keys.clone(),
        )
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "release-mode retain response worker and borrowed-row normalization benchmark"]
    async fn benchmark_normalization_worker_and_borrowed_rows() {
        use std::time::Instant;
        let items = normalization_fixture();
        let slots = Arc::new(Semaphore::new(4));
        for count in [8, 2000, 8000] {
            let fact = json!({"what":"Compiler works with types and evidence.","when":"N/A","where":"N/A","who":"N/A","why":"N/A","entities":["Compiler","Rust"]});
            let body: Arc<str> = serde_json::to_string(&json!({"facts":vec![fact;count]}))
                .unwrap()
                .into();
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            let mut delays = [Vec::new(), Vec::new(), Vec::new()];
            let reference = parse_response(
                &body,
                items[0].text(),
                &items[0],
                None,
                &items[0].profile.prompt.as_ref().unwrap().expected,
                &MemoryBudget::new(200 * 1024 * 1024),
            )
            .unwrap()
            .unwrap();
            let signature = normalization_signature(&reference.0);
            for trial in 0..7 {
                for which in [trial % 3, (trial + 1) % 3, (trial + 2) % 3] {
                    let budget = MemoryBudget::new(200 * 1024 * 1024);
                    let start = Instant::now();
                    let pulse = tokio::spawn(async move { start.elapsed() });
                    let output = match which {
                        0 => parse_response(
                            &body,
                            items[0].text(),
                            &items[0],
                            None,
                            &items[0].profile.prompt.as_ref().unwrap().expected,
                            &budget,
                        )
                        .unwrap()
                        .unwrap(),
                        1 => {
                            let items = items.clone();
                            let body = body.clone();
                            hs_core::cpu::bounded_cpu_if_large(&slots, body.len(), move || {
                                parse_response(
                                    &body,
                                    items[0].text(),
                                    &items[0],
                                    None,
                                    &items[0].profile.prompt.as_ref().unwrap().expected,
                                    &budget,
                                )
                            })
                            .await
                            .unwrap()
                            .unwrap()
                            .unwrap()
                        }
                        _ => borrowed_row_response(&body, &items[0], &budget)
                            .unwrap()
                            .unwrap(),
                    };
                    times[which].push(start.elapsed());
                    delays[which].push(pulse.await.unwrap());
                    assert_eq!(normalization_signature(&output.0), signature);
                }
            }
            for sample in times.iter_mut().chain(&mut delays) {
                sample.sort_unstable();
            }
            println!(
                "normalize n={count} bytes={}: eager {:?}, bounded {:?}, borrowed rows {:?}; scheduler {:?} -> {:?}",
                body.len(),
                times[0][3],
                times[1][3],
                times[2][3],
                delays[0][3],
                delays[1][3]
            );
        }
    }

    #[tokio::test]
    #[ignore = "release-mode loopback ordered document extraction benchmark"]
    async fn benchmark_document_extraction_overlap() {
        use futures_util::{StreamExt, TryStreamExt, stream};
        use std::time::{Duration, Instant};
        use wiremock::{
            Mock, MockServer, Request, ResponseTemplate,
            matchers::{method, path},
        };
        let provider = MockServer::start().await;
        Mock::given(method("POST")).and(path("/v1/chat/completions"))
            .respond_with(|request: &Request| {
                let source = String::from_utf8_lossy(&request.body);
                let doc = (0..12).find(|id| source.contains(&format!("Compiler document {id}."))).unwrap();
                let content = json!({"facts":[{"what":format!("Fact from document {doc}."),"fact_type":"world"}]}).to_string();
                ResponseTemplate::new(200).set_delay(Duration::from_millis(10 + u64::try_from(doc%3).unwrap()*5))
                    .set_body_json(json!({"id":"fixture","object":"chat.completion","created":0,"model":"fixture",
                        "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}))
            }).mount(&provider).await;
        let config: HindsightConfig = serde_json::from_value(json!({
            "llm":{"provider":"none"},
            "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"}
        })).unwrap();
        let models = hs_models::llm::LlmModels::from_config(&config).unwrap();
        let config = Arc::new(config);
        let groups = (0..12)
            .map(|id| {
                let item =
                    serde_json::from_value(json!({"content":format!("Compiler document {id}.")}))
                        .unwrap();
                (id.to_string(), vec![(id, item)])
            })
            .collect();
        let documents =
            super::super::prepare_items(groups, &config, Timestamp::UNIX_EPOCH, &[], false)
                .unwrap();
        let permits = Semaphore::new(4);
        let slots = Arc::new(Semaphore::new(4));
        let context = RequestContext::default();
        let mut times = [Vec::new(), Vec::new()];
        for trial in 0..5 {
            let mut results = Vec::new();
            for which in [trial % 2, 1 - trial % 2] {
                let start = Instant::now();
                let extracted: Vec<_> = stream::iter(&documents)
                    .map(|(id, items)| {
                        let (models, permits, slots, context) =
                            (&models, &permits, &slots, &context);
                        async move {
                            let budget = MemoryBudget::new(4 * 1024 * 1024);
                            let extractor = Extractor {
                                attachments: None,
                                model: &models.retain,
                                permits,
                                cpu_slots: slots,
                                ctx: context,
                                budget: &budget,
                            };
                            let message = ChunkPrompt {
                                text: items[0].text(),
                                index: 0,
                                total: 1,
                                before: "",
                                after: "",
                            };
                            let (facts, usage, _reservation) =
                                extractor.extract(&message, items, 0, None).await?;
                            Ok::<_, Error>((
                                id.clone(),
                                facts.into_iter().map(|fact| fact.text).collect::<Vec<_>>(),
                                usage.total_tokens,
                            ))
                        }
                    })
                    .buffered(if which == 0 { 1 } else { 4 })
                    .try_collect()
                    .await
                    .unwrap();
                times[which].push(start.elapsed());
                results.push(extracted);
            }
            assert_eq!(results[0], results[1]);
            assert_eq!(
                results[0]
                    .iter()
                    .map(|(id, _, _)| id.clone())
                    .collect::<Vec<_>>(),
                (0..12).map(|id| id.to_string()).collect::<Vec<_>>()
            );
        }
        for sample in &mut times {
            sample.sort_unstable();
        }
        println!(
            "12 independent document extractions with ordered consumption: serial {:?}, bounded overlap {:?}",
            times[0][2], times[1][2]
        );
    }

    #[test]
    fn cached_extraction_prompts_match_uncached_and_respect_customization() {
        for mode in ["concise", "verbose", "verbatim"] {
            for flags in 0..8 {
                let config = HindsightConfig {
                    retain_extraction_mode: mode.into(),
                    retain_extract_causal_links: flags & 1 != 0,
                    entities_allow_free_form: flags & 2 != 0,
                    retain_optional_fact_dimensions: flags & 4 != 0,
                    ..Default::default()
                };
                let labels = normalize::LabelRules::compile(None);
                let expected = ExtractionPrompt::build(&config, &labels).unwrap().unwrap();
                let shared = ExtractionPrompt::shared(&config, &labels).unwrap().unwrap();
                assert_eq!(shared.system, expected.system);
                assert_eq!(shared.schema, expected.schema);
                assert_eq!(shared.expected, expected.expected);
                assert!(Arc::ptr_eq(
                    &shared,
                    &ExtractionPrompt::shared(&config, &labels).unwrap().unwrap()
                ));
            }
        }
        let labels = normalize::LabelRules::compile(None);
        for custom in [false, true] {
            let config = if custom {
                HindsightConfig {
                    retain_extraction_mode: "custom".into(),
                    retain_custom_instructions: Some("Keep names verbatim.".into()),
                    ..Default::default()
                }
            } else {
                HindsightConfig {
                    llm_output_language: Some("French".into()),
                    ..Default::default()
                }
            };
            let expected = ExtractionPrompt::build(&config, &labels).unwrap().unwrap();
            let shared = ExtractionPrompt::shared(&config, &labels).unwrap().unwrap();
            assert_eq!(shared.system, expected.system);
            assert_eq!(shared.schema, expected.schema);
            assert!(!Arc::ptr_eq(
                &shared,
                &ExtractionPrompt::shared(&config, &labels).unwrap().unwrap()
            ));
        }
    }

    #[test]
    #[ignore = "release-mode retain profile prompt cache benchmark"]
    fn benchmark_extraction_prompt_cache() {
        use std::{hint::black_box, time::Instant};
        for mode in ["concise", "verbose", "verbatim"] {
            let config = HindsightConfig {
                retain_extraction_mode: mode.into(),
                ..Default::default()
            };
            let labels = normalize::LabelRules::compile(None);
            let warm = ExtractionPrompt::shared(&config, &labels).unwrap().unwrap();
            let baseline = ExtractionPrompt::build(&config, &labels).unwrap().unwrap();
            assert_eq!(warm.system, baseline.system);
            assert_eq!(warm.schema, baseline.schema);
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..7 {
                for which in [round % 2, 1 - round % 2] {
                    let start = Instant::now();
                    for _ in 0..2000 {
                        if which == 0 {
                            black_box(
                                ExtractionPrompt::build(black_box(&config), &labels).unwrap(),
                            );
                        } else {
                            black_box(
                                ExtractionPrompt::shared(black_box(&config), &labels).unwrap(),
                            );
                        }
                    }
                    times[which].push(start.elapsed());
                }
            }
            for samples in &mut times {
                samples.sort_unstable();
            }
            println!(
                "retain {mode}, 2000 profiles: build {:?}, shared {:?}",
                times[0][3], times[1][3]
            );
        }
    }

    #[test]
    fn retained_prompt_framing_matches_recursively_shortened_content() {
        let config = HindsightConfig {
            retain_chunk_context_tokens: 3,
            ..Default::default()
        };
        let input: RetainItem = serde_json::from_value(
            json!({"content":"full source","context":"caller","metadata":{"a":"value"}}),
        )
        .unwrap();
        let zone = TimeZone::UTC;
        let chunk = ChunkPrompt {
            text: "Full source.",
            index: 2,
            total: 8,
            before: "Old preceding material here.",
            after: "Following material here.",
        };
        let frame = chunk.chunk_message(&config, &input, &zone, None, false);
        for text in [chunk.text, "shorter", "", "Unicode 中華"] {
            let expected =
                ChunkPrompt { text, ..chunk }.user_message(&config, &input, &zone, None, false);
            assert_eq!(frame.with_content(text), expected);
        }
    }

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
