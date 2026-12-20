use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
};

use hs_core::{
    Error, Result,
    config::{HindsightConfig, ObservationScopes},
    types::{JsonObject, MemoryId, OperationId, TokenUsage},
};
use jiff::{Timestamp, tz::TimeZone};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Source material for a retain operation.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// Ordered inline text and base64 attachments.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Image {
        source: AttachmentSource,
    },
    File {
        source: AttachmentSource,
        filename: Option<String>,
    },
}

/// Encoded attachment content accepted at the retain boundary.
#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum AttachmentSource {
    Base64 { media_type: String, data: String },
}
impl std::fmt::Debug for AttachmentSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self::Base64 { media_type, data } = self;
        f.debug_struct("Base64Attachment")
            .field("media_type", media_type)
            .field("encoded_bytes", &data.len())
            .finish()
    }
}

impl Content {
    pub(super) fn into_text(self) -> Result<String> {
        match self {
            Self::Text(text) => Ok(clean(text)),
            Self::Blocks(blocks) => {
                let mut texts = Vec::with_capacity(blocks.len());
                for block in blocks {
                    match block {
                        ContentBlock::Text { text } => texts.push(clean(text)),
                        ContentBlock::Image { .. } | ContentBlock::File { .. } => {
                            return Err(Error::BadRequest(
                                "Attachments must be canonicalized before text extraction".into(),
                            ));
                        }
                    }
                }
                Ok(texts.concat())
            }
        }
    }
}

pub(super) use hs_core::prompt::sanitize_text as clean;

/// How to timestamp newly retained facts.
#[derive(Clone, Debug, Default)]
pub enum TimestampArg {
    #[default]
    Now,
    At(String),
    Unset,
}

impl<'de> Deserialize<'de> for TimestampArg {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(match Option::<String>::deserialize(deserializer)? {
            Some(value) if value == "unset" => Self::Unset,
            Some(value) if !value.is_empty() => Self::At(value),
            _ => Self::Now,
        })
    }
}

impl Serialize for TimestampArg {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Now => serializer.serialize_none(),
            Self::At(value) => serializer.serialize_str(value),
            Self::Unset => serializer.serialize_str("unset"),
        }
    }
}

impl TimestampArg {
    pub(super) fn resolve(&self, now: Timestamp, zone: &TimeZone) -> Result<Option<Timestamp>> {
        Ok(match self {
            Self::Now => Some(now),
            Self::At(raw) => Some(hs_core::time::parse_iso(raw, zone)?),
            Self::Unset => None,
        })
    }
}

/// A caller-supplied entity associated with the extracted facts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EntityInput {
    pub text: String,
}

/// How to update an existing document.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateMode {
    #[default]
    Replace,
    Append,
}

const fn yes() -> bool {
    true
}

/// An input item and its retain metadata.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RetainItem {
    pub content: Content,
    #[serde(default)]
    pub timestamp: TimestampArg,
    pub context: Option<String>,
    pub metadata: Option<BTreeMap<String, String>>,
    pub document_id: Option<String>,
    pub entities: Option<Vec<EntityInput>>,
    #[serde(default = "yes")]
    pub resolve_entities: bool,
    pub tags: Option<Vec<String>>,
    pub observation_scopes: Option<ObservationScopes>,
    pub strategy: Option<String>,
    pub update_mode: Option<UpdateMode>,
}

// D-069: the worker wire uses event_date; absent means now and JSON null means unset.
#[derive(Serialize)]
#[serde(remote = "RetainItem")]
struct QueuedItem {
    content: Content,
    #[serde(
        rename = "event_date",
        skip_serializing_if = "is_now",
        serialize_with = "serialize_event"
    )]
    timestamp: TimestampArg,
    context: Option<String>,
    metadata: Option<BTreeMap<String, String>>,
    document_id: Option<String>,
    entities: Option<Vec<EntityInput>>,
    resolve_entities: bool,
    tags: Option<Vec<String>>,
    observation_scopes: Option<ObservationScopes>,
    strategy: Option<String>,
    update_mode: Option<UpdateMode>,
}

fn is_now(value: &TimestampArg) -> bool {
    matches!(value, TimestampArg::Now)
}

fn serialize_event<S: serde::Serializer>(
    value: &TimestampArg,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    match value {
        TimestampArg::Now | TimestampArg::Unset => serializer.serialize_none(),
        TimestampArg::At(text) => serializer.serialize_str(text),
    }
}

#[derive(Serialize)]
pub(super) struct QueuedItemRef<'a>(#[serde(with = "QueuedItem")] pub(super) &'a RetainItem);

#[derive(Deserialize)]
pub(super) struct QueuedItemInput {
    #[serde(flatten)]
    item: RetainItem,
    #[serde(default)]
    event_date: QueuedEvent,
}

#[derive(Default)]
enum QueuedEvent {
    #[default]
    Missing,
    Present(TimestampArg),
}

impl<'de> Deserialize<'de> for QueuedEvent {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let timestamp = match Option::<String>::deserialize(deserializer)?.as_deref() {
            None | Some("unset") => TimestampArg::Unset,
            Some("") => TimestampArg::Now,
            Some(text) => TimestampArg::At(text.into()),
        };
        Ok(Self::Present(timestamp))
    }
}

impl QueuedItemInput {
    pub(super) fn into_item(self) -> RetainItem {
        let mut item = self.item;
        if let QueuedEvent::Present(timestamp) = self.event_date {
            item.timestamp = timestamp;
        }
        item
    }
}

#[derive(Deserialize)]
pub(super) struct QueuedTask {
    pub(super) contents: Vec<QueuedItemInput>,
    pub(super) document_tags: Option<Vec<String>>,
}

/// Request-level context shared by a batch.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RetainOptions {
    pub document_tags: Option<Vec<String>>,
    pub operation_id: Option<OperationId>,
}

/// Result in the same item order as the request.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RetainOutcome {
    pub unit_ids: Vec<Vec<MemoryId>>,
    pub usage: TokenUsage,
    pub processed_content_tokens: Option<u64>,
}

pub(super) fn effective_tags(input: &RetainItem, document_tags: &[String]) -> Vec<String> {
    document_tags
        .iter()
        .chain(input.tags.iter().flatten())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(super) fn effective_scopes<'a>(
    input: &'a RetainItem,
    config: &'a HindsightConfig,
) -> Option<&'a ObservationScopes> {
    input
        .observation_scopes
        .as_ref()
        .or(config.default_observation_scopes.as_ref())
}

pub(super) struct Item {
    pub(super) index: usize,
    pub(super) input: RetainItem,
    pub(super) profile: Arc<super::RetainProfile>,
    pub(super) zone: TimeZone,
    pub(super) at: Option<Timestamp>,
    pub(super) metadata: JsonObject,
    pub(super) tags: Vec<String>,
    pub(super) scopes: Option<Value>,
    pub(super) shared_storage_bytes: usize,
    pub(super) tag_bytes: usize,
    pub(super) recovery_params: OnceLock<Value>,
}

impl Item {
    pub(super) fn new(
        index: usize,
        input: RetainItem,
        profile: Arc<super::RetainProfile>,
        zone: TimeZone,
        at: Option<Timestamp>,
        document_tags: &[String],
    ) -> Result<Self> {
        let metadata = input
            .metadata
            .iter()
            .flatten()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        let tags = effective_tags(&input, document_tags);
        let scopes = effective_scopes(&input, &profile.config)
            .map(serde_json::to_value)
            .transpose()
            .map_err(anyhow::Error::from)?;
        let shared_storage_bytes = serde_json::to_vec(&(&metadata, &scopes, &input.context))
            .map_err(anyhow::Error::from)?
            .len();
        let tag_bytes = serde_json::to_vec(&tags)
            .map_err(anyhow::Error::from)?
            .len();
        Ok(Self {
            index,
            input,
            profile,
            zone,
            at,
            metadata,
            tags,
            scopes,
            shared_storage_bytes,
            tag_bytes,
            recovery_params: OnceLock::new(),
        })
    }

    pub(super) fn effective_scopes(&self) -> Option<&ObservationScopes> {
        effective_scopes(&self.input, &self.profile.config)
    }

    pub(super) fn context_tokens(&self) -> usize {
        self.profile
            .config
            .tokenizer_encoding
            .count(self.input.context.as_deref().unwrap_or_default())
    }

    pub(super) fn text(&self) -> &str {
        // Item is constructed only after sanitize_item has converted content to text.
        match &self.input.content {
            Content::Text(text) => text,
            Content::Blocks(_) => unreachable!("prepared retain item has text content"),
        }
    }
}

pub(super) fn merge_usage(usage: &mut TokenUsage, more: TokenUsage) {
    usage.input_tokens = usage.input_tokens.saturating_add(more.input_tokens);
    usage.output_tokens = usage.output_tokens.saturating_add(more.output_tokens);
    usage.total_tokens = usage.total_tokens.saturating_add(more.total_tokens);
    merge_optional(&mut usage.cached_tokens, more.cached_tokens);
    merge_optional(&mut usage.thoughts_tokens, more.thoughts_tokens);
}

fn merge_optional(sum: &mut Option<u64>, more: Option<u64>) {
    if let Some(more) = more {
        *sum = Some(sum.unwrap_or_default().saturating_add(more));
    }
}

pub(super) use crate::engine::positive;
