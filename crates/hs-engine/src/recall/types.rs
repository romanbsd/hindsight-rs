//! Recall request and response contract.
use std::collections::BTreeMap;

use hs_core::types::{Budget, FactType, JsonObject, MemoryId, TagGroup, TagsMatch};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Public recall options, with defaults matching the REST endpoint.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct RecallRequest {
    pub query: String,
    pub types: Option<Vec<String>>,
    pub prefer_observations: Option<bool>,
    pub rerank: Option<RerankOptions>,
    pub budget: Budget,
    pub max_tokens: i64,
    pub trace: bool,
    pub query_timestamp: Option<String>,
    pub include: IncludeOptions,
    pub tags: Option<Vec<String>>,
    pub tags_match: TagsMatch,
    pub tag_groups: Option<Vec<TagGroup>>,
    pub min_scores: Option<MinScores>,
    pub temporal_window: Option<TemporalWindow>,
    /// Internal recall calls may bypass neural reranking.
    #[serde(skip)]
    pub reranking: Reranking,
    #[serde(skip)]
    pub created_after: Option<Timestamp>,
    #[serde(skip)]
    pub created_before: Option<Timestamp>,
    #[serde(skip)]
    pub query_embedding: Option<Vec<f32>>,
}

impl Default for RecallRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            types: None,
            prefer_observations: None,
            rerank: None,
            budget: Budget::Mid,
            max_tokens: 4096,
            trace: false,
            query_timestamp: None,
            include: IncludeOptions::default(),
            tags: None,
            tags_match: TagsMatch::Any,
            tag_groups: None,
            min_scores: None,
            temporal_window: None,
            reranking: Reranking::CrossEncoder,
            created_after: None,
            created_before: None,
            query_embedding: None,
        }
    }
}

impl RecallRequest {
    #[must_use]
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Reranking {
    #[default]
    CrossEncoder,
    Rrf,
    Interleave,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct RerankOptions {
    pub prune: Option<bool>,
    pub dedup: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct MinScores {
    pub semantic: Option<f64>,
    pub keyword: Option<f64>,
    pub reranker: Option<f64>,
    pub r#final: Option<f64>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TemporalWindow {
    #[serde(deserialize_with = "parse_timestamp")]
    pub start: Timestamp,
    #[serde(deserialize_with = "parse_timestamp")]
    pub end: Timestamp,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct IncludeOptions {
    pub entities: Option<EntityIncludeOptions>,
    pub chunks: Option<ChunkIncludeOptions>,
    pub source_facts: Option<SourceFactsIncludeOptions>,
}

impl Default for IncludeOptions {
    fn default() -> Self {
        Self {
            entities: Some(EntityIncludeOptions::default()),
            chunks: None,
            source_facts: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EntityIncludeOptions {
    pub max_tokens: i64,
}
impl Default for EntityIncludeOptions {
    fn default() -> Self {
        Self { max_tokens: 500 }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ChunkIncludeOptions {
    pub max_tokens: i64,
}
impl Default for ChunkIncludeOptions {
    fn default() -> Self {
        Self { max_tokens: 8192 }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceFactsIncludeOptions {
    pub max_tokens: i64,
    pub max_tokens_per_observation: i64,
}
impl Default for SourceFactsIncludeOptions {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            max_tokens_per_observation: -1,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RecallResponse {
    pub results: Vec<RecallResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<JsonObject>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entities: Option<BTreeMap<String, EntityState>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunks: Option<BTreeMap<String, ChunkData>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_facts: Option<BTreeMap<MemoryId, RecallResult>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_facts_truncated: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecallResult {
    pub id: MemoryId,
    pub text: String,
    #[serde(rename = "type")]
    pub fact_type: FactType,
    pub entities: Option<Vec<String>>,
    pub context: Option<String>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub document_id: Option<String>,
    pub metadata: JsonObject,
    pub chunk_id: Option<String>,
    pub tags: Vec<String>,
    pub source_fact_ids: Option<Vec<MemoryId>>,
    pub proof_count: Option<i32>,
    pub scores: Option<RecallScores>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub attachments: Vec<Attachment>,
}

impl RecallResult {
    /// Common owned fact projection used by recall and reflect expansion.
    pub(crate) fn from_fact(
        id: MemoryId,
        fact_type: FactType,
        chunk_id: Option<String>,
        tags: Vec<String>,
        fact: hs_store::recall::RecallHydratedFact,
    ) -> Self {
        Self {
            id,
            text: fact.text,
            fact_type,
            entities: None,
            context: fact.context,
            occurred_start: fact.occurred_start,
            occurred_end: fact.occurred_end,
            mentioned_at: fact.mentioned_at,
            document_id: fact.document_id,
            metadata: fact.metadata,
            chunk_id,
            tags,
            source_fact_ids: None,
            proof_count: None,
            scores: None,
            attachments: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct RecallScores {
    pub r#final: f64,
    pub reranker: Option<f64>,
    pub semantic: Option<f64>,
    pub keyword: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntityState {
    pub entity_id: Uuid,
    pub canonical_name: String,
    pub observations: Vec<EntityObservation>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntityObservation {
    pub text: String,
    pub mentioned_at: Option<Timestamp>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkData {
    pub id: String,
    pub text: String,
    pub chunk_index: i32,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub attachments: Vec<Attachment>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Attachment {
    pub id: String,
    pub hash: String,
    pub kind: String,
    pub media_type: String,
    pub byte_size: i64,
    pub filename: Option<String>,
    pub url: String,
}

fn parse_timestamp<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Timestamp, D::Error> {
    let text = String::deserialize(de)?;
    hs_core::time::parse_iso(&text, &jiff::tz::TimeZone::UTC).map_err(serde::de::Error::custom)
}
