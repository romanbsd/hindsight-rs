//! Shared domain types and PostgreSQL row shapes.

use std::fmt;

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

pub type BankId = String;
pub type DocumentId = String;
/// A chunk ID has the form `{bank_id}_{document_id}_{chunk_index}`.
pub type ChunkId = String;
pub type MemoryId = Uuid;
pub type EntityId = Uuid;
pub type OperationId = Uuid;
pub type JsonObject = Map<String, Value>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FactType {
    World,
    Experience,
    Observation,
}

impl FactType {
    /// Return the lowercase value stored in the text column and used on the wire.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Experience => "experience",
            Self::Observation => "observation",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TagsMatch {
    #[default]
    Any,
    All,
    AnyStrict,
    AllStrict,
    Exact,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "lowercase")]
pub enum TagResolution {
    #[default]
    Exact,
    Fuzzy,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(untagged)]
pub enum TagGroup {
    Leaf {
        tags: Vec<String>,
        #[serde(default = "strict_leaf_match")]
        r#match: TagsMatch,
        #[serde(default, skip_serializing_if = "is_exact")]
        resolve: TagResolution,
    },
    And {
        and: Vec<TagGroup>,
    },
    Or {
        or: Vec<TagGroup>,
    },
    Not {
        not: Box<TagGroup>,
    },
}

/// Maximum compound predicate nodes, shared with storage query batching.
pub const MAX_TAG_FILTER_NODES: usize = 1024;

impl TagGroup {
    /// Validate the nesting and node count of a compound predicate.
    /// # Errors
    /// Rejects predicates too complex for storage or in-memory evaluation.
    pub fn validate_groups(groups: &[Self]) -> crate::Result<()> {
        let mut budget = MAX_TAG_FILTER_NODES;
        for group in groups {
            group.validate_group(0, &mut budget)?;
        }
        Ok(())
    }

    /// Validate the shape and exact resolution required by trusted scopes.
    /// # Errors
    /// Rejects overly complex or fuzzy predicates.
    pub fn validate_trusted_groups(groups: &[Self]) -> crate::Result<()> {
        Self::validate_groups(groups)?;
        if !groups.iter().all(Self::is_exact) {
            return Err(crate::Error::BadRequest(
                "Trusted read scopes require exact tag resolution".into(),
            ));
        }
        Ok(())
    }

    fn validate_group(&self, depth: usize, budget: &mut usize) -> crate::Result<()> {
        if depth > 32 || *budget == 0 {
            return Err(crate::Error::BadRequest("Tag filter is too complex".into()));
        }
        *budget -= 1;
        match self {
            Self::Leaf { .. } => Ok(()),
            Self::Not { not } => not.validate_group(depth + 1, budget),
            Self::And { and: children } | Self::Or { or: children } => children
                .iter()
                .try_for_each(|child| child.validate_group(depth + 1, budget)),
        }
    }

    /// Whether every leaf uses exact tag resolution.
    #[must_use]
    pub fn is_exact(&self) -> bool {
        match self {
            Self::Leaf { resolve, .. } => *resolve == TagResolution::Exact,
            Self::And { and: groups } | Self::Or { or: groups } => {
                groups.iter().all(Self::is_exact)
            }
            Self::Not { not } => not.is_exact(),
        }
    }
}

const fn strict_leaf_match() -> TagsMatch {
    TagsMatch::AnyStrict
}

// Serde requires a predicate that takes a reference.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_exact(resolve: &TagResolution) -> bool {
    *resolve == TagResolution::Exact
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Budget {
    Low,
    Mid,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkType {
    Temporal,
    Semantic,
    Entity,
    Causes,
    CausedBy,
    Enables,
    Prevents,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OperationStatus {
    Pending,
    Processing,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Disposition {
    pub skepticism: u8,
    pub literalism: u8,
    pub empathy: u8,
}

impl Default for Disposition {
    fn default() -> Self {
        Self {
            skepticism: 3,
            literalism: 3,
            empathy: 3,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    pub cached_tokens: Option<u64>,
    pub thoughts_tokens: Option<u64>,
}

/// A row from `memory_units`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryUnit {
    pub id: MemoryId,
    pub bank_id: BankId,
    pub document_id: Option<DocumentId>,
    pub text: String,
    pub embedding: Option<Vec<f32>>,
    pub context: Option<String>,
    pub event_date: Option<Timestamp>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub fact_type: FactType,
    pub metadata: JsonObject,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub chunk_id: Option<ChunkId>,
    pub tags: Vec<String>,
    pub proof_count: Option<i32>,
    pub source_memory_ids: Option<Vec<MemoryId>>,
    pub consolidated_at: Option<Timestamp>,
    pub observation_scopes: Option<Value>,
    pub text_signals: Option<String>,
    pub search_vector: Option<String>,
    pub consolidation_failed_at: Option<Timestamp>,
    pub edited_at: Option<Timestamp>,
    pub attachment_ids: Vec<String>,
    pub consolidation_outage_failures: Option<i32>,
    pub consolidation_outage_at: Option<Timestamp>,
}

/// A row from `banks`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bank {
    pub bank_id: BankId,
    pub name: Option<String>,
    pub disposition: Disposition,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub mission: Option<String>,
    pub last_consolidated_at: Option<Timestamp>,
    pub mission_changed_at: Option<Timestamp>,
    pub config: JsonObject,
    pub internal_id: Uuid,
    pub kind: String,
}

/// A row from `documents`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub id: DocumentId,
    pub bank_id: BankId,
    pub original_text: Option<String>,
    pub content_hash: Option<String>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub retain_params: Option<Value>,
    pub tags: Vec<String>,
    pub file_storage_key: Option<String>,
    pub file_original_name: Option<String>,
    pub file_content_type: Option<String>,
}

/// A row from `chunks`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub chunk_id: ChunkId,
    pub document_id: DocumentId,
    pub bank_id: BankId,
    pub chunk_index: i32,
    pub chunk_text: String,
    pub created_at: Timestamp,
    pub content_hash: Option<String>,
}

/// A row from `entities`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub id: EntityId,
    pub canonical_name: String,
    pub bank_id: BankId,
    pub metadata: JsonObject,
    pub first_seen: Timestamp,
    pub last_seen: Timestamp,
    pub mention_count: i32,
    pub entity_kind: String,
}

/// A row from `memory_links`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryLink {
    pub from_unit_id: MemoryId,
    pub to_unit_id: MemoryId,
    pub link_type: LinkType,
    pub entity_id: Option<EntityId>,
    pub weight: f64,
    pub created_at: Timestamp,
    pub bank_id: BankId,
}

/// A row from `mental_models`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MentalModel {
    pub id: String,
    pub bank_id: BankId,
    pub name: String,
    pub source_query: String,
    pub content: String,
    pub embedding: Option<Vec<f32>>,
    pub tags: Option<Vec<String>>,
    pub last_refreshed_at: Timestamp,
    pub created_at: Timestamp,
    pub search_vector: Option<String>,
    pub reflect_response: Option<Value>,
    pub max_tokens: i32,
    pub trigger: Value,
    pub last_refreshed_source_query: Option<String>,
    pub structured_content: Option<Value>,
    pub subtype: String,
    pub description: String,
    pub entity_id: Option<EntityId>,
    pub observations: Option<Value>,
    pub links: Option<Vec<String>>,
    pub last_updated: Option<Timestamp>,
    pub last_memory_seen_at: Option<Timestamp>,
    pub last_refresh_failed_at: Option<Timestamp>,
    pub last_full_refreshed_at: Option<Timestamp>,
}

/// A row from `directives`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Directive {
    pub id: Uuid,
    pub bank_id: BankId,
    pub name: String,
    pub content: String,
    pub priority: i32,
    pub is_active: bool,
    pub tags: Option<Vec<String>>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// A row from `async_operations`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AsyncOperation {
    pub operation_id: OperationId,
    pub bank_id: BankId,
    pub operation_type: String,
    pub status: OperationStatus,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub completed_at: Option<Timestamp>,
    pub error_message: Option<String>,
    pub result_metadata: JsonObject,
    pub worker_id: Option<String>,
    pub claimed_at: Option<Timestamp>,
    pub retry_count: i32,
    pub task_payload: Option<Value>,
    pub next_retry_at: Option<Timestamp>,
    pub serialization_key: Option<String>,
}

/// A row from `webhooks`.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Webhook {
    pub id: Uuid,
    pub bank_id: Option<BankId>,
    pub url: String,
    pub secret: Option<String>,
    pub event_types: Vec<String>,
    pub enabled: bool,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub http_config: JsonObject,
}

impl fmt::Debug for Webhook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Webhook")
            .field("id", &self.id)
            .field("enabled", &self.enabled)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn typed_values_follow_the_wire_format() {
        assert_eq!(
            serde_json::to_value(LinkType::CausedBy).unwrap(),
            "caused_by"
        );
        assert_eq!(
            serde_json::to_value(FactType::Experience).unwrap(),
            "experience"
        );
        assert_eq!(
            serde_json::to_value(OperationStatus::Cancelled).unwrap(),
            "cancelled"
        );
        let group: TagGroup = serde_json::from_value(
            json!({"and": [{"tags": ["work"]}, {"not": {"tags": ["private"]}}]}),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(group).unwrap(),
            json!({"and": [{"tags": ["work"], "match": "any_strict"}, {"not": {"tags": ["private"], "match": "any_strict"}}]})
        );
        assert_eq!(TagsMatch::default(), TagsMatch::Any);
        assert_eq!(
            serde_json::to_value(Disposition::default()).unwrap(),
            json!({"skepticism": 3, "literalism": 3, "empathy": 3})
        );
    }
}
