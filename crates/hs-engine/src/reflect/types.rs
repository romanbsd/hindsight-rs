//! Reflect request, evidence, and trace contracts.
use hs_core::types::{Budget, Directive, FactType, JsonObject, MemoryId, TagGroup, TagsMatch};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};

use crate::recall::{Attachment, RecallResult};

/// The read-only reflect request. Visible answer length is independent of the
/// provider's completion limit.
// Independent REST and internal operation flags.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ReflectRequest {
    pub query: String,
    pub context: Option<String>,
    pub budget: Budget,
    pub max_tokens: i64,
    pub include: ReflectInclude,
    pub response_schema: Option<JsonObject>,
    pub tags: Option<Vec<String>>,
    pub tags_match: TagsMatch,
    pub tag_groups: Option<Vec<TagGroup>>,
    pub apply_all_directives: bool,
    pub fact_types: Option<Vec<FactType>>,
    pub exclude_mental_models: bool,
    pub exclude_mental_model_ids: Option<Vec<String>>,
    pub abstain: bool,
    pub reflect_search_observations_max_tokens: Option<i64>,
    pub reflect_search_observations_include_entities: Option<bool>,
    pub reflect_search_mental_models_max_tokens: Option<i64>,
    #[serde(skip)]
    pub recall_include_chunks: Option<bool>,
    #[serde(skip)]
    pub recall_max_tokens: Option<i64>,
    #[serde(skip)]
    pub recall_chunks_max_tokens: Option<i64>,
    #[serde(skip)]
    pub created_after: Option<Timestamp>,
    #[serde(skip)]
    pub created_before: Option<Timestamp>,
    /// Internal refresh callers request the markdown-document done payload.
    #[serde(skip)]
    pub answer_as_document: bool,
}

impl Default for ReflectRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            context: None,
            budget: Budget::Low,
            max_tokens: 4096,
            include: ReflectInclude::default(),
            response_schema: None,
            tags: None,
            tags_match: TagsMatch::Any,
            tag_groups: None,
            apply_all_directives: false,
            fact_types: None,
            exclude_mental_models: false,
            exclude_mental_model_ids: None,
            abstain: false,
            reflect_search_observations_max_tokens: None,
            reflect_search_observations_include_entities: None,
            reflect_search_mental_models_max_tokens: None,
            recall_include_chunks: None,
            recall_max_tokens: None,
            recall_chunks_max_tokens: None,
            created_after: None,
            created_before: None,
            answer_as_document: false,
        }
    }
}

impl ReflectRequest {
    pub(super) fn fact_types(&self) -> &[FactType] {
        self.fact_types.as_deref().unwrap_or(&[
            FactType::World,
            FactType::Experience,
            FactType::Observation,
        ])
    }

    pub(super) fn recall_fact_types(&self) -> Vec<FactType> {
        let mut types = Vec::new();
        for &fact_type in self.fact_types() {
            if fact_type != FactType::Observation && !types.contains(&fact_type) {
                types.push(fact_type);
            }
        }
        types
    }

    pub(super) fn excluded_pages(&self) -> &[String] {
        self.exclude_mental_model_ids.as_deref().unwrap_or_default()
    }

    #[must_use]
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ReflectInclude {
    pub facts: Option<FactsInclude>,
    pub tool_calls: Option<ToolCallsInclude>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
pub struct FactsInclude {}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ToolCallsInclude {
    pub output: bool,
}
impl Default for ToolCallsInclude {
    fn default() -> Self {
        Self { output: true }
    }
}

/// Reflect's complete answer and optional supporting information.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReflectResponse {
    pub text: String,
    pub abstained: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub based_on: Option<BasedOn>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_output: Option<JsonObject>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_output_error: Option<String>,
    pub usage: ReflectUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<ReflectTrace>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BasedOn {
    pub memories: Vec<ReflectFact>,
    pub mental_models: Vec<MentalModelEvidence>,
    pub directives: Vec<DirectiveEvidence>,
}

/// A memory cited by the answer, using the reflect API's evidence fields.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReflectFact {
    pub id: MemoryId,
    pub text: String,
    #[serde(rename = "type")]
    pub fact_type: FactType,
    pub context: Option<String>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub document_id: Option<String>,
    pub chunk_id: Option<String>,
    pub tags: Vec<String>,
    pub metadata: JsonObject,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
}

impl From<&RecallResult> for ReflectFact {
    fn from(fact: &RecallResult) -> Self {
        Self {
            id: fact.id,
            text: fact.text.clone(),
            fact_type: fact.fact_type,
            context: fact.context.clone(),
            occurred_start: fact.occurred_start,
            occurred_end: fact.occurred_end,
            mentioned_at: fact.mentioned_at,
            document_id: fact.document_id.clone(),
            chunk_id: fact.chunk_id.clone(),
            tags: fact.tags.clone(),
            metadata: fact.metadata.clone(),
            attachments: fact.attachments.clone(),
        }
    }
}

impl From<RecallResult> for ReflectFact {
    fn from(fact: RecallResult) -> Self {
        Self {
            id: fact.id,
            text: fact.text,
            fact_type: fact.fact_type,
            context: fact.context,
            occurred_start: fact.occurred_start,
            occurred_end: fact.occurred_end,
            mentioned_at: fact.mentioned_at,
            document_id: fact.document_id,
            chunk_id: fact.chunk_id,
            tags: fact.tags,
            metadata: fact.metadata,
            attachments: fact.attachments,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MentalModelEvidence {
    pub id: String,
    pub text: String,
    pub context: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DirectiveEvidence {
    pub id: String,
    pub name: String,
    pub content: String,
}

impl From<Directive> for DirectiveEvidence {
    fn from(directive: Directive) -> Self {
        Self {
            id: directive.id.to_string(),
            name: directive.name,
            content: directive.content,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ReflectUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    pub cached_tokens: u64,
    pub thoughts_tokens: u64,
}

impl ReflectUsage {
    pub(super) fn from_completion(reply: &hs_models::llm::CompletionResponse) -> Self {
        let usage = reply.usage;
        let input_tokens = usage.input_tokens.unwrap_or_default();
        let thoughts_tokens = usage.reasoning_tokens.unwrap_or_default();
        let output_tokens = usage
            .output_tokens
            .unwrap_or_default()
            .saturating_sub(thoughts_tokens);
        Self {
            input_tokens,
            output_tokens,
            total_tokens: input_tokens.saturating_add(output_tokens),
            thoughts_tokens,
            cached_tokens: usage.cached_input_tokens.unwrap_or_default(),
        }
    }
    pub(crate) fn accumulate_completion(&mut self, reply: &hs_models::llm::CompletionResponse) {
        self.accumulate(Self::from_completion(reply));
    }
    pub(super) fn accumulate(&mut self, usage: Self) {
        self.input_tokens = self.input_tokens.saturating_add(usage.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(usage.output_tokens);
        self.total_tokens = self.total_tokens.saturating_add(usage.total_tokens);
        self.thoughts_tokens = self.thoughts_tokens.saturating_add(usage.thoughts_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(usage.cached_tokens);
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReflectTrace {
    pub tool_calls: Vec<ReflectToolCall>,
    pub llm_calls: Vec<ReflectLlmCall>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReflectToolCall {
    pub tool: String,
    pub input: JsonObject,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<JsonObject>,
    pub duration_ms: u64,
    pub iteration: usize,
    pub started_at_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReflectLlmCall {
    pub scope: String,
    pub duration_ms: u64,
    pub started_at_ms: i64,
}
