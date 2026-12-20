//! Previous owned recall projection, retained for release comparisons only.
use super::ToolOutput;
use crate::{ApiResult, memory::wire::entity_states};
use hs_core::{
    Error,
    time::isoformat_zoned,
    types::{FactType, JsonObject, MemoryId},
};
use hs_engine::recall::{
    Attachment, ChunkData, EntityState, RecallResponse, RecallResult, RecallScores,
};
use hs_engine::reflect::{
    DirectiveEvidence, MentalModelEvidence, ReflectFact, ReflectLlmCall, ReflectResponse,
    ReflectToolCall, ReflectUsage,
};
use jiff::{Timestamp, tz::TimeZone};
use serde::{Serialize, Serializer};
use std::{
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

enum TimeText {
    Owned(String),
    Shared(Rc<str>),
}

impl Serialize for TimeText {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(match self {
            Self::Owned(text) => text,
            Self::Shared(text) => text,
        })
    }
}

struct Contexts {
    refs: HashMap<String, String>,
    timezone: TimeZone,
    times: HashMap<Timestamp, Rc<str>>,
    cache_times: bool,
}

impl Contexts {
    fn timestamp(&mut self, timestamp: Option<Timestamp>) -> Option<TimeText> {
        timestamp.map(|value| {
            if self.cache_times {
                if let Some(text) = self.times.get(&value) {
                    return TimeText::Shared(Rc::clone(text));
                }
                // Bound the cache even for responses with entirely distinct times.
                if self.times.len() < 64 {
                    let text: Rc<str> = isoformat_zoned(value, &self.timezone).into();
                    self.times.insert(value, Rc::clone(&text));
                    return TimeText::Shared(text);
                }
            }
            TimeText::Owned(isoformat_zoned(value, &self.timezone))
        })
    }

    fn fact(&mut self, fact: RecallResult) -> RecallFact {
        let index = self.refs.len() + 1;
        let context_ref = fact.context.filter(|text| !text.is_empty()).map(|context| {
            self.refs
                .entry(context)
                .or_insert_with(|| format!("c{index}"))
                .clone()
        });
        RecallFact {
            id: fact.id,
            text: fact.text,
            fact_type: fact.fact_type,
            entities: fact.entities,
            context_ref,
            occurred_start: self.timestamp(fact.occurred_start),
            occurred_end: self.timestamp(fact.occurred_end),
            mentioned_at: self.timestamp(fact.mentioned_at),
            document_id: fact.document_id,
            metadata: fact.metadata,
            chunk_id: fact.chunk_id,
            tags: fact.tags,
            source_fact_ids: fact.source_fact_ids,
            proof_count: fact.proof_count,
            scores: fact.scores,
            attachments: fact.attachments,
        }
    }
}

#[derive(Serialize)]
struct RecallFact {
    id: MemoryId,
    text: String,
    fact_type: FactType,
    entities: Option<Vec<String>>,
    context_ref: Option<String>,
    occurred_start: Option<TimeText>,
    occurred_end: Option<TimeText>,
    mentioned_at: Option<TimeText>,
    document_id: Option<String>,
    metadata: JsonObject,
    chunk_id: Option<String>,
    tags: Vec<String>,
    source_fact_ids: Option<Vec<MemoryId>>,
    proof_count: Option<i32>,
    scores: Option<RecallScores>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<Attachment>,
}

#[derive(Serialize)]
#[serde(remote = "ChunkData")]
struct ChunkWire {
    #[serde(skip)]
    id: String,
    #[serde(rename = "chunk_text")]
    text: String,
    chunk_index: i32,
    truncated: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<Attachment>,
}

#[derive(Serialize)]
#[serde(transparent)]
struct ChunkRef<'a>(#[serde(with = "ChunkWire")] &'a ChunkData);

#[allow(clippy::ref_option)]
fn chunks<S: Serializer>(
    value: &Option<BTreeMap<String, ChunkData>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        Some(chunks) => {
            serializer.collect_map(chunks.iter().map(|(id, chunk)| (id, ChunkRef(chunk))))
        }
        None => serializer.serialize_none(),
    }
}

#[derive(Serialize)]
struct RecallWire {
    results: Vec<RecallFact>,
    trace: Option<JsonObject>,
    #[serde(serialize_with = "entity_states")]
    entities: Option<BTreeMap<String, EntityState>>,
    #[serde(serialize_with = "chunks")]
    chunks: Option<BTreeMap<String, ChunkData>>,
    source_facts: Option<BTreeMap<MemoryId, RecallFact>>,
    source_facts_truncated: Option<bool>,
    contexts: BTreeMap<String, String>,
}

pub(super) fn recall(
    response: RecallResponse,
    timezone: &str,
    structured: bool,
) -> ApiResult<ToolOutput> {
    encode_recall(response, timezone, structured, true)
}

pub(super) fn encode_recall(
    response: RecallResponse,
    timezone: &str,
    structured: bool,
    cache_times: bool,
) -> ApiResult<ToolOutput> {
    let timezone = TimeZone::get(timezone).map_err(|error| Error::BadRequest(error.to_string()))?;
    let repeated_times = cache_times
        && response.results.len() >= 8
        && response.results.windows(2).take(7).any(|pair| {
            let left = &pair[0];
            let right = &pair[1];
            [
                (left.occurred_start, right.occurred_start),
                (left.occurred_end, right.occurred_end),
                (left.mentioned_at, right.mentioned_at),
            ]
            .into_iter()
            .any(|(a, b)| a.is_some() && a == b)
        });
    let mut contexts = Contexts {
        refs: HashMap::new(),
        timezone,
        times: HashMap::new(),
        cache_times: repeated_times,
    };
    let results = response
        .results
        .into_iter()
        .map(|fact| contexts.fact(fact))
        .collect();
    let source_facts = response.source_facts.map(|facts| {
        facts
            .into_iter()
            .map(|(id, fact)| (id, contexts.fact(fact)))
            .collect()
    });
    let contexts = contexts
        .refs
        .into_iter()
        .map(|(context, reference)| (reference, context))
        .collect();
    ToolOutput::serialize(
        &RecallWire {
            results,
            trace: response.trace,
            entities: response.entities,
            chunks: response.chunks,
            source_facts,
            source_facts_truncated: response.source_facts_truncated,
            contexts,
        },
        structured,
    )
}
#[derive(Serialize)]
#[serde(remote = "ReflectFact")]
struct ReflectFactWire {
    id: MemoryId,
    text: String,
    fact_type: FactType,
    context: Option<String>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    occurred_start: Option<Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    occurred_end: Option<Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    mentioned_at: Option<Timestamp>,
    document_id: Option<String>,
    chunk_id: Option<String>,
    tags: Vec<String>,
    metadata: JsonObject,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<Attachment>,
}

#[derive(Serialize)]
#[serde(transparent)]
struct ReflectFactProjection(#[serde(with = "ReflectFactWire")] ReflectFact);

#[derive(Serialize)]
struct ModelEvidence {
    #[serde(flatten)]
    model: MentalModelEvidence,
    fact_type: &'static str,
}

#[derive(Default, Serialize)]
struct Evidence {
    world: Vec<ReflectFactProjection>,
    experience: Vec<ReflectFactProjection>,
    observation: Vec<ReflectFactProjection>,
    opinion: [(); 0],
    #[serde(rename = "mental-models")]
    mental_models: Vec<ModelEvidence>,
    directives: Vec<DirectiveEvidence>,
}

#[derive(Serialize)]
struct ToolCall {
    #[serde(flatten)]
    call: ReflectToolCall,
    reason: (),
}

#[derive(Serialize)]
struct LlmCall {
    #[serde(flatten)]
    call: ReflectLlmCall,
    detail: (),
}

#[derive(Serialize)]
struct ReflectWire {
    text: String,
    abstained: bool,
    usage: ReflectUsage,
    structured_output: Option<JsonObject>,
    structured_output_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    based_on: Option<Evidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_trace: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    llm_trace: Option<Vec<LlmCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    directives_applied: Option<Vec<DirectiveEvidence>>,
}

pub(super) fn reflect(
    response: ReflectResponse,
    include_based_on: bool,
    include_trace: bool,
    structured: bool,
) -> ApiResult<ToolOutput> {
    let mut evidence = response.based_on.unwrap_or_default();
    let directives_applied = include_trace.then(|| {
        if include_based_on {
            evidence.directives.clone()
        } else {
            std::mem::take(&mut evidence.directives)
        }
    });
    let based_on = include_based_on.then(|| {
        let mut grouped = Evidence {
            directives: evidence.directives,
            ..Default::default()
        };
        for fact in evidence.memories {
            let group = match fact.fact_type {
                FactType::World => &mut grouped.world,
                FactType::Experience => &mut grouped.experience,
                FactType::Observation => &mut grouped.observation,
            };
            group.push(ReflectFactProjection(fact));
        }
        grouped.mental_models = evidence
            .mental_models
            .into_iter()
            .map(|model| ModelEvidence {
                model,
                fact_type: "mental-models",
            })
            .collect();
        grouped
    });
    let trace = response.trace.unwrap_or_default();
    ToolOutput::serialize(
        &ReflectWire {
            text: response.text,
            abstained: response.abstained,
            usage: response.usage,
            structured_output: response.structured_output,
            structured_output_error: response.structured_output_error,
            based_on,
            directives_applied,
            tool_trace: include_trace.then(|| {
                trace
                    .tool_calls
                    .into_iter()
                    .map(|call| ToolCall { call, reason: () })
                    .collect()
            }),
            llm_trace: include_trace.then(|| {
                trace
                    .llm_calls
                    .into_iter()
                    .map(|call| LlmCall { call, detail: () })
                    .collect()
            }),
        },
        structured,
    )
}
