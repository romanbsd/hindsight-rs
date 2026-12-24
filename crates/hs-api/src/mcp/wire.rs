//! MCP projections from owned engine responses.
use std::{
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

use hs_core::{
    Error,
    cpu::{CPU_WORK_BYTES, charge, charge_object},
    time::isoformat_zoned,
    types::{FactType, JsonObject, MemoryId},
};
use hs_engine::{
    recall::{Attachment, ChunkData, EntityState, RecallResponse, RecallResult, RecallScores},
    reflect::{
        DirectiveEvidence, MentalModelEvidence, ReflectLlmCall, ReflectResponse, ReflectToolCall,
        ReflectUsage,
    },
};
use jiff::{Timestamp, tz::TimeZone};
use serde::{Serialize, Serializer};

use super::ToolOutput;
use crate::{
    ApiResult,
    memory::wire::{ReflectFactRef, entity_states},
};

// Stop the estimate at the existing engine threshold. Include structural
// overhead so many short facts still qualify, and charge nested JSON in place.
fn charge_fact(
    remaining: &mut usize,
    text: &str,
    context: Option<&str>,
    metadata: &JsonObject,
    tags: &[String],
    attachments: &[Attachment],
) -> bool {
    charge(remaining, 256)
        && charge(remaining, text.len())
        && charge(remaining, context.map_or(0, str::len))
        && charge_object(remaining, metadata)
        && tags.iter().all(|tag| charge(remaining, tag.len()))
        && attachments.iter().all(|attachment| {
            charge(remaining, 128)
                && charge(remaining, attachment.url.len())
                && charge(
                    remaining,
                    attachment.filename.as_ref().map_or(0, String::len),
                )
        })
}

pub(super) fn recall_work_bytes(response: &RecallResponse) -> usize {
    let mut remaining = CPU_WORK_BYTES;
    let small = response
        .results
        .iter()
        .chain(
            response
                .source_facts
                .iter()
                .flat_map(|facts| facts.values()),
        )
        .all(|fact| {
            charge_fact(
                &mut remaining,
                &fact.text,
                fact.context.as_deref(),
                &fact.metadata,
                &fact.tags,
                &fact.attachments,
            )
        })
        && response
            .trace
            .as_ref()
            .is_none_or(|trace| charge_object(&mut remaining, trace))
        && response
            .chunks
            .iter()
            .flat_map(|chunks| chunks.values())
            .all(|chunk| {
                charge(&mut remaining, chunk.text.len())
                    && charge(&mut remaining, chunk.attachments.len().saturating_mul(256))
            })
        && response
            .entities
            .iter()
            .flat_map(|entities| entities.values())
            .all(|entity| {
                charge(&mut remaining, entity.canonical_name.len())
                    && entity.observations.iter().all(|observation| {
                        charge(&mut remaining, 64) && charge(&mut remaining, observation.text.len())
                    })
            });
    if small {
        CPU_WORK_BYTES - remaining
    } else {
        CPU_WORK_BYTES
    }
}

pub(super) fn reflect_work_bytes(response: &ReflectResponse, based_on: bool, trace: bool) -> usize {
    let mut remaining = CPU_WORK_BYTES;
    let small = charge(&mut remaining, response.text.len())
        && response
            .structured_output
            .as_ref()
            .is_none_or(|value| charge_object(&mut remaining, value))
        && response.based_on.as_ref().is_none_or(|evidence| {
            (!based_on
                || (evidence.memories.iter().all(|fact| {
                    charge_fact(
                        &mut remaining,
                        &fact.text,
                        fact.context.as_deref(),
                        &fact.metadata,
                        &fact.tags,
                        &fact.attachments,
                    )
                }) && evidence.mental_models.iter().all(|model| {
                    charge(&mut remaining, model.text.len())
                        && charge(
                            &mut remaining,
                            model.context.as_ref().map_or(0, String::len),
                        )
                })))
                && (!(based_on || trace)
                    || evidence
                        .directives
                        .iter()
                        .all(|directive| charge(&mut remaining, directive.content.len())))
        })
        && (!trace
            || response.trace.as_ref().is_none_or(|trace| {
                trace.tool_calls.iter().all(|call| {
                    charge_object(&mut remaining, &call.input)
                        && call
                            .output
                            .as_ref()
                            .is_none_or(|output| charge_object(&mut remaining, output))
                })
            }));
    if small {
        CPU_WORK_BYTES - remaining
    } else {
        CPU_WORK_BYTES
    }
}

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

#[derive(Clone, Copy)]
struct ContextId(usize);

impl std::fmt::Display for ContextId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "c{}", self.0)
    }
}
impl Serialize for ContextId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

struct Contexts<'a> {
    refs: HashMap<&'a str, ContextId>,
    timezone: TimeZone,
    times: HashMap<Timestamp, Rc<str>>,
    cache_times: bool,
}

impl<'a> Contexts<'a> {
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

    fn fact(&mut self, fact: &'a RecallResult) -> RecallFact<'a> {
        let index = self.refs.len() + 1;
        let context_ref = fact
            .context
            .as_deref()
            .filter(|text| !text.is_empty())
            .map(|context| *self.refs.entry(context).or_insert(ContextId(index)));
        RecallFact {
            id: fact.id,
            text: &fact.text,
            fact_type: fact.fact_type,
            entities: fact.entities.as_deref(),
            context_ref,
            occurred_start: self.timestamp(fact.occurred_start),
            occurred_end: self.timestamp(fact.occurred_end),
            mentioned_at: self.timestamp(fact.mentioned_at),
            document_id: fact.document_id.as_deref(),
            metadata: &fact.metadata,
            chunk_id: fact.chunk_id.as_deref(),
            tags: &fact.tags,
            source_fact_ids: fact.source_fact_ids.as_deref(),
            proof_count: fact.proof_count,
            scores: fact.scores,
            attachments: &fact.attachments,
        }
    }
}

#[derive(Serialize)]
struct RecallFact<'a> {
    id: MemoryId,
    text: &'a str,
    fact_type: FactType,
    entities: Option<&'a [String]>,
    context_ref: Option<ContextId>,
    occurred_start: Option<TimeText>,
    occurred_end: Option<TimeText>,
    mentioned_at: Option<TimeText>,
    document_id: Option<&'a str>,
    metadata: &'a JsonObject,
    chunk_id: Option<&'a str>,
    tags: &'a [String],
    source_fact_ids: Option<&'a [MemoryId]>,
    proof_count: Option<i32>,
    scores: Option<RecallScores>,
    #[serde(skip_serializing_if = "<[Attachment]>::is_empty")]
    attachments: &'a [Attachment],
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

struct SourceFacts<'a>(Vec<(&'a MemoryId, RecallFact<'a>)>);
impl Serialize for SourceFacts<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(id, fact)| (*id, fact)))
    }
}

#[derive(Serialize)]
pub(super) struct RecallWire<'a> {
    results: Vec<RecallFact<'a>>,
    trace: &'a Option<JsonObject>,
    #[serde(serialize_with = "entity_states")]
    entities: &'a Option<BTreeMap<String, EntityState>>,
    #[serde(serialize_with = "chunks")]
    chunks: &'a Option<BTreeMap<String, ChunkData>>,
    source_facts: Option<SourceFacts<'a>>,
    source_facts_truncated: Option<bool>,
    contexts: BTreeMap<String, &'a str>,
}

pub(super) fn recall(
    response: &RecallResponse,
    timezone: &str,
    structured: bool,
) -> ApiResult<ToolOutput> {
    encode_recall(response, timezone, structured, true)
}

pub(super) fn encode_recall(
    response: &RecallResponse,
    timezone: &str,
    structured: bool,
    cache_times: bool,
) -> ApiResult<ToolOutput> {
    ToolOutput::serialize(
        &recall_projection(response, timezone, cache_times)?,
        structured,
    )
}

pub(super) fn recall_projection<'a>(
    response: &'a RecallResponse,
    timezone: &str,
    cache_times: bool,
) -> ApiResult<RecallWire<'a>> {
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
        .iter()
        .map(|fact| contexts.fact(fact))
        .collect();
    let source_facts = response.source_facts.as_ref().map(|facts| {
        SourceFacts(
            facts
                .iter()
                .map(|(id, fact)| (id, contexts.fact(fact)))
                .collect(),
        )
    });
    let contexts = contexts
        .refs
        .into_iter()
        .map(|(context, reference)| (reference.to_string(), context))
        .collect();
    Ok(RecallWire {
        results,
        trace: &response.trace,
        entities: &response.entities,
        chunks: &response.chunks,
        source_facts,
        source_facts_truncated: response.source_facts_truncated,
        contexts,
    })
}

#[derive(Serialize)]
struct ModelEvidence<'a> {
    #[serde(flatten)]
    model: &'a MentalModelEvidence,
    fact_type: &'static str,
}

#[derive(Default, Serialize)]
struct Evidence<'a> {
    world: Vec<ReflectFactRef<'a>>,
    experience: Vec<ReflectFactRef<'a>>,
    observation: Vec<ReflectFactRef<'a>>,
    opinion: [(); 0],
    #[serde(rename = "mental-models")]
    mental_models: Vec<ModelEvidence<'a>>,
    directives: &'a [DirectiveEvidence],
}

#[derive(Serialize)]
struct ToolCall<'a> {
    #[serde(flatten)]
    call: &'a ReflectToolCall,
    reason: (),
}

#[derive(Serialize)]
struct LlmCall<'a> {
    #[serde(flatten)]
    call: &'a ReflectLlmCall,
    detail: (),
}

#[derive(Serialize)]
struct ReflectWire<'a> {
    text: &'a str,
    abstained: bool,
    usage: ReflectUsage,
    structured_output: Option<&'a JsonObject>,
    structured_output_error: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    based_on: Option<Evidence<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_trace: Option<Vec<ToolCall<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    llm_trace: Option<Vec<LlmCall<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    directives_applied: Option<&'a [DirectiveEvidence]>,
}

pub(super) fn reflect(
    response: &ReflectResponse,
    include_based_on: bool,
    include_trace: bool,
    structured: bool,
) -> ApiResult<ToolOutput> {
    let evidence = response.based_on.as_ref();
    let directives = evidence.map_or(&[][..], |evidence| evidence.directives.as_slice());
    let based_on = include_based_on.then(|| {
        let mut grouped = Evidence {
            directives,
            ..Default::default()
        };
        if let Some(evidence) = evidence {
            for fact in &evidence.memories {
                let group = match fact.fact_type {
                    FactType::World => &mut grouped.world,
                    FactType::Experience => &mut grouped.experience,
                    FactType::Observation => &mut grouped.observation,
                };
                group.push(ReflectFactRef::mcp(fact));
            }
            grouped.mental_models = evidence
                .mental_models
                .iter()
                .map(|model| ModelEvidence {
                    model,
                    fact_type: "mental-models",
                })
                .collect();
        }
        grouped
    });
    let trace = response.trace.as_ref();
    ToolOutput::serialize(
        &ReflectWire {
            text: &response.text,
            abstained: response.abstained,
            usage: response.usage,
            structured_output: response.structured_output.as_ref(),
            structured_output_error: response.structured_output_error.as_deref(),
            based_on,
            directives_applied: include_trace.then_some(directives),
            tool_trace: include_trace.then(|| {
                trace
                    .iter()
                    .flat_map(|trace| &trace.tool_calls)
                    .map(|call| ToolCall { call, reason: () })
                    .collect()
            }),
            llm_trace: include_trace.then(|| {
                trace
                    .iter()
                    .flat_map(|trace| &trace.llm_calls)
                    .map(|call| LlmCall { call, detail: () })
                    .collect()
            }),
        },
        structured,
    )
}

#[cfg(test)]
#[path = "wire_tests.rs"]
pub(super) mod tests;
