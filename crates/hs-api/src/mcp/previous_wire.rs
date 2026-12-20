//! Direct MCP projections from engine results. Contexts are interned before
//! serialization, and timestamps are formatted once in the effective timezone.
use std::collections::{BTreeMap, HashMap};

use hs_core::{Error, time::isoformat_zoned, types::JsonObject};
use hs_engine::{
    recall::{RecallResponse, RecallResult},
    reflect::ReflectResponse,
};
use jiff::tz::TimeZone;
use serde_json::{Value, json};

use crate::{
    ApiResult,
    memory::wire::{EntityStateRef, ReflectFactRef},
};

struct Contexts<'a> {
    refs: HashMap<&'a str, String>,
    timezone: TimeZone,
    values: JsonObject,
}

impl<'a> Contexts<'a> {
    fn fact(&mut self, fact: &'a RecallResult) -> Value {
        let index = self.refs.len() + 1;
        let context_ref = fact
            .context
            .as_deref()
            .filter(|text| !text.is_empty())
            .map(|context| {
                self.refs
                    .entry(context)
                    .or_insert_with(|| {
                        let reference = format!("c{index}");
                        self.values.insert(reference.clone(), json!(context));
                        reference
                    })
                    .as_str()
            });
        let timestamp = |value: Option<jiff::Timestamp>| {
            value.map(|value| isoformat_zoned(value, &self.timezone))
        };
        let mut value = json!({
            "id":fact.id,"text":fact.text,"fact_type":fact.fact_type,"entities":fact.entities,
            "context_ref":context_ref,"occurred_start":timestamp(fact.occurred_start),
            "occurred_end":timestamp(fact.occurred_end),"mentioned_at":timestamp(fact.mentioned_at),
            "document_id":fact.document_id,"metadata":fact.metadata,"chunk_id":fact.chunk_id,
            "tags":fact.tags,"source_fact_ids":fact.source_fact_ids,"proof_count":fact.proof_count,
            "scores":fact.scores
        });
        if !fact.attachments.is_empty() {
            value["attachments"] = json!(fact.attachments);
        }
        value
    }
}

pub(super) fn recall(response: &RecallResponse, timezone: &str) -> ApiResult<Value> {
    let timezone = TimeZone::get(timezone).map_err(|error| Error::BadRequest(error.to_string()))?;
    let mut contexts = Contexts {
        refs: HashMap::new(),
        timezone,
        values: JsonObject::new(),
    };
    let results: Vec<Value> = response
        .results
        .iter()
        .map(|fact| contexts.fact(fact))
        .collect();
    let sources = response.source_facts.as_ref().map_or(Value::Null, |facts| {
        Value::Object(
            facts
                .iter()
                .map(|(id, fact)| (id.to_string(), contexts.fact(fact)))
                .collect(),
        )
    });
    let contexts = Value::Object(contexts.values);
    let entities = response.entities.as_ref().map(|entities| {
        entities
            .iter()
            .map(|(key, value)| (key, EntityStateRef(value)))
            .collect::<BTreeMap<_, _>>()
    });
    let chunks = response.chunks.as_ref().map_or(Value::Null, |chunks| Value::Object(chunks.iter().map(|(key, chunk)| {
        let mut value = json!({"chunk_text":chunk.text,"chunk_index":chunk.chunk_index,"truncated":chunk.truncated});
        if !chunk.attachments.is_empty() { value["attachments"] = json!(chunk.attachments); }
        (key.clone(), value)
    }).collect()));
    let mut result = JsonObject::new();
    result.insert("results".into(), Value::Array(results));
    result.insert("trace".into(), json!(response.trace));
    result.insert("entities".into(), json!(entities));
    result.insert("chunks".into(), chunks);
    result.insert("source_facts".into(), sources);
    result.insert(
        "source_facts_truncated".into(),
        json!(response.source_facts_truncated),
    );
    result.insert("contexts".into(), contexts);
    Ok(Value::Object(result))
}

pub(super) fn reflect(
    response: &ReflectResponse,
    include_based_on: bool,
    include_trace: bool,
) -> ApiResult<Value> {
    let mut result = json!({
        "text":response.text,"abstained":response.abstained,"usage":response.usage,
        "structured_output":response.structured_output,"structured_output_error":response.structured_output_error
    });
    let directives = response
        .based_on
        .as_ref()
        .map_or(&[][..], |evidence| evidence.directives.as_slice());
    if include_trace {
        let tools = response
            .trace
            .as_ref()
            .map_or(&[][..], |trace| trace.tool_calls.as_slice());
        let calls = response
            .trace
            .as_ref()
            .map_or(&[][..], |trace| trace.llm_calls.as_slice());
        let mut tools = json!(tools);
        let mut calls = json!(calls);
        for value in tools.as_array_mut().into_iter().flatten() {
            value["reason"] = Value::Null;
        }
        for value in calls.as_array_mut().into_iter().flatten() {
            value["detail"] = Value::Null;
        }
        result["tool_trace"] = tools;
        result["llm_trace"] = calls;
        result["directives_applied"] = json!(directives);
    }
    if include_based_on {
        let mut grouped = json!({"world":[],"experience":[],"opinion":[],"observation":[],"mental-models":[],"directives":directives});
        if let Some(evidence) = &response.based_on {
            for fact in &evidence.memories {
                let mut value = serde_json::to_value(ReflectFactRef::http(fact))
                    .map_err(|error| Error::Other(error.into()))?;
                if let Some(object) = value.as_object_mut()
                    && let Some(kind) = object.remove("type")
                {
                    object.insert("fact_type".into(), kind);
                }
                if let Some(items) = grouped[fact.fact_type.as_str()].as_array_mut() {
                    items.push(value);
                }
            }
            if let Some(items) = grouped["mental-models"].as_array_mut() {
                for model in &evidence.mental_models {
                    let mut value = json!(model);
                    value["fact_type"] = json!("mental-models");
                    items.push(value);
                }
            }
        }
        result["based_on"] = grouped;
    }
    Ok(result)
}
