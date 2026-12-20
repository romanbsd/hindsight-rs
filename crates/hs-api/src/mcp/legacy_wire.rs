use crate::ApiResult;
use hs_core::Error;
use hs_core::types::JsonObject;
use serde_json::{Value, json};
use std::collections::HashMap;

pub(super) fn compact_fact(
    fact: &mut Value,
    refs: &mut HashMap<String, String>,
    contexts: &mut JsonObject,
    tz: &jiff::tz::TimeZone,
) {
    let Some(fact) = fact.as_object_mut() else {
        return;
    };
    if let Some(kind) = fact.remove("type") {
        fact.insert("fact_type".into(), kind);
    }
    let reference = fact
        .remove("context")
        .and_then(|value| value.as_str().map(str::to_owned))
        .filter(|value| !value.is_empty())
        .map(|context| {
            let index = refs.len() + 1;
            let key = refs.entry(context.clone()).or_insert_with(|| {
                let reference = format!("c{index}");
                contexts.insert(reference.clone(), json!(context));
                reference
            });
            key.clone()
        });
    fact.insert("context_ref".into(), json!(reference));
    for field in ["occurred_start", "occurred_end", "mentioned_at"] {
        if let Some(timestamp) = fact
            .get(field)
            .and_then(Value::as_str)
            .and_then(|value| value.parse::<jiff::Timestamp>().ok())
        {
            let zoned = timestamp.to_zoned_datetime(tz.clone());
            let fmt = if zoned.datetime().time().subsec_nanosecond() / 1000 == 0 {
                "%Y-%m-%dT%H:%M:%S%:z"
            } else {
                "%Y-%m-%dT%H:%M:%S%.6f%:z"
            };
            fact.insert(field.into(), json!(zoned.strftime(fmt).to_string()));
        }
    }
}
pub(super) fn compact_recall(value: &mut Value, timezone: &str) -> ApiResult<()> {
    let tz =
        jiff::tz::TimeZone::get(timezone).map_err(|error| Error::BadRequest(error.to_string()))?;
    let mut refs = HashMap::new();
    let mut contexts = JsonObject::new();
    if let Some(results) = value["results"].as_array_mut() {
        for fact in results {
            compact_fact(fact, &mut refs, &mut contexts, &tz);
        }
    }
    if let Some(sources) = value["source_facts"].as_object_mut() {
        for fact in sources.values_mut() {
            compact_fact(fact, &mut refs, &mut contexts, &tz);
        }
    }
    if let Some(chunks) = value["chunks"].as_object_mut() {
        for chunk in chunks.values_mut().filter_map(Value::as_object_mut) {
            if let Some(text) = chunk.remove("text") {
                chunk.insert("chunk_text".into(), text);
            }
            chunk.remove("id");
        }
    }
    if let Some(object) = value.as_object_mut() {
        for field in [
            "trace",
            "entities",
            "chunks",
            "source_facts",
            "source_facts_truncated",
        ] {
            object.entry(field.to_owned()).or_insert(Value::Null);
        }
    }
    value["contexts"] = Value::Object(contexts);
    Ok(())
}

pub(super) fn compact_reflect(value: &mut Value, include_based_on: bool, include_trace: bool) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    let mut evidence = object.remove("based_on").unwrap_or(Value::Null);
    let mut trace = object.remove("trace").unwrap_or(Value::Null);
    for field in ["structured_output", "structured_output_error"] {
        object.entry(field.to_owned()).or_insert(Value::Null);
    }
    if include_trace {
        let mut tools = trace["tool_calls"].take();
        let mut calls = trace["llm_calls"].take();
        for tool in tools
            .as_array_mut()
            .into_iter()
            .flatten()
            .filter_map(Value::as_object_mut)
        {
            tool.entry("reason".to_owned()).or_insert(Value::Null);
        }
        for call in calls
            .as_array_mut()
            .into_iter()
            .flatten()
            .filter_map(Value::as_object_mut)
        {
            call.entry("detail".to_owned()).or_insert(Value::Null);
        }
        object.insert(
            "tool_trace".into(),
            if tools.is_null() { json!([]) } else { tools },
        );
        object.insert(
            "llm_trace".into(),
            if calls.is_null() { json!([]) } else { calls },
        );
        object.insert(
            "directives_applied".into(),
            evidence
                .get("directives")
                .cloned()
                .unwrap_or_else(|| json!([])),
        );
    }
    if include_based_on {
        let mut grouped = json!({"world":[], "experience":[], "opinion":[], "observation":[], "mental-models":[], "directives":[]});
        if let Some(memories) = evidence["memories"].as_array_mut() {
            for mut memory in memories.drain(..) {
                let kind = memory["type"].take();
                if let Some(fields) = memory.as_object_mut() {
                    fields.remove("type");
                    fields.insert("fact_type".into(), kind.clone());
                }
                if let Some(facts) = kind
                    .as_str()
                    .and_then(|kind| grouped.get_mut(kind))
                    .and_then(Value::as_array_mut)
                {
                    facts.push(memory);
                }
            }
        }
        if let Some(models) = evidence["mental_models"].as_array_mut() {
            for mut model in models.drain(..) {
                model["fact_type"] = json!("mental-models");
                if let Some(list) = grouped["mental-models"].as_array_mut() {
                    list.push(model);
                }
            }
        }
        if let Some(directives) = evidence.get_mut("directives") {
            grouped["directives"] = directives.take();
        }
        object.insert("based_on".into(), grouped);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_compacts_identical_contexts_in_results_and_sources() {
        let mut response = json!({
            "results":[{"id":"a","type":"world","context":"shared","mentioned_at":"2025-01-01T00:00:00Z"},{"id":"b","type":"world","context":"shared"},{"id":"c","type":"experience","context":"other"},{"id":"d","type":"world","context":null}],
            "source_facts":{"e":{"id":"e","type":"world","context":"other","occurred_start":"2025-01-01T00:00:00.1Z"}},
            "chunks":{"doc_0":{"id":"doc_0","text":"raw text","chunk_index":0,"truncated":false}}
        });
        compact_recall(&mut response, "Asia/Seoul").unwrap();
        assert_eq!(response["contexts"], json!({"c1":"shared","c2":"other"}));
        assert_eq!(
            response["results"][0]["mentioned_at"],
            "2025-01-01T09:00:00+09:00"
        );
        assert_eq!(response["results"][1]["context_ref"], "c1");
        assert_eq!(response["results"][2]["context_ref"], "c2");
        assert!(response["results"][3]["context_ref"].is_null());
        assert_eq!(
            response["source_facts"]["e"]["occurred_start"],
            "2025-01-01T09:00:00.100000+09:00"
        );
        assert_eq!(response["source_facts"]["e"]["context_ref"], "c2");
        assert!(
            response["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|item| item.get("context").is_none() && item.get("type").is_none())
        );
        assert_eq!(
            response["chunks"]["doc_0"],
            json!({"chunk_text":"raw text","chunk_index":0,"truncated":false})
        );
    }

    #[test]
    fn reflect_includes_grouped_evidence_and_trace_only_when_requested() {
        let fixture = json!({"text":"answer","based_on":{"memories":[{"id":"a","type":"world","text":"fact"}],"mental_models":[{"id":"model","text":"summary"}],"directives":[{"id":"rule","name":"Rule","content":"Use facts"}]},"trace":{"tool_calls":[{"tool":"recall"}],"llm_calls":[{"scope":"agent_1"}]}});
        let mut minimal = fixture.clone();
        compact_reflect(&mut minimal, false, false);
        assert!(minimal.get("based_on").is_none() && minimal.get("trace").is_none());
        assert!(minimal.get("tool_trace").is_none());
        let mut detailed = fixture;
        compact_reflect(&mut detailed, true, true);
        assert_eq!(detailed["based_on"]["world"][0]["fact_type"], "world");
        assert_eq!(detailed["based_on"]["mental-models"][0]["id"], "model");
        assert_eq!(detailed["directives_applied"][0]["id"], "rule");
        assert_eq!(detailed["tool_trace"][0]["tool"], "recall");
        assert_eq!(detailed["llm_trace"][0]["scope"], "agent_1");
        assert!(detailed.get("trace").is_none());
    }
}
