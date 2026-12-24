//! Golden and budget tests for MCP projections. The golden file was captured from the
//! original projection of the public HTTP JSON, before it was removed.
use super::*;
use hs_engine::{
    recall::EntityObservation,
    reflect::{BasedOn, ReflectTrace},
};
use serde_json::{Value, json};
use uuid::Uuid;

const TIMEZONE: &str = "America/New_York";

fn fact(n: usize) -> RecallResult {
    RecallResult {
        id: Uuid::from_u128(n as u128 + 1),
        text: format!("Fact {n}"),
        fact_type: [FactType::World, FactType::Experience, FactType::Observation][n % 3],
        entities: Some(vec!["Entity".into()]),
        context: Some(format!("context {}", n % 2)),
        occurred_start: Some("2026-01-01T00:00:00.123456Z".parse().unwrap()),
        occurred_end: None,
        mentioned_at: Some("2026-12-01T00:00:00Z".parse().unwrap()),
        document_id: Some("doc".into()),
        metadata: json!({"key":"value"}).as_object().unwrap().clone(),
        chunk_id: None,
        tags: vec!["tag".into()],
        source_fact_ids: None,
        proof_count: None,
        scores: None,
        attachments: vec![],
    }
}

fn recall_fixture(count: usize) -> RecallResponse {
    RecallResponse {
        results: (0..count).map(fact).collect(),
        source_facts: Some(
            (count..count * 2)
                .map(|n| (Uuid::from_u128(n as u128 + 1), fact(n)))
                .collect(),
        ),
        source_facts_truncated: Some(false),
        ..Default::default()
    }
}

/// Covers shared, empty and absent contexts, attachments, entities, chunks and a trace.
pub(in crate::mcp) fn full_recall() -> RecallResponse {
    let mut response = recall_fixture(5);
    let attachment = Attachment {
        id: "a".into(),
        hash: "hash".into(),
        kind: "image".into(),
        media_type: "image/png".into(),
        byte_size: 10,
        filename: None,
        url: "https://example.invalid/a".into(),
    };
    response.results[0].attachments.push(attachment.clone());
    response.results[1].context = Some(String::new());
    response.results[2].context = None;
    response.entities = Some(
        [(
            "name".into(),
            EntityState {
                entity_id: Uuid::from_u128(99),
                canonical_name: "name".into(),
                observations: vec![EntityObservation {
                    text: "appearance".into(),
                    mentioned_at: response.results[0].mentioned_at,
                }],
            },
        )]
        .into(),
    );
    response.chunks = Some(
        [(
            "doc_0".into(),
            ChunkData {
                id: "doc_0".into(),
                text: "document text".into(),
                chunk_index: 0,
                truncated: false,
                attachments: vec![attachment],
            },
        )]
        .into(),
    );
    response.trace = Some(json!({"steps":["retrieve"]}).as_object().unwrap().clone());
    response
}

fn reflect_fixture(count: usize) -> ReflectResponse {
    ReflectResponse {
        text: "Answer".into(),
        based_on: Some(BasedOn {
            memories: (0..count).map(|n| fact(n).into()).collect(),
            directives: vec![DirectiveEvidence {
                id: "rule".into(),
                name: "Rule".into(),
                content: "Use facts".into(),
            }],
            ..Default::default()
        }),
        trace: Some(ReflectTrace::default()),
        ..Default::default()
    }
}

/// Covers every evidence group, both traces and structured output.
pub(in crate::mcp) fn full_reflect() -> ReflectResponse {
    let mut response = reflect_fixture(4);
    let evidence = response.based_on.as_mut().unwrap();
    evidence.mental_models.push(MentalModelEvidence {
        id: "model".into(),
        text: "summary".into(),
        context: None,
    });
    let trace = response.trace.as_mut().unwrap();
    trace.tool_calls.push(ReflectToolCall {
        tool: "recall".into(),
        input: JsonObject::new(),
        output: None,
        duration_ms: 3,
        iteration: 1,
        started_at_ms: 42,
    });
    trace.llm_calls.push(ReflectLlmCall {
        scope: "agent".into(),
        duration_ms: 4,
        started_at_ms: 41,
    });
    response.structured_output = Some(json!({"answer":"example"}).as_object().unwrap().clone());
    response.structured_output_error = Some("example error".into());
    response
}

fn golden() -> Value {
    serde_json::from_str(include_str!("../../tests/golden/mcp_wire.json")).unwrap()
}

fn assert_output(output: &ToolOutput, expected: &Value, structured: bool) {
    assert_eq!(
        &serde_json::from_str::<Value>(&output.text).unwrap(),
        expected
    );
    assert_eq!(output.structured.as_ref(), structured.then_some(expected));
}

#[test]
fn recall_matches_golden_projection() {
    let expected = &golden()["recall"];
    for structured in [false, true] {
        let output = recall(&full_recall(), TIMEZONE, structured).unwrap();
        assert_output(&output, expected, structured);
    }
    assert!(recall(&full_recall(), "invalid/timezone", false).is_err());
}

#[test]
fn reflect_matches_golden_projection() {
    let golden = golden();
    for (based_on, trace) in [(false, false), (true, false), (false, true), (true, true)] {
        let expected = &golden["reflect"][format!("based_on={based_on},trace={trace}")];
        for structured in [false, true] {
            let output = reflect(&full_reflect(), based_on, trace, structured).unwrap();
            assert_output(&output, expected, structured);
        }
    }
    // Trace-only requests collect directives but no citations (D-099).
    let mut trace_only = full_reflect();
    let evidence = trace_only.based_on.as_mut().unwrap();
    evidence.memories.clear();
    evidence.mental_models.clear();
    let output = reflect(&trace_only, false, true, true).unwrap();
    assert_output(
        &output,
        &golden["reflect"]["based_on=false,trace=true"],
        true,
    );
}

#[test]
fn timestamps_stay_exact_when_repeated_or_beyond_the_cache_bound() {
    let mut response = recall_fixture(80);
    for (index, fact) in response.results.iter_mut().skip(8).enumerate() {
        let seconds = i64::try_from(index).unwrap() * 60;
        fact.occurred_start = Some(Timestamp::from_second(seconds).unwrap());
        fact.mentioned_at = Some(Timestamp::from_second(seconds + 1_000_000).unwrap());
    }
    let zone = TimeZone::get(TIMEZONE).unwrap();
    let output = recall(&response, TIMEZONE, true).unwrap();
    let results = output.structured.as_ref().unwrap()["results"]
        .as_array()
        .unwrap();
    assert_eq!(results.len(), response.results.len());
    for (fact, wire) in response.results.iter().zip(results) {
        for (time, field) in [
            (fact.occurred_start, "occurred_start"),
            (fact.mentioned_at, "mentioned_at"),
        ] {
            assert_eq!(wire[field], isoformat_zoned(time.unwrap(), &zone));
        }
    }
}

#[test]
fn work_estimates_saturate_on_large_payloads() {
    let large = || {
        json!({"payload":"x".repeat(CPU_WORK_BYTES)})
            .as_object()
            .unwrap()
            .clone()
    };
    let mut response = full_recall();
    assert!(recall_work_bytes(&response) < CPU_WORK_BYTES);
    response.trace = Some(large());
    assert_eq!(recall_work_bytes(&response), CPU_WORK_BYTES);
    assert_eq!(recall_work_bytes(&recall_fixture(500)), CPU_WORK_BYTES);

    let mut response = full_reflect();
    assert!(reflect_work_bytes(&response, true, true) < CPU_WORK_BYTES);
    response.structured_output = Some(large());
    assert_eq!(reflect_work_bytes(&response, false, false), CPU_WORK_BYTES);
    assert_eq!(
        reflect_work_bytes(&reflect_fixture(1000), true, true),
        CPU_WORK_BYTES
    );
}
