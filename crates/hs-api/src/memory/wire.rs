//! HTTP timestamp projections keep the engine's prompt and persistence encodings intact.
use std::collections::BTreeMap;

use hs_core::types::{FactType, JsonObject, MemoryId};
use hs_engine::{
    recall::{
        Attachment, ChunkData, EntityObservation, EntityState, RecallResponse, RecallResult,
        RecallScores,
    },
    reflect::{
        BasedOn, DirectiveEvidence, MentalModelEvidence, ReflectFact, ReflectResponse,
        ReflectTrace, ReflectUsage,
    },
};
use jiff::Timestamp;
use serde::{Serialize, Serializer};
use uuid::Uuid;

#[derive(Serialize)]
#[serde(transparent)]
pub(super) struct HttpRecall(#[serde(with = "RecallWire")] pub RecallResponse);

#[derive(Serialize)]
#[serde(remote = "RecallResponse")]
struct RecallWire {
    #[serde(serialize_with = "recall_results")]
    results: Vec<RecallResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    trace: Option<JsonObject>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "entity_states"
    )]
    entities: Option<BTreeMap<String, EntityState>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chunks: Option<BTreeMap<String, ChunkData>>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "source_facts"
    )]
    source_facts: Option<BTreeMap<MemoryId, RecallResult>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_facts_truncated: Option<bool>,
}

#[derive(Serialize)]
#[serde(remote = "RecallResult")]
struct RecallResultWire {
    id: MemoryId,
    text: String,
    #[serde(rename = "type")]
    fact_type: FactType,
    entities: Option<Vec<String>>,
    #[serde(serialize_with = "recall_context")]
    context: Option<String>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    occurred_start: Option<Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    occurred_end: Option<Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    mentioned_at: Option<Timestamp>,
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
#[serde(transparent)]
struct RecallResultRef<'a>(#[serde(with = "RecallResultWire")] &'a RecallResult);

#[allow(clippy::ref_option)] // Serde passes the field by reference.
fn recall_context<S: Serializer>(value: &Option<String>, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(value.as_deref().unwrap_or_default())
}

fn recall_results<S: Serializer>(
    results: &[RecallResult],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(results.iter().map(RecallResultRef))
}

#[allow(clippy::ref_option)] // Serde passes the field by reference.
fn source_facts<S: Serializer>(
    sources: &Option<BTreeMap<MemoryId, RecallResult>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match sources {
        Some(sources) => {
            serializer.collect_map(sources.iter().map(|(id, fact)| (id, RecallResultRef(fact))))
        }
        None => serializer.serialize_none(),
    }
}

#[derive(Serialize)]
#[serde(remote = "EntityState")]
struct EntityStateWire {
    entity_id: Uuid,
    canonical_name: String,
    #[serde(serialize_with = "entity_observations")]
    observations: Vec<EntityObservation>,
}

#[derive(Serialize)]
#[serde(transparent)]
pub(crate) struct EntityStateRef<'a>(#[serde(with = "EntityStateWire")] pub &'a EntityState);

#[allow(clippy::ref_option)] // Serde passes the field by reference.
pub(crate) fn entity_states<S: Serializer>(
    states: &Option<BTreeMap<String, EntityState>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match states {
        Some(states) => serializer.collect_map(
            states
                .iter()
                .map(|(key, state)| (key, EntityStateRef(state))),
        ),
        None => serializer.serialize_none(),
    }
}

#[derive(Serialize)]
#[serde(remote = "EntityObservation")]
struct EntityObservationWire {
    text: String,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    mentioned_at: Option<Timestamp>,
}

#[derive(Serialize)]
#[serde(transparent)]
struct EntityObservationRef<'a>(#[serde(with = "EntityObservationWire")] &'a EntityObservation);

fn entity_observations<S: Serializer>(
    observations: &[EntityObservation],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(observations.iter().map(EntityObservationRef))
}

#[derive(Serialize)]
#[serde(transparent)]
pub(super) struct HttpReflect(#[serde(with = "ReflectWire")] pub ReflectResponse);

#[derive(Serialize)]
#[serde(remote = "ReflectResponse")]
struct ReflectWire {
    text: String,
    abstained: bool,
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "evidence")]
    based_on: Option<BasedOn>,
    #[serde(skip_serializing_if = "Option::is_none")]
    structured_output: Option<JsonObject>,
    #[serde(skip_serializing_if = "Option::is_none")]
    structured_output_error: Option<String>,
    usage: ReflectUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    trace: Option<ReflectTrace>,
}

#[derive(Serialize)]
#[serde(remote = "BasedOn")]
struct BasedOnWire {
    #[serde(serialize_with = "reflect_facts")]
    memories: Vec<ReflectFact>,
    mental_models: Vec<MentalModelEvidence>,
    directives: Vec<DirectiveEvidence>,
}

#[allow(clippy::ref_option)] // Serde passes the field by reference.
fn evidence<S: Serializer>(value: &Option<BasedOn>, serializer: S) -> Result<S::Ok, S::Error> {
    match value {
        Some(value) => BasedOnWire::serialize(value, serializer),
        None => serializer.serialize_none(),
    }
}

pub(crate) struct ReflectFactRef<'a> {
    fact: &'a ReflectFact,
    type_key: &'static str,
}

impl<'a> ReflectFactRef<'a> {
    pub(crate) fn http(fact: &'a ReflectFact) -> Self {
        Self {
            fact,
            type_key: "type",
        }
    }

    pub(crate) fn mcp(fact: &'a ReflectFact) -> Self {
        Self {
            fact,
            type_key: "fact_type",
        }
    }
}

struct PublicTimestamp(Option<Timestamp>);
impl Serialize for PublicTimestamp {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        hs_core::time::serialize_optional_timestamp(&self.0, serializer)
    }
}

impl Serialize for ReflectFactRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let fact = self.fact;
        let attachments = !fact.attachments.is_empty();
        let mut fields =
            serializer.serialize_struct("ReflectFact", 11 + usize::from(attachments))?;
        fields.serialize_field("id", &fact.id)?;
        fields.serialize_field("text", &fact.text)?;
        fields.serialize_field(self.type_key, &fact.fact_type)?;
        fields.serialize_field("context", &fact.context)?;
        fields.serialize_field("occurred_start", &PublicTimestamp(fact.occurred_start))?;
        fields.serialize_field("occurred_end", &PublicTimestamp(fact.occurred_end))?;
        fields.serialize_field("mentioned_at", &PublicTimestamp(fact.mentioned_at))?;
        fields.serialize_field("document_id", &fact.document_id)?;
        fields.serialize_field("chunk_id", &fact.chunk_id)?;
        fields.serialize_field("tags", &fact.tags)?;
        fields.serialize_field("metadata", &fact.metadata)?;
        if attachments {
            fields.serialize_field("attachments", &fact.attachments)?;
        }
        fields.end()
    }
}

fn reflect_facts<S: Serializer>(facts: &[ReflectFact], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(facts.iter().map(ReflectFactRef::http))
}

#[cfg(test)]
pub(crate) fn legacy_recall_json(response: &RecallResponse) -> serde_json::Value {
    #[derive(Serialize)]
    #[serde(transparent)]
    struct Payload<'a>(#[serde(with = "RecallWire")] &'a RecallResponse);
    serde_json::from_slice(&serde_json::to_vec(&Payload(response)).unwrap()).unwrap()
}

#[cfg(test)]
pub(crate) fn legacy_reflect_json(response: &ReflectResponse) -> serde_json::Value {
    #[derive(Serialize)]
    #[serde(transparent)]
    struct Payload<'a>(#[serde(with = "ReflectWire")] &'a ReflectResponse);
    serde_json::from_slice(&serde_json::to_vec(&Payload(response)).unwrap()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn http_memory_timestamps_preserve_engine_encoding() {
        let fact: RecallResult=serde_json::from_value(json!({
            "id":Uuid::nil(),"text":"fact","type":"world","entities":null,"context":null,
            "occurred_start":"2025-01-01T00:00:00.1Z","occurred_end":null,"mentioned_at":"2025-01-01T00:00:00Z",
            "document_id":null,"metadata":{"date":"2025-01-01T00:00:00Z"},"chunk_id":null,
            "tags":[],"source_fact_ids":null,"proof_count":null,"scores":null
        })).unwrap();
        let reflect_fact = ReflectFact::from(&fact);
        let timestamp = fact.mentioned_at;
        let response = RecallResponse {
            results: vec![fact.clone()],
            source_facts: Some([(fact.id, fact)].into()),
            entities: Some(
                [(
                    "x".into(),
                    EntityState {
                        entity_id: Uuid::nil(),
                        canonical_name: "x".into(),
                        observations: vec![EntityObservation {
                            text: "fact".into(),
                            mentioned_at: timestamp,
                        }],
                    },
                )]
                .into(),
            ),
            ..Default::default()
        };
        let engine = serde_json::to_value(&response).unwrap();
        let mut expected = engine.clone();
        for fact in expected["results"].as_array_mut().unwrap() {
            super::super::memory_dates(fact);
            fact["context"] = json!("");
        }
        for fact in expected["source_facts"]
            .as_object_mut()
            .unwrap()
            .values_mut()
        {
            super::super::memory_dates(fact);
            fact["context"] = json!("");
        }
        for state in expected["entities"].as_object_mut().unwrap().values_mut() {
            for observation in state["observations"].as_array_mut().unwrap() {
                super::super::iso_fields(observation, &["mentioned_at"]);
            }
        }
        let http = serde_json::to_value(HttpRecall(response)).unwrap();
        assert_eq!(http, expected);
        assert_eq!(engine["results"][0]["mentioned_at"], "2025-01-01T00:00:00Z");
        assert_eq!(
            http["results"][0]["occurred_start"],
            "2025-01-01T00:00:00.100000+00:00"
        );
        assert_eq!(http["results"][0]["occurred_end"], serde_json::Value::Null);
        assert_eq!(
            http["results"][0]["metadata"],
            engine["results"][0]["metadata"]
        );
        assert_eq!(
            http["source_facts"][Uuid::nil().to_string()]["mentioned_at"],
            "2025-01-01T00:00:00+00:00"
        );
        assert_eq!(
            http["entities"]["x"]["observations"][0]["mentioned_at"],
            "2025-01-01T00:00:00+00:00"
        );
        let response = ReflectResponse {
            based_on: Some(BasedOn {
                memories: vec![reflect_fact],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_value(&response).unwrap()["based_on"]["memories"][0]["mentioned_at"],
            "2025-01-01T00:00:00Z"
        );
        assert_eq!(
            serde_json::to_value(HttpReflect(response)).unwrap()["based_on"]["memories"][0]["mentioned_at"],
            "2025-01-01T00:00:00+00:00"
        );
    }
}
