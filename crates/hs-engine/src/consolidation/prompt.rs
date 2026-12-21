//! Reference consolidation prompt and the per-batch constrained response schema.
use super::{BatchIndex, Unit, scope::ScopeSettings};
use crate::prompts::consolidation as reference;
use hs_core::{
    Result,
    config::HindsightConfig,
    prompt::{default_language_section, output_language_directive},
    types::MemoryId,
};
use hs_store::ConsolidationEvidence;
use jiff::{Timestamp, tz::TimeZone};
use schemars::Schema;
use serde::Serialize;
use serde_json::json;
#[cfg(test)]
use serde_json::{Map, Value};
#[cfg(test)]
use std::collections::HashSet;
use std::{
    cell::OnceCell,
    collections::HashMap,
    fmt::Write as _,
    sync::{Arc, Mutex},
};

pub(super) struct BatchPrompt {
    pub system: Arc<str>,
    pub user: String,
    pub schema: Arc<Schema>,
}

type SchemaCache = Arc<Mutex<HashMap<(usize, bool), Arc<Schema>>>>;

#[derive(Clone)]
pub(super) struct Templates {
    system: Arc<str>,
    schemas: SchemaCache,
}
impl Templates {
    pub fn new(config: &HindsightConfig) -> Result<Self> {
        let language = config.llm_output_language.as_deref();
        let language_section = default_language_section(reference::DEFAULT_LANGUAGE_RULE, language);
        let directive = output_language_directive(language);
        let system = reference::SYSTEM_PROMPT_TEMPLATE
            .render(&[
                ("language_section", &language_section),
                ("output_language_directive", &directive),
            ])?
            .into();
        Ok(Self {
            system,
            schemas: Arc::default(),
        })
    }
    fn schema(&self, count: usize, strict: bool) -> Result<Arc<Schema>> {
        let mut schemas = self
            .schemas
            .lock()
            .map_err(|_| anyhow::anyhow!("Consolidation schema cache poisoned"))?;
        if let Some(schema) = schemas.get(&(count, strict)) {
            return Ok(schema.clone());
        }
        let schema = Arc::new(schema(count, strict)?);
        schemas.insert((count, strict), schema.clone());
        Ok(schema)
    }
}

pub(super) fn timestamp_after(fact: Option<Timestamp>, obs: Option<Timestamp>) -> bool {
    matches!((fact,obs),(Some(f),Some(o)) if o.as_second().div_euclid(60)>f.as_second().div_euclid(60))
}
pub(super) fn stated_after(fact: &Unit, obs: &Unit) -> bool {
    timestamp_after(fact.mentioned_at, obs.mentioned_at)
}
fn time(at: Timestamp, zone: &TimeZone) -> String {
    let mut rendered = at
        .to_zoned_datetime(zone.clone())
        .strftime("%Y-%m-%dT%H:%M%:z")
        .to_string();
    if rendered.ends_with("+00:00") {
        rendered.truncate(rendered.len() - 6);
        rendered.push('Z');
    }
    rendered
}
fn temporal(unit: &Unit, zone: &TimeZone) -> impl Iterator<Item = (&'static str, String)> {
    temporal_fields(
        unit.occurred_start,
        unit.occurred_end,
        unit.mentioned_at,
        zone,
    )
}
fn temporal_fields(
    start: Option<Timestamp>,
    end: Option<Timestamp>,
    mentioned: Option<Timestamp>,
    zone: &TimeZone,
) -> impl Iterator<Item = (&'static str, String)> {
    [
        ("occurred_start", start),
        ("occurred_end", end),
        ("mentioned_at", mentioned),
    ]
    .into_iter()
    .filter_map(|(name, at)| at.map(|at| (name, time(at, zone))))
}
#[cfg(test)]
fn source_json(unit: &ConsolidationEvidence, zone: &TimeZone) -> Map<String, Value> {
    let mut item = Map::new();
    item.insert("text".into(), json!(unit.text));
    item.extend(
        temporal_fields(
            unit.occurred_start,
            unit.occurred_end,
            unit.mentioned_at,
            zone,
        )
        .map(|(name, text)| (name.into(), json!(text))),
    );
    item
}

#[derive(Clone, Copy)]
pub(super) struct PromptInputs<'a> {
    pub facts: &'a [Unit],
    pub observations: &'a [Unit],
    pub closest: &'a HashMap<MemoryId, Vec<MemoryId>>,
    pub sources: &'a HashMap<MemoryId, ConsolidationEvidence>,
    pub index: &'a BatchIndex,
}
pub(super) fn build(
    config: &HindsightConfig,
    settings: &ScopeSettings,
    templates: &Templates,
    inputs: PromptInputs<'_>,
    zone: &TimeZone,
    capacity: Option<i64>,
) -> Result<BatchPrompt> {
    let PromptInputs {
        facts,
        observations,
        closest,
        sources,
        index,
    } = inputs;
    let mut user = user_header(config, settings, facts.len(), capacity);
    reference::SPLIT_INPUT_SECTION_TEMPLATE.render_fields_into(&mut user, |name, output| {
        match name {
            "facts_text" => write_fact_lines(output, facts, observations, closest, index, zone),
            "observations_text" => {
                write_observation_rows(
                    output,
                    config,
                    settings,
                    facts,
                    observations,
                    sources,
                    zone,
                );
            }
            _ => {
                return Err(hs_core::Error::BadRequest(format!(
                    "Unexpected consolidation prompt field: {name}"
                )));
            }
        }
        Ok(())
    })?;
    Ok(BatchPrompt {
        system: templates.system.clone(),
        user,
        schema: templates.schema(facts.len(), config.consolidation_llm.strict_schema)?,
    })
}

pub(super) fn preview(config: &HindsightConfig) -> Result<(String, String)> {
    let settings = ScopeSettings {
        observations_mission: config.observations_mission.as_deref().map(Arc::from),
        max_observations_per_scope: config.max_observations_per_scope,
        consolidation_source_facts_max_tokens: config.consolidation_source_facts_max_tokens,
        consolidation_source_facts_max_tokens_per_observation: config
            .consolidation_source_facts_max_tokens_per_observation,
    };
    let mut user = user_header(config, &settings, 1, None);
    user.push_str(&reference::SPLIT_INPUT_SECTION_TEMPLATE.render(&[
        ("facts_text", "«the batch of new facts being consolidated»"),
        (
            "observations_text",
            "«the observations this bank already holds»",
        ),
    ])?);
    Ok((Templates::new(config)?.system.to_string(), user))
}

fn user_header(
    config: &HindsightConfig,
    settings: &ScopeSettings,
    fact_count: usize,
    capacity: Option<i64>,
) -> String {
    let mission = settings
        .observations_mission
        .as_deref()
        .filter(|mission| !mission.is_empty())
        .unwrap_or(reference::DEFAULT_MISSION);
    let mut user = format!("## MISSION\n\n{mission}\n\n");
    if let Some(available) = capacity {
        let limit = settings.max_observations_per_scope;
        if available == 0 {
            let _ = write!(
                user,
                "## CAPACITY CONSTRAINT\n\nOBSERVATION LIMIT REACHED ({limit}/{limit}). Write no `new` sentences (set `adds` to \"no\"): a fact that repeats, changes or ends no existing observation is not recorded.\n\n"
            );
        } else if usize::try_from(available).is_ok_and(|value| value <= fact_count) {
            let _ = write!(
                user,
                "## CAPACITY CONSTRAINT\n\nThis scope has {available} observation slot(s) remaining (out of {limit}): at most {available} `new` sentences in total. Prefer changing an existing observation when the fact touches one.\n\n"
            );
        }
    }
    let _ = write!(
        user,
        "## TIMEZONE\n\nEvery time below is local time in {}, offset included. When the text states a date or a time of day, write that local one as shown.\n\n",
        config.default_timezone
    );
    user
}

#[cfg(test)]
fn build_buffered(
    config: &HindsightConfig,
    settings: &ScopeSettings,
    templates: &Templates,
    inputs: PromptInputs<'_>,
    zone: &TimeZone,
    capacity: Option<i64>,
) -> Result<BatchPrompt> {
    let PromptInputs {
        facts,
        observations,
        closest,
        sources,
        index,
    } = inputs;
    let mut user = user_header(config, settings, facts.len(), capacity);
    let mut lines = String::new();
    write_fact_lines(&mut lines, facts, observations, closest, index, zone);
    let observations_text = observation_rows(config, settings, facts, observations, sources, zone);
    user.push_str(&reference::SPLIT_INPUT_SECTION_TEMPLATE.render(&[
        ("facts_text", &lines),
        ("observations_text", &observations_text),
    ])?);
    Ok(BatchPrompt {
        system: templates.system.clone(),
        user,
        schema: templates.schema(facts.len(), config.consolidation_llm.strict_schema)?,
    })
}

fn write_fact_lines(
    lines: &mut String,
    facts: &[Unit],
    observations: &[Unit],
    closest: &HashMap<MemoryId, Vec<MemoryId>>,
    index: &BatchIndex,
    zone: &TimeZone,
) {
    for (i, fact) in facts.iter().enumerate() {
        if i > 0 {
            lines.push('\n');
        }
        let _ = write!(lines, "[F{}] {}", i + 1, fact.text);
        let mut times = temporal(fact, zone);
        if let Some((name, value)) = times.next() {
            let _ = write!(lines, " ({name}={value}");
            for (name, value) in times {
                let _ = write!(lines, ", {name}={value}");
            }
            lines.push(')');
        }
        if let Some(ids) = closest.get(&fact.id) {
            for (i, &position) in ids
                .iter()
                .take(3)
                .filter_map(|id| index.observations.get(id))
                .enumerate()
            {
                lines.push_str(if i == 0 {
                    "\n  closest existing observations: "
                } else {
                    ", "
                });
                let _ = write!(lines, "O{}", position + 1);
                if stated_after(fact, &observations[position]) {
                    lines.push_str(" (stated after this fact)");
                }
            }
        }
    }
}

#[derive(Serialize)]
struct Times {
    #[serde(skip_serializing_if = "Option::is_none")]
    occurred_start: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    occurred_end: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mentioned_at: Option<String>,
}
impl Times {
    fn new(
        start: Option<Timestamp>,
        end: Option<Timestamp>,
        mentioned: Option<Timestamp>,
        zone: &TimeZone,
    ) -> Self {
        Self {
            occurred_start: start.map(|at| time(at, zone)),
            occurred_end: end.map(|at| time(at, zone)),
            mentioned_at: mentioned.map(|at| time(at, zone)),
        }
    }
}

#[derive(Serialize)]
struct ObservationRow<'a> {
    id: String,
    text: &'a str,
    proof_count: usize,
    #[serde(flatten)]
    times: Times,
    #[serde(skip_serializing_if = "Option::is_none")]
    newer_than_input_facts: Option<bool>,
}

#[derive(Serialize)]
struct SourceRow<'a> {
    text: &'a str,
    #[serde(flatten)]
    times: Times,
}

#[derive(Default)]
struct SourceState {
    cost: OnceCell<Option<usize>>,
    charged: bool,
    rendered: Option<String>,
}

#[cfg(test)]
fn observation_rows(
    config: &HindsightConfig,
    settings: &ScopeSettings,
    facts: &[Unit],
    observations: &[Unit],
    sources: &HashMap<MemoryId, ConsolidationEvidence>,
    zone: &TimeZone,
) -> String {
    let mut rows = String::new();
    write_observation_rows(
        &mut rows,
        config,
        settings,
        facts,
        observations,
        sources,
        zone,
    );
    rows
}

fn write_observation_rows(
    rows: &mut String,
    config: &HindsightConfig,
    settings: &ScopeSettings,
    facts: &[Unit],
    observations: &[Unit],
    sources: &HashMap<MemoryId, ConsolidationEvidence>,
    zone: &TimeZone,
) {
    let newest = facts.iter().filter_map(|fact| fact.mentioned_at).max();
    let total_budget =
        usize::try_from(settings.consolidation_source_facts_max_tokens).unwrap_or(usize::MAX);
    let per_budget =
        usize::try_from(settings.consolidation_source_facts_max_tokens_per_observation)
            .unwrap_or(usize::MAX);
    let mut remaining = total_budget;
    let mut states = HashMap::<MemoryId, SourceState>::new();
    let max_cost = total_budget.min(per_budget);
    rows.push('[');
    for (i, observation) in observations.iter().enumerate() {
        rows.push_str(if i == 0 { "\n" } else { ",\n" });
        let ids: indexmap::IndexSet<_> = observation
            .source_memory_ids
            .iter()
            .flatten()
            .copied()
            .collect();
        let row = ObservationRow {
            id: format!("O{}", i + 1),
            text: &observation.text,
            proof_count: ids.len().max(1),
            times: Times::new(
                observation.occurred_start,
                observation.occurred_end,
                observation.mentioned_at,
                zone,
            ),
            newer_than_input_facts: timestamp_after(newest, observation.mentioned_at)
                .then_some(true),
        };
        rows.push_str(&hs_core::prompt::python_json(&row));
        let mut included = false;
        let mut local = per_budget;
        for id in ids {
            let Some(source) = sources.get(&id) else {
                continue;
            };
            let state = states.entry(id).or_default();
            let global = if state.charged { usize::MAX } else { remaining };
            let cost = if max_cost == usize::MAX {
                0
            } else if local.min(global) == 0 && !source.text.is_empty() {
                continue;
            } else {
                let count = *state.cost.get_or_init(|| {
                    config
                        .tokenizer_encoding
                        .count_at_most(&source.text, max_cost)
                });
                let Some(cost) = count.filter(|cost| *cost <= local.min(global)) else {
                    continue;
                };
                cost
            };
            local -= cost;
            if !state.charged {
                remaining -= cost;
                state.charged = true;
            }
            if included {
                rows.push_str(", ");
            } else {
                rows.pop(); // Replace the serialized object's final brace.
                rows.push_str(", \"source_memories\": [");
                included = true;
            }
            let value = state.rendered.get_or_insert_with(|| {
                hs_core::prompt::python_json(&SourceRow {
                    text: &source.text,
                    times: Times::new(
                        source.occurred_start,
                        source.occurred_end,
                        source.mentioned_at,
                        zone,
                    ),
                })
            });
            rows.push_str(value);
        }
        if included {
            rows.push_str("]}");
        }
    }
    if !observations.is_empty() {
        rows.push('\n');
    }
    rows.push(']');
}

#[cfg(test)]
fn baseline_observation_rows(
    config: &HindsightConfig,
    settings: &ScopeSettings,
    facts: &[Unit],
    observations: &[Unit],
    sources: &HashMap<MemoryId, ConsolidationEvidence>,
    zone: &TimeZone,
) -> String {
    let newest = facts.iter().filter_map(|fact| fact.mentioned_at).max();
    let total_budget =
        usize::try_from(settings.consolidation_source_facts_max_tokens).unwrap_or(usize::MAX);
    let per_budget =
        usize::try_from(settings.consolidation_source_facts_max_tokens_per_observation)
            .unwrap_or(usize::MAX);
    let mut remaining = total_budget;
    let mut charged = HashSet::new();
    let mut counts = HashMap::new();
    let mut rendered = HashMap::<MemoryId, String>::new();
    let max_cost = total_budget.min(per_budget);
    let mut rows = Vec::with_capacity(observations.len());
    for (i, observation) in observations.iter().enumerate() {
        let mut row = Map::new();
        row.insert("id".into(), json!(format!("O{}", i + 1)));
        row.insert("text".into(), json!(observation.text));
        let mut seen = HashSet::new();
        let ids: Vec<_> = observation
            .source_memory_ids
            .iter()
            .flatten()
            .filter(|id| seen.insert(**id))
            .copied()
            .collect();
        row.insert("proof_count".into(), json!(ids.len().max(1)));
        row.extend(temporal(observation, zone).map(|(name, text)| (name.into(), json!(text))));
        if timestamp_after(newest, observation.mentioned_at) {
            row.insert("newer_than_input_facts".into(), json!(true));
        }
        let mut included = Vec::new();
        let mut local = per_budget;
        for id in ids {
            let Some(source) = sources.get(&id) else {
                continue;
            };
            let global = if charged.contains(&id) {
                usize::MAX
            } else {
                remaining
            };
            let cost = if max_cost == usize::MAX {
                0
            } else if local.min(global) == 0 && !source.text.is_empty() {
                continue;
            } else {
                let count = *counts.entry(id).or_insert_with(|| {
                    config
                        .tokenizer_encoding
                        .count_at_most(&source.text, max_cost)
                });
                let Some(cost) = count.filter(|cost| *cost <= local.min(global)) else {
                    continue;
                };
                cost
            };
            local -= cost;
            if charged.insert(id) {
                remaining -= cost;
            }
            included.push(id);
        }
        let mut serialized = hs_core::prompt::python_json(&row);
        if !included.is_empty() {
            serialized.pop(); // Serialized object, so the final character is always a brace.
            serialized.push_str(", \"source_memories\": [");
            for (index, id) in included.into_iter().enumerate() {
                if index > 0 {
                    serialized.push_str(", ");
                }
                if let Some(source) = sources.get(&id) {
                    let value = rendered.entry(id).or_insert_with(|| {
                        hs_core::prompt::python_json(&source_json(source, zone))
                    });
                    serialized.push_str(value);
                }
            }
            serialized.push_str("]}");
        }
        rows.push(serialized);
    }
    if rows.is_empty() {
        "[]".into()
    } else {
        format!("[\n{}\n]", rows.join(",\n"))
    }
}

fn schema(facts: usize, strict: bool) -> Result<Schema> {
    let ids = (1..=facts).map(|i| format!("F{i}")).collect::<Vec<_>>();
    let mut schema = json!({"type":"object","additionalProperties":false,"required":["facts","deletes"],"properties":{
        "facts":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["fact_id","about","kind","existing","new","adds","same_as_fact"],"properties":{
            "fact_id":{"type":"string","enum":ids},"about":{"type":"string"},"kind":{"type":"string","enum":["momentary","lasting"]},"adds":{"type":"string","enum":["yes","no"]},"new":{"type":"array","items":{"type":"string"}},"same_as_fact":{"type":["string","null"]},
            "existing":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["observation_id","observation_about","effect","observation_text","text"],"properties":{"observation_id":{"type":"string"},"observation_about":{"type":"string"},"effect":{"type":"string","enum":["unrelated","repeats","changes","ends"]},"observation_text":{"type":"string"},"text":{"type":"string"}}}}
        }}},"deletes":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["observation_id","merged_into","reason"],"properties":{"observation_id":{"type":"string"},"merged_into":{"type":["string","null"]},"reason":{"type":"string"}}}}
    }});
    if strict {
        let variants = [
            (vec!["unrelated"], false, false),
            (vec!["repeats"], true, false),
            (vec!["changes", "ends"], true, true),
        ].into_iter().map(|(effects, copy, rewrite)| {
            let mut fields = json!({"observation_id":{"type":"string"},"observation_about":{"type":"string"},"effect":{"type":"string","enum":effects}});
            let mut required = vec!["observation_id","observation_about","effect"];
            if copy { fields["observation_text"] = json!({"type":"string"}); required.push("observation_text"); }
            if rewrite { fields["text"] = json!({"type":"string"}); required.push("text"); }
            json!({"type":"object","additionalProperties":false,"properties":fields,"required":required})
        }).collect::<Vec<_>>();
        schema["properties"]["facts"]["items"]["properties"]["existing"]["items"] =
            json!({"anyOf":variants});
    }
    Schema::try_from(schema).map_err(|error| anyhow::Error::from(error).into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidation::test_fact;
    use hs_core::types::FactType;

    #[test]
    fn prompt_pins_fact_ids_and_uses_local_minute_precision_and_source_caps() {
        let facts = [test_fact("One", &[], FactType::World)];
        let source = test_fact("Evidence", &[], FactType::World);
        let mut obs = test_fact("Observed", &[], FactType::Observation);
        std::sync::Arc::make_mut(&mut obs).source_memory_ids = Some(vec![source.id, source.id]);
        std::sync::Arc::make_mut(&mut obs).mentioned_at =
            Some("2025-01-02T00:03:07Z".parse().unwrap());
        let zone = TimeZone::get("Asia/Tokyo").unwrap();
        let config = HindsightConfig {
            default_timezone: "Asia/Tokyo".into(),
            consolidation_source_facts_max_tokens: 0,
            ..Default::default()
        };
        let closest = HashMap::from([(facts[0].id, vec![obs.id])]);
        let sources = HashMap::from([(
            source.id,
            ConsolidationEvidence {
                id: source.id,
                text: source.text.clone(),
                occurred_start: source.occurred_start,
                occurred_end: source.occurred_end,
                mentioned_at: source.mentioned_at,
            },
        )]);
        let settings = super::super::scope::ScopePolicy::new(&config).resolve(&[]);
        let templates = Templates::new(&config).unwrap();
        let observations = [obs];
        let index = BatchIndex::new(&facts, &observations);
        let prompt = build(
            &config,
            &settings,
            &templates,
            PromptInputs {
                facts: &facts,
                observations: &observations,
                closest: &closest,
                sources: &sources,
                index: &index,
            },
            &zone,
            None,
        )
        .unwrap();
        assert!(prompt.user.contains("2025-01-01T09:00+09:00"));
        assert!(prompt.user.contains("O1 (stated after this fact)"));
        assert!(prompt.user.contains("\"proof_count\": 1"));
        assert!(!prompt.user.contains("Evidence"));
        let value = serde_json::to_value(prompt.schema.as_ref()).unwrap();
        assert_eq!(
            value["properties"]["facts"]["items"]["properties"]["fact_id"]["enum"],
            json!(["F1"])
        );
        let strict = serde_json::to_value(schema(2, true).unwrap()).unwrap();
        assert_eq!(
            strict["properties"]["facts"]["items"]["properties"]["existing"]["items"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }
    fn rendering_fixture(
        count: usize,
    ) -> (
        Vec<Unit>,
        Vec<Unit>,
        HashMap<MemoryId, ConsolidationEvidence>,
    ) {
        let facts = vec![test_fact("Fact", &[], FactType::World)];
        let mut sources = HashMap::new();
        for n in 0..count.max(4) {
            let source = test_fact(
                &format!("Evidence {n} \n \" café 🐱 {}", "more evidence ".repeat(50)),
                &[],
                FactType::World,
            );
            sources.insert(
                source.id,
                ConsolidationEvidence {
                    id: source.id,
                    text: source.text.clone(),
                    occurred_start: source.occurred_start,
                    occurred_end: source.occurred_end,
                    mentioned_at: source.mentioned_at,
                },
            );
        }
        let ids: Vec<_> = sources.keys().copied().collect();
        let observations = (0..count)
            .map(|n| {
                let mut row = test_fact(
                    &format!("Observation {n} \" \n {}", "observed ".repeat(150)),
                    &[],
                    FactType::Observation,
                );
                let unit = Arc::make_mut(&mut row);
                unit.source_memory_ids = Some(vec![
                    ids[n % ids.len()],
                    ids[(n + 1) % ids.len()],
                    ids[n % ids.len()],
                    ids[0],
                ]);
                unit.mentioned_at = Some("2025-01-02T00:03:07Z".parse().unwrap());
                row
            })
            .collect();
        (facts, observations, sources)
    }

    #[test]
    fn streaming_prompt_rows_match_reference_spacing_and_budgets() {
        let (facts, observations, sources) = rendering_fixture(8);
        for (total, per) in [(0, -1), (-1, -1), (190, -1), (-1, 100), (3000, 250)] {
            let config = HindsightConfig {
                consolidation_source_facts_max_tokens: total,
                consolidation_source_facts_max_tokens_per_observation: per,
                ..Default::default()
            };
            let settings = super::super::scope::ScopePolicy::new(&config).resolve(&[]);
            let zone = TimeZone::get("Asia/Tokyo").unwrap();
            let old = baseline_observation_rows(
                &config,
                &settings,
                &facts,
                &observations,
                &sources,
                &zone,
            );
            let new = observation_rows(&config, &settings, &facts, &observations, &sources, &zone);
            assert_eq!(old, new);
            assert_eq!(
                observation_rows(&config, &settings, &facts, &[], &sources, &zone),
                "[]"
            );
        }
    }

    #[test]
    #[ignore = "release prompt serialization benchmark"]
    fn benchmark_streamed_prompt_rows() {
        use std::{hint::black_box, time::Instant};
        for count in [8, 128, 512] {
            let (facts, observations, sources) = rendering_fixture(count);
            let config = HindsightConfig {
                consolidation_source_facts_max_tokens: -1,
                consolidation_source_facts_max_tokens_per_observation: -1,
                ..Default::default()
            };
            let settings = super::super::scope::ScopePolicy::new(&config).resolve(&[]);
            let zone = TimeZone::get("Asia/Tokyo").unwrap();
            let old = baseline_observation_rows(
                &config,
                &settings,
                &facts,
                &observations,
                &sources,
                &zone,
            );
            assert_eq!(
                old,
                observation_rows(&config, &settings, &facts, &observations, &sources, &zone)
            );
            let mut baseline = Vec::new();
            let mut candidate = Vec::new();
            for trial in 0..9 {
                for stream in [trial % 2 == 0, trial % 2 != 0] {
                    let start = Instant::now();
                    for _ in 0..20 {
                        let value = if stream {
                            observation_rows(
                                &config,
                                &settings,
                                &facts,
                                &observations,
                                &sources,
                                &zone,
                            )
                        } else {
                            baseline_observation_rows(
                                &config,
                                &settings,
                                &facts,
                                &observations,
                                &sources,
                                &zone,
                            )
                        };
                        black_box(value);
                    }
                    if trial > 0 {
                        if stream {
                            candidate.push(start.elapsed() / 20);
                        } else {
                            baseline.push(start.elapsed() / 20);
                        }
                    }
                }
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            eprintln!(
                "streamed prompt n={count}: baseline {:?}, candidate {:?}",
                baseline[4], candidate[4]
            );
        }
    }
    #[test]
    fn complete_streamed_prompt_matches_buffered_across_capacity_and_source_limits() {
        let (facts, observations, sources) = rendering_fixture(8);
        let zone = TimeZone::get("Asia/Tokyo").unwrap();
        for total in [0, -1, 190] {
            let config = HindsightConfig {
                consolidation_source_facts_max_tokens: total,
                ..Default::default()
            };
            let settings = super::super::scope::ScopePolicy::new(&config).resolve(&[]);
            let templates = Templates::new(&config).unwrap();
            let index = BatchIndex::new(&facts, &observations);
            let closest = HashMap::from([(facts[0].id, vec![observations[0].id])]);
            let inputs = PromptInputs {
                facts: &facts,
                observations: &observations,
                closest: &closest,
                sources: &sources,
                index: &index,
            };
            for capacity in [None, Some(0), Some(1), Some(50)] {
                let old = build_buffered(&config, &settings, &templates, inputs, &zone, capacity)
                    .unwrap();
                let new = build(&config, &settings, &templates, inputs, &zone, capacity).unwrap();
                assert_eq!(old.user, new.user);
                assert_eq!(old.system, new.system);
                assert_eq!(old.schema, new.schema);
            }
        }
    }

    #[test]
    #[ignore = "release complete prompt construction benchmark"]
    fn benchmark_complete_prompt_streaming() {
        use std::{hint::black_box, time::Instant};
        for count in [8, 128, 512] {
            let (facts, observations, sources) = rendering_fixture(count);
            let config = HindsightConfig {
                consolidation_source_facts_max_tokens: -1,
                consolidation_source_facts_max_tokens_per_observation: -1,
                ..Default::default()
            };
            let settings = super::super::scope::ScopePolicy::new(&config).resolve(&[]);
            let zone = TimeZone::get("Asia/Tokyo").unwrap();
            let templates = Templates::new(&config).unwrap();
            let index = BatchIndex::new(&facts, &observations);
            let closest = HashMap::new();
            let inputs = PromptInputs {
                facts: &facts,
                observations: &observations,
                closest: &closest,
                sources: &sources,
                index: &index,
            };
            let baseline =
                build_buffered(&config, &settings, &templates, inputs, &zone, None).unwrap();
            let streamed = build(&config, &settings, &templates, inputs, &zone, None).unwrap();
            assert_eq!(baseline.user, streamed.user);
            assert_eq!(baseline.system, streamed.system);
            assert_eq!(baseline.schema, streamed.schema);
            let mut old = Vec::new();
            let mut new = Vec::new();
            for trial in 0..9 {
                for direct in [trial % 2 == 0, trial % 2 != 0] {
                    let start = Instant::now();
                    for _ in 0..20 {
                        black_box(
                            if direct {
                                build(&config, &settings, &templates, inputs, &zone, None)
                            } else {
                                build_buffered(&config, &settings, &templates, inputs, &zone, None)
                            }
                            .unwrap(),
                        );
                    }
                    if trial > 0 {
                        if direct {
                            new.push(start.elapsed() / 20);
                        } else {
                            old.push(start.elapsed() / 20);
                        }
                    }
                }
            }
            old.sort_unstable();
            new.sort_unstable();
            eprintln!("complete prompt n={count}: {:?} -> {:?}", old[4], new[4]);
        }
    }
}

#[cfg(test)]
#[path = "prompt_golden.rs"]
mod golden;
