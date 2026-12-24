//! Resolve evidence-only restatements and chatter before asking the writer.
use super::{
    BatchIndex, Run, Unit,
    normalize::{Actions, Write},
};
use futures_util::{StreamExt, stream};
use hs_core::{Error, Result, types::MemoryId};
use hs_models::decide::{
    DecisionModel, DecisionOperation, DecisionQuestion, DecisionResponse, Instructions, Question,
};
use indexmap::{IndexMap, IndexSet};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

pub(super) const MAX_CANDIDATES: usize = 10;
const RELATION: [(&str, &str); 4] = [
    (
        "restates",
        "Some existing observation already says what `new_fact` says, about the same entity, even if in other words: a paraphrase, a synonym, a shorter or vaguer version of it. Storing `new_fact` would add nothing.",
    ),
    (
        "new",
        "`new_fact` says something no existing observation says: a new entity, or a new attribute of a known one. It does not touch anything an observation says: it does not change it, and does not make a vague part of it specific.",
    ),
    (
        "changes",
        "`new_fact` touches what an existing observation says: it changes, corrects, reverses or retires it; updates a count, member, status or value in it; makes a vague part of it specific (it names who, where or what the observation only hints at, like 'her home country'); or tells an earlier state of it.",
    ),
    (
        "chatter",
        "`new_fact` is passing chatter (a greeting, thanks, a momentary activity, what is on a screen right now) with no lasting knowledge in it.",
    ),
];

/// A missing map entry leaves the fact to the writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TriageVerdict {
    Restates(MemoryId),
    Chatter,
}
pub(super) type Verdicts = IndexMap<MemoryId, TriageVerdict>;

impl Run<'_> {
    pub(super) async fn triage(
        &self,
        facts: &[Unit],
        observations: &[Unit],
        closest: &HashMap<MemoryId, Vec<MemoryId>>,
        index: &BatchIndex,
        custom_mission: bool,
    ) -> Result<Verdicts> {
        if !self.config.consolidation_use_decision_model || observations.is_empty() {
            return Ok(Verdicts::new());
        }
        let Some(model) = self
            .engine
            .consolidation_decision
            .get_or_try_init(|| async {
                DecisionModel::from_config(&self.engine.config, DecisionOperation::Consolidation)
            })
            .await?
        else {
            return Ok(Verdicts::new());
        };
        // Collect the lazy futures: borrowing closures inside the stream would make it non-Send.
        let jobs: Vec<_> = facts.iter().filter_map(|fact| {
            let candidates: Vec<_> = closest.get(&fact.id).into_iter().flatten()
                .take(MAX_CANDIDATES)
                .filter_map(|id| index.observations.get(id).map(|&position| &observations[position]))
                .collect();
            (!candidates.is_empty()).then_some((fact,candidates))
        }).map(|(fact,candidates)| async move {
            let result = async {
                let _permit = self.engine.llm_slots.acquire().await.map_err(|_| Error::Cancelled)?;
                ask(model, fact, &candidates).await
            };
            let result = tokio::select! {
                () = self.context.cancel.cancelled() => return Err(Error::Cancelled),
                result = result => result,
            };
            match result {
                Ok(answer) => Ok(verdict(&answer, fact, &candidates, custom_mission).map(|v| (fact.id,v))),
                Err(Error::Cancelled) => Err(Error::Cancelled),
                Err(error) => {
                    tracing::warn!(%error, "Consolidation triage failed; leaving fact to writer");
                    Ok(None)
                }
            }
        }).collect();
        let mut jobs = stream::iter(jobs).buffered(4);
        let mut verdicts = Verdicts::new();
        while let Some(result) = jobs.next().await {
            if let Some((fact, verdict)) = result? {
                verdicts.insert(fact, verdict);
            }
        }
        Ok(verdicts)
    }
}

fn dated(unit: &Unit, text: &str, stated: &str) -> Value {
    let mut value = serde_json::Map::new();
    value.insert("text".into(), json!(text));
    for (key, timestamp) in [
        ("occurred_start", unit.occurred_start),
        ("occurred_end", unit.occurred_end),
        (stated, unit.mentioned_at),
    ] {
        if let Some(timestamp) = timestamp {
            let date = timestamp
                .to_zoned_datetime(jiff::tz::TimeZone::UTC)
                .date()
                .to_string();
            value.insert(key.into(), json!(date));
        }
    }
    Value::Object(value)
}

fn choice(
    id: &str,
    instructions: String,
    criteria: impl IntoIterator<Item = (String, String)>,
) -> DecisionQuestion {
    DecisionQuestion {
        id: id.into(),
        question: Question::Choice {
            instructions: Instructions::Text(instructions),
            criteria: criteria
                .into_iter()
                .map(|(key, text)| (key, Some(text)))
                .collect(),
        },
    }
}

async fn ask(model: &DecisionModel, fact: &Unit, candidates: &[&Unit]) -> Result<DecisionResponse> {
    let mut questions = Vec::with_capacity(2 + candidates.len() * 2);
    questions.push(choice(
        "relation",
        "How does `new_fact` relate to `existing_observations`?".into(),
        RELATION.map(|(key, text)| (key.into(), text.into())),
    ));
    let observations: BTreeMap<_, _> = candidates
        .iter()
        .enumerate()
        .map(|(index, unit)| {
            (
                format!("o{index}"),
                dated(unit, &unit.text, "last_stated_on"),
            )
        })
        .collect();
    if candidates.len() > 1 {
        questions.push(choice(
            "match",
            "Which existing observation is about the same entity and attribute as `new_fact`?"
                .into(),
            observations
                .keys()
                .map(|key| (key.clone(), format!("`existing_observations.{key}`"))),
        ));
    }
    for key in observations.keys() {
        questions.push(choice(&format!("covers_{key}"),
            format!("Does `existing_observations.{key}` already say what `new_fact` says, even in other words?"), [
                ("yes".into(), format!("Everything `new_fact` says is already in `existing_observations.{key}`, for the same entity, possibly paraphrased.")),
                ("no".into(), format!("`new_fact` says something `existing_observations.{key}` does not, or is about a different entity.")),
            ]));
        questions.push(choice(&format!("touches_{key}"),
            format!("Knowing `new_fact`, should `existing_observations.{key}` now be worded differently or more precisely?"), [
                ("yes".into(), format!("`new_fact` makes something in `existing_observations.{key}` out of date or wrong, or tells what a vague part of it refers to (who 'he' is, where 'her home country' is, what 'the project' is), so the observation should now say it.")),
                ("no".into(), format!("`existing_observations.{key}` stays right and complete as it is; `new_fact` is about something else, or adds only a separate detail.")),
            ]));
    }
    let sentence = fact.text.split(" | ").next().unwrap_or_default().trim();
    let state = json!({"new_fact": dated(fact, sentence, "stated_on"), "existing_observations": observations});
    model
        .ask_object(&state, &questions, "decision_consolidation_triage")
        .await
}

fn picked<'a>(response: &'a DecisionResponse, id: &str) -> Option<&'a str> {
    let answer = response.answers.get(id)?;
    answer
        .probabilities
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(key, _)| key.as_str())
        .or(answer.choice.as_deref())
}

fn verdict(
    response: &DecisionResponse,
    fact: &Unit,
    candidates: &[&Unit],
    custom_mission: bool,
) -> Option<TriageVerdict> {
    if candidates.iter().enumerate().any(|(i, observation)| {
        picked(response, &format!("touches_o{i}")) == Some("yes")
            && !matches!((fact.mentioned_at, observation.mentioned_at), (Some(fact),Some(observation)) if observation > fact)
    }) {
        return None;
    }
    match picked(response, "relation") {
        Some("chatter") if !custom_mission => Some(TriageVerdict::Chatter),
        Some("restates") => {
            let target = picked(response, "match").unwrap_or("o0");
            let index = target.strip_prefix('o')?.parse::<usize>().ok()?;
            let observation = candidates.get(index)?;
            (picked(response, &format!("covers_{target}")) == Some("yes"))
                .then_some(TriageVerdict::Restates(observation.id))
        }
        _ => None,
    }
}

pub(super) fn apply(
    verdicts: Verdicts,
    actions: &mut Actions,
    observations: &[Unit],
    index: &BatchIndex,
) {
    if verdicts
        .values()
        .all(|verdict| *verdict == TriageVerdict::Chatter)
    {
        return;
    }
    let deleted: HashMap<_, _> = actions
        .deletes
        .iter()
        .map(|delete| (delete.id, delete.merged_into))
        .collect();
    let mut writes: HashMap<_, _> = actions
        .writes
        .iter()
        .enumerate()
        .filter_map(|(i, write)| write.target.map(|target| (target, i)))
        .collect();
    for (fact, target) in verdicts {
        let TriageVerdict::Restates(mut target) = target else {
            continue;
        };
        if let Some(survivor) = deleted.get(&target) {
            let Some(survivor) = survivor else { continue };
            target = *survivor;
        }
        let Some(&position) = index.observations.get(&target) else {
            continue;
        };
        if deleted.contains_key(&target) {
            continue;
        }
        let position = *writes.entry(target).or_insert_with(|| {
            let i = actions.writes.len();
            actions.writes.push(Write {
                target: Some(target),
                text: observations[position].text.clone(),
                sources: IndexSet::new(),
            });
            i
        });
        actions.writes[position].sources.insert(fact);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidation::{normalize::Delete, test_fact};
    use hs_core::types::FactType;
    use std::sync::Arc;

    fn answer(relation: &str, target: &str, touches: &str) -> DecisionResponse {
        serde_json::from_value(json!({"answers":{
            "relation": {"choice":relation},
            "match":{"choice":target},
            "covers_o0":{"choice":"yes"},
            "touches_o0":{"choice":touches}
        }}))
        .unwrap()
    }

    #[test]
    fn triage_only_settles_consistent_verdicts() {
        let fact = test_fact("new", &[], FactType::World);
        let mut observation = test_fact("prior", &[], FactType::Observation);
        let verdict_for = |answer: &DecisionResponse, observation: &Unit, custom| {
            verdict(answer, &fact, &[observation], custom)
        };
        assert_eq!(
            verdict_for(&answer("restates", "o0", "no"), &observation, false),
            Some(TriageVerdict::Restates(observation.id))
        );
        assert_eq!(
            verdict_for(&answer("restates", "o99", "no"), &observation, false),
            None
        );
        assert_eq!(
            verdict_for(&answer("restates", "o0", "yes"), &observation, false),
            None
        );
        assert_eq!(
            verdict_for(&answer("chatter", "o0", "no"), &observation, false),
            Some(TriageVerdict::Chatter)
        );
        assert_eq!(
            verdict_for(&answer("chatter", "o0", "no"), &observation, true),
            None
        );
        Arc::make_mut(&mut observation).mentioned_at =
            Some("2025-01-01T00:00:30Z".parse().unwrap());
        assert_eq!(
            verdict_for(&answer("restates", "o0", "yes"), &observation, false),
            Some(TriageVerdict::Restates(observation.id))
        );
    }

    #[test]
    fn restatement_follows_merge_survivor_but_never_resurrects_retired_target() {
        let facts = [
            test_fact("one", &[], FactType::World),
            test_fact("two", &[], FactType::World),
        ];
        let observations = [
            test_fact("a", &[], FactType::Observation),
            test_fact("b", &[], FactType::Observation),
            test_fact("c", &[], FactType::Observation),
        ];
        let index = BatchIndex::new(&facts, &observations);
        let mut actions = Actions {
            writes: vec![Write {
                target: Some(observations[2].id),
                text: "rewritten".into(),
                sources: IndexSet::new(),
            }],
            deletes: vec![
                Delete {
                    id: observations[0].id,
                    merged_into: Some(observations[2].id),
                    is_merge: true,
                },
                Delete {
                    id: observations[1].id,
                    merged_into: None,
                    is_merge: false,
                },
            ],
            ..Actions::default()
        };
        apply(
            Verdicts::from([
                (facts[0].id, TriageVerdict::Restates(observations[0].id)),
                (facts[1].id, TriageVerdict::Restates(observations[1].id)),
            ]),
            &mut actions,
            &observations,
            &index,
        );
        assert_eq!(actions.writes.len(), 1);
        assert_eq!(actions.writes[0].text, "rewritten");
        assert_eq!(
            actions.writes[0]
                .sources
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [facts[0].id]
        );
    }
}
