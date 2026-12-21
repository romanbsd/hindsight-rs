//! Repair fact-indexed model answers and convert them into scoped writes.
use super::{BatchIndex, Unit};
use hs_core::{Error, Result, types::MemoryId};
use indexmap::{IndexMap, IndexSet};
use jiff::tz::TimeZone;
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, LazyLock},
};

#[derive(Clone, Debug)]
pub(super) struct Write {
    pub target: Option<MemoryId>,
    pub text: String,
    pub sources: IndexSet<MemoryId>,
}

#[derive(Clone, Debug)]
pub(super) struct Delete {
    pub id: MemoryId,
    pub merged_into: Option<MemoryId>,
    pub is_merge: bool,
}

#[derive(Default, Debug)]
pub(super) struct Actions {
    pub writes: Vec<Write>,
    pub deletes: Vec<Delete>,
    pub unaddressed: Vec<MemoryId>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Decision {
    fact_id: String,
    kind: String,
    existing: Vec<Value>,
    adds: String,
    new: Vec<String>,
    same_as_fact: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Change {
    observation_id: String,
    effect: String,
    observation_text: String,
    text: String,
}

#[derive(Deserialize)]
struct DeleteAnswer {
    #[serde(alias = "id")]
    observation_id: String,
    #[serde(default)]
    merged_into: Option<String>,
}

pub(super) struct AnswerContext<'a> {
    pub facts: &'a [Unit],
    pub observations: &'a [Unit],
    pub closest: &'a Arc<HashMap<MemoryId, Vec<MemoryId>>>,
    pub index: &'a Arc<BatchIndex>,
    pub zone: &'a TimeZone,
    pub no_capacity: bool,
    pub scope_tags: &'a [String],
}

impl AnswerContext<'_> {
    fn resolve(&self, id: &str) -> Option<MemoryId> {
        if let Ok(id) = id.trim().parse::<MemoryId>() {
            return Some(id);
        }
        let (prefix, value) = id.trim().split_at_checked(1)?;
        let index = value.parse::<usize>().ok()?.checked_sub(1)?;
        match prefix {
            "F" => self.facts.get(index),
            "O" => self.observations.get(index),
            _ => None,
        }
        .map(|unit| unit.id)
    }
}

/// Parse the top-level reply, dropping malformed individual entries as Python does.
/// Guard every fact and observation target against the supplied pool before using it.
pub(super) fn normalize(body: &str, ctx: &AnswerContext<'_>) -> Result<Actions> {
    let body = body.trim();
    let body = body
        .strip_prefix("```json")
        .or_else(|| body.strip_prefix("```"))
        .and_then(|text| text.strip_suffix("```"))
        .map_or(body, str::trim);
    let mut value: Value = serde_json::from_str(body)
        .map_err(|_| Error::Upstream("Consolidation reply was not one JSON object".into()))?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| Error::Upstream("Consolidation reply was not an object".into()))?;
    let entries = object
        .remove("facts")
        .and_then(|value| match value {
            Value::Array(entries) => Some(entries),
            _ => None,
        })
        .ok_or_else(|| Error::Upstream("Consolidation reply has no facts array".into()))?;
    let mut decisions: Vec<_> = entries
        .into_iter()
        .filter_map(|entry| serde_json::from_value::<Decision>(entry).ok())
        .collect();
    if decisions.len() == ctx.facts.len() {
        for (decision, fact) in decisions.iter_mut().zip(ctx.facts) {
            if decision.fact_id.is_empty() {
                decision.fact_id = fact.id.to_string();
            }
        }
    }
    let deletes: Vec<DeleteAnswer> = object
        .remove("deletes")
        .map_or_else(|| Ok(Vec::new()), serde_json::from_value)
        .map_err(|_| Error::Upstream("Invalid consolidation deletes".into()))?;
    let mut state = Assembler::new(ctx);
    for decision in decisions {
        state.process(decision)?;
    }
    Ok(state.finish(deletes))
}

struct Assembler<'a, 'b> {
    ctx: &'a AnswerContext<'b>,
    actions: Actions,
    settled: HashSet<MemoryId>,
    newest: Option<jiff::Timestamp>,
    updates: IndexMap<MemoryId, Write>,
    creates: IndexMap<String, Write>,
    first_create: HashMap<MemoryId, usize>,
    history: HashMap<MemoryId, EarlierStates>,
}

impl<'a, 'b> Assembler<'a, 'b> {
    fn new(ctx: &'a AnswerContext<'b>) -> Self {
        Self {
            ctx,
            actions: Actions::default(),
            settled: HashSet::new(),
            newest: ctx.facts.iter().filter_map(|fact| fact.mentioned_at).max(),
            updates: IndexMap::new(),
            creates: IndexMap::new(),
            first_create: HashMap::new(),
            history: HashMap::new(),
        }
    }

    fn marked(&self, fact: &Unit, observation: &Unit) -> bool {
        self.ctx
            .closest
            .get(&fact.id)
            .is_some_and(|ids| ids.iter().take(3).any(|id| *id == observation.id))
            || self.newest.is_none_or(|newest| {
                super::prompt::timestamp_after(Some(newest), observation.mentioned_at)
            })
    }

    fn process(&mut self, mut decision: Decision) -> Result<()> {
        let Some(fid) = self
            .ctx
            .resolve(&decision.fact_id)
            .filter(|id| self.ctx.index.facts.contains_key(id))
        else {
            return Ok(());
        };
        let fact = &self.ctx.facts[self.ctx.index.facts[&fid]];
        if decision.kind == "momentary" {
            self.settled.insert(fid);
            return Ok(());
        }
        let mut history = false;
        for raw in std::mem::take(&mut decision.existing) {
            let Ok(change) = serde_json::from_value::<Change>(raw) else {
                continue;
            };
            history |= self.change(fact, &mut decision, change)?;
        }
        if self.ctx.no_capacity && decision.adds == "no" {
            self.settled.insert(fid);
        }
        if !history && decision.adds != "no" {
            for text in decision
                .new
                .into_iter()
                .map(clean)
                .filter(|text| !text.trim().is_empty())
            {
                self.create(fid, text);
            }
        }
        if !self.first_create.contains_key(&fid)
            && let Some(index) = decision
                .same_as_fact
                .as_deref()
                .and_then(|id| self.ctx.resolve(id))
                .and_then(|id| self.first_create.get(&id))
        {
            self.creates
                .get_index_mut(*index)
                .expect("create index is stable until finish")
                .1
                .sources
                .insert(fid);
            self.settled.insert(fid);
        }
        Ok(())
    }

    // Model hallucinations may refer to another fact or to a sentence created in this answer.
    fn change(&mut self, fact: &Unit, decision: &mut Decision, mut change: Change) -> Result<bool> {
        change.text = clean(change.text);
        if !matches!(change.effect.as_str(), "repeats" | "changes" | "ends") {
            return Ok(false);
        }
        let fid = fact.id;
        let resolved = self.ctx.resolve(&change.observation_id);
        let Some(observation) = resolved
            .and_then(|id| self.ctx.index.observations.get(&id))
            .map(|&position| &self.ctx.observations[position])
        else {
            if resolved.is_some_and(|id| self.ctx.index.facts.contains_key(&id))
                && !change.text.trim().is_empty()
                && change.effect != "repeats"
            {
                decision.new.insert(0, change.text);
                decision.adds = "yes".into();
            } else if change.effect == "repeats"
                && let Some(twin) = self.creates.values_mut().find(|write| {
                    write.text.trim() == change.observation_text.trim()
                        || write.text.trim() == change.text.trim()
                })
            {
                twin.sources.insert(fid);
                self.settled.insert(fid);
            }
            return Ok(false);
        };
        let oid = observation.id;
        let later = super::prompt::stated_after(fact, observation);
        if change.effect == "repeats" || later && !self.marked(fact, observation) {
            self.updates
                .entry(oid)
                .or_insert_with(|| Write {
                    target: Some(oid),
                    text: observation.text.clone(),
                    sources: IndexSet::new(),
                })
                .sources
                .insert(fid);
            self.settled.insert(fid);
            return Ok(false);
        }
        let base = self
            .updates
            .get(&oid)
            .map_or(observation.text.as_str(), |write| write.text.as_str());
        let text = if later {
            let states = self
                .history
                .entry(oid)
                .or_insert_with(|| EarlierStates::new(base));
            let sentence = fact.text.split(" | ").next().unwrap_or_default().trim();
            let note = fact.mentioned_at.map_or_else(
                || format!("({sentence})"),
                |at| {
                    format!(
                        "({}: {sentence})",
                        at.to_zoned_datetime(self.ctx.zone.clone())
                            .strftime("%Y-%m-%d %H:%M")
                    )
                },
            );
            states.insert(note);
            None
        } else if change.text.trim().is_empty() {
            return Err(Error::Upstream(format!(
                "Fact {} changes an observation without the new text",
                decision.fact_id
            )));
        } else {
            self.history.remove(&oid);
            Some(change.text)
        };
        let write = self.updates.entry(oid).or_insert_with(|| Write {
            target: Some(oid),
            text: String::new(),
            sources: IndexSet::new(),
        });
        if let Some(text) = text {
            write.text = text;
        }
        write.sources.insert(fid);
        self.settled.insert(fid);
        Ok(later)
    }

    fn create(&mut self, fid: MemoryId, text: String) {
        // D-085: identical sentences within one answer retain every contributing fact.
        let normalized = normalized_text(&text);
        let entry = self.creates.entry(normalized);
        let index = entry.index();
        let write = entry.or_insert_with(|| Write {
            target: None,
            text,
            sources: IndexSet::new(),
        });
        write.sources.insert(fid);
        self.first_create.entry(fid).or_insert(index);
        self.settled.insert(fid);
    }

    fn finish(mut self, deletes: Vec<DeleteAnswer>) -> Actions {
        let mut gone = HashSet::new();
        for delete in deletes {
            if let Some(id) = self
                .ctx
                .resolve(&delete.observation_id)
                .filter(|id| self.ctx.index.observations.contains_key(id))
            {
                let merged_into = delete
                    .merged_into
                    .as_deref()
                    .and_then(|target| self.ctx.resolve(target))
                    .filter(|target| {
                        *target != id && self.ctx.index.observations.contains_key(target)
                    });
                if gone.insert(id) {
                    self.actions.deletes.push(Delete {
                        id,
                        merged_into,
                        is_merge: delete.merged_into.is_some(),
                    });
                }
            }
        }
        // Deletes of a rewrite target take precedence; materialize surviving historical notes once.
        self.updates.retain(|id, _| !gone.contains(id));
        for (id, states) in self.history {
            if let Some(write) = self.updates.get_mut(&id) {
                write.text = states.render();
            }
        }
        // Exact same-scope creates become evidence on the surviving observation,
        // including its final rewrite from this answer. Dropping a duplicate
        // sentence must not orphan the facts that produced it.
        if !self.creates.is_empty() {
            let mut seen = HashMap::new();
            for observation in self.ctx.observations.iter().filter(|unit| {
                !gone.contains(&unit.id)
                    && unit.tags.len() == self.ctx.scope_tags.len()
                    && self
                        .ctx
                        .scope_tags
                        .iter()
                        .all(|tag| unit.tags.contains(tag))
            }) {
                let text = self
                    .updates
                    .get(&observation.id)
                    .map_or(observation.text.as_str(), |write| write.text.as_str());
                seen.entry(normalized_text(text)).or_insert(observation);
            }
            self.creates.retain(|normalized, write| {
                if let Some(observation) = seen.get(normalized) {
                    self.updates
                        .entry(observation.id)
                        .or_insert_with(|| Write {
                            target: Some(observation.id),
                            text: observation.text.clone(),
                            sources: IndexSet::new(),
                        })
                        .sources
                        .extend(write.sources.iter().copied());
                    false
                } else {
                    true
                }
            });
        }
        self.actions.writes.extend(self.updates.into_values());
        self.actions.writes.extend(self.creates.into_values());
        // In the reference, a valid reply declining a fact on its own is a skip;
        // a batch omission is asked again before any of its facts are stamped.
        if self.ctx.facts.len() == 1 && self.settled.is_empty() {
            self.settled.insert(self.ctx.facts[0].id);
        }
        self.actions.unaddressed = self
            .ctx
            .facts
            .iter()
            .filter(|fact| !self.settled.contains(&fact.id))
            .map(|fact| fact.id)
            .collect();
        self.actions
    }
}

pub(super) use hs_core::prompt::sanitize_text as clean;
pub(super) fn normalized_text(text: &str) -> String {
    let mut words = text.split_whitespace();
    let mut normalized = words.next().unwrap_or_default().to_owned();
    for word in words {
        normalized.push(' ');
        normalized.push_str(word);
    }
    normalized
}
fn end_sentence(text: &str) -> String {
    let text = text.trim();
    if text.ends_with(['.', '!', '?', ')', '。', '！', '？', '）']) {
        text.to_owned()
    } else {
        format!("{text}.")
    }
}
struct EarlierStates {
    head: String,
    notes: BTreeSet<String>,
}
impl EarlierStates {
    fn new(text: &str) -> Self {
        static NOTE: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"\s+\(\d{4}-\d{2}-\d{2} \d{2}:\d{2}: ")
                .expect("literal note pattern")
        });
        let text = text.trim();
        let mut positions = NOTE.find_iter(text).map(|m| m.start()).peekable();
        let head = end_sentence(&text[..positions.peek().copied().unwrap_or(text.len())]);
        let mut states = Self {
            head,
            notes: BTreeSet::new(),
        };
        while let Some(start) = positions.next() {
            let end = positions.peek().copied().unwrap_or(text.len());
            states.insert(text[start..end].trim().to_owned());
        }
        states
    }

    fn insert(&mut self, note: String) {
        self.notes.insert(note);
        if self.notes.len() > 3 {
            self.notes.pop_first();
        }
    }

    fn render(self) -> String {
        let mut result = self.head;
        for note in self.notes.into_iter().rev() {
            result.push(' ');
            result.push_str(&note);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidation::test_fact;
    use hs_core::types::FactType;
    use serde_json::json;

    #[test]
    fn repairs_missing_and_invented_ids_and_merges_repeated_actions() {
        let facts = [
            test_fact("Alpha", &[], FactType::World),
            test_fact("Alpha again", &[], FactType::World),
            test_fact("Beta", &[], FactType::World),
            test_fact("Chatter", &[], FactType::World),
        ];
        let observations = [];
        let closest = Arc::new(HashMap::new());
        let zone = TimeZone::UTC;
        let index = Arc::new(BatchIndex::new(&facts, &observations));
        let ctx = AnswerContext {
            facts: &facts,
            observations: &observations,
            closest: &closest,
            index: &index,
            zone: &zone,
            no_capacity: false,
            scope_tags: &[],
        };
        let actions=normalize(&json!({"facts":[{"kind":"lasting","new":["Alpha"]},
            {"kind":"lasting","adds":"no","existing":[{"observation_id":"invented","effect":"repeats","observation_text":"Alpha"}]},
            {"kind":"lasting","existing":[{"observation_id":"F3","effect":"changes","text":"Beta"}]},{"kind":"momentary"}],"deletes":[{"id":"O9"}]}).to_string(),&ctx).unwrap();
        assert_eq!(actions.writes.len(), 2);
        assert_eq!(
            actions.writes[0]
                .sources
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [facts[0].id, facts[1].id]
        );
        assert_eq!(
            actions.writes[1]
                .sources
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [facts[2].id]
        );
        assert_eq!(actions.deletes.len(), 0);
    }

    #[test]
    fn later_fact_rewrite_then_repeat_preserves_one_write_and_all_evidence() {
        let facts = [
            test_fact("Bar", &[], FactType::World),
            test_fact("Bar again", &[], FactType::World),
        ];
        let observations = [test_fact("Foo", &[], FactType::Observation)];
        let closest = Arc::new(HashMap::new());
        let zone = TimeZone::UTC;
        let index = Arc::new(BatchIndex::new(&facts, &observations));
        let ctx = AnswerContext {
            facts: &facts,
            observations: &observations,
            closest: &closest,
            index: &index,
            zone: &zone,
            no_capacity: false,
            scope_tags: &[],
        };
        let actions=normalize(&json!({"facts":[{"fact_id":"F1","adds":"no","existing":[{"observation_id":"O1","effect":"ends","text":"Bar"}]},{"fact_id":"F2","adds":"no","existing":[{"observation_id":"O1","effect":"repeats"}]}]}).to_string(),&ctx).unwrap();
        assert_eq!(actions.writes.len(), 1);
        assert_eq!(actions.writes[0].text, "Bar");
        assert_eq!(
            actions.writes[0]
                .sources
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [facts[0].id, facts[1].id]
        );
        assert_eq!(actions.writes[0].target, Some(observations[0].id));
        assert!(normalize(&json!({"facts":[{"fact_id":"F1","existing":[{"observation_id":"O1","effect":"changes"}]}]}).to_string(),&ctx).is_err());
        assert!(normalize("[]", &ctx).is_err());
        let ignored = normalize("{\"facts\":[]}", &ctx).unwrap();
        assert_eq!(ignored.unaddressed, [facts[0].id, facts[1].id]);
        assert!(ignored.writes.is_empty());
    }

    #[test]
    fn partial_reply_preserves_decisions_and_marks_only_omitted_facts_for_retry() {
        let facts = [
            test_fact("Known", &["scope"], FactType::World),
            test_fact("Chatter", &["scope"], FactType::World),
            test_fact("Forgotten", &["scope"], FactType::World),
        ];
        let observations = [
            test_fact("Same claim", &["scope", "private"], FactType::Observation),
            test_fact("Same claim", &["scope"], FactType::Observation),
        ];
        let closest = Arc::new(HashMap::new());
        let tags = vec!["scope".to_owned()];
        let index = Arc::new(BatchIndex::new(&facts, &observations));
        let ctx = AnswerContext {
            facts: &facts,
            observations: &observations,
            index: &index,
            closest: &closest,
            zone: &TimeZone::UTC,
            no_capacity: false,
            scope_tags: &tags,
        };
        let answer = normalize(
            &json!({"facts":[{"fact_id":"F1","new":["Same claim"]},
            {"fact_id":"F2","kind":"momentary"}]})
            .to_string(),
            &ctx,
        )
        .unwrap();
        assert_eq!(answer.unaddressed, [facts[2].id]);
        assert_eq!(answer.writes.len(), 1);
        assert_eq!(answer.writes[0].target, Some(observations[1].id));
        assert_eq!(
            answer.writes[0].sources.iter().copied().collect::<Vec<_>>(),
            [facts[0].id]
        );
        let index = Arc::new(BatchIndex::new(&facts[2..], &observations));
        let singleton = AnswerContext {
            facts: &facts[2..],
            index: &index,
            ..ctx
        };
        assert_eq!(
            normalize("{\"facts\":[]}", &singleton).unwrap().unaddressed,
            [] as [MemoryId; 0]
        );
    }

    #[test]
    fn earlier_states_reset_on_a_forward_rewrite_and_keep_all_proofs() {
        let mut facts = [
            test_fact("First earlier fact", &[], FactType::World),
            test_fact("Second earlier fact", &[], FactType::World),
            test_fact("Forward fact", &[], FactType::World),
            test_fact("Earlier after reset", &[], FactType::World),
        ];
        for (fact, at) in facts.iter_mut().zip([
            "2025-01-01T00:00:00Z",
            "2025-01-02T00:00:00Z",
            "2025-01-06T00:00:00Z",
            "2025-01-03T00:00:00Z",
        ]) {
            Arc::make_mut(fact).mentioned_at = Some(at.parse().unwrap());
        }
        let mut observations = [test_fact(
            "Current. (2024-12-01 00:00: Old.)",
            &[],
            FactType::Observation,
        )];
        Arc::make_mut(&mut observations[0]).mentioned_at =
            Some("2025-01-05T00:00:00Z".parse().unwrap());
        let index = Arc::new(BatchIndex::new(&facts, &observations));
        let closest = Arc::new(
            facts
                .iter()
                .map(|fact| (fact.id, vec![observations[0].id]))
                .collect(),
        );
        let ctx = AnswerContext {
            facts: &facts,
            observations: &observations,
            index: &index,
            closest: &closest,
            zone: &TimeZone::UTC,
            no_capacity: false,
            scope_tags: &[],
        };
        let changes: Vec<_>=(1..=4).map(|n|json!({"fact_id":format!("F{n}"),"adds":"no","existing":[{"observation_id":"O1","effect":"changes","text":"Replacement"}]})).collect();
        let result = normalize(&json!({"facts":changes}).to_string(), &ctx).unwrap();
        assert_eq!(result.writes.len(), 1);
        assert_eq!(
            result.writes[0].text,
            "Replacement. (2025-01-03 00:00: Earlier after reset)"
        );
        assert_eq!(
            result.writes[0].sources.iter().copied().collect::<Vec<_>>(),
            facts.iter().map(|fact| fact.id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn earlier_states_keeps_three_most_recent_unique_notes() {
        let mut states = EarlierStates::new("New. (2024-01-01 14:00: Old.)");
        for note in [
            "(2025-01-01 14:00: Updated.)",
            "(2023-01-01 14:00: Older.)",
            "(2022-01-01 14:00: Oldest.)",
            "(2025-01-01 14:00: Updated.)",
        ] {
            states.insert(note.to_owned());
        }
        assert_eq!(
            states.render(),
            "New. (2025-01-01 14:00: Updated.) (2024-01-01 14:00: Old.) (2023-01-01 14:00: Older.)"
        );
    }
    #[test]
    fn duplicate_creates_are_filtered_against_the_final_rewrite() {
        let facts = [
            test_fact("Change", &[], FactType::World),
            test_fact("Duplicate", &[], FactType::World),
            test_fact("Fresh", &[], FactType::World),
        ];
        let observations = [test_fact("Original", &[], FactType::Observation)];
        let index = Arc::new(BatchIndex::new(&facts, &observations));
        let closest = Arc::new(HashMap::new());
        let ctx = AnswerContext {
            facts: &facts,
            observations: &observations,
            index: &index,
            closest: &closest,
            zone: &TimeZone::UTC,
            no_capacity: false,
            scope_tags: &[],
        };
        let body = json!({"facts":[
            {"fact_id":"F1","adds":"no","existing":[{"observation_id":"O1","effect":"changes","text":"Replacement text"}]},
            {"fact_id":"F2","adds":"yes","new":["Replacement  text"]},
            {"fact_id":"F3","adds":"yes","new":["Fresh text","Fresh  text"]}
        ]});
        let result = normalize(&body.to_string(), &ctx).unwrap();
        assert_eq!(result.writes.len(), 2);
        assert_eq!(result.writes[0].target, Some(observations[0].id));
        assert_eq!(result.writes[0].text, "Replacement text");
        assert_eq!(
            result.writes[0].sources.iter().copied().collect::<Vec<_>>(),
            [facts[0].id, facts[1].id]
        );
        assert_eq!(result.writes[1].text, "Fresh text");
        assert_eq!(
            result.writes[1].sources.iter().copied().collect::<Vec<_>>(),
            [facts[2].id]
        );
    }
}
