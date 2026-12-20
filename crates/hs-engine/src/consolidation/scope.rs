use super::Unit;
use hs_core::{
    Result,
    config::HindsightConfig,
    scopes::{TagPattern, write_scopes},
    types::{TagGroup, TagResolution, TagsMatch},
};
use hs_store::tags::TagFilter;
use indexmap::{Equivalent, IndexMap};
use serde_json::{Value, json};
use std::{collections::VecDeque, sync::Arc};

pub(super) type Scopes = Arc<[Vec<String>]>;
pub(super) type Group<T = Unit> = (Scopes, Vec<T>);

pub(super) fn filter(request: Option<&[Vec<String>]>) -> TagFilter {
    let Some(scopes) =
        request.filter(|scopes| !scopes.is_empty() && !scopes.iter().any(Vec::is_empty))
    else {
        return TagFilter::default();
    };
    TagFilter {
        groups: vec![TagGroup::Or {
            or: scopes
                .iter()
                .map(|tags| TagGroup::Leaf {
                    tags: tags.clone(),
                    r#match: TagsMatch::AllStrict,
                    resolve: TagResolution::Exact,
                })
                .collect(),
        }],
        ..TagFilter::default()
    }
}

#[derive(Hash)]
struct RawScope<'a>(&'a [String], Option<&'a Value>);
impl Equivalent<(Vec<String>, Option<Value>)> for RawScope<'_> {
    fn equivalent(&self, key: &(Vec<String>, Option<Value>)) -> bool {
        self.0 == key.0.as_slice() && self.1 == key.1.as_ref()
    }
}

/// Preserve oldest-first order within each group and fill a round fairly across groups.
pub(super) fn groups<T>(
    rows: Vec<T>,
    limit: usize,
    parallelism: usize,
    scope_input: impl Fn(&T) -> (&[String], Option<&Value>),
) -> Result<Vec<Group<T>>> {
    let quota = limit.div_ceil(parallelism.max(1));
    let mut chosen: IndexMap<Scopes, Vec<T>> = IndexMap::new();
    let mut overflow: IndexMap<usize, VecDeque<T>> = IndexMap::new();
    let mut total = 0;
    // Raw tag/scope specifications repeat across many retained facts. Cache
    // their resolved group index rather than cloning expanded combinations.
    let mut resolved = IndexMap::new();
    for row in rows {
        let (tags, scopes) = scope_input(&row);
        let raw = RawScope(tags, scopes);
        let index = if let Some(index) = resolved.get(&raw) {
            *index
        } else {
            let key = write_scopes(tags, scopes)?;
            let index = if let Some(index) = chosen.get_index_of(key.as_slice()) {
                index
            } else {
                chosen.insert_full(key.into(), Vec::new()).0
            };
            resolved.insert((tags.to_vec(), scopes.cloned()), index);
            index
        };
        let (_, group) = chosen
            .get_index_mut(index)
            .ok_or_else(|| anyhow::anyhow!("Missing scope group"))?;
        if group.len() < quota {
            group.push(row);
            total += 1;
            if total == limit {
                break;
            }
        } else {
            overflow.entry(index).or_default().push_back(row);
        }
    }
    while total < limit && !overflow.is_empty() {
        for (key, rows) in &mut overflow {
            if let Some(row) = rows.pop_front() {
                chosen
                    .get_index_mut(*key)
                    .ok_or_else(|| anyhow::anyhow!("Missing scope group"))?
                    .1
                    .push(row);
                total += 1;
                if total == limit {
                    break;
                }
            }
        }
        overflow.retain(|_, rows| !rows.is_empty());
    }
    Ok(chosen
        .into_iter()
        .filter(|(_, rows)| !rows.is_empty())
        .collect())
}

struct ScopeMatch {
    patterns: Vec<TagPattern>,
    exact: bool,
}
impl ScopeMatch {
    fn parse(value: &Value, exact: bool) -> Option<Self> {
        let patterns = value
            .as_array()?
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .filter(|pattern| !pattern.is_empty())
                    .map(TagPattern::new)
            })
            .collect::<Option<Vec<_>>>()?;
        (!patterns.is_empty()).then_some(Self { patterns, exact })
    }

    fn matches(&self, tags: &[String]) -> bool {
        !tags.is_empty()
            && self
                .patterns
                .iter()
                .all(|pattern| tags.iter().any(|tag| pattern.matches(tag)))
            && (!self.exact
                || tags
                    .iter()
                    .all(|tag| self.patterns.iter().any(|pattern| pattern.matches(tag))))
    }
}

#[derive(Clone, Default)]
struct Overrides {
    mission: Option<Arc<str>>,
    limit: Option<i64>,
    total: Option<i64>,
    per: Option<i64>,
}

#[derive(Clone)]
pub(super) struct ScopeSettings {
    pub observations_mission: Option<Arc<str>>,
    pub max_observations_per_scope: i64,
    pub consolidation_source_facts_max_tokens: i64,
    pub consolidation_source_facts_max_tokens_per_observation: i64,
}

pub(super) struct ScopePolicy {
    defaults: ScopeSettings,
    limits: Vec<(ScopeMatch, i64)>,
    strategies: Vec<(Vec<ScopeMatch>, Overrides)>,
}

fn parse_rule(scope: &Value) -> Option<ScopeMatch> {
    ScopeMatch::parse(
        scope.get("tags")?,
        scope.get("tags_match").and_then(Value::as_str) == Some("exact"),
    )
}

fn parse_strategy(strategy: &Value) -> Option<(Vec<ScopeMatch>, Overrides)> {
    let overrides = Overrides {
        mission: strategy
            .get("observations_mission")
            .and_then(Value::as_str)
            .filter(|mission| !mission.trim().is_empty())
            .map(Arc::from),
        limit: strategy
            .get("max_observations_per_scope")
            .and_then(Value::as_i64),
        total: strategy
            .get("consolidation_source_facts_max_tokens")
            .and_then(Value::as_i64),
        per: strategy
            .get("consolidation_source_facts_max_tokens_per_observation")
            .and_then(Value::as_i64),
    };
    if overrides.mission.is_none()
        && overrides.limit.is_none()
        && overrides.total.is_none()
        && overrides.per.is_none()
    {
        return None;
    }
    let scopes: Vec<_> = strategy
        .get("scopes")?
        .as_array()?
        .iter()
        .filter_map(parse_rule)
        .collect();
    (!scopes.is_empty()).then_some((scopes, overrides))
}

/// Preview the current first-strategy-wins policy over the queried scopes.
pub(super) fn strategy_preview(
    raw: &[Value],
    scopes: &[(Vec<String>, i64)],
    sample_limit: usize,
    complete: bool,
) -> Value {
    let mut winners = vec![None; scopes.len()];
    let parsed: Vec<_> = raw.iter().map(parse_strategy).collect();
    let hits: Vec<Vec<Vec<usize>>> = raw
        .iter()
        .enumerate()
        .map(|(i, strategy)| {
            strategy
                .get("scopes")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|rule| {
                    let pattern = parse_rule(rule);
                    let hits: Vec<_> = scopes
                        .iter()
                        .enumerate()
                        .filter_map(|(k, (tags, _))| {
                            pattern
                                .as_ref()
                                .is_some_and(|pattern| pattern.matches(tags))
                                .then_some(k)
                        })
                        .collect();
                    if parsed[i].is_some() {
                        for &k in &hits {
                            winners[k].get_or_insert(i);
                        }
                    }
                    hits
                })
                .collect()
        })
        .collect();
    let sample = |indices: &[usize]| {
        indices
            .iter()
            .take(sample_limit)
            .map(|&k| {
                json!({
                    "tags":scopes[k].0,"count":scopes[k].1,"handled_by":winners[k]
                })
            })
            .collect::<Vec<_>>()
    };
    let strategies:Vec<_>=hits.iter().enumerate().map(|(i,rules)|{
        let rules:Vec<_>=rules.iter().map(|hits|json!({
            "match_count":hits.len(),"taken_count":hits.iter().filter(|&&k|winners[k]!=Some(i)).count(),
            "observation_count":hits.iter().map(|&k|scopes[k].1).sum::<i64>(),"samples":sample(hits)
        })).collect();
        json!({"active":parsed[i].is_some(),"claimed_count":winners.iter().filter(|&&winner|winner==Some(i)).count(),"rules":rules})
    }).collect();
    let unclaimed: Vec<_> = winners
        .iter()
        .enumerate()
        .filter_map(|(k, winner)| winner.is_none().then_some(k))
        .collect();
    json!({"strategies":strategies,"default":{"match_count":unclaimed.len(),
        "observation_count":unclaimed.iter().map(|&k|scopes[k].1).sum::<i64>(),"samples":sample(&unclaimed)},
        "scopes_scanned":scopes.len(),"complete":complete})
}

impl ScopePolicy {
    pub fn new(base: &HindsightConfig) -> Self {
        let defaults = ScopeSettings {
            observations_mission: base.observations_mission.as_deref().map(Arc::from),
            max_observations_per_scope: base.max_observations_per_scope,
            consolidation_source_facts_max_tokens: base.consolidation_source_facts_max_tokens,
            consolidation_source_facts_max_tokens_per_observation: base
                .consolidation_source_facts_max_tokens_per_observation,
        };
        let limits = base
            .observation_scope_limits
            .iter()
            .flatten()
            .filter_map(|rule| {
                Some((
                    ScopeMatch::parse(rule.get("scope")?, true)?,
                    rule.get("limit")?.as_i64()?,
                ))
            })
            .collect();
        let strategies = base
            .consolidation_strategies
            .iter()
            .flatten()
            .filter_map(parse_strategy)
            .collect();
        Self {
            defaults,
            limits,
            strategies,
        }
    }

    /// Apply the first matching strategy, with the legacy scope cap as fallback.
    pub fn resolve(&self, tags: &[String]) -> ScopeSettings {
        let mut settings = self.defaults.clone();
        if let Some((_, limit)) = self
            .limits
            .iter()
            .find(|(pattern, _)| pattern.matches(tags))
        {
            settings.max_observations_per_scope = *limit;
        }
        if let Some((_, overrides)) = self
            .strategies
            .iter()
            .find(|(patterns, _)| patterns.iter().any(|pattern| pattern.matches(tags)))
        {
            if let Some(mission) = &overrides.mission {
                settings.observations_mission = Some(mission.clone());
            }
            if let Some(limit) = overrides.limit {
                settings.max_observations_per_scope = limit;
            }
            if let Some(total) = overrides.total {
                settings.consolidation_source_facts_max_tokens = total;
            }
            if let Some(per) = overrides.per {
                settings.consolidation_source_facts_max_tokens_per_observation = per;
            }
        }
        settings
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidation::test_fact;
    use hs_core::types::FactType;
    use serde_json::json;

    #[test]
    fn borrowed_scope_keys_match_owned_cache_entries() {
        let tags = vec!["a".to_owned(), "b".to_owned()];
        let scopes = serde_json::json!([["a"], ["b"]]);
        let mut cached = IndexMap::new();
        cached.insert((tags.clone(), Some(scopes.clone())), 1);
        cached.insert((tags.clone(), None), 2);
        assert_eq!(cached.get(&RawScope(&tags, Some(&scopes))), Some(&1));
        assert_eq!(cached.get(&RawScope(&tags, None)), Some(&2));
        assert_eq!(
            cached.get(&RawScope(&tags, Some(&serde_json::json!("shared")))),
            None
        );
    }

    #[test]
    fn fair_round_allocates_a_share_per_group_and_tops_up_oldest() {
        let mut rows: Vec<_> = (0..10)
            .map(|n| test_fact(&format!("a{n}"), &["a"], FactType::World))
            .collect();
        rows.extend([
            test_fact("b0", &["b"], FactType::World),
            test_fact("c0", &["c"], FactType::World),
        ]);
        let grouped = groups(rows, 6, 3, |row| {
            (&row.tags, row.observation_scopes.as_ref())
        })
        .unwrap();
        assert_eq!(
            grouped
                .iter()
                .map(|(_, group)| group
                    .iter()
                    .map(|row| row.text.as_str())
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            vec![vec!["a0", "a1", "a2", "a3"], vec!["b0"], vec!["c0"]]
        );
    }

    #[test]
    fn first_matching_strategy_overrides_only_declared_settings_and_legacy_limit() {
        let config = HindsightConfig {
            observations_mission: Some("Default".into()),
            max_observations_per_scope: 20,
            observation_scope_limits: Some(vec![json!({"scope":["topic:*","user:1"],"limit":5})]),
            consolidation_strategies: Some(vec![
                json!({"scopes":[{"tags":["topic:rust"],"tags_match":"exact"}],"observations_mission":"Exact"}),
                json!({"scopes":[{"tags":["topic:*"]}],"observations_mission":"First","consolidation_source_facts_max_tokens":200,"consolidation_source_facts_max_tokens_per_observation":37}),
                json!({"scopes":[{"tags":["topic:rust"],"tags_match":"all"}],"max_observations_per_scope":1}),
            ]),
            ..Default::default()
        };
        let policy = ScopePolicy::new(&config);
        let only = vec!["topic:rust".to_owned()];
        let exact = policy.resolve(&only);
        assert_eq!(exact.observations_mission.as_deref(), Some("Exact"));
        assert_eq!(exact.max_observations_per_scope, 20);
        let combined = vec!["topic:rust".to_owned(), "user:1".to_owned()];
        let matched = policy.resolve(&combined);
        assert_eq!(matched.observations_mission.as_deref(), Some("First"));
        assert_eq!(matched.max_observations_per_scope, 5);
        assert_eq!(matched.consolidation_source_facts_max_tokens, 200);
        assert_eq!(
            matched.consolidation_source_facts_max_tokens_per_observation,
            37
        );
        let untouched = policy.resolve(&["TOPIC:RUST".into()]);
        assert_eq!(untouched.observations_mission.as_deref(), Some("Default"));
    }
}

#[cfg(test)]
mod scheduler_benchmark {
    use std::{
        collections::{HashMap, HashSet, VecDeque},
        time::Instant,
    };
    fn string_schedule(groups: &[Vec<Vec<String>>], parallelism: usize) -> Vec<usize> {
        let mut pending: VecDeque<_> = groups.iter().enumerate().collect();
        let mut active = HashSet::new();
        let mut running = VecDeque::new();
        let mut order = Vec::new();
        while !pending.is_empty() || !running.is_empty() {
            while running.len() < parallelism {
                let Some(index) = pending
                    .iter()
                    .position(|(_, scopes)| scopes.iter().all(|scope| !active.contains(scope)))
                else {
                    break;
                };
                let (id, scopes) = pending.remove(index).unwrap();
                active.extend(scopes.iter().cloned());
                running.push_back(scopes);
                order.push(id);
            }
            if let Some(scopes) = running.pop_front() {
                for scope in scopes {
                    active.remove(scope);
                }
            }
        }
        order
    }
    fn integer_schedule(groups: &[Vec<Vec<String>>], parallelism: usize) -> Vec<usize> {
        let mut intern = HashMap::new();
        let mut pending: VecDeque<_> = groups
            .iter()
            .enumerate()
            .map(|(i, scopes)| {
                let ids: Vec<_> = scopes
                    .iter()
                    .map(|scope| {
                        let next = intern.len();
                        *intern.entry(scope).or_insert(next)
                    })
                    .collect();
                (i, ids)
            })
            .collect();
        let mut active = vec![false; intern.len()];
        let mut running = VecDeque::new();
        let mut order = Vec::new();
        while !pending.is_empty() || !running.is_empty() {
            while running.len() < parallelism {
                let Some(index) = pending
                    .iter()
                    .position(|(_, scopes)| scopes.iter().all(|&scope| !active[scope]))
                else {
                    break;
                };
                let (id, scopes) = pending.remove(index).unwrap();
                for &scope in &scopes {
                    active[scope] = true;
                }
                running.push_back(scopes);
                order.push(id);
            }
            if let Some(scopes) = running.pop_front() {
                for scope in scopes {
                    active[scope] = false;
                }
            }
        }
        order
    }
    #[test]
    #[ignore = "release scope scheduling benchmark"]
    fn benchmark_integer_scope_scheduling() {
        for count in [30, 300, 3000] {
            let groups: Vec<_> = (0..count)
                .map(|n| {
                    vec![
                        vec![format!("shared:{}", n % 5)],
                        vec![format!("private:{n}"), "nested:tag".into()],
                    ]
                })
                .collect();
            let mut before = Vec::new();
            let mut after = Vec::new();
            let mut expected = None;
            for trial in 0..9 {
                for interned in [trial % 2 == 0, trial % 2 != 0] {
                    let start = Instant::now();
                    let order = if interned {
                        integer_schedule(&groups, 4)
                    } else {
                        string_schedule(&groups, 4)
                    };
                    assert_eq!(&order, expected.get_or_insert_with(|| order.clone()));
                    if trial > 0 {
                        if interned {
                            after.push(start.elapsed());
                        } else {
                            before.push(start.elapsed());
                        }
                    }
                }
            }
            before.sort_unstable();
            after.sort_unstable();
            eprintln!(
                "scope schedule groups={count}: {:?} -> {:?}",
                before[4], after[4]
            );
        }
    }
}

#[cfg(test)]
mod equivalent_scope_tests {
    use super::*;

    #[test]
    fn equivalent_raw_scope_specs_share_the_same_group() {
        let first =
            crate::consolidation::test_fact("First", &["a"], hs_core::types::FactType::World);
        let mut second =
            crate::consolidation::test_fact("Second", &["a"], hs_core::types::FactType::World);
        Arc::make_mut(&mut second).observation_scopes = Some(serde_json::json!("per_tag"));
        let expected = [first.id, second.id];
        let selected = groups(vec![first, second], 2, 2, |row| {
            (&row.tags, row.observation_scopes.as_ref())
        })
        .unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].0.as_ref(), &[vec!["a".to_owned()]]);
        assert_eq!(
            selected[0].1.iter().map(|row| row.id).collect::<Vec<_>>(),
            expected
        );
    }
}
