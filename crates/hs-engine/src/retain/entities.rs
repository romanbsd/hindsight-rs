use crate::trigram::trigrams;
use indexmap::IndexMap;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};
use tokio::sync::Semaphore;

use hs_core::{Error, Result, config::HindsightConfig, types::EntityId};
use hs_store::{PgStore, PgTx, RetainEntityCandidate, Schema};
use jiff::Timestamp;

use super::normalize::Mention;

pub(super) struct EntityPlan {
    names: Vec<String>,
    labels: Vec<bool>,
    facts: Vec<Vec<usize>>,
}

impl EntityPlan {
    pub(super) fn names(&self) -> &[String] {
        &self.names
    }

    /// Intern exact spellings in first-mention order. PostgreSQL still owns
    /// case folding and combines labels for equivalent database identities.
    fn intern<N: Eq + std::hash::Hash + Into<String>>(canonical: Vec<Vec<(N, bool)>>) -> Self {
        let mut unique = IndexMap::new();
        let facts = canonical
            .into_iter()
            .map(|mentions| {
                mentions
                    .into_iter()
                    .map(|(name, label)| {
                        let entry = unique.entry(name);
                        let index = entry.index();
                        *entry.or_insert(false) |= label;
                        index
                    })
                    .collect()
            })
            .collect();
        let (names, labels) = unique
            .into_iter()
            .map(|(name, label)| (name.into(), label))
            .unzip();
        Self {
            names,
            labels,
            facts,
        }
    }

    pub(super) async fn read(
        store: &PgStore,
        s: &Schema<'_>,
        bank: &str,
        facts: &[(&[Mention], Option<Timestamp>)],
        config: &HindsightConfig,
        slots: &Arc<Semaphore>,
    ) -> Result<Self> {
        let lookup = EntityLookup::read(store, s, bank, &[facts], config).await?;
        if lookup.candidates.is_empty()
            && fact_names(facts).all(|name| lookup.exact.contains_key(name))
        {
            return Ok(Self::exact_plan(facts, &lookup.exact));
        }
        let mentions = facts
            .iter()
            .map(|(mentions, at)| (mentions.to_vec(), *at))
            .collect::<Vec<_>>();
        let minimum = config.entity_merge_min_similarity;
        let cluster_minimum = config.entity_intrabatch_merge_similarity;
        hs_core::cpu::bounded_cpu(slots, move || {
            Self::intern(resolve_names(
                &mentions,
                minimum,
                cluster_minimum,
                &lookup.candidates,
                &lookup.exact,
                &lookup.cooccurrences,
            ))
        })
        .await
    }

    /// Share bank reads across documents while keeping each document's candidate
    /// set and clustering independent.
    pub(super) async fn read_many(
        store: &PgStore,
        s: &Schema<'_>,
        bank: &str,
        documents: &[Vec<MentionFact<'_>>],
        config: &HindsightConfig,
        slots: &Arc<Semaphore>,
    ) -> Result<Vec<Self>> {
        let mut plans = Vec::with_capacity(documents.len());
        let mut rest = documents;
        while !rest.is_empty() {
            // Bound the lookup union. A single oversized document still uses
            // its normal single-document lookup.
            let mut count = 0;
            let mut mentions = 0_usize;
            for document in rest.iter().take(128) {
                mentions =
                    mentions.saturating_add(document.iter().map(|(names, _)| names.len()).sum());
                if mentions > 1024 && count > 0 {
                    break;
                }
                count += 1;
            }
            let (batch, remaining) = rest.split_at(count);
            rest = remaining;
            let batch: Vec<_> = batch.iter().map(Vec::as_slice).collect();
            let lookup = EntityLookup::read(store, s, bank, &batch, config).await?;
            if batch
                .iter()
                .flat_map(|facts| fact_names(facts))
                .all(|name| lookup.exact.contains_key(name))
            {
                plans.extend(
                    batch
                        .iter()
                        .map(|facts| Self::exact_plan(facts, &lookup.exact)),
                );
                continue;
            }
            let owned: Vec<Vec<_>> = batch
                .iter()
                .map(|facts| {
                    facts
                        .iter()
                        .map(|(mentions, at)| (mentions.to_vec(), *at))
                        .collect()
                })
                .collect();
            let minimum = config.entity_merge_min_similarity;
            let cluster_minimum = config.entity_intrabatch_merge_similarity;
            plans.extend(
                hs_core::cpu::bounded_cpu(slots, move || {
                    lookup.resolve_documents(&owned, minimum, cluster_minimum)
                })
                .await?,
            );
        }
        Ok(plans)
    }

    fn exact_plan(
        facts: &[(&[Mention], Option<Timestamp>)],
        exact: &HashMap<String, String>,
    ) -> Self {
        Self::intern(
            facts
                .iter()
                .map(|(mentions, _)| {
                    mentions
                        .iter()
                        .map(|mention| {
                            let name = if mention.resolve && !mention.label {
                                exact.get(&mention.text).unwrap_or(&mention.text)
                            } else {
                                &mention.text
                            };
                            (name.as_str(), mention.label)
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// Apply independently resolved transfer plans together. All transferred
    /// mentions are regular; if another caller provides labels, retain the
    /// original document-by-document creation precedence.
    pub(super) async fn apply_many(
        plans: Vec<Self>,
        store: &PgStore,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Vec<Vec<EntityId>>> {
        if plans
            .iter()
            .any(|plan| plan.labels.iter().any(|label| *label))
        {
            let mut ids = Vec::new();
            for plan in plans {
                ids.extend(plan.apply(store, tx, s, bank).await?);
            }
            return Ok(ids);
        }
        let mut names = IndexMap::new();
        let mut facts = Vec::new();
        for plan in plans {
            let indices: Vec<_> = plan
                .names
                .into_iter()
                .map(|name| {
                    let entry = names.entry(name);
                    let index = entry.index();
                    entry.or_insert(());
                    index
                })
                .collect();
            facts.extend(
                plan.facts
                    .into_iter()
                    .map(|fact| fact.into_iter().map(|index| indices[index]).collect()),
            );
        }
        let names: Vec<_> = names.into_keys().collect();
        let labels = vec![false; names.len()];
        Self {
            names,
            labels,
            facts,
        }
        .apply(store, tx, s, bank)
        .await
    }

    pub(super) async fn apply(
        self,
        store: &PgStore,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Vec<Vec<EntityId>>> {
        let names: Vec<_> = self.names.iter().map(String::as_str).collect();
        // D-068: preserve database case folding and unique identities.
        let (matches, created) =
            PgStore::ensure_retain_entities_in(tx, s, bank, &names, &self.labels).await?;
        let matches: HashMap<_, _> = matches.into_iter().collect();
        let canonical_ids = self
            .names
            .iter()
            .map(|name| matches.get(name).copied().ok_or(Error::Replan))
            .collect::<Result<Vec<_>>>()?;
        let mut first_mentions: HashSet<_> = created.into_iter().collect();
        let mut mentions = HashMap::new();
        let mut pairs = HashMap::new();
        let ids = self
            .facts
            .into_iter()
            .map(|names| {
                let mut ids = names
                    .into_iter()
                    .map(|index| canonical_ids[index])
                    .collect::<Vec<_>>();
                ids.sort_unstable();
                ids.dedup();
                for (index, id) in ids.iter().enumerate() {
                    if !first_mentions.remove(id) {
                        increment(&mut mentions, *id)?;
                    }
                    for other in &ids[..index] {
                        increment(&mut pairs, (*other, *id))?;
                    }
                }
                Ok(ids)
            })
            .collect::<Result<_>>()?;
        if !mentions.is_empty() {
            store
                .bump_entity_counts(tx, s, bank, &mentions.into_iter().collect::<Vec<_>>())
                .await?;
        }
        if !pairs.is_empty() {
            store
                .upsert_cooccurrence_counts(tx, s, bank, &pairs.into_iter().collect::<Vec<_>>())
                .await?;
        }
        Ok(ids)
    }
}

fn increment<K: std::hash::Hash + Eq>(counts: &mut HashMap<K, i32>, key: K) -> Result<()> {
    let count = counts.entry(key).or_default();
    *count = count
        .checked_add(1)
        .ok_or_else(|| Error::BadRequest("Retain entity count exceeds supported range".into()))?;
    Ok(())
}

type MentionFact<'a> = (&'a [Mention], Option<Timestamp>);
type MentionFacts<'a> = [MentionFact<'a>];
type OwnedMentionFact = (Vec<Mention>, Option<Timestamp>);

fn fact_names<'a>(facts: &'a MentionFacts<'a>) -> impl Iterator<Item = &'a str> {
    facts
        .iter()
        .flat_map(|(mentions, _)| *mentions)
        .filter(|name| name.resolve && !name.label)
        .map(|name| name.text.as_str())
}

struct EntityLookup {
    exact: HashMap<String, String>,
    candidates: Vec<RetainEntityCandidate>,
    cooccurrences: EntityNeighbors,
}

impl EntityLookup {
    async fn read(
        store: &PgStore,
        s: &Schema<'_>,
        bank: &str,
        documents: &[&MentionFacts<'_>],
        config: &HindsightConfig,
    ) -> Result<Self> {
        let names: HashSet<_> = documents
            .iter()
            .flat_map(|facts| fact_names(facts))
            .collect();
        let names: Vec<_> = names.into_iter().map(str::to_owned).collect();
        let exact: HashMap<_, _> = store
            .retain_exact_names(s, bank, &names)
            .await?
            .into_iter()
            .collect();
        let unresolved: Vec<_> = names
            .into_iter()
            .filter(|name| !exact.contains_key(name))
            .collect();
        if unresolved.is_empty() {
            return Ok(Self {
                exact,
                candidates: Vec::new(),
                cooccurrences: HashMap::new(),
            });
        }
        let candidates = store
            .find_retain_entity_candidates(
                s,
                bank,
                &unresolved,
                similarity_setting(config.entity_trgm_similarity_threshold),
            )
            .await?;
        let candidate_inputs: HashSet<_> = candidates
            .iter()
            .filter(|candidate| candidate.similarity < 1.0)
            .map(|candidate| candidate.input.as_str())
            .collect();
        let context_names: HashSet<_> = documents
            .iter()
            .flat_map(|facts| facts.iter())
            .filter(|(mentions, _)| {
                mentions
                    .iter()
                    .any(|mention| candidate_inputs.contains(mention.text.as_str()))
            })
            .flat_map(|(mentions, _)| *mentions)
            .map(|mention| mention.text.as_str())
            .collect();
        let ids: HashSet<_> = candidates
            .iter()
            .filter(|candidate| candidate.similarity < 1.0)
            .map(|candidate| candidate.id)
            .collect();
        let rows = store
            .retain_context_neighbors(
                s,
                bank,
                &ids.into_iter().collect::<Vec<_>>(),
                &context_names
                    .into_iter()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
            .await?;
        let mut cooccurrences: EntityNeighbors = HashMap::new();
        for (id, name, degree) in rows {
            cooccurrences.entry(id).or_default().insert(
                name.to_lowercase(),
                1.0 / f64::from(u32::try_from(degree).unwrap_or(u32::MAX).max(1)).sqrt(),
            );
        }
        Ok(Self {
            exact,
            candidates,
            cooccurrences,
        })
    }

    fn resolve_documents(
        &self,
        documents: &[Vec<OwnedMentionFact>],
        minimum: f64,
        cluster_minimum: f64,
    ) -> Vec<EntityPlan> {
        let mut by_name = HashMap::<&str, Vec<&RetainEntityCandidate>>::new();
        for candidate in &self.candidates {
            by_name.entry(&candidate.input).or_default().push(candidate);
        }
        documents
            .iter()
            .map(|facts| {
                let borrowed: Vec<_> = facts
                    .iter()
                    .map(|(mentions, at)| (mentions.as_slice(), *at))
                    .collect();
                let names: HashSet<_> = fact_names(&borrowed).collect();
                if names.iter().all(|name| self.exact.contains_key(*name)) {
                    return EntityPlan::exact_plan(&borrowed, &self.exact);
                }
                let exact = names
                    .iter()
                    .filter_map(|name| {
                        self.exact
                            .get(*name)
                            .map(|canonical| ((*name).to_owned(), canonical.clone()))
                    })
                    .collect();
                // Unrelated exact names or fuzzy candidates must not suppress new
                // aliases in another document's cluster.
                let candidates = names
                    .iter()
                    .flat_map(|name| by_name.get(name).into_iter().flatten().copied());
                EntityPlan::intern(resolve_names(
                    facts,
                    minimum,
                    cluster_minimum,
                    candidates,
                    &exact,
                    &self.cooccurrences,
                ))
            })
            .collect()
    }
}

// Candidate -> nearby name -> inverse square root of the partner's full degree.
type EntityNeighbors = HashMap<EntityId, HashMap<String, f64>>;

fn resolve_names<'a>(
    facts: &[(Vec<Mention>, Option<Timestamp>)],
    minimum: f64,
    cluster_minimum: f64,
    candidates: impl IntoIterator<Item = &'a RetainEntityCandidate>,
    exact: &HashMap<String, String>,
    cooccurrences: &EntityNeighbors,
) -> Vec<Vec<(String, bool)>> {
    // Compute static lexical compatibility and matching-block ratios once per
    // distinct candidate pair. Context and recency still depend on each fact.
    let mut by_name: HashMap<&str, Vec<(&RetainEntityCandidate, Option<f64>)>> = HashMap::new();
    let mut previous: HashSet<_> = exact.values().map(|name| name.to_lowercase()).collect();
    for candidate in candidates {
        let entity = candidate;
        let canonical = entity.canonical_name.to_lowercase();
        previous.insert(canonical.clone());
        if f64::from(candidate.similarity) >= minimum
            && compatible(&candidate.input, &entity.canonical_name)
        {
            let name = candidate.input.to_lowercase();
            let lexical =
                (name != canonical && candidate.similarity < 1.0).then(|| ratio(&name, &canonical));
            by_name
                .entry(&candidate.input)
                .or_default()
                .push((entity, lexical));
        }
    }
    let mut canonical = Vec::with_capacity(facts.len());
    let mut new_names = BTreeMap::new();
    for (mentions, at) in facts {
        let mut near = None;
        let mut resolved = Vec::new();
        for mention in mentions {
            if mention.resolve
                && !mention.label
                && let Some(name) = exact.get(&mention.text)
            {
                resolved.push((name.clone(), false));
                continue;
            }
            let mut lower = None;
            let result = (mention.resolve && !mention.label)
                .then_some(())
                .and_then(|()| by_name.get(mention.text.as_str()))
                .and_then(|candidates| {
                    candidates
                        .iter()
                        .filter_map(|(entity, lexical)| {
                            let grade = if let Some(lexical) = lexical {
                                let near = near.get_or_insert_with(|| {
                                    mentions
                                        .iter()
                                        .map(|entity| entity.text.to_lowercase())
                                        .collect::<HashSet<_>>()
                                });
                                let lower =
                                    lower.get_or_insert_with(|| mention.text.to_lowercase());
                                score(
                                    entity,
                                    *at,
                                    *lexical,
                                    overlap(entity, near, lower, cooccurrences),
                                )
                            } else {
                                1.0
                            };
                            (grade >= 0.6).then_some((*entity, grade))
                        })
                        .reduce(|a, b| if b.1 > a.1 { b } else { a })
                        .map(|(entity, _)| &entity.canonical_name)
                });
            if let Some(name) = result {
                resolved.push((name.clone(), false));
            } else {
                let lower = lower.unwrap_or_else(|| mention.text.to_lowercase());
                if !mention.label && mention.resolve && !previous.contains(&lower) {
                    let entry = new_names
                        .entry(lower)
                        .or_insert((mention.text.clone(), 0_usize));
                    entry.1 += 1;
                }
                resolved.push((mention.text.clone(), mention.label));
            }
        }
        canonical.push(resolved);
    }
    let aliases = cluster(new_names, cluster_minimum);
    for (resolved, (mentions, _)) in canonical.iter_mut().zip(facts) {
        for ((name, label), mention) in resolved.iter_mut().zip(mentions) {
            if !*label
                && mention.resolve
                && let Some(canonical) = aliases.get(&name.to_lowercase())
            {
                name.clone_from(canonical);
            }
        }
    }
    canonical
}

#[allow(clippy::cast_possible_truncation)] // PostgreSQL trigram thresholds are float4.
fn similarity_setting(value: f64) -> f32 {
    value as f32
}

fn overlap(
    entity: &RetainEntityCandidate,
    near: &HashSet<String>,
    lower: &str,
    neighbors: &EntityNeighbors,
) -> f64 {
    if near.len() < 2 {
        return 0.0;
    }
    let Some(partners) = neighbors.get(&entity.id) else {
        return 0.0;
    };
    let common = near
        .iter()
        .filter(|name| name.as_str() != lower)
        .filter_map(|name| partners.get(name))
        .sum::<f64>();
    common / number(near.len() - 1)
}

fn score(
    candidate: &RetainEntityCandidate,
    at: Option<Timestamp>,
    lexical: f64,
    overlap: f64,
) -> f64 {
    let recency = at.map_or(0.0, |at| {
        let days = (at.as_second() - candidate.last_seen.as_second()).unsigned_abs();
        (1.0 - f64::from(u32::try_from(days).unwrap_or(u32::MAX)) / 604_800.0).max(0.0)
    });
    ((0.5 * lexical + 0.3 * overlap + 0.2 * recency) * 1e6).round_ties_even() / 1e6
}

fn cluster(names: BTreeMap<String, (String, usize)>, minimum: f64) -> HashMap<String, String> {
    if names.len() < 2 || names.len() > 250 {
        return HashMap::new();
    }
    let names = names.into_iter().collect::<Vec<_>>();
    let grams = names
        .iter()
        .map(|(key, _)| trigrams(key))
        .collect::<Vec<_>>();
    let mut parent: Vec<_> = (0..names.len()).collect();
    for (i, (a, _)) in names.iter().enumerate() {
        for (j, (b, _)) in names[..i].iter().enumerate() {
            let common = grams[i].intersection(&grams[j]).count();
            let union = grams[i].len() + grams[j].len() - common;
            if union > 0 && number(common) / number(union) >= minimum && compatible(a, b) {
                let a = root(&parent, i);
                let b = root(&parent, j);
                parent[a] = b;
            }
        }
    }
    let mut preferred = HashMap::new();
    for (index, (_, (name, count))) in names.iter().enumerate() {
        let set = root(&parent, index);
        let key = (*count, name.chars().count());
        preferred
            .entry(set)
            .and_modify(|best: &mut ((usize, usize), &String)| {
                if key > best.0 {
                    *best = (key, name);
                }
            })
            .or_insert((key, name));
    }
    names
        .iter()
        .enumerate()
        .filter_map(|(index, (lower, _))| {
            let (_, name) = preferred.get(&root(&parent, index))?;
            (name.to_lowercase() != *lower).then(|| (lower.clone(), (*name).clone()))
        })
        .collect()
}

fn root(parent: &[usize], mut index: usize) -> usize {
    while parent[index] != index {
        index = parent[index];
    }
    index
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
}

fn numbers(text: &str) -> HashSet<&str> {
    text.split(|ch: char| !ch.is_numeric())
        .filter(|run| !run.is_empty())
        .map(|run| {
            let run = run.trim_start_matches('0');
            if run.is_empty() { "0" } else { run }
        })
        .collect()
}

fn compatible(a: &str, b: &str) -> bool {
    let (a, b) = (a.to_lowercase(), b.to_lowercase());
    let (a_numbers, b_numbers) = (numbers(&a), numbers(&b));
    if !a_numbers.is_subset(&b_numbers) && !b_numbers.is_subset(&a_numbers) {
        return false;
    }
    let (a, b) = (words(&a).collect::<Vec<_>>(), words(&b).collect::<Vec<_>>());
    if a.len().max(b.len()) < 2 {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    short.into_iter().all(|word| {
        long.iter().any(|other| {
            word.starts_with(other) || other.starts_with(word) || ratio(word, other) >= 0.6
        })
    })
}

/// Matching-block ratio with the same earliest-start tie break and autojunk cutoff as Python.
fn ratio(a: &str, b: &str) -> f64 {
    let a: Vec<_> = a.chars().collect();
    let b: Vec<_> = b.chars().collect();
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut positions: HashMap<_, Vec<_>> = HashMap::new();
    for (i, ch) in b.iter().enumerate() {
        positions.entry(*ch).or_default().push(i);
    }
    if b.len() >= 200 {
        positions.retain(|_, indices| indices.len() <= b.len() / 100 + 1);
    }
    let mut count = 0;
    let mut pending = vec![(0, a.len(), 0, b.len())];
    while let Some((astart, aend, bstart, bend)) = pending.pop() {
        let (mut best_a, mut best_b, mut length) = (astart, bstart, 0);
        let mut previous = HashMap::new();
        for (i, ch) in a.iter().enumerate().take(aend).skip(astart) {
            let mut current = HashMap::new();
            for j in positions
                .get(ch)
                .into_iter()
                .flatten()
                .copied()
                .skip_while(|j| *j < bstart)
                .take_while(|j| *j < bend)
            {
                let matched = j
                    .checked_sub(1)
                    .and_then(|at| previous.get(&at).copied())
                    .unwrap_or(0)
                    + 1;
                current.insert(j, matched);
                if matched > length {
                    (best_a, best_b, length) = (i + 1 - matched, j + 1 - matched, matched);
                }
            }
            previous = current;
        }
        while best_a > astart && best_b > bstart && a[best_a - 1] == b[best_b - 1] {
            best_a -= 1;
            best_b -= 1;
            length += 1;
        }
        while best_a + length < aend
            && best_b + length < bend
            && a[best_a + length] == b[best_b + length]
        {
            length += 1;
        }
        if length > 0 {
            count += length;
            if astart < best_a && bstart < best_b {
                pending.push((astart, best_a, bstart, best_b));
            }
            if best_a + length < aend && best_b + length < bend {
                pending.push((best_a + length, aend, best_b + length, bend));
            }
        }
    }
    2.0 * number(count) / number(a.len() + b.len())
}

fn number(value: usize) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_interning_preserves_first_spellings_and_label_union() {
        let plan = EntityPlan::intern(vec![
            vec![("Compiler", false), ("İstanbul", false), ("Compiler", true)],
            vec![("compiler", false), ("İstanbul", true), ("Compiler", false)],
        ]);
        assert_eq!(plan.names, ["Compiler", "İstanbul", "compiler"]);
        assert_eq!(plan.labels, [true, true, false]);
        assert_eq!(plan.facts, [vec![0, 1, 0], vec![2, 1, 0]]);
    }

    #[test]
    fn cached_lexical_scores_still_use_per_fact_context_and_recency() {
        let now: Timestamp = "2025-01-02T00:00:00Z".parse().unwrap();
        let id = EntityId::new_v4();
        let candidates = [RetainEntityCandidate {
            id,
            canonical_name: "Acme Corporation".into(),
            last_seen: now,
            input: "Acme Corp".into(),
            similarity: 0.7,
        }];
        let context = HashMap::from([(id, HashMap::from([("ada".into(), 1.0)]))]);
        let mention = |text: &str| Mention {
            text: text.into(),
            label: false,
            resolve: true,
        };
        let facts = [
            (vec![mention("Acme Corp"), mention("Ada")], Some(now)),
            (vec![mention("Acme Corp")], None),
        ];
        let resolved = resolve_names(&facts, 0.3, 0.5, &candidates, &HashMap::new(), &context);
        assert_eq!(resolved[0][0].0, "Acme Corporation");
        assert_eq!(resolved[1][0].0, "Acme Corp");

        let perfect = RetainEntityCandidate {
            id: EntityId::new_v4(),
            canonical_name: "ACME CORP".into(),
            last_seen: now,
            input: "Acme Corp".into(),
            similarity: 1.0,
        };
        let candidates = [candidates[0].clone(), perfect];
        let resolved = resolve_names(&facts, 0.3, 0.5, &candidates, &HashMap::new(), &context);
        assert_eq!(resolved[0][0].0, "ACME CORP");
        assert_eq!(resolved[1][0].0, "ACME CORP");

        let variants = [(
            vec![mention("Boeing 737 MAX"), mention("Boeing 737 MAX 8")],
            None,
        )];
        let resolved = resolve_names(&variants, 0.3, 0.5, &[], &HashMap::new(), &context);
        assert_eq!(resolved[0][0].0, "Boeing 737 MAX 8");
        assert_eq!(resolved[0][1].0, "Boeing 737 MAX 8");
    }

    #[test]
    fn matching_blocks_match_reference_ties_and_popular_characters() {
        let popular = "b".repeat(210);
        for (left, right, expected) in [
            ("tide".to_owned(), "diet".to_owned(), 0.25),
            ("diet".into(), "tide".into(), 0.5),
            (format!("{popular}y"), format!("{popular}z"), 420.0 / 422.0),
        ] {
            assert!(
                (ratio(&left, &right) - expected).abs() < 1e-12,
                "{left}/{right}"
            );
        }
    }

    #[test]
    fn entity_words_and_numeric_identifiers_constrain_fuzzy_matches() {
        assert!(!compatible("Jane Smith", "John Smith"));
        assert!(!compatible("UA123", "UA124"));
        assert!(compatible("Boeing 737 MAX", "Boeing 737 MAX 8"));
        assert!(compatible("Acme Corp", "Acme Corporation"));
        assert_eq!(trigrams(" test! "), trigrams("test"));
    }
}

#[cfg(test)]
mod transfer_benchmark {
    use super::*;
    use serde_json::json;
    use std::time::Instant;
    use uuid::Uuid;

    #[tokio::test]
    #[ignore = "release benchmark, disposable PostgreSQL 18"]
    #[allow(clippy::too_many_lines)] // Keep the paired fixture and exact plan comparison together.
    async fn benchmark_transfer_pass2_batched_entity_lookup() {
        let mut config: HindsightConfig =
            serde_json::from_value(json!({"llm":{"provider":"none"}})).unwrap();
        config.database_url = Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap());
        config.db_pool_min_size = 0;
        config.database_schema = format!("transfer_entities_{}", Uuid::new_v4().simple());
        let s = Schema::new(&config.database_schema).unwrap();
        let store = PgStore::connect(&config).await.unwrap();
        store.migrate(&s).await.unwrap();
        store.ensure_embedding_dimension(&s, 3).await.unwrap();
        let bank = "lookup-bench";
        store
            .ensure_bank(&s, bank, &hs_store::BankDefaults::default())
            .await
            .unwrap();
        let entities = s.qualify("entities");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {entities}(bank_id,canonical_name,last_seen) SELECT $1,n,'2025-01-02'::timestamptz FROM unnest($2::text[]) n")))
            .bind(bank).bind(["Acme Corporation","Ada","Boeing 737 MAX 8","Acme Corporation West","Bob Jones"]).execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(entity_id_1,entity_id_2)
            SELECT least(a.id,b.id),greatest(a.id,b.id) FROM {entities} a,{entities} b WHERE a.bank_id=$1 AND b.bank_id=$1 AND a.canonical_name='Acme Corporation' AND b.canonical_name='Ada'",
            s.qualify("entity_cooccurrences"))))
            .bind(bank).execute(store.pool()).await.unwrap();
        let now: Timestamp = "2025-01-02T00:00:00Z".parse().unwrap();
        let mention = |text: &str| Mention {
            text: text.into(),
            label: false,
            resolve: true,
        };
        let owned: Vec<_> = (0..256)
            .map(|i| {
                let peers = match i % 4 {
                    0 => ["Acme Corp", "Ada", "Novelton"],
                    1 => ["Acme Corp", "Bob Jones", "Novelton Park"],
                    2 => ["Boeing 737 MAX", "Acme Corporation West", "Novelton"],
                    _ => ["ADA", "Bob Jones", "Acme Corporation"],
                };
                vec![
                    (
                        peers.into_iter().map(mention).collect::<Vec<_>>(),
                        Some(now),
                    ),
                    (vec![mention("Novelton Park"), mention("Novelton")], None),
                ]
            })
            .collect();
        let docs: Vec<Vec<_>> = owned
            .iter()
            .map(|facts| {
                facts
                    .iter()
                    .map(|(names, at)| (names.as_slice(), *at))
                    .collect()
            })
            .collect();
        let slots = Arc::new(Semaphore::new(2));
        let mut expected = None;
        let mut baseline = Vec::new();
        let mut batched = Vec::new();
        for round in 0..4 {
            for old in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                let plans = if old {
                    let mut plans = Vec::new();
                    for facts in &docs {
                        plans.push(
                            EntityPlan::read(&store, &s, bank, facts, &config, &slots)
                                .await
                                .unwrap(),
                        );
                    }
                    plans
                } else {
                    EntityPlan::read_many(&store, &s, bank, &docs, &config, &slots)
                        .await
                        .unwrap()
                };
                let elapsed = start.elapsed();
                let actual = plans
                    .into_iter()
                    .map(|plan| (plan.names, plan.labels, plan.facts))
                    .collect::<Vec<_>>();
                assert_eq!(&actual, expected.get_or_insert_with(|| actual.clone()));
                if round > 0 {
                    if old {
                        baseline.push(elapsed);
                    } else {
                        batched.push(elapsed);
                    }
                }
            }
        }
        baseline.sort_unstable();
        batched.sort_unstable();
        println!(
            "TRANSFER pass2 #12 256 docs with exact/fuzzy/unmatched/context mentions: {:?} -> {:?}, identical plans",
            baseline[1], batched[1]
        );
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(s.as_str())
        )))
        .execute(store.pool())
        .await
        .unwrap();
        store.pool().close().await;
    }
}

#[cfg(test)]
#[path = "entities_golden.rs"]
mod golden;
