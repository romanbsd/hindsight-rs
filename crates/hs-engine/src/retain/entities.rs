use std::collections::{BTreeMap, HashMap, HashSet};

use hs_core::{Error, Result, config::HindsightConfig, types::EntityId};
use hs_store::{PgStore, PgTx, RetainEntityCandidate, Schema};
use jiff::Timestamp;

use super::normalize::Mention;

pub(super) struct EntityPlan {
    canonical: Vec<Vec<(String, bool)>>,
}

impl EntityPlan {
    pub(super) async fn read(
        store: &PgStore,
        s: &Schema<'_>,
        bank: &str,
        facts: &[(&[Mention], Option<Timestamp>)],
        config: &HindsightConfig,
    ) -> Result<Self> {
        let names: HashSet<_> = facts
            .iter()
            .flat_map(|(mentions, _)| *mentions)
            .filter(|name| name.resolve && !name.label)
            .map(|name| name.text.clone())
            .collect();
        let names: Vec<_> = names.into_iter().collect();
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
                canonical: facts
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
                                (name.clone(), mention.label)
                            })
                            .collect()
                    })
                    .collect(),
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
        let context_names: HashSet<_> = facts
            .iter()
            .filter(|(mentions, _)| {
                mentions
                    .iter()
                    .any(|mention| candidate_inputs.contains(mention.text.as_str()))
            })
            .flat_map(|(mentions, _)| *mentions)
            .map(|mention| mention.text.clone())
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
                &context_names.into_iter().collect::<Vec<_>>(),
            )
            .await?;
        let mut cooccurrences: EntityNeighbors = HashMap::new();
        for (id, name, degree) in rows {
            cooccurrences.entry(id).or_default().insert(
                name.to_lowercase(),
                1.0 / f64::from(u32::try_from(degree).unwrap_or(u32::MAX).max(1)).sqrt(),
            );
        }
        let mentions = facts
            .iter()
            .map(|(mentions, at)| (mentions.to_vec(), *at))
            .collect::<Vec<_>>();
        let minimum = config.entity_merge_min_similarity;
        let cluster_minimum = config.entity_intrabatch_merge_similarity;
        let canonical = tokio::task::spawn_blocking(move || {
            resolve_names(
                &mentions,
                minimum,
                cluster_minimum,
                &candidates,
                &exact,
                &cooccurrences,
            )
        })
        .await
        .map_err(anyhow::Error::from)?;
        Ok(Self { canonical })
    }

    pub(super) async fn apply(
        self,
        store: &PgStore,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Vec<Vec<EntityId>>> {
        let mut names = Vec::new();
        let mut labels = Vec::new();
        let mut positions = HashMap::new();
        for (name, label) in self.canonical.iter().flatten() {
            let index = *positions.entry(name.as_str()).or_insert_with(|| {
                names.push(name.as_str());
                labels.push(false);
                names.len() - 1
            });
            labels[index] |= label;
        }
        // D-068: use the database's case folding for exact matches and unique identities.
        let (matches, created) =
            PgStore::ensure_retain_entities_in(tx, s, bank, &names, &labels).await?;
        let matches: HashMap<_, _> = matches.into_iter().collect();
        let mut first_mentions: HashSet<_> = created.into_iter().collect();
        let mut mentions = HashMap::new();
        let mut pairs = HashMap::new();
        let ids = self
            .canonical
            .into_iter()
            .map(|names| {
                let mut ids = names
                    .into_iter()
                    .map(|(name, _)| matches.get(&name).copied().ok_or_else(|| Error::Replan))
                    .collect::<Result<Vec<_>>>()?;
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

// Candidate -> nearby name -> inverse square root of the partner's full degree.
type EntityNeighbors = HashMap<EntityId, HashMap<String, f64>>;

fn resolve_names(
    facts: &[(Vec<Mention>, Option<Timestamp>)],
    minimum: f64,
    cluster_minimum: f64,
    candidates: &[RetainEntityCandidate],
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
        let near = mentions
            .iter()
            .map(|entity| entity.text.to_lowercase())
            .collect::<HashSet<_>>();
        let mut resolved = Vec::new();
        for mention in mentions {
            if mention.resolve
                && !mention.label
                && let Some(name) = exact.get(&mention.text)
            {
                resolved.push((name.clone(), false));
                continue;
            }
            let result = (mention.resolve && !mention.label)
                .then_some(())
                .and_then(|()| by_name.get(mention.text.as_str()))
                .and_then(|candidates| {
                    candidates
                        .iter()
                        .filter_map(|(entity, lexical)| {
                            let overlap = overlap(entity, &near, &mention.text, cooccurrences);
                            let grade = score(entity, *at, *lexical, overlap);
                            (grade >= 0.6).then_some((*entity, grade))
                        })
                        .reduce(|a, b| if b.1 > a.1 { b } else { a })
                        .map(|(entity, _)| &entity.canonical_name)
                });
            if let Some(name) = result {
                resolved.push((name.clone(), false));
            } else {
                let lower = mention.text.to_lowercase();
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
    mention: &str,
    neighbors: &EntityNeighbors,
) -> f64 {
    if near.len() < 2 {
        return 0.0;
    }
    let lower = mention.to_lowercase();
    let Some(partners) = neighbors.get(&entity.id) else {
        return 0.0;
    };
    let common = near
        .iter()
        .filter(|name| **name != lower)
        .filter_map(|name| partners.get(name))
        .sum::<f64>();
    common / number(near.len() - 1)
}

fn score(
    candidate: &RetainEntityCandidate,
    at: Option<Timestamp>,
    lexical: Option<f64>,
    overlap: f64,
) -> f64 {
    let Some(lexical) = lexical else {
        return 1.0;
    };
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

fn trigrams(name: &str) -> HashSet<[char; 3]> {
    words(name)
        .flat_map(|word| {
            let padded: Vec<_> = [' ', ' ']
                .into_iter()
                .chain(word.chars())
                .chain([' '])
                .collect();
            padded
                .windows(3)
                .filter_map(|window| <[char; 3]>::try_from(window).ok())
                .collect::<Vec<_>>()
        })
        .collect()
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
