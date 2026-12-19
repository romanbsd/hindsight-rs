use hs_core::{
    Error, Result,
    types::{TagGroup, TagResolution, TagsMatch},
};
use std::collections::{HashMap, HashSet};

use crate::trigram::trigrams;

pub(super) fn needs_resolution(group: &TagGroup) -> bool {
    match group {
        TagGroup::Leaf { resolve, .. } => *resolve == TagResolution::Fuzzy,
        TagGroup::And { and } => and.iter().any(needs_resolution),
        TagGroup::Or { or } => or.iter().any(needs_resolution),
        TagGroup::Not { not } => needs_resolution(not),
    }
}

pub(super) fn resolve(group: TagGroup, vocabulary: &mut Vocabulary<'_>) -> Result<TagGroup> {
    Ok(match group {
        TagGroup::Leaf {
            tags,
            r#match,
            resolve: TagResolution::Fuzzy,
        } => expand_leaf(tags, r#match, vocabulary)?,
        TagGroup::And { and } => TagGroup::And {
            and: and
                .into_iter()
                .map(|g| resolve(g, vocabulary))
                .collect::<Result<_>>()?,
        },
        TagGroup::Or { or } => TagGroup::Or {
            or: or
                .into_iter()
                .map(|g| resolve(g, vocabulary))
                .collect::<Result<_>>()?,
        },
        TagGroup::Not { not } => TagGroup::Not {
            not: Box::new(resolve(*not, vocabulary)?),
        },
        exact @ TagGroup::Leaf { .. } => exact,
    })
}

fn leaf(tags: Vec<String>, mode: TagsMatch) -> TagGroup {
    TagGroup::Leaf {
        tags,
        r#match: mode,
        resolve: TagResolution::Exact,
    }
}

fn namespace(tag: &str) -> (&str, &str) {
    tag.split_once(':').unwrap_or(("", tag))
}

type TaggedGrams<'a> = (&'a str, Option<HashSet<[char; 3]>>);

/// A request-local index preserving vocabulary order for tied matches.
pub(super) struct Vocabulary<'a> {
    exact: HashMap<String, Vec<&'a str>>,
    namespaces: HashMap<String, Vec<TaggedGrams<'a>>>,
    matches: HashMap<String, Vec<&'a str>>,
}

impl<'a> Vocabulary<'a> {
    pub(super) fn new(vocabulary: &'a [String]) -> Self {
        let mut result = Self {
            exact: HashMap::new(),
            namespaces: HashMap::new(),
            matches: HashMap::new(),
        };
        for tag in vocabulary {
            // D-081: native Unicode lowercase and shared word trigrams.
            let normalized = tag.trim().to_lowercase();
            let (ns, _) = namespace(&normalized);
            result
                .namespaces
                .entry(ns.into())
                .or_default()
                .push((tag, None));
            result.exact.entry(normalized).or_default().push(tag);
        }
        result
    }

    #[allow(clippy::cast_precision_loss)]
    fn expand(&mut self, token: &str) -> Vec<String> {
        let normalized = token.trim().to_lowercase();
        if let Some(exact) = self.exact.get(&normalized) {
            return exact.iter().map(|tag| (*tag).to_owned()).collect();
        }
        let matches = self.matches.entry(normalized.clone()).or_insert_with(|| {
            let (ns, value) = namespace(&normalized);
            let grams = trigrams(value);
            let mut matches = Vec::new();
            if let Some(tags) = self.namespaces.get_mut(ns) {
                for (tag, other) in tags {
                    let other = other.get_or_insert_with(|| {
                        let normalized = tag.trim().to_lowercase();
                        trigrams(namespace(&normalized).1)
                    });
                    let intersection = grams.intersection(other).count();
                    let union = grams.len() + other.len() - intersection;
                    if union == 0 {
                        continue;
                    }
                    let score = intersection as f64 / union as f64;
                    if score >= 0.45 {
                        matches.push((*tag, score));
                    }
                }
            }
            matches.sort_by(|a, b| b.1.total_cmp(&a.1));
            matches.into_iter().map(|(tag, _)| tag).collect()
        });
        if matches.is_empty() {
            // Preserve the spelling of an unmatched token even if an equivalent
            // normalized token occurred in another leaf.
            vec![token.to_owned()]
        } else {
            matches.iter().map(|tag| (*tag).to_owned()).collect()
        }
    }
}

fn expand_leaf(
    tags: Vec<String>,
    mode: TagsMatch,
    vocabulary: &mut Vocabulary<'_>,
) -> Result<TagGroup> {
    if tags.is_empty() {
        return Ok(leaf(tags, mode));
    }
    let expanded = tags.iter().map(|token| vocabulary.expand(token));
    Ok(match mode {
        TagsMatch::Any | TagsMatch::AnyStrict => {
            let mut seen = HashSet::new();
            leaf(
                expanded
                    .flatten()
                    .filter(|tag| seen.insert(tag.clone()))
                    .collect(),
                mode,
            )
        }
        TagsMatch::All | TagsMatch::AllStrict => {
            let inner = if mode == TagsMatch::All {
                TagsMatch::Any
            } else {
                TagsMatch::AnyStrict
            };
            TagGroup::And {
                and: expanded.map(|tags| leaf(tags, inner)).collect(),
            }
        }
        TagsMatch::Exact => {
            let mut combinations = vec![Vec::new()];
            for choices in expanded {
                if combinations.len().saturating_mul(choices.len()) > 32 {
                    return Err(Error::Rejected {
                        status: 422,
                        reason: "Fuzzy exact tag resolution exceeds 32 candidate scopes".into(),
                    });
                }
                combinations = combinations
                    .into_iter()
                    .flat_map(|combo| {
                        choices.iter().map(move |tag| {
                            let mut next = combo.clone();
                            next.push(tag.clone());
                            next
                        })
                    })
                    .collect();
            }
            let or: Vec<_> = combinations
                .into_iter()
                .filter(|combo| combo.iter().collect::<HashSet<_>>().len() == combo.len())
                .map(|combo| leaf(combo, mode))
                .collect();
            if or.is_empty() {
                leaf(tags, mode)
            } else {
                TagGroup::Or { or }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hs_store::tags::TagFilter;

    #[test]
    fn fuzzy_scope_preserves_namespace_and_boolean_modes() {
        let vocab = ["name:typescript", "scope:typescript", "mongo", "mongoose"].map(str::to_owned);
        let mut vocabulary = Vocabulary::new(&vocab);
        let group = expand_leaf(
            vec!["name:typescropt".into(), "mongo".into()],
            TagsMatch::AllStrict,
            &mut vocabulary,
        )
        .unwrap();
        let filter = TagFilter {
            groups: vec![group],
            ..Default::default()
        };
        assert!(filter.matches(Some(&["name:typescript".into(), "mongo".into()])));
        assert!(!filter.matches(Some(&["scope:typescript".into(), "mongo".into()])));
        assert!(!filter.matches(Some(&["name:typescript".into()])));
        assert_eq!(vocabulary.expand("mongo"), vec!["mongo"]);
    }
    #[test]
    fn fuzzy_any_exact_and_nested_scopes() {
        let vocab = ["typescript", "typescropt", "mongo", "mongoose"].map(str::to_owned);
        let scope = TagGroup::Or {
            or: vec![
                TagGroup::Not {
                    not: Box::new(TagGroup::Leaf {
                        tags: vec!["typscript".into()],
                        r#match: TagsMatch::AnyStrict,
                        resolve: TagResolution::Fuzzy,
                    }),
                },
                TagGroup::And {
                    and: vec![
                        TagGroup::Leaf {
                            tags: vec!["mongo".into(), "unknown".into()],
                            r#match: TagsMatch::Exact,
                            resolve: TagResolution::Fuzzy,
                        },
                        leaf(vec!["mongo".into()], TagsMatch::AllStrict),
                    ],
                },
            ],
        };
        let mut vocabulary = Vocabulary::new(&vocab);
        assert!(needs_resolution(&scope));
        let group = resolve(scope, &mut vocabulary).unwrap();
        assert!(!needs_resolution(&group));
        let actual = TagFilter {
            groups: vec![group],
            ..TagFilter::default()
        };
        assert!(!actual.matches(Some(&["typescript".into()])));
        assert!(actual.matches(Some(&["mongo".into(), "unknown".into()])));
        let exact = expand_leaf(
            vec!["typscript".into(), "mongo".into()],
            TagsMatch::Exact,
            &mut vocabulary,
        )
        .unwrap();
        let filter = TagFilter {
            groups: vec![exact],
            ..TagFilter::default()
        };
        assert!(filter.matches(Some(&["typescript".into(), "mongo".into()])));
        assert!(!filter.matches(Some(&["typescript".into(), "mongo".into(), "extra".into()])));
        assert_eq!(
            expand_leaf(Vec::new(), TagsMatch::Exact, &mut vocabulary).unwrap(),
            leaf(Vec::new(), TagsMatch::Exact)
        );
        let variants: Vec<_> = (0..33)
            .map(|count| format!("{}mongo", " ".repeat(count)))
            .collect();
        let mut vocabulary = Vocabulary::new(&variants);
        assert!(matches!(
            expand_leaf(
                vec!["mongo".into(), "unused fuzzy term".into()],
                TagsMatch::Exact,
                &mut vocabulary
            ),
            Err(Error::Rejected { status: 422, .. })
        ));
        assert!(vocabulary.matches.is_empty());
    }
    #[test]
    fn compiled_vocabulary_reuses_normalized_matches_and_preserves_unmatched_spelling() {
        let tags = [
            "name:typescript",
            "NAME:TYPESCRIPT",
            "scope:typescript",
            "mongo",
        ]
        .map(str::to_owned);
        let mut vocabulary = Vocabulary::new(&tags);
        assert_eq!(
            vocabulary.expand("name:typescript"),
            vec!["name:typescript", "NAME:TYPESCRIPT"]
        );
        assert!(
            vocabulary
                .namespaces
                .values()
                .flatten()
                .all(|(_, grams)| grams.is_none())
        );
        let matched = vocabulary.expand("name:typescropt");
        assert_eq!(vocabulary.expand("NAME:TYPESCROPT"), matched);
        assert!(
            vocabulary.namespaces["name"]
                .iter()
                .all(|(_, grams)| grams.is_some())
        );
        assert!(
            vocabulary.namespaces["scope"]
                .iter()
                .all(|(_, grams)| grams.is_none())
        );
        assert_eq!(vocabulary.matches.len(), 1);
        assert_eq!(vocabulary.expand("missing"), vec!["missing"]);
        assert_eq!(vocabulary.expand("MISSING"), vec!["MISSING"]);
        assert_eq!(vocabulary.matches.len(), 2);
    }
}
