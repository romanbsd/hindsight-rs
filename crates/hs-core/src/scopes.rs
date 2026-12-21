//! Concrete observation write scopes shared by consolidation and fact edits.
use crate::{
    Error, Result,
    config::{ObservationScopeMode, ObservationScopes},
};
use serde::Deserialize;
use serde_json::Value;

/// Bound the exponential all-combinations mode and explicit fan-out (D-085).
const MAX_SCOPES: usize = 4096;

/// A reusable case-sensitive tag matcher, with literal fallback for invalid patterns.
#[derive(Clone, Debug)]
pub struct TagPattern(std::result::Result<glob::Pattern, String>);

impl TagPattern {
    /// Compile a tag pattern once.
    #[must_use]
    pub fn new(pattern: &str) -> Self {
        Self(glob::Pattern::new(pattern).map_err(|_| pattern.to_owned()))
    }
    /// Match a tag against this pattern.
    #[must_use]
    pub fn matches(&self, tag: &str) -> bool {
        self.0
            .as_ref()
            .map_or_else(|literal| literal == tag, |pattern| pattern.matches(tag))
    }
}

/// An immutable, compiled write allowlist. The original patterns remain available
/// for durable authorization metadata.
#[derive(Clone, Debug)]
pub struct WriteTagScope(std::sync::Arc<CompiledWriteScope>);

#[derive(Debug)]
struct CompiledWriteScope {
    patterns: Vec<String>,
    literals: Vec<usize>,
    globs: Vec<TagPattern>,
}

impl From<Vec<String>> for WriteTagScope {
    fn from(patterns: Vec<String>) -> Self {
        let mut literals = Vec::new();
        let mut globs = Vec::new();
        for (index, pattern) in patterns.iter().enumerate() {
            if pattern.contains(['*', '?', '[']) {
                globs.push(TagPattern::new(pattern));
            } else {
                literals.push(index);
            }
        }
        literals.sort_unstable_by(|&left, &right| patterns[left].cmp(&patterns[right]));
        Self(std::sync::Arc::new(CompiledWriteScope {
            patterns,
            literals,
            globs,
        }))
    }
}

impl WriteTagScope {
    /// Original allowlist, for serialization.
    #[must_use]
    pub fn patterns(&self) -> &[String] {
        &self.0.patterns
    }

    fn allows(&self, tag: &str) -> bool {
        self.0
            .literals
            .binary_search_by(|&index| self.0.patterns[index].as_str().cmp(tag))
            .is_ok()
            || self.0.globs.iter().any(|pattern| pattern.matches(tag))
    }

    /// Check every tag against the compiled allowlist.
    /// # Errors
    /// Returns 403 for a tag outside the allowlist.
    pub fn check(&self, tags: &[String]) -> Result<()> {
        if tags.iter().any(|tag| !self.allows(tag)) {
            return Err(Error::Forbidden(
                "Tags are outside the caller's write scope".into(),
            ));
        }
        Ok(())
    }
}

/// Validate write tags using the compiled allowlist.
/// # Errors
/// Returns 403 when a tag is outside the caller's scope.
pub fn check_write_tags(ctx: &crate::RequestContext, tags: &[String]) -> Result<()> {
    ctx.write_tag_scope
        .as_ref()
        .map_or(Ok(()), |scope| scope.check(tags))
}

/// Resolve an encoded scope specification into sorted, unique write scopes.
/// An absent or empty resolution falls back to the fact's own tags.
///
/// # Errors
/// Returns an error for an invalid scope or excessive fan-out.
pub fn write_scopes(tags: &[String], value: Option<&Value>) -> Result<Vec<Vec<String>>> {
    let parsed = parse_write_scopes(value)?;
    write_scopes_typed(tags, parsed.as_ref())
}

/// Decode a persisted observation scope, accepting legacy JSON strings.
/// # Errors
/// Rejects invalid scope metadata.
pub fn parse_write_scopes(value: Option<&Value>) -> Result<Option<ObservationScopes>> {
    value
        .filter(|value| !value.is_null())
        .map(|value| {
            if let Some(text) = value.as_str()
                && let Ok(decoded) = serde_json::from_str::<ObservationScopes>(text)
            {
                return Ok(decoded);
            }
            ObservationScopes::deserialize(value)
                .map_err(|error| Error::BadRequest(format!("Invalid observation scopes: {error}")))
        })
        .transpose()
}

/// Expand an already decoded observation scope.
/// # Errors
/// Rejects excessive scope fan-out.
pub fn write_scopes_typed(
    tags: &[String],
    parsed: Option<&ObservationScopes>,
) -> Result<Vec<Vec<String>>> {
    let mut tags = tags.to_vec();
    tags.sort_unstable();
    tags.dedup();
    let mut scopes = match parsed {
        Some(ObservationScopes::Mode(ObservationScopeMode::Shared)) => vec![Vec::new()],
        Some(ObservationScopes::Mode(ObservationScopeMode::PerTag)) => {
            tags.iter().map(|tag| vec![tag.clone()]).collect()
        }
        Some(ObservationScopes::Mode(ObservationScopeMode::AllCombinations)) => {
            if tags.len() > 12 {
                return Err(Error::BadRequest(
                    "Too many observation scope combinations".into(),
                ));
            }
            (1..(1usize << tags.len()))
                .map(|mask| {
                    tags.iter()
                        .enumerate()
                        .filter(|(i, _)| mask & (1 << i) != 0)
                        .map(|(_, tag)| tag.clone())
                        .collect()
                })
                .collect()
        }
        Some(ObservationScopes::Scopes(scopes)) => {
            if scopes.len() > MAX_SCOPES {
                return Err(Error::BadRequest("Too many observation scopes".into()));
            }
            let mut expanded = Vec::with_capacity(scopes.len());
            for scope in scopes {
                let mut values = Vec::new();
                if visit_explicit_scope(&tags, scope, |tag| {
                    values.push(tag.clone());
                    Ok(())
                })? {
                    expanded.push(values);
                }
            }
            expanded
        }
        _ => Vec::new(),
    };
    if scopes.is_empty() {
        scopes.push(tags);
    }
    for scope in &mut scopes {
        scope.sort_unstable();
        scope.dedup();
    }
    // Preserve smaller fan-out scopes first as in Python's combinations iterator.
    scopes.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    scopes.dedup();
    Ok(scopes)
}

// Empty explicit scopes are real global scopes; a scope consisting solely of
// unmatched globs is absent, and triggers fallback only if all scopes are absent.
fn visit_explicit_scope(
    tags: &[String],
    scope: &[String],
    mut visit: impl FnMut(&String) -> Result<()>,
) -> Result<bool> {
    let mut present = scope.is_empty();
    for pattern in scope {
        if pattern.contains('*') {
            let pattern = TagPattern::new(pattern);
            for tag in tags.iter().filter(|tag| pattern.matches(tag)) {
                visit(tag)?;
                present = true;
            }
        } else {
            visit(pattern)?;
            present = true;
        }
    }
    Ok(present)
}

/// Authorize observation scopes without enumerating combinations. The union
/// of the tags in all expanded scopes is sufficient for a per-tag allowlist.
/// # Errors
/// Rejects excessive scope fan-out or forbidden tags.
pub fn check_observation_write_scopes(
    ctx: &crate::RequestContext,
    tags: &[String],
    parsed: Option<&ObservationScopes>,
) -> Result<()> {
    match parsed {
        Some(ObservationScopes::Mode(ObservationScopeMode::Shared)) => Ok(()),
        Some(ObservationScopes::Mode(ObservationScopeMode::AllCombinations)) => {
            if tags.iter().collect::<std::collections::HashSet<_>>().len() > 12 {
                return Err(Error::BadRequest(
                    "Too many observation scope combinations".into(),
                ));
            }
            check_write_tags(ctx, tags)
        }
        Some(ObservationScopes::Scopes(scopes)) => {
            if scopes.len() > MAX_SCOPES {
                return Err(Error::BadRequest("Too many observation scopes".into()));
            }
            if !ctx.has_write_scope() {
                return Ok(());
            }
            let mut present = false;
            for scope in scopes {
                present |= visit_explicit_scope(tags, scope, |tag| {
                    check_write_tags(ctx, std::slice::from_ref(tag))
                })?;
            }
            if present {
                Ok(())
            } else {
                check_write_tags(ctx, tags)
            }
        }
        _ => check_write_tags(ctx, tags),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn expands_scopes_without_turning_a_missed_glob_into_a_global_scope() {
        let tags = vec!["topic:a".into(), "session:1".into()];
        assert_eq!(
            write_scopes(&tags, Some(&json!([["topic:*"]]))).unwrap(),
            vec![vec!["topic:a"]]
        );
        assert_eq!(
            write_scopes(&tags, Some(&json!([["missing:*"]]))).unwrap(),
            vec![vec!["session:1", "topic:a"]]
        );
        assert_eq!(
            write_scopes(&tags, Some(&json!("shared"))).unwrap(),
            vec![Vec::<String>::new()]
        );
        assert_eq!(
            write_scopes(&tags, Some(&json!("all_combinations"))).unwrap(),
            vec![
                vec!["session:1"],
                vec!["topic:a"],
                vec!["session:1", "topic:a"]
            ]
        );
        assert_eq!(
            write_scopes(&[], Some(&json!("per_tag"))).unwrap(),
            vec![Vec::<String>::new()]
        );
        assert_eq!(
            write_scopes(&tags, Some(&json!([["literal?[]"]]))).unwrap(),
            vec![vec!["literal?[]"]]
        );
        assert!(write_scopes(&tags, Some(&json!("unknown"))).is_err());
        assert!(
            write_scopes(
                &(0..13).map(|n| n.to_string()).collect::<Vec<_>>(),
                Some(&json!("all_combinations"))
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod pass2_tests {
    use super::*;
    use crate::RequestContext;
    use std::{hint::black_box, time::Instant};

    #[test]
    fn direct_observation_authorization_matches_expansion() {
        let ctx = RequestContext {
            write_tag_scope: Some(vec!["allowed:*".into(), "literal?[".into()].into()),
            ..Default::default()
        };
        for tags in [
            vec![],
            vec!["allowed:a".into(), "allowed:a".into()],
            vec!["denied".into()],
            (0..13).map(|i| format!("allowed:{i}")).collect(),
        ] {
            for raw in [
                serde_json::json!("all_combinations"),
                serde_json::json!("per_tag"),
                serde_json::json!("shared"),
                serde_json::json!([["miss:*"]]),
                serde_json::json!([["literal?["]]),
                serde_json::json!([["allowed:*"], ["denied"]]),
                serde_json::json!([["allowed:*", "literal?["]]),
            ] {
                let parsed = parse_write_scopes(Some(&raw)).unwrap();
                let expanded = write_scopes_typed(&tags, parsed.as_ref()).and_then(|scopes| {
                    scopes
                        .iter()
                        .try_for_each(|scope| check_write_tags(&ctx, scope))
                });
                assert_eq!(
                    expanded.is_ok(),
                    check_observation_write_scopes(&ctx, &tags, parsed.as_ref()).is_ok(),
                    "{tags:?} {raw}"
                );
            }
        }
        assert!(check_write_tags(&ctx, &["literal?[".into()]).is_ok());
        let tags = vec!["allowed:a".into()];
        assert_eq!(
            write_scopes(&tags, Some(&serde_json::json!("[[\"allowed:*\"]]"))).unwrap(),
            vec![tags.clone()]
        );
        let excessive = ObservationScopes::Scopes(vec![vec!["allowed:a".into()]; MAX_SCOPES + 1]);
        assert!(check_observation_write_scopes(&ctx, &tags, Some(&excessive)).is_err());
    }

    #[test]
    #[ignore = "release benchmark"]
    fn doc13_pass2_benchmark_scope_combinations() {
        let ctx = RequestContext {
            write_tag_scope: Some(vec!["allowed:*".into()].into()),
            ..Default::default()
        };
        let parsed = ObservationScopes::Mode(ObservationScopeMode::AllCombinations);
        for count in [3, 8, 12] {
            let tags: Vec<_> = (0..count).map(|i| format!("allowed:{i}")).collect();
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..7 {
                for new in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    for _ in 0..50 {
                        if new {
                            black_box(check_observation_write_scopes(
                                &ctx,
                                black_box(&tags),
                                Some(&parsed),
                            ))
                            .unwrap();
                        } else {
                            let scopes =
                                write_scopes_typed(black_box(&tags), Some(&parsed)).unwrap();
                            scopes
                                .iter()
                                .try_for_each(|scope| check_write_tags(&ctx, scope))
                                .unwrap();
                        }
                    }
                    times[usize::from(new)].push(start.elapsed() / 50);
                }
            }
            for values in &mut times {
                values.sort_unstable();
            }
            eprintln!(
                "doc13 pass2 10 combinations {count} tags: {:?} -> {:?}",
                times[0][3], times[1][3]
            );
        }
    }
}

#[cfg(test)]
mod pass3_bench {
    use super::*;
    use crate::RequestContext;
    use std::{hint::black_box, time::Duration, time::Instant};

    fn median(mut work: impl FnMut(bool)) -> [Duration; 2] {
        let mut samples = [vec![], vec![]];
        for round in 0..7 {
            for candidate in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                work(candidate);
                samples[usize::from(candidate)].push(start.elapsed());
            }
        }
        for sample in &mut samples {
            sample.sort_unstable();
        }
        [samples[0][3], samples[1][3]]
    }

    #[test]
    fn literal_and_glob_allowlists_match_previous_patterns() {
        let cases: [Vec<String>; 3] = [
            vec![
                "a]b".into(),
                "a\\b".into(),
                "hello".into(),
                "*suffix".into(),
            ],
            vec!["a[".into(), "a?b".into(), "[ab]x".into(), "**".into()],
            vec![],
        ];
        for patterns in cases {
            let original: Vec<_> = patterns.iter().map(|p| TagPattern::new(p)).collect();
            let compiled = WriteTagScope::from(patterns.clone());
            assert_eq!(compiled.patterns(), patterns);
            for text in [
                "a]b",
                "a\\b",
                "hello",
                "my-suffix",
                "a[",
                "axb",
                "ax",
                "bx",
                "unrelated",
                "",
            ] {
                assert_eq!(
                    compiled.check(&[text.to_owned()]).is_ok(),
                    original.iter().any(|p| p.matches(text))
                );
            }
        }
    }

    #[test]
    #[ignore = "release benchmark"]
    fn doc13_pass3_benchmark_explicit_scopes_and_literal_tags() {
        let tags: Vec<_> = (0..32).map(|i| format!("topic:{i}")).collect();
        let ctx = RequestContext {
            write_tag_scope: Some(vec!["topic:*".into()].into()),
            ..Default::default()
        };
        for count in [4, 128, 4096] {
            let scopes = ObservationScopes::Scopes(
                (0..count)
                    .map(|i| vec![format!("topic:{}", i % 32), "topic:*".into()])
                    .collect(),
            );
            let repeats = if count > 128 { 5 } else { 100 };
            let times = median(|new| {
                for _ in 0..repeats {
                    if new {
                        check_observation_write_scopes(&ctx, black_box(&tags), Some(&scopes))
                            .unwrap();
                    } else {
                        write_scopes_typed(black_box(&tags), Some(&scopes))
                            .unwrap()
                            .iter()
                            .try_for_each(|scope| check_write_tags(&ctx, scope))
                            .unwrap();
                    }
                }
            });
            eprintln!(
                "doc13 pass3 9 explicit scopes {count}: {:?} -> {:?}",
                times[0] / repeats,
                times[1] / repeats
            );
        }
        for count in [1, 16, 256] {
            for mixed in [false, true] {
                let mut patterns: Vec<_> = (0..count).map(|i| format!("topic:{i}")).collect();
                if mixed {
                    patterns.push("shared:*".into());
                }
                let compiled: Vec<_> = patterns
                    .iter()
                    .map(|pattern| TagPattern::new(pattern))
                    .collect();
                let matcher = WriteTagScope::from(patterns);
                let mut probes: Vec<_> = (0..32).map(|i| format!("topic:{}", i % count)).collect();
                if mixed {
                    probes.push("shared:example".into());
                }
                let times = median(|new| {
                    for _ in 0..5000 {
                        let allowed = if new {
                            matcher.check(black_box(&probes)).is_ok()
                        } else {
                            black_box(&probes)
                                .iter()
                                .all(|tag| compiled.iter().any(|pattern| pattern.matches(tag)))
                        };
                        assert!(black_box(allowed));
                    }
                });
                eprintln!(
                    "doc13 pass3 10 {count} literals mixed={mixed}, 5000 checks: {:?} -> {:?}",
                    times[0], times[1]
                );
            }
        }
    }
}
/// Canonical engine operation name used to reuse a validated scope across transports.
#[must_use]
pub fn canonical_operation(operation: &str) -> &str {
    match operation {
        "retain_memories" | "sync_retain" => "retain",
        "recall_memories" => "recall",
        "invalidate_memory" => "update_memory",
        "export_bank_transfer" => "export_documents",
        "import_bank_transfer" => "import_documents",
        other => other,
    }
}
