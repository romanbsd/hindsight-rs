//! Concrete observation write scopes shared by consolidation and fact edits.
use crate::{
    Error, Result,
    config::{ObservationScopeMode, ObservationScopes},
};
use serde_json::Value;

/// Bound the exponential all-combinations mode and explicit fan-out (D-085).
const MAX_SCOPES: usize = 4096;

/// A reusable case-sensitive tag matcher, with literal fallback for invalid patterns.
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

/// Resolve an encoded scope specification into sorted, unique write scopes.
/// An absent or empty resolution falls back to the fact's own tags.
///
/// # Errors
/// Returns an error for an invalid scope or excessive fan-out.
pub fn write_scopes(tags: &[String], value: Option<&Value>) -> Result<Vec<Vec<String>>> {
    let parsed = value
        .filter(|value| !value.is_null())
        .map(|value| {
            if let Some(text) = value.as_str()
                && let Ok(decoded) = serde_json::from_str::<ObservationScopes>(text)
            {
                return Ok(decoded);
            }
            serde_json::from_value::<ObservationScopes>(value.clone())
                .map_err(|error| Error::BadRequest(format!("Invalid observation scopes: {error}")))
        })
        .transpose()?;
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
            scopes
                .into_iter()
                .filter_map(|scope| {
                    let mut expanded = Vec::new();
                    let had_glob = scope.iter().any(|pattern| pattern.contains('*'));
                    if !had_glob {
                        return Some(scope);
                    }
                    for pattern in scope {
                        if pattern.contains('*') {
                            let pattern = TagPattern::new(&pattern);
                            expanded
                                .extend(tags.iter().filter(|tag| pattern.matches(tag)).cloned());
                        } else {
                            expanded.push(pattern);
                        }
                    }
                    (!expanded.is_empty()).then_some(expanded)
                })
                .collect()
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
