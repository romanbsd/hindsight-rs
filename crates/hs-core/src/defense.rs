//! Memory-defense policy shared by configuration validation and retain.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

include!("defense_patterns.rs");

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DefenseAction {
    #[default]
    Allow,
    Redact,
    Block,
}
impl DefenseAction {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Redact => "redact",
            Self::Block => "block",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct PolicyRule {
    pub on: String,
    pub action: DefenseAction,
    #[serde(default, deserialize_with = "null_default")]
    pub exclude: Vec<String>,
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct DefensePolicy {
    pub enabled: bool,
    #[serde(deserialize_with = "null_default")]
    pub rules: Vec<PolicyRule>,
}
fn null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}
impl DefensePolicy {
    /// Parse and validate a bank policy, accepting detector names belonging to compiled extensions.
    /// # Errors
    /// Rejects malformed rules and unknown exclusions for the built-in detector.
    pub fn parse(raw: Option<&Value>) -> Result<Self> {
        let Some(raw) = raw.filter(|value| !value.is_null()) else {
            return Ok(Self::default());
        };
        Self::validate(Self::deserialize(raw))
    }

    /// Parse the bank's existing JSON object without cloning it.
    /// # Errors
    /// Rejects malformed policies as in [`Self::parse`].
    pub fn parse_object(raw: Option<&Map<String, Value>>) -> Result<Self> {
        let Some(raw) = raw else {
            return Ok(Self::default());
        };
        let deserializer = serde::de::value::MapDeserializer::new(
            raw.iter().map(|(key, value)| (key.as_str(), value)),
        );
        Self::validate(Self::deserialize(deserializer))
    }

    fn validate(policy: serde_json::Result<Self>) -> Result<Self> {
        let invalid = |reason: &str| Error::Rejected {
            status: 422,
            reason: format!("invalid memory_defense policy: {reason}"),
        };
        let policy = policy.map_err(|err| invalid(&err.to_string()))?;
        for rule in &policy.rules {
            if rule.on.is_empty() {
                return Err(invalid("on must be a non-empty string"));
            }
            if rule.on == "sensitive_data"
                && rule
                    .exclude
                    .iter()
                    .any(|name| !PATTERNS.iter().any(|(label, _)| label == name))
            {
                return Err(invalid("unknown exclude pattern(s)"));
            }
        }
        Ok(policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn borrowed_policy_parsing_preserves_validation() {
        let raw = serde_json::json!({"enabled":true,"rules":[{"on":"custom_detector","action":"block","exclude":null},{"on":"sensitive_data","action":"redact","exclude":["github_token"]}]});
        let policy = DefensePolicy::parse_object(raw.as_object()).unwrap();
        assert!(policy.enabled);
        assert_eq!(policy.rules[0].action, DefenseAction::Block);
        assert_eq!(policy.rules[0].exclude, Vec::<String>::new());
        assert_eq!(policy.rules[1].exclude, ["github_token"]);
        let invalid = serde_json::json!({"enabled":true,"rules":[{"on":"sensitive_data","action":"block","exclude":["unknown-pattern"]}]});
        assert!(matches!(
            DefensePolicy::parse_object(invalid.as_object()),
            Err(Error::Rejected { status: 422, .. })
        ));
        assert!(!DefensePolicy::parse_object(None).unwrap().enabled);
    }
}
