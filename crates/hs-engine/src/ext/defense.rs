//! Regex memory defense with reference pattern order, Luhn and fingerprinted hits.
use async_trait::async_trait;
use fancy_regex::{Expr, Regex};
use hs_core::{
    Error, RequestContext, Result,
    defense::{DECIMAL_ZEROES, DefenseAction, DefensePolicy, PATTERNS},
};
use serde::Serialize;
use std::{borrow::Cow, sync::OnceLock};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DefenseHit {
    pub detector: String,
    pub preview: String,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct DefenseDecision {
    pub action: DefenseAction,
    pub detector: Option<String>,
    pub message: String,
    #[serde(skip_serializing)]
    pub redacted_content: Option<String>,
    pub matched_types: Vec<String>,
    pub hits: Vec<DefenseHit>,
}

/// A normalized item ready for screening. Ownership of the text travels with
/// the result so built-in batch screening can run on a blocking worker.
pub struct DefenseInput<'a> {
    pub document_id: Option<&'a str>,
    pub text: String,
    pub tags: &'a [String],
}

/// The retained text and safe decision metadata from one screened item.
/// The original text is released immediately for blocked or redacted inputs.
pub struct ScreenedText {
    pub text: Option<String>,
    pub decision: DefenseDecision,
}

impl ScreenedText {
    #[must_use]
    pub fn from_decision(original: String, mut decision: DefenseDecision) -> Self {
        let text = match decision.action {
            DefenseAction::Allow => Some(original),
            DefenseAction::Redact => decision.redacted_content.take(),
            DefenseAction::Block => None,
        };
        decision.redacted_content = None;
        Self { text, decision }
    }
}

/// A compiled detector receives the original item content before extraction or queuing.
#[async_trait]
pub trait MemoryDefense: Send + Sync {
    async fn screen(
        &self,
        policy: &DefensePolicy,
        bank: &str,
        document_id: Option<&str>,
        content: &str,
        tags: &[String],
        ctx: &RequestContext,
    ) -> Result<DefenseDecision>;

    /// Screen inputs in order, returning the successful prefix and first error.
    /// Use `ScreenedText::from_decision` to relinquish discarded input text.
    /// The default preserves the existing per-item extension contract.
    async fn screen_batch(
        &self,
        policy: &DefensePolicy,
        bank: &str,
        inputs: Vec<DefenseInput<'_>>,
        ctx: &RequestContext,
    ) -> Vec<Result<ScreenedText>> {
        let mut results = Vec::with_capacity(inputs.len());
        for input in inputs {
            let result = match ctx.check_cancelled() {
                Ok(()) => self
                    .screen(
                        policy,
                        bank,
                        input.document_id,
                        &input.text,
                        input.tags,
                        ctx,
                    )
                    .await
                    .map(|decision| ScreenedText::from_decision(input.text, decision)),
                Err(error) => Err(error),
            };
            let failed = result.is_err();
            results.push(result);
            if failed {
                break;
            }
        }
        results
    }
}
pub struct RegexDefense {
    slots: std::sync::Arc<tokio::sync::Semaphore>,
}
impl RegexDefense {
    pub(crate) fn new(slots: std::sync::Arc<tokio::sync::Semaphore>) -> Self {
        Self { slots }
    }
}
#[async_trait]
impl MemoryDefense for RegexDefense {
    async fn screen(
        &self,
        policy: &DefensePolicy,
        _bank: &str,
        _document_id: Option<&str>,
        content: &str,
        _tags: &[String],
        ctx: &RequestContext,
    ) -> Result<DefenseDecision> {
        let prepared = PreparedRegex::new(policy);
        if prepared.action == DefenseAction::Allow {
            return Ok(DefenseDecision::default());
        }
        ctx.check_cancelled()?;
        if content.len() >= hs_core::cpu::CPU_WORK_BYTES {
            let content = content.to_owned();
            hs_core::cpu::bounded_cpu(&self.slots, move || prepared.screen(&content)).await?
        } else {
            prepared.screen(content)
        }
    }

    async fn screen_batch(
        &self,
        policy: &DefensePolicy,
        _bank: &str,
        inputs: Vec<DefenseInput<'_>>,
        ctx: &RequestContext,
    ) -> Vec<Result<ScreenedText>> {
        let prepared = PreparedRegex::new(policy);
        let bytes = if prepared.action == DefenseAction::Allow {
            0
        } else {
            inputs.iter().fold(0usize, |total, input| {
                total.saturating_add(input.text.len())
            })
        };
        let texts = inputs
            .into_iter()
            .map(|input| input.text)
            .collect::<Vec<_>>();
        let cancel = ctx.cancel.clone();
        let work = move || {
            let mut results = Vec::with_capacity(texts.len());
            for text in texts {
                let result = if cancel.is_cancelled() {
                    Err(Error::Cancelled)
                } else {
                    prepared
                        .screen(&text)
                        .map(|decision| ScreenedText::from_decision(text, decision))
                };
                let failed = result.is_err();
                results.push(result);
                if failed {
                    break;
                }
            }
            results
        };
        match hs_core::cpu::bounded_cpu_if_large(&self.slots, bytes, work).await {
            Ok(results) => results,
            Err(error) => vec![Err(error)],
        }
    }
}

struct PreparedRegex {
    action: DefenseAction,
    excluded: Vec<bool>,
}
impl PreparedRegex {
    fn new(policy: &DefensePolicy) -> Self {
        let rule = policy
            .rules
            .iter()
            .find(|rule| policy.enabled && rule.on == "sensitive_data");
        let action = rule.map_or(DefenseAction::Allow, |rule| rule.action);
        let excluded = rule.map_or_else(Vec::new, |rule| exclusions(&rule.exclude));
        Self { action, excluded }
    }

    fn screen(&self, content: &str) -> Result<DefenseDecision> {
        if self.action == DefenseAction::Allow {
            return Ok(DefenseDecision::default());
        }
        let (content, matched_types, hits) = redact_prepared(content, &self.excluded, true)?;
        if matched_types.is_empty() {
            return Ok(DefenseDecision::default());
        }
        Ok(DefenseDecision {
            action: self.action,
            detector: Some("sensitive_data".into()),
            message: format!(
                "Sensitive data pattern matched: {}",
                matched_types.join(", ")
            ),
            redacted_content: (self.action == DefenseAction::Redact)
                .then_some(content)
                .flatten(),
            matched_types,
            hits,
        })
    }
}
fn exclusions(exclude: &[String]) -> Vec<bool> {
    PATTERNS
        .iter()
        .map(|(label, _)| exclude.iter().any(|skip| skip == label))
        .collect()
}

// Derive mandatory case-sensitive literals from the parsed expression. A
// leading assertion consumes no text. Stop at the first optional, alternative,
// or nonliteral expression so unfamiliar regex syntax cannot skip a detector.
fn mandatory_prefix(pattern: &str) -> String {
    let Ok(tree) = Expr::parse_tree(pattern) else {
        return String::new();
    };
    let parts = match &tree.expr {
        Expr::Concat(parts) => parts.as_slice(),
        part => std::slice::from_ref(part),
    };
    let mut prefix = String::new();
    for part in parts {
        match part {
            Expr::LookAround(..) | Expr::Assertion(_) if prefix.is_empty() => {}
            Expr::Literal { val, casei: false } => {
                let length = val
                    .bytes()
                    .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
                    .count();
                prefix.push_str(&val[..length]);
                if length != val.len() {
                    break;
                }
            }
            _ => break,
        }
    }
    prefix
}

fn prefix_set() -> &'static regex::RegexSet {
    static PREFIXES: OnceLock<regex::RegexSet> = OnceLock::new();
    PREFIXES.get_or_init(|| {
        regex::RegexSet::new(
            PATTERNS
                .iter()
                .map(|(_, pattern)| regex::escape(&mandatory_prefix(pattern))),
        )
        .expect("literal defense prefixes compile")
    })
}

// Redactions always introduce bracketed markers. Prefixes contain only
// ASCII alphanumerics, underscore and hyphen, so no new prefix can cross a
// marker boundary. Including all marker prefixes is a conservative superset.
fn replacement_prefixes() -> &'static [bool] {
    static REPLACEMENTS: OnceLock<Vec<bool>> = OnceLock::new();
    REPLACEMENTS.get_or_init(|| {
        let mut possible = vec![false; PATTERNS.len()];
        for (label, _) in PATTERNS {
            for index in &prefix_set().matches(&format!("[REDACTED:{label}]")) {
                possible[index] = true;
            }
        }
        possible
    })
}

#[cfg(test)]
fn previous_prefix_set() -> &'static regex::RegexSet {
    static SET: OnceLock<regex::RegexSet> = OnceLock::new();
    SET.get_or_init(|| {
        regex::RegexSet::new(PATTERNS.iter().map(|(_, pattern)| {
            let pattern = pattern.strip_prefix("(?<![A-Za-z0-9_])").unwrap_or(pattern);
            let prefix: String = pattern
                .chars()
                .take_while(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
                .collect();
            regex::escape(&prefix)
        }))
        .expect("literal prefix patterns")
    })
}

fn pattern_error(_: fancy_regex::Error) -> Error {
    // Regex errors must never expose input or allow unscreened content to proceed.
    Error::Other(anyhow::anyhow!("Memory defense pattern matching failed"))
}
fn patterns() -> &'static [(&'static str, Regex)] {
    static COMPILED: OnceLock<Vec<(&str, Regex)>> = OnceLock::new();
    COMPILED.get_or_init(|| {
        PATTERNS
            .iter()
            .map(|(label, pattern)| {
                (
                    *label,
                    Regex::new(pattern).expect("pinned memory defense regex compiles"),
                )
            })
            .collect()
    })
}
fn fingerprint(text: &str) -> String {
    let keep = match text.chars().take(16).count() {
        0..=5 => return "[redacted]".into(),
        6..=15 => 2,
        _ => 4,
    };
    let mut result: String = text.chars().take(keep).collect();
    result.push_str("...");
    if let Some((start, _)) = text.char_indices().rev().nth(keep - 1) {
        result.push_str(&text[start..]);
    }
    result
}
fn decimal_digit(ch: char) -> Option<u32> {
    if ch.is_ascii_digit() {
        return ch.to_digit(10);
    }
    let number = u32::from(ch);
    let index = DECIMAL_ZEROES
        .partition_point(|zero| *zero <= number)
        .checked_sub(1)?;
    let digit = number.checked_sub(DECIMAL_ZEROES[index])?;
    (digit < 10).then_some(digit)
}
fn luhn(value: &str) -> bool {
    // The pinned credit-card pattern contains 13–16 decimal digits. A stack
    // buffer preserves the reference's forward Unicode decoding and
    // reverse-position checksum without an allocation.
    let mut digits = [0; 16];
    let mut count = 0;
    for ch in value.chars().filter(|ch| !matches!(ch, ' ' | '-')) {
        let Some(digit) = decimal_digit(ch) else {
            return false;
        };
        let Some(slot) = digits.get_mut(count) else {
            return false;
        };
        *slot = digit;
        count += 1;
    }
    let digits = &digits[..count];
    if count < 13 || digits.iter().all(|digit| *digit == digits[0]) {
        return false;
    }
    digits
        .iter()
        .rev()
        .enumerate()
        .map(|(index, digit)| {
            if index % 2 == 0 {
                *digit
            } else {
                let doubled = digit * 2;
                if doubled > 9 { doubled - 9 } else { doubled }
            }
        })
        .sum::<u32>()
        % 10
        == 0
}
fn hit(label: &str, value: &str) -> DefenseHit {
    DefenseHit {
        detector: label.into(),
        preview: fingerprint(value),
    }
}
fn uuid_ranges(content: &str) -> Result<Vec<std::ops::Range<usize>>> {
    static UUID: OnceLock<Regex> = OnceLock::new();
    let uuid = UUID.get_or_init(|| Regex::new(r"(?<![A-Za-z0-9_])[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}(?![A-Za-z0-9_])").expect("literal UUID regex"));
    uuid.find_iter(content)
        .map(|m| m.map(|m| m.range()).map_err(pattern_error))
        .collect()
}
fn redact_cards(
    content: &str,
    pattern: &Regex,
    hits: &mut Vec<DefenseHit>,
) -> Result<Option<String>> {
    let mut identifiers = None;
    let mut output = String::new();
    let mut copied = 0;
    let mut start = 0;
    while let Some(candidate) = pattern
        .find_from_pos(content, start)
        .map_err(pattern_error)?
    {
        let value = candidate.as_str();
        let overlaps_uuid = if luhn(value) {
            if identifiers.is_none() {
                identifiers = Some(uuid_ranges(content)?);
            }
            let ranges = identifiers.as_deref().unwrap_or_default();
            let index = ranges.partition_point(|range| range.end <= candidate.start());
            ranges
                .get(index)
                .is_some_and(|range| range.start < candidate.end())
        } else {
            true
        };
        if overlaps_uuid {
            start = candidate.start() + value.chars().next().map_or(1, char::len_utf8);
            continue;
        }
        output.push_str(&content[copied..candidate.start()]);
        output.push_str("[REDACTED:credit_card]");
        hits.push(hit("credit_card", value));
        copied = candidate.end();
        start = copied;
    }
    if copied == 0 {
        return Ok(None);
    }
    output.push_str(&content[copied..]);
    Ok(Some(output))
}
#[cfg(test)]
fn redact(
    initial: &str,
    exclude: &[String],
) -> Result<(Option<String>, Vec<String>, Vec<DefenseHit>)> {
    redact_prepared(initial, &exclusions(exclude), true)
}

fn redact_prepared(
    initial: &str,
    excluded: &[bool],
    prefilter: bool,
) -> Result<(Option<String>, Vec<String>, Vec<DefenseHit>)> {
    redact_with_prefilter(initial, excluded, prefilter, false)
}

fn redact_with_prefilter(
    initial: &str,
    excluded: &[bool],
    prefilter: bool,
    rescan: bool,
) -> Result<(Option<String>, Vec<String>, Vec<DefenseHit>)> {
    let mut content = Cow::Borrowed(initial);
    let mut matched = Vec::new();
    let mut hits = Vec::new();
    #[cfg(test)]
    let prefixes = if rescan {
        previous_prefix_set()
    } else {
        prefix_set()
    };
    #[cfg(not(test))]
    let prefixes = prefix_set();
    let mut possible = prefilter.then(|| prefixes.matches(initial));
    for (index, (label, pattern)) in patterns().iter().enumerate() {
        if excluded[index]
            || possible.as_ref().is_some_and(|matches| {
                !matches.matched(index)
                    && (rescan
                        || matches!(content, Cow::Borrowed(_))
                        || !replacement_prefixes()[index])
            })
        {
            continue;
        }
        if *label == "credit_card" {
            if let Some(redacted) = redact_cards(&content, pattern, &mut hits)? {
                content = Cow::Owned(redacted);
                if rescan {
                    possible = prefilter.then(|| prefixes.matches(&content));
                }
                matched.push((*label).into());
            }
            continue;
        }
        let mut output = String::new();
        let mut copied = 0;
        for captures in pattern.captures_iter(content.as_ref()) {
            let captures = captures.map_err(pattern_error)?;
            let Some(full) = captures.get(0) else {
                continue;
            };
            let preview = if captures.len() == 1 {
                Some(full.as_str())
            } else {
                (1..captures.len())
                    .filter_map(|index| captures.get(index).map(|m| m.as_str()))
                    .filter(|text| !text.is_empty())
                    .reduce(|first, second| {
                        if second.chars().count() > first.chars().count() {
                            second
                        } else {
                            first
                        }
                    })
            };
            if let Some(value) = preview {
                hits.push(hit(label, value));
            }
            output.push_str(&content[copied..full.start()]);
            output.push_str("[REDACTED:");
            output.push_str(label);
            output.push(']');
            copied = full.end();
        }
        if copied > 0 {
            matched.push((*label).into());
            output.push_str(&content[copied..]);
            content = Cow::Owned(output);
            if rescan {
                possible = prefilter.then(|| prefixes.matches(&content));
            }
        }
    }
    Ok((
        match content {
            Cow::Borrowed(_) => None,
            Cow::Owned(text) => Some(text),
        },
        matched,
        hits,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_requires_a_mandatory_case_sensitive_literal() {
        assert_eq!(
            mandatory_prefix(r"(?<![A-Za-z0-9_])sk_(?:live|test)_"),
            "sk_"
        );
        assert_eq!(mandatory_prefix("ab|cd"), "");
        assert_eq!(mandatory_prefix("ab?c"), "a");
        assert_eq!(mandatory_prefix("(?i)ABC"), "");
        assert_eq!(mandatory_prefix(r"prefix\.suffix"), "prefix");
    }

    #[test]
    fn pinned_reference_cases() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/golden/memory_defense.json")).unwrap();
        for case in cases.as_array().unwrap() {
            let input = case["text"].as_str().unwrap();
            let exclude: Vec<String> = serde_json::from_value(case["exclude"].clone()).unwrap();
            let (content, matched_types, hits) = redact(input, &exclude).unwrap();
            assert_eq!(
                (content.clone(), matched_types.clone(), hits.clone()),
                redact_prepared(input, &exclusions(&exclude), false).unwrap()
            );
            assert_eq!(
                serde_json::json!({"content":content.as_deref().unwrap_or(input),"matched_types":matched_types,"hits":hits}),
                case["expected"],
                "{input}"
            );
        }
    }

    #[tokio::test]
    async fn extension_batch_preserves_order_and_stops_on_error() {
        struct Detector(std::sync::Mutex<Vec<String>>);

        #[async_trait]
        impl MemoryDefense for Detector {
            async fn screen(
                &self,
                _: &DefensePolicy,
                _: &str,
                _: Option<&str>,
                content: &str,
                _: &[String],
                _: &RequestContext,
            ) -> Result<DefenseDecision> {
                self.0.lock().unwrap().push(content.to_owned());
                if content == "fail" {
                    return Err(Error::BadRequest("detector refused item".into()));
                }
                Ok(DefenseDecision::default())
            }
        }

        let detector = Detector(std::sync::Mutex::new(Vec::new()));
        let ctx = RequestContext::default();
        let inputs = || {
            ["first", "fail", "third"]
                .into_iter()
                .map(|text| DefenseInput {
                    document_id: Some("fixture"),
                    text: text.to_owned(),
                    tags: &[],
                })
                .collect()
        };
        let policy = DefensePolicy::default();
        let results = detector.screen_batch(&policy, "bank", inputs(), &ctx).await;
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].as_ref().unwrap().text.as_deref(), Some("first"));
        assert!(matches!(results[1], Err(Error::BadRequest(_))));
        assert_eq!(&*detector.0.lock().unwrap(), &["first", "fail"]);
        ctx.cancel.cancel();
        let results = detector.screen_batch(&policy, "bank", inputs(), &ctx).await;
        assert_eq!(results.len(), 1);
        assert!(matches!(results[0], Err(Error::Cancelled)));
        assert_eq!(&*detector.0.lock().unwrap(), &["first", "fail"]);
    }
}

#[cfg(test)]
#[path = "defense_bench.rs"]
mod pass1_bench;
