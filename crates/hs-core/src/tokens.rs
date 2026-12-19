//! Token accounting for recall, retain, and consolidation budgets.

use serde::{Deserialize, Serialize};
use tiktoken::CoreBpe;

const MIN_PREFIX_PROBE_BYTES: usize = 2_048;
const MAX_CUT_LOOKAHEAD_BYTES: usize = 512;

/// Encodings supported by the W0 server.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Encoding {
    #[default]
    #[serde(rename = "o200k_base")]
    O200kBase,
    #[serde(rename = "cl100k_base")]
    Cl100kBase,
}

impl Encoding {
    fn tokenizer(self) -> &'static CoreBpe {
        let name = match self {
            Self::O200kBase => "o200k_base",
            Self::Cl100kBase => "cl100k_base",
        };
        tiktoken::get_encoding(name)
            .expect("configured token vocabularies are built into the crate")
    }

    /// Count ordinary tokens. Special-token-looking text is treated as input text.
    #[must_use]
    pub fn count(self, text: &str) -> usize {
        self.tokenizer().count(text)
    }

    /// Count a complete text if it fits the budget, stopping early when a
    /// tokenizer-safe prefix proves that the complete text cannot fit.
    #[must_use]
    pub fn count_at_most(self, text: &str, max_tokens: usize) -> Option<usize> {
        if max_tokens == 0 {
            return text.is_empty().then_some(0);
        }
        let tokenizer = self.tokenizer();
        let probe = max_tokens.saturating_mul(4).max(256);
        if text.len() >= MIN_PREFIX_PROBE_BYTES
            && probe < text.len()
            && let Some(cut) = probe_cut(tokenizer, text, probe)
            && tokenizer.count(&text[..cut]) >= max_tokens
        {
            // The nonempty suffix is tokenized independently at a safe cut.
            return None;
        }
        let count = tokenizer.count(text);
        (count <= max_tokens).then_some(count)
    }

    /// Return the UTF-8 prefix fitting within the token budget.
    ///
    /// # Panics
    ///
    /// Panics if the built-in tokenizer cannot decode tokens it just encoded.
    #[must_use]
    pub fn truncate(self, text: &str, max_tokens: usize) -> &str {
        self.truncate_and_count(text, max_tokens).0
    }

    /// Return the UTF-8 prefix and its actual token count, sharing the encoding work.
    /// # Panics
    /// Panics if the built-in tokenizer cannot decode tokens it just encoded.
    #[must_use]
    pub fn truncate_and_count(self, text: &str, max_tokens: usize) -> (&str, usize) {
        if max_tokens == 0 {
            return ("", 0);
        }
        let tokenizer = self.tokenizer();
        if text.len() >= MIN_PREFIX_PROBE_BYTES
            && let Some(prefix) = truncate_at_cut(tokenizer, text, max_tokens, true)
        {
            return prefix;
        }
        truncate_encoded(tokenizer, text, max_tokens, &tokenizer.encode(text))
    }

    /// Establish that an incomplete prefix alone makes a whole source too
    /// large to include. With full look-ahead the cut is stable in the source.
    #[must_use]
    pub fn prefix_exceeds_budget(self, prefix: &str, max_tokens: usize) -> bool {
        max_tokens == 0 || prefix_covers_budget(self.tokenizer(), prefix, max_tokens)
    }

    /// Whether an incomplete source can begin token-safe progressive probing.
    /// A longer probe may still fail to cover the budget.
    #[must_use]
    pub fn can_extend_prefix(self, prefix: &str, max_tokens: usize) -> bool {
        let probe = max_tokens.saturating_mul(4).max(256);
        probe.saturating_add(MAX_CUT_LOOKAHEAD_BYTES) < prefix.len()
            && probe_cut(self.tokenizer(), prefix, probe).is_some()
    }

    /// Truncate an incomplete text prefix only if it proves coverage of the
    /// entire token budget at a tokenizer-safe cut with full look-ahead.
    /// `None` requires the caller to fetch the complete original text.
    /// # Panics
    /// Panics if the built-in tokenizer cannot decode tokens it just encoded.
    #[must_use]
    pub fn truncate_prefix_and_count(
        self,
        prefix: &str,
        max_tokens: usize,
    ) -> Option<(&str, usize)> {
        if max_tokens == 0 {
            return Some(("", 0));
        }
        truncate_at_cut(self.tokenizer(), prefix, max_tokens, false)
    }
}

/// A tokenized, stable prefix for repeated truncation at descending budgets.
/// Large inputs only encode as much text as the largest requested budget needs.
pub struct PreparedTruncation<'a> {
    encoding: Encoding,
    source: &'a str,
    prefix: &'a str,
    tokens: Vec<u32>,
    limit: usize,
}

impl Encoding {
    /// Prepare a bounded prefix once for repeated truncation. Cuts use the same
    /// tokenizer-safe look-ahead as ordinary truncation.
    #[must_use]
    pub fn prepare_truncation(self, text: &str, limit: usize) -> PreparedTruncation<'_> {
        let tokenizer = self.tokenizer();
        let mut tokens = Vec::new();
        let prefix = if text.len() >= MIN_PREFIX_PROBE_BYTES {
            probe_prefixes(tokenizer, text, limit, true, |prefix| {
                tokens.clear();
                tokenizer.encode_into(prefix, &mut tokens);
                (tokens.len() >= limit).then_some(prefix)
            })
        } else {
            None
        }
        .unwrap_or_else(|| {
            tokens.clear();
            tokenizer.encode_into(text, &mut tokens);
            text
        });
        PreparedTruncation {
            encoding: self,
            source: text,
            prefix,
            tokens,
            limit,
        }
    }
}
impl<'a> PreparedTruncation<'a> {
    /// Return the identical UTF-8 prefix as ordinary truncation. Larger budgets
    /// than the prepared one use the complete source.
    #[must_use]
    pub fn truncate(&self, limit: usize) -> &'a str {
        if limit == 0 {
            return "";
        }
        if limit > self.limit {
            return self.encoding.truncate(self.source, limit);
        }
        truncate_encoded(self.encoding.tokenizer(), self.prefix, limit, &self.tokens).0
    }
}

/// Pack whole rows in order, skipping oversized rows. If none fit, keep the
/// first whole row when the budget is positive.
pub fn pack_complete(
    count: usize,
    budget: usize,
    mut cost: impl FnMut(usize, usize) -> Option<usize>,
) -> Vec<bool> {
    let mut selected = vec![false; count];
    if budget == 0 {
        return selected;
    }
    let mut remaining = budget;
    let mut any = false;
    for (index, keep) in selected.iter_mut().enumerate() {
        if let Some(tokens) = cost(index, remaining).filter(|tokens| *tokens <= remaining) {
            remaining -= tokens;
            *keep = true;
            any = true;
        }
    }
    if !any && let Some(first) = selected.first_mut() {
        *first = true;
    }
    selected
}

fn truncate_at_cut<'a>(
    tokenizer: &CoreBpe,
    text: &'a str,
    max_tokens: usize,
    complete: bool,
) -> Option<(&'a str, usize)> {
    let mut tokens = Vec::new();
    probe_prefixes(tokenizer, text, max_tokens, complete, |prefix| {
        tokens.clear();
        tokenizer.encode_into(prefix, &mut tokens);
        (tokens.len() >= max_tokens)
            .then(|| truncate_encoded(tokenizer, prefix, max_tokens, &tokens))
    })
}

fn prefix_covers_budget(tokenizer: &CoreBpe, text: &str, max_tokens: usize) -> bool {
    probe_prefixes(tokenizer, text, max_tokens, false, |prefix| {
        (tokenizer.count(prefix) >= max_tokens).then_some(())
    })
    .is_some()
}

// A cut in this prefix is also a cut of the entire text. Bound the search
// so a long unbroken input can fall back to a single encoding.
fn probe_prefixes<'a, T>(
    tokenizer: &CoreBpe,
    text: &'a str,
    max_tokens: usize,
    complete: bool,
    mut inspect: impl FnMut(&'a str) -> Option<T>,
) -> Option<T> {
    let mut probe = max_tokens.saturating_mul(4).max(256);
    while probe < text.len()
        && (complete || probe.saturating_add(MAX_CUT_LOOKAHEAD_BYTES) < text.len())
    {
        let cut = probe_cut(tokenizer, text, probe)?;
        if let Some(result) = inspect(&text[..cut]) {
            return Some(result);
        }
        let next = cut.saturating_mul(2);
        if next <= probe {
            return None;
        }
        probe = next;
    }
    None
}

fn probe_cut(tokenizer: &CoreBpe, text: &str, probe: usize) -> Option<usize> {
    let end = text.floor_char_boundary(
        probe
            .saturating_add(MAX_CUT_LOOKAHEAD_BYTES)
            .min(text.len()),
    );
    tokenizer.next_cut(&text[..end], probe)
}

fn truncate_encoded<'a>(
    tokenizer: &CoreBpe,
    text: &'a str,
    max_tokens: usize,
    tokens: &[u32],
) -> (&'a str, usize) {
    let Some(prefix) = tokens.get(..max_tokens) else {
        return (text, tokens.len());
    };
    if prefix.len() == tokens.len() {
        return (text, tokens.len());
    }
    // Each ID came from this vocabulary. Sum the byte lengths directly
    // instead of allocating a decoded copy of the prefix.
    let mut end = prefix
        .iter()
        .map(|&id| {
            tokenizer
                .token_bytes(id)
                .expect("tokenizer recognizes its own tokens")
                .len()
        })
        .sum::<usize>();
    // Tokens can split UTF-8 characters. Retokenizing the cut text can
    // change its count, so verify the actual slice.
    loop {
        let candidate = &text[..text.floor_char_boundary(end)];
        let count = tokenizer.count(candidate);
        if count <= max_tokens {
            return (candidate, count);
        }
        end = candidate.len().saturating_sub(1);
    }
}

/// Count tokens with the configured encoding, or `o200k_base` before startup.
#[must_use]
pub fn count(text: &str) -> usize {
    encoding().count(text)
}

/// Truncate with the configured encoding, or `o200k_base` before startup.
#[must_use]
pub fn truncate(text: &str, max_tokens: usize) -> &str {
    encoding().truncate(text, max_tokens)
}

fn encoding() -> Encoding {
    crate::config::global().map_or_else(Encoding::default, |config| config.tokenizer_encoding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_truncation_matches_complete_text_for_descending_budgets() {
        for encoding in [Encoding::O200kBase, Encoding::Cl100kBase] {
            for text in [
                "short 🐱".to_owned(),
                "文書の記録 🌍 café ".repeat(700),
                "a".repeat(22000),
            ] {
                let prepared = encoding.prepare_truncation(&text, 512);
                for limit in [0, 1, 16, 120, 256, 512, 1024] {
                    assert_eq!(prepared.truncate(limit), encoding.truncate(&text, limit));
                }
            }
        }
    }

    #[test]
    fn count_only_prefix_probe_matches_truncation() {
        for encoding in [Encoding::O200kBase, Encoding::Cl100kBase] {
            for text in [
                "A source document records evidence. ".repeat(900),
                "証拠の記録 🐱 café ".repeat(900),
                "a".repeat(30_000),
            ] {
                for budget in [0, 16, 256, 1024, 4096] {
                    for end in [1024, 4096, 16000, text.len()] {
                        let prefix = &text[..text.floor_char_boundary(end.min(text.len()))];
                        let baseline = budget == 0
                            || truncate_at_cut(encoding.tokenizer(), prefix, budget, false)
                                .is_some();
                        assert_eq!(baseline, encoding.prefix_exceeds_budget(prefix, budget));
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "release count-only evidence prefix benchmark"]
    fn benchmark_count_only_prefix() {
        use std::{hint::black_box, time::Instant};
        let encoding = Encoding::O200kBase;
        for budget in [32, 256, 1024] {
            let text = "A source document records evidence and includes café 🐱. ".repeat(900);
            let prefix = &text[..text.floor_char_boundary(8192)];
            let mut baseline = Vec::new();
            let mut candidate = Vec::new();
            for trial in 0..9 {
                for count in [trial % 2 == 0, trial % 2 != 0] {
                    let start = Instant::now();
                    for _ in 0..1000 {
                        black_box(if count {
                            encoding.prefix_exceeds_budget(prefix, budget)
                        } else {
                            truncate_at_cut(encoding.tokenizer(), prefix, budget, false).is_some()
                        });
                    }
                    if trial > 0 {
                        if count {
                            candidate.push(start.elapsed() / 1000);
                        } else {
                            baseline.push(start.elapsed() / 1000);
                        }
                    }
                }
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            eprintln!(
                "count-only prefix budget={budget}: baseline {:?}, candidate {:?}",
                baseline[4], candidate[4]
            );
        }
    }

    #[test]
    fn incomplete_prefix_can_only_reject_when_complete_source_exceeds_budget() {
        for encoding in [Encoding::O200kBase, Encoding::Cl100kBase] {
            for text in [
                "A source document records evidence. ".repeat(900),
                "証拠の記録 🐱 café ".repeat(900),
                "a".repeat(30_000),
            ] {
                for budget in [0, 16, 256, 4096] {
                    let prefix = &text[..text.floor_char_boundary(4096)];
                    if encoding.prefix_exceeds_budget(prefix, budget) {
                        assert!(encoding.count_at_most(&text, budget).is_none());
                    }
                    if encoding.count_at_most(&text, budget).is_some() {
                        assert!(!encoding.prefix_exceeds_budget(prefix, budget));
                    }
                }
            }
            assert!(encoding.prefix_exceeds_budget(&"Evidence appears here. ".repeat(220), 256));
            assert!(!encoding.prefix_exceeds_budget("short prefix", 256));
        }
    }

    #[test]
    fn safe_prefix_proves_exact_truncation_for_smaller_budgets() {
        for encoding in [Encoding::O200kBase, Encoding::Cl100kBase] {
            let full = "Multilingual evidence 中華 ภาษาไทย 👩🏽‍💻 about the compiler. ".repeat(1000);
            let prefix = &full[..full.floor_char_boundary(4096)];
            for budget in [0, 1, 10, 55, 200] {
                assert_eq!(
                    encoding.truncate_prefix_and_count(prefix, budget),
                    Some(encoding.truncate_and_count(&full, budget))
                );
            }
            assert_eq!(encoding.truncate_prefix_and_count("short", 200), None);
            assert_eq!(
                encoding.truncate_prefix_and_count(&" ".repeat(4096), 200),
                None
            );
            assert_eq!(encoding.truncate_prefix_and_count("", 0), Some(("", 0)));
        }
    }

    #[test]
    fn long_text_truncation_matches_full_encoding() {
        for encoding in [Encoding::O200kBase, Encoding::Cl100kBase] {
            let tokenizer = encoding.tokenizer();
            for text in [
                "A record in English. 中文 ภาษาไทย <|endoftext|> 👩🏽‍💻 ".repeat(128),
                " antidisestablishmentarianism".repeat(128),
                "👩🏽‍💻".repeat(512),
                " ".repeat(4096),
            ] {
                let ids = tokenizer.encode(&text);
                for limit in [1, 8, 64, 65, 300, ids.len(), ids.len() + 1] {
                    let actual = encoding.truncate(&text, limit);
                    assert_eq!(actual, truncate_encoded(tokenizer, &text, limit, &ids).0);
                    let (prefix, count) = encoding.truncate_and_count(&text, limit);
                    assert_eq!(prefix, actual);
                    assert_eq!(count, encoding.count(prefix));
                    assert!(encoding.count(actual) <= limit);
                    assert_eq!(
                        encoding.count_at_most(&text, limit),
                        (ids.len() <= limit).then_some(ids.len())
                    );
                }
            }
            assert_eq!(encoding.count_at_most("", 0), Some(0));
            assert_eq!(encoding.count_at_most("x", 0), None);
        }
    }

    #[test]
    #[ignore = "manual release-mode token accounting benchmark"]
    fn capped_count_benchmark() {
        use std::{hint::black_box, time::Instant};
        let encoding = Encoding::O200kBase;
        for (label, text, budget) in [
            (
                "short",
                "A short fact about memory retrieval.".repeat(4),
                128,
            ),
            (
                "long",
                "Multilingual memory recall 中文 👩🏽‍💻. ".repeat(600),
                128,
            ),
            (
                "long fitting",
                "A long fact about memory retrieval. ".repeat(100),
                4096,
            ),
            ("uncut", "x".repeat(8192), 128),
        ] {
            let count = encoding.count(&text);
            assert_eq!(
                encoding.count_at_most(&text, budget),
                (count <= budget).then_some(count)
            );
            let mut samples = [Vec::new(), Vec::new()];
            for iteration in 0..20 {
                for which in [iteration % 2, 1 - iteration % 2] {
                    let start = Instant::now();
                    for _ in 0..300 {
                        let text = black_box(text.as_str());
                        black_box(if which == 0 {
                            let count = encoding.count(text);
                            (count <= budget).then_some(count)
                        } else {
                            encoding.count_at_most(text, budget)
                        });
                    }
                    samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            for sample in &mut samples {
                sample.sort_by(f64::total_cmp);
            }
            println!(
                "capped count {label}, 300 texts: {:.3} ms -> {:.3} ms",
                samples[0][10], samples[1][10]
            );
        }
    }
    #[test]
    #[ignore = "manual release-mode token accounting benchmark"]
    fn chunk_budget_benchmark() {
        use std::{hint::black_box, time::Instant};
        let encoding = Encoding::O200kBase;
        let texts = [
            "The memory engine stores information about a conversation and recalls facts from it. "
                .repeat(24),
            "日本語と英語の混在 👩🏽‍💻 Rust PostgreSQL example. ".repeat(28),
            "Longer chunk to exercise prefix truncation. ".repeat(300),
        ];
        let budget = 8192;
        let old = |text: &str| {
            let prefix = encoding.truncate(text, budget);
            if prefix.len() == text.len() {
                encoding.count(prefix)
            } else {
                budget
            }
        };
        let new = |text: &str| {
            let (prefix, count) = encoding.truncate_and_count(text, budget);
            if prefix.len() == text.len() {
                count
            } else {
                budget
            }
        };
        for text in &texts {
            assert_eq!(old(text), new(text));
        }
        let mut samples = [Vec::new(), Vec::new()];
        for iteration in 0..10 {
            for which in [iteration % 2, 1 - iteration % 2] {
                let start = Instant::now();
                for _ in 0..400 {
                    for text in &texts {
                        let text = black_box(text);
                        black_box(if which == 0 { old(text) } else { new(text) });
                    }
                }
                samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        for sample in &mut samples {
            sample.sort_by(f64::total_cmp);
        }
        println!(
            "chunk token accounting median (1200 chunks): {:.3} ms -> {:.3} ms",
            samples[0][5], samples[1][5]
        );
    }
}
