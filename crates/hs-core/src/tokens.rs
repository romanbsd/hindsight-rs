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

fn truncate_at_cut<'a>(
    tokenizer: &CoreBpe,
    text: &'a str,
    max_tokens: usize,
    complete: bool,
) -> Option<(&'a str, usize)> {
    let mut probe = max_tokens.saturating_mul(4).max(256);
    let mut tokens = Vec::new();
    while probe < text.len()
        && (complete || probe.saturating_add(MAX_CUT_LOOKAHEAD_BYTES) < text.len())
    {
        // A cut in this prefix is also a cut of the entire text. Bound the
        // search so a long unbroken input can fall back to a single encoding.
        let cut = probe_cut(tokenizer, text, probe)?;
        let prefix = &text[..cut];
        tokens.clear();
        tokenizer.encode_into(prefix, &mut tokens);
        if tokens.len() >= max_tokens {
            return Some(truncate_encoded(tokenizer, prefix, max_tokens, &tokens));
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
