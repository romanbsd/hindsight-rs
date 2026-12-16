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

    /// Return the UTF-8 prefix fitting within the token budget.
    ///
    /// # Panics
    ///
    /// Panics if the built-in tokenizer cannot decode tokens it just encoded.
    #[must_use]
    pub fn truncate(self, text: &str, max_tokens: usize) -> &str {
        if max_tokens == 0 {
            return "";
        }
        let tokenizer = self.tokenizer();
        if text.len() >= MIN_PREFIX_PROBE_BYTES
            && let Some(prefix) = truncate_at_cut(tokenizer, text, max_tokens)
        {
            return prefix;
        }
        truncate_encoded(tokenizer, text, max_tokens, &tokenizer.encode(text))
    }
}

fn truncate_at_cut<'a>(tokenizer: &CoreBpe, text: &'a str, max_tokens: usize) -> Option<&'a str> {
    let mut probe = max_tokens.saturating_mul(4).max(256);
    let mut tokens = Vec::new();
    while probe < text.len() {
        // A cut in this prefix is also a cut of the entire text. Bound the
        // search so a long unbroken input can fall back to a single encoding.
        let end = text.floor_char_boundary(
            probe
                .saturating_add(MAX_CUT_LOOKAHEAD_BYTES)
                .min(text.len()),
        );
        let cut = tokenizer.next_cut(&text[..end], probe)?;
        let prefix = &text[..cut];
        tokens.clear();
        tokenizer.encode_into(prefix, &mut tokens);
        if tokens.len() >= max_tokens {
            return Some(truncate_encoded(tokenizer, prefix, max_tokens, &tokens));
        }
        probe = cut.saturating_mul(2);
    }
    None
}

fn truncate_encoded<'a>(
    tokenizer: &CoreBpe,
    text: &'a str,
    max_tokens: usize,
    tokens: &[u32],
) -> &'a str {
    let Some(prefix) = tokens.get(..max_tokens) else {
        return text;
    };
    if prefix.len() == tokens.len() {
        return text;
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
        if tokenizer.count(candidate) <= max_tokens {
            return candidate;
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
                    assert_eq!(actual, truncate_encoded(tokenizer, &text, limit, &ids));
                    assert!(encoding.count(actual) <= limit);
                }
            }
        }
    }
}
