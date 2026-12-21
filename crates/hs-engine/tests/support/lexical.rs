//! Match the pinned Python blackbox stub's lexical model.

use blake2::{Blake2b, Digest, digest::consts::U8};
use hs_core::Result;
use hs_models::embed::{Embedder, ProviderInfo};

const DIMENSION: usize = 384;
type TokenHash = Blake2b<U8>;

pub struct LexicalEmbedder;

fn cjk(ch: char) -> bool {
    matches!(ch, '\u{4e00}'..='\u{9fff}' | '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}' | '\u{ac00}'..='\u{d7af}')
}

fn add_token(vector: &mut [f64; DIMENSION], token: &str) {
    if token.is_empty() {
        return;
    }
    // Python hashlib.blake2b(digest_size=8) configures the output length in the
    // hash parameters. Truncating a 64-byte digest would change every slot.
    let value = u64::from_be_bytes(TokenHash::digest(token.as_bytes()).into());
    let width = u64::try_from(DIMENSION).unwrap();
    let primary = usize::try_from(value % width).unwrap();
    let secondary = usize::try_from((value >> 32) % width).unwrap();
    vector[primary] += 1.0;
    vector[secondary] += 0.5;
}

#[allow(clippy::cast_possible_truncation)] // The provider returns f32; normalize in f64 as the Python fixture does.
fn lexical_embedding(text: &str) -> Vec<f32> {
    let mut vector = [0.0; DIMENSION];
    let lower = text.to_lowercase();
    let mut ascii_start = None;
    for (offset, ch) in lower.char_indices() {
        if ch.is_ascii_alphanumeric() {
            ascii_start.get_or_insert(offset);
        } else {
            if let Some(start) = ascii_start.take() {
                add_token(&mut vector, &lower[start..offset]);
            }
            if cjk(ch) {
                add_token(&mut vector, &lower[offset..offset + ch.len_utf8()]);
            }
        }
    }
    if let Some(start) = ascii_start {
        add_token(&mut vector, &lower[start..]);
    }
    let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm == 0.0 {
        let mut fallback = vec![0.0; DIMENSION];
        fallback[0] = 1.0;
        fallback
    } else {
        vector
            .into_iter()
            .map(|value| (value / norm) as f32)
            .collect()
    }
}

#[async_trait::async_trait]
impl Embedder for LexicalEmbedder {
    fn dimension(&self) -> usize {
        DIMENSION
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|text| lexical_embedding(text)).collect())
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(lexical_embedding(text))
    }

    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "reference-lexical".into(),
            dimension: DIMENSION,
        }
    }
}
