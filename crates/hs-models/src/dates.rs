//! Native temporal-query analysis using hs-date-1 and Jiff civil dates.

mod model;
mod resolve;

use std::{
    borrow::Cow,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Context;
use hs_core::{Error, Result};
use jiff::civil::{Date, DateTime};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;

use model::{MAX_BYTES, Model};

const MODEL_NAME: &str = "text2date-0.1.3.safetensors";
const MODEL_SHA256: &str = "bd61e6805f3e41a7a0b4800d847123d013b29b02f45852cdf07a2acf997c1147";
const MAX_WEIGHT_BYTES: u64 = 24 * 1024 * 1024;
const SENTENCE_ENDS: [char; 7] = ['.', '!', '?', '。', '！', '？', '\n'];

/// Inclusive civil days. An open bound cannot be used by the temporal ranker.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DateRange {
    pub start: Option<Date>,
    pub end: Option<Date>,
}

/// The first complete temporal window, on the caller's own clock.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TemporalWindow {
    pub start: DateTime,
    pub end: DateTime,
}

/// CPU parser for the pinned hs-date-1 model.
#[derive(Clone)]
pub struct Text2Date {
    model: Arc<Model>,
    minimum_confidence: f32,
    inference_slot: Arc<Semaphore>,
}

impl Text2Date {
    /// Load the pinned weights from the user's model cache or `TEXT2DATE_WEIGHTS`.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid settings, missing weights or invalid model data.
    pub async fn from_environment() -> Result<Self> {
        let explicit = std::env::var_os("TEXT2DATE_WEIGHTS").map(PathBuf::from);
        let checksum = explicit.is_none().then_some(MODEL_SHA256);
        let path = explicit.or_else(default_model_path).ok_or_else(|| {
            Error::BadRequest("Set TEXT2DATE_WEIGHTS or configure the model cache".into())
        })?;
        let confidence = match std::env::var("TEXT2DATE_MIN_CONFIDENCE") {
            Ok(value) => value
                .parse::<f32>()
                .map_err(|_| Error::BadRequest("Invalid TEXT2DATE_MIN_CONFIDENCE".into()))?,
            Err(std::env::VarError::NotPresent) => 0.5,
            Err(error) => return Err(anyhow::Error::new(error).into()),
        };
        tokio::task::spawn_blocking(move || Self::load_inner(&path, confidence, checksum))
            .await
            .context("loading temporal query model")?
    }

    /// Load compatible weights on the current thread.
    ///
    /// # Errors
    ///
    /// Rejects unreadable, oversized or incompatible tensors and thresholds outside `[0, 1]`.
    pub fn load(path: &Path, minimum_confidence: f32) -> Result<Self> {
        Self::load_inner(path, minimum_confidence, None)
    }

    fn load_inner(path: &Path, minimum_confidence: f32, checksum: Option<&str>) -> Result<Self> {
        if !(0.0..=1.0).contains(&minimum_confidence) {
            return Err(Error::BadRequest(
                "TEXT2DATE_MIN_CONFIDENCE must be between zero and one".into(),
            ));
        }
        let mut data = Vec::new();
        File::open(path)
            .with_context(|| format!("opening text2date weights at {}", path.display()))?
            .take(MAX_WEIGHT_BYTES + 1)
            .read_to_end(&mut data)
            .context("reading text2date weights")?;
        if data.len() as u64 > MAX_WEIGHT_BYTES {
            return Err(Error::BadRequest(
                "text2date weights exceed the supported size".into(),
            ));
        }
        if checksum.is_some_and(|expected| format!("{:x}", Sha256::digest(&data)) != expected) {
            return Err(Error::BadRequest(
                "text2date weights checksum mismatch".into(),
            ));
        }
        Ok(Self {
            model: Arc::new(Model::load(&data)?),
            minimum_confidence,
            inference_slot: Arc::new(Semaphore::new(1)),
        })
    }

    /// Recognize the first date window using a caller-local civil anchor.
    ///
    /// # Errors
    ///
    /// Propagates errors joining the blocking inference task.
    pub async fn analyze(
        &self,
        query: String,
        today: Date,
        timezone: String,
    ) -> Result<Option<TemporalWindow>> {
        // Keep the permit inside the blocking job even if its caller disconnects.
        let permit = self
            .inference_slot
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| Error::Cancelled)?;
        let model = self.clone();
        Ok(tokio::task::spawn_blocking(move || {
            let _permit = permit;
            model.analyze_sync(&query, today, &timezone)
        })
        .await
        .context("running temporal query inference")?)
    }

    /// Recognize the first date window on the current thread.
    #[must_use]
    pub fn analyze_sync(&self, query: &str, today: Date, timezone: &str) -> Option<TemporalWindow> {
        let range = self.decoded_ranges(query, today, timezone).next()?;
        Some(TemporalWindow {
            start: range.start?.at(0, 0, 0, 0),
            end: range.end?.at(23, 59, 59, 999_999_000),
        })
    }

    /// Recognize distinct date ranges in query order on the current thread.
    #[must_use]
    pub fn ranges(&self, query: &str, today: Date, timezone: &str) -> Vec<DateRange> {
        let mut ranges = Vec::new();
        for range in self.decoded_ranges(query, today, timezone) {
            if !ranges.contains(&range) {
                ranges.push(range);
            }
        }
        ranges
    }

    fn decoded_ranges<'a>(
        &'a self,
        query: &'a str,
        today: Date,
        timezone: &'a str,
    ) -> impl Iterator<Item = DateRange> + 'a {
        chunks(query)
            .filter_map(move |chunk| self.model.code(&chunk, self.minimum_confidence))
            .flat_map(move |code| resolve_code(&code, today, timezone))
    }
}

/// Convert a meaning-code line to civil dates using the caller's date and timezone.
#[must_use]
pub fn resolve_code(code: &str, today: Date, timezone: &str) -> Vec<DateRange> {
    resolve::resolve(code, today, timezone)
}

fn default_model_path() -> Option<PathBuf> {
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|dir| PathBuf::from(dir).join(".cache")))?;
    Some(cache.join("hindsight").join(MODEL_NAME))
}

fn chunks(text: &str) -> impl Iterator<Item = Cow<'_, str>> {
    let mut short = (text.len() <= MAX_BYTES).then_some(text);
    let mut sentences = text.split_inclusive(SENTENCE_ENDS);
    let mut remaining = "";
    let mut current = String::new();
    let mut done = false;
    std::iter::from_fn(move || {
        if let Some(text) = short.take() {
            done = true;
            return Some(Cow::Borrowed(text));
        }
        while !done {
            if remaining.is_empty() {
                let Some(sentence) = sentences.next() else {
                    done = true;
                    break;
                };
                remaining = sentence.trim_start();
            }
            if remaining.len() > MAX_BYTES {
                if !current.is_empty() {
                    return Some(Cow::Owned(std::mem::take(&mut current)));
                }
                let cut = remaining.floor_char_boundary(MAX_BYTES);
                let end = remaining[..cut]
                    .rfind(' ')
                    .filter(|&position| position >= MAX_BYTES / 4)
                    .unwrap_or(cut);
                let (head, tail) = remaining.split_at(end);
                remaining = tail.trim_start();
                return Some(Cow::Borrowed(head));
            }
            let sentence = std::mem::take(&mut remaining);
            if !current.is_empty() && current.len() + 1 + sentence.len() > MAX_BYTES {
                return Some(Cow::Owned(std::mem::replace(
                    &mut current,
                    sentence.to_owned(),
                )));
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(sentence.trim());
        }
        (!current.is_empty()).then(|| Cow::Owned(std::mem::take(&mut current)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_keep_sentences_together_until_the_byte_limit() {
        let first = format!("{}.", "日".repeat(70));
        let second = format!("{}?", "本".repeat(70));
        let query = format!("{first} {second} When?");
        let mut chunks = chunks(&query);
        assert_eq!(chunks.next().unwrap(), first);
        assert_eq!(chunks.next().unwrap(), format!("{second} When?"));
        assert_eq!(chunks.next(), None);
    }
}
