use hs_core::{Error, Result, config::HindsightConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Settings {
    pub text_passage_tokens: i64,
    pub pdf_page_pixels: i64,
    pub pdf_bands: bool,
    pub image_tokens: i64,
    pub audio_window_seconds: i64,
    pub video_window_seconds: i64,
    pub media_overlap_seconds: i64,
    pub max_media_seconds: i64,
    pub max_pdf_pages: i64,
    pub disabled_media_types: Vec<String>,
}
const FIELDS: [&str; 10] = [
    "text_passage_tokens",
    "pdf_page_pixels",
    "pdf_bands",
    "image_tokens",
    "audio_window_seconds",
    "video_window_seconds",
    "media_overlap_seconds",
    "max_media_seconds",
    "max_pdf_pages",
    "disabled_media_types",
];
impl Settings {
    fn server(c: &HindsightConfig) -> Self {
        Self {
            text_passage_tokens: c.kb_text_passage_tokens,
            pdf_page_pixels: c.kb_pdf_page_pixels,
            pdf_bands: c.kb_pdf_bands,
            image_tokens: c.kb_image_tokens,
            audio_window_seconds: c.kb_audio_window_seconds,
            video_window_seconds: c.kb_video_window_seconds,
            media_overlap_seconds: c.kb_media_overlap_seconds,
            max_media_seconds: c.kb_max_media_seconds,
            max_pdf_pages: c.kb_max_pdf_pages,
            disabled_media_types: c.kb_disabled_media_types.clone(),
        }
    }
    pub(super) fn resolve(
        c: &HindsightConfig,
        stored: &Value,
    ) -> Result<(Self, Map<String, Value>)> {
        let server = Self::server(c);
        let mut data = serde_json::to_value(&server).map_err(anyhow::Error::from)?;
        let mut overrides = Map::new();
        for field in FIELDS {
            if let Some(value) = stored.get(format!("kb_{field}"))
                && !value.is_null()
            {
                overrides.insert(field.into(), value.clone());
                data[field] = value.clone();
            }
        }
        let mut resolved: Self = serde_json::from_value(data)
            .map_err(|error| Error::BadRequest(format!("Invalid knowledge settings: {error}")))?;
        resolved.max_media_seconds = resolved.max_media_seconds.min(server.max_media_seconds);
        resolved.max_pdf_pages = resolved.max_pdf_pages.min(server.max_pdf_pages);
        resolved
            .disabled_media_types
            .extend(server.disabled_media_types);
        resolved.disabled_media_types.sort();
        resolved.disabled_media_types.dedup();
        resolved.validate()?;
        Ok((resolved, overrides))
    }
    fn validate(&self) -> Result<()> {
        for (name, value, min, max) in [
            ("text_passage_tokens", self.text_passage_tokens, 16, 8192),
            ("pdf_page_pixels", self.pdf_page_pixels, 256, 8192),
            ("image_tokens", self.image_tokens, 70, 1120),
            ("audio_window_seconds", self.audio_window_seconds, 1, 3600),
            ("video_window_seconds", self.video_window_seconds, 1, 3600),
            ("media_overlap_seconds", self.media_overlap_seconds, 0, 3599),
            ("max_media_seconds", self.max_media_seconds, 1, i64::MAX),
            ("max_pdf_pages", self.max_pdf_pages, 1, i64::MAX),
        ] {
            if !(min..=max).contains(&value) {
                return Err(Error::BadRequest(format!(
                    "{name}: must be between {min} and {max}"
                )));
            }
        }
        if self.media_overlap_seconds > self.audio_window_seconds.min(self.video_window_seconds) / 2
        {
            return Err(Error::BadRequest(
                "media_overlap_seconds may be at most half the audio and video windows".into(),
            ));
        }
        if self.disabled_media_types.iter().any(|value| {
            !matches!(
                value.as_str(),
                "document" | "image" | "audio" | "video" | "text"
            )
        }) {
            return Err(Error::BadRequest("Unknown disabled media type".into()));
        }
        Ok(())
    }
    pub(super) fn apply_to(&self, c: &mut HindsightConfig) {
        c.kb_text_passage_tokens = self.text_passage_tokens;
        c.kb_pdf_page_pixels = self.pdf_page_pixels;
        c.kb_pdf_bands = self.pdf_bands;
        c.kb_image_tokens = self.image_tokens;
        c.kb_audio_window_seconds = self.audio_window_seconds;
        c.kb_video_window_seconds = self.video_window_seconds;
        c.kb_media_overlap_seconds = self.media_overlap_seconds;
        c.kb_max_media_seconds = self.max_media_seconds;
        c.kb_max_pdf_pages = self.max_pdf_pages;
        c.kb_disabled_media_types
            .clone_from(&self.disabled_media_types);
    }
}

pub(super) fn apply_updates(
    config: &HindsightConfig,
    stored: &mut Value,
    updates: &Value,
) -> Result<()> {
    if updates.is_null() {
        for field in FIELDS {
            if let Some(map) = stored.as_object_mut() {
                map.remove(&format!("kb_{field}"));
            }
        }
        return Ok(());
    }
    let fields = updates
        .as_object()
        .ok_or_else(|| Error::BadRequest("Knowledge overrides must be an object".into()))?;
    for (field, value) in fields {
        if !FIELDS.contains(&field.as_str()) {
            return Err(Error::BadRequest(format!(
                "not per-bank knowledge settings: {field}"
            )));
        }
        let key = format!("kb_{field}");
        if value.is_null() {
            if let Some(map) = stored.as_object_mut() {
                map.remove(&key);
            }
        } else {
            if matches!(field.as_str(), "max_pdf_pages" | "max_media_seconds") {
                let limit = if field == "max_pdf_pages" {
                    config.kb_max_pdf_pages
                } else {
                    config.kb_max_media_seconds
                };
                if value.as_i64().is_some_and(|v| v > limit) {
                    return Err(Error::BadRequest(format!(
                        "{field}: may not exceed the server's limit of {limit}"
                    )));
                }
            }
            stored[key] = if field == "disabled_media_types" {
                let mut media: Vec<String> = serde_json::from_value(value.clone())
                    .map_err(|e| Error::BadRequest(e.to_string()))?;
                media.sort();
                media.dedup();
                json!(media)
            } else {
                value.clone()
            };
        }
    }
    Settings::resolve(config, stored)?;
    Ok(())
}
