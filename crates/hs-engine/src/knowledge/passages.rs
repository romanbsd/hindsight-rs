use super::Settings;
use hs_core::{Error, Result, tokens::Encoding};
use hs_store::knowledge::{KnowledgePassage, KnowledgeSource};

#[derive(Clone, Debug)]
pub(super) struct Draft {
    pub passage: KnowledgePassage,
    pub modality: String,
    pub tokens: usize,
    pub asset: Option<(String, Vec<u8>)>,
    pub bands: Vec<Vec<u8>>,
}
pub(super) fn content_type(mime: &str, filename: &str) -> String {
    let mime = mime
        .split(';')
        .next()
        .unwrap_or(mime)
        .trim()
        .to_ascii_lowercase();
    if mime.is_empty() || mime == "application/octet-stream" {
        mime_guess::from_path(filename)
            .first_raw()
            .unwrap_or("application/octet-stream")
            .to_owned()
    } else {
        mime
    }
}
pub(super) fn media_type(mime: &str) -> &'static str {
    if mime.starts_with("image/") {
        "image"
    } else if mime.starts_with("audio/") {
        "audio"
    } else if mime.starts_with("video/") {
        "video"
    } else if mime.starts_with("text/") || matches!(mime, "application/json" | "application/xml") {
        "text"
    } else {
        "document"
    }
}
pub(super) fn keyword_terms(query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for word in query.split(|c: char| !c.is_alphanumeric()) {
        let word = word.to_lowercase();
        if word.len() < 2
            || matches!(
                word.as_str(),
                "the"
                    | "and"
                    | "are"
                    | "how"
                    | "what"
                    | "when"
                    | "where"
                    | "why"
                    | "was"
                    | "were"
                    | "with"
                    | "from"
                    | "for"
                    | "this"
                    | "that"
                    | "you"
                    | "your"
                    | "can"
                    | "does"
                    | "have"
                    | "has"
                    | "is"
                    | "it"
                    | "to"
                    | "of"
                    | "on"
                    | "in"
                    | "do"
                    | "an"
                    | "as"
            )
        {
            continue;
        }
        if !terms.contains(&word) {
            terms.push(word);
        }
        if terms.len() >= 32 {
            break;
        }
    }
    terms
}
fn draft(
    text: Option<String>,
    page: Option<i32>,
    index: i32,
    kind: &str,
    encoding: Encoding,
) -> Draft {
    let tokens = text.as_deref().map_or(0, |s| encoding.count(s));
    Draft {
        passage: KnowledgePassage {
            index,
            text,
            page,
            start_ms: None,
            end_ms: None,
            media_key: None,
        },
        modality: kind.into(),
        tokens,
        asset: None,
        bands: Vec::new(),
    }
}
/// Structural Markdown headings start a new searchable passage. Other paragraphs are joined
/// while fitting the configured token bound without losing UTF-8 boundaries.
fn split_text(text: &str, limit: usize, encoding: Encoding) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    for section in text.split("\n\n") {
        let mut section = section.trim();
        if section.is_empty() {
            continue;
        }
        if section.starts_with('#') && !current.is_empty() {
            result.push(std::mem::take(&mut current));
        }
        while !section.is_empty() {
            if current.is_empty() {
                let cut = encoding.truncate(section, limit);
                if cut.is_empty() {
                    break;
                }
                current.push_str(cut);
                section = section[cut.len()..].trim_start();
                if !section.is_empty() {
                    result.push(std::mem::take(&mut current));
                }
            } else {
                let joined = format!("{current}\n\n{section}");
                if encoding.count_at_most(&joined, limit).is_some() {
                    current = joined;
                    break;
                }
                result.push(std::mem::take(&mut current));
            }
        }
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

pub(super) fn split(
    source: &KnowledgeSource,
    data: &[u8],
    settings: &Settings,
    encoding: Encoding,
) -> Result<Vec<Draft>> {
    let limit = usize::try_from(settings.text_passage_tokens).map_err(anyhow::Error::from)?;
    if source.content_type == "application/pdf" {
        let doc = lopdf::Document::load_mem_with_options(
            data,
            lopdf::LoadOptions::with_max_decompressed_size(64 * 1024 * 1024),
        )
        .map_err(|e| Error::BadRequest(format!("PDF conversion failed: {e}")))?;
        let pages = doc.get_pages();
        if pages.len() > usize::try_from(settings.max_pdf_pages).map_err(anyhow::Error::from)? {
            return Err(Error::BadRequest("PDF has too many pages".into()));
        }
        let mut total = 0usize;
        let mut result = Vec::new();
        for page in pages.keys() {
            let text = doc
                .extract_text_with_limit(&[*page], 64 * 1024 * 1024)
                .map_err(|e| Error::BadRequest(format!("PDF conversion failed: {e}")))?;
            total = total.saturating_add(text.len());
            if total > 64 * 1024 * 1024 {
                return Err(Error::BadRequest("PDF text exceeds maximum size".into()));
            }
            let text = text.replace('\0', "").trim().to_owned();
            if !text.is_empty() {
                result.push(draft(
                    Some(text),
                    Some(i32::try_from(*page).map_err(anyhow::Error::from)?),
                    i32::try_from(result.len()).map_err(anyhow::Error::from)?,
                    "text",
                    encoding,
                ));
            }
        }
        return Ok(result);
    }
    if matches!(source.media_type.as_str(), "image" | "audio" | "video") {
        return Err(Error::BadRequest(
            "A multimodal embedding provider is required for this media type".into(),
        ));
    }
    let text = crate::files::parsers::local_document(data, &source.content_type)?.replace('\0', "");
    let parts = split_text(&text, limit, encoding);
    parts
        .into_iter()
        .enumerate()
        .map(|(index, text)| {
            Ok(draft(
                Some(text),
                None,
                i32::try_from(index).map_err(anyhow::Error::from)?,
                "text",
                encoding,
            ))
        })
        .collect()
}

pub(super) fn split_for_vectors(text: &str, limit: usize, encoding: Encoding) -> Vec<String> {
    split_text(text, limit, encoding)
}
pub(super) fn sentences(text: &str, encoding: Encoding) -> Vec<String> {
    let mut result = Vec::new();
    for part in text.split_inclusive(['.', '!', '?', '\n']) {
        let part = part.trim();
        if !part.is_empty() {
            result.extend(split_text(part, 128, encoding));
        }
    }
    result
}
pub(super) fn text_drafts(texts: &[String], encoding: Encoding) -> Vec<Draft> {
    texts
        .iter()
        .map(|text| draft(Some(text.clone()), None, 0, "text", encoding))
        .collect()
}
pub(super) fn band_draft(bytes: Vec<u8>) -> Draft {
    let mut d = draft(None, None, 0, "image", Encoding::default());
    d.asset = Some(("image/png".into(), bytes));
    d
}

pub(super) fn title(source: &KnowledgeSource, drafts: &[Draft]) -> Option<String> {
    if source.filename != format!("{}.md", source.document_id) {
        let stem = std::path::Path::new(&source.filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if stem
            .split(|c: char| !c.is_alphabetic())
            .any(|word| word.len() >= 3)
        {
            return Some(stem.replace(['_', '-'], " "));
        }
    }
    if source.media_type == "text" {
        drafts
            .first()?
            .passage
            .text
            .as_deref()
            .map(|text| {
                text.split_whitespace()
                    .take(40)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .filter(|s| !s.is_empty())
    } else {
        None
    }
}
pub(super) fn text_windows(drafts: &[Draft]) -> Vec<(std::ops::Range<usize>, String)> {
    let (mut groups, mut start, mut tokens) = (Vec::new(), 0, 0usize);
    let close = |groups: &mut Vec<_>, start, end| {
        if end > start + 1 {
            groups.push((
                start..end,
                drafts[start..end]
                    .iter()
                    .filter_map(|d| d.passage.text.as_deref())
                    .collect::<Vec<_>>()
                    .join("\n\n"),
            ));
        }
    };
    for (index, draft) in drafts.iter().enumerate() {
        if index > start && tokens.saturating_add(draft.tokens) > 2048 {
            close(&mut groups, start, index);
            start = index;
            tokens = 0;
        }
        tokens = tokens.saturating_add(draft.tokens);
    }
    close(&mut groups, start, drafts.len());
    groups
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn headings_and_utf8_boundaries() {
        let e = Encoding::default();
        let text = "# Step 1\n\nFirst\n\n# Step 2\n\nSecond";
        assert_eq!(
            split_text(text, 32, e),
            ["# Step 1\n\nFirst", "# Step 2\n\nSecond"]
        );
        let input = "こんにちは世界 ".repeat(30);
        let pieces = split_text(&input, 16, e);
        assert!(pieces.len() > 1 && pieces.iter().all(|p| e.count(p) <= 16));
        assert_eq!(
            keyword_terms("the valve GAUGE and valve"),
            ["valve", "gauge"]
        );
    }
}
