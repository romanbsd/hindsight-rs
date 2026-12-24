use base64::{Engine as _, engine::general_purpose::STANDARD};
use hs_core::{Error, RequestContext, Result};
use hs_models::knowledge::{KnowledgeInput, normalized, rerank_document, rerank_query, titled};
use hs_store::knowledge::KnowledgeCandidate;

use super::{KnowledgeSearch, MemoryEngine, passages::Draft};

fn image_mime(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG") {
        "image/png"
    } else if data.starts_with(b"GIF8") {
        "image/gif"
    } else if data.starts_with(b"RIFF") {
        "image/webp"
    } else {
        "image/jpeg"
    }
}
impl MemoryEngine {
    pub(super) async fn embed_knowledge_passages(
        &self,
        drafts: &[Draft],
        title: Option<&str>,
        tags: &[String],
        ctx: &RequestContext,
    ) -> Result<Vec<Vec<f32>>> {
        if self.config.kb_embeddings_provider == "text" {
            let texts = drafts
                .iter()
                .map(|p| titled(p.passage.text.as_deref().unwrap_or_default(), title))
                .collect();
            let vectors = self.embedder.embed_documents_owned(texts).await?;
            return normalized(vectors, drafts.len(), None);
        }
        let inputs = drafts
            .iter()
            .map(|p| KnowledgeInput {
                text: p.passage.text.as_deref(),
                title,
                tags,
                media: p
                    .asset
                    .as_ref()
                    .map_or_default(|(mime, bytes)| vec![(mime.as_str(), bytes.as_slice())]),
            })
            .collect::<Vec<_>>();
        self.knowledge_models.embed(&inputs, false, ctx).await
    }
    pub(super) async fn embed_knowledge_query(
        &self,
        query: &KnowledgeSearch,
        ctx: &RequestContext,
    ) -> Result<Vec<f32>> {
        let text = query.query.as_deref().unwrap_or_default();
        if self.config.kb_embeddings_provider == "text" {
            if query.query_image.is_some() || query.query_video.is_some() {
                return Err(Error::BadRequest(
                    "Text knowledge embedding does not support media queries".into(),
                ));
            }
            return normalized(vec![self.embedder.embed_query(text).await?], 1, None)?
                .pop()
                .ok_or_else(|| Error::Upstream("Missing query embedding".into()));
        }
        let mut medium = Vec::new();
        let image = query
            .query_image
            .as_deref()
            .map(|s| decode(s, "query_image"))
            .transpose()?;
        let video = query
            .query_video
            .as_deref()
            .map(|s| decode(s, "query_video"))
            .transpose()?;
        if let Some(image) = image.as_deref() {
            medium.push((image_mime(image), image));
        }
        if let Some(video) = video.as_deref() {
            medium.push(("video/mp4", video));
        }
        let mut vectors = self
            .knowledge_models
            .embed(
                &[KnowledgeInput {
                    text: Some(text),
                    title: None,
                    tags: &[],
                    media: medium,
                }],
                true,
                ctx,
            )
            .await?;
        vectors
            .pop()
            .ok_or_else(|| Error::Upstream("Missing query embedding".into()))
    }
    #[allow(clippy::too_many_lines)] // Request projection, provider scoring and stable rank application share one bounded candidate set.
    pub(super) async fn rerank_knowledge(
        &self,
        bank: &str,
        query: &str,
        query_image: Option<&str>,
        candidates: &mut [KnowledgeCandidate],
        ctx: &RequestContext,
    ) -> Result<()> {
        let (Some(url), Some(model)) = (
            self.config.kb_reranker_url.as_deref(),
            self.config.kb_reranker_model.as_deref(),
        ) else {
            return Ok(());
        };
        if candidates.len() < 2 {
            return Ok(());
        }
        let query_picture =
            if self.config.kb_reranker_images && self.config.kb_reranker_query_images {
                if let Some(image) = query_image {
                    super::media::rerank_picture(decode(image, "query_image")?, true).await?
                } else {
                    None
                }
            } else {
                None
            };
        if query_picture.is_none() && query.trim().is_empty() {
            return Ok(());
        }
        let query = rerank_query(query, query_picture.as_deref());
        let encoding = self.config.tokenizer_encoding;
        let mut tokens = 0usize;
        let mut docs = Vec::new();
        let limit = usize::try_from(self.config.kb_reranker_max_tokens).unwrap_or(120_000);
        for candidate in candidates.iter() {
            let text = candidate.text.as_deref().unwrap_or_default();
            tokens = tokens.saturating_add(encoding.count(text));
            if tokens > limit {
                break;
            }
            if self.config.kb_reranker_images
                && matches!(candidate.media_type.as_str(), "image" | "document")
                && let Some(key) = candidate.media_key.as_deref()
                && let Some(bytes) = self.load_bank_file(bank, key, ctx).await?
                && let Some(bytes) = super::media::rerank_picture(bytes, false).await?
            {
                docs.push(rerank_document(text, Some(&bytes)));
            } else {
                docs.push(rerank_document(text, None));
            }
        }
        if docs.is_empty() {
            return Ok(());
        }
        let scores = self
            .knowledge_models
            .rerank(url, model, &query, &docs, ctx)
            .await?;
        let count = scores.len();
        let mut positions: Vec<_> = (0..count).collect();
        positions.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        let sorted: Vec<_> = positions
            .into_iter()
            .map(|i| candidates[i].clone())
            .collect();
        candidates[..count].clone_from_slice(&sorted);
        Ok(())
    }
}
fn decode(value: &str, name: &str) -> Result<Vec<u8>> {
    let raw = value
        .split_once(',')
        .filter(|(prefix, _)| prefix.starts_with("data:"))
        .map_or(value, |(_, rest)| rest);
    if raw.len() > 64 * 1024 * 1024 {
        return Err(Error::BadRequest(format!("{name} exceeds size limit")));
    }
    STANDARD
        .decode(raw)
        .map_err(|_| Error::BadRequest(format!("{name} must be base64")))
}
