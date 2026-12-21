use base64::{Engine as _, engine::general_purpose::STANDARD};
use hs_core::{Error, RequestContext, Result};
use hs_store::knowledge::KnowledgeCandidate;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{KnowledgeSearch, MemoryEngine, passages::Draft};

#[derive(Clone)]
struct Input<'a> {
    text: Option<&'a str>,
    title: Option<&'a str>,
    tags: &'a [String],
    media: Vec<(&'a str, &'a [u8])>,
}
fn titled(text: &str, title: Option<&str>) -> String {
    title.map_or_else(|| text.to_owned(), |title| format!("{title}\n\n{text}"))
}
fn template(text: &str, title: Option<&str>) -> String {
    format!("title: {} | text: {text}", title.unwrap_or("none"))
}
fn caption(input: &Input<'_>) -> String {
    let parts = input
        .title
        .into_iter()
        .map(str::to_owned)
        .chain((!input.tags.is_empty()).then(|| input.tags.join(", ")))
        .collect::<Vec<_>>();
    parts.join(" | ")
}
fn data_url(mime: &str, data: &[u8]) -> String {
    format!("data:{mime};base64,{}", STANDARD.encode(data))
}
fn media_url(mime: &str) -> &'static str {
    if mime.starts_with("audio/") {
        "audio_url"
    } else if mime.starts_with("video/") {
        "video_url"
    } else {
        "image_url"
    }
}
fn modality(mime: &str) -> &str {
    mime.split('/').next().unwrap_or("image")
}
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
#[allow(clippy::cast_possible_truncation)] // The provider vector is represented by f32; normalized finite values are bounded by one.
fn normalized(
    vectors: Vec<Vec<f32>>,
    expected: usize,
    dimensions: Option<i64>,
) -> Result<Vec<Vec<f32>>> {
    if vectors.len() != expected {
        return Err(Error::Upstream(
            "Incorrect number of knowledge embeddings".into(),
        ));
    }
    let width = vectors.first().map_or(0, Vec::len);
    if width == 0 || dimensions.is_some_and(|d| usize::try_from(d).ok() != Some(width)) {
        return Err(Error::Upstream(
            "Invalid knowledge embedding dimensions".into(),
        ));
    }
    vectors
        .into_iter()
        .map(|mut v| {
            if v.len() != width || v.iter().any(|x| !x.is_finite()) {
                return Err(Error::Upstream("Invalid knowledge embedding vector".into()));
            }
            let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x = (f64::from(*x) / norm) as f32;
                }
            }
            Ok(v)
        })
        .collect()
}
#[derive(Deserialize)]
struct IndexedVector {
    index: usize,
    embedding: Vec<f32>,
}
#[derive(Deserialize)]
struct IndexedVectors {
    data: Vec<IndexedVector>,
}
fn indexed(value: Value) -> Result<Vec<Vec<f32>>> {
    let mut decoded: IndexedVectors = serde_json::from_value(value)
        .map_err(|e| Error::Upstream(format!("Invalid knowledge embedding response: {e}")))?;
    decoded.data.sort_by_key(|row| row.index);
    if decoded
        .data
        .iter()
        .enumerate()
        .any(|(i, row)| row.index != i)
    {
        return Err(Error::Upstream(
            "Invalid knowledge embedding indices".into(),
        ));
    }
    Ok(decoded.data.into_iter().map(|row| row.embedding).collect())
}
impl MemoryEngine {
    async fn knowledge_http(&self) -> Result<&reqwest::Client> {
        self.knowledge_client
            .get_or_try_init(|| async {
                reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(120))
                    .connect_timeout(std::time::Duration::from_secs(15))
                    .build()
                    .map_err(|_| {
                        Error::Upstream("Could not initialize knowledge HTTP client".into())
                    })
            })
            .await
    }
    async fn knowledge_post(
        &self,
        url: &str,
        key: Option<&str>,
        body: Value,
        gemini: bool,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let _permit = tokio::select! {()=ctx.cancel.cancelled()=>return Err(Error::Cancelled),permit=self.knowledge_slots.acquire()=>permit.map_err(|_|Error::Cancelled)?};
        let mut req = self.knowledge_http().await?.post(url).json(&body);
        if let Some(key) = key.filter(|k| !k.is_empty()) {
            req = if gemini {
                req.header("x-goog-api-key", key)
            } else {
                req.bearer_auth(key)
            };
        }
        let response = tokio::select! {()=ctx.cancel.cancelled()=>return Err(Error::Cancelled),result=req.send()=>result.map_err(|_|Error::Upstream("Knowledge provider request failed".into()))?};
        let status = response.status();
        if !status.is_success() {
            return Err(Error::Upstream(format!(
                "Knowledge provider returned HTTP {status}"
            )));
        }
        if response
            .content_length()
            .is_some_and(|n| n > 64 * 1024 * 1024)
        {
            return Err(Error::Upstream(
                "Knowledge provider response too large".into(),
            ));
        }
        let mut response = response;
        let mut data = Vec::new();
        loop {
            let chunk = tokio::select! {()=ctx.cancel.cancelled()=>return Err(Error::Cancelled),result=response.chunk()=>result.map_err(|_|Error::Upstream("Knowledge provider response failed".into()))?};
            let Some(chunk) = chunk else {
                break;
            };
            if chunk.len() > 64 * 1024 * 1024usize - data.len() {
                return Err(Error::Upstream(
                    "Knowledge provider response too large".into(),
                ));
            }
            data.extend_from_slice(&chunk);
        }
        serde_json::from_slice(&data)
            .map_err(|_| Error::Upstream("Invalid knowledge provider JSON".into()))
    }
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
            .map(|p| Input {
                text: p.passage.text.as_deref(),
                title,
                tags,
                media: p
                    .asset
                    .as_ref()
                    .map_or_default(|(mime, bytes)| vec![(mime.as_str(), bytes.as_slice())]),
            })
            .collect::<Vec<_>>();
        self.embed_remote(&inputs, false, ctx).await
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
            .embed_remote(
                &[Input {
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
    #[allow(clippy::too_many_lines)] // Each provider wire contract has a distinct explicit payload and decoder.
    async fn embed_remote(
        &self,
        inputs: &[Input<'_>],
        query: bool,
        ctx: &RequestContext,
    ) -> Result<Vec<Vec<f32>>> {
        let config = &self.config;
        let provider = config.kb_embeddings_provider.as_str();
        let key = config.kb_embeddings_api_key.as_deref();
        let dimensions = config.kb_embeddings_dimensions;
        let default_model=match provider{
            "gemini"=>"gemini-embedding-2","voyage"=>"voyage-multimodal-3.5","cohere"=>"embed-v4.0",
            "openai"=>"","local"=>return Err(Error::BadRequest("The local multimodal knowledge model is unavailable; configure text, openai, gemini, voyage or cohere".into())),
            _=>return Err(Error::BadRequest(format!("Unsupported knowledge embedding provider '{provider}'"))),
        };
        let model = config
            .kb_embeddings_model
            .as_deref()
            .unwrap_or(default_model);
        if model.is_empty() {
            return Err(Error::BadRequest(
                "KB_EMBEDDINGS_MODEL must be configured".into(),
            ));
        }
        for input in inputs {
            for (mime, _) in &input.media {
                let kind = modality(mime);
                let supported = match provider {
                    "cohere" => kind == "image",
                    "voyage" => matches!(kind, "image" | "video"),
                    "gemini" => true,
                    _ => config
                        .kb_embeddings_modalities
                        .as_ref()
                        .is_some_and(|items| items.iter().any(|m| m == kind)),
                };
                if !supported {
                    return Err(Error::BadRequest(format!("{model} does not embed {kind}")));
                }
            }
        }
        let mut trace = hs_core::telemetry::ModelCall::start(
            if query {
                "embedding_query"
            } else {
                "embedding_document"
            },
            provider,
            model,
            Some(inputs.len()),
        );
        trace.capture_input(|limit| {
            let mut remaining = limit.saturating_add(1);
            let texts = inputs
                .iter()
                .map(|input| {
                    let text = input.text.unwrap_or_default();
                    let end = text
                        .char_indices()
                        .nth(remaining)
                        .map_or(text.len(), |(end, _)| end);
                    remaining = remaining.saturating_sub(text[..end].chars().count());
                    &text[..end]
                })
                .collect::<Vec<_>>();
            json!({"texts":texts})
        });
        let mut usage = hs_core::telemetry::ModelUsage::default();
        let result=async {
        let vectors = match provider {
            "gemini" => {
                let url = format!(
                    "{}/models/{model}:batchEmbedContents",
                    config
                        .kb_embeddings_base_url
                        .as_deref()
                        .unwrap_or("https://generativelanguage.googleapis.com/v1beta")
                        .trim_end_matches('/')
                );
                let requests:Vec<_>=inputs.iter().map(|input|{
                    let mut parts=Vec::new();
                    if let Some(text)=input.text.filter(|t|!t.is_empty()){
                        parts.push(json!({"text":if query{format!("task: search result | query: {text}")}else{template(text,input.title)}}));
                    }
                    for(mime,data) in &input.media{parts.push(json!({"inlineData":{"mimeType":mime,"data":STANDARD.encode(data)}}));}
                    let mut req=json!({"model":format!("models/{model}"),"content":{"parts":parts}});
                    if let Some(d)=dimensions{req["outputDimensionality"]=json!(d);}
                    req
                }).collect();
                let payload = self
                    .knowledge_post(&url, key, json!({"requests":requests}), true, ctx)
                    .await?;
                usage.merge(knowledge_usage(&payload));
                let rows = payload["embeddings"]
                    .as_array()
                    .ok_or_else(|| Error::Upstream("Missing Gemini embeddings".into()))?;
                rows.iter()
                    .map(|row| {
                        serde_json::from_value(row["values"].clone())
                            .map_err(|_| Error::Upstream("Invalid Gemini vector".into()))
                    })
                    .collect::<Result<Vec<Vec<f32>>>>()?
            }
            "cohere" | "voyage" => {
                let cohere = provider == "cohere";
                let default = if cohere {
                    "https://api.cohere.com/v2"
                } else {
                    "https://api.voyageai.com/v1"
                };
                let endpoint = if cohere {
                    "embed"
                } else {
                    "multimodalembeddings"
                };
                let url = format!(
                    "{}/{endpoint}",
                    config
                        .kb_embeddings_base_url
                        .as_deref()
                        .unwrap_or(default)
                        .trim_end_matches('/')
                );
                let items:Vec<_>=inputs.iter().map(|input|{
                    let mut content=Vec::new();
                    let text=if query{input.text.unwrap_or_default().to_owned()}else if input.media.is_empty(){titled(input.text.unwrap_or_default(),input.title)}else{caption(input)}; if !text.is_empty(){content.push(json!({"type":"text","text":text}));}
                    for(mime,data) in &input.media{
                        if cohere{content.push(json!({"type":"image_url","image_url":{"url":data_url(mime,data)}}));}else{
                            let kind=if mime.starts_with("video/"){"video_base64"}else{"image_base64"};
                            content.push(json!({"type":kind,kind:data_url(mime,data)}));
                        }
                    }
                    json!({"content":content})
                }).collect();
                let input_type = match (cohere, query) {
                    (true, true) => "search_query",
                    (true, false) => "search_document",
                    (false, true) => "query",
                    (false, false) => "document",
                };
                let mut body = json!({"model":model,"input_type":input_type,"inputs":items});
                if cohere {
                    body["embedding_types"] = json!(["float"]);
                }
                if let Some(d) = dimensions {
                    body["output_dimension"] = json!(d);
                }
                let payload = self.knowledge_post(&url, key, body, false, ctx).await?;
                usage.merge(knowledge_usage(&payload));
                if cohere {
                    serde_json::from_value(payload["embeddings"]["float"].clone())
                        .map_err(|_| Error::Upstream("Invalid Cohere vectors".into()))?
                } else {
                    indexed(payload)?
                }
            }
            _ => {
                let base = config.kb_embeddings_base_url.as_deref().ok_or_else(|| {
                    Error::BadRequest("KB_EMBEDDINGS_BASE_URL must be configured".into())
                })?;
                let url = format!("{}/embeddings", base.trim_end_matches('/'));
                let mut vectors = Vec::new();
                if inputs.iter().all(|input| input.media.is_empty()) {
                    let texts: Vec<String> = inputs
                        .iter()
                        .map(|i| {
                            if query {
                                format!(
                                    "task: search result | query: {}",
                                    i.text.unwrap_or_default()
                                )
                            } else {
                                template(i.text.unwrap_or_default(), i.title)
                            }
                        })
                        .collect();
                    let mut body = json!({"model":model,"input":texts});
                    if let Some(d) = dimensions {
                        body["dimensions"] = json!(d);
                    }
                    let payload=self.knowledge_post(&url,key,body,false,ctx).await?;
                    usage.merge(knowledge_usage(&payload));
                    vectors=indexed(payload)?;
                } else {
                    for input in inputs {
                        let mut content = Vec::new();
                        let text = if query {
                            input.text.unwrap_or_default().to_owned()
                        } else {
                            caption(input)
                        };
                        if !text.is_empty() {
                            content.push(json!({"type":"text","text":text}));
                        }
                        for (mime, data) in &input.media {
                            let kind = media_url(mime);
                            content.push(json!({"type":kind,kind:{"url":data_url(mime,data)}}));
                        }
                        let mut body = if input.media.is_empty() {
                            json!({"model":model,"input":[input.text.unwrap_or_default()]})
                        } else {
                            json!({"model":model,"messages":[{"role":"user","content":content}]})
                        };
                        if let Some(d) = dimensions {
                            body["dimensions"] = json!(d);
                        }
                        let payload=self.knowledge_post(&url,key,body,false,ctx).await?;
                        usage.merge(knowledge_usage(&payload));
                        let result=indexed(payload)?;
                        if result.len() != 1 {
                            return Err(Error::Upstream(
                                "Invalid number of media embeddings".into(),
                            ));
                        }
                        vectors.extend(result);
                    }
                }
                vectors
            }
        };
        normalized(vectors, inputs.len(), dimensions)
        }.await;
        trace.finish(result.is_ok(), usage, |_| json!({"count":inputs.len()}));
        result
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
        let query = if let Some(image) = query_picture {
            let mut value = json!({"type":"image","b64":STANDARD.encode(image)});
            if !query.trim().is_empty() {
                value["text"] = json!(query);
            }
            value
        } else {
            if query.trim().is_empty() {
                return Ok(());
            }
            json!(query)
        };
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
                docs.push(json!({"type":"image","text":text,"b64":STANDARD.encode(bytes)}));
            } else {
                docs.push(json!(text));
            }
        }
        if docs.is_empty() {
            return Ok(());
        }
        let count = docs.len();
        let mut trace =
            hs_core::telemetry::ModelCall::start("rerank", "knowledge", model, Some(count));
        trace.capture_input(|limit| {
            let mut remaining = limit.saturating_add(1);
            let mut prefix = |value: &str| {
                let end = value
                    .char_indices()
                    .nth(remaining)
                    .map_or(value.len(), |(end, _)| end);
                remaining = remaining.saturating_sub(value[..end].chars().count());
                value[..end].to_owned()
            };
            let q = prefix(
                query
                    .as_str()
                    .or_else(|| query["text"].as_str())
                    .unwrap_or_default(),
            );
            let documents = docs
                .iter()
                .map(|doc| {
                    prefix(
                        doc.as_str()
                            .or_else(|| doc["text"].as_str())
                            .unwrap_or_default(),
                    )
                })
                .collect::<Vec<_>>();
            json!({"queries":[q],"documents":documents})
        });
        let response = self
            .knowledge_post(
                url,
                self.config.kb_reranker_api_key.as_deref(),
                json!({"model":model,"query":query,"documents":docs,"top_n":count}),
                false,
                ctx,
            )
            .await?;
        let results = response["results"]
            .as_array()
            .ok_or_else(|| Error::Upstream("Missing reranking scores".into()))?;
        let mut scores = vec![f64::NEG_INFINITY; count];
        for row in results {
            if let Some(index) = row["index"]
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                && let Some(score) = row["relevance_score"].as_f64()
                && let Some(target) = scores.get_mut(index)
            {
                *target = score;
            }
        }
        trace.finish(
            true,
            knowledge_usage(&response),
            |_| json!({"scores":scores}),
        );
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
fn knowledge_usage(value: &Value) -> hs_core::telemetry::ModelUsage {
    hs_core::telemetry::ModelUsage {
        input: value
            .pointer("/usage/prompt_tokens")
            .or_else(|| value.pointer("/usage/total_tokens"))
            .or_else(|| value.pointer("/meta/billed_units/input_tokens"))
            .and_then(Value::as_u64),
        total: value.pointer("/usage/total_tokens").and_then(Value::as_u64),
        ..Default::default()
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
