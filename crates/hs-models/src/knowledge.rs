//! Knowledge-bank embedding and reranking provider requests (D-108).
use std::sync::Arc;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use hs_core::{Error, RequestContext, Result, config::HindsightConfig};
use serde_json::{Value, json};
use tokio::sync::{OnceCell, Semaphore};

use crate::{
    embed::{check_vectors, decode_indexed_vectors, normalize_vector},
    http::ModelHttp,
};

/// One passage or query for a remote knowledge embedder.
pub struct KnowledgeInput<'a> {
    pub text: Option<&'a str>,
    pub title: Option<&'a str>,
    pub tags: &'a [String],
    /// MIME type and content of each medium.
    pub media: Vec<(&'a str, &'a [u8])>,
}

/// Remote knowledge providers sharing one in-flight request limit.
pub struct KnowledgeModels {
    config: Arc<HindsightConfig>,
    embedding_client: OnceCell<ModelHttp>,
    reranker_client: OnceCell<ModelHttp>,
    slots: Semaphore,
}

/// Prefix text with its document title.
#[must_use]
pub fn titled(text: &str, title: Option<&str>) -> String {
    title.map_or_else(|| text.to_owned(), |title| format!("{title}\n\n{text}"))
}
fn template(text: &str, title: Option<&str>) -> String {
    format!("title: {} | text: {text}", title.unwrap_or("none"))
}
fn caption(input: &KnowledgeInput<'_>) -> String {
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
/// Check vector count and dimensions, then scale each vector to unit length.
///
/// # Errors
/// Returns an upstream error for missing, uneven or invalid vectors.
pub fn normalized(
    mut vectors: Vec<Vec<f32>>,
    expected: usize,
    dimensions: Option<i64>,
) -> Result<Vec<Vec<f32>>> {
    let width = dimensions.map_or_else(
        || vectors.first().map_or(0, Vec::len),
        |d| usize::try_from(d).unwrap_or_default(),
    );
    if width == 0 {
        return Err(Error::Upstream(
            "Invalid knowledge embedding dimensions".into(),
        ));
    }
    check_vectors(&vectors, expected, width)?;
    for vector in &mut vectors {
        normalize_vector(vector);
    }
    Ok(vectors)
}

/// Reranker query, with an optional picture.
#[must_use]
pub fn rerank_query(text: &str, image: Option<&[u8]>) -> Value {
    let Some(image) = image else {
        return json!(text);
    };
    let mut value = json!({"type":"image","b64":STANDARD.encode(image)});
    if !text.trim().is_empty() {
        value["text"] = json!(text);
    }
    value
}

/// Reranker document, with an optional picture.
#[must_use]
pub fn rerank_document(text: &str, image: Option<&[u8]>) -> Value {
    image.map_or_else(
        || json!(text),
        |image| json!({"type":"image","text":text,"b64":STANDARD.encode(image)}),
    )
}

#[derive(Clone, Copy)]
enum Endpoint {
    Embedding,
    Rerank,
}

impl KnowledgeModels {
    /// Clients open on first use; `slots` bounds embedding and reranking requests together.
    #[must_use]
    pub fn new(config: Arc<HindsightConfig>, slots: Semaphore) -> Self {
        Self {
            config,
            embedding_client: OnceCell::new(),
            reranker_client: OnceCell::new(),
            slots,
        }
    }

    // D-108: use the same bounded model transport as the memory providers.
    async fn post(
        &self,
        endpoint: Endpoint,
        url: &str,
        body: Value,
        ctx: &RequestContext,
    ) -> Result<Value> {
        use std::time::Duration;
        let config = &self.config;
        let (cell, provider, key, retries, gemini) = match endpoint {
            Endpoint::Embedding => (
                &self.embedding_client,
                "knowledge embedding",
                config.kb_embeddings_api_key.as_deref(),
                config.embeddings_max_retries,
                config.kb_embeddings_provider == "gemini",
            ),
            Endpoint::Rerank => (
                &self.reranker_client,
                "knowledge reranker",
                config.kb_reranker_api_key.as_deref(),
                config.reranker_max_retries,
                false,
            ),
        };
        let client = cell
            .get_or_try_init(|| async {
                let client = ModelHttp::new(
                    provider,
                    url,
                    120.0,
                    config.kb_embeddings_max_in_flight,
                    retries,
                )?;
                if gemini {
                    client.with_key(
                        reqwest::header::HeaderName::from_static("x-goog-api-key"),
                        "",
                        key,
                    )
                } else {
                    client.with_bearer(key)
                }
            })
            .await?;
        let _permit = tokio::select! {
            () = ctx.cancel.cancelled() => return Err(Error::Cancelled),
            permit = self.slots.acquire() => permit.map_err(|_| Error::Cancelled)?,
        };
        let path = if url.ends_with('/') { "/" } else { "" };
        let result = tokio::select! {
            () = ctx.cancel.cancelled() => return Err(Error::Cancelled),
            result = tokio::time::timeout(Duration::from_secs(120), client.post_json(path, &body)) => {
                result.map_err(|_| Error::Upstream("Knowledge provider request timed out".into()))?
            },
        };
        // Upstream credential or input rejection belongs to the configured service.
        result.map_err(|error| match error {
            Error::Rejected { status, .. } => {
                Error::Upstream(format!("Knowledge provider returned HTTP {status}"))
            }
            error => error,
        })
    }
    /// Embed inputs through the configured remote provider, in input order.
    ///
    /// # Errors
    /// Rejects unsupported configuration or media, cancellation and provider failures.
    #[allow(clippy::too_many_lines)] // Each provider wire contract has a distinct explicit payload and decoder.
    pub async fn embed(
        &self,
        inputs: &[KnowledgeInput<'_>],
        query: bool,
        ctx: &RequestContext,
    ) -> Result<Vec<Vec<f32>>> {
        let config = &self.config;
        let provider = config.kb_embeddings_provider.as_str();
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
                    .post(Endpoint::Embedding, &url, json!({"requests":requests}), ctx)
                    .await?;
                usage.merge(usage_of(&payload));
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
                let payload = self.post(Endpoint::Embedding, &url, body, ctx).await?;
                usage.merge(usage_of(&payload));
                if cohere {
                    serde_json::from_value(payload["embeddings"]["float"].clone())
                        .map_err(|_| Error::Upstream("Invalid Cohere vectors".into()))?
                } else {
                    decode_indexed_vectors(payload)?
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
                    let payload=self.post(Endpoint::Embedding,&url,body,ctx).await?;
                    usage.merge(usage_of(&payload));
                    vectors=decode_indexed_vectors(payload)?;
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
                        let payload=self.post(Endpoint::Embedding,&url,body,ctx).await?;
                        usage.merge(usage_of(&payload));
                        let result=decode_indexed_vectors(payload)?;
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
    /// Score documents against a query, in document order. An unscored document gets negative
    /// infinity.
    ///
    /// # Errors
    /// Returns cancellation, provider failures or a response without results.
    pub async fn rerank(
        &self,
        url: &str,
        model: &str,
        query: &Value,
        docs: &[Value],
        ctx: &RequestContext,
    ) -> Result<Vec<f64>> {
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
            .post(
                Endpoint::Rerank,
                url,
                json!({"model":model,"query":query,"documents":docs,"top_n":count}),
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
        trace.finish(true, usage_of(&response), |_| json!({"scores":scores}));
        Ok(scores)
    }
}

fn usage_of(value: &Value) -> hs_core::telemetry::ModelUsage {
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

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_json, header, method, path},
    };

    fn models() -> KnowledgeModels {
        let config = HindsightConfig {
            kb_reranker_api_key: Some("fixture".into()),
            reranker_max_retries: 0,
            ..Default::default()
        };
        KnowledgeModels::new(Arc::new(config), Semaphore::new(1))
    }

    #[tokio::test]
    async fn rerank_sends_pictures_and_returns_scores_in_document_order() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/rerank"))
            .and(header("authorization", "Bearer fixture"))
            .and(body_json(json!({
                "model":"fixture",
                "query":{"type":"image","b64":"cXVlcnk=","text":"refund"},
                "documents":["plain",{"type":"image","text":"page","b64":"cGFnZQ=="},"unscored"],
                "top_n":3
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results":[
                {"index":1,"relevance_score":0.9},
                {"index":0,"relevance_score":0.2},
                {"index":7,"relevance_score":1.0}
            ]})))
            .expect(1)
            .mount(&server)
            .await;
        let docs = [
            rerank_document("plain", None),
            rerank_document("page", Some(b"page")),
            rerank_document("unscored", None),
        ];
        let scores = models()
            .rerank(
                &format!("{}/rerank", server.uri()),
                "fixture",
                &rerank_query("refund", Some(b"query")),
                &docs,
                &RequestContext::default(),
            )
            .await
            .unwrap();
        assert_eq!(scores, [0.2, 0.9, f64::NEG_INFINITY]);
    }

    #[tokio::test]
    async fn provider_rejection_is_an_upstream_failure() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;
        let error = models()
            .rerank(
                &format!("{}/rerank", server.uri()),
                "fixture",
                &rerank_query("refund", None),
                &[rerank_document("plain", None)],
                &RequestContext::default(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&error, Error::Upstream(message) if message.contains("HTTP 401")),
            "{error:?}"
        );
    }

    #[test]
    fn picture_query_omits_blank_text() {
        assert_eq!(
            rerank_query(" ", Some(b"query")),
            json!({"type":"image","b64":"cXVlcnk="})
        );
    }
}
