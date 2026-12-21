use std::time::Duration;

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::{StreamExt, TryStreamExt, stream};
use hs_core::telemetry::ModelUsage;
use hs_core::{
    Error, Result,
    config::{GEMINI_API_BASE_URL, HindsightConfig, OPENAI_API_BASE_URL},
    tokens::Encoding,
    types::JsonObject,
};
use reqwest::header::HeaderName;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::http::{ModelHttp, RetryBudget, positive_size, required};

use super::{
    Embedder, EmbeddingBatch, ProviderInfo, check_vectors, normalize_vector, single_vector,
};

enum Wire {
    Tei,
    OpenAi {
        extra: JsonObject,
    },
    Cohere,
    Gemini {
        path: String,
    },
    Nvidia,
    ZeroEntropy {
        encoding: String,
        latency: Option<String>,
    },
}

#[derive(Clone, Copy)]
enum InputRole {
    Document,
    Query,
}

impl InputRole {
    const fn asymmetric<'a>(self, passage: &'a str, query: &'a str) -> &'a str {
        match self {
            Self::Document => passage,
            Self::Query => query,
        }
    }
}

pub(super) struct RemoteEmbedder {
    endpoint: ModelHttp,
    info: ProviderInfo,
    query_model: Option<String>,
    configured_dim: Option<usize>,
    batch_size: usize,
    max_in_flight: usize,
    retry_budget: Option<Duration>,
    token_limit: Option<usize>,
    encoding: Encoding,
    query_prefix: String,
    passage_prefix: String,
    wire: Wire,
}

struct Settings<'a> {
    provider: &'static str,
    base: &'a str,
    key: Option<&'a str>,
    model: &'a str,
    dimensions: Option<i64>,
    batch_size: i64,
    wire: Wire,
}

impl<'a> Settings<'a> {
    fn from_config(config: &'a HindsightConfig, provider: &str) -> Result<Self> {
        Ok(match provider {
            "tei" => Self {
                provider: "tei",
                base: required(config.embeddings_tei_url.as_deref(), "EMBEDDINGS_TEI_URL")?,
                key: None,
                model: "unknown",
                dimensions: None,
                batch_size: config.embeddings_tei_batch_size,
                wire: Wire::Tei,
            },
            "openai" | "openrouter" | "requesty" | "hindsight" | "litellm" => {
                return Self::openai_compatible(config, provider);
            }
            "cohere" => Self {
                provider: "cohere",
                base: config
                    .embeddings_cohere_base_url
                    .as_deref()
                    .unwrap_or("https://api.cohere.com"),
                key: Some(required(
                    config.embeddings_cohere_api_key.as_deref(),
                    "EMBEDDINGS_COHERE_API_KEY",
                )?),
                model: &config.embeddings_cohere_model,
                dimensions: config.embeddings_cohere_output_dimensions,
                batch_size: 96,
                wire: Wire::Cohere,
            },
            "google" => {
                let model = config.embeddings_gemini_model.trim_start_matches("models/");
                if model.is_empty()
                    || !model
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
                {
                    return Err(Error::BadRequest(
                        "Invalid Gemini embedding model identifier".into(),
                    ));
                }
                Self {
                    provider: "google",
                    base: GEMINI_API_BASE_URL,
                    key: Some(required(
                        config.embedding_api_key(GEMINI_API_BASE_URL),
                        "Gemini embedding API key",
                    )?),
                    model,
                    dimensions: config.embeddings_gemini_output_dimensionality,
                    batch_size: config.embeddings_gemini_batch_size,
                    wire: Wire::Gemini {
                        path: format!("/v1beta/models/{model}:batchEmbedContents"),
                    },
                }
            }
            "nvidia" => Self {
                provider: "nvidia",
                base: &config.embeddings_nvidia_base_url,
                key: Some(required(
                    config.embeddings_nvidia_api_key.as_deref(),
                    "EMBEDDINGS_NVIDIA_API_KEY",
                )?),
                model: &config.embeddings_nvidia_model,
                dimensions: Some(config.embeddings_nvidia_dimensions),
                batch_size: config.embeddings_nvidia_batch_size,
                wire: Wire::Nvidia,
            },
            "zeroentropy" => Self {
                provider: "zeroentropy",
                base: &config.embeddings_zeroentropy_base_url,
                key: Some(required(
                    config.embeddings_zeroentropy_api_key.as_deref(),
                    "EMBEDDINGS_ZEROENTROPY_API_KEY",
                )?),
                model: &config.embeddings_zeroentropy_model,
                dimensions: Some(config.embeddings_zeroentropy_dimensions),
                batch_size: config.embeddings_zeroentropy_batch_size,
                wire: Wire::ZeroEntropy {
                    encoding: config.embeddings_zeroentropy_encoding_format.clone(),
                    latency: config.embeddings_zeroentropy_latency.clone(),
                },
            },
            _ => return Err(Error::BadRequest("Unsupported embeddings provider".into())),
        })
    }
    fn openai_compatible(config: &'a HindsightConfig, provider: &str) -> Result<Self> {
        let openai = |provider, base, key, model, dimensions| Self {
            provider,
            base,
            key,
            model,
            dimensions,
            batch_size: config.embeddings_openai_batch_size,
            wire: Wire::OpenAi {
                extra: config
                    .embeddings_openai_extra_body
                    .clone()
                    .unwrap_or_default(),
            },
        };
        Ok(match provider {
            "openai" => {
                let base = config
                    .embeddings_openai_base_url
                    .as_deref()
                    .unwrap_or(OPENAI_API_BASE_URL);
                openai(
                    "openai",
                    base,
                    Some(required(
                        config.embedding_api_key(base),
                        "OpenAI embedding API key",
                    )?),
                    &config.embeddings_openai_model,
                    config.embeddings_openai_dimensions,
                )
            }
            "openrouter" => openai(
                "openrouter",
                "https://openrouter.ai/api/v1",
                Some(required(
                    config.embeddings_openrouter_api_key.as_deref(),
                    "EMBEDDINGS_OPENROUTER_API_KEY",
                )?),
                &config.embeddings_openrouter_model,
                config.embeddings_openai_dimensions,
            ),
            "requesty" => openai(
                "requesty",
                "https://router.requesty.ai/v1",
                Some(required(
                    config.embeddings_requesty_api_key.as_deref(),
                    "EMBEDDINGS_REQUESTY_API_KEY",
                )?),
                &config.embeddings_requesty_model,
                config.embeddings_openai_dimensions,
            ),
            "hindsight" => openai(
                "hindsight",
                "https://inference.hindsight.ai/v1",
                Some(required(
                    config.embeddings_hindsight_api_key.as_deref(),
                    "EMBEDDINGS_HINDSIGHT_API_KEY",
                )?),
                "hs-embed-1",
                None,
            ),
            "litellm" => openai(
                "litellm",
                required(
                    config.embeddings_litellm_api_base.as_deref(),
                    "EMBEDDINGS_LITELLM_API_BASE",
                )?,
                config.embeddings_litellm_api_key.as_deref(),
                &config.embeddings_litellm_model,
                config.embeddings_litellm_dimensions,
            ),
            _ => {
                return Err(Error::BadRequest(
                    "Unsupported OpenAI-compatible embeddings provider".into(),
                ));
            }
        })
    }
}

impl RemoteEmbedder {
    pub(super) async fn open(config: &HindsightConfig, provider: &str) -> Result<Self> {
        let settings = Settings::from_config(config, provider)?;
        let retry_budget = matches!(
            settings.wire,
            Wire::Cohere | Wire::Gemini { .. } | Wire::Nvidia | Wire::ZeroEntropy { .. }
        )
        .then(|| {
            Duration::try_from_secs_f64(config.embeddings_retry_budget).map_err(|_| {
                Error::BadRequest("EMBEDDINGS_RETRY_BUDGET must be finite and non-negative".into())
            })
        })
        .transpose()?;
        let timeout = if matches!(settings.wire, Wire::Tei) {
            30.0
        } else {
            60.0
        };
        let endpoint = ModelHttp::new(
            settings.provider,
            settings.base,
            timeout,
            config.embeddings_max_concurrent_requests,
            config.embeddings_max_retries,
        )?;
        let endpoint = if matches!(settings.wire, Wire::Gemini { .. }) {
            endpoint.with_key(HeaderName::from_static("x-goog-api-key"), "", settings.key)?
        } else {
            endpoint.with_bearer(settings.key)?
        };
        let configured_dim = settings
            .dimensions
            .map(|dim| positive_size(dim, "embedding dimension"))
            .transpose()?;
        let (query_prefix, passage_prefix) =
            if matches!(settings.wire, Wire::Tei | Wire::OpenAi { .. }) {
                (
                    config.embeddings_query_prefix.clone(),
                    config.embeddings_passage_prefix.clone(),
                )
            } else {
                (String::new(), String::new())
            };
        let mut embedder = Self {
            endpoint,
            info: ProviderInfo {
                provider: settings.provider,
                model: required(Some(settings.model), "embedding model")?.into(),
                dimension: 0,
            },
            query_model: (provider == "openai")
                .then(|| config.query_embeddings_openai_model.clone())
                .flatten(),
            configured_dim,
            batch_size: positive_size(settings.batch_size, "embedding batch size")?,
            max_in_flight: positive_size(
                config.embeddings_max_concurrent_requests,
                "embedding concurrency",
            )?,
            retry_budget,
            token_limit: config
                .embeddings_max_input_tokens
                .map(|tokens| positive_size(tokens, "embedding input token limit"))
                .transpose()?,
            encoding: config.tokenizer_encoding,
            query_prefix,
            passage_prefix,
            wire: settings.wire,
        };
        if matches!(embedder.wire, Wire::Tei) {
            #[derive(Deserialize)]
            struct Info {
                model_id: Option<String>,
            }
            let info: Info = embedder.endpoint.get("/info").await?;
            if let Some(model) = info.model_id {
                embedder.info.model = model;
            }
        }
        let inputs = ["test"];
        let budget = embedder.retry_budget.map(RetryBudget::new);
        let probe = embedder
            .send(&inputs, InputRole::Document, budget.as_ref())
            .await?;
        let observed = probe.vectors.first().map_or(0, Vec::len);
        let dimension = configured_dim.unwrap_or(observed);
        check_vectors(&probe.vectors, inputs.len(), dimension)?;
        embedder.info.dimension = dimension;
        if embedder
            .query_model
            .as_deref()
            .is_some_and(|model| model != embedder.info.model)
        {
            embedder.embed_query("test").await?;
        }
        Ok(embedder)
    }

    #[allow(clippy::too_many_lines)] // Wire-specific response decoders and provider usage stay paired.
    async fn send(
        &self,
        inputs: &[&str],
        role: InputRole,
        budget: Option<&RetryBudget>,
    ) -> Result<EmbeddingBatch> {
        let model = match role {
            InputRole::Document => &self.info.model,
            InputRole::Query => self.query_model.as_ref().unwrap_or(&self.info.model),
        };
        let dim = self.configured_dim;
        let mut usage = ModelUsage::default();
        let vectors = match &self.wire {
            Wire::Tei => {
                self.endpoint
                    .post("/embed", &json!({"inputs": inputs}), budget)
                    .await?
            }
            Wire::OpenAi { extra } => {
                let mut body = extra.clone();
                body.insert("model".into(), json!(model));
                body.insert("input".into(), json!(inputs));
                if let Some(dim) = dim {
                    body.insert("dimensions".into(), json!(dim));
                }
                let response: IndexedResponse = self
                    .endpoint
                    .post("/embeddings", &Value::Object(body), budget)
                    .await?;
                usage = response
                    .usage
                    .as_ref()
                    .map_or_else(ModelUsage::default, |usage| ModelUsage {
                        input: usage.prompt_tokens.or(usage.total_tokens),
                        total: usage.total_tokens,
                        ..Default::default()
                    });
                response.in_order()?
            }
            Wire::Nvidia => {
                let body = json!({"model": model, "input": inputs,
                    "input_type": role.asymmetric("passage", "query"), "dimensions": dim,
                    "encoding_format": "float", "truncate": "END"});
                let response: IndexedResponse =
                    self.endpoint.post("/embeddings", &body, budget).await?;
                usage = response
                    .usage
                    .as_ref()
                    .map_or_else(ModelUsage::default, |usage| ModelUsage {
                        input: usage.prompt_tokens.or(usage.total_tokens),
                        total: usage.total_tokens,
                        ..Default::default()
                    });
                response.in_order()?
            }
            Wire::Cohere => {
                let mut body = json!({"model": model, "texts": inputs,
                    "input_type": role.asymmetric("search_document", "search_query")});
                if let Some(dim) = dim {
                    body["output_dimension"] = json!(dim);
                    body["embedding_types"] = json!(["float"]);
                    let response: CohereResponse<TypedCohereVectors> =
                        self.endpoint.post("/v2/embed", &body, budget).await?;
                    response.embeddings.float
                } else {
                    let response: CohereResponse<Vec<Vec<f32>>> =
                        self.endpoint.post("/v1/embed", &body, budget).await?;
                    response.embeddings
                }
            }
            Wire::Gemini { path } => {
                let requests = inputs
                    .iter()
                    .map(|text| {
                        let mut request = json!({"model": format!("models/{model}"),
                        "content": {"parts": [{"text": text}]}});
                        if let Some(dim) = dim {
                            request["outputDimensionality"] = json!(dim);
                        }
                        request
                    })
                    .collect::<Vec<_>>();
                let response: GeminiResponse = self
                    .endpoint
                    .post(path, &json!({"requests": requests}), budget)
                    .await?;
                response.into_vectors(dim.is_some())
            }
            Wire::ZeroEntropy { encoding, latency } => {
                let mut body = json!({"model": model, "input": inputs,
                    "input_type": role.asymmetric("document", "query"), "dimensions": dim,
                    "encoding_format": encoding});
                if let Some(latency) = latency {
                    body["latency"] = json!(latency);
                }
                let response: ZeroEntropyResponse = self
                    .endpoint
                    .post("/v1/models/embed", &body, budget)
                    .await?;
                response
                    .results
                    .into_iter()
                    .map(|embedding| embedding.embedding.decode())
                    .collect::<Result<_>>()?
            }
        };
        Ok(EmbeddingBatch { vectors, usage })
    }

    async fn embed(&self, texts: &[String], role: InputRole) -> Result<EmbeddingBatch> {
        let prefix = role.asymmetric(&self.passage_prefix, &self.query_prefix);
        let budget = self.retry_budget.map(RetryBudget::new);
        let budget = budget.as_ref();
        stream::iter((0..texts.len()).step_by(self.batch_size))
            .map(|start| async move {
                let end = start.saturating_add(self.batch_size).min(texts.len());
                let batch = &texts[start..end];
                let prefixed = (!prefix.is_empty()).then(|| {
                    batch
                        .iter()
                        .map(|text| format!("{prefix}{text}"))
                        .collect::<Vec<_>>()
                });
                let inputs = prefixed
                    .as_deref()
                    .unwrap_or(batch)
                    .iter()
                    .map(|text| {
                        self.token_limit
                            .map_or(text.as_str(), |limit| self.encoding.truncate(text, limit))
                    })
                    .collect::<Vec<_>>();
                let vectors = self.send(&inputs, role, budget).await?;
                check_vectors(&vectors.vectors, inputs.len(), self.dimension())?;
                Ok(vectors)
            })
            .buffered(self.max_in_flight)
            .try_fold(
                EmbeddingBatch::unmetered(Vec::new()),
                |mut all, batch| async move {
                    all.vectors.extend(batch.vectors);
                    all.usage.merge(batch.usage);
                    Ok(all)
                },
            )
            .await
    }
}

#[async_trait]
impl Embedder for RemoteEmbedder {
    fn dimension(&self) -> usize {
        self.info.dimension
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts, InputRole::Document)
            .await
            .map(|batch| batch.vectors)
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        single_vector(
            self.embed(&[text.to_owned()], InputRole::Query)
                .await?
                .vectors,
        )
    }

    async fn embed_queries(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts, InputRole::Query)
            .await
            .map(|batch| batch.vectors)
    }

    async fn embed_documents_metered(&self, texts: Vec<String>) -> Result<EmbeddingBatch> {
        self.embed(&texts, InputRole::Document).await
    }
    async fn embed_query_metered(&self, text: &str) -> Result<EmbeddingBatch> {
        self.embed(&[text.to_owned()], InputRole::Query).await
    }
    async fn embed_queries_metered(&self, texts: &[String]) -> Result<EmbeddingBatch> {
        self.embed(texts, InputRole::Query).await
    }

    fn describe_query(&self) -> ProviderInfo {
        let mut info = self.info.clone();
        if let Some(model) = &self.query_model {
            info.model.clone_from(model);
        }
        info
    }
    fn describe(&self) -> ProviderInfo {
        self.info.clone()
    }
}

#[derive(Deserialize)]
struct IndexedResponse {
    data: Vec<IndexedEmbedding>,
    #[serde(default)]
    usage: Option<IndexedUsage>,
}

/// Decode indexed provider vectors, rejecting missing or duplicate indices.
/// # Errors
/// Propagates malformed vectors or response shape errors.
pub fn decode_indexed_vectors(value: serde_json::Value) -> Result<Vec<Vec<f32>>> {
    serde_json::from_value::<IndexedResponse>(value)
        .map_err(|error| Error::Upstream(format!("Invalid indexed embedding response: {error}")))?
        .in_order()
}

impl IndexedResponse {
    fn in_order(mut self) -> Result<Vec<Vec<f32>>> {
        self.data.sort_unstable_by_key(|item| item.index);
        if !self
            .data
            .iter()
            .enumerate()
            .all(|(index, item)| index == item.index)
        {
            return Err(Error::Upstream(
                "Embedding response has missing or duplicate indices".into(),
            ));
        }
        self.data
            .into_iter()
            .map(|item| item.embedding.decode())
            .collect()
    }
}

#[derive(Deserialize)]
struct IndexedUsage {
    prompt_tokens: Option<u64>,
    total_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct IndexedEmbedding {
    index: usize,
    embedding: VectorData,
}

#[derive(Deserialize)]
struct CohereResponse<T> {
    embeddings: T,
}

#[derive(Deserialize)]
struct TypedCohereVectors {
    float: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct GeminiResponse {
    embeddings: Vec<GeminiVector>,
}

impl GeminiResponse {
    fn into_vectors(self, normalize: bool) -> Vec<Vec<f32>> {
        self.embeddings
            .into_iter()
            .map(|mut embedding| {
                if normalize {
                    normalize_vector(&mut embedding.values);
                }
                embedding.values
            })
            .collect()
    }
}

#[derive(Deserialize)]
struct GeminiVector {
    values: Vec<f32>,
}

#[derive(Deserialize)]
struct ZeroEntropyResponse {
    results: Vec<ZeroEntropyVector>,
}

#[derive(Deserialize)]
struct ZeroEntropyVector {
    embedding: VectorData,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum VectorData {
    Floats(Vec<f32>),
    Base64(String),
}

impl VectorData {
    fn decode(self) -> Result<Vec<f32>> {
        match self {
            Self::Floats(values) => Ok(values),
            Self::Base64(encoded) => {
                let bytes = STANDARD
                    .decode(encoded)
                    .map_err(|_| Error::Upstream("Invalid base64 embedding".into()))?;
                let (values, remainder) = bytes.as_chunks::<4>();
                if !remainder.is_empty() {
                    return Err(Error::Upstream("Invalid base64 embedding length".into()));
                }
                Ok(values
                    .iter()
                    .map(|&bytes| f32::from_le_bytes(bytes))
                    .collect())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemini_normalizes_only_when_an_output_dimension_is_requested() {
        for (normalize, expected) in [(true, [0.6, 0.8]), (false, [3.0, 4.0])] {
            let response: GeminiResponse = serde_json::from_value(json!({
                "embeddings":[{"values":[3.0,4.0]},{"values":[0.0,0.0]}],
            }))
            .unwrap();
            assert_eq!(response.into_vectors(normalize), [expected, [0.0, 0.0]]);
        }
    }
}
