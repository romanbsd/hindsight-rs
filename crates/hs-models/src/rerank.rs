//! Cross-encoder scoring in the caller's document order.

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use futures_util::{StreamExt, TryStreamExt, stream};
use hs_core::{Error, Result, config::HindsightConfig, tokens::Encoding, types::JsonObject};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    decide::{DecisionModel, DecisionOperation, DecisionQuestion, Instructions, Question},
    http::{ModelHttp, positive_size, required},
};

/// Scores are aligned to the input documents. A passthrough returns no scores.
#[derive(Clone, Debug)]
pub struct RerankResult {
    pub scores: Vec<f32>,
    pub provider: String,
    pub normalized: bool,
}

#[async_trait]
pub trait Reranker: Send + Sync {
    async fn rerank(&self, query: &str, docs: &[String]) -> Result<RerankResult>;
    fn is_passthrough(&self) -> bool {
        false
    }
}

/// Open the configured primary reranker.
///
/// # Errors
///
/// Rejects unsupported providers or invalid model settings and propagates startup errors.
pub async fn from_config(config: &HindsightConfig) -> Result<Arc<dyn Reranker>> {
    let provider = config.reranker_provider.trim();
    if matches!(provider, "local" | "onnx") {
        #[cfg(feature = "local-models")]
        return crate::local::reranker(config).await;
        #[cfg(not(feature = "local-models"))]
        return Err(Error::BadRequest(
            "Local reranking requires the hs-models/local-models feature".into(),
        ));
    }
    if provider == "rrf" {
        return Ok(Arc::new(Rrf));
    }
    if provider == "typesafe" {
        return Ok(Arc::new(DecisionReranker::new(
            DecisionModel::for_legacy_reranker(config)?,
            config.reranker_typesafe_prune_candidates,
            "typesafe",
        )));
    }
    if provider == "hindsight" {
        let model =
            DecisionModel::from_config(config, DecisionOperation::Recall)?.ok_or_else(|| {
                Error::BadRequest("Configure the recall decision model for this reranker".into())
            })?;
        return Ok(Arc::new(DecisionReranker::new(
            model,
            config.recall_decision_model_prune,
            "hindsight",
        )));
    }
    Ok(Arc::new(RemoteReranker::open(config, provider).await?))
}

/// Reciprocal-rank fusion order is preserved by the caller.
pub struct Rrf;

#[async_trait]
impl Reranker for Rrf {
    async fn rerank(&self, _query: &str, _docs: &[String]) -> Result<RerankResult> {
        Ok(scored("rrf", Vec::new()))
    }

    fn is_passthrough(&self) -> bool {
        true
    }
}

/// Try rerankers in order and keep fusion order if every member fails.
pub struct FailoverReranker(pub Vec<Arc<dyn Reranker>>);

#[async_trait]
impl Reranker for FailoverReranker {
    async fn rerank(&self, query: &str, docs: &[String]) -> Result<RerankResult> {
        for member in &self.0 {
            match member.rerank(query, docs).await {
                Ok(scores) => return Ok(scores),
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(_) => tracing::debug!("Rerank member failed, trying the next member"),
            }
        }
        Rrf.rerank(query, docs).await
    }

    fn is_passthrough(&self) -> bool {
        self.0.iter().all(|member| member.is_passthrough())
    }
}

struct RemoteReranker {
    provider: &'static str,
    endpoint: ModelHttp,
    wire: RemoteWire,
    max_tokens: Option<usize>,
    encoding: Encoding,
}

enum RemoteWire {
    Tei {
        batch_size: usize,
        max_in_flight: usize,
    },
    Compatible {
        path: &'static str,
        model: String,
        top_n: bool,
        extra: JsonObject,
    },
}

struct CompatibleSettings<'a> {
    provider: &'static str,
    base: &'a str,
    path: &'static str,
    key: Option<&'a str>,
    model: &'a str,
    timeout: f64,
    concurrency: i64,
    top_n: bool,
}

fn compatible_settings<'a>(
    config: &'a HindsightConfig,
    provider: &str,
) -> Result<CompatibleSettings<'a>> {
    let (provider, base, path, key, model, timeout, concurrency, top_n) = match provider {
        "cohere" => {
            let (base, path, top_n) = config
                .reranker_cohere_base_url
                .as_deref()
                .map_or(("https://api.cohere.com", "/v2/rerank", true), |base| {
                    (base, "", false)
                });
            (
                "cohere",
                base,
                path,
                Some(required(
                    config.reranker_cohere_api_key.as_deref(),
                    "RERANKER_COHERE_API_KEY",
                )?),
                config.reranker_cohere_model.as_str(),
                config.reranker_cohere_timeout,
                config.reranker_cohere_max_concurrent,
                top_n,
            )
        }
        "siliconflow" => (
            "siliconflow",
            config.reranker_siliconflow_base_url.as_str(),
            "/rerank",
            Some(required(
                config.reranker_siliconflow_api_key.as_deref(),
                "RERANKER_SILICONFLOW_API_KEY",
            )?),
            config.reranker_siliconflow_model.as_str(),
            config.reranker_siliconflow_timeout,
            16,
            true,
        ),
        "openrouter" => (
            "openrouter",
            config.reranker_openrouter_base_url.as_str(),
            "",
            Some(required(
                config.reranker_openrouter_api_key.as_deref(),
                "RERANKER_OPENROUTER_API_KEY",
            )?),
            config.reranker_openrouter_model.as_str(),
            60.0,
            16,
            true,
        ),
        "zeroentropy" => (
            "zeroentropy",
            config.reranker_zeroentropy_base_url.as_str(),
            "/v1/models/rerank",
            Some(required(
                config.reranker_zeroentropy_api_key.as_deref(),
                "RERANKER_ZEROENTROPY_API_KEY",
            )?),
            config.reranker_zeroentropy_model.as_str(),
            60.0,
            16,
            true,
        ),
        "litellm" => (
            "litellm",
            required(
                config.reranker_litellm_api_base.as_deref(),
                "RERANKER_LITELLM_API_BASE",
            )?,
            "/rerank",
            config.reranker_litellm_api_key.as_deref(),
            config.reranker_litellm_model.as_str(),
            60.0,
            16,
            true,
        ),
        _ => return Err(Error::BadRequest("Unsupported reranker provider".into())),
    };
    Ok(CompatibleSettings {
        provider,
        base,
        path,
        key,
        model,
        timeout,
        concurrency,
        top_n,
    })
}

impl RemoteReranker {
    async fn open(config: &HindsightConfig, provider: &str) -> Result<Self> {
        let (provider, endpoint, wire) = if provider == "tei" {
            #[derive(Deserialize)]
            struct Info {
                #[serde(rename = "model_id")]
                _model_id: Option<String>,
            }
            let endpoint = ModelHttp::new(
                "tei",
                required(config.reranker_tei_url.as_deref(), "RERANKER_TEI_URL")?,
                config.reranker_tei_http_timeout,
                config.reranker_tei_max_concurrent,
                config.reranker_max_retries,
            )?;
            endpoint.get::<Info>("/info").await?;
            (
                "tei",
                endpoint,
                RemoteWire::Tei {
                    batch_size: positive_size(
                        config.reranker_tei_batch_size,
                        "TEI rerank batch size",
                    )?,
                    max_in_flight: positive_size(
                        config.reranker_tei_max_concurrent,
                        "rerank concurrency",
                    )?,
                },
            )
        } else {
            let CompatibleSettings {
                provider,
                base,
                path,
                key,
                model,
                timeout,
                concurrency,
                top_n,
            } = compatible_settings(config, provider)?;
            let endpoint = ModelHttp::new(
                provider,
                base,
                timeout,
                concurrency,
                config.reranker_max_retries,
            )?
            .with_bearer(key)?;
            let extra = if provider == "openrouter" {
                config
                    .reranker_openrouter_extra_body
                    .clone()
                    .unwrap_or_default()
            } else {
                JsonObject::new()
            };
            (
                provider,
                endpoint,
                RemoteWire::Compatible {
                    path,
                    model: required(Some(model), "rerank model identifier")?.into(),
                    top_n,
                    extra,
                },
            )
        };
        Ok(Self {
            provider,
            endpoint,
            wire,
            max_tokens: config
                .reranker_max_tokens_per_candidate
                .map(|n| positive_size(n, "reranker candidate token limit"))
                .transpose()?,
            encoding: config.tokenizer_encoding,
        })
    }
}

#[async_trait]
impl Reranker for RemoteReranker {
    async fn rerank(&self, query: &str, docs: &[String]) -> Result<RerankResult> {
        if docs.is_empty() {
            return Ok(scored(self.provider, Vec::new()));
        }
        let docs: Vec<_> = docs
            .iter()
            .map(|doc| {
                self.max_tokens
                    .map_or(doc.as_str(), |limit| self.encoding.truncate(doc, limit))
            })
            .collect();
        let scores = match &self.wire {
            &RemoteWire::Tei {
                batch_size: size,
                max_in_flight,
            } => {
                let docs = &docs;
                stream::iter((0..docs.len()).step_by(size))
                    .map(|start| async move {
                        let end = start.saturating_add(size).min(docs.len());
                        let texts = &docs[start..end];
                        let data: Vec<Hit> = self
                            .endpoint
                            .post(
                                "/rerank",
                                &json!({"query": query, "texts": texts, "return_text": false}),
                                None,
                            )
                            .await?;
                        align_hits(data, texts.len(), true)
                    })
                    .buffered(max_in_flight)
                    .try_concat()
                    .await?
            }
            RemoteWire::Compatible {
                path,
                model,
                top_n,
                extra,
            } => {
                let mut body = extra.clone();
                body.insert("model".into(), json!(model));
                body.insert("query".into(), json!(query));
                body.insert("documents".into(), json!(docs));
                body.insert("return_documents".into(), json!(false));
                if *top_n {
                    body.insert("top_n".into(), json!(docs.len()));
                }
                let response: Hits = self.endpoint.post(path, &Value::Object(body), None).await?;
                align_hits(response.results, docs.len(), false)?
            }
        };
        let normalize = needs_sigmoid(scores.iter().flatten());
        let scores = scores
            .into_iter()
            .map(|score| match score {
                Some(score) if normalize => sigmoid(score),
                Some(score) => score,
                None => 0.0,
            })
            .collect();
        Ok(normalized_result(self.provider, scores))
    }
}

#[derive(Deserialize)]
struct Hits {
    results: Vec<Hit>,
}

#[derive(Deserialize)]
struct Hit {
    index: usize,
    #[serde(alias = "relevance_score")]
    score: f32,
}

fn align_hits(hits: Vec<Hit>, count: usize, require_all: bool) -> Result<Vec<Option<f32>>> {
    if require_all && hits.len() != count {
        return Err(Error::Upstream(
            "Reranker returned an incomplete score batch".into(),
        ));
    }
    let mut scores = vec![None; count];
    for hit in hits {
        let slot = scores.get_mut(hit.index).ok_or_else(|| {
            Error::Upstream("Rerank response index is outside the document batch".into())
        })?;
        if slot.replace(hit.score).is_some() {
            return Err(Error::Upstream(
                "Rerank response has duplicate document indices".into(),
            ));
        }
    }
    Ok(scores)
}

pub(crate) fn scored(provider: &str, mut scores: Vec<f32>) -> RerankResult {
    if needs_sigmoid(scores.iter()) {
        for score in &mut scores {
            *score = sigmoid(*score);
        }
    }
    normalized_result(provider, scores)
}

fn needs_sigmoid<'a>(mut scores: impl Iterator<Item = &'a f32>) -> bool {
    scores.any(|score| !(0.0..=1.0).contains(score))
}

fn normalized_result(provider: &str, scores: Vec<f32>) -> RerankResult {
    RerankResult {
        scores,
        provider: provider.into(),
        normalized: true,
    }
}

fn sigmoid(score: f32) -> f32 {
    if score.is_nan() {
        0.0
    } else {
        1.0 / (1.0 + (-score).exp())
    }
}

/// Relevance scoring backed by pointwise System One Noul questions.
pub struct DecisionReranker {
    model: DecisionModel,
    prune: bool,
    provider: &'static str,
}

impl DecisionReranker {
    #[must_use]
    pub const fn new(model: DecisionModel, prune: bool, provider: &'static str) -> Self {
        Self {
            model,
            prune,
            provider,
        }
    }
}

#[async_trait]
impl Reranker for DecisionReranker {
    async fn rerank(&self, query: &str, docs: &[String]) -> Result<RerankResult> {
        // Keep the wording of DecisionRerank.questions in the reference.
        const TASK: &str = "Showing this memory to someone answering the question would help them, rather than distract them.";
        let state = format!("Question: {}", self.model.cap(query, 2_000));
        let questions: Vec<_> = docs
            .iter()
            .enumerate()
            .map(|(index, doc)| DecisionQuestion {
                id: format!("m{index}"),
                question: Question::Noul {
                    instructions: Instructions::Parts(BTreeMap::from([
                        ("task".into(), TASK.into()),
                        ("memory".into(), self.model.cap(doc, 4_000).into()),
                    ])),
                },
            })
            .collect();
        let response = self.model.ask_all(&state, &questions).await?;
        let probabilities: Vec<_> = questions
            .iter()
            .map(|q| {
                response
                    .answers
                    .get(&q.id)
                    .and_then(|answer| answer.noul)
                    .unwrap_or_default()
            })
            .collect();
        let mut indices: Vec<_> = (0..docs.len()).collect();
        indices.sort_by(|a, b| probabilities[*b].total_cmp(&probabilities[*a]));
        let floor = (probabilities.iter().copied().fold(0.0_f32, f32::max) * 0.4).max(0.2);
        let mut scores = vec![0.0; docs.len()];
        for (rank, index) in indices.into_iter().enumerate() {
            if !self.prune || rank == 0 || probabilities[index] >= floor {
                #[allow(clippy::cast_precision_loss)]
                // Scores are relative to the input candidate count.
                let score = (docs.len() - rank) as f32 / docs.len() as f32;
                scores[index] = score;
            }
        }
        Ok(scored(self.provider, scores))
    }
}
