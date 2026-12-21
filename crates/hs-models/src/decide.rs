//! System One decision requests for recall, reflect and consolidation.

use std::{
    collections::{BTreeMap, HashSet},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use hs_core::{
    Error, Result,
    config::{HindsightConfig, LlmProvider},
    tokens::Encoding,
    types::JsonObject,
};
use reqwest::{
    Method, StatusCode,
    header::{HeaderMap, HeaderName, HeaderValue},
};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeMap};
use serde_json::{
    json,
    value::{RawValue, to_raw_value},
};

use crate::http::{ModelHttp, positive_size, required};

const HINDSIGHT_INFERENCE: &str = "https://inference.hindsight.ai";
const TYPESAFE_INFERENCE: &str = "https://api.typesafe.ai";
const COOLDOWN: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug)]
pub enum DecisionOperation {
    Recall,
    Reflect,
    Consolidation,
}

impl DecisionOperation {
    pub(crate) fn provider(self, config: &HindsightConfig) -> &str {
        let provider = match self {
            Self::Recall => &config.recall_decision_model_provider,
            Self::Reflect => &config.reflect_decision_model_provider,
            Self::Consolidation => &config.consolidation_decision_model_provider,
        };
        provider
            .as_deref()
            .unwrap_or(&config.decision_model_provider)
            .trim()
    }
}

/// Named instruction parts or one text instruction.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum Instructions {
    Text(String),
    Parts(BTreeMap<String, String>),
}

/// The question kind determines its criteria and which answer field is filled.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Question {
    Noul {
        instructions: Instructions,
    },
    Choice {
        instructions: Instructions,
        criteria: BTreeMap<String, Option<String>>,
    },
    Score {
        instructions: Instructions,
        criteria: Vec<String>,
    },
}

#[derive(Clone, Debug)]
pub struct DecisionQuestion {
    pub id: String,
    pub question: Question,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageFormat {
    Png,
    Jpg,
}

/// An image and the placeholder it replaces in a System One request.
#[derive(Clone, Debug)]
pub struct Asset {
    pub id: String,
    pub format: ImageFormat,
    pub data_base64: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DecisionAnswer {
    pub choice: Option<String>,
    #[serde(default)]
    pub probabilities: BTreeMap<String, f32>,
    pub noul: Option<f32>,
    pub score: Option<f32>,
    pub confidence: Option<f32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct DecisionUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct DecisionResponse {
    pub answers: BTreeMap<String, DecisionAnswer>,
    #[serde(default)]
    pub usage: DecisionUsage,
}

/// A configured System One endpoint, including its shared request budget and cooldown.
pub struct DecisionModel {
    http: ModelHttp,
    model: String,
    check_plugin: bool,
    window: Option<usize>,
    max_questions: usize,
    encoding: Encoding,
    start: Instant,
    down_until_ms: AtomicU64,
}

impl DecisionModel {
    /// Resolve the decision provider for an operation. The `none` provider disables it.
    ///
    /// # Errors
    ///
    /// Rejects unsupported providers or invalid endpoint settings.
    pub fn from_config(
        config: &HindsightConfig,
        operation: DecisionOperation,
    ) -> Result<Option<Self>> {
        use DecisionOperation as Op;
        let (key, base, model) = match operation {
            Op::Recall => (
                &config.recall_decision_model_api_key,
                &config.recall_decision_model_base_url,
                &config.recall_decision_model_model,
            ),
            Op::Reflect => (
                &config.reflect_decision_model_api_key,
                &config.reflect_decision_model_base_url,
                &config.reflect_decision_model_model,
            ),
            Op::Consolidation => (
                &config.consolidation_decision_model_api_key,
                &config.consolidation_decision_model_base_url,
                &config.consolidation_decision_model_model,
            ),
        };
        let provider = operation.provider(config);
        let (provider, default_base, default_model, window) = match provider {
            "none" | "" => return Ok(None),
            "typesafe" => ("typesafe", TYPESAFE_INFERENCE, "jev-latest", 26_000),
            "hindsight" => (
                "hindsight",
                HINDSIGHT_INFERENCE,
                "hs-decide-1-flash",
                54_000,
            ),
            _ => {
                return Err(Error::BadRequest(
                    "Unsupported decision model provider".into(),
                ));
            }
        };
        let inherits = provider == config.decision_model_provider.trim();
        let global_base = config
            .decision_model_base_url
            .as_deref()
            .unwrap_or(default_base);
        let base = base
            .as_deref()
            .unwrap_or(if inherits { global_base } else { default_base });
        let same_destination = inherits
            && LlmProvider::OpenAi.http_endpoint(base).is_ok_and(|url| {
                LlmProvider::OpenAi
                    .http_endpoint(global_base)
                    .is_ok_and(|global| url == global)
            });
        let key = key.as_deref().or_else(|| {
            same_destination
                .then_some(config.decision_model_api_key.as_deref())
                .flatten()
        });
        let model = model
            .as_deref()
            .or_else(|| {
                inherits
                    .then_some(config.decision_model_model.as_deref())
                    .flatten()
            })
            .unwrap_or(default_model);
        let hosted = provider == "hindsight" && base.trim_end_matches('/') == HINDSIGHT_INFERENCE;
        let window = config
            .decision_model_max_request_tokens
            .or((!hosted).then_some(window));
        let http = ModelHttp::new(
            provider,
            base,
            config.decision_model_timeout,
            config.decision_model_max_concurrent,
            3,
        )?
        .with_bearer(Some(required(key, "decision model API key")?))?;
        Ok(Some(Self::new(
            http,
            model,
            provider == "hindsight" && !hosted,
            window,
            config.decision_model_max_questions,
            config.tokenizer_encoding,
        )?))
    }

    pub(crate) fn for_legacy_reranker(config: &HindsightConfig) -> Result<Self> {
        let http = ModelHttp::new(
            "typesafe",
            &config.reranker_typesafe_base_url,
            config.reranker_typesafe_timeout,
            config.reranker_typesafe_max_concurrent,
            config.reranker_max_retries,
        )?
        .with_bearer(Some(required(
            config.reranker_typesafe_api_key.as_deref(),
            "RERANKER_TYPESAFE_API_KEY",
        )?))?;
        Self::new(
            http,
            &config.reranker_typesafe_model,
            false,
            Some(26_000),
            None,
            config.tokenizer_encoding,
        )
    }

    fn new(
        http: ModelHttp,
        model: &str,
        check_plugin: bool,
        window: Option<i64>,
        max_questions: Option<i64>,
        encoding: Encoding,
    ) -> Result<Self> {
        Ok(Self {
            http,
            model: required(Some(model), "decision model identifier")?.into(),
            check_plugin,
            window: window
                .map(|size| positive_size(size, "decision model token window"))
                .transpose()?,
            max_questions: positive_size(
                max_questions.unwrap_or(700),
                "decision model question limit",
            )?,
            encoding,
            start: Instant::now(),
            down_until_ms: AtomicU64::new(0),
        })
    }

    /// Ask one batch of questions with a shared state and optional image assets.
    ///
    /// # Errors
    ///
    /// Rejects duplicate IDs, oversized batches and invalid or unavailable endpoints.
    pub async fn ask(
        &self,
        state: &str,
        questions: &[DecisionQuestion],
        assets: &[Asset],
    ) -> Result<DecisionResponse> {
        self.ask_state(
            DecisionState::Text(state),
            questions,
            assets,
            "decision_questions",
        )
        .await
    }

    /// Ask a related set of questions about structured JSON state in one request.
    /// # Errors
    /// Propagates invalid questions or unavailable endpoints.
    pub async fn ask_object(
        &self,
        state: &serde_json::Value,
        questions: &[DecisionQuestion],
        scope: &str,
    ) -> Result<DecisionResponse> {
        let raw = to_raw_value(state).map_err(anyhow::Error::from)?;
        self.ask_state(DecisionState::Object(&raw), questions, &[], scope)
            .await
    }

    async fn ask_state(
        &self,
        state: DecisionState<'_>,
        questions: &[DecisionQuestion],
        assets: &[Asset],
        scope: &str,
    ) -> Result<DecisionResponse> {
        let questions = prepare_questions(questions)?;
        validate_ids(assets.iter().map(|asset| asset.id.as_str()), "asset")?;
        if questions.is_empty() {
            return Ok(DecisionResponse::default());
        }
        if questions.len() > self.max_questions {
            return Err(Error::BadRequest(
                "Decision request has too many questions".into(),
            ));
        }
        self.ask_batch(state, &questions, assets, scope).await
    }

    /// Fit a question set to the configured request budget and merge replies by ID.
    ///
    /// # Errors
    ///
    /// Rejects duplicate IDs and questions too large to fit alone. Propagates provider errors.
    pub async fn ask_all(
        &self,
        state: &str,
        questions: &[DecisionQuestion],
    ) -> Result<DecisionResponse> {
        let questions = prepare_questions(questions)?;
        let mut response = DecisionResponse::default();
        for batch in self.plan_batches(state, &questions)? {
            self.ask_split(state, batch, &mut response).await?;
        }
        Ok(response)
    }

    fn plan_batches<'a>(
        &self,
        state: &str,
        questions: &'a [PreparedQuestion<'a>],
    ) -> Result<Vec<&'a [PreparedQuestion<'a>]>> {
        let Some(window) = self.window else {
            return Ok(questions.chunks(self.max_questions).collect());
        };
        if questions.is_empty() {
            return Ok(Vec::new());
        }
        let available = window.saturating_sub(self.encoding.count(state).saturating_add(32));
        let mut batches = Vec::new();
        let mut start = 0;
        let mut used = 0_usize;
        // D-062: validate the whole question set before making any provider requests.
        for (index, question) in questions.iter().enumerate() {
            let cost = self
                .encoding
                .count(question.body.get())
                .saturating_add(self.encoding.count(question.id))
                .saturating_add(4);
            if cost > available {
                return Err(Error::BadRequest(
                    "Decision question exceeds the model token window".into(),
                ));
            }
            if index - start == self.max_questions || cost > available - used {
                batches.push(&questions[start..index]);
                start = index;
                used = 0;
            }
            used += cost;
        }
        batches.push(&questions[start..]);
        Ok(batches)
    }

    async fn ask_split(
        &self,
        state: &str,
        batch: &[PreparedQuestion<'_>],
        response: &mut DecisionResponse,
    ) -> Result<()> {
        let mut pending = vec![batch];
        while let Some(batch) = pending.pop() {
            let reply = match self
                .ask_batch(DecisionState::Text(state), batch, &[], "decision_questions")
                .await
            {
                Err(Error::Rejected { status: 413, .. }) if batch.len() > 1 => {
                    let (left, right) = batch.split_at(batch.len() / 2);
                    pending.extend([right, left]);
                    continue;
                }
                other => other?,
            };
            response.answers.extend(reply.answers);
            response.usage.input_tokens = response
                .usage
                .input_tokens
                .saturating_add(reply.usage.input_tokens);
            response.usage.output_tokens = response
                .usage
                .output_tokens
                .saturating_add(reply.usage.output_tokens);
        }
        Ok(())
    }

    async fn ask_batch(
        &self,
        state: DecisionState<'_>,
        questions: &[PreparedQuestion<'_>],
        assets: &[Asset],
        scope: &str,
    ) -> Result<DecisionResponse> {
        if self.elapsed_ms() < self.down_until_ms.load(Ordering::Relaxed) {
            return Err(Error::Upstream(
                "Decision endpoint is cooling down after a failure".into(),
            ));
        }
        let mut trace = hs_core::telemetry::ModelCall::start(
            scope,
            self.http.provider(),
            &self.model,
            Some(questions.len()),
        );
        trace.capture_input(|limit| {
            let mut remaining = limit.saturating_add(1);
            let mut prefix = |text: &str| {
                let end = text
                    .char_indices()
                    .nth(remaining)
                    .map_or(text.len(), |(end, _)| end);
                remaining = remaining.saturating_sub(text[..end].chars().count());
                text[..end].to_owned()
            };
            let state = prefix(match state {
                DecisionState::Text(text) => text,
                DecisionState::Object(raw) => raw.get(),
            });
            let questions = questions
                .iter()
                .map(|question| json!({"id":question.id,"question":prefix(question.body.get())}))
                .collect::<Vec<_>>();
            json!({"state":state,"questions":questions})
        });
        let mut headers = HeaderMap::new();
        let assets = if assets.is_empty() {
            None
        } else {
            headers.insert(
                HeaderName::from_static("typesafe-danger-zone-images"),
                HeaderValue::from_static("true"),
            );
            Some(assets.iter().map(|asset| {
                (asset.id.clone(), json!({"type": "image", "format": asset.format, "data_base64": asset.data_base64}))
            }).collect())
        };
        let body = SystemOneBody {
            model: &self.model,
            state,
            questions: Questions(questions),
            assets,
        };
        let request = self
            .http
            .request(Method::POST, "/v1/systemone")
            .headers(headers)
            .json(&body);
        let result = self
            .http
            .send::<DecisionResponse>(request, self.check_plugin.then_some(check_plugin), None)
            .await;
        let usage = result.as_ref().map_or_else(
            |_| hs_core::telemetry::ModelUsage::default(),
            |reply| hs_core::telemetry::ModelUsage {
                input: Some(reply.usage.input_tokens),
                output: Some(reply.usage.output_tokens),
                ..Default::default()
            },
        );
        trace.finish(result.is_ok(),usage,|_|result.as_ref().map_or(serde_json::Value::Null,|reply|json!({"answers":reply.answers.iter().map(|(id,answer)|json!({"id":id,"choice":answer.choice,"score":answer.score,"probabilities":answer.probabilities,"noul":answer.noul})).collect::<Vec<_>>() })));
        let mut response = match result {
            Ok(reply) => reply,
            Err(error) => {
                if matches!(
                    error,
                    Error::Rejected {
                        status: 500..=599,
                        ..
                    }
                ) || matches!(&error, Error::Other(source) if source.downcast_ref::<reqwest::Error>()
                        .is_some_and(|error| error.is_connect() || error.is_timeout()))
                {
                    let down_until = self
                        .elapsed_ms()
                        .saturating_add(u64::try_from(COOLDOWN.as_millis()).unwrap_or(u64::MAX));
                    self.down_until_ms.fetch_max(down_until, Ordering::Relaxed);
                }
                return Err(error);
            }
        };
        let asked: HashSet<_> = questions.iter().map(|question| question.id).collect();
        response.answers.retain(|id, _| asked.contains(id.as_str()));
        Ok(response)
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    pub(crate) fn cap<'a>(&self, text: &'a str, limit: usize) -> &'a str {
        self.window.map_or(text, |window| {
            self.encoding.truncate(text, limit.min(window / 4))
        })
    }
}

fn check_plugin(status: StatusCode, headers: &HeaderMap) -> Result<()> {
    // D-062: a proxy can reject the request size before the plugin sees it.
    if status.is_server_error()
        || matches!(
            status,
            StatusCode::UNAUTHORIZED
                | StatusCode::FORBIDDEN
                | StatusCode::TOO_MANY_REQUESTS
                | StatusCode::PAYLOAD_TOO_LARGE
        )
        || headers.contains_key("x-hindsight-decision-model")
    {
        return Ok(());
    }
    Err(Error::Upstream(
        "Self-hosted decision endpoint is missing the Hindsight serving plugin identity header"
            .into(),
    ))
}

struct PreparedQuestion<'a> {
    id: &'a str,
    body: Box<RawValue>,
}

fn prepare_questions(questions: &[DecisionQuestion]) -> Result<Vec<PreparedQuestion<'_>>> {
    validate_ids(
        questions.iter().map(|question| question.id.as_str()),
        "question",
    )?;
    questions
        .iter()
        .map(|question| {
            Ok(PreparedQuestion {
                id: &question.id,
                body: to_raw_value(&question.question).map_err(anyhow::Error::from)?,
            })
        })
        .collect()
}

#[derive(Clone, Copy, Serialize)]
#[serde(untagged)]
enum DecisionState<'a> {
    Text(&'a str),
    Object(&'a RawValue),
}

#[derive(Serialize)]
struct SystemOneBody<'a> {
    model: &'a str,
    state: DecisionState<'a>,
    questions: Questions<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    assets: Option<JsonObject>,
}

struct Questions<'a>(&'a [PreparedQuestion<'a>]);

impl Serialize for Questions<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for question in self.0 {
            map.serialize_entry(question.id, &question.body)?;
        }
        map.end()
    }
}

fn validate_ids<'a>(ids: impl Iterator<Item = &'a str>, kind: &str) -> Result<()> {
    let mut seen = HashSet::new();
    for id in ids {
        if id.trim().is_empty() || !seen.insert(id) {
            return Err(Error::BadRequest(format!(
                "Empty or duplicate decision {kind} ID"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosted_window_only_splits_on_question_count() {
        let config = serde_json::from_value(json!({
            "decision_model_provider": "hindsight",
            "decision_model_api_key": "fixture",
            "decision_model_max_questions": 2,
        }))
        .unwrap();
        let model = DecisionModel::from_config(&config, DecisionOperation::Recall)
            .unwrap()
            .unwrap();
        let questions = ["a", "b", "c"].map(|id| DecisionQuestion {
            id: id.into(),
            question: Question::Noul {
                instructions: Instructions::Text("relevance".repeat(8000)),
            },
        });
        let questions = prepare_questions(&questions).unwrap();
        let batches = model.plan_batches("context", &questions).unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.len()).collect::<Vec<_>>(),
            [2, 1]
        );
        assert_eq!(batches[1][0].id, "c");
    }
}
