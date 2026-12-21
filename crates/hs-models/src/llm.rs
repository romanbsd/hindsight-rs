//! Hindsight configuration for Rig's native LLM models.

mod telemetry;
mod transport;
mod workload_identity;
pub use telemetry::model_call;
#[cfg(feature = "vertexai")]
mod vertex;

use std::borrow::Cow;

use hs_core::{
    Error, Result,
    config::{
        GEMINI_API_BASE_URL, HindsightConfig, LlmOperation, LlmProvider, LlmSlotConfig,
        LlmTimeouts, OPENAI_API_BASE_URL,
    },
    types::JsonObject,
};
use rig_core::{
    Model,
    providers::{
        anthropic::AnthropicConfig,
        gemini::{GeminiConfig, cached_content::CachedContents},
        ollama::{OllamaConfig, extension::OllamaOptions},
        openai::{OpenAIConfig, wire},
    },
};
use serde_json::{Value, json};
use transport::HttpTransports;

use rig_core::completion::{
    Effort, GenerationOptions, OnUnsupported, ProviderOptions, Reasoning, ServiceTier,
};
pub use rig_core::{
    completion::{CompletionRequest, CompletionResponse, FinishReason, Message, Usage},
    driver::DynModel,
    error::ProviderError,
    operation::Completion,
};

/// Interpret Rig's native response metadata before attempting output repair.
/// # Errors
/// A content-filtered turn is permanent, even if the provider returned 200.
pub fn completion_policy(reply: &CompletionResponse) -> Result<()> {
    if reply.finish_reason() == Some(FinishReason::ContentFilter) {
        return Err(Error::ProviderContentPolicy);
    }
    Ok(())
}

/// Preserve Rig's error and provider-directed retry delay while classifying
/// failures that the operation worker can act on.
#[must_use]
pub fn classify_provider_error(error: ProviderError) -> Error {
    let status = error
        .provider_response_status()
        .map(|status| status.as_u16());
    if let Some(status @ (401 | 403)) = status {
        return Error::ProviderAuth {
            status,
            source: anyhow::Error::new(error),
        };
    }
    let report = error.report();
    if matches!(
        report.code.as_deref(),
        Some("content_filter" | "content_policy_violation")
    ) {
        return Error::ProviderContentPolicy;
    }
    if status == Some(429)
        && let Some(retry_after) = report.retry_after(std::time::SystemTime::now())
        && !retry_after.is_zero()
    {
        return Error::ProviderDeferred {
            retry_after,
            reason: "ProviderRateLimitResetError: provider requested a retry delay".into(),
            source: anyhow::Error::new(error),
        };
    }
    Error::Other(anyhow::Error::new(error))
}

#[derive(Default)]
struct ModelBuilder<'a> {
    http: HttpTransports,
    workload_identities: Vec<(String, Option<workload_identity::WorkloadIdentity>)>,
    #[cfg(feature = "vertexai")]
    vertex: vertex::VertexClients,
    raw_safety: Option<&'a Value>,
    normalized_safety: Option<Cow<'a, Value>>,
}

impl<'a> ModelBuilder<'a> {
    fn new(raw_safety: Option<&'a Value>) -> Self {
        Self {
            raw_safety,
            ..Self::default()
        }
    }

    fn anthropic(
        &mut self,
        config: &LlmSlotConfig,
        timeouts: LlmTimeouts,
        key: &str,
        model: &str,
    ) -> Result<SlotModel> {
        let (base, client) =
            self.http
                .connect(config, timeouts, Some("https://api.anthropic.com"))?;
        let provider = AnthropicConfig::new(key).with_base_url(base);
        let identity = if key.is_empty() {
            let base = &provider.base_url;
            if let Some((_, identity)) = self
                .workload_identities
                .iter()
                .find(|(endpoint, _)| endpoint == base)
            {
                identity.clone()
            } else {
                let http = client
                    .inner()
                    .ok_or_else(|| Error::BadRequest("Invalid Anthropic HTTP transport".into()))?;
                let identity = workload_identity::WorkloadIdentity::from_env(base, http.clone())?;
                self.workload_identities
                    .push((base.clone(), identity.clone()));
                identity
            }
        } else {
            None
        };
        let model = if let Some(identity) = identity {
            if config.default_headers.iter().flatten().any(|(name, _)| {
                name.eq_ignore_ascii_case("authorization") || name.eq_ignore_ascii_case("x-api-key")
            }) {
                return Err(Error::BadRequest("Anthropic workload identity cannot be combined with configured authentication headers".into()));
            }
            let transport =
                rig_core::http_client::DynHttpClient::new(client).with_middleware(identity);
            provider.connect(transport).completion(model).erase()
        } else {
            provider.connect(client).completion(model).erase()
        };
        Ok(SlotModel::Completion(model))
    }

    fn gemini_safety(&mut self) -> Result<Option<&Value>> {
        if let Some(safety) = self.raw_safety.take() {
            self.normalized_safety = Some(normalize_gemini_safety(safety)?);
        }
        Ok(self.normalized_safety.as_deref())
    }
}

// D-043: check the global default only when a Gemini slot uses it.
fn normalize_gemini_safety(safety: &Value) -> Result<Cow<'_, Value>> {
    let nonblank_string =
        |value: &Value| value.as_str().is_some_and(|text| !text.trim().is_empty());
    let invalid = |message: &str| {
        Error::BadRequest(format!(
            "Gemini safety settings (LLM_GEMINI_SAFETY_SETTINGS) {message}"
        ))
    };
    match safety {
        Value::Array(entries) => {
            for (index, entry) in entries.iter().enumerate() {
                if ["category", "threshold"]
                    .iter()
                    .any(|field| !entry.get(*field).is_some_and(nonblank_string))
                {
                    return Err(invalid(&format!(
                        "entry {} must have nonempty string category and threshold fields",
                        index + 1
                    )));
                }
            }
            Ok(Cow::Borrowed(safety))
        }
        Value::Object(categories) => {
            if categories.iter().any(|(category, threshold)| {
                category.trim().is_empty() || !nonblank_string(threshold)
            }) {
                return Err(invalid(
                    "must map nonempty categories to nonempty string thresholds",
                ));
            }
            Ok(Cow::Owned(Value::Array(
                categories.iter().map(|(category, threshold)| {
                    json!({"category": category, "threshold": threshold})
                }).collect(),
            )))
        }
        _ => Err(invalid(
            "must be a list of objects or a category-to-threshold map",
        )),
    }
}

/// Rig models selected for each engine operation.
#[derive(Debug)]
pub struct LlmModels {
    pub base: ModelSlot,
    pub retain: ModelSlot,
    pub reflect: ModelSlot,
    pub consolidation: ModelSlot,
    pub mental_model_refresh: ModelSlot,
    pub vlm: ModelSlot,
}

impl LlmModels {
    /// Resolve the configured operation slots without sending model requests.
    ///
    /// # Errors
    /// Returns a configuration error for an invalid or unsupported slot.
    pub fn from_config(config: &HindsightConfig) -> Result<Self> {
        let mut builder = ModelBuilder::new(config.llm_gemini_safety_settings.as_ref());
        let mut slot = |operation: LlmOperation| {
            ModelSlot::build(config.llm_slot(operation), &mut builder).map_err(
                |error| match error {
                    Error::BadRequest(message) => {
                        Error::BadRequest(format!("{} LLM slot: {message}", operation.name()))
                    }
                    other => other,
                },
            )
        };
        Ok(Self {
            base: slot(LlmOperation::Base)?,
            retain: slot(LlmOperation::Retain)?,
            reflect: slot(LlmOperation::Reflect)?,
            consolidation: slot(LlmOperation::Consolidation)?,
            mental_model_refresh: slot(LlmOperation::MentalModelRefresh)?,
            vlm: slot(LlmOperation::Vlm)?,
        })
    }
}

/// A configured Rig model and defaults for constructing its requests.
///
/// The `none` provider has no model. Calls, replies, errors, and streaming
/// are otherwise handled by Rig (D-043).
pub struct ModelSlot {
    model: SlotModel,
    provider: LlmProvider,
    vision: Option<bool>,
    temperature: Option<f64>,
    max_tokens: Option<u64>,
    options: GenerationOptions,
    provider_options: ProviderOptions,
    additional_params: Option<Value>,
}

enum SlotModel {
    Disabled,
    Completion(DynModel<Completion>),
    Gemini {
        completion: DynModel<Completion>,
        cache: Model<CachedContents>,
    },
}

impl std::fmt::Debug for ModelSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelSlot")
            .field("provider", &self.provider)
            .field("configured", &self.model().is_some())
            .finish_non_exhaustive()
    }
}

impl ModelSlot {
    /// Build the Rig endpoint for one resolved configuration slot.
    ///
    /// # Errors
    /// Rejects unsupported providers and invalid settings.
    pub fn new(config: &LlmSlotConfig, gemini_safety: Option<&Value>) -> Result<Self> {
        Self::build(config, &mut ModelBuilder::new(gemini_safety))
    }

    fn build(config: &LlmSlotConfig, builder: &mut ModelBuilder<'_>) -> Result<Self> {
        let timeouts = config.validate()?;
        let mut params = request_params(config, builder)?;
        let mut options = GenerationOptions::default();
        options.service_tier = service_tier(config, &mut params)?;
        options.reasoning = config
            .reasoning_effort
            .as_deref()
            .map(reasoning)
            .transpose()?;
        // OpenAI-shaped gateways vary in which portable options they recognize.
        options.on_unsupported = Some(OnUnsupported::Ignore);
        let provider_options = provider_options(config)?;
        let model = connect(config, timeouts, builder)?;
        Ok(Self {
            model,
            provider: config.provider,
            vision: config.vision,
            temperature: config.temperature,
            // Anthropic Messages requires a token cap. Keep Python's default.
            max_tokens: (config.provider == LlmProvider::Anthropic).then_some(64_000),
            options,
            provider_options,
            additional_params: (!params.is_empty()).then_some(Value::Object(params)),
        })
    }

    /// The resolved provider for this slot.
    #[must_use]
    pub const fn provider(&self) -> LlmProvider {
        self.provider
    }

    /// The configured override for vision support, if one was provided.
    #[must_use]
    pub const fn vision(&self) -> Option<bool> {
        self.vision
    }

    /// The native Rig completion model, if this slot is enabled.
    #[must_use]
    pub fn model(&self) -> Option<&DynModel<Completion>> {
        match &self.model {
            SlotModel::Disabled => None,
            SlotModel::Completion(model)
            | SlotModel::Gemini {
                completion: model, ..
            } => Some(model),
        }
    }

    /// Get Rig's cached-content resource using this slot's Gemini client.
    #[must_use]
    pub fn gemini_cached_contents(&self) -> Option<&Model<CachedContents>> {
        if let SlotModel::Gemini { cache, .. } = &self.model {
            Some(cache)
        } else {
            None
        }
    }

    /// Create a native Rig request with this slot's configured defaults.
    /// The caller may customize it before passing it to `model.call`.
    #[must_use]
    pub fn request(&self, prompt: impl Into<Message>) -> CompletionRequest {
        CompletionRequest::new(prompt)
            .temperature(self.temperature)
            .max_tokens(self.max_tokens)
            .options(self.options.clone())
            .provider_options(self.provider_options.clone())
            .additional_params(self.additional_params.clone())
    }
}

fn connect(
    config: &LlmSlotConfig,
    timeouts: LlmTimeouts,
    builder: &mut ModelBuilder<'_>,
) -> Result<SlotModel> {
    use LlmProvider as P;

    let provider = config.provider;
    let model = config.model.trim();
    if model.is_empty() && !matches!(provider, P::None | P::Mock | P::VertexAi) {
        return Err(Error::BadRequest(
            "The LLM model name (MODEL) must be nonempty".into(),
        ));
    }
    let key = config.api_key.as_deref().unwrap_or_default();
    let transports = &mut builder.http;
    let (default_endpoint, dialect) = match provider {
        P::None => return Ok(SlotModel::Disabled),
        P::Mock => {
            return Err(Error::BadRequest(
                "The mock LLM is test-only. Configure a fixture endpoint or use the none provider"
                    .into(),
            ));
        } // D-046
        P::VertexAi => {
            #[cfg(feature = "vertexai")]
            return builder.vertex.model(config).map(SlotModel::Completion);
            #[cfg(not(feature = "vertexai"))]
            return Err(Error::BadRequest(
                "Vertex AI requires the hs-models/vertexai Cargo feature".into(),
            )); // D-047
        }
        P::Gemini => {
            let (base, transport) =
                transports.connect(config, timeouts, Some(GEMINI_API_BASE_URL))?;
            let client = GeminiConfig::new(key)
                .with_base_url(base)
                .connect(transport);
            return Ok(SlotModel::Gemini {
                completion: client.completion(model).erase(),
                cache: client.cached_contents(),
            });
        }
        P::Anthropic => return builder.anthropic(config, timeouts, key, model),
        P::Ollama => {
            let (base, client) =
                transports.connect(config, timeouts, Some("http://localhost:11434"))?;
            return Ok(SlotModel::Completion(
                OllamaConfig::new()
                    .with_base_url(base)
                    .with_api_key(key)
                    .connect(client)
                    .native_completion(model)
                    .erase(),
            ));
        }
        P::OpenAi | P::OpenAiResponses => (Some(OPENAI_API_BASE_URL), &wire::OPENAI),
        P::Groq => dialect_endpoint(&wire::GROQ),
        P::Minimax => dialect_endpoint(&wire::MINIMAX),
        P::DeepSeek => dialect_endpoint(&wire::DEEPSEEK),
        P::OpenRouter => dialect_endpoint(&wire::OPENROUTER),
        P::Zai => dialect_endpoint(&wire::ZAI_CODING),
        P::Requesty => (Some("https://router.requesty.ai/v1"), &wire::OPENAI),
        P::OpenCodeGo => (Some("https://opencode.ai/zen/go/v1"), &wire::OPENAI),
        P::Atlas => (Some("https://api.atlascloud.ai/v1"), &wire::OPENAI),
        P::Meta => (Some("https://api.meta.ai/v1"), &wire::OPENAI),
        P::Volcano => (
            Some("https://ark.cn-beijing.volces.com/api/v3"),
            &wire::OPENAI,
        ),
        P::Fireworks => (Some("https://api.fireworks.ai/inference/v1"), &wire::OPENAI),
        P::LlamaCpp => (None, &wire::LLAMACPP), // D-018: external server only.
        P::OllamaCloud => (Some("https://ollama.com/v1"), &wire::OLLAMA),
        P::LmStudio => (Some("http://localhost:1234/v1"), &wire::OPENAI),
        P::Bedrock | P::LiteLlm => (None, &wire::OPENAI),
    };
    let (base, transport) = transports.connect(config, timeouts, default_endpoint)?;
    let mut rig = OpenAIConfig::with_key(dialect, key).with_base_url(base);
    if key.is_empty() {
        rig.auth = wire::Auth::OptionalBearer;
    }
    let client = rig.connect(transport);
    Ok(SlotModel::Completion(if provider == P::OpenAiResponses {
        let mut model = client.responses(model);
        model.wire = model.wire.with_store(false);
        model.erase()
    } else {
        client.chat(model).erase()
    }))
}

const fn dialect_endpoint(
    dialect: &'static wire::Dialect,
) -> (Option<&'static str>, &'static wire::Dialect) {
    (Some(dialect.base_url), dialect)
}

fn request_params(config: &LlmSlotConfig, builder: &mut ModelBuilder<'_>) -> Result<JsonObject> {
    let mut params = config.extra_body.clone().unwrap_or_default();
    if matches!(config.provider, LlmProvider::Gemini | LlmProvider::VertexAi)
        && !params.contains_key("safetySettings")
        && let Some(safety) = builder.gemini_safety()?
    {
        params.insert("safetySettings".into(), safety.clone());
    }
    Ok(params)
}

fn provider_options(config: &LlmSlotConfig) -> Result<ProviderOptions> {
    let mut options = ProviderOptions::default();
    if config.provider == LlmProvider::Ollama
        && let Some(num_ctx) = config.ollama_num_ctx
    {
        let num_ctx = u32::try_from(num_ctx)
            .ok()
            .filter(|&size| size > 0)
            .ok_or_else(|| {
                Error::BadRequest(
                    "Ollama num_ctx (OLLAMA_NUM_CTX) must be a positive integer".into(),
                )
            })?;
        if config
            .extra_body
            .as_ref()
            .and_then(|params| params.get("options"))
            .is_some_and(|raw| !raw.is_object())
        {
            return Err(Error::BadRequest(
                "Ollama extra body options (EXTRA_BODY) must be an object".into(),
            ));
        }
        options = options.set(OllamaOptions::default().num_ctx(num_ctx));
    }
    Ok(options)
}

fn reasoning(value: &str) -> Result<Reasoning> {
    Ok(match value {
        "none" | "off" => Reasoning::Off,
        effort => {
            if let Ok(tokens) = effort.parse::<u32>() {
                Reasoning::Budget { tokens }
            } else {
                let effort: Effort = serde_json::from_value(json!(effort)).map_err(|_| {
                    Error::BadRequest(
                        "Invalid LLM reasoning effort for Rig (REASONING_EFFORT)".into(),
                    )
                })?;
                Reasoning::Effort(effort)
            }
        }
    })
}

fn service_tier(config: &LlmSlotConfig, params: &mut JsonObject) -> Result<Option<ServiceTier>> {
    use LlmProvider as P;
    let (setting, tier) = match config.provider {
        P::OpenAi | P::OpenAiResponses => ("OPENAI_SERVICE_TIER", &config.openai_service_tier),
        P::Groq => ("GROQ_SERVICE_TIER", &config.groq_service_tier),
        P::Bedrock => ("BEDROCK_SERVICE_TIER", &config.bedrock_service_tier),
        P::Gemini => ("GEMINI_SERVICE_TIER", &config.gemini_service_tier),
        _ => return Ok(None),
    };
    match tier.as_deref() {
        None => Ok(None),
        Some("on_demand" | "reserved") if matches!(config.provider, P::Groq | P::Bedrock) => {
            params.entry("service_tier").or_insert_with(|| json!(tier));
            Ok(None)
        }
        Some(tier) => serde_json::from_value(json!(tier)).map(Some).map_err(|_| {
            Error::BadRequest(format!("Invalid LLM service tier for Rig ({setting})"))
        }),
    }
}
