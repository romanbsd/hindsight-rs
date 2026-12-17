use std::{fmt, str::FromStr, time::Duration};

use serde::Deserialize;

use super::{
    deserialize_present,
    env::{ConfigEnv, EnvValue, invalid},
};
use crate::{Error, Result, types::JsonObject};

/// Default API base URL for `OpenAI` Chat Completions and Responses.
pub const OPENAI_API_BASE_URL: &str = "https://api.openai.com/v1";
/// Default API base URL for the Gemini Developer API.
pub const GEMINI_API_BASE_URL: &str = "https://generativelanguage.googleapis.com";

macro_rules! llm_providers {
    ($($variant:ident => $name:literal, $model:literal;)*) => {
        /// Provider names accepted by the LLM configuration.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum LlmProvider { $($variant,)* }

        impl LlmProvider {
            /// Canonical spelling for configuration and diagnostics.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $name,)* }
            }

            /// Model selected when this provider is configured without a model ID.
            #[must_use]
            pub const fn default_model(self) -> &'static str {
                match self { $(Self::$variant => $model,)* }
            }
        }

        impl FromStr for LlmProvider {
            type Err = Error;

            fn from_str(value: &str) -> Result<Self> {
                let value = value.trim().to_ascii_lowercase();
                match value.as_str() {
                    $($name => Ok(Self::$variant),)*
                    // D-002: upstream authentication providers and SDKs omitted here.
                    "openai-codex" | "chatgpt" | "claude-code" | "cursor" | "antigravity"
                    | "github-copilot" | "nous" | "xai-oauth" | "litellm-sdk" | "litellmrouter" => {
                        Err(Error::BadRequest(format!("LLM provider {value} is unsupported by Hindsight Rust")))
                    }
                    _ => Err(Error::BadRequest("Unknown LLM provider".into())),
                }
            }
        }
    };
}

// Model defaults come from the reference's PROVIDER_DEFAULT_MODELS.
llm_providers! {
    OpenAi => "openai", "gpt-6-luna";
    OpenAiResponses => "openai-responses", "gpt-5.6";
    Anthropic => "anthropic", "claude-haiku-5-5";
    Gemini => "gemini", "gemini-3.8-flash";
    Groq => "groq", "openai/gpt-oss-120b";
    Minimax => "minimax", "MiniMax-M3";
    DeepSeek => "deepseek", "deepseek-v4-flash";
    Zai => "zai", "glm-5.3-flash";
    OpenCodeGo => "opencode-go", "deepseek-v4-flash";
    Atlas => "atlas", "deepseek-ai/deepseek-v4-pro";
    Meta => "meta", "muse-spark-1.3";
    Ollama => "ollama", "gemma3:12b";
    OllamaCloud => "ollama-cloud", "gemma3:12b";
    LlamaCpp => "llamacpp", "gemma-4-e2b-it";
    LmStudio => "lmstudio", "local-model";
    VertexAi => "vertexai", "google/gemini-3.1-flash-lite";
    Mock => "mock", "mock-model";
    None => "none", "none";
    LiteLlm => "litellm", "gpt-6-luna";
    Bedrock => "bedrock", "us.amazon.nova-2-lite-v1:0";
    Volcano => "volcano", "doubao-pro-32k";
    OpenRouter => "openrouter", "qwen/qwen3.5-9b";
    Requesty => "requesty", "openai/gpt-6-luna";
    Fireworks => "fireworks", "accounts/fireworks/models/deepseek-v4-flash";
}

impl<'de> Deserialize<'de> for LlmProvider {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

impl LlmProvider {
    /// Normalize the full HTTP destination used for model requests and credential inheritance.
    ///
    /// # Errors
    /// Rejects invalid URLs, non-HTTP schemes, user info, queries, and fragments.
    pub fn http_endpoint(self, address: &str) -> Result<url::Url> {
        let invalid = || {
            Error::BadRequest(
            "The LLM base URL (BASE_URL) must be an HTTP(S) origin and path without credentials, query, or fragment".into(),
        )
        };
        let mut url = url::Url::parse(address.trim()).map_err(|_| invalid())?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(invalid());
        }
        let path = url.path().trim_end_matches('/');
        let path = match self {
            Self::LmStudio if path.is_empty() => "/v1",
            Self::Ollama => path
                .strip_suffix("/v1")
                .unwrap_or(path)
                .trim_end_matches('/'),
            _ => path,
        };
        if path != url.path() {
            let path = path.to_owned();
            url.set_path(&path);
        }
        Ok(url)
    }
}

// The slot shape, defaults, environment loader, and generated reference share these rows.
macro_rules! llm_settings {
    (
        options { $($option:ident: $option_ty:ty, $option_key:literal, $option_doc:literal;)* }
        limits { $($limit:ident: $limit_ty:ty = $limit_default:expr, $limit_key:literal, $limit_doc:literal;)* }
    ) => {
        /// Resolved settings for a single LLM provider and model.
        #[derive(Clone)]
        pub struct LlmSlotConfig {
            pub model: String,
            pub provider: LlmProvider,
            pub base_url: Option<String>,
            pub temperature: Option<f64>,
            pub strict_schema: bool,
            $(pub $option: Option<$option_ty>,)*
            $(pub $limit: $limit_ty,)*
        }

        #[derive(Default, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        pub(super) struct LlmSlotOverrides {
            #[serde(deserialize_with = "deserialize_model")]
            model: Option<String>,
            #[serde(deserialize_with = "deserialize_present")]
            provider: Option<LlmProvider>,
            #[serde(deserialize_with = "deserialize_present")]
            base_url: Option<Option<String>>,
            #[serde(deserialize_with = "deserialize_present")]
            temperature: Option<Option<f64>>,
            #[serde(deserialize_with = "deserialize_present")]
            strict_schema: Option<bool>,
            $(#[serde(deserialize_with = "deserialize_present")] $option: Option<Option<$option_ty>>,)*
            $(#[serde(deserialize_with = "deserialize_present")] $limit: Option<$limit_ty>,)*
        }

        impl Default for LlmSlotConfig {
            fn default() -> Self {
                Self {
                    provider: LlmProvider::OpenAi,
                    model: LlmProvider::OpenAi.default_model().into(),
                    base_url: None,
                    temperature: Some(0.0),
                    strict_schema: false,
                    $($option: None,)*
                    $($limit: $limit_default,)*
                }
            }
        }

        impl LlmSlotOverrides {
            fn apply(self, mut slot: LlmSlotConfig) -> LlmSlotConfig {
                if let Some(provider) = self.provider {
                    slot.select_provider(provider);
                }
                if let Some(model) = self.model {
                    slot.model = model;
                }
                if let Some(base_url) = self.base_url {
                    slot.select_endpoint(base_url);
                }
                slot.temperature = self.temperature.unwrap_or(slot.temperature);
                slot.strict_schema = self.strict_schema.unwrap_or(slot.strict_schema);
                $(if let Some(value) = self.$option { slot.$option = value; })*
                $(if let Some(value) = self.$limit { slot.$limit = value; })*
                slot
            }

            fn from_env(env: &mut ConfigEnv, operation: LlmOperation) -> Result<Self> {
                let prefix = operation.env_prefix();
                reject_routing(env, prefix)?;
                let provider = read_setting::<String>(env, prefix, "PROVIDER")?
                    .map(|provider| provider.parse()).transpose()?;
                let temperature = operation.temperature_key()
                    .and_then(|key| env.raw(key).map(|raw| parse_temperature(&raw, key)))
                    .transpose()?;
                Ok(Self {
                    provider,
                    model: read_setting(env, prefix, "MODEL")?,
                    base_url: read_setting(env, prefix, "BASE_URL")?.map(Some),
                    temperature,
                    strict_schema: env.take(operation.strict_schema_key())?,
                    $($option: read_setting(env, prefix, $option_key)?.map(Some),)*
                    $($limit: read_setting(env, prefix, $limit_key)?,)*
                })
            }
        }

        pub(super) fn documented_slot_settings(
            defaults: &LlmSlotConfig,
        ) -> serde_json::Result<Vec<(&'static str, &'static str, serde_json::Value)>> {
            Ok(vec![
                ("PROVIDER", "LLM provider", serde_json::Value::from(defaults.provider.as_str())),
                ("MODEL", "Model name. Unset uses the provider default", serde_json::Value::Null),
                ("BASE_URL", "Provider endpoint", serde_json::to_value(&defaults.base_url)?),
                $(($option_key, $option_doc, serde_json::to_value(&defaults.$option)?),)*
                $(($limit_key, $limit_doc, serde_json::to_value(&defaults.$limit)?),)*
                ("STRICT_SCHEMA", "Legacy schema preference. Rig requests select their own output schema", serde_json::to_value(defaults.strict_schema)?),
                ("TEMPERATURE", "Override operation temperature", serde_json::Value::Null),
            ])
        }
    }
}

llm_settings! {
    options {
        reasoning_effort: String, "REASONING_EFFORT", "Provider reasoning setting";
        extra_body: JsonObject, "EXTRA_BODY", "Additional JSON request settings";
        default_headers: JsonObject, "DEFAULT_HEADERS", "JSON object of HTTP headers";
        cache_affinity: String, "CACHE_AFFINITY", "Legacy cache affinity setting. Direct Rig calls use native provider caching";
        groq_service_tier: String, "GROQ_SERVICE_TIER", "Groq processing tier";
        openai_service_tier: String, "OPENAI_SERVICE_TIER", "OpenAI processing tier";
        bedrock_service_tier: String, "BEDROCK_SERVICE_TIER", "Bedrock processing tier";
        gemini_service_tier: String, "GEMINI_SERVICE_TIER", "Gemini processing tier";
        ollama_num_ctx: i64, "OLLAMA_NUM_CTX", "Native Ollama context window";
        vertexai_project_id: String, "VERTEXAI_PROJECT_ID", "Vertex AI project ID";
        vertexai_region: String, "VERTEXAI_REGION", "Vertex AI region";
        vertexai_service_account_key: String, "VERTEXAI_SERVICE_ACCOUNT_KEY", "Path to a Vertex AI service account JSON file";
        api_key: String, "API_KEY", "Provider credential";
        vision: bool, "VISION", "Override vision support";
    }
    limits {
        timeout: f64 = 120.0, "TIMEOUT", "Request deadline in seconds";
        max_retries: i64 = 3, "MAX_RETRIES", "Legacy retry limit. Direct Rig calls use the caller's retry policy";
        max_concurrent: i64 = 32, "MAX_CONCURRENT", "Legacy concurrency limit. Direct Rig calls leave concurrency to the caller";
        initial_backoff: f64 = 1.0, "INITIAL_BACKOFF", "Legacy initial retry delay in seconds";
        max_backoff: f64 = 60.0, "MAX_BACKOFF", "Legacy maximum retry delay in seconds";
        connect_timeout: f64 = 10.0, "CONNECT_TIMEOUT", "Connection deadline in seconds";
    }
}

impl<'de> Deserialize<'de> for LlmSlotConfig {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let slot = LlmSlotOverrides::deserialize(deserializer)?.apply(Self::default());
        slot.validate().map_err(serde::de::Error::custom)?;
        Ok(slot)
    }
}

fn deserialize_model<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error> {
    let model = String::deserialize(deserializer)?;
    if model.trim().is_empty() {
        return Err(serde::de::Error::custom(
            "The LLM model name must be nonempty",
        ));
    }
    Ok(Some(model))
}

/// Validated request and connection deadlines for a resolved LLM slot.
#[derive(Clone, Copy, Debug)]
pub struct LlmTimeouts {
    pub request: Duration,
    pub connect: Duration,
}

impl LlmSlotConfig {
    /// Resolve and normalize the slot's HTTP base URL using the provider default
    /// when no override is configured.
    ///
    /// # Errors
    /// Rejects missing or invalid destinations.
    pub fn http_endpoint(&self, default_endpoint: Option<&str>) -> Result<url::Url> {
        let address = self
            .base_url
            .as_deref()
            .filter(|url| !url.trim().is_empty())
            .or(default_endpoint)
            .ok_or_else(|| {
                Error::BadRequest("The LLM gateway requires a base URL (BASE_URL)".into())
            })?;
        self.provider.http_endpoint(address)
    }

    fn select_provider(&mut self, provider: LlmProvider) {
        if self.provider != provider {
            // D-048: changing providers resets connection and provider options.
            *self = Self {
                max_concurrent: self.max_concurrent,
                max_retries: self.max_retries,
                initial_backoff: self.initial_backoff,
                max_backoff: self.max_backoff,
                timeout: self.timeout,
                connect_timeout: self.connect_timeout,
                temperature: self.temperature,
                strict_schema: self.strict_schema,
                ..Self::default()
            };
        }
        self.provider = provider;
        provider.default_model().clone_into(&mut self.model);
    }

    fn select_endpoint(&mut self, base_url: Option<String>) {
        let same_endpoint = match (self.base_url.as_deref(), base_url.as_deref()) {
            (None, None) => true,
            (Some(previous), Some(next)) => {
                self.provider.http_endpoint(previous).is_ok_and(|previous| {
                    self.provider
                        .http_endpoint(next)
                        .is_ok_and(|next| next == previous)
                })
            }
            _ => false,
        };
        if !same_endpoint {
            // D-048: explicit credentials are required when the destination changes.
            self.api_key = None;
            self.default_headers = None;
            self.extra_body = None;
        }
        self.base_url = base_url;
    }

    /// Validate numeric slot settings and return its resolved deadlines.
    ///
    /// # Errors
    /// Identifies the invalid setting without exposing its value.
    pub fn validate(&self) -> Result<LlmTimeouts> {
        self.validated_limits()
            .map_err(|setting| Error::BadRequest(format!("Invalid LLM setting ({setting})")))
    }

    fn validated_limits(&self) -> std::result::Result<LlmTimeouts, &'static str> {
        for (setting, valid) in [
            (
                "TEMPERATURE",
                self.temperature.is_none_or(valid_temperature),
            ),
            ("MAX_CONCURRENT", self.max_concurrent >= 1),
            ("MAX_RETRIES", self.max_retries >= 0),
            (
                "INITIAL_BACKOFF",
                self.initial_backoff.is_finite() && self.initial_backoff >= 0.0,
            ),
            (
                "MAX_BACKOFF",
                self.max_backoff.is_finite() && self.max_backoff >= 0.0,
            ),
        ] {
            if !valid {
                return Err(setting);
            }
        }
        Ok(LlmTimeouts {
            request: deadline(self.timeout).ok_or("TIMEOUT")?,
            connect: deadline(self.connect_timeout).ok_or("CONNECT_TIMEOUT")?,
        })
    }
}

fn deadline(seconds: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|value| !value.is_zero())
}

fn valid_temperature(temperature: f64) -> bool {
    (0.0..=2.0).contains(&temperature)
}

impl fmt::Debug for LlmSlotConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmSlotConfig")
            .field("max_concurrent", &self.max_concurrent)
            .field("timeout", &self.timeout)
            .field("provider", &self.provider)
            .finish_non_exhaustive()
    }
}

const RETAIN_TEMPERATURE: Option<f64> = Some(0.1);
const REFLECT_TEMPERATURE: Option<f64> = Some(0.9);
const REFLECT_TIMEOUT: f64 = 30.0;

macro_rules! llm_slot_catalog {
    ($define:ident $($fields:tt)*) => {
        $define! {
            $($fields)*
            slots {
                Base: llm, "base", "LLM_", Some("LLM_TEMPERATURE"), "LLM_STRICT_SCHEMA";
                Retain: retain_llm, "retain", "RETAIN_LLM_", Some("LLM_TEMPERATURE_RETAIN"), "LLM_STRICT_SCHEMA_RETAIN";
                Reflect: reflect_llm, "reflect", "REFLECT_LLM_", Some("LLM_TEMPERATURE_REFLECT"), "LLM_STRICT_SCHEMA_REFLECT";
                Consolidation: consolidation_llm, "consolidation", "CONSOLIDATION_LLM_", Some("LLM_TEMPERATURE_CONSOLIDATION"), "LLM_STRICT_SCHEMA_CONSOLIDATION";
                MentalModelRefresh: mental_model_refresh_llm, "mental-model refresh", "MENTAL_MODEL_REFRESH_LLM_", Some("LLM_TEMPERATURE_MENTAL_MODEL_REFRESH"), "LLM_STRICT_SCHEMA_MENTAL_MODEL_REFRESH";
                Vlm: vlm, "vision", "VLM_", None, "VLM_STRICT_SCHEMA";
            }
        }
    };
}
pub(super) use llm_slot_catalog;

macro_rules! define_llm_slots {
    (slots { $($operation:ident: $slot:ident, $name:literal, $prefix:literal, $temperature:expr, $strict:literal;)* }) => {
        /// Engine operations that select an LLM configuration slot.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum LlmOperation { $($operation,)* }

        impl LlmOperation {
            pub(super) const ALL: &[Self] = &[$(Self::$operation,)*];

            /// Operation name for diagnostics.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self { $(Self::$operation => $name,)* }
            }

            pub(super) const fn env_prefix(self) -> &'static str {
                match self { $(Self::$operation => $prefix,)* }
            }

            pub(super) const fn temperature_key(self) -> Option<&'static str> {
                match self { $(Self::$operation => $temperature,)* }
            }

            pub(super) const fn strict_schema_key(self) -> &'static str {
                match self { $(Self::$operation => $strict,)* }
            }
        }

        #[derive(Default)]
        pub(super) struct LlmSlots<T> { $(pub(super) $slot: T,)* }

        impl LlmSlots<LlmSlotConfig> {
            pub(super) fn validate(&self) -> std::result::Result<(), (&'static str, &'static str)> {
                for (operation, slot) in [$((LlmOperation::$operation, &self.$slot),)*] {
                    slot.validated_limits()
                        .map_err(|setting| (operation.env_prefix(), setting))?;
                }
                Ok(())
            }
        }

        pub(super) fn load_slots(env: &mut ConfigEnv) -> Result<LlmSlots<LlmSlotConfig>> {
            let slots = LlmSlots {
                $($slot: LlmSlotOverrides::from_env(env, LlmOperation::$operation)?,)*
            }.resolve();
            slots
                .validate()
                .map_err(|(prefix, setting)| invalid(&format!("{prefix}{setting}")))?;
            Ok(slots)
        }
    };
}

llm_slot_catalog!(define_llm_slots);

impl LlmSlots<LlmSlotOverrides> {
    pub(super) fn resolve(self) -> LlmSlots<LlmSlotConfig> {
        let explicit_temperature = self.llm.temperature;
        let explicit_timeout = self.llm.timeout.is_some();
        let llm = self.llm.apply(LlmSlotConfig::default());
        let retain_llm = self.retain_llm.apply(LlmSlotConfig {
            temperature: explicit_temperature.unwrap_or(RETAIN_TEMPERATURE),
            ..llm.clone()
        });
        let reflect_llm = self.reflect_llm.apply(LlmSlotConfig {
            temperature: explicit_temperature.unwrap_or(REFLECT_TEMPERATURE),
            timeout: if explicit_timeout {
                llm.timeout
            } else {
                REFLECT_TIMEOUT
            },
            ..llm.clone()
        });
        let consolidation_llm = self.consolidation_llm.apply(llm.clone());
        let mental_model_refresh_llm = self.mental_model_refresh_llm.apply(LlmSlotConfig {
            temperature: consolidation_llm.temperature,
            ..llm.clone()
        });
        let vlm = self.vlm.apply(llm.clone());
        LlmSlots {
            llm,
            retain_llm,
            reflect_llm,
            consolidation_llm,
            mental_model_refresh_llm,
            vlm,
        }
    }
}

fn parse_temperature(raw: &str, key: &str) -> Result<Option<f64>> {
    let raw = raw.trim();
    if ["", "none", "default", "off", "unset"]
        .iter()
        .any(|value| raw.eq_ignore_ascii_case(value))
    {
        return Ok(None);
    }
    <f64 as EnvValue>::parse(raw)
        .filter(|&value| valid_temperature(value))
        .map(Some)
        .ok_or_else(|| invalid(key))
}

fn reject_routing(env: &mut ConfigEnv, prefix: &str) -> Result<()> {
    // D-044: direct Rig slots accept one model. Reject even sparse member keys.
    let error = |key: &str| {
        Error::BadRequest(format!(
            "HINDSIGHT_API_{key} configures LLM routing. Configure a gateway with HINDSIGHT_API_{prefix}BASE_URL instead"
        ))
    };
    let strategy = format!("{prefix}STRATEGY");
    if env
        .raw(&strategy)
        .is_some_and(|value| !value.is_empty() && value.trim() != "null")
    {
        return Err(error(&strategy));
    }
    for (key, _) in env.entries_with_prefix(prefix) {
        if let Some((index, _)) = key[prefix.len()..].split_once('_')
            && !index.is_empty()
            && index.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(error(key));
        }
    }
    Ok(())
}

fn read_setting<T: EnvValue>(env: &mut ConfigEnv, prefix: &str, suffix: &str) -> Result<Option<T>> {
    Ok(env
        .take::<Option<T>>(&format!("{prefix}{suffix}"))?
        .flatten())
}
