use std::fmt;

use serde::Deserialize;

use super::{
    HindsightConfig,
    env::{ConfigEnv, EnvValue, invalid},
};
use crate::{Error, Result, types::JsonObject};

/// Resolved settings for a primary LLM and its optional numbered members.
#[derive(Clone, Deserialize)]
#[serde(default)]
pub struct LlmSlotConfig {
    pub provider: String,
    pub model: String,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub max_concurrent: i64,
    pub max_retries: i64,
    pub initial_backoff: f64,
    pub max_backoff: f64,
    pub timeout: f64,
    pub connect_timeout: f64,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub extra_body: Option<JsonObject>,
    pub default_headers: Option<JsonObject>,
    pub cache_affinity: Option<String>,
    pub strict_schema: bool,
    pub vision: Option<bool>,
    pub members: Vec<LlmMemberConfig>,
    pub strategy: Option<LlmStrategy>,
}

impl Default for LlmSlotConfig {
    fn default() -> Self {
        Self {
            provider: "openai".into(),
            model: "gpt-6-luna".into(),
            api_key: None,
            base_url: None,
            max_concurrent: 32,
            max_retries: 3,
            initial_backoff: 1.0,
            max_backoff: 60.0,
            timeout: 120.0,
            connect_timeout: 10.0,
            temperature: Some(0.0),
            reasoning_effort: None,
            extra_body: None,
            default_headers: None,
            cache_affinity: None,
            strict_schema: false,
            vision: None,
            members: Vec::new(),
            strategy: None,
        }
    }
}

impl fmt::Debug for LlmSlotConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmSlotConfig")
            .field("max_concurrent", &self.max_concurrent)
            .field("timeout", &self.timeout)
            .field("member_count", &self.members.len())
            .finish_non_exhaustive()
    }
}

/// One additional provider in a numbered LLM chain.
#[derive(Clone, Deserialize)]
pub struct LlmMemberConfig {
    pub provider: String,
    pub model: String,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub reasoning_effort: Option<String>,
    pub extra_body: Option<JsonObject>,
    pub default_headers: Option<JsonObject>,
    pub cache_affinity: Option<String>,
    pub timeout: Option<f64>,
    pub max_retries: Option<i64>,
    pub bedrock_service_tier: Option<String>,
    pub gemini_service_tier: Option<String>,
    pub vertexai_project_id: Option<String>,
    pub vertexai_region: Option<String>,
    pub vertexai_service_account_key: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LlmStrategyMode {
    Failover,
    RoundRobin,
    Metadata,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmMetadataRoute {
    pub key: String,
    pub value: String,
    pub member: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmStrategy {
    pub mode: LlmStrategyMode,
    pub weights: Option<Vec<usize>>,
    pub routes: Option<Vec<LlmMetadataRoute>>,
    #[serde(default = "default_cooldown_seconds")]
    pub cooldown_seconds: u64,
}
const fn default_cooldown_seconds() -> u64 {
    60
}

pub(super) const RETAIN_TEMPERATURE: Option<f64> = Some(0.1);
pub(super) const REFLECT_TEMPERATURE: Option<f64> = Some(0.9);
pub(super) const REFLECT_TIMEOUT: f64 = 30.0;

pub(super) fn load_slots(config: &mut HindsightConfig, env: &mut ConfigEnv) -> Result<()> {
    let reflect_inherits_timeout = env.raw("LLM_TIMEOUT").filter(|raw| !raw.is_empty());
    if let Some(raw) = reflect_inherits_timeout.as_deref() {
        config.llm.timeout = <f64 as EnvValue>::parse(raw).ok_or_else(|| invalid("LLM_TIMEOUT"))?;
    }

    let temperature = env
        .raw("LLM_TEMPERATURE")
        .map(|raw| parse_temperature(&raw, "LLM_TEMPERATURE"))
        .transpose()?;
    let mut base = read_slot(env, "LLM_", config.llm.clone())?;
    base.temperature = temperature.unwrap_or(base.temperature);

    let mut reflect_default = base.clone();
    if reflect_inherits_timeout.is_none() {
        reflect_default.timeout = REFLECT_TIMEOUT;
    }
    config.retain_llm = read_slot(env, "RETAIN_LLM_", base.clone())?;
    config.reflect_llm = read_slot(env, "REFLECT_LLM_", reflect_default)?;
    config.consolidation_llm = read_slot(env, "CONSOLIDATION_LLM_", base.clone())?;
    config.mental_model_refresh_llm = read_slot(env, "MENTAL_MODEL_REFRESH_LLM_", base.clone())?;
    config.vlm = read_slot(env, "VLM_", base.clone())?;

    config.retain_llm.temperature =
        operation_temperature(env, "RETAIN", temperature.unwrap_or(RETAIN_TEMPERATURE))?;
    config.reflect_llm.temperature =
        operation_temperature(env, "REFLECT", temperature.unwrap_or(REFLECT_TEMPERATURE))?;
    config.consolidation_llm.temperature =
        operation_temperature(env, "CONSOLIDATION", base.temperature)?;
    config.mental_model_refresh_llm.temperature = operation_temperature(
        env,
        "MENTAL_MODEL_REFRESH",
        config.consolidation_llm.temperature,
    )?;
    config.llm = base;
    Ok(())
}

fn operation_temperature(
    env: &mut ConfigEnv,
    operation: &str,
    fallback: Option<f64>,
) -> Result<Option<f64>> {
    let key = format!("LLM_TEMPERATURE_{operation}");
    env.raw(&key)
        .map_or(Ok(fallback), |raw| parse_temperature(&raw, &key))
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
        .filter(|value| (0.0..=2.0).contains(value))
        .map(Some)
        .ok_or_else(|| invalid(key))
}

// Shared suffixes feed primary slots, numbered members, and the reference docs.
macro_rules! llm_settings {
    (
        shared_options { $($option:ident, $option_key:literal, $option_doc:literal;)* }
        shared_limits { $($limit:ident, $limit_key:literal, $limit_doc:literal;)* }
        slot_options { $($slot_option:ident, $slot_option_key:literal, $slot_option_doc:literal;)* }
        slot_limits { $($slot_limit:ident, $slot_limit_key:literal, $slot_limit_doc:literal;)* }
        member_options { $($member_option:ident, $member_option_key:literal;)* }
    ) => {
        fn load_slot_settings(env: &mut ConfigEnv, prefix: &str, slot: &mut LlmSlotConfig) -> Result<()> {
            $(if let Some(value) = read_setting(env, prefix, $option_key)? {
                slot.$option = Some(value);
            })*
            $(if let Some(value) = read_setting(env, prefix, $slot_option_key)? {
                slot.$slot_option = Some(value);
            })*
            $(if let Some(value) = read_setting(env, prefix, $limit_key)? {
                slot.$limit = value;
            })*
            $(if let Some(value) = read_setting(env, prefix, $slot_limit_key)? {
                slot.$slot_limit = value;
            })*
            Ok(())
        }

        fn load_member_settings(
            env: &mut ConfigEnv,
            prefix: &str,
            provider: String,
            model: String,
            api_key: Option<String>,
        ) -> Result<LlmMemberConfig> {
            Ok(LlmMemberConfig {
                provider,
                model,
                api_key,
                $($option: read_setting(env, prefix, $option_key)?,)*
                $($limit: read_setting(env, prefix, $limit_key)?,)*
                $($member_option: read_setting(env, prefix, $member_option_key)?,)*
            })
        }

        pub(super) fn documented_slot_settings(
            defaults: &LlmSlotConfig,
        ) -> serde_json::Result<Vec<(&'static str, &'static str, serde_json::Value)>> {
            Ok(vec![
                ("PROVIDER", "LLM provider", serde_json::to_value(&defaults.provider)?),
                ("MODEL", "Model name. Unset uses the provider default", serde_json::Value::Null),
                $(($option_key, $option_doc, serde_json::to_value(&defaults.$option)?),)*
                $(($slot_option_key, $slot_option_doc, serde_json::to_value(&defaults.$slot_option)?),)*
                $(($limit_key, $limit_doc, serde_json::to_value(&defaults.$limit)?),)*
                $(($slot_limit_key, $slot_limit_doc, serde_json::to_value(&defaults.$slot_limit)?),)*
                ("STRICT_SCHEMA", "Request strict structured output", serde_json::to_value(defaults.strict_schema)?),
                ("TEMPERATURE", "Override operation temperature", serde_json::Value::Null),
                ("STRATEGY", "JSON routing strategy", serde_json::Value::Null),
            ])
        }
    }
}

llm_settings! {
    shared_options {
        base_url, "BASE_URL", "Provider endpoint";
        reasoning_effort, "REASONING_EFFORT", "Provider reasoning setting";
        extra_body, "EXTRA_BODY", "Additional JSON request settings";
        default_headers, "DEFAULT_HEADERS", "JSON object of HTTP headers";
        cache_affinity, "CACHE_AFFINITY", "Provider cache routing mode";
    }
    shared_limits {
        timeout, "TIMEOUT", "Request deadline in seconds";
        max_retries, "MAX_RETRIES", "Request retry limit";
    }
    slot_options {
        api_key, "API_KEY", "Provider credential";
        vision, "VISION", "Override vision support";
    }
    slot_limits {
        max_concurrent, "MAX_CONCURRENT", "Concurrent requests";
        initial_backoff, "INITIAL_BACKOFF", "Initial retry delay in seconds";
        max_backoff, "MAX_BACKOFF", "Maximum retry delay in seconds";
        connect_timeout, "CONNECT_TIMEOUT", "Connection deadline in seconds";
    }
    member_options {
        bedrock_service_tier, "BEDROCK_SERVICE_TIER";
        gemini_service_tier, "GEMINI_SERVICE_TIER";
        vertexai_project_id, "VERTEXAI_PROJECT_ID";
        vertexai_region, "VERTEXAI_REGION";
        vertexai_service_account_key, "VERTEXAI_SERVICE_ACCOUNT_KEY";
    }
}

fn read_slot(env: &mut ConfigEnv, prefix: &str, mut slot: LlmSlotConfig) -> Result<LlmSlotConfig> {
    let provider = read_setting::<String>(env, prefix, "PROVIDER")?;
    let model = read_setting::<String>(env, prefix, "MODEL")?;
    if let Some(provider) = provider {
        slot.provider = supported_provider(&provider)?;
        default_model(&slot.provider).clone_into(&mut slot.model);
    }
    if let Some(model) = model {
        slot.model = model;
    }
    load_slot_settings(env, prefix, &mut slot)?;
    let strict_key = match prefix {
        "LLM_" => "LLM_STRICT_SCHEMA".to_owned(),
        "VLM_" => "VLM_STRICT_SCHEMA".to_owned(),
        _ => format!("LLM_STRICT_SCHEMA_{}", prefix.trim_end_matches("_LLM_")),
    };
    slot.strict_schema = env.take(&strict_key)?.unwrap_or(slot.strict_schema);

    let members = read_members(env, prefix)?;
    if !members.is_empty() {
        slot.members = members;
    }
    let strategy_key = format!("{prefix}STRATEGY");
    if let Some(strategy) = env.take::<Option<LlmStrategy>>(&strategy_key)?.flatten() {
        validate_strategy(&strategy, &strategy_key)?;
        slot.strategy = Some(strategy);
    }
    if slot.max_concurrent < 1
        || slot.max_retries < 0
        || slot.timeout <= 0.0
        || slot.connect_timeout <= 0.0
        || slot.initial_backoff < 0.0
        || slot.max_backoff < 0.0
    {
        return Err(Error::BadRequest(format!(
            "Invalid concurrency, retry, or time limit in {prefix} settings"
        )));
    }
    Ok(slot)
}

fn read_members(env: &mut ConfigEnv, prefix: &str) -> Result<Vec<LlmMemberConfig>> {
    let mut members = Vec::new();
    for index in 1.. {
        let base = format!("{prefix}{index}_");
        let Some(provider) = read_setting::<String>(env, &base, "PROVIDER")? else {
            break;
        };
        let provider = supported_provider(&provider)?;
        let api_key = read_setting(env, &base, "API_KEY")?;
        if api_key.is_none()
            && !matches!(
                provider.as_str(),
                "mock"
                    | "none"
                    | "ollama"
                    | "llamacpp"
                    | "lmstudio"
                    | "vertexai"
                    | "bedrock"
                    | "litellm"
            )
        {
            return Err(Error::BadRequest(format!(
                "HINDSIGHT_API_{base}API_KEY is required for provider {provider}"
            )));
        }
        let model = read_setting(env, &base, "MODEL")?
            .unwrap_or_else(|| default_model(&provider).to_owned());
        // The reference keeps member retry and timeout overrides optional, with
        // primary-slot bounds checked separately on the resolved slot.
        members.push(load_member_settings(env, &base, provider, model, api_key)?);
    }
    Ok(members)
}

fn read_setting<T: EnvValue>(env: &mut ConfigEnv, prefix: &str, suffix: &str) -> Result<Option<T>> {
    Ok(env
        .take::<Option<T>>(&format!("{prefix}{suffix}"))?
        .flatten())
}

fn validate_strategy(strategy: &LlmStrategy, key: &str) -> Result<()> {
    let weights_valid = strategy.weights.as_ref().is_none_or(|weights| {
        strategy.mode == LlmStrategyMode::RoundRobin && !weights.is_empty() && !weights.contains(&0)
    });
    let routes_valid = match &strategy.routes {
        Some(routes) => {
            strategy.mode == LlmStrategyMode::Metadata
                && !routes.is_empty()
                && routes.iter().all(|route| !route.key.is_empty())
        }
        None => strategy.mode != LlmStrategyMode::Metadata,
    };
    if !weights_valid || !routes_valid {
        return Err(invalid(key));
    }
    Ok(())
}

// D-002: authentication providers and SDKs omitted from the Rust server.
fn supported_provider(provider: &str) -> Result<String> {
    let provider = provider.trim().to_ascii_lowercase();
    match provider.as_str() {
        "openai" | "openai-responses" | "anthropic" | "gemini" | "groq" | "minimax"
        | "deepseek" | "zai" | "opencode-go" | "atlas" | "meta" | "ollama" | "ollama-cloud"
        | "llamacpp" | "lmstudio" | "vertexai" | "mock" | "none" | "litellm" | "bedrock"
        | "volcano" | "openrouter" | "requesty" | "fireworks" => Ok(provider),
        "openai-codex" | "chatgpt" | "claude-code" | "cursor" | "antigravity"
        | "github-copilot" | "nous" | "xai-oauth" | "litellm-sdk" | "litellmrouter" => {
            Err(Error::BadRequest(format!(
                "LLM provider {provider} is unsupported by Hindsight Rust"
            )))
        }
        _ => Err(Error::BadRequest("Unknown LLM provider".into())),
    }
}

// hindsight_api/config.py:1372, PROVIDER_DEFAULT_MODELS.
fn default_model(provider: &str) -> &'static str {
    match provider {
        "openai-responses" => "gpt-5.6",
        "anthropic" => "claude-haiku-5-5",
        "gemini" => "gemini-3.8-flash",
        "groq" => "openai/gpt-oss-120b",
        "minimax" => "MiniMax-M3",
        "deepseek" | "opencode-go" => "deepseek-v4-flash",
        "zai" => "glm-5.3-flash",
        "atlas" => "deepseek-ai/deepseek-v4-pro",
        "meta" => "muse-spark-1.3",
        "ollama" | "ollama-cloud" => "gemma3:12b",
        "llamacpp" => "gemma-4-e2b-it",
        "lmstudio" => "local-model",
        "vertexai" => "google/gemini-3.1-flash-lite",
        "mock" => "mock-model",
        "none" => "none",
        "bedrock" => "us.amazon.nova-2-lite-v1:0",
        "volcano" => "doubao-pro-32k",
        "openrouter" => "qwen/qwen3.5-9b",
        "requesty" => "openai/gpt-6-luna",
        "fireworks" => "accounts/fireworks/models/deepseek-v4-flash",
        _ => "gpt-6-luna",
    }
}
