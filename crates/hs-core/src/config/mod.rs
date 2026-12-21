//! Environment configuration and tenant/bank overrides.

pub mod bank_template;
mod docs;
mod env;
mod llm;
mod resolver;
mod strategy;
mod validation;

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, OnceLock},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Result, tokens::Encoding, types::JsonObject};
use env::{ConfigEnv, EnvValue};

pub use docs::{ConfigField, ConfigSupport, render_config_docs};
pub use llm::{
    GEMINI_API_BASE_URL, LlmOperation, LlmProvider, LlmSlotConfig, LlmTimeouts, OPENAI_API_BASE_URL,
};
pub use resolver::{
    BankConfigMutation, BankConfigStore, BankConfigView, BankProfile, ConfigResolver,
    PreparedBankProfile, TenantConfigProvider, apply_strategy, normalize_config_key,
};
pub use strategy::RetainStrategies;
pub use validation::{MentalModelTrigger, RefreshMode, validate_mental_model_trigger};

/// Default dimension of the reference schema's embedding vectors.
pub const DEFAULT_EMBEDDING_DIMENSION: usize = 384;

/// Scope assignment for newly retained facts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ObservationScopes {
    Mode(ObservationScopeMode),
    Scopes(Vec<Vec<String>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationScopeMode {
    Combined,
    PerTag,
    AllCombinations,
    Shared,
}

/// Entity-label JSON is stored either as an array or in an attributes envelope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EntityLabels {
    List(Vec<Value>),
    Object(JsonObject),
}
impl EntityLabels {
    /// Return the label attribute definitions in either supported configuration form.
    #[must_use]
    pub fn groups(&self) -> &[Value] {
        match self {
            Self::List(groups) => groups,
            Self::Object(object) => object
                .get("attributes")
                .and_then(Value::as_array)
                .map_or(&[], Vec::as_slice),
        }
    }
}

// The field is present even when its value is null. Omitted fields keep their default.
fn deserialize_present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

// Keeping the field, default, env name, and override policy together makes it
// impossible to expose an infrastructure setting by forgetting a second filter.
macro_rules! config_fields {
    ($($fields:tt)*) => { llm::llm_slot_catalog!(define_config_fields $($fields)*); };
}

macro_rules! define_config_fields {
    (
        static_fields { $($static:ident: $static_ty:ty = $static_default:expr, $static_env:literal, $static_doc:literal $(, $static_validate:ident)?;)* }
        bank_fields { $($bank:ident: $bank_ty:ty = $bank_default:expr, $bank_env:literal, $bank_doc:literal $(, $bank_validate:ident)?;)* }
        slots { $($operation:ident: $slot:ident, $name:literal, $prefix:literal, $temperature:expr, $strict:literal;)* }
    ) => {
        /// Global server settings and defaults for bank-configurable settings.
        #[derive(Clone)]
        pub struct HindsightConfig {
            $(#[doc = $static_doc] pub $static: $static_ty,)*
            $(#[doc = $bank_doc] pub $bank: $bank_ty,)*
            pub recall_strategy_boosts: JsonObject,
            pub worker_slot_reservations: BTreeMap<String, i64>,
            pub worker_consolidation_bank_priority: BTreeMap<String, i64>,
            $(pub $slot: LlmSlotConfig,)*
        }

        #[derive(Deserialize)]
        #[serde(default)]
        struct HindsightConfigInput {
            $($static: $static_ty,)*
            $($bank: $bank_ty,)*
            recall_strategy_boosts: JsonObject,
            worker_slot_reservations: BTreeMap<String, i64>,
            worker_consolidation_bank_priority: BTreeMap<String, i64>,
            $($slot: llm::LlmSlotOverrides,)*
        }

        impl Default for HindsightConfigInput {
            fn default() -> Self {
                Self {
                    $($static: $static_default,)*
                    $($bank: $bank_default,)*
                    recall_strategy_boosts: JsonObject::new(),
                    worker_slot_reservations: BTreeMap::from([(
                        "consolidation".into(), env::CONSOLIDATION_RESERVED_SLOTS,
                    )]),
                    worker_consolidation_bank_priority: BTreeMap::new(),
                    $($slot: llm::LlmSlotOverrides::default(),)*
                }
            }
        }

        impl<'de> Deserialize<'de> for HindsightConfig {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
                let mut input = HindsightConfigInput::deserialize(deserializer)?;
                let slots = llm::LlmSlots {
                    $($slot: std::mem::take(&mut input.$slot),)*
                }.resolve();
                slots.validate().map_err(|(prefix, setting)| serde::de::Error::custom(
                    format_args!("Invalid LLM slot setting {prefix}{setting}"),
                ))?;
                Ok(Self::with_llm_slots(input, slots))
            }
        }

        /// The complete allowlist for bank and tenant overrides.
        pub const CONFIGURABLE_FIELDS: &[&str] = &[$(stringify!($bank)),*];

        fn validate_catalog_bank_field(key: &str, value: &Value) -> Result<()> {
            match key {
                $($(stringify!($bank) => validation::$bank_validate(key, value),)?) *
                _ => Ok(()),
            }
        }

        impl Default for HindsightConfig {
            fn default() -> Self {
                Self::with_llm_slots(HindsightConfigInput::default(), llm::LlmSlots::default().resolve())
            }
        }

        impl HindsightConfig {
            /// Resolved LLM settings for the selected engine operation.
            #[must_use]
            pub const fn llm_slot(&self, operation: LlmOperation) -> &LlmSlotConfig {
                match operation { $(LlmOperation::$operation => &self.$slot,)* }
            }

            fn with_llm_slots(input: HindsightConfigInput, slots: llm::LlmSlots<LlmSlotConfig>) -> Self {
                Self {
                    $($static: input.$static,)*
                    $($bank: input.$bank,)*
                    recall_strategy_boosts: input.recall_strategy_boosts,
                    worker_slot_reservations: input.worker_slot_reservations,
                    worker_consolidation_bank_priority: input.worker_consolidation_bank_priority,
                    $($slot: slots.$slot,)*
                }
            }

            fn load_fields(&mut self, env: &mut ConfigEnv) -> Result<()> {
                $(env.read_into($static_env, &mut self.$static)?;)*
                $(env.read_into($bank_env, &mut self.$bank)?;)*
                Ok(())
            }

            fn validate_static_fields(&self) -> Result<()> {
                $($(validation::$static_validate(stringify!($static), &self.$static)?;)?)*
                Ok(())
            }

            fn public_fields(&self, visible: impl Fn(&str) -> bool) -> Result<JsonObject> {
                let mut values = JsonObject::new();
                $(if visible(stringify!($bank)) {
                    values.insert(stringify!($bank).into(), serde_json::to_value(&self.$bank)
                        .map_err(anyhow::Error::from)?);
                })*
                Ok(values)
            }

        }

        #[derive(Clone, Default)]
        struct BankValues {
            $($bank: Option<$bank_ty>,)*
        }

        impl BankValues {
            fn is_empty(&self) -> bool {
                true $(&& self.$bank.is_none())*
            }

            fn set(&mut self, key: &str, value: &Value) -> Result<()> {
                match key {
                    $(stringify!($bank) => self.$bank = Some(decode_bank_value(key, value)?),)*
                    _ => return Err(crate::Error::BadRequest(format!("Unknown configurable field: {key}"))),
                }
                Ok(())
            }

            fn coerce(&mut self, key: &str, mut value: Value) -> Option<Value> {
                match key {
                    $(stringify!($bank) => {
                        let parsed = coerce_stored::<$bank_ty>(key, &mut value)?;
                        self.$bank = Some(parsed);
                    },)*
                    _ => return None,
                }
                Some(value)
            }

            fn apply(self, config: &mut HindsightConfig) {
                $(if let Some(value) = self.$bank {
                    config.$bank = value;
                })*
            }
        }

        /// Metadata for configuration fields declared in the main table.
        pub const CONFIG_FIELDS: &[ConfigField] = &[
            $(ConfigField::new(
                stringify!($static), $static_env, stringify!($static_ty), $static_doc, false,
                |config| serde_json::to_value(&config.$static),
            ),)*
            $(ConfigField::new(
                stringify!($bank), $bank_env, stringify!($bank_ty), $bank_doc, true,
                |config| serde_json::to_value(&config.$bank),
            ),)*
        ];
    }
}

include!("fields.rs");

impl fmt::Debug for HindsightConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HindsightConfig")
            .field("port", &self.port)
            .field("tokenizer_encoding", &self.tokenizer_encoding)
            .finish_non_exhaustive()
    }
}

impl HindsightConfig {
    /// Load defaults, an optional `.env` in the working directory, and
    /// `HINDSIGHT_API_*` environment variables, with process env taking priority.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or a known setting is invalid.
    pub fn from_env() -> Result<Self> {
        Self::load(ConfigEnv::from_process()?)
    }

    /// Load a deterministic set of environment entries over the compiled defaults.
    ///
    /// # Errors
    ///
    /// Returns an error if a known setting is invalid.
    pub fn from_env_vars<K, V>(vars: impl IntoIterator<Item = (K, V)>) -> Result<Self>
    where
        K: AsRef<str>,
        V: Into<String>,
    {
        let mut env = ConfigEnv::default();
        env.extend(vars);
        Self::load(env)
    }

    fn load(mut env: ConfigEnv) -> Result<Self> {
        let mut config =
            Self::with_llm_slots(HindsightConfigInput::default(), llm::load_slots(&mut env)?);
        config.load_fields(&mut env)?;
        config.recall_strategy_boosts = env::recall_boosts(&mut env)?;
        config.worker_slot_reservations = env::worker_reservations(&mut env)?;
        config.worker_consolidation_bank_priority = env::worker_priority(&mut env)?;
        let cohere_key = env.take::<Option<String>>("COHERE_API_KEY")?.flatten();
        if config.reranker_cohere_api_key.is_none() {
            config.reranker_cohere_api_key.clone_from(&cohere_key);
        }
        config.embeddings_cohere_api_key = config.embeddings_cohere_api_key.or(cohere_key);
        env.report_unknown();
        config.database_backend.make_ascii_lowercase();
        config.vector_extension.make_ascii_lowercase();
        config.text_search_extension.make_ascii_lowercase();
        config
            .text_search_extension_native_language
            .make_ascii_lowercase();
        config.recall_budget_function.make_ascii_lowercase();
        config.retain_extraction_mode.make_ascii_lowercase();
        config
            .extension_passthrough_headers
            .iter_mut()
            .for_each(|name| name.make_ascii_lowercase());
        validation::global(&config)?;
        Ok(config)
    }

    /// Resolve the configured `OpenAI` or Gemini embedding credential for the
    /// base URL the embedding client will use. Other providers resolve their
    /// credentials separately. An explicit embedding key takes precedence.
    /// An absent result leaves credential handling to that client.
    #[must_use]
    pub fn embedding_api_key(&self, base_url: &str) -> Option<&str> {
        let (provider, official_base, explicit) = match self.embeddings_provider.trim() {
            "openai" => (
                LlmProvider::OpenAi,
                OPENAI_API_BASE_URL,
                &self.embeddings_openai_api_key,
            ),
            "google" => (
                LlmProvider::Gemini,
                GEMINI_API_BASE_URL,
                &self.embeddings_gemini_api_key,
            ),
            _ => return None,
        };
        if let Some(key) = explicit.as_deref() {
            return Some(key);
        }
        // D-058: the same credential family and normalized destination must match.
        let same_provider = self.llm.provider == provider
            || (provider == LlmProvider::OpenAi
                && self.llm.provider == LlmProvider::OpenAiResponses);
        if !same_provider {
            return None;
        }
        let key = self.llm.api_key.as_deref()?;
        let llm_url = self.llm.http_endpoint(Some(official_base)).ok()?;
        (llm_url == provider.http_endpoint(base_url).ok()?).then_some(key)
    }
}

fn decode_bank_value<T: EnvValue>(key: &str, value: &Value) -> Result<T> {
    T::deserialize(value)
        .map_err(|_| crate::Error::BadRequest(format!("Invalid value type for {key}")))
}

fn coerce_stored<T: EnvValue>(key: &str, value: &mut Value) -> Option<T> {
    if let Ok(parsed) = T::deserialize(&*value) {
        return Some(parsed);
    }
    tracing::warn!(field = key, "Invalid stored bank configuration type");
    if T::ACCEPTS_STRING && !value.is_null() {
        *value = Value::String(value.to_string());
        return T::deserialize(&*value).ok();
    }
    None
}

static CONFIG: OnceLock<Arc<HindsightConfig>> = OnceLock::new();

/// Set the process-wide configuration once, at startup.
///
/// # Errors
///
/// Returns the supplied configuration if the process config is already set.
pub fn set_global(config: Arc<HindsightConfig>) -> std::result::Result<(), Arc<HindsightConfig>> {
    CONFIG.set(config)
}

/// Read the process-wide config if startup has installed one.
#[must_use]
pub fn global() -> Option<&'static Arc<HindsightConfig>> {
    CONFIG.get()
}
