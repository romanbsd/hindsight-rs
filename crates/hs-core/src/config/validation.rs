use std::{collections::BTreeMap, str::FromStr};

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;

use super::{EntityLabels, HindsightConfig};
use crate::{
    Error, Result,
    types::{Budget, FactType, JsonObject, TagGroup, TagsMatch},
};

pub(super) fn global(config: &HindsightConfig) -> Result<()> {
    // D-001: the Rust server has one PostgreSQL backend.
    if config.database_backend != "postgresql" {
        return Err(bad("database_backend", "must be postgresql"));
    }
    // D-009: accept PostgreSQL URLs and report explicit pg0 settings early.
    if config
        .database_url
        .as_ref()
        .is_some_and(|url| url == "pg0" || url.starts_with("pg0://"))
    {
        return Err(bad(
            "database_url",
            "embedded PostgreSQL is unsupported; supply a PostgreSQL connection URL",
        ));
    }
    // D-003 and D-004: providers requiring the Python runtime or dropped auth.
    for (field, provider, unsupported) in [
        (
            "embeddings_provider",
            config.embeddings_provider.as_str(),
            &["openai-codex", "litellm-sdk"][..],
        ),
        (
            "reranker_provider",
            config.reranker_provider.as_str(),
            &["flashrank", "jina-mlx", "litellm-sdk"][..],
        ),
    ] {
        if let Some(name) = unsupported
            .iter()
            .find(|name| provider.eq_ignore_ascii_case(name))
        {
            return Err(Error::BadRequest(format!(
                "{field}: provider {name} is unsupported by Hindsight Rust"
            )));
        }
    }
    // D-008: native PostgreSQL text search is the supported implementation.
    if config.text_search_extension != "native" {
        return Err(bad("text_search_extension", "must be native"));
    }
    if config.vector_index_min_rows < 0 {
        return Err(bad("vector_index_min_rows", "must be >= 0"));
    }
    if std::time::Duration::try_from_secs_f64(config.bank_info_cache_ttl_seconds).is_err() {
        return Err(bad(
            "bank_info_cache_ttl_seconds",
            "must be a non-negative duration",
        ));
    }
    if config.bank_info_cache_max_entries < 0 {
        return Err(bad("bank_info_cache_max_entries", "must be >= 0"));
    }
    // D-005: text2date is the only supported query analyzer.
    if config.query_analyzer != "text2date" {
        return Err(bad("query_analyzer", "must be text2date"));
    }
    if !matches!(
        config.retain_extraction_mode.as_str(),
        "concise" | "verbose" | "custom" | "verbatim" | "chunks"
    ) {
        return Err(bad("retain_extraction_mode", "unknown extraction mode"));
    }
    let mut language = config.text_search_extension_native_language.bytes();
    if language
        .next()
        .is_none_or(|ch| !(ch.is_ascii_alphabetic() || ch == b'_'))
        || language.any(|ch| !(ch.is_ascii_alphanumeric() || ch == b'_'))
    {
        return Err(bad(
            "text_search_extension_native_language",
            "must be a PostgreSQL identifier",
        ));
    }
    for (key, value) in config.public_fields(|_| true)? {
        field(&key, &value)?;
    }
    config.validate_static_fields()?;
    completion_budget(config)?;
    projected(config)
}

pub(super) fn projected(config: &HindsightConfig) -> Result<()> {
    chunking(config)?;
    if config.recall_budget_min > config.recall_budget_max {
        return Err(bad("recall_budget_min", "must be <= recall_budget_max"));
    }

    if let Some(strategies) = &config.retain_strategies {
        for values in strategies.all() {
            let values = values?;
            let chunk_size = values.retain_chunk_size.unwrap_or(config.retain_chunk_size);
            check_chunking(
                chunk_size,
                values
                    .retain_structured_chunk_size
                    .unwrap_or(config.retain_structured_chunk_size),
                values
                    .retain_max_attachments_per_chunk
                    .unwrap_or(config.retain_max_attachments_per_chunk),
            )?;
            check_completion_budget(config, chunk_size)?;
        }
    }
    Ok(())
}

pub(super) fn chunking(config: &HindsightConfig) -> Result<()> {
    check_chunking(
        config.retain_chunk_size,
        config.retain_structured_chunk_size,
        config.retain_max_attachments_per_chunk,
    )
}

fn check_chunking(
    chunk_size: i64,
    structured_size: Option<i64>,
    attachment_limit: i64,
) -> Result<()> {
    for (key, value) in [
        ("retain_chunk_size", Some(chunk_size)),
        ("retain_structured_chunk_size", structured_size),
        ("retain_max_attachments_per_chunk", Some(attachment_limit)),
    ] {
        if value.is_some_and(|size| size < 1) {
            return Err(bad(key, "must be >= 1"));
        }
    }
    Ok(())
}

pub(super) fn completion_budget(config: &HindsightConfig) -> Result<()> {
    check_completion_budget(config, config.retain_chunk_size)
}

fn check_completion_budget(config: &HindsightConfig, chunk_size: i64) -> Result<()> {
    if config.llm.provider != super::LlmProvider::None
        && config.retain_max_completion_tokens <= chunk_size
    {
        return Err(bad(
            "retain_max_completion_tokens",
            "must be greater than retain_chunk_size",
        ));
    }
    Ok(())
}

// The catalog calls these validators by reference for both scalar and owned fields.
macro_rules! scalar_validator {
    ($name:ident, $ty:ty, $predicate:expr, $message:literal) => {
        #[allow(clippy::trivially_copy_pass_by_ref)]
        pub(super) fn $name(key: &str, value: &$ty) -> Result<()> {
            if ($predicate)(*value) {
                Ok(())
            } else {
                Err(bad(key, $message))
            }
        }
    };
}
scalar_validator!(
    unit_interval,
    f64,
    |n| (0.0..=1.0).contains(&n),
    "must be between 0 and 1"
);
scalar_validator!(
    positive_float,
    f64,
    |n: f64| n.is_finite() && n > 0.0,
    "must be a finite positive number"
);
scalar_validator!(
    nonnegative_float,
    f64,
    |n: f64| n.is_finite() && n >= 0.0,
    "must be finite and nonnegative"
);
scalar_validator!(
    entity_limit,
    i64,
    |n| (1..=10_000).contains(&n),
    "must be between 1 and 10000"
);
scalar_validator!(nonnegative_int, i64, |n| n >= 0, "must be nonnegative");
scalar_validator!(positive_int, i64, |n| n > 0, "must be a positive integer");

pub(super) fn recency_function(key: &str, value: &str) -> Result<()> {
    if matches!(value, "linear" | "exponential" | "none") {
        Ok(())
    } else {
        Err(bad(key, "must be linear, exponential or none"))
    }
}

pub(super) fn positive_bank_int(key: &str, value: &Value) -> Result<()> {
    positive_int(
        key,
        &value
            .as_i64()
            .ok_or_else(|| bad(key, "must be a positive integer"))?,
    )
}

pub(super) fn budget_function(key: &str, value: &Value) -> Result<()> {
    if value.as_str().is_some_and(|value| {
        ["fixed", "adaptive"]
            .iter()
            .any(|name| value.eq_ignore_ascii_case(name))
    }) {
        Ok(())
    } else {
        Err(bad(key, "must be fixed or adaptive"))
    }
}

pub(super) fn budget_ratio(key: &str, value: &Value) -> Result<()> {
    if value
        .as_f64()
        .is_some_and(|value| 0.0 < value && value <= 1.0)
    {
        Ok(())
    } else {
        Err(bad(key, "must be in (0, 1]"))
    }
}

pub(super) fn field(key: &str, value: &Value) -> Result<()> {
    if value.is_null() {
        return Ok(());
    }
    match key {
        "disposition_skepticism" | "disposition_literalism" | "disposition_empathy" => {
            if value.as_i64().is_none_or(|value| !(1..=5).contains(&value)) {
                return Err(bad(key, "must be an integer between 1 and 5"));
            }
        }
        "default_timezone" => {
            if value
                .as_str()
                .is_none_or(|value| jiff::tz::TimeZone::get(value).is_err())
            {
                return Err(bad(key, "must be an IANA time zone name"));
            }
        }
        "mcp_server_instructions" => {
            if value
                .as_str()
                .is_none_or(|value| value.chars().count() > 4000)
            {
                return Err(Error::BadRequest(format!(
                    "{key} must be at most 4000 characters"
                )));
            }
        }
        "reflect_kb_search_media_types" => {
            let values: Vec<String> = decode(key, value)?;
            if values.iter().any(|value| {
                !matches!(
                    value.as_str(),
                    "document" | "image" | "audio" | "video" | "text"
                )
            }) {
                return Err(bad(key, "contains an unknown media type"));
            }
        }
        "page_default_trigger" => {
            let trigger: MentalModelTrigger = decode(key, value)?;
            trigger.validate(value, false)?;
        }
        "reflect_default_options" => {
            let options: ReflectDefaultOptions = decode(key, value)?;
            options.validate()?;
        }
        "consolidation_strategies" => {
            decode::<Vec<ConsolidationStrategy>>(key, value)?;
        }
        "entity_labels" => validate_entity_labels(value)?,
        "memory_defense" => {
            crate::defense::DefensePolicy::parse(Some(value))?;
        }
        _ => super::validate_catalog_bank_field(key, value)?,
    }
    Ok(())
}

fn bad(key: &str, reason: &str) -> Error {
    Error::BadRequest(format!("{key}: {reason}"))
}

fn decode<T: DeserializeOwned>(key: &str, value: &Value) -> Result<T> {
    T::deserialize(value).map_err(|error| Error::BadRequest(format!("Invalid {key}: {error}")))
}

// These structs validate JSON without adding defaults to the stored override.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReflectDefaultOptions {
    reflect_search_observations_max_tokens: Option<i64>,
    reflect_search_mental_models_max_tokens: Option<i64>,
    #[serde(rename = "reflect_search_observations_include_entities")]
    _reflect_search_observations_include_entities: Option<bool>,
}

impl ReflectDefaultOptions {
    fn validate(&self) -> Result<()> {
        if [
            self.reflect_search_observations_max_tokens,
            self.reflect_search_mental_models_max_tokens,
        ]
        .into_iter()
        .flatten()
        .any(|tokens| tokens < 1)
        {
            return Err(bad("reflect_default_options", "token limits must be >= 1"));
        }
        Ok(())
    }
}

/// Stored mental-model trigger options. Missing and null optional fields are
/// resolved at their point of use; the original JSON remains the patch format.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct MentalModelTrigger {
    pub budget: Option<Budget>,
    pub mode: Option<RefreshMode>,
    pub refresh_after_consolidation: Option<bool>,
    pub refresh_cron: Option<String>,
    pub full_refresh_cron: Option<String>,
    pub min_refresh_interval_seconds: Option<i64>,
    pub fact_types: Option<Vec<FactType>>,
    pub exclude_mental_models: Option<bool>,
    pub exclude_mental_model_ids: Option<Vec<String>>,
    pub tags_match: Option<TagsMatch>,
    pub tag_groups: Option<Vec<TagGroup>>,
    pub scope_tag_groups: Option<Vec<TagGroup>>,
    pub include_chunks: Option<bool>,
    pub recall_max_tokens: Option<i64>,
    pub recall_chunks_max_tokens: Option<i64>,
    pub reflect_search_observations_max_tokens: Option<i64>,
    pub reflect_search_observations_include_entities: Option<bool>,
    pub response_schema: Option<JsonObject>,
    pub keep_trace: Option<bool>,
    #[serde(flatten)]
    extra: JsonObject,
}

/// Strategy selected by a mental-model refresh request or stored trigger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RefreshMode {
    #[default]
    Full,
    Delta,
}
impl RefreshMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Delta => "delta",
        }
    }
}

impl MentalModelTrigger {
    /// Decode persisted options without applying creation-time validation to legacy rows.
    /// # Errors
    /// Returns `BadRequest` for malformed known settings.
    pub fn stored(value: &Value) -> Result<Self> {
        if !value.is_object() {
            return Ok(Self::default());
        }
        Self::deserialize(value).map_err(|error| bad("mental_model.trigger", &error.to_string()))
    }

    fn validate(&self, raw: &Value, allow_scope: bool) -> Result<()> {
        let key = "page_default_trigger";
        if let Some(name) = self.extra.keys().next() {
            return Err(bad(key, &format!("unknown field {name}")));
        }
        if !allow_scope && raw.get("scope_tag_groups").is_some() {
            return Err(bad(key, "unknown field scope_tag_groups"));
        }
        for name in [
            "mode",
            "refresh_after_consolidation",
            "exclude_mental_models",
            "keep_trace",
        ] {
            if raw.get(name).is_some_and(Value::is_null) {
                return Err(bad(key, &format!("{name} cannot be null")));
            }
        }
        for cron in [&self.refresh_cron, &self.full_refresh_cron]
            .into_iter()
            .flatten()
            .map(|cron| cron.trim())
        {
            if !cron.is_empty() && croner::Cron::from_str(cron).is_err() {
                return Err(bad(key, "invalid cron expression"));
            }
        }
        if self.refresh_after_consolidation.unwrap_or(false)
            && self
                .refresh_cron
                .as_ref()
                .is_some_and(|cron| !cron.trim().is_empty())
        {
            return Err(bad(
                key,
                "refresh_cron and refresh_after_consolidation are mutually exclusive",
            ));
        }
        if self
            .min_refresh_interval_seconds
            .is_some_and(|value| value < 0)
            || self
                .reflect_search_observations_max_tokens
                .is_some_and(|value| value < 1)
        {
            return Err(bad(
                key,
                "refresh interval or observation token limit is out of range",
            ));
        }
        if self.fact_types.as_ref().is_some_and(Vec::is_empty) {
            return Err(bad(key, "fact_types must not be empty"));
        }
        if self
            .tag_groups
            .as_ref()
            .is_some_and(|groups| groups.iter().any(|group| !group.is_exact()))
        {
            return Err(bad(key, "tag_groups require exact resolution"));
        }
        if let Some(schema) = &self.response_schema {
            validate_response_schema(schema)?;
        }
        Ok(())
    }
}

/// Validate stored or supplied mental-model trigger settings. The internal
/// authorization scope is validated separately from user-editable options.
/// # Errors
/// Returns a bad request for malformed or inconsistent trigger options.
pub fn validate_mental_model_trigger(value: &JsonObject) -> Result<MentalModelTrigger> {
    let raw = Value::Object(value.clone());
    let trigger: MentalModelTrigger = decode("mental_model.trigger", &raw)?;
    trigger.validate(&raw, true)?;
    for (key, limit) in [
        ("recall_max_tokens", trigger.recall_max_tokens),
        ("recall_chunks_max_tokens", trigger.recall_chunks_max_tokens),
    ] {
        if limit.is_some_and(|value| value < 1) {
            return Err(bad(key, "must be at least 1"));
        }
    }
    Ok(trigger)
}

fn validate_response_schema(schema: &JsonObject) -> Result<()> {
    let key = "page_default_trigger.response_schema";
    if schema
        .get("type")
        .is_some_and(|value| !value.is_null() && value != "object")
    {
        return Err(bad(key, "must be an object schema"));
    }
    let properties = schema
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty())
        .ok_or_else(|| bad(key, "must define a non-empty properties object"))?;
    for property in properties.values() {
        let property = property
            .as_object()
            .ok_or_else(|| bad(key, "each property must be an object"))?;
        if property.get("type").is_some_and(|value| {
            !value.is_null()
                && value.as_str().is_none_or(|value| {
                    !matches!(
                        value,
                        "string" | "number" | "integer" | "boolean" | "array" | "object"
                    )
                })
        }) {
            return Err(bad(key, "property has an unsupported type"));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConsolidationStrategy {
    #[serde(rename = "scopes", default)]
    _scopes: Vec<ConsolidationScope>,
    #[serde(rename = "observations_mission")]
    _observations_mission: Option<String>,
    #[serde(rename = "max_observations_per_scope")]
    _max_observations_per_scope: Option<i64>,
    #[serde(rename = "consolidation_source_facts_max_tokens")]
    _consolidation_source_facts_max_tokens: Option<i64>,
    #[serde(rename = "consolidation_source_facts_max_tokens_per_observation")]
    _consolidation_source_facts_max_tokens_per_observation: Option<i64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConsolidationScope {
    #[serde(rename = "tags", default)]
    _tags: Vec<String>,
    #[serde(rename = "tags_match")]
    _tags_match: Option<ConsolidationTagsMatch>,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum ConsolidationTagsMatch {
    All,
    Exact,
}

pub(super) fn validate_entity_labels(value: &Value) -> Result<()> {
    const KEY: &str = "entity_labels";
    let labels: EntityLabels = decode(KEY, value)?;
    let values = match labels {
        EntityLabels::List(values) => values,
        EntityLabels::Object(mut labels) => match labels.remove("attributes") {
            Some(value) if !value.is_null() => decode(KEY, &value)?,
            _ => Vec::new(),
        },
    };
    for group in values {
        decode::<LabelGroup>(KEY, &group)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct LabelGroup {
    #[serde(rename = "key")]
    _key: String,
    #[serde(rename = "optional")]
    _optional: Option<bool>,
    #[serde(rename = "tag")]
    _tag: Option<bool>,
    #[serde(flatten)]
    _attributes: LabelAttributes,
}

#[derive(Deserialize)]
struct LabelAttributes {
    #[serde(rename = "type")]
    _kind: Option<LabelKind>,
    #[serde(rename = "description")]
    _description: Option<String>,
    #[serde(rename = "values", default)]
    _values: Vec<LabelValue>,
    #[serde(rename = "fields", default)]
    _fields: BTreeMap<String, LabelAttributes>,
}

#[derive(Deserialize)]
struct LabelValue {
    #[serde(rename = "value")]
    _value: String,
    #[serde(rename = "description")]
    _description: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
enum LabelKind {
    Text,
    MultiText,
    Value,
    MultiValues,
    Map,
}

#[cfg(test)]
mod recall_tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn recall_static_settings_are_checked_at_startup() {
        for (key, value) in [
            ("semantic_min_similarity", json!(1.5)),
            ("graph_seed_min_similarity", json!(-0.1)),
            ("temporal_semantic_min_similarity", json!(2.0)),
            ("bm25_min_score", json!(-1.0)),
            ("recency_decay_function", json!("invalid")),
            ("recency_decay_halflife_days", json!(0.0)),
            ("recency_decay_linear_window_days", json!(-1.0)),
            ("link_expansion_timeout", json!(-1.0)),
            ("link_expansion_per_entity_limit", json!(0)),
            ("recall_max_candidates_per_source", json!(-1)),
            ("recall_max_query_tokens", json!(0)),
            ("reranker_max_candidates", json!(0)),
            ("reranker_max_candidates_low", json!(-1)),
            ("reranker_max_candidates_mid", json!(-1)),
            ("reranker_max_candidates_high", json!(-1)),
        ] {
            let mut settings = serde_json::Map::new();
            settings.insert(key.into(), value);
            let config = serde_json::from_value(Value::Object(settings)).unwrap();
            assert!(
                matches!(global(&config),Err(Error::BadRequest(message)) if message.contains(key)),
                "{key}"
            );
        }
    }
}
