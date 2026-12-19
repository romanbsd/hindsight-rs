use std::{collections::BTreeMap, str::FromStr};

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;

use super::{EntityLabels, HindsightConfig};
use crate::{
    Error, Result,
    types::{Budget, FactType, JsonObject, TagGroup, TagResolution, TagsMatch},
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
                return Err(bad(key, "must be at most 4000 characters"));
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
            trigger.validate()?;
        }
        "reflect_default_options" => {
            let options: ReflectDefaultOptions = decode(key, value)?;
            options.validate()?;
        }
        "consolidation_strategies" => {
            decode::<Vec<ConsolidationStrategy>>(key, value)?;
        }
        "entity_labels" => validate_entity_labels(value)?,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MentalModelTrigger {
    #[serde(rename = "budget")]
    _budget: Option<Budget>,
    #[serde(rename = "mode", default)]
    _mode: RefreshMode,
    #[serde(default)]
    refresh_after_consolidation: bool,
    refresh_cron: Option<String>,
    full_refresh_cron: Option<String>,
    min_refresh_interval_seconds: Option<i64>,
    fact_types: Option<Vec<FactType>>,
    #[serde(rename = "exclude_mental_models", default)]
    _exclude_mental_models: bool,
    #[serde(rename = "exclude_mental_model_ids")]
    _exclude_mental_model_ids: Option<Vec<String>>,
    #[serde(rename = "tags_match")]
    _tags_match: Option<TagsMatch>,
    tag_groups: Option<Vec<TagGroup>>,
    #[serde(rename = "include_chunks")]
    _include_chunks: Option<bool>,
    #[serde(rename = "recall_max_tokens")]
    _recall_max_tokens: Option<i64>,
    #[serde(rename = "recall_chunks_max_tokens")]
    _recall_chunks_max_tokens: Option<i64>,
    reflect_search_observations_max_tokens: Option<i64>,
    #[serde(rename = "reflect_search_observations_include_entities")]
    _reflect_search_observations_include_entities: Option<bool>,
    response_schema: Option<JsonObject>,
    #[serde(rename = "keep_trace", default)]
    _keep_trace: bool,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum RefreshMode {
    #[default]
    Full,
    Delta,
}

impl MentalModelTrigger {
    fn validate(&self) -> Result<()> {
        let key = "page_default_trigger";
        for cron in [&self.refresh_cron, &self.full_refresh_cron]
            .into_iter()
            .flatten()
            .map(|cron| cron.trim())
        {
            if !cron.is_empty() && croner::Cron::from_str(cron).is_err() {
                return Err(bad(key, "invalid cron expression"));
            }
        }
        if self.refresh_after_consolidation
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
            .is_some_and(|groups| groups.iter().any(fuzzy_tags))
        {
            return Err(bad(key, "tag_groups require exact resolution"));
        }
        if let Some(schema) = &self.response_schema {
            validate_response_schema(schema)?;
        }
        Ok(())
    }
}

fn fuzzy_tags(group: &TagGroup) -> bool {
    match group {
        TagGroup::Leaf { resolve, .. } => *resolve == TagResolution::Fuzzy,
        TagGroup::And { and: groups } | TagGroup::Or { or: groups } => {
            groups.iter().any(fuzzy_tags)
        }
        TagGroup::Not { not } => fuzzy_tags(not),
    }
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
