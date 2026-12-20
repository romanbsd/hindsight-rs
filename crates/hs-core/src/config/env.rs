use std::{collections::BTreeMap, io::ErrorKind, path::Path};

use figment::providers::Env;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::{EntityLabels, ObservationScopeMode, ObservationScopes};
use crate::{Error, Result, tokens::Encoding, types::JsonObject};

const PREFIX: &str = "HINDSIGHT_API_";
pub(super) const CONSOLIDATION_RESERVED_SLOTS: i64 = 2;

#[derive(Default)]
pub(super) struct ConfigEnv(BTreeMap<String, String>);

impl ConfigEnv {
    pub(super) fn from_process() -> Result<Self> {
        Self::from_sources(
            Path::new(".env"),
            Env::prefixed(PREFIX)
                .lowercase(false)
                .iter()
                .map(|(suffix, value)| (format!("{PREFIX}{suffix}"), value))
                .chain(
                    std::env::var("HINDSIGHT_MCP_BANK_ID")
                        .ok()
                        .map(|value| ("HINDSIGHT_MCP_BANK_ID".into(), value)),
                ),
        )
    }

    fn from_sources(
        path: &Path,
        process: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Self> {
        let mut env = Self::default();
        match dotenvy::from_path_iter(path) {
            Ok(entries) => {
                let file = entries
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| Error::BadRequest("Invalid .env syntax".into()))?;
                env.extend(file);
            }
            Err(dotenvy::Error::Io(error)) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(anyhow::Error::new(error).into()),
        }
        // D-022: explicitly supplied process environment takes precedence over .env.
        env.extend(process);
        Ok(env)
    }

    pub(super) fn extend<K: AsRef<str>, V: Into<String>>(
        &mut self,
        entries: impl IntoIterator<Item = (K, V)>,
    ) {
        let mut renamed_trigger = None;
        let mut current_trigger = None;
        let mut gzip_alias = None;
        let mut gzip = None;
        let mut default_bank = None;
        let mut legacy_bank = None;
        let mut passthrough = None;
        let mut legacy_passthrough = None;
        for (key, value) in entries {
            if key.as_ref() == "HINDSIGHT_MCP_BANK_ID" {
                legacy_bank = Some(value.into());
            } else if let Some(key) = key.as_ref().strip_prefix(PREFIX) {
                match key {
                    "KNOWLEDGE_PAGE_DEFAULT_TRIGGER" => renamed_trigger = Some(value.into()),
                    "PAGE_DEFAULT_TRIGGER" => current_trigger = Some(value.into()),
                    "MCP_DEFAULT_BANK_ID" => default_bank = Some(value.into()),
                    "PASSTHROUGH_HEADERS" => legacy_passthrough = Some(value.into()),
                    "EXTENSION_PASSTHROUGH_HEADERS" => passthrough = Some(value.into()),
                    "HTTP_GZIP_MIN_SIZE" => gzip_alias = Some(value.into()),
                    "GZIP_MIN_SIZE" => gzip = Some(value.into()),
                    _ => {
                        self.0.insert(key.to_owned(), value.into());
                    }
                }
            }
        }
        if let Some(value) = passthrough.or(legacy_passthrough) {
            self.0
                .insert("EXTENSION_PASSTHROUGH_HEADERS".to_owned(), value);
        }
        if let Some(value) = default_bank.or(legacy_bank) {
            self.0.insert("MCP_DEFAULT_BANK_ID".to_owned(), value);
        }
        if let Some(value) = gzip.or(gzip_alias) {
            self.0.insert("GZIP_MIN_SIZE".to_owned(), value);
        }
        if let Some(value) = current_trigger.or(renamed_trigger) {
            self.0.insert("PAGE_DEFAULT_TRIGGER".to_owned(), value);
        }
    }

    pub(super) fn raw(&mut self, key: &str) -> Option<String> {
        self.0.remove(key)
    }

    pub(super) fn entries_with_prefix<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a str)> {
        self.0
            .range(prefix.to_owned()..)
            .take_while(move |(key, _)| key.starts_with(prefix))
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }

    pub(super) fn take<T: EnvValue>(&mut self, key: &str) -> Result<Option<T>> {
        self.raw(key)
            .map(|value| T::parse(&value).ok_or_else(|| invalid(key)))
            .transpose()
    }

    pub(super) fn read_into<T: EnvValue>(&mut self, key: &str, target: &mut T) -> Result<()> {
        if let Some(value) = self.take(key)? {
            *target = value;
        }
        Ok(())
    }

    pub(super) fn report_unknown(&self) {
        if !self.0.is_empty() {
            tracing::debug!(
                count = self.0.len(),
                "Ignoring unknown HINDSIGHT_API_ settings"
            );
        }
    }
}

pub(super) fn invalid(key: &str) -> Error {
    Error::BadRequest(format!("Invalid value for {PREFIX}{key}"))
}

pub(super) trait EnvValue: DeserializeOwned {
    const ACCEPTS_STRING: bool = false;
    const ACCEPTS_JSON_NULL: bool = false;

    fn parse(value: &str) -> Option<Self>;
}

impl EnvValue for String {
    const ACCEPTS_STRING: bool = true;

    fn parse(value: &str) -> Option<Self> {
        Some(value.to_owned())
    }
}
impl EnvValue for bool {
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Some(true),
            "false" | "0" | "no" | "off" => Some(false),
            _ => None,
        }
    }
}
impl EnvValue for i64 {
    fn parse(value: &str) -> Option<Self> {
        value.trim().parse().ok()
    }
}
impl EnvValue for u16 {
    fn parse(value: &str) -> Option<Self> {
        value.trim().parse().ok()
    }
}
impl EnvValue for f64 {
    fn parse(value: &str) -> Option<Self> {
        value
            .trim()
            .parse::<Self>()
            .ok()
            .filter(|number| number.is_finite())
    }
}
impl EnvValue for Vec<String> {
    fn parse(value: &str) -> Option<Self> {
        Some(
            value
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect(),
        )
    }
}
macro_rules! json_env {
    ($($type:ty),* $(,)?) => {
        $(impl EnvValue for $type {
            const ACCEPTS_JSON_NULL: bool = true;

            fn parse(value: &str) -> Option<Self> {
                serde_json::from_str(value).ok()
            }
        })*
    }
}
json_env!(
    JsonObject,
    Value,
    Vec<Value>,
    EntityLabels,
    super::RetainStrategies,
);

impl<T: EnvValue> EnvValue for Option<T> {
    const ACCEPTS_STRING: bool = T::ACCEPTS_STRING;

    fn parse(value: &str) -> Option<Self> {
        if value.is_empty() || (T::ACCEPTS_JSON_NULL && value.trim() == "null") {
            Some(None)
        } else {
            T::parse(value).map(Some)
        }
    }
}

impl EnvValue for Encoding {
    fn parse(value: &str) -> Option<Self> {
        serde_json::from_value(Value::String(value.to_owned())).ok()
    }
}

impl EnvValue for ObservationScopes {
    const ACCEPTS_JSON_NULL: bool = true;

    fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if value.starts_with('[') {
            serde_json::from_str(value).ok()
        } else {
            serde_json::from_value::<ObservationScopeMode>(Value::String(value.to_owned()))
                .ok()
                .map(Self::Mode)
        }
    }
}

pub(super) fn recall_boosts(env: &mut ConfigEnv) -> Result<JsonObject> {
    let Some(raw) = env.raw("RECALL_STRATEGY_BOOSTS") else {
        return Ok(JsonObject::new());
    };
    let raw = raw.trim();
    if raw.starts_with('{') {
        return JsonObject::parse(raw).ok_or_else(|| invalid("RECALL_STRATEGY_BOOSTS"));
    }

    let mut boosts = JsonObject::new();
    for entry in raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
    {
        let (name, level) = entry.split_once(':').unwrap_or((entry, ""));
        let name = name.trim().to_ascii_lowercase();
        let level = level.trim().to_ascii_lowercase();
        let level = if level.is_empty() { "medium" } else { &level };
        if matches!(name.as_str(), "semantic" | "bm25" | "graph" | "temporal")
            && matches!(level, "low" | "medium" | "high")
        {
            boosts.insert(name, Value::String(level.to_owned()));
        } else {
            tracing::warn!("Ignoring an invalid recall strategy boost");
        }
    }
    Ok(boosts)
}

pub(super) fn worker_priority(env: &mut ConfigEnv) -> Result<BTreeMap<String, i64>> {
    let raw = env
        .raw("WORKER_CONSOLIDATION_BANK_PRIORITY")
        .unwrap_or_default();
    let bad = || invalid("WORKER_CONSOLIDATION_BANK_PRIORITY");
    let mut priorities = BTreeMap::new();
    for entry in raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
    {
        let (pattern, priority) = entry.rsplit_once(':').ok_or_else(bad)?;
        let priority = <i64 as EnvValue>::parse(priority)
            .filter(|value| *value >= 1)
            .ok_or_else(bad)?;
        if pattern.trim().is_empty() {
            return Err(bad());
        }
        priorities.insert(pattern.trim().to_owned(), priority);
    }
    Ok(priorities)
}

pub(super) fn worker_reservations(env: &mut ConfigEnv) -> Result<BTreeMap<String, i64>> {
    let mut reservations = BTreeMap::new();
    for (kind, default) in [
        ("consolidation", CONSOLIDATION_RESERVED_SLOTS),
        ("retain", 0),
        ("file_convert_retain", 0),
        ("refresh_mental_model", 0),
        ("graph_maintenance", 0),
        ("vector_index_maintenance", 0),
        ("import_documents", 0),
        ("export_documents", 0),
        ("import_bank", 0),
        ("export_bank", 0),
        ("clone_bank", 0),
        ("delete_documents", 0),
        ("knowledge_ingest", 0),
    ] {
        let prefix = format!("WORKER_{}", kind.to_ascii_uppercase());
        let key = format!("{prefix}_RESERVED_SLOTS");
        let incoming = env.take::<i64>(&key)?;
        let legacy = env.take::<i64>(&format!("{prefix}_MAX_SLOTS"))?;
        if incoming.is_some() && legacy.is_some() {
            return Err(Error::BadRequest(format!(
                "Both HINDSIGHT_API_{key} and the deprecated HINDSIGHT_API_{prefix}_MAX_SLOTS are set"
            )));
        }
        if legacy.is_some() {
            tracing::warn!(
                operation = kind,
                "Use WORKER_<TYPE>_RESERVED_SLOTS instead of WORKER_<TYPE>_MAX_SLOTS"
            );
        }
        let slots = incoming.or(legacy).unwrap_or(default);
        if slots < 0 {
            return Err(invalid(&key));
        }
        if slots > 0 {
            reservations.insert(kind.to_owned(), slots);
        }
    }
    Ok(reservations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotenv_only_fills_unset_values_and_supports_old_keys() {
        let path = std::env::temp_dir().join(format!("hs-core-{}.env", uuid::Uuid::new_v4()));
        std::fs::write(&path, "HINDSIGHT_API_PORT=8000\nHINDSIGHT_API_LOG_LEVEL=debug\nHINDSIGHT_API_PAGE_DEFAULT_TRIGGER={}\n").unwrap();
        let mut env = ConfigEnv::from_sources(
            &path,
            [
                ("HINDSIGHT_API_PORT".into(), "8001".into()),
                (
                    "HINDSIGHT_API_KNOWLEDGE_PAGE_DEFAULT_TRIGGER".into(),
                    "{\"mode\":\"delta\"}".into(),
                ),
            ],
        )
        .unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(env.take::<u16>("PORT").unwrap(), Some(8001));
        assert_eq!(env.raw("LOG_LEVEL").as_deref(), Some("debug"));
        assert_eq!(
            env.raw("PAGE_DEFAULT_TRIGGER").as_deref(),
            Some("{\"mode\":\"delta\"}")
        );
    }
}
