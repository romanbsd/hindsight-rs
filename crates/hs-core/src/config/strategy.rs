use std::{
    collections::BTreeMap,
    ops::Index,
    sync::{Arc, OnceLock},
};

use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use super::{BankValues, CONFIGURABLE_FIELDS, resolver::normalize, validation};
use crate::{Error, Result, types::JsonObject};

type StrategyValue = std::result::Result<Box<BankValues>, String>;
type StrategyValues = BTreeMap<String, StrategyValue>;

/// Named retain overlays with their JSON representation and shared typed settings.
#[derive(Clone, Deserialize)]
#[serde(from = "JsonObject")]
pub struct RetainStrategies(Arc<Strategies>);

struct Strategies {
    json: JsonObject,
    values: OnceLock<StrategyValues>,
}

impl From<JsonObject> for RetainStrategies {
    fn from(mut json: JsonObject) -> Self {
        for fields in json.values_mut().filter_map(Value::as_object_mut) {
            canonicalize(fields);
        }
        Self(Arc::new(Strategies {
            json,
            values: OnceLock::new(),
        }))
    }
}

impl Serialize for RetainStrategies {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.json.serialize(serializer)
    }
}

impl Index<&str> for RetainStrategies {
    type Output = Value;

    fn index(&self, name: &str) -> &Value {
        &self.0.json[name]
    }
}

impl RetainStrategies {
    pub(super) fn from_stored(mut json: JsonObject) -> Self {
        let values: StrategyValues = json
            .iter_mut()
            .map(|(name, raw)| {
                let result = (|| {
                    let fields = raw.as_object_mut().ok_or_else(invalid_shape)?;
                    canonicalize(fields);
                    let mut typed = BankValues::default();
                    *fields = std::mem::take(fields)
                        .into_iter()
                        .filter_map(|(key, value)| {
                            if value.is_null() {
                                // Legacy nulls remain visible and still obey the
                                // field's type when the strategy is applied.
                                Some((key, value))
                            } else {
                                typed.coerce(&key, value).map(|value| (key, value))
                            }
                        })
                        .collect();
                    for (key, value) in fields.iter().filter(|(_, value)| value.is_null()) {
                        typed.set(key, value)?;
                    }
                    Ok::<_, Error>(Box::new(typed))
                })();
                (name.clone(), result.map_err(|error| error.to_string()))
            })
            .collect();
        Self(Arc::new(Strategies {
            json,
            values: OnceLock::from(values),
        }))
    }

    pub(super) fn json(&self) -> &JsonObject {
        &self.0.json
    }

    pub(super) fn get(&self, name: &str) -> Result<Option<&BankValues>> {
        if !self.0.json.get(name).is_some_and(Value::is_object) {
            return Ok(None);
        }
        self.values().get(name).map(checked).transpose()
    }

    pub(super) fn all(&self) -> impl Iterator<Item = Result<&BankValues>> {
        self.values().iter().map(|(name, fields)| {
            if name.trim().is_empty() {
                return Err(Error::BadRequest(
                    "retain_strategies: strategy names must not be empty".into(),
                ));
            }
            checked(fields)
        })
    }

    fn values(&self) -> &StrategyValues {
        self.0.values.get_or_init(|| {
            self.0
                .json
                .iter()
                .map(|(name, raw)| {
                    let result = (|| {
                        let mut typed = BankValues::default();
                        for (key, value) in raw.as_object().ok_or_else(invalid_shape)? {
                            if key == "entity_labels" && !value.is_null() {
                                validation::validate_entity_labels(value)?;
                            }
                            typed.set(key, value)?;
                        }
                        Ok::<_, Error>(Box::new(typed))
                    })();
                    (name.clone(), result.map_err(|error| error.to_string()))
                })
                .collect()
        })
    }
}

fn canonicalize(fields: &mut JsonObject) {
    *fields = normalize(std::mem::take(fields));
    fields.retain(|key, _| CONFIGURABLE_FIELDS.contains(&key.as_str()));
}

fn invalid_shape() -> Error {
    Error::BadRequest("retain_strategies: each strategy must be an object".into())
}

fn checked(values: &StrategyValue) -> Result<&BankValues> {
    values
        .as_deref()
        .map_err(|error| Error::BadRequest(error.clone()))
}
