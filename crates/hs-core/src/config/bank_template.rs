//! Portable memory-bank template manifests and their shared validation.

use std::{collections::BTreeSet, sync::OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{HindsightConfig, normalize_config_key, validate_mental_model_trigger};
use crate::{Error, Result, types::JsonObject};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BankTemplateManifest {
    pub version: String,
    #[serde(default)]
    pub bank: Option<JsonObject>,
    #[serde(default)]
    pub mental_models: Option<Vec<TemplateModel>>,
    #[serde(default)]
    pub directives: Option<Vec<TemplateDirective>>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemplateModel {
    pub id: String,
    pub name: String,
    pub source_query: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default = "default_tokens")]
    pub max_tokens: i32,
    #[serde(default)]
    pub trigger: JsonObject,
}
const fn default_tokens() -> i32 {
    2048
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemplateDirective {
    pub name: String,
    pub content: String,
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "yes")]
    pub is_active: bool,
    #[serde(default)]
    pub tags: Vec<String>,
}
const fn yes() -> bool {
    true
}

fn schema_properties(name: &str) -> &'static JsonObject {
    static SCHEMAS: OnceLock<Value> = OnceLock::new();
    let schemas = SCHEMAS.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../docs/reference/openapi.json"))
            .expect("checked-in template OpenAPI is valid JSON")
    });
    schemas["components"]["schemas"][name]["properties"]
        .as_object()
        .expect("checked-in template property schema")
}
/// Keep the portable configuration keys and normalize their wire shape.
#[must_use]
pub fn template_config(values: JsonObject) -> JsonObject {
    values
        .into_iter()
        .filter_map(|(key, mut value)| {
            let key = normalize_config_key(&key);
            if key == "entity_labels" {
                // The config API supports the attributes envelope while the portable
                // template contract publishes an ordinary array of label groups.
                if let Value::Object(envelope) = &mut value {
                    value = envelope.remove("attributes").unwrap_or(Value::Null);
                }
                if let Value::Array(groups) = &mut value {
                    for group in groups {
                        if let Value::Object(group) = group
                            && !group.contains_key("type")
                        {
                            let free = group
                                .remove("free_values")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            let multi = group
                                .remove("multi_value")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            group.insert(
                                "type".into(),
                                Value::String(
                                    if free {
                                        "text"
                                    } else if multi {
                                        "multi-values"
                                    } else {
                                        "value"
                                    }
                                    .into(),
                                ),
                            );
                        }
                    }
                }
            }
            (!value.is_null() && schema_properties("BankTemplateConfig").contains_key(&key))
                .then_some((key, value))
        })
        .collect()
}
/// Preserve the portable trigger fields and fill the contract's defaults.
#[must_use]
pub fn normalized_trigger(raw: &JsonObject) -> JsonObject {
    schema_properties("MentalModelTrigger-Output")
        .iter()
        .filter_map(|(key, spec)| {
            let value = raw.get(key).or_else(|| spec.get("default"))?;
            Some((key.clone(), value.clone()))
        })
        .collect()
}
fn valid_template_text(value: &str) -> bool {
    !value.trim().is_empty() && !value.contains('\0')
}
/// Validate and normalize the version, portable configuration and definitions.
/// # Errors
/// Rejects invalid or duplicate model/directive definitions and invalid configuration combinations.
pub fn validate_manifest(manifest: &mut BankTemplateManifest) -> Result<()> {
    if manifest.version.parse::<u32>() != Ok(1) {
        return Err(Error::BadRequest(
            "Unsupported bank template version".into(),
        ));
    }
    let mut ids = BTreeSet::new();
    for model in manifest.mental_models.iter_mut().flatten() {
        if !valid_template_text(&model.name)
            || model.name.chars().count() > 256
            || !valid_template_text(&model.source_query)
            || model.id.is_empty()
            || model.id.len() > 192
            || model.id.chars().any(|c| c == '/' || c.is_control())
            || !(256..=8192).contains(&model.max_tokens)
            || !ids.insert(model.id.clone())
        {
            return Err(Error::BadRequest(
                "Invalid or duplicate template mental model".into(),
            ));
        }
        model.trigger = normalized_trigger(&model.trigger);
        validate_mental_model_trigger(&model.trigger)?;
    }
    let mut names = BTreeSet::new();
    for directive in manifest.directives.iter().flatten() {
        if !valid_template_text(&directive.name)
            || directive.name.chars().count() > 256
            || !valid_template_text(&directive.content)
            || !names.insert(&directive.name)
        {
            return Err(Error::BadRequest(
                "Invalid or duplicate template directive".into(),
            ));
        }
    }
    if let Some(config) = manifest.bank.as_mut() {
        *config = template_config(std::mem::take(config));
        if config
            .get("retain_custom_instructions")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
            && config.get("retain_extraction_mode").and_then(Value::as_str) != Some("custom")
        {
            return Err(Error::BadRequest(
                "retain_custom_instructions requires retain_extraction_mode='custom'".into(),
            ));
        }
        if let Some(value) = config.remove("knowledge_page_default_trigger") {
            config.entry("page_default_trigger").or_insert(value);
        }
    }
    Ok(())
}

/// Parse the configured server-owned default template and validate its bank overrides.
/// # Errors
/// Rejects invalid template versions, definitions or configuration.
pub fn load_default_bank_template(
    config: &HindsightConfig,
) -> Result<Option<BankTemplateManifest>> {
    let Some(value) = config.default_bank_template.as_ref() else {
        return Ok(None);
    };
    let mut manifest: BankTemplateManifest = serde_json::from_value(Value::Object(value.clone()))
        .map_err(|error| {
        Error::BadRequest(format!("Invalid DEFAULT_BANK_TEMPLATE: {error}"))
    })?;
    validate_manifest(&mut manifest)?;
    if let Some(updates) = manifest.bank.take() {
        manifest.bank = Some(super::resolver::validated_template_overrides(
            config, updates,
        )?);
    }
    Ok(Some(manifest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn template_label_groups_export_as_the_portable_array() {
        let config = json!({"entity_labels":{"attributes":[{"key":"area","tag":true,"multi_value":true,"values":[{"value":"cdm","description":"cognitive diagnosis"}]}]}});
        let projected = template_config(config.as_object().unwrap().clone());
        assert_eq!(
            projected["entity_labels"],
            json!([{"key":"area","tag":true,"type":"multi-values","values":[{"value":"cdm","description":"cognitive diagnosis"}]}])
        );
    }

    #[test]
    fn default_template_validates_config_and_resource_definitions() {
        let mut config = HindsightConfig {
            default_bank_template: Some(
                json!({"version":"1","bank":{"retain_chunk_size":1024},"mental_models":[{"id":"x","name":"Initial","source_query":"What changed?"}]})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            ..HindsightConfig::default()
        };
        let template = load_default_bank_template(&config).unwrap().unwrap();
        assert_eq!(template.bank.unwrap()["retain_chunk_size"], 1024);
        assert_eq!(template.mental_models.unwrap()[0].max_tokens, 2048);
        config
            .default_bank_template
            .as_mut()
            .unwrap()
            .insert("version".into(), json!("99"));
        assert!(load_default_bank_template(&config).is_err());
    }
}
