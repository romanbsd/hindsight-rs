use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use hs_core::{
    Error, RequestContext, Result,
    config::{
        BankConfigMutation, BankConfigStore, CONFIGURABLE_FIELDS, ConfigResolver,
        GEMINI_API_BASE_URL, HindsightConfig, LlmOperation, LlmProvider, LlmSlotConfig,
        OPENAI_API_BASE_URL, ObservationScopeMode, ObservationScopes, TenantConfigProvider,
        apply_strategy, normalize_config_key, render_config_docs,
    },
    tokens::Encoding,
    types::JsonObject,
};
use serde_json::{Value, json};

#[test]
fn defaults_match_w0_reference() {
    let config = HindsightConfig::from_env_vars([] as [(&str, &str); 0]).unwrap();
    assert_eq!(CONFIGURABLE_FIELDS.len(), 68);
    assert_eq!(config.port, 8888);
    assert_eq!(config.embeddings_local_model, "BAAI/bge-small-en-v1.5");
    assert_eq!(config.reranker_local_model, "hindsight-ai/hs-rerank-1");
    assert_eq!(config.retain_chunk_size, 3000);
    assert_eq!(config.reranker_max_candidates, 300);
    assert_eq!(config.reflect_max_iterations, 10);
    assert_eq!(config.tokenizer_encoding, Encoding::O200kBase);
    assert_eq!(config.reflect_llm.timeout, 30.0);
    let (markdown, dotenv) = render_config_docs().unwrap();
    assert!(markdown.contains(&format!(
        "The reflect timeout defaults to {} seconds",
        config.reflect_llm.timeout
    )));
    let reserved = config.worker_slot_reservations["consolidation"];
    assert!(markdown.contains(&format!("Consolidation defaults to {reserved}.")));
    assert!(dotenv.contains(&format!(
        "HINDSIGHT_API_WORKER_CONSOLIDATION_RESERVED_SLOTS={reserved}\n"
    )));
}

#[test]
fn environment_decodes_lists_json_booleans_and_aliases() {
    let config = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_PORT", "9876"),
        ("HINDSIGHT_API_MCP_ENABLED_TOOLS", "retain, , recall"),
        (
            "HINDSIGHT_API_EXTENSION_PASSTHROUGH_HEADERS",
            "X-User, x-team",
        ),
        ("HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION", "no"),
        ("HINDSIGHT_API_ENABLE_GRAPH_RETRIEVAL", "1"),
        ("HINDSIGHT_API_ENABLE_RERANKING", "YeS"),
        ("HINDSIGHT_API_TOKENIZER_ENCODING", "cl100k_base"),
        (
            "HINDSIGHT_API_RECALL_STRATEGY_BOOSTS",
            r#"{"recent":"temporal"}"#,
        ),
        (
            "HINDSIGHT_API_RETAIN_STRATEGIES",
            r#"{"short":{"retain_chunk_size":900}}"#,
        ),
        (
            "HINDSIGHT_API_CONSOLIDATION_STRATEGIES",
            r#"[{"scopes":[{"tags":["team:*"]}]}]"#,
        ),
        (
            "HINDSIGHT_API_ENTITY_LABELS",
            r#"{"attributes":[{"key":"team","type":"text"}]}"#,
        ),
        ("HINDSIGHT_API_DEFAULT_OBSERVATION_SCOPES", "shared"),
        (
            "HINDSIGHT_API_KNOWLEDGE_PAGE_DEFAULT_TRIGGER",
            r#"{"mode":"delta"}"#,
        ),
        ("HINDSIGHT_API_FUTURE_SETTING", "{}"),
    ])
    .unwrap();
    assert_eq!(config.port, 9876);
    assert_eq!(config.mcp_enabled_tools.unwrap(), ["retain", "recall"]);
    assert_eq!(config.extension_passthrough_headers, ["x-user", "x-team"]);
    assert!(!config.enable_auto_consolidation);
    assert!(config.enable_graph_retrieval && config.enable_reranking);
    assert_eq!(config.tokenizer_encoding, Encoding::Cl100kBase);
    assert_eq!(
        config.default_observation_scopes,
        Some(ObservationScopes::Mode(ObservationScopeMode::Shared))
    );
    assert_eq!(config.recall_strategy_boosts["recent"], "temporal");
    assert_eq!(config.page_default_trigger.unwrap()["mode"], "delta");
    assert_eq!(
        config.retain_strategies.unwrap()["short"]["retain_chunk_size"],
        900
    );
    assert_eq!(
        config.consolidation_strategies.unwrap()[0]["scopes"][0]["tags"],
        json!(["team:*"])
    );
    assert!(config.entity_labels.is_some());

    for (key, value) in [
        ("HINDSIGHT_API_ENABLE_RERANKING", "sometimes"),
        ("HINDSIGHT_API_RETAIN_STRATEGIES", "!bad json"),
        ("HINDSIGHT_API_DATABASE_BACKEND", "oracle"),
        ("HINDSIGHT_API_LLM_PROVIDER", "openai-codex"),
        ("HINDSIGHT_API_REFLECT_LLM_PROVIDER", "litellm-sdk"),
        ("HINDSIGHT_API_DATABASE_URL", "pg0"),
    ] {
        assert!(matches!(
            HindsightConfig::from_env_vars([(key, value)]),
            Err(Error::BadRequest(_))
        ));
    }
}

#[test]
fn llm_operation_slots_select_provider_defaults_and_inherit_base_settings() {
    let config = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_LLM_PROVIDER", "mock"),
        ("HINDSIGHT_API_LLM_MODEL", "global-model"),
        ("HINDSIGHT_API_LLM_TIMEOUT", "54"),
        ("HINDSIGHT_API_LLM_API_KEY", "private"),
        ("HINDSIGHT_API_LLM_BASE_URL", "https://provider.invalid"),
        ("HINDSIGHT_API_LLM_CONNECT_TIMEOUT", "7"),
        ("HINDSIGHT_API_LLM_EXTRA_BODY", r#"{"base":true}"#),
        ("HINDSIGHT_API_LLM_STRICT_SCHEMA", "true"),
        ("HINDSIGHT_API_RETAIN_LLM_PROVIDER", "anthropic"),
        ("HINDSIGHT_API_RETAIN_LLM_API_KEY", "private-override"),
        ("HINDSIGHT_API_LLM_STRICT_SCHEMA_RETAIN", "false"),
        ("HINDSIGHT_API_REFLECT_LLM_MODEL", "reflect-model"),
        ("HINDSIGHT_API_CONSOLIDATION_LLM_TIMEOUT", "90"),
        ("HINDSIGHT_API_LLM_TEMPERATURE_CONSOLIDATION", "0.5"),
    ])
    .unwrap();

    assert_eq!(config.llm.model, "global-model");
    assert_eq!(config.retain_llm.model, "claude-haiku-5-5");
    assert_eq!(
        config.retain_llm.api_key.as_deref(),
        Some("private-override")
    );
    assert!(config.retain_llm.base_url.is_none());
    assert!(config.retain_llm.extra_body.is_none());
    assert!(!config.retain_llm.strict_schema);
    assert_eq!(config.retain_llm.provider, LlmProvider::Anthropic);
    assert_eq!(config.reflect_llm.timeout, 54.0);
    assert_eq!(config.reflect_llm.connect_timeout, 7.0);
    assert_eq!(
        config.reflect_llm.extra_body.as_ref().unwrap()["base"],
        true
    );
    assert_eq!(config.reflect_llm.model, "reflect-model");
    assert!(config.reflect_llm.strict_schema);
    assert_eq!(
        config.reflect_llm.base_url.as_deref(),
        Some("https://provider.invalid")
    );
    assert_eq!(config.consolidation_llm.timeout, 90.0);
    assert_eq!(config.mental_model_refresh_llm.temperature, Some(0.5));
    assert!(!format!("{:?}", config.llm).contains("private"));
}

#[test]
fn serialized_llm_slots_share_environment_inheritance() {
    let serialized: HindsightConfig = serde_json::from_value(json!({
        "llm": {"provider":"ollama", "model":"local-model", "timeout":54.0, "temperature":null, "ollama_num_ctx":8192},
        "retain_llm": {"model":"retain-model"},
        "reflect_llm": {"timeout":17.0},
        "consolidation_llm": {"temperature":0.5},
        "vlm": {"provider":"gemini", "vision":true},
    })).unwrap();
    let environment = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_LLM_PROVIDER", "ollama"),
        ("HINDSIGHT_API_LLM_MODEL", "local-model"),
        ("HINDSIGHT_API_LLM_TIMEOUT", "54"),
        ("HINDSIGHT_API_LLM_TEMPERATURE", "off"),
        ("HINDSIGHT_API_LLM_OLLAMA_NUM_CTX", "8192"),
        ("HINDSIGHT_API_RETAIN_LLM_MODEL", "retain-model"),
        ("HINDSIGHT_API_REFLECT_LLM_TIMEOUT", "17"),
        ("HINDSIGHT_API_LLM_TEMPERATURE_CONSOLIDATION", "0.5"),
        ("HINDSIGHT_API_VLM_PROVIDER", "gemini"),
        ("HINDSIGHT_API_VLM_VISION", "true"),
    ])
    .unwrap();
    for (actual, expected) in [
        (&serialized.llm, &environment.llm),
        (&serialized.retain_llm, &environment.retain_llm),
        (&serialized.reflect_llm, &environment.reflect_llm),
        (
            &serialized.consolidation_llm,
            &environment.consolidation_llm,
        ),
        (
            &serialized.mental_model_refresh_llm,
            &environment.mental_model_refresh_llm,
        ),
        (&serialized.vlm, &environment.vlm),
    ] {
        assert_eq!(actual.provider, expected.provider);
        assert_eq!(actual.model, expected.model);
        assert_eq!(actual.timeout, expected.timeout);
        assert_eq!(actual.temperature, expected.temperature);
        assert_eq!(actual.ollama_num_ctx, expected.ollama_num_ctx);
        assert_eq!(actual.vision, expected.vision);
    }

    let minimal: HindsightConfig =
        serde_json::from_value(json!({"llm":{"provider":"ollama", "model":"local-model"}}))
            .unwrap();
    assert_eq!(minimal.retain_llm.provider, LlmProvider::Ollama);
    assert_eq!(minimal.retain_llm.model, "local-model");
    assert_eq!(minimal.retain_llm.temperature, Some(0.1));
    assert_eq!(minimal.reflect_llm.timeout, 30.0);
    assert_eq!(minimal.reflect_llm.temperature, Some(0.9));
    let error = serde_json::from_value::<HindsightConfig>(json!({"reflect_llm":{"timeout":0}}))
        .unwrap_err();
    assert!(error.to_string().contains("REFLECT_LLM_TIMEOUT"));
}

#[test]
fn documented_slot_keys_configure_each_operation() {
    use LlmOperation as Op;
    let (docs, _) = render_config_docs().unwrap();
    for (operation, prefix, temperature, strict) in [
        (
            Op::Base,
            "LLM_",
            Some("LLM_TEMPERATURE"),
            "LLM_STRICT_SCHEMA",
        ),
        (
            Op::Retain,
            "RETAIN_LLM_",
            Some("LLM_TEMPERATURE_RETAIN"),
            "LLM_STRICT_SCHEMA_RETAIN",
        ),
        (
            Op::Reflect,
            "REFLECT_LLM_",
            Some("LLM_TEMPERATURE_REFLECT"),
            "LLM_STRICT_SCHEMA_REFLECT",
        ),
        (
            Op::Consolidation,
            "CONSOLIDATION_LLM_",
            Some("LLM_TEMPERATURE_CONSOLIDATION"),
            "LLM_STRICT_SCHEMA_CONSOLIDATION",
        ),
        (
            Op::MentalModelRefresh,
            "MENTAL_MODEL_REFRESH_LLM_",
            Some("LLM_TEMPERATURE_MENTAL_MODEL_REFRESH"),
            "LLM_STRICT_SCHEMA_MENTAL_MODEL_REFRESH",
        ),
        (Op::Vlm, "VLM_", None, "VLM_STRICT_SCHEMA"),
    ] {
        let mut env = vec![
            (format!("HINDSIGHT_API_{prefix}MODEL"), "fixture-model"),
            (format!("HINDSIGHT_API_{strict}"), "true"),
        ];
        assert!(docs.contains(&format!("`HINDSIGHT_API_{prefix}*`")));
        assert!(docs.contains(&format!("`HINDSIGHT_API_{strict}`")));
        if let Some(temperature) = temperature {
            assert!(docs.contains(&format!("`HINDSIGHT_API_{temperature}`")));
            env.push((format!("HINDSIGHT_API_{temperature}"), "0.7"));
        } else {
            env.push(("HINDSIGHT_API_LLM_TEMPERATURE".to_owned(), "0.7"));
        }
        let config = HindsightConfig::from_env_vars(env).unwrap();
        let slot = config.llm_slot(operation);
        assert_eq!(slot.model, "fixture-model");
        assert!(slot.strict_schema);
        assert_eq!(slot.temperature, Some(0.7));
    }
}

#[test] // D-058
fn embedding_key_fallback_requires_a_matching_provider_and_destination() {
    for (llm_provider, embedding_provider, endpoint, expected) in [
        ("anthropic", "openai", OPENAI_API_BASE_URL, None),
        ("anthropic", "google", GEMINI_API_BASE_URL, None),
        ("gemini", "openai", OPENAI_API_BASE_URL, None),
        ("openai", "google", GEMINI_API_BASE_URL, None),
        ("openrouter", "openai", OPENAI_API_BASE_URL, None),
        (
            "openai",
            "openai",
            "https://API.OPENAI.COM:443/v1/",
            Some("fixture-key"),
        ),
        (
            "openai-responses",
            "openai",
            OPENAI_API_BASE_URL,
            Some("fixture-key"),
        ),
        ("gemini", "google", GEMINI_API_BASE_URL, Some("fixture-key")),
        ("openai", "openai", "http://api.openai.com/v1", None),
        ("openai", "openai", "https://api.openai.com:9443/v1", None),
        ("openai", "openai", "https://api.openai.com/v2", None),
        ("openai", "openai", "https://gateway.invalid/v1", None),
        ("openai", "openai", "not a URL", None),
        ("openai", "openrouter", OPENAI_API_BASE_URL, None),
    ] {
        let config = HindsightConfig::from_env_vars([
            ("HINDSIGHT_API_EMBEDDINGS_PROVIDER", embedding_provider),
            ("HINDSIGHT_API_LLM_PROVIDER", llm_provider),
            ("HINDSIGHT_API_LLM_API_KEY", "fixture-key"),
        ])
        .unwrap();
        assert!(config.embeddings_openai_api_key.is_none());
        assert!(config.embeddings_gemini_api_key.is_none());
        assert_eq!(
            config.embedding_api_key(endpoint),
            expected,
            "{llm_provider} -> {embedding_provider} at {endpoint}"
        );
    }
}

#[test] // D-058
fn embedding_keys_resolve_after_selecting_a_url() {
    let mut config: HindsightConfig = serde_json::from_value(json!({
        "embeddings_provider": "openai",
        "embeddings_openai_base_url": "https://GATEWAY.invalid/service",
        "llm": {
            "provider": "openai",
            "api_key": "fixture-key",
            "base_url": "https://gateway.invalid:443/service/",
        },
    }))
    .unwrap();
    let destination = config.embeddings_openai_base_url.as_deref().unwrap();
    assert_eq!(config.embedding_api_key(destination), Some("fixture-key"));
    assert_eq!(config.embedding_api_key(OPENAI_API_BASE_URL), None);
    config.llm.base_url = Some("https://name:secret@gateway.invalid/service".into());
    assert_eq!(
        config.embedding_api_key("https://gateway.invalid/service"),
        None
    );
    config.embeddings_openai_api_key = Some("embedding-key".into());
    assert_eq!(
        config.embedding_api_key(OPENAI_API_BASE_URL),
        Some("embedding-key")
    );
    config.llm.provider = LlmProvider::Gemini;
    config.llm.base_url = Some("https://gemini-proxy.invalid".into());
    config.embeddings_provider = "google".into();
    assert_eq!(config.embedding_api_key(GEMINI_API_BASE_URL), None);
    config.embeddings_gemini_api_key = Some("gemini-embedding-key".into());
    assert_eq!(
        config.embedding_api_key(GEMINI_API_BASE_URL),
        Some("gemini-embedding-key")
    );
}

#[test]
fn serialized_config_preserves_defaults_and_non_llm_fields() {
    let config: HindsightConfig = serde_json::from_value(json!({
        "port":9000,
        "retain_chunk_size":1200,
        "database_url":null,
        "worker_slot_reservations":{"consolidation":5},
        "unrecognized_field":true,
    }))
    .unwrap();
    assert_eq!(config.port, 9000);
    assert_eq!(config.retain_chunk_size, 1200);
    assert_eq!(config.worker_slot_reservations["consolidation"], 5);
    assert!(config.database_url.is_none());
    assert_eq!(config.reflect_llm.timeout, 30.0);
    assert!(serde_json::from_value::<HindsightConfig>(json!({"port":null})).is_err());
}

#[test] // D-048
fn serialized_llm_overrides_can_clear_values_without_sending_inherited_credentials_to_new_endpoints()
 {
    let config: HindsightConfig = serde_json::from_value(json!({
        "llm": {
            "base_url": "https://gateway.invalid/v1",
            "api_key": "base-fixture",
            "default_headers": {"X-Fixture":"base-fixture"},
            "extra_body": {"seed":23}
        },
        "retain_llm": {"base_url":"https://gateway.invalid/v1/", "api_key": null},
        "reflect_llm": {"base_url":"https://gateway.invalid/v2", "api_key":"reflect-fixture"},
        "consolidation_llm": {"base_url":null},
        "vlm": {"provider":"gemini"},
    }))
    .unwrap();
    assert!(config.retain_llm.api_key.is_none());
    assert!(config.retain_llm.default_headers.is_some() && config.retain_llm.extra_body.is_some());
    assert_eq!(
        config.reflect_llm.api_key.as_deref(),
        Some("reflect-fixture")
    );
    assert!(config.consolidation_llm.base_url.is_none());
    assert!(config.consolidation_llm.api_key.is_none());
    assert!(config.vlm.api_key.is_none() && config.vlm.base_url.is_none());
    for slot in [&config.reflect_llm, &config.consolidation_llm, &config.vlm] {
        assert!(slot.default_headers.is_none() && slot.extra_body.is_none());
    }
    for field in ["provider", "model", "timeout"] {
        assert!(serde_json::from_value::<HindsightConfig>(json!({"llm":{(field):null}})).is_err());
    }
}

#[test] // D-048
fn llm_endpoint_override_does_not_inherit_credentials_or_headers() {
    let config = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_LLM_API_KEY", "base-only"),
        (
            "HINDSIGHT_API_LLM_DEFAULT_HEADERS",
            r#"{"authorization":"base-only"}"#,
        ),
        (
            "HINDSIGHT_API_REFLECT_LLM_BASE_URL",
            "https://gateway.invalid/v1",
        ),
    ])
    .unwrap();
    assert_eq!(config.retain_llm.api_key.as_deref(), Some("base-only"));
    assert_eq!(
        config.reflect_llm.base_url.as_deref(),
        Some("https://gateway.invalid/v1")
    );
    assert!(config.reflect_llm.api_key.is_none());
    assert!(config.reflect_llm.default_headers.is_none());
}

#[test] // D-048
fn llm_credentials_follow_the_normalized_full_endpoint() {
    for (provider, base, retain, same_destination) in [
        (
            "openai",
            "HTTPS://Gateway.Invalid:443/v1",
            "https://gateway.invalid/v1/",
            true,
        ),
        (
            "openai",
            "https://gateway.invalid/v1/",
            "https://gateway.invalid/v2/",
            false,
        ),
        (
            "openai",
            "https://gateway.invalid/a%2Fb/",
            "https://gateway.invalid/a/b",
            false,
        ),
        (
            "ollama",
            "http://localhost:11434",
            "http://localhost:11434/v1/",
            true,
        ),
        (
            "lmstudio",
            "http://localhost:1234",
            "http://localhost:1234/v1/",
            true,
        ),
    ] {
        let config = HindsightConfig::from_env_vars([
            ("HINDSIGHT_API_LLM_PROVIDER", provider),
            ("HINDSIGHT_API_LLM_BASE_URL", base),
            ("HINDSIGHT_API_LLM_API_KEY", "base-only"),
            (
                "HINDSIGHT_API_LLM_DEFAULT_HEADERS",
                r#"{"authorization":"base-only"}"#,
            ),
            ("HINDSIGHT_API_LLM_EXTRA_BODY", r#"{"fixture":true}"#),
            ("HINDSIGHT_API_RETAIN_LLM_BASE_URL", retain),
        ])
        .unwrap();
        let slot = config.retain_llm;
        assert_eq!(
            slot.api_key.as_deref(),
            same_destination.then_some("base-only"),
            "{base} -> {retain}"
        );
        assert_eq!(slot.default_headers.is_some(), same_destination);
        assert_eq!(slot.extra_body.is_some(), same_destination);
    }
}

#[test]
fn llm_slot_limits_match_in_environment_and_json() {
    for (name, setting, value) in [
        ("temperature", "TEMPERATURE", json!(3.0)),
        ("max_concurrent", "MAX_CONCURRENT", json!(0)),
        ("max_retries", "MAX_RETRIES", json!(-1)),
        ("initial_backoff", "INITIAL_BACKOFF", json!(-1)),
        ("max_backoff", "MAX_BACKOFF", json!(-1)),
        ("timeout", "TIMEOUT", json!(1e-12)),
        ("timeout", "TIMEOUT", json!(1e30)),
        ("connect_timeout", "CONNECT_TIMEOUT", json!(0)),
    ] {
        let key = format!("HINDSIGHT_API_LLM_{setting}");
        let from_env = HindsightConfig::from_env_vars([(key.as_str(), value.to_string())])
            .unwrap_err()
            .to_string();
        let from_json = serde_json::from_value::<LlmSlotConfig>(json!({(name): value}))
            .unwrap_err()
            .to_string();
        assert!(from_env.contains(&key), "{from_env}");
        assert!(from_json.contains(setting), "{from_json}");
    }
    let bad_reflect =
        HindsightConfig::from_env_vars([("HINDSIGHT_API_LLM_TEMPERATURE_REFLECT", "3.0")])
            .unwrap_err()
            .to_string();
    assert!(bad_reflect.contains("HINDSIGHT_API_LLM_TEMPERATURE_REFLECT"));
    let edges: LlmSlotConfig = serde_json::from_value(json!({"temperature": 2.0, "initial_backoff": 0, "max_backoff": 0, "max_retries": 0, "max_concurrent":1})).unwrap();
    assert_eq!(edges.temperature, Some(2.0));
    let from_env =
        HindsightConfig::from_env_vars([("HINDSIGHT_API_LLM_TEMPERATURE", "off")]).unwrap();
    let from_json: LlmSlotConfig = serde_json::from_value(json!({"temperature":null})).unwrap();
    assert_eq!(from_env.llm.temperature, from_json.temperature);
    assert_eq!(from_env.reflect_llm.temperature, None);
}

#[test]
fn reflect_timeout_uses_its_override_then_the_explicit_base_timeout() {
    for (global, reflect, base_timeout, reflect_timeout) in [
        (None, None, 120.0, 30.0),
        (Some(""), Some(""), 120.0, 30.0),
        (Some("120"), None, 120.0, 120.0),
        (Some("54"), Some("17"), 54.0, 17.0),
        (None, Some("17"), 120.0, 17.0),
    ] {
        let vars = global
            .map(|value| ("HINDSIGHT_API_LLM_TIMEOUT", value))
            .into_iter()
            .chain(reflect.map(|value| ("HINDSIGHT_API_REFLECT_LLM_TIMEOUT", value)));
        let config = HindsightConfig::from_env_vars(vars).unwrap();
        assert_eq!(config.llm.timeout, base_timeout);
        assert_eq!(config.reflect_llm.timeout, reflect_timeout);
    }
    for invalid in ["0", "   "] {
        let error = HindsightConfig::from_env_vars([("HINDSIGHT_API_LLM_TIMEOUT", invalid)])
            .unwrap_err()
            .to_string();
        assert!(error.contains("HINDSIGHT_API_LLM_TIMEOUT"));
    }
}

#[test] // D-044
fn llm_routing_is_rejected_during_configuration() {
    for (key, value) in [
        ("HINDSIGHT_API_LLM_1_PROVIDER", "openai"),
        ("HINDSIGHT_API_RETAIN_LLM_3_API_KEY", "private"),
        (
            "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_STRATEGY",
            "not-json",
        ),
        ("HINDSIGHT_API_VLM_12_MODEL", "vision-model"),
    ] {
        let error = HindsightConfig::from_env_vars([(key, value)])
            .unwrap_err()
            .to_string();
        assert!(error.contains(key), "{error}");
        assert!(error.contains("gateway"), "{error}");
        assert!(!error.contains(value), "{error}");
    }
    assert!(
        HindsightConfig::from_env_vars([
            ("HINDSIGHT_API_REFLECT_LLM_STRATEGY", "null"),
            ("HINDSIGHT_API_LLM_STRATEGY", ""),
        ])
        .is_ok()
    );
    for legacy in [
        json!({"members":[{"provider":"openai"}]}),
        json!({"strategy":{"mode":"failover"}}),
    ] {
        assert!(serde_json::from_value::<LlmSlotConfig>(legacy).is_err());
    }
}

#[test]
fn llm_provider_names_and_defaults_use_the_same_catalog() {
    let config = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_LLM_PROVIDER", "  OPENAI-RESPONSES  "),
        ("HINDSIGHT_API_VLM_PROVIDER", "ollama-cloud"),
    ])
    .unwrap();
    assert_eq!(config.llm.provider, LlmProvider::OpenAiResponses);
    assert_eq!(config.llm.provider.as_str(), "openai-responses");
    assert_eq!(config.llm.model, "gpt-5.6");
    assert_eq!(config.vlm.provider, LlmProvider::OllamaCloud);
    assert_eq!(config.vlm.model, "gemma3:12b");
    let slot: LlmSlotConfig = serde_json::from_value(json!({"provider":" GEMINI "})).unwrap();
    assert_eq!(slot.provider, LlmProvider::Gemini);
    assert_eq!(slot.model, "gemini-3.8-flash");
    let explicit: LlmSlotConfig =
        serde_json::from_value(json!({"provider":"gemini", "model":"gemini-custom"})).unwrap();
    assert_eq!(explicit.model, "gemini-custom");
    assert_eq!(
        serde_json::from_value::<LlmSlotConfig>(json!({}))
            .unwrap()
            .model,
        LlmSlotConfig::default().model
    );
    assert!(
        serde_json::from_value::<LlmSlotConfig>(json!({"provider":"gemini", "model":""})).is_err()
    );
    assert!(serde_json::from_value::<LlmSlotConfig>(json!({"provider":"invalid"})).is_err());
}

#[derive(Default)]
struct Store {
    rows: Mutex<BTreeMap<(Option<String>, String), JsonObject>>,
    loads: AtomicUsize,
}

#[async_trait]
impl BankConfigStore for Store {
    async fn load(&self, bank: &str, ctx: &RequestContext) -> Result<Option<JsonObject>> {
        self.loads.fetch_add(1, Ordering::Relaxed);
        Ok(self
            .rows
            .lock()
            .unwrap()
            .get(&(ctx.schema.clone(), bank.into()))
            .cloned())
    }

    async fn mutate(
        &self,
        bank: &str,
        ctx: &RequestContext,
        create_if_missing: bool,
        mutation: Box<BankConfigMutation<'_>>,
    ) -> Result<()> {
        let mut rows = self.rows.lock().unwrap();
        let key = (ctx.schema.clone(), bank.into());
        let result = match rows.get(&key) {
            Some(current) => mutation(current.clone())?,
            None if create_if_missing => mutation(JsonObject::new())?,
            None => return Ok(()),
        };
        rows.insert(key, result);
        Ok(())
    }
}

struct Tenant {
    restricted: bool,
}

#[async_trait]
impl TenantConfigProvider for Tenant {
    async fn overrides(&self, ctx: &RequestContext) -> Result<JsonObject> {
        if ctx.tenant_id.as_deref() == Some("unavailable") {
            return Err(Error::BadRequest("Tenant settings unavailable".into()));
        }
        Ok(object(json!({
            "HINDSIGHT_API_RETAIN_CHUNK_SIZE": if ctx.tenant_id.as_deref() == Some("other") { 2100 } else { 2600 },
            "llm_api_key": "ignored",
        })))
    }

    async fn allowed_fields(
        &self,
        _bank: &str,
        _ctx: &RequestContext,
    ) -> Result<Option<Vec<String>>> {
        Ok(self.restricted.then(|| vec!["retain_chunk_size".into()]))
    }
}

fn object(value: Value) -> JsonObject {
    let Value::Object(value) = value else {
        panic!("expected a JSON object");
    };
    value
}

#[tokio::test]
async fn hierarchy_fallback_freshness_normalization_and_permissions() {
    let store = Arc::new(Store::default());
    let resolver = ConfigResolver::new(
        Arc::new(HindsightConfig::default()),
        store.clone(),
        Some(Arc::new(Tenant { restricted: false })),
    );
    let ctx = RequestContext {
        schema: Some("test".into()),
        ..RequestContext::default()
    };
    let other_tenant = ctx.derive(|context| context.tenant_id = Some("other".into()));
    let other_schema = ctx.derive(|context| context.schema = Some("other_schema".into()));
    let unavailable = ctx.derive(|context| context.tenant_id = Some("unavailable".into()));
    let bank = "bank";
    store.mutate(bank, &ctx, true, Box::new(Ok)).await.unwrap();
    for (context, chunk_size) in [
        (&ctx, 2600),
        (&ctx, 2600),
        (&other_tenant, 2100),
        (&unavailable, 3000),
    ] {
        let config = resolver.resolve(bank, context).await.unwrap();
        assert_eq!(config.retain_chunk_size, chunk_size);
    }
    assert_eq!(store.loads.load(Ordering::Relaxed), 1);

    let view = resolver.update(bank, object(json!({
        "HINDSIGHT_API_RETAIN_CHUNK_SIZE": 4000, "knowledge_page_default_trigger": {"mode": "delta"}
    })), &ctx).await.unwrap();
    assert_eq!(view.config["retain_chunk_size"], 4000);
    assert_eq!(view.overrides["page_default_trigger"]["mode"], "delta");
    assert!(!view.config.contains_key("llm_api_key"));
    assert!(!view.config.contains_key("database_url"));
    assert_eq!(
        resolver
            .resolve(bank, &ctx)
            .await
            .unwrap()
            .retain_chunk_size,
        4000
    );
    assert_eq!(
        resolver
            .resolve(bank, &other_schema)
            .await
            .unwrap()
            .retain_chunk_size,
        2600
    );
    assert_eq!(normalize_config_key("LLM_MODEL"), "llm_model");

    let restricted = ConfigResolver::new(
        Arc::new(HindsightConfig::default()),
        store.clone(),
        Some(Arc::new(Tenant { restricted: true })),
    );
    let filtered = restricted.get_bank_config(bank, &ctx).await.unwrap();
    assert_eq!(filtered.config, object(json!({"retain_chunk_size": 4000})));
    assert_eq!(filtered.overrides, filtered.config);
    assert!(matches!(
        restricted
            .update(bank, object(json!({"recall_max_tokens": 123})), &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));

    let view = resolver
        .update(bank, object(json!({"retain_chunk_size":null})), &ctx)
        .await
        .unwrap();
    assert_eq!(view.config["retain_chunk_size"], 2600);
    assert!(!view.overrides.contains_key("retain_chunk_size"));
    resolver.reset(bank, &ctx).await.unwrap();
    assert!(
        resolver
            .get_bank_config(bank, &ctx)
            .await
            .unwrap()
            .overrides
            .is_empty()
    );
}

#[tokio::test]
async fn tenant_fallback_shares_bank_projection_without_leaking_other_tenant_settings() {
    let context = RequestContext {
        schema: Some("test".into()),
        tenant_id: Some("unavailable".into()),
        ..Default::default()
    };
    let store = Arc::new(Store::default());
    store
        .mutate(
            "bank",
            &context,
            true,
            Box::new(|_| Ok(object(json!({"recall_max_tokens": 512})))),
        )
        .await
        .unwrap();
    let resolver = ConfigResolver::new(
        Arc::new(HindsightConfig::default()),
        store,
        Some(Arc::new(Tenant { restricted: false })),
    );
    let first = resolver.resolve("bank", &context).await.unwrap();
    let other = resolver
        .resolve(
            "bank",
            &context.derive(|ctx| ctx.tenant_id = Some("other".into())),
        )
        .await
        .unwrap();
    let again = resolver.resolve("bank", &context).await.unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    assert_eq!(first.retain_chunk_size, 3000);
    assert_eq!(first.recall_max_tokens, 512);
    assert_eq!(other.retain_chunk_size, 2100);
    assert_eq!(other.recall_max_tokens, 512);
}

#[tokio::test]
async fn rejects_invalid_types_shapes_and_cross_field_updates_without_creating_bank() {
    let store = Arc::new(Store::default());
    let resolver = ConfigResolver::new(Arc::new(HindsightConfig::default()), store.clone(), None);
    let ctx = RequestContext::default();
    for patch in [
        json!({"unknown_field": 1}),
        json!({"LLM_API_KEY": "undisclosed"}),
        json!({"retain_chunk_size": true}),
        json!({"retain_chunk_size": 0}),
        json!({"retain_strategies":{"tiny": {"retain_chunk_size": null}}}),
        json!({"retain_strategies":{"tiny": {"HINDSIGHT_API_ENTITY_LABELS": [{"type":"text"}]}}}),
        json!({"retain_strategies":{" ": {}}}),
        json!({"retain_strategies":{"tiny": ""}}),
        json!({"retain_strategies":{"huge":{"retain_chunk_size": 64000}}}),
        json!({"entity_labels":{"attributes":[{"foo":"bar"}]}}),
        json!({"default_timezone": "not a zone"}),
        json!({"recall_budget_min": 2001}),
        json!({"recall_budget_fixed_low": 0}),
        json!({"recall_budget_fixed_mid": "100"}),
        json!({"recall_budget_function": "unknown"}),
        json!({"recall_budget_adaptive_mid": 1.01}),
        json!({"disposition_skepticism": 6}),
        json!({"consolidation_strategies": [{"scopes":[{"tags_match":"any"}]}]}),
        json!({"consolidation_strategies": [{"scopes":[{"tags":"work"}]}]}),
        json!({"reflect_default_options": {"reflect_search_observations_max_tokens":0}}),
        json!({"page_default_trigger": {"refresh_cron":"bad cron"}}),
        json!({"page_default_trigger": {"refresh_cron":"0 3 * * *", "refresh_after_consolidation":true}}),
        json!({"page_default_trigger": {"tag_groups":[{"tags":["work"],"resolve":"fuzzy"}]}}),
    ] {
        assert!(
            matches!(
                resolver
                    .update("invalid", object(patch.clone()), &ctx)
                    .await,
                Err(Error::BadRequest(_))
            ),
            "{patch}"
        );
    }
    assert!(store.load("invalid", &ctx).await.unwrap().is_none());
    let validated = resolver
        .validate_updates(
            "bank",
            object(json!({"HINDSIGHT_API_RETAIN_CHUNK_SIZE": 5000})),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(validated, object(json!({"retain_chunk_size": 5000})));
    assert!(store.load("bank", &ctx).await.unwrap().is_none());
    resolver
        .update(
            "bank",
            object(json!({
                "retain_chunk_size": 5000, "retain_strategies": {"tiny": {
                    "HINDSIGHT_API_RETAIN_CHUNK_SIZE": 999,
                    "retain_chunk_size": 1000,
                    "HINDSIGHT_API_RETAIN_STRUCTURED_CHUNK_SIZE": 200,
                    "database_url": "ignored"
                }}
            })),
            &ctx,
        )
        .await
        .unwrap();
    resolver
        .update(
            "bank",
            object(json!({
                "retain_chunk_size": 6000, "retain_default_strategy":"tiny"
            })),
            &ctx,
        )
        .await
        .unwrap();
    let config = resolver.resolve("bank", &ctx).await.unwrap();
    assert!(config.retain_structured_chunk_size.is_none());
    let applied = apply_strategy(&config, None).unwrap();
    assert_eq!(applied.retain_structured_chunk_size, Some(200));
    assert_eq!(applied.retain_chunk_size, 1000);
    assert_eq!(applied.database_url, config.database_url);
    let view = resolver.get_bank_config("bank", &ctx).await.unwrap();
    assert_eq!(
        view.overrides["retain_strategies"]["tiny"],
        json!({"retain_chunk_size": 1000, "retain_structured_chunk_size": 200})
    );
    assert!(
        apply_strategy(&config, Some("unknown"))
            .unwrap()
            .retain_structured_chunk_size
            .is_none()
    );
}

#[test]
fn startup_validates_base_retain_budget_and_canonical_strategy_fields() {
    assert!(
        HindsightConfig::from_env_vars([
            ("HINDSIGHT_API_RETAIN_CHUNK_SIZE", "3000"),
            ("HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS", "1000"),
        ])
        .is_err()
    );
    assert!(
        HindsightConfig::from_env_vars([(
            "HINDSIGHT_API_RETAIN_STRATEGIES",
            r#"{"tiny":{"HINDSIGHT_API_ENTITY_LABELS":[{"type":"text"}]}}"#,
        )])
        .is_err()
    );
    let no_llm = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_LLM_PROVIDER", "none"),
        ("HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS", "1000"),
    ])
    .unwrap();
    assert_eq!(
        apply_strategy(&no_llm, None).unwrap().retain_chunk_size,
        3000
    );
    assert_eq!(
        apply_strategy(&no_llm, Some("unknown"))
            .unwrap()
            .retain_chunk_size,
        3000
    );
}

#[tokio::test]
async fn disabled_writes_leave_reads_available() {
    let resolver = ConfigResolver::new(
        Arc::new(HindsightConfig {
            enable_bank_config_api: false,
            ..HindsightConfig::default()
        }),
        Arc::new(Store::default()),
        None,
    );
    let ctx = RequestContext::default();
    assert!(resolver.get_bank_config("bank", &ctx).await.is_ok());
    assert!(matches!(
        resolver.update("bank", JsonObject::new(), &ctx).await,
        Err(Error::NotFound(_))
    ));
    assert!(matches!(
        resolver.reset("bank", &ctx).await,
        Err(Error::NotFound(_))
    ));
}

#[test]
fn python_env_forms_for_recall_boosts_and_worker_reservations() {
    let config = HindsightConfig::from_env_vars([
        (
            "HINDSIGHT_API_RECALL_STRATEGY_BOOSTS",
            "graph, temporal:high, typo:low",
        ),
        ("HINDSIGHT_API_WORKER_CONSOLIDATION_RESERVED_SLOTS", "0"),
        ("HINDSIGHT_API_WORKER_RETAIN_MAX_SLOTS", "3"),
        (
            "HINDSIGHT_API_WORKER_CONSOLIDATION_BANK_PRIORITY",
            "team*:2,foo:bar:5,*:1",
        ),
    ])
    .unwrap();
    assert_eq!(
        config.recall_strategy_boosts,
        object(json!({"graph":"medium","temporal":"high"}))
    );
    assert_eq!(
        config.worker_slot_reservations,
        BTreeMap::from([("retain".into(), 3)])
    );
    assert_eq!(
        config.worker_consolidation_bank_priority,
        BTreeMap::from([("*".into(), 1), ("foo:bar".into(), 5), ("team*".into(), 2)])
    );
}

struct ConcurrentStore {
    inner: Store,
    writers: tokio::sync::Barrier,
}

#[async_trait]
impl BankConfigStore for ConcurrentStore {
    async fn load(&self, bank: &str, ctx: &RequestContext) -> Result<Option<JsonObject>> {
        self.inner.load(bank, ctx).await
    }

    async fn mutate(
        &self,
        bank: &str,
        ctx: &RequestContext,
        create_if_missing: bool,
        mutation: Box<BankConfigMutation<'_>>,
    ) -> Result<()> {
        self.writers.wait().await;
        self.inner
            .mutate(bank, ctx, create_if_missing, mutation)
            .await
    }
}

#[tokio::test]
async fn concurrent_patches_cannot_commit_inconsistent_budget_bounds() {
    let resolver = ConfigResolver::new(
        Arc::new(HindsightConfig::default()),
        Arc::new(ConcurrentStore {
            inner: Store::default(),
            writers: tokio::sync::Barrier::new(2),
        }),
        None,
    );
    let ctx = RequestContext::default();
    let (lower, upper) = tokio::join!(
        resolver.update("bank", object(json!({"recall_budget_min": 1000})), &ctx),
        resolver.update("bank", object(json!({"recall_budget_max": 500})), &ctx),
    );
    assert_ne!(lower.is_ok(), upper.is_ok());
    assert!(matches!(lower.and(upper), Err(Error::BadRequest(_))));
    let config = resolver.resolve("bank", &ctx).await.unwrap();
    assert!(config.recall_budget_min <= config.recall_budget_max);
}

#[tokio::test]
async fn legacy_rows_can_clear_overrides_and_supply_profile_columns() {
    use hs_core::types::{Bank, Disposition};
    use uuid::Uuid;

    let store = Arc::new(Store::default());
    let ctx = RequestContext::default();
    let overrides = object(json!({
        "HINDSIGHT_API_DISPOSITION_SKEPTICISM": 4,
        "reflect_mission": null,
        "observations_mission": {"legacy":true},
        "retain_chunk_size": "old invalid config",
        "retain_strategies": {"text": {
            "retain_mission": {"legacy":true},
            "retain_structured_chunk_size": null
        }}
    }));
    store
        .mutate("legacy", &ctx, true, Box::new(|_| Ok(overrides.clone())))
        .await
        .unwrap();
    let resolver = ConfigResolver::new(Arc::new(HindsightConfig::default()), store, None);
    let now = hs_core::time::utc_now();
    let bank = Bank {
        bank_id: "legacy".into(),
        name: None,
        disposition: Disposition {
            empathy: 5,
            ..Disposition::default()
        },
        created_at: now,
        updated_at: now,
        mission: Some("legacy mission".into()),
        last_consolidated_at: None,
        mission_changed_at: None,
        config: overrides,
        internal_id: Uuid::nil(),
        kind: "memory".into(),
    };
    let profile = resolver.get_bank_profile(&bank, &ctx).await.unwrap();
    assert_eq!(profile.mission.as_deref(), Some("legacy mission"));
    assert_eq!(
        profile.disposition,
        Disposition {
            skepticism: 4,
            literalism: 3,
            empathy: 5
        }
    );
    let config = resolver.resolve("legacy", &ctx).await.unwrap();
    assert_eq!(config.retain_chunk_size, 3000);
    assert_eq!(
        config.observations_mission.as_deref(),
        Some(r#"{"legacy":true}"#)
    );
    let strategy = apply_strategy(&config, Some("text")).unwrap();
    assert_eq!(
        strategy.retain_mission.as_deref(),
        Some(r#"{"legacy":true}"#)
    );
    assert!(strategy.retain_structured_chunk_size.is_none());
}

#[test]
fn revised_startup_defaults_and_unsupported_backends() {
    let config = HindsightConfig::from_env_vars([] as [(&str, &str); 0]).unwrap();
    assert_eq!(config.worker_poll_interval_ms, 5_000); // D-021
    assert_eq!(config.vector_index_min_rows, 10_000); // D-020
    assert_eq!(config.bank_info_cache_ttl_seconds, 5.0); // D-040

    let config = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_WORKER_POLL_INTERVAL_MS", "500"),
        ("HINDSIGHT_API_VECTOR_INDEX_MIN_ROWS", "0"),
    ])
    .unwrap();
    assert_eq!(config.worker_poll_interval_ms, 500);
    assert_eq!(config.vector_index_min_rows, 0);

    for (key, value) in [
        ("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "openai-codex"), // D-003
        ("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "litellm-sdk"),
        ("HINDSIGHT_API_RERANKER_PROVIDER", "flashrank"), // D-004
        ("HINDSIGHT_API_RERANKER_PROVIDER", "jina-mlx"),
        ("HINDSIGHT_API_RERANKER_PROVIDER", "litellm-sdk"),
        ("HINDSIGHT_API_TEXT_SEARCH_EXTENSION", "pg_search"), // D-008
        ("HINDSIGHT_API_DATABASE_URL", "pg0://test"),         // D-009
        ("HINDSIGHT_API_QUERY_ANALYZER", "dateparser"),       // D-005
    ] {
        assert!(
            matches!(
                HindsightConfig::from_env_vars([(key, value)]),
                Err(Error::BadRequest(_))
            ),
            "{key}={value}"
        );
    }
}

#[tokio::test]
async fn cache_invalidation_is_scoped_to_the_written_bank_and_schema() {
    let store = Arc::new(Store::default());
    let resolver = ConfigResolver::new(Arc::new(HindsightConfig::default()), store.clone(), None);
    let default = RequestContext::default();
    let another_schema = default.derive(|ctx| ctx.schema = Some("another_schema".into()));
    let another_tenant = default.derive(|ctx| ctx.tenant_id = Some("another_tenant".into()));
    for (bank, ctx) in [
        ("first", &default),
        ("second", &default),
        ("first", &another_schema),
    ] {
        store.mutate(bank, ctx, true, Box::new(Ok)).await.unwrap();
    }
    resolver.resolve("first", &default).await.unwrap();
    resolver.resolve("second", &default).await.unwrap();
    resolver.resolve("first", &another_schema).await.unwrap();
    resolver.resolve("first", &another_tenant).await.unwrap();
    assert_eq!(store.loads.load(Ordering::Relaxed), 3);

    resolver
        .update(
            "first",
            object(json!({"retain_chunk_size": 1200})),
            &default,
        )
        .await
        .unwrap();
    resolver.resolve("second", &default).await.unwrap();
    resolver.resolve("first", &another_schema).await.unwrap();
    assert_eq!(store.loads.load(Ordering::Relaxed), 3);
    let updated = resolver.resolve("first", &default).await.unwrap();
    let cached = resolver.resolve("first", &default).await.unwrap();
    assert_eq!(updated.retain_chunk_size, 1200);
    assert!(Arc::ptr_eq(&updated, &cached));

    resolver.reset("first", &default).await.unwrap();
    resolver.resolve("second", &default).await.unwrap();
    resolver.resolve("first", &another_schema).await.unwrap();
    assert_eq!(
        resolver
            .resolve("first", &default)
            .await
            .unwrap()
            .retain_chunk_size,
        3000
    );
    assert_eq!(store.loads.load(Ordering::Relaxed), 5);
}

#[derive(Default)]
struct PausedStore {
    inner: Store,
    snapshot_taken: tokio::sync::Notify,
    release: tokio::sync::Notify,
    pause_first_load: std::sync::atomic::AtomicBool,
}

#[async_trait]
impl BankConfigStore for PausedStore {
    async fn load(&self, bank: &str, ctx: &RequestContext) -> Result<Option<JsonObject>> {
        let pause = self.pause_first_load.swap(false, Ordering::Relaxed);
        let snapshot = self.inner.load(bank, ctx).await?;
        if pause {
            self.snapshot_taken.notify_one();
            self.release.notified().await;
        }
        Ok(snapshot)
    }

    async fn mutate(
        &self,
        bank: &str,
        ctx: &RequestContext,
        create_if_missing: bool,
        mutation: Box<BankConfigMutation<'_>>,
    ) -> Result<()> {
        self.inner
            .mutate(bank, ctx, create_if_missing, mutation)
            .await
    }
}

#[tokio::test]
async fn simultaneous_cache_misses_share_a_load() {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let ctx = RequestContext::default();
        let store = Arc::new(PausedStore::default());
        store.mutate("bank", &ctx, true, Box::new(Ok)).await.unwrap();
        store.pause_first_load.store(true, Ordering::Relaxed);
        let resolver = ConfigResolver::new(Arc::new(HindsightConfig::default()), store.clone(), None);
        let first = resolver.resolve("bank", &ctx);
        let wait_and_read = async {
            store.snapshot_taken.notified().await;
            let second = resolver.resolve("bank", &ctx);
            tokio::pin!(second);
            tokio::select! {
                biased;
                result = &mut second => panic!("concurrent read escaped the pending load: {result:?}"),
                () = tokio::task::yield_now() => {}
            }
            store.release.notify_one();
            second.await.unwrap()
        };
        let (first, second) = tokio::join!(first, wait_and_read);
        assert!(Arc::ptr_eq(&first.unwrap(), &second));
        assert_eq!(store.inner.loads.load(Ordering::Relaxed), 1);
    }).await.unwrap();
}

#[tokio::test]
async fn in_flight_read_cannot_repopulate_a_written_bank() {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let ctx = RequestContext::default();
        let store = Arc::new(PausedStore::default());
        store
            .mutate("bank", &ctx, true, Box::new(Ok))
            .await
            .unwrap();
        store.pause_first_load.store(true, Ordering::Relaxed);
        let resolver =
            ConfigResolver::new(Arc::new(HindsightConfig::default()), store.clone(), None);
        let first = resolver.resolve("bank", &ctx);
        let write_and_read = async {
            store.snapshot_taken.notified().await;
            resolver
                .update("bank", object(json!({"retain_chunk_size": 1300})), &ctx)
                .await
                .unwrap();
            assert_eq!(
                resolver
                    .resolve("bank", &ctx)
                    .await
                    .unwrap()
                    .retain_chunk_size,
                1300
            );
            store.release.notify_one();
        };
        let (first, ()) = tokio::join!(first, write_and_read);
        assert_eq!(first.unwrap().retain_chunk_size, 3000);
        assert_eq!(
            resolver
                .resolve("bank", &ctx)
                .await
                .unwrap()
                .retain_chunk_size,
            1300
        );
        assert_eq!(store.inner.loads.load(Ordering::Relaxed), 2);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn missing_rows_and_disabled_cache_are_refetched() {
    let ctx = RequestContext::default();
    let store = Arc::new(Store::default());
    let global = Arc::new(HindsightConfig::default());
    let resolver = ConfigResolver::new(global, store.clone(), None);
    assert_eq!(
        resolver
            .resolve("new", &ctx)
            .await
            .unwrap()
            .retain_chunk_size,
        3000
    );

    store
        .mutate(
            "new",
            &ctx,
            true,
            Box::new(|_| Ok(object(json!({"retain_chunk_size": 1400})))),
        )
        .await
        .unwrap();
    assert_eq!(
        resolver
            .resolve("new", &ctx)
            .await
            .unwrap()
            .retain_chunk_size,
        1400
    );

    let disabled = Arc::new(HindsightConfig {
        bank_info_cache_ttl_seconds: 0.0,
        ..HindsightConfig::default()
    });
    let resolver = ConfigResolver::new(disabled, store.clone(), None);
    for _ in 0..2 {
        resolver.resolve("new", &ctx).await.unwrap();
    }
    assert_eq!(store.loads.load(Ordering::Relaxed), 4);
}

#[tokio::test]
async fn profile_update_does_not_recreate_a_deleted_bank_and_bypasses_config_route_flag() {
    let store = Arc::new(Store::default());
    let config = HindsightConfig {
        enable_bank_config_api: false,
        ..HindsightConfig::default()
    };
    let resolver = ConfigResolver::new(Arc::new(config), store.clone(), None);
    let ctx = RequestContext::default();
    let updates = object(json!({"reflect_mission":"Remember design decisions"}));
    assert!(matches!(
        resolver
            .update_profile_config("missing", updates.clone(), &ctx, false)
            .await,
        Err(Error::NotFound(_))
    ));
    assert!(store.load("missing", &ctx).await.unwrap().is_none());
    store
        .mutate("existing", &ctx, true, Box::new(Ok))
        .await
        .unwrap();
    assert!(matches!(
        resolver.update("existing", updates.clone(), &ctx).await,
        Err(Error::NotFound(_))
    ));
    let view = resolver
        .update_profile_config("existing", updates, &ctx, false)
        .await
        .unwrap();
    assert_eq!(
        view.overrides["reflect_mission"],
        "Remember design decisions"
    );
}

#[test]
fn mcp_default_bank_legacy_environment_alias_and_global_allowlist() {
    let legacy = HindsightConfig::from_env_vars([
        ("HINDSIGHT_MCP_BANK_ID", "legacy"),
        ("HINDSIGHT_API_MCP_PREFIX", "/custom/mcp"),
        ("HINDSIGHT_API_MCP_ENABLED_TOOLS", ","),
    ])
    .unwrap();
    assert_eq!(legacy.mcp_default_bank_id, "legacy");
    assert_eq!(legacy.mcp_prefix, "/custom/mcp");
    assert_eq!(legacy.mcp_enabled_tools, Some(vec![]));
    let current = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_MCP_DEFAULT_BANK_ID", "current"),
        ("HINDSIGHT_MCP_BANK_ID", "legacy"),
    ])
    .unwrap();
    assert_eq!(current.mcp_default_bank_id, "current");
}
