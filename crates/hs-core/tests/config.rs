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
        BankConfigMutation, BankConfigStore, CONFIGURABLE_FIELDS, ConfigResolver, HindsightConfig,
        LlmStrategyMode, ObservationScopeMode, ObservationScopes, TenantConfigProvider,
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
        ("HINDSIGHT_API_RETAIN_LLM_1_PROVIDER", "mock"),
        ("HINDSIGHT_API_RETAIN_LLM_1_MAX_RETRIES", "4"),
        (
            "HINDSIGHT_API_RETAIN_LLM_1_BASE_URL",
            "https://member.invalid",
        ),
        (
            "HINDSIGHT_API_RETAIN_LLM_1_EXTRA_BODY",
            r#"{"member":true}"#,
        ),
        ("HINDSIGHT_API_RETAIN_LLM_3_PROVIDER", "none"),
        (
            "HINDSIGHT_API_RETAIN_LLM_STRATEGY",
            r#"{"mode":"round-robin","weights":[2,1]}"#,
        ),
    ])
    .unwrap();

    assert_eq!(config.llm.model, "global-model");
    assert_eq!(config.retain_llm.model, "claude-haiku-5-5");
    assert_eq!(
        config.retain_llm.api_key.as_deref(),
        Some("private-override")
    );
    assert!(!config.retain_llm.strict_schema);
    assert_eq!(config.retain_llm.members.len(), 1);
    assert_eq!(config.retain_llm.members[0].model, "mock-model");
    assert_eq!(config.retain_llm.members[0].max_retries, Some(4));
    assert_eq!(config.retain_llm.members[0].timeout, None);
    assert_eq!(
        config.retain_llm.members[0].extra_body.as_ref().unwrap()["member"],
        true
    );
    assert_eq!(
        config.retain_llm.members[0].base_url.as_deref(),
        Some("https://member.invalid")
    );
    assert_eq!(
        config.retain_llm.strategy.unwrap().mode,
        LlmStrategyMode::RoundRobin
    );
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
fn llm_members_preserve_reference_optional_limits() {
    for key in ["HINDSIGHT_API_LLM_TIMEOUT", "HINDSIGHT_API_LLM_MAX_RETRIES"] {
        assert!(matches!(
            HindsightConfig::from_env_vars([(key, "-1")]),
            Err(Error::BadRequest(_))
        ));
    }
    let config = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_LLM_1_PROVIDER", "mock"),
        ("HINDSIGHT_API_LLM_1_TIMEOUT", "-1"),
        ("HINDSIGHT_API_LLM_1_MAX_RETRIES", "-1"),
    ])
    .unwrap();
    assert_eq!(config.llm.members[0].timeout, Some(-1.0));
    assert_eq!(config.llm.members[0].max_retries, Some(-1));
    assert!(matches!(
        HindsightConfig::from_env_vars([
            ("HINDSIGHT_API_LLM_1_PROVIDER", "mock"),
            ("HINDSIGHT_API_LLM_1_TIMEOUT", "invalid"),
        ]),
        Err(Error::BadRequest(_))
    ));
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
