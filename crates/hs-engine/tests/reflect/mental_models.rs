//! End-to-end Doc 09 refreshes through the same mocked provider as Reflect.
use super::*;
use hs_engine::mental_models::{
    CreateMentalModel, QueuedMentalModelRefresh, RefreshMode, RefreshOutcome,
};
use hs_store::{Page, tags::TagFilter};
use serde_json::Map;
use std::time::Duration;

fn model_input() -> CreateMentalModel {
    CreateMentalModel {
        id: Some("compiler".into()),
        name: "Compiler".into(),
        source_query: "Compiler status".into(),
        tags: vec!["team".into()],
        trigger: Some(json!({"mode":"delta","refresh_after_consolidation":true,"exclude_mental_models":true,"min_refresh_interval_seconds":3600}).as_object().unwrap().clone()),
        ..Default::default()
    }
}

fn document(markdown: &str) -> Value {
    call(
        "done",
        json!({"markdown":markdown,"answer_found":true,"memory_ids":["f1"]}),
    )
}

fn recall() -> Value {
    call("recall", json!({"query":"compiler","max_tokens":1000}))
}

#[derive(Default)]
struct PauseBeforeReflect {
    entered: tokio::sync::Notify,
    resume: tokio::sync::Notify,
}

#[async_trait::async_trait]
impl hs_engine::ext::OperationValidator for PauseBeforeReflect {
    async fn validate_reflect(
        &self,
        _: hs_engine::ext::BankAccess<'_>,
        _: &ReflectRequest,
    ) -> hs_engine::ext::Validation<TagFilter> {
        // This runs after the refresh snapshot and before Reflect reads its profile.
        self.entered.notify_one();
        self.resume.notified().await;
        hs_engine::ext::Validation::Accept
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn stale_refresh_never_provisions_or_reads_a_replaced_bank() {
    let provider = MockServer::start().await;
    let (seed, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let scope = TagFilter::default();
    for recreate in [false, true] {
        retain(&seed, &ctx, "source", "Rust compiles packages.", &["team"]).await;
        seed.create_mental_model("bank", model_input(), &scope, &ctx)
            .await
            .unwrap();
        let old_identity = store.get_bank_identity(&s, "bank").await.unwrap().unwrap();
        let config: HindsightConfig = serde_json::from_value(json!({
            "enable_observations":false,
            "llm":{"provider":"none"},
            "mental_model_refresh_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"}
        })).unwrap();
        let pause = Arc::new(PauseBeforeReflect::default());
        let engine = MemoryEngine::with_extensions(
            store.clone(),
            Arc::new(config),
            Arc::new(Embeddings::default()),
            hs_engine::ext::ExtensionSet {
                validator: Some(pause.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let (result, ()) = tokio::join!(
            Box::pin(engine.refresh_mental_model(
                "bank",
                "compiler",
                Some(RefreshMode::Full),
                &scope,
                &ctx,
            )),
            async {
                tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
                    .await
                    .unwrap();
                store.delete_bank(&s, "bank").await.unwrap();
                if recreate {
                    store
                        .ensure_bank(&s, "bank", &BankDefaults::default())
                        .await
                        .unwrap();
                }
                pause.resume.notify_one();
            }
        );
        assert!(matches!(result, Err(Error::Replan)), "{result:?}");
        let identity = store.get_bank_identity(&s, "bank").await.unwrap();
        assert_eq!(identity.is_some(), recreate);
        assert_ne!(identity, Some(old_identity));
    }
    assert!(provider.received_requests().await.unwrap().is_empty());
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
#[allow(clippy::too_many_lines)] // Shared fixture checks the durable checkpoint, scoped delta and webhook lifecycle.
async fn queued_full_refresh_checkpoint_and_scoped_delta() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![recall(), document("## Compiler\n\nRust compiles packages.")],
    )
    .await;
    let (engine, store, ctx) = fixture(
        &provider,
        json!({"enable_observations":false,"enable_mental_model_history":true}),
    )
    .await;
    let s = Schema::from_context(&ctx).unwrap();
    let hook = Uuid::new_v4();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,url,event_types) VALUES($1,'bank','https://example.invalid',ARRAY['mental_model.refreshed'])",s.qualify("webhooks")))).bind(hook).execute(store.pool()).await.unwrap();
    let first = retain(&engine, &ctx, "first", "Rust compiles packages.", &["team"]).await;
    let scope = TagFilter::default();
    let created = engine
        .create_mental_model("bank", model_input(), &scope, &ctx)
        .await
        .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, created.operation_id);
    assert_malformed_metadata_rejected(&engine, &store, &s, &job, &ctx).await;
    let result = Box::pin(engine.run_queued_mental_model_refresh("bank", &job, &ctx))
        .await
        .unwrap();
    assert!(
        matches!(result, QueuedMentalModelRefresh::Completed { result } if result.outcome==RefreshOutcome::ContentWritten && result.mode_fallback_reason.as_deref()==Some("no_baseline_content"))
    );
    assert!(matches!(
        Box::pin(engine.run_queued_mental_model_refresh("bank", &job, &ctx))
            .await
            .unwrap(),
        QueuedMentalModelRefresh::Completed { .. }
    ));
    assert!(
        store
            .complete_operation(&s, "bank", job.operation_id, "worker", Map::default())
            .await
            .unwrap()
    );
    assert_refresh_delivery(&store, &s, hook, job.operation_id).await;
    let initial = store
        .get_mental_model(&s, "bank", "compiler")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        initial.content.trim_end(),
        "## Compiler\n\nRust compiles packages."
    );
    assert_eq!(initial.structured_content.as_ref().unwrap()["version"], 2);
    assert_eq!(
        initial.reflect_response.as_ref().unwrap()["based_on"]["world"][0]["id"],
        json!(first)
    );
    for kind in [
        "experience",
        "opinion",
        "observation",
        "mental-models",
        "directives",
    ] {
        assert_eq!(
            initial.reflect_response.as_ref().unwrap()["based_on"][kind],
            json!([])
        );
    }
    assert!(initial.last_memory_seen_at.is_some());
    assert!(
        initial
            .reflect_response
            .as_ref()
            .unwrap()
            .get("trace")
            .is_none()
    );
    assert!(!engine.mental_model_is_stale(&initial, &ctx).await.unwrap());
    retain(
        &engine,
        &ctx,
        "unrelated",
        "Compiler trivia outside the scope.",
        &["other"],
    )
    .await;
    assert!(!engine.mental_model_is_stale(&initial, &ctx).await.unwrap());
    let preview = engine
        .dry_run_mental_model_refresh("bank", "compiler", Some(RefreshMode::Delta), &scope, &ctx)
        .await
        .unwrap();
    assert_eq!(preview.outcome, RefreshOutcome::ContentPreservedNoNewFacts);
    assert!(!preview.would_persist);
    assert_eq!(
        store
            .get_mental_model(&s, "bank", "compiler")
            .await
            .unwrap()
            .unwrap(),
        initial
    );
    provider.verify().await;
    provider.reset().await;
    Box::pin(assert_incremental_refresh(
        &provider, &engine, &store, &ctx, &initial,
    ))
    .await;
    clean(&store, &ctx).await;
}

async fn assert_malformed_metadata_rejected(
    engine: &MemoryEngine,
    store: &PgStore,
    s: &Schema<'_>,
    job: &hs_core::types::AsyncOperation,
    ctx: &RequestContext,
) {
    // A malformed persisted metadata envelope must never cause a refresh to
    // execute instead of validating its durable checkpoint.
    for invalid in [json!([]), json!(null), json!({"mental_model_refresh":null})] {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET result_metadata=$2 WHERE operation_id=$1",
            s.qualify("async_operations")
        )))
        .bind(job.operation_id)
        .bind(sqlx::types::Json(invalid))
        .execute(store.pool())
        .await
        .unwrap();
        assert!(
            Box::pin(engine.run_queued_mental_model_refresh("bank", job, ctx))
                .await
                .is_err()
        );
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET result_metadata='{{}}'::jsonb WHERE operation_id=$1",
        s.qualify("async_operations")
    )))
    .bind(job.operation_id)
    .execute(store.pool())
    .await
    .unwrap();
}

async fn assert_refresh_delivery(store: &PgStore, s: &Schema<'_>, hook: Uuid, operation: Uuid) {
    let deliveries = store
        .claim_batch(s, "delivery-worker", &["webhook_delivery".into()], 10)
        .await
        .unwrap();
    assert_eq!(deliveries.len(), 1);
    let payload = deliveries[0].task_payload.as_ref().unwrap();
    assert_eq!(payload["event"], "mental_model.refreshed");
    assert_eq!(payload["status"], "completed");
    assert_eq!(payload["webhook_id"], json!(hook));
    assert_eq!(payload["source_operation_id"], json!(operation));
}

async fn assert_incremental_refresh(
    provider: &MockServer,
    engine: &MemoryEngine,
    store: &PgStore,
    ctx: &RequestContext,
    initial: &MentalModel,
) {
    let scope = TagFilter::default();
    let next = retain(
        engine,
        ctx,
        "next",
        "Rust now compiles workspaces.",
        &["team"],
    )
    .await;
    assert!(engine.mental_model_is_stale(initial, ctx).await.unwrap());
    Box::pin(assert_failed_delta_preserves_baseline(
        provider, engine, store, ctx, initial,
    ))
    .await;
    script(provider,vec![recall(),document("Rust now compiles workspaces."),json!({"operations":[{"op":"append_block","section_id":"compiler","text":"Rust now compiles workspaces."}]})]).await;
    let refreshed = engine
        .refresh_mental_model("bank", "compiler", None, &scope, ctx)
        .await
        .unwrap();
    assert_eq!(refreshed.report.effective_mode, RefreshMode::Delta);
    assert_eq!(refreshed.report.outcome, RefreshOutcome::ContentWritten);
    assert!(refreshed.model.content.contains("Rust compiles packages."));
    assert!(
        refreshed
            .model
            .content
            .contains("Rust now compiles workspaces.")
    );
    assert_eq!(
        refreshed.model.structured_content.as_ref().unwrap()["sections"][0]["blocks"][0]["id"],
        initial.structured_content.as_ref().unwrap()["sections"][0]["blocks"][0]["id"]
    );
    assert!(refreshed.model.last_memory_seen_at > initial.last_memory_seen_at);
    assert_eq!(refreshed.report.based_on["world"].len(), 2);
    assert!(
        !engine
            .mental_model_is_stale(&refreshed.model, ctx)
            .await
            .unwrap()
    );
    provider.verify().await;
    provider.reset().await;
    Box::pin(assert_retractions(
        provider,
        engine,
        store,
        ctx,
        initial,
        &refreshed.model,
        next,
    ))
    .await;
}

async fn assert_retractions(
    provider: &MockServer,
    engine: &MemoryEngine,
    store: &PgStore,
    ctx: &RequestContext,
    initial: &MentalModel,
    refreshed: &MentalModel,
    next: Uuid,
) {
    let s = Schema::from_context(ctx).unwrap();
    let scope = TagFilter::default();
    let first = initial.reflect_response.as_ref().unwrap()["based_on"]["world"][0]["id"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    store.delete_units(&s, "bank", &[first]).await.unwrap();
    assert!(engine.mental_model_is_stale(refreshed, ctx).await.unwrap());
    let block =
        initial.structured_content.as_ref().unwrap()["sections"][0]["blocks"][0]["id"].clone();
    script(
        provider,
        vec![
            json!({"operations":[{"op":"remove_block","section_id":"compiler","block_id":block}]}),
        ],
    )
    .await;
    let retracted = engine
        .refresh_mental_model("bank", "compiler", None, &scope, ctx)
        .await
        .unwrap();
    assert!(retracted.report.retraction.unwrap().applied);
    assert!(!retracted.model.content.contains("Rust compiles packages."));
    assert!(
        retracted
            .model
            .content
            .contains("Rust now compiles workspaces.")
    );
    assert_eq!(retracted.report.based_on["world"].len(), 1);
    provider.verify().await;
    provider.reset().await;
    store.delete_units(&s, "bank", &[next]).await.unwrap();
    assert!(
        engine
            .mental_model_is_stale(&retracted.model, ctx)
            .await
            .unwrap()
    );
    let cleared = engine
        .refresh_mental_model("bank", "compiler", None, &scope, ctx)
        .await
        .unwrap();
    assert_eq!(
        cleared.report.mode_fallback_reason.as_deref(),
        Some("grounding_gone")
    );
    assert_eq!(cleared.model.content, "");
    assert!(cleared.report.based_on.is_empty());
    assert!(
        engine
            .mental_model_history("bank", "compiler", &scope, Page::default(), ctx)
            .await
            .unwrap()
            .unwrap()
            .items
            .len()
            >= 3
    );
}

async fn assert_failed_delta_preserves_baseline(
    provider: &MockServer,
    engine: &MemoryEngine,
    store: &PgStore,
    ctx: &RequestContext,
    initial: &MentalModel,
) {
    let s = Schema::from_context(ctx).unwrap();
    let scope = TagFilter::default();
    script(
        provider,
        vec![
            recall(),
            document("Rust now compiles workspaces."),
            json!({"operations":[{"op":"invalid"}]}),
            json!({"operations":[{"op":"invalid"}]}),
        ],
    )
    .await;
    let preview = engine
        .dry_run_mental_model_refresh("bank", "compiler", None, &scope, ctx)
        .await
        .unwrap();
    assert_eq!(
        preview.outcome,
        RefreshOutcome::RefreshFailedDeltaNotApplied
    );
    assert_eq!(
        store
            .get_mental_model(&s, "bank", "compiler")
            .await
            .unwrap()
            .unwrap(),
        *initial
    );
    provider.verify().await;
    provider.reset().await;
    script(
        provider,
        vec![
            recall(),
            document("Rust now compiles workspaces."),
            json!({"operations":[{"op":"invalid"}]}),
            json!({"operations":[{"op":"invalid"}]}),
        ],
    )
    .await;
    assert!(matches!(
        engine
            .refresh_mental_model("bank", "compiler", None, &scope, ctx)
            .await,
        Err(Error::Upstream(_))
    ));
    let saved = store
        .get_mental_model(&s, "bank", "compiler")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(saved.content, initial.content);
    assert_eq!(saved.last_memory_seen_at, initial.last_memory_seen_at);
    assert!(saved.last_refresh_failed_at.is_some());
    let deliveries = store
        .claim_batch(&s, "delivery-worker", &["webhook_delivery".into()], 10)
        .await
        .unwrap();
    assert_eq!(deliveries.len(), 1);
    let payload = deliveries[0].task_payload.as_ref().unwrap();
    assert_eq!(payload["event"], "mental_model.refreshed");
    assert_eq!(payload["status"], "failed");
    assert_eq!(payload["data"]["failure_reason"], "delta_ops_failed");
    provider.verify().await;
    provider.reset().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn cron_deduplicates_deferral_and_manual_full_upgrades() {
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let scope = TagFilter::default();
    let mut input = model_input();
    let trigger = input.trigger.as_mut().unwrap();
    trigger.remove("refresh_after_consolidation");
    trigger.insert("refresh_cron".into(), json!("* * * * *"));
    let created = engine
        .create_mental_model("bank", input, &scope, &ctx)
        .await
        .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, created.operation_id);
    assert!(
        store
            .complete_operation(&s, "bank", job.operation_id, "worker", Map::default())
            .await
            .unwrap()
    );
    retain(&engine, &ctx, "first", "Compiler is ready.", &["team"]).await;
    let now = created
        .model
        .last_refreshed_at
        .checked_add(Duration::from_secs(120))
        .unwrap();
    assert_eq!(
        engine
            .reconcile_mental_model_refreshes_at(now, &ctx)
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        engine
            .reconcile_mental_model_refreshes_at(now, &ctx)
            .await
            .unwrap(),
        0
    );
    assert_eq!(
        store
            .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
            .await
            .unwrap()
            .len(),
        0
    );
    let manual = engine
        .submit_mental_model_refresh("bank", "compiler", Some(RefreshMode::Full), &scope, &ctx)
        .await
        .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, manual);
    assert_eq!(job.task_payload.unwrap()["_mode"], "full");
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn structured_refresh_output_and_changed_query_rebuild() {
    use hs_engine::mental_models::MentalModelPatch;
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let scope = TagFilter::default();
    let mut input = model_input();
    input.trigger.as_mut().unwrap().insert("response_schema".into(),json!({"type":"object","properties":{"compiler":{"type":"string"}},"required":["compiler"],"additionalProperties":false}));
    engine
        .create_mental_model("bank", input, &scope, &ctx)
        .await
        .unwrap();
    retain(&engine, &ctx, "first", "Rust compiles packages.", &["team"]).await;
    script(
        &provider,
        vec![
            recall(),
            document("## Compiler\n\nRust compiles packages."),
            json!({"compiler":"Rust"}),
        ],
    )
    .await;
    let first = engine
        .refresh_mental_model("bank", "compiler", None, &scope, &ctx)
        .await
        .unwrap()
        .model;
    assert_eq!(
        first.reflect_response.as_ref().unwrap()["structured_output"],
        json!({"compiler":"Rust"})
    );
    provider.verify().await;
    provider.reset().await;
    assert_metadata_only_refresh(&engine, &scope, &ctx, &first, &provider).await;
    engine
        .update_mental_model(
            "bank",
            "compiler",
            &MentalModelPatch {
                source_query: Some("What compiler builds packages?".into()),
                ..Default::default()
            },
            &scope,
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
    script(
        &provider,
        vec![
            recall(),
            document("## Compiler\n\nRust builds packages."),
            json!({"wrong":"Rust"}),
        ],
    )
    .await;
    assert!(matches!(
        engine
            .refresh_mental_model("bank", "compiler", None, &scope, &ctx)
            .await,
        Err(Error::Upstream(_))
    ));
    let failed = store
        .get_mental_model(&s, "bank", "compiler")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(failed.content, first.content);
    assert_eq!(
        failed.reflect_response.as_ref().unwrap()["structured_output"],
        json!({"compiler":"Rust"})
    );
    provider.verify().await;
    provider.reset().await;
    script(
        &provider,
        vec![
            recall(),
            document("## Compiler\n\nRust builds packages."),
            json!({"compiler":"Rust"}),
        ],
    )
    .await;
    let next = engine
        .refresh_mental_model("bank", "compiler", None, &scope, &ctx)
        .await
        .unwrap();
    assert_eq!(
        next.report.mode_fallback_reason.as_deref(),
        Some("source_query_changed")
    );
    assert_eq!(
        next.model.content.trim_end(),
        "## Compiler\n\nRust builds packages."
    );
    assert!(next.model.last_refresh_failed_at.is_none());
    clean(&store, &ctx).await;
}

async fn assert_metadata_only_refresh(
    engine: &MemoryEngine,
    scope: &TagFilter,
    ctx: &RequestContext,
    first: &MentalModel,
    provider: &MockServer,
) {
    let noop = engine
        .refresh_mental_model("bank", "compiler", None, scope, ctx)
        .await
        .unwrap();
    assert_eq!(
        noop.report.outcome,
        RefreshOutcome::ContentPreservedNoNewFacts
    );
    assert_eq!(noop.model.content, first.content);
    assert_eq!(noop.model.structured_content, first.structured_content);
    assert_eq!(noop.model.embedding, first.embedding);
    assert_eq!(noop.model.search_vector, first.search_vector);
    assert_eq!(noop.model.last_memory_seen_at, first.last_memory_seen_at);
    assert_eq!(provider.received_requests().await.unwrap().len(), 0);
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn queued_refresh_retains_raw_trace_when_requested() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![recall(), document("## Compiler\n\nRust compiles packages.")],
    )
    .await;
    let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let scope = TagFilter::default();
    retain(&engine, &ctx, "first", "Rust compiles packages.", &["team"]).await;
    let mut input = model_input();
    input
        .trigger
        .as_mut()
        .unwrap()
        .insert("keep_trace".into(), json!(true));
    let created = engine
        .create_mental_model("bank", input, &scope, &ctx)
        .await
        .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, created.operation_id);
    engine
        .run_queued_mental_model_refresh("bank", &job, &ctx)
        .await
        .unwrap();
    let model = store
        .get_mental_model(&s, "bank", "compiler")
        .await
        .unwrap()
        .unwrap();
    let response = model.reflect_response.unwrap();
    assert!(
        response["trace"]["tool_calls"]
            .as_array()
            .unwrap()
            .iter()
            .any(|call| call.get("output").is_some())
    );
    assert!(response["trace"]["llm_calls"].as_array().unwrap().len() >= 2);
    provider.verify().await;
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn queued_noop_preserves_legacy_grounding_and_automatic_deferral() {
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let scope = TagFilter::default();
    let mut request = model_input();
    request.content = "## Compiler\n\nKnown content.".into();
    let created = engine
        .create_mental_model("bank", request, &scope, &ctx)
        .await
        .unwrap();
    let original = json!({"based_on":{"world":[{"id":"legacy","text":"evidence"}],"other":[null,{"custom":true}],"bad":"discard"},"trace":{"old":true},"structured_output":{"kept":true}});
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET reflect_response=$1 WHERE bank_id='bank' AND id='compiler'",
        s.qualify("mental_models")
    )))
    .bind(sqlx::types::Json(&original))
    .execute(store.pool())
    .await
    .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, created.operation_id);
    let result = Box::pin(engine.run_queued_mental_model_refresh("bank", &job, &ctx))
        .await
        .unwrap();
    assert!(
        matches!(result,QueuedMentalModelRefresh::Completed{result} if result.outcome==RefreshOutcome::ContentPreservedNoNewFacts)
    );
    let model = store
        .get_mental_model(&s, "bank", "compiler")
        .await
        .unwrap()
        .unwrap();
    let response = model.reflect_response.as_ref().unwrap();
    assert_eq!(
        response["based_on"],
        json!({"world":original["based_on"]["world"],"other":original["based_on"]["other"]})
    );
    assert_eq!(response["structured_output"], original["structured_output"]);
    assert!(response.get("trace").is_none());
    assert_eq!(model.content, created.model.content);
    assert_eq!(model.embedding, created.model.embedding);
    assert!(
        store
            .complete_operation(&s, "bank", job.operation_id, "worker", Map::default())
            .await
            .unwrap()
    );
    let automatic = store
        .with_bank_commit(&s, "bank", async |tx| {
            PgStore::enqueue_mental_model_refresh_in(tx, &s, "bank", "compiler", None, false).await
        })
        .await
        .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, automatic);
    assert!(
        matches!(Box::pin(engine.run_queued_mental_model_refresh("bank",&job,&ctx)).await.unwrap(),QueuedMentalModelRefresh::Deferred{at} if at>hs_core::time::utc_now())
    );
    assert_eq!(
        store
            .get_mental_model(&s, "bank", "compiler")
            .await
            .unwrap()
            .unwrap(),
        model
    );
    assert_eq!(provider.received_requests().await.unwrap().len(), 0);
    assert!(
        store
            .complete_operation(&s, "bank", job.operation_id, "worker", Map::default())
            .await
            .unwrap()
    );
    Box::pin(assert_queued_delta_uses_deferred_grounding(
        &engine, &store, &ctx, &provider, &model,
    ))
    .await;
    clean(&store, &ctx).await;
}

async fn assert_queued_delta_uses_deferred_grounding(
    engine: &MemoryEngine,
    store: &PgStore,
    ctx: &RequestContext,
    provider: &MockServer,
    previous: &MentalModel,
) {
    let s = Schema::from_context(ctx).unwrap();
    // Release this model's automatic deadline and exercise the ready branch.
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET trigger=jsonb_set(trigger,'{{min_refresh_interval_seconds}}','0'::jsonb) WHERE bank_id='bank' AND id='compiler'", s.qualify("mental_models")))).execute(store.pool()).await.unwrap();
    let plan = store
        .get_queued_model_plan(&s, "bank", "compiler")
        .await
        .unwrap()
        .unwrap();
    assert!(plan.based_on.is_none());
    assert_eq!(
        store
            .get_model_plan_grounding(&s, &plan)
            .await
            .unwrap()
            .unwrap(),
        previous.reflect_response.as_ref().unwrap()["based_on"]
    );
    let fact = retain(
        engine,
        ctx,
        "queued-delta",
        "Rust now builds workspaces.",
        &["team"],
    )
    .await;
    script(provider,vec![recall(),document("Rust now builds workspaces."),json!({"operations":[{"op":"append_block","section_id":"compiler","text":"Rust now builds workspaces."}]})]).await;
    let operation = store
        .with_bank_commit(&s, "bank", async |tx| {
            PgStore::enqueue_mental_model_refresh_in(
                tx,
                &s,
                "bank",
                "compiler",
                Some("delta"),
                false,
            )
            .await
        })
        .await
        .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, operation);
    let result = Box::pin(engine.run_queued_mental_model_refresh("bank", &job, ctx))
        .await
        .unwrap();
    assert!(
        matches!(&result,QueuedMentalModelRefresh::Completed{result} if result.outcome==RefreshOutcome::ContentWritten),
        "{result:?}"
    );
    let updated = store
        .get_mental_model(&s, "bank", "compiler")
        .await
        .unwrap()
        .unwrap();
    let based = &updated.reflect_response.as_ref().unwrap()["based_on"];
    assert_eq!(
        based["world"][0],
        previous.reflect_response.as_ref().unwrap()["based_on"]["world"][0]
    );
    assert_eq!(based["world"][1]["id"], json!(fact));
    assert_eq!(
        based["other"],
        previous.reflect_response.as_ref().unwrap()["based_on"]["other"]
    );
    assert!(matches!(
        store.get_model_plan_grounding(&s, &plan).await,
        Err(Error::Replan)
    ));
    provider.verify().await;
}
