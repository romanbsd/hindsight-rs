//! Doc 08 contracts against a disposable PostgreSQL 18 database and loopback Rig provider.
use hs_core::{
    RequestContext, Result,
    config::HindsightConfig,
    types::{FactType, MemoryId},
};
use hs_engine::{
    MemoryEngine,
    consolidation::{ConsolidationOutcome, ConsolidationTask},
    retain::{RetainItem, RetainOptions},
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{NewUnit, OperationOutcome, Page, PgStore, Schema, UnitEdit, Vector};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use uuid::Uuid;
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{method, path},
};

#[derive(Default)]
struct Embeddings(Option<Arc<AtomicUsize>>, Option<Arc<AtomicUsize>>);
#[async_trait::async_trait]
impl Embedder for Embeddings {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if let Some(count) = &self.0 {
            count.fetch_add(texts.len(), Ordering::Relaxed);
        }
        Ok(vec![vec![1.0, 0.1, 0.0]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
        if let Some(count) = &self.1 {
            count.fetch_add(1, Ordering::Relaxed);
        }
        Ok(vec![1.0, 0.1, 0.0])
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 3,
        }
    }
}

async fn fixture(
    server: &MockServer,
    settings: Value,
) -> (Arc<MemoryEngine>, Arc<PgStore>, RequestContext) {
    fixture_with_embedder(server, settings, Arc::new(Embeddings::default())).await
}
async fn fixture_with_embedder(
    server: &MockServer,
    settings: Value,
    embedder: Arc<dyn Embedder>,
) -> (Arc<MemoryEngine>, Arc<PgStore>, RequestContext) {
    let mut config = json!({"llm":{"provider":"none"},"consolidation_llm":{"provider":"openai","base_url":format!("{}/v1",server.uri()),"api_key":"fixture","model":"fixture","max_retries":0},"retain_extraction_mode":"chunks","consolidation_dedup_threshold":1.0,"consolidation_max_attempts":1});
    config
        .as_object_mut()
        .unwrap()
        .extend(settings.as_object().unwrap().clone());
    let mut config: HindsightConfig = serde_json::from_value(config).unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("disposable PostgreSQL database"));
    config.db_pool_min_size = 0;
    config.db_pool_max_size = 8;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let schema = format!("hs_consolidation_{}", Uuid::new_v4().simple());
    store.migrate(&Schema::new(&schema).unwrap()).await.unwrap();
    store
        .ensure_embedding_dimension(&Schema::new(&schema).unwrap(), 3)
        .await
        .unwrap();
    let engine = Arc::new(MemoryEngine::new(store.clone(), Arc::new(config), embedder).unwrap());
    let context = RequestContext {
        schema: Some(schema),
        ..Default::default()
    };
    (engine, store, context)
}
fn schema(context: &RequestContext) -> Schema<'_> {
    Schema::new(context.schema.as_deref().unwrap()).unwrap()
}
async fn clean(store: &PgStore, ctx: &RequestContext) {
    let schema = schema(ctx);
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}
fn response(value: &Value) -> ResponseTemplate {
    completion(&value.to_string())
}
fn completion(content: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({"id":"fixture","object":"chat.completion","created":0,"model":"fixture","choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}}))
}
fn answer(facts: &[Value]) -> Value {
    json!({"facts":facts,"deletes":[]})
}
fn item(content: &str, timestamp: &str, tags: &[&str], scope: Option<&Value>) -> RetainItem {
    serde_json::from_value(json!({"content":content,"document_id":Uuid::new_v4().to_string(),"timestamp":timestamp,"tags":tags,"observation_scopes":scope})).unwrap()
}
async fn retain(
    engine: &MemoryEngine,
    context: &RequestContext,
    items: Vec<RetainItem>,
) -> Vec<MemoryId> {
    engine
        .retain_batch("bank", items, RetainOptions::default(), context)
        .await
        .unwrap()
        .unit_ids
        .into_iter()
        .flatten()
        .collect()
}
async fn run(
    engine: &MemoryEngine,
    store: &PgStore,
    context: &RequestContext,
) -> (ConsolidationOutcome, hs_core::types::AsyncOperation) {
    let operation = store
        .claim_batch(&schema(context), "worker", &["consolidation".into()], 1)
        .await
        .unwrap()
        .pop()
        .expect("queued job");
    let outcome = engine
        .run_queued_consolidation("bank", &operation, context)
        .await
        .unwrap();
    assert!(
        store
            .finish_operation(
                &schema(context),
                "bank",
                operation.operation_id,
                "worker",
                &OperationOutcome::Completed(serde_json::Map::new())
            )
            .await
            .unwrap()
    );
    (outcome, operation)
}
async fn observations(
    store: &PgStore,
    context: &RequestContext,
    tags: &[&str],
) -> Vec<hs_core::types::MemoryUnit> {
    store
        .observations_for_scope(
            &schema(context),
            "bank",
            &tags.iter().map(ToString::to_string).collect::<Vec<_>>(),
            Page::new(0, 100).unwrap(),
        )
        .await
        .unwrap()
        .items
}

async fn history(ctx: &RequestContext, id: MemoryId) -> Vec<Value> {
    let db = sqlx::PgPool::connect(&std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap())
        .await
        .unwrap();
    sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT content FROM {} WHERE observation_id=$1 ORDER BY id",
        schema(ctx).qualify("observation_history")
    )))
    .bind(id)
    .fetch_all(&db)
    .await
    .unwrap()
}

fn history_reply(request: &Request, index: usize) -> ResponseTemplate {
    let request: Value = serde_json::from_slice(&request.body).unwrap();
    let messages = request["messages"].as_array().unwrap();
    let user = messages.last().unwrap()["content"].as_str().unwrap();
    let value = match index {
        0 => {
            assert!(user.contains("[F3]"));
            answer(&[
                json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Prefers Rust."]}),
                json!({"fact_id":"F2","kind":"lasting","adds":"no","same_as_fact":"F1"}),
                json!({"fact_id":"F3","kind":"lasting","adds":"no","same_as_fact":"F1"}),
            ])
        }
        1 => {
            assert!(user.contains("Prefers Rust."));
            answer(&[
                json!({"fact_id":"F1","kind":"lasting","adds":"no","existing":[{"observation_id":"O1","effect":"changes","text":"Prefers Zig."}]}),
            ])
        }
        2 => {
            assert!(user.contains("stated after this fact"));
            answer(&[
                json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Used to prefer C."],"existing":[{"observation_id":"O1","effect":"changes","text":""}]}),
            ])
        }
        3 => {
            json!({"facts":[{"fact_id":"F1","kind":"momentary"}],"deletes":[{"observation_id":"O1"}]})
        }
        n => panic!("unexpected completion {n}"),
    };
    response(&value)
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn retained_evidence_rewrites_history_and_deletes_observations() {
    let server = MockServer::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &Request| {
            history_reply(request, counter.fetch_add(1, Ordering::Relaxed))
        })
        .expect(4)
        .mount(&server)
        .await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let tags = ["topic:languages"];
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item("Prefers Rust.", "2025-01-01T10:00:00Z", &tags, None),
            item("Likes Rust.", "2025-01-01T11:00:00Z", &tags, None),
            item("Rust is preferred.", "2025-01-01T12:00:00Z", &tags, None),
        ],
    )
    .await;
    let (first, operation) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (first.consolidated, first.created, first.more),
        (3, 1, false)
    );
    assert_eq!(
        operation.serialization_key.as_deref(),
        Some("consolidation")
    );
    assert_eq!(
        engine
            .run_queued_consolidation("bank", &operation, &ctx)
            .await
            .unwrap(),
        first
    );
    let rows = observations(&store, &ctx, &tags).await;
    assert_eq!(rows.len(), 1);
    let id = rows[0].id;
    assert_eq!(rows[0].proof_count, Some(3));
    assert_eq!(rows[0].source_memory_ids.as_deref(), Some(ids.as_slice()));
    retain(
        &engine,
        &ctx,
        vec![item(
            "Now prefers Zig.",
            "2025-01-02T13:00:00Z",
            &tags,
            None,
        )],
    )
    .await;
    assert_eq!(run(&engine, &store, &ctx).await.0.updated, 1);
    let rows = observations(&store, &ctx, &tags).await;
    assert_eq!(rows[0].id, id);
    assert_eq!(rows[0].text, "Prefers Zig.");
    assert_eq!(rows[0].proof_count, Some(4));
    retain(
        &engine,
        &ctx,
        vec![item(
            "Used to prefer C.",
            "2024-03-01T09:00:00Z",
            &tags,
            None,
        )],
    )
    .await;
    assert_eq!(run(&engine, &store, &ctx).await.0.updated, 1);
    let rows = observations(&store, &ctx, &tags).await;
    assert_eq!(rows[0].proof_count, Some(5));
    assert!(rows[0].text.contains("2024-03-01 09:00: Used to prefer C."));
    let snapshots = history(&ctx, id).await;
    assert_eq!(snapshots.len(), 2);
    assert_eq!(snapshots[0]["previous_text"], "Prefers Rust.");
    retain(
        &engine,
        &ctx,
        vec![item(
            "Forget the preference.",
            "2025-01-03T00:00:00Z",
            &tags,
            None,
        )],
    )
    .await;
    assert_eq!(run(&engine, &store, &ctx).await.0.deleted, 1);
    assert_eq!(observations(&store, &ctx, &tags).await, []);
    assert_eq!(history(&ctx, id).await, [] as [Value; 0]);
    assert_eq!(calls.load(Ordering::Relaxed), 4);
    clean(&store, &ctx).await;
}

async fn assert_coalesced_manual(engine: &MemoryEngine, store: &PgStore, ctx: &RequestContext) {
    let schema = schema(ctx);
    let id = engine
        .submit_consolidation("bank", ConsolidationTask::default(), ctx)
        .await
        .unwrap();
    let requested = ConsolidationTask {
        caller_requested: true,
        ..Default::default()
    };
    assert_eq!(
        engine
            .submit_consolidation("bank", requested.clone(), ctx)
            .await
            .unwrap(),
        id
    );
    let before = store
        .get_operation(&schema, "bank", id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        before.task_payload.as_ref().unwrap()["caller_requested"],
        true
    );
    assert_eq!(
        engine
            .submit_consolidation("bank", requested, ctx)
            .await
            .unwrap(),
        id
    );
    let after = store
        .get_operation(&schema, "bank", id)
        .await
        .unwrap()
        .unwrap();
    // D-086: coalescing an unchanged payload does not rewrite the operation.
    assert_eq!(before.updated_at, after.updated_at);
    assert_eq!(before.task_payload, after.task_payload);
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn manual_fanout_coalescing_followup_and_shared_scope_are_isolated() {
    let server = MockServer::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(move |request:&Request|{
        let body=String::from_utf8_lossy(&request.body);let index=counter.fetch_add(1,Ordering::Relaxed);
        if body.contains("global shared fact"){assert!(!body.contains("private scoped observation"));}
        response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":[format!("Observation {index}")]})]))
    }).expect(3).mount(&server).await;
    let (engine, store, ctx) = fixture(
        &server,
        json!({"enable_auto_consolidation":false,"consolidation_max_memories_per_round":1}),
    )
    .await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item(
                "private scoped fact",
                "2025-01-01T00:00:00Z",
                &["a", "b"],
                Some(&json!("per_tag")),
            ),
            item(
                "global shared fact",
                "2025-01-02T00:00:00Z",
                &["other"],
                Some(&json!("shared")),
            ),
        ],
    )
    .await;
    let schema = schema(&ctx);
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut observation =
            NewUnit::new("private scoped observation".into(), FactType::Observation);
        observation.tags = vec!["private".into()];
        observation.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        store
            .insert_observation(tx, &schema, "bank", &observation)
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    assert_coalesced_manual(&engine, &store, &ctx).await;
    let (first, old) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (first.created, first.consolidated, first.more),
        (2, 1, true)
    );
    assert_eq!(first.pending_refresh_tags, vec!["a", "b"]);
    assert_eq!(
        engine
            .run_queued_consolidation("bank", &old, &ctx)
            .await
            .unwrap(),
        first
    );
    let (second, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (second.created, second.consolidated, second.more),
        (1, 1, false)
    );
    assert_eq!(second.pending_refresh_tags, vec!["a", "b"]);
    assert_eq!(
        observations(&store, &ctx, &["a"]).await[0]
            .source_memory_ids
            .as_deref(),
        Some(&ids[..1])
    );
    assert_eq!(
        observations(&store, &ctx, &["b"]).await[0]
            .source_memory_ids
            .as_deref(),
        Some(&ids[..1])
    );
    assert_eq!(
        observations(&store, &ctx, &[]).await[0]
            .source_memory_ids
            .as_deref(),
        Some(&ids[1..])
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn malformed_batch_is_corrected_then_bisected_and_only_bad_fact_fails() {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(|request:&Request|{
        let body=String::from_utf8_lossy(&request.body);
        if body.contains("bad fact") {completion("invalid JSON")}
        else {response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Good observation"]})]))}
    }).expect(5).mount(&server).await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item("good fact", "2025-01-01T00:00:00Z", &[], None),
            item("bad fact", "2025-01-02T00:00:00Z", &[], None),
        ],
    )
    .await;
    let (result, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (result.created, result.consolidated, result.failed),
        (1, 1, 1)
    );
    let rows = store.get_units(&schema(&ctx), "bank", &ids).await.unwrap();
    assert!(rows[0].consolidated_at.is_some());
    assert!(rows[1].consolidation_failed_at.is_some());
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn semantic_dedup_folds_into_twin_and_source_edit_invalidates_evidence() {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(|request:&Request|{
        let body=String::from_utf8_lossy(&request.body);
        if body.contains("You reconcile long-term memory observations") {response(&json!({"action":"merge","text":"Runs Rust on Linux.","reason":"Same fact"}))}
        else {response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Rust runs on Linux."]})]))}
    }).expect(3).mount(&server).await;
    let (engine, store, ctx) =
        fixture(&server, json!({"consolidation_dedup_threshold":0.97})).await;
    let ids = retain(
        &engine,
        &ctx,
        vec![item(
            "Rust runs on Linux.",
            "2025-01-01T00:00:00Z",
            &[],
            None,
        )],
    )
    .await;
    assert_eq!(run(&engine, &store, &ctx).await.0.created, 1);
    // A different emitted sentence forces the focused adjudication instead of the exact-text guard.
    let schema = schema(&ctx);
    let prior = observations(&store, &ctx, &[]).await.remove(0);
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut observation = NewUnit::new("Rust is used on Linux.".into(), FactType::Observation);
        observation.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        observation.source_memory_ids = ids.clone();
        store
            .update_observation(tx, &schema, "bank", prior.id, &observation)
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    let other = retain(
        &engine,
        &ctx,
        vec![item(
            "Rust also runs on Linux.",
            "2025-01-02T00:00:00Z",
            &[],
            None,
        )],
    )
    .await;
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!((outcome.updated, outcome.created), (1, 0));
    let row = observations(&store, &ctx, &[]).await.remove(0);
    assert_eq!(row.id, prior.id);
    assert_eq!(row.proof_count, Some(2));
    assert_eq!(row.text, "Runs Rust on Linux.");
    store
        .update_unit(
            &schema,
            "bank",
            ids[0],
            &UnitEdit {
                text: "Rust runs on macOS.".into(),
                context: None,
                text_signals: None,
                embedding: Some(Vector::from(vec![1., 0.1, 0.])),
                tags: vec![],
                reason: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(observations(&store, &ctx, &[]).await, []);
    let both = store
        .get_units(&schema, "bank", &[ids[0], other[0]])
        .await
        .unwrap();
    assert!(both.iter().all(|unit| unit.consolidated_at.is_none()));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn source_edit_during_completion_leaves_fact_pending_for_followup() {
    let server = MockServer::start().await;
    let notified = Arc::new(tokio::sync::Notify::new());
    let entered = notified.clone();
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(move |request:&Request|{
        let body=String::from_utf8_lossy(&request.body);
        if body.contains("Original fact") {
            entered.notify_one();response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Stale observation"]})])).set_delay(std::time::Duration::from_millis(300))
        } else {assert!(body.contains("Edited fact"));response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Fresh observation"]})]))}
    }).expect(2).mount(&server).await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let id = retain(
        &engine,
        &ctx,
        vec![item("Original fact", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await[0];
    let ((stale, _), ()) = tokio::join!(run(&engine, &store, &ctx), async {
        tokio::time::timeout(std::time::Duration::from_secs(5), notified.notified())
            .await
            .unwrap();
        store
            .update_unit(
                &schema(&ctx),
                "bank",
                id,
                &UnitEdit {
                    text: "Edited fact".into(),
                    context: None,
                    text_signals: None,
                    embedding: Some(Vector::from(vec![1., 0.1, 0.])),
                    tags: vec![],
                    reason: None,
                },
            )
            .await
            .unwrap();
    });
    assert_eq!(
        (stale.created, stale.consolidated, stale.more),
        (0, 0, true)
    );
    assert_eq!(observations(&store, &ctx, &[]).await, []);
    assert!(
        store.get_units(&schema(&ctx), "bank", &[id]).await.unwrap()[0]
            .consolidated_at
            .is_none()
    );
    assert_eq!(run(&engine, &store, &ctx).await.0.created, 1);
    assert_eq!(
        observations(&store, &ctx, &[]).await[0].text,
        "Fresh observation"
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn provider_outage_is_persisted_and_exhausted_at_the_configured_bound() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(503)
                .set_body_json(json!({"error":{"message":"fixture outage","type":"server_error"}})),
        )
        .mount(&server)
        .await;
    let (engine, store, ctx) =
        fixture(&server, json!({"consolidation_max_outage_retries":2})).await;
    let id = retain(
        &engine,
        &ctx,
        vec![item("A fact", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await[0];
    let schema = schema(&ctx);
    let operation = store
        .claim_batch(&schema, "worker", &["consolidation".into()], 1)
        .await
        .unwrap()
        .remove(0);
    assert!(
        engine
            .run_queued_consolidation("bank", &operation, &ctx)
            .await
            .is_err()
    );
    let before = store
        .get_units(&schema, "bank", &[id])
        .await
        .unwrap()
        .remove(0);
    assert_eq!(before.consolidation_outage_failures, Some(1));
    assert!(before.consolidation_failed_at.is_none());
    assert!(
        engine
            .run_queued_consolidation("bank", &operation, &ctx)
            .await
            .is_err()
    );
    assert_eq!(
        store.get_units(&schema, "bank", &[id]).await.unwrap()[0].consolidation_outage_failures,
        Some(1)
    );
    let db = sqlx::PgPool::connect(&std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap())
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET consolidation_outage_at=now()-interval '31 minutes' WHERE id=$1",
        schema.qualify("memory_units")
    )))
    .bind(id)
    .execute(&db)
    .await
    .unwrap();
    let outcome = engine
        .run_queued_consolidation("bank", &operation, &ctx)
        .await
        .unwrap();
    assert_eq!((outcome.failed, outcome.more), (1, false));
    let after = store
        .get_units(&schema, "bank", &[id])
        .await
        .unwrap()
        .remove(0);
    assert_eq!(after.consolidation_outage_failures, Some(2));
    assert!(after.consolidation_failed_at.is_some());
    clean(&store, &ctx).await;
}

async fn seed_observations(store: &PgStore, schema: &Schema<'_>, scope: &[String]) -> MemoryId {
    hs_store::bank_commit!(store, schema, "bank", async |tx| {
        for (text, vector, tags) in [
            ("Rust language", vec![1., 0., 0.], scope.to_vec()),
            ("Python language", vec![0., 1., 0.], scope.to_vec()),
            ("Rust private", vec![1., 0., 0.], vec!["private".into()]),
        ] {
            let mut obs = NewUnit::new(text.into(), FactType::Observation);
            obs.embedding = Some(Vector::from(vector));
            obs.tags = tags;
            store.insert_observation(tx, schema, "bank", &obs).await?;
        }
        let mut obs = NewUnit::new("Global language".into(), FactType::Observation);
        obs.embedding = Some(Vector::from(vec![1., 0., 0.]));
        store.insert_observation(tx, schema, "bank", &obs).await
    })
    .await
    .unwrap()
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn batched_candidates_match_the_two_recall_arms_and_isolate_empty_scope() {
    use hs_core::types::TagsMatch;
    use hs_store::{
        BankDefaults, ConsolidationProbe, ConsolidationSearch,
        recall::{CombinedRecall, RecallFilter},
        tags::TagFilter,
    };
    let server = MockServer::start().await;
    let (_, store, ctx) = fixture(&server, json!({})).await;
    let schema = schema(&ctx);
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let scope = vec!["topic".to_owned()];
    let global = seed_observations(&store, &schema, &scope).await;
    let probes = [
        ConsolidationProbe {
            id: Uuid::new_v4(),
            text: "Rust",
            embedding: &[1., 0., 0.],
        },
        ConsolidationProbe {
            id: Uuid::new_v4(),
            text: "Python",
            embedding: &[0., 1., 0.],
        },
    ];
    let filter = RecallFilter {
        tags: TagFilter {
            tags: scope.clone(),
            mode: TagsMatch::AllStrict,
            groups: vec![],
        },
        ..RecallFilter::default()
    };
    let search = ConsolidationSearch {
        scope: &scope,
        probes: &probes,
        limit: 10,
        min_semantic: 0.0,
        min_keyword: 0.,
        keywords: true,
    };
    let hits = store
        .consolidation_candidates(&schema, "bank", &search)
        .await
        .unwrap();
    for probe in &probes {
        let baseline = store
            .semantic_bm25_capped(
                &schema,
                "bank",
                &CombinedRecall {
                    embedding: Some(probe.embedding),
                    text: Some(probe.text),
                    fact_types: &[FactType::Observation],
                    filter: &filter,
                    limit_per_type: 10,
                    min_semantic: 0.0,
                    min_keyword: 0.0,
                },
                0,
                0,
            )
            .await
            .unwrap();
        let mut expected: Vec<_> = baseline
            .iter()
            .map(|hit| (hit.id, format!("{:?}", hit.source)))
            .collect();
        expected.sort_unstable();
        let mut actual: Vec<_> = hits
            .iter()
            .filter(|hit| hit.fact == probe.id)
            .map(|hit| (hit.observation, format!("{:?}", hit.source)))
            .collect();
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }
    let hits = store
        .consolidation_candidates(
            &schema,
            "bank",
            &ConsolidationSearch {
                scope: &[],
                ..search
            },
        )
        .await
        .unwrap();
    assert_ne!(hits, []);
    assert!(hits.iter().all(|hit| hit.observation == global));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn final_round_schedules_only_relevant_refreshes_and_webhook_deliveries() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(response(&answer(&[
            json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["A scoped observation"]}),
        ])))
        .expect(1)
        .mount(&server)
        .await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    retain(
        &engine,
        &ctx,
        vec![item(
            "Source fact",
            "2025-01-01T00:00:00Z",
            &["topic"],
            None,
        )],
    )
    .await;
    let schema = schema(&ctx);
    let db = sqlx::PgPool::connect(&std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap())
        .await
        .unwrap();
    for (id, tags) in [
        ("matching", vec!["topic"]),
        ("global", vec![]),
        ("unrelated", vec!["other"]),
    ] {
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,name,source_query,content,tags,trigger,last_refreshed_at) VALUES($1,'bank',$1,'question','', $2, '{{\"refresh_after_consolidation\":true}}'::jsonb, '2000-01-01')",schema.qualify("mental_models")))).bind(id).bind(tags).execute(&db).await.unwrap();
    }
    let webhook = Uuid::new_v4();
    let all_final = Uuid::new_v4();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,url,event_types) VALUES($1,'bank','https://example.invalid',ARRAY['consolidation.completed']),($2,'bank','https://example.invalid',ARRAY['consolidation.refreshing_mental_models','consolidation.completed'])",schema.qualify("webhooks")))).bind(webhook).bind(all_final).execute(&db).await.unwrap();
    let (outcome, op) = run(&engine, &store, &ctx).await;
    assert_eq!(outcome.mental_models_scheduled, 2);
    assert_eq!(
        engine
            .run_queued_consolidation("bank", &op, &ctx)
            .await
            .unwrap(),
        outcome
    );
    let tasks = store
        .claim_batch(
            &schema,
            "worker",
            &["refresh_mental_model".into(), "webhook_delivery".into()],
            10,
        )
        .await
        .unwrap();
    assert_eq!(tasks.len(), 5);
    let mut models: Vec<_> = tasks
        .iter()
        .filter(|op| op.operation_type == "refresh_mental_model")
        .map(|op| {
            op.task_payload.as_ref().unwrap()["mental_model_id"]
                .as_str()
                .unwrap()
        })
        .collect();
    models.sort_unstable();
    assert_eq!(models, ["global", "matching"]);
    let events: Vec<_> = tasks
        .iter()
        .filter(|op| op.operation_type == "webhook_delivery")
        .map(|op| op.task_payload.as_ref().unwrap())
        .collect();
    assert_eq!(events[0]["event"], "consolidation.refreshing_mental_models");
    assert_eq!(events[0]["webhook_id"], json!(all_final));
    assert_eq!(events[0]["data"], json!({"bank_id":"bank"}));
    assert!(events[1..].iter().all(|event|event["event"]=="consolidation.completed" && event["data"] == json!({"observations_created":1,"observations_updated":0,"observations_deleted":0})));
    assert!(
        events[1..]
            .iter()
            .any(|event| event["webhook_id"] == json!(webhook))
    );
    assert!(
        events[1..]
            .iter()
            .any(|event| event["webhook_id"] == json!(all_final))
    );
    assert_eq!(tasks[0].operation_type, "webhook_delivery");
    assert!(
        tasks[1..3]
            .iter()
            .all(|task| task.operation_type == "refresh_mental_model")
    );
    assert!(
        tasks[3..]
            .iter()
            .all(|task| task.operation_type == "webhook_delivery")
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn scoped_capacity_prevents_new_rows_and_mission_uses_first_strategy() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(|request: &Request| {
            let body = String::from_utf8_lossy(&request.body);
            assert!(body.contains("Scope-specific mission"));
            assert!(body.contains("OBSERVATION LIMIT REACHED"));
            response(&answer(&[
                json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Disallowed by cap"]}),
            ]))
        })
        .expect(1)
        .mount(&server)
        .await;
    let (engine,store,ctx)=fixture(&server,json!({"consolidation_strategies":[{"scopes":[{"tags":["topic:*"]}],"observations_mission":"Scope-specific mission","max_observations_per_scope":0}]})).await;
    let ids = retain(
        &engine,
        &ctx,
        vec![item(
            "Source fact",
            "2025-01-01T00:00:00Z",
            &["topic:a"],
            None,
        )],
    )
    .await;
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!((outcome.created, outcome.consolidated), (0, 1));
    assert_eq!(observations(&store, &ctx, &["topic:a"]).await, []);
    assert!(
        store.get_units(&schema(&ctx), "bank", &ids).await.unwrap()[0]
            .consolidated_at
            .is_some()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn large_prompt_and_reply_use_the_shared_cpu_workers() {
    use hs_store::BankDefaults;
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(|request:&Request|{
        assert!(request.body.len()>300_000);
        response(&json!({"facts":[{"fact_id":"F1","kind":"lasting","adds":"yes","new":["A large source was summarized. ".repeat(12_000).trim_end()]}],"deletes":[],"unused":"x".repeat(300_000)}))
    }).expect(1).mount(&server).await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let schema = schema(&ctx);
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let id = hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut fact = NewUnit::new("large source ".repeat(26_000), FactType::World);
        fact.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        let ids = store
            .insert_facts_batch(tx, &schema, "bank", &[fact])
            .await?;
        Ok(ids[0])
    })
    .await
    .unwrap();
    engine
        .submit_consolidation(
            "bank",
            ConsolidationTask {
                caller_requested: true,
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!((outcome.created, outcome.consolidated), (1, 1));
    let rows = observations(&store, &ctx, &[]).await;
    assert_eq!(rows[0].source_memory_ids.as_deref(), Some(&[id][..]));
    assert_eq!(
        rows[0].text,
        "A large source was summarized. ".repeat(12_000).trim_end()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn observation_edit_during_completion_triggers_a_fresh_pass() {
    let server = MockServer::start().await;
    let notified = Arc::new(tokio::sync::Notify::new());
    let entered = notified.clone();
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(move |request:&Request|{
        let body=String::from_utf8_lossy(&request.body);
        let text=if body.contains("Original observation") {entered.notify_one();"Stale rewrite"} else {assert!(body.contains("Curated observation"));"Fresh rewrite"};
        response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"no","existing":[{"observation_id":"O1","effect":"changes","text":text}]})])).set_delay(std::time::Duration::from_millis(250))
    }).expect(2).mount(&server).await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let fact = retain(
        &engine,
        &ctx,
        vec![item("A fact", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await[0];
    let schema = schema(&ctx);
    let mut obs = NewUnit::new("Original observation".into(), FactType::Observation);
    obs.source_memory_ids = vec![fact];
    obs.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
    let id = hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        store.insert_observation(tx, &schema, "bank", &obs).await
    })
    .await
    .unwrap();
    let ((outcome, _), ()) = tokio::join!(run(&engine, &store, &ctx), async {
        tokio::time::timeout(std::time::Duration::from_secs(5), notified.notified())
            .await
            .unwrap();
        let mut edited = obs.clone();
        edited.text = "Curated observation".into();
        hs_store::bank_commit!(store, &schema, "bank", async |tx| {
            store
                .update_observation(tx, &schema, "bank", id, &edited)
                .await
        })
        .await
        .unwrap();
    });
    assert_eq!(
        (outcome.updated, outcome.consolidated, outcome.more),
        (1, 1, false)
    );
    let obs = observations(&store, &ctx, &[]).await.remove(0);
    assert_eq!(obs.text, "Fresh rewrite");
    assert_eq!(obs.proof_count, Some(1));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn authorization_and_explicit_quota_reset_do_not_poison_source_facts() {
    for status in [401, 429] {
        let server = MockServer::start().await;
        let mut reply = ResponseTemplate::new(status)
            .set_body_json(json!({"error":{"message":"fixture failure","type":"provider_error"}}));
        if status == 429 {
            reply = reply.insert_header("Retry-After", "120");
        }
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(reply)
            .mount(&server)
            .await;
        let (engine, store, ctx) =
            fixture(&server, json!({"consolidation_max_outage_retries":1})).await;
        let ids = retain(
            &engine,
            &ctx,
            vec![item("Pending fact", "2025-01-01T00:00:00Z", &[], None)],
        )
        .await;
        let schema = schema(&ctx);
        let operation = store
            .claim_batch(&schema, "worker", &["consolidation".into()], 1)
            .await
            .unwrap()
            .remove(0);
        assert!(
            engine
                .run_queued_consolidation("bank", &operation, &ctx)
                .await
                .is_err()
        );
        let source = store
            .get_units(&schema, "bank", &ids)
            .await
            .unwrap()
            .remove(0);
        assert!(source.consolidated_at.is_none());
        assert!(source.consolidation_failed_at.is_none());
        assert!(source.consolidation_outage_failures.is_none());
        clean(&store, &ctx).await;
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn document_delete_removes_derived_observation_and_requeues_surviving_evidence() {
    let server = MockServer::start().await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item("First source", "2025-01-01T00:00:00Z", &[], None),
            item("Second source", "2025-01-02T00:00:00Z", &[], None),
        ],
    )
    .await;
    let schema = schema(&ctx);
    let facts = store.get_units(&schema, "bank", &ids).await.unwrap();
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut obs = NewUnit::new("Both sources".into(), FactType::Observation);
        obs.source_memory_ids = ids.clone();
        obs.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        store.insert_observation(tx, &schema, "bank", &obs).await?;
        store.mark_consolidated(tx, &schema, "bank", &ids).await?;
        Ok(())
    })
    .await
    .unwrap();
    assert_eq!(
        store
            .delete_document(
                &schema,
                "bank",
                facts[0].document_id.as_deref().unwrap(),
                &ctx,
                true
            )
            .await
            .unwrap(),
        Some(vec![ids[0]])
    );
    assert_eq!(observations(&store, &ctx, &[]).await, []);
    let remaining = store.get_units(&schema, "bank", &ids).await.unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, ids[1]);
    assert!(remaining[0].consolidated_at.is_none());
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn scoped_reconciler_recovers_unqueued_facts_without_duplicate_jobs() {
    use hs_store::BankDefaults;
    let server = MockServer::start().await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let schema = schema(&ctx);
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut fact = NewUnit::new("Recovery fact".into(), FactType::World);
        fact.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        store
            .insert_facts_batch(tx, &schema, "bank", &[fact])
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    assert_eq!(engine.reconcile_consolidations(&ctx).await.unwrap(), 1);
    assert_eq!(engine.reconcile_consolidations(&ctx).await.unwrap(), 0);
    let task = store
        .claim_batch(&schema, "worker", &["consolidation".into()], 10)
        .await
        .unwrap();
    assert_eq!(task.len(), 1);
    assert_eq!(task[0].bank_id, "bank");
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn scoped_round_respects_remaining_capacity_and_leaves_other_scopes_pending() {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(|request:&Request|{
        let body=String::from_utf8_lossy(&request.body);assert!(body.contains("1 observation slot(s) remaining"));assert!(body.contains("Fact for a"));assert!(!body.contains("Fact for b"));
        response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["First addition","Second addition"]})]))
    }).expect(1).mount(&server).await;
    let (engine, store, ctx) = fixture(
        &server,
        json!({"enable_auto_consolidation":false,"max_observations_per_scope":2}),
    )
    .await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item("Fact for a", "2025-01-01T00:00:00Z", &["a"], None),
            item("Fact for b", "2025-01-01T00:00:00Z", &["b"], None),
        ],
    )
    .await;
    let schema = schema(&ctx);
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut obs = NewUnit::new("Existing observation".into(), FactType::Observation);
        obs.tags = vec!["a".into()];
        obs.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        store.insert_observation(tx, &schema, "bank", &obs).await?;
        Ok(())
    })
    .await
    .unwrap();
    engine
        .submit_consolidation(
            "bank",
            ConsolidationTask {
                caller_requested: true,
                observation_scopes: Some(vec![vec!["a".into()]]),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.created, outcome.consolidated, outcome.more),
        (1, 1, false)
    );
    let rows = observations(&store, &ctx, &["a"]).await;
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().any(|row| row.text == "First addition"));
    let facts = store.get_units(&schema, "bank", &ids).await.unwrap();
    assert!(facts[0].consolidated_at.is_some());
    assert!(facts[1].consolidated_at.is_none());
    clean(&store, &ctx).await;
}

async fn seed_two_observations(
    store: &PgStore,
    schema: &Schema<'_>,
    ids: &[MemoryId],
) -> (MemoryId, MemoryId) {
    hs_store::bank_commit!(store, schema, "bank", async |tx| {
        let mut first = NewUnit::new("Original A".into(), FactType::Observation);
        first.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        first.source_memory_ids = vec![ids[0]];
        let mut second = NewUnit::new("Original B".into(), FactType::Observation);
        second.embedding = Some(Vector::from(vec![0.99, 0.15, 0.]));
        second.source_memory_ids = vec![ids[1]];
        let first = store.insert_observation(tx, schema, "bank", &first).await?;
        let second = store
            .insert_observation(tx, schema, "bank", &second)
            .await?;
        store
            .mark_consolidated(tx, schema, "bank", &ids[..2])
            .await?;
        Ok((first, second))
    })
    .await
    .unwrap()
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn update_dedup_moves_all_evidence_to_surviving_twin() {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(|request:&Request|{
        let body=String::from_utf8_lossy(&request.body);
        if body.contains("You reconcile long-term memory observations"){
            assert!(body.contains("Original B"));response(&json!({"action":"merge","reason":"Twin","text":"Both observations and the new fact"}))
        }else{response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"no","existing":[{"observation_id":"O1","effect":"changes","text":"A rewrite"}]})]))}
    }).expect(2).mount(&server).await;
    let (engine, store, ctx) =
        fixture(&server, json!({"consolidation_dedup_threshold":0.97})).await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item("Source A", "2025-01-01T00:00:00Z", &[], None),
            item("Source B", "2025-01-01T01:00:00Z", &[], None),
            item("New fact", "2025-01-02T00:00:00Z", &[], None),
        ],
    )
    .await;
    let (a, b) = seed_two_observations(&store, &schema(&ctx), &ids).await;
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.updated, outcome.deleted, outcome.created),
        (1, 1, 0)
    );
    let rows = observations(&store, &ctx, &[]).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, b);
    assert_ne!(rows[0].id, a);
    assert_eq!(rows[0].proof_count, Some(3));
    assert_eq!(rows[0].text, "Both observations and the new fact");
    assert!(
        ids.iter()
            .all(|id| rows[0].source_memory_ids.as_ref().unwrap().contains(id))
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn explicit_merge_delete_transfers_prior_evidence() {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(response(&json!({"facts":[{"fact_id":"F1","kind":"momentary"}],"deletes":[{"observation_id":"O1","merged_into":"O2"}]}))).expect(1).mount(&server).await;
    let (engine, store, ctx) = fixture(&server, json!({})).await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item("Source A", "2025-01-01T00:00:00Z", &[], None),
            item("Source B", "2025-01-01T01:00:00Z", &[], None),
            item("Merge fact", "2025-01-02T00:00:00Z", &[], None),
        ],
    )
    .await;
    let (_, b) = seed_two_observations(&store, &schema(&ctx), &ids).await;
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!((outcome.updated, outcome.deleted), (1, 1));
    let rows = observations(&store, &ctx, &[]).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, b);
    assert_eq!(rows[0].proof_count, Some(2));
    assert!(
        ids[..2]
            .iter()
            .all(|id| rows[0].source_memory_ids.as_ref().unwrap().contains(id))
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn concurrent_scope_insert_replans_before_exceeding_capacity() {
    let server = MockServer::start().await;
    let entered = Arc::new(tokio::sync::Notify::new());
    let notify = entered.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &Request| {
            let body = String::from_utf8_lossy(&request.body);
            if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                assert!(body.contains("1 observation slot(s) remaining"));
                notify.notify_one();
                response(&answer(&[
                    json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Stale create"]}),
                ]))
                .set_delay(std::time::Duration::from_millis(250))
            } else {
                assert!(body.contains("OBSERVATION LIMIT REACHED"));
                assert!(body.contains("Concurrent observation"));
                response(&answer(&[
                    json!({"fact_id":"F1","kind":"lasting","adds":"no"}),
                ]))
            }
        })
        .expect(2)
        .mount(&server)
        .await;
    let (engine, store, ctx) = fixture(&server, json!({"max_observations_per_scope":1})).await;
    let id = retain(
        &engine,
        &ctx,
        vec![item(
            "A new scoped fact",
            "2025-01-01T00:00:00Z",
            &["topic"],
            None,
        )],
    )
    .await[0];
    let s = schema(&ctx);
    let ((outcome, _), concurrent) = tokio::join!(run(&engine, &store, &ctx), async {
        tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified())
            .await
            .unwrap();
        let mut row = NewUnit::new("Concurrent observation".into(), FactType::Observation);
        row.tags = vec!["topic".into()];
        row.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        hs_store::bank_commit!(store, &s, "bank", async |tx| {
            store.insert_observation(tx, &s, "bank", &row).await
        })
        .await
        .unwrap()
    });
    // D-085: the commit must recheck capacity after the unlocked model call.
    assert_eq!(
        (outcome.created, outcome.consolidated, outcome.more),
        (0, 1, false)
    );
    let rows = observations(&store, &ctx, &["topic"]).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, concurrent);
    assert!(
        store.get_units(&s, "bank", &[id]).await.unwrap()[0]
            .consolidated_at
            .is_some()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn budgeted_evidence_keeps_whole_sources_and_repeated_proof() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(|request: &Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            let prompt = body["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_str()
                .unwrap();
            assert_eq!(prompt.matches("Shared small evidence").count(), 2);
            assert!(prompt.contains("\"proof_count\": 22"));
            assert!(!prompt.contains("Oversized evidence marker"));
            assert!(!prompt.contains("aaaaaaaaaaaaaaaaaaaa"));
            response(&answer(&[json!({"fact_id":"F1","kind":"momentary"})]))
        })
        .expect(1)
        .mount(&server)
        .await;
    let (engine,store,ctx)=fixture(&server,json!({"consolidation_source_facts_max_tokens":20,"consolidation_source_facts_max_tokens_per_observation":256})).await;
    retain(
        &engine,
        &ctx,
        vec![item("Fresh input", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await;
    let schema = schema(&ctx);
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut evidence = vec![
            NewUnit::new("Shared small evidence".into(), FactType::World),
            NewUnit::new("Oversized evidence marker ".repeat(1000), FactType::World),
            NewUnit::new("a".repeat(15000), FactType::World),
        ];
        evidence.extend(
            (0..19).map(|i| NewUnit::new(format!("Additional evidence {i}"), FactType::World)),
        );
        let ids = store
            .insert_facts_batch(tx, &schema, "bank", &evidence)
            .await?;
        store.mark_consolidated(tx, &schema, "bank", &ids).await?;
        let mut left = NewUnit::new("First related observation".into(), FactType::Observation);
        left.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        left.source_memory_ids = ids.clone();
        let mut right = NewUnit::new("Second related observation".into(), FactType::Observation);
        right.embedding = left.embedding.clone();
        right.source_memory_ids = ids;
        store
            .insert_observations(tx, &schema, "bank", &[left, right])
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.consolidated, outcome.created, outcome.updated),
        (1, 0, 0)
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn zero_evidence_budget_preserves_empty_sources_and_proof_counts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(|request: &Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            let prompt = body["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_str()
                .unwrap();
            assert!(prompt.contains("\"proof_count\": 3"));
            assert!(prompt.contains("\"source_memories\": [{\"text\": \"\""));
            assert!(prompt.contains("2024-02-03T04:05Z"));
            assert!(!prompt.contains("Nonempty source evidence"));
            response(&answer(&[json!({"fact_id":"F1","kind":"momentary"})]))
        })
        .expect(1)
        .mount(&server)
        .await;
    let (engine, store, ctx) =
        fixture(&server, json!({"consolidation_source_facts_max_tokens":0})).await;
    retain(
        &engine,
        &ctx,
        vec![item("Fresh input", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await;
    let schema = schema(&ctx);
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let mut empty = NewUnit::new(String::new(), FactType::World);
        empty.mentioned_at = Some("2024-02-03T04:05:00Z".parse().unwrap());
        let ids = store
            .insert_facts_batch(
                tx,
                &schema,
                "bank",
                &[
                    empty,
                    NewUnit::new("Nonempty source evidence".into(), FactType::World),
                    NewUnit::new(" ".into(), FactType::World),
                ],
            )
            .await?;
        store.mark_consolidated(tx, &schema, "bank", &ids).await?;
        let mut observation = NewUnit::new("Related observation".into(), FactType::Observation);
        observation.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        observation.source_memory_ids = ids;
        store
            .insert_observation(tx, &schema, "bank", &observation)
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.consolidated, outcome.created, outcome.updated),
        (1, 0, 0)
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn dedup_checks_a_hidden_twin_and_reuses_the_fresh_write_embedding() {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(|request:&Request|{
        let body=String::from_utf8_lossy(&request.body);
        if body.contains("You reconcile long-term memory observations") {
            assert!(body.contains("Hidden semantic twin"));
            response(&json!({"action":"merge","text":"Fresh merged observation","reason":"Same fact"}))
        } else {
            assert!(!body.contains("Hidden semantic twin"));
            response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Fresh merged observation"]})]))
        }
    }).expect(2).mount(&server).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let query_calls = Arc::new(AtomicUsize::new(0));
    let embedder = Arc::new(Embeddings(Some(calls.clone()), Some(query_calls.clone())));
    let (engine,store,ctx)=fixture_with_embedder(&server,json!({"consolidation_max_tokens":0,"consolidation_dedup_threshold":0.97,"enable_text_search":false}),embedder).await;
    let input = retain(
        &engine,
        &ctx,
        vec![item("Fresh input", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await[0];
    let s = schema(&ctx);
    let (prior, twin) = hs_store::bank_commit!(store, &s, "bank", async |tx| {
        let source = store
            .insert_facts_batch(
                tx,
                &s,
                "bank",
                &[NewUnit::new("Earlier evidence".into(), FactType::World)],
            )
            .await?[0];
        store.mark_consolidated(tx, &s, "bank", &[source]).await?;
        let mut observation = NewUnit::new("Hidden semantic twin".into(), FactType::Observation);
        observation.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
        observation.source_memory_ids = vec![source];
        let id = store
            .insert_observation(tx, &s, "bank", &observation)
            .await?;
        Ok((source, id))
    })
    .await
    .unwrap();
    let before = calls.load(Ordering::Relaxed);
    let query_before = query_calls.load(Ordering::Relaxed);
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(query_calls.load(Ordering::Relaxed), query_before);
    assert_eq!(
        (outcome.created, outcome.updated, outcome.consolidated),
        (0, 1, 1)
    );
    assert_eq!(calls.load(Ordering::Relaxed) - before, 1);
    let rows = observations(&store, &ctx, &[]).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, twin);
    assert_eq!(rows[0].text, "Fresh merged observation");
    assert_eq!(rows[0].proof_count, Some(2));
    assert_eq!(
        rows[0].source_memory_ids.as_deref(),
        Some(&[input, prior][..])
    );
    assert_eq!(
        history(&ctx, twin).await[0]["previous_text"],
        "Hidden semantic twin"
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn overlapping_scope_groups_serialize_and_reuse_document_embeddings() {
    let server = MockServer::start().await;
    let shared_calls = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with({
            let shared_calls = shared_calls.clone();
            move |request: &Request| {
                let body = String::from_utf8_lossy(&request.body);
                let (text, other) = if body.contains("[F1] Alpha source fact") {
                    ("Derived alpha statement", "Derived beta statement")
                } else {
                    assert!(body.contains("[F1] Beta source fact"));
                    ("Derived beta statement", "Derived alpha statement")
                };
                if body.contains("Overlapping scope mission") {
                    let previous = shared_calls.fetch_add(1, Ordering::Relaxed);
                    assert_eq!(body.contains(other), previous == 1);
                } else {
                    assert!(!body.contains(other));
                }
                response(&answer(&[
                    json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":[text]}),
                ]))
            }
        })
        .expect(4)
        .mount(&server)
        .await;
    let documents = Arc::new(AtomicUsize::new(0));
    let embedder = Arc::new(Embeddings(Some(documents.clone()), None));
    let (engine, store, ctx) = fixture_with_embedder(
        &server,
        json!({
            "consolidation_llm_parallelism": 2,
            "consolidation_strategies": [
                {"scopes":[{"tags":["b"]}],"observations_mission":"Overlapping scope mission"}
            ]
        }),
        embedder,
    )
    .await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item(
                "Alpha source fact",
                "2025-01-01T00:00:00Z",
                &["a", "b"],
                Some(&json!("per_tag")),
            ),
            item(
                "Beta source fact",
                "2025-01-02T00:00:00Z",
                &["b", "c"],
                Some(&json!("per_tag")),
            ),
        ],
    )
    .await;
    let before = documents.load(Ordering::Relaxed);
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.created, outcome.consolidated, outcome.more),
        (4, 2, false)
    );
    assert_eq!(outcome.pending_refresh_tags, ["a", "b", "c"]);
    assert_eq!(shared_calls.load(Ordering::Relaxed), 2);
    assert_eq!(documents.load(Ordering::Relaxed) - before, 2);
    for (tags, expected) in [
        (&["a"][..], &ids[..1]),
        (&["b"][..], &ids[..]),
        (&["c"][..], &ids[1..]),
    ] {
        let mut actual: Vec<_> = observations(&store, &ctx, tags)
            .await
            .into_iter()
            .flat_map(|row| row.source_memory_ids.unwrap())
            .collect();
        actual.sort_unstable();
        let mut expected = expected.to_vec();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn doc17_partial_reply_commits_accepted_writes_and_retries_only_omitted_facts() {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions"))
        .respond_with(|request: &Request| {
            let body:Value = serde_json::from_slice(&request.body).unwrap();
            let prompt=body["messages"].as_array().unwrap().last().unwrap()["content"].to_string();
            if prompt.contains("[F1] Accepted claim") {
                assert!(prompt.contains("[F2] Forgotten claim"));
                response(&answer(&[
                    json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Accepted observation"]}),
                    json!({"fact_id":"F3","kind":"momentary"})
                ]))
            } else {
                assert!(prompt.contains("[F1] Forgotten claim"));
                assert!(!prompt.contains("[F3] Passing chatter"));
                response(&answer(&[json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Recovered observation"]})]))
            }
        }).expect(2).mount(&server).await;
    let (engine, store, ctx) = fixture(&server, json!({"consolidation_llm_batch_size":3})).await;
    let ids = retain(
        &engine,
        &ctx,
        vec![
            item("Accepted claim", "2025-01-01T00:00:00Z", &[], None),
            item("Forgotten claim", "2025-01-02T00:00:00Z", &[], None),
            item("Passing chatter", "2025-01-03T00:00:00Z", &[], None),
        ],
    )
    .await;
    let (result, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (result.created, result.consolidated, result.failed),
        (2, 3, 0)
    );
    let rows = observations(&store, &ctx, &[]).await;
    assert_eq!(
        rows.iter()
            .find(|row| row.text == "Accepted observation")
            .unwrap()
            .source_memory_ids
            .as_deref(),
        Some(&ids[..1])
    );
    assert_eq!(
        rows.iter()
            .find(|row| row.text == "Recovered observation")
            .unwrap()
            .source_memory_ids
            .as_deref(),
        Some(&ids[1..2])
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn doc17_structured_triage_attaches_evidence_without_a_second_writer_call() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(response(&answer(&[
            json!({"fact_id":"F1","kind":"lasting","adds":"yes","new":["Alice lives in Berlin"]}),
        ])))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST")).and(path("/v1/systemone"))
        .respond_with(|request:&Request|{
            let body:Value=serde_json::from_slice(&request.body).unwrap();
            assert_eq!(body["state"]["new_fact"]["text"],"Alice lives in Berlin");
            assert_eq!(body["state"]["existing_observations"]["o0"]["text"],"Alice lives in Berlin");
            assert_eq!(body["state"]["new_fact"]["stated_on"],"2025-01-02");
            ResponseTemplate::new(200).set_body_json(json!({"answers":{
                "relation":{"choice":"restates"},"covers_o0":{"choice":"yes"},"touches_o0":{"choice":"no"}
            }}))
        }).expect(1).mount(&server).await;
    let (engine, store, ctx) = fixture(
        &server,
        json!({
            "consolidation_use_decision_model":true,
            "decision_model_provider":"typesafe",
            "decision_model_base_url":server.uri(),
            "decision_model_api_key":"fixture",
        }),
    )
    .await;
    let first = retain(
        &engine,
        &ctx,
        vec![item(
            "Alice moved to Berlin",
            "2025-01-01T00:00:00Z",
            &[],
            None,
        )],
    )
    .await;
    assert_eq!(run(&engine, &store, &ctx).await.0.created, 1);
    let prior = observations(&store, &ctx, &[]).await.remove(0);
    let second = retain(
        &engine,
        &ctx,
        vec![item(
            "Alice lives in Berlin",
            "2025-01-02T00:00:00Z",
            &[],
            None,
        )],
    )
    .await;
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.created, outcome.updated, outcome.consolidated),
        (0, 1, 1)
    );
    let row = observations(&store, &ctx, &[]).await.remove(0);
    assert_eq!(row.id, prior.id);
    assert_eq!(row.text, prior.text);
    assert_eq!(
        row.source_memory_ids
            .unwrap()
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>(),
        first.into_iter().chain(second).collect()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn doc17_manual_request_joins_processing_sweep_without_losing_continuation() {
    let server = MockServer::start().await;
    let (engine, store, ctx) = fixture(&server, json!({"enable_auto_consolidation":false})).await;
    // No consolidation has been requested yet.
    retain(
        &engine,
        &ctx,
        vec![item("One source", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await;
    let task = ConsolidationTask {
        caller_requested: true,
        ..Default::default()
    };
    let (id, deduplicated) = engine
        .submit_consolidation_result("bank", task.clone(), &ctx)
        .await
        .unwrap();
    assert!(!deduplicated);
    let schema = schema(&ctx);
    let claimed = store
        .claim_batch(&schema, "worker", &["consolidation".into()], 1)
        .await
        .unwrap();
    assert_eq!(claimed[0].operation_id, id);
    assert_eq!(
        engine
            .submit_consolidation_result("bank", task.clone(), &ctx)
            .await
            .unwrap(),
        (id, true)
    );
    let successor = hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        PgStore::enqueue_consolidation_in(tx, &schema, "bank", &task).await
    })
    .await
    .unwrap();
    assert_ne!(successor, id);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn manual_request_joins_a_just_finished_sweep_unless_facts_arrived() {
    let server = MockServer::start().await;
    let (engine, store, ctx) = fixture(&server, json!({"enable_auto_consolidation":false})).await;
    let settled = retain(
        &engine,
        &ctx,
        vec![item("Settled source", "2025-01-01T00:00:00Z", &[], None)],
    )
    .await;
    let schema = schema(&ctx);
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET consolidated_at=clock_timestamp() WHERE id=ANY($1)",
        schema.qualify("memory_units")
    )))
    .bind(&settled)
    .execute(store.pool())
    .await
    .unwrap();
    let task = ConsolidationTask {
        caller_requested: true,
        ..Default::default()
    };
    let submit = || engine.submit_consolidation_result("bank", task.clone(), &ctx);
    // Run a claimed sweep up to its saved result, without marking it completed.
    let sweep = async || {
        let claimed = store
            .claim_batch(&schema, "worker", &["consolidation".into()], 1)
            .await
            .unwrap()
            .remove(0);
        let outcome = engine
            .run_queued_consolidation("bank", &claimed, &ctx)
            .await
            .unwrap();
        assert_eq!((outcome.considered, outcome.more), (0, false));
        claimed.operation_id
    };
    let finish = async |id| {
        let outcome = OperationOutcome::Completed(serde_json::Map::new());
        assert!(
            store
                .finish_operation(&schema, "bank", id, "worker", &outcome)
                .await
                .unwrap()
        );
    };

    let (first, joined) = submit().await.unwrap();
    assert!(!joined);
    assert_eq!(sweep().await, first);
    assert_eq!(submit().await.unwrap(), (first, true));

    // The rest of the burst can arrive just after the sweep completed.
    finish(first).await;
    assert_eq!(submit().await.unwrap(), (first, true));

    // A later request is a new run.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET completed_at=completed_at-interval '2 seconds' WHERE operation_id=$1",
        schema.qualify("async_operations")
    )))
    .bind(first)
    .execute(store.pool())
    .await
    .unwrap();
    let (second, joined) = submit().await.unwrap();
    assert!(!joined);
    assert_ne!(second, first);

    // Facts committed after the sweep's final backlog check need another run.
    assert_eq!(sweep().await, second);
    finish(second).await;
    retain(
        &engine,
        &ctx,
        vec![item("Late source", "2025-01-02T00:00:00Z", &[], None)],
    )
    .await;
    let (third, joined) = submit().await.unwrap();
    assert!(!joined);
    assert_ne!(third, second);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn doc17_empty_consolidation_skips_model_sweep_but_drains_persisted_refresh_tags() {
    let server = MockServer::start().await;
    let (engine, store, ctx) = fixture(&server, json!({"enable_auto_consolidation":false})).await;
    retain(
        &engine,
        &ctx,
        vec![item(
            "Already consolidated imported fact",
            "2025-01-01T00:00:00Z",
            &["topic"],
            None,
        )],
    )
    .await;
    let schema = schema(&ctx);
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET consolidated_at=clock_timestamp() WHERE bank_id='bank'",
        schema.qualify("memory_units")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,name,source_query,content,tags,trigger,last_refreshed_at) VALUES('imported','bank','Imported','question','Imported answer',ARRAY['topic'],'{{\"refresh_after_consolidation\":true}}'::jsonb,'2000-01-01')",schema.qualify("mental_models"))))
        .execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,url,event_types) VALUES($1,'bank','https://example.invalid',ARRAY['consolidation.consolidating','consolidation.refreshing_mental_models','consolidation.completed'])",schema.qualify("webhooks"))))
        .bind(Uuid::new_v4()).execute(store.pool()).await.unwrap();
    let manual = ConsolidationTask {
        caller_requested: true,
        ..Default::default()
    };
    engine
        .submit_consolidation("bank", manual.clone(), &ctx)
        .await
        .unwrap();
    let (outcome, op) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.considered, outcome.mental_models_scheduled),
        (0, 0)
    );
    assert!(!outcome.more);
    assert_eq!(
        engine
            .run_queued_consolidation("bank", &op, &ctx)
            .await
            .unwrap(),
        outcome
    );
    assert_eq!(
        store
            .claim_batch(
                &schema,
                "worker",
                &["refresh_mental_model".into(), "webhook_delivery".into()],
                10
            )
            .await
            .unwrap()
            .len(),
        0
    );
    let carry = ConsolidationTask {
        pending_refresh_tags: vec!["topic".into()],
        ..manual
    };
    engine
        .submit_consolidation("bank", carry, &ctx)
        .await
        .unwrap();
    let (outcome, _) = run(&engine, &store, &ctx).await;
    assert_eq!(
        (outcome.considered, outcome.mental_models_scheduled),
        (0, 1)
    );
    assert_eq!(outcome.pending_refresh_tags, ["topic"]);
    let mut tasks = store
        .claim_batch(
            &schema,
            "worker",
            &["refresh_mental_model".into(), "webhook_delivery".into()],
            10,
        )
        .await
        .unwrap();
    tasks.sort_by_key(|task| task.operation_type.clone());
    assert_eq!(tasks.len(), 4);
    assert_eq!(tasks[0].operation_type, "refresh_mental_model");
    assert_eq!(
        tasks[0].task_payload.as_ref().unwrap()["mental_model_id"],
        "imported"
    );
    clean(&store, &ctx).await;
}
