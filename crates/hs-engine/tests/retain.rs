use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use hs_core::{
    Error, RequestContext, Result,
    config::{HindsightConfig, LlmProvider},
    types::{FactType, OperationStatus},
};
use hs_engine::{
    MemoryEngine,
    retain::{RetainItem, RetainOptions},
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{
    BankDefaults, NewEntity, NewUnit, Page, PgStore, RetainAnnCheckpoint, RetainCompleted,
    RetainProbe, Schema, UnitListQuery, Vector,
};
use serde_json::{Value, json};
use uuid::Uuid;
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{method, path},
};

#[derive(Default)]
struct Embeddings {
    count: AtomicUsize,
    fail_on_retry_text: AtomicBool,
    release_failure: tokio::sync::Notify,
    pause_delta: AtomicBool,
    entered_delta: tokio::sync::Notify,
    resume_delta: tokio::sync::Notify,
}

#[async_trait::async_trait]
impl Embedder for Embeddings {
    fn dimension(&self) -> usize {
        3
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.fail_on_retry_text.load(Ordering::Relaxed)
            && texts.iter().any(|text| text.contains("Retry section"))
        {
            self.release_failure.notified().await;
            return Err(Error::Upstream("Synthetic embedding failure".into()));
        }
        if texts.iter().any(|text| text.contains("Replacement"))
            && self.pause_delta.swap(false, Ordering::Relaxed)
        {
            self.entered_delta.notify_one();
            self.resume_delta.notified().await;
        }
        self.count.fetch_add(texts.len(), Ordering::Relaxed);
        Ok(vec![vec![1.0, 0.25, 0.0]; texts.len()])
    }

    async fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
        Ok(vec![1.0, 0.25, 0.0])
    }

    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 3,
        }
    }
}

async fn fixture(settings: Value) -> (MemoryEngine, Arc<PgStore>, Arc<Embeddings>, RequestContext) {
    let mut settings = settings;
    settings["llm"] = json!({"provider":"none"});
    let mut config: HindsightConfig = serde_json::from_value(settings).unwrap();
    if config.retain_llm.provider != LlmProvider::None {
        assert!(
            config
                .retain_llm
                .base_url
                .as_deref()
                .is_some_and(|url| url.starts_with("http://127.0.0.1:")),
            "retain fixtures must use a loopback LLM"
        );
    }
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("set HINDSIGHT_STORAGE_TEST_URL"));
    config.db_pool_min_size = 0;
    config.db_pool_max_size = 8;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let schema = format!("hs_retain_{}", Uuid::new_v4().simple());
    let name = Schema::new(&schema).unwrap();
    store.migrate(&name).await.unwrap();
    store.ensure_embedding_dimension(&name, 3).await.unwrap();
    let embedder = Arc::new(Embeddings::default());
    let engine = MemoryEngine::new(store.clone(), Arc::new(config), embedder.clone()).unwrap();
    let context = RequestContext {
        schema: Some(schema),
        ..Default::default()
    };
    (engine, store, embedder, context)
}

async fn clean(store: &PgStore, ctx: &RequestContext) {
    let schema = Schema::from_context(ctx).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

fn item(value: Value) -> RetainItem {
    serde_json::from_value(value).unwrap()
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn chunks_delta_and_concurrent_append_keep_unchanged_facts() {
    let (engine, store, embedder, context) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":18,
    }))
    .await;
    let schema = Schema::from_context(&context).unwrap();
    let initial = |metadata: &str, tag: &str| {
        item(json!({
            "document_id":"notes","content":"First section.\n\nSecond section.\n\nThird section.",
            "context":"note","metadata":{"source":metadata},"tags":[tag],
            "entities":[{"text":"Alpha"},{"text":"Beta"}],
            "timestamp":"2025-01-02T12:00:00Z",
        }))
    };
    let original = engine
        .retain_batch(
            "bank",
            vec![initial("first", "old")],
            RetainOptions::default(),
            &context,
        )
        .await
        .unwrap();
    assert_eq!(original.unit_ids[0].len(), 3);
    assert_eq!(original.usage.total_tokens, 0);
    assert_eq!(embedder.count.load(Ordering::Relaxed), 3);
    let stale = seed_observation(&store, &schema, original.unit_ids[0][0]).await;
    let relabeled = engine
        .retain_batch(
            "bank",
            vec![initial("second", "new")],
            RetainOptions::default(),
            &context,
        )
        .await
        .unwrap();
    assert_eq!(original.unit_ids, relabeled.unit_ids);
    assert_eq!(
        store.get_units(&schema, "bank", &[stale]).await.unwrap(),
        Vec::new()
    );
    let facts = store
        .get_units(&schema, "bank", &relabeled.unit_ids[0])
        .await
        .unwrap();
    assert!(
        facts
            .iter()
            .all(|fact| fact.tags == ["new"] && fact.metadata["source"] == "second")
    );
    assert_eq!(embedder.count.load(Ordering::Relaxed), 3);
    let append = |content: &str| {
        item(json!({
            "document_id":"notes","content":content,"update_mode":"append","timestamp":"unset",
        }))
    };
    let opts = RetainOptions::default();
    let (left, right) = tokio::join!(
        engine.retain_batch(
            "bank",
            vec![append("Fourth section.")],
            opts.clone(),
            &context
        ),
        engine.retain_batch("bank", vec![append("Fifth section.")], opts, &context),
    );
    left.unwrap();
    right.unwrap();
    let doc = store
        .get_document(&schema, "bank", "notes")
        .await
        .unwrap()
        .unwrap();
    let body = doc.original_text.unwrap();
    assert!(body.starts_with("First section.\n\nSecond section.\n\nThird section."));
    assert!(body.contains("Fourth section.") && body.contains("Fifth section."));
    let kept = store
        .get_units(&schema, "bank", &original.unit_ids[0][..2])
        .await
        .unwrap();
    assert_eq!(kept.len(), 2);
    let before = embedder.count.load(Ordering::Relaxed);
    let reprocessed = engine
        .reprocess_document("bank", "notes", &context)
        .await
        .unwrap();
    assert_eq!(reprocessed.unit_ids[0].len(), 5);
    assert!(embedder.count.load(Ordering::Relaxed) > before);
    assert_eq!(
        store
            .get_units(&schema, "bank", &original.unit_ids[0])
            .await
            .unwrap(),
        Vec::new()
    );
    clean(&store, &context).await;
}

async fn seed_observation(store: &PgStore, schema: &Schema<'_>, source: Uuid) -> Uuid {
    store
        .with_bank_commit(schema, "bank", async |tx| {
            let mut observation = NewUnit::new("Private observation".into(), FactType::Observation);
            observation.source_memory_ids = vec![source];
            observation.tags = vec!["old".into()];
            store
                .insert_observation(tx, schema, "bank", &observation)
                .await
        })
        .await
        .unwrap()
}

fn completion(facts: &str, finish: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id":"chat-1","object":"chat.completion","created":1,"model":"fixture",
        "choices":[{"index":0,"message":{"role":"assistant","content":facts},"finish_reason":finish}],
        "usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17},
    }))
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for the mock provider"]
async fn extraction_retries_shape_errors_and_writes_graph() {
    let provider = MockServer::start().await;
    let attempts = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST")).and(path("/v1/chat/completions"))
        .respond_with({
            let attempts = attempts.clone();
            move |request: &Request| {
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                assert!(body["response_format"].is_object());
                match attempts.fetch_add(1,Ordering::Relaxed) {
                    0 => completion(r#"{"not_facts":[]}"#,"stop"),
                    1 => {
                        assert!(body["messages"].to_string().contains("facts"));
                        completion(r#"{"facts":[{"summary":"alice installed the package"}]}"#,"stop")
                    }
                    2 => {
                        assert!(body["messages"].to_string().contains("Valid keys"));
                        completion(r#"{"facts":[{"what":"Alice installed the package.","fact_type":"assistant","entities":[{"text":"Alice"},"Rust"]},{"what":"Build completed yesterday.","fact_kind":"event","fact_type":"world","entities":["Rust"],"causal_relations":[{"target_index":0,"relation_type":"caused_by"}]}]}"#,"stop")
                    }
                    _ => completion(r#"{"facts":[{"unreadable":"missing text"}]}"#,"stop"),
                }
            }
        }).expect(6).mount(&provider).await;
    let (engine,store,embedder,ctx) = fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "retain_llm_max_retries":2,
    })).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let first = item(json!({
        "content":"I installed Rust and the build completed yesterday.","document_id":"build",
        "timestamp":"2025-02-10T12:00:00+03:00","tags":["dev"],
        "entities":[{"text":"Third entity"}],"resolve_entities":false,
    }));
    let outcome = engine
        .retain_batch("bank", vec![first], RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(outcome.unit_ids[0].len(), 2);
    assert_eq!(outcome.usage.total_tokens, 51);
    assert_eq!(embedder.count.load(Ordering::Relaxed), 2);
    let rows = store
        .get_units(&schema, "bank", &outcome.unit_ids[0])
        .await
        .unwrap();
    assert_eq!(rows[0].fact_type, FactType::Experience);
    assert_eq!(rows[1].fact_type, FactType::World);
    assert_eq!(
        rows[1].occurred_start.unwrap().to_string(),
        "2025-02-08T21:00:00.01Z"
    );
    let stats = store.bank_stats(&schema, "bank").await.unwrap();
    assert_eq!(stats.links_by_type["caused_by"], 1);
    assert_eq!(stats.links_by_type["causes"], 1);
    assert_eq!(stats.pending_operations, 1);
    let failed = item(json!({"content":"Something else","document_id":"failure"}));
    assert!(matches!(
        engine
            .retain_batch("bank", vec![failed], RetainOptions::default(), &ctx)
            .await,
        Err(Error::Upstream(_))
    ));
    assert!(
        store
            .get_document(&schema, "bank", "failure")
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(
        store
            .list_units(
                &schema,
                "bank",
                &UnitListQuery {
                    page: Page::new(0, 10).unwrap(),
                    ..Default::default()
                }
            )
            .await
            .unwrap()
            .items
            .len(),
        2
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn queued_streaming_retain_resumes_after_a_committed_part() {
    Box::pin(streaming_resume(false, RecoveryChange::None)).await;
    Box::pin(streaming_resume(true, RecoveryChange::None)).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn streaming_recovery_rejects_a_stale_document_version() {
    Box::pin(streaming_resume(true, RecoveryChange::Version)).await;
    Box::pin(streaming_resume(true, RecoveryChange::Payload)).await;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecoveryChange {
    None,
    Version,
    Payload,
}

async fn streaming_resume(multiple: bool, change: RecoveryChange) {
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":18,
        "retain_chunk_batch_size":2,"retain_batch_tokens":256,
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let contents = if multiple {
        vec![
            "First section.\n\nSecond section.",
            "Retry section.\n\nFourth section.",
        ]
    } else {
        vec!["First section.\n\nSecond section.\n\nRetry section.\n\nFourth section."]
    };
    let items = contents
        .into_iter()
        .map(|content| {
            item(json!({
                "content":content,"document_id":"streamed","timestamp":"unset","context":"Recovery context",
            }))
        })
        .collect();
    let ids = engine
        .submit_async_retain("bank", items, RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(ids.len(), 1);
    let id = ids[0];
    let original = store
        .get_operation(&schema, "bank", id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(original.serialization_key.as_deref(), Some("streamed"));
    embedder.fail_on_retry_text.store(true, Ordering::Relaxed);
    let track = wait_for_first_part(&store, &schema, id, &embedder);
    let (result, first) = tokio::join!(engine.run_queued_retain("bank", &original, &ctx), track);
    assert!(
        matches!(result,Err(Error::Upstream(reason)) if reason.contains("Synthetic embedding failure"))
    );
    embedder.fail_on_retry_text.store(false, Ordering::Relaxed);
    if change == RecoveryChange::Version {
        // A separate committed version invalidates the old operation's prefix.
        store
            .with_bank_commit(&schema, "bank", async |tx| {
                PgStore::touch_retain_document_in(tx, &schema, "bank", "streamed").await
            })
            .await
            .unwrap();
    }
    let mut retry = store
        .get_operation(&schema, "bank", id)
        .await
        .unwrap()
        .unwrap();
    if change == RecoveryChange::Payload {
        retry.task_payload.as_mut().unwrap()["contents"][1]["metadata"] = json!({"changed":"yes"});
    }
    let result = engine
        .run_queued_retain("bank", &retry, &ctx)
        .await
        .unwrap();
    assert_eq!(
        result.unit_ids.iter().map(Vec::len).collect::<Vec<_>>(),
        if multiple { vec![2, 2] } else { vec![4] }
    );
    let all: Vec<_> = result.unit_ids.iter().flatten().copied().collect();
    assert_eq!(
        first.iter().all(|unit| all.contains(&unit.id)),
        change == RecoveryChange::None
    );
    assert_eq!(
        embedder.count.load(Ordering::Relaxed),
        if change == RecoveryChange::None { 4 } else { 6 }
    );
    if change == RecoveryChange::None {
        let encoding = HindsightConfig::default().tokenizer_encoding;
        let tokens = encoding.count("Retry section.")
            + encoding.count("Fourth section.")
            + 2 * encoding.count("Recovery context");
        assert_eq!(
            result.processed_content_tokens,
            Some(u64::try_from(tokens).unwrap())
        );
    }
    let facts = store.get_units(&schema, "bank", &all).await.unwrap();
    assert!(facts.iter().all(|fact| fact.mentioned_at.is_none()));
    assert_completed_ann_replay(&engine, &store, &ctx, id, &result).await;
    clean(&store, &ctx).await;
}

async fn assert_completed_ann_replay(
    engine: &MemoryEngine,
    store: &PgStore,
    ctx: &RequestContext,
    id: Uuid,
    result: &hs_engine::retain::RetainOutcome,
) {
    let schema = Schema::from_context(ctx).unwrap();
    let stored = store
        .get_operation(&schema, "bank", id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        stored.result_metadata["facts_committed_document_ids"],
        json!(["streamed"])
    );
    assert_eq!(
        store
            .bank_stats(&schema, "bank")
            .await
            .unwrap()
            .links_by_type["semantic"],
        12
    );
    assert!(
        stored.result_metadata["retain_ann_pending"]
            .get("streamed")
            .is_none()
    );
    assert_completed_replay_without_source(engine, ctx, &stored, result).await;
    // Simulate a crash between the final fact checkpoint and ANN. A completed
    // replay refreshes its saved seeds idempotently without extracting again.
    store
        .with_bank_commit(&schema, "bank", async |tx| {
            PgStore::checkpoint_retain_in(
                tx,
                &schema,
                "bank",
                id,
                "streamed",
                &RetainCompleted {
                    unit_ids: &result.unit_ids,
                    written: 4,
                    ann: RetainAnnCheckpoint {
                        atomic_seeds: None,
                        minimum: None,
                    },
                },
            )
            .await
        })
        .await
        .unwrap();
    assert_eq!(
        engine
            .run_queued_retain("bank", &stored, ctx)
            .await
            .unwrap()
            .unit_ids,
        result.unit_ids
    );
    let replayed = store
        .get_operation(&schema, "bank", id)
        .await
        .unwrap()
        .unwrap();
    assert!(
        replayed.result_metadata["retain_ann_pending"]
            .get("streamed")
            .is_none()
    );
    assert_eq!(
        store
            .bank_stats(&schema, "bank")
            .await
            .unwrap()
            .links_by_type["semantic"],
        12
    );
}

async fn assert_completed_replay_without_source(
    engine: &MemoryEngine,
    ctx: &RequestContext,
    stored: &hs_core::types::AsyncOperation,
    expected: &hs_engine::retain::RetainOutcome,
) {
    let mut replay = stored.clone();
    replay.task_payload.as_mut().unwrap()["contents"][0]["event_date"] =
        json!("invalid former date");
    let outcome = engine
        .run_queued_retain("bank", &replay, ctx)
        .await
        .unwrap();
    assert_eq!(outcome.unit_ids, expected.unit_ids);
    assert_eq!(outcome.processed_content_tokens, Some(0));
}

async fn wait_for_first_part(
    store: &PgStore,
    schema: &Schema<'_>,
    id: Uuid,
    embedder: &Embeddings,
) -> Vec<hs_store::RetainedUnit> {
    use std::time::Duration;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let running = store
                .get_operation(schema, "bank", id)
                .await
                .unwrap()
                .unwrap();
            if running
                .result_metadata
                .get("retain_chunk_progress")
                .is_some_and(|progress| progress["streamed"] == 2)
            {
                assert!(
                    !running
                        .result_metadata
                        .contains_key("facts_committed_document_ids")
                );
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let first = store
        .retained_units(schema, "bank", "streamed")
        .await
        .unwrap();
    assert_eq!(first.len(), 2);
    embedder.release_failure.notify_one();
    first
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn exact_unicode_entities_follow_database_identity() {
    let (engine, store, _, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    for id in ["first", "second"] {
        engine
            .retain_batch(
                "bank",
                vec![
                    item(json!({
                        "content":"A visit to İstanbul","document_id":id,
                        "entities":[{"text":"İstanbul"},{"text":"RUST"}],"resolve_entities":false,
                    })),
                    item(json!({
                        "content":"Another visit","document_id":id,
                        "entities":[{"text":"İstanbul"},{"text":"rust"}],"resolve_entities":false,
                    })),
                ],
                RetainOptions::default(),
                &ctx,
            )
            .await
            .unwrap();
    }
    let entities = store
        .list_entities(&schema, "bank", None, Page::new(0, 10).unwrap())
        .await
        .unwrap()
        .items;
    assert_eq!(entities.len(), 2);
    assert!(entities.iter().all(|entity| entity.mention_count == 4));
    assert!(
        entities
            .iter()
            .any(|entity| entity.canonical_name == "İstanbul")
    );
    let city = entities
        .iter()
        .find(|entity| entity.canonical_name == "İstanbul")
        .unwrap();
    let rust = entities.iter().find(|entity| entity.id != city.id).unwrap();
    let edges = store
        .cooccurrences(&schema, "bank", &[city.id])
        .await
        .unwrap();
    assert_eq!(edges[0].cooccurrence_count, 4);
    store
        .with_bank_commit(&schema, "bank", async |tx| {
            let ids = store
                .insert_entities(
                    tx,
                    &schema,
                    "bank",
                    &[NewEntity {
                        canonical_name: "Unrelated partner".into(),
                        metadata: serde_json::Map::new(),
                        label: false,
                    }],
                )
                .await?;
            store
                .upsert_cooccurrences(tx, &schema, "bank", &[(ids[0], rust.id)])
                .await
        })
        .await
        .unwrap();
    let neighbors = store
        .retain_context_neighbors(
            &schema,
            "bank",
            &[city.id],
            std::slice::from_ref(&rust.canonical_name),
        )
        .await
        .unwrap();
    assert_eq!(neighbors, vec![(city.id, rust.canonical_name.clone(), 2)]);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn temporal_neighbors_preserve_date_precedence() {
    let (_, store, _, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let near: jiff::Timestamp = "2025-02-10T00:00:00Z".parse().unwrap();
    let far: jiff::Timestamp = "2025-02-04T00:00:00Z".parse().unwrap();
    let mut units = Vec::new();
    for (start, mentioned, event) in [
        (Some(near), Some(far), Some(far)),
        (None, Some(near), Some(far)),
        (None, None, Some(near)),
        (Some(far), Some(near), Some(near)),
        (None, Some(far), Some(near)),
        (None, None, None),
    ] {
        let mut unit = NewUnit::new("Dated fact".into(), FactType::World);
        unit.occurred_start = start;
        unit.mentioned_at = mentioned;
        unit.event_date = event;
        units.push(unit);
    }
    let ids = store
        .with_bank_commit(&schema, "bank", async |tx| {
            store.insert_facts_batch(tx, &schema, "bank", &units).await
        })
        .await
        .unwrap();
    let embedding = Vector::from(vec![1.0, 0.0, 0.0]);
    let probes = [
        RetainProbe {
            embedding: &embedding,
            at: Some(near),
            fact_type: FactType::World,
        },
        RetainProbe {
            embedding: &embedding,
            at: None,
            fact_type: FactType::World,
        },
    ];
    let neighbors = store
        .retain_temporal_neighbors(&schema, "bank", &probes, &[])
        .await
        .unwrap();
    assert_eq!(neighbors.len(), 3);
    assert!(neighbors.iter().all(|n| n.index == 0
        && n.temporal
        && (n.weight - 1.0).abs() < f64::EPSILON
        && ids[..3].contains(&n.other)));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn retain_memory_budget_rejects_oversized_prepared_part_before_embedding() {
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":700_000,
        "retain_memory_budget_mb":1,
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let result = engine
        .retain_batch(
            "bank",
            vec![item(json!({
                "content":"A repeated source sentence. ".repeat(24000),
                "document_id":"oversized",
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await;
    assert!(
        matches!(result,Err(Error::BadRequest(message)) if message.contains("RETAIN_MEMORY_BUDGET_MB"))
    );
    assert_eq!(embedder.count.load(Ordering::Relaxed), 0);
    assert!(
        store
            .get_document(&schema, "bank", "oversized")
            .await
            .unwrap()
            .is_none()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn queued_oversized_document_preserves_disabled_source_text_policy() {
    let (engine,store,embedder,ctx)=fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":18,"retain_batch_tokens":4,"store_document_text":false,
    })).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let content = "One section. Two section. Three section. Four section. Five section.";
    let input = || item(json!({"content":content,"document_id":"private","timestamp":"unset"}));
    let ids = engine
        .submit_async_retain("bank", vec![input()], RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(ids.len(), 1);
    let operation = store
        .get_operation(&schema, "bank", ids[0])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        operation.task_payload.as_ref().unwrap()["contents"][0]["content"],
        content
    );
    let result = engine
        .run_queued_retain("bank", &operation, &ctx)
        .await
        .unwrap();
    assert!(result.unit_ids[0].len() > 1);
    let doc = store
        .get_document(&schema, "bank", "private")
        .await
        .unwrap()
        .unwrap();
    assert!(doc.original_text.is_none());
    let mut chunks = store
        .get_chunks_for_document(&schema, "bank", "private")
        .await
        .unwrap();
    assert!(
        chunks
            .iter()
            .all(|chunk| chunk.chunk_text.is_empty() && chunk.content_hash.is_some())
    );
    let before = embedder.count.load(Ordering::Relaxed);
    // A legacy row with the right hash but stored source text must still be erased.
    chunks[0].chunk_text = "Legacy source".into();
    store
        .replace_chunks(&schema, "bank", "private", &chunks)
        .await
        .unwrap();
    let repeated = engine
        .retain_batch("bank", vec![input()], RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(repeated.unit_ids, result.unit_ids);
    assert_eq!(embedder.count.load(Ordering::Relaxed), before);
    assert!(
        store
            .get_chunks_for_document(&schema, "bank", "private")
            .await
            .unwrap()
            .iter()
            .all(|chunk| chunk.chunk_text.is_empty())
    );
    let append = item(json!({"content":"Extra","document_id":"private","update_mode":"append"}));
    assert!(matches!(
        engine
            .submit_async_retain("bank", vec![append.clone()], RetainOptions::default(), &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    assert!(matches!(
        engine
            .retain_batch("bank", vec![append], RetainOptions::default(), &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    let no_id = item(json!({"content":"Extra","update_mode":"append"}));
    assert!(matches!(
        engine
            .submit_async_retain("bank", vec![no_id], RetainOptions::default(), &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for the mock provider"]
#[allow(clippy::too_many_lines)] // One lifecycle verifies the intermediate and recovered queue state.
async fn recovered_deletion_only_part_queues_consolidation() {
    let provider = MockServer::start().await;
    let fail = Arc::new(AtomicBool::new(false));
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with({
        let fail=fail.clone();
        move |request:&Request| {
            let body:Value=serde_json::from_slice(&request.body).unwrap();
            let messages=body["messages"].to_string();
            if messages.contains("Retry section") {
                if fail.load(Ordering::Relaxed) {completion(r#"{"facts":[{"what":"Retry section","fact_kind":"event","fact_type":"world"}]}"#,"stop")}
                else {completion(r#"{"facts":[]}"#,"stop")}
            } else if messages.contains("Replacement") {completion(r#"{"facts":[]}"#,"stop")}
            else {completion(r#"{"facts":[{"what":"One fact","fact_kind":"event","fact_type":"world"}]}"#,"stop")}
        }
    }).mount(&provider).await;
    let (engine,store,embedder,ctx)=fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "retain_chunk_size":18,"retain_chunk_batch_size":2,
    })).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let input =
        |content: &str| item(json!({"content":content,"document_id":"notes","timestamp":"unset"}));
    let original = engine
        .retain_batch(
            "bank",
            vec![input("First section.\n\nSecond section.\n\nThird section.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(original.unit_ids[0].len(), 3);
    let claimed = store
        .claim_batch(&schema, "fixture-worker", &["consolidation".into()], 1)
        .await
        .unwrap();
    assert_eq!(claimed.len(), 1);
    assert!(
        store
            .complete_operation(
                &schema,
                "bank",
                claimed[0].operation_id,
                "fixture-worker",
                serde_json::Map::new()
            )
            .await
            .unwrap()
    );
    let ops = engine
        .submit_async_retain(
            "bank",
            vec![input(
                "Replacement A.\n\nReplacement B.\n\nThird section.\n\nRetry section.",
            )],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let op = store
        .get_operation(&schema, "bank", ops[0])
        .await
        .unwrap()
        .unwrap();
    fail.store(true, Ordering::Relaxed);
    embedder.fail_on_retry_text.store(true, Ordering::Relaxed);
    let wait = wait_for_deleted_prefix(&store, &schema, ops[0], &embedder);
    let (first, ()) = tokio::join!(engine.run_queued_retain("bank", &op, &ctx), wait);
    assert!(matches!(first, Err(Error::Upstream(_))));
    let pending = |operations: Vec<hs_core::types::AsyncOperation>| {
        let mut kinds: Vec<_> = operations.into_iter().map(|op| op.operation_type).collect();
        kinds.sort_unstable();
        kinds
    };
    let before = store
        .list_operations(
            &schema,
            "bank",
            Some(OperationStatus::Pending),
            Page::default(),
        )
        .await
        .unwrap();
    // D-092: graph repair is queued with the committed deletes, while
    // consolidation still waits for the final part of the retain.
    assert_eq!(pending(before.items), ["graph_maintenance", "retain"]);
    fail.store(false, Ordering::Relaxed);
    embedder.fail_on_retry_text.store(false, Ordering::Relaxed);
    let result = engine.run_queued_retain("bank", &op, &ctx).await.unwrap();
    assert_eq!(result.unit_ids[0], vec![original.unit_ids[0][2]]);
    let after = store
        .list_operations(
            &schema,
            "bank",
            Some(OperationStatus::Pending),
            Page::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        pending(after.items),
        ["consolidation", "graph_maintenance", "retain"]
    );
    clean(&store, &ctx).await;
}

async fn wait_for_deleted_prefix(
    store: &PgStore,
    schema: &Schema<'_>,
    id: Uuid,
    embedder: &Embeddings,
) {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let progress = store
                .retain_part_checkpoint(schema, "bank", id, "notes")
                .await
                .unwrap();
            if let Some(part) = progress {
                assert_eq!(part.end, 3); // the reused third chunk costs no extraction slot
                assert!(part.mutated);
                assert_eq!(part.written, Some(0));
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    embedder.release_failure.notify_one();
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn retain_memory_budget_charges_shared_metadata_once_per_part() {
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":12,"retain_chunk_batch_size":100,"retain_memory_budget_mb":1,
    })).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let blob = "a".repeat(60_000);
    let source = (0..30)
        .map(|i| format!("Part {i:03}."))
        .collect::<Vec<_>>()
        .join("\n\n");
    let result = engine.retain_batch("bank",vec![
        item(json!({
            "content":source,"document_id":"large-metadata",
            "metadata":{"blob":blob},"context":"first context","observation_scopes":[["first"]],
        })),
        item(json!({
            "content":"Another.","document_id":"large-metadata",
            "metadata":{"blob":"another"},"context":"second context","observation_scopes":[["second"]],
        })),
    ],RetainOptions::default(),&ctx).await.unwrap();
    assert_eq!(
        result.unit_ids.iter().map(Vec::len).collect::<Vec<_>>(),
        [30, 1]
    );
    assert_eq!(embedder.count.load(Ordering::Relaxed), 31);
    let rows = store
        .get_units(&schema, "bank", &result.unit_ids[0])
        .await
        .unwrap();
    assert!(rows.iter().all(|row| row.metadata["blob"] == blob
        && row.context.as_deref() == Some("first context")
        && row.observation_scopes == Some(json!([["first"]]))));
    let rows = store
        .get_units(&schema, "bank", &result.unit_ids[1])
        .await
        .unwrap();
    assert_eq!(rows[0].metadata["blob"], "another");
    assert_eq!(rows[0].context.as_deref(), Some("second context"));
    assert_eq!(rows[0].observation_scopes, Some(json!([["second"]])));
    let over = engine.retain_batch("bank",vec![item(json!({
        "content":"Tiny source.","document_id":"too-large-metadata","metadata":{"blob":"b".repeat(1_100_000)},
    }))],RetainOptions::default(),&ctx).await;
    assert!(
        matches!(over,Err(Error::BadRequest(message)) if message.contains("RETAIN_MEMORY_BUDGET_MB"))
    );
    assert_eq!(embedder.count.load(Ordering::Relaxed), 31);
    assert!(
        store
            .get_document(&schema, "bank", "too-large-metadata")
            .await
            .unwrap()
            .is_none()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn structured_document_join_and_append_reuse_parsed_conversations() {
    let (engine, store, _, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":60,"retain_structured_chunk_size":60,
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let item_for = |text: &str| {
        item(json!({"document_id":"conversation","timestamp":"unset",
        "content":json!([{"role":"user","content":text}]).to_string()}))
    };
    let first = engine
        .retain_batch(
            "bank",
            vec![item_for("First"), item_for("Second")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let mut third = item_for("Third");
    third.update_mode = Some(hs_engine::retain::UpdateMode::Append);
    let appended = engine
        .retain_batch("bank", vec![third], RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(appended.unit_ids[0].len(), 3);
    assert_eq!(appended.unit_ids[0][0], first.unit_ids[0][0]);
    let stored = store
        .get_document(&schema, "bank", "conversation")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        stored.original_text.as_deref(),
        Some(
            r#"[{"role": "user", "content": "First"}, {"role": "user", "content": "Second"}, {"role": "user", "content": "Third"}]"#
        )
    );
    let chunks = store
        .get_chunks_for_document(&schema, "bank", "conversation")
        .await
        .unwrap();
    assert_eq!(chunks.len(), 3);
    assert!(chunks.iter().all(|chunk| {
        serde_json::from_str::<Value>(&chunk.chunk_text)
            .unwrap()
            .as_array()
            .unwrap()
            .len()
            == 1
    }));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn fuzzy_entity_resolution_reads_context_for_unresolved_mentions() {
    let (engine, store, _, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    for (id, name) in [("first", "Acme Corporation"), ("second", "Acme Corp")] {
        engine
            .retain_batch(
                "bank",
                vec![item(json!({"content":"A meeting","document_id":id,
                    "entities":[{"text":name},{"text":"Ada"}],
                }))],
                RetainOptions::default(),
                &ctx,
            )
            .await
            .unwrap();
    }
    let entities = store
        .list_entities(&schema, "bank", None, Page::new(0, 10).unwrap())
        .await
        .unwrap()
        .items;
    assert_eq!(entities.len(), 2);
    assert!(entities.iter().all(|entity| entity.mention_count == 2));
    assert!(
        entities
            .iter()
            .any(|entity| entity.canonical_name == "Acme Corporation")
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn sparse_delta_commits_only_the_dirty_window() {
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":12,"retain_chunk_batch_size":2,
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let mut parts: Vec<_> = (0..40).map(|i| format!("Part {i:03}.")).collect();
    let input = |parts: &[String]| {
        item(json!({
            "document_id":"sparse","timestamp":"unset","content":parts.join("\n\n"),
        }))
    };
    let before = engine
        .retain_batch("bank", vec![input(&parts)], RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(before.unit_ids[0].len(), 40);
    let audit = schema.qualify("retain_write_audit");
    let function = schema.qualify("retain_count_writes");
    let documents = schema.qualify("documents");
    let chunks = schema.qualify("chunks");
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "CREATE TABLE {audit}(n int);
         CREATE FUNCTION {function}() RETURNS trigger LANGUAGE plpgsql AS
         $$ BEGIN INSERT INTO {audit} VALUES(CASE WHEN TG_TABLE_NAME='documents' THEN 1 ELSE 2 END); RETURN NEW; END $$;
         CREATE TRIGGER retain_count AFTER UPDATE ON {documents}
         FOR EACH ROW EXECUTE FUNCTION {function}();
         CREATE TRIGGER prune_count AFTER DELETE ON {chunks}
         FOR EACH STATEMENT EXECUTE FUNCTION {function}();"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    parts[39] = "Last 999.".into();
    let after = engine
        .retain_batch("bank", vec![input(&parts)], RetainOptions::default(), &ctx)
        .await
        .unwrap();
    let writes: i64 =
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {audit}")))
            .fetch_one(store.pool())
            .await
            .unwrap();
    assert_eq!(writes, 1);
    assert_eq!(&after.unit_ids[0][..39], &before.unit_ids[0][..39]);
    assert_ne!(after.unit_ids[0][39], before.unit_ids[0][39]);
    assert_eq!(embedder.count.load(Ordering::Relaxed), 41);
    parts.truncate(38);
    let truncated = engine
        .retain_batch("bank", vec![input(&parts)], RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(truncated.unit_ids[0], after.unit_ids[0][..38]);
    assert_eq!(
        store
            .get_chunks_for_document(&schema, "bank", "sparse")
            .await
            .unwrap()
            .len(),
        38
    );
    let prunes: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {audit} WHERE n=2"
    )))
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(prunes, 1);
    assert_eq!(embedder.count.load(Ordering::Relaxed), 41);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for the mock provider"]
async fn reprocess_uses_prior_date_in_prompt_normalization_and_storage() {
    let provider = MockServer::start().await;
    let requests = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST")).and(path("/v1/chat/completions"))
        .respond_with({
            let requests = requests.clone();
            move |request: &Request| {
                if requests.fetch_add(1, Ordering::Relaxed) > 0 {
                    let body: Value = serde_json::from_slice(&request.body).unwrap();
                    assert!(body["messages"].to_string().contains("2025-02-10T10:00:00+00:00"));
                }
                completion(r#"{"facts":[{"what":"Yesterday the build passed","fact_kind":"event","fact_type":"world"}]}"#, "stop")
            }
        }).mount(&provider).await;
    let (engine, store, _, ctx) = fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "default_timezone":"UTC",
    })).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let first = engine
        .retain_batch(
            "bank",
            vec![item(json!({
                "document_id":"old","content":"Yesterday the build passed",
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    // Simulate a much older default-dated retain without relying on wall clock sleeps.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET event_date='2025-02-10 10:00:00+00',mentioned_at='2025-02-10 10:00:00+00' WHERE id=$1",
        schema.qualify("memory_units"),
    ))).bind(first.unit_ids[0][0]).execute(store.pool()).await.unwrap();
    let reprocessed = engine
        .reprocess_document("bank", "old", &ctx)
        .await
        .unwrap();
    let rows = store
        .get_units(&schema, "bank", &reprocessed.unit_ids[0])
        .await
        .unwrap();
    assert_eq!(
        rows[0].event_date.unwrap().to_string(),
        "2025-02-10T10:00:00Z"
    );
    assert_eq!(
        rows[0].occurred_start.unwrap().to_string(),
        "2025-02-09T00:00:00Z"
    );
    assert_eq!(rows[0].mentioned_at, rows[0].event_date);
    assert_eq!(requests.load(Ordering::Relaxed), 2);
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET content_hash='old-chunker-hash' WHERE document_id='old'",
        schema.qualify("chunks"),
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let recut = engine
        .reprocess_document("bank", "old", &ctx)
        .await
        .unwrap();
    let recut_rows = store
        .get_units(&schema, "bank", &recut.unit_ids[0])
        .await
        .unwrap();
    assert_eq!(recut_rows[0].event_date, rows[0].event_date);
    assert_eq!(recut_rows[0].occurred_start, rows[0].occurred_start);
    assert_eq!(requests.load(Ordering::Relaxed), 3);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn append_honors_explicit_dates_and_preserves_default_tail_date() {
    let (engine, store, _, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    for (doc, timestamp, expected) in [
        ("default", Value::Null, Some("2025-01-01T00:00:00Z")),
        ("unset", json!("unset"), None),
        (
            "explicit",
            json!("2025-02-01T00:00:00Z"),
            Some("2025-02-01T00:00:00Z"),
        ),
    ] {
        engine
            .retain_batch(
                "bank",
                vec![item(json!({
                    "document_id":doc,"content":"First.","timestamp":"2025-01-01T00:00:00Z",
                }))],
                RetainOptions::default(),
                &ctx,
            )
            .await
            .unwrap();
        let appended = engine.retain_batch("bank", vec![item(json!({
            "document_id":doc,"content":"Second.","timestamp":timestamp,"update_mode":"append",
        }))], RetainOptions::default(), &ctx).await.unwrap();
        let rows = store
            .get_units(&schema, "bank", &appended.unit_ids[0])
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].event_date.map(|at| at.to_string()).as_deref(),
            expected
        );
        assert_eq!(rows[0].mentioned_at, rows[0].event_date);
    }
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn delta_accounting_counts_context_and_preserves_full_submission_sentinel() {
    let (engine, store, _, ctx) =
        fixture(json!({"retain_extraction_mode":"chunks","retain_chunk_size":12})).await;
    let context = "project planning notes for the engineering team";
    let input = |doc: &str, content: &str| {
        item(json!({
            "document_id":doc,"content":content,"context":context,"timestamp":"unset",
        }))
    };
    let first = engine
        .retain_batch(
            "bank",
            vec![input("billing", "First.\n\nSecond.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(first.processed_content_tokens, None);
    let delta = engine
        .retain_batch(
            "bank",
            vec![input("billing", "First.\n\nThird.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let encoding = HindsightConfig::default().tokenizer_encoding;
    let expected = encoding.count("Third.") + encoding.count(context);
    assert_eq!(
        delta.processed_content_tokens,
        Some(u64::try_from(expected).unwrap())
    );
    let noop = engine
        .retain_batch(
            "bank",
            vec![input("billing", "First.\n\nThird.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(noop.processed_content_tokens, Some(0));
    let mixed = engine
        .retain_batch(
            "bank",
            vec![
                input("billing", "First.\n\nFourth."),
                input("new", "Fresh."),
            ],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(mixed.processed_content_tokens, None);
    let full_replace = engine
        .retain_batch(
            "bank",
            vec![input("billing", "Completely different.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(full_replace.processed_content_tokens, None);
    let schema = Schema::from_context(&ctx).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET content_hash=NULL WHERE document_id='billing' AND chunk_index=0",
        schema.qualify("chunks"),
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let legacy = engine
        .retain_batch(
            "bank",
            vec![input("billing", "Completely different.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(legacy.processed_content_tokens, None);
    assert!(
        legacy.unit_ids[0]
            .iter()
            .all(|id| !full_replace.unit_ids[0].contains(id))
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn queued_ann_failure_keeps_facts_and_blocks_completion_until_repaired() {
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":12,"retain_chunk_batch_size":1,
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let ids = engine
        .submit_async_retain(
            "bank",
            vec![item(json!({
                "document_id":"repair","content":"First.\n\nSecond.","timestamp":"unset",
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let claimed = store
        .claim_batch(&schema, "worker", &["retain".into()], 1)
        .await
        .unwrap();
    assert_eq!(claimed[0].operation_id, ids[0]);
    let function = schema.qualify("retain_fail_ann");
    let links = schema.qualify("memory_links");
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "CREATE FUNCTION {function}() RETURNS trigger LANGUAGE plpgsql AS
         $$ BEGIN IF NEW.link_type='semantic' THEN RAISE EXCEPTION 'synthetic ANN failure'; END IF; RETURN NEW; END $$;
         CREATE TRIGGER retain_fail_ann BEFORE INSERT ON {links} FOR EACH ROW EXECUTE FUNCTION {function}();"
    ))).execute(store.pool()).await.unwrap();
    assert!(matches!(
        engine.run_queued_retain("bank", &claimed[0], &ctx).await,
        Err(Error::Db(_))
    ));
    assert_eq!(embedder.count.load(Ordering::Relaxed), 2);
    let pending = store
        .get_operation(&schema, "bank", ids[0])
        .await
        .unwrap()
        .unwrap();
    assert!(
        pending.result_metadata["retain_ann_pending"]
            .get("repair")
            .is_some()
    );
    assert_eq!(
        pending.result_metadata["facts_committed_document_ids"],
        json!(["repair"])
    );
    assert!(
        !store
            .complete_operation(&schema, "bank", ids[0], "worker", serde_json::Map::new())
            .await
            .unwrap()
    );
    let blocked = store
        .get_operation(&schema, "bank", ids[0])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(blocked.status, OperationStatus::Processing);
    assert_eq!(blocked.result_metadata, pending.result_metadata);
    assert!(
        store
            .retry_operation(&schema, "bank", ids[0], "worker", jiff::Timestamp::now())
            .await
            .unwrap()
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP TRIGGER retain_fail_ann ON {links}"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let claimed = store
        .claim_batch(&schema, "worker", &["retain".into()], 1)
        .await
        .unwrap();
    assert_eq!(
        pending.result_metadata["retain_ann_pending"]["repair"]["minimum"],
        json!(0.7)
    );
    let mut replay = claimed[0].clone();
    replay.task_payload.as_mut().unwrap()["contents"][0]["event_date"] =
        json!("invalid former timestamp");
    let result = engine
        .run_queued_retain("bank", &replay, &ctx)
        .await
        .unwrap();
    assert_eq!(result.processed_content_tokens, Some(0));
    assert_eq!(embedder.count.load(Ordering::Relaxed), 2);
    assert_eq!(
        json!(result.unit_ids),
        pending.result_metadata["retain_unit_ids"]["repair"]
    );
    assert_repaired_operation_completed(&store, &schema, ids[0]).await;
    clean(&store, &ctx).await;
}

async fn assert_repaired_operation_completed(store: &PgStore, schema: &Schema<'_>, id: Uuid) {
    assert!(
        store
            .complete_operation(schema, "bank", id, "worker", serde_json::Map::new())
            .await
            .unwrap()
    );
    assert_eq!(
        store
            .get_operation(schema, "bank", id)
            .await
            .unwrap()
            .unwrap()
            .status,
        OperationStatus::Completed
    );
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for the mock provider"]
async fn extraction_budget_rejects_large_raw_response_before_embedding() {
    let provider = MockServer::start().await;
    let response = json!({"facts":[{"what":"x".repeat(600_000),"fact_type":"world"}]}).to_string();
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(completion(&response, "stop"))
        .mount(&provider)
        .await;
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "retain_memory_budget_mb":1,
    })).await;
    let result = engine
        .retain_batch(
            "bank",
            vec![item(
                json!({"document_id":"huge","content":"Short source."}),
            )],
            RetainOptions::default(),
            &ctx,
        )
        .await;
    assert!(
        matches!(result,Err(Error::BadRequest(message)) if message.contains("RETAIN_MEMORY_BUDGET_MB"))
    );
    assert_eq!(embedder.count.load(Ordering::Relaxed), 0);
    let schema = Schema::from_context(&ctx).unwrap();
    assert!(
        store
            .get_document(&schema, "bank", "huge")
            .await
            .unwrap()
            .is_none()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for the mock provider"]
async fn large_response_normalization_preserves_facts_and_causal_order() {
    let provider = MockServer::start().await;
    let response = json!({
        "facts": [
            {"what":"Compiler builds the program.","fact_type":"world","entities":["Compiler"],"unused":"x".repeat(300_000)},
            {"what":"Program runs.","fact_type":"world","entities":["Program"],"causal_relations":[{"target_index":0,"relation_type":"caused_by"}]}
        ]
    }).to_string();
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(completion(&response, "stop"))
        .expect(1)
        .mount(&provider)
        .await;
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "retain_memory_budget_mb":8,
    })).await;
    let result = engine
        .retain_batch(
            "bank",
            vec![item(json!({
                "document_id":"worker","content":"Compiler builds the program, which runs."
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(result.unit_ids[0].len(), 2);
    assert_eq!(embedder.count.load(Ordering::Relaxed), 2);
    let schema = Schema::from_context(&ctx).unwrap();
    let facts = store
        .get_units(&schema, "bank", &result.unit_ids[0])
        .await
        .unwrap();
    assert_eq!(
        facts
            .iter()
            .map(|fact| fact.text.as_str())
            .collect::<Vec<_>>(),
        ["Compiler builds the program.", "Program runs."]
    );
    assert_eq!(
        facts.iter().map(|fact| fact.id).collect::<Vec<_>>(),
        result.unit_ids[0]
    );
    let stats = store.bank_stats(&schema, "bank").await.unwrap();
    assert_eq!(stats.links_by_type["caused_by"], 1);
    assert_eq!(stats.links_by_type["causes"], 1);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for the mock provider"]
async fn verbatim_length_retry_merges_reserved_extractions_into_one_fact() {
    let provider = MockServer::start().await;
    let requests = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with({
            let requests = requests.clone();
            move |_: &Request| match requests.fetch_add(1, Ordering::Relaxed) {
                0 => completion(r#"{"facts":[]}"#, "length"),
                1 => completion(
                    r#"{"facts":[{"entities":["Ada"],"fact_type":"world"}]}"#,
                    "stop",
                ),
                _ => completion(
                    r#"{"facts":[{"entities":["Grace"],"fact_type":"world"}]}"#,
                    "stop",
                ),
            }
        })
        .mount(&provider)
        .await;
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "retain_extraction_mode":"verbatim","retain_chunk_size":3000,"retain_memory_budget_mb":1,
    })).await;
    let text = "A complete sentence about a retained event. "
        .repeat(30)
        .trim_end()
        .to_owned();
    let result = engine
        .retain_batch(
            "bank",
            vec![item(json!({
                "document_id":"verbatim","content":text,"timestamp":"unset",
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let schema = Schema::from_context(&ctx).unwrap();
    let rows = store
        .get_units(&schema, "bank", &result.unit_ids[0])
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].text, text);
    assert_eq!(requests.load(Ordering::Relaxed), 3);
    assert_eq!(embedder.count.load(Ordering::Relaxed), 1);
    let entities = store
        .list_entities(&schema, "bank", None, Page::default())
        .await
        .unwrap()
        .items;
    assert_eq!(entities.len(), 2);
    assert!(entities.iter().any(|entity| entity.canonical_name == "Ada"));
    assert!(
        entities
            .iter()
            .any(|entity| entity.canonical_name == "Grace")
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn concurrent_fact_deletion_invalidates_the_delta_snapshot() {
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":18,
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let input = |text: &str| item(json!({"document_id":"race","content":text,"timestamp":"unset"}));
    let before = engine
        .retain_batch(
            "bank",
            vec![input("First section.\n\nSecond section.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let deleted = before.unit_ids[0][0];
    embedder.pause_delta.store(true, Ordering::Relaxed);
    let (result, ()) = tokio::join!(
        engine.retain_batch(
            "bank",
            vec![input("First section.\n\nReplacement.")],
            RetainOptions::default(),
            &ctx
        ),
        async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                embedder.entered_delta.notified(),
            )
            .await
            .unwrap();
            assert_eq!(
                store
                    .delete_units(&schema, "bank", &[deleted])
                    .await
                    .unwrap()
                    .deleted,
                vec![deleted]
            );
            embedder.resume_delta.notify_one();
        }
    );
    let result = result.unwrap();
    assert_eq!(result.unit_ids[0].len(), 1);
    assert!(!result.unit_ids[0].contains(&deleted));
    let actual = store
        .get_units(&schema, "bank", &result.unit_ids[0])
        .await
        .unwrap();
    assert_eq!(actual.len(), 1);
    assert!(actual[0].text.contains("Replacement"));
    assert_eq!(
        store.get_units(&schema, "bank", &[deleted]).await.unwrap(),
        [] as [hs_core::types::MemoryUnit; 0]
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn validate_all_groups_before_synchronous_or_queued_writes() {
    let (engine, store, embedder, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let invalid = || {
        vec![
            item(json!({"document_id":"valid","content":"Valid first source."})),
            item(json!({"document_id":"mixed","content":"Replace.","update_mode":"replace"})),
            item(json!({"document_id":"mixed","content":"Append.","update_mode":"append"})),
        ]
    };
    assert!(matches!(
        engine
            .retain_batch("bank", invalid(), RetainOptions::default(), &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    assert!(matches!(
        engine
            .submit_async_retain("bank", invalid(), RetainOptions::default(), &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    assert!(matches!(
        engine
            .submit_async_retain(
                "bank",
                vec![item(json!({
                    "document_id":"bad-date","content":"source","timestamp":"invalid",
                }))],
                RetainOptions::default(),
                &ctx
            )
            .await,
        Err(Error::BadRequest(_))
    ));
    assert_eq!(embedder.count.load(Ordering::Relaxed), 0);
    assert!(store.get_bank(&schema, "bank").await.unwrap().is_none());
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn stale_queued_retain_cannot_recreate_or_write_to_replaced_bank() {
    let (engine, store, embedder, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let ids = engine
        .submit_async_retain(
            "bank",
            vec![item(json!({
                "content":"Stale queued source.","document_id":"stale",
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let claims = store
        .claim_batch(&schema, "worker", &["retain".into()], 1)
        .await
        .unwrap();
    assert_eq!(claims[0].operation_id, ids[0]);
    let original = store
        .get_bank(&schema, "bank")
        .await
        .unwrap()
        .unwrap()
        .internal_id;
    store.delete_bank(&schema, "bank").await.unwrap();
    assert!(matches!(
        engine.run_queued_retain("bank", &claims[0], &ctx).await,
        Err(Error::NotFound(_))
    ));
    assert!(store.get_bank(&schema, "bank").await.unwrap().is_none());
    let replacement = store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap()
        .0
        .internal_id;
    assert_ne!(original, replacement);
    assert!(matches!(
        engine.run_queued_retain("bank", &claims[0], &ctx).await,
        Err(Error::NotFound(_))
    ));
    assert!(
        store
            .get_document(&schema, "bank", "stale")
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(embedder.count.load(Ordering::Relaxed), 0);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for the mock provider"]
async fn unordered_extraction_preserves_source_order_and_temporal_offsets() {
    let provider = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(|request: &Request| {
            let request: Value = serde_json::from_slice(&request.body).unwrap();
            let messages = request["messages"].to_string();
            let index = (1..=6)
                .find(|i| messages.contains(&format!("Chunk: {i}/6")))
                .unwrap();
            let response = completion(
                &json!({"facts":[{"what":format!("Fact {index}"),"fact_type":"world"}]})
                    .to_string(),
                "stop",
            );
            if index == 1 {
                response.set_delay(std::time::Duration::from_millis(150))
            } else {
                response
            }
        })
        .mount(&provider)
        .await;
    let (engine,store,_,ctx)=fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "retain_chunk_size":12,"retain_chunk_batch_size":6,"retain_llm_max_concurrent":2,
    })).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let source = (0..6)
        .map(|i| format!("Part {i:03}."))
        .collect::<Vec<_>>()
        .join("\n\n");
    let result = engine
        .retain_batch(
            "bank",
            vec![item(json!({
                "content":source,"document_id":"ordered","timestamp":"2025-01-01T00:00:00Z",
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let rows = store
        .get_units(&schema, "bank", &result.unit_ids[0])
        .await
        .unwrap();
    assert_eq!(rows.len(), 6);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.text, format!("Fact {}", index + 1));
        assert_eq!(
            row.mentioned_at.unwrap().as_millisecond() - row.event_date.unwrap().as_millisecond(),
            i64::try_from(index).unwrap() * 10
        );
    }
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn directional_temporal_top_k_matches_range_sort_with_ties_and_exclusions() {
    let (_, store, _, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let at: jiff::Timestamp = "2025-01-01T12:00:00Z".parse().unwrap();
    let units: Vec<_> = (0..180)
        .map(|index| {
            let date = at
                .checked_add(jiff::SignedDuration::from_secs(
                    i64::from(index / 6 - 15) * 120,
                ))
                .unwrap();
            let mut unit = NewUnit::new(
                format!("Fact {index}"),
                if index % 2 == 0 {
                    FactType::World
                } else {
                    FactType::Experience
                },
            );
            match index % 3 {
                0 => {
                    unit.occurred_start = Some(date);
                    unit.mentioned_at = Some(at);
                    unit.event_date = Some(at);
                }
                1 => {
                    unit.mentioned_at = Some(date);
                    unit.event_date = Some(at);
                }
                _ => unit.event_date = Some(date),
            }
            unit
        })
        .collect();
    let ids = store
        .with_bank_commit(&schema, "bank", async |tx| {
            store.insert_facts_batch(tx, &schema, "bank", &units).await
        })
        .await
        .unwrap();
    let excluded = &ids[..20];
    let vector = Vector::from(vec![1.0, 0.0, 0.0]);
    let probes: Vec<_> = (0..205)
        .map(|index| RetainProbe {
            embedding: &vector,
            at: matches!(index, 0 | 99 | 101).then_some(at),
            fact_type: if index == 99 {
                FactType::Experience
            } else {
                FactType::World
            },
        })
        .collect();
    let actual = store
        .retain_temporal_neighbors(&schema, "bank", &probes, excluded)
        .await
        .unwrap();
    let mut expected = Vec::new();
    for index in [0, 99, 101] {
        let rows:Vec<(Uuid,f64)>=sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT id,greatest(0.3,1-abs(extract(epoch FROM (coalesce(occurred_start,mentioned_at,event_date)-$3)))/86400)::float8
             FROM {} WHERE bank_id=$1 AND fact_type=$2 AND NOT(id=ANY($4))
             AND coalesce(occurred_start,mentioned_at,event_date) BETWEEN $3-interval '24 hours' AND $3+interval '24 hours'
             ORDER BY abs(extract(epoch FROM (coalesce(occurred_start,mentioned_at,event_date)-$3))),id LIMIT 20",
            schema.qualify("memory_units"),
        ))).bind("bank").bind(probes[index].fact_type.as_str()).bind(hs_store::to_pg_time(at).unwrap()).bind(excluded)
            .fetch_all(store.pool()).await.unwrap();
        expected.extend(rows.into_iter().map(|(id, weight)| (index, id, weight)));
    }
    assert_eq!(actual.len(), expected.len());
    for (actual, (index, id, weight)) in actual.iter().zip(expected) {
        assert_eq!((actual.index, actual.other), (index, id));
        assert!((actual.weight - weight).abs() < 1e-12);
    }
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn queued_operation_removed_during_extraction_rolls_back_fact_writes() {
    for batch in [1, 100] {
        Box::pin(assert_removed_operation_rolls_back(batch)).await;
    }
}

async fn assert_removed_operation_rolls_back(batch: i64) {
    let (engine, store, embedder, ctx) = fixture(json!({
        "retain_extraction_mode":"chunks","retain_chunk_size":18,"retain_chunk_batch_size":batch,
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let ids = engine
        .submit_async_retain(
            "bank",
            vec![item(json!({
                "content":"Replacement.\n\nSecond section.","document_id":"cancelled",
            }))],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let claims = store
        .claim_batch(&schema, "worker", &["retain".into()], 1)
        .await
        .unwrap();
    embedder.pause_delta.store(true, Ordering::Relaxed);
    let (result, ()) = tokio::join!(engine.run_queued_retain("bank", &claims[0], &ctx), async {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            embedder.entered_delta.notified(),
        )
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE operation_id=$1",
            schema.qualify("async_operations")
        )))
        .bind(ids[0])
        .execute(store.pool())
        .await
        .unwrap();
        embedder.resume_delta.notify_one();
    });
    assert!(matches!(result, Err(Error::NotFound(_))));
    assert!(
        store
            .retain_progress(&schema, "bank", ids[0])
            .await
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        store
            .complete_retain_ann(&schema, "bank", ids[0], "cancelled")
            .await,
        Err(Error::NotFound(_))
    ));
    assert!(
        store
            .get_document(&schema, "bank", "cancelled")
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(
        store
            .retained_units(&schema, "bank", "cancelled")
            .await
            .unwrap()
            .len(),
        0
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn queued_retain_restores_authorization_and_user_origin() {
    use hs_core::types::{TagGroup, TagResolution, TagsMatch};
    use hs_engine::ext::{BankAccess, ExtensionSet, OperationValidator};

    struct RetainPolicy(AtomicBool);
    #[async_trait::async_trait]
    impl OperationValidator for RetainPolicy {
        async fn resolve_scopes(
            &self,
            _: BankAccess<'_>,
        ) -> Result<(Option<Vec<TagGroup>>, Option<Vec<String>>)> {
            Ok((
                Some(vec![TagGroup::Leaf {
                    tags: vec!["allowed".into()],
                    r#match: TagsMatch::AllStrict,
                    resolve: TagResolution::Exact,
                }]),
                Some(vec!["allowed".into()]),
            ))
        }
        async fn on_retain_complete(
            &self,
            access: BankAccess<'_>,
            _: &hs_engine::retain::RetainOutcome,
        ) -> Result<()> {
            self.0.store(
                access.ctx.internal
                    && access.ctx.user_initiated
                    && access.ctx.api_key_id.as_deref() == Some("caller-key"),
                Ordering::SeqCst,
            );
            Ok(())
        }
    }
    let (_, store, embedder, ctx) = fixture(json!({"retain_extraction_mode":"chunks"})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let config: HindsightConfig = serde_json::from_value(
        json!({"llm":{"provider":"none"},"retain_extraction_mode":"chunks"}),
    )
    .unwrap();
    let policy = Arc::new(RetainPolicy(AtomicBool::new(false)));
    let engine = MemoryEngine::with_extensions(
        store.clone(),
        Arc::new(config),
        embedder,
        ExtensionSet {
            validator: Some(policy.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let caller = ctx.derive(|ctx| ctx.api_key_id = Some("caller-key".into()));
    let ids = engine
        .submit_async_retain(
            "bank",
            vec![item(
                json!({"content":"allowed text","document_id":"doc","tags":["allowed"]}),
            )],
            RetainOptions::default(),
            &caller,
        )
        .await
        .unwrap();
    let operation = store
        .claim_batch(&schema, "worker", &["retain".into()], 1)
        .await
        .unwrap()
        .remove(0);
    assert_eq!(operation.operation_id, ids[0]);
    let mut tampered = operation.clone();
    tampered.task_payload.as_mut().unwrap()["contents"][0]["tags"] = json!(["denied"]);
    // The direct executor must also restore the durable restriction.
    assert!(matches!(
        engine.run_queued_retain("bank", &tampered, &ctx).await,
        Err(Error::Forbidden(_))
    ));
    assert_eq!(
        engine
            .run_queued_retain("bank", &operation, &ctx)
            .await
            .unwrap()
            .unit_ids[0]
            .len(),
        1
    );
    engine.drain_extensions().await;
    assert!(policy.0.load(Ordering::SeqCst));
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn async_retain_checks_effective_scopes_before_queueing_and_returns_original_receipt() {
    let (engine, store, _, ctx) = fixture(
        json!({"retain_extraction_mode":"chunks","default_observation_scopes":[["denied"]]}),
    )
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    let scoped = ctx.derive(|ctx| ctx.write_tag_scope = Some(vec!["allowed".into()].into()));
    let denied = item(json!({"content":"text","tags":["allowed"]}));
    assert!(matches!(
        engine
            .submit_async_retain("bank", vec![denied], RetainOptions::default(), &scoped)
            .await,
        Err(Error::Forbidden(_))
    ));
    assert!(
        store
            .get_bank_identity(&schema, "bank")
            .await
            .unwrap()
            .is_none()
    );
    let parent = Uuid::new_v4();
    let opts = RetainOptions {
        operation_id: Some(parent),
        ..Default::default()
    };
    let first = item(
        json!({"content":"first","document_id":"doc-a","tags":["allowed"],"observation_scopes":"shared"}),
    );
    let second = item(
        json!({"content":"second","document_id":"doc-b","tags":["allowed"],"observation_scopes":"shared"}),
    );
    assert_eq!(
        engine
            .submit_batch_retain_receipt("bank", vec![first.clone(), second], opts.clone(), &scoped)
            .await
            .unwrap(),
        (parent, Some(2))
    );
    assert_eq!(
        engine
            .submit_batch_retain_receipt("bank", vec![first], opts, &scoped)
            .await
            .unwrap(),
        (parent, Some(2))
    );
    assert_eq!(
        store
            .get_operation(&schema, "bank", parent)
            .await
            .unwrap()
            .unwrap()
            .result_metadata["items_count"],
        2
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn doc17_concurrent_identical_streaming_retains_converge_beyond_four_windows() {
    let provider = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            completion(
                r#"{"facts":[{"what":"One fact per retained chunk","fact_type":"world"}]}"#,
                "stop",
            )
            .set_delay(std::time::Duration::from_millis(15)),
        )
        .mount(&provider)
        .await;
    let (engine,store,_,ctx)=fixture(json!({
        "retain_llm":{"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"},
        "retain_chunk_size":40,"retain_chunk_batch_size":2,"retain_llm_max_concurrent":2,
        "enable_auto_consolidation":false,
    })).await;
    let schema = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let text = (0..60)
        .map(|i| format!("Marker{i:03} names one individual fact."))
        .collect::<Vec<_>>()
        .join("\n\n");
    let input = || item(json!({"document_id":"same","content":text}));
    let (first, second) = tokio::join!(
        engine.retain_batch("bank", vec![input()], RetainOptions::default(), &ctx),
        engine.retain_batch("bank", vec![input()], RetainOptions::default(), &ctx)
    );
    let first = first.unwrap();
    let second = second.unwrap();
    let chunks = store
        .get_chunks_for_document(&schema, "bank", "same")
        .await
        .unwrap();
    assert!(chunks.len() > 8);
    let units = store
        .list_units(
            &schema,
            "bank",
            &UnitListQuery {
                page: Page::new(0, 500).unwrap(),
                ..Default::default()
            },
        )
        .await
        .unwrap()
        .items;
    assert_eq!(units.len(), chunks.len());
    let linked: std::collections::BTreeSet<_> = units
        .iter()
        .map(|unit| unit.chunk_id.as_deref().unwrap())
        .collect();
    assert_eq!(
        linked,
        chunks.iter().map(|chunk| chunk.chunk_id.as_str()).collect()
    );
    let expected: std::collections::BTreeSet<_> = units.iter().map(|unit| unit.id).collect();
    assert_eq!(
        first
            .unit_ids
            .into_iter()
            .flatten()
            .collect::<std::collections::BTreeSet<_>>(),
        expected
    );
    assert_eq!(
        second
            .unit_ids
            .into_iter()
            .flatten()
            .collect::<std::collections::BTreeSet<_>>(),
        expected
    );
    clean(&store, &ctx).await;
}
