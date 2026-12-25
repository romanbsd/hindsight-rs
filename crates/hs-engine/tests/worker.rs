//! Live worker and operation lifecycle contracts (PostgreSQL 18 + loopback).
use hmac::{Hmac, KeyInit, Mac};
use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{OperationStatus, Webhook},
};
use hs_engine::{
    MemoryEngine,
    retain::{RetainItem, RetainOptions},
    worker::Worker,
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{BankDefaults, NewOperation, OperationOutcome, Page, PgStore, Schema};
use serde_json::{Map, json};
use sha2::Sha256;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path},
};

#[derive(Default)]
struct EmbedFixture {
    pause: AtomicBool,
    entered: tokio::sync::Notify,
    fail: AtomicBool,
}
#[async_trait::async_trait]
impl Embedder for EmbedFixture {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.pause.swap(false, Ordering::Relaxed) {
            self.entered.notify_one();
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        if self.fail.swap(false, Ordering::Relaxed) {
            return Err(Error::Upstream(
                "fixture transient embedding failure".into(),
            ));
        }
        Ok(vec![vec![1., 0.1, 0.]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
        Ok(vec![1., 0.1, 0.])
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
    mut settings: serde_json::Value,
) -> (
    Arc<MemoryEngine>,
    Arc<PgStore>,
    Arc<EmbedFixture>,
    RequestContext,
) {
    if settings.get("llm").is_none() {
        settings["llm"] = json!({"provider":"none"});
        settings["retain_extraction_mode"] = json!("chunks");
    }
    settings["enable_observations"] = json!(false);
    settings["worker_poll_interval_ms"] = json!(5000);
    if settings.get("worker_slot_reservations").is_none() {
        settings["worker_slot_reservations"] = json!({});
    }
    if settings.get("worker_max_slots").is_none() {
        settings["worker_max_slots"] = json!(3);
    }
    settings["worker_id"] = json!(format!("test-{}", Uuid::new_v4()));
    if settings.get("maintenance_start_jitter_seconds").is_none() {
        settings["maintenance_start_jitter_seconds"] = json!(60);
    }
    settings["worker_shutdown_drain_seconds"] = json!(0.05);
    let mut config: HindsightConfig = serde_json::from_value(settings).unwrap();
    config.database_url = Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap());
    config.db_pool_min_size = 0;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let name = format!("hs_worker_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    store.ensure_embedding_dimension(&schema, 3).await.unwrap();
    let embed = Arc::new(EmbedFixture::default());
    let engine =
        Arc::new(MemoryEngine::new(store.clone(), Arc::new(config), embed.clone()).unwrap());
    let ctx = RequestContext {
        schema: Some(name),
        ..Default::default()
    };
    (engine, store, embed, ctx)
}
fn item(id: &str, text: &str) -> RetainItem {
    serde_json::from_value(json!({"document_id":id,"content":text})).unwrap()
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
async fn wait_status(store: &PgStore, s: &Schema<'_>, id: Uuid, status: OperationStatus) {
    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let row = store.get_operation(s, "bank", id).await.unwrap().unwrap();
            if row.status == status {
                break;
            }
            assert!(
                !matches!(
                    row.status,
                    OperationStatus::Failed | OperationStatus::Cancelled
                ),
                "Unexpected terminal status: {:?}: {:?}",
                row.status,
                row.error_message
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 and loopback"]
#[allow(clippy::too_many_lines)] // End-to-end parent, job and signature assertions.
async fn worker_batch_retain_global_and_bank_webhooks() {
    let receiver = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/hook"))
        .respond_with(ResponseTemplate::new(200).set_body_string("private response"))
        .expect(4)
        .mount(&receiver)
        .await;
    let url = format!("{}/hook", receiver.uri());
    let (engine,store,_,ctx)=fixture(json!({"webhook_url":url,"webhook_secret":"global-key","webhook_event_types":["retain.completed"],"webhook_allowed_hosts":["127.0.0.1"]})).await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let now = jiff::Timestamp::now();
    let id = Uuid::new_v4();
    store
        .upsert_webhook(
            &s,
            &Webhook {
                id,
                bank_id: Some("bank".into()),
                url: url.clone(),
                secret: Some("bank-key".into()),
                event_types: vec!["retain.completed".into()],
                enabled: true,
                created_at: now,
                updated_at: now,
                http_config: serde_json::from_value(
                    json!({"headers":{"X-Hindsight-Event":"spoof"}}),
                )
                .unwrap(),
            },
        )
        .await
        .unwrap();
    let parent = engine
        .submit_batch_retain(
            "bank",
            vec![item("doc1", "Alpha memory."), item("doc2", "Beta memory.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let worker = Worker::new(engine.clone())
        .unwrap()
        .with_schemas(vec![s.as_str().to_owned()])
        .unwrap();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &s, parent, OperationStatus::Completed).await;
        let children = store
            .operation_children(&s, "bank", parent, Page::default())
            .await
            .unwrap()
            .items;
        assert_eq!(children.len(), 2);
        let views = engine
            .operation_children("bank", parent, Page::default(), &ctx)
            .await
            .unwrap()
            .items;
        assert_eq!(
            views
                .iter()
                .map(|child| child.operation_id)
                .collect::<Vec<_>>(),
            children
                .iter()
                .map(|child| child.operation_id)
                .collect::<Vec<_>>()
        );
        for (position, child) in views.iter().enumerate() {
            assert_eq!(
                child.result_metadata["sub_batch_index"],
                serde_json::json!(position)
            );
            assert!(
                serde_json::to_value(child)
                    .unwrap()
                    .get("task_payload")
                    .is_none()
            );
        }
        assert_eq!(
            engine
                .get_operation("bank", parent, &ctx)
                .await
                .unwrap()
                .unwrap()
                .status,
            OperationStatus::Completed
        );

        assert!(
            children
                .iter()
                .all(|child| child.status == OperationStatus::Completed
                    && child.result_metadata.contains_key("parent_operation_id")
                    && child.result_metadata.contains_key("facts_committed"))
        );
        tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let deliveries = store
                    .list_operations_filtered(
                        &s,
                        "bank",
                        Some(OperationStatus::Completed),
                        Some("webhook_delivery"),
                        Page::default(),
                    )
                    .await
                    .unwrap()
                    .items;
                if deliveries.len() == 4 {
                    let views = engine
                        .list_operations(
                            "bank",
                            Some(OperationStatus::Completed),
                            Some("webhook_delivery"),
                            Page::default(),
                            &ctx,
                        )
                        .await
                        .unwrap()
                        .items;
                    assert_eq!(views.len(), deliveries.len());
                    assert!(
                        views
                            .iter()
                            .all(|view| view.result_metadata.get("last_response_body").is_none())
                    );
                    assert_eq!(
                        views
                            .iter()
                            .map(|view| view.operation_id)
                            .collect::<Vec<_>>(),
                        deliveries
                            .iter()
                            .map(|row| row.operation_id)
                            .collect::<Vec<_>>()
                    );
                    for row in deliveries {
                        assert_eq!(row.result_metadata["last_status_code"], 200);
                        assert!(
                            row.result_metadata
                                .get("last_response_body")
                                .is_none_or(serde_json::Value::is_null)
                        );
                        let payload = row.task_payload.unwrap();
                        assert!(payload.get("secret").is_none());
                        assert!(payload.get("url").is_none());
                    }
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .unwrap();
        stop.cancel();
    });
    run.unwrap();
    receiver.verify().await;
    let mut identities = std::collections::HashMap::new();
    for request in receiver.received_requests().await.unwrap() {
        assert_eq!(
            request.headers["x-hindsight-event"].to_str().unwrap(),
            "retain.completed"
        );
        let event = request.headers["x-hindsight-event-id"].to_str().unwrap();
        *identities.entry(event.to_owned()).or_insert(0) += 1;
        let signature = request.headers["x-hub-signature-256"].to_str().unwrap();
        assert!(["bank-key", "global-key"].iter().any(|secret| {
            let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
            mac.update(&request.body);
            signature == format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
        }));
        let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["event_id"], event);
        assert_eq!(body["event"], "retain.completed");
        assert!(body["data"]["document_id"].is_string());
    }
    assert_eq!(identities.len(), 2);
    assert!(identities.values().all(|count| *count == 2));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
#[allow(clippy::too_many_lines)] // The same-worker fence, drain and retry are one lifecycle.
async fn claim_fencing_retry_parent_and_shutdown_release() {
    let (engine, store, embed, ctx) = fixture(json!({"worker_task_retry_backoff_seconds":0})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let id = engine
        .submit_async_retain(
            "bank",
            vec![item("doc", "Worker shutdown memory.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap()[0];
    let old = store
        .claim_batch(&s, "same", &["retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(old.operation_id, id);
    assert_eq!(
        store
            .reclaim_worker_claims(&s, "same", None, None)
            .await
            .unwrap(),
        1
    );
    let current = store
        .claim_batch(&s, "same", &["retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert!(
        !store
            .finish_owned_claim(
                &s,
                &old.bank_id,
                &hs_core::WorkerClaim::from_operation(&old).unwrap(),
                OperationOutcome::Completed(Map::default()),
                Map::default()
            )
            .await
            .unwrap()
    );
    assert!(
        store
            .worker_claim_is_live(
                &s,
                &current.bank_id,
                &hs_core::WorkerClaim::from_operation(&current).unwrap()
            )
            .await
            .unwrap()
    );
    let old_stamp = old.claimed_at.unwrap();
    let current_stamp = current.claimed_at.unwrap();
    assert_ne!(old_stamp, current_stamp);
    let mut incomplete = old.clone();
    incomplete.claimed_at = None;
    assert!(hs_core::WorkerClaim::from_operation(&incomplete).is_none());
    incomplete.claimed_at = old.claimed_at;
    incomplete.worker_id = None;
    assert!(hs_core::WorkerClaim::from_operation(&incomplete).is_none());

    let previous = hs_core::WorkerClaim::from_operation(&old).unwrap().stamp();
    let active = hs_core::WorkerClaim::from_operation(&current)
        .unwrap()
        .stamp();
    assert_eq!(
        store
            .invalid_claims(&s, "same", &[previous, active])
            .await
            .unwrap(),
        vec![previous]
    );
    assert_eq!(
        store
            .invalid_claims(&s, "different", &[active])
            .await
            .unwrap(),
        vec![active]
    );
    assert_eq!(store.invalid_claims(&s, "same", &[]).await.unwrap(), []);

    assert_eq!(
        store
            .reclaim_worker_claims(&s, "same", None, None)
            .await
            .unwrap(),
        1
    );
    embed.pause.store(true, Ordering::Relaxed);
    let worker = Worker::new(engine.clone())
        .unwrap()
        .with_schemas(vec![s.as_str().to_owned()])
        .unwrap();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        tokio::time::timeout(Duration::from_secs(10), embed.entered.notified())
            .await
            .unwrap();
        stop.cancel();
    });
    run.unwrap();
    let row = store.get_operation(&s, "bank", id).await.unwrap().unwrap();
    assert_eq!(row.status, OperationStatus::Pending);
    assert_eq!(row.retry_count, 0);
    assert!(row.worker_id.is_none());
    // The cancelled request may have populated the embedding cache. Complete it
    // first, then use fresh text to exercise a genuine transient provider failure.
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &s, id, OperationStatus::Completed).await;
        stop.cancel();
    });
    run.unwrap();
    let retry_id = engine
        .submit_async_retain(
            "bank",
            vec![item("retry", "A distinct embedding retry fixture.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap()[0];
    embed.fail.store(true, Ordering::Relaxed);
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &s, retry_id, OperationStatus::Completed).await;
        stop.cancel();
    });
    run.unwrap();
    let row = store
        .get_operation(&s, "bank", retry_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(row.retry_count, 1);
    assert!(row.result_metadata.contains_key("last_retry_error"));
    clean(&store, &ctx).await;
}

/// D-117: queued memories outlive a model outage of any length.
#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 and loopback"]
async fn retain_waits_for_an_unreachable_model_without_spending_retries() {
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = closed.local_addr().unwrap();
    drop(closed);
    let (engine, store, _, ctx) = fixture(json!({
        "worker_max_retries":0,
        "llm":{"provider":"openai","model":"fixture","api_key":"fixture",
            "base_url":format!("http://{address}/v1")},
    }))
    .await;
    let s = Schema::from_context(&ctx).unwrap();
    let id = engine
        .submit_async_retain(
            "bank",
            vec![item("outage", "Alice installed the package.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap()[0];
    let worker = Worker::new(engine)
        .unwrap()
        .with_schemas(vec![s.as_str().to_owned()])
        .unwrap();
    for defers in 1..=2 {
        let stop = CancellationToken::new();
        let (run, row) = tokio::join!(worker.run(stop.clone()), async {
            let row = tokio::time::timeout(Duration::from_secs(20), async {
                loop {
                    let row = store.get_operation(&s, "bank", id).await.unwrap().unwrap();
                    assert_ne!(row.status, OperationStatus::Failed);
                    if row.next_retry_at.is_some() && row.status == OperationStatus::Pending {
                        break row;
                    }
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            })
            .await
            .unwrap();
            stop.cancel();
            row
        });
        run.unwrap();
        assert_eq!(row.retry_count, 0);
        assert_eq!(row.result_metadata["provider_outage_defers"], defers);
        assert!(row.task_payload.is_some());
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET next_retry_at=NULL WHERE operation_id=$1",
            s.qualify("async_operations")
        )))
        .bind(id)
        .execute(store.pool())
        .await
        .unwrap();
    }

    let model = MockServer::builder()
        .listener(std::net::TcpListener::bind(address).unwrap())
        .start()
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id":"fixture","object":"chat.completion","created":1,"model":"fixture",
            "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant",
                "content":r#"{"facts":[{"what":"Alice installed the package.","fact_kind":"event","fact_type":"world"}]}"#}}],
            "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
        })))
        .mount(&model)
        .await;
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &s, id, OperationStatus::Completed).await;
        stop.cancel();
    });
    run.unwrap();
    let units: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {} WHERE bank_id='bank'",
        s.qualify("memory_units")
    )))
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(units, 1);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 and loopback"]
async fn webhook_guard_rejects_loopback() {
    let receiver = MockServer::start().await;
    let url = format!("{}/blocked", receiver.uri());
    let (engine, store, _, ctx) = fixture(json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let blocked = Uuid::new_v4();
    store.insert_operation(&s,"bank",&NewOperation{id:blocked,operation_type:"webhook_delivery".into(),payload:json!({"type":"webhook_delivery","url":url,"event_type":"retain.completed","payload":"{}"}),serialization_key:None}).await.unwrap();
    let worker = Worker::new(engine)
        .unwrap()
        .with_schemas(vec![s.as_str().to_owned()])
        .unwrap();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &s, blocked, OperationStatus::Failed).await;
        stop.cancel();
    });
    run.unwrap();
    assert!(receiver.received_requests().await.unwrap().is_empty());
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 and loopback"]
async fn webhook_http_failure_is_deferred_with_delivery_metadata() {
    let receiver = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/retry"))
        .respond_with(ResponseTemplate::new(503).set_body_string("try again"))
        .expect(1)
        .mount(&receiver)
        .await;
    let (engine, store, _, ctx) = fixture(json!({
        "webhook_allowed_hosts":["127.0.0.1"],
        "webhook_expose_response_body":true
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let id = Uuid::new_v4();
    store
        .insert_operation(
            &schema,
            "bank",
            &NewOperation {
                id,
                operation_type: "webhook_delivery".into(),
                payload: json!({"type":"webhook_delivery","url":format!("{}/retry", receiver.uri()),
            "event_type":"retain.completed","payload":"{}"}),
                serialization_key: None,
            },
        )
        .await
        .unwrap();
    let worker = Worker::new(engine)
        .unwrap()
        .with_schemas(vec![schema.as_str().to_owned()])
        .unwrap();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        tokio::time::timeout(Duration::from_secs(4), async {
            loop {
                let row = store
                    .get_operation(&schema, "bank", id)
                    .await
                    .unwrap()
                    .unwrap();
                if row.retry_count == 1 {
                    assert_eq!(row.status, OperationStatus::Pending);
                    assert!(row.next_retry_at.unwrap() > jiff::Timestamp::now());
                    assert_eq!(row.result_metadata["last_status_code"], 503);
                    assert_eq!(row.result_metadata["last_response_body"], "try again");
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .unwrap();
        stop.cancel();
    });
    run.unwrap();
    receiver.verify().await;
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
async fn document_deletion_enqueues_and_drains_graph_maintenance() {
    let (engine, store, _, ctx) = fixture(json!({})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let parent = engine
        .submit_batch_retain(
            "bank",
            vec![
                item("first", "First graph maintenance memory."),
                item("second", "Second graph maintenance memory."),
                item("third", "Third graph maintenance memory."),
            ],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let worker = Worker::new(engine)
        .unwrap()
        .with_schemas(vec![schema.as_str().to_owned()])
        .unwrap();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &schema, parent, OperationStatus::Completed).await;
        stop.cancel();
    });
    run.unwrap();
    let removed = store
        .delete_document(&schema, "bank", "first", &RequestContext::default(), true)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(removed, [] as [Uuid; 0]);
    let queued = store
        .list_operations_filtered(
            &schema,
            "bank",
            Some(OperationStatus::Pending),
            Some("graph_maintenance"),
            Page::default(),
        )
        .await
        .unwrap()
        .items;
    assert_eq!(queued.len(), 1);
    let operation = queued[0].operation_id;
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &schema, operation, OperationStatus::Completed).await;
        stop.cancel();
    });
    run.unwrap();
    let row = store
        .get_operation(&schema, "bank", operation)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(row.result_metadata["queues_drained"], true);
    assert!(
        row.result_metadata["relink_units_processed"]
            .as_u64()
            .unwrap()
            > 0
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
#[allow(clippy::too_many_lines)] // Assert each transition in the same parent lifecycle.
async fn parent_cancel_retry_and_child_retry_are_atomic() {
    let (engine, store, _, ctx) = fixture(json!({})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let parent = engine
        .submit_batch_retain(
            "bank",
            vec![item("a", "A."), item("b", "B.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    assert!(engine.cancel_operation("bank", parent, &ctx).await.unwrap());
    let children = store
        .operation_children(&schema, "bank", parent, Page::default())
        .await
        .unwrap()
        .items;
    assert_eq!(children.len(), 2);
    assert!(
        children
            .iter()
            .all(|child| child.status == OperationStatus::Cancelled)
    );
    assert!(engine.retry_operation("bank", parent, &ctx).await.unwrap());
    let first = store
        .claim_batch(&schema, "fixture", &["retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert!(
        store
            .finish_owned_claim(
                &schema,
                &first.bank_id,
                &hs_core::WorkerClaim::from_operation(&first).unwrap(),
                OperationOutcome::Failed("fixture failure".into()),
                Map::default()
            )
            .await
            .unwrap()
    );
    assert!(matches!(
        engine
            .delete_operation("bank", first.operation_id, &ctx)
            .await,
        Err(Error::Conflict(_))
    ));
    let second = store
        .claim_batch(&schema, "fixture", &["retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert!(
        store
            .finish_owned_claim(
                &schema,
                &second.bank_id,
                &hs_core::WorkerClaim::from_operation(&second).unwrap(),
                OperationOutcome::Completed(Map::default()),
                Map::default()
            )
            .await
            .unwrap()
    );
    let failed = store
        .get_operation(&schema, "bank", parent)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(failed.status, OperationStatus::Failed);
    assert!(failed.error_message.unwrap().contains("fixture failure"));
    assert!(
        engine
            .retry_operation("bank", first.operation_id, &ctx)
            .await
            .unwrap()
    );
    assert_eq!(
        store
            .get_operation(&schema, "bank", parent)
            .await
            .unwrap()
            .unwrap()
            .status,
        OperationStatus::Pending
    );
    let first = store
        .claim_batch(&schema, "fixture", &["retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert!(
        store
            .finish_owned_claim(
                &schema,
                &first.bank_id,
                &hs_core::WorkerClaim::from_operation(&first).unwrap(),
                OperationOutcome::Completed(Map::default()),
                Map::default()
            )
            .await
            .unwrap()
    );
    assert_eq!(
        store
            .get_operation(&schema, "bank", parent)
            .await
            .unwrap()
            .unwrap()
            .status,
        OperationStatus::Completed
    );
    assert!(!engine.retry_operation("bank", parent, &ctx).await.unwrap());
    assert!(
        engine
            .delete_operation("bank", first.operation_id, &ctx)
            .await
            .unwrap()
    );
    assert!(
        !engine
            .delete_operation("bank", first.operation_id, &ctx)
            .await
            .unwrap()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
async fn maintenance_reaps_crashed_worker_and_prunes_expired_operations() {
    let (engine, store, _, ctx) = fixture(json!({
        "maintenance_start_jitter_seconds":0, "operation_retention_days":1
    }))
    .await;
    let schema = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let expired = Uuid::new_v4();
    let expired_export = Uuid::new_v4();
    let archive = engine
        .store_bank_file("bank", b"export fixture".to_vec(), "archive.zip", &ctx)
        .await
        .unwrap();
    let stranded = Uuid::new_v4();
    let table = schema.qualify("async_operations");
    // The unsupported task belongs to a later slice. It should be recovered to
    // pending but must not be consumed by this worker's dispatcher.
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(operation_id,bank_id,operation_type,status,task_payload,updated_at,completed_at) VALUES($1,'bank','retain','completed','{{}}',now()-interval '2 days',now()-interval '2 days')")))
        .bind(expired).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(operation_id,bank_id,operation_type,status,task_payload,result_metadata,updated_at,completed_at) VALUES($1,'bank','export_documents','completed','{{}}',$2,now()-interval '2 days',now()-interval '2 days')")))
        .bind(expired_export).bind(json!({"storage_key": archive})).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(operation_id,bank_id,operation_type,status,task_payload,worker_id,claimed_at) VALUES($1,'bank','future_fixture_task','processing','{{}}','hs-rs:crashed-fixture',now()-interval '2 days')")))
        .bind(stranded).execute(store.pool()).await.unwrap();
    let worker = Worker::new(engine)
        .unwrap()
        .with_schemas(vec![schema.as_str().to_owned()])
        .unwrap();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let dead = store.get_operation(&schema, "bank", expired).await.unwrap();
                let recovered = store
                    .get_operation(&schema, "bank", stranded)
                    .await
                    .unwrap()
                    .unwrap();
                let export = store
                    .get_operation(&schema, "bank", expired_export)
                    .await
                    .unwrap();
                let blob = store.get_file(&schema, &archive).await.unwrap();
                if dead.is_none()
                    && export.is_none()
                    && blob.is_none()
                    && recovered.status == OperationStatus::Pending
                {
                    assert_eq!(recovered.retry_count, 1);
                    assert!(recovered.worker_id.is_none());
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .unwrap();
        stop.cancel();
    });
    run.unwrap();
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 and loopback"]
async fn running_webhook_is_released_by_schema_claim_monitor() {
    let receiver = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/slow"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(5)))
        .expect(1)
        .mount(&receiver)
        .await;
    let (engine, store, _, ctx) = fixture(json!({"webhook_allowed_hosts":["127.0.0.1"]})).await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let id = Uuid::new_v4();
    store.insert_operation(&s,"bank",&NewOperation{
        id, operation_type:"webhook_delivery".into(), serialization_key:None,
        payload:json!({"type":"webhook_delivery","url":format!("{}/slow",receiver.uri()),"event_type":"retain.completed","payload":"{}"}),
    }).await.unwrap();
    let worker = Worker::new(engine.clone())
        .unwrap()
        .with_schemas(vec![s.as_str().to_owned()])
        .unwrap();
    let status = worker.status();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        tokio::time::timeout(Duration::from_secs(3), async {
            while receiver.received_requests().await.unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(status.active(), 1);
        assert!(engine.cancel_operation("bank", id, &ctx).await.unwrap());
        tokio::time::timeout(Duration::from_secs(2), async {
            while status.active() != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let row = store.get_operation(&s, "bank", id).await.unwrap().unwrap();
        assert_eq!(row.status, OperationStatus::Cancelled);
        assert!(row.result_metadata.get("last_status_code").is_none());
        stop.cancel();
    });
    run.unwrap();
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
async fn enqueue_notifications_are_transactional_for_single_and_batch_inserts() {
    async fn receive_schema(listener: &mut hs_store::WorkListener, schema: &Schema<'_>) {
        loop {
            if listener.recv().await.unwrap().as_deref() == Some(schema.as_str()) {
                return;
            }
        }
    }
    let (_, store, _, ctx) = fixture(json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let mut listener = store.listen_work().await.unwrap();
    let operation = || NewOperation {
        id: Uuid::new_v4(),
        operation_type: "retain".into(),
        payload: json!({"type":"retain","contents":[]}),
        serialization_key: None,
    };
    let mut rejected = operation();
    rejected.payload = serde_json::Value::Null;
    let mut invalid = store.pool().begin().await.unwrap();
    assert!(matches!(
        PgStore::insert_operations_in(&mut invalid, &s, "bank", &[rejected]).await,
        Err(Error::BadRequest(_))
    ));
    assert!(matches!(
        PgStore::insert_batch_retain_receipt_in(&mut invalid, &s, "bank", Uuid::new_v4(), &[])
            .await,
        Err(Error::BadRequest(_))
    ));
    invalid.rollback().await.unwrap();

    let mut tx = store.pool().begin().await.unwrap();
    let single = operation();
    let row = PgStore::insert_operation_in(&mut tx, &s, "bank", &single)
        .await
        .unwrap();
    assert_eq!(row.operation_id, single.id);
    assert!(
        tokio::time::timeout(
            Duration::from_millis(100),
            receive_schema(&mut listener, &s)
        )
        .await
        .is_err()
    );
    tx.commit().await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), receive_schema(&mut listener, &s))
        .await
        .unwrap();

    let mut tx = store.pool().begin().await.unwrap();
    let batch = [operation(), operation()];
    let ids = PgStore::insert_operations_in(&mut tx, &s, "bank", &batch)
        .await
        .unwrap();
    assert_eq!(ids, [batch[0].id, batch[1].id]);
    tx.rollback().await.unwrap();
    assert!(
        tokio::time::timeout(
            Duration::from_millis(100),
            receive_schema(&mut listener, &s)
        )
        .await
        .is_err()
    );
    let mut tx = store.pool().begin().await.unwrap();
    assert_eq!(
        PgStore::insert_operations_in(&mut tx, &s, "bank", &batch)
            .await
            .unwrap(),
        ids
    );
    tx.commit().await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), receive_schema(&mut listener, &s))
        .await
        .unwrap();
    verify_owned_claim_transitions(&store, &s).await;

    clean(&store, &ctx).await;
}

async fn verify_owned_claim_transitions(store: &PgStore, s: &Schema<'_>) {
    let claimed = store
        .claim_batch(s, "owned", &["retain".into()], 2)
        .await
        .unwrap();
    let cancelled = &claimed[0];
    let completed = &claimed[1];
    let cancelled_claim = hs_core::WorkerClaim::from_operation(cancelled).unwrap();
    assert!(
        store
            .finish_owned_claim(
                s,
                "bank",
                &cancelled_claim,
                OperationOutcome::Cancelled("cancelled by worker".into()),
                Map::default()
            )
            .await
            .unwrap()
    );
    let cancelled = store
        .get_operation(s, "bank", cancelled.operation_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(cancelled.status, OperationStatus::Cancelled);
    assert_eq!(
        cancelled.error_message.as_deref(),
        Some("cancelled by worker")
    );
    let completed_claim = hs_core::WorkerClaim::from_operation(completed).unwrap();
    let patch = json!({"shared":"patch","patch_only":1})
        .as_object()
        .unwrap()
        .clone();
    let result = json!({"shared":"result","result_only":2})
        .as_object()
        .unwrap()
        .clone();
    assert!(
        store
            .finish_owned_claim(
                s,
                "bank",
                &completed_claim,
                OperationOutcome::Completed(result),
                patch
            )
            .await
            .unwrap()
    );
    let completed = store
        .get_operation(s, "bank", completed.operation_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(completed.status, OperationStatus::Completed);
    assert_eq!(
        completed.result_metadata,
        json!({"shared":"result","patch_only":1,"result_only":2})
            .as_object()
            .unwrap()
            .clone()
    );
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
async fn recovery_aggregates_failed_children_and_requeues_remaining_work() {
    let (engine, store, _, ctx) = fixture(json!({})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    let parent = engine
        .submit_batch_retain(
            "bank",
            vec![item("a", "A"), item("b", "B"), item("c", "C")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let claims = store
        .claim_batch(&schema, "recover", &["retain".into()], 3)
        .await
        .unwrap();
    assert_eq!(claims.len(), 3);
    let exhausted = [claims[0].operation_id, claims[1].operation_id];
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET retry_count=3 WHERE operation_id=ANY($1)",
        schema.qualify("async_operations")
    )))
    .bind(&exhausted[..])
    .execute(store.pool())
    .await
    .unwrap();
    assert_eq!(
        store
            .reclaim_worker_claims(&schema, "recover", Some(3), None)
            .await
            .unwrap(),
        3
    );
    let children = store
        .operation_children(&schema, "bank", parent, Page::default())
        .await
        .unwrap()
        .items;
    assert_eq!(
        children
            .iter()
            .filter(|child| child.status == OperationStatus::Failed)
            .count(),
        2
    );
    assert_eq!(
        children
            .iter()
            .filter(|child| child.status == OperationStatus::Pending && child.retry_count == 1)
            .count(),
        1
    );
    assert_eq!(
        store
            .get_operation(&schema, "bank", parent)
            .await
            .unwrap()
            .unwrap()
            .status,
        OperationStatus::Pending
    );
    let remaining = store
        .claim_batch(&schema, "recover", &["retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert!(
        store
            .finish_owned_claim(
                &schema,
                "bank",
                &hs_core::WorkerClaim::from_operation(&remaining).unwrap(),
                OperationOutcome::Completed(Map::default()),
                Map::default()
            )
            .await
            .unwrap()
    );
    let parent = store
        .get_operation(&schema, "bank", parent)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(parent.status, OperationStatus::Failed);
    assert_eq!(
        parent.error_message.as_deref(),
        Some(
            "2 sub-batch(es) failed: Worker recovery exhausted retries; Worker recovery exhausted retries"
        )
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
async fn worker_uses_reserved_capacity_without_claiming_other_task_types() {
    let (engine, store, _, ctx) =
        fixture(json!({"worker_max_slots":1,"worker_slot_reservations":{"retain":1}})).await;
    let schema = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let webhook = NewOperation {
        id: Uuid::new_v4(),
        operation_type: "webhook_delivery".into(),
        payload: json!({"event":"fixture","webhook_id":"global"}),
        serialization_key: None,
    };
    store
        .insert_operation(&schema, "bank", &webhook)
        .await
        .unwrap();
    let retain = engine
        .submit_async_retain(
            "bank",
            vec![item("doc", "Reserved retain capacity.")],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap()[0];
    let worker = Worker::new(engine)
        .unwrap()
        .with_schemas(vec![schema.as_str().to_owned()])
        .unwrap();
    let stop = CancellationToken::new();
    let (run, ()) = tokio::join!(worker.run(stop.clone()), async {
        wait_status(&store, &schema, retain, OperationStatus::Completed).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let untouched = store
            .get_operation(&schema, "bank", webhook.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(untouched.status, OperationStatus::Pending);
        assert_eq!(untouched.worker_id, None);
        stop.cancel();
    });
    run.unwrap();
    clean(&store, &ctx).await;
}
