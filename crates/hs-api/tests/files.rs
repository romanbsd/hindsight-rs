mod common;

use axum::{
    body::Body,
    http::{Method, Request, StatusCode},
};
use hs_core::{
    Error, RequestContext, WorkerClaim,
    config::LlmProvider,
    types::{AsyncOperation, OperationStatus},
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{OperationOutcome, PgStore, Schema, StoredAttachment};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tower::ServiceExt;
use uuid::Uuid;

const BANK: &str = "/v1/default/banks/file-test";

async fn retain(f: &common::Fixture, items: Value) -> (StatusCode, Value) {
    let (status, response, _) = f
        .request(
            Method::POST,
            &format!("{BANK}/memories"),
            Some(json!({"items":items})),
        )
        .await;
    (status, response)
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One fixture verifies the complete attachment visibility and replacement lifecycle.
async fn inline_attachments_roundtrip_and_document_isolation() {
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.enable_observations = false;
        // Chunks mode doesn't issue a completion; explicitly configured vision
        // support still validates the content at ingress.
        config.vlm.provider = LlmProvider::OpenAi;
        config.vlm.api_key = Some("fixture".into());
        config.vlm.base_url = Some("http://127.0.0.1:9/v1".into());
        config.vlm.vision = Some(true);
    })
    .await;
    let (status, response) = retain(&f, json!([{
        "document_id":"note",
        "content":[{"type":"text","text":"An attachment."},
            {"type":"file","filename":"hello.txt","source":{"type":"base64","media_type":"text/plain","data":"aGVsbG8="}}]
    }])).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let schema = Schema::new(&f.schema).unwrap();
    let rows = f
        .store
        .document_attachments(&schema, "file-test", "note")
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    let row = &rows[0];
    assert_eq!(row.short_id, "2cf24dba5fb0");
    let token = format!("⟦hs-att:{}⟧", row.short_id);
    let doc = f
        .store
        .get_document(&schema, "file-test", "note")
        .await
        .unwrap()
        .unwrap();
    assert!(doc.original_text.as_deref().unwrap().contains(&token));
    let (status, document, _) = f
        .request(Method::GET, &format!("{BANK}/documents/note"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(document["attachments"][0]["id"], row.short_id);
    let (status, chunks, _) = f
        .request(Method::GET, &format!("{BANK}/documents/note/chunks"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(chunks["total"], 1);
    assert_eq!(chunks["items"][0]["attachments"][0]["id"], row.short_id);
    let url = document["attachments"][0]["url"].as_str().unwrap();
    let (status, data, headers) = f.request(Method::GET, url, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(data, "hello");
    assert_eq!(headers["content-type"], "text/plain");
    assert_eq!(
        f.request(
            Method::GET,
            &format!("/v1/default/banks/other/attachments/{}", row.short_id),
            None
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    let units = f
        .store
        .retained_units(&schema, "file-test", "note")
        .await
        .unwrap();
    let (status, memory, _) = f
        .request(
            Method::GET,
            &format!("{BANK}/memories/{}", units[0].id),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(memory["attachments"][0]["id"], row.short_id);
    assert_grounded_model_attachment(&f, units[0].id, &row.short_id).await;

    let (status, response) = retain(
        &f,
        json!([{"document_id":"forged","content":format!("before {token} after")}]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let forged = f
        .store
        .get_document(&schema, "file-test", "forged")
        .await
        .unwrap()
        .unwrap();
    assert!(!forged.original_text.unwrap().contains(&token));
    assert!(
        f.store
            .document_attachments(&schema, "file-test", "forged")
            .await
            .unwrap()
            .is_empty()
    );

    let (status, response) = retain(
        &f,
        json!([{"document_id":"note","content":"Replacement text."}]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert!(
        f.store
            .document_attachments(&schema, "file-test", "note")
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        f.store
            .get_file(&schema, &row.storage_key)
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(
        f.request(Method::GET, url, None).await.0,
        StatusCode::NOT_FOUND
    );
    let (_, model, _) = f
        .request(Method::GET, &format!("{BANK}/mental-models/grounded"), None)
        .await;
    assert!(model["reflect_response"]["based_on"]["world"][0]["attachments"].is_null());
    f.cleanup().await;
}

async fn assert_grounded_model_attachment(f: &common::Fixture, fact: Uuid, attachment: &str) {
    let (status, _, _) = f
        .request(
            Method::POST,
            &format!("{BANK}/mental-models"),
            Some(
                json!({"id":"grounded","name":"Grounded model","source_query":"Which attachment?"}),
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let schema = Schema::new(&f.schema).unwrap();
    let mut model = f
        .store
        .get_mental_model(&schema, "file-test", "grounded")
        .await
        .unwrap()
        .unwrap();
    model.reflect_response = Some(
        json!({"based_on":{"world":[{"id":fact,"type":"world"},{"id":Uuid::new_v4(),"type":"world","attachment_ids":["stale"]}]}}),
    );
    let stored_response = model.reflect_response.clone().unwrap();
    f.store.upsert_mental_model(&schema, &model).await.unwrap();
    let (status, model, _) = f
        .request(Method::GET, &format!("{BANK}/mental-models/grounded"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    let based = &model["reflect_response"]["based_on"]["world"];
    assert_eq!(based[0]["attachments"][0]["id"], attachment);
    assert!(based[1]["attachments"].is_null());
    assert!(based[1]["attachment_ids"].is_null());
    let persisted = f
        .store
        .get_mental_model(&schema, "file-test", "grounded")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(persisted.reflect_response, Some(stored_response));
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn vision_disabled_rejects_inline_content_before_storage() {
    let f = common::fixture().await;
    let (status, response) = retain(&f,json!([{"document_id":"rejected","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}]}])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    let schema = Schema::new(&f.schema).unwrap();
    assert!(
        f.store
            .document_attachments(&schema, "file-test", "rejected")
            .await
            .unwrap()
            .is_empty()
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn multipart_file_upload_is_converted_by_worker() {
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.enable_observations = false;
        config.worker_poll_interval_ms = 10;
    })
    .await;
    let boundary = "hs-file-fixture";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"article.html\"\r\nContent-Type: text/html\r\n\r\n<h1>Article title</h1><p>The document body.</p>\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{}\r\n--{boundary}--\r\n",
        json!({"files_metadata":[{"document_id":"article","tags":["topic"]}]})
    );
    let response = f
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("{BANK}/files/retain"))
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let response: Value = serde_json::from_slice(
        &axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(status, StatusCode::OK, "{response}");
    common::validate_schema("FileRetainResponse", &response);
    let operation = Uuid::parse_str(response["operation_ids"][0].as_str().unwrap()).unwrap();
    let schema = Schema::new(&f.schema).unwrap();
    let queued = f
        .store
        .get_operation(&schema, "file-test", operation)
        .await
        .unwrap()
        .unwrap();
    let payload = queued.task_payload.unwrap();
    let key = payload["storage_key"].as_str().unwrap();
    assert!(f.store.get_file(&schema, key).await.unwrap().is_some());

    let worker = hs_engine::worker::Worker::new(f.engine.clone())
        .unwrap()
        .with_schemas(vec![f.schema.clone()])
        .unwrap();
    let shutdown = tokio_util::sync::CancellationToken::new();
    let (worker_result, result) = tokio::join!(worker.run(shutdown.clone()), async {
        let result = tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let op = f
                    .store
                    .get_operation(&schema, "file-test", operation)
                    .await
                    .unwrap()
                    .unwrap();
                if matches!(
                    op.status,
                    OperationStatus::Completed
                        | OperationStatus::Failed
                        | OperationStatus::Cancelled
                ) {
                    break op;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await;
        shutdown.cancel();
        result
    });
    worker_result.unwrap();
    let result = result.expect("worker completion");
    assert_eq!(
        result.status,
        OperationStatus::Completed,
        "{:?}",
        result.error_message
    );
    assert_eq!(result.result_metadata["parser"], "markitdown");
    let document = f
        .store
        .get_document(&schema, "file-test", "article")
        .await
        .unwrap()
        .unwrap();
    let text = document.original_text.unwrap();
    assert!(text.contains("# Article title"), "{text}");
    assert!(text.contains("The document body."));
    assert_eq!(document.file_original_name.as_deref(), Some("article.html"));
    assert_eq!(document.file_content_type.as_deref(), Some("text/html"));
    assert_eq!(document.tags, vec!["topic"]);
    assert!(f.store.get_file(&schema, key).await.unwrap().is_none());
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback for a mock vision provider"]
async fn vision_retains_and_previews_exact_attachment_occurrences() {
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };

    let provider = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id":"chat-1","object":"chat.completion","created":1,"model":"fixture-vision",
            "choices":[{"index":0,"message":{"role":"assistant","content":
                json!({"facts":[{"what":"Second occurrence describes Ada","fact_type":"world","from_attachments":[2]}]}).to_string()
            },"finish_reason":"stop"}],
            "usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}
        })))
        .expect(2)
        .mount(&provider)
        .await;
    let f = common::fixture_with(|config| {
        config.enable_observations = false;
        config.vlm.provider = LlmProvider::OpenAi;
        config.vlm.api_key = Some("fixture".into());
        config.vlm.model = "fixture-vision".into();
        config.vlm.base_url = Some(format!("{}/v1", provider.uri()));
    })
    .await;
    let image = json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}});
    let content = json!([{"type":"text","text":"First image"},image,{"type":"text","text":"Second image"},image]);
    let (status, response, _) = f
        .request(
            Method::POST,
            &format!("{BANK}/memories/dry-run-extract"),
            Some(json!({
                "content":content,"retain_extraction_mode":"concise"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    common::validate_schema("DryRunExtractionResult", &response);
    assert_eq!(
        response["facts"][0]["attachments"],
        json!([{"block_index":3,"type":"image","media_type":"image/png"}])
    );
    assert!(
        response["chunks"][0]["text"]
            .as_str()
            .unwrap()
            .contains("[Block #3: image (image/png)]")
    );

    let schema = Schema::new(&f.schema).unwrap();
    assert!(
        f.store
            .document_attachments(&schema, "file-test", "dry-run")
            .await
            .unwrap()
            .is_empty()
    );
    let (status, response) = retain(&f, json!([{"document_id":"images","content":content}])).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let rows = f
        .store
        .document_attachments(&schema, "file-test", "images")
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    let units = f
        .store
        .retained_units(&schema, "file-test", "images")
        .await
        .unwrap();
    assert_eq!(units.len(), 1);
    let (status, response, _) = f
        .request(
            Method::GET,
            &format!("{BANK}/memories/{}", units[0].id),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(response["attachments"][0]["id"], rows[0].short_id);
    let requests = provider.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    for request in requests {
        let payload: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(payload["model"], "fixture-vision");
        assert_eq!(
            payload["messages"]
                .to_string()
                .matches("data:image/png;base64,aGVsbG8=")
                .count(),
            2
        );
    }
    f.cleanup().await;
}

struct FailOnceEmbedder(AtomicBool);
#[async_trait::async_trait]
impl Embedder for FailOnceEmbedder {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> hs_core::Result<Vec<Vec<f32>>> {
        if self.0.swap(false, Ordering::SeqCst) {
            return Err(Error::Upstream("Fixture embedding interruption".into()));
        }
        Ok(vec![vec![1., 0., 0.]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> hs_core::Result<Vec<f32>> {
        Ok(vec![1., 0., 0.])
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 3,
        }
    }
}

async fn claim_file(f: &common::Fixture) -> (AsyncOperation, RequestContext, WorkerClaim) {
    let schema = Schema::new(&f.schema).unwrap();
    let op = f
        .store
        .claim_batch(&schema, "file-fixture", &["file_convert_retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    let claim = WorkerClaim {
        operation_id: op.operation_id,
        worker_id: op.worker_id.clone().unwrap(),
        claimed_at: op.claimed_at.unwrap(),
    };
    let mut ctx = RequestContext::internal(f.schema.clone());
    ctx.worker_claim = Some(claim.clone());
    (op, ctx, claim)
}

async fn ocr_retry_fixture() -> (common::Fixture, wiremock::MockServer, Uuid) {
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };
    let provider = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(40)).set_body_json(json!({
            "id":"ocr","object":"chat.completion","created":1,"model":"fixture-ocr",
            "choices":[{"index":0,"message":{"role":"assistant","content":"Saved extraction from OCR."},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}
        }))).mount(&provider).await;
    let f = common::fixture_with_embedder(
        |config| {
            config.retain_extraction_mode = "chunks".into();
            config.enable_observations = false;
            config.file_parser_markitdown_ocr_enabled = true;
            config.vlm.provider = LlmProvider::OpenAi;
            config.vlm.api_key = Some("fixture".into());
            config.vlm.model = "fixture-ocr".into();
            config.vlm.base_url = Some(format!("{}/v1", provider.uri()));
        },
        hs_engine::ext::ExtensionSet::default(),
        Arc::new(FailOnceEmbedder(AtomicBool::new(true))),
    )
    .await;
    let ctx = RequestContext::internal(f.schema.clone());
    let upload = hs_engine::files::UploadedFile {
        filename: "image.png".into(),
        content_type: "image/png".into(),
        data: b"fixture image".to_vec(),
    };
    let request =
        serde_json::from_value(json!({"files_metadata":[{"document_id":"retry-file"}]})).unwrap();
    let operation = f
        .engine
        .submit_file_retain("file-test", vec![upload], request, &ctx)
        .await
        .unwrap()[0];
    (f, provider, operation)
}

async fn interrupt_file(f: &common::Fixture, operation: Uuid) -> (String, String, WorkerClaim) {
    let schema = Schema::new(&f.schema).unwrap();
    let (op, ctx, claim) = claim_file(f).await;
    let source = op.task_payload.as_ref().unwrap()["storage_key"]
        .as_str()
        .unwrap()
        .to_owned();
    let error = f
        .engine
        .run_queued_file_retain("file-test", &op, &ctx)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("Fixture embedding interruption"),
        "{error}"
    );
    let failed = f
        .store
        .get_operation(&schema, "file-test", operation)
        .await
        .unwrap()
        .unwrap();
    let checkpoint = hs_store::file_conversion_checkpoint_key(&schema, "file-test", operation);
    assert_eq!(
        failed.result_metadata["file_conversion_checkpoint"],
        checkpoint
    );
    assert_eq!(failed.result_metadata["parser"], "markitdown");
    assert_eq!(
        f.store
            .get_file(&schema, &checkpoint)
            .await
            .unwrap()
            .unwrap(),
        b"Saved extraction from OCR."
    );
    let (status, public, _) = f
        .request(Method::GET, &format!("{BANK}/operations/{operation}"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{public}");
    assert!(
        public["result_metadata"]
            .get("file_conversion_checkpoint")
            .is_none()
    );
    assert!(
        f.store
            .finish_owned_claim(
                &schema,
                "file-test",
                &claim,
                OperationOutcome::Retry {
                    at: jiff::Timestamp::now(),
                    message: None,
                    consume_retry: true,
                },
                serde_json::Map::new()
            )
            .await
            .unwrap()
    );
    (source, checkpoint, claim)
}

async fn checkpoint_retry_case(reuse: bool, remove_source: bool) -> (Duration, usize, String) {
    let (f, provider, operation) = ocr_retry_fixture().await;
    let schema = Schema::new(&f.schema).unwrap();
    let start = Instant::now();
    let (source, checkpoint, claim) = interrupt_file(&f, operation).await;
    let first_elapsed = start.elapsed();
    if !reuse {
        // Simulate the legacy operation state, which had no durable conversion checkpoint.
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET result_metadata=result_metadata-'file_conversion_checkpoint'-'parser' WHERE operation_id=$1",schema.qualify("async_operations"))))
            .bind(operation).execute(f.store.pool()).await.unwrap();
        f.store.delete_file(&schema, &checkpoint).await.unwrap();
    }
    if remove_source {
        f.store.delete_file(&schema, &source).await.unwrap();
    }
    // Exclude the synthetic reset used only to recreate the legacy state.
    let retry_start = Instant::now();
    let (retry, ctx, new_claim) = claim_file(&f).await;
    // An obsolete claim cannot overwrite a recovered operation's parser metadata or blob.
    let stale = f
        .store
        .checkpoint_file_conversion(&schema, "file-test", &claim, "other", "stale")
        .await;
    assert!(matches!(stale, Err(Error::Cancelled)));
    let result = f
        .engine
        .run_queued_file_retain("file-test", &retry, &ctx)
        .await
        .unwrap();
    assert_eq!(result["parser"], "markitdown");
    assert!(
        f.store
            .finish_owned_claim(
                &schema,
                "file-test",
                &new_claim,
                OperationOutcome::Completed(result.as_object().unwrap().clone()),
                serde_json::Map::new()
            )
            .await
            .unwrap()
    );
    let elapsed = first_elapsed + retry_start.elapsed();
    let done = f
        .store
        .get_operation(&schema, "file-test", operation)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(done.status, OperationStatus::Completed);
    assert!(
        done.result_metadata
            .get("file_conversion_checkpoint")
            .is_none()
    );
    assert!(
        f.store
            .get_file(&schema, &checkpoint)
            .await
            .unwrap()
            .is_none()
    );
    assert!(f.store.get_file(&schema, &source).await.unwrap().is_none());
    let document = f
        .store
        .get_document(&schema, "file-test", "retry-file")
        .await
        .unwrap()
        .unwrap();
    let text = document.original_text.unwrap();
    assert_eq!(text, "Saved extraction from OCR.");
    assert_eq!(document.file_original_name.as_deref(), Some("image.png"));
    let calls = provider.received_requests().await.unwrap().len();
    assert_eq!(calls, if reuse { 1 } else { 2 });
    f.cleanup().await;
    (elapsed, calls, text)
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 and loopback OCR fixture"]
async fn converted_file_checkpoint_survives_failed_retain_and_missing_source() {
    checkpoint_retry_case(true, true).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 and loopback OCR fixture"]
async fn completed_file_retain_replays_after_source_and_conversion_cleanup() {
    let (f, provider, operation) = ocr_retry_fixture().await;
    let schema = Schema::new(&f.schema).unwrap();
    let (source, checkpoint, _) = interrupt_file(&f, operation).await;
    let (op, ctx, claim) = claim_file(&f).await;
    let result = f
        .engine
        .run_queued_file_retain("file-test", &op, &ctx)
        .await
        .unwrap();
    assert_eq!(result["parser"], "markitdown");
    assert_eq!(result["unit_ids_count"], 1);
    assert!(f.store.get_file(&schema, &source).await.unwrap().is_none());
    assert!(
        f.store
            .get_file(&schema, &checkpoint)
            .await
            .unwrap()
            .is_none()
    );
    let progress = f
        .store
        .get_operation(&schema, "file-test", operation)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        progress.result_metadata["facts_committed_document_ids"],
        json!(["retry-file"])
    );
    // Simulate losing the worker after committing document fields, but before
    // recording terminal completion. The source bytes and parser checkpoint
    // are already deleted.
    assert!(
        f.store
            .finish_owned_claim(
                &schema,
                "file-test",
                &claim,
                OperationOutcome::Retry {
                    at: jiff::Timestamp::now(),
                    message: None,
                    consume_retry: true,
                },
                serde_json::Map::new()
            )
            .await
            .unwrap()
    );
    let (retry, ctx, claim) = claim_file(&f).await;
    let replay = f
        .engine
        .run_queued_file_retain("file-test", &retry, &ctx)
        .await
        .unwrap();
    assert_eq!(replay, result);
    let after = f
        .store
        .get_operation(&schema, "file-test", operation)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        after.result_metadata["retain_unit_ids"],
        progress.result_metadata["retain_unit_ids"]
    );
    assert!(
        f.store
            .finish_owned_claim(
                &schema,
                "file-test",
                &claim,
                OperationOutcome::Completed(replay.as_object().unwrap().clone()),
                serde_json::Map::new()
            )
            .await
            .unwrap()
    );
    assert_eq!(provider.received_requests().await.unwrap().len(), 1);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "paired file conversion retry benchmark, requires PostgreSQL 18 and loopback OCR fixture"]
async fn benchmark_file_conversion_checkpoint() {
    let mut old = Vec::new();
    let mut new = Vec::new();
    for pair in 0..3 {
        let (baseline, optimized) = if pair % 2 == 0 {
            (
                checkpoint_retry_case(false, false).await,
                checkpoint_retry_case(true, false).await,
            )
        } else {
            let optimized = checkpoint_retry_case(true, false).await;
            (checkpoint_retry_case(false, false).await, optimized)
        };
        assert_eq!(baseline.2, optimized.2);
        println!(
            "conversion retry pair {pair}: old {:?}, {} OCR calls; new {:?}, {} OCR calls",
            baseline.0, baseline.1, optimized.0, optimized.1
        );
        old.push(baseline.0);
        new.push(optimized.0);
    }
    old.sort_unstable();
    new.sort_unstable();
    println!(
        "conversion retry median: old {:?}, new {:?}, parser calls 2 -> 1",
        old[1], new[1]
    );
}

async fn legacy_attachment_writes(
    tx: &mut hs_store::PgTx,
    s: &Schema<'_>,
    pending: &[(&StoredAttachment, &[u8])],
) {
    let table = s.qualify("attachments");
    for (record, bytes) in pending {
        PgStore::put_file_in(tx, s, &record.storage_key, bytes)
            .await
            .unwrap();
        let collision:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {table} WHERE bank_id=$1 AND short_id=$2 AND attachment_hash<>$3)")))
            .bind(&record.bank_id).bind(&record.short_id).bind(&record.attachment_hash).fetch_one(&mut **tx).await.unwrap();
        assert!(!collision);
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table} (bank_id,document_id,attachment_hash,short_id,media_type,byte_size,storage_key,kind,filename) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9) ON CONFLICT(bank_id,document_id,attachment_hash) DO NOTHING")))
            .bind(&record.bank_id).bind(&record.document_id).bind(&record.attachment_hash).bind(&record.short_id).bind(&record.media_type).bind(record.byte_size).bind(&record.storage_key).bind(&record.kind).bind(&record.filename).execute(&mut **tx).await.unwrap();
    }
}

async fn attachment_write_case(
    f: &common::Fixture,
    document: &str,
    optimized: bool,
) -> (Duration, usize) {
    let schema = Schema::new(&f.schema).unwrap();
    let data: Vec<Vec<u8>> = (0..8u8).map(|value| vec![value; 256 * 1024]).collect();
    let records: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(index, data)| {
            let hash = format!("{index:012x}{index:052x}");
            StoredAttachment {
                bank_id: "file-test".into(),
                document_id: document.into(),
                short_id: hash[..12].to_owned(),
                attachment_hash: hash.clone(),
                storage_key: hs_engine::files::attachment_key(
                    &schema,
                    "file-test",
                    document,
                    &hash,
                ),
                media_type: "application/octet-stream".into(),
                byte_size: i64::try_from(data.len()).unwrap(),
                kind: "file".into(),
                filename: None,
            }
        })
        .collect();
    let pending = records
        .iter()
        .zip(data.iter().map(Vec::as_slice))
        .collect::<Vec<_>>();
    let refs = records.iter().collect::<Vec<_>>();
    let mut elapsed = Duration::ZERO;
    let mut bytes = 0;
    for _ in 0..4 {
        let (duration, transmitted) = f
            .store
            .with_bank_commit(&schema, "file-test", async |tx| {
                // Observe the actual missing-key state outside the timed path; both
                // arms share this read so neither benefits over the other.
                let states = PgStore::attachment_write_states_in(tx, &schema, &refs).await?;
                let transmitted = if optimized {
                    pending
                        .iter()
                        .filter(|(record, _)| {
                            states.iter().any(|state| {
                                state.proposed_key == record.storage_key
                                    && !state.native_blob_exists
                            })
                        })
                        .map(|(_, data)| data.len())
                        .sum::<usize>()
                } else {
                    pending.iter().map(|(_, data)| data.len()).sum::<usize>()
                };
                let start = Instant::now();
                if optimized {
                    PgStore::ensure_native_attachments_in(tx, &schema, &pending).await?;
                } else {
                    legacy_attachment_writes(tx, &schema, &pending).await;
                }
                Ok((start.elapsed(), transmitted))
            })
            .await
            .unwrap();
        elapsed += duration;
        bytes += transmitted;
    }
    let stored = f
        .store
        .document_attachments(&schema, "file-test", document)
        .await
        .unwrap();
    assert_eq!(stored.len(), records.len());
    for (record, expected) in pending {
        assert!(
            stored
                .iter()
                .any(|item| item.attachment_hash == record.attachment_hash
                    && item.storage_key == record.storage_key)
        );
        assert_eq!(
            f.store
                .get_file(&schema, &record.storage_key)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
    }
    (elapsed, bytes)
}

#[tokio::test]
#[ignore = "paired native attachment-write benchmark, requires PostgreSQL 18"]
async fn benchmark_batched_attachment_writes() {
    let f = common::fixture().await;
    let schema = Schema::new(&f.schema).unwrap();
    f.store
        .ensure_bank(&schema, "file-test", &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let mut old = Vec::new();
    let mut new = Vec::new();
    for pair in 0..5 {
        let old_doc = format!("old-{pair}");
        let new_doc = format!("new-{pair}");
        let (baseline, optimized) = if pair % 2 == 0 {
            (
                attachment_write_case(&f, &old_doc, false).await,
                attachment_write_case(&f, &new_doc, true).await,
            )
        } else {
            let optimized = attachment_write_case(&f, &new_doc, true).await;
            (attachment_write_case(&f, &old_doc, false).await, optimized)
        };
        assert_eq!(baseline.1, 8 * 256 * 1024 * 4);
        assert_eq!(optimized.1, 8 * 256 * 1024);
        println!(
            "attachment pair {pair}: old {:?}, {} bytes bound; new {:?}, {} bytes bound",
            baseline.0, baseline.1, optimized.0, optimized.1
        );
        old.push(baseline.0);
        new.push(optimized.0);
    }
    old.sort_unstable();
    new.sort_unstable();
    println!(
        "attachment median: old {:?}, new {:?}; native upload bytes 8388608 -> 2097152",
        old[2], new[2]
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 and loopback vision provider"]
async fn recurring_attachment_stays_readable_across_extraction_chunks() {
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };
    let provider = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(300)).set_body_json(json!({
            "id":"vision","object":"chat.completion","created":1,"model":"fixture-vision",
            "choices":[{"index":0,"message":{"role":"assistant","content":json!({"facts":[{"what":"Vision fact","fact_type":"world","from_attachments":[1]}]}).to_string()},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}
        }))).mount(&provider).await;
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.retain_max_attachments_per_chunk = 1;
        config.retain_llm_max_concurrent = 1;
        config.enable_observations = false;
        config.vlm.provider = LlmProvider::OpenAi;
        config.vlm.api_key = Some("fixture".into());
        config.vlm.base_url = Some(format!("{}/v1", provider.uri()));
    })
    .await;
    let image = json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}});
    let (status, seed) = retain(
        &f,
        json!([{"document_id":"cache","content":[{"type":"text","text":"Initial"},image]}]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{seed}");
    let schema = Schema::new(&f.schema).unwrap();
    let rows = f
        .store
        .document_attachments(&schema, "file-test", "cache")
        .await
        .unwrap();
    let row = &rows[0];
    let (status, config, _) = f
        .request(
            Method::PATCH,
            &format!("{BANK}/config"),
            Some(json!({"updates":{"retain_extraction_mode":"concise"}})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{config}");
    let token = format!("⟦hs-att:{}⟧", row.short_id);
    let content = format!("First changed detail\n\n{token}\n\nSecond changed detail\n\n{token}");
    let path = format!("{BANK}/memories");
    let retain = f.request(
        Method::POST,
        &path,
        Some(json!({"items":[{"document_id":"cache","content":content}]})),
    );
    let simulate_storage_outage = async {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if !provider.received_requests().await.unwrap().is_empty() {
                    // The first chunk has loaded bytes and its provider is still
                    // delayed. A second storage read would now fail.
                    f.store
                        .delete_file(&schema, &row.storage_key)
                        .await
                        .unwrap();
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    };
    let ((status, response, _), ()) = tokio::join!(retain, simulate_storage_outage);
    f.store
        .put_file(&schema, "file-test", &row.storage_key, b"hello")
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK, "{response}");
    let requests = provider.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    for request in requests {
        let payload: Value = serde_json::from_slice(&request.body).unwrap();
        assert!(
            payload["messages"]
                .to_string()
                .contains("data:image/png;base64,aGVsbG8=")
        );
    }
    f.cleanup().await;
}

async fn assert_size_checked_file(store: &PgStore, schema: &Schema<'_>, key: &str, missing: &str) {
    assert_eq!(
        store
            .get_file_of_size(schema, key, 5)
            .await
            .unwrap()
            .as_deref(),
        Some(&b"hello"[..])
    );
    assert!(matches!(
        store.get_file_of_size(schema, key, 4).await,
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        store.get_file_up_to_size(schema, key, 4).await,
        Err(Error::BadRequest(_))
    ));
    assert_eq!(
        store
            .get_file_up_to_size(schema, key, 6)
            .await
            .unwrap()
            .as_deref(),
        Some(&b"hello"[..])
    );
    assert!(
        store
            .get_file_up_to_size(schema, missing, 6)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        store
            .get_file_of_size(schema, missing, 5)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn native_attachment_batch_repairs_original_key_and_rejects_collisions() {
    let f = common::fixture().await;
    let schema = Schema::new(&f.schema).unwrap();
    f.store
        .ensure_bank(&schema, "file-test", &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let record = StoredAttachment {
        bank_id: "file-test".into(),
        document_id: "doc".into(),
        attachment_hash: "a".repeat(64),
        short_id: "a".repeat(12),
        storage_key: hs_engine::files::attachment_key(&schema, "file-test", "doc", &"a".repeat(64)),
        media_type: "image/png".into(),
        byte_size: 5,
        kind: "image".into(),
        filename: None,
    };
    f.store
        .with_bank_commit(&schema, "file-test", async |tx| {
            PgStore::ensure_native_attachments_in(tx, &schema, &[(&record, b"hello")]).await
        })
        .await
        .unwrap();
    f.store
        .delete_file(&schema, &record.storage_key)
        .await
        .unwrap();
    let mut repeated = record.clone();
    repeated.storage_key = format!("{}/alternate", record.storage_key);
    f.store
        .with_bank_commit(&schema, "file-test", async |tx| {
            PgStore::ensure_native_attachments_in(tx, &schema, &[(&repeated, b"hello")]).await
        })
        .await
        .unwrap();
    assert_eq!(
        f.store
            .get_file(&schema, &record.storage_key)
            .await
            .unwrap()
            .unwrap(),
        b"hello"
    );
    assert!(
        f.store
            .get_file(&schema, &repeated.storage_key)
            .await
            .unwrap()
            .is_none()
    );

    assert_size_checked_file(
        &f.store,
        &schema,
        &record.storage_key,
        &repeated.storage_key,
    )
    .await;

    let mut collision = record.clone();
    collision.document_id = "other-doc".into();
    collision.attachment_hash = format!("{}{}", collision.short_id, "b".repeat(52));
    collision.storage_key = hs_engine::files::attachment_key(
        &schema,
        "file-test",
        &collision.document_id,
        &collision.attachment_hash,
    );
    let error = f
        .store
        .with_bank_commit(&schema, "file-test", async |tx| {
            PgStore::ensure_native_attachments_in(tx, &schema, &[(&collision, b"wrong")]).await
        })
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Conflict(_)));
    assert!(
        f.store
            .document_attachments(&schema, "file-test", &collision.document_id)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        f.store
            .get_file(&schema, &collision.storage_key)
            .await
            .unwrap()
            .is_none()
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn full_clear_retires_document_attachments_but_typed_clear_preserves_them() {
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.enable_observations = false;
        config.vlm.provider = LlmProvider::OpenAi;
        config.vlm.api_key = Some("fixture".into());
        config.vlm.base_url = Some("http://127.0.0.1:9/v1".into());
        config.vlm.vision = Some(true);
    })
    .await;
    let (status,body)=retain(&f,json!([{
        "document_id":"note",
        "content":[{"type":"text","text":"An attachment."},{"type":"file","filename":"hello.txt",
            "source":{"type":"base64","media_type":"text/plain","data":"aGVsbG8="}}]
    }])).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let schema = Schema::new(&f.schema).unwrap();
    let attachment = f
        .store
        .document_attachments(&schema, "file-test", "note")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let url = format!("{BANK}/attachments/{}", attachment.short_id);
    let archive = format!(
        "{}exports/archive.zip",
        hs_store::file_key_prefix(&schema, "file-test")
    );
    f.store
        .put_file(&schema, "file-test", &archive, b"transfer archive")
        .await
        .unwrap();
    let (status, _, _) = f
        .request(Method::DELETE, &format!("{BANK}/memories?type=world"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(f.request(Method::GET, &url, None).await.0, StatusCode::OK);
    let (status, _, _) = f
        .request(Method::DELETE, &format!("{BANK}/memories"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        f.request(Method::GET, &url, None).await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        f.request(Method::GET, &format!("{BANK}/documents/note"), None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert!(
        f.store
            .get_file(&schema, &attachment.storage_key)
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(
        f.store.get_file(&schema, &archive).await.unwrap().unwrap(),
        b"transfer archive"
    );
    assert_eq!(
        f.request(Method::GET, &format!("{BANK}/config"), None)
            .await
            .0,
        StatusCode::OK
    );
    f.cleanup().await;
}
