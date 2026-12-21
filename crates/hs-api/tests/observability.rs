//! Audit and LLM read contracts against PostgreSQL 18 and the real HTTP router.
mod common;

use axum::{
    body::Body,
    http::{Method, Request, StatusCode},
};
use hs_core::types::{TagGroup, TagResolution, TagsMatch};
use hs_engine::ext::{BankAccess, ExtensionSet, OperationValidator};
use hs_store::{LlmRequest, Schema};
use jiff::Timestamp;
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;
use uuid::Uuid;

const BANK: &str = "/v1/default/banks/observed";

async fn success(f: &common::Fixture, method: Method, path: &str, body: Option<Value>) -> Value {
    let (status, value, _) = f.request(method, path, body).await;
    assert!(status.is_success(), "{path}: {status} {value}");
    value
}
async fn create_bank(f: &common::Fixture, path: &str) {
    success(f, Method::PUT, path, Some(json!({"name":"Observed"}))).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One bank exercises policy, redaction and list/detail as a single lifecycle.
async fn audit_policy_lightweight_list_details_and_defense() {
    let f = common::fixture_with(|cfg| {
        cfg.retain_extraction_mode = "chunks".into();
        cfg.enable_observations = false;
        cfg.audit_log_actions = vec!["retain".into(), "memory_defense".into()];
    })
    .await;
    create_bank(&f, BANK).await;
    let marker = format!("Alice lives in Berlin. {}", "padding ".repeat(5000));
    let retain = format!("{BANK}/memories");
    let logs = format!("{BANK}/audit-logs");
    success(
        &f,
        Method::POST,
        &retain,
        Some(json!({"items":[{"content":"Disabled audit"}]})),
    )
    .await;
    success(
        &f,
        Method::PATCH,
        &format!("{BANK}/config"),
        Some(json!({"updates":{"audit_log_enabled":true}})),
    )
    .await;
    // Unknown request fields must not escape through audit secrets.
    success(
        &f,
        Method::POST,
        &retain,
        Some(json!({"items":[{"content":marker}],"api_key":"do-not-record"})),
    )
    .await;
    f.store.flush_observability().await.unwrap();
    let listed = success(
        &f,
        Method::GET,
        &format!("{logs}?action=retain&transport=http&limit=999"),
        None,
    )
    .await;
    common::validate_schema("AuditLogListResponse", &listed);
    assert_eq!(listed["total"], 1);
    assert_eq!(listed["limit"], 500);
    let summary = &listed["items"][0];
    assert!(summary.get("request").is_none() && summary.get("response").is_none());
    assert!(summary["duration_ms"].is_number());
    let detail = success(
        &f,
        Method::GET,
        &format!("{logs}/{}", summary["id"].as_str().unwrap()),
        None,
    )
    .await;
    common::validate_schema("AuditLogEntry", &detail);
    assert_eq!(detail["request"]["items"][0]["content"], marker);
    assert_eq!(detail["response"]["items_count"], 1);
    assert!(!detail.to_string().contains("do-not-record"));
    let stats = success(
        &f,
        Method::GET,
        &format!("{logs}/stats?period=1d&action=retain"),
        None,
    )
    .await;
    common::validate_schema("AuditLogStatsResponse", &stats);
    assert_eq!(stats["trunc"], "day");
    assert_eq!(stats["buckets"][0]["actions"]["retain"], 1);
    let empty = success(&f, Method::GET, &format!("{logs}?offset=50"), None).await;
    assert_eq!(empty["total"], 1);
    assert_eq!(empty["items"], json!([]));
    assert_eq!(
        f.request(Method::GET, &format!("{logs}?start_date=wrong"), None)
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    success(&f,Method::PATCH,&format!("{BANK}/config"),Some(json!({"updates":{"memory_defense":{"enabled":true,"rules":[{"on":"sensitive_data","action":"block"}]}}}))).await;
    let secret = format!("ghp_{}", "A".repeat(36));
    let (blocked_status, _, _) = f
        .request(
            Method::POST,
            &retain,
            Some(json!({"items":[{"content":secret}]})),
        )
        .await;
    assert_eq!(blocked_status, StatusCode::UNPROCESSABLE_ENTITY);
    f.store.flush_observability().await.unwrap();
    let defense = success(
        &f,
        Method::GET,
        &format!("{logs}?action=memory_defense"),
        None,
    )
    .await;
    assert_eq!(defense["total"], 1);
    assert_eq!(defense["items"][0]["transport"], "system");
    let after = success(&f, Method::GET, &format!("{logs}?action=retain"), None).await;
    assert_eq!(after["total"], 2);
    let rejected = success(
        &f,
        Method::GET,
        &format!("{logs}/{}", after["items"][0]["id"].as_str().unwrap()),
        None,
    )
    .await;
    assert_eq!(rejected["request"]["_omitted"], true);
    assert!(!rejected.to_string().contains(&secret));
    f.cleanup().await;
}

fn trace(bank: &str, scope: Option<&str>, run: Option<&str>, status: &str) -> LlmRequest {
    let now = Timestamp::now();
    LlmRequest {
        id: Uuid::new_v4(),
        bank_id: Some(bank.into()),
        operation: Some("retain".into()),
        scope: scope.map(str::to_owned),
        trace_id: run.map(str::to_owned),
        span_id: None,
        parent_span_id: None,
        provider: Some("openai".into()),
        model: Some("fixture".into()),
        status: status.into(),
        started_at: now,
        ended_at: Some(now),
        duration_ms: Some(10),
        input_tokens: Some(5),
        output_tokens: Some(2),
        cached_tokens: Some(1),
        total_tokens: Some(7),
        thoughts_tokens: Some(3),
        input: Some(json!({"message":"é".repeat(2500)})),
        output: Some(json!({"response":"ok"})),
        error: None,
        llm_info: serde_json::Map::new(),
        metadata: json!({"document_id":"doc-a","memory_ids":["memory-a"],"source_memory_ids":["source-a"],"otel_trace_id":"abcdef"}).as_object().unwrap().clone(),
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // The same seeded traces exercise pagination, filtering and usage totals.
async fn model_history_preview_group_filter_stats_and_isolation() {
    let f = common::fixture().await;
    create_bank(&f, BANK).await;
    create_bank(&f, "/v1/default/banks/other").await;
    let entries = [
        trace(
            "observed",
            Some("embedding_document"),
            Some("run-a"),
            "success",
        ),
        trace("observed", Some("decision_test"), Some("run-a"), "error"),
        trace("observed", None, None, "success"),
        trace(
            "other",
            Some("embedding_document"),
            Some("run-a"),
            "success",
        ),
    ];
    f.store
        .insert_llm_requests(&Schema::new(&f.schema).unwrap(), &entries)
        .await
        .unwrap();
    let logs = format!("{BANK}/llm-requests");
    let list = success(
        &f,
        Method::GET,
        &format!("{logs}?document_id=doc-a&memory_id=source-a&otel_trace_id=ABCDEF&limit=3"),
        None,
    )
    .await;
    common::validate_schema("LLMRequestListResponse", &list);
    assert_eq!(list["total"], 3);
    assert_eq!(list["retention_days"], 1);
    for entry in list["items"].as_array().unwrap() {
        assert_eq!(entry["input"]["_truncated"], true);
        let preview = entry["input"]["preview"].as_str().unwrap();
        assert!(preview.len() <= 2000 && !preview.contains('\u{fffd}'));
        assert_eq!(entry["output"]["response"], "ok");
    }
    let detail = success(&f, Method::GET, &format!("{logs}/{}", entries[0].id), None).await;
    common::validate_schema("LLMRequestEntry", &detail);
    assert_eq!(detail["input"], entries[0].input.clone().unwrap());
    assert_eq!(
        f.request(Method::GET, &format!("{logs}/{}", entries[3].id), None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        f.request(Method::GET, &format!("{logs}/invalid"), None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    for (kind, total) in [("embedding", 1), ("decision", 1), ("llm", 1), ("rerank", 0)] {
        let value = success(&f, Method::GET, &format!("{logs}?call_type={kind}"), None).await;
        assert_eq!(value["total"], total);
    }
    assert_eq!(
        f.request(Method::GET, &format!("{logs}?call_type=invalid"), None)
            .await
            .0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    for offset in 0..=1 {
        let group = success(
            &f,
            Method::GET,
            &format!("{logs}?group=true&limit=1&offset={offset}"),
            None,
        )
        .await;
        assert_eq!(group["total"], 2);
        let rows = group["items"].as_array().unwrap();
        if rows[0]["trace_id"] == "run-a" {
            assert_eq!(rows.len(), 2);
        } else {
            assert_eq!(rows.len(), 1);
            assert!(rows[0]["trace_id"].is_null());
        }
    }
    let off_end = success(
        &f,
        Method::GET,
        &format!("{logs}?group=true&limit=1&offset=20"),
        None,
    )
    .await;
    assert_eq!(off_end["total"], 2);
    assert_eq!(off_end["items"], json!([]));
    let stats = success(
        &f,
        Method::GET,
        &format!("{logs}/stats?period=1d&split_by=model"),
        None,
    )
    .await;
    common::validate_schema("LLMRequestStatsResponse", &stats);
    assert_eq!(stats["trunc"], "hour");
    let bucket = &stats["buckets"][0];
    assert_eq!(bucket["statuses"], json!({"success":2,"error":1}));
    assert_eq!(bucket["tokens"]["thoughts"], 9);
    assert_eq!(
        bucket["series"]["fixture"],
        json!({"calls":3,"tokens":30,"errors":1,"duration_ms":30})
    );
    let version = success(&f, Method::GET, "/version", None).await;
    assert_eq!(version["api_version"], "1.3.2");
    for key in [
        "llm_trace",
        "document_export_api",
        "document_import_api",
        "file_upload_api",
        "mcp",
    ] {
        assert_eq!(version["features"][key], true, "{key}");
    }
    f.cleanup().await;
}

struct Scoped;
#[async_trait::async_trait]
impl OperationValidator for Scoped {
    async fn resolve_tag_scope(
        &self,
        access: BankAccess<'_>,
    ) -> hs_core::Result<Option<Vec<TagGroup>>> {
        Ok(access
            .ctx
            .extra_headers
            .contains_key("x-test-scope")
            .then(|| {
                vec![TagGroup::Leaf {
                    tags: vec!["private".into()],
                    r#match: TagsMatch::AnyStrict,
                    resolve: TagResolution::Exact,
                }]
            }))
    }
}
#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn scoped_reader_cannot_access_bank_wide_observability() {
    let f = common::fixture_with_extensions(
        |cfg| cfg.extension_passthrough_headers = vec!["x-test-scope".into()],
        ExtensionSet {
            validator: Some(Arc::new(Scoped)),
            ..Default::default()
        },
    )
    .await;
    create_bank(&f, BANK).await;
    for endpoint in [
        "audit-logs",
        "audit-logs/stats",
        "llm-requests",
        "llm-requests/stats",
    ] {
        let response = f
            .router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("{BANK}/{endpoint}"))
                    .header("x-test-scope", "yes")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }
    for endpoint in ["audit-logs", "llm-requests"] {
        assert_eq!(
            f.request(
                Method::GET,
                &format!("/v1/default/banks/missing/{endpoint}"),
                None
            )
            .await
            .0,
            StatusCode::NOT_FOUND
        );
    }
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback MCP"]
#[allow(clippy::too_many_lines)] // One operation spans the MCP transport and durable worker completion.
async fn mcp_and_worker_audit_share_policy_and_committed_outcome() {
    use rmcp::{
        ServiceExt,
        model::CallToolRequestParams,
        transport::{
            StreamableHttpClientTransport,
            streamable_http_client::StreamableHttpClientTransportConfig,
        },
    };
    use std::{future::IntoFuture, time::Duration};
    use tokio_util::sync::CancellationToken;
    let f = common::fixture_with(|c| {
        c.retain_extraction_mode = "chunks".into();
        c.enable_observations = false;
        c.enable_auto_consolidation = false;
        c.audit_log_enabled = true;
        c.audit_log_actions = vec!["retain".into(), "batch_retain".into()];
        c.worker_poll_interval_ms = 20;
        c.maintenance_start_jitter_seconds = 0;
    })
    .await;
    create_bank(&f, BANK).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let uri = format!("http://{}/mcp/observed/", listener.local_addr().unwrap());
    let stop_http = CancellationToken::new();
    let server = tokio::spawn(
        axum::serve(listener, f.router.clone())
            .with_graceful_shutdown(stop_http.clone().cancelled_owned())
            .into_future(),
    );
    let client = ()
        .serve(StreamableHttpClientTransport::from_config(
            StreamableHttpClientTransportConfig::with_uri(uri),
        ))
        .await
        .unwrap();
    let result = client
        .call_tool(
            CallToolRequestParams::new("retain").with_arguments(
                json!({"content":"MCP fixture fact","document_id":"audited"})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
        .await
        .unwrap();
    assert!(!result.is_error.unwrap_or_default());
    let result: Value = serde_json::from_str(&result.content[0].as_text().unwrap().text).unwrap();
    assert_eq!(result["status"], "accepted");
    let op = result["operation_id"].as_str().unwrap();
    let _ = client
        .call_tool(CallToolRequestParams::new("get_bank"))
        .await
        .unwrap();
    client.cancel().await.unwrap();
    stop_http.cancel();
    server.await.unwrap().unwrap();
    let worker = hs_engine::worker::Worker::new(f.engine.clone())
        .unwrap()
        .with_schemas(vec![f.schema.clone()])
        .unwrap();
    let shutdown = CancellationToken::new();
    let (worker_result, done) = tokio::join!(
        Box::pin(worker.run(shutdown.clone())),
        Box::pin(async {
            let done = tokio::time::timeout(Duration::from_secs(20), async {
                loop {
                    let row =
                        success(&f, Method::GET, &format!("{BANK}/operations/{op}"), None).await;
                    if row["status"] == "completed" {
                        break;
                    }
                    assert_ne!(row["status"], "failed", "{row}");
                    tokio::time::sleep(Duration::from_millis(30)).await;
                }
            })
            .await;
            shutdown.cancel();
            done
        })
    );
    worker_result.unwrap();
    done.unwrap();
    f.store.flush_observability().await.unwrap();
    let logs = format!("{BANK}/audit-logs");
    let mcp = success(&f, Method::GET, &format!("{logs}?transport=mcp"), None).await;
    assert_eq!(mcp["total"], 1);
    assert_eq!(mcp["items"][0]["action"], "retain");
    let mcp_entry = success(
        &f,
        Method::GET,
        &format!("{logs}/{}", mcp["items"][0]["id"].as_str().unwrap()),
        None,
    )
    .await;
    assert_eq!(mcp_entry["request"]["content"], "MCP fixture fact");
    assert!(
        mcp_entry["response"]["result"]
            .as_str()
            .unwrap()
            .contains("accepted")
    );
    let system = success(
        &f,
        Method::GET,
        &format!("{logs}?transport=system&action=batch_retain"),
        None,
    )
    .await;
    assert!(system["total"].as_i64().unwrap() > 0, "{system}");
    let system_entry = success(
        &f,
        Method::GET,
        &format!("{logs}/{}", system["items"][0]["id"].as_str().unwrap()),
        None,
    )
    .await;
    assert_eq!(system_entry["response"]["status"], "completed");
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn unavailable_effective_audit_config_does_not_store_unscreened_retain_body() {
    let f = common::fixture_with(|c| {
        c.audit_log_enabled = true;
        c.audit_log_actions = vec!["retain".into()];
    })
    .await;
    create_bank(&f, BANK).await;
    let schema = Schema::new(&f.schema).unwrap();
    let ctx = hs_core::RequestContext::internal(&f.schema);
    ctx.cancel.cancel();
    let mut event = f
        .engine
        .begin_audit(&schema, "observed", "retain", "http", &ctx)
        .await
        .unwrap();
    event.request(&json!({"items":[{"content":"unscreened payload"}]}));
    event.finish("cancelled");
    f.store.flush_observability().await.unwrap();
    let logs = format!("{BANK}/audit-logs");
    let list = success(&f, Method::GET, &logs, None).await;
    assert_eq!(list["total"], 1);
    let entry = success(
        &f,
        Method::GET,
        &format!("{logs}/{}", list["items"][0]["id"].as_str().unwrap()),
        None,
    )
    .await;
    assert_eq!(
        entry["request"],
        json!({"_omitted":true,"reason":"bank configuration unavailable"})
    );
    assert!(!entry.to_string().contains("unscreened payload"));
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn model_embedding_traces_follow_the_committed_bank_incarnation() {
    let f = common::fixture().await;
    let bank = "implicitly-created-model-bank";
    let schema = Schema::new(&f.schema).unwrap();
    assert!(f.store.get_bank(&schema, bank).await.unwrap().is_none());
    let ctx = hs_core::RequestContext {
        schema: Some(f.schema.clone()),
        ..Default::default()
    };
    let scope = hs_store::tags::TagFilter::default();
    let model = f
        .engine
        .create_mental_model(
            bank,
            hs_engine::mental_models::CreateMentalModel {
                id: Some("model".into()),
                name: "Model".into(),
                source_query: "What is the model?".into(),
                content: "Initial document".into(),
                tags: vec![],
                max_tokens: None,
                trigger: None,
            },
            &scope,
            &ctx,
        )
        .await
        .unwrap();
    let identity = f
        .store
        .get_bank(&schema, bank)
        .await
        .unwrap()
        .unwrap()
        .internal_id;
    f.engine
        .update_mental_model(
            bank,
            &model.model.id,
            &hs_engine::mental_models::MentalModelPatch {
                content: Some("Revised document".into()),
                ..Default::default()
            },
            &scope,
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
    f.store.flush_observability().await.unwrap();
    let rows: Vec<(String, Value, Value)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT operation,input,metadata FROM {} WHERE bank_id=$1 ORDER BY started_at",
        schema.qualify("llm_requests")
    )))
    .bind(bank)
    .fetch_all(f.store.pool())
    .await
    .unwrap();
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[0].0, "create_mental_model");
    assert!(rows[0].1.to_string().contains("Initial document"));
    assert_eq!(rows[1].0, "update_mental_model");
    assert!(rows[1].1.to_string().contains("Revised document"));
    assert!(
        rows.iter()
            .all(|(_, _, metadata)| metadata["bank_internal_id"] == json!(identity))
    );
    f.cleanup().await;
}
