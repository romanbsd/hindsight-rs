mod common;
use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode},
};
use common::Fixture;
use hs_core::{
    Result,
    types::{TagGroup, TagResolution, TagsMatch},
};
use hs_engine::ext::{
    BankAccess, ExtensionSet, MemoryReview, OperationValidator, Precheck, ReviewedFact, Validation,
};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tower::ServiceExt;

async fn request(
    f: &Fixture,
    method: Method,
    uri: &str,
    credential: Option<&str>,
    scope: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(key) = credential {
        builder = builder.header("authorization", key);
    }
    if let Some(scope) = scope {
        builder = builder.header("x-test-scope", scope);
    }
    let body = if let Some(body) = body {
        builder = builder.header("content-type", "application/json");
        Body::from(body.to_string())
    } else {
        Body::empty()
    };
    let response = f
        .router
        .clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap();
    let (parts, body) = response.into_parts();
    let bytes = to_bytes(body, 16 * 1024 * 1024).await.unwrap();
    (parts.status, serde_json::from_slice(&bytes).unwrap())
}

async fn initialize(f: &Fixture, key: Option<&str>) -> axum::response::Response {
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri("/mcp/")
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    if let Some(key) = key {
        builder = builder.header("authorization", key);
    }
    let body = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"fixture","version":"1"}}});
    f.router
        .clone()
        .oneshot(builder.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap()
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn reverse_proxy_base_path_preserves_endpoint_authorization_and_schema() {
    let f = common::fixture_with(|config| {
        config.base_path = "/hindsight/service/".into();
        config.tenant_extension = Some("api-key".into());
        config.tenant_api_key = Some("example-credential".into());
    })
    .await;
    for prefix in ["", "/hindsight/service"] {
        let uri = format!("{prefix}/v1/default/banks?limit=2");
        assert_eq!(
            request(&f, Method::GET, &uri, None, None, None).await.0,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            request(
                &f,
                Method::GET,
                &uri,
                Some("Bearer example-credential"),
                None,
                None
            )
            .await
            .0,
            StatusCode::OK
        );
        let (status, spec) = request(
            &f,
            Method::GET,
            &format!("{prefix}/openapi.json"),
            None,
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(spec["servers"], json!([{"url":"/hindsight/service"}]));
        assert_eq!(spec["paths"], hs_api::openapi()["paths"]);
    }
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn tenant_api_key_http_mcp_matrix() {
    for bypass in [false, true] {
        let f = common::fixture_with(|config| {
            config.tenant_extension = Some("api-key".into());
            config.tenant_api_key = Some("example-credential".into());
            config.tenant_mcp_auth_disabled = bypass;
        })
        .await;
        for (credential, valid) in [
            (None, false),
            (Some("Bearer wrong"), false),
            (Some("Bearer example-credential"), true),
            (Some("example-credential"), true),
        ] {
            let (status, body) =
                request(&f, Method::GET, "/v1/default/banks", credential, None, None).await;
            assert_eq!(
                status,
                if valid {
                    StatusCode::OK
                } else {
                    StatusCode::UNAUTHORIZED
                },
                "{body}"
            );
            if !valid {
                assert_eq!(body, json!({"detail":"Invalid API key"}));
            }
            let response = initialize(&f, credential).await;
            let status = response.status();
            if status.is_success() != (valid || bypass) {
                let bytes = to_bytes(response.into_body(), 100_000).await.unwrap();
                panic!(
                    "Unexpected MCP status {status}: {}",
                    String::from_utf8_lossy(&bytes)
                );
            }
        }
        assert_eq!(
            f.request(Method::GET, "/health", None).await.0,
            StatusCode::OK
        );
        f.cleanup().await;
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One fixture verifies lazy provisioning, shared IDs and stateful isolation.
async fn static_keys_lazy_migration_alias_and_session_isolation() {
    let prefix = format!(
        "hs_auth_{}",
        &uuid::Uuid::new_v4().simple().to_string()[..12]
    );
    let f = common::fixture_with(|config| {
        config.tenant_extension =
            Some("hindsight_ext_static_keys_tenant.extension:StaticKeysTenantExtension".into());
        config.tenant_schema_prefix.clone_from(&prefix);
        config.tenant_users = Some("Alice:alice-key,alice:alice-second,bob:bob-key".into());
        config.retain_extraction_mode = "chunks".into();
    })
    .await;
    let alice = format!("{prefix}_alice");
    let bob = format!("{prefix}_bob");
    let exists = |schema: String| async {
        sqlx::query_scalar::<_, bool>("SELECT EXISTS(SELECT 1 FROM pg_namespace WHERE nspname=$1)")
            .bind(schema)
            .fetch_one(f.store.pool())
            .await
            .unwrap()
    };
    assert!(!exists(alice.clone()).await && !exists(bob.clone()).await);
    let bank = "/v1/default/banks/shared";
    for (credential, name) in [
        ("Bearer alice-key", "Alice profile"),
        ("Bearer bob-key", "Bob profile"),
    ] {
        let (status, body) = request(
            &f,
            Method::PUT,
            bank,
            Some(credential),
            None,
            Some(json!({"name":name})),
        )
        .await;
        assert!(status.is_success(), "{body}");
        let (status, body) = request(
            &f,
            Method::POST,
            &format!("{bank}/memories"),
            Some(credential),
            None,
            Some(json!({"items":[{"content":name,"document_id":"same"}]})),
        )
        .await;
        assert!(status.is_success(), "{body}");
    }
    assert!(exists(alice.clone()).await && exists(bob.clone()).await);
    for (credential, own, other) in [
        ("Bearer alice-second", "Alice profile", "Bob profile"),
        ("Bearer bob-key", "Bob profile", "Alice profile"),
    ] {
        let (status, body) = request(
            &f,
            Method::GET,
            "/v1/default/banks",
            Some(credential),
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["banks"][0]["name"], own);
        let (status, body) = request(
            &f,
            Method::GET,
            &format!("{bank}/memories/list"),
            Some(credential),
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.to_string().contains(own));
        assert!(!body.to_string().contains(other));
    }
    let response = initialize(&f, Some("Bearer alice-key")).await;
    if !response.status().is_success() {
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 100_000).await.unwrap();
        panic!(
            "MCP initialization {status}: {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let session = response
        .headers()
        .get("mcp-session-id")
        .expect("stateful session id")
        .clone();
    drop(response);
    let stolen = f
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/mcp/")
                .header("accept", "text/event-stream")
                .header("mcp-session-id", session)
                .header("authorization", "Bearer bob-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stolen.status(), StatusCode::NOT_FOUND);
    for name in [&alice, &bob] {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(name)
        )))
        .execute(f.store.pool())
        .await
        .unwrap();
    }
    f.cleanup().await;
}

struct Policy {
    reviewed: AtomicUsize,
    completed: AtomicUsize,
}
#[async_trait::async_trait]
impl OperationValidator for Policy {
    async fn validate_bank_read(&self, ctx: BankAccess<'_>) -> Validation {
        if ctx
            .ctx
            .extra_headers
            .get("x-test-scope")
            .is_some_and(|value| value == "deny")
        {
            Validation::reject("Bank read denied")
        } else {
            Validation::Accept
        }
    }
    async fn precheck(&self, ctx: Precheck<'_>) -> Validation {
        if ctx
            .access
            .ctx
            .extra_headers
            .get("x-test-scope")
            .is_some_and(|value| value == "deny")
        {
            Validation::reject("Precheck refused retain")
        } else {
            Validation::Accept
        }
    }
    async fn validate_retain(
        &self,
        ctx: BankAccess<'_>,
        _items: &[hs_engine::retain::RetainItem],
    ) -> Validation<Vec<hs_engine::retain::RetainItem>> {
        if ctx.bank == "forbidden" {
            Validation::reject("Retain denied")
        } else {
            Validation::Accept
        }
    }
    async fn resolve_tag_scope(&self, ctx: BankAccess<'_>) -> Result<Option<Vec<TagGroup>>> {
        Ok(ctx
            .ctx
            .extra_headers
            .get("x-test-scope")
            .filter(|scope| *scope == "restricted")
            .map(|_| {
                vec![TagGroup::Leaf {
                    tags: vec!["private:a".into()],
                    r#match: TagsMatch::AnyStrict,
                    resolve: TagResolution::Exact,
                }]
            }))
    }
    async fn resolve_write_tag_scope(&self, ctx: BankAccess<'_>) -> Result<Option<Vec<String>>> {
        Ok(ctx
            .ctx
            .extra_headers
            .get("x-test-scope")
            .filter(|scope| *scope == "restricted")
            .map(|_| vec!["private:a".into()]))
    }
    async fn review_retain_facts(
        &self,
        _ctx: BankAccess<'_>,
        _document: &str,
        facts: &[ReviewedFact<'_>],
    ) -> Result<Option<Vec<MemoryReview>>> {
        self.reviewed.fetch_add(facts.len(), Ordering::SeqCst);
        Ok(Some(
            facts
                .iter()
                .map(|fact| MemoryReview {
                    keep: !fact.text.contains("do not store"),
                    tags: None,
                })
                .collect(),
        ))
    }
    async fn on_retain_complete(
        &self,
        _ctx: BankAccess<'_>,
        _result: &hs_engine::retain::RetainOutcome,
    ) -> Result<()> {
        self.completed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // Verify precheck, retain, review, scope and deletion on one bank.
async fn compiled_policy_validation_review_and_scope() {
    let policy = Arc::new(Policy {
        reviewed: AtomicUsize::new(0),
        completed: AtomicUsize::new(0),
    });
    let f = common::fixture_with_extensions(
        |config| {
            config.retain_extraction_mode = "chunks".into();
            config.extension_passthrough_headers = vec!["x-test-scope".into()];
            config.enable_temporal_retrieval = false;
            config.enable_reranking = false;
        },
        ExtensionSet {
            validator: Some(policy.clone()),
            ..Default::default()
        },
    )
    .await;
    let (status, body) = request(
        &f,
        Method::POST,
        "/v1/default/banks/forbidden/memories",
        None,
        None,
        Some(json!({"items":[{"content":"denied"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body, json!({"detail":"Retain denied"}));
    let path = "/v1/default/banks/scoped/memories";
    let (status, body) = request(
        &f,
        Method::POST,
        path,
        None,
        Some("deny"),
        Some(json!({"unparsed":true})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body, json!({"detail":"Precheck refused retain"}));
    let (status, body) = request(&f, Method::POST, path, None, None, Some(json!({"items":[{"content":"visible memory","document_id":"a","tags":["private:a"]},{"content":"hidden memory","document_id":"b","tags":["private:b"]},{"content":"do not store","document_id":"drop","tags":["private:a"]}]}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = request(
        &f,
        Method::GET,
        &format!("{path}/list"),
        None,
        Some("restricted"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["total"], 1);
    assert!(body.to_string().contains("visible memory"));
    let (status, body) = request(
        &f,
        Method::POST,
        &format!("{path}/recall"),
        None,
        Some("restricted"),
        Some(json!({"query":"memory"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!body.to_string().contains("hidden memory"));
    let (status, _) = request(&f, Method::DELETE, path, None, Some("restricted"), None).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = request(
        &f,
        Method::POST,
        path,
        None,
        Some("restricted"),
        Some(json!({"items":[{"content":"bad scope","tags":["private:b"]}]})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = request(
        &f,
        Method::GET,
        "/v1/default/banks/scoped/documents/b",
        None,
        Some("restricted"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = request(
        &f,
        Method::DELETE,
        "/v1/default/banks/scoped/documents/b",
        None,
        Some("restricted"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = request(
        &f,
        Method::DELETE,
        "/v1/default/banks/scoped/documents/a",
        None,
        Some("restricted"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(policy.reviewed.load(Ordering::SeqCst), 3);
    f.cleanup().await;
    assert_eq!(policy.completed.load(Ordering::SeqCst), 1);
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // Verify redaction, block, partial retain and queued webhook payloads together.
async fn memory_defense_redaction_block_and_durable_events() {
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.memory_defense = Some(
            json!({"enabled":true,"rules":[{"on":"sensitive_data","action":"redact"}]})
                .as_object()
                .unwrap()
                .clone(),
        );
    })
    .await;
    let bank = "/v1/default/banks/defense";
    let (status, body, _) = f
        .request(Method::PUT, bank, Some(json!({"name":"defense"})))
        .await;
    assert!(status.is_success(), "{body}");
    let (status,body,_) = f.request(Method::POST,&format!("{bank}/webhooks"),Some(json!({"url":"https://example.com/hook","event_types":["memory_defense.triggered"]}))).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let secret = format!("ghp_{}", "A".repeat(36));
    let split = format!("ghp_{}\u{0}{}", "A".repeat(18), "A".repeat(18));
    let path = format!("{bank}/memories");
    let (status,body,_) = f.request(Method::POST,&path,Some(json!({"items":[{"content":format!("Credential {split}"),"document_id":"redacted"}]}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = f
        .request(Method::GET, &format!("{bank}/documents/redacted"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        body["original_text"]
            .as_str()
            .unwrap()
            .contains("[REDACTED:github_token]")
    );
    assert!(!body.to_string().contains(&secret));
    let (status, body, _) = f
        .request(
            Method::POST,
            &path,
            Some(json!({"async":true,"items":[{"content":split,"document_id":"queued"}]})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let schema = hs_store::Schema::new(&f.schema).unwrap();
    let payloads: Vec<Value> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT task_payload FROM {} WHERE bank_id='defense' AND task_payload IS NOT NULL",
        schema.qualify("async_operations")
    )))
    .fetch_all(f.store.pool())
    .await
    .unwrap();
    assert!(
        payloads
            .iter()
            .any(|value| value["event"] == "memory_defense.triggered"
                && value["status"] == "redact"
                && value["data"]["hits"][0]["preview"] == "ghp_...AAAA")
    );
    assert!(
        !payloads
            .iter()
            .any(|value| value.to_string().contains(&secret))
    );
    assert!(
        payloads.iter().any(
            |value| value["contents"].as_array().is_some_and(|items| items
                .iter()
                .any(|item| item.to_string().contains("[REDACTED:github_token]")))
        )
    );
    let (status,body,_) = f.request(Method::PATCH,&format!("{bank}/config"),Some(json!({"updates":{"memory_defense":{"enabled":true,"rules":[{"on":"sensitive_data","action":"block"}]}}}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = f
        .request(
            Method::POST,
            &path,
            Some(json!({"items":[{"content":split,"document_id":"blocked"},{"content":secret,"document_id":"blocked-second"}]})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(body["detail"]["violations"][0]["index"], 0);
    assert_eq!(body["detail"]["violations"][1]["index"], 1);
    let block_events: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(DISTINCT task_payload->>'event_id') FROM {} WHERE bank_id='defense' AND task_payload->>'status'='block'",schema.qualify("async_operations")))).fetch_one(f.store.pool()).await.unwrap();
    assert_eq!(block_events, 2);
    assert!(
        f.store
            .get_document(&schema, "defense", "blocked")
            .await
            .unwrap()
            .is_none()
    );
    let (status, body, _) = f.request(Method::POST, &path, Some(json!({"items":[{"content":secret,"document_id":"blocked-again"},{"content":"ordinary text","document_id":"safe"}]}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        f.store
            .get_document(&schema, "defense", "blocked-again")
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        f.store
            .get_document(&schema, "defense", "safe")
            .await
            .unwrap()
            .is_some()
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn knowledge_bank_kind_is_disclosed_only_after_authorization() {
    let f = common::fixture_with_extensions(
        |config| {
            config.enable_kb = true;
            config.extension_passthrough_headers = vec!["x-test-scope".into()];
        },
        ExtensionSet {
            validator: Some(Arc::new(Policy {
                reviewed: AtomicUsize::new(0),
                completed: AtomicUsize::new(0),
            })),
            ..Default::default()
        },
    )
    .await;
    let schema = hs_store::Schema::new(&f.schema).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {} (bank_id,kind) VALUES ('library','knowledge')",
        schema.qualify("banks")
    )))
    .execute(f.store.pool())
    .await
    .unwrap();
    for bank in ["library", "missing"] {
        let (status, body) = request(
            &f,
            Method::GET,
            &format!("/v1/default/banks/{bank}/memories/list"),
            None,
            Some("deny"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert_eq!(body, json!({"detail":"Bank read denied"}));
    }
    let (status, body) = request(
        &f,
        Method::GET,
        "/v1/default/banks/library/memories/list",
        None,
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["detail"],
        "'library' is a knowledge bank; use /v1/default/knowledge-banks/library"
    );
    f.cleanup().await;
}
