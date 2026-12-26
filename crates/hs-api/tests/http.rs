//! Cross-cutting HTTP compatibility against PostgreSQL 18.
mod common;

use axum::http::{Method, StatusCode};
use serde_json::json;

use common::validate_schema;

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn health_headers_and_metrics_share_the_server_router() {
    let f = common::fixture().await;
    let (status, body, headers) = f.request(Method::GET, "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["database"], "connected");
    assert!(headers.contains_key("x-request-id"));
    let (status, body, _) = f.request(Method::GET, "/health/live", None).await;
    assert_eq!(status, StatusCode::OK);
    validate_schema("LivenessResponse", &body);
    let (status, body, _) = f.request(Method::GET, "/v1/version", None).await;
    assert_eq!(status, StatusCode::OK);
    validate_schema("VersionResponse", &body);
    let (status, body, _) = f.request(Method::GET, "/metrics", None).await;
    assert_eq!(status, StatusCode::OK);
    let metrics = body.as_str().unwrap();
    assert!(metrics.contains("hindsight_http_requests_total"));
    assert!(metrics.contains("hindsight_http_duration_seconds_bucket"));
    assert!(metrics.contains("hindsight_http_requests_in_progress"));
    assert!(metrics.contains("endpoint=\"/health\""));
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn process_buffer_budget_rejects_oversized_work_and_releases_admission() {
    let fixture = common::fixture_with(|config| config.process_buffer_budget_mb = 1).await;
    let (status, _, _) = fixture
        .request(
            Method::PUT,
            "/v1/default/banks/buffer-test",
            Some(json!({"name":"x".repeat(1024 * 1024 + 1)})),
        )
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let ctx = hs_core::RequestContext::default();
    let reservation = fixture
        .engine
        .reserve_buffers(1024 * 1024, None, &ctx)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        fixture
            .engine
            .reserve_buffers(1, Some(std::time::Duration::ZERO), &ctx)
            .await,
        Err(hs_core::Error::Overloaded(_))
    ));
    drop(reservation);
    // D-116: a job larger than the whole budget cannot succeed on retry.
    assert!(matches!(
        fixture
            .engine
            .reserve_buffers(1024 * 1024 + 1, None, &ctx)
            .await,
        Err(hs_core::Error::BadRequest(_))
    ));
    assert!(matches!(
        fixture
            .engine
            .reserve_buffers(1024 * 1024 + 1, Some(std::time::Duration::ZERO), &ctx)
            .await,
        Err(hs_core::Error::Overloaded(_))
    ));
    let (status, _, _) = fixture
        .request(
            Method::PUT,
            "/v1/default/banks/buffer-test",
            Some(json!({"name":"Small"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    fixture.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn upload_admission_uses_each_registered_multipart_limit() {
    use axum::{body::Body, http::Request};
    use tower::ServiceExt as _;
    let f = common::fixture_with(|c| {
        c.process_buffer_budget_mb = 130;
        c.enable_document_import_api = true;
        c.enable_document_export_api = true;
    })
    .await;
    let bank = "/v1/default/banks/upload-test";
    let (status, _, _) = f
        .request(Method::PUT, bank, Some(json!({"name":"Upload"})))
        .await;
    assert_eq!(status, StatusCode::OK);
    for suffix in ["transfer/import", "document-transfer"] {
        // Unknown length, enough room for 128 MiB plus framing. A missing
        // archive reaches multipart validation instead of failing admission.
        let body = Body::from_stream(Body::from("--x--\r\n").into_data_stream());
        let response = f
            .router
            .clone()
            .oneshot(
                Request::post(format!("{bank}/{suffix}"))
                    .header("Content-Type", "multipart/form-data; boundary=x")
                    .body(body)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(matches!(
            response.status(),
            StatusCode::UNPROCESSABLE_ENTITY | StatusCode::BAD_REQUEST
        ));
    }
    let (status, body, _) = f
        .request(
            Method::POST,
            &format!("{bank}/document-transfer/export"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("256 MiB"), "{body}");
    let schema = hs_store::Schema::new(&f.schema).unwrap();
    let total: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {} WHERE operation_type='export_documents'",
        schema.qualify("async_operations")
    )))
    .fetch_one(f.store.pool())
    .await
    .unwrap();
    assert_eq!(total, 0);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn input_errors_and_ignored_parameters_match_fastapi_shape() {
    let f = common::fixture().await;
    let path = "/v1/default/banks/transport-test";
    let (status, body, headers) = f
        .request(
            Method::PUT,
            &format!("{path}?extra_query=ignored"),
            Some(json!({"name":"Test","extra_body":true})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    validate_schema("BankProfileResponse", &body);
    let ignored = headers["x-ignored-params"].to_str().unwrap();
    assert_eq!(ignored, "extra_body,extra_query");
    let (status, body, _) = f
        .request(Method::GET, "/v1/default/banks?limit=invalid", None)
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(body["detail"][0]["loc"], json!(["query", "limit"]));
    let (status, body, _) = f
        .request(
            Method::POST,
            &format!("{path}/memories/recall"),
            Some(json!({})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(body["detail"][0]["loc"], json!(["body", "query"]));
    let (status, body, _) = f.request(Method::GET, "/nonexistent", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body, json!({"detail":"Not Found"}));
    let (status, body, _) = f
        .request(Method::GET, &format!("{path}/profile"), None)
        .await;
    assert_eq!(status, StatusCode::GONE, "{body}");
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn dry_run_chunks_preview_persists_nothing() {
    let f = common::fixture().await;
    let bank = "/v1/default/banks/preview-only";
    let (status,body,_)=f.request(Method::POST,&format!("{bank}/memories/dry-run-extract"),Some(json!({"content":"Preview this material","retain_extraction_mode":"chunks","retain_chunk_size":10}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    validate_schema("DryRunExtractionResult", &body);
    assert!(body["chunks"].as_array().unwrap().len() > 1);
    assert_eq!(body["usage"]["total_tokens"], 0);
    assert!(
        f.store
            .get_bank(&hs_store::Schema::new(&f.schema).unwrap(), "preview-only")
            .await
            .unwrap()
            .is_none()
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn gzip_cors_and_body_limit_are_enforced() {
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;
    let f = common::fixture_with(|config| {
        config.gzip_min_size = 0;
        config.http_max_body_size = 64;
        config.http_cors_origins = vec!["https://ui.example.test".into()];
    })
    .await;
    let res = f
        .router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/version")
                .header("accept-encoding", "gzip")
                .header("origin", "https://ui.example.test")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.headers()["content-encoding"], "gzip");
    assert_eq!(
        res.headers()["access-control-allow-origin"],
        "https://ui.example.test"
    );
    let res = f
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/v1/default/banks")
                .header("origin", "https://ui.example.test")
                .header("access-control-request-method", "GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        res.headers()["access-control-allow-origin"],
        "https://ui.example.test"
    );
    let (status, body, _) = f
        .request(
            Method::POST,
            "/v1/default/banks/limited/memories",
            Some(json!({"items":[{"content":"x".repeat(80)}]})),
        )
        .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
    assert!(body["detail"].is_string());
    f.cleanup().await;
}
