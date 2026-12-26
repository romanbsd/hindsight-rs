mod common;

use axum::http::{Method, StatusCode};
use hs_core::types::{TagGroup, TagResolution, TagsMatch};
use hs_engine::ext::{BankAccess, ExtensionSet, OperationValidator, Validation};
use hs_store::Schema;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use uuid::Uuid;

const BASE: &str = "/v1/default/knowledge-banks";
const BANK: &str = "/v1/default/knowledge-banks/library";

#[derive(Default)]
struct KnowledgePolicy {
    linked_denials: AtomicUsize,
}

#[async_trait::async_trait]
impl OperationValidator for KnowledgePolicy {
    async fn validate_knowledge_bank_read(&self, access: BankAccess<'_>) -> Validation {
        if access.bank.starts_with("deny-read") {
            if access.ctx.sub_operation && access.operation == "search_knowledge_bank" {
                assert!(!access.ctx.internal);
                self.linked_denials.fetch_add(1, Ordering::SeqCst);
            }
            return Validation::reject("Knowledge read denied");
        }
        Validation::Accept
    }

    async fn validate_knowledge_bank_write(&self, access: BankAccess<'_>) -> Validation {
        if access.bank.starts_with("deny-write") {
            return Validation::reject("Knowledge write denied");
        }
        Validation::Accept
    }

    async fn validate_create_knowledge_bank(&self, access: BankAccess<'_>) -> Validation {
        if access.bank == "deny-create" {
            return Validation::reject("Knowledge create denied");
        }
        Validation::Accept
    }

    async fn bank_list_scope(
        &self,
        _: &hs_core::RequestContext,
    ) -> hs_core::Result<Option<Vec<String>>> {
        Ok(Some(
            [
                "library",
                "allow-a",
                "allow-b",
                "deny-read",
                "filter-hidden",
                "tag-scoped",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        ))
    }

    async fn filter_bank_list(
        &self,
        _: &hs_core::RequestContext,
        ids: &[String],
    ) -> hs_core::Result<Option<Vec<String>>> {
        assert!(!ids.iter().any(|id| id == "outside-scope"));
        Ok(Some(
            ids.iter()
                .filter(|id| id.as_str() != "filter-hidden")
                .cloned()
                .collect(),
        ))
    }

    async fn resolve_tag_scope(
        &self,
        access: BankAccess<'_>,
    ) -> hs_core::Result<Option<Vec<TagGroup>>> {
        Ok((access.bank == "tag-scoped").then(|| {
            vec![TagGroup::Leaf {
                tags: vec!["private".into()],
                r#match: TagsMatch::AnyStrict,
                resolve: TagResolution::Exact,
            }]
        }))
    }
}

fn model_reply(content: &Value) -> wiremock::ResponseTemplate {
    wiremock::ResponseTemplate::new(200).set_body_json(json!({"id":"fixture","object":"chat.completion","created":0,"model":"fixture","choices":[{"index":0,"message":{"role":"assistant","content":content.to_string()},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}))
}

fn sixty_days() -> Value {
    json!({"call":{"name":"done","arguments":{"answer":"Sixty days.","answer_found":true}}})
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn knowledge_specific_validator_applies_before_kind_and_list_pagination() {
    let f = common::fixture_with_extensions(
        |config| config.kb_embeddings_provider = "text".into(),
        ExtensionSet {
            validator: Some(Arc::new(KnowledgePolicy::default())),
            ..Default::default()
        },
    )
    .await;
    let schema = Schema::new(&f.schema).unwrap();
    for bank in [
        "library",
        "allow-a",
        "allow-b",
        "deny-read",
        "deny-write",
        "filter-hidden",
        "tag-scoped",
        "outside-scope",
    ] {
        f.store.create_knowledge_bank(&schema, bank).await.unwrap();
    }
    for (method, bank, reason) in [
        (Method::GET, "deny-read", "Knowledge read denied"),
        (Method::GET, "deny-read-missing", "Knowledge read denied"),
        (Method::DELETE, "deny-write", "Knowledge write denied"),
        (
            Method::DELETE,
            "deny-write-missing",
            "Knowledge write denied",
        ),
    ] {
        let (status, body, _) = f.request(method, &format!("{BASE}/{bank}"), None).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert_eq!(body["detail"], reason);
    }
    let (status, body, _) = f
        .request(Method::POST, BASE, Some(json!({"bank_id":"deny-create"})))
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body["detail"], "Knowledge create denied");
    assert!(
        f.store
            .get_bank(&schema, "deny-create")
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        f.store
            .get_bank(&schema, "deny-write")
            .await
            .unwrap()
            .is_some()
    );
    for (offset, expected) in [
        (0, vec!["allow-a", "allow-b"]),
        (2, vec!["library"]),
        (3, vec![]),
    ] {
        let (status, body, _) = f
            .request(
                Method::GET,
                &format!("{BASE}?limit=2&offset={offset}"),
                None,
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["total"], 3);
        let ids: Vec<_> = body["banks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bank| bank["bank_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, expected);
    }
    f.cleanup().await;
}

async fn create(f: &common::Fixture) {
    let (status, body, _) = f
        .request(Method::POST, BASE, Some(json!({"bank_id":"library"})))
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["document_count"], 0);
}
async fn request(
    f: &common::Fixture,
    method: Method,
    suffix: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let (status, body, _) = f.request(method, &format!("{BANK}{suffix}"), body).await;
    (status, body)
}
async fn ingest(f: &common::Fixture, items: Value, asynchronous: bool) -> (StatusCode, Value) {
    request(
        f,
        Method::POST,
        "/ingest",
        Some(json!({"items":items,"async":asynchronous})),
    )
    .await
}
#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn knowledge_text_lifecycle_and_scoped_search() {
    let f = common::fixture_with(|config| {
        config.enable_kb = true;
        config.kb_embeddings_provider = "text".into();
    })
    .await;
    create(&f).await;
    let items = json!([{"document_id":"guides/keys","text":"The security page rotates API keys every month.","tags":["safety"]},{"document_id":"billing","text":"Invoices arrive monthly."}]);
    let (status, body) = ingest(&f, items.clone(), false).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body,
        json!({"document_ids":["guides/keys","billing"],"operation_ids":[],"unchanged_document_ids":[]})
    );
    let(status,body)=request(&f,Method::POST,"/search",Some(json!({"query":"security rotates keys","tags":["safety"],"tags_match":"any_strict","trace":true}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["results"].as_array().unwrap().len(), 1);
    let hit = &body["results"][0];
    assert_eq!(hit["document_id"], "guides/keys");
    assert_eq!(
        hit["text"],
        "The security page rotates API keys every month."
    );
    assert_eq!(body["trace"]["hits"][0]["outcome"], "returned");
    assert!(hit.get("score").is_none());
    let url = hit["document_url"].as_str().unwrap();
    let (status, body, _) = f.request(Method::GET, url, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "The security page rotates API keys every month.");
    let (status, body) = ingest(&f, items, false).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["unchanged_document_ids"],
        json!(["guides/keys", "billing"])
    );
    let(status,body)=ingest(&f,json!([{"document_id":"guides/keys","text":"Revoke leaked keys immediately.","tags":["safety"]}]),false).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = request(&f, Method::GET, "/documents/guides%2Fkeys", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["passages"][0]["text"],
        "Revoke leaked keys immediately."
    );
    let (status, body) = request(&f, Method::GET, "/tags?q=saf*", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["items"], json!([{"tag":"safety","count":1}]));
    assert_eq!(
        request(&f, Method::DELETE, "/documents/guides%2Fkeys", None)
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        request(&f, Method::GET, "/documents/guides%2Fkeys", None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    let (status, body) = request(&f, Method::GET, "", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["document_count"], 1);
    let (status, body, _) = f
        .request(Method::GET, "/v1/default/banks/library/documents", None)
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        request(&f, Method::DELETE, "", None).await.0,
        StatusCode::OK
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn shared_text_window_preserves_each_passages_search_terms() {
    let f = common::fixture_with(|config| {
        config.enable_kb = true;
        config.kb_embeddings_provider = "text".into();
        config.kb_embeddings_batch_size = 1;
    })
    .await;
    create(&f).await;
    let (status, body) = ingest(
        &f,
        json!([{
            "document_id":"sections","text":"# First\nAlpha rules.\n\n# Second\nBeta policy."
        }]),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let schema = Schema::new(&f.schema).unwrap();
    let (alpha, beta, windows): (Vec<bool>, Vec<bool>, i64) =
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT array_agg(p.search_vector @@ to_tsquery('simple','alpha') ORDER BY p.idx),
                array_agg(p.search_vector @@ to_tsquery('simple','beta') ORDER BY p.idx),
                count(distinct v.embedding::real[])
         FROM {} p JOIN {} v USING(bank_id,document_id,idx)
         WHERE p.bank_id='library' AND p.document_id='sections' AND v.role='window'",
            schema.qualify("kb_passages"),
            schema.qualify("kb_passage_vectors")
        )))
        .fetch_one(f.store.pool())
        .await
        .unwrap();
    assert_eq!(alpha, [true, false]);
    assert_eq!(beta, [false, true]);
    assert_eq!(windows, 1);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn knowledge_reranking_maps_provider_indices_to_the_sent_documents() {
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "results":[{"index":1,"relevance_score":0.9},{"index":0,"relevance_score":0.1}]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let f = common::fixture_with(|config| {
        config.enable_kb = true;
        config.kb_embeddings_provider = "text".into();
        config.kb_reranker_url = Some(format!("{}/rerank", server.uri()));
        config.kb_reranker_model = Some("fixture".into());
        config.kb_reranker_api_key = Some("fixture".into());
    })
    .await;
    create(&f).await;
    let items = json!([
        {"document_id":"one","text":"Refunds take ten days."},
        {"document_id":"two","text":"Refunds require a receipt."}
    ]);
    let (status, body) = ingest(&f, items, false).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = request(
        &f,
        Method::POST,
        "/search",
        Some(json!({
            "query":"Refunds","enable_reranking":true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let requests = server.received_requests().await.unwrap();
    let sent = requests[0].body_json::<Value>().unwrap();
    assert_eq!(sent["top_n"], 2);
    let hits = body["results"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["text"], sent["documents"][1]);
    assert_eq!(hits[1]["text"], sent["documents"][0]);
    assert_ne!(hits[0]["document_id"], hits[1]["document_id"]);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn knowledge_config_validation_and_durable_ingest_replacement() {
    let f = common::fixture_with(|config| {
        config.enable_kb = true;
        config.kb_embeddings_provider = "text".into();
        config.kb_ingest_child_bytes = 32;
    })
    .await;
    create(&f).await;
    let (status, before) = request(&f, Method::GET, "/config", None).await;
    assert_eq!(status, StatusCode::OK, "{before}");
    assert_eq!(before["overrides"], json!({}));
    let (status, body) = request(
        &f,
        Method::PATCH,
        "/config",
        Some(json!({"updates":{"text_passage_tokens":32}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["overrides"], json!({"text_passage_tokens":32}));
    assert_eq!(
        request(
            &f,
            Method::PATCH,
            "/config",
            Some(json!({"updates":{"embeddings_model":"x"}}))
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    let (status, body) = request(&f, Method::DELETE, "/config", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, before);
    let(status,body)=ingest(&f,json!([{"document_id":"a","text":"old version"},{"document_id":"b","text":"More than thirty-two bytes make another child."}]),true).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let op = body["operation_ids"][0].as_str().unwrap();
    assert_eq!(body["operation_ids"][1], op);
    let (status, detail) = request(&f, Method::GET, &format!("/operations/{op}"), None).await;
    assert_eq!(status, StatusCode::OK, "{detail}");
    assert_eq!(detail["child_operations"].as_array().unwrap().len(), 2);
    let schema = Schema::new(&f.schema).unwrap();
    // Process a newer sync upload before replaying the previous operation.
    let (status, body) = ingest(
        &f,
        json!([{"document_id":"a","text":"The new answer."}]),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let ctx = hs_core::RequestContext {
        schema: Some(f.schema.clone()),
        internal: true,
        ..Default::default()
    };
    let child_ids: Vec<Uuid> = detail["child_operations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["operation_id"].as_str().unwrap().parse().unwrap())
        .collect();
    for child in child_ids {
        let op = f
            .store
            .get_operation(&schema, "library", child)
            .await
            .unwrap()
            .unwrap();
        f.engine
            .run_queued_knowledge_ingest("library", &op, &ctx)
            .await
            .unwrap();
    }
    let (status, body) = request(&f, Method::GET, "/documents/a", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["passages"][0]["text"], "The new answer.");
    let (status, body) = request(&f, Method::GET, "/documents/b", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "ready");
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn knowledge_explicitly_disabled_and_partial_ingest_failure() {
    let f = common::fixture_with(|config| config.enable_kb = false).await;
    assert_eq!(
        f.request(Method::POST, BASE, Some(json!({"bank_id":"library"})))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    f.cleanup().await;
    let f = common::fixture_with(|config| {
        config.enable_kb = true;
        config.kb_embeddings_provider = "text".into();
    })
    .await;
    create(&f).await;
    let (status, body) = ingest(
        &f,
        json!([{"document_id":"same","text":"one"},{"document_id":"same","text":"two"}]),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        request(&f, Method::GET, "/documents/same", None).await.0,
        StatusCode::NOT_FOUND
    );
    let(status,body)=ingest(&f,json!([{"document_id":"good","text":"Useful words"},{"document_id":"empty","text":"  \n "}]),false).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap()
            .contains("1 of 2 documents failed")
    );
    let (status, body) = request(&f, Method::GET, "/documents/empty", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "failed");
    assert_eq!(
        request(&f, Method::GET, "/documents/empty/file", None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        request(&f, Method::GET, "/documents/good", None).await.1["status"],
        "ready"
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn linked_knowledge_is_read_before_reflect_can_finish() {
    use wiremock::{
        Mock, MockServer, Request,
        matchers::{method, path},
    };
    let provider = MockServer::start().await;
    let turns = AtomicUsize::new(0);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &Request| {
            let n = turns.fetch_add(1, Ordering::SeqCst);
            let message = String::from_utf8_lossy(&request.body);
            let args = if n == 0 {
                // A linked knowledge bank must force a recall before offering done.
                assert!(message.contains("recall"));
                json!({"call":{"name":"recall","arguments":{"query":"What is the refund policy?"}}})
            } else {
                assert!(
                    message.contains("authoritative product documentation"),
                    "{message}"
                );
                assert!(
                    message.contains("Refunds accepted within sixty days."),
                    "{message}"
                );
                assert!(
                    !message.contains("Confidential refund exception"),
                    "{message}"
                );
                sixty_days()
            };
            model_reply(&args)
        })
        .expect(2)
        .mount(&provider)
        .await;
    let policy = Arc::new(KnowledgePolicy::default());
    let f=common::fixture_with_extensions(|config|{
        config.enable_kb=true;config.kb_embeddings_provider="text".into();config.enable_temporal_retrieval=false;
        config.enable_reranking=false;config.enable_observations=false;
        config.reflect_llm=serde_json::from_value(json!({"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"})).unwrap();
    },ExtensionSet { validator: Some(policy.clone()), ..Default::default() }).await;
    create(&f).await;
    let (status, body) = ingest(
        &f,
        json!([{"document_id":"refund","text":"Refunds accepted within sixty days."}]),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = f
        .request(Method::POST, BASE, Some(json!({"bank_id":"deny-read"})))
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = f.request(Method::POST, &format!("{BASE}/deny-read/ingest"), Some(json!({"items":[{"document_id":"secret","text":"Confidential refund exception"}],"async":false}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = f
        .request(Method::PUT, "/v1/default/banks/memory", Some(json!({})))
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = f
        .request(
            Method::PATCH,
            "/v1/default/banks/memory/config",
            Some(json!({"updates":{"knowledge_banks":["deny-read","library"]}})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = f
        .request(
            Method::POST,
            "/v1/default/banks/memory/reflect",
            Some(json!({"query":"What is the refund policy?"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["text"], "Sixty days.");
    assert_eq!(policy.linked_denials.load(Ordering::SeqCst), 1);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn remote_knowledge_provider_wire_contracts_for_text_and_image_queries() {
    use wiremock::{
        Mock, MockServer, Request, ResponseTemplate,
        matchers::{method, path},
    };
    for provider_name in ["openai", "gemini", "voyage", "cohere"] {
        let server = MockServer::start().await;
        let route = match provider_name {
            "openai" => "/v1/embeddings",
            "gemini" => "/v1/models/fixture:batchEmbedContents",
            "voyage" => "/v1/multimodalembeddings",
            _ => "/v1/embed",
        };
        Mock::given(method("POST")).and(path(route)).respond_with(move |request:&Request|{
            let body:Value=serde_json::from_slice(&request.body).unwrap();
            let image_request=request.body.windows(13).any(|w|w==b"iVBORw0KGgoAA");
            match provider_name{
                "openai"=>{
                    assert_eq!(body["model"],"fixture");assert_eq!(body["dimensions"],3);
                    if image_request {assert_eq!(body["messages"][0]["content"][1]["type"],"image_url");}
                    else{assert_eq!(body["input"].as_array().unwrap().len(),1);}
                    ResponseTemplate::new(200).set_body_json(json!({"data":[{"index":0,"embedding":[1.,0.,0.]}]}))
                },
                "gemini"=>{
                    assert_eq!(body["requests"][0]["model"],"models/fixture");assert_eq!(body["requests"][0]["outputDimensionality"],3);
                    if image_request{assert_eq!(body["requests"][0]["content"]["parts"][1]["inlineData"]["mimeType"],"image/png");}
                    ResponseTemplate::new(200).set_body_json(json!({"embeddings":[{"values":[1.,0.,0.]}]}))
                },
                "voyage"=>{
                    assert_eq!(body["model"],"fixture");assert_eq!(body["output_dimension"],3);
                    if image_request{assert_eq!(body["inputs"][0]["content"][1]["type"],"image_base64");}
                    ResponseTemplate::new(200).set_body_json(json!({"data":[{"index":0,"embedding":[1.,0.,0.]}]}))
                },
                _=>{
                    assert_eq!(body["model"],"fixture");assert_eq!(body["output_dimension"],3);assert_eq!(body["embedding_types"],json!(["float"]));
                    if image_request{assert_eq!(body["inputs"][0]["content"][1]["type"],"image_url");}
                    ResponseTemplate::new(200).set_body_json(json!({"embeddings":{"float":[[1.,0.,0.]]}}))
                }
            }
        }).expect(3).mount(&server).await;
        let f = common::fixture_with(|config| {
            config.enable_kb = true;
            config.kb_embeddings_provider = provider_name.into();
            config.kb_embeddings_model = Some("fixture".into());
            config.kb_embeddings_base_url = Some(format!("{}/v1", server.uri()));
            config.kb_embeddings_dimensions = Some(3);
            config.kb_embeddings_api_key = Some("fixture".into());
            config.kb_embeddings_modalities = Some(vec!["text".into(), "image".into()]);
        })
        .await;
        create(&f).await;
        let (status, body) = ingest(
            &f,
            json!([{"document_id":"manual","text":"The refund policy applies for sixty days."}]),
            false,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{provider_name}: {body}");
        for query in [
            json!({"query":"refund"}),
            json!({"query":"refund","query_image":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a3ioAAAAASUVORK5CYII="}),
        ] {
            let (status, body) = request(&f, Method::POST, "/search", Some(query)).await;
            assert_eq!(status, StatusCode::OK, "{provider_name}: {body}");
            assert_eq!(body["results"][0]["document_id"], "manual");
        }
        f.cleanup().await;
    }
}

fn text_pdf() -> Vec<u8> {
    use std::io::Write as _;
    let stream = b"BT /F1 24 Tf 40 700 Td (PDF policy is sixty days.) Tj ET";
    let objects=[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n",stream.len()).as_bytes(),stream,b"\nendstream"].concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
    ];
    let mut data = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(data.len());
        writeln!(data, "{} 0 obj", i + 1).unwrap();
        data.extend(obj);
        data.extend(b"\nendobj\n");
    }
    let start = data.len();
    write!(data, "xref\n0 7\n0000000000 65535 f \n").unwrap();
    for offset in offsets {
        writeln!(data, "{offset:010} 00000 n ").unwrap();
    }
    write!(
        data,
        "trailer << /Size 7 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    )
    .unwrap();
    data
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18, loopback and Poppler PDF tools"]
async fn pdf_batches_across_pages_keep_roles_and_ordinals() {
    use wiremock::{Mock, MockServer, Request, ResponseTemplate, matchers::method};
    let server = MockServer::start().await;
    let calls = AtomicUsize::new(0);
    Mock::given(method("POST"))
        .respond_with(move |req: &Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let inputs = body["inputs"].as_array().unwrap();
            let call = calls.fetch_add(1, Ordering::SeqCst);
            // Two pages, four text inputs, then six image bands split at four.
            assert_eq!(inputs.len(), [2, 4, 4, 2][call]);
            let rows = inputs
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    let image = item["content"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|p| p["type"] == "image_base64");
                    assert_eq!(image, call != 1);
                    json!({"index":i,"embedding":[1.,0.,0.]})
                })
                .collect::<Vec<_>>();
            ResponseTemplate::new(200).set_body_json(json!({"data":rows}))
        })
        .expect(4)
        .mount(&server)
        .await;
    let f = common::fixture_with(|config| {
        config.enable_kb = true;
        config.kb_pdf_bands = true;
        config.kb_embeddings_batch_size = 4;
        config.kb_embeddings_provider = "voyage".into();
        config.kb_embeddings_dimensions = Some(3);
        config.kb_embeddings_base_url = Some(server.uri());
        config.kb_embeddings_api_key = Some("fixture".into());
        config.kb_embeddings_modalities = Some(vec!["text".into(), "image".into()]);
    })
    .await;
    create(&f).await;
    let ctx = hs_core::RequestContext {
        schema: Some(f.schema.clone()),
        internal: true,
        ..Default::default()
    };
    f.engine
        .ingest_knowledge(
            "library",
            vec![hs_engine::knowledge::KnowledgeUpload {
                document_id: Some("policy".into()),
                filename: Some("policy.pdf".into()),
                content_type: "application/pdf".into(),
                bytes: text_pdf(),
                tags: Vec::new(),
                strategy: None,
            }],
            false,
            &ctx,
        )
        .await
        .unwrap();
    let schema = Schema::new(&f.schema).unwrap();
    let rows:Vec<(i32,String,i32)>=sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT idx,role,n FROM {} WHERE bank_id='library' AND document_id='policy' ORDER BY idx,role,n",
        schema.qualify("kb_passage_vectors")
    ))).fetch_all(f.store.pool()).await.unwrap();
    let expected = (0..2)
        .flat_map(|idx| {
            [
                ("band", 0),
                ("band", 1),
                ("band", 2),
                ("sentence", 0),
                ("unit", 0),
            ]
            .map(|(role, n)| (idx, role.to_owned(), n))
        })
        .collect::<Vec<_>>();
    assert_eq!(rows, expected);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18, loopback and Poppler PDF tools"]
async fn linked_pdf_picture_is_sent_only_to_vision_capable_reflect() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wiremock::{
        Mock, MockServer, Request,
        matchers::{method, path},
    };
    for vision in [true, false] {
        let provider = MockServer::start().await;
        let turns = AtomicUsize::new(0);
        Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(move |request:&Request|{
            let n=turns.fetch_add(1,Ordering::SeqCst);
            let message=String::from_utf8_lossy(&request.body);
            let args=if n==0{json!({"call":{"name":"recall","arguments":{"query":"What is the PDF policy?"}}})}else{
                assert!(message.contains("PDF policy is sixty days"),"{message}");
                assert_eq!(message.contains("data:image/jpeg;base64,"),vision,"{message}");
                sixty_days()
            };
            model_reply(&args)
        }).expect(2).mount(&provider).await;
        let f=common::fixture_with(|config|{
            config.enable_kb=true;config.kb_embeddings_provider="text".into();config.enable_temporal_retrieval=false;config.enable_reranking=false;config.enable_observations=false;
            config.reflect_llm=serde_json::from_value(json!({"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture","vision":vision})).unwrap();
        }).await;
        create(&f).await;
        let ctx = hs_core::RequestContext {
            schema: Some(f.schema.clone()),
            internal: true,
            ..Default::default()
        };
        f.engine
            .ingest_knowledge(
                "library",
                vec![hs_engine::knowledge::KnowledgeUpload {
                    document_id: Some("policy".into()),
                    filename: Some("policy.pdf".into()),
                    content_type: "application/pdf".into(),
                    bytes: text_pdf(),
                    tags: Vec::new(),
                    strategy: None,
                }],
                false,
                &ctx,
            )
            .await
            .unwrap();
        let (status, body, _) = f
            .request(Method::PUT, "/v1/default/banks/memory", Some(json!({})))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body, _) = f
            .request(
                Method::PATCH,
                "/v1/default/banks/memory/config",
                Some(json!({"updates":{"knowledge_banks":["library"]}})),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body, _) = f
            .request(
                Method::POST,
                "/v1/default/banks/memory/reflect",
                Some(json!({"query":"What is the PDF policy?"})),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["text"], "Sixty days.");
        f.cleanup().await;
    }
}
