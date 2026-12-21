mod common;

use axum::{
    body::Body,
    http::{HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode},
};
use hs_engine::ext::{BankAccess, ExtensionSet, OperationValidator, Validation};
use rmcp::{
    RoleClient, ServiceExt,
    model::{CallToolRequestParams, Tool},
    service::RunningService,
    transport::{
        StreamableHttpClientTransport, streamable_http_client::StreamableHttpClientTransportConfig,
    },
};
use serde_json::{Value, json};
use std::{collections::HashMap, future::IntoFuture};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt as _;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path},
};

fn reflect_mock_reply(request: &wiremock::Request, finished: &Value) -> ResponseTemplate {
    let body: Value = request.body_json().unwrap();
    let mut reply = finished.clone();
    if body["response_format"]["json_schema"]["name"] == "recall" {
        reply["choices"][0]["message"] =
            json!({"role":"assistant","content":json!({"query":"compiler"}).to_string()});
        reply["choices"][0]["finish_reason"] = json!("stop");
    }
    ResponseTemplate::new(200).set_body_json(reply)
}

async fn server(
    fixture: &common::Fixture,
) -> (
    String,
    CancellationToken,
    tokio::task::JoinHandle<std::io::Result<()>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let uri = format!("http://{}", listener.local_addr().unwrap());
    let cancel = CancellationToken::new();
    let task = tokio::spawn(
        axum::serve(listener, fixture.router.clone())
            .with_graceful_shutdown(cancel.clone().cancelled_owned())
            .into_future(),
    );
    (uri, cancel, task)
}
async fn connect(
    uri: String,
    token: Option<&str>,
    bank: Option<&str>,
) -> RunningService<RoleClient, ()> {
    let mut config = StreamableHttpClientTransportConfig::with_uri(uri);
    if let Some(token) = token {
        config = config.auth_header(token);
    }
    if let Some(bank) = bank {
        config = config.custom_headers(HashMap::from([(
            HeaderName::from_static("x-bank-id"),
            HeaderValue::from_str(bank).unwrap(),
        )]));
    }
    ().serve(StreamableHttpClientTransport::from_config(config))
        .await
        .unwrap()
}
async fn call(client: &RunningService<RoleClient, ()>, name: &str, args: Value) -> (Value, bool) {
    let result = client
        .call_tool(
            CallToolRequestParams::new(name.to_owned())
                .with_arguments(args.as_object().unwrap().clone()),
        )
        .await
        .unwrap();
    let body: Value = serde_json::from_str(&result.content[0].as_text().unwrap().text).unwrap();
    if let Some(structured) = result.structured_content {
        assert_eq!(structured, body);
    }
    (body, result.is_error.unwrap_or_default())
}
async fn successful(client: &RunningService<RoleClient, ()>, name: &str, args: Value) -> Value {
    let (body, failed) = call(client, name, args).await;
    assert!(!failed, "{name}: {body}");
    body
}

struct McpPolicy;
#[async_trait::async_trait]
impl OperationValidator for McpPolicy {
    async fn validate_bank_write(&self, access: BankAccess<'_>) -> Validation {
        if access.bank == "denied" {
            Validation::reject("Bank write denied")
        } else {
            Validation::Accept
        }
    }

    async fn bank_list_scope(
        &self,
        _: &hs_core::RequestContext,
    ) -> hs_core::Result<Option<Vec<String>>> {
        Ok(Some(vec![
            "visible-alias".into(),
            "filtered".into(),
            "post-filtered".into(),
        ]))
    }

    async fn filter_bank_list(
        &self,
        _: &hs_core::RequestContext,
        ids: &[String],
    ) -> hs_core::Result<Option<Vec<String>>> {
        Ok(Some(
            ids.iter()
                .filter(|id| id.as_str() != "post-filtered")
                .cloned()
                .collect(),
        ))
    }

    async fn filter_mcp_tools(
        &self,
        access: BankAccess<'_>,
        _: &[&str],
    ) -> hs_core::Result<Option<Vec<String>>> {
        Ok((access.bank == "filtered").then(|| vec!["get_bank".into()]))
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector and loopback"]
async fn compiled_policy_filters_mcp_tools_and_authorizes_explicit_banks() {
    let fixture = common::fixture_with_extensions(
        |_| {},
        ExtensionSet {
            validator: Some(std::sync::Arc::new(McpPolicy)),
            ..Default::default()
        },
    )
    .await;
    for bank in ["visible", "filtered", "post-filtered", "outside"] {
        let (status, body, _) = fixture
            .request(
                Method::PUT,
                &format!("/v1/default/banks/{bank}"),
                Some(json!({"name":bank})),
            )
            .await;
        assert!(status.is_success(), "{body}");
    }
    let (status, _, _) = fixture
        .request(
            Method::POST,
            "/v1/default/banks/visible/aliases",
            Some(json!({"alias":"visible-alias"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let (uri, stop, task) = server(&fixture).await;
    let client = connect(format!("{uri}/mcp/"), None, Some("visible")).await;
    let banks = successful(&client, "list_banks", json!({})).await;
    assert_eq!(banks["total"], 3);
    let mut ids: Vec<_> = banks["banks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|bank| bank["bank_id"].as_str().unwrap())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, ["filtered", "visible"]);
    let scoped = connect(format!("{uri}/mcp/filtered/"), None, None).await;
    let tools = scoped.list_tools(None).await.unwrap().tools;
    assert_eq!(
        tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>(),
        ["get_bank"]
    );
    assert_eq!(
        successful(&scoped, "get_bank", json!({})).await["bank_id"],
        "filtered"
    );
    assert!(
        scoped
            .call_tool(CallToolRequestParams::new("sync_retain"))
            .await
            .is_err()
    );
    assert!(
        client
            .call_tool(
                CallToolRequestParams::new("sync_retain").with_arguments(
                    json!({"bank_id":"filtered","content":"blocked"})
                        .as_object()
                        .unwrap()
                        .clone()
                )
            )
            .await
            .is_err()
    );
    let (body, failed) = call(
        &client,
        "sync_retain",
        json!({"bank_id":"denied","content":"blocked"}),
    )
    .await;
    assert!(
        failed && body.to_string().contains("Bank write denied"),
        "{body}"
    );
    scoped.cancel().await.unwrap();
    client.cancel().await.unwrap();
    stop.cancel();
    fixture.cleanup().await;
    task.await.unwrap().unwrap();
}

fn assert_catalog(mode: &str, tools: &[Tool], instructions: Option<&str>) {
    let reference: Value =
        serde_json::from_str(include_str!("../../../docs/reference/mcp-tools.json")).unwrap();
    let expected = reference[mode]
        .as_array()
        .unwrap()
        .iter()
        .filter(|tool| {
            let name = tool["name"].as_str().unwrap();
            !name.contains("knowledge_")
                && !matches!(name, "list_sessions" | "search_sessions" | "get_session")
        })
        .collect::<Vec<_>>();
    assert_eq!(tools.len(), expected.len());
    for (actual, expected) in tools.iter().zip(expected) {
        let mut expected = expected.clone();
        if let Some(instructions) = instructions
            && matches!(actual.name.as_ref(), "retain" | "recall")
        {
            expected["description"] = json!(format!(
                "{}\n\nAdditional instructions: {instructions}",
                expected["description"].as_str().unwrap()
            ));
        }
        let actual = serde_json::to_value(actual).unwrap();
        for field in [
            "name",
            "description",
            "inputSchema",
            "outputSchema",
            "annotations",
        ] {
            assert_eq!(
                actual[field], expected[field],
                "{} {field}",
                expected["name"]
            );
        }
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector and loopback"]
#[allow(clippy::too_many_lines)] // Single MCP lifecycle with a live schema and mock provider.
async fn tool_catalog_and_engine_lifecycle() {
    let provider = MockServer::start().await;
    let reply = json!({"id":"fixture","object":"chat.completion","created":0,"model":"fixture","choices":[{"index":0,"message":{"role":"assistant","content":json!({"call":{"name":"done","arguments":{"answer":"Stored fact.","answer_found":true}}}).to_string()},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}});
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &wiremock::Request| reflect_mock_reply(request, &reply))
        .expect(2)
        .mount(&provider)
        .await;
    let fixture = common::fixture_with(|config| {
        config.enable_kb=false;
        config.mcp_instructions = Some("  Prefer concise facts.  ".into());
        config.retain_extraction_mode = "chunks".into();
        config.enable_observations = false;
        config.enable_temporal_retrieval = false;
        config.enable_reranking = false;
        config.reflect_llm = serde_json::from_value(json!({"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"})).unwrap();
    }).await;
    let (uri, stop, task) = server(&fixture).await;
    let client = connect(format!("{uri}/mcp/"), None, Some("work")).await;
    assert_catalog(
        "multi",
        &client.list_tools(None).await.unwrap().tools,
        Some("Prefer concise facts."),
    );
    let kb = connect(format!("{uri}/mcp/kb/work/"), None, None).await;
    assert_eq!(kb.list_tools(None).await.unwrap().tools, [] as [Tool; 0]);
    kb.cancel().await.unwrap();
    let profile = successful(
        &client,
        "create_bank",
        json!({"bank_id":"work","name":"Work"}),
    )
    .await;
    assert_eq!(profile["bank_id"], "work");
    let profile = successful(&client, "update_bank", json!({"bank_id":"work","config_updates":{"mcp_server_instructions":"Work instructions","default_timezone":"America/New_York"}})).await;
    assert_eq!(profile["name"], "Work");
    assert_eq!(
        successful(&client, "get_bank", json!({})).await["bank_id"],
        "work"
    );
    assert_eq!(
        successful(&client, "list_banks", json!({"query":"work"})).await["total"],
        1
    );
    let single = connect(format!("{uri}/mcp/work/"), None, Some("other")).await;
    assert_eq!(
        single.peer_info().unwrap().instructions.as_deref(),
        Some("Work instructions")
    );
    assert_catalog(
        "single",
        &single.list_tools(None).await.unwrap().tools,
        Some("Prefer concise facts."),
    );
    let (bad, failed) = call(&single, "get_bank", json!({"bank_id":"other"})).await;
    assert!(failed && bad.get("error").is_some());
    let queued = successful(
        &client,
        "retain",
        json!({"content":"queued","document_id":"pending"}),
    )
    .await;
    assert_eq!(queued["status"], "accepted");
    let operation_id = queued["operation_id"].clone();
    assert!(operation_id.is_string());
    assert_eq!(
        successful(
            &client,
            "get_operation",
            json!({"operation_id":operation_id})
        )
        .await["status"],
        "pending"
    );
    assert!(
        successful(&single, "list_operations", json!({})).await["total"]
            .as_u64()
            .unwrap()
            >= 1
    );
    successful(
        &single,
        "cancel_operation",
        json!({"operation_id":operation_id}),
    )
    .await;
    let retained = successful(&single, "sync_retain", json!({"content":"Rust memory fact.","context":"same context","timestamp":"2025-01-01T12:00:00Z","tags":["team"],"document_id":"doc/part"})).await;
    assert_eq!(retained["status"], "completed");
    let memory_id = retained["memory_ids"][0].clone();
    assert!(memory_id.is_string());
    assert_eq!(
        successful(&client, "get_memory", json!({"memory_id":memory_id})).await["id"],
        memory_id
    );
    assert_eq!(
        successful(&single, "list_memories", json!({"tags":["team"]})).await["total"],
        1
    );
    let recall = successful(
        &client,
        "recall",
        json!({"query":"Rust memory","tags":["team"],"include_chunks":true}),
    )
    .await;
    assert_eq!(recall["results"][0]["id"], memory_id);
    assert_eq!(recall["results"][0]["fact_type"], "world");
    assert_eq!(recall["results"][0]["context_ref"], "c1");
    assert!(recall["results"][0].get("context").is_none());
    assert_eq!(recall["contexts"]["c1"], "same context");
    assert_eq!(
        recall["results"][0]["mentioned_at"],
        "2025-01-01T07:00:00-05:00"
    );
    assert_eq!(
        successful(&single, "reflect", json!({"query":"What do we know?"})).await["text"],
        "Stored fact."
    );
    assert_eq!(
        successful(&client, "list_documents", json!({})).await["total"],
        1
    );
    assert_eq!(
        successful(&client, "get_document", json!({"document_id":"doc/part"})).await["id"],
        "doc/part"
    );
    assert_eq!(
        successful(&client, "list_tags", json!({})).await["total"],
        1
    );
    assert_eq!(
        successful(&client, "get_bank_stats", json!({})).await["total_nodes"],
        1
    );
    let edited = successful(
        &client,
        "update_memory",
        json!({"memory_id":memory_id,"text":"Corrected Rust memory."}),
    )
    .await;
    assert_eq!(edited["text"], "Corrected Rust memory.");
    let invalidated = successful(
        &single,
        "invalidate_memory",
        json!({"memory_id":memory_id,"reason":"MCP correction"}),
    )
    .await;
    assert_eq!(invalidated["state"], "invalidated");
    let restored = successful(
        &single,
        "invalidate_memory",
        json!({"memory_id":memory_id,"restore":true}),
    )
    .await;
    assert_eq!(restored["text"], "Corrected Rust memory.");
    assert_eq!(restored["state"], "valid");
    assert_eq!(
        successful(
            &client,
            "update_document",
            json!({"document_id":"doc/part","tags":["curated"]}),
        )
        .await,
        json!({"status":"updated","document_id":"doc/part"})
    );
    assert_eq!(
        successful(&client, "get_document", json!({"document_id":"doc/part"})).await["tags"],
        json!(["curated"])
    );
    let directive = successful(
        &client,
        "create_directive",
        json!({"name":"Guidance","content":"Use facts"}),
    )
    .await;
    assert_eq!(
        successful(&single, "list_directives", json!({})).await["total"],
        1
    );
    successful(
        &single,
        "delete_directive",
        json!({"directive_id":directive["id"]}),
    )
    .await;
    let model = successful(
        &client,
        "create_mental_model",
        json!({"name":"Model","source_query":"Rust","mental_model_id":"model"}),
    )
    .await;
    assert_eq!(model["status"], "created");
    assert_eq!(
        successful(
            &single,
            "get_mental_model",
            json!({"mental_model_id":"model"})
        )
        .await["id"],
        "model"
    );
    successful(
        &single,
        "update_mental_model",
        json!({"mental_model_id":"model","trigger":{"refresh_cron":"0 3 * * *"}}),
    )
    .await;
    assert_eq!(
        successful(&single, "list_mental_models", json!({})).await["total"],
        1
    );
    successful(&single, "search_mental_models", json!({"query":"Model"})).await;
    successful(
        &single,
        "refresh_mental_model",
        json!({"mental_model_id":"model"}),
    )
    .await;
    successful(
        &single,
        "clear_mental_model",
        json!({"mental_model_id":"model"}),
    )
    .await;
    successful(
        &single,
        "delete_mental_model",
        json!({"mental_model_id":"model"}),
    )
    .await;
    let folder = successful(&single, "create_page_folder", json!({"name":"Folder"})).await;
    let page = successful(
        &single,
        "create_page",
        json!({"name":"Page","source_query":"Rust","parent_id":folder["id"]}),
    )
    .await;
    let tree = successful(&single, "get_knowledge_base_tree", json!({})).await;
    assert_eq!(tree["roots"][0]["id"], folder["id"]);
    assert_eq!(
        successful(&single, "get_page", json!({"page_id":page["page_id"]})).await["id"],
        page["page_id"]
    );
    successful(&single, "search_pages", json!({"query":"Page"})).await;
    successful(
        &single,
        "update_page_node",
        json!({"name":"Renamed","node_id":page["page_id"],"parent_id":"root"}),
    )
    .await;
    successful(
        &single,
        "delete_page_node",
        json!({"node_id":page["page_id"]}),
    )
    .await;
    successful(&single, "delete_page_node", json!({"node_id":folder["id"]})).await;
    successful(
        &single,
        "delete_document",
        json!({"document_id":"doc/part"}),
    )
    .await;
    successful(&single, "clear_memories", json!({})).await;
    successful(&single, "delete_bank", json!({})).await;
    single.cancel().await.unwrap();
    client.cancel().await.unwrap();
    stop.cancel();
    fixture.cleanup().await;
    task.await.unwrap().unwrap();
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector and loopback"]
#[allow(clippy::too_many_lines)] // Combine transport authentication and both levels of policy.
async fn stateless_auth_and_allowlists() {
    let fixture = common::fixture_with(|config| {
        config.mcp_stateless = true;
        config.mcp_prefix = "/custom/mcp".into();
        config.mcp_auth_token = Some("fixture-secret".into());
        config.mcp_enabled_tools = Some(vec![
            "get_bank".into(),
            "create_bank".into(),
            "update_bank".into(),
            "get_knowledge_base_tree".into(),
        ]);
    })
    .await;
    let (uri, stop, task) = server(&fixture).await;
    let raw = |headers: HeaderMap| {
        let mut req = Request::builder().method(Method::POST).uri("/custom/mcp/")
            .header("content-type","application/json").header("accept","application/json, text/event-stream")
            .body(Body::from(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}).to_string())).unwrap();
        req.headers_mut().extend(headers);
        req
    };
    let response = fixture
        .router
        .clone()
        .oneshot(raw(HeaderMap::new()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(response.headers()["www-authenticate"], "Bearer");
    let mut headers = HeaderMap::new();
    headers.insert("authorization", HeaderValue::from_static("Bearer wrong"));
    let response = fixture
        .router
        .clone()
        .oneshot(raw(headers.clone()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        response.headers()["www-authenticate"],
        "Bearer error=\"invalid_token\""
    );
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer fixture-secret"),
    );
    headers.insert(
        "origin",
        HeaderValue::from_static("https://untrusted.example"),
    );
    let response = fixture.router.clone().oneshot(raw(headers)).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let client = connect(format!("{uri}/custom/mcp/"), Some("fixture-secret"), None).await;
    successful(&client, "create_bank", json!({"bank_id":"limited"})).await;
    successful(&client,"update_bank",json!({"bank_id":"limited","config_updates":{"mcp_enabled_tools":["get_knowledge_base_tree"]}})).await;
    let scoped = connect(
        format!("{uri}/custom/mcp/limited/"),
        Some("fixture-secret"),
        None,
    )
    .await;
    let tools = scoped.list_tools(None).await.unwrap().tools;
    assert_eq!(
        tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>(),
        vec!["get_page_tree"]
    );
    successful(&scoped, "get_knowledge_base_tree", json!({})).await;
    assert!(
        scoped
            .call_tool(CallToolRequestParams::new("get_bank"))
            .await
            .is_err()
    );
    assert!(
        client
            .call_tool(
                CallToolRequestParams::new("get_bank")
                    .with_arguments(json!({"bank_id":"limited"}).as_object().unwrap().clone())
            )
            .await
            .is_err()
    );
    let (status, _, _) = fixture
        .request(
            Method::POST,
            "/v1/default/banks/limited/aliases",
            Some(json!({"alias":"limited-alias"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    assert!(
        client
            .call_tool(
                CallToolRequestParams::new("get_bank").with_arguments(
                    json!({"bank_id":"limited-alias"})
                        .as_object()
                        .unwrap()
                        .clone()
                )
            )
            .await
            .is_err()
    );
    scoped.cancel().await.unwrap();
    client.cancel().await.unwrap();
    stop.cancel();
    fixture.cleanup().await;
    task.await.unwrap().unwrap();
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector and loopback"]
async fn default_bank_alias_and_disabled_mount() {
    let fixture = common::fixture().await;
    let (uri, stop, task) = server(&fixture).await;
    let client = connect(format!("{uri}/mcp/"), None, None).await;
    successful(&client, "create_bank", json!({"bank_id":"default"})).await;
    successful(&client, "create_bank", json!({"bank_id":"canonical"})).await;
    assert_eq!(
        successful(&client, "get_bank", json!({})).await["bank_id"],
        "default"
    );
    for alias in ["shortcut", "alternate"] {
        let (status, body, _) = fixture
            .request(
                Method::POST,
                "/v1/default/banks/canonical/aliases",
                Some(json!({"alias":alias})),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
    }
    let single = connect(format!("{uri}/mcp/shortcut/"), None, Some("default")).await;
    assert_eq!(
        successful(&single, "get_bank", json!({})).await["bank_id"],
        "canonical"
    );
    let multi = connect(format!("{uri}/mcp/"), None, Some("shortcut")).await;
    assert_eq!(
        successful(&multi, "get_bank", json!({})).await["bank_id"],
        "canonical"
    );
    for bank in ["shortcut", "canonical", "alternate"] {
        assert_eq!(
            successful(&multi, "get_bank", json!({"bank_id":bank})).await["bank_id"],
            "canonical"
        );
    }
    assert_eq!(
        successful(&multi, "get_bank", json!({"bank_id":"default"})).await["bank_id"],
        "default"
    );
    client.cancel().await.unwrap();
    single.cancel().await.unwrap();
    multi.cancel().await.unwrap();
    stop.cancel();
    fixture.cleanup().await;
    task.await.unwrap().unwrap();
    let disabled = common::fixture_with(|config| config.mcp_enabled = false).await;
    let (status, _, _) = disabled
        .request(Method::POST, "/mcp/", Some(json!({})))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    disabled.cleanup().await;
}

fn normalize_trace(value: &mut Value) {
    for name in ["tool_trace", "llm_trace"] {
        for item in value[name].as_array_mut().into_iter().flatten() {
            if let Some(item) = item.as_object_mut() {
                item.remove("started_at_ms");
                item.remove("duration_ms");
            }
        }
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector and loopback"]
async fn trace_only_preserves_directives_and_provider_inputs() {
    use std::time::Instant;
    let provider = MockServer::start().await;
    let done =
        json!({"answer":"The compiler is Rust [f1].","answer_found":false,"memory_ids":["f1"]})
            .to_string();
    let recall = json!({"query":"compiler","max_tokens":12000}).to_string();
    let reply = json!({
        "id":"fixture","object":"chat.completion","created":0,"model":"fixture",
        "choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
            {"id":"done","type":"function","function":{"name":"done","arguments":done}},
            {"id":"recall","type":"function","function":{"name":"recall","arguments":recall}}
        ]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}
    });
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &wiremock::Request| reflect_mock_reply(request, &reply))
        .mount(&provider)
        .await;
    let fixture = common::fixture_with(|config| {
        config.mcp_stateless = true;
        config.retain_extraction_mode = "chunks".into();
        config.enable_observations = false;
        config.enable_temporal_retrieval = false;
        config.enable_reranking = false;
        config.reflect_llm = serde_json::from_value(json!({"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"})).unwrap();
    }).await;
    let (uri, stop, task) = server(&fixture).await;
    let client = connect(format!("{uri}/mcp/trace/"), None, None).await;
    let retained = successful(
        &client,
        "sync_retain",
        json!({"content":"The compiler is Rust.","context":"compiler"}),
    )
    .await;
    successful(
        &client,
        "create_directive",
        json!({"name":"Use facts","content":"Use retrieved facts."}),
    )
    .await;
    for n in 0..20 {
        successful(&client,"sync_retain",json!({"content":format!("The compiler uses Rust, detail {n}. {}", "fact ".repeat(60))})).await;
    }
    let full_args = json!({"query":"Compiler","include_trace":true,"include_based_on":true});
    let trace_args = json!({"query":"Compiler","include_trace":true,"include_based_on":false});
    let mut full = successful(&client, "reflect", full_args.clone()).await;
    let mut trace = successful(&client, "reflect", trace_args.clone()).await;
    assert_ne!(
        full["based_on"]["world"].as_array().unwrap().as_slice(),
        [] as [Value; 0]
    );
    assert_ne!(
        trace["directives_applied"].as_array().unwrap().as_slice(),
        [] as [Value; 0]
    );
    assert_ne!(
        trace["tool_trace"].as_array().unwrap().as_slice(),
        [] as [Value; 0]
    );
    assert!(trace["text"].as_str().unwrap().contains("Rust"));
    assert!(retained["memory_ids"][0].is_string());
    full.as_object_mut().unwrap().remove("based_on");
    normalize_trace(&mut full);
    normalize_trace(&mut trace);
    assert_eq!(full, trace);
    let requests = provider.received_requests().await.unwrap();
    assert_eq!(requests.len(), 4);
    for turn in 0..2 {
        let full_input: Value = requests[turn].body_json().unwrap();
        let trace_input: Value = requests[turn + 2].body_json().unwrap();
        assert_eq!(full_input["messages"], trace_input["messages"]);
        assert_eq!(full_input["tools"], trace_input["tools"]);
    }

    let mut full_times = Vec::new();
    let mut trace_times = Vec::new();
    for _ in 0..15 {
        let start = Instant::now();
        successful(&client, "reflect", full_args.clone()).await;
        full_times.push(start.elapsed());
        let start = Instant::now();
        successful(&client, "reflect", trace_args.clone()).await;
        trace_times.push(start.elapsed());
    }
    full_times.sort();
    trace_times.sort();
    eprintln!(
        "13 live mocked reflect evidence+trace -> trace only: {:?} -> {:?}",
        full_times[7], trace_times[7]
    );
    client.cancel().await.unwrap();
    stop.cancel();
    fixture.cleanup().await;
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "release benchmark of live MCP stateful and stateless transports, PostgreSQL 18"]
async fn benchmark_mcp_transports() {
    use std::{sync::Arc, time::Instant};
    for stateless in [false, true] {
        let fixture = common::fixture_with(|config| {
            config.mcp_stateless = stateless;
            config.enable_kb = false;
        })
        .await;
        let (uri, stop, task) = server(&fixture).await;
        let start = Instant::now();
        let client = Arc::new(connect(format!("{uri}/mcp/"), None, Some("bench")).await);
        eprintln!(
            "17 transport stateless={stateless} connect: {:?}",
            start.elapsed()
        );
        successful(&client, "create_bank", json!({"bank_id":"bench"})).await;
        assert_catalog("multi", &client.list_tools(None).await.unwrap().tools, None);
        let expected = successful(&client, "get_bank", json!({})).await;
        for concurrency in [1, 16] {
            let mut elapsed = Vec::new();
            for _ in 0..3 {
                let start = Instant::now();
                let mut jobs = tokio::task::JoinSet::new();
                for _ in 0..concurrency {
                    let client = client.clone();
                    let expected = expected.clone();
                    jobs.spawn(async move {
                        for _ in 0..20 {
                            let profile = successful(&client, "get_bank", json!({})).await;
                            assert_eq!(profile, expected);
                        }
                    });
                }
                while let Some(result) = jobs.join_next().await {
                    result.unwrap();
                }
                elapsed.push(start.elapsed());
            }
            elapsed.sort();
            eprintln!(
                "17 transport stateless={stateless}, {concurrency} concurrent x20 get_bank: {:?}",
                elapsed[1]
            );
        }
        let start = Instant::now();
        for _ in 0..30 {
            assert_eq!(client.list_tools(None).await.unwrap().tools.len(), 41);
        }
        eprintln!(
            "17 transport stateless={stateless}, 30 tool lists: {:?}",
            start.elapsed()
        );
        Arc::try_unwrap(client)
            .ok()
            .unwrap()
            .cancel()
            .await
            .unwrap();
        stop.cancel();
        fixture.cleanup().await;
        task.await.unwrap().unwrap();
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector and loopback"]
async fn knowledge_and_session_tool_catalogs_match_enabled_modes() {
    let fixture = common::fixture_with(|config| {
        config.enable_kb = true;
        config.enable_sessions = true;
        config.kb_embeddings_provider = "text".into();
    })
    .await;
    let (uri, stop, task) = server(&fixture).await;
    let multi = connect(format!("{uri}/mcp/"), None, None).await;
    let tools = multi.list_tools(None).await.unwrap().tools;
    assert!(tools.iter().any(|tool| tool.name == "list_sessions"));
    assert!(
        tools
            .iter()
            .any(|tool| tool.name == "search_knowledge_bank")
    );
    successful(
        &multi,
        "create_knowledge_bank",
        json!({"bank_id":"library"}),
    )
    .await;
    let knowledge = connect(format!("{uri}/mcp/kb/library/"), None, None).await;
    let tools = knowledge.list_tools(None).await.unwrap().tools;
    assert_eq!(tools.len(), 8);
    assert!(tools.iter().all(|tool| tool.name.contains("knowledge")));
    successful(
        &knowledge,
        "ingest_knowledge_text",
        json!({"document_id":"a","text":"The blue pipeline deploys on Monday."}),
    )
    .await;
    let found = successful(
        &knowledge,
        "search_knowledge_bank",
        json!({"query":"when does the blue pipeline deploy"}),
    )
    .await;
    assert_eq!(found["results"][0]["document_id"], "a");
    let (_, http, _) = fixture
        .request(
            Method::POST,
            "/v1/default/knowledge-banks/library/search",
            Some(json!({"query":"when does the blue pipeline deploy"})),
        )
        .await;
    assert_eq!(found["results"], http["results"]);
    knowledge.cancel().await.unwrap();
    multi.cancel().await.unwrap();
    stop.cancel();
    fixture.cleanup().await;
    task.await.unwrap().unwrap();
}
