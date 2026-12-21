use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{Directive, MentalModel},
};
use hs_engine::{
    MemoryEngine,
    reflect::ReflectRequest,
    retain::{RetainItem, RetainOptions},
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{BankDefaults, PgStore, Schema};
use jiff::Timestamp;
use serde_json::{Value, json};
use uuid::Uuid;
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{method, path},
};

#[derive(Default)]
struct Embeddings {
    calls: AtomicUsize,
    delay: Duration,
}
#[async_trait::async_trait]
impl Embedder for Embeddings {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(vec![vec![1., 0., 0.]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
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

async fn fixture(
    provider: &MockServer,
    settings: Value,
) -> (MemoryEngine, Arc<PgStore>, RequestContext) {
    fixture_with_embedder(provider, settings, Arc::new(Embeddings::default())).await
}

async fn fixture_with_embedder(
    provider: &MockServer,
    settings: Value,
    embedder: Arc<Embeddings>,
) -> (MemoryEngine, Arc<PgStore>, RequestContext) {
    let mut settings = settings;
    settings["llm"] = json!({"provider":"none"});
    settings["reflect_llm"] = json!({"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"});
    settings["mental_model_refresh_llm"] = settings["reflect_llm"].clone();
    settings["enable_temporal_retrieval"] = json!(false);
    settings["enable_reranking"] = json!(false);
    settings["retain_extraction_mode"] = json!("chunks");
    let mut config: HindsightConfig = serde_json::from_value(settings).unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("set HINDSIGHT_STORAGE_TEST_URL"));
    config.db_pool_min_size = 0;
    config.db_pool_max_size = 8;
    config.vector_index_min_rows = 0;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let schema = format!("hs_reflect_{}", Uuid::new_v4().simple());
    let s = Schema::new(&schema).unwrap();
    store.migrate(&s).await.unwrap();
    store.ensure_embedding_dimension(&s, 3).await.unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let engine = MemoryEngine::new(store.clone(), Arc::new(config), embedder).unwrap();
    (
        engine,
        store,
        RequestContext {
            schema: Some(schema),
            ..Default::default()
        },
    )
}

fn completion(content: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(
        json!({"id":"fixture","object":"chat.completion","created":0,"model":"fixture",
    "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
    "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}),
    )
}

async fn script(provider: &MockServer, replies: Vec<Value>) {
    let count = replies.len();
    let queue = Mutex::new(VecDeque::from(replies));
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_: &Request| {
            let value = queue
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected model call");
            if let Some(text) = value.as_str() {
                completion(text)
            } else {
                completion(&value.to_string())
            }
        })
        .expect(u64::try_from(count).unwrap())
        .mount(provider)
        .await;
}

fn call(name: &str, arguments: Value) -> Value {
    Value::Object(serde_json::Map::from_iter([(
        "call".into(),
        Value::Object(serde_json::Map::from_iter([
            ("name".into(), json!(name)),
            ("arguments".into(), arguments),
        ])),
    )]))
}
fn done(text: &str) -> Value {
    call("done", json!({"answer":text,"answer_found":true}))
}
fn recall_search() -> Value {
    call("recall", json!({"query":"compiler"}))
}
fn observation_search() -> Value {
    call("search_observations", json!({"query":"compiler"}))
}
fn request(query: &str) -> ReflectRequest {
    serde_json::from_value(json!({"query":query,"include":{"facts":{},"tool_calls":{}}})).unwrap()
}

async fn clean(store: &PgStore, ctx: &RequestContext) {
    let s = Schema::from_context(ctx).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(s.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

async fn directive(
    store: &PgStore,
    s: &Schema<'_>,
    name: &str,
    tags: Option<Vec<String>>,
    active: bool,
) -> Uuid {
    let id = Uuid::new_v4();
    let now = Timestamp::now();
    store
        .upsert_directive(
            s,
            &Directive {
                id,
                bank_id: "bank".into(),
                name: name.into(),
                content: format!("Follow {name}"),
                priority: 1,
                is_active: active,
                tags,
                created_at: now,
                updated_at: now,
            },
        )
        .await
        .unwrap();
    id
}

fn page(id: &str, tags: &[&str], content: &str) -> MentalModel {
    let now = Timestamp::now();
    MentalModel {
        id: id.into(),
        bank_id: "bank".into(),
        name: "Compiler".into(),
        source_query: "Compiler".into(),
        content: content.into(),
        embedding: Some(vec![1., 0., 0.]),
        tags: Some(tags.iter().map(|v| (*v).into()).collect()),
        last_refreshed_at: now,
        created_at: now,
        search_vector: None,
        reflect_response: None,
        max_tokens: 2048,
        trigger: json!({}),
        last_refreshed_source_query: None,
        structured_content: None,
        subtype: "structural".into(),
        description: String::new(),
        entity_id: None,
        observations: None,
        links: None,
        last_updated: None,
        last_memory_seen_at: None,
        last_refresh_failed_at: None,
        last_full_refreshed_at: None,
    }
}

async fn retain(
    engine: &MemoryEngine,
    ctx: &RequestContext,
    id: &str,
    content: &str,
    tags: &[&str],
) -> Uuid {
    let item: RetainItem =
        serde_json::from_value(json!({"document_id":id,"content":content,"tags":tags})).unwrap();
    let result = engine
        .retain_batch("bank", vec![item], RetainOptions::default(), ctx)
        .await
        .unwrap();
    result.unit_ids[0][0]
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn scoped_recall_expand_repeated_evidence_and_citations() {
    let provider = MockServer::start().await;
    script(&provider, vec![
        call("recall",json!({"query":"compiler","max_tokens":1000})),
        call("recall",json!({"query":"compiler","max_tokens":1000})),
        call("expand",json!({"memory_ids":["f1"],"depth":"document"})),
        call("expand",json!({"memory_ids":["f1"],"depth":"document"})),
        call("done",json!({"answer":"The compiler is Rust.","answer_found":true,"memory_ids":["f1","f1","f999"]})),
        json!({"compiler":"Rust"}),
    ]).await;
    let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let visible = retain(&engine, &ctx, "visible", "The compiler is Rust.", &["team"]).await;
    retain(
        &engine,
        &ctx,
        "hidden",
        "The compiler is secret.",
        &["other"],
    )
    .await;
    let global = directive(&store, &s, "Global", None, true).await;
    let scoped = directive(&store, &s, "Team", Some(vec!["team".into()]), true).await;
    directive(&store, &s, "Private", Some(vec!["other".into()]), true).await;
    directive(&store, &s, "Inactive", None, false).await;
    let mut req = request("Which compiler?");
    req.tags = Some(vec!["team".into()]);
    req.tags_match = hs_core::types::TagsMatch::AnyStrict;
    req.response_schema = Some(serde_json::from_value(json!({"type":"object","properties":{"compiler":{"type":"string"}},"required":["compiler"],"additionalProperties":false})).unwrap());
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    assert_eq!(answer.text, "The compiler is Rust.");
    assert_eq!(answer.structured_output.unwrap()["compiler"], "Rust");
    let evidence = answer.based_on.unwrap();
    assert_eq!(
        evidence.memories.iter().map(|m| m.id).collect::<Vec<_>>(),
        vec![visible]
    );
    let directive_ids: Vec<_> = evidence.directives.into_iter().map(|d| d.id).collect();
    assert!(
        directive_ids.contains(&global.to_string()) && directive_ids.contains(&scoped.to_string())
    );
    assert_eq!(directive_ids.len(), 2);
    let trace = answer.trace.unwrap();
    assert_eq!(trace.tool_calls.len(), 4);
    assert_eq!(trace.llm_calls.len(), 6);
    assert_eq!(answer.usage.total_tokens, 90);
    let calls = provider.received_requests().await.unwrap();
    let last_turn = String::from_utf8_lossy(&calls[4].body);
    assert!(last_turn.contains("already_shown"));
    assert!(last_turn.contains("The compiler is Rust."));
    assert!(!last_turn.contains("The compiler is secret") && !last_turn.contains("Follow Private"));
    assert!(
        trace.tool_calls[2].output.as_ref().unwrap()["results"][0]["document"]["full_text"]
            .as_str()
            .unwrap()
            .contains("Rust")
    );
    assert_eq!(trace.tool_calls[2].output, trace.tool_calls[3].output);
    assert!(last_turn.contains("already_shown\\\":true"));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn forced_page_search_and_read_exclusion() {
    let provider = MockServer::start().await;
    script(&provider,vec![
        json!({"query":"compiler","max_results":5}),
        call("read_mental_models",json!({"mental_model_ids":["hidden","p1","excluded"],"max_tokens":1000})),
        call("done",json!({"answer":"Read the compiler page.","mental_model_ids":["p1","hidden","excluded"],"answer_found":true})),
    ]).await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    for page in [
        page("visible", &["team"], "Compiler uses LLVM."),
        page("hidden", &["other"], "PRIVATE"),
        page("excluded", &["team"], "EXCLUDED"),
    ] {
        store.upsert_mental_model(&s, &page).await.unwrap();
    }
    let mut req = request("Compiler");
    req.tags = Some(vec!["team".into()]);
    req.tags_match = hs_core::types::TagsMatch::AnyStrict;
    req.exclude_mental_model_ids = Some(vec!["excluded".into()]);
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    assert_eq!(answer.based_on.unwrap().mental_models[0].id, "visible");
    assert_eq!(
        answer.trace.unwrap().tool_calls[1].output.as_ref().unwrap()["not_read"],
        json!(["hidden", "excluded"])
    );
    let requests = provider.received_requests().await.unwrap();
    let first: Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert!(
        first["messages"]
            .to_string()
            .contains("Call `search_mental_models` now")
    );
    assert!(!String::from_utf8_lossy(&requests[2].body).contains("PRIVATE"));
    assert!(!String::from_utf8_lossy(&requests[2].body).contains("EXCLUDED"));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn malformed_closing_fallback_length_and_structured_error() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            recall_search(),
            json!("not a tool call"),
            json!("This is a very long answer that goes beyond the visible budget."),
            json!("Short answer."),
            json!({"wrong":true}),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(
        &provider,
        json!({"reflect_max_iterations":2,"enable_observations":false}),
    )
    .await;
    let mut req = request("A question");
    req.max_tokens = 3;
    req.response_schema = Some(
        serde_json::from_value(
            json!({"type":"object","properties":{"value":{"type":"integer"}},"required":["value"]}),
        )
        .unwrap(),
    );
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    assert_eq!(answer.text, "Short answer.");
    assert!(answer.structured_output.is_none() && answer.structured_output_error.is_some());
    let scopes: Vec<_> = answer
        .trace
        .unwrap()
        .llm_calls
        .into_iter()
        .map(|call| call.scope)
        .collect();
    assert_eq!(
        scopes,
        [
            "reflect_agent_1",
            "reflect_done",
            "reflect_final",
            "reflect_length_rewrite",
            "reflect_structured_output"
        ]
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn forced_empty_searches_include_options_and_validation() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            observation_search(),
            recall_search(),
            done("Nothing further."),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    directive(&store, &s, "Tagged", Some(vec!["tag".into()]), true).await;
    let req = ReflectRequest::new("question");
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    assert_eq!(answer.text, "Nothing further.");
    assert!(answer.trace.is_none() && answer.based_on.is_none());
    let request = provider.received_requests().await.unwrap().pop().unwrap();
    assert!(!String::from_utf8_lossy(&request.body).contains("Follow Tagged"));
    assert!(matches!(
        engine
            .reflect("bank", ReflectRequest::default(), &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    let mut req = ReflectRequest::new("question");
    req.abstain = true;
    assert!(matches!(
        engine.reflect("bank", req, &ctx).await,
        Err(Error::BadRequest(_))
    ));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn fresh_pages_release_the_lower_ladder_only_within_low_and_mid_budgets() {
    let provider = MockServer::start().await;
    let search_page = call("search_mental_models", json!({"query":"compiler"}));
    script(
        &provider,
        vec![
            search_page.clone(),
            done("Compiler evidence."),
            search_page.clone(),
            done("Compiler evidence."),
            search_page,
            observation_search(),
            recall_search(),
            done("Compiler evidence."),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .upsert_mental_model(&s, &page("compiler", &[], "Compiler evidence."))
        .await
        .unwrap();
    for (budget, expected) in [
        (hs_core::types::Budget::Low, vec!["search_mental_models"]),
        (hs_core::types::Budget::Mid, vec!["search_mental_models"]),
        (
            hs_core::types::Budget::High,
            vec!["search_mental_models", "search_observations", "recall"],
        ),
    ] {
        let mut req = request("Compiler");
        req.budget = budget;
        let answer = engine.reflect("bank", req, &ctx).await.unwrap();
        assert_eq!(answer.text, "Compiler evidence.");
        assert_eq!(answer.based_on.unwrap().mental_models[0].id, "compiler");
        let trace = answer.trace.unwrap();
        assert_eq!(
            trace
                .tool_calls
                .iter()
                .map(|call| call.tool.as_str())
                .collect::<Vec<_>>(),
            expected
        );
    }
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn missing_done_is_reasked_once_and_text_only_initial_turn_fails() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            json!("I think the compiler works."),
            observation_search(),
            recall_search(),
            call("done", json!({"answer_found":true})),
            done("The compiler works."),
            observation_search(),
            recall_search(),
            done(""),
            done(""),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let error = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap_err()
        .to_string();
    for expected in [
        "produced no usable call during initial tool selection",
        "tool_choice=",
        "finish_reason=",
        "I think the compiler works.",
    ] {
        assert!(error.contains(expected), "{error}");
    }
    let answer = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap();
    assert_eq!(answer.text, "The compiler works.");
    let requests = provider.received_requests().await.unwrap();
    assert!(String::from_utf8_lossy(&requests[4].body).contains("Result of `done`"));
    let error = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("returned no answer"));
    assert_eq!(provider.received_requests().await.unwrap().len(), 9);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn cancellation_interrupts_provider() {
    let provider = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(completion("never").set_delay(Duration::from_secs(20)))
        .mount(&provider)
        .await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let cancel = ctx.cancel.clone();
    let result = tokio::join!(engine.reflect("bank", request("question"), &ctx), async {
        while provider.received_requests().await.unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        cancel.cancel();
    })
    .0;
    assert!(matches!(result, Err(Error::Cancelled)));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn mixed_terminal_batch_retains_recall_trace_and_new_citations() {
    for (raw_output, citations, traced) in [
        (true, true, true),
        (false, true, true),
        (true, false, true),
        (false, true, false),
    ] {
        let provider = MockServer::start().await;
        let done = json!({"answer":"The compiler is Rust [f1].", "answer_found":false,"memory_ids":["f1"]}).to_string();
        let recall = json!({"query":"compiler","max_tokens":1000}).to_string();
        let calls = AtomicUsize::new(0);
        Mock::given(method("POST")).and(path("/v1/chat/completions"))
            .respond_with(move |_: &Request| if calls.fetch_add(1, Ordering::Relaxed)==0 {
                completion(&call("search_mental_models", json!({"query":"compiler"})).to_string())
            } else { ResponseTemplate::new(200).set_body_json(json!({
                "id":"fixture","object":"chat.completion","created":0,"model":"fixture",
                "choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
                    {"id":"done","type":"function","function":{"name":"done","arguments":done}},
                    {"id":"recall","type":"function","function":{"name":"recall","arguments":recall}}
                ]},"finish_reason":"tool_calls"}], "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}
            })) }).expect(2).mount(&provider).await;
        let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
        let id = retain(&engine, &ctx, "compiler", "The compiler is Rust.", &[]).await;
        let schema = Schema::from_context(&ctx).unwrap();
        store
            .upsert_mental_model(&schema, &page("overview", &[], "Compiler overview."))
            .await
            .unwrap();
        let mut req = request("Compiler");
        req.include.tool_calls.as_mut().unwrap().output = raw_output;
        if !citations {
            req.include.facts = None;
        }
        if !traced {
            req.include.tool_calls = None;
        }
        let result = engine.reflect("bank", req, &ctx).await.unwrap();
        assert_eq!(result.text, format!("The compiler is Rust [{id}]."));
        assert_eq!(result.based_on.is_some(), citations);
        if let Some(based_on) = result.based_on {
            assert_eq!(based_on.memories[0].id, id);
        }
        assert_eq!(result.trace.is_some(), traced);
        if let Some(trace) = result.trace {
            assert_eq!(trace.llm_calls.len(), 2);
            assert_eq!(trace.tool_calls.len(), 2);
            assert_eq!(trace.tool_calls[1].tool, "recall");
            assert_eq!(trace.tool_calls[1].output.is_some(), raw_output);
            if let Some(output) = &trace.tool_calls[1].output {
                assert_eq!(output["memories"][0]["id"], id.to_string());
                assert_eq!(trace.tool_calls[0].tool, "search_mental_models");
            }
        }
        assert_eq!(provider.received_requests().await.unwrap().len(), 2);
        clean(&store, &ctx).await;
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn terminal_expansion_preserves_source_uuid_visibility_with_and_without_raw_trace() {
    for raw_output in [false, true] {
        let provider = MockServer::start().await;
        let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
        let schema = Schema::from_context(&ctx).unwrap();
        let id = retain(&engine, &ctx, "compiler", "The compiler works.", &[]).await;
        let source_id = Uuid::new_v4();
        let content = format!("Source evidence {source_id}.");
        replace_source_fixture_text(&store, &schema, "compiler", &content).await;
        store
            .upsert_mental_model(&schema, &page("overview", &[], "Compiler overview."))
            .await
            .unwrap();
        let expand = json!({"memory_ids":[id.to_string()],"depth":"document"}).to_string();
        let answer = format!("Source evidence {source_id} [f1].");
        let done = json!({"answer":answer,"memory_ids":["f1"],"answer_found":true}).to_string();
        let calls = AtomicUsize::new(0);
        Mock::given(method("POST")).and(path("/v1/chat/completions"))
            .respond_with(move |_: &Request| if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                completion(&call("search_mental_models", json!({"query":"compiler"})).to_string())
            } else { ResponseTemplate::new(200).set_body_json(json!({
                "id":"fixture","object":"chat.completion","created":0,"model":"fixture",
                "choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
                    {"id":"expand","type":"function","function":{"name":"expand","arguments":expand}},
                    {"id":"done","type":"function","function":{"name":"done","arguments":done}}
                ]},"finish_reason":"tool_calls"}], "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}
            })) }).expect(2).mount(&provider).await;
        let mut req = request("Compiler");
        req.include.tool_calls.as_mut().unwrap().output = raw_output;
        let result = engine.reflect("bank", req, &ctx).await.unwrap();
        assert_eq!(result.text, format!("Source evidence {source_id} [{id}]."));
        assert_eq!(result.based_on.unwrap().memories[0].id, id);
        let tool = &result.trace.unwrap().tool_calls[1];
        assert_eq!(tool.output.is_some(), raw_output);
        if let Some(output) = &tool.output {
            assert_eq!(output["results"][0]["document"]["full_text"], content);
        }
        clean(&store, &ctx).await;
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn native_parallel_calls_observation_sources_and_trace_without_outputs() {
    use hs_core::types::FactType;
    use hs_store::{NewUnit, Vector};
    let provider = MockServer::start().await;
    let attempts = std::sync::atomic::AtomicUsize::new(0);
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(move |_: &Request| {
        match attempts.fetch_add(1,std::sync::atomic::Ordering::Relaxed) {
        0 => completion(&observation_search().to_string()),
        1 => completion(&recall_search().to_string()),
        2 => {
            ResponseTemplate::new(200).set_body_json(json!({
                "id":"fixture","object":"chat.completion","created":0,"model":"fixture",
                "choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
                    {"id":"same-id","type":"function","function":{"name":"recall","arguments":"{\"query\":\"compiler\"}"}},
                    {"id":"same-id","type":"function","function":{"name":"search_observations","arguments":"{\"query\":\"compiler\"}"}},
                    {"id":"duplicate","type":"function","function":{"name":"recall","arguments":"{\"query\":\"compiler\",\"reason\":\"Verify a different reasoning note\"}"}}
                ]},"finish_reason":"tool_calls"}], "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}
            }))
        }
        _ => completion(&call("done",json!({"answer":"The compiler is Rust.","memory_ids":["f1"],"observation_ids":["o1"],"answer_found":true})).to_string())
        }
    }).expect(4).mount(&provider).await;
    let embedder = Arc::new(Embeddings {
        calls: AtomicUsize::new(0),
        delay: Duration::from_millis(10),
    });
    let (engine, store, ctx) = fixture_with_embedder(
        &provider,
        json!({"reflect_source_facts_max_tokens":1000}),
        embedder.clone(),
    )
    .await;
    let s = Schema::from_context(&ctx).unwrap();
    let source = retain(
        &engine,
        &ctx,
        "compiler",
        "The compiler is Rust.",
        &["team"],
    )
    .await;
    let observation = store
        .with_bank_commit(&s, "bank", async |tx| {
            let mut unit = NewUnit::new("The compiler is Rust.".into(), FactType::Observation);
            unit.embedding = Some(Vector::from(vec![1., 0., 0.]));
            unit.source_memory_ids = vec![source];
            unit.tags = vec!["team".into()];
            store.insert_observation(tx, &s, "bank", &unit).await
        })
        .await
        .unwrap();
    let mut req = request("Compiler");
    req.include.tool_calls.as_mut().unwrap().output = false;
    req.tags = Some(vec!["team".into()]);
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    let trace = answer.trace.unwrap();
    assert_eq!(trace.tool_calls.len(), 5);
    assert_eq!(
        trace.tool_calls[4].input["reason"],
        "Verify a different reasoning note"
    );
    assert_eq!(
        trace.tool_calls[2].started_at_ms,
        trace.tool_calls[4].started_at_ms
    );
    assert_eq!(
        trace.tool_calls[2].duration_ms,
        trace.tool_calls[4].duration_ms
    );
    assert!(
        trace
            .tool_calls
            .iter()
            .skip(2)
            .all(|call| call.iteration == 3 && call.output.is_none())
    );
    let mut cited = answer
        .based_on
        .unwrap()
        .memories
        .into_iter()
        .map(|fact| fact.id)
        .collect::<Vec<_>>();
    cited.sort_unstable();
    let mut expected = vec![source, observation];
    expected.sort_unstable();
    assert_eq!(cited, expected);
    let turns = provider.received_requests().await.unwrap();
    let history = String::from_utf8_lossy(&turns[3].body);
    assert!(
        history.contains("source_facts")
            && history.contains("slightly_stale")
            && history.contains("already_shown")
    );
    assert_eq!(embedder.calls.load(Ordering::Relaxed), 1);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn absence_gate_recovers_from_invalid_envelope_and_tool_failures_propagate() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            json!({"not_a_call": true}),
            call("done", json!({"answer":"No answer.","answer_found":false})),
            json!({"query":"compiler"}),
            call("done", json!({"answer":"No answer.","answer_found":false})),
            call("recall", json!({"query":""})),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let response = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap();
    assert_eq!(response.text, "No answer.");
    assert_eq!(response.trace.unwrap().tool_calls[0].tool, "recall");
    let error = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("ReflectToolExecutionError"));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn closing_and_fallback_synthesis_keep_recovered_evidence() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            call("done", json!({"answer":"No answer.","answer_found":false})),
            json!({"answer":"Compiler works.","answer_found":true,"memory_ids":["f1"]}),
            json!({"not_a_call":true}),
            json!("not a tool call"),
            json!("Compiler works."),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(
        &provider,
        json!({"reflect_max_iterations":2,"enable_observations":false}),
    )
    .await;
    let fact = retain(&engine, &ctx, "doc", "Compiler works.", &[]).await;
    for expected in ["reflect_done", "reflect_final"] {
        let answer = engine
            .reflect("bank", request("Compiler"), &ctx)
            .await
            .unwrap();
        assert_eq!(answer.text, "Compiler works.");
        assert_eq!(answer.based_on.unwrap().memories[0].id, fact);
        let trace = answer.trace.unwrap();
        assert_eq!(trace.tool_calls[0].tool, "recall");
        assert_eq!(trace.llm_calls.last().unwrap().scope, expected);
    }
    let requests = provider.received_requests().await.unwrap();
    assert!(String::from_utf8_lossy(&requests[1].body).contains("Compiler works."));
    assert!(String::from_utf8_lossy(&requests[4].body).contains("Compiler works."));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn expand_check_document_tags_and_apply_all_directives() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            call("recall", json!({"query":"compiler"})),
            call("expand", json!({"memory_ids":["f1"],"depth":"chunk"})),
            call("expand", json!({"memory_ids":["f1"],"depth":"document"})),
            call(
                "done",
                json!({"answer":"The compiler is Rust.","answer_found":true,"memory_ids":["f1"]}),
            ),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(&provider, json!({"enable_observations":false})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let fact = retain(&engine, &ctx, "doc", "The compiler is Rust.", &["shared"]).await;
    let mut doc = store
        .get_document(&s, "bank", "doc")
        .await
        .unwrap()
        .unwrap();
    doc.tags = vec!["private".into()];
    store.upsert_document(&s, &doc).await.unwrap();
    let tagged = directive(&store, &s, "Private", Some(vec!["private".into()]), true).await;
    let mut req = request("Compiler");
    req.tags = Some(vec!["shared".into()]);
    req.tags_match = hs_core::types::TagsMatch::AnyStrict;
    req.apply_all_directives = true;
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    let evidence = answer.based_on.unwrap();
    assert_eq!(evidence.memories[0].id, fact);
    assert_eq!(evidence.directives[0].id, tagged.to_string());
    let trace = answer.trace.unwrap();
    for call in &trace.tool_calls[1..] {
        let output = &call.output.as_ref().unwrap()["results"][0];
        assert!(output.get("source_withheld").is_some());
        assert!(output.get("document").is_none() && output.get("chunk").is_none());
    }
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn large_expansion_projection_preserves_packed_source_trace_and_citation() {
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(
        &provider,
        json!({"enable_observations":false,"reflect_max_context_tokens":100_000}),
    )
    .await;
    let s = Schema::from_context(&ctx).unwrap();
    let fact = retain(&engine, &ctx, "large-doc", "The compiler works.", &[]).await;
    let content = " ".repeat(270_000);
    replace_source_fixture_text(&store, &s, "large-doc", &content).await;
    script(
        &provider,
        vec![
            recall_search(),
            call(
                "expand",
                json!({"memory_ids":[fact.to_string()],"depth":"document"}),
            ),
            call(
                "done",
                json!({"answer":"The compiler works.","memory_ids":["f1"],"answer_found":true}),
            ),
        ],
    )
    .await;
    let result = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap();
    assert_eq!(result.text, "The compiler works.");
    assert_eq!(result.based_on.unwrap().memories[0].id, fact);
    let trace = result.trace.unwrap();
    let expansion = &trace.tool_calls[1].output.as_ref().unwrap()["results"][0];
    assert_eq!(expansion["document"]["full_text"], content);
    assert_eq!(expansion["chunk"]["text"], content);
    assert_eq!(expansion["memory"]["id"], fact.to_string());
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn context_overflow_retries_with_text_synthesis() {
    let provider = MockServer::start().await;
    let attempts = std::sync::atomic::AtomicUsize::new(0);
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(move |_: &Request| {
        if attempts.fetch_add(1,std::sync::atomic::Ordering::Relaxed) == 0 {
            ResponseTemplate::new(400).set_body_json(json!({"error":{"message":"maximum context length exceeded","type":"invalid_request_error","code":"context_length_exceeded"}}))
        } else {
            completion("A fallback answer.")
        }
    }).expect(2).mount(&provider).await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let answer = engine
        .reflect("bank", request("Question"), &ctx)
        .await
        .unwrap();
    assert_eq!(answer.text, "A fallback answer.");
    let scopes: Vec<_> = answer
        .trace
        .unwrap()
        .llm_calls
        .into_iter()
        .map(|call| call.scope)
        .collect();
    assert_eq!(scopes, ["reflect_agent_1", "reflect_final"]);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn large_tool_results_are_mapped_and_reduced() {
    let provider = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(|request: &Request| {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        let messages = body["messages"].as_array().unwrap();
        let user = messages.last().unwrap()["content"].to_string();
        if user.contains("List every claim") {
            completion("- The compiler builds packages (memory_ids: f1).").set_delay(Duration::from_millis(150))
        } else if user.contains("## Retrieved Evidence") || user.contains("## Retrieved Data (synthesize") {
            completion("The compiler builds packages.")
        } else if messages.len() == 2 {
            completion(&call("recall",json!({"query":"compiler","max_tokens":8000,"max_chunk_tokens":8000})).to_string())
        } else {
            // Let the context-overflow recovery use a smaller synthesis
            // window if the provider cannot accommodate the next turn.
            ResponseTemplate::new(400).set_body_json(json!({"error":{"message":"maximum context length exceeded","type":"invalid_request_error","code":"context_length_exceeded"}}))
        }
    }).mount(&provider).await;
    let (engine,store,ctx) = fixture(&provider,json!({"reflect_max_context_tokens":8000,"retain_chunk_size":2300,"enable_observations":false})).await;
    let content = (0..1200)
        .map(|i| format!("The compiler builds package number {i} with optimized code."))
        .collect::<Vec<_>>()
        .join("\n");
    retain(&engine, &ctx, "compiler", &content, &[]).await;
    let answer = engine
        .reflect("bank", request("What does the compiler do?"), &ctx)
        .await
        .unwrap();
    assert_eq!(answer.text, "The compiler builds packages.");
    let trace = answer.trace.unwrap();
    assert!(
        trace
            .llm_calls
            .iter()
            .filter(|call| call.scope.starts_with("reflect_map_"))
            .count()
            >= 2,
        "{:?}",
        trace.llm_calls
    );
    assert_eq!(trace.llm_calls.last().unwrap().scope, "reflect_final");
    let maps: Vec<_> = trace
        .llm_calls
        .iter()
        .filter(|call| call.scope.starts_with("reflect_map_"))
        .collect();
    assert!(
        maps.windows(2).any(|pair| {
            pair[1].started_at_ms
                < pair[0]
                    .started_at_ms
                    .saturating_add(i64::try_from(pair[0].duration_ms).unwrap())
        }),
        "map calls must overlap"
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn one_failed_map_is_retried_and_large_claims_are_reduced_without_replaying_siblings() {
    let provider = MockServer::start().await;
    let maps = AtomicUsize::new(0);
    let stall_reduction = Arc::new(AtomicBool::new(false));
    let stall = stall_reduction.clone();
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(move |request: &Request| {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        let messages = body["messages"].as_array().unwrap();
        let user = messages.last().unwrap()["content"].to_string();
        if user.contains("List every claim") {
            if maps.fetch_add(1, Ordering::Relaxed) == 0 {
                ResponseTemplate::new(400).set_body_json(json!({"error":{"message":"maximum context length exceeded","type":"invalid_request_error","code":"context_length_exceeded"}}))
            } else {
                completion(&"- Compiler builds packages (mentioned_at: 2026-12-19; memory_ids: f1).\n".repeat(1_600))
            }
        } else if user.contains("Merge repeated claims") {
            assert!(user.contains("Compiler builds packages"));
            if stall.load(Ordering::Relaxed) {
                completion(&"- Compiler builds packages (mentioned_at: 2026-12-19; memory_ids: f1).\n".repeat(1000))
            } else {
                completion("- Compiler builds packages (mentioned_at: 2026-12-19; memory_ids: f1).")
            }
        } else if user.contains("## Retrieved Evidence (synthesize") {
            assert!(user.contains("Compiler builds packages"));
            completion("Compiler builds packages.")
        } else if messages.len() == 2 {
            completion(&call("recall",json!({"query":"compiler","max_tokens":8000,"max_chunk_tokens":8000})).to_string())
        } else {
            ResponseTemplate::new(400).set_body_json(json!({"error":{"message":"maximum context length exceeded","type":"invalid_request_error","code":"context_length_exceeded"}}))
        }
    }).mount(&provider).await;
    let (engine,store,ctx) = fixture(&provider,json!({"reflect_max_context_tokens":8000,"retain_chunk_size":2300,"enable_observations":false})).await;
    let content = (0..1200)
        .map(|i| format!("The compiler builds package number {i} with optimized code."))
        .collect::<Vec<_>>()
        .join("\n");
    retain(&engine, &ctx, "compiler", &content, &[]).await;
    let answer = engine
        .reflect("bank", request("What does the compiler do?"), &ctx)
        .await
        .unwrap();
    assert_eq!(answer.text, "Compiler builds packages.");
    let trace = answer.trace.unwrap();
    let map_scopes: Vec<_> = trace
        .llm_calls
        .iter()
        .filter(|call| call.scope.starts_with("reflect_map_"))
        .map(|call| call.scope.as_str())
        .collect();
    let original: Vec<_> = map_scopes
        .iter()
        .filter(|scope| !scope.contains("_retry_"))
        .copied()
        .collect();
    let retried: Vec<_> = map_scopes
        .iter()
        .filter(|scope| scope.contains("_retry_"))
        .copied()
        .collect();
    assert!(original.len() >= 2 && !retried.is_empty());
    assert_eq!(
        original
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        original.len()
    );
    assert_eq!(
        retried
            .iter()
            .map(|scope| scope.split_once("_retry_").unwrap().0)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        1
    );
    let reductions = trace
        .llm_calls
        .iter()
        .filter(|call| call.scope.starts_with("reflect_reduce_map_"))
        .count();
    assert!(reductions > 0);
    assert_eq!(trace.llm_calls.last().unwrap().scope, "reflect_final");
    println!(
        "local map retry: {} originals, {} retry parts, {} reduction calls; no successful sibling replay",
        original.len(),
        retried.len(),
        reductions
    );
    stall_reduction.store(true, Ordering::Relaxed);
    let error = engine
        .reflect("bank", request("What does the compiler do?"), &ctx)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("claim reduction did not make progress")
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn document_mode_uses_refresh_slot_and_validates_requests() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            observation_search(),
            call(
                "done",
                json!({"markdown":"## Compiler\n\nRust builds packages.","answer":"Unused alternate answer.","answer_found":true}),
            ),
            observation_search(),
            done("A provider used the ordinary answer field."),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(
        &provider,
        json!({"default_timezone":"Europe/Paris","store_document_text":false}),
    )
    .await;
    let mut req = request("Compiler status");
    req.fact_types = Some(vec![]);
    assert!(matches!(
        engine.reflect("bank", req.clone(), &ctx).await,
        Err(Error::BadRequest(_))
    ));
    req.fact_types = Some(vec![hs_core::types::FactType::Observation]);
    req.tags = Some(vec!["a".into()]);
    req.tag_groups = Some(vec![]);
    assert!(matches!(
        engine.reflect("bank", req.clone(), &ctx).await,
        Err(Error::BadRequest(_))
    ));
    req.tags = None;
    req.tag_groups = None;
    req.response_schema = Some(serde_json::from_value(json!({"type":17})).unwrap());
    assert!(matches!(
        engine.reflect("bank", req.clone(), &ctx).await,
        Err(Error::BadRequest(_))
    ));
    req.response_schema = None;
    req.answer_as_document = true;
    req.exclude_mental_models = true;
    req.budget = hs_core::types::Budget::High;
    let answer = engine.reflect("new-bank", req.clone(), &ctx).await.unwrap();
    assert_eq!(answer.text, "## Compiler\n\nRust builds packages.");
    let answer = engine.reflect("new-bank", req, &ctx).await.unwrap();
    assert_eq!(answer.text, "A provider used the ordinary answer field.");
    let requests = provider.received_requests().await.unwrap();
    let body = String::from_utf8_lossy(&requests[0].body);
    assert!(body.contains("Europe/Paris") && body.contains("Markdown Document"));
    let s = Schema::from_context(&ctx).unwrap();
    assert!(store.get_bank(&s, "new-bank").await.unwrap().is_some());
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn page_snippet_is_read_before_citation_and_respects_token_budget() {
    let provider = MockServer::start().await;
    script(&provider,vec![
        json!({"query":"compiler","max_results":5}),
        call("read_mental_models",json!({"mental_model_ids":["p2","p1"],"max_tokens":1000})),
        call("done",json!({"answer":"The two pages describe the compiler.","mental_model_ids":["p1","p2"],"answer_found":true})),
    ]).await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    // The first full page exceeds the CPU worker threshold, while fitting
    // the reasoning context; its trace and citation must both remain intact.
    let long_content = "Detailed compiler evidence. ".repeat(10_000);
    for page in [page("a", &[], "Compiler."), page("z", &[], &long_content)] {
        store.upsert_mental_model(&s, &page).await.unwrap();
    }
    let mut req = request("Compiler");
    req.reflect_search_mental_models_max_tokens = Some(10);
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    let trace = answer.trace.unwrap();
    assert!(
        trace.tool_calls[0].output.as_ref().unwrap()["mental_models"][1]["snippet"].is_string()
    );
    assert_eq!(
        trace.tool_calls[1].output.as_ref().unwrap()["not_read"][0],
        "a"
    );
    assert_eq!(
        trace.tool_calls[1].output.as_ref().unwrap()["mental_models"][0]["content"],
        long_content
    );
    let cited = answer.based_on.unwrap().mental_models;
    assert_eq!(cited.len(), 2);
    assert_eq!(cited[1].text, long_content);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn exhausted_page_reads_still_include_empty_content_and_report_omissions() {
    let provider = MockServer::start().await;
    script(&provider, vec![
        json!({"query":"compiler","max_results":1}),
        observation_search(), recall_search(),
        call("read_mental_models", json!({"mental_model_ids":["first","second","third","missing","fourth","fifth","empty"],"max_tokens":1000})),
        call("done", json!({"answer":"Read the compiler page.","mental_model_ids":["first","empty"],"answer_found":true})),
    ]).await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let content = "Detailed compiler evidence. ".repeat(10_000);
    for page in [
        page("first", &[], &content),
        page("second", &[], &content),
        page("third", &[], &content),
        page("fourth", &[], &content),
        page("fifth", &[], &content),
        page("empty", &[], ""),
    ] {
        store.upsert_mental_model(&s, &page).await.unwrap();
    }
    let result = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap();
    let trace = result.trace.unwrap();
    let output = trace.tool_calls[3].output.as_ref().unwrap();
    assert_eq!(
        output["not_read"],
        json!(["second", "third", "missing", "fourth", "fifth"])
    );
    assert_eq!(output["mental_models"][0]["content"], content);
    assert_eq!(output["mental_models"][1]["content"], "");
    let pages = result.based_on.unwrap().mental_models;
    assert_eq!(
        pages
            .iter()
            .map(|page| page.id.as_str())
            .collect::<Vec<_>>(),
        ["empty", "first"]
    );
    assert_eq!(pages[0].text, "");
    assert_eq!(pages[1].text, content);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn deferred_page_content_uses_the_initial_visibility_snapshot() {
    use hs_store::{ReflectPageRead, tags::TagFilter};
    let provider = MockServer::start().await;
    let (_, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let old = "Compiler source evidence. ".repeat(1200);
    for id in ["one", "two", "three", "four"] {
        store
            .upsert_mental_model(&s, &page(id, &[], "short"))
            .await
            .unwrap();
    }
    store
        .upsert_mental_model(&s, &page("deferred", &[], &old))
        .await
        .unwrap();
    let ids = ["one", "two", "three", "four", "deferred"].map(str::to_owned);
    let query = format!(
        "UPDATE {} SET content='new content' WHERE bank_id='bank' AND id='deferred'",
        s.qualify("mental_models")
    );
    let pages = store
        .fold_reflect_pages_demand(
            &s,
            "bank",
            &ids,
            &TagFilter::default(),
            &[],
            Vec::new(),
            |_| true,
            |mut pages, row| {
                let store = &store;
                let query = &query;
                async move {
                    let ReflectPageRead::Full(page) = row else {
                        panic!("requested page should be read")
                    };
                    if pages.is_empty() {
                        sqlx::query(sqlx::AssertSqlSafe(query.clone()))
                            .execute(store.pool())
                            .await
                            .unwrap();
                    }
                    pages.push((page.id, page.content));
                    Ok(pages)
                }
            },
        )
        .await
        .unwrap();
    assert_eq!(
        pages.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
        ids.iter().map(String::as_str).collect::<Vec<_>>()
    );
    assert_eq!(pages[4].1, old);
    assert_eq!(
        store
            .get_mental_model(&s, "bank", "deferred")
            .await
            .unwrap()
            .unwrap()
            .content,
        "new content"
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn uncited_pages_and_unusable_schema_preserve_reasoning_and_raw_traces() {
    for raw_output in [true, false] {
        let provider = MockServer::start().await;
        script(
            &provider,
            vec![
                json!({"query":"compiler","max_results":3}),
                observation_search(),
                recall_search(),
                call(
                    "read_mental_models",
                    json!({"mental_model_ids":["first","second","empty"],"max_tokens":1000}),
                ),
                done("Compiler evidence."),
            ],
        )
        .await;
        let (engine, store, ctx) = fixture(&provider, json!({})).await;
        let s = Schema::from_context(&ctx).unwrap();
        let content = "Detailed compiler evidence. ".repeat(4000);
        for page in [
            page("first", &[], "Short compiler evidence."),
            page("second", &[], &content),
            page("empty", &[], ""),
        ] {
            store.upsert_mental_model(&s, &page).await.unwrap();
        }
        let mut req = request("Compiler");
        req.include.facts = None;
        req.include.tool_calls.as_mut().unwrap().output = raw_output;
        req.reflect_search_mental_models_max_tokens = Some(10);
        req.response_schema = Some(serde_json::from_value(json!({"type":"object"})).unwrap());
        let result = engine.reflect("bank", req, &ctx).await.unwrap();
        assert_eq!(result.text, "Compiler evidence.");
        assert!(result.based_on.is_none());
        assert!(result.structured_output.is_none());
        assert!(
            result
                .structured_output_error
                .unwrap()
                .contains("declares no properties")
        );
        let trace = result.trace.unwrap();
        assert_eq!(trace.llm_calls.len(), 5);
        assert_eq!(trace.tool_calls.len(), 4);
        assert_eq!(trace.tool_calls[3].output.is_some(), raw_output);
        if let Some(output) = &trace.tool_calls[3].output {
            assert_eq!(output["not_read"], json!(["second"]));
            assert_eq!(
                output["mental_models"][0]["content"],
                "Short compiler evidence."
            );
            assert_eq!(output["mental_models"][1]["content"], "");
        }
        let requests = provider.received_requests().await.unwrap();
        assert_eq!(requests.len(), 5);
        let final_turn = String::from_utf8_lossy(&requests[4].body);
        assert!(final_turn.contains("not_read") && final_turn.contains("second"));
        clean(&store, &ctx).await;
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn visible_length_is_enforced_when_rewrite_ignores_limit() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            observation_search(),
            recall_search(),
            done("The compiler builds the entire package."),
            json!("The compiler builds packages."),
            json!("The compiler builds."),
        ],
    )
    .await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let mut req = request("Compiler");
    req.max_tokens = 2;
    let answer = engine.reflect("bank", req, &ctx).await.unwrap();
    assert_ne!(answer.text, "");
    assert!(hs_core::tokens::Encoding::default().count(&answer.text) <= 2);
    assert_eq!(answer.trace.unwrap().llm_calls.len(), 5);
    let requests = provider.received_requests().await.unwrap();
    assert!(String::from_utf8_lossy(&requests[0].body).contains("Keep the answer under 2 tokens"));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn large_initial_prompt_and_terminal_answer_keep_provenance_and_length() {
    let provider = MockServer::start().await;
    let text = "Compiler evidence and provenance. ".repeat(10_000);
    script(
        &provider,
        vec![
            observation_search(),
            recall_search(),
            done(&text),
            json!(text),
            json!(text),
        ],
    )
    .await;
    let (engine, store, ctx) =
        fixture(&provider, json!({"reflect_max_context_tokens":1_000_000})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let directive_id = Uuid::new_v4();
    let now = Timestamp::now();
    store
        .upsert_directive(
            &s,
            &Directive {
                id: directive_id,
                bank_id: "bank".into(),
                name: "Compiler provenance".into(),
                content: text.clone(),
                priority: 1,
                is_active: true,
                tags: None,
                created_at: now,
                updated_at: now,
            },
        )
        .await
        .unwrap();
    let query = "Which compiler memory supports this question? ".repeat(7000);
    let mut req = request(&query);
    req.max_tokens = 2;
    let response = engine.reflect("bank", req, &ctx).await.unwrap();
    assert_eq!(
        response.text,
        hs_core::tokens::Encoding::default().truncate(text.trim(), 2)
    );
    let based_on = response.based_on.unwrap();
    assert_eq!(based_on.directives[0].id, directive_id.to_string());
    assert_eq!(based_on.directives[0].content, text);
    assert_eq!(response.trace.unwrap().llm_calls.len(), 5);
    let calls = provider.received_requests().await.unwrap();
    let initial = String::from_utf8_lossy(&calls[0].body);
    assert!(initial.contains(&text));
    assert!(initial.contains(&query));
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn repeated_queries_reuse_embeddings_in_one_reflect() {
    let provider = MockServer::start().await;
    script(
        &provider,
        vec![
            call("search_observations", json!({"query":"compiler"})),
            call("recall", json!({"query":"compiler"})),
            call("recall", json!({"query":"compiler"})),
            done("The compiler works."),
            observation_search(),
            call("recall", json!({"query":"compiler"})),
            done("The compiler works."),
        ],
    )
    .await;
    let embedder = Arc::new(Embeddings {
        calls: AtomicUsize::new(0),
        delay: Duration::from_millis(30),
    });
    let (engine, store, ctx) = fixture_with_embedder(&provider, json!({}), embedder.clone()).await;
    retain(&engine, &ctx, "doc", "The compiler works.", &[]).await;
    let started = Instant::now();
    let answer = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap();
    let calls = embedder.calls.load(Ordering::Relaxed);
    println!(
        "reflect repeated query: {calls} embeddings, {} ms",
        started.elapsed().as_millis()
    );
    assert_eq!(answer.text, "The compiler works.");
    assert_eq!(calls, 1);
    let second = engine
        .reflect("bank", request("Compiler"), &ctx)
        .await
        .unwrap();
    assert_eq!(second.text, "The compiler works.");
    assert_eq!(embedder.calls.load(Ordering::Relaxed), 2);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn batched_reflect_reads_preserve_visibility_and_deduplicate_sources() {
    use hs_core::types::{FactType, TagsMatch};
    use hs_store::{NewUnit, tags::TagFilter};
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let root = retain(
        &engine,
        &ctx,
        "shared-doc",
        "Compiler evidence.",
        &["shared"],
    )
    .await;
    let unit = store
        .get_units(&s, "bank", &[root])
        .await
        .unwrap()
        .remove(0);
    let mut visible = NewUnit::new("Another fact from the same source.".into(), FactType::World);
    visible.document_id = unit.document_id.clone();
    visible.chunk_id = unit.chunk_id.clone();
    visible.tags = vec!["shared".into()];
    let mut hidden = visible.clone();
    hidden.tags = vec!["private".into()];
    let ids = store
        .with_bank_commit(&s, "bank", async |tx| {
            store
                .insert_facts_batch(tx, &s, "bank", &[visible, hidden])
                .await
        })
        .await
        .unwrap();
    let filter = TagFilter {
        tags: vec!["shared".into()],
        mode: TagsMatch::AnyStrict,
        ..TagFilter::default()
    };
    let requested = [root, ids[0], ids[1], root];
    let state = store
        .reflect_tool_state(&s, "bank", &filter, None, false)
        .await
        .unwrap();
    assert!(!state.pages && state.pending == 0);
    let state = store
        .reflect_tool_state(&s, "bank", &filter, Some(&[]), true)
        .await
        .unwrap();
    assert!(!state.pages && state.pending > 0);
    let budget = hs_store::ReflectSourceBudget {
        encoding: hs_core::tokens::Encoding::default(),
        tokens: 1000,
        cpu_slots: None,
    };
    let mut full = store
        .reflect_sources_bounded(&s, "bank", &requested, &filter, true, budget)
        .await
        .unwrap();
    for id in [root, ids[0]] {
        let expansion = full.remove(id).unwrap().unwrap();
        assert!(
            expansion.memory.document_visible
                && expansion.document.is_some()
                && expansion.chunk.is_some()
        );
    }
    assert!(full.remove(root).unwrap().is_none() && full.remove(ids[1]).unwrap().is_none());
    let mut chunk_only = store
        .reflect_sources_bounded(&s, "bank", &requested, &filter, false, budget)
        .await
        .unwrap();
    for id in [root, ids[0]] {
        let expansion = chunk_only.remove(id).unwrap().unwrap();
        assert!(expansion.document.is_none() && expansion.chunk.is_some());
    }

    // A legacy row can carry a chunk reference that disagrees with its
    // document. Even when the memory's document is visible, the foreign
    // document's chunk must not be fetched by the scoped projection.
    let private_root = retain(&engine, &ctx, "private-doc", "Private text.", &["private"]).await;
    let private_chunk = store
        .get_units(&s, "bank", &[private_root])
        .await
        .unwrap()
        .remove(0)
        .chunk_id
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET chunk_id=$1 WHERE bank_id=$2 AND id=$3",
        s.qualify("memory_units")
    )))
    .bind(private_chunk)
    .bind("bank")
    .bind(root)
    .execute(store.pool())
    .await
    .unwrap();
    let mut mismatched = store
        .reflect_sources_bounded(&s, "bank", &[root], &filter, true, budget)
        .await
        .unwrap();
    let expansion = mismatched.remove(root).unwrap().unwrap();
    assert!(expansion.document.is_some() && expansion.chunk.is_none());

    assert_scoped_page_order_and_state(&store, &s, &filter).await;
    clean(&store, &ctx).await;
}

async fn assert_scoped_page_order_and_state(
    store: &PgStore,
    s: &Schema<'_>,
    filter: &hs_store::tags::TagFilter,
) {
    for model in [
        page("a", &["shared"], "A"),
        page("b", &["shared"], "B"),
        page("hidden", &["private"], "H"),
        page("excluded", &["shared"], "X"),
    ] {
        store.upsert_mental_model(s, &model).await.unwrap();
    }
    let ordered = ["b", "hidden", "excluded", "missing", "a"].map(str::to_owned);
    let state = store
        .reflect_tool_state(s, "bank", filter, Some(&["excluded".into()]), false)
        .await
        .unwrap();
    assert!(state.pages && state.pending == 0);
    let pages = store
        .fold_reflect_pages(
            s,
            "bank",
            &ordered,
            filter,
            &["excluded".into()],
            Vec::new(),
            |mut pages, page| async move {
                pages.push(page.id);
                Ok(pages)
            },
        )
        .await
        .unwrap();
    assert_eq!(pages, ["b", "a"]);
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn budgeted_source_prefixes_match_full_sources_in_request_order() {
    use hs_core::tokens::Encoding;
    use hs_store::{ReflectSourceBudget, tags::TagFilter};
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let regular = retain(&engine, &ctx, "regular", "Ordinary text.", &[]).await;
    let dense = retain(&engine, &ctx, "dense", "Compressible text.", &[]).await;
    let long = "Evidence about the compiler 中華 and its packages. ".repeat(7000);
    let compressible = " ".repeat(100_000);
    replace_source_fixture_text(&store, &s, "regular", &long).await;
    replace_source_fixture_text(&store, &s, "dense", &compressible).await;
    let encoding = Encoding::default();
    for (ids, include_documents, budget) in [
        ([regular, dense], true, 1000),
        ([dense, regular], true, 1000),
        ([regular, dense], false, 1000),
        ([regular, dense], true, 16000),
        ([dense, regular], true, 16000),
    ] {
        let requested = [Uuid::nil(), ids[0], ids[1]];
        let full = full_source_oracle(
            &store,
            &s,
            &requested,
            &TagFilter::default(),
            include_documents,
        )
        .await;
        let mut bounded = store
            .reflect_sources_bounded(
                &s,
                "bank",
                &requested,
                &TagFilter::default(),
                include_documents,
                ReflectSourceBudget {
                    encoding,
                    tokens: budget,
                    cpu_slots: None,
                },
            )
            .await
            .unwrap();
        assert!(bounded.remove(Uuid::nil()).unwrap().is_none());
        let mut packed = Vec::new();
        for id in ids {
            let expansion = bounded.remove(id).unwrap().unwrap();
            if let Some(text) = expansion.document.and_then(|document| document.text) {
                packed.push(text.to_owned());
            }
            if let Some(chunk) = expansion.chunk {
                packed.push(chunk.text.to_owned());
            }
        }
        assert_eq!(pack_source_fixture(&full, &ids, budget, encoding).1, packed);
    }
    clean(&store, &ctx).await;
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn large_source_staging_matches_full_oracle() {
    use hs_core::tokens::Encoding;
    use hs_store::{ReflectSourceBudget, tags::TagFilter};
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let staged = retain(&engine, &ctx, "staged", "Staged source.", &[]).await;
    let compressible = format!("{}boundary\n", " ".repeat(240)).repeat(33_560);
    replace_source_fixture_text(&store, &s, "staged", &compressible).await;
    let encoding = Encoding::default();
    let filter = TagFilter::default();
    assert!(encoding.can_extend_prefix(&compressible[..9024], 1000));
    assert!(
        encoding
            .truncate_prefix_and_count(&compressible[..9024], 1000)
            .is_none()
    );
    assert_eq!(
        encoding.truncate_prefix_and_count(&compressible[..262_144], 1000),
        Some(encoding.truncate_and_count(&compressible, 1000))
    );

    let started = Instant::now();
    let full = full_source_oracle(&store, &s, &[staged], &filter, true).await;
    let expected = pack_source_fixture(&full, &[staged], 1000, encoding).1;
    let full_elapsed = started.elapsed();
    let started = Instant::now();
    let mut actual = store
        .reflect_sources_bounded(
            &s,
            "bank",
            &[staged],
            &filter,
            true,
            ReflectSourceBudget {
                encoding,
                tokens: 1000,
                cpu_slots: None,
            },
        )
        .await
        .unwrap();
    let staged_elapsed = started.elapsed();
    let expansion = actual.remove(staged).unwrap().unwrap();
    assert_eq!(expansion.document.unwrap().text.unwrap(), expected[0]);
    assert_eq!(expansion.chunk.unwrap().text, expected[1]);
    println!("8 MiB source: full oracle {full_elapsed:?}, staged snapshot {staged_elapsed:?}");
    let mut chunks_only = store
        .reflect_sources_bounded(
            &s,
            "bank",
            &[staged],
            &filter,
            false,
            ReflectSourceBudget {
                encoding,
                tokens: 1000,
                cpu_slots: None,
            },
        )
        .await
        .unwrap();
    let expansion = chunks_only.remove(staged).unwrap().unwrap();
    assert!(expansion.document.is_none());
    assert_eq!(
        expansion.chunk.unwrap().text,
        encoding.truncate(&compressible, 1000)
    );

    // A safe first cut does not guarantee the intermediate probe can cover
    // the budget. The unbroken suffix still requires the whole source.
    let needs_full = format!("{}{}", &compressible[..9024], " ".repeat(2 * 1024 * 1024));
    assert!(encoding.can_extend_prefix(&needs_full[..9024], 1000));
    assert!(
        encoding
            .truncate_prefix_and_count(&needs_full[..262_144], 1000)
            .is_none()
    );
    replace_source_fixture_text(&store, &s, "staged", &needs_full).await;
    let mut packed = store
        .reflect_sources_bounded(
            &s,
            "bank",
            &[staged],
            &filter,
            false,
            ReflectSourceBudget {
                encoding,
                tokens: 1000,
                cpu_slots: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        packed.remove(staged).unwrap().unwrap().chunk.unwrap().text,
        encoding.truncate(&needs_full, 1000)
    );
    clean(&store, &ctx).await;
}

fn start_heartbeat() -> (Arc<AtomicBool>, tokio::task::JoinHandle<Duration>) {
    let stop = Arc::new(AtomicBool::new(false));
    let task = tokio::spawn({
        let stop = stop.clone();
        async move {
            let mut max = Duration::ZERO;
            while !stop.load(Ordering::Relaxed) {
                let tick = Instant::now();
                tokio::time::sleep(Duration::from_millis(2)).await;
                max = max.max(tick.elapsed());
            }
            max
        }
    });
    (stop, task)
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn large_source_and_page_workers_match_inline() {
    use hs_core::{cpu::bounded_cpu, tokens::Encoding};
    use hs_store::{ReflectSourceBudget, tags::TagFilter};
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let fallback = retain(&engine, &ctx, "fallback", "Unbroken source.", &[]).await;
    let fallback_text = " ".repeat(512 * 1024);
    replace_source_fixture_text(&store, &s, "fallback", &fallback_text).await;
    let encoding = Encoding::default();
    let filter = TagFilter::default();
    assert!(!encoding.can_extend_prefix(&fallback_text[..9024], 1000));
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let full = full_source_oracle(&store, &s, &[fallback], &filter, true).await;
    let expected = pack_source_fixture(&full, &[fallback], 1000, encoding).1;
    for worker in [false, true] {
        let (stop, heartbeat) = start_heartbeat();
        tokio::task::yield_now().await;
        let start = Instant::now();
        let mut packed = store
            .reflect_sources_bounded(
                &s,
                "bank",
                &[fallback],
                &filter,
                true,
                ReflectSourceBudget {
                    encoding,
                    tokens: 1000,
                    cpu_slots: worker.then_some(&slots),
                },
            )
            .await
            .unwrap();
        let elapsed = start.elapsed();
        stop.store(true, Ordering::Relaxed);
        let delay = heartbeat.await.unwrap();
        let expansion = packed.remove(fallback).unwrap().unwrap();
        assert_eq!(expansion.document.unwrap().text.unwrap(), expected[0]);
        assert_eq!(expansion.chunk.unwrap().text, expected[1]);
        println!("source worker={worker}: snapshot {elapsed:?}, max timer delay {delay:?}");
    }

    store
        .upsert_mental_model(&s, &page("large", &[], &fallback_text))
        .await
        .unwrap();
    for worker in [false, true] {
        let (stop, heartbeat) = start_heartbeat();
        tokio::task::yield_now().await;
        let start = Instant::now();
        let actual = store
            .fold_reflect_pages(
                &s,
                "bank",
                &["large".into()],
                &filter,
                &[],
                None,
                |_, page| {
                    let slots = &slots;
                    async move {
                        let pack = move || encoding.count_at_most(&page.content, 16_000);
                        Ok(if worker {
                            bounded_cpu(slots, pack).await?
                        } else {
                            pack()
                        })
                    }
                },
            )
            .await
            .unwrap();
        let elapsed = start.elapsed();
        stop.store(true, Ordering::Relaxed);
        let delay = heartbeat.await.unwrap();
        assert_eq!(actual, encoding.count_at_most(&fallback_text, 16_000));
        println!("page worker={worker}: row fold {elapsed:?}, max timer delay {delay:?}");
    }
    assert_eq!(slots.available_permits(), 1);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector and loopback"]
async fn packed_sources_preserve_null_text_and_complete_large_batches() {
    use hs_core::tokens::Encoding;
    use hs_store::{ReflectSourceBudget, tags::TagFilter};
    let provider = MockServer::start().await;
    let (engine, store, ctx) = fixture(&provider, json!({})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let mut ids = Vec::new();
    let compressible = " ".repeat(100_000);
    for i in 0..6 {
        let doc = format!("dense-{i}");
        ids.push(
            retain(
                &engine,
                &ctx,
                &doc,
                &format!("Compressible source {i}."),
                &[],
            )
            .await,
        );
        replace_source_fixture_text(&store, &s, &doc, &compressible).await;
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET original_text=NULL WHERE bank_id='bank' AND id='dense-5'",
        s.qualify("documents")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let budget = ReflectSourceBudget {
        encoding: Encoding::default(),
        tokens: 16_000,
        cpu_slots: None,
    };
    let filter = TagFilter::default();
    let full = full_source_oracle(&store, &s, &ids, &filter, true).await;
    let mut packed = store
        .reflect_sources_bounded(&s, "bank", &ids, &filter, true, budget)
        .await
        .unwrap();
    let expected = pack_source_fixture(&full, &ids, budget.tokens, budget.encoding).1;
    let mut actual = Vec::new();
    for id in &ids {
        let expansion = packed.remove(*id).unwrap().unwrap();
        let doc = expansion.document.unwrap();
        if *id == ids[5] {
            assert!(doc.text.is_none());
        } else {
            actual.push(doc.text.unwrap().to_owned());
        }
        actual.push(expansion.chunk.unwrap().text.to_owned());
    }
    assert_eq!(actual, expected);
    let mut empty = store
        .reflect_sources_bounded(&s, "bank", &[], &filter, true, budget)
        .await
        .unwrap();
    assert!(empty.remove(ids[0]).unwrap().is_none());
    clean(&store, &ctx).await;
}

async fn replace_source_fixture_text(store: &PgStore, s: &Schema<'_>, doc: &str, text: &str) {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET original_text=$1 WHERE bank_id='bank' AND id=$2",
        s.qualify("documents")
    )))
    .bind(text)
    .bind(doc)
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET chunk_text=$1 WHERE bank_id='bank' AND document_id=$2",
        s.qualify("chunks")
    )))
    .bind(text)
    .bind(doc)
    .execute(store.pool())
    .await
    .unwrap();
}

#[derive(Default)]
struct FullSources {
    memories: HashMap<Uuid, (Option<String>, Option<String>)>,
    documents: HashMap<String, Option<String>>,
    chunks: HashMap<String, String>,
}

/// Independent test oracle deliberately uses one unbounded read per eligible
/// memory/document/chunk. The production store has only the bounded projection.
async fn full_source_oracle(
    store: &PgStore,
    s: &Schema<'_>,
    ids: &[Uuid],
    filter: &hs_store::tags::TagFilter,
    documents: bool,
) -> FullSources {
    use sqlx::{QueryBuilder, Row};
    let mut full = FullSources::default();
    let mut query = QueryBuilder::new(format!(
        "SELECT m.id,m.document_id,m.chunk_id FROM {} m WHERE m.bank_id='bank' AND m.id=ANY(",
        s.qualify("memory_units")
    ));
    query.push_bind(ids).push(")");
    filter.push_sql(&mut query, "m.tags").unwrap();
    for row in query.build().fetch_all(store.pool()).await.unwrap() {
        let id: Uuid = row.get("id");
        let doc: Option<String> = row.get("document_id");
        let chunk: Option<String> = row.get("chunk_id");
        if let Some(doc) = &doc {
            let mut query = QueryBuilder::new(format!(
                "SELECT d.original_text FROM {} d WHERE d.bank_id='bank' AND d.id=",
                s.qualify("documents")
            ));
            query.push_bind(doc);
            filter.push_sql(&mut query, "d.tags").unwrap();
            if let Some(row) = query.build().fetch_optional(store.pool()).await.unwrap() {
                if documents {
                    full.documents.insert(doc.clone(), row.get("original_text"));
                }
                if let Some(chunk) = &chunk {
                    let text:Option<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT chunk_text FROM {} WHERE bank_id='bank' AND chunk_id=$1 AND document_id=$2",s.qualify("chunks")))).bind(chunk).bind(doc).fetch_optional(store.pool()).await.unwrap();
                    if let Some(text) = text {
                        full.chunks.insert(chunk.clone(), text);
                    }
                }
            }
        }
        full.memories.insert(id, (doc, chunk));
    }
    full
}

fn pack_source_fixture(
    sources: &FullSources,
    ids: &[Uuid],
    budget: usize,
    encoding: hs_core::tokens::Encoding,
) -> (usize, Vec<String>) {
    let mut remaining = budget;
    let mut text = Vec::new();
    for id in ids {
        let memory = &sources.memories[id];
        if let Some(original) = memory
            .0
            .as_ref()
            .and_then(|id| sources.documents.get(id))
            .and_then(Option::as_deref)
        {
            let (value, used) = encoding.truncate_and_count(original, remaining);
            remaining -= used;
            text.push(value.to_owned());
        }
        if let Some(chunk) = memory.1.as_ref().and_then(|id| sources.chunks.get(id)) {
            let (value, used) = encoding.truncate_and_count(chunk, remaining);
            remaining -= used;
            text.push(value.to_owned());
        }
    }
    (remaining, text)
}

#[path = "reflect/mental_models.rs"]
mod mental_models;
