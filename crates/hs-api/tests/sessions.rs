mod common;

use axum::http::{Method, StatusCode};
use hs_core::RequestContext;
use hs_engine::worker::Worker;
use hs_store::{Schema, sessions::SessionListFilter};
use serde_json::{Value, json};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const BANK: &str = "/v1/default/banks/live";
async fn request(f: &common::Fixture, method: Method, path: &str, body: Option<Value>) -> Value {
    let (status, value, _) = f.request(method, &format!("{BANK}{path}"), body).await;
    assert!(status.is_success(), "{path}: {status} {value}");
    value
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 and pgvector"]
#[allow(clippy::too_many_lines)] // Exercise the related session routes through one fixture lifecycle.
async fn session_api_disabled_and_enabled_log_search_and_retry() {
    let disabled = common::fixture().await;
    let (status, _, _) = disabled
        .request(
            Method::POST,
            &format!("{BANK}/sessions/s"),
            Some(json!({"messages":[{"id":"a","role":"user","content":"Hello"}]})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    disabled.cleanup().await;

    let f = common::fixture_with(|c| c.enable_sessions = true).await;
    let poll = request(&f, Method::POST, "/sessions/s", Some(json!({}))).await;
    assert_eq!(poll, json!({"thoughts":[],"checking":false}));
    let (status, _, _) = f
        .request(Method::GET, &format!("{BANK}/sessions/s"), None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let batch = json!({"session":{"document":false,"index_tool_output":false,"metadata":{"harness":"test"}},"messages":[
        {"id":"one","role":"system","content":"Private system"},
        {"id":"a","role":"user","content":[{"type":"text","text":"Use a zanzibar binary parser"},{"type":"image","text":"ignore this"}]},
        {"id":"b","role":"assistant","content":"Read zanzibar and plan the conversion","tool_calls":[{"id":"t","function":{"name":"read_file","arguments":{"path":"src/parser.rs"}}}],"model_call":{"id":"c","model":"test","input_tokens":5}},
        {"id":"c","role":"tool","content":"zanzibar hidden result","tool_call_id":"t"}],"turn_end":true});
    for _ in 0..2 {
        request(&f, Method::POST, "/sessions/s", Some(batch.clone())).await;
    }
    let detail = request(&f, Method::GET, "/sessions/s", None).await;
    // System messages are not stored as turns; their repeated IDs remain
    // non-persisted just as with the Python session stream.
    assert_eq!(detail["message_count"], 5);
    assert_eq!(detail["turn_count"], 3);
    assert_eq!(detail["turns_since_save"], 1);
    assert_eq!(detail["metadata"]["harness"], "test");
    common::validate_schema("SessionDetail", &detail);
    let turns = request(
        &f,
        Method::GET,
        "/sessions/s/turns?from_seq=2&limit=1",
        None,
    )
    .await;
    assert_eq!(turns["items"][0]["model_call"]["input_tokens"], 5);
    assert_eq!(turns["more"], true);
    let all = request(&f, Method::GET, "/sessions/s/turns", None).await;
    assert_eq!(all["items"][2]["content"], "zanzibar hidden result");
    common::validate_schema("SessionTurnsResponse", &all);
    let hits = request(&f, Method::GET, "/sessions/search?q=zanzibar", None).await;
    assert_eq!(hits["hits"].as_array().unwrap().len(), 2);
    assert!(
        hits["hits"]
            .as_array()
            .unwrap()
            .iter()
            .all(|h| h["role"] != "tool")
    );
    assert_eq!(
        request(
            &f,
            Method::GET,
            "/sessions/search?q=zanzibar&role=user",
            None
        )
        .await["hits"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        request(&f, Method::GET, "/sessions/search?q=unmatched", None).await["hits"],
        json!([])
    );
    let list = request(&f, Method::GET, "/sessions?q=s&limit=1", None).await;
    assert_eq!(list["total"], 1);
    assert_eq!(list["totals"]["thought_count"], 0);
    common::validate_schema("SessionListResponse", &list);
    let patch = request(
        &f,
        Method::PATCH,
        "/sessions/s",
        Some(json!({"index_tool_output":true})),
    )
    .await;
    assert_eq!(patch["settings"]["document"], false);
    request(&f,Method::POST,"/sessions/s",Some(json!({"messages":[{"id":"d","role":"tool","content":"zanzibar new tool result","tool_call_id":"t"}]}))).await;
    assert_eq!(
        request(&f, Method::GET, "/sessions/search?q=zanzibar", None).await["hits"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // A reserved search ID and missing reads have the expected error contract.
    let (bad, _, _) = f
        .request(
            Method::POST,
            &format!("{BANK}/sessions/search"),
            Some(json!({"messages":[]})),
        )
        .await;
    assert_eq!(bad, StatusCode::BAD_REQUEST);
    let (nope, _, _) = f
        .request(Method::GET, &format!("{BANK}/sessions/unseen/turns"), None)
        .await;
    assert_eq!(nope, StatusCode::NOT_FOUND);
    let deleted = request(&f, Method::DELETE, "/sessions/s", None).await;
    assert_eq!(deleted["message"], "Session 's' deleted");
    assert_eq!(
        request(&f, Method::GET, "/sessions", None).await["total"],
        0
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 and pgvector"]
async fn worker_saves_ended_and_idle_turns_exactly_once_and_drops_content() {
    let f = common::fixture_with(|c| {
        c.enable_sessions = true;
        c.session_save_every_turns = 1;
        c.session_idle_ms = 100;
        c.retain_extraction_mode = "chunks".into();
        c.enable_auto_consolidation = false;
        c.worker_poll_interval_ms = 30;
        c.maintenance_start_jitter_seconds = 0;
    })
    .await;
    let body = json!({"session":{"drop_saved_turns":true},"messages":[{"id":"a","role":"user","content":"Save a zanzibar fact"},{"id":"b","role":"assistant","content":"Saved it.","tool_calls":[{"id":"tool","function":{"name":"read","arguments":{"path":"file.rs"}}}]}],"turn_end":true});
    request(&f, Method::POST, "/sessions/s", Some(body.clone())).await;
    request(&f, Method::POST, "/sessions/s", Some(body.clone())).await;
    let worker = Worker::new(f.engine.clone())
        .unwrap()
        .with_schemas(vec![f.schema.clone()])
        .unwrap();
    let shutdown = CancellationToken::new();
    let schema = Schema::new(&f.schema).unwrap();
    let (worker, result) = tokio::join!(worker.run(shutdown.clone()), async {
        let result = tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let doc = f
                    .store
                    .get_document(&schema, "live", "session:s")
                    .await
                    .unwrap();
                if doc.is_some() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
            let detail = request(&f, Method::GET, "/sessions/s", None).await;
            assert_eq!(detail["saved_turn_count"], 2);
            assert_eq!(
                request(&f, Method::GET, "/sessions/s/turns", None).await["items"],
                json!([])
            );
            request(&f, Method::POST, "/sessions/s", Some(body)).await;
            assert_eq!(
                request(&f, Method::GET, "/sessions/s", None).await["turn_count"],
                2
            );
            request(
                &f,
                Method::POST,
                "/sessions/s",
                Some(json!({"messages":[{"id":"next","role":"user","content":"Later idle save"}]})),
            )
            .await;
            loop {
                let doc = f
                    .store
                    .get_document(&schema, "live", "session:s")
                    .await
                    .unwrap()
                    .unwrap();
                if let Some(raw) = doc.original_text
                    && raw.contains("Later idle save")
                {
                    let lines = raw
                        .lines()
                        .map(|l| serde_json::from_str::<Value>(l).unwrap())
                        .collect::<Vec<_>>();
                    assert_eq!(
                        lines
                            .iter()
                            .map(|l| l["role"].as_str().unwrap())
                            .collect::<Vec<_>>(),
                        ["system", "user", "assistant", "action", "user"]
                    );
                    assert_eq!(lines[0]["content"], "REF-ID: session:s");
                    assert_eq!(lines[3]["content"], "read file.rs");
                    assert_eq!(
                        lines
                            .iter()
                            .filter(|l| l["content"] == "Save a zanzibar fact")
                            .count(),
                        1
                    );
                    break;
                }
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
        })
        .await;
        shutdown.cancel();
        result
    });
    worker.unwrap();
    result.unwrap();
    request(&f, Method::DELETE, "/sessions/s", None).await;
    assert!(
        f.store
            .get_document(&schema, "live", "session:s")
            .await
            .unwrap()
            .is_some()
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 and pgvector"]
async fn concurrent_appends_and_retention_preserve_sequences_and_unsaved_data() {
    let f = common::fixture_with(|c| c.enable_sessions = true).await;
    let req = json!({"messages":[{"id":"same","role":"user","content":"One old turn"}]});
    let (a, b) = tokio::join!(
        request(&f, Method::POST, "/sessions/s", Some(req.clone())),
        request(&f, Method::POST, "/sessions/s", Some(req))
    );
    assert_eq!(a, b);
    request(
        &f,
        Method::POST,
        "/sessions/s",
        Some(json!({"messages":[{"id":"x","role":"assistant","content":"Second turn"}]})),
    )
    .await;
    let schema = Schema::new(&f.schema).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET created_at=now()-interval '9 days' WHERE bank_id='live'",
        schema.qualify("session_turns")
    )))
    .execute(f.store.pool())
    .await
    .unwrap();
    assert_eq!(f.store.prune_sessions(&schema, 7).await.unwrap(), 0);
    let turns = request(&f, Method::GET, "/sessions/s/turns", None).await;
    assert_eq!(turns["items"].as_array().unwrap().len(), 2);
    request(
        &f,
        Method::PATCH,
        "/sessions/s",
        Some(json!({"document":false})),
    )
    .await;
    assert_eq!(f.store.prune_sessions(&schema, 7).await.unwrap(), 2);
    assert_eq!(
        request(&f, Method::GET, "/sessions/s/turns", None).await["items"],
        json!([])
    );
    let list = f
        .engine
        .list_sessions(
            "live",
            SessionListFilter {
                limit: 10,
                ..Default::default()
            },
            &RequestContext::default(),
        )
        .await
        .unwrap();
    assert_eq!(list["items"][0]["turn_count"], 2);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18, pgvector and loopback mock provider"]
#[allow(clippy::too_many_lines)] // Keep the watched session and provider history in one lifecycle.
async fn watcher_checks_once_delivers_until_ack_and_records_feedback() {
    use wiremock::{
        Mock, MockServer, Request, ResponseTemplate,
        matchers::{method, path},
    };
    let provider = MockServer::start().await;
    let reply = json!({"id":"fixture","object":"chat.completion","created":0,"model":"fixture","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"done","type":"function","function":{"name":"done","arguments":json!({"answer":"Use the binary convention from the prior decision.","answer_found":true,"memory_ids":[]}).to_string()}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}});
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &Request| {
            let input: Value = serde_json::from_slice(&request.body).unwrap();
            let mut answer = reply.clone();
            let text = input.to_string();
            let forced = input["messages"].as_array().and_then(|messages|messages.last())
                .is_some_and(|message|message["content"].to_string().contains("Call `search_observations` now"));
            if forced {
                answer["choices"][0]["message"] = json!({"role":"assistant","content":json!({"query":"binary convention"}).to_string()});
                answer["choices"][0]["finish_reason"] = json!("stop");
                return ResponseTemplate::new(200).set_body_json(answer);
            }
            if text.contains("empty watcher case") {
                answer["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] =
                    json!(json!({"answer":"","answer_found":false,"memory_ids":[]}).to_string());
            }
            ResponseTemplate::new(200).set_body_json(answer)
        })
        .mount(&provider)
        .await;
    let f=common::fixture_with(|c|{
        c.enable_sessions=true;c.session_check_quiet_ms=20;c.session_check_max_wait_ms=50;
        c.worker_poll_interval_ms=20;c.enable_auto_consolidation=false;c.retain_extraction_mode="chunks".into();
        c.reflect_llm=serde_json::from_value(json!({"provider":"openai","base_url":format!("{}/v1",provider.uri()),"api_key":"fixture","model":"fixture"})).unwrap();
        c.enable_temporal_retrieval=false;c.enable_reranking=false;c.decision_model_provider="none".into();
    }).await;
    // Reflect's observation-only path must have a visible observation.
    request(
        &f,
        Method::POST,
        "/memories",
        Some(
            json!({"items":[{"content":"Use the binary convention","document_id":"old-decision"}]}),
        ),
    )
    .await;
    let schema = Schema::new(&f.schema).unwrap();
    f.store
        .with_bank_commit(&schema, "live", async |tx| {
            let observation = hs_store::NewUnit::new(
                "The team decided the parser must use binary units.".into(),
                hs_core::types::FactType::Observation,
            );
            f.store
                .insert_facts_batch(tx, &schema, "live", &[observation])
                .await
        })
        .await
        .unwrap();
    let turn = json!({"session":{"document":false,"thoughts":true},"messages":[{"id":"a","role":"user","content":"Please implement the parser for these units"}]});
    let initial = request(&f, Method::POST, "/sessions/s", Some(turn.clone())).await;
    assert_eq!(initial["checking"], true);
    let worker = Worker::new(f.engine.clone())
        .unwrap()
        .with_schemas(vec![f.schema.clone()])
        .unwrap();
    let shutdown = CancellationToken::new();
    let (worker, result) = tokio::join!(worker.run(shutdown.clone()), async {
        let result=tokio::time::timeout(Duration::from_secs(15),async{
            let detail=loop{
                let detail=request(&f,Method::GET,"/sessions/s",None).await;
                if detail["checked_count"].as_i64().unwrap_or(0)>0{break detail;}
                tokio::time::sleep(Duration::from_millis(20)).await;
            };
            assert_eq!(detail["outcomes"]["thought"],1,"{detail}");
            let note=&detail["thoughts"][0];
            assert_eq!(note["delivered_at"],Value::Null);
            let number=note["number"].as_i64().unwrap();
            let poll=request(&f,Method::POST,"/sessions/s",Some(json!({}))).await;
            assert_eq!(poll["thoughts"][0]["number"],number);
            let resend=request(&f,Method::POST,"/sessions/s",Some(json!({}))).await;
            assert_eq!(poll,resend);
            let ack=request(&f,Method::POST,"/sessions/s",Some(json!({"acked_thought":1}))).await;
            assert_eq!(ack["thoughts"],json!([]));
            assert_eq!(request(&f,Method::POST,"/sessions/s",Some(json!({"acked_thought":0}))).await["thoughts"],json!([]));
            let numbered=request(&f,Method::GET,&format!("/sessions?q=%23{number}"),None).await;
            assert_eq!(numbered["total"],1);
            request(&f,Method::POST,"/sessions/s",Some(json!({"messages":[{"id":"unused","role":"assistant","content":format!("Hindsight thought #{number} — all clear: not yet needed")}],"turn_end":true}))).await;
            assert_eq!(request(&f,Method::GET,"/sessions/s",None).await["verdicts"],json!({"all_clear":1}));
            request(&f,Method::POST,"/sessions/s",Some(json!({"messages":[{"id":"b","role":"assistant","content":format!("> 🧠 **Thanks to Hindsight thought #{number}**, applied binary units.")}],"turn_end":true}))).await;
            request(&f,Method::POST,"/sessions/s",Some(turn)).await;
            let detail=request(&f,Method::GET,"/sessions/s",None).await;
            assert_eq!(detail["thought_count"],1);
            assert_eq!(detail["verdicts"],json!({"used":1,"all_clear":0}));
            assert_eq!(detail["thoughts"][0]["feedback"]["reason"],"applied binary units.");
            assert!(detail["thoughts"][0]["delivered_at"].is_string());
            request(&f,Method::POST,"/sessions/silent",Some(json!({"session":{"document":false,"thoughts":true},"messages":[{"id":"s","role":"user","content":"Please check this unrelated empty watcher case"}]}))).await;
            loop{
                let d=request(&f,Method::GET,"/sessions/silent",None).await;
                if d["checked_count"]==1{
                    assert_eq!(d["outcomes"]["silent"],1,"{d}");
                    assert_eq!(d["thoughts"],json!([]));break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }).await;
        shutdown.cancel();
        result
    });
    worker.unwrap();
    result.unwrap();
    assert_eq!(provider.received_requests().await.unwrap().len(), 4);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18, pgvector and loopback mock provider"]
async fn empty_bank_and_confident_decision_gate_abstain_without_llm() {
    use wiremock::{
        Mock, MockServer, Request, ResponseTemplate,
        matchers::{method, path},
    };
    let provider = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/systemone")).respond_with(|request:&Request|{
        let body:Value=serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["questions"]["pick"]["type"],"choice");
        assert_eq!(body["questions"]["pick"]["criteria"]["none"],"none: the answer is no or nothing");
        assert!(body["questions"]["pick"]["instructions"].as_str().unwrap().contains("Pick the memory the answer depends on"));
        assert!(body["state"].as_str().unwrap().contains("MEMORY:"));
        ResponseTemplate::new(200).set_body_json(json!({"answers":{"pick":{"choice":"none","probabilities":{"none":0.95,"c0":0.05}}}}))
    }).expect(1).mount(&provider).await;
    let f = common::fixture_with(|c| {
        c.enable_sessions = true;
        c.session_check_quiet_ms = 1;
        c.session_check_max_wait_ms = 1;
        c.worker_poll_interval_ms = 20;
        c.enable_auto_consolidation = false;
        c.enable_temporal_retrieval = false;
        c.enable_reranking = false;
        c.retain_extraction_mode = "chunks".into();
        c.decision_model_provider = "typesafe".into();
        c.decision_model_base_url = Some(provider.uri());
        c.decision_model_api_key = Some("fixture".into());
    })
    .await;
    let schema = Schema::new(&f.schema).unwrap();
    let turn = json!({"session":{"thoughts":true,"document":false},"messages":[{"id":"a","role":"user","content":"Please check the parser configuration for our project"}]});
    request(&f, Method::POST, "/sessions/empty", Some(turn.clone())).await;
    let worker = Worker::new(f.engine.clone())
        .unwrap()
        .with_schemas(vec![f.schema.clone()])
        .unwrap();
    let shutdown = CancellationToken::new();
    let (worker, result) = tokio::join!(worker.run(shutdown.clone()), async {
        let result = tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let d = request(&f, Method::GET, "/sessions/empty", None).await;
                if d["checked_count"] == 1 {
                    assert_eq!(d["outcomes"]["silent"], 1);
                    assert_eq!(d["thoughts"], json!([]));
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            f.store
                .with_bank_commit(&schema, "live", async |tx| {
                    let obs = hs_store::NewUnit::new(
                        "The parser configuration for this project allows a binary option.".into(),
                        hs_core::types::FactType::Observation,
                    );
                    f.store
                        .insert_facts_batch(tx, &schema, "live", &[obs])
                        .await
                })
                .await
                .unwrap();
            request(&f, Method::POST, "/sessions/decision", Some(turn)).await;
            loop {
                let d = request(&f, Method::GET, "/sessions/decision", None).await;
                if d["checked_count"] == 1 {
                    assert_eq!(d["outcomes"]["silent"], 1, "{d}");
                    assert_eq!(d["thoughts"], json!([]));
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        shutdown.cancel();
        result
    });
    worker.unwrap();
    result.unwrap();
    assert_eq!(provider.received_requests().await.unwrap().len(), 1);
    f.cleanup().await;
}
