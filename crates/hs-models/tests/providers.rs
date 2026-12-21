use std::{
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use hs_core::{Error, Result, config::HindsightConfig};
use hs_models::{
    decide::{
        Asset, DecisionModel, DecisionOperation, DecisionQuestion, ImageFormat, Instructions,
        Question,
    },
    embed::{self, CoalescingEmbedder, Embedder, ProviderInfo},
    rerank,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{body_json, body_partial_json, header, method, path},
};

fn config(settings: Value) -> HindsightConfig {
    serde_json::from_value(settings).unwrap()
}

#[tokio::test]
async fn openai_embedding_detects_width_and_splits_batches_in_input_order() {
    let server = MockServer::start().await;
    let url = format!("{}/v1", server.uri());
    Mock::given(method("POST")).and(path("/v1/embeddings"))
        .and(header("authorization", "Bearer embedding-key"))
        .and(body_partial_json(json!({"dimensions":2,"provider":{"zdr":true}})))
        .respond_with(|request: &Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            let data: Vec<_> = body["input"].as_array().unwrap().iter().enumerate().rev()
                .map(|(index, input)| json!({"index": index, "embedding": [input.as_str().unwrap().len(), 1]}))
                .collect();
            ResponseTemplate::new(200).set_body_json(json!({"data":data}))
        })
        .expect(7).mount(&server).await;
    let embedder = embed::from_config(&config(json!({
        "embeddings_provider": "openai",
        "embeddings_openai_base_url": url,
        "embeddings_openai_api_key": "embedding-key",
        "embeddings_openai_dimensions": 2,
        "embeddings_openai_batch_size": 2,
        "embeddings_openai_extra_body": {"provider": {"zdr": true}},
        "embeddings_query_prefix": "q: ",
        "embeddings_passage_prefix": "d: ",
        "query_embeddings_openai_model": "query-model",
    })))
    .await
    .unwrap();
    assert_eq!(embedder.dimension(), 2);
    assert_eq!(embedder.describe().model, "text-embedding-3-small");
    let vectors = embedder
        .embed_documents(&["a".into(), "bb".into(), "ccc".into()])
        .await
        .unwrap();
    assert_eq!(vectors, [[4.0, 1.0], [5.0, 1.0], [6.0, 1.0]]);
    assert_eq!(embedder.embed_query("query").await.unwrap(), [8.0, 1.0]);
    assert_eq!(
        embedder.embed_documents(&[]).await.unwrap(),
        Vec::<Vec<f32>>::new()
    );
    let requests = server.received_requests().await.unwrap();
    let query: Value = serde_json::from_slice(&requests.last().unwrap().body).unwrap();
    assert_eq!(query["model"], "query-model");
    assert_eq!(query["input"], json!(["q: query"]));
    assert_eq!(
        embedder
            .embed_queries(&["a".into(), "bb".into(), "ccc".into()])
            .await
            .unwrap(),
        [[4.0, 1.0], [5.0, 1.0], [6.0, 1.0]]
    );
    let requests = server.received_requests().await.unwrap();
    let mut inputs = Vec::new();
    for request in &requests[5..] {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["model"], "query-model");
        inputs.extend(
            body["input"]
                .as_array()
                .unwrap()
                .iter()
                .map(|input| input.as_str().unwrap().to_owned()),
        );
    }
    inputs.sort_unstable();
    assert_eq!(inputs, ["q: a", "q: bb", "q: ccc"]);
}

#[tokio::test]
async fn tei_embedding_retries_overload_and_validates_vectors() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/info"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"model_id":"tei-fixture"})))
        .expect(1)
        .mount(&server)
        .await;
    let attempts = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST"))
        .and(path("/embed"))
        .and(body_json(json!({"inputs":["test"]})))
        .respond_with({
            let attempts = attempts.clone();
            move |_: &Request| {
                if attempts.fetch_add(1, Ordering::Relaxed) == 0 {
                    ResponseTemplate::new(429).insert_header("Retry-After", "0")
                } else {
                    ResponseTemplate::new(200).set_body_json(json!([[0.5, 0.5, 0.5]]))
                }
            }
        })
        .expect(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/embed"))
        .and(body_json(json!({"inputs":["broken"]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([[1.0, 0.0]])))
        .expect(1)
        .mount(&server)
        .await;
    let embedder = embed::from_config(&config(json!({
        "embeddings_provider": "tei", "embeddings_tei_url": server.uri(),
    })))
    .await
    .unwrap();
    assert_eq!(embedder.describe().model, "tei-fixture");
    assert_eq!(embedder.dimension(), 3);
    assert!(
        embedder
            .embed_query("broken")
            .await
            .err()
            .unwrap()
            .to_string()
            .contains("width mismatch")
    );
    assert_eq!(attempts.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn embedding_quota_errors_fail_without_retrying() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/embeddings"))
        .respond_with(
            ResponseTemplate::new(429)
                .set_body_json(json!({"error":{"code":"insufficient_quota"}})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let error = embed::from_config(&config(json!({
        "embeddings_provider":"openai", "embeddings_openai_base_url":server.uri(),
        "embeddings_openai_api_key":"fixture",
    })))
    .await
    .err()
    .unwrap();
    assert!(matches!(error, Error::Overloaded(_)));
}

#[tokio::test]
async fn embedding_quota_classification_is_independent_of_remaining_attempts() {
    for retries in [0, 1] {
        let server = MockServer::start().await;
        let attempts = AtomicUsize::new(0);
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(move |_: &Request| {
                if attempts.fetch_add(1, Ordering::Relaxed) < retries {
                    ResponseTemplate::new(429).insert_header("Retry-After", "0")
                } else {
                    ResponseTemplate::new(429)
                        .set_body_json(json!({"error":{"code":"insufficient_quota"}}))
                }
            })
            .expect(u64::try_from(retries + 1).unwrap())
            .mount(&server)
            .await;
        let result = embed::from_config(&config(json!({
            "embeddings_provider":"openai", "embeddings_openai_base_url":server.uri(),
            "embeddings_openai_api_key":"fixture", "embeddings_max_retries":retries,
        })))
        .await;
        assert!(matches!(result, Err(Error::Overloaded(_))));
    }
}

#[tokio::test]
async fn oversized_rate_limit_body_preserves_http_status_and_retries() {
    for retries in [0, 1] {
        let server = MockServer::start().await;
        let attempts = AtomicUsize::new(0);
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(move |_: &Request| {
                if attempts.fetch_add(1, Ordering::Relaxed) == 0 {
                    ResponseTemplate::new(429)
                        .insert_header("Retry-After", "0")
                        .set_body_json(json!({"error": {
                            "code":"insufficient_quota", "message":"a".repeat(64 * 1024),
                        }}))
                } else {
                    ResponseTemplate::new(200)
                        .set_body_json(json!({"data":[{"index":0,"embedding":[1.0,0.0]}]}))
                }
            })
            .expect(retries + 1)
            .mount(&server)
            .await;
        let result = embed::from_config(&config(json!({
            "embeddings_provider":"openai", "embeddings_openai_base_url":server.uri(),
            "embeddings_openai_api_key":"fixture", "embeddings_max_retries":retries,
        })))
        .await;
        if retries == 0 {
            assert!(matches!(result, Err(Error::Rejected { status: 429, .. })));
        } else {
            assert_eq!(result.unwrap().dimension(), 2);
        }
    }
}

#[tokio::test]
async fn stalled_rate_limit_body_preserves_http_status() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        assert!(stream.read(&mut [0; 4096]).await.unwrap() > 0);
        stream
            .write_all(b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 100\r\n\r\n{")
            .await
            .unwrap();
        std::future::pending::<()>().await;
    });
    let settings = config(json!({
        "embeddings_provider":"openai", "embeddings_openai_base_url":url,
        "embeddings_openai_api_key":"fixture", "embeddings_max_retries":0,
    }));
    let result = tokio::time::timeout(Duration::from_secs(5), embed::from_config(&settings)).await;
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
    assert!(matches!(
        result,
        Ok(Err(Error::Rejected { status: 429, .. }))
    ));
}

#[tokio::test]
async fn embedding_retry_time_is_shared_by_batches_and_resets_between_calls() {
    let server = MockServer::start().await;
    for (input, limited, calls) in [("test", false, 2), ("first", true, 5), ("second", true, 1)] {
        let attempts = AtomicUsize::new(0);
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .and(body_partial_json(json!({"input":[input]})))
            .respond_with(move |_: &Request| {
                if limited && attempts.fetch_add(1, Ordering::Relaxed).is_multiple_of(2) {
                    ResponseTemplate::new(429).insert_header("Retry-After", "30")
                } else {
                    ResponseTemplate::new(200)
                        .set_body_json(json!({"data":[{"index":0,"embedding":[1.0,2.0]}]}))
                }
            })
            .expect(calls)
            .mount(&server)
            .await;
    }
    let mut settings = config(json!({
        "embeddings_provider":"nvidia", "embeddings_nvidia_base_url":server.uri(),
        "embeddings_nvidia_api_key":"fixture", "embeddings_nvidia_dimensions":2,
        "embeddings_nvidia_batch_size":1, "embeddings_max_concurrent_requests":1,
        "embeddings_retry_budget":0.25, "embeddings_max_retries":2,
    }));
    let embedder = embed::from_config(&settings).await.unwrap();
    assert!(matches!(
        embedder
            .embed_documents(&["first".into(), "second".into()])
            .await,
        Err(Error::Rejected { status: 429, .. })
    ));
    assert_eq!(embedder.embed_query("first").await.unwrap(), [1.0, 2.0]);

    settings.embeddings_retry_budget = 0.0;
    let embedder = embed::from_config(&settings).await.unwrap();
    assert!(matches!(
        embedder.embed_query("first").await,
        Err(Error::Rejected { status: 429, .. })
    ));

    settings.embeddings_retry_budget = -1.0;
    assert!(matches!(
        embed::from_config(&settings).await,
        Err(Error::BadRequest(message)) if message.contains("EMBEDDINGS_RETRY_BUDGET")
    ));
}

#[tokio::test]
async fn zeroentropy_decodes_base64_coordinates_and_distinguishes_queries() {
    let server = MockServer::start().await;
    for (role, text) in [("document", "test"), ("query", "fixture")] {
        Mock::given(method("POST"))
            .and(path("/v1/models/embed"))
            .and(body_partial_json(
                json!({"input_type":role,"input":[text],"encoding_format":"base64"}),
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"results":[{"embedding":"AACAPwAAAEA="}]})),
            )
            .expect(1)
            .mount(&server)
            .await;
    }
    let embedder = embed::from_config(&config(json!({
        "embeddings_provider":"zeroentropy", "embeddings_zeroentropy_base_url":server.uri(),
        "embeddings_zeroentropy_api_key":"fixture","embeddings_zeroentropy_dimensions":2,
        "embeddings_zeroentropy_encoding_format":"base64",
    })))
    .await
    .unwrap();
    assert_eq!(embedder.embed_query("fixture").await.unwrap(), [1.0, 2.0]);
}

#[tokio::test]
async fn cohere_embeddings_use_distinct_input_types_and_explicit_width() {
    let server = MockServer::start().await;
    for (role, count) in [("search_document", 2), ("search_query", 1)] {
        Mock::given(method("POST"))
            .and(path("/v2/embed"))
            .and(body_partial_json(
                json!({"input_type":role,"output_dimension":2,"embedding_types":["float"]}),
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"embeddings":{"float":[[0.2,0.3]]}})),
            )
            .expect(count)
            .mount(&server)
            .await;
    }
    let embedder = embed::from_config(&config(json!({
        "embeddings_provider": "cohere",
        "embeddings_cohere_base_url": server.uri(),
        "embeddings_cohere_api_key": "fixture",
        "embeddings_cohere_output_dimensions": 2,
    })))
    .await
    .unwrap();
    assert_eq!(
        embedder.embed_documents(&["doc".into()]).await.unwrap(),
        [[0.2, 0.3]]
    );
    assert_eq!(embedder.embed_query("query").await.unwrap(), [0.2, 0.3]);
}

#[tokio::test]
async fn remote_rerank_indices_preserve_input_order_and_missing_scores_stay_zero() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/rerank"))
        .and(body_partial_json(
            json!({"model":"BAAI/bge-reranker-v2-m3","query":"what?", "top_n":3}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results":[
            {"index":2,"relevance_score":1.25},{"index":0,"relevance_score":-0.5}
        ]})))
        .expect(1)
        .mount(&server)
        .await;
    let reranker = rerank::from_config(&config(json!({
        "reranker_provider": "siliconflow", "reranker_siliconflow_base_url":format!("{}/v1", server.uri()),
        "reranker_siliconflow_api_key":"fixture",
    }))).await.unwrap();
    let response = reranker
        .rerank("what?", &["a".into(), "b".into(), "c".into()])
        .await
        .unwrap();
    assert_eq!(response.provider, "siliconflow");
    assert!(response.normalized && response.scores[2] > response.scores[0]);
    assert_eq!(response.scores[1].to_bits(), 0.0_f64.to_bits());
}

#[tokio::test]
async fn remote_rerank_preserves_provider_score_precision() {
    let server = MockServer::start().await;
    let expected = 0.429_166_253_879_994_3_f64;
    Mock::given(method("POST"))
        .and(path("/v1/rerank"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"results":[{"index":0,"relevance_score":expected}]})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let model = rerank::from_config(&config(json!({
        "reranker_provider":"siliconflow",
        "reranker_siliconflow_base_url":format!("{}/v1",server.uri()),
        "reranker_siliconflow_api_key":"fixture"
    })))
    .await
    .unwrap();
    let reply = model.rerank("query", &["fact".into()]).await.unwrap();
    assert_eq!(reply.scores[0].to_bits(), expected.to_bits());
}

#[tokio::test]
async fn rerank_failover_returns_fusion_order_when_a_member_fails() {
    use rerank::Reranker as _;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results":[
            {"index":0,"relevance_score":0.2},{"index":0,"relevance_score":0.9}
        ]})))
        .expect(1)
        .mount(&server)
        .await;
    let member = rerank::from_config(&config(json!({
        "reranker_provider":"cohere", "reranker_cohere_base_url":format!("{}/rerank",server.uri()),
        "reranker_cohere_api_key":"fixture",
    })))
    .await
    .unwrap();
    let chain = rerank::FailoverReranker(vec![member]);
    let fallback = chain.rerank("query", &["a".into()]).await.unwrap();
    assert_eq!(fallback.provider, "rrf");
    assert_eq!(fallback.scores, Vec::<f64>::new());
    assert!(!chain.is_passthrough());
}

#[tokio::test]
async fn tei_rerank_splits_requests_and_normalizes_the_whole_pool() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/info"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"model_id":"rerank-fixture"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    for (texts, data) in [
        (
            json!(["a", "b"]),
            json!([{"index":1,"score":0.75},{"index":0,"score":0.0}]),
        ),
        (json!(["c"]), json!([{"index":0,"score":1.5}])),
    ] {
        Mock::given(method("POST"))
            .and(path("/rerank"))
            .and(body_json(
                json!({"query":"what?", "texts":texts, "return_text":false}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(data))
            .expect(1)
            .mount(&server)
            .await;
    }
    let reranker = rerank::from_config(&config(json!({
        "reranker_provider": "tei", "reranker_tei_url":server.uri(), "reranker_tei_batch_size":2,
    })))
    .await
    .unwrap();
    let response = reranker
        .rerank("what?", &["a".into(), "b".into(), "c".into()])
        .await
        .unwrap();
    assert_eq!(response.scores[0].to_bits(), 0.5_f64.to_bits());
    assert!(response.scores.as_slice().is_sorted());
}

#[tokio::test]
async fn system_one_splits_question_batches_and_preserves_null_choice_criteria() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .and(header("authorization", "Bearer decision-key"))
        .and(body_partial_json(
            json!({"state":"context","model":"jev-latest"}),
        ))
        .respond_with(|request: &Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            let questions = body["questions"].as_object().unwrap();
            assert_eq!(questions.len(), 1);
            let (id, question) = questions.iter().next().unwrap();
            let answer = if question["type"] == "choice" {
                assert_eq!(
                    question["criteria"],
                    json!({"keep":null,"drop":"Irrelevant"})
                );
                json!({"choice":"keep","probabilities":{"keep":0.8}})
            } else {
                json!({"noul":0.6})
            };
            ResponseTemplate::new(200).set_body_json(json!({
                "answers":{ id: answer },"usage":{"input_tokens":11,"output_tokens":1}
            }))
        })
        .expect(2)
        .mount(&server)
        .await;
    let model = DecisionModel::from_config(
        &config(json!({
            "decision_model_provider":"typesafe", "decision_model_base_url":server.uri(),
            "decision_model_api_key":"decision-key", "decision_model_max_questions":1,
        })),
        DecisionOperation::Recall,
    )
    .unwrap()
    .unwrap();
    let first = DecisionQuestion {
        id: "a".into(),
        question: Question::Choice {
            instructions: Instructions::Text("Keep it?".into()),
            criteria: [
                ("keep".into(), None),
                ("drop".into(), Some("Irrelevant".into())),
            ]
            .into(),
        },
    };
    let second = DecisionQuestion {
        id: "b".into(),
        question: Question::Noul {
            instructions: Instructions::Text("Useful?".into()),
        },
    };
    let result = model
        .ask_all("context", &[first.clone(), second])
        .await
        .unwrap();
    assert_eq!(result.answers["a"].choice.as_deref(), Some("keep"));
    assert_eq!(result.answers["b"].noul, Some(0.6));
    assert_eq!(result.usage.input_tokens, 22);
    assert_eq!(result.usage.output_tokens, 2);
    assert!(matches!(
        model.ask_all("context", &[first.clone(), first]).await,
        Err(Error::BadRequest(_))
    ));
}

#[tokio::test]
async fn system_one_retries_smaller_batches_after_an_http_size_rejection() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(|request: &Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            let questions = body["questions"].as_object().unwrap();
            if questions.len() > 1 {
                ResponseTemplate::new(413)
            } else {
                let id = questions.keys().next().unwrap();
                ResponseTemplate::new(200)
                    .insert_header("x-hindsight-decision-model", "hs-decide-1-flash")
                    .set_body_json(json!({"answers":{id:{"noul":0.6}}}))
            }
        })
        .expect(3)
        .mount(&server)
        .await;
    let model = DecisionModel::from_config(
        &config(json!({
            "decision_model_provider":"hindsight", "decision_model_base_url":server.uri(),
            "decision_model_api_key":"decision-key",
        })),
        DecisionOperation::Recall,
    )
    .unwrap()
    .unwrap();
    let questions = ["a", "b"].map(|id| DecisionQuestion {
        id: id.into(),
        question: Question::Noul {
            instructions: Instructions::Text("Useful?".into()),
        },
    });
    let reply = model.ask_all("state", &questions).await.unwrap();
    assert_eq!(
        reply.answers.keys().map(String::as_str).collect::<Vec<_>>(),
        ["a", "b"]
    );
}

#[tokio::test]
async fn system_one_rejects_later_oversized_questions_before_sending_any_batch() {
    let server = MockServer::start().await;
    let model = DecisionModel::from_config(
        &config(json!({
            "decision_model_provider":"typesafe", "decision_model_base_url":server.uri(),
            "decision_model_api_key":"decision-key", "decision_model_max_questions":1,
            "decision_model_max_request_tokens":100,
        })),
        DecisionOperation::Recall,
    )
    .unwrap()
    .unwrap();
    let questions = [
        ("first", "Useful?".to_owned()),
        ("too-large", " too large".repeat(250)),
    ]
    .map(|(id, question)| DecisionQuestion {
        id: id.into(),
        question: Question::Noul {
            instructions: Instructions::Text(question),
        },
    });
    let result = model.ask_all("state", &questions).await;
    assert!(matches!(result, Err(Error::BadRequest(message)) if message.contains("token window")));
    assert_eq!(server.received_requests().await.unwrap().len(), 0);
}

#[test]
fn decision_key_inheritance_requires_the_same_destination() {
    let settings = config(json!({
        "decision_model_provider":"typesafe", "decision_model_base_url":"https://office.invalid/system",
        "decision_model_api_key":"fixture",
        "reflect_decision_model_base_url":"https://office.invalid/other",
        "consolidation_decision_model_provider":"none",
    }));
    assert!(
        DecisionModel::from_config(&settings, DecisionOperation::Recall)
            .unwrap()
            .is_some()
    );
    assert!(matches!(
        DecisionModel::from_config(&settings, DecisionOperation::Reflect),
        Err(Error::BadRequest(_))
    ));
    assert!(
        DecisionModel::from_config(&settings, DecisionOperation::Consolidation)
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn hindsight_decision_requires_the_serving_plugin_and_sends_assets() {
    let server = MockServer::start().await;
    for (id, response) in [
        (
            "with-plugin",
            ResponseTemplate::new(200)
                .insert_header("x-hindsight-decision-model", "hs-decide-1-flash")
                .set_body_json(json!({"answers":{"with-plugin":{"score":2.0}}})),
        ),
        (
            "html",
            ResponseTemplate::new(200).set_body_string("<html>proxy</html>"),
        ),
        ("missing-route", ResponseTemplate::new(404)),
        ("unauthorized", ResponseTemplate::new(401)),
    ] {
        Mock::given(method("POST")).and(path("/v1/systemone"))
            .and(header("typesafe-danger-zone-images", "true"))
            .and(body_partial_json(json!({"questions":{id:{"type":"score"}},"assets":{"[[picture-1]]":{"type":"image","format":"png"}}})))
            .respond_with(response).expect(1).mount(&server).await;
    }
    let model = DecisionModel::from_config(
        &config(json!({
            "decision_model_provider":"hindsight", "decision_model_base_url":server.uri(),
            "decision_model_api_key":"decision-key",
        })),
        DecisionOperation::Recall,
    )
    .unwrap()
    .unwrap();
    let asset = Asset {
        id: "[[picture-1]]".into(),
        format: ImageFormat::Png,
        data_base64: "aGVsbG8=".into(),
    };
    let question = |id: &str| DecisionQuestion {
        id: id.into(),
        question: Question::Score {
            instructions: Instructions::Text("Score the picture".into()),
            criteria: vec!["low".into(), "high".into()],
        },
    };
    assert_eq!(
        model
            .ask(
                "context",
                &[question("with-plugin")],
                std::slice::from_ref(&asset)
            )
            .await
            .unwrap()
            .answers["with-plugin"]
            .score,
        Some(2.0)
    );
    for id in ["html", "missing-route"] {
        let result = model
            .ask("context", &[question(id)], std::slice::from_ref(&asset))
            .await;
        assert!(
            matches!(result, Err(Error::Upstream(reason)) if reason.contains("serving plugin"))
        );
    }
    assert!(matches!(
        model
            .ask("context", &[question("unauthorized")], &[asset])
            .await,
        Err(Error::Rejected { status: 401, .. })
    ));
}

#[derive(Default)]
struct RecordingEmbedder {
    calls: AtomicUsize,
    owned_calls: AtomicUsize,
    failure: Option<fn() -> Error>,
}

#[async_trait]
impl Embedder for RecordingEmbedder {
    fn dimension(&self) -> usize {
        1
    }
    async fn embed_documents(&self, docs: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if let Some(failure) = self.failure {
            return Err(failure());
        }
        Ok(docs
            .iter()
            .map(|doc| vec![doc.parse::<f32>().unwrap()])
            .collect())
    }
    async fn embed_query(&self, _query: &str) -> Result<Vec<f32>> {
        Ok(vec![42.0])
    }
    async fn embed_documents_owned(&self, docs: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.owned_calls.fetch_add(1, Ordering::Relaxed);
        self.embed_documents(&docs).await
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 1,
        }
    }
}

#[tokio::test]
async fn coalesces_documents_and_gives_each_caller_its_vectors_in_order() {
    let inner = Arc::new(RecordingEmbedder::default());
    let embedder = CoalescingEmbedder::new(
        inner.clone(),
        NonZeroUsize::new(4).unwrap(),
        Duration::from_millis(100),
    )
    .unwrap();
    let left = vec!["1".into(), "2".into()];
    let right = ["3".into(), "4".into()];
    let (a, b, q) = tokio::try_join!(
        embedder.embed_documents_owned(left),
        embedder.embed_documents(&right),
        embedder.embed_query("query")
    )
    .unwrap();
    assert_eq!(a, [[1.0], [2.0]]);
    assert_eq!(b, [[3.0], [4.0]]);
    assert_eq!(q, [42.0]);
    assert_eq!(inner.calls.load(Ordering::Relaxed), 1);
    assert_eq!(inner.owned_calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn shared_embedding_failures_keep_the_backend_error_types() {
    let failures: [fn() -> Error; 3] = [
        || Error::Overloaded("embedding quota exhausted".into()),
        || Error::Rejected {
            status: 429,
            reason: "rate limited".into(),
        },
        || Error::Cancelled,
    ];
    for failure in failures {
        let inner = Arc::new(RecordingEmbedder {
            failure: Some(failure),
            ..Default::default()
        });
        let embedder = CoalescingEmbedder::new(
            inner.clone(),
            NonZeroUsize::new(2).unwrap(),
            Duration::from_millis(100),
        )
        .unwrap();
        let docs = ["1".into()];
        let (left, right) = tokio::join!(
            embedder.embed_documents(&docs),
            embedder.embed_documents(&docs)
        );
        let expected = failure();
        for reply in [left, right] {
            let error = reply.unwrap_err();
            assert_eq!(
                std::mem::discriminant(&error),
                std::mem::discriminant(&expected)
            );
            assert_eq!(error.to_string(), expected.to_string());
        }
        assert_eq!(inner.calls.load(Ordering::Relaxed), 1);
    }
}

#[tokio::test]
async fn embedding_recovery_probes_are_shared_during_an_outage() {
    let backend = Arc::new(RecordingEmbedder {
        failure: Some(|| Error::Overloaded("offline".into())),
        ..Default::default()
    });
    let embedder = CoalescingEmbedder::new(
        backend.clone(),
        NonZeroUsize::new(4).unwrap(),
        Duration::ZERO,
    )
    .unwrap();
    embedder.ensure_documents_reachable().await.unwrap();
    assert_eq!(backend.calls.load(Ordering::Relaxed), 0);
    assert!(embedder.embed_documents(&["1".into()]).await.is_err());
    let (one, two, three) = tokio::join!(
        embedder.ensure_documents_reachable(),
        embedder.ensure_documents_reachable(),
        embedder.ensure_documents_reachable()
    );
    for result in [one, two, three] {
        assert!(matches!(result, Err(Error::ProviderDeferred { .. })));
    }
    assert_eq!(backend.calls.load(Ordering::Relaxed), 2);
    assert_eq!(embedder.embed_query("query").await.unwrap(), [42.0]);
}

/// A deterministic provider with cost proportional to its internal request batches.
struct MixedBatchEmbedder;
#[async_trait]
impl Embedder for MixedBatchEmbedder {
    fn dimension(&self) -> usize {
        1
    }
    async fn embed_documents(&self, docs: &[String]) -> Result<Vec<Vec<f32>>> {
        let groups = u32::try_from(docs.len().div_ceil(64)).unwrap();
        tokio::time::sleep(Duration::from_millis(3) * groups).await;
        Ok(docs
            .iter()
            .map(|doc| vec![doc.parse::<f32>().unwrap()])
            .collect())
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
        Ok(vec![42.0])
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "mixed-batch".into(),
            dimension: 1,
        }
    }
}

async fn mixed_batch_trial(split_large: bool) -> (Duration, Duration) {
    let embedder = CoalescingEmbedder::new(
        Arc::new(MixedBatchEmbedder),
        NonZeroUsize::new(if split_large { 64 } else { 2048 }).unwrap(),
        Duration::from_millis(1),
    )
    .unwrap();
    let started = std::time::Instant::now();
    let requests = (0..2048).map(|value| value.to_string()).collect::<Vec<_>>();
    let large = async {
        let vectors = embedder.embed_documents_owned(requests).await.unwrap();
        assert_eq!(
            vectors,
            (0..2048_u16)
                .map(|value| vec![f32::from(value)])
                .collect::<Vec<_>>()
        );
    };
    let small = async {
        tokio::time::sleep(Duration::from_millis(4)).await;
        let mut samples = Vec::new();
        for i in 0..16_u16 {
            let next = std::time::Instant::now();
            assert_eq!(
                embedder.embed_documents(&[i.to_string()]).await.unwrap(),
                [[f32::from(i)]]
            );
            samples.push(next.elapsed());
        }
        samples.sort_unstable();
        samples[15]
    };
    let ((), small_tail) = tokio::join!(large, small);
    (started.elapsed(), small_tail)
}

#[tokio::test]
async fn large_document_calls_yield_in_ordered_bounded_chunks() {
    let inner = Arc::new(RecordingEmbedder::default());
    let embedder =
        CoalescingEmbedder::new(inner.clone(), NonZeroUsize::new(2).unwrap(), Duration::ZERO)
            .unwrap();
    let texts = (0..19_u16)
        .map(|value| value.to_string())
        .collect::<Vec<_>>();
    let expected = (0..19_u16)
        .map(|value| vec![f32::from(value)])
        .collect::<Vec<_>>();
    assert_eq!(embedder.embed_documents(&texts).await.unwrap(), expected);
    assert_eq!(inner.calls.load(Ordering::Relaxed), 3);
    assert_eq!(
        embedder.embed_documents_owned(texts).await.unwrap(),
        expected
    );
    assert_eq!(inner.calls.load(Ordering::Relaxed), 6);
}

#[tokio::test]
#[ignore = "release mixed embedding batch fairness benchmark"]
async fn benchmark_mixed_embedding_fairness() {
    let mut totals = [Vec::new(), Vec::new()];
    let mut tails = [Vec::new(), Vec::new()];
    for trial in 0..6 {
        for split in [trial % 2 == 0, trial % 2 != 0] {
            let (total, tail) = mixed_batch_trial(split).await;
            if trial > 0 {
                totals[usize::from(split)].push(total);
                tails[usize::from(split)].push(tail);
            }
        }
    }
    for (i, (total, tail)) in totals.iter_mut().zip(&mut tails).enumerate() {
        total.sort_unstable();
        tail.sort_unstable();
        eprintln!(
            "mixed batch variant={i}: total median {:?}, short-call tail median {:?}",
            total[2], tail[2]
        );
    }
}

#[tokio::test]
#[ignore = "release query-role batching benchmark"]
async fn benchmark_query_role_batching() {
    use futures_util::{StreamExt, TryStreamExt, stream};
    use std::time::Instant;
    let server = MockServer::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    let measuring = Arc::new(std::sync::atomic::AtomicBool::new(false));
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with({
            let calls = calls.clone();
            let measuring = measuring.clone();
            move |request: &Request| {
                calls.fetch_add(1, Ordering::Relaxed);
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                if measuring.load(Ordering::Relaxed) {
                    assert_eq!(body["model"], "query-role");
                }
                let data: Vec<_> = body["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .rev()
                    .map(|(index, input)| {
                        let input = input.as_str().unwrap();
                        if measuring.load(Ordering::Relaxed) {
                            assert!(input.starts_with("q: "));
                        }
                        json!({"index":index,"embedding":[input.len(),1]})
                    })
                    .collect();
                ResponseTemplate::new(200)
                    .set_body_json(json!({"data":data}))
                    .set_delay(Duration::from_millis(12))
            }
        })
        .mount(&server)
        .await;
    let embedder = embed::from_config(&config(json!({
        "embeddings_provider":"openai",
        "embeddings_openai_base_url":format!("{}/v1",server.uri()),
        "embeddings_openai_api_key":"fixture",
        "embeddings_openai_dimensions":2,
        "embeddings_openai_batch_size":32,
        "query_embeddings_openai_model":"query-role",
        "embeddings_openai_model":"document-role",
        "embeddings_query_prefix":"q: ",
         "embeddings_passage_prefix":"d: ",
    })))
    .await
    .unwrap();
    measuring.store(true, Ordering::Relaxed);
    for count in [1, 8, 32] {
        let input: Vec<_> = (0..count).map(|n| "x".repeat(n + 1)).collect();
        let mut single = Vec::new();
        let mut batch = Vec::new();
        let mut expected = None;
        for trial in 0..7 {
            for batched in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                let before = calls.load(Ordering::Relaxed);
                let result: Vec<Vec<f32>> = if batched {
                    embedder.embed_queries(&input).await.unwrap()
                } else {
                    stream::iter(&input)
                        .map(|text| embedder.embed_query(text))
                        .buffered(4)
                        .try_collect()
                        .await
                        .unwrap()
                };
                assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
                assert_eq!(
                    calls.load(Ordering::Relaxed) - before,
                    if batched { 1 } else { count }
                );
                if trial > 0 {
                    if batched {
                        batch.push(start.elapsed());
                    } else {
                        single.push(start.elapsed());
                    }
                }
            }
        }
        single.sort_unstable();
        batch.sort_unstable();
        eprintln!(
            "query batch n={count}: single {:?}, batch {:?}",
            single[3], batch[3]
        );
    }
}
