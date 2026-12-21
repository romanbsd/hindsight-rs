use hs_core::config::{HindsightConfig, LlmProvider, LlmSlotConfig};
use hs_models::llm::{FinishReason, LlmModels, ModelSlot};
use rig_core::{
    completion::{CachePoint, Effort, OnUnsupported, Reasoning, ServiceTier},
    providers::gemini::cached_content::{CachedContentRequest, NewCachedContent},
};
use serde_json::{Value, json};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path},
};

fn slot(server: &MockServer, provider: &str) -> LlmSlotConfig {
    LlmSlotConfig {
        provider: provider.parse().unwrap(),
        model: "fixture-model".into(),
        api_key: Some("fixture-token".into()),
        base_url: Some(server.uri()),
        ..LlmSlotConfig::default()
    }
}

fn openai_reply(reason: &str) -> Value {
    json!({
        "id": "chat-1", "object": "chat.completion", "created": 1, "model": "fixture-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content":"{\"answer\":\"green\"}"}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18,
                  "prompt_tokens_details": {"cached_tokens": 5},
                  "completion_tokens_details": {"reasoning_tokens": 3}}
    })
}

#[derive(schemars::JsonSchema)]
#[expect(dead_code, reason = "the fixture generates the response schema")]
struct Answer {
    answer: String,
}

#[tokio::test]
async fn openai_uses_rig_schemas_and_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer fixture-token"))
        .and(header("x-fixture", "value"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_reply("stop")))
        .expect(1)
        .mount(&server)
        .await;
    let mut config = slot(&server, "openai");
    config.base_url = Some(format!("{}/v1", server.uri()));
    config.default_headers = Some(serde_json::Map::from_iter([(
        "x-fixture".into(),
        json!("value"),
    )]));
    config.extra_body = Some(serde_json::Map::from_iter([("seed".into(), json!(42))]));
    let slot = ModelSlot::new(&config, None).unwrap();
    let request = slot
        .request("Name a color")
        .output_schema(schemars::schema_for!(Answer));
    let reply = slot.model().unwrap().call(request).await.unwrap();
    assert_eq!(reply.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(reply.usage.total_tokens, Some(18));
    assert_eq!(reply.usage.cached_input_tokens, Some(5));
    assert_eq!(reply.usage.reasoning_tokens, Some(3));
    let requests = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["response_format"]["json_schema"]["strict"], true);
    assert_eq!(body["response_format"]["json_schema"]["name"], "Answer");
    assert_eq!(
        body["response_format"]["json_schema"]["schema"]["required"],
        json!(["answer"])
    );
    assert_eq!(body["messages"][0]["content"], "Name a color");
    assert_eq!(body["seed"], 42);
    assert!(body.get("tools").is_none());
}

#[tokio::test]
async fn rig_preserves_rate_limit_headers_and_length_finishes() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("Retry-After", "4")
                .set_body_json(
                    json!({"error": {"message": "slow down", "type": "rate_limit_error"}}),
                ),
        )
        .expect(1)
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_reply("length")))
        .expect(1)
        .mount(&server)
        .await;
    let slot = ModelSlot::new(&slot(&server, "openai"), None).unwrap();
    let model = slot.model().unwrap();
    let error = model.call(slot.request("first")).await.unwrap_err();
    let hs_models::llm::ProviderError::ProviderResponse(error) = error else {
        panic!("expected Rig to preserve the provider response");
    };
    assert_eq!(error.status.map(|status| status.as_u16()), Some(429));
    assert_eq!(
        error.headers.as_ref().unwrap().get("retry-after").unwrap(),
        "4"
    );
    let reply = model.call(slot.request("second")).await.unwrap();
    assert_eq!(reply.finish_reason(), Some(FinishReason::Length));
}

#[tokio::test]
async fn configured_chat_gateways_use_rig_with_the_configured_origin() {
    let providers = [
        "groq",
        "minimax",
        "deepseek",
        "openrouter",
        "zai",
        "requesty",
        "opencode-go",
        "atlas",
        "meta",
        "volcano",
        "fireworks",
        "ollama-cloud",
        "lmstudio",
        "llamacpp",
        "bedrock",
        "litellm",
    ];
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/custom/chat/completions"))
        .and(header("authorization", "Bearer fixture-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_reply("stop")))
        .expect(providers.len() as u64)
        .mount(&server)
        .await;
    for provider in providers {
        let mut config = slot(&server, provider);
        config.base_url = Some(format!("{}/custom/", server.uri()));
        let slot = ModelSlot::new(&config, None).unwrap();
        let reply = slot
            .model()
            .unwrap()
            .call(slot.request(provider))
            .await
            .unwrap_or_else(|error| panic!("{provider}: {error}"));
        assert_eq!(
            reply.finish_reason(),
            Some(FinishReason::Stop),
            "{provider}"
        );
        assert_eq!(reply.usage.total_tokens, Some(18), "{provider}");
    }
}

#[tokio::test]
async fn lmstudio_accepts_a_bare_local_address_without_credentials() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_reply("stop")))
        .expect(1)
        .mount(&server)
        .await;
    let mut config = slot(&server, "lmstudio");
    config.api_key = None;
    let slot = ModelSlot::new(&config, None).unwrap();
    let reply = slot
        .model()
        .unwrap()
        .call(slot.request("prompt"))
        .await
        .unwrap();
    assert_eq!(reply.finish_reason(), Some(FinishReason::Stop));
    let requests = server.received_requests().await.unwrap();
    assert!(!requests[0].headers.contains_key("authorization"));
}

#[tokio::test]
async fn anthropic_uses_rig_cache_points() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "fixture-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id":"msg-1", "type":"message", "role":"assistant", "model":"fixture-model",
            "content":[{"type":"text","text":"Done"}], "stop_reason":"end_turn","stop_sequence":null,
            "usage":{"input_tokens":6,"output_tokens":3,"cache_read_input_tokens":10}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let slot = ModelSlot::new(&slot(&server, "anthropic"), None).unwrap();
    let mut request = slot.request("Continue").preamble("Stable prefix");
    request.cache_points.push(CachePoint::System);
    let response = slot.model().unwrap().call(request).await.unwrap();
    assert_eq!(response.usage.cached_input_tokens, Some(10));
    let requests = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["system"][0]["text"], "Stable prefix");
    assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
    assert_eq!(body["max_tokens"], 64_000);
}

#[tokio::test]
async fn gemini_uses_rig_cached_contents_and_safety_options() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/cachedContents"))
        .and(header("x-goog-api-key", "fixture-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "name":"cachedContents/fixture", "model":"models/fixture-model"
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1beta/models/fixture-model:generateContent"))
        .and(header("x-goog-api-key", "fixture-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates":[{"content":{"parts":[{"text":"ok"}],"role":"model"},"finishReason":"STOP"}],
            "usageMetadata":{"promptTokenCount":20,"cachedContentTokenCount":13,"candidatesTokenCount":4,"totalTokenCount":24}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let config = slot(&server, "gemini");
    let safety =
        json!([{"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_MEDIUM_AND_ABOVE"}]);
    let slot = ModelSlot::new(&config, Some(&safety)).unwrap();
    let cache = slot
        .gemini_cached_contents()
        .unwrap()
        .call(CachedContentRequest::Create(
            NewCachedContent::new("fixture-model").system_instruction("prefix"),
        ))
        .await
        .unwrap()
        .resource()
        .unwrap();
    let request = slot
        .request("question")
        .additional_params(json!({"cachedContent": cache.name}));
    let response = slot.model().unwrap().call(request).await.unwrap();
    assert_eq!(response.usage.cached_input_tokens, Some(13));
    let requests = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(body["cachedContent"], "cachedContents/fixture");
    assert_eq!(body["safetySettings"], safety);
    assert!(body["systemInstruction"].is_null());
}

#[test]
fn gemini_safety_defaults_are_available_to_multiple_slots_and_yield_to_explicit_options() {
    let config: HindsightConfig = serde_json::from_value(json!({
        "llm": { "provider": "gemini" },
        "retain_llm": {"extra_body": {"safetySettings": []}},
        "reflect_llm": {"provider": "none"},
        "llm_gemini_safety_settings": {"HARM_CATEGORY_HARASSMENT":"BLOCK_MEDIUM_AND_ABOVE"},
    }))
    .unwrap();
    let models = LlmModels::from_config(&config).unwrap();
    let expected =
        json!([{"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_MEDIUM_AND_ABOVE"}]);
    for slot in [&models.base, &models.consolidation] {
        assert_eq!(slot.provider(), LlmProvider::Gemini);
        assert!(slot.model().is_some() && slot.gemini_cached_contents().is_some());
        assert_eq!(
            slot.request("probe").additional_params.unwrap()["safetySettings"],
            expected
        );
    }
    assert_eq!(
        models.retain.request("probe").additional_params.unwrap()["safetySettings"],
        json!([])
    );
    assert!(models.reflect.model().is_none() && models.reflect.gemini_cached_contents().is_none());
}

#[test] // D-043
fn malformed_global_gemini_safety_settings_fail_only_for_slots_using_them() {
    let defaults = serde_json::from_value::<HindsightConfig>(json!({
        "llm": { "provider": "none" },
        "retain_llm": {"provider": "gemini", "extra_body": {"safetySettings": []}},
        "reflect_llm": {"provider": "gemini"},
    }))
    .unwrap();
    for (invalid, diagnostic) in [
        (json!(42), "list of objects or a category-to-threshold map"),
        (json!([null]), "entry 1"),
        (
            json!([{"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_MEDIUM_AND_ABOVE"}, {}]),
            "entry 2",
        ),
        (json!([{"category":"", "threshold":"value"}]), "entry 1"),
        (json!([{"category":"value", "threshold":2}]), "entry 1"),
        (json!({"category":null}), "map nonempty categories"),
        (json!({" ": "value"}), "map nonempty categories"),
        (json!({"category":" "}), "map nonempty categories"),
    ] {
        assert!(ModelSlot::new(&defaults.llm, Some(&invalid)).is_ok());
        assert!(ModelSlot::new(&defaults.retain_llm, Some(&invalid)).is_ok());
        let mut config = defaults.clone();
        config.llm_gemini_safety_settings = Some(invalid);
        let error = LlmModels::from_config(&config).unwrap_err().to_string();
        assert!(error.contains("reflect LLM slot"), "{error}");
        assert!(error.contains("LLM_GEMINI_SAFETY_SETTINGS"), "{error}");
        assert!(error.contains(diagnostic), "{error}");
    }
}

#[tokio::test]
async fn openai_responses_uses_the_native_wire_without_server_storage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id":"resp_1","object":"response","status":"completed","model":"fixture-model",
            "output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed",
                "content":[{"type":"output_text","text":"answer","annotations":[]}]}]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let slot = ModelSlot::new(&slot(&server, "openai-responses"), None).unwrap();
    let reply = slot
        .model()
        .unwrap()
        .call(slot.request("question"))
        .await
        .unwrap();
    assert_eq!(reply.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(reply.choice.len(), 1);
    let requests = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["store"], false);
    assert!(body.get("input").is_some());
}

#[tokio::test]
async fn llm_http_redirects_do_not_forward_credentials() {
    let server = MockServer::start().await;
    let other = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(header("authorization", "Bearer fixture-token"))
        .respond_with(ResponseTemplate::new(307).insert_header("Location", other.uri()))
        .expect(1)
        .mount(&server)
        .await;
    let slot = ModelSlot::new(&slot(&server, "openai"), None).unwrap();
    assert!(
        slot.model()
            .unwrap()
            .call(slot.request("test"))
            .await
            .is_err()
    );
    assert_eq!(other.received_requests().await.unwrap().len(), 0);
}

#[tokio::test]
async fn ollama_uses_the_native_wire_and_context_window() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
             "model":"fixture-model","created_at":"2026-01-01T00:00:00Z",
             "message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop",
             "prompt_eval_count":3,"eval_count":2
        })))
        .expect(3)
        .mount(&server)
        .await;
    let mut config = slot(&server, "ollama");
    config.base_url = Some(format!("{}/v1", server.uri()));
    config.ollama_num_ctx = Some(8192);
    for extra in [
        None,
        Some(json!({"top_k": 12})),
        Some(json!({"num_ctx": 4096})),
    ] {
        config.extra_body =
            extra.map(|options| serde_json::Map::from_iter([("options".into(), options)]));
        let slot = ModelSlot::new(&config, None).unwrap();
        let response = slot
            .model()
            .unwrap()
            .call(slot.request("hi"))
            .await
            .unwrap();
        assert_eq!(response.usage.input_tokens, Some(3));
    }
    let requests = server.received_requests().await.unwrap();
    for (request, expected) in requests.iter().zip([8192, 8192, 4096]) {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["options"]["num_ctx"], expected);
    }
    let body: Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(body["options"]["top_k"], 12);
}

#[test]
fn resolved_slots_preserve_model_selection_and_none() {
    let config = HindsightConfig::from_env_vars([
        ("HINDSIGHT_API_LLM_PROVIDER", "openai"),
        ("HINDSIGHT_API_LLM_MODEL", "base-model"),
        ("HINDSIGHT_API_RETAIN_LLM_MODEL", "retain-model"),
        ("HINDSIGHT_API_LLM_REASONING_EFFORT", "low"),
        ("HINDSIGHT_API_RETAIN_LLM_OPENAI_SERVICE_TIER", "flex"),
        ("HINDSIGHT_API_REFLECT_LLM_PROVIDER", "none"),
    ])
    .unwrap();
    let models = LlmModels::from_config(&config).unwrap();
    assert_eq!(models.base.model().unwrap().id(), Some("base-model"));
    assert_eq!(models.retain.model().unwrap().id(), Some("retain-model"));
    let request = models.retain.request("prompt");
    assert_eq!(request.temperature, Some(0.1));
    assert_eq!(
        request.options.reasoning,
        Some(Reasoning::Effort(Effort::Low))
    );
    assert_eq!(request.options.service_tier, Some(ServiceTier::Flex));
    assert_eq!(request.options.on_unsupported, Some(OnUnsupported::Ignore));
    assert!(models.base.request("prompt").options.service_tier.is_none());
    assert!(models.reflect.model().is_none());
    assert!(models.base.gemini_cached_contents().is_none());
    assert_eq!(
        models.consolidation.model().unwrap().id(),
        Some("base-model")
    );
}

#[test]
fn invalid_request_defaults_name_the_slot_and_setting_before_transport_setup() {
    let config = HindsightConfig::from_env_vars([
        (
            "HINDSIGHT_API_RETAIN_LLM_REASONING_EFFORT",
            "private-fixture",
        ),
        ("HINDSIGHT_API_RETAIN_LLM_BASE_URL", "not-an-http-url"),
    ])
    .unwrap();
    let error = LlmModels::from_config(&config).unwrap_err().to_string();
    assert!(
        error.contains("retain LLM slot") && error.contains("REASONING_EFFORT"),
        "{error}"
    );
    assert!(!error.contains("private-fixture") && !error.contains("BASE_URL"));
}

#[tokio::test] // D-048
async fn shared_http_transport_preserves_slot_credentials() {
    for different_origins in [false, true] {
        let base = MockServer::start().await;
        let other = if different_origins {
            Some(MockServer::start().await)
        } else {
            None
        };
        let retain = other.as_ref().unwrap_or(&base);
        for (server, credential) in [
            (&base, "Bearer base-fixture"),
            (retain, "Bearer retain-fixture"),
        ] {
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .and(header("authorization", credential))
                .respond_with(ResponseTemplate::new(200).set_body_json(openai_reply("stop")))
                .expect(1)
                .mount(server)
                .await;
        }
        let config = HindsightConfig::from_env_vars([
            ("HINDSIGHT_API_LLM_BASE_URL", base.uri().as_str()),
            ("HINDSIGHT_API_LLM_API_KEY", "base-fixture"),
            ("HINDSIGHT_API_RETAIN_LLM_BASE_URL", retain.uri().as_str()),
            ("HINDSIGHT_API_RETAIN_LLM_API_KEY", "retain-fixture"),
        ])
        .unwrap();
        let models = LlmModels::from_config(&config).unwrap();
        for slot in [&models.base, &models.retain] {
            let reply = slot
                .model()
                .unwrap()
                .call(slot.request("prompt"))
                .await
                .unwrap();
            assert_eq!(reply.finish_reason(), Some(FinishReason::Stop));
        }
    }
}

#[test]
fn unsafe_endpoints_fail_during_construction() {
    for address in [
        "ftp://localhost",
        "https://secret@example.invalid",
        "https://example.invalid?key=secret",
        "https://example.invalid/#secret",
    ] {
        let config = LlmSlotConfig {
            base_url: Some(address.into()),
            ..LlmSlotConfig::default()
        };
        let error = ModelSlot::new(&config, None).unwrap_err().to_string();
        assert!(error.contains("base URL"));
        assert!(!error.contains("secret"));
    }
    let config = LlmSlotConfig {
        provider: LlmProvider::LiteLlm,
        ..LlmSlotConfig::default()
    };
    assert!(
        ModelSlot::new(&config, None)
            .unwrap_err()
            .to_string()
            .contains("gateway")
    );
}

#[test]
fn invalid_provider_options_fail_before_requests() {
    for (config, expected) in [
        (
            LlmSlotConfig {
                provider: LlmProvider::Mock,
                ..LlmSlotConfig::default()
            },
            "test-only",
        ),
        #[cfg(feature = "vertexai")]
        (
            LlmSlotConfig {
                provider: LlmProvider::VertexAi,
                api_key: Some("fixture-token".into()),
                ..LlmSlotConfig::default()
            },
            "Google credentials",
        ),
        #[cfg(feature = "vertexai")]
        (
            LlmSlotConfig {
                provider: LlmProvider::VertexAi,
                model: "projects/project/models/model".into(),
                ..LlmSlotConfig::default()
            },
            "Google model ID",
        ),
        (
            LlmSlotConfig {
                connect_timeout: 0.0,
                ..LlmSlotConfig::default()
            },
            "CONNECT_TIMEOUT",
        ),
        (
            LlmSlotConfig {
                default_headers: Some(serde_json::Map::from_iter([(
                    "invalid header name".into(),
                    json!("fixture-token"),
                )])),
                ..LlmSlotConfig::default()
            },
            "HTTP header",
        ),
        (
            LlmSlotConfig {
                provider: LlmProvider::Ollama,
                ollama_num_ctx: Some(0),
                ..LlmSlotConfig::default()
            },
            "positive integer",
        ),
        (
            LlmSlotConfig {
                reasoning_effort: Some("invalid".into()),
                ..LlmSlotConfig::default()
            },
            "reasoning effort",
        ),
        (
            LlmSlotConfig {
                openai_service_tier: Some("invalid".into()),
                ..LlmSlotConfig::default()
            },
            "service tier",
        ),
    ] {
        let error = ModelSlot::new(&config, None).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
        assert!(!error.contains("fixture-token"));
    }
}

#[test]
fn programmatic_slots_reject_invalid_numeric_settings_before_model_setup() {
    for (setting, slot) in [
        (
            "TEMPERATURE",
            LlmSlotConfig {
                temperature: Some(3.0),
                ..LlmSlotConfig::default()
            },
        ),
        (
            "TEMPERATURE",
            LlmSlotConfig {
                temperature: Some(f64::NAN),
                ..LlmSlotConfig::default()
            },
        ),
        (
            "TIMEOUT",
            LlmSlotConfig {
                timeout: f64::MAX,
                ..LlmSlotConfig::default()
            },
        ),
        (
            "INITIAL_BACKOFF",
            LlmSlotConfig {
                initial_backoff: f64::INFINITY,
                ..LlmSlotConfig::default()
            },
        ),
        (
            "MAX_BACKOFF",
            LlmSlotConfig {
                max_backoff: -1.0,
                ..LlmSlotConfig::default()
            },
        ),
    ] {
        let invalid = LlmSlotConfig {
            base_url: Some("fixture-private".into()),
            ..slot
        };
        let error = ModelSlot::new(&invalid, None).unwrap_err().to_string();
        assert!(
            error.contains(setting) && !error.contains("BASE_URL"),
            "{error}"
        );
        assert!(!error.contains("fixture-private"));
    }
}

#[cfg(not(feature = "vertexai"))]
#[test] // D-047
fn vertex_requires_the_optional_feature() {
    let config =
        HindsightConfig::from_env_vars([("HINDSIGHT_API_LLM_PROVIDER", "vertexai")]).unwrap();
    let error = LlmModels::from_config(&config).unwrap_err().to_string();
    assert!(
        error.contains("hs-models/vertexai Cargo feature"),
        "{error}"
    );
}

#[test]
fn provider_refusal_and_quota_preserve_native_classification() {
    use hs_core::Error;
    use hs_models::llm::{ProviderError, classify_provider_error};
    use http::{HeaderMap, HeaderValue, StatusCode};

    for status in [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN] {
        let error = classify_provider_error(ProviderError::from_http_response(status, "fixture"));
        assert!(
            matches!(error, Error::ProviderAuth { status: code, .. } if code == status.as_u16())
        );
    }
    let mut headers = HeaderMap::new();
    headers.insert("retry-after", HeaderValue::from_static("259200"));
    let error = classify_provider_error(
        ProviderError::from_http_response(StatusCode::TOO_MANY_REQUESTS, "quota")
            .with_response_headers(Some(headers)),
    );
    assert!(
        matches!(error, Error::ProviderDeferred { retry_after, .. } if retry_after == std::time::Duration::from_hours(72))
    );
    assert!(matches!(
        classify_provider_error(ProviderError::from_http_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "temporary"
        )),
        Error::Other(_)
    ));
    let blocked = ProviderError::from_http_response(
        StatusCode::BAD_REQUEST,
        r#"{"error":{"code":"content_policy_violation"}}"#,
    );
    assert!(matches!(
        classify_provider_error(blocked),
        Error::ProviderContentPolicy
    ));
}
