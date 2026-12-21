//! Status-only verification of the configured operation models.

use std::time::{Duration, Instant};

use hs_core::{
    Error, RequestContext, Result,
    config::{LlmOperation, LlmProvider},
};
use hs_models::llm::ModelSlot;
use rig_core::error::{ErrorKind, ProviderError};
use serde::Serialize;
use tokio::sync::Semaphore;

use crate::MemoryEngine;

/// Sanitized result of an operation's LLM connectivity check.
#[derive(Clone, Debug, Serialize)]
pub struct LlmOperationHealth {
    pub operation: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub latency_ms: Option<f64>,
}

impl MemoryEngine {
    /// Probe each distinct configured model once and return status only.
    /// # Errors
    /// Returns cancellation if the caller disconnects during a provider request.
    pub async fn check_bank_llm(
        &self,
        bank: &str,
        ctx: &RequestContext,
    ) -> Result<Vec<LlmOperationHealth>> {
        self.model_scope(
            bank,
            "llm_health",
            ctx,
            Box::pin(async {
                use LlmOperation::{Consolidation, Reflect, Retain};
                let mut outcomes: Vec<(LlmOperation, LlmOperationHealth)> = Vec::with_capacity(3);
                for (operation, model) in [
                    (Retain, &self.models.retain),
                    (Consolidation, &self.models.consolidation),
                    (Reflect, &self.models.reflect),
                ] {
                    let slot = self.config.llm_slot(operation);
                    let reused = outcomes.iter().find(|(previous, _)| {
                        let previous = self.config.llm_slot(*previous);
                        slot.provider == previous.provider
                            && slot.model == previous.model
                            && slot.base_url == previous.base_url
                            && slot.api_key == previous.api_key
                    });
                    let outcome = if let Some((_, outcome)) = reused {
                        LlmOperationHealth {
                            operation: operation.name(),
                            ..outcome.clone()
                        }
                    } else {
                        probe(operation, model, &self.llm_slots, ctx).await?
                    };
                    outcomes.push((operation, outcome));
                }
                Ok(outcomes.into_iter().map(|(_, result)| result).collect())
            }),
        )
        .await
    }
}
async fn probe(
    operation: LlmOperation,
    slot: &ModelSlot,
    capacity: &Semaphore,
    ctx: &RequestContext,
) -> Result<LlmOperationHealth> {
    let Some(model) = slot.model() else {
        return Ok(LlmOperationHealth {
            operation: operation.name(),
            ok: false,
            status: "not_configured",
            latency_ms: None,
        });
    };
    let budget = match slot.provider() {
        LlmProvider::Anthropic => 10,
        LlmProvider::Gemini | LlmProvider::VertexAi => 100,
        _ => 512,
    };
    let request = slot
        .request(hs_models::llm::Message::user("Say 'ok'"))
        .max_tokens(Some(budget));
    let started = Instant::now();
    let outcome = tokio::select! {
        ()=ctx.cancel.cancelled()=>return Err(Error::Cancelled),
        result=tokio::time::timeout(Duration::from_secs(10),async {
            let _permit=capacity.acquire().await.map_err(|_|Error::Cancelled)?;
            Ok::<_,Error>(hs_models::llm::model_call(model, "verification", request).await)
        })=>result,
    };
    let status = match outcome {
        Ok(Ok(Ok(_))) => "connected",
        Ok(Ok(Err(error))) => {
            let status = probe_error_status(&error);
            tracing::warn!(
                operation = operation.name(),
                status,
                "LLM connectivity check failed"
            );
            status
        }
        Ok(Err(error)) => return Err(error),
        Err(_) => "timeout",
    };
    Ok(LlmOperationHealth {
        operation: operation.name(),
        ok: status == "connected",
        status,
        latency_ms: Some(started.elapsed().as_secs_f64() * 1000.0),
    })
}
fn probe_error_status(error: &ProviderError) -> &'static str {
    if matches!(error, ProviderError::InvalidAuthentication(_))
        || error
            .provider_response()
            .and_then(|response| response.status)
            .is_some_and(|status| matches!(status.as_u16(), 401 | 403))
    {
        "auth_failed"
    } else if error.kind() == ErrorKind::Timeout {
        "timeout"
    } else {
        "unreachable"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hs_core::config::LlmSlotConfig;
    use serde_json::json;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };

    #[tokio::test]
    async fn disabled_slot_reports_not_configured_without_latency() {
        let config = LlmSlotConfig {
            provider: LlmProvider::None,
            ..LlmSlotConfig::default()
        };
        let slot = ModelSlot::new(&config, None).unwrap();
        let result = probe(
            LlmOperation::Retain,
            &slot,
            &Semaphore::new(1),
            &RequestContext::default(),
        )
        .await
        .unwrap();
        assert!(!result.ok);
        assert_eq!(result.status, "not_configured");
        assert_eq!(result.latency_ms, None);
    }

    #[tokio::test]
    #[ignore = "requires loopback for provider test"]
    async fn checks_live_completion_and_sanitizes_provider_errors() {
        let mock = MockServer::start().await;
        let config = LlmSlotConfig {
            provider: LlmProvider::OpenAi,
            base_url: Some(format!("{}/v1", mock.uri())),
            model: "fixture".into(),
            api_key: Some("fixture".into()),
            ..LlmSlotConfig::default()
        };
        let slot = ModelSlot::new(&config, None).unwrap();
        for (response,status) in [
            (ResponseTemplate::new(200).set_body_json(json!({
                "id":"chat-1","object":"chat.completion","created":1,"model":"fixture",
                "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}
            })),"connected"),
            (ResponseTemplate::new(401).set_body_string("secret provider failure"),"auth_failed"),
            (ResponseTemplate::new(500).set_body_string("secret provider failure"),"unreachable"),
        ] {
            mock.reset().await;
            Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(response).expect(1).mount(&mock).await;
            let result=probe(LlmOperation::Retain,&slot,&Semaphore::new(1),&RequestContext::default()).await.unwrap();
            assert_eq!(result.status,status);
            assert_eq!(result.ok,status=="connected");
            assert!(result.latency_ms.unwrap()>=0.0);
            assert!(!serde_json::to_string(&result).unwrap().contains("secret provider failure"));
            mock.verify().await;
        }
    }
}
