//! Native Rig calls with one corrective turn and bounded provider retries.
use super::{
    normalize::{self, Actions, AnswerContext},
    prompt::BatchPrompt,
};
use hs_core::{
    Error, RequestContext,
    config::{HindsightConfig, LlmProvider},
};
use hs_models::llm::{FinishReason, Message, ModelSlot, ProviderError};
use rig_core::completion::CachePoint;
use schemars::Schema;
use serde_json::{Value, json};
use std::{
    sync::{Arc, LazyLock},
    time::Duration,
};
use tokio::sync::Semaphore;

#[derive(Debug)]
pub(super) enum BatchError {
    Input(Error),
    StaleSources,
    Outage(Error),
    Fatal(Error),
}
impl From<Error> for BatchError {
    fn from(error: Error) -> Self {
        Self::Fatal(error)
    }
}
pub(super) type BatchResult<T> = std::result::Result<T, BatchError>;

pub(super) struct Calls<'a> {
    pub slot: &'a ModelSlot,
    pub config: &'a HindsightConfig,
    pub context: &'a RequestContext,
    pub permits: &'a Semaphore,
    pub cpu_slots: &'a Arc<Semaphore>,
}
impl Calls<'_> {
    async fn call(
        &self,
        user: &str,
        system: Option<&str>,
        schema: &Schema,
        correction: Option<(&str, &str)>,
    ) -> BatchResult<String> {
        let model = self
            .slot
            .model()
            .ok_or_else(|| Error::BadRequest("Consolidation requires an LLM provider".into()))?;
        let attempts = usize::try_from(self.config.consolidation_max_attempts)
            .ok()
            .filter(|n| (1..=10).contains(n))
            .ok_or_else(|| Error::BadRequest("Invalid consolidation retry count".into()))?;
        for attempt in 0..attempts {
            self.context.check_cancelled()?;
            let mut request = self
                .slot
                .request(correction.map_or(user, |(_, message)| message))
                .output_schema(schema.clone());
            if let Some(system) = system {
                request = request.preamble(system);
                if self.slot.provider() == LlmProvider::Anthropic {
                    request.cache_points.push(CachePoint::System);
                }
            }
            if let Some(maximum) = self.config.consolidation_max_completion_tokens {
                request =
                    request.max_tokens(u64::try_from(maximum).ok().filter(|&n| n > 0).ok_or_else(
                        || Error::BadRequest("Invalid consolidation completion budget".into()),
                    )?);
            }
            if let Some((answer, _)) = correction {
                request.chat_history.push(Arc::new(Message::user(user)));
                request
                    .chat_history
                    .push(Arc::new(Message::assistant(answer)));
            }
            let reply = tokio::select! {()=self.context.cancel.cancelled()=>return Err(BatchError::Fatal(Error::Cancelled)),result=async{
                let _permit=self.permits.acquire().await.map_err(|_|Error::Cancelled)?;
                Ok::<_,Error>(hs_models::llm::model_call(model, "consolidation", request).await)
            }=>result?};
            match reply {
                Ok(reply) => {
                    hs_models::llm::completion_policy(&reply)?;
                    if reply.finish_reason() == Some(FinishReason::Length) {
                        return Err(BatchError::Input(Error::Upstream(
                            "Consolidation exceeded the model's output limit".into(),
                        )));
                    }
                    let body = reply.text();
                    if body.len() > 16 * 1024 * 1024 {
                        return Err(BatchError::Input(Error::Upstream(
                            "Consolidation response exceeds the 16 MiB parsing limit".into(),
                        )));
                    }
                    return Ok(body);
                }
                Err(error) => {
                    let outage = is_outage(&error);
                    if outage && attempt + 1 < attempts {
                        tokio::select! {()=self.context.cancel.cancelled()=>return Err(BatchError::Fatal(Error::Cancelled)),()=tokio::time::sleep(Duration::from_secs(1<<attempt.min(3)))=>{}}
                    } else {
                        let input =
                            matches!(error, ProviderError::Json(_) | ProviderError::Response(_))
                                || error.provider_response_status().is_some_and(|status| {
                                    matches!(status.as_u16(), 400 | 413 | 422)
                                });
                        let error = hs_models::llm::classify_provider_error(error);
                        if matches!(
                            error,
                            Error::ProviderContentPolicy
                                | Error::ProviderAuth { .. }
                                | Error::ProviderDeferred { .. }
                        ) {
                            return Err(BatchError::Fatal(error));
                        }
                        return Err(if outage {
                            BatchError::Outage(error)
                        } else if input {
                            BatchError::Input(error)
                        } else {
                            BatchError::Fatal(error)
                        });
                    }
                }
            }
        }
        Err(BatchError::Fatal(Error::Upstream(
            "Consolidation retries exhausted".into(),
        )))
    }

    pub async fn answer(
        &self,
        prompt: &BatchPrompt,
        context: &AnswerContext<'_>,
    ) -> BatchResult<Actions> {
        let first = Arc::new(
            self.call(&prompt.user, Some(&prompt.system), &prompt.schema, None)
                .await?,
        );
        match self.normalize_reply(&first, context).await {
            Ok(actions) => Ok(actions),
            Err(BatchError::Input(error)) => {
                let correction = format!(
                    "Your previous answer was discarded: {error}. Answer again with the same decisions as ONE JSON object, {{\"facts\": [...], \"deletes\": [...]}}, following the schema. Name every fact and provide the full updated observation text for a change or end."
                );
                let second = Arc::new(
                    self.call(
                        &prompt.user,
                        Some(&prompt.system),
                        &prompt.schema,
                        Some((&first, &correction)),
                    )
                    .await?,
                );
                self.normalize_reply(&second, context).await
            }
            Err(error) => Err(error),
        }
    }

    async fn normalize_reply(
        &self,
        body: &Arc<String>,
        context: &AnswerContext<'_>,
    ) -> BatchResult<Actions> {
        let bytes = context
            .observations
            .iter()
            .chain(context.facts)
            .map(|unit| unit.text.len())
            .fold(body.len(), usize::saturating_add);
        if bytes < hs_core::cpu::CPU_WORK_BYTES {
            return normalize::normalize(body, context).map_err(BatchError::Input);
        }
        let body = body.clone();
        let facts = context.facts.to_vec();
        let observations = context.observations.to_vec();
        let closest = context.closest.clone();
        let index = context.index.clone();
        let zone = context.zone.clone();
        let no_capacity = context.no_capacity;
        let scope_tags = context.scope_tags.to_vec();
        hs_core::cpu::bounded_cpu(self.cpu_slots, move || {
            normalize::normalize(
                &body,
                &AnswerContext {
                    facts: &facts,
                    observations: &observations,
                    closest: &closest,
                    index: &index,
                    zone: &zone,
                    no_capacity,
                    scope_tags: &scope_tags,
                },
            )
        })
        .await?
        .map_err(BatchError::Input)
    }

    pub async fn dedup(&self, new: &str, existing: &str) -> BatchResult<Option<String>> {
        static DEDUP_SCHEMA: LazyLock<Schema> = LazyLock::new(|| {
            Schema::try_from(json!({"type":"object","additionalProperties":false,"required":["action","reason","text"],"properties":{"action":{"type":"string","enum":["merge","keep"]},"reason":{"type":"string"},"text":{"type":"string"}}}))
                .expect("dedup schema is a literal JSON object")
        });
        let prompt = crate::prompts::consolidation::DEDUP_PROMPT_TEMPLATE
            .render(&[("new", new), ("existing", existing)])?;
        let response = self.call(&prompt, None, &DEDUP_SCHEMA, None).await?;
        Ok(serde_json::from_str::<Value>(&response)
            .ok()
            .filter(|value| {
                value
                    .get("action")
                    .and_then(Value::as_str)
                    .is_some_and(|action| action.trim().eq_ignore_ascii_case("merge"))
            })
            .map(|value| {
                let text = value
                    .get("text")
                    .and_then(Value::as_str)
                    .map_or_else(String::new, |text| normalize::clean(text.to_owned()));
                if text.trim().is_empty() {
                    existing.to_owned()
                } else {
                    text
                }
            }))
    }
}
fn is_outage(error: &ProviderError) -> bool {
    if error
        .provider_response_status()
        .is_some_and(|status| status.as_u16() == 429)
        && error
            .report()
            .retry_after(std::time::SystemTime::now())
            .is_some()
    {
        // D-086: preserve the provider's reset signal for worker deferral.
        return false;
    }
    error.is_retryable()
        || error.provider_response_status().is_some_and(|status| {
            status.as_u16() == 402 || status.as_u16() == 429 || status.is_server_error()
        })
}
