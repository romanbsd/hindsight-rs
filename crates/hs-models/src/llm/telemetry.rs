//! Trace the native Rig request and normalized response without serializing wire
//! bodies, provider-specific opaque blocks or binary attachments (D-109).
use super::{Completion, CompletionRequest, CompletionResponse, DynModel, Message, ProviderError};
use hs_core::telemetry::{ModelCall, ModelUsage};
use rig_core::completion::message::UserContent;
use serde_json::{Value, json};
use tracing::Instrument;

/// Observe one native Rig completion while preserving its provider result.
/// # Errors
/// Propagates the native provider error unchanged.
#[allow(clippy::result_large_err)] // Preserve Rig's native ProviderError without an additional wrapper.
pub async fn model_call(
    model: &DynModel<Completion>,
    scope: &str,
    request: CompletionRequest,
) -> Result<CompletionResponse, ProviderError> {
    let model_name = request
        .model
        .as_deref()
        .or_else(|| model.id())
        .unwrap_or_default()
        .to_owned();
    let mut call = ModelCall::start(
        scope,
        model.name(),
        &model_name,
        Some(request.chat_history.len()),
    );
    let span = tracing::info_span!(
        "hindsight.llm.call",
        "gen_ai.operation.name" = "chat",
        "gen_ai.provider.name" = model.name(),
        "gen_ai.request.model" = model_name.as_str(),
        scope
    );
    call.capture_input(|limit| messages(&request, limit));
    call.info(
        "request",
        || json!({"temperature":request.temperature,"max_tokens":request.max_tokens}),
    );
    let started = std::time::Instant::now();
    let result = model.call(request).instrument(span).await;
    if let Some((failure, status)) = failure(&result) {
        tracing::warn!(
            provider = model.name(),
            model = model_name.as_str(),
            scope,
            failure,
            status,
            elapsed = ?started.elapsed(),
            "Model call failed"
        );
    }
    if let Ok(reply) = &result {
        let usage = trace_usage(&reply.usage);
        call.info("finish_reason", || {
            json!(reply.finish_reason().map(|reason| format!("{reason:?}")))
        });
        call.finish(
            reply.error.is_none() && super::completion_policy(reply).is_ok(),
            usage,
            |limit| json!(bounded_text(&reply.text(), limit)),
        );
    } else {
        call.finish(false, ModelUsage::default(), |_| Value::Null);
    }
    result
}
/// Name a failed call without the provider's reply, which can quote the request.
fn failure(
    result: &Result<CompletionResponse, ProviderError>,
) -> Option<(&'static str, Option<u16>)> {
    let error = match result {
        Ok(reply) if super::completion_policy(reply).is_err() => {
            return Some(("content_filter", None));
        }
        Ok(reply) => return reply.error.is_some().then_some(("incomplete_reply", None)),
        Err(error) => error,
    };
    let status = error.provider_response_status().map(|code| code.as_u16());
    let ProviderError::Http(transport) = error else {
        return Some(("provider_error", status));
    };
    let transport: &(dyn std::error::Error + 'static) = transport.as_ref();
    let cause = std::iter::successors(Some(transport), |error| error.source())
        .find_map(|error| error.downcast_ref::<reqwest::Error>());
    let kind = match cause {
        Some(error) if error.is_timeout() => "timeout",
        Some(error) if error.is_connect() => "connection",
        _ => "transport",
    };
    Some((kind, status))
}
// Rig normalizes every provider's output to include reasoning. Hindsight's
// history reports visible output and reasoning as separate counters.
fn trace_usage(usage: &super::Usage) -> ModelUsage {
    let thoughts = usage.reasoning_tokens.unwrap_or_default();
    ModelUsage {
        input: usage.input_tokens,
        output: usage
            .output_tokens
            .map(|total| total.saturating_sub(thoughts)),
        cached: usage.cached_input_tokens,
        total: usage
            .total_tokens
            .map(|total| total.saturating_sub(thoughts)),
        thoughts: usage.reasoning_tokens,
    }
}
fn bounded_text(text: &str, limit: usize) -> &str {
    let end = text
        .char_indices()
        .nth(limit)
        .map_or(text.len(), |(end, _)| end);
    &text[..end]
}
fn messages(request: &CompletionRequest, limit: usize) -> Value {
    let mut remaining = limit.saturating_add(1);
    let mut output = Vec::new();
    for message in &request.chat_history {
        if remaining == 0 {
            break;
        }
        let mut body = String::new();
        let role = match message.as_ref() {
            Message::System { content } => {
                append(&mut body, &mut remaining, content);
                "system"
            }
            Message::User { content } => {
                for part in content {
                    match part {
                        UserContent::Text(text) => append(&mut body, &mut remaining, &text.text),
                        UserContent::ToolResult(result) => {
                            for part in &result.content {
                                append(
                                    &mut body,
                                    &mut remaining,
                                    part.as_text().unwrap_or("[tool result]"),
                                );
                            }
                        }
                        _ => append(&mut body, &mut remaining, "[media]"),
                    }
                    if remaining == 0 {
                        break;
                    }
                }
                "user"
            }
            Message::Assistant(message) => {
                for part in &message.content {
                    append(
                        &mut body,
                        &mut remaining,
                        part.as_text().unwrap_or("[non-text output]"),
                    );
                    if remaining == 0 {
                        break;
                    }
                }
                "assistant"
            }
        };
        output.push(json!({"role":role,"content":body}));
    }
    Value::Array(output)
}
fn append(body: &mut String, remaining: &mut usize, text: &str) {
    let mut chars = text.chars();
    while *remaining != 0 && chars.next().is_some() {
        *remaining -= 1;
    }
    let text = &text[..text.len() - chars.as_str().len()];
    body.push_str(text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn failed_calls_are_named_without_the_reply_body() {
        let kind = |error: reqwest::Error| {
            let transport = rig_core::http_client::Error::Transient(Box::new(error));
            failure(&Err(ProviderError::Http(std::sync::Arc::new(transport))))
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_millis(50))
            .build()
            .unwrap();
        let silent = client.get(&url).send().await.unwrap_err();
        assert_eq!(kind(silent), Some(("timeout", None)));
        drop(listener);
        let refused = client.get(&url).send().await.unwrap_err();
        assert_eq!(kind(refused), Some(("connection", None)));
        let quoted = ProviderError::Provider("secret prompt".into());
        assert_eq!(failure(&Err(quoted)), Some(("provider_error", None)));
    }

    #[test]
    fn rig_inclusive_usage_is_split_into_visible_and_reasoning() {
        let mut usage = super::super::Usage::new();
        usage.input_tokens = Some(12);
        usage.output_tokens = Some(80);
        usage.reasoning_tokens = Some(60);
        usage.total_tokens = Some(92);
        let trace = trace_usage(&usage);
        assert_eq!(trace.output, Some(20));
        assert_eq!(trace.thoughts, Some(60));
        assert_eq!(trace.total, Some(32));
        usage.reasoning_tokens = None;
        assert_eq!(trace_usage(&usage).output, Some(80));
    }
}
