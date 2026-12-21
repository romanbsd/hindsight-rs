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
        .unwrap_or_default();
    let mut call = ModelCall::start(
        scope,
        model.name(),
        model_name,
        Some(request.chat_history.len()),
    );
    let span = tracing::info_span!(
        "hindsight.llm.call",
        "gen_ai.operation.name" = "chat",
        "gen_ai.provider.name" = model.name(),
        "gen_ai.request.model" = model_name,
        scope
    );
    call.capture_input(|limit| messages(&request, limit));
    call.info(
        "request",
        || json!({"temperature":request.temperature,"max_tokens":request.max_tokens}),
    );
    let result = model.call(request).instrument(span).await;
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
    let text = bounded_text(text, *remaining);
    *remaining = remaining.saturating_sub(text.chars().count());
    body.push_str(text);
}

#[cfg(test)]
mod tests {
    use super::*;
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
