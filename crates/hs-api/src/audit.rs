//! Transport audit capture. The HTTP response tee forwards the original frames,
//! and observes a strictly bounded copy only for auditable requests.
use crate::{AppState, contract::Operation, extract::ResolvedBank};
use axum::{
    body::{Body, Bytes, HttpBody},
    http::header,
    response::Response,
};
use hs_core::{RequestContext, config::HindsightConfig};
use hs_engine::audit::{self, Event, MAX_AUDIT_BODY_BYTES};
use http_body::{Frame, SizeHint};
use serde_json::{Value, json};
use std::{
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};

// Reference HTTP @audited decorator actions, keyed by OpenAPI operation id.
fn action(op: &Operation) -> Option<&'static str> {
    Some(match op.policy.name {
        "recall_memories" => "recall",
        "retain_memories" => "retain",
        "create_or_update_bank" => "create_bank",
        "create_knowledge_folder" => "create_page_folder",
        "create_knowledge_page" => "create_page",
        "update_knowledge_node" => "update_page_node",
        "delete_knowledge_node" => "delete_page_node",
        "trigger_consolidation" => "consolidation",
        "clear_bank_memories" => "clear_memories",
        name @ ("update_memory"
        | "reflect"
        | "create_mental_model"
        | "refresh_mental_model"
        | "dry_run_refresh_mental_model"
        | "clear_mental_model"
        | "update_mental_model"
        | "delete_mental_model"
        | "create_page_folder"
        | "create_page"
        | "update_page_node"
        | "delete_page_node"
        | "create_directive"
        | "update_directive"
        | "delete_directive"
        | "reprocess_document"
        | "update_document"
        | "delete_documents"
        | "delete_document"
        | "cancel_operation"
        | "retry_operation"
        | "delete_operation"
        | "create_bank_alias"
        | "set_bank_alias_primary"
        | "delete_bank_alias"
        | "update_bank"
        | "delete_bank"
        | "import_bank_template"
        | "import_documents"
        | "import_bank_transfer"
        | "clone_bank"
        | "clear_observations"
        | "recover_consolidation"
        | "clear_memory_observations"
        | "update_bank_config"
        | "reset_bank_config"
        | "create_webhook"
        | "delete_webhook"
        | "update_webhook"
        | "file_retain") => name,
        _ => return None,
    })
}

#[derive(Clone)]
pub(crate) struct Capture {
    action: &'static str,
    event: Arc<Mutex<Option<Event>>>,
}
impl Capture {
    pub fn new(config: &HindsightConfig, op: Option<&Operation>) -> Option<Self> {
        let action = action(op?)?;
        (audit::allowed(config, action) || audit::destructive(action)).then(|| Self {
            action,
            event: Arc::new(Mutex::new(None)),
        })
    }

    pub async fn begin(&self, state: &AppState, bank: &ResolvedBank, ctx: &RequestContext) {
        let Ok(schema) = state.schema(ctx) else {
            return;
        };
        let event = state
            .engine
            .begin_audit(&schema, &bank.bank, self.action, "http", ctx)
            .await
            .map(|mut event| {
                if let Some((id, _)) = &bank.identity {
                    event.metadata("bank_internal_id", json!(id));
                }
                event
            });
        if let Ok(mut slot) = self.event.lock() {
            *slot = event;
        }
    }

    pub fn request(&self, value: &Value) {
        if let Ok(mut slot) = self.event.lock()
            && let Some(event) = slot.as_mut()
        {
            event.request(value);
        }
    }

    pub fn finish(self, response: Response) -> Response {
        let event = self.event.lock().ok().and_then(|mut slot| slot.take());
        let Some(mut event) = event else {
            return response;
        };
        event.metadata("http_status", json!(response.status().as_u16()));
        if !response.status().is_success() {
            event.finish("error");
            return response;
        }
        let json = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("application/json"));
        if !event.recording() || !json || response.body().is_end_stream() {
            event.finish("ok");
            return response;
        }
        let hint = response.body().size_hint();
        if hint.lower() > MAX_AUDIT_BODY_BYTES as u64 {
            event
                .response(&json!({"_truncated":true,"reason":"audit body exceeds capture budget"}));
            event.finish("ok");
            return response;
        }
        let (parts, body) = response.into_parts();
        Response::from_parts(
            parts,
            Body::new(AuditBody {
                body,
                event: Some(event),
                captured: CapturedBody::Single(Bytes::new()),
            }),
        )
    }
}

// Axum JSON responses normally arrive as one immutable byte frame. Share it rather
// than copying the payload; only a multi-frame response needs a coalescing buffer.
enum CapturedBody {
    Single(Bytes),
    Multiple(Vec<u8>),
    Truncated,
}
impl CapturedBody {
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Single(bytes) => Some(bytes),
            Self::Multiple(bytes) => Some(bytes),
            Self::Truncated => None,
        }
    }
    fn push(&mut self, data: &Bytes) {
        let Some(previous) = self.bytes() else {
            return;
        };
        if data.len() > MAX_AUDIT_BODY_BYTES.saturating_sub(previous.len()) {
            *self = Self::Truncated;
            return;
        }
        match self {
            Self::Single(bytes) if bytes.is_empty() => *bytes = data.clone(),
            Self::Single(bytes) => {
                let mut combined = Vec::with_capacity(bytes.len() + data.len());
                combined.extend_from_slice(bytes);
                combined.extend_from_slice(data);
                *self = Self::Multiple(combined);
            }
            Self::Multiple(bytes) => bytes.extend_from_slice(data),
            Self::Truncated => {}
        }
    }
}

struct AuditBody {
    body: Body,
    event: Option<Event>,
    captured: CapturedBody,
}
impl AuditBody {
    fn finish(&mut self, success: bool) {
        if let Some(mut event) = self.event.take() {
            if success {
                match self.captured.bytes() {
                    Some(bytes) => {
                        if let Ok(value) = serde_json::from_slice::<Value>(bytes) {
                            event.response_owned(value);
                        }
                    }
                    None => event.response_owned(
                        json!({"_truncated":true,"reason":"audit body exceeds capture budget"}),
                    ),
                }
            }
            event.finish(if success { "ok" } else { "error" });
        }
    }
}
impl HttpBody for AuditBody {
    type Data = Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        match Pin::new(&mut self.body).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    self.captured.push(data);
                }

                if self.body.is_end_stream() {
                    self.finish(true);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(error))) => {
                self.finish(false);
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                self.finish(true);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

/// Python excludes the explicit read-only tool list from MCP audit rows.
pub(crate) fn mcp_audited(name: &str) -> bool {
    !matches!(
        name,
        "list_sessions"
            | "search_sessions"
            | "get_session"
            | "get_bank"
            | "get_bank_stats"
            | "get_document"
            | "get_page_tree"
            | "get_page"
            | "get_memory"
            | "get_mental_model"
            | "get_operation"
            | "list_banks"
            | "list_directives"
            | "list_documents"
            | "list_memories"
            | "list_mental_models"
            | "search_mental_models"
            | "list_operations"
            | "list_tags"
            | "search_pages"
            | "list_knowledge_banks"
            | "get_knowledge_bank"
            | "search_knowledge_bank"
            | "list_knowledge_documents"
            | "get_knowledge_document"
            | "list_knowledge_tags"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_capture_shares_single_frame_and_bounds_multi_frame() {
        let first = Bytes::from_static(b"first");
        let mut capture = CapturedBody::Single(Bytes::new());
        capture.push(&first);
        assert_eq!(capture.bytes().unwrap().as_ptr(), first.as_ptr());
        capture.push(&Bytes::from_static(b" second"));
        assert_eq!(capture.bytes(), Some(b"first second".as_slice()));
        capture.push(&Bytes::from(vec![0; MAX_AUDIT_BODY_BYTES]));
        assert!(capture.bytes().is_none());
        capture.push(&Bytes::from_static(b"extra"));
        assert!(capture.bytes().is_none());
    }
}
