use std::{collections::HashMap, sync::Arc};

use axum::{
    Json, Router,
    body::Body,
    extract::{Path, Request, State},
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::any,
};
use hs_core::Error;
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use serde_json::json;
use subtle::ConstantTimeEq;
use tower::ServiceExt;

use super::{AuthenticatedBank, Mode, Server, catalog::ToolSet};
use crate::{AppState, http::bearer_token};

struct Service {
    transport: StreamableHttpService<Server, LocalSessionManager>,
    manager: Arc<LocalSessionManager>,
    owners: tokio::sync::Mutex<HashMap<Arc<str>, SessionOwner>>,
}

#[derive(Clone, PartialEq, Eq)]
struct SessionOwner {
    schema: Option<String>,
    tenant_id: Option<Arc<str>>,
    api_key_id: Option<Arc<str>>,
    bank: String,
}
impl SessionOwner {
    fn new(ctx: &hs_core::RequestContext, bank: &str) -> Self {
        Self {
            schema: ctx.schema.clone(),
            tenant_id: ctx.tenant_id.clone(),
            api_key_id: ctx.api_key_id.clone(),
            bank: bank.to_owned(),
        }
    }

    fn matches(&self, ctx: &hs_core::RequestContext, bank: &str) -> bool {
        self.schema == ctx.schema
            && self.tenant_id == ctx.tenant_id
            && self.api_key_id == ctx.api_key_id
            && self.bank == bank
    }
}
const SESSION_HEADER: &str = "mcp-session-id";

struct Services {
    state: Arc<AppState>,
    multi: Service,
    single: Service,
    knowledge: Service,
}

fn service(
    state: &Arc<AppState>,
    mode: Mode,
    config: StreamableHttpServerConfig,
    policy: ToolSet,
) -> Service {
    let server = Server::new(state.clone(), mode, None, policy);
    let manager = Arc::new(LocalSessionManager::default());
    let transport = StreamableHttpService::new(move || Ok(server.clone()), manager.clone(), config);
    Service {
        transport,
        manager,
        owners: tokio::sync::Mutex::new(HashMap::new()),
    }
}

fn service_config(state: &AppState, body_limit: usize) -> StreamableHttpServerConfig {
    let mut config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(!state.config.mcp_stateless)
        .with_sse_retry(None)
        .with_allowed_hosts(state.config.mcp_allowed_hosts.clone());
    if !state
        .config
        .http_cors_origins
        .iter()
        .any(|origin| origin == "*")
    {
        config = config
            .with_allowed_origins(state.config.http_cors_origins.clone())
            .enforce_origin_validation();
    }
    config.max_request_body_bytes = body_limit;
    config.cancellation_token = state.mcp_shutdown.clone();
    config
}

pub(crate) fn http_router(state: &Arc<AppState>, body_limit: usize) -> hs_core::Result<Router> {
    let prefix = state.config.mcp_prefix.trim_end_matches('/');
    if !prefix.starts_with('/')
        || prefix.len() < 2
        || prefix.split('/').skip(1).any(|part| {
            part.is_empty()
                || !part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        })
    {
        return Err(Error::BadRequest("Invalid MCP_PREFIX".into()));
    }
    if [
        "/health",
        "/ready",
        "/live",
        "/metrics",
        "/version",
        "/openapi.json",
        "/v1",
    ]
    .iter()
    .any(|reserved| prefix == *reserved || prefix.starts_with(&format!("{reserved}/")))
    {
        return Err(Error::BadRequest(
            "MCP_PREFIX conflicts with an HTTP endpoint".into(),
        ));
    }
    // MCP services are independent per mode; request scope is always extracted anew,
    // including on a session's subsequent POST and DELETE requests.
    let config = service_config(state, body_limit);
    let policy = ToolSet::from_names(state.config.mcp_enabled_tools.as_deref());
    let services = Arc::new(Services {
        multi: service(state, Mode::Multi, config.clone(), policy),
        single: service(state, Mode::Single, config.clone(), policy),
        knowledge: service(state, Mode::Knowledge, config, policy),
        state: state.clone(),
    });
    let router = Router::new()
        .route(prefix, any(multi))
        .route(&format!("{prefix}/"), any(multi))
        .route(&format!("{prefix}/{{bank}}"), any(single))
        .route(&format!("{prefix}/{{bank}}/"), any(single))
        .route(&format!("{prefix}/kb/{{bank}}"), any(knowledge))
        .route(&format!("{prefix}/kb/{{bank}}/"), any(knowledge))
        .with_state(services);
    Ok(router)
}

async fn multi(State(services): State<Arc<Services>>, request: Request) -> Response {
    serve(&services.state, &services.multi, None, request).await
}
async fn single(
    State(services): State<Arc<Services>>,
    Path(bank): Path<String>,
    request: Request,
) -> Response {
    serve(&services.state, &services.single, Some(bank), request).await
}
async fn knowledge(
    State(services): State<Arc<Services>>,
    Path(bank): Path<String>,
    request: Request,
) -> Response {
    serve(&services.state, &services.knowledge, Some(bank), request).await
}

fn unauthorized(message: &str, invalid: bool) -> Response {
    let challenge = if invalid {
        "Bearer error=\"invalid_token\""
    } else {
        "Bearer"
    };
    (
        StatusCode::UNAUTHORIZED,
        [(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static(challenge),
        )],
        Json(json!({"error":message})),
    )
        .into_response()
}

#[allow(clippy::too_many_lines)] // Authentication, admission, and session ownership share the request lifetime.
async fn serve(
    state: &AppState,
    service: &Service,
    bank: Option<String>,
    mut request: Request,
) -> Response {
    let authorization = crate::http::authorization_header(request.headers());
    let bearer = authorization.and_then(bearer_token);
    if let Some(expected) = state
        .config
        .mcp_auth_token
        .as_deref()
        .filter(|token| !token.is_empty())
    {
        let Some(token) = bearer.filter(|token| !token.is_empty()) else {
            return unauthorized("Authorization header required", false);
        };
        if !bool::from(token.as_bytes().ct_eq(expected.as_bytes())) {
            return unauthorized("Invalid authentication token", true);
        }
    }
    let api_key = bearer
        .or_else(|| authorization.map(str::trim))
        .map(str::to_owned);
    let mut ctx = crate::http::context_with_key(
        &state.config,
        request.headers(),
        api_key,
        tokio_util::sync::CancellationToken::new(),
    );
    ctx.transport = hs_core::Transport::Mcp;
    let ctx = match state.authenticate(ctx).await {
        Ok(ctx) => ctx,
        Err(crate::ApiError(Error::Unauthorized(message, _))) => {
            return unauthorized(&message, true);
        }
        Err(error) => return error.into_response(),
    };
    let _buffers = match state.reserve_http_body(&request, &ctx).await {
        Ok(permit) => permit,
        Err(error) => return error.into_response(),
    };
    let bank = bank
        .or_else(|| {
            request
                .headers()
                .get("x-bank-id")
                .and_then(|header| header.to_str().ok())
                .filter(|bank| !bank.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| state.config.mcp_default_bank_id.clone());
    let mut new_owner = None;
    let mut deleted_session = None;
    if !state.config.mcp_stateless {
        let session = request
            .headers()
            .get(SESSION_HEADER)
            .and_then(|value| value.to_str().ok());
        // A session ID also authorizes resuming its SSE stream. Bind it to the
        // authenticated identity and bank even when clients change credentials.
        if let Some(id) = session {
            if !service
                .owners
                .lock()
                .await
                .get(id)
                .is_some_and(|owner| owner.matches(&ctx, &bank))
            {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error":"Session not found"})),
                )
                    .into_response();
            }
            deleted_session =
                (request.method() == axum::http::Method::DELETE).then(|| id.to_owned());
        } else {
            new_owner = Some(SessionOwner::new(&ctx, &bank));
        }
    }
    request
        .extensions_mut()
        .insert(AuthenticatedBank { bank, ctx });
    match service.transport.clone().oneshot(request).await {
        Ok(response) => {
            if let Some(owner) = new_owner
                && let Some(id) = response
                    .headers()
                    .get(SESSION_HEADER)
                    .and_then(|value| value.to_str().ok())
            {
                let active = service.manager.sessions.read().await;
                let mut owners = service.owners.lock().await;
                // Natural session expiry can leave stale ownership entries. Keep
                // a bounded surplus without walking every live session on creation.
                if owners.len() > active.len().saturating_add(64) {
                    owners.retain(|id, _| active.contains_key(id));
                }
                if active.contains_key(id) {
                    owners.insert(Arc::from(id), owner);
                }
            }
            if response.status().is_success()
                && let Some(id) = deleted_session
            {
                service.owners.lock().await.remove(id.as_str());
            }
            response.map(Body::new)
        }
        Err(error) => match error {},
    }
}

#[cfg(test)]
#[path = "auth_bench.rs"]
mod pass1_bench;
