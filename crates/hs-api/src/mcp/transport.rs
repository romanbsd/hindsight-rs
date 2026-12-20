use std::sync::Arc;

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

type Service = StreamableHttpService<Server, LocalSessionManager>;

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
    StreamableHttpService::new(
        move || Ok(server.clone()),
        Arc::new(LocalSessionManager::default()),
        config,
    )
}

fn service_config(state: &AppState, body_limit: usize) -> StreamableHttpServerConfig {
    let mut config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(!state.config.mcp_stateless)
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

async fn serve(
    state: &AppState,
    service: &Service,
    bank: Option<String>,
    mut request: Request,
) -> Response {
    let authorization = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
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
    request
        .extensions_mut()
        .insert(AuthenticatedBank { bank, api_key });
    match service.clone().oneshot(request).await {
        Ok(response) => response.map(Body::new),
        Err(error) => match error {},
    }
}
