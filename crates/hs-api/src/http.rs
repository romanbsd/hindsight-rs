use crate::metrics::HttpMetrics;
use crate::{
    ApiError, ApiResult,
    contract::{AdmissionLane, Endpoint, Routes},
    extract::Ignored,
};
use axum::{
    Json, Router,
    body::HttpBody,
    extract::{DefaultBodyLimit, MatchedPath, Request, State},
    http::{HeaderName, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use hs_core::{
    Error, RequestContext,
    config::{ConfigResolver, HindsightConfig},
};
use hs_engine::MemoryEngine;
use hs_store::{PgStore, Schema};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;
use tower_http::{
    catch_panic::CatchPanicLayer,
    compression::{CompressionLayer, predicate::Predicate},
    cors::{AllowOrigin, CorsLayer},
    request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer},
    trace::TraceLayer,
};

pub struct AppState {
    pub(crate) store: Arc<PgStore>,
    pub(crate) engine: Arc<MemoryEngine>,
    pub(crate) config: Arc<HindsightConfig>,
    pub(crate) resolver: Arc<ConfigResolver>,
    started: Instant,
    admission: Admission,
    metrics: HttpMetrics,
    worker_status: Option<Arc<hs_engine::worker::WorkerStatus>>,
    timeout: Option<Duration>,
    body_limit: usize,
    base_path: Arc<str>,
    openapi_bytes: axum::body::Bytes,
    pub(crate) mcp_shutdown: tokio_util::sync::CancellationToken,
    http_shutdown: tokio_util::sync::CancellationToken,
}

struct Lane {
    slots: Option<Semaphore>,
    wait: Duration,
}

impl Lane {
    fn new(max: i64, wait: f64, per_core: usize) -> hs_core::Result<Self> {
        let slots = match max.cmp(&0) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => std::thread::available_parallelism()
                .map_or(1, usize::from)
                .saturating_mul(per_core),
            std::cmp::Ordering::Greater => usize::try_from(max)
                .map_err(|_| Error::BadRequest("Invalid admission limit".into()))?,
        };
        let wait = Duration::try_from_secs_f64(wait / 1000.0)
            .map_err(|_| Error::BadRequest("Invalid admission wait".into()))?;
        if slots > Semaphore::MAX_PERMITS {
            return Err(Error::BadRequest("Admission limit too large".into()));
        }
        Ok(Self {
            slots: (slots > 0).then(|| Semaphore::new(slots)),
            wait,
        })
    }
}
struct Admission {
    retain: Lane,
    recall: Lane,
    reflect: Lane,
}

impl AppState {
    /// Assemble the HTTP state once storage and models have initialized.
    /// # Errors
    /// Invalid HTTP admission, timeout, or body-limit settings return an error.
    pub fn new(
        store: Arc<PgStore>,
        engine: Arc<MemoryEngine>,
        config: Arc<HindsightConfig>,
        resolver: Arc<ConfigResolver>,
    ) -> hs_core::Result<Self> {
        let admission = Admission {
            retain: Lane::new(
                config.admission_retain_max_in_flight,
                config.admission_retain_max_wait_ms,
                32,
            )?,
            recall: Lane::new(
                config.admission_recall_max_in_flight,
                config.admission_recall_max_wait_ms,
                16,
            )?,
            reflect: Lane::new(
                config.admission_reflect_max_in_flight,
                config.admission_reflect_max_wait_ms,
                16,
            )?,
        };
        let timeout = config
            .http_request_timeout_seconds
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(|_| Error::BadRequest("Invalid HTTP_REQUEST_TIMEOUT_SECONDS".into()))?;
        let body_limit = usize::try_from(config.http_max_body_size)
            .ok()
            .filter(|limit| *limit > 0)
            .ok_or_else(|| Error::BadRequest("Invalid HTTP_MAX_BODY_SIZE".into()))?;
        let base_path = validated_base_path(&config.base_path)?;
        let openapi_bytes = openapi_bytes(&base_path);
        store.start_runtime_monitor(&config)?;
        let metrics = HttpMetrics::shared(store.telemetry().recorder());
        Ok(Self {
            store,
            engine,
            config,
            resolver,
            started: Instant::now(),
            admission,
            metrics,
            worker_status: None,
            timeout,
            body_limit,
            base_path,
            openapi_bytes,
            mcp_shutdown: tokio_util::sync::CancellationToken::new(),
            http_shutdown: tokio_util::sync::CancellationToken::new(),
        })
    }
    /// Include the embedded worker in readiness checks.
    #[must_use]
    pub fn with_worker_status(mut self, status: Arc<hs_engine::worker::WorkerStatus>) -> Self {
        self.worker_status = Some(status);
        self
    }

    /// Drain extensions and flush observability after the HTTP server has drained.
    /// # Errors
    /// Propagates an observability writer failure.
    pub async fn shutdown(&self) -> hs_core::Result<()> {
        self.stop_mcp();
        self.engine.drain_extensions().await;
        self.store.shutdown_observability().await
    }

    /// Close MCP streams before the HTTP server begins draining.
    pub fn stop_mcp(&self) {
        self.mcp_shutdown.cancel();
    }

    /// Cancel active HTTP requests after their shutdown grace period expires.
    pub fn cancel_http(&self) {
        self.http_shutdown.cancel();
    }

    pub(crate) fn body_limit(&self) -> usize {
        self.body_limit
    }

    // Evaluate the non-Sync request body metadata before returning a Send future.
    pub(crate) fn reserve_http_body<'a>(
        &'a self,
        request: &Request,
        ctx: &'a RequestContext,
    ) -> impl std::future::Future<Output = ApiResult<Option<tokio::sync::OwnedSemaphorePermit>>>
    + Send
    + use<'a> {
        let bytes = self.request_body_weight(request);
        async move {
            self.engine
                .reserve_buffers(bytes?, Some(Duration::from_secs(5)), ctx)
                .await
                .map_err(Into::into)
        }
    }

    fn request_body_weight(&self, request: &Request) -> ApiResult<usize> {
        if matches!(
            *request.method(),
            Method::GET | Method::HEAD | Method::OPTIONS
        ) {
            return Ok(0);
        }
        let multipart = request
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with("multipart/form-data"));
        // Include multipart metadata and bound unknown-length/chunked bodies
        // before reading any bytes, avoiding partial-reservation deadlocks.
        let limit = if multipart {
            if request
                .extensions()
                .get::<MatchedPath>()
                .is_some_and(|path| path.as_str().ends_with("/files/retain"))
            {
                hs_engine::files::file_upload_limits(&self.config)?
                    .1
                    .saturating_add(2 * 1024 * 1024)
            } else {
                514 * 1024 * 1024
            }
        } else {
            self.body_limit
        };
        let length = request
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<usize>().ok())
            .or_else(|| {
                request
                    .body()
                    .size_hint()
                    .upper()
                    .and_then(|value| usize::try_from(value).ok())
            });
        Ok(length.unwrap_or(limit).min(limit))
    }

    pub(crate) async fn run_endpoint<T>(
        &self,
        lane: Option<AdmissionLane>,
        future: impl std::future::Future<Output = T>,
    ) -> ApiResult<T> {
        let lane = lane.map(|lane| match lane {
            AdmissionLane::Retain => &self.admission.retain,
            AdmissionLane::Recall => &self.admission.recall,
            AdmissionLane::Reflect => &self.admission.reflect,
        });
        let _permit = if let Some(lane) = lane
            && let Some(slots) = &lane.slots
        {
            Some(
                tokio::time::timeout(lane.wait, slots.acquire())
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .ok_or_else(|| Error::Overloaded("Request admission timed out".into()))?,
            )
        } else {
            None
        };
        if let Some(timeout) = self.timeout {
            tokio::time::timeout(timeout, future).await.map_err(|_| {
                Error::Rejected {
                    status: 504,
                    reason: "HTTP request timed out".into(),
                }
                .into()
            })
        } else {
            Ok(future.await)
        }
    }

    pub(crate) async fn mcp_endpoint<T>(
        &self,
        endpoint: &Endpoint,
        future: impl std::future::Future<Output = ApiResult<T>>,
    ) -> ApiResult<T> {
        let mut metric = self
            .metrics
            .request(endpoint.method.as_str(), endpoint.path);
        let result = self
            .run_endpoint(endpoint.lane, future)
            .await
            .and_then(|result| result);
        metric.status = match &result {
            Ok(_) => endpoint.status.as_u16(),
            Err(error) => {
                let status = error.status();
                if status.is_server_error() {
                    tracing::error!(error = ?error.0, "HTTP operation failed");
                }
                status.as_u16()
            }
        };
        result
    }

    pub(crate) async fn authenticate(&self, mut ctx: RequestContext) -> ApiResult<RequestContext> {
        self.engine.authenticate_identity(&mut ctx).await?;
        if !self.engine.tenant_ready(&ctx) {
            self.engine.provision_context(&ctx).await?;
        }
        Ok(ctx)
    }
    pub(crate) fn schema<'a>(&'a self, ctx: &'a RequestContext) -> hs_core::Result<Schema<'a>> {
        Schema::new(
            ctx.schema
                .as_deref()
                .unwrap_or(&self.config.database_schema),
        )
    }
}

fn routes() -> Routes {
    let mut routes = Routes::default();
    routes.get("/health", health);
    routes.get("/health/ready", health);
    routes.get("/health/live", live);
    routes.get("/version", version);
    routes.get("/metrics", metrics);
    crate::banks::register(&mut routes);
    crate::dry_run::register(&mut routes);
    crate::files::register(&mut routes);
    crate::knowledge::register(&mut routes);
    crate::sessions::register(&mut routes);
    crate::transfer::register(&mut routes);
    crate::memory::register(&mut routes);
    crate::models::register(&mut routes);
    crate::operations::register(&mut routes);
    crate::observability::register(&mut routes);
    crate::preview::register(&mut routes);
    routes
}

/// Export the registered HTTP API's `OpenAPI` document.
#[must_use]
pub fn openapi() -> &'static Value {
    static DOCUMENT: OnceLock<Value> = OnceLock::new();
    DOCUMENT.get_or_init(|| routes().openapi())
}

fn openapi_bytes(base_path: &str) -> axum::body::Bytes {
    static BYTES: OnceLock<axum::body::Bytes> = OnceLock::new();
    if !base_path.is_empty() {
        let mut document = openapi().clone();
        document["servers"] = json!([{"url":base_path}]);
        return serde_json::to_vec(&document)
            .expect("OpenAPI document serializes")
            .into();
    }
    BYTES
        .get_or_init(|| {
            serde_json::to_vec(openapi())
                .expect("OpenAPI document serializes")
                .into()
        })
        .clone()
}

async fn openapi_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/json")],
        state.openapi_bytes.clone(),
    )
}

// D-094: require an unambiguous static reverse-proxy prefix. Both stripped
// and intact proxy paths enter the same route matching and authorization pipeline.
fn validated_base_path(path: &str) -> hs_core::Result<Arc<str>> {
    let path = path.trim_end_matches('/');
    if !path.is_empty()
        && (!path.starts_with('/')
            || path[1..].split('/').any(|part| {
                part.is_empty()
                    || matches!(part, "." | "..")
                    || !part.bytes().all(|b| {
                        b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~')
                    })
            }))
    {
        return Err(Error::BadRequest("Invalid BASE_PATH".into()));
    }
    Ok(Arc::from(path))
}

async fn strip_base_path(
    State(base): State<Arc<str>>,
    mut request: Request,
    next: Next,
) -> Response {
    let uri = request.uri();
    if let Some(path) = uri
        .path()
        .strip_prefix(base.as_ref())
        .filter(|path| path.is_empty() || path.starts_with('/'))
    {
        let path = if path.is_empty() { "/" } else { path };
        let path_and_query = uri
            .query()
            .map_or_else(|| path.to_owned(), |query| format!("{path}?{query}"));
        let mut parts = uri.clone().into_parts();
        let Ok(path) = path_and_query.parse() else {
            return ApiError(Error::BadRequest("Invalid request path".into())).into_response();
        };
        parts.path_and_query = Some(path);
        let Ok(uri) = axum::http::Uri::from_parts(parts) else {
            return ApiError(Error::BadRequest("Invalid request path".into())).into_response();
        };
        *request.uri_mut() = uri;
    }
    next.run(request).await
}

/// Router used by the server and in-process integration tests.
/// # Errors
/// Rejects invalid CORS origins or an invalid MCP mount prefix.
pub fn router(state: Arc<AppState>) -> hs_core::Result<Router> {
    let config = &state.config;
    let body_limit = state.body_limit();
    let origins = &config.http_cors_origins;
    let cors = if origins.is_empty() {
        None
    } else {
        let layer = CorsLayer::new()
            .allow_methods([
                Method::GET,
                Method::POST,
                Method::PUT,
                Method::PATCH,
                Method::DELETE,
                Method::OPTIONS,
            ])
            .allow_headers(tower_http::cors::Any);
        Some(if origins.iter().any(|origin| origin == "*") {
            layer.allow_origin(AllowOrigin::any())
        } else {
            let allowed = origins
                .iter()
                .map(|origin| HeaderValue::from_str(origin))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| Error::BadRequest("Invalid HTTP_CORS_ORIGINS".into()))?;
            layer.allow_origin(AllowOrigin::list(allowed))
        })
    };
    let gzip_min_size = config.gzip_min_size;
    let base_path = state.base_path.clone();
    let mcp_state = config.mcp_enabled.then(|| state.clone());
    let mut router = endpoint_router(state, body_limit);
    if let Some(state) = mcp_state {
        let mcp = crate::mcp::http_router(&state, body_limit)?;
        router = router.merge(mcp);
    }
    if let Some(cors) = cors {
        router = router.layer(cors);
    }
    if let Ok(min) = u64::try_from(gzip_min_size) {
        router = router.layer(CompressionLayer::new().compress_when(GzipMinimum(min)));
    }
    let request_id = HeaderName::from_static("x-request-id");
    let router = router
        .layer(PropagateRequestIdLayer::new(request_id.clone()))
        .layer(
            TraceLayer::new_for_http().make_span_with(|request: &axum::http::Request<_>| {
                let route = request
                    .extensions()
                    .get::<MatchedPath>()
                    .map_or("unmatched", MatchedPath::as_str);
                let request_id = request
                    .headers()
                    .get("x-request-id")
                    .and_then(|header| header.to_str().ok())
                    .unwrap_or_default();
                let span = tracing::info_span!("hindsight.http.request",method=%request.method(),route,request_id);
                let ctx = RequestContext { traceparent: request.headers().get("traceparent").and_then(|header|header.to_str().ok()).and_then(hs_core::telemetry::parse_traceparent), ..Default::default() };
                hs_core::telemetry::trace_span(&span,&ctx);
                span
            }),
        )
        .layer(SetRequestIdLayer::new(request_id, MakeRequestUuid));
    if base_path.is_empty() {
        Ok(router)
    } else {
        Ok(Router::new()
            .fallback_service(router)
            .layer(middleware::from_fn_with_state(base_path, strip_base_path)))
    }
}

// Answer with a plain 500 instead of dropping the connection. The panic hook has
// already logged the message, which is not sent to the client.
fn panic_response(_: Box<dyn std::any::Any + Send>) -> Response {
    ApiError(Error::Other(anyhow::anyhow!("HTTP handler panicked"))).into_response()
}

// Register the HTTP endpoints and common request middleware.
pub(crate) fn endpoint_router(state: Arc<AppState>, body_limit: usize) -> Router {
    let registered = routes();
    let middleware_state = MiddlewareState {
        app: state.clone(),
        admitted: Arc::new(registered.admissions),
    };
    registered
        .router
        .route("/openapi.json", axum::routing::get(openapi_handler))
        .route("/v1/version", axum::routing::get(version))
        .route("/ready", axum::routing::get(health))
        .route("/live", axum::routing::get(live))
        .fallback(|| async { ApiError(Error::NotFound("Not Found".into())) })
        .method_not_allowed_fallback(|| async {
            (
                StatusCode::METHOD_NOT_ALLOWED,
                Json(json!({"detail":"Method Not Allowed"})),
            )
        })
        .layer(CatchPanicLayer::custom(panic_response))
        .layer(DefaultBodyLimit::max(body_limit))
        .layer(middleware::from_fn_with_state(
            middleware_state,
            request_context,
        ))
        .with_state(state)
}

#[derive(Clone, Copy)]
struct GzipMinimum(u64);
impl Predicate for GzipMinimum {
    fn should_compress<B: HttpBody>(&self, response: &axum::http::Response<B>) -> bool {
        response
            .body()
            .size_hint()
            .exact()
            .or_else(|| {
                response
                    .headers()
                    .get(header::CONTENT_LENGTH)
                    .and_then(|value| value.to_str().ok())?
                    .parse()
                    .ok()
            })
            .is_none_or(|size| size >= self.0)
    }
}
pub(crate) fn bearer_token(value: &str) -> Option<&str> {
    value
        .get(..7)
        .filter(|prefix| prefix.eq_ignore_ascii_case("bearer "))
        .map(|_| value[7..].trim())
}
pub(crate) fn authorization_header(headers: &axum::http::HeaderMap) -> Option<&str> {
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    std::str::from_utf8(value.as_bytes()).ok()
}
pub(crate) fn context_from_headers(
    config: &HindsightConfig,
    headers: &axum::http::HeaderMap,
) -> RequestContext {
    let authorization = authorization_header(headers);
    context_with_key(
        config,
        headers,
        authorization.map(|value| {
            bearer_token(value)
                .unwrap_or_else(|| value.trim())
                .to_owned()
        }),
        tokio_util::sync::CancellationToken::new(),
    )
}
pub(crate) fn context_with_key(
    config: &HindsightConfig,
    headers: &axum::http::HeaderMap,
    api_key: Option<String>,
    cancel: tokio_util::sync::CancellationToken,
) -> RequestContext {
    let mut ctx = RequestContext {
        schema: Some(config.database_schema.clone()),
        user_initiated: true,
        api_key: api_key.map(Into::into),
        request_id: headers
            .get("x-request-id")
            .and_then(|header| header.to_str().ok())
            .map(Arc::from),
        traceparent: headers
            .get("traceparent")
            .and_then(|header| header.to_str().ok())
            .and_then(hs_core::telemetry::parse_traceparent),
        cancel,
        ..RequestContext::default()
    };
    ctx.user_agent = headers
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .map(Arc::from);
    for name in &config.extension_passthrough_headers {
        let mut values = headers.get_all(name).iter();
        if let Some(value) = values.next()
            && values.next().is_none()
        {
            Arc::make_mut(&mut ctx.extra_headers).insert(
                name.to_ascii_lowercase(),
                value.as_bytes().iter().copied().map(char::from).collect(),
            );
        }
    }
    ctx
}

#[derive(Clone)]
struct MiddlewareState {
    app: Arc<AppState>,
    admitted: Arc<BTreeMap<&'static str, AdmissionLane>>,
}
async fn request_context(
    State(middleware): State<MiddlewareState>,
    request: Request,
    next: Next,
) -> Response {
    // Cancel the whole request, including authorization and admission waits,
    // when the server's graceful drain budget expires.
    tokio::select! {
        ()=middleware.app.http_shutdown.cancelled()=>StatusCode::SERVICE_UNAVAILABLE.into_response(),
        response=run_request(&middleware, request, next)=>response,
    }
}

async fn run_request(middleware: &MiddlewareState, request: Request, next: Next) -> Response {
    let state = &middleware.app;
    #[cfg(test)]
    let mut ctx = request
        .extensions()
        .get::<crate::mcp::ForwardedContext>()
        .map_or_else(
            || context_from_headers(&state.config, request.headers()),
            |forwarded| {
                forwarded
                    .0
                    .derive(|ctx| ctx.cancel = ctx.cancel.child_token())
            },
        );
    #[cfg(not(test))]
    let mut ctx = context_from_headers(&state.config, request.headers());
    // Public readiness/version/schema endpoints do not require tenant credentials.
    let data_route = request
        .extensions()
        .get::<MatchedPath>()
        .is_some_and(|path| {
            path.as_str().starts_with("/v1/")
                && !matches!(path.as_str(), "/v1/version" | "/v1/bank-template-schema")
        });
    if data_route {
        ctx = match state.authenticate(ctx).await {
            Ok(ctx) => ctx,
            Err(error) => return error.into_response(),
        };
    }
    let _buffers = match state.reserve_http_body(&request, &ctx).await {
        Ok(permit) => permit,
        Err(error) => return error.into_response(),
    };
    let guard = ctx.cancel.clone().drop_guard();
    let (mut parts, body) = request.into_parts();
    let operation = crate::extract::operation(&parts);
    let audit = crate::audit::Capture::new(&state.config, operation);
    if let Some(capture) = &audit {
        parts.extensions.insert(capture.clone());
    }
    let ignored = operation
        .filter(|op| parts.uri.query().is_some() || op.body_fields.is_some())
        .map(|_| Ignored::default());
    crate::extract::prepare_query(&mut parts, ignored.as_ref(), operation);
    let endpoint = parts
        .extensions
        .get::<MatchedPath>()
        .map_or("unmatched", MatchedPath::as_str);
    let mut metric = state.metrics.request_scoped(
        parts.method.as_str(),
        endpoint,
        state
            .config
            .metrics_include_tenant
            .then(|| ctx.schema.as_deref().unwrap_or("public")),
    );
    let mut request = Request::from_parts(parts, body);
    if let Some(ignored) = &ignored {
        request.extensions_mut().insert(ignored.clone());
    }
    request.extensions_mut().insert(ctx);
    let lane = if request.method() == Method::POST {
        request
            .extensions()
            .get::<MatchedPath>()
            .and_then(|path| middleware.admitted.get(path.as_str()))
            .copied()
    } else {
        None
    };
    let mut response = match state.run_endpoint(lane, next.run(request)).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    };
    metric.status = response.status().as_u16();
    if let Some(ignored) = &ignored
        && let Ok(ignored) = ignored.0.lock()
        && !ignored.is_empty()
    {
        let fields = ignored.iter().cloned().collect::<Vec<_>>().join(",");
        tracing::debug!(ignored_params = fields, "Ignoring request parameters");
        if let Ok(header) = HeaderValue::from_str(&fields) {
            response
                .headers_mut()
                .insert(HeaderName::from_static("x-ignored-params"), header);
        }
    }
    drop(guard);
    if let Some(capture) = audit {
        capture.finish(response)
    } else {
        response
    }
}
async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state
        .worker_status
        .as_ref()
        .is_some_and(|worker| !worker.ready())
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"unhealthy","reason":"not_initialized"})),
        )
            .into_response();
    }
    match tokio::time::timeout(Duration::from_secs(2),async {
        let elapsed = state.store.ping_acquire_time().await?;
        state.store.ping_recall_replica().await?;
        Ok::<_, Error>(elapsed)
    }).await {
        Ok(Ok(acquire_time)) => (StatusCode::OK,Json(json!({
            "status":"healthy","database":"connected","db_acquire_ms":(acquire_time.as_secs_f64()*10_000.0).round()/10.0,"db_pool_waiting":state.store.telemetry().pool_waiting(),
            "db_pool_max":state.config.db_pool_max_size,"db_pool_idle":state.store.pool().num_idle(),
            "db_pool_in_use":u64::from(state.store.pool().size()).saturating_sub(state.store.pool().num_idle() as u64)
        }))).into_response(),
        failure => {
            tracing::warn!(result=?failure,"Database readiness check failed");
            (StatusCode::SERVICE_UNAVAILABLE,Json(json!({"status":"unhealthy","database":"error","error":"Database readiness check failed"}))).into_response()
        }
    }
}
async fn live(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(
        json!({"status":"alive","version":"1.3.2","uptime_seconds":state.started.elapsed().as_secs_f64()}),
    )
}
async fn version(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"api_version":"1.3.2","features":{
        "audit_log":state.config.audit_log_enabled,"bank_config_api":state.config.enable_bank_config_api,"bank_llm_health":state.config.enable_bank_llm_health,
        "document_export_api":state.config.enable_document_export_api,"document_import_api":state.config.enable_document_import_api,"file_upload_api":state.config.enable_file_upload_api,
        "knowledge_banks":state.config.enable_kb,"sessions":state.config.enable_sessions,"llm_trace":state.config.llm_trace_enabled,"mcp":state.config.mcp_enabled,"observations":state.config.enable_observations,
        "store_document_text":state.config.store_document_text,"worker":state.config.worker_enabled
    }}))
}
async fn metrics(State(state): State<Arc<AppState>>) -> ApiResult<impl IntoResponse> {
    let body = tokio::task::spawn_blocking(move || state.store.render_metrics())
        .await
        .map_err(|err| Error::Other(err.into()))?;
    Ok((
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    ))
}

#[cfg(test)]
mod auth_tests {
    use super::*;

    #[test]
    fn ambiguous_headers_are_dropped_and_latin1_values_preserved() {
        let config = HindsightConfig {
            extension_passthrough_headers: vec!["x-user".into(), "x-single".into()],
            ..Default::default()
        };
        let mut headers = axum::http::HeaderMap::new();
        headers.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer first"),
        );
        headers.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer second"),
        );
        headers.append("x-user", HeaderValue::from_static("first"));
        headers.append("x-user", HeaderValue::from_static("second"));
        headers.append("x-single", HeaderValue::from_bytes(&[0xe9]).unwrap());
        let ctx = context_from_headers(&config, &headers);
        assert!(ctx.api_key.is_none());
        assert!(!ctx.extra_headers.contains_key("x-user"));
        assert_eq!(ctx.extra_headers["x-single"], "é");
    }

    #[test]
    fn bearer_scheme_is_case_insensitive_and_rejects_other_schemes() {
        assert_eq!(bearer_token("bEaReR  secret  "), Some("secret"));
        assert_eq!(bearer_token("Bearer "), Some(""));
        assert_eq!(bearer_token("Basic secret"), None);
        assert_eq!(bearer_token("Bearer"), None);
        assert_eq!(bearer_token("secret"), None);
        assert_eq!(bearer_token("✦✦✦abc"), None);
    }
}

#[cfg(test)]
mod panic_tests {
    use super::*;
    use tower::ServiceExt as _;

    #[tokio::test]
    async fn handler_panic_becomes_an_opaque_server_error() {
        async fn fail() -> StatusCode {
            panic!("private detail")
        }
        let response = Router::new()
            .route("/", axum::routing::get(fail))
            .layer(CatchPanicLayer::custom(panic_response))
            .oneshot(axum::http::Request::new(axum::body::Body::empty()))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert!(!String::from_utf8_lossy(&body).contains("private detail"));
    }
}
