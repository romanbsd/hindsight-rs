//! Async operations, consolidation and webhook endpoints.
use axum::{
    Json,
    extract::State,
    http::{StatusCode, header},
    response::IntoResponse,
};
use hs_core::{
    Error,
    time::isoformat_utc,
    types::{JsonObject, OperationId, Webhook},
};
use hs_engine::worker::validate_webhook_url;
use hs_store::{ConsolidationTask, OperationView, Page, WebhookPatch};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc};
use uuid::Uuid;

use crate::{
    ApiResult, AppState,
    contract::Routes,
    error::{missing, validation},
    extract::{ApiJson, ApiQuery, BankPath},
    http::local,
};

type Reply = ApiResult<Json<Value>>;

pub(crate) fn register(routes: &mut Routes) {
    routes.endpoint(
        &crate::contract::endpoints::LIST_OPERATIONS,
        list_operations,
    );
    routes.endpoint(&crate::contract::endpoints::GET_OPERATION, get_operation);
    routes.endpoint(
        &crate::contract::endpoints::CANCEL_OPERATION,
        local(cancel_operation),
    );
    routes.post(
        "/v1/default/banks/{bank_id}/operations/{operation_id}/retry",
        local(retry_operation),
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/operations/{operation_id}/delete",
        local(delete_operation),
    );
    routes.get("/v1/default/banks/{bank_id}/webhooks", list_webhooks);
    routes.post(
        "/v1/default/banks/{bank_id}/webhooks",
        local(create_webhook),
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/webhooks/{webhook_id}",
        delete_webhook,
    );
    routes.patch(
        "/v1/default/banks/{bank_id}/webhooks/{webhook_id}",
        update_webhook,
    );
    routes.get(
        "/v1/default/banks/{bank_id}/webhooks/{webhook_id}/deliveries",
        deliveries,
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/observations",
        local(clear_observations),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/observations/scopes",
        observation_scopes,
    );
    routes.get(
        "/v1/default/banks/{bank_id}/observations/tree",
        observation_tree,
    );
    routes.post(
        "/v1/default/banks/{bank_id}/consolidate",
        local(consolidate),
    );
    routes.post(
        "/v1/default/banks/{bank_id}/consolidation-strategies/preview",
        preview_strategies,
    );
    routes.post(
        "/v1/default/banks/{bank_id}/consolidation/recover",
        local(recover_consolidation),
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/memories/{memory_id}/observations",
        local(clear_source_observations),
    );
}

fn operation_id(path: &BankPath) -> ApiResult<OperationId> {
    let id = path.name("operation_id")?;
    id.parse()
        .map_err(|_| Error::BadRequest(format!("Invalid operation_id format: {id}")).into())
}

fn page(limit: i64, offset: i64, minimum: i64, maximum: i64) -> ApiResult<(i64, i64)> {
    let (offset, limit) = crate::query::Paging { limit, offset }.checked(maximum, minimum)?;
    Ok((limit, offset))
}

#[derive(Serialize)]
struct CommonOperation<'a> {
    operation_id: OperationId,
    id: OperationId,
    operation_type: &'a str,
    task_type: &'a str,
    status: hs_core::types::OperationStatus,
    #[serde(serialize_with = "hs_core::time::serialize_timestamp")]
    created_at: Timestamp,
    #[serde(serialize_with = "hs_core::time::serialize_timestamp")]
    updated_at: Timestamp,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    started_at: Option<Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    completed_at: Option<Timestamp>,
    error_message: Option<&'a str>,
    retry_count: i32,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    next_retry_at: Option<Timestamp>,
    progress: Option<&'a Value>,
    mental_model_id: Option<&'a Value>,
    details: Option<RefreshDetails<'a>>,
}

#[derive(Serialize)]
struct RefreshDetails<'a> {
    operation_type: &'static str,
    outcome: &'a Value,
    failure_reason: Option<&'a Value>,
}

impl<'a> CommonOperation<'a> {
    fn new(op: &'a OperationView, started_at: Option<Timestamp>) -> Self {
        let metadata = &op.result_metadata;
        let details = if op.operation_type == "refresh_mental_model" {
            metadata
                .get("outcome")
                .filter(|value| !value.is_null())
                .map(|outcome| RefreshDetails {
                    operation_type: "refresh_mental_model",
                    outcome,
                    failure_reason: metadata.get("failure_reason"),
                })
        } else {
            None
        };
        Self {
            operation_id: op.operation_id,
            id: op.operation_id,
            operation_type: &op.operation_type,
            task_type: &op.operation_type,
            status: op.status,
            created_at: op.created_at,
            updated_at: op.updated_at,
            started_at,
            completed_at: op.completed_at,
            error_message: op.error_message.as_deref(),
            retry_count: op.retry_count,
            next_retry_at: op.next_retry_at,
            progress: metadata.get("progress"),
            mental_model_id: metadata.get("mental_model_id"),
            details,
        }
    }
}

#[derive(Serialize)]
struct OperationListItem<'a> {
    #[serde(flatten)]
    common: CommonOperation<'a>,
    items_count: i64,
    document_id: Option<&'a Value>,
    filename: Option<&'a Value>,
}

fn operation_list_item(op: &OperationView) -> OperationListItem<'_> {
    OperationListItem {
        common: CommonOperation::new(op, op.started_at),
        // The reference list schema requires an integer (D-095). Older rows
        // can contain null or malformed metadata; use the missing-count default.
        items_count: op
            .result_metadata
            .get("items_count")
            .and_then(Value::as_i64)
            .unwrap_or_default(),
        document_id: op.result_metadata.get("document_id"),
        filename: op.result_metadata.get("original_filename"),
    }
}

#[derive(Serialize)]
pub(crate) struct OperationsPage<'a> {
    bank_id: &'a str,
    total: i64,
    limit: i64,
    offset: i64,
    operations: Vec<OperationListItem<'a>>,
}

#[derive(Serialize)]
pub(crate) struct OperationDetail<'a> {
    #[serde(flatten)]
    common: CommonOperation<'a>,
    result_metadata: &'a JsonObject,
    task_payload: (),
    child_operations: Option<&'a [hs_store::OperationChild]>,
}

#[derive(Deserialize)]
#[serde(default)]
pub(crate) struct OperationsQuery {
    status: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    limit: i64,
    offset: i64,
    exclude_parents: bool,
}
impl Default for OperationsQuery {
    fn default() -> Self {
        Self {
            status: None,
            kind: None,
            limit: 20,
            offset: 0,
            exclude_parents: false,
        }
    }
}
async fn list_operations(
    state: State<Arc<AppState>>,
    path: BankPath,
    query: ApiQuery<OperationsQuery>,
) -> ApiResult<axum::response::Response> {
    list_operations_with(state, path, query, |page| Ok(Json(page).into_response())).await
}

pub(crate) async fn list_operations_with<T>(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<OperationsQuery>,
    project: impl FnOnce(OperationsPage<'_>) -> ApiResult<T>,
) -> ApiResult<T> {
    path.require_bank()?;
    let (limit, offset) = page(query.limit, query.offset, 1, 100)?;
    let (total, operations) = state
        .store
        .operation_http_page(
            &state.schema(&path.ctx)?,
            &path.bank,
            query.status.as_deref(),
            query.kind.as_deref(),
            query.exclude_parents,
            Page::new(offset, limit)?,
        )
        .await?;
    let operations: Vec<_> = operations.iter().map(operation_list_item).collect();
    project(OperationsPage {
        bank_id: &path.bank,
        total,
        limit,
        offset,
        operations,
    })
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(crate) struct OperationQuery {
    #[serde(rename = "include_payload")]
    _include_payload: bool,
}
async fn get_operation(
    state: State<Arc<AppState>>,
    path: BankPath,
    query: ApiQuery<OperationQuery>,
) -> ApiResult<axum::response::Response> {
    get_operation_with(state, path, query, |detail| {
        Ok(match detail {
            Ok(detail) => Json(detail).into_response(),
            Err(missing) => Json(missing).into_response(),
        })
    })
    .await
}

pub(crate) async fn get_operation_with<T>(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(_): ApiQuery<OperationQuery>,
    project: impl FnOnce(Result<OperationDetail<'_>, Value>) -> ApiResult<T>,
) -> ApiResult<T> {
    let id = operation_id(&path)?;
    let Some((op, child_rows)) = state
        .store
        .operation_http_detail(
            &state.schema(&path.ctx)?,
            &path.bank,
            id,
            state.config.webhook_expose_response_body,
        )
        .await?
    else {
        return project(Err(
            json!({"operation_id":id,"id":id,"status":"not_found","operation_type":null,"task_type":null,
            "created_at":null,"updated_at":null,"started_at":null,"completed_at":null,"error_message":null,
            "mental_model_id":null,"retry_count":null,"next_retry_at":null,"progress":null,"details":null,
            "result_metadata":null,"child_operations":null,"task_payload":null}),
        ));
    };
    let started_at = op
        .started_at
        .into_iter()
        .chain(
            child_rows
                .iter()
                .flatten()
                .filter_map(|child| child.started_at),
        )
        .min();
    // D-091: never expose the persisted task payload.
    project(Ok(OperationDetail {
        common: CommonOperation::new(&op, started_at),
        result_metadata: &op.result_metadata,
        task_payload: (),
        child_operations: child_rows.as_deref(),
    }))
}

async fn check_operation_change(
    state: &AppState,
    path: &BankPath,
    id: OperationId,
    changed: bool,
    action: &str,
) -> Reply {
    if changed {
        return Ok(Json(
            json!({"success":true,"message":format!("Operation {id} {action}"),"operation_id":id}),
        ));
    }
    path.ctx.check_cancelled()?;
    if !state
        .store
        .operation_exists(&state.schema(&path.ctx)?, &path.bank, id)
        .await?
    {
        return Err(missing(&format!(
            "Operation {id} not found for bank {}",
            path.bank
        )));
    }
    Err(Error::Conflict(format!(
        "Operation {id} cannot be {action} in its current state"
    ))
    .into())
}

pub(crate) async fn cancel_operation(State(state): State<Arc<AppState>>, path: BankPath) -> Reply {
    let id = operation_id(&path)?;
    let changed = state
        .engine
        .cancel_operation(&path.bank, id, &path.ctx)
        .await?;
    check_operation_change(&state, &path, id, changed, "cancelled").await
}

pub(crate) async fn retry_operation(State(state): State<Arc<AppState>>, path: BankPath) -> Reply {
    let id = operation_id(&path)?;
    let changed = state
        .engine
        .retry_operation(&path.bank, id, &path.ctx)
        .await?;
    check_operation_change(&state, &path, id, changed, "queued for retry").await
}

pub(crate) async fn delete_operation(State(state): State<Arc<AppState>>, path: BankPath) -> Reply {
    let id = operation_id(&path)?;
    let changed = state
        .engine
        .delete_operation(&path.bank, id, &path.ctx)
        .await?;
    check_operation_change(&state, &path, id, changed, "deleted").await
}

type StandardQuery = crate::query::Paging;

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct HttpConfig {
    method: String,
    timeout_seconds: i64,
    headers: BTreeMap<String, String>,
    params: BTreeMap<String, String>,
}
impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            method: "POST".into(),
            timeout_seconds: 30,
            headers: BTreeMap::new(),
            params: BTreeMap::new(),
        }
    }
}
fn default_events() -> Vec<String> {
    vec!["consolidation.completed".into()]
}
const fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct CreateWebhook {
    url: String,
    secret: Option<String>,
    #[serde(default = "default_events")]
    event_types: Vec<String>,
    #[serde(default = "yes")]
    enabled: bool,
    #[serde(default)]
    http_config: HttpConfig,
}

fn config_object(config: &HttpConfig) -> ApiResult<JsonObject> {
    if !matches!(config.method.to_ascii_uppercase().as_str(), "GET" | "POST")
        || config.timeout_seconds <= 0
    {
        return Err(Error::BadRequest("Invalid webhook HTTP configuration".into()).into());
    }
    serde_json::from_value(json!(config))
        .map_err(|error| Error::BadRequest(error.to_string()).into())
}

fn webhook_response(hook: Webhook) -> ApiResult<Value> {
    // Public webhook models always redact signing secrets (D-091).
    let config: HttpConfig = serde_json::from_value(Value::Object(hook.http_config))
        .map_err(|error| Error::BadRequest(error.to_string()))?;
    Ok(
        json!({"id":hook.id,"bank_id":hook.bank_id,"url":hook.url,"secret":null,"event_types":hook.event_types,
        "enabled":hook.enabled,"http_config":config,"created_at":isoformat_utc(hook.created_at),"updated_at":isoformat_utc(hook.updated_at)}),
    )
}

async fn create_webhook(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(request): ApiJson<CreateWebhook>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    validate_webhook_url(&request.url, &state.config.webhook_allowed_hosts)?;
    let now = Timestamp::now();
    let hook = Webhook {
        id: Uuid::new_v4(),
        bank_id: Some(path.bank.clone()),
        url: request.url,
        secret: request.secret,
        event_types: request.event_types,
        enabled: request.enabled,
        created_at: now,
        updated_at: now,
        http_config: config_object(&request.http_config)?,
    };
    let (hook, created) = state
        .store
        .create_bank_webhook(&state.schema(&path.ctx)?, &hook)
        .await?;
    state
        .engine
        .apply_default_bank_resources(&path.bank, created, &path.ctx)
        .await;
    Ok((StatusCode::CREATED, Json(webhook_response(hook)?)))
}
async fn list_webhooks(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<StandardQuery>,
) -> Reply {
    path.require_bank()?;
    let (limit, offset) = page(query.limit, query.offset, 0, 1000)?;
    let (total, hooks) = state
        .store
        .webhook_http_page(&state.schema(&path.ctx)?, &path.bank, limit, offset)
        .await?;
    let items = hooks
        .into_iter()
        .map(webhook_response)
        .collect::<ApiResult<Vec<_>>>()?;
    Ok(Json(
        json!({"items":items,"total":total,"limit":limit,"offset":offset}),
    ))
}

fn webhook_id(path: &BankPath) -> ApiResult<Uuid> {
    path.name("webhook_id")?.parse().map_err(|_| {
        Error::Rejected {
            status: 422,
            reason: "Invalid webhook ID".into(),
        }
        .into()
    })
}
async fn delete_webhook(State(state): State<Arc<AppState>>, path: BankPath) -> Reply {
    if !state
        .store
        .delete_webhook(
            &state.schema(&path.ctx)?,
            Some(&path.bank),
            webhook_id(&path)?,
        )
        .await?
    {
        return Err(missing("Webhook not found"));
    }
    Ok(Json(
        json!({"success":true,"message":null,"deleted_count":null}),
    ))
}

// The outer option distinguishes an absent PATCH field from an explicit JSON null.
#[allow(clippy::option_option)]
fn explicit_option<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<Option<T>>, D::Error> {
    Option::deserialize(deserializer).map(Some)
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct UpdateWebhook {
    url: Option<String>,
    #[serde(deserialize_with = "explicit_option")]
    #[allow(clippy::option_option)] // PATCH distinguishes leave unchanged, clear, and replace.
    secret: Option<Option<String>>,
    event_types: Option<Vec<String>>,
    enabled: Option<bool>,
    http_config: Option<HttpConfig>,
}

async fn update_webhook(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(request): ApiJson<UpdateWebhook>,
) -> Reply {
    let id = webhook_id(&path)?;
    if let Some(url) = &request.url {
        validate_webhook_url(url, &state.config.webhook_allowed_hosts)?;
    }
    let changes = WebhookPatch {
        url: request.url,
        secret: request.secret,
        event_types: request.event_types,
        enabled: request.enabled,
        http_config: request
            .http_config
            .as_ref()
            .map(config_object)
            .transpose()?,
    };
    if changes.url.is_none()
        && changes.secret.is_none()
        && changes.event_types.is_none()
        && changes.enabled.is_none()
        && changes.http_config.is_none()
    {
        return Err(Error::Rejected {
            status: 422,
            reason: "No fields provided to update".into(),
        }
        .into());
    }
    let hook = state
        .store
        .patch_webhook(&state.schema(&path.ctx)?, &path.bank, id, &changes)
        .await?
        .ok_or_else(|| missing("Webhook not found"))?;
    Ok(Json(webhook_response(hook)?))
}

#[derive(Deserialize)]
#[serde(default)]
struct DeliveryQuery {
    limit: i64,
    cursor: Option<Timestamp>,
}
impl Default for DeliveryQuery {
    fn default() -> Self {
        Self {
            limit: 50,
            cursor: None,
        }
    }
}

async fn deliveries(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<DeliveryQuery>,
) -> Reply {
    let (limit, _) = page(query.limit, 0, 1, 200)?;
    let mut items = state
        .store
        .webhook_delivery_page(
            &state.schema(&path.ctx)?,
            &path.bank,
            webhook_id(&path)?,
            limit + 1,
            query.cursor,
            state.config.webhook_expose_response_body,
        )
        .await?;
    let limit =
        usize::try_from(limit).map_err(|_| Error::BadRequest("Invalid page limit".into()))?;
    let more = items.len() > limit;
    items.truncate(limit);
    let next_cursor = more
        .then(|| items.last().map(|item| item.created_at))
        .flatten();
    let items:Vec<_>=items.into_iter().map(|item|json!({
        "id":item.id,"event_id":item.event_id,"webhook_id":item.webhook_id,"url":item.url,"event_type":item.event_type,
        "status":item.status,"attempts":item.attempts,"next_retry_at":item.next_retry_at.map(isoformat_utc),
        "last_error":item.last_error,"last_response_status":item.last_response_status,
        "last_response_body":item.last_response_body,"last_attempt_at":item.last_attempt_at,
        "created_at":isoformat_utc(item.created_at),"updated_at":isoformat_utc(item.updated_at)
    })).collect();
    Ok(Json(
        json!({"items":items,"next_cursor":next_cursor.map(isoformat_utc)}),
    ))
}

async fn clear_observations(State(state): State<Arc<AppState>>, path: BankPath) -> Reply {
    let count = state
        .store
        .clear_observation_bank(&state.schema(&path.ctx)?, &path.bank)
        .await?;
    Ok(Json(
        json!({"success":true,"message":format!("Cleared {count} observations"),"deleted_count":count}),
    ))
}
async fn observation_scopes(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<StandardQuery>,
) -> Reply {
    path.require_bank()?;
    let (limit, offset) = page(query.limit, query.offset, 0, 1000)?;
    let (total, scopes) = state
        .store
        .observation_scope_counts_scoped(
            &state.schema(&path.ctx)?,
            &path.bank,
            limit,
            offset,
            &path.scope(),
        )
        .await?;
    let scopes: Vec<_> = scopes
        .into_iter()
        .map(|(tags, count)| json!({"tags":tags,"count":count}))
        .collect();
    Ok(Json(
        json!({"scopes":scopes,"total":total,"limit":limit,"offset":offset}),
    ))
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ConsolidationRequest {
    observation_scopes: Option<Vec<Vec<String>>>,
}

async fn consolidate(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<Option<ConsolidationRequest>>,
) -> Reply {
    let task = ConsolidationTask {
        caller_requested: true,
        observation_scopes: input.and_then(|input| input.observation_scopes),
        ..Default::default()
    };
    let (id, deduplicated) = state
        .engine
        .submit_consolidation_result(&path.bank, task, &path.ctx)
        .await?;
    Ok(Json(json!({"operation_id":id,"deduplicated":deduplicated})))
}
async fn recover_consolidation(State(state): State<Arc<AppState>>, path: BankPath) -> Reply {
    let count = state
        .store
        .recover_consolidation(&state.schema(&path.ctx)?, &path.bank)
        .await?;
    Ok(Json(json!({"retried_count":count})))
}
async fn clear_source_observations(State(state): State<Arc<AppState>>, path: BankPath) -> Reply {
    let id = path.name("memory_id")?;
    let id: Uuid = id
        .parse()
        .map_err(|_| Error::BadRequest(format!("Invalid memory_id: '{id}' is not a valid UUID")))?;
    let count = state
        .store
        .clear_source_observations_scoped(&state.schema(&path.ctx)?, &path.bank, id, &path.ctx)
        .await?;
    let config = state.resolver.resolve(&path.bank, &path.ctx).await?;
    if config.enable_auto_consolidation {
        state
            .engine
            .submit_consolidation(&path.bank, ConsolidationTask::default(), &path.ctx)
            .await?;
    }
    Ok(Json(json!({"deleted_count":count})))
}

#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
struct PreviewRule {
    tags: Vec<String>,
    tags_match: Option<String>,
}
#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
struct PreviewStrategy {
    scopes: Vec<PreviewRule>,
    observations_mission: Option<String>,
    max_observations_per_scope: Option<i64>,
    consolidation_source_facts_max_tokens: Option<i64>,
    consolidation_source_facts_max_tokens_per_observation: Option<i64>,
}

#[derive(Deserialize)]
struct PreviewRequest {
    strategies: Vec<PreviewStrategy>,
    #[serde(default = "default_sample")]
    sample_limit: usize,
}
const fn default_sample() -> usize {
    5
}
async fn preview_strategies(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<PreviewRequest>,
) -> Reply {
    path.require_bank()?;
    if input.sample_limit > 50 {
        return Err(validation(
            json!(["body", "sample_limit"]),
            "Input should be less than or equal to 50",
            "less_than_equal",
        ));
    }
    let rules = input
        .strategies
        .iter()
        .map(|strategy| strategy.scopes.len())
        .sum::<usize>();
    if rules > 1024 || input.strategies.len() > 100 {
        return Err(Error::BadRequest("Strategy preview limit exceeded".into()).into());
    }
    for (i, strategy) in input.strategies.iter().enumerate() {
        for (j, rule) in strategy.scopes.iter().enumerate() {
            if rule
                .tags_match
                .as_deref()
                .is_some_and(|mode| !matches!(mode, "all" | "exact"))
            {
                return Err(validation(
                    json!(["body", "strategies", i, "scopes", j, "tags_match"]),
                    "must be one of all, exact",
                    "value_error",
                ));
            }
        }
    }
    let strategies: Vec<_> = input
        .strategies
        .into_iter()
        .map(|strategy| json!(strategy))
        .collect();
    Ok(Json(
        state
            .engine
            .preview_consolidation_strategies(
                &path.bank,
                &strategies,
                input.sample_limit,
                &path.ctx,
            )
            .await?,
    ))
}

async fn observation_tree(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<crate::query::TagQuery>,
) -> ApiResult<impl IntoResponse> {
    path.require_bank()?;
    let filter = path.scoped(query.observation()?);
    let result = state
        .engine
        .observation_tree(&path.bank, &filter, &path.ctx)
        .await?;
    Ok(([(header::CONTENT_TYPE, "application/json")], result))
}
