//! Mental-model, page and directive HTTP adapters.
use std::{collections::HashMap, sync::Arc};

use axum::{Json, extract::State, http::StatusCode};
use hs_core::{
    Error,
    config::RefreshMode,
    time::isoformat_utc,
    types::{Directive, JsonObject, MentalModel, TagsMatch},
};
use hs_engine::mental_models::{
    CreateDirective, CreateFolder, CreateMentalModel, CreatePage, DirectivePatch, MentalModelPatch,
    PageNodePatch, PageParent, page_type, render_page_markdown,
};
use hs_store::{KnowledgePage, ModelRead, ModelReadDetail, Page, tags::TagFilter};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use crate::{
    ApiResult, AppState,
    contract::{Routes, reference},
    error::{missing, validation},
    extract::{ApiJson, ApiQuery, BankPath},
    http::local,
    query::TagQuery,
};

pub(crate) fn register(routes: &mut Routes) {
    register_models(routes);
    register_pages(routes);
    register_directives(routes);
}

fn register_models(routes: &mut Routes) {
    routes.endpoint(&crate::contract::endpoints::LIST_MODELS, list_models);
    routes.endpoint(
        &crate::contract::endpoints::CREATE_MODEL,
        local(create_model),
    );
    routes.endpoint(&crate::contract::endpoints::SEARCH_MODELS, search_models);
    routes.endpoint(&crate::contract::endpoints::GET_MODEL, get_model);
    routes.endpoint(
        &crate::contract::endpoints::UPDATE_MODEL,
        local(update_model),
    );
    routes.endpoint(
        &crate::contract::endpoints::DELETE_MODEL,
        local(delete_model),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/history",
        model_history,
    );
    routes.endpoint(
        &crate::contract::endpoints::REFRESH_MODEL,
        local(refresh_model),
    );
    routes.post(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/dry-run-refresh",
        local(dry_run_model),
    );
    routes.endpoint(&crate::contract::endpoints::CLEAR_MODEL, local(clear_model));
}

fn register_pages(routes: &mut Routes) {
    routes.endpoint(&crate::contract::endpoints::PAGE_TREE, page_tree);
    routes.get("/v1/default/banks/{bank_id}/knowledge-base/tree", page_tree);
    routes.endpoint(
        &crate::contract::endpoints::CREATE_FOLDER,
        local(create_folder),
    );
    routes.post(
        "/v1/default/banks/{bank_id}/knowledge-base/folders",
        local(create_folder),
    );
    routes.endpoint(&crate::contract::endpoints::CREATE_PAGE, local(create_page));
    routes.post(
        "/v1/default/banks/{bank_id}/knowledge-base/pages",
        local(create_page),
    );
    routes.get("/v1/default/banks/{bank_id}/pages/export", export_pages);
    routes.get(
        "/v1/default/banks/{bank_id}/knowledge-base/export",
        export_pages,
    );
    routes.endpoint(&crate::contract::endpoints::SEARCH_PAGES, search_pages);
    routes.get(
        "/v1/default/banks/{bank_id}/knowledge-base/search",
        search_pages,
    );
    routes.endpoint(&crate::contract::endpoints::GET_PAGE, get_page);
    routes.get(
        "/v1/default/banks/{bank_id}/knowledge-base/pages/{page_id}",
        get_page,
    );
    routes.endpoint(&crate::contract::endpoints::UPDATE_NODE, local(update_node));
    routes.patch(
        "/v1/default/banks/{bank_id}/knowledge-base/nodes/{node_id}",
        local(update_node),
    );
    routes.endpoint(&crate::contract::endpoints::DELETE_NODE, local(delete_node));
    routes.delete(
        "/v1/default/banks/{bank_id}/knowledge-base/nodes/{node_id}",
        local(delete_node),
    );
}

fn register_directives(routes: &mut Routes) {
    routes.endpoint(
        &crate::contract::endpoints::LIST_DIRECTIVES,
        list_directives,
    );
    routes.endpoint(
        &crate::contract::endpoints::CREATE_DIRECTIVE,
        local(create_directive),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/directives/{directive_id}",
        get_directive,
    );
    routes.patch(
        "/v1/default/banks/{bank_id}/directives/{directive_id}",
        local(update_directive),
    );
    routes.endpoint(
        &crate::contract::endpoints::DELETE_DIRECTIVE,
        local(delete_directive),
    );
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Detail {
    Basic,
    #[default]
    Metadata,
    Content,
    Full,
}
impl Detail {
    fn projection(self) -> ModelReadDetail {
        match self {
            Self::Basic | Self::Metadata => ModelReadDetail::Metadata,
            Self::Content => ModelReadDetail::Content,
            Self::Full => ModelReadDetail::Full,
        }
    }
}
fn full() -> Detail {
    Detail::Full
}
fn page_limit() -> i64 {
    100
}
fn search_limit() -> i64 {
    10
}
fn yes() -> bool {
    true
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ListMatch {
    #[default]
    Any,
    All,
    Exact,
}
impl ListMatch {
    fn filter(self, tags: Vec<String>) -> TagFilter {
        let mode = if tags.is_empty() {
            TagsMatch::Any
        } else {
            match self {
                Self::Any => TagsMatch::AnyStrict,
                Self::All => TagsMatch::AllStrict,
                Self::Exact => TagsMatch::Exact,
            }
        };
        TagFilter {
            tags,
            mode,
            ..Default::default()
        }
    }
}
#[derive(Deserialize)]
pub(crate) struct ModelListQuery {
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    tags_match: ListMatch,
    #[serde(default)]
    detail: Detail,
    #[serde(default = "page_limit")]
    limit: i64,
    #[serde(default)]
    offset: i64,
    #[serde(default)]
    exclude_pages: bool,
    #[serde(default)]
    exclude_knowledge_pages: bool,
}
#[derive(Deserialize)]
pub(crate) struct GetModelQuery {
    #[serde(default = "full")]
    detail: Detail,
}
#[derive(Deserialize)]
pub(crate) struct SearchQuery {
    q: String,
    #[serde(default = "search_limit")]
    limit: i64,
    #[serde(flatten)]
    tags: TagQuery,
}

fn paging(offset: i64, limit: i64) -> ApiResult<(Page, i64)> {
    crate::query::check_offset(offset)?;
    let limit = crate::query::check_limit(limit, 1, 1000)?;
    Ok((Page::new(offset, limit)?, limit))
}
fn tokens(max_tokens: Option<i32>) -> ApiResult<Option<i32>> {
    if max_tokens.is_some_and(|n| !(256..=8192).contains(&n)) {
        return Err(validation(
            json!(["body", "max_tokens"]),
            "Model max_tokens must be between 256 and 8192",
            "value_error",
        ));
    }
    Ok(max_tokens)
}

fn trigger_properties() -> &'static serde_json::Map<String, Value> {
    reference()["components"]["schemas"]["MentalModelTrigger-Output"]["properties"]
        .as_object()
        .expect("reference trigger is an object")
}
fn trigger_input(trigger: Option<JsonObject>) -> Option<JsonObject> {
    trigger.map(|mut trigger| {
        // HTTP request schemas accept extra fields but must never expose the
        // internal refresh-scope settings as writable inputs.
        trigger.retain(|key, _| trigger_properties().contains_key(key));
        trigger
    })
}
pub(crate) fn trigger_response(trigger: Option<Value>) -> Value {
    let Some(Value::Object(mut trigger)) = trigger else {
        return Value::Null;
    };
    Value::Object(
        trigger_properties()
            .iter()
            .map(|(name, property)| {
                (
                    name.clone(),
                    trigger
                        .remove(name)
                        .unwrap_or_else(|| property.get("default").cloned().unwrap_or(Value::Null)),
                )
            })
            .collect(),
    )
}
#[derive(Serialize)]
pub(crate) struct ModelResponse {
    id: String,
    bank_id: String,
    name: String,
    tags: Vec<String>,
    source_query: Option<String>,
    content: Option<String>,
    max_tokens: Option<i32>,
    trigger: Value,
    reflect_response: Option<Value>,
    #[serde(serialize_with = "hs_core::time::serialize_timestamp")]
    last_refreshed_at: jiff::Timestamp,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    last_memory_seen_at: Option<jiff::Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    last_refresh_failed_at: Option<jiff::Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    last_full_refreshed_at: Option<jiff::Timestamp>,
    #[serde(serialize_with = "hs_core::time::serialize_timestamp")]
    created_at: jiff::Timestamp,
    is_page: Option<bool>,
    is_knowledge_page: Option<bool>,
    is_stale: Option<bool>,
}

impl ModelResponse {
    fn read(model: ModelRead, page: Option<bool>) -> Self {
        Self {
            id: model.id,
            bank_id: model.bank_id,
            name: model.name,
            tags: model.tags,
            source_query: model.source_query,
            content: model.content,
            max_tokens: model.max_tokens,
            trigger: trigger_response(model.trigger),
            reflect_response: model.reflect_response,
            last_refreshed_at: model.last_refreshed_at,
            last_memory_seen_at: model.last_memory_seen_at,
            last_refresh_failed_at: model.last_refresh_failed_at,
            last_full_refreshed_at: model.last_full_refreshed_at,
            created_at: model.created_at,
            is_page: page,
            is_knowledge_page: page,
            is_stale: model.is_stale,
        }
    }
}

fn model_response(model: ModelRead) -> ModelResponse {
    let page = model.is_page;
    ModelResponse::read(model, Some(page))
}
fn mutation_response(model: MentalModel) -> ModelResponse {
    ModelResponse::read(
        ModelRead {
            id: model.id,
            bank_id: model.bank_id,
            name: model.name,
            tags: model.tags.unwrap_or_default(),
            source_query: Some(model.source_query),
            content: Some(model.content),
            max_tokens: Some(model.max_tokens),
            trigger: Some(model.trigger),
            reflect_response: model.reflect_response,
            last_refreshed_at: model.last_refreshed_at,
            last_memory_seen_at: model.last_memory_seen_at,
            last_refresh_failed_at: model.last_refresh_failed_at,
            last_full_refreshed_at: model.last_full_refreshed_at,
            created_at: model.created_at,
            is_page: false,
            is_stale: None,
        },
        None,
    )
}

#[derive(Serialize)]
pub(crate) struct ModelPage<T> {
    #[serde(flatten)]
    pub(crate) page: PageItems<T>,
    limit: i64,
    offset: i64,
}

#[derive(Serialize)]
pub(crate) struct PageItems<T> {
    items: Vec<T>,
    total: i64,
}

#[derive(Serialize)]
pub(crate) struct Deleted {
    status: &'static str,
}

fn deleted(ok: bool, what: &str) -> ApiResult<Json<Deleted>> {
    if !ok {
        return Err(missing(what));
    }
    Ok(Json(Deleted { status: "deleted" }))
}

pub(crate) async fn list_models(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<ModelListQuery>,
) -> ApiResult<Json<ModelPage<ModelResponse>>> {
    path.require_named_bank()?;
    let (page, limit) = paging(query.offset, query.limit)?;
    let tags = path.scoped(query.tags_match.filter(query.tags));
    let (items, total) = state
        .store
        .list_model_details(
            &state.schema(&path.ctx)?,
            &path.bank,
            &tags,
            page,
            query.detail.projection(),
            query.detail != Detail::Basic,
            query.exclude_pages || query.exclude_knowledge_pages,
        )
        .await?;
    Ok(Json(ModelPage {
        page: PageItems {
            items: items.into_iter().map(model_response).collect(),
            total,
        },
        limit,
        offset: query.offset,
    }))
}
pub(crate) async fn get_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<GetModelQuery>,
) -> ApiResult<Json<ModelResponse>> {
    let id = path.name("mental_model_id")?;
    state
        .engine
        .validate_model_get(&path.bank, id, &path.ctx)
        .await?;
    let mut model = state
        .store
        .read_model_details(
            &state.schema(&path.ctx)?,
            &path.bank,
            &path.scope(),
            &[id],
            query.detail.projection(),
            query.detail == Detail::Full,
        )
        .await?
        .pop()
        .ok_or_else(|| missing(&format!("Mental model '{id}' not found")))?;
    hydrate_model_attachments(&state, &path, &mut model).await?;
    state
        .engine
        .complete_model_get(&path.bank, id, &path.ctx)
        .await;
    Ok(Json(model_response(model)))
}

// The stored refresh grounding records evidence IDs. Resolve its current
// attachments on a full model read, under the same scope as memory detail.
async fn hydrate_model_attachments(
    state: &AppState,
    path: &BankPath,
    model: &mut ModelRead,
) -> ApiResult<()> {
    let Some(groups) = model
        .reflect_response
        .as_mut()
        .and_then(|response| response.get_mut("based_on"))
        .and_then(Value::as_object_mut)
    else {
        return Ok(());
    };
    let facts: Vec<_> = groups
        .iter_mut()
        .filter(|(kind, _)| matches!(kind.as_str(), "world" | "experience" | "observation"))
        .filter_map(|(_, facts)| facts.as_array_mut())
        .flatten()
        .filter_map(Value::as_object_mut)
        .filter_map(|fact| {
            // Like the reference projection, never expose internal storage IDs.
            fact.remove("attachment_ids");
            let id = uuid::Uuid::parse_str(fact.get("id")?.as_str()?).ok()?;
            Some((id, fact))
        })
        .collect();
    if facts.is_empty() {
        return Ok(());
    }
    let mut ids: Vec<_> = facts.iter().map(|(id, _)| *id).collect();
    ids.sort_unstable();
    ids.dedup();
    let attachments: HashMap<_, _> = state
        .store
        .attachments_for_memories(
            &state.schema(&path.ctx)?,
            &path.bank,
            &ids,
            &path.ctx.tag_scope,
        )
        .await?
        .into_iter()
        .map(|(id, rows)| {
            (
                id,
                Value::Array(crate::files::attachment_payloads(&path.bank, rows)),
            )
        })
        .collect();
    for (id, fact) in facts {
        if let Some(payload) = attachments.get(&id.to_string()) {
            fact.insert("attachments".into(), payload.clone());
        }
    }
    Ok(())
}
#[derive(Deserialize)]
pub(crate) struct CreateModelBody {
    id: Option<String>,
    name: String,
    source_query: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default = "default_model_tokens")]
    max_tokens: i32,
    #[serde(default)]
    trigger: JsonObject,
}
fn default_model_tokens() -> i32 {
    2048
}
pub(crate) async fn create_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<CreateModelBody>,
) -> ApiResult<Json<Value>> {
    let request = CreateMentalModel {
        id: body.id,
        name: body.name,
        source_query: body.source_query,
        tags: body.tags,
        max_tokens: tokens(Some(body.max_tokens))?,
        trigger: trigger_input(Some(body.trigger)),
        ..Default::default()
    };
    let result = state
        .engine
        .create_mental_model(&path.bank, request, &path.scope(), &path.ctx)
        .await?;
    Ok(Json(
        json!({"mental_model_id":result.model.id,"operation_id":result.operation_id}),
    ))
}
#[derive(Deserialize, Default)]
pub(crate) struct UpdateModelBody {
    name: Option<String>,
    source_query: Option<String>,
    tags: Option<Vec<String>>,
    max_tokens: Option<i32>,
    trigger: Option<JsonObject>,
}
impl UpdateModelBody {
    fn patch(self) -> ApiResult<MentalModelPatch> {
        Ok(MentalModelPatch {
            name: self.name,
            source_query: self.source_query,
            tags: self.tags,
            max_tokens: tokens(self.max_tokens)?,
            trigger: trigger_input(self.trigger),
            ..Default::default()
        })
    }
}
pub(crate) async fn update_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<UpdateModelBody>,
) -> ApiResult<Json<ModelResponse>> {
    let id = path.name("mental_model_id")?;
    let model = state
        .engine
        .update_mental_model(&path.bank, id, &body.patch()?, &path.scope(), &path.ctx)
        .await?
        .ok_or_else(|| missing(&format!("Mental model '{id}' not found")))?;
    Ok(Json(mutation_response(model)))
}
pub(crate) async fn delete_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Deleted>> {
    let id = path.name("mental_model_id")?;
    deleted(
        state
            .engine
            .delete_mental_model(&path.bank, id, &path.scope(), &path.ctx)
            .await?,
        "Mental model not found",
    )
}
async fn clear_model(
    state: State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<ModelResponse>> {
    Ok(Json(mutation_response(
        clear_model_data(state, path).await?,
    )))
}

pub(crate) async fn clear_model_id(
    state: State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<String>> {
    Ok(Json(clear_model_data(state, path).await?.id))
}

async fn clear_model_data(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<MentalModel> {
    let id = path.name("mental_model_id")?;
    state
        .engine
        .clear_mental_model(&path.bank, id, &path.scope(), &path.ctx)
        .await?
        .ok_or_else(|| missing(&format!("Mental model '{id}' not found")))
}
#[derive(serde::Serialize)]
#[serde(remote = "hs_store::MentalModelHistory")]
struct HistoryWire {
    previous_content: Option<String>,
    previous_reflect_response: Option<Value>,
    #[serde(serialize_with = "hs_core::time::serialize_timestamp")]
    changed_at: jiff::Timestamp,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    outcome: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_message: Option<String>,
}

#[derive(serde::Serialize)]
#[serde(transparent)]
struct HttpHistory(#[serde(with = "HistoryWire")] hs_store::MentalModelHistory);

async fn model_history(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Vec<HttpHistory>>> {
    let id = path.name("mental_model_id")?;
    let items = state
        .store
        .model_history_all(&state.schema(&path.ctx)?, &path.bank, id, &path.scope())
        .await?
        .ok_or_else(|| missing(&format!("Mental model '{id}' not found")))?;
    Ok(Json(items.into_iter().map(HttpHistory).collect()))
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum ManualMode {
    Full,
}
#[derive(Deserialize)]
pub(crate) struct RefreshBody {
    mode: Option<ManualMode>,
}
pub(crate) async fn refresh_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<Option<RefreshBody>>,
) -> ApiResult<Json<Value>> {
    let id = path.name("mental_model_id")?;
    let mode = body
        .and_then(|b| b.mode)
        .map(|ManualMode::Full| RefreshMode::Full);
    let operation_id = state
        .engine
        .submit_mental_model_refresh(&path.bank, id, mode, &path.scope(), &path.ctx)
        .await?;
    Ok(Json(json!({"operation_id":operation_id,"status":"queued"})))
}
async fn dry_run_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    let id = path.name("mental_model_id")?;
    let report = state
        .engine
        .dry_run_mental_model_refresh(&path.bank, id, None, &path.scope(), &path.ctx)
        .await?;
    let mut result = json!(report);
    result["window"]["created_before"] = json!(isoformat_utc(report.window.created_before));
    result["window"]["created_after"] = json!(report.window.created_after.map(isoformat_utc));
    result["window"]["watermark"] = json!(report.window.watermark.map(isoformat_utc));
    for key in [
        "effective_mode",
        "mode_fallback_reason",
        "outcome",
        "usage",
        "duration_ms",
        "warnings",
        "delta_operations",
        "retraction",
    ] {
        result["trace"][key] = result[key].clone();
    }
    Ok(Json(result))
}
#[derive(Serialize)]
struct SearchHitWire {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    mental_model_id: Option<String>,
    name: String,
    source_query: String,
    snippet: String,
    score: f64,
    #[serde(serialize_with = "hs_core::time::serialize_timestamp")]
    updated_at: jiff::Timestamp,
}

#[derive(Serialize)]
pub(crate) struct SearchResponse {
    results: Vec<SearchHitWire>,
    total: usize,
}

pub(crate) async fn query_search(
    state: &AppState,
    path: &BankPath,
    query: SearchQuery,
    pages_only: bool,
    config: Option<&hs_core::config::HindsightConfig>,
) -> ApiResult<Json<SearchResponse>> {
    path.require_named_bank()?;
    if query.q.is_empty() {
        return Err(validation(
            json!(["query", "q"]),
            "String should have at least 1 character",
            "string_too_short",
        ));
    }
    if query.limit < 1 {
        return Err(validation(
            json!(["query", "limit"]),
            "Input should be greater than or equal to 1",
            "greater_than_equal",
        ));
    }
    let limit = usize::try_from(query.limit.min(50)).unwrap_or(50);
    let tags = path.scoped(query.tags.combined()?);
    let hits = match (pages_only, config) {
        (true, Some(config)) => {
            state
                .engine
                .search_pages_with_config(&path.bank, &query.q, limit, &tags, &path.ctx, config)
                .await?
        }
        (false, Some(config)) => {
            state
                .engine
                .search_mental_models_with_config(
                    &path.bank, &query.q, limit, &tags, &path.ctx, config,
                )
                .await?
        }
        (true, None) => {
            state
                .engine
                .search_pages(&path.bank, &query.q, limit, &tags, &path.ctx)
                .await?
        }
        (false, None) => {
            state
                .engine
                .search_mental_models(&path.bank, &query.q, limit, &tags, &path.ctx)
                .await?
        }
    };
    let total = hits.len();
    let results = hits
        .into_iter()
        .map(|hit| SearchHitWire {
            id: hit.id,
            mental_model_id: pages_only.then_some(hit.mental_model_id),
            name: hit.name,
            source_query: hit.source_query,
            snippet: hit.snippet,
            score: hit.score,
            updated_at: hit.updated_at,
        })
        .collect();
    Ok(Json(SearchResponse { results, total }))
}
pub(crate) async fn search_models(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<SearchQuery>,
) -> ApiResult<Json<SearchResponse>> {
    query_search(&state, &path, query, false, None).await
}
pub(crate) async fn search_pages(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<SearchQuery>,
) -> ApiResult<Json<SearchResponse>> {
    query_search(&state, &path, query, true, None).await
}

#[derive(Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum TreeDetail {
    Basic,
    #[default]
    Metadata,
}
#[derive(Deserialize)]
pub(crate) struct TreeQuery {
    #[serde(default)]
    detail: TreeDetail,
    #[serde(flatten)]
    tags: TagQuery,
}
#[derive(Serialize)]
pub(crate) struct NodeResponse {
    id: String,
    kind: hs_store::KnowledgePageKind,
    name: String,
    parent_id: Option<String>,
    mental_model_id: Option<String>,
    managed: bool,
    description: Option<String>,
    tags: Vec<String>,
    #[serde(serialize_with = "hs_core::time::serialize_timestamp")]
    timestamp: jiff::Timestamp,
    is_stale: Option<bool>,
    #[serde(serialize_with = "hs_core::time::serialize_optional_timestamp")]
    last_refresh_failed_at: Option<jiff::Timestamp>,
    trigger: Value,
    children: Vec<NodeResponse>,
}

fn node_response(node: KnowledgePage, model: Option<&ModelRead>) -> NodeResponse {
    NodeResponse {
        id: node.id,
        kind: node.kind,
        name: node.name,
        parent_id: node.parent_id,
        mental_model_id: node.mental_model_id,
        managed: node.managed,
        description: model.and_then(|m| m.source_query.clone()),
        tags: model.map_or_else(Vec::new, |m| m.tags.clone()),
        timestamp: model.map_or(node.updated_at, |m| m.last_refreshed_at),
        is_stale: model.and_then(|m| m.is_stale),
        last_refresh_failed_at: model.and_then(|m| m.last_refresh_failed_at),
        trigger: trigger_response(model.and_then(|m| m.trigger.clone())),
        children: Vec::new(),
    }
}

fn nested_children(
    by_parent: &mut HashMap<String, Vec<KnowledgePage>>,
    nodes: Vec<KnowledgePage>,
    models: &HashMap<&str, &ModelRead>,
    depth: usize,
) -> ApiResult<Vec<NodeResponse>> {
    if nodes.is_empty() {
        return Ok(Vec::new());
    }
    if depth > 128 {
        return Err(Error::BadRequest("Page tree exceeds maximum nesting depth".into()).into());
    }
    nodes
        .into_iter()
        .map(|node| {
            let children = by_parent.remove(&node.id).unwrap_or_default();
            let model = node
                .mental_model_id
                .as_deref()
                .and_then(|id| models.get(id).copied());
            let mut value = node_response(node, model);
            value.children = nested_children(by_parent, children, models, depth + 1)?;
            Ok(value)
        })
        .collect()
}

#[derive(Serialize)]
pub(crate) struct PageTreeResponse {
    roots: Vec<NodeResponse>,
}

pub(crate) fn tree_projection(
    nodes: Vec<KnowledgePage>,
    rows: &[ModelRead],
) -> ApiResult<PageTreeResponse> {
    let models = rows.iter().map(|row| (row.id.as_str(), row)).collect();
    let has_parent = {
        let ids: std::collections::HashSet<_> = nodes.iter().map(|node| node.id.as_str()).collect();
        nodes
            .iter()
            .map(|node| node.parent_id.as_deref().is_some_and(|id| ids.contains(id)))
            .collect::<Vec<_>>()
    };
    let mut by_parent = HashMap::<String, Vec<KnowledgePage>>::new();
    let mut roots = Vec::new();
    for (node, has_parent) in nodes.into_iter().zip(has_parent) {
        if let Some(parent) = node.parent_id.as_ref().filter(|_| has_parent) {
            by_parent.entry(parent.clone()).or_default().push(node);
        } else {
            roots.push(node);
        }
    }
    Ok(PageTreeResponse {
        roots: nested_children(&mut by_parent, roots, &models, 0)?,
    })
}

/// Estimate only the serialized metadata and hierarchy, never the model body.
pub(crate) fn tree_work_bytes(nodes: &[KnowledgePage], rows: &[ModelRead]) -> usize {
    use hs_core::cpu::{CPU_WORK_BYTES, charge, charge_value};
    let mut remaining = CPU_WORK_BYTES;
    let small = nodes
        .iter()
        .all(|node| charge(&mut remaining, 256) && charge(&mut remaining, node.name.len()))
        && rows.iter().all(|model| {
            charge(
                &mut remaining,
                model.source_query.as_ref().map_or(0, String::len),
            ) && model
                .tags
                .iter()
                .all(|tag| charge(&mut remaining, tag.len()))
                && model
                    .trigger
                    .as_ref()
                    .is_none_or(|value| charge_value(&mut remaining, value))
        });
    if small {
        CPU_WORK_BYTES - remaining
    } else {
        CPU_WORK_BYTES
    }
}

pub(crate) async fn page_tree(
    state: State<Arc<AppState>>,
    path: BankPath,
    query: ApiQuery<TreeQuery>,
) -> ApiResult<Json<PageTreeResponse>> {
    page_tree_with(state, path, query, |tree| Ok(Json(tree))).await
}

pub(crate) async fn page_tree_with<T: Send + 'static>(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<TreeQuery>,
    project: impl FnOnce(PageTreeResponse) -> ApiResult<T> + Send + 'static,
) -> ApiResult<T> {
    path.require_named_bank()?;
    let scope = path.scope();
    let filter = query.tags.combined()?;
    let (tree, rows) = state
        .engine
        .page_tree_details(
            &path.bank,
            &scope,
            Some(&filter),
            query.detail != TreeDetail::Basic,
            &path.ctx,
        )
        .await?;
    let nodes = tree.into_iter().map(|node| node.node).collect::<Vec<_>>();
    let bytes = tree_work_bytes(&nodes, &rows);
    state
        .engine
        .cpu_work(bytes, move || project(tree_projection(nodes, &rows)?))
        .await?
}
#[derive(Deserialize)]
pub(crate) struct CreateFolderBody {
    name: String,
    parent_id: Option<String>,
}
pub(crate) async fn create_folder(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<CreateFolderBody>,
) -> ApiResult<(StatusCode, Json<NodeResponse>)> {
    let node = state
        .engine
        .create_page_folder(
            &path.bank,
            CreateFolder {
                name: body.name,
                parent_id: body.parent_id,
                managed: false,
            },
            &path.scope(),
            &path.ctx,
        )
        .await?;
    Ok((StatusCode::CREATED, Json(node_response(node, None))))
}
#[derive(Deserialize)]
pub(crate) struct CreatePageBody {
    name: String,
    source_query: String,
    parent_id: Option<String>,
    tags: Option<Vec<String>>,
    max_tokens: Option<i32>,
    trigger: Option<JsonObject>,
}
pub(crate) async fn create_page(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<CreatePageBody>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let request = CreatePage {
        model: CreateMentalModel {
            name: body.name,
            source_query: body.source_query,
            tags: body.tags.unwrap_or_default(),
            max_tokens: tokens(body.max_tokens)?,
            trigger: trigger_input(body.trigger),
            ..Default::default()
        },
        parent_id: body.parent_id,
        managed: false,
    };
    let page = state
        .engine
        .create_page(&path.bank, request, &path.scope(), &path.ctx)
        .await?;
    Ok((
        StatusCode::CREATED,
        Json(
            json!({"page_id":page.node.id,"mental_model_id":page.model.id,"operation_id":page.operation_id}),
        ),
    ))
}
async fn get_page(state: State<Arc<AppState>>, path: BankPath) -> ApiResult<Json<Value>> {
    page_payload(state, path, true).await
}

pub(crate) async fn get_page_summary(
    state: State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    page_payload(state, path, false).await
}

async fn page_payload(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    include_body: bool,
) -> ApiResult<Json<Value>> {
    let id = path.name("page_id")?;
    let page = state
        .engine
        .get_page(&path.bank, id, &path.scope(), &path.ctx)
        .await?
        .ok_or_else(|| missing(&format!("Page '{id}' not found")))?;
    let mut model = page.model;
    model.id = page.node.id;
    model.name = page.node.name;
    let (kind, tags) = page_type(model.tags.as_deref().unwrap_or_default());
    let markdown = render_page_markdown(&model, true);
    let mut value = json!({"id":model.id,"name":model.name,"type":kind,"tags":tags,"description":model.source_query,"timestamp":isoformat_utc(model.last_refreshed_at),"markdown":markdown});
    if include_body {
        value["body"] = json!(model.content);
    }
    Ok(Json(value))
}
async fn export_pages(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<hs_engine::mental_models::PageBundle>> {
    path.require_named_bank()?;
    Ok(Json(
        state
            .engine
            .export_pages(&path.bank, &path.scope(), &path.ctx)
            .await?,
    ))
}
fn deserialize_parent<'de, D: Deserializer<'de>>(d: D) -> Result<PageParent, D::Error> {
    Option::<String>::deserialize(d)
        .map(|parent| parent.map_or(PageParent::Root, PageParent::Folder))
}
#[derive(Deserialize)]
pub(crate) struct NodePatchBody {
    #[serde(default, deserialize_with = "deserialize_parent")]
    parent_id: PageParent,
    #[serde(flatten)]
    model: UpdateModelBody,
}
pub(crate) async fn update_node(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<NodePatchBody>,
) -> ApiResult<Json<NodeResponse>> {
    let id = path.name("node_id")?;
    let changes = PageNodePatch {
        parent: body.parent_id,
        model: body.model.patch()?,
    };
    let scope = path.scope();
    let node = state
        .engine
        .update_page_node(&path.bank, id, &changes, &scope, &path.ctx)
        .await?
        .ok_or_else(|| missing(&format!("Page node '{id}' not found")))?;
    let model = if let Some(id) = node.mental_model_id.as_deref() {
        state
            .store
            .read_model_details(
                &state.schema(&path.ctx)?,
                &path.bank,
                &scope,
                &[id],
                ModelReadDetail::Config,
                true,
            )
            .await?
            .pop()
    } else {
        None
    };
    Ok(Json(node_response(node, model.as_ref())))
}
pub(crate) async fn delete_node(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Deleted>> {
    deleted(
        state
            .engine
            .delete_page_node(&path.bank, path.name("node_id")?, &path.scope(), &path.ctx)
            .await?,
        "Page node not found",
    )
}

#[derive(Deserialize)]
pub(crate) struct DirectiveQuery {
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    tags_match: ListMatch,
    #[serde(default = "yes")]
    active_only: bool,
    #[serde(default = "page_limit")]
    limit: i64,
    #[serde(default)]
    offset: i64,
}
fn directive_id(path: &BankPath) -> ApiResult<uuid::Uuid> {
    let id = path.name("directive_id")?;
    uuid::Uuid::parse_str(id).map_err(|_| {
        Error::BadRequest(format!("Invalid directive_id: '{id}' is not a valid UUID")).into()
    })
}
fn directive_response(mut d: Directive) -> Value {
    d.tags = Some(d.tags.take().unwrap_or_default());
    let mut value = json!(d);
    value["created_at"] = json!(isoformat_utc(d.created_at));
    value["updated_at"] = json!(isoformat_utc(d.updated_at));
    value
}
pub(crate) async fn list_directives(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<DirectiveQuery>,
) -> ApiResult<Json<ModelPage<Value>>> {
    path.require_named_bank()?;
    let (page, limit) = paging(query.offset, query.limit)?;
    let filter = path.scoped(query.tags_match.filter(query.tags));
    let (items, total) = state
        .store
        .list_directive_details(
            &state.schema(&path.ctx)?,
            &path.bank,
            query.active_only,
            &filter,
            page,
        )
        .await?;
    Ok(Json(ModelPage {
        page: PageItems {
            items: items.into_iter().map(directive_response).collect(),
            total,
        },
        limit,
        offset: query.offset,
    }))
}
pub(crate) async fn create_directive(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<CreateDirective>,
) -> ApiResult<Json<Value>> {
    Ok(Json(directive_response(
        state
            .engine
            .create_directive(&path.bank, body, &path.scope(), &path.ctx)
            .await?,
    )))
}
async fn get_directive(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    let directive = state
        .engine
        .get_directive(&path.bank, directive_id(&path)?, &path.scope(), &path.ctx)
        .await?
        .ok_or_else(|| missing("Directive not found"))?;
    Ok(Json(directive_response(directive)))
}
async fn update_directive(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<DirectivePatch>,
) -> ApiResult<Json<Value>> {
    let directive = state
        .engine
        .update_directive(
            &path.bank,
            directive_id(&path)?,
            body,
            &path.scope(),
            &path.ctx,
        )
        .await?
        .ok_or_else(|| missing("Directive not found"))?;
    Ok(Json(directive_response(directive)))
}
pub(crate) async fn delete_directive(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Deleted>> {
    deleted(
        state
            .engine
            .delete_directive(&path.bank, directive_id(&path)?, &path.scope(), &path.ctx)
            .await?,
        "Directive not found",
    )
}
