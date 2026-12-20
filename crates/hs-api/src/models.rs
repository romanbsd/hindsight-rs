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
    routes.get("/v1/default/banks/{bank_id}/mental-models", list_models);
    routes.post(
        "/v1/default/banks/{bank_id}/mental-models",
        local(create_model),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/mental-models/search",
        search_models,
    );
    routes.get(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}",
        get_model,
    );
    routes.patch(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}",
        local(update_model),
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}",
        local(delete_model),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/history",
        model_history,
    );
    routes.post(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/refresh",
        local(refresh_model),
    );
    routes.post(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/dry-run-refresh",
        local(dry_run_model),
    );
    routes.post(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/clear",
        local(clear_model),
    );
}

fn register_pages(routes: &mut Routes) {
    routes.get("/v1/default/banks/{bank_id}/pages/tree", page_tree);
    routes.get("/v1/default/banks/{bank_id}/knowledge-base/tree", page_tree);
    routes.post(
        "/v1/default/banks/{bank_id}/pages/folders",
        local(create_folder),
    );
    routes.post(
        "/v1/default/banks/{bank_id}/knowledge-base/folders",
        local(create_folder),
    );
    routes.post("/v1/default/banks/{bank_id}/pages", local(create_page));
    routes.post(
        "/v1/default/banks/{bank_id}/knowledge-base/pages",
        local(create_page),
    );
    routes.get("/v1/default/banks/{bank_id}/pages/export", export_pages);
    routes.get(
        "/v1/default/banks/{bank_id}/knowledge-base/export",
        export_pages,
    );
    routes.get("/v1/default/banks/{bank_id}/pages/search", search_pages);
    routes.get(
        "/v1/default/banks/{bank_id}/knowledge-base/search",
        search_pages,
    );
    routes.get("/v1/default/banks/{bank_id}/pages/{page_id}", get_page);
    routes.get(
        "/v1/default/banks/{bank_id}/knowledge-base/pages/{page_id}",
        get_page,
    );
    routes.patch(
        "/v1/default/banks/{bank_id}/pages/nodes/{node_id}",
        local(update_node),
    );
    routes.patch(
        "/v1/default/banks/{bank_id}/knowledge-base/nodes/{node_id}",
        local(update_node),
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/pages/nodes/{node_id}",
        local(delete_node),
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/knowledge-base/nodes/{node_id}",
        local(delete_node),
    );
}

fn register_directives(routes: &mut Routes) {
    routes.get("/v1/default/banks/{bank_id}/directives", list_directives);
    routes.post(
        "/v1/default/banks/{bank_id}/directives",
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
    routes.delete(
        "/v1/default/banks/{bank_id}/directives/{directive_id}",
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
struct ModelListQuery {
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
struct GetModelQuery {
    #[serde(default = "full")]
    detail: Detail,
}
#[derive(Deserialize)]
struct SearchQuery {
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
fn trigger_response(trigger: Option<Value>) -> Value {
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
struct ModelResponse {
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
struct ModelPage {
    items: Vec<ModelResponse>,
    total: i64,
    limit: i64,
    offset: i64,
}

fn deleted(ok: bool, what: &str) -> ApiResult<Json<Value>> {
    if !ok {
        return Err(missing(what));
    }
    Ok(Json(json!({"status":"deleted"})))
}

async fn list_models(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<ModelListQuery>,
) -> ApiResult<Json<ModelPage>> {
    path.require_named_bank()?;
    let (page, limit) = paging(query.offset, query.limit)?;
    let tags = query.tags_match.filter(query.tags);
    let (items, total) = state
        .store
        .list_model_details(
            &state.schema()?,
            &path.bank,
            &tags,
            page,
            query.detail.projection(),
            query.detail != Detail::Basic,
            query.exclude_pages || query.exclude_knowledge_pages,
        )
        .await?;
    Ok(Json(ModelPage {
        items: items.into_iter().map(model_response).collect(),
        total,
        limit,
        offset: query.offset,
    }))
}
async fn get_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<GetModelQuery>,
) -> ApiResult<Json<ModelResponse>> {
    let id = path.name("mental_model_id")?;
    let model = state
        .store
        .read_model_details(
            &state.schema()?,
            &path.bank,
            &TagFilter::default(),
            &[id],
            query.detail.projection(),
            query.detail == Detail::Full,
        )
        .await?
        .pop()
        .ok_or_else(|| missing(&format!("Mental model '{id}' not found")))?;
    Ok(Json(model_response(model)))
}
#[derive(Deserialize)]
struct CreateModelBody {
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
async fn create_model(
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
        .create_mental_model(&path.bank, request, &TagFilter::default(), &path.ctx)
        .await?;
    Ok(Json(
        json!({"mental_model_id":result.model.id,"operation_id":result.operation_id}),
    ))
}
#[derive(Deserialize, Default)]
struct UpdateModelBody {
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
async fn update_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<UpdateModelBody>,
) -> ApiResult<Json<ModelResponse>> {
    let id = path.name("mental_model_id")?;
    let model = state
        .engine
        .update_mental_model(
            &path.bank,
            id,
            &body.patch()?,
            &TagFilter::default(),
            &path.ctx,
        )
        .await?
        .ok_or_else(|| missing(&format!("Mental model '{id}' not found")))?;
    Ok(Json(mutation_response(model)))
}
async fn delete_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    let id = path.name("mental_model_id")?;
    deleted(
        state
            .engine
            .delete_mental_model(&path.bank, id, &TagFilter::default(), &path.ctx)
            .await?,
        "Mental model not found",
    )
}
async fn clear_model(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<ModelResponse>> {
    let id = path.name("mental_model_id")?;
    let model = state
        .engine
        .clear_mental_model(&path.bank, id, &TagFilter::default(), &path.ctx)
        .await?
        .ok_or_else(|| missing(&format!("Mental model '{id}' not found")))?;
    Ok(Json(mutation_response(model)))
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
        .model_history_all(&state.schema()?, &path.bank, id, &TagFilter::default())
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
struct RefreshBody {
    mode: Option<ManualMode>,
}
async fn refresh_model(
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
        .submit_mental_model_refresh(&path.bank, id, mode, &TagFilter::default(), &path.ctx)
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
        .dry_run_mental_model_refresh(&path.bank, id, None, &TagFilter::default(), &path.ctx)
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
async fn query_search(
    state: &AppState,
    path: &BankPath,
    query: SearchQuery,
    pages_only: bool,
) -> ApiResult<Json<Value>> {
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
    let tags = query.tags.combined()?;
    let hits = if pages_only {
        state
            .engine
            .search_pages(&path.bank, &query.q, limit, &tags, &path.ctx)
            .await?
    } else {
        state
            .engine
            .search_mental_models(&path.bank, &query.q, limit, &tags, &path.ctx)
            .await?
    };
    let total = hits.len();
    let results = hits
        .into_iter()
        .map(|hit| {
            let mut result = json!(hit);
            result["updated_at"] = json!(isoformat_utc(hit.updated_at));
            if !pages_only && let Some(fields) = result.as_object_mut() {
                fields.remove("mental_model_id");
            }
            result
        })
        .collect::<Vec<_>>();
    Ok(Json(json!({"results":results,"total":total})))
}
async fn search_models(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<SearchQuery>,
) -> ApiResult<Json<Value>> {
    query_search(&state, &path, query, false).await
}
async fn search_pages(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<SearchQuery>,
) -> ApiResult<Json<Value>> {
    query_search(&state, &path, query, true).await
}

#[derive(Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum TreeDetail {
    Basic,
    #[default]
    Metadata,
}
#[derive(Deserialize)]
struct TreeQuery {
    #[serde(default)]
    detail: TreeDetail,
    #[serde(flatten)]
    tags: TagQuery,
}
fn node_response(node: &KnowledgePage, model: Option<&ModelRead>) -> Value {
    json!({"id":node.id,"kind":node.kind,"name":node.name,"parent_id":node.parent_id,"mental_model_id":node.mental_model_id,"managed":node.managed,"description":model.and_then(|m|m.source_query.as_deref()),"tags":model.map_or(&[][..],|m|m.tags.as_slice()),"timestamp":isoformat_utc(model.map_or(node.updated_at,|m|m.last_refreshed_at)),"is_stale":model.and_then(|m|m.is_stale),"last_refresh_failed_at":model.and_then(|m|m.last_refresh_failed_at).map(isoformat_utc),"trigger":trigger_response(model.and_then(|m|m.trigger.clone())),"children":[]})
}
fn nested_children(
    by_parent: &mut HashMap<String, Vec<KnowledgePage>>,
    nodes: Vec<KnowledgePage>,
    models: &HashMap<String, ModelRead>,
    depth: usize,
) -> ApiResult<Vec<Value>> {
    if nodes.is_empty() {
        return Ok(Vec::new());
    }
    if depth > 128 {
        return Err(Error::BadRequest("Page tree exceeds maximum nesting depth".into()).into());
    }
    nodes
        .into_iter()
        .map(|node| {
            let mut value = node_response(
                &node,
                node.mental_model_id.as_ref().and_then(|id| models.get(id)),
            );
            let children = by_parent.remove(&node.id).unwrap_or_default();
            value["children"] =
                Value::Array(nested_children(by_parent, children, models, depth + 1)?);
            Ok(value)
        })
        .collect()
}
fn nested_nodes(
    nodes: Vec<KnowledgePage>,
    models: &HashMap<String, ModelRead>,
) -> ApiResult<Vec<Value>> {
    let mut by_parent = HashMap::<String, Vec<KnowledgePage>>::new();
    let mut roots = Vec::new();
    let ids: std::collections::HashSet<_> = nodes.iter().map(|node| node.id.clone()).collect();
    for node in nodes {
        if let Some(parent) = node.parent_id.as_ref().filter(|id| ids.contains(*id)) {
            by_parent.entry(parent.clone()).or_default().push(node);
        } else {
            roots.push(node);
        }
    }
    nested_children(&mut by_parent, roots, models, 0)
}
async fn page_tree(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<TreeQuery>,
) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    let scope = TagFilter::default();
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
    let models = rows.into_iter().map(|m| (m.id.clone(), m)).collect();
    let roots = nested_nodes(tree.into_iter().map(|n| n.node).collect(), &models)?;
    Ok(Json(json!({"roots":roots})))
}
#[derive(Deserialize)]
struct CreateFolderBody {
    name: String,
    parent_id: Option<String>,
}
async fn create_folder(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<CreateFolderBody>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let node = state
        .engine
        .create_page_folder(
            &path.bank,
            CreateFolder {
                name: body.name,
                parent_id: body.parent_id,
                managed: false,
            },
            &TagFilter::default(),
            &path.ctx,
        )
        .await?;
    Ok((StatusCode::CREATED, Json(node_response(&node, None))))
}
#[derive(Deserialize)]
struct CreatePageBody {
    name: String,
    source_query: String,
    parent_id: Option<String>,
    tags: Option<Vec<String>>,
    max_tokens: Option<i32>,
    trigger: Option<JsonObject>,
}
async fn create_page(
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
        .create_page(&path.bank, request, &TagFilter::default(), &path.ctx)
        .await?;
    Ok((
        StatusCode::CREATED,
        Json(
            json!({"page_id":page.node.id,"mental_model_id":page.model.id,"operation_id":page.operation_id}),
        ),
    ))
}
async fn get_page(State(state): State<Arc<AppState>>, path: BankPath) -> ApiResult<Json<Value>> {
    let id = path.name("page_id")?;
    let page = state
        .engine
        .get_page(&path.bank, id, &TagFilter::default(), &path.ctx)
        .await?
        .ok_or_else(|| missing(&format!("Page '{id}' not found")))?;
    let mut model = page.model;
    model.id = page.node.id;
    model.name = page.node.name;
    let (kind, tags) = page_type(model.tags.as_deref().unwrap_or_default());
    let markdown = render_page_markdown(&model, true);
    Ok(Json(
        json!({"id":model.id,"name":model.name,"type":kind,"tags":tags,"description":model.source_query,"timestamp":isoformat_utc(model.last_refreshed_at),"body":model.content,"markdown":markdown}),
    ))
}
async fn export_pages(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<hs_engine::mental_models::PageBundle>> {
    path.require_named_bank()?;
    Ok(Json(
        state
            .engine
            .export_pages(&path.bank, &TagFilter::default(), &path.ctx)
            .await?,
    ))
}
fn deserialize_parent<'de, D: Deserializer<'de>>(d: D) -> Result<PageParent, D::Error> {
    Option::<String>::deserialize(d)
        .map(|parent| parent.map_or(PageParent::Root, PageParent::Folder))
}
#[derive(Deserialize)]
struct NodePatchBody {
    #[serde(default, deserialize_with = "deserialize_parent")]
    parent_id: PageParent,
    #[serde(flatten)]
    model: UpdateModelBody,
}
async fn update_node(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<NodePatchBody>,
) -> ApiResult<Json<Value>> {
    let id = path.name("node_id")?;
    let changes = PageNodePatch {
        parent: body.parent_id,
        model: body.model.patch()?,
    };
    let scope = TagFilter::default();
    let node = state
        .engine
        .update_page_node(&path.bank, id, &changes, &scope, &path.ctx)
        .await?
        .ok_or_else(|| missing(&format!("Page node '{id}' not found")))?;
    let model = if let Some(id) = node.mental_model_id.as_deref() {
        state
            .store
            .read_model_details(
                &state.schema()?,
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
    Ok(Json(node_response(&node, model.as_ref())))
}
async fn delete_node(State(state): State<Arc<AppState>>, path: BankPath) -> ApiResult<Json<Value>> {
    deleted(
        state
            .engine
            .delete_page_node(
                &path.bank,
                path.name("node_id")?,
                &TagFilter::default(),
                &path.ctx,
            )
            .await?,
        "Page node not found",
    )
}

#[derive(Deserialize)]
struct DirectiveQuery {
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
async fn list_directives(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<DirectiveQuery>,
) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    let (page, limit) = paging(query.offset, query.limit)?;
    let filter = query.tags_match.filter(query.tags);
    let (items, total) = state
        .store
        .list_directive_details(
            &state.schema()?,
            &path.bank,
            query.active_only,
            &filter,
            page,
        )
        .await?;
    Ok(Json(
        json!({"items":items.into_iter().map(directive_response).collect::<Vec<_>>(),"total":total,"limit":limit,"offset":query.offset}),
    ))
}
async fn create_directive(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<CreateDirective>,
) -> ApiResult<Json<Value>> {
    Ok(Json(directive_response(
        state
            .engine
            .create_directive(&path.bank, body, &TagFilter::default(), &path.ctx)
            .await?,
    )))
}
async fn get_directive(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    let directive = state
        .engine
        .get_directive(
            &path.bank,
            directive_id(&path)?,
            &TagFilter::default(),
            &path.ctx,
        )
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
            &TagFilter::default(),
            &path.ctx,
        )
        .await?
        .ok_or_else(|| missing("Directive not found"))?;
    Ok(Json(directive_response(directive)))
}
async fn delete_directive(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    deleted(
        state
            .engine
            .delete_directive(
                &path.bank,
                directive_id(&path)?,
                &TagFilter::default(),
                &path.ctx,
            )
            .await?,
        "Directive not found",
    )
}
