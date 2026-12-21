//! HTTP retain, retrieval, and bank browsing endpoints.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use axum::{Json, extract::State};
use hs_core::{
    Error,
    types::{FactType, TagsMatch},
};
use hs_engine::{
    recall::RecallRequest,
    reflect::ReflectRequest,
    retain::{RetainItem, RetainOptions},
};
use hs_store::{BrowsePage, MemoryBrowse, MemoryTimeField, TimeBounds, tags::TagFilter};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::{
    ApiResult, AppState,
    contract::Routes,
    error::{missing, validation},
    extract::{ApiJson, ApiQuery, BankPath},
    http::local,
    query::{Paging, TagQuery},
};

pub(crate) mod documents;
mod graph_view;
pub(crate) mod wire;
use wire::{HttpRecall, HttpReflect};

pub(crate) fn register(routes: &mut Routes) {
    routes.endpoint(&crate::contract::endpoints::RETAIN, local(retain));
    routes.endpoint(&crate::contract::endpoints::CLEAR_MEMORIES, clear);
    routes.endpoint(&crate::contract::endpoints::RECALL, recall);
    routes.endpoint(&crate::contract::endpoints::REFLECT, local(reflect));
    routes.endpoint(&crate::contract::endpoints::LIST_MEMORIES, list_memories);
    routes.post("/v1/default/banks/{bank_id}/memories/get", get_memories);
    routes.endpoint(&crate::contract::endpoints::GET_MEMORY, get_memory);
    routes.endpoint(
        &crate::contract::endpoints::UPDATE_MEMORY,
        local(update_memory),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/memories/{memory_id}/history",
        history,
    );
    routes.get("/v1/default/banks/{bank_id}/graph", graph);
    routes.get("/v1/default/banks/{bank_id}/entities", entities);
    routes.get("/v1/default/banks/{bank_id}/entities/graph", entity_graph);
    routes.get("/v1/default/banks/{bank_id}/entities/{entity_id}", entity);
    routes.post(
        "/v1/default/banks/{bank_id}/entities/{entity_id}/regenerate",
        regenerate,
    );
    routes.endpoint(&crate::contract::endpoints::LIST_TAGS, tags);
    documents::register(routes);
}

type Payload = ApiResult<Json<Value>>;

#[derive(Deserialize)]
struct RetainRequest {
    items: Vec<RetainItem>,
    #[serde(default, rename = "async")]
    asynchronous: bool,
    document_tags: Option<Vec<String>>,
    operation_id: Option<String>,
}

async fn retain(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<RetainRequest>,
) -> Payload {
    let items_count = body.items.len();
    let operation = if body.asynchronous {
        body.operation_id.as_deref().map(memory_id).transpose()?
    } else {
        None
    };
    let opts = RetainOptions {
        document_tags: body.document_tags,
        operation_id: operation,
    };
    if body.asynchronous {
        let (operation_id, accepted) = if items_count == 0 {
            if operation.is_some() {
                return Err(Error::BadRequest(
                    "operation_id requires at least one retain item".into(),
                )
                .into());
            }
            (None, Some(0))
        } else {
            let (id, count) = s
                .engine
                .submit_batch_retain_receipt(&path.bank, body.items, opts, &path.ctx)
                .await?;
            (Some(id), count)
        };
        let result_count = accepted.unwrap_or(
            u64::try_from(items_count)
                .map_err(|_| Error::BadRequest("Too many retain items".into()))?,
        );
        Ok(Json(
            json!({"success":true,"bank_id":path.bank,"items_count":result_count,"async":true,"operation_id":operation_id,"operation_ids":null,"usage":null}),
        ))
    } else {
        let outcome = s
            .engine
            .retain_batch(&path.bank, body.items, opts, &path.ctx)
            .await?;
        Ok(Json(
            json!({"success":true,"bank_id":path.bank,"items_count":items_count,"async":false,"operation_id":null,"operation_ids":null,"usage":usage_payload(outcome.usage)}),
        ))
    }
}

pub(crate) fn usage_payload(usage: hs_core::types::TokenUsage) -> Value {
    json!({"input_tokens":usage.input_tokens,"output_tokens":usage.output_tokens,"total_tokens":usage.total_tokens,"cached_tokens":usage.cached_tokens.unwrap_or_default(),"thoughts_tokens":usage.thoughts_tokens.unwrap_or_default()})
}

async fn recall(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<RecallRequest>,
) -> ApiResult<Json<HttpRecall>> {
    path.require_bank()?;
    Ok(Json(HttpRecall(
        s.engine.recall(&path.bank, body, &path.ctx).await?,
    )))
}
async fn reflect(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<ReflectRequest>,
) -> ApiResult<Json<HttpReflect>> {
    if body.query.trim().is_empty()
        && body
            .context
            .as_deref()
            .is_none_or(|context| context.trim().is_empty())
    {
        return Err(validation(
            json!(["body"]),
            "'query' must not be empty or whitespace-only.",
            "value_error",
        ));
    }
    Ok(Json(HttpReflect(
        s.engine.reflect(&path.bank, body, &path.ctx).await?,
    )))
}

#[derive(Deserialize, Default)]
pub(crate) struct TypeQuery {
    #[serde(rename = "type")]
    fact_type: Option<String>,
}
fn fact_type(value: Option<&str>) -> ApiResult<Option<FactType>> {
    value
        .map(|value| match value {
            "world" => Ok(FactType::World),
            "experience" => Ok(FactType::Experience),
            "observation" => Ok(FactType::Observation),
            _ => Err(Error::BadRequest(format!("Invalid fact type: {value}")).into()),
        })
        .transpose()
}

fn memory_id(value: &str) -> ApiResult<Uuid> {
    Uuid::parse_str(value).map_err(|_| {
        Error::BadRequest(format!("Invalid memory_id: '{value}' is not a valid UUID")).into()
    })
}

pub(crate) async fn clear(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<TypeQuery>,
) -> Payload {
    let fact = fact_type(q.fact_type.as_deref())?;
    let config = s.resolver.resolve(&path.bank, &path.ctx).await?;
    let (deleted, _) = s
        .store
        .clear_bank_memories_configured(
            &s.schema(&path.ctx)?,
            &path.bank,
            fact,
            config.enable_auto_consolidation,
        )
        .await?;
    let scope = q
        .fact_type
        .as_ref()
        .map_or_else(String::new, |kind| format!(" of type '{kind}'"));
    Ok(Json(
        json!({"success":true,"message":format!("Cleared {deleted} memory unit(s){scope} from bank '{}'",path.bank),"deleted_count":deleted}),
    ))
}

#[derive(Serialize)]
pub(crate) struct PageResponse<T> {
    items: Vec<T>,
    total: i64,
    limit: i64,
    offset: i64,
}

fn page_payload<T>(page: BrowsePage<T>, offset: i64, limit: i64) -> Json<PageResponse<T>> {
    Json(PageResponse {
        items: page.items,
        total: page.total,
        limit,
        offset,
    })
}
fn iso_fields(value: &mut Value, fields: &[&str]) {
    for field in fields {
        if let Some(date) = value.get_mut(*field)
            && let Some(timestamp) = date
                .as_str()
                .and_then(|text| text.parse::<jiff::Timestamp>().ok())
        {
            *date = json!(hs_core::time::isoformat_utc(timestamp));
        }
    }
}

fn memory_dates(value: &mut Value) {
    iso_fields(
        value,
        &[
            "date",
            "mentioned_at",
            "occurred_start",
            "occurred_end",
            "created_at",
            "updated_at",
            "consolidated_at",
            "consolidation_failed_at",
            "edited_at",
            "invalidated_at",
        ],
    );
}
fn detail_item(mut item: Value) -> Value {
    memory_dates(&mut item);
    if let Some(obj) = item.as_object_mut() {
        if let Some(kind) = obj.remove("fact_type") {
            obj.insert("type".into(), kind);
        }
        obj.insert("history".into(), json!([]));
        obj.remove("proof_count");
        obj.remove("created_at");
        obj.remove("updated_at");
    }
    item
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct MemoryQuery {
    #[serde(flatten)]
    paging: Paging,
    #[serde(flatten)]
    tags: TagQuery,
    #[serde(rename = "type")]
    fact_type: Option<String>,
    q: Option<String>,
    consolidation_state: Option<String>,
    state: Option<String>,
    document_id: Option<String>,
    entity_id: Option<String>,
    time_field: Option<String>,
    start_date: Option<String>,
    end_date: Option<String>,
}
pub(crate) async fn list_memories(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<MemoryQuery>,
) -> ApiResult<Json<PageResponse<hs_store::MemoryListRow>>> {
    path.require_bank()?;
    let (offset, limit) = q.paging.checked(1000, 0)?;
    let invalidated = match q.state.as_deref() {
        None | Some("valid") => false,
        Some("invalidated") => true,
        Some(state) => {
            return Err(Error::BadRequest(format!("Invalid memory state: {state}")).into());
        }
    };
    let fact_type = fact_type(q.fact_type.as_deref())?;
    let entity_id = q
        .entity_id
        .as_ref()
        .map(|value| {
            Uuid::parse_str(value).map_err(|_| Error::BadRequest("Invalid entity_id".into()))
        })
        .transpose()?;
    let tags = path.scoped(q.tags.filter()?);
    let time_axis = if q.time_field.is_some() || q.start_date.is_some() || q.end_date.is_some() {
        Some(
            q.time_field
                .as_deref()
                .unwrap_or("created_at")
                .parse::<MemoryTimeField>()?,
        )
    } else {
        None
    };
    let consolidation_state = q
        .consolidation_state
        .as_deref()
        .map(str::parse)
        .transpose()?;
    let time = time_axis
        .map(|axis| {
            TimeBounds::parse(q.start_date.as_deref(), q.end_date.as_deref())
                .map(|bounds| (axis, bounds))
        })
        .transpose()?;
    let filter = MemoryBrowse {
        fact_type,
        q: q.q,
        consolidation_state,
        invalidated,
        document_id: q.document_id,
        entity_id,
        tags,
        time,
        ..Default::default()
    };
    let page = s
        .store
        .browse_memories(&s.schema(&path.ctx)?, &path.bank, &filter, offset, limit)
        .await?;
    Ok(page_payload(page, offset, limit))
}

#[derive(Deserialize)]
struct IdList {
    ids: Vec<String>,
}

async fn lookup(s: &AppState, path: &BankPath, ids: &[Uuid]) -> ApiResult<BTreeMap<Uuid, Value>> {
    path.require_bank()?;
    let schema = s.schema(&path.ctx)?;
    let mut read = s
        .store
        .lookup_memories_scoped(&schema, &path.bank, ids, &path.scope())
        .await?;
    let visible_ids: Vec<_> = read.items.iter().map(|(id, _, _)| *id).collect();
    let mut attachments = if visible_ids.is_empty() {
        BTreeMap::new()
    } else {
        s.store
            .attachments_for_memories(&schema, &path.bank, &visible_ids, &path.ctx.tag_scope)
            .await?
    };
    for source in read.sources.values_mut() {
        iso_fields(source, &["occurred_start", "mentioned_at"]);
    }
    Ok(read
        .items
        .into_iter()
        .map(|(id, sources, item)| {
            let mut item = detail_item(item);
            if let Some(rows) = attachments.remove(&id.to_string()) {
                item["attachments"] = json!(crate::files::attachment_payloads(&path.bank, rows));
            }
            let related = sources
                .iter()
                .filter_map(|id| read.sources.get(id))
                .collect::<Vec<_>>();
            if !related.is_empty() {
                item["source_memories"] = json!(related);
            }
            (id, item)
        })
        .collect())
}

async fn get_memories(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<IdList>,
) -> Payload {
    if body.ids.len() > 100 {
        return Err(validation(
            json!(["body", "ids"]),
            "List should have at most 100 items",
            "too_long",
        ));
    }
    let ids = body
        .ids
        .iter()
        .map(|id| memory_id(id))
        .collect::<ApiResult<Vec<_>>>()?;
    let found = lookup(&s, &path, &ids).await?;
    let mut seen = BTreeSet::new();
    let missing_ids: Vec<_> = ids
        .into_iter()
        .filter(|id| !found.contains_key(id) && seen.insert(*id))
        .collect();
    Ok(Json(json!({"items":found,"missing":missing_ids})))
}
pub(crate) async fn get_memory(State(s): State<Arc<AppState>>, path: BankPath) -> Payload {
    let id = memory_id(path.name("memory_id")?)?;
    let mut result = lookup(&s, &path, &[id]).await?;
    Ok(Json(result.remove(&id).ok_or_else(|| {
        missing(&format!("Memory unit '{id}' not found"))
    })?))
}
pub(crate) async fn update_memory(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(changes): ApiJson<hs_engine::retain::MemoryPatch>,
) -> Payload {
    path.require_bank()?;
    let id = memory_id(path.name("memory_id")?)?;
    s.engine
        .curate_memory(&path.bank, id, &changes, &path.ctx)
        .await?;
    get_memory(State(s), path).await
}

async fn history(State(s): State<Arc<AppState>>, path: BankPath) -> Payload {
    let id = memory_id(path.name("memory_id")?)?;
    path.require_bank()?;
    let read = s
        .store
        .observation_history_details_scoped(&s.schema(&path.ctx)?, &path.bank, id, &path.scope())
        .await?
        .ok_or_else(|| missing("Memory unit not found"))?;
    let mut entries = read.entries;
    let mut cumulative = read
        .current_sources
        .iter()
        .map(Uuid::to_string)
        .collect::<Vec<_>>();
    let sources = read.sources;
    for entry in &mut entries {
        iso_fields(
            entry,
            &[
                "changed_at",
                "previous_occurred_start",
                "previous_occurred_end",
                "previous_mentioned_at",
            ],
        );
        let added: BTreeSet<_> = entry["new_source_memory_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        let facts:Vec<_>=cumulative.iter().map(|id|{
            let source=Uuid::parse_str(id).ok().and_then(|id|sources.get(&id));
            json!({"id":id,"text":source.and_then(|s|s.get("text")),"type":source.and_then(|s|s.get("type")),"context":source.and_then(|s|s.get("context")),"is_new":added.contains(id)})
        }).collect();
        entry["source_facts"] = json!(facts);
        cumulative.retain(|id| !added.contains(id));
    }
    entries.reverse();
    Ok(Json(json!(entries)))
}

#[derive(Deserialize)]
#[serde(default)]
struct GraphQuery {
    #[serde(rename = "type")]
    fact_type: Option<String>,
    limit: i64,
    q: Option<String>,
    tags: Vec<String>,
    tags_match: TagsMatch,
    document_id: Option<String>,
    chunk_id: Option<String>,
}
impl Default for GraphQuery {
    fn default() -> Self {
        Self {
            fact_type: None,
            limit: 1000,
            q: None,
            tags: Vec::new(),
            tags_match: TagsMatch::AllStrict,
            document_id: None,
            chunk_id: None,
        }
    }
}
async fn graph(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<GraphQuery>,
) -> Payload {
    path.require_bank()?;
    let (_, limit) = Paging {
        limit: q.limit,
        offset: 0,
    }
    .checked(5000, 0)?;
    let (page, edges) = s
        .store
        .browse_memory_graph(
            &s.schema(&path.ctx)?,
            &path.bank,
            &MemoryBrowse {
                graph: true,
                fact_type: fact_type(q.fact_type.as_deref())?,
                q: q.q,
                document_id: q.document_id,
                chunk_id: q.chunk_id,
                tags: path.scoped(TagFilter {
                    tags: q.tags,
                    mode: q.tags_match,
                    ..Default::default()
                }),
                ..Default::default()
            },
            limit,
        )
        .await?;
    Ok(Json(graph_view::assemble(page, &edges, limit)))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EntityQuery {
    #[serde(flatten)]
    paging: Paging,
    #[serde(flatten)]
    tags: TagQuery,
}
async fn entities(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<EntityQuery>,
) -> ApiResult<Json<PageResponse<hs_store::EntityListRow>>> {
    path.require_bank()?;
    let (offset, limit) = q.paging.checked(1000, 0)?;
    let page = s
        .store
        .browse_entities(
            &s.schema(&path.ctx)?,
            &path.bank,
            &q.tags.resolved(&s, &path).await?,
            None,
            offset,
            limit,
        )
        .await?;
    Ok(page_payload(page, offset, limit))
}
async fn entity(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<TagQuery>,
) -> ApiResult<Json<EntityDetail>> {
    let id = Uuid::parse_str(path.name("entity_id")?)
        .map_err(|_| Error::BadRequest("Invalid entity_id".into()))?;
    let page = s
        .store
        .browse_entities(
            &s.schema(&path.ctx)?,
            &path.bank,
            &q.resolved(&s, &path).await?,
            Some(id),
            0,
            1,
        )
        .await?;
    let entity = page
        .items
        .into_iter()
        .next()
        .ok_or_else(|| missing("Entity not found"))?;
    Ok(Json(EntityDetail {
        entity,
        observations: [],
    }))
}

#[derive(Serialize)]
struct EntityDetail {
    #[serde(flatten)]
    entity: hs_store::EntityListRow,
    observations: [(); 0],
}

async fn regenerate() -> Payload {
    Err(Error::Gone(
        "This endpoint is deprecated. Entity observations are no longer supported.".into(),
    )
    .into())
}
#[derive(Deserialize)]
#[serde(default)]
struct EntityGraphQuery {
    limit: i64,
    min_count: i64,
    #[serde(flatten)]
    tags: TagQuery,
}
impl Default for EntityGraphQuery {
    fn default() -> Self {
        Self {
            limit: 1000,
            min_count: 1,
            tags: TagQuery::default(),
        }
    }
}
async fn entity_graph(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<EntityGraphQuery>,
) -> Payload {
    path.require_bank()?;
    let (_, limit) = Paging {
        offset: 0,
        limit: q.limit,
    }
    .checked(5000, 0)?;
    let rows = s
        .store
        .browse_entity_graph(
            &s.schema(&path.ctx)?,
            &path.bank,
            &q.tags.resolved(&s, &path).await?,
            q.min_count,
            limit,
        )
        .await?;
    let mut nodes = BTreeMap::new();
    let mut edges = Vec::with_capacity(rows.len());
    for mut row in rows {
        iso_fields(&mut row, &["last_cooccurred"]);
        for (id, name, count) in [
            ("entity_id_1", "name_1", "mention_count_1"),
            ("entity_id_2", "name_2", "mention_count_2"),
        ] {
            let id = row[id]
                .as_str()
                .ok_or_else(|| Error::BadRequest("Invalid stored entity ID".into()))?;
            nodes.entry(id.to_owned()).or_insert_with(||json!({"data":{"id":id,"label":row[name],"mentionCount":row[count],"color":if row[count].as_i64().unwrap_or_default()>1 {"#42a5f5"}else{"#90caf9"}}}));
        }
        edges.push(json!({"data":{"id":format!("{}-{}",row["entity_id_1"].as_str().unwrap_or_default(),row["entity_id_2"].as_str().unwrap_or_default()),"source":row["entity_id_1"],"target":row["entity_id_2"],"linkType":"cooccurrence","weight":row["cooccurrence_count"],"color":"#ffd700","lineStyle":"solid","lastCooccurred":row["last_cooccurred"]}}));
    }
    let nodes: Vec<_> = nodes.into_values().collect();
    Ok(Json(
        json!({"nodes":nodes,"edges":edges,"total_entities":nodes.len(),"total_edges":edges.len(),"limit":limit}),
    ))
}
#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct TagsQuery {
    #[serde(flatten)]
    paging: Paging,
    source: Option<String>,
    q: Option<String>,
}
pub(crate) async fn tags(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<TagsQuery>,
) -> ApiResult<Json<PageResponse<Value>>> {
    path.require_bank()?;
    let (offset, limit) = q.paging.checked(1000, 0)?;
    let mental_models = match q.source.as_deref() {
        None | Some("memories") => false,
        Some("mental_models") => true,
        Some(_) => {
            return Err(validation(
                json!(["query", "source"]),
                "Input should be 'memories' or 'mental_models'",
                "literal_error",
            ));
        }
    };
    let page = s
        .store
        .browse_tags_scoped(
            &s.schema(&path.ctx)?,
            &path.bank,
            mental_models,
            q.q.as_deref(),
            offset,
            limit,
            &path.scope(),
        )
        .await?;
    Ok(page_payload(page, offset, limit))
}
