use axum::{
    Json,
    extract::{Path, State},
};
use hs_core::{Error, types::TagsMatch};
use hs_store::{DocumentAfter, DocumentBrowse, DocumentOrder, TimeBounds};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

use super::{PageResponse, Payload, page_payload};
use crate::query::{Paging, TagQuery};
use crate::{
    ApiResult, AppState,
    contract::Routes,
    error::missing,
    extract::{ApiJson, ApiQuery, BankPath},
    http::local,
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE};

pub(super) fn register(routes: &mut Routes) {
    routes.endpoint(&crate::contract::endpoints::LIST_DOCUMENTS, list);
    routes.endpoint(&crate::contract::endpoints::GET_DOCUMENT, get);
    routes.endpoint(&crate::contract::endpoints::DELETE_DOCUMENT, local(delete));
    routes.endpoint(&crate::contract::endpoints::UPDATE_DOCUMENT, local(update));
    routes.get(
        "/v1/default/banks/{bank_id}/documents/{document_id}/history",
        history,
    );
    routes.post(
        "/v1/default/banks/{bank_id}/documents/delete",
        local(bulk_delete),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/documents/{document_id}/chunks",
        chunks,
    );
    routes.post(
        "/v1/default/banks/{bank_id}/documents/{document_id}/reprocess",
        local(reprocess),
    );
    routes.get("/v1/default/chunks/{chunk_id}", chunk);
}

#[derive(Deserialize)]
#[serde(default)]
pub(crate) struct DocumentQuery {
    #[serde(flatten)]
    paging: Paging,
    tags: Vec<String>,
    tags_match: TagsMatch,
    tag_groups: Option<String>,
    q: Option<String>,
    time_field: Option<String>,
    start_date: Option<String>,
    end_date: Option<String>,
    cursor: Option<String>,
}
impl Default for DocumentQuery {
    fn default() -> Self {
        Self {
            paging: Paging::default(),
            tags: Vec::new(),
            tags_match: TagsMatch::AnyStrict,
            tag_groups: None,
            q: None,
            time_field: None,
            start_date: None,
            end_date: None,
            cursor: None,
        }
    }
}

pub(crate) async fn list(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<DocumentQuery>,
) -> ApiResult<Json<DocumentPage>> {
    path.require_bank()?;
    let (offset, limit) = q.paging.checked(1000, 0)?;
    let cursor = q
        .cursor
        .as_deref()
        .map(DocumentCursor::decode)
        .transpose()?;
    if cursor.is_some() && offset != 0 {
        return Err(Error::BadRequest("Cannot combine cursor with offset".into()).into());
    }
    let served = cursor.as_ref().map_or(offset, |cursor| cursor.served);
    let is_search = q.q.as_ref().is_some_and(|query| !query.is_empty());
    let page_limit = if is_search {
        limit.min(1000_i64.saturating_sub(served).max(0))
    } else {
        limit
    };
    let tags = TagQuery {
        tags: q.tags,
        tags_match: q.tags_match,
        tag_groups: q.tag_groups,
    }
    .resolved(&s, &path)
    .await?;
    let order = if q.time_field.is_some() || q.start_date.is_some() || q.end_date.is_some() {
        q.time_field
            .as_deref()
            .unwrap_or("updated_at")
            .parse::<DocumentOrder>()?
    } else {
        DocumentOrder::Default
    };
    let bounds = TimeBounds::parse(q.start_date.as_deref(), q.end_date.as_deref())?;
    let prior_total = cursor.as_ref().map(|cursor| cursor.total);
    let prior_estimate = cursor.as_ref().map(|cursor| cursor.total_is_estimate);
    let after = cursor
        .map(|cursor| DocumentAfter::parse(cursor.after, order))
        .transpose()?;
    let filter = DocumentBrowse {
        after,
        prior_total,
        q: q.q,
        tags,
        order,
        bounds,
    };
    let page = s
        .store
        .browse_documents(
            &s.schema(&path.ctx)?,
            &path.bank,
            &filter,
            offset,
            page_limit,
        )
        .await?;
    let total = if is_search {
        page.total.min(1000)
    } else {
        page.total
    };
    let estimate = prior_estimate.unwrap_or(is_search && page.total > 1000);
    let next_cursor = if limit > 0 && i64::try_from(page.items.len()).ok() == Some(limit) {
        page.items
            .last()
            .map(|last| {
                let first = if matches!(order, DocumentOrder::Created) {
                    last.created_at
                } else {
                    last.updated_at
                };
                let mut after = vec![first.isoformat()?];
                if order.is_default() {
                    after.push(last.created_at.isoformat()?);
                }
                after.push(last.id.clone());
                DocumentCursor {
                    served: served.saturating_add(limit),
                    total,
                    total_is_estimate: estimate,
                    after,
                }
                .encode()
            })
            .transpose()?
    } else {
        None
    };
    Ok(Json(DocumentPage {
        items: page.items,
        total,
        limit,
        offset,
        total_is_estimate: estimate,
        next_cursor,
    }))
}

#[derive(serde::Serialize)]
pub(crate) struct DocumentPage {
    items: Vec<hs_store::DocumentListRow>,
    total: i64,
    limit: i64,
    offset: i64,
    total_is_estimate: bool,
    next_cursor: Option<String>,
}

#[derive(serde::Serialize, Deserialize)]
struct DocumentCursor {
    served: i64,
    total: i64,
    #[serde(default)]
    total_is_estimate: bool,
    after: Vec<String>,
}
impl DocumentCursor {
    fn decode(token: &str) -> ApiResult<Self> {
        let error = || {
            Error::BadRequest(
                "Invalid cursor: pass back the next_cursor of the previous page".into(),
            )
        };
        let bytes = URL_SAFE.decode(token).map_err(|_| error())?;
        let cursor: Self = serde_json::from_slice(&bytes).map_err(|_| error())?;
        if cursor.served < 0 || cursor.total < 0 {
            return Err(error().into());
        }
        Ok(cursor)
    }
    fn encode(&self) -> ApiResult<String> {
        serde_json::to_vec(self)
            .map(|bytes| URL_SAFE.encode(bytes))
            .map_err(|error| Error::Other(error.into()).into())
    }
}

pub(crate) async fn get(State(s): State<Arc<AppState>>, path: BankPath) -> Payload {
    let id = path.name("document_id")?;
    let schema = s.schema(&path.ctx)?;
    let (doc, mut counts) = s
        .store
        .document_details_scoped(&schema, &path.bank, id, &path.scope())
        .await?
        .ok_or_else(|| missing("Document not found"))?;
    for kind in ["world", "experience", "observation"] {
        if !counts.contains_key(kind) {
            counts.insert(kind.into(), 0);
        }
    }
    let total: i64 = counts.values().sum();
    let attachments = s
        .store
        .attachments_for_documents(&schema, &path.bank, std::slice::from_ref(&doc.id))
        .await?
        .remove(&doc.id)
        .unwrap_or_default();
    let mut value = json!({"id":doc.id,"bank_id":doc.bank_id,"original_text":doc.original_text,"content_hash":doc.content_hash,
        "created_at":hs_core::time::isoformat_utc(doc.created_at),"updated_at":hs_core::time::isoformat_utc(doc.updated_at),"memory_unit_count":total,"nodes_by_fact_type":counts,
        "tags":doc.tags,"retain_params":doc.retain_params,
        "document_metadata":doc.retain_params.as_ref().and_then(|value|value.get("metadata")),
        "observation_scopes":doc.retain_params.as_ref().and_then(|value|value.get("observation_scopes"))});
    if !attachments.is_empty() {
        value["attachments"] = json!(crate::files::attachment_payloads(&path.bank, attachments));
    }
    Ok(Json(value))
}

pub(crate) async fn delete(State(s): State<Arc<AppState>>, path: BankPath) -> Payload {
    let id = path.name("document_id")?;
    let deleted = s
        .engine
        .delete_document(&path.bank, id, &path.ctx)
        .await?
        .ok_or_else(|| missing("Document not found"))?
        .len();
    Ok(Json(
        json!({"success":true,"document_id":id,"memory_units_deleted":deleted,"message":format!("Document '{id}' and {deleted} associated memory units deleted successfully")}),
    ))
}

pub(crate) async fn update(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(changes): ApiJson<hs_store::DocumentPatch>,
) -> Payload {
    path.require_bank()?;
    let id = path.name("document_id")?;
    if changes.tags.is_none()
        && changes.add_tags.is_none()
        && changes.remove_tags.is_none()
        && changes.observation_scopes.is_none()
        && changes.metadata.is_none()
        && changes.context.is_none()
    {
        return Err(Error::BadRequest("At least one field must be provided".into()).into());
    }
    if !s
        .engine
        .update_document(&path.bank, id, &changes, &path.ctx)
        .await?
    {
        return Err(missing("Document not found"));
    }
    Ok(Json(json!({"success":true})))
}

#[derive(Deserialize)]
struct BulkDeleteRequest {
    #[serde(flatten)]
    selector: hs_store::DocumentSelector,
    #[serde(default)]
    dry_run: bool,
}
async fn bulk_delete(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(body): ApiJson<BulkDeleteRequest>,
) -> Payload {
    path.require_bank()?;
    if body.dry_run {
        let counts = s
            .engine
            .preview_document_delete(&path.bank, &body.selector, &path.ctx)
            .await?;
        Ok(Json(
            json!({"dry_run":true,"counts":counts,"operation_id":null}),
        ))
    } else {
        let id = s
            .engine
            .submit_document_delete(&path.bank, &body.selector, &path.ctx)
            .await?;
        Ok(Json(
            json!({"dry_run":false,"counts":null,"operation_id":id}),
        ))
    }
}

async fn history(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<Paging>,
) -> ApiResult<Json<hs_store::DocumentHistory>> {
    path.require_bank()?;
    let id = path.name("document_id")?;
    let (offset, limit) = q.checked(1000, 1)?;
    let result = s
        .store
        .document_history(
            &s.schema(&path.ctx)?,
            &path.bank,
            id,
            &path.scope(),
            limit,
            offset,
        )
        .await?
        .ok_or_else(|| missing("Document not found"))?;
    Ok(Json(result))
}

fn chunk_payload(chunk: &hs_core::types::Chunk) -> Value {
    json!({"chunk_id":chunk.chunk_id,"document_id":chunk.document_id,"bank_id":chunk.bank_id,
        "chunk_index":chunk.chunk_index,"chunk_text":chunk.chunk_text,"created_at":hs_core::time::isoformat_utc(chunk.created_at)})
}

async fn chunks(
    State(s): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<Paging>,
) -> ApiResult<Json<PageResponse<hs_store::ChunkListRow>>> {
    let id = path.name("document_id")?;
    let (offset, limit) = q.checked(1000, 1)?;
    let schema = s.schema(&path.ctx)?;
    let mut page = s
        .store
        .browse_document_chunks_scoped(&schema, &path.bank, id, offset, limit, &path.scope())
        .await?
        .ok_or_else(|| missing("Document not found"))?;
    if !page.items.is_empty() {
        let ids = page
            .items
            .iter()
            .map(|chunk| chunk.chunk_id.clone())
            .collect::<Vec<_>>();
        let mut attachments = s
            .store
            .attachments_for_chunks(&schema, &path.bank, &ids)
            .await?;
        for chunk in &mut page.items {
            if let Some(rows) = attachments.remove(&chunk.chunk_id) {
                chunk.attachments = crate::files::attachment_payloads(&path.bank, rows);
            }
        }
    }
    Ok(page_payload(page, offset, limit))
}

async fn chunk(
    State(s): State<Arc<AppState>>,
    axum::Extension(mut ctx): axum::Extension<hs_core::RequestContext>,
    Path(id): Path<String>,
) -> Payload {
    if s.engine.validator().is_none() {
        let row = s
            .store
            .browse_chunk(&s.schema(&ctx)?, &id)
            .await?
            .ok_or_else(|| missing("Chunk not found"))?;
        return Ok(Json(chunk_with_attachments(&s, &ctx, &row).await?));
    }
    let (row, tags) = s
        .store
        .browse_chunk_with_tags(&s.schema(&ctx)?, &id)
        .await?
        .ok_or_else(|| missing("Chunk not found"))?;
    if s.engine.validator().is_some() {
        crate::extract::authorize_operation(
            &s,
            &row.bank_id,
            crate::contract::OperationPolicy::new("get_chunk", false),
            false,
            &mut ctx,
            None,
        )
        .await?;
        if !hs_store::tags::TagFilter::matches_groups(&ctx.tag_scope, Some(&tags)) {
            return Err(missing("Chunk not found"));
        }
    }
    Ok(Json(chunk_with_attachments(&s, &ctx, &row).await?))
}

async fn chunk_with_attachments(
    s: &AppState,
    ctx: &hs_core::RequestContext,
    row: &hs_core::types::Chunk,
) -> ApiResult<Value> {
    let mut value = chunk_payload(row);
    let attachments = s
        .store
        .attachments_for_chunks(
            &s.schema(ctx)?,
            &row.bank_id,
            std::slice::from_ref(&row.chunk_id),
        )
        .await?
        .remove(&row.chunk_id)
        .unwrap_or_default();
    if !attachments.is_empty() {
        value["attachments"] = json!(crate::files::attachment_payloads(&row.bank_id, attachments));
    }
    Ok(value)
}

async fn reprocess(State(s): State<Arc<AppState>>, path: BankPath) -> Payload {
    let id = path.name("document_id")?;
    let operation = s
        .engine
        .submit_document_reprocess(&path.bank, id, &path.ctx)
        .await?;
    Ok(Json(
        json!({"success":true,"operation_id":operation,"items_count":1}),
    ))
}
