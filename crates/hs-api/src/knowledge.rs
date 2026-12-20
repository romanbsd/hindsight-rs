//! Reference knowledge-bank HTTP routes, sharing the engine with MCP.
use crate::{
    ApiError, ApiResult, AppState,
    contract::{AdmissionLane, Routes},
    extract::{ApiJson, ApiQuery, BankPath, PathParams, ResolvedBank},
    http::local,
    operations,
};
use axum::{
    Extension, Json,
    body::Body,
    extract::{FromRequestParts, Multipart, Path, State},
    http::{HeaderValue, StatusCode, header, request::Parts},
    response::{IntoResponse, Response},
};
use hs_core::{Error, RequestContext};
use hs_engine::knowledge::{
    KnowledgeDocumentsQuery, KnowledgeSearch, KnowledgeTextItem, KnowledgeUpload,
};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, sync::Arc};

type Reply = ApiResult<Json<Value>>;
const BASE: &str = "/v1/default/knowledge-banks";
macro_rules! path {
    ($suffix:literal) => {
        concat!("/v1/default/knowledge-banks", $suffix)
    };
}
pub(crate) fn register(routes: &mut Routes) {
    routes.post(BASE, local(create));
    routes.get(BASE, list);
    routes.get(path!("/{bank_id}"), get);
    routes.delete(path!("/{bank_id}"), local(delete));
    routes.get(path!("/{bank_id}/config"), local(get_config));
    routes.patch(path!("/{bank_id}/config"), local(update_config));
    routes.delete(path!("/{bank_id}/config"), local(reset_config));
    routes.get(path!("/{bank_id}/stats/timeseries"), timeseries);
    routes.post_multipart(
        path!("/{bank_id}/files/ingest"),
        local(ingest_files),
        Some(AdmissionLane::Retain),
    );
    routes.post(path!("/{bank_id}/ingest"), local(ingest_text));
    routes.get(path!("/{bank_id}/documents"), documents);
    routes.get(path!("/{bank_id}/documents/{document_id}/file"), file);
    routes.get(
        path!("/{bank_id}/documents/{document_id}/passages/{index}/media"),
        media,
    );
    routes.get(path!("/{bank_id}/documents/{document_id}"), document);
    routes.delete(
        path!("/{bank_id}/documents/{document_id}"),
        local(delete_document),
    );
    routes.get(path!("/{bank_id}/operations"), list_operations);
    routes.get(path!("/{bank_id}/operations/{operation_id}"), get_operation);
    routes.delete(
        path!("/{bank_id}/operations/{operation_id}"),
        local(cancel_operation),
    );
    routes.post(
        path!("/{bank_id}/operations/{operation_id}/retry"),
        local(retry_operation),
    );
    routes.delete(
        path!("/{bank_id}/operations/{operation_id}/delete"),
        local(delete_operation),
    );
    routes.get(path!("/{bank_id}/tags"), tags);
    routes.post(path!("/{bank_id}/search"), local(search));
}

struct KnowledgePath(BankPath);
impl FromRequestParts<Arc<AppState>> for KnowledgePath {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut Parts, state: &Arc<AppState>) -> ApiResult<Self> {
        let Path(mut params) = Path::<BTreeMap<String, String>>::from_request_parts(parts, state)
            .await
            .map_err(|e| Error::BadRequest(e.to_string()))?;
        let bank = params
            .remove("bank_id")
            .ok_or_else(|| Error::BadRequest("Bank ID is required".into()))?;
        if bank.contains('\0') {
            return Err(Error::BadRequest("Invalid bank ID".into()).into());
        }
        let ctx = parts
            .extensions
            .get::<RequestContext>()
            .cloned()
            .unwrap_or_default();
        let operation =
            crate::extract::operation(parts).map_or("knowledge_bank", |op| op.policy.name);
        let operation = match operation {
            "ingest_knowledge_files" | "ingest_knowledge_texts" => "ingest_knowledge_bank",
            "list_knowledge_documents" => "list_knowledge_bank_documents",
            "get_knowledge_document"
            | "get_knowledge_document_file"
            | "get_knowledge_passage_media" => "get_knowledge_bank_document",
            "delete_knowledge_document" => "delete_knowledge_bank_document",
            other => other,
        };
        let write = !matches!(
            parts.method,
            axum::http::Method::GET | axum::http::Method::HEAD
        ) && operation != "search_knowledge_bank";
        let resolved = ResolvedBank::resolve(state, &bank, &ctx).await?;
        let ctx = state
            .engine
            .knowledge_access(&resolved.bank, operation, write, false, &ctx)
            .await?;
        Ok(Self(resolved.into_path(ctx, PathParams::Http(params))))
    }
}
#[derive(Deserialize)]
struct Create {
    bank_id: String,
}
async fn create(
    State(s): State<Arc<AppState>>,
    Extension(ctx): Extension<RequestContext>,
    ApiJson(body): ApiJson<Create>,
) -> Reply {
    Ok(Json(
        s.engine.create_knowledge_bank(&body.bank_id, &ctx).await?,
    ))
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct PageQuery {
    q: Option<String>,
    limit: Option<i64>,
    offset: Option<i64>,
}
async fn list(
    State(s): State<Arc<AppState>>,
    Extension(ctx): Extension<RequestContext>,
    ApiQuery(q): ApiQuery<PageQuery>,
) -> Reply {
    Ok(Json(
        s.engine
            .list_knowledge_banks(
                q.q.as_deref(),
                q.limit.unwrap_or(100),
                q.offset.unwrap_or(0),
                &ctx,
            )
            .await?,
    ))
}
async fn get(State(s): State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    Ok(Json(
        s.engine.knowledge_bank_statistics(&p.bank, &p.ctx).await?,
    ))
}
async fn delete(State(s): State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    Ok(Json(s.engine.remove_knowledge_bank(&p.bank, &p.ctx).await?))
}
async fn get_config(State(s): State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    Ok(Json(
        s.engine
            .knowledge_bank_configuration(&p.bank, None, &p.ctx)
            .await?,
    ))
}
#[derive(Deserialize)]
struct ConfigUpdate {
    updates: Value,
}
async fn update_config(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    ApiJson(body): ApiJson<ConfigUpdate>,
) -> Reply {
    Ok(Json(
        s.engine
            .knowledge_bank_configuration(&p.bank, Some(body.updates), &p.ctx)
            .await?,
    ))
}
async fn reset_config(State(s): State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    Ok(Json(
        s.engine
            .knowledge_bank_configuration(&p.bank, Some(Value::Null), &p.ctx)
            .await?,
    ))
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct PeriodQuery {
    period: Option<String>,
    media_type: Option<String>,
}
async fn timeseries(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    ApiQuery(q): ApiQuery<PeriodQuery>,
) -> Reply {
    Ok(Json(
        s.engine
            .knowledge_stats_timeseries(
                &p.bank,
                q.period.as_deref().unwrap_or("7d"),
                q.media_type.as_deref(),
                &p.ctx,
            )
            .await?,
    ))
}
#[derive(Deserialize)]
struct TextBody {
    items: Vec<KnowledgeTextItem>,
    #[serde(rename = "async", default)]
    asynchronous: bool,
}
async fn ingest_text(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    ApiJson(body): ApiJson<TextBody>,
) -> ApiResult<Response> {
    let result = s
        .engine
        .ingest_knowledge(
            &p.bank,
            body.items.into_iter().map(Into::into).collect(),
            body.asynchronous,
            &p.ctx,
        )
        .await?;
    Ok((
        if body.asynchronous {
            StatusCode::ACCEPTED
        } else {
            StatusCode::OK
        },
        Json(result),
    )
        .into_response())
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct FileOptions {
    document_id: Option<String>,
    tags: Vec<String>,
    strategy: Option<String>,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct FileRequest {
    files: Vec<FileOptions>,
}
fn upload_error(e: impl std::fmt::Display) -> ApiError {
    Error::BadRequest(format!("Invalid multipart upload: {e}")).into()
}
async fn ingest_files(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    mut form: Multipart,
) -> ApiResult<Response> {
    let limit = usize::try_from(s.config.kb_max_file_mb)
        .ok()
        .and_then(|n| n.checked_mul(1024 * 1024))
        .ok_or_else(|| Error::BadRequest("Invalid knowledge upload size".into()))?;
    let mut total = 0usize;
    let mut files = Vec::new();
    let mut options = None;
    while let Some(mut field) = form.next_field().await.map_err(upload_error)? {
        match field.name() {
            Some("files") => {
                if files.len() == 100 {
                    return Err(Error::BadRequest("Too many knowledge files".into()).into());
                }
                let filename = field
                    .file_name()
                    .ok_or_else(|| upload_error("Missing filename"))?
                    .to_owned();
                let content_type = field
                    .content_type()
                    .unwrap_or("application/octet-stream")
                    .to_owned();
                let bytes = crate::files::read_bounded_field(
                    &mut field,
                    &p.ctx,
                    limit.min(512 * 1024 * 1024usize - total),
                    "Knowledge upload exceeds byte limit",
                    upload_error,
                )
                .await?;
                total += bytes.len();
                files.push(KnowledgeUpload {
                    filename: Some(filename),
                    content_type,
                    bytes,
                    document_id: None,
                    tags: Vec::new(),
                    strategy: None,
                });
            }
            Some("request") => {
                if options.is_some() {
                    return Err(upload_error("Duplicate request field"));
                }
                let bytes = crate::files::read_bounded_field(
                    &mut field,
                    &p.ctx,
                    1024 * 1024,
                    "Knowledge metadata exceeds 1 MiB",
                    upload_error,
                )
                .await?;
                options =
                    Some(serde_json::from_slice::<FileRequest>(&bytes).map_err(upload_error)?);
            }
            _ => {}
        }
    }
    let options = options.unwrap_or_default();
    if !options.files.is_empty() && files.len() != options.files.len() {
        return Err(upload_error(
            "The number of file options must match the uploaded files",
        ));
    }
    for (file, opt) in files.iter_mut().zip(options.files) {
        file.document_id = opt.document_id;
        file.tags = opt.tags;
        file.strategy = opt.strategy;
    }
    let result = s
        .engine
        .ingest_knowledge(&p.bank, files, true, &p.ctx)
        .await?;
    Ok((StatusCode::ACCEPTED, Json(result)).into_response())
}
async fn documents(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    ApiQuery(query): ApiQuery<KnowledgeDocumentsQuery>,
) -> Reply {
    Ok(Json(
        s.engine
            .list_knowledge_documents(&p.bank, query, &p.ctx)
            .await?,
    ))
}
async fn document(State(s): State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    Ok(Json(
        s.engine
            .get_knowledge_document(&p.bank, p.name("document_id")?, &p.ctx)
            .await?,
    ))
}
async fn delete_document(State(s): State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    Ok(Json(
        s.engine
            .remove_knowledge_document(&p.bank, p.name("document_id")?, &p.ctx)
            .await?,
    ))
}
async fn binary(s: &AppState, p: &BankPath, index: Option<i32>) -> ApiResult<Response> {
    let (name, mime, data) = s
        .engine
        .knowledge_file(&p.bank, p.name("document_id")?, index, &p.ctx)
        .await?;
    let mut response = Response::new(Body::from(data));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_str(&mime)
            .unwrap_or(HeaderValue::from_static("application/octet-stream")),
    );
    if index.is_some() {
        response.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("private, max-age=3600"),
        );
    } else if let Ok(header) = HeaderValue::from_str(&format!(
        "attachment; filename*=UTF-8''{}",
        hs_store::file_key_segment(&name)
    )) {
        response
            .headers_mut()
            .insert(header::CONTENT_DISPOSITION, header);
    }
    Ok(response)
}
async fn file(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
) -> ApiResult<Response> {
    binary(&s, &p, None).await
}
async fn media(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
) -> ApiResult<Response> {
    let index = p
        .name("index")?
        .parse()
        .map_err(|_| Error::BadRequest("Invalid passage index".into()))?;
    binary(&s, &p, Some(index)).await
}
fn whole(p: &BankPath) -> ApiResult<()> {
    if !p.ctx.tag_scope.is_empty() || p.ctx.write_tag_scope.is_some() {
        return Err(Error::Forbidden(
            "Knowledge bank-wide operation requires unrestricted access".into(),
        )
        .into());
    }
    Ok(())
}
async fn list_operations(
    state: State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    query: ApiQuery<operations::OperationsQuery>,
) -> ApiResult<Response> {
    whole(&p)?;
    operations::list_operations_with(state, p, query, |v| Ok(Json(v).into_response())).await
}
async fn get_operation(
    state: State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    query: ApiQuery<operations::OperationQuery>,
) -> ApiResult<Response> {
    whole(&p)?;
    operations::get_operation_with(state, p, query, |v| match v {
        Ok(detail) => Ok(Json(detail).into_response()),
        Err(_) => Err(Error::NotFound("Operation not found".into()).into()),
    })
    .await
}
async fn cancel_operation(state: State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    whole(&p)?;
    operations::cancel_operation(state, p).await
}
async fn retry_operation(state: State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    whole(&p)?;
    operations::retry_operation(state, p).await
}
async fn delete_operation(state: State<Arc<AppState>>, KnowledgePath(p): KnowledgePath) -> Reply {
    whole(&p)?;
    operations::delete_operation(state, p).await
}
async fn tags(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    ApiQuery(q): ApiQuery<PageQuery>,
) -> Reply {
    Ok(Json(
        s.engine
            .list_knowledge_tags(
                &p.bank,
                q.q.as_deref(),
                q.limit.unwrap_or(100),
                q.offset.unwrap_or(0),
                &p.ctx,
            )
            .await?,
    ))
}
async fn search(
    State(s): State<Arc<AppState>>,
    KnowledgePath(p): KnowledgePath,
    ApiJson(q): ApiJson<KnowledgeSearch>,
) -> Reply {
    Ok(Json(s.engine.search_knowledge(&p.bank, q, &p.ctx).await?))
}
