//! Multipart file ingest and bank-scoped binary download endpoints.
use crate::{
    ApiError, ApiResult, AppState,
    contract::{AdmissionLane, Routes},
    error::missing,
    extract::BankPath,
};
use axum::{
    Extension, Json,
    body::Body,
    extract::{
        Multipart, OriginalUri, Path, State,
        multipart::{Field, MultipartError},
    },
    http::{HeaderName, HeaderValue, header},
    response::{IntoResponse, Response},
};
use hs_core::{Error, RequestContext};
use hs_engine::files::{FileRetainRequest, UploadedFile, file_key_bank};
use serde_json::{Value, json};
use std::sync::Arc;

pub(crate) fn register(routes: &mut Routes, file_limit: usize) {
    routes.post_multipart(
        "/v1/default/banks/{bank_id}/files/retain",
        upload,
        file_limit,
        Some(AdmissionLane::Retain),
    );
    routes.get(
        "/v1/default/banks/{bank_id}/attachments/{attachment_id}",
        attachment,
    );
    routes.get_path(
        "/v1/default/files/download/{key}",
        "/v1/default/files/download/{*key}",
        download,
    );
}

fn upload_error(error: impl std::fmt::Display) -> ApiError {
    Error::BadRequest(format!("Invalid multipart upload: {error}")).into()
}

/// Read a multipart field while enforcing the caller's remaining byte budget.
pub(crate) async fn read_bounded_field(
    field: &mut Field<'_>,
    ctx: &RequestContext,
    remaining: usize,
    too_large: &'static str,
    map_error: impl Fn(MultipartError) -> ApiError,
) -> ApiResult<Vec<u8>> {
    let mut data = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(&map_error)? {
        ctx.check_cancelled()?;
        if chunk.len() > remaining.saturating_sub(data.len()) {
            return Err(Error::BadRequest(too_large.into()).into());
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

async fn upload(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    mut parts: Multipart,
) -> ApiResult<Json<Value>> {
    if !state.config.enable_file_upload_api {
        return Err(missing("File upload API is disabled"));
    }
    let (max_files, max_bytes) = hs_engine::files::file_upload_limits(&state.config)?;
    let mut files = Vec::new();
    let mut request = None;
    let mut received = 0usize;
    while let Some(mut field) = parts.next_field().await.map_err(upload_error)? {
        match field.name() {
            Some("files") => {
                if files.len() >= max_files {
                    return Err(Error::BadRequest("Too many uploaded files".into()).into());
                }
                let filename = field
                    .file_name()
                    .ok_or_else(|| upload_error("Missing filename"))?
                    .to_owned();
                let content_type = field
                    .content_type()
                    .unwrap_or("application/octet-stream")
                    .to_owned();
                let data = read_bounded_field(
                    &mut field,
                    &path.ctx,
                    max_bytes - received,
                    "Total batch size exceeds the configured maximum",
                    upload_error,
                )
                .await?;
                received += data.len();
                files.push(UploadedFile {
                    filename,
                    content_type,
                    data,
                });
            }
            Some("request") => {
                if request.is_some() {
                    return Err(upload_error("Duplicate request field"));
                }
                let data = read_bounded_field(
                    &mut field,
                    &path.ctx,
                    1024 * 1024,
                    "Invalid multipart upload: Request metadata exceeds one MiB",
                    upload_error,
                )
                .await?;
                let value: Value = serde_json::from_slice(&data).map_err(upload_error)?;
                for key in [
                    "context",
                    "metadata",
                    "tags",
                    "document_id",
                    "timestamp",
                    "strategy",
                    "update_mode",
                ] {
                    if value.get(key).is_some_and(|value| !value.is_null()) {
                        return Err(upload_error(format!(
                            "Per-file field {key} must be placed in files_metadata"
                        )));
                    }
                }
                request =
                    Some(serde_json::from_value::<FileRetainRequest>(value).map_err(upload_error)?);
            }
            _ => return Err(upload_error("Unexpected multipart field")),
        }
    }
    let request = request.ok_or_else(|| upload_error("Missing request field"))?;
    let operations = state
        .engine
        .submit_file_retain(&path.bank, files, request, &path.ctx)
        .await?;
    Ok(Json(json!({"operation_ids":operations})))
}

async fn attachment(State(state): State<Arc<AppState>>, path: BankPath) -> ApiResult<Response> {
    let id = path.name("attachment_id")?;
    let Some((attachment, data)) = state
        .engine
        .attachment_download(&path.bank, id, &path.ctx)
        .await?
    else {
        return Err(missing("Attachment not found"));
    };
    let mime = HeaderValue::from_str(&attachment.media_type)
        .map_err(|_| Error::BadRequest("Invalid stored media type".into()))?;
    let mut response = download_response(data);
    response.headers_mut().insert(header::CONTENT_TYPE, mime);
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, max-age=31536000, immutable"),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    Ok(response)
}

async fn download(
    State(state): State<Arc<AppState>>,
    Extension(mut ctx): Extension<RequestContext>,
    OriginalUri(uri): OriginalUri,
    Path(decoded): Path<String>,
) -> ApiResult<Response> {
    if !state.config.enable_document_export_api {
        return Err(missing("Document export API is disabled"));
    }
    let key = uri
        .path()
        .rsplit_once("/files/download/")
        .map(|(_, key)| key)
        .filter(|key| key.starts_with("tenants/"))
        .unwrap_or(&decoded);
    let bank = file_key_bank(state.schema(&ctx)?.as_str(), key)?;
    let segments: Vec<_> = key.split('/').collect();
    if segments.get(4) != Some(&"exports") {
        return Err(missing("File not found"));
    }
    if state
        .store
        .get_bank_identity(&state.schema(&ctx)?, &bank)
        .await?
        .is_none()
    {
        return Err(missing("File not found"));
    }
    state
        .engine
        .authorize_bank(&bank, "download_file", false, false, &mut ctx)
        .await?;
    // Export archives have no per-record scopes at download time.
    if ctx.has_read_scope() {
        return Err(missing("File not found"));
    }
    let data = state
        .engine
        .download_bank_file(&bank, key, None, &ctx)
        .await?
        .ok_or_else(|| missing("File not found"))?;
    let bank_filename = format!("{bank}-bank.zip");
    let filename =
        if segments.last() == Some(&hs_engine::files::key_segment(&bank_filename).as_str()) {
            bank_filename
        } else {
            format!("{bank}-documents.zip")
        };
    let header = content_disposition(&filename);
    let mut response = download_response(data);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/zip"),
    );
    response.headers_mut().insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&header)
            .map_err(|_| Error::BadRequest("Invalid download filename".into()))?,
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    Ok(response)
}

pub(crate) fn download_response(data: hs_engine::files::Download) -> Response {
    let mut response = Body::from_stream(data.chunks).into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(data.size));
    response
}

fn content_disposition(filename: &str) -> String {
    let ascii: String = filename
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let encoded = hs_engine::files::key_segment(filename);
    format!("attachment; filename=\"{ascii}\"; filename*=UTF-8''{encoded}")
}

/// Reference shape shared by document, chunk, and memory reads.
pub(crate) fn attachment_payloads(
    bank: &str,
    attachments: Vec<hs_store::StoredAttachment>,
) -> Vec<Value> {
    let bank = hs_engine::files::key_segment(bank);
    attachments.into_iter().map(|a|json!({"id":a.short_id,"hash":a.attachment_hash,"kind":a.kind,"media_type":a.media_type,"byte_size":a.byte_size,"filename":a.filename,
        "url":format!("/v1/default/banks/{bank}/attachments/{}",a.short_id)})).collect()
}
