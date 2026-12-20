//! Bank/document archive and bank-template HTTP operations.
use crate::{
    ApiResult, AppState,
    contract::Routes,
    extract::{ApiQuery, BankPath},
    http::local,
};
use axum::{
    Json,
    body::Bytes,
    extract::{Multipart, State},
    http::StatusCode,
};
use hs_core::Error;
use hs_engine::transfer::{
    BankTemplateManifest, ExportSelection, ImportConflict, ImportMode, MAX_TRANSFER_BYTES,
    TransferScope, TransferScopeOptions,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

pub(crate) fn register(routes: &mut Routes) {
    routes.get(
        "/v1/default/banks/{bank_id}/document-transfer",
        removed_export,
    );
    routes.post(
        "/v1/default/banks/{bank_id}/document-transfer/export",
        local(export_documents),
    );
    routes.post_multipart(
        "/v1/default/banks/{bank_id}/document-transfer",
        local(import_documents),
        None,
    );
    routes.post(
        "/v1/default/banks/{bank_id}/transfer/export",
        local(export_bank),
    );
    routes.post_multipart(
        "/v1/default/banks/{bank_id}/transfer/import",
        local(import_bank),
        None,
    );
    routes.post("/v1/default/banks/{bank_id}/clone", local(clone_bank));
    routes.get("/v1/default/banks/{bank_id}/export", export_template);
    routes.post("/v1/default/banks/{bank_id}/import", local(import_template));
}

async fn removed_export(path: BankPath) -> ApiResult<Json<Value>> {
    Err(Error::Gone(format!("Synchronous document export has been removed. Submit an async export via POST /v1/default/banks/{}/document-transfer/export.",path.bank)).into())
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct DocumentExportQuery {
    document_id: Option<Vec<String>>,
    include_observations: bool,
    include_knowledge_base: bool,
}
type Submitted = ApiResult<(StatusCode, Json<Value>)>;
fn submitted(operation_id: uuid::Uuid) -> (StatusCode, Json<Value>) {
    (
        StatusCode::ACCEPTED,
        Json(json!({"operation_id":operation_id,"status":"pending"})),
    )
}
async fn export_documents(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<DocumentExportQuery>,
) -> Submitted {
    let selection = ExportSelection {
        document_ids: query.document_id,
        scope: None,
        observations: query.include_observations,
        knowledge_base: query.include_knowledge_base,
    };
    let id = state
        .engine
        .submit_transfer_export(&path.bank, selection, &path.ctx)
        .await?;
    Ok(submitted(id))
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct BankExportQuery {
    #[serde(flatten)]
    scope: TransferScopeOptions,
    document_id: Option<Vec<String>>,
}
async fn export_bank(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<BankExportQuery>,
) -> Submitted {
    let selection = ExportSelection {
        document_ids: query.document_id,
        scope: Some(query.scope.into()),
        observations: false,
        knowledge_base: false,
    };
    let id = state
        .engine
        .submit_transfer_export(&path.bank, selection, &path.ctx)
        .await?;
    Ok(submitted(id))
}

fn parse_conflict(value: &str) -> ApiResult<ImportConflict> {
    match value {
        "skip" => Ok(ImportConflict::Skip),
        "replace" => Ok(ImportConflict::Replace),
        "new-id" => Ok(ImportConflict::NewId),
        _ => Err(Error::BadRequest(format!(
            "Invalid document conflict '{value}' (expected skip|replace|new-id)"
        ))
        .into()),
    }
}
async fn read_archive(mut parts: Multipart, path: &BankPath) -> ApiResult<Vec<u8>> {
    let mut result = None;
    while let Some(mut field) = parts
        .next_field()
        .await
        .map_err(|error| Error::BadRequest(error.to_string()))?
    {
        if field.name() != Some("file") || result.is_some() {
            return Err(Error::BadRequest("Expected a single transfer ZIP file".into()).into());
        }
        let data = crate::files::read_bounded_field(
            &mut field,
            &path.ctx,
            MAX_TRANSFER_BYTES,
            "Transfer ZIP exceeds 128 MiB",
            |error| Error::BadRequest(error.to_string()).into(),
        )
        .await?;
        result = Some(data);
    }
    result.ok_or_else(|| {
        crate::error::validation(json!(["body", "file"]), "Field required", "missing")
    })
}
fn skip() -> String {
    "skip".into()
}
#[derive(Deserialize)]
struct DocumentImportQuery {
    #[serde(default = "skip")]
    on_conflict: String,
}
async fn import_documents(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<DocumentImportQuery>,
    parts: Multipart,
) -> Submitted {
    if !state.config.enable_document_import_api {
        return Err(Error::NotFound("Document import API is disabled".into()).into());
    }
    let conflict = parse_conflict(&query.on_conflict)?;
    let bytes = read_archive(parts, &path).await?;
    let id = state
        .engine
        .submit_transfer_import(&path.bank, bytes, ImportMode::Merge(conflict), &path.ctx)
        .await?;
    Ok(submitted(id))
}
fn restore() -> String {
    "restore".into()
}
#[derive(Deserialize)]
struct BankImportQuery {
    #[serde(default = "restore")]
    mode: String,
    #[serde(default = "skip")]
    document_conflict: String,
    target_bank_id: Option<String>,
    include_data: Option<bool>,
    include_bank_config: Option<bool>,
    include_history: Option<bool>,
}
async fn import_bank(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<BankImportQuery>,
    parts: Multipart,
) -> Submitted {
    if !state.config.enable_document_import_api {
        return Err(Error::NotFound("Bank import API is disabled".into()).into());
    }
    let conflict = parse_conflict(&query.document_conflict)?;
    let mode = match query.mode.as_str() {
        "merge" => {
            if query.target_bank_id.is_some()
                || query.include_data.is_some()
                || query.include_bank_config.is_some()
                || query.include_history.is_some()
            {
                return Err(Error::BadRequest(
                    "Target bank and scope options are only valid in restore mode".into(),
                )
                .into());
            }
            ImportMode::Merge(conflict)
        }
        "restore" => {
            let defaults = TransferScope::default();
            ImportMode::Restore {
                target: query.target_bank_id,
                scope: TransferScope {
                    data: query.include_data.unwrap_or(defaults.data),
                    bank_config: query.include_bank_config.unwrap_or(defaults.bank_config),
                    history: query.include_history.unwrap_or(defaults.history),
                },
            }
        }
        _ => {
            return Err(
                Error::BadRequest("Invalid transfer mode (expected restore|merge)".into()).into(),
            );
        }
    };
    let bytes = read_archive(parts, &path).await?;
    let id = state
        .engine
        .submit_transfer_import(&path.bank, bytes, mode, &path.ctx)
        .await?;
    Ok(submitted(id))
}
#[derive(Deserialize)]
struct CloneQuery {
    target_bank_id: String,
    #[serde(flatten)]
    scope: TransferScopeOptions,
}
async fn clone_bank(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<CloneQuery>,
) -> Submitted {
    let id = state
        .engine
        .submit_transfer_clone(
            &path.bank,
            &query.target_bank_id,
            query.scope.into(),
            &path.ctx,
        )
        .await?;
    Ok(submitted(id))
}
async fn export_template(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<BankTemplateManifest>> {
    Ok(Json(
        state
            .engine
            .export_bank_template(&path.bank, &path.ctx)
            .await?,
    ))
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct TemplateQuery {
    dry_run: bool,
}
async fn import_template(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<TemplateQuery>,
    body: Bytes,
) -> ApiResult<Json<hs_engine::transfer::TemplateImportResult>> {
    let manifest = serde_json::from_slice::<BankTemplateManifest>(&body).map_err(|error| {
        Error::BadRequest(format!("Template schema validation failed: {error}"))
    })?;
    Ok(Json(
        state
            .engine
            .import_bank_template(&path.bank, manifest, query.dry_run, &path.ctx)
            .await?,
    ))
}
