//! D-097: use the production text extraction path without writes.
use crate::{
    ApiResult, AppState,
    contract::{AdmissionLane, Routes},
    extract::{ApiJson, BankPath},
};
use axum::{Json, extract::State};
use hs_core::Error;
use hs_engine::retain::DryRunExtractRequest;
use serde_json::{Value, json};
use std::sync::Arc;

pub(crate) fn register(routes: &mut Routes) {
    routes.post_admitted(
        "/v1/default/banks/{bank_id}/memories/dry-run-extract",
        extract,
        AdmissionLane::Retain,
    );
}
async fn extract(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<DryRunExtractRequest>,
) -> ApiResult<Json<Value>> {
    if !state.config.enable_dry_run_extract {
        return Err(Error::NotFound("Dry-run extraction is disabled. Set HINDSIGHT_API_ENABLE_DRY_RUN_EXTRACT=true to re-enable.".into()).into());
    }
    let result = state
        .engine
        .extract_dry_run(&path.bank, input, &path.ctx)
        .await?;
    Ok(Json(
        json!({"facts":result.facts,"chunks":result.chunks,"usage":crate::memory::usage_payload(result.usage)}),
    ))
}
