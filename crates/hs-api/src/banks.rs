//! Bank metadata, configuration, aliases, and summary statistics.

use axum::{Extension, Json, extract::State, http::StatusCode};
use hs_core::time::isoformat_utc as utc;
use hs_core::{
    Error, RequestContext,
    config::BankConfigView,
    types::{Disposition, JsonObject},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::{
    ApiError, ApiResult, AppState,
    contract::{Routes, reference},
    error::validation,
    extract::{ApiJson, ApiQuery, BankPath},
    http::local,
};

pub(crate) fn register(routes: &mut Routes) {
    routes.endpoint(&crate::contract::endpoints::LIST_BANKS, list_banks);
    routes.endpoint(&crate::contract::endpoints::PUT_BANK, put_bank);
    routes.patch("/v1/default/banks/{bank_id}", patch_bank);
    routes.endpoint(&crate::contract::endpoints::DELETE_BANK, local(delete_bank));
    routes.endpoint(&crate::contract::endpoints::BANK_STATS, stats);
    routes.post("/v1/default/banks/{bank_id}/health/llm", llm_health);
    routes.get(
        "/v1/default/banks/{bank_id}/stats/memories-timeseries",
        timeseries,
    );
    routes.get("/v1/default/banks/{bank_id}/stats/summary", summary);
    routes.get("/v1/default/banks/{bank_id}/profile", retired_profile);
    routes.put("/v1/default/banks/{bank_id}/profile", retired_disposition);
    routes.post("/v1/default/banks/{bank_id}/background", retired_background);
    routes.get("/v1/default/banks/{bank_id}/config", get_config);
    routes.patch("/v1/default/banks/{bank_id}/config", patch_config);
    routes.delete("/v1/default/banks/{bank_id}/config", reset_config);
    routes.get("/v1/default/banks/{bank_id}/aliases", list_aliases);
    routes.post("/v1/default/banks/{bank_id}/aliases", local(create_alias));
    routes.patch(
        "/v1/default/banks/{bank_id}/aliases/{alias}",
        local(set_primary),
    );
    routes.delete(
        "/v1/default/banks/{bank_id}/aliases/{alias}",
        local(delete_alias),
    );
    routes.get("/v1/bank-template-schema", template_schema);
}

#[derive(Deserialize)]
#[serde(default)]
pub(crate) struct BankListQuery {
    q: Option<String>,
    limit: i64,
    offset: i64,
}
impl Default for BankListQuery {
    fn default() -> Self {
        Self {
            q: None,
            limit: 100,
            offset: 0,
        }
    }
}

#[derive(Serialize)]
struct BankListItem {
    bank_id: String,
    name: Option<String>,
    disposition: Disposition,
    mission: String,
    created_at: String,
    updated_at: String,
    fact_count: i64,
    last_document_at: Option<String>,
    last_write_at: Option<String>,
    display_alias: Option<String>,
    matched_aliases: Vec<String>,
}

#[derive(Serialize)]
pub(crate) struct BankListResponse {
    banks: Vec<BankListItem>,
    total: i64,
    limit: i64,
    offset: i64,
}

pub(crate) async fn list_banks(
    State(state): State<Arc<AppState>>,
    Extension(ctx): Extension<RequestContext>,
    ApiQuery(query): ApiQuery<BankListQuery>,
) -> ApiResult<Json<BankListResponse>> {
    let (offset, limit) = crate::query::Paging {
        limit: query.limit,
        offset: query.offset,
    }
    .checked(1000, 0)?;
    let allowed = match state.engine.validator() {
        Some(validator) => validator.bank_list_scope(&ctx).await?,
        None => None,
    };
    let (mut rows, total) = state
        .store
        .list_bank_summaries_scoped(
            &state.schema(&ctx)?,
            offset,
            limit,
            query.q.as_deref(),
            allowed.as_deref(),
        )
        .await?;
    if let Some(validator) = state.engine.validator() {
        let ids = rows
            .iter()
            .map(|row| row.bank.bank_id.clone())
            .collect::<Vec<_>>();
        if let Some(visible) = validator.filter_bank_list(&ctx, &ids).await? {
            let visible: std::collections::HashSet<_> = visible.into_iter().collect();
            rows.retain(|row| visible.contains(&row.bank.bank_id));
        }
    }
    let profiles = state
        .resolver
        .profiles_from_rows(rows.iter().map(|row| &row.bank), &ctx)
        .await?;
    let mut banks = Vec::with_capacity(rows.len());
    for (row, profile) in rows.into_iter().zip(profiles) {
        banks.push(BankListItem {
            bank_id: row.bank.bank_id,
            name: profile.name,
            disposition: profile.disposition,
            mission: profile.mission.unwrap_or_default(),
            created_at: utc(row.bank.created_at),
            updated_at: utc(row.bank.updated_at),
            fact_count: row.fact_count,
            last_document_at: row.last_document_at.map(utc),
            last_write_at: row.last_write_at.map(utc),
            display_alias: row.display_alias,
            matched_aliases: row.matched_aliases,
        });
    }
    Ok(Json(BankListResponse {
        banks,
        total,
        limit,
        offset: query.offset,
    }))
}

/// Legacy fields are translated to the corresponding configuration override.
#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
struct BankUpdate {
    name: Option<String>,
    mission: Option<String>,
    background: Option<String>,
    reflect_mission: Option<String>,
    disposition: Option<DispositionInput>,
    disposition_skepticism: Option<u8>,
    disposition_literalism: Option<u8>,
    disposition_empathy: Option<u8>,
    retain_mission: Option<String>,
    retain_extraction_mode: Option<String>,
    retain_custom_instructions: Option<String>,
    retain_chunk_size: Option<i64>,
    retain_structured_chunk_size: Option<i64>,
    retain_max_attachments_per_chunk: Option<i64>,
    enable_observations: Option<bool>,
    observations_mission: Option<String>,
    enable_text_search: Option<bool>,
    enable_temporal_retrieval: Option<bool>,
    enable_graph_retrieval: Option<bool>,
    enable_reranking: Option<bool>,
}
#[derive(Clone, Copy, Deserialize, Serialize)]
struct DispositionInput {
    skepticism: u8,
    literalism: u8,
    empathy: u8,
}
impl DispositionInput {
    fn validate(self) -> ApiResult<()> {
        for (field, value) in [
            ("skepticism", self.skepticism),
            ("literalism", self.literalism),
            ("empathy", self.empathy),
        ] {
            if !(1..=5).contains(&value) {
                return Err(validation(
                    json!(["body", "disposition", field]),
                    "Input should be between 1 and 5",
                    "value_error",
                ));
            }
        }
        Ok(())
    }
}

impl BankUpdate {
    fn config_updates(&self) -> ApiResult<JsonObject> {
        let fields = serde_json::to_value(self).map_err(|err| Error::Other(err.into()))?;
        if let Some(disposition) = self.disposition {
            disposition.validate()?;
        }
        let mut updates = JsonObject::new();
        if let Value::Object(mut props) = fields {
            for key in [
                "name",
                "mission",
                "background",
                "reflect_mission",
                "disposition",
                "disposition_skepticism",
                "disposition_literalism",
                "disposition_empathy",
            ] {
                props.remove(key);
            }
            updates.extend(props.into_iter().filter(|(_, v)| !v.is_null()));
        }
        let mission = self
            .reflect_mission
            .as_ref()
            .filter(|m| !m.is_empty())
            .or_else(|| self.mission.as_ref().filter(|m| !m.is_empty()))
            .or(self.background.as_ref());
        if let Some(mission) = mission {
            updates.insert("reflect_mission".into(), json!(mission));
        }
        for (key, value) in [
            (
                "disposition_skepticism",
                self.disposition_skepticism
                    .or(self.disposition.map(|d| d.skepticism)),
            ),
            (
                "disposition_literalism",
                self.disposition_literalism
                    .or(self.disposition.map(|d| d.literalism)),
            ),
            (
                "disposition_empathy",
                self.disposition_empathy
                    .or(self.disposition.map(|d| d.empathy)),
            ),
        ] {
            if let Some(value) = value {
                if !(1..=5).contains(&value) {
                    return Err(validation(
                        json!(["body", key]),
                        "Input should be between 1 and 5",
                        "value_error",
                    ));
                }
                updates.insert(key.into(), json!(value));
            }
        }
        Ok(updates)
    }
}

async fn put_bank(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<BankUpdate>,
) -> ApiResult<Json<Value>> {
    write_bank(&state, &path, input, true).await
}
async fn patch_bank(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<BankUpdate>,
) -> ApiResult<Json<Value>> {
    write_bank(&state, &path, input, false).await
}

async fn write_bank(
    state: &AppState,
    path: &BankPath,
    input: BankUpdate,
    create: bool,
) -> ApiResult<Json<Value>> {
    if !create {
        path.require_named_bank()?;
    }
    if !path.exists {
        hs_store::validate_new_bank_id(&path.bank)?;
    }
    let updates = input.config_updates()?;
    let profile = write_profile(state, &path.bank, &path.ctx, create, input.name, updates).await?;
    Ok(Json(profile_payload(profile, true)))
}

pub(crate) async fn write_profile(
    state: &AppState,
    bank: &str,
    ctx: &RequestContext,
    create: bool,
    name: Option<String>,
    updates: JsonObject,
) -> ApiResult<hs_core::config::BankProfile> {
    let prepared = state
        .resolver
        .prepare_bank_profile(bank, updates, ctx)
        .await?;
    let (profile, created) = state
        .store
        .write_bank_profile(&state.schema(ctx)?, bank, create, name, prepared, ctx)
        .await?;
    state.resolver.invalidate_bank(bank, ctx).await;
    apply_created_resources(state, bank, created, ctx).await;
    Ok(profile)
}

// Only configured new-bank resource templates need the LocalSet transaction
// adapter. Ordinary profile/config writes preserve the native Send path.
async fn apply_created_resources(
    state: &AppState,
    bank: &str,
    created: Option<uuid::Uuid>,
    ctx: &RequestContext,
) {
    if created.is_none()
        || state.store.default_bank_template().is_none_or(|template| {
            template.mental_models.as_ref().is_none_or(Vec::is_empty)
                && template.directives.as_ref().is_none_or(Vec::is_empty)
        })
    {
        return;
    }
    let engine = state.engine.clone();
    let bank = bank.to_owned();
    let ctx = ctx.clone();
    if let Err(error) = state
        .local_executor
        .execute(move || async move {
            engine
                .apply_default_bank_resources(&bank, created, &ctx)
                .await;
        })
        .await
    {
        tracing::warn!(%error,"Could not dispatch default bank template resources");
    }
}

pub(crate) fn profile_payload(profile: hs_core::config::BankProfile, background: bool) -> Value {
    let mission = profile.mission.unwrap_or_default();
    let mut value = json!({"bank_id":profile.bank_id,"name":profile.name.unwrap_or_else(||profile.bank_id.clone()),
        "disposition":profile.disposition,"mission":mission});
    if background {
        value["background"] = json!(mission);
    }
    value
}

pub(crate) async fn delete_bank(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    let schema = state.schema(&path.ctx)?;
    let keys = if state.config.file_storage_type == "native" {
        Vec::new()
    } else {
        state.store.bank_file_keys(&schema, &path.bank).await?
    };
    let count = state.store.delete_bank_counted(&schema, &path.bank).await?;
    state
        .engine
        .cleanup_unreferenced_files(&path.bank, &keys, &path.ctx)
        .await;
    Ok(Json(
        json!({"success":true,"message":format!("Bank '{}' and all associated data deleted successfully",path.bank),"deleted_count":count}),
    ))
}

#[derive(Default, Deserialize)]
pub(crate) struct StatsQuery {
    #[serde(default, rename = "refresh")]
    _refresh: bool,
}
pub(crate) async fn stats(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(_): ApiQuery<StatsQuery>,
) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    let counts = state
        .store
        .bank_stats(&state.schema(&path.ctx)?, &path.bank)
        .await?;
    Ok(Json(json!({
        "bank_id":path.bank,
        "total_nodes":counts.facts_by_type.values().sum::<i64>(),
        "total_links":counts.links_by_type.values().sum::<i64>(),
        "total_documents":counts.total_documents,
        "nodes_by_fact_type":counts.facts_by_type,"links_by_link_type":counts.links_by_type,
        "links_by_fact_type":{},"links_breakdown":{},
        "pending_operations":counts.pending_operations,
        "failed_operations":counts.operations_by_status.get("failed").copied().unwrap_or_default(),
        "operations_by_status":counts.operations_by_status,
        "last_consolidated_at":counts.last_consolidated_at.map(utc),
        "last_memory_write_at":counts.last_memory_write_at.map(utc),
        "pending_consolidation":counts.pending_consolidation,
        "failed_consolidation":counts.failed_consolidation,
        "total_observations":counts.facts_by_type.get("observation").copied().unwrap_or_default(),
        "paused_mental_models":counts.paused_mental_models,
    })))
}

const PROFILE_RETIRED: &str = "The bank profile endpoints have been removed. Disposition traits and the reflect mission are bank configuration: read them from GET /v1/default/banks/{bank_id}/config as `disposition_skepticism`, `disposition_literalism`, `disposition_empathy` and `reflect_mission`, and write them with PATCH /v1/default/banks/{bank_id}/config. The `name` field this endpoint also returned was a display-only label; read it from GET /v1/default/banks.";

fn retired_profile(_: BankPath) -> std::future::Ready<ApiError> {
    std::future::ready(Error::Gone(PROFILE_RETIRED.into()).into())
}
#[derive(Deserialize)]
struct RetiredDisposition {
    disposition: DispositionInput,
}
fn retired_disposition(
    _: BankPath,
    ApiJson(input): ApiJson<RetiredDisposition>,
) -> std::future::Ready<ApiResult<ApiError>> {
    std::future::ready(
        input
            .disposition
            .validate()
            .map(|()| Error::Gone(PROFILE_RETIRED.into()).into()),
    )
}
#[derive(Deserialize)]
struct RetiredBackground {
    #[serde(rename = "content")]
    _content: String,
    #[serde(rename = "update_disposition", default)]
    _update_disposition: bool,
}
fn retired_background(
    _: BankPath,
    ApiJson(_): ApiJson<RetiredBackground>,
) -> std::future::Ready<ApiError> {
    std::future::ready(Error::Gone("The bank background endpoint has been removed. The background was folded into the reflect mission: write it with PATCH /v1/default/banks/{bank_id}/config as `reflect_mission`. That call replaces the value rather than merging into it, so read the current mission from GET /v1/default/banks/{bank_id}/config first if you relied on this endpoint's append behaviour.".into()).into())
}

fn config_response(bank: &str, view: &BankConfigView) -> Json<Value> {
    Json(json!({"bank_id":bank,"config":view.config,"overrides":view.overrides}))
}
async fn get_config(State(state): State<Arc<AppState>>, path: BankPath) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    let config = state
        .resolver
        .get_bank_config(&path.bank, &path.ctx)
        .await?;
    Ok(config_response(&path.bank, &config))
}
#[derive(Deserialize)]
struct ConfigUpdate {
    updates: JsonObject,
}
async fn patch_config(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<ConfigUpdate>,
) -> ApiResult<Json<Value>> {
    if !path.exists {
        hs_store::validate_new_bank_id(&path.bank)?;
    }
    let (config, created) = state
        .resolver
        .update_with_creation(&path.bank, input.updates, &path.ctx)
        .await?;
    apply_created_resources(&state, &path.bank, created, &path.ctx).await;
    Ok(config_response(&path.bank, &config))
}
async fn reset_config(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    state.resolver.reset(&path.bank, &path.ctx).await?;
    let config = state
        .resolver
        .get_bank_config(&path.bank, &path.ctx)
        .await?;
    Ok(config_response(&path.bank, &config))
}

async fn list_aliases(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    alias_response(&state, &path).await
}
async fn alias_response(state: &AppState, path: &BankPath) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    let aliases = state
        .store
        .list_bank_aliases(&state.schema(&path.ctx)?, &path.bank)
        .await?;
    Ok(Json(json!({"bank_id":path.bank,"aliases":aliases})))
}
#[derive(Deserialize)]
struct CreateAlias {
    alias: String,
    #[serde(default)]
    primary: bool,
}
async fn create_alias(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<CreateAlias>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    state
        .store
        .create_bank_alias(
            &state.schema(&path.ctx)?,
            &path.bank,
            &input.alias,
            input.primary,
        )
        .await?;
    Ok((StatusCode::CREATED, alias_response(&state, &path).await?))
}
#[derive(Deserialize)]
struct SetPrimary {
    primary: bool,
}
async fn set_primary(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiJson(input): ApiJson<SetPrimary>,
) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    state
        .store
        .set_bank_alias_primary(
            &state.schema(&path.ctx)?,
            &path.bank,
            path.name("alias")?,
            input.primary,
        )
        .await?;
    alias_response(&state, &path).await
}
async fn delete_alias(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    state
        .store
        .delete_bank_alias(&state.schema(&path.ctx)?, &path.bank, path.name("alias")?)
        .await?;
    alias_response(&state, &path).await
}

async fn template_schema() -> impl axum::response::IntoResponse {
    static SCHEMA: std::sync::OnceLock<axum::body::Bytes> = std::sync::OnceLock::new();
    let bytes = SCHEMA.get_or_init(|| {
        let schemas = &reference()["components"]["schemas"];
        let mut schema = schemas["BankTemplateManifest"].clone();
        let mut pending = Vec::new();
        collect_template_refs(&mut schema, &mut pending);
        let mut defs = serde_json::Map::new();
        while let Some(name) = pending.pop() {
            if defs.contains_key(&name) {
                continue;
            }
            let mut schema = schemas[&name].clone();
            collect_template_refs(&mut schema, &mut pending);
            defs.insert(name, schema);
        }
        schema["$defs"] = Value::Object(defs);
        serde_json::to_vec(&schema)
            .expect("bank template schema serializes")
            .into()
    });
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        bytes.clone(),
    )
}
fn collect_template_refs(value: &mut Value, pending: &mut Vec<String>) {
    match value {
        Value::Object(fields) => {
            if let Some(Value::String(reference)) = fields.get_mut("$ref")
                && let Some(name) = reference.strip_prefix("#/components/schemas/")
            {
                pending.push(name.to_owned());
                *reference = format!("#/$defs/{name}");
            }
            for value in fields.values_mut() {
                collect_template_refs(value, pending);
            }
        }
        Value::Array(items) => {
            for value in items {
                collect_template_refs(value, pending);
            }
        }
        _ => {}
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct TimeseriesQuery {
    period: String,
    time_field: String,
}
impl Default for TimeseriesQuery {
    fn default() -> Self {
        Self {
            period: "7d".into(),
            time_field: "created_at".into(),
        }
    }
}
fn bucket_time(second: i64) -> ApiResult<jiff::Timestamp> {
    jiff::Timestamp::from_second(second).map_err(|err| Error::BadRequest(err.to_string()).into())
}
fn bucket_json(time: jiff::Timestamp, bucket: &hs_store::MemoryBucket) -> Value {
    json!({"time":utc(time),"world":bucket.world,"experience":bucket.experience,"observation":bucket.observation})
}
async fn timeseries(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<TimeseriesQuery>,
) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    let (period, trunc, step, count) = match query.period.as_str() {
        "1h" => ("1h", "minute", 60, 60),
        "12h" => ("12h", "hour", 3600, 12),
        "1d" => ("1d", "hour", 3600, 24),
        "30d" => ("30d", "day", 86400, 30),
        "90d" => ("90d", "day", 86400, 90),
        _ => ("7d", "day", 86400, 7),
    };
    let field = match query.time_field.as_str() {
        "mentioned_at" => "mentioned_at",
        "occurred_start" => "occurred_start",
        _ => "created_at",
    };
    let now = jiff::Timestamp::now().as_second();
    let start = bucket_time(now - step * count)?;
    let end = now.div_euclid(step) * step;
    let mut rows = state
        .store
        .bank_memory_timeseries_scoped(
            &state.schema(&path.ctx)?,
            &path.bank,
            field,
            trunc,
            start,
            Some(bucket_time(end + step)?),
            &path.scope(),
        )
        .await?;
    let mut buckets = Vec::new();
    for i in (0..count).rev() {
        let time = bucket_time(end - step * i)?;
        buckets.push(bucket_json(time, &rows.remove(&time).unwrap_or_default()));
    }
    Ok(Json(
        json!({"bank_id":path.bank,"period":period,"trunc":trunc,"time_field":field,"buckets":buckets}),
    ))
}
#[derive(Deserialize)]
struct SummaryQuery {
    start_date: String,
    end_date: String,
}
async fn summary(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(query): ApiQuery<SummaryQuery>,
) -> ApiResult<Json<Value>> {
    path.require_named_bank()?;
    let parse = |value: &str, key: &str| {
        hs_core::time::parse_iso(value, &jiff::tz::TimeZone::UTC)
            .map_err(|err| validation(json!(["query", key]), err.to_string(), "datetime_parsing"))
    };
    let start = parse(&query.start_date, "start_date")?;
    let end = parse(&query.end_date, "end_date")?;
    if end <= start {
        return Err(Error::BadRequest("end_date must be after start_date".into()).into());
    }
    if end.duration_since(start).as_secs() > 366 * 86400 {
        return Err(Error::BadRequest("The window can span at most 366 days".into()).into());
    }
    let s = state.schema(&path.ctx)?;
    let hours: Vec<Value> = state
        .store
        .bank_memory_timeseries(&s, &path.bank, "mentioned_at", "hour", start, Some(end))
        .await?
        .into_iter()
        .map(|(time, bucket)| bucket_json(time, &bucket))
        .collect();
    let mut result = state
        .store
        .bank_summary_aggregates(&s, &path.bank, start, end)
        .await?;
    result.extend([
        ("bank_id".into(), json!(path.bank)),
        ("start_date".into(), json!(utc(start))),
        ("end_date".into(), json!(utc(end))),
        ("hours".into(), json!(hours)),
    ]);
    Ok(Json(json!(result)))
}

async fn llm_health(State(state): State<Arc<AppState>>, path: BankPath) -> ApiResult<Json<Value>> {
    if !state.config.enable_bank_llm_health {
        return Err(Error::NotFound("Bank LLM health check is disabled. Set HINDSIGHT_API_ENABLE_BANK_LLM_HEALTH=true to enable.".into()).into());
    }
    let operations = state.engine.check_bank_llm(&path.bank, &path.ctx).await?;
    Ok(Json(json!({"bank_id":path.bank,"operations":operations})))
}
