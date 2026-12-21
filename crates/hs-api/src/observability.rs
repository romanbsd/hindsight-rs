//! Public, bank-scoped audit and model-request history.
use crate::{
    ApiResult, AppState,
    contract::Routes,
    extract::{ApiQuery, BankPath},
    query::{check_limit, check_offset},
};
use axum::{Json, extract::State};
use hs_core::{Error, time::parse_iso};
use hs_store::{
    BrowsePage, Page,
    observability_reads::{
        AuditBucket, AuditDetail, AuditFilter, AuditSummary, CallType, LlmBucket, LlmEntry,
        LlmFilter, LogDates, StatsSplit, StatsWindow,
    },
};
use jiff::tz::TimeZone;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use uuid::Uuid;

#[derive(Serialize)]
struct LogPage<T> {
    bank_id: String,
    total: i64,
    limit: i64,
    offset: i64,
    items: Vec<T>,
}
impl<T> LogPage<T> {
    fn new(bank_id: String, result: BrowsePage<T>, limit: i64, offset: i64) -> Self {
        Self {
            bank_id,
            total: result.total,
            limit,
            offset,
            items: result.items,
        }
    }
}
#[derive(Serialize)]
struct StatsReply<T> {
    bank_id: String,
    period: String,
    trunc: &'static str,
    start: String,
    buckets: Vec<T>,
}
impl<T> StatsReply<T> {
    fn new(
        bank_id: String,
        period: &str,
        window: &StatsWindow,
        buckets: Vec<T>,
    ) -> ApiResult<Self> {
        Ok(Self {
            bank_id,
            period: period.into(),
            trunc: window.trunc,
            start: window.start()?,
            buckets,
        })
    }
}
#[derive(Serialize)]
struct TraceReply<T> {
    #[serde(flatten)]
    reply: T,
    retention_days: Option<i64>,
}

pub(crate) fn register(routes: &mut Routes) {
    routes.get("/v1/default/banks/{bank_id}/audit-logs", audit_logs);
    routes.get(
        "/v1/default/banks/{bank_id}/audit-logs/stats",
        audit_log_stats,
    );
    routes.get("/v1/default/banks/{bank_id}/audit-logs/{log_id}", audit_log);
    routes.get("/v1/default/banks/{bank_id}/llm-requests", llm_requests);
    routes.get(
        "/v1/default/banks/{bank_id}/llm-requests/stats",
        llm_request_stats,
    );
    routes.get(
        "/v1/default/banks/{bank_id}/llm-requests/{request_id}",
        llm_request,
    );
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ListPage {
    start_date: Option<String>,
    end_date: Option<String>,
    limit: Option<i64>,
    offset: i64,
}
impl ListPage {
    fn checked(&self) -> ApiResult<(Page, LogDates, i64)> {
        let limit = check_limit(self.limit.unwrap_or(50), 1, 500)?;
        check_offset(self.offset)?;
        let date = |raw: Option<&str>, name: &str| {
            raw.map(|raw| {
                parse_iso(raw, &TimeZone::UTC).map_err(|_| {
                    Error::BadRequest(format!(
                        "Invalid {name}: '{raw}' is not an ISO-8601 datetime."
                    ))
                })
            })
            .transpose()
        };
        let dates = LogDates {
            start: date(self.start_date.as_deref(), "start_date")?,
            end: date(self.end_date.as_deref(), "end_date")?,
        };
        Ok((Page::new(self.offset, limit)?, dates, limit))
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct AuditQuery {
    action: Option<String>,
    transport: Option<String>,
    #[serde(flatten)]
    page: ListPage,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct LlmQuery {
    status: Option<String>,
    operation: Option<String>,
    scope: Option<String>,
    call_type: Option<CallType>,
    provider: Option<String>,
    trace_id: Option<String>,
    document_id: Option<String>,
    memory_id: Option<String>,
    operation_id: Option<String>,
    otel_trace_id: Option<String>,
    group: bool,
    #[serde(flatten)]
    page: ListPage,
}
#[derive(Deserialize)]
struct AuditStatsQuery {
    action: Option<String>,
    period: Option<String>,
}
#[derive(Deserialize)]
struct LlmStatsQuery {
    operation: Option<String>,
    call_type: Option<CallType>,
    period: Option<String>,
    split_by: Option<StatsSplit>,
}

fn authorized(path: &BankPath) -> ApiResult<()> {
    path.require_named_bank()?;
    // Audit/trace history can contain another caller's unscoped payloads.
    if path.ctx.has_tag_scope() {
        return Err(Error::Forbidden(
            "Bank-wide observability history requires unrestricted access".into(),
        )
        .into());
    }
    Ok(())
}

fn retention_days(state: &AppState) -> Option<i64> {
    let config = &state.config;
    (config.retention_sweep_interval_seconds > 0
        && config.llm_trace_enabled
        && config.llm_trace_retention_days > 0)
        .then_some(config.llm_trace_retention_days)
}

async fn audit_logs(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<AuditQuery>,
) -> ApiResult<Json<LogPage<AuditSummary>>> {
    authorized(&path)?;
    let (page, dates, limit) = q.page.checked()?;
    let result = state
        .store
        .audit_logs(
            &state.schema(&path.ctx)?,
            &path.bank,
            &AuditFilter {
                action: q.action.as_deref(),
                transport: q.transport.as_deref(),
                dates,
            },
            page,
        )
        .await?;
    Ok(Json(LogPage::new(path.bank, result, limit, q.page.offset)))
}

async fn audit_log(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<AuditDetail>> {
    let raw = path.name("log_id")?;
    let missing = || Error::NotFound(format!("Audit log entry '{raw}' not found"));
    let id = Uuid::parse_str(raw).map_err(|_| missing())?;
    authorized(&path)?;
    let result = state
        .store
        .audit_log(&state.schema(&path.ctx)?, &path.bank, id)
        .await?
        .ok_or_else(missing)?;
    Ok(Json(result))
}

async fn audit_log_stats(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<AuditStatsQuery>,
) -> ApiResult<Json<StatsReply<AuditBucket>>> {
    authorized(&path)?;
    let period = q.period.as_deref().unwrap_or("7d");
    let window = StatsWindow::new(period, false)?;
    let buckets = state
        .store
        .audit_log_stats(
            &state.schema(&path.ctx)?,
            &path.bank,
            &window,
            q.action.as_deref(),
        )
        .await?;
    Ok(Json(StatsReply::new(path.bank, period, &window, buckets)?))
}

async fn llm_requests(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<LlmQuery>,
) -> ApiResult<Json<TraceReply<LogPage<LlmEntry>>>> {
    authorized(&path)?;
    let (page, dates, limit) = q.page.checked()?;
    let filter = LlmFilter {
        status: q.status.as_deref(),
        operation: q.operation.as_deref(),
        scope: q.scope.as_deref(),
        call_type: q.call_type,
        provider: q.provider.as_deref(),
        trace_id: q.trace_id.as_deref(),
        document_id: q.document_id.as_deref(),
        memory_id: q.memory_id.as_deref(),
        operation_id: q.operation_id.as_deref(),
        otel_trace_id: q.otel_trace_id.as_deref(),
        dates,
        group: q.group,
    };
    let result = state
        .store
        .llm_requests(&state.schema(&path.ctx)?, &path.bank, &filter, page)
        .await?;
    Ok(Json(TraceReply {
        reply: LogPage::new(path.bank, result, limit, q.page.offset),
        retention_days: retention_days(&state),
    }))
}

async fn llm_request(
    State(state): State<Arc<AppState>>,
    path: BankPath,
) -> ApiResult<Json<LlmEntry>> {
    let raw = path.name("request_id")?;
    let missing = || Error::NotFound(format!("LLM request '{raw}' not found"));
    let id = Uuid::parse_str(raw).map_err(|_| missing())?;
    authorized(&path)?;
    let result = state
        .store
        .llm_request(&state.schema(&path.ctx)?, &path.bank, id)
        .await?
        .ok_or_else(missing)?;
    Ok(Json(result))
}

async fn llm_request_stats(
    State(state): State<Arc<AppState>>,
    path: BankPath,
    ApiQuery(q): ApiQuery<LlmStatsQuery>,
) -> ApiResult<Json<TraceReply<StatsReply<LlmBucket>>>> {
    authorized(&path)?;
    let period = q.period.as_deref().unwrap_or("7d");
    let window = StatsWindow::new(period, true)?;
    let buckets = state
        .store
        .llm_request_stats(
            &state.schema(&path.ctx)?,
            &path.bank,
            &window,
            q.operation.as_deref(),
            q.call_type,
            q.split_by,
        )
        .await?;
    Ok(Json(TraceReply {
        reply: StatsReply::new(path.bank, period, &window, buckets)?,
        retention_days: retention_days(&state),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    #[test]
    #[ignore = "release benchmark"]
    fn doc16_pass3_benchmark_history_wire() {
        use std::{hint::black_box, time::Instant};
        #[derive(Serialize)]
        struct Entry {
            id: Uuid,
            scope: String,
            started_at: String,
            metadata: Value,
            input: Value,
            output: Value,
        }
        let items = (0..500)
            .map(|i| Entry {
                id: Uuid::new_v4(),
                scope: "embedding_document".into(),
                started_at: "2026-12-20T10:30:00+00:00".into(),
                metadata: json!({"document_id":i}),
                input: json!({"_truncated":true,"_original_bytes":5000,"preview":"A".repeat(2000)}),
                output: json!({"text":"ok"}),
            })
            .collect();
        let reply = TraceReply {
            reply: LogPage::new(
                "bench".into(),
                BrowsePage {
                    items,
                    total: 10_000,
                },
                500,
                0,
            ),
            retention_days: Some(1),
        };
        let expected = serde_json::to_value(&reply).unwrap();
        let direct = serde_json::to_vec(&reply).unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&direct).unwrap(), expected);
        let mut times = [vec![], vec![]];
        for round in 0..9 {
            for typed in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..100 {
                    if typed {
                        black_box(serde_json::to_vec(black_box(&reply)).unwrap());
                    } else {
                        black_box(
                            serde_json::to_vec(&serde_json::to_value(black_box(&reply)).unwrap())
                                .unwrap(),
                        );
                    }
                }
                times[usize::from(typed)].push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        eprintln!(
            "500 previews x 100: intermediate JSON {:.3} ms, typed wire {:.3} ms",
            times[0][4], times[1][4]
        );
    }
}
