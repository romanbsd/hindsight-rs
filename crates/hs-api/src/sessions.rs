//! HTTP session protocol from the pinned reference contract.
use crate::{
    ApiResult, AppState,
    contract::Routes,
    error::validation,
    extract::{ApiJson, ApiQuery, BankPath},
    query::{check_limit, check_offset},
};
use axum::{Json, extract::State};
use hs_engine::sessions::{SessionAppend, SessionUpdate};
use hs_store::sessions::{SessionListFilter, SessionSearch, TurnRole};
use jiff::{Timestamp, tz::TimeZone};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

pub(crate) fn register(routes: &mut Routes) {
    const SESSIONS: &str = "/v1/default/banks/{bank_id}/sessions";
    const SESSION: &str = "/v1/default/banks/{bank_id}/sessions/{session_id}";
    routes.get(SESSIONS, list);
    routes.post(SESSION, crate::http::local(append));
    routes.get(SESSION, get);
    routes.patch(SESSION, crate::http::local(update));
    routes.delete(SESSION, crate::http::local(delete));
    routes.get("/v1/default/banks/{bank_id}/sessions/search", search);
    routes.post_path(
        SESSION,
        "/v1/default/banks/{bank_id}/sessions/search",
        reserved,
    );
    routes.get(
        "/v1/default/banks/{bank_id}/sessions/{session_id}/turns",
        turns,
    );
}
#[allow(clippy::unused_async)] // Axum requires an asynchronous route handler.
async fn reserved(State(s): State<Arc<AppState>>) -> ApiResult<Json<Value>> {
    if !s.config.enable_sessions {
        return Err(
            hs_core::Error::NotFound("Sessions are not enabled on this server".into()).into(),
        );
    }
    Err(hs_core::Error::BadRequest("'search' is reserved; pick another session id".into()).into())
}
fn parse_date(v: Option<String>, field: &str) -> ApiResult<Option<Timestamp>> {
    v.map(|t| {
        hs_core::time::parse_iso(&t, &TimeZone::UTC).map_err(|_| {
            validation(
                json!(["query", field]),
                "Invalid datetime",
                "datetime_parsing",
            )
        })
    })
    .transpose()
}
#[derive(Deserialize)]
#[serde(default)]
struct SessionQuery {
    q: Option<String>,
    start_date: Option<String>,
    end_date: Option<String>,
    limit: i64,
    offset: i64,
}
impl Default for SessionQuery {
    fn default() -> Self {
        Self {
            q: None,
            start_date: None,
            end_date: None,
            limit: 50,
            offset: 0,
        }
    }
}
async fn list(
    State(s): State<Arc<AppState>>,
    p: BankPath,
    ApiQuery(q): ApiQuery<SessionQuery>,
) -> ApiResult<Json<Value>> {
    check_offset(q.offset)?;
    let result = s
        .engine
        .list_sessions(
            &p.bank,
            SessionListFilter {
                q: q.q,
                start: parse_date(q.start_date, "start_date")?,
                end: parse_date(q.end_date, "end_date")?,
                limit: check_limit(q.limit, 0, 500)?,
                offset: q.offset,
            },
            &p.ctx,
        )
        .await?;
    Ok(Json(result))
}
#[derive(Deserialize)]
struct SearchQuery {
    q: String,
    #[serde(default)]
    session_ids: Vec<String>,
    start_date: Option<String>,
    end_date: Option<String>,
    role: Option<SearchRole>,
    #[serde(default = "search_limit")]
    limit: i64,
}
fn search_limit() -> i64 {
    25
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum SearchRole {
    User,
    Assistant,
}
async fn search(
    State(s): State<Arc<AppState>>,
    p: BankPath,
    ApiQuery(q): ApiQuery<SearchQuery>,
) -> ApiResult<Json<Value>> {
    let role = q.role.map(|r| match r {
        SearchRole::User => TurnRole::User,
        SearchRole::Assistant => TurnRole::Assistant,
    });
    let result = s
        .engine
        .search_sessions(
            &p.bank,
            SessionSearch {
                query: q.q,
                session_ids: q.session_ids,
                start: parse_date(q.start_date, "start_date")?,
                end: parse_date(q.end_date, "end_date")?,
                role,
                limit: check_limit(q.limit, 1, 100)?,
            },
            &p.ctx,
        )
        .await?;
    Ok(Json(result))
}
async fn append(
    State(s): State<Arc<AppState>>,
    p: BankPath,
    ApiJson(r): ApiJson<SessionAppend>,
) -> ApiResult<Json<Value>> {
    Ok(Json(
        s.engine
            .append_session(&p.bank, p.name("session_id")?, r, &p.ctx)
            .await?,
    ))
}
async fn get(State(s): State<Arc<AppState>>, p: BankPath) -> ApiResult<Json<Value>> {
    Ok(Json(
        s.engine
            .get_session(&p.bank, p.name("session_id")?, &p.ctx)
            .await?,
    ))
}
async fn update(
    State(s): State<Arc<AppState>>,
    p: BankPath,
    ApiJson(r): ApiJson<SessionUpdate>,
) -> ApiResult<Json<Value>> {
    Ok(Json(
        s.engine
            .update_session(&p.bank, p.name("session_id")?, r, &p.ctx)
            .await?,
    ))
}
async fn delete(State(s): State<Arc<AppState>>, p: BankPath) -> ApiResult<Json<Value>> {
    s.engine
        .delete_session(&p.bank, p.name("session_id")?, &p.ctx)
        .await?;
    Ok(Json(
        json!({"success":true,"message":format!("Session '{}' deleted",p.name("session_id")?)}),
    ))
}
#[derive(Deserialize)]
#[serde(default)]
struct TurnQuery {
    from_seq: i64,
    to_seq: Option<i64>,
    limit: i64,
}
impl Default for TurnQuery {
    fn default() -> Self {
        Self {
            from_seq: 1,
            to_seq: None,
            limit: 100,
        }
    }
}
async fn turns(
    State(s): State<Arc<AppState>>,
    p: BankPath,
    ApiQuery(q): ApiQuery<TurnQuery>,
) -> ApiResult<Json<Value>> {
    check_limit(q.from_seq, 1, i64::MAX)?;
    if let Some(to) = q.to_seq {
        check_limit(to, 1, i64::MAX)?;
    }
    Ok(Json(
        s.engine
            .read_session_turns(
                &p.bank,
                p.name("session_id")?,
                q.from_seq,
                q.to_seq,
                check_limit(q.limit, 1, 1000)?,
                &p.ctx,
            )
            .await?,
    ))
}
