//! Bank-scoped projections of audit entries and model requests. Large model payloads
//! are projected to byte-bounded previews in PostgreSQL before reaching the server.

use crate::{BrowsePage, BrowseTimestamp, Page, PgStore, Schema, db, from_pg_time, to_pg_time};
use hs_core::{Error, Result, time::isoformat_utc};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{FromRow, Postgres, QueryBuilder};
use std::collections::BTreeMap;
use time::{Duration, OffsetDateTime};
use uuid::Uuid;

const AUDIT_COLUMNS: &str = "id,action,transport,bank_id,started_at,ended_at,COALESCE(metadata,'{}'::jsonb) AS metadata,\
    trunc(extract(epoch FROM (ended_at-started_at))*1000)::bigint AS duration_ms";
const LLM_COLUMNS: &str = "id,bank_id,operation,scope,trace_id,span_id,parent_span_id,provider,model,status,\
    started_at,ended_at,duration_ms,input_tokens,output_tokens,cached_tokens,thoughts_tokens,total_tokens,error,COALESCE(llm_info,'{}'::jsonb) AS llm_info,COALESCE(metadata,'{}'::jsonb) AS metadata";
const RUN_KEY: &str = "COALESCE(trace_id,'single:'||id::text)";
const PREVIEW_BYTES: usize = 2000;

/// Common inclusive start and exclusive end for log search.
#[derive(Default)]
pub struct LogDates {
    pub start: Option<Timestamp>,
    pub end: Option<Timestamp>,
}

/// Audit list filters as supplied by the HTTP caller.
#[derive(Default)]
pub struct AuditFilter<'a> {
    pub action: Option<&'a str>,
    pub transport: Option<&'a str>,
    pub dates: LogDates,
}

/// Model call classification, derived from the recorded scope.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallType {
    Embedding,
    Rerank,
    Decision,
    Llm,
}

impl CallType {
    fn predicate(self) -> &'static str {
        match self {
            Self::Embedding => "starts_with(scope,'embedding_')",
            Self::Rerank => "scope='rerank'",
            Self::Decision => "starts_with(scope,'decision_')",
            Self::Llm => {
                "NOT (starts_with(COALESCE(scope,''),'embedding_') OR COALESCE(scope,'')='rerank' OR starts_with(COALESCE(scope,''),'decision_'))"
            }
        }
    }
}

/// Model-request filters. A grouped page counts operation runs rather than calls.
#[derive(Default)]
pub struct LlmFilter<'a> {
    pub status: Option<&'a str>,
    pub operation: Option<&'a str>,
    pub scope: Option<&'a str>,
    pub call_type: Option<CallType>,
    pub provider: Option<&'a str>,
    pub trace_id: Option<&'a str>,
    pub document_id: Option<&'a str>,
    pub memory_id: Option<&'a str>,
    pub operation_id: Option<&'a str>,
    pub otel_trace_id: Option<&'a str>,
    pub dates: LogDates,
    pub group: bool,
}

fn equal(query: &mut QueryBuilder<Postgres>, column: &str, value: Option<&str>) {
    if let Some(value) = value {
        query
            .push(" AND ")
            .push(column)
            .push(" = ")
            .push_bind(value);
    }
}

fn dates(query: &mut QueryBuilder<Postgres>, range: &LogDates) -> Result<()> {
    if let Some(start) = range.start {
        query
            .push(" AND started_at >= ")
            .push_bind(to_pg_time(start)?);
    }
    if let Some(end) = range.end {
        query.push(" AND started_at < ").push_bind(to_pg_time(end)?);
    }
    Ok(())
}

fn bank(query: &mut QueryBuilder<Postgres>, bank_id: &str) {
    query.push(" WHERE bank_id = ").push_bind(bank_id);
}

impl AuditFilter<'_> {
    fn apply<'q>(&'q self, query: &mut QueryBuilder<Postgres>, bank_id: &'q str) -> Result<()> {
        bank(query, bank_id);
        equal(query, "action", self.action.filter(|s| !s.is_empty()));
        equal(query, "transport", self.transport.filter(|s| !s.is_empty()));
        dates(query, &self.dates)
    }
}
impl LlmFilter<'_> {
    fn apply<'q>(
        &'q self,
        query: &mut QueryBuilder<Postgres>,
        schema: &Schema<'_>,
        bank_id: &'q str,
    ) -> Result<()> {
        bank(query, bank_id);
        for (column, value) in [
            ("status", self.status),
            ("operation", self.operation),
            ("scope", self.scope),
            ("provider", self.provider),
            ("trace_id", self.trace_id),
        ] {
            equal(query, column, value.filter(|s| !s.is_empty()));
        }
        equal(query, "metadata->>'document_id'", self.document_id);
        if let Some(otel) = self.otel_trace_id {
            query
                .push(" AND metadata->>'otel_trace_id' = ")
                .push_bind(otel.to_ascii_lowercase());
        }
        if let Some(kind) = self.call_type {
            query.push(" AND ").push(kind.predicate());
        }
        if let Some(id) = self.operation_id {
            query
                .push(" AND (metadata->>'operation_id' = ")
                .push_bind(id);
            if let Ok(parsed) = Uuid::parse_str(id) {
                query
                    .push(" OR metadata->>'operation_id' IN (SELECT operation_id::text FROM ")
                    .push(schema.qualify("async_operations"))
                    .push(" WHERE bank_id = ")
                    .push_bind(bank_id)
                    .push(" AND result_metadata::jsonb @> ")
                    .push_bind(json!({"parent_operation_id":parsed}).to_string())
                    .push("::jsonb)");
            }
            query.push(")");
        }
        if let Some(id) = self.memory_id {
            query
                .push(" AND (metadata->'memory_ids' ? ")
                .push_bind(id)
                .push(" OR metadata->'source_memory_ids' ? ")
                .push_bind(id)
                .push(")");
        }
        dates(query, &self.dates)
    }
}

/// Audit list header, with no body projection.
#[derive(Debug, Serialize, FromRow)]
pub struct AuditSummary {
    id: Uuid,
    action: String,
    transport: String,
    bank_id: Option<String>,
    started_at: Option<BrowseTimestamp>,
    ended_at: Option<BrowseTimestamp>,
    duration_ms: Option<i64>,
    metadata: Value,
}

/// The full audit entry.
#[derive(Debug, Serialize, FromRow)]
pub struct AuditDetail {
    #[sqlx(flatten)]
    #[serde(flatten)]
    summary: AuditSummary,
    request: Option<Value>,
    response: Option<Value>,
}

/// LLM request entry, with full payloads for detail and previews for list.
#[derive(Debug, Serialize, FromRow)]
pub struct LlmEntry {
    id: Uuid,
    bank_id: Option<String>,
    operation: Option<String>,
    scope: Option<String>,
    trace_id: Option<String>,
    span_id: Option<String>,
    parent_span_id: Option<String>,
    provider: Option<String>,
    model: Option<String>,
    status: String,
    started_at: Option<BrowseTimestamp>,
    ended_at: Option<BrowseTimestamp>,
    duration_ms: Option<i32>,
    input_tokens: Option<i32>,
    output_tokens: Option<i32>,
    cached_tokens: Option<i32>,
    thoughts_tokens: Option<i32>,
    total_tokens: Option<i32>,
    input: Option<Value>,
    output: Option<Value>,
    error: Option<String>,
    llm_info: Value,
    metadata: Value,
}

#[derive(FromRow)]
struct LlmPreview {
    #[sqlx(flatten)]
    entry: LlmEntry,
    input_head: Option<Vec<u8>>,
    input_bytes: Option<i32>,
    output_head: Option<Vec<u8>>,
    output_bytes: Option<i32>,
}

fn preview_columns() -> String {
    let mut columns = LLM_COLUMNS.to_owned();
    for column in ["input", "output"] {
        use std::fmt::Write;
        // The JSON text's bytes need to be bounded before leaving PostgreSQL.
        let size = format!("octet_length({column}_raw)");
        write!(columns, ",CASE WHEN {size}<={PREVIEW_BYTES} THEN {column} END AS {column},CASE WHEN {size}>{PREVIEW_BYTES} THEN substring({column}_raw FOR {PREVIEW_BYTES}) END AS {column}_head,{size} AS {column}_bytes").expect("String writes cannot fail");
    }
    columns
}

fn preview(value: &mut Option<Value>, bytes: Option<Vec<u8>>, size: Option<i32>) {
    if let Some(bytes) = bytes {
        // A valid JSON string can be cut in the middle of its final UTF-8 character.
        let valid = match std::str::from_utf8(&bytes) {
            Ok(text) => text,
            Err(error) => std::str::from_utf8(&bytes[..error.valid_up_to()]).unwrap_or_default(),
        };
        *value = Some(json!({"_truncated":true,"_original_bytes":size,"preview":valid}));
    }
}

impl LlmPreview {
    fn into_entry(mut self) -> LlmEntry {
        preview(&mut self.entry.input, self.input_head, self.input_bytes);
        preview(&mut self.entry.output, self.output_head, self.output_bytes);
        self.entry
    }
}

fn page_order(query: &mut QueryBuilder<Postgres>, page: Page) {
    query
        .push(" ORDER BY started_at DESC,id DESC LIMIT ")
        .push_bind(page.limit)
        .push(" OFFSET ")
        .push_bind(page.offset);
}

impl PgStore {
    /// Read an audit list without detoasting or sending the bodies.
    /// # Errors
    /// Propagates PostgreSQL and date conversion failures.
    pub async fn audit_logs(
        &self,
        schema: &Schema<'_>,
        bank_id: &str,
        filter: &AuditFilter<'_>,
        page: Page,
    ) -> Result<BrowsePage<AuditSummary>> {
        let mut conn = self.acquire().await?;
        let table = schema.qualify("audit_log");
        let mut count = QueryBuilder::new(format!("SELECT count(*) FROM {table}"));
        filter.apply(&mut count, bank_id)?;
        let total = count
            .build_query_scalar()
            .fetch_one(&mut *conn)
            .await
            .map_err(db)?;
        let mut query = QueryBuilder::new(format!("SELECT {AUDIT_COLUMNS} FROM {table}"));
        filter.apply(&mut query, bank_id)?;
        page_order(&mut query, page);
        let items = query
            .build_query_as()
            .fetch_all(&mut *conn)
            .await
            .map_err(db)?;
        Ok(BrowsePage { items, total })
    }

    /// Fetch an individual audit log by canonical bank and id.
    /// # Errors
    /// Propagates PostgreSQL failures.
    pub async fn audit_log(
        &self,
        schema: &Schema<'_>,
        bank_id: &str,
        id: Uuid,
    ) -> Result<Option<AuditDetail>> {
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {AUDIT_COLUMNS},request,response FROM {} WHERE bank_id=$1 AND id=$2",
            schema.qualify("audit_log")
        )))
        .bind(bank_id)
        .bind(id)
        .fetch_optional(self.pool())
        .await
        .map_err(db)
    }

    /// Read a flat or grouped page of model request previews.
    /// # Errors
    /// Propagates PostgreSQL and date conversion failures.
    pub async fn llm_requests(
        &self,
        schema: &Schema<'_>,
        bank_id: &str,
        filter: &LlmFilter<'_>,
        page: Page,
    ) -> Result<BrowsePage<LlmEntry>> {
        let mut conn = self.acquire().await?;
        let table = schema.qualify("llm_requests");
        let aggregate = if filter.group {
            format!("count(DISTINCT {RUN_KEY})")
        } else {
            "count(*)".into()
        };
        let mut count = QueryBuilder::new(format!("SELECT {aggregate} FROM {table}"));
        filter.apply(&mut count, schema, bank_id)?;
        let mut query = QueryBuilder::new(format!(
            "SELECT {} FROM (SELECT * FROM {table}",
            preview_columns()
        ));
        filter.apply(&mut query, schema, bank_id)?;
        let total = if filter.group {
            // The count of grouped runs and selected keys share one grouping pass.
            // An off-end page still needs the exact total, so keep the count fallback.
            let mut keys =
                QueryBuilder::new(format!("SELECT {RUN_KEY},count(*) OVER() FROM {table}"));
            filter.apply(&mut keys, schema, bank_id)?;
            keys.push(format!(
                " GROUP BY {RUN_KEY} ORDER BY MAX(started_at) DESC,{RUN_KEY} LIMIT "
            ))
            .push_bind(page.limit)
            .push(" OFFSET ")
            .push_bind(page.offset);
            let runs: Vec<(String, i64)> = keys
                .build_query_as()
                .fetch_all(&mut *conn)
                .await
                .map_err(db)?;
            let Some((_, total)) = runs.first() else {
                let total = count
                    .build_query_scalar()
                    .fetch_one(&mut *conn)
                    .await
                    .map_err(db)?;
                return Ok(BrowsePage {
                    items: vec![],
                    total,
                });
            };
            let total = *total;
            let keys: Vec<_> = runs.into_iter().map(|(key, _)| key).collect();
            query
                .push(format!(" AND {RUN_KEY} = ANY("))
                .push_bind(keys)
                .push(")");
            total
        } else {
            page_order(&mut query, page);
            count
                .build_query_scalar()
                .fetch_one(&mut *conn)
                .await
                .map_err(db)?
        };
        // Project only the selected rows and convert each payload to bytes once.
        // OFFSET 0 keeps PostgreSQL from inlining the repeated conversion expressions.
        query.push(") page CROSS JOIN LATERAL (SELECT convert_to(input::text,'UTF8') AS input_raw,convert_to(output::text,'UTF8') AS output_raw OFFSET 0) bytes ORDER BY started_at DESC,id DESC");
        let rows: Vec<LlmPreview> = query
            .build_query_as()
            .fetch_all(&mut *conn)
            .await
            .map_err(db)?;
        Ok(BrowsePage {
            items: rows.into_iter().map(LlmPreview::into_entry).collect(),
            total,
        })
    }

    /// Fetch one model request with its full payloads and metadata.
    /// # Errors
    /// Propagates PostgreSQL failures.
    pub async fn llm_request(
        &self,
        schema: &Schema<'_>,
        bank_id: &str,
        id: Uuid,
    ) -> Result<Option<LlmEntry>> {
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {LLM_COLUMNS},input,output FROM {} WHERE bank_id=$1 AND id=$2",
            schema.qualify("llm_requests")
        )))
        .bind(bank_id)
        .bind(id)
        .fetch_optional(self.pool())
        .await
        .map_err(db)
    }
}

/// Requested chart period with the reference start/bucketing semantics.
pub struct StatsWindow {
    start: OffsetDateTime,
    pub trunc: &'static str,
}
impl StatsWindow {
    /// Derive the range at the time of the request. Only model charts use 24 hourly buckets.
    /// # Errors
    /// Propagates a system clock or time range error.
    pub fn new(period: &str, hourly: bool) -> Result<Self> {
        let now = OffsetDateTime::now_utc();
        let (start, trunc) = match period {
            "1d" if hourly => (
                OffsetDateTime::from_unix_timestamp(now.unix_timestamp().div_euclid(3600) * 3600)
                    .map_err(|e| Error::Other(e.into()))?
                    - Duration::hours(23),
                "hour",
            ),
            "1d" => (now - Duration::days(1), "day"),
            "30d" => (now - Duration::days(30), "day"),
            _ => (now - Duration::days(7), "day"),
        };
        Ok(Self { start, trunc })
    }
    /// Render the inclusive start in the reference UTC format.
    /// # Errors
    /// Propagates a time conversion error.
    pub fn start(&self) -> Result<String> {
        Ok(isoformat_utc(from_pg_time(self.start)?))
    }
}

#[derive(FromRow)]
struct AuditBucketRow {
    bucket: BrowseTimestamp,
    action: String,
    count: i64,
}
/// Audit action counts in a single chart bucket.
#[derive(Default, Serialize)]
pub struct AuditBucket {
    time: String,
    actions: BTreeMap<String, i64>,
    total: i64,
}

/// Optional LLM chart grouping dimension.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatsSplit {
    Model,
    Operation,
}
impl StatsSplit {
    const fn column(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Operation => "operation",
        }
    }
}

#[derive(FromRow)]
struct LlmBucketRow {
    bucket: BrowseTimestamp,
    status: String,
    series: String,
    count: i64,
    input_tokens: i64,
    output_tokens: i64,
    cached_tokens: i64,
    thoughts_tokens: i64,
    total_tokens: i64,
    duration_ms: i64,
}
#[derive(Default, Serialize)]
struct TokenSums {
    input: i64,
    output: i64,
    cached: i64,
    thoughts: i64,
    total: i64,
}
#[derive(Default, Serialize)]
struct SeriesSums {
    calls: i64,
    tokens: i64,
    errors: i64,
    duration_ms: i64,
}
/// Model call counts and summed usage in a chart bucket.
#[derive(Default, Serialize)]
pub struct LlmBucket {
    time: String,
    statuses: BTreeMap<String, i64>,
    total: i64,
    tokens: TokenSums,
    duration_ms: i64,
    series: Option<BTreeMap<String, SeriesSums>>,
}
impl LlmBucket {
    fn add(&mut self, row: LlmBucketRow) {
        *self.statuses.entry(row.status.clone()).or_default() += row.count;
        self.total += row.count;
        self.tokens.input += row.input_tokens;
        self.tokens.output += row.output_tokens;
        self.tokens.cached += row.cached_tokens;
        self.tokens.thoughts += row.thoughts_tokens;
        self.tokens.total += row.total_tokens;
        self.duration_ms += row.duration_ms;
        if let Some(series) = &mut self.series {
            let sums = series.entry(row.series).or_default();
            sums.calls += row.count;
            sums.tokens += row.total_tokens + row.thoughts_tokens;
            sums.errors += if row.status == "error" { row.count } else { 0 };
            sums.duration_ms += row.duration_ms;
        }
    }
}

impl PgStore {
    /// Aggregate audit counts on the database side by UTC day and action.
    /// # Errors
    /// Propagates PostgreSQL and timestamp conversion errors.
    pub async fn audit_log_stats(
        &self,
        schema: &Schema<'_>,
        bank_id: &str,
        window: &StatsWindow,
        action: Option<&str>,
    ) -> Result<Vec<AuditBucket>> {
        let mut query = QueryBuilder::new(format!(
            "SELECT date_trunc('{}',started_at,'UTC') AS bucket,action,count(*) AS count FROM {}",
            window.trunc,
            schema.qualify("audit_log")
        ));
        bank(&mut query, bank_id);
        query.push(" AND started_at >= ").push_bind(window.start);
        equal(&mut query, "action", action.filter(|s| !s.is_empty()));
        query.push(" GROUP BY bucket,action ORDER BY bucket ASC");
        let rows: Vec<AuditBucketRow> = query
            .build_query_as()
            .fetch_all(self.pool())
            .await
            .map_err(db)?;
        let mut buckets = BTreeMap::<String, AuditBucket>::new();
        for row in rows {
            let time = row.bucket.isoformat()?;
            let bucket = buckets.entry(time.clone()).or_insert_with(|| AuditBucket {
                time,
                ..Default::default()
            });
            bucket.total += row.count;
            bucket.actions.insert(row.action, row.count);
        }
        Ok(buckets.into_values().collect())
    }
    /// Aggregate model calls and token usage by UTC bucket, status and optional series.
    /// # Errors
    /// Propagates PostgreSQL and timestamp conversion errors.
    pub async fn llm_request_stats(
        &self,
        schema: &Schema<'_>,
        bank_id: &str,
        window: &StatsWindow,
        operation: Option<&str>,
        kind: Option<CallType>,
        split: Option<StatsSplit>,
    ) -> Result<Vec<LlmBucket>> {
        let series = split.map_or("''".to_owned(), |split| {
            format!("COALESCE({},'unknown')", split.column())
        });
        let mut query = QueryBuilder::new(format!(
            "SELECT date_trunc('{}',started_at,'UTC') AS bucket,status,{series} AS series,count(*) AS count, COALESCE(sum(input_tokens),0) AS input_tokens, COALESCE(sum(output_tokens),0) AS output_tokens,COALESCE(sum(cached_tokens),0) AS cached_tokens,COALESCE(sum(thoughts_tokens),0) AS thoughts_tokens,COALESCE(sum(total_tokens),0) AS total_tokens,COALESCE(sum(duration_ms),0) AS duration_ms FROM {}",
            window.trunc,
            schema.qualify("llm_requests")
        ));
        bank(&mut query, bank_id);
        query.push(" AND started_at >= ").push_bind(window.start);
        equal(&mut query, "operation", operation.filter(|s| !s.is_empty()));
        if let Some(kind) = kind {
            query.push(" AND ").push(kind.predicate());
        }
        query.push(" GROUP BY bucket,status,series ORDER BY bucket ASC");
        let rows: Vec<LlmBucketRow> = query
            .build_query_as()
            .fetch_all(self.pool())
            .await
            .map_err(db)?;
        let mut buckets = BTreeMap::<String, LlmBucket>::new();
        for row in rows {
            let time = row.bucket.isoformat()?;
            let bucket = buckets.entry(time.clone()).or_insert_with(|| LlmBucket {
                time,
                series: split.map(|_| BTreeMap::new()),
                ..Default::default()
            });
            bucket.add(row);
        }
        Ok(buckets.into_values().collect())
    }
}
