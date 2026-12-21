//! Bounded, bank-scoped browse projections for the API.

use hs_core::{Error, Result, time::parse_iso, types::FactType};
use jiff::tz::TimeZone;
use serde::{Serialize, Serializer};
use serde_json::Value;
use sqlx::{
    Connection, FromRow, PgConnection, Postgres, QueryBuilder, Row, postgres::PgRow,
    types::time::OffsetDateTime,
};
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

use crate::{PgStore, Schema, db, tags::TagFilter, to_pg_time};

/// A browse response with the exact number of records matching the filters.
#[derive(Debug)]
pub struct BrowsePage<T = Value> {
    pub items: Vec<T>,
    pub total: i64,
}

/// SQL timestamp used exclusively in HTTP read projections.
#[derive(Clone, Copy, Debug, sqlx::Type)]
#[sqlx(transparent)]
pub struct BrowseTimestamp(OffsetDateTime);

impl BrowseTimestamp {
    /// Format the stored timestamp with the HTTP UTC offset convention.
    /// # Errors
    /// Returns a timestamp outside the domain representation.
    pub fn isoformat(self) -> Result<String> {
        Ok(hs_core::time::isoformat_utc(crate::from_pg_time(self.0)?))
    }
}

impl Serialize for BrowseTimestamp {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.isoformat().map_err(serde::ser::Error::custom)?)
    }
}

#[allow(clippy::ref_option)] // Serde supplies a field reference.
fn date_or_empty<S: Serializer>(
    date: &Option<BrowseTimestamp>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    if let Some(date) = date {
        date.serialize(serializer)
    } else {
        serializer.serialize_str("")
    }
}

/// Public memory listing projection; internal source details use a separate lookup.
#[derive(Debug, Serialize, FromRow)]
pub struct MemoryListRow {
    pub id: Uuid,
    pub text: String,
    pub context: String,
    #[serde(serialize_with = "date_or_empty")]
    pub date: Option<BrowseTimestamp>,
    pub fact_type: String,
    pub document_id: Option<String>,
    pub chunk_id: Option<String>,
    pub mentioned_at: Option<BrowseTimestamp>,
    pub occurred_start: Option<BrowseTimestamp>,
    pub occurred_end: Option<BrowseTimestamp>,
    pub entities: String,
    pub proof_count: Option<i32>,
    pub tags: Vec<String>,
    pub metadata: Value,
    pub consolidated_at: Option<BrowseTimestamp>,
    pub consolidation_failed_at: Option<BrowseTimestamp>,
    pub edited_at: Option<BrowseTimestamp>,
    pub updated_at: BrowseTimestamp,
    pub source_memory_ids: Vec<Uuid>,
    pub state: String,
    pub invalidation_reason: Option<String>,
    pub invalidated_at: Option<BrowseTimestamp>,
}

/// Public document listing projection.
#[derive(Debug, Serialize, FromRow)]
pub struct DocumentListRow {
    pub id: String,
    pub bank_id: String,
    pub content_hash: Option<String>,
    pub created_at: BrowseTimestamp,
    pub updated_at: BrowseTimestamp,
    pub text_length: i32,
    pub retain_params: Option<Value>,
    pub document_metadata: Option<Value>,
    pub tags: Vec<String>,
    pub memory_unit_count: i64,
    pub matched_fields: Vec<String>,
}

/// Public chunk page projection.
#[derive(Debug, Serialize, FromRow)]
pub struct ChunkListRow {
    pub chunk_id: String,
    pub document_id: String,
    pub bank_id: String,
    pub chunk_index: i32,
    pub chunk_text: String,
    pub created_at: BrowseTimestamp,
    #[sqlx(skip)]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Value>,
}

/// Public entity page projection, including scoped mention data.
#[derive(Debug, Serialize, FromRow)]
pub struct EntityListRow {
    pub id: Uuid,
    pub canonical_name: String,
    pub entity_kind: String,
    pub metadata: Value,
    pub mention_count: i64,
    pub first_seen: Option<BrowseTimestamp>,
    pub last_seen: Option<BrowseTimestamp>,
}

pub(crate) fn decode_counted_page<T>(
    rows: &[PgRow],
    mut decode: impl FnMut(&PgRow) -> Result<T>,
) -> Result<BrowsePage<T>> {
    let total = rows
        .first()
        .map_or(Ok(0), |row| row.try_get("total").map_err(db))?;
    let items = rows
        .iter()
        .filter_map(|row| match row.try_get::<bool, _>("present") {
            Ok(true) => Some(decode(row)),
            Ok(false) => None,
            Err(error) => Some(Err(db(error))),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(BrowsePage { items, total })
}
fn counted_page<T: for<'r> FromRow<'r, PgRow>>(rows: &[PgRow]) -> Result<BrowsePage<T>> {
    decode_counted_page(rows, |row| T::from_row(row).map_err(db))
}

/// Memory browse filters (including the archive and time axis).
#[derive(Debug, Default)]
pub struct MemoryBrowse {
    pub graph: bool,
    pub fact_type: Option<FactType>,
    pub q: Option<String>,
    pub consolidation_state: Option<ConsolidationState>,
    pub invalidated: bool,
    pub document_id: Option<String>,
    pub chunk_id: Option<String>,
    pub entity_id: Option<Uuid>,
    pub tags: TagFilter,
    pub time: Option<(MemoryTimeField, TimeBounds)>,
}

/// Valid consolidation filters for memory browsing.
#[derive(Clone, Copy, Debug)]
pub enum ConsolidationState {
    Pending,
    Done,
    Failed,
}
impl std::str::FromStr for ConsolidationState {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "pending" => Ok(Self::Pending),
            "done" => Ok(Self::Done),
            "failed" => Ok(Self::Failed),
            _ => Err(Error::BadRequest(format!(
                "Invalid consolidation_state: {value}"
            ))),
        }
    }
}

/// Supported timestamp axes for memory browsing.
#[derive(Clone, Copy, Debug)]
pub enum MemoryTimeField {
    Created,
    Updated,
    Mentioned,
    OccurredStart,
    OccurredEnd,
}
impl MemoryTimeField {
    const fn column(self) -> &'static str {
        match self {
            Self::Created => "created_at",
            Self::Updated => "updated_at",
            Self::Mentioned => "mentioned_at",
            Self::OccurredStart => "occurred_start",
            Self::OccurredEnd => "occurred_end",
        }
    }
}
impl std::str::FromStr for MemoryTimeField {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "created_at" => Ok(Self::Created),
            "updated_at" => Ok(Self::Updated),
            "mentioned_at" => Ok(Self::Mentioned),
            "occurred_start" => Ok(Self::OccurredStart),
            "occurred_end" => Ok(Self::OccurredEnd),
            _ => Err(Error::BadRequest(format!("Invalid time_field: {value}"))),
        }
    }
}

/// Parsed half-open timestamp bounds shared by browse queries.
#[derive(Clone, Copy, Debug, Default)]
pub struct TimeBounds {
    start: Option<OffsetDateTime>,
    end: Option<OffsetDateTime>,
}
impl TimeBounds {
    /// Parse both values and validate their ordering.
    /// # Errors
    /// Returns malformed timestamps or an invalid range.
    pub fn parse(start: Option<&str>, end: Option<&str>) -> Result<Self> {
        let start = start.map(parse_bound).transpose()?;
        let end = end.map(parse_bound).transpose()?;
        if start.zip(end).is_some_and(|(start, end)| start >= end) {
            return Err(Error::BadRequest(
                "start_date must be before end_date".into(),
            ));
        }
        Ok(Self { start, end })
    }

    fn push_sql(self, sql: &mut QueryBuilder<Postgres>, column: &str) {
        sql.push(" AND ").push(column).push(" IS NOT NULL");
        if let Some(start) = self.start {
            sql.push(" AND ").push(column).push(" >= ").push_bind(start);
        }
        if let Some(end) = self.end {
            sql.push(" AND ").push(column).push(" < ").push_bind(end);
        }
    }
}

fn parse_bound(value: &str) -> Result<OffsetDateTime> {
    to_pg_time(parse_iso(value, &TimeZone::UTC)?)
}

/// Document ordering includes the legacy default's second timestamp tie-breaker.
#[derive(Clone, Copy, Debug, Default)]
pub enum DocumentOrder {
    #[default]
    Default,
    Created,
    Updated,
}
impl DocumentOrder {
    /// Field used to form the continuation cursor.
    #[must_use]
    pub const fn column(self) -> &'static str {
        match self {
            Self::Created => "created_at",
            Self::Default | Self::Updated => "updated_at",
        }
    }
    /// Whether the legacy two-timestamp ordering applies.
    #[must_use]
    pub const fn is_default(self) -> bool {
        matches!(self, Self::Default)
    }
}
impl std::str::FromStr for DocumentOrder {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "created_at" => Ok(Self::Created),
            "updated_at" => Ok(Self::Updated),
            _ => Err(Error::BadRequest(format!("Invalid time_field: {value}"))),
        }
    }
}

/// Validated document continuation coordinates.
#[derive(Debug)]
pub struct DocumentAfter {
    first: OffsetDateTime,
    second: Option<OffsetDateTime>,
    id: String,
}
impl DocumentAfter {
    /// Validate the persisted cursor coordinate count and parse its timestamps.
    /// # Errors
    /// Returns a malformed cursor or incompatible order.
    pub fn parse(keys: Vec<String>, order: DocumentOrder) -> Result<Self> {
        let expected = if order.is_default() { 3 } else { 2 };
        if keys.len() != expected {
            return Err(Error::BadRequest(
                "Invalid cursor: it belongs to a listing with a different time_field".into(),
            ));
        }
        let first = parse_bound(&keys[0])?;
        let second = if order.is_default() {
            Some(parse_bound(&keys[1])?)
        } else {
            None
        };
        let id = keys.into_iter().last().unwrap_or_default();
        Ok(Self { first, second, id })
    }

    fn push_sql(&self, sql: &mut QueryBuilder<Postgres>, order: DocumentOrder) {
        let axis = order.column();
        sql.push(format!(" WHERE d.{axis}<="))
            .push_bind(self.first)
            .push(format!(" AND (d.{axis}<"))
            .push_bind(self.first)
            .push(format!(" OR (d.{axis}="))
            .push_bind(self.first)
            .push(" AND (");
        if let Some(second) = self.second {
            sql.push("d.created_at<")
                .push_bind(second)
                .push(" OR (d.created_at=")
                .push_bind(second)
                .push(" AND ");
        }
        sql.push("d.id>").push_bind(&self.id);
        if self.second.is_some() {
            sql.push(")");
        }
        sql.push(")))");
    }
}

/// Document browse filters.
#[derive(Debug, Default)]
pub struct DocumentBrowse {
    pub after: Option<DocumentAfter>,
    pub prior_total: Option<i64>,
    pub q: Option<String>,
    pub tags: TagFilter,
    pub order: DocumentOrder,
    pub bounds: TimeBounds,
}

fn pagination(offset: i64, limit: i64, maximum: i64) -> Result<(i64, i64)> {
    if offset < 0 || limit < 0 {
        return Err(Error::BadRequest("Invalid page offset or size".into()));
    }
    Ok((offset, limit.min(maximum)))
}

fn memory_entities(schema: &Schema<'_>, archived: bool) -> String {
    let entities = schema.qualify("entities");
    let links = schema.qualify("unit_entities");
    let units = schema.qualify("memory_units");
    if archived {
        format!("FROM {entities} e WHERE e.bank_id=m.bank_id AND e.id=ANY(m.entity_ids)")
    } else {
        format!("FROM (
             SELECT ue.entity_id FROM {links} ue WHERE ue.unit_id=m.id
             UNION
             SELECT ue.entity_id FROM {units} src JOIN {links} ue ON ue.unit_id=src.id
             WHERE m.fact_type='observation' AND NOT EXISTS(SELECT 1 FROM {links} direct WHERE direct.unit_id=m.id)
               AND src.id=ANY(m.source_memory_ids) AND src.bank_id=m.bank_id
               AND (src.tags @> m.tags OR src.tags <@ m.tags)
          ) ids JOIN {entities} e ON e.id=ids.entity_id WHERE e.bank_id=m.bank_id")
    }
}

fn push_detail_attachments(
    sql: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    scope: &TagFilter,
    include: bool,
) -> Result<()> {
    if include {
        sql.push(
            ", (SELECT coalesce(jsonb_agg(to_jsonb(a) ORDER BY a.short_id),'[]'::jsonb)
            FROM (SELECT DISTINCT ON (a.short_id) a.* FROM (",
        );
        crate::files::push_fact_attachment_matches(sql, s, Some(scope))?;
        sql.push(") a ORDER BY a.short_id,a.document_id,a.attachment_hash) a) AS attachments");
    }
    Ok(())
}

fn memory_projection(schema: &Schema<'_>, archived: bool) -> String {
    let entity_predicate = memory_entities(schema, archived);
    let archive_fields = if archived {
        "'state','invalidated','invalidation_reason',m.invalidation_reason,'invalidated_at',m.invalidated_at"
    } else {
        "'state','valid','invalidation_reason',NULL,'invalidated_at',NULL"
    };
    format!("jsonb_build_object(
        'id',m.id,'text',m.text,'context',coalesce(m.context,''),'date',coalesce(to_jsonb(m.event_date)#>>'{{}}',''),
        'fact_type',m.fact_type,'document_id',m.document_id,'chunk_id',m.chunk_id,
        'mentioned_at',m.mentioned_at,'occurred_start',m.occurred_start,'occurred_end',m.occurred_end,
        'entities',coalesce((SELECT jsonb_agg(e.canonical_name ORDER BY e.canonical_name,e.id) {entity_predicate}),'[]'::jsonb),
        'proof_count',m.proof_count,'tags',m.tags,'metadata',m.metadata,'consolidated_at',m.consolidated_at,
        'consolidation_failed_at',m.consolidation_failed_at,'edited_at',m.edited_at,'updated_at',m.updated_at,
        'created_at',m.created_at,'source_memory_ids',coalesce(m.source_memory_ids,ARRAY[]::uuid[]),
        'observation_scopes',m.observation_scopes,{archive_fields})")
}

fn memory_filters(
    sql: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    q: &MemoryBrowse,
    units: &str,
) -> Result<()> {
    if let Some(fact) = q.fact_type {
        sql.push(" AND m.fact_type=").push_bind(fact.as_str());
    }
    if let Some(query) = q.q.as_deref().filter(|query| !query.is_empty()) {
        sql.push(" AND (strpos(lower(m.text),lower(")
            .push_bind(query)
            .push("))>0 OR strpos(lower(coalesce(m.context,'')),lower(")
            .push_bind(query)
            .push("))>0)");
    }
    if let Some(state) = q.consolidation_state {
        sql.push(" AND m.fact_type IN ('world','experience') AND ")
            .push(match state {
                ConsolidationState::Failed => "m.consolidation_failed_at IS NOT NULL",
                ConsolidationState::Pending => {
                    "m.consolidated_at IS NULL AND m.consolidation_failed_at IS NULL"
                }
                ConsolidationState::Done => "m.consolidated_at IS NOT NULL",
            });
    }
    if let Some(id) = &q.document_id {
        sql.push(" AND (m.document_id=").push_bind(id);
        if q.graph && !q.invalidated {
            sql.push(format!(" OR (m.fact_type='observation' AND EXISTS(SELECT 1 FROM {units} src WHERE src.id=ANY(m.source_memory_ids) AND src.bank_id=m.bank_id AND src.document_id=")).push_bind(id).push("))");
        }
        sql.push(")");
    }
    if let Some(id) = &q.chunk_id {
        sql.push(" AND (m.chunk_id=").push_bind(id);
        if q.graph && !q.invalidated {
            sql.push(format!(" OR (m.fact_type='observation' AND EXISTS(SELECT 1 FROM {units} src WHERE src.id=ANY(m.source_memory_ids) AND src.bank_id=m.bank_id AND src.chunk_id=")).push_bind(id).push("))");
        }
        sql.push(")");
    }
    if let Some(id) = q.entity_id {
        if q.invalidated {
            sql.push(" AND false");
        } else {
            sql.push(format!(
                " AND EXISTS(SELECT 1 FROM {} ue WHERE ue.unit_id=m.id AND ue.entity_id=",
                s.qualify("unit_entities")
            ))
            .push_bind(id)
            .push(")");
        }
    }
    q.tags.push_sql(sql, "m.tags")?;
    Ok(())
}

fn memory_page_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    q: &'a MemoryBrowse,
    offset: i64,
    limit: i64,
) -> Result<(QueryBuilder<Postgres>, String, String)> {
    let (offset, limit) = pagination(offset, limit, 5000)?;
    let units = s.qualify(if q.invalidated {
        "invalidated_memory_units"
    } else {
        "memory_units"
    });
    let axis = q.time.map(|(field, _)| field.column());
    let order = axis.map_or_else(
        || {
            if q.graph {
                "m.mentioned_at DESC NULLS LAST,m.event_date DESC,m.id".to_owned()
            } else {
                "m.mentioned_at DESC NULLS LAST,m.created_at DESC,m.id".to_owned()
            }
        },
        |field| format!("m.{field} DESC,m.id"),
    );
    let mut sql = QueryBuilder::new(format!(
        "WITH filtered AS NOT MATERIALIZED (SELECT m.id,m.mentioned_at,m.created_at,m.updated_at,m.occurred_start,m.occurred_end,m.event_date FROM {units} m WHERE m.bank_id="
    ));
    sql.push_bind(bank);
    memory_filters(&mut sql, s, q, &units)?;
    if let Some((field, bounds)) = q.time {
        bounds.push_sql(&mut sql, &format!("m.{}", field.column()));
    }
    sql.push(format!(
        "), page AS (SELECT m.* FROM filtered m ORDER BY {order} LIMIT "
    ))
    .push_bind(limit)
    .push(" OFFSET ")
    .push_bind(offset);
    sql.push(")");
    Ok((sql, units, order))
}

type SourceSummaries = BTreeMap<Uuid, Value>;

/// Read history and its current source IDs from the same snapshot.
pub struct ObservationHistoryRead {
    pub current_sources: Vec<Uuid>,
    pub entries: Vec<Value>,
    pub sources: BTreeMap<Uuid, Value>,
}

#[cfg(test)]
type MemoryAttachments = BTreeMap<Uuid, Vec<crate::StoredAttachment>>;

#[cfg(test)]
type AttachedMemoryDetailRow = (
    bool,
    Uuid,
    Vec<Uuid>,
    Value,
    sqlx::types::Json<Vec<crate::StoredAttachment>>,
);

/// A direct memory lookup with active source summaries.
pub struct MemoryDetailRead {
    pub items: Vec<(Uuid, Vec<Uuid>, Value)>,
    pub sources: BTreeMap<Uuid, Value>,
}

fn memory_detail_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    ids: &'a [Uuid],
    scope: &'a TagFilter,
    attachments: bool,
) -> Result<QueryBuilder<Postgres>> {
    let units = s.qualify("memory_units");
    let archived = s.qualify("invalidated_memory_units");
    let current = memory_projection(s, false);
    let invalid = memory_projection(s, true);
    let mut query = QueryBuilder::new(format!(
        "WITH live AS MATERIALIZED (SELECT m.id,coalesce(m.source_memory_ids,ARRAY[]::uuid[]) AS sources,{current} AS value"
    ));
    push_detail_attachments(&mut query, s, scope, attachments)?;
    query
        .push(format!(" FROM {units} m WHERE m.bank_id="))
        .push_bind(bank)
        .push(" AND m.id=ANY(")
        .push_bind(ids)
        .push(")");
    scope.push_sql(&mut query, "m.tags")?;
    query
        .push("), missing AS (SELECT unnest(")
        .push_bind(ids)
        .push("::uuid[]) AS id EXCEPT SELECT id FROM ");
    if scope.is_active() {
        // A hidden current memory still takes precedence over its archived
        // version. Only genuinely absent IDs can fall back to the archive.
        query
            .push(&units)
            .push(" WHERE bank_id=")
            .push_bind(bank)
            .push(" AND id=ANY(")
            .push_bind(ids)
            .push(")");
    } else {
        query.push("live");
    }
    query.push("), found AS MATERIALIZED (SELECT * FROM live UNION ALL SELECT m.id,coalesce(m.source_memory_ids,ARRAY[]::uuid[]),");
    query.push(invalid);
    push_detail_attachments(&mut query, s, scope, attachments)?;
    query
        .push(format!(
            " FROM missing JOIN {archived} m ON m.id=missing.id AND m.bank_id="
        ))
        .push_bind(bank);
    scope.push_sql(&mut query, "m.tags")?;
    query.push("), source_ids AS (SELECT DISTINCT unnest(sources) AS id FROM found) SELECT false,id,sources,value");
    if attachments {
        query.push(",attachments");
    }
    query.push(" FROM found UNION ALL SELECT true,m.id,ARRAY[]::uuid[],jsonb_build_object('id',m.id,'text',m.text,'type',m.fact_type,'context',coalesce(m.context,''),'occurred_start',m.occurred_start,'mentioned_at',m.mentioned_at)");
    if attachments {
        query.push(",'[]'::jsonb");
    }
    query
        .push(format!(
            " FROM source_ids JOIN {units} m ON m.id=source_ids.id AND m.bank_id="
        ))
        .push_bind(bank);
    scope.push_sql(&mut query, "m.tags")?;
    Ok(query)
}

fn decode_memory_details(
    rows: Vec<(bool, Uuid, Vec<Uuid>, Value)>,
    count: usize,
    scope: &TagFilter,
) -> MemoryDetailRead {
    let mut items = Vec::with_capacity(count);
    let mut sources = BTreeMap::new();
    for (is_source, id, source_ids, value) in rows {
        if is_source {
            sources.insert(id, value);
        } else {
            items.push((id, source_ids, value));
        }
    }
    if scope.is_active() {
        for (_, ids, value) in &mut items {
            ids.retain(|id| sources.contains_key(id));
            value["source_memory_ids"] = serde_json::json!(ids);
        }
    }
    MemoryDetailRead { items, sources }
}

async fn source_summaries(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[Uuid],
    scope: &TagFilter,
) -> Result<SourceSummaries> {
    let mut sources = BTreeMap::new();
    let table = s.qualify("memory_units");
    for chunk in ids.chunks(1000) {
        let mut sql = QueryBuilder::new(format!(
            "SELECT id,jsonb_build_object('id',id,'text',text,'type',fact_type,'context',coalesce(context,''),'occurred_start',occurred_start,'mentioned_at',mentioned_at) FROM {table} WHERE bank_id="
        ));
        sql.push_bind(bank)
            .push(" AND id=ANY(")
            .push_bind(chunk)
            .push(")");
        scope.push_sql(&mut sql, "tags")?;
        let rows: Vec<(Uuid, Value)> = sql
            .build_query_as()
            .fetch_all(&mut *conn)
            .await
            .map_err(db)?;
        sources.extend(rows);
    }
    Ok(sources)
}

impl PgStore {
    /// Read the matching page without serializing rows into an intermediate JSON aggregate.
    /// # Errors
    /// Returns invalid filters and PostgreSQL errors.
    pub async fn browse_memories(
        &self,
        s: &Schema<'_>,
        bank: &str,
        q: &MemoryBrowse,
        offset: i64,
        limit: i64,
    ) -> Result<BrowsePage<MemoryListRow>> {
        let (mut sql, units, order) = memory_page_query(s, bank, q, offset, limit)?;
        let entities = memory_entities(s, q.invalidated);
        let archive = if q.invalidated {
            "'invalidated'::text AS state,m.invalidation_reason,m.invalidated_at"
        } else {
            "'valid'::text AS state,NULL::text AS invalidation_reason,NULL::timestamptz AS invalidated_at"
        };
        sql.push(format!(" SELECT counts.total,p.id IS NOT NULL AS present,
            m.id,m.text,coalesce(m.context,'') AS context,m.event_date AS date,m.fact_type,m.document_id,m.chunk_id,
            m.mentioned_at,m.occurred_start,m.occurred_end,coalesce((SELECT string_agg(e.canonical_name,', ' ORDER BY e.canonical_name,e.id) {entities}),'') AS entities,
            m.proof_count,m.tags,m.metadata,m.consolidated_at,m.consolidation_failed_at,m.edited_at,m.updated_at,
            coalesce(m.source_memory_ids,ARRAY[]::uuid[]) AS source_memory_ids,{archive}
            FROM (SELECT count(*) AS total FROM filtered) counts LEFT JOIN page p ON true
            LEFT JOIN {units} m ON m.id=p.id AND m.bank_id=")).push_bind(bank)
            .push(format!(" ORDER BY {}",order.replace("m.","p.")));
        let rows = sql
            .build()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        counted_page(&rows)
    }

    /// Read graph memories and their source-linked edges in one statement snapshot.
    /// # Errors
    /// Returns invalid filters and PostgreSQL errors.
    pub async fn browse_memory_graph(
        &self,
        s: &Schema<'_>,
        bank: &str,
        q: &MemoryBrowse,
        limit: i64,
    ) -> Result<(BrowsePage, Vec<Value>)> {
        let (mut sql, units, order) = memory_page_query(s, bank, q, 0, limit)?;
        let links = s.qualify("memory_links");
        let entities = s.qualify("entities");
        let projection = memory_projection(s, false);
        sql.push(format!(", graph_ids AS (SELECT id FROM page UNION
            SELECT unnest(m.source_memory_ids) FROM page p JOIN {units} m ON m.id=p.id AND m.bank_id=")).push_bind(bank);
        sql.push(format!("), edges AS (
            SELECT l.weight,l.from_unit_id,l.to_unit_id,l.link_type,
                jsonb_build_object('data',jsonb_build_object(
                    'id', l.from_unit_id::text||'-'||l.to_unit_id::text||'-'||l.link_type,
                    'source',l.from_unit_id,'target',l.to_unit_id,'linkType',l.link_type,'weight',l.weight,
                    'entityName',coalesce(e.canonical_name,''))) AS value
              FROM {links} l LEFT JOIN {entities} e ON e.id=l.entity_id AND e.bank_id=l.bank_id
              WHERE l.bank_id=")).push_bind(bank);
        sql.push(format!(" AND l.from_unit_id IN (SELECT id FROM graph_ids)
              AND l.to_unit_id IN (SELECT id FROM graph_ids)
              ORDER BY l.weight DESC,l.from_unit_id,l.to_unit_id,l.link_type LIMIT 10000
            ) SELECT coalesce(jsonb_agg({projection} ORDER BY {}),'[]'::jsonb),
            (SELECT count(*) FROM filtered),
            (SELECT coalesce(jsonb_agg(value ORDER BY weight DESC,from_unit_id,to_unit_id,link_type),'[]'::jsonb) FROM edges)
            FROM page p JOIN {units} m ON m.id=p.id AND m.bank_id=", order.replace("m.","p."))).push_bind(bank);
        let (items, total, edges): (
            sqlx::types::Json<Vec<Value>>,
            i64,
            sqlx::types::Json<Vec<Value>>,
        ) = sql
            .build_query_as()
            .fetch_one(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        Ok((
            BrowsePage {
                items: items.0,
                total,
            },
            edges.0,
        ))
    }

    /// Look up active memories by identity, falling back to their archived version.
    /// Source summaries are read from the same snapshot without full browse hydration.
    /// # Errors
    /// Propagates storage and decoding failures.
    pub async fn lookup_memories(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[Uuid],
    ) -> Result<MemoryDetailRead> {
        self.lookup_memories_scoped(s, bank, ids, &TagFilter::default())
            .await
    }

    /// Read only visible active or archived memories and their visible source summaries.
    /// # Errors
    /// Propagates invalid filters and database failures.
    pub async fn lookup_memories_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[Uuid],
        scope: &TagFilter,
    ) -> Result<MemoryDetailRead> {
        if ids.is_empty() {
            return Ok(MemoryDetailRead {
                items: Vec::new(),
                sources: BTreeMap::new(),
            });
        }
        let mut query = memory_detail_query(s, bank, ids, scope, false)?;
        let rows = query
            .build_query_as()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        Ok(decode_memory_details(rows, ids.len(), scope))
    }

    // Paired benchmark comparator: attachment hydration inside the detail query
    // was substantially slower than separate set-based hydration.
    #[cfg(test)]
    pub(crate) async fn lookup_memories_with_attachments(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[Uuid],
        scope: &TagFilter,
    ) -> Result<(MemoryDetailRead, MemoryAttachments)> {
        let mut query = memory_detail_query(s, bank, ids, scope, true)?;
        let rows: Vec<AttachedMemoryDetailRow> = query
            .build_query_as()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        let mut attachments = BTreeMap::new();
        let rows = rows
            .into_iter()
            .map(|(is_source, id, sources, value, rows)| {
                if !rows.0.is_empty() {
                    attachments.insert(id, rows.0);
                }
                (is_source, id, sources, value)
            })
            .collect();
        Ok((decode_memory_details(rows, ids.len(), scope), attachments))
    }

    /// Read an observation and its history without a full detail lookup.
    /// # Errors
    /// Propagates storage and decoding failures.
    pub async fn observation_history_details(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
    ) -> Result<Option<ObservationHistoryRead>> {
        self.observation_history_details_scoped(s, bank, id, &TagFilter::default())
            .await
    }

    /// Read visible observation history and source summaries in a single snapshot.
    /// # Errors
    /// Propagates scope or database errors.
    pub async fn observation_history_details_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
        scope: &TagFilter,
    ) -> Result<Option<ObservationHistoryRead>> {
        let units = s.qualify("memory_units");
        let archived = s.qualify("invalidated_memory_units");
        let history = s.qualify("observation_history");
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let row: Option<(String,Vec<Uuid>,Option<Vec<String>>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "WITH live AS MATERIALIZED (SELECT fact_type,coalesce(source_memory_ids,ARRAY[]::uuid[]) AS sources,tags FROM {units} WHERE bank_id=$1 AND id=$2)
             SELECT * FROM live UNION ALL SELECT fact_type,coalesce(source_memory_ids,ARRAY[]::uuid[]),tags FROM {archived}
             WHERE bank_id=$1 AND id=$2 AND NOT EXISTS(SELECT 1 FROM live)")))
            .bind(bank).bind(id).fetch_optional(&mut *tx).await.map_err(db)?;
        let Some((kind, mut current_sources, tags)) = row else {
            return Ok(None);
        };
        if !scope.matches(tags.as_deref()) {
            return Ok(None);
        }
        let mut entries: Vec<Value> = if kind == "observation" {
            sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT content || jsonb_build_object('changed_at',changed_at) FROM {history}
                WHERE bank_id=$1 AND observation_id=$2 ORDER BY changed_at DESC,id DESC"
            )))
            .bind(bank)
            .bind(id)
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?
        } else {
            Vec::new()
        };
        let mut ids = BTreeSet::new();
        if !entries.is_empty() {
            ids.extend(current_sources.iter().copied());
            ids.extend(
                entries
                    .iter()
                    .filter_map(|entry| entry["new_source_memory_ids"].as_array())
                    .flatten()
                    .filter_map(Value::as_str)
                    .filter_map(|id| Uuid::parse_str(id).ok()),
            );
        }
        let sources = source_summaries(
            &mut tx,
            s,
            bank,
            &ids.into_iter().collect::<Vec<_>>(),
            scope,
        )
        .await?;
        if scope.is_active() {
            current_sources.retain(|id| sources.contains_key(id));
            for entry in &mut entries {
                for key in ["new_source_memory_ids", "previous_source_memory_ids"] {
                    if let Some(ids) = entry.get_mut(key).and_then(Value::as_array_mut) {
                        ids.retain(|id| {
                            id.as_str()
                                .and_then(|id| Uuid::parse_str(id).ok())
                                .is_some_and(|id| sources.contains_key(&id))
                        });
                    }
                }
            }
        }
        tx.commit().await.map_err(db)?;
        Ok(Some(ObservationHistoryRead {
            current_sources,
            entries,
            sources,
        }))
    }

    /// Browse document metadata without transferring the original source text.
    /// # Errors
    /// Returns invalid filters and PostgreSQL errors.
    pub async fn browse_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        q: &DocumentBrowse,
        offset: i64,
        limit: i64,
    ) -> Result<BrowsePage<DocumentListRow>> {
        let (offset, limit) = pagination(offset, limit, 1000)?;
        let docs = s.qualify("documents");
        let memories = s.qualify("memory_units");
        let axis = q.order.column();
        let time_filtered = !q.order.is_default();
        let order = if time_filtered {
            format!("d.{axis} DESC,d.id")
        } else {
            "d.updated_at DESC,d.created_at DESC,d.id".into()
        };
        let mut sql = QueryBuilder::new(format!(
            "WITH filtered AS NOT MATERIALIZED (SELECT d.id,d.created_at,d.updated_at FROM {docs} d WHERE d.bank_id="
        ));
        sql.push_bind(bank);
        if let Some(query) = q.q.as_deref().filter(|query| !query.is_empty()) {
            sql.push(" AND (strpos(lower(d.id),lower(")
                .push_bind(query)
                .push("))>0 OR strpos(lower(coalesce(d.original_text,'')),lower(")
                .push_bind(query)
                .push("))>0)");
        }
        q.tags.push_sql(&mut sql, "d.tags")?;
        if time_filtered {
            q.bounds.push_sql(&mut sql, &format!("d.{axis}"));
        }
        sql.push("), page AS (SELECT d.* FROM filtered d");
        if let Some(keys) = &q.after {
            keys.push_sql(&mut sql, q.order);
        }
        sql.push(format!(" ORDER BY {order} LIMIT "))
            .push_bind(limit)
            .push(" OFFSET ")
            .push_bind(if q.after.is_some() { 0 } else { offset });
        sql.push(") SELECT counts.total,p.id IS NOT NULL AS present,d.id,d.bank_id,d.content_hash,d.created_at,d.updated_at,
            coalesce(char_length(d.original_text),0) AS text_length,d.retain_params,d.retain_params->'metadata' AS document_metadata,d.tags,
            (SELECT count(*) FROM ").push(&memories).push(" m WHERE m.bank_id=d.bank_id AND m.document_id=d.id) AS memory_unit_count,");
        if let Some(query) = q.q.as_deref().filter(|query| !query.is_empty()) {
            sql.push("array_remove(ARRAY[CASE WHEN strpos(lower(d.id),lower(").push_bind(query).push("))>0 THEN 'id' END,CASE WHEN strpos(lower(coalesce(d.original_text,'')),lower(").push_bind(query).push("))>0 THEN 'original_text' END],NULL)");
        } else {
            sql.push("'{}'::text[]");
        }
        sql.push(" AS matched_fields FROM (SELECT ");
        if let Some(total) = q.prior_total {
            sql.push_bind(total);
        } else if q.q.as_ref().is_some_and(|q| !q.is_empty()) {
            sql.push("(SELECT count(*) FROM (SELECT 1 FROM filtered LIMIT 1001) matches)");
        } else {
            sql.push("(SELECT count(*) FROM filtered)");
        }
        sql.push(format!(" AS total) counts LEFT JOIN page p ON true LEFT JOIN {docs} d ON d.id=p.id AND d.bank_id="))
            .push_bind(bank).push(format!(" ORDER BY {}",order.replace("d.","p.")));
        let rows = sql
            .build()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        counted_page(&rows)
    }

    /// Read one page of a document's chunks without loading its other text.
    /// # Errors
    /// Returns invalid pagination or database errors.
    pub async fn browse_document_chunks(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        offset: i64,
        limit: i64,
    ) -> Result<Option<BrowsePage<ChunkListRow>>> {
        self.browse_document_chunks_scoped(s, bank, id, offset, limit, &TagFilter::default())
            .await
    }

    /// Browse chunks only if the containing document is visible in the same snapshot.
    /// # Errors
    /// Propagates invalid filters or storage errors.
    pub async fn browse_document_chunks_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        offset: i64,
        limit: i64,
        scope: &TagFilter,
    ) -> Result<Option<BrowsePage<ChunkListRow>>> {
        let (offset, limit) = pagination(offset, limit, 1000)?;
        let chunks = s.qualify("chunks");
        let docs = s.qualify("documents");
        let mut query = QueryBuilder::new(format!(
            "WITH visible AS MATERIALIZED (SELECT d.id,d.bank_id FROM {docs} d WHERE d.bank_id="
        ));
        query.push_bind(bank).push(" AND d.id=").push_bind(id);
        scope.push_sql(&mut query, "d.tags")?;
        query.push(format!("), all_chunks AS NOT MATERIALIZED (SELECT c.chunk_id,c.document_id,c.bank_id,c.chunk_index,c.chunk_text,c.created_at FROM {chunks} c JOIN visible d ON c.bank_id=d.bank_id AND c.document_id=d.id), page AS (SELECT * FROM all_chunks ORDER BY chunk_index LIMIT ")).push_bind(limit).push(" OFFSET ").push_bind(offset);
        query.push(") SELECT p.*,p.chunk_id IS NOT NULL AS present,c.total,c.document_exists FROM (SELECT (SELECT count(*) FROM all_chunks) AS total,EXISTS(SELECT 1 FROM visible) AS document_exists)c LEFT JOIN page p ON true ORDER BY p.chunk_index");
        let rows = query
            .build()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        let exists = rows
            .first()
            .map_or(Ok(false), |row| row.try_get("document_exists").map_err(db))?;
        exists.then(|| counted_page(&rows)).transpose()
    }

    /// Retrieve one chunk by its globally unique identifier.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn browse_chunk(
        &self,
        s: &Schema<'_>,
        id: &str,
    ) -> Result<Option<hs_core::types::Chunk>> {
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE chunk_id=$1",
            s.qualify("chunks")
        )))
        .bind(id)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        row.as_ref().map(crate::documents::decode_chunk).transpose()
    }

    /// Retrieve a chunk and its parent document tags in a single snapshot.
    /// # Errors
    /// Propagates storage and decoding failures.
    pub async fn browse_chunk_with_tags(
        &self,
        s: &Schema<'_>,
        id: &str,
    ) -> Result<Option<(hs_core::types::Chunk, Vec<String>)>> {
        let chunks = s.qualify("chunks");
        let docs = s.qualify("documents");
        let row = sqlx::query(sqlx::AssertSqlSafe(format!("SELECT c.*,coalesce(d.tags,ARRAY[]::varchar[]) AS document_tags FROM {chunks} c JOIN {docs} d ON d.bank_id=c.bank_id AND d.id=c.document_id WHERE c.chunk_id=$1"))).bind(id).fetch_optional(&mut *self.acquire().await?).await.map_err(db)?;
        row.as_ref()
            .map(|row| {
                Ok((
                    crate::documents::decode_chunk(row)?,
                    row.try_get("document_tags").map_err(db)?,
                ))
            })
            .transpose()
    }

    /// Paginated entity listing with tag visibility and exact count.
    /// # Errors
    /// Propagates invalid filter and PostgreSQL errors.
    pub async fn browse_entities(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        id: Option<Uuid>,
        offset: i64,
        limit: i64,
    ) -> Result<BrowsePage<EntityListRow>> {
        let (offset, limit) = pagination(offset, limit, 5000)?;
        let entities = s.qualify("entities");
        let mut sql = QueryBuilder::new("WITH ");
        visible_mentions(&mut sql, s, bank, tags, id)?;
        let dates = if tags.is_active() {
            "min(vm.seen_at) AS first_seen,max(vm.seen_at) AS last_seen"
        } else {
            "e.first_seen,e.last_seen"
        };
        sql.push(format!(", filtered AS (SELECT e.id,e.canonical_name,e.entity_kind,e.metadata,count(*) AS mention_count,{dates} FROM {entities} e JOIN visible_mentions vm ON vm.entity_id=e.id WHERE e.bank_id="));
        sql.push_bind(bank);
        if let Some(id) = id {
            sql.push(" AND e.id=").push_bind(id);
        }
        sql.push(" GROUP BY e.id,e.canonical_name,e.entity_kind,e.metadata");
        if !tags.is_active() {
            sql.push(",e.first_seen,e.last_seen");
        }
        sql.push("), page AS (SELECT * FROM filtered ORDER BY mention_count DESC,last_seen DESC,id LIMIT ").push_bind(limit).push(" OFFSET ").push_bind(offset);
        sql.push(") SELECT p.id,p.canonical_name,p.entity_kind,p.metadata,p.mention_count::bigint AS mention_count,p.first_seen,p.last_seen,
            p.id IS NOT NULL AS present,c.total FROM (SELECT count(*) AS total FROM filtered)c
            LEFT JOIN page p ON true ORDER BY p.mention_count DESC,p.last_seen DESC,p.id");
        let rows = sql
            .build()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        counted_page(&rows)
    }

    /// List unique tags with usage counts.
    /// # Errors
    /// Propagates invalid page and PostgreSQL errors.
    pub async fn browse_tags(
        &self,
        s: &Schema<'_>,
        bank: &str,
        mental_models: bool,
        q: Option<&str>,
        offset: i64,
        limit: i64,
    ) -> Result<BrowsePage> {
        self.browse_tags_scoped(
            s,
            bank,
            mental_models,
            q,
            offset,
            limit,
            &TagFilter::default(),
        )
        .await
    }

    /// List tags from rows visible to the supplied scope.
    /// # Errors
    /// Propagates invalid filters, pagination or storage failures.
    #[allow(clippy::too_many_arguments)] // Mirror the existing browse contract plus tag scope.
    pub async fn browse_tags_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        mental_models: bool,
        q: Option<&str>,
        offset: i64,
        limit: i64,
        scope: &TagFilter,
    ) -> Result<BrowsePage> {
        let (offset, limit) = pagination(offset, limit, 1000)?;
        let table = s.qualify(if mental_models {
            "mental_models"
        } else {
            "memory_units"
        });
        let mut sql = QueryBuilder::new(format!(
            "WITH counted AS (SELECT tag,count(*) AS count FROM {table},LATERAL (SELECT DISTINCT unnest(tags) AS tag) t WHERE bank_id="
        ));
        sql.push_bind(bank);
        scope.push_sql(&mut sql, "tags")?;
        if let Some(pattern) = q.filter(|pattern| !pattern.is_empty()) {
            let pattern = pattern
                .replace('\\', "\\\\")
                .replace('%', "\\%")
                .replace('_', "\\_")
                .replace('*', "%");
            sql.push(" AND tag ILIKE ").push_bind(pattern);
        }
        sql.push(" GROUP BY tag), page AS (SELECT * FROM counted ORDER BY count DESC,tag LIMIT ")
            .push_bind(limit)
            .push(" OFFSET ")
            .push_bind(offset);
        sql.push(") SELECT coalesce(jsonb_agg(to_jsonb(page) ORDER BY count DESC,tag),'[]'::jsonb),(SELECT count(*) FROM counted) FROM page");
        let (items, total): (sqlx::types::Json<Vec<Value>>, i64) = sql
            .build_query_as()
            .fetch_one(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        Ok(BrowsePage {
            items: items.0,
            total,
        })
    }

    /// Strongest entity cooccurrences, counting only scoped memories when requested.
    /// # Errors
    /// Propagates invalid filters and PostgreSQL errors.
    pub async fn browse_entity_graph(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        min_count: i64,
        limit: i64,
    ) -> Result<Vec<Value>> {
        let (_, limit) = pagination(0, limit, 5000)?;
        let entities = s.qualify("entities");
        let scope = tags.is_active();
        let mut sql = QueryBuilder::new("");
        if scope {
            sql.push("WITH ");
            visible_mentions(&mut sql, s, bank, tags, None)?;
            sql.push(", pairs AS (SELECT a.entity_id AS entity_id_1,b.entity_id AS entity_id_2,
                count(*) AS cooccurrence_count,max(a.seen_at) AS last_cooccurred
                FROM visible_mentions a JOIN visible_mentions b ON b.unit_id=a.unit_id AND b.entity_id>a.entity_id
                GROUP BY a.entity_id,b.entity_id HAVING count(*)>=").push_bind(min_count);
            sql.push(format!(
                "), selected AS (
                SELECT p.*,e1.canonical_name AS name_1,e2.canonical_name AS name_2 FROM pairs p
                JOIN {entities} e1 ON e1.id=p.entity_id_1 JOIN {entities} e2 ON e2.id=p.entity_id_2
                WHERE e1.bank_id="
            ))
            .push_bind(bank)
            .push(" AND e2.bank_id=")
            .push_bind(bank);
            sql.push(" ORDER BY p.cooccurrence_count DESC,p.last_cooccurred DESC,p.entity_id_1,p.entity_id_2 LIMIT ").push_bind(limit)
                .push("), selected_entities AS (SELECT entity_id_1 AS id FROM selected UNION SELECT entity_id_2 FROM selected),
                stats AS (SELECT entity_id,count(*) AS mention_count FROM visible_mentions JOIN selected_entities ON selected_entities.id=entity_id GROUP BY entity_id)
                SELECT jsonb_build_object('entity_id_1',p.entity_id_1,'entity_id_2',p.entity_id_2,'cooccurrence_count',p.cooccurrence_count,'last_cooccurred',p.last_cooccurred,
                 'name_1',p.name_1,'name_2',p.name_2,'mention_count_1',s1.mention_count,'mention_count_2',s2.mention_count)
                FROM selected p JOIN stats s1 ON s1.entity_id=p.entity_id_1 JOIN stats s2 ON s2.entity_id=p.entity_id_2
                ORDER BY p.cooccurrence_count DESC,p.last_cooccurred DESC,p.entity_id_1,p.entity_id_2");
        } else {
            sql.push(format!("SELECT jsonb_build_object('entity_id_1',p.entity_id_1,'entity_id_2',p.entity_id_2,
                'cooccurrence_count',p.cooccurrence_count,'last_cooccurred',p.last_cooccurred,
                'name_1',e1.canonical_name,'name_2',e2.canonical_name,'mention_count_1',e1.mention_count,'mention_count_2',e2.mention_count)
                FROM {} p JOIN {entities} e1 ON e1.id=p.entity_id_1 JOIN {entities} e2 ON e2.id=p.entity_id_2 WHERE e1.bank_id=",s.qualify("entity_cooccurrences")))
                .push_bind(bank).push(" AND e2.bank_id=").push_bind(bank)
                .push(" AND p.cooccurrence_count>=").push_bind(min_count)
                .push(" ORDER BY p.cooccurrence_count DESC,p.last_cooccurred DESC,p.entity_id_1,p.entity_id_2 LIMIT ").push_bind(limit);
        }
        sql.build_query_scalar()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)
    }
}

fn visible_mentions<'a>(
    sql: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    bank: &'a str,
    tags: &'a TagFilter,
    entity: Option<Uuid>,
) -> Result<()> {
    let units = s.qualify("memory_units");
    let links = s.qualify("unit_entities");
    // Detail reads use the entity posting index and source-array overlap index.
    // For whole-bank listing and co-occurrences, materialize visibility once.
    let materialized = if entity.is_some() {
        "NOT MATERIALIZED "
    } else {
        ""
    };
    sql.push(format!("visible AS {materialized}(SELECT id,fact_type,source_memory_ids,tags,coalesce(occurred_start,mentioned_at,event_date) AS seen_at FROM {units} m WHERE m.bank_id=")).push_bind(bank);
    tags.push_sql(sql, "m.tags")?;
    // Direct links are unique and inherited links exist only without direct ones.
    sql.push(format!("), visible_mentions AS (
        SELECT m.id AS unit_id,ue.entity_id,m.seen_at FROM visible m JOIN {links} ue ON ue.unit_id=m.id"));
    if let Some(entity) = entity {
        sql.push(" WHERE ue.entity_id=").push_bind(entity);
    }
    sql.push(format!(" UNION ALL
        SELECT DISTINCT m.id,ue.entity_id,m.seen_at FROM visible m JOIN {units} src ON src.id=ANY(m.source_memory_ids) AND src.bank_id=")).push_bind(bank);
    sql.push(format!(
        " JOIN {links} ue ON ue.unit_id=src.id WHERE m.fact_type='observation'
        AND (src.tags @> m.tags OR src.tags <@ m.tags)
        AND NOT EXISTS(SELECT 1 FROM {links} direct WHERE direct.unit_id=m.id)"
    ));
    if let Some(entity) = entity {
        sql.push(" AND ue.entity_id=").push_bind(entity);
        sql.push(format!(
            " AND m.source_memory_ids && ARRAY(SELECT unit_id FROM {links} WHERE entity_id="
        ))
        .push_bind(entity)
        .push(")");
    }
    sql.push(")");
    Ok(())
}

#[cfg(test)]
#[path = "http_reads_bench.rs"]
mod pass1_bench;
