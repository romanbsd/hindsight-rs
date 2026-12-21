use futures_util::TryStreamExt;
use hs_core::{
    Error, RequestContext, Result,
    types::{Directive, MemoryId, MentalModel},
};
use jiff::Timestamp;
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use sqlx::{Connection, PgConnection, Postgres, QueryBuilder, Row, postgres::PgRow, types::Json};
use std::collections::{HashMap, VecDeque};
use uuid::Uuid;

use crate::{
    Page, Paged, PgStore, PgTx, Schema, db,
    tags::TagFilter,
    types::{json, moment, optional_json, optional_moment, to_pg_time},
};

/// Only the persisted fields needed to plan a model edit or refresh. The
/// revision protects the plan while provider work runs outside the bank lock.
#[derive(Debug)]
pub struct ModelPlan {
    pub id: String,
    pub bank_id: String,
    pub revision: Uuid,
    pub bank_identity: Uuid,
    pub name: String,
    pub source_query: String,
    pub content: String,
    pub has_embedding: bool,
    pub tags: Option<Vec<String>>,
    pub max_tokens: i32,
    pub trigger: serde_json::Value,
    pub structured_content: Option<serde_json::Value>,
    pub last_refreshed_source_query: Option<String>,
    pub last_refreshed_at: Timestamp,
    pub last_memory_seen_at: Option<Timestamp>,
    pub based_on: Option<serde_json::Value>,
    pub citation_ids: Vec<MemoryId>,
    pub structured_output: Option<serde_json::Value>,
}

/// Small projection for deciding whether an automatic refresh should wait.
#[derive(Debug)]
pub struct ModelRefreshSchedule {
    pub tags: Option<Vec<String>>,
    pub trigger: serde_json::Value,
    pub last_refreshed_at: Timestamp,
}

/// The automatic job either has a full revisioned plan or only scheduling inputs.
pub enum AutomaticModelPlan {
    Ready(Box<ModelPlan>),
    Deferred(ModelRefreshSchedule),
}

/// Update the response as a whole, or merge a failure into the stored object.
#[derive(Debug)]
pub enum ModelResponseMutation {
    Replace(Option<serde_json::Value>),
    MergeObject(serde_json::Value),
    /// Replace refresh metadata while retaining the old array-valued evidence groups.
    ReplaceKeepingGrounding(serde_json::Value),
}

/// A targeted update of an existing model. An outer `None` leaves the column alone;
/// nullable columns use an inner `None` to clear the stored value.
#[derive(Default, Debug)]
pub struct ModelMutation {
    pub name: Option<String>,
    pub source_query: Option<String>,
    pub content: Option<String>,
    pub embedding: Option<Option<Vec<f32>>>,
    pub tags: Option<Option<Vec<String>>>,
    pub max_tokens: Option<i32>,
    pub trigger: Option<serde_json::Value>,
    pub structured_content: Option<Option<serde_json::Value>>,
    pub reflect_response: Option<ModelResponseMutation>,
    pub last_refreshed_source_query: Option<Option<String>>,
    pub last_refreshed_at: Option<Timestamp>,
    pub last_updated: Option<Option<Timestamp>>,
    pub last_memory_seen_at: Option<Option<Timestamp>>,
    pub last_refresh_failed_at: Option<Option<Timestamp>>,
    pub last_full_refreshed_at: Option<Option<Timestamp>>,
}

/// The two kinds of nodes in the knowledge-page tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KnowledgePageKind {
    Folder,
    Page,
}

impl KnowledgePageKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Folder => "folder",
            Self::Page => "page",
        }
    }
}

/// A tenant bank's page or folder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnowledgePage {
    pub id: String,
    pub bank_id: String,
    pub parent_id: Option<String>,
    pub kind: KnowledgePageKind,
    pub name: String,
    pub mental_model_id: Option<String>,
    pub sort_order: i32,
    pub managed: bool,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// A page-tree node and its backing model's visibility tags.
#[derive(Clone, Debug, Serialize)]
pub struct ScopedPageNode {
    #[serde(flatten)]
    pub node: KnowledgePage,
    pub tags: Option<Vec<String>>,
}

/// Column projection for public model reads. Configuration and synthesized
/// text are optional, so metadata lists do not transfer large documents.
#[derive(Clone, Copy)]
pub enum ModelReadDetail {
    Metadata,
    Config,
    Content,
    Full,
}

/// Visible model fields for public list, detail and page-tree reads.
#[derive(Debug, Serialize)]
pub struct ModelRead {
    pub id: String,
    pub bank_id: String,
    pub name: String,
    pub tags: Vec<String>,
    pub source_query: Option<String>,
    pub content: Option<String>,
    pub max_tokens: Option<i32>,
    pub trigger: Option<serde_json::Value>,
    pub reflect_response: Option<serde_json::Value>,
    pub last_refreshed_at: Timestamp,
    pub last_memory_seen_at: Option<Timestamp>,
    pub last_refresh_failed_at: Option<Timestamp>,
    pub last_full_refreshed_at: Option<Timestamp>,
    pub created_at: Timestamp,
    pub is_page: bool,
    pub is_stale: Option<bool>,
}

/// A previous document version or failed refresh record.
#[derive(Clone, Debug, Serialize)]
pub struct MentalModelHistory {
    pub previous_content: Option<String>,
    pub previous_reflect_response: Option<serde_json::Value>,
    pub changed_at: Timestamp,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

/// Mental-model fields consumed by both reflect search and direct reads.
pub struct ReflectPage {
    pub id: String,
    pub name: String,
    pub source_query: String,
    pub content: String,
    pub tags: Option<Vec<String>>,
    pub last_refreshed_at: Timestamp,
    pub last_memory_seen_at: Option<Timestamp>,
}

/// A bounded page-export read in caller-supplied order.
pub struct PageExportQuery<'a> {
    pub ids: &'a [String],
    pub tags: &'a TagFilter,
    pub max_history_bytes: usize,
}

/// One visible page and the history projected for its Markdown log.
pub struct ExportPage {
    pub position: usize,
    pub model: ReflectPage,
    pub history: Vec<MentalModelHistory>,
    pub history_bytes: usize,
}

/// A visible document or one ordered history entry from its export snapshot.
pub enum ExportRow {
    Page {
        position: usize,
        model: ReflectPage,
    },
    History {
        changed_at: Timestamp,
        previous_content: Option<String>,
    },
}

// Compatibility consumer for callers that still receive complete pages. Both
// export interfaces use the same row decoder; the page adapter owns its budget.
struct BufferedExport<T, F> {
    state: T,
    visit: F,
    remaining: usize,
    page: Option<ExportPage>,
}
impl<T, F, Fut> BufferedExport<T, F>
where
    T: Send,
    F: FnMut(T, ExportPage) -> Fut + Send,
    Fut: Future<Output = Result<(T, usize)>> + Send,
{
    fn new(state: T, visit: F, remaining: usize) -> Self {
        Self {
            state,
            visit,
            remaining,
            page: None,
        }
    }
    async fn push(mut self, item: ExportRow) -> Result<(Self, usize)> {
        match item {
            ExportRow::Page { position, model } => {
                if let Some(page) = self.page.take() {
                    (self.state, self.remaining) = (self.visit)(self.state, page).await?;
                }
                if model.content.len() > self.remaining {
                    return Err(Error::BadRequest(
                        "Page export exceeds the size limit".into(),
                    ));
                }
                self.page = Some(ExportPage {
                    position,
                    model,
                    history: Vec::new(),
                    history_bytes: 0,
                });
            }
            ExportRow::History {
                changed_at,
                previous_content,
            } => {
                let page = self
                    .page
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("Export history arrived without a page"))?;
                page.history_bytes = page.history_bytes.saturating_add(
                    previous_content
                        .as_ref()
                        .map_or(0, String::len)
                        .saturating_add(128),
                );
                if page.history_bytes > self.remaining {
                    return Err(Error::BadRequest(
                        "Page export exceeds the size limit".into(),
                    ));
                }
                page.history.push(MentalModelHistory {
                    previous_content,
                    previous_reflect_response: None,
                    changed_at,
                    kind: None,
                    outcome: None,
                    failure_reason: None,
                    error_message: None,
                });
            }
        }
        Ok((self, usize::MAX))
    }
    async fn finish(mut self) -> Result<T> {
        if let Some(page) = self.page.take() {
            (self.state, _) = (self.visit)(self.state, page).await?;
        }
        Ok(self.state)
    }
}

// Keep internal revision/citation columns and the raw tsvector out of public model rows.
const MODEL_FIELDS: &str = "m.id,m.bank_id,m.name,m.source_query,m.content,m.embedding,m.tags,m.last_refreshed_at,m.created_at,m.search_vector::text AS search_vector_text,m.reflect_response,m.max_tokens,m.trigger,m.last_refreshed_source_query,m.structured_content,m.subtype,m.description,m.entity_id,m.observations,m.links,m.last_updated,m.last_memory_seen_at,m.last_refresh_failed_at,m.last_full_refreshed_at";

const REFLECT_PAGE_FIELDS: &str =
    "m.id,m.name,m.source_query,m.content,m.tags,m.last_refreshed_at,m.last_memory_seen_at";

/// Page read result in scoped request order. A deferred nonempty page can be
/// omitted only after the consumer's text budget has been exhausted.
pub enum ReflectPageRead {
    Full(ReflectPage),
    Omitted(String),
}

fn export_rows_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    ids: &'a [String],
    positions: Option<&'a [i64]>,
    tags: Option<&'a TagFilter>,
) -> Result<QueryBuilder<Postgres>> {
    let models = s.qualify("mental_models");
    let history = s.qualify("mental_model_history");
    let mut sql =
        QueryBuilder::new("WITH visible AS MATERIALIZED (SELECT r.position,r.id FROM unnest(");
    sql.push_bind(ids).push("::text[]");
    if let Some(positions) = positions {
        sql.push(",")
            .push_bind(positions)
            .push("::bigint[]) r(id,position)");
    } else {
        sql.push(format!(
            ") WITH ORDINALITY r(id,position) JOIN {models} m ON m.id=r.id WHERE m.bank_id="
        ))
        .push_bind(bank);
        if let Some(tags) = tags {
            tags.push_sql(&mut sql, "m.tags")?;
        }
    }
    sql.push(format!(") SELECT v.position,0 AS kind,{REFLECT_PAGE_FIELDS},NULL::timestamptz AS changed_at,NULL::bigint AS history_id FROM visible v JOIN {models} m ON m.id=v.id AND m.bank_id="));
    sql.push_bind(bank).push(format!(" UNION ALL SELECT v.position,1 AS kind,v.id,NULL,NULL,
        CASE WHEN jsonb_typeof(COALESCE(h.content->'previous_content',h.content->'content'))='string' THEN COALESCE(h.content->'previous_content',h.content->'content') #>> '{{}}' END,
        NULL,NULL,NULL,h.changed_at,h.id FROM visible v JOIN {history} h ON h.mental_model_id=v.id AND h.bank_id="));
    sql.push_bind(bank)
        .push(" ORDER BY position,kind,changed_at DESC,history_id DESC");
    Ok(sql)
}

fn decode_reflect_page(row: &PgRow) -> Result<ReflectPage> {
    decode_page_content(row, row.try_get("content").map_err(db)?)
}

fn decode_page_content(row: &PgRow, content: String) -> Result<ReflectPage> {
    Ok(ReflectPage {
        id: row.try_get("id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        source_query: row.try_get("source_query").map_err(db)?,
        content,
        tags: row.try_get("tags").map_err(db)?,
        last_refreshed_at: moment(row, "last_refreshed_at")?,
        last_memory_seen_at: optional_moment(row, "last_memory_seen_at")?,
    })
}

fn reflect_page_read_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    ids: &'a [String],
    tags: &'a TagFilter,
    exclude: &'a [String],
    fields: &str,
) -> Result<QueryBuilder<Postgres>> {
    let mut sql = QueryBuilder::new(format!(
        "SELECT {fields} FROM {} m JOIN unnest(",
        s.qualify("mental_models")
    ));
    sql.push_bind(ids).push("::text[]) WITH ORDINALITY requested(id,position) ON requested.id=m.id WHERE m.bank_id=")
        .push_bind(bank).push(" AND NOT (m.id=ANY(").push_bind(exclude).push("))");
    tags.push_sql(&mut sql, "m.tags")?;
    sql.push(" ORDER BY requested.position");
    Ok(sql)
}

/// Inputs shared by reflect's bounded mental-model search arms.
pub struct ReflectPageQuery<'a> {
    pub query: &'a str,
    pub embedding: &'a [f32],
    pub tags: &'a TagFilter,
    pub exclude: &'a [String],
    pub text_search: bool,
    pub limit: i64,
}

#[derive(Clone, Copy)]
enum SearchModels {
    Reflect,
    All,
    Tree,
}

/// Availability and freshness for the tools enabled on a reflect request.
#[derive(Debug, Default)]
pub struct ReflectToolState {
    pub pages: bool,
    pub pending: i64,
}

fn model_page_exists(s: &Schema<'_>) -> String {
    format!(
        "EXISTS (SELECT 1 FROM {} p WHERE p.bank_id=m.bank_id AND p.mental_model_id=m.id)",
        s.qualify("knowledge_pages")
    )
}

fn model_read_fields(s: &Schema<'_>, detail: ModelReadDetail) -> String {
    let config = if matches!(detail, ModelReadDetail::Metadata) {
        "NULL::text AS source_query,NULL::int AS max_tokens,NULL::jsonb AS trigger"
    } else {
        "m.source_query,m.max_tokens,m.trigger"
    };
    let content = match detail {
        ModelReadDetail::Metadata | ModelReadDetail::Config => {
            "NULL::text AS content,NULL::jsonb AS reflect_response"
        }
        ModelReadDetail::Content => "m.content,NULL::jsonb AS reflect_response",
        ModelReadDetail::Full => "m.content,m.reflect_response",
    };
    format!(
        "m.id,m.bank_id,m.name,m.tags,m.created_at,m.last_refreshed_at,m.last_memory_seen_at,m.last_refresh_failed_at,m.last_full_refreshed_at,{config},{content},{} AS is_page",
        model_page_exists(s)
    )
}

fn model_read_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    tags: &'a TagFilter,
    fields: &str,
    exclude_pages: bool,
    prefix: &str,
) -> Result<QueryBuilder<Postgres>> {
    let mut sql = QueryBuilder::new(format!(
        "{prefix}SELECT {fields} FROM {} m WHERE m.bank_id=",
        s.qualify("mental_models")
    ));
    sql.push_bind(bank);
    tags.push_sql(&mut sql, "m.tags")?;
    if exclude_pages {
        sql.push(" AND NOT ").push(model_page_exists(s));
    }
    Ok(sql)
}

fn directive_list_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    active_only: bool,
    tags: &'a TagFilter,
    include_bank_wide: bool,
    fields: &str,
    prefix: &str,
) -> Result<QueryBuilder<Postgres>> {
    let mut sql = QueryBuilder::new(format!(
        "{prefix}SELECT {fields} FROM {} d WHERE d.bank_id=",
        s.qualify("directives")
    ));
    sql.push_bind(bank);
    if active_only {
        sql.push(" AND is_active");
    }
    if include_bank_wide {
        sql.push(" AND ((d.tags IS NULL OR d.tags='{}') OR (TRUE");
        tags.push_sql(&mut sql, "d.tags")?;
        sql.push("))");
    } else {
        tags.push_sql(&mut sql, "d.tags")?;
    }
    Ok(sql)
}

fn decode_model_history(row: &PgRow) -> Result<MentalModelHistory> {
    let content: serde_json::Value = json(row, "content")?;
    let text = |field: &str| {
        content
            .get(field)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    };
    Ok(MentalModelHistory {
        previous_content: text("previous_content").or_else(|| text("content")),
        previous_reflect_response: content
            .get("previous_reflect_response")
            .filter(|v| !v.is_null())
            .cloned(),
        changed_at: moment(row, "changed_at")?,
        kind: text("kind").map(|kind| {
            if kind == "failure" {
                "refresh_failed".into()
            } else {
                kind
            }
        }),
        outcome: text("outcome"),
        failure_reason: text("failure_reason"),
        error_message: text("error_message"),
    })
}

fn decode_model_read(row: &PgRow) -> Result<ModelRead> {
    Ok(ModelRead {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        tags: row
            .try_get::<Option<Vec<String>>, _>("tags")
            .map_err(db)?
            .unwrap_or_default(),
        source_query: row.try_get("source_query").map_err(db)?,
        content: row.try_get("content").map_err(db)?,
        max_tokens: row.try_get("max_tokens").map_err(db)?,
        trigger: optional_json(row, "trigger")?,
        reflect_response: optional_json(row, "reflect_response")?,
        last_refreshed_at: moment(row, "last_refreshed_at")?,
        last_memory_seen_at: optional_moment(row, "last_memory_seen_at")?,
        last_refresh_failed_at: optional_moment(row, "last_refresh_failed_at")?,
        last_full_refreshed_at: optional_moment(row, "last_full_refreshed_at")?,
        created_at: moment(row, "created_at")?,
        is_page: row.try_get("is_page").map_err(db)?,
        is_stale: None,
    })
}

async fn fetch_model_reads(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    tags: &TagFilter,
    sql: &mut QueryBuilder<Postgres>,
    with_staleness: bool,
) -> Result<Vec<ModelRead>> {
    let mut records = sql
        .build()
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?
        .iter()
        .map(decode_model_read)
        .collect::<Result<Vec<_>>>()?;
    if with_staleness {
        fill_model_staleness(conn, s, bank, tags, &mut records).await?;
    }
    Ok(records)
}

async fn fill_model_staleness(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    tags: &TagFilter,
    records: &mut [ModelRead],
) -> Result<()> {
    if !records.is_empty() {
        let ids = records
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>();
        let freshness =
            crate::mental_models::reflect_freshness_in(conn, s, bank, &ids, tags).await?;
        for model in records {
            model.is_stale = freshness.get(&model.id).map(|(_, stale)| *stale);
        }
    }
    Ok(())
}

impl PgStore {
    /// Fetch a requested model ID projection and optional staleness in a single read snapshot.
    /// # Errors
    /// Propagates filter, decoding and storage errors.
    pub async fn read_model_details(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        ids: &[&str],
        detail: ModelReadDetail,
        with_staleness: bool,
    ) -> Result<Vec<ModelRead>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        if !with_staleness {
            return Self::read_model_details_in(&mut conn, s, bank, tags, ids, detail, false).await;
        }
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let records =
            Self::read_model_details_in(&mut tx, s, bank, tags, ids, detail, with_staleness)
                .await?;
        tx.commit().await.map_err(db)?;
        Ok(records)
    }

    /// Fetch model details using the caller's read snapshot.
    /// # Errors
    /// Propagates filter, decoding and database errors.
    pub async fn read_model_details_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        ids: &[&str],
        detail: ModelReadDetail,
        with_staleness: bool,
    ) -> Result<Vec<ModelRead>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let fields = model_read_fields(s, detail);
        let mut sql = model_read_query(s, bank, tags, &fields, false, "")?;
        sql.push(" AND m.id=ANY(").push_bind(ids).push(")");
        fetch_model_reads(conn, s, bank, tags, &mut sql, with_staleness).await
    }

    /// List projected models and an exact matching count, with page exclusion
    /// applied before pagination. Count, data and freshness share one snapshot.
    /// # Errors
    /// Propagates filter, decoding and storage errors.
    #[allow(clippy::too_many_arguments)] // The read projection and paging policy are independent.
    pub async fn list_model_details(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        page: Page,
        detail: ModelReadDetail,
        with_staleness: bool,
        exclude_pages: bool,
    ) -> Result<(Vec<ModelRead>, i64)> {
        let fields = model_read_fields(s, detail);
        let table = s.qualify("mental_models");
        let mut sql = model_read_query(
            s,
            bank,
            tags,
            "m.id,m.last_refreshed_at",
            exclude_pages,
            "WITH filtered AS NOT MATERIALIZED (",
        )?;
        sql.push(
            "), page AS (SELECT * FROM filtered ORDER BY last_refreshed_at DESC,id DESC LIMIT ",
        )
        .push_bind(page.limit)
        .push(" OFFSET ")
        .push_bind(page.offset);
        sql.push(format!(
            ") SELECT c.total,p.id IS NOT NULL AS present,{fields}
            FROM (SELECT count(*) AS total FROM filtered)c LEFT JOIN page p ON true
            LEFT JOIN {table} m ON m.id=p.id AND m.bank_id="
        ))
        .push_bind(bank)
        .push(" ORDER BY p.last_refreshed_at DESC,p.id DESC");
        let mut conn = self.acquire().await?;
        let records = if with_staleness {
            let mut tx = conn
                .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
                .await
                .map_err(db)?;
            let rows = sql.build().fetch_all(&mut *tx).await.map_err(db)?;
            let mut records = crate::http_reads::decode_counted_page(&rows, decode_model_read)?;
            fill_model_staleness(&mut tx, s, bank, tags, &mut records.items).await?;
            tx.commit().await.map_err(db)?;
            records
        } else {
            let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
            crate::http_reads::decode_counted_page(&rows, decode_model_read)?
        };
        Ok((records.items, records.total))
    }
    /// Fetch one mental model from a bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn get_mental_model(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<MentalModel>> {
        let mut conn = self.acquire().await?;
        Self::get_mental_model_in(&mut conn, s, bank, id, false).await
    }

    /// Read a mental model on the caller's connection, optionally taking a row lock.
    ///
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn get_mental_model_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        locked: bool,
    ) -> Result<Option<MentalModel>> {
        let lock = if locked { " FOR UPDATE" } else { "" };
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT {MODEL_FIELDS} FROM {} m WHERE bank_id=$1 AND id=$2{lock}",
            s.qualify("mental_models")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_mental_model)
        .transpose()
    }

    /// Read an existing model and its internal revision from the same row.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn get_versioned_mental_model(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<(MentalModel, Uuid)>> {
        let mut conn = self.acquire().await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT {MODEL_FIELDS},m.hs_revision FROM {} m WHERE bank_id=$1 AND id=$2",
            s.qualify("mental_models")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(|row| {
            Ok((
                decode_mental_model(row)?,
                row.try_get("hs_revision").map_err(db)?,
            ))
        })
        .transpose()
    }

    /// Read revisioned planning inputs without decoding vectors, search indexes,
    /// or stored traces. CRUD callers omit grounding and structured output too.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn get_model_plan(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        refresh: bool,
    ) -> Result<Option<ModelPlan>> {
        let mut conn = self.acquire().await?;
        let sql = model_plan_query(s, "false", true);
        sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(bank)
            .bind(id)
            .bind(refresh)
            .fetch_optional(&mut *conn)
            .await
            .map_err(db)?
            .as_ref()
            .map(decode_model_plan)
            .transpose()
    }

    /// Read a claimed refresh plan, deferring old grounding until an edit needs it.
    /// # Errors
    /// Propagates storage and decoding errors.
    pub async fn get_queued_model_plan(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<ModelPlan>> {
        let mut conn = self.acquire().await?;
        let sql = model_plan_query(s, "false", false);
        sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(bank)
            .bind(id)
            .bind(true)
            .fetch_optional(&mut *conn)
            .await
            .map_err(db)?
            .as_ref()
            .map(decode_model_plan)
            .transpose()
    }

    /// Read grounding for the exact plan revision. A concurrent write or bank
    /// replacement invalidates the plan before its evidence can be consumed.
    /// # Errors
    /// Returns `Replan` for a changed or deleted model and propagates storage errors.
    pub async fn get_model_plan_grounding(
        &self,
        s: &Schema<'_>,
        plan: &ModelPlan,
    ) -> Result<Option<serde_json::Value>> {
        let mut conn = self.acquire().await?;
        let models = s.qualify("mental_models");
        let banks = s.qualify("banks");
        let row=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT m.reflect_response->'based_on' AS based_on FROM {models} m JOIN {banks} b ON b.bank_id=m.bank_id WHERE m.bank_id=$1 AND m.id=$2 AND m.hs_revision=$3 AND b.internal_id=$4")))
            .bind(&plan.bank_id).bind(&plan.id).bind(plan.revision).bind(plan.bank_identity).fetch_optional(&mut *conn).await.map_err(db)?.ok_or(Error::Replan)?;
        optional_json(&row, "based_on")
    }

    /// Select either scheduling metadata or a full refresh plan in one read.
    /// PostgreSQL only predicts whether the job can defer; the engine validates
    /// the trigger and rechecks the exact deadline before returning a deferral.
    /// # Errors
    /// Propagates storage and row-decoding errors.
    pub async fn get_automatic_model_plan(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        now: Timestamp,
        default_interval: i64,
    ) -> Result<Option<AutomaticModelPlan>> {
        let mut conn = self.acquire().await?;
        let sql = model_plan_query(
            s,
            "(CASE WHEN jsonb_typeof(m.trigger->'min_refresh_interval_seconds')='number' THEN (m.trigger->>'min_refresh_interval_seconds')::numeric ELSE $5::bigint::numeric END) > GREATEST(EXTRACT(epoch FROM ($4::timestamptz-m.last_refreshed_at)),0)",
            false,
        );
        sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(bank)
            .bind(id)
            .bind(true)
            .bind(to_pg_time(now)?)
            .bind(default_interval)
            .fetch_optional(&mut *conn)
            .await
            .map_err(db)?
            .as_ref()
            .map(|row| {
                if row.try_get::<bool, _>("deferred").map_err(db)? {
                    Ok(AutomaticModelPlan::Deferred(ModelRefreshSchedule {
                        tags: row.try_get("tags").map_err(db)?,
                        trigger: json(row, "trigger")?,
                        last_refreshed_at: moment(row, "last_refreshed_at")?,
                    }))
                } else {
                    Ok(AutomaticModelPlan::Ready(Box::new(decode_model_plan(row)?)))
                }
            })
            .transpose()
    }

    /// Lock the target and return only its internal revision. D-087 guarantees
    /// that every update, including writes by legacy clients, changes this token.
    /// # Errors
    /// Propagates database errors.
    pub async fn mental_model_revision_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<Uuid>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT hs_revision FROM {} WHERE bank_id=$1 AND id=$2 FOR UPDATE",
            s.qualify("mental_models")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(conn)
        .await
        .map_err(db)
    }

    /// Revalidate a model's bank incarnation and revision under the bank lock.
    /// Returns false for a missing target and `Replan` for a changed target.
    /// # Errors
    /// Propagates stale plan or storage errors.
    pub async fn validate_model_plan_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        plan: &ModelPlan,
    ) -> Result<bool> {
        Ok(Self::validate_model_bank_in(conn, s, plan).await?
            && Self::validate_model_revision_in(conn, s, plan).await?)
    }

    pub(crate) async fn validate_model_bank_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        plan: &ModelPlan,
    ) -> Result<bool> {
        match crate::banks::bank_identity_in(conn, s, &plan.bank_id, true).await? {
            Some(identity) if identity == plan.bank_identity => Ok(true),
            Some(_) => Err(Error::Replan),
            None => Ok(false),
        }
    }

    pub(crate) async fn validate_model_revision_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        plan: &ModelPlan,
    ) -> Result<bool> {
        match Self::mental_model_revision_in(conn, s, &plan.bank_id, &plan.id).await? {
            Some(revision) if revision == plan.revision => Ok(true),
            Some(_) => Err(Error::Replan),
            None => Ok(false),
        }
    }

    /// Read only visibility tags and lock the model for a scoped bank mutation.
    /// The outer option distinguishes an absent model from null tags.
    /// # Errors
    /// Propagates database errors.
    pub async fn mental_model_tags_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<Option<Vec<String>>>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT tags FROM {} WHERE bank_id=$1 AND id=$2 FOR UPDATE",
            s.qualify("mental_models")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(conn)
        .await
        .map_err(db)
    }

    /// Check exact scoped freshness for the pages actually packed by Reflect.
    /// Returns only pages still visible on the read snapshot. Keeping this
    /// separate from the content folds avoids borrowing their streaming
    /// connections during the extra freshness queries.
    /// # Errors
    /// Propagates database errors or malformed persisted scope settings.
    pub async fn reflect_page_staleness(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[&str],
        tags: &TagFilter,
    ) -> Result<HashMap<String, (Timestamp, bool)>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let freshness =
            crate::mental_models::reflect_freshness_in(&mut tx, s, bank, ids, tags).await?;
        tx.commit().await.map_err(db)?;
        Ok(freshness)
    }

    /// List mental models visible to a tag predicate.
    ///
    /// # Errors
    ///
    /// Propagates invalid tags and database errors.
    pub async fn list_mental_models(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        page: Page,
    ) -> Result<Paged<MentalModel>> {
        let mut sql = QueryBuilder::new(format!(
            "SELECT {MODEL_FIELDS} FROM {} m WHERE bank_id=",
            s.qualify("mental_models")
        ));
        sql.push_bind(bank);
        tags.push_sql(&mut sql, "m.tags")?;
        sql.push(" ORDER BY m.id LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(
            rows.iter()
                .map(decode_mental_model)
                .collect::<Result<_>>()?,
        ))
    }

    /// Read history rows in most-recent-first order under the current model scope.
    ///
    /// # Errors
    /// Propagates invalid tag predicates and database errors.
    pub async fn mental_model_history(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        tags: &TagFilter,
        page: Page,
        include_grounding: bool,
    ) -> Result<Paged<MentalModelHistory>> {
        Ok(self
            .scoped_mental_model_history(s, bank, id, tags, page, include_grounding)
            .await?
            .unwrap_or_else(|| page.finish(Vec::new())))
    }

    /// Distinguish an inaccessible model from a visible model with no history
    /// in one statement snapshot, including offset pages beyond the last entry.
    /// # Errors
    /// Propagates invalid predicates and database errors.
    pub async fn scoped_mental_model_history(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        tags: &TagFilter,
        page: Page,
        include_grounding: bool,
    ) -> Result<Option<Paged<MentalModelHistory>>> {
        let entries = self
            .read_model_history(s, bank, id, tags, Some(page), include_grounding)
            .await?;
        Ok(entries.map(|entries| page.finish(entries)))
    }

    /// Read all versions of a visible model in one statement snapshot.
    /// # Errors
    /// Propagates invalid predicates, decoding and database errors.
    pub async fn model_history_all(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        tags: &TagFilter,
    ) -> Result<Option<Vec<MentalModelHistory>>> {
        self.read_model_history(s, bank, id, tags, None, true).await
    }

    async fn read_model_history(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        tags: &TagFilter,
        page: Option<Page>,
        include_grounding: bool,
    ) -> Result<Option<Vec<MentalModelHistory>>> {
        let projection = if include_grounding {
            "h.content"
        } else {
            "jsonb_build_object('previous_content',COALESCE(h.content->'previous_content',h.content->'content'))"
        };
        let mut sql = QueryBuilder::new(format!(
            "SELECT h.content,h.changed_at FROM {} m LEFT JOIN LATERAL (SELECT {projection} AS content,h.changed_at,h.id FROM {} h WHERE h.bank_id=m.bank_id AND h.mental_model_id=m.id ORDER BY h.changed_at DESC,h.id DESC",
            s.qualify("mental_models"),
            s.qualify("mental_model_history")
        ));
        if let Some(page) = page {
            sql.push(" LIMIT ")
                .push_bind(page.limit + 1)
                .push(" OFFSET ")
                .push_bind(page.offset);
        }
        sql.push(") h ON true WHERE m.bank_id=")
            .push_bind(bank)
            .push(" AND m.id=")
            .push_bind(id);
        tags.push_sql(&mut sql, "m.tags")?;
        sql.push(" ORDER BY h.changed_at DESC,h.id DESC");
        let mut conn = self.acquire().await?;
        let mut rows = sql.build().fetch(&mut *conn);
        let Some(row) = rows.try_next().await.map_err(db)? else {
            return Ok(None);
        };
        if optional_moment(&row, "changed_at")?.is_none() {
            return Ok(Some(Vec::new()));
        }
        let mut entries = vec![decode_model_history(&row)?];
        while let Some(row) = rows.try_next().await.map_err(db)? {
            entries.push(decode_model_history(&row)?);
        }
        Ok(Some(entries))
    }

    /// Stream the eligible pages in requested order so the consumer can pack
    /// full contents or discard them before advancing to the next row.
    /// # Errors
    /// Propagates database, predicate, decoding, or consumer errors.
    // The scoped read parameters and the independent fold state/consumer are
    // explicit at this storage boundary.
    #[allow(clippy::too_many_arguments)]
    pub async fn fold_reflect_pages<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        tags: &TagFilter,
        exclude: &[String],
        mut state: T,
        mut visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPage) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        if ids.is_empty() {
            return Ok(state);
        }
        let mut sql = reflect_page_read_query(s, bank, ids, tags, exclude, REFLECT_PAGE_FIELDS)?;
        let mut conn = self.acquire().await?;
        let mut rows = sql.build().fetch(&mut *conn);
        while let Some(row) = rows.try_next().await.map_err(db)? {
            state = visit(state, decode_reflect_page(&row)?).await?;
        }
        Ok(state)
    }

    /// Read pages in request order, fetching potentially large deferred
    /// contents only while the consumer needs them. Initial and later reads
    /// share the same read-only repeatable-read snapshot. Small batches use
    /// the existing eager stream and empty pages are always delivered fully.
    /// # Errors
    /// Propagates database, visibility, decoding and consumer errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn fold_reflect_pages_demand<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        tags: &TagFilter,
        exclude: &[String],
        mut state: T,
        needs_content: impl Fn(&T) -> bool + Send,
        mut visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPageRead) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        const WINDOW: usize = 4;
        const EAGER_PAGE_BYTES: usize = 32 * 1024;
        if ids.len() <= WINDOW {
            return self
                .fold_reflect_pages(s, bank, ids, tags, exclude, state, |state, page| {
                    visit(state, ReflectPageRead::Full(page))
                })
                .await;
        }
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let fields = format!(
            "m.id,m.name,m.source_query,CASE WHEN requested.position<={WINDOW} OR octet_length(m.content)<={EAGER_PAGE_BYTES} THEN m.content END AS content,m.tags,m.last_refreshed_at,m.last_memory_seen_at"
        );
        let mut sql = reflect_page_read_query(s, bank, ids, tags, exclude, &fields)?;
        let mut queue = VecDeque::new();
        {
            let mut rows = sql.build().fetch(&mut *tx);
            while let Some(row) = rows.try_next().await.map_err(db)? {
                let content: Option<String> = row.try_get("content").map_err(db)?;
                let pending = content.is_none();
                let page = decode_page_content(&row, content.unwrap_or_default())?;
                // Stream eager rows and already-exhausted omissions directly.
                // Buffer only if a deferred page needs a later snapshot read.
                if queue.is_empty() && !pending {
                    state = visit(state, ReflectPageRead::Full(page)).await?;
                } else if queue.is_empty() && !needs_content(&state) {
                    state = visit(state, ReflectPageRead::Omitted(page.id)).await?;
                } else {
                    queue.push_back((page, pending));
                }
            }
        }
        let mut prefetch = WINDOW;
        while let Some((mut page, pending)) = queue.pop_front() {
            if pending && !needs_content(&state) {
                state = visit(state, ReflectPageRead::Omitted(page.id)).await?;
                continue;
            }
            if pending {
                let mut ids = vec![page.id.clone()];
                for (later, deferred) in &queue {
                    if *deferred && !ids.contains(&later.id) {
                        ids.push(later.id.clone());
                        if ids.len() == prefetch {
                            break;
                        }
                    }
                }
                // Only IDs from the scoped initial query are read again, in
                // the same snapshot; no visibility/predicate can change.
                let query = format!(
                    "SELECT id,content FROM {} WHERE bank_id=$1 AND id=ANY($2)",
                    s.qualify("mental_models")
                );
                let mut texts =
                    sqlx::query_as::<_, (String, String)>(sqlx::AssertSqlSafe(query.clone()))
                        .bind(bank)
                        .bind(&ids)
                        .fetch(&mut *tx);
                let mut content = HashMap::new();
                while let Some((id, text)) = texts.try_next().await.map_err(db)? {
                    content.insert(id, text);
                }
                if content.len() != ids.len() {
                    return Err(anyhow::anyhow!("Missing reflect page in snapshot").into());
                }
                page.content = content
                    .remove(&page.id)
                    .ok_or_else(|| anyhow::anyhow!("Missing reflect page text"))?;
                // The previous window left enough budget for another read.
                // Grow only after a successful demand batch, up to 16 pages.
                prefetch = (prefetch * 2).min(16);
                for (later, deferred) in &mut queue {
                    if *deferred && let Some(text) = content.remove(&later.id) {
                        later.content = text;
                        *deferred = false;
                    }
                }
            }
            state = visit(state, ReflectPageRead::Full(page)).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(state)
    }

    /// Stream visible documents and their ordered history in a single
    /// statement snapshot. Only one document's history is buffered at a time.
    /// # Errors
    /// Returns invalid scopes, cancellation, oversized history or storage errors.
    pub async fn fold_export_pages<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &PageExportQuery<'_>,
        ctx: &RequestContext,
        state: T,
        visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ExportPage) -> Fut + Send,
        Fut: Future<Output = Result<(T, usize)>> + Send,
    {
        if query.ids.is_empty() {
            return Ok(state);
        }
        let mut conn = self.acquire().await?;
        let sql = export_rows_query(s, bank, query.ids, None, Some(query.tags))?;
        let (buffer, _) = Self::fold_export_rows_in(
            &mut conn,
            sql,
            ctx,
            1,
            BufferedExport::new(state, visit, query.max_history_bytes),
            usize::MAX,
            BufferedExport::push,
        )
        .await?;
        buffer.finish().await
    }

    /// Prepare the index from narrow metadata and stream bounded document/history
    /// batches in the same read-only snapshot. The index consumer accounts for
    /// its bytes before the first document is read.
    /// # Errors
    /// Returns invalid scopes, cancellation, size or database errors.
    #[allow(clippy::too_many_arguments)] // Independent initializer and visitor share one bounded snapshot.
    pub async fn fold_export_pages_prepared<T, I, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &PageExportQuery<'_>,
        ctx: &RequestContext,
        state: T,
        initialize: I,
        visit: F,
    ) -> Result<T>
    where
        T: Send,
        I: FnOnce(T, Vec<(usize, String)>) -> Result<(T, usize)> + Send,
        F: FnMut(T, ExportPage) -> Fut + Send,
        Fut: Future<Output = Result<(T, usize)>> + Send,
    {
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let buffer = Self::fold_export_rows_prepared_in(
            &mut tx,
            s,
            bank,
            query,
            ctx,
            BufferedExport::new(state, visit, query.max_history_bytes),
            |mut buffer, index| {
                (buffer.state, buffer.remaining) = initialize(buffer.state, index)?;
                Ok((buffer, usize::MAX))
            },
            BufferedExport::push,
        )
        .await?;
        let state = buffer.finish().await?;
        tx.commit().await.map_err(db)?;
        Ok(state)
    }

    async fn export_index_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        query: &PageExportQuery<'_>,
        ctx: &RequestContext,
    ) -> Result<Vec<(usize, String)>> {
        let mut meta =
            QueryBuilder::new("SELECT r.position,CASE WHEN octet_length(m.source_query)<=");
        meta.push_bind(i64::try_from(query.max_history_bytes).unwrap_or(i64::MAX))
            .push(" THEN m.source_query END FROM unnest(")
            .push_bind(query.ids)
            .push(format!(
                "::text[]) WITH ORDINALITY r(id,position) JOIN {} m ON m.id=r.id WHERE m.bank_id=",
                s.qualify("mental_models")
            ))
            .push_bind(bank);
        query.tags.push_sql(&mut meta, "m.tags")?;
        let mut index = Vec::new();
        let mut metadata_budget = query.max_history_bytes;
        {
            let mut rows = meta.build_query_as::<(i64, Option<String>)>().fetch(conn);
            while let Some((position, source)) = rows.try_next().await.map_err(db)? {
                ctx.check_cancelled()?;
                let source = source.ok_or_else(|| {
                    Error::BadRequest("Page export exceeds the size limit".into())
                })?;
                if !hs_core::cpu::charge(&mut metadata_budget, source.len()) {
                    return Err(Error::BadRequest(
                        "Page export exceeds the size limit".into(),
                    ));
                }
                index.push((
                    usize::try_from(position - 1).map_err(anyhow::Error::from)?,
                    source,
                ));
            }
        }
        Ok(index)
    }

    /// Stream documents and individual history rows using the index's already
    /// authorized IDs for all follow-up queries in the same read-only snapshot.
    /// # Errors
    /// Propagates storage, resource-limit, cancellation and visitor errors.
    #[allow(clippy::too_many_arguments)] // Consumer and index initializer share the snapshot.
    pub async fn fold_export_rows_prepared<T, I, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &PageExportQuery<'_>,
        ctx: &RequestContext,
        state: T,
        initialize: I,
        visit: F,
    ) -> Result<T>
    where
        T: Send,
        I: FnOnce(T, Vec<(usize, String)>) -> Result<(T, usize)> + Send,
        F: FnMut(T, ExportRow) -> Fut + Send,
        Fut: Future<Output = Result<(T, usize)>> + Send,
    {
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let state = Self::fold_export_rows_prepared_in(
            &mut tx, s, bank, query, ctx, state, initialize, visit,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(state)
    }

    /// Open the tree and backing document export's shared read-only snapshot.
    /// The caller must commit the returned transaction when finished.
    /// # Errors
    /// Returns missing banks and storage errors.
    pub async fn page_export_snapshot(
        &self,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<(PgTx, Vec<ScopedPageNode>)> {
        let conn = self.acquire().await?;
        let mut tx = sqlx::Transaction::begin(
            conn,
            Some(sqlx::SqlStr::from_static(
                "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY",
            )),
        )
        .await
        .map_err(db)?;
        if crate::banks::bank_identity_in(&mut tx, s, bank, false)
            .await?
            .is_none()
        {
            return Err(Error::NotFound("Bank not found".into()));
        }
        let tree = Self::page_tree_in(&mut tx, s, bank).await?;
        Ok((tx, tree))
    }

    /// Stream export rows inside a caller-owned repeatable-read snapshot.
    /// # Errors
    /// Propagates storage, resource-limit, cancellation and visitor errors.
    #[allow(clippy::too_many_arguments)] // Explicit snapshot and consumers are independent.
    pub async fn fold_export_rows_prepared_in<T, I, F, Fut>(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        query: &PageExportQuery<'_>,
        ctx: &RequestContext,
        state: T,
        initialize: I,
        mut visit: F,
    ) -> Result<T>
    where
        T: Send,
        I: FnOnce(T, Vec<(usize, String)>) -> Result<(T, usize)> + Send,
        F: FnMut(T, ExportRow) -> Fut + Send,
        Fut: Future<Output = Result<(T, usize)>> + Send,
    {
        let mut index = Self::export_index_in(conn, s, bank, query, ctx).await?;
        index.sort_unstable_by_key(|(position, _)| *position);
        let visible = index
            .iter()
            .map(|(position, _)| *position)
            .collect::<Vec<_>>();
        let (mut state, mut remaining) = initialize(state, index)?;
        for chunk in visible.chunks(16) {
            ctx.check_cancelled()?;
            let positions = chunk
                .iter()
                .map(|position| i64::try_from(*position))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(anyhow::Error::from)?;
            let ids = chunk
                .iter()
                .map(|position| {
                    query
                        .ids
                        .get(*position)
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("Invalid export index position"))
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let sql = export_rows_query(s, bank, &ids, Some(&positions), None)?;
            (state, remaining) =
                Self::fold_export_rows_in(conn, sql, ctx, 0, state, remaining, &mut visit).await?;
        }
        Ok(state)
    }

    async fn fold_export_rows_in<T, F, Fut>(
        conn: &mut PgConnection,
        mut sql: QueryBuilder<Postgres>,
        ctx: &RequestContext,
        ordinal_base: i64,
        mut state: T,
        mut remaining: usize,
        mut visit: F,
    ) -> Result<(T, usize)>
    where
        T: Send,
        F: FnMut(T, ExportRow) -> Fut + Send,
        Fut: Future<Output = Result<(T, usize)>> + Send,
    {
        let mut rows = sql.build().fetch(conn);
        while let Some(row) = rows.try_next().await.map_err(db)? {
            ctx.check_cancelled()?;
            let item = if row.try_get::<i32, _>("kind").map_err(db)? == 0 {
                let model = decode_reflect_page(&row)?;
                if model.content.len() > remaining {
                    return Err(Error::BadRequest(
                        "Page export exceeds the size limit".into(),
                    ));
                }
                ExportRow::Page {
                    position: usize::try_from(
                        row.try_get::<i64, _>("position").map_err(db)? - ordinal_base,
                    )
                    .map_err(anyhow::Error::from)?,
                    model,
                }
            } else {
                ExportRow::History {
                    changed_at: moment(&row, "changed_at")?,
                    previous_content: row.try_get("content").map_err(db)?,
                }
            };
            (state, remaining) = visit(state, item).await?;
        }
        Ok((state, remaining))
    }

    /// Stream ranked mental-model results with the same scoped rank fusion.
    /// # Errors
    /// Propagates database, predicate, decoding, or consumer errors.
    pub async fn fold_search_reflect_mental_models<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        search: &ReflectPageQuery<'_>,
        state: T,
        visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPage, f64) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        self.fold_model_search(s, bank, search, SearchModels::Reflect, state, visit)
            .await
    }

    /// Search models with room for fusion to reorder both arms, optionally limiting to page nodes.
    ///
    /// # Errors
    /// Propagates input validation and database or consumer errors.
    pub async fn fold_search_model_hits<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        search: &ReflectPageQuery<'_>,
        pages_only: bool,
        state: T,
        visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPage, f64) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        let selection = if pages_only {
            SearchModels::Tree
        } else {
            SearchModels::All
        };
        self.fold_model_search(s, bank, search, selection, state, visit)
            .await
    }

    async fn fold_model_search<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        search: &ReflectPageQuery<'_>,
        selection: SearchModels,
        mut state: T,
        mut visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPage, f64) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        crate::recall::validate_embedding(search.embedding)?;
        if !(1..=100).contains(&search.limit) {
            return Err(Error::BadRequest(
                "Invalid mental model search limit".into(),
            ));
        }
        let arm_limit = if matches!(selection, SearchModels::Reflect) {
            search.limit
        } else {
            (search.limit * 4).clamp(40, 200)
        };
        let mut sql = QueryBuilder::new(format!(
            "WITH eligible AS NOT MATERIALIZED (SELECT m.* FROM {} m WHERE m.bank_id=",
            s.qualify("mental_models")
        ));
        sql.push_bind(bank)
            .push(" AND NOT (m.id = ANY(")
            .push_bind(search.exclude)
            .push("))");
        if matches!(selection, SearchModels::Tree) {
            sql.push(format!(
                " AND EXISTS (SELECT 1 FROM {} kp WHERE kp.bank_id=m.bank_id
                    AND kp.mental_model_id=m.id AND kp.kind='page')",
                s.qualify("knowledge_pages")
            ));
        }
        search.tags.push_sql(&mut sql, "m.tags")?;
        sql.push(
            "), semantic AS (SELECT id, row_number() OVER (ORDER BY distance,id) AS rank FROM
                (SELECT id,embedding <=> ",
        )
        .push_bind(Vector::from(search.embedding.to_vec()))
        .push(" AS distance FROM eligible WHERE embedding IS NOT NULL ORDER BY distance,id LIMIT ")
        .push_bind(arm_limit)
        .push(") ranked), ranks AS (SELECT id,rank FROM semantic");
        if search.text_search {
            sql.push(
                " UNION ALL SELECT id,row_number() OVER (ORDER BY score DESC,id) FROM
                    (SELECT id,ts_rank_cd(search_vector,query) AS score FROM eligible,
                    websearch_to_tsquery('english',",
            )
            .push_bind(search.query)
            .push(") query WHERE search_vector @@ query ORDER BY score DESC,id LIMIT ")
            .push_bind(arm_limit)
            .push(") ranked");
        }
        let fields = match selection {
            SearchModels::Reflect => REFLECT_PAGE_FIELDS,
            SearchModels::All | SearchModels::Tree => {
                "m.id,m.name,m.source_query,left(m.content,280) AS content,m.tags,m.last_refreshed_at,m.last_memory_seen_at"
            }
        };
        sql.push(
            "), fused AS (SELECT id,sum(1.0/(60+rank))::float8 AS relevance FROM ranks
                GROUP BY id ORDER BY relevance DESC,id LIMIT ",
        )
        .push_bind(search.limit)
        .push(format!(
            ") SELECT {fields},f.relevance
                    FROM fused f JOIN eligible m USING(id) ORDER BY f.relevance DESC,f.id"
        ));
        let mut conn = self.acquire().await?;
        let mut rows = sql.build().fetch(&mut *conn);
        while let Some(row) = rows.try_next().await.map_err(db)? {
            state = visit(
                state,
                decode_reflect_page(&row)?,
                row.try_get("relevance").map_err(db)?,
            )
            .await?;
        }
        Ok(state)
    }

    /// Check only the enabled reflect tools. `page_exclusions` is `None` when
    /// page tools are disabled. The bank write watermark is needed only when
    /// an eligible page exists; observation freshness uses a bounded count.
    ///
    /// # Errors
    /// Propagates invalid visibility predicates or database errors.
    pub async fn reflect_tool_state(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        page_exclusions: Option<&[String]>,
        observations: bool,
    ) -> Result<ReflectToolState> {
        if page_exclusions.is_none() && !observations {
            return Ok(ReflectToolState::default());
        }
        let table = s.qualify("memory_units");
        let mut sql = QueryBuilder::new("WITH available AS MATERIALIZED (SELECT ");
        if let Some(exclude) = page_exclusions {
            sql.push(format!(
                "EXISTS(SELECT 1 FROM {} m WHERE m.bank_id=",
                s.qualify("mental_models")
            ))
            .push_bind(bank)
            .push(" AND NOT (m.id=ANY(")
            .push_bind(exclude)
            .push("))");
            tags.push_sql(&mut sql, "m.tags")?;
            sql.push(")");
        } else {
            sql.push("false");
        }
        sql.push(" AS pages) SELECT pages,");
        if observations {
            sql.push(format!("(SELECT count(*) FROM (SELECT 1 FROM {table} m WHERE m.bank_id="))
                .push_bind(bank).push(" AND m.fact_type IN ('world','experience') AND m.consolidated_at IS NULL AND m.consolidation_failed_at IS NULL");
            tags.push_sql(&mut sql, "m.tags")?;
            sql.push(" LIMIT 10) pending)");
        } else {
            sql.push("0::bigint");
        }
        sql.push(" FROM available");
        let mut conn = self.acquire().await?;
        let row = sql.build().fetch_one(&mut *conn).await.map_err(db)?;
        Ok(ReflectToolState {
            pages: row.try_get(0).map_err(db)?,
            pending: row.try_get(1).map_err(db)?,
        })
    }

    /// Insert or update a mental model and store the previous content when it changes.
    ///
    /// # Errors
    ///
    /// Propagates schema constraints and database errors.
    pub async fn upsert_mental_model(
        &self,
        s: &Schema<'_>,
        model: &MentalModel,
    ) -> Result<MentalModel> {
        self.with_bank_commit(s, &model.bank_id, async |tx| {
            Self::upsert_mental_model_in(tx, s, model, true).await
        })
        .await
    }

    /// Insert or update the model within the caller's locked bank transaction.
    ///
    /// # Errors
    /// Propagates schema constraints, timestamp conversions and database errors.
    pub async fn upsert_mental_model_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        model: &MentalModel,
        history_enabled: bool,
    ) -> Result<MentalModel> {
        if history_enabled {
            Self::capture_model_history(
                tx,
                s,
                &model.bank_id,
                &model.id,
                Some(&model.content),
                Some(&model.structured_content),
            )
            .await?;
        }
        Self::write_mental_model_in(tx, s, model, true).await
    }

    /// Insert a new model without overwriting a concurrent or existing model.
    /// # Errors
    /// Returns a conflict for an existing identity and propagates database errors.
    pub async fn insert_mental_model_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        model: &MentalModel,
    ) -> Result<MentalModel> {
        Self::write_mental_model_in(tx, s, model, false).await
    }

    /// Restore a model with its original creation time, preserving an existing identity.
    /// # Errors
    /// Propagates database and timestamp conversion errors.
    pub async fn insert_transfer_mental_model_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        model: &MentalModel,
    ) -> Result<bool> {
        Ok(
            Self::write_mental_model_row_in(tx, s, model, false, Some(model.created_at), "m.id")
                .await?
                .is_some(),
        )
    }

    /// Restore model rows in archive order; conflicts preserve the first identity.
    /// # Errors
    /// Propagates storage and serialization errors.
    pub async fn insert_transfer_mental_models_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        models: &[MentalModel],
    ) -> Result<Vec<String>> {
        let table = s.qualify("mental_models");
        let columns = "id,bank_id,name,source_query,content,embedding,tags,last_refreshed_at,reflect_response,max_tokens,trigger,last_refreshed_source_query,structured_content,subtype,description,entity_id,observations,links,last_updated,last_memory_seen_at,last_refresh_failed_at,last_full_refreshed_at,created_at";
        let query = format!(
            "INSERT INTO {table}({columns}) SELECT {columns} FROM jsonb_populate_recordset(NULL::{table},$1) ON CONFLICT(id,bank_id) DO NOTHING RETURNING id"
        );
        let mut ids = Vec::new();
        for batch in models.chunks(128) {
            let inserted: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(query.clone()))
                .bind(Json(batch))
                .fetch_all(&mut **tx)
                .await
                .map_err(db)?;
            ids.extend(inserted);
        }
        Ok(ids)
    }

    async fn capture_model_history(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        content: Option<&str>,
        structured: Option<&Option<serde_json::Value>>,
    ) -> Result<()> {
        if content.is_none() && structured.is_none() {
            return Ok(());
        }
        let table = s.qualify("mental_models");
        let history = s.qualify("mental_model_history");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {history} (mental_model_id,bank_id,content)
            SELECT id,bank_id,jsonb_build_object('previous_content',content,
             'previous_reflect_response',NULLIF(jsonb_strip_nulls(jsonb_build_object('based_on',reflect_response->'based_on','trace',reflect_response->'trace')),'{{}}'::jsonb),
             'structured_content',structured_content,'source_query',source_query)
            FROM {table} WHERE bank_id=$1 AND id=$2 AND (($3::text IS NOT NULL AND content IS DISTINCT FROM $3) OR ($4 AND structured_content IS DISTINCT FROM $5::jsonb))")))
            .bind(bank).bind(id).bind(content).bind(structured.is_some()).bind(structured.and_then(Option::as_ref).map(Json)).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    async fn write_mental_model_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        model: &MentalModel,
        upsert: bool,
    ) -> Result<MentalModel> {
        let row = Self::write_mental_model_row_in(tx, s, model, upsert, None, MODEL_FIELDS)
            .await?
            .ok_or_else(|| Error::Conflict("Mental model ID already exists".into()))?;
        decode_mental_model(&row)
    }

    async fn write_mental_model_row_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        model: &MentalModel,
        upsert: bool,
        created_at: Option<Timestamp>,
        projection: &str,
    ) -> Result<Option<PgRow>> {
        let table = s.qualify("mental_models");
        let conflict = if upsert {
            "ON CONFLICT (id,bank_id) DO UPDATE SET name=EXCLUDED.name,source_query=EXCLUDED.source_query,
              content=EXCLUDED.content,embedding=EXCLUDED.embedding,tags=EXCLUDED.tags,
              last_refreshed_at=EXCLUDED.last_refreshed_at,reflect_response=EXCLUDED.reflect_response,
              max_tokens=EXCLUDED.max_tokens,trigger=EXCLUDED.trigger,last_refreshed_source_query=EXCLUDED.last_refreshed_source_query,
              structured_content=EXCLUDED.structured_content,subtype=EXCLUDED.subtype,description=EXCLUDED.description,
              entity_id=EXCLUDED.entity_id,observations=EXCLUDED.observations,links=EXCLUDED.links,
              last_updated=EXCLUDED.last_updated,last_memory_seen_at=EXCLUDED.last_memory_seen_at,
              last_refresh_failed_at=EXCLUDED.last_refresh_failed_at,last_full_refreshed_at=EXCLUDED.last_full_refreshed_at"
        } else {
            "ON CONFLICT (id,bank_id) DO NOTHING"
        };
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} AS m (id, bank_id, name, source_query, content, embedding, tags,
              last_refreshed_at, reflect_response, max_tokens, trigger, last_refreshed_source_query,
              structured_content, subtype, description, entity_id, observations, links, last_updated,
              last_memory_seen_at,last_refresh_failed_at,last_full_refreshed_at,created_at)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,coalesce($23,now()))
             {conflict}
             RETURNING {projection}",
        ))).bind(&model.id).bind(&model.bank_id).bind(&model.name).bind(&model.source_query)
        .bind(&model.content).bind(model.embedding.clone().map(Vector::from)).bind(&model.tags)
        .bind(to_pg_time(model.last_refreshed_at)?).bind(model.reflect_response.as_ref().map(Json))
        .bind(model.max_tokens).bind(Json(&model.trigger)).bind(&model.last_refreshed_source_query)
        .bind(model.structured_content.as_ref().map(Json)).bind(&model.subtype).bind(&model.description)
        .bind(model.entity_id).bind(model.observations.as_ref().map(Json)).bind(&model.links)
        .bind(model.last_updated.map(to_pg_time).transpose()?).bind(model.last_memory_seen_at.map(to_pg_time).transpose()?)
        .bind(model.last_refresh_failed_at.map(to_pg_time).transpose()?).bind(model.last_full_refreshed_at.map(to_pg_time).transpose()?)
        .bind(created_at.map(to_pg_time).transpose()?)
        .fetch_optional(&mut **tx).await.map_err(db)
    }

    /// Apply a planned mutation under the bank lock. The caller has already checked
    /// the model baseline. History is captured before changing document columns.
    /// # Errors
    /// Propagates database failures and rejects a missing target.
    #[allow(clippy::too_many_lines)] // Keep the complete list of column-specific bindings and the shared guard together.
    pub async fn mutate_mental_model_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        baseline: &ModelPlan,
        mutation: ModelMutation,
        history_enabled: bool,
        return_model: bool,
    ) -> Result<Option<MentalModel>> {
        let bank = &baseline.bank_id;
        let id = &baseline.id;
        let table = s.qualify("mental_models");
        if history_enabled {
            Self::capture_model_history(
                tx,
                s,
                bank,
                id,
                mutation.content.as_deref(),
                mutation.structured_content.as_ref(),
            )
            .await?;
        }
        let mut query = QueryBuilder::new(format!("UPDATE {table} AS m SET "));
        let mut assignments = query.separated(",");
        let mut changed = false;
        macro_rules! field {
            ($field:ident, $value:ident, $binding:expr) => {
                if let Some($value) = mutation.$field {
                    changed = true;
                    assignments
                        .push(concat!(stringify!($field), "="))
                        .push_bind_unseparated($binding);
                }
            };
        }
        field!(name, value, value);
        field!(source_query, value, value);
        field!(content, value, value);
        field!(embedding, value, value.map(Vector::from));
        field!(tags, value, value);
        field!(max_tokens, value, value);
        field!(trigger, value, Json(value));
        field!(structured_content, value, value.map(Json));
        if let Some(response) = mutation.reflect_response {
            changed = true;
            match response {
                ModelResponseMutation::Replace(value) => {
                    assignments
                        .push("reflect_response=")
                        .push_bind_unseparated(value.map(Json));
                }
                ModelResponseMutation::ReplaceKeepingGrounding(value) => {
                    assignments.push("reflect_response=").push_bind_unseparated(Json(value)).push_unseparated("::jsonb || jsonb_build_object('based_on',COALESCE((SELECT jsonb_object_agg(g.key,g.value) FROM jsonb_each(CASE WHEN jsonb_typeof(reflect_response->'based_on')='object' THEN reflect_response->'based_on' ELSE '{}'::jsonb END) g WHERE jsonb_typeof(g.value)='array'),'{}'::jsonb))");
                }
                ModelResponseMutation::MergeObject(value) => {
                    assignments.push("reflect_response=(CASE WHEN jsonb_typeof(reflect_response)='object' THEN reflect_response ELSE '{}'::jsonb END) || ").push_bind_unseparated(Json(value));
                }
            }
        }
        field!(last_refreshed_source_query, value, value);
        field!(last_refreshed_at, value, to_pg_time(value)?);
        field!(last_updated, value, value.map(to_pg_time).transpose()?);
        field!(
            last_memory_seen_at,
            value,
            value.map(to_pg_time).transpose()?
        );
        field!(
            last_refresh_failed_at,
            value,
            value.map(to_pg_time).transpose()?
        );
        field!(
            last_full_refreshed_at,
            value,
            value.map(to_pg_time).transpose()?
        );
        if !changed {
            return if return_model {
                Self::get_mental_model_in(tx, s, bank, id, false).await
            } else {
                Ok(None)
            };
        }
        query
            .push(" WHERE bank_id=")
            .push_bind(bank)
            .push(" AND id=")
            .push_bind(id);
        if return_model {
            query.push(" RETURNING ").push(MODEL_FIELDS);
            let row = query
                .build()
                .fetch_optional(&mut **tx)
                .await
                .map_err(db)?
                .ok_or(Error::Replan)?;
            Ok(Some(decode_mental_model(&row)?))
        } else {
            if query
                .build()
                .execute(&mut **tx)
                .await
                .map_err(db)?
                .rows_affected()
                != 1
            {
                return Err(Error::Replan);
            }
            Ok(None)
        }
    }

    /// Remove a mental model and cascade its dependent pages and history.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_mental_model(&self, s: &Schema<'_>, bank: &str, id: &str) -> Result<bool> {
        self.with_bank_commit(s, bank, async |tx| {
            Self::delete_mental_model_in(tx, s, bank, id).await
        })
        .await
    }

    /// Run the same operation inside the caller's bank commit transaction.
    ///
    /// # Errors
    /// Propagates invalid references, conflicts and database errors.
    pub async fn delete_mental_model_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<bool> {
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("mental_models")
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(db)?
        .rows_affected()
            > 0)
    }

    /// Fetch one page or folder within a bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn get_page(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<KnowledgePage>> {
        let mut conn = self.acquire().await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("knowledge_pages")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_page)
        .transpose()
    }

    /// Read a content-bearing page and backing model in a single scoped statement.
    ///
    /// # Errors
    /// Propagates SQL predicate, database and decoding errors.
    pub async fn get_page_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        scope: &TagFilter,
    ) -> Result<Option<(KnowledgePage, MentalModel)>> {
        let mut sql=QueryBuilder::new(format!(
            "SELECT kp.id AS node_id,kp.parent_id,kp.name AS node_name,kp.mental_model_id,
             kp.sort_order,kp.managed,kp.created_at AS node_created_at,kp.updated_at AS node_updated_at,
             {MODEL_FIELDS}
             FROM {} kp JOIN {} m ON m.bank_id=kp.bank_id AND m.id=kp.mental_model_id
             WHERE kp.kind='page' AND kp.bank_id=",s.qualify("knowledge_pages"),s.qualify("mental_models")
        ));
        sql.push_bind(bank).push(" AND kp.id=").push_bind(id);
        scope.push_sql(&mut sql, "m.tags")?;
        let mut conn = self.acquire().await?;
        sql.build()
            .fetch_optional(&mut *conn)
            .await
            .map_err(db)?
            .as_ref()
            .map(|row| {
                let model = decode_mental_model(row)?;
                let node = KnowledgePage {
                    id: row.try_get("node_id").map_err(db)?,
                    bank_id: model.bank_id.clone(),
                    parent_id: row.try_get("parent_id").map_err(db)?,
                    kind: KnowledgePageKind::Page,
                    name: row.try_get("node_name").map_err(db)?,
                    mental_model_id: row.try_get("mental_model_id").map_err(db)?,
                    sort_order: row.try_get("sort_order").map_err(db)?,
                    managed: row.try_get("managed").map_err(db)?,
                    created_at: moment(row, "node_created_at")?,
                    updated_at: moment(row, "node_updated_at")?,
                };
                Ok((node, model))
            })
            .transpose()
    }

    /// List the requested folder's children, with `None` selecting root nodes.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn list_pages(
        &self,
        s: &Schema<'_>,
        bank: &str,
        parent: Option<&str>,
        page: Page,
    ) -> Result<Paged<KnowledgePage>> {
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND parent_id IS NOT DISTINCT FROM $2
            ORDER BY sort_order,id LIMIT $3 OFFSET $4",
            s.qualify("knowledge_pages")
        )))
        .bind(bank)
        .bind(parent)
        .bind(page.limit + 1)
        .bind(page.offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_page).collect::<Result<_>>()?))
    }

    /// Resolve just the ranked model IDs to their latest visible page names.
    /// A legacy node with a backing model on a folder or children on a page
    /// needs the full tree visibility algorithm.
    /// # Errors
    /// Propagates database and row decoding errors.
    pub async fn page_search_mapping(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[&str],
        scope: &TagFilter,
    ) -> Result<Option<HashMap<String, (String, String)>>> {
        let pages = s.qualify("knowledge_pages");
        let models = s.qualify("mental_models");
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT kp.id,kp.name,kp.mental_model_id,kp.kind,m.tags,
                    EXISTS(SELECT 1 FROM {pages} child WHERE child.bank_id=kp.bank_id AND child.parent_id=kp.id) AS has_children
             FROM {pages} kp LEFT JOIN {models} m ON m.id=kp.mental_model_id AND m.bank_id=kp.bank_id
             WHERE kp.bank_id=$1 AND kp.mental_model_id=ANY($2)
             ORDER BY kp.sort_order,kp.name,kp.id"
        ))).bind(bank).bind(ids).fetch_all(&mut *conn).await.map_err(db)?;
        let mut mapping = HashMap::with_capacity(rows.len());
        for row in rows {
            let kind: String = row.try_get("kind").map_err(db)?;
            let has_children: bool = row.try_get("has_children").map_err(db)?;
            if kind != "page" || has_children {
                return Ok(None);
            }
            let tags: Option<Vec<String>> = row.try_get("tags").map_err(db)?;
            if scope.matches(tags.as_deref()) {
                mapping.insert(
                    row.try_get("mental_model_id").map_err(db)?,
                    (
                        row.try_get("id").map_err(db)?,
                        row.try_get("name").map_err(db)?,
                    ),
                );
            }
        }
        Ok(Some(mapping))
    }

    /// Read the bank's flat page tree with backing visibility tags.
    ///
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn page_tree(&self, s: &Schema<'_>, bank: &str) -> Result<Vec<ScopedPageNode>> {
        let mut conn = self.acquire().await?;
        Self::page_tree_in(&mut conn, s, bank).await
    }

    /// Read selected tree nodes and their model details in one repeatable-read snapshot (D-098).
    /// # Errors
    /// Propagates selection, filter, decoding and database errors.
    pub async fn page_tree_details(
        &self,
        s: &Schema<'_>,
        bank: &str,
        scope: &TagFilter,
        with_staleness: bool,
        select: impl FnOnce(Vec<ScopedPageNode>) -> Result<Vec<ScopedPageNode>>,
    ) -> Result<(Vec<ScopedPageNode>, Vec<ModelRead>)> {
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let tree = select(Self::page_tree_in(&mut tx, s, bank).await?)?;
        let ids = tree
            .iter()
            .filter_map(|node| node.node.mental_model_id.as_deref())
            .collect::<Vec<_>>();
        let models = Self::read_model_details_in(
            &mut tx,
            s,
            bank,
            scope,
            &ids,
            ModelReadDetail::Config,
            with_staleness,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok((tree, models))
    }

    /// Read the flat tree on the caller's connection for an atomic scoped mutation.
    ///
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn page_tree_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Vec<ScopedPageNode>> {
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT kp.*,m.tags AS model_tags FROM {} kp LEFT JOIN {} m
             ON m.id=kp.mental_model_id AND m.bank_id=kp.bank_id WHERE kp.bank_id=$1
             ORDER BY kp.sort_order,kp.name,kp.id",
            s.qualify("knowledge_pages"),
            s.qualify("mental_models")
        )))
        .bind(bank)
        .fetch_all(conn)
        .await
        .map_err(db)?;
        rows.iter()
            .map(|row| {
                Ok(ScopedPageNode {
                    node: decode_page(row)?,
                    tags: row.try_get("model_tags").map_err(db)?,
                })
            })
            .collect()
    }

    /// Fetch only the requested nodes and their descendants for scoped mutation checks.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn page_subtrees(
        &self,
        s: &Schema<'_>,
        bank: &str,
        roots: &[&str],
    ) -> Result<Vec<ScopedPageNode>> {
        let mut conn = self.acquire().await?;
        Self::page_subtrees_in(&mut conn, s, bank, roots).await
    }

    /// Read the same subtree projection inside a bank transaction.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn page_subtrees_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        roots: &[&str],
    ) -> Result<Vec<ScopedPageNode>> {
        let pages = s.qualify("knowledge_pages");
        let models = s.qualify("mental_models");
        sqlx::query(sqlx::AssertSqlSafe(format!("WITH RECURSIVE subtree(id) AS (
              SELECT id FROM {pages} WHERE bank_id=$1 AND id=ANY($2)
              UNION SELECT kp.id FROM {pages} kp JOIN subtree t ON kp.parent_id=t.id WHERE kp.bank_id=$1
            ) SELECT kp.*,m.tags AS model_tags FROM subtree t JOIN {pages} kp ON kp.bank_id=$1 AND kp.id=t.id
              LEFT JOIN {models} m ON m.bank_id=kp.bank_id AND m.id=kp.mental_model_id
              ORDER BY kp.sort_order,kp.name,kp.id")))
            .bind(bank).bind(roots).fetch_all(conn).await.map_err(db)?.iter().map(|row| {
                Ok(ScopedPageNode{ node: decode_page(row)?, tags: row.try_get("model_tags").map_err(db)? })
            }).collect()
    }

    /// Delete the backing models of a previously authorized subtree in one statement.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn delete_page_models_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        model_ids: &[String],
    ) -> Result<()> {
        if !model_ids.is_empty() {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE bank_id=$1 AND id=ANY($2)",
                s.qualify("mental_models")
            )))
            .bind(bank)
            .bind(model_ids)
            .execute(&mut **tx)
            .await
            .map_err(db)?;
        }
        Ok(())
    }

    /// Insert or move a page or folder after checking its parent is in the same bank.
    ///
    /// # Errors
    ///
    /// Rejects cyclic or cross-bank hierarchy changes and propagates database errors.
    pub async fn upsert_page(&self, s: &Schema<'_>, page: &KnowledgePage) -> Result<KnowledgePage> {
        self.with_bank_commit(s, &page.bank_id, async |tx| {
            Self::upsert_page_in(tx, s, page).await
        })
        .await
    }

    /// Run the same operation inside the caller's bank commit transaction.
    ///
    /// # Errors
    /// Propagates invalid references, conflicts and database errors.
    pub async fn upsert_page_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        page: &KnowledgePage,
    ) -> Result<KnowledgePage> {
        let table = s.qualify("knowledge_pages");
        if let Some(parent) = &page.parent_id {
            let valid: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "WITH RECURSIVE ancestors AS (
                   SELECT id,parent_id FROM {table} WHERE bank_id=$1 AND id=$2 AND kind='folder'
                   UNION SELECT p.id,p.parent_id FROM {table} p JOIN ancestors a ON a.parent_id=p.id WHERE p.bank_id=$1
                 ) SELECT EXISTS (SELECT 1 FROM ancestors) AND NOT EXISTS (SELECT 1 FROM ancestors WHERE id=$3)",
            ))).bind(&page.bank_id).bind(parent).bind(&page.id).fetch_one(&mut **tx).await.map_err(db)?;
            if !valid {
                return Err(Error::BadRequest("Invalid knowledge page parent".into()));
            }
        }
        if page.kind == KnowledgePageKind::Page {
            let has_children: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT EXISTS (SELECT 1 FROM {table} WHERE bank_id=$1 AND parent_id=$2)",
            )))
            .bind(&page.bank_id)
            .bind(&page.id)
            .fetch_one(&mut **tx)
            .await
            .map_err(db)?;
            if has_children {
                return Err(Error::BadRequest("A page cannot have children".into()));
            }
        }
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} AS current (id,bank_id,parent_id,kind,name,mental_model_id,sort_order,managed)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
             ON CONFLICT(id) DO UPDATE SET parent_id=EXCLUDED.parent_id,kind=EXCLUDED.kind,name=EXCLUDED.name,
              mental_model_id=EXCLUDED.mental_model_id,sort_order=EXCLUDED.sort_order,managed=EXCLUDED.managed,
              updated_at=clock_timestamp() WHERE current.bank_id=EXCLUDED.bank_id RETURNING *",
        ))).bind(&page.id).bind(&page.bank_id).bind(&page.parent_id).bind(page.kind.as_str())
        .bind(&page.name).bind(&page.mental_model_id).bind(page.sort_order).bind(page.managed)
        .fetch_optional(&mut **tx).await.map_err(|error| page_write_error(error, &page.name))?
        .ok_or_else(|| Error::Conflict("Page ID is already in use".into()))?;
        decode_page(&row)
    }

    /// Remove a page or folder and its descendants from the bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_page(&self, s: &Schema<'_>, bank: &str, id: &str) -> Result<bool> {
        self.with_bank_commit(s, bank, async |tx| {
            Self::delete_page_in(tx, s, bank, id).await
        })
        .await
    }

    /// Run the same operation inside the caller's bank commit transaction.
    ///
    /// # Errors
    /// Propagates invalid references, conflicts and database errors.
    pub async fn delete_page_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<bool> {
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("knowledge_pages")
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(db)?
        .rows_affected()
            > 0)
    }

    /// Read a directive within its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_directive(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
    ) -> Result<Option<Directive>> {
        let mut conn = self.acquire().await?;
        Self::get_directive_in(&mut conn, s, bank, id, false).await
    }

    /// Read a bank directive on an existing connection, optionally locking its row.
    ///
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn get_directive_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
        locked: bool,
    ) -> Result<Option<Directive>> {
        let lock = if locked { " FOR UPDATE" } else { "" };
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND id=$2{lock}",
            s.qualify("directives")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_directive)
        .transpose()
    }

    /// Read an existing same-name directive while the caller holds the bank commit lock.
    /// # Errors
    /// Propagates database and decoding failures.
    pub async fn directive_by_name_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        name: &str,
    ) -> Result<Option<Directive>> {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND name=$2 ORDER BY created_at,id LIMIT 1",
            s.qualify("directives")
        )))
        .bind(bank)
        .bind(name)
        .fetch_optional(conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_directive)
        .transpose()
    }

    /// List directives in priority order and apply shared tag visibility.
    ///
    /// # Errors
    ///
    /// Propagates invalid filters and PostgreSQL errors.
    pub async fn list_directives(
        &self,
        s: &Schema<'_>,
        bank: &str,
        active_only: bool,
        tags: &TagFilter,
        page: Page,
    ) -> Result<Paged<Directive>> {
        self.list_directives_scoped(s, bank, active_only, tags, page, false)
            .await
    }

    /// List scoped directives, allowing bank-wide untagged directives to remain visible.
    ///
    /// # Errors
    /// Propagates invalid tags and database errors.
    pub async fn list_directives_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        active_only: bool,
        tags: &TagFilter,
        page: Page,
        include_bank_wide: bool,
    ) -> Result<Paged<Directive>> {
        let mut conn = self.acquire().await?;
        let mut sql =
            directive_list_query(s, bank, active_only, tags, include_bank_wide, "d.*", "")?;
        sql.push(" ORDER BY d.priority DESC,d.id LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_directive).collect::<Result<_>>()?))
    }

    /// List directives together with the exact matching count, in one snapshot.
    /// # Errors
    /// Propagates invalid predicates and database or decoding failures.
    pub async fn list_directive_details(
        &self,
        s: &Schema<'_>,
        bank: &str,
        active_only: bool,
        tags: &TagFilter,
        page: Page,
    ) -> Result<(Vec<Directive>, i64)> {
        let table = s.qualify("directives");
        let mut sql = directive_list_query(
            s,
            bank,
            active_only,
            tags,
            true,
            "d.id,d.priority,d.created_at",
            "WITH filtered AS NOT MATERIALIZED (",
        )?;
        sql.push("), page AS (SELECT * FROM filtered ORDER BY priority DESC,created_at DESC,id DESC LIMIT ")
            .push_bind(page.limit).push(" OFFSET ").push_bind(page.offset);
        sql.push(format!(
            ") SELECT c.total,p.id IS NOT NULL AS present,d.*
            FROM (SELECT count(*) AS total FROM filtered)c LEFT JOIN page p ON true
            LEFT JOIN {table} d ON d.id=p.id AND d.bank_id="
        ))
        .push_bind(bank)
        .push(" ORDER BY p.priority DESC,p.created_at DESC,p.id DESC");
        let rows = sql
            .build()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        let result = crate::http_reads::decode_counted_page(&rows, decode_directive)?;
        Ok((result.items, result.total))
    }

    /// Fetch every active directive applicable to a reflect. Untagged
    /// directives apply in every mode, and an unscoped reflect sees only those.
    ///
    /// # Errors
    /// Propagates invalid filters or database errors.
    pub async fn reflect_directives(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        all: bool,
    ) -> Result<Vec<Directive>> {
        let mut sql = QueryBuilder::new(format!(
            "SELECT d.* FROM {} d WHERE d.bank_id=",
            s.qualify("directives")
        ));
        sql.push_bind(bank).push(" AND d.is_active");
        if !all {
            sql.push(" AND ((d.tags IS NULL OR d.tags='{}')");
            if !tags.tags.is_empty() || !tags.groups.is_empty() {
                sql.push(" OR (TRUE");
                tags.push_sql(&mut sql, "d.tags")?;
                sql.push(")");
            }
            sql.push(")");
        }
        sql.push(" ORDER BY d.priority DESC,d.id");
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter().map(decode_directive).collect()
    }

    /// Insert or update a bank directive.
    ///
    /// # Errors
    ///
    /// Propagates conflicts and PostgreSQL errors.
    pub async fn upsert_directive(
        &self,
        s: &Schema<'_>,
        directive: &Directive,
    ) -> Result<Directive> {
        self.with_bank_commit(s, &directive.bank_id, async |tx| {
            Self::upsert_directive_in(tx, s, directive).await
        })
        .await
    }

    /// Run the same operation inside the caller's bank commit transaction.
    ///
    /// # Errors
    /// Propagates invalid references, conflicts and database errors.
    pub async fn upsert_directive_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        directive: &Directive,
    ) -> Result<Directive> {
        let table = s.qualify("directives");
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} AS current (id,bank_id,name,content,priority,is_active,tags)
             VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT(id) DO UPDATE SET name=EXCLUDED.name,
              content=EXCLUDED.content,priority=EXCLUDED.priority,is_active=EXCLUDED.is_active,
              tags=EXCLUDED.tags,updated_at=clock_timestamp()
             WHERE current.bank_id=EXCLUDED.bank_id RETURNING *",
        )))
        .bind(directive.id)
        .bind(&directive.bank_id)
        .bind(&directive.name)
        .bind(&directive.content)
        .bind(directive.priority)
        .bind(directive.is_active)
        .bind(&directive.tags)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?
        .ok_or_else(|| Error::Conflict("Directive ID is already in use".into()))?;
        decode_directive(&row)
    }

    /// Delete a directive in its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_directive(&self, s: &Schema<'_>, bank: &str, id: Uuid) -> Result<bool> {
        self.with_bank_commit(s, bank, async |tx| {
            Self::delete_directive_in(tx, s, bank, id).await
        })
        .await
    }

    /// Run the same operation inside the caller's bank commit transaction.
    ///
    /// # Errors
    /// Propagates invalid references, conflicts and database errors.
    pub async fn delete_directive_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
    ) -> Result<bool> {
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("directives")
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(db)?
        .rows_affected()
            > 0)
    }
}

fn page_write_error(error: sqlx::Error, name: &str) -> Error {
    if error
        .as_database_error()
        .and_then(sqlx::error::DatabaseError::constraint)
        == Some("uq_kp_folder_pagename")
    {
        Error::Conflict(format!(
            "A page named '{name}' already exists in this folder"
        ))
    } else {
        db(error)
    }
}

// The deferred predicate is internal SQL; ordinary CRUD and explicit refresh
// use the same projection with a constant false predicate.
fn model_plan_query(s: &Schema<'_>, deferred: &str, grounding: bool) -> String {
    let models = s.qualify("mental_models");
    let banks = s.qualify("banks");
    format!(
        "WITH model AS NOT MATERIALIZED (SELECT m.*,b.internal_id,({deferred}) AS deferred FROM {models} m JOIN {banks} b ON m.bank_id=b.bank_id WHERE m.bank_id=$1 AND m.id=$2) SELECT id,bank_id,hs_revision,internal_id,deferred,CASE WHEN NOT deferred THEN name END AS name,CASE WHEN NOT deferred THEN source_query END AS source_query,CASE WHEN NOT deferred THEN content END AS content,embedding IS NOT NULL AS has_embedding,tags,max_tokens,trigger,CASE WHEN NOT deferred THEN structured_content END AS structured_content,CASE WHEN NOT deferred THEN last_refreshed_source_query END AS last_refreshed_source_query,last_refreshed_at,last_memory_seen_at,CASE WHEN $3 AND NOT deferred AND {grounding} THEN reflect_response->'based_on' END AS based_on,CASE WHEN $3 AND NOT deferred THEN hs_citation_ids ELSE '{{}}'::uuid[] END AS citation_ids,CASE WHEN $3 AND NOT deferred THEN reflect_response->'structured_output' END AS structured_output FROM model"
    )
}

fn decode_model_plan(row: &PgRow) -> Result<ModelPlan> {
    Ok(ModelPlan {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        revision: row.try_get("hs_revision").map_err(db)?,
        bank_identity: row.try_get("internal_id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        source_query: row.try_get("source_query").map_err(db)?,
        content: row.try_get("content").map_err(db)?,
        has_embedding: row.try_get("has_embedding").map_err(db)?,
        tags: row.try_get("tags").map_err(db)?,
        max_tokens: row.try_get("max_tokens").map_err(db)?,
        trigger: json(row, "trigger")?,
        structured_content: optional_json(row, "structured_content")?,
        last_refreshed_source_query: row.try_get("last_refreshed_source_query").map_err(db)?,
        last_refreshed_at: moment(row, "last_refreshed_at")?,
        last_memory_seen_at: optional_moment(row, "last_memory_seen_at")?,
        based_on: optional_json(row, "based_on")?,
        citation_ids: row.try_get("citation_ids").map_err(db)?,
        structured_output: optional_json(row, "structured_output")?,
    })
}

fn decode_mental_model(row: &PgRow) -> Result<MentalModel> {
    Ok(MentalModel {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        source_query: row.try_get("source_query").map_err(db)?,
        content: row.try_get("content").map_err(db)?,
        embedding: row
            .try_get::<Option<Vector>, _>("embedding")
            .map_err(db)?
            .map(|vector| vector.to_vec()),
        tags: row.try_get("tags").map_err(db)?,
        last_refreshed_at: moment(row, "last_refreshed_at")?,
        created_at: moment(row, "created_at")?,
        search_vector: row.try_get("search_vector_text").map_err(db)?,
        reflect_response: optional_json(row, "reflect_response")?,
        max_tokens: row.try_get("max_tokens").map_err(db)?,
        trigger: json(row, "trigger")?,
        last_refreshed_source_query: row.try_get("last_refreshed_source_query").map_err(db)?,
        structured_content: optional_json(row, "structured_content")?,
        subtype: row.try_get("subtype").map_err(db)?,
        description: row.try_get("description").map_err(db)?,
        entity_id: row.try_get("entity_id").map_err(db)?,
        observations: optional_json(row, "observations")?,
        links: row.try_get("links").map_err(db)?,
        last_updated: optional_moment(row, "last_updated")?,
        last_memory_seen_at: optional_moment(row, "last_memory_seen_at")?,
        last_refresh_failed_at: optional_moment(row, "last_refresh_failed_at")?,
        last_full_refreshed_at: optional_moment(row, "last_full_refreshed_at")?,
    })
}

fn decode_page(row: &PgRow) -> Result<KnowledgePage> {
    let kind = match row.try_get::<&str, _>("kind").map_err(db)? {
        "folder" => KnowledgePageKind::Folder,
        "page" => KnowledgePageKind::Page,
        _ => return Err(anyhow::anyhow!("Unknown stored knowledge page kind").into()),
    };
    Ok(KnowledgePage {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        parent_id: row.try_get("parent_id").map_err(db)?,
        kind,
        name: row.try_get("name").map_err(db)?,
        mental_model_id: row.try_get("mental_model_id").map_err(db)?,
        sort_order: row.try_get("sort_order").map_err(db)?,
        managed: row.try_get("managed").map_err(db)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
    })
}

fn decode_directive(row: &PgRow) -> Result<Directive> {
    Ok(Directive {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        content: row.try_get("content").map_err(db)?,
        priority: row.try_get("priority").map_err(db)?,
        is_active: row.try_get("is_active").map_err(db)?,
        tags: row.try_get("tags").map_err(db)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
    })
}

#[cfg(test)]
mod reflect_read_tests {
    use super::*;
    use hs_core::tokens::Encoding;
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct ReadFixture {
        remaining: usize,
        pages: Vec<(String, String)>,
        omitted: Vec<String>,
        transferred: usize,
    }

    fn pack_fixture(mut state: ReadFixture, page: ReflectPageRead) -> ReadFixture {
        match page {
            ReflectPageRead::Full(page) => {
                state.transferred += page.content.len();
                let cost = Encoding::default().count_at_most(&page.content, state.remaining);
                if state.pages.is_empty() || cost.is_some() {
                    state.remaining = cost.map_or(0, |cost| state.remaining.saturating_sub(cost));
                    state.pages.push((page.id, page.content));
                } else {
                    state.omitted.push(page.id);
                }
            }
            ReflectPageRead::Omitted(id) => state.omitted.push(id),
        }
        state
    }

    async fn read_fixture(
        store: &PgStore,
        schema: &Schema<'_>,
        ids: &[String],
        budget: usize,
        demand: bool,
    ) -> (Duration, ReadFixture) {
        let filter = TagFilter {
            tags: vec!["team".into()],
            mode: hs_core::types::TagsMatch::AnyStrict,
            groups: Vec::new(),
        };
        let excluded = ["excluded".into()];
        let state = ReadFixture {
            remaining: budget,
            ..Default::default()
        };
        let start = Instant::now();
        let state = if demand {
            store
                .fold_reflect_pages_demand(
                    schema,
                    "bank",
                    ids,
                    &filter,
                    &excluded,
                    state,
                    |state| state.remaining > 0 || state.pages.is_empty(),
                    |state, row| async move { Ok(pack_fixture(state, row)) },
                )
                .await
                .unwrap()
        } else {
            store.fold_reflect_pages(schema,"bank",ids,&filter,&excluded,state, |state,page| async move { Ok(pack_fixture(state,ReflectPageRead::Full(page))) }).await.unwrap()
        };
        (start.elapsed(), state)
    }

    #[tokio::test]
    #[ignore = "release-mode PostgreSQL 18 direct page read benchmark"]
    async fn benchmark_demand_driven_page_reads() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_reflect_page_window_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let table = schema.qualify("mental_models");
        for (kind, repeats) in [
            ("long", 4500),
            ("short", 4),
            ("medium", 80),
            ("midlarge", 500),
            ("bigmedium", 1000),
        ] {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(id,bank_id,name,source_query,content,tags) SELECT $1||n,'bank','Compiler','Compiler',repeat('Compiler evidence and source provenance. 中華. ',$2),ARRAY['team'] FROM generate_series(1,100) n"))).bind(kind).bind(repeats).execute(store.pool()).await.unwrap();
        }
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(id,bank_id,name,source_query,content,tags) VALUES ('empty','bank','Compiler','Compiler','',ARRAY['team']),('hidden','bank','Compiler','Compiler','hidden',ARRAY['private']),('excluded','bank','Compiler','Compiler','excluded',ARRAY['team'])"))).execute(store.pool()).await.unwrap();
        for (kind, count, budget) in [
            ("long", 1, 1000),
            ("long", 20, 1000),
            ("long", 100, 1000),
            ("long", 20, 16000),
            ("medium", 100, 16000),
            ("midlarge", 100, 16000),
            ("bigmedium", 100, 16000),
            ("short", 4, 16000),
            ("short", 100, 16000),
        ] {
            let ids: Vec<_> = (1..=count).map(|n| format!("{kind}{n}")).collect();
            let (_, baseline) = read_fixture(&store, &schema, &ids, budget, false).await;
            let (_, candidate) = read_fixture(&store, &schema, &ids, budget, true).await;
            assert_eq!(
                (&baseline.pages, &baseline.omitted, baseline.remaining),
                (&candidate.pages, &candidate.omitted, candidate.remaining)
            );
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for index in [trial % 2, 1 - trial % 2] {
                    let (elapsed, result) =
                        read_fixture(&store, &schema, &ids, budget, index == 1).await;
                    assert_eq!(
                        (&baseline.pages, &baseline.omitted, baseline.remaining),
                        (&result.pages, &result.omitted, result.remaining)
                    );
                    times[index].push(elapsed);
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "page read {kind} n={count} tokens={budget}: stream {:?} {} text bytes, demand {:?} {} text bytes",
                times[0][3], baseline.transferred, times[1][3], candidate.transferred
            );
        }
        let ids = [
            "missing1", "hidden", "excluded", "missing2", "long1", "long2", "empty", "long1",
            "missing3",
        ]
        .map(str::to_owned);
        let (_, baseline) = read_fixture(&store, &schema, &ids, 1000, false).await;
        let (_, candidate) = read_fixture(&store, &schema, &ids, 1000, true).await;
        assert_eq!(
            (&baseline.pages, &baseline.omitted, baseline.remaining),
            (&candidate.pages, &candidate.omitted, candidate.remaining)
        );
        assert_eq!(
            candidate
                .pages
                .iter()
                .map(|(id, _)| id.as_str())
                .collect::<Vec<_>>(),
            ["long1", "empty"]
        );
        assert_eq!(candidate.omitted, ["long2", "long1"]);
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}
