//! Recall response projections and chunk hydration.
use std::collections::{HashMap, HashSet};

use futures_util::TryStreamExt;
use hs_core::{
    Result,
    types::{FactType, JsonObject, MemoryId},
};
use jiff::Timestamp;
use serde::Deserialize;
use sqlx::{Connection, PgConnection, Postgres, QueryBuilder, Row, postgres::PgRow};
use uuid::Uuid;

use super::RecallFilter;
use crate::{
    PgFactType, PgStore, Schema, db, tags::TagFilter, types::optional_json, units::decode_unit,
};

// Response hydration includes metadata and all fields needed by the public store API.
const RECALL_UNIT_COLUMNS: &str = "m.id,m.bank_id,m.document_id,m.text,m.context,m.event_date,m.occurred_start,
              m.occurred_end,m.mentioned_at,m.fact_type,m.metadata,m.created_at,m.updated_at,m.chunk_id,
              m.tags,m.proof_count,m.source_memory_ids,m.consolidated_at,m.observation_scopes,m.text_signals,
              m.consolidation_failed_at,m.edited_at,m.attachment_ids,m.consolidation_outage_failures,
              m.consolidation_outage_at,NULL::public.vector AS embedding,NULL::text AS search_vector_text";

/// Optional relations and document visibility for one hydration query.
#[derive(Clone, Debug, Default)]
pub struct HydrateOptions {
    pub entities: bool,
    pub chunks: Option<TagFilter>,
    pub source_facts: bool,
    pub attachments: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct HydratedEntity {
    pub id: Uuid,
    pub canonical_name: String,
    pub entity_kind: String,
    pub metadata: JsonObject,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct HydratedChunk {
    pub chunk_id: String,
    pub document_id: String,
    pub chunk_index: i32,
    pub chunk_text: String,
    #[serde(default)]
    pub attachments: Vec<HydratedAttachment>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct HydratedSource {
    pub id: Uuid,
    pub text: String,
    pub fact_type: FactType,
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct HydratedAttachment {
    pub short_id: String,
    pub attachment_hash: String,
    pub media_type: String,
    pub storage_key: String,
    pub kind: String,
    pub byte_size: i64,
    pub filename: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HydratedUnit {
    pub unit: hs_core::types::MemoryUnit,
    pub entities: Vec<HydratedEntity>,
    pub chunk: Option<HydratedChunk>,
    pub source_facts: Vec<HydratedSource>,
    pub attachments: Vec<HydratedAttachment>,
}

/// A ranked fact's roles after token packing. Chunks have an independent budget.
#[derive(Clone, Copy, Debug)]
pub struct HydrationTarget {
    pub id: MemoryId,
    pub result: bool,
    pub chunk: bool,
}

/// Relation data loaded in one query. Each chunk is decoded exactly once.
struct HydratedRows<T> {
    units: HashMap<MemoryId, T>,
    chunks: HashMap<String, HydratedChunk>,
    source_texts: HashMap<MemoryId, String>,
}

impl<T> Default for HydratedRows<T> {
    fn default() -> Self {
        Self {
            units: HashMap::new(),
            chunks: HashMap::new(),
            source_texts: HashMap::new(),
        }
    }
}

/// A final recall fact's text and response fields, required only for results and provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct RecallHydratedFact {
    pub text: String,
    pub context: Option<String>,
    pub document_id: Option<String>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub proof_count: Option<i32>,
    pub metadata: JsonObject,
}

/// A relation's entity identity used by the recall response.
#[derive(Clone, Debug, Deserialize)]
pub struct RecallEntity {
    pub id: Uuid,
    pub canonical_name: String,
}

/// Final response projection. Chunk-only units need only identity and visibility data.
#[derive(Clone, Debug)]
pub struct RecallHydratedUnit {
    pub id: MemoryId,
    pub fact_type: FactType,
    pub chunk_id: Option<String>,
    pub tags: Vec<String>,
    pub updated_at: Timestamp,
    pub source_memory_ids: Option<Vec<MemoryId>>,
    pub fact: Option<RecallHydratedFact>,
    pub entities: Vec<RecallEntity>,
    pub attachments: Vec<HydratedAttachment>,
}

/// How response chunks are fetched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkFetch {
    Inline,
    Batched,
    /// Reflect consumes text but does not present chunk attachment metadata.
    InlineText,
    BatchedText,
}

impl ChunkFetch {
    fn batched(self) -> bool {
        matches!(self, Self::Batched | Self::BatchedText)
    }

    fn attachments(self) -> bool {
        matches!(self, Self::Inline | Self::Batched)
    }
}

/// Ordered provenance IDs and whether a resolvable source was excluded by the budget.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceSelection {
    pub ids: Vec<MemoryId>,
    pub truncated: bool,
}

/// Borrowed source-text lookup from the current hydration snapshot.
#[derive(Clone, Copy)]
pub struct SourceTexts<'a> {
    units: &'a HashMap<MemoryId, RecallHydratedUnit>,
    source_texts: &'a HashMap<MemoryId, String>,
}

impl<'a> SourceTexts<'a> {
    /// Text of a resolvable source, including facts that also appear as results.
    #[must_use]
    pub fn get(&self, id: &MemoryId) -> Option<&'a str> {
        self.units
            .get(id)
            .and_then(|row| row.fact.as_ref())
            .map(|fact| fact.text.as_str())
            .or_else(|| self.source_texts.get(id).map(String::as_str))
    }
}

/// Choose provenance using the actual visible root memberships and source text.
pub type SourceSelector<'a> =
    dyn FnMut(&[&[MemoryId]], SourceTexts<'_>) -> SourceSelection + Send + 'a;

/// How source payloads are selected and loaded.
pub enum SourceFetch<'a> {
    All,
    SelectInline(&'a mut SourceSelector<'a>),
    SelectPayloads(&'a mut SourceSelector<'a>),
}

/// Hydrated units and the optional provenance selection made in the same snapshot.
pub struct HydratedResponse {
    pub units: HashMap<MemoryId, RecallHydratedUnit>,
    pub sources: Option<SourceSelection>,
}

/// Ranked roots, relation options and visibility for response hydration.
pub struct ResponseHydration<'a> {
    pub targets: &'a [HydrationTarget],
    pub include: &'a HydrateOptions,
    pub filter: &'a RecallFilter,
    pub chunk_fetch: ChunkFetch,
    /// Reuse relation lookups for overlapping observation sources.
    pub shared_relations: bool,
    pub source_fetch: SourceFetch<'a>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HydrationMode {
    Legacy,
    Response,
    ResponseText,
    ResponseBudgeted,
}

const ATTACHMENT_JSON: &str =
    "jsonb_build_object('short_id',a.short_id,'attachment_hash',a.attachment_hash,
        'media_type',a.media_type,'storage_key',a.storage_key,'filename',a.filename,
        'kind',a.kind,'byte_size',a.byte_size)";

// D-080: inherited equal short IDs are ordered by document and hash before response deduplication.
const FACT_ATTACHMENT_ORDER: &str = "coalesce(array_position(m.attachment_ids,a.short_id::text),array_position(m.attachment_ids,a.attachment_hash::text)),a.short_id,a.document_id,a.attachment_hash";

const CHUNK_FETCH_BATCH: usize = 16;

impl PgStore {
    /// Hydrate requested units in order, including the legacy source and chunk projections.
    /// # Errors
    /// Propagates invalid tags and database errors.
    pub async fn hydrate_results(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
        include: &HydrateOptions,
    ) -> Result<Vec<HydratedUnit>> {
        let targets: Vec<_> = ids
            .iter()
            .map(|&id| HydrationTarget {
                id,
                result: true,
                chunk: include.chunks.is_some(),
            })
            .collect();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        let hydrated = hydrate_rows(
            &mut conn,
            hydration_sql(s, bank, &targets, include, HydrationMode::Legacy)?,
            decode_hydrated_unit,
        )
        .await?;
        Ok(ids
            .iter()
            .filter_map(|id| {
                let mut row = hydrated.units.get(id)?.clone();
                row.chunk = row
                    .unit
                    .chunk_id
                    .as_ref()
                    .and_then(|id| hydrated.chunks.get(id))
                    .cloned();
                if include.source_facts {
                    row.source_facts = row
                        .unit
                        .source_memory_ids
                        .iter()
                        .flatten()
                        .filter_map(|id| {
                            let unit = &hydrated.units.get(id)?.unit;
                            Some(HydratedSource {
                                id: *id,
                                text: unit.text.clone(),
                                fact_type: unit.fact_type,
                                tags: unit.tags.clone(),
                            })
                        })
                        .collect();
                }
                Some(row)
            })
            .collect())
    }

    /// Load final response facts and consume visible chunks in ranked order.
    /// Returning false from the consumer ends chunk retrieval. Batched chunks and
    /// selected source payloads share one read-only repeatable-read snapshot.
    /// # Errors
    /// Propagates invalid tags and database errors.
    pub async fn hydrate_response(
        &self,
        s: &Schema<'_>,
        bank: &str,
        request: ResponseHydration<'_>,
        mut consume: impl FnMut(HydratedChunk) -> bool + Send,
    ) -> Result<HydratedResponse> {
        if request.targets.is_empty() {
            return Ok(HydratedResponse {
                units: HashMap::new(),
                sources: (!matches!(&request.source_fetch, SourceFetch::All))
                    .then(SourceSelection::default),
            });
        }
        let mut conn = self.acquire().await?;
        let snapshot = matches!(&request.source_fetch, SourceFetch::SelectPayloads(_))
            || (request.chunk_fetch.batched() && request.include.chunks.is_some());
        if snapshot {
            let mut tx = conn
                .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
                .await
                .map_err(db)?;
            let units = hydrate_response_rows(&mut tx, s, bank, request, &mut consume).await?;
            tx.commit().await.map_err(db)?;
            Ok(units)
        } else {
            hydrate_response_rows(&mut conn, s, bank, request, &mut consume).await
        }
    }
}

async fn hydrate_response_rows(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    request: ResponseHydration<'_>,
    consume: &mut (impl FnMut(HydratedChunk) -> bool + Send),
) -> Result<HydratedResponse> {
    let ResponseHydration {
        targets,
        include,
        filter,
        chunk_fetch,
        shared_relations,
        source_fetch,
    } = request;
    let batched = chunk_fetch.batched() && include.chunks.is_some();
    let select_payloads = matches!(&source_fetch, SourceFetch::SelectPayloads(_));
    let mode = if batched {
        HydrationMode::ResponseBudgeted
    } else if !chunk_fetch.attachments() {
        HydrationMode::ResponseText
    } else {
        HydrationMode::Response
    };
    let sql = if shared_relations && (include.entities || include.attachments) {
        shared_relation_sql(s, bank, targets, include, mode, select_payloads)?
    } else {
        hydration_query(s, bank, targets, include, mode, select_payloads)?
    };
    let mut hydrated = hydrate_rows(conn, sql, decode_recall_response).await?;
    let sources = match source_fetch {
        SourceFetch::All => None,
        SourceFetch::SelectInline(select) | SourceFetch::SelectPayloads(select) => {
            let selection = select_provenance(targets, filter, &hydrated, select);
            if select_payloads {
                hydrate_selected_sources(conn, s, bank, &selection.ids, &mut hydrated).await?;
            }
            Some(selection)
        }
    };
    let mut ids = recall_chunk_order(&hydrated.units, targets, filter);
    if let (true, Some(tags)) = (batched, &include.chunks) {
        let mut batch_size = CHUNK_FETCH_BATCH;
        'pages: loop {
            let batch: Vec<_> = ids.by_ref().take(batch_size).collect();
            if batch.is_empty() {
                break;
            }
            for chunk in
                fetch_chunk_batch(conn, s, bank, &batch, tags, chunk_fetch.attachments()).await?
            {
                if !consume(chunk) {
                    break 'pages;
                }
            }
            batch_size = (batch_size * 2).min(256);
        }
    } else {
        for id in ids.by_ref() {
            if let Some(chunk) = hydrated.chunks.remove(id)
                && !consume(chunk)
            {
                break;
            }
        }
    }
    drop(ids);
    Ok(HydratedResponse {
        units: hydrated.units,
        sources,
    })
}

fn select_provenance(
    targets: &[HydrationTarget],
    filter: &RecallFilter,
    hydrated: &HydratedRows<RecallHydratedUnit>,
    select: &mut SourceSelector<'_>,
) -> SourceSelection {
    let groups: Vec<_> = targets
        .iter()
        .filter(|target| target.result)
        .filter_map(|target| hydrated.units.get(&target.id))
        .filter(|root| root.fact_type == FactType::Observation && filter.matches_response(root))
        .map(|root| root.source_memory_ids.as_deref().unwrap_or_default())
        .collect();
    select(
        &groups,
        SourceTexts {
            units: &hydrated.units,
            source_texts: &hydrated.source_texts,
        },
    )
}

async fn hydrate_selected_sources(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    selected: &[MemoryId],
    hydrated: &mut HydratedRows<RecallHydratedUnit>,
) -> Result<()> {
    let ids: Vec<_> = selected
        .iter()
        .copied()
        .filter(|id| hydrated.source_texts.contains_key(id))
        .collect();
    if !ids.is_empty() {
        let statement = format!("SELECT id,context,document_id,occurred_start,occurred_end,mentioned_at,proof_count,metadata
            FROM {} WHERE bank_id=$1 AND id=ANY($2)", s.qualify("memory_units"));
        let mut rows = sqlx::query(sqlx::AssertSqlSafe(statement.clone()))
            .bind(bank)
            .bind(&ids)
            .fetch(conn);
        while let Some(row) = rows.try_next().await.map_err(db)? {
            let id = row.try_get("id").map_err(db)?;
            if let Some(text) = hydrated.source_texts.remove(&id)
                && let Some(unit) = hydrated.units.get_mut(&id)
            {
                unit.fact = Some(decode_recall_fact(&row, text)?);
            }
        }
    }
    hydrated.source_texts.clear();
    Ok(())
}

async fn hydrate_rows<T>(
    conn: &mut PgConnection,
    mut sql: QueryBuilder<Postgres>,
    decode: fn(&PgRow) -> Result<T>,
) -> Result<HydratedRows<T>> {
    let mut rows = sql.build().fetch(conn);
    let mut hydrated = HydratedRows::default();
    while let Some(row) = rows.try_next().await.map_err(db)? {
        if let Some(chunk) = optional_json::<HydratedChunk>(&row, "chunk")? {
            hydrated.chunks.insert(chunk.chunk_id.clone(), chunk);
        }
        let id = row.try_get("id").map_err(db)?;
        if let Some(text) = row
            .try_get::<Option<String>, _>("source_text")
            .map_err(db)?
        {
            hydrated.source_texts.insert(id, text);
        }
        hydrated.units.insert(id, decode(&row)?);
    }
    Ok(hydrated)
}

/// Lazily enumerate unique chunk IDs in ranked root and observation source order.
fn recall_chunk_order<'a>(
    units: &'a HashMap<MemoryId, RecallHydratedUnit>,
    targets: &'a [HydrationTarget],
    filter: &'a RecallFilter,
) -> impl Iterator<Item = &'a str> + 'a {
    let mut seen = HashSet::new();
    targets
        .iter()
        .filter(|target| target.chunk)
        .filter_map(move |target| {
            units
                .get(&target.id)
                .filter(|row| filter.matches_response(row))
        })
        .flat_map(|root| {
            let sources = if root.fact_type == FactType::Observation {
                root.source_memory_ids.as_deref().unwrap_or_default()
            } else {
                &[]
            };
            std::iter::once(&root.id).chain(sources)
        })
        .filter_map(move |id| units.get(id).and_then(|row| row.chunk_id.as_deref()))
        .filter(move |id| seen.insert(*id))
}

fn hydration_sql<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    targets: &[HydrationTarget],
    include: &'a HydrateOptions,
    mode: HydrationMode,
) -> Result<QueryBuilder<Postgres>> {
    hydration_query(s, bank, targets, include, mode, false)
}

fn hydration_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    targets: &[HydrationTarget],
    include: &'a HydrateOptions,
    mode: HydrationMode,
    select_payloads: bool,
) -> Result<QueryBuilder<Postgres>> {
    if !select_payloads
        && !include.source_facts
        && include.chunks.is_none()
        && targets.iter().all(|target| target.result)
    {
        // Ordinary result-only requests need no role aggregation or membership join.
        let mut sql = QueryBuilder::new("");
        push_hydration_columns(&mut sql, mode, false);
        push_recall_relations(&mut sql, s, include, mode)?;
        sql.push(" FROM ").push(s.qualify("memory_units"))
            .push(" m CROSS JOIN (SELECT true AS result,false AS chunk,false AS source) r WHERE m.bank_id=")
            .push_bind(bank).push(" AND m.id=ANY(")
            .push_bind(targets.iter().map(|target| target.id).collect::<Vec<_>>()).push(")");
        return Ok(sql);
    }
    let mut sql = hydration_prefix(s, bank, targets, include, mode, select_payloads);
    push_recall_relations(&mut sql, s, include, mode)?;
    finish_hydration(&mut sql, s, bank);
    Ok(sql)
}

fn hydration_prefix<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    targets: &[HydrationTarget],
    include: &'a HydrateOptions,
    mode: HydrationMode,
    select_sources: bool,
) -> QueryBuilder<Postgres> {
    let mut sql = hydration_roles(s, bank, targets, include, mode, false);
    push_hydration_columns(&mut sql, mode, select_sources);
    sql
}

fn hydration_roles<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    targets: &[HydrationTarget],
    include: &'a HydrateOptions,
    mode: HydrationMode,
    shared_relations: bool,
) -> QueryBuilder<Postgres> {
    let expand_chunks = mode != HydrationMode::Legacy && include.chunks.is_some();
    let expand_sources = include.source_facts || expand_chunks;
    let mut sql = QueryBuilder::new("WITH requested AS (SELECT id,result,chunk FROM unnest(");
    sql.push_bind(targets.iter().map(|r| r.id).collect::<Vec<_>>())
        .push("::uuid[],")
        .push_bind(targets.iter().map(|r| r.result).collect::<Vec<_>>())
        .push("::bool[],")
        .push_bind(targets.iter().map(|r| r.chunk).collect::<Vec<_>>())
        .push("::bool[]) req(id,result,chunk))");
    if !expand_sources && !shared_relations {
        // Only the requested IDs need loading. The final join still enforces bank
        // visibility; coalesce duplicate root requests without a first unit join.
        sql.push(", needed AS (SELECT id,bool_or(result) AS result,bool_or(chunk) AS chunk,false AS source FROM requested GROUP BY id)");
        return sql;
    }
    sql.push(", roots AS (SELECT req.*,m.source_memory_ids,m.fact_type FROM requested req JOIN ")
        .push(s.qualify("memory_units"))
        .push(" m ON m.id=req.id AND m.bank_id=")
        .push_bind(bank);
    sql.push("), memberships AS (SELECT id AS root_id,id AS member_id,result,chunk,true AS direct FROM roots
        UNION ALL SELECT roots.id,src.id,roots.result,roots.chunk,false
        FROM roots CROSS JOIN LATERAL unnest(roots.source_memory_ids) src(id) WHERE (")
        .push_bind(include.source_facts || shared_relations).push(" AND roots.result OR ")
        .push_bind(expand_chunks).push(" AND roots.chunk)");
    if mode != HydrationMode::Legacy {
        sql.push(" AND roots.fact_type='observation'");
    }
    sql.push(
        "), needed AS (SELECT member_id AS id,bool_or(direct AND result) AS result,
        bool_or(chunk AND (direct OR ",
    )
    .push_bind(expand_chunks)
    .push(
        ")) AS chunk,
        bool_or(NOT direct AND result AND ",
    )
    .push_bind(include.source_facts)
    .push(
        ") AS source
        FROM memberships WHERE direct OR (result AND ",
    )
    .push_bind(include.source_facts)
    .push(") OR (chunk AND ")
    .push_bind(expand_chunks)
    .push(") GROUP BY member_id)");
    sql
}

fn push_hydration_columns(
    sql: &mut QueryBuilder<Postgres>,
    mode: HydrationMode,
    select_sources: bool,
) {
    let response = mode != HydrationMode::Legacy;
    sql.push(" SELECT ");
    if response {
        sql.push("m.id,m.fact_type,m.chunk_id,m.tags,m.updated_at,m.source_memory_ids");
        for field in [
            "text",
            "context",
            "document_id",
            "occurred_start",
            "occurred_end",
            "mentioned_at",
            "proof_count",
            "metadata",
        ] {
            sql.push(", CASE WHEN r.result");
            if !select_sources {
                sql.push(" OR r.source");
            }
            sql.push(" THEN m.")
                .push(field)
                .push(" END AS ")
                .push(field);
        }
    } else {
        sql.push(RECALL_UNIT_COLUMNS);
    }
    if select_sources {
        sql.push(", CASE WHEN r.source AND NOT r.result THEN m.text END AS source_text");
    } else {
        sql.push(", NULL::text AS source_text");
    }
}

fn finish_hydration(sql: &mut QueryBuilder<Postgres>, s: &Schema<'_>, bank: &str) {
    sql.push(" FROM needed r JOIN ")
        .push(s.qualify("memory_units"))
        .push(" m ON m.id=r.id AND m.bank_id=")
        .push_bind(bank);
}

fn decode_hydrated_unit(row: &PgRow) -> Result<HydratedUnit> {
    Ok(HydratedUnit {
        unit: decode_unit(row)?,
        entities: optional_json(row, "entities")?.unwrap_or_default(),
        chunk: None,
        source_facts: Vec::new(),
        attachments: optional_json(row, "attachments")?.unwrap_or_default(),
    })
}

fn decode_recall_response(row: &PgRow) -> Result<RecallHydratedUnit> {
    use crate::types::moment;
    let fact = row
        .try_get::<Option<String>, _>("text")
        .map_err(db)?
        .map(|text| decode_recall_fact(row, text))
        .transpose()?;
    Ok(RecallHydratedUnit {
        id: row.try_get("id").map_err(db)?,
        fact_type: row.try_get::<PgFactType, _>("fact_type").map_err(db)?.0,
        chunk_id: row.try_get("chunk_id").map_err(db)?,
        tags: row.try_get("tags").map_err(db)?,
        updated_at: moment(row, "updated_at")?,
        source_memory_ids: row.try_get("source_memory_ids").map_err(db)?,
        fact,
        entities: optional_json(row, "entities")?.unwrap_or_default(),
        attachments: optional_json(row, "attachments")?.unwrap_or_default(),
    })
}

pub(crate) fn decode_recall_fact(row: &PgRow, text: String) -> Result<RecallHydratedFact> {
    use crate::types::{json, optional_moment};
    Ok(RecallHydratedFact {
        text,
        context: row.try_get("context").map_err(db)?,
        document_id: row.try_get("document_id").map_err(db)?,
        occurred_start: optional_moment(row, "occurred_start")?,
        occurred_end: optional_moment(row, "occurred_end")?,
        mentioned_at: optional_moment(row, "mentioned_at")?,
        proof_count: row.try_get("proof_count").map_err(db)?,
        metadata: json(row, "metadata")?,
    })
}

fn push_recall_relations(
    sql: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    include: &HydrateOptions,
    mode: HydrationMode,
) -> Result<()> {
    if include.entities {
        let relations = s.qualify("unit_entities");
        let entities = s.qualify("entities");
        let units = s.qualify("memory_units");
        let fields = if mode == HydrationMode::Legacy {
            "'id',e.id,'canonical_name',e.canonical_name,'entity_kind',e.entity_kind,'metadata',e.metadata"
        } else {
            "'id',e.id,'canonical_name',e.canonical_name"
        };
        sql.push(format_args!(
                ", CASE WHEN r.result THEN (SELECT jsonb_agg(jsonb_build_object({fields}) ORDER BY e.id)
                   FROM (SELECT DISTINCT ue.entity_id FROM {relations} ue
                     WHERE ue.unit_id=m.id
                     UNION
                     SELECT ue.entity_id FROM {units} src JOIN {relations} ue ON ue.unit_id=src.id
                     WHERE m.fact_type='observation' AND src.bank_id=m.bank_id
                       AND src.id=ANY(m.source_memory_ids)
                       AND (src.tags @> m.tags OR src.tags <@ m.tags)
                       AND NOT EXISTS(SELECT 1 FROM {relations} direct WHERE direct.unit_id=m.id)) posting
                   JOIN {entities} e ON e.id=posting.entity_id AND e.bank_id=m.bank_id) END AS entities"
            ));
    } else {
        sql.push(", NULL::jsonb AS entities");
    }
    push_chunk_relation(sql, s, include, mode)?;
    if include.attachments {
        push_fact_attachments(sql, s)?;
    } else {
        sql.push(", NULL::jsonb AS attachments");
    }
    Ok(())
}

fn push_chunk_relation(
    sql: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    include: &HydrateOptions,
    mode: HydrationMode,
) -> Result<()> {
    if let Some(tags) = &include.chunks
        && mode != HydrationMode::ResponseBudgeted
    {
        sql.push(", CASE WHEN r.chunk AND m.chunk_id IS NOT NULL AND ");
        sql.push("row_number() OVER (PARTITION BY m.chunk_id ORDER BY r.chunk DESC,m.id)=1 THEN (SELECT ");
        push_chunk_projection(sql, s, "", mode != HydrationMode::ResponseText);
        sql.push(" WHERE c.chunk_id=m.chunk_id AND c.bank_id=m.bank_id");
        tags.push_sql(sql, "d.tags")?;
        sql.push(") END AS chunk");
    } else {
        sql.push(", NULL::jsonb AS chunk");
    }
    Ok(())
}

// Repeated observation memberships share the expensive posting and attachment lookups.
fn shared_relation_sql<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    targets: &[HydrationTarget],
    include: &'a HydrateOptions,
    mode: HydrationMode,
    select_sources: bool,
) -> Result<QueryBuilder<Postgres>> {
    let mut sql = hydration_roles(s, bank, targets, include, mode, true);
    sql.push(
        ", result_members AS MATERIALIZED (
        SELECT DISTINCT root_id,member_id FROM memberships WHERE result),
        members AS MATERIALIZED (SELECT DISTINCT member_id FROM result_members)",
    );
    if include.entities {
        push_shared_entities(&mut sql, s, bank);
    }
    if include.attachments {
        push_shared_attachments(&mut sql, s, bank);
    }
    push_hydration_columns(&mut sql, mode, select_sources);
    sql.push(if include.entities {
        ", re.data AS entities"
    } else {
        ", NULL::jsonb AS entities"
    });
    sql.push(if include.attachments {
        ", ra.data AS attachments"
    } else {
        ", NULL::jsonb AS attachments"
    });
    push_chunk_relation(&mut sql, s, include, mode)?;
    finish_hydration(&mut sql, s, bank);
    if include.entities {
        sql.push(" LEFT JOIN root_entities re ON re.root_id=m.id");
    }
    if include.attachments {
        sql.push(" LEFT JOIN root_attachments ra ON ra.root_id=m.id");
    }
    Ok(sql)
}

fn push_shared_entities(sql: &mut QueryBuilder<Postgres>, s: &Schema<'_>, bank: &str) {
    let entities = s.qualify("entities");
    let postings = s.qualify("unit_entities");
    sql.push(format_args!(", member_entities AS MATERIALIZED (
        SELECT ue.unit_id AS member_id,ue.entity_id FROM members m JOIN {postings} ue ON ue.unit_id=m.member_id),
        root_entities AS (SELECT p.root_id,jsonb_agg(jsonb_build_object('id',e.id,'canonical_name',e.canonical_name) ORDER BY e.id) AS data
            FROM (SELECT DISTINCT rm.root_id,me.entity_id FROM result_members rm JOIN member_entities me USING(member_id)) p
            JOIN {entities} e ON e.id=p.entity_id AND e.bank_id="))
        .push_bind(bank).push(" GROUP BY p.root_id)");
}

fn push_shared_attachments(sql: &mut QueryBuilder<Postgres>, s: &Schema<'_>, bank: &str) {
    let units = s.qualify("memory_units");
    let attachments = s.qualify("attachments");
    sql.push(format_args!(", member_attachments AS MATERIALIZED (
        SELECT DISTINCT m.id AS member_id,a.* FROM members mm JOIN {units} m ON m.id=mm.member_id
        CROSS JOIN LATERAL unnest(m.attachment_ids) refs(id) JOIN {attachments} a ON a.bank_id=m.bank_id AND a.document_id=m.document_id
            AND (a.short_id=refs.id OR a.attachment_hash=refs.id) WHERE m.bank_id="))
        .push_bind(bank).push(format_args!("),
        root_attachment_rows AS (SELECT DISTINCT rm.root_id,a.bank_id,a.document_id,a.attachment_hash,a.short_id,a.media_type,a.byte_size,a.storage_key,a.kind,a.created_at,a.filename
            FROM result_members rm JOIN member_attachments a USING(member_id)),
        root_attachments AS (SELECT a.root_id,jsonb_agg({ATTACHMENT_JSON}
            ORDER BY {FACT_ATTACHMENT_ORDER}) AS data
            FROM root_attachment_rows a JOIN {units} m ON m.id=a.root_id GROUP BY a.root_id)"));
}

fn push_fact_attachments(sql: &mut QueryBuilder<Postgres>, s: &Schema<'_>) -> Result<()> {
    // D-080: inherited attachments with the same short ID are ordered by
    // document and hash before response-level identifier deduplication.
    sql.push(format_args!(
        ", CASE WHEN r.result THEN (SELECT jsonb_agg({ATTACHMENT_JSON}
        ORDER BY {FACT_ATTACHMENT_ORDER}) FROM ("
    ));
    crate::files::push_fact_attachment_matches(sql, s, None)?;
    sql.push(") a) END AS attachments");
    Ok(())
}

fn push_chunk_projection(
    sql: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    alias: &str,
    attachments: bool,
) {
    sql.push(
        "jsonb_build_object('chunk_id',c.chunk_id,'document_id',c.document_id,
        'chunk_index',c.chunk_index,'chunk_text',c.chunk_text,'attachments',",
    );
    push_chunk_attachments(sql, s, attachments);
    sql.push(")").push(alias);
    push_chunk_join(sql, s);
}

fn push_chunk_attachments(sql: &mut QueryBuilder<Postgres>, s: &Schema<'_>, include: bool) {
    if !include {
        sql.push("'[]'::jsonb");
        return;
    }
    sql.push(format_args!(
        "coalesce((SELECT jsonb_agg({ATTACHMENT_JSON}
        ORDER BY strpos(c.chunk_text,'⟦hs-att:'||a.short_id||'⟧'), a.short_id)"
    ));
    sql.push(" FROM (")
        .push(crate::files::chunk_attachment_matches(s))
        .push(") a");
    sql.push("),'[]')");
}

fn push_chunk_join(sql: &mut QueryBuilder<Postgres>, s: &Schema<'_>) {
    let chunks = s.qualify("chunks");
    let docs = s.qualify("documents");
    sql.push(format_args!(
        " FROM {chunks} c JOIN {docs} d ON d.id=c.document_id AND d.bank_id=c.bank_id"
    ));
}

fn push_chunk_batch_filter<'a>(
    sql: &mut QueryBuilder<Postgres>,
    bank: &'a str,
    ids: &'a [&'a str],
    tags: &'a TagFilter,
) -> Result<()> {
    sql.push(" JOIN unnest(")
        .push_bind(ids)
        .push("::text[]) WITH ORDINALITY req(id,position) ON req.id=c.chunk_id WHERE c.bank_id=")
        .push_bind(bank);
    tags.push_sql(sql, "d.tags")?;
    sql.push(" ORDER BY req.position");
    Ok(())
}

async fn fetch_chunk_batch(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[&str],
    tags: &TagFilter,
    attachments: bool,
) -> Result<Vec<HydratedChunk>> {
    let mut sql = QueryBuilder::new("SELECT c.chunk_id,c.document_id,c.chunk_index,c.chunk_text,");
    push_chunk_attachments(&mut sql, s, attachments);
    sql.push(" AS attachments");
    push_chunk_join(&mut sql, s);
    push_chunk_batch_filter(&mut sql, bank, ids, tags)?;
    let mut rows = sql.build().fetch(conn);
    let mut chunks = Vec::with_capacity(ids.len());
    while let Some(row) = rows.try_next().await.map_err(db)? {
        chunks.push(HydratedChunk {
            chunk_id: row.try_get("chunk_id").map_err(db)?,
            document_id: row.try_get("document_id").map_err(db)?,
            chunk_index: row.try_get("chunk_index").map_err(db)?,
            chunk_text: row.try_get("chunk_text").map_err(db)?,
            attachments: crate::types::json(&row, "attachments")?,
        });
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
    async fn typed_chunk_and_streamed_rank_projections_match() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_projection_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let count = std::env::var("HINDSIGHT_PROJECTION_BENCH_DOCS")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .unwrap_or(8)
            .clamp(8, 500);
        let targets = seed_attachment_fixture(&store, &schema, count).await;
        let ids: Vec<_> = (1..=count).rev().map(|n| format!("chunk{n}")).collect();
        let chunk_ids: Vec<_> = ids
            .iter()
            .map(String::as_str)
            .chain(["missing", "chunk1"])
            .collect();
        let filter = TagFilter::default();
        let run = |typed| {
            let (store, schema, chunk_ids, filter) = (&store, &schema, &chunk_ids, &filter);
            async move {
                let mut conn = store.acquire().await.unwrap();
                if typed {
                    fetch_chunk_batch(&mut conn, schema, "bank", chunk_ids, filter, true)
                        .await
                        .unwrap()
                } else {
                    let mut sql = QueryBuilder::new("SELECT ");
                    push_chunk_projection(&mut sql, schema, " AS chunk", true);
                    push_chunk_batch_filter(&mut sql, "bank", chunk_ids, filter).unwrap();
                    sql.build()
                        .fetch_all(&mut *conn)
                        .await
                        .unwrap()
                        .iter()
                        .map(|row| crate::types::json::<HydratedChunk>(row, "chunk").unwrap())
                        .collect()
                }
            }
        };
        let expected = run(false).await;
        assert_eq!(expected.len(), usize::try_from(count + 1).unwrap());
        assert_eq!(expected, run(true).await);
        compare_text_only_chunks(&store, &schema, &targets, &filter).await;
        if count >= 50 {
            let mut samples = [Vec::new(), Vec::new()];
            for trial in 0..20 {
                for which in [trial % 2, 1 - trial % 2] {
                    let start = std::time::Instant::now();
                    let actual = run(which == 1).await;
                    samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
                    assert_eq!(actual, expected);
                }
            }
            for sample in &mut samples {
                sample.sort_by(f64::total_cmp);
            }
            println!(
                "typed chunk projection {count} distinct chunks: {:.3} ms -> {:.3} ms",
                samples[0][10], samples[1][10]
            );
        }
        compare_rank_stream(&store, &schema, &targets, count).await;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    async fn compare_text_only_chunks(
        store: &PgStore,
        schema: &Schema<'_>,
        targets: &[HydrationTarget],
        filter: &TagFilter,
    ) {
        let include = HydrateOptions {
            entities: true,
            chunks: Some(filter.clone()),
            source_facts: false,
            attachments: true,
        };
        let recall_filter = RecallFilter::default();
        let projection = |chunk_fetch| {
            let (store, schema, targets, include, recall_filter) =
                (store, schema, targets, &include, &recall_filter);
            async move {
                let mut chunks = Vec::new();
                let result = store
                    .hydrate_response(
                        schema,
                        "bank",
                        ResponseHydration {
                            targets,
                            include,
                            filter: recall_filter,
                            chunk_fetch,
                            shared_relations: false,
                            source_fetch: SourceFetch::All,
                        },
                        |chunk| {
                            chunks.push(chunk);
                            true
                        },
                    )
                    .await
                    .unwrap();
                (result.units, chunks)
            }
        };
        for (full, text) in [
            (ChunkFetch::Inline, ChunkFetch::InlineText),
            (ChunkFetch::Batched, ChunkFetch::BatchedText),
        ] {
            let (full_units, mut full_chunks) = projection(full).await;
            let (text_units, text_chunks) = projection(text).await;
            assert!(
                full_chunks
                    .iter()
                    .any(|chunk| !chunk.attachments.is_empty())
            );
            for chunk in &mut full_chunks {
                chunk.attachments.clear();
            }
            assert_eq!(full_chunks, text_chunks);
            assert!(full_units.values().any(|unit| !unit.attachments.is_empty()));
            for (id, unit) in full_units {
                assert_eq!(unit.attachments, text_units[&id].attachments);
                assert!(
                    unit.entities
                        .iter()
                        .map(|e| (e.id, &e.canonical_name))
                        .eq(text_units[&id]
                            .entities
                            .iter()
                            .map(|e| (e.id, &e.canonical_name)))
                );
            }
        }
    }

    async fn compare_rank_stream(
        store: &PgStore,
        schema: &Schema<'_>,
        targets: &[HydrationTarget],
        count: i32,
    ) {
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET text=repeat(text || ' mixed evidence 中文 ',300) WHERE fact_type='world'",schema.qualify("memory_units")))).execute(store.pool()).await.unwrap();
        let ids: Vec<_> = targets.iter().map(|r| r.id).collect();
        let run = |streamed, hints| {
            let ids = &ids;
            async move {
                let mut rows = if streamed {
                    store
                        .recall_units(schema, "bank", ids, hints)
                        .await
                        .unwrap()
                } else {
                    let sql = super::super::recall_rank_sql(schema, hints);
                    let mut conn = store.acquire().await.unwrap();
                    sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
                        .bind("bank")
                        .bind(ids)
                        .fetch_all(&mut *conn)
                        .await
                        .unwrap()
                        .iter()
                        .map(|row| super::super::decode_rank_unit(row).unwrap())
                        .collect()
                };
                rows.sort_by_key(|row| row.id);
                rows
            }
        };
        for hints in [false, true] {
            let expected = run(false, hints).await;
            assert_eq!(expected, run(true, hints).await);
            if count >= 50 {
                let mut samples = [Vec::new(), Vec::new()];
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        let actual = run(which == 1, hints).await;
                        samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
                        assert_eq!(actual, expected);
                    }
                }
                for sample in &mut samples {
                    sample.sort_by(f64::total_cmp);
                }
                println!(
                    "streamed rank projection {} rows, hints={hints}: {:.3} ms -> {:.3} ms",
                    ids.len(),
                    samples[0][10],
                    samples[1][10]
                );
            }
        }
    }

    #[tokio::test]
    #[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
    async fn selected_source_payloads_match_full_hydration() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_source_plan_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let count = std::env::var("HINDSIGHT_SOURCE_BENCH_ROWS")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(300)
            .clamp(128, 6000);
        let targets = seed_provenance(&store, &schema, count).await;
        let run = |budgeted| source_fixture_query(&store, &schema, &targets, budgeted);
        let full = run(false).await;
        let selected = run(true).await;
        assert_eq!(full.0, selected.0);
        assert_ne!(selected.0, []);
        assert!(selected.1 < full.1);
        let mut select_none = |groups: &[&[MemoryId]], texts: SourceTexts<'_>| {
            assert_eq!(groups.len(), 8);
            assert_eq!(
                groups[0]
                    .iter()
                    .filter(|id| texts.get(id).is_some())
                    .count(),
                usize::try_from(count).unwrap()
            );
            SourceSelection {
                ids: Vec::new(),
                truncated: true,
            }
        };
        let roots_only = store
            .hydrate_response(
                &schema,
                "bank",
                ResponseHydration {
                    targets: &targets,
                    include: &HydrateOptions {
                        source_facts: true,
                        ..Default::default()
                    },
                    filter: &RecallFilter::default(),
                    chunk_fetch: ChunkFetch::Inline,
                    shared_relations: false,
                    source_fetch: SourceFetch::SelectPayloads(&mut select_none),
                },
                |_| true,
            )
            .await
            .unwrap();
        assert_eq!(
            roots_only
                .units
                .values()
                .filter(|row| row.fact.is_some())
                .count(),
            targets.len()
        );
        if std::env::var_os("HINDSIGHT_SOURCE_BENCH_ROWS").is_some() {
            let mut samples = [Vec::new(), Vec::new()];
            for trial in 0..20 {
                for which in [trial % 2, 1 - trial % 2] {
                    let now = std::time::Instant::now();
                    let actual = run(which == 1).await;
                    samples[which].push(now.elapsed().as_secs_f64() * 1000.0);
                    assert_eq!(actual.0, full.0);
                }
            }
            for sample in &mut samples {
                sample.sort_by(f64::total_cmp);
            }
            println!(
                "source hydration {count} source facts, {} payloads -> {}: {:.3} ms -> {:.3} ms",
                full.1, selected.1, samples[0][10], samples[1][10]
            );
        }
        compare_source_followup(&store, &schema, &targets, count).await;
        compare_root_hydration(&store, &schema, count).await;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    async fn compare_source_followup(
        store: &PgStore,
        schema: &Schema<'_>,
        targets: &[HydrationTarget],
        count: i32,
    ) {
        let include = HydrateOptions {
            source_facts: true,
            ..Default::default()
        };
        let filter = RecallFilter::default();
        let mut samples = [Vec::new(), Vec::new()];
        let mut expected = None;
        for trial in 0..if std::env::var_os("HINDSIGHT_SOURCE_BENCH_ROWS").is_some() {
            20
        } else {
            1
        } {
            for which in [trial % 2, 1 - trial % 2] {
                let mut conn = store.acquire().await.unwrap();
                let mut tx = conn
                    .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    .await
                    .unwrap();
                let mut sql = hydration_prefix(
                    schema,
                    "bank",
                    targets,
                    &include,
                    HydrationMode::Response,
                    true,
                );
                push_recall_relations(&mut sql, schema, &include, HydrationMode::Response).unwrap();
                finish_hydration(&mut sql, schema, "bank");
                let mut hydrated = hydrate_rows(&mut tx, sql, decode_recall_response)
                    .await
                    .unwrap();
                let selection =
                    select_provenance(targets, &filter, &hydrated, &mut choose_provenance);
                let start = std::time::Instant::now();
                if which == 0 {
                    let targets: Vec<_> = selection
                        .ids
                        .iter()
                        .copied()
                        .filter(|id| hydrated.source_texts.contains_key(id))
                        .map(|id| HydrationTarget {
                            id,
                            result: true,
                            chunk: false,
                        })
                        .collect();
                    let empty = HydrateOptions::default();
                    let sql =
                        hydration_sql(schema, "bank", &targets, &empty, HydrationMode::Response)
                            .unwrap();
                    let selected = hydrate_rows(&mut tx, sql, decode_recall_response)
                        .await
                        .unwrap();
                    hydrated.units.extend(selected.units);
                } else {
                    hydrate_selected_sources(
                        &mut tx,
                        schema,
                        "bank",
                        &selection.ids,
                        &mut hydrated,
                    )
                    .await
                    .unwrap();
                }
                samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
                tx.commit().await.unwrap();
                let actual: Vec<_> = selection
                    .ids
                    .iter()
                    .map(|id| (*id, hydrated.units[id].fact.clone().unwrap()))
                    .collect();
                if let Some(expected) = &expected {
                    assert_eq!(&actual, expected);
                } else {
                    expected = Some(actual);
                }
            }
        }
        if samples[0].len() == 20 {
            for sample in &mut samples {
                sample.sort_by(f64::total_cmp);
            }
            println!(
                "selected-source followup {count} sources: {:.3} ms -> {:.3} ms",
                samples[0][10], samples[1][10]
            );
        }
    }

    async fn compare_root_hydration(store: &PgStore, schema: &Schema<'_>, count: i32) {
        let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {} WHERE fact_type='world' ORDER BY id",
            schema.qualify("memory_units")
        )))
        .fetch_all(store.pool())
        .await
        .unwrap();
        let include = HydrateOptions {
            entities: true,
            attachments: true,
            ..Default::default()
        };
        for limit in [25, 300, ids.len()]
            .into_iter()
            .filter(|&n| n <= ids.len())
            .collect::<std::collections::BTreeSet<_>>()
        {
            let targets: Vec<_> = ids[..limit]
                .iter()
                .copied()
                .chain([ids[0], Uuid::nil()])
                .map(|id| HydrationTarget {
                    id,
                    result: true,
                    chunk: false,
                })
                .collect();
            let run = |direct| {
                let (include, targets) = (&include, &targets);
                async move {
                    let sql = if direct {
                        hydration_sql(schema, "bank", targets, include, HydrationMode::Response)
                            .unwrap()
                    } else {
                        root_hydration_reference(schema, "bank", targets, include).unwrap()
                    };
                    let mut conn = store.acquire().await.unwrap();
                    hydrate_rows(&mut conn, sql, decode_recall_response)
                        .await
                        .unwrap()
                }
            };
            let expected = run(false).await;
            assert_eq!(expected.units.len(), limit);
            assert_shared_relation_parity(&expected, &run(true).await);
            if std::env::var_os("HINDSIGHT_SOURCE_BENCH_ROWS").is_some() {
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        let result = run(which == 1).await;
                        times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                        assert_eq!(result.units.len(), limit);
                    }
                }
                for sample in &mut times {
                    sample.sort_by(f64::total_cmp);
                }
                println!(
                    "root hydration {limit}/{count}: {:.3} ms -> {:.3} ms",
                    times[0][10], times[1][10]
                );
            }
        }
    }

    fn root_hydration_reference<'a>(
        s: &Schema<'_>,
        bank: &'a str,
        targets: &[HydrationTarget],
        include: &'a HydrateOptions,
    ) -> Result<QueryBuilder<Postgres>> {
        let mut sql = QueryBuilder::new(
            "WITH roots AS (SELECT req.*,m.source_memory_ids,m.fact_type FROM unnest(",
        );
        sql.push_bind(targets.iter().map(|r|r.id).collect::<Vec<_>>()).push("::uuid[],")
            .push_bind(targets.iter().map(|r|r.result).collect::<Vec<_>>()).push("::bool[],")
            .push_bind(targets.iter().map(|r|r.chunk).collect::<Vec<_>>()).push("::bool[]) req(id,result,chunk) JOIN ")
            .push(s.qualify("memory_units")).push(" m ON m.id=req.id AND m.bank_id=").push_bind(bank)
            .push("), roles AS (SELECT id,result,chunk,false AS source FROM roots), needed AS (SELECT id,bool_or(result) AS result,bool_or(chunk) AS chunk,bool_or(source) AS source FROM roles GROUP BY id)");
        push_hydration_columns(&mut sql, HydrationMode::Response, false);
        push_recall_relations(&mut sql, s, include, HydrationMode::Response)?;
        finish_hydration(&mut sql, s, bank);
        Ok(sql)
    }

    type ProvenanceFixture = (Vec<(MemoryId, String, JsonObject)>, usize);

    async fn source_fixture_query(
        store: &PgStore,
        schema: &Schema<'_>,
        targets: &[HydrationTarget],
        budgeted: bool,
    ) -> ProvenanceFixture {
        let include = &HydrateOptions {
            source_facts: true,
            ..Default::default()
        };
        let filter = &RecallFilter::default();
        let mut select = choose_provenance;
        let hydrated = store
            .hydrate_response(
                schema,
                "bank",
                ResponseHydration {
                    targets,
                    include,
                    filter,
                    chunk_fetch: ChunkFetch::Inline,
                    shared_relations: false,
                    source_fetch: if budgeted {
                        SourceFetch::SelectPayloads(&mut select)
                    } else {
                        SourceFetch::SelectInline(&mut select)
                    },
                },
                |_| true,
            )
            .await
            .unwrap();
        let picked = hydrated.sources.unwrap().ids;
        let units = hydrated.units;
        let payloads: Vec<_> = picked
            .iter()
            .map(|id| {
                let fact = units[id].fact.as_ref().unwrap();
                (*id, fact.text.clone(), fact.metadata.clone())
            })
            .collect();
        (
            payloads,
            units.values().filter(|row| row.fact.is_some()).count(),
        )
    }

    async fn seed_provenance(
        store: &PgStore,
        schema: &Schema<'_>,
        count: i32,
    ) -> Vec<HydrationTarget> {
        let units = schema.qualify("memory_units");
        let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,text,fact_type,metadata)
            SELECT md5('source'||n)::uuid,'bank',repeat('source evidence ',20)||n,'world',jsonb_build_object('payload',repeat(md5(n::text),256))
            FROM generate_series(1,$1) n RETURNING id")))
            .bind(count).fetch_all(store.pool()).await.unwrap();
        let roots: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids)
            SELECT 'bank','observation '||n,'observation',$1::uuid[] FROM generate_series(1,8) n RETURNING id")))
            .bind(&ids).fetch_all(store.pool()).await.unwrap();
        roots
            .into_iter()
            .chain(ids.iter().take(1).copied())
            .map(|id| HydrationTarget {
                id,
                result: true,
                chunk: false,
            })
            .collect()
    }

    fn choose_provenance(groups: &[&[MemoryId]], texts: SourceTexts<'_>) -> SourceSelection {
        let mut seen = HashSet::new();
        let mut remaining = 4096;
        let mut truncated = false;
        let ids = groups
            .iter()
            .flat_map(|group| group.iter())
            .filter_map(|id| {
                if !seen.insert(*id) {
                    return None;
                }
                let text = texts.get(id)?;
                let Some(count) =
                    hs_core::tokens::Encoding::O200kBase.count_at_most(text, remaining)
                else {
                    truncated = true;
                    return None;
                };
                remaining -= count;
                Some(*id)
            })
            .collect();
        SourceSelection { ids, truncated }
    }

    #[tokio::test]
    #[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
    async fn indexed_attachments_match_scan() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_attachment_plan_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let count = std::env::var("HINDSIGHT_ATTACHMENT_BENCH_DOCS")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .unwrap_or(8)
            .clamp(8, 500);
        let targets = seed_attachment_fixture(&store, &schema, count).await;
        for with_chunks in [false, true] {
            let include = HydrateOptions {
                entities: false,
                chunks: with_chunks.then(TagFilter::default),
                attachments: true,
                source_facts: true,
            };
            let scan = attachment_fixture_query(&store, &schema, &targets, &include, false).await;
            let indexed = attachment_fixture_query(&store, &schema, &targets, &include, true).await;
            assert_attachment_parity(&scan, &indexed, with_chunks);
            if count >= 50 {
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let indexed = which == 1;
                        let start = std::time::Instant::now();
                        let rows =
                            attachment_fixture_query(&store, &schema, &targets, &include, indexed)
                                .await;
                        times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                        std::hint::black_box(rows);
                    }
                }
                for samples in &mut times {
                    samples.sort_by(f64::total_cmp);
                }
                println!(
                    "attachment lookup ({count} documents, chunks={with_chunks}): {:.3} ms -> {:.3} ms",
                    times[0][10], times[1][10]
                );
            }
        }
        compare_shared_relations(&store, &schema, &targets, count).await;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    #[tokio::test]
    #[ignore = "paired HTTP attachment hydration benchmark, requires PostgreSQL 18"]
    async fn http_attachment_hydration_matches_scan() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_http_attach_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let count = std::env::var("HINDSIGHT_ATTACHMENT_BENCH_DOCS")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .unwrap_or(8)
            .clamp(8, 100);
        let targets = seed_attachment_fixture(&store, &schema, count).await;
        compare_http_chunk_attachments(&store, &schema, count).await;
        compare_http_memory_attachments(&store, &schema, &targets, count).await;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    async fn seed_http_memory_scope(store: &PgStore, s: &Schema<'_>) -> (Uuid, Uuid, Uuid, String) {
        let units = s.qualify("memory_units");
        let archive = s.qualify("invalidated_memory_units");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {units} SET tags=ARRAY['visible'];"
        )))
        .execute(store.pool())
        .await
        .unwrap();
        let hidden: Uuid = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "UPDATE {units} SET tags=ARRAY['hidden'] WHERE document_id='doc2' RETURNING id"
        )))
        .fetch_one(store.pool())
        .await
        .unwrap();
        let observation: Uuid = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {units} WHERE text='observation 1'"
        )))
        .fetch_one(store.pool())
        .await
        .unwrap();
        let archived = Uuid::new_v4();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {archive}(id,bank_id,document_id,text,tags,attachment_ids) VALUES
            ($1,'bank','doc1','archive',ARRAY['visible'],ARRAY[md5('att1:99')]),
            ($2,'bank','doc1','hidden archive',ARRAY['visible'],ARRAY[md5('att1:1')])"
        )))
        .bind(archived)
        .bind(hidden)
        .execute(store.pool())
        .await
        .unwrap();
        let legacy = store
            .attachments_for_retain_documents(s, "bank", &["doc1".into()], true)
            .await
            .unwrap();
        let legacy_id: String = sqlx::query_scalar("SELECT left(md5('att1:99'),12)")
            .fetch_one(store.pool())
            .await
            .unwrap();
        assert!(legacy["doc1"].iter().any(|row| row.short_id == legacy_id));
        // An attachment retained only by an archived full-hash reference is
        // still available to the ordinary bank attachment download path.
        assert!(
            store
                .bank_attachment(
                    s,
                    "bank",
                    &legacy_id,
                    &hs_core::RequestContext::internal(s.as_str())
                )
                .await
                .unwrap()
                .is_some()
        );
        (hidden, archived, observation, legacy_id)
    }

    async fn compare_http_memory_attachments(
        store: &PgStore,
        s: &Schema<'_>,
        targets: &[HydrationTarget],
        count: i32,
    ) {
        use hs_core::types::{TagGroup, TagsMatch};
        let (hidden, archived, observation, legacy_id) = seed_http_memory_scope(store, s).await;
        let scope = TagFilter {
            groups: vec![TagGroup::Leaf {
                tags: vec!["visible".into()],
                r#match: TagsMatch::AnyStrict,
                resolve: hs_core::types::TagResolution::Exact,
            }],
            ..Default::default()
        };
        assert!(
            store
                .attachments_for_memories(s, "bank", &[hidden], &scope.groups)
                .await
                .unwrap()
                .is_empty()
        );
        let mut ids = vec![hidden, archived, observation];
        ids.extend(
            targets
                .iter()
                .map(|target| target.id)
                .filter(|id| !(*id == hidden || *id == observation))
                .take(97),
        );
        let mut times = [Vec::new(), Vec::new()];
        for trial in 0..=if count >= 50 { 10 } else { 0 } {
            let mut results = [serde_json::Value::Null, serde_json::Value::Null];
            for variant in [trial % 2, 1 - trial % 2] {
                let start = std::time::Instant::now();
                let (mut details, attachments) = if variant == 0 {
                    let read = store
                        .lookup_memories_scoped(s, "bank", &ids, &scope)
                        .await
                        .unwrap();
                    let visible = read.items.iter().map(|(id, _, _)| *id).collect::<Vec<_>>();
                    let attachments = store
                        .attachments_for_memories(s, "bank", &visible, &scope.groups)
                        .await
                        .unwrap()
                        .into_iter()
                        .map(|(id, rows)| (Uuid::parse_str(&id).unwrap(), rows))
                        .collect();
                    (read, attachments)
                } else {
                    store
                        .lookup_memories_with_attachments(s, "bank", &ids, &scope)
                        .await
                        .unwrap()
                };
                if trial > 0 {
                    times[variant].push(start.elapsed().as_secs_f64() * 1000.);
                }
                assert!(!details.items.iter().any(|(id, _, _)| *id == hidden));
                assert!(!attachments.contains_key(&hidden));
                assert_eq!(attachments[&archived].len(), 1);
                assert_eq!(attachments[&archived][0].document_id, "doc1");
                assert_eq!(attachments[&archived][0].short_id, legacy_id);
                assert!(
                    attachments[&observation]
                        .iter()
                        .all(|row| row.document_id == "doc1")
                );
                details.items.sort_by_key(|(id, _, _)| *id);
                results[variant] = serde_json::json!([details.items, details.sources, attachments]);
            }
            assert_eq!(results[0], results[1]);
        }
        if count >= 50 {
            for samples in &mut times {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "HTTP memory details and attachments ({} ids, {count} docs): {:.3} ms -> {:.3} ms",
                ids.len(),
                times[0][5],
                times[1][5]
            );
        }
    }

    async fn compare_http_chunk_attachments(store: &PgStore, s: &Schema<'_>, count: i32) {
        let ids = (1..=count).map(|n| format!("chunk{n}")).collect::<Vec<_>>();
        let chunks = s.qualify("chunks");
        let attachments = s.qualify("attachments");
        let scan = format!(
            "SELECT c.chunk_id,to_jsonb(a) FROM {chunks} c JOIN {attachments} a ON a.bank_id=c.bank_id AND a.document_id=c.document_id WHERE c.bank_id=$1 AND c.chunk_id=ANY($2) AND strpos(c.chunk_text,'⟦hs-att:'||a.short_id||'⟧')>0 ORDER BY c.chunk_id,a.short_id"
        );
        let mut times = [Vec::new(), Vec::new()];
        for trial in 0..=if count >= 50 { 10 } else { 0 } {
            let mut results = [serde_json::Value::Null, serde_json::Value::Null];
            for variant in [trial % 2, 1 - trial % 2] {
                let start = std::time::Instant::now();
                let actual = if variant == 0 {
                    let rows: Vec<(String, sqlx::types::Json<crate::StoredAttachment>)> =
                        sqlx::query_as(sqlx::AssertSqlSafe(scan.clone()))
                            .bind("bank")
                            .bind(&ids)
                            .fetch_all(store.pool())
                            .await
                            .unwrap();
                    crate::files::group_attachment_rows(rows)
                } else {
                    store.attachments_for_chunks(s, "bank", &ids).await.unwrap()
                };
                if trial > 0 {
                    times[variant].push(start.elapsed().as_secs_f64() * 1000.);
                }
                results[variant] = serde_json::to_value(actual).unwrap();
            }
            assert_eq!(results[0], results[1]);
        }
        if count >= 50 {
            for samples in &mut times {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "HTTP chunk attachments ({count} docs, 100 refs/doc): {:.3} ms -> {:.3} ms",
                times[0][5], times[1][5]
            );
        }
    }

    async fn compare_shared_relations(
        store: &PgStore,
        schema: &Schema<'_>,
        targets: &[HydrationTarget],
        count: i32,
    ) {
        let units = schema.qualify("memory_units");
        let entities = schema.qualify("entities");
        let postings = schema.qualify("unit_entities");
        let source_ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {units} WHERE fact_type='world' ORDER BY text"
        )))
        .fetch_all(store.pool())
        .await
        .unwrap();
        assert_eq!(source_ids.len(), usize::try_from(count).unwrap());
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {entities}(id,bank_id,canonical_name) SELECT md5('shared-entity'||n)::uuid,'bank','entity '||n FROM generate_series(1,16) n")))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {postings}(unit_id,entity_id) SELECT src.id,md5('shared-entity'||(mod(src.ord+n,16)+1))::uuid
            FROM unnest($1::uuid[]) WITH ORDINALITY src(id,ord) CROSS JOIN generate_series(1,3) n")))
            .bind(&source_ids).execute(store.pool()).await.unwrap();
        let shared: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids)
            SELECT 'bank','shared observation '||n,'observation',$1::uuid[] FROM generate_series(1,$2) n RETURNING id")))
            .bind(&source_ids[..source_ids.len().min(40)]).bind(count / 2).fetch_all(store.pool()).await.unwrap();
        let mut targets = targets.to_vec();
        targets.extend(shared.into_iter().map(|id| HydrationTarget {
            id,
            result: true,
            chunk: false,
        }));
        let include = HydrateOptions {
            entities: true,
            attachments: true,
            source_facts: true,
            chunks: None,
        };
        let run = |batched| {
            let (targets, include) = (&targets, &include);
            async move {
                let sql = if batched {
                    shared_relation_sql(
                        schema,
                        "bank",
                        targets,
                        include,
                        HydrationMode::Response,
                        false,
                    )
                    .unwrap()
                } else {
                    hydration_sql(schema, "bank", targets, include, HydrationMode::Response)
                        .unwrap()
                };
                let mut conn = store.acquire().await.unwrap();
                hydrate_rows(&mut conn, sql, decode_recall_response)
                    .await
                    .unwrap()
            }
        };
        let baseline = run(false).await;
        let compare = |candidate: &HydratedRows<RecallHydratedUnit>| {
            assert_shared_relation_parity(&baseline, candidate);
        };
        compare(&run(true).await);
        if count >= 50 {
            let mut samples = [Vec::new(), Vec::new()];
            for trial in 0..20 {
                for which in [trial % 2, 1 - trial % 2] {
                    let start = std::time::Instant::now();
                    let actual = run(which == 1).await;
                    samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
                    compare(&actual);
                }
            }
            for sample in &mut samples {
                sample.sort_by(f64::total_cmp);
            }
            println!(
                "shared relations {count} documents, {} shared observations: {:.3} ms -> {:.3} ms",
                count / 2,
                samples[0][10],
                samples[1][10]
            );
        }
        compare_shared_include_options(store, schema, &targets).await;
    }

    fn assert_shared_relation_parity(
        baseline: &HydratedRows<RecallHydratedUnit>,
        candidate: &HydratedRows<RecallHydratedUnit>,
    ) {
        assert_eq!(candidate.units.len(), baseline.units.len());
        assert_eq!(candidate.chunks, baseline.chunks);
        for (id, row) in &baseline.units {
            let other = &candidate.units[id];
            assert_eq!(row.fact, other.fact);
            assert_eq!(row.fact_type, other.fact_type);
            assert_eq!(row.source_memory_ids, other.source_memory_ids);
            assert_eq!(row.tags, other.tags);
            assert_eq!(row.attachments, other.attachments);
            let entities = |row: &RecallHydratedUnit| {
                row.entities
                    .iter()
                    .map(|e| (e.id, e.canonical_name.clone()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(entities(row), entities(other));
        }
    }

    async fn compare_shared_include_options(
        store: &PgStore,
        schema: &Schema<'_>,
        targets: &[HydrationTarget],
    ) {
        for entities in [false, true] {
            let include = HydrateOptions {
                entities,
                attachments: !entities,
                chunks: Some(TagFilter::default()),
                source_facts: false,
            };
            let mut conn = store.acquire().await.unwrap();
            let normal = hydrate_rows(
                &mut conn,
                hydration_sql(schema, "bank", targets, &include, HydrationMode::Response).unwrap(),
                decode_recall_response,
            )
            .await
            .unwrap();
            let shared = hydrate_rows(
                &mut conn,
                shared_relation_sql(
                    schema,
                    "bank",
                    targets,
                    &include,
                    HydrationMode::Response,
                    false,
                )
                .unwrap(),
                decode_recall_response,
            )
            .await
            .unwrap();
            assert_shared_relation_parity(&normal, &shared);
        }
    }

    fn assert_attachment_parity(
        scan: &HydratedRows<RecallHydratedUnit>,
        indexed: &HydratedRows<RecallHydratedUnit>,
        with_chunks: bool,
    ) {
        assert_eq!(scan.chunks, indexed.chunks);
        assert_eq!(scan.units.len(), indexed.units.len());
        assert!(scan.units.values().any(|row| !row.attachments.is_empty()));
        for (id, row) in &scan.units {
            assert_eq!(row.attachments, indexed.units[id].attachments);
        }
        let duplicate = indexed
            .units
            .values()
            .find(|row| {
                row.fact_type == FactType::Observation
                    && row
                        .attachments
                        .iter()
                        .filter(|attachment| attachment.short_id == "x")
                        .count()
                        == 2
            })
            .unwrap();
        assert_eq!(
            duplicate
                .attachments
                .iter()
                .filter(|attachment| attachment.short_id == "x")
                .map(|attachment| attachment.storage_key.as_str())
                .collect::<Vec<_>>(),
            ["file", "file2"]
        );
        if with_chunks {
            let marker_ids = &indexed.chunks["chunk1"].attachments;
            for id in ["x", "⟦hs-att:x", "a", "a⟧b", ""] {
                assert!(marker_ids.iter().any(|row| row.short_id == id));
            }
        }
    }

    async fn attachment_fixture_query(
        store: &PgStore,
        s: &Schema<'_>,
        targets: &[HydrationTarget],
        include: &HydrateOptions,
        indexed: bool,
    ) -> HydratedRows<RecallHydratedUnit> {
        let mut conn = store.acquire().await.unwrap();
        hydrate_rows(
            &mut conn,
            if indexed {
                hydration_sql(s, "bank", targets, include, HydrationMode::Response).unwrap()
            } else {
                scan_attachment_sql(s, "bank", targets, include).unwrap()
            },
            decode_recall_response,
        )
        .await
        .unwrap()
    }

    fn scan_attachment_sql<'a>(
        s: &Schema<'_>,
        bank: &'a str,
        targets: &[HydrationTarget],
        include: &'a HydrateOptions,
    ) -> Result<QueryBuilder<Postgres>> {
        let mut sql = hydration_prefix(s, bank, targets, include, HydrationMode::Response, false);
        let units = s.qualify("memory_units");
        let attachments = s.qualify("attachments");
        let chunks = s.qualify("chunks");
        let docs = s.qualify("documents");
        sql.push(", NULL::jsonb AS entities");
        if let Some(tags) = &include.chunks {
            sql.push(format_args!(", CASE WHEN r.chunk AND m.chunk_id IS NOT NULL AND row_number() OVER (PARTITION BY m.chunk_id ORDER BY r.chunk DESC,m.id)=1 THEN
                (SELECT jsonb_build_object('chunk_id',c.chunk_id,'document_id',c.document_id,'chunk_index',c.chunk_index,'chunk_text',c.chunk_text,'attachments',
                coalesce((SELECT jsonb_agg({ATTACHMENT_JSON} ORDER BY strpos(c.chunk_text,'⟦hs-att:'||a.short_id||'⟧'),a.short_id)
                FROM {attachments} a WHERE a.bank_id=c.bank_id AND a.document_id=c.document_id
                    AND strpos(c.chunk_text,'⟦hs-att:'||a.short_id||'⟧')>0),'[]'))
                FROM {chunks} c JOIN {docs} d ON d.id=c.document_id AND d.bank_id=c.bank_id
                WHERE c.chunk_id=m.chunk_id AND c.bank_id=m.bank_id"));
            tags.push_sql(&mut sql, "d.tags")?;
            sql.push(") END AS chunk");
        } else {
            sql.push(", NULL::jsonb AS chunk");
        }
        sql.push(format_args!(", CASE WHEN r.result THEN (SELECT jsonb_agg({ATTACHMENT_JSON}
            ORDER BY {FACT_ATTACHMENT_ORDER})
            FROM {attachments} a WHERE a.bank_id=m.bank_id AND (
                (a.document_id=m.document_id AND (a.short_id=ANY(m.attachment_ids) OR a.attachment_hash=ANY(m.attachment_ids)))
                OR (m.fact_type='observation' AND EXISTS (SELECT 1 FROM {units} src
                    WHERE src.id=ANY(m.source_memory_ids) AND src.bank_id=m.bank_id AND src.document_id=a.document_id
                    AND (a.short_id=ANY(src.attachment_ids) OR a.attachment_hash=ANY(src.attachment_ids)))))) END AS attachments"));
        finish_hydration(&mut sql, s, bank);
        Ok(sql)
    }

    async fn seed_attachment_fixture(
        store: &PgStore,
        s: &Schema<'_>,
        count: i32,
    ) -> Vec<HydrationTarget> {
        let docs = s.qualify("documents");
        let chunks = s.qualify("chunks");
        let units = s.qualify("memory_units");
        let attachments = s.qualify("attachments");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {docs}(id,bank_id) SELECT 'doc'||n,'bank' FROM generate_series(1,$1) n"
        )))
        .bind(count)
        .execute(store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {attachments}(bank_id,document_id,attachment_hash,short_id,media_type,byte_size,storage_key)
            SELECT 'bank','doc'||n,md5('att'||n||':'||a),left(md5('att'||n||':'||a),12),'image/png',24,'file'
            FROM generate_series(1,$1) n CROSS JOIN generate_series(1,100) a")))
            .bind(count).execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {attachments}(bank_id,document_id,attachment_hash,short_id,media_type,byte_size,storage_key)
            SELECT 'bank','doc1',md5('unusual'||id),id,'image/png',24,'file' FROM unnest(ARRAY['x','⟦hs-att:x','a','a⟧b','']) t(id)")))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {attachments}(bank_id,document_id,attachment_hash,short_id,media_type,byte_size,storage_key)
            VALUES ('bank','doc2','duplicate-hash','x','image/png',24,'file2')")))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {chunks}(chunk_id,document_id,bank_id,chunk_index,chunk_text)
            SELECT 'chunk'||n,'doc'||n,'bank',0,repeat('information about the attachment。 ',400)
                || '⟦hs-att:'||left(md5('att'||n||':1'),12)||'⟧ ⟦hs-att:'||left(md5('att'||n||':2'),12)||'⟧'
                || CASE WHEN n=1 THEN ' ⟦hs-att:⟦hs-att:x⟧ ⟦hs-att:a⟧b⟧ ⟦hs-att:⟧' ELSE '' END
            FROM generate_series(1,$1) n")))
            .bind(count).execute(store.pool()).await.unwrap();
        let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {units}(id,bank_id,document_id,chunk_id,text,attachment_ids)
            SELECT md5('fact'||n)::uuid,'bank','doc'||n,'chunk'||n,'fact '||n,
                ARRAY[left(md5('att'||n||':1'),12),md5('att'||n||':1'),md5('att'||n||':2')]
                || CASE WHEN n<=2 THEN ARRAY['x'] ELSE ARRAY[]::text[] END
            FROM generate_series(1,$1) n RETURNING id"
        )))
        .bind(count)
        .fetch_all(store.pool())
        .await
        .unwrap();
        let observations: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids)
            SELECT 'bank','observation '||n,'observation',ARRAY[md5('fact'||n)::uuid,md5('fact'||(n+1))::uuid]
            FROM generate_series(1,$1-1,2) n RETURNING id")))
            .bind(count).fetch_all(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {attachments}")))
            .execute(store.pool())
            .await
            .unwrap();
        ids.into_iter()
            .chain(observations)
            .map(|id| HydrationTarget {
                id,
                result: true,
                chunk: true,
            })
            .collect()
    }
}
