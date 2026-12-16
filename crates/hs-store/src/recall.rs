use hs_core::{
    Error, Result,
    types::{FactType, JsonObject, MemoryId},
};
use jiff::Timestamp;
use pgvector::Vector;
use serde::Deserialize;
use sqlx::{Connection, PgConnection, Postgres, QueryBuilder, Row};
use uuid::Uuid;

use crate::{
    PgFactType, PgStore, Schema, db, tags::TagFilter, to_pg_time, types::json, units::decode_unit,
};

/// The query-time visibility and time filters shared by retrieval arms.
#[derive(Clone, Debug, Default)]
pub struct RecallFilter {
    pub tags: TagFilter,
    pub updated_after: Option<Timestamp>,
    pub updated_before: Option<Timestamp>,
}

/// Request parameters for the combined semantic and keyword query.
pub struct CombinedRecall<'a> {
    pub embedding: Option<&'a [f32]>,
    pub text: Option<&'a str>,
    pub fact_types: &'a [FactType],
    pub filter: &'a RecallFilter,
    pub limit_per_type: i64,
    pub min_semantic: f64,
    pub min_keyword: f64,
}

/// A raw retrieval score and the arm that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct RecallCandidate {
    pub id: MemoryId,
    pub fact_type: FactType,
    pub source: RecallSource,
    pub score: f64,
}

/// Retrieval signal before engine ranking and fusion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecallSource {
    Semantic,
    Keyword,
    Temporal,
    Graph,
}

/// Parameters for the temporal candidate scan.
pub struct TemporalRecall<'a> {
    pub start: Timestamp,
    pub end: Timestamp,
    pub embedding: &'a [f32],
    pub min_similarity: f64,
    pub fact_type: FactType,
    pub limit: i64,
    pub filter: &'a RecallFilter,
}

/// Parameters for expanding one fact type's seed graph.
pub struct LinkExpansion<'a> {
    pub seeds: &'a [MemoryId],
    pub fact_type: FactType,
    pub per_entity_limit: i64,
    pub limit: i64,
    pub filter: &'a RecallFilter,
}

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

impl PgStore {
    /// Search semantic and native keyword arms in one SQL statement.
    ///
    /// # Errors
    ///
    /// Rejects invalid query bounds and propagates database errors.
    pub async fn semantic_bm25_combined(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &CombinedRecall<'_>,
    ) -> Result<Vec<RecallCandidate>> {
        check_limit(query.limit_per_type)?;
        validate_similarity(query.min_semantic)?;
        if !query.min_keyword.is_finite() || query.min_keyword < 0.0 {
            return Err(Error::BadRequest("Invalid keyword score".into()));
        }
        if let Some(embedding) = query.embedding {
            validate_embedding(embedding)?;
        }
        if query.fact_types.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        let terms = if let Some(text) = query.text {
            self.keyword_terms(&mut conn, s, text).await
        } else {
            Vec::new()
        };
        if query.embedding.is_none() && terms.is_empty() {
            return Ok(Vec::new());
        }
        let mut sql = combined_recall_sql(s, bank, &self.text_search_language, query, &terms)?;
        let statement = sql.build();
        let rows = if query.embedding.is_some() {
            let mut tx = conn.begin().await.map_err(db)?;
            crate::vectors::set_ann_tuning(&mut tx, query.limit_per_type, self.ann_scan_tuples)
                .await?;
            let rows = statement
                .persistent(false)
                .fetch_all(&mut *tx)
                .await
                .map_err(db)?;
            tx.commit().await.map_err(db)?;
            rows
        } else {
            statement.fetch_all(&mut *conn).await.map_err(db)?
        };
        rows.iter()
            .map(|row| {
                let source = if row.try_get::<&str, _>("source").map_err(db)? == "semantic" {
                    RecallSource::Semantic
                } else {
                    RecallSource::Keyword
                };
                candidate(row, source)
            })
            .collect()
    }

    async fn keyword_terms(
        &self,
        conn: &mut PgConnection,
        s: &Schema<'_>,
        text: &str,
    ) -> Vec<String> {
        let mut tokens = tokenize_query(text);
        let limit = self.bm25_max_query_terms;
        let threshold = self.max_term_doc_frequency;
        if !self.bm25_selective_terms || limit >= tokens.len() && threshold >= 1.0 {
            tokens.truncate(limit);
            return tokens;
        }
        let rows = sqlx::query_as::<_, (i64, bool, f64)>(
            "WITH lex AS (
               SELECT t.ord,l.lexeme FROM unnest($1::text[]) WITH ORDINALITY t(tok,ord)
               LEFT JOIN LATERAL unnest(tsvector_to_array(to_tsvector($3::regconfig,t.tok))) l(lexeme) ON true
             ), stats AS (
               SELECT unnest(most_common_elems::text::text[]) AS lexeme,
                      unnest((most_common_elem_freqs)[1:array_length(most_common_elems::text::text[],1)]) AS freq
               FROM pg_stats WHERE schemaname=$2 AND tablename='memory_units' AND attname='search_vector'
             ) SELECT lex.ord,bool_or(lex.lexeme IS NOT NULL),coalesce(max(stats.freq),0)::float8
               FROM lex LEFT JOIN stats USING (lexeme) GROUP BY lex.ord",
        ).bind(&tokens).bind(s.as_str()).bind(&self.text_search_language)
         .fetch_all(conn).await;
        match rows {
            Ok(rows) => choose_terms(tokens, rows, limit, threshold),
            Err(error) => {
                tracing::debug!(%error, "Keyword term statistics unavailable");
                tokens.truncate(limit);
                tokens
            }
        }
    }

    /// Return temporal candidates in a given span for later coverage selection.
    ///
    /// # Errors
    ///
    /// Rejects inverted windows or invalid search bounds and propagates database errors.
    pub async fn temporal_candidates(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &TemporalRecall<'_>,
    ) -> Result<Vec<RecallCandidate>> {
        check_limit(query.limit)?;
        validate_embedding(query.embedding)?;
        validate_similarity(query.min_similarity)?;
        if query.start > query.end {
            return Err(Error::BadRequest("Temporal window is inverted".into()));
        }
        let mut conn = self.acquire().await?;
        let table = s.qualify("memory_units");
        let mut sql = QueryBuilder::new("WITH params AS NOT MATERIALIZED (SELECT ");
        sql.push_bind(Vector::from(query.embedding.to_vec()))
            .push("::public.vector AS embedding,")
            .push_bind(to_pg_time(query.start)?)
            .push("::timestamptz AS start_at,")
            .push_bind(to_pg_time(query.end)?)
            .push("::timestamptz AS end_at) SELECT m.id,m.fact_type,
                   1-(m.embedding OPERATOR(public.<=>) p.embedding) AS score FROM ")
            .push(table)
            .push(" m CROSS JOIN params p WHERE m.embedding IS NOT NULL AND m.bank_id=")
            .push_bind(bank)
            // These disjoint branches preserve COALESCE precedence and let each
            // date index apply its own range condition.
            .push(" AND (m.occurred_start BETWEEN p.start_at AND p.end_at
                      OR (m.occurred_start IS NULL AND m.mentioned_at BETWEEN p.start_at AND p.end_at)
                      OR (m.occurred_start IS NULL AND m.mentioned_at IS NULL
                          AND m.occurred_end BETWEEN p.start_at AND p.end_at))");
        push_type(&mut sql, query.fact_type);
        push_filters(&mut sql, query.filter)?;
        sql.push(" AND (m.embedding OPERATOR(public.<=>) p.embedding) <= 1 - ")
            .push_bind(query.min_similarity)
            .push(" ORDER BY score DESC,m.id LIMIT ")
            .push_bind(query.limit);
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter()
            .map(|row| candidate(row, RecallSource::Temporal))
            .collect()
    }

    /// Expand entities, bidirectional semantic edges, and forward causal links.
    ///
    /// # Errors
    ///
    /// Rejects invalid limits and propagates database errors.
    pub async fn link_expansion(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &LinkExpansion<'_>,
    ) -> Result<Vec<RecallCandidate>> {
        check_limit(query.limit)?;
        check_limit(query.per_entity_limit)?;
        if query.seeds.is_empty() {
            return Ok(Vec::new());
        }
        let units = s.qualify("memory_units");
        let entity = s.qualify("unit_entities");
        let links = s.qualify("memory_links");
        let mut sql = QueryBuilder::new(format!(
            "WITH seed_rows AS (SELECT id,source_memory_ids FROM {units} WHERE bank_id="
        ));
        sql.push_bind(bank).push(" AND id=ANY(").push_bind(query.seeds).push(")), seeds AS (
            SELECT id FROM seed_rows UNION SELECT unnest(source_memory_ids) FROM seed_rows
        ), entity_ids AS (SELECT DISTINCT ue.entity_id FROM ").push(&entity)
            .push(" ue JOIN seeds s ON s.id=ue.unit_id), entity_scores AS (
              SELECT picks.unit_id AS id,tanh(0.5 * count(*)::float8) AS score FROM entity_ids
              CROSS JOIN LATERAL (SELECT ue.unit_id FROM ").push(&entity)
            .push(" ue JOIN ").push(&units).push(" m ON m.id=ue.unit_id WHERE m.bank_id=")
            .push_bind(bank).push(" AND ue.entity_id=entity_ids.entity_id AND NOT EXISTS (SELECT 1 FROM seeds WHERE id=m.id)");
        push_type(&mut sql, query.fact_type);
        sql.push(" ORDER BY ue.unit_id LIMIT ").push_bind(query.per_entity_limit)
            .push(") picks GROUP BY picks.unit_id), edge_scores AS (
               SELECT CASE WHEN l.from_unit_id=s.id THEN l.to_unit_id ELSE l.from_unit_id END AS id,
                      CASE WHEN l.link_type='semantic' THEN 1 ELSE 2 END AS signal, max(l.weight) AS score
               FROM ").push(&links).push(" l JOIN seeds s ON
                 (l.from_unit_id=s.id OR l.link_type='semantic' AND l.to_unit_id=s.id)
               WHERE l.bank_id=").push_bind(bank)
            .push(" AND l.link_type IN ('semantic','causes','caused_by','enables','prevents')
               GROUP BY 1,2
             ), combined AS (
               SELECT id,sum(score)::float8 AS score FROM (
                 SELECT id,score FROM entity_scores UNION ALL SELECT id,score FROM edge_scores
               ) signals GROUP BY id
             ) SELECT m.id,m.fact_type,combined.score FROM combined JOIN ")
            .push(&units).push(" m ON m.id=combined.id WHERE m.bank_id=").push_bind(bank)
            .push(" AND NOT EXISTS (SELECT 1 FROM seeds WHERE id=m.id)");
        push_type(&mut sql, query.fact_type);
        push_filters(&mut sql, query.filter)?;
        sql.push(" ORDER BY combined.score DESC,m.id LIMIT ")
            .push_bind(query.limit);
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter()
            .map(|row| candidate(row, RecallSource::Graph))
            .collect()
    }

    /// Hydrate the requested units and relations in one round trip, preserving request order.
    ///
    /// The returned units omit their embedding and search vector. Use
    /// [`Self::get_units`] when those fields are needed.
    ///
    /// # Errors
    ///
    /// Propagates invalid tags and database errors.
    pub async fn hydrate_results(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
        include: &HydrateOptions,
    ) -> Result<Vec<HydratedUnit>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let units = s.qualify("memory_units");
        let mut sql = QueryBuilder::new(
            "SELECT m.id,m.bank_id,m.document_id,m.text,m.context,m.event_date,m.occurred_start,
              m.occurred_end,m.mentioned_at,m.fact_type,m.metadata,m.created_at,m.updated_at,m.chunk_id,
              m.tags,m.proof_count,m.source_memory_ids,m.consolidated_at,m.observation_scopes,m.text_signals,
              m.consolidation_failed_at,m.edited_at,m.attachment_ids,m.consolidation_outage_failures,
              m.consolidation_outage_at,NULL::public.vector AS embedding,NULL::text AS search_vector_text",
        );
        if include.entities {
            let relations = s.qualify("unit_entities");
            let entities = s.qualify("entities");
            sql.push(format_args!(
                ", coalesce((SELECT jsonb_agg(jsonb_build_object('id',e.id,'canonical_name',e.canonical_name,
                      'entity_kind',e.entity_kind,'metadata',e.metadata) ORDER BY e.id)
                   FROM {relations} ue JOIN {entities} e ON e.id=ue.entity_id AND e.bank_id=m.bank_id
                   WHERE ue.unit_id=m.id), '[]') AS entities"
            ));
        } else {
            sql.push(", '[]'::jsonb AS entities");
        }
        if let Some(tags) = &include.chunks {
            let chunks = s.qualify("chunks");
            let docs = s.qualify("documents");
            sql.push(format_args!(
                ", coalesce((SELECT jsonb_build_object('chunk_id',c.chunk_id,'document_id',c.document_id,
                      'chunk_index',c.chunk_index,'chunk_text',c.chunk_text)
                  FROM {chunks} c JOIN {docs} d ON d.id=c.document_id AND d.bank_id=c.bank_id
                  WHERE c.chunk_id=m.chunk_id AND c.bank_id=m.bank_id"
            ));
            tags.push_sql(&mut sql, "d.tags")?;
            sql.push("), 'null') AS chunk");
        } else {
            sql.push(", 'null'::jsonb AS chunk");
        }
        if include.source_facts {
            sql.push(format_args!(
                ", coalesce((SELECT jsonb_agg(jsonb_build_object('id',src.id,'text',src.text,
                      'fact_type',src.fact_type,'tags',src.tags) ORDER BY ids.position)
                   FROM unnest(m.source_memory_ids) WITH ORDINALITY ids(id,position)
                   JOIN {units} src ON src.id=ids.id AND src.bank_id=m.bank_id), '[]') AS sources"
            ));
        } else {
            sql.push(", '[]'::jsonb AS sources");
        }
        if include.attachments {
            let attachments = s.qualify("attachments");
            sql.push(format_args!(
                ", coalesce((SELECT jsonb_agg(jsonb_build_object('short_id',a.short_id,'attachment_hash',a.attachment_hash,
                      'media_type',a.media_type,'storage_key',a.storage_key,'filename',a.filename) ORDER BY a.short_id)
                   FROM {attachments} a WHERE a.bank_id=m.bank_id AND a.document_id=m.document_id
                     AND (a.short_id=ANY(m.attachment_ids) OR a.attachment_hash=ANY(m.attachment_ids))), '[]') AS attachments"
            ));
        } else {
            sql.push(", '[]'::jsonb AS attachments");
        }
        sql.push(" FROM unnest(")
            .push_bind(ids)
            .push("::uuid[]) WITH ORDINALITY req(id,position) JOIN ")
            .push(&units)
            .push(" m ON m.id=req.id AND m.bank_id=")
            .push_bind(bank)
            .push(" ORDER BY req.position");
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter()
            .map(|row| {
                Ok(HydratedUnit {
                    unit: decode_unit(row)?,
                    entities: json(row, "entities")?,
                    chunk: json(row, "chunk")?,
                    source_facts: json(row, "sources")?,
                    attachments: json(row, "attachments")?,
                })
            })
            .collect()
    }
}

fn combined_recall_sql<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    language: &'a str,
    query: &CombinedRecall<'a>,
    terms: &[String],
) -> Result<QueryBuilder<'a, Postgres>> {
    let table = s.qualify("memory_units");
    // Inline the single-row input into each arm so PostgreSQL can plan the
    // ordered scan with the bank literal and matching partial index predicate.
    let mut sql = QueryBuilder::new("WITH params AS NOT MATERIALIZED (SELECT ");
    sql.push_bind(bank).push("::text AS bank_id");
    if let Some(embedding) = query.embedding {
        sql.push(",")
            .push_bind(Vector::from(embedding.to_vec()))
            .push("::public.vector AS embedding,")
            .push_bind(query.min_semantic)
            .push("::float8 AS min_semantic");
    }
    if !terms.is_empty() {
        sql.push(",to_tsquery(")
            .push_bind(language)
            .push("::regconfig,")
            .push_bind(terms.join(" | "))
            .push(") AS ts_query,")
            .push_bind(query.min_keyword)
            .push("::float8 AS min_keyword");
    }
    sql.push(") SELECT * FROM (");

    let active_arms = [true, false].into_iter().filter(|&semantic| {
        if semantic {
            query.embedding.is_some()
        } else {
            !terms.is_empty()
        }
    });
    let facts = crate::vectors::FACT_TYPES
        .into_iter()
        .filter(|fact| query.fact_types.contains(fact));
    for (index, (fact, semantic)) in facts
        .flat_map(|fact| active_arms.clone().map(move |semantic| (fact, semantic)))
        .enumerate()
    {
        if index > 0 {
            sql.push(" UNION ALL ");
        }
        let (projection, predicate, order) = if semantic {
            (
                "'semantic'::text AS source,1-(m.embedding OPERATOR(public.<=>) p.embedding) AS score",
                " AND m.embedding IS NOT NULL AND (m.embedding OPERATOR(public.<=>) p.embedding) <= 1 - p.min_semantic",
                " ORDER BY m.embedding OPERATOR(public.<=>) p.embedding",
            )
        } else {
            (
                "'keyword'::text AS source,ts_rank_cd(m.search_vector,p.ts_query)::float8 AS score",
                " AND m.search_vector @@ p.ts_query AND ts_rank_cd(m.search_vector,p.ts_query) >= p.min_keyword",
                " ORDER BY score DESC,m.id",
            )
        };
        sql.push("(SELECT m.id,m.fact_type,")
            .push(projection)
            .push(" FROM ")
            .push(&table)
            .push(" m CROSS JOIN params p WHERE m.bank_id=p.bank_id");
        push_type(&mut sql, fact);
        push_filters(&mut sql, query.filter)?;
        sql.push(predicate)
            .push(order)
            .push(" LIMIT ")
            .push_bind(query.limit_per_type)
            .push(")");
    }
    sql.push(") combined ORDER BY fact_type,source,score DESC,id");
    Ok(sql)
}

fn push_filters<'a>(sql: &mut QueryBuilder<'a, Postgres>, filter: &'a RecallFilter) -> Result<()> {
    filter.tags.push_sql(sql, "m.tags")?;
    if let Some(after) = filter.updated_after {
        sql.push(" AND m.updated_at >= ")
            .push_bind(to_pg_time(after)?);
    }
    if let Some(before) = filter.updated_before {
        sql.push(" AND m.updated_at <= ")
            .push_bind(to_pg_time(before)?);
    }
    Ok(())
}

fn push_type(sql: &mut QueryBuilder<'_, Postgres>, fact: FactType) {
    // Literal predicates imply the matching partial HNSW index predicate.
    sql.push(match fact {
        FactType::World => " AND m.fact_type = 'world'",
        FactType::Experience => " AND m.fact_type = 'experience'",
        FactType::Observation => " AND m.fact_type = 'observation'",
    });
}

fn candidate(row: &sqlx::postgres::PgRow, source: RecallSource) -> Result<RecallCandidate> {
    Ok(RecallCandidate {
        id: row.try_get("id").map_err(db)?,
        score: row.try_get("score").map_err(db)?,
        fact_type: row.try_get::<PgFactType, _>("fact_type").map_err(db)?.0,
        source,
    })
}

fn check_limit(limit: i64) -> Result<()> {
    if !(1..=10_000).contains(&limit) {
        return Err(Error::BadRequest("Invalid retrieval limit".into()));
    }
    Ok(())
}

fn validate_similarity(value: f64) -> Result<()> {
    if !(-1.0..=1.0).contains(&value) {
        return Err(Error::BadRequest("Invalid similarity bound".into()));
    }
    Ok(())
}

fn validate_embedding(embedding: &[f32]) -> Result<()> {
    if embedding.is_empty() || embedding.iter().any(|value| !value.is_finite()) {
        return Err(Error::BadRequest("Invalid query embedding".into()));
    }
    Ok(())
}

/// Normalize natural language to disjunctive native search terms.
#[must_use]
pub fn tokenize_query(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|ch: char| !(ch.is_alphanumeric() || ch == '_'))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

fn choose_terms(
    mut tokens: Vec<String>,
    rows: Vec<(i64, bool, f64)>,
    limit: usize,
    threshold: f64,
) -> Vec<String> {
    let mut ranked: Vec<_> = rows.into_iter().filter(|(_, lexeme, _)| *lexeme).collect();
    if ranked.is_empty() {
        tokens.truncate(limit);
        return tokens;
    }
    ranked.sort_by(|(a, _, da), (b, _, db)| da.total_cmp(db).then_with(|| a.cmp(b)));
    let kept = ranked
        .iter()
        .take_while(|(_, _, df)| *df <= threshold)
        .count()
        .max(1)
        .min(limit);
    ranked.truncate(kept);
    ranked.sort_unstable_by_key(|(position, _, _)| *position);
    ranked
        .into_iter()
        .filter_map(|(position, _, _)| {
            usize::try_from(position.checked_sub(1)?)
                .ok()
                .and_then(|index| tokens.get_mut(index))
                .map(std::mem::take)
        })
        .collect()
}
