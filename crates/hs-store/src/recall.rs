mod hydration;
pub use hydration::*;

use futures_util::TryStreamExt;
use hs_core::{
    Error, Result,
    types::{FactType, MemoryId},
};
use jiff::Timestamp;
use pgvector::Vector;
use sqlx::{Connection, PgConnection, Postgres, QueryBuilder, Row};
use std::{collections::HashMap, time::Duration};
#[cfg(test)]
use uuid::Uuid;

use crate::{PgFactType, PgStore, Schema, db, tags::TagFilter, to_pg_time};

/// The query-time visibility and time filters shared by retrieval arms.
#[derive(Clone, Debug, Default)]
pub struct RecallFilter {
    pub tags: TagFilter,
    pub updated_after: Option<Timestamp>,
    pub updated_before: Option<Timestamp>,
}

impl RecallFilter {
    /// Recheck the ranking projection without loading the full unit.
    #[must_use]
    pub fn matches_rank(&self, unit: &RecallRankUnit) -> bool {
        self.matches_fields(&unit.tags, unit.updated_at)
    }

    /// Check visibility using the final response's narrow projection.
    #[must_use]
    pub fn matches_response(&self, unit: &RecallHydratedUnit) -> bool {
        self.matches_fields(&unit.tags, unit.updated_at)
    }

    fn matches_fields(&self, tags: &[String], updated_at: Timestamp) -> bool {
        self.tags.matches(Some(tags))
            && self.updated_after.is_none_or(|after| updated_at > after)
            && self.updated_before.is_none_or(|before| updated_at < before)
    }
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

/// Shared bounds for batched temporal searches.
pub struct TemporalQuery<'a> {
    pub start: Timestamp,
    pub end: Timestamp,
    pub embedding: &'a [f32],
    pub min_similarity: f64,
    pub limit: i64,
    pub filter: &'a RecallFilter,
}

impl<'a> TemporalRecall<'a> {
    fn query(&self) -> TemporalQuery<'a> {
        TemporalQuery {
            start: self.start,
            end: self.end,
            embedding: self.embedding,
            min_similarity: self.min_similarity,
            limit: self.limit,
            filter: self.filter,
        }
    }
}

#[derive(Clone, Copy)]
enum TemporalMatch {
    EffectiveDate,
    Overlap,
}

/// A dated temporal hit with enough information for coverage and propagation.
#[derive(Clone, Debug)]
pub struct TemporalCandidate {
    pub candidate: RecallCandidate,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub parent: Option<MemoryId>,
    pub weight: f64,
}

/// Parameters for expanding one fact type's seed graph.
pub struct LinkExpansion<'a> {
    pub seeds: &'a [MemoryId],
    pub fact_type: FactType,
    pub per_entity_limit: i64,
    pub limit: i64,
    pub filter: &'a RecallFilter,
}

/// Minimal fact data needed before ranking and token packing.
#[derive(Clone, Debug, PartialEq)]
pub struct RecallRankUnit {
    pub id: MemoryId,
    pub fact_type: FactType,
    pub text: String,
    pub context: Option<String>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub updated_at: Timestamp,
    pub tags: Vec<String>,
    pub proof_count: Option<i32>,
    pub source_memory_ids: Option<Vec<MemoryId>>,
    /// Chunk identity and byte length used only to choose the hydration strategy.
    pub chunk_hint: Option<(String, i32)>,
}

impl PgStore {
    /// Apply a global per-arm cap early where it cannot exclude retained candidates.
    /// Keep the semantic head needed for graph seeds even if the cap is smaller.
    /// ANN tuning continues to use the original retrieval budget.
    /// # Errors
    /// Rejects invalid query bounds and propagates database errors.
    pub async fn semantic_bm25_capped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &CombinedRecall<'_>,
        source_cap: usize,
        graph_seed_limit: usize,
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
        let mut conn = self.acquire_recall().await?;
        let terms = if let Some(text) = query.text {
            self.keyword_terms(&mut conn, s, text).await
        } else {
            Vec::new()
        };
        if query.embedding.is_none() && terms.is_empty() {
            return Ok(Vec::new());
        }
        let cap = |minimum: usize| {
            let retrieval = if source_cap == 0 {
                query.limit_per_type
            } else {
                query
                    .limit_per_type
                    .min(i64::try_from(source_cap).unwrap_or(i64::MAX))
            };
            retrieval.max(i64::try_from(minimum).unwrap_or(i64::MAX))
        };
        let mut sql = combined_recall_sql(
            s,
            bank,
            &self.text_search_language,
            query,
            &terms,
            [cap(graph_seed_limit), cap(0)],
        )?;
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

    /// Return temporal candidates using the first present date, in score order.
    /// # Errors
    /// Rejects inverted windows or invalid search bounds and propagates database errors.
    pub async fn temporal_candidates(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &TemporalRecall<'_>,
    ) -> Result<Vec<RecallCandidate>> {
        Ok(self
            .temporal_scan(
                s,
                bank,
                &query.query(),
                &[query.fact_type],
                TemporalMatch::EffectiveDate,
            )
            .await?
            .into_iter()
            .map(|row| row.candidate)
            .collect())
    }

    /// One bounded overlapping-date pool per fact type, sharing ANN tuning and a round trip.
    /// # Errors
    /// Rejects invalid bounds and propagates database errors.
    pub async fn temporal_pools(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &TemporalQuery<'_>,
        fact_types: &[FactType],
    ) -> Result<Vec<TemporalCandidate>> {
        self.temporal_scan(s, bank, query, fact_types, TemporalMatch::Overlap)
            .await
    }

    async fn temporal_scan(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &TemporalQuery<'_>,
        fact_types: &[FactType],
        mode: TemporalMatch,
    ) -> Result<Vec<TemporalCandidate>> {
        check_limit(query.limit)?;
        validate_embedding(query.embedding)?;
        validate_similarity(query.min_similarity)?;
        if query.start > query.end {
            return Err(Error::BadRequest("Temporal window is inverted".into()));
        }
        if fact_types.is_empty() {
            return Ok(Vec::new());
        }
        let mut sql = QueryBuilder::new("WITH params AS NOT MATERIALIZED (SELECT ");
        sql.push_bind(Vector::from(query.embedding.to_vec()))
            .push("::public.vector AS embedding,")
            .push_bind(to_pg_time(query.start)?)
            .push("::timestamptz AS start_at,")
            .push_bind(to_pg_time(query.end)?)
            .push("::timestamptz AS end_at,")
            .push_bind(bank)
            .push("::text AS bank_id,")
            .push_bind(query.min_similarity)
            .push("::float8 AS min_similarity) SELECT * FROM (");
        let predicate=match mode {
            // Disjoint predicates preserve COALESCE precedence for the older store API.
            TemporalMatch::EffectiveDate=>" AND (m.occurred_start BETWEEN p.start_at AND p.end_at
               OR (m.occurred_start IS NULL AND m.mentioned_at BETWEEN p.start_at AND p.end_at)
               OR (m.occurred_start IS NULL AND m.mentioned_at IS NULL AND m.occurred_end BETWEEN p.start_at AND p.end_at))",
            TemporalMatch::Overlap=>" AND ((m.occurred_start <= p.end_at AND m.occurred_end >= p.start_at)
               OR m.occurred_start BETWEEN p.start_at AND p.end_at OR m.occurred_end BETWEEN p.start_at AND p.end_at
               OR m.mentioned_at BETWEEN p.start_at AND p.end_at)",
        };
        let order = match mode {
            TemporalMatch::EffectiveDate => " ORDER BY score DESC,m.id",
            TemporalMatch::Overlap => " ORDER BY m.embedding OPERATOR(public.<=>) p.embedding",
        };
        for (index, fact_type) in crate::vectors::FACT_TYPES
            .into_iter()
            .filter(|fact| fact_types.contains(fact))
            .enumerate()
        {
            if index > 0 {
                sql.push(" UNION ALL ");
            }
            sql.push(
                "(SELECT m.id,m.fact_type,m.occurred_start,m.occurred_end,m.mentioned_at,
                1-(m.embedding OPERATOR(public.<=>) p.embedding) AS score FROM ",
            )
            .push(s.qualify("memory_units"))
            .push(" m CROSS JOIN params p WHERE m.embedding IS NOT NULL AND m.bank_id=p.bank_id")
            .push(predicate);
            push_type(&mut sql, fact_type);
            push_filters(&mut sql, query.filter)?;
            sql.push(" AND (m.embedding OPERATOR(public.<=>) p.embedding) <= 1 - p.min_similarity")
                .push(order)
                .push(" LIMIT ")
                .push_bind(query.limit)
                .push(")");
        }
        // D-079: keep returned pool ties deterministic across batched fact types.
        sql.push(") pools ORDER BY fact_type,score DESC,id");
        let mut conn = self.acquire_recall().await?;
        let rows = match mode {
            TemporalMatch::EffectiveDate => sql.build().fetch_all(&mut *conn).await.map_err(db)?,
            TemporalMatch::Overlap => {
                let mut tx = conn.begin().await.map_err(db)?;
                crate::vectors::set_ann_tuning(&mut tx, query.limit, self.ann_scan_tuples).await?;
                let rows = sql
                    .build()
                    .persistent(false)
                    .fetch_all(&mut *tx)
                    .await
                    .map_err(db)?;
                tx.commit().await.map_err(db)?;
                rows
            }
        };
        rows.iter()
            .map(|row| temporal_row(row, None, 1.0))
            .collect()
    }

    /// Fetch temporal and causal neighbors for typed seeds in one round trip.
    /// Each seed retains the original top-ten edge limit and same-type target filter.
    /// # Errors
    /// Propagates invalid filters and database errors.
    pub async fn temporal_neighbor_batch(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &TemporalQuery<'_>,
        seeds: &[(MemoryId, FactType)],
    ) -> Result<Vec<TemporalCandidate>> {
        if seeds.is_empty() {
            return Ok(Vec::new());
        }
        let (ids, types): (Vec<_>, Vec<_>) =
            seeds.iter().map(|(id, fact)| (*id, fact.as_str())).unzip();
        let mut sql = QueryBuilder::new("WITH params AS NOT MATERIALIZED (SELECT ");
        sql.push_bind(Vector::from(query.embedding.to_vec())).push("::public.vector AS embedding)
            SELECT m.id,m.fact_type,m.occurred_start,m.occurred_end,m.mentioned_at,
              1-(m.embedding OPERATOR(public.<=>) p.embedding) AS score,src.id AS parent,
              l.weight::float8 * CASE WHEN l.link_type IN ('causes','caused_by') THEN 2.0
               WHEN l.link_type IN ('enables','prevents') THEN 1.5 ELSE 1.0 END AS weight
            FROM unnest(").push_bind(ids).push("::uuid[],").push_bind(types).push("::text[]) src(id,fact_type)
            CROSS JOIN params p CROSS JOIN LATERAL (
              SELECT to_unit_id,link_type,weight FROM ").push(s.qualify("memory_links"))
            .push(" WHERE bank_id=").push_bind(bank)
            .push(" AND from_unit_id=src.id AND link_type IN ('temporal','causes','caused_by','enables','prevents')
                 AND weight>=0.1 ORDER BY weight DESC,to_unit_id LIMIT 10
            ) l JOIN ").push(s.qualify("memory_units")).push(" m ON m.id=l.to_unit_id
              WHERE m.bank_id=").push_bind(bank)
            .push(" AND m.fact_type=src.fact_type AND m.embedding IS NOT NULL AND (m.embedding OPERATOR(public.<=>) p.embedding) <= 1 - ")
            .push_bind(query.min_similarity);
        push_filters(&mut sql, query.filter)?;
        let mut conn = self.acquire_recall().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter()
            .map(|row| {
                temporal_row(
                    row,
                    Some(row.try_get("parent").map_err(db)?),
                    row.try_get("weight").map_err(db)?,
                )
            })
            .collect()
    }

    /// D-079: Run independent graph signals concurrently. A timed-out entity signal is dropped.
    /// # Errors
    /// Propagates invalid limits and non-timeout database errors.
    pub async fn link_expansion(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &LinkExpansion<'_>,
        timeout: Duration,
    ) -> Result<Vec<RecallCandidate>> {
        check_limit(query.limit)?;
        check_limit(query.per_entity_limit)?;
        if query.seeds.is_empty() {
            return Ok(Vec::new());
        }
        let entity = async {
            if timeout.is_zero() {
                return Ok(Vec::new());
            }
            match self.graph_entity(s,bank,query,timeout).await {
                Err(Error::Db(error)) if error.downcast_ref::<sqlx::Error>()
                    .is_some_and(|e|matches!(e,sqlx::Error::Database(db) if db.code().as_deref()==Some("57014")))=>{
                    tracing::debug!("Entity expansion timed out");
                    Ok(Vec::new())
                }
                result=>result,
            }
        };
        let (entity, edges) = tokio::try_join!(entity, self.graph_edges(s, bank, query))?;
        let mut scores = HashMap::<_, f64>::new();
        for row in entity.into_iter().chain(edges) {
            *scores.entry(row.id).or_default() += row.score;
        }
        let mut rows: Vec<_> = scores
            .into_iter()
            .map(|(id, score)| RecallCandidate {
                id,
                fact_type: query.fact_type,
                source: RecallSource::Graph,
                score,
            })
            .collect();
        rows.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        rows.truncate(usize::try_from(query.limit).unwrap_or_default());
        Ok(rows)
    }

    async fn graph_entity(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &LinkExpansion<'_>,
        timeout: Duration,
    ) -> Result<Vec<RecallCandidate>> {
        let units = s.qualify("memory_units");
        let entity = s.qualify("unit_entities");
        let mut sql = graph_entity_seed_rows(s, bank, query);
        if query.fact_type == FactType::Observation {
            push_connected_sources(&mut sql, s, query.per_entity_limit);
            // Aggregate the GIN matches before joining for visibility. Filtering
            // within each probe materially regressed the observation fixture.
            sql.push(" candidate_counts AS (SELECT o.id,count(*)::float8 AS shared FROM connected cs CROSS JOIN LATERAL (
            SELECT id FROM ").push(&units).push(" WHERE source_memory_ids @> ARRAY[cs.id] OFFSET 0
        ) o GROUP BY o.id), scored AS (SELECT m.id,m.fact_type,tanh(0.5*ci.shared) AS score
            FROM candidate_counts ci JOIN ").push(&units).push(" m ON m.id=ci.id WHERE m.bank_id=").push_bind(bank)
            .push(" AND NOT EXISTS (SELECT 1 FROM seed_rows WHERE id=m.id)");
            push_type(&mut sql, query.fact_type);
            push_filters(&mut sql, query.filter)?;
            sql.push(") SELECT * FROM scored ORDER BY score DESC,id LIMIT ")
                .push_bind(query.limit);
        } else {
            sql.push(", entity_ids AS (SELECT DISTINCT ue.entity_id FROM ").push(&entity)
                .push(" ue JOIN seed_rows s ON s.id=ue.unit_id), scores AS (
                SELECT picks.unit_id AS id,tanh(0.5*count(*)::float8) AS score FROM entity_ids
                CROSS JOIN LATERAL (SELECT ue.unit_id FROM ").push(&entity)
                .push(" ue JOIN ").push(&units).push(" m ON m.id=ue.unit_id WHERE m.bank_id=")
                .push_bind(bank).push(" AND ue.entity_id=entity_ids.entity_id AND NOT EXISTS (SELECT 1 FROM seed_rows WHERE id=m.id)");
            push_type(&mut sql, query.fact_type);
            push_filters(&mut sql, query.filter)?;
            sql.push(" ORDER BY ue.unit_id DESC LIMIT ").push_bind(query.per_entity_limit)
                .push(") picks GROUP BY picks.unit_id) SELECT m.id,m.fact_type,scores.score FROM scores JOIN ")
                .push(&units).push(" m ON m.id=scores.id ORDER BY scores.score DESC,m.id LIMIT ").push_bind(query.limit);
        }
        self.execute_graph_entity(sql, timeout).await
    }

    async fn execute_graph_entity(
        &self,
        mut sql: QueryBuilder<Postgres>,
        timeout: Duration,
    ) -> Result<Vec<RecallCandidate>> {
        let mut conn = self.acquire_recall().await?;
        let mut tx = conn.begin().await.map_err(db)?;
        sqlx::query(LOWER_STATEMENT_TIMEOUT)
            .bind(
                i64::try_from(timeout.as_millis().clamp(1, i32::MAX as u128))
                    .unwrap_or(i64::from(i32::MAX)),
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let rows = sql.build().fetch_all(&mut *tx).await.map_err(db)?;
        tx.commit().await.map_err(db)?;
        rows.iter()
            .map(|row| candidate(row, RecallSource::Graph))
            .collect()
    }

    async fn graph_edges(
        &self,
        s: &Schema<'_>,
        bank: &str,
        query: &LinkExpansion<'_>,
    ) -> Result<Vec<RecallCandidate>> {
        let mut sql = graph_edge_candidates(s, bank, query)?;
        sql.push(", shortlisted AS ((SELECT id,fact_type,score FROM filtered WHERE signal=1 ORDER BY score DESC,id LIMIT ")
            .push_bind(query.limit)
            .push(") UNION ALL (SELECT id,fact_type,score FROM filtered WHERE signal=2 ORDER BY id LIMIT ")
            .push_bind(query.limit)
            .push(")) SELECT id,fact_type,sum(score)::float8 AS score FROM shortlisted GROUP BY id,fact_type");
        self.execute_graph_edges(sql).await
    }

    async fn execute_graph_edges(
        &self,
        mut sql: QueryBuilder<Postgres>,
    ) -> Result<Vec<RecallCandidate>> {
        let mut conn = self.acquire_recall().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter()
            .map(|row| candidate(row, RecallSource::Graph))
            .collect()
    }

    /// Enumerate the bank's tag vocabulary, bounded by the fuzzy-resolution limit.
    /// # Errors
    /// Propagates database errors or rejects oversized vocabularies.
    pub async fn recall_tag_vocabulary(&self, s: &Schema<'_>, bank: &str) -> Result<Vec<String>> {
        let mut conn = self.acquire().await?;
        let tags: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT tag FROM {} m CROSS JOIN LATERAL unnest(m.tags) t(tag)
            WHERE m.bank_id=$1 AND tag<>'' GROUP BY tag ORDER BY count(*) DESC,tag LIMIT 5001",
            s.qualify("memory_units")
        )))
        .bind(bank)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        if tags.len() > 5000 {
            return Err(Error::Rejected {
                status: 422,
                reason: "Fuzzy tag vocabulary exceeds 5000 tags".into(),
            });
        }
        Ok(tags)
    }

    /// Fetch ranking inputs with optional chunk byte lengths, without loading chunk text.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn recall_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
        chunk_hints: bool,
    ) -> Result<Vec<RecallRankUnit>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let sql = recall_rank_sql(s, chunk_hints);
        let mut conn = self.acquire().await?;
        let mut rows = sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(bank)
            .bind(ids)
            .fetch(&mut *conn);
        let mut units = Vec::with_capacity(ids.len());
        while let Some(row) = rows.try_next().await.map_err(db)? {
            units.push(decode_rank_unit(&row)?);
        }
        Ok(units)
    }

    /// Retrieve only the vectors needed for a decision-model deduplication.
    /// # Errors
    /// Propagates database and decoding errors.
    pub async fn recall_embeddings(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<HashMap<MemoryId, Vec<f32>>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let mut conn = self.acquire().await?;
        let rows: Vec<(MemoryId, Vector)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT id,embedding FROM {} WHERE bank_id=$1 AND id=ANY($2) AND embedding IS NOT NULL",
            s.qualify("memory_units")
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|(id, vector)| (id, vector.into()))
            .collect())
    }
}

fn recall_rank_sql(s: &Schema<'_>, chunk_hints: bool) -> String {
    let (projection, join) = if chunk_hints {
        (
            "c.chunk_id AS chunk_id,octet_length(c.chunk_text) AS chunk_bytes",
            format!(
                " LEFT JOIN {} c ON c.chunk_id=m.chunk_id AND c.bank_id=m.bank_id",
                s.qualify("chunks")
            ),
        )
    } else {
        (
            "NULL::text AS chunk_id,NULL::int AS chunk_bytes",
            String::new(),
        )
    };
    format!(
        "SELECT m.id,m.fact_type,m.text,m.context,m.occurred_start,m.occurred_end,m.mentioned_at,
            m.updated_at,m.tags,m.proof_count,m.source_memory_ids,{projection}
            FROM {} m{join} WHERE m.bank_id=$1 AND m.id=ANY($2)",
        s.qualify("memory_units")
    )
}

fn decode_rank_unit(row: &sqlx::postgres::PgRow) -> Result<RecallRankUnit> {
    Ok(RecallRankUnit {
        id: row.try_get("id").map_err(db)?,
        fact_type: row.try_get::<PgFactType, _>("fact_type").map_err(db)?.0,
        text: row.try_get("text").map_err(db)?,
        context: row.try_get("context").map_err(db)?,
        occurred_start: crate::types::optional_moment(row, "occurred_start")?,
        occurred_end: crate::types::optional_moment(row, "occurred_end")?,
        mentioned_at: crate::types::optional_moment(row, "mentioned_at")?,
        updated_at: crate::types::moment(row, "updated_at")?,
        tags: row
            .try_get::<Option<Vec<String>>, _>("tags")
            .map_err(db)?
            .unwrap_or_default(),
        proof_count: row.try_get("proof_count").map_err(db)?,
        source_memory_ids: row.try_get("source_memory_ids").map_err(db)?,
        chunk_hint: row
            .try_get::<Option<String>, _>("chunk_id")
            .map_err(db)?
            .zip(row.try_get::<Option<i32>, _>("chunk_bytes").map_err(db)?),
    })
}

/// Cap the transaction's statement timeout at `$1` milliseconds without raising the session's.
/// `current_setting` returns text such as `1min`; reading `pg_settings` for the number would
/// build every server setting on each recall.
const LOWER_STATEMENT_TIMEOUT: &str = "SELECT set_config('statement_timeout',
    least($1::bigint,coalesce(nullif((extract(epoch FROM
        current_setting('statement_timeout')::interval)*1000)::bigint,0),$1::bigint))::text,true)";

fn graph_entity_seed_rows<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    query: &LinkExpansion<'a>,
) -> QueryBuilder<Postgres> {
    let units = s.qualify("memory_units");
    let mut sql = QueryBuilder::new(format!(
        "WITH seed_rows AS (SELECT id,source_memory_ids FROM {units} WHERE bank_id="
    ));
    sql.push_bind(bank)
        .push(" AND id=ANY(")
        .push_bind(query.seeds)
        .push("))");
    sql
}

fn push_connected_sources(sql: &mut QueryBuilder<Postgres>, s: &Schema<'_>, per_entity_limit: i64) {
    let entity = s.qualify("unit_entities");
    // Cap source postings using the entity/unit index before GIN probes.
    sql.push(
        ", seed_sources AS (SELECT DISTINCT unnest(source_memory_ids) AS id FROM seed_rows),
        source_entities AS (SELECT DISTINCT ue.entity_id FROM ",
    )
    .push(&entity)
    .push(
        " ue JOIN seed_sources ss ON ss.id=ue.unit_id), connected AS MATERIALIZED (
        SELECT DISTINCT unit_id AS id FROM source_entities se CROSS JOIN LATERAL (
        SELECT ue.unit_id FROM ",
    )
    .push(&entity)
    .push(" ue WHERE ue.entity_id=se.entity_id ORDER BY ue.unit_id DESC LIMIT ")
    .push_bind(per_entity_limit)
    .push(") ranked WHERE NOT EXISTS (SELECT 1 FROM seed_sources ss WHERE ss.id=ranked.unit_id)),");
}

fn graph_edge_candidates<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    query: &LinkExpansion<'a>,
) -> Result<QueryBuilder<Postgres>> {
    let units = s.qualify("memory_units");
    let links = s.qualify("memory_links");
    let mut sql = QueryBuilder::new(format!(
        "WITH seed_rows AS (SELECT id FROM {units} WHERE bank_id="
    ));
    sql.push_bind(bank)
        .push(" AND id=ANY(")
        .push_bind(query.seeds)
        .push(
            ")), raw_edges AS (SELECT l.to_unit_id AS id,
                CASE WHEN l.link_type='semantic' THEN 1 ELSE 2 END AS signal,l.weight
                FROM ",
        )
        .push(&links)
        .push(
            " l JOIN seed_rows s ON l.from_unit_id=s.id
                WHERE l.bank_id=",
        )
        .push_bind(bank)
        .push(
            " AND l.link_type IN ('semantic','causes','caused_by','enables','prevents')
                UNION ALL SELECT l.from_unit_id,1,l.weight FROM ",
        )
        .push(&links)
        .push(" l JOIN seed_rows s ON l.to_unit_id=s.id WHERE l.bank_id=")
        .push_bind(bank)
        .push(
            " AND l.link_type='semantic'), edges AS (
                SELECT id,signal,max(weight)::float8 AS score FROM raw_edges GROUP BY id,signal),
            filtered AS (SELECT m.id,m.fact_type,edges.score,edges.signal
                FROM edges JOIN ",
        )
        .push(&units)
        .push(" m ON m.id=edges.id WHERE m.bank_id=")
        .push_bind(bank)
        .push(" AND NOT EXISTS (SELECT 1 FROM seed_rows WHERE id=m.id)");
    push_type(&mut sql, query.fact_type);
    push_filters(&mut sql, query.filter)?;
    sql.push(")");
    Ok(sql)
}

fn combined_recall_sql<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    language: &'a str,
    query: &CombinedRecall<'a>,
    terms: &[String],
    limits: [i64; 2],
) -> Result<QueryBuilder<Postgres>> {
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
    let facts: Vec<_> = crate::vectors::FACT_TYPES
        .into_iter()
        .filter(|fact| query.fact_types.contains(fact))
        .collect();
    // Across multiple fact types, score lexical hits once and preserve each
    // type's exact independent top-k. Keep the semantic arms index-specific.
    let batch_keywords = !terms.is_empty() && facts.len() > 1;
    if batch_keywords {
        sql.push("), keyword_scored AS MATERIALIZED (SELECT m.id,m.fact_type,ts_rank_cd(m.search_vector,p.ts_query)::float8 AS score FROM ")
            .push(&table)
            .push(" m CROSS JOIN params p WHERE m.bank_id=p.bank_id AND m.fact_type=ANY(")
            .push_bind(facts.iter().map(|fact| fact.as_str()).collect::<Vec<_>>())
            .push("::text[]) AND m.search_vector @@ p.ts_query");
        push_filters(&mut sql, query.filter)?;
    }
    sql.push(") SELECT * FROM (");
    let active_arms = [true, false].into_iter().filter(|&semantic| {
        if semantic {
            query.embedding.is_some()
        } else {
            !terms.is_empty() && !batch_keywords
        }
    });
    let mut has_arm = false;
    for (fact, semantic) in facts
        .iter()
        .copied()
        .flat_map(|fact| active_arms.clone().map(move |semantic| (fact, semantic)))
    {
        if has_arm {
            sql.push(" UNION ALL ");
        }
        has_arm = true;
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
            .push_bind(limits[usize::from(!semantic)])
            .push(")");
    }
    if batch_keywords {
        // Each type keeps its exact top k. Bounded sorts avoid a full
        // partitioned sort of the shared lexical hits on large banks.
        for fact in facts {
            if has_arm {
                sql.push(" UNION ALL ");
            }
            has_arm = true;
            sql.push("(SELECT id,fact_type,'keyword'::text AS source,score FROM keyword_scored m CROSS JOIN params p WHERE score>=p.min_keyword");
            push_type(&mut sql, fact);
            sql.push(" ORDER BY score DESC,id LIMIT ")
                .push_bind(limits[1])
                .push(")");
        }
    }
    sql.push(") combined ORDER BY fact_type,source,score DESC,id");
    Ok(sql)
}

fn push_filters(sql: &mut QueryBuilder<Postgres>, filter: &RecallFilter) -> Result<()> {
    filter.tags.push_sql(sql, "m.tags")?;
    if let Some(after) = filter.updated_after {
        sql.push(" AND m.updated_at > ")
            .push_bind(to_pg_time(after)?);
    }
    if let Some(before) = filter.updated_before {
        sql.push(" AND m.updated_at < ")
            .push_bind(to_pg_time(before)?);
    }
    Ok(())
}

fn push_type(sql: &mut QueryBuilder<Postgres>, fact: FactType) {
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

fn temporal_row(
    row: &sqlx::postgres::PgRow,
    parent: Option<MemoryId>,
    weight: f64,
) -> Result<TemporalCandidate> {
    use crate::from_pg_time;
    let date = |column| -> Result<Option<Timestamp>> {
        row.try_get::<Option<time::OffsetDateTime>, _>(column)
            .map_err(db)?
            .map(from_pg_time)
            .transpose()
    };
    Ok(TemporalCandidate {
        candidate: candidate(row, RecallSource::Temporal)?,
        occurred_start: date("occurred_start")?,
        occurred_end: date("occurred_end")?,
        mentioned_at: date("mentioned_at")?,
        parent,
        weight,
    })
}

/// Whether a retrieval failure is safe to retry on a new database connection.
#[must_use]
pub fn retryable_recall_error(error: &Error) -> bool {
    let Error::Db(source) = error else {
        return false;
    };
    match source.downcast_ref::<sqlx::Error>() {
        Some(sqlx::Error::Io(_) | sqlx::Error::PoolTimedOut) => true,
        Some(sqlx::Error::Database(db)) => db.code().is_some_and(|code| {
            code.starts_with("08")
                || matches!(
                    code.as_ref(),
                    "40001" | "40P01" | "57P01" | "57P02" | "57P03"
                )
        }),
        _ => false,
    }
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

pub(crate) fn validate_embedding(embedding: &[f32]) -> Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::Execute;

    #[tokio::test]
    #[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
    async fn graph_timeout_only_lowers_the_session_timeout() {
        let mut conn = <sqlx::PgConnection as sqlx::Connection>::connect(
            &std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap(),
        )
        .await
        .unwrap();
        // PostgreSQL prints these as 0, 1500ms, 1min, 90s, 1h and 1d.
        for (session, expected) in [
            (0_i64, 70_000_i64),
            (1_500, 1_500),
            (60_000, 60_000),
            (90_000, 70_000),
            (3_600_000, 70_000),
            (86_400_000, 70_000),
        ] {
            sqlx::query("SELECT set_config('statement_timeout',$1,false)")
                .bind(session.to_string())
                .execute(&mut conn)
                .await
                .unwrap();
            let mut tx = sqlx::Connection::begin(&mut conn).await.unwrap();
            sqlx::query(LOWER_STATEMENT_TIMEOUT)
                .bind(70_000_i64)
                .execute(&mut *tx)
                .await
                .unwrap();
            let actual: i64 = sqlx::query_scalar(
                "SELECT setting::bigint FROM pg_settings WHERE name='statement_timeout'",
            )
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            assert_eq!(actual, expected, "session timeout {session}");
            tx.rollback().await.unwrap();
        }
    }

    #[tokio::test]
    #[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
    async fn graph_edge_top_k_matches_window() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_edge_plan_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let count = std::env::var("HINDSIGHT_EDGE_BENCH_ROWS")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(1200)
            .clamp(1000, 100_000);
        let units = schema.qualify("memory_units");
        let links = schema.qualify("memory_links");
        let seeds: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,text,fact_type)
            SELECT md5('seed'||n)::uuid,'bank','seed '||n,'world' FROM generate_series(1,2) n RETURNING id")))
            .fetch_all(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,text,fact_type,tags)
            SELECT md5('edge'||n)::uuid,'bank','edge '||n,'world',CASE WHEN mod(n,3)=0 THEN ARRAY['hidden'] ELSE ARRAY['visible'] END FROM generate_series(1,$1) n")))
            .bind(count).execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {links}(bank_id,from_unit_id,to_unit_id,link_type,weight)
            SELECT 'bank',md5('seed1')::uuid,md5('edge'||n)::uuid,'semantic',mod(n,101)/100.0 FROM generate_series(1,$1) n
            UNION ALL SELECT 'bank',md5('edge'||n)::uuid,md5('seed2')::uuid,'semantic',mod(n,51)/50.0 FROM generate_series(1,$1) n
            UNION ALL SELECT 'bank',md5('seed1')::uuid,md5('edge'||n)::uuid,'causes',mod(n,31)/30.0 FROM generate_series(1,$1) n
            UNION ALL SELECT 'bank',md5('seed2')::uuid,md5('edge'||n)::uuid,'enables',mod(n,11)/10.0 FROM generate_series(1,$1) n")))
            .bind(count).execute(store.pool()).await.unwrap();
        for table in [&units, &links] {
            sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
                .execute(store.pool())
                .await
                .unwrap();
        }
        let filter = RecallFilter {
            tags: TagFilter {
                tags: vec!["visible".into()],
                mode: hs_core::types::TagsMatch::AnyStrict,
                ..Default::default()
            },
            ..Default::default()
        };
        let run = |limit, bounded| {
            let (store, schema, seeds, filter) = (&store, &schema, &seeds, &filter);
            async move {
                let query = LinkExpansion {
                    seeds,
                    fact_type: FactType::World,
                    per_entity_limit: 200,
                    limit,
                    filter,
                };
                let mut rows = if bounded {
                    store.graph_edges(schema, "bank", &query).await.unwrap()
                } else {
                    let mut sql = graph_edge_candidates(schema, "bank", &query).unwrap();
                    sql.push(", ranked AS (SELECT id,fact_type,score,row_number() OVER (PARTITION BY signal ORDER BY CASE WHEN signal=1 THEN score END DESC,id) AS rank FROM filtered)
                        SELECT id,fact_type,sum(score)::float8 AS score FROM ranked WHERE rank <= ")
                        .push_bind(limit).push(" GROUP BY id,fact_type");
                    store.execute_graph_edges(sql).await.unwrap()
                };
                rows.sort_by_key(|row| row.id);
                rows
            }
        };
        for limit in [25, 300, 1000] {
            let expected = run(limit, false).await;
            assert_ne!(expected, []);
            assert_eq!(expected, run(limit, true).await);
            if count >= 10_000 {
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        let actual = run(limit, which == 1).await;
                        times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                        assert_eq!(actual, expected);
                    }
                }
                for samples in &mut times {
                    samples.sort_by(f64::total_cmp);
                }
                println!(
                    "graph edges {count} targets, cap {limit}: {:.3} ms -> {:.3} ms",
                    times[0][10], times[1][10]
                );
            }
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
    async fn observation_posting_limit_matches_window_rank() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..hs_core::config::HindsightConfig::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_posting_plan_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let count = std::env::var("HINDSIGHT_GRAPH_BENCH_ROWS")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .unwrap_or(1000)
            .clamp(1000, 100_000);
        seed_observation_hubs(&store, &schema, count).await;
        let seeds: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {} WHERE fact_type='observation' ORDER BY text LIMIT 20",
            schema.qualify("memory_units")
        )))
        .fetch_all(store.pool())
        .await
        .unwrap();
        let filter = RecallFilter::default();
        let query = LinkExpansion {
            seeds: &seeds,
            fact_type: FactType::Observation,
            per_entity_limit: 200,
            limit: 300,
            filter: &filter,
        };
        let run = |plan| {
            let (store, schema, query) = (&store, &schema, &query);
            async move {
                if plan == 2 {
                    store
                        .graph_entity(schema, "bank", query, Duration::from_secs(10))
                        .await
                } else {
                    let sql = observation_rescore_sql(schema, "bank", query, plan == 0).unwrap();
                    store
                        .execute_graph_entity(sql, Duration::from_secs(10))
                        .await
                }
            }
        };
        let reference = run(0).await.unwrap();
        let indexed = run(1).await.unwrap();
        let improved = run(2).await.unwrap();
        assert_ne!(reference, []);
        assert_eq!(reference, indexed);
        assert_eq!(reference, improved);
        if count >= 10_000 {
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            for index in 0..20 {
                for which in [index % 3, (index + 1) % 3, (index + 2) % 3] {
                    let start = std::time::Instant::now();
                    let result = run(which).await.unwrap();
                    times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                    assert_eq!(result, reference);
                }
            }
            for samples in &mut times {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "observation hubs ({count} source facts): window {:.3} ms; indexed rescore {:.3} ms; indexed counts {:.3} ms",
                times[0][10], times[1][10], times[2][10]
            );
        }
        compare_observation_visibility(&store, &schema, &seeds, count).await;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    fn observation_early_visibility_sql<'a>(
        s: &Schema<'_>,
        bank: &'a str,
        query: &LinkExpansion<'a>,
    ) -> Result<QueryBuilder<Postgres>> {
        let units = s.qualify("memory_units");
        let mut sql = graph_entity_seed_rows(s, bank, query);
        push_connected_sources(&mut sql, s, query.per_entity_limit);
        // Each distinct connected source gives one posting per visible observation.
        sql.push(" candidate_counts AS (SELECT o.id,tanh(0.5*count(*)::float8) AS score FROM connected cs CROSS JOIN LATERAL (
                SELECT m.id FROM ").push(&units).push(" m WHERE m.source_memory_ids @> ARRAY[cs.id] AND m.bank_id=").push_bind(bank)
                .push(" AND NOT EXISTS (SELECT 1 FROM seed_rows WHERE id=m.id)");
        push_type(&mut sql, query.fact_type);
        push_filters(&mut sql, query.filter)?;
        sql.push(" OFFSET 0) o GROUP BY o.id) SELECT id,'observation'::text AS fact_type,score FROM candidate_counts ORDER BY score DESC,id LIMIT ")
                .push_bind(query.limit);
        Ok(sql)
    }

    async fn compare_observation_visibility(
        store: &PgStore,
        schema: &Schema<'_>,
        seeds: &[Uuid],
        count: i32,
    ) {
        let units = schema.qualify("memory_units");
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {units} SET tags=CASE WHEN mod(substring(text from 13)::int, 3)=1 THEN ARRAY['visible'] ELSE ARRAY['hidden'] END WHERE fact_type='observation'")))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {units}")))
            .execute(store.pool())
            .await
            .unwrap();
        for restricted in [false, true] {
            let filter = RecallFilter {
                tags: if restricted {
                    TagFilter {
                        tags: vec!["visible".into()],
                        mode: hs_core::types::TagsMatch::AnyStrict,
                        ..Default::default()
                    }
                } else {
                    TagFilter::default()
                },
                ..Default::default()
            };
            let query = LinkExpansion {
                seeds,
                fact_type: FactType::Observation,
                per_entity_limit: 200,
                limit: 300,
                filter: &filter,
            };
            let run = |early: bool| {
                let query = &query;
                async move {
                    if early {
                        store
                            .execute_graph_entity(
                                observation_early_visibility_sql(schema, "bank", query).unwrap(),
                                Duration::from_secs(10),
                            )
                            .await
                            .unwrap()
                    } else {
                        store
                            .graph_entity(schema, "bank", query, Duration::from_secs(10))
                            .await
                            .unwrap()
                    }
                }
            };
            let expected = run(false).await;
            assert_ne!(expected, []);
            assert_eq!(expected, run(true).await);
            if count >= 10_000 {
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..20 {
                    for which in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        let actual = run(which == 1).await;
                        times[which].push(start.elapsed().as_secs_f64() * 1000.0);
                        assert_eq!(actual, expected);
                    }
                }
                for samples in &mut times {
                    samples.sort_by(f64::total_cmp);
                }
                println!(
                    "observation visibility restricted={restricted}, {} candidates: {:.3} ms -> {:.3} ms",
                    expected.len(),
                    times[0][10],
                    times[1][10]
                );
            }
        }
    }

    // Historical observation-rescore queries used only for parity/timing.
    fn observation_rescore_sql<'a>(
        s: &Schema<'_>,
        bank: &'a str,
        query: &LinkExpansion<'a>,
        window: bool,
    ) -> Result<QueryBuilder<Postgres>> {
        let units = s.qualify("memory_units");
        let entity = s.qualify("unit_entities");
        let mut sql = QueryBuilder::new(format!(
            "WITH seed_rows AS (SELECT id,source_memory_ids FROM {units} WHERE bank_id="
        ));
        sql.push_bind(bank).push(" AND id=ANY(").push_bind(query.seeds).push(")), seed_sources AS (
            SELECT DISTINCT unnest(source_memory_ids) AS id FROM seed_rows), source_entities AS (
            SELECT DISTINCT ue.entity_id FROM ").push(&entity)
            .push(" ue JOIN seed_sources ss ON ss.id=ue.unit_id), connected AS MATERIALIZED (SELECT DISTINCT unit_id AS id FROM ");
        if window {
            sql.push("(SELECT ue.unit_id,row_number() OVER (PARTITION BY ue.entity_id ORDER BY ue.unit_id DESC) AS rank
                FROM ").push(&entity).push(" ue JOIN source_entities se ON se.entity_id=ue.entity_id) ranked WHERE rank <= ")
                .push_bind(query.per_entity_limit);
        } else {
            sql.push("source_entities se CROSS JOIN LATERAL (SELECT ue.unit_id FROM ")
                .push(&entity)
                .push(" ue WHERE ue.entity_id=se.entity_id ORDER BY ue.unit_id DESC LIMIT ")
                .push_bind(query.per_entity_limit)
                .push(") ranked WHERE true");
        }
        sql.push(" AND NOT EXISTS (SELECT 1 FROM seed_sources ss WHERE ss.id=ranked.unit_id)), candidate_ids AS (
            SELECT DISTINCT o.id FROM connected cs CROSS JOIN LATERAL (SELECT id FROM ").push(&units)
            .push(" WHERE source_memory_ids @> ARRAY[cs.id] OFFSET 0) o), scored AS (
            SELECT m.id,m.fact_type,tanh(0.5*count(DISTINCT cs.id)::float8) AS score FROM candidate_ids ci JOIN ")
            .push(&units).push(" m ON m.id=ci.id CROSS JOIN LATERAL unnest(m.source_memory_ids) src(id)
            JOIN connected cs ON cs.id=src.id WHERE m.bank_id=").push_bind(bank)
            .push(" AND NOT EXISTS (SELECT 1 FROM seed_rows WHERE id=m.id)");
        push_type(&mut sql, query.fact_type);
        push_filters(&mut sql, query.filter)?;
        sql.push(" GROUP BY m.id,m.fact_type) SELECT * FROM scored ORDER BY score DESC,id LIMIT ")
            .push_bind(query.limit);
        Ok(sql)
    }

    async fn seed_observation_hubs(store: &PgStore, s: &Schema<'_>, count: i32) {
        let entities = s.qualify("entities");
        let units = s.qualify("memory_units");
        let postings = s.qualify("unit_entities");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {entities} (id,bank_id,canonical_name)
            SELECT md5('entity'||n)::uuid,'bank','hub '||n FROM generate_series(1,3) n"
        )))
        .execute(store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {units} (id,bank_id,text,fact_type)
            SELECT md5('source'||n)::uuid,'bank','source '||n,'world' FROM generate_series(1,$1) n"
        )))
        .bind(count)
        .execute(store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {postings} (unit_id,entity_id)
            SELECT md5('source'||n)::uuid,md5('entity'||e)::uuid
            FROM generate_series(1,$1) n CROSS JOIN generate_series(1,3) e WHERE mod(n,e)=0"
        )))
        .bind(count)
        .execute(store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {units} (id,bank_id,text,fact_type,source_memory_ids)
            SELECT md5('obs'||n)::uuid,'bank','observation '||n,'observation',
                ARRAY(SELECT md5('source'||i)::uuid FROM generate_series(n,n+4) i) || md5('source'||n)::uuid
            FROM generate_series(1,$1-4,5) n"
        )))
        .bind(count)
        .execute(store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {units}")))
            .execute(store.pool())
            .await
            .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {postings}")))
            .execute(store.pool())
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
    async fn combined_recall_uses_partial_index() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            vector_index_min_rows: 0,
            db_pool_min_size: 0,
            ..hs_core::config::HindsightConfig::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_recall_plan_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store.ensure_embedding_dimension(&schema, 3).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let mut fact = crate::NewUnit::new("compiler".into(), FactType::World);
        fact.embedding = Some(Vector::from(vec![1.0, 0.0, 0.0]));
        crate::bank_commit!(store, &schema, "bank", async |tx| {
            store.insert_facts_batch(tx, &schema, "bank", &[fact]).await
        })
        .await
        .unwrap();
        store
            .maintain_vector_indexes(&schema, "bank")
            .await
            .unwrap();
        let filter = RecallFilter::default();
        let query = CombinedRecall {
            embedding: Some(&[1.0, 0.0, 0.0]),
            text: Some("compiler"),
            fact_types: &[FactType::World],
            filter: &filter,
            limit_per_type: 10,
            min_semantic: 0.3,
            min_keyword: 0.0,
        };
        let mut builder = combined_recall_sql(
            &schema,
            "bank",
            "english",
            &query,
            &["compiler".into()],
            [query.limit_per_type; 2],
        )
        .unwrap();
        let mut statement = builder.build();
        let args = statement.take_arguments().unwrap().unwrap();
        let explain_sql = statement.sql();
        let explain = format!("EXPLAIN {}", explain_sql.as_str());
        let mut tx = store.pool().begin().await.unwrap();
        // Tiny fixtures otherwise favor a sequential scan. This proves the actual
        // UNION ALL statement is eligible for the bank's partial HNSW index.
        sqlx::query("SET LOCAL enable_seqscan=off")
            .execute(&mut *tx)
            .await
            .unwrap();
        let plan: Vec<String> = sqlx::query_scalar_with(sqlx::AssertSqlSafe(explain), args)
            .persistent(false)
            .fetch_all(&mut *tx)
            .await
            .unwrap();
        tx.rollback().await.unwrap();
        assert!(
            plan.iter()
                .any(|line| line.contains("Index Scan using idx_mu_emb_")),
            "{plan:#?}"
        );
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}
