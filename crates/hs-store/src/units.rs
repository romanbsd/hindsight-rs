use hs_core::{
    Error, Result,
    types::{EntityId, FactType, JsonObject, LinkType, MemoryId, MemoryUnit},
};
use jiff::Timestamp;
use pgvector::Vector;
use serde::Serialize;
use serde_json::Value;
use sqlx::{PgConnection, QueryBuilder, Row, postgres::PgRow, types::Json};
use uuid::Uuid;

use crate::{
    Page, Paged, PgFactType, PgStore, PgTx, Schema, db,
    tags::TagFilter,
    types::{json, moment, optional_json, optional_moment, to_pg_time},
    vectors::FACT_TYPES,
};

/// An extracted memory ready to insert into a bank.
#[derive(Clone, Debug, Serialize)]
pub struct NewUnit {
    pub document_id: Option<String>,
    pub text: String,
    #[serde(skip)]
    pub embedding: Option<Vector>,
    pub context: Option<String>,
    pub event_date: Option<Timestamp>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub fact_type: FactType,
    pub metadata: JsonObject,
    pub chunk_id: Option<String>,
    pub tags: Vec<String>,
    pub text_signals: Option<String>,
    pub source_memory_ids: Vec<MemoryId>,
    pub observation_scopes: Option<Value>,
    pub attachment_ids: Vec<String>,
    #[serde(skip)]
    pub entity_ids: Vec<EntityId>,
}

impl NewUnit {
    /// Start a fact with the reference defaults for optional fields.
    #[must_use]
    pub fn new(text: String, fact_type: FactType) -> Self {
        Self {
            document_id: None,
            text,
            embedding: None,
            context: None,
            event_date: None,
            occurred_start: None,
            occurred_end: None,
            mentioned_at: None,
            fact_type,
            metadata: JsonObject::new(),
            chunk_id: None,
            tags: Vec::new(),
            text_signals: None,
            source_memory_ids: Vec::new(),
            observation_scopes: None,
            attachment_ids: Vec::new(),
            entity_ids: Vec::new(),
        }
    }
}

/// A graph edge to insert in a bank transaction.
#[derive(Clone, Debug, Serialize)]
pub struct NewLink {
    pub from_unit_id: MemoryId,
    pub to_unit_id: MemoryId,
    pub link_type: LinkType,
    pub entity_id: Option<EntityId>,
    pub weight: f64,
}

/// Memory list filters and pagination.
#[derive(Clone, Debug, Default)]
pub struct UnitListQuery {
    pub page: Page,
    pub fact_type: Option<FactType>,
    pub document_id: Option<String>,
    pub tags: TagFilter,
}

/// Replace the text and optional contextual fields of a memory.
#[derive(Clone, Debug)]
pub struct UnitEdit {
    pub text: String,
    pub context: Option<String>,
    pub text_signals: Option<String>,
    pub embedding: Option<Vector>,
    pub tags: Vec<String>,
    pub reason: Option<String>,
}

/// Identities removed by a memory mutation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DeleteOutcome {
    pub deleted: Vec<MemoryId>,
}

/// Build the native text-search expression. Arguments are trusted SQL expressions.
pub(crate) fn search_vector(
    lang: &str,
    fact: &str,
    text: &str,
    context: &str,
    signals: &str,
) -> String {
    format!(
        "to_tsvector({lang}::regconfig, CASE WHEN {fact} = 'observation' THEN coalesce({text}, '')
         ELSE coalesce({text}, '') || ' ' || coalesce({context}, '') || ' ' || coalesce({signals}, '') END)",
    )
}

impl PgStore {
    /// Insert a batch of facts and their entity references in the caller's bank transaction.
    ///
    /// # Errors
    ///
    /// Propagates invalid references and database errors.
    pub async fn insert_facts_batch(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        facts: &[NewUnit],
    ) -> Result<Vec<MemoryId>> {
        if facts.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<_> = facts.iter().map(|_| Uuid::new_v4()).collect();
        let embeddings: Vec<_> = facts.iter().map(|unit| unit.embedding.as_ref()).collect();
        let payloads: Vec<_> = facts.iter().map(Json).collect();
        let (unit_ids, entity_ids): (Vec<_>, Vec<_>) = ids
            .iter()
            .zip(facts)
            .flat_map(|(&id, fact)| fact.entity_ids.iter().map(move |entity| (id, *entity)))
            .unzip();
        let problem: Option<String> = sqlx::query_scalar(&insert_facts_sql(s))
            .bind(bank)
            .bind(&ids)
            .bind(embeddings)
            .bind(payloads)
            .bind(&self.text_search_language)
            .bind(unit_ids)
            .bind(entity_ids)
            .fetch_one(&mut **tx)
            .await
            .map_err(db)?;
        if let Some(problem) = problem {
            return Err(Error::BadRequest(problem));
        }
        let affected: Vec<_> = FACT_TYPES
            .into_iter()
            .filter(|fact| {
                facts
                    .iter()
                    .any(|unit| unit.fact_type == *fact && unit.embedding.is_some())
            })
            .collect();
        self.enqueue_vector_indexes_in(tx, s, bank, &affected)
            .await?;
        Ok(ids)
    }

    /// Insert graph links whose units and optional entity belong to the same bank.
    ///
    /// # Errors
    ///
    /// Rejects out-of-range weights and propagates database errors.
    pub async fn insert_links(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        links: &[NewLink],
    ) -> Result<()> {
        if links.is_empty() {
            return Ok(());
        }
        if links.iter().any(|link| !(0.0..=1.0).contains(&link.weight)) {
            return Err(Error::BadRequest(
                "Link weight must be between 0 and 1".into(),
            ));
        }
        let units = s.qualify("memory_units");
        let entities = s.qualify("entities");
        let table = s.qualify("memory_links");
        let valid: bool = sqlx::query_scalar(&format!(
            "WITH candidates AS (
               SELECT l.*, b.bank_id, e.id AS matched_entity
               FROM jsonb_to_recordset($1) l(from_unit_id uuid, to_unit_id uuid, link_type text, entity_id uuid, weight float8)
               LEFT JOIN {units} a ON a.id = l.from_unit_id
               LEFT JOIN {units} b ON b.id = l.to_unit_id AND b.bank_id = a.bank_id
               LEFT JOIN {entities} e ON e.id = l.entity_id AND e.bank_id = b.bank_id
             ), validation AS (
               SELECT NOT EXISTS (SELECT 1 FROM candidates WHERE bank_id IS NULL
                 OR (entity_id IS NOT NULL AND matched_entity IS NULL)) AS valid
             ), inserted AS (
               INSERT INTO {table} (from_unit_id, to_unit_id, link_type, entity_id, weight, bank_id)
               SELECT from_unit_id, to_unit_id, link_type, entity_id, weight, bank_id
               FROM candidates CROSS JOIN validation WHERE valid
               ON CONFLICT DO NOTHING
             )
             SELECT valid FROM validation",
        )).bind(Json(links)).fetch_one(&mut **tx).await.map_err(db)?;
        if !valid {
            return Err(Error::BadRequest(
                "Link endpoints must belong to the same bank".into(),
            ));
        }
        Ok(())
    }

    /// Fetch units in the order of the requested identities.
    ///
    /// # Errors
    ///
    /// Propagates database and decoding errors.
    pub async fn get_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<Vec<MemoryUnit>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        get_units_in(&mut conn, s, bank, ids).await
    }

    /// List memory units with shared tag visibility.
    ///
    /// # Errors
    ///
    /// Propagates invalid filters and database errors.
    pub async fn list_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        q: &UnitListQuery,
    ) -> Result<Paged<MemoryUnit>> {
        let mut sql = QueryBuilder::new(format!(
            "SELECT m.*, m.search_vector::text AS search_vector_text FROM {} m WHERE m.bank_id = ",
            s.qualify("memory_units"),
        ));
        sql.push_bind(bank);
        if let Some(fact) = q.fact_type {
            sql.push(" AND m.fact_type = ").push_bind(PgFactType(fact));
        }
        if let Some(document) = &q.document_id {
            sql.push(" AND m.document_id = ").push_bind(document);
        }
        q.tags.push_sql(&mut sql, "m.tags")?;
        sql.push(" ORDER BY m.created_at DESC, m.id LIMIT ")
            .push_bind(q.page.limit + 1)
            .push(" OFFSET ")
            .push_bind(q.page.offset);
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(q.page
            .finish(rows.iter().map(decode_unit).collect::<Result<_>>()?))
    }

    /// Archive a memory and apply an edit in the same bank transaction.
    ///
    /// # Errors
    ///
    /// Returns `NotFound` when the memory does not exist in this bank.
    pub async fn update_unit(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        edit: &UnitEdit,
    ) -> Result<MemoryUnit> {
        self.with_bank_commit(s, bank, async |tx| {
            let ids = [id];
            archive_units(tx, s, bank, &ids, edit.reason.as_deref()).await?;
            let table = s.qualify("memory_units");
            let sv = search_vector("$8", "fact_type", "$3", "$4", "$5");
            let row = sqlx::query(&format!(
                "UPDATE {table} SET text=$3, context=$4, text_signals=$5, embedding=$6, tags=$7,
                 search_vector={sv}, edited_at=clock_timestamp(), updated_at=clock_timestamp()
                 WHERE bank_id=$1 AND id=$2 RETURNING *, search_vector::text AS search_vector_text",
            ))
            .bind(bank)
            .bind(id)
            .bind(&edit.text)
            .bind(&edit.context)
            .bind(&edit.text_signals)
            .bind(&edit.embedding)
            .bind(&edit.tags)
            .bind(&self.text_search_language)
            .fetch_optional(&mut **tx)
            .await
            .map_err(db)?
            .ok_or_else(|| Error::NotFound("Memory does not exist in the bank".into()))?;
            let updated = decode_unit(&row)?;
            self.enqueue_vector_indexes_in(tx, s, bank, &[updated.fact_type])
                .await?;
            Ok(updated)
        })
        .await
    }

    /// Delete selected memories in a bank and return their IDs.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn delete_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<DeleteOutcome> {
        if ids.is_empty() {
            return Ok(DeleteOutcome::default());
        }
        self.with_bank_commit(s, bank, async |tx| {
            let deleted = sqlx::query_scalar(&format!(
                "DELETE FROM {} WHERE bank_id = $1 AND id = ANY($2) RETURNING id",
                s.qualify("memory_units")
            ))
            .bind(bank)
            .bind(ids)
            .fetch_all(&mut **tx)
            .await
            .map_err(db)?;
            Ok(DeleteOutcome { deleted })
        })
        .await
    }

    /// Return cosine-ranked neighbors, using the same query below the index threshold.
    ///
    /// # Errors
    ///
    /// Rejects invalid search bounds and propagates database errors.
    #[allow(clippy::too_many_arguments)] // The repository signature names each search bound.
    pub async fn semantic_neighbors(
        &self,
        s: &Schema<'_>,
        bank: &str,
        embedding: &[f32],
        fact: FactType,
        k: i64,
        min_similarity: f32,
        exclude: &[MemoryId],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if !(1..=10_000).contains(&k)
            || !(-1.0..=1.0).contains(&min_similarity)
            || embedding.is_empty()
            || embedding.iter().any(|value| !value.is_finite())
        {
            return Err(Error::BadRequest("Invalid semantic search bounds".into()));
        }
        let units = s.qualify("memory_units");
        let mut tx = self.pool.begin().await.map_err(db)?;
        crate::vectors::set_ann_tuning(&mut tx, k, self.ann_scan_tuples).await?;
        let neighbors = sqlx::query_as(&format!(
            "SELECT id, (1 - (embedding OPERATOR(public.<=>) $1))::real FROM {units}
             WHERE bank_id=$2 AND fact_type=$3 AND embedding IS NOT NULL AND NOT(id=ANY($4))
             AND (embedding OPERATOR(public.<=>) $1) <= 1 - $5::float8
             ORDER BY embedding OPERATOR(public.<=>) $1 LIMIT $6",
        ))
        .persistent(false)
        .bind(Vector::from(embedding.to_vec()))
        .bind(bank)
        .bind(PgFactType(fact))
        .bind(exclude)
        .bind(f64::from(min_similarity))
        .bind(k)
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(neighbors)
    }

    /// Fetch temporal neighbors ordered by distance from the requested instant.
    ///
    /// # Errors
    ///
    /// Rejects invalid bounds and propagates database errors.
    pub async fn temporal_neighbors(
        &self,
        s: &Schema<'_>,
        bank: &str,
        at: Timestamp,
        window_hours: i32,
        k: i64,
    ) -> Result<Vec<(MemoryId, Timestamp)>> {
        if window_hours < 0 || !(1..=10_000).contains(&k) {
            return Err(Error::BadRequest("Invalid temporal search bounds".into()));
        }
        let units = s.qualify("memory_units");
        let mut conn = self.acquire().await?;
        let rows: Vec<(Uuid, time::OffsetDateTime)> = sqlx::query_as(&format!(
            "SELECT id, event_date FROM {units} WHERE bank_id=$1
             AND event_date BETWEEN $2 - make_interval(hours => $3) AND $2 + make_interval(hours => $3)
             ORDER BY abs(extract(epoch FROM event_date - $2)), id LIMIT $4",
        )).bind(bank).bind(to_pg_time(at)?).bind(window_hours).bind(k)
            .fetch_all(&mut *conn).await.map_err(db)?;
        rows.into_iter()
            .map(|(id, at)| Ok((id, crate::from_pg_time(at)?)))
            .collect()
    }
}

fn insert_facts_sql(s: &Schema<'_>) -> String {
    let banks = s.qualify("banks");
    let units = s.qualify("memory_units");
    let docs = s.qualify("documents");
    let chunks = s.qualify("chunks");
    let entities = s.qualify("entities");
    let unit_entities = s.qualify("unit_entities");
    let vector = search_vector("$5", "r.fact_type", "r.text", "r.context", "r.text_signals");
    // Both inserts depend on validation. The application may handle a rejected
    // batch inside a transaction and still commit other, independent writes.
    format!(
        "WITH records AS MATERIALIZED (
           SELECT u.id, u.embedding, r.*
           FROM unnest($2::uuid[], $3::public.vector[], $4::jsonb[]) u(id, embedding, payload)
           CROSS JOIN LATERAL jsonb_to_record(u.payload) r(document_id text, text text, context text,
             event_date timestamptz, occurred_start timestamptz, occurred_end timestamptz, mentioned_at timestamptz,
             fact_type text, metadata jsonb, chunk_id text, tags varchar[], source_memory_ids uuid[],
             observation_scopes jsonb, text_signals text, attachment_ids text[])
         ), links AS (
           SELECT * FROM unnest($6::uuid[], $7::uuid[]) AS link(unit_id, entity_id)
         ), validation AS (
           SELECT CASE
             WHEN NOT EXISTS (SELECT 1 FROM {banks} WHERE bank_id = $1) OR EXISTS (
               SELECT 1 FROM records r
               WHERE (r.document_id IS NOT NULL AND NOT EXISTS (
                 SELECT 1 FROM {docs} WHERE bank_id = $1 AND id = r.document_id))
               OR (r.chunk_id IS NOT NULL AND NOT EXISTS (
                 SELECT 1 FROM {chunks} WHERE bank_id = $1 AND chunk_id = r.chunk_id
                   AND (r.document_id IS NULL OR document_id = r.document_id)))
             ) THEN 'A fact references a missing bank document or chunk'
             WHEN EXISTS (
               SELECT 1 FROM links l WHERE NOT EXISTS (
                 SELECT 1 FROM {entities} e WHERE e.id = l.entity_id AND e.bank_id = $1)
             ) THEN 'A fact references an entity outside its bank'
           END AS problem
         ), inserted AS (
           INSERT INTO {units} (id, bank_id, document_id, text, embedding, context, event_date,
             occurred_start, occurred_end, mentioned_at, fact_type, metadata, chunk_id, tags,
             source_memory_ids, observation_scopes, text_signals, attachment_ids, search_vector)
           SELECT r.id, $1, r.document_id, r.text, r.embedding, r.context, r.event_date,
             r.occurred_start, r.occurred_end, r.mentioned_at, r.fact_type, r.metadata, r.chunk_id, r.tags,
             r.source_memory_ids, r.observation_scopes, r.text_signals, r.attachment_ids, {vector}
           FROM records r CROSS JOIN validation WHERE validation.problem IS NULL
           RETURNING id
         ), postings AS (
           INSERT INTO {unit_entities} (unit_id, entity_id)
           SELECT links.* FROM links JOIN inserted ON inserted.id = links.unit_id
           ON CONFLICT DO NOTHING
         )
         SELECT problem FROM validation",
    )
}

pub(crate) async fn get_units_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
) -> Result<Vec<MemoryUnit>> {
    let units = s.qualify("memory_units");
    let rows = sqlx::query(&format!(
        "SELECT m.*, m.search_vector::text AS search_vector_text FROM {units} m
         JOIN unnest($2::uuid[]) WITH ORDINALITY requested(id, position) ON requested.id = m.id
         WHERE m.bank_id = $1 ORDER BY requested.position",
    ))
    .bind(bank)
    .bind(ids)
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.iter().map(decode_unit).collect()
}

pub(crate) async fn archive_units(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
    reason: Option<&str>,
) -> Result<()> {
    let archive = s.qualify("invalidated_memory_units");
    let units = s.qualify("memory_units");
    let entity = s.qualify("unit_entities");
    let links = s.qualify("memory_links");
    let fields = [
        "bank_id",
        "document_id",
        "text",
        "context",
        "event_date",
        "occurred_start",
        "occurred_end",
        "mentioned_at",
        "fact_type",
        "metadata",
        "created_at",
        "updated_at",
        "chunk_id",
        "tags",
        "proof_count",
        "source_memory_ids",
        "consolidated_at",
        "observation_scopes",
        "text_signals",
        "consolidation_failed_at",
        "edited_at",
        "attachment_ids",
        "consolidation_outage_failures",
        "consolidation_outage_at",
    ];
    let columns = fields.join(", ");
    let snapshot = format!("m.{}", fields.join(", m."));
    let refresh = format!("EXCLUDED.{}", fields.join(", EXCLUDED."));
    let causal = "('causes','caused_by','enables','prevents')";
    sqlx::query(&format!(
        "INSERT INTO {archive} (id, {columns}, invalidation_reason, entity_ids, causal_links)
         SELECT m.id, {snapshot}, $3, ARRAY(SELECT entity_id FROM {entity} WHERE unit_id=m.id),
         coalesce((SELECT jsonb_agg(to_jsonb(edge)) FROM (
            SELECT l.from_unit_id, l.to_unit_id, l.link_type, l.weight FROM {links} l
            WHERE l.bank_id=$1 AND (l.from_unit_id=m.id OR l.to_unit_id=m.id) AND l.link_type IN {causal}
            UNION
            SELECT d.from_unit_id, d.to_unit_id, d.link_type, d.weight FROM {archive} a
            CROSS JOIN LATERAL jsonb_to_recordset(a.causal_links)
              AS d(from_unit_id uuid, to_unit_id uuid, link_type text, weight float8)
            WHERE a.bank_id=$1 AND (d.from_unit_id=m.id OR d.to_unit_id=m.id)
              AND d.from_unit_id IS NOT NULL AND d.to_unit_id IS NOT NULL AND d.link_type IN {causal}
         ) edge), '[]')
         FROM {units} m WHERE m.bank_id = $1 AND m.id = ANY($2)
         ON CONFLICT (id) DO UPDATE SET ({columns}, invalidation_reason, entity_ids, causal_links, invalidated_at) =
           ({refresh}, EXCLUDED.invalidation_reason, EXCLUDED.entity_ids, EXCLUDED.causal_links, clock_timestamp())",
    )).bind(bank).bind(ids).bind(reason).execute(conn).await.map_err(db)?;
    Ok(())
}

pub(crate) fn decode_unit(row: &PgRow) -> Result<MemoryUnit> {
    Ok(MemoryUnit {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        document_id: row.try_get("document_id").map_err(db)?,
        text: row.try_get("text").map_err(db)?,
        embedding: row
            .try_get::<Option<Vector>, _>("embedding")
            .map_err(db)?
            .map(|embedding| embedding.to_vec()),
        context: row.try_get("context").map_err(db)?,
        event_date: optional_moment(row, "event_date")?,
        occurred_start: optional_moment(row, "occurred_start")?,
        occurred_end: optional_moment(row, "occurred_end")?,
        mentioned_at: optional_moment(row, "mentioned_at")?,
        fact_type: row.try_get::<PgFactType, _>("fact_type").map_err(db)?.0,
        metadata: json(row, "metadata")?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
        chunk_id: row.try_get("chunk_id").map_err(db)?,
        tags: row.try_get("tags").map_err(db)?,
        proof_count: row.try_get("proof_count").map_err(db)?,
        source_memory_ids: row.try_get("source_memory_ids").map_err(db)?,
        consolidated_at: optional_moment(row, "consolidated_at")?,
        observation_scopes: optional_json(row, "observation_scopes")?,
        text_signals: row.try_get("text_signals").map_err(db)?,
        search_vector: row.try_get("search_vector_text").map_err(db)?,
        consolidation_failed_at: optional_moment(row, "consolidation_failed_at")?,
        edited_at: optional_moment(row, "edited_at")?,
        attachment_ids: row.try_get("attachment_ids").map_err(db)?,
        consolidation_outage_failures: row.try_get("consolidation_outage_failures").map_err(db)?,
        consolidation_outage_at: optional_moment(row, "consolidation_outage_at")?,
    })
}
