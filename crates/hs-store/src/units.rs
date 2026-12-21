use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use hs_core::{
    Error, Result,
    types::{EntityId, FactType, JsonObject, LinkType, MemoryId, MemoryUnit},
};
use jiff::Timestamp;
use pgvector::Vector;
use serde::Serialize;
use serde_json::Value;
use sqlx::{
    Arguments, PgConnection, QueryBuilder, Row,
    postgres::{PgArguments, PgRow},
    types::Json,
};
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

/// Borrowed fact payload for batch insertion. Per-item metadata, context, and
/// scopes can be shared by every extracted fact without cloning them.
#[derive(Serialize)]
pub struct FactWrite<'a> {
    pub document_id: Option<&'a str>,
    pub text: &'a str,
    #[serde(skip)]
    pub embedding: Option<&'a Vector>,
    pub context: Option<&'a str>,
    pub event_date: Option<Timestamp>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub fact_type: FactType,
    pub metadata: &'a JsonObject,
    pub chunk_id: Option<&'a str>,
    pub tags: Cow<'a, [String]>,
    pub text_signals: Option<Cow<'a, str>>,
    pub source_memory_ids: &'a [MemoryId],
    pub observation_scopes: Option<&'a Value>,
    pub attachment_ids: &'a [String],
    #[serde(skip)]
    pub entity_ids: &'a [EntityId],
}

impl<'a> From<&'a NewUnit> for FactWrite<'a> {
    fn from(unit: &'a NewUnit) -> Self {
        Self {
            document_id: unit.document_id.as_deref(),
            text: &unit.text,
            embedding: unit.embedding.as_ref(),
            context: unit.context.as_deref(),
            event_date: unit.event_date,
            occurred_start: unit.occurred_start,
            occurred_end: unit.occurred_end,
            mentioned_at: unit.mentioned_at,
            fact_type: unit.fact_type,
            metadata: &unit.metadata,
            chunk_id: unit.chunk_id.as_deref(),
            tags: Cow::Borrowed(&unit.tags),
            text_signals: unit.text_signals.as_deref().map(Cow::Borrowed),
            source_memory_ids: &unit.source_memory_ids,
            observation_scopes: unit.observation_scopes.as_ref(),
            attachment_ids: &unit.attachment_ids,
            entity_ids: &unit.entity_ids,
        }
    }
}

// The shared fields are immutable for the lifetime of the batch. Identity
// keys only deduplicate fields borrowing the same data, avoiding large hashes.
#[derive(Clone, Copy, Serialize)]
struct SharedFactFields<'a> {
    document_id: Option<&'a str>,
    context: Option<&'a str>,
    metadata: &'a JsonObject,
    observation_scopes: Option<&'a Value>,
}

#[derive(Serialize)]
struct FactPayload<'a> {
    shared_index: usize,
    text: &'a str,
    event_date: Option<Timestamp>,
    occurred_start: Option<Timestamp>,
    occurred_end: Option<Timestamp>,
    mentioned_at: Option<Timestamp>,
    fact_type: FactType,
    chunk_id: Option<&'a str>,
    tags: &'a [String],
    text_signals: Option<&'a str>,
    source_memory_ids: &'a [MemoryId],
    attachment_ids: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    proof_count: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    created_at: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    consolidated_at: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    consolidation_failed_at: Option<&'a str>,
}

/// Prepared fact identities and wire projections, borrowing their source rows.
/// Shared item metadata, context and scopes are encoded once per shared identity.
pub struct FactBatch<'a> {
    ids: Vec<MemoryId>,
    embeddings: Vec<Option<&'a Vector>>,
    shared: Vec<Json<SharedFactFields<'a>>>,
    payloads: Vec<Json<FactPayload<'a>>>,
    affected: Vec<FactType>,
    observation_proofs: bool,
}

/// Fact arguments encoded before entering the bank commit transaction.
/// Entity IDs are appended after PostgreSQL resolves their canonical identities.
pub struct EncodedFactBatch<'a> {
    bank: Cow<'a, str>,
    ids: Cow<'a, [MemoryId]>,
    affected: Cow<'a, [FactType]>,
    observation_proofs: bool,
    arguments: PgArguments,
}

impl EncodedFactBatch<'_> {
    /// Detach the encoded arguments from their planning rows, retaining only
    /// the small identity and index metadata needed for insertion.
    #[must_use]
    pub fn into_owned(self) -> EncodedFactBatch<'static> {
        EncodedFactBatch {
            bank: Cow::Owned(self.bank.into_owned()),
            ids: Cow::Owned(self.ids.into_owned()),
            affected: Cow::Owned(self.affected.into_owned()),
            observation_proofs: self.observation_proofs,
            arguments: self.arguments,
        }
    }

    /// Number of rows in this encoded batch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Stable identities encoded for this batch, in insertion order.
    #[must_use]
    pub fn ids(&self) -> &[MemoryId] {
        &self.ids
    }

    /// Whether this batch contains no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub(crate) fn matches_observations(&self, bank: &str, entity_count: usize) -> bool {
        self.bank == bank && self.observation_proofs && self.ids.len() == entity_count
    }

    pub(crate) fn has_embeddings(&self) -> bool {
        !self.affected.is_empty()
    }
}

pub(crate) fn distinct_proof_count(sources: &[MemoryId]) -> Result<i32> {
    let distinct = sources.iter().collect::<HashSet<_>>().len();
    i32::try_from(distinct).map_err(|error| anyhow::Error::from(error).into())
}

impl<'a> FactBatch<'a> {
    /// Allocate identities and prepare projections before acquiring a bank lock.
    #[must_use]
    pub fn new(facts: &'a [FactWrite<'a>]) -> Self {
        let mut shared = Vec::new();
        let mut positions = HashMap::new();
        let mut payloads = Vec::with_capacity(facts.len());
        for fact in facts {
            let key = (
                fact.document_id.map(std::ptr::from_ref),
                fact.context.map(std::ptr::from_ref),
                std::ptr::from_ref(fact.metadata),
                fact.observation_scopes.map(std::ptr::from_ref),
            );
            let shared_index = *positions.entry(key).or_insert_with(|| {
                shared.push(Json(SharedFactFields {
                    document_id: fact.document_id,
                    context: fact.context,
                    metadata: fact.metadata,
                    observation_scopes: fact.observation_scopes,
                }));
                shared.len()
            });
            payloads.push(Json(FactPayload {
                shared_index,
                text: fact.text,
                event_date: fact.event_date,
                occurred_start: fact.occurred_start,
                occurred_end: fact.occurred_end,
                mentioned_at: fact.mentioned_at,
                fact_type: fact.fact_type,
                chunk_id: fact.chunk_id,
                tags: &fact.tags,
                text_signals: fact.text_signals.as_deref(),
                source_memory_ids: fact.source_memory_ids,
                attachment_ids: fact.attachment_ids,
                proof_count: None,
                created_at: None,
                consolidated_at: None,
                consolidation_failed_at: None,
            }));
        }
        Self {
            ids: facts.iter().map(|_| Uuid::new_v4()).collect(),
            embeddings: facts.iter().map(|fact| fact.embedding).collect(),
            shared,
            payloads,
            observation_proofs: false,
            affected: FACT_TYPES
                .into_iter()
                .filter(|kind| {
                    facts
                        .iter()
                        .any(|fact| fact.fact_type == *kind && fact.embedding.is_some())
                })
                .collect(),
        }
    }

    /// Prepare observation inserts with their distinct source proof count.
    /// # Errors
    /// Rejects non-observations and unrepresentable proof counts.
    pub fn observations(facts: &'a [FactWrite<'a>]) -> Result<Self> {
        if facts
            .iter()
            .any(|fact| fact.fact_type != FactType::Observation)
        {
            return Err(Error::BadRequest("Expected an observation".into()));
        }
        let mut batch = Self::new(facts);
        batch.observation_proofs = true;
        for (payload, fact) in batch.payloads.iter_mut().zip(facts) {
            payload.0.proof_count = Some(distinct_proof_count(fact.source_memory_ids)?);
        }
        Ok(batch)
    }

    /// Fact identities, in insertion order.
    #[must_use]
    pub fn ids(&self) -> &[MemoryId] {
        &self.ids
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

pub(crate) const LINK_ROWS: &str =
    "unnest($1::uuid[], $2::uuid[], $3::text[], $4::uuid[], $5::float8[])
    l(from_unit_id,to_unit_id,link_type,entity_id,weight)";

/// Column arrays shared by the strict and retain-specific graph writers.
pub(crate) struct LinkColumns {
    pub(crate) from_ids: Vec<MemoryId>,
    pub(crate) to_ids: Vec<MemoryId>,
    pub(crate) kinds: Vec<&'static str>,
    pub(crate) entities: Vec<Option<EntityId>>,
    pub(crate) weights: Vec<f64>,
}

impl LinkColumns {
    pub(crate) fn new(links: &[NewLink]) -> Self {
        let count = links.len();
        let mut result = Self {
            from_ids: Vec::with_capacity(count),
            to_ids: Vec::with_capacity(count),
            kinds: Vec::with_capacity(count),
            entities: Vec::with_capacity(count),
            weights: Vec::with_capacity(count),
        };
        for link in links {
            result.from_ids.push(link.from_unit_id);
            result.to_ids.push(link.to_unit_id);
            result.kinds.push(match link.link_type {
                LinkType::Temporal => "temporal",
                LinkType::Semantic => "semantic",
                LinkType::Entity => "entity",
                LinkType::Causes => "causes",
                LinkType::CausedBy => "caused_by",
                LinkType::Enables => "enables",
                LinkType::Prevents => "prevents",
            });
            result.entities.push(link.entity_id);
            result.weights.push(link.weight);
        }
        result
    }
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
        let rows: Vec<_> = facts.iter().map(FactWrite::from).collect();
        self.insert_fact_rows(tx, s, bank, &rows).await
    }

    /// Insert transferred facts and their original lifecycle values in the same write.
    /// # Errors
    /// Rejects invalid facts, misaligned lifecycle rows and database failures.
    pub async fn insert_transfer_facts_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        units: &[NewUnit],
        stamps: &[crate::transfer::RestoreLifecycle],
        observations: bool,
    ) -> Result<Vec<MemoryId>> {
        if units.len() != stamps.len() {
            return Err(Error::BadRequest(
                "Transfer fact and lifecycle lengths differ".into(),
            ));
        }
        let rows: Vec<_> = units.iter().map(FactWrite::from).collect();
        let mut batch = if observations {
            FactBatch::observations(&rows)?
        } else {
            FactBatch::new(&rows)
        };
        for (payload, stamp) in batch.payloads.iter_mut().zip(stamps) {
            payload.0.created_at = stamp.created_at.as_deref();
            payload.0.consolidated_at = stamp.consolidated_at.as_deref();
            payload.0.consolidation_failed_at = stamp.consolidation_failed_at.as_deref();
            if stamp.proof_count.is_some() {
                payload.0.proof_count = stamp.proof_count;
            }
        }
        let entities: Vec<_> = rows.iter().map(|row| row.entity_ids).collect();
        self.insert_prepared_fact_batch(tx, s, bank, &batch, &entities)
            .await?;
        Ok(batch.ids)
    }

    /// Insert borrowed facts through the same validated batch path.
    ///
    /// # Errors
    /// Propagates invalid references and database errors.
    pub async fn insert_fact_rows(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        facts: &[FactWrite<'_>],
    ) -> Result<Vec<MemoryId>> {
        let batch = FactBatch::new(facts);
        let entity_ids: Vec<_> = facts.iter().map(|fact| fact.entity_ids).collect();
        self.insert_prepared_fact_batch(tx, s, bank, &batch, &entity_ids)
            .await?;
        Ok(batch.ids)
    }

    /// Insert a prepared batch after entity identities have been resolved.
    ///
    /// # Errors
    /// Rejects misaligned entity lists and invalid references, or propagates database errors.
    pub async fn insert_prepared_fact_batch(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        batch: &FactBatch<'_>,
        entities: &[&[EntityId]],
    ) -> Result<()> {
        if entities.len() != batch.ids.len() {
            return Err(Error::BadRequest(
                "Fact and entity lists must have the same length".into(),
            ));
        }
        let encoded = self.encode_fact_batch(bank, batch)?;
        self.insert_encoded_fact_batch(tx, s, encoded, entities)
            .await
    }

    /// Encode invariant fact fields before acquiring the bank commit lock.
    /// # Errors
    /// Propagates PostgreSQL argument encoding errors.
    pub fn encode_fact_batch<'a>(
        &self,
        bank: &'a str,
        batch: &'a FactBatch<'_>,
    ) -> Result<EncodedFactBatch<'a>> {
        let mut arguments = PgArguments::default();
        if !batch.ids.is_empty() {
            arguments
                .add(bank)
                .map_err(|error| db(sqlx::Error::Encode(error)))?;
            arguments
                .add(batch.ids.as_slice())
                .map_err(|error| db(sqlx::Error::Encode(error)))?;
            arguments
                .add(&batch.embeddings)
                .map_err(|error| db(sqlx::Error::Encode(error)))?;
            arguments
                .add(&batch.payloads)
                .map_err(|error| db(sqlx::Error::Encode(error)))?;
            arguments
                .add(&self.text_search_language)
                .map_err(|error| db(sqlx::Error::Encode(error)))?;
            arguments
                .add(&batch.shared)
                .map_err(|error| db(sqlx::Error::Encode(error)))?;
        }
        Ok(EncodedFactBatch {
            bank: Cow::Borrowed(bank),
            ids: Cow::Borrowed(&batch.ids),
            affected: Cow::Borrowed(&batch.affected),
            observation_proofs: batch.observation_proofs,
            arguments,
        })
    }

    /// Insert encoded fact fields and their newly resolved entity identities.
    /// # Errors
    /// Rejects misaligned entity lists, invalid references or database errors.
    pub async fn insert_encoded_fact_batch(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        batch: EncodedFactBatch<'_>,
        entities: &[&[EntityId]],
    ) -> Result<()> {
        let (bank, affected) = self
            .insert_encoded_fact_rows(tx, s, batch, entities)
            .await?;
        self.enqueue_vector_indexes_in(tx, s, &bank, &affected)
            .await?;
        Ok(())
    }

    pub(crate) async fn insert_encoded_fact_rows<'a>(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        batch: EncodedFactBatch<'a>,
        entities: &[&[EntityId]],
    ) -> Result<(Cow<'a, str>, Cow<'a, [FactType]>)> {
        if entities.len() != batch.ids.len() {
            return Err(Error::BadRequest(
                "Fact and entity lists must have the same length".into(),
            ));
        }
        if batch.ids.is_empty() {
            return Ok((batch.bank, batch.affected));
        }
        let (unit_ids, entity_ids): (Vec<_>, Vec<_>) = batch
            .ids
            .iter()
            .zip(entities)
            .flat_map(|(&id, entities)| entities.iter().map(move |entity| (id, *entity)))
            .unzip();
        let mut arguments = batch.arguments;
        arguments
            .add(unit_ids)
            .map_err(|error| db(sqlx::Error::Encode(error)))?;
        arguments
            .add(entity_ids)
            .map_err(|error| db(sqlx::Error::Encode(error)))?;
        let problem: Option<String> =
            sqlx::query_scalar_with(sqlx::AssertSqlSafe(insert_facts_sql(s)), arguments)
                .fetch_one(&mut **tx)
                .await
                .map_err(db)?;
        if let Some(problem) = problem {
            return Err(Error::BadRequest(problem));
        }
        Ok((batch.bank, batch.affected))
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
        let columns = LinkColumns::new(links);
        let valid: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "WITH candidates AS (
               SELECT l.*, b.bank_id, e.id AS matched_entity
               FROM {LINK_ROWS}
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
        )))
        .bind(columns.from_ids)
        .bind(columns.to_ids)
        .bind(columns.kinds)
        .bind(columns.entities)
        .bind(columns.weights)
        .fetch_one(&mut **tx)
        .await
        .map_err(db)?;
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
            let prior = get_units_in(tx, s, bank, &ids).await?.into_iter().next()
                .ok_or_else(|| Error::NotFound("Memory does not exist in the bank".into()))?;
            let invalidate = prior.fact_type != FactType::Observation && (prior.text != edit.text
                || prior.context != edit.context
                || hs_core::scopes::write_scopes(&prior.tags, prior.observation_scopes.as_ref())?
                    != hs_core::scopes::write_scopes(&edit.tags, prior.observation_scopes.as_ref())?);
            if invalidate {
                crate::retain::invalidate_retain_observations(tx, s, bank, &ids).await?;
            }
            archive_units(tx, s, bank, &ids, edit.reason.as_deref()).await?;
            let table = s.qualify("memory_units");
            let sv = search_vector("$8", "fact_type", "$3", "$4", "$5");
            let row = sqlx::query(sqlx::AssertSqlSafe(format!(
                "UPDATE {table} SET text=$3, context=$4, text_signals=$5, embedding=$6, tags=$7,
                 search_vector={sv}, edited_at=clock_timestamp(), updated_at=clock_timestamp(),
                 consolidated_at=CASE WHEN $9 THEN NULL ELSE consolidated_at END,
                 consolidation_failed_at=CASE WHEN $9 THEN NULL ELSE consolidation_failed_at END,
                 consolidation_outage_failures=CASE WHEN $9 THEN NULL ELSE consolidation_outage_failures END,
                 consolidation_outage_at=CASE WHEN $9 THEN NULL ELSE consolidation_outage_at END
                 WHERE bank_id=$1 AND id=$2 RETURNING *, search_vector::text AS search_vector_text",
            )))
            .bind(bank)
            .bind(id)
            .bind(&edit.text)
            .bind(&edit.context)
            .bind(&edit.text_signals)
            .bind(&edit.embedding)
            .bind(&edit.tags)
            .bind(&self.text_search_language)
            .bind(invalidate)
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
        let outcome = self
            .with_bank_commit(s, bank, async |tx| {
                // D-066: a fact deletion invalidates concurrent document retain plans.
                Self::queue_graph_victims_in(tx, s, bank, ids).await?;
                crate::retain::invalidate_retain_observations(tx, s, bank, ids).await?;
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DELETE FROM {} WHERE bank_id=$1 AND observation_id=ANY($2)",
                    s.qualify("observation_history")
                )))
                .bind(bank)
                .bind(ids)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
                let deleted = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                    "WITH deleted AS (
                   DELETE FROM {} WHERE bank_id=$1 AND id=ANY($2) RETURNING id,document_id
                 ), moved AS (
                   UPDATE {} SET updated_at=clock_timestamp() WHERE bank_id=$1
                   AND id IN (SELECT DISTINCT document_id FROM deleted)
                 )
                 SELECT id FROM deleted",
                    s.qualify("memory_units"),
                    s.qualify("documents")
                )))
                .bind(bank)
                .bind(ids)
                .fetch_all(&mut **tx)
                .await
                .map_err(db)?;
                Ok(DeleteOutcome { deleted })
            })
            .await?;
        if !outcome.deleted.is_empty()
            && let Err(error) = self.queue_retracted_mental_models(s, bank).await
        {
            tracing::warn!(%error, "Could not queue mental models after memory deletion");
        }
        Ok(outcome)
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
        let neighbors = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT id, (1 - (embedding OPERATOR(public.<=>) $1))::real FROM {units}
             WHERE bank_id=$2 AND fact_type=$3 AND embedding IS NOT NULL AND NOT(id=ANY($4))
             AND (embedding OPERATOR(public.<=>) $1) <= 1 - $5::float8
             ORDER BY embedding OPERATOR(public.<=>) $1 LIMIT $6",
        )))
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
        let rows: Vec<(Uuid, time::OffsetDateTime)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT id, event_date FROM {units} WHERE bank_id=$1
             AND event_date BETWEEN $2 - make_interval(hours => $3) AND $2 + make_interval(hours => $3)
             ORDER BY abs(extract(epoch FROM event_date - $2)), id LIMIT $4",
        ))).bind(bank).bind(to_pg_time(at)?).bind(window_hours).bind(k)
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
        "WITH shared AS MATERIALIZED (
           SELECT i.position, f.* FROM unnest($6::jsonb[]) WITH ORDINALITY i(payload,position)
           CROSS JOIN LATERAL jsonb_to_record(i.payload) f(document_id text, context text,
             metadata jsonb, observation_scopes jsonb)
         ), records AS MATERIALIZED (
           SELECT u.id, u.embedding, r.*, f.document_id, f.context, f.metadata, f.observation_scopes
           FROM unnest($2::uuid[], $3::public.vector[], $4::jsonb[]) u(id, embedding, payload)
           CROSS JOIN LATERAL jsonb_to_record(u.payload) r(shared_index bigint, text text,
             event_date timestamptz, occurred_start timestamptz, occurred_end timestamptz, mentioned_at timestamptz,
             fact_type text, chunk_id text, tags varchar[], source_memory_ids uuid[],
             text_signals text, attachment_ids text[], proof_count integer, created_at timestamptz, consolidated_at timestamptz, consolidation_failed_at timestamptz)
           JOIN shared f ON f.position=r.shared_index
         ), links AS (
           SELECT * FROM unnest($7::uuid[], $8::uuid[]) AS link(unit_id, entity_id)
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
             source_memory_ids, observation_scopes, text_signals, attachment_ids, search_vector, proof_count, created_at, consolidated_at, consolidation_failed_at)
           SELECT r.id, $1, r.document_id, r.text, r.embedding, r.context, r.event_date,
             r.occurred_start, r.occurred_end, r.mentioned_at, r.fact_type, r.metadata, r.chunk_id, r.tags,
             r.source_memory_ids, r.observation_scopes, r.text_signals, r.attachment_ids, {vector}, coalesce(r.proof_count,1),coalesce(r.created_at,now()),r.consolidated_at,CASE WHEN r.consolidated_at IS NULL THEN r.consolidation_failed_at END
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
    let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
        "SELECT m.*, m.search_vector::text AS search_vector_text FROM {units} m
         JOIN unnest($2::uuid[]) WITH ORDINALITY requested(id, position) ON requested.id = m.id
         WHERE m.bank_id = $1 ORDER BY requested.position",
    )))
    .bind(bank)
    .bind(ids)
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.iter().map(decode_unit).collect()
}

pub(crate) const ARCHIVE_UNIT_FIELDS: &[&str] = &[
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
    let fields = ARCHIVE_UNIT_FIELDS;
    let columns = fields.join(", ");
    let snapshot = format!("m.{}", fields.join(", m."));
    let refresh = format!("EXCLUDED.{}", fields.join(", EXCLUDED."));
    let causal = "('causes','caused_by','enables','prevents')";
    sqlx::query(sqlx::AssertSqlSafe(format!(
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
    ))).bind(bank).bind(ids).bind(reason).execute(conn).await.map_err(db)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    #[ignore = "release-mode PostgreSQL 18 preencoded fact arguments benchmark"]
    async fn benchmark_fact_argument_encoding() {
        use std::time::Instant;
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_retain_encode_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        store
            .ensure_embedding_dimension(&schema, 384)
            .await
            .unwrap();
        for count in [10, 1000, 3000] {
            let unit = NewUnit {
                embedding: Some(Vector::from(vec![0.25; 384])),
                ..NewUnit::new("Compiler source evidence.".repeat(20), FactType::World)
            };
            let rows: Vec<_> = (0..count).map(|_| FactWrite::from(&unit)).collect();
            let mut locked = [Vec::new(), Vec::new()];
            let mut total = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for which in [trial % 2, 1 - trial % 2] {
                    let batch = FactBatch::new(&rows);
                    let entities: Vec<&[EntityId]> = vec![&[]; count];
                    let start = Instant::now();
                    let encoded = if which == 1 {
                        Some(store.encode_fact_batch("bank", &batch).unwrap())
                    } else {
                        None
                    };
                    let mut elapsed = None;
                    let rolled_back: Result<()> = store.with_bank_commit(&schema,"bank", async |tx| {
                        let inside = Instant::now();
                        if let Some(encoded) = encoded {
                            store.insert_encoded_fact_batch(tx,&schema,encoded,&entities).await?;
                        } else {
                            store.insert_prepared_fact_batch(tx,&schema,"bank",&batch,&entities).await?;
                        }
                        elapsed = Some(inside.elapsed());
                        let rows: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {} WHERE bank_id='bank' AND id=ANY($1) AND text=$2 AND embedding::text=$3",schema.qualify("memory_units"))))
                            .bind(batch.ids()).bind(&unit.text).bind(format!("[{}]", vec!["0.25";384].join(","))).fetch_one(&mut **tx).await.unwrap();
                        assert_eq!(rows, i64::try_from(count).unwrap());
                        Err(Error::Cancelled)
                    }).await;
                    assert!(matches!(rolled_back, Err(Error::Cancelled)));
                    locked[which].push(elapsed.unwrap());
                    total[which].push(start.elapsed());
                }
            }
            for sample in locked.iter_mut().chain(&mut total) {
                sample.sort_unstable();
            }
            println!(
                "fact encoding n={count}: inside lock {:?} -> {:?}; overall {:?} -> {:?}",
                locked[0][3], locked[1][3], total[0][3], total[1][3]
            );
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }

    #[test]
    fn fact_batch_serializes_shared_fields_once_and_keeps_distinct_items() {
        let mut unit = NewUnit::new("fact".into(), FactType::World);
        unit.metadata
            .insert("blob".into(), Value::String("x".repeat(24_000)));
        unit.context = Some("same context".into());
        let mut rows = (0..1000)
            .map(|_| FactWrite::from(&unit))
            .collect::<Vec<_>>();
        rows[999].context = Some("different context");
        let batch = FactBatch::new(&rows);
        assert_eq!(batch.shared.len(), 2);
        assert_eq!(batch.payloads[0].0.shared_index, 1);
        assert_eq!(batch.payloads[998].0.shared_index, 1);
        assert_eq!(batch.payloads[999].0.shared_index, 2);
        let shared = serde_json::to_vec(&batch.shared).unwrap();
        let payloads = serde_json::to_vec(&batch.payloads).unwrap();
        assert!(shared.len() < 49_000);
        assert!(payloads.len() < 400_000);
        let payload = serde_json::to_value(&batch.payloads[0]).unwrap();
        assert!(payload.get("metadata").is_none());
        assert!(payload.get("context").is_none());
        assert_eq!(
            batch
                .ids
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            1000
        );
    }
}
