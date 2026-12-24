use futures_util::TryStreamExt;
use hs_core::{
    Error, Result,
    types::{FactType, MemoryId, MemoryUnit},
};
use sqlx::{
    Arguments, QueryBuilder, Row,
    postgres::{PgArguments, PgRow},
    types::Json,
};
use std::{borrow::Cow, collections::HashSet, sync::Arc};

use crate::{
    NewUnit, Page, Paged, PgStore, PgTx, Schema, db,
    tags::TagFilter,
    units::{decode_unit, search_vector},
};

/// Narrow observation tree input, without embedding vectors or source text.
#[derive(serde::Serialize)]
pub struct ObservationTreeRow {
    pub id: MemoryId,
    pub text: String,
    pub proof_count: i32,
    pub entities: Vec<String>,
    pub occurred_start: Option<jiff::Timestamp>,
    pub occurred_end: Option<jiff::Timestamp>,
    pub mentioned_at: Option<jiff::Timestamp>,
    pub updated_at: Option<jiff::Timestamp>,
    pub tags: Vec<String>,
}

/// An observation and its replacement state, borrowing the prepared batch.
pub struct ObservationRewrite<'a> {
    pub id: MemoryId,
    pub unit: &'a NewUnit,
}

#[derive(serde::Serialize)]
struct ObservationPayload<'a> {
    text: &'a str,
    tags: &'a [String],
    source_memory_ids: &'a [MemoryId],
    metadata: &'a hs_core::types::JsonObject,
    observation_scopes: Option<&'a serde_json::Value>,
    proof_count: i32,
}
impl<'a> TryFrom<&'a NewUnit> for ObservationPayload<'a> {
    type Error = Error;
    fn try_from(unit: &'a NewUnit) -> Result<Self> {
        Ok(Self {
            text: &unit.text,
            tags: &unit.tags,
            source_memory_ids: &unit.source_memory_ids,
            metadata: &unit.metadata,
            observation_scopes: unit.observation_scopes.as_ref(),
            proof_count: crate::units::distinct_proof_count(&unit.source_memory_ids)?,
        })
    }
}

/// Observation rewrite arguments encoded before acquiring the commit lock.
pub struct EncodedObservationRewrites<'a> {
    bank: Cow<'a, str>,
    ids: Vec<MemoryId>,
    history_limit: Option<i64>,
    history: Option<PgArguments>,
    replacements: PgArguments,
}

impl EncodedObservationRewrites<'_> {
    /// Detach the encoded batch from the borrowed bank identifier.
    #[must_use]
    pub fn into_owned(self) -> EncodedObservationRewrites<'static> {
        EncodedObservationRewrites {
            bank: Cow::Owned(self.bank.into_owned()),
            ids: self.ids,
            history_limit: self.history_limit,
            history: self.history,
            replacements: self.replacements,
        }
    }
}

/// Inputs validated within the same transaction as consolidation writes.
pub struct ConsolidationCommit<'a> {
    pub facts: &'a [Arc<crate::ConsolidationUnit>],
    pub observations: &'a [Arc<crate::ConsolidationUnit>],
    pub deleted: &'a [MemoryId],
    pub capacity: Option<(&'a [String], i64)>,
    pub entities: &'a [&'a [hs_core::types::EntityId]],
}

struct ObservationWrites<'a> {
    updates: EncodedObservationRewrites<'a>,
    creates: crate::EncodedFactBatch<'a>,
    entities: &'a [&'a [hs_core::types::EntityId]],
}

#[derive(Clone, Copy)]
enum RewriteMode {
    ReturnRows,
    Count,
    LockedSnapshot,
}

impl ObservationWrites<'_> {
    fn validate(&self, bank: &str) -> Result<()> {
        if self.updates.bank != bank
            || !self.creates.matches_observations(bank, self.entities.len())
        {
            return Err(Error::BadRequest(
                "Observation writes must belong to the same bank and have aligned entities".into(),
            ));
        }
        Ok(())
    }
}

fn encode_arg<'q, T>(args: &mut PgArguments, value: T) -> Result<()>
where
    T: sqlx::Encode<'q, sqlx::Postgres> + sqlx::Type<sqlx::Postgres> + 'q,
{
    args.add(value)
        .map_err(|error| db(sqlx::Error::Encode(error)))
}

impl PgStore {
    /// Fetch eligible source facts for consolidation, oldest first.
    ///
    /// # Errors
    ///
    /// Rejects invalid limits or filters and propagates PostgreSQL errors.
    pub async fn unconsolidated_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &TagFilter,
        limit: i64,
    ) -> Result<Vec<MemoryUnit>> {
        let rows = self
            .pending_consolidation_rows(
                s,
                bank,
                filter,
                limit,
                "m.*,m.search_vector::text AS search_vector_text",
            )
            .await?;
        rows.iter().map(decode_unit).collect()
    }

    /// Fetch pending facts without embeddings or unused attributes.
    /// # Errors
    /// Rejects invalid limits and propagates database errors.
    pub async fn consolidation_facts(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &TagFilter,
        limit: i64,
    ) -> Result<Vec<crate::ConsolidationUnit>> {
        let rows = self
            .pending_consolidation_rows(
                s,
                bank,
                filter,
                limit,
                crate::consolidation::CONSOLIDATION_COLUMNS,
            )
            .await?;
        rows.iter()
            .map(crate::consolidation::decode_consolidation_unit)
            .collect()
    }

    /// Fetch only scheduling metadata for candidates before a fair round.
    /// # Errors
    /// Rejects invalid limits and propagates database errors.
    pub async fn consolidation_headers(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &TagFilter,
        limit: i64,
    ) -> Result<Vec<crate::ConsolidationHeader>> {
        let rows = self
            .pending_consolidation_rows(
                s,
                bank,
                filter,
                limit,
                "m.id,m.updated_at,m.tags,m.observation_scopes",
            )
            .await?;
        rows.iter()
            .map(|row| {
                Ok(crate::ConsolidationHeader {
                    id: row.try_get("id").map_err(db)?,
                    updated_at: crate::types::moment(row, "updated_at")?,
                    tags: row.try_get("tags").map_err(db)?,
                    observation_scopes: crate::types::optional_json(row, "observation_scopes")?,
                })
            })
            .collect()
    }

    async fn pending_consolidation_rows(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &TagFilter,
        limit: i64,
        columns: &str,
    ) -> Result<Vec<sqlx::postgres::PgRow>> {
        if !(1..=10_000).contains(&limit) {
            return Err(Error::BadRequest("Invalid consolidation limit".into()));
        }
        let mut sql = QueryBuilder::new(format!(
            "SELECT {columns} FROM {} m WHERE m.bank_id=",
            s.qualify("memory_units"),
        ));
        sql.push_bind(bank)
            .push(crate::consolidation::PENDING_CONSOLIDATION);
        filter.push_sql(&mut sql, "m.tags")?;
        sql.push(" ORDER BY m.created_at,m.id LIMIT ")
            .push_bind(limit);
        let mut conn = self.acquire().await?;
        sql.build().fetch_all(&mut *conn).await.map_err(db)
    }

    /// List observations with the exact requested scope.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn observations_for_scope(
        &self,
        s: &Schema<'_>,
        bank: &str,
        scope: &[String],
        page: Page,
    ) -> Result<Paged<MemoryUnit>> {
        self.list_units(
            s,
            bank,
            &crate::UnitListQuery {
                page,
                fact_type: Some(FactType::Observation),
                document_id: None,
                tags: TagFilter {
                    tags: scope.to_vec(),
                    mode: hs_core::types::TagsMatch::Exact,
                    groups: Vec::new(),
                },
            },
        )
        .await
    }

    /// Insert an observation from a caller's consolidation transaction.
    ///
    /// # Errors
    ///
    /// Rejects non-observation inputs and propagates database errors.
    pub async fn insert_observation(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        observation: &NewUnit,
    ) -> Result<MemoryId> {
        self.insert_observations(tx, s, bank, std::slice::from_ref(observation))
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("Observation insert returned no ID").into())
    }

    /// Insert a batch of observations and set their distinct proof counts.
    /// # Errors
    /// Rejects non-observations and propagates database errors.
    pub async fn insert_observations(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        observations: &[NewUnit],
    ) -> Result<Vec<MemoryId>> {
        let rows: Vec<_> = observations.iter().map(crate::FactWrite::from).collect();
        let batch = crate::FactBatch::observations(&rows)?;
        let entities: Vec<_> = rows.iter().map(|row| row.entity_ids).collect();
        self.insert_prepared_fact_batch(tx, s, bank, &batch, &entities)
            .await?;
        Ok(batch.ids().to_vec())
    }

    /// Prepare borrowed observation replacements as PostgreSQL arguments.
    /// # Errors
    /// Rejects invalid target sets or timestamps and propagates encoding failures.
    pub fn encode_observation_rewrites<'a>(
        &self,
        bank: &'a str,
        updates: &[ObservationRewrite<'_>],
        history_limit: Option<i64>,
    ) -> Result<EncodedObservationRewrites<'a>> {
        let ids: Vec<_> = updates.iter().map(|update| update.id).collect();
        if updates
            .iter()
            .any(|update| update.unit.fact_type != FactType::Observation)
            || ids.iter().collect::<HashSet<_>>().len() != ids.len()
        {
            return Err(Error::BadRequest("Expected distinct observations".into()));
        }
        let mut replacements = PgArguments::default();
        let mut history = None;
        if !updates.is_empty() {
            let payloads: Vec<_> = updates
                .iter()
                .map(|update| ObservationPayload::try_from(update.unit).map(Json))
                .collect::<Result<Vec<_>>>()?;
            let vectors: Vec<_> = updates
                .iter()
                .map(|update| update.unit.embedding.as_ref())
                .collect();
            let times = |field: fn(&NewUnit) -> Option<jiff::Timestamp>| {
                updates
                    .iter()
                    .map(|update| field(update.unit).map(crate::to_pg_time).transpose())
                    .collect::<Result<Vec<_>>>()
            };
            encode_arg(&mut replacements, bank)?;
            encode_arg(&mut replacements, &ids)?;
            encode_arg(&mut replacements, &payloads)?;
            encode_arg(&mut replacements, &vectors)?;
            encode_arg(&mut replacements, &self.text_search_language)?;
            encode_arg(&mut replacements, times(|unit| unit.occurred_start)?)?;
            encode_arg(&mut replacements, times(|unit| unit.occurred_end)?)?;
            encode_arg(&mut replacements, times(|unit| unit.mentioned_at)?)?;
            encode_arg(&mut replacements, times(|unit| unit.event_date)?)?;
            if history_limit.is_some() {
                let mut args = PgArguments::default();
                let sources: Vec<_> = updates
                    .iter()
                    .map(|update| Json(update.unit.source_memory_ids.as_slice()))
                    .collect();
                encode_arg(&mut args, bank)?;
                encode_arg(&mut args, &ids)?;
                encode_arg(&mut args, &sources)?;
                history = Some(args);
            }
        }
        Ok(EncodedObservationRewrites {
            bank: Cow::Borrowed(bank),
            ids,
            history_limit,
            history,
            replacements,
        })
    }

    /// Execute a prepared create and rewrite batch and check index maintenance once.
    /// The surrounding transaction must roll back on any error.
    /// # Errors
    /// Propagates validation and database errors.
    pub async fn commit_observation_writes(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        updates: EncodedObservationRewrites<'_>,
        creates: crate::EncodedFactBatch<'_>,
        entities: &[&[hs_core::types::EntityId]],
    ) -> Result<()> {
        let writes = ObservationWrites {
            updates,
            creates,
            entities,
        };
        writes.validate(bank)?;
        self.apply_observation_writes(tx, s, bank, writes, RewriteMode::Count)
            .await
    }

    /// Check the planned source and observation versions, enforce capacity, and
    /// apply the prepared changes with the observation rows already locked.
    /// The caller must hold the bank commit lock and roll back on any error.
    /// # Errors
    /// Returns `Replan` for stale snapshots or capacity and propagates storage errors.
    pub async fn commit_consolidation_observation_writes(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        updates: EncodedObservationRewrites<'_>,
        creates: crate::EncodedFactBatch<'_>,
        commit: ConsolidationCommit<'_>,
    ) -> Result<u64> {
        let writes = ObservationWrites {
            updates,
            creates,
            entities: commit.entities,
        };
        writes.validate(bank)?;
        Self::require_consolidation_snapshot(tx, s, bank, commit.facts, commit.observations)
            .await?;
        // D-085: the model ran outside the bank lock. Replan if another
        // writer filled the scope before this response could be applied.
        if !writes.creates.is_empty()
            && let Some((tags, cap)) = commit.capacity
        {
            let count = Self::consolidation_scope_count_in(tx, s, bank, tags, cap).await?;
            if i64::try_from(writes.creates.len()).map_err(anyhow::Error::from)? > cap - count {
                return Err(Error::Replan);
            }
        }
        if !writes.updates.ids.is_empty() || !commit.deleted.is_empty() {
            let locked: HashSet<_> = commit
                .observations
                .iter()
                .filter(|unit| unit.fact_type == FactType::Observation)
                .map(|unit| unit.id)
                .collect();
            let deleted: HashSet<_> = commit.deleted.iter().copied().collect();
            if commit.deleted.iter().any(|id| !locked.contains(id))
                || writes
                    .updates
                    .ids
                    .iter()
                    .any(|id| !locked.contains(id) || deleted.contains(id))
            {
                return Err(Error::NotFound(
                    "Observation does not exist in the locked snapshot".into(),
                ));
            }
        }
        let deleted = self
            .delete_observations(tx, s, bank, commit.deleted)
            .await?;
        self.apply_observation_writes(tx, s, bank, writes, RewriteMode::LockedSnapshot)
            .await?;
        Ok(deleted)
    }

    async fn apply_observation_writes(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        writes: ObservationWrites<'_>,
        mode: RewriteMode,
    ) -> Result<()> {
        let ObservationWrites {
            updates,
            creates,
            entities,
        } = writes;
        let rewritten = !updates.ids.is_empty();
        let indexed_creates = creates.has_embeddings();
        self.update_encoded_observation_rows(tx, s, bank, updates, mode)
            .await?;
        self.insert_encoded_fact_rows(tx, s, creates, entities)
            .await?;
        if rewritten || indexed_creates {
            self.enqueue_vector_indexes_in(tx, s, bank, &[FactType::Observation])
                .await?;
        }
        Ok(())
    }

    async fn update_encoded_observation_rows(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        updates: EncodedObservationRewrites<'_>,
        mode: RewriteMode,
    ) -> Result<Vec<PgRow>> {
        let EncodedObservationRewrites {
            bank: _,
            ids,
            history_limit,
            history,
            replacements,
        } = updates;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let units = s.qualify("memory_units");
        if !matches!(mode, RewriteMode::LockedSnapshot) {
            let count:i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM (SELECT id FROM {units} WHERE bank_id=$1 AND id=ANY($2) AND fact_type='observation' ORDER BY id FOR UPDATE) matched")))
            .bind(bank).bind(&ids).fetch_one(&mut **tx).await.map_err(db)?;
            if usize::try_from(count).ok() != Some(ids.len()) {
                return Err(Error::NotFound(
                    "Observation does not exist in the bank".into(),
                ));
            }
        }
        let history_table = s.qualify("observation_history");
        if let Some(args) = history {
            sqlx::query_with(
                sqlx::AssertSqlSafe(observation_history_sql(&units, &history_table).clone()),
                args,
            )
            .execute(&mut **tx)
            .await
            .map_err(db)?;
            if let Some(limit) = history_limit.filter(|limit| *limit > 0) {
                trim_observation_history(tx, &history_table, bank, &ids, limit).await?;
            }
        }
        let sv = search_vector("$5", "m.fact_type", "r.text", "m.context", "m.text_signals");
        let full = matches!(mode, RewriteMode::ReturnRows);
        let sql = observation_update_sql(&units, &sv, full);
        if full {
            let rows = sqlx::query_with(sqlx::AssertSqlSafe(sql.clone()), replacements)
                .fetch_all(&mut **tx)
                .await
                .map_err(db)?;
            if rows.len() != ids.len() {
                return Err(Error::NotFound(
                    "Observation does not exist in the bank".into(),
                ));
            }
            Ok(rows)
        } else {
            let count = sqlx::query_with(sqlx::AssertSqlSafe(sql.clone()), replacements)
                .execute(&mut **tx)
                .await
                .map_err(db)?
                .rows_affected();
            if usize::try_from(count).ok() != Some(ids.len()) {
                return Err(Error::NotFound(
                    "Observation does not exist in the bank".into(),
                ));
            }
            Ok(Vec::new())
        }
    }

    /// Rewrite a live observation and save its prior state in the same transaction.
    ///
    /// # Errors
    ///
    /// Rejects non-observations and propagates database errors.
    pub async fn update_observation(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        observation: &NewUnit,
    ) -> Result<MemoryUnit> {
        self.update_observation_with_history(
            tx,
            s,
            bank,
            id,
            observation,
            self.observation_history_limit,
        )
        .await
    }

    /// Update using the resolved bank's observation-history policy.
    /// # Errors
    /// Rejects invalid observation data and propagates database errors.
    pub async fn update_observation_with_history(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        observation: &NewUnit,
        history_limit: Option<i64>,
    ) -> Result<MemoryUnit> {
        let rows = self
            .update_observation_rows(
                tx,
                s,
                bank,
                &[ObservationRewrite {
                    id,
                    unit: observation,
                }],
                history_limit,
                true,
            )
            .await?;
        decode_unit(
            rows.first()
                .ok_or_else(|| Error::NotFound("Observation does not exist in the bank".into()))?,
        )
    }

    /// Rewrite distinct observations with one history insert, trim and update.
    /// # Errors
    /// Rejects invalid or missing observations and propagates database errors.
    pub async fn update_observations_with_history(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        updates: &[ObservationRewrite<'_>],
        history_limit: Option<i64>,
    ) -> Result<()> {
        self.update_observation_rows(tx, s, bank, updates, history_limit, false)
            .await?;
        Ok(())
    }

    // Both the public single-row adapter and consolidation use the same
    // validated payload, typed timestamps and history transaction.
    async fn update_observation_rows(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        updates: &[ObservationRewrite<'_>],
        history_limit: Option<i64>,
        full: bool,
    ) -> Result<Vec<PgRow>> {
        if updates.is_empty() {
            return Ok(Vec::new());
        }
        let encoded = self.encode_observation_rewrites(bank, updates, history_limit)?;
        let mode = if full {
            RewriteMode::ReturnRows
        } else {
            RewriteMode::Count
        };
        let rows = self
            .update_encoded_observation_rows(tx, s, bank, encoded, mode)
            .await?;
        self.enqueue_vector_indexes_in(tx, s, bank, &[FactType::Observation])
            .await?;
        Ok(rows)
    }

    /// Delete the specified observations within a consolidation transaction.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn delete_observations(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<u64> {
        if ids.is_empty() {
            return Ok(0);
        }
        let units = s.qualify("memory_units");
        let history = s.qualify("observation_history");
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "WITH deleted_history AS (DELETE FROM {history} WHERE bank_id=$1 AND observation_id=ANY($2))
             DELETE FROM {units} WHERE bank_id=$1 AND id=ANY($2) AND fact_type='observation'"
        )))
        .bind(bank)
        .bind(ids)
        .execute(&mut **tx)
        .await
        .map_err(db)?
        .rows_affected())
    }

    /// Mark source facts consolidated within a consolidation transaction.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn mark_consolidated(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<u64> {
        consolidation_state(tx, s, bank, ids, true).await
    }

    /// Reset source facts for consolidation again.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn reset_consolidation(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<u64> {
        crate::bank_commit!(self, s, bank, async |tx| {
            consolidation_state(tx, s, bank, ids, false).await
        })
        .await
    }

    /// Reset evidence that lost its merge target in the batch transaction.
    /// # Errors
    /// Propagates database errors.
    pub async fn reset_consolidation_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<u64> {
        consolidation_state(tx, s, bank, ids, false).await
    }

    /// Scan observation tree inputs bounded by rows and text bytes.
    ///
    /// # Errors
    /// Propagates database errors and rejects oversized result sets.
    pub async fn observation_tree_rows(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &TagFilter,
    ) -> Result<Vec<ObservationTreeRow>> {
        const MAX_ROWS: usize = 250_000;
        const MAX_BYTES: usize = 128 * 1024 * 1024;
        let mut conn = self.acquire().await?;
        let units = s.qualify("memory_units");
        let links = s.qualify("unit_entities");
        let entities = s.qualify("entities");
        let mut query = QueryBuilder::new(format!(
            "SELECT m.id,m.text,coalesce(m.proof_count,0) AS proof_count,m.occurred_start,m.occurred_end,m.mentioned_at,m.updated_at,m.tags,ARRAY(SELECT DISTINCT e.canonical_name FROM {links} ue JOIN {entities} e ON e.id=ue.entity_id AND e.bank_id=m.bank_id WHERE ue.unit_id=m.id OR ue.unit_id=ANY(m.source_memory_ids) ORDER BY e.canonical_name) AS entities FROM {units} m WHERE m.bank_id="
        ));
        query.push_bind(bank).push(" AND m.fact_type='observation'");
        filter.push_sql(&mut query, "m.tags")?;
        query
            .push(" ORDER BY m.id LIMIT ")
            .push_bind(i64::try_from(MAX_ROWS + 1).map_err(anyhow::Error::from)?);
        let mut rows = query.build().fetch(&mut *conn);
        let mut output = Vec::new();
        let mut bytes = 0usize;
        while let Some(row) = rows.try_next().await.map_err(db)? {
            let observation = ObservationTreeRow {
                id: row.try_get("id").map_err(db)?,
                text: row.try_get("text").map_err(db)?,
                proof_count: row.try_get("proof_count").map_err(db)?,
                entities: row.try_get("entities").map_err(db)?,
                occurred_start: crate::types::optional_moment(&row, "occurred_start")?,
                occurred_end: crate::types::optional_moment(&row, "occurred_end")?,
                mentioned_at: crate::types::optional_moment(&row, "mentioned_at")?,
                updated_at: crate::types::optional_moment(&row, "updated_at")?,
                tags: row
                    .try_get::<Option<Vec<String>>, _>("tags")
                    .map_err(db)?
                    .unwrap_or_default(),
            };
            bytes = bytes.saturating_add(observation.text.len()).saturating_add(
                observation
                    .entities
                    .iter()
                    .chain(&observation.tags)
                    .map(String::len)
                    .sum::<usize>(),
            );
            if output.len() == MAX_ROWS || bytes > MAX_BYTES {
                return Err(Error::BadRequest(
                    "Observation tree exceeds the supported size".into(),
                ));
            }
            output.push(observation);
        }
        Ok(output)
    }

    /// Count and page normalized observation tag scopes in descending population order.
    ///
    /// # Errors
    /// Propagates database and row decoding errors.
    pub async fn observation_scope_counts(
        &self,
        s: &Schema<'_>,
        bank: &str,
        limit: i64,
        offset: i64,
    ) -> Result<(i64, Vec<(Vec<String>, i64)>)> {
        self.observation_scope_counts_scoped(
            s,
            bank,
            limit,
            offset,
            &crate::tags::TagFilter::default(),
        )
        .await
    }

    /// Count visibility-scoped observation tag groups before pagination.
    /// # Errors
    /// Propagates storage and invalid filter errors.
    pub async fn observation_scope_counts_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        limit: i64,
        offset: i64,
        scope: &crate::tags::TagFilter,
    ) -> Result<(i64, Vec<(Vec<String>, i64)>)> {
        let mut tx = self.pool().begin().await.map_err(db)?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let units = s.qualify("memory_units");
        let groups = |query: &mut sqlx::QueryBuilder<sqlx::Postgres>| {
            query.push(format!("SELECT ARRAY(SELECT DISTINCT tag FROM unnest(m.tags) tag ORDER BY tag) AS scope,count(*) AS population FROM {units} m WHERE bank_id=")).push_bind(bank.to_owned()).push(" AND fact_type='observation'");
        };
        let mut total = sqlx::QueryBuilder::new("SELECT count(*) FROM (");
        groups(&mut total);
        scope.push_sql(&mut total, "m.tags")?;
        total.push(" GROUP BY scope) scopes");
        let total: i64 = total
            .build_query_scalar()
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
        let mut rows = sqlx::QueryBuilder::new("");
        groups(&mut rows);
        scope.push_sql(&mut rows, "m.tags")?;
        rows.push(" GROUP BY scope ORDER BY population DESC,scope LIMIT ")
            .push_bind(limit)
            .push(" OFFSET ")
            .push_bind(offset);
        let rows = rows
            .build_query_as()
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok((total, rows))
    }

    /// Clear all observations and requeue bank sources, preserving original facts.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn clear_observation_bank(&self, s: &Schema<'_>, bank: &str) -> Result<u64> {
        crate::bank_commit!(self, s,bank,async |tx|{
            let units=s.qualify("memory_units");
            let history=s.qualify("observation_history");
            let banks=s.qualify("banks");
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {history} WHERE bank_id=$1"))).bind(bank)
                .execute(&mut **tx).await.map_err(db)?;
            let count=sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {units} WHERE bank_id=$1 AND fact_type='observation'")))
                .bind(bank).execute(&mut **tx).await.map_err(db)?.rows_affected();
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {units} SET consolidated_at=NULL WHERE bank_id=$1 AND fact_type IN ('world','experience')")))
                .bind(bank).execute(&mut **tx).await.map_err(db)?;
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {banks} SET last_consolidated_at=NULL WHERE bank_id=$1")))
                .bind(bank).execute(&mut **tx).await.map_err(db)?;
            Ok(count)
        }).await
    }

    /// Clear observations derived from one memory and reset its consolidation bookkeeping.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn clear_source_observations(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
    ) -> Result<u64> {
        self.clear_source_observations_scoped(s, bank, id, &hs_core::RequestContext::default())
            .await
    }

    /// Authorize the source memory and clear its derived observations atomically.
    /// # Errors
    /// Rejects an invisible or unwritable source, and propagates storage errors.
    pub async fn clear_source_observations_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        ctx: &hs_core::RequestContext,
    ) -> Result<u64> {
        crate::bank_commit!(self, s,bank,async |tx|{
            if ctx.has_tag_scope() {
                let tags: Option<Vec<String>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT coalesce(tags,ARRAY[]::varchar[]) FROM {} WHERE bank_id=$1 AND id=$2",s.qualify("memory_units")))).bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
                let tags = tags.filter(|tags|crate::tags::TagFilter::matches_groups(&ctx.tag_scope,Some(tags))).ok_or_else(|| Error::NotFound("Memory unit not found".into()))?;
                hs_core::scopes::check_write_tags(ctx,&tags)?;
            }
            let count: i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {} WHERE bank_id=$1 AND fact_type='observation' AND $2=ANY(source_memory_ids)",s.qualify("memory_units"))))
                .bind(bank).bind(id).fetch_one(&mut **tx).await.map_err(db)?;
            crate::retain::invalidate_retain_observations(tx,s,bank,&[id]).await?;
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET consolidated_at=NULL WHERE bank_id=$1 AND id=$2 AND fact_type IN ('world','experience')",s.qualify("memory_units")))).bind(bank).bind(id).execute(&mut **tx).await.map_err(db)?;
            Ok(count.unsigned_abs())
        }).await
    }

    /// Reset permanently failed source memories so the next round can retry.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn recover_consolidation(&self, s: &Schema<'_>, bank: &str) -> Result<u64> {
        crate::bank_commit!(self, s,bank,async |tx|{
            Ok(sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET consolidated_at=NULL,consolidation_failed_at=NULL,consolidation_outage_at=NULL,consolidation_outage_failures=NULL WHERE bank_id=$1 AND fact_type IN ('world','experience') AND consolidation_failed_at IS NOT NULL",s.qualify("memory_units"))))
                .bind(bank).execute(&mut **tx).await.map_err(db)?.rows_affected())
        }).await
    }

    /// Enumerate unique observation tag sets, with an empty set for global observations.
    ///
    /// # Errors
    ///
    /// Propagates database and row decoding errors.
    pub async fn observation_scopes(
        &self,
        s: &Schema<'_>,
        bank: &str,
        page: Page,
    ) -> Result<Paged<Vec<String>>> {
        let mut conn = self.acquire().await?;
        let units = s.qualify("memory_units");
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT DISTINCT ARRAY(SELECT DISTINCT tag FROM unnest(m.tags) tag ORDER BY tag) AS scope
             FROM {units} m WHERE bank_id=$1 AND fact_type='observation' ORDER BY scope LIMIT $2 OFFSET $3",
        ))).bind(bank).bind(page.limit + 1).bind(page.offset)
            .fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(
            rows.iter()
                .map(|row| row.try_get("scope").map_err(db))
                .collect::<Result<_>>()?,
        ))
    }
}

fn observation_history_sql(units: &str, history: &str) -> String {
    format!("INSERT INTO {history} (observation_id,bank_id,content)
      SELECT m.id,m.bank_id,jsonb_build_object('previous_text',m.text,'previous_tags',m.tags,
        'previous_occurred_start',m.occurred_start,'previous_occurred_end',m.occurred_end,
        'previous_mentioned_at',m.mentioned_at,'new_source_memory_ids',
        ARRAY(SELECT src::uuid FROM jsonb_array_elements_text(i.sources) src WHERE NOT(src::uuid=ANY(coalesce(m.source_memory_ids,'{{}}'::uuid[])))))
      FROM unnest($2::uuid[], $3::jsonb[]) i(id,sources)
      JOIN {units} m ON m.id=i.id WHERE m.bank_id=$1 AND m.fact_type='observation'")
}
async fn trim_observation_history(
    tx: &mut PgTx,
    history: &str,
    bank: &str,
    ids: &[MemoryId],
    limit: i64,
) -> Result<()> {
    sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {history} WHERE bank_id=$1 AND id IN (
      SELECT old.id FROM unnest($2::uuid[]) i(observation_id)
      CROSS JOIN LATERAL (SELECT id FROM {history} h WHERE h.bank_id=$1 AND h.observation_id=i.observation_id
        ORDER BY changed_at DESC,id DESC OFFSET $3) old)")))
        .bind(bank).bind(ids).bind(limit).execute(&mut **tx).await.map_err(db)?;
    Ok(())
}
fn observation_update_sql(units: &str, sv: &str, full: bool) -> String {
    let projection = if full {
        " RETURNING m.*,m.search_vector::text AS search_vector_text"
    } else {
        ""
    };
    format!("UPDATE {units} m SET text=r.text,embedding=i.embedding,tags=r.tags,source_memory_ids=r.source_memory_ids,metadata=r.metadata,
      observation_scopes=r.observation_scopes,search_vector={sv},updated_at=clock_timestamp(),
      proof_count=r.proof_count,
      occurred_start=i.occurred_start,occurred_end=i.occurred_end,mentioned_at=i.mentioned_at,event_date=least(m.event_date,i.event_date)
      FROM unnest($2::uuid[],$3::jsonb[],$4::public.vector[],$6::timestamptz[],$7::timestamptz[],$8::timestamptz[],$9::timestamptz[])
         i(id,payload,embedding,occurred_start,occurred_end,mentioned_at,event_date)
      CROSS JOIN LATERAL jsonb_to_record(i.payload) r(text text,tags varchar[],source_memory_ids uuid[],metadata jsonb,observation_scopes jsonb,proof_count integer)
      WHERE m.bank_id=$1 AND m.id=i.id AND m.fact_type='observation'{projection}")
}

async fn consolidation_state(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
    consolidated: bool,
) -> Result<u64> {
    let units = s.qualify("memory_units");
    Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {units} SET consolidated_at=CASE WHEN $3 THEN clock_timestamp() ELSE NULL END,
         consolidation_failed_at=NULL,consolidation_outage_at=NULL,consolidation_outage_failures=NULL
         WHERE bank_id=$1 AND id=ANY($2) AND fact_type <> 'observation'",
    ))).bind(bank).bind(ids).bind(consolidated).execute(&mut **tx).await.map_err(db)?.rows_affected())
}
