use hs_core::{
    Error, Result,
    types::{FactType, MemoryId, MemoryUnit},
};
use sqlx::{QueryBuilder, Row, types::Json};

use crate::{
    NewUnit, Page, Paged, PgStore, PgTx, Schema, db,
    tags::TagFilter,
    units::{decode_unit, search_vector},
};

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
        if !(1..=10_000).contains(&limit) {
            return Err(Error::BadRequest("Invalid consolidation limit".into()));
        }
        let mut sql = QueryBuilder::new(format!(
            "SELECT m.*,m.search_vector::text AS search_vector_text FROM {} m WHERE m.bank_id=",
            s.qualify("memory_units"),
        ));
        sql.push_bind(bank).push(
            " AND m.fact_type IN ('world','experience')
            AND m.consolidated_at IS NULL AND m.consolidation_failed_at IS NULL",
        );
        filter.push_sql(&mut sql, "m.tags")?;
        sql.push(" ORDER BY m.created_at,m.id LIMIT ")
            .push_bind(limit);
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter().map(decode_unit).collect()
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
        if observation.fact_type != FactType::Observation {
            return Err(Error::BadRequest("Expected an observation".into()));
        }
        let ids = self
            .insert_facts_batch(tx, s, bank, std::slice::from_ref(observation))
            .await?;
        let id = ids
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("Observation insert returned no ID"))?;
        let table = s.qualify("memory_units");
        sqlx::query(&format!("UPDATE {table} SET proof_count=(SELECT count(DISTINCT source)::int FROM unnest(source_memory_ids) source)
            WHERE bank_id=$1 AND id=$2"))
            .bind(bank).bind(id).execute(&mut **tx).await.map_err(db)?;
        Ok(id)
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
        if observation.fact_type != FactType::Observation {
            return Err(Error::BadRequest("Expected an observation".into()));
        }
        let units = s.qualify("memory_units");
        let history = s.qualify("observation_history");
        if self.observation_history {
            sqlx::query(&format!(
                "INSERT INTO {history} (observation_id,bank_id,content)
                 SELECT id,bank_id,to_jsonb(m)-'embedding'-'search_vector' FROM {units} m
                 WHERE bank_id=$1 AND id=$2 AND fact_type='observation'",
            ))
            .bind(bank)
            .bind(id)
            .execute(&mut **tx)
            .await
            .map_err(db)?;
            sqlx::query(&format!(
                "DELETE FROM {history} WHERE bank_id=$1 AND observation_id=$2 AND id IN (
                 SELECT id FROM {history} WHERE bank_id=$1 AND observation_id=$2 ORDER BY changed_at DESC,id DESC OFFSET $3)",
            )).bind(bank).bind(id).bind(self.observation_history_limit)
                .execute(&mut **tx).await.map_err(db)?;
        }
        let sv = search_vector("$9", "m.fact_type", "$3", "m.context", "m.text_signals");
        let row = sqlx::query(&format!(
            "UPDATE {units} m SET text=$3,embedding=$4,tags=$5,source_memory_ids=$6,metadata=$7,
              observation_scopes=$8, search_vector={sv}, updated_at=clock_timestamp(),
              proof_count=(SELECT count(DISTINCT source)::int FROM unnest($6::uuid[]) source),
              occurred_start=$10,occurred_end=$11,mentioned_at=$12
             WHERE bank_id=$1 AND id=$2 AND fact_type='observation' RETURNING *,search_vector::text AS search_vector_text",
        ))
        .bind(bank).bind(id).bind(&observation.text).bind(&observation.embedding).bind(&observation.tags)
        .bind(&observation.source_memory_ids).bind(Json(&observation.metadata))
        .bind(observation.observation_scopes.as_ref().map(Json)).bind(&self.text_search_language)
        .bind(observation.occurred_start.map(crate::to_pg_time).transpose()?)
        .bind(observation.occurred_end.map(crate::to_pg_time).transpose()?)
        .bind(observation.mentioned_at.map(crate::to_pg_time).transpose()?)
        .fetch_optional(&mut **tx).await.map_err(db)?.ok_or_else(|| Error::NotFound("Observation does not exist in the bank".into()))?;
        self.enqueue_vector_indexes_in(tx, s, bank, &[FactType::Observation])
            .await?;
        decode_unit(&row)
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
        let units = s.qualify("memory_units");
        let history = s.qualify("observation_history");
        sqlx::query(&format!(
            "DELETE FROM {history} WHERE bank_id=$1 AND observation_id=ANY($2)"
        ))
        .bind(bank)
        .bind(ids)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(sqlx::query(&format!(
            "DELETE FROM {units} WHERE bank_id=$1 AND id=ANY($2) AND fact_type='observation'"
        ))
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
        self.with_bank_commit(s, bank, async |tx| {
            consolidation_state(tx, s, bank, ids, false).await
        })
        .await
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
        let rows = sqlx::query(&format!(
            "SELECT DISTINCT ARRAY(SELECT DISTINCT tag FROM unnest(m.tags) tag ORDER BY tag) AS scope
             FROM {units} m WHERE bank_id=$1 AND fact_type='observation' ORDER BY scope LIMIT $2 OFFSET $3",
        )).bind(bank).bind(page.limit + 1).bind(page.offset)
            .fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(
            rows.iter()
                .map(|row| row.try_get("scope").map_err(db))
                .collect::<Result<_>>()?,
        ))
    }
}

async fn consolidation_state(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
    consolidated: bool,
) -> Result<u64> {
    let units = s.qualify("memory_units");
    Ok(sqlx::query(&format!(
        "UPDATE {units} SET consolidated_at=CASE WHEN $3 THEN clock_timestamp() ELSE NULL END,
         consolidation_failed_at=NULL,consolidation_outage_at=NULL,consolidation_outage_failures=NULL
         WHERE bank_id=$1 AND id=ANY($2) AND fact_type <> 'observation'",
    )).bind(bank).bind(ids).bind(consolidated).execute(&mut **tx).await.map_err(db)?.rows_affected())
}
