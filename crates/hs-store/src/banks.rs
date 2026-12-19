use std::collections::BTreeMap;

use async_trait::async_trait;
use hs_core::{
    Error, RequestContext, Result,
    config::{BankConfigMutation, BankConfigStore},
    types::{Bank, Disposition, FactType, JsonObject},
};
use sqlx::{PgConnection, Row, postgres::PgRow, types::Json};
use uuid::Uuid;

use crate::{
    Page, Paged, PgFactType, PgStore, Schema, db,
    types::{json, moment, optional_moment},
    vectors,
};

/// Values applied only when a bank is first created.
#[derive(Clone, Debug, Default)]
pub struct BankDefaults {
    pub name: Option<String>,
    pub disposition: Disposition,
    pub mission: Option<String>,
}

/// Filters applied when listing banks.
#[derive(Clone, Debug, Default)]
pub struct BankListFilter {
    pub kind: Option<String>,
    pub name_contains: Option<String>,
}

/// A bank profile patch. The inner null clears a nullable field.
#[derive(Clone, Debug, Default)]
pub struct BankPatch {
    pub name: Option<Option<String>>,
    pub mission: Option<Option<String>>,
    pub disposition: Option<Disposition>,
}

/// Counts derived from the bank's live tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BankStats {
    pub facts_by_type: BTreeMap<String, i64>,
    pub links_by_type: BTreeMap<String, i64>,
    pub pending_operations: i64,
}

pub(crate) async fn bank_identity_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    locked: bool,
) -> Result<Option<Uuid>> {
    let lock = if locked { " FOR KEY SHARE" } else { "" };
    sqlx::query_scalar(&format!(
        "SELECT internal_id FROM {} WHERE bank_id=$1{lock}",
        s.qualify("banks")
    ))
    .bind(bank)
    .fetch_optional(conn)
    .await
    .map_err(db)
}

impl PgStore {
    /// Read one bank by canonical ID.
    ///
    /// # Errors
    ///
    /// Propagates database and row decoding errors.
    pub async fn get_bank(&self, s: &Schema<'_>, bank: &str) -> Result<Option<Bank>> {
        let mut conn = self.acquire().await?;
        get_bank_in(&mut conn, s, bank).await
    }

    /// Read the bank incarnation without fetching its configuration or profile.
    /// # Errors
    /// Propagates database errors.
    pub async fn get_bank_identity(&self, s: &Schema<'_>, bank: &str) -> Result<Option<Uuid>> {
        let mut conn = self.acquire().await?;
        bank_identity_in(&mut conn, s, bank, false).await
    }

    /// Read the bank profile consumed by prompts without decoding configuration
    /// or the bank's operation and timestamp fields.
    /// # Errors
    /// Propagates database or row decoding errors.
    pub async fn get_bank_profile(
        &self,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Option<hs_core::config::BankProfile>> {
        let mut conn = self.acquire().await?;
        sqlx::query(&format!(
            "SELECT bank_id,name,disposition,mission FROM {} WHERE bank_id=$1",
            s.qualify("banks")
        ))
        .bind(bank)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(|row| {
            Ok(hs_core::config::BankProfile {
                bank_id: row.try_get("bank_id").map_err(db)?,
                name: row.try_get("name").map_err(db)?,
                disposition: json(row, "disposition")?,
                mission: row.try_get("mission").map_err(db)?,
            })
        })
        .transpose()
    }

    /// Provision a memory bank once and report whether this call created it.
    ///
    /// # Errors
    ///
    /// Propagates database and row decoding errors.
    pub async fn ensure_bank(
        &self,
        s: &Schema<'_>,
        bank: &str,
        defaults: &BankDefaults,
    ) -> Result<(Bank, bool)> {
        self.with_bank_commit(s, bank, async |tx| {
            self.ensure_bank_in(tx, s, bank, defaults).await
        })
        .await
    }

    /// Ensure a bank within a caller-held bank commit transaction.
    /// # Errors
    /// Propagates database or decoding failures.
    pub async fn ensure_bank_in(
        &self,
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        defaults: &BankDefaults,
    ) -> Result<(Bank, bool)> {
        let banks = s.qualify("banks");
        let row = sqlx::query(&format!(
            "INSERT INTO {banks} (bank_id, name, disposition, mission) VALUES ($1, $2, $3, $4)
             ON CONFLICT (bank_id) DO NOTHING RETURNING *",
        ))
        .bind(bank)
        .bind(&defaults.name)
        .bind(Json(defaults.disposition))
        .bind(&defaults.mission)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?;
        if let Some(row) = row {
            let created = decode_bank(&row)?;
            if self.vector_index_min_rows == 0 && vectors::supports_hnsw(conn, s).await? {
                for fact in vectors::FACT_TYPES {
                    vectors::create_index(conn, s, bank, created.internal_id, fact, false).await?;
                }
            }
            return Ok((created, true));
        }
        let existing = get_bank_in(conn, s, bank).await?.ok_or_else(bank_missing)?;
        Ok((existing, false))
    }

    /// List banks ordered by canonical ID.
    ///
    /// # Errors
    ///
    /// Propagates database and row decoding errors.
    pub async fn list_banks(
        &self,
        s: &Schema<'_>,
        page: Page,
        filter: &BankListFilter,
    ) -> Result<Paged<Bank>> {
        let mut conn = self.acquire().await?;
        let banks = s.qualify("banks");
        let rows = sqlx::query(&format!(
            "SELECT * FROM {banks} WHERE ($1::text IS NULL OR kind = $1)
               AND ($2::text IS NULL OR strpos(lower(coalesce(name, '')), lower($2)) > 0)
             ORDER BY bank_id LIMIT $3 OFFSET $4",
        ))
        .bind(&filter.kind)
        .bind(&filter.name_contains)
        .bind(page.limit + 1)
        .bind(page.offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_bank).collect::<Result<_>>()?))
    }

    /// Update bank metadata in a serialized bank transaction.
    ///
    /// # Errors
    ///
    /// Returns `NotFound` for an unknown bank and propagates database errors.
    pub async fn update_bank(&self, s: &Schema<'_>, bank: &str, patch: &BankPatch) -> Result<Bank> {
        self.with_bank_commit(s, bank, async |tx| {
            let banks = s.qualify("banks");
            let row = sqlx::query(&format!(
                "UPDATE {banks} SET name = CASE WHEN $2 THEN $3 ELSE name END,
                   mission = CASE WHEN $4 THEN $5 ELSE mission END,
                   mission_changed_at = CASE WHEN $4 AND mission IS DISTINCT FROM $5
                                              THEN clock_timestamp() ELSE mission_changed_at END,
                   disposition = coalesce($6, disposition), updated_at = clock_timestamp()
                 WHERE bank_id = $1 RETURNING *",
            ))
            .bind(bank)
            .bind(patch.name.is_some())
            .bind(patch.name.as_ref().and_then(Option::as_deref))
            .bind(patch.mission.is_some())
            .bind(patch.mission.as_ref().and_then(Option::as_deref))
            .bind(patch.disposition.map(Json))
            .fetch_optional(&mut **tx)
            .await
            .map_err(db)?
            .ok_or_else(bank_missing)?;
            decode_bank(&row)
        })
        .await
    }

    /// Delete a bank, non-cascading data, and its partial vector indexes atomically.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn delete_bank(&self, s: &Schema<'_>, bank: &str) -> Result<()> {
        self.with_bank_commit(s, bank, async |tx| {
            let banks = s.qualify("banks");
            let id: Option<Uuid> = sqlx::query_scalar(&format!(
                "SELECT internal_id FROM {banks} WHERE bank_id = $1 FOR UPDATE"
            ))
            .bind(bank)
            .fetch_optional(&mut **tx)
            .await
            .map_err(db)?;
            let Some(id) = id else { return Ok(()) };
            for fact in vectors::FACT_TYPES {
                let index = s.qualify(&vectors::bank_index_name(fact, id));
                sqlx::query(&format!("DROP INDEX IF EXISTS {index}"))
                    .execute(&mut **tx)
                    .await
                    .map_err(db)?;
            }
            for table in [
                "memory_units",
                "invalidated_memory_units",
                "entities",
                "documents",
                "bank_stats_cache",
                "entity_maintenance_queue",
                "graph_maintenance_queue",
                "observation_history",
            ] {
                let table = s.qualify(table);
                sqlx::query(&format!("DELETE FROM {table} WHERE bank_id = $1"))
                    .bind(bank)
                    .execute(&mut **tx)
                    .await
                    .map_err(db)?;
            }
            sqlx::query(&format!("DELETE FROM {banks} WHERE bank_id = $1"))
                .bind(bank)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
            Ok(())
        })
        .await
    }

    /// Delete all active memories or one fact type from a bank.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn clear_bank_memories(
        &self,
        s: &Schema<'_>,
        bank: &str,
        fact: Option<FactType>,
    ) -> Result<u64> {
        self.with_bank_commit(s, bank, async |tx| {
            let table = s.qualify("memory_units");
            if let Some(kind) = fact.filter(|kind| *kind != FactType::Observation) {
                let ids: Vec<hs_core::types::MemoryId> = sqlx::query_scalar(&format!(
                    "SELECT id FROM {table} WHERE bank_id=$1 AND fact_type=$2"
                ))
                .bind(bank)
                .bind(PgFactType(kind))
                .fetch_all(&mut **tx)
                .await
                .map_err(db)?;
                crate::retain::invalidate_retain_observations(tx, s, bank, &ids).await?;
            } else {
                sqlx::query(&format!(
                    "DELETE FROM {} WHERE bank_id=$1",
                    s.qualify("observation_history")
                ))
                .bind(bank)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
            }
            Ok(sqlx::query(&format!(
                "DELETE FROM {table} WHERE bank_id = $1 AND ($2::text IS NULL OR fact_type = $2)"
            ))
            .bind(bank)
            .bind(fact.map(PgFactType))
            .execute(&mut **tx)
            .await
            .map_err(db)?
            .rows_affected())
        })
        .await
    }

    /// Read a bank's raw overrides, or an empty object for an unknown bank.
    ///
    /// # Errors
    ///
    /// Propagates database and row decoding errors.
    pub async fn get_config_overrides(&self, s: &Schema<'_>, bank: &str) -> Result<JsonObject> {
        let mut conn = self.acquire().await?;
        Ok(config_row(&mut conn, s, bank, false)
            .await?
            .unwrap_or_default())
    }

    /// Set the raw overrides on an existing bank.
    ///
    /// # Errors
    ///
    /// Returns `NotFound` for an unknown bank, or propagates a database error.
    pub async fn set_config_overrides(
        &self,
        s: &Schema<'_>,
        bank: &str,
        overrides: &JsonObject,
    ) -> Result<()> {
        self.with_bank_commit(s, bank, async |tx| {
            set_overrides(tx, s, bank, overrides).await
        })
        .await
    }

    /// Resolve an alias or confirm that the input is a canonical bank ID.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn resolve_alias(&self, s: &Schema<'_>, id: &str) -> Result<Option<String>> {
        let mut conn = self.acquire().await?;
        let aliases = s.qualify("bank_aliases");
        let banks = s.qualify("banks");
        sqlx::query_scalar(&format!(
            "SELECT coalesce((SELECT bank_id FROM {aliases} WHERE alias = $1),
                             (SELECT bank_id FROM {banks} WHERE bank_id = $1))",
        ))
        .bind(id)
        .fetch_one(&mut *conn)
        .await
        .map_err(db)
    }

    /// Compute live fact, link, and pending operation counts.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn bank_stats(&self, s: &Schema<'_>, bank: &str) -> Result<BankStats> {
        let mut conn = self.acquire().await?;
        let units = s.qualify("memory_units");
        let links = s.qualify("memory_links");
        let operations = s.qualify("async_operations");
        let row = sqlx::query(&format!(
              "SELECT
                (SELECT coalesce(jsonb_object_agg(fact_type, n), '{{}}') FROM
                 (SELECT fact_type, count(*) n FROM {units} WHERE bank_id = $1 GROUP BY fact_type) f) AS facts,
                (SELECT coalesce(jsonb_object_agg(link_type, n), '{{}}') FROM
                 (SELECT link_type, count(*) n FROM {links} WHERE bank_id = $1 GROUP BY link_type) l) AS links,
                (SELECT count(*) FROM {operations} WHERE bank_id = $1 AND status = 'pending') AS pending",
            ))
            .bind(bank).fetch_one(&mut *conn).await.map_err(db)?;
        Ok(BankStats {
            facts_by_type: json(&row, "facts")?,
            links_by_type: json(&row, "links")?,
            pending_operations: row.try_get("pending").map_err(db)?,
        })
    }
}

#[async_trait]
impl BankConfigStore for PgStore {
    async fn load(&self, bank: &str, ctx: &RequestContext) -> Result<Option<JsonObject>> {
        let schema = Schema::from_context(ctx)?;
        let mut conn = self.acquire().await?;
        config_row(&mut conn, &schema, bank, false).await
    }

    async fn mutate(
        &self,
        bank: &str,
        ctx: &RequestContext,
        create_if_missing: bool,
        mutation: Box<BankConfigMutation<'_>>,
    ) -> Result<()> {
        let schema = Schema::from_context(ctx)?;
        let mut tx = self.begin_bank_commit(&schema, bank).await?;
        ctx.check_cancelled()?;
        let current = match config_row(&mut tx, &schema, bank, true).await? {
            Some(current) => current,
            None if create_if_missing => {
                self.ensure_bank_in(&mut tx, &schema, bank, &BankDefaults::default())
                    .await?;
                config_row(&mut tx, &schema, bank, true)
                    .await?
                    .ok_or_else(bank_missing)?
            }
            None => return Ok(()),
        };
        let projected = mutation(current)?;
        set_overrides(&mut tx, &schema, bank, &projected).await?;
        tx.commit().await.map_err(db)
    }
}

async fn get_bank_in(conn: &mut PgConnection, s: &Schema<'_>, bank: &str) -> Result<Option<Bank>> {
    sqlx::query(&format!(
        "SELECT * FROM {} WHERE bank_id = $1",
        s.qualify("banks")
    ))
    .bind(bank)
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .as_ref()
    .map(decode_bank)
    .transpose()
}

async fn config_row(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    lock: bool,
) -> Result<Option<JsonObject>> {
    let lock = if lock { " FOR UPDATE" } else { "" };
    let raw: Option<Json<JsonObject>> = sqlx::query_scalar(&format!(
        "SELECT config FROM {} WHERE bank_id = $1{lock}",
        s.qualify("banks"),
    ))
    .bind(bank)
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    Ok(raw.map(|value| value.0))
}

async fn set_overrides(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    overrides: &JsonObject,
) -> Result<()> {
    let updated = sqlx::query(&format!(
        "UPDATE {} SET config = $2 WHERE bank_id = $1",
        s.qualify("banks")
    ))
    .bind(bank)
    .bind(Json(overrides))
    .execute(conn)
    .await
    .map_err(db)?;
    if updated.rows_affected() == 0 {
        return Err(bank_missing());
    }
    Ok(())
}

fn bank_missing() -> Error {
    Error::NotFound("Bank does not exist".into())
}

fn decode_bank(row: &PgRow) -> Result<Bank> {
    Ok(Bank {
        bank_id: row.try_get("bank_id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        disposition: json(row, "disposition")?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
        mission: row.try_get("mission").map_err(db)?,
        last_consolidated_at: optional_moment(row, "last_consolidated_at")?,
        mission_changed_at: optional_moment(row, "mission_changed_at")?,
        config: json(row, "config")?,
        internal_id: row.try_get("internal_id").map_err(db)?,
        kind: row.try_get("kind").map_err(db)?,
    })
}
