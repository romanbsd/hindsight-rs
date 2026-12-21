mod statistics;
pub use statistics::MemoryBucket;

use std::collections::BTreeMap;

use async_trait::async_trait;
use hs_core::{
    Error, RequestContext, Result,
    config::{BankConfigMutation, BankConfigStore, BankProfile, PreparedBankProfile},
    types::{Bank, Disposition, FactType, JsonObject},
};
use sqlx::{PgConnection, Row, postgres::PgRow, types::Json};
use uuid::Uuid;

use crate::{
    Page, Paged, PgFactType, PgStore, PgTx, Schema, db,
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
    pub operations_by_status: BTreeMap<String, i64>,
    pub total_documents: i64,
    pub pending_consolidation: i64,
    pub failed_consolidation: i64,
    pub paused_mental_models: i64,
    pub last_consolidated_at: Option<jiff::Timestamp>,
    pub last_memory_write_at: Option<jiff::Timestamp>,
}

/// Bank profile plus the list endpoint's live metadata.
pub struct BankListRow {
    pub bank: Bank,
    pub fact_count: i64,
    pub last_document_at: Option<jiff::Timestamp>,
    pub last_write_at: Option<jiff::Timestamp>,
    pub display_alias: Option<String>,
    pub matched_aliases: Vec<String>,
}
/// One alias has a unique name and optional primary display status.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct BankAliasEntry {
    pub alias: String,
    pub primary: bool,
}

/// Validate a new bank ID or alias using the URL-segment rules of the HTTP API.
/// # Errors
/// Rejects empty, overly long, reserved, and path-breaking names.
pub fn validate_new_bank_id(bank: &str) -> Result<()> {
    let problem = if bank.is_empty() {
        Some("Bank id must not be empty")
    } else if bank.len() > 192 {
        Some("Bank id is too long: at most 192 bytes of UTF-8 are allowed")
    } else if bank.chars().any(char::is_control) {
        Some("Bank id must not contain control characters")
    } else if bank.contains('/') {
        Some("Bank id must not contain '/': it would split the URL path")
    } else if bank.starts_with('_') {
        Some("Bank id must not start with '_': that prefix is reserved")
    } else {
        None
    };
    problem.map_or(Ok(()), |reason| Err(Error::BadRequest(reason.to_owned())))
}

pub(crate) async fn bank_identity_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    locked: bool,
) -> Result<Option<Uuid>> {
    let lock = if locked { " FOR KEY SHARE" } else { "" };
    sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT internal_id FROM {} WHERE bank_id=$1{lock}",
        s.qualify("banks")
    )))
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
        self.get_bank_profile_with_identity(s, bank, None).await
    }

    /// Read the prompt profile, optionally fencing it to an existing bank incarnation.
    /// # Errors
    /// Propagates database or row decoding errors.
    pub async fn get_bank_profile_with_identity(
        &self,
        s: &Schema<'_>,
        bank: &str,
        identity: Option<Uuid>,
    ) -> Result<Option<hs_core::config::BankProfile>> {
        let mut conn = self.acquire().await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT bank_id,name,disposition,mission FROM {} WHERE bank_id=$1 AND ($2::uuid IS NULL OR internal_id=$2)",
            s.qualify("banks")
        )))
        .bind(bank)
        .bind(identity)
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
        self.ensure_bank_in_with_template(conn, s, bank, defaults, true)
            .await
    }

    // A bank restore replays the source's settings and definitions, so it must
    // start with an empty override map even if the operator configured defaults.
    pub(crate) async fn ensure_restore_bank_in(
        &self,
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        defaults: &BankDefaults,
    ) -> Result<(Bank, bool)> {
        self.ensure_bank_in_with_template(conn, s, bank, defaults, false)
            .await
    }

    async fn ensure_bank_in_with_template(
        &self,
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        defaults: &BankDefaults,
        template: bool,
    ) -> Result<(Bank, bool)> {
        // Existing rows may predate the ID rules. PostgreSQL cannot store a NUL,
        // so reject that case before looking for an existing row.
        if bank.contains('\0') {
            validate_new_bank_id(bank)?;
        }
        if let Some(existing) = get_bank_in(conn, s, bank).await? {
            return Ok((existing, false));
        }
        validate_new_bank_id(bank)?;
        // D-096: both tables share one ID namespace. Take this lock in a separate
        // statement so the insertion's snapshot includes a competing committed claim.
        lock_bank_name(conn, s, bank).await?;
        let banks = s.qualify("banks");
        let aliases = s.qualify("bank_aliases");
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {banks} (bank_id, name, disposition, mission, config)
             SELECT $1, $2, $3, $4, $5
             WHERE NOT EXISTS (SELECT 1 FROM {aliases} WHERE alias = $1)
             ON CONFLICT (bank_id) DO NOTHING RETURNING *",
        )))
        .bind(bank)
        .bind(defaults.name.as_deref().unwrap_or(bank))
        .bind(Json(defaults.disposition))
        .bind(&defaults.mission)
        .bind(Json(if template {
            self.initial_bank_overrides().cloned().unwrap_or_default()
        } else {
            JsonObject::new()
        }))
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
        let existing = get_bank_in(conn, s, bank)
            .await?
            .ok_or_else(|| Error::Conflict(format!("'{bank}' is an alias of another bank")))?;
        Ok((existing, false))
    }

    /// Ensure a bank during a normal write, or fence a default-template write to its creation receipt.
    /// # Errors
    /// Rejects a stale template receipt and propagates storage errors.
    pub async fn ensure_bank_for_context_in(
        &self,
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        defaults: &BankDefaults,
        ctx: &RequestContext,
    ) -> Result<(Bank, bool)> {
        if let Some((template_bank, identity)) = &ctx.template_bank_identity {
            if template_bank != bank {
                return Err(Error::Forbidden(
                    "Template receipt belongs to another bank".into(),
                ));
            }
            let row = sqlx::query(sqlx::AssertSqlSafe(format!(
                "SELECT * FROM {} WHERE bank_id=$1 AND internal_id=$2 FOR KEY SHARE",
                s.qualify("banks")
            )))
            .bind(bank)
            .bind(identity)
            .fetch_optional(conn)
            .await
            .map_err(db)?
            .as_ref()
            .map(decode_bank)
            .transpose()?
            .ok_or_else(|| {
                Error::NotFound("Bank was deleted or recreated during template application".into())
            })?;
            return Ok((row, false));
        }
        self.ensure_bank_in(conn, s, bank, defaults).await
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
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {banks} WHERE ($1::text IS NULL OR kind = $1)
               AND ($2::text IS NULL OR strpos(lower(coalesce(name, '')), lower($2)) > 0)
             ORDER BY bank_id LIMIT $3 OFFSET $4",
        )))
        .bind(&filter.kind)
        .bind(&filter.name_contains)
        .bind(page.limit + 1)
        .bind(page.offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_bank).collect::<Result<_>>()?))
    }

    /// Atomically provision or update a bank's profile and validated configuration (D-096).
    /// # Errors
    /// Returns validation, missing-bank, cancellation or database errors.
    pub async fn write_bank_profile(
        &self,
        s: &Schema<'_>,
        bank: &str,
        create: bool,
        name: Option<String>,
        prepared: PreparedBankProfile,
        ctx: &RequestContext,
    ) -> Result<(BankProfile, Option<Uuid>)> {
        if name.as_deref().is_some_and(|name| name.contains('\0')) {
            return Err(Error::BadRequest(
                "Bank name must not contain NUL bytes".into(),
            ));
        }
        let mut tx = self.begin_bank_commit(s, bank).await?;
        ctx.check_cancelled()?;
        let banks = s.qualify("banks");
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {banks} WHERE bank_id=$1 FOR UPDATE"
        )))
        .bind(bank)
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let (mut bank_row, created) = match row.as_ref() {
            Some(row) => (decode_bank(row)?, false),
            None if create => {
                self.ensure_bank_in(&mut tx, s, bank, &BankDefaults::default())
                    .await?
            }
            None => return Err(Error::NotFound(format!("Bank '{bank}' not found"))),
        };
        if bank_row.kind != "memory" {
            return Err(Error::BadRequest("Expected a memory bank".into()));
        }
        if let Some(name) = &name {
            bank_row.name = Some(name.clone());
        }
        let (profile, config) = prepared.apply(&bank_row)?;
        if name.is_some() || config.is_some() {
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {banks} SET name=coalesce($2,name),
                config=coalesce($3,config),updated_at=CASE WHEN $2::text IS NOT NULL THEN clock_timestamp() ELSE updated_at END
                WHERE bank_id=$1")))
                .bind(bank).bind(name).bind(config.map(Json)).execute(&mut *tx).await.map_err(db)?;
        }
        let created = created.then_some(bank_row.internal_id);
        ctx.check_cancelled()?;
        tx.commit().await.map_err(db)?;
        Ok((profile, created))
    }

    /// Update bank metadata in a serialized bank transaction.
    ///
    /// # Errors
    ///
    /// Returns `NotFound` for an unknown bank and propagates database errors.
    pub async fn update_bank(&self, s: &Schema<'_>, bank: &str, patch: &BankPatch) -> Result<Bank> {
        self.with_bank_commit(s, bank, async |tx| {
            let banks = s.qualify("banks");
            let row = sqlx::query(sqlx::AssertSqlSafe(format!(
                "UPDATE {banks} SET name = CASE WHEN $2 THEN $3 ELSE name END,
                   mission = CASE WHEN $4 THEN $5 ELSE mission END,
                   mission_changed_at = CASE WHEN $4 AND mission IS DISTINCT FROM $5
                                              THEN clock_timestamp() ELSE mission_changed_at END,
                   disposition = coalesce($6, disposition), updated_at = clock_timestamp()
                 WHERE bank_id = $1 RETURNING *",
            )))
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

    /// Collect file keys belonging to a bank before deleting it.
    /// # Errors
    /// Propagates storage errors.
    pub async fn bank_file_keys(&self, s: &Schema<'_>, bank: &str) -> Result<Vec<String>> {
        Self::bank_file_keys_on(&mut *self.acquire().await?, s, bank).await
    }

    async fn bank_file_keys_on(
        conn: &mut sqlx::PgConnection,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Vec<String>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT storage_key FROM {} WHERE bank_id=$1 UNION SELECT file_storage_key FROM {} WHERE bank_id=$1 AND file_storage_key IS NOT NULL UNION SELECT result_metadata->>'storage_key' FROM {} WHERE bank_id=$1 AND operation_type IN ('export_documents','export_bank') AND result_metadata->>'storage_key' IS NOT NULL UNION SELECT task_payload->>'storage_key' FROM {} WHERE bank_id=$1 AND operation_type IN ('file_convert_retain','import_documents','import_bank') AND task_payload->>'storage_key' IS NOT NULL",s.qualify("attachments"),s.qualify("documents"),s.qualify("async_operations"),s.qualify("async_operations")))).bind(bank).fetch_all(conn).await.map_err(db)
    }

    /// Delete a bank, non-cascading data, and its partial vector indexes atomically.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn delete_bank(&self, s: &Schema<'_>, bank: &str) -> Result<()> {
        self.delete_bank_counted(s, bank).await.map(|_| ())
    }

    /// Delete the bank and return the number of live memories, entities and documents removed.
    /// # Errors
    /// Propagates database errors.
    pub async fn delete_bank_counted(&self, s: &Schema<'_>, bank: &str) -> Result<u64> {
        self.with_bank_commit(s, bank, async |tx| {
            let banks = s.qualify("banks");
            let id: Option<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT internal_id FROM {banks} WHERE bank_id = $1 FOR UPDATE"
            )))
            .bind(bank)
            .fetch_optional(&mut **tx)
            .await
            .map_err(db)?;
            let Some(id) = id else { return Ok(0) };
            if !self.native_file_storage {
                let keys = Self::bank_file_keys_on(tx, s, bank).await?;
                Self::queue_cloud_cleanup_in(tx, s, bank, &keys).await?;
            }
            for fact in vectors::FACT_TYPES {
                let index = s.qualify(&vectors::bank_index_name(fact, id));
                sqlx::query(sqlx::AssertSqlSafe(format!("DROP INDEX IF EXISTS {index}")))
                    .execute(&mut **tx)
                    .await
                    .map_err(db)?;
            }
            let documents:Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT id FROM {} WHERE bank_id=$1",s.qualify("documents")))).bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
            Self::delete_document_attachments_in(tx,s,bank,&documents).await?;
            let docs=s.qualify("documents");let files=s.qualify("file_storage");
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {files} f WHERE f.storage_key IN (SELECT file_storage_key FROM {docs} WHERE bank_id=$1) AND NOT EXISTS(SELECT 1 FROM {docs} d WHERE d.bank_id<>$1 AND d.file_storage_key=f.storage_key)")))
                .bind(bank).execute(&mut **tx).await.map_err(db)?;
            let ops=s.qualify("async_operations");
            let operation_files: Vec<crate::operations::RetiredOperationFiles> = sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT {} FROM {ops} WHERE bank_id=$1 AND operation_type IN ('export_documents','export_bank','file_convert_retain')",crate::operations::RETIRED_OPERATION_FILES)))
                .bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
            crate::operations::remove_native_operation_files_in(tx,s,&operation_files).await?;
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {files} WHERE starts_with(storage_key,$2) AND storage_key IN (SELECT task_payload->>'storage_key' FROM {ops} WHERE bank_id=$1 AND operation_type IN ('file_convert_retain','import_documents','import_bank'))")))
                .bind(bank).bind(crate::file_key_prefix(s,bank)).execute(&mut **tx).await.map_err(db)?;
            let mut deleted = 0;
            for table in [
                "memory_units",
                "invalidated_memory_units",
                "entities",
                "documents",
                "bank_stats_cache",
                "entity_maintenance_queue",
                "graph_maintenance_queue",
                "observation_history",
                "llm_requests",
            ] {
                let countable = matches!(table, "memory_units" | "entities" | "documents");
                let table = s.qualify(table);
                let result = sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {table} WHERE bank_id = $1")))
                    .bind(bank)
                    .execute(&mut **tx)
                    .await
                    .map_err(db)?;
                if countable {
                    deleted += result.rows_affected();
                }
            }
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {banks} WHERE bank_id = $1")))
                .bind(bank)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
            Ok(deleted)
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
        self.clear_bank_memories_with_files(s, bank, fact)
            .await
            .map(|(count, _)| count)
    }

    /// Delete the selected memories and, for an unfiltered clear, all document content.
    /// The bank profile, operation archives and other bank-wide definitions remain.
    /// # Errors
    /// Propagates database errors.
    pub async fn clear_bank_memories_with_files(
        &self,
        s: &Schema<'_>,
        bank: &str,
        fact: Option<FactType>,
    ) -> Result<(u64, Vec<String>)> {
        self.clear_bank_memories_configured(s, bank, fact, false)
            .await
    }

    /// Clear memory and atomically schedule reconsolidation when surviving sources are invalidated.
    /// # Errors
    /// Propagates database errors.
    pub async fn clear_bank_memories_configured(
        &self,
        s: &Schema<'_>,
        bank: &str,
        fact: Option<FactType>,
        auto_consolidation: bool,
    ) -> Result<(u64, Vec<String>)> {
        let mut tx = self.begin_bank_commit(s, bank).await?;
        let table = s.qualify("memory_units");
        let mut invalidated = false;
        if let Some(kind) = fact.filter(|kind| *kind != FactType::Observation) {
            let stale: Vec<hs_core::types::MemoryId> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                    "SELECT o.id FROM {table} o WHERE o.bank_id=$1 AND o.fact_type='observation'
                     AND o.source_memory_ids && ARRAY(SELECT id FROM {table} WHERE bank_id=$1 AND fact_type=$2)"
                )))
                .bind(bank)
                .bind(PgFactType(kind))
                .fetch_all(&mut *tx)
                .await
                .map_err(db)?;
            invalidated = !stale.is_empty();
            crate::retain::invalidate_known_observations(&mut tx, s, bank, &stale).await?;
        } else {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE bank_id=$1",
                s.qualify("observation_history")
            )))
            .bind(bank)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        let deleted = sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {table} WHERE bank_id = $1 AND ($2::text IS NULL OR fact_type = $2)"
        )))
        .bind(bank)
        .bind(fact.map(PgFactType))
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        let archived = s.qualify("invalidated_memory_units");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {archived} WHERE bank_id=$1 AND ($2::text IS NULL OR fact_type=$2)"
        )))
        .bind(bank)
        .bind(fact.map(PgFactType))
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let files = if fact.is_none() {
            self.purge_cleared_bank_content_in(&mut tx, s, bank).await?
        } else {
            Vec::new()
        };
        Self::queue_cloud_cleanup_in(&mut tx, s, bank, &files).await?;
        if invalidated && auto_consolidation {
            Self::enqueue_consolidation_in(&mut tx, s, bank, &crate::ConsolidationTask::default())
                .await?;
        }
        self.enqueue_vector_maintenance_in(&mut tx, s, bank, &crate::vectors::FACT_TYPES, true)
            .await?;
        tx.commit().await.map_err(db)?;
        Ok((deleted, files))
    }

    async fn purge_cleared_bank_content_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Vec<String>> {
        let attachments = s.qualify("attachments");
        let documents = s.qualify("documents");
        let document_keys=format!("SELECT storage_key FROM {attachments} WHERE bank_id=$1
            UNION SELECT file_storage_key FROM {documents} WHERE bank_id=$1 AND file_storage_key IS NOT NULL");
        let keys = if self.native_file_storage {
            let files = s.qualify("file_storage");
            let operations = s.qualify("async_operations");
            // Only document/attachment keys are candidates. Preserve shared legacy
            // blobs still referenced by another bank and unfinished operations.
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {files} f WHERE storage_key IN ({document_keys})
                AND NOT EXISTS(SELECT 1 FROM {attachments} a WHERE a.bank_id<>$1 AND a.storage_key=f.storage_key)
                AND NOT EXISTS(SELECT 1 FROM {documents} d WHERE d.bank_id<>$1 AND d.file_storage_key=f.storage_key)
                AND NOT EXISTS(SELECT 1 FROM {operations} o WHERE o.status IN ('pending','processing','failed','cancelled')
                    AND o.task_payload->>'storage_key'=f.storage_key)")))
                .bind(bank).execute(&mut **tx).await.map_err(db)?;
            Vec::new()
        } else {
            sqlx::query_scalar(sqlx::AssertSqlSafe(document_keys.clone()))
                .bind(bank)
                .fetch_all(&mut **tx)
                .await
                .map_err(db)?
        };
        for table in [
            "attachments",
            "documents",
            "entities",
            "graph_maintenance_queue",
            "entity_maintenance_queue",
            "bank_stats_cache",
        ] {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE bank_id=$1",
                s.qualify(table)
            )))
            .bind(bank)
            .execute(&mut **tx)
            .await
            .map_err(db)?;
        }
        Ok(keys)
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

    /// Resolve a canonical bank ID or alias without reading the bank's profile or configuration.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn resolve_bank(
        &self,
        s: &Schema<'_>,
        id: &str,
    ) -> Result<Option<(String, Uuid, String)>> {
        let aliases = s.qualify("bank_aliases");
        let banks = s.qualify("banks");
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT bank_id,internal_id,kind FROM {banks}
            WHERE bank_id=coalesce((SELECT bank_id FROM {aliases} WHERE alias=$1),$1)"
        )))
        .bind(id)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }

    /// Resolve an alias or confirm that the input is a canonical bank ID.
    /// # Errors
    /// Propagates database errors.
    pub async fn resolve_alias(&self, s: &Schema<'_>, id: &str) -> Result<Option<String>> {
        Ok(self.resolve_bank(s, id).await?.map(|(bank, _, _)| bank))
    }

    /// List a bounded page with live watermarks and alias search, sorted by most recent write.
    /// # Errors
    /// Propagates store errors or rejects invalid pagination.
    pub async fn list_bank_summaries(
        &self,
        s: &Schema<'_>,
        offset: i64,
        limit: i64,
        search: Option<&str>,
    ) -> Result<(Vec<BankListRow>, i64)> {
        self.list_bank_summaries_scoped(s, offset, limit, search, None)
            .await
    }

    /// List only permitted bank IDs or aliases, filtering before pagination and counting.
    /// # Errors
    /// Propagates invalid pagination or storage errors.
    pub async fn list_bank_summaries_scoped(
        &self,
        s: &Schema<'_>,
        offset: i64,
        limit: i64,
        search: Option<&str>,
        allowed: Option<&[String]>,
    ) -> Result<(Vec<BankListRow>, i64)> {
        if offset < 0 || !(0..=1_000).contains(&limit) {
            return Err(Error::BadRequest("Invalid page offset or size".into()));
        }
        let mut conn = self.acquire().await?;
        let banks = s.qualify("banks");
        let aliases = s.qualify("bank_aliases");
        let units = s.qualify("memory_units");
        let documents = s.qualify("documents");
        let filter = format!(
            "b.kind = 'memory' AND ($1::text IS NULL OR
             b.bank_id ILIKE $1 OR b.name ILIKE $1 OR EXISTS (
                 SELECT 1 FROM {aliases} a WHERE a.bank_id=b.bank_id AND a.alias ILIKE $1))
             AND ($4::text[] IS NULL OR b.bank_id=ANY($4) OR EXISTS(SELECT 1 FROM {aliases} scope_alias WHERE scope_alias.bank_id=b.bank_id AND scope_alias.alias=ANY($4)))"
        );
        let search = search.filter(|q| !q.is_empty()).map(|q| format!("%{q}%"));
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "WITH matched AS NOT MATERIALIZED (SELECT b.bank_id,b.created_at FROM {banks} b WHERE {filter}),
              candidates AS (
                SELECT b.bank_id,b.created_at,greatest(
                    (SELECT max(updated_at) FROM {documents} WHERE bank_id=b.bank_id),
                    (SELECT max(updated_at) FROM {units} WHERE bank_id=b.bank_id)
                ) AS last_write_at FROM matched b
              ), page AS (
                 SELECT * FROM candidates ORDER BY coalesce(last_write_at,created_at) DESC,bank_id LIMIT $2 OFFSET $3
              )
             SELECT b.*,p.bank_id IS NOT NULL AS present,c.total,p.last_write_at,
                (SELECT max(created_at) FROM {documents} WHERE bank_id=p.bank_id) AS last_document_at,
                (SELECT count(*) FROM {units} WHERE bank_id=p.bank_id) AS fact_count,
                (SELECT alias FROM {aliases} WHERE bank_id=p.bank_id AND is_primary) AS display_alias,
                ARRAY(SELECT alias FROM {aliases} WHERE bank_id=p.bank_id AND alias ILIKE $1
                    AND NOT (p.bank_id ILIKE $1 OR coalesce(b.name,'') ILIKE $1) ORDER BY alias) AS matched_aliases
             FROM (SELECT count(*) AS total FROM matched) c LEFT JOIN page p ON true
             LEFT JOIN {banks} b ON b.bank_id=p.bank_id ORDER BY coalesce(p.last_write_at,p.created_at) DESC,p.bank_id"
        ))).bind(&search).bind(limit).bind(offset).bind(allowed).fetch_all(&mut *conn).await.map_err(db)?;
        let page = crate::http_reads::decode_counted_page(&rows, |row| {
            Ok(BankListRow {
                bank: decode_bank(row)?,
                fact_count: row.try_get("fact_count").map_err(db)?,
                last_document_at: optional_moment(row, "last_document_at")?,
                last_write_at: optional_moment(row, "last_write_at")?,
                display_alias: row.try_get("display_alias").map_err(db)?,
                matched_aliases: row.try_get("matched_aliases").map_err(db)?,
            })
        })?;
        Ok((page.items, page.total))
    }

    /// List aliases with the primary first, then oldest first.
    /// # Errors
    /// Propagates database errors.
    pub async fn list_bank_aliases(
        &self,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Vec<BankAliasEntry>> {
        let mut conn = self.acquire().await?;
        let aliases = s.qualify("bank_aliases");
        sqlx::query(sqlx::AssertSqlSafe(format!("SELECT alias,is_primary FROM {aliases} WHERE bank_id=$1 ORDER BY is_primary DESC,created_at,alias")))
            .bind(bank).fetch_all(&mut *conn).await.map_err(db)?
            .iter().map(|row| Ok(BankAliasEntry {
                alias: row.try_get("alias").map_err(db)?,
                primary: row.try_get("is_primary").map_err(db)?,
            })).collect()
    }

    /// Add an alias, optionally promoting it in the same bank transaction.
    /// # Errors
    /// Rejects duplicate names and unknown banks; propagates store errors.
    pub async fn create_bank_alias(
        &self,
        s: &Schema<'_>,
        bank: &str,
        alias: &str,
        primary: bool,
    ) -> Result<()> {
        validate_new_bank_id(alias)?;
        if bank == alias {
            return Err(Error::BadRequest(
                "A bank cannot be an alias of itself".into(),
            ));
        }
        self.with_bank_commit(s, bank, async |tx| {
            let aliases = s.qualify("bank_aliases");
            let banks = s.qualify("banks");
            if bank_identity_in(tx, s, bank, false).await?.is_none() {
                return Err(bank_missing());
            }
            lock_bank_name(tx, s, alias).await?;
            let result = sqlx::query(sqlx::AssertSqlSafe(format!(
                "INSERT INTO {aliases}(alias,bank_id)
                 SELECT $1,$2 WHERE NOT EXISTS (SELECT 1 FROM {banks} WHERE bank_id=$1)
                 ON CONFLICT (alias) DO NOTHING"
            )))
            .bind(alias)
            .bind(bank)
            .execute(&mut **tx)
            .await
            .map_err(db)?;
            if result.rows_affected() == 0 {
                return Err(Error::Conflict(format!(
                    "'{alias}' is already taken by another bank or alias"
                )));
            }
            if primary {
                set_primary_alias(tx, s, bank, alias, true).await?;
            }
            Ok(())
        })
        .await
    }

    /// Change the primary alias, preserving the unique-primary invariant.
    /// # Errors
    /// Invalid ownership or database errors are returned.
    pub async fn set_bank_alias_primary(
        &self,
        s: &Schema<'_>,
        bank: &str,
        alias: &str,
        primary: bool,
    ) -> Result<()> {
        self.with_bank_commit(s, bank, async |tx| {
            set_primary_alias(tx, s, bank, alias, primary).await
        })
        .await
    }

    /// Detach an alias scoped to its bank.
    /// # Errors
    /// Returns `NotFound` for an unknown alias, or database errors.
    pub async fn delete_bank_alias(&self, s: &Schema<'_>, bank: &str, alias: &str) -> Result<()> {
        self.with_bank_commit(s, bank, async |tx| {
            let aliases = s.qualify("bank_aliases");
            let removed = sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {aliases} WHERE alias=$1 AND bank_id=$2"
            )))
            .bind(alias)
            .bind(bank)
            .execute(&mut **tx)
            .await
            .map_err(db)?
            .rows_affected();
            if removed == 0 {
                return Err(alias_missing(bank, alias));
            }
            Ok(())
        })
        .await
    }

    /// Compute live fact, link, operation and consolidation counts.
    /// # Errors
    /// Propagates database errors.
    pub async fn bank_stats(&self, s: &Schema<'_>, bank: &str) -> Result<BankStats> {
        let mut conn = self.acquire().await?;
        let units = s.qualify("memory_units");
        let links = s.qualify("memory_links");
        let operations = s.qualify("async_operations");
        let documents = s.qualify("documents");
        let models = s.qualify("mental_models");
        let unit_entities = s.qualify("unit_entities");
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
              "WITH entity_counts AS (
                   SELECT entity_id,count(*) AS n FROM {unit_entities} ue
                   JOIN {units} u ON u.id=ue.unit_id WHERE u.bank_id=$1 GROUP BY entity_id
               ), fact_stats AS (
                   SELECT fact_type,count(*) AS n,max(consolidated_at) AS consolidated,max(updated_at) AS updated,
                   count(*) FILTER(WHERE consolidated_at IS NULL AND consolidation_failed_at IS NULL AND fact_type IN ('world','experience')) AS pending,
                   count(*) FILTER(WHERE consolidation_failed_at IS NOT NULL AND fact_type IN ('world','experience')) AS failed
                   FROM {units} WHERE bank_id=$1 GROUP BY fact_type
               )
               SELECT coalesce(jsonb_object_agg(fact_type,n),'{{}}') AS facts,
                (SELECT coalesce(jsonb_object_agg(link_type, n), '{{}}') FROM
                 (SELECT link_type, count(*) n FROM {links} WHERE bank_id = $1 GROUP BY link_type) l) AS links,
                (SELECT coalesce(sum(n * least(n-1,10)),0)::bigint FROM entity_counts) AS entity_links,
                (SELECT coalesce(jsonb_object_agg(status,n),'{{}}') FROM
                 (SELECT status,count(*) n FROM {operations} WHERE bank_id=$1 GROUP BY status) o) AS ops,
                (SELECT count(*) FROM {documents} WHERE bank_id=$1) AS documents,
                (SELECT count(*) FROM {models} WHERE bank_id=$1 AND last_refresh_failed_at > last_refreshed_at) AS paused,
                max(consolidated) AS last_consolidated_at,max(updated) AS last_memory_write_at,
                coalesce(sum(pending),0)::bigint AS pending_consolidation,
                coalesce(sum(failed),0)::bigint AS failed_consolidation
                FROM fact_stats",
            )))
            .bind(bank).fetch_one(&mut *conn).await.map_err(db)?;
        let mut links_by_type: BTreeMap<String, i64> = json(&row, "links")?;
        let entity_links: i64 = row.try_get("entity_links").map_err(db)?;
        if entity_links > 0 {
            links_by_type.insert("entity".into(), entity_links);
        }
        let operations_by_status: BTreeMap<String, i64> = json(&row, "ops")?;
        Ok(BankStats {
            facts_by_type: json(&row, "facts")?,
            links_by_type,
            pending_operations: operations_by_status
                .get("pending")
                .copied()
                .unwrap_or_default(),
            operations_by_status,
            total_documents: row.try_get("documents").map_err(db)?,
            paused_mental_models: row.try_get("paused").map_err(db)?,
            pending_consolidation: row.try_get("pending_consolidation").map_err(db)?,
            failed_consolidation: row.try_get("failed_consolidation").map_err(db)?,
            last_consolidated_at: optional_moment(&row, "last_consolidated_at")?,
            last_memory_write_at: optional_moment(&row, "last_memory_write_at")?,
        })
    }
}

// Name claims always follow the caller-held bank commit lock. The two-int
// advisory key namespace is disjoint from the single-int bank commit keys,
// so two concurrent name claims never invert the order of those locks.
pub(crate) async fn lock_bank_name(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    name: &str,
) -> Result<()> {
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))")
        .bind(s.as_str())
        .bind(name)
        .execute(conn)
        .await
        .map_err(db)?;
    Ok(())
}

fn alias_missing(bank: &str, alias: &str) -> Error {
    Error::NotFound(format!("Bank '{bank}' has no alias '{alias}'"))
}

async fn set_primary_alias(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    alias: &str,
    primary: bool,
) -> Result<()> {
    let aliases = s.qualify("bank_aliases");
    if primary {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {aliases} SET is_primary=false WHERE bank_id=$1 AND is_primary AND alias<>$2"
        )))
        .bind(bank)
        .bind(alias)
        .execute(&mut *conn)
        .await
        .map_err(db)?;
    }
    if sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {aliases} SET is_primary=$3 WHERE bank_id=$1 AND alias=$2"
    )))
    .bind(bank)
    .bind(alias)
    .bind(primary)
    .execute(&mut *conn)
    .await
    .map_err(db)?
    .rows_affected()
        == 0
    {
        return Err(alias_missing(bank, alias));
    }
    Ok(())
}

#[async_trait]
impl BankConfigStore for PgStore {
    fn initial_bank_overrides(&self) -> Option<&JsonObject> {
        self.default_bank_template()
            .and_then(|manifest| manifest.bank.as_ref())
    }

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
        self.mutate_with_creation(bank, ctx, create_if_missing, mutation)
            .await
            .map(|_| ())
    }

    async fn mutate_with_creation(
        &self,
        bank: &str,
        ctx: &RequestContext,
        create_if_missing: bool,
        mutation: Box<BankConfigMutation<'_>>,
    ) -> Result<Option<Uuid>> {
        let schema = Schema::from_context(ctx)?;
        let mut tx = self.begin_bank_commit(&schema, bank).await?;
        ctx.check_cancelled()?;
        let (current, created) = match config_row(&mut tx, &schema, bank, true).await? {
            Some(current) => (current, None),
            None if create_if_missing => {
                let (row, created) = self
                    .ensure_bank_for_context_in(
                        &mut tx,
                        &schema,
                        bank,
                        &BankDefaults::default(),
                        ctx,
                    )
                    .await?;
                (row.config, created.then_some(row.internal_id))
            }
            None => return Ok(None),
        };
        let projected = mutation(current)?;
        set_overrides(&mut tx, &schema, bank, &projected).await?;
        tx.commit().await.map_err(db)?;
        Ok(created)
    }
}

async fn get_bank_in(conn: &mut PgConnection, s: &Schema<'_>, bank: &str) -> Result<Option<Bank>> {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "SELECT * FROM {} WHERE bank_id = $1",
        s.qualify("banks")
    )))
    .bind(bank)
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .as_ref()
    .map(decode_bank)
    .transpose()
}

pub(crate) async fn config_row(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    lock: bool,
) -> Result<Option<JsonObject>> {
    let lock = if lock { " FOR UPDATE" } else { "" };
    let raw: Option<Json<JsonObject>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT config FROM {} WHERE bank_id = $1{lock}",
        s.qualify("banks"),
    )))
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
    let updated = sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET config = $2 WHERE bank_id = $1",
        s.qualify("banks")
    )))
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
