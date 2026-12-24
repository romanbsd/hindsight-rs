use crate::{BankDefaults, PgStore, PgTx, Schema, db};
use hs_core::{Error, RequestContext, Result, types::FactType};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::types::Json;
use uuid::Uuid;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ImportConflict {
    #[default]
    Skip,
    Replace,
    NewId,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct RestoreLifecycle {
    pub created_at: Option<String>,
    pub consolidated_at: Option<String>,
    pub consolidation_failed_at: Option<String>,
    pub proof_count: Option<i32>,
}

/// Bank section allowlist. Archive data never identifies SQL columns or tables.
#[derive(Clone, Copy)]
pub enum RestoreSection {
    Bank,
    MentalModel,
    Directive,
    Webhook,
    ModelHistory,
    Audit,
    Llm,
    Operations,
    GraphQueue,
    EntityQueue,
    Archived,
    Attachment,
    Session,
    SessionTurn,
    SessionMoment,
    Page,
}
impl RestoreSection {
    pub const ALL: &'static [Self] = &[
        Self::Bank,
        Self::MentalModel,
        Self::Directive,
        Self::Webhook,
        Self::ModelHistory,
        Self::Audit,
        Self::Llm,
        Self::Operations,
        Self::GraphQueue,
        Self::EntityQueue,
        Self::Archived,
        Self::Attachment,
        Self::Session,
        Self::SessionTurn,
        Self::SessionMoment,
        Self::Page,
    ];
    #[must_use]
    pub fn path(self) -> &'static str {
        self.metadata().0
    }
    #[must_use]
    pub fn table(self) -> &'static str {
        self.metadata().1
    }
    #[must_use]
    pub fn serialized_fields(self) -> &'static [&'static str] {
        self.metadata().2
    }
    #[must_use]
    pub fn from_path(path: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|section| section.path() == path)
    }
    fn metadata(self) -> (&'static str, &'static str, &'static [&'static str]) {
        match self {
            Self::Bank => ("banks", "banks", &["disposition", "config"]),
            Self::MentalModel => (
                "mental_models",
                "mental_models",
                &[
                    "trigger",
                    "reflect_response",
                    "structured_content",
                    "observations",
                ],
            ),
            Self::Directive => ("directives", "directives", &[]),
            Self::Webhook => ("webhooks", "webhooks", &["http_config"]),
            Self::ModelHistory => ("mental_model_history", "mental_model_history", &["content"]),
            Self::Audit => (
                "history/audit_log",
                "audit_log",
                &["request", "response", "metadata"],
            ),
            Self::Llm => (
                "history/llm_requests",
                "llm_requests",
                &["input", "output", "llm_info", "metadata"],
            ),
            Self::Operations => (
                "data/async_operations",
                "async_operations",
                &["result_metadata"],
            ),
            Self::GraphQueue => (
                "data/graph_maintenance_queue",
                "graph_maintenance_queue",
                &[],
            ),
            Self::EntityQueue => (
                "data/entity_maintenance_queue",
                "entity_maintenance_queue",
                &[],
            ),
            Self::Archived => (
                "data/invalidated_memory_units",
                "invalidated_memory_units",
                &["metadata", "observation_scopes", "causal_links"],
            ),
            Self::Attachment => ("attachments", "attachments", &[]),
            Self::Session => (
                "data/sessions",
                "sessions",
                &[
                    "settings",
                    "metadata",
                    "watch_state",
                    "outcomes",
                    "verdicts",
                    "save_plan",
                ],
            ),
            Self::SessionTurn => ("data/session_turns", "session_turns", &["data"]),
            Self::SessionMoment => (
                "data/session_moments",
                "session_moments",
                &["record", "thought"],
            ),
            Self::Page => ("knowledge_pages", "knowledge_pages", &[]),
        }
    }
    #[allow(clippy::too_many_lines)] // This static manifest is the SQL table and column allowlist.
    fn definition(self) -> Result<Vec<&'static str>> {
        let columns: &[&str] = match self {
            Self::Bank | Self::MentalModel | Self::Attachment => {
                return Err(Error::BadRequest(
                    "Transfer section requires specialized restoration".into(),
                ));
            }
            Self::Directive => &[
                "bank_id",
                "id",
                "name",
                "content",
                "priority",
                "is_active",
                "tags",
                "created_at",
                "updated_at",
            ],
            Self::Webhook => &[
                "bank_id",
                "id",
                "url",
                "secret",
                "event_types",
                "enabled",
                "http_config",
                "created_at",
                "updated_at",
            ],
            Self::ModelHistory => &["bank_id", "mental_model_id", "content", "changed_at"],
            Self::Audit => &[
                "bank_id",
                "action",
                "transport",
                "started_at",
                "ended_at",
                "request",
                "response",
                "metadata",
            ],
            Self::Llm => &[
                "bank_id",
                "operation",
                "scope",
                "trace_id",
                "span_id",
                "parent_span_id",
                "provider",
                "model",
                "status",
                "started_at",
                "ended_at",
                "duration_ms",
                "input_tokens",
                "output_tokens",
                "cached_tokens",
                "total_tokens",
                "input",
                "output",
                "error",
                "llm_info",
                "metadata",
                "thoughts_tokens",
            ],
            Self::Operations => &[
                "bank_id",
                "operation_id",
                "operation_type",
                "status",
                "created_at",
                "updated_at",
                "completed_at",
                "error_message",
                "result_metadata",
                "retry_count",
            ],
            Self::GraphQueue => &["bank_id", "unit_id", "enqueued_at"],
            Self::EntityQueue => &["bank_id", "entity_id", "enqueued_at"],
            Self::Archived => {
                return Ok(crate::units::ARCHIVE_UNIT_FIELDS
                    .iter()
                    .copied()
                    .chain([
                        "id",
                        "invalidation_reason",
                        "invalidated_at",
                        "entity_ids",
                        "causal_links",
                    ])
                    .collect());
            }
            Self::Session => &[
                "bank_id",
                "session_id",
                "document_id",
                "settings",
                "metadata",
                "watch_state",
                "outcomes",
                "message_count",
                "last_seq",
                "saved_seq",
                "turns_since_save",
                "last_turn_end",
                "acked_thought",
                "last_thought_number",
                "thought_count",
                "verdicts",
                "last_event_at",
                "save_plan",
                "created_at",
                "updated_at",
            ],
            Self::SessionTurn => &[
                "bank_id",
                "session_id",
                "seq",
                "role",
                "created_at",
                "text",
                "data",
                "message_id",
            ],
            Self::SessionMoment => &[
                "bank_id",
                "session_id",
                "seq",
                "at",
                "thought_seq",
                "thought_number",
                "record",
                "thought",
            ],
            Self::Page => &[
                "bank_id",
                "id",
                "parent_id",
                "kind",
                "name",
                "mental_model_id",
                "sort_order",
                "managed",
                "created_at",
                "updated_at",
            ],
        };
        Ok(columns.to_vec())
    }
}
impl PgStore {
    /// Create a bank inside the caller's transfer transaction. A restore may
    /// never merge into a bank which was created by another operation.
    ///
    /// # Errors
    /// Returns conflict if the target exists, validation or database errors.
    pub async fn ensure_transfer_bank_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        fresh: bool,
    ) -> Result<Uuid> {
        let defaults = BankDefaults::default();
        let (row, created) = if fresh {
            self.ensure_restore_bank_in(tx, s, bank, &defaults).await?
        } else {
            self.ensure_bank_in(tx, s, bank, &defaults).await?
        };
        if row.kind != "memory" {
            return Err(Error::BadRequest("Expected a memory bank".into()));
        }
        if fresh && !created {
            return Err(Error::Conflict(format!(
                "Target bank '{bank}' already exists"
            )));
        }
        Ok(row.internal_id)
    }

    /// Verify the operation's bank is still present while committing a transfer submission.
    ///
    /// # Errors
    /// Returns missing-bank or storage errors.
    pub async fn require_transfer_bank_in(tx: &mut PgTx, s: &Schema<'_>, bank: &str) -> Result<()> {
        let kind: Option<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT kind FROM {} WHERE bank_id=$1 FOR KEY SHARE",
            s.qualify("banks")
        )))
        .bind(bank)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?;
        match kind.as_deref() {
            Some("memory") => Ok(()),
            Some(_) => Err(Error::BadRequest("Expected a memory bank".into())),
            None => Err(Error::NotFound("Bank not found".into())),
        }
    }
    /// Apply an archived bank profile to the previously created target.
    ///
    /// # Errors
    /// Returns validation or database errors.
    pub async fn restore_bank_profile_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        source: &str,
        row: &Value,
    ) -> Result<()> {
        let name = row
            .get("name")
            .and_then(Value::as_str)
            .map(|name| if name == source { bank } else { name });
        let table = s.qualify("banks");
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET name=coalesce($2,name),disposition=coalesce($3,disposition),mission=$4,config=coalesce($5,config),created_at=coalesce($6::timestamptz,created_at),updated_at=coalesce($7::timestamptz,updated_at),last_consolidated_at=$8::timestamptz,mission_changed_at=$9::timestamptz WHERE bank_id=$1")))
            .bind(bank).bind(name).bind(row.get("disposition").filter(|value|!value.is_null()).map(Json))
            .bind(row.get("mission").and_then(Value::as_str)).bind(row.get("config").filter(|value|!value.is_null()).map(Json))
            .bind(row.get("created_at").and_then(Value::as_str)).bind(row.get("updated_at").and_then(Value::as_str))
            .bind(row.get("last_consolidated_at").and_then(Value::as_str)).bind(row.get("mission_changed_at").and_then(Value::as_str))
            .execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Preflight document conflicts before embedding an import.
    ///
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn existing_transfer_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        Self::existing_transfer_documents_on(&mut *self.acquire().await?, s, bank, ids).await
    }

    /// Verify the preflight skips inside the target bank transaction.
    ///
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn existing_transfer_documents_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        Self::existing_transfer_documents_on(tx, s, bank, ids).await
    }

    async fn existing_transfer_documents_on(
        conn: &mut sqlx::PgConnection,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        if ids.is_empty() {
            return Ok(std::collections::HashSet::new());
        }
        let rows: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {} WHERE bank_id=$1 AND id=ANY($2)",
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(conn)
        .await
        .map_err(db)?;
        Ok(rows.into_iter().collect())
    }

    /// Remove a replaced document through the same invalidation path as delete.
    /// The caller has already checked existence inside the locked transaction.
    ///
    /// Resolve existing model identities before preparing imported embeddings.
    /// # Errors
    /// Propagates storage errors.
    pub async fn existing_transfer_models(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        let mut conn = self.acquire().await?;
        Self::existing_transfer_models_on(&mut conn, s, bank, ids).await
    }
    /// Recheck model identities under the transfer commit lock.
    /// # Errors
    /// Propagates storage errors.
    pub async fn existing_transfer_models_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        Self::existing_transfer_models_on(tx, s, bank, ids).await
    }
    async fn existing_transfer_models_on(
        conn: &mut sqlx::PgConnection,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        if ids.is_empty() {
            return Ok(std::collections::HashSet::new());
        }
        let rows: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {} WHERE bank_id=$1 AND id=ANY($2)",
            s.qualify("mental_models")
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(conn)
        .await
        .map_err(db)?;
        Ok(rows.into_iter().collect())
    }

    /// # Errors
    /// Propagates database or scope errors.
    pub async fn replace_transfer_document_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<()> {
        let ids = [id.to_owned()];
        let victims = Self::affected_document_units_in(tx, s, bank, &ids).await?;
        Self::delete_document_ids_in(tx, s, bank, &ids, &victims, None).await?;
        Ok(())
    }

    /// Write carried rows in bounded batches, pinned to the destination bank.
    /// Consecutive rows with the same supplied columns share a statement so SQL
    /// defaults and first-writer conflict ordering remain identical to row inserts.
    ///
    /// # Errors
    /// Rejects malformed sections and propagates database errors.
    pub async fn restore_transfer_rows_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        section: RestoreSection,
        rows: Vec<Value>,
    ) -> Result<u64> {
        let allowed = section.definition()?;
        let table = s.qualify(section.table());
        let mut count = 0;
        let mut batch = Vec::with_capacity(rows.len().min(500));
        let mut current = 0u64;
        for mut row in rows {
            let object = row.as_object_mut().ok_or_else(|| {
                Error::BadRequest("Transfer section entries must be objects".into())
            })?;
            object.insert("bank_id".into(), json!(bank));
            let mask = allowed
                .iter()
                .enumerate()
                .filter(|(_, name)| object.contains_key(**name))
                .fold(0u64, |mask, (index, _)| mask | (1u64 << index));
            if !batch.is_empty() && (current != mask || batch.len() == 500) {
                count += write_transfer_batch(tx, &table, &allowed, current, &batch).await?;
                batch.clear();
            }
            current = mask;
            batch.push(row);
        }
        if !batch.is_empty() {
            count += write_transfer_batch(tx, &table, &allowed, current, &batch).await?;
        }
        Ok(count)
    }

    /// Commit a durable import receipt together with its rows, so a worker retry
    /// cannot re-import data after the transaction already succeeded.
    ///
    /// # Errors
    /// Returns cancelled when the source worker claim is no longer live.
    pub async fn checkpoint_transfer_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        operation_bank: &str,
        ctx: &RequestContext,
        result: &Value,
    ) -> Result<()> {
        Self::require_worker_claim_in(tx, s, operation_bank, ctx.worker_claim.as_ref()).await?;
        if let Some(claim) = &ctx.worker_claim {
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET result_metadata=result_metadata||jsonb_build_object('transfer_commit',$3::jsonb) WHERE bank_id=$1 AND operation_id=$2",s.qualify("async_operations"))))
                .bind(operation_bank).bind(claim.operation_id).bind(Json(result)).execute(&mut **tx).await.map_err(db)?;
        }
        Ok(())
    }
    /// Resolve canonical entity names against the destination bank in one query.
    ///
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn transfer_entity_name_ids_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        names: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<Uuid>>> {
        if names.is_empty() {
            return Ok(std::collections::HashMap::new());
        }
        let rows: Vec<(String, Uuid)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT canonical_name,id FROM {} WHERE bank_id=$1 AND canonical_name=ANY($2) ORDER BY canonical_name,id",
            s.qualify("entities")
        ))).bind(bank).bind(names).fetch_all(&mut **tx).await.map_err(db)?;
        let mut ids: std::collections::HashMap<String, Vec<Uuid>> =
            std::collections::HashMap::new();
        for (name, id) in rows {
            ids.entry(name).or_default().push(id);
        }
        Ok(ids)
    }

    /// Rebuild semantic and temporal relationships for imported facts in their
    /// committing transaction, including facts from every imported document.
    ///
    /// # Errors
    /// Propagates PostgreSQL errors or invalid similarity settings.
    pub async fn transfer_graph_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[Uuid],
        fact_types: &std::collections::HashSet<FactType>,
        minimum: f64,
    ) -> Result<()> {
        if !(0.0..=1.0).contains(&minimum) {
            return Err(Error::BadRequest("Invalid semantic similarity".into()));
        }
        if ids.is_empty() {
            return Ok(());
        }
        let units = s.qualify("memory_units");
        let links = s.qualify("memory_links");
        let semantic_query =
            crate::retain::semantic_query(&units, crate::retain::SemanticSeeds::Committed, 50);
        let semantic = format!(
            "INSERT INTO {links}(bank_id,from_unit_id,to_unit_id,link_type,weight)
            SELECT $1,n.source,n.destination,'semantic',greatest(0.0,least(1.0,n.weight))
            FROM ({semantic_query}) n(source,destination,weight) ON CONFLICT DO NOTHING"
        );
        let temporal_query = crate::retain::committed_temporal_query(&units);
        let temporal = format!(
            "WITH edges(source,destination,weight) AS ({temporal_query})
            INSERT INTO {links}(bank_id,from_unit_id,to_unit_id,link_type,weight)
            SELECT $1,source,destination,'temporal',weight FROM edges
            UNION ALL SELECT $1,destination,source,'temporal',weight FROM edges
            ON CONFLICT DO NOTHING"
        );
        for batch in ids.chunks(500) {
            for kind in crate::vectors::FACT_TYPES
                .into_iter()
                .filter(|kind| fact_types.contains(kind))
            {
                sqlx::query(sqlx::AssertSqlSafe(semantic.clone()))
                    .bind(bank)
                    .bind(batch)
                    .bind(kind.as_str())
                    .bind(&[] as &[Uuid])
                    .bind(minimum)
                    .execute(&mut **tx)
                    .await
                    .map_err(db)?;
            }
            sqlx::query(sqlx::AssertSqlSafe(temporal.clone()))
                .bind(bank)
                .bind(batch)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
        }
        Ok(())
    }
    /// Find page IDs owned by another bank, needing a fresh identity in a restore.
    ///
    /// # Errors
    /// Propagates storage errors.
    pub async fn transfer_page_collisions_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        let rows: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {} WHERE bank_id<>$1 AND id=ANY($2)",
            s.qualify("knowledge_pages")
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(&mut **tx)
        .await
        .map_err(db)?;
        Ok(rows.into_iter().collect())
    }

    /// Mark imported observation sources consolidated only when an older archive
    /// carried no source lifecycle stamp.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn mark_transfer_sources_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[Uuid],
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET consolidated_at=clock_timestamp() WHERE bank_id=$1 AND id=ANY($2) AND fact_type IN ('world','experience') AND consolidated_at IS NULL AND consolidation_failed_at IS NULL",s.qualify("memory_units"))))
            .bind(bank).bind(ids).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }
}

async fn write_transfer_batch(
    tx: &mut PgTx,
    table: &str,
    allowed: &[&str],
    mask: u64,
    rows: &[Value],
) -> Result<u64> {
    let columns = allowed
        .iter()
        .enumerate()
        .filter(|(index, _)| mask & (1u64 << index) != 0)
        .map(|(_, name)| crate::quote_ident(name))
        .collect::<Vec<_>>()
        .join(",");
    let count = sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {table} ({columns}) SELECT {columns} FROM jsonb_populate_recordset(NULL::{table},$1) ON CONFLICT DO NOTHING"
    ))).bind(Json(rows)).execute(&mut **tx).await.map_err(db)?.rows_affected();
    Ok(count)
}
