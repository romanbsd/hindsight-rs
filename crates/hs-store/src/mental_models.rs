//! Atomic refresh scheduling, snapshot bounds, grounded staleness, and write guards.
use crate::{
    AuditRecord, ModelMutation, ModelPlan, NewOperation, PgStore, PgTx, Schema, db, from_pg_time,
    tags::TagFilter, to_pg_time, webhooks::WebhookEvent,
};
use hs_core::{
    Error, QueuedAuthorization, RequestContext, Result,
    config::{MentalModelTrigger, RefreshMode},
    types::{FactType, MemoryId, MentalModel, OperationId, TagGroup, TagResolution, TagsMatch},
};
use jiff::Timestamp;
use serde_json::{Value, json};
use sqlx::{PgConnection, Postgres, QueryBuilder, Row, types::Json};
use std::{
    collections::{HashMap, HashSet},
    hash::{DefaultHasher, Hash, Hasher},
};
use uuid::Uuid;

/// Resolve the stored refresh scope exactly as the retrieval tools use it.
/// # Errors
/// Propagates invalid persisted tag groups or match modes.
pub fn mental_model_tag_filter(model: &MentalModel) -> Result<TagFilter> {
    model_tag_filter(
        model.tags.as_deref(),
        &MentalModelTrigger::stored(&model.trigger)?,
    )
}

/// Resolve a pre-decoded trigger and the model's tags into its retrieval filter.
/// # Errors
/// Returns invalid tag predicate errors.
pub fn model_tag_filter(
    tags: Option<&[String]>,
    trigger: &MentalModelTrigger,
) -> Result<TagFilter> {
    let mut scope = TagFilter {
        tags: tags.unwrap_or_default().to_vec(),
        mode: trigger.tags_match.unwrap_or_else(|| {
            if tags.is_none_or(<[String]>::is_empty) {
                TagsMatch::Any
            } else {
                TagsMatch::AllStrict
            }
        }),
        groups: Vec::new(),
    };
    if let Some(groups) = &trigger.tag_groups {
        scope.tags.clear();
        scope.mode = TagsMatch::Any;
        scope.groups.clone_from(groups);
    }
    if let Some(groups) = &trigger.scope_tag_groups
        && !groups.is_empty()
    {
        if !scope.tags.is_empty() || scope.mode == TagsMatch::Exact {
            scope.groups.push(TagGroup::Leaf {
                tags: std::mem::take(&mut scope.tags),
                r#match: scope.mode,
                resolve: TagResolution::Exact,
            });
        }
        scope.mode = TagsMatch::Any;
        scope.groups.extend(groups.iter().cloned());
    }
    scope.validate()?;
    Ok(scope)
}

/// Decode a stored typed trigger option, treating JSON null as unset.
/// # Errors
/// Returns `BadRequest` for malformed persisted settings.
pub fn optional_trigger<T: serde::de::DeserializeOwned>(
    trigger: &Value,
    key: &str,
) -> Result<Option<T>> {
    trigger
        .get(key)
        .filter(|v| !v.is_null())
        .map(|v| {
            serde_json::from_value(v.clone())
                .map_err(|e| Error::BadRequest(format!("Invalid mental model trigger {key}: {e}")))
        })
        .transpose()
}

/// IDs cited by the previous refresh, including legacy engine evidence payloads.
#[must_use]
pub fn mental_model_citations(model: &MentalModel) -> Vec<MemoryId> {
    grounding_citations(
        model
            .reflect_response
            .as_ref()
            .and_then(|response| response.get("based_on")),
    )
}
fn grounding_citations(based: Option<&Value>) -> Vec<MemoryId> {
    let mut seen = HashSet::new();
    let Some(based) = based.and_then(Value::as_object) else {
        return Vec::new();
    };
    based
        .iter()
        .filter(|(kind, _)| {
            matches!(
                kind.as_str(),
                "world" | "experience" | "observation" | "memories"
            )
        })
        .flat_map(|(_, items)| items.as_array().into_iter().flatten())
        .filter_map(|item| {
            item.get("id")
                .and_then(Value::as_str)
                .and_then(|id| Uuid::parse_str(id).ok())
        })
        .filter(|id| seen.insert(*id))
        .collect()
}

/// Immutable refresh inputs used for one consistent cutoff and optimistic guard.
pub struct MentalModelSnapshotQuery<'a> {
    pub model: &'a ModelPlan,
    pub scope: &'a TagFilter,
    pub fact_types: &'a [FactType],
    pub since: Option<Timestamp>,
    pub exclude_pages: Option<&'a [String]>,
    pub observations_enabled: bool,
}

/// The database-bounded inputs for one refresh run.
#[derive(Debug)]
pub struct MentalModelSnapshot {
    pub cutoff: Timestamp,
    pub newest: Option<Timestamp>,
    pub watermark: Option<Timestamp>,
    pub missing_ids: HashSet<MemoryId>,
    pub all_grounding_gone: bool,
    pub pending: i64,
    pub siblings: bool,
}

/// The typed work payload of a live claimed operation, including legacy flags.
#[derive(Debug)]
pub struct RefreshTask {
    pub model_id: String,
    pub mode: Option<RefreshMode>,
    pub automatic: bool,
    pub authorization: Value,
}
/// A claim can replay a previously committed receipt without loading its model.
pub enum ClaimedRefresh {
    Completed(Value),
    Task(RefreshTask),
}
/// Failure persists diagnostic history and a distinct replay key. Success
/// persists the completion checkpoint; these states cannot disagree.
pub enum RefreshCommitOutcome<'a> {
    Success(&'a Value),
    Failure {
        reason: &'a str,
        result: &'a Value,
        terminal: bool,
    },
}
impl<'a> RefreshCommitOutcome<'a> {
    fn parts(&self) -> (&'a Value, Option<&'a str>, &'static str) {
        match *self {
            Self::Success(result) => (result, None, "mental_model_refresh"),
            Self::Failure { reason, result, .. } => {
                (result, Some(reason), "mental_model_refresh_failure")
            }
        }
    }
}

/// Write a planned refresh only if its bank, operation and model are still live.
pub struct MentalModelCommit<'a> {
    pub baseline: &'a ModelPlan,
    pub mutation: ModelMutation,
    pub return_model: bool,
    pub operation: Option<&'a hs_core::types::AsyncOperation>,
    pub history_enabled: bool,
    pub outcome: RefreshCommitOutcome<'a>,
    pub audit: Option<&'a AuditRecord>,
}

// Separate the indexed current-format identity from the legacy NULL-key
// payload lookup so PostgreSQL can use the partial serialization-key index.
pub(crate) fn no_refresh_in_flight(operations: &str) -> String {
    format!(
        "NOT EXISTS(SELECT 1 FROM {operations} o WHERE o.bank_id=m.bank_id AND o.operation_type='refresh_mental_model' AND o.status IN ('pending','processing') AND o.serialization_key='mental_model:' || m.id AND o.task_payload->>'mental_model_id'=m.id) AND NOT EXISTS(SELECT 1 FROM {operations} o WHERE o.bank_id=m.bank_id AND o.operation_type='refresh_mental_model' AND o.status IN ('pending','processing') AND o.serialization_key IS NULL AND o.task_payload->>'mental_model_id'=m.id)"
    )
}

impl PgStore {
    /// Load only the payload or checkpoint of a still-live claimed refresh.
    /// # Errors
    /// Returns `Cancelled` for a stale claim and rejects malformed task payloads.
    pub async fn claimed_refresh(
        &self,
        s: &Schema<'_>,
        operation: &hs_core::types::AsyncOperation,
    ) -> Result<ClaimedRefresh> {
        let mut conn = self.acquire().await?;
        let row=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT CASE WHEN jsonb_typeof(result_metadata)='object' THEN result_metadata->'mental_model_refresh' ELSE result_metadata END AS checkpoint,task_payload FROM {} WHERE bank_id=$1 AND operation_id=$2 AND operation_type='refresh_mental_model' AND status='processing' AND worker_id IS NOT DISTINCT FROM $3 AND claimed_at IS NOT DISTINCT FROM $4",s.qualify("async_operations"))))
            .bind(&operation.bank_id).bind(operation.operation_id).bind(&operation.worker_id).bind(operation.claimed_at.map(to_pg_time).transpose()?).fetch_optional(&mut *conn).await.map_err(db)?.ok_or(Error::Cancelled)?;
        if let Some(checkpoint) = crate::types::optional_json(&row, "checkpoint")? {
            return Ok(ClaimedRefresh::Completed(checkpoint));
        }
        let payload: Value = crate::types::optional_json(&row, "task_payload")?
            .ok_or_else(|| Error::BadRequest("Missing refresh payload".into()))?;
        let model_id = payload
            .get("mental_model_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| Error::BadRequest("Missing mental model ID".into()))?
            .to_owned();
        let mode = optional_trigger(&payload, "_mode")?;
        let automatic = payload
            .get("_automatic")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| {
                payload.get("caller_requested").and_then(Value::as_bool) == Some(false)
            });
        Ok(ClaimedRefresh::Task(RefreshTask {
            model_id,
            mode,
            automatic,
            authorization: payload,
        }))
    }

    /// Queue a refresh for an existing model, validating callers that have not
    /// already checked the target under the bank lock.
    /// # Errors
    /// Rejects missing models and invalid modes; propagates storage failures.
    pub async fn enqueue_mental_model_refresh_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        mode: Option<&str>,
        caller_requested: bool,
    ) -> Result<OperationId> {
        let mode = match mode {
            Some("full") => Some(RefreshMode::Full),
            Some("delta") => Some(RefreshMode::Delta),
            None => None,
            Some(_) => return Err(Error::BadRequest("Invalid refresh mode".into())),
        };
        if Self::mental_model_tags_in(tx, s, bank, id).await?.is_none() {
            return Err(Error::NotFound("Mental model does not exist".into()));
        }
        Self::enqueue_existing_mental_model_refresh_in(tx, s, bank, id, mode, caller_requested)
            .await
    }

    /// Queue one refresh per waiting model, upgrading a pending full request or
    /// releasing automatic deferral when an explicit caller folds into it.
    /// # Errors
    /// The caller must have verified the model under the bank lock. Propagates storage failures.
    pub async fn enqueue_existing_mental_model_refresh_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        mode: Option<RefreshMode>,
        caller_requested: bool,
    ) -> Result<OperationId> {
        Self::enqueue_refresh_with_authorization_in(tx, s, bank, id, mode, caller_requested, None)
            .await
    }

    /// Queue a caller-requested refresh with its durable identity and scope.
    /// # Errors
    /// Propagates authorization serialization and storage failures.
    pub async fn enqueue_authorized_mental_model_refresh_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        mode: Option<RefreshMode>,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        Self::enqueue_refresh_with_authorization_in(tx, s, bank, id, mode, true, Some(ctx)).await
    }

    async fn enqueue_refresh_with_authorization_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        mode: Option<RefreshMode>,
        caller_requested: bool,
        ctx: Option<&RequestContext>,
    ) -> Result<OperationId> {
        let default = RequestContext::default();
        let authorization = QueuedAuthorization::attach(ctx.unwrap_or(&default), json!({}))?;
        let table = s.qualify("async_operations");
        // Tracing metadata identifies the first accepted request, but is not part of its authorization.
        let eligible = "bank_id=$1 AND operation_type='refresh_mental_model' AND task_payload->>'mental_model_id'=$2 AND status IN ('pending','processing') AND (status='pending' OR $3) AND jsonb_build_object('_tenant_id',task_payload->'_tenant_id','_api_key_id',task_payload->'_api_key_id','_tag_scope',coalesce(task_payload->'_tag_scope','[]'::jsonb),'_write_tag_scope',task_payload->'_write_tag_scope')=($4::jsonb - ARRAY['_traceparent','_trace_bank_identity'])";
        let row=sqlx::query(sqlx::AssertSqlSafe(format!("WITH candidates AS (SELECT operation_id FROM {table} WHERE {eligible} AND serialization_key='mental_model:' || $2 UNION ALL SELECT operation_id FROM {table} WHERE {eligible} AND serialization_key IS NULL) SELECT operation_id,status,task_payload,next_retry_at IS NOT NULL AS parked FROM {table} WHERE {eligible} AND operation_id IN (SELECT operation_id FROM candidates) ORDER BY (status='pending') DESC,created_at,operation_id LIMIT 1 FOR UPDATE")))
            .bind(bank).bind(id).bind(!caller_requested).bind(Json(&authorization)).fetch_optional(&mut **tx).await.map_err(db)?;
        if let Some(row) = row {
            let operation: OperationId = row.try_get("operation_id").map_err(db)?;
            let status: String = row.try_get("status").map_err(db)?;
            if status == "pending" {
                let mut payload: Value = row.try_get("task_payload").map_err(db)?;
                let old = payload.clone();
                if mode == Some(RefreshMode::Full)
                    || mode == Some(RefreshMode::Delta) && payload.get("_mode").is_none()
                {
                    payload["_mode"] = json!(mode);
                }
                if caller_requested {
                    payload["caller_requested"] = json!(true);
                    if let Some(obj) = payload.as_object_mut() {
                        obj.remove("_automatic");
                    }
                }
                let parked: bool = row.try_get("parked").map_err(db)?;
                if old != payload || caller_requested && parked {
                    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET task_payload=$3,next_retry_at=CASE WHEN $4 THEN NULL ELSE next_retry_at END,updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2 AND status='pending'")))
                        .bind(bank).bind(operation).bind(Json(payload)).bind(caller_requested).execute(&mut **tx).await.map_err(db)?;
                }
            }
            return Ok(operation);
        }
        let mut operation = new_model_refresh(bank, id, mode, caller_requested);
        if let Some(ctx) = ctx {
            operation.payload = QueuedAuthorization::attach(ctx, operation.payload)?;
        }
        Self::insert_operations_in(tx, s, bank, std::slice::from_ref(&operation)).await?;
        Ok(operation.id)
    }

    pub(crate) async fn due_consolidation_models_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        tags: &[String],
    ) -> Result<Vec<NewOperation>> {
        let candidates = automatic_candidates(tx, s, bank).await?;
        let retracted = retracted_models(tx, s, bank, &candidates).await?;
        let mut scopes = Vec::new();
        for model in &candidates {
            if retracted.contains(model.id.as_str()) {
                continue;
            }
            let trigger = MentalModelTrigger::stored(&model.trigger)?;
            let scope = stale_filter(model.tags.as_deref(), &trigger)?;
            let related =
                scope.matches(Some(tags)) || scope.tags.iter().any(|tag| tags.contains(tag));
            if related || !scope.groups.is_empty() {
                scopes.push((
                    model,
                    scope,
                    trigger.fact_types.unwrap_or_else(all_fact_types),
                ));
            }
        }
        let changed = changed_models(tx, s, bank, scopes).await?;
        Ok(candidates
            .iter()
            .filter(|m| retracted.contains(m.id.as_str()) || changed.contains(m.id.as_str()))
            .map(|m| new_model_refresh(bank, &m.id, None, false))
            .collect())
    }

    /// After an explicit curation deletion, queue affected automatic models.
    /// Called after the curation commit so scheduling failures cannot roll it back.
    /// # Errors
    /// Propagates storage failures; callers may log and retry reconciliation.
    pub async fn queue_retracted_mental_models(&self, s: &Schema<'_>, bank: &str) -> Result<usize> {
        self.queue_retracted_mental_models_configured(s, bank, None)
            .await
    }

    /// Schedule retractions using the caller's resolved observations setting, if available.
    /// # Errors
    /// Propagates storage failures; the caller may retry after its committed curation.
    pub async fn queue_retracted_mental_models_configured(
        &self,
        s: &Schema<'_>,
        bank: &str,
        enable_observations: Option<bool>,
    ) -> Result<usize> {
        self.with_bank_commit(s, bank, async |tx| {
            let enable_observations = if let Some(enabled) = enable_observations {
                enabled
            } else {
                let config = crate::banks::config_row(tx, s, bank, false).await?.unwrap_or_default();
                config.get("enable_observations")
                    .or_else(|| config.iter().find(|(key, _)| hs_core::config::normalize_config_key(key) == "enable_observations").map(|(_, value)| value))
                    .and_then(Value::as_bool).unwrap_or(self.enable_observations)
            };
            // Consolidation's completion checks retracted grounding even in tag
            // scopes unrelated to the pending facts. A bank without observations
            // never reaches that hook, so it must schedule the deletion itself.
            if enable_observations && Self::has_consolidation_backlog_in(tx, s, bank, &TagFilter::default()).await? {
                return Ok(0);
            }
            let candidates:Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT m.id FROM {} m WHERE m.bank_id=$1 AND (m.trigger->>'refresh_after_consolidation'='true' OR coalesce(m.trigger->>'refresh_cron','')<>'' OR coalesce(m.trigger->>'full_refresh_cron','')<>'') AND (m.last_refresh_failed_at IS NULL OR m.last_refresh_failed_at<=m.last_refreshed_at) AND {} ORDER BY m.id",s.qualify("mental_models"),no_refresh_in_flight(&s.qualify("async_operations")))))
                .bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
            let ids=candidates.iter().map(String::as_str).collect::<Vec<_>>();
            let retracted=retracted_model_ids(tx,s,bank,&ids).await?;
            let pending:Vec<_>=candidates.iter().filter(|id|retracted.contains(*id)).map(|id|new_model_refresh(bank,id,None,false)).collect();
            Self::insert_operations_in(tx, s, bank, &pending).await?;
            Ok(pending.len())
        })
        .await
    }

    /// Re-read a bounded batch of scheduled models under the bank lock. In-flight
    /// refreshes and failed models have already been excluded.
    /// # Errors
    /// Propagates invalid stored triggers and database failures.
    pub async fn cron_refresh_candidates_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<Vec<CronRefreshCandidate>> {
        let models = s.qualify("mental_models");
        let operations = s.qualify("async_operations");
        let available = no_refresh_in_flight(&operations);
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!("SELECT {FRESHNESS_FIELDS},m.last_full_refreshed_at FROM {models} m WHERE m.bank_id=$1 AND m.id=ANY($2) AND (m.last_refresh_failed_at IS NULL OR m.last_refresh_failed_at<=m.last_refreshed_at) AND {available} ORDER BY m.id")))
            .bind(bank).bind(ids).fetch_all(&mut **tx).await.map_err(db)?;
        rows.iter()
            .map(|row| {
                let freshness = decode_freshness(row)?;
                let trigger = MentalModelTrigger::stored(&freshness.trigger)?;
                Ok(CronRefreshCandidate {
                    freshness,
                    trigger,
                    last_full_refreshed_at: crate::types::optional_moment(
                        row,
                        "last_full_refreshed_at",
                    )?,
                })
            })
            .collect()
    }

    /// Batch the scoped freshness checks for regular (non-full) scheduled models.
    /// # Errors
    /// Propagates scope and database errors.
    pub async fn stale_cron_candidates_in<'a>(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        candidates: &[&'a CronRefreshCandidate],
    ) -> Result<HashSet<&'a str>> {
        let scopes = candidates
            .iter()
            .map(|model| {
                let scope = stale_filter(model.freshness.tags.as_deref(), &model.trigger)?;
                Ok((
                    &model.freshness,
                    scope,
                    model
                        .trigger
                        .fact_types
                        .clone()
                        .unwrap_or_else(all_fact_types),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut changed = changed_models(tx, s, bank, scopes).await?;
        let retracted = retracted_models(
            tx,
            s,
            bank,
            candidates
                .iter()
                .map(|m| &m.freshness)
                .filter(|m| !changed.contains(m.id.as_str())),
        )
        .await?;
        changed.extend(retracted);
        Ok(changed)
    }

    /// Insert already-authorized automatic refreshes and park deferred jobs before
    /// the transaction-bound worker notification becomes visible.
    /// # Errors
    /// Propagates storage and timestamp conversion failures.
    pub async fn enqueue_cron_batch_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        requests: &[(&str, Option<RefreshMode>, Option<Timestamp>)],
    ) -> Result<usize> {
        let operations = requests
            .iter()
            .map(|(id, mode, _)| new_model_refresh(bank, id, *mode, false))
            .collect::<Vec<_>>();
        Self::insert_operations_in(tx, s, bank, &operations).await?;
        let parked = operations
            .iter()
            .zip(requests)
            .filter_map(|(operation, (_, _, at))| at.map(|at| (operation.id, at)))
            .collect::<Vec<_>>();
        if !parked.is_empty() {
            let ids = parked.iter().map(|(id, _)| *id).collect::<Vec<_>>();
            let times = parked
                .iter()
                .map(|(_, at)| to_pg_time(*at))
                .collect::<Result<Vec<_>>>()?;
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} o SET next_retry_at=p.at,updated_at=clock_timestamp() FROM unnest($2::uuid[],$3::timestamptz[]) p(id,at) WHERE o.bank_id=$1 AND o.operation_id=p.id",s.qualify("async_operations")))).bind(bank).bind(ids).bind(times).execute(&mut **tx).await.map_err(db)?;
        }
        Ok(operations.len())
    }

    /// Read the newest in-scope fact and retracted grounding at a conservative
    /// database-time boundary while holding the bank lock briefly.
    /// # Errors
    /// Rejects a changed model or missing bank and propagates database errors.
    pub async fn mental_model_snapshot(
        &self,
        s: &Schema<'_>,
        query: MentalModelSnapshotQuery<'_>,
    ) -> Result<MentalModelSnapshot> {
        let MentalModelSnapshotQuery {
            model,
            scope,
            fact_types,
            since,
            exclude_pages,
            observations_enabled,
        } = query;
        self.with_bank_commit(s,&model.bank_id,async |tx| {
            let bank=&model.bank_id;
            if !Self::validate_model_bank_in(tx,s,model).await? {return Err(Error::NotFound("Bank does not exist".into()))}
            if !Self::validate_model_revision_in(tx,s,model).await? {return Err(Error::Replan)}
            // Inserts use transaction-start timestamps. A writer waiting for the bank
            // lock can begin before this read; bounding the window below open
            // transactions also keeps such writes out until the next refresh.
            // D-087: autovacuum cannot insert application memories; it may run
            // across multiple schemas for much longer than a retain.
            let cutoff:time::OffsetDateTime=sqlx::query_scalar("SELECT LEAST(clock_timestamp(),(SELECT min(xact_start) FROM pg_stat_activity WHERE datname=current_database() AND xact_start IS NOT NULL AND pid<>pg_backend_pid() AND backend_type<>'autovacuum worker'))")
                .fetch_one(&mut **tx).await.map_err(db)?;
            let cutoff=from_pg_time(cutoff)?;
            let cited=&model.citation_ids;
            let missing_ids=missing_citations(tx,s,bank,cited).await?;
            let pending=if missing_ids.is_empty(){0}else{sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {} m WHERE m.bank_id=$1{}",s.qualify("memory_units"),crate::consolidation::PENDING_CONSOLIDATION))).bind(bank).fetch_one(&mut **tx).await.map_err(db)?};
            let all_grounding_gone=!cited.is_empty() && missing_ids.len()==cited.len() && (!observations_enabled || pending==0);
            let since=if all_grounding_gone{None}else{since};
            let newest=newest_memory(tx,s,bank,scope,fact_types,since,Some(cutoff)).await?;
            let watermark=newest.map(|newest|model.last_memory_seen_at.map_or(newest,|old|old.max(newest)));
            let siblings=if newest.is_none()&& (model.content.trim().is_empty()||model.content.trim()=="Generating content..."||model.last_memory_seen_at.is_none()) {
                if let Some(exclude)=exclude_pages {
                    let mut query=QueryBuilder::new(format!("SELECT EXISTS(SELECT 1 FROM {} m WHERE m.bank_id=",s.qualify("mental_models")));
                    query.push_bind(bank).push(" AND NOT m.id=ANY(").push_bind(exclude).push(") AND length(trim(m.content))>0 AND m.content NOT LIKE 'Generating content...%'");
                    scope.push_sql(&mut query,"m.tags")?;query.push(")");query.build_query_scalar().fetch_one(&mut **tx).await.map_err(db)?
                } else {false}
            }else{false};
            Ok(MentalModelSnapshot{cutoff,newest,watermark,missing_ids,all_grounding_gone,pending,siblings})
        }).await
    }

    /// Check scoped memory freshness and whether stored grounding was removed.
    /// # Errors
    /// Propagates invalid scope settings or database errors.
    pub async fn mental_model_is_stale(&self, s: &Schema<'_>, model: &MentalModel) -> Result<bool> {
        let mut conn = self.acquire().await?;
        Self::mental_model_is_stale_in(&mut conn, s, model).await
    }
    /// Check staleness using the caller's connection or transaction.
    /// # Errors
    /// Propagates invalid scope settings or database errors.
    pub async fn mental_model_is_stale_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        model: &MentalModel,
    ) -> Result<bool> {
        let trigger = MentalModelTrigger::stored(&model.trigger)?;
        Self::mental_model_is_stale_for_trigger_in(conn, s, model, &trigger).await
    }

    /// Check a model using trigger options already decoded by its scheduler.
    /// # Errors
    /// Propagates invalid scope settings and database errors.
    pub async fn mental_model_is_stale_for_trigger_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        model: &MentalModel,
        trigger: &MentalModelTrigger,
    ) -> Result<bool> {
        let scope = stale_filter(model.tags.as_deref(), trigger)?;
        let types = trigger.fact_types.as_deref().unwrap_or(&[
            FactType::World,
            FactType::Experience,
            FactType::Observation,
        ]);
        if newest_memory(
            conn,
            s,
            &model.bank_id,
            &scope,
            types,
            Some(model.last_memory_seen_at.unwrap_or(model.last_refreshed_at)),
            None,
        )
        .await?
        .is_some()
        {
            return Ok(true);
        }
        let ids = mental_model_citations(model);
        Ok(!missing_citations(conn, s, &model.bank_id, &ids)
            .await?
            .is_empty())
    }

    /// Atomically persist history, document, watermarks, completion metadata,
    /// subscribed webhook deliveries and optional audit data.
    /// # Errors
    /// Returns `Replan` for stale input or `Cancelled` for a retired operation.
    pub async fn commit_mental_model_refresh(
        &self,
        s: &Schema<'_>,
        commit: MentalModelCommit<'_>,
    ) -> Result<Option<MentalModel>> {
        let bank = &commit.baseline.bank_id;
        let id = &commit.baseline.id;
        let (outcome, failure, key) = commit.outcome.parts();
        let notify = !matches!(
            commit.outcome,
            RefreshCommitOutcome::Failure {
                terminal: false,
                ..
            }
        );
        self.with_bank_commit(s,bank,async |tx| {
            if !Self::validate_model_bank_in(tx,s,commit.baseline).await?{return Err(Error::Replan)}
            let operations=s.qualify("async_operations");
            if let Some(operation)=commit.operation{
                let live:Option<OperationId>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT operation_id FROM {operations} WHERE operation_id=$1 AND bank_id=$2 AND operation_type='refresh_mental_model' AND status='processing' AND task_payload->>'mental_model_id'=$3 AND worker_id IS NOT DISTINCT FROM $4 AND claimed_at IS NOT DISTINCT FROM $5 FOR UPDATE")))
                    .bind(operation.operation_id).bind(bank).bind(id).bind(&operation.worker_id).bind(operation.claimed_at.map(to_pg_time).transpose()?).fetch_optional(&mut **tx).await.map_err(db)?;
                if live.is_none(){return Err(Error::Cancelled)}
            }
            if !Self::validate_model_revision_in(tx,s,commit.baseline).await?{return Err(Error::Replan)}
            let updated=Self::mutate_mental_model_in(tx,s,commit.baseline,commit.mutation,commit.history_enabled,commit.return_model).await?;
            if let Some(failure)=failure && commit.history_enabled{
                    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {} (mental_model_id,bank_id,content) VALUES ($1,$2,$3)",s.qualify("mental_model_history"))))
                        .bind(id).bind(bank).bind(Json(json!({"kind":"refresh_failed","failure_reason":failure,"outcome":outcome.get("outcome"),"error_message":outcome.get("error_message")}))).execute(&mut **tx).await.map_err(db)?;
            }
            if let Some(operation)=commit.operation{
                sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {operations} SET result_metadata=jsonb_set(result_metadata,ARRAY[$3::text],$4::jsonb),updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2")))
                    .bind(bank).bind(operation.operation_id).bind(key).bind(Json(outcome)).execute(&mut **tx).await.map_err(db)?;
            }
            // D-087: queuing the logical event and document write together makes
            // successful worker replay idempotent. The delivery task keeps its own ID.
            if notify {
                let data=json!({"mental_model_id":id,"name":commit.baseline.name,"outcome":outcome.get("outcome"),"failure_reason":failure,"error_message":outcome.get("error_message")});
                let mut tasks=self.webhook_delivery_tasks_in(tx,s,bank,&[WebhookEvent::new("mental_model.refreshed",&data)],commit.operation.map(|op|op.operation_id)).await?.pop().unwrap_or_default();
                for task in &mut tasks {
                    task.payload["status"]=json!(if failure.is_some(){"failed"}else{"completed"});
                }
                Self::insert_operations_in(tx,s,bank,&tasks).await?;
            }
            if let Some(audit)=commit.audit{Self::insert_audit_in(tx,s,audit).await?;}
            Ok(updated)
        }).await
    }
}

fn new_model_refresh(
    bank: &str,
    id: &str,
    mode: Option<RefreshMode>,
    caller_requested: bool,
) -> NewOperation {
    let operation = Uuid::new_v4();
    let mut payload = json!({"type":"refresh_mental_model","bank_id":bank,"mental_model_id":id,"operation_id":operation,"caller_requested":caller_requested});
    if !caller_requested {
        payload["_automatic"] = json!(true);
    }
    if let Some(mode) = mode {
        payload["_mode"] = json!(mode);
    }
    NewOperation {
        id: operation,
        operation_type: "refresh_mental_model".into(),
        payload,
        serialization_key: Some(format!("mental_model:{id}")),
    }
}

/// Only the data needed for a freshness decision. Evidence text, vectors and
/// stored documents never cross the database boundary for this check.
#[derive(Debug)]
pub(crate) struct FreshnessRow {
    id: String,
    tags: Option<Vec<String>>,
    trigger: Value,
    seen: Timestamp,
    last_refreshed_at: Timestamp,
}

/// The narrow locked input for cron decisions and batched freshness checks.
pub struct CronRefreshCandidate {
    freshness: FreshnessRow,
    pub trigger: MentalModelTrigger,
    pub last_full_refreshed_at: Option<Timestamp>,
}
impl CronRefreshCandidate {
    #[must_use]
    pub fn id(&self) -> &str {
        &self.freshness.id
    }
    #[must_use]
    pub fn last_refreshed_at(&self) -> Timestamp {
        self.freshness.last_refreshed_at
    }
}

const FRESHNESS_FIELDS: &str = "m.id,m.tags,CASE WHEN jsonb_typeof(m.trigger->'response_schema')='object' THEN m.trigger-'response_schema' ELSE m.trigger END AS trigger,COALESCE(m.last_memory_seen_at,m.last_refreshed_at) AS seen,m.last_refreshed_at";

fn decode_freshness(row: &sqlx::postgres::PgRow) -> Result<FreshnessRow> {
    Ok(FreshnessRow {
        id: row.try_get("id").map_err(db)?,
        tags: row.try_get("tags").map_err(db)?,
        trigger: row.try_get("trigger").map_err(db)?,
        seen: from_pg_time(row.try_get("seen").map_err(db)?)?,
        last_refreshed_at: from_pg_time(row.try_get("last_refreshed_at").map_err(db)?)?,
    })
}

async fn automatic_candidates(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
) -> Result<Vec<FreshnessRow>> {
    sqlx::query(sqlx::AssertSqlSafe(format!("SELECT {FRESHNESS_FIELDS} FROM {} m WHERE m.bank_id=$1 AND m.trigger->>'refresh_after_consolidation'='true' AND (m.last_refresh_failed_at IS NULL OR m.last_refresh_failed_at<=m.last_refreshed_at) AND {} ORDER BY m.id",s.qualify("mental_models"),no_refresh_in_flight(&s.qualify("async_operations")))))
        .bind(bank).fetch_all(conn).await.map_err(db)?.iter().map(decode_freshness).collect()
}

async fn retracted_models<'a>(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    models: impl IntoIterator<Item = &'a FreshnessRow>,
) -> Result<HashSet<&'a str>> {
    let models: Vec<_> = models.into_iter().map(|model| model.id.as_str()).collect();
    let missing = retracted_model_ids(conn, s, bank, &models).await?;
    Ok(models
        .into_iter()
        .filter(|id| missing.contains(*id))
        .collect())
}

async fn retracted_model_ids(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    models: &[&str],
) -> Result<HashSet<String>> {
    let mut citations = Vec::new();
    for chunk in models.chunks(8192) {
        citations.extend(sqlx::query_as::<_,(String,Vec<MemoryId>)>(sqlx::AssertSqlSafe(format!("SELECT id,hs_citation_ids FROM {} WHERE bank_id=$1 AND id=ANY($2) AND cardinality(hs_citation_ids)>0",s.qualify("mental_models"))))
            .bind(bank).bind(chunk).fetch_all(&mut *conn).await.map_err(db)?);
    }
    let ids: HashSet<_> = citations
        .iter()
        .flat_map(|(_, ids)| ids.iter().copied())
        .collect();
    let ids: Vec<_> = ids.into_iter().collect();
    let mut missing = HashSet::new();
    for chunk in ids.chunks(8192) {
        missing.extend(missing_citations(conn, s, bank, chunk).await?);
    }
    Ok(citations
        .into_iter()
        .filter(|(_, ids)| ids.iter().any(|id| missing.contains(id)))
        .map(|(id, _)| id)
        .collect())
}

// Compare a relational reconciliation that performs citation deduplication and
// the complete missing-memory join in PostgreSQL.
#[cfg(test)]
async fn retracted_model_ids_setwise(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    models: &[&str],
) -> Result<HashSet<String>> {
    let mut retracted = HashSet::new();
    let table = s.qualify("mental_models");
    let facts = s.qualify("memory_units");
    for chunk in models.chunks(8192) {
        let matches: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH cited AS MATERIALIZED (SELECT id AS model_id,unnest(hs_citation_ids) AS memory_id FROM {table} WHERE bank_id=$1 AND id=ANY($2) AND cardinality(hs_citation_ids)>0), distinct_ids AS (SELECT DISTINCT memory_id FROM cited), missing AS (SELECT d.memory_id FROM distinct_ids d WHERE NOT EXISTS (SELECT 1 FROM {facts} f WHERE f.bank_id=$1 AND f.id=d.memory_id)) SELECT DISTINCT c.model_id FROM cited c JOIN missing m USING(memory_id)")))
            .bind(bank).bind(chunk).fetch_all(&mut *conn).await.map_err(db)?;
        retracted.extend(matches);
    }
    Ok(retracted)
}

// Leaf tag order and compound AND/OR order do not change either SQL or Rust
// freshness predicates. Hash ordering is only a canonical grouping aid: key
// equality still compares every tag, match mode and nested predicate.
fn canonicalize_scope(scope: &mut TagFilter) {
    fn sort_groups(groups: &mut Vec<TagGroup>) {
        for group in groups.iter_mut() {
            sort_groups_one(group);
        }
        groups.sort_by_cached_key(|group| {
            let mut hash = DefaultHasher::new();
            group.hash(&mut hash);
            hash.finish()
        });
        groups.dedup();
    }
    fn sort_groups_one(group: &mut TagGroup) {
        match group {
            TagGroup::Leaf { tags, .. } => {
                tags.sort_unstable();
                tags.dedup();
            }
            TagGroup::And { and } => sort_groups(and),
            TagGroup::Or { or } => sort_groups(or),
            TagGroup::Not { not } => sort_groups_one(not),
        }
    }
    scope.tags.sort_unstable();
    scope.tags.dedup();
    sort_groups(&mut scope.groups);
}

// One newest scoped fact is enough to decide freshness for every model in the
// same scope; batch distinct scopes in bounded UNION ALL queries.
async fn changed_models<'a>(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    scopes: Vec<(&'a FreshnessRow, TagFilter, Vec<FactType>)>,
) -> Result<HashSet<&'a str>> {
    let scopes = scopes
        .into_iter()
        .map(|(model, mut scope, types)| {
            canonicalize_scope(&mut scope);
            (model, scope, types)
        })
        .collect();
    query_changed_groups(conn, s, bank, group_scopes(scopes)).await
}

type FreshnessScope<'a> = (&'a FreshnessRow, TagFilter, Vec<FactType>);
type FreshnessGroups<'a> = HashMap<(TagFilter, Vec<FactType>), Vec<&'a FreshnessRow>>;
fn group_scopes(scopes: Vec<FreshnessScope<'_>>) -> FreshnessGroups<'_> {
    let mut grouped = HashMap::new();
    for (model, scope, mut types) in scopes {
        types.sort_unstable_by_key(|kind| kind.as_str());
        types.dedup();
        if !types.is_empty() {
            grouped
                .entry((scope, types))
                .or_insert_with(Vec::new)
                .push(model);
        }
    }
    grouped
}
async fn query_changed_groups<'a>(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    grouped: FreshnessGroups<'a>,
) -> Result<HashSet<&'a str>> {
    const SCOPE_BATCH: usize = 60_000 / (2 * crate::tags::MAX_TAG_FILTER_NODES + 6);
    let groups: Vec<_> = grouped.into_iter().collect();
    let mut changed = HashSet::new();
    for chunk in groups.chunks(SCOPE_BATCH) {
        let mut sql = QueryBuilder::new("");
        for (index, ((scope, types), models)) in chunk.iter().enumerate() {
            if index > 0 {
                sql.push(" UNION ALL ");
            }
            sql.push("SELECT ")
                .push_bind(i32::try_from(index).map_err(anyhow::Error::from)?)
                .push("::int AS group_index,(");
            let since = models.iter().map(|m| m.seen).min();
            push_newest(&mut sql, s, bank, scope, types, since, None)?;
            sql.push(") AS newest");
        }
        let rows: Vec<(i32, Option<time::OffsetDateTime>)> = sql
            .build_query_as()
            .fetch_all(&mut *conn)
            .await
            .map_err(db)?;
        for (index, newest) in rows {
            if let Some(newest) = newest {
                let newest = from_pg_time(newest)?;
                let (_, models) = chunk
                    .get(usize::try_from(index).map_err(anyhow::Error::from)?)
                    .ok_or_else(|| anyhow::anyhow!("Invalid freshness scope index"))?;
                changed.extend(
                    models
                        .iter()
                        .filter(|model| newest > model.seen)
                        .map(|model| model.id.as_str()),
                );
            }
        }
    }
    Ok(changed)
}

pub(crate) async fn reflect_freshness_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[&str],
    tags: &TagFilter,
) -> Result<HashMap<String, (Timestamp, bool)>> {
    let mut sql = QueryBuilder::new(format!(
        "SELECT {FRESHNESS_FIELDS} FROM {} m WHERE m.bank_id=",
        s.qualify("mental_models")
    ));
    sql.push_bind(bank)
        .push(" AND m.id=ANY(")
        .push_bind(ids)
        .push(")");
    tags.push_sql(&mut sql, "m.tags")?;
    let models = sql
        .build()
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?
        .iter()
        .map(decode_freshness)
        .collect::<Result<Vec<_>>>()?;
    let scopes = models
        .iter()
        .map(|m| {
            let trigger = MentalModelTrigger::stored(&m.trigger)?;
            let scope = stale_filter(m.tags.as_deref(), &trigger)?;
            Ok((m, scope, trigger.fact_types.unwrap_or_else(all_fact_types)))
        })
        .collect::<Result<Vec<_>>>()?;
    let changed = changed_models(conn, s, bank, scopes).await?;
    let retracted = retracted_models(
        conn,
        s,
        bank,
        models.iter().filter(|m| !changed.contains(m.id.as_str())),
    )
    .await?;
    Ok(models
        .iter()
        .map(|m| {
            (
                m.id.clone(),
                (
                    m.last_refreshed_at,
                    changed.contains(m.id.as_str()) || retracted.contains(m.id.as_str()),
                ),
            )
        })
        .collect())
}

// Untagged facts may be read by a permissive refresh, but an untagged write
// does not make a tag-scoped page stale (the reference's index-only predicate).
fn stale_filter(tags: Option<&[String]>, trigger: &MentalModelTrigger) -> Result<TagFilter> {
    fn strict(mode: &mut TagsMatch) {
        *mode = match *mode {
            TagsMatch::Any => TagsMatch::AnyStrict,
            TagsMatch::All => TagsMatch::AllStrict,
            other => other,
        };
    }
    fn group(value: &mut TagGroup) {
        match value {
            TagGroup::Leaf { tags, r#match, .. } => {
                if !tags.is_empty() {
                    strict(r#match);
                }
            }
            TagGroup::And { and } => and.iter_mut().for_each(group),
            TagGroup::Or { or } => or.iter_mut().for_each(group),
            TagGroup::Not { not } => group(not),
        }
    }
    let mut filter = model_tag_filter(tags, trigger)?;
    if !filter.tags.is_empty() {
        strict(&mut filter.mode);
    }
    filter.groups.iter_mut().for_each(group);
    Ok(filter)
}

fn all_fact_types() -> Vec<FactType> {
    vec![FactType::World, FactType::Experience, FactType::Observation]
}

async fn newest_memory(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    scope: &TagFilter,
    fact_types: &[FactType],
    since: Option<Timestamp>,
    cutoff: Option<Timestamp>,
) -> Result<Option<Timestamp>> {
    if fact_types.is_empty() {
        return Ok(None);
    }
    let mut query = QueryBuilder::new("");
    push_newest(&mut query, s, bank, scope, fact_types, since, cutoff)?;
    let result: Option<time::OffsetDateTime> = query
        .build_query_scalar()
        .fetch_optional(conn)
        .await
        .map_err(db)?;
    result.map(from_pg_time).transpose()
}

fn push_newest<'a>(
    query: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    bank: &'a str,
    scope: &'a TagFilter,
    fact_types: &[FactType],
    since: Option<Timestamp>,
    cutoff: Option<Timestamp>,
) -> Result<()> {
    query
        .push(format!(
            "SELECT m.updated_at FROM {} m WHERE m.bank_id=",
            s.qualify("memory_units")
        ))
        .push_bind(bank)
        .push(" AND m.fact_type=ANY(")
        .push_bind(
            fact_types
                .iter()
                .map(|kind| kind.as_str())
                .collect::<Vec<_>>(),
        )
        .push("::text[])");
    scope.push_sql(query, "m.tags")?;
    if let Some(since) = since {
        query
            .push(" AND m.updated_at>")
            .push_bind(to_pg_time(since)?);
    }
    if let Some(cutoff) = cutoff {
        query
            .push(" AND m.updated_at<")
            .push_bind(to_pg_time(cutoff)?);
    }
    query.push(" ORDER BY m.updated_at DESC LIMIT 1");
    Ok(())
}

async fn missing_citations(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
) -> Result<HashSet<MemoryId>> {
    if ids.is_empty() {
        return Ok(HashSet::new());
    }
    let ids: Vec<MemoryId> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT cited.id FROM unnest($2::uuid[]) AS cited(id) WHERE NOT EXISTS (SELECT 1 FROM {} m WHERE m.bank_id=$1 AND m.id=cited.id)",
        s.qualify("memory_units")
    )))
    .bind(bank)
    .bind(ids)
    .fetch_all(conn)
    .await
    .map_err(db)?;
    Ok(ids.into_iter().collect())
}

#[cfg(test)]
mod scope_benchmarks {
    use super::*;
    use sqlx::Connection;
    #[test]
    fn canonical_freshness_scopes_preserve_predicate() {
        let original = TagFilter {
            tags: vec!["beta".into(), "alpha".into(), "alpha".into()],
            mode: TagsMatch::AllStrict,
            groups: vec![TagGroup::Or {
                or: vec![
                    TagGroup::Leaf {
                        tags: vec!["z".into(), "y".into()],
                        r#match: TagsMatch::AnyStrict,
                        resolve: TagResolution::Exact,
                    },
                    TagGroup::Leaf {
                        tags: vec!["alpha".into()],
                        r#match: TagsMatch::AnyStrict,
                        resolve: TagResolution::Exact,
                    },
                ],
            }],
        };
        let mut normalized = original.clone();
        canonicalize_scope(&mut normalized);
        for tags in [
            vec![],
            vec!["alpha".into()],
            vec!["alpha".into(), "beta".into()],
            vec!["alpha".into(), "beta".into(), "z".into()],
        ] {
            assert_eq!(
                original.matches(Some(&tags)),
                normalized.matches(Some(&tags))
            );
        }
        let mut permutation = original.clone();
        permutation.tags.reverse();
        if let TagGroup::Or { or } = &mut permutation.groups[0] {
            or.reverse();
        }
        canonicalize_scope(&mut permutation);
        assert_eq!(normalized, permutation);
    }
    #[tokio::test]
    #[ignore = "paired PostgreSQL 18 release-mode citation reconciliation benchmark"]
    async fn benchmark_setwise_reconciliation() {
        let url = std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap();
        let mut conn = PgConnection::connect(&url).await.unwrap();
        let name = format!("hs_cite_bench_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        let table = schema.qualify("mental_models");
        let facts = schema.qualify("memory_units");
        let mut tx = conn.begin().await.unwrap();
        sqlx::raw_sql(sqlx::AssertSqlSafe(format!("CREATE SCHEMA \"{name}\"; CREATE TABLE {facts}(bank_id text,id uuid,PRIMARY KEY(bank_id,id)); INSERT INTO {facts} SELECT 'bank',md5(i::text)::uuid FROM generate_series(1,20000) i; CREATE TABLE {table}(bank_id text,id text,hs_citation_ids uuid[],PRIMARY KEY(bank_id,id)); INSERT INTO {table} SELECT 'bank',i::text,array_agg(md5(j::text)::uuid) FROM generate_series(1,1500) i CROSS JOIN LATERAL (SELECT (i*37+k)%20000+1 j FROM generate_series(1,40) k UNION ALL SELECT 20001 WHERE i%60=0 UNION ALL SELECT 20002 WHERE i%73=0) items GROUP BY i; ANALYZE {table}; ANALYZE {facts}" ))).execute(&mut *tx).await.unwrap();
        let ids = (1..=1500).map(|i| i.to_string()).collect::<Vec<_>>();
        let ids = ids.iter().map(String::as_str).collect::<Vec<_>>();
        for slice in [&ids[..75], &ids[..]] {
            for _ in 0..3 {
                let start = std::time::Instant::now();
                let old = retracted_model_ids(&mut tx, &schema, "bank", slice)
                    .await
                    .unwrap();
                let previous = start.elapsed();
                let start = std::time::Instant::now();
                let candidate = retracted_model_ids_setwise(&mut tx, &schema, "bank", slice)
                    .await
                    .unwrap();
                let elapsed = start.elapsed();
                assert_eq!(old, candidate);
                assert_eq!(old.len(), if slice.len() == 1500 { 45 } else { 2 });
                eprintln!(
                    "{} model citation reconciliation, {} retracted: {previous:?} vs {elapsed:?}",
                    slice.len(),
                    old.len()
                );
            }
        }
        tx.rollback().await.unwrap();
    }

    #[tokio::test]
    #[ignore = "paired PostgreSQL 18 release-mode scope grouping benchmark"]
    async fn benchmark_canonical_freshness_scopes() {
        let url = std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap();
        let mut conn = PgConnection::connect(&url).await.unwrap();
        let name = format!("hs_scope_bench_{}", Uuid::new_v4().simple());
        let s = Schema::new(&name).unwrap();
        let table = s.qualify("memory_units");
        let mut tx = conn.begin().await.unwrap();
        sqlx::raw_sql(sqlx::AssertSqlSafe(format!("CREATE SCHEMA \"{name}\"; CREATE TABLE {table}(bank_id text,fact_type text,updated_at timestamptz,tags varchar[]); INSERT INTO {table} SELECT 'bank','world',TIMESTAMPTZ '2026-01-01',ARRAY['a','b','c','d','e','f']::varchar[] FROM generate_series(1,500); CREATE INDEX ON {table}(bank_id,updated_at DESC); ANALYZE {table}" ))).execute(&mut *tx).await.unwrap();
        let models = (0..360)
            .map(|i| FreshnessRow {
                id: i.to_string(),
                tags: None,
                trigger: Value::Null,
                seen: if i % 3 == 0 {
                    Timestamp::UNIX_EPOCH
                } else {
                    "2090-01-01T00:00:00Z".parse().unwrap()
                },
                last_refreshed_at: Timestamp::UNIX_EPOCH,
            })
            .collect::<Vec<_>>();
        let scopes = models
            .iter()
            .enumerate()
            .map(|(i, model)| {
                let mut tags = ["a", "b", "c", "d", "e", "f"].map(str::to_owned);
                let mut permutation = i;
                for j in (1..6).rev() {
                    tags.swap(j, permutation % (j + 1));
                    permutation /= j + 1;
                }
                (
                    model,
                    TagFilter {
                        tags: tags.into(),
                        mode: TagsMatch::AllStrict,
                        groups: Vec::new(),
                    },
                    vec![FactType::World],
                )
            })
            .collect::<Vec<_>>();
        let start = std::time::Instant::now();
        let old = group_scopes(scopes.clone());
        let count = old.len();
        let expected = query_changed_groups(&mut tx, &s, "bank", old)
            .await
            .unwrap();
        let previous = start.elapsed();
        let start = std::time::Instant::now();
        let actual = changed_models(&mut tx, &s, "bank", scopes).await.unwrap();
        let candidate = start.elapsed();
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 120);
        eprintln!(
            "360 equivalent permutations, {count} previous groups vs 1: {previous:?} vs {candidate:?}"
        );
        tx.rollback().await.unwrap();
    }
}
