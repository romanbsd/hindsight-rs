//! Scoped, recoverable observation consolidation (Doc 08).
use hs_store::ConsolidationUnit;
use std::sync::Arc;
type Unit = Arc<ConsolidationUnit>;
mod batch;
mod llm;
mod normalize;
mod prompt;
mod scope;
mod tree;
mod triage;

use crate::{
    MemoryEngine,
    engine::{RoundEmbeddingCache, positive},
};
use futures_util::{StreamExt, stream::FuturesUnordered};
use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{AsyncOperation, OperationId},
};
use hs_store::{PgStore, Schema};
use indexmap::IndexMap;
use jiff::Timestamp;
use llm::BatchError;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    time::Duration,
};
use uuid::Uuid;

/// Stable positions shared by prompt rendering, answer validation and writes.
#[derive(Default)]
struct BatchIndex {
    facts: HashMap<hs_core::types::MemoryId, usize>,
    observations: HashMap<hs_core::types::MemoryId, usize>,
}
impl BatchIndex {
    fn new(facts: &[Unit], observations: &[Unit]) -> Self {
        let positions = |rows: &[Unit]| {
            rows.iter()
                .enumerate()
                .map(|(index, unit)| (unit.id, index))
                .collect()
        };
        Self {
            facts: positions(facts),
            observations: positions(observations),
        }
    }
}

pub use hs_store::ConsolidationTask;

/// Render the real consolidation template with fixed placeholders, without a model call.
/// # Errors
/// Propagates invalid bundled prompt templates.
pub fn render_prompt_preview(config: &HindsightConfig) -> Result<(String, String)> {
    prompt::preview(config)
}

/// A bounded consolidation round. Follow-up rounds use the persisted task payload.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationOutcome {
    pub considered: usize,
    pub consolidated: u64,
    pub failed: u64,
    pub created: u64,
    pub updated: u64,
    pub deleted: u64,
    pub more: bool,
    pub pending_refresh_tags: Vec<String>,
    pub mental_models_scheduled: usize,
}

#[derive(Default)]
struct RoundDelta {
    consolidated: u64,
    failed: u64,
    created: u64,
    updated: u64,
    deleted: u64,
    tags: BTreeSet<String>,
}
impl RoundDelta {
    fn merge(&mut self, other: Self) {
        self.consolidated += other.consolidated;
        self.failed += other.failed;
        self.created += other.created;
        self.updated += other.updated;
        self.deleted += other.deleted;
        self.tags.extend(other.tags);
    }
}

impl MemoryEngine {
    /// Coalesce a consolidation request for an existing bank.
    /// A caller-requested job runs even when automatic consolidation is disabled.
    /// # Errors
    /// Returns bank, payload or database errors.
    pub async fn submit_consolidation(
        &self,
        bank: &str,
        task: ConsolidationTask,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        self.submit_consolidation_result(bank, task, ctx)
            .await
            .map(|result| result.0)
    }

    /// Submit consolidation and report whether an existing pending task was merged.
    ///
    /// # Errors
    /// Propagates cancellation and storage errors.
    pub async fn submit_consolidation_result(
        &self,
        bank: &str,
        task: ConsolidationTask,
        ctx: &RequestContext,
    ) -> Result<(OperationId, bool)> {
        let mut ctx = self.context(ctx);
        self.resolve_access(bank, "consolidate", &mut ctx).await?;
        if ctx.has_tag_scope() {
            return Err(Error::Forbidden(
                "Consolidation requires unrestricted bank access".into(),
            ));
        }
        if let Some(validator) = self.validator() {
            validator
                .validate_consolidate(
                    crate::ext::BankAccess {
                        bank,
                        operation: "consolidate",
                        ctx: &ctx,
                    },
                    &task,
                )
                .await
                .accepted()?;
        }
        ctx.check_cancelled()?;
        let schema = self.schema(&ctx)?;
        let identity = self
            .store
            .get_bank_identity(&schema, bank)
            .await?
            .ok_or_else(|| Error::NotFound("Consolidation bank does not exist".into()))?;
        hs_store::bank_commit!(self.store, &schema, bank, async |tx| {
            PgStore::require_consolidation_job(tx, &schema, bank, identity, None).await?;
            PgStore::enqueue_consolidation_result_in(tx, &schema, bank, &task, true).await
        })
        .await
    }

    /// Preview draft strategy rules against at most 10,000 existing observation scopes.
    ///
    /// # Errors
    /// Propagates cancellation and storage errors.
    pub async fn preview_consolidation_strategies(
        &self,
        bank: &str,
        raw: &[serde_json::Value],
        sample_limit: usize,
        ctx: &RequestContext,
    ) -> Result<serde_json::Value> {
        ctx.check_cancelled()?;
        let (total, scopes) = self
            .store
            .observation_scope_counts(
                &self.schema(ctx)?,
                bank,
                10_000,
                0,
                &hs_store::tags::TagFilter::default(),
            )
            .await?;
        let complete = usize::try_from(total).is_ok_and(|total| total <= scopes.len());
        let raw = raw.to_vec();
        let cancel = ctx.cancel.clone();
        hs_core::cpu::bounded_cpu(&self.cpu_slots, move || {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            Ok(scope::strategy_preview(
                &raw,
                &scopes,
                sample_limit,
                complete,
            ))
        })
        .await?
    }

    /// Build a deterministic tag-scoped observation tree in bounded CPU workers.
    ///
    /// # Errors
    /// Propagates cancellation, configuration, storage and worker errors.
    pub async fn observation_tree(
        &self,
        bank: &str,
        filter: &hs_store::tags::TagFilter,
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        let config = self.resolver.resolve(bank, ctx).await?;
        let zone =
            jiff::tz::TimeZone::get(&config.default_timezone).map_err(anyhow::Error::from)?;
        let permit = self
            .cpu_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| Error::Cancelled)?;
        ctx.check_cancelled()?;
        let rows = self
            .store
            .observation_tree_rows(&self.schema(ctx)?, bank, filter)
            .await?;
        let bank = bank.to_owned();
        let timezone = config.default_timezone.clone();
        let cancel = ctx.cancel.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let tree = tree::build(rows, &bank, &zone, &timezone, &cancel)?;
            serde_json::to_vec(&tree)
                .map_err(anyhow::Error::from)
                .map_err(Error::from)
        })
        .await
        .map_err(anyhow::Error::from)?
    }

    /// Reconcile banks left with pending facts after a worker failure.
    /// Doc 10 schedules this callable at the configured reconcile interval.
    /// # Errors
    /// Propagates discovery, configuration and database errors.
    pub async fn reconcile_consolidations(&self, ctx: &RequestContext) -> Result<usize> {
        ctx.check_cancelled()?;
        // A worker's internal unscoped context sweeps every tenant. Explicit
        // schema requests (including non-internal callers) stay within that schema.
        let requested_schema = ctx
            .schema
            .as_deref()
            .or_else(|| (!ctx.internal).then_some(self.config.database_schema.as_str()));
        let mut scheduled = 0;
        let banks = if let Some(schema) = requested_schema {
            self.store
                .banks_needing_consolidation_in(&Schema::new(schema)?)
                .await?
        } else {
            self.store.banks_needing_consolidation().await?
        };
        for bank in banks {
            ctx.check_cancelled()?;
            let scoped = ctx.derive(|ctx| ctx.schema = Some(bank.schema_name));
            let config = self.resolver.resolve(&bank.bank_id, &scoped).await?;
            if config.enable_observations && config.enable_auto_consolidation {
                match self
                    .submit_consolidation(&bank.bank_id, ConsolidationTask::default(), &scoped)
                    .await
                {
                    Ok(_) => scheduled += 1,
                    Err(Error::NotFound(_)) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(scheduled)
    }

    /// Execute the worker's consolidation operation, preserving the persisted refresh tags.
    /// # Errors
    /// Returns invalid operation, cancellation, provider and database errors.
    pub async fn run_queued_consolidation(
        &self,
        bank: &str,
        operation: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<ConsolidationOutcome> {
        if operation.operation_type != "consolidation" || operation.bank_id != bank {
            return Err(Error::BadRequest(
                "Operation is not consolidation for this bank".into(),
            ));
        }
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        let schema = self.schema(&ctx)?;
        let (status, mut payload) = self
            .store
            .consolidation_task_payload(&schema, bank, operation.operation_id)
            .await?;
        if let Some(outcome) = payload
            .as_object_mut()
            .and_then(|payload| payload.remove("round_outcome"))
        {
            return serde_json::from_value(outcome)
                .map_err(|error| anyhow::Error::from(error).into());
        }
        if status != hs_core::types::OperationStatus::Processing {
            return Err(Error::Cancelled);
        }
        let task =
            serde_json::from_value::<ConsolidationTask>(payload).map_err(anyhow::Error::from)?;
        self.consolidation_round(&schema, bank, task, operation.operation_id, &ctx)
            .await
    }

    async fn consolidation_round(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        task: ConsolidationTask,
        operation: OperationId,
        ctx: &RequestContext,
    ) -> Result<ConsolidationOutcome> {
        let ctx = &ctx.derive(|ctx| {
            ctx.traceparent = None;
            ctx.operation_id = Some(operation);
        });
        let telemetry_context = self.context(ctx);
        self.operation_trace(bank, "consolidation", &telemetry_context)
            .run(&telemetry_context, Box::pin(async {
        let config = self.resolver.resolve(bank, ctx).await?;
        if !config.enable_observations
            || !config.enable_auto_consolidation && !task.caller_requested
        {
            return Ok(ConsolidationOutcome::default());
        }
        let identity = self
            .store
            .get_bank_identity(schema, bank)
            .await?
            .ok_or_else(|| Error::NotFound("Consolidation bank does not exist".into()))?;
        let timeout = Duration::from_secs(
            u64::try_from(positive(
                config.consolidation_wall_timeout,
                "CONSOLIDATION_WALL_TIMEOUT",
            )?)
            .map_err(anyhow::Error::from)?,
        );
        let run = Run {
            engine: self,
            schema,
            bank,
            identity,
            operation,
            context: ctx,
            config: &config,
            policy: scope::ScopePolicy::new(&config),
            zone: jiff::tz::TimeZone::get(&config.default_timezone).map_err(anyhow::Error::from)?,
            templates: prompt::Templates::new(&config)?,
            analysis: RoundEmbeddingCache::queries(),
            documents: RoundEmbeddingCache::default(),
        };
        let result = tokio::select! {
            ()=ctx.cancel.cancelled()=>Err(Error::Cancelled),
            result=tokio::time::timeout(timeout,run.round(task))=>result.map_err(|_|Error::Upstream("Consolidation exceeded its wall-clock timeout".into()))?,
        };
        if let (Some(validator), Ok(outcome)) = (self.validator(), &result) {
            self.post(|| {
                let validator = validator.clone();
                let ctx = ctx.clone();
                let bank = bank.to_owned();
                let outcome = outcome.clone();
                async move {
                    validator
                        .on_consolidate_complete(
                            crate::ext::BankAccess {
                                bank: &bank,
                                operation: "consolidate",
                                ctx: &ctx,
                            },
                            &outcome,
                        )
                        .await
                }
            })
            .await;
        }
        result
            })).await
    }
}

struct Run<'a> {
    engine: &'a MemoryEngine,
    schema: &'a Schema<'a>,
    bank: &'a str,
    identity: Uuid,
    operation: OperationId,
    context: &'a RequestContext,
    config: &'a Arc<HindsightConfig>,
    policy: scope::ScopePolicy,
    zone: jiff::tz::TimeZone,
    templates: prompt::Templates,
    analysis: RoundEmbeddingCache,
    documents: RoundEmbeddingCache,
}

impl Run<'_> {
    async fn round(&self, mut task: ConsolidationTask) -> Result<ConsolidationOutcome> {
        let limit = positive(
            self.config.consolidation_max_memories_per_round,
            "CONSOLIDATION_MAX_MEMORIES_PER_ROUND",
        )?;
        let batch_size = positive(
            self.config.consolidation_llm_batch_size,
            "CONSOLIDATION_LLM_BATCH_SIZE",
        )?;
        let parallelism = positive(
            self.config.consolidation_llm_parallelism,
            "CONSOLIDATION_LLM_PARALLELISM",
        )?;
        if limit > 10_000 || batch_size > 10_000 || parallelism > 1000 {
            return Err(Error::BadRequest(
                "Invalid consolidation round or batch limits".into(),
            ));
        }
        let filter = scope::filter(task.observation_scopes.as_deref());
        let read_limit = if parallelism > 1 {
            limit.saturating_mul(5).min(10_000)
        } else {
            limit
        };
        let (groups, considered) = self
            .select_groups(&filter, limit, read_limit, parallelism)
            .await?;
        let mut settings = IndexMap::new();
        let groups: Vec<_> = groups
            .into_iter()
            .map(|(scopes, rows)| {
                let ids = scopes
                    .iter()
                    .map(|tags| {
                        if let Some(index) = settings.get_index_of(tags) {
                            index
                        } else {
                            settings
                                .insert_full(tags.clone(), self.policy.resolve(tags))
                                .0
                        }
                    })
                    .collect();
                (ids, rows)
            })
            .collect();
        if considered > 0 || !task.pending_refresh_tags.is_empty() {
            self.event(
                "consolidation.consolidating",
                &json!({"bank_id":self.bank,"memories":considered}),
            )
            .await?;
        }
        let source_ids: Vec<_> = groups
            .iter()
            .flat_map(|(_, rows)| rows.iter().map(|row| row.id))
            .collect();
        let mut delta = hs_core::telemetry::OperationTrace::source_memories(
            &source_ids,
            Box::pin(hs_core::telemetry::OperationTrace::identified(
                self.identity,
                Box::pin(self.dispatch(groups, &settings, parallelism, batch_size)),
            )),
        )
        .await?;
        self.context.check_cancelled()?;
        delta.tags.extend(task.pending_refresh_tags);
        task.pending_refresh_tags = delta.tags.iter().cloned().collect();
        let mut outcome = ConsolidationOutcome {
            considered,
            consolidated: delta.consolidated,
            failed: delta.failed,
            created: delta.created,
            updated: delta.updated,
            deleted: delta.deleted,
            more: false,
            pending_refresh_tags: task.pending_refresh_tags.clone(),
            mental_models_scheduled: 0,
        };
        self.complete_round(&task, &filter, &mut outcome).await?;
        Ok(outcome)
    }

    async fn select_groups(
        &self,
        filter: &hs_store::tags::TagFilter,
        limit: usize,
        read_limit: usize,
        parallelism: usize,
    ) -> Result<(Vec<scope::Group>, usize)> {
        let read = i64::try_from(read_limit).map_err(anyhow::Error::from)?;
        if read_limit <= 128 || limit == read_limit {
            let rows = self
                .engine
                .store
                .consolidation_facts(self.schema, self.bank, filter, read)
                .await?;
            let groups = scope::groups(
                rows.into_iter().map(Arc::new).collect(),
                limit,
                parallelism,
                |row| (&row.tags, row.observation_scopes.as_ref()),
            )?;
            let considered = groups.iter().map(|(_, rows)| rows.len()).sum();
            return Ok((groups, considered));
        }
        let headers = self
            .engine
            .store
            .consolidation_headers(self.schema, self.bank, filter, read)
            .await?;
        let selected = scope::groups(headers, limit, parallelism, |row| {
            (&row.tags, row.observation_scopes.as_ref())
        })?;
        let ids: Vec<_> = selected
            .iter()
            .flat_map(|(_, rows)| rows.iter().map(|row| row.id))
            .collect();
        let considered = ids.len();
        let mut live: HashMap<_, _> = self
            .engine
            .store
            .consolidation_units(self.schema, self.bank, &ids)
            .await?
            .into_iter()
            .map(|unit| (unit.id, Arc::new(unit)))
            .collect();
        let groups = selected
            .into_iter()
            .filter_map(|(scopes, headers)| {
                let rows: Vec<_> = headers
                    .into_iter()
                    .filter_map(|header| {
                        let row = live.remove(&header.id)?;
                        // A changed header belongs to the next round. The regular
                        // source guard also checks eligibility before model work.
                        (row.updated_at == header.updated_at
                            && row.tags == header.tags
                            && row.observation_scopes == header.observation_scopes)
                            .then_some(row)
                    })
                    .collect();
                (!rows.is_empty()).then_some((scopes, rows))
            })
            .collect();
        Ok((groups, considered))
    }

    /// Begin a bank commit after revalidating the job, its claim and cancellation.
    /// The flag reports whether `tags` are already persisted.
    async fn begin_checked_commit(
        &self,
        tags: Option<&[String]>,
    ) -> Result<(hs_store::PgTx, bool)> {
        let mut tx = self
            .engine
            .store
            .begin_bank_commit(self.schema, self.bank)
            .await?;
        self.context.check_cancelled()?;
        let tags_persisted = if let Some(tags) = tags {
            PgStore::require_consolidation_job_with_tags(
                &mut tx,
                self.schema,
                self.bank,
                self.identity,
                self.operation,
                tags,
            )
            .await?
        } else {
            PgStore::require_consolidation_job(
                &mut tx,
                self.schema,
                self.bank,
                self.identity,
                Some(self.operation),
            )
            .await?;
            false
        };
        PgStore::require_worker_claim_in(
            &mut tx,
            self.schema,
            self.bank,
            self.context.worker_claim.as_ref(),
        )
        .await?;
        Ok((tx, tags_persisted))
    }

    async fn complete_round(
        &self,
        task: &ConsolidationTask,
        filter: &hs_store::tags::TagFilter,
        outcome: &mut ConsolidationOutcome,
    ) -> Result<()> {
        let (mut guard, _) = self.begin_checked_commit(None).await?;
        let result = async {
            let tx = &mut guard;
            outcome.more =
                PgStore::has_consolidation_backlog_in(tx, self.schema, self.bank, filter).await?;
            if outcome.more {
                PgStore::enqueue_consolidation_in(tx, self.schema, self.bank, task).await?;
            } else if outcome.considered > 0 || !task.pending_refresh_tags.is_empty() {
                // An empty sweep with no persisted refresh carry never read new
                // facts. Do not refresh imported or otherwise stale pages merely
                // because an empty operation ran. A real final round still
                // checks all retracted model grounding, including other tags.
                PgStore::record_consolidation_round(tx, self.schema, self.bank, Timestamp::now())
                    .await?;
                let data = json!({
                    "observations_created": outcome.created,
                    "observations_updated": outcome.updated,
                    "observations_deleted": outcome.deleted,
                });
                outcome.mental_models_scheduled = self
                    .engine
                    .store
                    .queue_consolidation_completion_in(
                        tx,
                        self.schema,
                        self.bank,
                        &task.pending_refresh_tags,
                        &data,
                        self.operation,
                    )
                    .await?;
            }
            PgStore::checkpoint_consolidation_round_in(
                tx,
                self.schema,
                self.bank,
                self.operation,
                &json!(outcome),
            )
            .await
        }
        .await;
        PgStore::finish_bank_commit(guard, result).await
    }

    async fn dispatch(
        &self,
        groups: Vec<(Vec<usize>, Vec<Unit>)>,
        settings: &IndexMap<Vec<String>, scope::ScopeSettings>,
        parallelism: usize,
        batch_size: usize,
    ) -> Result<RoundDelta> {
        let mut pending = VecDeque::from(groups);
        let mut running = FuturesUnordered::new();
        let mut active = vec![false; settings.len()];
        let mut delta = RoundDelta::default();
        while !pending.is_empty() || !running.is_empty() {
            while running.len() < parallelism {
                let Some(index) = pending
                    .iter()
                    .position(|(scopes, _)| scopes.iter().all(|&scope| !active[scope]))
                else {
                    break;
                };
                let Some((scopes, rows)) = pending.remove(index) else {
                    break;
                };
                for &scope in &scopes {
                    active[scope] = true;
                }
                running.push(async move {
                    let result = self.group(&scopes, rows, settings, batch_size).await;
                    (scopes, result)
                });
            }
            if let Some((scopes, result)) = running.next().await {
                for scope in scopes {
                    active[scope] = false;
                }
                delta.merge(result?);
            }
        }
        Ok(delta)
    }

    async fn event(&self, event: &str, data: &serde_json::Value) -> Result<()> {
        let (mut guard, _) = self.begin_checked_commit(None).await?;
        let result = async {
            let tx = &mut guard;
            self.engine
                .store
                .queue_consolidation_event_in(
                    tx,
                    self.schema,
                    self.bank,
                    event,
                    data,
                    self.operation,
                )
                .await
        }
        .await;
        PgStore::finish_bank_commit(guard, result).await
    }

    async fn group(
        &self,
        scopes: &[usize],
        rows: Vec<Unit>,
        settings: &IndexMap<Vec<String>, scope::ScopeSettings>,
        batch_size: usize,
    ) -> Result<RoundDelta> {
        let mut delta = RoundDelta::default();
        let mut rows = rows.into_iter();
        while rows.len() > 0 {
            let mut facts: Vec<_> = rows.by_ref().take(batch_size).collect();
            facts.sort_by_key(|fact| fact.mentioned_at);
            for (index, &scope) in scopes.iter().enumerate() {
                if facts.is_empty() {
                    break;
                }
                let (tags, settings) = settings
                    .get_index(scope)
                    .ok_or_else(|| anyhow::anyhow!("Missing resolved scope settings"))?;
                let mut excluded = HashSet::new();
                let mut pending = vec![(Cow::Borrowed(facts.as_slice()), false)];
                let final_pass = index + 1 == scopes.len();
                while let Some((batch, reasked)) = pending.pop() {
                    self.context.check_cancelled()?;
                    let mut result = self.scope_pass(&batch, tags, settings, final_pass).await;
                    if matches!(&result, Err(BatchError::Fatal(Error::Replan))) {
                        // The next scope pass checks source versions before rebuilding its pool.
                        result = self.scope_pass(&batch, tags, settings, final_pass).await;
                    }
                    match result {
                        Ok((part, unaddressed)) => {
                            delta.merge(part);
                            retry_omitted(&mut pending, &batch, unaddressed, reasked);
                        }
                        Err(BatchError::StaleSources | BatchError::Fatal(Error::Replan)) => {
                            excluded.extend(batch.iter().map(|unit| unit.id));
                        }
                        Err(BatchError::Input(error) | BatchError::Outage(error))
                            if batch.len() > 1 =>
                        {
                            tracing::debug!(%error,facts=batch.len(),"Bisecting consolidation batch");
                            let midpoint = batch.len() / 2;
                            let (left, right) = match batch {
                                Cow::Borrowed(batch) => {
                                    let (left, right) = batch.split_at(midpoint);
                                    (Cow::Borrowed(left), Cow::Borrowed(right))
                                }
                                Cow::Owned(mut batch) => {
                                    let right = batch.split_off(midpoint);
                                    (Cow::Owned(batch), Cow::Owned(right))
                                }
                            };
                            pending.push((right, reasked));
                            pending.push((left, reasked));
                        }
                        Err(BatchError::Input(error)) => {
                            tracing::warn!(%error,"Consolidation fact failed after correction");
                            match self.fail(&batch, None).await {
                                Ok(count) => delta.failed += count,
                                Err(Error::Replan) => {}
                                Err(error) => return Err(error),
                            }
                            excluded.extend(batch.iter().map(|unit| unit.id));
                        }
                        Err(BatchError::Outage(error)) => {
                            let maximum = i64::try_from(positive(
                                self.config.consolidation_max_outage_retries,
                                "CONSOLIDATION_MAX_OUTAGE_RETRIES",
                            )?)
                            .map_err(anyhow::Error::from)?;
                            let count = match self.fail(&batch, Some(maximum)).await {
                                Ok(count) => count,
                                Err(Error::Replan) => {
                                    excluded.extend(batch.iter().map(|unit| unit.id));
                                    continue;
                                }
                                Err(error) => return Err(error),
                            };
                            delta.failed += count;
                            if count < u64::try_from(batch.len()).unwrap_or(u64::MAX) {
                                return Err(error);
                            }
                            excluded.extend(batch.iter().map(|unit| unit.id));
                        }
                        Err(BatchError::Fatal(error)) => return Err(error),
                    }
                }
                if !excluded.is_empty() {
                    facts.retain(|fact| !excluded.contains(&fact.id));
                }
            }
        }
        Ok(delta)
    }

    async fn fail(&self, batch: &[Unit], outage: Option<i64>) -> Result<u64> {
        let (mut guard, _) = self.begin_checked_commit(None).await?;
        let result = async {
            let tx = &mut guard;
            PgStore::require_consolidation_snapshot(tx, self.schema, self.bank, batch, &[]).await?;
            let ids = batch.iter().map(|unit| unit.id).collect::<Vec<_>>();
            PgStore::fail_consolidation_in(tx, self.schema, self.bank, &ids, outage).await
        }
        .await;
        PgStore::finish_bank_commit(guard, result).await
    }
}

// Keep the first omitted subset together; a second omission gets a final
// singleton call. The non-omission path keeps its borrowed batch.
fn retry_omitted(
    pending: &mut Vec<(Cow<'_, [Unit]>, bool)>,
    batch: &[Unit],
    unaddressed: Vec<hs_core::types::MemoryId>,
    reasked: bool,
) {
    if unaddressed.is_empty() {
        return;
    }
    let omitted: HashSet<_> = unaddressed.into_iter().collect();
    let retry = batch
        .iter()
        .filter(|fact| omitted.contains(&fact.id))
        .cloned()
        .collect::<Vec<_>>();
    if reasked {
        pending.extend(
            retry
                .into_iter()
                .rev()
                .map(|fact| (Cow::Owned(vec![fact]), true)),
        );
    } else {
        pending.push((Cow::Owned(retry), true));
    }
}

#[cfg(test)]
fn test_fact(text: &str, tags: &[&str], fact_type: hs_core::types::FactType) -> Unit {
    let at: Timestamp = "2025-01-01T00:00:00Z".parse().unwrap();
    Arc::new(ConsolidationUnit {
        id: Uuid::new_v4(),
        text: text.into(),
        event_date: Some(at),
        occurred_start: Some(at),
        occurred_end: Some(at),
        mentioned_at: Some(at),
        fact_type,
        updated_at: at,
        tags: tags.iter().map(ToString::to_string).collect(),
        source_memory_ids: None,
        observation_scopes: None,
    })
}
