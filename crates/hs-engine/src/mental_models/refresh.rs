//! Full and incremental mental-model refresh using Reflect and native Rig.
use super::{
    delta::{self, DeltaOperations},
    document::Document,
};
use crate::{
    MemoryEngine,
    prompts::mental_model_refresh as prompts,
    reflect::{
        BasedOn, FactsInclude, ReflectInclude, ReflectLlmCall, ReflectRequest, ReflectResponse,
        ReflectTrace, ReflectUsage, ToolCallsInclude,
    },
};
use hs_core::{
    Error, RequestContext, Result,
    config::{HindsightConfig, MentalModelTrigger},
    time::utc_now,
    types::{
        AsyncOperation, Budget, FactType, JsonObject, MemoryId, MentalModel, OperationId, TagGroup,
        TagsMatch,
    },
};
use hs_models::llm::{FinishReason, ProviderError};
use hs_store::{
    AuditRecord, AutomaticModelPlan, ClaimedRefresh, MentalModelCommit, MentalModelSnapshotQuery,
    ModelMutation, ModelPlan, ModelResponseMutation, PgStore, RefreshCommitOutcome, Schema,
    model_tag_filter, tags::TagFilter,
};
use jiff::Timestamp;
use regex::{Captures, Regex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
    fmt::Write as _,
    sync::LazyLock,
    time::{Duration, Instant},
};
use uuid::Uuid;

pub use hs_core::config::RefreshMode;

/// Observable effect of the shared executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefreshOutcome {
    ContentWritten,
    ContentUnchanged,
    ContentPreservedNoNewFacts,
    RefreshFailedEmptyCandidate,
    RefreshFailedDeltaNotApplied,
    RefreshFailedStructuredOutput,
    RefreshFailedError,
}
impl RefreshOutcome {
    fn writes(self) -> bool {
        matches!(self, Self::ContentWritten | Self::ContentUnchanged)
    }
    fn failed(self) -> bool {
        matches!(
            self,
            Self::RefreshFailedEmptyCandidate
                | Self::RefreshFailedDeltaNotApplied
                | Self::RefreshFailedStructuredOutput
                | Self::RefreshFailedError
        )
    }
}

/// Effective tag and fact scope used for retrieval.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefreshScope {
    pub tags: Option<Vec<String>>,
    pub tags_match: TagsMatch,
    pub tag_groups: Option<Vec<TagGroup>>,
    pub fact_types: Option<Vec<FactType>>,
    pub exclude_mental_models: bool,
    pub exclude_mental_model_ids: Vec<String>,
}
/// Database-time window and durable progress watermark.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefreshWindow {
    pub created_after: Option<Timestamp>,
    pub created_before: Timestamp,
    pub watermark: Option<Timestamp>,
}
/// Retrieved and selected facts grouped by type.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RefreshFactCounts {
    pub retrieved: BTreeMap<String, usize>,
    pub used: BTreeMap<String, usize>,
}
/// Grounding removed or deferred in one run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetractionReport {
    pub fact_ids: Vec<MemoryId>,
    pub fact_texts: Vec<String>,
    pub applied: bool,
    pub deferred_reason: Option<String>,
}
/// A preview and execution report. Dry runs persist none of this data.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefreshReport {
    pub mental_model_id: String,
    pub name: String,
    pub requested_mode: RefreshMode,
    pub effective_mode: RefreshMode,
    pub mode_fallback_reason: Option<String>,
    pub outcome: RefreshOutcome,
    pub would_persist: bool,
    pub scope: RefreshScope,
    pub window: RefreshWindow,
    pub facts: RefreshFactCounts,
    pub based_on: BTreeMap<String, Vec<Value>>,
    pub current_content: String,
    pub candidate_content: String,
    pub preview_content: String,
    pub diff: String,
    pub delta_operations: Option<DeltaOperations>,
    pub retraction: Option<RetractionReport>,
    pub trace: ReflectTrace,
    pub usage: ReflectUsage,
    pub duration_ms: u64,
    pub warnings: Vec<String>,
}
/// Compact checkpoint for a worker's replay and completion metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefreshCompletion {
    pub mental_model_id: String,
    pub outcome: RefreshOutcome,
    pub mode_fallback_reason: Option<String>,
}
/// A queued automatic refresh may need to wait for its minimum interval.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum QueuedMentalModelRefresh {
    Completed { result: RefreshCompletion },
    Deferred { at: Timestamp },
}
/// A committed model and its execution report.
#[derive(Debug, Serialize)]
pub struct MentalModelRefreshResult {
    pub model: MentalModel,
    pub report: RefreshReport,
}

enum CommittedRefresh {
    Detailed(Box<MentalModelRefreshResult>),
    Queued(RefreshCompletion),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditPhase {
    Retraction,
    Delta,
}
impl EditPhase {
    const fn system(self) -> &'static str {
        match self {
            Self::Retraction => prompts::STRUCTURED_RETRACTION_SYSTEM_PROMPT,
            Self::Delta => prompts::STRUCTURED_DELTA_SYSTEM_PROMPT,
        }
    }
    const fn trace_scope(self) -> &'static str {
        match self {
            Self::Retraction => "mental_model_retraction_ops",
            Self::Delta => "mental_model_delta_ops",
        }
    }
}

struct FittedPrompt {
    text: String,
    system_tokens: usize,
    input_tokens: usize,
}
struct Run {
    report: RefreshReport,
    document: Option<Document>,
}
struct Options {
    scope: RefreshScope,
    filter: TagFilter,
    budget: Budget,
    mode: RefreshMode,
    include_chunks: Option<bool>,
    recall_tokens: Option<i64>,
    chunk_tokens: Option<i64>,
    observation_tokens: i64,
    observation_entities: bool,
    keep_trace: bool,
    response_schema: Option<JsonObject>,
    detailed: bool,
    minimum_interval: Option<i64>,
}
impl Options {
    fn resolve_authorized(
        model: &ModelPlan,
        mode: Option<RefreshMode>,
        detailed: bool,
        ctx: &RequestContext,
    ) -> Result<Self> {
        let trigger = MentalModelTrigger::stored(&model.trigger)?;
        validate_refresh_scope(model, &trigger, ctx)?;
        Self::from_parsed(&model.id, model.tags.as_deref(), trigger, mode, detailed)
    }

    fn from_trigger(
        id: &str,
        tags: Option<&[String]>,
        raw: &Value,
        mode: Option<RefreshMode>,
        detailed: bool,
    ) -> Result<Self> {
        Self::from_parsed(id, tags, MentalModelTrigger::stored(raw)?, mode, detailed)
    }

    fn from_parsed(
        id: &str,
        tags: Option<&[String]>,
        trigger: MentalModelTrigger,
        mode: Option<RefreshMode>,
        detailed: bool,
    ) -> Result<Self> {
        let filter = model_tag_filter(tags, &trigger)?;
        let mut excludes = trigger.exclude_mental_model_ids.unwrap_or_default();
        excludes.push(id.to_owned());
        excludes.sort();
        excludes.dedup();
        Ok(Self {
            scope: RefreshScope {
                tags: (!filter.tags.is_empty() || filter.mode == TagsMatch::Exact)
                    .then(|| filter.tags.clone()),
                tags_match: filter.mode,
                tag_groups: (!filter.groups.is_empty()).then(|| filter.groups.clone()),
                fact_types: trigger.fact_types,
                exclude_mental_models: trigger.exclude_mental_models.unwrap_or(false),
                exclude_mental_model_ids: excludes,
            },
            filter,
            budget: trigger.budget.unwrap_or(Budget::Mid),
            mode: mode.or(trigger.mode).unwrap_or_default(),
            include_chunks: trigger.include_chunks,
            recall_tokens: trigger.recall_max_tokens,
            chunk_tokens: trigger.recall_chunks_max_tokens,
            observation_tokens: trigger
                .reflect_search_observations_max_tokens
                .unwrap_or(5000),
            observation_entities: trigger
                .reflect_search_observations_include_entities
                .unwrap_or(true),
            keep_trace: trigger.keep_trace.unwrap_or(false),
            response_schema: trigger.response_schema,
            detailed,
            minimum_interval: trigger.min_refresh_interval_seconds,
        })
    }
    fn types(&self) -> &[FactType] {
        self.scope.fact_types.as_deref().unwrap_or(&[
            FactType::World,
            FactType::Experience,
            FactType::Observation,
        ])
    }
    fn siblings(&self) -> Option<&[String]> {
        (!self.scope.exclude_mental_models).then_some(&self.scope.exclude_mental_model_ids)
    }
}

fn validate_refresh_scope(
    model: &ModelPlan,
    trigger: &MentalModelTrigger,
    ctx: &RequestContext,
) -> Result<()> {
    crate::ext::check_write_tags(ctx, model.tags.as_deref().unwrap_or_default())?;
    if ctx.has_read_scope() {
        if !TagFilter::matches_groups(&ctx.tag_scope, model.tags.as_deref()) {
            return Err(Error::NotFound("Mental model does not exist".into()));
        }
        let stored = trigger.scope_tag_groups.as_deref().unwrap_or_default();
        if !ctx.tag_scope.iter().all(|group| stored.contains(group)) {
            return Err(Error::Forbidden(
                "Mental model refresh scope is broader than the caller's scope".into(),
            ));
        }
    }
    Ok(())
}

impl MemoryEngine {
    /// Submit an explicit refresh, folding a pending refresh without losing a full-mode request.
    /// # Errors
    /// Returns missing, invisible or malformed model errors and storage failures.
    pub async fn submit_mental_model_refresh(
        &self,
        bank: &str,
        id: &str,
        mode: Option<RefreshMode>,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        scope.validate()?;
        let schema = self.schema(&ctx)?;
        self.validate_model_refresh(bank, Some(id), &ctx).await?;
        let baseline = if ctx.has_tag_scope() {
            let model = self.refreshable(&schema, bank, id, scope).await?;
            validate_refresh_scope(&model, &MentalModelTrigger::stored(&model.trigger)?, &ctx)?;
            Some(model)
        } else {
            None
        };
        self.store
            .with_bank_commit(&schema, bank, async |tx| {
                if !PgStore::mental_model_tags_in(tx, &schema, bank, id)
                    .await?
                    .is_some_and(|tags| scope.matches(tags.as_deref()))
                {
                    return Err(Error::NotFound("Mental model does not exist".into()));
                }
                if let Some(baseline) = &baseline
                    && !PgStore::validate_model_plan_in(tx, &schema, baseline).await?
                {
                    return Err(Error::Replan);
                }
                PgStore::enqueue_authorized_mental_model_refresh_in(
                    tx, &schema, bank, id, mode, &ctx,
                )
                .await
            })
            .await
    }

    /// Check the model's exact memory scope and stored grounding.
    /// # Errors
    /// Returns invalid persisted trigger or database errors.
    pub async fn mental_model_is_stale(
        &self,
        model: &MentalModel,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.store
            .mental_model_is_stale(&self.schema(&ctx)?, model)
            .await
    }

    /// Preview the real refresh pipeline without advancing its watermark or writing a model.
    /// # Errors
    /// Returns authorization, configuration, retrieval, model, or storage errors.
    pub async fn dry_run_mental_model_refresh(
        &self,
        bank: &str,
        id: &str,
        mode: Option<RefreshMode>,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<RefreshReport> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        let model = self.refreshable(&schema, bank, id, scope).await?;
        self.validate_model_refresh(bank, Some(id), &ctx).await?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        let traced = ctx
            .derive(|ctx| ctx.trace_bank_identity = Some((bank.to_owned(), model.bank_identity)));
        let options = Options::resolve_authorized(&model, mode, true, &ctx)?;
        let result = self
            .model_scope(
                bank,
                "dry_run_refresh_mental_model",
                &traced,
                Box::pin(self.execute_refresh(&schema, &model, &options, &config, &ctx)),
            )
            .await?;
        Ok(result.report)
    }

    /// Refresh synchronously with the same executor used by queued work.
    /// # Errors
    /// A failed refresh preserves its previous document and watermark.
    pub async fn refresh_mental_model(
        &self,
        bank: &str,
        id: &str,
        mode: Option<RefreshMode>,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<MentalModelRefreshResult> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        let model = self.refreshable(&schema, bank, id, scope).await?;
        self.validate_model_refresh(bank, Some(id), &ctx).await?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        let options = Options::resolve_authorized(&model, mode, true, &ctx)?;
        match self
            .refresh_and_commit(&schema, model, options, &config, None, &ctx)
            .await?
        {
            CommittedRefresh::Detailed(result) => Ok(*result),
            CommittedRefresh::Queued(_) => {
                Err(anyhow::anyhow!("Missing synchronous refresh result").into())
            }
        }
    }

    /// Execute a claimed refresh, returning a durable completion or automatic deferral.
    /// # Errors
    /// Rejects stale, cancelled or invalid operations and propagates refresh failures.
    pub async fn run_queued_mental_model_refresh(
        &self,
        bank: &str,
        operation: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<QueuedMentalModelRefresh> {
        if operation.bank_id != bank || operation.operation_type != "refresh_mental_model" {
            return Err(Error::BadRequest(
                "Operation is not a mental-model refresh for this bank".into(),
            ));
        }
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        let schema = self.schema(&ctx)?;
        let task = match self.store.claimed_refresh(&schema, operation).await? {
            ClaimedRefresh::Completed(value) => {
                return Ok(QueuedMentalModelRefresh::Completed {
                    result: serde_json::from_value(value).map_err(anyhow::Error::from)?,
                });
            }
            ClaimedRefresh::Task(task) => task,
        };
        let ctx = hs_core::QueuedAuthorization::worker_context(
            Some(&task.authorization),
            &ctx,
            operation.operation_id,
            !task.automatic,
        )?;
        if !task.automatic {
            if let Some(validator) = self.validator() {
                validator
                    .validate_bank_write(crate::ext::BankAccess {
                        bank,
                        operation: "refresh_mental_model",
                        ctx: &ctx,
                    })
                    .await
                    .accepted()?;
            }
            self.validate_model_refresh(bank, Some(&task.model_id), &ctx)
                .await?;
        }
        let (config, model) = if task.automatic {
            let config = self.resolver.resolve(bank, &ctx).await?;
            let plan = self
                .store
                .get_automatic_model_plan(
                    &schema,
                    bank,
                    &task.model_id,
                    utc_now(),
                    config.mental_model_min_refresh_interval_seconds,
                )
                .await?
                .ok_or_else(|| Error::NotFound("Mental model does not exist".into()))?;
            let model = match plan {
                AutomaticModelPlan::Ready(model) => *model,
                AutomaticModelPlan::Deferred(schedule) => {
                    let options = Options::from_trigger(
                        &task.model_id,
                        schedule.tags.as_deref(),
                        &schedule.trigger,
                        task.mode,
                        false,
                    )?;
                    if let Some(at) = refresh_not_before(
                        schedule.last_refreshed_at,
                        options.minimum_interval,
                        &config,
                    )? && at > utc_now()
                    {
                        return Ok(QueuedMentalModelRefresh::Deferred { at });
                    }
                    // The deadline may fire between the database prediction and
                    // the Rust validation. Read a fresh complete plan then.
                    self.queued_plan(&schema, bank, &task.model_id).await?
                }
            };
            (config, model)
        } else {
            let model = self.queued_plan(&schema, bank, &task.model_id).await?;
            (self.resolver.resolve(bank, &ctx).await?, model)
        };
        let options = Options::resolve_authorized(&model, task.mode, false, &ctx)?;
        if task.automatic
            && let Some(at) =
                refresh_not_before(model.last_refreshed_at, options.minimum_interval, &config)?
            && at > utc_now()
        {
            return Ok(QueuedMentalModelRefresh::Deferred { at });
        }
        let result = Box::pin(self.refresh_and_commit(
            &schema,
            model,
            options,
            &config,
            Some(operation),
            &ctx,
        ))
        .await?;
        match result {
            CommittedRefresh::Queued(result) => Ok(QueuedMentalModelRefresh::Completed { result }),
            CommittedRefresh::Detailed(_) => {
                Err(anyhow::anyhow!("Unexpected synchronous refresh result").into())
            }
        }
    }

    async fn queued_plan(&self, s: &Schema<'_>, bank: &str, id: &str) -> Result<ModelPlan> {
        self.store
            .get_queued_model_plan(s, bank, id)
            .await?
            .ok_or_else(|| Error::NotFound("Mental model does not exist".into()))
    }

    async fn refreshable(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        scope: &TagFilter,
    ) -> Result<ModelPlan> {
        scope.validate()?;
        self.store
            .get_model_plan(s, bank, id, true)
            .await?
            .filter(|m| scope.matches(m.tags.as_deref()))
            .ok_or_else(|| Error::NotFound("Mental model does not exist".into()))
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)] // One durable commit coordinates output, failure bookkeeping, and operation replay.
    async fn refresh_and_commit(
        &self,
        s: &Schema<'_>,
        baseline: ModelPlan,
        options: Options,
        config: &HindsightConfig,
        operation: Option<&AsyncOperation>,
        ctx: &RequestContext,
    ) -> Result<CommittedRefresh> {
        let trace_bank = baseline.bank_id.clone();
        let telemetry_context = self.context(ctx);
        self.operation_trace(&trace_bank, "refresh_mental_model", &telemetry_context)
            .with_identity(baseline.bank_identity)
            .run(&telemetry_context, Box::pin(async {
        ctx.check_cancelled()?;
        let started = utc_now();
        let run = self
            .execute_refresh(s, &baseline, &options, config, ctx)
            .await;
        let mut run = match run {
            Ok(run) => run,
            Err(error) => {
                if records_failure(&error) {
                    self.persist_failure(
                        s,
                        &baseline,
                        operation,
                        config,
                        ctx,
                        started,
                        refresh_failure_reason(&error),
                        RefreshOutcome::RefreshFailedError,
                        &error,
                    )
                    .await?;
                }
                return Err(error);
            }
        };
        if run.report.outcome.failed() {
            let reason = run
                .report
                .mode_fallback_reason
                .as_deref()
                .unwrap_or("empty_candidate");
            let error = Error::Upstream(format!("Mental model refresh failed: {reason}"));
            self.persist_failure(
                s,
                &baseline,
                operation,
                config,
                ctx,
                started,
                reason,
                run.report.outcome,
                &error,
            )
            .await?;
            return Err(error);
        }
        let mut mutation = ModelMutation::default();
        let mut structured_output = None;
        let mut clear_structured_output = false;
        if run.report.outcome.writes() {
            let content = if options.detailed {
                run.report.preview_content.clone()
            } else {
                std::mem::take(&mut run.report.preview_content)
            };
            clear_structured_output = content.trim().is_empty();
            if let Some(validator) = self.validator() {
                let access = crate::ext::BankAccess {
                    bank: &baseline.bank_id,
                    operation: "refresh_mental_model",
                    ctx,
                };
                let candidate = crate::ext::MentalModelCandidate {
                    id: &baseline.id,
                    name: &baseline.name,
                    source_query: &baseline.source_query,
                    current_content: &baseline.content,
                    candidate_content: &content,
                };
                validator
                    .validate_mental_model_candidate(access, candidate)
                    .await
                    .accepted()?;
            }
            if let Some(doc) = run.document.take() {
                let structured = Some(serde_json::to_value(doc).map_err(anyhow::Error::from)?);
                if structured != baseline.structured_content {
                    mutation.structured_content = Some(structured);
                }
            }
            if content != baseline.content || !baseline.has_embedding {
                mutation.embedding =
                    Some(Some(self.model_embedding(&baseline.name, &content).await?));
            }
            if let Some(schema) = options.response_schema && !content.trim().is_empty() {
                match self
                    .extract_refresh_output(&content, schema, config, ctx, &mut run.report)
                    .await
                {
                    Ok(output) => structured_output = Some(output),
                    Err(error) => {
                        if records_failure(&error) {
                            self.persist_failure(
                                s,
                                &baseline,
                                operation,
                                config,
                                ctx,
                                started,
                                "structured_output_failed",
                                RefreshOutcome::RefreshFailedStructuredOutput,
                                &error,
                            )
                            .await?;
                        }
                        return Err(error);
                    }
                }
            }
            if content != baseline.content {
                mutation.content = Some(content);
            }
        }
        let refreshed = utc_now();
        mutation.last_refreshed_at = Some(refreshed);
        mutation.last_refresh_failed_at = Some(None);
        mutation.last_refreshed_source_query = Some(Some(baseline.source_query.clone()));
        if run.report.effective_mode == RefreshMode::Full {
            mutation.last_full_refreshed_at = Some(Some(refreshed));
        }
        if let Some(watermark) = run.report.window.watermark {
            mutation.last_memory_seen_at = Some(Some(watermark));
        }
        if mutation.content.is_some() {
            mutation.last_updated = Some(Some(refreshed));
        }
        let mut response = json!({"requested_mode":run.report.requested_mode,"effective_mode":run.report.effective_mode,"mode_fallback_reason":run.report.mode_fallback_reason,"outcome":run.report.outcome,"retraction":run.report.retraction});
        let keep_grounding = !options.detailed && !run.report.would_persist;
        if !keep_grounding {
            let based_on = if options.detailed {
                run.report.based_on.clone()
            } else {
                std::mem::take(&mut run.report.based_on)
            };
            response["based_on"] = Value::Object(
                based_on
                    .into_iter()
                    .map(|(kind, facts)| (kind, Value::Array(facts)))
                    .collect(),
            );
        }
        let operations = if options.detailed {
            run.report.delta_operations.clone()
        } else {
            run.report.delta_operations.take()
        };
        if let Some(operations) = operations {
            response["delta_operations_applied"] = Value::Array(operations.applied);
            response["delta_operations_skipped"] = Value::Array(operations.skipped);
        } else {
            response["delta_operations_applied"] = Value::Null;
            response["delta_operations_skipped"] = Value::Null;
        }

        if !clear_structured_output && let Some(output) = structured_output.or_else(|| baseline.structured_output.clone()) {
            response["structured_output"] = output;
        }
        if options.keep_trace {
            response["trace"] =
                serde_json::to_value(&run.report.trace).map_err(anyhow::Error::from)?;
        }
        mutation.reflect_response = Some(if keep_grounding {
            ModelResponseMutation::ReplaceKeepingGrounding(response)
        } else {
            ModelResponseMutation::Replace(Some(response))
        });
        ctx.check_cancelled()?;
        let receipt = completion(&run.report);
        let outcome = serde_json::to_value(&receipt).map_err(anyhow::Error::from)?;
        let audit = (config.audit_log_enabled && crate::audit::allowed(config,"mental_model_refresh"))
            .then(|| audit_record(&baseline, &outcome, ctx, started));
        let model = self
            .store
            .commit_mental_model_refresh(
                s,
                MentalModelCommit {
                    baseline: &baseline,
                    mutation,
                    return_model: options.detailed,
                    operation,
                    history_enabled: config.enable_mental_model_history,
                    outcome: RefreshCommitOutcome::Success(&outcome),
                    audit: audit.as_ref(),
                },
            )
            .await?;
        if let Some(validator) = self.validator() {
            self.post(|| {
                let validator = validator.clone();
                let ctx = ctx.clone();
                let bank = baseline.bank_id.clone();
                let id = baseline.id.clone();
                async move {
                    validator
                        .on_mental_model_refresh_complete(
                            crate::ext::BankAccess {
                                bank: &bank,
                                operation: "refresh_mental_model",
                                ctx: &ctx,
                            },
                            &id,
                        )
                        .await
                }
            })
            .await;
        }
        Ok(match model {
            Some(model) => CommittedRefresh::Detailed(Box::new(MentalModelRefreshResult {
                model,
                report: run.report,
            })),
            None => CommittedRefresh::Queued(receipt),
        })
            })).await
    }

    #[allow(clippy::too_many_arguments)] // Failure persistence uses the same captured incarnation and audit context as success.
    async fn persist_failure(
        &self,
        s: &Schema<'_>,
        baseline: &ModelPlan,
        operation: Option<&AsyncOperation>,
        config: &HindsightConfig,
        ctx: &RequestContext,
        started: Timestamp,
        reason: &str,
        outcome: RefreshOutcome,
        error: &Error,
    ) -> Result<()> {
        let terminal = match operation {
            Some(op) => !crate::worker::will_retry(&self.config, op, error)?,
            None => true,
        };
        let pause = terminal && !transient(error);
        let mutation = ModelMutation {
            last_refresh_failed_at: pause.then(|| Some(utc_now())),
            reflect_response: Some(ModelResponseMutation::MergeObject(
                json!({"refresh_skipped":reason,"outcome":outcome}),
            )),
            ..Default::default()
        };
        let outcome = json!({"mental_model_id":baseline.id,"outcome":outcome,"failure_reason":reason,"error_message":format!("{error:#}")});
        let audit = (config.audit_log_enabled
            && crate::audit::allowed(config, "mental_model_refresh"))
        .then(|| audit_record(baseline, &outcome, ctx, started));
        self.store
            .commit_mental_model_refresh(
                s,
                MentalModelCommit {
                    baseline,
                    mutation,
                    return_model: false,
                    operation,
                    history_enabled: config.enable_mental_model_history,
                    outcome: RefreshCommitOutcome::Failure {
                        reason,
                        result: &outcome,
                        terminal,
                    },
                    audit: audit.as_ref(),
                },
            )
            .await?;
        Ok(())
    }

    #[allow(clippy::too_many_lines)] // The read-only refresh report follows the snapshot, retrieval and document phases.
    async fn execute_refresh(
        &self,
        s: &Schema<'_>,
        model: &ModelPlan,
        options: &Options,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<Run> {
        let started = Instant::now();
        ctx.check_cancelled()?;
        let baseline = model.content.trim();
        let has_baseline = !baseline.is_empty() && baseline != "Generating content...";
        let fallback = if options.mode == RefreshMode::Delta && !has_baseline {
            Some("no_baseline_content")
        } else if options.mode == RefreshMode::Delta
            && model
                .last_refreshed_source_query
                .as_ref()
                .is_some_and(|last| last != &model.source_query)
        {
            Some("source_query_changed")
        } else {
            None
        };
        let mut mode = if fallback.is_some() {
            RefreshMode::Full
        } else {
            options.mode
        };
        let mut fallback = fallback.map(str::to_owned);
        let scope = self
            .resolve_recall_filter(
                s,
                &model.bank_id,
                hs_store::recall::RecallFilter {
                    tags: options.filter.clone(),
                    ..Default::default()
                },
            )
            .await?
            .tags;
        let mut since = (mode == RefreshMode::Delta)
            .then_some(model.last_memory_seen_at.unwrap_or(model.last_refreshed_at));
        let snapshot = self
            .store
            .mental_model_snapshot(
                s,
                MentalModelSnapshotQuery {
                    model,
                    scope: &scope,
                    fact_types: options.types(),
                    since,
                    exclude_pages: options.siblings(),
                    observations_enabled: config.enable_observations,
                },
            )
            .await?;
        let mut removed = if has_baseline {
            snapshot.missing_ids
        } else {
            HashSet::new()
        };
        let pending = config.enable_observations && snapshot.pending > 0;
        let all_gone = has_baseline && snapshot.all_grounding_gone;
        if all_gone && mode == RefreshMode::Delta {
            mode = RefreshMode::Full;
            fallback = Some("grounding_gone".into());
            since = None;
        }
        let mut report = RefreshReport {
            mental_model_id: model.id.clone(),
            name: model.name.clone(),
            requested_mode: options.mode,
            effective_mode: mode,
            mode_fallback_reason: fallback,
            outcome: RefreshOutcome::ContentPreservedNoNewFacts,
            would_persist: false,
            scope: options.scope.clone(),
            window: RefreshWindow {
                created_after: since,
                created_before: snapshot.cutoff,
                watermark: snapshot.watermark,
            },
            facts: RefreshFactCounts::default(),
            based_on: BTreeMap::new(),
            current_content: if options.detailed {
                model.content.clone()
            } else {
                String::new()
            },
            candidate_content: String::new(),
            preview_content: if options.detailed {
                model.content.clone()
            } else {
                String::new()
            },
            diff: String::new(),
            delta_operations: None,
            retraction: None,
            trace: ReflectTrace::default(),
            usage: ReflectUsage::default(),
            duration_ms: 0,
            warnings: Vec::new(),
        };
        let has_sources = snapshot.newest.is_some() || snapshot.siblings;
        let mut new = BTreeMap::new();
        if has_sources {
            let template = if mode == RefreshMode::Delta {
                prompts::DELTA_REFRESH_CONTEXT_TEMPLATE
            } else {
                prompts::FULL_REFRESH_CONTEXT_TEMPLATE
            };
            let request = ReflectRequest {
                query: model.source_query.clone(),
                context: Some(template.render(&[("name", &model.name)])?),
                budget: options.budget,
                max_tokens: i64::from(model.max_tokens),
                include: ReflectInclude {
                    facts: Some(FactsInclude {}),
                    tool_calls: (options.detailed || options.keep_trace)
                        .then_some(ToolCallsInclude { output: true }),
                },
                tags: report.scope.tags.clone(),
                tags_match: report.scope.tags_match,
                tag_groups: report.scope.tag_groups.clone(),
                fact_types: report.scope.fact_types.clone(),
                exclude_mental_models: report.scope.exclude_mental_models,
                exclude_mental_model_ids: Some(report.scope.exclude_mental_model_ids.clone()),
                reflect_search_observations_max_tokens: Some(options.observation_tokens),
                reflect_search_observations_include_entities: Some(options.observation_entities),
                reflect_search_mental_models_max_tokens: Some(1),
                recall_include_chunks: options.include_chunks,
                recall_max_tokens: options.recall_tokens,
                recall_chunks_max_tokens: options.chunk_tokens,
                created_after: since,
                created_before: Some(snapshot.cutoff),
                answer_as_document: true,
                ..Default::default()
            };
            let mut response = self
                .reflect_resolved(
                    &model.bank_id,
                    request,
                    ctx,
                    config,
                    &scope,
                    model.bank_identity,
                )
                .await?;
            new = grounding(response.based_on.take());
            if options.detailed {
                report.facts.used = new
                    .iter()
                    .filter(|(_, facts)| !facts.is_empty())
                    .map(|(k, v)| (k.clone(), v.len()))
                    .collect();
                report.facts.retrieved = retrieved(&response);
            }
            if options.detailed || mode == RefreshMode::Full {
                report.candidate_content = response.text;
            }
            report.usage = response.usage;
            report.trace = response.trace.unwrap_or_default();
        }
        let has_new_facts = new.values().any(|facts| !facts.is_empty());
        let needs_old = (mode == RefreshMode::Delta || !has_sources && !all_gone)
            && (options.detailed
                || !removed.is_empty()
                || mode == RefreshMode::Delta && has_new_facts);
        let deferred_grounding = if needs_old && !options.detailed {
            self.store.get_model_plan_grounding(s, model).await?
        } else {
            None
        };
        let mut old = if needs_old {
            stored_grounding(if options.detailed {
                model.based_on.as_ref()
            } else {
                deferred_grounding.as_ref()
            })
        } else {
            Grounding::new()
        };
        let mut document = None;
        if mode == RefreshMode::Full {
            if !removed.is_empty() && pending && !has_sources {
                report.retraction = Some(retraction_report(
                    &removed,
                    flatten(&old)
                        .filter(|fact| fact.id.is_some_and(|id| removed.contains(&id)))
                        .map(|fact| fact.raw.as_ref()),
                    false,
                    Some(format!(
                        "{} facts still pending consolidation",
                        snapshot.pending
                    )),
                ));
            }
            if has_sources || all_gone {
                if (has_sources || !all_gone) && report.candidate_content.trim().is_empty() {
                    report.outcome = RefreshOutcome::RefreshFailedEmptyCandidate;
                } else {
                    let doc = Document::split(&report.candidate_content);
                    report.preview_content = doc.render();
                    report.based_on = raw_grounding(new);
                    document = Some(doc);
                    report.outcome = written(&model.content, &report.preview_content);
                }
            }
        } else if !removed.is_empty() || has_new_facts {
            let mut doc = Document::from_stored(model.structured_content.as_ref(), &model.content);
            let mut edited = false;
            if !removed.is_empty() {
                let deferred = pending
                    .then(|| format!("{} facts still pending consolidation", snapshot.pending));
                let mut retracted = Vec::new();
                let mut surviving = Vec::new();
                for fact in flatten(&old) {
                    if fact.id.is_some_and(|id| removed.contains(&id)) {
                        retracted.push(fact.raw.as_ref());
                    } else if deferred.is_none() {
                        surviving.push(fact.raw.as_ref());
                    }
                }
                let mut retraction =
                    retraction_report(&removed, retracted.iter().copied(), false, deferred.clone());
                if deferred.is_none() {
                    surviving.extend(flatten(&new).map(|f| f.raw.as_ref()));
                    let user = retraction_prompt(model, &doc, &retracted, &surviving, config);
                    if self
                        .apply_delta_phase(
                            EditPhase::Retraction,
                            user,
                            &mut doc,
                            config,
                            ctx,
                            &mut report,
                        )
                        .await?
                    {
                        strip_citations(&mut doc, &removed);
                        retraction.applied = true;
                        edited = true;
                    }
                }
                if !retraction.applied {
                    removed.clear();
                }
                report.retraction = Some(retraction);
            }
            if !report.outcome.failed() && has_new_facts {
                let prompt = delta_prompt(model, &doc, &new, config);
                edited |= self
                    .apply_delta_phase(EditPhase::Delta, prompt, &mut doc, config, ctx, &mut report)
                    .await?;
            }
            if !report.outcome.failed() && edited {
                report.based_on =
                    raw_grounding(merge_grounding(std::mem::take(&mut old), new, &removed));
                report.preview_content = doc.render();
                report.outcome = written(&model.content, &report.preview_content);
                document = Some(doc);
                let tokens = config.tokenizer_encoding.count(&report.preview_content);
                if tokens > usize::try_from(model.max_tokens).unwrap_or(0) {
                    report.warnings.push(format!(
                        "Document is {tokens} tokens, over its {}-token budget",
                        model.max_tokens
                    ));
                }
            }
        }
        report.would_persist = report.outcome.writes();
        if !report.would_persist && options.detailed {
            if mode == RefreshMode::Full && (has_sources || all_gone) {
                old = stored_grounding(model.based_on.as_ref());
            }
            report.based_on = raw_grounding(old);
        }
        if options.detailed {
            report.diff = unified_diff(&report.current_content, &report.preview_content);
        }
        report.duration_ms = elapsed_ms(started);
        Ok(Run { report, document })
    }

    #[allow(clippy::too_many_arguments)] // Shared application uses the caller's document, phase, context and report.
    async fn apply_delta_phase(
        &self,
        phase: EditPhase,
        prompt: Result<FittedPrompt>,
        doc: &mut Document,
        config: &HindsightConfig,
        ctx: &RequestContext,
        report: &mut RefreshReport,
    ) -> Result<bool> {
        match self.request_delta(phase, prompt, config, ctx, report).await {
            Ok(ops) => {
                let result = delta::apply(doc, &ops);
                let applied = ops.is_empty() || !result.applied.is_empty();
                if !applied {
                    report.outcome = RefreshOutcome::RefreshFailedDeltaNotApplied;
                    report.mode_fallback_reason = Some("delta_ops_all_skipped".into());
                }
                let aggregate = report
                    .delta_operations
                    .get_or_insert_with(DeltaOperations::default);
                aggregate.applied.extend(result.applied);
                aggregate.skipped.extend(result.skipped);
                Ok(applied)
            }
            Err(error)
                if transient(&error)
                    || matches!(
                        error,
                        Error::ProviderAuth { .. } | Error::ProviderContentPolicy
                    ) =>
            {
                Err(error)
            }
            Err(error) => {
                report.outcome = RefreshOutcome::RefreshFailedDeltaNotApplied;
                report.mode_fallback_reason = Some("delta_ops_failed".into());
                report.warnings.push(error.to_string());
                Ok(false)
            }
        }
    }

    async fn request_delta(
        &self,
        phase: EditPhase,
        user: Result<FittedPrompt>,
        config: &HindsightConfig,
        ctx: &RequestContext,
        report: &mut RefreshReport,
    ) -> Result<Vec<delta::Operation>> {
        let FittedPrompt {
            text: user,
            system_tokens,
            input_tokens,
        } = user?;
        let system = phase.system();
        let encoding = config.tokenizer_encoding;
        let budget = usize::try_from(config.reflect_max_context_tokens).unwrap_or(0);
        if system_tokens.saturating_add(input_tokens) > budget {
            return Err(Error::Upstream(
                "Structured refresh input exceeds its context budget".into(),
            ));
        }
        let schema = delta::schema()?;
        let mut correction = None;
        for attempt in 0..2 {
            let input=correction.as_ref().map_or_else(||user.clone(),|message:&String|format!("{user}\n\nThe previous response was invalid: {message}. Return a complete, valid operations array."));
            if correction.is_some() && system_tokens.saturating_add(encoding.count(&input)) > budget
            {
                return Err(Error::Upstream(
                    "Corrective refresh input exceeds its context budget".into(),
                ));
            }
            let reply = self
                .refresh_call(
                    system,
                    input,
                    Some(schema.clone()),
                    config,
                    ctx,
                    report,
                    phase.trace_scope(),
                )
                .await;
            let raw = match reply {
                Ok(raw) => raw,
                Err(Error::Upstream(message))
                    if attempt == 0 && message.contains("output limit") =>
                {
                    correction = Some("The response exceeded the output limit; produce fewer, complete operations".into());
                    continue;
                }
                Err(error) => return Err(error),
            };
            match delta::parse(&raw) {
                Ok(ops)
                    if phase != EditPhase::Retraction
                        || !ops.iter().any(delta::Operation::adds_content) =>
                {
                    return Ok(ops);
                }
                Ok(_) => {
                    correction = Some(
                        "Retraction must remove or replace existing content; additions are invalid"
                            .into(),
                    );
                }
                Err(error) => correction = Some(error.to_string()),
            }
        }
        Err(Error::Upstream(
            correction.unwrap_or_else(|| "Delta reply was invalid".into()),
        ))
    }

    async fn extract_refresh_output(
        &self,
        content: &str,
        schema: JsonObject,
        config: &HindsightConfig,
        ctx: &RequestContext,
        report: &mut RefreshReport,
    ) -> Result<Value> {
        let plan = crate::reflect::structured_schema(
            Some(schema),
            &self.cpu_slots,
            &self.structured_schemas,
        )
        .await?
        .ok_or_else(|| anyhow::anyhow!("Missing structured output schema"))??;
        let raw = self
            .refresh_call(
                crate::reflect::STRUCTURED_SYSTEM,
                plan.prompt(content),
                Some(plan.schema.clone()),
                config,
                ctx,
                report,
                "mental_model_structured_output",
            )
            .await?;
        hs_core::cpu::bounded_cpu(&self.cpu_slots, move || {
            let output: Value = serde_json::from_str(&raw).map_err(anyhow::Error::from)?;
            plan.validator.validate(&output).map_err(|error| {
                Error::Upstream(format!("Structured mental-model output: {error}"))
            })?;
            Ok(output)
        })
        .await?
    }

    #[allow(clippy::too_many_arguments)] // All calls share the request settings, trace, and bounded model permit.
    async fn refresh_call(
        &self,
        system: &str,
        user: String,
        schema: Option<schemars::Schema>,
        config: &HindsightConfig,
        ctx: &RequestContext,
        report: &mut RefreshReport,
        scope: &str,
    ) -> Result<String> {
        let slot = &self.models.mental_model_refresh;
        let model = slot.model().ok_or_else(|| {
            Error::BadRequest("Mental-model refresh requires an LLM provider".into())
        })?;
        let mut request = slot.request(user).preamble(system);
        if let Some(schema) = schema {
            request = request.output_schema(schema);
        }
        if let Some(max) = config.reflect_max_completion_tokens {
            request = request.max_tokens(u64::try_from(max).map_err(anyhow::Error::from)?);
        }
        let started = Instant::now();
        let started_at_ms = utc_now().as_millisecond();
        let timeout = Duration::from_secs(
            u64::try_from(config.reflect_wall_timeout).map_err(anyhow::Error::from)?,
        );
        let result = tokio::select! {()=ctx.cancel.cancelled()=>return Err(Error::Cancelled), result=tokio::time::timeout(timeout,async{let _permit=self.llm_slots.acquire().await.map_err(|_|Error::Cancelled)?;hs_models::llm::model_call(model, scope, request).await.map_err(hs_models::llm::classify_provider_error)})=>result.map_err(|_|Error::Overloaded("Mental model completion timed out".into()))??};
        report.trace.llm_calls.push(ReflectLlmCall {
            scope: scope.into(),
            duration_ms: elapsed_ms(started),
            started_at_ms,
        });
        report.usage.accumulate_completion(&result);
        hs_models::llm::completion_policy(&result)?;
        if let Some(error) = &result.error {
            return Err(Error::Upstream(error.clone()));
        }
        if result.finish_reason() == Some(FinishReason::Length) {
            return Err(Error::Upstream(
                "Mental model completion exceeded its output limit".into(),
            ));
        }
        let text = result.text();
        if text.len() > 16 * 1024 * 1024 {
            return Err(Error::Upstream(
                "Mental model response exceeds parsing limit".into(),
            ));
        }
        Ok(text)
    }
}

pub(super) fn refresh_not_before(
    last: Timestamp,
    interval: Option<i64>,
    config: &HindsightConfig,
) -> Result<Option<Timestamp>> {
    let interval = interval.unwrap_or(config.mental_model_min_refresh_interval_seconds);
    if interval <= 0 {
        return Ok(None);
    }
    Ok(Some(
        last.checked_add(Duration::from_secs(
            u64::try_from(interval).map_err(anyhow::Error::from)?,
        ))
        .map_err(anyhow::Error::from)?,
    ))
}

fn completion(report: &RefreshReport) -> RefreshCompletion {
    RefreshCompletion {
        mental_model_id: report.mental_model_id.clone(),
        outcome: report.outcome,
        mode_fallback_reason: report.mode_fallback_reason.clone(),
    }
}
fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
fn written(current: &str, preview: &str) -> RefreshOutcome {
    if preview.trim() == current.trim() {
        RefreshOutcome::ContentUnchanged
    } else {
        RefreshOutcome::ContentWritten
    }
}
fn transient(error: &Error) -> bool {
    match error {
        Error::Cancelled
        | Error::Replan
        | Error::Db(_)
        | Error::Overloaded(_)
        | Error::ProviderDeferred { .. } => true,
        Error::Rejected { status, .. } => transient_status(*status),
        Error::Other(error) => {
            error.downcast_ref::<Error>().is_some_and(transient)
                || error.downcast_ref::<ProviderError>().is_some_and(|error| {
                    error.provider_response_status().map_or_else(
                        || error.is_retryable(),
                        |status| transient_status(status.as_u16()),
                    )
                })
                || error
                    .downcast_ref::<reqwest::Error>()
                    .is_some_and(|error| error.is_timeout() || error.is_connect())
        }
        _ => false,
    }
}

fn transient_status(status: u16) -> bool {
    status >= 500 || matches!(status, 408 | 409 | 425 | 429)
}

fn records_failure(error: &Error) -> bool {
    !matches!(
        error,
        Error::Cancelled | Error::Replan | Error::ProviderDeferred { .. } | Error::Overloaded(_)
    )
}

fn refresh_failure_reason(error: &Error) -> &'static str {
    match error {
        Error::Other(source)
            if source
                .downcast_ref::<crate::reflect::ReflectRetrievalFailure>()
                .is_some() =>
        {
            "retrieval_failed"
        }
        Error::Upstream(message) if message.contains("ReflectNoAnswerError") => "no_answer",
        _ => "unexpected_error",
    }
}
fn audit_record(
    model: &ModelPlan,
    response: &Value,
    ctx: &RequestContext,
    started: Timestamp,
) -> AuditRecord {
    AuditRecord {
        id: Uuid::new_v4(),
        action: "mental_model_refresh".into(),
        transport: format!("{:?}", ctx.transport).to_lowercase(),
        bank_id: Some(model.bank_id.clone()),
        started_at: started,
        ended_at: Some(utc_now()),
        request: Some(json!({"mental_model_id":model.id})),
        response: Some(response.clone()),
        metadata: JsonObject::new(),
    }
}

// Retain the exact legacy JSON fields alongside a parsed memory identifier.
// The persisted response keeps its original grouped wire representation.
struct GroundedFact<'a> {
    raw: Cow<'a, Value>,
    id: Option<MemoryId>,
}
impl<'a> GroundedFact<'a> {
    #[cfg(test)]
    fn new(raw: Value) -> Self {
        Self::from_raw(Cow::Owned(raw))
    }
    fn from_raw(raw: Cow<'a, Value>) -> Self {
        let id = raw
            .get("id")
            .and_then(Value::as_str)
            .and_then(|id| Uuid::parse_str(id).ok());
        Self { raw, id }
    }
}
type Grounding<'a> = BTreeMap<String, Vec<GroundedFact<'a>>>;
fn raw_grounding(based: Grounding<'_>) -> BTreeMap<String, Vec<Value>> {
    based
        .into_iter()
        .map(|(kind, facts)| {
            (
                kind,
                facts
                    .into_iter()
                    .map(|fact| fact.raw.into_owned())
                    .collect(),
            )
        })
        .collect()
}
fn stored_grounding(based_on: Option<&Value>) -> Grounding<'_> {
    based_on
        .and_then(Value::as_object)
        .map_or_default(|groups| {
            groups
                .iter()
                .filter_map(|(kind, items)| {
                    items.as_array().map(|items| {
                        (
                            kind.clone(),
                            items
                                .iter()
                                .map(|raw| GroundedFact::from_raw(Cow::Borrowed(raw)))
                                .collect(),
                        )
                    })
                })
                .collect()
        })
}
fn grounding(based: Option<BasedOn>) -> Grounding<'static> {
    let mut groups = Grounding::new();
    if let Some(BasedOn {
        memories,
        mental_models,
        directives,
    }) = based
    {
        // Reflect serializes all six grounding categories, including empty
        // arrays; a refresh that skips Reflect still has an empty map.
        groups.extend(
            [
                "world",
                "experience",
                "opinion",
                "observation",
                "mental-models",
                "directives",
            ]
            .map(|kind| (kind.to_owned(), Vec::new())),
        );
        for fact in memories {
            let mut raw = json!({"id":fact.id,"type":fact.fact_type,"occurred_start":fact.occurred_start,"occurred_end":fact.occurred_end,"mentioned_at":fact.mentioned_at});
            raw["text"] = Value::String(fact.text);
            raw["context"] = fact.context.map_or(Value::Null, Value::String);
            groups
                .entry(fact.fact_type.as_str().into())
                .or_default()
                .push(GroundedFact {
                    raw: Cow::Owned(raw),
                    id: Some(fact.id),
                });
        }
        for model in mental_models {
            let id = Uuid::parse_str(&model.id).ok();
            let mut raw = json!({"type":"mental-models"});
            raw["id"] = Value::String(model.id);
            raw["text"] = Value::String(model.text);
            raw["context"] = model.context.map_or(Value::Null, Value::String);
            groups
                .entry("mental-models".into())
                .or_default()
                .push(GroundedFact {
                    raw: Cow::Owned(raw),
                    id,
                });
        }
        for dir in directives {
            let mut raw = json!({"id":dir.id,"type":"directives","context":null});
            raw["text"] = Value::String(dir.content);
            groups
                .entry("directives".into())
                .or_default()
                .push(GroundedFact::from_raw(Cow::Owned(raw)));
        }
    }
    groups
}
fn retrieved(response: &ReflectResponse) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    if let Some(trace) = &response.trace {
        for call in &trace.tool_calls {
            if let Some(out) = &call.output {
                for key in ["memories", "observations", "mental_models"] {
                    if let Some(items) = out.get(key).and_then(Value::as_array) {
                        for item in items {
                            let kind = item
                                .get("type")
                                .or_else(|| item.get("fact_type"))
                                .and_then(Value::as_str)
                                .unwrap_or(key);
                            *counts.entry(kind.to_owned()).or_default() += 1;
                        }
                    }
                }
            }
        }
    }
    counts
}
fn flatten<'a, 'b>(based: &'a Grounding<'b>) -> impl Iterator<Item = &'a GroundedFact<'b>> {
    based.values().flatten()
}
fn merge_grounding<'a>(
    mut old: Grounding<'a>,
    new: Grounding<'a>,
    removed: &HashSet<MemoryId>,
) -> Grounding<'a> {
    for entries in old.values_mut() {
        entries.retain(|fact| fact.id.is_none_or(|id| !removed.contains(&id)));
    }
    for (kind, items) in new {
        let entries = old.entry(kind).or_default();
        let mut positions = HashMap::with_capacity(entries.len() + items.len());
        for (index, entry) in entries.iter().enumerate() {
            if let Some(id) = entry.raw.get("id").and_then(Value::as_str) {
                positions.entry(id.to_owned()).or_insert(index);
            }
        }
        for item in items {
            if item.id.is_some_and(|id| removed.contains(&id)) {
                continue;
            }
            let position = match item.raw.get("id") {
                Some(Value::String(id)) => {
                    Some(*positions.entry(id.clone()).or_insert(entries.len()))
                }
                // Preserve the previous comparison for malformed legacy non-string IDs.
                Some(id) => entries.iter().position(|old| old.raw.get("id") == Some(id)),
                None => None,
            };
            if let Some(index) = position.filter(|&index| index < entries.len()) {
                entries[index] = item;
            } else {
                entries.push(item);
            }
        }
    }
    old
}
fn retraction_report<'a>(
    removed: &HashSet<MemoryId>,
    retracted: impl IntoIterator<Item = &'a Value>,
    applied: bool,
    reason: Option<String>,
) -> RetractionReport {
    let mut ids: Vec<_> = removed.iter().copied().collect();
    ids.sort_unstable();
    let texts = retracted
        .into_iter()
        .filter_map(|fact| fact.get("text").and_then(Value::as_str).map(str::to_owned))
        .collect();
    RetractionReport {
        fact_ids: ids,
        fact_texts: texts,
        applied,
        deferred_reason: reason,
    }
}
struct FactLine {
    header: String,
    text: String,
}
fn prepare_facts(items: &[&Value], config: &HindsightConfig) -> Vec<FactLine> {
    let zone = jiff::tz::TimeZone::get(&config.default_timezone).unwrap_or(jiff::tz::TimeZone::UTC);
    items
        .iter()
        .map(|fact| {
            let mut text = String::new();
            let raw = fact
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .replace('\n', " ");
            let kind = fact.get("type").and_then(Value::as_str).unwrap_or_default();
            let id = fact.get("id").and_then(Value::as_str).unwrap_or_default();
            let date = |key: &str| {
                fact.get(key)
                    .and_then(Value::as_str)
                    .and_then(|value| value.parse::<Timestamp>().ok())
                    .map(|value| {
                        value
                            .to_zoned_datetime(zone.clone())
                            .strftime("%Y-%m-%d %H:%M")
                            .to_string()
                    })
            };
            let start = date("occurred_start");
            let end = date("occurred_end");
            let mentioned = date("mentioned_at");
            let _ = write!(text, "- [{kind}:{id}]");
            if let Some(start) = start {
                let _ = write!(text, " (occurred {start}");
                if let Some(end) = end.filter(|end| end != &start) {
                    let _ = write!(text, " to {end}");
                }
                text.push(')');
            }
            if let Some(mentioned) = mentioned {
                let _ = write!(text, " (mentioned {mentioned})");
            }
            FactLine {
                header: text,
                text: raw,
            }
        })
        .collect()
}
fn fact_lines(items: &[FactLine], config: &HindsightConfig, max_text: usize) -> String {
    render_fact_lines(items, |_, fact| {
        if max_text == usize::MAX {
            fact.text.as_str()
        } else {
            config.tokenizer_encoding.truncate(&fact.text, max_text)
        }
    })
}
fn render_fact_lines<'a>(
    items: &'a [FactLine],
    short: impl Fn(usize, &'a FactLine) -> &'a str,
) -> String {
    let mut text = String::new();
    for (index, fact) in items.iter().enumerate() {
        text.push_str(&fact.header);
        let short = short(index, fact);
        let _ = writeln!(
            text,
            " {short}{}",
            if short.len() < fact.text.len() {
                " …"
            } else {
                ""
            }
        );
    }
    text
}
fn delta_prompt(
    model: &ModelPlan,
    doc: &Document,
    based: &Grounding<'_>,
    config: &HindsightConfig,
) -> Result<FittedPrompt> {
    let tokens = config.tokenizer_encoding.count(&doc.render());
    let target = (i64::from(model.max_tokens) * 3 / 2).max(2048);
    let document_json = serde_json::to_string(doc).map_err(anyhow::Error::from)?;
    let render = |facts: &str| {
        format!(
            "## Topic\n{}\n\n## CURRENT DOCUMENT (apply ops to this; copy section and block ids from it verbatim)\n```json\n{}\n```\n\n## SUPPORTING FACTS (recorded since last refresh — integrate what the document does not already say)\n{}\n## Document budget\nDocument is ~{tokens} tokens against a budget of {}. Reclaim space by removing superseded or duplicated content.\n## Output budget\nReturn valid operations JSON within ~{target} tokens.\n## Task\nIntegrate the supporting facts. Preserve unchanged sections. Re-read the opening summary and every block for stale values; use the latest dated event for current state.",
            model.source_query, document_json, facts, model.max_tokens
        )
    };
    fit_facts(
        prompts::STRUCTURED_DELTA_SYSTEM_PROMPT,
        &flatten(based)
            .map(|fact| fact.raw.as_ref())
            .collect::<Vec<_>>(),
        config,
        render,
    )
}
fn retraction_prompt(
    model: &ModelPlan,
    doc: &Document,
    retracted: &[&Value],
    surviving: &[&Value],
    config: &HindsightConfig,
) -> Result<FittedPrompt> {
    let document_json = serde_json::to_string(doc).map_err(anyhow::Error::from)?;
    let removed_text = fact_lines(&prepare_facts(retracted, config), config, usize::MAX);
    let render = |facts: &str| {
        format!(
            "## Topic\n{}\n\n## CURRENT DOCUMENT (apply ops to this; reference section ids as listed)\n```json\n{}\n```\n\n## STILL-SUPPORTED FACTS (these remain valid — do not remove content resting on them)\n{}\n## RETRACTED FACTS (no longer in the memory bank — remove content resting on these)\n{}\n## Task\nRemove only content resting on retracted facts. Return valid operations JSON.",
            model.source_query, document_json, facts, removed_text
        )
    };
    fit_facts(
        prompts::STRUCTURED_RETRACTION_SYSTEM_PROMPT,
        surviving,
        config,
        render,
    )
}
// D-087: retain the entire editable document and every fact identifier. Shorten
// fact text evenly only when needed; never truncate structured JSON or retracted evidence.
fn fit_facts(
    system: &str,
    facts: &[&Value],
    config: &HindsightConfig,
    render: impl Fn(&str) -> String,
) -> Result<FittedPrompt> {
    let encoding = config.tokenizer_encoding;
    let system_tokens = encoding.count(system);
    let budget = usize::try_from(config.reflect_max_context_tokens)
        .unwrap_or(0)
        .saturating_sub(system_tokens)
        .saturating_sub(128);
    let lines = prepare_facts(facts, config);
    let full = render(&fact_lines(&lines, config, usize::MAX));
    if let Some(input_tokens) = encoding.count_at_most(&full, budget) {
        return Ok(FittedPrompt {
            text: full,
            system_tokens,
            input_tokens,
        });
    }
    let framing = render(&fact_lines(&lines, config, 0));
    let base = encoding.count(&framing);
    if base >= budget || facts.is_empty() {
        return Err(Error::Upstream(
            "Structured document and mandatory evidence exceed the refresh context budget".into(),
        ));
    }
    let mut per_fact = (budget - base) / facts.len();
    if per_fact == 0 {
        return Err(Error::Upstream(
            "Insufficient refresh context budget for every supporting fact".into(),
        ));
    }
    let prepared = lines
        .iter()
        .map(|fact| encoding.prepare_truncation(&fact.text, per_fact))
        .collect::<Vec<_>>();
    while per_fact > 0 {
        let prompt = render(&render_fact_lines(&lines, |index, _| {
            prepared[index].truncate(per_fact)
        }));
        if let Some(input_tokens) = encoding.count_at_most(&prompt, budget) {
            return Ok(FittedPrompt {
                text: prompt,
                system_tokens,
                input_tokens,
            });
        }
        per_fact /= 2;
    }
    Err(Error::Upstream(
        "Insufficient refresh context budget for every supporting fact".into(),
    ))
}
fn strip_citations(doc: &mut Document, ids: &HashSet<MemoryId>) {
    if ids.is_empty() {
        return;
    }
    for section in &mut doc.sections {
        for block in &mut section.blocks {
            if let Cow::Owned(text) = prune_citations(&block.text, ids) {
                block.text = text;
            }
        }
        section.blocks.retain(|block| !block.text.trim().is_empty());
    }
}

static CITATION_UUID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}").expect("constant UUID pattern")
});
fn prune_citations<'a>(text: &'a str, ids: &HashSet<MemoryId>) -> Cow<'a, str> {
    // The full cleanup has special handling for legacy marker characters. Keep
    // that path when present, and only skip blocks with no relevant UUID at all.
    if !text.contains('\x1e')
        && !CITATION_UUID
            .find_iter(text)
            .any(|m| Uuid::parse_str(m.as_str()).is_ok_and(|id| ids.contains(&id)))
    {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(drop_citations(text, ids))
    }
}
fn drop_citations(text: &str, ids: &HashSet<MemoryId>) -> String {
    static LINK: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\[([^\[\]\n]*)\]\(([^()\n]*)\)").expect("constant link pattern")
    });
    static BEFORE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[ \t]*[,;][ \t]*\x1e").expect("constant citation separator"));
    static AFTER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?m)(^|[\[(])[ \t]*\x1e[ \t]*[,;][ \t]*").expect("constant citation separator")
    });
    static GROUP: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?:\[[ \t\x1e]*\x1e[ \t\x1e]*\]|\([ \t\x1e]*\x1e[ \t\x1e]*\)|`\x1e`)")
            .expect("constant empty citation group")
    });
    static LINE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?m)^[ \t]*(?:[-*+>]|\d+[.)])?[ \t]*\x1e+[ \t]*(?:\n|$)")
            .expect("constant empty citation line")
    });
    static GAP: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[ \t]*\x1e+").expect("constant citation gap"));
    let is_word = |ch: char| ch.is_alphanumeric() || matches!(ch, '_' | '-');
    let matches = |haystack: &str, m: regex::Match<'_>| {
        !haystack[..m.start()]
            .chars()
            .next_back()
            .is_some_and(is_word)
            && !haystack[m.end()..].chars().next().is_some_and(is_word)
            && Uuid::parse_str(m.as_str()).is_ok_and(|id| ids.contains(&id))
    };
    let links = LINK.replace_all(text, |caps: &Captures<'_>| {
        let target = &caps[2];
        if CITATION_UUID.find_iter(target).any(|m| matches(target, m)) {
            caps[1].to_owned()
        } else {
            caps[0].to_owned()
        }
    });
    let mut marked = CITATION_UUID
        .replace_all(&links, |caps: &Captures<'_>| {
            let m = caps.get(0).expect("complete match");
            if matches(&links, m) {
                "\x1e".into()
            } else {
                m.as_str().to_owned()
            }
        })
        .into_owned();
    if !marked.contains('\x1e') {
        return marked;
    }
    marked = BEFORE.replace_all(&marked, "\x1e").into_owned();
    marked = AFTER.replace_all(&marked, "${1}\x1e").into_owned();
    loop {
        let tidied = GROUP.replace_all(&marked, "\x1e");
        if tidied == marked {
            break;
        }
        marked = tidied.into_owned();
    }
    marked = LINE.replace_all(&marked, "").into_owned();
    GAP.replace_all(&marked, "").into_owned()
}
fn unified_diff(old: &str, new: &str) -> String {
    if old == new {
        return String::new();
    }
    let left: Vec<_> = old.lines().collect();
    let right: Vec<_> = new.lines().collect();
    let mut diff = format!(
        "--- current\n+++ preview\n@@ -{},{} +{},{} @@\n",
        usize::from(!left.is_empty()),
        left.len(),
        usize::from(!right.is_empty()),
        right.len()
    );
    for line in left {
        let _ = writeln!(diff, "-{line}");
    }
    for line in right {
        let _ = writeln!(diff, "+{line}");
    }
    diff.trim_end_matches('\n').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_retry_history_distinguishes_temporary_remote_failures_from_deferrals() {
        for (status, retryable) in [
            (400, false),
            (401, false),
            (408, true),
            (409, true),
            (425, true),
            (429, true),
            (503, true),
        ] {
            let error = Error::Rejected {
                status,
                reason: "fixture".into(),
            };
            assert_eq!(transient(&error), retryable);
            let wrapped = Error::Other(anyhow::Error::new(error).context("retrieval"));
            assert_eq!(transient(&wrapped), retryable);
            assert!(records_failure(&wrapped));
        }
        for error in [
            Error::Cancelled,
            Error::Replan,
            Error::ProviderDeferred {
                retry_after: Duration::from_secs(1),
                reason: "deferred".into(),
                source: anyhow::anyhow!("quota"),
            },
        ] {
            assert!(transient(&error));
            assert!(!records_failure(&error));
        }
        assert!(!transient(&Error::ProviderContentPolicy));
        assert!(records_failure(&Error::ProviderContentPolicy));
    }
    fn legacy_merge(
        mut old: Vec<Value>,
        new: Vec<Value>,
        removed: &HashSet<MemoryId>,
    ) -> Vec<Value> {
        let id = |fact: &Value| {
            fact.get("id")
                .and_then(Value::as_str)
                .and_then(|id| Uuid::parse_str(id).ok())
        };
        old.retain(|fact| id(fact).is_none_or(|id| !removed.contains(&id)));
        for fact in new {
            if id(&fact).is_some_and(|id| removed.contains(&id)) {
                continue;
            }
            if let Some(index) = fact.get("id").and_then(|id| {
                old.iter()
                    .position(|previous| previous.get("id") == Some(id))
            }) {
                old[index] = fact;
            } else {
                old.push(fact);
            }
        }
        old
    }
    fn typed_facts(values: Vec<Value>) -> Grounding<'static> {
        Grounding::from([(
            "world".into(),
            values.into_iter().map(GroundedFact::new).collect(),
        )])
    }
    #[test]
    fn reflect_grounding_includes_empty_categories_but_skipped_reflect_does_not() {
        let based_on = raw_grounding(grounding(Some(BasedOn::default())));
        assert_eq!(
            serde_json::to_value(based_on).unwrap(),
            json!({
                "world":[], "experience":[], "opinion":[], "observation":[], "mental-models":[], "directives":[]
            })
        );
        assert!(grounding(None).is_empty());
    }
    #[test]
    fn indexed_grounding_preserves_first_match_and_legacy_ids() {
        let live = Uuid::new_v4();
        let removed = Uuid::new_v4();
        let old = vec![
            json!({"id":live,"text":"first"}),
            json!({"id":live,"text":"duplicate"}),
            json!({"id":removed}),
            json!({"id":42,"text":"old"}),
            json!({"text":"missing"}),
        ];
        let new = vec![
            json!({"id":live,"text":"updated"}),
            json!({"id":removed}),
            json!({"id":42,"text":"new"}),
            json!({"text":"new no id"}),
            json!({"id":"page"}),
        ];
        let removed = HashSet::from([removed]);
        let expected = legacy_merge(old.clone(), new.clone(), &removed);
        let result = raw_grounding(merge_grounding(
            typed_facts(old),
            typed_facts(new),
            &removed,
        ));
        assert_eq!(result["world"], expected);
    }
    #[test]
    #[ignore = "paired release-mode grounding merge benchmark"]
    fn benchmark_indexed_grounding_merge() {
        let values = (0..6000)
            .map(|i| json!({"id":Uuid::from_u128(i),"text":format!("Evidence {i}")}))
            .collect::<Vec<_>>();
        let additions = (2500..8500)
            .map(|i| json!({"id":Uuid::from_u128(i),"text":format!("New evidence {i}")}))
            .collect::<Vec<_>>();
        let removed = HashSet::from([Uuid::from_u128(10), Uuid::from_u128(3000)]);
        let baseline_old = values.clone();
        let baseline_new = additions.clone();
        let start = Instant::now();
        let expected = legacy_merge(baseline_old, baseline_new, &removed);
        let scalar = start.elapsed();
        let start = Instant::now();
        let result = raw_grounding(merge_grounding(
            typed_facts(values),
            typed_facts(additions),
            &removed,
        ));
        let indexed = start.elapsed();
        assert_eq!(result["world"], expected);
        eprintln!(
            "grounding 6000+6000: scalar {scalar:?}, indexed including typed decoding {indexed:?}"
        );
    }
    #[test]
    #[ignore = "paired release-mode fact prompt preparation benchmark"]
    fn benchmark_prepared_fact_lines() {
        let config = HindsightConfig::default();
        let facts=(0..800).map(|i|json!({"id":Uuid::from_u128(i),"type":"world","text":"Text for a memory. ".repeat(40),"occurred_start":"2024-01-02T12:00:00Z","occurred_end":"2024-01-03T12:00:00Z","mentioned_at":"2024-02-01T00:00:00Z"})).collect::<Vec<_>>();
        let refs = facts.iter().collect::<Vec<_>>();
        let limits = [usize::MAX, 0, 96, 48, 24, 12];
        // Initialize the shared tokenizer before timing either path.
        let _ = config.tokenizer_encoding.count("warm up");
        let start = Instant::now();
        let expected =
            limits.map(|limit| fact_lines(&prepare_facts(&refs, &config), &config, limit));
        let repeated = start.elapsed();
        let start = Instant::now();
        let lines = prepare_facts(&refs, &config);
        let actual = limits.map(|limit| fact_lines(&lines, &config, limit));
        let prepared = start.elapsed();
        assert_eq!(actual, expected);
        eprintln!("800 facts, 6 fitting passes: repeated {repeated:?}, prepared {prepared:?}");
    }

    #[test]
    #[ignore = "paired release-mode cached tokenizer benchmark"]
    fn benchmark_cached_fact_truncation() {
        let config = HindsightConfig::default();
        let source = (0..800).map(|i| json!({"id":i.to_string(),"type":"world","text":format!("Text with unicode café 中文 🌍, punctuation {i}. ").repeat(90)})).collect::<Vec<_>>();
        let refs = source.iter().collect::<Vec<_>>();
        let lines = prepare_facts(&refs, &config);
        let encoding = config.tokenizer_encoding;
        let _ = encoding.count("warm up");
        let limits = [192, 96, 48, 24, 12];
        let start = Instant::now();
        let expected = limits.map(|limit| fact_lines(&lines, &config, limit));
        let baseline = start.elapsed();
        let start = Instant::now();
        let prepared = lines
            .iter()
            .map(|fact| encoding.prepare_truncation(&fact.text, limits[0]))
            .collect::<Vec<_>>();
        let actual = limits
            .map(|limit| render_fact_lines(&lines, |index, _| prepared[index].truncate(limit)));
        let cached = start.elapsed();
        assert_eq!(expected, actual);
        eprintln!(
            "800 Unicode facts, five decreasing caps: baseline {baseline:?}, cached {cached:?}"
        );
    }

    #[test]
    fn prompt_fitting_preserves_all_fact_ids_and_rejects_irreducible_context() {
        let config = HindsightConfig {
            reflect_max_context_tokens: 512,
            ..Default::default()
        };
        let first = json!({"id":"first","type":"world","text":"A long supporting fact. ".repeat(500),"mentioned_at":"2024-01-01T00:00:00Z"});
        let second =
            json!({"id":"second","type":"experience","text":"Separate evidence. ".repeat(500)});
        let facts = [&first, &second];
        let prompt = fit_facts("system", &facts, &config, |facts| {
            format!("Complete document\n{facts}")
        })
        .unwrap();
        assert!(prompt.text.contains("Complete document"));
        assert!(
            prompt.text.contains("[world:first]") && prompt.text.contains("[experience:second]")
        );
        assert!(prompt.text.contains('…'));
        assert!(config.tokenizer_encoding.count(&prompt.text) < 512);
        assert!(
            fit_facts("system", &facts, &config, |facts| format!(
                "{}{facts}",
                "Mandatory document text. ".repeat(500)
            ))
            .is_err()
        );
    }

    #[test]
    fn sparse_citation_pruning_matches_full_cleanup() {
        let id = Uuid::new_v4();
        let ids = HashSet::from([id]);
        let unrelated = Uuid::new_v4();
        for text in [
            "Unaffected text 🌍".into(),
            format!("Unrelated [{unrelated}]"),
            format!("Evidence [{id}, {unrelated}] and [link](/memory/{id})"),
            format!("prefix{id} suffix"),
            "legacy \x1e marker".into(),
        ] {
            assert_eq!(prune_citations(&text, &ids), drop_citations(&text, &ids));
        }
        assert!(matches!(
            prune_citations("plain block", &ids),
            Cow::Borrowed(_)
        ));
    }
    #[test]
    #[ignore = "paired release-mode citation pruning benchmark"]
    fn benchmark_sparse_citation_pruning() {
        let dead = Uuid::from_u128(1);
        let ids = HashSet::from([dead]);
        let texts = (0..5000)
            .map(|i| {
                format!(
                    "{}{}",
                    "Long supporting text with Unicode café 中文. ".repeat(30),
                    if i % 100 == 0 {
                        format!(" [{dead}]")
                    } else {
                        format!(" [{}]", Uuid::from_u128(i + 2))
                    }
                )
            })
            .collect::<Vec<_>>();
        let _ = drop_citations("warmup", &ids);
        let start = Instant::now();
        let expected = texts
            .iter()
            .map(|text| drop_citations(text, &ids))
            .collect::<Vec<_>>();
        let baseline = start.elapsed();
        let start = Instant::now();
        let actual = texts
            .iter()
            .map(|text| prune_citations(text, &ids))
            .collect::<Vec<_>>();
        let optimized = start.elapsed();
        assert_eq!(
            expected,
            actual.iter().map(AsRef::as_ref).collect::<Vec<_>>()
        );
        eprintln!("5000 blocks, 50 retractions: full cleanup {baseline:?}, sparse {optimized:?}");
    }

    #[test]
    fn retractions_remove_only_exact_citations_and_keep_link_labels() {
        let dead: Uuid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa".parse().unwrap();
        let live = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb";
        let text = format!(
            "Claim [{live}, {dead}]. [Label](/memory/{dead}) and `{dead}`. Keep prefix{dead} and unrelated (text).\n- {dead}"
        );
        let actual = drop_citations(&text, &HashSet::from([dead]));
        assert_eq!(
            actual,
            format!("Claim [{live}]. Label and. Keep prefix{dead} and unrelated (text).\n")
        );
    }
}
