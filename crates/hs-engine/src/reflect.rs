//! Read-only reflect over bank memories, observations and curated pages.
mod evidence;
mod history;
mod prompt;
mod protocol;
mod tools;
mod types;

pub use types::*;

use std::{
    collections::HashSet,
    fmt::Write as _,
    sync::Arc,
    time::{Duration, Instant},
};

use futures_util::{StreamExt, future::try_join_all, stream::FuturesUnordered};
use hs_core::{
    Error, RequestContext, Result, config::HindsightConfig, cpu::bounded_cpu_if_large,
    tokens::Encoding, types::FactType,
};
use hs_models::llm::{
    Completion, CompletionRequest, CompletionResponse, DynModel, Message, ModelSlot,
};
use hs_store::BankDefaults;
use jiff::{Timestamp, tz::TimeZone};
use schemars::Schema;
use serde_json::{Value, json};

use self::{
    evidence::{Evidence, PrimaryRows},
    history::{TurnBuilder, TurnText},
    prompt::{Availability, Prompts},
    protocol::{Call, ToolName, Turns, into_reply_text},
    tools::{Limits, Tools},
};
use crate::{
    MemoryEngine, engine::positive, prompts::reflect as reference, recall::requested_filter,
};

/// A provider-free Reflect request and the named sections of its system prompt.
pub struct ReflectPromptPreview {
    pub system: String,
    pub user: String,
    pub bank_identity: String,
    pub disposition: String,
    pub directives: String,
}

/// Render the real default Reflect prompt with all retrieval tools represented.
/// # Errors
/// Returns an error for an invalid resolved timezone.
pub fn render_prompt_preview(
    config: &HindsightConfig,
    profile: &hs_core::config::BankProfile,
    directives: Vec<DirectiveEvidence>,
    now: Timestamp,
) -> Result<ReflectPromptPreview> {
    let request = ReflectRequest {
        query: "«the question being asked»".into(),
        ..Default::default()
    };
    let zone = TimeZone::get(&config.default_timezone)
        .map_err(|_| Error::BadRequest("Invalid bank timezone".into()))?;
    let prompts = Prompts::new(
        &request,
        profile,
        directives,
        config.llm_output_language.as_deref(),
        &zone,
        now,
        Availability {
            pages: true,
            observations: true,
            recall: true,
            expand: config.store_document_text,
        },
    );
    Ok(ReflectPromptPreview {
        system: prompts.system(),
        user: prompts.user(),
        bank_identity: format!("## Memory Bank: {}", prompts.name()),
        disposition: prompts.disposition(true),
        directives: prompts.directives_section().trim().to_owned(),
    })
}

#[derive(Default)]
struct ReflectInputs<'a> {
    config: Option<&'a HindsightConfig>,
    tags: Option<&'a hs_store::tags::TagFilter>,
    bank_identity: Option<uuid::Uuid>,
    directives_only: bool,
    session_abstain: bool,
}

impl MemoryEngine {
    /// Reflect using the configured LLM, bank profile, directives and bounded
    /// read-only retrieval tools.
    ///
    /// # Errors
    /// Returns invalid input/configuration, cancellation, storage, timeout or
    /// model/tool failures. A failed structured extraction is reported separately
    /// on an otherwise successful response.
    pub async fn reflect(
        &self,
        bank: &str,
        request: ReflectRequest,
        ctx: &RequestContext,
    ) -> Result<ReflectResponse> {
        self.reflect_with_inputs(bank, request, ctx, ReflectInputs::default())
            .await
    }

    /// Reflect with the configuration already resolved for the current request.
    /// When `directives_only` is set without full evidence, the returned evidence
    /// contains the applied directives and omits memory and page citations.
    ///
    /// # Errors
    /// Returns the same errors as reflect.
    pub async fn reflect_with_config(
        &self,
        bank: &str,
        request: ReflectRequest,
        ctx: &RequestContext,
        config: &HindsightConfig,
        directives_only: bool,
    ) -> Result<ReflectResponse> {
        self.reflect_with_inputs(
            bank,
            request,
            ctx,
            ReflectInputs {
                config: Some(config),
                directives_only,
                ..ReflectInputs::default()
            },
        )
        .await
    }

    // A refresh has already resolved bank configuration and the exact tag
    // vocabulary used to establish its evidence cutoff. Use that same scope.
    pub(crate) async fn reflect_resolved(
        &self,
        bank: &str,
        request: ReflectRequest,
        ctx: &RequestContext,
        config: &HindsightConfig,
        tags: &hs_store::tags::TagFilter,
        bank_identity: uuid::Uuid,
    ) -> Result<ReflectResponse> {
        self.reflect_with_inputs(
            bank,
            request,
            ctx,
            ReflectInputs {
                config: Some(config),
                tags: Some(tags),
                bank_identity: Some(bank_identity),
                directives_only: false,
                ..ReflectInputs::default()
            },
        )
        .await
    }
    /// Internal session watcher: a valid empty terminal answer is silence.
    /// D-107: the regular reflect agent is reused until public decision
    /// orchestration is implemented (D-083).
    pub(crate) async fn reflect_session(
        &self,
        bank: &str,
        request: ReflectRequest,
        ctx: &RequestContext,
    ) -> Result<ReflectResponse> {
        self.reflect_with_inputs(
            bank,
            request,
            ctx,
            ReflectInputs {
                session_abstain: true,
                ..Default::default()
            },
        )
        .await
    }

    async fn reflect_with_inputs(
        &self,
        bank: &str,
        mut request: ReflectRequest,
        ctx: &RequestContext,
        inputs: ReflectInputs<'_>,
    ) -> Result<ReflectResponse> {
        let telemetry_context = self.context(ctx);
        self.operation_trace(bank, "reflect", &telemetry_context)
            .with_budget(request.budget,None)
            .run(&telemetry_context, Box::pin(async {
        let mut ctx = self.context(ctx);
        self.resolve_access(bank, "reflect", &mut ctx).await?;
        if let Some(validator) = self.validator()
            && !ctx.internal
            && !ctx.sub_operation
            && let Some(filter) = validator
                .validate_reflect(
                    crate::ext::BankAccess {
                        bank,
                        operation: "reflect",
                        ctx: &ctx,
                    },
                    &request,
                )
                .await
                .accepted()?
        {
            request.tags = Some(filter.tags);
            request.tags_match = filter.mode;
            request.tag_groups = Some(filter.groups);
        }
        if request.apply_all_directives && ctx.has_read_scope() {
            request.apply_all_directives = false;
        }
        if inputs.tags.is_none() && ctx.has_read_scope() {
            request
                .tag_groups
                .get_or_insert_with(Vec::new)
                .extend(ctx.tag_scope.iter().cloned());
        }

        ctx.check_cancelled()?;
        let timeout = Duration::from_secs(
            u64::try_from(positive(
                self.config.reflect_wall_timeout,
                "REFLECT_WALL_TIMEOUT",
            )?)
            .map_err(anyhow::Error::from)?,
        );
        let result = tokio::select! {
            () = ctx.cancel.cancelled() => Err(Error::Cancelled),
            result = tokio::time::timeout(timeout, self.reflect_inner(bank, request, &ctx, inputs)) => {
                result.map_err(|_| Error::Upstream("Reflect exceeded its wall-clock timeout".into()))?
            }
        };
        if let (Some(validator), Ok(response)) = (self.validator(), &result)
            && !ctx.internal
            && !ctx.sub_operation
        {
            self.post(|| {
                let validator = validator.clone();
                let ctx = ctx.clone();
                let bank = bank.to_owned();
                let response = response.clone();
                async move {
                    validator
                        .on_reflect_complete(
                            crate::ext::BankAccess {
                                bank: &bank,
                                operation: "reflect",
                                ctx: &ctx,
                            },
                            &response,
                        )
                        .await
                }
            })
            .await;
        }
        result
            })).await
    }

    #[allow(clippy::too_many_lines)] // Shared resolved inputs and the single Reflect execution flow.
    async fn reflect_inner(
        &self,
        bank: &str,
        mut request: ReflectRequest,
        ctx: &RequestContext,
        inputs: ReflectInputs<'_>,
    ) -> Result<ReflectResponse> {
        validate(&request, inputs.session_abstain)?;
        let structured = structured_schema(
            request.response_schema.take(),
            &self.cpu_slots,
            &self.structured_schemas,
        )
        .await?;
        let request = &request;
        let schema = self.schema(ctx)?;
        let owned_config;
        let (config, profile) = if let Some(config) = inputs.config {
            (
                config,
                self.store
                    .get_bank_profile_with_identity(&schema, bank, inputs.bank_identity)
                    .await?,
            )
        } else {
            let (config, profile) = tokio::try_join!(
                self.resolver.resolve(bank, ctx),
                self.store.get_bank_profile(&schema, bank)
            )?;
            owned_config = config;
            (&*owned_config, profile)
        };
        let slot = if request.answer_as_document {
            &self.models.mental_model_refresh
        } else {
            &self.models.reflect
        };
        let model = slot
            .model()
            .ok_or_else(|| Error::BadRequest("Reflect requires an LLM provider".into()))?;
        let profile = if let Some(profile) = profile {
            profile
        } else if inputs.bank_identity.is_some() {
            // A stale refresh must neither recreate a deleted bank nor read a
            // new bank that happens to reuse its name.
            return Err(Error::Replan);
        } else {
            let (row, created) = self
                .store
                .ensure_bank(&schema, bank, &BankDefaults::default())
                .await?;
            self.apply_default_bank_resources(bank, created.then_some(row.internal_id), ctx)
                .await;
            hs_core::config::BankProfile::from_bank(&row)
        };
        let profile = profile.apply_config(config);
        let mut filter = requested_filter(
            request.tags.as_deref(),
            request.tags_match,
            request.tag_groups.as_deref(),
            request.created_after,
            request.created_before,
        );
        if let Some(tags) = inputs.tags {
            filter.tags = tags.clone();
        } else {
            filter = self.resolve_recall_filter(&schema, bank, filter).await?;
        }
        let tags = &filter.tags;
        let fact_types = request.fact_types();
        let recall_types = request.recall_fact_types();
        let observations =
            config.enable_observations && fact_types.contains(&FactType::Observation);
        let (directives, state) = tokio::try_join!(
            self.store
                .reflect_directives(&schema, bank, tags, request.apply_all_directives),
            self.store.reflect_tool_state(
                &schema,
                bank,
                tags,
                (!request.exclude_mental_models).then_some(&[][..]),
                observations,
            ),
        )?;
        let directives: Vec<_> = directives
            .into_iter()
            .map(DirectiveEvidence::from)
            .collect();
        let available = Availability {
            pages: state.pages,
            observations,
            recall: !recall_types.is_empty()
                || (!request.abstain
                    && config.enable_kb
                    && config
                        .knowledge_banks
                        .as_ref()
                        .is_some_and(|banks| !banks.is_empty())),
            expand: config.store_document_text,
        };
        let zone = TimeZone::get(&config.default_timezone)
            .map_err(|_| Error::BadRequest("Invalid bank timezone".into()))?;
        let prompts = Prompts::new(
            request,
            &profile,
            directives,
            config.llm_output_language.as_deref(),
            &zone,
            Timestamp::now(),
            available,
        );
        let tools = Tools {
            engine: self,
            ctx,
            knowledge_vision: slot.vision().unwrap_or_else(|| {
                matches!(
                    slot.provider(),
                    hs_core::config::LlmProvider::OpenAi
                        | hs_core::config::LlmProvider::OpenAiResponses
                        | hs_core::config::LlmProvider::Anthropic
                        | hs_core::config::LlmProvider::Gemini
                        | hs_core::config::LlmProvider::VertexAi
                )
            }),
            bank,
            schema: &schema,
            config,
            request,
            filter: &filter,
            recall_types,
            queries: crate::engine::QueryAnalysis::default(),
            limits: Limits::new(request, config)?,
            pending: state.pending,
        };
        let agent = Agent::new(slot, model, config, prompts, tools).await?;
        agent.finish(structured, inputs.directives_only).await
    }
}

fn validate(request: &ReflectRequest, session_abstain: bool) -> Result<()> {
    if request.query.trim().is_empty()
        && request
            .context
            .as_deref()
            .is_none_or(|v| v.trim().is_empty())
    {
        return Err(Error::BadRequest(
            "Reflect requires a non-empty query.".into(),
        ));
    }
    positive(request.max_tokens, "max_tokens")?;
    if request.fact_types.as_ref().is_some_and(Vec::is_empty) {
        return Err(Error::BadRequest(
            "fact_types must not be empty. Use null to include all fact types.".into(),
        ));
    }
    if request.tags.is_some() && request.tag_groups.is_some() {
        return Err(Error::BadRequest(
            "tags and tag_groups are mutually exclusive".into(),
        ));
    }
    // Abstain and decision-orchestrated reflect are P1 (D-083).
    if request.abstain && !session_abstain {
        return Err(Error::BadRequest(
            "Abstain reflect requires decision-model orchestration (P1)".into(),
        ));
    }
    Ok(())
}

const MAX_SCHEMA_KEY_BYTES: usize = 32 * 1024;

pub(crate) type StructuredSchemaCache = moka::future::Cache<Arc<str>, Arc<StructuredPlan>>;

pub(crate) fn structured_schema_cache() -> StructuredSchemaCache {
    // Bound both the estimated retained schema bytes and the entry count.
    // The validator's internal allocation is not exposed by jsonschema.
    moka::future::Cache::builder()
        .max_capacity(512 * 1024)
        .weigher(|key: &Arc<str>, plan: &Arc<StructuredPlan>| {
            u32::try_from(
                (key.len()
                    .saturating_mul(4)
                    .saturating_add(plan.suffix.len()))
                .max(4096),
            )
            .unwrap_or(u32::MAX)
        })
        .build()
}

/// Bound the lookup's structural work and raw string bytes before JSON
/// serialization, then enforce the exact serialized key limit.
fn structured_key(schema: &hs_core::types::JsonObject) -> Option<Arc<str>> {
    let mut remaining = MAX_SCHEMA_KEY_BYTES;
    if !hs_core::cpu::charge_object(&mut remaining, schema) {
        return None;
    }
    let key = serde_json::to_string(schema).ok()?;
    (key.len() <= MAX_SCHEMA_KEY_BYTES).then(|| Arc::from(key))
}

#[derive(Debug)]
enum PreparationFailure {
    Request(Arc<Error>),
    Extraction(Arc<Error>),
}

// A coalesced initializer may report one failure to several callers. Keep
// invalid-schema and cancellation variants, and preserve other error sources.
fn shared_preparation_error(error: &Arc<Error>) -> Error {
    match error.as_ref() {
        Error::BadRequest(message) => Error::BadRequest(message.clone()),
        Error::Cancelled => Error::Cancelled,
        _ => Error::Other(anyhow::Error::new(error.clone())),
    }
}

pub(crate) async fn structured_schema(
    schema: Option<hs_core::types::JsonObject>,
    slots: &Arc<tokio::sync::Semaphore>,
    cache: &StructuredSchemaCache,
) -> Result<Option<PreparedExtraction>> {
    let Some(schema) = schema else {
        return Ok(None);
    };
    let Some(key) = structured_key(&schema) else {
        return prepare_structured(schema, None, slots).await.map(Some);
    };
    if let Some(plan) = cache.get(&key).await {
        return Ok(Some(Ok(plan)));
    }
    match cache
        .try_get_with(key.clone(), async {
            prepare_structured(schema, Some(key), slots)
                .await
                .map_err(|error| PreparationFailure::Request(Arc::new(error)))?
                .map_err(|error| PreparationFailure::Extraction(Arc::new(error)))
        })
        .await
    {
        Ok(plan) => Ok(Some(Ok(plan))),
        Err(failure) => match failure.as_ref() {
            PreparationFailure::Request(error) => Err(shared_preparation_error(error)),
            PreparationFailure::Extraction(error) => Ok(Some(Err(shared_preparation_error(error)))),
        },
    }
}

#[cfg(test)]
async fn structured_schema_uncoalesced(
    schema: Option<hs_core::types::JsonObject>,
    slots: &Arc<tokio::sync::Semaphore>,
    cache: &StructuredSchemaCache,
) -> Result<Option<PreparedExtraction>> {
    let Some(schema) = schema else {
        return Ok(None);
    };
    let key = structured_key(&schema);
    if let Some(key) = &key
        && let Some(plan) = cache.get(key).await
    {
        return Ok(Some(Ok(plan)));
    }
    let plan = prepare_structured(schema, key.clone(), slots).await?;
    if let (Some(key), Ok(plan)) = (key, &plan) {
        cache.insert(key, plan.clone()).await;
    }
    Ok(Some(plan))
}

async fn prepare_structured(
    schema: hs_core::types::JsonObject,
    schema_text: Option<Arc<str>>,
    slots: &Arc<tokio::sync::Semaphore>,
) -> Result<PreparedExtraction> {
    // Schema compilation can be expensive even for a compact caller schema.
    crate::engine::bounded_cpu(slots, move || {
        let schema = Value::Object(schema);
        let validator = jsonschema::validator_for(&schema)
            .map_err(|err| Error::BadRequest(format!("Invalid response_schema: {err}")))?;
        Ok(StructuredPlan::new(schema, schema_text.as_deref(), validator).map(Arc::new))
    })
    .await?
}

/// All sizing and shrinking rules share the same accumulated reasoning cost.
struct ContextBudget {
    limit: usize,
    used: usize,
}

impl ContextBudget {
    fn usable(&self) -> usize {
        self.limit.saturating_mul(9) / 10
    }
    fn turn_remaining(&self) -> Option<usize> {
        self.usable().checked_sub(self.used)?.checked_sub(1)
    }
    fn batch_ceiling(&self, calls: usize) -> usize {
        (self.limit.saturating_sub(self.used) / calls).clamp(1000, 16000)
    }
    fn remember(&mut self, user: usize, reply: usize) {
        self.used = self.used.saturating_add(user).saturating_add(reply);
    }
    fn shrink(&mut self) {
        self.limit = self.limit.saturating_mul(3) / 4;
    }
    fn pass_allowance(&self, framing: usize) -> usize {
        self.limit.saturating_sub(framing.max(self.limit / 5))
    }
}

struct ReflectCalls<'a> {
    slot: &'a ModelSlot,
    model: &'a DynModel<Completion>,
    config: &'a HindsightConfig,
    request: &'a ReflectRequest,
    slots: &'a Arc<tokio::sync::Semaphore>,
    usage: ReflectUsage,
    trace: ReflectTrace,
}

struct Agent<'a> {
    completion: ReflectCalls<'a>,
    prompts: Prompts<'a>,
    tools: Tools<'a>,
    turns: Arc<Turns>,
    history: Vec<Arc<Message>>,
    blocks: Vec<history::HistoryBlock>,
    evidence: Evidence,
    context: ContextBudget,
    iterations: usize,
    recalled: bool,
    fresh_pages: bool,
}

impl<'a> Agent<'a> {
    async fn new(
        slot: &'a ModelSlot,
        model: &'a DynModel<Completion>,
        config: &'a HindsightConfig,
        prompts: Prompts<'a>,
        tools: Tools<'a>,
    ) -> Result<Self> {
        let turns = prompts.turns()?;
        let mut system = prompts.system();
        // D-084: the same visible-length guidance used for closing synthesis
        // also accompanies an early done call. It is never a transport cap.
        system.push_str(prompts.length());
        turns.append_declarations(&mut system);
        let context_limit = positive(
            config.reflect_max_context_tokens,
            "REFLECT_MAX_CONTEXT_TOKENS",
        )?;
        let base = positive(config.reflect_max_iterations, "REFLECT_MAX_ITERATIONS")?;
        let iterations = match prompts.request.budget {
            hs_core::types::Budget::Low => (base / 2).max(1),
            hs_core::types::Budget::Mid => base,
            hs_core::types::Budget::High => base.saturating_mul(2),
        };
        let bytes = system.len();
        let encoding = config.tokenizer_encoding;
        let prepare = move || {
            let used = encoding.count(&system);
            let mut evidence = Evidence::default();
            evidence.see(&system);
            (Arc::new(Message::system(system)), used, evidence)
        };
        let (system, context_used, evidence) =
            bounded_cpu_if_large(&tools.engine.cpu_slots, bytes, prepare).await?;
        Ok(Self {
            completion: ReflectCalls {
                slot,
                model,
                config,
                request: prompts.request,
                slots: &tools.engine.cpu_slots,
                usage: ReflectUsage::default(),
                trace: ReflectTrace::default(),
            },
            prompts,
            tools,
            turns,
            history: vec![system],
            blocks: Vec::new(),
            evidence,
            context: ContextBudget {
                limit: context_limit,
                used: context_used,
            },
            iterations,
            recalled: false,
            fresh_pages: false,
        })
    }

    async fn finish(
        mut self,
        structured: Option<PreparedExtraction>,
        directives_only: bool,
    ) -> Result<ReflectResponse> {
        let (text, citation) = self.run().await?;
        let Self {
            mut completion,
            mut prompts,
            tools,
            turns,
            history,
            blocks,
            mut evidence,
            ..
        } = self;
        let based_on = if completion.request.abstain && text.trim().is_empty() {
            completion.request.include.facts.map(|_| BasedOn {
                directives: std::mem::take(&mut prompts.directives),
                ..Default::default()
            })
        } else if completion.request.include.facts.is_some() {
            Some(evidence.based_on(citation.as_ref(), std::mem::take(&mut prompts.directives)))
        } else if directives_only {
            Some(BasedOn {
                directives: std::mem::take(&mut prompts.directives),
                ..Default::default()
            })
        } else {
            None
        };
        // Post-processing needs only reverse handle resolution and the UUID
        // allowlist. Release all other reasoning and uncited payloads now.
        drop((citation, prompts, tools, turns, history, blocks));
        let (ids, seen) = evidence.into_answer_state();
        let text = if ids.is_empty() {
            text
        } else {
            bounded_cpu_if_large(completion.slots, text.len(), move || {
                evidence::resolve_text(&ids, text)
            })
            .await?
        };
        let text = completion.rewrite(text).await?;
        let text = if text.len() < 36 {
            text
        } else {
            bounded_cpu_if_large(completion.slots, text.len(), move || {
                evidence::drop_unseen_ids(&seen, text)
            })
            .await?
        };
        let (structured_output, structured_output_error) = if let Some(preparation) = structured {
            let result = match preparation {
                Ok(plan) => completion.structured(&text, plan).await,
                Err(error) => Err(error),
            };
            match result {
                Ok(value) => (Some(value), None),
                Err(error) => (None, Some(error.to_string())),
            }
        } else {
            (None, None)
        };
        Ok(ReflectResponse {
            abstained: completion.request.abstain && text.trim().is_empty(),
            text,
            based_on,
            structured_output,
            structured_output_error,
            usage: completion.usage,
            trace: completion
                .request
                .include
                .tool_calls
                .map(|_| completion.trace),
        })
    }

    #[allow(clippy::too_many_lines)] // The bounded reasoning loop owns forced-tool sequencing and terminal gating.
    async fn run(&mut self) -> Result<(String, Option<Call>)> {
        let mut user = TurnText::new(self.prompts.user());
        if user.text.len() >= crate::engine::CPU_WORK_BYTES {
            let mut evidence = std::mem::take(&mut self.evidence);
            (evidence, user) =
                crate::engine::bounded_cpu(&self.tools.engine.cpu_slots, move || {
                    evidence.see(&user.text);
                    (evidence, user)
                })
                .await?;
            self.evidence = evidence;
        } else {
            self.evidence.see(&user.text);
        }
        let mut forced = self.next_forced(None);
        let mut saw_call = false;
        let mut empty_reasked = false;
        let mut shrunk = false;
        for iteration in 1..=self.iterations {
            let (checked, prepared) = self.prepare_turn(user, forced, false).await?;
            user = checked;
            let Some((schema, cost)) = prepared else {
                break;
            };
            let (message, blocks) = user.into_message();
            let request = self.reasoning_request(message.clone(), schema);
            let reply = match self
                .completion
                .complete(&format!("reflect_agent_{iteration}"), request)
                .await
            {
                Ok(reply) => reply,
                Err(error) if context_overflow(&error) => {
                    self.context.shrink();
                    shrunk = true;
                    self.blocks.extend(blocks);
                    user = TurnText::default();
                    break;
                }
                Err(error) => return Err(error),
            };
            let finish_reason = reply.finish_reason();
            let mut calls = match self.turns.decode(reply, forced) {
                Ok(calls) => calls,
                Err((error, text)) => {
                    // Ordinary prose without a usable tool is a capability error
                    // on the first turn. Keep bounded repair for malformed JSON.
                    if !text.trim_start().starts_with(['{', '[']) {
                        if !saw_call {
                            let snippet: String = text.trim().chars().take(500).collect();
                            return Err(Error::Upstream(format!(
                                "Reflect needs a model that follows a response schema, but {:?} produced no usable call during initial tool selection (iteration={iteration}, tool_choice={:?}, finish_reason={finish_reason:?}). Response: {snippet:?}",
                                self.completion.slot.provider(),
                                forced.map_or("required", ToolName::as_str)
                            )));
                        }
                        self.blocks.extend(blocks);
                        user = TurnText::default();
                        break;
                    }
                    self.remember(message, blocks, text, cost).await?;
                    user = TurnText::new(format!(
                        "Your last reply did not name an available function with valid JSON arguments. {error}. Try again."
                    ));
                    continue;
                }
            };
            saw_call = true;
            // Mixed terminal batches still charge their reply to derive the
            // retrieval ceiling. A single terminal done needs no replay.
            let pending_knowledge = self.linked_knowledge_pending();
            let terminal = !pending_knowledge && self.terminal_batch(&calls);
            if terminal && calls.len() == 1 {
                return self.take_done(
                    calls
                        .pop()
                        .ok_or_else(|| anyhow::anyhow!("Missing terminal call"))?,
                );
            }
            self.remember_batch(message, blocks, &calls, cost, terminal)
                .await?;
            let mut done = None;
            let retrieval: Vec<_> = calls
                .into_iter()
                .filter_map(|call| {
                    if call.name == ToolName::Done {
                        done = Some(call);
                        None
                    } else {
                        Some(call)
                    }
                })
                .collect();
            user = self.retrieve(retrieval, iteration, !terminal).await?;
            forced = forced.and_then(|tool| self.next_forced(Some(tool)));
            if let Some(done) = done {
                if pending_knowledge && self.recalled {
                    user.text.push_str("\nUse the linked authoritative documents and retrieved evidence in your final answer.");
                    continue;
                }
                if self.answer(&done).is_some() {
                    if self.requires_recall(&done) {
                        forced = Some(ToolName::Recall);
                        user.text.push_str(
                            if self.linked_knowledge_pending(){"\nYou must call recall to read the linked authoritative knowledge documents before answering."}else{"\nYou must call recall before reporting that nothing is known."},
                        );
                    } else {
                        return self.take_done(done);
                    }
                } else {
                    user.text.push_str(DONE_REJECTION);
                    empty_reasked = true;
                    break;
                }
            }
        }

        if (forced == Some(ToolName::Recall) || self.linked_knowledge_pending()) && !self.recalled {
            user.append(self.retrieve_question().await?);
        }
        self.close_turn(user, shrunk, empty_reasked).await
    }

    async fn close_turn(
        &mut self,
        mut user: TurnText,
        mut shrunk: bool,
        mut empty_reasked: bool,
    ) -> Result<(String, Option<Call>)> {
        loop {
            let prepared = if shrunk {
                None
            } else {
                let (checked, prepared) =
                    self.prepare_turn(user, Some(ToolName::Done), true).await?;
                user = checked;
                prepared
            };
            let (message, blocks) = user.into_message();
            let Some((schema, cost)) = prepared else {
                self.blocks.extend(blocks);
                break;
            };
            let request = self.reasoning_request(message.clone(), schema);
            match self.completion.complete("reflect_done", request).await {
                Ok(reply) => {
                    if let Ok(calls) = self.turns.decode(reply, Some(ToolName::Done))
                        && let Some(done) = calls.into_iter().next()
                    {
                        if self.answer(&done).is_none() {
                            if empty_reasked {
                                return Err(no_done_answer());
                            }
                            self.remember_batch(message, blocks, &[done], cost, false)
                                .await?;
                            empty_reasked = true;
                            user = TurnText::new(DONE_REJECTION.to_owned());
                            continue;
                        }
                        if !self.requires_recall(&done) {
                            return self.take_done(done);
                        }
                        empty_reasked = false;
                        self.blocks.extend(blocks);
                        let recovered = self.retrieve_question().await?;
                        self.blocks.extend(recovered.into_message().1);
                        break;
                    }
                }
                Err(error) if context_overflow(&error) => {
                    self.context.shrink();
                    shrunk = true;
                }
                Err(error) => return Err(error),
            }
            self.blocks.extend(blocks);
            break;
        }
        if empty_reasked {
            return Err(no_done_answer());
        }
        // Only tool-result ranges are needed from here; release reasoning
        // turns without evidence before allocating synthesis prompts.
        self.history.clear();
        let answer = self.synthesize(!shrunk).await?;
        Ok((answer, None))
    }

    fn terminal_batch(&self, calls: &[Call]) -> bool {
        calls
            .iter()
            .rfind(|call| call.name == ToolName::Done)
            .is_some_and(|done| {
                self.answer(done).is_some()
                    && (!self.requires_recall(done)
                        || calls.iter().any(|call| call.name == ToolName::Recall))
            })
    }

    async fn remember_batch(
        &mut self,
        message: Arc<Message>,
        blocks: Vec<history::HistoryBlock>,
        calls: &[Call],
        cost: usize,
        terminal: bool,
    ) -> Result<()> {
        let replay = replay_calls(calls)?;
        if terminal {
            let (_, reply_cost) = self.completion.count_text(replay).await?;
            self.context.remember(cost, reply_cost);
            Ok(())
        } else {
            self.remember(message, blocks, replay, cost).await
        }
    }

    // D-108: linked knowledge is authoritative and must reach the reasoning turn
    // before a terminal answer can bypass retrieval.
    fn linked_knowledge_pending(&self) -> bool {
        self.prompts.available.recall
            && !self.prompts.request.abstain
            && !self.recalled
            && self.tools.config.enable_kb
            && self
                .tools
                .config
                .knowledge_banks
                .as_ref()
                .is_some_and(|banks| !banks.is_empty())
    }

    fn next_forced(&self, previous: Option<ToolName>) -> Option<ToolName> {
        let available = self.prompts.available;
        if previous.is_none() && available.pages {
            return Some(ToolName::SearchMentalModels);
        }
        if previous == Some(ToolName::SearchMentalModels)
            && self.fresh_pages
            && self.prompts.request.budget != hs_core::types::Budget::High
        {
            return self.linked_knowledge_pending().then_some(ToolName::Recall);
        }
        if matches!(previous, None | Some(ToolName::SearchMentalModels)) && available.observations {
            return Some(ToolName::SearchObservations);
        }
        if previous != Some(ToolName::Recall) && available.recall && !self.recalled {
            return Some(ToolName::Recall);
        }
        None
    }

    fn requires_recall(&self, done: &Call) -> bool {
        self.linked_knowledge_pending()
            || (self.prompts.available.recall
                && !self.recalled
                && done.arguments.get("answer_found").and_then(Value::as_bool) == Some(false))
    }

    async fn retrieve_question(&mut self) -> Result<TurnText> {
        let query = if self.prompts.request.query.trim().is_empty() {
            self.prompts.request.context.as_deref().unwrap_or_default()
        } else {
            &self.prompts.request.query
        };
        self.retrieve(
            vec![Call {
                name: ToolName::Recall,
                arguments: hs_core::types::JsonObject::from_iter([("query".into(), json!(query))]),
            }],
            self.iterations.saturating_add(1),
            true,
        )
        .await
    }

    fn answer_key(call: &Call) -> &'static str {
        // Providers can emit `answer` on a document turn. The reference
        // prefers markdown only when that member is actually a string.
        if call.arguments.get("markdown").is_some_and(Value::is_string) {
            "markdown"
        } else {
            "answer"
        }
    }

    fn answer<'b>(&self, call: &'b Call) -> Option<&'b str> {
        call.arguments
            .get(Self::answer_key(call))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| self.prompts.request.abstain || !text.is_empty())
    }

    fn take_done(&self, mut done: Call) -> Result<(String, Option<Call>)> {
        let key = Self::answer_key(&done);
        let Some(Value::String(answer)) = done.arguments.shift_remove(key) else {
            return Err(anyhow::anyhow!("Missing validated reflect answer").into());
        };
        let answer = if answer.trim().len() == answer.len() {
            answer
        } else {
            answer.trim().to_owned()
        };
        Ok((answer, self.prompts.request.include.facts.map(|_| done)))
    }

    async fn prepare_turn(
        &self,
        mut prompt: TurnText,
        forced: Option<ToolName>,
        closing: bool,
    ) -> Result<(TurnText, Option<(Schema, usize)>)> {
        let (schema, instruction) = self.turns.turn(forced)?;
        let original = prompt.text.len();
        if closing {
            prompt.text.push_str("\n\n");
            prompt.text.push_str(&self.prompts.done());
        }
        prompt.text.push_str("\n\n");
        prompt.text.push_str(instruction);
        let (mut prompt, cost) = self.turn_cost(prompt).await?;
        if cost.is_none() {
            prompt.text.truncate(original);
        }
        Ok((prompt, cost.map(|cost| (schema.clone(), cost))))
    }

    async fn turn_cost(&self, prompt: TurnText) -> Result<(TurnText, Option<usize>)> {
        let Some(remaining) = self.context.turn_remaining() else {
            return Ok((prompt, None));
        };
        let image_tokens = prompt.image_tokens();
        let Some(remaining) = remaining.checked_sub(image_tokens) else {
            return Ok((prompt, None));
        };
        let bytes = prompt.text.len();
        let encoding = self.completion.encoding();
        let compute = move || {
            let cost = encoding
                .count_at_most(&prompt.text, remaining)
                .map(|tokens| tokens.saturating_add(image_tokens));
            (prompt, cost)
        };
        bounded_cpu_if_large(&self.tools.engine.cpu_slots, bytes, compute).await
    }

    async fn remember(
        &mut self,
        message: Arc<Message>,
        blocks: Vec<history::HistoryBlock>,
        reply: String,
        user_cost: usize,
    ) -> Result<()> {
        let (reply, reply_cost) = self.completion.count_text(reply).await?;
        self.context.remember(user_cost, reply_cost);
        self.blocks.extend(blocks);
        self.history.push(message);
        self.history.push(Arc::new(Message::assistant(reply)));
        Ok(())
    }

    async fn retrieve(
        &mut self,
        calls: Vec<Call>,
        iteration: usize,
        render: bool,
    ) -> Result<TurnText> {
        if calls.is_empty() {
            return Ok(TurnText::default());
        }
        let ceiling =
            i64::try_from(self.context.batch_ceiling(calls.len())).map_err(anyhow::Error::from)?;
        let calls: Vec<_> = calls
            .into_iter()
            .map(|call| self.evidence.resolve_call(call))
            .collect();
        // D-084: identical calls in one native batch share a read. A later
        // reasoning turn still retrieves live state, and all wire calls keep
        // their own trace entries and evidence order.
        let prepared = calls
            .iter()
            .map(|call| self.tools.prepare(call, ceiling))
            .collect::<Result<Vec<_>>>()?;
        let (jobs, groups) = group_calls(&prepared);
        let include = self.prompts.request.include.tool_calls;
        let terminal = !render && !include.is_some_and(|include| include.output);
        let results = try_join_all(jobs.iter().map(|&index| {
            let tools = &self.tools;
            let resolved = &prepared[index];
            let name = calls[index].name;
            async move {
                let started = Instant::now();
                let started_at_ms = now_ms();
                let result = tools.execute(resolved, name, terminal).await?;
                Ok::<_, Error>((result, elapsed_ms(started), started_at_ms))
            }
        }))
        .await?;
        self.recalled |= calls.iter().any(|call| call.name == ToolName::Recall);
        self.fresh_pages |= calls.iter().zip(&groups).any(|(call, &group)| {
            call.name == ToolName::SearchMentalModels
                && matches!(&results[group].0.primary, Some(PrimaryRows::Pages(pages))
                if !pages.is_empty() && pages.iter().all(|page| {
                    page.item["is_stale"] == json!(false)
                    && page.citation.as_ref().map(|citation| citation.text.as_str())
                        .or_else(|| page.item["content"].as_str())
                        .or_else(|| page.item["snippet"].as_str())
                        .is_some_and(|content| !content.trim().is_empty())
                }))
        });
        let mut remaining = crate::engine::CPU_WORK_BYTES;
        let fits = if include.is_some_and(|include| include.output) {
            // Every original wire trace can retain another copy of the payload.
            groups
                .iter()
                .all(|&group| results[group].0.fits_payload(&mut remaining))
        } else {
            results
                .iter()
                .all(|(result, _, _)| result.fits_payload(&mut remaining))
        };
        let (turn, trace) = if fits {
            present_retrieval(
                &mut self.evidence,
                calls,
                groups,
                results,
                Presentation {
                    include,
                    zone: self.prompts.zone,
                    iteration,
                    render,
                },
            )?
        } else {
            let mut evidence = std::mem::take(&mut self.evidence);
            let zone = self.prompts.zone.clone();
            let (evidence, result) =
                crate::engine::bounded_cpu(&self.tools.engine.cpu_slots, move || {
                    let result = present_retrieval(
                        &mut evidence,
                        calls,
                        groups,
                        results,
                        Presentation {
                            include,
                            zone: &zone,
                            iteration,
                            render,
                        },
                    );
                    (evidence, result)
                })
                .await?;
            self.evidence = evidence;
            result?
        };
        self.completion.trace.tool_calls.extend(trace);
        Ok(turn)
    }

    fn reasoning_request(&self, prompt: Arc<Message>, schema: Schema) -> CompletionRequest {
        // Rig owns shared messages. Install the exact system and user arcs
        // that back our history, without recreating either text payload.
        let mut request = self.completion.request("", Some(schema), false);
        request.chat_history.clear();
        request.chat_history.reserve(self.history.len() + 1);
        request.chat_history.extend(self.history.iter().cloned());
        request.chat_history.push(prompt);
        request
    }

    async fn synthesize(&mut self, mut allow_shrink: bool) -> Result<String> {
        let system = self.prompts.final_system()?;
        let encoding = self.completion.encoding();
        let final_empty = self.prompts.final_user(&[]);
        let map_empty = self.prompts.claims(&[]);
        let bytes = system
            .len()
            .saturating_add(final_empty.len())
            .saturating_add(map_empty.len());
        let (system, system_cost, final_framing, map_framing) =
            bounded_cpu_if_large(&self.tools.engine.cpu_slots, bytes, move || {
                let system_cost = encoding.count(&system);
                let final_framing = system_cost.saturating_add(encoding.count(&final_empty));
                let map_framing = encoding
                    .count(reference::CLAIMS_SYSTEM_PROMPT)
                    .saturating_add(encoding.count(&map_empty));
                (system, system_cost, final_framing, map_framing)
            })
            .await?;
        loop {
            let budget = self
                .context
                .pass_allowance(final_framing.max(map_framing))
                .max(1);
            let groups = history::split_bounded(
                &self.blocks,
                encoding,
                budget,
                &self.tools.engine.cpu_slots,
            )
            .await?;
            if groups.len() > 1 {
                // Retries use the packed groups; the original messages are
                // no longer needed once independent extraction starts.
                self.blocks.clear();
                let claims = self.map_groups(groups, MapKind::Evidence, budget).await?;
                return self.reduce_claims(&system, system_cost, claims).await;
            }
            let user = self
                .prompts
                .final_user(groups.first().map_or(&[], |group| group.entries.as_slice()));
            drop(groups);
            if !allow_shrink {
                self.blocks.clear();
            }
            let request = self.completion.turn_request(&system, user, None, false);
            match self.completion.complete("reflect_final", request).await {
                Err(error) if allow_shrink && context_overflow(&error) => {
                    allow_shrink = false;
                    self.context.shrink();
                }
                other => return final_answer(other?),
            }
        }
    }

    /// Map independently with a bounded local retry. Successful siblings are
    /// retained even if a provider rejects one group's context (D-084).
    async fn map_groups(
        &mut self,
        groups: Vec<history::PackedGroup>,
        kind: MapKind,
        budget: usize,
    ) -> Result<Vec<String>> {
        const MAP_CONCURRENCY: usize = 4;
        let attempts = bounded_map(
            groups.into_iter().enumerate().map(|(i, group)| {
                let agent = &*self;
                async move { (i, agent.map_group(kind, i, group, budget).await) }
            }),
            MAP_CONCURRENCY,
            |attempts| attempts.iter().any(MapAttempt::failed),
        )
        .await;
        let mut claims = Vec::new();
        let mut failure = None;
        for attempt in attempts.into_iter().flatten() {
            self.completion.record_completion(attempt.record);
            if attempt.recovered {
                continue;
            }
            match attempt.text {
                Ok(text) => claims.push(text),
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(claims)
    }

    async fn map_group(
        &self,
        kind: MapKind,
        index: usize,
        group: history::PackedGroup,
        budget: usize,
    ) -> Vec<MapAttempt> {
        let mut initial = self.map_once(kind, index, None, &group.entries).await;
        if !initial.text.as_ref().is_err_and(context_overflow) {
            return vec![initial];
        }
        let smaller = (budget.min(group.tokens).saturating_mul(3) / 4).max(1);
        if smaller >= group.tokens {
            return vec![initial];
        }
        let Ok(parts) = history::repack_bounded(
            group,
            self.completion.encoding(),
            smaller,
            &self.tools.engine.cpu_slots,
        )
        .await
        else {
            return vec![initial];
        };
        if parts.is_empty() {
            return vec![initial];
        }
        initial.recovered = true;
        let mut attempts = vec![initial];
        // A retry uses this worker's existing slot. It cannot multiply the
        // concurrency of the enclosing map scheduler.
        for (part, group) in parts.iter().enumerate() {
            let attempt = self.map_once(kind, index, Some(part), &group.entries).await;
            let failed = attempt.failed();
            attempts.push(attempt);
            if failed {
                break;
            }
        }
        attempts
    }

    async fn map_once(
        &self,
        kind: MapKind,
        index: usize,
        retry: Option<usize>,
        group: &[history::MapEntry],
    ) -> MapAttempt {
        let (scope, user) = match kind {
            MapKind::Evidence => (
                format!("reflect_map_{}", index + 1),
                self.prompts.claims(group),
            ),
            MapKind::Compress { level, target } => (
                format!("reflect_reduce_map_{}_{}", level + 1, index + 1),
                self.prompts.compress_claims(group, target),
            ),
        };
        let scope = if let Some(i) = retry {
            format!("{scope}_retry_{}", i + 1)
        } else {
            scope
        };
        let request =
            self.completion
                .turn_request(reference::CLAIMS_SYSTEM_PROMPT, user, None, true);
        MapAttempt::new(complete_turn(self.completion.model, scope, request).await)
    }

    /// Keep the irreducible final prompt within context without repeating the
    /// original map calls. Compress claims only if their actual input is too
    /// large or the provider reports a context overflow (D-084).
    async fn reduce_claims(
        &mut self,
        system: &str,
        system_cost: usize,
        mut claims: Vec<String>,
    ) -> Result<String> {
        const MAX_REDUCTIONS: usize = 3;
        let encoding = self.completion.encoding();
        let final_empty = self.prompts.reduce(&[]);
        let compress_empty = self.prompts.compress_claims(&[], 1);
        let bytes = final_empty.len().saturating_add(compress_empty.len());
        let (final_framing, compress_framing) =
            bounded_cpu_if_large(&self.tools.engine.cpu_slots, bytes, move || {
                (
                    system_cost.saturating_add(encoding.count(&final_empty)),
                    encoding
                        .count(reference::CLAIMS_SYSTEM_PROMPT)
                        .saturating_add(encoding.count(&compress_empty)),
                )
            })
            .await?;
        let (mut user, mut input) = self.reduction_prompt(&claims, system_cost).await?;
        for level in 0..=MAX_REDUCTIONS {
            if input < self.context.usable() {
                let request = self.completion.turn_request(system, user, None, false);
                match self.completion.complete("reflect_final", request).await {
                    Err(error) if level < MAX_REDUCTIONS && context_overflow(&error) => {
                        self.context.shrink();
                    }
                    other => return final_answer(other?),
                }
            } else {
                drop(user);
            }
            if level == MAX_REDUCTIONS {
                break;
            }
            let budget = self.context.pass_allowance(compress_framing).max(1);
            let groups = history::pack_claims_bounded(
                claims,
                encoding,
                budget,
                &self.tools.engine.cpu_slots,
            )
            .await?;
            let target = self
                .context
                .pass_allowance(final_framing)
                .checked_div(groups.len())
                .filter(|n| *n > 0)
                .ok_or_else(|| {
                    Error::Upstream("Reflect context cannot fit claim reduction".into())
                })?;
            let next = self
                .map_groups(groups, MapKind::Compress { level, target }, budget)
                .await?;
            let (next_user, next_input) = self.reduction_prompt(&next, system_cost).await?;
            if next_input >= input {
                return Err(Error::Upstream(
                    "Reflect claim reduction did not make progress".into(),
                ));
            }
            claims = next;
            user = next_user;
            input = next_input;
        }
        Err(Error::Upstream(
            "Reflect claim reduction exceeded its context budget".into(),
        ))
    }

    async fn reduction_prompt(
        &self,
        claims: &[String],
        system_cost: usize,
    ) -> Result<(String, usize)> {
        let user = self.prompts.reduce(claims);
        let bytes = user.len();
        let encoding = self.completion.encoding();
        let compute = move || {
            let cost = system_cost.saturating_add(encoding.count(&user));
            (user, cost)
        };
        bounded_cpu_if_large(&self.tools.engine.cpu_slots, bytes, compute).await
    }
}

impl ReflectCalls<'_> {
    fn encoding(&self) -> Encoding {
        self.config.tokenizer_encoding
    }

    fn turn_request(
        &self,
        system: &str,
        user: impl Into<Message>,
        schema: Option<Schema>,
        deterministic: bool,
    ) -> CompletionRequest {
        self.request(user, schema, deterministic).preamble(system)
    }

    fn request(
        &self,
        user: impl Into<Message>,
        schema: Option<Schema>,
        deterministic: bool,
    ) -> CompletionRequest {
        let mut request = self.slot.request(user).output_schema(schema);
        if let Some(limit) = self
            .config
            .reflect_max_completion_tokens
            .and_then(|limit| u64::try_from(limit).ok())
        {
            request = request.max_tokens(limit);
        }
        if deterministic && request.temperature.is_some() {
            request = request.temperature(0.0);
        }
        request
    }

    async fn complete(
        &mut self,
        scope: &str,
        request: CompletionRequest,
    ) -> Result<CompletionResponse> {
        let (record, reply) = complete_turn(self.model, scope.into(), request).await;
        self.record_completion(record);
        reply
    }

    fn record_completion(&mut self, record: CompletionRecord) {
        if self.request.include.tool_calls.is_some() {
            self.trace.llm_calls.push(record.trace);
        }
        self.usage.accumulate(record.usage);
    }

    async fn rewrite(&mut self, mut answer: String) -> Result<String> {
        let budget = positive(self.request.max_tokens, "max_tokens")?;
        let (checked, mut answer_cost) = self.count_text(answer).await?;
        answer = checked;
        if answer_cost <= budget {
            return Ok(answer);
        }
        let system = "Rewrite the user's text so it fits within the requested token budget. Keep what answers the question and the text's structure; drop detail the question does not need. Respond with the rewritten text only, no preamble.";
        for _ in 0..2 {
            let user = format!(
                "Target budget: {budget} tokens.\n\nQuestion:\n{}\n\nText to rewrite:\n{answer}",
                self.request.query
            );
            let request = self.turn_request(system, user, None, false);
            let rewritten =
                into_reply_text(self.complete("reflect_length_rewrite", request).await?);
            if rewritten.trim().is_empty() {
                break;
            }
            let encoding = self.encoding();
            let threshold = answer_cost - 1;
            let (rewritten, cost) = bounded_cpu_if_large(self.slots, rewritten.len(), move || {
                let cost = encoding.count_at_most(&rewritten, threshold);
                (rewritten, cost)
            })
            .await?;
            if let Some(cost) = cost {
                if cost <= budget {
                    return Ok(rewritten);
                }
                answer = rewritten;
                answer_cost = cost;
            }
        }
        // The provider can ignore the length instruction. Preserve the hard
        // visible limit even then (D-084).
        let encoding = self.encoding();
        bounded_cpu_if_large(self.slots, answer.len(), move || {
            encoding.truncate(&answer, budget).to_owned()
        })
        .await
    }

    async fn count_text(&self, text: String) -> Result<(String, usize)> {
        let encoding = self.encoding();
        let bytes = text.len();
        let compute = move || {
            let count = encoding.count(&text);
            (text, count)
        };
        bounded_cpu_if_large(self.slots, bytes, compute).await
    }

    async fn structured(
        &mut self,
        answer: &str,
        plan: Arc<StructuredPlan>,
    ) -> Result<hs_core::types::JsonObject> {
        let request = self.turn_request(
            STRUCTURED_SYSTEM,
            plan.prompt(answer),
            Some(plan.schema.clone()),
            true,
        );
        let response = self.complete("reflect_structured_output", request).await?;
        let text = into_reply_text(response);
        crate::engine::bounded_cpu(self.slots, move || {
            let output: Value = serde_json::from_str(&text).map_err(anyhow::Error::from)?;
            plan.validator.validate(&output).map_err(|err| {
                Error::Upstream(format!(
                    "Structured reflect output does not match response_schema: {err}"
                ))
            })?;
            match output {
                Value::Object(fields) => Ok(fields),
                _ => Err(Error::Upstream(
                    "Structured reflect output must be an object".into(),
                )),
            }
        })
        .await?
    }
}

pub(crate) struct StructuredPlan {
    suffix: String,
    pub(crate) schema: Schema,
    pub(crate) validator: jsonschema::Validator,
}

pub(crate) const STRUCTURED_SYSTEM: &str = "You are a precise data extraction assistant. Extract information from text and return it as valid JSON matching the provided schema. Always extract actual content - never return empty strings for required fields if information is available.";

pub(crate) type PreparedExtraction = Result<Arc<StructuredPlan>>;

impl StructuredPlan {
    pub(crate) fn prompt(&self, answer: &str) -> String {
        format!(
            "Your task is to extract specific information from the answer below and format it as JSON.\n\nANSWER TO EXTRACT FROM:\n\"\"\"\n{answer}{}",
            self.suffix
        )
    }
    fn new(
        mut schema: Value,
        schema_text: Option<&str>,
        validator: jsonschema::Validator,
    ) -> Result<Self> {
        let properties = schema["properties"]
            .as_object()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| Error::BadRequest("response_schema declares no properties".into()))?;
        let required: HashSet<_> = schema["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let mut fields = String::new();
        for (name, field) in properties {
            if !fields.is_empty() {
                fields.push('\n');
            }
            let _ = write!(
                fields,
                "- {name} ({}) {}: {}",
                field["type"].as_str().unwrap_or("string"),
                if required.contains(name.as_str()) {
                    "(REQUIRED)"
                } else {
                    "(optional)"
                },
                field["description"].as_str().unwrap_or_default()
            );
        }
        let schema_text = schema_text.map_or_else(
            || std::borrow::Cow::Owned(schema.to_string()),
            std::borrow::Cow::Borrowed,
        );
        let suffix = format!(
            "\n\"\"\"\n\nREQUIRED OUTPUT FORMAT - Extract the following fields from the answer above:\n{fields}\n\nJSON Schema:\n```json\n{schema_text}\n```\n\nINSTRUCTIONS:\n1. Read the answer carefully and identify the information that matches each field\n2. Extract the ACTUAL content from the answer - do NOT leave fields empty if information is present\n3. For string fields: use the exact text or a clear summary from the answer\n4. For array fields: return a JSON array (e.g., [\"item1\", \"item2\"]), NOT a string\n5. For required fields: you MUST provide a value extracted from the answer\n6. Return ONLY the JSON object, no explanation\n\nOUTPUT:"
        );
        schema["title"] = json!("StructuredResponse");
        let schema = Schema::try_from(schema).map_err(anyhow::Error::from)?;
        Ok(Self {
            suffix,
            schema,
            validator,
        })
    }
}

fn replay_calls(calls: &[Call]) -> Result<String> {
    #[derive(serde::Serialize)]
    struct Replay<'a> {
        call: &'a Call,
    }
    let mut bytes = Vec::new();
    for (index, call) in calls.iter().enumerate() {
        if index > 0 {
            bytes.push(b'\n');
        }
        serde_json::to_writer(&mut bytes, &Replay { call }).map_err(anyhow::Error::from)?;
    }
    String::from_utf8(bytes).map_err(|error| anyhow::Error::from(error).into())
}

type ToolResult = (evidence::ToolOutput, u64, i64);

#[derive(Clone, Copy)]
struct Presentation<'a> {
    include: Option<ToolCallsInclude>,
    zone: &'a TimeZone,
    iteration: usize,
    render: bool,
}

struct RetrievedGroup {
    result: Option<ToolResult>,
    remaining: usize,
    scanned: bool,
    auxiliary: Option<evidence::AuxiliaryReplay>,
}

fn present_retrieval(
    evidence: &mut Evidence,
    calls: Vec<Call>,
    groups: Vec<usize>,
    results: Vec<ToolResult>,
    presentation: Presentation<'_>,
) -> Result<(TurnText, Vec<ReflectToolCall>)> {
    let Presentation {
        include,
        zone,
        iteration,
        render,
    } = presentation;
    let raw_trace = include.is_some_and(|include| include.output);
    let mut results: Vec<_> = results
        .into_iter()
        .map(|mut result| {
            if raw_trace {
                result.0.materialize_raw();
            }
            RetrievedGroup {
                result: Some(result),
                remaining: 0,
                scanned: false,
                auxiliary: None,
            }
        })
        .collect();
    for &group in &groups {
        results[group].remaining += 1;
    }
    for group in &mut results {
        if render && group.remaining > 1 {
            group.auxiliary = Some(evidence::AuxiliaryReplay::default());
        }
    }
    let mut trace = Vec::new();
    let mut turn = TurnBuilder::default();
    for (call, group) in calls.into_iter().zip(groups) {
        // Identical outputs share raw UUID visibility, even when other groups
        // intervene. Presentation itself still runs in original wire order.
        let group = results
            .get_mut(group)
            .ok_or_else(|| anyhow::anyhow!("Missing reflect result group"))?;
        let scan_ids = !std::mem::replace(&mut group.scanned, true);
        if scan_ids
            && render
            && let Some((result, _, _)) = group.result.as_mut()
        {
            turn.add_pictures(std::mem::take(&mut result.knowledge_pictures));
        }
        group.remaining -= 1;
        let mode = evidence::EvidenceMode {
            zone: render.then_some(zone),
            scan_ids,
        };
        let mut replay = group.auxiliary.as_mut();
        if let Some(replay) = replay.as_mut() {
            replay.rewind();
        }
        let (shown, raw, duration_ms, started_at_ms) = if group.remaining == 0 {
            let (result, duration, started) = group
                .result
                .take()
                .ok_or_else(|| anyhow::anyhow!("Missing reflect result"))?;
            if raw_trace {
                let (shown, raw) = evidence.present_traced(result, mode, replay);
                (shown, Some(raw), duration, started)
            } else {
                (
                    evidence.present_owned(result, mode, replay),
                    None,
                    duration,
                    started,
                )
            }
        } else {
            let (result, duration, started) = group
                .result
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Missing shared reflect result"))?;
            let memories = std::mem::take(&mut result.memories);
            (
                evidence.present_shared(
                    result,
                    memories.into_iter().map(std::borrow::Cow::Owned),
                    mode,
                    replay,
                ),
                raw_trace.then(|| result.data.clone()),
                *duration,
                *started,
            )
        };
        if include.is_some() {
            trace.push(ReflectToolCall {
                tool: call.name.as_str().into(),
                input: call.arguments,
                output: raw,
                duration_ms,
                iteration,
                started_at_ms,
            });
        }
        if render {
            turn.push_result(call.name, &shown)?;
        }
    }
    Ok((turn.finish()?, trace))
}

/// Benchmark alternative for large native batches.
#[cfg(test)]
fn group_calls_hashed<T: Eq + std::hash::Hash>(calls: &[T]) -> (Vec<usize>, Vec<usize>) {
    let mut jobs = Vec::new();
    let mut groups = Vec::with_capacity(calls.len());
    let mut seen = std::collections::HashMap::with_capacity(calls.len());
    for (index, call) in calls.iter().enumerate() {
        let group = *seen.entry(call).or_insert_with(|| {
            jobs.push(index);
            jobs.len() - 1
        });
        groups.push(group);
    }
    (jobs, groups)
}

/// Map calls to their first identical resolved call, preserving provider order.
fn group_calls<T: PartialEq>(calls: &[T]) -> (Vec<usize>, Vec<usize>) {
    let mut jobs = Vec::new();
    let mut groups = Vec::with_capacity(calls.len());
    for (index, call) in calls.iter().enumerate() {
        let group = jobs
            .iter()
            .position(|&job| calls.get(job) == Some(call))
            .unwrap_or_else(|| {
                jobs.push(index);
                jobs.len() - 1
            });
        groups.push(group);
    }
    (jobs, groups)
}

#[derive(Clone, Copy)]
enum MapKind {
    Evidence,
    Compress { level: usize, target: usize },
}

struct MapAttempt {
    record: CompletionRecord,
    text: Result<String>,
    recovered: bool,
}

impl MapAttempt {
    fn new((record, reply): (CompletionRecord, Result<CompletionResponse>)) -> Self {
        let text = reply.and_then(|reply| {
            let text = into_reply_text(reply);
            if text.trim().is_empty() {
                return Err(Error::Upstream(
                    "ReflectNoAnswerError: empty evidence synthesis".into(),
                ));
            }
            Ok(text)
        });
        Self {
            record,
            text,
            recovered: false,
        }
    }

    fn failed(&self) -> bool {
        self.text.is_err() && !self.recovered
    }
}

fn final_answer(reply: CompletionResponse) -> Result<String> {
    let answer = into_reply_text(reply);
    if answer.trim().is_empty() {
        return Err(Error::Upstream(
            "ReflectNoAnswerError: model returned no answer".into(),
        ));
    }
    Ok(answer)
}

fn no_done_answer() -> Error {
    Error::Upstream("ReflectNoAnswerError: the done tool returned no answer".into())
}

const DONE_REJECTION: &str = "\nResult of `done`:\n{\"error\":\"The done call carried no answer. Call done again with a non-empty answer or markdown document.\"}";

#[derive(Debug)]
pub(crate) struct ReflectRetrievalFailure(ToolName);

impl std::fmt::Display for ReflectRetrievalFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "ReflectToolExecutionError: {}", self.0)
    }
}

struct CompletionRecord {
    trace: ReflectLlmCall,
    usage: ReflectUsage,
}

/// Run a bounded set of independent, indexed map jobs. Once a failure is
/// observed, only previously started jobs are awaited. The caller receives
/// every attempt in its original order for usage and trace accounting.
async fn bounded_map<T, F: Future<Output = (usize, T)>>(
    mut jobs: impl Iterator<Item = F>,
    concurrency: usize,
    failed: impl Fn(&T) -> bool,
) -> Vec<T> {
    let mut pending: FuturesUnordered<_> = jobs.by_ref().take(concurrency).collect();
    let mut results = Vec::new();
    let mut stop = false;
    while let Some((index, result)) = pending.next().await {
        stop |= failed(&result);
        results.push((index, result));
        if !stop && let Some(job) = jobs.next() {
            pending.push(job);
        }
    }
    results.sort_unstable_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

async fn complete_turn(
    model: &DynModel<Completion>,
    scope: String,
    request: CompletionRequest,
) -> (CompletionRecord, Result<CompletionResponse>) {
    let started = Instant::now();
    let started_at_ms = now_ms();
    let reply = hs_models::llm::model_call(model, &scope, request).await;
    let duration_ms = elapsed_ms(started);
    let reply = reply
        .map_err(hs_models::llm::classify_provider_error)
        .and_then(|mut reply| {
            hs_models::llm::completion_policy(&reply)?;
            if let Some(error) = reply.error.take() {
                Err(Error::Upstream(error))
            } else {
                Ok(reply)
            }
        });
    let usage = reply
        .as_ref()
        .map_or_else(|_| ReflectUsage::default(), ReflectUsage::from_completion);
    (
        CompletionRecord {
            trace: ReflectLlmCall {
                scope,
                duration_ms,
                started_at_ms,
            },
            usage,
        },
        reply,
    )
}

fn context_overflow(error: &Error) -> bool {
    context_overflow_message(&format!("{error:#}"))
}

fn context_overflow_message(message: &str) -> bool {
    let message = message.to_lowercase();
    [
        "context_length_exceeded",
        "maximum context length",
        "context window",
        "too many tokens",
        "prompt is too long",
    ]
    .iter()
    .any(|pattern| message.contains(pattern))
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
fn now_ms() -> i64 {
    Timestamp::now().as_millisecond()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn sample_schema(fields: usize) -> hs_core::types::JsonObject {
        let properties = (0..fields).map(|index| (format!("field_{index}"), json!({"type":"object","properties":{"value":{"type":"string","description":"A precise compiler version"}},"required":["value"],"additionalProperties":false}))).collect::<hs_core::types::JsonObject>();
        serde_json::from_value(
            json!({"type":"object","properties":properties,"additionalProperties":false}),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn structured_cache_preserves_schema_order_and_error_timing() {
        let cache = structured_schema_cache();
        let slots = Arc::new(tokio::sync::Semaphore::new(2));
        let schema = sample_schema(2);
        let plan = structured_schema(Some(schema.clone()), &slots, &cache)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let warm = structured_schema(Some(schema.clone()), &slots, &cache)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&plan, &warm));
        assert!(plan.suffix.contains("field_0 (object) (optional): "));
        assert!(
            plan.validator
                .is_valid(&json!({"field_0":{"value":"1.100.1"}}))
        );
        assert!(!plan.validator.is_valid(&json!({"field_0":{"value":1}})));
        let mut reordered = schema.clone();
        let properties = reordered["properties"].as_object_mut().unwrap();
        let first = properties.shift_remove("field_0").unwrap();
        properties.insert("field_0".into(), first);
        let reverse = structured_schema(Some(reordered), &slots, &cache)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(!Arc::ptr_eq(&plan, &reverse));
        assert_ne!(plan.suffix, reverse.suffix);
        let bad = serde_json::from_value(json!({"type":17})).unwrap();
        assert!(structured_schema(Some(bad), &slots, &cache).await.is_err());
        let empty = serde_json::from_value(json!({"type":"object"})).unwrap();
        assert!(
            structured_schema(Some(empty), &slots, &cache)
                .await
                .unwrap()
                .unwrap()
                .is_err()
        );
        assert!(
            structured_schema(None, &slots, &cache)
                .await
                .unwrap()
                .is_none()
        );
        let oversized = serde_json::from_value(json!({"description":"x".repeat(MAX_SCHEMA_KEY_BYTES),"type":"object","properties":{"a":{"type":"string"}}})).unwrap();
        assert!(structured_key(&oversized).is_none());
        let escaped = serde_json::from_value(
            json!({"description":"\n".repeat(MAX_SCHEMA_KEY_BYTES / 2),"type":"object"}),
        )
        .unwrap();
        assert!(structured_key(&escaped).is_none());
        assert!(
            structured_schema(Some(oversized), &slots, &cache)
                .await
                .unwrap()
                .unwrap()
                .is_ok()
        );
    }

    #[tokio::test]
    #[ignore = "release-mode schema preparation cache measurement"]
    async fn benchmark_structured_cache() {
        use std::hint::black_box;
        let slots = Arc::new(tokio::sync::Semaphore::new(2));
        for fields in [1, 8, 32] {
            let schema = sample_schema(fields);
            let cache = structured_schema_cache();
            let expected = prepare_structured(schema.clone(), None, &slots)
                .await
                .unwrap()
                .unwrap();
            let warm = structured_schema(Some(schema.clone()), &slots, &cache)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(expected.suffix, warm.suffix);
            assert_eq!(
                serde_json::to_value(&expected.schema).unwrap(),
                serde_json::to_value(&warm.schema).unwrap()
            );
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for index in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    for _ in 0..200 {
                        let plan = if index == 0 {
                            prepare_structured(schema.clone(), None, &slots)
                                .await
                                .unwrap()
                                .unwrap()
                        } else {
                            structured_schema(Some(schema.clone()), &slots, &cache)
                                .await
                                .unwrap()
                                .unwrap()
                                .unwrap()
                        };
                        assert_eq!(black_box(&plan.suffix), &expected.suffix);
                    }
                    times[index].push(start.elapsed());
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "schema {fields} fields x 200: uncached {:?}, cached {:?}",
                times[0][3], times[1][3]
            );
        }
    }

    #[tokio::test]
    async fn concurrent_schemas_share_one_plan_and_preserve_failed_requests() {
        let cache = structured_schema_cache();
        let slots = Arc::new(tokio::sync::Semaphore::new(2));
        let schema = sample_schema(16);
        let results = futures_util::future::join_all(
            (0..16).map(|_| structured_schema(Some(schema.clone()), &slots, &cache)),
        )
        .await;
        let plans: Vec<_> = results
            .into_iter()
            .map(|result| result.unwrap().unwrap().unwrap())
            .collect();
        assert!(plans.iter().all(|plan| Arc::ptr_eq(&plans[0], plan)));
        for (schema, upfront) in [
            (json!({"type":17}), true),
            (json!({"type":"object"}), false),
        ] {
            let schema: hs_core::types::JsonObject = serde_json::from_value(schema).unwrap();
            let results = futures_util::future::join_all(
                (0..8).map(|_| structured_schema(Some(schema.clone()), &slots, &cache)),
            )
            .await;
            for result in results {
                let error = if upfront {
                    result.err().unwrap()
                } else {
                    result.unwrap().unwrap().err().unwrap()
                };
                assert!(matches!(error, Error::BadRequest(_)));
            }
            assert!(cache.get(&structured_key(&schema).unwrap()).await.is_none());
        }
        let cancelled = Arc::new(tokio::sync::Semaphore::new(0));
        cancelled.close();
        let schema = sample_schema(17);
        assert!(matches!(
            structured_schema(Some(schema.clone()), &cancelled, &cache).await,
            Err(Error::Cancelled)
        ));
        assert!(
            structured_schema(Some(schema), &slots, &cache)
                .await
                .unwrap()
                .unwrap()
                .is_ok()
        );
    }

    #[tokio::test]
    #[ignore = "release-mode concurrent cold schema compilation benchmark"]
    async fn benchmark_coalesced_schema_cache() {
        let slots = Arc::new(tokio::sync::Semaphore::new(2));
        for fields in [1, 32] {
            let schema = sample_schema(fields);
            let expected = prepare_structured(schema.clone(), None, &slots)
                .await
                .unwrap()
                .unwrap();
            let expected_wire = serde_json::to_value(&expected.schema).unwrap();
            let mut times = [Vec::new(), Vec::new()];
            let mut distinct = [0usize, 0usize];
            for trial in 0..7 {
                for index in [trial % 2, 1 - trial % 2] {
                    let mut elapsed = Duration::ZERO;
                    for _ in 0..40 {
                        let cache = structured_schema_cache();
                        let start = Instant::now();
                        let results = futures_util::future::join_all((0..16).map(|_| async {
                            if index == 0 {
                                structured_schema_uncoalesced(Some(schema.clone()), &slots, &cache)
                                    .await
                            } else {
                                structured_schema(Some(schema.clone()), &slots, &cache).await
                            }
                        }))
                        .await;
                        elapsed += start.elapsed();
                        let plans: Vec<_> = results
                            .into_iter()
                            .map(|result| result.unwrap().unwrap().unwrap())
                            .collect();
                        assert!(plans.iter().all(|plan| plan.suffix == expected.suffix
                            && serde_json::to_value(&plan.schema).unwrap() == expected_wire));
                        let addresses = plans.iter().map(Arc::as_ptr).collect::<HashSet<_>>().len();
                        if index == 1 {
                            assert_eq!(addresses, 1);
                        }
                        distinct[index] += addresses;
                    }
                    times[index].push(elapsed);
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "cold schema {fields} fields, 40 x 16 callers: independent {:?}, coalesced {:?}; total distinct plans {} -> {}",
                times[0][3], times[1][3], distinct[0], distinct[1]
            );
        }
    }

    #[test]
    #[ignore = "release-mode native group lookup benchmark"]
    fn benchmark_group_lookup() {
        use super::tools::Retrieval;
        use std::{hint::black_box, time::Instant};
        for length in [1, 4, 16, 32, 64, 100] {
            let queries: Vec<_> = (0..length)
                .map(|i| format!("compiler query with evidence {i}"))
                .collect();
            for distinct in [true, false] {
                let calls: Vec<_> = (0..length)
                    .map(|i| Retrieval::Search {
                        query: &queries[if distinct { i } else { i % 4 }],
                        observations: false,
                        tokens: 4000,
                        chunks: Some(2000),
                    })
                    .collect();
                assert_eq!(group_calls(&calls), group_calls_hashed(&calls));
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..7 {
                    for index in [trial % 2, 1 - trial % 2] {
                        let start = Instant::now();
                        for _ in 0..5000 {
                            let calls = black_box(calls.as_slice());
                            black_box(if index == 0 {
                                group_calls(calls)
                            } else {
                                group_calls_hashed(calls)
                            });
                        }
                        times[index].push(start.elapsed());
                    }
                }
                for time in &mut times {
                    time.sort_unstable();
                }
                println!(
                    "groups n={length} distinct={distinct}: linear {:?}, hash {:?}",
                    times[0][3], times[1][3]
                );
            }
        }
    }

    #[test]
    fn context_budget_preserves_strict_turn_and_batch_limits() {
        let mut context = ContextBudget {
            limit: 100_000,
            used: 0,
        };
        assert_eq!(context.turn_remaining(), Some(89_999));
        assert_eq!(context.batch_ceiling(1), 16_000);
        assert_eq!(context.pass_allowance(1_000), 80_000);
        assert_eq!(context.pass_allowance(25_000), 75_000);
        context.remember(40_000, 49_999);
        assert_eq!(context.turn_remaining(), Some(0));
        assert_eq!(context.batch_ceiling(20), 1_000);
        context.remember(1, 0);
        assert_eq!(context.turn_remaining(), None);
        context.shrink();
        assert_eq!(context.limit, 75_000);
        assert_eq!(context.turn_remaining(), None);
    }

    #[test]
    fn replay_preserves_call_order_and_json_escaping() {
        let calls = [
            Call {
                name: ToolName::Recall,
                arguments: hs_core::types::JsonObject::from_iter([(
                    "query".into(),
                    json!("quoted \"query\"\n"),
                )]),
            },
            Call {
                name: ToolName::Done,
                arguments: hs_core::types::JsonObject::from_iter([(
                    "answer".into(),
                    json!("answer"),
                )]),
            },
        ];
        let expected = calls
            .iter()
            .map(|call| json!({"call":call}).to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(replay_calls(&calls).unwrap(), expected);
    }

    #[test]
    fn identical_native_calls_share_one_execution_with_ordered_traces() {
        let config = HindsightConfig::default();
        let limits = Limits::new(&ReflectRequest::default(), &config).unwrap();
        let calls = ["a", "b", "a", "a", "c", "b", "c", "a"]
            .into_iter()
            .enumerate()
            .map(|(i, query)| {
                let mut arguments = hs_core::types::JsonObject::from_iter([
                    ("query".into(), json!(query)),
                    ("reason".into(), json!(format!("different reason {i}"))),
                ]);
                if i % 2 == 0 {
                    arguments.insert("max_tokens".into(), json!("16000"));
                }
                Call {
                    name: ToolName::Recall,
                    arguments,
                }
            })
            .collect::<Vec<_>>();
        let ceiling = 1000;
        let prepared = calls
            .iter()
            .map(|call| tools::Retrieval::prepare(call, ceiling, limits, false).unwrap())
            .collect::<Vec<_>>();
        let (jobs, groups) = group_calls(&prepared);
        assert_eq!(group_calls(&calls).0.len(), 8);
        assert_eq!(jobs, [0, 1, 4]);
        assert_eq!(groups, [0, 1, 0, 0, 2, 1, 2, 0]);
        let results = jobs
            .iter()
            .map(|&i| {
                (
                    evidence::ToolOutput {
                        data: hs_core::types::JsonObject::from_iter([(
                            "query".into(),
                            calls[i].arguments["query"].clone(),
                        )]),
                        ..Default::default()
                    },
                    1,
                    i64::try_from(i).unwrap(),
                )
            })
            .collect();
        let (_, trace) = present_retrieval(
            &mut Evidence::default(),
            calls.clone(),
            groups,
            results,
            Presentation {
                include: Some(ToolCallsInclude::default()),
                zone: &TimeZone::UTC,
                iteration: 1,
                render: true,
            },
        )
        .unwrap();
        assert_eq!(trace.len(), calls.len());
        for (entry, call) in trace.iter().zip(calls) {
            assert_eq!(entry.input, call.arguments);
            assert_eq!(
                entry.output.as_ref().unwrap()["query"],
                call.arguments["query"]
            );
        }
        assert_eq!(trace[0].started_at_ms, trace[7].started_at_ms);
        println!(
            "native batch execution count: {} -> {}",
            trace.len(),
            jobs.len()
        );
    }

    #[tokio::test]
    async fn replenished_map_matches_waves_and_stops_after_failure() {
        let delays = [160, 20, 20, 20, 160, 20, 20, 20, 20, 20, 20, 20];
        let started = Instant::now();
        let mut baseline = Vec::new();
        for (wave, delays) in delays.chunks(4).enumerate() {
            baseline.extend(
                futures_util::future::join_all(delays.iter().enumerate().map(
                    |(i, delay)| async move {
                        tokio::time::sleep(Duration::from_millis(*delay)).await;
                        wave * 4 + i
                    },
                ))
                .await,
            );
        }
        let waves = started.elapsed();
        let active = AtomicUsize::new(0);
        let started = Instant::now();
        let actual = bounded_map(
            delays.iter().enumerate().map(|(i, delay)| {
                let active = &active;
                async move {
                    assert!(active.fetch_add(1, Ordering::SeqCst) < 4);
                    tokio::time::sleep(Duration::from_millis(*delay)).await;
                    active.fetch_sub(1, Ordering::SeqCst);
                    (i, i)
                }
            }),
            4,
            |_| false,
        )
        .await;
        println!("uneven map wall time: {waves:?} -> {:?}", started.elapsed());
        assert_eq!(actual, baseline);
        assert_eq!(active.load(Ordering::SeqCst), 0);

        let actual = bounded_map(
            (0..12).map(|i| async move {
                tokio::time::sleep(Duration::from_millis(if i == 0 { 1 } else { 30 })).await;
                (i, i)
            }),
            4,
            |&i| i == 0,
        )
        .await;
        assert_eq!(actual, [0, 1, 2, 3]);
    }

    #[test]
    fn shared_preparation_preserves_error_source() {
        let original = Arc::new(Error::Other(anyhow::anyhow!("schema worker failed")));
        let error = shared_preparation_error(&original);
        assert!(matches!(error, Error::Other(_)));
        assert_eq!(error.to_string(), original.to_string());
    }
}
