//! Retain source items, extract facts and commit them to the bank.

mod attachments;
mod chunk;
mod curation;
mod defense;
mod dry_run;
mod entities;
mod extract;
mod normalize;
mod plan;
mod transfer_bridge;
pub(crate) use transfer_bridge::{PreparedTransferDocument, transfer_date};
mod types;
mod validation;

use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap, HashSet},
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use futures_util::{StreamExt, TryStreamExt, stream};
use hs_core::{
    Error, RequestContext, Result,
    config::{HindsightConfig, apply_strategy},
    time::format_readable_date,
    types::{FactType, LinkType, MemoryId, OperationId, TokenUsage},
};
use hs_store::{
    BankDefaults, ChunkWrite, DocumentVersion, FactBatch, FactWrite, NewLink, NewOperation,
    PgStore, PgTx, RetainAnnCheckpoint, RetainCompleted, RetainMetadata, RetainNeighbor,
    RetainPartCheckpoint, RetainProbe, Schema, Vector,
};
use jiff::{SignedDuration, Timestamp, tz::TimeZone};
use serde::Deserialize;
#[cfg(test)]
use serde_json::Value;
use serde_json::json;
use uuid::Uuid;

use self::{
    entities::EntityPlan,
    extract::{ExtractionPrompt, Extractor},
    normalize::Fact,
    plan::{DocumentInput, Plan, PlannedChunk},
    types::{Item, QueuedItemRef, QueuedTask, clean, merge_usage, positive},
};
pub use curation::MemoryPatch;
pub use dry_run::{DryRunExtractRequest, DryRunExtractionResult, ExtractedFact, ExtractionChunk};
pub use extract::ChunkPrompt;
pub use types::{
    AttachmentSource, Content, ContentBlock, EntityInput, RetainItem, RetainOptions, RetainOutcome,
    TimestampArg, UpdateMode,
};

/// The rendered retain prompts and output schema for one extraction request.
pub struct ChunkPromptParts {
    pub system: String,
    pub user: String,
    pub schema: schemars::Schema,
}

/// Render the same prompt and schema used by retain, without calling a provider.
/// Returns `None` in chunks mode.
///
/// # Errors
/// Returns invalid prompt configuration or timestamp errors.
pub fn build_chunk_prompt_parts(
    config: &HindsightConfig,
    input: &RetainItem,
    chunk: ChunkPrompt<'_>,
    now: Timestamp,
) -> Result<Option<ChunkPromptParts>> {
    let Some(prompt) = ExtractionPrompt::build(
        config,
        &normalize::LabelRules::compile(config.entity_labels.as_ref()),
    )?
    else {
        return Ok(None);
    };
    let zone = item_zone(config, &input.timestamp)?;
    let at = input.timestamp.resolve(now, &zone)?;
    let user = chunk.user_message(config, input, &zone, at, prompt.custom);
    Ok(Some(ChunkPromptParts {
        system: prompt.system,
        schema: prompt.schema,
        user,
    }))
}

pub use crate::MemoryEngine;

impl MemoryEngine {
    /// Retain items in their supplied order, reusing unchanged chunks and facts.
    ///
    /// # Errors
    /// Returns input, model, cancellation, or storage errors. A document's writes are atomic.
    pub async fn retain_batch(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        opts: RetainOptions,
        ctx: &RequestContext,
    ) -> Result<RetainOutcome> {
        self.retain_batch_with_config(bank, items, opts, ctx, None)
            .await
    }

    /// Retain with a configuration already resolved for this authorized bank.
    /// Custom tenant providers still resolve against the updated context.
    /// # Errors
    /// Returns input, provider, cancellation or storage errors.
    pub async fn retain_batch_with_config(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        opts: RetainOptions,
        ctx: &RequestContext,
        config: Option<&Arc<HindsightConfig>>,
    ) -> Result<RetainOutcome> {
        let mut ctx = self.context(ctx);
        let items = self
            .validate_retain_input(bank, items, &opts, &mut ctx)
            .await?;
        let result = self.retain(bank, items, &opts, &ctx, None, config).await;
        if let Ok(response) = &result {
            self.notify_retain_completed(bank, &ctx, response).await;
        }
        result
    }

    async fn notify_retain_completed(
        &self,
        bank: &str,
        ctx: &RequestContext,
        response: &RetainOutcome,
    ) {
        if let Some(validator) = self.validator()
            && !ctx.sub_operation
        {
            self.post(|| {
                let validator = validator.clone();
                let ctx = ctx.clone();
                let bank = bank.to_owned();
                let response = response.clone();
                async move {
                    validator
                        .on_retain_complete(
                            crate::ext::BankAccess {
                                bank: &bank,
                                operation: "retain",
                                ctx: &ctx,
                            },
                            &response,
                        )
                        .await
                }
            })
            .await;
        }
    }

    /// Enqueue an explicit re-extraction of the document in its FIFO sequence.
    ///
    /// The worker re-reads the latest committed document and guards its version
    /// using the synchronous reprocess pipeline.
    ///
    /// # Errors
    /// Returns `NotFound` if the document or source is absent and propagates
    /// storage or cancellation failures.
    pub async fn submit_document_reprocess(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        ctx.check_cancelled()?;
        let schema = self.schema(ctx)?;
        let doc = self
            .store
            .get_document(&schema, bank, id)
            .await?
            .ok_or_else(|| Error::NotFound("Document not found".into()))?;
        if !hs_store::tags::TagFilter::matches_groups(&ctx.tag_scope, Some(&doc.tags)) {
            return Err(Error::NotFound("Document not found".into()));
        }
        crate::ext::check_write_tags(ctx, &doc.tags)?;
        if doc.original_text.as_ref().is_none_or(String::is_empty) {
            return Err(Error::NotFound(
                "Document source text is unavailable".into(),
            ));
        }
        let operation = Uuid::new_v4();
        self.store
            .insert_operation(
                &schema,
                bank,
                &NewOperation {
                    id: operation,
                    operation_type: "retain".into(),
                    serialization_key: Some(id.into()),
                    payload: hs_core::QueuedAuthorization::attach(ctx, json!({"type":"batch_retain","bank_id":bank,"operation_id":operation,"reprocess_document":id}))?,
                },
            )
            .await?;
        Ok(operation)
    }

    /// Extract the stored source again using current bank configuration.
    ///
    /// # Errors
    /// Returns `NotFound` for an unknown document or `Conflict` if no source text was stored.
    /// Propagates errors from the retain pipeline.
    pub async fn reprocess_document(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<RetainOutcome> {
        for attempt in 0..=3 {
            match self.reprocess_once(bank, id, ctx).await {
                Err(Error::Replan) if attempt < 3 => {}
                result => return result,
            }
        }
        Err(Error::Replan)
    }

    async fn reprocess_once(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<RetainOutcome> {
        let schema = self.schema(ctx)?;
        let doc = self
            .store
            .get_document(&schema, bank, id)
            .await?
            .ok_or_else(|| Error::NotFound("Document does not exist".into()))?;
        let body = doc
            .original_text
            .ok_or_else(|| Error::Conflict("Document source text is unavailable".into()))?;
        let mut params = doc.retain_params.unwrap_or_else(|| json!({}));
        if let Some(fields) = params.as_object_mut() {
            if let Some(date) = fields.remove("event_date") {
                fields.insert(
                    "timestamp".into(),
                    if date.is_null() { json!("unset") } else { date },
                );
            }
            fields.remove("tags");
            fields.insert("content".into(), json!(body));
            fields.insert("document_id".into(), json!(id));
            fields.insert("update_mode".into(), json!("replace"));
        }
        let item = serde_json::from_value(params).map_err(anyhow::Error::from)?;
        self.retain(
            bank,
            vec![item],
            &RetainOptions {
                document_tags: Some(doc.tags),
                operation_id: None,
            },
            ctx,
            Some(doc.updated_at),
            None,
        )
        .await
    }

    #[allow(clippy::too_many_lines)] // Document commit attribution must stay inside the original retain transaction planning flow.
    async fn retain(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        opts: &RetainOptions,
        ctx: &RequestContext,
        reprocess: Option<Timestamp>,
        config: Option<&Arc<HindsightConfig>>,
    ) -> Result<RetainOutcome> {
        let telemetry_context = self.context(ctx);
        self.operation_trace(bank, "retain", &telemetry_context)
            .run(
                &telemetry_context,
                Box::pin(async {
                    ctx.check_cancelled()?;
                    validate_bank(bank)?;
                    let mut result = RetainOutcome {
                        unit_ids: vec![Vec::new(); items.len()],
                        processed_content_tokens: Some(0),
                        ..Default::default()
                    };
                    if items.is_empty() {
                        return Ok(result);
                    }
                    let scoped = self.context(ctx);
                    let schema = self.schema(&scoped)?;
                    let operation = opts.operation_id.or(ctx.operation_id);
                    let request = RetainRequestScope {
                        schema: &schema,
                        bank,
                        operation,
                        ctx: &scoped,
                    };
                    let groups = group_items(items)?;
                    let (existing_bank, checkpoint) = self
                        .retain_bank_state(&request, reprocess.is_some())
                        .await?;
                    if self
                        .try_replay_completed(&request, &groups, checkpoint.as_ref(), &mut result)
                        .await?
                    {
                        return Ok(result);
                    }
                    let bank_config = self.retain_config(bank, &scoped, config).await?;
                    let (groups, attachments) = self
                        .canonicalize_and_screen_groups(groups, &request, &bank_config)
                        .await?;
                    let document_tags = opts
                        .document_tags
                        .as_ref()
                        .map_or_else(Vec::new, |tags| tags.iter().cloned().map(clean).collect());
                    let now = Timestamp::now();
                    let prepared = prepare_items(
                        groups,
                        &bank_config,
                        now,
                        &document_tags,
                        operation.is_some(),
                    )?;
                    Self::validate_prepared_tags(&prepared, &scoped)?;
                    let bank_identity = if let Some(identity) = existing_bank {
                        identity
                    } else {
                        let (row, created) = self
                            .store
                            .ensure_bank(&schema, bank, &BankDefaults::default())
                            .await?;
                        self.apply_default_bank_resources(
                            bank,
                            created.then_some(row.internal_id),
                            &scoped,
                        )
                        .await;
                        row.internal_id
                    };
                    let mut position = 0;
                    let embedding = self.embedder.describe();
                    for (id, items) in &prepared {
                        scoped.check_cancelled()?;
                        let input = DocumentInput {
                            bank,
                            id,
                            items,
                            document_tags: &document_tags,
                            embedding: &embedding,
                            reprocess,
                            now,
                        };
                        let scope = CommitScope {
                            schema: &schema,
                            input: &input,
                            bank_identity,
                            operation,
                            ctx: &scoped,
                            attachments: attachments.get(id).map_or(&[][..], Vec::as_slice),
                        };
                        if let Some(progress) = &checkpoint
                            && progress.facts_committed_document_ids.contains(id)
                        {
                            position += self
                                .recover_completed(&scope, progress, &mut result)
                                .await?;
                            continue;
                        }
                        let complete = hs_core::telemetry::OperationTrace::document(
                            Some(id),
                            Box::pin(hs_core::telemetry::OperationTrace::identified(
                                bank_identity,
                                Box::pin(self.retain_document(&scope, position)),
                            )),
                        )
                        .await?;
                        let memory_ids: Vec<_> =
                            complete.unit_ids.iter().flatten().copied().collect();
                        hs_core::telemetry::OperationTrace::created_memories(id, &memory_ids);
                        self.store
                            .telemetry()
                            .retained_document(bank, &scoped, memory_ids.len());
                        position += complete.written + complete.recovered;
                        merge_usage(&mut result.usage, complete.usage);
                        result.processed_content_tokens = result
                            .processed_content_tokens
                            .zip(complete.tokens)
                            .map(|(prior, current)| prior.saturating_add(current));
                        for (item, ids) in items.iter().zip(complete.unit_ids) {
                            result.unit_ids[item.index].extend(ids);
                        }
                    }
                    Ok(result)
                }),
            )
            .await
    }

    async fn retain_bank_state(
        &self,
        request: &RetainRequestScope<'_>,
        reprocess: bool,
    ) -> Result<(Option<Uuid>, Option<RetainProgress>)> {
        if let Some(operation) = request.operation {
            let (identity, progress) = self
                .store
                .retain_operation_state(request.schema, request.bank, operation)
                .await?;
            let progress = progress
                .map(serde_json::from_value)
                .transpose()
                .map_err(anyhow::Error::from)?;
            return Ok((Some(identity), progress));
        }
        if reprocess {
            let bank = self
                .store
                .get_bank(request.schema, request.bank)
                .await?
                .ok_or_else(|| Error::NotFound("Retain bank no longer exists".into()))?;
            return Ok((Some(bank.internal_id), None));
        }
        Ok((None, None))
    }

    /// Replay a completed file retain from durable fact IDs, without consulting source text.
    /// The legacy or incomplete checkpoint path still uses the original retain recovery.
    pub(crate) async fn replay_completed_file_retain(
        &self,
        bank: &str,
        item: RetainItem,
        opts: &RetainOptions,
        ctx: &RequestContext,
    ) -> Result<Option<RetainOutcome>> {
        // A user-facing validator may inspect or enrich the original body.
        if !ctx.internal && !ctx.sub_operation && self.validator().is_some() {
            return Ok(None);
        }
        let mut ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_bank(bank)?;
        let items = self
            .validate_retain_input(bank, vec![item], opts, &mut ctx)
            .await?;
        let schema = self.schema(&ctx)?;
        let request = RetainRequestScope {
            schema: &schema,
            bank,
            operation: opts.operation_id.or(ctx.operation_id),
            ctx: &ctx,
        };
        let groups = group_items(items)?;
        let (_, checkpoint) = self.retain_bank_state(&request, false).await?;
        let mut response = RetainOutcome {
            unit_ids: vec![Vec::new(); 1],
            processed_content_tokens: Some(0),
            ..RetainOutcome::default()
        };
        if self
            .try_replay_completed(&request, &groups, checkpoint.as_ref(), &mut response)
            .await?
        {
            self.notify_retain_completed(bank, &ctx, &response).await;
            Ok(Some(response))
        } else {
            Ok(None)
        }
    }

    // Current queued retains carry one complete document. A durable completed
    // checkpoint is sufficient even when the original strategy is gone.
    async fn try_replay_completed(
        &self,
        request: &RetainRequestScope<'_>,
        groups: &[RetainGroup],
        progress: Option<&RetainProgress>,
        result: &mut RetainOutcome,
    ) -> Result<bool> {
        let Some(progress) = progress else {
            return Ok(false);
        };
        if !groups.iter().all(|(id, items)| {
            progress.facts_committed_document_ids.contains(id)
                && progress
                    .retain_unit_ids
                    .get(id)
                    .is_some_and(|saved| saved.len() == items.len())
                && progress
                    .retain_ann_pending
                    .get(id)
                    .is_none_or(|ann| ann.minimum.is_some())
        }) {
            return Ok(false);
        }
        for (id, items) in groups {
            request.ctx.check_cancelled()?;
            let saved = progress.retain_unit_ids.get(id).ok_or(Error::Replan)?;
            for ((index, _), ids) in items.iter().zip(saved) {
                result.unit_ids[*index].clone_from(ids);
            }
            if let Some(ann) = progress.retain_ann_pending.get(id) {
                let minimum = ann.minimum.ok_or(Error::Replan)?;
                let ids = refresh_document_ids(ann, saved);
                self.refresh_completed(request, id, ann, &ids, minimum)
                    .await?;
            }
        }
        Ok(true)
    }

    async fn refresh_completed(
        &self,
        request: &RetainRequestScope<'_>,
        id: &str,
        ann: &RetainAnnCheckpoint,
        ids: &[MemoryId],
        minimum: f64,
    ) -> Result<()> {
        let _permit = tokio::select! {
            ()=request.ctx.cancel.cancelled()=>return Err(Error::Cancelled),
            permit=self.db_slots.acquire()=>permit.map_err(|_|Error::Cancelled)?,
        };
        self.finish_links(request, id, ann, ids, minimum).await
    }

    async fn recover_completed(
        &self,
        scope: &CommitScope<'_>,
        progress: &RetainProgress,
        result: &mut RetainOutcome,
    ) -> Result<usize> {
        let DocumentInput {
            bank, id, items, ..
        } = scope.input;
        if let Some(saved) = progress
            .retain_unit_ids
            .get(*id)
            .filter(|saved| saved.len() == items.len())
        {
            for (item, ids) in items.iter().zip(saved) {
                result.unit_ids[item.index].clone_from(ids);
            }
        } else {
            let retained = self.store.retained_units(scope.schema, bank, id).await?;
            map_checkpoint(result, items, retained)?;
        }
        let position = progress
            .retain_written
            .get(*id)
            .copied()
            .unwrap_or_else(|| {
                items
                    .iter()
                    .map(|item| result.unit_ids[item.index].len())
                    .sum()
            });
        if let Some(ann) = progress.retain_ann_pending.get(*id) {
            let ids =
                refresh_document_ids(ann, items.iter().map(|item| &result.unit_ids[item.index]));
            let minimum = ann
                .minimum
                .unwrap_or(items[0].profile.config.semantic_link_min_similarity);
            self.refresh_completed(&scope.request(), id, ann, &ids, minimum)
                .await?;
        }
        Ok(position)
    }

    async fn retain_document(&self, scope: &CommitScope<'_>, position: usize) -> Result<Committed> {
        let mut best_kept = 0;
        let mut stalled = 0;
        loop {
            let mut kept = 0;
            match self.retain_document_once(scope, position, &mut kept).await {
                Err(Error::Replan) if scope.input.reprocess.is_none() => {
                    // A concurrent identical retain can have more windows than
                    // our ordinary retry budget. Each newly durable chunk is
                    // progress; cap only retries that cannot advance that same
                    // document plan. The high-water mark is bounded by the
                    // requested chunk count even if competing edits oscillate.
                    if kept > best_kept {
                        best_kept = kept;
                        stalled = 0;
                    } else if stalled == 3 {
                        return Err(Error::Replan);
                    } else {
                        stalled += 1;
                    }
                    scope.ctx.check_cancelled()?;
                }
                result => return result,
            }
        }
    }

    async fn retain_document_once(
        &self,
        scope: &CommitScope<'_>,
        position: usize,
        kept: &mut usize,
    ) -> Result<Committed> {
        let checkpoint = if let Some(operation) = scope.operation {
            self.store
                .retain_part_checkpoint(scope.schema, scope.input.bank, operation, scope.input.id)
                .await?
        } else {
            None
        };
        let plan = Plan::read(
            &self.store,
            scope.schema,
            scope.input,
            checkpoint,
            scope.bank_identity,
            &self.cpu_slots,
        )
        .await?;
        Self::validate_prior_tags(&plan, scope.input.items, scope.ctx)?;
        if scope.input.items.len() == 1
            && scope.input.items[0].input.update_mode != Some(UpdateMode::Append)
            && plan.prior.as_ref().is_some_and(|prior| {
                prior.content_hash == plan.document.content_hash
                    && prior.retain_params == plan.document.retain_params
                    && prior.tags == plan.document.tags
            })
        {
            *kept = plan.chunks.iter().filter(|chunk| chunk.kept()).count();
        }
        let version = plan.prior.as_ref().map(DocumentVersion::from);
        if let Some(expected) = scope.input.reprocess
            && plan.prior.as_ref().map(|doc| doc.updated_at) != Some(expected)
        {
            return Err(Error::Replan);
        }
        let streaming = plan.windows.len() > 1
            && !plan.text_policy_changed
            && scope.input.reprocess.is_none()
            && scope.input.items[0].input.update_mode != Some(UpdateMode::Append)
            && plan.prior.as_ref().is_none_or(|prior| {
                prior.retain_params == plan.document.retain_params
                    && prior.tags == plan.document.tags
            });
        let attachments = self.attachment_reader(scope, &plan).await?;
        if streaming {
            self.stream_document(scope, &plan, attachments.as_ref(), position)
                .await
        } else {
            let prepared = self
                .prepare(
                    scope,
                    &plan,
                    attachments.as_ref(),
                    &plan.windows,
                    position + plan.recovered,
                )
                .await?;
            let mut outcome = Committed::new(scope.input.items.len(), &plan);
            let window = CommitWindow {
                chunks: &plan.chunks,
                expected: version.as_ref(),
                write_document: plan.document_changed,
                remove: &plan.remove,
                part_end: None,
                final_part: true,
            };
            self.write_part(scope, &plan, window, prepared, &mut outcome)
                .await
                .map(|_| outcome)
        }
    }

    async fn stream_document(
        &self,
        scope: &CommitScope<'_>,
        plan: &Plan,
        attachments: Option<&attachments::AttachmentReader<'_>>,
        position: usize,
    ) -> Result<Committed> {
        let (sender, mut receiver) = tokio::sync::mpsc::channel::<(Range<usize>, Prepared)>(1);
        let produce = async move {
            let mut offset = position + plan.recovered;
            for range in &plan.windows {
                let permit = sender.reserve().await.map_err(|_| Error::Cancelled)?;
                let prepared = self
                    .prepare(
                        scope,
                        plan,
                        attachments,
                        std::slice::from_ref(range),
                        offset,
                    )
                    .await?;
                offset += prepared.facts.len();
                permit.send((range.clone(), prepared));
            }
            Ok::<_, Error>(())
        };
        let consume = async {
            let mut outcome = Committed::new(scope.input.items.len(), plan);
            let mut prior = plan.prior.as_ref().map(DocumentVersion::from);
            for chunk in &plan.chunks[..plan.resume_end] {
                outcome.unit_ids[chunk.item].extend(chunk.retained());
            }
            while let Some((range, prepared)) = receiver.recv().await {
                let final_part = range.end == plan.chunks.len();
                let part_end = i32::try_from(range.end)
                    .map_err(|_| Error::BadRequest("Too many chunks in retain document".into()))?;
                let write_document = range.start == 0 && plan.document_changed;
                let remove = plan.removals(range.clone());
                let chunks = &plan.chunks[range];
                let window = CommitWindow {
                    chunks,
                    expected: prior.as_ref(),
                    write_document,
                    remove,
                    part_end: Some(part_end),
                    final_part,
                };
                prior = Some(
                    self.write_part(scope, plan, window, prepared, &mut outcome)
                        .await?,
                );
            }
            Ok(outcome)
        };
        let ((), outcome) = tokio::try_join!(produce, consume)?;
        Ok(outcome)
    }

    async fn write_part(
        &self,
        scope: &CommitScope<'_>,
        plan: &Plan,
        window: CommitWindow<'_>,
        prepared: Prepared,
        outcome: &mut Committed,
    ) -> Result<DocumentVersion> {
        let _permit = tokio::select! {
            () = scope.ctx.cancel.cancelled() => return Err(Error::Cancelled),
            permit = self.db_slots.acquire() => permit.map_err(|_| Error::Cancelled)?,
        };
        let phase = self
            .prepare_storage(scope, plan, &prepared, &window)
            .await?;
        self.commit(scope, plan, window, prepared, phase, outcome)
            .await
    }

    #[allow(clippy::too_many_lines)] // Embedding phase timing belongs to the same bounded extraction window.
    async fn prepare(
        &self,
        scope: &CommitScope<'_>,
        plan: &Plan,
        attachments: Option<&attachments::AttachmentReader<'_>>,
        windows: &[Range<usize>],
        position: usize,
    ) -> Result<Prepared> {
        let items = scope.input.items;
        let first = &items[0].profile.config;
        let chunk_batch = plan.chunk_batch;
        let maximum_bytes = positive(first.retain_memory_budget_mb, "RETAIN_MEMORY_BUDGET_MB")?
            .saturating_mul(1024 * 1024);
        let width = self.embedder.dimension();
        let budget =
            MemoryBudget::new(maximum_bytes.saturating_sub(
                attachments.map_or(0, attachments::AttachmentReader::reserved_bytes),
            ));
        let extractor = Extractor {
            attachments,
            model: &self.models.retain,
            permits: &self.llm_slots,
            ctx: scope.ctx,
            budget: &budget,
            cpu_slots: &self.cpu_slots,
        };
        let mut prepared = Prepared {
            facts: Vec::new(),
            usage: TokenUsage::default(),
            tokens: 0,
        };
        let concurrency = chunk_batch.min(positive(
            self.config.retain_llm_max_concurrent,
            "RETAIN_LLM_MAX_CONCURRENT",
        )?);
        let mut charged_items = HashSet::new();
        if windows
            .iter()
            .any(|range| plan.chunks[range.clone()].iter().any(|chunk| !chunk.kept()))
        {
            self.ensure_embeddings_reachable().await?;
        }
        for mini in windows {
            let facts = extract_window(scope, plan, mini.clone(), &extractor, concurrency).await?;
            let start = prepared.facts.len();
            let mut embed_texts = Vec::new();
            for ExtractedChunk {
                chunk,
                mut facts,
                usage,
                mut reservation,
            } in facts
            {
                merge_usage(&mut prepared.usage, usage);
                let item = &items[chunk.item];
                if let Some(context_tokens) = &plan.context_tokens {
                    let tokens = chunk.tokens.saturating_add(context_tokens[chunk.item]);
                    prepared.tokens = prepared
                        .tokens
                        .saturating_add(u64::try_from(tokens).unwrap_or(u64::MAX));
                }
                for fact in &mut facts {
                    reservation.release(fact.owned_bytes());
                    fact.with_caller_entities(item);
                }
                self.review_facts(&mut facts, item, plan.tags_for(item), scope)
                    .await?;
                let offset = prepared.facts.len();
                for mut fact in facts {
                    if charged_items.insert(chunk.item) {
                        budget.charge(item.shared_storage_bytes)?;
                    }
                    for (target, _) in &mut fact.causal {
                        *target += offset;
                    }
                    let base = chunk.date();
                    let offset = temporal_offset(position.saturating_add(prepared.facts.len()));
                    let dates = FactDates {
                        at: base,
                        mentioned: shift(base, offset)?,
                        start: shift(fact.start, offset)?,
                        end: shift(fact.end, offset)?,
                    };
                    let text = augment(&fact, &dates, &item.zone);
                    budget.charge(prepared_fact_bytes(
                        &fact,
                        &text,
                        plan.tag_bytes_for(item),
                        width,
                        chunk.id.len(),
                    ))?;
                    embed_texts.push(text);
                    prepared.facts.push(PreparedFact {
                        fact,
                        dates,
                        item: chunk.item,
                        chunk: usize::try_from(chunk.index).map_err(anyhow::Error::from)?,
                        vector: Vector::from(Vec::new()),
                    });
                }
            }
            if !embed_texts.is_empty() {
                let embed_started = std::time::Instant::now();
                let vectors = tokio::select! {
                    () = scope.ctx.cancel.cancelled() => return Err(Error::Cancelled),
                    result = self.retain_embeddings(embed_texts) => result?,
                };
                hs_core::telemetry::OperationTrace::phase(
                    "embed",
                    embed_started.elapsed().as_secs_f64(),
                );
                for (fact, vector) in prepared.facts[start..].iter_mut().zip(vectors) {
                    fact.vector = Vector::from(vector);
                }
            }
        }
        Ok(prepared)
    }

    async fn prepare_storage(
        &self,
        scope: &CommitScope<'_>,
        plan: &Plan,
        prepared: &Prepared,
        window: &CommitWindow<'_>,
    ) -> Result<ReadPhase> {
        let input = scope.input;
        let config = &input.items[0].profile.config;
        let streaming = window.part_end.is_some();
        let start = window
            .chunks
            .first()
            .and_then(|chunk| usize::try_from(chunk.index).ok())
            .unwrap_or_default();
        let excluded = plan.remaining_removals(start);
        let entity_inputs = prepared
            .facts
            .iter()
            .map(|fact| (fact.fact.entities.as_slice(), fact.dates.at))
            .collect::<Vec<_>>();
        let probes = prepared.probes();
        if !probes.is_empty() && !(0.0..=1.0).contains(&config.semantic_link_min_similarity) {
            return Err(Error::BadRequest(
                "SEMANTIC_LINK_MIN_SIMILARITY must be between 0 and 1".into(),
            ));
        }
        let (entities, mut neighbors, semantic, within) = tokio::try_join!(
            EntityPlan::read(
                &self.store,
                scope.schema,
                input.bank,
                &entity_inputs,
                config,
                &self.cpu_slots
            ),
            self.store
                .retain_temporal_neighbors(scope.schema, input.bank, &probes, excluded),
            async {
                // D-067: streaming defers the semantic ANN read to the committed phase.
                if streaming {
                    Ok(Vec::new())
                } else {
                    self.store
                        .retain_semantic_neighbors(
                            scope.schema,
                            input.bank,
                            &probes,
                            excluded,
                            config.semantic_link_min_similarity,
                        )
                        .await
                }
            },
            async {
                if streaming {
                    Ok(Vec::new())
                } else {
                    within_batch(
                        prepared,
                        config.semantic_link_min_similarity,
                        scope.ctx,
                        &self.cpu_slots,
                    )
                    .await
                }
            },
        )?;
        neighbors.extend(semantic);
        Ok(ReadPhase {
            entities,
            neighbors,
            within,
        })
    }

    #[allow(clippy::too_many_lines)] // Fact writes and durable checkpoints share one transaction.
    async fn commit(
        &self,
        scope: &CommitScope<'_>,
        plan: &Plan,
        window: CommitWindow<'_>,
        prepared: Prepared,
        phase: ReadPhase,
        outcome: &mut Committed,
    ) -> Result<DocumentVersion> {
        let input = scope.input;
        let schema = scope.schema;
        let bank = input.bank;
        let written = prepared.facts.len();
        let ReadPhase {
            entities,
            neighbors,
            within,
        } = phase;
        let rows: Vec<_> = prepared
            .facts
            .iter()
            .map(|fact| fact.row(input, plan))
            .collect();
        let batch = FactBatch::new(&rows);
        let new_ids = batch.ids();
        let encoded = self.store.encode_fact_batch(bank, &batch)?;
        let links = build_links(&prepared.facts, new_ids, &neighbors, within);
        let (part, ann, removed_files) = self
            .store
            .with_bank_commit(schema, bank, async |tx| {
                scope.ctx.check_cancelled()?;
                if plan.prior.is_some()
                    && !PgStore::document_write_visible_in(tx, schema, bank, input.id, scope.ctx)
                        .await?
                {
                    return Err(Error::NotFound("Document not found".into()));
                }
                let (version, removed_observations) =
                    persist_document(tx, scope, plan, &window).await?;
                let observations_removed = if scope.operation.is_some() {
                    hs_store::ObservationIdSample::of(removed_observations)
                } else {
                    hs_store::ObservationIdSample::default()
                };
                self.commit_attachments_in(tx, schema, scope.attachments)
                    .await?;
                let reclassified = persist_chunks(tx, scope, plan, &window).await?;
                let entity_ids = entities.apply(&self.store, tx, schema, bank).await?;
                let entity_rows: Vec<_> = entity_ids.iter().map(Vec::as_slice).collect();
                self.store
                    .insert_encoded_fact_batch(tx, schema, encoded, &entity_rows)
                    .await?;
                assign_chunk_ids(
                    &prepared.facts,
                    new_ids,
                    window.chunks,
                    &mut outcome.unit_ids,
                );
                PgStore::insert_retain_links_in(tx, schema, bank, &links).await?;
                let mutated = outcome.mutated
                    || !new_ids.is_empty()
                    || !window.remove.is_empty()
                    || reclassified;
                if window.final_part
                    && mutated
                    && input.items.iter().any(|item| {
                        item.profile.config.enable_observations
                            && item.profile.config.enable_auto_consolidation
                    })
                {
                    PgStore::queue_retain_consolidation_in(tx, schema, bank).await?;
                }
                let part = PartCommit {
                    new_ids,
                    version,
                    mutated,
                    observations_removed,
                };
                let ann = persist_checkpoint(tx, scope, plan, &window, outcome, &part).await?;
                let removed_files = if window.final_part
                    && (plan.prior.is_some() || !scope.attachments.is_empty())
                {
                    PgStore::prune_document_attachments_in(tx, schema, bank, input.id).await?
                } else {
                    Vec::new()
                };
                if window.final_part {
                    self.store
                        .queue_retain_events_in(
                            tx,
                            schema,
                            bank,
                            input.id,
                            input.document_tags,
                            scope.operation,
                        )
                        .await?;
                }
                Ok((part, ann, removed_files))
            })
            .await?;
        self.cleanup_unreferenced_files(bank, &removed_files, scope.ctx)
            .await;
        let PartCommit {
            version, mutated, ..
        } = part;
        outcome.mutated = mutated;
        outcome.written += written;
        if let Some(tokens) = &mut outcome.tokens {
            *tokens = tokens.saturating_add(prepared.tokens);
        }
        merge_usage(&mut outcome.usage, prepared.usage);
        if let Some(ann) = ann {
            let seeds = refresh_document_ids(&ann, &outcome.unit_ids);
            self.finish_links(
                &scope.request(),
                input.id,
                &ann,
                &seeds,
                input.items[0].profile.config.semantic_link_min_similarity,
            )
            .await?;
            tracing::info!(
                bank,
                document = input.id,
                outcome = if outcome.written == 0 {
                    "no_facts"
                } else {
                    "stored"
                },
                written = outcome.written,
                "Retain document completed"
            );
        }
        Ok(version)
    }

    async fn finish_links(
        &self,
        request: &RetainRequestScope<'_>,
        document: &str,
        ann: &RetainAnnCheckpoint,
        document_ids: &[MemoryId],
        minimum: f64,
    ) -> Result<()> {
        let schema = request.schema;
        let bank = request.bank;
        let streaming = ann.atomic_seeds.is_none();
        let seeds = ann.atomic_seeds.as_deref().unwrap_or(document_ids);
        let excluded = ann.atomic_seeds.as_deref().unwrap_or_default();
        let result: Result<()> = async {
            for batch in seeds.chunks(1000) {
                request.ctx.check_cancelled()?;
                let links = self
                    .store
                    .retain_semantic_links_by_id(schema, bank, batch, excluded, minimum, streaming)
                    .await?;
                if !links.is_empty() {
                    self.store
                        .with_bank_commit(schema, bank, async |tx| {
                            PgStore::require_worker_claim_in(
                                tx,
                                schema,
                                bank,
                                request.ctx.worker_claim.as_ref(),
                            )
                            .await?;
                            PgStore::insert_retain_links_in(tx, schema, bank, &links).await
                        })
                        .await?;
                }
            }
            if let Some(operation) = request.operation {
                self.store
                    .with_bank_commit(schema, bank, async |tx| {
                        PgStore::require_worker_claim_in(
                            tx,
                            schema,
                            bank,
                            request.ctx.worker_claim.as_ref(),
                        )
                        .await?;
                        PgStore::complete_retain_ann_in(tx, schema, bank, operation, document).await
                    })
                    .await?;
            }
            Ok(())
        }
        .await;
        if let Err(error) = result {
            // D-067: facts are durable. A queued replay can finish a pending refresh.
            tracing::warn!(bank=bank,document=document,%error,"Post-commit link refresh failed");
            if request.operation.is_some() {
                return Err(error);
            }
        }
        Ok(())
    }

    /// Queue retain operations with stable document IDs and document-scoped FIFO keys.
    ///
    /// # Errors
    /// Returns validation, cancellation, or database errors.
    pub async fn submit_async_retain(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        opts: RetainOptions,
        ctx: &RequestContext,
    ) -> Result<Vec<OperationId>> {
        self.submit_async_retain_with_config(bank, items, opts, ctx, None)
            .await
    }

    /// Queue retain using the effective configuration already resolved for this bank.
    /// Custom tenant providers still resolve against the current caller context.
    /// # Errors
    /// Returns validation, cancellation or database errors.
    pub async fn submit_async_retain_with_config(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        opts: RetainOptions,
        ctx: &RequestContext,
        config: Option<&Arc<HindsightConfig>>,
    ) -> Result<Vec<OperationId>> {
        let (work, attachments) = self
            .prepare_async_retain(bank, items, opts, ctx, config)
            .await?;
        if work.is_empty() {
            return Ok(Vec::new());
        }
        let scoped = self.context(ctx);
        let schema = self.schema(&scoped)?;
        let (ids, created) = self
            .store
            .with_bank_commit(&schema, bank, async |tx| {
                scoped.check_cancelled()?;
                let (row, new) = self
                    .store
                    .ensure_bank_in(tx, &schema, bank, &BankDefaults::default())
                    .await?;
                for data in attachments.values() {
                    self.commit_attachments_in(tx, &schema, data).await?;
                }
                let ids = PgStore::insert_operations_in(tx, &schema, bank, &work).await?;
                Ok((ids, new.then_some(row.internal_id)))
            })
            .await?;
        self.apply_default_bank_resources(bank, created, &scoped)
            .await;
        Ok(ids)
    }

    /// Prepare one text-only session save for insertion inside its checkpoint transaction.
    pub(crate) async fn prepare_session_retain(
        &self,
        bank: &str,
        item: RetainItem,
        id: OperationId,
        ctx: &RequestContext,
    ) -> Result<NewOperation> {
        let (mut operations, attachments) = self
            .prepare_async_retain(bank, vec![item], RetainOptions::default(), ctx, None)
            .await?;
        if operations.len() != 1 || !attachments.is_empty() {
            return Err(Error::Conflict(
                "Session save did not prepare one text operation".into(),
            ));
        }
        let mut operation = operations.pop().ok_or(Error::Replan)?;
        operation.id = id;
        operation.payload["operation_id"] = json!(id);
        Ok(operation)
    }

    async fn retain_config(
        &self,
        bank: &str,
        ctx: &RequestContext,
        config: Option<&Arc<HindsightConfig>>,
    ) -> Result<Arc<HindsightConfig>> {
        if let Some(config) = config
            && self.resolver.can_reuse_effective_config()
        {
            ctx.check_cancelled()?;
            Ok(Arc::clone(config))
        } else {
            self.resolver.resolve(bank, ctx).await
        }
    }

    /// Queue a batch parent and serialized document operations together.
    /// # Errors
    /// Returns validation, cancellation and database errors.
    pub async fn submit_batch_retain(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        opts: RetainOptions,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        self.submit_batch_retain_receipt(bank, items, opts, ctx)
            .await
            .map(|(id, _)| id)
    }

    /// Submit a batch and return the stored accepted count, including on replay.
    /// # Errors
    /// Returns validation, cancellation and database errors.
    pub async fn submit_batch_retain_receipt(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        opts: RetainOptions,
        ctx: &RequestContext,
    ) -> Result<(OperationId, Option<u64>)> {
        let parent = opts.operation_id.unwrap_or_else(Uuid::new_v4);
        let (work, attachments) = self
            .prepare_async_retain(bank, items, opts, ctx, None)
            .await?;
        if work.is_empty() {
            return Err(Error::BadRequest(
                "Batch retain requires at least one document".into(),
            ));
        }
        let scoped = self.context(ctx);
        let schema = self.schema(&scoped)?;
        let (count, created) = self
            .store
            .with_bank_commit(&schema, bank, async |tx| {
                scoped.check_cancelled()?;
                let (row, new) = self
                    .store
                    .ensure_bank_in(tx, &schema, bank, &BankDefaults::default())
                    .await?;
                let count =
                    PgStore::insert_batch_retain_receipt_in(tx, &schema, bank, parent, &work)
                        .await?;
                // A parent replay does not accept fresh children or attachments.
                if PgStore::operation_exists_in(tx, &schema, bank, work[0].id).await? {
                    for data in attachments.values() {
                        self.commit_attachments_in(tx, &schema, data).await?;
                    }
                }
                Ok((count, new.then_some(row.internal_id)))
            })
            .await?;
        self.apply_default_bank_resources(bank, created, &scoped)
            .await;
        Ok((parent, count))
    }

    async fn prepare_async_retain(
        &self,
        bank: &str,
        items: Vec<RetainItem>,
        mut opts: RetainOptions,
        ctx: &RequestContext,
        config: Option<&Arc<HindsightConfig>>,
    ) -> Result<(Vec<NewOperation>, attachments::AttachmentBatch)> {
        ctx.check_cancelled()?;
        validate_bank(bank)?;
        if items.is_empty() {
            return Ok((Vec::new(), attachments::AttachmentBatch::new()));
        }
        let mut scoped = self.context(ctx);
        let items = self
            .validate_retain_input(bank, items, &opts, &mut scoped)
            .await?;
        let schema = self.schema(&scoped)?;
        let config = self.retain_config(bank, &scoped, config).await?;
        positive(config.retain_batch_tokens, "RETAIN_BATCH_TOKENS")?;
        let (groups, mut pending_attachments) = self
            .canonicalize_and_screen_groups(
                group_items(items)?,
                &RetainRequestScope {
                    schema: &schema,
                    bank,
                    operation: opts.operation_id,
                    ctx: &scoped,
                },
                &config,
            )
            .await?;
        if let Some(tags) = &mut opts.document_tags {
            for tag in tags {
                *tag = clean(std::mem::take(tag));
            }
        }
        let now = Timestamp::now();
        let mut configs = HashMap::new();
        let mut checked_labels = HashSet::new();
        let mut work = Vec::with_capacity(groups.len());
        let mut attachments = attachments::AttachmentBatch::new();
        for (id, items) in groups {
            let mut batch = Vec::with_capacity(items.len());
            for (_, item) in items {
                let validated = validate_item(item, &config, now, &mut configs)?;
                if scoped.has_write_scope() && checked_labels.insert(validated.strategy.clone()) {
                    Self::validate_item_config(&validated.config, &scoped)?;
                }
                let mut item = validated.input;
                if scoped.has_tag_scope() {
                    let tags = types::effective_tags(
                        &item,
                        opts.document_tags.as_deref().unwrap_or_default(),
                    );
                    Self::validate_effective_tags(
                        &scoped,
                        &tags,
                        types::effective_scopes(&item, &validated.config),
                    )?;
                }
                item.document_id = Some(id.clone());
                batch.push(item);
            }
            // D-069: keep each document intact. The worker partitions extraction internally.
            work.push(queued(bank, &id, &batch, &opts, &scoped)?);
            if let Some(data) = pending_attachments.remove(&id) {
                attachments.insert(id, data);
            }
        }
        Ok((work, attachments))
    }

    /// Execute a queued Doc 05 retain with the worker's request context.
    ///
    /// # Errors
    /// Returns invalid payload, cancellation, model, or storage errors.
    pub async fn run_queued_retain(
        &self,
        bank: &str,
        operation: &hs_core::types::AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<RetainOutcome> {
        if !matches!(operation.operation_type.as_str(), "retain" | "batch_retain")
            || operation.bank_id != bank
        {
            return Err(Error::BadRequest(
                "Operation is not a retain for this bank".into(),
            ));
        }
        let payload = operation
            .task_payload
            .as_ref()
            .ok_or_else(|| Error::BadRequest("Retain task has no payload".into()))?;
        let ctx = hs_core::QueuedAuthorization::worker_context(
            Some(payload),
            ctx,
            operation.operation_id,
            true,
        )?;
        if let Some(document) = payload
            .get("reprocess_document")
            .and_then(serde_json::Value::as_str)
        {
            return self.reprocess_document(bank, document, &ctx).await;
        }
        let task = QueuedTask::deserialize(payload).map_err(anyhow::Error::from)?;
        let items = task
            .contents
            .into_iter()
            .map(types::QueuedItemInput::into_item)
            .collect();
        self.retain_batch(
            bank,
            items,
            RetainOptions {
                document_tags: task.document_tags,
                operation_id: Some(operation.operation_id),
            },
            &ctx,
        )
        .await
    }
}

struct RetainRequestScope<'a> {
    schema: &'a Schema<'a>,
    bank: &'a str,
    operation: Option<OperationId>,
    ctx: &'a RequestContext,
}

struct CommitScope<'a> {
    attachments: &'a [attachments::AttachmentData],
    schema: &'a Schema<'a>,
    input: &'a DocumentInput<'a>,
    bank_identity: Uuid,
    operation: Option<OperationId>,
    ctx: &'a RequestContext,
}

impl CommitScope<'_> {
    fn request(&self) -> RetainRequestScope<'_> {
        RetainRequestScope {
            schema: self.schema,
            bank: self.input.bank,
            operation: self.operation,
            ctx: self.ctx,
        }
    }
}

struct CommitWindow<'a> {
    chunks: &'a [PlannedChunk],
    expected: Option<&'a DocumentVersion>,
    write_document: bool,
    remove: &'a [MemoryId],
    part_end: Option<i32>,
    final_part: bool,
}

struct ReadPhase {
    entities: EntityPlan,
    neighbors: Vec<RetainNeighbor>,
    within: Vec<(usize, usize, f64)>,
}

struct FactDates {
    at: Option<Timestamp>,
    mentioned: Option<Timestamp>,
    start: Option<Timestamp>,
    end: Option<Timestamp>,
}

// D-066: share a part's estimate between buffered extraction responses and
// prepared facts. Temporary reservations release on malformed replies or retries.
struct MemoryBudget {
    maximum: usize,
    used: AtomicUsize,
}

impl MemoryBudget {
    fn new(maximum: usize) -> Arc<Self> {
        Arc::new(Self {
            maximum,
            used: AtomicUsize::new(0),
        })
    }

    fn charge(&self, bytes: usize) -> Result<()> {
        self.used
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes)
                    .filter(|total| *total <= self.maximum)
            })
            .map(|_| ())
            .map_err(|_| {
                Error::BadRequest("Retain document exceeds RETAIN_MEMORY_BUDGET_MB".into())
            })
    }

    fn reserve(self: &Arc<Self>, bytes: usize) -> Result<BudgetReservation> {
        self.charge(bytes)?;
        Ok(BudgetReservation {
            budget: self.clone(),
            bytes,
        })
    }
}

struct BudgetReservation {
    budget: Arc<MemoryBudget>,
    bytes: usize,
}

impl BudgetReservation {
    fn add(&mut self, bytes: usize) -> Result<()> {
        self.budget.charge(bytes)?;
        self.bytes += bytes;
        Ok(())
    }

    fn merge(&mut self, mut other: Self) {
        debug_assert!(Arc::ptr_eq(&self.budget, &other.budget));
        self.bytes += other.bytes;
        other.bytes = 0;
    }

    fn release(&mut self, bytes: usize) {
        let bytes = bytes.min(self.bytes);
        self.budget.used.fetch_sub(bytes, Ordering::Relaxed);
        self.bytes -= bytes;
    }
}

impl Drop for BudgetReservation {
    fn drop(&mut self) {
        self.release(self.bytes);
    }
}

// Estimate owned facts, encoded metadata, vector/matrix workspace and bounded graph rows.
fn prepared_fact_bytes(
    fact: &Fact,
    augmented: &str,
    tag_bytes: usize,
    width: usize,
    chunk_id_bytes: usize,
) -> usize {
    let entity_bytes = fact
        .entities
        .iter()
        .map(|entity| entity.text.capacity())
        .sum::<usize>();
    let attachment_bytes = fact.attachments.iter().map(String::capacity).sum::<usize>();
    let pairs = fact
        .entities
        .len()
        .saturating_mul(fact.entities.len().saturating_sub(1))
        / 2;
    let vector_bytes = width.saturating_mul(size_of::<f32>());
    size_of::<PreparedFact>()
        .saturating_sub(size_of::<Fact>())
        .saturating_add(fact.owned_bytes())
        .saturating_add(
            fact.reviewed_tags
                .as_ref()
                .map_or(0, |tags| tags.iter().map(String::capacity).sum()),
        )
        .saturating_add(fact.text.len())
        .saturating_add(augmented.len())
        .saturating_add(entity_bytes.saturating_mul(2))
        .saturating_add(attachment_bytes)
        .saturating_add(fact.causal.len().saturating_mul(2 * size_of::<NewLink>()))
        .saturating_add(pairs.saturating_mul(size_of::<(MemoryId, MemoryId, i32)>()))
        .saturating_add(tag_bytes)
        .saturating_add(chunk_id_bytes)
        .saturating_add(vector_bytes.saturating_mul(2))
        .saturating_add(32 * size_of::<f32>())
        .saturating_add(140 * size_of::<NewLink>())
}

struct PreparedFact {
    fact: Fact,
    dates: FactDates,
    item: usize,
    chunk: usize,
    vector: Vector,
}

impl PreparedFact {
    fn row<'a>(&'a self, input: &'a DocumentInput<'_>, plan: &'a Plan) -> FactWrite<'a> {
        let item = &input.items[self.item];
        let tags = validation::fact_tags(item, &self.fact, plan.tags_for(item));
        let fact = &self.fact;
        let text_signals = fact.text_signals().map(Cow::Owned);
        FactWrite {
            document_id: Some(input.id),
            text: &fact.text,
            embedding: Some(&self.vector),
            context: item.input.context.as_deref(),
            event_date: self.dates.at,
            mentioned_at: self.dates.mentioned,
            occurred_start: self.dates.start,
            occurred_end: self.dates.end,
            fact_type: fact.kind,
            metadata: &item.metadata,
            chunk_id: Some(&plan.chunks[self.chunk].id),
            tags,
            text_signals,
            source_memory_ids: &[],
            observation_scopes: item.scopes.as_ref(),
            attachment_ids: &fact.attachments,
            entity_ids: &[],
        }
    }
}

struct Prepared {
    facts: Vec<PreparedFact>,
    usage: TokenUsage,
    tokens: u64,
}

impl Prepared {
    fn probes(&self) -> Vec<RetainProbe<'_>> {
        self.facts
            .iter()
            .map(|fact| RetainProbe {
                embedding: &fact.vector,
                fact_type: fact.fact.kind,
                at: fact.dates.start.or(fact.dates.mentioned).or(fact.dates.at),
            })
            .collect()
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RetainProgress {
    facts_committed_document_ids: HashSet<String>,
    retain_unit_ids: HashMap<String, Vec<Vec<MemoryId>>>,
    retain_written: HashMap<String, usize>,
    retain_ann_pending: HashMap<String, RetainAnnCheckpoint>,
}

struct Committed {
    unit_ids: Vec<Vec<MemoryId>>,
    written: usize,
    recovered: usize,
    mutated: bool,
    usage: TokenUsage,
    tokens: Option<u64>,
}

impl Committed {
    fn new(items: usize, plan: &Plan) -> Self {
        Self {
            unit_ids: vec![Vec::new(); items],
            written: 0,
            recovered: plan.recovered,
            mutated: plan.mutated,
            usage: TokenUsage::default(),
            tokens: plan.context_tokens.as_ref().map(|_| 0),
        }
    }
}

// Prepared facts and planned chunks have the same order. Walk both once,
// avoiding a second index of cloned chunk IDs and retained fact lists.
fn assign_chunk_ids(
    facts: &[PreparedFact],
    new_ids: &[MemoryId],
    chunks: &[PlannedChunk],
    output: &mut [Vec<MemoryId>],
) {
    let mut written = facts.iter().zip(new_ids).peekable();
    for chunk in chunks {
        output[chunk.item].extend(chunk.retained());
        while written
            .peek()
            .is_some_and(|(fact, _)| i32::try_from(fact.chunk).ok() == Some(chunk.index))
        {
            if let Some((_, id)) = written.next() {
                output[chunk.item].push(*id);
            }
        }
    }
    debug_assert!(written.next().is_none());
}

async fn persist_document(
    tx: &mut PgTx,
    scope: &CommitScope<'_>,
    plan: &Plan,
    window: &CommitWindow<'_>,
) -> Result<(DocumentVersion, Vec<MemoryId>)> {
    let schema = scope.schema;
    let input = scope.input;
    let bank = input.bank;
    PgStore::require_retain_snapshot(
        tx,
        schema,
        bank,
        scope.bank_identity,
        input.id,
        window.expected,
    )
    .await?;
    PgStore::require_worker_claim_in(tx, schema, bank, scope.ctx.worker_claim.as_ref()).await?;
    PgStore::queue_graph_victims_in(tx, schema, bank, window.remove).await?;
    let removed = PgStore::remove_retain_facts_in(tx, schema, bank, window.remove).await?;
    let version = if window.write_document {
        PgStore::upsert_retain_document_in(tx, schema, &plan.document).await
    } else {
        PgStore::touch_retain_document_in(tx, schema, bank, input.id).await
    }?;
    Ok((version, removed))
}

async fn persist_chunks(
    tx: &mut PgTx,
    scope: &CommitScope<'_>,
    plan: &Plan,
    window: &CommitWindow<'_>,
) -> Result<bool> {
    let input = scope.input;
    let bank = input.bank;
    let schema = scope.schema;
    let mut writes = Vec::new();
    for chunk in window.chunks {
        if chunk.write_text {
            let text = if input.items[chunk.item].profile.config.store_document_text {
                chunk.text.as_deref().ok_or(Error::Replan)?
            } else {
                ""
            };
            writes.push(ChunkWrite {
                id: &chunk.id,
                index: chunk.index,
                hash: Some(&chunk.hash),
                text,
            });
        }
    }
    PgStore::upsert_retain_chunks_in(tx, schema, bank, input.id, &writes).await?;
    if window.final_part {
        PgStore::remove_retain_chunks_in(tx, schema, bank, input.id, &plan.obsolete_chunks).await?;
    }
    let mut reclassified = false;
    if input.items[0].input.update_mode != Some(UpdateMode::Append)
        && let Some(prior) = &plan.prior
        && (plan.document.retain_params != prior.retain_params || plan.document.tags != prior.tags)
    {
        let mut kept_by_item = vec![Vec::new(); input.items.len()];
        for chunk in window.chunks {
            kept_by_item[chunk.item].extend(chunk.retained());
        }
        for (item, kept) in input.items.iter().zip(kept_by_item) {
            reclassified |= PgStore::patch_retain_metadata_in(
                tx,
                schema,
                bank,
                &RetainMetadata {
                    ids: &kept,
                    metadata: &item.metadata,
                    remove_tags: &prior.tags,
                    tags: &item.tags,
                    scopes: item.scopes.as_ref(),
                },
            )
            .await?;
        }
    }
    Ok(reclassified)
}

struct PartCommit<'a> {
    new_ids: &'a [MemoryId],
    version: DocumentVersion,
    mutated: bool,
    observations_removed: hs_store::ObservationIdSample,
}

async fn persist_checkpoint(
    tx: &mut PgTx,
    scope: &CommitScope<'_>,
    plan: &Plan,
    window: &CommitWindow<'_>,
    outcome: &Committed,
    part: &PartCommit<'_>,
) -> Result<Option<RetainAnnCheckpoint>> {
    let input = scope.input;
    let written = outcome.written + outcome.recovered + part.new_ids.len();
    if let Some(operation) = scope.operation {
        let kind = if input.reprocess.is_some() {
            "reprocess"
        } else if input
            .items
            .first()
            .is_some_and(|item| item.input.update_mode == Some(UpdateMode::Append))
        {
            "append"
        } else {
            "retain"
        };
        let mut event = hs_store::DocumentEvent::new(input.id, kind);
        event.facts_added = part.new_ids.len();
        event.facts_removed = window.remove.len();
        event.observations_removed = part.observations_removed.clone();
        PgStore::append_document_event_in(tx, scope.schema, input.bank, operation, &event).await?;
    }
    if window.final_part {
        let completed = RetainCompleted {
            unit_ids: &outcome.unit_ids,
            written,
            ann: RetainAnnCheckpoint {
                minimum: Some(input.items[0].profile.config.semantic_link_min_similarity),
                atomic_seeds: (window.part_end.is_none() && plan.resume_end == 0)
                    .then(|| part.new_ids.to_vec()),
            },
        };
        if let Some(operation) = scope.operation {
            PgStore::checkpoint_retain_in(
                tx,
                scope.schema,
                input.bank,
                operation,
                input.id,
                &completed,
            )
            .await?;
        }
        return Ok(Some(completed.ann));
    }
    if let (Some(operation), Some(end)) = (scope.operation, window.part_end) {
        PgStore::checkpoint_retain_part_in(
            tx,
            scope.schema,
            input.bank,
            operation,
            input.id,
            &RetainPartCheckpoint {
                end,
                version: part.version.clone(),
                bank_identity: scope.bank_identity,
                fingerprint: plan.fingerprint.clone().ok_or(Error::Replan)?,
                mutated: part.mutated,
                written: Some(written),
            },
        )
        .await?;
    }
    Ok(None)
}

fn refresh_document_ids<'a>(
    ann: &RetainAnnCheckpoint,
    ids: impl IntoIterator<Item = &'a Vec<MemoryId>>,
) -> Vec<MemoryId> {
    if ann.atomic_seeds.is_some() {
        Vec::new()
    } else {
        ids.into_iter().flatten().copied().collect()
    }
}

struct ExtractedChunk<'a> {
    chunk: &'a PlannedChunk,
    facts: Vec<Fact>,
    usage: TokenUsage,
    reservation: BudgetReservation,
}

async fn extract_window<'a>(
    scope: &CommitScope<'_>,
    plan: &'a Plan,
    range: Range<usize>,
    extractor: &Extractor<'a>,
    concurrency: usize,
) -> Result<Vec<ExtractedChunk<'a>>> {
    let mut results = stream::iter(plan.chunks[range].iter().filter(|chunk| !chunk.kept()))
        .map(|chunk| async move {
            scope.ctx.check_cancelled()?;
            let message = chunk_prompt(plan, chunk)?;
            let (facts, usage, reservation) = extractor
                .extract(&message, scope.input.items, chunk.item, chunk.date())
                .await?;
            Ok::<_, Error>(ExtractedChunk {
                chunk,
                facts,
                usage,
                reservation,
            })
        })
        .buffer_unordered(concurrency)
        .try_collect::<Vec<_>>()
        .await?;
    // LLM requests replenish independently, but facts and causal offsets use
    // the original chunk order. Reservations remain held until consumption.
    results.sort_unstable_by_key(|result| result.chunk.index);
    Ok(results)
}

fn chunk_prompt<'a>(plan: &'a Plan, chunk: &'a PlannedChunk) -> Result<ChunkPrompt<'a>> {
    let index = usize::try_from(chunk.index)
        .map_err(|_| Error::BadRequest("Invalid retain chunk index".into()))?;
    let text = chunk.text.as_deref().ok_or(Error::Replan)?;
    Ok(ChunkPrompt {
        text,
        index,
        total: plan.chunks.len(),
        before: index
            .checked_sub(1)
            .and_then(|i| plan.chunks.get(i))
            .and_then(|chunk| chunk.text.as_deref())
            .unwrap_or_default(),
        after: plan
            .chunks
            .get(index + 1)
            .and_then(|chunk| chunk.text.as_deref())
            .unwrap_or_default(),
    })
}

async fn within_batch(
    prepared: &Prepared,
    minimum: f64,
    ctx: &RequestContext,
    slots: &Arc<tokio::sync::Semaphore>,
) -> Result<Vec<(usize, usize, f64)>> {
    let Some(first) = prepared.facts.first().filter(|_| prepared.facts.len() > 1) else {
        return Ok(Vec::new());
    };
    let width = first.vector.as_slice().len();
    let count = prepared.facts.len();
    let mut values = Vec::with_capacity(
        count
            .checked_mul(width)
            .ok_or_else(|| Error::BadRequest("Retain similarity matrix is too large".into()))?,
    );
    for fact in &prepared.facts {
        let vector = fact.vector.as_slice();
        if vector.len() != width {
            return Err(Error::BadRequest(
                "Inconsistent retain embedding dimensions".into(),
            ));
        }
        values.extend_from_slice(vector);
    }
    let cancel = ctx.cancel.clone();
    // Transfer a contiguous copy to the blocking worker; normalization and
    // matrix multiplication both run off the async executor.
    hs_core::cpu::bounded_cpu(slots, move || {
        let mut values =
            ndarray::Array2::from_shape_vec((count, width), values).map_err(anyhow::Error::from)?;
        let mut valid = Vec::with_capacity(count);
        for mut row in values.rows_mut() {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let norm = row
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            valid.push(norm > 0.0);
            if norm > 0.0 {
                for value in &mut row {
                    // Wide accumulation avoids overflow during cosine normalization.
                    #[allow(clippy::cast_possible_truncation)]
                    let coordinate = (f64::from(*value) / norm) as f32;
                    *value = coordinate;
                }
            }
        }
        let mut links = Vec::new();
        let mut scores = ndarray::Array2::zeros((32.min(count), count));
        let mut best = Vec::with_capacity(count);
        for start in (0..count).step_by(32) {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let end = (start + 32).min(count);
            let mut block = scores.slice_mut(ndarray::s![..end - start, ..]);
            ndarray::linalg::general_mat_mul(
                1.0,
                &values.slice(ndarray::s![start..end, ..]),
                &values.t(),
                0.0,
                &mut block,
            );
            for (index, row) in block.rows().into_iter().enumerate() {
                let from = start + index;
                if !valid[from] {
                    continue;
                }
                best.extend(row.iter().copied().enumerate().filter_map(|(to, score)| {
                    let score = f64::from(score).min(1.0);
                    (to != from && valid[to] && score >= minimum).then_some((to, score))
                }));
                if best.len() > 50 {
                    best.select_nth_unstable_by(50, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    best.truncate(50);
                }
                links.extend(best.drain(..).map(|(to, score)| (from, to, score)));
            }
        }
        Ok(links)
    })
    .await?
}

fn build_links<'a>(
    facts: impl IntoIterator<Item = &'a PreparedFact>,
    ids: &[MemoryId],
    neighbors: &[RetainNeighbor],
    within: Vec<(usize, usize, f64)>,
) -> Vec<NewLink> {
    let mut seen = HashSet::new();
    let mut links = Vec::new();
    let mut temporal = vec![Vec::new(); ids.len()];
    for neighbor in neighbors {
        if let Some(id) = ids.get(neighbor.index) {
            if neighbor.temporal {
                temporal[neighbor.index].push((neighbor.other, neighbor.weight));
            } else {
                push_link(
                    &mut links,
                    &mut seen,
                    *id,
                    neighbor.other,
                    LinkType::Semantic,
                    neighbor.weight,
                );
            }
        }
    }
    let mut times = [Vec::new(), Vec::new()];
    for (index, fact) in facts.into_iter().enumerate() {
        if let Some(at) = fact.dates.start.or(fact.dates.mentioned).or(fact.dates.at) {
            times[usize::from(fact.fact.kind == FactType::Experience)].push((at, index));
        }
        for (target, kind) in &fact.fact.causal {
            if let (Some(from), Some(to)) = (ids.get(index), ids.get(*target)) {
                push_link(&mut links, &mut seen, *from, *to, *kind, 1.0);
                if matches!(kind, LinkType::CausedBy | LinkType::Causes) {
                    let reverse = if *kind == LinkType::CausedBy {
                        LinkType::Causes
                    } else {
                        LinkType::CausedBy
                    };
                    push_link(&mut links, &mut seen, *to, *from, reverse, 1.0);
                }
            }
        }
    }
    for group in &mut times {
        group.sort_unstable();
        for (index, &(at, from)) in group.iter().enumerate() {
            for &(later, to) in group.iter().skip(index + 1).take(20) {
                if let Some(weight) = temporal_weight(at, later) {
                    temporal[from].push((ids[to], weight));
                    temporal[to].push((ids[from], weight));
                } else {
                    break;
                }
            }
        }
    }
    let new: HashSet<_> = ids.iter().copied().collect();
    for (id, mut choices) in ids.iter().zip(temporal) {
        choices.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (other, score) in choices.into_iter().take(20) {
            push_link(&mut links, &mut seen, *id, other, LinkType::Temporal, score);
            if !new.contains(&other) {
                push_link(&mut links, &mut seen, other, *id, LinkType::Temporal, score);
            }
        }
    }
    links.extend(within.into_iter().map(|(from, to, weight)| NewLink {
        from_unit_id: ids[from],
        to_unit_id: ids[to],
        link_type: LinkType::Semantic,
        entity_id: None,
        weight,
    }));
    links
}

fn push_link(
    links: &mut Vec<NewLink>,
    seen: &mut HashSet<(MemoryId, MemoryId, u8)>,
    from: MemoryId,
    to: MemoryId,
    kind: LinkType,
    weight: f64,
) {
    if from != to && seen.insert((from, to, kind as u8)) {
        links.push(NewLink {
            from_unit_id: from,
            to_unit_id: to,
            link_type: kind,
            entity_id: None,
            weight,
        });
    }
}

fn temporal_weight(a: Timestamp, b: Timestamp) -> Option<f64> {
    let milliseconds = b.as_millisecond().abs_diff(a.as_millisecond());
    let delta = u32::try_from(milliseconds).ok()?;
    (delta <= 86_400_000).then(|| (1.0 - f64::from(delta) / 86_400_000.0).max(0.3))
}

fn temporal_offset(position: usize) -> SignedDuration {
    SignedDuration::from_millis(
        i64::try_from(position)
            .unwrap_or(i64::MAX)
            .saturating_mul(10),
    )
}

fn shift(at: Option<Timestamp>, offset: SignedDuration) -> Result<Option<Timestamp>> {
    at.map(|at| {
        at.checked_add(offset)
            .map_err(|_| Error::BadRequest("Retain timestamp exceeds the supported range".into()))
    })
    .transpose()
}

fn augment(fact: &Fact, dates: &FactDates, zone: &TimeZone) -> String {
    augment_text(
        &fact.text,
        fact.entities.iter().map(|entity| entity.text.as_str()),
        dates,
        zone,
    )
}

pub(crate) fn reembed_fact_text(row: &hs_store::reembed::ReembedRow, zone: &TimeZone) -> String {
    augment_text(
        &row.text,
        row.entities.iter().map(String::as_str),
        &FactDates {
            at: None,
            mentioned: row.mentioned_at,
            start: row.occurred_start,
            end: row.occurred_end,
        },
        zone,
    )
}

fn augment_text<'a>(
    source: &str,
    names: impl IntoIterator<Item = &'a str>,
    dates: &FactDates,
    zone: &TimeZone,
) -> String {
    use std::fmt::Write;
    let mut text = source.to_owned();
    if let Some(date) = dates.start.or(dates.mentioned) {
        let date = format_readable_date(&date.to_zoned_datetime(zone.clone()));
        if let Some(end) = dates.end.filter(|end| Some(*end) != dates.start) {
            let _ = write!(
                text,
                " (happened from {date} to {})",
                format_readable_date(&end.to_zoned_datetime(zone.clone()))
            );
        } else {
            let _ = write!(text, " (happened in {date})");
        }
    }
    let mut entities = names.into_iter().collect::<BTreeSet<_>>().into_iter();
    if let Some(first) = entities.next() {
        text.push_str(" [");
        text.push_str(first);
        for entity in entities {
            text.push_str(", ");
            text.push_str(entity);
        }
        text.push(']');
    }
    text
}

fn item_zone(config: &HindsightConfig, timestamp: &TimestampArg) -> Result<TimeZone> {
    if let TimestampArg::At(raw) = timestamp
        && let Ok(pieces) = jiff::fmt::temporal::Pieces::parse(raw)
        && let Some(offset) = pieces.to_numeric_offset()
    {
        return Ok(TimeZone::fixed(offset));
    }
    TimeZone::get(&config.default_timezone)
        .map_err(|_| Error::BadRequest("Invalid retain timezone".into()))
}

fn sanitize_item(mut item: RetainItem) -> Result<RetainItem> {
    normalize_content(&mut item.content)?;
    Ok(sanitize_item_fields(item))
}

fn normalize_content(content: &mut Content) -> Result<()> {
    let text = std::mem::replace(content, Content::Text(String::new())).into_text()?;
    *content = Content::Text(text);
    Ok(())
}

fn sanitize_item_fields(mut item: RetainItem) -> RetainItem {
    item.context = item.context.map(clean);
    item.strategy = item.strategy.map(clean);
    if let TimestampArg::At(value) = &mut item.timestamp {
        *value = clean(std::mem::take(value));
    }
    if let Some(hs_core::config::ObservationScopes::Scopes(scopes)) = &mut item.observation_scopes {
        for tag in scopes.iter_mut().flatten() {
            *tag = clean(std::mem::take(tag));
        }
    }
    item.metadata = item.metadata.map(|metadata| {
        metadata
            .into_iter()
            .map(|(k, v)| (clean(k), clean(v)))
            .collect()
    });
    if let Some(tags) = &mut item.tags {
        for tag in tags {
            *tag = clean(std::mem::take(tag));
        }
    }
    if let Some(entities) = &mut item.entities {
        for entity in entities {
            entity.text = clean(std::mem::take(&mut entity.text));
        }
    }
    item
}

struct RetainProfile {
    config: Arc<HindsightConfig>,
    prompt: Option<Arc<ExtractionPrompt>>,
    labels: normalize::LabelRules,
    fingerprint: Option<String>,
}

impl RetainProfile {
    fn build(config: Arc<HindsightConfig>, recovery: bool) -> Result<Self> {
        let labels = normalize::LabelRules::compile(config.entity_labels.as_ref());
        let prompt = ExtractionPrompt::shared(&config, &labels)?;
        let fingerprint = if recovery {
            Some(plan::hash(&serde_json::to_string(&json!({
            "system":prompt.as_ref().map(|prompt| &prompt.system),
            "schema":prompt.as_ref().map(|prompt| &prompt.schema),
            "mode":config.retain_extraction_mode,
            "mission":config.retain_mission,
            "context_tokens":config.retain_chunk_context_tokens,
            "tokenizer":config.tokenizer_encoding,
            "timezone":config.default_timezone,
            "labels":config.entity_labels,
            "scopes":config.default_observation_scopes,
            "free_form":config.entities_allow_free_form,
            "causal":config.retain_extract_causal_links,
            "store_text":config.store_document_text,
            "model":config.retain_llm.model,
            "provider":config.retain_llm.provider.as_str(),
            "base_url":config.retain_llm.base_url,
            "temperature":config.retain_llm.temperature,
            "completion_tokens":config.retain_max_completion_tokens,
            "semantic_threshold":config.semantic_link_min_similarity,
            "entity_thresholds":[config.entity_trgm_similarity_threshold,config.entity_merge_min_similarity,config.entity_intrabatch_merge_similarity],
        })).map_err(anyhow::Error::from)?))
        } else {
            None
        };
        Ok(Self {
            config,
            prompt,
            labels,
            fingerprint,
        })
    }
}

type RetainGroup = (String, Vec<(usize, RetainItem)>);

struct ValidatedItem {
    input: RetainItem,
    strategy: Option<String>,
    config: Arc<HindsightConfig>,
    zone: TimeZone,
    at: Option<Timestamp>,
}

fn validate_item(
    input: RetainItem,
    bank_config: &Arc<HindsightConfig>,
    now: Timestamp,
    configs: &mut HashMap<Option<String>, Arc<HindsightConfig>>,
) -> Result<ValidatedItem> {
    let input = sanitize_item_fields(input);
    let strategy = input
        .strategy
        .as_deref()
        .or(bank_config.retain_default_strategy.as_deref())
        .map(str::to_owned);
    let config = if let Some(config) = configs.get(&strategy) {
        config.clone()
    } else {
        let config = if strategy.is_none() {
            bank_config.clone()
        } else {
            Arc::new(apply_strategy(bank_config, strategy.as_deref())?)
        };
        configs.insert(strategy.clone(), config.clone());
        config
    };
    if input.update_mode == Some(UpdateMode::Append) {
        validate_append_storage(&config)?;
    }
    let zone = item_zone(&config, &input.timestamp)?;
    let at = input.timestamp.resolve(now, &zone)?;
    Ok(ValidatedItem {
        input,
        strategy,
        config,
        zone,
        at,
    })
}

fn prepare_items(
    groups: Vec<RetainGroup>,
    bank_config: &Arc<HindsightConfig>,
    now: Timestamp,
    document_tags: &[String],
    recovery: bool,
) -> Result<Vec<(String, Arc<[Item]>)>> {
    let mut prepared = Vec::with_capacity(groups.len());
    let mut configs = HashMap::new();
    let mut profiles = HashMap::new();
    for (id, items) in groups {
        let mut documents = Vec::with_capacity(items.len());
        for (index, input) in items {
            let ValidatedItem {
                input,
                strategy,
                config,
                zone,
                at,
            } = validate_item(input, bank_config, now, &mut configs)?;
            let profile = if let Some(profile) = profiles.get(&strategy) {
                Arc::clone(profile)
            } else {
                let profile = Arc::new(RetainProfile::build(config, recovery)?);
                profiles.insert(strategy, profile.clone());
                profile
            };
            documents.push(Item::new(index, input, profile, zone, at, document_tags)?);
        }
        prepared.push((id, Arc::from(documents)));
    }
    Ok(prepared)
}

fn group_items(items: Vec<RetainItem>) -> Result<Vec<RetainGroup>> {
    validate_append_ids(&items)?;
    let unified = items
        .iter()
        .all(|item| item.document_id.as_deref().is_none_or(str::is_empty))
        .then(|| Uuid::new_v4().to_string());
    let mut indices = HashMap::new();
    let mut groups = Vec::<(_, Vec<_>)>::new();
    for (index, item) in items.into_iter().enumerate() {
        let id = item
            .document_id
            .clone()
            .map(clean)
            .filter(|id| !id.is_empty())
            .or_else(|| unified.clone())
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let group = *indices.entry(id.clone()).or_insert_with(|| {
            groups.push((id, Vec::new()));
            groups.len() - 1
        });
        groups[group].1.push((index, item));
    }
    for (_, items) in &groups {
        let append = items[0].1.update_mode == Some(UpdateMode::Append);
        if items
            .iter()
            .any(|(_, item)| (item.update_mode == Some(UpdateMode::Append)) != append)
        {
            return Err(Error::BadRequest(
                "A document cannot be replaced and appended in the same request".into(),
            ));
        }
    }
    Ok(groups)
}

fn map_checkpoint(
    result: &mut RetainOutcome,
    items: &[Item],
    units: Vec<hs_store::RetainedUnit>,
) -> Result<()> {
    let mut group = Vec::new();
    for item in items {
        group.extend(std::iter::repeat_n(
            item.index,
            plan::chunk_text(item.text(), item)?.len(),
        ));
    }
    for unit in units {
        let chunk = unit
            .chunk_id
            .as_deref()
            .and_then(|key| key.rsplit_once('_'))
            .and_then(|(_, index)| index.parse::<usize>().ok());
        let item = chunk
            .and_then(|i| group.get(i))
            .copied()
            .unwrap_or(items[0].index);
        result.unit_ids[item].push(unit.id);
    }
    Ok(())
}

fn queued(
    bank: &str,
    doc: &str,
    items: &[RetainItem],
    opts: &RetainOptions,
    ctx: &RequestContext,
) -> Result<NewOperation> {
    let id = Uuid::new_v4();
    let contents: Vec<_> = items.iter().map(QueuedItemRef).collect();
    Ok(NewOperation {
        id,
        operation_type: "retain".into(),
        serialization_key: Some(doc.into()),
        payload: hs_core::QueuedAuthorization::attach(
            ctx,
            json!({"type":"batch_retain","bank_id":bank,"operation_id":id,"contents":contents,"document_tags":opts.document_tags}),
        )?,
    })
}

fn validate_append_ids(items: &[RetainItem]) -> Result<()> {
    if items.iter().any(|item| {
        item.update_mode == Some(UpdateMode::Append)
            && item
                .document_id
                .as_deref()
                .is_none_or(|id| clean(id.into()).is_empty())
    }) {
        return Err(Error::BadRequest("Append requires a document_id".into()));
    }
    Ok(())
}

fn validate_append_storage(config: &HindsightConfig) -> Result<()> {
    if !config.store_document_text {
        return Err(Error::BadRequest(
            "Append requires document text storage".into(),
        ));
    }
    Ok(())
}

fn validate_bank(bank: &str) -> Result<()> {
    if bank.trim().is_empty() || bank.contains('\0') {
        return Err(Error::BadRequest(
            "Retain requires a valid bank identifier".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ann_refresh_uses_document_ids_only_for_streamed_parts() {
        let ids = vec![
            vec![Uuid::from_u128(1), Uuid::from_u128(2)],
            vec![Uuid::from_u128(3)],
        ];
        let atomic = RetainAnnCheckpoint {
            atomic_seeds: Some(vec![Uuid::from_u128(3)]),
            minimum: Some(0.7),
        };
        assert_eq!(refresh_document_ids(&atomic, &ids), Vec::<MemoryId>::new());
        let streamed = RetainAnnCheckpoint {
            atomic_seeds: None,
            minimum: Some(0.7),
        };
        assert_eq!(
            refresh_document_ids(&streamed, &ids),
            [Uuid::from_u128(1), Uuid::from_u128(2), Uuid::from_u128(3)]
        );
    }

    #[test]
    fn memory_budget_shares_buffered_reservations_and_releases_discarded_replies() {
        let budget = MemoryBudget::new(100);
        let mut buffered = budget.reserve(40).unwrap();
        let mut parsing = budget.reserve(30).unwrap();
        assert!(matches!(parsing.add(31), Err(Error::BadRequest(_))));
        parsing.add(20).unwrap();
        buffered.merge(parsing);
        assert!(budget.reserve(11).is_err());
        buffered.release(40);
        budget.charge(20).unwrap();
        drop(buffered);
        assert!(budget.reserve(80).is_ok());
        assert!(budget.reserve(81).is_err());
    }

    #[tokio::test]
    async fn within_batch_reuses_blocks_and_keeps_top_k_without_zero_vectors() {
        let ctx = RequestContext::default();
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let mut prepared = Prepared {
            facts: (0..66)
                .map(|index| PreparedFact {
                    fact: Fact::chunk("source"),
                    dates: FactDates {
                        at: None,
                        mentioned: None,
                        start: None,
                        end: None,
                    },
                    item: 0,
                    chunk: 0,
                    vector: Vector::from(if index == 65 {
                        vec![0.0, 0.0]
                    } else {
                        vec![1.0, 0.0]
                    }),
                })
                .collect(),
            usage: TokenUsage::default(),
            tokens: 0,
        };
        let links = within_batch(&prepared, 0.7, &ctx, &slots).await.unwrap();
        assert_eq!(links.len(), 65 * 50);
        for from in 0..65 {
            let targets: HashSet<_> = links
                .iter()
                .filter(|(seed, _, _)| *seed == from)
                .map(|(_, target, score)| {
                    assert!((score - 1.0).abs() < f64::EPSILON);
                    *target
                })
                .collect();
            assert_eq!(
                targets,
                (0..65).filter(|target| *target != from).take(50).collect()
            );
        }
        assert!(links.iter().all(|(from, to, _)| *from != 65 && *to != 65));
        ctx.cancel.cancel();
        assert!(matches!(
            within_batch(&prepared, 0.7, &ctx, &slots).await,
            Err(Error::Cancelled)
        ));
        prepared.facts[1].vector = Vector::from(vec![1.0, 0.0, 0.0]);
        assert!(matches!(
            within_batch(&prepared, 0.7, &RequestContext::default(), &slots).await,
            Err(Error::BadRequest(_))
        ));
    }

    #[test]
    fn queued_timestamp_preserves_missing_null_and_explicit_values() {
        use serde::Deserialize;
        for (input, expected) in [
            (json!({"content":"source"}), None),
            (
                json!({"content":"source","timestamp":"unset"}),
                Some(Value::Null),
            ),
            (
                json!({"content":"source","timestamp":"2025-01-01T00:00:00Z"}),
                Some(json!("2025-01-01T00:00:00Z")),
            ),
        ] {
            let item: RetainItem = serde_json::from_value(input).unwrap();
            let wire = serde_json::to_value(QueuedItemRef(&item)).unwrap();
            assert_eq!(wire.get("event_date"), expected.as_ref());
            assert!(wire.get("timestamp").is_none());
            let decoded = types::QueuedItemInput::deserialize(&wire)
                .unwrap()
                .into_item();
            assert_eq!(
                serde_json::to_value(decoded).unwrap(),
                serde_json::to_value(item).unwrap()
            );
        }
    }

    #[test]
    fn prompt_preview_keeps_mission_and_neighbors_in_the_user_turn() {
        let config: HindsightConfig = serde_json::from_value(json!({
            "retain_mission":"Remember confirmed decisions",
            "retain_chunk_context_tokens":100,
            "retain_extract_causal_links":false,
        }))
        .unwrap();
        let item = serde_json::from_value(json!({
            "content":"We agreed on Friday","timestamp":"2025-02-10T12:00:00+03:00",
            "context":"planning","metadata":{"source":"minutes"},
        }))
        .unwrap();
        let preview = build_chunk_prompt_parts(
            &config,
            &item,
            ChunkPrompt {
                text: "We agreed on Friday",
                index: 1,
                total: 3,
                before: "What is the deadline?",
                after: "Next topic.",
            },
            "2000-01-01T00:00:00Z".parse().unwrap(),
        )
        .unwrap()
        .unwrap();
        assert!(!preview.system.contains("Remember confirmed decisions"));
        assert!(preview.user.contains("Remember confirmed decisions"));
        assert!(
            preview
                .user
                .contains("Monday, February 10, 2025 (2025-02-10T12:00:00+03:00)")
        );
        assert!(preview.user.contains("Chunk: 2/3"));
        assert!(preview.user.contains("source: minutes"));
        assert!(preview.user.contains("CONTEXT ONLY"));
        assert!(
            !serde_json::to_string(&preview.schema)
                .unwrap()
                .contains("causal_relations")
        );
    }
}
