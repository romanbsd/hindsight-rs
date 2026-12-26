//! Isolated knowledge-bank retrieval and file publication. No extraction LLM is involved.
mod media;
mod passages;
mod providers;
mod settings;
use std::collections::{BTreeSet, HashSet};

use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{AsyncOperation, Budget, TagGroup, TagsMatch},
};
use hs_store::{
    NewOperation, PgStore,
    knowledge::{
        KnowledgeCandidate, KnowledgeDocument, KnowledgeListFilter, KnowledgePassage,
        KnowledgeRankQuery, KnowledgeSearchFilter, KnowledgeSource,
    },
    tags::TagFilter,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::MemoryEngine;
use settings::Settings;

type PdfInput = ((usize, &'static str, usize), passages::Draft);
type ExtraVector = (String, i32, Vec<f32>);

#[derive(Clone, Debug, Deserialize)]
pub struct KnowledgeTextItem {
    pub document_id: Option<String>,
    pub text: String,
    pub filename: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub strategy: Option<String>,
}

#[derive(Clone, Debug)]
pub struct KnowledgeUpload {
    pub document_id: Option<String>,
    pub bytes: Vec<u8>,
    pub filename: Option<String>,
    pub content_type: String,
    pub tags: Vec<String>,
    pub strategy: Option<String>,
}
impl From<KnowledgeTextItem> for KnowledgeUpload {
    fn from(item: KnowledgeTextItem) -> Self {
        Self {
            document_id: item.document_id,
            bytes: item.text.into_bytes(),
            filename: item.filename,
            content_type: "text/markdown".into(),
            tags: item.tags,
            strategy: item.strategy,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct KnowledgeIngestResult {
    pub document_ids: Vec<String>,
    pub operation_ids: Vec<Uuid>,
    pub unchanged_document_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct QueuedIngest {
    sources: Vec<KnowledgeSource>,
    settings: Settings,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct KnowledgeSearch {
    pub query: Option<String>,
    pub query_image: Option<String>,
    pub query_video: Option<String>,
    pub budget: Budget,
    #[serde(default = "default_tokens")]
    pub max_tokens: usize,
    pub tags: Option<Vec<String>>,
    pub tags_match: TagsMatch,
    pub tag_groups: Option<Vec<TagGroup>>,
    pub document_ids: Option<Vec<String>>,
    pub media_types: Option<Vec<String>>,
    pub enable_reranking: Option<bool>,
    pub trace: bool,
}
fn default_tokens() -> usize {
    4096
}
impl Default for KnowledgeSearch {
    fn default() -> Self {
        Self {
            query: None,
            query_image: None,
            query_video: None,
            budget: Budget::Mid,
            max_tokens: 4096,
            tags: None,
            tags_match: TagsMatch::Any,
            tag_groups: None,
            document_ids: None,
            media_types: None,
            enable_reranking: None,
            trace: false,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct KnowledgeDocumentsQuery {
    pub limit: Option<i64>,
    pub offset: Option<i64>,
    pub status: Option<String>,
    pub media_type: Option<String>,
    pub q: Option<String>,
    pub tags: Option<Vec<String>>,
}

fn url(bank: &str, document: &str) -> String {
    format!(
        "/v1/default/knowledge-banks/{}/documents/{}",
        hs_store::file_key_segment(bank),
        hs_store::file_key_segment(document)
    )
}
fn doc_value(bank: &str, d: &KnowledgeDocument) -> Result<Value> {
    let mut value = serde_json::to_value(d).map_err(anyhow::Error::from)?;
    value["document_url"] = json!(format!("{}/file", url(bank, &d.document_id)));
    Ok(value)
}
fn passage_value(bank: &str, doc: &str, media: &str, p: &KnowledgePassage) -> Value {
    json!({"index":p.index,"media_type":media,"text":p.text,"page":p.page,"start_ms":p.start_ms,"end_ms":p.end_ms,
        "passage_url":p.media_key.as_ref().map(|_|format!("{}/passages/{}/media",url(bank,doc),p.index))})
}
fn visible(d: &KnowledgeDocument, ctx: &RequestContext) -> bool {
    TagFilter::matches_groups(&ctx.tag_scope, Some(&d.tags))
}

fn require_whole_bank(ctx: &RequestContext) -> Result<()> {
    if !ctx.tag_scope.is_empty() || ctx.write_tag_scope.is_some() {
        return Err(Error::Forbidden(
            "Knowledge bank-wide operation requires unrestricted access".into(),
        ));
    }
    Ok(())
}

/// Validate knowledge configuration without initializing a local or remote provider.
/// D-108: the default text provider is usable; reject unsupported local multimodal settings.
pub(crate) fn validate_config(config: &HindsightConfig) -> Result<()> {
    if !config.enable_kb {
        return Ok(());
    }
    Settings::resolve(config, &json!({}))?;
    for (name, value) in [
        ("KB_EMBEDDINGS_BATCH_SIZE", config.kb_embeddings_batch_size),
        (
            "KB_EMBEDDINGS_MAX_IN_FLIGHT",
            config.kb_embeddings_max_in_flight,
        ),
        ("KB_RERANKER_MAX_TOKENS", config.kb_reranker_max_tokens),
        ("KB_MAX_IMAGE_MEGAPIXELS", config.kb_max_image_megapixels),
        ("KB_MAX_FILE_MB", config.kb_max_file_mb),
        ("KB_INGEST_CHILD_BYTES", config.kb_ingest_child_bytes),
        (
            "KB_INGEST_MEMORY_BUDGET_MB",
            config.kb_ingest_memory_budget_mb,
        ),
    ] {
        if value <= 0 || usize::try_from(value).is_err() {
            return Err(Error::BadRequest(format!("{name} must be positive")));
        }
    }
    if config.kb_max_video_work_seconds < 0 {
        return Err(Error::BadRequest(
            "KB_MAX_VIDEO_WORK_SECONDS must be nonnegative".into(),
        ));
    }
    if config
        .kb_embeddings_dimensions
        .is_some_and(|d| !(1..=16_000).contains(&d))
    {
        return Err(Error::BadRequest("Invalid KB_EMBEDDINGS_DIMENSIONS".into()));
    }
    if config.reflect_kb_search_max_images < 0
        || !matches!(
            config.reflect_kb_search_budget.as_str(),
            "low" | "mid" | "high"
        )
    {
        return Err(Error::BadRequest(
            "Invalid linked knowledge search configuration".into(),
        ));
    }
    if !matches!(
        config.kb_embeddings_provider.as_str(),
        "text" | "gemini" | "voyage" | "cohere" | "openai"
    ) {
        return Err(Error::BadRequest(format!(
            "Unsupported KB_EMBEDDINGS_PROVIDER '{}'",
            config.kb_embeddings_provider
        )));
    }
    if config.kb_embeddings_provider == "openai"
        && (config
            .kb_embeddings_base_url
            .as_deref()
            .is_none_or(|url| url.trim().is_empty())
            || config
                .kb_embeddings_model
                .as_deref()
                .is_none_or(|model| model.trim().is_empty()))
    {
        return Err(Error::BadRequest("OpenAI-compatible knowledge embedding requires KB_EMBEDDINGS_BASE_URL and KB_EMBEDDINGS_MODEL".into()));
    }
    if config
        .kb_embeddings_modalities
        .as_ref()
        .is_some_and(|values| {
            values
                .iter()
                .any(|v| !matches!(v.as_str(), "text" | "image" | "audio" | "video"))
        })
    {
        return Err(Error::BadRequest(
            "Unknown KB_EMBEDDINGS_MODALITIES value".into(),
        ));
    }
    if ![config.kb_keyword_weight, config.kb_pdf_text_weight]
        .into_iter()
        .all(|value| (0.0..=1.0).contains(&value))
    {
        return Err(Error::BadRequest(
            "Knowledge scoring weights must be between 0 and 1".into(),
        ));
    }
    for setting in [&config.kb_embeddings_base_url, &config.kb_reranker_url] {
        if let Some(url) = setting.as_deref()
            && hs_core::config::LlmProvider::OpenAi
                .http_endpoint(url)
                .is_err()
        {
            return Err(Error::BadRequest(
                "Knowledge provider URL must use HTTP(S) without credentials, query, or fragment"
                    .into(),
            ));
        }
    }
    Ok(())
}

impl MemoryEngine {
    /// The knowledge service gate. All entry points call this before processing files.
    /// # Errors
    /// Rejects disabled or cancelled requests.
    pub fn knowledge_enabled(&self, ctx: &RequestContext) -> Result<()> {
        ctx.check_cancelled()?;
        if !self.config.enable_kb {
            return Err(Error::NotFound("Not Found".into()));
        }
        Ok(())
    }
    /// Resolve and authorize a knowledge bank, ensuring memory banks cannot cross the API.
    /// # Errors
    /// Rejects disabled, unauthorized or missing banks.
    pub async fn knowledge_access(
        &self,
        bank: &str,
        operation: &str,
        write: bool,
        creates: bool,
        ctx: &RequestContext,
    ) -> Result<RequestContext> {
        self.knowledge_enabled(ctx)?;
        let mut ctx = self
            .authorize_knowledge_bank(bank, operation, write, creates, ctx)
            .await?;
        if !creates {
            let existing = self.store.get_bank(&self.schema(&ctx)?, bank).await?;
            match existing {
                Some(row) if row.kind == "knowledge" => {
                    if ctx
                        .trace_bank_identity
                        .as_ref()
                        .is_none_or(|(resolved, _)| resolved != bank)
                    {
                        ctx.trace_bank_identity = Some((bank.to_owned(), row.internal_id));
                    }
                }
                Some(_) => return Err(Error::BadRequest(format!("'{bank}' is a memory bank"))),
                None => {
                    return Err(Error::NotFound(format!(
                        "Knowledge bank '{bank}' not found"
                    )));
                }
            }
        }
        Ok(ctx)
    }

    async fn authorize_knowledge_bank(
        &self,
        bank: &str,
        operation: &str,
        write: bool,
        creates: bool,
        ctx: &RequestContext,
    ) -> Result<RequestContext> {
        let mut ctx = self.context(ctx);
        ctx.check_cancelled()?;
        if ctx.internal {
            return Ok(ctx);
        }
        self.authorize_bank(bank, operation, write, creates, &mut ctx)
            .await?;
        if let Some(validator) = self.validator() {
            let access = crate::ext::BankAccess {
                bank,
                operation,
                ctx: &ctx,
            };
            if write {
                validator
                    .validate_knowledge_bank_write(access)
                    .await
                    .accepted()?;
            } else {
                validator
                    .validate_knowledge_bank_read(access)
                    .await
                    .accepted()?;
            }
            if creates {
                validator
                    .validate_create_knowledge_bank(access)
                    .await
                    .accepted()?;
            }
        }
        Ok(ctx)
    }

    /// Idempotently create a knowledge bank, shared name namespace enforced.
    /// # Errors
    /// Returns authorization and storage errors.
    pub async fn create_knowledge_bank(&self, bank: &str, ctx: &RequestContext) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "create_knowledge_bank", true, true, ctx)
            .await?;
        require_whole_bank(&ctx)?;
        let s = self.schema(&ctx)?;
        self.store.create_knowledge_bank(&s, bank).await?;
        let row = self
            .store
            .knowledge_bank_stats(&s, bank)
            .await?
            .ok_or_else(|| Error::NotFound(format!("Knowledge bank '{bank}' not found")))?;
        serde_json::to_value(row).map_err(|error| Error::Other(error.into()))
    }
    /// Get bank-level aggregate counts.
    /// # Errors
    /// Returns missing bank or storage errors.
    pub async fn knowledge_bank_statistics(
        &self,
        bank: &str,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "get_knowledge_bank", false, false, ctx)
            .await?;
        require_whole_bank(&ctx)?;
        let row = self
            .store
            .knowledge_bank_stats(&self.schema(&ctx)?, bank)
            .await?
            .ok_or_else(|| Error::NotFound(format!("Knowledge bank '{bank}' not found")))?;
        serde_json::to_value(row).map_err(|e| Error::Other(e.into()))
    }
    /// Page knowledge banks.
    /// # Errors
    /// Returns disabled service or storage errors.
    pub async fn list_knowledge_banks(
        &self,
        q: Option<&str>,
        limit: i64,
        offset: i64,
        ctx: &RequestContext,
    ) -> Result<Value> {
        self.knowledge_enabled(ctx)?;
        let ctx = self.context(ctx);
        let (limit, offset) = paging(limit, offset)?;
        let schema = self.schema(&ctx)?;
        let mut allowed = None;
        if let Some(validator) = self.validator() {
            let scope = validator.bank_list_scope(&ctx).await?;
            let mut ids = self
                .store
                .knowledge_bank_ids(&schema, q, scope.as_deref())
                .await?;
            if let Some(visible) = validator.filter_bank_list(&ctx, &ids).await? {
                let visible: HashSet<_> = visible.into_iter().collect();
                ids.retain(|id| visible.contains(id));
            }
            // Filter the complete matching ID set before applying pagination or
            // reading statistics; denied rows cannot affect the reported total.
            let mut visible = Vec::new();
            for id in ids {
                match self
                    .authorize_knowledge_bank(&id, "list_knowledge_banks", false, false, &ctx)
                    .await
                {
                    Ok(scope) if require_whole_bank(&scope).is_ok() => visible.push(id),
                    Ok(_)
                    | Err(
                        Error::Unauthorized(..)
                        | Error::Forbidden(_)
                        | Error::NotFound(_)
                        | Error::Rejected { .. }
                        | Error::Cancelled,
                    ) => {}
                    Err(error) => {
                        tracing::warn!(bank = %id, %error, "Knowledge bank omitted: access check failed");
                    }
                }
            }
            allowed = Some(visible);
        }
        ctx.check_cancelled()?;
        let (rows, total) = self
            .store
            .knowledge_banks(&schema, q, limit, offset, allowed.as_deref())
            .await?;
        Ok(json!({"banks":rows,"total":total,"limit":limit,"offset":offset}))
    }
    /// Delete the bank and referenced originals.
    /// # Errors
    /// Rejects denied or missing banks.
    pub async fn remove_knowledge_bank(&self, bank: &str, ctx: &RequestContext) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "delete_knowledge_bank", true, false, ctx)
            .await?;
        require_whole_bank(&ctx)?;
        self.store
            .delete_knowledge_bank(&self.schema(&ctx)?, bank)
            .await?;
        Ok(json!({"deleted":true}))
    }
    /// Read or update the bank's typed ingest settings.
    /// # Errors
    /// Rejects unsupported override fields or disabled config writes.
    pub async fn knowledge_bank_configuration(
        &self,
        bank: &str,
        updates: Option<Value>,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let write = updates.is_some();
        let ctx = self
            .knowledge_access(
                bank,
                if write {
                    "update_knowledge_bank_config"
                } else {
                    "get_knowledge_bank_config"
                },
                write,
                false,
                ctx,
            )
            .await?;
        require_whole_bank(&ctx)?;
        if write && !self.config.enable_bank_config_api {
            return Err(Error::NotFound("Bank configuration API is disabled. Set HINDSIGHT_API_ENABLE_BANK_CONFIG_API=true to re-enable.".into()));
        }
        let s = self.schema(&ctx)?;
        for _ in 0..4 {
            let old = self.store.knowledge_config(&s, bank).await?;
            let mut new = old.clone();
            if let Some(updates) = updates.as_ref() {
                settings::apply_updates(&self.config, &mut new, updates)?;
            }
            let (settings, overrides) = Settings::resolve(&self.config, &new)?;
            if new == old
                || self
                    .store
                    .replace_knowledge_config(&s, bank, &old, &new)
                    .await?
            {
                return Ok(json!({"bank_id":bank,"config":settings,"overrides":overrides}));
            }
        }
        Err(Error::Conflict(
            "Knowledge configuration changed concurrently".into(),
        ))
    }

    /// Register originals and process synchronously or submit durable byte-bounded children.
    /// # Errors
    /// Returns validation, authorization or provider errors.
    #[allow(clippy::too_many_lines)] // Cloud staging and native registration share one cleanup/rollback scope.
    pub async fn ingest_knowledge(
        &self,
        bank: &str,
        items: Vec<KnowledgeUpload>,
        asynchronous: bool,
        ctx: &RequestContext,
    ) -> Result<KnowledgeIngestResult> {
        let ctx = self
            .knowledge_access(bank, "ingest_knowledge_bank", true, false, ctx)
            .await?;
        let s = self.schema(&ctx)?;
        let raw = self.store.knowledge_config(&s, bank).await?;
        let (settings, _) = Settings::resolve(&self.config, &raw)?;
        let bytes = items
            .iter()
            .map(|item| item.bytes.len())
            .fold(0, usize::saturating_add);
        let config = self.config.clone();
        let settings_copy = settings.clone();
        let prefix = hs_store::file_key_prefix(&s, bank);
        let embedding_model = self.embedder.describe().model;
        let prep_ctx = ctx.clone();
        let prepared = self
            .cpu_work(bytes, move || {
                prepare_sources(
                    items,
                    &settings_copy,
                    &config,
                    &prefix,
                    &embedding_model,
                    &prep_ctx,
                )
            })
            .await??;
        if asynchronous {
            for (_, data) in &prepared {
                self.check_job_buffers(ingest_buffers(&self.config, data.len()))?;
            }
        }
        if !ctx.tag_scope.is_empty() || ctx.write_tag_scope.is_some() {
            let ids: Vec<_> = prepared
                .iter()
                .map(|(source, _)| source.document_id.as_str())
                .collect();
            for (_, tags) in self.store.knowledge_sources(&s, bank, &ids).await? {
                if !TagFilter::matches_groups(&ctx.tag_scope, Some(&tags)) {
                    return Err(Error::NotFound("Knowledge document not found".into()));
                }
                crate::ext::check_write_tags(&ctx, &tags)?;
            }
        }
        let cloud_backend = self.cloud_files().await?;
        let cloud = cloud_backend.is_some();
        let mut staged = Vec::new();
        if let Some(backend) = cloud_backend {
            let uploads: Vec<_> = prepared
                .iter()
                .map(|(source, bytes)| (source.storage_key.as_str(), bytes))
                .collect();
            staged.extend(
                prepared
                    .iter()
                    .map(|(source, _)| source.storage_key.clone()),
            );
            if let Err(error) =
                crate::files::put_cloud_files(backend.as_ref(), &uploads, &ctx).await
            {
                self.cleanup_unreferenced_files(bank, &staged, &ctx).await;
                return Err(error);
            }
        }
        let doc_ids = prepared
            .iter()
            .map(|(source, _)| source.document_id.clone())
            .collect();
        let transaction = hs_store::bank_commit!(self.store, &s, bank, async |tx| {
            let (mut accepted, mut unchanged, mut retired) = (Vec::new(), Vec::new(), Vec::new());
            let sources: Vec<_> = prepared.iter().map(|(source, _)| source).collect();
            let registration =
                PgStore::register_knowledge_sources_in(tx, &s, bank, &sources, &ctx).await?;
            if !cloud {
                let files: Vec<_> = prepared
                    .iter()
                    .zip(&registration)
                    .filter(|(_, (changed, _))| *changed)
                    .map(|((source, bytes), _)| (source.storage_key.as_str(), bytes.as_ref()))
                    .collect();
                PgStore::put_files_in(tx, &s, &files).await?;
            }
            for ((source, _), (changed, old)) in prepared.into_iter().zip(registration) {
                if changed {
                    retired.extend(old);
                    accepted.push(source);
                } else {
                    unchanged.push(source.document_id);
                    if cloud {
                        retired.push(source.storage_key);
                    }
                }
            }
            if cloud {
                PgStore::queue_cloud_cleanup_in(tx, &s, bank, &retired).await?;
            } else {
                PgStore::retire_knowledge_files_in(tx, &s, bank, &retired).await?;
            }
            let operations = if asynchronous && !accepted.is_empty() {
                let parent = Uuid::new_v4();
                let tasks = batch_tasks(&accepted, &settings, &self.config)?;
                PgStore::insert_knowledge_batch_in(tx, &s, bank, parent, &tasks).await?;
                vec![parent; accepted.len()]
            } else {
                Vec::new()
            };
            Ok((accepted, unchanged, operations))
        })
        .await;
        let (accepted, unchanged, operations) = match transaction {
            Ok(value) => value,
            Err(error) => {
                self.cleanup_unreferenced_files(bank, &staged, &ctx).await;
                return Err(error);
            }
        };
        if !asynchronous && !accepted.is_empty() {
            self.process_sources(bank, &accepted, &settings, &ctx)
                .await?;
        }
        Ok(KnowledgeIngestResult {
            document_ids: doc_ids,
            operation_ids: operations,
            unchanged_document_ids: unchanged,
        })
    }

    /// Process a durable child using the saved split configuration and source identities.
    /// # Errors
    /// Returns invalid payload, cancellation or processing failures.
    pub async fn run_queued_knowledge_ingest(
        &self,
        bank: &str,
        op: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let task: QueuedIngest = QueuedIngest::deserialize(
            op.task_payload
                .as_ref()
                .ok_or_else(|| Error::BadRequest("Missing knowledge ingest payload".into()))?,
        )
        .map_err(|e| Error::BadRequest(format!("Invalid knowledge ingest payload: {e}")))?;
        self.process_sources(bank, &task.sources, &task.settings, ctx)
            .await?;
        Ok(
            json!({"document_ids":task.sources.iter().map(|source| &source.document_id).collect::<Vec<_>>() }),
        )
    }
    async fn process_sources(
        &self,
        bank: &str,
        sources: &[KnowledgeSource],
        settings: &Settings,
        ctx: &RequestContext,
    ) -> Result<()> {
        let mut telemetry_context = self.context(ctx);
        if telemetry_context.trace_bank_identity.is_none() {
            let schema = self.schema(&telemetry_context)?;
            if let Some(id) = self.store.get_bank_identity(&schema, bank).await? {
                telemetry_context.trace_bank_identity = Some((bank.to_owned(), id));
            }
        }
        self.operation_trace(bank, "knowledge_ingest", &telemetry_context)
            .run(
                &telemetry_context,
                Box::pin(async {
                    let mut failed = Vec::new();
                    let s = self.schema(ctx)?;
                    for source in sources {
                        ctx.check_cancelled()?;
                        let current = self
                            .store
                            .knowledge_document(&s, bank, &source.document_id)
                            .await?;
                        if !current.as_ref().is_some_and(|doc| {
                            doc.storage_key.as_deref() == Some(source.storage_key.as_str())
                                && doc.content_hash == source.content_hash
                                && doc.status != "ready"
                        }) {
                            continue;
                        }
                        let result = hs_core::telemetry::OperationTrace::document(
                            Some(&source.document_id),
                            Box::pin(self.prepare_and_publish(bank, source, settings, ctx)),
                        )
                        .await;
                        if let Err(error) = result {
                            if matches!(error, Error::Cancelled) {
                                return Err(error);
                            }
                            if ctx.worker_claim.is_some()
                                && i64::from(ctx.retry_count) < self.config.worker_max_retries
                                && !matches!(
                                    error,
                                    Error::BadRequest(_)
                                        | Error::Validation(_)
                                        | Error::NotFound(_)
                                        | Error::Forbidden(_)
                                        | Error::Unauthorized(_, _)
                                        | Error::Gone(_)
                                )
                            {
                                return Err(error);
                            }

                            let message = error.to_string();
                            if self
                                .store
                                .fail_knowledge_source(
                                    &s,
                                    bank,
                                    source,
                                    &message,
                                    ctx.worker_claim.as_ref(),
                                )
                                .await?
                            {
                                failed.push(format!("'{}': {message}", source.document_id));
                            }
                        }
                    }
                    if failed.is_empty() {
                        Ok(())
                    } else {
                        Err(Error::BadRequest(format!(
                            "{} of {} documents failed; {}",
                            failed.len(),
                            sources.len(),
                            failed.join("; ")
                        )))
                    }
                }),
            )
            .await
    }
    async fn split_source(
        &self,
        bank: &str,
        source: &KnowledgeSource,
        settings: &Settings,
        ctx: &RequestContext,
    ) -> Result<Vec<passages::Draft>> {
        let data = self
            .load_bank_file(bank, &source.storage_key, ctx)
            .await?
            .ok_or_else(|| Error::NotFound("Knowledge source file missing".into()))?;
        let settings = settings.clone();
        let encoding = self.config.tokenizer_encoding;
        let is_pdf = source.content_type == "application/pdf";
        let kind = if is_pdf {
            Some(media::MediaKind::Pdf)
        } else {
            match source.media_type.as_str() {
                "image" => Some(media::MediaKind::Image),
                "audio" => Some(media::MediaKind::Audio),
                "video" => Some(media::MediaKind::Video),
                _ => None,
            }
        };
        let text_only = self.config.kb_embeddings_provider == "text";
        let mut prepared = None;
        if let Some(kind) = kind {
            if text_only && !is_pdf {
                return Err(Error::BadRequest(
                    "A multimodal embedding provider is required for this media type".into(),
                ));
            }
            let mut config = (*self.config).clone();
            settings.apply_to(&mut config);
            match media::split(&data, kind, &config, ctx).await {
                Ok(drafts) => {
                    let mut split = Vec::with_capacity(drafts.len());
                    for (i, draft) in drafts.into_iter().enumerate() {
                        let tokens = draft.text.as_deref().map_or(0, |t| encoding.count(t));
                        split.push(passages::Draft {
                            passage: KnowledgePassage {
                                index: i32::try_from(i).map_err(anyhow::Error::from)?,
                                text: draft.text,
                                page: draft.page,
                                start_ms: draft
                                    .start_ms
                                    .map(i32::try_from)
                                    .transpose()
                                    .map_err(anyhow::Error::from)?,
                                end_ms: draft
                                    .end_ms
                                    .map(i32::try_from)
                                    .transpose()
                                    .map_err(anyhow::Error::from)?,
                                media_key: None,
                            },
                            modality: if text_only {
                                "text".into()
                            } else {
                                draft.modality.into()
                            },
                            tokens,
                            asset: Some((draft.mime.into(), draft.data)),
                            bands: draft.bands,
                        });
                    }
                    prepared = Some(split);
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(error) if text_only && is_pdf => {
                    tracing::warn!(%error, "PDF layout parsing failed; using plain text");
                }
                Err(error) => return Err(error),
            }
        }
        let split = if let Some(split) = prepared {
            split
        } else {
            let source_copy = source.clone();
            self.cpu_work(data.len(), move || {
                passages::split(&source_copy, &data, &settings, encoding)
            })
            .await??
        };
        if split.is_empty() {
            return Err(Error::BadRequest("File has nothing to search".into()));
        }
        Ok(split)
    }
    fn knowledge_batch_size(&self) -> usize {
        usize::try_from(self.config.kb_embeddings_batch_size)
            .unwrap_or(32)
            .clamp(1, 128)
    }
    async fn embed_windows(
        &self,
        split: &[passages::Draft],
        title: Option<&str>,
        ctx: &RequestContext,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let encoding = self.config.tokenizer_encoding;
        let mut window_vectors = Vec::new();
        let batch = self.knowledge_batch_size();
        let mut groups = passages::text_windows(split);
        if groups.is_empty() {
            return Ok(window_vectors);
        }
        window_vectors.resize_with(split.len(), || None);
        for group_batch in groups.chunks_mut(batch) {
            let drafts = group_batch
                .iter_mut()
                .map(|(_, text)| passages::text_draft(std::mem::take(text), encoding))
                .collect::<Vec<_>>();
            let vectors = self
                .embed_knowledge_passages(&drafts, title, &[], ctx)
                .await?;
            for ((range, _), vector) in group_batch.iter().zip(vectors) {
                if let Some((last, others)) = window_vectors[range.clone()].split_last_mut() {
                    others.fill_with(|| Some(vector.clone()));
                    *last = Some(vector);
                }
            }
        }

        Ok(window_vectors)
    }
    // A provider request has one title and modality. Keep pictures separate
    // from text, and retain the local index within each (passage, role).
    async fn embed_pdf_extras(
        &self,
        pages: &mut [passages::Draft],
        extra: &mut [Vec<ExtraVector>],
        title: Option<&str>,
        batch: usize,
        ctx: &RequestContext,
    ) -> Result<()> {
        let encoding = self.config.tokenizer_encoding;
        let texts = pages.iter().enumerate().flat_map(|(page, p)| {
            let text = p.passage.text.as_deref().unwrap_or_default();
            let units = passages::split_for_vectors(text, 128, encoding);
            let sentences = passages::sentences(text, encoding);
            [("unit", units), ("sentence", sentences)]
                .into_iter()
                .flat_map(move |(role, parts)| {
                    parts.into_iter().enumerate().map(move |(i, text)| {
                        ((page, role, i), passages::text_draft(text, encoding))
                    })
                })
        });
        self.embed_pdf_batches(Box::new(texts), extra, title, batch, ctx)
            .await?;
        if self.config.kb_embeddings_provider != "text" {
            let bands = (0..pages.len()).flat_map(move |page| {
                std::mem::take(&mut pages[page].bands)
                    .into_iter()
                    .enumerate()
                    .map(move |(i, data)| ((page, "band", i), passages::band_draft(data)))
            });
            self.embed_pdf_batches(Box::new(bands), extra, None, batch, ctx)
                .await?;
        }
        Ok(())
    }

    async fn embed_pdf_batches(
        &self,
        mut inputs: Box<dyn Iterator<Item = PdfInput> + Send + '_>,
        extra: &mut [Vec<ExtraVector>],
        title: Option<&str>,
        batch: usize,
        ctx: &RequestContext,
    ) -> Result<()> {
        let mut positions = Vec::with_capacity(batch);
        let mut drafts = Vec::with_capacity(batch);
        loop {
            for (at, draft) in inputs.by_ref().take(batch) {
                positions.push(at);
                drafts.push(draft);
            }
            if drafts.is_empty() {
                return Ok(());
            }
            ctx.check_cancelled()?;
            let vectors = self
                .embed_knowledge_passages(&drafts, title, &[], ctx)
                .await?;
            // Both providers validate cardinality before returning the batch.
            for ((page, role, i), vector) in positions.drain(..).zip(vectors) {
                extra[page].push((
                    role.into(),
                    i32::try_from(i).map_err(anyhow::Error::from)?,
                    vector,
                ));
            }
            drafts.clear();
        }
    }

    #[allow(clippy::too_many_lines)] // Publication and compensation share the same unique media-key set.
    async fn prepare_and_publish(
        &self,
        bank: &str,
        source: &KnowledgeSource,
        settings: &Settings,
        ctx: &RequestContext,
    ) -> Result<()> {
        let is_pdf = source.content_type == "application/pdf";
        let split_started = std::time::Instant::now();
        let split = self.split_source(bank, source, settings, ctx).await?;
        hs_core::telemetry::OperationTrace::phase("split", split_started.elapsed().as_secs_f64());
        let title = passages::title(source, &split);
        let title = title.as_deref();
        let mut window_vectors = if source.media_type == "text" {
            let start = std::time::Instant::now();
            let windows = self.embed_windows(&split, title, ctx).await?;
            hs_core::telemetry::OperationTrace::phase(
                "embed.windows",
                start.elapsed().as_secs_f64(),
            );
            windows
        } else {
            Vec::new()
        };
        // Passage assets have unique attempt keys, so a superseded ingest can clean its own uploads.
        let cloud = self.cloud_files().await?.is_some();
        let schema = self.schema(ctx)?;
        let mut keys = Vec::new();
        let result = async {
            let mut writes = Vec::with_capacity(split.len());
            let batch = self.knowledge_batch_size();
            let mut split = split.into_iter();
            let mut chunk = Vec::with_capacity(batch);
            let mut extras: Vec<Vec<ExtraVector>> = Vec::with_capacity(batch);
            while !split.as_slice().is_empty() {
                chunk.extend(split.by_ref().take(batch));
                ctx.check_cancelled()?;
                let embed_started = std::time::Instant::now();
                let vectors = self
                    .embed_knowledge_passages(&chunk, title, &source.tags, ctx)
                    .await?;
                hs_core::telemetry::OperationTrace::phase(
                    "embed",
                    embed_started.elapsed().as_secs_f64(),
                );
                extras.resize_with(chunk.len(), Vec::new);
                if is_pdf {
                    let start = std::time::Instant::now();
                    self.embed_pdf_extras(&mut chunk, &mut extras, title, batch, ctx)
                        .await?;
                    hs_core::telemetry::OperationTrace::phase(
                        "embed.pdf",
                        start.elapsed().as_secs_f64(),
                    );
                }
                for ((mut p, embedding), mut extra) in
                    chunk.drain(..).zip(vectors).zip(extras.drain(..))
                {
                    if let Some(vector) = window_vectors
                        .get_mut(usize::try_from(p.passage.index).map_err(anyhow::Error::from)?)
                        .and_then(Option::take)
                    {
                        extra.push(("window".into(), 0, vector));
                    }
                    let mut native = None;
                    if let Some((mime, data)) = p.asset.take() {
                        let extension = match mime.as_str() {
                            "image/jpeg" => "jpg",
                            "image/png" => "png",
                            "audio/wav" => "wav",
                            "audio/mpeg" => "mp3",
                            "video/mp4" => "mp4",
                            _ => "bin",
                        };
                        let key = format!(
                            "{}knowledge/{}/passages/{}.{}",
                            hs_store::file_key_prefix(&schema, bank),
                            Uuid::new_v4(),
                            p.passage.index,
                            extension
                        );
                        if cloud {
                            self.put_scoped_file(&schema, bank, &key, data).await?;
                            keys.push(key.clone());
                        } else {
                            native = Some(data);
                        }
                        p.passage.media_key = Some(key);
                    }
                    writes.push(hs_store::knowledge::PassageWrite {
                        passage: p.passage,
                        modality: p.modality,
                        embedding,
                        tokens: p.tokens,
                        asset: native,
                        extra_vectors: extra,
                    });
                }
            }
            self.store
                .publish_knowledge_source(&schema, bank, source, writes, ctx.worker_claim.as_ref())
                .await
        }
        .await;
        match result {
            Ok((true, _)) => Ok(()),
            Ok((false, _)) => {
                self.cleanup_unreferenced_files(bank, &keys, ctx).await;
                Ok(())
            }
            Err(error) => {
                self.cleanup_unreferenced_files(bank, &keys, ctx).await;
                Err(error)
            }
        }
    }

    /// Page visible documents.
    /// # Errors
    /// Returns denied or missing bank, or invalid pagination.
    pub async fn list_knowledge_documents(
        &self,
        bank: &str,
        q: KnowledgeDocumentsQuery,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "list_knowledge_bank_documents", false, false, ctx)
            .await?;
        let (limit, offset) = paging(q.limit.unwrap_or(50).min(500), q.offset.unwrap_or(0))?;
        let filter = KnowledgeListFilter {
            status: q.status.as_deref(),
            media_type: q.media_type.as_deref(),
            query: q.q.as_deref(),
            tags: crate::ext::scoped_filter(
                &ctx,
                TagFilter {
                    tags: q.tags.unwrap_or_default(),
                    mode: TagsMatch::AnyStrict,
                    groups: Vec::new(),
                },
            ),
        };
        let (docs, total) = self
            .store
            .knowledge_documents(&self.schema(&ctx)?, bank, &filter, limit, offset)
            .await?;
        Ok(
            json!({"documents":docs.iter().map(|d|doc_value(bank,d)).collect::<Result<Vec<_>>>()?,"total":total}),
        )
    }
    async fn visible_knowledge_document(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<KnowledgeDocument> {
        let d = self
            .store
            .knowledge_document(&self.schema(ctx)?, bank, id)
            .await?
            .ok_or_else(|| Error::NotFound("Knowledge document not found".into()))?;
        if !visible(&d, ctx) {
            return Err(Error::NotFound("Knowledge document not found".into()));
        }
        Ok(d)
    }
    /// Read an individual document and passage list.
    /// # Errors
    /// Returns denied or missing document.
    pub async fn get_knowledge_document(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "get_knowledge_bank_document", false, false, ctx)
            .await?;
        let d = self.visible_knowledge_document(bank, id, &ctx).await?;
        let passages = self
            .store
            .knowledge_passages(&self.schema(&ctx)?, bank, id)
            .await?;
        let mut doc = doc_value(bank, &d)?;
        doc["passages"] = json!(
            passages
                .iter()
                .map(|p| passage_value(bank, id, &d.media_type, p))
                .collect::<Vec<_>>()
        );
        Ok(doc)
    }
    /// Download a visible original or passage media using persisted bank-scoped keys.
    /// # Errors
    /// Returns denied or missing document or blob.
    pub async fn knowledge_file(
        &self,
        bank: &str,
        id: &str,
        passage: Option<i32>,
        ctx: &RequestContext,
    ) -> Result<(String, String, Vec<u8>)> {
        let (filename, mime, key, ctx) = self
            .knowledge_file_reference(bank, id, passage, ctx)
            .await?;
        let data = self
            .load_bank_file(bank, &key, &ctx)
            .await?
            .ok_or_else(|| Error::NotFound("Knowledge file not found".into()))?;
        Ok((filename, mime, data))
    }

    /// Stream a visible original or a single passage asset.
    /// # Errors
    /// Rejects inaccessible documents and absent or oversized objects.
    pub async fn knowledge_download(
        self: &std::sync::Arc<Self>,
        bank: &str,
        id: &str,
        passage: Option<i32>,
        ctx: &RequestContext,
    ) -> Result<(String, String, crate::files::Download)> {
        let (filename, mime, key, ctx) = self
            .knowledge_file_reference(bank, id, passage, ctx)
            .await?;
        let download = self
            .download_bank_file(bank, &key, None, &ctx)
            .await?
            .ok_or_else(|| Error::NotFound("Knowledge file not found".into()))?;
        Ok((filename, mime, download))
    }
    async fn knowledge_file_reference(
        &self,
        bank: &str,
        id: &str,
        passage: Option<i32>,
        ctx: &RequestContext,
    ) -> Result<(String, String, String, RequestContext)> {
        let ctx = self
            .knowledge_access(bank, "get_knowledge_bank_document", false, false, ctx)
            .await?;
        let d = self.visible_knowledge_document(bank, id, &ctx).await?;
        let key = if let Some(index) = passage {
            self.store
                .passage_media_key(&self.schema(&ctx)?, bank, id, index)
                .await?
        } else {
            d.storage_key
        };
        let key = key.ok_or_else(|| Error::NotFound("Knowledge file not found".into()))?;
        let mime = if passage.is_some() {
            mime_guess::from_path(&key)
                .first_raw()
                .unwrap_or("application/octet-stream")
                .into()
        } else {
            d.content_type
        };
        Ok((d.filename.unwrap_or_else(|| id.into()), mime, key, ctx))
    }
    /// Load a scoped passage picture, normalizing to bounded JPEG for the model.
    pub(crate) async fn knowledge_picture(
        &self,
        bank: &str,
        id: &str,
        index: i32,
        ctx: &RequestContext,
    ) -> Result<Option<Vec<u8>>> {
        let (_, mime, key, ctx) = self
            .knowledge_file_reference(bank, id, Some(index), ctx)
            .await?;
        if !mime.starts_with("image/") {
            return Ok(None);
        }
        let data = self
            .load_bank_file(bank, &key, &ctx)
            .await?
            .ok_or_else(|| Error::NotFound("Knowledge file not found".into()))?;
        media::rerank_picture(data, true).await
    }
    /// Delete a document and its indexed passages.
    /// # Errors
    /// Returns denied or missing document.
    pub async fn remove_knowledge_document(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "delete_knowledge_bank_document", true, false, ctx)
            .await?;
        self.store
            .delete_knowledge_document(&self.schema(&ctx)?, bank, id, &ctx)
            .await?
            .ok_or_else(|| Error::NotFound("Knowledge document not found".into()))?;
        Ok(json!({"deleted":true}))
    }
    /// Page tag counts, restricted to callers with bank-wide visibility.
    /// # Errors
    /// Returns authorization and pagination errors.
    pub async fn list_knowledge_tags(
        &self,
        bank: &str,
        q: Option<&str>,
        limit: i64,
        offset: i64,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "list_knowledge_bank_tags", false, false, ctx)
            .await?;
        require_whole_bank(&ctx)?;
        let (limit, offset) = paging(limit, offset)?;
        let (rows, total) = self
            .store
            .knowledge_tags(&self.schema(&ctx)?, bank, q, limit, offset)
            .await?;
        Ok(
            json!({"items":rows.into_iter().map(|(tag,count)|json!({"tag":tag,"count":count})).collect::<Vec<_>>(),"total":total,"limit":limit,"offset":offset}),
        )
    }
    /// Return creation buckets for a knowledge bank.
    /// # Errors
    /// Returns denied or invalid filter.
    pub async fn knowledge_stats_timeseries(
        &self,
        bank: &str,
        period: &str,
        media: Option<&str>,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "get_knowledge_bank_timeseries", false, false, ctx)
            .await?;
        require_whole_bank(&ctx)?;
        let (days, trunc) = match period {
            "1d" => (1, "hour"),
            "7d" => (7, "day"),
            "30d" => (30, "day"),
            "90d" => (90, "day"),
            _ => return Err(Error::BadRequest("Invalid knowledge period".into())),
        };
        let buckets = self
            .store
            .knowledge_timeseries(&self.schema(&ctx)?, bank, days, trunc, media)
            .await?;
        Ok(
            json!({"bank_id":bank,"period":period,"trunc":trunc,"buckets":buckets.into_iter().map(|(time,documents,passages)|json!({"time":time,"documents":documents,"passages":passages})).collect::<Vec<_>>() }),
        )
    }

    /// Search visible knowledge documents, with bounded neighboring passages and token budget.
    /// # Errors
    /// Returns invalid filters, unavailable embedding provider or database errors.
    #[allow(clippy::too_many_lines)] // One query retains its ranking, reranking, context and trace timing together.
    pub async fn search_knowledge(
        &self,
        bank: &str,
        request: KnowledgeSearch,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .knowledge_access(bank, "search_knowledge_bank", false, false, ctx)
            .await?;
        let telemetry_context = self.context(&ctx);
        self.operation_trace(bank,"knowledge_search",&telemetry_context).run(&telemetry_context,Box::pin(async {
        if ![
            self.config.kb_keyword_weight,
            self.config.kb_pdf_text_weight,
        ]
        .into_iter()
        .all(|weight| (0.0..=1.0).contains(&weight))
        {
            return Err(Error::BadRequest("Invalid knowledge scoring weight".into()));
        }
        if !(1..=1_000_000).contains(&request.max_tokens) {
            return Err(Error::BadRequest("Invalid max_tokens".into()));
        }
        let query = request.query.as_deref().unwrap_or_default();
        if query.trim().is_empty() && request.query_image.is_none() && request.query_video.is_none()
        {
            return Err(Error::BadRequest("A query is required".into()));
        }
        let embed_started = std::time::Instant::now();
        let vector = self.embed_knowledge_query(&request, &ctx).await?;
        let embed_ms = embed_started.elapsed().as_secs_f64() * 1000.0;
        hs_core::telemetry::OperationTrace::phase("embed",embed_ms/1000.);
        let terms = passages::keyword_terms(query);
        let limit = match request.budget {
            Budget::Low => 30,
            Budget::Mid => 100,
            Budget::High => 300,
        };
        let filter = KnowledgeSearchFilter {
            tags: crate::ext::scoped_filter(
                &ctx,
                TagFilter {
                    tags: request.tags.unwrap_or_default(),
                    mode: request.tags_match,
                    groups: request.tag_groups.unwrap_or_default(),
                },
            ),
            document_ids: request.document_ids.as_deref(),
            media_types: request.media_types.as_deref(),
        };
        let store_started = std::time::Instant::now();
        let mut candidates = self
            .store
            .knowledge_candidates(
                &self.schema(&ctx)?,
                bank,
                &filter,
                &KnowledgeRankQuery {
                    embedding: &vector,
                    terms: &terms,
                    weight: self.config.kb_keyword_weight,
                    text_weight: self.config.kb_pdf_text_weight,
                    limit,
                    trace: request.trace,
                },
            )
            .await?;
        let store_ms = store_started.elapsed().as_secs_f64() * 1000.0;
        hs_core::telemetry::OperationTrace::phase("store.search",store_ms/1000.);
        let rerank_started = std::time::Instant::now();
        if request
            .enable_reranking
            .unwrap_or(self.config.kb_enable_reranking)
            && let Err(error) = self
                .rerank_knowledge(
                    bank,
                    query,
                    request.query_image.as_deref(),
                    &mut candidates,
                    &ctx,
                )
                .await
        {
            if matches!(error, Error::Cancelled) {
                return Err(error);
            }
            tracing::warn!(%error,"Knowledge reranking failed; retaining retrieval order");
        }
        let rerank_ms = rerank_started.elapsed().as_secs_f64() * 1000.0;
        hs_core::telemetry::OperationTrace::phase("rerank",rerank_ms/1000.);
        let context_started = std::time::Instant::now();
        let (docs, indices): (Vec<_>, Vec<_>) = candidates
            .iter()
            .filter(|c| c.media_type == "text")
            .map(|c| (c.document_id.clone(), c.idx))
            .unzip();
        let windows = if docs.is_empty() {
            Vec::new()
        } else {
            self.store
                .knowledge_windows(&self.schema(&ctx)?, bank, &docs, &indices)
                .await?
        };
        let mut output = pack_search(
            bank,
            &candidates,
            &windows,
            request.max_tokens,
            request.trace,
            self.config.tokenizer_encoding,
        );
        if request.trace {
            output["trace"]["budget"] = json!(request.budget);
            output["trace"]["keyword_weight"] = json!(self.config.kb_keyword_weight);
            output["trace"]["timings_ms"] = json!({"embed":embed_ms,"store.search":store_ms,"rerank":rerank_ms,"context":context_started.elapsed().as_secs_f64()*1000.0});
        }
        Ok(output)
        })).await
    }
}

fn prepare_sources(
    items: Vec<KnowledgeUpload>,
    settings: &Settings,
    config: &HindsightConfig,
    prefix: &str,
    embedding_model: &str,
    ctx: &RequestContext,
) -> Result<Vec<(KnowledgeSource, bytes::Bytes)>> {
    let max_file = usize::try_from(config.kb_max_file_mb)
        .ok()
        .and_then(|v| v.checked_mul(1024 * 1024))
        .ok_or_else(|| Error::BadRequest("Invalid knowledge file limit".into()))?;
    if items.is_empty() || items.len() > 100 {
        return Err(Error::BadRequest(
            "Ingest requires between 1 and 100 documents".into(),
        ));
    }
    let mut unique = HashSet::new();
    let mut prepared = Vec::with_capacity(items.len());
    for item in items {
        ctx.check_cancelled()?;
        let id = item
            .document_id
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        if id.is_empty() || id.len() > 1024 || id.contains('\0') {
            return Err(Error::BadRequest("Invalid knowledge document ID".into()));
        }
        if !unique.insert(id.clone()) {
            return Err(Error::BadRequest(format!(
                "Document '{id}' appears more than once"
            )));
        }
        if item.bytes.len() > max_file {
            return Err(Error::BadRequest(format!(
                "Document '{id}' exceeds file size limit"
            )));
        }
        if item.strategy.is_some() {
            return Err(Error::BadRequest(
                "Unknown knowledge ingest strategy".into(),
            ));
        }
        let filename = item.filename.unwrap_or_else(|| format!("{id}.md"));
        let content_type = passages::content_type(&item.content_type, &filename);
        let media_type = passages::media_type(&content_type);
        if settings
            .disabled_media_types
            .contains(&media_type.to_owned())
        {
            return Err(Error::BadRequest(format!(
                "Media type '{media_type}' is disabled"
            )));
        }
        crate::ext::check_write_tags(ctx, &item.tags)?;
        let tagset: BTreeSet<_> = item.tags.into_iter().collect();
        let tags: Vec<_> = tagset.into_iter().collect();
        let mut hash = Sha256::new();
        hash.update(&item.bytes);
        hash.update(
            serde_json::to_vec(&(
                &settings,
                &tags,
                &filename,
                &content_type,
                &config.kb_embeddings_provider,
                &config.kb_embeddings_model,
                config.kb_embeddings_dimensions,
                config.kb_pdf_text_weight,
                embedding_model,
            ))
            .map_err(anyhow::Error::from)?,
        );
        let source = KnowledgeSource {
            document_id: id,
            filename,
            content_type,
            media_type: media_type.into(),
            size_bytes: i64::try_from(item.bytes.len()).map_err(anyhow::Error::from)?,
            storage_key: format!("{}knowledge/{}/original", prefix, Uuid::new_v4()),
            content_hash: hex::encode(hash.finalize()),
            tags,
        };
        prepared.push((source, bytes::Bytes::from(item.bytes)));
    }
    Ok(prepared)
}
pub(crate) fn ingest_buffers(config: &HindsightConfig, source: usize) -> usize {
    source.saturating_add(
        usize::try_from(config.kb_ingest_memory_budget_mb)
            .unwrap_or_default()
            .saturating_mul(1024 * 1024),
    )
}

fn batch_tasks(
    sources: &[KnowledgeSource],
    settings: &Settings,
    config: &HindsightConfig,
) -> Result<Vec<NewOperation>> {
    let limit = usize::try_from(config.kb_ingest_child_bytes)
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| Error::BadRequest("Invalid knowledge child byte limit".into()))?;
    let task = |group: &[KnowledgeSource]| {
        let id = Uuid::new_v4();
        let operation_type = "knowledge_ingest";
        NewOperation {
            id,
            operation_type: operation_type.into(),
            payload: json!({
                "type": operation_type,
                "operation_id": id,
                "sources": group,
                "settings": settings,
            }),
            serialization_key: None,
        }
    };
    let mut jobs = Vec::new();
    let mut start = 0;
    let mut bytes = 0usize;
    for (index, source) in sources.iter().enumerate() {
        let size = usize::try_from(source.size_bytes).map_err(anyhow::Error::from)?;
        if index > start && bytes.saturating_add(size) > limit {
            jobs.push(task(&sources[start..index]));
            start = index;
            bytes = 0;
        }
        bytes = bytes.saturating_add(size);
    }
    jobs.push(task(&sources[start..]));
    Ok(jobs)
}
fn paging(limit: i64, offset: i64) -> Result<(i64, i64)> {
    if limit < 0 || offset < 0 {
        return Err(Error::BadRequest("Invalid pagination".into()));
    }
    Ok((limit.min(1000), offset))
}
// D-108: a bounded exact candidate search feeds the same neighboring-passage
// budget for HTTP, MCP, and linked-bank reflect. Ordinary searches never build traces.
#[allow(clippy::too_many_lines)] // Keep ordered packing decisions and optional trace in one pass.
fn pack_search(
    bank: &str,
    candidates: &[KnowledgeCandidate],
    windows: &[(String, i32, String)],
    max_tokens: usize,
    trace: bool,
    encoding: hs_core::tokens::Encoding,
) -> Value {
    use std::collections::HashMap;
    let windows: HashMap<_, _> = windows
        .iter()
        .map(|(id, idx, text)| ((id.as_str(), *idx), text.as_str()))
        .collect();
    let mut seen = HashMap::new();
    let mut results = Vec::new();
    let mut remaining = max_tokens;
    let (mut hits, mut steps) = (Vec::new(), Vec::new());
    let arms=trace.then(||{
        let mut dense:Vec<_>=candidates.iter().collect();
        dense.sort_by(|a,b|b.vector_score.total_cmp(&a.vector_score));
        let mut keyword:Vec<_>=dense.iter().copied().filter(|c|c.keyword_score>0.0).collect();
        keyword.sort_by(|a,b|b.keyword_score.total_cmp(&a.keyword_score));
        let arm=|name:&str,rows:Vec<&KnowledgeCandidate>,score:fn(&KnowledgeCandidate)->f64|json!({"name":name,"results":rows.into_iter().map(|c|json!({"document_id":c.document_id,"index":c.idx,"score":score(c)})).collect::<Vec<_>>()});
        json!([arm("vector",dense,|c|c.vector_score),arm("keyword",keyword,|c|c.keyword_score)])
    });
    for (rank, c) in candidates.iter().enumerate() {
        let key = (c.document_id.as_str(), c.idx);
        let merged = seen.get(&key).copied();
        let mut result_rank = None;
        let (outcome, action, first, last, used) = if merged.is_some() {
            ("merged", "merged", c.idx, c.idx, 0)
        } else {
            let mut parts = Vec::with_capacity(3);
            if c.media_type == "text" {
                for idx in c.idx.saturating_sub(1)..=c.idx.saturating_add(1) {
                    let key = (c.document_id.as_str(), idx);
                    if !seen.contains_key(&key)
                        && let Some(text) = windows.get(&key)
                    {
                        parts.push((idx, *text));
                    }
                }
            }
            if parts.is_empty() {
                parts.push((c.idx, c.text.as_deref().unwrap_or_default()));
            }
            let mut window = parts
                .iter()
                .map(|(_, text)| *text)
                .collect::<Vec<_>>()
                .join("\n\n");
            let media_cost = usize::from(c.media_type != "text") * 30;
            let mut used = encoding.count(&window).saturating_add(media_cost);
            let mut action = if c.media_type == "text" {
                "window"
            } else {
                "media"
            };
            if used > remaining && parts.len() > 1 {
                parts.clear();
                parts.push((c.idx, c.text.as_deref().unwrap_or_default()));
                window = c.text.clone().unwrap_or_default();
                used = encoding.count(&window).saturating_add(media_cost);
                action = "alone";
            }
            if used > remaining || remaining == 0 {
                ("over_budget", "skipped", c.idx, c.idx, 0)
            } else {
                remaining -= used;
                let first = parts.first().map_or(c.idx, |(idx, _)| *idx);
                let last = parts.last().map_or(c.idx, |(idx, _)| *idx);
                for (idx, _) in parts {
                    seen.insert((c.document_id.as_str(), idx), rank + 1);
                }
                let p = KnowledgePassage {
                    index: c.idx,
                    text: if c.text.is_none() && c.media_type != "text" {
                        None
                    } else {
                        Some(window)
                    },
                    page: c.page,
                    start_ms: c.start_ms,
                    end_ms: c.end_ms,
                    media_key: c.media_key.clone(),
                };
                let mut value = passage_value(bank, &c.document_id, &c.media_type, &p);
                value["document_id"] = json!(c.document_id);
                value["filename"] = json!(c.filename);
                value["tags"] = json!(c.tags);
                value["document_url"] = json!(format!("{}/file", url(bank, &c.document_id)));
                results.push(value);
                result_rank = Some(results.len());
                ("returned", action, first, last, used)
            }
        };
        if trace {
            let score = c.ranking_score;
            let mut found = vec!["vector"];
            if c.keyword_score > 0.0 {
                found.push("keyword");
            }
            if !c.role_scores.is_empty() {
                found.push("extra_vectors");
            }
            hits.push(json!({"rank":rank+1,"document_id":c.document_id,"filename":c.filename,"index":c.idx,"media_type":c.media_type,"page":c.page,"start_ms":c.start_ms,"end_ms":c.end_ms,"snippet":c.text.as_ref().map(|s|s.chars().take(200).collect::<String>()),"score":score,"found_by":found,"similarity":c.primary_score,"roles":c.role_scores,"passage_score":c.vector_score,"with_document":c.document_score,"keyword":c.keyword_score,"outcome":outcome,"result_rank":result_rank,"merged_into_rank":merged}));
            steps.push(json!({"rank":rank+1,"document_id":c.document_id,"action":action,"first":first,"last":last,"tokens":used,"total":max_tokens-remaining,"into_rank":merged}));
        }
    }
    let info=trace.then(||json!({"budget":"mid","depth":candidates.len(),"candidates":candidates.len(),"keyword_weight":0.2,"keyword_terms":candidates.first().map_or_default(|c|c.keyword_terms.clone()),"timings_ms":{},"candidate_searches":arms,"hits":hits,"budget_steps":steps,"tokens_used":max_tokens-remaining,"max_tokens":max_tokens}));
    json!({"results":results,"trace":info})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_payloads_roundtrip_borrowed_settings_and_exact_group_boundaries() {
        let config = HindsightConfig {
            kb_ingest_child_bytes: 5,
            ..HindsightConfig::default()
        };
        let (settings, _) = Settings::resolve(&config, &json!({})).unwrap();
        let sources = [3, 2, 6, 1]
            .into_iter()
            .enumerate()
            .map(|(i, size)| KnowledgeSource {
                document_id: format!("doc-{i}"),
                filename: "notes".into(),
                content_type: "text/plain".into(),
                media_type: "text".into(),
                size_bytes: size,
                storage_key: format!("key-{i}"),
                content_hash: "hash".into(),
                tags: vec!["one".into()],
            })
            .collect::<Vec<_>>();
        let jobs = batch_tasks(&sources, &settings, &config).unwrap();
        assert_eq!(jobs.len(), 3);
        for (job, expected) in jobs
            .iter()
            .zip([&sources[..2], &sources[2..3], &sources[3..]])
        {
            assert_eq!(job.payload["operation_id"], json!(job.id));
            assert_eq!(job.payload["type"], job.operation_type);
            let decoded = QueuedIngest::deserialize(&job.payload).unwrap();
            assert_eq!(json!(decoded.sources), json!(expected));
            assert_eq!(json!(decoded.settings), json!(settings));
        }
    }

    #[test]
    fn budget_falls_back_to_a_single_passage_and_trace_explains_outcome() {
        let c = KnowledgeCandidate {
            document_id: "doc".into(),
            filename: None,
            media_type: "text".into(),
            tags: Vec::new(),
            idx: 1,
            text: Some("answer".into()),
            page: None,
            start_ms: None,
            end_ms: None,
            media_key: None,
            vector_score: 1.0,
            keyword_score: 0.0,
            primary_score: 1.,
            role_scores: std::collections::BTreeMap::new(),
            document_score: 1.,
            ranking_score: 1.,
            keyword_terms: std::collections::BTreeMap::new(),
        };
        let windows = vec![
            ("doc".into(), 0, "unrelated filler text".repeat(10)),
            ("doc".into(), 1, "answer".into()),
        ];
        let result = pack_search(
            "library",
            &[c],
            &windows,
            1,
            true,
            hs_core::tokens::Encoding::default(),
        );
        assert_eq!(result["results"][0]["text"], "answer");
        assert_eq!(result["trace"]["budget_steps"][0]["action"], "alone");
    }
}
