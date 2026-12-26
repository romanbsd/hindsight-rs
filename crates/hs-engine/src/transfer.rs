//! Bank and document transfer operations. Archives are logical data, not executable tasks.
mod archive;
mod replay;
mod templates;

pub use hs_store::transfer::{ExportSelection, ImportConflict, MAX_TRANSFER_BYTES, TransferScope};
pub use templates::{BankTemplateManifest, TemplateImportResult};

use crate::{MemoryEngine, ext::BankAccess};
use hs_core::{
    Error, QueuedAuthorization, RequestContext, Result,
    types::{AsyncOperation, JsonObject, OperationId},
};
use hs_store::{NewOperation, PgStore, transfer::ArchiveType, validate_new_bank_id};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

// Both the archive and decoded rows can be live at once, irrespective of ZIP size.
pub(crate) const TRANSFER_BUFFER_BYTES: usize = MAX_TRANSFER_BYTES * 2;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TransferJob {
    ExportDocuments {
        document_ids: Option<Vec<String>>,
        #[serde(default)]
        include_observations: bool,
        #[serde(default)]
        include_knowledge_base: bool,
    },
    ExportBank {
        #[serde(flatten)]
        scope: TransferScopeOptions,
    },
    ImportDocuments {
        storage_key: String,
        #[serde(default)]
        on_conflict: ImportConflict,
    },
    ImportBank {
        storage_key: String,
        target_bank_id: String,
        #[serde(flatten)]
        scope: TransferScopeOptions,
    },
    CloneBank {
        target_bank_id: String,
        #[serde(flatten)]
        scope: TransferScopeOptions,
    },
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct TransferScopeOptions {
    include_data: bool,
    include_bank_config: bool,
    include_history: bool,
}
impl Default for TransferScopeOptions {
    fn default() -> Self {
        TransferScope::default().into()
    }
}
impl From<TransferScope> for TransferScopeOptions {
    fn from(scope: TransferScope) -> Self {
        Self {
            include_data: scope.data,
            include_bank_config: scope.bank_config,
            include_history: scope.history,
        }
    }
}
impl From<TransferScopeOptions> for TransferScope {
    fn from(scope: TransferScopeOptions) -> Self {
        Self {
            data: scope.include_data,
            bank_config: scope.include_bank_config,
            history: scope.include_history,
        }
    }
}
impl TransferJob {
    fn kind(&self) -> &'static str {
        match self {
            Self::ExportDocuments { .. } => "export_documents",
            Self::ExportBank { .. } => "export_bank",
            Self::ImportDocuments { .. } => "import_documents",
            Self::ImportBank { .. } => "import_bank",
            Self::CloneBank { .. } => "clone_bank",
        }
    }
}
/// Import the archive's documents into an existing bank or restore a complete bank.
#[derive(Clone, Debug)]
pub enum ImportMode {
    Merge(ImportConflict),
    Restore {
        target: Option<String>,
        scope: TransferScope,
    },
}
fn object(value: Value) -> Result<JsonObject> {
    match value {
        Value::Object(object) => Ok(object),
        _ => Err(Error::BadRequest(
            "Transfer result must be an object".into(),
        )),
    }
}
fn require_wide(ctx: &RequestContext) -> Result<()> {
    ctx.check_cancelled()?;
    if ctx.has_tag_scope() {
        return Err(Error::Forbidden(
            "Tag-scoped callers cannot transfer whole-bank data".into(),
        ));
    }
    Ok(())
}
fn bank_selection(scope: TransferScope) -> ExportSelection {
    ExportSelection {
        document_ids: None,
        scope: Some(scope),
        observations: false,
        knowledge_base: false,
    }
}
async fn build_archive(
    store: &hs_store::PgStore,
    schema: &hs_store::Schema<'_>,
    cloud: Option<&dyn object_store::ObjectStore>,
    cpu_slots: &std::sync::Arc<tokio::sync::Semaphore>,
    bank: &str,
    selection: ExportSelection,
    ctx: &RequestContext,
) -> Result<archive::Archive> {
    ctx.check_cancelled()?;
    let mut rows = store.export_transfer(schema, bank, &selection).await?;
    let mut blobs = std::collections::BTreeMap::new();
    if let Some(attachments) = rows.sections.get_mut("attachments") {
        let requests = attachments
            .iter()
            .map(|attachment| {
                let key = attachment["storage_key"]
                    .as_str()
                    .ok_or_else(|| Error::BadRequest("Attachment has no storage key".into()))?;
                let size = attachment["byte_size"]
                    .as_u64()
                    .and_then(|size| usize::try_from(size).ok())
                    .ok_or_else(|| Error::BadRequest("Invalid attachment byte size".into()))?;
                Ok((key, size))
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = crate::files::load_transfer_files(
            store,
            schema,
            cloud,
            bank,
            &requests,
            MAX_TRANSFER_BYTES,
            ctx,
        )
        .await?;
        for (index, (attachment, bytes)) in attachments.iter_mut().zip(bytes).enumerate() {
            let name = format!("blobs/{index:06}.bin");
            let object = attachment
                .as_object_mut()
                .ok_or_else(|| Error::BadRequest("Invalid attachment row".into()))?;
            object.remove("storage_key");
            object.insert("entry".into(), json!(name));
            blobs.insert(name, bytes);
        }
    }
    let bank = bank.to_owned();
    crate::engine::bounded_cpu(cpu_slots, move || {
        archive::validate_rows(&rows, &blobs)?;
        let manifest = archive::manifest(&bank, &selection, &rows);
        Ok(archive::Archive {
            manifest,
            rows,
            blobs,
        })
    })
    .await?
}

/// Export a whole bank locally without opening an embedding or language model.
/// # Errors
/// Propagates database, missing blob and archive encoding failures.
pub async fn admin_export_bank(
    store: &hs_store::PgStore,
    config: &hs_core::config::HindsightConfig,
    schema: &hs_store::Schema<'_>,
    bank: &str,
    scope: TransferScope,
) -> Result<Vec<u8>> {
    let ctx = RequestContext::internal(schema.as_str());
    let cloud = crate::files::cloud_storage(config)?;
    let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
    let archive = build_archive(
        store,
        schema,
        cloud.as_deref(),
        &slots,
        bank,
        bank_selection(scope),
        &ctx,
    )
    .await?;
    crate::engine::bounded_cpu(&slots, move || archive::encode(&archive, &ctx.cancel)).await?
}
impl MemoryEngine {
    /// Embed a bounded batch of owned document inputs and validate every vector.
    pub(crate) async fn checked_document_embeddings(
        &self,
        texts: Vec<String>,
        ctx: &RequestContext,
    ) -> Result<Vec<Vec<f32>>> {
        let mut result = Vec::with_capacity(texts.len());
        let mut texts = texts.into_iter();
        loop {
            ctx.check_cancelled()?;
            let batch: Vec<_> = texts.by_ref().take(128).collect();
            if batch.is_empty() {
                break;
            }
            let count = batch.len();
            let vectors = self.embedder.embed_documents_owned(batch).await?;
            hs_models::embed::check_vectors(&vectors, count, self.embedder.dimension())?;
            result.extend(vectors);
        }
        Ok(result)
    }

    async fn authorize_transfer_bank(
        &self,
        bank: &str,
        operation: &str,
        alternate: Option<&str>,
        write: bool,
        creates: bool,
        ctx: &mut RequestContext,
    ) -> Result<()> {
        let resolved = ctx.resolved_access.as_ref().is_some_and(|access| {
            let schema = ctx
                .schema
                .as_deref()
                .unwrap_or(&self.config.database_schema);
            access.covers(ctx, schema, bank, operation)
                || alternate.is_some_and(|alternate| access.covers(ctx, schema, bank, alternate))
        });
        if !resolved {
            self.authorize_bank(bank, operation, write, creates, ctx)
                .await?;
        }
        Ok(())
    }
    async fn require_transfer_bank(&self, bank: &str, ctx: &RequestContext) -> Result<()> {
        let row = self
            .store
            .get_bank(&self.schema(ctx)?, bank)
            .await?
            .ok_or_else(|| Error::NotFound(format!("Bank '{bank}' not found")))?;
        if row.kind != "memory" {
            return Err(Error::BadRequest("Expected a memory bank".into()));
        }
        Ok(())
    }
    async fn prepare_transfer_target(&self, bank: &str, ctx: &mut RequestContext) -> Result<()> {
        validate_new_bank_id(bank)?;
        self.authorize_bank(bank, "create_bank", true, true, ctx)
            .await?;
        require_wide(ctx)?;
        let schema = self.schema(ctx)?;
        if let Some(canonical) = self.store.resolve_alias(&schema, bank).await? {
            if canonical != bank {
                return Err(Error::Conflict(format!(
                    "'{bank}' is an alias of another bank"
                )));
            }
            return Err(Error::BadRequest(format!(
                "Target bank '{bank}' already exists; choose a different bank ID"
            )));
        }
        Ok(())
    }
    async fn authorize_import_archive(
        &self,
        bank: &str,
        archive: &archive::Archive,
        ctx: &RequestContext,
    ) -> Result<()> {
        if let Some(validator) = &self.validator {
            let documents = archive
                .rows
                .documents
                .iter()
                .map(|doc| {
                    (
                        doc.id.as_str(),
                        doc.original_text.as_deref().unwrap_or_default(),
                    )
                })
                .collect::<Vec<_>>();
            validator
                .validate_import(
                    BankAccess {
                        bank,
                        operation: "import_documents",
                        ctx,
                    },
                    &documents,
                )
                .await
                .accepted()?;
        }
        Ok(())
    }
    async fn queue_transfer(
        &self,
        bank: &str,
        job: &TransferJob,
        native_upload: Option<(&str, &[u8])>,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        ctx.check_cancelled()?;
        self.check_job_buffers(TRANSFER_BUFFER_BYTES)?;
        let id = Uuid::new_v4();
        let mut payload = serde_json::to_value(job).map_err(anyhow::Error::from)?;
        payload["bank_id"] = json!(bank);
        payload["operation_id"] = json!(id);
        let payload = QueuedAuthorization::attach(ctx, payload)?;
        let schema = self.schema(ctx)?;
        let operation = NewOperation {
            id,
            operation_type: job.kind().into(),
            payload,
            serialization_key: Some("transfer".into()),
        };
        hs_store::bank_commit!(self.store, &schema, bank, async |tx| {
            if matches!(job, TransferJob::ImportDocuments { .. }) {
                self.store
                    .ensure_transfer_bank_in(tx, &schema, bank, false)
                    .await?;
            } else {
                PgStore::require_transfer_bank_in(tx, &schema, bank).await?;
            }
            if let Some((key, bytes)) = native_upload {
                PgStore::put_file_in(tx, &schema, key, bytes).await?;
            }
            PgStore::insert_operation_in(tx, &schema, bank, &operation).await?;
            Ok(id)
        })
        .await
    }

    /// Submit a bank or document ZIP export.
    /// # Errors
    /// Returns validation, authorization, configuration or storage errors.
    pub async fn submit_transfer_export(
        &self,
        bank: &str,
        selection: ExportSelection,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        if !self.config.enable_document_export_api {
            return Err(Error::NotFound("Document export API is disabled".into()));
        }
        let mut ctx = self.context(ctx);
        let operation = if selection.scope.is_some() {
            "export_bank_transfer"
        } else {
            "export_documents"
        };
        self.authorize_transfer_bank(bank, operation, None, false, false, &mut ctx)
            .await?;
        require_wide(&ctx)?;
        self.require_transfer_bank(bank, &ctx).await?;
        let job = if let Some(scope) = selection.scope {
            let scope = scope.validate()?;
            if let Some(document_ids) = selection.document_ids {
                if !scope.data || scope.bank_config || scope.history {
                    return Err(Error::BadRequest(
                        "Document subsets cannot include bank configuration or history".into(),
                    ));
                }
                TransferJob::ExportDocuments {
                    document_ids: Some(document_ids),
                    include_observations: false,
                    include_knowledge_base: false,
                }
            } else {
                TransferJob::ExportBank {
                    scope: scope.into(),
                }
            }
        } else {
            if selection.document_ids.is_some()
                && (selection.observations || selection.knowledge_base)
            {
                return Err(Error::BadRequest(
                    "Observations and knowledge require a whole-bank export".into(),
                ));
            }
            TransferJob::ExportDocuments {
                document_ids: selection.document_ids,
                include_observations: selection.observations,
                include_knowledge_base: selection.knowledge_base,
            }
        };
        self.queue_transfer(bank, &job, None, &ctx).await
    }

    /// Validate and stage an archive before queuing a deterministic import.
    /// # Errors
    /// Returns authorization, archive validation or storage errors.
    pub async fn submit_transfer_import(
        &self,
        bank: &str,
        bytes: Vec<u8>,
        mode: ImportMode,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        if !self.config.enable_document_import_api {
            return Err(Error::NotFound("Document import API is disabled".into()));
        }
        let mut ctx = self.context(ctx);
        let existing = self
            .store
            .get_bank_identity(&self.schema(&ctx)?, bank)
            .await?
            .is_some();
        let (operation, alternate) = match &mode {
            ImportMode::Merge(_) => ("import_documents", Some("import_bank_transfer")),
            ImportMode::Restore { .. } => ("import_bank_transfer", None),
        };
        self.authorize_transfer_bank(bank, operation, alternate, true, !existing, &mut ctx)
            .await?;
        require_wide(&ctx)?;
        self.check_job_buffers(TRANSFER_BUFFER_BYTES)?;
        let cancel = ctx.cancel.clone();
        let (archive, bytes) = crate::engine::bounded_cpu(&self.cpu_slots, move || {
            archive::decode(&bytes, &cancel).map(|archive| (archive, bytes))
        })
        .await??;
        let target = match &mode {
            ImportMode::Merge(_) => {
                self.authorize_import_archive(bank, &archive, &ctx).await?;
                None
            }
            ImportMode::Restore { target, scope } => {
                scope.validate()?;
                if !existing {
                    return Err(Error::NotFound("Operation bank does not exist".into()));
                }
                if archive.manifest.archive_type != ArchiveType::Bank {
                    return Err(Error::BadRequest("Not a whole-bank archive".into()));
                }
                let target = target
                    .as_ref()
                    .unwrap_or(&archive.manifest.source_bank_id)
                    .clone();
                let mut target_ctx = ctx.clone();
                self.prepare_transfer_target(&target, &mut target_ctx)
                    .await?;
                if scope.data {
                    self.authorize_import_archive(&target, &archive, &target_ctx)
                        .await?;
                }
                Some(target)
            }
        };
        drop(archive);
        // D-106: native imports persist archive and operation in one transaction.
        let schema = self.schema(&ctx)?;
        let key = format!(
            "tenants/{}/banks/{}/imports/{}/transfer.zip",
            schema.as_str(),
            crate::files::key_segment(bank),
            Uuid::new_v4()
        );
        let job = match mode {
            ImportMode::Merge(on_conflict) => TransferJob::ImportDocuments {
                storage_key: key.clone(),
                on_conflict,
            },
            ImportMode::Restore { scope, .. } => TransferJob::ImportBank {
                storage_key: key.clone(),
                target_bank_id: target
                    .ok_or_else(|| Error::BadRequest("Missing restore target".into()))?,
                scope: scope.into(),
            },
        };
        if self.cloud_files().await?.is_none() {
            hs_store::validate_scoped_file_key(&schema, bank, &key)?;
            return self
                .queue_transfer(bank, &job, Some((&key, &bytes)), &ctx)
                .await;
        }
        self.put_scoped_file(&schema, bank, &key, bytes).await?;
        let result = self.queue_transfer(bank, &job, None, &ctx).await;
        if result.is_err()
            && let Err(error) = self.delete_bank_file(bank, &key, &ctx).await
        {
            tracing::warn!(%error,"Could not remove unqueued transfer");
        }
        result
    }

    /// Queue a clone of the selected components into a fresh bank.
    /// # Errors
    /// Returns authorization, validation or storage errors.
    pub async fn submit_transfer_clone(
        &self,
        bank: &str,
        target: &str,
        scope: TransferScope,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        if !(self.config.enable_document_import_api && self.config.enable_document_export_api) {
            return Err(Error::NotFound("Bank clone API is disabled".into()));
        }
        scope.validate()?;
        let mut ctx = self.context(ctx);
        self.authorize_transfer_bank(bank, "clone_bank", None, false, false, &mut ctx)
            .await?;
        require_wide(&ctx)?;
        self.require_transfer_bank(bank, &ctx).await?;
        let mut target_ctx = ctx.clone();
        self.prepare_transfer_target(target, &mut target_ctx)
            .await?;
        self.queue_transfer(
            bank,
            &TransferJob::CloneBank {
                target_bank_id: target.into(),
                scope: scope.into(),
            },
            None,
            &ctx,
        )
        .await
    }

    async fn build_transfer_archive(
        &self,
        bank: &str,
        selection: ExportSelection,
        ctx: &RequestContext,
    ) -> Result<archive::Archive> {
        build_archive(
            &self.store,
            &self.schema(ctx)?,
            self.cloud_files().await?.map(AsRef::as_ref),
            &self.cpu_slots,
            bank,
            selection,
            ctx,
        )
        .await
    }

    /// Import a whole-bank archive directly from an administrative command.
    /// # Errors
    /// Propagates invalid archive, provider and database failures.
    pub async fn admin_import_bank(
        &self,
        bytes: Vec<u8>,
        target: Option<String>,
        scope: TransferScope,
        ctx: &RequestContext,
    ) -> Result<JsonObject> {
        let cancel = ctx.cancel.clone();
        let archive =
            crate::engine::bounded_cpu(&self.cpu_slots, move || archive::decode(&bytes, &cancel))
                .await??;
        let bank = target
            .clone()
            .unwrap_or_else(|| archive.manifest.source_bank_id.clone());
        self.replay_archive(
            &bank,
            archive,
            ImportMode::Restore { target, scope },
            None,
            ctx,
        )
        .await
    }
    async fn run_transfer_export(
        &self,
        bank: &str,
        selection: ExportSelection,
        ctx: &RequestContext,
    ) -> Result<JsonObject> {
        let archive = self.build_transfer_archive(bank, selection, ctx).await?;
        let manifest = archive.manifest.clone();
        let cancel = ctx.cancel.clone();
        let bytes =
            crate::engine::bounded_cpu(&self.cpu_slots, move || archive::encode(&archive, &cancel))
                .await??;
        let size = bytes.len();
        let filename = match manifest.archive_type {
            ArchiveType::Bank => format!("{bank}-bank.zip"),
            ArchiveType::Documents => format!("{bank}-documents.zip"),
        };
        let key = self.store_bank_file(bank, bytes, &filename, ctx).await?;
        let encoded = crate::files::key_segment(&key);
        object(
            json!({"storage_key":key,"download_url":format!("/v1/default/files/download/{encoded}"),"byte_size":size,"filename":filename}),
        )
    }

    /// Dispatch a durable transfer job. An import's receipt is committed with its
    /// writes so retries after a worker crash acknowledge the original import.
    /// # Errors
    /// Returns malformed task, authorization, archive, model or storage errors.
    pub async fn run_queued_transfer(
        &self,
        bank: &str,
        operation: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<JsonObject> {
        if operation.bank_id != bank {
            return Err(Error::BadRequest(
                "Transfer operation has wrong bank".into(),
            ));
        }
        let ctx = self.context(ctx);
        require_wide(&ctx)?;
        if let Some(receipt) = self
            .completed_transfer_receipt(bank, operation, &ctx)
            .await?
        {
            return Ok(receipt);
        }
        let payload = operation
            .task_payload
            .as_ref()
            .ok_or_else(|| Error::BadRequest("Transfer operation has no payload".into()))?;
        let job = TransferJob::deserialize(payload).map_err(anyhow::Error::from)?;
        if operation.operation_type != job.kind() {
            return Err(Error::BadRequest("Transfer operation type mismatch".into()));
        }
        match job {
            TransferJob::ExportDocuments {
                document_ids,
                include_observations,
                include_knowledge_base,
            } => {
                self.run_transfer_export(
                    bank,
                    ExportSelection {
                        document_ids,
                        scope: None,
                        observations: include_observations,
                        knowledge_base: include_knowledge_base,
                    },
                    &ctx,
                )
                .await
            }
            TransferJob::ExportBank { scope } => {
                self.run_transfer_export(bank, bank_selection(scope.into()), &ctx)
                    .await
            }
            TransferJob::ImportDocuments {
                storage_key,
                on_conflict,
            } => {
                self.run_file_import(bank, &storage_key, ImportMode::Merge(on_conflict), &ctx)
                    .await
            }
            TransferJob::ImportBank {
                storage_key,
                target_bank_id,
                scope,
            } => {
                self.run_file_import(
                    bank,
                    &storage_key,
                    ImportMode::Restore {
                        target: Some(target_bank_id),
                        scope: scope.into(),
                    },
                    &ctx,
                )
                .await
            }
            TransferJob::CloneBank {
                target_bank_id,
                scope,
            } => {
                let scope: TransferScope = scope.into();
                let archive = self
                    .build_transfer_archive(bank, bank_selection(scope), &ctx)
                    .await?;
                if scope.data {
                    self.authorize_import_archive(&target_bank_id, &archive, &ctx)
                        .await?;
                }
                let cancel = ctx.cancel.clone();
                let (archive, size) = crate::engine::bounded_cpu(&self.cpu_slots, move || {
                    archive::encoded_len(&archive, &cancel).map(|size| (archive, size))
                })
                .await??;
                self.replay_archive(
                    bank,
                    archive,
                    ImportMode::Restore {
                        target: Some(target_bank_id),
                        scope,
                    },
                    Some(size),
                    &ctx,
                )
                .await
            }
        }
    }
    async fn completed_transfer_receipt(
        &self,
        bank: &str,
        operation: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<Option<JsonObject>> {
        if let Some(receipt) = operation.result_metadata.get("transfer_commit") {
            if matches!(
                operation.operation_type.as_str(),
                "import_documents" | "import_bank"
            ) && let Some(key) = operation
                .task_payload
                .as_ref()
                .and_then(|p| p["storage_key"].as_str())
                && let Err(error) = self.delete_bank_file(bank, key, ctx).await
            {
                tracing::warn!(%error, "Could not remove completed transfer file");
            }
            return object(receipt.clone()).map(Some);
        }
        Ok(None)
    }

    async fn run_file_import(
        &self,
        bank: &str,
        key: &str,
        mode: ImportMode,
        ctx: &RequestContext,
    ) -> Result<JsonObject> {
        let bytes = self
            .load_bank_bytes_bounded(bank, key, MAX_TRANSFER_BYTES, ctx)
            .await?
            .ok_or_else(|| Error::NotFound("Transfer archive not found".into()))?;
        let cancel = ctx.cancel.clone();
        let archive =
            crate::engine::bounded_cpu(&self.cpu_slots, move || archive::decode(&bytes, &cancel))
                .await??;
        let result = self.replay_archive(bank, archive, mode, None, ctx).await?;
        if let Err(error) = self.delete_bank_file(bank, key, ctx).await {
            tracing::warn!(%error,"Could not remove imported transfer file");
        }
        Ok(result)
    }
}
