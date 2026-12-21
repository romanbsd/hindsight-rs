//! Document curation and durable bulk deletion (D-104).
use crate::MemoryEngine;
use hs_core::{
    Error, QueuedAuthorization, RequestContext, Result,
    prompt::sanitize_text,
    types::{AsyncOperation, MemoryId, OperationId},
};
use hs_store::{
    ConsolidationTask, DocumentDeleteCounts, DocumentPatch, DocumentSelector, NewOperation, PgStore,
};
use serde_json::{Value, json};
use uuid::Uuid;

const DOCUMENT_DELETE_BATCH: i64 = 100;

impl MemoryEngine {
    /// Patch document tags, observation scopes and metadata without extracting content.
    /// # Errors
    /// Rejects invalid scopes and propagates storage errors.
    pub async fn update_document(
        &self,
        bank: &str,
        id: &str,
        patch: &DocumentPatch,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let mut ctx = self.context(ctx);
        self.authorize_document_mutation(bank, "update_document", &mut ctx)
            .await?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        let mut patch = patch.clone();
        for tag in patch
            .tags
            .iter_mut()
            .flatten()
            .chain(patch.add_tags.iter_mut().flatten())
            .chain(patch.remove_tags.iter_mut().flatten())
        {
            *tag = sanitize_text(std::mem::take(tag));
        }
        if let Some(hs_core::config::ObservationScopes::Scopes(scopes)) =
            &mut patch.observation_scopes
        {
            for tag in scopes.iter_mut().flatten() {
                *tag = sanitize_text(std::mem::take(tag));
            }
        }
        patch.context = patch.context.map(sanitize_text);
        patch.metadata = patch.metadata.map(|metadata| {
            metadata
                .into_iter()
                .map(|(k, v)| (sanitize_text(k), sanitize_text(v)))
                .collect()
        });
        self.store
            .patch_document(&self.schema(&ctx)?, bank, id, &patch, &config, &ctx)
            .await
    }
    /// Delete a visible document and schedule consolidation of its surviving evidence.
    /// # Errors
    /// Rejects scope restrictions and propagates database failures.
    pub async fn delete_document(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<Option<Vec<MemoryId>>> {
        let mut ctx = self.context(ctx);
        self.authorize_document_mutation(bank, "delete_document", &mut ctx)
            .await?;
        let schema = self.schema(&ctx)?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        let (deleted, keys) = self
            .store
            .delete_document_counted_with_files_configured(
                &schema,
                bank,
                id,
                &ctx,
                Some(config.enable_observations),
            )
            .await?;
        if deleted.is_some() {
            self.cleanup_unreferenced_files(bank, &keys, &ctx).await;
        }
        if deleted.as_ref().is_some_and(|ids| !ids.is_empty())
            && config.enable_auto_consolidation
            && let Err(error) = self
                .store
                .with_bank_commit(&schema, bank, async |tx| {
                    PgStore::enqueue_consolidation_in(
                        tx,
                        &schema,
                        bank,
                        &ConsolidationTask::default(),
                    )
                    .await
                })
                .await
        {
            tracing::warn!(%error,"Could not enqueue consolidation after document deletion");
        }
        Ok(deleted)
    }

    /// Count each distinct affected memory and observation, without mutation.
    /// # Errors
    /// Rejects scoped bank-wide selection and propagates storage errors.
    pub async fn preview_document_delete(
        &self,
        bank: &str,
        selector: &DocumentSelector,
        ctx: &RequestContext,
    ) -> Result<DocumentDeleteCounts> {
        let ctx = self.document_delete_context(bank, ctx).await?;
        let schema = self.schema(&ctx)?;
        ctx.check_cancelled()?;
        self.store
            .preview_document_delete(&schema, bank, selector)
            .await
    }
    /// Queue a bank-wide selector for the worker to resolve at execution time.
    /// # Errors
    /// Rejects scoped or invalid selectors and propagates storage errors.
    pub async fn submit_document_delete(
        &self,
        bank: &str,
        selector: &DocumentSelector,
        ctx: &RequestContext,
    ) -> Result<OperationId> {
        let ctx = self.document_delete_context(bank, ctx).await?;
        selector.validate()?;
        let id = Uuid::new_v4();
        let payload = QueuedAuthorization::attach(
            &ctx,
            json!({"selector":selector,"bank_id":bank,"operation_id":id,"type":"delete_documents"}),
        )?;
        let schema = self.schema(&ctx)?;
        self.store
            .insert_operation(
                &schema,
                bank,
                &NewOperation {
                    id,
                    operation_type: "delete_documents".into(),
                    payload,
                    serialization_key: Some("delete_documents".into()),
                },
            )
            .await?;
        Ok(id)
    }
    async fn document_delete_context(
        &self,
        bank: &str,
        ctx: &RequestContext,
    ) -> Result<RequestContext> {
        let mut ctx = self.context(ctx);
        self.authorize_document_mutation(bank, "delete_documents", &mut ctx)
            .await?;
        if ctx.has_tag_scope() {
            return Err(Error::Forbidden(
                "Bulk document deletion requires unrestricted bank access".into(),
            ));
        }
        Ok(ctx)
    }
    /// Resolve and remove the selected documents in bounded transactions.
    /// # Errors
    /// Rejects stale claims, invalid or restricted requests and propagates storage failures.
    pub async fn run_queued_delete_documents(
        &self,
        bank: &str,
        op: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<Value> {
        if op.operation_type != "delete_documents" || op.bank_id != bank {
            return Err(Error::BadRequest("Not a document delete operation".into()));
        }
        let payload = op
            .task_payload
            .as_ref()
            .ok_or_else(|| Error::BadRequest("Missing document delete payload".into()))?;
        let ctx = QueuedAuthorization::worker_context(Some(payload), ctx, op.operation_id, true)?;
        let ctx = self.document_delete_context(bank, &ctx).await?;
        let selector =
            DocumentSelector::deserialize(&payload["selector"]).map_err(anyhow::Error::from)?;
        let schema = self.schema(&ctx)?;
        let mut progress = loop {
            ctx.check_cancelled()?;
            let mut progress = self
                .store
                .advance_document_delete(
                    &schema,
                    bank,
                    op.operation_id,
                    &selector,
                    DOCUMENT_DELETE_BATCH,
                    &ctx,
                )
                .await?;
            let keys = std::mem::take(&mut progress.retired_files);
            self.cleanup_unreferenced_files(bank, &keys, &ctx).await;
            if !progress.pending {
                break progress;
            }
        };
        let config = if progress.counts.memory_units > 0 {
            match self.resolver.resolve(bank, &ctx).await {
                Ok(config) => Some(config),
                Err(error) if progress.finalized => {
                    tracing::warn!(%error,"Could not resolve configuration after document deletion");
                    None
                }
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        if !progress.finalized {
            let auto_consolidate = config
                .as_ref()
                .is_some_and(|config| config.enable_auto_consolidation);
            progress = self
                .store
                .finish_document_delete(&schema, bank, op.operation_id, auto_consolidate, &ctx)
                .await?;
        }
        if progress.counts.memory_units > 0
            && let Err(error) = self
                .store
                .queue_retracted_mental_models_configured(
                    &schema,
                    bank,
                    config.as_ref().map(|config| config.enable_observations),
                )
                .await
        {
            tracing::warn!(%error,"Could not queue mental models after document deletion");
        }
        let count = progress.counts;
        Ok(
            json!({"documents":count.documents,"memory_units":count.memory_units,"observations":count.observations,"sources_requeued":count.sources_requeued,"documents_selected":progress.selected}),
        )
    }
}
use serde::Deserialize;
