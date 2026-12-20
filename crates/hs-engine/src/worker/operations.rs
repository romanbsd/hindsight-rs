//! Transport-independent operations endpoints consumed by the HTTP slice.
use crate::MemoryEngine;
use hs_core::{
    Error, RequestContext, Result,
    types::{OperationId, OperationStatus},
};
pub use hs_store::OperationView;
use hs_store::{DeleteOperationOutcome, Page, Paged};

impl MemoryEngine {
    /// List bank operations, optionally filtering by status and type.
    /// # Errors
    /// Returns cancellation, validation or storage errors.
    pub async fn list_operations(
        &self,
        bank: &str,
        status: Option<OperationStatus>,
        kind: Option<&str>,
        page: Page,
        ctx: &RequestContext,
    ) -> Result<Paged<OperationView>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.store
            .list_operation_views(
                &self.schema(&ctx)?,
                bank,
                status,
                kind,
                page,
                self.config.webhook_expose_response_body,
            )
            .await
    }
    /// Retrieve a single operation without its private task payload.
    /// # Errors
    /// Propagates storage and cancellation errors.
    pub async fn get_operation(
        &self,
        bank: &str,
        id: OperationId,
        ctx: &RequestContext,
    ) -> Result<Option<OperationView>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.store
            .get_operation_view(
                &self.schema(&ctx)?,
                bank,
                id,
                self.config.webhook_expose_response_body,
            )
            .await
    }
    /// Read the children of a batch within its bank.
    /// # Errors
    /// Propagates storage and cancellation errors.
    pub async fn operation_children(
        &self,
        bank: &str,
        id: OperationId,
        page: Page,
        ctx: &RequestContext,
    ) -> Result<Paged<OperationView>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.store
            .operation_child_views(
                &self.schema(&ctx)?,
                bank,
                id,
                page,
                self.config.webhook_expose_response_body,
            )
            .await
    }
    /// Cancel a pending or processing operation, including active batch children.
    /// # Errors
    /// Propagates storage and cancellation errors.
    pub async fn cancel_operation(
        &self,
        bank: &str,
        id: OperationId,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.store
            .cancel_operation(&self.schema(&ctx)?, bank, id)
            .await
    }
    /// Retry a failed, cancelled or deferred operation while retaining its committed-work checkpoints.
    /// # Errors
    /// Propagates storage and cancellation errors.
    pub async fn retry_operation(
        &self,
        bank: &str,
        id: OperationId,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.store
            .retry_operation_now(&self.schema(&ctx)?, bank, id)
            .await
    }
    /// Delete a terminal operation. An active batch's children remain protected.
    /// # Errors
    /// Returns `Conflict` when the existing operation cannot be deleted.
    pub async fn delete_operation(
        &self,
        bank: &str,
        id: OperationId,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        let schema = self.schema(&ctx)?;
        let (outcome, key) = self
            .store
            .delete_terminal_operation_with_archive(&schema, bank, id)
            .await?;
        match outcome {
            DeleteOperationOutcome::Deleted => {
                if let Some(key) = key
                    && let Err(error) = self.delete_bank_file(bank, &key, &ctx).await
                {
                    tracing::warn!(%error,"Could not delete operation export archive");
                }
                Ok(true)
            }
            DeleteOperationOutcome::Missing => Ok(false),
            DeleteOperationOutcome::Protected => Err(Error::Conflict(
                "Operation is active or belongs to an active batch".into(),
            )),
        }
    }
}
