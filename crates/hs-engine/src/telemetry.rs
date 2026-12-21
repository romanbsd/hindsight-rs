//! Operation telemetry shares the store recorder, writer and trusted tenant context.
use crate::MemoryEngine;
use hs_core::{
    RequestContext, Result,
    telemetry::{DeferredTrace, OperationTrace},
};

impl MemoryEngine {
    pub(crate) fn operation_trace(
        &self,
        bank: &str,
        operation: &'static str,
        ctx: &RequestContext,
    ) -> OperationTrace {
        OperationTrace::new(
            self.store.telemetry().clone(),
            self.store.trace_sink(),
            bank,
            operation,
            &self.context(ctx),
        )
    }
    /// Bind a scoped model call when no existing operation already owns its attribution.
    pub(crate) async fn model_scope<T>(
        &self,
        bank: &str,
        operation: &'static str,
        ctx: &RequestContext,
        future: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        let ctx = self.context(ctx);
        if OperationTrace::current().is_some_and(|current| {
            current.belongs_to(ctx.schema.as_deref().unwrap_or("public"), bank)
        }) {
            return future.await;
        }
        let trace = self.operation_trace(bank, operation, &ctx);
        trace.scope(future).await
    }
    pub(crate) async fn creation_trace(
        &self,
        bank: &str,
        operation: &'static str,
        ctx: &RequestContext,
    ) -> (OperationTrace, Option<DeferredTrace>) {
        let mut trace = self.operation_trace(bank, operation, ctx);
        if ctx
            .trace_bank_identity
            .as_ref()
            .is_none_or(|(resolved, _)| resolved != bank)
            && let Ok(schema) = self.schema(ctx)
            && let Ok(Some(id)) = self.store.get_bank_identity(&schema, bank).await
        {
            trace = trace.with_identity(id);
        }
        trace.defer_uncreated()
    }
}
