//! Extension authorization, enrichment, review, and completion contracts (D-103).
use crate::{
    MemoryEngine,
    consolidation::{ConsolidationOutcome, ConsolidationTask},
    recall::{RecallRequest, RecallResponse},
    reflect::{ReflectRequest, ReflectResponse},
    retain::{RetainItem, RetainOutcome},
};
use async_trait::async_trait;
use hs_core::{
    Error, RequestContext, Result,
    types::{FactType, MemoryId, TagGroup},
};
use hs_store::tags::TagFilter;
use std::sync::Arc;

/// A validation verdict with optional typed enrichment.
#[derive(Clone, Debug, Default)]
pub enum Validation<T = ()> {
    #[default]
    Accept,
    AcceptWith(T),
    Reject {
        reason: String,
        status: u16,
    },
}
impl<T> Validation<T> {
    #[must_use]
    pub fn reject(reason: impl Into<String>) -> Self {
        Self::Reject {
            reason: reason.into(),
            status: 403,
        }
    }
    /// Convert rejection into the public status and reason.
    /// # Errors
    /// Returns the validator's rejection.
    pub fn accepted(self) -> Result<Option<T>> {
        match self {
            Self::Accept => Ok(None),
            Self::AcceptWith(value) => Ok(Some(value)),
            Self::Reject { reason, status } => Err(Error::Rejected { status, reason }),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BankAccess<'a> {
    pub bank: &'a str,
    pub operation: &'a str,
    pub ctx: &'a RequestContext,
}

#[derive(Clone, Copy, Debug)]
pub struct Precheck<'a> {
    pub access: BankAccess<'a>,
    pub content_length: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct ReviewedFact<'a> {
    pub text: &'a str,
    pub fact_type: FactType,
    pub tags: std::borrow::Cow<'a, [String]>,
    pub entities: Vec<&'a str>,
}
#[derive(Clone, Copy, Debug)]
pub struct ReviewedAction<'a> {
    pub target: Option<MemoryId>,
    pub text: &'a str,
    pub tags: &'a [String],
}
#[derive(Clone, Debug)]
pub struct MemoryReview {
    pub keep: bool,
    pub tags: Option<Vec<String>>,
}
impl Default for MemoryReview {
    fn default() -> Self {
        Self {
            keep: true,
            tags: None,
        }
    }
}

/// Candidate report supplied before a generated mental model is persisted.
#[derive(Clone, Copy, Debug)]
pub struct MentalModelCandidate<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub source_query: &'a str,
    pub current_content: &'a str,
    pub candidate_content: &'a str,
}

/// Optional compiled policy. Default methods accept and leave the input unchanged.
#[async_trait]
pub trait OperationValidator: Send + Sync {
    async fn precheck(&self, _ctx: Precheck<'_>) -> Validation {
        Validation::Accept
    }
    async fn validate_retain(
        &self,
        _ctx: BankAccess<'_>,
        _items: &[RetainItem],
    ) -> Validation<Vec<RetainItem>> {
        Validation::Accept
    }
    async fn validate_recall(
        &self,
        _ctx: BankAccess<'_>,
        _request: &RecallRequest,
    ) -> Validation<TagFilter> {
        Validation::Accept
    }
    async fn validate_reflect(
        &self,
        _ctx: BankAccess<'_>,
        _request: &ReflectRequest,
    ) -> Validation<TagFilter> {
        Validation::Accept
    }
    async fn validate_consolidate(
        &self,
        _ctx: BankAccess<'_>,
        _task: &ConsolidationTask,
    ) -> Validation {
        Validation::Accept
    }
    async fn validate_bank_read(&self, _ctx: BankAccess<'_>) -> Validation {
        Validation::Accept
    }
    async fn validate_bank_write(&self, _ctx: BankAccess<'_>) -> Validation {
        Validation::Accept
    }
    async fn validate_create_bank(&self, _ctx: BankAccess<'_>) -> Validation {
        Validation::Accept
    }
    async fn validate_import(
        &self,
        _ctx: BankAccess<'_>,
        _documents: &[(&str, &str)],
    ) -> Validation {
        Validation::Accept
    }
    async fn validate_mental_model_get(&self, _ctx: BankAccess<'_>, _id: &str) -> Validation {
        Validation::Accept
    }
    async fn validate_mental_model_refresh(
        &self,
        _ctx: BankAccess<'_>,
        _id: Option<&str>,
    ) -> Validation {
        Validation::Accept
    }
    async fn validate_mental_model_candidate(
        &self,
        _ctx: BankAccess<'_>,
        _candidate: MentalModelCandidate<'_>,
    ) -> Validation {
        Validation::Accept
    }
    async fn validate_memory_update(&self, _ctx: BankAccess<'_>, _id: MemoryId) -> Validation {
        Validation::Accept
    }
    async fn validate_knowledge_bank_read(&self, _ctx: BankAccess<'_>) -> Validation {
        Validation::Accept
    }
    async fn validate_knowledge_bank_write(&self, _ctx: BankAccess<'_>) -> Validation {
        Validation::Accept
    }
    async fn validate_create_knowledge_bank(&self, _ctx: BankAccess<'_>) -> Validation {
        Validation::Accept
    }
    async fn resolve_tag_scope(&self, _ctx: BankAccess<'_>) -> Result<Option<Vec<TagGroup>>> {
        Ok(None)
    }
    async fn resolve_write_tag_scope(&self, _ctx: BankAccess<'_>) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
    /// Resolve both trusted tag scopes together. Implementations that obtain
    /// permissions from one provider can override this hook with a single lookup.
    async fn resolve_scopes(
        &self,
        ctx: BankAccess<'_>,
    ) -> Result<(Option<Vec<TagGroup>>, Option<Vec<String>>)> {
        Ok((
            self.resolve_tag_scope(ctx).await?,
            self.resolve_write_tag_scope(ctx).await?,
        ))
    }
    async fn bank_list_scope(&self, _ctx: &RequestContext) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
    async fn filter_bank_list(
        &self,
        _ctx: &RequestContext,
        _ids: &[String],
    ) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
    async fn filter_mcp_tools(
        &self,
        _ctx: BankAccess<'_>,
        _tools: &[&str],
    ) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
    async fn review_retain_facts(
        &self,
        _ctx: BankAccess<'_>,
        _document: &str,
        _facts: &[ReviewedFact<'_>],
    ) -> Result<Option<Vec<MemoryReview>>> {
        Ok(None)
    }
    async fn filter_consolidation_actions(
        &self,
        _ctx: BankAccess<'_>,
        _actions: &[ReviewedAction<'_>],
    ) -> Result<Option<Vec<MemoryReview>>> {
        Ok(None)
    }
    async fn on_retain_complete(
        &self,
        _ctx: BankAccess<'_>,
        _result: &RetainOutcome,
    ) -> Result<()> {
        Ok(())
    }
    async fn on_recall_complete(
        &self,
        _ctx: BankAccess<'_>,
        _result: &RecallResponse,
    ) -> Result<()> {
        Ok(())
    }
    async fn on_reflect_complete(
        &self,
        _ctx: BankAccess<'_>,
        _result: &ReflectResponse,
    ) -> Result<()> {
        Ok(())
    }
    async fn on_consolidate_complete(
        &self,
        _ctx: BankAccess<'_>,
        _result: &ConsolidationOutcome,
    ) -> Result<()> {
        Ok(())
    }
    async fn on_mental_model_get_complete(&self, _ctx: BankAccess<'_>, _id: &str) -> Result<()> {
        Ok(())
    }
    async fn on_mental_model_refresh_complete(
        &self,
        _ctx: BankAccess<'_>,
        _id: &str,
    ) -> Result<()> {
        Ok(())
    }
    async fn on_memory_update_complete(&self, _ctx: BankAccess<'_>, _id: MemoryId) -> Result<()> {
        Ok(())
    }
}

#[derive(Default)]
pub struct NoopValidator;
#[async_trait]
impl OperationValidator for NoopValidator {}

impl MemoryEngine {
    /// The configured policy, if any. No dynamic dispatch on the default path.
    #[must_use]
    pub fn validator(&self) -> Option<&Arc<dyn OperationValidator>> {
        self.validator.as_ref()
    }

    /// Resolve a caller's read and write scopes for this bank once per operation.
    /// # Errors
    /// Propagates validator errors and invalid scope shape.
    pub async fn resolve_access(
        &self,
        bank: &str,
        operation: &str,
        ctx: &mut RequestContext,
    ) -> Result<()> {
        if ctx.internal {
            return Ok(());
        }
        let Some(validator) = &self.validator else {
            return Ok(());
        };
        let schema = self.schema(ctx)?.as_str();
        // HTTP and MCP names can differ from the common engine entry point.
        let canonical = match operation {
            "retain_memories" | "sync_retain" => "retain",
            "recall_memories" => "recall",
            "invalidate_memory" => "update_memory",
            "export_bank_transfer" => "export_documents",
            "import_bank_transfer" => "import_documents",
            other => other,
        };
        if ctx
            .resolved_access
            .as_ref()
            .is_some_and(|resolved| resolved.covers(ctx, schema, bank, canonical))
        {
            return Ok(());
        }
        let access = BankAccess {
            bank,
            operation,
            ctx,
        };
        let started = std::time::Instant::now();
        let scopes = validator.resolve_scopes(access).await;
        self.store.telemetry().validator_phase(
            ctx,
            operation,
            "pre",
            started.elapsed().as_secs_f64(),
        );
        let (groups, writable) = scopes?;
        let groups = groups.unwrap_or_default();
        TagGroup::validate_trusted_groups(&groups)?;
        // Explicit child operations in the same bank inherit the parent
        // restrictions above. A different bank requires its own lookup.
        let schema = schema.to_owned();
        ctx.tag_scope = groups.into();
        ctx.write_tag_scope = writable.map(Into::into);
        ctx.resolved_access = Some(Arc::new(hs_core::ResolvedAccess::new(
            ctx, schema, bank, canonical,
        )));
        Ok(())
    }
    /// Apply authorization to a resolved transport bank, including implicit creation.
    /// # Errors
    /// Returns rejection or scope evaluation errors.
    pub async fn authorize_bank(
        &self,
        bank: &str,
        operation: &str,
        write: bool,
        creates: bool,
        ctx: &mut RequestContext,
    ) -> Result<()> {
        self.resolve_access(bank, operation, ctx).await?;
        if let Some(validator) = &self.validator {
            let access = BankAccess {
                bank,
                operation,
                ctx,
            };
            if write {
                validator.validate_bank_write(access).await.accepted()?;
            } else {
                validator.validate_bank_read(access).await.accepted()?;
            }
            if creates {
                validator.validate_create_bank(access).await.accepted()?;
            }
        }
        Ok(())
    }

    /// Apply a write gate for an engine operation whose transport has not already resolved access.
    pub(crate) async fn authorize_document_mutation(
        &self,
        bank: &str,
        operation: &str,
        ctx: &mut RequestContext,
    ) -> Result<()> {
        if ctx.internal {
            return Ok(());
        }
        let schema = self.schema(ctx)?;
        if ctx
            .resolved_access
            .as_ref()
            .is_some_and(|resolved| resolved.covers(ctx, schema.as_str(), bank, operation))
        {
            return Ok(());
        }
        self.authorize_bank(bank, operation, true, false, ctx).await
    }

    /// Invoke the model-specific read gate before fetching its contents.
    /// # Errors
    /// Returns validator rejection.
    pub async fn validate_model_get(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<()> {
        if let Some(validator) = &self.validator {
            validator
                .validate_mental_model_get(
                    BankAccess {
                        bank,
                        operation: "get_mental_model",
                        ctx,
                    },
                    id,
                )
                .await
                .accepted()?;
        }
        Ok(())
    }
    /// Notify the policy of a successful model read.
    pub async fn complete_model_get(&self, bank: &str, id: &str, ctx: &RequestContext) {
        if let Some(validator) = &self.validator {
            self.post(|| {
                let validator = validator.clone();
                let bank = bank.to_owned();
                let id = id.to_owned();
                let ctx = ctx.clone();
                async move {
                    validator
                        .on_mental_model_get_complete(
                            BankAccess {
                                bank: &bank,
                                operation: "get_mental_model",
                                ctx: &ctx,
                            },
                            &id,
                        )
                        .await
                }
            })
            .await;
        }
    }
    pub(crate) async fn validate_model_refresh(
        &self,
        bank: &str,
        id: Option<&str>,
        ctx: &RequestContext,
    ) -> Result<()> {
        if let Some(validator) = &self.validator {
            validator
                .validate_mental_model_refresh(
                    BankAccess {
                        bank,
                        operation: "refresh_mental_model",
                        ctx,
                    },
                    id,
                )
                .await
                .accepted()?;
        }
        Ok(())
    }

    /// Wait for bounded completion hooks after the service stops accepting work.
    pub async fn drain_extensions(&self) {
        let _ = self.post_slots.acquire_many(32).await;
    }
    pub(crate) async fn post<F>(&self, create_work: impl FnOnce() -> F)
    where
        F: std::future::Future<Output = Result<()>> + Send + 'static,
    {
        // Bound observer tasks. Waiting for capacity applies backpressure without
        // dropping completion records when an extension is temporarily slow.
        if let Ok(permit) = self.post_slots.clone().acquire_owned().await {
            let work = create_work();
            tokio::spawn(async move {
                let _permit = permit;
                match tokio::time::timeout(std::time::Duration::from_secs(30), work).await {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => tracing::warn!(%error,"Operation completion hook failed"),
                    Err(_) => tracing::warn!("Operation completion hook timed out"),
                }
            });
        }
    }
}

/// AND the trusted scope into the caller's filter.
#[must_use]
pub fn scoped_filter(ctx: &RequestContext, mut filter: TagFilter) -> TagFilter {
    filter.groups.extend(ctx.tag_scope.iter().cloned());
    filter
}

pub use hs_core::scopes::check_write_tags;

#[cfg(test)]
#[path = "completion_bench.rs"]
mod pass1_bench;
