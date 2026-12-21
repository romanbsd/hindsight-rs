use super::{Item, MemoryEngine, Plan, RetainItem, RetainOptions, normalize::LabelRules};
use crate::ext::{BankAccess, check_write_tags};
use hs_core::{Error, RequestContext, Result, config::HindsightConfig};
use hs_store::tags::TagFilter;
use std::{borrow::Cow, sync::Arc};

impl MemoryEngine {
    pub(super) async fn validate_retain_input(
        &self,
        bank: &str,
        mut items: Vec<RetainItem>,
        opts: &RetainOptions,
        ctx: &mut RequestContext,
    ) -> Result<Vec<RetainItem>> {
        self.resolve_access(bank, "retain", ctx).await?;
        if let Some(validator) = self.validator()
            && !ctx.internal
            && !ctx.sub_operation
            && let Some(enriched) = validator
                .validate_retain(
                    BankAccess {
                        bank,
                        operation: "retain",
                        ctx,
                    },
                    &items,
                )
                .await
                .accepted()?
        {
            items = enriched;
        }
        if !ctx.has_tag_scope() {
            return Ok(items);
        }
        let document_tags = opts.document_tags.as_deref().unwrap_or_default();
        check_write_tags(ctx, document_tags)?;
        for item in &items {
            let mut tags = item.tags.clone().unwrap_or_default();
            tags.extend_from_slice(document_tags);
            if item.update_mode == Some(super::UpdateMode::Append) && item.tags.is_none() {
                continue; // The locked document version determines inherited tags.
            }
            Self::validate_tags(ctx, &tags)?;
            if let Some(scopes) = &item.observation_scopes {
                hs_core::scopes::check_observation_write_scopes(ctx, &tags, Some(scopes))?;
            }
        }
        Ok(items)
    }
    pub(super) fn validate_item_config(
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<()> {
        if ctx.has_write_scope() {
            Self::validate_labels(&LabelRules::compile(config.entity_labels.as_ref()), ctx)?;
        }
        Ok(())
    }
    fn validate_labels(labels: &LabelRules, ctx: &RequestContext) -> Result<()> {
        if ctx.has_write_scope() && labels.emits_tags() {
            return Err(Error::Forbidden(
                "Automatic entity-label tags require unrestricted tag writes".into(),
            ));
        }
        Ok(())
    }
    pub(super) fn validate_prepared_tags(
        items: &[(String, Arc<[Item]>)],
        ctx: &RequestContext,
    ) -> Result<()> {
        if !ctx.has_tag_scope() {
            return Ok(());
        }
        for (_, items) in items {
            for item in &**items {
                Self::validate_labels(&item.profile.labels, ctx)?;
                if item.input.update_mode != Some(super::UpdateMode::Append)
                    || item.input.tags.is_some()
                {
                    Self::validate_effective_tags(ctx, &item.tags, item.effective_scopes())?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn validate_prior_tags(
        plan: &Plan,
        items: &[Item],
        ctx: &RequestContext,
    ) -> Result<()> {
        if !ctx.has_tag_scope() {
            return Ok(());
        }
        if let Some(prior) = &plan.prior {
            if !TagFilter::matches_groups(&ctx.tag_scope, Some(&prior.tags)) {
                return Err(Error::NotFound("Document not found".into()));
            }
            check_write_tags(ctx, &prior.tags)?;
        }
        Self::validate_tags(ctx, &plan.document.tags)?;
        for item in items {
            Self::validate_effective_tags(ctx, plan.tags_for(item), item.effective_scopes())?;
        }
        Ok(())
    }
    pub(super) fn validate_effective_tags(
        ctx: &RequestContext,
        tags: &[String],
        scopes: Option<&hs_core::config::ObservationScopes>,
    ) -> Result<()> {
        Self::validate_tags(ctx, tags)?;
        hs_core::scopes::check_observation_write_scopes(ctx, tags, scopes)
    }

    pub(super) fn validate_tags(ctx: &RequestContext, tags: &[String]) -> Result<()> {
        check_write_tags(ctx, tags)?;
        if !TagFilter::matches_groups(&ctx.tag_scope, Some(tags)) {
            return Err(Error::Forbidden(
                "Retain tags are outside the caller's read scope".into(),
            ));
        }
        Ok(())
    }
}

// Keep reviewed tags with the fact so storage and subsequent retries see the
// approved scope rather than regenerating automatic labels.
pub(super) fn fact_tags<'a>(
    item: &'a Item,
    fact: &'a super::normalize::Fact,
    base_tags: &'a [String],
) -> Cow<'a, [String]> {
    if let Some(tags) = &fact.reviewed_tags {
        return Cow::Borrowed(tags);
    }
    let mut tags = Cow::Borrowed(base_tags);
    for label in item.profile.labels.tags(fact) {
        tags.to_mut().push(label);
    }
    if let Cow::Owned(tags) = &mut tags {
        tags.sort_unstable();
        tags.dedup();
    }
    tags
}

impl MemoryEngine {
    pub(super) async fn review_facts(
        &self,
        facts: &mut Vec<super::normalize::Fact>,
        item: &Item,
        base_tags: &[String],
        scope: &super::CommitScope<'_>,
    ) -> Result<()> {
        if facts.is_empty() {
            return Ok(());
        }
        if let Some(validator) = self.validator() {
            let reviewed = facts
                .iter()
                .map(|fact| crate::ext::ReviewedFact {
                    text: &fact.text,
                    fact_type: fact.kind,
                    tags: fact_tags(item, fact, base_tags),
                    entities: fact
                        .entities
                        .iter()
                        .map(|entity| entity.text.as_str())
                        .collect(),
                })
                .collect::<Vec<_>>();
            if let Some(reviews) = validator
                .review_retain_facts(
                    BankAccess {
                        bank: scope.input.bank,
                        operation: "retain",
                        ctx: scope.ctx,
                    },
                    scope.input.id,
                    &reviewed,
                )
                .await?
            {
                if reviews.len() != facts.len() {
                    return Err(Error::BadRequest(
                        "Retain fact review must return one verdict per fact".into(),
                    ));
                }
                if reviews.iter().all(|review| review.keep) {
                    for (fact, review) in facts.iter_mut().zip(reviews) {
                        fact.reviewed_tags = normalized_review_tags(review.tags);
                    }
                } else {
                    let mut mapping = Vec::with_capacity(reviews.len());
                    let mut kept = Vec::with_capacity(facts.len());
                    for (mut fact, review) in std::mem::take(facts).into_iter().zip(reviews) {
                        if review.keep {
                            mapping.push(Some(kept.len()));
                            fact.reviewed_tags = normalized_review_tags(review.tags);
                            kept.push(fact);
                        } else {
                            mapping.push(None);
                        }
                    }
                    for fact in &mut kept {
                        fact.causal.retain_mut(|(target, _)| {
                            if let Some(mapped) = mapping.get(*target).copied().flatten() {
                                *target = mapped;
                                true
                            } else {
                                false
                            }
                        });
                    }
                    *facts = kept;
                }
            }
        }
        if scope.ctx.has_tag_scope() {
            for fact in facts {
                Self::validate_tags(scope.ctx, &fact_tags(item, fact, base_tags))?;
            }
        }
        Ok(())
    }
}

fn normalized_review_tags(tags: Option<Vec<String>>) -> Option<Vec<String>> {
    tags.map(|mut tags| {
        tags.sort_unstable();
        tags.dedup();
        tags
    })
}
