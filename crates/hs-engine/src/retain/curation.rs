//! Doc 14 curation reuses retain's date/entity embedding and durable graph paths (D-104).
use super::{
    FactDates, MemoryEngine, augment_text, clean,
    entities::EntityPlan,
    normalize::{LabelRules, Mention},
};
use crate::ext::BankAccess;
use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    time::parse_iso,
    types::{FactType, LinkType, MemoryId},
};
use hs_store::{
    ConsolidationTask, CurationSnapshot, CurationUnit, CurationValues, NewLink, PgStore,
    RetainProbe, Schema, Vector,
};
use jiff::{Timestamp, tz::TimeZone};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, collections::HashSet};

/// A field correction and/or reversible curation state change.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct MemoryPatch {
    pub text: Option<String>,
    pub context: Option<String>,
    pub occurred_start: Option<String>,
    pub occurred_end: Option<String>,
    pub mentioned_at: Option<String>,
    pub fact_type: Option<FactType>,
    pub entities: Option<Vec<String>>,
    #[serde(default = "default_resolve")]
    pub resolve_entities: bool,
    pub tags: Option<Vec<String>>,
    pub state: Option<String>,
    pub reason: Option<String>,
}
fn default_resolve() -> bool {
    true
}
impl Default for MemoryPatch {
    fn default() -> Self {
        Self {
            text: None,
            context: None,
            occurred_start: None,
            occurred_end: None,
            mentioned_at: None,
            fact_type: None,
            entities: None,
            resolve_entities: true,
            tags: None,
            state: None,
            reason: None,
        }
    }
}
impl MemoryPatch {
    fn editing(&self) -> bool {
        self.text.is_some()
            || self.context.is_some()
            || self.occurred_start.is_some()
            || self.occurred_end.is_some()
            || self.mentioned_at.is_some()
            || self.fact_type.is_some()
            || self.entities.is_some()
            || self.tags.is_some()
    }
    fn validate(&self) -> Result<()> {
        if self
            .state
            .as_deref()
            .is_some_and(|s| !matches!(s, "valid" | "invalidated"))
        {
            return Err(Error::BadRequest(
                "Invalid state: expected 'valid' or 'invalidated'".into(),
            ));
        }
        if self
            .text
            .as_ref()
            .is_some_and(|text| text.trim().is_empty())
        {
            return Err(Error::BadRequest("text must not be empty.".into()));
        }
        if self
            .fact_type
            .is_some_and(|kind| !matches!(kind, FactType::World | FactType::Experience))
        {
            return Err(Error::BadRequest(
                "Invalid fact_type: expected 'world' or 'experience'".into(),
            ));
        }
        if !self.editing() && self.state.is_none() {
            return Err(Error::BadRequest(
                "Provide at least one field to edit or a curation state".into(),
            ));
        }
        Ok(())
    }
}

fn patched_date(previous: Option<Timestamp>, change: Option<&str>) -> Result<Option<Timestamp>> {
    match change {
        None => Ok(previous),
        Some("") => Ok(None),
        Some(raw) => parse_iso(raw, &TimeZone::UTC).map(Some),
    }
}

fn edited_unit<'a>(
    prior: &'a CurationUnit,
    patch: &MemoryPatch,
    ctx: &RequestContext,
) -> Result<CurationValues<'a>> {
    let mut unit = CurationValues::from(prior);
    if let Some(text) = &patch.text {
        unit.text = Cow::Owned(clean(text.clone()));
    }
    if let Some(context) = &patch.context {
        unit.context = (!context.is_empty()).then(|| Cow::Owned(clean(context.clone())));
    }
    unit.occurred_start = patched_date(unit.occurred_start, patch.occurred_start.as_deref())?;
    unit.occurred_end = patched_date(unit.occurred_end, patch.occurred_end.as_deref())?;
    unit.mentioned_at = patched_date(unit.mentioned_at, patch.mentioned_at.as_deref())?;
    if patch.occurred_start.is_some() || patch.mentioned_at.is_some() {
        unit.event_date = unit.occurred_start.or(unit.mentioned_at);
    }
    if let Some(kind) = patch.fact_type {
        unit.fact_type = kind;
    }
    if let Some(tags) = &patch.tags {
        let mut tags = tags.iter().cloned().map(clean).collect::<Vec<_>>();
        tags.sort_unstable();
        tags.dedup();
        MemoryEngine::validate_effective_tags(
            ctx,
            &tags,
            hs_core::scopes::parse_write_scopes(prior.observation_scopes.as_ref())?.as_ref(),
        )?;
        unit.tags = Cow::Owned(tags);
    }
    Ok(unit)
}

struct EditWrite<'a> {
    unit: CurationValues<'a>,
    entities: Option<EntityPlan>,
    vector: Vector,
    after: EditAfter<'a>,
}
enum EditAfter<'a> {
    Active(Vec<NewLink>),
    Invalidate(Option<&'a str>),
}
enum CurationWrite<'a> {
    Unchanged,
    Reason(&'a str),
    Invalidate(Option<&'a str>),
    Restore {
        vector: Vector,
        temporal: Vec<NewLink>,
    },
    Edit(Box<EditWrite<'a>>),
}
impl CurationWrite<'_> {
    fn retracts(&self) -> bool {
        matches!(self, Self::Edit(_) | Self::Invalidate(_))
    }
}

impl MemoryEngine {
    /// Curate one visible world/experience fact. Re-embedding and entity planning
    /// happen outside the bank lock; stale plans are retried from fresh state.
    /// # Errors
    /// Rejects validation, scope or concurrent conflicts, and propagates model/storage errors.
    pub async fn curate_memory(
        &self,
        bank: &str,
        id: MemoryId,
        patch: &MemoryPatch,
        ctx: &RequestContext,
    ) -> Result<()> {
        patch.validate()?;
        let mut ctx = self.context(ctx);
        self.authorize_document_mutation(bank, "update_memory", &mut ctx)
            .await?;
        if let Some(validator) = self.validator() {
            validator
                .validate_memory_update(
                    BankAccess {
                        bank,
                        operation: "update_memory",
                        ctx: &ctx,
                    },
                    id,
                )
                .await
                .accepted()?;
        }
        let schema = self.schema(&ctx)?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        for _ in 0..4 {
            ctx.check_cancelled()?;
            let prior = self
                .store
                .curation_snapshot(&schema, bank, id)
                .await?
                .ok_or_else(|| Error::NotFound("Memory unit not found".into()))?;
            prior.authorize(&ctx)?;
            let write = self
                .model_scope(
                    bank,
                    "update_memory",
                    &ctx,
                    Box::pin(self.plan_curation(bank, &prior, patch, &ctx, &config)),
                )
                .await?;
            let retracts = write.retracts();
            let result = self
                .commit_curation(bank, &prior, &ctx, write, config.enable_auto_consolidation)
                .await;
            match result {
                Ok(()) => {
                    if retracts
                        && let Err(error) = self
                            .store
                            .queue_retracted_mental_models_configured(
                                &schema,
                                bank,
                                Some(config.enable_observations),
                            )
                            .await
                    {
                        tracing::warn!(%error,"Could not queue mental models after curation");
                    }
                    return Ok(());
                }
                Err(Error::Replan) => {}
                Err(error) => return Err(error),
            }
        }
        Err(Error::Conflict(
            "Memory changed while preparing curation; retry".into(),
        ))
    }
    async fn plan_curation<'a>(
        &self,
        bank: &str,
        prior: &'a CurationSnapshot,
        patch: &'a MemoryPatch,
        ctx: &RequestContext,
        config: &HindsightConfig,
    ) -> Result<CurationWrite<'a>> {
        if prior.archived && patch.editing() {
            return Err(Error::BadRequest(
                "Cannot edit an invalidated memory; revert it to 'valid' first.".into(),
            ));
        }
        let invalidate = !prior.archived && patch.state.as_deref() == Some("invalidated");
        if patch.editing() {
            let schema = self.schema(ctx)?;
            let unit = edited_unit(&prior.unit, patch, ctx)?;
            let (entities, vector) = self
                .curation_edit_embedding(bank, &schema, prior, patch, &unit, config, ctx)
                .await?;
            let after = if invalidate {
                EditAfter::Invalidate(patch.reason.as_deref())
            } else {
                EditAfter::Active(
                    self.curation_temporal_links(bank, &schema, &unit, &vector)
                        .await?,
                )
            };
            Ok(CurationWrite::Edit(Box::new(EditWrite {
                unit,
                entities,
                vector,
                after,
            })))
        } else if prior.archived && patch.state.as_deref() == Some("valid") {
            let schema = self.schema(ctx)?;
            let unit = CurationValues::from(&prior.unit);
            let vector = self
                .curation_embedding(
                    &unit,
                    prior.entities.iter().map(|(_, name)| name.as_str()),
                    config,
                    ctx,
                )
                .await?;
            let temporal = self
                .curation_temporal_links(bank, &schema, &unit, &vector)
                .await?;
            Ok(CurationWrite::Restore { vector, temporal })
        } else if invalidate {
            Ok(CurationWrite::Invalidate(patch.reason.as_deref()))
        } else if prior.archived
            && patch.state.as_deref() == Some("invalidated")
            && let Some(reason) = patch.reason.as_deref()
        {
            Ok(CurationWrite::Reason(reason))
        } else {
            Ok(CurationWrite::Unchanged)
        }
    }

    #[allow(clippy::too_many_arguments)] // Entity resolution shares the edit and its resolved authorization/configuration.
    async fn curation_edit_embedding(
        &self,
        bank: &str,
        schema: &Schema<'_>,
        prior: &CurationSnapshot,
        patch: &MemoryPatch,
        unit: &CurationValues<'_>,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<(Option<EntityPlan>, Vector)> {
        if let Some(names) = &patch.entities {
            let labels = LabelRules::compile(config.entity_labels.as_ref());
            let mut seen = HashSet::new();
            let mentions = names
                .iter()
                .filter_map(|name| {
                    let text = clean(name.trim().to_owned());
                    (!text.is_empty() && seen.insert(text.to_lowercase())).then(|| Mention {
                        label: labels.is_label(&text),
                        text,
                        resolve: patch.resolve_entities,
                    })
                })
                .collect::<Vec<_>>();
            let plan = EntityPlan::read(
                &self.store,
                schema,
                bank,
                &[(&mentions, unit.occurred_start.or(unit.mentioned_at))],
                config,
                &self.cpu_slots,
            )
            .await?;
            let exact: std::collections::HashMap<_, _> = self
                .store
                .retain_exact_names(schema, bank, plan.names())
                .await?
                .into_iter()
                .collect();
            let names = plan
                .names()
                .iter()
                .map(|name| exact.get(name).unwrap_or(name).as_str());
            let vector = self.curation_embedding(unit, names, config, ctx).await?;
            Ok((Some(plan), vector))
        } else {
            let vector = self
                .curation_embedding(
                    unit,
                    prior.entities.iter().map(|(_, name)| name.as_str()),
                    config,
                    ctx,
                )
                .await?;
            Ok((None, vector))
        }
    }

    async fn curation_embedding<'a>(
        &self,
        unit: &CurationValues<'_>,
        names: impl IntoIterator<Item = &'a str>,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<Vector> {
        let dates = FactDates {
            at: unit.event_date,
            start: unit.occurred_start,
            end: unit.occurred_end,
            mentioned: unit.mentioned_at,
        };
        let zone = TimeZone::get(&config.default_timezone)
            .map_err(|_| Error::BadRequest("Invalid timezone".into()))?;
        let text = augment_text(&unit.text, names, &dates, &zone);
        let embedding = self
            .checked_document_embeddings(vec![text], ctx)
            .await?
            .pop()
            .ok_or_else(|| Error::Upstream("Invalid curation embedding".into()))?;
        Ok(Vector::from(embedding))
    }

    async fn curation_temporal_links(
        &self,
        bank: &str,
        schema: &Schema<'_>,
        unit: &CurationValues<'_>,
        vector: &Vector,
    ) -> Result<Vec<NewLink>> {
        let id = unit.id;
        let neighbors = self
            .store
            .retain_temporal_neighbors(
                schema,
                bank,
                &[RetainProbe {
                    embedding: vector,
                    at: unit
                        .occurred_start
                        .or(unit.mentioned_at)
                        .or(unit.event_date),
                    fact_type: unit.fact_type,
                }],
                &[id],
            )
            .await?;
        Ok(neighbors
            .into_iter()
            .flat_map(|neighbor| {
                [(id, neighbor.other), (neighbor.other, id)].map(|(from_unit_id, to_unit_id)| {
                    NewLink {
                        from_unit_id,
                        to_unit_id,
                        link_type: LinkType::Temporal,
                        entity_id: None,
                        weight: neighbor.weight,
                    }
                })
            })
            .collect())
    }

    async fn commit_curation(
        &self,
        bank: &str,
        prior: &CurationSnapshot,
        ctx: &RequestContext,
        write: CurationWrite<'_>,
        auto_consolidate: bool,
    ) -> Result<()> {
        let schema = self.schema(ctx)?;
        let id = prior.unit.id;
        self.store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                PgStore::require_curation_snapshot_in(tx, &schema, bank, prior, ctx).await?;
                let mut removed = Vec::new();
                let (event, temporal) = match write {
                    CurationWrite::Unchanged => (None, Vec::new()),
                    CurationWrite::Reason(reason) => {
                        PgStore::set_curation_reason_in(tx, &schema, bank, id, reason).await?;
                        (None, Vec::new())
                    }
                    CurationWrite::Invalidate(reason) => {
                        removed =
                            PgStore::invalidate_curated_unit_in(tx, &schema, bank, id, reason)
                                .await?;
                        (Some("fact_invalidated"), Vec::new())
                    }
                    CurationWrite::Restore { vector, temporal } => {
                        self.store
                            .restore_curated_unit_in(
                                tx,
                                &schema,
                                bank,
                                id,
                                prior.unit.fact_type,
                                &vector,
                            )
                            .await?;
                        (Some("fact_restored"), temporal)
                    }
                    CurationWrite::Edit(edit) => {
                        removed = PgStore::prepare_curation_edit_in(
                            tx,
                            &schema,
                            bank,
                            id,
                            matches!(edit.after, EditAfter::Active(_)),
                        )
                        .await?;
                        let ids = if let Some(plan) = edit.entities {
                            Some(
                                plan.apply(&self.store, tx, &schema, bank)
                                    .await?
                                    .into_iter()
                                    .next()
                                    .unwrap_or_default(),
                            )
                        } else {
                            None
                        };
                        self.store
                            .apply_curation_values_in(
                                tx,
                                &schema,
                                bank,
                                &edit.unit,
                                &edit.vector,
                                ids.as_deref(),
                            )
                            .await?;
                        match edit.after {
                            EditAfter::Active(temporal) => (Some("fact_edited"), temporal),
                            EditAfter::Invalidate(reason) => {
                                PgStore::invalidate_edited_curated_unit_in(
                                    tx, &schema, bank, id, reason,
                                )
                                .await?;
                                (Some("fact_invalidated"), Vec::new())
                            }
                        }
                    }
                };
                PgStore::insert_retain_links_in(tx, &schema, bank, &temporal).await?;
                if auto_consolidate && let Some(kind) = event {
                    let op = PgStore::enqueue_consolidation_in(
                        tx,
                        &schema,
                        bank,
                        &ConsolidationTask::default(),
                    )
                    .await?;
                    if let Some(document) = &prior.unit.document_id {
                        let mut event = hs_store::DocumentEvent::fact(document, kind, id);
                        event.observations_removed = hs_store::ObservationIdSample::of(removed);
                        PgStore::append_document_event_in(tx, &schema, bank, op, &event).await?;
                    }
                }
                Ok(())
            })
            .await
    }
}
