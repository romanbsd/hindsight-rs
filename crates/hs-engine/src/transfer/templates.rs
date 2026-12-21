//! Bank templates carry configuration and definitions, applied through native resource APIs (D-106).
use crate::{
    MemoryEngine,
    mental_models::{CreateDirective, CreateMentalModel, DirectivePatch, MentalModelPatch},
};
pub use hs_core::config::bank_template::BankTemplateManifest;
use hs_core::{
    Error, RequestContext, Result,
    config::bank_template::{
        TemplateDirective, TemplateModel, normalized_trigger, template_config, validate_manifest,
    },
};
use hs_store::{BankDefaults, tags::TagFilter};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use uuid::Uuid;

#[derive(Clone, Debug, Default, Serialize)]
pub struct TemplateImportResult {
    pub bank_id: String,
    pub config_applied: bool,
    pub mental_models_created: Vec<String>,
    pub mental_models_updated: Vec<String>,
    pub directives_created: Vec<String>,
    pub directives_updated: Vec<String>,
    pub operation_ids: Vec<Uuid>,
    pub dry_run: bool,
}
fn parsed<T: serde::de::DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value)
        .map_err(|error| Error::BadRequest(format!("Template validation failed: {error}")))
}
fn tags_equal(left: &[String], right: &[String]) -> bool {
    left.is_empty() || left.iter().collect::<BTreeSet<_>>() == right.iter().collect::<BTreeSet<_>>()
}
impl MemoryEngine {
    /// Apply trusted resource definitions after an exact newly-created bank receipt.
    /// The configuration is installed by the store in the provisioning transaction.
    /// Errors are logged because a server template must not invalidate a committed user write.
    pub async fn apply_default_bank_resources(
        &self,
        bank: &str,
        created: Option<Uuid>,
        ctx: &RequestContext,
    ) {
        let Some(identity) = created else {
            return;
        };
        let Some(template) = self.store.default_bank_template() else {
            return;
        };
        if template.mental_models.as_ref().is_none_or(Vec::is_empty)
            && template.directives.as_ref().is_none_or(Vec::is_empty)
        {
            return;
        }
        let trusted = ctx.derive(|derived| {
            derived.internal = true;
            derived.tag_scope = std::sync::Arc::default();
            derived.write_tag_scope = None;
            derived.resolved_access = None;
            derived.operation_id = None;
            derived.worker_claim = None;
            derived.template_bank_identity = Some((bank.to_owned(), identity));
        });
        // Resource creation also traverses the provisioning hook; the existing-bank
        // receipt makes that nested hook a no-op. Boxing breaks the async call cycle.
        if let Err(error) =
            Box::pin(self.apply_default_template_definitions(bank, identity, template, &trusted))
                .await
        {
            tracing::warn!(%bank,%error,"Could not apply default bank template resources");
        }
    }

    async fn apply_default_template_definitions(
        &self,
        bank: &str,
        identity: Uuid,
        template: &BankTemplateManifest,
        ctx: &RequestContext,
    ) -> Result<()> {
        let schema = self.schema(ctx)?;
        if self.store.get_bank_identity(&schema, bank).await? != Some(identity) {
            return Err(Error::NotFound(
                "Bank was deleted or recreated during template application".into(),
            ));
        }
        let rows = self.store.transfer_template_rows(&schema, bank).await?;
        let existing_ids: BTreeSet<_> = rows
            .mental_models
            .iter()
            .filter_map(|row| row["id"].as_str())
            .collect();
        let existing_names: BTreeSet<_> = rows
            .directives
            .iter()
            .filter_map(|row| row["name"].as_str())
            .collect();
        // Preserve definitions explicitly supplied by the caller of the first write.
        let models = template
            .mental_models
            .iter()
            .flatten()
            .filter(|model| !existing_ids.contains(model.id.as_str()))
            .cloned()
            .collect();
        let directives = template
            .directives
            .iter()
            .flatten()
            .filter(|directive| !existing_names.contains(directive.name.as_str()))
            .cloned()
            .collect();
        let mut result = TemplateImportResult::default();
        self.apply_template_models(bank, models, &HashMap::new(), ctx, &mut result)
            .await?;
        self.apply_template_directives(bank, directives, &HashMap::new(), ctx, &mut result)
            .await?;
        Ok(())
    }

    /// Export only explicitly stored, portable configuration and standalone model/directive definitions.
    /// # Errors
    /// Returns authorization, model parsing or storage errors.
    pub async fn export_bank_template(
        &self,
        bank: &str,
        ctx: &RequestContext,
    ) -> Result<BankTemplateManifest> {
        let mut ctx = self.context(ctx);
        self.authorize_transfer_bank(bank, "export_bank_template", None, false, false, &mut ctx)
            .await?;
        super::require_wide(&ctx)?;
        let rows = self
            .store
            .transfer_template_rows(&self.schema(&ctx)?, bank)
            .await?;
        let config = template_config(rows.config);
        let mut models: Vec<TemplateModel> = rows
            .mental_models
            .into_iter()
            .map(parsed)
            .collect::<Result<_>>()?;
        for model in &mut models {
            model.trigger = normalized_trigger(&model.trigger);
        }
        let directives: Vec<TemplateDirective> = rows
            .directives
            .into_iter()
            .map(parsed)
            .collect::<Result<_>>()?;
        Ok(BankTemplateManifest {
            version: "1".into(),
            bank: (!config.is_empty()).then_some(config),
            mental_models: (!models.is_empty()).then_some(models),
            directives: (!directives.is_empty()).then_some(directives),
        })
    }
    /// Validate and apply an importable bank setup. Definitions are idempotent:
    /// reapplying an unchanged model does not schedule a second refresh.
    /// # Errors
    /// Propagates schema, semantic, permission and storage errors.
    pub async fn import_bank_template(
        &self,
        bank: &str,
        mut manifest: BankTemplateManifest,
        dry_run: bool,
        ctx: &RequestContext,
    ) -> Result<TemplateImportResult> {
        validate_manifest(&mut manifest)?;
        let mut ctx = self.context(ctx);
        let mut result = TemplateImportResult {
            bank_id: bank.into(),
            config_applied: manifest.bank.is_some(),
            dry_run,
            ..Default::default()
        };
        let models = manifest.mental_models.unwrap_or_default();
        let directives = manifest.directives.unwrap_or_default();
        let updates = manifest.bank.unwrap_or_default();
        if !updates.is_empty() {
            self.resolver
                .validate_updates(bank, updates.clone(), &ctx)
                .await?;
        }
        if dry_run {
            result.mental_models_created = models.into_iter().map(|model| model.id).collect();
            result.directives_created = directives
                .into_iter()
                .map(|directive| directive.name)
                .collect();
            return Ok(result);
        }
        result.config_applied = !updates.is_empty();
        let existing = self
            .store
            .get_bank_identity(&self.schema(&ctx)?, bank)
            .await?
            .is_some();
        self.authorize_transfer_bank(
            bank,
            "import_bank_template",
            None,
            true,
            !existing,
            &mut ctx,
        )
        .await?;
        super::require_wide(&ctx)?;
        let rows = if existing {
            Some(
                self.store
                    .transfer_template_rows(&self.schema(&ctx)?, bank)
                    .await?,
            )
        } else {
            None
        };
        let previous_models: HashMap<_, TemplateModel> = rows
            .as_ref()
            .into_iter()
            .flat_map(|rows| rows.mental_models.iter())
            .map(|row| parsed::<TemplateModel>(row.clone()).map(|model| (model.id.clone(), model)))
            .collect::<Result<_>>()?;
        let previous_directives: HashMap<String, (Uuid, TemplateDirective)> = rows
            .into_iter()
            .flat_map(|rows| rows.directives.into_iter())
            .map(|row| {
                let id = parsed::<Uuid>(row["id"].clone())?;
                let directive: TemplateDirective = parsed(row)?;
                Ok((directive.name.clone(), (id, directive)))
            })
            .collect::<Result<_>>()?;
        // Preauthorize all requested resource operations before the first bank write.
        if !updates.is_empty() {
            self.authorize_bank(bank, "update_bank_config", true, false, &mut ctx)
                .await?;
            super::require_wide(&ctx)?;
        }
        self.authorize_template_models(bank, &models, &previous_models, &mut ctx)
            .await?;
        self.authorize_template_directives(bank, &directives, &previous_directives, &mut ctx)
            .await?;
        let created = if !updates.is_empty() {
            self.resolver
                .update_with_creation(bank, updates, &ctx)
                .await?
                .1
        } else if !existing {
            let (row, new) = self
                .store
                .ensure_bank(&self.schema(&ctx)?, bank, &BankDefaults::default())
                .await?;
            new.then_some(row.internal_id)
        } else {
            None
        };
        self.apply_template_models(bank, models, &previous_models, &ctx, &mut result)
            .await?;
        self.apply_template_directives(bank, directives, &previous_directives, &ctx, &mut result)
            .await?;
        self.apply_default_bank_resources(bank, created, &ctx).await;
        Ok(result)
    }

    async fn authorize_template_models(
        &self,
        bank: &str,
        models: &[TemplateModel],
        previous_models: &HashMap<String, TemplateModel>,
        ctx: &mut RequestContext,
    ) -> Result<()> {
        for model in models {
            let operation = if previous_models.contains_key(&model.id) {
                "update_mental_model"
            } else {
                "create_mental_model"
            };
            self.authorize_bank(bank, operation, true, false, ctx)
                .await?;
            self.validate_model_refresh(bank, Some(&model.id), ctx)
                .await?;
            super::require_wide(ctx)?;
        }
        Ok(())
    }
    async fn authorize_template_directives(
        &self,
        bank: &str,
        directives: &[TemplateDirective],
        previous_directives: &HashMap<String, (Uuid, TemplateDirective)>,
        ctx: &mut RequestContext,
    ) -> Result<()> {
        for directive in directives {
            let operation = if previous_directives.contains_key(&directive.name) {
                "update_directive"
            } else {
                "create_directive"
            };
            self.authorize_bank(bank, operation, true, false, ctx)
                .await?;
            super::require_wide(ctx)?;
        }
        Ok(())
    }

    async fn apply_template_models(
        &self,
        bank: &str,
        models: Vec<TemplateModel>,
        previous_models: &HashMap<String, TemplateModel>,
        ctx: &RequestContext,
        result: &mut TemplateImportResult,
    ) -> Result<()> {
        let scope = TagFilter::default();
        for model in models {
            if let Some(current) = previous_models.get(&model.id) {
                if current.name == model.name
                    && current.source_query == model.source_query
                    && current.max_tokens == model.max_tokens
                    && tags_equal(&model.tags, &current.tags)
                    && normalized_trigger(&current.trigger) == model.trigger
                {
                    continue;
                }
                let patch = MentalModelPatch {
                    name: Some(model.name),
                    source_query: Some(model.source_query),
                    max_tokens: Some(model.max_tokens),
                    tags: (!model.tags.is_empty()).then_some(model.tags),
                    trigger: Some(model.trigger),
                    content: None,
                };
                self.update_mental_model(bank, &model.id, &patch, &scope, ctx)
                    .await?
                    .ok_or_else(|| {
                        Error::Conflict("Template mental model changed concurrently".into())
                    })?;
                let id = self
                    .submit_mental_model_refresh(bank, &model.id, None, &scope, ctx)
                    .await?;
                result.operation_ids.push(id);
                result.mental_models_updated.push(model.id);
            } else {
                let created = self
                    .create_mental_model(
                        bank,
                        CreateMentalModel {
                            id: Some(model.id.clone()),
                            name: model.name,
                            source_query: model.source_query,
                            tags: model.tags,
                            max_tokens: Some(model.max_tokens),
                            trigger: Some(model.trigger),
                            content: String::new(),
                        },
                        &scope,
                        ctx,
                    )
                    .await?;
                result.operation_ids.push(created.operation_id);
                result.mental_models_created.push(model.id);
            }
        }
        Ok(())
    }

    async fn apply_template_directives(
        &self,
        bank: &str,
        directives: Vec<TemplateDirective>,
        previous_directives: &HashMap<String, (Uuid, TemplateDirective)>,
        ctx: &RequestContext,
        result: &mut TemplateImportResult,
    ) -> Result<()> {
        let scope = TagFilter::default();
        for directive in directives {
            if let Some((id, current)) = previous_directives.get(&directive.name) {
                if current.content == directive.content
                    && current.priority == directive.priority
                    && current.is_active == directive.is_active
                    && tags_equal(&directive.tags, &current.tags)
                {
                    continue;
                }
                let patch = DirectivePatch {
                    name: Some(directive.name.clone()),
                    content: Some(directive.content),
                    priority: Some(directive.priority),
                    is_active: Some(directive.is_active),
                    tags: (!directive.tags.is_empty()).then_some(directive.tags),
                };
                self.update_directive(bank, *id, patch, &scope, ctx)
                    .await?
                    .ok_or_else(|| {
                        Error::Conflict("Template directive changed concurrently".into())
                    })?;
                result.directives_updated.push(directive.name);
            } else {
                self.create_directive(
                    bank,
                    CreateDirective {
                        name: directive.name.clone(),
                        content: directive.content,
                        priority: directive.priority,
                        is_active: directive.is_active,
                        tags: directive.tags,
                    },
                    &scope,
                    ctx,
                )
                .await?;
                result.directives_created.push(directive.name);
            }
        }
        Ok(())
    }
}
