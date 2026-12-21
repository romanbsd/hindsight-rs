//! Scoped mental model, page tree and directive operations.
use std::collections::{HashMap, HashSet};

use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    time::utc_now,
    types::{Directive, JsonObject, MentalModel, OperationId, TagGroup, TagResolution, TagsMatch},
};
use hs_store::{
    BankDefaults, KnowledgePage, KnowledgePageKind, MentalModelHistory, ModelMutation, ModelPlan,
    Page, Paged, PgStore, ReflectPage, ReflectPageQuery, ScopedPageNode, tags::TagFilter,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::MemoryEngine;

const WRITE_REPLANS: usize = 3;

/// Inputs for a pinned model or the model behind a knowledge page.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct CreateMentalModel {
    pub id: Option<String>,
    pub name: String,
    pub source_query: String,
    pub content: String,
    pub tags: Vec<String>,
    pub max_tokens: Option<i32>,
    pub trigger: Option<JsonObject>,
}

/// Change only the supplied fields. Trigger objects patch the existing settings.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct MentalModelPatch {
    pub name: Option<String>,
    pub source_query: Option<String>,
    pub content: Option<String>,
    pub tags: Option<Vec<String>>,
    pub max_tokens: Option<i32>,
    pub trigger: Option<JsonObject>,
}

impl MentalModelPatch {
    fn is_empty(&self) -> bool {
        self.name.is_none()
            && self.source_query.is_none()
            && self.content.is_none()
            && self.tags.is_none()
            && self.max_tokens.is_none()
            && self.trigger.is_none()
    }
}

/// A persisted model and the durable initial refresh operation.
#[derive(Debug, Serialize)]
pub struct CreatedMentalModel {
    pub model: MentalModel,
    pub operation_id: OperationId,
}

/// Folder creation inputs.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct CreateFolder {
    pub name: String,
    pub parent_id: Option<String>,
    pub managed: bool,
}

/// A page and its backing model are created in the same transaction.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct CreatePage {
    pub model: CreateMentalModel,
    pub parent_id: Option<String>,
    pub managed: bool,
}

/// Page creation result.
#[derive(Debug, Serialize)]
pub struct CreatedPage {
    pub node: KnowledgePage,
    pub model: MentalModel,
    pub operation_id: OperationId,
}

/// The explicit destination of a page move. The root is distinct from keeping
/// the existing parent.
#[derive(Clone, Debug, Default)]
pub enum PageParent {
    #[default]
    Keep,
    Root,
    Folder(String),
}

/// Atomic tree and backing-model changes.
#[derive(Clone, Debug, Default)]
pub struct PageNodePatch {
    pub parent: PageParent,
    pub model: MentalModelPatch,
}

/// A page's node and backing model, read in a bank snapshot.
#[derive(Debug, Serialize)]
pub struct PageDocument {
    pub node: KnowledgePage,
    pub model: MentalModel,
}

/// A hit in the shared mental-model search.
#[derive(Debug, Serialize)]
pub struct MentalModelSearchHit {
    pub id: String,
    pub mental_model_id: String,
    pub name: String,
    pub source_query: String,
    pub snippet: String,
    pub score: f64,
    pub updated_at: jiff::Timestamp,
}

/// A new directive. Priority is signed to match the PostgreSQL column.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct CreateDirective {
    pub name: String,
    pub content: String,
    pub priority: i32,
    pub is_active: bool,
    pub tags: Vec<String>,
}

impl Default for CreateDirective {
    fn default() -> Self {
        Self {
            name: String::new(),
            content: String::new(),
            priority: 0,
            is_active: true,
            tags: Vec::new(),
        }
    }
}

/// Fields to change on a directive.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct DirectivePatch {
    pub name: Option<String>,
    pub content: Option<String>,
    pub priority: Option<i32>,
    pub is_active: Option<bool>,
    pub tags: Option<Vec<String>>,
}

fn validate_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > 192 || id.chars().any(|c| c.is_control() || c == '/') {
        return Err(Error::Validation(json!([{
            "loc": ["body", "id"], "msg": "Invalid mental model ID", "type": "value_error"
        }])));
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<()> {
    if name.chars().count() > 256 {
        return Err(Error::BadRequest(
            "Name must be at most 256 characters".into(),
        ));
    }
    Ok(())
}

fn validate_token_limit(max_tokens: i32) -> Result<()> {
    if !(256..=8192).contains(&max_tokens) {
        return Err(Error::BadRequest(
            "Model max_tokens must be between 256 and 8192".into(),
        ));
    }
    Ok(())
}

fn scoped_tags(scope: &TagFilter, tags: Option<&[String]>) -> Result<()> {
    validate_scope(scope)?;
    if !scope.matches(tags) {
        return Err(Error::Forbidden(
            "Tags are outside the caller's scope".into(),
        ));
    }
    Ok(())
}

fn scope_groups(scope: &TagFilter) -> Vec<TagGroup> {
    let mut groups = scope.groups.clone();
    if !scope.tags.is_empty() || scope.mode == TagsMatch::Exact {
        groups.push(TagGroup::Leaf {
            tags: scope.tags.clone(),
            r#match: scope.mode,
            resolve: TagResolution::Exact,
        });
    }
    groups
}

fn trigger_enabled(trigger: &JsonObject, key: &str) -> bool {
    trigger.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn trigger_cron(trigger: &JsonObject, key: &str) -> bool {
    trigger
        .get(key)
        .and_then(Value::as_str)
        .is_some_and(|cron| !cron.trim().is_empty())
}

fn merge_trigger(base: &mut JsonObject, patch: &JsonObject) -> Result<()> {
    if patch.contains_key("scope_tag_groups") {
        return Err(Error::Forbidden(
            "The stored refresh scope cannot be supplied by callers".into(),
        ));
    }
    if trigger_enabled(patch, "refresh_after_consolidation") && trigger_cron(patch, "refresh_cron")
    {
        return Err(Error::BadRequest(
            "Refresh after consolidation and refresh cron are mutually exclusive".into(),
        ));
    }
    base.extend(patch.clone());
    if trigger_cron(patch, "refresh_cron") && !patch.contains_key("refresh_after_consolidation") {
        base.remove("refresh_after_consolidation");
    }
    if trigger_enabled(patch, "refresh_after_consolidation") && !patch.contains_key("refresh_cron")
    {
        base.remove("refresh_cron");
    }
    Ok(())
}

pub(super) fn validate_scope(scope: &TagFilter) -> Result<()> {
    scope.validate()?;
    if !scope.groups.iter().all(TagGroup::is_exact) {
        return Err(Error::BadRequest(
            "Page scopes require exact tag resolution".into(),
        ));
    }
    Ok(())
}

fn validate_trigger(trigger: &JsonObject) -> Result<()> {
    let parsed = hs_core::config::validate_mental_model_trigger(trigger)?;
    for groups in [parsed.tag_groups, parsed.scope_tag_groups]
        .into_iter()
        .flatten()
    {
        validate_scope(&TagFilter {
            groups,
            ..TagFilter::default()
        })?;
    }
    Ok(())
}

fn narrow_trigger(trigger: &mut JsonObject, scope: &TagFilter) -> Result<()> {
    let forced = scope_groups(scope);
    if !forced.is_empty() {
        let mut groups: Vec<TagGroup> = trigger
            .get("scope_tag_groups")
            .filter(|value| !value.is_null())
            .map(|value| serde_json::from_value(value.clone()))
            .transpose()
            .map_err(|_| Error::BadRequest("Invalid stored refresh scope".into()))?
            .unwrap_or_default();
        for group in forced {
            if !groups.contains(&group) {
                groups.push(group);
            }
        }
        trigger.insert("scope_tag_groups".into(), json!(groups));
    }
    validate_trigger(trigger)
}

fn trigger_for_create(
    config: &HindsightConfig,
    patch: Option<&JsonObject>,
    scope: &TagFilter,
    page: bool,
) -> Result<Value> {
    let mut trigger = if page {
        json!({"mode":"delta","fact_types":["observation"],"exclude_mental_models":true,"refresh_after_consolidation":true})
    } else {
        json!({"refresh_after_consolidation":false})
    }
    .as_object().cloned().ok_or_else(|| anyhow::anyhow!("Invalid built-in trigger defaults"))?;
    if let Some(defaults) = &config.page_default_trigger {
        merge_trigger(&mut trigger, defaults)?;
    }
    if let Some(patch) = patch {
        merge_trigger(&mut trigger, patch)?;
    }
    narrow_trigger(&mut trigger, scope)?;
    Ok(Value::Object(trigger))
}

struct ModelSearchOptions<'a> {
    pages_only: bool,
    config: Option<&'a HindsightConfig>,
}

impl MemoryEngine {
    pub(super) async fn model_embedding(&self, name: &str, content: &str) -> Result<Vec<f32>> {
        let mut vectors = self
            .embedder
            .embed_documents(&[format!("{name} {content}")])
            .await?;
        if vectors.len() != 1
            || vectors[0].len() != self.embedder.dimension()
            || vectors[0].iter().any(|value| !value.is_finite())
        {
            return Err(Error::Upstream("Invalid mental model embedding".into()));
        }
        vectors
            .pop()
            .ok_or_else(|| Error::Upstream("Missing mental model embedding".into()))
    }

    async fn build_mental_model(
        &self,
        bank: &str,
        request: CreateMentalModel,
        scope: &TagFilter,
        config: &HindsightConfig,
        page: bool,
    ) -> Result<MentalModel> {
        let id = request
            .id
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| format!("mm-{}", Uuid::new_v4().simple()));
        validate_id(&id)?;
        let max_tokens = request.max_tokens.unwrap_or(if page { 4096 } else { 2048 });
        validate_name(&request.name)?;
        validate_token_limit(max_tokens)?;
        scoped_tags(scope, Some(&request.tags))?;
        let (content, structured) = super::document::canonical_document(&request.content)?;
        let trigger = trigger_for_create(config, request.trigger.as_ref(), scope, page)?;
        let embedding = self.model_embedding(&request.name, &content).await?;
        let now = utc_now();
        Ok(MentalModel {
            id,
            bank_id: bank.into(),
            name: request.name,
            source_query: request.source_query,
            content,
            embedding: Some(embedding),
            tags: Some(request.tags),
            last_refreshed_at: now,
            created_at: now,
            search_vector: None,
            reflect_response: None,
            max_tokens,
            trigger,
            last_refreshed_source_query: None,
            structured_content: Some(structured),
            subtype: "pinned".into(),
            description: " ".into(),
            entity_id: None,
            observations: None,
            links: None,
            last_updated: None,
            last_memory_seen_at: None,
            last_refresh_failed_at: None,
            last_full_refreshed_at: None,
        })
    }

    async fn plan_model_patch(
        &self,
        current: &ModelPlan,
        patch: &MentalModelPatch,
        scope: &TagFilter,
        clear: bool,
    ) -> Result<ModelMutation> {
        let mut mutation = ModelMutation::default();
        if let Some(name) = &patch.name {
            validate_name(name)?;
            if name != &current.name {
                mutation.name = Some(name.clone());
            }
        }
        if let Some(query) = &patch.source_query
            && query != &current.source_query
        {
            if current.last_refreshed_source_query.is_none() && !current.content.trim().is_empty() {
                mutation.last_refreshed_source_query = Some(Some(current.source_query.clone()));
            }
            mutation.source_query = Some(query.clone());
        }
        if let Some(max_tokens) = patch.max_tokens {
            validate_token_limit(max_tokens)?;
            if max_tokens != current.max_tokens {
                mutation.max_tokens = Some(max_tokens);
            }
        }
        if let Some(tags) = &patch.tags {
            scoped_tags(scope, Some(tags))?;
            if current.tags.as_ref() != Some(tags) {
                mutation.tags = Some(Some(tags.clone()));
            }
        }
        if patch.trigger.is_some()
            || !scope.tags.is_empty()
            || !scope.groups.is_empty()
            || scope.mode == TagsMatch::Exact
        {
            let mut trigger = current.trigger.as_object().cloned().unwrap_or_default();
            if let Some(patch) = &patch.trigger {
                merge_trigger(&mut trigger, patch)?;
            }
            narrow_trigger(&mut trigger, scope)?;
            let trigger = Value::Object(trigger);
            if trigger != current.trigger {
                mutation.trigger = Some(trigger);
            }
        }
        if let Some(content) = &patch.content {
            let (markdown, structured) = super::document::canonical_document(content)?;
            if markdown != current.content {
                mutation.content = Some(markdown);
            }
            if current.structured_content.as_ref() != Some(&structured) {
                mutation.structured_content = Some(Some(structured));
            }
            mutation.last_refreshed_at = Some(utc_now());
            mutation.last_refresh_failed_at = Some(None);
        }
        if clear {
            mutation.content = Some(String::new());
            mutation.structured_content = Some(None);
            mutation.last_refreshed_source_query = Some(None);
            mutation.last_refresh_failed_at = Some(None);
        }
        if clear || mutation.name.is_some() || mutation.content.is_some() {
            let name = mutation.name.as_ref().unwrap_or(&current.name);
            let content = mutation.content.as_ref().unwrap_or(&current.content);
            mutation.embedding = Some(Some(self.model_embedding(name, content).await?));
        }
        Ok(mutation)
    }

    /// Create a pinned mental model and its initial refresh atomically.
    ///
    /// # Errors
    /// Rejects invalid inputs, duplicate IDs and out-of-scope tags. Propagates storage and model errors.
    pub async fn create_mental_model(
        &self,
        bank: &str,
        request: CreateMentalModel,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<CreatedMentalModel> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.validate_model_refresh(bank, None, &ctx).await?;
        crate::ext::check_write_tags(&ctx, &request.tags)?;
        let schema = self.schema(&ctx)?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        let (trace, deferred) = self.creation_trace(bank, "create_mental_model", &ctx).await;
        let model = trace
            .scope(Box::pin(
                self.build_mental_model(bank, request, scope, &config, false),
            ))
            .await?;
        let (created, identity, new_bank) = self
            .store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let (row, new_bank) = self
                    .store
                    .ensure_bank_for_context_in(tx, &schema, bank, &BankDefaults::default(), &ctx)
                    .await?;
                let model = PgStore::insert_mental_model_in(tx, &schema, &model).await?;
                let operation_id = PgStore::enqueue_authorized_mental_model_refresh_in(
                    tx, &schema, bank, &model.id, None, &ctx,
                )
                .await?;
                Ok((
                    CreatedMentalModel {
                        model,
                        operation_id,
                    },
                    row.internal_id,
                    new_bank,
                ))
            })
            .await?;
        if let Some(deferred) = deferred {
            deferred.publish(identity);
        }
        self.apply_default_bank_resources(bank, new_bank.then_some(identity), &ctx)
            .await;
        Ok(created)
    }

    /// Get a visible mental model.
    ///
    /// # Errors
    /// Propagates invalid filters, cancellation and database errors.
    pub async fn get_mental_model(
        &self,
        bank: &str,
        id: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Option<MentalModel>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        let schema = self.schema(&ctx)?;
        self.validate_model_get(bank, id, &ctx).await?;
        let model = self
            .store
            .get_mental_model(&schema, bank, id)
            .await?
            .filter(|model| scope.matches(model.tags.as_deref()));
        if model.is_some() {
            self.complete_model_get(bank, id, &ctx).await;
        }
        Ok(model)
    }

    /// List bank models matching a scope.
    ///
    /// # Errors
    /// Propagates invalid filters, cancellation and database errors.
    pub async fn list_mental_models(
        &self,
        bank: &str,
        scope: &TagFilter,
        page: Page,
        ctx: &RequestContext,
    ) -> Result<Paged<MentalModel>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        self.store
            .list_mental_models(&self.schema(&ctx)?, bank, scope, page)
            .await
    }

    /// Read version and failure history from a visible mental model.
    ///
    /// # Errors
    /// Propagates invalid filters, cancellation and database errors.
    pub async fn mental_model_history(
        &self,
        bank: &str,
        id: &str,
        scope: &TagFilter,
        page: Page,
        ctx: &RequestContext,
    ) -> Result<Option<Paged<MentalModelHistory>>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        self.store
            .scoped_mental_model_history(&self.schema(&ctx)?, bank, id, scope, page, true)
            .await
    }

    /// Apply a partial update, preserving concurrently changed fields by replanning outside the lock.
    ///
    /// # Errors
    /// Rejects invalid patches and out-of-scope tags. Propagates storage failures and replan exhaustion.
    pub async fn update_mental_model(
        &self,
        bank: &str,
        id: &str,
        patch: &MentalModelPatch,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Option<MentalModel>> {
        self.change_mental_model(bank, id, patch, scope, ctx, false)
            .await
    }

    /// Clear the content and delta baseline and rebuild the embedding from the name.
    ///
    /// # Errors
    /// Propagates invalid scope, model and storage errors.
    pub async fn clear_mental_model(
        &self,
        bank: &str,
        id: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Option<MentalModel>> {
        self.change_mental_model(bank, id, &MentalModelPatch::default(), scope, ctx, true)
            .await
    }

    async fn change_mental_model(
        &self,
        bank: &str,
        id: &str,
        patch: &MentalModelPatch,
        scope: &TagFilter,
        ctx: &RequestContext,
        clear: bool,
    ) -> Result<Option<MentalModel>> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        validate_scope(scope)?;
        for _ in 0..WRITE_REPLANS {
            ctx.check_cancelled()?;
            let Some(current) = self
                .store
                .get_model_plan(&schema, bank, id, false)
                .await?
                .filter(|model| scope.matches(model.tags.as_deref()))
            else {
                return Ok(None);
            };
            crate::ext::check_write_tags(&ctx, current.tags.as_deref().unwrap_or_default())?;
            if let Some(tags) = &patch.tags {
                crate::ext::check_write_tags(&ctx, tags)?;
            }
            let traced = ctx.derive(|ctx| {
                ctx.trace_bank_identity = Some((bank.to_owned(), current.bank_identity));
            });
            let model = self
                .model_scope(
                    bank,
                    "update_mental_model",
                    &traced,
                    Box::pin(self.plan_model_patch(&current, patch, scope, clear)),
                )
                .await?;
            let result = self
                .store
                .with_bank_commit(&schema, bank, async |tx| {
                    ctx.check_cancelled()?;
                    if !PgStore::validate_model_plan_in(tx, &schema, &current).await? {
                        return Ok(None);
                    }
                    PgStore::mutate_mental_model_in(
                        tx,
                        &schema,
                        &current,
                        model,
                        config.enable_mental_model_history && !clear && patch.content.is_some(),
                        true,
                    )
                    .await
                })
                .await;
            if !matches!(result, Err(Error::Replan)) {
                return result;
            }
        }
        Err(Error::Replan)
    }

    /// Remove a visible model and its dependent pages/history.
    ///
    /// # Errors
    /// Propagates invalid scope, cancellation and database errors.
    pub async fn delete_mental_model(
        &self,
        bank: &str,
        id: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        validate_scope(scope)?;
        self.store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let Some(tags) = PgStore::mental_model_tags_in(tx, &schema, bank, id)
                    .await?
                    .filter(|tags| scope.matches(tags.as_deref()))
                else {
                    return Ok(false);
                };
                crate::ext::check_write_tags(&ctx, tags.as_deref().unwrap_or_default())?;
                PgStore::delete_mental_model_in(tx, &schema, bank, id).await
            })
            .await
    }

    /// Search visible models using the shared semantic and lexical ranker.
    ///
    /// # Errors
    /// Propagates filter validation, provider and database errors.
    pub async fn search_mental_models(
        &self,
        bank: &str,
        query: &str,
        limit: usize,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Vec<MentalModelSearchHit>> {
        self.search_models(
            bank,
            query,
            limit,
            scope,
            ctx,
            ModelSearchOptions {
                pages_only: false,
                config: None,
            },
        )
        .await
    }

    /// Search using the effective configuration already resolved for this read.
    /// # Errors
    /// Propagates filter validation, provider and database errors.
    pub async fn search_mental_models_with_config(
        &self,
        bank: &str,
        query: &str,
        limit: usize,
        scope: &TagFilter,
        ctx: &RequestContext,
        config: &HindsightConfig,
    ) -> Result<Vec<MentalModelSearchHit>> {
        self.search_models(
            bank,
            query,
            limit,
            scope,
            ctx,
            ModelSearchOptions {
                pages_only: false,
                config: Some(config),
            },
        )
        .await
    }

    async fn search_models(
        &self,
        bank: &str,
        query: &str,
        limit: usize,
        scope: &TagFilter,
        ctx: &RequestContext,
        options: ModelSearchOptions<'_>,
    ) -> Result<Vec<MentalModelSearchHit>> {
        let ModelSearchOptions { pages_only, config } = options;
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        let query = query.trim();
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let schema = self.schema(&ctx)?;
        let resolved;
        let config = if let Some(config) = config {
            config
        } else {
            resolved = self.resolver.resolve(bank, &ctx).await?;
            &resolved
        };
        let embedding = self
            .model_scope(
                bank,
                if pages_only {
                    "search_pages"
                } else {
                    "search_mental_models"
                },
                &ctx,
                self.embedder.embed_query(query),
            )
            .await?;
        let limit = i64::try_from(limit.clamp(1, 50)).unwrap_or(50);
        let search = ReflectPageQuery {
            query,
            embedding: &embedding,
            tags: scope,
            exclude: &[],
            text_search: config.enable_text_search,
            limit,
        };
        let normalization = if config.enable_text_search {
            30.5
        } else {
            61.0
        };
        let visit = |mut results: Vec<MentalModelSearchHit>, model: ReflectPage, relevance: f64| async move {
            results.push(MentalModelSearchHit {
                id: model.id.clone(),
                mental_model_id: model.id,
                name: model.name,
                source_query: model.source_query,
                snippet: page_snippet(&model.content),
                score: relevance * normalization,
                updated_at: model.last_refreshed_at,
            });
            Ok(results)
        };
        self.store
            .fold_search_model_hits(&schema, bank, &search, pages_only, Vec::new(), visit)
            .await
    }
}

pub(crate) fn page_snippet(content: &str) -> String {
    let end = content
        .char_indices()
        .nth(280)
        .map_or(content.len(), |(index, _)| index);
    let snippet = content[..end].trim();
    if snippet.is_empty() {
        "No content yet.".into()
    } else {
        snippet.into()
    }
}

fn mark_ancestors<'a>(
    mut id: &'a str,
    nodes: &HashMap<&'a str, &'a ScopedPageNode>,
    marked: &mut HashSet<&'a str>,
) {
    while let Some(entry) = nodes.get(id) {
        if !marked.insert(id) {
            break;
        }
        let Some(parent) = entry.node.parent_id.as_deref() else {
            break;
        };
        id = parent;
    }
}

// Per-snapshot borrowed index shared by visibility checks, parent checks and
// all subtree checks, both during planning and under the bank commit lock.
struct PageTreeIndex<'a> {
    by_id: HashMap<&'a str, &'a ScopedPageNode>,
    nodes: &'a [ScopedPageNode],
    children: std::cell::OnceCell<HashMap<&'a str, Vec<&'a ScopedPageNode>>>,
    visible: HashSet<&'a str>,
    scope: &'a TagFilter,
}
impl<'a> PageTreeIndex<'a> {
    fn new(nodes: &'a [ScopedPageNode], scope: &'a TagFilter) -> Self {
        let by_id: HashMap<_, _> = nodes
            .iter()
            .map(|row| (row.node.id.as_str(), row))
            .collect();
        let mut holds_pages = HashSet::new();
        let mut visible = HashSet::new();
        for entry in nodes {
            if entry.node.kind == KnowledgePageKind::Page {
                mark_ancestors(&entry.node.id, &by_id, &mut holds_pages);
                if scope.matches(entry.tags.as_deref()) {
                    mark_ancestors(&entry.node.id, &by_id, &mut visible);
                }
            }
        }
        for entry in nodes {
            if !holds_pages.contains(entry.node.id.as_str()) {
                mark_ancestors(&entry.node.id, &by_id, &mut visible);
            }
        }
        Self {
            by_id,
            nodes,
            children: std::cell::OnceCell::new(),
            visible,
            scope,
        }
    }
    fn filtered_ids(&self, filter: &TagFilter) -> HashSet<&'a str> {
        let mut included = HashSet::new();
        for entry in self.by_id.values().filter(|entry| {
            entry.node.kind == KnowledgePageKind::Page && filter.matches(entry.tags.as_deref())
        }) {
            mark_ancestors(&entry.node.id, &self.by_id, &mut included);
        }
        included
    }
    fn visible_node(&self, id: &str) -> Option<&'a ScopedPageNode> {
        self.by_id
            .get(id)
            .copied()
            .filter(|_| self.visible.contains(id))
    }
    fn validate_parent(&self, parent_id: Option<&str>) -> Result<()> {
        if let Some(id) = parent_id {
            let parent = self
                .visible_node(id)
                .ok_or_else(|| Error::NotFound("Page parent not found".into()))?;
            if parent.node.kind != KnowledgePageKind::Folder {
                return Err(Error::BadRequest("Page parent must be a folder".into()));
            }
        }
        Ok(())
    }
    fn writable_subtree(&self, root: &str) -> Result<Vec<&'a ScopedPageNode>> {
        let root = self
            .visible_node(root)
            .ok_or_else(|| Error::NotFound("Page node not found".into()))?;
        let children = self.children.get_or_init(|| {
            let mut children: HashMap<&str, Vec<&ScopedPageNode>> = HashMap::new();
            for node in self.nodes {
                if let Some(parent) = node.node.parent_id.as_deref() {
                    children.entry(parent).or_default().push(node);
                }
            }
            children
        });
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        let mut subtree = Vec::new();
        while let Some(node) = stack.pop() {
            if !seen.insert(node.node.id.as_str()) {
                continue;
            }
            if node.node.kind == KnowledgePageKind::Page
                && !self.scope.matches(node.tags.as_deref())
            {
                return Err(Error::Forbidden(
                    "Page subtree contains models outside the caller's scope".into(),
                ));
            }
            if let Some(descendants) = children.get(node.node.id.as_str()) {
                stack.extend(descendants);
            }
            subtree.push(node);
        }
        Ok(subtree)
    }
    fn authorize_move(&self, node: &KnowledgePage, parent: &PageParent) -> Result<()> {
        if !matches!(parent, PageParent::Keep) {
            self.validate_parent(node.parent_id.as_deref())?;
            if let Some(parent) = node.parent_id.as_deref() {
                self.writable_subtree(parent)?;
            }
        }
        Ok(())
    }
}

fn new_node(
    bank: &str,
    name: String,
    parent_id: Option<String>,
    managed: bool,
    mental_model_id: Option<String>,
) -> KnowledgePage {
    let (kind, prefix) = if mental_model_id.is_some() {
        (KnowledgePageKind::Page, "kp")
    } else {
        (KnowledgePageKind::Folder, "kf")
    };
    let now = utc_now();
    KnowledgePage {
        id: format!("{prefix}-{}", Uuid::new_v4().simple()),
        bank_id: bank.into(),
        parent_id,
        kind,
        name,
        mental_model_id,
        sort_order: 0,
        managed,
        created_at: now,
        updated_at: now,
    }
}

fn changed_parent(node: &mut KnowledgePage, parent: &PageParent) {
    match parent {
        PageParent::Keep => (),
        PageParent::Root => node.parent_id = None,
        PageParent::Folder(id) => node.parent_id = Some(id.clone()),
    }
}

pub(super) fn filter_page_tree(
    tree: Vec<ScopedPageNode>,
    scope: &TagFilter,
    filter: Option<&TagFilter>,
) -> Result<Vec<ScopedPageNode>> {
    let index = PageTreeIndex::new(&tree, scope);
    let filtered = filter
        .filter(|filter| {
            !filter.tags.is_empty() || !filter.groups.is_empty() || filter.mode == TagsMatch::Exact
        })
        .map(|filter| {
            validate_scope(filter)?;
            Ok::<_, Error>(index.filtered_ids(filter))
        })
        .transpose()?;
    let selected: Vec<_> = tree
        .iter()
        .map(|node| {
            index.visible.contains(node.node.id.as_str())
                && filtered
                    .as_ref()
                    .is_none_or(|ids| ids.contains(node.node.id.as_str()))
        })
        .collect();
    Ok(tree
        .into_iter()
        .zip(selected)
        .filter_map(|(row, selected)| selected.then_some(row))
        .collect())
}

impl MemoryEngine {
    /// List the visible tree, preserving ancestors of visible pages and empty
    /// folders. An explicit tag predicate additionally prunes unrelated folders.
    ///
    /// # Errors
    /// Propagates invalid scope, database failures and cancellation.
    pub async fn page_tree(
        &self,
        bank: &str,
        scope: &TagFilter,
        filter: Option<&TagFilter>,
        ctx: &RequestContext,
    ) -> Result<Vec<ScopedPageNode>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        let tree = self.store.page_tree(&self.schema(&ctx)?, bank).await?;
        filter_page_tree(tree, scope, filter)
    }

    /// Select tree nodes and their backing model metadata from one snapshot.
    /// # Errors
    /// Propagates invalid scope, cancellation and database errors.
    pub async fn page_tree_details(
        &self,
        bank: &str,
        scope: &TagFilter,
        filter: Option<&TagFilter>,
        with_staleness: bool,
        ctx: &RequestContext,
    ) -> Result<(Vec<ScopedPageNode>, Vec<hs_store::ModelRead>)> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        self.store
            .page_tree_details(&self.schema(&ctx)?, bank, scope, with_staleness, |tree| {
                filter_page_tree(tree, scope, filter)
            })
            .await
    }

    /// Create a folder in a visible parent (or at the root).
    ///
    /// # Errors
    /// Rejects invalid names or parents. Propagates scope and storage errors.
    pub async fn create_page_folder(
        &self,
        bank: &str,
        request: CreateFolder,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<KnowledgePage> {
        validate_scope(scope)?;
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        let node = new_node(bank, request.name, request.parent_id, request.managed, None);
        let (node, bank_receipt) = self
            .store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let (row, created) = self
                    .store
                    .ensure_bank_in(tx, &schema, bank, &BankDefaults::default())
                    .await?;
                if let Some(parent) = node.parent_id.as_deref() {
                    let tree = PgStore::page_subtrees_in(tx, &schema, bank, &[parent]).await?;
                    PageTreeIndex::new(&tree, scope).validate_parent(Some(parent))?;
                }
                Ok((
                    PgStore::upsert_page_in(tx, &schema, &node).await?,
                    created.then_some(row.internal_id),
                ))
            })
            .await?;
        self.apply_default_bank_resources(bank, bank_receipt, &ctx)
            .await;
        Ok(node)
    }

    /// Atomically create a page, its backing model, and its initial refresh job.
    ///
    /// # Errors
    /// Rejects invalid fields, duplicate pages or models and out-of-scope tags.
    /// Propagates model and storage errors.
    pub async fn create_page(
        &self,
        bank: &str,
        request: CreatePage,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<CreatedPage> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        self.validate_model_refresh(bank, None, &ctx).await?;
        crate::ext::check_write_tags(&ctx, &request.model.tags)?;
        let schema = self.schema(&ctx)?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        let (trace, deferred) = self.creation_trace(bank, "create_page", &ctx).await;
        let model = trace
            .scope(Box::pin(self.build_mental_model(
                bank,
                request.model,
                scope,
                &config,
                true,
            )))
            .await?;
        let node = new_node(
            bank,
            model.name.clone(),
            request.parent_id,
            request.managed,
            Some(model.id.clone()),
        );
        let (created, identity, new_bank) = self
            .store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let (row, new_bank) = self
                    .store
                    .ensure_bank_in(tx, &schema, bank, &BankDefaults::default())
                    .await?;
                if let Some(parent) = node.parent_id.as_deref() {
                    let tree = PgStore::page_subtrees_in(tx, &schema, bank, &[parent]).await?;
                    PageTreeIndex::new(&tree, scope).validate_parent(Some(parent))?;
                }
                let model = PgStore::insert_mental_model_in(tx, &schema, &model).await?;
                let node = PgStore::upsert_page_in(tx, &schema, &node).await?;
                let operation_id = PgStore::enqueue_authorized_mental_model_refresh_in(
                    tx, &schema, bank, &model.id, None, &ctx,
                )
                .await?;
                Ok((
                    CreatedPage {
                        node,
                        model,
                        operation_id,
                    },
                    row.internal_id,
                    new_bank,
                ))
            })
            .await?;
        if let Some(deferred) = deferred {
            deferred.publish(identity);
        }
        self.apply_default_bank_resources(bank, new_bank.then_some(identity), &ctx)
            .await;
        Ok(created)
    }

    /// Read a visible page and its backing document in one scoped statement.
    ///
    /// # Errors
    /// Propagates invalid scope and storage errors.
    pub async fn get_page(
        &self,
        bank: &str,
        id: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Option<PageDocument>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        Ok(self
            .store
            .get_page_document(&self.schema(&ctx)?, bank, id, scope)
            .await?
            .map(|(node, model)| PageDocument { node, model }))
    }

    /// Rename, move or change the model of a visible page node atomically.
    ///
    /// # Errors
    /// Rejects cyclic moves, out-of-scope descendants, invalid patches, and duplicate names.
    /// Propagates database and provider errors.
    #[allow(clippy::too_many_lines)] // Planning and locked subtree revalidation must use the same mutation context.
    pub async fn update_page_node(
        &self,
        bank: &str,
        id: &str,
        patch: &PageNodePatch,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Option<KnowledgePage>> {
        let ctx = self.context(ctx);
        validate_scope(scope)?;
        if let Some(tags) = &patch.model.tags {
            crate::ext::check_write_tags(&ctx, tags)?;
        }
        if patch.model.is_empty() && matches!(patch.parent, PageParent::Keep) {
            return Err(Error::BadRequest("No page update was supplied".into()));
        }
        let schema = self.schema(&ctx)?;
        let mut roots = vec![id];
        if let PageParent::Folder(parent) = &patch.parent {
            roots.push(parent);
        }
        // A simple folder edit never needs model or provider planning. Inspect
        // the node cheaply, then authorize the entire change once under lock.
        if patch.model.source_query.is_none()
            && patch.model.max_tokens.is_none()
            && patch.model.tags.is_none()
            && patch.model.content.is_none()
            && patch.model.trigger.is_none()
            && self
                .store
                .get_page(&schema, bank, id)
                .await?
                .is_some_and(|node| node.kind == KnowledgePageKind::Folder)
        {
            let result = self
                .store
                .with_bank_commit(&schema, bank, async |tx| {
                    ctx.check_cancelled()?;
                    let tree = PgStore::page_subtrees_in(tx, &schema, bank, &roots).await?;
                    let index = PageTreeIndex::new(&tree, scope);
                    let Some(entry) = index.visible_node(id) else {
                        return Ok(None);
                    };
                    if entry.node.kind != KnowledgePageKind::Folder {
                        return Err(Error::Replan);
                    }
                    for node in index.writable_subtree(id)? {
                        crate::ext::check_write_tags(
                            &ctx,
                            node.tags.as_deref().unwrap_or_default(),
                        )?;
                    }
                    let mut node = entry.node.clone();
                    if let Some(name) = &patch.model.name {
                        node.name.clone_from(name);
                    }
                    changed_parent(&mut node, &patch.parent);
                    index.authorize_move(&node, &patch.parent)?;
                    Ok(Some(PgStore::upsert_page_in(tx, &schema, &node).await?))
                })
                .await;
            if !matches!(result, Err(Error::Replan)) {
                return result;
            }
        }
        let config = self.resolver.resolve(bank, &ctx).await?;
        for _ in 0..WRITE_REPLANS {
            ctx.check_cancelled()?;
            let tree = self.store.page_subtrees(&schema, bank, &roots).await?;
            let index = PageTreeIndex::new(&tree, scope);
            let Some(entry) = index.visible_node(id) else {
                return Ok(None);
            };
            for node in index.writable_subtree(id)? {
                crate::ext::check_write_tags(&ctx, node.tags.as_deref().unwrap_or_default())?;
            }
            let current_node = entry.node.clone();
            let mut node = current_node.clone();
            if let Some(name) = &patch.model.name {
                node.name.clone_from(name);
            }
            changed_parent(&mut node, &patch.parent);
            index.authorize_move(&node, &patch.parent)?;
            let model_pair = if let Some(model_id) = node.mental_model_id.as_deref() {
                let Some(current) = self
                    .store
                    .get_model_plan(&schema, bank, model_id, false)
                    .await?
                    .filter(|model| scope.matches(model.tags.as_deref()))
                else {
                    return Ok(None);
                };
                let traced = ctx.derive(|ctx| {
                    ctx.trace_bank_identity = Some((bank.to_owned(), current.bank_identity));
                });
                let revised = self
                    .model_scope(
                        bank,
                        "update_page",
                        &traced,
                        Box::pin(self.plan_model_patch(&current, &patch.model, scope, false)),
                    )
                    .await?;
                Some((current, revised))
            } else {
                if patch.model.source_query.is_some()
                    || patch.model.max_tokens.is_some()
                    || patch.model.tags.is_some()
                    || patch.model.content.is_some()
                    || patch.model.trigger.is_some()
                {
                    return Err(Error::BadRequest(
                        "Folder does not have a backing model".into(),
                    ));
                }
                None
            };
            let result = self
                .store
                .with_bank_commit(&schema, bank, async |tx| {
                    ctx.check_cancelled()?;
                    let tree = PgStore::page_subtrees_in(tx, &schema, bank, &roots).await?;
                    let index = PageTreeIndex::new(&tree, scope);
                    let Some(locked) = index.visible_node(id) else {
                        return Ok(None);
                    };
                    if locked.node != current_node {
                        return Err(Error::Replan);
                    }
                    for node in index.writable_subtree(id)? {
                        crate::ext::check_write_tags(
                            &ctx,
                            node.tags.as_deref().unwrap_or_default(),
                        )?;
                    }
                    index.authorize_move(&node, &patch.parent)?;
                    if let Some((current, updated)) = model_pair {
                        if !PgStore::validate_model_plan_in(tx, &schema, &current).await? {
                            return Ok(None);
                        }
                        let changed_query = updated.source_query.is_some();
                        PgStore::mutate_mental_model_in(
                            tx,
                            &schema,
                            &current,
                            updated,
                            config.enable_mental_model_history && patch.model.content.is_some(),
                            false,
                        )
                        .await?;
                        if changed_query {
                            PgStore::enqueue_authorized_mental_model_refresh_in(
                                tx,
                                &schema,
                                bank,
                                &current.id,
                                None,
                                &ctx,
                            )
                            .await?;
                        }
                    }
                    Ok(Some(PgStore::upsert_page_in(tx, &schema, &node).await?))
                })
                .await;
            if !matches!(result, Err(Error::Replan)) {
                return result;
            }
        }
        Err(Error::Replan)
    }

    /// Delete an entire visible and writable subtree, including its backing models.
    ///
    /// # Errors
    /// Rejects subtrees with out-of-scope models and propagates database errors.
    pub async fn delete_page_node(
        &self,
        bank: &str,
        id: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        validate_scope(scope)?;
        self.store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let tree = PgStore::page_subtrees_in(tx, &schema, bank, &[id]).await?;
                let index = PageTreeIndex::new(&tree, scope);
                if index.visible_node(id).is_none() {
                    return Ok(false);
                }
                let subtree = index.writable_subtree(id)?;
                for node in &subtree {
                    crate::ext::check_write_tags(&ctx, node.tags.as_deref().unwrap_or_default())?;
                }
                let models: Vec<_> = subtree
                    .iter()
                    .filter_map(|node| node.node.mental_model_id.clone())
                    .collect();
                PgStore::delete_page_models_in(tx, &schema, bank, &models).await?;
                PgStore::delete_page_in(tx, &schema, bank, id).await?;
                Ok(true)
            })
            .await
    }

    /// Search only documents that are part of the knowledge page tree.
    ///
    /// # Errors
    /// Propagates invalid filters, embedding provider failures and storage errors.
    pub async fn search_pages(
        &self,
        bank: &str,
        query: &str,
        limit: usize,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Vec<MentalModelSearchHit>> {
        self.search_pages_using(bank, query, limit, scope, ctx, None)
            .await
    }

    /// Search pages using the effective configuration already resolved for this read.
    /// # Errors
    /// Propagates invalid filters, embedding provider failures and storage errors.
    pub async fn search_pages_with_config(
        &self,
        bank: &str,
        query: &str,
        limit: usize,
        scope: &TagFilter,
        ctx: &RequestContext,
        config: &HindsightConfig,
    ) -> Result<Vec<MentalModelSearchHit>> {
        self.search_pages_using(bank, query, limit, scope, ctx, Some(config))
            .await
    }

    async fn search_pages_using(
        &self,
        bank: &str,
        query: &str,
        limit: usize,
        scope: &TagFilter,
        ctx: &RequestContext,
        config: Option<&HindsightConfig>,
    ) -> Result<Vec<MentalModelSearchHit>> {
        let hits = self
            .search_models(
                bank,
                query,
                limit,
                scope,
                ctx,
                ModelSearchOptions {
                    pages_only: true,
                    config,
                },
            )
            .await?;
        if hits.is_empty() {
            return Ok(hits);
        }
        ctx.check_cancelled()?;
        let ids = hits
            .iter()
            .map(|hit| hit.mental_model_id.as_str())
            .collect::<Vec<_>>();
        let schema = self.schema(ctx)?;
        let mut page_by_model = match self
            .store
            .page_search_mapping(&schema, bank, &ids, scope)
            .await?
        {
            Some(mapping) => mapping,
            None => self
                .page_tree(bank, scope, None, ctx)
                .await?
                .into_iter()
                .filter_map(|row| {
                    let node = row.node;
                    node.mental_model_id
                        .map(|model| (model, (node.id, node.name)))
                })
                .collect(),
        };
        // Ranked model IDs are unique, so each mapped page can be moved directly.
        Ok(hits
            .into_iter()
            .filter_map(|mut hit| {
                let (id, name) = page_by_model.remove(&hit.mental_model_id)?;
                hit.id = id;
                hit.name = name;
                Some(hit)
            })
            .collect())
    }

    /// Create a directive under the current scope.
    ///
    /// # Errors
    /// Rejects invalid names or unauthorized tags and propagates database errors.
    pub async fn create_directive(
        &self,
        bank: &str,
        request: CreateDirective,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Directive> {
        validate_name(&request.name)?;
        scoped_tags(scope, Some(&request.tags))?;
        crate::ext::check_write_tags(ctx, &request.tags)?;
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        let now = utc_now();
        let directive = Directive {
            id: Uuid::new_v4(),
            bank_id: bank.into(),
            name: request.name,
            content: request.content,
            priority: request.priority,
            is_active: request.is_active,
            tags: Some(request.tags),
            created_at: now,
            updated_at: now,
        };
        let (directive, bank_receipt) = self
            .store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let (row, created) = self
                    .store
                    .ensure_bank_for_context_in(tx, &schema, bank, &BankDefaults::default(), &ctx)
                    .await?;
                if ctx.template_bank_identity.is_some()
                    && let Some(existing) =
                        PgStore::directive_by_name_in(tx, &schema, bank, &directive.name).await?
                {
                    return Ok((existing, None));
                }
                Ok((
                    PgStore::upsert_directive_in(tx, &schema, &directive).await?,
                    created.then_some(row.internal_id),
                ))
            })
            .await?;
        self.apply_default_bank_resources(bank, bank_receipt, &ctx)
            .await;
        Ok(directive)
    }

    /// List visible directives, including bank-wide untagged directives.
    ///
    /// # Errors
    /// Propagates invalid scope and database errors.
    pub async fn list_directives(
        &self,
        bank: &str,
        active_only: bool,
        scope: &TagFilter,
        page: Page,
        ctx: &RequestContext,
    ) -> Result<Paged<Directive>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        self.store
            .list_directives_scoped(&self.schema(&ctx)?, bank, active_only, scope, page, true)
            .await
    }

    /// Read a directive if visible, including untagged directives.
    ///
    /// # Errors
    /// Propagates invalid scope, storage and cancellation errors.
    pub async fn get_directive(
        &self,
        bank: &str,
        id: Uuid,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Option<Directive>> {
        let ctx = self.context(ctx);
        ctx.check_cancelled()?;
        validate_scope(scope)?;
        Ok(self
            .store
            .get_directive(&self.schema(&ctx)?, bank, id)
            .await?
            .filter(|directive| directive_visible(directive, scope)))
    }

    /// Patch a visible and writable directive within the bank transaction.
    ///
    /// # Errors
    /// Rejects invalid names and unauthorized writes. Propagates database errors.
    pub async fn update_directive(
        &self,
        bank: &str,
        id: Uuid,
        patch: DirectivePatch,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Option<Directive>> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        validate_scope(scope)?;
        self.store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let Some(mut directive) = PgStore::get_directive_in(tx, &schema, bank, id, true)
                    .await?
                    .filter(|directive| directive_visible(directive, scope))
                else {
                    return Ok(None);
                };
                scoped_tags(scope, directive.tags.as_deref())?;
                crate::ext::check_write_tags(&ctx, directive.tags.as_deref().unwrap_or_default())?;
                if let Some(name) = patch.name {
                    validate_name(&name)?;
                    directive.name = name;
                }
                if let Some(content) = patch.content {
                    directive.content = content;
                }
                if let Some(priority) = patch.priority {
                    directive.priority = priority;
                }
                if let Some(active) = patch.is_active {
                    directive.is_active = active;
                }
                if let Some(tags) = patch.tags {
                    scoped_tags(scope, Some(&tags))?;
                    crate::ext::check_write_tags(&ctx, &tags)?;
                    directive.tags = Some(tags);
                }
                Ok(Some(
                    PgStore::upsert_directive_in(tx, &schema, &directive).await?,
                ))
            })
            .await
    }

    /// Remove a visible and writable directive.
    ///
    /// # Errors
    /// Rejects unauthorized writes and propagates database errors.
    pub async fn delete_directive(
        &self,
        bank: &str,
        id: Uuid,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<bool> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        validate_scope(scope)?;
        self.store
            .with_bank_commit(&schema, bank, async |tx| {
                ctx.check_cancelled()?;
                let Some(directive) = PgStore::get_directive_in(tx, &schema, bank, id, true)
                    .await?
                    .filter(|directive| directive_visible(directive, scope))
                else {
                    return Ok(false);
                };
                scoped_tags(scope, directive.tags.as_deref())?;
                crate::ext::check_write_tags(&ctx, directive.tags.as_deref().unwrap_or_default())?;
                PgStore::delete_directive_in(tx, &schema, bank, id).await
            })
            .await
    }
}

fn directive_visible(directive: &Directive, scope: &TagFilter) -> bool {
    directive.tags.as_ref().is_none_or(Vec::is_empty) || scope.matches(directive.tags.as_deref())
}

#[cfg(test)]
mod tests {
    use super::page_snippet;

    #[test]
    fn snippets_cut_unicode_at_character_boundaries_and_explain_empty_pages() {
        assert_eq!(page_snippet(&"é".repeat(300)), "é".repeat(280));
        assert_eq!(page_snippet("  "), "No content yet.");
    }
}
