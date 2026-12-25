use std::{
    sync::{Arc, OnceLock},
    time::Duration,
};

use async_trait::async_trait;
use moka::future::Cache;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::OnceCell;

use super::{BankValues, CONFIGURABLE_FIELDS, HindsightConfig, RetainStrategies, validation};
use crate::{
    Error, RequestContext, Result,
    types::{Bank, BankId, Disposition, JsonObject},
};

/// Compute the new overrides under the store's write transaction.
pub type BankConfigMutation<'a> = dyn FnOnce(JsonObject) -> Result<JsonObject> + Send + 'a;

/// Storage boundary for bank configuration. SQL and row provisioning belong in the store.
#[async_trait]
pub trait BankConfigStore: Send + Sync {
    /// Initial server-owned overrides available only while a bank has no row.
    fn initial_bank_overrides(&self) -> Option<&JsonObject> {
        None
    }

    /// Load the stored overrides identified by the request's schema and bank.
    /// The resolver shares this storage result across requests for that row.
    async fn load(&self, bank: &str, ctx: &RequestContext) -> Result<Option<JsonObject>>;

    /// Serialize mutations per bank and return after commit. When
    /// `create_if_missing` is true, create only if the mutation succeeds.
    /// If false, a missing bank stays missing.
    async fn mutate(
        &self,
        bank: &str,
        ctx: &RequestContext,
        create_if_missing: bool,
        mutation: Box<BankConfigMutation<'_>>,
    ) -> Result<()>;

    /// Apply a mutation and report the exact newly-created bank identity when supported.
    async fn mutate_with_creation(
        &self,
        bank: &str,
        ctx: &RequestContext,
        create_if_missing: bool,
        mutation: Box<BankConfigMutation<'_>>,
    ) -> Result<Option<uuid::Uuid>> {
        self.mutate(bank, ctx, create_if_missing, mutation).await?;
        Ok(None)
    }
}

/// Optional extension hooks for tenant defaults and bank-config permissions.
#[async_trait]
pub trait TenantConfigProvider: Send + Sync {
    async fn overrides(&self, ctx: &RequestContext) -> Result<JsonObject>;

    /// Return the fields this caller may view and modify. `None` grants all configurable fields.
    async fn allowed_fields(
        &self,
        _bank: &str,
        _ctx: &RequestContext,
    ) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
}

/// Effective and explicit bank settings, restricted to visible override fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BankConfigView {
    pub config: JsonObject,
    pub overrides: JsonObject,
}

/// The effective profile after applying configuration over legacy bank columns.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankProfile {
    pub bank_id: BankId,
    pub name: Option<String>,
    pub disposition: Disposition,
    pub mission: Option<String>,
}

impl BankProfile {
    /// Project the legacy bank fields without resolving overrides.
    #[must_use]
    pub fn from_bank(bank: &Bank) -> Self {
        Self {
            bank_id: bank.bank_id.clone(),
            name: bank.name.clone(),
            disposition: bank.disposition,
            mission: bank.mission.clone(),
        }
    }

    /// Apply a previously resolved configuration to an existing bank profile.
    #[must_use]
    pub fn from_config(bank: &Bank, config: &HindsightConfig) -> Self {
        Self::from_bank(bank).apply_config(config)
    }

    /// Overlay the already resolved configuration on a narrow profile.
    #[must_use]
    pub fn apply_config(mut self, config: &HindsightConfig) -> Self {
        let trait_value = |value: Option<i64>, fallback| {
            value
                .filter(|value| (1..=5).contains(value))
                .and_then(|value| u8::try_from(value).ok())
                .unwrap_or(fallback)
        };
        self.disposition = Disposition {
            skepticism: trait_value(config.disposition_skepticism, self.disposition.skepticism),
            literalism: trait_value(config.disposition_literalism, self.disposition.literalism),
            empathy: trait_value(config.disposition_empathy, self.disposition.empathy),
        };
        if let Some(mission) = config
            .reflect_mission
            .as_ref()
            .filter(|mission| !mission.is_empty())
        {
            self.mission = Some(mission.clone());
        }
        self
    }
}

type CacheKey = (String, BankId);
type BankCache = Cache<CacheKey, Arc<OnceCell<Option<CachedBank>>>>;

enum CachedBank {
    Resolved(Arc<HindsightConfig>),
    Overrides {
        values: Box<BankValues>,
        shared_global_projection: OnceLock<Arc<HindsightConfig>>,
    },
}

fn cache_key(bank: &str, ctx: &RequestContext) -> CacheKey {
    (
        ctx.schema.as_deref().unwrap_or("public").to_owned(),
        bank.to_owned(),
    )
}

struct BankPatch {
    stored: JsonObject,
    values: BankValues,
}

/// Validated profile configuration update, applied to the bank row under its transaction lock.
pub struct PreparedBankProfile {
    parent: Arc<HindsightConfig>,
    patch: Option<BankPatch>,
}

impl PreparedBankProfile {
    /// Resolve the returned profile from the committed row and the proposed overrides.
    /// # Errors
    /// Rejects invalid combined configuration values.
    pub fn apply(self, bank: &Bank) -> Result<(BankProfile, Option<JsonObject>)> {
        let mut stored = normalize(bank.config.clone());
        let (effective, changed) = if let Some(patch) = self.patch {
            let effective = project(self.parent, &stored, &patch.stored, patch.values, None)?;
            stored.extend(patch.stored);
            (effective, Some(stored))
        } else {
            let mut effective = self.parent;
            overlay(active_overrides(stored, None), &mut effective);
            validation::chunking(&effective)?;
            (effective, None)
        };
        Ok((BankProfile::from_config(bank, &effective), changed))
    }
}

/// Resolve global, tenant, and bank configuration in increasing priority.
pub struct ConfigResolver {
    global: Arc<HindsightConfig>,
    store: Arc<dyn BankConfigStore>,
    tenant: Option<Arc<dyn TenantConfigProvider>>,
    cache: Option<BankCache>,
}

impl ConfigResolver {
    #[must_use]
    pub fn new(
        global: Arc<HindsightConfig>,
        store: Arc<dyn BankConfigStore>,
        tenant: Option<Arc<dyn TenantConfigProvider>>,
    ) -> Self {
        // D-040: Engine reads have a five-second default TTL across instances.
        // Tenant hooks always run with the context of the current request.
        let ttl =
            Duration::try_from_secs_f64(global.bank_info_cache_ttl_seconds).unwrap_or_default();
        let capacity = u64::try_from(global.bank_info_cache_max_entries).unwrap_or_default();
        let cache = (!ttl.is_zero() && capacity > 0).then(|| {
            Cache::builder()
                .time_to_live(ttl)
                .max_capacity(capacity)
                .build()
        });
        Self {
            global,
            store,
            tenant,
            cache,
        }
    }

    /// Whether an already resolved bank configuration can be reused across
    /// scope authorization. Custom tenant providers may depend on the updated
    /// caller context and therefore must resolve again.
    #[must_use]
    pub fn can_reuse_effective_config(&self) -> bool {
        self.tenant.is_none()
    }

    /// Resolve effective engine settings with the short-lived bank cache.
    ///
    /// # Errors
    ///
    /// Propagates store errors, cancellation, or invalid resolved values.
    pub async fn resolve(&self, bank: &str, ctx: &RequestContext) -> Result<Arc<HindsightConfig>> {
        ctx.check_cancelled()?;
        let mut parent = self.parent(ctx).await;
        if let Some(cache) = &self.cache {
            // Publish the cell before starting I/O. If a write invalidates the
            // key, an earlier read can fill only its detached cell. A later
            // request replaces a negative load instead of reusing it.
            let cell = cache
                .entry(cache_key(bank, ctx))
                .or_insert_with_if(async { Arc::new(OnceCell::new()) }, |cell| {
                    matches!(cell.get(), Some(None))
                })
                .await
                .into_value();
            match cell.get_or_try_init(|| self.load_cached(bank, ctx)).await? {
                Some(CachedBank::Resolved(config)) => parent = Arc::clone(config),
                Some(CachedBank::Overrides {
                    values,
                    shared_global_projection,
                }) if !values.is_empty() => {
                    // Tenant hooks still run per caller. When they return the
                    // global settings, share the exact immutable bank projection
                    // instead of repeatedly copying all infrastructure fields.
                    if Arc::ptr_eq(&parent, &self.global) {
                        parent = shared_global_projection
                            .get_or_init(|| {
                                let mut config = Arc::clone(&self.global);
                                (**values).clone().apply(Arc::make_mut(&mut config));
                                config
                            })
                            .clone();
                    } else {
                        (**values).clone().apply(Arc::make_mut(&mut parent));
                    }
                }
                None => self.apply_initial_bank_overrides(&mut parent),
                _ => {}
            }
        } else if let Some(values) = self.load_overrides(bank, ctx, None).await? {
            overlay(values, &mut parent);
        } else {
            self.apply_initial_bank_overrides(&mut parent);
        }
        ctx.check_cancelled()?;
        validation::chunking(&parent)?;
        Ok(parent)
    }

    fn apply_initial_bank_overrides(&self, parent: &mut Arc<HindsightConfig>) {
        if let Some(initial) = self.store.initial_bank_overrides() {
            overlay(active_overrides(initial.clone(), None), parent);
        }
    }

    /// Read a fresh configuration view with infrastructure and credentials filtered out.
    ///
    /// # Errors
    ///
    /// Propagates store, permission, and config errors.
    pub async fn get_bank_config(
        &self,
        bank: &str,
        ctx: &RequestContext,
    ) -> Result<BankConfigView> {
        ctx.check_cancelled()?;
        let mut parent = self.parent(ctx).await;
        let mut overrides = JsonObject::new();
        let values = self.load_overrides(bank, ctx, Some(&mut overrides)).await?;
        let allowed = self.allowed_fields(bank, ctx).await?;
        ctx.check_cancelled()?;
        if let Some(values) = values {
            overlay(values, &mut parent);
        }
        validation::chunking(&parent)?;
        view(&parent, overrides, allowed.as_deref())
    }

    /// Validate a patch against the current configuration and normalize its keys.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadRequest`] for invalid patches, and propagates store,
    /// permission, and cancellation errors.
    pub async fn validate_updates(
        &self,
        bank: &str,
        updates: JsonObject,
        ctx: &RequestContext,
    ) -> Result<JsonObject> {
        ctx.check_cancelled()?;
        let allowed = self.allowed_fields(bank, ctx).await?;
        let patch = validated_patch(updates, allowed.as_deref())?;
        let parent = self.parent(ctx).await;
        let current = self.store.load(bank, ctx).await?.unwrap_or_else(|| {
            self.store
                .initial_bank_overrides()
                .cloned()
                .unwrap_or_default()
        });
        project(
            parent,
            &normalize(current),
            &patch.stored,
            patch.values,
            None,
        )?;
        ctx.check_cancelled()?;
        Ok(patch.stored)
    }

    /// Validate writable keys and resolve tenant defaults before acquiring the bank lock.
    /// The final configuration is validated against the locked row by `PreparedBankProfile::apply`.
    /// # Errors
    /// Propagates permission, validation and cancellation errors.
    pub async fn prepare_bank_profile(
        &self,
        bank: &str,
        updates: JsonObject,
        ctx: &RequestContext,
    ) -> Result<PreparedBankProfile> {
        ctx.check_cancelled()?;
        let patch = if updates.is_empty() {
            None
        } else {
            let allowed = self.allowed_fields(bank, ctx).await?;
            Some(validated_patch(updates, allowed.as_deref())?)
        };
        let parent = self.parent(ctx).await;
        ctx.check_cancelled()?;
        Ok(PreparedBankProfile { parent, patch })
    }

    /// Discard a bank's detached cache cell after a committed profile change.
    pub async fn invalidate_bank(&self, bank: &str, ctx: &RequestContext) {
        if let Some(cache) = &self.cache {
            cache.invalidate(&cache_key(bank, ctx)).await;
        }
    }

    /// Resolve profiles from rows already read by a bank listing, sharing tenant defaults.
    /// # Errors
    /// Propagates invalid configuration and cancellation errors.
    pub async fn profiles_from_rows<'a>(
        &self,
        banks: impl IntoIterator<Item = &'a Bank>,
        ctx: &RequestContext,
    ) -> Result<Vec<BankProfile>> {
        ctx.check_cancelled()?;
        let parent = self.parent(ctx).await;
        banks
            .into_iter()
            .map(|bank| {
                ctx.check_cancelled()?;
                let prepared = PreparedBankProfile {
                    parent: parent.clone(),
                    patch: None,
                };
                prepared.apply(bank).map(|(profile, _)| profile)
            })
            .collect()
    }

    /// Validate and atomically apply a patch, provisioning the bank if needed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] when writes are disabled and [`Error::BadRequest`]
    /// for invalid patches. Propagates store, permission, and cancellation errors.
    pub async fn update(
        &self,
        bank: &str,
        updates: JsonObject,
        ctx: &RequestContext,
    ) -> Result<BankConfigView> {
        self.update_with_creation(bank, updates, ctx)
            .await
            .map(|(view, _)| view)
    }

    /// Apply a configuration patch and report any exact new-bank creation receipt.
    /// # Errors
    /// Returns invalid patch, permission, storage or cancellation errors.
    pub async fn update_with_creation(
        &self,
        bank: &str,
        updates: JsonObject,
        ctx: &RequestContext,
    ) -> Result<(BankConfigView, Option<uuid::Uuid>)> {
        self.check_writes()?;
        self.update_profile_config_with_creation(bank, updates, ctx, true)
            .await
    }

    /// Persist profile fields validated by the bank profile endpoint.
    /// `create_if_missing` is false for PATCH so a concurrent delete wins.
    /// # Errors
    /// Propagates validation and storage errors, and reports a missing bank.
    pub async fn update_profile_config(
        &self,
        bank: &str,
        updates: JsonObject,
        ctx: &RequestContext,
        create_if_missing: bool,
    ) -> Result<BankConfigView> {
        self.update_profile_config_with_creation(bank, updates, ctx, create_if_missing)
            .await
            .map(|(view, _)| view)
    }

    async fn update_profile_config_with_creation(
        &self,
        bank: &str,
        updates: JsonObject,
        ctx: &RequestContext,
        create_if_missing: bool,
    ) -> Result<(BankConfigView, Option<uuid::Uuid>)> {
        ctx.check_cancelled()?;
        let allowed = self.allowed_fields(bank, ctx).await?;
        let patch = validated_patch(updates, allowed.as_deref())?;
        let patch_response = patch_overrides(&patch);
        let parent = self.parent(ctx).await;
        ctx.check_cancelled()?;

        let mut projection = None;
        let created = self
            .store
            .mutate_with_creation(
                bank,
                ctx,
                create_if_missing,
                Box::new(|current| {
                    // Read and validate the projected settings while the store holds
                    // the row lock, including constraints spanning multiple fields.
                    let mut stored = normalize(current);
                    let mut overrides = JsonObject::new();
                    let effective = project(
                        parent,
                        &stored,
                        &patch.stored,
                        patch.values,
                        Some(&mut overrides),
                    )?;
                    projection = Some((effective, overrides));
                    stored.extend(patch.stored);
                    Ok(stored)
                }),
            )
            .await?;
        self.invalidate_bank(bank, ctx).await;
        let (effective, mut overrides) = projection.ok_or_else(|| {
            if create_if_missing {
                Error::Other(anyhow::anyhow!(
                    "bank config store reported success without applying the mutation"
                ))
            } else {
                Error::NotFound(format!("Bank '{bank}' not found"))
            }
        })?;
        overrides.extend(patch_response);
        Ok((view(&effective, overrides, allowed.as_deref())?, created))
    }

    /// Remove all overrides from an existing bank.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] when writes are disabled. Propagates store,
    /// permission, and cancellation errors.
    pub async fn reset(&self, bank: &str, ctx: &RequestContext) -> Result<()> {
        self.check_writes()?;
        ctx.check_cancelled()?;
        let allowed = self.allowed_fields(bank, ctx).await?;
        self.store
            .mutate(
                bank,
                ctx,
                false,
                Box::new(|current| {
                    if current
                        .keys()
                        .map(|key| normalize_config_key(key))
                        .any(|key| {
                            CONFIGURABLE_FIELDS.contains(&key.as_str())
                                && !visible(&key, allowed.as_deref())
                        })
                    {
                        return Err(Error::BadRequest(
                            "Not allowed to reset all bank configuration fields".into(),
                        ));
                    }
                    Ok(JsonObject::new())
                }),
            )
            .await?;
        self.invalidate_bank(bank, ctx).await;
        Ok(())
    }

    /// Apply bank configuration over the legacy disposition and mission columns.
    ///
    /// # Errors
    ///
    /// Propagates configuration and storage errors.
    pub async fn get_bank_profile(&self, bank: &Bank, ctx: &RequestContext) -> Result<BankProfile> {
        let config = self.resolve(&bank.bank_id, ctx).await?;
        Ok(BankProfile::from_config(bank, &config))
    }

    async fn load_overrides(
        &self,
        bank: &str,
        ctx: &RequestContext,
        json: Option<&mut JsonObject>,
    ) -> Result<Option<BankValues>> {
        Ok(self
            .store
            .load(bank, ctx)
            .await?
            .map(|raw| active_overrides(normalize(raw), json)))
    }

    async fn load_cached(&self, bank: &str, ctx: &RequestContext) -> Result<Option<CachedBank>> {
        let Some(values) = self.load_overrides(bank, ctx, None).await? else {
            return Ok(None);
        };
        if self.tenant.is_some() {
            return Ok(Some(CachedBank::Overrides {
                values: Box::new(values),
                shared_global_projection: OnceLock::new(),
            }));
        }
        let mut config = Arc::clone(&self.global);
        overlay(values, &mut config);
        Ok(Some(CachedBank::Resolved(config)))
    }

    async fn parent(&self, ctx: &RequestContext) -> Arc<HindsightConfig> {
        if let Some(tenant) = &self.tenant {
            match tenant.overrides(ctx).await {
                Ok(overrides) => {
                    let mut config = Arc::clone(&self.global);
                    overlay(active_overrides(normalize(overrides), None), &mut config);
                    return config;
                }
                Err(error) => {
                    tracing::warn!(%error, "Could not load tenant configuration overrides");
                }
            }
        }
        Arc::clone(&self.global)
    }

    async fn allowed_fields(
        &self,
        bank: &str,
        ctx: &RequestContext,
    ) -> Result<Option<Vec<String>>> {
        match &self.tenant {
            Some(tenant) => tenant.allowed_fields(bank, ctx).await,
            None => Ok(None),
        }
    }

    fn check_writes(&self) -> Result<()> {
        if !self.global.enable_bank_config_api {
            return Err(Error::NotFound(
                "Bank configuration API is disabled. Set HINDSIGHT_API_ENABLE_BANK_CONFIG_API=true to re-enable.".into(),
            ));
        }
        Ok(())
    }
}

/// Convert an environment-style or legacy key to the canonical field name.
#[must_use]
pub fn normalize_config_key(key: &str) -> String {
    let key = key.to_ascii_lowercase();
    match key.strip_prefix("hindsight_api_").unwrap_or(&key) {
        "knowledge_page_default_trigger" => "page_default_trigger".into(),
        key => key.into(),
    }
}

pub(super) fn normalize(config: JsonObject) -> JsonObject {
    // Old rows can carry both spellings. An explicitly canonical key wins.
    let mut normalized = JsonObject::new();
    for (key, value) in config {
        let field = normalize_config_key(&key);
        if key == field || !normalized.contains_key(&field) {
            normalized.insert(field, value);
        }
    }
    normalized
}

fn active_overrides(
    entries: impl IntoIterator<Item = (String, Value)>,
    mut json: Option<&mut JsonObject>,
) -> BankValues {
    let mut values = BankValues::default();
    for (key, value) in entries {
        if value.is_null() {
            continue;
        }
        let value = match (key.as_str(), value) {
            ("retain_strategies", Value::Object(raw)) => {
                let strategies = RetainStrategies::from_stored(raw);
                let json_value = json
                    .is_some()
                    .then(|| Value::Object(strategies.json().clone()));
                values.retain_strategies = Some(Some(strategies));
                json_value
            }
            (_, value) => values.coerce(&key, value),
        };
        if let (Some(json), Some(value)) = (json.as_deref_mut(), value) {
            json.insert(key, value);
        }
    }
    values
}

fn overlay(values: BankValues, config: &mut Arc<HindsightConfig>) {
    if !values.is_empty() {
        values.apply(Arc::make_mut(config));
    }
}

fn visible(key: &str, allowed: Option<&[String]>) -> bool {
    allowed.is_none_or(|allowed| allowed.iter().any(|field| field == key))
}

pub(super) fn validated_template_overrides(
    config: &HindsightConfig,
    updates: JsonObject,
) -> Result<JsonObject> {
    let patch = validated_patch(updates, None)?;
    project(
        Arc::new(config.clone()),
        &JsonObject::new(),
        &patch.stored,
        patch.values,
        None,
    )?;
    Ok(patch.stored)
}

fn validated_patch(updates: JsonObject, allowed: Option<&[String]>) -> Result<BankPatch> {
    let stored = normalize(updates);
    let mut values = BankValues::default();
    for (key, value) in &stored {
        if !CONFIGURABLE_FIELDS.contains(&key.as_str()) {
            return Err(Error::BadRequest(format!(
                "Cannot override configuration field: {key}"
            )));
        }
        if !visible(key, allowed) {
            return Err(Error::BadRequest(format!(
                "Not allowed to modify configuration field: {key}"
            )));
        }
        if value.is_null() {
            continue;
        }
        validation::field(key, value)?;
        values.set(key, value)?;
    }
    if let Some(Some(strategies)) = &values.retain_strategies {
        strategies
            .all()
            .try_for_each(|strategy| strategy.map(|_| ()))?;
    }
    Ok(BankPatch { stored, values })
}

fn project(
    mut effective: Arc<HindsightConfig>,
    current: &JsonObject,
    patch: &JsonObject,
    values: BankValues,
    overrides: Option<&mut JsonObject>,
) -> Result<Arc<HindsightConfig>> {
    // Excluding patched keys also implements tombstones: a null top-level
    // value removes the old override and falls back to the parent.
    let remaining = current
        .iter()
        .filter(|(key, _)| !patch.contains_key(*key))
        .map(|(key, value)| (key.clone(), value.clone()));
    overlay(active_overrides(remaining, overrides), &mut effective);
    overlay(values, &mut effective);
    validation::projected(&effective)?;
    Ok(effective)
}

fn patch_overrides(patch: &BankPatch) -> JsonObject {
    patch
        .stored
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| {
            let value = if key == "retain_strategies"
                && let Some(Some(strategies)) = &patch.values.retain_strategies
            {
                Value::Object(strategies.json().clone())
            } else {
                value.clone()
            };
            (key.clone(), value)
        })
        .collect()
}

fn view(
    config: &HindsightConfig,
    mut overrides: JsonObject,
    allowed: Option<&[String]>,
) -> Result<BankConfigView> {
    let config = config.public_fields(|key| visible(key, allowed))?;
    overrides.retain(|key, _| visible(key, allowed));
    Ok(BankConfigView { config, overrides })
}

/// Overlay one named retain strategy (or the configured default) for a single item.
/// Unknown names leave the resolved settings intact.
///
/// # Errors
///
/// Returns [`Error::BadRequest`] if the resulting chunk settings cannot run.
pub fn apply_strategy<'a>(
    config: &HindsightConfig,
    name: impl Into<Option<&'a str>>,
) -> Result<HindsightConfig> {
    let Some(name) = name.into().or(config.retain_default_strategy.as_deref()) else {
        return Ok(config.clone());
    };
    let overrides = match &config.retain_strategies {
        Some(strategies) => strategies.get(name)?,
        None => None,
    };
    let Some(overrides) = overrides else {
        tracing::warn!("Unknown or malformed retain strategy; using resolved config");
        return Ok(config.clone());
    };
    let mut strategy = config.clone();
    overrides.clone().apply(&mut strategy);
    validation::chunking(&strategy)?;
    validation::completion_budget(&strategy)?;
    Ok(strategy)
}
