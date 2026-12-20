//! Compile-time tenant authentication and schema provisioning (D-006, D-101).
use async_trait::async_trait;
use hs_core::{
    Error, RequestContext, Result, Transport,
    config::{HindsightConfig, TenantConfigProvider},
    types::JsonObject,
};
use hs_store::{PgStore, Schema, run_migrations};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{Arc, Mutex},
};
use subtle::ConstantTimeEq;
use tokio::sync::OnceCell;

/// The authenticated identity; schema names are validated before database access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TenantContext {
    pub schema: String,
    pub tenant_id: Option<Arc<str>>,
    pub api_key_id: Option<Arc<str>>,
}
impl TenantContext {
    #[must_use]
    pub fn new(schema: impl Into<String>) -> Self {
        Self {
            schema: schema.into(),
            tenant_id: None,
            api_key_id: None,
        }
    }
}

/// Authentication and tenant defaults supplied by a compiled extension.
#[async_trait]
pub trait TenantExtension: Send + Sync {
    async fn authenticate(&self, ctx: &RequestContext) -> Result<TenantContext>;
    async fn authenticate_mcp(&self, ctx: &RequestContext) -> Result<TenantContext> {
        self.authenticate(ctx).await
    }
    async fn list_tenants(&self) -> Result<Vec<TenantContext>>;
    /// Immutable schema catalog, when the extension can guarantee it for the
    /// lifetime of the engine. Dynamic extensions use `list_tenants` instead.
    fn static_schema_names(&self) -> Option<&[String]> {
        None
    }
    /// Can a worker notification refer to a configured schema?
    fn may_discover_schema(&self, name: &str) -> bool {
        self.static_schema_names()
            .is_none_or(|names| names.iter().any(|schema| schema == name))
    }
    /// Single-tenant extensions initialize their schema at service startup.
    fn provision_on_startup(&self) -> bool {
        false
    }
    async fn tenant_config(&self, _ctx: &RequestContext) -> Result<JsonObject> {
        Ok(JsonObject::new())
    }
    async fn allowed_config_fields(
        &self,
        _ctx: &RequestContext,
        _bank: &str,
    ) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
}

pub(crate) struct ConfigProvider(pub Arc<dyn TenantExtension>);
#[async_trait]
impl TenantConfigProvider for ConfigProvider {
    async fn overrides(&self, ctx: &RequestContext) -> Result<JsonObject> {
        self.0.tenant_config(ctx).await
    }
    async fn allowed_fields(
        &self,
        bank: &str,
        ctx: &RequestContext,
    ) -> Result<Option<Vec<String>>> {
        self.0.allowed_config_fields(ctx, bank).await
    }
}

struct SingleTenant {
    tenant: TenantContext,
    key: Option<[u8; 32]>,
    mcp_auth_disabled: bool,
}
fn digest(key: &str) -> [u8; 32] {
    Sha256::digest(key.as_bytes()).into()
}

// Index by the already-exposed key ID. The complete digest is always compared
// with constant-time equality, including on a key-ID collision (D-101).
fn digest_id(digest: &[u8; 32]) -> [u8; 8] {
    let mut id = [0; 8];
    id.copy_from_slice(&digest[..8]);
    id
}
fn unauthorized(message: &str) -> Error {
    Error::Unauthorized(message.into(), Vec::new())
}
#[async_trait]
impl TenantExtension for SingleTenant {
    async fn authenticate(&self, ctx: &RequestContext) -> Result<TenantContext> {
        if let Some(expected) = self.key
            && !ctx
                .api_key
                .as_deref()
                .is_some_and(|key| bool::from(digest(key).ct_eq(&expected)))
        {
            return Err(unauthorized("Invalid API key"));
        }
        Ok(self.tenant.clone())
    }
    async fn authenticate_mcp(&self, ctx: &RequestContext) -> Result<TenantContext> {
        if self.mcp_auth_disabled {
            Ok(self.tenant.clone())
        } else {
            self.authenticate(ctx).await
        }
    }
    async fn list_tenants(&self) -> Result<Vec<TenantContext>> {
        Ok(vec![self.tenant.clone()])
    }
    fn static_schema_names(&self) -> Option<&[String]> {
        Some(std::slice::from_ref(&self.tenant.schema))
    }
    fn provision_on_startup(&self) -> bool {
        true
    }
}

struct StaticKeys {
    keys: HashMap<[u8; 8], Vec<([u8; 32], TenantContext)>>,
    users: Vec<TenantContext>,
    schemas: Vec<String>,
}
fn identifier(value: &str, dash: bool) -> bool {
    let mut bytes = value.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || (dash && b == b'-'))
}
impl StaticKeys {
    fn new(config: &HindsightConfig) -> Result<Self> {
        if config.tenant_mcp_auth_disabled {
            return Err(Error::BadRequest(
                "StaticKeysTenantExtension does not allow TENANT_MCP_AUTH_DISABLED".into(),
            ));
        }
        let prefix = &config.tenant_schema_prefix;
        if !identifier(prefix, false) {
            return Err(Error::BadRequest("Invalid TENANT_SCHEMA_PREFIX".into()));
        }
        let mut keys = HashMap::<[u8; 8], Vec<([u8; 32], TenantContext)>>::new();
        let mut users = BTreeMap::<String, TenantContext>::new();
        let mut schemas = BTreeMap::<String, String>::new();
        for (index, entry) in config
            .tenant_users
            .as_deref()
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .enumerate()
        {
            if entry.is_empty() {
                continue;
            }
            let invalid = || {
                Error::BadRequest(format!(
                    "Invalid TENANT_USERS entry at index {index}; expected user_id:api_key"
                ))
            };
            let (user, key) = entry.split_once(':').ok_or_else(invalid)?;
            let (user, key) = (user.trim(), key.trim());
            if !identifier(user, true) || key.is_empty() {
                return Err(invalid());
            }
            let user = user.to_ascii_lowercase();
            let schema = format!("{prefix}_{}", user.replace('-', "_"));
            Schema::new(&schema)?;
            if let Some(owner) = schemas.insert(schema.clone(), user.clone())
                && owner != user
            {
                return Err(Error::BadRequest(
                    "TENANT_USERS contains colliding schema names".into(),
                ));
            }
            let digest = digest(key);
            let bucket = keys.entry(digest_id(&digest)).or_default();
            if bucket
                .iter()
                .any(|(prior, _)| bool::from(prior.ct_eq(&digest)))
            {
                return Err(Error::BadRequest(format!(
                    "Duplicate API key (key_id '{}') in TENANT_USERS",
                    hex::encode(&digest[..8])
                )));
            }
            let tenant = TenantContext {
                schema,
                tenant_id: Some(Arc::from(user.as_str())),
                api_key_id: None,
            };
            users.entry(user).or_insert_with(|| tenant.clone());
            let mut authenticated = tenant;
            authenticated.api_key_id = Some(hex::encode(&digest[..8]).into());
            bucket.push((digest, authenticated));
        }
        if keys.is_empty() {
            return Err(Error::BadRequest(
                "HINDSIGHT_API_TENANT_USERS is required when using StaticKeysTenantExtension"
                    .into(),
            ));
        }
        let users: Vec<_> = users.into_values().collect();
        let mut schemas: Vec<_> = users.iter().map(|tenant| tenant.schema.clone()).collect();
        schemas.sort_unstable();
        schemas.dedup();
        Ok(Self {
            keys,
            users,
            schemas,
        })
    }
}
#[async_trait]
impl TenantExtension for StaticKeys {
    async fn authenticate(&self, ctx: &RequestContext) -> Result<TenantContext> {
        let key = ctx
            .api_key
            .as_deref()
            .filter(|key| !key.is_empty())
            .ok_or_else(|| {
                unauthorized("Missing Authorization header. Expected: Bearer <api_key>")
            })?;
        let digest = digest(key);
        let bucket = if self.keys.len() == 1 {
            self.keys.values().next()
        } else {
            self.keys.get(&digest_id(&digest))
        };
        bucket
            .into_iter()
            .flatten()
            .find(|(key, _)| bool::from(key.ct_eq(&digest)))
            .map(|(_, tenant)| tenant.clone())
            .ok_or_else(|| unauthorized("Invalid API key"))
    }
    async fn list_tenants(&self) -> Result<Vec<TenantContext>> {
        Ok(self.users.clone())
    }
    fn static_schema_names(&self) -> Option<&[String]> {
        Some(&self.schemas)
    }
    fn may_discover_schema(&self, name: &str) -> bool {
        if self.schemas.len() <= 16 {
            self.schemas.iter().any(|schema| schema == name)
        } else {
            self.schemas
                .binary_search_by(|schema| schema.as_str().cmp(name))
                .is_ok()
        }
    }
}

/// Resolve a configured built-in tenant extension without loading Python code.
/// # Errors
/// Rejects unsupported extensions, invalid schemas or invalid credential configuration.
pub fn built_in_tenant(config: &HindsightConfig) -> Result<Arc<dyn TenantExtension>> {
    let name = config.tenant_extension.as_deref().unwrap_or_default();
    let (schema, key) = match name {
        "" | "default" | "hindsight_api.extensions.builtin.tenant:DefaultTenantExtension" => (
            config
                .tenant_schema
                .as_deref()
                .unwrap_or(&config.database_schema),
            None,
        ),
        "api-key" | "hindsight_api.extensions.builtin.tenant:ApiKeyTenantExtension" => {
            let key = config
                .tenant_api_key
                .as_deref()
                .filter(|key| !key.is_empty())
                .ok_or_else(|| {
                    Error::BadRequest(
                        "HINDSIGHT_API_TENANT_API_KEY is required when using ApiKeyTenantExtension"
                            .into(),
                    )
                })?;
            (config.database_schema.as_str(), Some(digest(key)))
        }
        "static-keys"
        | "hindsight_ext_static_keys_tenant:StaticKeysTenantExtension"
        | "hindsight_ext_static_keys_tenant.extension:StaticKeysTenantExtension" => {
            return Ok(Arc::new(StaticKeys::new(config)?));
        }
        _ => return Err(super::unsupported("TENANT_EXTENSION")),
    };
    Schema::new(schema)?;
    Ok(Arc::new(SingleTenant {
        tenant: TenantContext::new(schema),
        key,
        mcp_auth_disabled: config.tenant_mcp_auth_disabled,
    }))
}

// The initialized path is a short map lookup under one mutex. FIFO eviction
// is needed only when a new tenant arrives at capacity. The database migration
// lock still serializes initialization if a cell is evicted while in use.
struct TenantCache {
    entries: HashMap<Arc<str>, Arc<OnceCell<()>>>,
    order: VecDeque<Arc<str>>,
    capacity: usize,
}

impl TenantCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            capacity,
        }
    }

    fn get(&self, name: &str) -> Option<&Arc<OnceCell<()>>> {
        self.entries.get(name)
    }

    fn cell(&mut self, name: &str) -> Arc<OnceCell<()>> {
        if let Some(cell) = self.get(name) {
            return cell.clone();
        }
        if self.entries.len() == self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        let name: Arc<str> = Arc::from(name);
        let cell = Arc::new(OnceCell::new());
        self.order.push_back(name.clone());
        self.entries.insert(name, cell.clone());
        cell
    }
}

pub(crate) struct TenantRuntime {
    extension: Arc<dyn TenantExtension>,
    initialized: Mutex<TenantCache>,
    dimensions: usize,
    single: Option<(String, OnceCell<()>)>,
}
impl TenantRuntime {
    pub(crate) fn new(extension: Arc<dyn TenantExtension>, dimensions: usize) -> Self {
        let single = extension
            .static_schema_names()
            .and_then(|names| match names {
                [name] => Some((name.clone(), OnceCell::new())),
                _ => None,
            });
        Self {
            extension,
            initialized: Mutex::new(TenantCache::new(4096)),
            dimensions,
            single,
        }
    }
    pub(crate) async fn authenticate_identity(&self, ctx: &mut RequestContext) -> Result<()> {
        let tenant = if ctx.transport == Transport::Mcp {
            self.extension.authenticate_mcp(ctx).await?
        } else {
            self.extension.authenticate(ctx).await?
        };
        Schema::new(&tenant.schema)?;
        ctx.schema = Some(tenant.schema);
        ctx.tenant_id = tenant.tenant_id;
        ctx.api_key_id = tenant.api_key_id;
        ctx.resolved_access = None;
        ctx.mcp_authenticated = ctx.transport == Transport::Mcp;
        Ok(())
    }
    pub(crate) fn ready(&self, ctx: &RequestContext) -> bool {
        ctx.schema.as_deref().is_some_and(|name| {
            if let Some((schema, cell)) = &self.single
                && name == schema
            {
                return cell.initialized();
            }
            self.initialized
                .lock()
                .is_ok_and(|cache| cache.get(name).is_some_and(|cell| cell.initialized()))
        })
    }
    pub(crate) async fn provision(
        &self,
        store: &PgStore,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<()> {
        let schema = ctx
            .schema
            .as_deref()
            .ok_or_else(|| unauthorized("Missing authenticated tenant"))?;
        self.ensure(
            store,
            config,
            schema,
            !self.extension.provision_on_startup() || config.run_migrations_on_startup,
        )
        .await
    }
    pub(crate) async fn ensure(
        &self,
        store: &PgStore,
        config: &HindsightConfig,
        name: &str,
        migrate: bool,
    ) -> Result<()> {
        let schema = Schema::new(name)?;
        let dynamic;
        let cell = if let Some((single, cell)) = &self.single
            && single == name
        {
            cell
        } else {
            dynamic = self
                .initialized
                .lock()
                .map_err(|_| Error::Other(anyhow::anyhow!("Tenant migration cache unavailable")))?
                .cell(name);
            &dynamic
        };
        cell.get_or_try_init(|| async {
            if migrate {
                run_migrations(config, &schema).await?;
            }
            store
                .ensure_embedding_dimension(&schema, self.dimensions)
                .await
        })
        .await?;
        Ok(())
    }
    pub(crate) async fn initialize(&self, store: &PgStore, config: &HindsightConfig) -> Result<()> {
        let tenants = self.extension.list_tenants().await?;
        let provision_all = self.extension.provision_on_startup();
        let names = if provision_all {
            tenants.into_iter().map(|tenant| tenant.schema).collect()
        } else {
            let names = tenants
                .iter()
                .map(|tenant| tenant.schema.as_str())
                .collect::<Vec<_>>();
            store.worker_schemas_for(&names).await?
        };
        for name in names {
            self.ensure(store, config, &name, config.run_migrations_on_startup)
                .await?;
        }
        Ok(())
    }
    pub(crate) fn may_discover_schema(&self, name: &str) -> bool {
        self.extension.may_discover_schema(name)
    }
    pub(crate) async fn worker_schemas(&self, store: &PgStore) -> Result<Vec<String>> {
        let dynamic;
        let names = if let Some(names) = self.extension.static_schema_names() {
            names.iter().map(String::as_str).collect::<Vec<_>>()
        } else {
            dynamic = self.extension.list_tenants().await?;
            dynamic
                .iter()
                .map(|tenant| tenant.schema.as_str())
                .collect()
        };
        store.worker_schemas_for(&names).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn provisioning_cache_is_bounded_and_coalesces_active_entries() {
        let mut cache = TenantCache::new(2);
        let first = cache.cell("first");
        assert!(Arc::ptr_eq(&first, &cache.cell("first")));
        first.set(()).unwrap();
        let _ = cache.cell("second");
        let late = cache.cell("late");
        assert_eq!(cache.entries.len(), 2);
        assert!(cache.get("first").is_none());
        assert!(first.initialized());
        assert!(Arc::ptr_eq(&late, &cache.cell("late")));
    }

    #[tokio::test]
    async fn static_index_checks_the_full_digest_inside_collision_bucket() {
        let real = digest("fixture-key");
        let mut collision = real;
        collision[8] ^= 1;
        let keys = StaticKeys {
            keys: HashMap::from([(
                digest_id(&real),
                vec![
                    (collision, TenantContext::new("wrong")),
                    (real, TenantContext::new("right")),
                ],
            )]),
            users: Vec::new(),
            schemas: Vec::new(),
        };
        let ctx = RequestContext {
            api_key: Some("fixture-key".into()),
            ..Default::default()
        };
        assert_eq!(keys.authenticate(&ctx).await.unwrap().schema, "right");
        let wrong = ctx.derive(|ctx| ctx.api_key = Some("bad-key".into()));
        assert!(keys.authenticate(&wrong).await.is_err());
    }

    #[tokio::test]
    async fn single_key_matrix_and_static_identity_validation() {
        let mut config = HindsightConfig {
            tenant_extension: Some("api-key".into()),
            tenant_api_key: Some("test-key".into()),
            database_schema: "tenant_fixture".into(),
            ..Default::default()
        };
        for bypass in [false, true] {
            config.tenant_mcp_auth_disabled = bypass;
            let extension = built_in_tenant(&config).unwrap();
            for (key, valid) in [
                (None, false),
                (Some("incorrect"), false),
                (Some("test-key"), true),
            ] {
                let ctx = RequestContext {
                    api_key: key.map(Arc::from),
                    ..Default::default()
                };
                assert_eq!(extension.authenticate(&ctx).await.is_ok(), valid);
                assert_eq!(
                    extension.authenticate_mcp(&ctx).await.is_ok(),
                    valid || bypass
                );
            }
        }
        config.tenant_mcp_auth_disabled = false;
        config.tenant_extension = Some("static-keys".into());
        config.tenant_users = Some("Alice:one,alice:two,bob:three".into());
        let extension = built_in_tenant(&config).unwrap();
        let identity = |key: &str| RequestContext {
            api_key: Some(Arc::from(key)),
            ..Default::default()
        };
        let first = extension.authenticate(&identity("one")).await.unwrap();
        let second = extension.authenticate_mcp(&identity("two")).await.unwrap();
        assert_eq!(first.schema, "user_alice");
        assert_eq!(first.schema, second.schema);
        assert_ne!(first.api_key_id, second.api_key_id);
        assert_eq!(extension.list_tenants().await.unwrap().len(), 2);
        assert!(extension.authenticate(&identity("missing")).await.is_err());
        for users in [
            "alice:secret,bob:secret",
            "a-b:one,a_b:two",
            "invalid user:key",
            "no-colon",
            "alice:",
            "",
        ] {
            config.tenant_users = Some(users.into());
            let err = built_in_tenant(&config).err().unwrap();
            assert!(!err.to_string().contains(":secret"));
        }
        config.tenant_users = Some(format!("{}:key", "x".repeat(64)));
        assert!(built_in_tenant(&config).is_err());
        config.tenant_users = Some("alice:key".into());
        config.tenant_mcp_auth_disabled = true;
        assert!(built_in_tenant(&config).is_err());
    }
}

#[cfg(test)]
#[path = "tenant_bench.rs"]
mod pass1_bench;
