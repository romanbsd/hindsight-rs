# 13 — Auth, tenancy, extension hooks (`hs-engine::ext`, `hs-api::auth`)

Phase W1 (default + API-key tenant, `RequestContext`), W4 (validator hooks, memory defense,
static-keys tenant). One agent.

Python references: `extensions/{tenant,operation_validator,memory_defense,llm_request,
model_call,http,mcp,context,loader,bank_tables}.py`, `extensions/builtin/{tenant,
memory_defense_regex}.py`, `hindsight-extensions/{static-keys-tenant,supabase-tenant,
bank-llm-routing}/`, `api/http.py::get_request_context` (L5128),
`api/passthrough_headers.py`, `engine/memory_engine.py` (search `_validate_operation`,
`_operation_validator`).

## 1. Decision: compile-time extensions

Python loads extensions dynamically from `module:Class` env vars. Rust replaces this with
**traits + built-in implementations selected by config name**; third parties add an
implementation by depending on `hs-engine` and building their own binary (`hindsight`
crate exposes `run(ExtensionSet)`). Python class paths in env vars are mapped:

| Env value (Python) | Rust selection |
|---|---|
| unset / `…builtin.tenant:DefaultTenantExtension` | `TenantExt::Default` |
| `…builtin.tenant:ApiKeyTenantExtension` | `TenantExt::ApiKey` |
| `hindsight_ext_static_keys_tenant…` | `TenantExt::StaticKeys` (P1, port ~200 LOC) |
| `hindsight_ext_supabase_tenant…` | P2 (JWT verify via `jsonwebtoken` + JWKS) |
| any other `module:Class` | startup error: "Python extension X is not supported by the Rust server" |

## 2. Request context & auth

- API key: `Authorization: Bearer <key>` (or raw header value without `Bearer`).
- `TenantExtension` trait:
  ```rust
  #[async_trait] pub trait TenantExtension: Send + Sync {
      async fn authenticate(&self, ctx: &RequestContext) -> Result<TenantContext, AuthError>; // schema name
      async fn authenticate_mcp(&self, ctx: &RequestContext) -> Result<TenantContext, AuthError> { self.authenticate(ctx).await }
      async fn list_tenants(&self) -> Result<Vec<Tenant>>;                 // worker discovery
      async fn tenant_config(&self, ctx: &RequestContext) -> Result<Map<String, Value>> { Ok(Default::default()) }
      fn allowed_config_fields(&self, ctx: &RequestContext, bank: &str) -> Option<HashSet<String>> { None }
  }
  ```
- `Default`: no auth, schema = `HINDSIGHT_API_DATABASE_SCHEMA` (public).
- `ApiKey`: constant-time compare (`subtle::ConstantTimeEq`) with `HINDSIGHT_API_TENANT_API_KEY`;
  `HINDSIGHT_API_TENANT_MCP_AUTH_DISABLED` skips MCP auth.
- `StaticKeys`: `user:key` list → schema `user_<name>`; schemas migrated on first access
  (doc 02 §4, cache in `DashMap`/`moka`).
- New tenant schema → run migrations for it before first use (guarded by advisory lock).
- Passthrough headers (`HINDSIGHT_API_PASSTHROUGH_HEADERS` allowlist) copied into
  `ctx.extra_headers` and forwarded to LLM calls where Python does.
- Internal callers (worker, maintenance) use `RequestContext::internal(schema)`.

## 3. Operation validator hooks (P1)

`trait OperationValidator` with default-accept methods mirroring
`operation_validator.py`: pre hooks (`precheck`, `validate_retain`, `validate_recall`,
`validate_reflect`, `validate_consolidate`, `validate_bank_read`, `validate_bank_write`,
`validate_create_bank`, `validate_import`, mental-model get/refresh/candidate,
`validate_memory_update`, knowledge-bank read/write, tag scope resolution, bank-list
scope/filter) returning `Accept | AcceptWith(enrichment) | Reject{reason, status}`; post
hooks (`on_retain_complete`, `on_recall_complete`, `on_reflect_complete`,
`on_consolidate_complete`, …) fire-and-forget; review hooks
(`review_retain_facts`, `filter_consolidation_actions`) return per-item
`MemoryReview`. Call sites: grep `_operation_validator.` in `memory_engine.py` and
`api/http.py`. Ship only the trait + `NoopValidator` in P1; call sites must exist so
downstream binaries can plug in.

`Reject{status, reason}` maps to `Error::Rejected` (doc 11 §3).

## 4. Memory defense (P1)

`trait MemoryDefense { async fn screen(&self, items: &mut [RetainItem], ctx) -> Result<DefenseOutcome> }`.
Default impl = regex scrubbing of secrets/PII (`builtin/memory_defense_regex.py`: port the
pattern list verbatim, `regex` crate). Outcome triggers `memory_defense.triggered`
webhook. Policy types from `memory_defense.py`.

## 5. LLM request / model-call hooks (P2)

`LLMRequestExtension` (mutate outgoing LLM requests, e.g. per-bank routing —
`bank-llm-routing` package) and `ModelCallExtension` (observe calls). Port as traits with
noop default only if a user asks; bank-level LLM overrides already cover per-bank routing
via config (doc 01).

## 6. HTTP / MCP extension routers (P2)

Python lets extensions add routes (`extensions/http.py`, `mcp.py`). Rust: the `hindsight`
crate's `run` accepts extra `axum::Router`s and extra `rmcp` tools.

## 7. Tests

- Auth matrix: no key / wrong key / right key × HTTP / MCP × MCP-auth-disabled.
- StaticKeys: schema naming, duplicate key rejection at startup, lazy migration.
- Validator: a test validator rejecting retain with 403 → HTTP 403 `{"detail": reason}`.
- Memory defense regex golden cases vs Python.
