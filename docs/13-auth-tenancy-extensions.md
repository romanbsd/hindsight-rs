# 13 — Auth, tenancy, extension hooks (`hs-engine::ext`, `hs-api`)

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
- New tenant schema → run migrations for it before first use (guarded by advisory lock and process-local initialization).
- Passthrough headers (`HINDSIGHT_API_EXTENSION_PASSTHROUGH_HEADERS` allowlist, `HINDSIGHT_API_PASSTHROUGH_HEADERS` alias) are copied into
  `ctx.extra_headers` for tenant and validator extensions. LLM request extension forwarding follows §5 (D-007).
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
Default impl = regex scrubbing of secrets/PII (`extensions/memory_defense.py`: capture the
pattern list verbatim, using `fancy-regex` for the reference lookarounds). Outcome triggers `memory_defense.triggered`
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

## 8. Implementation

The compiled extension boundary lives in `hs-engine::ext`. The default executable
uses `ExtensionSet::default()`. A custom binary can supply a `TenantExtension`,
`OperationValidator`, and/or `MemoryDefense` implementation, for example:

```rust,ignore
#[tokio::main]
async fn main() -> hs_core::Result<()> {
    hindsight::run(hs_engine::ext::ExtensionSet {
        validator: Some(std::sync::Arc::new(MyPolicy)),
        ..Default::default()
    }).await
}
```

### 8.1. Tenant selection and isolation (D-006, D-101)

The configured default, API-key or static-keys selector is resolved before
handling requests. The API-key tenant selects the configured schema; the static
extension accepts comma-separated `user_id:api_key` entries and normalizes user
IDs to lowercase, replacing dashes in schema names. The parser rejects empty
keys, duplicate keys, normalized schema collisions, invalid identifier components,
identifiers exceeding PostgreSQL's 63-byte limit, and the unsafe static-keys
MCP bypass. Key IDs are the same truncated SHA-256 identifiers used by the
reference; authentication indexes static keys by the public key ID and compares full
fixed-width digests with constant-time equality within that bucket.

HTTP and MCP authenticate before path resolution and resolve aliases against the
request's schema. The store's migration lock protects first access across
processes, and the engine's bounded initialization cache coalesces first access
within the process. The bounded FIFO cache evicts old entries so late tenants
can be cached while preserving the short initialized-tenant lookup. The default service initializes its single schema at startup;
static tenants initialize only once first accessed, with already-provisioned
configured tenants upgraded at startup. Worker polling and maintenance discover
only configured, migrated schemas through a filtered PostgreSQL catalog query,
including new tenants after notification. Maintenance locks are per schema and
job, with stale-worker recovery coordinated by the existing per-worker identity
lease across the configured candidate schemas. Retention uses bounded scoped existence probes before indexed cleanup,
with direct deletion for a single schema. A bounded retention probe that
encounters a migration lock or deadlock is retried on its next scheduled tick.
A custom tenant's configuration and field permissions use the existing
`TenantConfigProvider` interface through its compiled implementation.

The optional `MCP_AUTH_TOKEN` gate still applies to HTTP MCP transport. Tenant
authentication is performed separately on every request using the same
`Authorization` header (D-101). With both the legacy token and tenant API-key
authentication enabled, the bearer credential must satisfy both checks. A
multi-key deployment should leave the legacy token unset so each tenant can
authenticate with its own credential. Stateful session IDs are tied to the
authenticated tenant, key identity and bank. Stdio uses
`HINDSIGHT_API_MCP_LOCAL_API_KEY` for the tenant credential. Public health and
version endpoints do not require tenant authentication. Identity-bearing forwarded
headers use the configured allowlist, discard duplicates, and have Latin-1 values
as in the Python reference.

### 8.2. Operation policy (D-103)

The compiled default is a no-op policy. HTTP and MCP share operation authorization,
prechecks, bank creation, trusted scope resolution and typed read/write validators.
The shared operation contract records the policy classification and its scope
capability, retaining the original operation names for extension callbacks.
Retain validators can replace input items before work begins; recall and reflect
validators return a typed tag filter, AND-ed with the caller's trusted read scope.
The engine preserves trusted scope on queued retain operations through a typed
metadata envelope compatible with the existing stored keys. Explicit queued mental-model refreshes also persist caller identity and scopes under these keys (D-103). Queue coalescing requires equivalent authorization metadata, and the worker validates the current model and stored trigger before execution. Legacy unscoped tasks retain their existing defaults. Bank list scope
filters canonical identities and aliases before pagination and counting; an
optional post-filter narrows the page. The MCP tool-filter hook is enforced for
both listings and actual invocation, including explicitly selected banks.

Tag-scoped reads reuse SQL and engine filters for recall, reflect, memory/document
browsing, graph and entity reads, tags, time series, observation trees, and
mental-model/page/directive reads. Scoped mutations protect existing document and
memory tags under bank commit locks and protect writable page subtrees. The
stored mental-model trigger scope is carried into refreshes. Trusted scope resolution is tied to authenticated schema, bank, operation and identity, with explicit same-bank child inheritance. The combined extension hook defaults to the two existing scope methods. Trusted predicates must use exact tag resolution. Bank-wide mutations
and operations without a safely scoped repository path reject restricted callers
with 403; the deviation register describes remaining scope limitations.

Fact review may discard individual facts or replace their tags before embedding
and storage. Causal references are remapped when a reviewed fact is removed.
Consolidation review runs over prepared writes, preserving dependent prior
observations when a candidate is rejected. Mental-model candidate validation runs
before replacing a document. Completion hooks for successful operations reserve
bounded background capacity before copying the callback arguments and drain on
graceful shutdown. Import, memory-update,
knowledge-bank and session extension call sites follow the associated Doc 14
and Doc 15 operations; their interfaces are already available. The LLM request,
model-call and dynamic Python HTTP/MCP extensions remain P2 (D-007).

### 8.3. Memory defense (D-102)

`DefensePolicy` validates the bank's rules when configuration changes and before
screening. The default detector handles `sensitive_data` rules in reference order.
The captured patterns and pinned decimal digits reproduce ASCII token boundaries,
Unicode Luhn validation, UUID exclusion and fingerprinted hits without raw secrets
in event payloads. Text and text-block inputs are screened before extraction or
queue persistence. Both text and text blocks are normalized before detection
so removing control characters cannot reconstruct an unscreened secret. Clean
text stays borrowed during regex processing and redaction buffers are allocated
only for matching patterns. Redaction alters the source document; blocked synchronous
items retain empty result slots and an entirely blocked batch returns 422 with its
violations. Queued work is also screened at execution for policy changes and
legacy tasks. A matching rule can enqueue a `memory_defense.triggered` webhook
with the action, detector, document, matching labels and fingerprinted hits.
Each screening batch writes its events in one shared best-effort bank transaction,
retaining individual event IDs and recipient delivery IDs.
The existing worker delivers the event with its normal signed webhook machinery.

The golden fixture and generated pattern catalog are reproducible with the pinned
reference Python interpreter and `scripts/golden/memory_defense.py --check`.

### 8.4. Verification

Rust 1.100.1 passed the default and all-feature workspace test suites (265 tests
each), minimal-feature checking, formatting, Clippy with warnings denied,
rustdoc with warnings denied, `cargo deny check`, generated configuration checks,
and the OpenAPI and Python golden contract checks. The PostgreSQL 18 live suite
passed 161 tests in a fresh database, plus the explicit-target MCP policy
regression (162 total). The initial run in a reused fixture exhausted
PostgreSQL's shared lock table across 409 schemas. The same cross-schema test
passed in the fresh database. Provider-specific model tests and timing benchmarks
were excluded from this integration run.

Native service smoke tests using deterministic local embeddings passed for
API-key HTTP MCP, static-keys stdio MCP, and static-keys HTTP MCP with an
independently running worker. The separate worker started before the tenant
schema existed, discovered it, completed queued retain, and shut down gracefully.
The unused tenant schema remained absent.

Combined unit, live integration, and native-binary line coverage is 80.24%
workspace-wide. The changed executable lines have 78.30% coverage. Coverage
across the changed production source files, including their existing lines and
in-source benchmark code, is:

| Crate | Covered lines | Instrumented lines | Coverage |
|---|---:|---:|---:|
| `hindsight` | 238 | 289 | 82.35% |
| `hs-api` | 5,228 | 7,330 | 71.32% |
| `hs-core` | 745 | 844 | 88.27% |
| `hs-engine` | 10,520 | 12,642 | 83.21% |
| `hs-store` | 3,032 | 3,384 | 89.60% |
| Total | 19,763 | 24,489 | 80.70% |

The per-file report is generated at `target/llvm-cov/html/index.html`. The
authentication runtime has 91.54% line coverage, HTTP MCP transport 96.57%, the
regex detector 94.48%, and retain defense 92.54%. The validator interface has
58.33% coverage and retain validation/review 66.29%. Remaining gaps include
default hooks for pending Doc 14–15 operations, custom tenant configuration,
custom reflect/consolidation/model-candidate veto and enrichment combinations,
some restricted repository paths, malformed extension responses, migration and
database failure injection, CPU-offloaded defense, and completion timeout paths.
Those extension-specific and fault-injection scenarios are outside the exercised
fixture matrix. In-source benchmark paths were deliberately excluded. This
coverage measures line execution rather than branch coverage.

### 8.5. First optimization pass

The pass shares HTTP and MCP authorization metadata, validates trusted read
groups by reference, preserves queued authorization through a typed Serde
envelope, normalizes content before screening, and reuses compiled entity-label
rules. Fact review borrows existing tags and only remaps causal references when
facts are dropped. Memory-defense event construction uses the shared webhook
event representation. Maintenance coordinates each configured schema independently,
while stale-worker recovery continues to acquire the existing worker identity
lease across its candidate schemas.

Release comparisons used Rust 1.100.1 and a local PostgreSQL 18.7 fixture.
Timed comparisons alternate baseline and candidate, reporting the median except
for the deterministic completion-backpressure and cache-provision counts. Run:

```sh
cargo test --release --locked --workspace --all-features --lib \
  doc13_pass1_benchmark -- --ignored --nocapture --test-threads=1
```

| Candidate | Workload | Original | Adopted |
|---|---|---:|---:|
| 9. Tenant catalog | 12 of 96 schemas | 767 µs | 733 µs |
| | 12 of 512 schemas | 930 µs | 753 µs |
| 10. Retention | 12 schemas, three policies, one expired schema | 35.63 ms | 11.75 ms |
| 11. Provisioning cache | 50,000 initialized hits | 1.794 ms | 1.936 ms |
| | 4,096 accesses to 512 late tenants, simulated provisions | 4,096 | 512 |
| 12. Static keys | 4,096 lookups, one key | 157 µs | 149 µs |
| | 64 keys | 4.523 ms | 236 µs |
| | 4,096 keys | 359.894 ms | 677 µs |
| 13. Regex defense (isolated rerun) | 18.9 KB clean text | 15.72 ms | 15.30 ms |
| | 4.7 KB dense sensitive patterns | 3.71 ms | 3.67 ms |
| | 9.6 KB Unicode/card/UUID mixture | 5.76 ms | 5.64 ms |
| 14. Webhooks | 30 decisions, two subscribers | 81.14 ms | 4.84 ms |
| 15. Memory details | 200 of 2,000 requested memories visible | 57.43 ms | 8.35 ms |
| 16. MCP | 100,000 session ownership checks | 12.86 ms | 1.02 ms |
| | 100,000 validator tool-name lists | 32.14 ms | 4.16 ms |
| 17. Completion observers | 128 blocked callbacks, additional waiting response copies | 32 MiB | 0 bytes |
| | Controlled saturation experiment, total time | 24.66 ms | 3.17 ms |

The first catalog predicate was slower on the 96-schema fixture. Direct relation
lookup from the configured tenant list improved both catalog sizes. The Moka
candidate measured 7.32 ms for 50,000 hits and 3,574 late-tenant provisions, so
the production cache uses FIFO eviction with the original mutex-protected fast
lookup. The rejected Moka alternative remains in the benchmark for comparison.
The FIFO cache slightly increases hit cost while eliminating most repeated
provisioning in the overflow scenario. Its migration measurements count cache
misses rather than performing thousands of real schema migrations.

The detector retains the reference regex order and exact golden results. Its
borrowed clean path and fixed-size checksum buffer avoid intermediate text and
digit allocations. In the initial concurrent-build timing run, clean text
took 47.98 → 42.15 ms, dense patterns 9.18 → 9.57 ms, and the Unicode mixture
15.03 → 19.20 ms. An isolated rerun after the builds completed produced the
three detector results in the table, with modest improvements in each workload.
The benchmarks use synthetic workloads, with the other comparisons measured
alongside local builds, so their absolute elapsed times are not end-to-end
service latency. All nine comparisons asserted output parity, delivery identities,
or the intended resource bound.

### 8.6. Optimization-pass verification

Rust 1.100.1 passed 269 tests in each of the default and all-feature workspace
suites, the minimal-feature build, Clippy with warnings denied, formatting,
rustdoc with warnings denied, dependency auditing, generated configuration,
and OpenAPI comparison. The original default-suite attempt lacked loopback
permission for its HTTP/2 test; the authorized rerun passed. A fresh PostgreSQL
18.7 fixture passed all 163 selected live tests. The new regressions cover
control-character normalization before defense, grouped block events and their
indices, queued authorization round-tripping and malformed scopes, bounded
cache eviction, complete-digest verification inside a colliding key-ID bucket,
and archived lookup precedence when a live memory is invisible.

All three instrumented native service smoke tests passed again. Static-key
stdio and independent-worker HTTP provisioned only their authenticated Alice
schemas, and API-key MCP HTTP retained and recalled through the embedded worker.
Both HTTP services and the independent worker drained on SIGTERM.

The combined line coverage across 38 current executables is 79.44% with the
new, separately benchmarked in-source alternatives included. Across changed
production source files, excluding benchmark-only modules, coverage is:

| Crate | Covered lines | Instrumented lines | Coverage |
|---|---:|---:|---:|
| `hindsight` | 238 | 289 | 82.35% |
| `hs-api` | 5,177 | 5,811 | 89.09% |
| `hs-core` | 836 | 934 | 89.51% |
| `hs-engine` | 10,588 | 12,733 | 83.15% |
| `hs-store` | 3,576 | 4,017 | 89.02% |
| Total | 20,415 | 23,784 | 85.84% |

Changed executable production lines relative to the preceding slice commit
have 78.72% coverage. The report at
`target/llvm-cov/html/index.html` has 93.42% line coverage for the tenant
runtime, 95.95% for MCP transport, 94.82% for the regex detector, 96.92% for
retain defense, and 92.09% for worker maintenance. Remaining gaps include the
custom extension combinations listed in §8.4, lock-timeout/deadlock and database
fault injection, concurrent provisioning with cache eviction across thousands
of actual schemas, and timeout/cancellation combinations for completion hooks.
The targeted release benchmarks exercise the allocation, eviction and
callback-capacity scenarios independently of the line-coverage suite.

### 8.7. Second optimization pass

Explicit queued mental-model refreshes use the same durable authorization
envelope as retain and reprocessing. Coalescing matches the persisted identity
and tag restrictions. Manual execution restores authorization from the live
claim, invokes the bank-write and model-refresh validators, and checks the
fresh model tags and stored trigger scope before any refresh work (D-103).
Malformed authorization fails the operation through the worker's normal
failure transition. Automatic and legacy unscoped work preserve their original
authorization defaults.

The scope-resolution state identifies its schema, bank, operation and caller.
The paired scope hook defaults to the existing read and write hooks. Trusted
read groups must resolve exactly. Derived contexts share immutable credentials,
headers, trusted groups and compiled write allowlists. Observation-scope
authorization borrows typed inputs and verifies the union of combination tags
without enumerating every subset, while retaining the existing fan-out limits.
Model refresh options use one decoded trigger.

Static tenant catalogs and initialized single-schema readiness avoid repeated
identity clones and cache locking. A reconnect requires one schema discovery
pass and unrelated notices outside the configured catalog are ignored.
Maintenance reuses one dedicated lock connection per multi-schema sweep, with
session-level release on connection close and explicit release between schemas.
Single-schema sweeps release on close. Retention probes batch the enabled
policies per bounded schema chunk, falling back to separate policy probes
during transient schema changes. Bank listing uses set membership for the
validator's visible IDs.

The built-in detector prepares one rule/exclusion set for a batch. A conservative
literal-prefix regex set skips patterns only when their mandatory prefix is
absent, with recalculation after redaction. Patterns lacking a mandatory
case-sensitive prefix still run their full reference regex. Screening moves
large aggregate text workloads to the existing bounded CPU pool. The default
batch extension calls the existing per-item hook in order. Retain updates the
owned groups in place, preserves earlier decisions on failure, and defers
webhook serialization until matching recipients are known.

Release comparisons used Rust 1.100.1 and PostgreSQL 18.7. Each comparison
alternates the baseline and candidate across seven trials and reports the
median unless otherwise indicated. These are isolated operation measurements,
including a batch comparison that records executor responsiveness.

```sh
cargo test --release --locked --workspace --all-features --lib \
  doc13_pass2_benchmark -- --ignored --nocapture --test-threads=1
```

| Candidate | Workload | Baseline | Candidate |
|---|---|---:|---:|
| 9. Context sharing | 20,000 clones, 0 groups/headers | 3.322 ms | 1.338 ms |
| | 20,000 clones, 4 groups/headers | 17.935 ms | 1.221 ms |
| | 20,000 clones, 64 groups/headers | 213.273 ms | 1.242 ms |
| 10. Combination authorization | 3 tags | 1.353 µs | 175 ns |
| | 8 tags | 105.155 µs | 455 ns |
| | 12 tags | 7.484 ms | 666 ns |
| 11. Borrowed read groups | 10,000 evaluations, 1 group | 1.040 ms | 72.625 µs |
| | 32 groups | 31.262 ms | 2.434 ms |
| | 128 groups | 174.437 ms | 12.902 ms |
| 12. Tenant readiness | 100,000 initialized checks | 2.485 ms | 491.5 µs |
| | 500 catalog reads, 256 tenants | 7.247 ms | 76.875 µs |
| 13. Maintenance leases | 1 tenant, explicit unlock trial | 5.887 ms | 9.128 ms |
| | 16 tenants | 93.261 ms | 7.713 ms |
| | 128 tenants | 1.121 s | 32.605 ms |
| 14. Retention probes | 12 tenants, sparse | 15.112 ms | 7.976 ms |
| | 64 tenants, sparse | 64.407 ms | 44.053 ms |
| | 12 tenants, dense | 15.067 ms | 5.790 ms |
| | 64 tenants, dense | 84.313 ms | 20.561 ms |
| 15. Recipient lookup and serialization | 256 events, 0 recipients | 3.082 ms | 280.292 µs |
| | 2 recipients | 2.571 ms | 1.507 ms |
| | 10 recipients | 7.440 ms | 1.525 ms |
| 16. Regex prefix prefilter | 18.9 KB clean | 47.447 ms | 5.542 ms |
| | 4.68 KB dense | 6.879 ms | 2.143 ms |
| | 9.6 KB Unicode/card/UUID | 11.743 ms | 2.565 ms |
| 17. Screening batch | 8 short texts | 1.106 ms | 1.118 ms |
| | 512 short texts | 77.839 ms | 118.005 ms |
| | 512 texts, scheduler ticks over seven runs | 0 | 194 |

The single-tenant explicit-unlock trial was rejected. Reuse applies to
multi-tenant sweeps and single-tenant work releases its lease through connection
close. All other candidates were retained. Large batch CPU offloading trades
some per-request wall time for executor responsiveness: the current-thread
fixture recorded scheduler ticks during large batches, compared with no ticks
during synchronous per-item screening. Benchmarks ran locally while other
Cargo compilation was active, so absolute timings include machine contention.

The default and all-features workspace suites passed with 270 tests each before
the final focused test additions. The custom detector batch regression and
the additional typed-scope assertions passed separately. The live PostgreSQL
suite passed 157 tests, followed by three focused authorization regressions
including the new persisted read-scope test (158 distinct live tests). The
optional temporal recall test requiring model weights was excluded because
the weights were unavailable. Formatting, all-target/all-feature Clippy,
warning-free rustdoc, minimal-feature compilation and the offline dependency
audit passed.

`make coverage` completed using the installed LLVM 23.1.7 tools. After adding
the live and focused test profiles, the report for the 35 current instrumented
executables measured 76.05% workspace line coverage. Per-file coverage for
the executable files changed during this pass follows. Inline ignored
benchmark functions contribute uncovered lines in these measurements.

| File (under `crates/`) | Line coverage |
|---|---:|
| `hs-api/src/banks.rs` | 83.81% |
| `hs-api/src/http.rs` | 84.69% |
| `hs-api/src/mcp/mod.rs` | 75.82% |
| `hs-api/src/mcp/transport.rs` | 95.95% |
| `hs-core/src/context.rs` | 76.85% |
| `hs-core/src/scopes.rs` | 85.59% |
| `hs-engine/src/engine.rs` | 69.76% |
| `hs-engine/src/ext/defense.rs` | 95.19% |
| `hs-engine/src/ext/tenant.rs` | 89.47% |
| `hs-engine/src/ext/validator.rs` | 63.67% |
| `hs-engine/src/mental_models/crud.rs` | 91.44% |
| `hs-engine/src/mental_models/refresh.rs` | 81.76% |
| `hs-engine/src/retain/defense.rs` | 87.23% |
| `hs-engine/src/retain/validation.rs` | 60.34% |
| `hs-engine/src/worker.rs` | 83.62% |
| `hs-engine/src/worker/maintenance.rs` | 90.83% |
| `hs-store/src/documents.rs` | 89.88% |
| `hs-store/src/mental_models.rs` | 82.73% |
| `hs-store/src/observability.rs` | 56.29% |
| `hs-store/src/observations.rs` | 93.41% |
| `hs-store/src/tags.rs` | 81.99% |
| `hs-store/src/webhooks.rs` | 73.12% |
| `hs-store/src/worker.rs` | 85.59% |

The release comparisons exercise multi-tenant lock reuse, combined retention
probes and missing-relation fallback, recipient deduplication, and aggregate
defense CPU offload with result assertions. Their timings were collected
outside instrumentation. The focused authorization regressions exercise
coalescing, changed model tags and trigger scope, revoked caller write
permission, changed request identity and headers, and rejection of fuzzy
trusted scope. The default detector batch regression exercises ordered
extension calls and stopping on cancellation or a detector error.

Remaining uncovered paths include dynamic tenant extension implementations,
custom detector contract violations and missing replacements, cancellation
races during normalization, scope-review combinations involving enriched
automatic entity labels, connection failures or advisory lock loss, database
DDL/lock timeout injection and serialization failures. No failure injection or
custom extension deployment was performed for those cases. The report is
`target/llvm-cov/html/index.html`.


### 8.8. Third optimization pass

Retain and model-refresh executors reconstruct a common worker context from
stored authorization, preserving manual or automatic origin (D-103). Live and
queued trusted groups use one exact-resolution and complexity validator. Queue
authorization extends the existing object with its reserved metadata keys.
Retain, document and observation checks borrow scoped groups and typed scope
selectors. Retain normalizes content once per screening pass and validates
normalized effective tags, strategy label configuration and observation scopes
before enqueueing. Batch retain returns the persisted item count from the same
transaction, including idempotent parent replay and the legacy count fallback.
Maintenance shares one retention probe implementation and groups candidates by
schema directly for the worker.

Write allowlists share the original patterns, ordered literal indices and
compiled glob patterns. Explicit observation-scope checks visit matching tags
without constructing intermediate expanded vectors. Static tenant identities
share their immutable IDs. Schema membership uses a linear scan for small
catalogs and binary search for larger catalogs. Worker readiness probes inspect
at most 32 authorized schemas at once, with individual probing after a missing
relation or transient lock conflict. Claims still recheck eligibility and
preserve tenant round-robin order. MCP retain reuses its already-resolved bank
configuration where the resolver has no custom tenant configuration provider.

Memory defense screens ordered, bounded windows, relinquishing original
blocked and redacted text while retaining previous decisions on failure (D-102).
Mandatory case-sensitive regex prefixes are determined from the parsed
expression. A prefix snapshot can be reused after redaction because the
bracketed replacements cannot join two ASCII literal prefixes across their
boundaries. The snapshot includes prefixes present in possible markers.
Document mutation authorization evaluates hidden memory rows and distinct
write tags in PostgreSQL under the existing bank lock. Defense webhook delivery
inserts bound each task batch to 512 rows and approximately 4 MiB, with a single
larger payload permitted, preserving one transaction and recipient snapshot.

The release benchmarks exercise all nine performance candidates with Rust
1.100.1 and PostgreSQL 18.7. The fixtures alternate baseline and candidate,
assert equivalent results and report median per-operation or per-batch times.

```sh
cargo test --release --locked --workspace --all-features --lib \
  doc13_pass3_benchmark -- --ignored --nocapture --test-threads=1
```

| Candidate | Workload | Baseline | Candidate |
|---|---|---:|---:|
| 9. Explicit scope authorization | 4 scopes | 7.020 µs | 3.213 µs |
| | 128 scopes | 214.736 µs | 110.738 µs |
| | 4096 scopes | 6.931 ms | 3.379 ms |
| 10. Literal allowlist | 5000 checks, 1 literal, confirmation run | 1.328 ms | 432 µs |
| | 1 literal plus wildcard patterns | 1.406 ms | 604 µs |
| | 16 literals | 10.482 ms | 2.344 ms |
| | 16 literals plus wildcard patterns | 10.775 ms | 2.409 ms |
| | 256 literals | 19.852 ms | 4.966 ms |
| | 256 literals plus wildcard patterns | 22.551 ms | 5.282 ms |
| 11. Tenant identity and membership | 100000 identity clones | 4.155 ms | 1.450 ms |
| | 10000 memberships, 16 tenants | 105.208 µs | 105.916 µs |
| | 256 tenants | 1.265 ms | 321.292 µs |
| | 4096 tenants | 18.955 ms | 639.042 µs |
| 12. Worker readiness | 1 tenant, sparse | 125.834 µs | 127.750 µs |
| | 8 tenants, sparse | 595.500 µs | 375.334 µs |
| | 64 tenants, sparse | 4.984 ms | 1.733 ms |
| | 128 tenants, sparse | 12.562 ms | 3.479 ms |
| | 1 tenant, dense | 96.084 µs | 91.958 µs |
| | 8 tenants, dense | 893.042 µs | 412.958 µs |
| | 64 tenants, dense | 6.671 ms | 1.897 ms |
| | 128 tenants, dense | 14.289 ms | 4.092 ms |
| 13. MCP configuration reuse | 100 resolutions, cache disabled | 13.031 ms | 6.551 ms |
| | Cached | 27.959 µs | 14.208 µs |
| 14. Bounded screening | 1088 blocked inputs | 73.918 ms | 73.857 ms |
| | Peak result entries | 1088 | 1024 |
| | Original blocked text held in results | 406912 B | 0 B |
| 15. Regex prefix snapshot | 11.34 KB clean | 1.395 ms | 1.409 ms |
| | 4.83 KB dense | 1.654 ms | 1.053 ms |
| | 7.68 KB Unicode/card/UUID | 1.042 ms | 914 µs |
| 16. Document write authorization | 8 distinct tag sets | 145 µs | 174 µs |
| | 1000 distinct tag sets | 1.180 ms | 866 µs |
| | 10000 distinct tag sets | 11.907 ms | 6.342 ms |
| 17. Webhook insertion | 128 deliveries | 2.741 ms | 2.709 ms |
| | 2048 deliveries | 42.151 ms | 45.669 ms |
| | Peak buffered delivery tasks (2048 deliveries) | 2048 | 512 |

These timings are from running the built release test executables after the
workspace build and integration suites finished. The first isolated singleton
allowlist trial measured 1.096 ms versus 1.844 ms. A fresh paired run measured
1.328 ms versus 432 µs, consistent with the two earlier runs and the mixed and
larger allowlists. Clean-text regex screening and small tenant membership are
approximately unchanged. Large webhook fan-out was 8% slower in the final run
while buffering one quarter as many delivery tasks. All nine final candidates
were retained.

The screening timing compares full-batch and windowed calls to the same
prepared detector. Discarded original bytes are calculated from the prior
result representation and checked against the new result contract. The Latin
and Unicode reference fixtures also verify the optimized regex results against
unfiltered detection. Large document mutations benefit from transferring
unique tags, with a small fixed overhead for short documents. Windowed screen
results and bounded delivery inserts trade bounded intermediate memory for
additional per-window or per-insert work.

The initial regex snapshot approach was rejected because disabling every
pattern containing an alternation increased clean-text and Unicode screening
latency. The final implementation derives permitted prefixes from the existing
regex parser, including nested alternations following mandatory literals.
Small static catalogs use their original linear membership check after a
binary-search trial regressed that case. The final worker probe includes the
250 ms local lock timeout before returning to individual probes.

#### Verification and coverage

The default and all-features workspace suites passed 274 tests each. The
PostgreSQL 18 integration suite passed 160 tests, including both new retain
regressions for persisted scope and user origin, pre-queue effective-scope
validation and idempotent batch receipts. The neural `native_temporal_recall`
fixture requires model weights that were unavailable. Formatting, workspace
Clippy with warnings denied, minimal-feature compilation, warning-free rustdoc
and the offline dependency policy check all passed.

`make coverage` passed. The combined current-executable report merges the
unit and live integration suites, all eight third-pass benchmark harnesses,
and the second-pass retention/lease regression harness. It reports 76.97%
workspace line coverage. Production files changed in this pass report the
following line coverage.

| File | Lines |
|---|---:|
| `hs-api/src/mcp/dispatch.rs` | 88.94% |
| `hs-api/src/memory.rs` | 88.47% |
| `hs-api/src/memory/documents.rs` | 85.66% |
| `hs-core/src/config/resolver.rs` | 97.60% |
| `hs-core/src/context.rs` | 79.92% |
| `hs-core/src/scopes.rs` | 90.14% |
| `hs-core/src/types.rs` | 88.75% |
| `hs-engine/src/ext/defense.rs` | 95.89% |
| `hs-engine/src/ext/tenant.rs` | 89.28% |
| `hs-engine/src/ext/validator.rs` | 65.83% |
| `hs-engine/src/mental_models/refresh.rs` | 81.80% |
| `hs-engine/src/retain.rs` | 94.70% |
| `hs-engine/src/retain/defense.rs` | 95.07% |
| `hs-engine/src/retain/types.rs` | 92.41% |
| `hs-engine/src/retain/validation.rs` | 78.38% |
| `hs-engine/src/worker.rs` | 84.24% |
| `hs-engine/src/worker/maintenance.rs` | 90.37% |
| `hs-store/src/documents.rs` | 90.10% |
| `hs-store/src/observability.rs` | 89.86% |
| `hs-store/src/observations.rs` | 93.54% |
| `hs-store/src/operations.rs` | 69.67% |
| `hs-store/src/tags.rs` | 82.17% |
| `hs-store/src/webhooks.rs` | 78.47% |
| `hs-store/src/worker.rs` | 90.14% |

The benchmark modules include earlier ignored experiments, so their complete
file coverage is lower (MCP benchmark 26.51%, defense benchmark 10.65%, tenant
benchmark 22.66%, store HTTP-read benchmark 54.02%). The current report is
`target/llvm-cov/html/index.html`.

Missing-relation fallback, retention policy batches, large webhook inserts,
explicit and literal/glob scopes and detector prefix parity were exercised
with assertions under coverage. Unforced paths include DDL lock or deadlock
injection, connection and rollback failure, invalid custom detector result
counts or missing retained text, serialization errors, legacy parent counts
absent from task metadata and a custom tenant provider whose configuration
changes after scope enrichment. These paths require controlled fault or
extension-specific fixtures. Their coverage remains partial.
