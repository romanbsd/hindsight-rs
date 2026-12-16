# 01 — Foundation (`hs-core`, workspace, CI)

Phase W0. One agent. Everything else depends on the types frozen here, so keep them
small and stable; add fields later, don't rename.

Python references: `config.py`, `config_resolver.py`, `models.py` (`RequestContext`),
`engine/token_encoding.py`, `engine/prompt_utils.py`, `engine/response_models.py`,
`engine/shared_models.py`.

## 1. Workspace

`rust-toolchain.toml` pins Rust 1.100.1 for local development and CI. All crates inherit
`rust-version = "1.100"` from the workspace and accept other 1.100 patch releases.

```toml
# Cargo.toml (root)
[workspace]
resolver = "2"
members = ["crates/*"]

[workspace.package]
edition = "2024"
rust-version = "1.100"
license = "MIT"

[workspace.dependencies]
tokio = { version = "1", features = ["full"] }
tokio-util = { version = "0.7", features = ["rt"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
jiff = { version = "1.1", features = ["serde", "tzdb-bundle-always"] }
croner = { version = "5", default-features = false, features = ["std", "jiff"] }
uuid = { version = "1", features = ["v4", "serde"] }
thiserror = "2"
anyhow = "1"
tracing = "0.1"
figment = { version = "0.10", features = ["env"] }
tiktoken = { version = "5.9.2", default-features = false, features = ["vocab-o200k_base", "vocab-cl100k_base"] }
dotenvy = "0.15"
# … the rest per crate specs; always add new deps here and use `workspace = true`.
```

Lints: `#![deny(unsafe_code)]` everywhere except `hs-models` (ONNX); `clippy::pedantic` warn.
CI: `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test`, `cargo deny check`,
OpenAPI diff job (doc 11), system-tests job (doc 17).

## 2. Domain types (`hs_core::types`)

Plain serde structs/enums shared by store, engine and api. No behaviour.

```rust
use jiff::Timestamp;

pub type BankId = String;
pub type DocumentId = String;
pub type ChunkId = String;           // "{bank_id}_{document_id}_{chunk_index}"
pub type MemoryId = uuid::Uuid;
pub type EntityId = uuid::Uuid;
pub type OperationId = uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FactType { World, Experience, Observation }

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TagsMatch { Any, All, AnyStrict, AllStrict, Exact }   // default Any

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TagGroup {                     // mirrors engine/search/tags.py TagGroup*
    Leaf {
        tags: Vec<String>,
        #[serde(default = "strict_leaf_match")] r#match: TagsMatch,
        #[serde(default)] resolve: TagResolution, // exact (default) or fuzzy
    },
    And { and: Vec<TagGroup> },
    Or { or: Vec<TagGroup> },
    Not { not: Box<TagGroup> },
}

pub enum Budget { Low, Mid, High }      // serde lowercase

pub enum LinkType { Temporal, Semantic, Entity, Causes, CausedBy, Enables, Prevents }

pub enum OperationStatus { Pending, Processing, Completed, Failed, Cancelled }

pub struct Disposition { pub skepticism: u8, pub literalism: u8, pub empathy: u8 } // 1..=5, default 3

pub struct TokenUsage { pub input_tokens: u64, pub output_tokens: u64, pub total_tokens: u64,
                        pub cached_tokens: Option<u64>, pub thoughts_tokens: Option<u64> }

pub struct MemoryUnit {                 // row shape of memory_units (doc 02)
    pub id: MemoryId, pub bank_id: BankId, pub document_id: Option<DocumentId>,
    pub chunk_id: Option<ChunkId>, pub text: String, pub context: Option<String>,
    pub fact_type: FactType, pub event_date: Option<Timestamp>,
    pub occurred_start: Option<Timestamp>, pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>, pub tags: Vec<String>,
    pub metadata: serde_json::Map<String, Value>, pub proof_count: Option<i32>,
    pub source_memory_ids: Option<Vec<MemoryId>>, pub observation_scopes: Option<Value>,
    pub attachment_ids: Vec<String>, pub created_at: Timestamp, pub updated_at: Timestamp,
    pub consolidated_at: Option<Timestamp>, /* … remaining columns as Option<> */
}
```

Add structs for `Bank`, `Document`, `Chunk`, `Entity`, `MemoryLink`, `MentalModel`,
`Directive`, `AsyncOperation`, `Webhook` mirroring `reference/schema.sql` exactly
(doc 02 §3 lists every column). API DTOs are **separate** types in `hs-api` (doc 11) —
Domain types carry serde support. The `PgFactType` adapter in `hs-store` binds
the existing lowercase PostgreSQL text values.

## 3. Errors

```rust
#[derive(thiserror::Error, Debug)]
pub enum Error {
    #[error("not found: {0}")]            NotFound(String),          // 404
    #[error("{0}")]                       BadRequest(String),        // 400
    #[error("{0}")]                       Validation(Value),         // 422, body {"detail": <Value>}
    #[error("conflict: {0}")]             Conflict(String),          // 409
    #[error("gone: {0}")]                 Gone(String),              // 410 (retired endpoints)
    #[error("unauthorized: {0}")]         Unauthorized(String, Vec<(String,String)>), // 401 + headers
    #[error("forbidden: {0}")]            Forbidden(String),         // 403
    #[error("rejected ({status}): {reason}")] Rejected { status: u16, reason: String }, // extension veto
    #[error("overloaded: {0}")]           Overloaded(String),        // 503/429 admission control
    #[error("upstream: {0}")]             Upstream(String),          // 502/503 provider failures
    #[error("cancelled")]                 Cancelled,
    #[error("write inputs changed; replan required")] Replan,     // D-030, internal retry
    #[error("{0}")]                       Db(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error(transparent)]                 Other(#[from] anyhow::Error), // 500
}
pub type Result<T> = std::result::Result<T, Error>;
```

Status mapping and body shapes are specified in doc 11 §4. Keep `Error` free of
`sqlx` in `hs-core` (wrap as `Other`/`Db(Box<dyn std::error::Error + Send + Sync>)`).

## 4. RequestContext

Port of `models.py::RequestContext`. Created by the HTTP/MCP layer, passed by `&` to every
engine call, cloned (`derive`) for background work.

```rust
#[derive(Clone, Debug, Default)]
pub struct RequestContext {
    pub api_key: Option<String>,
    pub api_key_id: Option<String>,
    pub tenant_id: Option<String>,
    pub schema: Option<String>,          // PG schema for multi-tenancy; None = "public"
    pub internal: bool,                  // background/system work; skips extension auth
    pub mcp_authenticated: bool,
    pub transport: Transport,            // Http | Mcp | System  (audit log)
    pub extra_headers: BTreeMap<String,String>, // HINDSIGHT_API_EXTENSION_PASSTHROUGH_HEADERS
    pub cancel: tokio_util::sync::CancellationToken,
    pub user_agent: Option<String>,
}
impl RequestContext {
    pub fn derive(&self, f: impl FnOnce(&mut Self)) -> Self;
    pub fn check_cancelled(&self) -> Result<()>;   // Err(Error::Cancelled)
}
```

## 5. Configuration

### 5.1 Static config (`HindsightConfig`)

- 621 env vars, all prefixed `HINDSIGHT_API_`. Field name = env suffix lower-cased
  (`HINDSIGHT_API_RETAIN_CHUNK_SIZE` → `retain_chunk_size`). Exceptions exist (search
  `ENV_` constants whose suffix ≠ field name in `config.py`); handle them with
  `#[serde(alias)]`.
- Load order (D-022): process env > `.env` in CWD (`dotenvy`, non-overriding) > defaults.
- **Single source per field (doc 18 A6).** Python defines a field in ~6 places (`ENV_*`,
  `DEFAULT_*`, dataclass, `from_env`, `_CONFIGURABLE_FIELDS`, docs, `.env.example`). Rust
  declares each field once in a `config_fields!` table:
  ```rust
  config_fields! {
      static_fields {
          worker_poll_interval_ms: i64 = 5_000, "WORKER_POLL_INTERVAL_MS", "Fallback poll interval (D-021).";
      }
      bank_fields {
          retain_chunk_size: i64 = 3000, "RETAIN_CHUNK_SIZE", "Max chars per extraction chunk.";
      }
  }
  ```
  A `macro_rules!` macro (no proc-macro crate) generates the `HindsightConfig` struct and
  `Default`, the `CONFIGURABLE_FIELDS` list (§5.2), and `ConfigField` metadata. A
  `hindsight-admin config-docs` command renders `docs/configuration.md` and `.env.example`
  from the metadata; CI fails if the checked-in files differ.
- The table generates the defaults, field readers, typed bank overrides, and metadata.
  Figment's `Env` provider supplies raw environment strings. Field readers decode
  comma lists, JSON and booleans. The LLM slot table documents shared settings and
  reads base and numbered operation overrides. Aliases are normalized before parsing.
- Startup config rejects unsupported backends and provider modes (D-001 through D-005,
  D-008 and D-009). Worker fallback polling and the vector threshold use D-021 and D-020.
- **Do not port all 621 at once.** W0 ports the fields needed by P0 (≈150; grep each P0
  module's `config.` uses). Unknown `HINDSIGHT_API_*` vars are ignored with one debug log,
  exactly like Python. Add fields with the module that needs them.
- Per-operation LLM slots: `HINDSIGHT_API_{RETAIN,REFLECT,CONSOLIDATION,...}_LLM_*`
  override the base `LLM_*` group; resolution order in `config.py` (`_member_str`,
  `PROVIDER_DEFAULT_MODELS`). Model as `LlmSlotConfig` structs.
- Global accessor: `static CONFIG: OnceLock<Arc<HindsightConfig>>` set at startup; tests
  construct configs explicitly (no global in tests — pass `Arc<HindsightConfig>`).

Key defaults to get right early (from `config.py`): `port=8888`, embedding dim `384`,
`embeddings_local_model="BAAI/bge-small-en-v1.5"`, `reranker_local_model="hindsight-ai/hs-rerank-1"`,
`retain_chunk_size=3000` chars, `reranker_max_candidates=300`, `graph_seed_min_similarity=0.3`,
`semantic_link_min_similarity=0.7`, `consolidation_dedup_threshold=0.97`,
`reflect_max_iterations=10`, recall budgets low/mid/high = 100/300/1000,
adaptive ratios 0.025/0.075/0.25 clamped [20, 2000], `recency_alpha=0.2`,
`tokenizer_encoding="o200k_base"`, `llm_provider="openai"`.

### 5.2 Hierarchical (per-bank) config

Port `config_resolver.py`. Resolution: **global (env) → tenant overrides (extension hook) →
bank overrides (`banks.config` JSONB)**. Only the 68 `_CONFIGURABLE_FIELDS` may be
overridden:

```
mcp_enabled_tools mcp_server_instructions session_document session_thoughts
session_drop_saved_turns session_index_tool_output audit_log_enabled store_document_text
default_timezone retain_chunk_size retain_structured_chunk_size retain_extraction_mode
retain_mission retain_custom_instructions retain_default_strategy retain_strategies
retain_chunk_batch_size retain_max_attachments_per_chunk entity_labels
entities_allow_free_form enable_text_search enable_temporal_retrieval
enable_graph_retrieval enable_reranking enable_observations enable_auto_consolidation
consolidation_use_decision_model consolidation_llm_batch_size
consolidation_llm_parallelism consolidation_max_memories_per_round
consolidation_source_facts_max_tokens consolidation_source_facts_max_tokens_per_observation
observations_mission max_observations_per_scope observation_scope_limits
default_observation_scopes consolidation_strategies mental_model_min_refresh_interval_seconds
page_default_trigger reflect_mission reflect_use_decision_model
mental_model_refresh_use_decision_model mental_model_delta_use_decision_model
reflect_source_facts_max_tokens reflect_default_options recall_include_chunks
recall_prefer_observations recall_decision_model_prune recall_decision_model_dedup
recall_max_tokens recall_chunks_max_tokens recall_budget_function recall_budget_fixed_low
recall_budget_fixed_mid recall_budget_fixed_high recall_budget_adaptive_low
recall_budget_adaptive_mid recall_budget_adaptive_high recall_budget_min recall_budget_max
disposition_skepticism disposition_literalism disposition_empathy
llm_gemini_safety_settings memory_defense knowledge_banks reflect_kb_search_media_types
reflect_kb_search_apply_tags
```

Implementation sketch (no reflection needed):

```rust
// Atomic config persistence is the narrow boundary used by this resolver.
pub struct ConfigResolver { /* global config, bank store, tenant hook, row cache */ }
impl ConfigResolver {
    /// Apply typed tenant and bank overrides over the shared defaults.
    pub async fn resolve(&self, bank: &str, ctx: &RequestContext) -> Result<Arc<HindsightConfig>>;
    pub async fn get_bank_config(&self, bank, ctx) -> Result<BankConfigView>;   // {config, overrides}; secrets filtered
    pub async fn validate_updates(&self, bank, updates: Map<String,Value>, ctx) -> Result<Map<String,Value>>;
    pub async fn update(&self, bank, updates, ctx) -> Result<BankConfigView>;   // creates bank if missing
    pub async fn reset(&self, bank, ctx) -> Result<()>;
}
pub const CONFIGURABLE_FIELDS: &[&str] = /* generated by config_fields! from the `bank` rows (§5.1) */;
```

Validation rules to port (each is a small fn in `config_resolver.py`): unknown key → 400,
type mismatch → 400, recall budget bounds (`min ≤ max`, ratios in (0,1]), dispositions in
1..=5, `consolidation_strategies` shape (doc 08 §6), `page_default_trigger` and
`reflect_default_options` against their request models, retain strategy chunking
(`apply_strategy`). Writes are refused when `enable_bank_config_api=false` (reads always ok).
Strictly decode incoming patch fields before opening the write transaction. Re-read
the current row and validate cross-field constraints inside the transaction. Use the
same projected configuration for the response. Preserve legacy stored aliases and
values on reads, and let a top-level JSON null clear a bank override.

Cache parsed, positive bank rows by PostgreSQL schema and bank. Concurrent reads of
a missing entry share a load. Updates and resets invalidate only the affected key.
In-flight reads keep their detached cache slot, which prevents them from replacing a
newer cached row. Engine reads use a five-second default TTL (D-040), configurable
with `HINDSIGHT_API_BANK_INFO_CACHE_TTL_SECONDS`. A zero TTL disables caching.
Config API views and tenant hooks read fresh values.

Legacy columns: `banks.disposition` (JSONB) and `banks.mission` predate config. Bank profile
reads merge them: config override wins, else column, else default (port
`get_bank_profile`). `reflect_mission` ≡ `banks.mission`.

### 5.3 Named retain strategies

`retain_strategies` (JSON map name → partial config) + `retain_default_strategy`; a retain
item's `strategy` picks one; `apply_strategy` overlays it on the resolved config for that
item only (`config_resolver.py::apply_strategy`).

## 6. Prompts

- Directory `prompts/` at workspace root, one file per prompt constant, named
  `<area>__<python_constant>.txt` (e.g. `retain__concise_guidelines.txt`).
- Loaded with `include_str!` into `pub const`s in the owning engine module. Run
  `python3 scripts/golden/prompts.py` to regenerate both the assets and bindings
  from the pinned Python submodule. CI checks the generated files byte-for-byte.
- Python composes prompts with `str.format` and f-strings. Use `str::replace("{name}", v)`
  in the same order; watch for doubled braces `{{ }}` in Python templates (literal braces)
  — convert them to single braces in the `.txt` file and never pass those through
  `format!`.
- `prompt_utils.py` helpers (`default_language_section`, `escape_for_prompt`,
  `output_language_directive`) are ported once in `hs_core::prompt`.

## 7. Tokens

`hs_core::tokens`:

```rust
pub fn count(text: &str) -> usize;                 // encoding from config, default o200k_base
pub fn truncate(text: &str, max_tokens: usize) -> &str;
```

Enable `o200k_base` (default) and `cl100k_base` in `tiktoken`. `count` skips
the token-ID vector, and truncation measures the prefix from token byte lengths
before checking UTF-8 boundaries and the resulting token budget. All token
budgets use this module. Golden fixtures generated from Python cover 20 multilingual
strings and truncation at Unicode boundaries.

## 8. Time helpers

`hs_core::time` uses `jiff::Timestamp` for UTC instants and `jiff::civil::DateTime`
with `jiff::tz::TimeZone` for bank-local input. `utc_now()` returns a `Timestamp`.
`parse_iso` accepts `Z`, explicit offsets, and naive timestamps. Naive timestamps
use the bank timezone, with the same DST gap and fold handling as Python's
`ZoneInfo` default. The bundled IANA database is available as a fallback.
`parse_datetime_flexible` also accepts typed civil datetimes, zoned datetimes,
and instants. `format_readable_date` takes a `jiff::ZonedDateTime` and formats
the local month and year (`%B %Y`) for embedding text.

Use Croner's Jiff backend to validate page refresh schedules. SQLx timestamp
conversion belongs in `hs-store` (doc 02 §1).

## 9. Deliverables / done criteria

- Workspace compiles with all six crates (empty modules OK).
- `hindsight-admin config-docs --check` verifies `docs/configuration.md` and
  `.env.example`.
- `HindsightConfig::from_env()` loads P0 fields; unit tests for list/JSON/bool parsing,
  per-op LLM slot fallback, and `CONFIGURABLE_FIELDS` merge semantics (port
  `tests/test_hierarchical_config.py` cases).
- `RequestContext`, `Error`, domain types, `tokens`, `time`, `prompt` modules with tests.
- `prompts/` populated for retain, consolidation, reflect, and mental-model refresh.
  `python3 scripts/golden/prompts.py --check` verifies assets and bindings.
