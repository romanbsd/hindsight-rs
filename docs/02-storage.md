# 02 — Storage (`hs-store`)

Phase: W0 (pool, migrations, baseline, trait skeleton) → W1 (repositories, one agent per
group in §5, parallelizable).

Python references: `alembic/versions/*` (129 migrations), `migrations.py`,
`engine/memories/base.py` (the store interface, 5k lines), `engine/memories/postgres.py`,
`engine/memories/pg/*.py`, `engine/db/ops_postgresql.py`, `engine/sql/postgresql.py`,
`engine/search/tags.py`, `_vector_index.py`, `engine/vector_index_health.py`,
`engine/schema.py`. Authoritative DDL: `docs/reference/schema.sql`.

## 1. Crates

| Crate | Use |
|---|---|
| `sqlx` 0.8 (`postgres`, `runtime-tokio`, `tls-rustls`, `uuid`, `chrono`, `json`, `migrate`, `macros`) | Pool, queries, migrations. |
| `pgvector` 0.4 (`sqlx`) | `Vector` / `HalfVector` bind & decode. |
| `moka` (future) | Small caches (bank existence, aliases). |

Use `sqlx::query_as::<_, Row>(SQL)` with SQL in `const` strings for most queries; use
`query!` macros only where the offline cache (`.sqlx/`, `cargo sqlx prepare`) is set up
in CI — decide in W0 and stay consistent. Dynamic SQL (tag filters, optional arms) is built
with `sqlx::QueryBuilder<Postgres>`; never `format!` user values into SQL. Identifiers
(schema names, per-bank index names) go through one `quote_ident()` helper.

## 2. Connection & multi-tenancy

- One `PgPool` (`max_connections` from `HINDSIGHT_API_DB_POOL_*`; see `engine/db/postgresql.py`
  for pool sizing, statement timeouts and the `acquire_with_retry` retry policy).
- Tenancy = **one PostgreSQL schema per tenant**; `public` when single-tenant. Every query is
  schema-qualified using `ctx.schema` (Python `fq_table()` in `engine/schema.py`). Do **not**
  rely on `SET search_path` per request (poolers break it). Store API takes a
  `Schema(&str)` (validated identifier) on every call: `store.units(schema)`.
- Cross-schema discovery functions live only in `public`
  (`banks_needing_consolidation()`, `mental_models_with_cron()`,
  `schemas_with_expired_operations(int)`, `schemas_with_expired_rows(...)`,
  `banks_with_attachments_in_window(...)`) — used by worker/maintenance (doc 10).

## 3. Schema

Exact DDL is in `reference/schema.sql` (33 tables, 85 indexes, 28 FKs all `ON DELETE
CASCADE` from `banks`). Summary of what each table is for:

| Table | Purpose | Notes |
|---|---|---|
| `banks` | bank row: `bank_id` PK text, `name`, `disposition` jsonb, `mission`, `config` jsonb (overrides), `internal_id` uuid (used in per-bank index names), `kind` (`memory`\|`knowledge`), `last_consolidated_at`, `mission_changed_at` | |
| `bank_aliases` | extra ids resolving to a bank (`is_primary`) | doc 14 |
| `documents` | (`id`,`bank_id`) PK; `original_text` (nullable when `store_document_text=false`), `content_hash`, `retain_params` jsonb, `tags`, file storage fields | |
| `chunks` | `chunk_id` PK = `"{bank}_{doc}_{idx}"`, `chunk_text`, `content_hash` | delta retain compares hashes |
| `memory_units` | facts + observations. `embedding vector(D)`, `search_vector tsvector`, `text_signals` (entity names etc. for BM25), temporal cols `event_date/occurred_start/occurred_end/mentioned_at`, `fact_type` CHECK, `proof_count`, `source_memory_ids uuid[]` (observations), `consolidated_at`, `consolidation_failed_at`, `observation_scopes` jsonb, `attachment_ids`, `edited_at` | central table |
| `invalidated_memory_units` | archive ("curation") of removed/edited units incl. old text, used for revert | doc 14 |
| `entities` | `canonical_name`, `entity_kind` (`regular`\|`label`), `mention_count`, `first_seen/last_seen` | trigram GIN on `lower(canonical_name)` for non-label |
| `unit_entities` | unit ↔ entity | |
| `entity_cooccurrences` | (`e1`<`e2`) counts | entity resolution scoring |
| `memory_links` | `from_unit_id`,`to_unit_id`,`link_type` CHECK, `entity_id`, `weight` ∈ [0,1] | graph arm |
| `graph_maintenance_queue`, `entity_maintenance_queue` | work queues after deletes | doc 10 |
| `observation_history`, `observation_sources` | observation versions / evidence | doc 08 |
| `mental_models` | standing documents (+ pages). `subtype` ∈ structural/emergent/pinned/learned, `trigger` jsonb, `structured_content` jsonb, generated `search_vector` | doc 09 |
| `mental_model_history`, `mental_model_versions` | content history | |
| `knowledge_pages` | folder/page tree (`kind` folder\|page, `mental_model_id`) | doc 09 |
| `directives` | hard rules for reflect | |
| `async_operations` | task queue + status (`pending/processing/completed/failed/cancelled`), `task_payload` jsonb, `worker_id`, `claimed_at`, `retry_count`, `next_retry_at`, `serialization_key`, `result_metadata` | doc 10 |
| `webhooks` | per-bank or global (bank_id NULL) subscriptions; `http_config` jsonb | doc 10 |
| `audit_log`, `llm_requests` | observability rows | doc 16 |
| `bank_stats_cache` | cached counters | |
| `attachments`, `document_attachments`, `file_storage` | inline attachments and blobs (`file_storage` = default PG blob backend) | doc 14 |
| `sessions`, `session_turns`, `session_moments` | P2 | doc 15 |
| `kb_documents`, `kb_passages`, `kb_passage_vectors`, `kb_staged_*` | P2 knowledge banks | doc 15 |
| `learnings`, `pinned_reflections` | legacy names (renamed to mental models); keep tables untouched | |

### 3.1 Write-path invariants

- `memory_units.search_vector` is **written by the application**, not a trigger:
  `to_tsvector('<lang>'::regconfig, COALESCE(text,'') || ' ' || COALESCE(context,'') || ' ' || COALESCE(text_signals,''))`
  with `<lang>` = `text_search_extension_native_language` (default `english`).
  Observations use `text` only. Port `pg_search_vector_expr` (`engine/db/ops_postgresql.py:71`)
  as one function returning the SQL fragment per backend (P0: `native` only).
- `mental_models.search_vector` is a GENERATED column — never write it.
- Embedding column dimension `D` (default 384) must equal the embedder's dimension.
  Startup check (port `migrations.py::ensure_embedding_dimension`): equal → ok; differs and
  table empty → `ALTER COLUMN embedding TYPE vector(D)`; differs with data → fail with
  guidance to run `hindsight-admin reembed`.

### 3.2 Vector indexes (per bank)

No global HNSW on `memory_units`. Each bank gets **three partial HNSW indexes**, one per
fact type: `CREATE INDEX … ON memory_units USING hnsw (embedding vector_cosine_ops)
WHERE fact_type = '<t>' AND bank_id = '<bank>'`, named from `banks.internal_id`
(`engine/vector_index_health.py::_bank_index_name`). With
`HINDSIGHT_API_VECTOR_INDEX_MIN_ROWS=0` (default) they are created in the bank-create
transaction and dropped on bank delete. Non-zero threshold → built lazily by the
`vector_index_maintenance` task with `CREATE INDEX CONCURRENTLY` (P1, doc 10).
ANN query tuning: `SET LOCAL hnsw.ef_search = min(recall_budget, 1000)` and
`hnsw.iterative_scan` when enabled (`_vector_index.py::ann_search_tuning_settings`).

## 4. Migrations

- Tool: `sqlx::migrate!("../../migrations")`, run at startup by API and worker (guarded by
  `pg_advisory_lock(hash(schema))`, port `_get_schema_lock_id`) and by
  `hindsight-admin run-db-migration [--schema S]`.
- `migrations/0001_baseline.sql` = `reference/schema.sql` with: extension creation moved to
  a bootstrap step (`CREATE EXTENSION IF NOT EXISTS vector; pg_trgm; btree_gin` in `public`),
  `public.` qualifiers removed (so it can run per tenant schema with `search_path` set
  **inside the migration transaction only**), cross-schema functions applied only when the
  target schema is `public`.
- **Adopting a Python-created database**: if `<schema>.alembic_version` exists:
  - version = `d8f3b1a6c2e9` (or any revision listed in `migrations/alembic_compat.txt`)
    and `_sqlx_migrations` missing → insert the baseline row into `_sqlx_migrations`
    (checksum of 0001) without executing it;
  - any other version → refuse to start: "database is at Alembic revision X; run the
    Python `hindsight-admin run-db-migration` to head `d8f3b1a6c2e9` first".
  - Keep `alembic_version` untouched so a rollback to Python remains possible until a Rust
    migration > 0001 runs. Document this in the release notes.
- New schema changes after baseline: plain sqlx migrations `NNNN_description.sql`.
  Every migration must be idempotent (`IF NOT EXISTS`) because it may run per tenant schema.

## 5. Store API (trait + PG impl)

One trait per aggregate keeps parallel work conflict-free. All methods are `async`, take
`&Schema` and return `hs_core::Result`. Engine holds `Arc<PgStore>` which implements all
of them (a `trait Store: BankRepo + UnitRepo + … {}` umbrella). Signatures below are the
W0 freeze; bodies are W1.

Group A1 — banks & config
```rust
trait BankRepo {
  async fn get_bank(&self, s:&Schema, bank:&str) -> Result<Option<Bank>>;
  async fn ensure_bank(&self, s, bank, defaults:&BankDefaults) -> Result<(Bank, bool /*created*/)>; // also creates per-bank vector indexes
  async fn list_banks(&self, s, page:Page, filter:BankListFilter) -> Result<Paged<BankSummary>>;
  async fn update_bank(&self, s, bank, patch:BankPatch) -> Result<Bank>;
  async fn delete_bank(&self, s, bank) -> Result<()>;                   // cascade + drop per-bank indexes
  async fn clear_bank_memories(&self, s, bank, fact_type:Option<FactType>) -> Result<u64>;
  async fn get_config_overrides(&self, s, bank) -> Result<Map<String,Value>>;
  async fn set_config_overrides(&self, s, bank, m:&Map<String,Value>) -> Result<()>;
  async fn resolve_alias(&self, s, id:&str) -> Result<Option<String>>;
  async fn bank_stats(&self, s, bank) -> Result<BankStats>;            // node/link counts by type, pending ops
}
```
Group A2 — documents & chunks: `upsert_document`, `get_document`, `list_documents(filters,
page)`, `delete_document(s)` (returns affected unit ids for invalidation), `get_chunks_for_document`,
`get_chunk`, `replace_chunks`, `document_chunk_hashes`.

Group A3 — memory units (retain write path)
```rust
trait UnitRepo {
  /// Single transaction: insert units (unnest bulk insert incl. search_vector expr),
  /// unit_entities, links; returns ids in input order. Port PostgreSQLOps.insert_facts_batch.
  async fn insert_facts_batch(&self, tx:&mut PgTx, s, bank, facts:&[NewUnit]) -> Result<Vec<MemoryId>>;
  async fn insert_links(&self, tx, s, links:&[NewLink]) -> Result<()>;   // sorted by lock-order key, ON CONFLICT DO NOTHING
  async fn get_units(&self, s, bank, ids:&[MemoryId]) -> Result<Vec<MemoryUnit>>;
  async fn list_units(&self, s, bank, q:&UnitListQuery) -> Result<Paged<MemoryUnit>>;
  async fn update_unit(&self, s, bank, id, edit:&UnitEdit) -> Result<MemoryUnit>; // archives old row
  async fn delete_units(&self, s, bank, ids) -> Result<DeleteOutcome>;
  async fn semantic_neighbors(&self, s, bank, emb:&[f32], fact_type, k, min_sim, exclude:&[MemoryId]) -> Result<Vec<(MemoryId,f32)>>;
  async fn temporal_neighbors(&self, s, bank, at:DateTime<Utc>, window_hours, k) -> Result<Vec<(MemoryId,DateTime<Utc>)>>;
}
```
Group A4 — entities: `find_entity_candidates(names, min_trgm_sim)` (pg_trgm `similarity()`
on `lower(canonical_name)`, non-label only), `cooccurrences(entity_ids)`,
`insert_entities`, `bump_entity_stats`, `upsert_cooccurrences`, `list_entities`,
`get_entity`, `entity_graph`.

Group A5 — recall arms (doc 06): `semantic_bm25_combined(...)`,
`temporal_candidates(...)`, `link_expansion(...)`, `fetch_chunks`, `fetch_entities_for_units`.
These mirror `engine/memories/pg/recall.py` and `link_expansion.py` one-to-one.

Group A6 — consolidation & observations (doc 08): `unconsolidated_units(bank, scopes, limit)`,
`observations_for_scope`, `insert_observation`, `update_observation` (+history row),
`delete_observations`, `mark_consolidated(ids)`, `reset_consolidation(ids)`,
`observation_scopes(bank, page)`.

Group A7 — mental models, pages, directives (doc 09).

Group A8 — operations & webhooks (doc 10): `insert_operation`, `claim_batch(…)`,
`complete/fail/cancel/retry`, `list_operations`, webhook CRUD + delivery rows.

Group A9 — observability (doc 16): `insert_audit`, `insert_llm_request` (fire-and-forget
batched writer), retention deletes.

## 6. Text search

`HINDSIGHT_API_TEXT_SEARCH_EXTENSION`: P0 implements `native` only (`tsvector` +
`ts_rank_cd`, query built from `tokenize_query` + `bm25_term_selection.py` term selection,
joined with `|`). Keep a `TextSearchBackend` enum with the other four variants returning
`Error::BadRequest("not supported")` at startup until P2. Query-side SQL comes from
`engine/sql/postgresql.py::text_search_score/order`.

## 7. Tag filtering (shared, used by recall, reflect, lists, consolidation, directives)

Port `engine/search/tags.py` exactly — it defines visibility semantics:

| mode | SQL on `tags` column (param `$t`) | untagged rows visible? |
|---|---|---|
| `any` | `(tags IS NULL OR tags = '{}' OR tags && $t)` | yes |
| `all` | `(tags IS NULL OR tags = '{}' OR tags @> $t)` | yes |
| `any_strict` | `tags IS NOT NULL AND tags != '{}' AND tags && $t` | no |
| `all_strict` | `tags IS NOT NULL AND tags != '{}' AND tags @> $t` | no |
| `exact` | `(tags @> $t AND tags <@ $t)`; empty `$t` → `(tags IS NULL OR tags = '{}')` | only if `$t` empty |

"Untagged" means `tags IS NULL OR tags = '{}'`. Empty/absent `tags` = **no filter** in
every mode except `exact`, where it selects only untagged rows (the global scope).
Verified against `_parse_tags_match` / `build_tags_where_clause` (Python wins on conflict). `tag_groups` compile
recursively to `(... AND ...)`, `(... OR ...)`, `NOT (...)` with leaf semantics as above
(`_build_group_clause`). Also port the in-memory evaluators (`filter_results_by_tags`,
`tags_satisfy_groups`) — they must agree with the SQL; add a property test that generates
random tag sets/groups and checks SQL == in-memory on a real PG.

## 8. Done criteria

- Baseline migration applies to empty DB and produces a `pg_dump -s` identical (modulo
  ordering/`_sqlx_migrations`) to `reference/schema.sql` — CI test.
- Adoption path tested: start Python image → run migrations → start Rust server against it.
- Per-group repository tests on testcontainers `pgvector/pgvector:pg17`.
- Tag-filter property test passes.
