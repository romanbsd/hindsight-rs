# 02 — Storage (`hs-store`)

Phase: W0 (pool, migrations, baseline) → W1 (repositories in §5).
The storage target is PostgreSQL 18 with pgvector (D-014, D-015).

Python references: `alembic/versions/*` (129 migrations), `migrations.py`,
`engine/memories/base.py` (the store interface, 5k lines), `engine/memories/postgres.py`,
`engine/memories/pg/*.py`, `engine/db/ops_postgresql.py`, `engine/sql/postgresql.py`,
`engine/search/tags.py`, `_vector_index.py`, `engine/vector_index_health.py`,
`engine/schema.py`. Authoritative DDL: `docs/reference/schema.sql`.

## 1. Crates

| Crate | Use |
|---|---|
| `sqlx` 0.8 (`postgres`, `runtime-tokio`, `tls-rustls`, `uuid`, `time`, `json`, `migrate`, `macros`) | Pool, queries, migrations. |
| `pgvector` 0.4 (`sqlx`, `halfvec`) | `Vector` / `HalfVector` bind & decode. |

Domain timestamps are `jiff::Timestamp`. At the SQLx 0.8 boundary, use
`time::OffsetDateTime` for PostgreSQL `timestamptz`. Convert through Unix
nanoseconds with checked constructors in both directions. Keep that adapter
inside `hs-store`. Use `PgFactType` to bind and decode the existing `fact_type`
text column.

Use runtime-checked `sqlx::query` and `query_as` so the workspace builds offline without
a PostgreSQL server. Integration tests exercise the queries on PostgreSQL 18.
Dynamic SQL (tag filters, optional arms) is built
with `sqlx::QueryBuilder<Postgres>`; never `format!` user values into SQL. Identifiers
(schema names, per-bank index names) go through one `quote_ident()` helper.

## 2. Connection & multi-tenancy

- One `PgPool` sized by `HINDSIGHT_API_DB_POOL_*`. Connection acquisition retries
  transient failures. PostgreSQL applies the lower nonzero configured command or
  statement timeout (D-023).
- Tenancy = **one PostgreSQL schema per tenant**; `public` when single-tenant. Every query is
  schema-qualified using `ctx.schema` (Python `fq_table()` in `engine/schema.py`). Do **not**
  rely on `SET search_path` per request (poolers break it). Store API takes a
  `Schema(&str)` (validated identifier) on every call: `store.units(schema)`.
- Cross-schema discovery functions live only in `public`
  (`banks_needing_consolidation()`, `mental_models_with_cron()`,
  `schemas_with_expired_operations(int)`, `schemas_with_expired_rows(...)`,
  `banks_with_attachments_in_window(...)`) — used by worker/maintenance (doc 10).

The optional `READ_DATABASE_URL` and `READ_DB_POOL_MIN_SIZE` / `READ_DB_POOL_MAX_SIZE` configure a second pool for semantic, lexical, graph and temporal candidate retrieval. The primary remains authoritative for authorization, filtering hydrated results, source hydration, migrations and mutations (D-113). A lagging replica may temporarily omit new candidates. Both pools share session setup and an overall acquisition deadline.

## 3. Schema

Exact DDL is in `reference/schema.sql` (33 tables, 86 explicit indexes, and 29
foreign keys with `ON DELETE CASCADE`). Some bank-scoped tables have no direct
foreign key to `banks`; bank deletion handles them explicitly. Summary:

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
| `observation_history` | observation versions | doc 08 |
| `observation_sources` | Oracle-only evidence junction, absent from the pinned PostgreSQL dump. Preserve any pre-existing copy without consulting it. Evidence lives in `memory_units.source_memory_ids` (doc 18 A14, D-057). | |
| `mental_models` | standing documents (+ pages). `subtype` ∈ structural/emergent/pinned/learned, `trigger` jsonb, `structured_content` jsonb, generated `search_vector` | doc 09 |
| `mental_model_history` | content history | |
| `knowledge_pages` | folder/page tree (`kind` folder\|page, `mental_model_id`) | doc 09 |
| `directives` | hard rules for reflect | |
| `async_operations` | task queue + status (`pending/processing/completed/failed/cancelled`), `task_payload` jsonb, `worker_id`, `claimed_at`, `retry_count`, `next_retry_at`, `serialization_key`, `result_metadata` | doc 10 |
| `document_delete_runs`, `document_delete_targets`, `document_delete_evidence` | Native operation-scoped bulk-delete selection, progress and distinct evidence (D-104), cascade with the owning operation | doc 14 |
| `webhooks` | per-bank or global (bank_id NULL) subscriptions; `http_config` jsonb | doc 10 |
| `audit_log`, `llm_requests` | observability rows | doc 16 |
| `bank_stats_cache` | cached counters | |
| `attachments`, `file_storage` | inline attachments and blobs (`file_storage` = default PG blob backend) | doc 14 |
| `sessions`, `session_turns`, `session_moments` | P2 | doc 15 |
| `kb_documents`, `kb_passages`, `kb_passage_vectors`, `kb_staged_*` | P2 knowledge banks | doc 15 |
| `learnings`, `pinned_reflections` | legacy names (renamed to mental models); keep tables untouched | |

`memory_units` carries 18 secondary indexes plus the per-bank HNSW, so every insert
maintains ~20 indexes. Three look redundant (`idx_memory_units_bank_id`,
`idx_memory_units_fact_type`, `idx_memory_units_event_date`); dropping them is deferred to
the W2 benchmark gate (doc 18 B1). The baseline keeps them.

### 3.1 Write-path invariants

- `memory_units.search_vector` is **written by the application**, not a trigger:
  `to_tsvector('<lang>'::regconfig, COALESCE(text,'') || ' ' || COALESCE(context,'') || ' ' || COALESCE(text_signals,''))`
  with `<lang>` = `text_search_extension_native_language` (default `english`).
  Observations use `text` only. Port `pg_search_vector_expr` (`engine/db/ops_postgresql.py:71`)
  as one function returning the SQL fragment per backend (P0: `native` only).
- `mental_models.search_vector` is a GENERATED column — never write it.
- Embedding column dimension `D` (default 384) must equal the embedder's dimension
  for both `memory_units` and `mental_models`.
  Startup check (port `migrations.py::ensure_embedding_dimension`): equal → ok; differs and
  table empty → `ALTER COLUMN embedding TYPE vector(D)`; differs with data → fail with
  guidance to run `hindsight-admin reembed`.
  Resizing an empty mental-model table drops its vector HNSW index above 2,000 dimensions
  and restores it when returning to the supported HNSW range.

### 3.2 Vector indexes (per bank)

No global HNSW on `memory_units`. Large banks get **three partial HNSW indexes**, one per
fact type: `CREATE INDEX … ON memory_units USING hnsw (embedding vector_cosine_ops)
WHERE fact_type = '<t>' AND bank_id = '<bank>'`, named from `banks.internal_id`
(`engine/vector_index_health.py::_bank_index_name`), dropped on bank delete.

**Rust default differs from Python (D-020, doc 18 A1):** `HINDSIGHT_API_VECTOR_INDEX_MIN_ROWS`
defaults to **10 000** (Python: 0 = eager at bank creation). Partial indexes are one per
bank per fact type on one table; the planner checks every one on every `memory_units`
query, so eager creation makes planning cost grow with bank count. Below the threshold,
semantic search is an exact scan over `idx_memory_units_bank_fact_type`; at or above it the
`vector_index_maintenance` task (doc 10) builds the indexes with `CREATE INDEX
CONCURRENTLY`. Maintenance also reclaims compatible partial indexes below half the configured threshold (D-020), including after a bank clear. The eager mode keeps its indexes. The semantic
SQL is identical in both modes — the planner picks the index when it exists. The W2 benchmark retained the 10,000-row default per bank and fact type (doc 18 §5).
The cutoff remains configurable for deployments with different retrieval requirements.
One eligibility query checks the affected fact types and any in-flight maintenance
for the bank. The shared operation enqueue sends the notification on commit.
ANN query tuning: `SET LOCAL hnsw.ef_search = min(recall_budget, 1000)` and
`hnsw.iterative_scan` and `hnsw.max_scan_tuples` when enabled
(`_vector_index.py::ann_search_tuning_settings`). Embeddings wider than pgvector's
2,000-dimension limit for HNSW use exact search at any row count (D-020).

## 4. Migrations

- Tool: `sqlx::migrate!("../../migrations")`, run during storage startup by API and worker
  and by
  `hindsight-admin run-db-migration [--schema S]`.
  The migration transaction uses the Python `_get_schema_lock_id` key and a
  schema-qualified SQLx ledger. The optional migration URL bypasses poolers.
- `migrations/0001_baseline.sql` = `reference/schema.sql` with: extension creation moved to
  a bootstrap step (`CREATE EXTENSION IF NOT EXISTS vector; pg_trgm; btree_gin` in `public`, D-039),
  `public.` qualifiers removed (so it can run per tenant schema with `search_path` set
  **inside the migration transaction only**), cross-schema functions applied only when the
  target schema is `public`.
- **Adopting a Python-created database**: if `<schema>.alembic_version` exists:
  - version = `d8f3b1a6c2e9` (or any revision listed in `migrations/alembic_compat.txt`)
    and `_sqlx_migrations` missing → insert the baseline row into `_sqlx_migrations`
    (checksum of 0001) without executing it;
  - any other version → refuse to start: "database is at Alembic revision X; run the
    Python `hindsight-admin run-db-migration` to head `d8f3b1a6c2e9` first".
  - Keep `alembic_version` untouched on adoption so a rollback to Python remains possible
    until a Rust migration > 0001 runs. Fresh Rust schemas record the equivalent Alembic head.
  Migration `0002_mental_model_revision.sql` adds the internal `mental_models.hs_revision` UUID
  and a before-update trigger in every tenant schema (D-087). Python clients can continue to
  read and write ordinary model columns; the revision is omitted from API payloads. Apply the
  migration before using the optimized mental-model operations. Migration `0003_mental_model_citations.sql` adds the
  stored generated `mental_models.hs_citation_ids` UUID array and a tenant-local immutable
  extractor (D-088). This follows writes from all clients and normalizes legacy UUID spellings;
  the internal column is excluded from API output. Response writes recompute the citation array.
  Doc 09 records paired PostgreSQL 18 measurements of the read savings and the write overhead.
  Migration `0004_worker_claim_indexes.sql` indexes the effective bank-scoped serialization key
  (including legacy null-key consolidation operations) and restricts the worker-ID index
  to processing operations (D-090). Operation rows and their historical ownership fields are
  preserved. Doc 10 records claim, recovery and write-cost measurements.
  Migration 0005 adds a bank-scoped document ordering index and a partial webhook-delivery
  history index on the existing task payload webhook ID (D-098). Migration 0006 adds
  bank-scoped default memory and entity ordering indexes. Doc 11 records
  the read savings, write overhead and index sizes. Migration 0007 adds a partial
  bank/model index for ranked knowledge-page lookup (D-098). Doc 12 records
  the bounded lookup and index measurements.
  Migration 0008 adds operation-scoped bulk-document-delete recovery state (D-104). Migration 0009 adds the bank-independent cloud file cleanup queue (D-115).
  Delete progress, remaining target IDs and distinct evidence commit with each
  deletion batch. Evidence and target rows are released at completion; deleting
  the operation also removes its checkpoint. Doc 14 records the write cost.
- New schema changes after baseline: plain sqlx migrations `NNNN_description.sql`.
  A tenant's ledger prevents reapplying committed migrations. Use idempotent statements
  where appropriate. The baseline deliberately fails on conflicts with an unrecognized
  partially initialized schema.

## 5. Store API (concrete `PgStore`)

One concrete `PgStore` (doc 18 A8, D-050).
The groups below are **modules** (`hs-store/src/{banks,documents,units,…}.rs`, each an
`impl PgStore` block) so agents work in separate files; the `trait` blocks below only
document the W0-frozen signatures. All methods are `async`, take `&Schema` for tenant-scoped
work, and return `hs_core::Result`. Engine tests use PostgreSQL 18 with pgvector.

**Per-bank commit lock (doc 18 A3).** Every write path (retain Phase 2, delta/append,
consolidation apply, curation, deletes, imports) commits through one helper:
```rust
/// Runs the body in a transaction holding `pg_advisory_xact_lock(hashtext('bank:'||schema||':'||bank))`.
/// `Ok` (also through an early `return`) commits; `Err` or cancellation rolls back.
/// Keep the body short: no LLM/embedding/HTTP calls inside.
bank_commit!(store, schema, bank, async |tx| { ... }).await
```
The macro expands to `begin_bank_commit` and `finish_bank_commit` around an ordinary
`async` block, so callers' futures are `Send` and run on the multithreaded runtime.
Inside, the caller re-reads the version marker it planned against (document
`content_hash`, the source facts' `updated_at`) and returns `Error::Replan` if it moved; the
caller re-plans (bounded retries). This replaces Python's bespoke rechecks
(`_chunks_moved_since_plan`, `ConcurrentAppendConflict`, `_sources_changed_since_read`,
`bulk_reassert_entities`) and link lock-ordering. Reads never take the lock.

Retain plans use the document's content hash and update timestamp. Independent
fact deletions and chunk replacements advance that timestamp under the same
bank lock so concurrent retain cannot commit stale retained identities
(D-066). Fact insertion can prepare IDs and shared per-item payload projections
outside the lock, then bind resolved entity IDs within the write transaction.

Group A1 — banks & config
```rust
trait BankRepo {
  async fn get_bank(&self, s:&Schema, bank:&str) -> Result<Option<Bank>>;
  async fn ensure_bank(&self, s, bank, defaults:&BankDefaults) -> Result<(Bank, bool /*created*/)>; // creates vector indexes when threshold is zero
  async fn list_banks(&self, s, page:Page, filter:BankListFilter) -> Result<Paged<BankSummary>>;
  async fn update_bank(&self, s, bank, patch:BankPatch) -> Result<Bank>;
  async fn delete_bank(&self, s, bank) -> Result<u64>;                  // rows removed; cascade + drop per-bank indexes
  async fn clear_bank_memories(&self, s, bank, fact_type:Option<FactType>, auto_consolidation:bool) -> Result<(u64, Vec<String>)>; // count, retired file keys
  async fn get_config_overrides(&self, s, bank) -> Result<Map<String,Value>>;
  async fn set_config_overrides(&self, s, bank, m:&Map<String,Value>) -> Result<()>;
  async fn resolve_alias(&self, s, id:&str) -> Result<Option<String>>;
  async fn bank_stats(&self, s, bank) -> Result<BankStats>;            // node/link counts by type, pending ops
}
```
Group A2 — documents & chunks: `upsert_document`, `get_document`, `list_documents(filters,
page)`, `delete_document` (returns affected unit ids for invalidation), `get_chunks_for_document`,
`get_chunk`, `replace_chunks`, `document_chunk_hashes`.

Group A3 — memory units (retain write path)
```rust
trait UnitRepo {
  /// Single transaction: insert units (unnest bulk insert incl. search_vector expr),
  /// unit_entities, links; returns ids in input order. Port PostgreSQLOps.insert_facts_batch.
  async fn insert_facts_batch(&self, tx:&mut PgTx, s, bank, facts:&[NewUnit]) -> Result<Vec<MemoryId>>;
  async fn insert_links(&self, tx, s, links:&[NewLink]) -> Result<()>;   // ON CONFLICT DO NOTHING, D-056
  async fn get_units(&self, s, bank, ids:&[MemoryId]) -> Result<Vec<MemoryUnit>>;
  async fn list_units(&self, s, bank, q:&UnitListQuery) -> Result<Paged<MemoryUnit>>;
  async fn update_unit(&self, s, bank, id, edit:&UnitEdit) -> Result<MemoryUnit>; // archives old row
  async fn delete_units(&self, s, bank, ids) -> Result<DeleteOutcome>;
  async fn semantic_neighbors(&self, s, bank, emb:&[f32], fact_type, k, min_sim, exclude:&[MemoryId]) -> Result<Vec<(MemoryId,f32)>>;
  async fn temporal_neighbors(&self, s, bank, at:Timestamp, window_hours, k) -> Result<Vec<(MemoryId,Timestamp)>>;
}
```
The fact batch validates document, chunk and entity references before writing any rows.
Facts and entity postings are inserted by one statement within the caller's transaction.

Group A4 — entities: `find_entity_candidates(names, min_trgm_sim)` (pg_trgm `similarity()`
on `lower(canonical_name)`, non-label only), `cooccurrences(entity_ids)`,
`insert_entities`, `bump_entity_stats`, `upsert_cooccurrences`, `list_entities`,
`get_entity`, `entity_graph`.

Group A5 — recall arms (doc 06): `semantic_bm25_combined(...)`,
`temporal_candidates(...)`, `link_expansion(...)`, and role-aware
`hydrate_response(...)` returning streamed response fields, entity identities, source
facts and attachments and delivering unique chunks to the caller's consumer
(D-055, doc 18 A12). Its inline and batched chunk modes share lazy ranked chunk
enumeration; batched reads use one read-only repeatable-read snapshot and stop
when the caller's chunk budget is exhausted. Large bounded provenance requests
read source-role text first and use the caller's selection to fetch the remaining
payload fields only for surviving source IDs, in the same snapshot. Return the
selection and its truncation flag to the engine. Overlapping observation
memberships share role expansion and may share entity and attachment lookups
through materialized member projections before aggregating per root. Ordinary
result-only requests directly look up the requested IDs. The established full-field
`hydrate_results(ids, include)` API uses the same relation query builder.
The retrieval arms follow `engine/memories/pg/recall.py` and `link_expansion.py`.
Combined recall binds the query embedding and keyword expression once. Keyword-only
recall runs without an explicit transaction. The temporal query uses disjoint
date ranges that preserve first-non-null precedence (doc 18 §5); recall batches overlap
pools and temporal neighbor queries across fact types. Hydration projects narrow
ranking fields first, streaming the rows with optional chunk byte-length hints for selecting the
hydration strategy, and fetches requested relations according to each fact's final
role. Use `recall_embeddings` for decision deduplication and `get_units` for complete
stored facts including embeddings and search vectors.

Group A6 — consolidation & observations (doc 08): `unconsolidated_units(bank, scopes, limit)`,
`observations_for_scope`, `insert_observation`, `update_observation` (+history row),
`delete_observations`, `mark_consolidated(ids)`, `reset_consolidation(ids)`,
`observation_scopes(bank, page)`.

Group A7 — mental models, pages, directives (doc 09).

Reflect (doc 07) uses streaming `fold_search_reflect_mental_models` and
`fold_reflect_pages_demand` for narrow, tag-filtered page payloads, without
vectors or stored structured response content. `fold_reflect_pages` handles
batches of up to four IDs eagerly. Longer direct reads use a read-only
repeatable-read snapshot: the first four requested positions and texts up to
32 KiB are eager. Eager rows and exhausted nonempty omissions are streamed.
Other content is fetched while the consumer needs it in an adaptive four-,
eight- or sixteen-page window; empty pages always retain their full contents. `reflect_tool_state` combines
page eligibility and required freshness hints, skipping unavailable tools.
`reflect_sources_bounded` loads visible fact payloads and distinct source
prefixes in a read-only repeatable-read snapshot (usually three statements).
For each source kind, the first eight distinct sources and texts no larger than
1,024 bytes are probed eagerly. Later needed prefixes are fetched in ordered
batches of up to eight. Once the token allowance is zero, no additional text
reads are needed. It completes a needed source when its prefix cannot prove exact tokenizer
coverage. Sources of at least 2 MiB with at most 1,000 tokens left and a
tokenizer-safe cut may receive a single 262,144-character probe before the
full-read fallback. Both initial and completion reads stream
source rows directly into the shared snapshot, attaching prefix completeness to each distinct source and returning
per-memory packed byte ranges over the shared snapshot. A completely tokenized
source reuses its exact token count while it fits the remaining allowance.
After every packed endpoint is known, unused text suffixes are released. The public bounded
expansion view exposes packed text and source metadata;
full-text completion can batch up to four eligible keys when the previous
completion leaves more than half the remaining budget, excluding large
sources from speculative full-text prefetch. Page folds, large source
tokenization and large tool-result projection use the engine's bounded CPU workers when available, preserving
snapshot and row order. Both the memory and its document must satisfy the scoped tag predicate, and chunks must
match the visible document. Only document-depth expansion transfers document
text (D-082, D-084).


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
Exact matching on a nullable array yields false for a nonempty scope, including
inside `NOT`. This matches the Python in-memory evaluator (D-041).

## 8. Done criteria

- Baseline migration applies to empty DB and produces a `pg_dump -s` identical (modulo
  ordering/`_sqlx_migrations`) to `reference/schema.sql` — CI test.
- Adoption path tested: start Python image → run migrations → start Rust server against it.
- Per-group repository tests on PostgreSQL 18 with pgvector. CI provisions
  `pgvector/pgvector:pg18` and uses a separate schema per test. Run the live suite
  locally on a disposable database with
  `HINDSIGHT_STORAGE_TEST_URL=... cargo test -p hs-store --test storage -- --ignored`.
- Tag-filter property test passes.
- `bank_commit!`: two concurrent committers on one bank serialize (second observes
  the first's writes); different banks don't block each other; a `Replan` is returned when
  the version marker moved.
- Vector index threshold: a bank below `VECTOR_INDEX_MIN_ROWS` has no partial index and
  semantic search still returns exact results; crossing it enqueues
  `vector_index_maintenance`.
