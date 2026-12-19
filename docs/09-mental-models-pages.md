# 09 — Mental models, pages, directives (`hs-engine::mental_models`)

Phase W3 (CRUD, full refresh, triggers), W4 (delta refresh, pages tree, history). Two
agents: (a) CRUD + search + pages tree + directives (mostly store A7 + HTTP), (b) refresh
pipeline (full + delta). Depends on reflect (07).

Python references: `hindsight-docs/docs/developer/{mental-models,pages}.mdx`,
`engine/memory_engine.py` (`create_mental_model` L19343, `_execute_mental_model_refresh`
L19708, `refresh_mental_model` L20669, `_handle_refresh_mental_model` L5269, page index
L19088–19270), `engine/mental_model_refresh.py` (refresh report models),
`engine/reflect/{structured_doc,delta_ops,retractions}.py`, `reflect/prompts.py`
(`build_structured_delta_prompt` L1733, `build_structured_retraction_prompt` L1940,
`build_mental_model_refresh_context` L1661), `engine/page_markdown.py`,
`engine/directives/`, `engine/maintenance.py` (cron triggers).

## 1. Model

`mental_models` row: `id` (user-supplied or generated slug/uuid), `name`, `source_query`,
`content` (markdown), `structured_content` (jsonb document: headings + blocks with stable
ids), `tags`, `max_tokens` (2048), `trigger` jsonb, `subtype`
(structural/emergent/pinned/learned), `embedding` (name + content), generated
`search_vector`, refresh bookkeeping (`last_refreshed_at`, `last_memory_seen_at`,
`last_full_refreshed_at`, `last_refresh_failed_at`), `reflect_response` jsonb (based_on etc.).
`is_stale` (response) = memories in scope updated after `last_memory_seen_at`
(or the legacy `last_refreshed_at`) or retracted memory-backed citations. Uses the
index-only tag clause, doc 02 §7, and the same scoped store check for Reflect (D-082, D-088).

Trigger fields (all optional): `budget`, `mode` (`full`|`delta`), `refresh_after_consolidation`,
`refresh_cron`, `full_refresh_cron`, `min_refresh_interval_seconds`, `fact_types`,
`exclude_mental_models`, `exclude_mental_model_ids`, `tags_match`, `tag_groups`,
`include_chunks`, `recall_max_tokens`, `recall_chunks_max_tokens`,
`reflect_search_observations_max_tokens`, `reflect_search_observations_include_entities`,
`response_schema`, `keep_trace`. Bank config `page_default_trigger` is merged at creation.

## 2. CRUD & search

- Create → row with empty content → enqueue `refresh_mental_model` op (doc 10); response
  carries `operation_id`.
- Update (name/source_query/tags/max_tokens/trigger) → re-embed; changing `source_query`
  forces next refresh to `full`.
- `POST …/refresh` (async op), `POST …/dry-run-refresh` (runs pipeline, persists nothing,
  returns the refresh report), `POST …/clear` (empty content, recompute embedding),
  `GET …/history` (`mental_model_history`).
- `GET /mental-models/search`: vector + native PostgreSQL lexical ranking over name/content (D-089) (used by reflect's
  `search_mental_models` tool too), tag-filtered.
- Reads may be gated/recorded by extension hooks (`_gate_mental_model_read`) — P1.

## 3. Refresh pipeline (`_execute_mental_model_refresh`, writes nothing)

1. Resolve scope: model tags + trigger tags_match/tag_groups.
2. Mode: requested (`mode` arg › trigger.mode › `full`). Delta requires existing
   content and unchanged source_query (legacy Markdown is split into stable blocks, D-087); else fall back to full with a recorded
   `mode_fallback_reason`.
3. Snapshot bound: only memories with `updated_at ≤ cutoff` (`_mental_model_refresh_cutoff`)
   so a concurrent retain doesn't half-appear.
4. **Full**: run reflect (doc 07) with `answer_as_document=true`, query = `source_query`,
   context = `build_mental_model_refresh_context`, budget = trigger budget or
   `DEFAULT_MENTAL_MODEL_REFRESH_BUDGET` (not reflect's `low`), max_tokens = model's.
5. **Delta**: gather memories changed since `last_memory_seen_at`; if none → no-op;
   (P1: decision-model gate "does this change the document?"); LLM call with
   `build_structured_delta_prompt` returning `delta_ops` (insert/replace/delete block ops
   against block ids, `delta_ops.py`), then a retraction pass
   (`build_structured_retraction_prompt`, `retractions.py`) for removed facts; apply ops to
   `structured_content` → render markdown (`structured_doc.py`). Prompt sections budget-fit
   (`_fit_structured_delta_prompt_parts`).
6. Return run report (`mental_model_refresh.py` models).

`refresh_mental_model` then persists: content, structured_content, history row, embedding,
bookkeeping, `reflect_response`, trace if `keep_trace`; fires webhook
`mental_model.refreshed` (or refresh-failed) and audit. Operation-validator may reject a
draft → redraft with `rejection_feedback` (P1).

## 4. Triggers

- `refresh_after_consolidation` → consolidation's final round enqueues refreshes for
  models whose scope intersects consolidated tags (doc 08 §3).
- `refresh_cron` / `full_refresh_cron` → maintenance loop evaluates
  `public.mental_models_with_cron()` each minute; `croner` with its Jiff backend for parsing and next-fire calculation;
  respect `min_refresh_interval_seconds` (bank `mental_model_min_refresh_interval_seconds`,
  default 0 — see doc 18 C3 for the recommended production value); dedupe with pending ops.

## 5. Pages (knowledge pages tree)

Pages are mental models with `is_page=true` placed in `knowledge_pages` (folders and pages,
`parent_id`, ordering). Endpoints `/pages/*` and legacy aliases `/knowledge-base/*` (same
handlers): tree, folders CRUD, pages CRUD, node move/delete, search, export (markdown zip
via `page_markdown.py`; `zip` crate). Writes check tag scope of the subtree
(`_require_page_subtree_writable`). Page index for search (`_index_page`,
`reconcile_page_index`). P1 overall; tree + CRUD first.

## 6. Directives

`directives` table: `name`, `content`, `priority`, `is_active`, `tags`. CRUD endpoints;
consumed by reflect (doc 07 §2) and by mental-model refresh. Tag scoping uses the same
tag semantics (doc 02 §7). P0 (small).

## 7. Tests

- Unit: delta op application on structured docs (port `tests/test_delta_ops*.py`,
  `test_structured_doc*.py`), markdown rendering golden files.
- Integration with MockLlm: create → refresh op → content set; delta refresh no-op when
  nothing changed; cron trigger enqueues once.
- System stories: `*mental_model*`, `*page*`, `*directive*` (doc 17).

## 8. Rust engine implementation

- `hs-engine::mental_models` exposes typed model/directive/page mutations, page tree and search,
  bounded Markdown/ZIP export, history and clear (D-089).
- Full and incremental refresh share a read-only executor and report. Full Reflect Markdown is
  canonicalized into v2 sections and stable blocks. Delta/retraction operations use a native Rig
  output schema and bounded correction; prompt fitting keeps the document and removed evidence
  complete. The database cutoff, watermark, optimistic model guard, claim guard and atomic
  checkpoint support safe retries (D-087).
- `reconcile_mental_model_refreshes_at` evaluates scoped schedules, prioritizes full refresh,
  respects minimum intervals and coalesces work with consolidation/deletion scheduling (D-088).
  `run_queued_mental_model_refresh` returns a durable completion or a deferral deadline for Doc 10.
- The HTTP aliases and external read/write extension hooks are scheduled in Docs 11 and 13.
  The P1 decision/validator model and redraft hooks are recorded in D-087. Search and export
  implementation differences are recorded in D-089.

Integration coverage uses `tests/mental_model_crud.rs` and the `mental_models` submodule of
`tests/reflect.rs` (PostgreSQL 18 and a loopback mock provider). The former exercises scoped
writes, history, tree mutations, directive visibility, export and exact Reflect freshness.
The latter exercises queued full refresh and checkpoint replay, scoped no-op, delta edits,
failed refresh preservation, partial and complete retractions, cron deduplication, manual
full-mode upgrades, schema output validation and full regeneration after source-query edits.

### Performance and shared implementation

- Packed-page freshness and event-driven automatic refreshes read narrow model metadata,
  group identical scope predicates within the PostgreSQL bind limit, and batch missing citation checks. A Boolean freshness
  check needs only the newest matching fact; the refresh snapshot retains its cutoff and
  watermark, bounded by possible writers and independent of autovacuum (D-082, D-087, D-088).
- Queued refreshes omit the preview diff and preview-only copies, and request raw traces only
  when retained. Metadata-only outcomes leave document, structure and embedding columns out
  of the update. Direct and dry-run reports keep their existing representation. Queued commits
  return a compact receipt; model updates use explicit field mutations and a UUID revision guard
  advanced on every write by migration 0002, including writes from Python. Full fallback after
  grounding retraction uses the original refresh snapshot and cutoff (D-087).
- Trigger settings are decoded once per refresh or scheduling decision. Schema preparation is
  cached across Reflect and refresh; stable block ID allocation, grounding merges and prompt
  fitting reuse intermediate work. Fitting reuses tokenizer-safe prefixes at decreasing limits.
  Cron evaluates bounded per-bank batches and uses indexed operation identities plus legacy
  NULL-key payload checks (D-088).
- The page tree reuses a borrowed index per snapshot; mutations load only the source and destination
  subtrees. Search hits project only their 280-character excerpt. Export builds its index from
  scoped metadata and streams documents and histories in bounded batches from a single repeatable-read
  snapshot, with the remaining byte budget. ZIP entries are emitted directly in the same order (D-089).

Paired release-mode measurements using Rust 1.100.1, PostgreSQL 18.7 and synthetic
fixtures produced identical outputs for the compared implementations.

| Fixture | Previous path | Optimized path |
|---|---:|---:|
| Scoped freshness, 160 models across 40 scopes | 65.85 ms | 10.42 ms |
| Grounding merge, 6,000 previous and 6,000 incoming facts | 1,637.45 ms | 4.56 ms |
| Duplicate document identifiers, 3,000 allocations | 418.97 ms | 0.80 ms |
| Fact prompt preparation, 800 facts and six fitting passes, warm tokenizer | 11.25 ms | 4.67 ms |

The freshness comparison uses the previous per-model lookup pattern and the same scoped
freshness semantics. The grounding comparison includes construction of the typed evidence
and tests the same output order. These are single paired runs on bounded synthetic workloads,
so their ratios describe the measured operations rather than end-to-end refresh latency.

The integration suite also checks long history ordering and page boundaries, metadata-only
refresh preservation, and queued refresh trace retention when enabled.

Second-pass paired release measurements on PostgreSQL 18.7 and Rust 1.100.1 used 64 models
with roughly 32 KiB of Unicode document content, grounded responses, and eight 18 KiB history
entries per model. Outputs and ordering matched for the compared payloads; the ZIP bytes also
matched. The adopted paths were remeasured twice on the migrated schema after validation, with
no concurrent builds; each revision comparison alternated paths over 256 locked reads. The
rejected search experiment records its original paired measurements.

| Fixture | Previous path | Candidate | Decision |
|---|---:|---:|---|
| Optimistic model guard, 256 locked reads (two runs) | 34.54–41.63 ms | 12.09–13.45 ms | Adopt internal UUID revision (D-087) |
| Export, 64 pages and 512 history entries | 12.78–13.54 ms | 8.19–8.59 ms | Adopt bounded snapshot batches |
| 11.60 MB rendered ZIP | 9.86–10.14 ms | 9.16–9.94 ms | Stream entries and avoid a second full bundle |
| Reflect ranking, 64 pages, 200-token budget | 12.86 ms | 17.12 ms | Retain full-content ranking read |
| Reflect ranking, 64 pages, 100,000-token budget | 13.42 ms | 34.20 ms | Retain full-content ranking read |
| Prompt truncation, 800 Unicode facts and five descending caps | 8.21–11.07 ms | 5.21–6.81 ms | Adopt cached safe prefixes |

The rejected Reflect candidate ranked in a single read-only snapshot, fetched the entire first
page and an 8,192-character prefix of each later large page, proved exact 200-token snippets
using the existing tokenizer-safe cut, and hydrated a complete page only when its prefix was
insufficient. Packed content, snippet character counts, identities, relevance and order matched.
The additional database operations and prefix processing regressed latency at both tested
budgets. Current ranking remains the single full-content projection. Benchmarks of the retained
paths are available as `benchmark_doc09_page_payloads` and `benchmark_cached_fact_truncation`.

### Third optimization pass

- Revisioned planning inputs contain only fields required to edit or refresh a model. Refresh
  reads its grounding and structured output but leaves historical traces, embeddings and lexical
  indexes in PostgreSQL. CRUD omits grounding and output. The bank incarnation and revision are
  captured together. A failure patches the stored response object without transferring its trace.
- Refresh reuses its resolved bank configuration and fuzzy tag scope for nested Reflect, uses a
  typed claimed task and commit outcome, shares delta and retraction application, and moves fresh
  evidence while borrowing old evidence until the persisted document needs it (D-087).
- Migration 0003 adds an internal stored normalized memory-citation UUID array. Freshness queries
  first compare scoped memory watermarks and fetch citation arrays only for unresolved models.
  Equivalent exact storage predicates share a query despite different tag order. Deletion sweeps
  retain historical reconciliation, including derived observations invalidated by a deletion (D-088).
- Models are created by insert-only writes; shared history capture compares document mutations
  in PostgreSQL. Scoped history retrieval distinguishes a missing page from an empty history in
  a single statement. Simple folder edits authorize their subtree once under the bank lock.
- The export index authorizes identities in a single repeatable-read snapshot. Follow-up batches
  reuse that visibility decision and stream individual history rows into the final log, avoiding
  an intermediate history vector while preserving ZIP bytes and entry order (D-089).

Paired third-pass release measurements used Rust 1.100.1 and PostgreSQL 18.7. Each
comparison asserted equal result identities, output ordering or serialized operation/content
as applicable. The citation projection and index trials used PostgreSQL statements over
1,500 synthetic models with approximately 40 cites each, including older missing citations.

| Fixture | Previous path | Candidate | Decision |
|---|---:|---:|---|
| Eager citation projection, 1,500 models | 33.50–34.40 ms | 4.40–4.55 ms | Adopt cached normalized UUIDs |
| 75 models still requiring citation checks after 1,425 known stale | 33.50–34.40 ms eager | 0.49–0.57 ms projected metadata + deferred UUID arrays | Adopt deferred extraction |
| Complete missing-citation sweep, normalized arrays | 63.09–75.50 ms | 70.32–81.47 ms indexed new-deletion + historical recovery | Keep complete batched reconciliation |
| Semantically equivalent tags, 360 scope permutations | 23.70 ms (360 groups) | 0.53 ms (one group) | Adopt canonical scope ordering |
| 64-page export, 512 history rows | 20.39–20.47 ms | 18.56–18.63 ms | Adopt incremental rows |
| Typed delta JSON, 700 operations | 1.09–1.10 ms | 0.54–0.55 ms | Adopt direct typed parse with legacy fallback |
| Sparse citation removal, 5,000 blocks / 50 retractions | 6.04–7.45 ms | 2.26–2.56 ms | Avoid copying unaffected blocks |

The indexed new-deletion-only query found 25 of the 45 affected models in 0.40 ms.
Including the earlier missing citations restored parity but eliminated the speed advantage.
No GIN citation index was introduced. Storing normalized UUIDs adds computation when the
response is written and avoids repeating JSON traversal in every freshness sweep. The
migration was also applied to a populated synthetic legacy table and verified after a direct
SQL update. The projection timings measure transfer of citation data, independent of
subsequent fact lookups; `scripts/benchmark-mental-model-citations.sql` reproduces the
projection and index comparisons in an isolated transaction. The scope and export comparisons include the relevant database
queries. The delta operation parser retains legacy recovery and validation, and the
retraction cleanup retains legacy marker handling for parity.

### Fourth optimization pass

- Page export establishes the bank and tree inside the same read-only repeatable-read transaction
  as the index and history. The complete-page compatibility readers consume the shared row stream,
  preserving caller order and byte accounting. The archive index borrows visible tree nodes (D-089).
- Cron discovery and locked revalidation share the same full-versus-regular eligibility function.
  CRUD and refresh share bank-incarnation and model-revision guards, preserving the claim check
  and lock order for queued commits. Scope-group presence checks avoid copying the group tree.
- Automatic jobs receive only scheduling metadata when the SQL deadline predicate forecasts a
  deferral. Rust decodes the complete trigger and checks the deadline again, loading fresh planning
  inputs if the deadline passes during validation. Ready queued plans omit old grounding until
  an edit or retraction needs it. That read checks both the model revision and bank incarnation.
  No-op queued commits reconstruct the response in PostgreSQL while preserving the array-valued
  legacy evidence groups and the same trace and structured-output semantics (D-087).
- Delta retraction processing partitions prior evidence once and preserves its previous order.
  Markdown splitting uses one fence-aware line traversal with the original stable identifier
  allocation and rendering rules (D-087).

The migration 0003 write benchmark applies the actual migration to one of two equal tables,
compares the same updates against both primary-key-indexed tables, and checks the generated
UUID arrays and response JSON for equality. It uses 600 rows with 40 cited memories each;
three alternating 100-row update batches run inside a rolled-back transaction. The table
below measures statement execution and excludes commit/fsync latency.

| Update | Without generated citations | With migration 0003 |
|---|---:|---:|
| Timestamp only | 0.28–1.99 ms | 0.80–1.73 ms |
| Failure metadata in response | 18.42–18.79 ms | 55.73–56.37 ms |
| No-op response replacement | 18.69–19.26 ms | 55.70–56.18 ms |
| Changed citation | 16.27–17.09 ms | 48.65–52.12 ms |

Response writes have approximately 0.32–0.38 ms additional work per model in this fixture.
PostgreSQL recomputes the stored citation array when the response column is written. The
measured read-side gains, including complete historical reconciliation, favor retaining the
stored generated column and its automatic coverage of legacy clients' writes. Reproduce
these measurements with `scripts/benchmark-mental-model-citation-writes.sql` on PostgreSQL 18.

All five performance candidates were compared with the previous path under Rust 1.100.1 and
PostgreSQL 18.7. The fixtures checked complete model evidence, revisions, operation summaries,
structured document identities, rendered content and affected model IDs as applicable. The
refresh fixture used 64 documents of approximately 32 KiB with 32 grounded facts containing
approximately 1,200 text bytes each. Three paired runs of three samples exhibited substantial
write-latency variation; the table reports all nine paired medians for refresh planning/writes
and the final quiet three-sample ranges for parsing and delta application. Citation results
report the quiet comparison of 75 and 1,500 models against the existing Rust-batched path.

| Fixture | Previous path | Candidate | Decision |
|---|---:|---:|---|
| Refresh planning, 64 deferred jobs | 12.53 ms median | 8.65 ms median | Adopt conditional single-read projection |
| Refresh planning, 64 ready jobs | 12.53 ms median | 11.08 ms median without old grounding | Load old grounding only when needed |
| Old grounding hydration, 64 ready edits | Included in eager planning | 11.91 ms median additional read | Accept extra read for edits that require old evidence |
| 64 no-op response writes | 235.37 ms median | 230.70 ms median | Adopt DB preservation for reduced payload; write latency was mixed |
| Complete citation reconciliation, 75 models | 4.31–9.94 ms | 4.58–6.21 ms | Retain batched reconciliation |
| Complete citation reconciliation, 1,500 models | 20.77–34.12 ms | 23.91–58.71 ms | Retain batched reconciliation |
| 10 replacements, 30 document edits | 22.93–23.98 ms | 25.16–25.24 ms indexed | Retain linear ID lookup |
| 700 replacements, 30 document edits | 35.17–36.03 ms | 42.28–44.52 ms indexed | Retain linear ID lookup |
| 600 sections, 20 Markdown parses | 49.86–50.79 ms | 42.17–42.44 ms | Adopt single-pass parsing |

The initial two-read scheduling candidate improved deferrals but increased ready-job planning
from 9.35–11.54 ms to 14.46–15.78 ms for 64 models. The retained query chooses its projection
within one statement, avoiding that unconditional round trip. The previous eager read is
still used for direct refresh reports. For queued no-ops, the new projection and database-side
response update avoid transferring roughly 2.34 MiB of fact text alone in each direction
across the 64-model fixture. The median paired response-write latency ratio was 1.008; the
benefit is the smaller transfer and avoidance of Rust evidence reconstruction, with no
repeatable write-time improvement. Queued edits requiring the old evidence pay for a
revision-checked follow-up read. The set-based citation candidate found the same two and 45
retracted models, respectively, but its larger-batch query exhibited variable latency. The
replacement-heavy indexed delta experiment retained all document IDs and operation reports,
but the index construction cost exceeded the saved scans on the tested documents. The
production delta dispatcher therefore retains its original lookup. The rejected implementations
remain in test-only benchmarks. The paired comparisons are available via `benchmark_doc09_page_payloads`,
`benchmark_setwise_reconciliation`, `benchmark_indexed_delta_application`, and
`benchmark_single_pass_markdown`.
