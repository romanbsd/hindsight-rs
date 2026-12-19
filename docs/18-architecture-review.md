# 18 — Architecture review: what to improve in the port

Status: draft (2026-12-16). Three review passes over the full Python system. Adopted items
that change visible behaviour are registered in [doc 19](19-deviations.md). The Python
server grew incrementally; this records where that left waste, and what the Rust port
does about it. Items are tagged:

- **A — adopt.** Keeps the database, the HTTP/MCP contract and the rollback path to Python.
  Already folded into the spec named in the item.
- **B — measure first.** Promising, but changes cost/quality trade-offs. Benchmark at the
  W2 gate (§5) before adopting.
- **C — breaks compatibility.** Needs an explicit decision; not before the Python rollback
  path is retired.

Every claim below was checked against the Python source or the dumped schema
(`reference/schema.sql`). Numbers marked *measured* come from running the Python code;
all latency/throughput gains are **unmeasured estimates**.

## 1. Summary

| # | Item | Tag | Spec |
|---|---|---|---|
| A1 | Small banks without HNSW: default `VECTOR_INDEX_MIN_ROWS` ≈ 10 000 | A | 02 §3.2 |
| A2 | `LISTEN/NOTIFY` wake-up for the worker instead of 500 ms scans of every schema | A | 10 §2 |
| A3 | Parallel extract, **serial commit per bank** (advisory lock) — retires most race-repair code | A | 05 §5.4, 08 §3 |
| A4 | Consolidation: one batched SQL lookup per LLM batch instead of one recall per fact | A | 08 §4 |
| A5 | LLM trace writes off the request path (bounded batched writer) | A | 16 §4 |
| A6 | Config from one declarative table (macro) | A | 01 §5 |
| A7 | One request type per operation shared by HTTP and MCP | A | 11 §5, 12 §3 |
| A8 | No storage trait layer; concrete `PgStore` | A | 02 §5 |
| A9 | Model-error repairs isolated in a `normalize` step | A | 05 §4.3, 08 §4 |
| A10 | Webhook delivery rows carry `webhook_id`, not the secret | A | 10 §4 |
| A11 | Don't port Python event-loop workarounds | A | 00 non-goals |
| A12 | Recall hydration in one query (entities, chunks, source facts) | A | 06 §2 |
| A13 | One entity-lookup path: `pg_trgm` required, no whole-bank fallback | A | 05 §5.2 |
| A14 | Don't write `observation_sources` (Oracle-only; PG never used it) | A | 02 §3 |
| B1 | Drop redundant `memory_units` indexes | B | 02 §3 |
| B2 | Temporal links computed at query time (range scan) instead of stored | B | 05 §5.3, 06 §3.3 |
| B3 | Semantic links: query-time ANN from seeds vs stored kNN | B | 05 §5.3, 06 §3.2 |
| B4 | Cross-request rerank batching, int8 model, per-budget candidate cap | B | 04 §2, 06 §2 |
| B5 | Retain: pack small items into one extraction call | B | 05 §4 |
| B6 | Reflect: fold `response_schema` into the `done` call | B | 07 §3 |
| C1 | `search_vector` as a generated column | C | 02 §3.1 |
| C2 | Row-level tenancy instead of schema per tenant | C | 13 |
| C3 | Behaviour-visible default changes (trace detail, refresh mode, refresh floor) | C | 16, 09 |

## 2. Pass 1 findings

### A1. Per-bank partial HNSW indexes do not scale with bank count

Each bank gets three partial HNSW indexes on the shared `memory_units` table
(`vector_index_health.py`), created eagerly at bank creation (`VECTOR_INDEX_MIN_ROWS=0`).
10 000 banks → 30 000 indexes on one table. The planner loads every index of the relation
and tests each partial-index predicate on every query against `memory_units`, so planning
cost grows linearly with bank count; bank creation also runs DDL.

**Change:** default `VECTOR_INDEX_MIN_ROWS` to ~10 000 (tunable). Below it, semantic
search is an exact scan through `idx_memory_units_bank_fact_type` (bank_id, fact_type) —
exact recall and faster than HNSW at that size. The `vector_index_maintenance` task builds
the partial index `CONCURRENTLY` when a bank crosses the threshold. Python already
supports this mode, so the DB stays compatible. Verify the cut-over point with the W2
benchmark (§5).

### A2. Worker polls every tenant schema every 500 ms

`claim_batch` runs an EXISTS scan per tenant schema per poll, so idle load is
O(schemas × 2/s). **Change:** enqueue also runs `pg_notify('hs_work', '<schema>')`;
workers hold a `sqlx::PgListener`, claim on notification for that schema, and keep a slow
fallback poll (5 s) for lost notifications and retry timers (`next_retry_at`). Python
workers still poll and keep working.

### A3. Concurrency repair code is a symptom of concurrent writers per bank

Python accumulated checks that exist only because two writers can commit to the same bank
at once: `_chunks_moved_since_plan` (delta retain), `ConcurrentAppendConflict` deferral,
`_sources_changed_since_read` (#4831), `bulk_reassert_entities` (#2662 prune race),
lock-order sorting of links, per-scope advisory locks in consolidation.

**Change:** split every writer into a slow, lock-free phase (LLM, embeddings, ANN reads)
and a short commit phase run under `pg_advisory_xact_lock(hash('bank:' || bank_id))`.
Commits take milliseconds while extraction takes seconds, so throughput per bank is
practically unchanged. Inside the lock, a writer re-reads only the version marker it
planned against (document `content_hash`, the facts' `updated_at`) and re-plans if it
moved — one uniform check instead of five bespoke ones. Cross-process safe, so a Python
worker and a Rust worker can't interleave as long as both take the lock (Python doesn't;
during mixed deployment the Rust-side rechecks of the version marker still catch it).

### A4. Consolidation fans out one full recall per fact

`_find_related_observations` calls `recall_async` once per fact (interleave fusion, no
cross-encoder, one connection each — #5590): a batch of 8 → 8 recalls with semantic,
BM25, graph and temporal arms plus source-fact hydration. Graph and temporal arms don't
help find a near-duplicate observation.

**Change:** one statement per batch: `unnest($fact_ids, $embeddings, $queries)` with
`LATERAL` semantic (top k) and BM25 (top k) over observations in the scope's tag set,
interleaved per fact in Rust (same "semantic #1 always shown" guarantee), then one
source-fact fetch for the union. Output shape identical to what the prompt builder needs.

### A5. LLM trace writes on the hot path

Every LLM/embedding/rerank/decision call writes a `llm_requests` row; default detail is
`full` with up to 50 000 chars per field, retention 1 day (`config.py`). **Change:** the
Rust writer is a bounded `mpsc` + batched multi-row INSERT off the request path, dropping
and counting on overflow. Default detail stays `full` for parity (see C3).

### A6. Config defined in four places per field

621 env vars; adding one field touches `ENV_*`, `DEFAULT_*`, the dataclass, `from_env`,
`_CONFIGURABLE_FIELDS`, docs and `.env.example`. **Change:** one `config_fields!` table row
per field: env name, type, default, `configurable` flag, doc line. The macro generates the
struct, env loading, the per-bank allowlist, validation hooks and a generated
`configuration.md`/`.env.example` (checked in CI).

### A7. HTTP and MCP inputs drift

Python keeps a test to catch drift between `MentalModelTrigger` (HTTP) and
`MentalModelTriggerInput` (MCP). **Change:** one request struct per engine operation; HTTP
and MCP both deserialize into it (MCP variant derived with "all optional, unset vs null"
semantics via `Option<Option<T>>`).

### A8. Abstractions for dropped features

`DataAccessOps` (PG/Oracle dialects), `MemoriesExtension` (custom memory stores), five
text-search backends. **Change:** a concrete `PgStore`; the repo traits in doc 02 §5 are
only a module split for parallel work, with one implementation. Text search: `native` only
until someone needs another backend.

### A9. Model-specific repairs mixed into core logic

`_FactBatchResponse.to_actions` and retain's lenient parsing contain repairs for specific
models (missing `fact_id`s, invented observation ids, drifted keys). **Change:** a
`normalize` module per LLM-facing step converts raw JSON into clean domain types, with the
repairs as table-tested rules; core logic never sees raw model output.

## 3. Pass 2 findings

### A10. Webhook secrets copied into the operations queue

`WebhookManager.fire_event` puts the webhook's `secret` into every `webhook_delivery`
`task_payload`; the delivery handler reads it from there. Operations are kept forever by
default (`operation_retention_days = 0`), so every delivery ever made stores the secret
at rest, and secret rotation doesn't affect queued deliveries. **Change:** store
`webhook_id` (or `"global"`) in the payload and load the secret at delivery time. Rust
must still accept old rows that carry `secret` (read path only).

### A11. Python event-loop workarounds

Modules that exist to protect a single asyncio loop: `_cross_loop.py`, `_thread_limits.py`,
`loop_lag.py`, `loop_watchdog.py`, `api/gzip_offload.py`, `metrics_multiworker.py`,
`engine/background_writes.py`, `engine/permit_wait.py`, `profiling.py`. **Change:** not
ported. Tokio's multi-threaded runtime plus `spawn_blocking` for CPU work covers them;
`hindsight.event_loop.*` metrics map to tokio runtime metrics or are dropped (doc 16 §2).
Keep `engine/cache_affinity.py` (prompt-cache routing hints) — it's provider behaviour,
not runtime plumbing.

### A12. Recall hydration round trips

After ranking, Python fetches entities, chunks, source facts and attachments in separate
steps. **Change:** one hydration query per recall using `LATERAL`/`array_agg` over the
final id list (bounded by the token budget, so small), returning everything the response
needs.

### B5. Retain pays a large fixed prompt per chunk (*measured*)

With default config, the extraction call carries a 2 289-token system prompt plus a
915-token JSON schema (o200k, `_build_extraction_prompt_and_schema`), against a chunk of
≤3 000 chars (~600–750 tokens). About 80 % of input tokens are fixed overhead; providers
with automatic prefix caching discount but don't remove it. Agent workloads that retain one
message at a time pay it per message, because items are never packed together (one chunk =
one LLM call; `retain_chunk_batch_size` only sizes the streaming DB batches).

**Option:** pack several small items (≤ N tokens total) into one call with per-item
delimiters and per-item metadata blocks, then split facts back by item. Changes what the
model sees (cross-item causal relations, shared context), so evaluate with the AMB
benchmarks (`hindsight-system-evals`) before adopting. Cheaper variant: raise the default
chunk size and compare extraction quality.

### B6. Reflect structured output costs an extra LLM call

With `response_schema`, reflect finishes the text answer and then runs
`_generate_structured_output` — a second LLM call over the answer. **Option:** extend the
`done` tool schema with a `structured` field of the caller's schema so the final step
produces both. Measure quality on the structured-output stories; keep the two-step path as
fallback when the provider rejects the combined schema.

First Doc 07 pass: compared local `qwen4:35b-a3b-dflash2-nvfp4` at deterministic
settings on city/confidence, completed-task list, nested release and missing-budget
schemas. All combined replies were parseable, but only one of four prose answers
was identical to the answering-only turn; the task-list item casing also differed
between extraction paths. Combined calls took 69.5, 25.8, 45.1 and 45.6 seconds,
versus 59.6, 103.6, 103.6 and 89.2 seconds for the corresponding two-call runs
(local model timings include warm-up and variability). The combined schema is
not adopted, because the structured-output system contract keeps the answering
turn independent of the response schema.


## 3b. Pass 3 findings

### A13. Two entity-resolution strategies, one of them O(bank)

`EntityResolver` has a `trigram` path (one batched `unnest` + `LATERAL similarity()` query,
best `max_candidates` per mention) and a `full` path that loads **every entity and every
co-occurrence of the bank** into Python and matches there. `full` is the fallback when
`pg_trgm` is missing (#626) — on a large bank it reads the whole entity graph per retain.
**Change:** the Rust baseline migration creates `pg_trgm` (doc 02 §4), so there is one
path: trigram. Startup fails with a clear message if the extension can't be created.

### A14. `observation_sources` is dead weight on Postgres

`PostgreSQLOps.uses_observation_sources_table` returns `False`: on PG, evidence lives in
`memory_units.source_memory_ids` (GIN-indexed array) and the junction table is
Oracle-only. **Change:** the Rust server never reads or writes it; the table stays in the
baseline schema for compatibility.

### C3 (extended). Refresh storms under steady traffic

`mental_model_min_refresh_interval_seconds` defaults to 0, and a model with
`refresh_after_consolidation` is refreshed after every consolidation round. Under steady
retain traffic, consolidation runs continuously, so each such model is rebuilt continuously
(one pending + one running, thanks to dedupe — test 33) — each rebuild a full reflect loop
with up to 10 LLM calls in the default `full` mode. Recommend in deployment docs:
`min_refresh_interval_seconds` ≈ 300 and `trigger.mode = delta` for large models. Not a
default change: both are visible behaviour.

## 4. Measure-first details

- **B1 indexes.** `memory_units` has 18 secondary indexes plus HNSW. Candidates:
  `idx_memory_units_bank_id` (prefix of 9 composites), `idx_memory_units_fact_type`
  (4 values, cross-bank), `idx_memory_units_event_date` (cross-bank, no `bank_id`). Check
  `pg_stat_user_indexes.idx_scan` on a production database; dropping is safe for Python.
- **B2 temporal links.** Up to 20 per unit, both directions, a pure function of dates;
  used by temporal spreading (`recall.py` L649). Equivalent range query over
  `(bank_id, fact_type, COALESCE(occurred_start, mentioned_at, occurred_end))`. Python did
  the same for entity links. Rollback impact: Python sees fewer temporal links for units
  written by Rust — degraded spreading, no errors.
- **B3 semantic links.** Retain runs two ANN passes per unit (Phase 1 and Phase 3) to store
  20–50 neighbours. Alternative: ANN probes from ≤20 seeds at query time. Trades retain
  cost and `memory_links` size against recall latency.
- **B4 rerank.** Up to 300 pairs per recall through the local cross-encoder. Batch
  concurrent requests into one ONNX run (collect ≤5 ms), try an int8 export, cap
  candidates per budget. Gate on ranking parity (Spearman vs Python on the golden set).

## 5. Benchmark gate (end of W2)

Run on a seeded database (1 k banks × 1 k units, 10 banks × 100 k units) with the stub
LLM: recall p50/p95 per budget, retain throughput, planning time of the semantic query vs
number of banks, `memory_units` + `memory_links` size per 1 k units. Decide A1 threshold
and B1–B4 from these numbers; record results here.

### Temporal range query on PostgreSQL 18

Compared the `COALESCE` range predicate with three disjoint ranges on PostgreSQL
18.7 with pgvector. The disposable database held both bank distributions above,
with 384-dimensional vectors and fact types cycled per bank. For unit number `n`,
the seed time was 1 January 2025 plus `(37 * n) mod 525600` minutes. The seed used
that time for the start when `n mod 5 < 3`, time plus one day for the mention
when `n mod 5 != 4`, and time plus two days for the end.

Each query requested the top 100 world facts by cosine similarity, with a zero
similarity floor and windows starting on 1 January 2025 UTC. Figures are median
execution times and shared blocks touched over nine measured runs per form
after one warm-up, using alternating `EXPLAIN (ANALYZE, BUFFERS, TIMING OFF)`
runs with JIT disabled.

| Units in bank | Window | COALESCE ms | Split ms | COALESCE blocks | Split blocks |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 1 day | 0.068 | 0.026 | 253 | 16 |
| 1,000 | 30 days | 0.436 | 0.485 | 253 | 265 |
| 1,000 | 365 days | 0.436 | 0.480 | 253 | 265 |
| 100,000 | 1 day | 60.586 | 0.142 | 25,029 | 61 |
| 100,000 | 30 days | 62.777 | 5.212 | 25,029 | 2,214 |
| 100,000 | 365 days | 112.572 | 70.306 | 25,029 | 25,401 |

The ordered IDs and scores matched in all six cases. The split uses the existing
indexes on start, mention, and end, and adds under 0.05 ms in the two wider
windows on the small bank. Adopt the split for its benefit on large banks.
These are local SQL timings. The end-to-end W2 benchmark remains pending.

## 6. Compatibility-breaking items (C)

- **C1 generated `search_vector`.** Removes six writers (insert, edit, restore,
  consolidation, import, sessions). Python writes the column explicitly and would fail
  against a generated column → only after rollback support ends.
- **C2 row-level tenancy.** `tenant_id` + RLS would remove per-schema migrations, schema
  scans and cross-schema helper functions. Large break; changes the tenant-extension
  contract. Not for v1.
- **C3 defaults.** `llm_trace_detail = metadata` (no prompt bodies stored) and mental-model
  `trigger.mode = delta` would cut DB writes and LLM cost, but both are visible behaviour
  (the `/llm-requests` API, OpenAPI default `mode=full`). Recommend them in deployment docs
  instead of changing defaults.
