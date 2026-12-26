# 18 — Architecture review: what to improve in the port

Status: architecture review and measured gate. Three initial review passes over the full Python system. Adopted items
that change visible behaviour are registered in [doc 19](19-deviations.md). The Python
server grew incrementally; this records where that left waste, and what the Rust port
does about it. Items are tagged:

- **A — adopt.** Keeps the database, the HTTP/MCP contract and the rollback path to Python.
  Already folded into the spec named in the item.
- **B — measure first.** Promising, with cost/quality trade-offs. The W2 gate (§5)
  records the measured decisions.
- **C — breaks compatibility.** Needs an explicit decision; not before the Python rollback
  path is retired.

The initial architecture findings were checked against the Python source or the dumped
schema (`reference/schema.sql`). Section 5 records actual Rust, PostgreSQL, and
model measurements; qualitative gains elsewhere remain design expectations.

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

**Change:** default `VECTOR_INDEX_MIN_ROWS` to 10 000 rows per bank and fact type (tunable, D-020). Below it, semantic
search is an exact scan through `idx_memory_units_bank_fact_type` (bank_id, fact_type) —
exact nearest-neighbor results with no per-bank HNSW planning overhead. The `vector_index_maintenance` task builds
the affected partial index `CONCURRENTLY` when a fact type crosses the threshold. Python already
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

### B5. Retain pays a large fixed prompt per chunk (*measured*, D-074)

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

### B6. Reflect structured output costs an extra LLM call (D-075)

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
Oracle-only. **Change:** the Rust server never reads or writes it; the table is absent from the pinned PostgreSQL dump. Any pre-existing copy is left
untouched for compatibility (D-057).

### C3 (extended). Refresh storms under steady traffic

`mental_model_min_refresh_interval_seconds` defaults to 0, and a model with
`refresh_after_consolidation` is refreshed after every consolidation round. Under steady
retain traffic, consolidation runs continuously, so each such model is rebuilt continuously
(one pending + one running, thanks to dedupe — test 33) — each rebuild a full reflect loop
with up to 10 LLM calls in the default `full` mode. Recommend in deployment docs:
`min_refresh_interval_seconds` ≈ 300 and `trigger.mode = delta` for large models. Not a
default change: both are visible behaviour.

## 4. Measure-first details

- **B1 indexes (D-070).** `memory_units` has 18 secondary indexes plus HNSW. Candidates:
  `idx_memory_units_bank_id` (prefix of 9 composites), `idx_memory_units_fact_type`
  (4 values, cross-bank), `idx_memory_units_event_date` (cross-bank, no `bank_id`). Check
  `pg_stat_user_indexes.idx_scan` on a production database; dropping is safe for Python.
- **B2 temporal links (D-071).** Up to 20 per unit, both directions, a pure function of dates;
  used by temporal spreading (`recall.py` L649). Equivalent range query over
  `(bank_id, fact_type, COALESCE(occurred_start, mentioned_at, occurred_end))`. Python did
  the same for entity links. Rollback impact: Python sees fewer temporal links for units
  written by Rust — degraded spreading, no errors.
- **B3 semantic links (D-072).** Retain runs two ANN passes per unit (Phase 1 and Phase 3) to store
  20–50 neighbours. Alternative: ANN probes from ≤20 seeds at query time. Trades retain
  cost and `memory_links` size against recall latency.
- **B4 rerank (D-073).** Up to 300 pairs per recall through the local cross-encoder. Batch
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
These are local SQL timings. The end-to-end gate below measures the full retrieval and retain paths.


### Reproducible architecture gate

The manual `Architecture benchmark` CI workflow uses a disposable PostgreSQL 18
instance, the frozen Python reference environment, Rust 1.100.1, and verified
public model assets. The same steps run locally. Start with an empty migrated
benchmark database, distinct from any production or acceptance database.

```sh
export HINDSIGHT_ARCH_BENCH_DATABASE_URL=postgresql://localhost/architecture_benchmark
HINDSIGHT_API_DATABASE_URL="$HINDSIGHT_ARCH_BENCH_DATABASE_URL" \
  cargo run --locked --release --bin hindsight-admin -- run-db-migration
psql "$HINDSIGHT_ARCH_BENCH_DATABASE_URL" -X -v ON_ERROR_STOP=1 \
  -f scripts/benchmark-architecture-seed.sql
python scripts/benchmark-architecture-db.py before-index
cargo bench --locked -p hs-engine --bench architecture
python scripts/benchmark-architecture-db.py after-index
```

Install `asyncpg` from the frozen Python reference environment. For local CPU
reranker measurements, use the reference `local-onnx` extra, the checksum-verified
model from `scripts/fetch-architecture-reranker.py`, and set
`HINDSIGHT_ARCH_RERANK_MODEL` and `ORT_DYLIB_PATH` as described in Doc 04.
`HINDSIGHT_ARCH_BENCH_SAMPLES` defaults to 15 recall samples per budget; the
`HINDSIGHT_ARCH_LOCAL_ONLY=1` mode runs just the model measurements. To compare a
further int8 graph, install `onnx==1.21.0` into a temporary Python environment,
run `scripts/benchmark-quantize-reranker.py --model <base-dir> --output <candidate-dir>`,
and set `HINDSIGHT_ARCH_QUANT_RERANK_MODEL` to the separate candidate directory.
The candidate applies dynamic weight quantization to MatMul operations. [ONNX Runtime quantization guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

The fixture is deliberately deterministic: 1,000 banks × 1,000 facts and ten banks ×
100,000 facts. It uses 384-dimensional dense vectors, recurring topical text,
three cyclical fact types, dates throughout a year, and four outgoing edges per
fact (two temporal and two semantic). The end-to-end benchmark calls the actual
`MemoryEngine` with a deterministic embedding implementation and local HTTP
fixtures for extraction and reranking. This isolates retrieval, serialization,
commit and indexing costs from remote provider latency. Real CPU models run in
the separate reranking portion.

Local measurements used macOS on an Apple Mac17,9 with 15 logical CPUs and
48 GiB RAM, Rust 1.100.1, PostgreSQL 18.7, pgvector 1.0.0, 128 MiB shared buffers,
and 64 MiB default maintenance memory. The seed and paired SQL helper use 256 MiB
maintenance memory for fixture/index construction. The full seed was committed,
all link endpoints and banks validated, and both tables analyzed before timing.

| Relation | Rows | Allocated bytes | Bytes per 1,000 facts |
|---|---:|---:|---:|
| `memory_units` | 2,000,000 | 5,222,555,648 | 2,611,278 |
| `memory_links` | 8,000,000 | 3,187,613,696 | 1,593,807 |

Sizes include indexes and PostgreSQL allocation, including space left by an
aborted early attempt at the larger link insert. These figures describe the
actual seeded database; a clean compacted fixture can use less disk space.

### Native recall and retain at the requested bank sizes (A1, D-020)

Each recall workload used eight topical queries, an explicit one-month temporal
window, a fixed 4,096-token response allowance, three warmups per budget and 15
measured requests. The large bank initially had no HNSW indexes. The native
maintenance entry point then built all three fact-type indexes on the same bank
before repeating the queries with unchanged data.

| Bank and retrieval mode | Low p50 / p95 | Mid p50 / p95 | High p50 / p95 |
|---|---:|---:|---:|
| 1,000 facts, exact | 22.256 / 33.791 ms | 21.444 / 26.622 ms | 21.332 / 22.136 ms |
| 100,000 facts, exact | 1,612.064 / 3,511.496 ms | 2,747.609 / 8,611.877 ms | 1,918.578 / 4,764.325 ms |
| 100,000 facts, HNSW | 1,578.427 / 3,239.682 ms | 1,755.668 / 3,802.667 ms | 2,822.719 / 7,071.113 ms |

The native semantic `ORDER BY embedding <=> query LIMIT 100` statement was also
measured independently with nine samples after warmup:

| Bank and retrieval mode | Planning p50 / p95 | Execution p50 / p95 |
|---|---:|---:|
| 1,000 facts, exact | 0.026 / 0.036 ms | 0.171 / 0.211 ms |
| 100,000 facts, exact | 0.125 / 0.372 ms | 93.052 / 95.819 ms |
| 100,000 facts, HNSW | 0.100 / 0.649 ms | 5.354 / 8.953 ms |

The isolated semantic query benefits substantially from HNSW. End-to-end gains
vary by budget because keyword, temporal, graph, reranking and response assembly
still run; PostgreSQL reported data-read and asynchronous-I/O waits during the
large-bank queries. Under the synthetic embedding distribution and stub reranker,
97 of the 240 exact top-ten results were also present after HNSW indexing across
24 topic/budget comparisons (minimum two of ten for an individual comparison).
This is an overlap observation on these artificial fixtures, not an AMB quality
score. In particular, a faster semantic statement is insufficient to infer a
uniform end-to-end latency or quality improvement.

Retain used one warmup followed by five timed batches of five documents/facts,
through the real streaming retain path including stored semantic and temporal
links. The large bank already had its three HNSW indexes.

| Bank | p50 batch | p95 batch | Facts per second |
|---|---:|---:|---:|
| 1,000 facts, exact | 67.033 ms | 88.884 ms | 71.057 |
| 100,000 facts, HNSW | 160.005 ms | 234.479 ms | 28.791 |

### A1. Partial-index planning cost

For the planner-scaling test, an isolated temporary relation contains one vector
per fact type and bank, plus one independent target bank. Only the number of
partial HNSW predicates changes. The fixture uses three existing corpus vectors;
it avoids repeatedly scanning or building indexes against the two-million-row
relation. Median over nine measured runs after warmup:

| Partial HNSW indexes | Planning | Execution |
|---:|---:|---:|
| 0 | 0.029 ms | 0.010 ms |
| 30 | 0.138 ms | 0.013 ms |
| 300 | 0.864 ms | 0.009 ms |
| 3,000 | 123.703 ms | 0.043 ms |

The predicate checks dominate planning at high index counts even with only a
few rows per bank and an unchanged btree target lookup. The three actual HNSW
indexes for the 100,000-fact benchmark bank occupied 204,873,728 bytes in total,
about 2,048,737 bytes per 1,000 facts in the indexed bank.

The cutoff experiment then inserted temporary single-fact-type banks of four
sizes in transactions that were rolled back. Each size shared the same query
vector, `LIMIT 100` and HNSW `ef_search=100`; both plans were verified. Median of
nine alternating measured queries per mode:

| Facts of one type | Exact execution | HNSW execution | HNSW build | Top-100 overlap |
|---:|---:|---:|---:|---:|
| 1,000 | 0.443 ms | 0.628 ms | 2.222 s | 100/100 |
| 10,000 | 7.616 ms | 3.517 ms | 8.182 s | 74/100 |
| 20,000 | 19.998 ms | 2.853 ms | 15.249 s | 58/100 |
| 30,000 | 18.205 ms | 2.564 ms | 25.905 s | 52/100 |

The cutover lies between the 1,000- and 10,000-row samples for these dense
vectors. The single-build times include scanning the shared relation. To check
whether increasing `ef_search` improved the trade-off, the existing large bank
was probed with one fixed query at four settings. Five runs per setting after
warmup produced the following median execution times:

| Search depth | Execution | Exact top-100 overlap |
|---|---:|---:|
| Exact (index scan disabled) | 177.709 ms | 100/100 |
| 100 | 2.877 ms | 100/100 |
| 200 | 6.199 ms | 100/100 |
| 400 | 10.399 ms | 100/100 |
| 1,000 | 22.104 ms | 100/100 |

Neighbor overlap varies materially by query and index construction (compare the
24-query native recall run, cutover samples and B3). More search depth had no
quality gain for the fixed query and increased latency. **Keep D-020's existing
10,000-row default per bank and fact type**, with the configured cutoff available
for deployments that need more exact results or different latency. Keep the
reference-aligned budget-specific HNSW search depth. The evidence supports lazy index creation. AMB evaluation remains the broader
quality gate for any universal search-depth change.

### B1. Secondary indexes (D-070)

Paired inserts of the same 20,000 rows from 20 banks into temporary copies of the
complete table, alternating write order and excluding one warm-up. One copy has
all existing indexes; the other omits the standalone `bank_id`, `fact_type` and
`event_date` indexes. Exact read counts and row IDs match. Median of five measured
write iterations and nine measured reads per predicate:

| Test | Current indexes | Without three indexes |
|---|---:|---:|
| Insert 20,000 rows | 555.629 ms | 525.485 ms |
| Allocated bytes | 56,729,600 | 56,156,160 |
| One bank count | 2.175 ms | 2.091 ms |
| Cross-bank fact-type count | 10.705 ms | 10.793 ms |
| Cross-bank event date range | 1.800 ms | 1.946 ms |

The reduced index set saves 5.4% on this paired write sample. PostgreSQL used the
standalone bank index in the current table and a composite index in the reduced
table; the event-date scan touched 729 vs 782 blocks. **Keep all three production
indexes.** The local synthetic result is insufficient to remove indexes with
unknown production `pg_stat_user_indexes.idx_scan` and cross-bank access patterns.

### B2. Query-time temporal links (D-071)

For 20 world-fact seeds in a large bank, compare the current indexed stored-edge
read, a temporary materialized snapshot of equivalent nearest-20 neighbors, and
the indexed two-direction date-range merge (all seed dates have an occurred start).
Nine alternating measured executions after warm-up give these medians:

| Query | Execution | Blocks touched | Returned edges |
|---|---:|---:|---:|
| Current stored fixture links | 0.074 ms | 102 | 40 |
| Matched materialized snapshot | 0.076 ms | 5 | 400 |
| Current-date range computation | 1.645 ms | 986 | 400 |

The matched snapshot and computed result have identical 400 seed-neighbor pairs;
all 40 seeded temporal edges are among them. Query-time computation changes the
stored-neighbor set on this fixture and costs substantially more to read. **Keep
stored temporal edges** and the existing indexed range optimization for retain.


### B3. Query-time semantic links (D-072)

For 20 world-fact seeds in the indexed 100,000-fact bank, the reference edge
snapshot was populated from exact nearest-20 neighbor queries with index scans
disabled. The competing query used the actual partial HNSW index and `ef_search`
100. Both returned 400 pairs:

| Query | Planning | Execution | Blocks touched | Exact pair overlap |
|---|---:|---:|---:|---:|
| Read stored exact snapshot | 0.077 ms | 0.082 ms | 8 | 400/400 |
| Query-time ANN from seeds | 0.171 ms | 84.209 ms | 64,384 | 169/400 |

The ANN probes substantially increase read latency and recover only 42.25% of
the matched exact neighbor pairs on the seeded dense vectors. The benchmark used
a snapshot of actual exact neighbors so the comparison does not conflate nearest
neighbor quality with the synthetic fixture's arbitrary semantic edges.
**Keep stored semantic links.** Eliminating their writes would also change
Python rollback's graph behavior.

### B4. Candidate caps, int8 export and batching (D-073)

The base model is the published `hindsight-ai/hs-rerank-1` revision
`6bc7caf42bfcd5873ed76309cd0785cb1f550f51`, already containing a quantized
vocabulary table. [Model card](https://huggingface.co/hindsight-ai/hs-rerank-1). The additionally quantized graph applies signed, per-channel
int8 weights to MatMul operators using ONNX Runtime 1.32.0 and ONNX 1.21.0. Its
size fell from 160,582,339 to 114,345,155 bytes (28.8% smaller). Two independent
exports produced identical SHA-256 hashes. The 50-pair golden scores were
regenerated with the pinned reference `OnnxCrossEncoder`; reproducing that golden
on this host yielded exactly the same scores.

The Rust CPU provider used two inference threads and an internal batch size of
32. Native base Spearman correlation versus the Python golden was **1.000000**;
the additional int8 graph measured **0.991933**, both above the 0.99 gate. For the
latency comparison, models alternated on the same documents after warmup and
seven samples were taken per count. The 300-document pool uses deterministic
permutations of variants of the shared 50-document corpus.

| Candidate count | Base p50 / p95 | Further int8 p50 / p95 | Base top-ten overlap | Int8 top-ten overlap |
|---|---:|---:|---:|---:|
| 50 | 66.150 / 70.695 ms | 61.698 / 77.825 ms | 1/10 | 1/10 |
| 100 | 137.058 / 146.573 ms | 137.090 / 146.523 ms | 3/10 | 3/10 |
| 300 | 443.303 / 461.148 ms | 447.253 / 456.005 ms | 10/10 | 9/10 |

Top-ten overlap is relative to the full base pool. The additional int8 graph is smaller and passes the golden rank-correlation
gate, with similar latency and one changed item in the full-pool top ten. Keep the public base
model as the default; deployments can supply the experimental graph through the
existing explicit ONNX path after their own quality validation. Keep the existing
candidate limit because both smaller pools lose most of the full-pool top ten.

Four sequential 75-pair calls vs one 300-pair call for the same query measured
470.466 vs 457.513 ms median over five alternating trials; their scores were
identical. The existing local reranker already batches each query; the maintained
FastEmbed API takes one query and a list of documents, so arbitrary concurrent
queries cannot share this call without an alternate inference interface. The measured same-query saving is small relative to the interface and scheduling
changes required for heterogeneous queries. Keep the current batching path.

### B5 and B6. Prompt consolidation (D-074, D-075)

The local Ollama `qwen4:35b-a3b-dflash2-nvfp4` experiment used three independent
synthetic items with individual contexts and timestamps. The pinned Python
extraction prompt and JSON schema were reused; a second version contained all
three items with explicit per-item delimiters and a numbered result schema.

| Extraction mode | Reference token count | Local wall time |
|---|---:|---:|
| Three independent requests | 9,848 | 149.929 s |
| One packed request | 3,536 | 33.731 s |

The packed request attributed Bob's teaching job to Alice, despite explicit
independence instructions. Keep independent extraction turns. This failure was
sufficient to reject the candidate before a larger AMB evaluation. The Doc 07
combined answer/schema experiment also failed prose parity in three of four
cases; keep the separate structured extraction call. The local packing experiment
can be reproduced with `scripts/benchmark-prompt-packing.py` against an installed
Ollama model and the pinned Python reference environment.



### Five implementation review rounds

1. Precompute shared synthetic corpus vectors, text, dates and search vectors
   once before copying them into the simulated banks. The matched 50,000-row
   fixture setup took 275.485 ms for repeated search-vector computation and
   22.933 ms with reuse, including cache construction; all rows matched.
2. Bulk-build the migrated link indexes once instead of maintaining them during
   every synthetic insert. A matched 50,000-link load took 178.511 ms with
   incremental indexes and 107.555 ms with a bulk build. The disposable loader
   restores the exact catalog index definitions in the transaction, then verifies
   all link endpoints and bank membership before commit. A 3,000-fact / 12,000-link
   smoke fixture matched the full fixture's 1,000-fact corpus checksum and link
   index definitions.
3. Isolate planner overhead with three representative vectors per bank. Reusing
   vectors instead of scanning the million small-bank facts changed the matched
   setup query median from 1,847.714 ms to 4.904 ms; all 3,000 bank/fact-type
   keys matched. Scoped temporary tables and rollback keep the SQL experiments
   reproducible without changing the seeded benchmark's normal corpus.
4. Use the native retain, recall, index-maintenance and reranker entry points,
   one shared 50-pair reference corpus, alternating comparison order, checked
   model assets and inspected SQL plans. The B1–B4 decisions follow the measured
   latency and quality evidence. The B5–B6 output-quality failures retain the
   existing independent model calls. A repeat `before-index` run now rejects an
   already-indexed or altered fixture before writes.
5. Repeat the cutoff experiment at four sizes with the same query vector and
   measure the actual HNSW search-depth trade-off. Retain the 10,000-row cutoff
   and existing recall tuning. The manual CI workflow runs the end-to-end
   measurements, paired SQL comparisons and candidate model checks without adding
   a production dependency or scheduled service.


## 6. Compatibility-breaking items (C)

- **C1 generated `search_vector` (D-076).** Removes six writers (insert, edit, restore,
  consolidation, import, sessions). Python writes the column explicitly and would fail
  against a generated column → only after rollback support ends.
- **C2 row-level tenancy (D-077).** `tenant_id` + RLS would remove per-schema migrations, schema
  scans and cross-schema helper functions. Large break; changes the tenant-extension
  contract. Not for v1.
- **C3 defaults (D-078).** `llm_trace_detail = metadata` (no prompt bodies stored) and mental-model
  `trigger.mode = delta` would cut DB writes and LLM cost, but both are visible behaviour
  (the `/llm-requests` API, OpenAPI default `mode=full`). Recommend them in deployment docs
  instead of changing defaults.

## 7. Verification

The actual full fixture and native release benchmark completed, including all
three fact-type HNSW indexes, 135 measured native recall requests, ten measured
five-document retain batches, real CPU base and int8 reranking, all four cutoff
sizes, four additional ANN search depths, and the 3,000-index planning experiment.
Reranker quality and candidate overlap reproduced in a separate native local-only
run after the final source formatting. In that repeat the latency ordering
varied slightly, including the same-query batching result. The original and
formatted prompt-packing experiments generated identical four prompt, user-message
and schema payloads in a deterministic comparison. Both the SQL and native
benchmarks rejected repetition against the already-mutated fixture.

Rust workspace formatting, all-target/all-feature Clippy with `-D warnings`,
326 default and 326 all-feature tests, no-default-feature check, warning-denied
rustdoc, dependency/advisory/license checks, Python syntax and workflow YAML
validation passed. The production code is the tested Doc 17 baseline with its
77.97% combined ordinary/live line coverage; the new benchmark harness ran in
release mode against the full disposable database. The manual hosted CI workflow
is supplied for reproduction; the measurements above are the completed local runs.

## 8. Cross-slice review

The post-implementation review connected storage, request admission, provider
health and cleanup policies across their existing boundaries. Candidate retrieval
can use a read replica while final hydration remains primary-authoritative
(D-113). The generated configuration reference distinguishes active settings from
compatibility inputs and deferred capabilities (D-114). Scoped memory clearing
invalidates dependent observations in the same transaction, sparse-bank HNSW
indexes are reclaimed with hysteresis, and cloud object retirement uses durable
references with a final per-bank liveness check (D-020, D-115). The HTTP and MCP
transports share authorization policy metadata and bulk buffer admission (D-116).
Knowledge providers share the bounded model HTTP transport, document embedding
recovery shares the coalescing backend, and tenant bank configuration projections
are reused when there is no tenant-specific override.

### Paired measurements

The SQL experiment uses a 100,000-fact bank in a one-million-fact table and up
to one million knowledge passages with 384-dimensional vectors. Every candidate
must return identical rows to its baseline before timing. Execution order
alternates after a warm-up. Times are median execution times from PostgreSQL 18
on the local development machine.

| Candidate | Baseline | Candidate | Decision |
|---|---:|---:|---|
| Shared lexical score, selective `compiler` query | 42.062 ms | 30.289 ms | Adopt |
| Shared lexical score, broad `notebook` query | 218.229 ms | 186.170 ms | Adopt |
| Disjoint temporal arms, one day | 5.594 ms | 5.690 ms | Retain existing predicate |
| Disjoint temporal arms, 30 days | 10.363 ms | 18.037 ms | Retain existing predicate |
| HNSW eligibility via EXISTS/OFFSET | 11.680 ms | 12.309 ms | Retain bounded count |
| Numeric knowledge roles, 10,000 passages | 53.576 ms | 39.830 ms | Adopt |
| Numeric knowledge roles, 100,000 passages | 894.140 ms | 741.256 ms | Adopt |
| Numeric knowledge roles, 1,000,000 passages | 6,115.332 ms | 4,313.270 ms | Adopt |

Shared lexical scoring reduces duplicate full-text ranking across fact types,
and still applies the per-type limit. Knowledge scoring delays JSON construction
until the top candidates are known. These SQL measurements isolate the retrieval
and scoring components from external model and request latency.

The release embedding fairness prototype uses a deterministic provider with cost
proportional to 64-row batches. Splitting a 2,048-row call into four-batch waves
reduced the median short-call tail from 100.605 ms to 22.711 ms, with the mixed
workload's total median effectively unchanged (216.238 ms versus 216.155 ms).
All vectors matched in order. The document queue now admits bounded waves and
preserves logical vector order and aggregate usage (D-059).
In the release rerun through the implemented batching path, median short-call
tail was 99.829 ms for the unsplit baseline and 25.467 ms for the bounded waves.
Total workload median changed from 232.125 ms to 241.811 ms under concurrent
verification load, a 4.2% increase for a 74.5% reduction in short-call tail.

The owned transaction prototype and the local executor each completed four
alternating batches of 200 bank-locked transactions. The counter reached the
expected 1,600, and a deliberately failed owned transaction rolled back. The
reported median per 200 commits was 1,228.724 ms through the local executor
and 1,005.497 ms through the owned transaction path. Memory clearing uses
the native Send handler path. Other bank operations retain their existing
transaction lifetime contracts.

A separate buffer-admission experiment reserved 64 MiB across sixteen 16 MiB
preparation tasks. Median peak process RSS fell from 284,304 KiB to 87,328 KiB
with identical outputs. Median completion time increased from 95.19 ms to
241.52 ms as requests waited for capacity. This synthetic workload measures the
memory/queueing trade-off, while the production admission budget is configurable
and applied by the request and bulk worker paths (D-116).

Reproduce the SQL and simulated workload measurements on disposable fixtures.

```sh
psql "$HINDSIGHT_STORAGE_TEST_URL" -f scripts/benchmark-cross-slice.sql
cargo test --release -p hs-models --test providers benchmark_mixed_embedding_fairness -- --ignored --nocapture
cargo test --release -p hs-api --lib benchmark_http_send_transaction -- --ignored --nocapture
python3 scripts/benchmark-buffer-admission.py
```

### Cross-slice follow-up, candidates 6–9

Release measurements used PostgreSQL 18 with pgvector on the same host. These
short paired experiments used temporary probes, with the existing architecture
fixture reduced to one bank of each size (1,000 and 100,000 facts, 384 dimensions,
404,000 links). They supplement the full architecture gate. Times are milliseconds.
Each pair below gives median / p95 unless otherwise specified.

#### 6. Recall

The large-bank baseline spent 415.6 ms at the median in retrieval, 1.4 ms
hydrating hits and 0.5 ms ranking them. A broad keyword match spilled a 4,632 KiB
partition sort to disk. Keep the shared scored rows, then take the exact top k
per fact type ordered by descending score and ascending ID. This bounds the sort
for each type. It still scans the shared hits once per type.

| Release workload | Window sort | Per-type limit |
|---|---:|---:|
| 1,000 facts, pooled budgets | 11.4 / 13.8 | 11.4 / 13.3 |
| 100,000 facts, low | 334.7 / 477.6 | 296.0 / 375.7 |
| 100,000 facts, mid | 403.9 / 570.6 | 298.4 / 334.5 |
| 100,000 facts, high | 436.5 / 463.4 | 394.4 / 430.9 |
| One client, mid | 465 / 958 | 386 / 911 |
| Four clients, mid | 618 / 1,455 | 481 / 895 |
| Eight clients, mid | 1,191 / 1,927 | 956 / 1,869 |

The serial trial alternated two runs per binary with three warm-ups and nine
measured queries per budget and bank per run. The concurrent trial used three
paired runs of six waves per client count with eight database connections.
A separate-bank writer executed 27 batches of five facts per run. The first
batch was warm-up. The summary mistakenly treated the median column as the
tail. The retain rows below report batch times in milliseconds.

| Pair | Original median / p95 | Per-type median / p95 |
|---|---:|---:|
| 1 | 55.42 / 62.69 | 90.37 / 161.94 |
| 2 | 65.62 / 77.76 | 45.14 / 53.65 |
| 3 | 42.71 / 54.33 | 44.60 / 54.65 |

The median of the three p95s was 62.69 vs 54.65 ms. The reported 65.62 and
90.37 ms were the largest **medians**. In all six logs the writer finished
during the one-client wave. The four- and eight-client rows measure read load
alone. The first ten ordered IDs agreed for the eight serial topics at all three
budgets in both banks and all
234 concurrent recalls. Earlier runs with concurrent compilation had mixed
tails, so use the table only for this workload.

Three concurrent graph queries beat one UNION ALL with equivalent rows at
1, 20 and 50 seeds per type. Medians were 0.52, 0.79 and 1.23 ms versus 0.97,
1.60 and 2.55 ms in 62 alternating samples per size. Keep concurrent retrieval.

#### 7. Download admission

Twelve readers each consumed a 16 MiB native bank export, pausing 5 ms per MiB.
The process budget was 64 MiB. Peak RSS includes the server, in-process readers,
database client and fixture setup. Payload permits cover only response data.
The twelfth completion is the nearest-rank p95 for twelve readers.

| Delivery | Peak RSS (MiB) | Completion (ms) |
|---|---:|---:|
| Whole object, original | 473 | 130 / 141 |
| 4 MiB chunks | 200 | 289 / 291 |
| 8 MiB chunks, two runs | 283–296 | 169–172 / 182–184 |

Two more paired runs reversed execution order. Whole objects admitted against the
same budget peaked at 343–345 MiB and finished in 391–392 ms. The 8 MiB runs peaked
at 283–287 MiB and finished in 193–199 ms. Use 8 MiB or the configured budget
if smaller. Native reads use byte slices, cloud reads request
ranges, and clients can consume the next chunk after releasing the previous one.

#### 8. Knowledge

At 2,048 passages the median time to resolve a missing media key on the last
passage fell from 1.30 to 0.13 ms over 40 reads. The lookup now fetches one
indexed key. Publication still processes 128 rows per batch. Moving the vectors
eliminates two explicit float-buffer copies per passage, totalling 6 MiB for
2,048 passages with one primary and one window vector of 384 floats apiece.

Publication showed no latency win. In a fresh database, each run started with
empty passage tables, replaced a 128-passage source eight times, then replaced
a 2,048-passage source eight times. The original and revised binaries alternated
in A/B/B/A order. The table shows the median / p95 for the larger source.
The media probe requested the final passage's absent media key 40 times.

| Run | Publication (ms) | Media lookup (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|
| Original 1 | 225 / 249 | 4.47 / 4.92 | 39.3 |
| Revised 1 | 228 / 273 | 0.26 / 0.32 | 37.8 |
| Revised 2 | 277 / 496 | 0.17 / 0.27 | 37.3 |
| Original 2 | 217 / 538 | 8.30 / 22.51 | 40.2 |

RSS includes the image tests in each process. The write-heavy path remains
a trade-off. The new code removes copies and bounds the temporary vector list
to a single batch. Both revised publication medians were higher.

Reading and converting 64 identical 1024 × 768 PNGs took 261, 137 and 79 ms
at widths one, two and four in six trials per width. Each trial verified equal
prepared bytes. This measures local preparation, excluding provider inference.
Ordered buffering preserves provider indexes. A shared semaphore allows at most
four concurrent candidate conversions, with one at the default 1,024 MiB budget,
two at 1,280 MiB and four at 2,560 MiB on a host with four available cores.

#### 9. Worker discovery

Twelve schemas each held 20 pending rows per active type. Each of 20 paired
samples after two warm-ups claimed one row per pool on the fair pass and two
on backfill. Both variants claimed the expected number in each workload.

| Eligible / active pools | Schema readiness | Type readiness | Claim calls |
|---|---:|---:|---:|
| 1 / 1 | 9.67 / 10.76 | 10.01 / 10.62 | 24 → 24 |
| 4 / 1 | 32.32 / 35.67 | 10.42 / 11.44 | 96 → 24 |
| 4 / 4 | 37.08 / 40.48 | 37.20 / 40.81 | 96 → 96 |
| 8 / 1 | 49.74 / 65.28 | 8.73 / 10.61 | 192 → 24 |
| 8 / 8 | 75.50 / 89.63 | 76.23 / 86.56 | 192 → 192 |

Eight empty pools cost 0.96 vs 1.09 ms at the median. Enable type hints only
when at least two reserved pools have room. Each probe checks existence, so its
result is bounded by eligible types. The fair and backfill passes reuse it.
Operations added after discovery are eligible on the next worker wake-up.

### Sustained mixed traffic and knowledge publication

Build the release probe once and use a fresh clone per case. The write fixture
has one 1,000-fact bank and one 100,000-fact bank. Its marker prevents the
two-million-fact gate from accepting it. These commands require an empty migrated
`write_seed` with pgvector and a local PostgreSQL 18 server. Set the same
`PGHOST`, `PGPORT` and `PGUSER` for all commands.

```sh
psql -X -v ON_ERROR_STOP=1 -v write_fixture=1 write_seed -f scripts/benchmark-architecture-seed.sql
cargo build --release --locked -p hs-engine --bench architecture
probe=$(ls -t target/release/build/hs-engine/*/out/architecture-* | grep -vE '\.(d|o)$' | head -1)

trial() (
    set -eu
    db="arch_${1//-/_}_$$"
    createdb -T write_seed "$db"
    trap 'dropdb "$db"' EXIT
    export HINDSIGHT_ARCH_BENCH_DATABASE_URL="postgresql://localhost:${PGPORT:-5432}/$db"
    HINDSIGHT_ARCH_WRITES="$1" "$probe"
)
for clients in 0 1 4 8
do
    trial "same-$clients" >"same-$clients.csv"
    trial "separate-$clients" >"separate-$clients.csv"
done
HINDSIGHT_ARCH_SPLIT_POOL=1 trial same-8 >split-same-8.csv
HINDSIGHT_ARCH_SPLIT_POOL=1 trial separate-8 >split-separate-8.csv
trial publish >publication.csv
```

Use Bash. The mixed probe provisions the large bank's three vector indexes
before warm-up. `HINDSIGHT_ARCH_WRITE_SAMPLES` overrides the 200 measured
retain batches or ten publications per case. Each client warms up once. A barrier
starts the measured interval and the recall clients loop until the writer finishes.
Each retain writes five distinct documents through the real engine with local
model fixtures. `same` writes into the recall bank and `separate` into its own
bank in the same database. The split uses six candidate-retrieval connections
and two primary connections to the same server. Authorization and hydration
also use the primary.

The `duration` rows hold milliseconds per sample. `mixed` and `publish` report
median, nearest-rank p95 and count. `pg.acquire` covers pool checkout,
`pg.bank_lock` includes the advisory-lock round trip, and `pg.body` covers work
between the lock and commit. `links.post_commit` can include its own checkouts
and transactions. These phases overlap. Compare per-request totals directly.
Use the transaction sums for diagnosis.

Publication starts after embedding. The fixture supplies 128 or 2,048 passages
with one 384-dimensional primary embedding and one window vector each. It checks
the stored values and full-text vectors after every timed commit. Identical
replacement forces a retry past normal ready-source deduplication. Partial
replacement changes one eighth of the passage texts and both embeddings.
The `wal` rows report cluster-wide WAL bytes between insert positions. Run
publication alone on a quiet cluster for WAL comparisons.


#### Writer and reader tails under sustained traffic

This run used the reduced PostgreSQL 18 fixture on one local machine. Each row
has 200 five-document retain calls. Recall counts vary because clients stop when
the writer finishes. The two pool layouts used the same release executable.
The machine also ran builds and other database probes during parts of the sweep.
Use these results to diagnose saturation. A deployment decision needs paired
runs on a quiet machine with the deployment's recall latency budget.

Every timing is p50 / p95 in ms. Checkout and bank-lock entries are sums per
retain call. The counts at the right are completed recall requests.

| Bank | Readers | Candidate + primary | Retain | Checkout | Bank lock | Recall | Reads |
|---|---:|---|---:|---:|---:|---:|---:|
| separate | 1 | 8 shared | 93.7 / 564.6 | 4.2 / 6.7 | 0.8 / 1.3 | 644.6 / 716.5 | 54 |
| separate | 4 | 8 shared | 377.1 / 1037.4 | 43.5 / 167.6 | 8.3 / 27.2 | 1012.9 / 1439.0 | 344 |
| separate | 4 | 6 + 2 | 401.8 / 2320.1 | 34.2 / 140.0 | 4.5 / 23.0 | 2452.0 / 4583.8 | 192 |
| separate | 8 | 8 shared | 4491.4 / 9057.1 | 3139.8 / 6641.8 | 13.4 / 60.7 | 2299.9 / 5927.1 | 2963 |
| separate | 8 | 6 + 2 | 210.2 / 1546.7 | 11.0 / 66.1 | 1.2 / 7.3 | 3454.3 / 6435.4 | 200 |
| same | 1 | 8 shared | 112.0 / 404.1 | 4.3 / 37.7 | 0.9 / 8.2 | 651.9 / 1264.7 | 41 |
| same | 4 | 8 shared | 695.8 / 1555.7 | 96.7 / 271.9 | 20.9 / 57.4 | 1313.0 / 3399.1 | 428 |
| same | 4 | 6 + 2 | 471.5 / 854.6 | 49.1 / 145.9 | 6.3 / 32.3 | 1832.8 / 2580.2 | 211 |
| same | 8 | 8 shared | 5558.7 / 10666.7 | 3927.8 / 7562.0 | 7.3 / 48.9 | 3063.3 / 6884.1 | 2720 |
| same | 8 | 6 + 2 | 222.0 / 409.4 | 8.4 / 52.4 | 1.1 / 7.0 | 2903.9 / 5490.7 | 125 |

With eight clients on the writer's bank, splitting the pool cut checkout p95
from 7,562 to 52 ms. Retain p95 fell by 96%. The candidate retrieval query
dominated total SQL time. On separate banks the split hurt recall p95 at both
concurrency levels, and at four readers both tails rose. Keep the shared
default. For a saturated installation, test `READ_DATABASE_URL` pointed at
the primary with `READ_DB_POOL_MAX_SIZE=6`, `DB_POOL_MAX_SIZE=2` and both
pool minima set to one. Reject a split that breaks the recall budget.

The guarded retain check locks the bank incarnation first, then the optional
document in one statement. A prepared, one-client PostgreSQL probe of 2,000
absent-document transactions in A/B/B/A order measured 2.11, 1.72, 1.42 and
1.46 ms per transaction. A was the two-query form. The release probe also ran
six 200-batch trials without readers. Each cell shows p50 / p95 in ms.

| Candidate | Outbound | Reverse |
|---|---:|---:|
| Two statements | 107 / 522 | 79 / 508 |
| Combined guard | 98 / 592 | 78 / 517 |
| Guard and one metadata read ahead | 85 / 575 | 81 / 576 |

The guard saves a round trip per document. End-to-end tail latency varied across
the two passes. One-ahead preparation was limited to reading the next document's
metadata. Replay, append and provider calls stayed sequential. The lookahead
lost on the reverse pass. Production keeps ordered reads. At the p95 of the
last baseline pass, post-commit links alone used 407 ms. The same run spent
2 ms at p95 acquiring bank locks.

#### Publication alternatives

The earlier publication probe included document preparation. The new gate
times the fenced database operation on precomputed input. A release sweep of
2,048 passages found that the primary inserts and search vectors took 97–190 ms
at the median, extra vectors took 37–75 ms and deletion took 0.2–16 ms in the
two baseline passes combined. The primary statement accounts for most of
the time under the bank lock.

The following A/B/B/A diagnostic used six samples per pass, excluding one
warm-up per size and case. Values are pooled medians in ms for 2,048 rows.
The conflict prototype used `ON CONFLICT DO UPDATE … WHERE … IS DISTINCT FROM`
and removed obsolete passage and vector keys. Its six samples are a separate
screen. The writer supplied the actual text and both embeddings even on retries.

| Case | Original values | 512-row arrays | Conditional upsert |
|---|---:|---:|---:|
| New | 205.6 | 191.3 | 232.0 |
| Identical | 292.1 | 170.4 | 149.1 |
| One eighth edited | 156.2 | 166.4 | 133.4 |
| Full replacement | 174.7 | 155.6 | 162.6 |

The conflict prototype reduced median WAL from 8.24 to 1.65 MiB for identical
input and from 8.33 to 2.07 MiB for the partial edit. Full replacement went
from 8.15 to 10.18 MiB and fresh publication was slower. These are local
insert-position deltas. Other work on the same host affected the tails. An
identical ready document normally exits during registration, so the favorable
retry case has limited reach. The store keeps atomic replacement, including
asset cleanup, extra-vector cascades, stale-source and worker-claim checks.

The SQL experiments also included 128, 512 and 2,048-row array batches, a
server-side differential rewrite and a binary COPY into a temporary table.
In the COPY test both paths created the same primary and extra rows, verified
the embeddings and generated search vectors, and included index maintenance.
The direct control already had its input in a temporary table. That comparison
isolates the cost of loading the stage and omits client serialization. Concurrent
traffic produced long stalls. Neither changing array size nor adding a staging
table established a repeatable tail improvement.

#### Selected publication path

A 128-row insert now binds the bank and document once per statement and each
passage text once. The derived table feeds that same text to full-text indexing.
This cuts the primary statement from 1,408 parameters to 1,026 and removes
one copy of every text from the wire. Primary writes also share the file
batcher's 32 MiB budget for text and embedding bytes. A large passage travels
alone. Additional vectors stay in separate 128-row batches.

A final A/B/B/A release run used fresh clones, five measured samples plus a
warm-up per cell in each pass. The table pools ten samples per case. Each entry
gives median / nearest-rank p95 in milliseconds. Here p95 is the maximum.
The candidate's WAL column is the median in MiB. The original executable lacked
per-operation LSN markers.

| 2,048 passages | Original | Single bind | WAL MiB |
|---|---:|---:|---:|
| New | 249 / 655 | 144 / 190 | 8.11 |
| Identical | 217 / 331 | 157 / 169 | 8.24 |
| One eighth edited | 217 / 437 | 205 / 303 | 8.33 |
| Full replacement | 299 / 852 | 154 / 171 | 8.15 |

Full replacement is especially sensitive to run order. The original pass medians
were 129 and 629 ms, and the candidate medians were 158 and 138 ms. The pooled
change overstates what can be attributed to the query. The reduction in bind
count and duplicated bytes holds for every full batch. These measurements exclude
source conversion, provider requests and queue delay.

### Python reference and migration rehearsal

The pinned Python 1.3.2 server and native Rust release each retained 90 distinct
documents synchronously, recalled 90 queries, answered four Reflect requests,
and completed a queued 90-document retain against separate PostgreSQL 18
databases and the same deterministic provider. Four rounds alternated the two
servers on new databases (26 December 2026). Both returned all expected documents
and facts, with identical grounded answers and the same fact at rank one for all
90 queries in every round.

| Measure | Python | Rust |
|---|---:|---:|
| Server readiness, median round | 2.076 s | 0.529 s |
| Synchronous retain p50 / p95 / p99 | 16.2 / 21.8 / 148.7 ms | 10.1 / 13.9 / 47.6 ms |
| Recall p50 / p95 / p99 | 12.3 / 17.3 / 33.2 ms | 10.7 / 13.5 / 23.7 ms |
| Reflect median, range over rounds | 27.7–37.2 ms | 16.1–18.2 ms |
| Queued 90-fact retain including settlement polling, median round | 1.088 s | 0.644 s |
| Sampled server peak RSS, median round | 337,360 KiB | 133,752 KiB |
| LLM calls | 197 | 188 |
| Embedding calls, median round | 279 | 258 |

Percentiles pool the 360 requests of the four rounds. Rust also had the lower
retain and recall p95 in each round. The times include the client and the stub
provider, which share one Python process.

An earlier single round of 32 documents and 24 recalls, taken during concurrent
builds, reported a higher p95 for Rust (retain 1,359 against 870 ms, recall 705
against 643 ms). Those figures are withdrawn. The p95 of 24 samples is the second
slowest request, and per-request timings showed that a full garbage collection in
the benchmark client (28–33 ms) caused the slowest recall after warm-up in each of
six instrumented runs, for both servers. The script now collects before the timed
section and disables collection during it, records every sample, and recalls once per
document. The same tracing found that link expansion read the complete `pg_settings`
view to cap its statement timeout, about 0.7 ms of database time per recall. It now
uses `current_setting`.

The migration rehearsal dumped the stopped Python database and restored the
same archive into two empty databases. Rust adopted one through migration 0009,
read the original document and completed operation history, recalled the existing
fact and retained and recalled a new marker. The untouched backup was restored
separately and opened by pinned Python, which recalled the original fact and
confirmed that the Rust-only marker was absent. The fixture covers documents,
facts, embeddings and completed operations. Live archive interoperability tests
cover additional schema data.

`scripts/benchmark-reference.py` accepts the pinned Python binary directory,
native release binary directory, disposable Python and Rust database URLs, and
optional adoption/rollback database URLs. It writes per-server JSON and logs and
prints the retrieval overlap and timing summary. Each server must independently
return the entire expected fixture fact at rank one for every query. An empty
response, a substring match or a correct fact lower down fails the run. The
stricter check passed 90 of 90 on each server in a fresh paired run. Cross-server
first-result agreement is still reported separately. The queued batch and the
read of the original fact on both migrated copies also passed the exact check.

### Follow-up verification

The default and all-feature Rust suites each passed 338 tests. PostgreSQL 18
passed 254 live tests with the pinned Python archive reader enabled. The
standard upstream run passed all 502 enabled cases using deterministic providers.
The local optional-model cases run in a separate gate.

The combined instrumented runs covered 84.85% of executable lines and 87.78%
of changed executable Rust lines (582/663, including the new preview module).
Remaining gaps include cloud range reads, stream cancellation and size changes,
legacy byte-returning download helpers, long knowledge windows, visual reranking
through an external provider, worker pool selection and defensive error paths.
The release probes exercised native storage and different reservation mixes.
Coverage instrumentation excludes manual benchmark probes.

### Prior verification and coverage

- Rust 1.100.1 default and all-feature workspace tests each passed 329 tests.
  The serial PostgreSQL 18 suite passed 246 tests, including replica and
  primary pool separation, typed-clear observation invalidation, index
  reclamation, native file limits, cloud retirement reference fencing, reverse
  proxy paths and process-buffer admission. The pinned Python transfer fixture
  was enabled.
- All-target/all-feature Clippy, warning-denied rustdoc, the minimal-feature
  check, generated configuration (447 fields), OpenAPI parity (144 operations),
  deviation register (108 entries), and cached advisory, ban, license and
  source checks passed. The six system-harness unit tests passed.
- The upstream run collected 553 nodes and exercised 504, including both
  checksum-verified CPU ONNX cases. There were 503 passing test calls, one
  assertion taken during an intermediate asynchronous trace flush, and one
  late background-model call reported during fixture teardown. The two
  affected story files passed all eight tests on an isolated rerun and again
  after the synchronization patch described in Doc 17. The other 49 cases
  remain the declared deviation exclusions.
- The authenticated Next.js smoke passed health, login, bank listing, bank
  detail rendering and logout. The full pinned UI unit suite passed all 541
  tests in 91 files on a two-worker rerun.
- All four native release executables built, and the local macOS archive passed
  checksum, content and executable validation. The Linux ARM64 remote-only
  image compiled and was exercised with a disposable PostgreSQL 18 database and
  deterministic remote embedding fixture. A model-file permission issue found
  by the unprivileged container smoke was corrected using `COPY --chmod=0444`.
  The corrected image verified the model SHA-256, ran as UID 10001, served the
  HTTP API, created and listed a bank with the separate recall pool configured
  against the same database, and passed standalone worker health. The hosted
  distribution and Rust 1.100.0 compatibility jobs are configured for CI.

The combined ordinary and live instrumented suites passed the same 329 + 246
workflow tests. Combined coverage is **78.10% (71,616/91,696 executable lines)**.
Of the new or modified executable lines in Rust production files, **86.35%
(905/1,048)** were covered. Serial instrumentation avoids concurrent tests
interfering with the process-wide descriptor-count assertion. The HTML report
is generated at `target/llvm-cov/html/index.html`.

| Changed production file | Line coverage | Changed executable lines |
|---|---:|---:|
| `hs-api/src/audit.rs` | 84.67% (116/137) | 100.00% (1/1) |
| `hs-api/src/banks.rs` | 84.67% (442/522) | — |
| `hs-api/src/contract.rs` | 93.24% (276/296) | 100.00% (18/18) |
| `hs-api/src/http.rs` | 90.89% (559/615) | 97.62% (123/126) |
| `hs-api/src/mcp/catalog.rs` | 88.93% (249/280) | 100.00% (7/7) |
| `hs-api/src/mcp/dispatch.rs` | 83.21% (580/697) | 100.00% (2/2) |
| `hs-api/src/mcp/mod.rs` | 81.62% (293/359) | 100.00% (4/4) |
| `hs-api/src/mcp/transport.rs` | 95.85% (208/217) | 66.67% (2/3) |
| `hs-api/src/memory.rs` | 90.43% (463/512) | 100.00% (7/7) |
| `hs-api/src/operations.rs` | 92.16% (517/561) | 100.00% (7/7) |
| `hs-core/src/config/docs.rs` | 86.98% (147/169) | 100.00% (27/27) |
| `hs-core/src/config/fields.rs` | — | — |
| `hs-core/src/config/mod.rs` | 92.51% (173/187) | — |
| `hs-core/src/config/resolver.rs` | 97.77% (482/493) | 100.00% (13/13) |
| `hs-core/src/scopes.rs` | 72.70% (253/348) | 88.89% (8/9) |
| `hs-engine/src/admin.rs` | 0.00% (0/63) | 0.00% (0/7) |
| `hs-engine/src/documents.rs` | 91.71% (177/193) | 100.00% (2/2) |
| `hs-engine/src/engine.rs` | 76.08% (439/577) | 94.29% (33/35) |
| `hs-engine/src/ext/validator.rs` | 71.37% (182/255) | 100.00% (1/1) |
| `hs-engine/src/files.rs` | 60.44% (550/910) | 38.67% (29/75) |
| `hs-engine/src/knowledge.rs` | 83.87% (1066/1271) | 71.43% (20/28) |
| `hs-engine/src/knowledge/providers.rs` | 68.55% (340/496) | 83.08% (54/65) |
| `hs-engine/src/provider_health.rs` | 91.67% (11/12) | 87.50% (7/8) |
| `hs-engine/src/retain.rs` | 95.24% (1981/2080) | 100.00% (3/3) |
| `hs-engine/src/retain/attachments.rs` | 83.92% (402/479) | 75.00% (3/4) |
| `hs-engine/src/transfer.rs` | 80.94% (480/593) | 100.00% (1/1) |
| `hs-engine/src/transfer/replay.rs` | 71.84% (1079/1502) | 100.00% (1/1) |
| `hs-engine/src/worker.rs` | 85.23% (831/975) | 28.12% (9/32) |
| `hs-engine/src/worker/maintenance.rs` | 89.70% (209/233) | 75.00% (6/8) |
| `hs-engine/src/worker/operations.rs` | 100.00% (95/95) | 100.00% (2/2) |
| `hs-models/src/embed.rs` | 83.56% (61/73) | 33.33% (1/3) |
| `hs-models/src/embed/coalesce.rs` | 83.51% (238/285) | 89.26% (108/121) |
| `hs-models/src/embed/remote.rs` | 73.51% (308/419) | 75.00% (3/4) |
| `hs-models/src/http.rs` | 78.73% (174/221) | 100.00% (6/6) |
| `hs-models/src/lib.rs` | — | — |
| `hs-store/src/admin.rs` | 80.29% (338/421) | 85.71% (6/7) |
| `hs-store/src/banks.rs` | 93.18% (765/821) | 96.83% (61/63) |
| `hs-store/src/document_mutations.rs` | 83.41% (699/838) | 100.00% (1/1) |
| `hs-store/src/documents.rs` | 87.62% (644/735) | 100.00% (3/3) |
| `hs-store/src/files.rs` | 88.54% (703/794) | 93.00% (93/100) |
| `hs-store/src/knowledge.rs` | 82.30% (423/514) | 100.00% (16/16) |
| `hs-store/src/operations.rs` | 72.01% (795/1104) | 100.00% (7/7) |
| `hs-store/src/pool.rs` | 86.47% (345/399) | 93.18% (123/132) |
| `hs-store/src/recall.rs` | 90.92% (1051/1156) | 96.55% (28/29) |
| `hs-store/src/retain.rs` | 77.92% (653/838) | 100.00% (8/8) |
| `hs-store/src/sessions.rs` | 92.39% (656/710) | 93.75% (15/16) |
| `hs-store/src/vectors.rs` | 98.16% (213/217) | 100.00% (36/36) |

The remaining changed-line coverage gaps are concentrated in these areas:

- Actual cloud storage GET, DELETE, cleanup scheduling, admin repair and rename,
  and the cloud-only attachment generation path need a configured object
  provider for a live service test. PostgreSQL queue persistence, retry state,
  and liveness rechecks are covered by the native integration fixture. No
  external cloud credentials were used.
- The physical read-replica connection, its lag and acquire-deadline failure
  paths need a replica or a fault-injected database connection. The live test
  uses distinct pools against one PostgreSQL server and confirms primary access.
- The installed release's upstream suite exercises knowledge ingestion,
  reranking and transfer behavior. Some of those worker dispatch, optional
  provider and legacy payload paths are absent from the instrumented native
  fixtures. Invalid provider URL, low-level connection errors and malformed
  indexed embedding envelopes also remain uncovered in this run.
- Defensive URL reconstruction, invalid or disabled admission configuration,
  MCP-specific admission rejection, oversized individual embedding texts,
  closed queue handling, the compatibility scope alias and legacy key
  warnings account for other uncovered branches. These include resource-limit
  and failure-injection conditions beyond the covered ordinary regression cases.
- The numbered session-notes lookup, internal storage convenience paths and
  a lexical-query construction branch remain uncovered by the instrumented
  fixture inputs. Normal session, recall, and storage behavior is covered by
  the native and upstream suites.
