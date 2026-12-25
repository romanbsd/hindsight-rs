# 16 — Observability, audit, LLM trace, admin CLI (`hs-engine::obs`, `hindsight-admin`)

Phase: logging/metrics/health W1, LLM trace + audit W3 (P1), admin CLI W1 (migrate) →
W5 (rest). One agent for telemetry, one for admin CLI.

Python references: `metrics.py` (instrument names), `tracing.py` (OTLP),
`engine/llm_trace.py` (`llm_requests` rows), `engine/audit.py`, `api/observability.py`,
`liveness.py`, `loop_watchdog.py`, `admin/cli.py`, `admin/reembed.py`.

## 1. Logging

`tracing` + `tracing-subscriber` (`env-filter`, `json`). `HINDSIGHT_API_LOG_LEVEL`,
`HINDSIGHT_API_LOG_FORMAT` (text|json). Request id in every span. Never log API keys,
webhook secrets, or LLM payloads above debug.

Every failure that the server handles itself is logged where it is handled:

- **Worker operations:** one line per outcome with operation ID, type and bank. Completed
  and deferred are `info`, a retry is `warn` with its reason and time, and a final failure
  is `error`. The same reason is stored on the operation row.
- **Model calls:** a failed call is `warn` with provider, model, scope, elapsed time and
  failure kind (`timeout`, `connection`, `provider_error`, ...). Provider reply bodies can
  quote the prompt, so they are left out.
- **Fallbacks:** skipped or degraded work (reranker failover, tenant overrides, metrics
  refresh) is `warn` with the error.

## 2. Metrics

Exposed at `GET /metrics` in Prometheus text format. The HTTP slice uses `metrics` with `metrics-exporter-prometheus` and a per-server recorder (D-094); remaining metrics land here.
Keep Python's instrument names; Prometheus naming converts dots to underscores and adds
unit suffixes the same way the OTel Prometheus exporter did (`hindsight.http.duration` →
`hindsight_http_duration_seconds`) — verify against a scrape of the Python server and pin
the names in a test (dashboards in `monitoring/` depend on them).

Instruments (from `metrics.py`):
`hindsight.http.{duration,requests.total,requests.in_progress}`,
`hindsight.llm.{calls.total,duration,tokens.input,tokens.output,tokens.cached_input,tokens.thoughts}`,
`hindsight.operation.{duration,total}`, `hindsight.async_operations`,
`hindsight.retain.{documents.total,phase.calls,phase.duration}`,
`hindsight.recall.phase.duration`, `hindsight.consolidation.{backlog,batch_failures,failed}`,
`hindsight.validator.phase.duration`, `hindsight.db.pool.{size,idle,min,max,waiting,acquire_wait}`,
`hindsight.process.{cpu.seconds,memory.bytes,open_fds,threads}`,
`hindsight.event_loop.{lag,stalls,stall_duration}` (§2.1), knowledge-ingest/search (P2). Labels as in Python (bank_id is **not** a
label by default — cardinality).

### 2.1 Runtime health metrics (tokio, doc 19 D-013)

Same names, units and config vars as Python's event-loop metrics; they measure the tokio
runtime instead of the asyncio loop.

| Metric | Python source | Rust measurement |
|---|---|---|
| `hindsight.event_loop.lag` (histogram, s) | `loop_lag.py` probe | Probe task on the runtime: `sleep(probe_interval)`, record `elapsed − probe_interval` (scheduling delay of a ready task). Recorded only when `HINDSIGHT_API_LOOP_LAG_METRIC=true`; summary logged every `HINDSIGHT_API_LOOP_LAG_REPORT_SECONDS` (0 = off). Same defaults (off). |
| `hindsight.event_loop.stalls` (counter) | `loop_watchdog.py` thread | Watchdog on a plain `std::thread` (not a runtime task): every `LOOP_WATCHDOG_POLL_INTERVAL_MS` (250) it `Handle::spawn`s a ping task and waits on a `std::sync::mpsc` channel. No reply within `LOOP_WATCHDOG_STALL_THRESHOLD_MS` (1000) → `warn!` once, and count one stall when the ping finally runs. `LOOP_WATCHDOG_ENABLED` (true). |
| `hindsight.event_loop.stall_duration` (histogram, s) | same | Time from ping spawn to ping run, recorded for each counted stall. |
| `hindsight.runtime.{workers,alive_tasks,global_queue_depth}` (gauges, **new**) | — | Read on scrape from stable `tokio::runtime::Handle::current().metrics()` (`num_workers`, `num_alive_tasks`, `global_queue_depth`). No `tokio_unstable`. |

The ping only shows that *some* worker thread is free; with a multi-thread runtime, one
blocked worker is not a stall. That's intended: a stall means no request can be served.
Python's watchdog also dumps the loop thread's stack; Rust logs without a stack dump
(`ponytail: no cross-thread stack capture; add tokio-console / taskdump if stalls need
diagnosis`). `HINDSIGHT_API_METRICS_WORKER_LABEL` is accepted and ignored: one process
serves all requests, so there is nothing to merge (`metrics_multiworker.py` not ported).

## 3. Tracing (OTel)

`opentelemetry` + `opentelemetry_sdk` + `opentelemetry-otlp` (HTTP/protobuf, endpoint from
`HINDSIGHT_API_OTEL_*`/standard `OTEL_EXPORTER_OTLP_ENDPOINT`) + `tracing-opentelemetry`.
Span names as Python (`hindsight.recall_embedding`, …) and GenAI semantic attributes on LLM
spans. Disabled by default.

## 4. LLM request log (`llm_requests`, P1)

Every LLM/embedding/rerank/decision call records: bank, operation, scope, provider, model,
request/response per `llm_trace_detail` (`full` default — prompts and replies truncated
at `llm_trace_max_chars` 50 000; `metadata` stores none), filtered by
`llm_trace_scopes` / `llm_trace_exclude_scopes` and `llm_trace_enabled` (default true),
usage, latency, status, error, linked memory ids (`attach_memory_ids`). Written by a bounded
background writer (`tokio::mpsc`, batched multi-row INSERT every ≤ 250 ms or 200 rows) so
request latency is unaffected; drop + count (`hindsight.llm_trace.dropped`) when the
channel is full (doc 18 A5). Defaults match Python for parity; deployment docs recommend
`llm_trace_detail=metadata` in production (doc 18 C3). Retention: `llm_trace_retention_days`
(1). `GET /banks/{id}/llm-requests` lists them; pruning runs in maintenance (doc 10 §5).

## 5. Audit log (`audit_log`, P1)

`engine/audit.py`: who (api key id, transport), what (operation, bank, target ids),
outcome. The audit and LLM history writers share a bounded background queue.
The default is off, with a per-bank override and the global `AUDIT_LOG_ACTIONS`
allowlist. Destructive requests always log an INFO breadcrumb. All six audit/LLM
list, detail and statistics operations use the canonical authenticated bank and
reject tag-scoped callers. Audit lists omit bodies. LLM lists use a
2000-byte UTF-8 preview at the SQL boundary and group complete operation runs when
requested. Each detail endpoint returns the full stored payload within the trace
or audit recording policy. See D-112 for native audit redaction, size bounds and
historical status semantics.

## 6. Health

`/live` (process up, event loop responsive), `/ready` (migrations done, DB reachable,
models loaded), `/health` (JSON detail incl. DB and worker status — copy shape from
Python), `/version`.

`/version` returns `{api_version, features{…}}` (`VersionResponse`/`FeaturesInfo`,
`api/http.py`). **The control plane (web UI) hides pages and actions based on these flags**
(`knowledge_banks`, `sessions`, `observations`, `bank_config_api`, `file_upload_api`,
`document_export_api`, `document_import_api`, `audit_log`, `llm_trace`,
`store_document_text`, `bank_llm_health`), so each flag must be
`config value && feature implemented in this build`. A flag for a feature not built yet is
`false` even if its `HINDSIGHT_API_ENABLE_*` var is set (log one warning at startup);
then the UI never calls the missing routes. `api_version` = the Python version the build
is compatible with (`1.3.2` at the reference revision, doc 00), not the Rust crate version:
the UI shows it in the sidebar and clients may compare it.

## 7. Admin CLI (`hindsight-admin`, `clap` 4, D-011)

| Command | Phase |
|---|---|
| `run-db-migration [--schema]` | P0 |
| `openapi` (dump spec; used by CI diff, doc 11) | P0 |
| `reembed` (recompute embeddings after model change; batches, resumable) | P1 |
| `worker-status`, `decommission-worker(s)` | P1 |
| `repair-bank`, `rename-bank` | P1 |
| `backup` / `restore` (COPY-based per schema; same file format as Python) | P2 |
| `export-bank` / `import-bank` (transfer archive, doc 14) | P2 |
| `repair-knowledge-bank` | P2 |
| `chatgpt`, `cloud` | not ported |

Note: `hindsight/hindsight-cli/` is already a Rust **client** CLI (talks to the HTTP API);
it is unaffected and doubles as a smoke-test client for the new server.


## 8. Audit and history implementation reviews

Three measured rounds cover the shared transport and observability read paths.
The first combines grouped-run counting and key pagination using a window count,
with an exact count fallback for an off-end page, and converts selected JSON
payloads to UTF-8 bytes once in PostgreSQL. The second shares an immutable single
HTTP response frame and moves owned decoded payloads through the same bounded
redaction policy used for borrowed requests. The third serializes typed history
and statistics responses directly, avoiding an intermediate JSON object tree.
It also records a successful worker operation after its persisted state is known.

| Workload | Original median | Revised median |
| --- | ---: | ---: |
| Grouped run page, 32,000 matching log rows, offset 0 | 38.894 ms | 21.982 ms |
| Same group page, offset 2,500 | 29.239 ms | 15.505 ms |
| Same group page, offset 10,000 | 27.577 ms | 15.810 ms |
| SQL UTF-8 preview, 50 rows | 0.797 ms | 0.590 ms |
| SQL UTF-8 preview, 500 rows | 4.121 ms | 2.372 ms |
| Decode and scrub 400 KiB audit JSON, 200 repeats | 52.641 ms | 36.831 ms |
| Serialize 500 typed LLM previews, 100 repeats | 151.667 ms | 65.996 ms |

SQL comparisons used identical ordered IDs, group counts and complete preview
bytes on a disposable PostgreSQL 18 table with 40,000 rows. CPU comparisons
reused the native response and redaction code in an isolated Rust 1.100.1 release
build and asserted semantic JSON equality. The frame-capture and integration tests
additionally exercise truncation, UTF-8 boundaries, off-end group pagination and
bank-wide authorization under a restrictive tag scope.


## 9. Administrative implementation reviews

All native maintenance subcommands use Clap, and the version-2 ZIP archive streams
binary COPY from a repeatable-read snapshot. Restore validates table and column
compatibility before truncation, streams in one transaction, repairs identity
sequences and clears statistics caches. Portable bank archives reuse transfer
encoding and replay. Export requires no model provider. Rename acquires
native bank and name locks, defers foreign-key checks inside the transaction,
rekeys native and referenced cloud objects and rejects active claims. Reembedding
shares retain text, keyset batches and source compare-and-swap, builds concurrent
replacement indexes and retries the guarded swap. D-111 records backend and
resource limits and other compatibility differences.

| Workload | Original median | Revised median |
| --- | ---: | ---: |
| 40-table COPY catalog metadata, batched | 3.971 ms | 0.332 ms |
| Three eligibility probes, 300,000 rows and 100 banks | 0.846 ms | 0.571 ms |
| 32 staggered embedding jobs, concurrency 4 | 254.899 ms | 147.008 ms |

Round 1 batches the COPY schema catalog and moves SQLx byte buffers directly.
Round 2 combines the eligibility probes and set-based replacement-index plans,
checking the exact index predicate and operator class. Round 3 replaces per-wave
joins with bounded rolling completion while preserving source compare-and-swap.
All measured results matched the baseline metadata, counts or embedding outputs.


## 10. Model tracing and telemetry implementation reviews

The native recorder follows the pinned Python metric names, labels and histogram
bounds as verified against the running reference server. Operation contexts attach
model call scope, provider/model, usage and caller/operation IDs to traces. Native
OTLP HTTP/protobuf uses the OpenTelemetry SDK with bounded shutdown. The runtime
probe and watchdog use Tokio and an ordinary OS thread. D-109 and D-110 record
native payload projections, provider usage attribution and platform measurement
differences.

The common trace/audit writer maintains a 2,048-entry and 32 MiB serialized byte
budget, with at most 200 rows in a batch and a 250 ms first-entry flush deadline.
It groups schema and row kind, counts dropped batches, continues after database
errors and drains accepted writes during graceful shutdown. Model trace writes
fence against bank deletion and recreation; the audit history remains historical.

| Workload | Original median | Revised median |
| --- | ---: | ---: |
| 200,000 pool wait observations | 26.589 ms | 10.132 ms |
| 20,000 attribution snapshots of 1,000 source IDs | 987.470 ms | 0.106 ms |
| Serialize 200 batches of 30 queued model rows | 72.171 ms | 44.908 ms |

Round 1 caches the wait histogram and uses the atomic counter for the scrape
gauge. Round 2 shares immutable source attribution until a selected row is
written. Round 3 encodes each queued JSON row exactly once and joins the validated
JSON values for batched SQL insertion. The intermediate `RawValue` candidate
regressed from 119.3 to 141.6 ms on its paired benchmark and was discarded.
All accepted comparisons preserved measured counts, metadata or serialized bytes.

Cross-language CLI validation used four disposable PostgreSQL schemas. The pinned
Python `_backup` produced a 31-table version-2 archive that the Rust CLI restored
(5 rows). Rust `backup` produced a 34-table archive, including three additional
native checkpoints, and Python `_restore` restored the 31 common tables. Both
round trips preserved the mission, vector `[1,0,0]`, and binary file bytes
`00ff7abc`. A 3,311-byte portable export created without a configured model was
imported into a different named bank and schema with a local stub embedder. It
restored one document and one fact, the mission, and the expected re-embedded
vector `[0,1,0]`. Repair smoke tests rebuilt correctly predicated HNSW indexes and
repaired knowledge lexical state while preserving the existing embedding. The
knowledge repair dry run left the stored data unchanged.

## 11. Validation and coverage

All 12 pinned reference Doc 16 blackbox cases passed against the release binary,
including online reembedding, audit body projections, document trace deletion,
model-call attribution, full/metadata-only payloads, reasoning usage and caller
trace correlation. The reference and Rust Prometheus scrapes each retained and
recalled successfully. All 25 common Hindsight metric families have the same
metric type; Python emitted 26 families and Rust emitted 29. The macOS thread
count is the one unavailable reference family (D-110). Native worker/runtime and
compatibility alias gauges account for the additional four families.

The workspace default and all-feature suites each passed 305 tests, formatting,
warning-denied Clippy, minimal binary checks, warning-denied rustdoc,
`cargo deny`, config documentation and the OpenAPI contract (144 operations,
zero pending) passed. The launcher-only compatibility patch applies to the pinned
reference. A broad instrumented live run selected 219 tests across 25 targets;
217 passed and two hit `Db(PoolTimedOut)` while the blackbox shards saturated the
shared test cluster. Both passed on retry against a separate PostgreSQL 18
instance. Thirteen focused exact-build live tests and a separate regression for
refresh coalescing across different trace contexts passed. Coalescing preserves
the first accepted trace while comparing only caller authorization properties.

`make coverage` and the live profiles produce the HTML report at
`target/llvm-cov/html/index.html`. In the merged instrumented report, workspace
line coverage is **75.58%**, changed production files **77.79%**, and changed
executable lines **79.63% (4,878/6,126)**. The broad run was on the release
candidate before the final trace-label and refresh-deduplication corrections;
the focused regressions exercised those corrections. LLVM reported four
mismatched function profiles during the merge, so the figures are conservative
for the changed functions. On macOS the instrumented test executable linker
also reported the platform unwind-table size limit; ordinary fmt/Clippy checks
passed.

| Changed file (under `crates/`) | Line coverage |
| --- | ---: |
| `hindsight/src/bin/hindsight-admin.rs` | 45.10% |
| `hindsight/src/bin/hindsight-worker.rs` | 39.38% |
| `hindsight/src/lib.rs` | 0.00% |
| `hindsight/src/otel.rs` | 70.49% |
| `hs-api/src/audit.rs` | 87.50% |
| `hs-api/src/banks.rs` | 83.77% |
| `hs-api/src/extract.rs` | 83.08% |
| `hs-api/src/http.rs` | 85.19% |
| `hs-api/src/lib.rs` | no executable lines |
| `hs-api/src/mcp/dispatch.rs` | 82.78% |
| `hs-api/src/mcp/mod.rs` | 73.44% |
| `hs-api/src/metrics.rs` | 55.96% |
| `hs-api/src/observability.rs` | 80.33% |
| `hs-core/src/config/fields.rs` | no executable lines |
| `hs-core/src/context.rs` | 80.81% |
| `hs-core/src/lib.rs` | no executable lines |
| `hs-core/src/telemetry/context.rs` | 88.45% |
| `hs-core/src/telemetry/runtime.rs` | 75.00% |
| `hs-core/src/telemetry.rs` | 76.64% |
| `hs-engine/src/admin.rs` | 0.00% |
| `hs-engine/src/audit.rs` | 87.30% |
| `hs-engine/src/consolidation/llm.rs` | 86.46% |
| `hs-engine/src/consolidation.rs` | 89.37% |
| `hs-engine/src/ext/validator.rs` | 71.48% |
| `hs-engine/src/files/parsers.rs` | 55.11% |
| `hs-engine/src/files.rs` | 60.48% |
| `hs-engine/src/knowledge/providers.rs` | 67.38% |
| `hs-engine/src/knowledge.rs` | 82.74% |
| `hs-engine/src/lib.rs` | 100.00% |
| `hs-engine/src/llm_health.rs` | 21.12% |
| `hs-engine/src/mental_models/crud.rs` | 91.87% |
| `hs-engine/src/mental_models/refresh.rs` | 81.87% |
| `hs-engine/src/recall.rs` | 73.91% |
| `hs-engine/src/reembed.rs` | 88.35% |
| `hs-engine/src/reflect.rs` | 84.47% |
| `hs-engine/src/retain/curation.rs` | 89.47% |
| `hs-engine/src/retain/defense.rs` | 62.88% |
| `hs-engine/src/retain/extract.rs` | 57.47% |
| `hs-engine/src/retain.rs` | 94.71% |
| `hs-engine/src/telemetry.rs` | 92.00% |
| `hs-engine/src/transfer/replay.rs` | 71.30% |
| `hs-engine/src/transfer.rs` | 80.80% |
| `hs-engine/src/worker/maintenance.rs` | 88.02% |
| `hs-engine/src/worker.rs` | 83.93% |
| `hs-models/src/decide.rs` | 89.77% |
| `hs-models/src/embed/coalesce.rs` | 84.97% |
| `hs-models/src/embed/remote.rs` | 73.88% |
| `hs-models/src/embed.rs` | 86.30% |
| `hs-models/src/http.rs` | 75.83% |
| `hs-models/src/llm/telemetry.rs` | 93.91% |
| `hs-models/src/llm.rs` | 92.96% |
| `hs-models/src/local.rs` | 0.00% |
| `hs-models/src/rerank.rs` | 83.10% |
| `hs-store/src/admin/backup.rs` | 86.16% |
| `hs-store/src/admin.rs` | 78.59% |
| `hs-store/src/banks.rs` | 89.86% |
| `hs-store/src/document_mutations.rs` | 82.08% |
| `hs-store/src/documents.rs` | 88.50% |
| `hs-store/src/files.rs` | 73.67% |
| `hs-store/src/knowledge.rs` | 82.45% |
| `hs-store/src/lib.rs` | 100.00% |
| `hs-store/src/mental_models.rs` | 62.26% |
| `hs-store/src/migrations.rs` | 86.04% |
| `hs-store/src/observability/backlog.rs` | 0.00% |
| `hs-store/src/observability/writer.rs` | 80.09% |
| `hs-store/src/observability.rs` | 75.74% |
| `hs-store/src/observability_reads.rs` | 92.27% |
| `hs-store/src/pool.rs` | 85.05% |
| `hs-store/src/reembed.rs` | 93.08% |
| `hs-store/src/transfer/restore.rs` | 90.00% |
| **Combined** | **77.79%** | (27037/34755)

The standalone release administration flows and server startup/shutdown were
exercised by the cross-language CLI and blackbox smokes outside the instrumented
Rust harness. This accounts for the missing CLI/main, portable admin facade,
and process bootstrap coverage. Optional local ONNX inference, live cloud
storage/providers and Linux-only process/watchdog branches require external
assets or the corresponding platform. Uncovered in-process branches include
queue overflow, exporter shutdown/provider failures, uncommon cancellation and
PostgreSQL transport faults, malformed or unsupported archive inputs, rare
administrative interrupted index operations, provider refusal/retry handling,
and unused alternate request/trace projections. Focused writer tests exercise
bounded batching, failure recovery, exact bank identity, deletion/recreation,
OTLP flush, scoped audit access, protected bodies and the reembedding source
compare-and-swap. The release repair smoke independently verifies the index
predicate and knowledge repair dry-run behavior. No timing assertion is part of
the normal unit gate.
