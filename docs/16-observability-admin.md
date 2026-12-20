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
outcome. Same background writer pattern. `GET /audit-logs`.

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

## 7. Admin CLI (`hindsight-admin`, `clap` 4)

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
