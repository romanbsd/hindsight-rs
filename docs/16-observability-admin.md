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

Exposed at `GET /metrics` in Prometheus text format. Crate: `prometheus-client`
(Prometheus' official Rust client); `opentelemetry-prometheus` is discontinued.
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
`hindsight.event_loop.{lag,stalls,stall_duration}` (Rust: tokio runtime metrics — expose
`tokio::runtime::RuntimeMetrics` worker busy/queue depth under these names or drop with a
`ponytail:` note), knowledge-ingest/search (P2). Labels as in Python (bank_id is **not** a
label by default — cardinality).

## 3. Tracing (OTel)

`opentelemetry` + `opentelemetry_sdk` + `opentelemetry-otlp` (HTTP/protobuf, endpoint from
`HINDSIGHT_API_OTEL_*`/standard `OTEL_EXPORTER_OTLP_ENDPOINT`) + `tracing-opentelemetry`.
Span names as Python (`hindsight.recall_embedding`, …) and GenAI semantic attributes on LLM
spans. Disabled by default.

## 4. LLM request log (`llm_requests`, P1)

Every LLM/embedding/rerank/decision call records: bank, operation, scope, provider, model,
request/response (truncated per config, or omitted when `llm_trace_store_payloads=false`),
usage, latency, status, error, linked memory ids (`attach_memory_ids`). Written by a
bounded background writer (`tokio::mpsc` + batch INSERT) so request latency is unaffected;
drop + count when the channel is full. `GET /banks/{id}/llm-requests` lists them. Retention
via maintenance (doc 10 §5).

## 5. Audit log (`audit_log`, P1)

`engine/audit.py`: who (api key id, transport), what (operation, bank, target ids),
outcome. Same background writer pattern. `GET /audit-logs`.

## 6. Health

`/live` (process up, event loop responsive), `/ready` (migrations done, DB reachable,
models loaded), `/health` (JSON detail incl. DB and worker status — copy shape from
Python), `/version`.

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
