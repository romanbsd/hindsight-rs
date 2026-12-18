# 10 — Worker, async operations, webhooks, maintenance (`hs-engine::worker`)

Phase W2 (queue + retain/consolidation/refresh handlers), W4 (rest). Two agents:
(a) poller/claiming/slots/shutdown + operations API, (b) webhooks + maintenance loops.

Python references: `worker/poller.py` (`WorkerPoller`, `claim_batch` L623,
`execute_task` L1203, recovery L1660, shutdown L2070), `worker/main.py`
(`hindsight-worker` entry), `worker/backpressure.py`, `engine/task_backend.py`,
`engine/memory_engine.py::_handle_*` task handlers (search `async def _handle_`),
`webhooks/{manager,models,url_guard}.py`, `memory_engine.py` webhook delivery (~L5990),
`engine/maintenance.py`, `engine/graph_maintenance.py`, `engine/vector_index_health.py`,
`operation_runs.py`, `engine/operation_metadata.py`.

## 1. Queue model

`async_operations` (doc 02) **is** the queue. Enqueue = INSERT with `status='pending'`,
`operation_type`, `task_payload` jsonb (`{"type": ..., ...}`), optional
`serialization_key` (ops with the same key run one at a time, FIFO — same document
retains, per-bank consolidation), `next_retry_at`. Enqueue assigns increasing
`created_at` timestamps within the bank commit lock, including siblings inserted
in one transaction (D-069).

For retain (D-067), a failed post-commit semantic refresh returns an error from
`run_queued_retain`. Retry the existing operation, preserving its
`result_metadata`; the committed document checkpoint includes the saved ANN
threshold and bypasses extraction preparation. The handler validates that
the operation still exists in its original bank before processing and returns
`NotFound` if either was removed. Checkpoint writes are guarded against a
vanished operation within the fact transaction (D-066, D-069).
`complete_operation` rejects a retain claim with a nonempty
`retain_ann_pending` map. A worker receiving that rejection while still owning
the claim must retry it using the ordinary retry policy.

Operation types and handlers:

| type | handler | phase |
|---|---|---|
| `retain`, `batch_retain` (parent with children) | retain pipeline (05) | P0 |
| `consolidation` | consolidation job (08) | P0 |
| `refresh_mental_model` | refresh (09) | P0 |
| `webhook_delivery` | §4 | P1 |
| `delete_documents` | bulk delete (14) | P1 |
| `file_convert_retain` | file → markdown → retain (14) | P1 |
| `graph_maintenance` | rebuild links after deletes (`graph_maintenance.py`) | P1 |
| `vector_index_maintenance` | build per-bank HNSW lazily (02 §3.2) | P1 |
| `export_bank`, `import_bank`, `clone_bank`, `export_documents`, `import_documents` | transfer (14) | P2 |
| `knowledge_ingest` | knowledge banks (15) | P2 |

## 2. Poller

- `hindsight-api` runs the worker in-process when `HINDSIGHT_API_WORKER_ENABLED=true`
  (default); `hindsight-worker` runs it alone with an HTTP port (8889) for `/health` and
  `/metrics`.
- **Wake-up** (doc 18 A2): every enqueue also runs `SELECT pg_notify('hs_work', <schema>)`
  in the same transaction (delivered on commit). Workers hold a `sqlx::postgres::PgListener`
  on `hs_work` and run a claim for that schema on notification, debounced (≤ 1 claim per
  schema per 50 ms). A full `claim_batch` over all schemas still runs as a fallback every
  `worker_poll_interval_ms` — Rust default **5 000 ms** (Python 500 ms) — which also picks up
  `next_retry_at` retries and rows enqueued by Python workers (they don't notify).
  `PgListener` reconnects automatically; after a reconnect, run one full `claim_batch`
  (notifications sent while disconnected are lost). The system tests set the poll interval
  explicitly, so the default change doesn't affect them.
- `claim_batch`:
  1. slots: total `worker_max_slots` (10); per-type reservations
     `HINDSIGHT_API_WORKER_<TYPE>_RESERVED_SLOTS` (legacy `_MAX_SLOTS`); rest shared.
  2. schemas: all tenant schemas (tenant extension `list_tenants`, else `public`);
     cheap EXISTS scan to find schemas with pending work; round-robin starting offset;
     first pass ≤ 1 claim per pool per schema, second pass backfills.
  3. per schema, one transaction:
     ```sql
     UPDATE async_operations SET status='processing', worker_id=$w, claimed_at=now(), started_at=now()
     WHERE operation_id IN (
       SELECT operation_id FROM async_operations
       WHERE status='pending' AND (next_retry_at IS NULL OR next_retry_at <= now())
         AND operation_type = ANY($types)
         AND (serialization_key IS NULL OR NOT EXISTS (
              SELECT 1 FROM async_operations p WHERE p.serialization_key = a.serialization_key
                AND p.status='processing'))
       ORDER BY created_at LIMIT $n FOR UPDATE SKIP LOCKED)
     RETURNING *;
     ```
     (Port the exact SQL from `ops_postgresql.py` claim functions — the above shows intent.)
- Execute each claimed task in its own `tokio::spawn` tracked in a `JoinSet`, with a
  per-type wall-clock ceiling (`_wall_timeout_for`, e.g. consolidation 7200 s) via
  `tokio::time::timeout` + `CancellationToken`.
- Completion: `completed` + `result_metadata`, `completed_at`. Failure: retry with
  `retry_count+1`, `next_retry_at = now + worker_task_retry_backoff_seconds (60)` until
  `worker_max_retries` (3), then `failed` + `error_message`. Typed deferrals:
  backpressure (`_backpressure_defer_seconds`), append conflict (jittered exponential,
  `_append_conflict_defer_seconds`) — re-pending without consuming a retry.
- Parent/child (`batch_retain`): parent completes when all children terminal; failed
  children summarized into parent error (`_summarise_child_error_messages`).
- Recovery at start: own `processing` rows (same worker_id) → `pending`
  (`recover_own_tasks`). Stale-claim reaper for crashed workers (check `maintenance.py`).
- Shutdown (SIGTERM): stop claiming, drain `worker_shutdown_drain_seconds` (20), cancel the
  rest, hand rows back to `pending` (`release_own_tasks`).
- Missing relation (tenant schema dropped) → skip schema, don't crash
  (`_is_missing_relation`).

## 3. Operations API

`GET /banks/{id}/operations` (filters status/type, pagination),
`GET /operations/{op}` (status, progress, `result_metadata`, children),
`POST …/cancel` (pending → cancelled; processing → cooperative cancel via token),
`POST …/retry` (failed → pending), `DELETE …` (terminal only). Response schema
`OperationResponse` (doc 00). Retention: `operation_retention_days` (0 = keep) via
`public.schemas_with_expired_operations`.

## 4. Webhooks

- Config: per-bank rows in `webhooks` (`url`, `secret`, `event_types[]`, `enabled`,
  `http_config {method POST|GET, headers, params, timeout}`) + one global webhook from env
  (`HINDSIGHT_API_WEBHOOK_URL`, `_SECRET`, `_EVENT_TYPES` default
  `consolidation.completed`).
- Events: `retain.completed`, `retain.extract_and_embed`, `consolidation.completed`,
  `consolidation.consolidating`, `consolidation.refreshing_mental_models`,
  `mental_model.refreshed` (+ refresh failed), `memory_defense.triggered`
  (models in `webhooks/models.py`; serialize with nulls omitted).
- `fire_event` inserts one `webhook_delivery` op per matching webhook. **The payload
  carries `webhook_id` (or `"global"` for the env webhook), not the secret** (doc 18 A10):
  Python copies `secret` into every `task_payload`, so it sits in the operations table
  forever (retention defaults to keep) and rotation doesn't reach queued deliveries. The
  delivery handler loads the current secret by id; rows written by Python that carry
  `secret` are still honoured (read-only compatibility). A deleted webhook → delivery is
  cancelled. Delivery handler sends with headers (user headers first, ours win):
  `Content-Type: application/json`, `X-Hindsight-Event`, `X-Hindsight-Event-Id`,
  `X-Hindsight-Delivery-Id`, and when a secret is set
  `X-Hindsight-Signature` = `X-Hub-Signature-256` = `sha256=` + hex(HMAC-SHA256(secret, body)),
  `X-Hindsight-Signature-V2` = `t=<unix>,v1=` + hex(HMAC-SHA256(secret, "<unix>." + body)).
  Crates: `hmac`, `sha2`, `hex`, `reqwest`.
- **SSRF guard** (`url_guard.py`) — mandatory, not optional: resolve host, reject
  loopback/private/link-local/metadata IPs unless explicitly allowed by config, pin the
  resolved IP for the request (custom `reqwest` DNS resolver), no redirects to blocked
  ranges.
- Delivery history: `GET /webhooks/{id}/deliveries` reads `webhook_delivery` ops; response
  body stored only if `webhook_expose_response_body`.

## 5. Maintenance loops (`maintenance.py`)

One `tokio` task per loop, each guarded by a PG advisory lock so only one process runs it:
consolidation reconcile (doc 08 §2), mental-model cron (doc 09 §4), retention pruning
(`llm_requests`, `audit_log`, operations, sessions — `public.schemas_with_expired_rows`),
graph/entity maintenance queues, vector index health (P1), bank stats cache refresh.

## 6. Crates

`tokio` (`JoinSet`, `time`), `tokio-util` (`CancellationToken`), `croner` (Jiff backend), `hmac`/`sha2`/
`hex`, `reqwest`, `rand` (jitter). No external queue (Postgres is the queue by design).

## 7. Tests

- Two pollers against one DB claim disjoint sets (SKIP LOCKED); serialization_key
  ordering; retry/backoff timestamps; shutdown hands rows back.
- Webhook signature golden values vs Python; SSRF guard table tests (IPv4/IPv6, DNS
  rebinding).
- System stories with `WORKER_ENABLED=true` for async retain/consolidation (doc 17).
