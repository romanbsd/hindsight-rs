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
  on `hs_work` and run claims for the notified schemas, debounced (≤ 1 notification-driven claim
  scan per schema per 50 ms). Each bounded wake burst shares one lease check and uses the
  same fair/backfill scheduler. A full `claim_batch` over all schemas still runs as a fallback every
  `worker_poll_interval_ms` — Rust default **5 000 ms** (Python 500 ms, D-021) — which also picks up
  `next_retry_at` retries and rows enqueued by Python workers (they don't notify).
  `PgListener` reconnects automatically; after a reconnect, run one full `claim_batch`
  (notifications sent while disconnected are lost). The system tests set the poll interval
  explicitly, so the default change doesn't affect them.
- `claim_batch`:
  1. slots: total `worker_max_slots` (10); per-type reservations
     `HINDSIGHT_API_WORKER_<TYPE>_RESERVED_SLOTS` (legacy `_MAX_SLOTS`); rest shared.
     The retain and batch-retain task spellings share one reservation. If both
     occur in a direct reservation map, the larger limit applies (D-090).
  2. schemas: all tenant schemas (tenant extension `list_tenants`, else `public`);
     discover schemas at startup, periodic fallback polls and listener reconnects.
     Refresh the cached list when notifications introduce a new schema.
     Workers probe for ready
     work in groups of up to 32 schemas. With multiple reserved pools, the probe
     returns ready operation types so both passes can skip empty pools. If a
     schema disappears, individual probes fall back to all eligible types.
     Every claim still checks eligibility and uses row locks. The first pass claims up to one task per pool per schema.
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
- Execute each claimed task as a multithreaded Tokio task (D-090), tracked in a `JoinSet`, with a
  per-type wall-clock ceiling (`_wall_timeout_for`, e.g. consolidation 7200 s) via
  `tokio::time::timeout` + `CancellationToken`.
- Completion: `completed` + `result_metadata`, `completed_at`. Failure: retry with
  `retry_count+1`, `next_retry_at = now + worker_task_retry_backoff_seconds (60)` until
  `worker_max_retries` (3), then `failed` + `error_message`. Typed deferrals:
  backpressure (`_backpressure_defer_seconds`), append conflict (jittered exponential,
  `_append_conflict_defer_seconds`), and a retain whose LLM provider refuses connections
  (jittered exponential up to five minutes, D-117) — re-pending without consuming a retry.
- Parent/child (`batch_retain`): parent completes when all children terminal; failed
  children summarized into parent error (`_summarise_child_error_messages`).
- Recovery at start: own `processing` rows (same worker_id) → `pending`
  (`reclaim_worker_claims`). The stale-claim reaper groups tenant candidates by worker ID
  and holds that worker identity lease across its eligible schemas (D-090).
- A separate claim monitor checks all active exact claim stamps per schema
  every 500 ms, including while the scheduler claims more tasks or drains.
  The pre-dispatch check and durable-write fencing still apply (D-090).
- Bulk file, knowledge, export, import and clone operations reserve estimated
  preparation memory from the process-wide buffer budget before dispatch.
  Jobs larger than the entire configured budget fail before enqueue or at
  dispatch. Waiting for temporary capacity respects cancellation and the task deadline
  (D-116). See `PROCESS_BUFFER_BUDGET_MB` in the configuration reference.
- Shutdown (SIGTERM): stop claiming, drain `worker_shutdown_drain_seconds` (20), cancel the
  rest, hand rows back to `pending` (`release_own_tasks`).
- Missing relation (tenant schema dropped) → skip schema, don't crash
  (`_is_missing_relation`).

## 3. Operations API

`GET /banks/{id}/operations` (filters status/type, pagination),
`GET /operations/{op}` (status, progress, `result_metadata`, children),
`POST …/cancel` (pending → cancelled; processing → cooperative cancel via token),
`POST …/retry` (failed, cancelled or deferred → pending), `DELETE …` (terminal only). Response schema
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
  carries `webhook_id` (or `"global"` for the env webhook), not the secret** (D-034, doc 18 A10):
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
  resolved IP for the request (custom `reqwest` DNS resolver), disable redirects and environment proxies (D-091).
- Delivery history: `GET /webhooks/{id}/deliveries` reads `webhook_delivery` ops; response
  body stored only if `webhook_expose_response_body`.
- Re-resolve and validate the current DNS answer for every delivery. A bounded,
  idle-expiring client cache reuses connections only for the same validated
  origin, address list and timeout. DNS changes require a newly pinned client
  (D-091). Creation, updates and delivery accept 1–300 seconds, defaulting to 30.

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

## 8. Implementation boundary

The standalone `hindsight-worker` starts the configured engine and database,
recovers claims and serves health, readiness, liveness and basic worker metrics.
Use `MemoryEngine::submit_batch_retain` to atomically enqueue a parent and its
document children. Each claim is fenced by its worker identity and claim
timestamp; successful and retry transitions merge existing checkpoint metadata.
The scheduler holds an exclusive worker lease, and shutdown releases unfinished
claims without spending a retry (D-090). Operation listing, status, children,
cancellation, retry and terminal deletion are available on the engine for Doc 11.

Retain and consolidation publication, mental-model refresh, vector index
maintenance and webhook delivery are dispatched by the worker. Graph maintenance
queues are populated before memory and document deletion and replacement; bounded
ANN repair and orphan cleanup use the existing storage and link builders (D-092).
Periodic jobs coordinate through database advisory locks and are cancelled on
shutdown. Webhooks use stable event identities, per-delivery IDs and current
subscription secrets. Extraction events are published with the final durable
checkpoint (D-091).

The HTTP operation routes and embedded API worker start belong to Doc 11.
The remaining file, transfer, memory-defense and knowledge-ingestion handlers,
session retention and observability integration follow their owning slices
(Docs 13–16). The worker claims only the operation types with implemented handlers.

Live PostgreSQL 18 integration coverage is in
`crates/hs-engine/tests/worker.rs` and runs in the storage CI job.

### Queue and maintenance efficiency

Batch children include parent linkage and position in the initial insert.
Parent roll-up uses an indexed JSONB membership predicate; an active child
short-circuits the aggregate, and finalization returns counts and at most three
failure messages. Crash recovery acquires the bank commit lock and processes
each affected parent once per bank. Public list and status reads project only
operation view fields. Enqueues returning known IDs execute the insert and transactional
notification together without returning inserted rows. Worker completion consumes its
JSON result and shares the exact typed claim identity with cancellation monitoring (D-090).
The monitor snapshots only claim stamps and returns only invalid claim positions,
avoiding cancellation-token clones and live timestamp retransmission. A fixed array
tracks counts for the six task kinds and work probes include only types with usable
slot capacity.

The FIFO claim path omits the empty priority parameter and ordering expression.
Explicit priorities and the serialization predicate preserve legacy null-key
consolidation handling. Migration 0004 indexes the effective serialization key and
restricts the worker-ID index to processing rows (D-090). Graph victim enqueues share a statement, and a scoped
`DELETE ... RETURNING` fences and consumes validated relink seeds in the same
transaction that writes the links. Empty cleanup phases skip database work. Entity-only batches finish within the first
bank transaction. Entity queue entries are consumed with bounded `DELETE RETURNING`
inside the same transaction that prunes them. ANN repair queries run only for fact types represented by surviving
claimed seeds (D-092). Vector reconciliation selects eligible banks before acquiring their bank commit
locks, then revalidates candidates under the lock. Webhook deliveries project current URL, secret
and HTTP settings. Concurrent misses for the same DNS-validated client key share
cache initialization (D-091). Recipient matching precedes event construction so
retains without subscriptions need neither event UUIDs nor delivery payloads.

### Paired release measurements

PostgreSQL 18 fixture, Rust 1.100.1, optimized builds on the local machine.
The PostgreSQL comparisons verify claim IDs, exact live stamps, parent
summaries and the set of scheduled vector jobs. The webhook comparison
revalidates local DNS and drains every response.

| Comparison | Prior median | Candidate median |
|---|---:|---:|
| 101 claim checks, 99 live (one schema) | 13.117 ms | 0.686 ms |
| Active parent check, 2,000 children | 3.182 ms | 0.131 ms |
| Terminal parent aggregation, 2,000 children | 2.907 ms | 2.888 ms |
| Claim 20 FIFO jobs, 6,000 queue rows | 1.913 ms | 1.911 ms |
| Claim 20 prioritized jobs, 6,000 queue rows | 29.604 ms | 29.722 ms |
| Vector sweep, 400 banks, six candidates | 195.356 ms | 10.394 ms |
| 100 pinned HTTP POST deliveries | 22.567 ms | 15.834 ms |

The split serialization-key anti-join was rejected after regressing both FIFO
and prioritized claims. Materializing bank priorities also showed no consistent
benefit. The retained FIFO path simplifies the ordering and binds; prioritized
claims keep the prior predicate and ordering. Parent aggregation binds the JSONB
membership key directly, avoiding repeated object construction during terminal
scans.

Reproduce with a disposable PostgreSQL 18 database:

```sh
HINDSIGHT_STORAGE_TEST_URL=postgresql://localhost/disposable \
  cargo test --locked --release -p hs-store --test worker_bench \
  benchmark_doc10_worker_operations -- --ignored --nocapture --test-threads=1
cargo test --locked --release -p hs-engine --lib \
  benchmark_pinned_webhook_client_reuse -- --ignored --nocapture
```

### Second optimization pass

Paired PostgreSQL 18 release measurements below use Rust 1.100.1. Index phases
reload the same 36,100 rows (6,000 pending, 100 processing, 30,000 completed)
before each phase, reversing the phase order to control for queue churn.
FIFO and priority claims are checked for identical ordered IDs, recovery for
identical worker and bank sets, graph repair for identical edge sets and
summaries, and enqueues for identical IDs. Integration tests also verify notification
visibility on commit and rollback.

| Comparison | Prior median | Candidate median | Decision |
|---|---:|---:|---|
| 1,000 claim checks, all live | 46.812 ms | 12.710 ms | Return invalid positions |
| 1,000 claims, five invalid | 53.852 ms | 15.414 ms | Retain |
| 1,000 claims, all invalid | 0.414 ms | 0.710 ms | Rare-case overhead |
| Enqueue and notify, one ID-only operation | 0.484 ms | 0.538 ms | Mixed across runs |
| Enqueue and notify, 64 operations | 1.650 ms | 1.575 ms | Retain one transactional statement |
| 16 tenant notices, lease checks and work probes | 2.015 ms | 1.611 ms | Coalesce bounded bursts |
| Graph maintenance, 32 orphan entities | 1.719 ms | 1.307 ms | One bank transaction |
| Graph maintenance, 24 world seeds | 11.462 ms | 10.838 ms | Probe represented fact types |
| Terminal parent aggregate and update, 2,000 children | 1.325 ms | 1.249 ms | Reject inconsistent gain |
| Effective-key index, FIFO claim 20 | 4.441 ms | 2.671 ms | Retain |
| Effective-key index, prioritized claim 20 | 502.629 ms | 9.437 ms | Retain |
| Effective-key index, 1,000 rows inserted, claimed, completed | 31.960 ms | 32.153 ms | 0.6% write overhead |
| Processing index, stale worker and bank discovery | 0.533 ms | 0.446 ms | Retain |
| Processing index, incremental write cost | 32.153 ms | 34.483 ms | 7.2% write overhead |
| Dynamic reservation SQL, two reserved pools and shared, old indexes | 5.060 ms | 6.959 ms | Reject |
| Dynamic reservation SQL, same pools, new indexes | 1.837 ms | 10.145 ms | Reject |

The processing-only worker index occupied 16 KiB versus 232 KiB for the
history-inclusive index on the same worker/status distribution. It retains
terminal worker IDs in the table. The smaller index and faster recovery lookup
justify its measured write overhead. The parent SQL alternative regressed on
an earlier run, so the existing short-circuit aggregate and final update remain.
The dynamic reservation query regressed even after indexing, so each pool
retains its existing fenced claim query. The enqueue path consistently reduces
a round trip per batch, with small and variable local timings for individual rows.

Repeat the paired comparisons with a disposable database:

```sh
HINDSIGHT_STORAGE_TEST_URL=postgresql://localhost/disposable \
  cargo test --locked --release -p hs-store --test worker_bench \
  benchmark_doc10_second_pass -- --ignored --nocapture --test-threads=1
```


### Third optimization pass

The worker uses one stamped-claim interface. Historical liveness queries remain
in the benchmark harness. Claim-monitor snapshots contain only schema names and
stamps, reservation counters are fixed-size arrays, and recovery returns counts,
a pending flag and distinct failed parent IDs from PostgreSQL. Terminal deletion
classifies deleted, missing and protected rows under the bank commit lock, and
consolidation reloads only its authoritative type, status and task payload.

The paired release fixture used PostgreSQL 18 and Rust 1.100.1. Scheduler and
reaper tests used 12 tenant schemas, and compared exact claimed IDs, recovery
counts, statuses, owners and retry counts. Retention discovery compared the
same table policies with and without public discovery functions. Operation list
tests used 24,000 queue rows with 2 KiB historical response bodies and compared
the complete 500-row pages and their continuation offsets.

| Comparison | Prior median | Candidate median | Decision |
|---|---:|---:|---|
| 12 tenants, only consolidation reservation available | 4.587 ms | 1.764 ms | Probe available task types |
| Recovery across 12 schemas, two abandoned worker IDs | 98.481 ms | 25.285 ms | Group by worker identity |
| Recovery across 12 schemas, one active worker lease | 74.551 ms | 15.532 ms | Group by worker identity |
| Retention discovery, tenant-only fallback | 0.534 ms | 0.170 ms | Discover fallback schemas once |
| Retention discovery, public helpers | 1.803 ms | 1.728 ms | Batch applicable helpers |
| Operation list, unfiltered | 1.693 ms | 1.535 ms | SQL projection and filter shapes |
| Operation list, webhook filter | 1.962 ms | 1.258 ms | Retain |
| Operation list, failed status filter | 1.839 ms | 1.692 ms | Retain |
| Operation list, failed webhook filter | 2.954 ms | 2.520 ms | Retain |
| Graph enqueue, new job | 0.580 ms | 0.560 ms | Reject mixed results |
| Graph enqueue, existing active job | 0.357 ms | 0.529 ms | Reject |
| 100 hidden webhook responses, immediate body | 4.169 ms | 4.841 ms | Reject drain |
| 100 hidden webhook responses, 2 ms delayed body | 15.907 ms | 355.460 ms | Reject drain |

The HTTP benchmark used the actual request construction path on loopback with
512-byte HTTP/1.1 responses. The bounded 5 ms drain reused one connection for
100 delayed responses where the current path opened 100 connections. Both
paths reused one connection for immediate responses. Draining delayed bodies
increased occupied worker time, so hidden deliveries still complete after
receiving the response status. The conditional graph enqueue prototype
regressed in the usual already-queued case, so the existing existence probe
and enqueue remain. Both alternatives are retained in the benchmark sources.

Operation views redact hidden webhook response bodies in SQL. The retention
sweep batches applicable public helper calls and shares a single catalog
discovery whenever a helper is missing. The same per-bank recovery locks,
claim timestamps and transaction-scoped webhook event grouping are preserved
(D-090–D-092).

Repeat using a **fresh disposable database**, since the benchmark installs
public discovery helpers in its second retention phase.

```sh
HINDSIGHT_STORAGE_TEST_URL=postgresql://localhost/disposable \
  cargo test --locked --release -p hs-store --test worker_pass3_bench \
  -- --ignored --nocapture --test-threads=1
cargo test --locked --release -p hs-engine --lib \
  benchmark_hidden_webhook_response_drain -- --ignored --nocapture
```
