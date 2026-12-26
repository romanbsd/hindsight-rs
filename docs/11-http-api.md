# 11 — HTTP API (`hs-api`)

Phase W1 (skeleton, health, banks, config, error mapping, OpenAPI diff), then each
endpoint group lands with its engine feature. Endpoint groups are independent → one agent
per group once the skeleton exists.

Python references: `api/http.py` (513 KB: request/response models L1–4700,
app factory/lifespan ~L4700–5300, routes after), `api/unknown_params.py`,
`api/observability.py`, `api/admission.py`, `api/disconnect.py`, `api/gzip_offload.py`,
`api/passthrough_headers.py`, `engine/response_models.py`, `docs/reference/openapi.json`.

## 1. Crates

| Need | Crate |
|---|---|
| Router, extractors | `axum` 0.8 |
| Middleware: gzip, CORS, request id, timeouts, body limit, trace | `tower-http` for compression, CORS, request IDs and tracing; Axum body limits and timeout mapping (D-094) |
| OpenAPI registration and export | Axum route registry + canonical reference operation metadata (D-093) |
| Optional Swagger UI at `/docs` | staged with remaining API tooling (D-093) |
| Multipart (file upload) | `axum::extract::Multipart` (`multipart` feature) |
| JSON | `serde_json`; large responses `serde_json::to_vec` (no orjson equivalent needed) |
| Admission control | `tokio::sync::Semaphore` + `tokio::time::timeout` on acquire |

## 2. Contract rules

- **Paths, methods, operation ids, tags, request/response JSON shapes and defaults must
  match `reference/openapi.json`.** CI job: dump Rust OpenAPI (`hindsight-admin openapi`),
  normalise (sort keys, drop descriptions/examples), diff against the reference; zero diff
  for implemented operations; operation IDs for later Doc 14–16 backend features are
  listed in `tests/openapi-pending.txt` until their implementations land (D-093).
- All public routes under `/v1/default/…`; health at `/health`, `/health/live`, `/health/ready`,
  `/version`, `/metrics`. The shorter `/live` and `/ready` are aliases;
  `/v1/version` is the reference's ingress-compatible capability alias.
- **Web UI acceptance:** the control plane (`hindsight/hindsight-control-plane`, Next.js)
  is used unmodified. Its server side calls this API through the generated TS client
  (`HINDSIGHT_CP_DATAPLANE_API_URL`, optional `HINDSIGHT_CP_DATAPLANE_API_KEY`) and gates
  features on `/version` flags (doc 16 §6). Its own `tests/` are vitest unit tests with
  mocked fetch, so they don't exercise this server; compatibility rests on the OpenAPI
  diff plus a W4 smoke run: control plane pointed at the Rust server, every page opened
  on a seeded bank, no failed API calls in its server log.
- Request models: `#[serde(default)]` for every optional field with the same default as
  Python; **unknown fields are accepted and ignored** (not `deny_unknown_fields`) but
  reported in an `x-ignored-params` response header (comma-joined names, query + body,
  computed once per route at startup) and logged at debug. Port `unknown_params.py`.
- Bank-id path parameter passes through **alias resolution** (`bank_aliases`) in one
  extractor (`BankPath`). Resolve canonical ID, internal ID and kind in one indexed
  read and pass existence to endpoints. Knowledge-bank-only routes refuse memory banks
  (and vice versa) there too.
- Datetimes: accept ISO-8601 with or without zone. Naive HTTP filter bounds use UTC,
  while retain event times and recall query timestamps use the bank timezone as specified
  by docs 01, 05 and 06. Serialize RFC 3339 with
  offset (`+00:00` like Pydantic; verify exact formatting against Python responses in
  golden tests — clients parse it, but system tests may string-compare).

## 3. Error mapping (D-036)

One `ApiError` newtype over `hs_core::Error` implements `IntoResponse` in the transport
crate (required by Rust coherence). Body is always FastAPI-style
`{"detail": <string | array>}`.

| Engine error | Status | Notes |
|---|---|---|
| request body/param invalid | 422 | `{"detail":[{"loc":[...],"msg":...,"type":...}]}` — mimic FastAPI shape; use a custom `Json`/`Query` extractor rejection |
| `BadRequest` (bad value, NUL byte in text, unsupported option) | 400 | Python maps `ValueError` → 400 in most routes |
| `NotFound` (bank, document, op, model) | 404 | |
| `Conflict` | 409 | |
| `Gone` (legacy profile/background endpoints) | 410 | |
| `Unauthorized` | 401 | with `WWW-Authenticate` when tenant extension says so |
| `Forbidden` | 403 | |
| `Rejected{status, reason}` (operation validator / memory defense) | validator's status | |
| `Overloaded` (admission wait exceeded, store shed) | 503 + `Retry-After` | |
| LLM content policy refusal | 422 | logged as warning |
| upstream timeout | 504 | |
| client disconnected | 499 | never actually seen by the client; for logs/metrics |
| anything else | 500 `detail = error message` (no traceback) | log with full chain |

## 4. Cross-cutting middleware (order outermost → innermost)

1. Observability: request span (`tracing`), HTTP metrics (`hindsight.http.*`, doc 16),
   `x-ignored-params` header injection.
2. Client-disconnect cancellation: a `CancellationToken` in request extensions cancelled
   when the connection drops (axum: drop guard on the handler future — when hyper drops
   the future, the guard cancels the token so spawned sub-tasks stop).
3. Gzip (minimum size `HINDSIGHT_API_GZIP_MIN_SIZE`; `HINDSIGHT_API_HTTP_GZIP_MIN_SIZE` is an accepted alias), configurable CORS and JSON body size limits (D-094).
4. Auth/tenant (doc 13) → builds `RequestContext` (doc 01 §4); passthrough headers copied
   into `ctx.extra_headers`.
5. Admission control per lane (recall, reflect, retain…: `max_in_flight`,
   `max_wait_seconds`) → 503 + `Retry-After` (`admission.py`).

## 5. Endpoint groups (agent split)

| Group | Paths (prefix `/v1/default`) | Engine doc | Phase |
|---|---|---|---|
| Health/meta | `/health`, `/live`, `/ready`, `/version`, `/metrics` | 16 | P0 |
| Banks & config | `/banks`, `/banks/{id}` (PUT/PATCH/DELETE), `/banks/{id}/config` (GET/PATCH/DELETE), `/banks/{id}/stats`, `/banks/{id}/memories` (DELETE), `/banks/{id}/profile`+`/background` (legacy, 410/compat), aliases, `/bank-template-schema` | 01, 02 | P0 (aliases P1) |
| Retain | `/banks/{id}/memories` (POST retain), `/banks/{id}/files/retain` | 05, 14 | P0 / P1 |
| Recall/reflect | `/banks/{id}/memories/recall`, `/banks/{id}/reflect` | 06, 07 | P0 |
| Memories | `/memories/list`, `/memories/{mid}` (GET/PATCH), `/memories/{mid}/history`, invalidate/restore, `/graph`, `/entities*`, `/tags` | 02, 14 | P0 list/get, P1 rest |
| Observations | `/observations/tree`, `/observations/scopes`, `/consolidate`, consolidation status | 08 | P1 |
| Mental models / pages / directives | doc 09 paths, `/pages/*` and `/knowledge-base/*` aliases | 09 | P0 CRUD+refresh, P1 pages |
| Documents | `/documents*` (list/get/delete/batch delete/reprocess/chunks/history), `/chunks/{id}` | 14 | P0 list/get/delete, P1 rest |
| Operations | `/banks/{id}/operations*` | 10 | P0 |
| Webhooks | `/banks/{id}/webhooks*`, deliveries | 10 | P1 |
| Audit / LLM requests | `/audit-logs`, `/llm-requests` | 16 | P1 |
| Transfer & templates | export/import/clone, templates, document-transfer, attachments, file download | 14 | P2 (attachments P1) |
| Sessions | `/sessions*` | 15 | P2 |
| Knowledge banks | `/knowledge-banks*` | 15 | P2 |
| Prompt preview | `/prompts/preview` | 05 | P1 |

Each handler is thin: parse → `ctx` → `engine.method(...)` → map to response model.
**One request type per engine operation** (doc 18 A7), defined next to the engine method
(e.g. `hs-engine::recall::RecallRequest`) with Serde; HTTP and MCP both deserialize
into it, so their fields can't drift (Python needs a test for that). Partial-update inputs
use `Option<Option<T>>` (absent vs explicit null).
Response projections live in the associated endpoint modules, or use a typed engine
response whose serialization explicitly matches the contract. Recall, Reflect, preview,
history and page export serialize their existing typed responses directly.

## 6. Lifespan

Startup: load config (doc 01) → connect pool → run migrations (doc 02 §4) → dimension
check → init models (embeddings/reranker warm-up, can be lazy with
`HINDSIGHT_API_LAZY_RERANKER`) → start worker (if enabled) and maintenance loops → serve.
`/ready` false until all done. Graceful shutdown on SIGTERM: stop accepting, drain HTTP,
worker shutdown (doc 10 §2).

## 7. Tests

- OpenAPI diff test (CI gate).
- `axum::Router` + `tower::ServiceExt::oneshot` tests per group for status codes, defaults,
  `x-ignored-params`, 422 shape.
- Python client SDK (`hindsight-clients/python`) run against the Rust server = system tests
  (doc 17).


## 8. Implemented surface

The Doc 11 router registers the monitoring, bank/config/alias, retain, recall,
reflect, memory/graph/entity/tag reads, documents and chunks, observations,
mental-model, page, directive, operation, webhook and prompt-preview groups.
The checked-in reference contains 144 operations. The registered surface
contains 94, and the 50 operations in `tests/openapi-pending.txt` have backend
dependencies in Docs 14–16. The admin `openapi` command and
`/openapi.json` expose the same actual route registry and canonical wire schemas.
CI enforces the allowlist and exercises the API on PostgreSQL 18; integration
tests validate JSON responses against the reference independently (D-093).

Admission controls cover retain, recall and reflect per the reference lanes.
Handlers, including those with bank transactions, are native Send futures: a client
disconnect drops the handler future and rolls back an open transaction. Startup opens the model and
storage resources, warms the reranker unless lazy initialization is configured,
and optionally starts the embedded worker. The health readiness probe observes
database availability and worker initialization, and reports pool acquisition latency separately. Configurable request limits,
CORS and timeouts, native logging, request IDs and HTTP metrics are provided
(D-094). Transport auth context is ready for the Doc 13 extension slice.

Operation payload visibility and queued document reprocess follow D-095.
Bank reads, observation-tree bounds and provider-health behavior follow D-096.
Read-only previews reuse production prompt and extraction logic (D-097).

## 9. Verification

Under Rust 1.100.1 and PostgreSQL 18.7, 246 tests passed with the default features
and with all features. The PostgreSQL 18 integration suites passed 146 tests
(12 new HTTP tests included), plus seven ignored library tests. The native
text2date recall test requires the pinned external weights and was omitted from
this environment. Formatting, Clippy with warnings denied, rustdoc with
warnings denied, dependency audit, golden fixtures, and the live admin
OpenAPI check passed. The OpenAPI check verifies 94 operations and 50 staged
operation IDs.

The unmodified reference Python SDK completed live bank CRUD, synchronous retain,
list, recall, asynchronous retain processed by the embedded worker, mental-model,
directive and folder creation, and Reflect against the built Rust API. The local
Ollama models were `bge-small-en-v1.5:latest` and
`qwen4:35b-a3b-dflash2-nvfp4`. The API returned 94 OpenAPI operations and
closed successfully after SIGTERM. The standalone worker also returned healthy
readiness and Prometheus metrics and closed successfully after SIGTERM.

`make coverage` and the serial PostgreSQL integration suites produced 83.04%
workspace line coverage and 83.74% HTTP crate line coverage. The full
report is generated in `target/llvm-cov/html/index.html`. The lower-covered
transport branches include optional recall/reflect expansion
shapes, pagination and graph filter combinations, provider connection errors,
and admission saturation or global timeout. Recall/Reflect engine tests exercise
underlying retrieval and synthesis behavior. Startup, real HTTP serving, and
shutdown are covered by process-level smoke tests outside the instrumented
unit/integration run. Startup failure branches remain outside that smoke.
The config field catalog and module-only files have no independent line coverage row.

| Changed Rust source | Line coverage |
|---|---:|
| `hindsight/src/bin/hindsight-admin.rs` | 0.00% |
| `hindsight/src/bin/hindsight-api.rs` | 0.00% |
| `hindsight/src/bin/hindsight-worker.rs` | 0.00% |
| `hindsight/src/lib.rs` | 0.00% |
| `hs-api/src/banks.rs` | 82.77% |
| `hs-api/src/contract.rs` | 98.28% |
| `hs-api/src/dry_run.rs` | 95.65% |
| `hs-api/src/error.rs` | 97.06% |
| `hs-api/src/extract.rs` | 77.84% |
| `hs-api/src/http.rs` | 77.71% |
| `hs-api/src/lib.rs` | No executable row |
| `hs-api/src/local.rs` | 87.12% |
| `hs-api/src/memory.rs` | 65.07% |
| `hs-api/src/memory/documents.rs` | 91.08% |
| `hs-api/src/memory/graph_view.rs` | 80.79% |
| `hs-api/src/metrics.rs` | 100.00% |
| `hs-api/src/models.rs` | 89.18% |
| `hs-api/src/operations.rs` | 86.18% |
| `hs-api/src/preview.rs` | 93.90% |
| `hs-core/src/config/env.rs` | 87.55% |
| `hs-core/src/config/fields.rs` | No executable row |
| `hs-core/src/config/resolver.rs` | 97.04% |
| `hs-core/src/time.rs` | 93.94% |
| `hs-engine/src/consolidation.rs` | 94.04% |
| `hs-engine/src/consolidation/prompt.rs` | 83.88% |
| `hs-engine/src/consolidation/scope.rs` | 74.69% |
| `hs-engine/src/consolidation/tree.rs` | 90.74% |
| `hs-engine/src/engine.rs` | 68.53% |
| `hs-engine/src/lib.rs` | 100.00% |
| `hs-engine/src/llm_health.rs` | 77.85% |
| `hs-engine/src/mental_models/export.rs` | 91.24% |
| `hs-engine/src/recall.rs` | 68.27% |
| `hs-engine/src/recall/decision.rs` | 77.35% |
| `hs-engine/src/reflect.rs` | 84.07% |
| `hs-engine/src/reflect/prompt.rs` | 72.82% |
| `hs-engine/src/retain.rs` | 94.09% |
| `hs-engine/src/retain/dry_run.rs` | 90.83% |
| `hs-store/src/banks.rs` | 86.89% |
| `hs-store/src/banks/statistics.rs` | 93.68% |
| `hs-store/src/consolidation.rs` | 97.71% |
| `hs-store/src/documents.rs` | 93.25% |
| `hs-store/src/http_reads.rs` | 76.32% |
| `hs-store/src/lib.rs` | 100.00% |
| `hs-store/src/observations.rs` | 95.24% |
| `hs-store/src/operations.rs` | 91.68% |
| `hs-store/src/pages.rs` | 87.37% |
| `hs-store/src/webhooks.rs` | 92.18% |
| `hs-store/src/worker.rs` | 90.82% |


## 10. HTTP read and request-path optimization

Bank profile PUT/PATCH validates and commits the name and override patch atomically
under the bank advisory lock (D-096). Listing reads profiles directly from the returned
bank rows, layering tenant configuration once. Shared pagination and tag-query
validation preserve each endpoint's existing bounds and error policy. Query fields and
body descriptors are compiled once from OpenAPI. The middleware parses query parameters
once and defers validation errors to the typed extractor so path and body error
precedence is preserved. Document chunk pages check document existence and retrieve
their count and rows in the same statement.

One shared application state holds immutable startup configuration, runtime services,
admission lanes registered with the routes, and the serialized OpenAPI response.
Page-tree details and freshness share a repeatable-read snapshot (D-098).
The HTTP date serializers emit the same UTC offset and microsecond precision as the
reference without an intermediate JSON tree. Serde remote projections keep the
engine evidence and persisted timestamp encodings unchanged. Direct page ordering retains explicit
tie-breakers, null ordering and keyset filters. Public child summaries project only
their required fields (including legacy retain item counts) from one ordered snapshot.

### Reproduce performance comparisons

Run against a disposable PostgreSQL 18 database with pgvector using Rust 1.100.1.
The SQL script uses temporary fixtures. The Rust benchmarks use isolated schemas
and test parity before reporting timing. The second SQL run includes mixed direct and
inherited entity links.

```sh
psql "$HINDSIGHT_STORAGE_TEST_URL" -X -f scripts/benchmark-http-reads.sql
cargo test --release --locked -p hs-api -p hs-engine -p hs-store --lib \
  benchmark_http_ -- --ignored --nocapture --test-threads=1
```

### Measurements and decisions

PostgreSQL 18.7, local Apple Silicon, warm temporary data (120,000 memory
rows, 40,000 documents, 16,000 entities, 100,000 operations and 4,000 webhooks).
Times are medians in milliseconds. Server-only SQL tests exclude client transport
and decoding; the release tests for operation and webhook pages and children also
include the client. Background compilation and other load caused variation
between runs, so these are comparative measurements rather than latency targets.

| Candidate | Baseline | Candidate | Decision |
|---|---:|---:|---|
| Memory direct ordering, offset 5,000 | 135.537 | 108.792 | Keep simpler query; three of four runs improved, one measured 35.632 to 41.959 |
| Documents direct ordering, offset 2,000, indexed | 51.436 | 1.391 | Keep |
| Page entity lookup, with direct and inherited links | 1.596 | 1.516 | Keep bounded lookups from the memory links; a separate run measured 1.473 to 1.093 |
| Document counts, grouping the page's memory references | 0.304 | 0.305 | Keep existing indexed per-document counts; other runs favored them |
| Operation count and page, end-to-end (20,000 operations) | 6.424 | 5.350 | Keep one statement |
| Webhook count and page, end-to-end (4,000 subscriptions) | 3.767 | 2.326 | Keep one statement |
| Child summaries, end-to-end (2,500 children) | 210.850 | 41.744 | Keep streamed narrow projection |
| Default document ordering index, first run | 18.497 | 0.069 | Keep migration 0005 |
| Webhook history index, first run | 367.259 | 0.058 | Keep migration 0005 |

Migration 0005's paired write test alternated 11 measured trials of 2,000 inserts,
updates and deletes on equal-size indexed and unindexed fixtures. Documents took
81.042 ms versus 90.260 ms (median paired overhead 11.9%). Operations took
205.831 ms versus 207.300 ms (median paired overhead 10.9%). The fixture indexes
occupied 2,592 KiB and 808 KiB. Earlier sequential measurements varied with
concurrent compilation; the paired comparison is the write-cost estimate.

The operation count/page and narrow-child SQL-only comparisons were slower in
some runs. Transferring and decoding the actual projections together with the
fewer calls reduced the measured client time.

Release Rust results on the same host (elapsed time across all repetitions):

| Candidate | Baseline | Candidate | Decision |
|---|---:|---:|---|
| Borrowed edge identity keys, 30 × 30,000 edges | 881.0 ms | 388.7 ms | Keep |
| Reused sparse entity weights, 20 × 30,000 rows | 582.3 ms | 352.9 ms | Keep |
| Borrowed leftover feature rows, same fixture | 221.3 ms | 0.924 ms | Keep |
| Exact top three related leaves, 1,000 × 10,000 scores | 556.8 ms | 40.3 ms | Keep |
| Owned Send transaction callback, median 200 writes | 2,255 ms | 1,869 ms | Use native Send handlers for profile writes; retain shared LocalSet for the other higher-ranked callbacks (D-094) |
| Single-pass typed body, 1,000 × 100 retain items | 162.3 ms | 160.2 ms | Keep contract-based decoding; the prototype also fails last-value-wins duplicate keys and omits ignored-field tracking |
| Cached metrics handles, 100,000 requests | 195.2 ms | 26.7 ms | Keep |

The owned callback prototype commits the returned transaction and rolls back on
error. Changing all existing bank-transaction callbacks to return ownership of
the transaction would require changes throughout retain, worker, and mental-model
execution. Profile writes now run directly on the Axum runtime. The existing
transaction API and bounded local executor remain for operations dependent on it.
The graph and tree benchmarks assert identical edge membership, feature weights,
and top-three ordering, including tied similarities.


### Verification after optimization

Rust 1.100.1 and PostgreSQL 18.7. Both workspace feature configurations passed
248 tests. The instrumented PostgreSQL suites passed 146 tests and seven
additional library integration tests. The focused API test command passed 16
ignored tests, including the four API benchmark cases in its development build.
All six dedicated release benchmark tests also completed successfully. Formatting,
workspace Clippy with warnings denied, minimal-feature check, rustdoc with warnings
denied, dependency audit, config-doc and golden-fixture checks, and live admin
OpenAPI export passed. OpenAPI still matches 94 operations with 50 explicitly
staged operations.

Workspace line coverage is 82.49%, and the HTTP crate's line coverage is 82.06%.
The full per-file HTML report is generated at `target/llvm-cov/html/index.html`.
The release benchmark bodies are deliberately excluded from the instrumented
run, which reduces the aggregate percentages for the modules that contain them.
The uncovered HTTP timestamp adapter branches are the three absent-option arms
that Serde skips before invoking their serializers. Other transport branches
requiring provider responses, disconnect/timeout or admission saturation remain
part of the live-service and failure-injection verification boundary. Database
error handling, cancellation at specific lock/commit boundaries, and rare
malformed persisted metadata also remain partially covered. All newly added
database operations were exercised by the disposable PostgreSQL integration
suites, including empty pages and concurrent profile updates.

| File | Line coverage |
|---|---:|
| hs-api/src/banks.rs | 84.26% |
| hs-api/src/contract.rs | 98.73% |
| hs-api/src/dry_run.rs | 95.83% |
| hs-api/src/error.rs | 97.06% |
| hs-api/src/extract.rs | 72.06% |
| hs-api/src/http.rs | 76.35% |
| hs-api/src/local.rs | 43.07% |
| hs-api/src/memory.rs | 67.56% |
| hs-api/src/memory/documents.rs | 91.43% |
| hs-api/src/memory/graph_view.rs | 68.33% |
| hs-api/src/memory/wire.rs | 97.27% |
| hs-api/src/metrics.rs | 85.23% |
| hs-api/src/models.rs | 91.64% |
| hs-api/src/operations.rs | 89.75% |
| hs-api/src/preview.rs | 93.90% |
| hs-api/src/query.rs | 76.83% |
| hs-core/src/config/resolver.rs | 97.58% |
| hs-core/src/time.rs | 91.84% |
| hs-engine/src/consolidation/tree.rs | 84.46% |
| hs-engine/src/mental_models/crud.rs | 91.64% |
| hs-store/src/banks.rs | 87.11% |
| hs-store/src/http_reads.rs | 77.06% |
| hs-store/src/operations.rs | 71.64% |
| hs-store/src/pages.rs | 87.62% |
| hs-store/src/webhooks.rs | 91.75% |

## 11. Second HTTP optimization pass

Memory details and batch lookups fetch requested IDs directly, prefer live records
and consult archived records for missing IDs. Source summaries preserve order and
repeated references while staying bank-scoped. History reads select only the
current fact type, source IDs, history versions and public source summaries in a
repeatable-read transaction. Graph nodes and their bounded edges, document detail
and fact counts, operation detail and child summaries, and webhook existence and
delivery history share a database snapshot (D-098). Parent operation details
stream narrow child rows with the parent in the same statement. Operation lists
select only public metadata keys, including explicit nulls on nullable fields and legacy submission fallbacks. The required integer `items_count` is normalized to zero when its legacy value is unavailable (D-095). Existence checks avoid reading operation payloads.

Mental-model reads and mutations serialize through a shared projection. Bank
updates move configuration patches into the existing map and reuse a serialized
template schema. The route contract resolves the operation once and allocates
ignored-field tracking only for routes that can report ignored parameters. Memory
time axes and consolidation filters are typed, time bounds are parsed once, and
document cursors carry a typed ordering and timestamp. Recall and extraction
previews use native Send handlers. Reflect and mental-model previews still depend
on local futures. Cached metric handles use shared read locks for existing entries
(D-094).

List responses for memories, documents, chunks and entities use typed SQL rows
and serialize directly. A common counted-page decoder supports both empty and
nonempty results. Model, directive and bank lists fetch their rows and exact count
in one snapshot. Model freshness reads retain a consistent transaction where
required. Bank lists match narrow candidate rows before hydrating the selected
profiles. Scoped entity graph statistics are computed for the shortlisted visible
entities. Bank memory statistics use one grouped scan, including zero-count banks,
and timeseries queries exclude points after the requested window. Migration 0006
adds default-order indexes for memory and entity browse. A redundant but equivalent
leading timestamp bound lets the existing document index seek directly to a deep
keyset cursor (D-098).

### Reproduce the second performance pass

```sh
psql "$HINDSIGHT_STORAGE_TEST_URL" -X -f scripts/benchmark-http-pass2.sql
cargo test --release --locked -p hs-store --test http_pass2_bench -- \
  --ignored --nocapture --test-threads=1
cargo test --release --locked -p hs-api --lib benchmark_http_pass2_ -- \
  --ignored --nocapture --test-threads=1
cargo test --release --locked -p hs-store --lib benchmark_http_operation_reads -- \
  --ignored --nocapture --test-threads=1
```

### Measurements and decisions

Local PostgreSQL 18.7 and Rust 1.100.1 release builds. The SQL script uses temporary
fixtures with up to 120,000 memory units, 40,000 documents and 16,000 entities.
The client benchmarks compare decoded JSON values for parity and include client
decoding and serialization. Timings are median milliseconds on the local machine.
The SQL ranges below show two independent runs, which had different system load.

| Candidate | Baseline (ms) | Revised (ms) | Decision |
|---|---:|---:|---|
| 11. Typed memory list, 1,000 rows | 40.53 | 25.75 | Keep typed rows |
| 11. Typed document list, 1,000 rows | 30.76 | 24.68 | Keep typed rows |
| 11. Typed chunk list, 1,000 rows | 16.62 | 13.48 | Keep typed rows |
| 11. Typed entity list, 1,000 rows | 15.70 | 12.03 | Keep typed rows |
| 12. Scoped entity detail | 20.58 / 27.76 | 20.83 / 24.82 | Keep existing detail aggregation |
| 12. Explicit scoped entity predicate | 19.97 | 20.05 | Retain existing planner filter |
| 12. Scoped entity list, disjoint union only | 89.71 | 88.36 | Keep |
| 12. Scoped entity list, group before joining | 83.85 / 100.73 | 87.09 / 91.71 | Keep existing grouping, simplify the disjoint union |
| 12. Scoped entity graph | 81.58 / 148.81 | 68.53 / 122.90 | Keep shortlisted statistics |
| 13. Model count and page, server | 0.88 / 4.02 | 1.10 / 4.24 | Keep coherent count and page |
| 13. Directive count and page, server | 0.70 / 4.45 | 0.73 / 4.57 | Keep coherent count and page |
| 13. Model count and page, client | 9.94 | 9.53 | Keep coherent counted page |
| 13. Directive count and page, client | 23.90 | 19.01 | Keep coherent counted page |
| 13. Bank count and page, client | 14.83 | 18.64 | Keep coherent counted page with narrow candidate IDs (mixed client results) |
| 13. Bank count and page, server | 6.23 / 13.71 | 6.10 / 13.05 | Keep |
| 13. Operation count and page, client | 4.06 | 4.23 | Keep coherent counted page and narrow metadata |
| 13. Webhook count and page, client | 3.48 | 1.43 | Keep |
| 14. Grouped bank memory statistics | 25.24 / 56.01 | 13.39 / 30.90 | Keep |
| 14. Grouped dashboard document and harness statistics | 10.48 / 28.55 | 6.61 / 18.72 | Preserve independent optional-query deadline and error behavior |
| 14. Split coalesced timeseries predicate | 11.48 / 29.65 | 14.31 / 34.92 | Keep existing predicate |
| 15. Default memory offset page | 14.48 / 29.49 | 2.28 / 4.53 | Keep index |
| 15. Memory first page with exact count | 50.11 | 21.44 | Keep index |
| 15. Default entity offset page | 1.61 / 3.66 | 0.06 / 0.17 | Keep index |
| 16. Deep document keyset | 4.20 / 8.58 | 0.06 / 0.13 | Keep leading timestamp bound |
| 16. Document literal search with trigram index | 10.27 / 19.84 | 0.19 / 0.82 | Reject index because of write cost |
| 16. Short document literal search with trigram index | 10.51 / 20.87 | 10.38 / 20.52 | Keep existing substring search |
| 17. Metric handles, 10,000 requests per thread, 1 / 4 / 16 / 32 threads | 2.67 / 15.16 / 77.06 / 207.12 | 2.00 / 15.67 / 57.78 / 118.76 | Keep shared read locks |
| 17. Native executor, 250 calls per task, 1 / 4 / 16 / 64 tasks | 3.13 / 3.54 / 8.31 / 30.91 | 0.12 / 0.96 / 1.75 / 3.97 | Use native Send where supported |
| Child summary, previous paged read versus narrow stream | 50.70 | 20.11 | Retain narrow projection |
| Parent and child details, streamed | 23.28 | 24.36 | Keep a coherent single statement |

The parent-detail JSON aggregate prototype took 50.41 ms against a 35.90 ms
baseline in an earlier run. The retained streaming query avoids that aggregate
and preserves the creation-order child summaries and earliest start time.
The bank-count client result varied across runs (15.95 to 14.60 ms on the
first run). The production bank projection also avoids hydrating unselected rows.

The measured median paired insert overhead of the memory order index was
18.7% and 17.8%, and of the entity order index 10.1% and 13.2%. The indexes
occupied 6,168 KiB and 1,272 KiB on these fixtures. These write and space costs
are justified by the browse improvements. The 15 MiB trigram index increased
mixed document insert time by 467% and 510%, with negligible benefit for short
search strings. It is excluded from migration 0006. These results use synthetic
fixtures and do not predict production workload distributions.

### Verification after the second pass

Both workspace feature configurations passed 248 tests. All 13 live HTTP
integration tests passed, including archive precedence, bank-scoped source
lookups, repeated source IDs, typed time filters, empty and missing lookups and
cursor ties and mismatches. The coverage run passed 147 PostgreSQL integration
tests and seven additional library integration tests. The native temporal recall
case requiring external model weights was excluded. The additional filter and
cursor assertions passed in the instrumented HTTP suite. All seven benchmark
groups completed with result parity checks. Formatting, workspace Clippy with
warnings denied, minimal-feature build check, rustdoc with warnings denied,
dependency audit, golden fixtures, config-doc and live OpenAPI checks passed.
The live OpenAPI export matches 94 operations with 50 staged operations.

Final workspace line coverage is 82.55%, and HTTP crate line coverage is 81.19%.
The per-file HTML report is generated at `target/llvm-cov/html/index.html`.
The uninstrumented release benchmark bodies reduce the aggregate coverage for
`local.rs`, `metrics.rs` and the storage operation module. Remaining uncovered
production error paths include malformed database column types in the shared
counted-page decoder, database/transport failures, rare extractor rejection
paths and serialization failures for unrepresentable stored timestamps. The
major new browse filters, empty pages, lookup fallback, child ordering and
coherent detail reads have behavioral assertions in the live or benchmark suites.

| File | Line coverage |
|---|---:|
| hs-api/src/banks.rs | 82.57% |
| hs-api/src/contract.rs | 98.77% |
| hs-api/src/dry_run.rs | 95.83% |
| hs-api/src/extract.rs | 73.46% |
| hs-api/src/http.rs | 76.70% |
| hs-api/src/local.rs | 34.23% |
| hs-api/src/memory.rs | 83.46% |
| hs-api/src/memory/documents.rs | 92.13% |
| hs-api/src/memory/graph_view.rs | 66.47% |
| hs-api/src/metrics.rs | 50.93% |
| hs-api/src/models.rs | 92.07% |
| hs-api/src/operations.rs | 90.76% |
| hs-api/src/query.rs | 76.83% |
| hs-store/src/banks.rs | 87.00% |
| hs-store/src/http_reads.rs | 92.89% |
| hs-store/src/operations.rs | 69.33% |
| hs-store/src/pages.rs | 87.85% |
| hs-store/src/webhooks.rs | 92.02% |

### Shared request-buffer admission (D-116)

The process buffer budget reserves request-body capacity before HTTP and streamable MCP read the body. Unknown-length multipart requests reserve their configured aggregate limit. Bulk file, knowledge and transfer workers use the same capacity with estimated input/preparation weights. The per-request timeout and individual size bounds remain in effect.

Each multipart route enforces the same aggregate cap used for admission, including
2 MiB for metadata and framing. Downloads reserve up to 8 MiB before each native
slice or cloud range read. The last owner of each response chunk releases the
reservation. A smaller positive budget lowers the chunk size. A five-second
admission timeout before headers returns 503. After headers it interrupts the
stream, and clients can detect truncation from Content-Length. The budget
accounts for application payloads. Database drivers, codecs and network buffers
also consume memory.
