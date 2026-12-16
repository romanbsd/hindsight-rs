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
| Middleware: gzip, CORS, request id, timeouts, body limit, trace | `tower-http` (`compression-gzip`, `cors`, `request-id`, `timeout`, `limit`, `trace`) |
| OpenAPI generation | `utoipa` 5 + `utoipa-axum` 0.2 (`OpenApiRouter`, `routes!`) |
| Optional Swagger UI at `/docs` | `utoipa-swagger-ui` (feature-gated) |
| Multipart (file upload) | `axum::extract::Multipart` (`multipart` feature) |
| JSON | `serde_json`; large responses `serde_json::to_vec` (no orjson equivalent needed) |
| Admission control | `tokio::sync::Semaphore` + `tokio::time::timeout` on acquire |

## 2. Contract rules

- **Paths, methods, operation ids, tags, request/response JSON shapes and defaults must
  match `reference/openapi.json`.** CI job: dump Rust OpenAPI (`hindsight-admin openapi`),
  normalise (sort keys, drop descriptions/examples), diff against the reference; zero diff
  for P0/P1 paths; P2 paths listed in an allowlist until implemented.
- All public routes under `/v1/default/…`; health at `/health`, `/live`, `/ready`,
  `/version`, `/metrics`.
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
  extractor (`BankPath`), and knowledge-bank-only routes refuse memory banks (and vice
  versa) there too.
- Datetimes: accept ISO-8601 with or without zone (naive = UTC); serialize RFC 3339 with
  offset (`+00:00` like Pydantic; verify exact formatting against Python responses in
  golden tests — clients parse it, but system tests may string-compare).

## 3. Error mapping

One `impl IntoResponse for hs_core::Error` (doc 01 §3). Body is always FastAPI-style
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
3. Gzip (min size `HINDSIGHT_API_HTTP_GZIP_MIN_SIZE`), CORS (config), body size limit.
4. Auth/tenant (doc 13) → builds `RequestContext` (doc 01 §4); passthrough headers copied
   into `ctx.extra_headers`.
5. Admission control per lane (recall, reflect, retain…: `max_in_flight`,
   `max_wait_seconds`) → 503 + `Retry-After` (`admission.py`).

## 5. Endpoint groups (agent split)

| Group | Paths (prefix `/v1/default`) | Engine doc | Phase |
|---|---|---|---|
| Health/meta | `/health`, `/live`, `/ready`, `/version`, `/metrics` | 16 | P0 |
| Banks & config | `/banks`, `/banks/{id}` (GET/PUT/PATCH/DELETE), `/banks/{id}/config` (GET/PATCH/DELETE), `/banks/{id}/stats`, `/banks/{id}/clear`, `/banks/{id}/profile`+`/background` (legacy, 410/compat), aliases, `/bank-template-schema` | 01, 02 | P0 (aliases P1) |
| Retain | `/banks/{id}/memories` (POST retain), `/files/retain` | 05, 14 | P0 / P1 |
| Recall/reflect | `/banks/{id}/memories/recall`, `/banks/{id}/reflect` | 06, 07 | P0 |
| Memories | `/memories/list`, `/memories/{mid}` (GET/PATCH/DELETE), `/memories/{mid}/history`, invalidate/restore, `/graph`, `/entities*`, `/tags` | 02, 14 | P0 list/get, P1 rest |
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
(`hs-engine::ops::RecallInput`, …) with serde + `ToSchema`; HTTP and MCP both deserialize
into it, so their fields can't drift (Python needs a test for that). Partial-update inputs
use `Option<Option<T>>` (absent vs explicit null).
Response models live in `hs-api::models` with `#[derive(Serialize, Deserialize, ToSchema)]`;
engine types are converted, not exposed, so engine refactors don't move the contract.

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
