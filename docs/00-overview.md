# Hindsight-RS: Rust Reimplementation — High-Level Design

Status: implemented v1 baseline. Verification and performance results are recorded in
[doc 17](17-testing.md) and [doc 18](18-architecture-review.md), with deferred and
unsupported behaviour recorded in [doc 19](19-deviations.md). Source of truth for
behaviour: the Python implementation in
`hindsight/hindsight-api-slim/hindsight_api/` (≈210k LOC, OpenAPI 1.3.2, DB head
`d8f3b1a6c2e9`).

**Reference revision:** `hindsightai/hindsight` commit
`f61278adf2a30b7377d2b85bff7b13956af4c977` (2026-12-16, `git describe`:
`integrations/openclaw/v1.3.0-13-gf61278adf`, `hindsight-api-slim` 1.3.2), checked out
unmodified in `hindsight/`, a git submodule pinned to that commit (`git submodule update
--init` after cloning). All specs, `docs/reference/*` and doc 19 describe this revision.
Moving to a newer reference is a deliberate change: bump the submodule, update this line, regenerate
`docs/reference/`, and review the upstream diff for behaviour that specs or doc 19 must
follow (`git -C hindsight log --oneline f61278adf..<new>`).

This document set tells development agents **what** to build, **in which
order**, **with which crates**, and **where in the Python code** to look for the exact rules.

Read this file first, then the spec for the module you own:

| # | Spec | Owns crate / module | Phase |
|---|------|---------------------|-------|
| 01 | [Foundation: workspace, config, errors, context, tokens](01-foundation.md) | `hs-core` | W0 |
| 02 | [Storage: Postgres schema, migrations, repositories, tags SQL](02-storage.md) | `hs-store` | W0–W1 |
| 03 | [LLM providers](03-llm.md) | `hs-models::llm` | W1 |
| 04 | [Embeddings, rerankers, decision models, date parser](04-embeddings-rerank.md) | `hs-models::{embed,rerank,decide,dates}` | W1 |
| 05 | [Retain pipeline](05-retain.md) | `hs-engine::retain` | W2 |
| 06 | [Recall (TEMPR retrieval)](06-recall.md) | `hs-engine::recall` | W2 |
| 07 | [Reflect agent](07-reflect.md) | `hs-engine::reflect` | W3 |
| 08 | [Consolidation & observations](08-consolidation.md) | `hs-engine::consolidation` | W3 |
| 09 | [Mental models, pages, directives](09-mental-models-pages.md) | `hs-engine::mental_models` | W3 |
| 10 | [Async operations, worker, maintenance, webhooks](10-worker-operations.md) | `hs-engine::ops`, `hs-worker` | W1–W2 |
| 11 | [HTTP API](11-http-api.md) | `hs-api::http` | W1–W4 |
| 12 | [MCP server](12-mcp.md) | `hs-api::mcp` | W2–W3 |
| 13 | [Auth, tenancy, extension points, memory defense](13-auth-tenancy-extensions.md) | `hs-engine::ext`, `hs-api` | W2/W4 |
| 14 | [Documents, files, attachments, transfer, templates](14-documents-files-transfer.md) | `hs-engine::{documents,files,transfer}` | W4 |
| 15 | [Sessions & knowledge banks](15-sessions-knowledge-banks.md) | `hs-engine::{sessions,kb}` | W5 (P2) |
| 16 | [Observability, audit, LLM traces, admin CLI](16-observability-admin.md) | `hs-core::telemetry`, `hindsight-admin` | W1/W4 |
| 17 | [Testing & parity strategy](17-testing.md) | all | continuous |
| 18 | [Architecture review: improvements over the Python design](18-architecture-review.md) | all | read before W0; benchmark gate end of W2 |
| 19 | [Deviations from the reference implementation](19-deviations.md) | all | continuous; updated with every deviating change |

Reference artifacts (generated from the live Python system, do not hand-edit):
- `docs/reference/schema.sql` — `pg_dump -s` after running all 129 Alembic migrations.
- `docs/reference/openapi.json` — the published OpenAPI spec (112 paths, 278 schemas).

---

## 1. What Hindsight is (one paragraph)

Hindsight is an agent-memory server. A **bank** is an isolated memory store. `retain`
ingests content: an LLM extracts typed **facts** (`world` / `experience`) with temporal
bounds, entities and causal relations; facts are embedded and linked into a graph
(entity / temporal / semantic / causal links). `recall` runs four retrieval arms in
parallel (semantic, BM25, graph link-expansion, temporal), fuses them with RRF, reranks
with a cross-encoder, applies recency/temporal/proof boosts and packs results into a token
budget. A background **consolidation** worker turns facts into deduplicated, evidence-backed
**observations**. **Mental models** (and their wiki-shaped variant, **pages**) are standing
LLM-written documents refreshed when consolidation produces new knowledge in scope.
`reflect` is an agentic loop (≤10 iterations) over mental models → observations → raw facts
that answers a question, shaped by the bank's mission, directives and disposition.
Everything is PostgreSQL + pgvector; long work runs as rows in `async_operations` claimed by
workers with `FOR UPDATE SKIP LOCKED`.

## 2. Goals and non-goals

### 2.1 The compatibility contract (hard requirements)

The Rust server is a **drop-in replacement** for `hindsight-api` / `hindsight-worker` /
`hindsight-admin`. That buys us, for free: the Next.js control plane, the existing Rust CLI,
all generated SDKs (Python/TS/Go/Rust), ~60 integrations, and the 150-story blackbox suite
in `hindsight-system-tests/` as our acceptance test.

1. **HTTP API**: same paths, methods, query params, JSON field names, defaults, status
   codes and error body shapes as `reference/openapi.json`. Unknown-field handling must
   match (see `api/unknown_params.py`). Generated OpenAPI must diff-clean against the
   reference (modulo ordering) — enforced in CI (doc 17).
2. **Database**: the Rust server must run against a database created by the Python server
   (schema head `d8f3b1a6c2e9`) and vice versa during the migration period. Same tables,
   columns, JSONB shapes (`banks.config`, `async_operations.task_payload`,
   `mental_models.structured_content`, …), same id formats (`chunk_id = {bank}_{doc}_{idx}`).
3. **Configuration**: same `HINDSIGHT_API_*` env var names, defaults and per-bank override
   semantics (68 configurable fields, see doc 01).
4. **MCP**: same tool names, argument names and descriptions (`mcp_tools.py`).
5. **Prompts**: LLM prompts and JSON-schema names are ported **verbatim** (the system-test
   stub matches on prompt substrings and schema names; eval quality depends on wording).
6. **Webhook payloads, metric names, audit-log rows**: same shapes.

### 2.2 Non-goals / explicitly dropped

| Dropped | Reason / replacement |
|---|---|
| Oracle 23ai backend (`engine/db/oracle.py`, `ops_oracle.py`, `sql/oracle.py`) | PG only. One concrete `PgStore`, no storage trait or dialect layer (doc 02 §5, doc 18 A8). |
| Subscription/OAuth LLM providers: `claude-code`, `openai-codex`, `chatgpt`, `cursor`, `github-copilot`, `xai-oauth`, `nous`, `antigravity` | Large, fragile, reverse-engineered auth flows. Defer indefinitely; config parser must reject them with a clear error. |
| `litellm-sdk` in-process providers, `litellmrouter` | Use LiteLLM *proxy* through the OpenAI-compatible provider. |
| Python-dynamic extension loading (`module:Class`) | Compile-time Rust traits + feature flags (doc 13). |
| `dateparser` / T5 query analyzers | Only `text2date` (ported, doc 04). |
| `jina-mlx`, `flashrank`, sentence-transformers torch paths | `fastembed`/ONNX Runtime covers local inference. |
| Python event-loop workarounds (`_cross_loop`, `_thread_limits`, `loop_lag`, `loop_watchdog`, `gzip_offload`, `metrics_multiworker`, `background_writes`, `permit_wait`, `profiling`) | Tokio multi-threaded runtime + `spawn_blocking` (doc 18 A11, D-051). |
| Embedded pg0 auto-start | P2: optional via `postgresql_embedded`; default requires `HINDSIGHT_API_DATABASE_URL`. |

### 2.3 Scope tiers

- **P0 — core parity** (must pass system-test stories for these): banks + config,
  retain (text; modes concise/verbose/verbatim/chunks/custom; chunking incl. JSON
  conversations/JSONL; entities; links; causal; tags; observation scopes; upsert/delta/append),
  recall, reflect (agent mode), consolidation, mental models + pages + directives,
  documents/chunks/memories browsing, entities, async operations + worker, MCP core tools,
  health/version/metrics, LLM providers {openai-compatible family, anthropic, gemini,
  vertexai, mock, none}, embeddings {local ONNX, tei, openai, cohere, google}, rerankers
  {local ONNX, tei, cohere-compatible, rrf, typesafe}.
- **P1 — production parity**: webhooks, audit log, `llm_requests` traces, bank templates,
  bank transfer/export/import/clone, document transfer, file retain (file→markdown),
  inline attachments + VLM slot, decision models (`hindsight`/`typesafe`), memory defense,
  multi-LLM failover/round-robin, OpenAI/Groq Batch API, bank aliases, observation tree,
  admission control, tenant auth (static keys, JWT/Supabase), vector-index & graph
  maintenance, consolidation strategies, entity labels, admin CLI.
- **P2**: sessions (watcher), knowledge banks (multimodal), alternative BM25 backends
  (`vchord`, `pg_textsearch`, `pgroonga`, `pg_search`), Chinese temporal periods,
  embedded Postgres.

## 3. Architecture

```
                ┌──────────────── hindsight (bin crate: hindsight-api / -worker / -admin) ─────────┐
                │                                                                                   │
 HTTP :8888 ──► │  hs-api ── axum Router ── /v1/default/... handlers ── DTOs (Serde)  ──┐          │
 MCP  /mcp  ──► │         └─ rmcp StreamableHttpService (tools) ─────────────────────────┤          │
                │                                                                         ▼          │
                │  hs-engine  MemoryEngine (Arc)                                                     │
                │    retain │ recall │ reflect │ consolidation │ mental_models │ documents │ ops     │
                │      │         │        │            │               │                            │
                │  hs-models  LlmProvider · Embedder · Reranker · DecisionModel · DateParser        │
                │  hs-store   PgStore (sqlx + pgvector): banks, units, entities, links, ops, …      │
                │  hs-core    Config + ConfigResolver · RequestContext · Error · tokens · telemetry │
                └───────────────────────────────────────────────────────────────────────────────────┘
                                     │                                   │
                               PostgreSQL 18 (pgvector, pg_trgm)   LLM / embedding / rerank APIs

 hindsight-worker = same binary, no HTTP data plane; runs WorkerPoller + maintenance loop
                    (+ /health, /metrics on :8889).
```

### 3.1 Workspace layout

```
hindsight-rs/
  rust-toolchain.toml        # Rust 1.100.1 pin, workspace minimum is 1.100
  Cargo.toml                 # [workspace], shared [workspace.dependencies]
  crates/
    hs-core/                 # no I/O except env reading; depended on by everything
    hs-store/                # sqlx; only crate allowed to contain SQL
    hs-models/               # LLM, embeddings, rerank, decision model, text2date
    hs-engine/               # business logic; depends on core, store, models
    hs-api/                  # axum HTTP + rmcp MCP; depends on engine
    hindsight/               # bins: hindsight-api, hindsight-worker, hindsight-admin
  prompts/                   # verbatim prompt texts (include_str!), see doc 01 §6
  migrations/                # sqlx migrations; 0001 = baseline from reference/schema.sql
  docs/                      # these specs
  hindsight/                 # upstream Python checkout (read-only reference)
```

Rule: **SQL lives only in `hs-store`** (mirrors Python's "memories store is the only code
allowed to name those tables"). Engine code calls typed repository methods.

### 3.2 Runtime model

- `tokio` multi-thread runtime. One `Arc<MemoryEngine>` shared by HTTP, MCP and worker.
- CPU-heavy work (ONNX inference, text2date, k-means for observation tree, big JSON) goes
  to `tokio::task::spawn_blocking` or a dedicated `rayon` pool — never on the reactor.
- Concurrency limits are `tokio::sync::Semaphore`s keyed by operation (Python:
  `_build_per_op_semaphores` in `llm_wrapper.py`, `recall_max_concurrent`, admission
  control in `api/admission.py`).
- Cancellation: every operation receives a `CancellationToken` (`tokio-util`) via
  `RequestContext`; worker cancellation of an `async_operations` row trips it.

## 4. Crate selection (summary)

Full rationale lives in each spec. The selected crates and version constraints
reflect the workspace manifests, with resolved versions pinned in `Cargo.lock`.

| Concern | Crate(s) | Notes |
|---|---|---|
| Async runtime | `tokio`, `tokio-util` (CancellationToken), `futures-util` | |
| HTTP server | `axum` 0.8, `tower`, `tower-http` (trace, cors, compression-gzip, request-id, limit) | |
| OpenAPI | Registered Axum route catalog and `serde_json` | Canonical operation metadata from `reference/openapi.json`, checked against all registered operations (D-093). |
| MCP | `rmcp` 3.16.x (`server`, `transport-streamable-http-server`, `transport-io`) | Official SDK. |
| Postgres | `sqlx` 0.8 (`postgres`, `uuid`, `time`, `json`, `migrate`, `runtime-tokio`, `tls-rustls`) | Raw SQL with `query_as!` where practical. Convert SQLx timestamps to Jiff at the store boundary. |
| Vectors | `pgvector` 0.4 (`sqlx`, `halfvec` features) | PostgreSQL vector binding. |
| LLM clients | `rig-core` 0.47 with `rig-reqwest` and optional `rig-vertexai` | Native Rig models, requests and provider responses (doc 03). |
| HTTP client | `reqwest` 0.13 (rustls) for Rig | Explicit request and connection deadlines for HTTP model calls. |
| Remote embeddings, reranking, decisions | `reqwest` 0.13 (doc 04) | Typed payloads for OpenAI-compatible embeddings, TEI, Cohere, Gemini, and System One. |
| JSON schema for structured output | `schemars` 1.x | Schema *names* must match Python's. |
| Local embeddings / rerank | `fastembed` 8.x (ONNX via `ort`) | Default BGE embeddings and hs-rerank-1. Runtime library is loaded when opening a local model. |
| Token counting | `tiktoken` 5 (`o200k_base` default, `count` without a token-ID vector) | Checked against the Python toktok-rs corpus. |
| Date parsing in queries | `text2date` 0.1.3 port with `safetensors`, `ndarray`, and Jiff | Install checksum-pinned hs-date-1 weights in the model cache (doc 04). |
| Dates/timezones | `jiff` 1.1 (`serde`, `tzdb-bundle-always`) | `Timestamp` for UTC instants, `civil::DateTime` and `TimeZone` for bank-local dates. |
| Cron | `croner` 5 (`std`, `jiff`, default features disabled) | Mental-model refresh schedules. |
| Glob/fnmatch | `glob` 0.3 | Consolidation strategy tag patterns, writable-tag patterns. |
| Object storage | `object_store` (aws, gcp, azure) | Same engine Python's `obstore` wraps. |
| File→markdown | `lopdf` 0.48, `zip` 9.9 and `roxmltree`, `calamine` 0.40, `mdream` 2.3 | Native `markitdown`-selected conversions and configured VLM OCR (D-037, D-105). |
| Caching | `moka` 0.12 | Resolved bank configuration, structured schemas, and bounded engine caches. |
| Config | `figment` (Env provider) + `dotenvy` | Flat `HINDSIGHT_API_*` → struct fields. |
| Errors | `thiserror` (libs), `anyhow` (bins) | |
| Telemetry | `tracing`, `tracing-subscriber`, `tracing-opentelemetry`, `opentelemetry-otlp`; `metrics` and `metrics-exporter-prometheus` for `/metrics` | Per-server recorder and OpenTelemetry tracing (doc 16). |
| Webhook signing / auth | `hmac`, `sha2`, `hex`, `subtle` | Compiled default, API-key and static-key tenant extensions. Supabase JWT extension remains deferred (D-101, doc 13). |
| Memory defense | `fancy-regex` (existing dependency version), `regex` | Pinned reference patterns and Unicode decimal digits (doc 13). |
| CLI | `clap` 4 (derive) | `hindsight-admin`. |
| Tests | PostgreSQL 18 with pgvector, `wiremock`, native Rust tests and JSON goldens | CI uses `pgvector/pgvector:pg18`. See the Python blackbox suite in doc 17. |

Anything not listed: prefer std / a few lines over a new dependency.

## 5. Cross-cutting conventions

- **Ids**: bank ids are caller-supplied TEXT; memory units / entities / ops are UUID v4;
  documents are TEXT (caller id or generated UUID string); chunks `"{bank}_{doc}_{idx}"`.
- **Time**: all timestamps `timestamptz` UTC; API emits ISO-8601 with offset. Bank
  `default_timezone` affects how naive LLM dates are interpreted (doc 05).
- **Tags**: `varchar[]`; filter modes `any | all | any_strict | all_strict | exact` +
  boolean `tag_groups` (and/or/not). One shared SQL builder (doc 02 §7).
- **Fact types**: `world`, `experience`, `observation` (CHECK constraint). LLM emits
  `assistant` → stored as `experience`.
- **Errors**: one `hs_core::Error` enum mapped to HTTP status + FastAPI-compatible body
  (`{"detail": ...}`) in `hs-api` (doc 11 §4).
- **Prompts**: never paraphrase. Port text and placeholder structure exactly; keep the Python
  file/line in a comment above each constant.
- **"ponytail" rule**: Python carries many hard-won edge-case fixes (issue numbers in
  comments). Port the behaviour, not the history. When skipping an edge case, leave
  `// ponytail: skipped <issue#> — <what breaks>` so it is greppable.
  If a user could notice the skip, also add a row to doc 19.
- **Deviations**: every intended difference from the Python reference is registered in
  [doc 19](19-deviations.md) (rule in `AGENTS.md` §1). Unlisted differences are bugs.

## 6. Delivery plan and parallelism

```
W0 (1 agent, ~1 wk) ─ workspace, hs-core types+config, hs-store baseline migration + pool,
                      PostgreSQL 18 test harness, prompts/ dir, CI.
                      ▼ freezes: domain types, Config, PgStore method signatures, Error.
W1 (6 parallel)     ─ A store repos │ B LLM providers │ C embed/rerank/text2date
                      D HTTP skeleton + DTOs + OpenAPI diff │ E ops/worker framework
                      F telemetry/metrics/health
W2 (4 parallel)     ─ retain (A,B,C) │ recall (A,C) │ banks/config/directives/memories/
                      documents/entities endpoints (A,D) │ MCP skeleton + core tools (D)
W3 (3 parallel)     ─ reflect (recall,B) │ consolidation (recall,B,E) │
                      mental models/pages (reflect, E)
W4 (P1, ~8 parallel)─ webhooks │ audit+llm traces │ templates+transfer │ files+attachments │
                      decision models │ memory defense │ tenancy/auth │ maintenance jobs
W5 (P2)             ─ sessions │ knowledge banks │ extra BM25 backends │ embedded PG
```

Each wave ends when its system-test stories pass (doc 17 maps stories → modules).
Interfaces frozen at the end of W0 (doc 01 §4, doc 02 §5, doc 04 §2) may only
change via a short ADR in `docs/adr/`.

## 7. Where to look in the Python code

| Area | Python entry points |
|---|---|
| Orchestration | `engine/memory_engine.py` (26k lines — use codegraph, don't read linearly), `engine/interface.py` |
| Retain | `engine/retain/orchestrator.py`, `fact_extraction.py`, `fact_storage.py`, `embedding_processing.py`, `engine/memories/pg/{retain,entity_resolver,links}.py` |
| Recall | `engine/search/{retrieval,fusion,reranking,tags,recall_boost}.py`, `engine/memories/pg/{recall,link_expansion}.py`, `engine/query_analyzer.py` |
| Reflect | `engine/reflect/{agent,tools,tools_schema,prompts,models}.py` |
| Consolidation | `engine/consolidation/{consolidator,prompts,triage}.py`, `engine/memories/pg/consolidation.py` |
| Mental models | `engine/mental_model_refresh.py`, `engine/reflect/{structured_doc,delta_ops}.py` |
| Worker | `worker/{poller,main}.py`, `engine/task_backend.py`, `engine/maintenance.py` |
| API | `api/http.py` (11k lines), `mcp_tools.py`, `api/mcp.py`, `api/admission.py`, `api/unknown_params.py` |
| Config | `config.py` (7k lines), `config_resolver.py` |
| Docs (behaviour in prose) | `hindsight-docs/docs/developer/*.md(x)` — especially `configuration.mdx` (3.5k lines) |

Tooling tips for agents: `codegraph_explore` with symbol names returns verbatim source plus
callers; the codebase-memory MCP has the whole monorepo indexed. Prefer them over reading
the giant files top to bottom.
