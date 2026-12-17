# 19 — Deviations from the reference implementation

The single list of every way the Rust server differs from the Python reference
(`hindsight/hindsight-api-slim` at the reference revision in doc 00 — commit `f61278adf`,
schema head `d8f3b1a6c2e9`, OpenAPI 1.3.2). If it isn't
here, the Rust server is expected to behave like Python, and any difference is a bug.

## How to maintain this file

- **Any change that makes Rust differ from Python adds or updates a row here in the same
  change** — spec edits and code PRs alike. That includes deliberately skipped edge cases
  (`// ponytail: skipped …` comments, doc 00 §5) when a user could notice them.
- Reference the row id (`D-012`) wherever the difference is implemented or specified: spec
  text, code comment, test name, `systest-enabled.txt` exclusions (doc 17).
- Ids are never reused. A reverted difference keeps its row with status `withdrawn`.
- **Status:** `planned` (specified, not built) → `implemented` (built and covered by a
  test that pins the Rust behaviour) → optionally `withdrawn`. `proposed` = pending a
  decision (doc 18 groups B and C); it doesn't change behaviour until promoted to `planned`.
- **Visible to:** `API` (HTTP/MCP clients), `DB` (data written, rollback to Python),
  `Config` (env vars, defaults), `Ops` (operators: startup, metrics, logs, deployment),
  `LLM` (what models see; may change extraction/answer quality), `none` (internal only).
- Not listed here: features not built *yet* in the current phase. Those are tracked by the
  system-test allowlist and the scope tiers (doc 00 §2.3). A row is needed only when the
  Rust behaviour for them is defined and differs (e.g. a 501 instead of the feature).
- Release notes for each Rust release list the rows whose status changed.

## 1. Removed or unsupported features

| Id | Area | Python | Rust | Visible to | Why | Spec | Status |
|---|---|---|---|---|---|---|---|
| D-001 | Database | PostgreSQL or Oracle 23ai | PostgreSQL only | Ops | One backend; no dialect layer | 00 §2.2, 02 §5 | planned |
| D-002 | LLM providers | `claude-code`, `openai-codex`, `chatgpt`, `cursor`, `github-copilot`, `xai-oauth`, `nous`, `antigravity`, `litellmrouter`, `litellm` SDK, custom `module:Class` | Configuration error for these providers. LiteLLM and Bedrock gateway URLs can use Chat Completions | Config | Direct Rig HTTP integration | 03 §3 | implemented |
| D-003 | Embedding providers | also `openai-codex`, `litellm-sdk` | Startup config error | Config | As D-002 | 04 §1 | implemented |
| D-004 | Reranker providers | also `flashrank`, `jina-mlx`, `litellm-sdk` | Startup config error | Config | ONNX via `fastembed` covers local inference | 04 §2 | implemented |
| D-005 | Query date analyzer | `text2date` (default), `dateparser`, T5 | `text2date` only; other values → config error | Config | Default analyzer is the only one ported | 04 §4 | implemented |
| D-006 | Extensions | Loaded at runtime from `module:Class` env vars | Compiled-in implementations chosen by name; any other `module:Class` → startup error | Config, Ops | No Python runtime | 13 §1 | planned |
| D-007 | Extension hooks | `LLMRequestExtension`, `ModelCallExtension`, extension HTTP/MCP routers | Not available until P2 (traits with noop default if ported) | Ops | Low demand; per-bank LLM config covers routing | 13 §5–6 | planned |
| D-008 | Text search backends | `native`, `vchord`, `pg_textsearch`, `pgroonga`, `pg_search` | `native` only; others → startup error until P2 | Config | Scope | 02 §6 | implemented |
| D-009 | Embedded Postgres | `pg0` auto-start when no database URL | `HINDSIGHT_API_DATABASE_URL` required (embedded is P2) | Ops | Scope | 00 §2.2 | planned |
| D-010 | Entity lookup | `trigram`, falls back to `full` (loads whole bank) when `pg_trgm` is missing | `trigram` only; `pg_trgm` created by the baseline migration, startup fails if it can't be | Ops | O(bank) fallback (doc 18 A13) | 05 §5.2 | planned |
| D-011 | Admin CLI | includes `chatgpt`, `cloud` | Not ported | Ops | Hosted-service specific | 16 §7 | planned |
| D-012 | Knowledge banks | Implemented | Routes return 501 with a message until P2; `/version` reports `features.knowledge_banks=false`, so the web UI hides them | API | Scheduled last; native deps | 15 | planned |
| D-013 | Event-loop metrics | `hindsight.event_loop.{lag,stalls,stall_duration}` measure the asyncio loop; watchdog dumps the loop's stack; per-worker `/metrics` merge (`METRICS_WORKER_LABEL`) | Same names, units and config vars, measuring the tokio runtime (probe task for lag, OS-thread watchdog for stalls; a stall = no worker free). No stack dump. New gauges `hindsight.runtime.{workers,alive_tasks,global_queue_depth}`. `METRICS_WORKER_LABEL` ignored (single process) | Ops | No asyncio loop | 16 §2.1 | planned |
| D-014 | PostgreSQL version | Supports older PostgreSQL versions | Requires PostgreSQL 18 | Ops | One supported server version for production, migrations and CI | 00 §2.2, 02 §2 | implemented |
| D-015 | Vector storage | Accepts multiple PostgreSQL vector backends | Native pgvector in `public` | Config, DB, Ops | One storage dialect with schema-qualified operators | 02 §1, §4 | implemented |
| D-016 | LLM Batch API | Provider job submission, status and retrieval for batch retain with OpenAI, Groq, Anthropic, Gemini, and Fireworks | The direct Rig completion integration exposes live calls and streams only | API, Ops | Batch jobs are a separate operation | 03 §5 | implemented |
| D-018 | Local LLM transports | Can launch llama.cpp for a local model; Ollama uses native chat for schema calls or a configured context window | llama.cpp requires an explicit external server URL. Ollama uses native chat for all local calls | Config, Ops, LLM | Use Rig's native provider models; the model layer manages no child processes | 03 §3 | implemented |

## 2. Changed defaults

| Id | Setting | Python default | Rust default | Visible to | Why | Spec | Status |
|---|---|---|---|---|---|---|---|
| D-020 | `HINDSIGHT_API_VECTOR_INDEX_MIN_ROWS` | `0` (3 partial HNSW indexes per bank at creation) | `10000` (exact scan below; indexes built lazily). Vectors wider than 2,000 dimensions always use exact search | Config, DB, Ops | Planning cost grows with index count (doc 18 A1); pgvector's vector HNSW operator class has a dimension limit. Threshold remains subject to the W2 benchmark | 01 §5.1, 02 §3.2 | implemented |
| D-021 | `HINDSIGHT_API_WORKER_POLL_INTERVAL_MS` | `500` | `5000` fallback poll; wake-up via `LISTEN/NOTIFY` | Config, Ops | Idle scans of every tenant schema (doc 18 A2). Python-enqueued rows wait up to 5 s. The config default and database notification are implemented | 01 §5.1, 10 §2 | planned |
| D-022 | `.env` precedence | The standalone entry point gives discovered `.env` values priority over process env | Process env takes priority over the optional `.env` in the working directory | Config | Explicit deployment values take precedence | 01 §5.1 | implemented |
| D-023 | Database command timeout | Separate asyncpg command and PostgreSQL statement timeouts | PostgreSQL cancels a query at the lower nonzero configured timeout | Ops | One timeout cancels the work at its source | 02 §2 | implemented |

## 3. Behaviour differences

| Id | Area | Python | Rust | Visible to | Why | Spec | Status |
|---|---|---|---|---|---|---|---|
| D-030 | Write concurrency | Same-bank writers commit concurrently; conflicts repaired by bespoke rechecks, deferrals (append conflict) and lock ordering | Writes commit one at a time per bank (`with_bank_commit` advisory lock) and re-plan when their version marker moved | API (operation timing, `retry_count`), Ops | Removes a class of race bugs (doc 18 A3). Python workers don't take the lock; in mixed deployments the version re-check still applies | 02 §5, 05 §5.4, 08 §4 | planned |
| D-031 | Concurrent appends | Second append deferred with jittered backoff (`ConcurrentAppendConflict`) | Second append waits for the lock, re-plans on the new body and commits; deferral only after the re-plan budget | API (latency, op status history) | Follows D-030 | 05 §6.3 | planned |
| D-032 | Consolidation lookup | One full recall per fact (interleave fusion over semantic, BM25, graph, temporal arms) | One batched semantic + BM25 query per LLM batch, interleaved per fact; no graph/temporal arms | LLM | Cost (doc 18 A4). The observations shown to the LLM may differ in rare cases, so consolidation results can differ | 08 §4 | planned |
| D-033 | Consolidation scope locking | Per-scope advisory locks, held across the LLM call | In-process scheduling keeps overlapping-scope groups apart; commit under the bank lock | Ops | Follows D-030 | 08 §3 | planned |
| D-034 | Webhook delivery rows | `task_payload` contains the webhook `secret`; delivery uses that copy | `task_payload` contains `webhook_id`; delivery loads the current secret; deleted webhook → delivery cancelled. Old rows with `secret` still honoured | DB, API (deliveries list), Ops | Secret at rest in a never-pruned table; rotation (doc 18 A10) | 10 §4 | planned |
| D-035 | LLM request log | Rows written inline with the call | Written by a bounded background writer: rows appear after ≤ 250 ms, and are dropped (and counted) under overload | API (`/llm-requests`), Ops | Off the request path (doc 18 A5) | 16 §4 | planned |
| D-036 | Error messages | 500 `detail` = Python `str(exc)` | 500 `detail` = Rust error message. Status codes and 4xx messages match Python; 500 messages are not guaranteed to be byte-identical | API | Different runtime | 11 §3 | planned |
| D-037 | File parsing | `markitdown` (default), `iris`, `llama_parse` | `kreuzberg` replaces `markitdown` (same parser name accepted); `iris`, `llama_parse` same APIs | API, LLM | No Python runtime. Markdown output differs, so facts extracted from files can differ | 14 §3 | planned |
| D-038 | Local models | sentence-transformers / torch CrossEncoder | ONNX Runtime via `fastembed`; target cosine ≥ 0.999 (embeddings), Spearman ≥ 0.99 (rerank) vs Python | LLM, DB (embeddings written) | No torch. Small numeric drift; vectors stay compatible | 04 §5 | planned |
| D-039 | Startup | Python creates missing extensions where it can and falls back (pg_trgm, see D-010) | Baseline bootstrap creates `vector`, `pg_trgm`, `btree_gin`; failure is fatal with a message | Ops | One code path | 02 §4 | implemented |
| D-040 | Bank configuration cache TTL | 30 seconds by default for engine reads | 5 seconds by default for engine reads. Config views are fresh and writes invalidate the local bank key | Config, Ops | Bounds cross-instance staleness | 01 §5.2 | implemented |
| D-041 | Negated exact tag match on a NULL array | A nonempty exact match yields SQL NULL, so negation filters out the row | A nonempty exact match on NULL yields false, so negation keeps the row | API | Matches the in-memory filter on legacy nullable tag arrays | 02 §7 | implemented |
| D-042 | Structured outputs | Python-specific strict schema conversion, fallback prompt, JSON repair and coercion | Rig's provider-native output schemas and response content. The caller supplies the schema and decodes the result. Legacy strict-schema, string-pattern and cache-affinity settings have no automatic effect | Config, LLM | Use Rig's request and output types directly | 03 §2, §4 | implemented |
| D-043 | LLM call policy | Wrapper retries, limits concurrency, classifies errors, sanitizes text, validates credentials, verifies connections, sets provider-specific request defaults, and records call traces | Rig responses, errors, defaults and option mappings, with validated slot limits, configured HTTP deadlines and caller-owned workload policy and observability. Slots use explicit Gemini safety parameters first. A slot using malformed global safety entries fails during registry construction. HTTPS supports HTTP/2 negotiation. The provider reports authentication errors. Special headers can be set explicitly. Legacy retry, backoff and concurrency settings have no automatic effect | API, Config, Ops | Keep the model boundary free of a second execution layer | 03 §2, §4 | implemented |
| D-044 | Multi-model routing | Numbered chains with failover, rotation, weighting and metadata routes | Configuration loading rejects numbered member settings and routing strategies and reports the environment key. Serialized LLM slots reject unknown fields, including legacy routing fields. Gateways can route upstream | Config, Ops | Keep routing at the gateway | 01 §5.1, 03 §6 | implemented |
| D-045 | Tool calls | A Python schema-based emulator with text replay and corrective turns | Native Rig tools and output schemas are available to the engine. The model registry supplies no emulation or replay policy | LLM | Keep turn policy in the engine | 03 §4 | implemented |
| D-046 | Mock LLM | In-process scripted `mock` provider selectable at runtime | Local fixture endpoints and Rig test facilities provide scripted replies; `mock` errors during model construction | Config, Ops | Keep test doubles outside production | 03 §3, §7 | implemented |
| D-047 | Vertex transport | Python Gemini SDK, regional endpoint and wrapper deadlines | The opt-in `hs-models/vertexai` Cargo feature enables Rig's Google prediction-service client with ADC or a service account JSON file. Matching project, region, and credential settings share a client. Model construction rejects Hindsight HTTP endpoint, header and API-key overrides. The Google client owns transport deadlines | Config, Ops | Use Rig's Vertex integration directly and compile the Google SDK only in builds with the feature | 03 §3 | implemented |
| D-048 | LLM endpoint and credentials | Operation slots can inherit endpoint, credentials and provider-specific inputs even when the provider or endpoint changes | Environment and serialized settings use the same inheritance rules. Provider changes reset connection defaults. Changing the normalized endpoint or clearing an explicit URL discards inherited credentials, headers and extra body. HTTP redirects and credentials in endpoint URLs are disabled. Clients with custom default headers are bound to one origin | Config, Ops | Keep credentials bound to the intended destination | 03 §2, §3 | implemented |
| D-049 | Decision models | Separate decision clients for retrieval, reflect, and consolidation | The Rig completion registry handles chat slots. Dedicated decision-model requests belong to the decision and reranking layer | Config, API | The decision protocols have distinct inputs and results | 03 §3, 04 | implemented |
| D-058 | Embedding credential fallback | Missing OpenAI and Gemini embedding keys can inherit the global LLM key regardless of provider or destination | OpenAI and Gemini credential resolution reuses the base LLM key only for the same provider family and normalized destination. Explicit embedding keys take precedence | Config, Ops | Keep credentials bound to the intended destination | 04 §1 | implemented |
| D-059 | Embedding providers and request options | Provider SDKs accept native credentials, alternate authentication modes, package caches and arbitrary targeting options | Remote text providers use bounded JSON requests. Gateways and Hindsight Inference use dedicated configured credentials. Gemini uses Developer API authentication. OpenAI-compatible extra body preserves the selected model, inputs and configured width. Cohere, Gemini, NVIDIA, and ZeroEntropy share the configured retry-time budget across batches. Other providers use per-request retry limits. A readable quota envelope within the 16 KiB and 250 ms caps is classified as overloaded, including on the final attempt. Coalesced callers receive the backend failure type | Config, Ops | One retry and response validation path with destination-scoped authentication | 04 §1 | implemented |
| D-060 | Temporal model packaging | The Python text2date package ships its weights and runs the model in a subprocess | Rust uses checksum-pinned hs-date-1 weights installed in the cache or supplied through `TEXT2DATE_WEIGHTS`. The loaded Rust model runs on a blocking worker | Ops, Config | Reproducible offline builds and native runtime inference | 04 §4 | implemented |
| D-061 | Local inference | SentenceTransformers can load Python model code, convert precision and run multiple executor jobs. The ONNX backend configures a CPU memory arena | FastEmbed runs exported ONNX graphs, with a dynamically loaded ONNX Runtime and one session per model. Local concurrency settings control inference threads. The runtime owns allocator policy and a timed-out local rerank returns an error | Ops, Config | Keep inference native and bound memory and executor work | 04 §1, §2 | implemented |
| D-062 | Decision routing and ranking | The legacy TypeSafe reranker uses listwise choices. Other decision features include endpoint-specific tokenizers, cloud login, and more wire protocols | Both Rust rerank entry points use pointwise relevance questions. System One uses configured credentials and workspace token counting. Operation credentials inherit only for the same provider and destination. The client validates the entire question set against configured limits before sending and can split again on HTTP 413, including proxy responses without the Hindsight plugin identity header | Config, API | One typed decision interface for the W1 recall paths | 04 §3 | implemented for System One |
| D-063 | Embedding, rerank and decision call accounting | Python attributes and records provider attempts with the current bank and scope | W1 model clients emit provider-level tracing events. Bank attribution and database trace rows are owned by the later engine and observability slices | Ops | Keep model clients independent of storage and caller context | 04 §1, 16 | staged for integration |
| D-064 | Reranker failover and P1 providers | Numbered environment-based chains with member cooldowns, plus provider-specific Google, Alibaba and NVIDIA rerank adapters | Programmatically constructed chains finish in RRF order. W1 configuration opens one primary provider | Config, Ops | Ship and verify the W1 provider contracts first | 04 §2 | P1 configuration and adapters pending |

## 4. Internal differences (no external effect)

Listed so someone comparing the two codebases knows these are intentional. They need no
release-note entry.

| Id | Python | Rust | Spec |
|---|---|---|---|
| D-050 | `DataAccessOps` dialect layer, `MemoriesExtension` store plug-in | Concrete `PgStore` | 02 §5 |
| D-051 | Event-loop protection modules (`_cross_loop`, `loop_watchdog`, `gzip_offload`, …) | Tokio runtime + `spawn_blocking` | 00 §2.2 |
| D-052 | Config field defined in ~6 places | One `config_fields!` row; docs and `.env.example` generated | 01 §5.1 |
| D-053 | Separate HTTP and MCP input models with a drift test | One input type per operation, shared | 11 §5, 12 §3 |
| D-054 | Model-output repairs inside core logic | `normalize` modules per LLM-facing step | 05 §4.3, 08 §4 |
| D-055 | Recall hydration in several queries | One `hydrate_results` query with a recall projection and only requested relations | 02 §5, 06 §2 |
| D-056 | Link inserts sorted by `_lock_order_key` | Not sorted (same-bank commits are serialized, D-030) | 05 §5.3 |
| D-057 | `observation_sources` written on Oracle only | Never written (same as Python on Postgres) | 02 §3 |

## 5. Proposed (not adopted; see doc 18)

| Id | Proposal | Would affect | Decision point | Status |
|---|---|---|---|---|
| D-070 | Drop 3 redundant `memory_units` indexes (doc 18 B1) | DB | W2 benchmark gate | proposed |
| D-071 | Temporal links computed at query time; stop writing them (B2) | DB (rollback: Python sees fewer temporal links for Rust-written units) | W2 benchmark gate | proposed |
| D-072 | Semantic links via query-time ANN; stop writing them (B3) | DB, LLM-free recall results | W2 benchmark gate | proposed |
| D-073 | Rerank batching / int8 model / per-budget caps (B4) | API (result order within parity bounds) | W2 benchmark gate | proposed |
| D-074 | Pack small retain items into one extraction call (B5) | LLM (extraction quality) | AMB eval | proposed |
| D-075 | Structured output inside reflect's `done` call (B6) | LLM, API (`structured_output`) | Structured-output stories | proposed |
| D-076 | `search_vector` as a generated column (C1) | DB (breaks Python writes) | After rollback support ends | proposed |
| D-077 | Row-level tenancy (C2) | DB, Ops, extensions | Not before v2 | proposed |
| D-078 | Defaults `llm_trace_detail=metadata`, `trigger.mode=delta`, refresh floor 300 s (C3) | API, Config | Kept as deployment recommendations | proposed |
