# 12 — MCP server (`hs-api::mcp`)

Phase W3 (core tools), W4 (rest). One agent. Core tools reuse the engine APIs
and the public projections from Docs 05–11. Memory/document curation tools
depend on Doc 14, and knowledge-bank and session tools depend on Doc 15 (D-100).

Python references: `api/mcp.py` (servers, mounting, auth, bank resolution),
`mcp_tools.py` (all tool definitions, descriptions, input models, `_ALL_TOOLS` L82,
`_KNOWLEDGE_TOOLS`, `_SESSION_TOOLS`, `_RENAMED_TOOLS`, bank-level allowlist filter ~L964),
`mcp_local.py` (local HTTP entry in the pinned reference), `hindsight-docs/docs/developer/mcp*.md(x)`.

## 1. Crate

`rmcp` 3.16.x with features `server`, `transport-streamable-http-server`, and
`transport-io` for the local stdio binary. The `ServerHandler` implementation
uses the captured Python tool definitions and lazily compiled JSON Schema
validators for the supported tools. A typed tool ID selects the shared HTTP
handler or engine operation directly (D-099, D-053). HTTP and MCP share body
and query validation, admission lanes, request timeout, cancellation and route
metrics. The local executor returns typed results for transaction handlers.
Mount the streamable-HTTP service into axum under the prefix (`/mcp` default,
`HINDSIGHT_API_MCP_PREFIX`). `mcp_stateless` config selects stateless mode
with no session ID. The legacy 2025 protocol versions match the pinned Python SDK.
Streamable HTTP only (no legacy SSE), same as Python.

## 2. Endpoints & bank resolution

| URL | Mode | Tools | bank_id source |
|---|---|---|---|
| `/mcp/` | multi-bank | all (`_ALL_TOOLS` incl. knowledge tools) with optional `bank_id` argument | arg › `X-Bank-Id` header › `HINDSIGHT_MCP_BANK_ID` env › `default` |
| `/mcp/{bank_id}/` | single-bank | `_SINGLE_BANK_TOOLS`, including profile updates/deletion and excluding `list_banks`, `create_bank`, and `get_bank_stats` | URL |
| `/mcp/kb/{bank_id}/` | knowledge bank | `_KNOWLEDGE_TOOLS` subset (P2) | URL |

Implement as three `rmcp` service instances sharing one tool implementation struct
parameterised by mode (whether `bank_id` appears in schemas, which tools are listed).

Tool filtering (both `tools/list` and invocation): global `HINDSIGHT_API_MCP_ENABLED_TOOLS`
› bank config `mcp_enabled_tools`; renamed legacy names accepted
(`canonical_tool_names`) but never listed. A multi-bank call also checks the
explicit target bank’s allowlist. The request carries the canonical bank ID,
internal identity and existence through dispatch, and retains its effective
configuration for profile, recall and reflect reads. An explicit argument that
matches the session bank or its canonical ID reuses the same resolution.
The session and knowledge service tools remain staged until Doc 15 (D-100).

## 3. Tools

Memory: `retain` (async, returns operation id), `sync_retain`, `recall`, `reflect`.
Banks: `list_banks`, `create_bank`, `get_bank`, `get_bank_stats`, `update_bank`,
`delete_bank`, `clear_memories`. Mental models: `list_/search_/get_/create_/update_/
delete_/refresh_/clear_mental_model`. Directives: `list_/create_/delete_directive`.
Memories: `list_memories`, `get_memory`, `update_memory`, `invalidate_memory`. Documents:
`list_/get_/update_/delete_document`. Operations: `list_/get_/cancel_operation`.
`list_tags`. Pages: `get_page_tree`, `search_pages`, `get_page`, `create_page_folder`,
`create_page`, `update_page_node`, `delete_page_node`. Sessions (P2): `list_/search_/
get_session`. Knowledge (P2): `list_/create_/get_/delete_knowledge_bank`,
`search_knowledge_bank`, `ingest_knowledge_text`, `list_/get_/delete_knowledge_document`,
`list_knowledge_tags`.

Rules to keep:
- **Descriptions verbatim** from `mcp_tools.py` (retain/recall append `mcp_instructions` from global config; single-bank
  initialization advertises `mcp_server_instructions`). Store as
  `prompts/mcp__<tool>.txt`.
- Tool annotations (`readOnlyHint`, `destructiveHint`, …) per `_tool_annotations`.
- Inputs are the same engine input types the HTTP handlers use (doc 11 §5, doc 18 A7);
  MCP-only differences (no `bank_id` in single-bank mode) are applied when building the
  schema. `MentalModelTriggerInput` = all trigger fields optional,
  `extra="forbid"`, merged over stored trigger with only set fields
  (a JSON object patch preserves absent and explicitly null fields using the
  existing engine trigger decoder).
- `recall`: `tags_match` forwarded only when `tags` is present.
- Errors → MCP tool error results with the same message text as HTTP `detail`.
- Output is JSON text with structured content only where the reference
  advertises an output schema. Multi-bank recall returns text only. Recall
  deduplicates fact contexts into `contexts`/`context_ref` and formats dates in
  the bank timezone. Reflect groups evidence and exposes trace only on request.

## 4. Auth

The optional `HINDSIGHT_API_MCP_AUTH_TOKEN` bearer gate is checked before tenant
extension `authenticate_mcp` (doc 13, D-101). Both checks use the same
`Authorization` header. `RequestContext.transport = Mcp`, `mcp_authenticated = true`.

## 5. Local stdio (`hindsight-mcp-local`, P2)

The Rust `hindsight-mcp-local --bank-id BANK_ID` binary serves MCP over stdio
against the configured PostgreSQL-backed engine, sharing the single-bank
tool catalog. It runs the worker when enabled and sends logs to stderr. The
pinned Python `mcp_local.py` currently launches a local HTTP API with an
embedded PostgreSQL default, so the Rust stdio entry point intentionally
follows the originally requested local transport (D-099).

## 6. Tests

- Real `rmcp` client against the Axum server on a loopback listener. Compare
  the published tool list with the captured Python `tools/list` for each mode;
  run retain, recall and reflect through the real engine with deterministic embeddings
  and an OpenAI-compatible local mock provider. Verify every supported tool through
  the lifecycle, authentication, mode filtering, legacy names, and alias resolution.
- System stories `*mcp*` (doc 17).


## 7. Implemented surface and staged dependencies

The pinned reference FastMCP 3.4.11 registrars publish 54 multi-bank, 41
single-bank and eight knowledge-bank tool definitions before feature filtering.
`scripts/golden/mcp_tools.py` runs the original registration functions with
an in-process FastMCP client and captures their actual `tools/list` response
without initializing the Python engine. The complete reference is
`docs/reference/mcp-tools.json`, and the description assets are in `prompts/mcp__*.txt`.
The capture reads the single-bank membership and legacy aliases directly from
the Python reference. The Rust catalog indexes supported definitions by tool ID,
precomputes signature defaults, caches descriptions per server, and compiles
a validator only on the first invocation of its tool and mode. Global and bank
allowlists apply the same canonical names to listing and invocation.

The current slice implements 38 multi-bank tools and 35 single-bank tools. Three
curation tools (`update_memory`, `invalidate_memory`, `update_document`) depend on
atomic re-embedding, graph rebuilding, archived-memory restoration and document
scope changes specified in Doc 14. Those tools remain hidden until their shared
engine services exist. Knowledge-bank and session tools are also staged for Doc 15.
The `/mcp/kb/{bank_id}/` service mounts and negotiates MCP with an empty tool
catalog until that slice is available (D-100). The captured contracts cover the
staged tools so their names and schemas are available for the later implementation.

The server verifies the per-request legacy bearer token before constructing the
authenticated MCP request context, preserves alias resolution, and shares the
configured HTTP request body cap. A session can be cancelled and all MCP streams
are stopped before graceful HTTP drain. Browser Origin validation uses
`HINDSIGHT_API_HTTP_CORS_ORIGINS`, with an empty list refusing requests that
carry an Origin. `HINDSIGHT_API_MCP_ALLOWED_HOSTS` can restrict deployment host
headers. The existing single-tenant schema is used until the Doc 13 authentication
extension is available. MCP tool errors contain the corresponding public HTTP
detail, with MCP error status and the reference tool-specific error envelope
(D-099). HTTP and local stdio use the same worker and service supervisor,
including termination signals, cancellation, executor drain and connection-pool
shutdown on error or success.

To refresh and verify the captured schemas with the reference package version:

```sh
uv venv --python 3.11 /tmp/hindsight-mcp-reference
uv pip install --python /tmp/hindsight-mcp-reference/bin/python 'fastmcp==3.4.11'
/tmp/hindsight-mcp-reference/bin/python scripts/golden/mcp_tools.py --check
```

## 8. Optimization pass

The direct adapter routes all implemented tools to shared typed handlers or engine
operations. It preserves the public validation detail, request admission and
timeout, cancellation and HTTP route labels of the previous in-process forwarding
path. POST/PATCH argument bodies are measured against the shared size limit
without allocating the serialized buffer. Query arrays, scalar coercion and
defaults use the same HTTP parsing rules. The bank config snapshot is reused by
profile, recall and reflect reads. Transactional mutations continue to use their
existing engine validation and configuration resolution.

Recall interns duplicate contexts before creating the JSON representation and
formats engine timestamps directly in the resolved bank timezone. Reflect
groups typed evidence in its MCP representation. For trace-only requests, the
engine returns applied directives and the requested trace without retaining
memory and page citations. The project compares the complete visible result and
provider inputs using a real mock-model call. CRUD operations that already return
JSON move their values directly, operation projections share the HTTP field
definition, and page detail MCP output omits the body before serialization.

The catalog uses a normalized bitset for global policy and for bank-filtered
tool listing. Invocation checks the indexed definition and a single bank policy
membership. Benchmark results favor avoiding a full mask rebuild for long lists.
The alias-first bank lookup uses the input bank ID as its fallback, removing a
redundant primary-key lookup. The `UNION ALL` variant was compared while
preserving alias precedence.

The following commands reproduce the release experiments with the PostgreSQL 18
fixture and the pinned Rust 1.100.x toolchain.

```sh
cargo test --release -p hs-api --lib benchmark_mcp -- --ignored --nocapture --test-threads=1
cargo test --release -p hs-api --test mcp -- --ignored --nocapture --test-threads=1
```

Benchmarks compare the previous HTTP router and JSON projections against the
direct path on the same live fixture. The wire benchmarks assert equality for
each output, including structured fields, and report median elapsed time over
five alternating rounds. Allocation counts and requested bytes are measured on
the projection thread using a test-only allocator. Database timing compares
alias hits, canonical hits, misses and alias precedence with 10,000 banks and
10,000 aliases. The transport experiment uses real rmcp loopback clients with
one and sixteen concurrent tasks. These are local release benchmarks with
a deterministic provider.

### 8.1. Results

Measured with Rust 1.100.1 and PostgreSQL 18.7 after compilation completed.
Endpoint and SQL results are median request durations. A bank configuration
cache lifetime of zero disables the cache, and 60 seconds exercises warm reads.

| 11. Shared endpoint | Cache disabled, previous → direct | Warm cache, previous → direct |
|---|---:|---:|
| List tags | 763 → 588 µs | 552 → 395 µs |
| List 100 memories | 2.285 → 1.956 ms | 2.193 → 1.769 ms |
| Get document | 447 → 338 µs | 416 → 271 µs |
| Narrow bank profile | 389 → 294 µs | 215 → 221 µs |

The narrow bank profile removes fields and a configuration resolution. The
warm profile lookup difference in this run was small.

| 12. Wire projection | Previous → direct | Allocation operations | Requested allocation bytes | Final JSON bytes |
|---|---:|---:|---:|---:|
| One recall result and one source fact, 50 iterations | 0.542 → 0.252 ms | 180 → 104 | 57,590 → 18,079 | 3,791 |
| 100 recall results and 100 source facts, 50 iterations | 44.284 → 19.746 ms | 10,579 → 8,147 | 3,205,236 → 1,435,061 | 167,974 |
| 500 recall results and 500 source facts, 50 iterations | 204.223 → 90.236 ms | 52,589 → 40,547 | 15,067,456 → 7,125,257 | 806,506 |
| One reflect evidence fact with trace, 50 iterations | 0.363 → 0.170 ms | 110 → 83 | 16,754 → 9,209 | 2,171 |
| 100 reflect evidence facts with trace, 50 iterations | 14.177 → 5.845 ms | 3,601 → 3,067 | 1,097,096 → 355,895 | 173,199 |
| 500 reflect evidence facts with trace, 50 iterations | 62.213 → 25.811 ms | 17,611 → 15,073 | 4,885,440 → 1,732,975 | 864,667 |
| Page body suppression, 200 iterations | 22.537 → 0.337 ms | 15 → 7 | 1,181,109 → 131,446 | 131,109 |

For item 13, projecting a trace-only reflect with 500 otherwise unused
citations took 58.325 ms for 50 iterations in the previous path and 0.053 ms
with direct projection. Requested allocation bytes per invocation changed from
4,763,622 to 3,996. The actual mock-provider run with recall and applied
directives took 6.004 ms with full evidence and trace, and 5.874 ms with trace
only. Provider request messages, tools, trace content and the visible answer
matched, with duration and start-time fields normalized in the comparison.

For item 14, five cold constructions took 12.692 ms with compilation of all
103 schemas, 6.075 ms with eager compilation of the active multi-bank catalog,
and 3.037 ms with lazy active definitions. First recall validation took 66 µs.
Ten thousand warm validations with defaults took 7.354 ms, and cached
descriptions reduced ten thousand tool lists from 85.973 to 77.185 ms.

| 15. Bank policy size | List filter, 10,000 iterations | Call lookup, 100,000 iterations, previous / rebuild mask / indexed single check |
|---|---:|---:|
| Unrestricted | 0.169 → 0.167 ms | 2.524 / 1.812 / 1.857 ms |
| One name | 0.718 → 0.208 ms | 2.614 / 2.108 / 3.173 ms |
| Ten names | 3.811 → 0.822 ms | 2.833 / 8.316 / 4.593 ms |
| All 38 names | 8.310 → 5.189 ms | 4.028 / 52.646 / 4.376 ms |

Seven legacy aliases exercised 10,000 times took 1.745 ms in the original
linear implementation and 1.909 ms in the generated alias index. The listing
mask is retained. Rebuilding the complete bank mask on each invocation is
rejected for long policies. The indexed single membership check keeps the typed
dispatch and generated alias mapping with a small lookup overhead in some
microbenchmarks.

| 16. SQL lookup, cache disabled | Previous | Direct fallback ID | `UNION ALL` |
|---|---:|---:|---:|
| Alias hit | 33.167 µs | 27.333 µs | 36.541 µs |
| Canonical hit | 34.666 µs | 31.667 µs | 34.125 µs |
| Missing bank | 31.542 µs | 27.709 µs | 32.333 µs |
| Alias precedence over a legacy collision | 30.750 µs | 29.041 µs | 35.375 µs |

| 16. SQL lookup, warm cache | Previous | Direct fallback ID | `UNION ALL` |
|---|---:|---:|---:|
| Alias hit | 36.666 µs | 35.209 µs | 39.209 µs |
| Canonical hit | 36.209 µs | 34.750 µs | 37.958 µs |
| Missing bank | 33.916 µs | 33.375 µs | 36.042 µs |
| Alias precedence over a legacy collision | 36.459 µs | 33.625 µs | 39.250 µs |

The direct fallback ID had the lowest median in all eight comparisons.
The alternative union query adds an extra alias existence check.
All three returned identical canonical IDs, identities and kinds. The direct
fallback is retained.

| 16. Request scope and config | Cache disabled, previous → direct | Warm cache, previous → direct |
|---|---:|---:|
| Same explicit alias | 479 → 193 µs | 319 → 107 µs |
| Explicit canonical ID of the same bank | 504 → 201 µs | 319 → 107 µs |
| Different bank alias | 614 → 406 µs | 316 → 210 µs |

For item 17, the typed local executor returns results directly to the waiting
caller. Each task performs 20 calls with a 100-item response. Three rounds
yielded the following median elapsed times.

| Concurrent tasks | Response body encode/decode | Typed executor |
|---|---:|---:|
| 1 | 1.963 ms | 0.621 ms |
| 16 | 19.619 ms | 10.555 ms |
| 64 | 77.047 ms | 45.905 ms |

| 17. Actual HTTP MCP transport | Stateful | Stateless |
|---|---:|---:|
| SDK initialization | 4.413 ms | 0.683 ms |
| 1 task × 20 profile calls | 11.442 ms | 9.001 ms |
| 16 tasks × 20 profile calls | 46.717 ms | 47.151 ms |
| 30 tool lists | 33.566 ms | 31.893 ms |

The configured transport selection governs session semantics.

## 9. First-pass verification

Rust 1.100.1, PostgreSQL 18.7, rmcp 3.16.0 and reference FastMCP 3.4.11
(MCP Python SDK 1.30.0, Pydantic 2.14.4). The default and all-feature workspace
runs each passed 256 tests. An instrumented integration run passed 149
PostgreSQL integration tests and seven library integration tests. The final
release benchmarks passed four benchmark functions and all five MCP integration
tests, including the actual stateful/stateless transport benchmark and trace-only
parity. The model-weight-dependent tests and prior slices' release benchmarks
were excluded from the instrumented integration run. The Python system-story
harness was outside this run. Curation and knowledge/session stories await their
underlying services (D-100).

The compiled stdio and HTTP subprocesses were each exercised normally and with
coverage instrumentation by the pinned Python MCP client. The stdio client
negotiated initialization, listed 35 single-bank tools, performed synchronous
retain, recall and a profile read, and waited for an asynchronous retain to
complete in the embedded worker. The stateful HTTP client listed 38 tools,
waited for asynchronous retain, recalled its result, and kept its MCP session
open through SIGTERM. The API drained the MCP session and worker and exited
with status zero. Both smokes used a loopback OpenAI-compatible embedding
fixture and disposable PostgreSQL schemas. The API fixture selected lazy
reranker initialization for its disabled reranker configuration.

Formatting, Clippy for all targets and features with warnings denied, minimal
features, rustdoc with warnings denied, dependency/advisory/license audit,
OpenAPI parity (94 operations with 50 staged), generated configuration, and the
prompt, timestamp, retain and MCP golden fixture checks passed. The capture
check covers all 103 mode-specific tool definitions and seven aliases.

First-pass workspace line coverage was **82.02%**, including the new benchmark
sources. `make coverage` needed the installed Homebrew LLVM 23 tools because
the pinned Rust distribution's expected LLVM executable path was missing. The
standard coverage report also discovered stale instrumented executables. The
final HTML and per-file summary were rebuilt from the 36 current executables
and 104 raw profiles, including both instrumented process smokes and excluding
external dependencies and integration test sources. The rebuilt report completed
without mismatched-function warnings at `target/llvm-cov/html/index.html`.

| File | Line coverage |
|---|---:|
| hs-api/src/mcp/catalog.rs | 48.57% |
| hs-api/src/mcp/dispatch.rs | 92.38% |
| hs-api/src/mcp/mod.rs | 84.96% |
| hs-api/src/mcp/transport.rs | 96.53% |
| hs-api/src/mcp/wire.rs | 95.56% |
| hs-api/src/mcp/bench.rs | 21.47% |
| hindsight/src/bin/hindsight-api.rs | 81.03% |
| hindsight/src/bin/hindsight-mcp-local.rs | 75.00% |
| hindsight/src/lib.rs | 62.75% |
| hs-api/src/http.rs | 83.25% |
| hs-api/src/banks.rs | 83.13% |
| hs-api/src/error.rs | 97.22% |
| hs-api/src/extract.rs | 80.52% |
| hs-api/src/local.rs | 36.26% |
| hs-api/src/memory.rs | 87.07% |
| hs-api/src/memory/documents.rs | 92.13% |
| hs-api/src/memory/wire.rs | 97.41% |
| hs-api/src/models.rs | 92.40% |
| hs-api/src/operations.rs | 91.06% |
| hs-core/src/config/env.rs | 86.07% |
| hs-core/src/config/mod.rs | 91.11% |
| hs-core/src/time.rs | 94.35% |
| hs-engine/src/recall.rs | 69.24% |
| hs-engine/src/reflect.rs | 84.19% |
| hs-engine/src/retain/extract.rs | 55.69% |
| hs-store/src/banks.rs | 91.62% |

The release benchmark bodies account for much of the missed coverage in the
catalog, benchmark, extraction and local executor modules. Their timing runs
are separate from instrumented correctness tests. Other missed lines include
invalid startup and CLI arguments, injected database/transport/serialization
failures, alternate tool error envelopes and rare cancellation and shutdown
races. Schema validation handles required arguments before dispatch, making
fallback branches in the typed argument helpers defensive invariants.

## 10. Second optimization pass

HTTP registration and MCP dispatch share static endpoint metadata, including
method, route template, admission lane, metric status and the cached OpenAPI
operation. MCP consumes the request scope and canonical bank instead of cloning
them into typed path extractors. Each invocation owns a child cancellation
token. Queued local work whose caller has disconnected is discarded before
constructing the operation future. HTTP and stdio share service initialization
and worker supervision with their respective eager and lazy reranker policies.

The generated alias match and name/description projections come from the
existing capture. Catalog initialization borrows raw definitions from the
snapshot and decodes only the supported tools for the selected mode. The listed
tools borrow their static names and descriptions, except for descriptions with
configured appended instructions. Signature and query defaults are precomputed,
and normalized arguments move directly into the shared extractors. Model and
directive pagination share an items/total projection, and MCP clear-model projects
only the returned ID from the updated model.

Recall and reflect own their response projections, intern contexts, and group
evidence using typed fields. Text-only tools serialize their typed output
directly. Tools with a published output schema also emit structured content.
The timestamp cache is bounded to 64 entries and is enabled for sufficiently
large recall responses with repeated timestamps among their first eight facts.
A conservative upper/lower JSON size bound handles straightforward transformed
bodies without traversing their text bytes. Ambiguous sizes fall back to exact
counting with an early-exit writer. Large recall and reflect response encoding
uses the engine's existing bounded CPU pool. The request schema validator stays
inline.

### 10.1. Release measurements

The pass 2 release benchmark compares the preceding Doc 12 implementation with
the new implementation on the same fixtures. Wire times cover 80 encodings per
sample and report the median of three rounds. Equal parsed JSON and structured
content are asserted. Allocation counts include the identical fixture clone on
both sides, while the encoding timer excludes that clone.

| 10–11. Response (500 facts, recall also 500 sources) | Previous → new | Allocation operations | Requested bytes |
|---|---:|---:|---:|
| Recall, text | 420.82 → 137.83 ms | 51,608 → 12,128 | 11,365,764 → 4,913,915 |
| Reflect, text and evidence | 209.89 → 90.36 ms | 19,593 → 5,545 | 4,797,988 → 3,675,586 |
| Recall, text + structured | 504.37 → 326.87 ms | 51,608 → 44,658 | 11,365,764 → 7,854,777 |
| Reflect, text + structured | 193.06 → 171.98 ms | 19,593 → 18,593 | 4,797,988 → 5,084,866 |

Structured reflect has a small allocation-byte increase in this fixture and
improves elapsed encoding time at both 100 and 500 facts. Single-fact timings
vary at sub-millisecond scales across rounds.

Identity/profile and identity/config query fusion were measured on the same
PostgreSQL 18 connection with 10,000 banks, 10,000 aliases, and a canonical-name
collision. Both projections produce the same identity and fields on the stable
fixture. Median timings below are from the less contended fixture round. The
config measurement always reads the raw row, independent of the configured TTL.

| 12. SQL projection | Profile separate → fused | Raw config separate → fused |
|---|---:|---:|
| Alias hit | 137.5 → 71.8 µs | 138.3 → 71.8 µs |
| Canonical hit | 138.9 → 68.8 µs | 131.6 → 65.1 µs |
| Missing | 66.3 → 67.3 µs | 71.3 → 64.7 µs |
| Alias precedence collision | 152.8 → 73.9 µs | 143.0 → 70.3 µs |

Both SQL candidates remain benchmark-only. The profile lookup currently follows
session and target authorization. Moving that read into pre-authorization
identity resolution changes the point at which a profile snapshot is observed.
The config resolver publishes its cache cell before loading overrides so
invalidation can detach an in-flight cell, and tenant hooks run for the current
request. A raw config read at identity resolution cannot seed this cache
without introducing a stale-publication race. The measured SQL improvement
alone does not justify changing those semantics.

| 13. Cold construction, 100 catalogs | Full decode → active decode → active with borrowed strings |
|---|---:|
| Multi-bank | 131.25 → 111.33 → 119.69 ms |
| Single-bank | 112.11 → 94.65 → 95.58 ms |
| Knowledge-bank | 95.57 → 46.89 → 47.22 ms |

Cold construction time varied across the two runs, particularly while compiling
other targets. Active decoding also avoids retaining the full 103-definition
reference in production. Only the 38 multi-bank, 35 single-bank and zero
currently implemented knowledge definitions are materialized. Static strings
reduce repeated cloning.

| 14. Clone tool list, 10,000 iterations | Owned → borrowed | Static string bytes per list |
|---|---:|---:|
| Multi-bank | 139.04 → 92.45 ms | 8,861 |
| Single-bank | 242.05 → 93.17 ms | 8,380 |

| 15. Exact body limit, 100 checks | Previous → bounded |
|---|---:|
| Small object | 2.92 → 5.63 µs |
| Ordinary 1 MB body well within limit | 42.17 ms → 0.83 µs |
| Exact-size 1 MB body | 40.88 → 42.84 ms |
| Escape-heavy ambiguous body | 60.29 → 85.60 ms |
| Oversized 2 MB body | 82.45 ms → 3.71 µs |

The bounds improve the common large valid case and obvious rejection, at the
cost of a small check on ordinary small objects. Ambiguous escape-heavy data
continues to require exact JSON counting. Boundary tests include escaped
characters, Unicode, nested objects, nulls and exact byte limits.

| 16. Timestamp encoding, 80 encodings | Uncached → adaptive cache |
|---|---:|
| 100 recall results + 100 sources, repeated timestamps | 36.15 → 31.28 ms |
| 500 recall results + 500 sources, repeated timestamps | 173.43 → 141.52 ms |
| 500 recall results + 500 sources, unique timestamps | 167.00 → 146.46 ms |

The initial unconditional 64-entry cache slowed unique timestamps
(143.84 → 188.93 ms at 500 results and 500 sources). The adaptive threshold
avoids allocating the cache for the all-unique fixture. Its allocation count
matched the uncached implementation in that case.

| 17. Large recall encoding, concurrency | Inline → bounded batch | Inline → bounded timer p95 | Inline → bounded timer p99 |
|---|---:|---:|---:|
| 1 | 3.47 → 4.13 ms | 2.56 → 2.98 ms | 2.56 → 2.98 ms |
| 16 | 46.53 → 20.14 ms | 26.80 → 2.95 ms | 26.80 → 2.95 ms |
| 64 | 163.23 → 112.61 ms | 78.03 → 3.17 ms | 78.03 → 4.15 ms |

The timer is a 1 ms Tokio sleep probe while two runtime threads process
concurrent responses. The benchmark pool has four permits, and response size is
estimated with the production threshold of 256 KiB. Small encoding stays
inline. Large reflect argument validation, using a response schema with 10,000
properties, took 14.38 µs inline versus 94.58 µs via the worker at the median.
It remains inline.

Reproduce these measurements with the existing PostgreSQL fixture and:

```sh
cargo test --locked --release -p hs-api --lib benchmark_mcp -- --ignored --nocapture --test-threads=1
```

### 10.2. Final verification

Rust 1.100.1 and PostgreSQL 18.7. The default and all-feature workspace
suites each passed 260 tests. The all-feature instrumented integration suite
passed 156 tests, followed by a successful rerun of the expanded two-alias
MCP regression. All eight release MCP library benchmark functions passed.
The pinned Python MCP client exercised both instrumented service binaries,
including synchronous and asynchronous storage, recall, bank lookup, tool
listings, worker completion and graceful stateful HTTP shutdown.

Formatting, all-target/all-feature Clippy with warnings denied, minimal
features, rustdoc with warnings denied, cargo-deny (advisories, bans, licenses
and sources), OpenAPI parity (94 operations, 50 pending), generated config
documentation and the MCP capture check passed. The capture includes all 103
mode definitions and seven aliases. The live model-weight and Python
system-story tests are outside this verification run.

The prescribed `make coverage` was run with Homebrew LLVM 23. Its automatic
report included stale instrumented executables, so the final report was rebuilt
using 36 current executables and 105 raw profiles from default tests, live
integration tests and both instrumented process smokes. The rebuilt workspace
line coverage is **81.61%** at `target/llvm-cov/html/index.html`. The total
includes the additional release-only benchmark source.

| Changed file | Line coverage |
|---|---:|
| hs-api/src/mcp/aliases.rs | 90.91% |
| hs-api/src/mcp/catalog.rs | 93.64% |
| hs-api/src/mcp/descriptions.rs | 74.77% |
| hs-api/src/mcp/dispatch.rs | 94.44% |
| hs-api/src/mcp/mod.rs | 85.48% |
| hs-api/src/mcp/transport.rs | 96.75% |
| hs-api/src/mcp/wire.rs | 99.33% |
| hs-api/src/mcp/bench.rs | 19.68% |
| hs-api/src/mcp/catalog_bench.rs | 0.00% |
| hs-api/src/mcp/legacy_wire.rs | 90.96% |
| hs-api/src/mcp/previous_wire.rs | 95.56% |
| hs-api/src/contract.rs | 89.77% |
| hs-api/src/extract.rs | 82.32% |
| hs-api/src/http.rs | 83.10% |
| hs-api/src/local.rs | 39.62% |
| hs-api/src/banks.rs | 83.13% |
| hs-api/src/models.rs | 92.60% |
| hs-api/src/memory.rs | 86.80% |
| hs-api/src/memory/documents.rs | 92.02% |
| hs-api/src/memory/wire.rs | 98.28% |
| hs-api/src/operations.rs | 91.06% |
| hs-api/src/error.rs | 97.22% |
| hindsight/src/bin/hindsight-api.rs | 94.12% |
| hindsight/src/bin/hindsight-mcp-local.rs | 70.27% |
| hindsight/src/lib.rs | 67.63% |
| hs-core/src/config/env.rs | 90.16% |
| hs-core/src/config/mod.rs | 92.78% |
| hs-core/src/time.rs | 94.35% |
| hs-engine/src/engine.rs | 68.99% |
| hs-engine/src/recall.rs | 69.24% |
| hs-engine/src/reflect.rs | 84.19% |
| hs-engine/src/retain/extract.rs | 55.69% |
| hs-store/src/banks.rs | 91.62% |

Release-only benchmark bodies are excluded from the instrumented tests and
were exercised by the release run. The staged tool descriptions are captured
by the golden fixture and are unavailable for invocation (D-100). The sole
uncovered wire projection source line is a Serde remote derive. The queued
cancellation regression asserts that the abandoned closure is never
constructed, leaving the closure body intentionally uncovered. Some contract
constructor lines are evaluated at compile time. The remaining uncovered
dispatch and protocol error paths include rejected or missing arguments
handled by schema validation, absent scopes, database failures, alternate tool
error shapes and cancellation races. The size-counter flush and non-I/O
serialization error are defensive paths for the JSON value writer. Eager
reranker startup requires a configured live or local model. Both process
smokes use the disabled reranker with lazy startup.

## 11. Third optimization pass

The native MCP services now share the HTTP admission and timeout metadata for
both synchronous and asynchronous retain and profile writes. Profile reads
use the same request deadline. The stdio adapter uses rmcp's platform-aware
pipes and the configured frame limit (D-099). The transport authentication
extension holds the authenticated bank and key, while dispatch creates a
request context on demand. A one-parameter path uses a single owned string.
Operations and bank/model searches serialize typed endpoint projections, and
HTTP and MCP reflect share the borrowed fact projection. Delete results and
trigger targets have explicit types. The read-only model and page searches
reuse the authenticated bank's effective configuration.

Page search resolves just the backing IDs returned by the ranker. The partial
`idx_kp_bank_model_lookup` index in migration 0007 supports this query (D-098).
An unusual legacy folder with a backing model or page with children falls back
to the existing visibility algorithm. The migration is tracked by the SQLx
build script and tested on an already-migrated tenant.

The reference catalog generator also emits UTF-8 JSON ranges and verifies
schema equality between common modes after excluding the optional `bank_id`.
Catalog construction parses only dispatchable definitions. Compatible mode
validators share their compiled schema for valid input, and the complete
mode-specific validator preserves exact failure diagnostics. Recall contexts
use numeric IDs internally with the original `cN` encoding. Recall and reflect
borrow their evidence and context data through serialization, and structured
result content uses the fallible JSON string serializer directly. Timestamp
formatting uses Jiff's fixed-precision printer, retaining the existing format
for historical second offsets and nonpositive years. Ambiguous body-size checks
count escaped bytes with a bounded lookup table. Page trees are typed projections
and large projections run through the existing bounded CPU lane. The local
executor discards cancelled queued jobs before constructing their futures.

### 11.1. Release benchmarks

All nine candidates were benchmarked against the preceding implementation on
Rust 1.100.1 and PostgreSQL 18.7. The final run of 11 benchmark functions passed.
The following paired measurements summarize the final run. Catalog and wire
work used the captured schemas and deterministic fixtures. Page lookup used
50 ranked IDs and a visibility scope. The tree scheduler measured a 1 ms
heartbeat on a two-thread Tokio runtime.

| Item and workload | Previous | Revised |
|---|---:|---:|
| 9. 100-page tree lookup | 342 µs | 385 µs, before index |
| 9. 1,000-page tree lookup | 1.79 ms | 1.75 ms, before index |
| 9. 10,000-page tree lookup | 16.30 ms | 12.72 ms unindexed, 1.19 ms indexed |
| 9. Insert 1,000 page rows, excluding commit | 24.75 ms | 25.69 ms indexed (+3.8%) |
| 10. Build 100 multi-bank catalogs | 76.20 ms | 28.50 ms |
| 10. Build 100 single-bank catalogs | 69.93 ms | 24.84 ms |
| 10. Build 100 knowledge catalogs | 31.56 ms | 3.83 µs |
| 11. Cold recall validation, both modes | 54.29 µs | 27.67 µs |
| 11. Warm recall validation with bank, 20k | 17.07 ms | 16.97 ms |
| 11. Warm list-tags with bank, 20k | 4.01 ms | 3.88 ms |
| 12. Recall, 500 distinct contexts, 80 encodes | 109.36 ms | 100.95 ms |
| 12. Recall, 500 results, structured, 80 encodes | 112.08 ms | 110.75 ms |
| 12. Reflect, 500 facts, structured, 80 encodes | 92.46 ms | 92.46 ms |
| 13. Structured result, 500 facts, 80 encodes | 95.75 ms | 91.70 ms |
| 14. UTC timestamps, 80k | 5.72 ms | 4.65 ms |
| 14. New York timestamps, 80k | 7.33 ms | 5.80 ms |
| 15. Exact ordinary body, 100 checks | 23.28 ms | 16.48 ms |
| 15. Escaped exact body, 100 checks | 70.75 ms | 12.63 ms |
| 15. Escaped rejected body, 100 checks | 43.85 ms | 3.54 ms |
| 16. 5,000-node tree, 20 text outputs | 513.01 ms | 194.06 ms |
| 16. 5,000-node tree, 20 structured outputs | 538.10 ms | 334.21 ms |
| 16. 5,000-node tree, 64 concurrent requests, heartbeat p95 | 432.72 ms | 2.57 ms |
| 17. 10k queued jobs, 0% cancelled | 3.85 ms | 3.92 ms |
| 17. 10k queued jobs, 50% cancelled | 3.56 ms | 1.92 ms |
| 17. 10k queued jobs, 100% cancelled | 3.47 ms | 0.14 ms |

With the 500-result structured recall fixture, allocated bytes including the
input fixture clone fell from 7.85 MB to 7.49 MB. For 500 structured reflect
facts they fell from 8.98 MB to 8.53 MB. Directly serializing the typed result
again for structured output took 94.09 ms on the 500-fact benchmark, so the
shared JSON value with direct string serialization remains the production path.
The small-tree scheduler stays inline. The indexed page lookup is retained
for its large-tree improvement and modest measured write overhead.
The adaptive timestamp-cache benchmark was rerun with the new formatter.
With 500 repeated timestamps, 80 encodes took 219.61 ms without caching and
202.60 ms with adaptive caching, with 15,076 and 11,083 allocation operations
respectively, including fixture clones. The existing adaptive cache remains.

Reproduce the benchmarks with a dedicated PostgreSQL 18 test database:

```sh
cargo test --locked --release -p hs-api --lib benchmark_mcp_pass3 -- --ignored --nocapture --test-threads=1
```

### 11.2. Verification

The default and all-feature workspace suites each passed **262 tests**. The
all-feature PostgreSQL integration suite passed **157 tests**, including
migration 0007 adoption and the MCP retain admission regression. All 11
third-pass release benchmarks and the repeated prior wire benchmark passed.
Formatting, all-target/all-feature Clippy with warnings denied, minimal
features, rustdoc with warnings denied, cargo-deny, OpenAPI parity
(94 operations, 50 pending), generated configuration documentation and both
the MCP catalog and Python timestamp golden checks passed. The pinned Python
MCP client completed both native service smokes, including retain, recall,
worker completion and stateful HTTP shutdown. A separate raw stdio smoke
verified that the configured 4,096-byte input limit rejects an oversized
JSON-RPC request and preserves the session for the next valid request. The
local model-weight and Python system-story tests remain outside this run.

`make coverage` ran with Homebrew LLVM 23. A report using 36 current
executables and 72 raw profiles from the instrumented workspace, live tests,
and the three process smokes produced **80.35%** workspace line coverage at
`target/llvm-cov/html/index.html`. The line total includes the new release-only
benchmark and comparison source.

| Changed file | Line coverage |
|---|---:|
| hs-api/src/banks.rs | 83.23% |
| hs-api/src/contract.rs | 89.40% |
| hs-api/src/extract.rs | 82.29% |
| hs-api/src/http.rs | 84.00% |
| hs-api/src/local.rs | 34.35% |
| hs-api/src/mcp/bench.rs | 25.58% |
| hs-api/src/mcp/catalog.rs | 86.32% |
| hs-api/src/mcp/catalog_bench.rs | 8.07% |
| hs-api/src/mcp/catalog_index.rs | 100.00% |
| hs-api/src/mcp/dispatch.rs | 88.74% |
| hs-api/src/mcp/mod.rs | 84.50% |
| hs-api/src/mcp/pass3_bench.rs | 0.00% |
| hs-api/src/mcp/pass3_tree_baseline.rs | 0.00% |
| hs-api/src/mcp/pass3_wire_baseline.rs | 0.00% |
| hs-api/src/mcp/transport.rs | 96.71% |
| hs-api/src/mcp/wire.rs | 99.04% |
| hs-api/src/memory.rs | 86.69% |
| hs-api/src/memory/wire.rs | 98.01% |
| hs-api/src/models.rs | 93.03% |
| hs-api/src/operations.rs | 91.13% |
| hs-core/src/time.rs | 82.67% |
| hs-engine/src/mental_models/crud.rs | 91.47% |
| hs-store/src/pages.rs | 85.81% |

The release tests exercise the legacy page-mapping fallback, duplicate page
mapping order, large-tree CPU threshold, cancellation-heavy queue workloads,
and the previous comparison implementations. The exact JSON escape table is
computed at compile time and its output is exercised by the size-limit test
across ASCII controls and Unicode. The defensive validator branches guarded by
an immediately constructed `Value::Object` are unreachable, and the second
local-executor cancellation check covers the timing window between submission
and first poll. Existing error paths for database failures, model startup,
invalid tool scope and unavailable transports remain partly uncovered. SQLx's
migration tracking build script is executed during compilation, and the
migration upgrade integration test asserts the installed index and ledger row.
