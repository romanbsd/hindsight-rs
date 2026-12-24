# 17 — Testing & parity strategy

Applies to every phase. One agent owns the harness (W0–W1); feature agents add tests to it.

## 1. Layers

| Layer | Where | Tools |
|---|---|---|
| Unit (pure logic: chunking, parsing, scoring, RRF, tag SQL builder, entity scoring, scopes) | `#[cfg(test)]` in each crate | Native table-driven tests, boundary/invariant tests and generated JSON fixtures |
| Repository / SQL | `crates/hs-store/tests/` | PostgreSQL 18 with pgvector, one schema per test. CI supplies `pgvector/pgvector:pg18`; locally set `HINDSIGHT_STORAGE_TEST_URL` to a disposable database. |
| Provider clients | `crates/hs-models/tests/` | `wiremock` |
| Engine integration | `crates/hs-engine/tests/` | real PG + loopback `wiremock` model responses + deterministic embedders (the lexical fixture matches `hindsight_system_tests/lexical.py`; specialized ranking and interruption cases retain their own vectors) |
| HTTP contract | `crates/hs-api/tests/` | `tower::ServiceExt::oneshot`, OpenAPI diff (doc 11 §2) |
| **System (acceptance)** | `hindsight/hindsight-system-tests/` (reused as-is) | Python client + stub LLM server against the Rust binary |

## 2. System tests = acceptance suite

The pinned Python suite (148 story files, 553 collected test nodes, including parameterized cases) drive a real server only through the published
Python client and a stub server that implements OpenAI chat + embeddings and a
Cohere-compatible rerank (`hindsight_system_tests/stub_server.py`, rules in
`rulebook.py`). No production-code coupling except:

1. **Launch command**: `server.py::_start` runs `["uv","run","--project",API_DIR,*command]`
   (`hindsight-api`, `hindsight-worker`, `hindsight-admin`). Add an env override, e.g.
   `HINDSIGHT_SYSTEST_SERVER_CMD=/path/to/target/release/` → run
   `<dir>/<command>` directly. Small patch to the vendored copy, kept in this repo
   (`tests/systest.patch`) — do not fork the suite.
2. **Database**: supply `HINDSIGHT_SYSTEST_DATABASE_URL` pointing at a disposable
   PostgreSQL 18 database with pgvector. The reference fixtures start real workers and
   delete leftover story banks on startup. D-009 requires an explicit database URL.
3. **Providers the Rust server must support for the suite** (from `server.py` env):
   LLM `openai` (base URL), embeddings `openai` with `..._OPENAI_DIMENSIONS=384`,
   reranker `siliconflow` (Cohere-compatible), decision model `typesafe` (consolidation;
   off by default), KB embeddings `text` (P2). ⇒ these are **P0** in docs 03/04.
4. **Env knobs the suite sets** must be honoured: `*_MAX_RETRIES=0`,
   `WORKER_POLL_INTERVAL_MS`, `WORKER_ENABLED=false` (per story), `BANK_STATS_CACHE_TTL_SECONDS=0`,
   `MAINTENANCE_START_JITTER_SECONDS=0`, `WEBHOOK_ALLOWED_HOSTS=127.0.0.1`,
   `CONSOLIDATION_RECONCILE_INTERVAL_SECONDS=5`, `RECENCY_ALPHA`, … — grep
   `HINDSIGHT_API_` in `server.py` and `tests/conftest.py`; each must exist in the Rust
   config (doc 01) even if P2 features ignore them.
5. **Stub matching**: rules match on the JSON-schema **name** in `response_format` and on
   prompt substrings — another reason prompts and schema names are ported verbatim.
   An unmatched call fails the story with the rule to add, so a prompt drift is caught
   immediately.

The acceptance inventory is maintained in `tests/systest-enabled.txt` and
`tests/systest-excluded.tsv`. Every collected pytest node must be covered by one enabled
file or test selector, or have exactly one exclusion with an existing deviation ID and
a reason. The two optional ONNX cases require supplied real models (D-038, D-061).
The runner copies the pinned suite to a temporary directory, applies the launcher
and asynchronous test-synchronization patch to that copy, and uses the suite's
frozen uv dependency lock and the reference Python version. The trace-correlation
story waits for all expected scopes to flush within its existing polling deadline.
The mental-model placeholder story drains its queued refresh after checking the
placeholder, before the next story replaces shared stub rules. Both retain the
original assertions. The reference checkout stays untouched. Unknown selectors,
overlaps and unclassified tests fail before starting a server.

Run `make systest` with a disposable database URL and checksum-pinned text2date
weights. To inspect or shard the inventory, use the same runner.

```sh
python3 scripts/systest.py --inventory-only
HINDSIGHT_SYSTEST_DATABASE_URL=postgresql://localhost:5432/hindsight_test \
  python3 scripts/systest.py --shard 1/3
```

Each shard must use its own disposable database. The runner keeps all tests of a
story file together and balances the shards by collected test count. CI builds the
release binaries once and runs three shards against independent PostgreSQL 18 services.
Use `--report-dir` to retain JUnit and server fixture logs in a new per-run folder.
CI uploads one such report for each shard.
Run the optional CPU ONNX stories alone with `--optional-models-only`, or alongside
the acceptance suite with `--include-optional-models`. Supply
`HINDSIGHT_TEST_ONNX_MODEL_DIR`, `HINDSIGHT_TEST_ONNX_RERANKER_MODEL_DIR`, and the
configured ONNX Runtime shared library (`ORT_DYLIB_PATH` where required).

The Doc 11 §2 control-plane smoke used the pinned, unmodified Next.js standalone
against the Rust release candidate, the local system-test provider stub and a fresh
PostgreSQL 18.7 database. In headless Chrome 159, all six page routes and the relevant
memory and knowledge bank tabs opened on the seeded banks. Across 46 navigation
and interaction checks (including supplemental table/list and document-tab clicks),
34 page responses and 306 API responses covering 40 distinct API paths returned
HTTP 200, with no browser runtime, console or API errors. Seeded world facts,
observation, entities, document/chunks, generated page and model, recall, reflect
and knowledge document/search rendered. The login page was opened in public mode;
authenticated workflows and destructive UI actions were outside this smoke. For
the local standalone, use `HOSTNAME=localhost` and navigate through `localhost`
with the same port so Next.js locale rewrites resolve within the same origin.

Story → phase map (historical porting order)

| Stories | Feature | Phase |
|---|---|---|
| 01–09, 17, 18, 122 (wordless) | retain/recall/budgets/tags/temporal/min_scores | W2 |
| 10–16, 19, 125 (bulk delete) | documents, append, replace, curation, clear | W2–W3 |
| 20–29, 102 | consolidation, observations, scopes, strategies | W3 |
| 30–38, 116/120/123/126 (pages) | mental models, pages | W3–W4 |
| reflect stories (`grep -l reflect tests/`) | reflect | W3 |
| mcp stories (`*mcp*`) | MCP | W3–W4 |
| 110–115 knowledge, session stories | P2 | W5 |

## 3. Golden data generated from Python (one-time scripts, `scripts/golden/`)

The deterministic generators accept `--check`, compare exact generated bytes and
report drift without changing files. The reference Python version is
`hindsight/.python-version`; the small generation environment pins its required packages
in `scripts/golden/requirements.txt`. Run every committed fixture check with

```sh
uv run --no-project --python "$(cat hindsight/.python-version)" \
  --with-requirements scripts/golden/requirements.txt python scripts/golden/check_all.py
```

Outputs are committed under `crates/*/tests/golden/`, with prompt templates
and the HTTP/MCP catalog using their existing paths.

| Script | Produces | Used by |
|---|---|---|
| `retain.py` | Exact Python `chunk_text` output and retained fact JSON Schema variants | doc 05 §3–4 |
| `schemas.py` | Pydantic response models and free/named Reflect turn schemas. Native tests compare declared fields and discriminators at the Rig schema boundary (D-042, D-084, D-087) | doc 03 §4 |
| `prompts.py` | rendered prompts for fixed inputs (retain user/system, consolidation, reflect system, delta refresh) | docs 05, 07, 08, 09 |
| `date_windows.py` | 2,538 reference query × anchor windows through text2date 0.1.3, with tzdata 2025.2 | doc 04 §4 |
| `model_providers.py` | Optional Python BGE vectors and hs-rerank-1 scores for 50 inputs, with supplied real model directories and torch | doc 04 §5 |
| `scoring.py` | `apply_combined_scoring`, RRF, `_select_with_temporal_coverage` on fixtures | doc 06 |
| `entity_scores.py` | SequenceMatcher ratio + trigram sims + final scores | doc 05 §5.2 |
| `tokens.py` | token counts and truncations for o200k_base and cl100k_base | doc 01 |
| `webhook_sig.py` | signatures for fixed secret/body/ts | doc 10 §4 |
| `mcp_tools.py` | `tools/list` JSON per MCP mode | doc 12 |
| `timestamps.py` | bank-timezone timestamp normalization | doc 01 |
| `memory_defense.py` | reference detector catalog, Unicode decimal table and redaction cases | doc 13 |
| `lexical.py` | deterministic BLAKE2b-8 lexical embedding vectors, including CJK and punctuation-only text | doc 17 |

## 4. Porting the Python unit tests

`hindsight-api-slim/tests/` has ~500 files. Don't port wholesale. For each module you port,
open its test files (`tests/test_<module>*.py`), port the **table-driven pure-logic cases**
(they encode bug fixes referenced by issue numbers), skip tests of Python plumbing
(asyncpg pools, FastAPI internals, Oracle).

## 5. CI gates (in addition to AGENTS.md §7 checks)

Run Rust checks with the workspace-pinned Rust 1.100.1 toolchain.

1. Formatting, all-target/all-feature Clippy, default and all-feature workspace
   tests, rustdoc and golden fixture checks.
2. OpenAPI diff (doc 11), configuration documentation, and fresh/adopted PostgreSQL
   schema parity (doc 02 §8).
3. `make coverage-live` runs the ordinary and live PostgreSQL suites with the same
   instrumented all-feature workspace build and publishes a coverage summary and HTML.
   Instrumented tests run serially to keep process-wide descriptor-count measurements
   independent of concurrently opening and closing descriptors.
   `make test-live` runs the live suite without instrumentation. Timing-only benchmarks
   and local models requiring supplied assets are outside the ordinary live suite.
   `scripts/live_test_args.py --report` audits the exact ignored-test names and keeps
   paired attachment correctness tests live. Storage CI uses the pinned Python uv
   environment for two-way ZIP interoperability and migration adoption and installs
   Poppler, FFmpeg and standard system utilities for media tests.
4. The release build runs the full pinned text2date corpus against checksum-verified
   weights. The same release binaries are shared by the three blackbox shards.
5. `cargo deny --all-features check` verifies dependency licenses and advisories.

## 6. Benchmark gate (end of W2)

Defined in doc 18 §5: seeded banks (1 k × 1 k units and 10 × 100 k units), stub LLM;
recall p50/p95 per budget, retain throughput, semantic-query planning time vs bank count,
`memory_units` + `memory_links` size per 1 k units, local rerank CPU time. Runs as a
manual/nightly job (`cargo bench`-style binary under `benches/`, not in the PR gate);
results are recorded in doc 18 and decide A1's threshold and B1–B4. Existing focused
benchmarks are run in release mode using their ignored Rust test selectors; their
wall-clock measurements do not gate ordinary PR builds.

The completed per-pass benchmark modules, together with the superseded implementations
they compared against, were removed from `src/` once their results were recorded. A
selector or module cited in docs 05–16 that no longer exists can be run at commit
`cb1f9fa`.

## 7. Implementation and review rounds

The complete collection has 502 enabled cases, 49 deviation-linked exclusions,
and two separately runnable real-model cases. Every exclusion is an exact
collected node in the reconciled manifest. Reduced trace cases are covered by
native retrieval, scoring and date assertions. Decision-orchestrated Reflect,
legacy listwise behavior, dynamic Python hooks and other explicitly deferred
provider behaviors retain their registered deviation IDs. The initial
acceptance run exposed missing behavioral contracts even when the corresponding
native unit tests passed. The corrections cover retain/document convergence,
consolidation recovery and triage, model refresh and citation grounding, MCP
initialization, attachment lifecycle, provider failures and authorization.

1. Consolidate fixture generation, story inventory and CI builds. All twelve
   deterministic Python generator checks ran in 22.32 seconds on the pinned
   Python environment. One exact inventory collection partitions the full suite
   and groups related cases in independent database shards. CI builds the release
   executable set once and reuses it across all three shards. The coverage gate
   shares one instrumented workspace build and validates the ignored-test selection.
2. Reuse the existing native provider and storage paths. Retrieval shares the
   independently filtered graph-seed and semantic candidates without an extra
   ANN query, and performs no additional healthy-path seed filtering when the
   existing semantic floor and budget already apply. Remote provider scores retain
   their JSON precision. Anthropic workload identity uses Rig middleware with a
   shared expiring credential, and retain checks embedding health only after a
   transient failure. Scoped entity-detail reads use the existing posting and
   scope indexes. In a matched PostgreSQL 18 fixture containing 110,000 units
   and 202,000 postings, median entity-detail time changed from 202.1 to 18.6 ms.
3. Reuse prompt and evidence preparation. Reflect shares the canonical
   280-character page-snippet helper with page search and the same structured
   extraction prompt/schema path with refresh. On a paired native multilingual
   3.5 KiB-page workload, snippet preparation changed from 305.082 to 24.349 ms
   for 100 × 100 pages. Skipping empty citation filtering changed 2.695 to
   0.002 ms for 2,048 × 512 entries, with identical selected IDs. Consolidation
   triage bypasses evidence lookup and writer calls when the decision settles the
   facts. Corrective consolidation batches now borrow unchanged fact slices and
   allocate only omitted retry subsets. For an all-addressed 10,000-fact queue,
   the paired isolated median changed from 50,127 to 7,666 ns. With 5% omitted,
   it changed from 64,680 to 15,138 ns. The resulting batch sequences matched.
4. Preserve the correctness mechanism while reducing redundant maintenance.
   The worker reuses the bounded selected entity candidates for exact posting-count
   repair and orphan cleanup in one transaction. On 120 selected candidates and
   200,000 postings, the fused CTE median was 2.78 ms, compared with 19.48 ms for
   separate grouped updates and deletion; the stored rows matched. Identical
   streaming retain rechecks actual durable progress before resetting its bounded
   no-progress conflict counter (D-030). The delayed-provider 60-chunk concurrency
   regression passed six consecutive native executions. The default-template
   creation receipt fences postcommit resource definitions to the exact bank UUID.
   A no-work round skips lifecycle deliveries, timestamp updates and page refreshes
   unless it carries persisted refresh work. Claimed model refreshes also validate
   the planned bank incarnation before entering the agent.

These are local paired measurements and isolated microbenchmarks of the named
operations. The manual end-to-end architecture benchmark in Doc 18 measures
recall and retain at the larger bank distributions.

## 8. Verification of the completed testing slice

The release was built with Rust 1.100.1 and exercised against PostgreSQL 18.7 with
pgvector, including both UTF-8 and `SQL_ASCII` databases. The reference suite used
the pinned Python 3.11.15 environment and the immutable Rust release executables.

- All **502 enabled upstream system-test cases** passed in three independent
  databases (168, 167 and 167). The 49 explicitly excluded deviation cases and
  the two separately runnable ONNX cases account for the complete 553-node inventory.
  Both real CPU ONNX lifecycle and reranking stories also passed on the preceding
  candidate, whose provider code is identical. The unmodified Python story bodies
  and the reference client were used in every run.
- The final ordinary default-feature and instrumented all-feature suites each
  passed 326 tests. All 241 selected native live PostgreSQL contract tests passed
  under `make coverage-live`. The final all-feature unit pass was accumulated into
  the live coverage report after the last grounding correction.
- The twelve pinned deterministic golden generators checked successfully, and all
  2,538 date-parser query cases matched the reference. The real control-plane
  smoke and provider-model checks are documented in §2 and §3.
- Formatting, workspace all-target/all-feature Clippy with `-D warnings`, the
  no-default-feature workspace check, warning-denied rustdoc, configuration
  generation/check, OpenAPI diff (144 operations; zero pending), and `cargo deny`
  advisory, license, source and dependency checks passed. On macOS, the linker
  emitted the compact-unwind size warning when linking large debug HTTP test binaries.
- The initial reference runs exposed defects that native tests had missed. The
  final targeted regressions included 16 attachment stories in a `SQL_ASCII`
  database, the imported grounded-model story, stale-bank refresh fencing, and
  observation-enabled deferred retraction. The final complete acceptance run
  included every formerly failing supported story.

### Coverage

The merged ordinary and live instrumented workspace measured **77.97% line
coverage**. The following table compares executable lines in each changed Rust
production file and the changed executable lines in that file relative to the
Doc 16 commit. Macro catalog edits and comment-only changes without executable
line mappings use an em dash.

| Changed production file | Line coverage | Changed executable lines |
|---|---:|---:|
| `hindsight/src/lib.rs` | 0.00% (0/180) | 0.00% (0/10) |
| `hs-api/src/banks.rs` | 84.69% (448/529) | 93.75% (30/32) |
| `hs-api/src/error.rs` | 98.15% (106/108) | 100.00% (2/2) |
| `hs-api/src/http.rs` | 87.75% (437/498) | 77.78% (7/9) |
| `hs-api/src/mcp/transport.rs` | 96.26% (206/214) | 100.00% (1/1) |
| `hs-api/src/memory/documents.rs` | 89.80% (308/343) | 100.00% (5/5) |
| `hs-api/src/memory/wire.rs` | 98.06% (152/155) | 100.00% (5/5) |
| `hs-api/src/memory.rs` | 90.41% (462/511) | 43.75% (7/16) |
| `hs-api/src/models.rs` | 93.41% (794/850) | 97.92% (47/48) |
| `hs-api/src/operations.rs` | 91.89% (510/555) | 100.00% (6/6) |
| `hs-core/src/config/bank_template.rs` | 85.06% (131/154) | 85.06% (131/154) |
| `hs-core/src/config/fields.rs` | — | — |
| `hs-core/src/config/mod.rs` | 92.51% (173/187) | — |
| `hs-core/src/config/resolver.rs` | 97.72% (472/483) | 98.21% (55/56) |
| `hs-core/src/config/validation.rs` | 87.63% (326/372) | 0.00% (0/3) |
| `hs-core/src/context.rs` | 80.52% (215/267) | — |
| `hs-core/src/error.rs` | 100.00% (5/5) | — |
| `hs-engine/src/consolidation/batch.rs` | 76.63% (1010/1318) | 96.61% (114/118) |
| `hs-engine/src/consolidation/llm.rs` | 88.04% (162/184) | 100.00% (8/8) |
| `hs-engine/src/consolidation/normalize.rs` | 96.19% (505/525) | 100.00% (91/91) |
| `hs-engine/src/consolidation/prompt.rs` | 84.28% (579/687) | — |
| `hs-engine/src/consolidation/prompt_golden.rs` | 100.00% (43/43) | 100.00% (43/43) |
| `hs-engine/src/consolidation/triage.rs` | 94.16% (258/274) | 94.16% (258/274) |
| `hs-engine/src/consolidation.rs` | 89.12% (565/634) | 84.78% (39/46) |
| `hs-engine/src/documents.rs` | 91.88% (181/197) | 76.19% (16/21) |
| `hs-engine/src/engine.rs` | 75.00% (408/544) | 100.00% (2/2) |
| `hs-engine/src/files.rs` | 62.41% (533/854) | 100.00% (7/7) |
| `hs-engine/src/lib.rs` | 100.00% (9/9) | — |
| `hs-engine/src/mental_models/crud.rs` | 91.85% (1195/1301) | 90.91% (40/44) |
| `hs-engine/src/mental_models/delta.rs` | 75.91% (312/411) | — |
| `hs-engine/src/mental_models/delta_golden.rs` | 94.44% (34/36) | 94.44% (34/36) |
| `hs-engine/src/mental_models/refresh.rs` | 83.60% (1412/1689) | 86.82% (112/129) |
| `hs-engine/src/provider_health.rs` | 42.86% (21/49) | 42.86% (21/49) |
| `hs-engine/src/recall/decision.rs` | 76.62% (403/526) | 57.14% (4/7) |
| `hs-engine/src/recall/rank.rs` | 82.99% (605/729) | 100.00% (1/1) |
| `hs-engine/src/recall/rank_golden.rs` | 100.00% (105/105) | 100.00% (105/105) |
| `hs-engine/src/recall/retrieve.rs` | 93.47% (272/291) | 82.09% (55/67) |
| `hs-engine/src/reflect/evidence.rs` | 88.32% (1724/1952) | 100.00% (94/94) |
| `hs-engine/src/reflect/protocol.rs` | 87.16% (258/296) | 100.00% (7/7) |
| `hs-engine/src/reflect/protocol_golden.rs` | 100.00% (51/51) | 100.00% (51/51) |
| `hs-engine/src/reflect/tools.rs` | 95.07% (926/974) | 66.67% (2/3) |
| `hs-engine/src/reflect.rs` | 87.35% (1664/1905) | 88.71% (110/124) |
| `hs-engine/src/retain/curation.rs` | 90.44% (369/408) | 100.00% (5/5) |
| `hs-engine/src/retain/entities.rs` | 86.53% (636/735) | — |
| `hs-engine/src/retain/entities_golden.rs` | 100.00% (25/25) | 100.00% (25/25) |
| `hs-engine/src/retain/extract.rs` | 67.77% (593/875) | 100.00% (2/2) |
| `hs-engine/src/retain/plan.rs` | 88.05% (825/937) | 88.89% (128/144) |
| `hs-engine/src/retain/validation.rs` | 81.82% (162/198) | 88.00% (22/25) |
| `hs-engine/src/retain.rs` | 95.24% (1982/2081) | 98.32% (117/119) |
| `hs-engine/src/sessions.rs` | 85.70% (1163/1357) | 100.00% (9/9) |
| `hs-engine/src/transfer/templates.rs` | 83.58% (280/335) | 89.47% (68/76) |
| `hs-engine/src/transfer.rs` | 80.94% (480/593) | 16.67% (1/6) |
| `hs-engine/src/worker/webhook.rs` | 64.80% (405/625) | — |
| `hs-engine/src/worker/webhook_golden.rs` | 100.00% (20/20) | 100.00% (20/20) |
| `hs-engine/src/worker.rs` | 86.85% (819/943) | 100.00% (52/52) |
| `hs-models/src/decide.rs` | 90.35% (365/404) | 100.00% (35/35) |
| `hs-models/src/embed/coalesce.rs` | 80.68% (142/176) | 0.00% (0/10) |
| `hs-models/src/llm/telemetry.rs` | 93.69% (104/111) | 100.00% (4/4) |
| `hs-models/src/llm/workload_identity.rs` | 71.89% (179/249) | 71.89% (179/249) |
| `hs-models/src/llm.rs` | 87.93% (284/323) | 69.57% (48/69) |
| `hs-models/src/local.rs` | 0.00% (0/378) | 0.00% (0/2) |
| `hs-models/src/rerank.rs` | 83.46% (333/399) | 100.00% (7/7) |
| `hs-store/src/banks.rs` | 91.78% (726/791) | 89.73% (131/146) |
| `hs-store/src/consolidation.rs` | 97.82% (584/597) | 100.00% (17/17) |
| `hs-store/src/document_mutations.rs` | 83.39% (698/837) | 100.00% (3/3) |
| `hs-store/src/documents.rs` | 87.60% (643/734) | 84.00% (21/25) |
| `hs-store/src/files.rs` | 86.70% (606/699) | — |
| `hs-store/src/graph_maintenance.rs` | 97.32% (145/149) | 100.00% (13/13) |
| `hs-store/src/http_reads.rs` | 87.73% (772/880) | 93.94% (31/33) |
| `hs-store/src/mental_models.rs` | 84.83% (766/903) | 100.00% (32/32) |
| `hs-store/src/observations.rs` | 94.51% (671/710) | 100.00% (1/1) |
| `hs-store/src/operations.rs` | 71.83% (788/1097) | 92.31% (12/13) |
| `hs-store/src/pages.rs` | 87.01% (1802/2071) | 96.30% (26/27) |
| `hs-store/src/pool.rs` | 83.73% (247/295) | 86.67% (13/15) |
| `hs-store/src/recall/hydration.rs` | 93.23% (1474/1581) | 100.00% (8/8) |
| `hs-store/src/recall.rs` | 90.85% (1033/1137) | 100.00% (3/3) |
| `hs-store/src/sessions.rs` | 92.35% (652/706) | 100.00% (4/4) |
| `hs-store/src/transfer/restore.rs` | 89.98% (467/519) | 100.00% (4/4) |
| `hs-store/src/webhooks.rs` | 66.77% (430/644) | 93.33% (14/15) |
| **Combined** | **85.24% (39650/46517)** | **88.69% (2565/2892)** |

Remaining uncovered changed lines include the real-process shutdown and startup
branches (`hindsight/src/lib.rs`) primarily exercised by the rollout and worker
reference stories, the local-model initialization/inference code exercised by
separate real ONNX stories, and provider outage/recovery, coalesced embedding
errors, content-policy and authentication paths exercised by the stub-backed
release stories (including 65, 99, 100 and 116). The instrumented workload-identity
unit tests cover a shared exchange and transmitted bearer; alternate real
credential discovery inputs, unavailable cloud identity endpoints and transport
error variants remain outside the local provider test. Other uncovered lines
cover rare malformed model-response repair and template validation variants,
empty/error returns of optional retrieval and document operations, transaction
failures, lost/replaced rows, and worker/database cancellation races that require
specific failure injection or concurrent database faults. The matched scope,
attachment, refresh, retain retry and worker regressions exercise the normal
contracts and selected deterministic faults, but do not exhaust those error
variants. The public decision-orchestrated Reflect and detailed recall trace
remain the registered deviations listed in the acceptance inventory.
