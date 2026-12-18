# 17 — Testing & parity strategy

Applies to every phase. One agent owns the harness (W0–W1); feature agents add tests to it.

## 1. Layers

| Layer | Where | Tools |
|---|---|---|
| Unit (pure logic: chunking, parsing, scoring, RRF, tag SQL builder, entity scoring, scopes) | `#[cfg(test)]` in each crate | `rstest` (tables), `proptest` (tag filter, chunker invariants), `insta` (prompt/schema snapshots) |
| Repository / SQL | `crates/hs-store/tests/` | PostgreSQL 18 with pgvector, one schema per test. CI supplies `pgvector/pgvector:pg18`; locally set `HINDSIGHT_STORAGE_TEST_URL` to a disposable database. |
| Provider clients | `crates/hs-models/tests/` | `wiremock` |
| Engine integration | `crates/hs-engine/tests/` | real PG + `MockLlm` + deterministic embedder (lexical hash, same algorithm as the system-test stub: `hindsight_system_tests/lexical.py`) |
| HTTP contract | `crates/hs-api/tests/` | `tower::ServiceExt::oneshot`, OpenAPI diff (doc 11 §2) |
| **System (acceptance)** | `hindsight/hindsight-system-tests/` (reused as-is) | Python client + stub LLM server against the Rust binary |

## 2. System tests = acceptance suite

The 150 Python stories (`tests/test_*.py`) drive a real server only through the published
Python client and a stub server that implements OpenAI chat + embeddings and a
Cohere-compatible rerank (`hindsight_system_tests/stub_server.py`, rules in
`rulebook.py`). No production-code coupling except:

1. **Launch command**: `server.py::_start` runs `["uv","run","--project",API_DIR,*command]`
   (`hindsight-api`, `hindsight-worker`, `hindsight-admin`). Add an env override, e.g.
   `HINDSIGHT_SYSTEST_SERVER_CMD=/path/to/target/release/` → run
   `<dir>/<command>` directly. Small patch to the vendored copy, kept in this repo
   (`tests/systest.patch`) — do not fork the suite.
2. **Database**: the fixtures start embedded Postgres via `pg0`. Either keep that (the
   Rust server only needs `HINDSIGHT_API_DATABASE_URL`) or point at a testcontainer.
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

Story → phase map (run the subset matching the implemented phase; CI keeps an allowlist
file `systest-enabled.txt` that grows wave by wave):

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

Run inside the Python venv (`uv run --project hindsight/hindsight-api-slim python …`) and
commit outputs under `crates/*/tests/golden/`:

| Script | Produces | Used by |
|---|---|---|
| `retain.py` | Exact Python `chunk_text` output and retained fact JSON Schema variants | doc 05 §3–4 |
| `schemas.py` | `model_json_schema()` for every LLM response model + schema names | doc 03 §4 |
| `prompts.py` | rendered prompts for fixed inputs (retain user/system, consolidation, reflect system, delta refresh) | docs 05, 07, 08, 09 |
| `date_windows.py` | Replay the vendored query × anchor corpus through text2date 0.1.3 | doc 04 §4 |
| `model_providers.py` | Python BGE vectors and hs-rerank-1 scores for 50 local model inputs | doc 04 §5 |
| `scoring.py` | `apply_combined_scoring`, RRF, `_select_with_temporal_coverage` on fixtures | doc 06 |
| `entity_scores.py` | SequenceMatcher ratio + trigram sims + final scores | doc 05 §5.2 |
| `tokens.py` | token counts / truncations o200k_base | doc 01 |
| `webhook_sig.py` | signatures for fixed secret/body/ts | doc 10 §4 |
| `mcp_tools.py` | `tools/list` JSON per MCP mode | doc 12 |
| `embeddings.py` / `rerank.py` | local model outputs for 50 samples (needs torch; optional) | doc 04 §5 |

## 4. Porting the Python unit tests

`hindsight-api-slim/tests/` has ~500 files. Don't port wholesale. For each module you port,
open its test files (`tests/test_<module>*.py`), port the **table-driven pure-logic cases**
(they encode bug fixes referenced by issue numbers), skip tests of Python plumbing
(asyncpg pools, FastAPI internals, Oracle).

## 5. CI gates (in addition to AGENTS.md §7 checks)

Run Rust checks with the workspace-pinned Rust 1.100.1 toolchain.

1. `cargo fmt`, `clippy -D warnings`, and `cargo test --workspace`. The PostgreSQL 18
   storage job also runs `cargo test -p hs-store --test storage -- --ignored` and
   `cargo test -p hs-engine --test retain -- --ignored`.
2. OpenAPI diff (doc 11).
3. Baseline schema diff (doc 02 §8).
4. System tests (enabled allowlist) against the release binary.
5. `cargo deny check` (licenses/advisories).

## 6. Benchmark gate (end of W2)

Defined in doc 18 §5: seeded banks (1 k × 1 k units and 10 × 100 k units), stub LLM;
recall p50/p95 per budget, retain throughput, semantic-query planning time vs bank count,
`memory_units` + `memory_links` size per 1 k units, local rerank CPU time. Runs as a
manual/nightly job (`cargo bench`-style binary under `benches/`, not in the PR gate);
results are recorded in doc 18 and decide A1's threshold and B1–B4.
