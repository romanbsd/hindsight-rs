# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

`AGENTS.md` holds the engineering rules and quality gates. This file adds commands and architecture.

## What this is

A Rust drop-in replacement for the Python Hindsight agent-memory server: same HTTP API, MCP tools, `HINDSIGHT_API_*` settings, PostgreSQL schema, prompts and webhook payloads. `hindsight/` is a git submodule pinned to the reference revision; never edit it. Specs in `docs/00`–`19` say what each module must do and which Python code it follows. Start with `docs/00-overview.md`, then read the spec for the module you are changing.

## Commands

```sh
git submodule update --init                 # required: reference code, UI, system tests
make agent                                  # release binaries; PROFILE=dev for a debug build
make ui                                     # Next.js control plane from the submodule
make test-agent                             # default tests, default and all features

cargo test --locked -p hs-engine --lib worker::tests::name        # one unit test
cargo test --locked -p hs-engine --test worker name -- --ignored  # one live PostgreSQL test
```

Tests that need PostgreSQL, model weights or other assets are `#[ignore = "reason"]`, so a plain `cargo test` skips them. Live tests need a **disposable** PostgreSQL 18 database with pgvector:

```sh
export HINDSIGHT_STORAGE_TEST_URL=postgresql://...
make test-live
```

- Use `make test-live` rather than a bare `--ignored`: `scripts/live_test_args.py` skips timing benchmarks and tests with separate gates, choosing them by the wording of the ignore reason. Keep that wording accurate; `--report` lists the classification.
- One transfer test also needs `HINDSIGHT_TRANSFER_REFERENCE_PYTHON`, an interpreter with the pinned `hindsight-api-slim` installed. See the `storage` job in `.github/workflows/ci.yml`.

System (acceptance) tests run the pinned Python suite against the release binaries. They delete leftover banks, so the database must be disposable:

```sh
export HINDSIGHT_SYSTEST_DATABASE_URL=postgresql://...
make systest
python3 scripts/systest.py --shard 1/3      # one shard, using binaries already built
```

Every collected story must appear in `tests/systest-enabled.txt` or, with a deviation ID, in `tests/systest-excluded.tsv`.

Checks CI runs beyond the gates in `AGENTS.md`:

```sh
python3 scripts/check_deviations.py
python3 scripts/check_config_support.py
cargo run --locked --bin hindsight-admin -- config-docs --check   # omit --check to regenerate
cargo check --locked --workspace --no-default-features
cargo deny --all-features check
```

## Architecture

Crate dependencies point one way: `hs-core` ← `hs-models`, `hs-store` ← `hs-engine` ← `hs-api` ← `hindsight` (the binaries `hindsight-api`, `-worker`, `-admin` and `-mcp-local`).

- **`hs-core`**: configuration, request context, errors, tag scopes, tokens, telemetry. No SQL.
- **`hs-models`**: LLM (through the Rig library), embedding, rerank and decision-model clients, plus the local date model. `local-models` is a default feature.
- **`hs-store`**: the only crate that runs SQL in production code. `PgStore` is one concrete type, with no storage trait. `sqlx` is only a dev-dependency of `hs-engine`.
- **`hs-engine`**: `MemoryEngine` holds the shared state; each pipeline adds its methods in its own module.
- **`hs-api`**: HTTP and MCP transports over the engine.

**Data flow:** `retain` extracts facts with an LLM, embeds them and links them into a graph. `consolidation` turns facts into observations, then refreshes mental models and pages whose scope is affected. `recall` fuses semantic, keyword, graph and temporal search, then reranks. `reflect` is an agent loop over all of these.

**Background work** is rows in `async_operations`, claimed by `hs-engine/src/worker.rs`. The API process runs a worker too, unless disabled. `failure()` in that file is the single policy for whether an error retries, defers without spending a retry, or fails.

**Bank writes** go through `bank_commit!` (`hs-store/src/pool.rs`), which holds a per-bank advisory lock for one short transaction (D-030). Never make LLM, embedding or HTTP calls inside it: plan first, then check that the inputs are unchanged and return `Error::Replan` if they are not. `now()` inside the transaction is the time before waiting for the lock; use `clock_timestamp()` for the current time.

## Changes that touch several places

- **HTTP or MCP operation:** `docs/reference/openapi.json` is the contract. Each operation needs a row in the policy table in `hs-api/src/contract.rs` (effect, tag scope, precheck, audit), and a test fails if one is missing.
- **Configuration:** settings are declared in the `config_fields!` table in `hs-core/src/config/fields.rs` (LLM slots in `config/llm.rs`). Run `config-docs` afterwards to regenerate `docs/configuration.md` and `.env.example`.
- **Accepted but ignored settings:** some reference settings parse but have no effect, such as `LLM_MAX_CONCURRENT` (D-043). Check `docs/configuration.md` before relying on one.
- **Prompts:** `prompts/*.txt` are copied verbatim from Python and compiled in. The system-test stub matches on prompt text and JSON-schema names, so rewording breaks stories.
- **Schema:** `migrations/0001_baseline.sql` matches the Python schema, and databases created by Python are adopted in place. Add a new numbered migration; do not edit an existing one.
- **Generated reference files:** do not hand-edit `docs/reference/`.
