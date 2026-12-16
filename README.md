# hindsight-rs

A Rust reimplementation of [Hindsight](https://github.com/hindsightai/hindsight), the
agent-memory server. It is meant as a drop-in replacement for the Python `hindsight-api`,
`hindsight-worker` and `hindsight-admin`: same HTTP API, database schema, configuration
(`HINDSIGHT_API_*`), MCP tools and prompts. The existing web UI, SDKs and integrations work
against it unchanged.

The Rust foundation and PostgreSQL 18 storage are implemented. The API and worker
binaries initialize storage at startup. HTTP serving and task execution are tracked
in their respective specs.

## Layout

| Path | What |
|---|---|
| `docs/` | Specs. Start with [`docs/00-overview.md`](docs/00-overview.md) |
| `crates/` | Rust workspace: `hs-core`, `hs-store`, `hs-models`, `hs-engine`, `hs-api`, and `hindsight` (the binaries) |
| `hindsight/` | Git submodule: the Python reference implementation, pinned to the revision named in doc 00. Also provides the web UI and the system-test suite |
| `prompts/` | LLM prompts, ported verbatim from the reference |
| `tests/` | System-test allowlist and the patch that points the reference suite at the Rust binaries |
| `scripts/golden/` | Scripts that produce golden outputs from the Python reference |

## Prerequisites

- Rust 1.100.1, pinned by `rust-toolchain.toml` for rustup and CI. The workspace supports Rust 1.100.x.
- Node.js and npm (web UI)
- PostgreSQL 18 with pgvector for storage integration tests (CI uses `pgvector/pgvector:pg18`)
- [`cargo-llvm-cov`](https://github.com/taiki-e/cargo-llvm-cov) for `make coverage` and the toolchain's `llvm-tools` component.
  `cargo` must be rustup's proxy: a Homebrew `rust` install ahead of rustup in `PATH` ignores
  `rust-toolchain.toml` and has no `llvm-tools`. Either fix `PATH` or run
  `make coverage CARGO="rustup run 1.100.1 cargo"`.

```sh
git clone --recurse-submodules <this repo>
# or, in an existing clone:
git submodule update --init
```

## Build, test, run

| Command | Does |
|---|---|
| `make` | Builds the Rust binaries and the web UI |
| `make agent` | `target/release/hindsight-{api,worker,admin}` (`PROFILE=dev` for a debug build) |
| `make ui` | Web UI as a Next.js standalone build in `hindsight/hindsight-control-plane/standalone` |
| `make test` | Rust tests (default and all features) and the web UI's unit tests |
| `make coverage` | Rust coverage summary and `target/llvm-cov/html/index.html` |
| `make clean` | Removes build outputs |

See [configuration](docs/configuration.md) for supported settings and defaults. After
changing a config field, run `cargo run --locked --bin hindsight-admin -- config-docs`
to regenerate the reference and `.env.example`.

Apply the baseline to a PostgreSQL 18 database with pgvector:

```sh
HINDSIGHT_API_DATABASE_URL=postgresql://user:pass@localhost:5432/hindsight \
  cargo run --locked --bin hindsight-admin -- run-db-migration
```

Run the storage integration suite on a disposable PostgreSQL 18 database:

```sh
HINDSIGHT_STORAGE_TEST_URL=postgresql://user:pass@localhost:5432/hindsight_test \
  cargo test --locked -p hs-store --test storage -- --ignored
```

## Contributing

Read [`AGENTS.md`](AGENTS.md) (engineering rules and quality gates) and the spec for the
module you work on. The Python code in `hindsight/` is the reference: the Rust server must
behave the same, except for the differences listed in
[`docs/19-deviations.md`](docs/19-deviations.md). A change that adds a difference updates
that file in the same change.

CI (`.github/workflows/ci.yml`) checks generated prompts and configuration docs, formatting,
Clippy, tests, PostgreSQL 18 schema parity and adoption, rustdoc, and dependencies.
The OpenAPI parity and system-test jobs are enabled
as their features land.

## License

MIT (see `Cargo.toml`). The reference implementation in `hindsight/` has its own license.
