# hindsight-rs

**A highly optimized Rust implementation of [Hindsight](https://github.com/hindsightai/hindsight), the agent-memory server.** It provides long-term, searchable memory for agents through a compatible HTTP API and MCP server, backed by PostgreSQL 18 and pgvector. The existing Hindsight SDKs, client CLI, and Next.js control plane can connect to the Rust server.

The implementation targets Python Hindsight **1.3.2**, pinned at upstream commit
`f61278adf2a30b7377d2b85bff7b13956af4c977` (Alembic revision `d8f3b1a6c2e9`).
See the [compatibility and deviation register](docs/19-deviations.md) for intentional differences and deferred features.

## Why Rust?

- **Efficient retrieval.** Parallel semantic, full-text, temporal, and graph retrieval, followed by rank fusion, reranking, and token-budgeted result assembly. Narrow SQL projections, indexed date ranges, and batched hydration reduce database work and data transfer. An optional read replica offloads candidate selection.
- **High-throughput ingestion.** Streaming retain, coalesced embeddings, bounded model concurrency, per-bank transactional writes, and checkpoints for durable operations. Consolidation batches related-memory lookups and commits derived writes transactionally.
- **Scalable storage and workers.** Exact vector search for small banks, lazy partial HNSW indexes starting at 10,000 rows per bank and fact type with reclamation as banks shrink, PostgreSQL `LISTEN/NOTIFY` worker wakeups, indexed work claiming, and shared admission budgets for bulk preparation.
- **Native model integration.** Rig for LLMs, FastEmbed and ONNX Runtime for local embeddings and cross-encoder reranking, and a native text2date implementation. The default server and worker are native Rust executables.
- **Production operations.** Tenant isolation, compiled extension hooks, async workers, webhooks, audit and model-call tracing, Prometheus metrics, OpenTelemetry, native backups, portable bank transfers, durable cloud object retirement, and resumable reembedding.

### Measured performance

Repeated paired measurements drive the optimization choices. Selected local results from the final review follow.

| Workload | Original path | Optimized path |
|---|---:|---:|
| One-day temporal query, 100,000 facts | 60.586 ms | **0.142 ms** |
| Scoped entity detail, 110,000 units and 202,000 postings | 202.1 ms | **18.6 ms** |
| Entity counter repair, 120 candidates and 200,000 postings | 19.48 ms | **2.78 ms** |
| Shared lexical scoring, 100,000-fact bank in a million-row table | 42.062 ms | **30.289 ms** |
| Knowledge-bank role scoring, one million passages | 6,115.332 ms | **4,313.270 ms** |

These are matched component benchmarks with equivalent results. The full architecture benchmark seeded **2 million facts, 8 million links, and 1,010 banks**. With deterministic model fixtures, native low-budget recall on a 1,000-fact bank took 22.256 ms median (33.791 ms p95). The isolated semantic query on a 100,000-fact bank went from 93.052 ms to 5.354 ms median with HNSW. End-to-end latency and neighbor overlap vary by workload and budget. See the [architecture benchmark](docs/18-architecture-review.md) and [final implementation review](docs/17-testing.md) for the complete fixtures, quality checks, measurements, and reproducible commands.

A separate matched API workload against the pinned Python server returned the
same top-ranked fact on all 90 queries in each of four alternating rounds. The
native server had lower retain and recall latency at p50, p95 and p99 (recall p95
13.5 ms against 17.3 ms, retain p95 13.9 ms against 21.8 ms) and a sampled peak RSS
of 133,752 KiB against 337,360 KiB.
The [comparison and migration rehearsal](docs/18-architecture-review.md#python-reference-and-migration-rehearsal)
records the full timings and conditions.

## Installation

### Requirements

- **Rust 1.100.1** through rustup, pinned in `rust-toolchain.toml`. The workspace supports Rust 1.100.x.
- **PostgreSQL 18** with pgvector, `pg_trgm`, and `btree_gin`. The migration role needs permission to create the required extensions and schema objects.
- An LLM provider and an embedding provider suitable for your workload.
- ONNX Runtime API 24 or newer for local embeddings or local reranking. Remote-provider builds can omit the local-model feature.
- Python 3 for the one-time, checksum-verified date-model downloader. Python 3.11.15 and `uv` are used for the pinned reference acceptance suite.
- Node.js 22 or newer and npm if building the optional web control plane.
- Poppler (`pdfinfo`, `pdftotext`, `pdftoppm`) and FFmpeg (`ffmpeg`, `ffprobe`) if ingesting knowledge-bank media requiring those utilities.

### Build from source

Clone this repository with its submodule. In an existing checkout, start with the `git submodule update` command.

```sh
git clone --recurse-submodules https://github.com/romanbsd/hindsight-rs.git
cd hindsight-rs
git submodule update --init --recursive
rustup toolchain install 1.100.1 --profile minimal --component rustfmt,clippy
cargo build --locked --release -p hindsight --bins
```

The build produces four executables in `target/release/`.

| Binary | Purpose |
|---|---|
| `hindsight-api` | HTTP and MCP service, with an embedded worker enabled by default |
| `hindsight-worker` | Standalone worker for distributed background operations |
| `hindsight-admin` | Database migration, backup, restore, transfer, repair, and maintenance |
| `hindsight-mcp-local` | Native single-bank MCP server over stdio |

Equivalent Make targets are `make agent` and `make PROFILE=dev agent`. To install the executables into Cargo's bin directory, run `cargo install --locked --path crates/hindsight`.

The default build enables `local-models`. A remote-only installation can use
`cargo build --locked --release -p hindsight --bins --no-default-features`, with remote embeddings and a supported remote or `rrf` reranker configured. Enable `--features vertexai` for Vertex AI LLM support, or `--features cuda` for CUDA ONNX embeddings with a compatible runtime. See [model configuration](docs/04-embeddings-rerank.md).

### Installable archives and containers

The [distribution workflow](.github/workflows/distributions.yml) builds versioned Linux and macOS binary archives, including all four binaries and checksummed temporal model weights. After unpacking an archive, set `TEXT2DATE_WEIGHTS` to the extracted `text2date.safetensors` path and put its executables on `PATH`. The local-model feature requires the compatible ONNX shared library described below.

Build the remote-provider container from the same pinned Rust toolchain:

```sh
docker build -t hindsight-rs:local .
```

Run it with a configured database URL accessible from the container and the remote-provider settings in your `.env` file. After starting the PostgreSQL container using the commands below:

```sh
docker run --rm --network hindsight-net --env-file .env \
  -e HINDSIGHT_API_DATABASE_URL=postgresql://hindsight:hindsight-dev-only@hindsight-db:5432/hindsight \
  -p 127.0.0.1:8888:8888 hindsight-rs:local
```

Use `--build-arg LOCAL_MODELS=1` to build with local models and mount the compatible ONNX Runtime library into the container. The runtime uses an unprivileged service account, bundles the verified temporal model, Poppler and FFmpeg, and accepts any native binary as the container command.

### Start PostgreSQL in Docker (optional)

For local development, the PostgreSQL 18 image used by CI works with a persistent data volume.

```sh
docker network create hindsight-net
docker run -d --name hindsight-db \
  --network hindsight-net \
  -e POSTGRES_USER=hindsight \
  -e POSTGRES_PASSWORD=hindsight-dev-only \
  -e POSTGRES_DB=hindsight \
  -p 127.0.0.1:5432:5432 \
  -v hindsight-pgdata:/var/lib/postgresql \
  pgvector/pgvector:pg18

docker exec hindsight-db pg_isready -U hindsight -d hindsight
```

For an existing Python Hindsight database, follow [the migration guide below](#migrate-from-python-hindsight).

### Configure the server

Copy `.env.example` to `.env` in the working directory and edit the relevant uncommented settings. Environment variables override `.env` values. The [generated configuration reference](docs/configuration.md) lists settings, defaults, and per-bank options.

The following is a minimal remote-provider setup for the development database above. Replace the chat model and credential placeholders with values available to your provider account.

```dotenv
HINDSIGHT_API_DATABASE_URL=postgresql://hindsight:hindsight-dev-only@127.0.0.1:5432/hindsight
HINDSIGHT_API_HOST=127.0.0.1
HINDSIGHT_API_PORT=8888

HINDSIGHT_API_LLM_PROVIDER=openai
HINDSIGHT_API_LLM_MODEL=your-chat-model-id
HINDSIGHT_API_LLM_API_KEY=your-openai-api-key

HINDSIGHT_API_EMBEDDINGS_PROVIDER=openai
HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL=text-embedding-3-small
HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY=your-openai-api-key
HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS=1536
HINDSIGHT_API_RERANKER_PROVIDER=rrf
HINDSIGHT_API_KB_EMBEDDINGS_PROVIDER=text
```

This configuration uses reciprocal rank fusion (`rrf`) to order results. Text knowledge banks default to reusing the memory embedder. Configure a local or remote cross-encoder for neural reranking. OpenAI-compatible gateways, Anthropic, Gemini, Ollama, and other supported providers are covered by the [LLM](docs/03-llm.md) and [embedding/reranking](docs/04-embeddings-rerank.md) specs. A gateway can use its own endpoint and credential via the corresponding `HINDSIGHT_API_*_BASE_URL` and API-key settings. For Ollama, set the LLM provider to `ollama`, the LLM base URL to your Ollama service (for example `http://127.0.0.1:11434`), and the LLM model to an installed model tag.

For local embeddings and reranking, retain the default Cargo features and choose `HINDSIGHT_API_EMBEDDINGS_PROVIDER=local` and `HINDSIGHT_API_RERANKER_PROVIDER=local` in `.env` (the default models are `BAAI/bge-small-en-v1.5`, 384 dimensions, and `hindsight-ai/hs-rerank-1`). Install a compatible [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) shared library for your platform and, if needed, set `ORT_DYLIB_PATH` to its absolute path. The models download from Hugging Face on first initialization, or can be preloaded with their tokenizers for offline inference. Model choices must match the existing database's embedding space.

Install the native temporal query model once as the service user.

```sh
python3 scripts/fetch-text2date-model.py
```

You can also set `TEXT2DATE_WEIGHTS` to the absolute path of the verified safetensors file. The model runs locally after installation.

## Run locally without Docker

Run the Rust executables directly on your machine, using PostgreSQL 18 on the
same host. You can use either local or remote model providers with this setup.

### Prepare the host PostgreSQL database

If PostgreSQL 18 and pgvector are already installed and running, skip the
installation step. On macOS with Homebrew, for example, install and start them
with the following commands.

```sh
brew install postgresql@18 pgvector
brew services start postgresql@18
export PATH="$(brew --prefix postgresql@18)/bin:$PATH"
```

On Linux, install PostgreSQL 18 and the pgvector extension built for PostgreSQL
18 using your system's package manager, and start the PostgreSQL service.
Confirm the server is accepting connections on the host.

```sh
pg_isready -h 127.0.0.1 -p 5432
psql -d postgres -c 'SHOW server_version;'
```

For a fresh installation, connect as your PostgreSQL administrator with
`psql -d postgres` (on Linux, typically `sudo -u postgres psql -d postgres`).
Run the following SQL and psql commands to create a dedicated login and database.
Choose a password when prompted.

```sql
CREATE ROLE hindsight LOGIN;
\password hindsight
CREATE DATABASE hindsight OWNER hindsight;
\connect hindsight
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public;
CREATE EXTENSION IF NOT EXISTS btree_gin WITH SCHEMA public;
\quit
```

The application role owns its database. Preinstalling the extensions as the
administrator allows the application to run with an ordinary login.
Verify the application connection using the password you chose.

```sh
psql -h 127.0.0.1 -p 5432 -U hindsight -d hindsight -c 'SELECT current_database();'
```

If you're connecting to a database already used by Python Hindsight, follow the
[migration guide](#migrate-from-python-hindsight) before starting the Rust server.

### Configure and start the native service

From the repository root, build the [native release binaries](#build-from-source)
and copy `.env.example` to `.env` if you do not already have a configuration file.

```sh
cargo build --locked --release -p hindsight --bins
cp -n .env.example .env
```

Set the following host connection details in `.env`, replacing the password
placeholder with your chosen password. URL-encode any reserved characters in it.

```dotenv
HINDSIGHT_API_DATABASE_URL=postgresql://hindsight:your-password@127.0.0.1:5432/hindsight
HINDSIGHT_API_HOST=127.0.0.1
HINDSIGHT_API_PORT=8888
```

Add the model settings from [Configure the server](#configure-the-server). For a
fully local model setup, run Ollama on the host and select an installed chat model,
then enable the local embeddings and reranker with a compatible ONNX Runtime as
described there. With remote embeddings and reranking, the simpler
`--no-default-features` release build can omit the local-model runtime.

Install the verified temporal query model as the user who will run Hindsight.

```sh
python3 scripts/fetch-text2date-model.py
```

Apply the Rust database migrations, then start the service from the directory containing `.env`.

```sh
target/release/hindsight-admin run-db-migration --schema public
target/release/hindsight-api
```

Startup also runs configured migrations by default. The embedded worker processes consolidation, page refreshes, queued retain, webhooks, multi-document operations, and other background tasks.

For separate service and worker processes, run these commands in different terminals with the same database and model configuration.

```sh
HINDSIGHT_API_WORKER_ENABLED=false target/release/hindsight-api
```

```sh
target/release/hindsight-worker --worker-id worker-1 --http-host 127.0.0.1 --http-port 8889
```

Worker health and metrics are available on the configured worker port. Multiple workers can share the same database and claim tasks independently. See [worker operations](docs/10-worker-operations.md) for shutdown, retries, and maintenance.

### Check and use the API

```sh
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/health/ready
curl -fsS http://127.0.0.1:8888/version

curl -fsS http://127.0.0.1:8888/v1/default/banks/demo/memories \
  -H 'Content-Type: application/json' \
  -d '{"items":[{"content":"The demo project uses PostgreSQL 18."}],"async":false}'

curl -fsS http://127.0.0.1:8888/v1/default/banks/demo/memories/recall \
  -H 'Content-Type: application/json' \
  -d '{"query":"Which database does the demo project use?"}'
```

The API exposes `/openapi.json`, `/metrics`, and the reference `/v1/default/...` routes. Compatible Hindsight SDKs and the client CLI use the same API URL. MCP clients can connect over streamable HTTP at `http://127.0.0.1:8888/mcp/`, at `/mcp/demo/` for a single bank, or at `/mcp/kb/<bank_id>/` for a knowledge bank. For direct stdio access use `target/release/hindsight-mcp-local --bank-id demo` with the service configuration.

The default tenant extension allows unauthenticated access. For deployments reachable from other hosts, configure the built-in `api-key` or `static-keys` tenant extension, restrict network access, and terminate TLS at a reverse proxy. With the following single-tenant configuration, clients send `Authorization: Bearer <key>`.

```dotenv
HINDSIGHT_API_TENANT_EXTENSION=api-key
HINDSIGHT_API_TENANT_API_KEY=replace-with-a-secret
```

See [authentication and tenancy](docs/13-auth-tenancy-extensions.md). Check `/version` for enabled capabilities. Sessions are opt-in (`HINDSIGHT_API_ENABLE_SESSIONS=true`), and knowledge banks use `HINDSIGHT_API_ENABLE_KB`. Text knowledge banks can reuse the memory embedder, while multimodal knowledge ingestion currently needs a supported remote provider. See [sessions and knowledge banks](docs/15-sessions-knowledge-banks.md).

### Web control plane (optional)

Build the pinned Next.js application and its TypeScript client.

```sh
make ui
HINDSIGHT_CP_DATAPLANE_API_URL=http://127.0.0.1:8888 \
  HOSTNAME=localhost PORT=9999 \
  node hindsight/hindsight-control-plane/standalone/server.js
```

Open `http://localhost:9999`. If the data-plane API uses API-key authentication, set `HINDSIGHT_CP_DATAPLANE_API_KEY` in the control plane's environment. `make` builds both the Rust executables and UI.

## Migrate from Python Hindsight

For a single-tenant Docker container with its embedded database, `make agent ui` followed by `scripts/migrate-docker-hindsight.py` does all of this on a local PostgreSQL 18; `--rehearse` leaves the container running. For other deployments, follow the steps below.

The Rust server adopts the existing PostgreSQL schema in place. Existing bank IDs, documents, memories, observations, embeddings, model pages, and operation records can stay in the database. A migration should use a separate test copy first, with the same reference-compatible configuration.

1. **Prepare the source.** The target requires PostgreSQL 18 with pgvector. If your source uses an older PostgreSQL release, plan a supported database upgrade or transfer from a backup before Rust adoption. Record the existing tenant schemas, authentication, provider and embedding configuration, and file-storage location. Review [Doc 19](docs/19-deviations.md) for unsupported providers, advanced routing, custom Python extensions, and other compatibility differences.
2. **Pause service traffic and stop Python API and workers.** Allow active jobs to complete and take a pre-migration backup before upgrading PostgreSQL or applying schema migrations. Save external file/attachment objects alongside the database backup when cloud storage is configured.

   ```sh
   # Set this to the source database's direct connection URL.
   export SOURCE_DATABASE_URL='postgresql://user:password@localhost:5432/hindsight'
   pg_dump --format=custom --file=hindsight-before-rust.dump "$SOURCE_DATABASE_URL"
   psql "$SOURCE_DATABASE_URL" -X -c 'SELECT version_num FROM public.alembic_version;'
   ```

   Preserve the original configuration, credentials and PostgreSQL roles needed to restore the database. Rehearse the following upgrade and migration steps on a restored copy using the target PostgreSQL 18 instance.
3. **Align the Python schema.** The supported Alembic head is `d8f3b1a6c2e9`. For an older revision, use Python Hindsight at the pinned reference revision to apply its migrations first. From this checkout, if a matching Python environment is needed, create a temporary reference environment.

   ```sh
   export UV_PROJECT_ENVIRONMENT="$(mktemp -d "${TMPDIR:-/tmp}/hindsight-python-migration.XXXXXX")"
   uv sync --project hindsight --frozen --package hindsight-api-slim \
     --no-default-groups --no-dev --python "$(cat hindsight/.python-version)"
   # Use the direct connection URL of the restored test database.
   export MIGRATION_DATABASE_URL='postgresql://user:password@localhost:5432/hindsight_migration_test'
   HINDSIGHT_API_DATABASE_URL="$MIGRATION_DATABASE_URL" \
     HINDSIGHT_API_MIGRATION_DATABASE_URL="$MIGRATION_DATABASE_URL" \
     "$UV_PROJECT_ENVIRONMENT/bin/hindsight-admin" run-db-migration
   ```

   Verify the Alembic head in every active tenant schema, using `psql "$MIGRATION_DATABASE_URL" -X -c 'SELECT version_num FROM public.alembic_version;'` for the public schema. An unrecognized revision is rejected by the Rust migrator. See [storage migration details](docs/02-storage.md#4-migrations).
4. **Configure and adopt the database.** Point the Rust `.env` at the upgraded database copy. Preserve the embedding provider, model, dimension, and query/document prefixes, and the existing file-storage backend and tenant mapping. Use `HINDSIGHT_API_MIGRATION_DATABASE_URL` for direct migration access if your application connections use a pooler. Run the Rust admin migrator against the test copy first.

   ```sh
   target/release/hindsight-admin run-db-migration --schema public
   # For additional tenant schemas, repeat with their schema names.
   ```

   A migration with no `--schema` discovers migrated worker schemas and includes the configured database schema. The baseline adoption records migration `0001` in the SQLx ledger and preserves the Python Alembic revision. Additive migrations `0002` through `0009` install internal revision/citation fields, triggers, indexes, bulk-delete progress state and durable cloud cleanup. Existing populated embedding columns are checked against the active model at startup.
5. **Verify and cut over.** Start Rust on the migrated test copy, check `/health/ready`, `/version`, existing bank and document data, recall/reflect, and a representative retain followed by worker processing. Check pending operations using `hindsight-admin worker-status --schema public`. Once the test copy passes, apply the same procedure to the stopped production database, start the Rust API/worker, and switch the client endpoint. Retain the pre-migration backup for rollback. Restoring the database and blob snapshot to the pre-migration Python deployment is the rollback boundary across the additive Rust migrations.

### Backup, transfer, and model changes

The native admin supports schema backups in the version-2 binary COPY ZIP format, with Python↔Rust archive interoperability tested in [Doc 16](docs/16-observability-admin.md). Portable bank archives support migration into independently configured databases. The following native commands are available.

```sh
target/release/hindsight-admin backup --schema public hindsight-backup.zip
target/release/hindsight-admin restore --schema public hindsight-backup.zip
target/release/hindsight-admin export-bank --schema public --bank demo --output demo.zip
target/release/hindsight-admin import-bank --schema public --archive demo.zip --target-bank demo-copy
target/release/hindsight-admin repair-bank --bank demo --dry-run
```

`restore` replaces the selected schema's data after confirmation. Store external object data separately. Bank export/import can optionally include history (`--include-history`) and has resource limits documented in [Doc 14](docs/14-documents-files-transfer.md) and D-106. For a deliberate embedding-model change, use `hindsight-admin reembed` to rebuild the vector space under the configured new model with the resumable rollout procedure in [Doc 16](docs/16-observability-admin.md) and D-111. Run `hindsight-admin --help` for the full administrative command surface.

## Implemented capabilities and compatibility

| Area | Capabilities |
|---|---|
| Memory | Retain, hybrid recall, reflect, consolidation, entities, relationships, tags and scopes, documents, memory curation, attachments |
| Knowledge | Mental models, pages, directives, live sessions, text and supported multimodal knowledge banks |
| Interfaces | HTTP API, single- and multi-bank MCP, stdio, existing client SDKs, and pinned web control plane |
| Operations | Embedded or standalone worker, durable jobs, webhooks, authentication and tenancy, audit, LLM request traces, runtime metrics, OpenTelemetry, transfer and administration |

The reference compatibility suite covers **502 enabled upstream blackbox cases**, all passing in the recorded final run. Its 553-case inventory also accounts for 49 explicit deviation exclusions and two separately runnable real CPU ONNX cases, both verified locally. The recorded release checks passed 326 default-feature tests, 326 all-feature tests, 241 live PostgreSQL contract tests, 144 matched OpenAPI operations, and **77.97% combined ordinary/live line coverage**. See [Doc 17](docs/17-testing.md) for the exact gates and evidence.

The deviation register documents the scope of compatibility, including PostgreSQL-only storage, compiled Rust extension hooks, supported model providers and the remaining decision-orchestrated Reflect and detailed recall-trace differences. Review it before migrating configurations that depend on these surfaces.

## Development and verification

| Command | Purpose |
|---|---|
| `make agent` / `make ui` / `make` | Build the native executables, web UI, or both |
| `make test-agent` | Default-feature and all-feature Rust tests |
| `make test-ui` / `make test` | Control-plane tests / both Rust and UI tests |
| `make test-live` | Live PostgreSQL tests with `HINDSIGHT_STORAGE_TEST_URL` and required model/media assets |
| `make coverage` / `make coverage-live` | Ordinary / combined ordinary and live coverage (HTML at `target/llvm-cov/html/index.html`) |
| `make systest` | Build release binaries and run the pinned Python suite with `HINDSIGHT_SYSTEST_DATABASE_URL` |
| `python3 scripts/check_deviations.py` | Validate the deviation register and citations |
| `cargo run --locked --bin hindsight-admin -- config-docs` | Regenerate configuration reference and `.env.example` |

Run integration tests against disposable PostgreSQL 18 databases. For coverage, install `cargo-llvm-cov` and the Rust toolchain's `llvm-tools-preview` component. Use rustup's Cargo proxy, for example `make coverage CARGO="rustup run 1.100.1 cargo"`. CI checks format, Clippy, tests, golden fixtures, dependency policy, Python-schema adoption, generated configuration, OpenAPI parity, and the pinned acceptance suite. The manual [architecture benchmark workflow](.github/workflows/architecture-benchmark.yml) reproduces the larger-scale benchmarks.

## Repository layout

| Path | Purpose |
|---|---|
| `crates/hs-core` | Configuration, types, token accounting, telemetry |
| `crates/hs-models` | LLM, embedding, reranking, and decision providers |
| `crates/hs-store` | PostgreSQL repositories, migrations and indexes |
| `crates/hs-engine` | Memory pipelines, sessions, knowledge, files and workers |
| `crates/hs-api` / `crates/hindsight` | HTTP/MCP transports and executable entry points |
| `docs/` | [Specs](docs/00-overview.md), [verification](docs/17-testing.md), [benchmarks](docs/18-architecture-review.md), and [deviations](docs/19-deviations.md) |
| `hindsight/` | Pinned Python reference, control plane, SDKs, and acceptance tests |
| `prompts/` / `migrations/` | Reference-derived prompts and native SQL migrations |
| `scripts/` / `tests/` | Benchmark, golden, validation, and reference-suite harnesses |

Read [`AGENTS.md`](AGENTS.md) before contributing. Behavioral differences from the pinned Python reference belong in [the deviation register](docs/19-deviations.md) in the same change.

## License

[MIT](LICENSE). The reference implementation in `hindsight/` has its own license.
