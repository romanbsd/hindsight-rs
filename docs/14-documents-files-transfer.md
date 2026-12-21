# 14 — Documents, memory curation, files & attachments, transfer (`hs-engine::{documents,files,transfer}`)

Phase: documents & curation W2–W3 (P0/P1), files & attachments W4 (P1), transfer &
templates W5 (P2). Up to three agents, one per section.

Python references: `engine/memory_engine.py` (document methods ~L10650–11500:
`get_document`, `delete_document`, `preview_delete_documents`,
`submit_delete_documents_async`; curation: search `invalidate_memory`, `restore_memory`,
`update_memory`), `engine/memories/pg/writes.py` (`apply_edit`, `restore_memory`),
`engine/document_history.py`, `engine/parsers/*`, `engine/storage/*`,
`engine/transfer/{export,importer,schema,stream_archive}.py`, `engine/bank_templates.py`,
`engine/retain/` attachment handling (search `attachment`), `api/content_disposition.py`.

## 1. Documents

- List (filters: tags, q substring, created window; pagination `limit/offset` as Python),
  get (with `original_text`, `retain_params`, counts), chunks list, single chunk.
- Delete one: delete units (cascade links/unit_entities), chunks, document; invalidate
  observations whose sources vanish (doc 08 §5); queue graph/entity maintenance; drop
  orphan entities via `entity_maintenance_queue`.
- Bulk delete by selector (ids / tags / date range): `preview` (dry-run counts) and async
  `delete_documents` op (doc 10). Authorization check before reading
  (`_authorize_bulk_document_delete`).
- Update document (tags/metadata/context) → `_delta_metadata_only` path (doc 05 §6.1).
- Reprocess (doc 05 §6.2). Document history events (`document_history.py`): retain,
  append, reprocess, metadata change — P1.

## 2. Memory curation

All writes in this doc (deletes, bulk deletes, curation, imports) commit through
`PgStore::with_bank_commit` (doc 02 §5), same as retain and consolidation.

- `PATCH /memories/{id}` edit text/tags/dates: archive old row into
  `invalidated_memory_units`, recompute embedding + `search_vector` (`apply_edit`), reset
  `consolidated_at`, audit.
- `invalidate` (soft remove, archived) and `restore` (`restore_memory`: move back,
  recompute `search_vector`, re-link).
- `GET /memories/{id}/history`.
- Validator hook `validate_memory_update` (doc 13).

## 3. Files → retain (P1, D-037)

`POST /files/retain` (multipart: files + JSON request): store bytes, enqueue
`file_convert_retain` op per file (batch limits: ≤10 files, ≤100 MB). Worker: load bytes →
parser chain → markdown → retain (doc 05) with `document_id` = file id → delete bytes if
`file_delete_after_retain` (default true).

Parsers (`HINDSIGHT_API_FILE_PARSER`, comma-separated fallback chain, client may request
from `file_parser_allowlist`):

| Python | Rust |
|---|---|
| `markitdown` (default; PDF, DOCX, PPTX, XLSX, HTML, images with optional LLM OCR) | `lopdf` 0.48, `zip` 9.9 with `roxmltree` for DOCX/PPTX, `calamine` 0.40 and `mdream` with the `vlm` LLM slot for enabled image OCR. The attempted Kreuzberg release did not compile with its resolved ZIP and HTML dependencies (D-105). |
| `iris`, `llama_parse` (HTTP APIs) | `reqwest` clients, same request shape |

File storage (`HINDSIGHT_API_FILE_STORAGE_TYPE`): `native` (default, `file_storage` BYTEA
table) — in-house; `s3`/`gcs`/`azure` — `object_store` crate (Python uses `obstore`, the
same Rust library under the hood). `GET /files/{id}` download with safe
`Content-Disposition` (`content_disposition.py`) and `X-Content-Type-Options: nosniff`.

## 4. Inline attachments (P1)

Retain content blocks `{type: image|file, source: {type: base64, media_type, data}}`:
stored in `attachments` (via file storage), replaced in text by placeholders
(`⟦hs-att:<12 hex>⟧`), kept with their prose by the chunker (doc 05 §3), passed to a
vision-capable retain LLM (≤ `retain_max_attachments_per_chunk` 8 per chunk); facts cite
them via `from_attachments`. Non-vision retain LLM + images → 400 (Python
`VisionNotSupportedError`). Recall returns `attachments` on results and
`GET /banks/{id}/attachments/{aid}` serves bytes.

## 5. Transfer (P2)

- Document transfer: export selected documents with facts, entities, links, chunks to a
  streaming ZIP (maintained `zip` crate in streaming mode with data descriptors, bounded output, D-106). Manifest + per-document JSON payloads per
  `transfer/schema.py` (versioned; Rust must read and write the same format).
- Import replays the deterministic part of retain without the fact extraction LLM.
  Reference v1 archives omit embeddings, so import re-embeds facts with the
  target provider, re-resolves entities, and recreates links (D-106).
- Bank export/import/clone (`export_bank`, `import_bank`, `clone_bank` ops), bank templates
  (`bank_templates.py`: JSON schema served at `/bank-template-schema`, import/export of
  config + mental models + directives).
- Import gated by `validate_import` (doc 13).

## 6. Tests

- Delete cascades: units, links, chunks, orphan entities, observation invalidation.
- Curation round trip edit → restore leaves the unit identical (text, vector, search_vector).
- Parser golden outputs for a small fixture set (PDF, DOCX, HTML) — compare loosely
  (normalised whitespace) to markitdown output; exact parity not required.
- Transfer: archive written by Python imports into Rust and vice versa (P2 gate).


## 7. Native implementation

The Doc 14 memory curation and document mutation paths share the existing
PostgreSQL tenant schema and bank commit lock. A correction prepares embeddings
and entity resolution outside the lock, then verifies the live or archived
snapshot before committing. Curation also maintains temporal and causal links,
requeues semantic repair and removes stale observations. `state=invalidated`
moves the current row into the cold archive. `state=valid` restores a retired
fact and re-embeds it, retaining the surviving entity identities and causal
edges. Identity lookup prefers the live fact, while invalidated-list browsing includes
the archived version of a corrected fact.
The validator is invoked before reading and writing the affected memory (D-104).

Document PATCH changes only requested fields and preserves unrelated memory tags,
including entity-label tags. Scope changes are compared as concrete resolved
scope sets, invalidating dependent observations only when needed. Selector-based
bulk deletion rejects empty and scoped requests, supports dry-run counts, and
runs in bounded bank transactions with claim validation and durable progress metadata.
Migration 0008 freezes the worker's initial selection and records distinct
observation and source evidence in the same transaction as each deletion batch
(D-104). Retries continue remaining targets with the prior committed counts.
Completed operations retain a small finalized receipt until operation deletion;
the evidence is released when the run completes. Failed and cancelled runs
retain their resumable state while the operation exists.
Document history reads the operation's `document_events` entries, with counts
and bounded observation-ID samples. Queued retain parts and committed
consolidation changes append history in their write transactions. Manual curation
and retagging record changes on the consolidation operation that will rebuild
observations when automatic consolidation is enabled, as in Python (D-104).

Doc 14 also enables the three previously staged memory/document curation MCP
operations and registers the file, attachment, document-transfer, bank-transfer
and template endpoints in the shared OpenAPI contract.


### File parser and attachment contract (D-105)

The file parser chain uses Lopdf for PDF text, bounded ZIP/XML parsing for DOCX
and PPTX, Calamine for XLS/XLSX/XLSB/XLSM/ODS and mdream for HTML. It also
supports the Iris and LlamaParse HTTP parsers. The fallback replaces the
attempted Kreuzberg 4.10.4 release after compilation errors in its ZIP and HTML
converter integration. An initial OfficeMD/pdf-extract alternative was also
replaced after the dependency audit identified vulnerable transitive parsers.
Layout and Markdown formatting can differ from MarkItDown. Legacy binary DOC/PPT, audio transcription, and arbitrary additional
MarkItDown formats and encodings remain unsupported. OCR uses the configured
VLM provider and verbatim reference OCR prompt instead of independent OCR API
key, base URL, model and header overrides.

The reference attachment marker is `⟦hs-att:<12 hex>⟧`. Inline content and the dry
run share the decoder and vision message building, preserve attachment
occurrences for citations, and reject non-vision configurations before writing
stored media. Vision rejection uses 400 as specified here (the reference HTTP
handler uses 422). The dry run does not persist files, documents or facts.
File IDs and storage keys are tenant/bank-scoped, upload batches default to ten
files and 100 MiB, and oversize input or parser output fails explicitly.
Additional bounds include a 512 MiB cloud object read, five minutes per parser,
64 MiB remote JSON, 32 MiB extracted Markdown, 256 MiB expanded Office ZIPs and
10,000 ZIP entries, 16 MiB XML parts with depth 256 and 500,000 nodes, 32 MiB
PDF streams and 10,000 pages, HTML depth 512 and 32 MiB per HTML node,
1024-byte filenames, and 1 MiB multipart metadata. Non-string per-file metadata
values are encoded as JSON strings for the native retain metadata map.
The converted Markdown and parser choice are checkpointed with the worker
claim before retain. The private, bounded native checkpoint survives a retry
even when the source conversion has already completed. It is removed in the
same transaction as final document file metadata, and on terminal operation
deletion, retention pruning or bank deletion. Parser choice can be visible on
the operation before retain completes. Cloud
provider credentials and real S3/GCS/Azure round trips require provider-specific
integration fixtures. Native storage, file worker lifecycle and image/VLM paths
are exercised with isolated PostgreSQL and a loopback completion provider.
The generated PDF, DOCX and HTML fixtures use normalized Markdown golden
values verified against MarkItDown 0.1.5b1 from the pinned Python lockfile.


The dependency policy retains the maintained Apache `object_store` 0.14.3
backend required by the cloud storage contract. Its mandatory `chrono` 0.4
transitive dependency has RustSec informational unmaintained advisory
RUSTSEC-2026-0543 and no patched version. The exception is limited to that
specific advisory and should be removed when `object_store` migrates. The
vulnerable parser versions found during the initial audit were replaced. [object_store dependencies](https://docs.rs/crate/object_store/0.14.3),
[RustSec advisory](https://rustsec.org/advisories/RUSTSEC-2026-0543.html).


### Archive and template contract (D-106)

Version 1 archives use the pinned Python manifest, document payloads and
bank-template JSON schema. The ZIP encoder uses data descriptors and bounded
output, with a 128 MiB compressed and expanded archive limit and a 250,000-row
limit. The final compressed archive is buffered at the file storage boundary.
Bank clone counts compressed bytes using the same stream encoder without
materializing the ZIP.
Embedding input is also bounded to 128 MiB. Import validates paths, row
references and attachment digests before staging, then remaps identities,
re-embeds with the target provider, and commits graph and bank data using
the existing bank transaction. Existing native chunk identifiers are
preserved. Whole-bank restore and clone use a fenced target transaction.
Cloud attachments are staged under unique keys with cleanup on failed replay.
Template import preauthorizes each selected resource before using the native
configuration, mental-model and directive APIs.

The Python-produced v1 fixture is imported through the native HTTP and worker
paths. The Rust-written streaming archive is parsed by the pinned Python transfer
schema, including ZIP integrity verification, then replayed with the unmodified
Python importer and reference migrations against an isolated PostgreSQL 18
database. A deterministic 384-dimensional embedding provider avoids external
model calls. The replay asserts one document, two facts, one derived observation
with both sources, three embedded units, and one causal edge.

To repeat the reverse import test, install the reference package into an
isolated Python environment and use a disposable, local PostgreSQL 18 instance:

```sh
uv venv --python 3.12 /tmp/hindsight-reference-interop
uv pip install --python /tmp/hindsight-reference-interop/bin/python -e hindsight/hindsight-api-slim
HINDSIGHT_TRANSFER_REFERENCE_PYTHON=/tmp/hindsight-reference-interop/bin/python \
HINDSIGHT_STORAGE_TEST_URL="postgresql://localhost:55475/postgres?sslmode=disable" \
  cargo test -p hs-engine --lib transfer::archive::tests::python_reference_replays_rust_streaming_zip -- --ignored --exact
```


## 8. Verification

Rust 1.100.1 and PostgreSQL 18.7 were used. The standard workspace and
all-feature test runs each passed 280 selected tests. The instrumented isolated
PostgreSQL regression suite exercised 169 live scenarios across its full run
and the repaired worker-retention fixture. The optional reference importer test
also passed. The retained archive browsing behavior and newly enabled MCP tools
are checked by the existing HTTP/MCP lifecycle tests. The worker-retention
fixture verifies automatic archive byte cleanup and recovery of an unknown task.

The minimal feature check, warning-denied Clippy across all targets and features,
warning-denied rustdoc, rustfmt, generated configuration documentation check,
and cargo-deny advisory, ban, license and source checks passed. The full
instrumented unit run and live integration runs produced the current coverage
report. LLVM line coverage across production files is 75.68%; the 50 touched
source files with separately instrumented lines have 19,228/24,095 covered lines
(79.80%). The following figures are whole-file line coverage, which includes
pre-existing code within modified files.

| Source under `crates/` | Line coverage |
|---|---:|
| `hs-api/src/banks.rs` | 83.77% |
| `hs-api/src/contract.rs` | 91.30% |
| `hs-api/src/files.rs` | 83.73% |
| `hs-api/src/http.rs` | 84.76% |
| `hs-api/src/mcp/catalog.rs` | 86.99% |
| `hs-api/src/mcp/catalog_bench.rs` | 8.07% |
| `hs-api/src/mcp/dispatch.rs` | 89.29% |
| `hs-api/src/memory.rs` | 89.12% |
| `hs-api/src/memory/documents.rs` | 87.60% |
| `hs-api/src/transfer.rs` | 81.97% |
| `hs-engine/src/consolidation/batch.rs` | 70.51% |
| `hs-engine/src/documents.rs` | 82.17% |
| `hs-engine/src/engine.rs` | 69.81% |
| `hs-engine/src/ext/validator.rs` | 69.08% |
| `hs-engine/src/files.rs` | 69.42% |
| `hs-engine/src/files/parsers.rs` | 55.51% |
| `hs-engine/src/files/parsers/office.rs` | 71.20% |
| `hs-engine/src/lib.rs` | 100.00% |
| `hs-engine/src/recall/response.rs` | 97.20% |
| `hs-engine/src/retain.rs` | 94.51% |
| `hs-engine/src/retain/attachments.rs` | 78.86% |
| `hs-engine/src/retain/curation.rs` | 86.44% |
| `hs-engine/src/retain/dry_run.rs` | 92.47% |
| `hs-engine/src/retain/entities.rs` | 97.45% |
| `hs-engine/src/retain/extract.rs` | 57.31% |
| `hs-engine/src/retain/normalize.rs` | 95.45% |
| `hs-engine/src/retain/transfer_bridge.rs` | 95.33% |
| `hs-engine/src/retain/types.rs` | 88.16% |
| `hs-engine/src/transfer.rs` | 84.16% |
| `hs-engine/src/transfer/archive.rs` | 70.25% |
| `hs-engine/src/transfer/replay.rs` | 70.16% |
| `hs-engine/src/transfer/templates.rs` | 80.28% |
| `hs-engine/src/worker.rs` | 85.04% |
| `hs-engine/src/worker/maintenance.rs` | 90.39% |
| `hs-engine/src/worker/operations.rs` | 98.10% |
| `hs-store/src/banks.rs` | 89.74% |
| `hs-store/src/curation.rs` | 88.73% |
| `hs-store/src/document_history.rs` | 96.24% |
| `hs-store/src/document_mutations.rs` | 85.08% |
| `hs-store/src/documents.rs` | 90.16% |
| `hs-store/src/files.rs` | 80.56% |
| `hs-store/src/graph_maintenance.rs` | 96.69% |
| `hs-store/src/http_reads.rs` | 85.14% |
| `hs-store/src/lib.rs` | 100.00% |
| `hs-store/src/observability.rs` | 63.28% |
| `hs-store/src/operations.rs` | 68.95% |
| `hs-store/src/retain.rs` | 78.14% |
| `hs-store/src/transfer.rs` | 90.78% |
| `hs-store/src/transfer/restore.rs` | 52.49% |
| `hs-store/src/units.rs` | 79.00% |

The module declarations in `hs-api/src/lib.rs` and generated configuration field
definitions in `hs-core/src/config/fields.rs` do not have separate instrumented
lines. The catalog benchmark file contains opt-in performance tests; its changed
tool count is also covered by the live catalog contract test.

The remaining gaps include real S3/GCS/Azure object I/O, Iris/LlamaParse and VLM
OCR (provider-specific fixtures are unavailable), uncommon malformed and
oversized document/archive inputs, whole-bank archive sections beyond the
fixture, storage failures during transaction commits, and injected claim races
in the curation and import paths. They require additional provider integration
or fault-injection fixtures. The optional pinned neural temporal recall test was
excluded because its model weights are unavailable. An existing mental model
refresh test failed once under the combined build/test load and passed both the
subsequent instrumented suite and the isolated rerun.

## 9. Optimization pass

Multipart file and transfer ingestion share bounded field reads and validation.
Attachment staging batches native blob and metadata writes, rejects scoped-key
collisions, and reuses byte buffers across transport and storage. Retain caches
only stored attachments referenced by multiple planned chunks. The cache is
charged against the retain memory budget and capped at 32 MiB. Retry messages
share their immutable inputs. The remote parser client is reused by the engine.

Curation and replay use the same checked embedding path. Retain and document
history use the actual IDs returned by observation invalidation. Curation
rechecks the fact version, visibility, scope and entity identity under the bank
lock before applying a prepared edit. Native file cleanup is part of document,
operation and bank deletion transactions. Cloud deletion receives the keys
selected by the committed mutation. Operation retention also retires native
archive bytes and private conversion checkpoints.

Transfer replay consumes document payloads and remapping state rather than
cloning them. It resolves dependent page order up front, writes observations
with the existing batch lifecycle, and restores compatible carried row groups
using typed PostgreSQL recordsets. Export reads only observations and edges
relevant to the selected documents. Import preflights skipped documents before
embedding and revalidates the decision under the bank lock. Re-embedding spans
documents within the existing bounded input limits. The ZIP writer enforces the
output bound during compression, and clone uses an equivalent counting sink.

Document history filters the operation JSONB using containment and the existing
GIN index. Delete preview counts in one database snapshot, joining indexed fact
document and legacy chunk references. It uses the source-array overlap index
for small selections and a set join for large selections. Progress tracks
remaining co-sources incrementally, so reading the tally is constant-time.

### Paired release benchmarks

Both implementations use the same fixtures and compare results before collecting
medians. PostgreSQL measurements use the isolated PostgreSQL 18 fixture. The
first SQL preview candidate, an array-overlap probe for every selection size,
was rejected after its broad-selection median rose from 148 ms to 611 ms. The
replacement uses indexed probes only for small selections and set joins for
large selections. No new database indexes or migrations were needed.

| Candidate and workload | Previous median | Revised median | Speedup |
| --- | ---: | ---: | ---: |
| Import 1,000 observations | 5,908.60 ms | 219.60 ms | 26.9× |
| Restore 1,000 carried directive rows | 875.56 ms | 118.18 ms | 7.4× |
| Embed 512 documents, half skipped (preflight + batch) | 2,419.96 ms | 20.32 ms | 119.1× |
| Export 100 selected facts from a bank of 20,000 facts | 53.14 ms | 24.21 ms | 2.2× |
| History, 100 matches in 100,000 operations | 17.35 ms | 2.44 ms | 7.1× |
| Delete preview, 2,000 documents / 16,000 facts | 127.22 ms | 19.75 ms | 6.4× |
| Delete preview, metadata-restricted | 43.03 ms | 9.25 ms | 4.6× |
| Delete preview, one explicit document | 3.71 ms | 0.71 ms | 5.3× |
| Delete preview, 50 explicit documents | 5.42 ms | 2.04 ms | 2.7× |
| Delete tally, 500 updates / 50,000 source IDs | 189.18 ms | 12.50 ms | 15.1× |
| Native attachment writes, 8 × 256 KiB over four parts | 43.99 ms | 16.87 ms | 2.6× |
| Failed retain followed by retry with 40 ms OCR provider | 224.09 ms | 164.96 ms | 1.4× |
| Write 6,288,189 compressed ZIP bytes | 294.48 ms | 210.71 ms | 1.4× |
| Clone, same ZIP size | 306.32 ms | 206.09 ms | 1.5× |

The embedding fixture uses a deterministic zero-work provider. Batching alone
reduces 512 provider calls to eight and takes 6.05 ms. Preflight takes
20.32 ms with four calls and half the embedding inputs, including the actual
PostgreSQL read. The extra local latency breaks even at roughly 3.6 ms per
avoided serial batch in this fixture. The under-lock recheck protects against
a document disappearing after preflight. Skip-policy imports with no matching target documents perform one
additional preflight read, whose isolated latency was not measured.

The native attachment fixture reduces bound blob data from 8 MiB to 2 MiB.
Its timing excludes transaction setup and commit.
The conversion retry fixture reduces OCR calls from two to one, with equivalent
retained content. Its baseline simulates the old missing checkpoint after the
first interrupted retain, excluding the synthetic reset time. The release
measurements for attachment and transfer were paired under concurrent build
load, so those absolute times include host contention. History, preview and
progress measurements were repeated on the idle test fixture.


### Optimization verification

The pinned Rust 1.100.1 toolchain passed 284 tests in each default and
all-feature workspace run. The ordinary and instrumented PostgreSQL 18.7
suites covered 176 unique scenarios each. The
initial concurrent runs encountered mental-model refresh failures because the
refresh cutoff accounts for other open database transactions. Both complete
Reflect targets subsequently passed all 33 scenarios when run serially. The
selected-export regression also verifies the production projection against the
unfiltered archive and excludes cross-document observations. The pinned Python
importer replayed the updated archive successfully, with the same graph/source
assertions as §7. All paired release benchmarks and the instrumented document
and selective-export parity benchmarks passed.

Formatting, Clippy with warnings denied, the no-default-feature workspace
check, rustdoc with warnings denied, the configuration documentation check and
the offline dependency policy audit passed. The macOS linker emitted its
existing compact-unwind size diagnostic while building large debug test
binaries. The optional temporal model weights and external cloud and remote
parser provider fixtures remain unavailable.

The `make coverage` run, instrumented live suites, isolated Reflect rerun,
current library tests, reverse Python replay and focused parity runs yield
75.90% workspace production line coverage (54,460 of 71,752 lines). The 29
production files changed in this optimization pass have 78.83% line coverage (11,962 of 15,175 lines).
These are whole-file measurements, including previously existing logic.

| Source under `crates/` | Line coverage |
| --- | ---: |
| `hs-api/src/files.rs` | 88.94% |
| `hs-api/src/transfer.rs` | 81.48% |
| `hs-engine/src/documents.rs` | 82.87% |
| `hs-engine/src/engine.rs` | 69.85% |
| `hs-engine/src/files.rs` | 70.63% |
| `hs-engine/src/files/parsers.rs` | 54.44% |
| `hs-engine/src/retain.rs` | 94.51% |
| `hs-engine/src/retain/attachments.rs` | 82.40% |
| `hs-engine/src/retain/curation.rs` | 86.24% |
| `hs-engine/src/retain/dry_run.rs` | 92.71% |
| `hs-engine/src/retain/extract.rs` | 57.47% |
| `hs-engine/src/retain/transfer_bridge.rs` | 95.30% |
| `hs-engine/src/transfer.rs` | 84.71% |
| `hs-engine/src/transfer/archive.rs` | 61.93% |
| `hs-engine/src/transfer/replay.rs` | 67.55% |
| `hs-models/src/embed.rs` | 81.48% |
| `hs-store/src/banks.rs` | 89.78% |
| `hs-store/src/curation.rs` | 89.50% |
| `hs-store/src/document_history.rs` | 95.87% |
| `hs-store/src/document_mutations.rs` | 88.96% |
| `hs-store/src/documents.rs` | 88.26% |
| `hs-store/src/files.rs` | 81.36% |
| `hs-store/src/lib.rs` | 100.00% |
| `hs-store/src/observability.rs` | 64.34% |
| `hs-store/src/operations.rs` | 70.80% |
| `hs-store/src/pool.rs` | 79.27% |
| `hs-store/src/retain.rs` | 78.14% |
| `hs-store/src/transfer.rs` | 91.84% |
| `hs-store/src/transfer/restore.rs` | 84.21% |

Remaining uncovered paths include actual cloud uploads/retirement and remote
parser requests (provider fixtures are unavailable), provider and storage
faults (malformed embedding vectors, missing or corrupted native blobs and
checkpoints, I/O failures and interrupted commits), oversized multipart inputs,
invalid transfer records, alternate carried bank sections and attachment-bearing
archives, and curation and transfer claim/version races beyond the tested skip
race and stale worker claim scenarios. Extreme-size embedding flush and batch
split paths need large fixtures. The opt-in release benchmark bodies are also
included in the source-file metrics, and their assertions passed in release
mode. Existing untouched error paths and optional model/provider features
account for further whole-file gaps. The merged HTML report is written to
`target/llvm-cov/html/index.html`.

## 10. Second optimization pass

Transfer inserts preserve archived document and mental-model creation times in
one statement. Normal document writes retain their database-generated creation
stamp, and existing model identities are preserved on transfer. Transfer fact
preparation moves text and entity names into the prepared retain fact, retaining
source IDs and other wire metadata until replay. Retain and transfer share the
same ordered entity text-signal construction.

Replay batches attachment references and native bytes, resolves archived and
maintenance-queue entity names in groups, and chooses document conflicts from a
single locked existence set. Native archive uploads commit with their task.
Skip-policy observations whose source documents were skipped defer embedding
until any necessary replan outside the bank lock (D-106). The transfer graph
uses retain's indexed date-precedence queries, excluding each committed seed
from its own neighbors. Entity candidates and contextual names are read across
bounded document batches, with the per-document clustering inputs preserved.

File worker retries reuse committed retain receipts and pending ANN recovery
without loading retained document text when the durable checkpoint permits it.
Queued retains move attachment batches with admitted documents instead of
repeatedly scanning queued operation identities. Transfer reads use bounded
native blob batches and four ordered cloud reads in flight. Chunk attachment
reads reuse the indexed matcher.
Memory attachments accept legacy full hashes in addition to short IDs and
reapply the trusted scope to the live or archived root (D-105).

Curation plans use explicit actions and borrowed edit fields, sharing input
augmentation with retain. Request extraction recognizes the native curation fields
(`tags`, `metadata`, `context`, `start_date`, and `end_date` on their respective
operations) alongside the pinned Python contract (D-104). Canonical metadata-only updates validate distinct
existing tag/scope combinations and apply a set-based update. Legacy scope
encodings still receive the normal per-fact normalization. Document mutation
paths share the affected-unit selection over direct and legacy chunk references. The durable bulk-delete
worker tracks its initial selection, cumulative counts and completed batches
in PostgreSQL. The operation's retry can continue remaining targets without
re-deleting an already processed identity, and distinct observation and
co-source counters survive worker loss. Consolidation enqueue and final receipt
share a claim-fenced commit. Migration 0008 owns the private state and cascades
it with the operation (D-104).

### Paired release measurements

| Item and fixture | Before | After |
| --- | ---: | ---: |
| 9. Reconstruct temporal links for 500 seeds / 30,000 facts | 1,716.06 ms | 42.81 ms |
| 10. Prepare 512 observations, half their sources skipped (mock provider) | 0.158 ms | 0.107 ms |
| 11. Check conflicts for 1,000 documents, half present, under advisory bank lock | 88.04 ms | 0.95 ms |
| 12. Resolve entities across 256 documents | 109.95 ms | 2.75 ms |
| 13. Patch metadata for 4,000 direct/legacy facts | 688.67 ms | 487.08 ms |
| 13. Repeat the same metadata patch | 86.90 ms | 73.64 ms |
| 14. Read 128 native attachment blobs (64 KiB each) | 263.68 ms | 7.89 ms |
| 14. Read 20 cloud objects (64 KiB, mock 8 ms GET delay) | 338.79 ms | 87.04 ms |
| 15. Locate attachments in chunks across 200 documents, 100 refs each | 189.52 ms | 24.54 ms |
| 15. Locate attachments in chunks across 80 documents, 100 refs each | 46.39 ms | 6.56 ms |
| 16. Durably delete 500 documents / 2,000 facts, five batches (quiet run) | 157.18 ms | 170.52 ms |
| 17. Prepare 12,000 transfer facts | 5.47 ms | 4.54 ms |

The temporal fixture asserts all 7,340 directed edges and weights. The
observation fixture halves provider calls (four to two) and embedding inputs
(512 to 256). The entity fixture includes exact, fuzzy, unmatched and contextual
mentions and compares the interned per-document plans. The fact ownership
fixture removes 26,823,738 bytes of duplicated raw text and name buffer
capacity; the measurements cover these retained string buffers and preparation
latency. All measurements use release builds and matching inputs and outputs.
Some paired measurements were made during concurrent compilation; the final
bulk-delete pair was repeated with the database and builds idle.

The same-snapshot correlated memory-detail and attachment projection was
rejected. On 100 requested IDs and 80 documents (100 references per document),
it matched the scoped and archived output of the existing two-query path but
increased median latency from 18.28 ms to 116.06 ms. The retained implementation
reuses the indexed chunk lookup and shared fact-reference matching while
preserving the set-based memory-detail reads.

Cloud measurements use the maintained object-store library's throttled local
backend. They preserve byte order and cover missing, wrong-length and
cancelled reads. Live provider credentials are unavailable.

The initial durable checkpoint added 21.0% latency (297.21 to 359.56 ms).
Combining evidence, target retirement, and progress reporting into one
statement reduced the number of database round trips. A paired run under
concurrent build load measured 621.11 to 462.38 ms. The idle-fixture rerun in
the table shows an 8.5% latency cost, with bank commits reduced from ten to six.
The durable variant is retained because it prevents lost counts and reselecting
processed identities after a worker retry.

### Optimization verification

Verification used Rust 1.100.1 and an isolated PostgreSQL 18.7 instance with
pgvector. The workspace suites run with default and all features, Clippy checks
all workspace targets with warnings denied, and rustdoc checks the public API
with warnings denied. The minimal-feature configuration, dependency advisory,
license, ban and source checks, configuration documentation, and formatting
checks also pass. The PostgreSQL suite exercises document curation, storage,
file and attachment retry, transfer, retain, and downstream recall and
consolidation. A separate replay against the pinned Python importer verifies
transferred facts, observations, source references and graph relationships.
The focused curation regression also verifies the native request fields and
repeated invalidation; the delete-progress regression verifies the frozen
selection, distinct cumulative evidence, empty run, consolidation deduplication,
and claim fencing.

The default and all-feature workspace test suites each pass 285 tests. The
full PostgreSQL integration run passes 182 tests across 18 targets, and the
final request-extraction change is also verified by 41 API tests across 11
targets. Eight transfer release tests and the pinned Python importer replay
pass. All eight focused benchmark/parity fixtures (nine tests) pass.

The coverage target was run with the Homebrew LLVM tools. Its broad automatic
report includes stale build objects, so the final report merges the unit,
PostgreSQL, Python replay and focused parity profiles against 40 current test
executables. It measures 76.75% workspace line coverage and 84.08% over the
22 Rust source files changed in this optimization pass.

| Changed source file (under `crates/`) | Line coverage |
| --- | ---: |
| `hs-api/src/contract.rs` | 91.43% |
| `hs-api/src/extract.rs` | 82.52% |
| `hs-api/src/memory.rs` | 89.08% |
| `hs-engine/src/documents.rs` | 93.26% |
| `hs-engine/src/files.rs` | 76.70% |
| `hs-engine/src/retain.rs` | 94.71% |
| `hs-engine/src/retain/curation.rs` | 89.19% |
| `hs-engine/src/retain/entities.rs` | 98.19% |
| `hs-engine/src/retain/normalize.rs` | 95.56% |
| `hs-engine/src/retain/transfer_bridge.rs` | 95.59% |
| `hs-engine/src/transfer.rs` | 86.98% |
| `hs-engine/src/transfer/replay.rs` | 76.51% |
| `hs-store/src/curation.rs` | 93.18% |
| `hs-store/src/document_mutations.rs` | 93.98% |
| `hs-store/src/documents.rs` | 88.65% |
| `hs-store/src/files.rs` | 86.03% |
| `hs-store/src/http_reads.rs` | 86.69% |
| `hs-store/src/lib.rs` | 100.00% |
| `hs-store/src/pages.rs` | 85.96% |
| `hs-store/src/recall/hydration.rs` | 50.12% |
| `hs-store/src/retain.rs` | 80.32% |
| `hs-store/src/transfer/restore.rs` | 86.06% |
| **Combined** | **84.08%** |

Whole-file coverage includes pre-existing paths. Remaining uncovered changes
include real cloud service and provider I/O, the legacy or body-dependent file
validator fallback, malformed storage/archive data and size-limit failures,
rare concurrent import replans, and oversized entity-resolution batches. The
cloud mock exercises bounded ordering and error propagation. The compatibility
curation store entry point delegates to the tested projection-write path. Some
legacy timestamp and archived attachment branches require additional fixture
variants. Live cloud credentials and a neural temporal recall provider were
unavailable; temporal graph parity uses deterministic vectors and exact edge
weights.

## 11. Third optimization pass

The historical bulk-delete tally, selection and separate-progress methods now
live with the paired benchmarks. Production uses the operation-scoped durable
checkpoint. Curation reads the necessary fields and entity identities together,
revalidates them in one locked read, and avoids the redundant archive and
observation selection when an edit immediately invalidates the corrected fact.
Bulk deletion discovers stale observations once and derives distinct checkpoint
evidence from that selection and the actual document deletion count (D-104).

Transfer consumes the archive into prepared facts with their lifecycle fields
and source identities. Compatible documents are processed in batches of up to
64 documents or 500 facts, with a preferred 8 MiB payload bound and exceptions
for individual larger documents. Replacement still processes the conflicting
document at its original position. The batch shares the existing validated fact
encoder, combines document and chunk writes, applies entity postings and counts
in groups, and inserts lifecycle timestamps and proof counts with the facts.
Transfer plans resolve target identities under the bank lock, where the fact
batch arguments are encoded. Webhook recipients, counts and delivery tasks are
batched, and imported model embeddings are deferred for existing identities.
The locked preflight rechecks skipped model identities and replans a missing
identity outside the transaction. Section paths, table names and serialized JSON
field lists share a descriptor; archived restore fields reuse the native archive
projection (D-106).

The document mutation planner computes tag deltas and entity-label keys once.
Canonical groups of shared tags and observation scopes receive a set-based
patch, with context and metadata supplied once per statement. Legacy scope
encodings and documents with more than 1,024 distinct groups use the row planner.
Both paths use the same authorization and scope-change calculation.

Native blob reads and writes share their bounded batch sizing. An attachment
read checks its committed size before returning data; missing objects retain the
existing absence semantics. Final document file metadata, private conversion
checkpoint retirement and optional native source deletion share the worker's
claim-fenced transaction. Unique cloud uploads and reference-checked cleanup
run with four requests in flight and drain started requests before failure
cleanup. The parser reuses clean output strings, Office table rendering writes
escaped content incrementally, XML depth checks use a linear traversal and ZIP
JSON entries are buffered before deserialization (D-105).

### Release measurements

All database measurements use PostgreSQL 18.7 with pgvector and Rust 1.100.1.
The isolated pairs alternate the original and revised paths with matching
fixtures and asserted output parity. End-to-end replay, curation and document
patch figures compare the same release fixtures before and after the changes.

| Item and workload | Before | After |
| --- | ---: | ---: |
| 8. Durable delete, 500 documents / 2,000 facts, quiet paired run | 150.74 ms | 136.85 ms |
| 9. Combined text edit and invalidation | 7.17 ms | 6.83 ms |
| 10. Insert 500 observations with original lifecycle values | 16.29 ms | 9.59 ms |
| 11. Replay 160 documents, 640 facts, 160 observations and 96 models | 903.70 ms | 651.72 ms |
| 12. Queue retain webhook event pairs for 200 documents / 400 deliveries | 44.67 ms | 5.19 ms |
| 12. Replay the 160-document fixture with webhook subscriptions | 1,122.90 ms | 681.97 ms |
| 13. Restore 200 mental models | 34.79 ms | 24.41 ms |
| 13. Replay the fixture with all documents and models already present | 33.93 ms | 8.09 ms |
| 14. Export typed fact projections for 2 documents / 16 facts | 1.65 ms | 1.21 ms |
| 14. Export typed fact projections for 160 documents / 1,280 facts | 32.87 ms | 19.03 ms |
| 14. Export typed fact projections for 1,600 documents / 12,800 facts | 223.96 ms | 145.34 ms |
| 15. Retag 4,000 direct and legacy-chunk facts | 200.93 ms | 195.62 ms |
| 15. Change context for the same 4,000 facts | 240.14 ms | 205.57 ms |
| 16. Upload 20 cloud objects of 64 KiB each, mock 8 ms request delay | 208.72 ms | 51.26 ms |
| 16. Delete the same 20 mock cloud objects | 209.70 ms | 51.76 ms |
| 17. Decode 4,000 ZIP JSON rows | 143.27 ms | 10.09 ms |
| 17. Parse and render a 10,000-row Office table | 9.28 ms | 6.96 ms |

The first durable-delete pair ran during compilation and measured 272.41 to
287.51 ms. The idle repeat in the table measured a 9.2% improvement, retaining
all frozen targets, distinct evidence and claim fencing. The retag latency
change is small; the canonical-group path also avoids repeatedly fetching and
encoding unchanged per-fact metadata and context.

A grouped entity aggregation was rejected for export. In the 160-document
end-to-end export fixture it increased the median from 8.15 to 66.94 ms.
The retained typed fact projection uses the original indexed entity probes.
The independent paired export fixture compares complete document payloads and
location maps with identical byte and row budget charges at all three selection
sizes. It preserves entity ordering, timestamp text and non-string metadata
normalization. The model fixture verifies existing identity preservation and
exact creation timestamps; skipped model embeddings are rechecked under the
bank lock. The cloud benchmark uses the maintained throttled local object-store
backend, with byte equality and idempotent deletion verified. Live cloud
credentials are unavailable.

### Verification and coverage

Formatting, all-target/all-feature Clippy, workspace tests with default and all
features (286 passed in each), minimal-feature compilation, warning-denied
rustdoc, dependency policy checks and configuration documentation checks passed.
Nine release benchmark tests passed, including the independent typed projection
and delete comparisons. The instrumented suite included 183 PostgreSQL 18 live
tests, one pinned Python reference importer replay and eight focused benchmark
and parity tests, all passing.

`make coverage` passed. The refreshed HTML report at
`target/llvm-cov/html/index.html` combines the unit and selected integration
profiles from the 38 current executables, excluding stale build artifacts.
Whole-workspace line coverage is 75.45%. The 24 production source files changed
in this pass have the following whole-file line coverage. Of the instrumented
lines introduced or modified in the pass, 1,464 of 1,626 are executed (90.04%).

| File | Line coverage |
| --- | ---: |
| `hs-core/src/config/mod.rs` | 91.49% |
| `hs-engine/src/files/parsers/office.rs` | 87.99% |
| `hs-engine/src/files/parsers.rs` | 54.40% |
| `hs-engine/src/files.rs` | 71.43% |
| `hs-engine/src/retain/attachments.rs` | 82.57% |
| `hs-engine/src/retain/curation.rs` | 89.59% |
| `hs-engine/src/retain/entities.rs` | 85.98% |
| `hs-engine/src/retain/normalize.rs` | 95.51% |
| `hs-engine/src/retain/transfer_bridge.rs` | 61.31% |
| `hs-engine/src/retain.rs` | 94.71% |
| `hs-engine/src/transfer/archive.rs` | 69.65% |
| `hs-engine/src/transfer/replay.rs` | 71.79% |
| `hs-engine/src/transfer.rs` | 86.98% |
| `hs-store/src/curation.rs` | 98.47% |
| `hs-store/src/document_mutations.rs` | 82.28% |
| `hs-store/src/documents.rs` | 88.79% |
| `hs-store/src/files.rs` | 73.67% |
| `hs-store/src/lib.rs` | 100.00% |
| `hs-store/src/pages.rs` | 86.09% |
| `hs-store/src/retain.rs` | 72.54% |
| `hs-store/src/transfer/restore.rs` | 90.00% |
| `hs-store/src/transfer.rs` | 96.48% |
| `hs-store/src/units.rs` | 79.51% |
| `hs-store/src/webhooks.rs` | 59.97% |
| **Combined** | **81.26%** |

The remaining changed lines include live cloud attachment read, validation and
failure cleanup paths (credentials are unavailable), defensive checks for
invalid internal transfer plans, inconsistent or duplicate chunks and missing
entity identities, and the uncommon legacy label and grouped tag authorization
branches. The paired Office benchmark covers table rendering directly; the
whole-DOCX table traversal, maximum output and XML depth limits, and parser NUL
sanitation need additional file fixtures. Serialized audit/LLM trace restoration
and specialized-section misuse need additional archive fixtures. The 400-delivery
webhook fixture exercises grouped recipients and insertion; the 512-task/4 MiB
flush boundary and 32 MiB multi-blob batch boundary need larger fixtures. These
are remaining coverage gaps. Existing row-level and model-conflict integration
tests exercise the corresponding ordinary mutation and import replan paths.

### Durable cloud retirement (D-115)

Reference-removing transactions enqueue scoped cloud object keys into migration 0009. The worker claims bounded groups, rechecks the current references and retires objects under the bank advisory session lock, with no open database transaction across remote I/O. Missing objects are successful deletes. Failures leave retryable rows, and new cloud attachment generations protect recreated documents against delayed operations on an earlier object. Explicit disposal of uploaded source files remains a separate lifecycle.
