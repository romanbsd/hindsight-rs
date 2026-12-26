# 15 — Sessions & knowledge banks (P2)

Phase W5. Sessions (`HINDSIGHT_API_ENABLE_SESSIONS`) are off by default.
The pinned Python revision sets `HINDSIGHT_API_ENABLE_KB` true by default.
Their HTTP routes answer 404 when disabled, and their `/version` flags and MCP
tool lists follow the same settings.

## A. Sessions

Python references: `hindsight-docs/docs/developer/sessions.mdx` (why/how),
`docs/developer/api/sessions.mdx` (endpoints), `engine/sessions/*` (turns, moments, watcher,
save-to-document), tables `sessions`, `session_turns`, `session_moments`.

Behaviour summary:
- Client appends turns (user / assistant / tool / plan) to a session (`session_id` per bank).
- Flags per session (bank default): `document` (save into a document → retain with
  `update_mode=append`, every `session_save_every_turns` (10) turns and on idle),
  `thoughts` (watcher), `drop_saved_turns`, `index_tool_output`.
- Turns are searchable (BM25 `search_vector` via `pg_search_vector_expr`, doc 02 §3.1).
- Watcher ("thoughts"): after a moment is quiet `session_check_quiet_ms` (1000) or at most
  `session_check_max_wait_ms` (3000), check whether memory holds something the agent should
  hear now; mostly decides *not* to speak (decision model + recall); notes are returned on
  the next append / poll.
- Idle `session_idle_ms` (600 s) → save unsaved turns. Retention `session_retention_days` (7).

Rust follows the pinned reference's durable `session_sync` operation. The existing
worker queue handles quiet-time and maximum-wait checks and deferred idle saves.
Sessions store their turn and moment sequence, acknowledgement cursor and pending
work in PostgreSQL. The `session_sync` task is tied to the session's creation
identity. Enqueue of the retain append, saved cursor and optional saved-turn
removal share a claim-fenced transaction (D-107). Session retention purges moment
and safe-to-delete turn rows in bounded batches and leaves the session summary.

## B. Knowledge banks (D-012)

Python references: `hindsight-docs/docs/developer/knowledge-banks.mdx`,
`hindsight_api/knowledge/*` (store, ingest, splitters, search), tables `kb_documents`,
`kb_passages`, `kb_passage_vectors`, `kb_staged_*`, MCP `_KNOWLEDGE_TOOLS`,
`/mcp/kb/{bank_id}/`.

Behaviour summary: no LLM. Files are split into passages (PDF page = image + text layer;
image; audio 60 s / video 30 s windows with 5 s overlap; text ~512-token structural
splitting; Office/HTML → text), each embedded by a **multimodal** embedder; search by text,
image or clip; staged ingest swaps new passages in atomically; identical re-ingest is a
no-op (`unchanged_document_ids`); originals kept in file storage. A knowledge bank can be
linked to a memory bank so reflect reads both.

### Implemented media and provider paths

| Need | Implementation |
| --- | --- |
| Structural text splitting | Shared token accounting and native text passage normalization |
| PDF page render + text layer | Poppler `pdfinfo`, `pdftotext` and bounded `pdftoppm` batches |
| Image processing | `image` 0.25.10, optional FFmpeg fallback for other codecs |
| Audio/video windows | FFmpeg and ffprobe, bounded subprocess output, overlapping AAC/MP4 windows |
| Multimodal embeddings | Remote Gemini, Voyage, Cohere and OpenAI-compatible requests; `text` reuses the memory embedder |
| Office/HTML to text | Existing Doc 14 native converters |

Poppler and FFmpeg are optional installation dependencies for multimodal ingestion.
A `text` knowledge embedding provider can ingest a PDF text layer with the native
PDF parser if the rendering tools are unavailable. The local multimodal EmbeddingGemma model is unavailable in FastEmbed; configure
one of the supported remote providers or use the memory embedder with the `text`
provider. The native worker prepares a bounded source in memory before atomic
publication, replacing the Python staged-piece stream. See D-108 for exact
configuration, ranking, media, authorization and fallback differences.

## C. Implementation and optimization reviews

The worker handles both reference operation types using its existing claim,
retry, scheduling and cancellation paths. Feature gating, shared bank
identity and authorization apply to HTTP and MCP, and memory routes reject a
knowledge bank only after the caller has been authorized. Knowledge documents
keep immutable source and medium keys and publish passage data under the bank
commit lock; stale operations cannot overwrite a newer document's publication.
Linked reflect obtains authoritative text and, for vision-capable model slots,
bounded linked JPEGs. The server controls image availability, maximum image count
and search depth. Raw image bytes are excluded from traces, and fallback
synthesis uses text.

### Round 1 — bounded storage reads and rendering

Session polling uses a narrow read-only projection when no acknowledgement or
first-delivery update is needed; first delivery marks notes in one statement.
Existing sessions skip redundant insert attempts. Knowledge search indexes
candidate passage windows once, skips trace construction for untraced searches
and falls back to a matching passage if its window would exhaust the budget.
For session retention, the multi-schema retention plan probes both session
policies with the existing audit, trace and operation policies. Unsaved turns
that still need document append do not acquire maintenance leases on their own.
PDF page conversion uses a single Poppler process per bounded group of up to
eight pages, comparing complete PNG bytes with the original per-page process.

### Round 2 — rendering and subprocess resource constraints

Session list and search share a typed summary projection that omits request-file,
watch-state and saved-plan data; search fetches only the selected page of details.
Knowledge search groups the scoring vectors by passage, using page, band, text
unit and sentence contributions, document priors and bounded lexical candidate
fusion. The converter paths share input format/protocol restrictions and process limits.
The video estimate counts overlap, dimensions and frame rate, normalized to
1080p/30 fps work. Cancelled and oversized converter subprocesses are reaped
before their input staging directory is released. Reranking produces a bounded
JPEG projection of the stored original page image.

### Round 3 — buffer ownership and decoding

Only referenced session-thought numbers are loaded for feedback; feedback writes
are grouped, and repeated watcher checks avoid fetching reasoning traces.
Knowledge ingest loads source metadata in one query and batches native content
and new source rows. It checks authorization under the bank lock, preserves
published passages across stale or transient retries, and cleans retired native
keys transactionally. Native image decoding uses the same decoder for dimension inspection and pixel
loading and reserves the decoded output size. PDF text is normalized and budgeted
before page rendering so the remaining asset budget is known, with each page's
owned text moved into its passage. The original image/page bytes are retained for
retrieval independently of the rerank JPEG projection.

PDF embedding requests share a batch across pages from the same source (D-108).
The primary passages go first. Text units and sentences share their title, and
image bands use a separate request without a title. Each request respects
`KB_EMBEDDINGS_BATCH_SIZE` with an upper bound of 128. The two-page mock provider
test with a batch size of four verifies four requests and all ten extra vector
keys. The earlier page loop made seven requests for that input. Role ordinals
restart on each page. Provider latency depends on the endpoint.

### Shared-path performance measurements

Paired measurements use identical observable results. Subprocess measurements
were collected during development builds and had noticeable host-load variance.

| Workload | Original median | Revised median |
| --- | ---: | ---: |
| Fully acknowledged session poll (200 pairs) | 1.751 ms | 0.211 ms |
| List 500 sessions with ~40 KiB watcher state | 47.978 ms | 2.217 ms |
| Feedback for 3 of 400 traced thoughts | 6.392 ms | 0.374 ms |
| Pack 300 knowledge search windows | 1.428 ms | 0.567 ms |
| Knowledge scoring, 12,800 passages and 51,200 additional vectors, top 300 | 73.717 ms | 17.311 ms |
| Read 100 knowledge document headers, 100 repeats over 10,000 documents | 153.153 ms | 9.092 ms |
| Decode 1,536 × 1,024 PNG (exact pixel bytes) | 9.937 ms | 9.495 ms |
| Decode 1,536 × 1,024 JPEG | 3.798 ms | 3.644 ms |
| Decode 1,536 × 1,024 WebP | 2.733 ms | 2.858 ms |
| Render 32 PDF pages (1024 px, exact PNG bytes) | 15,852.54 ms | 2,671.01 ms |
| Schedule and execute retention, 64 tenants, one eligible | 201.48 ms | 13.15 ms |
| Schedule and execute retention, 64 tenants, all eligible | 57.60 ms | 67.93 ms |

The dense session sweep spends extra time planning. The worker retains the
candidate probe because the normal sparse case avoids unnecessary tenant lease
and deletion round trips, and shares these probes with other retention policies.
The single-decoder path eliminates duplicate headers and preserves decoded bytes;
its WebP sample regressed slightly while PNG and JPEG improved.


### Final validation

Formatting, warning-denied all-target/all-feature Clippy, warning-denied rustdoc,
minimal-feature build, both workspace test modes (294 passing tests each),
configuration generation, dependency checks and the OpenAPI diff (138 operations
matched, six observability operations pending) passed.
The release server passed all 30 upstream system stories in `test_47`, `test_110`,
`test_111`, `test_112`, `test_113` and `test_115` against PostgreSQL 18 and the
upstream stub provider. The instrumented workspace ran the standard `make coverage`
checks and the selected PostgreSQL and mock-provider integration suite, including the
final seven knowledge, five authorization and one MCP catalog regressions. The
native media tests exercised installed Poppler and FFmpeg. The resulting line coverage
is 75.35% across the workspace, 80.02% across files touched by this slice, and 81.03%
(5,671 of 6,999) for changed executable lines. The generated HTML report is at
`target/llvm-cov/html/index.html`.

| File (under `crates/`) | Line coverage |
| --- | ---: |
| `hs-api/src/contract.rs` | 91.67% |
| `hs-api/src/extract.rs` | 82.89% |
| `hs-api/src/http.rs` | 85.02% |
| `hs-api/src/knowledge.rs` | 59.90% |
| `hs-api/src/lib.rs` | no executable lines |
| `hs-api/src/mcp/catalog.rs` | 88.77% |
| `hs-api/src/mcp/catalog_bench.rs` | 8.07% |
| `hs-api/src/mcp/dispatch.rs` | 82.66% |
| `hs-api/src/mcp/mod.rs` | 75.89% |
| `hs-api/src/operations.rs` | 91.22% |
| `hs-api/src/sessions.rs` | 88.24% |
| `hs-core/src/config/fields.rs` | no executable lines |
| `hs-engine/src/engine.rs` | 70.33% |
| `hs-engine/src/files/parsers.rs` | 55.19% |
| `hs-engine/src/files.rs` | 60.28% |
| `hs-engine/src/knowledge/media.rs` | 87.29% |
| `hs-engine/src/knowledge/passages.rs` | 73.33% |
| `hs-engine/src/knowledge/providers.rs` | 68.38% |
| `hs-engine/src/knowledge/settings.rs` | 73.13% |
| `hs-engine/src/knowledge.rs` | 82.16% |
| `hs-engine/src/lib.rs` | 100.00% |
| `hs-engine/src/reflect/evidence.rs` | 87.26% |
| `hs-engine/src/reflect/history.rs` | 92.14% |
| `hs-engine/src/reflect/prompt.rs` | 72.92% |
| `hs-engine/src/reflect/tools.rs` | 72.65% |
| `hs-engine/src/reflect.rs` | 84.41% |
| `hs-engine/src/retain.rs` | 94.57% |
| `hs-engine/src/sessions/watch.rs` | 64.44% |
| `hs-engine/src/sessions.rs` | 80.54% |
| `hs-engine/src/worker/maintenance.rs` | 88.14% |
| `hs-engine/src/worker.rs` | 84.77% |
| `hs-models/src/llm/transport.rs` | 94.48% |
| `hs-store/src/knowledge.rs` | 82.42% |
| `hs-store/src/lib.rs` | 100.00% |
| `hs-store/src/observability.rs` | 78.22% |
| `hs-store/src/operations.rs` | 71.32% |
| `hs-store/src/sessions.rs` | 90.86% |
| **Combined** | **80.02%** |

The API's multipart upload, document and media endpoints, timing series, operation
routes and additional MCP paths also run in the upstream release stories, outside the
instrumented Rust test binaries. Remaining uncovered paths include malformed and oversized
requests or converter output, optional converter availability and codec fallbacks, live
remote-provider failures and cancellation, invalid credentials/model responses, retry and
cleanup after concurrent source replacement, missing or retired native files, rare
watcher and session save/retention transitions, scope/authorization errors, database
transport failures and exceptional shutdown. Remote provider wire contracts use mock
HTTP responses. Cloud credentials and the unavailable local multimodal provider were
excluded from live verification. The MCP benchmark and HTTP/2 teardown fixture changes
are test-only. The combined coverage includes those files.
