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

## 3. Files → retain (P1)

`POST /files/retain` (multipart: files + JSON request): store bytes, enqueue
`file_convert_retain` op per file (batch limits: ≤10 files, ≤100 MB). Worker: load bytes →
parser chain → markdown → retain (doc 05) with `document_id` = file id → delete bytes if
`file_delete_after_retain` (default true).

Parsers (`HINDSIGHT_API_FILE_PARSER`, comma-separated fallback chain, client may request
from `file_parser_allowlist`):

| Python | Rust |
|---|---|
| `markitdown` (default; PDF, DOCX, PPTX, XLSX, HTML, images with optional LLM OCR) | `kreuzberg` crate (Rust core, PDF/Office/HTML/images, optional OCR via tesseract feature). Map formats; for images with `file_parser_markitdown_ocr_enabled` use the `vlm` LLM slot with the OCR prompt verbatim. If kreuzberg's dependency weight is unacceptable, fallback: `pdf-extract` + `docx-rs` + `calamine` + `html2md` for the common formats. |
| `iris`, `llama_parse` (HTTP APIs) | `reqwest` clients, same request shape |

File storage (`HINDSIGHT_API_FILE_STORAGE_TYPE`): `native` (default, `file_storage` BYTEA
table) — in-house; `s3`/`gcs`/`azure` — `object_store` crate (Python uses `obstore`, the
same Rust library under the hood). `GET /files/{id}` download with safe
`Content-Disposition` (`content_disposition.py`) and `X-Content-Type-Options: nosniff`.

## 4. Inline attachments (P1)

Retain content blocks `{type: image|file, source: {type: base64, media_type, data}}`:
stored in `attachments` (via file storage), replaced in text by placeholders
(`[[picture-n]]`), kept with their prose by the chunker (doc 05 §3), passed to a
vision-capable retain LLM (≤ `retain_max_attachments_per_chunk` 8 per chunk); facts cite
them via `from_attachments`. Non-vision retain LLM + images → 400 (Python
`VisionNotSupportedError`). Recall returns `attachments` on results and
`GET /banks/{id}/attachments/{aid}` serves bytes.

## 5. Transfer (P2)

- Document transfer: export selected documents with facts, entities, links, chunks to a
  streaming ZIP (`async_zip` crate; Python writes PKZIP data descriptors to stream —
  `async_zip` supports streaming writes). Manifest + per-document JSON payloads per
  `transfer/schema.py` (versioned; Rust must read and write the same format).
- Import replays the deterministic part of retain (no LLM): insert units with given
  embeddings or re-embed if dimension/model differs, re-resolve entities, recreate links.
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
