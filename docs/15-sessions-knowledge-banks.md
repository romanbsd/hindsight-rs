# 15 — Sessions & knowledge banks (P2)

Phase W5. Both features are **off by default** in Python and independent of the core memory
pipeline, so they are scheduled last. Two agents, one per feature. Until implemented, their
routes return 404 (sessions: same as Python with `ENABLE_SESSIONS=false`) and knowledge-bank
routes return 501 with a clear message.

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

Rust: background per-session timers via a single `tokio` task with a `DelayQueue`
(`tokio-util::time::DelayQueue`) keyed by session id, not one task per session.
Port prompts/questions verbatim.

## B. Knowledge banks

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

Rust crate candidates:
| Need | Crate |
|---|---|
| Text splitting (~512 tokens, markdown/code aware) | `text-splitter` (with `tiktoken-rs` / `tokenizers` sizer) |
| PDF page render + text layer | `pdfium-render` (needs pdfium library) or `kreuzberg` |
| Audio/video windowing | `ffmpeg-next` (needs system ffmpeg) — or a sidecar; Python uses in-process PyAV |
| Multimodal embeddings | remote provider (Gemini / Voyage / Jina via `reqwest`); local only if `fastembed` gains the needed model |
| Office/HTML to text | `kreuzberg` (shared with doc 14) |

Given the native dependencies (pdfium, ffmpeg), decide at W5 whether to implement in Rust
or keep a Python sidecar for ingestion and implement only search in Rust.
