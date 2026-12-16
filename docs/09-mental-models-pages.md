# 09 — Mental models, pages, directives (`hs-engine::mental_models`)

Phase W3 (CRUD, full refresh, triggers), W4 (delta refresh, pages tree, history). Two
agents: (a) CRUD + search + pages tree + directives (mostly store A7 + HTTP), (b) refresh
pipeline (full + delta). Depends on reflect (07).

Python references: `hindsight-docs/docs/developer/{mental-models,pages}.mdx`,
`engine/memory_engine.py` (`create_mental_model` L19343, `_execute_mental_model_refresh`
L19708, `refresh_mental_model` L20669, `_handle_refresh_mental_model` L5269, page index
L19088–19270), `engine/mental_model_refresh.py` (refresh report models),
`engine/reflect/{structured_doc,delta_ops,retractions}.py`, `reflect/prompts.py`
(`build_structured_delta_prompt` L1733, `build_structured_retraction_prompt` L1940,
`build_mental_model_refresh_context` L1661), `engine/page_markdown.py`,
`engine/directives/`, `engine/maintenance.py` (cron triggers).

## 1. Model

`mental_models` row: `id` (user-supplied or generated slug/uuid), `name`, `source_query`,
`content` (markdown), `structured_content` (jsonb document: headings + blocks with stable
ids), `tags`, `max_tokens` (2048), `trigger` jsonb, `subtype`
(structural/emergent/pinned/learned), `embedding` (name + content), generated
`search_vector`, refresh bookkeeping (`last_refreshed_at`, `last_memory_seen_at`,
`last_full_refreshed_at`, `last_refresh_failed_at`), `reflect_response` jsonb (based_on etc.).
`is_stale` (response) = memories in scope updated after `last_memory_seen_at`
(`_mental_model_scope_watermark`; uses the index-only tag clause, doc 02 §7).

Trigger fields (all optional): `budget`, `mode` (`full`|`delta`), `refresh_after_consolidation`,
`refresh_cron`, `full_refresh_cron`, `min_refresh_interval_seconds`, `fact_types`,
`exclude_mental_models`, `exclude_mental_model_ids`, `tags_match`, `tag_groups`,
`include_chunks`, `recall_max_tokens`, `recall_chunks_max_tokens`,
`reflect_search_observations_max_tokens`, `reflect_search_observations_include_entities`,
`response_schema`, `keep_trace`. Bank config `page_default_trigger` is merged at creation.

## 2. CRUD & search

- Create → row with empty content → enqueue `refresh_mental_model` op (doc 10); response
  carries `operation_id`.
- Update (name/source_query/tags/max_tokens/trigger) → re-embed; changing `source_query`
  forces next refresh to `full`.
- `POST …/refresh` (async op), `POST …/dry-run-refresh` (runs pipeline, persists nothing,
  returns the refresh report), `POST …/clear` (empty content, recompute embedding),
  `GET …/history` (`mental_model_history`).
- `GET /mental-models/search`: vector + BM25 over name/content (used by reflect's
  `search_mental_models` tool too), tag-filtered.
- Reads may be gated/recorded by extension hooks (`_gate_mental_model_read`) — P1.

## 3. Refresh pipeline (`_execute_mental_model_refresh`, writes nothing)

1. Resolve scope: model tags + trigger tags_match/tag_groups.
2. Mode: requested (`mode` arg › trigger.mode › `full`). Delta requires existing
   structured content and unchanged source_query; else fall back to full with a recorded
   `mode_fallback_reason`.
3. Snapshot bound: only memories with `updated_at ≤ cutoff` (`_mental_model_refresh_cutoff`)
   so a concurrent retain doesn't half-appear.
4. **Full**: run reflect (doc 07) with `answer_as_document=true`, query = `source_query`,
   context = `build_mental_model_refresh_context`, budget = trigger budget or
   `DEFAULT_MENTAL_MODEL_REFRESH_BUDGET` (not reflect's `low`), max_tokens = model's.
5. **Delta**: gather memories changed since `last_memory_seen_at`; if none → no-op;
   (P1: decision-model gate "does this change the document?"); LLM call with
   `build_structured_delta_prompt` returning `delta_ops` (insert/replace/delete block ops
   against block ids, `delta_ops.py`), then a retraction pass
   (`build_structured_retraction_prompt`, `retractions.py`) for removed facts; apply ops to
   `structured_content` → render markdown (`structured_doc.py`). Prompt sections budget-fit
   (`_fit_structured_delta_prompt_parts`).
6. Return run report (`mental_model_refresh.py` models).

`refresh_mental_model` then persists: content, structured_content, history row, embedding,
bookkeeping, `reflect_response`, trace if `keep_trace`; fires webhook
`mental_model.refreshed` (or refresh-failed) and audit. Operation-validator may reject a
draft → redraft with `rejection_feedback` (P1).

## 4. Triggers

- `refresh_after_consolidation` → consolidation's final round enqueues refreshes for
  models whose scope intersects consolidated tags (doc 08 §3).
- `refresh_cron` / `full_refresh_cron` → maintenance loop evaluates
  `public.mental_models_with_cron()` each minute; `croner` with its Jiff backend for parsing and next-fire calculation;
  respect `min_refresh_interval_seconds` (bank `mental_model_min_refresh_interval_seconds`,
  default 0 — see doc 18 C3 for the recommended production value); dedupe with pending ops.

## 5. Pages (knowledge pages tree)

Pages are mental models with `is_page=true` placed in `knowledge_pages` (folders and pages,
`parent_id`, ordering). Endpoints `/pages/*` and legacy aliases `/knowledge-base/*` (same
handlers): tree, folders CRUD, pages CRUD, node move/delete, search, export (markdown zip
via `page_markdown.py`; `zip` crate). Writes check tag scope of the subtree
(`_require_page_subtree_writable`). Page index for search (`_index_page`,
`reconcile_page_index`). P1 overall; tree + CRUD first.

## 6. Directives

`directives` table: `name`, `content`, `priority`, `is_active`, `tags`. CRUD endpoints;
consumed by reflect (doc 07 §2) and by mental-model refresh. Tag scoping uses the same
tag semantics (doc 02 §7). P0 (small).

## 7. Tests

- Unit: delta op application on structured docs (port `tests/test_delta_ops*.py`,
  `test_structured_doc*.py`), markdown rendering golden files.
- Integration with MockLlm: create → refresh op → content set; delta refresh no-op when
  nothing changed; cron trigger enqueues once.
- System stories: `*mental_model*`, `*page*`, `*directive*` (doc 17).
