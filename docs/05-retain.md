# 05 — Retain pipeline (`hs-engine::retain`)

Phase W2. Two agents: (a) chunking + fact extraction (pure, LLM-facing), (b) orchestration
+ storage (entities, links, documents, delta/append). Depends on docs 01–04, store groups
A1–A4.

Python references (read in this order):
`hindsight-docs/docs/developer/retain.md` and `api/retain.mdx` (behaviour in prose) →
`engine/retain/orchestrator.py::retain_batch` (L1692) and `_streaming_retain_batch` (L2836) →
`engine/retain/fact_extraction.py` (chunking L588–1140, prompts L1140–1960,
`_extract_facts_from_chunk` L2391, `_extract_facts_with_auto_split` L2902,
`extract_facts_from_contents` L3929) → `engine/retain/embedding_processing.py` →
`engine/memories/pg/{retain,entity_resolver,links}.py` → `engine/retain/fact_storage.py`,
`types.py`, `entity_labels.py`, `fold.py`.

## 1. API surface (engine)

```rust
impl MemoryEngine {
    pub async fn retain_batch(&self, bank: &str, items: Vec<RetainItem>, opts: RetainOptions, ctx: &RequestContext)
        -> Result<RetainOutcome>;            // sync path
    pub async fn submit_async_retain(&self, bank, items, opts, ctx) -> Result<Vec<OperationId>>; // async=true
}
pub struct RetainItem {            // = API MemoryItem
    pub content: Content,          // String | Vec<Block{Text|Image|File}>
    pub timestamp: TimestampArg,   // Now (default) | At(DateTime) | Unset ("unset")
    pub context: Option<String>, pub metadata: Option<Map<String,String>>,
    pub document_id: Option<String>, pub entities: Option<Vec<EntityInput>>, pub resolve_entities: bool,
    pub tags: Option<Vec<String>>, pub observation_scopes: Option<ObservationScopes>,
    pub strategy: Option<String>, pub update_mode: Option<UpdateMode /* Replace|Append */>,
}
pub struct RetainOptions { pub document_tags: Option<Vec<String>>, pub operation_id: Option<OperationId> }
pub struct RetainOutcome { pub unit_ids: Vec<Vec<MemoryId>>, pub usage: TokenUsage, pub processed_content_tokens: Option<u64> }
```

`async=true`: split items into sub-batches of ≤ `retain_batch_tokens` (10k) and enqueue one
`retain` operation each (doc 10); response carries `operation_id(s)`. Same-document
operations get a `serialization_key` so they run in order.

## 2. Pipeline overview

```
items ─► validate & resolve per-item config (strategy overlay, doc 01 §5.3)
      ─► [P1] memory-defense screen (doc 13) ─► [P1] attachments → placeholders (doc 14)
      ─► group by document_id; for each document:
           existing doc?  replace → delta check (§6)  |  append → body = stored ++ new (§6.3)
      ─► chunk (§3)  ─► LLM extract per chunk, parallel, bounded (§4)
      ─► post-process facts (§4.4) ─► [P1] operation-validator fact review hook
      ─► embed augmented texts (§5.1)
      ─► Phase 1 (outside tx): entity resolution (§5.2), semantic ANN neighbours (§5.3)
      ─► Phase 2 (one tx): upsert document + chunks, insert units, unit_entities, links
      ─► Phase 3: final semantic ANN pass over committed units; entity stats flush
      ─► mark/queue consolidation (doc 08) if enable_observations && enable_auto_consolidation
      ─► webhooks retain.completed [P1], audit [P1], metrics
```

Large documents use the **streaming** variant: an LLM-producer / DB-consumer pipeline over
mini-batches of `retain_chunk_batch_size` chunks (`_streaming_retain_batch`, "LLM Producer" /
"DB Consumer" sections at L3176/L3303). In Rust: `tokio::sync::mpsc` bounded channel between a
producer task (extract+embed, `buffer_unordered(n)`) and a consumer that runs Phases 1–3 per
mini-batch. Crash-recovery checkpoint: after each committed mini-batch, write
`facts_committed` into `async_operations.result_metadata` (`_persist_facts_committed_checkpoint`)
so a retried operation skips committed chunks.

## 3. Chunking

Port `fact_extraction.py::iter_chunks` / `chunk_text` **exactly** — chunk boundaries
determine `chunk_id`s and chunk hashes, which delta retain compares against chunks written
by the Python server. Rules:
- Max `retain_chunk_size` chars (3000) for prose; `retain_structured_chunk_size` for
  structured input.
- **Conversation JSON arrays** (`[{role, content}, …]`): split at turn boundaries, never
  inside a turn; oversized turns split into valid JSON pieces preserving other fields
  (`_iter_conversation_chunks`, `_split_structured_entry`, `_split_json_value`).
- **JSONL** (≥2 non-blank lines, each a JSON object): split at line boundaries
  (`_looks_like_jsonl`, `_iter_jsonl_chunks`).
- **Prose**: recursive separator split `\n\n` → `\n` → sentence → space, sentence-aware
  (`_iter_recursive_splits`, `_iter_separator_splits`, separator kept on the right).
- **Image placeholders** keep each image with its surrounding prose (`_iter_image_aware_chunks`).
- Neighbour context: each chunk's prompt can show up to `retain_chunk_context_tokens` of
  the previous/next chunk (`_chunk_neighbours`), default 0.
- `chunk_id = format!("{bank}_{doc}_{index}")` with `chunk_index_offset` for sub-batches
  (`engine/chunk_ids.py`).

Crates: none beyond std + `unicode-segmentation` (sentence boundaries — compare with
Python's regex splitter on the golden set; if they differ, port the regex with `regex`).
`text-splitter` is **not** used here because boundary parity matters.

Golden test: 100 inputs (prose, markdown, chat JSON, JSONL, CJK, oversized turns) → exact
chunk lists produced by Python `chunk_text` (script in doc 17).

## 4. Fact extraction

### 4.1 Modes (`retain_extraction_mode`)

| Mode | Prompt | Schema | Notes |
|---|---|---|---|
| `concise` (default) | `CONCISE_FACT_EXTRACTION_PROMPT` | `FactExtractionResponse` (what/when/where/who/why, fact_kind, occurred_start/end, fact_type ∈ {world, assistant}, entities[], causal_relations[{target_index, relation_type:"caused_by"}], from_attachments[]) | |
| `verbose` | verbose prompt | `FactExtractionResponseVerbose` | |
| `custom` | `CUSTOM_FACT_EXTRACTION_PROMPT` with `retain_custom_instructions` | concise schema | + `_CUSTOM_INSTRUCTIONS_REMINDER` after content |
| `verbatim` | `VERBATIM_FACT_EXTRACTION_PROMPT` | `VerbatimFactExtractionResponse` (no `what`) | one entry per chunk; text = chunk (`_collapse_to_verbatim`) |
| `chunks` | none | none | no LLM; one unit per chunk, no entities (`_extract_facts_chunks`) |

Causal relations disabled (`retain_extract_causal_links=false`) → `NoCausal` schema.
Schema variants are produced by `_build_extraction_prompt_and_schema(config)` (L1812):
port as one function returning `ExtractionPrompt { system: String, schema: ResponseSchema }`
built **once per retain** (not per chunk). Entity-labels config adds a labels section and
`labels` fields (`_build_labels_prompt_section`, `entity_labels.py`); free-form entities
off → drop entity rules (`_without_free_form_entity_rules`).

Cost note (doc 18 B5, *measured*): the default system prompt is 2 289 tokens and the
schema 915 tokens (o200k) against ≤3 000-char chunks (~600–750 tokens), so ~80 % of input
tokens are fixed overhead, paid per chunk and per single-message retain. Packing several
small items into one call is a measure-first option; v1 ports the one-chunk-per-call
behaviour unchanged.

The system prompt is bank-agnostic (cacheable); the **user message** carries mission,
event date, chunk position ("Chunk: i/n"), context, metadata, neighbour text, content and
the language reminder (`_build_user_message` L2156). Port `build_chunk_prompt_parts` as a
pure fn — the `/prompts/preview` endpoint uses it too.

### 4.2 Call & retry loop (`_extract_facts_from_chunk`)

- `temperature = llm_temperature_retain`, `strict_schema = llm_strict_schema_retain`,
  `max_completion_tokens = retain_max_completion_tokens` (64000), `skip_validation = true`,
  `scope = "retain_extract_facts"`, prompt cache prefix = (system prompt, schema),
  `accept_reply = has_fact_envelope`.
- Outer attempts = `retain_llm_max_retries + 1`. On reply without a top-level `facts` list
  → re-ask with `_ENVELOPE_CORRECTION`; on facts with drifted keys → re-ask with
  `_shape_repair_message`; final failure **raises** (never commit 0 facts silently).
- `OutputTooLong` → `_extract_facts_with_auto_split`: split chunk in half
  (`_split_chunk_for_output_retry`, structure-preserving), recurse, floor 500 chars.

### 4.3 Lenient parsing of one fact

Lives in `retain::normalize` (doc 18 A9): raw JSON in, `ExtractedFact` out; everything
downstream sees only clean types. Each rule below is a table-test row.
From L2577 onward (verbatim-port this block):
- Ignore non-object entries (mark malformed). Values `""`, `[]`, `{}`, `"N/A"` (case-insens.) = absent.
- `what` fallback keys: `factual_core`, `text`. Missing → skip (malformed only if no text key at all).
- `fact_type`: `assistant`→`experience`, `world`→`world`, else fall back on `fact_kind`, else `world`.
- `fact_kind` ∈ {conversation, event, other} else `conversation`.
- Stored text = `" | ".join([what, "When: {when}", "Where: {where}", "Involving: {who}", why])`
  skipping absent parts (verbatim mode: empty, back-filled from chunk).
- Events: `occurred_start` or infer from text via `_infer_temporal_date` (relative words vs
  event date); `occurred_end` defaults to start. Non-events: no occurred dates.
- Dates parsed with `_parse_datetime` (placeholders → None); naive times interpreted in
  `_content_timezone` (bank `default_timezone`).
- Entities: `_coerce_entity_strings` (accept `{"text": ...}` objects), label entities from
  the structured labels object, map entities (`_extract_map_entities`), sanitised names.
- `from_attachments` (1-based) → attachment ids of this chunk (`_attachment_ids_for`).

### 4.4 Post-processing across chunks

- Causal indices are chunk-local → convert to global (`_convert_causal_relations`), drop
  references to filtered facts (`_remap_causal_relations`); only `target_index < own index`.
- `_add_temporal_offsets`: tiny per-fact offsets on `mentioned_at` to preserve order.
- `mentioned_at` = item timestamp (or now; `unset` → NULL); `event_date` likewise.
- `_apply_default_observation_scopes`, `_inject_label_tags` (labels with `tag=true` → tags).
- Item tags ∪ document_tags → unit tags. `observation_scopes` stored as given (doc 08 §2).
- Metadata: item metadata (string→string) stored on units.
- [P1] `RetainFactFilter` extension hook may drop facts / change tags (doc 13).

## 5. Storage phases

### 5.1 Embedding text

`augment_texts_with_dates` (port exactly): base = fact text; if `occurred_start` (else
`mentioned_at`) present append ` (happened in {Month YYYY})` or
` (happened from {Month YYYY} to {Month YYYY})`; if entities, append
` [{sorted(set(entities)).join(", ")}]`. Embed via `Embedder::embed_documents` (coalesced).
`text_signals` = entity names etc. for BM25 (see `fact_storage.py`).

### 5.2 Entity resolution (`entity_resolver.py::resolve_entities_batch`)

Per mention (text, nearby entities in the same fact, event date, `resolve` flag):
1. Labels (`entity_kind='label'`) resolve by exact case-insensitive match only.
2. `resolve=false` (caller-supplied with `resolve_entities=false`): reuse only on
   case-insensitive canonical match, else create.
3. Otherwise candidates = existing non-label entities with pg_trgm `similarity ≥
   entity_trgm_similarity_threshold (0.3)` (store A4): one batched query,
   `unnest($names) CROSS JOIN LATERAL (… ORDER BY similarity(...) DESC, id LIMIT k)`.
   `pg_trgm` is required (baseline migration); Python's `full` fallback that loads the
   whole bank's entities is not ported (doc 18 A13). Score each candidate:
   - skip if trigram-set similarity `< merge_min_similarity (0.3)` or words incompatible
     (`_tokens_are_compatible`: word-by-word match, abbreviations, numbers must agree);
   - identical trigram sets → score 1.0; else
     `0.5·SequenceMatcher.ratio(mention, canonical)`
     `+ 0.3·(Σ weight(nearby ∩ cooccurring) / |nearby|)` (weight damped by partner degree,
     `_cooccurrence_weight`)
     `+ 0.2·max(0, 1 − |event_date − last_seen| / 7 days)` (only if < 7 days).
   - best score `≥ 0.6` (rounded to 6 dp) → reuse; else create.
4. In-batch new names: cluster near-duplicates (trigram sim ≥ `entity_intrabatch_merge_similarity`
   0.5, max 250 names) with union-find and pick one canonical name
   (`_find_intrabatch_similar_pairs`, `_cluster_new_entity_names`).
5. After commit: flush `mention_count`, `last_seen`, co-occurrence pair counts (canonical
   `(a<b)` order) — `flush_pending_stats`.

Crates: `difflib` (Python `SequenceMatcher` port — needed for score parity; verify
`ratio()` matches on a golden set incl. autojunk behaviour) and an in-house pg_trgm-compatible
`trigram_set()` (port `trigram.py`, ~40 LOC: lowercase, split on non-word, pad `"  w "`,
3-grams; similarity = |A∩B| / |A∪B|). Union-find: 15 lines inline.

### 5.3 Links (`links.py`)

| Type | Rule | Weight |
|---|---|---|
| `temporal` | units within ±`time_window_hours` (24) of each other's event date (`COALESCE(occurred_start, mentioned_at, …)`), both directions, cap `MAX_TEMPORAL_LINKS_PER_UNIT = 20` per unit by weight | `max(0.3, 1 − Δh/24)` |
| `semantic` | top-k (50) ANN neighbours per new unit **per fact_type** with cosine ≥ `semantic_link_min_similarity` (0.7), from existing units (Phase 1, outside tx, temp table + LATERAL HNSW probe) plus within-batch pairs (in memory) | similarity |
| `caused_by` / `causes` | from the LLM's causal relations (`_causal_links`, allowed relation types) | `DEFAULT_CAUSAL_LINK_WEIGHT` |
| `entity` | **not written by retain.** Entity connectivity is computed at query time by a self-join through `unit_entities` (`link_expansion.py` header). The `entity` link type exists only for legacy rows/imports. | — |

Insert links with `ON CONFLICT DO NOTHING`. Python sorts them by `_lock_order_key` to avoid
deadlocks between concurrent retains; under the per-bank commit lock (§5.4) same-bank
writers can't interleave, so the sort is unnecessary (keep it only if a mixed Python+Rust
deployment shows deadlocks).

Measure-first (doc 18 B2/B3, decided at the W2 gate): temporal links may be dropped in
favour of a query-time range scan (doc 06 §3.3), and stored semantic links in favour of
query-time ANN from seeds. Until then, write both exactly as above.

### 5.4 Transactions & concurrency

- **Parallel extract, serial commit per bank** (doc 18 A3). Chunking, LLM extraction,
  embedding, Phase 1 entity candidate reads and ANN neighbour reads run without locks and
  concurrently. Phase 2 (document/chunk upsert, units, unit_entities, links, entity stats)
  runs inside `PgStore::with_bank_commit` (doc 02 §5) — one committer per bank at a time,
  across processes. Inside it, re-read the document `content_hash` the plan was made
  against; if it moved, return `Error::Replan` and re-plan (≤ 3 times, then fail the
  operation as retryable). Entities resolved in Phase 1 but pruned meanwhile are re-created
  inside the lock (replaces `bulk_reassert_entities`). Phase 3 (post-commit semantic ANN
  pass) runs after the lock is released.
- `retain_max_concurrent` (4) semaphore still bounds concurrent DB phases per process.
- A retain whose bank was deleted meanwhile aborts before writing
  (`assert_job_bank_alive_on_pool`).

## 6. Documents: replace, delta, append

- `document_id` absent → generated UUID string per item (check: Python may group items
  without id — follow `_build_contents`/`retain_batch` grouping).
- **Replace** (default) on existing document: if `attempts_delta_retain` (bank allows,
  same retain params), run **delta retain** (§6.1); otherwise delete old units/chunks/links
  (invalidating dependent observations, doc 08 §7) and reprocess.
- Document row: `original_text` stored unless `store_document_text=false`;
  `content_hash`; `retain_params` jsonb (context, metadata, tags, observation_scopes,
  strategy, timestamp) used by reprocess and delta comparison; `tags` = document tags.

### 6.1 Delta retain (`_try_delta_retain` L4219, `_classify_chunk_diff` L4200)

Chunk the new body the same way, hash chunks, compare with stored chunk hashes:
unchanged → keep facts/entities/links; changed/new → extract & store; removed → delete their
units (+ invalidate observations). Metadata/tag-only changes → `_delta_metadata_only`
(update in place, no LLM). Unchanged chunks keep their original `mentioned_at`
(`_PriorChunkDates`). Concurrent writers: the commit runs under the per-bank lock (§5.4)
and re-checks the document `content_hash`; a moved hash means re-plan. This replaces
Python's `_chunks_moved_since_plan` recheck.

### 6.2 Reprocess

`POST /documents/{id}/reprocess` re-extracts the stored `original_text` with current bank
config (new mission etc.); no re-upload.

### 6.3 Append (`update_mode=append`)

Body = stored body ⧺ new content (`append_document_body`, `join_document_parts`, JSON
arrays merged by `merge_json_array_parts`), guarded by `assert_append_extends_stored_body`
(refuse truncation). Keep stored chunks, re-cut only the last stored chunk with the new tail
(`_frozen_append_chunks`). Concurrent appends: two appends to one document serialize at
the commit lock (§5.4); the second sees the first's `content_hash`, re-plans its body from
the new stored text and commits. No deferral. Keep the `ConcurrentAppendConflict` deferral
(doc 10) only as the `Replan`-budget-exhausted fallback.

## 7. Outputs & side effects

- `RetainResponse { success, bank_id, items_count, async, operation_id(s), usage }`.
- Document history event (`_record_retain_event`, `engine/document_history.py`) [P1].
- Metric `hindsight.retain.documents.total{outcome}` incl. `no_facts` (doc 16).
- Consolidation trigger: enqueue/merge a `consolidation` operation for the bank (doc 08 §3).

## 8. Tests

- Unit: chunking golden set; lenient parser table tests (port cases from
  `tests/test_fact_extraction*.py`, `test_input_robustness.py`); entity scoring table tests;
  temporal link weights; augment text.
- Integration (MockLlm + real PG): retain → units/entities/links counts; delta retain keeps
  unchanged chunk ids; append refuses truncation; async retain creates operations.
- System stories: `test_01_retain_and_recall`, `test_05_fact_types`, `test_06_tag_filtering`,
  `test_07_temporal`, and every `*retain*`/`*document*` story (doc 17).
