# 05 — Retain pipeline (`hs-engine::retain`)

Phase W2. The engine entry points are implemented in `hs-engine::retain` over the Doc 01–04
configuration, storage, LLM, and embedding interfaces. HTTP routing and worker dispatch
are handled by Docs 10–12.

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
    pub async fn run_queued_retain(&self, bank, operation, ctx) -> Result<RetainOutcome>;
    pub async fn reprocess_document(&self, bank, document, ctx) -> Result<RetainOutcome>;
}
pub struct RetainItem {            // = API MemoryItem
    pub content: Content,          // String | Vec<Block{Text|Image|File}> (D-065)
    pub timestamp: TimestampArg,   // Now (default) | At(DateTime) | Unset ("unset")
    pub context: Option<String>, pub metadata: Option<Map<String,String>>,
    pub document_id: Option<String>, pub entities: Option<Vec<EntityInput>>, pub resolve_entities: bool,
    pub tags: Option<Vec<String>>, pub observation_scopes: Option<ObservationScopes>,
    pub strategy: Option<String>, pub update_mode: Option<UpdateMode /* Replace|Append */>,
}
pub struct RetainOptions { pub document_tags: Option<Vec<String>>, pub operation_id: Option<OperationId> }
pub struct RetainOutcome { pub unit_ids: Vec<Vec<MemoryId>>, pub usage: TokenUsage, pub processed_content_tokens: Option<u64> }
```

Async retain queues one operation per document with a stable ID and document-scoped
`serialization_key`. Documents stay intact, including oversized items. The worker
partitions extraction internally with a target of 10,000 source tokens and the
configured chunk count. Batch insertion assigns monotonic enqueue timestamps under
the bank lock, preserving FIFO order, and returns only operation IDs. The engine
exposes the handler the worker dispatches to. Parent operation aggregation belongs
to Doc 10 (D-069). Both entry points validate every document group, update
mode, source item, resolved strategy, and timestamp before starting model work
or writes. Queued execution verifies the operation and its bank in one read.
Fresh direct retains and enqueue provision banks. Queued execution and
reprocessing require an existing bank. Losing an operation before its
checkpoint write rolls back that fact transaction.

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

Large replaces stream extraction and embedding through a channel that holds one
prepared part. The consumer resolves entities and writes facts in
parts bounded by `retain_chunk_batch_size` and `retain_batch_tokens` under the
bank lock. Only chunks needing extraction consume these limits; reused chunks
remain in the ordered ranges for output IDs and prefix checkpoints. A sparse
delta that fits a single extraction window commits atomically. In-progress operations record
`retain_chunk_progress` in the same transaction, alongside an internal
`retain_part_checkpoint` containing the bank identity, document version,
source/extraction plan fingerprint, written fact count and mutation state.
A restart verifies the version and committed chunk hashes before reusing the
prefix, including multi-item documents. When the document finishes, the checkpoint
adds `facts_committed`, per-item fact IDs, written count and any pending semantic
refresh, and removes the internal prefix checkpoint. Consolidation is queued
once in the final write whenever any part inserted, deleted or reclassified
facts, including deletion-only recovery. Appends, reprocesses,
and replacements that change document metadata or source-text policy use one document transaction
(D-066). The document body is written once when changed. Subsequent parts
advance its version without transferring its body. Only changed chunk hashes or
text-storage states are upserted. Final pruning deletes only the obsolete
chunk IDs identified during planning and skips the delete when none exist.
Within an extraction window, requests complete unordered and replenish the
concurrency slots immediately. Results are reordered by source chunk before
causal offsets, embeddings, and persistence. The per-part memory estimate is
shared by in-flight response parsing, normalized facts awaiting reordering,
and prepared facts. Discarded attempts release their transient reservations. The
estimate includes metadata, causal and attachment data, embedding workspace,
pair counts and bounded graph allocations. Rig decodes provider responses before
this estimate can be applied; the configured completion-token limit also bounds
provider output. The producer
reserves its channel slot before extraction, limiting prepared state to two
active parts. The fact batch sends shared document identity, context,
metadata, and observation scopes once per source item using a shared row
ordinal. Per-fact tags, text, dates and signals are encoded individually.
The memory estimate charges the shared payload once per item per part.

Text blocks are accepted inline. File and image ingestion, memory-defense hooks,
retain-completed webhooks, and document history belong to the later slices marked
in the pipeline (D-065).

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

The Rust chunker uses the reference's ordered separators and Unicode character
counts. It uses the Python JSON field order and separator spacing for structured
chunks (D-068). `scripts/golden/retain.py` extracts the Python chunking definitions
from the pinned checkout and produces the Rust golden fixtures.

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

- Build a Rig request from the retain slot with the fact schema and
  `retain_max_completion_tokens` (64000). Set the cache point at the stable system
  prefix where supported. Retain reads the returned content and checks
  `has_fact_envelope` before normalization (D-042, D-043).
- Outer attempts = `retain_llm_max_retries + 1`. Missing envelopes and unreadable
  fact rows receive corrective user turns. Exhausting this budget returns an error.
  Rig transport errors propagate as described in D-043. The field schema and base
  prompts use the pinned Python assets (D-068).
- Rig's `FinishReason::Length` → `_extract_facts_with_auto_split`: split chunk in half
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
- Resolve each chunk's timestamp before extraction and use it for the prompt,
  relative-date normalization, embedding augmentation and persisted dates.
  Default-dated re-extraction uses the earliest retained mention of matching
  chunk content, or the newest retained chunk date when the body is unchanged
  and chunk boundaries changed. A default-dated recut append uses the old tail
  date for pieces covering old text. Explicit timestamps win; `unset` → NULL.
  Apply the per-fact offset to `mentioned_at`, with the unshifted timestamp in
  `event_date`.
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
3. Match exact regular names using PostgreSQL case folding first. Unresolved
   names probe existing non-label entities with pg_trgm `similarity ≥
   entity_trgm_similarity_threshold (0.3)` (store A4): one batched query,
   `unnest($names) CROSS JOIN LATERAL (… ORDER BY similarity(...) DESC, id LIMIT k)`.
   `pg_trgm` is required (storage bootstrap, D-010); Python's `full` fallback that loads the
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
5. Inside the fact commit, aggregate mention counts and canonical co-occurrence
   pairs before updating `mention_count`, `last_seen` and pair counts.

The engine uses matching blocks with Python's tie-breaking and autojunk behavior
for sequence ratios. In-batch candidates use padded word trigrams and union-find.
Context queries fetch only matched nearby partners of undecided candidates and
compute their full degrees. Exact names are checked again inside the commit lock before creating an entity
(D-068).

### 5.3 Links (`links.py`)

| Type | Rule | Weight |
|---|---|---|
| `temporal` | units within ±`time_window_hours` (24) of each other's event date (`COALESCE(occurred_start, mentioned_at, …)`), both directions, cap `MAX_TEMPORAL_LINKS_PER_UNIT = 20` per unit by weight | `max(0.3, 1 − Δh/24)` |
| `semantic` | atomic: top-k (50) ANN neighbours of matching fact type with cosine ≥ `semantic_link_min_similarity` (0.7), plus within-batch pairs. Streaming: one final top-20 ANN pass over committed document IDs (including recovered IDs). Probes are grouped by fact type and use custom plans to select partial HNSW indexes (D-067) | similarity |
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
  embedding, and Phase 1 entity candidate and temporal neighbour reads run without
  locks. Atomic retains also probe semantic neighbours in Phase 1. Streaming
  skips both Phase 1 ANN and within-part cosine matrices, deferring semantic
  links to the final document-wide pass (D-067). Phase 2 (document/chunk upsert, units, unit_entities, links, entity stats)
  runs inside `PgStore::with_bank_commit` (doc 02 §5) — one committer per bank at a time,
  across processes. Inside it, re-read the document's `content_hash` and
  `updated_at` together under a row lock; if either moved, return `Error::Replan` and re-plan (≤ 3 times, then fail the
  operation as retryable). Fact deletions and independent chunk replacements
  advance the document version in the same bank transaction, so a stale plan
  cannot return deleted IDs. Fact UUIDs, row projections, label tags, text
  signals and graph candidates are prepared before acquiring the lock.
  Entities resolved in Phase 1 but pruned meanwhile are re-created inside the
  lock (replaces `bulk_reassert_entities`), using PostgreSQL case folding for
  exact identity. A single statement returns existing and newly created IDs.
  A fresh lookup handles an external writer winning a unique conflict
  (D-068). Temporal probes use disjoint date-precedence branches and bounded
  ascending/descending index scans, merging the nearest candidates by distance
  and ID. Undated batches skip the query. Custom plans handle variable-size
  exclusions. In a synthetic PostgreSQL 18 benchmark (120,000 densely dated
  facts, 100 probes), this reduced median execution time from 3,432 ms to
  11.5 ms with identical 2,000 results. On a synthetic 20,000-chunk document,
  pruning one obsolete identity took 0.013 ms versus 1,688 ms with a generic
  survivor-exclusion plan. Link insertion uses shared typed column arrays.
  Retained IDs and first-mention dates are read by chunk, and fuzzy entity
  probes project only scoring fields. Phase 3 joins committed seed IDs
  directly to stored embeddings, with bounded batches and brief link-write
  transactions. A queued refresh failure propagates to the worker for retry;
  the durable checkpoint stores the ANN similarity threshold and committed IDs
  so a completed document can replay without resolving its extraction profile
  or source content. Legacy checkpoints fall back to the existing recovery
  path. The operation cannot complete while an ANN refresh is pending.
  Direct retain logs post-commit refresh failures and returns its durable facts
  (D-067).
- `retain_max_concurrent` (4) semaphore still bounds concurrent DB phases per process.
- A retain whose bank was deleted meanwhile aborts before writing
  (`assert_job_bank_alive_on_pool`).

## 6. Documents: replace, delta, append

- When every item omits `document_id`, all items share one generated document ID.
  In a mixed batch, each item without an ID gets its own generated ID.
- **Replace** (default) on existing document: if `attempts_delta_retain` (bank allows,
  same retain params), run **delta retain** (§6.1); otherwise delete old units/chunks/links
  (invalidating dependent observations, doc 08 §7) and reprocess.
- Document row: `original_text` stored unless a contributing item disables
  `store_document_text`. Disabled chunk text is stored as an empty string;
  chunk hashes still identify real source text. Retaining unchanged content
  updates the stored text when the policy changes. `content_hash`; `retain_params` jsonb (context, metadata, tags, observation_scopes,
  strategy, timestamp) used by reprocess and delta comparison. The document row
  stores the union of document and item tags.

### 6.1 Delta retain (`_try_delta_retain` L4219, `_classify_chunk_diff` L4200)

Chunk the new body the same way, hash chunks, compare with stored chunk hashes:
unchanged → keep facts/entities/links; changed/new → extract and store; removed → delete
their units and invalidate dependent observations. Single-item metadata and tag changes
update retained facts in place. Visibility changes invalidate observations that reference
the affected facts so consolidation can refresh them. Unchanged chunks keep their original `mentioned_at`
(`_PriorChunkDates`). Concurrent writers: the commit runs under the per-bank lock (§5.4)
and re-checks the document version (`content_hash` and `updated_at`); a moved version means re-plan. This replaces
Python's `_chunks_moved_since_plan` recheck.

### 6.2 Reprocess

`POST /documents/{id}/reprocess` re-extracts the stored `original_text` with current bank
config (new mission etc.); no re-upload.

### 6.3 Append (`update_mode=append`)

Append requires an explicit document ID and enabled document-text storage.
Both synchronous and queued submission validate these conditions.

Body = stored body ⧺ new content (`append_document_body`, `join_document_parts`, JSON
arrays merged by `merge_json_array_parts`), guarded by `assert_append_extends_stored_body`
(refuse truncation). Keep stored chunks, re-cut only the last stored chunk with the new tail
(`_frozen_append_chunks`). Planning loads the prefix hashes and at most the final two
chunk texts. If these do not establish a trustworthy tail boundary, re-chunk the
combined body (D-066). Concurrent appends: two appends to one document serialize at
the commit lock (§5.4); the second sees the first's `content_hash`, re-plans its body from
the new stored text and commits. A queued operation that exhausts the bounded re-plan
budget defers with capped jittered backoff and a separate deferral counter, preserving
its ordinary retry allowance (doc 10, D-031).

## 7. Outputs & side effects

- `RetainResponse { success, bank_id, items_count, async, operation_id(s), usage }`.
- `processed_content_tokens` is the sum of source and caller-context tokens for
  chunks actually extracted during delta retention or checkpoint recovery.
  Ordinary full submissions, including replacements without matching chunks
  or documents with legacy missing chunk hashes, return `None` (bill the
  submitted content); a mixed batch containing a full submission also returns
  `None`.
- Document history event (`_record_retain_event`, `engine/document_history.py`) [P1].
- Metric `hindsight.retain.documents.total{outcome}` incl. `no_facts` (doc 16).
- Consolidation trigger: enqueue/merge a `consolidation` operation for the bank (doc 08 §3).

## 8. Tests

- Unit: chunking golden set; lenient parser table tests (port cases from
  `tests/test_fact_extraction*.py`, `test_input_robustness.py`); entity scoring table tests;
  temporal link weights; augment text.
- PostgreSQL 18 integration tests use a loopback Rig fixture and deterministic embeddings.
  They exercise extraction repair, fact and graph writes, metadata delta, concurrent
  append, reprocess, single- and multi-item checkpoint recovery, stale checkpoint
  rejection, Unicode entity identity and partner degree, temporal date precedence,
  FIFO claim ordering, disabled source-text storage, recovered deletion-only
  consolidation, semantic refresh replay, shared-metadata budget accounting
  and oversized shared-payload rejection.
  Regression cases cover sparse dirty windows, prior-date prompt and normalization
  parity, explicit/unset append dates, delta and recovery token counts, ANN failure
  followed by retry without extraction, and oversized provider replies.
  Additional regressions cover ordered results from unordered requests,
  exact tail pruning, dense temporal top-k parity with ties and exclusions,
  concurrent fact deletion, input validation before writes, deleted banks
  and operations, shared payloads across distinct items, and concurrent
  entity identity insertion.
- Run the ignored retain integrations with `HINDSIGHT_STORAGE_TEST_URL` pointing at a
  disposable PostgreSQL 18 with pgvector and
  `cargo test --locked -p hs-engine --test retain -- --ignored`.
- System stories: `test_01_retain_and_recall`, `test_05_fact_types`, `test_06_tag_filtering`,
  `test_07_temporal`, and every `*retain*`/`*document*` story (doc 17).

## 9. Measurements after the Recall and Reflect slices

Retain shares the engine's bounded CPU worker pool with Recall and Reflect.
Large document plans move their existing input and database projections to that
pool, and large decoded model responses retain their memory-budget reservations
while parsing and normalizing on a worker. Entity resolution and within-batch
cosine scoring also use the shared pool. The short-input paths remain inline.

Entity planning interns unique exact spellings before the bank lock, associates
each fact with canonical-name indices, and lets PostgreSQL resolve the final
identity using its own case folding. Fuzzy scoring prepares fact context lazily
and skips overlap work for candidates with an unconditional perfect lexical
score. Delta planning frees retained chunk text unless it is needed for a
pending storage write or a dirty neighbor's extraction prompt. Context tokens
are counted only for extracted items. Recovery parameters retain their exact
checkpoint representation and are reused within replans.

The extraction prompt records its content interval so recursive length retries
reuse the same metadata, date, and neighbor sections. The finite uncustomized
extraction schemas and system prompts share a process-wide cache. Customized
profiles retain request-local preparation. Prose chunking collects contiguous
byte intervals, with the existing trimming, Unicode width and recursive
separators, and materializes owned chunk text only at emission. The prepared
fact parameters are encoded before the bank lock, with PostgreSQL-resolved
entity arrays appended inside the transaction. Final semantic refreshes use
the exact descriptor persisted by the commit and avoid collecting document IDs
for atomic refreshes.

| Release experiment | Baseline | Candidate | Decision |
|---|---:|---:|---|
| Plan 390 kB, 118 chunks | 4.16 ms | 5.09 ms | Bounded worker |
| Same plan, current-thread scheduler delay | 4.17 ms | 12.2 µs | Bounded worker |
| Plan 2.34 MB, 706 chunks | 27.46 ms | 29.44 ms | Bounded worker |
| Same plan, scheduler delay | 27.46 ms | 12.6 µs | Bounded worker |
| Normalize 266 kB, 2,000 facts | 4.69 ms | 4.71 ms | Bounded worker |
| Same normalization, scheduler delay | 4.69 ms | 10 µs | Bounded worker |
| Normalize 1.06 MB, 8,000 facts | 16.93 ms | 16.32 ms | Bounded worker |
| Same normalization, borrowed raw JSON row projection | 16.93 ms | 19.46 ms | Keep eager envelope parsing |
| 2,000 concise uncustomized prompt preparations | 21.77 ms | 9.79 µs | Shared immutable prompts |
| 2,000 verbose uncustomized prompt preparations | 21.03 ms | 12.50 µs | Shared immutable prompts |
| 5.5 MB prose, 7,693 chunks | 4.19 ms | 3.27 ms | Emit owned text from intervals |
| Same prose, borrowed slices only | 4.19 ms | 2.96 ms | Avoid extending borrowed lifetimes through all of planning |
| PostgreSQL 18.7, 100 chunks, replace projection | 1.10 ms | 1.68 ms | Keep existing separate typed reads |
| PostgreSQL 18.7, 1,000 chunks, append projection | 6.40 ms | 12.72 ms | Keep existing separate typed reads |
| PostgreSQL 18.7, 1,000 facts, time inside bank lock | 79.71 ms / 101.83 ms | 68.68 ms / 61.57 ms | Preencode invariant arguments |
| PostgreSQL 18.7, 3,000 facts, time inside bank lock | 257.46 ms / 296.00 ms | 361.65 ms / 278.30 ms | Large database timings varied between trials |
| 12 independent document extractions, delayed loopback model | 282.64 ms | 80.62 ms | Keep ordered document processing |

The snapshot experiment uses one statement with separate JSON aggregates for
the chunks and grouped retained units. It preserves document contents, source
text projection, orphaned unit IDs and ordered per-chunk fact IDs, but is
slower on medium and large documents. The existing commit-time version
guard is retained. Borrowed raw response rows matched normalized facts on
the fixture but took longer than full envelope parsing. The owned prose
interval path avoids copying into a temporary accumulation buffer; retaining
borrowed slices beyond that point would save about 0.32 ms on the large
fixture while complicating chunk ownership.

The fact-write experiment runs actual inserts with 384-dimensional embeddings,
checks persisted text and vectors, and rolls the transaction back between
trials. The two independent runs both reduced the lock duration for 1,000
facts. Small and 3,000-fact runs varied with database execution time. Preparing
invariant arguments before the lock removes their encoding from the serialized
transaction; actual end-to-end gains depend on contention and database cost.

A bounded extraction-only prototype consumed twelve independently completed
document responses in order and matched the sequential facts and usage.
It does not establish end-to-end retain parity: later document dates and graph
construction depend on preceding committed fact counts and state, and
speculative model calls could consume usage after an earlier document fails.
The production document coordinator retains its ordered behavior.

These are medians of alternating release trials. The worker experiments assert
identical chunk identities, hashes, fingerprints, fact normalization, and
source order. The prompt cache compares the exact rendered prompts and
schemas. The prose experiment compares each returned chunk to the eager
implementation. No extraction schema, checkpoint fingerprint format,
chunk boundary, provider contract, or persisted identity changes were required.
