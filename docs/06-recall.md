# 06 — Recall (TEMPR) (`hs-engine::recall`)

Phase W2. The retrieval arms live in store group A5; fusion, ranking, packing, and response assembly live in the engine. Depends on docs 02 and 04.

Python references: `hindsight-docs/docs/developer/retrieval.md` (architecture prose),
`docs/developer/api/recall.mdx` (every request field — the contract),
`engine/memory_engine.py::recall_async` (L10071) and `_search_with_retries` (L10622, steps
1–6), `_resolve_thinking_budget` (L1937), `engine/search/{retrieval,fusion,reranking,
recall_boost,decision_reranker,bm25_term_selection,tag_resolution,tracer,trace,types}.py`,
`engine/memories/pg/{recall,link_expansion}.py`, `engine/query_analyzer.py`,
`engine/fact_budget.py`, `engine/source_facts.py`.

## 1. Request → internal parameters

`RecallRequest` fields: see doc 00 / openapi. Resolve:
- `types` default `[world, experience, observation]`; `prefer_observations` default from bank
  config `recall_prefer_observations`. Resolve observation preference and decision-model
  prune/dedup overrides with the other request parameters.
- `thinking_budget` (candidate pool size) from `budget` (default `mid`):
  `recall_budget_function = fixed` → low/mid/high = 100/300/1000 (bank-configurable);
  `adaptive` → `round(max_tokens × {0.025, 0.075, 0.25})` clamped to [20, 2000].
- `query_timestamp` → `now` for recency and its civil date for date parsing (default: UTC wall clock).
  Inferred day boundaries use UTC, matching the reference. Truncate the query to
  `recall_max_query_tokens` (500) before model or SQL calls. Removed `opinion` fact types are ignored.
- `temporal_window` given → use it, skip date extraction. Else run the query date parser
  (doc 04 §4) unless the bank disabled temporal search.
- Query with no word characters → empty result (not an error); blank query → 422.
- `tags` and `tag_groups` both present → 422. Fuzzy tag leaves (`resolve:"fuzzy"`) resolve
  to bank tags with trigram similarity ≥ 0.45 first (`tag_resolution.py`). An exact
  case-insensitive match wins, namespaces must match, and AND/exact scopes preserve their
  original Boolean structure. Reject vocabularies above 5,000 or exact expansions above 32
  branches. Rust uses Unicode lowercase for matching (D-081). Compile the exact index
  once per request, build namespace-specific trigrams on the first exact-match miss
  in each namespace, and cache repeated fuzzy lookups. Resolve exact scopes
  incrementally and reject a Cartesian expansion above the scope cap immediately.
- `min_scores.reranker` with a rank-only reranker (decision model / typesafe) → 400.
  The model registry shares normalized provider selection with the request validator.

## 2. Pipeline (port `_search_with_retries` step by step)

```
1   embed query (Embedder::embed_query)                     ┐ concurrently with
1b  date window (text2date or temporal_window)              ┘
2   retrieval, all fact types in parallel (tokio::join!):
      a. semantic + BM25   — ONE SQL query, UNION ALL per fact type (store A5)
      b. graph             — link expansion from semantic seeds (needs a's seeds)
      c. temporal          — one batched pool query and one neighbor query per active round
                             when a window exists
    optional per-source cap (recall_max_candidates_per_source, 0 = off)
3   fuse: RRF k=60 (default) or interleave (reranking = "interleave")
4   trim to reranker_max_candidates (300, or per-budget override) keeping
    strategy-boosted candidates (`trim_merged_candidates`); precompute boost factors,
    select the reranker head from the merged arm candidates before sorting with stable
    score, RRF and first-seen tie breaking; interleave without boosts directly truncates
    the fused order. Rerank with the
    configured Reranker / DecisionModel; rrf/interleave skip the reranker.
    Local reranker cost is the main CPU cost here; cross-request batching, an int8 model
    and per-budget caps are measure-first (doc 18 B4, doc 04 §2)
4.5 combined scoring (boosts, §4)
4.9 min_scores.reranker / min_scores.final floors
4.8 prefer_observations: drop raw facts that are sources of a returned observation
5   truncate to thinking_budget × 2
5.5 fetch chunks for top results (include.chunks), own token budget (default 8192),
    last chunk truncated (not dropped) with `truncated: true`; chunk returned only if its
    DOCUMENT passes the tag filter
6   token packing of facts (§5)
7   hydrate: entities (include.entities, default on), source facts (include.source_facts,
    own budget 4096, -1 = unlimited, sets `source_facts_truncated`), attachments — one
    bulk relation projection after ranking. The ID-only arms use an initial typed
    ranking projection before ranking. Mark packed results and independently ranked
    chunks with separate hydration roles. Read current observation source memberships
    in the same SQL statement, stream response-role rows, fetch text and metadata only
    for result and provenance facts, and fetch entity identities
    and fact attachments only for result facts. For large bounded provenance requests
    the first query transfers source text before source metadata selection. Fetch
    only missing fact fields for the selected sources, retaining their text and
    identity from the first projection. The store returns the provenance selection
    with the hydrated units. Result-only hydration uses a direct ID lookup without
    membership expansion. Reuse relation lookups across overlapping observation
    memberships using the same membership expansion as hydration roles.
    Hydrate unique chunks in the same statement for small
    requests or in ordered, budget-limited batches within a read-only repeatable-read
    transaction for large requests. Budgets and the final result visibility check are
    applied in Rust (D-055, doc 18 A12).
8   assemble RecallResponse (+ trace when trace=true)
```

Steps run per request in one task; arms run concurrently on separate pool connections. Retry
transient retrieval database errors at most twice with bounded backoff (D-079). The
request cancellation token cancels pending recall work. Local rerank and date models initialize lazily.

## 3. Retrieval arms

### 3.1 Semantic + BM25 (`retrieve_semantic_bm25_combined_sql`)

- One statement: for each fact type, a semantic subquery `ORDER BY embedding <=> $q LIMIT
  $limit` filtered by `bank_id`, `fact_type = '<lit>'` (literal so the partial HNSW index is
  used), tag clause, optional `created_after/before` on `updated_at`, and
  `1 - (embedding <=> $q) >= min_semantic` (default `semantic_min_similarity` 0.3); UNION ALL
  a BM25 subquery `ts_rank_cd(search_vector, query) ... WHERE search_vector @@ query`,
  `>= min_keyword` when set. BM25 half omitted if the query has no word chars or text search
  disabled.
- `SET LOCAL hnsw.ef_search` / iterative scan sized for the query (doc 02 §3.2) inside a
  transaction.
- tsquery: port `tokenize_query` + `bm25_term_selection.py` (drops very common terms using
  `pg_stats` most-common-elements) and joins with ` | `.
- Also returns graph seeds: semantic rows with similarity ≥ `graph_seed_min_similarity`
  (0.3), max `GRAPH_SEED_LIMIT = 20`.
- When the per-source cap is positive, limit each keyword arm by that cap and each
  semantic arm by the larger of the cap and the required graph seed count, always
  bounded by the original retrieval budget. Retain the original ANN tuning and apply
  the global per-source cap after retrieval (D-079).

### 3.2 Graph (`link_expansion.py::LinkExpansionRetriever`)

Two independent bounded queries for three signals (D-079):
- **entity**: candidates sharing entities with seeds via `unit_entities` self-join, LATERAL
  cap `link_expansion_per_entity_limit` (200) per entity; score `tanh(0.5 × shared_count)`.
- **semantic**: precomputed `memory_links` of type `semantic` in **both** directions
  (seed→unit and unit→seed), excluding seeds, same `fact_type`; score = `MAX(weight)` per
  unit, top `$limit` by `(score DESC, id)`.
- **causal**: `causes/caused_by/enables/prevents` links, **forward only**
  (`from_unit_id = ANY(seeds)` → `to_unit_id`), same `fact_type`; score = **raw `weight`**
  (max per unit via `DISTINCT ON (id) … ORDER BY id, weight DESC`), `LIMIT $limit`.
  **No `+1.0` boost**: the module docstring of `link_expansion.py` (line 16) says
  "weight + 1.0", but it is stale — the SQL (`ops_postgresql.py::build_semantic_causal_cte`,
  L1137–1196) returns `ml.weight` unchanged and the merge step adds it as-is ("link weight,
  already ∈ [0, 1]"). Port the SQL, not the docstring.
Per candidate: `score = tanh(0.5·entity_count) + max(semantic) + max(causal)` ∈ [0, 3]
(additive, so convergent evidence ranks higher); sort desc, keep top `budget`; store as
`activation`. Golden test: a candidate reached only by a causal link of weight 0.8 gets
activation 0.8. Observations traverse source facts → shared entities → connected source facts → observations
using indexed LATERAL posting limits per entity and per-source GIN probes (#3857).
Apply the posting limit before excluding seed sources, preserving the candidate set.
Score observations by aggregating the unique connected-source GIN matches directly.
Select the bounded semantic and causal edge sets independently with ordered `LIMIT`
queries before adding their scores. Preserve the semantic score/ID order and causal ID order.
The global optional source cap bounds each completed graph arm after all signals are merged.
Direct semantic/causal
edges continue to use observation IDs. Timeout
`link_expansion_timeout` (10 s) → drop the entity signal, keep the rest. Apply tag filtering
in SQL and the in-memory tag check afterwards (`filter_results_by_tag_groups`).

### 3.3 Temporal (`retrieve_temporal_combined_sql`)

Candidates whose known dates fall in the window or whose occurred span overlaps it,
with semantic similarity ≥ `temporal_semantic_min_similarity` (0.1). Per fact type, ANN
selects 60 candidates and picks 10 entry points spread over eight equal time buckets
(`_select_with_temporal_coverage`, round-robin by similarity tier). Expand through
forward temporal and causal links, ten neighbors per source, batches of 20, at most five
iterations. Batch the initial pools and each neighbor round across active fact types,
keeping an independent frontier and budget per type. Order returned pool score ties
by ID (D-079). Propagate parent activation × weight × 0.7 with causal multipliers 2.0 for
causes/caused_by and 1.5 for enables/prevents. Keep the strongest path per target, take
max(proximity, propagated activation), and continue above 0.2. Apply the optional source
cap after each fact type's traversal finishes, preserving the full traversal budget.
Measure-first (doc 18 B2): replace the stored-link hop with a
range scan over `(bank_id, fact_type, COALESCE(occurred_start, mentioned_at, occurred_end))`
±`time_window_hours` from each entry point, weight `max(0.3, 1 − Δh/24)` — same result
without stored links. Keep the stored-link SQL until the W2 gate decides. `temporal_proximity` per row (`_row_proximity`): 1.0 inside window
or overlapping span; else linear decay to 0 at half the window length from the nearest edge.

## 4. Fusion & scoring

- **RRF**: `score(d) = Σ_arms 1/(60 + rank)`, arms in order semantic, bm25, graph, temporal;
  keep per-arm rank and raw `semantic`/`keyword` scores; merge field gaps from other arms'
  copies (`_merge_retrieval`). Stable sort by score desc (ties: first-seen order).
- **Interleave**: round-robin across arms, dedup (`interleave_fusion`).
- **Reranker score**: normalised to [0,1] (doc 04 §2). Passthrough reranker: score =
  `1 − 0.9 × rrf_rank/(n−1)`. The reranker reports typed score semantics (relevance,
  rank or passthrough) independently of its provider name.
- **Combined** (`apply_combined_scoring`):
  ```
  recency   = linear: clamp(1 − age_days/365, 0.1, 1.0)   (exponential: 0.5^(age/90); none: 0.5)
              age from occurred_start | mentioned_at | occurred_end; future → 1.0;
              coarse date (span = one calendar month or year, up to one day short): age from END,
              capped at 0.5
  temporal  = temporal_proximity or 0.5
  proof     = clamp(0.5 + ln(proof_count)/10, 0, 1) for proof_count ≥ 1, else 0.5
  final     = reranker × (1 + 0.2(recency−0.5)) × (1 + 0.2(temporal−0.5)) × (1 + 0.1(proof−0.5))
  ```
  Recency alpha, decay function, linear window, and half-life are server configurable
  (doc 01). Temporal and proof alphas are fixed as in the reference. Strategy boosts
  `low/medium/high` divide the arm rank by 2/4/8 before the candidate cap. After a
  neural rerank, add 0.05/0.2/0.5 × divisor/(divisor + rank − 1); temporal keeps the
  full additive boost. Interleave and passthrough skip the additive boost; interleave
  and decision ranking also skip combined temporal and recency calculations.
- Decision-model ranking (doc 04 §3): pointwise questions from
  `decision_rerank_interface.py`, optional `prune`/`dedup` (`request.rerank` or bank config);
  `scores.reranker = null` in output. Decision ranking preserves the rank order and
  skips the combined boosts. Dedup asks at most 100 pairs, same fact type and date,
  whose embeddings have cosine similarity ≥ 0.65. Fetch only IDs and vectors for this
  step. First exclude candidates with no compatible fact type and date partner,
  treating missing dates as wildcards within the same type. In large pruned pools,
  apply this eligibility check to positive-ranked survivors; smaller pools use the
  metadata of all candidates while ranking runs. Precompute dates and compute each
  squared vector norm lazily at its first compatible comparison. Compare pairs on
  a bounded blocking worker. Known-date pools of at least 512 candidates group
  comparisons by fact type and date, preserving earlier-rank pair priority. Undated
  candidates retain wildcard date comparisons. For prune-enabled pools of at least
  1,024 candidates, fetch vectors only for positive-ranked survivors after ranking,
  and skip the fetch when fewer than two survive. Smaller and unpruned pools overlap
  vector retrieval with ranking. Prepare capped document prefixes once and reuse them
  in the relevance and repeat questions. It greedily keeps the higher-ranked
  non-repeated candidate. Configured fallback uses the primary cross-encoder (D-062, D-064).

## 5. Token packing (`fact_budget.py`)

Walk results in score order; count tokens of `text` only (o200k, doc 01 tokens module);
include if it fits the remaining `max_tokens`, **skip** (not stop) if it does not; if
nothing fit, return the top result whole (over budget). `max_tokens = 0` → no facts
(chunks may still be returned). Represent packed facts by their positions in the
ranked candidate list and skip nonempty text counting after the budget is exhausted.
For facts and the shared provenance budget, count only up to the remaining budget.
Tokenizer-safe prefix cuts can establish that an oversized text cannot fit; fall back
to the full exact count if a prefix cannot establish that bound. Per-observation
provenance budgets cache exact counts up to the full per-observation budget and
cache an over-budget outcome for a fact that cannot fit any observation. Charge
shared facts independently for each observation. When ranked fact text exceeds
256 KiB, move the owned ranking pool to a blocking worker sharing the bounded
engine CPU semaphore with decision deduplication, Retain and Reflect. The worker returns the pool
and the same selection mask. Short requests and zero-budget packing run inline.
Chunk packing obtains the retained UTF-8 prefix and its token count in one operation;
the final truncated chunk consumes the remaining chunk budget.
When chunks are requested and the ranking pool exceeds 16 candidates, the initial
ranking projection reads chunk IDs and byte lengths without transferring chunk text.
Use ordered batch retrieval when more than 16 distinct known chunks exceed both
256 KiB and 16 bytes per requested chunk token, or when observations reference more
than 64 distinct sources outside the ranked pool. Small payloads use the single
statement. The common chunk consumer lazily enumerates unique IDs in ranked root
and observation-source order. Batched chunk rows transfer text as typed columns with JSON only for attachment metadata. Batches start at 16 chunks and grow to at most 256 as
needed, stopping when the token budget is exhausted. The estimates only select the query strategy;
the read-only snapshot preserves current observation memberships and document
visibility across the bounded queries.

Use selective provenance payload hydration when a finite shared budget is accompanied by
more than `max(128, max_tokens / 16)` distinct ranked source IDs, or a per-observation
budget has an observation with more than `max(128, max_tokens_per_observation / 16)`
source references. The first projection carries text only for source-only facts;
select against current visible memberships, then hydrate the missing fact fields for selected source-only rows
within the same read-only repeatable-read transaction, retaining existing text and identity. Chunk selection retains its
independent budget. When packed observations have at least 64 source references
duplicating another packed root or an earlier source reference, materialize unique
members and reuse their entity and attachment lookups across result roots. These
ranking-stage estimates choose the query paths; storage visibility and memberships
are evaluated from the actual response rows.

## 6. Response

`RecallResult` fields as in openapi; `scores {final, reranker, semantic, keyword}`;
`proof_count` always for observations; `source_fact_ids` only with include.source_facts;
`entities` map `{canonical_name → {entity_id, canonical_name, observations}}`; `chunks`
map `{chunk_id → {id, text, chunk_index, truncated}}`. Entity summaries now live in
mental models, so entity-state observations are empty, as in the pinned reference.
Observation source IDs are returned in full when requested. Per-observation source
budgets override the global budget and duplicate source text is returned once. Facts
and chunks resolve stored attachment metadata, including observation attachments inherited
from source facts. Fact attachment lookups join referenced document/attachment
identifiers, and chunk lookups extract marker IDs once, retaining the exact substring
lookup for unusual IDs containing the marker prefix. Identical inherited short IDs
are ordered by document and hash before identifier deduplication (D-080).
Trace returns a compact phase timing summary; full `SearchTrace` is P1
(D-080).

## 7. Crates

Nothing new: `sqlx`, `pgvector`, `futures`/`tokio`. The engine forwards the existing
local-model, CUDA and Vertex AI features to `hs-models`. Pure-Rust fusion, scoring, packing and temporal coverage selection live in `hs-engine::recall::rank`; model orchestration and repeat-pair selection live in `hs-engine::recall::decision`.

## 8. Tests

- Unit (port tables from Python tests `test_reranking*.py`, `test_fusion*.py`,
  `test_recall_boost*.py`, `test_fact_budget*.py`, `test_temporal_coverage*.py`):
  recency/coarse-date cases, proof norm, RRF ties, token packing skip/top-one rule.
- Integration on PG18: four arms, fuzzy visibility, stage score floors, graph traversal
  through observation sources, separate chunk and provenance budgets, and decision ranking
  with a loopback provider. The native date story also runs with the pinned cached weights.
  Check partial HNSW index eligibility with EXPLAIN, early-cap retrieval head parity
  (including a cap smaller than the graph seed head), batched temporal pool and neighbor
  parity, shared-chunk hydration with distinct result roles, partial top-K stable
  selection, indexed observation posting parity, identical bounded and inline
  chunk packing, and reused capped decision document prefixes.
- System stories: `test_01_retain_and_recall`, `test_06_tag_filtering`,
  `test_07_temporal`, recall `min_scores`/`include` stories (doc 17).

## 9. Local measurements

Release-mode measurements on an isolated PostgreSQL 18 database with 3,600 synthetic
facts (1,200 per fact type, 384-dimensional embeddings, partial HNSW indexes and
stored links). Database timings are medians of 20 warmed, alternating paired runs.

| Optimization | Baseline | Changed | Decision |
|---|---:|---:|---|
| Early semantic and keyword caps (25 per arm; original budget 300) | 22.136 ms | 19.797 ms | Adopt; fetched rows drop from 1,800 to 150 |
| Graph edge batching across fact types | 22.457 ms | 55.549 ms | Keep concurrent per-type queries |
| Shared token accounting (1,200 mixed-text chunks, budget 8,192) | 8.565 ms | 4.298 ms | Adopt |

The final regression run reproduced the improvements (30.373 → 26.800 ms for early
caps and 7.283 → 3.713 ms for token accounting).

The temporal and cap parity fixture runs with a small dataset in integration tests.
For the larger timing comparison set `HINDSIGHT_RECALL_BENCH_ROWS=1200` and run
`cargo test --release -p hs-store --test storage temporal_batch_and_capped_recall_match_individual_arms -- --ignored --nocapture`
against the isolated database. For token accounting run
`cargo test --release -p hs-core chunk_budget_benchmark -- --ignored --nocapture`.
These measurements characterize the local synthetic workloads. The graph batching
experiment was removed after measurement.

Second-pass measurements use the same paired timing method. The ranking fixture
contains repeated keys to compare stable boosted top-K selection with a full sort.
The observation fixture uses 20,000 source facts, 4,000 observations and three
high-fanout entities. The chunk fixture uses 600 distinct chunks, shared observation
sources, document-tag filtering, an 8,192-token budget and either one or 400 repeats
of mixed-language text in each chunk.

| Optimization | Baseline | Changed | Decision |
|---|---:|---:|---|
| Boosted trim, 1,200 → 300 candidates | 0.122 ms | 0.026 ms | Adopt |
| Boosted trim, 12,000 → 300 candidates | 1.385 ms | 0.211 ms | Adopt |
| Indexed observation postings | 13.271 ms | 2.525 ms | Adopt |
| Ranking projection + response, long chunks | 32.590 ms | 6.543 ms | Adopt bounded hydration; three chunks retained |
| Ranking projection + response, short chunks | 13.543 ms | 14.294 ms | Use the single-statement path; size hints add a small cost |

Forcing bounded retrieval on the short-chunk workload increased hydration from
10.304 to 22.003 ms. The selected-path benchmark includes the ranking-stage chunk
size hints, which avoid the repeated query cost for the short workload. Direct
long-chunk hydration measured 73.093 → 5.338 ms with bounded retrieval. The benchmarks
assert stable candidate ordering, equal graph scores and equal chunk payloads after
token packing. Reproduce them with:

```sh
cargo test --release -p hs-engine --lib partial_trim_benchmark -- --ignored --nocapture
HINDSIGHT_GRAPH_BENCH_ROWS=20000 cargo test --release -p hs-store --lib observation_posting_limit_matches_window_rank -- --ignored --nocapture
HINDSIGHT_CHUNK_BENCH_ROWS=600 cargo test --release -p hs-store --test storage budgeted_chunk_hydration_matches_single_statement -- --ignored --nocapture
HINDSIGHT_CHUNK_BENCH_ROWS=600 HINDSIGHT_CHUNK_BENCH_REPEATS=1 cargo test --release -p hs-store --test storage budgeted_chunk_hydration_matches_single_statement -- --ignored --nocapture
```

Third-pass measurements compare the preceding implementation with direct top-K
selection, aggregation of the existing GIN matches, indexed attachment references,
and grouping known-date decision vectors. The fusion fixture contains 24,000
arm rows and 12,000 unique candidates; the attachment fixture contains 100
documents, 10,000 attachments, 100 source facts and 50 observations.

| Optimization | Baseline | Changed |
|---|---:|---:|
| Fusion + top-K, unboosted | 1.754 ms | 1.365 ms |
| Fusion + top-K, boosted | 1.872 ms | 1.366 ms |
| Observation scoring from indexed GIN matches, 20,000 source facts | 2.621 ms | 2.409 ms |
| Indexed fact attachments | 586.930 ms | 90.635 ms |
| Indexed fact and chunk attachments | 692.140 ms | 104.683 ms |
| Known-date repeat pairs, 1,200 candidates | 0.591 ms | 0.260 ms |
| Known-date repeat pairs, 3,000 candidates | 2.889 ms | 0.656 ms |

All these changes passed result or pair-order parity. Grouping is selected only
for larger pools with known dates: wildcard-date and small pools retain the linear
path. For prune-enabled pools of at least 1,024 candidates, vector transfer is
deferred until ranking identifies the survivors. With 384-dimensional vectors and a
simulated 25 ms rank call, fetching 120 of 1,200 vectors reduced the database read
from 2.263 to 0.361 ms, and rank plus fetch went from 27.771 to 28.161 ms.
Fetching 300 of 3,000 vectors reduced the read from 5.345 to 0.744 ms while rank
plus fetch went from 27.680 to 29.530 ms. The smaller database reads and 90% fewer
transferred vectors justify the latency trade-off on large pruned pools; smaller
pools retain concurrent fetching.

```sh
cargo test --release -p hs-engine --lib fused_top_k_benchmark -- --ignored --nocapture
HINDSIGHT_GRAPH_BENCH_ROWS=20000 cargo test --release -p hs-store --lib observation_posting_limit_matches_window_rank -- --ignored --nocapture
HINDSIGHT_ATTACHMENT_BENCH_DOCS=100 cargo test --release -p hs-store --lib indexed_attachments_match_scan -- --ignored --nocapture
cargo test --release -p hs-engine --lib grouped_repeat_pairs_benchmark -- --ignored --nocapture
HINDSIGHT_VECTOR_BENCH_ROWS=3000 cargo test --release -p hs-store --test storage decision_vector_fetch_survivors_match_full_fetch -- --ignored --nocapture
```

Fourth-pass measurements use the same release-mode paired, warmed local fixtures.
The source payload fixture uses 1,200 sources with 8 KiB metadata and eight
observations sharing them. Shared-relation measurements use 100 documents,
10,000 attachment records, and 50 additional observations each citing 40 of the
same sources. The graph fixture has 20,000 targets, forward and reverse semantic
links, two causal links per target, and tag filtering.

| Optimization | Baseline | Changed |
|---|---:|---:|
| Capped counting, 300 long oversized texts | 18.055 ms | 0.297 ms |
| Capped counting, 300 short texts | 0.061 ms | 0.061 ms |
| Decision eligibility and pair selection, 3,000 distinct dates (no vectors needed) | 1.469 ms | 0.349 ms |
| Decision eligibility and pair selection, 3,000 candidates, 10% eligible | 7.302 ms | 5.409 ms |
| Eligibility and pair selection, 3,000 dense same-date candidates | 1.178 ms | 1.433 ms |
| Vector fetch, 3,000 → 300 eligible IDs | 5.661 ms | 0.745 ms |
| Selective provenance, 1,208 → 105 full payloads | 17.968 ms | 7.335 ms |
| Shared observation relations | 246.387 ms | 46.757 ms |
| Graph edge top-K, cap 25 | 118.795 ms | 112.148 ms |
| Graph edge top-K, cap 300 | 115.323 ms | 114.594 ms |
| Graph edge top-K, cap 1,000 | 109.307 ms | 103.678 ms |

Date eligibility adds a small metadata-check cost for dense pools where all
embeddings are useful, and avoids transfer and comparison work for incompatible
candidates. Vector timings measure the database read with the same 90% reduction
in IDs, independent of the eligibility computation. Capped counting falls back
to the exact count for text without a proven cut (an unbroken 8 KiB string
measured 291.710 → 289.664 ms per 300 texts). All five alternatives passed
result or pair-order parity. Edge top-K has modest measured gains while using
direct ordered limits with the same tie order.

```sh
cargo test --release -p hs-core --lib capped_count_benchmark -- --ignored --nocapture
cargo test --release -p hs-engine --lib eligible_vector_benchmark -- --ignored --nocapture
HINDSIGHT_SOURCE_BENCH_ROWS=1200 cargo test --release -p hs-store --lib selected_source_payloads_match_full_hydration -- --ignored --nocapture
HINDSIGHT_ATTACHMENT_BENCH_DOCS=100 cargo test --release -p hs-store --lib indexed_attachments_match_scan -- --ignored --nocapture
HINDSIGHT_EDGE_BENCH_ROWS=20000 cargo test --release -p hs-store --lib graph_edge_top_k_matches_window -- --ignored --nocapture
HINDSIGHT_VECTOR_BENCH_ROWS=3000 cargo test --release -p hs-store --test storage decision_vector_fetch_survivors_match_full_fetch -- --ignored --nocapture
```

Fifth-pass release measurements compare the preceding paths with direct result
and selected-source reads, lazy vector norms, typed chunk batches, and streamed
ranking rows. The final root-only comparison uses a single bank-qualified
`id=ANY` lookup; an intermediate grouped-ID query was slower for 1,200 payloads.
The metadata fixture has 1,200 sources with 8 KiB metadata. The chunk fixture has
160 distinct long chunks and 240 ranking rows. The eager-norm baseline initializes
the same norm cache before visiting pairs.

| Optimization | Baseline | Changed | Decision |
|---|---:|---:|---|
| Selected-source followup, 1,200 sources | 2.789 ms | 2.372 ms | Adopt |
| Root hydration, 25 results | 1.440 ms | 1.183 ms | Adopt direct lookup |
| Root hydration, 300 results | 7.810 ms | 6.964 ms | Adopt direct lookup |
| Root hydration, 1,200 results | 24.686 ms | 20.851 ms | Adopt direct lookup |
| Lazy norms, 3,000 dense candidates | 0.883 ms | 0.107 ms | Adopt; 26 norms computed |
| Lazy norms, 3,000 wildcard-date candidates | 6.255 ms | 5.746 ms | Adopt |
| Typed chunk batch, 160 distinct chunks | 46.612 ms | 42.928 ms | Adopt |
| Streamed ranking projection, 240 rows, no hints | 9.376 ms | 8.920 ms | Adopt; avoid retaining raw rows |
| Streamed ranking projection, 240 rows, hints | 20.369 ms | 20.150 ms | Adopt |
| GIN observation visibility inside probe, unrestricted | 10.585 ms | 73.667 ms | Keep aggregation-first |
| GIN observation visibility inside probe, restrictive tags | 5.727 ms | 45.883 ms | Keep aggregation-first |

Moving visibility into each GIN probe passed result parity, but repeatedly
evaluating scope predicates was substantially slower than aggregating match IDs
and joining the visible observations. Keep the aggregation-first production
query and the alternative in tests.

The executor fixture runs four concurrent fact packing requests on one Tokio
executor thread, with two blocking worker permits. Short-text requests remained
at 0.006 ms combined; long unbroken-text requests went from 239.768 to 120.261 ms.
The median of the maximum heartbeat gaps fell from 239.782 to 3.071 ms in the long-text case.
Packing results matched the previous selection in all cases. Blocking work holds
a permit until completion, including if its waiting request is cancelled.

```sh
cargo test --release -p hs-engine --lib lazy_norm_benchmark -- --ignored --nocapture
cargo test --release -p hs-engine --lib concurrent_pack_benchmark -- --ignored --nocapture
HINDSIGHT_SOURCE_BENCH_ROWS=1200 cargo test --release -p hs-store --lib selected_source_payloads_match_full_hydration -- --ignored --nocapture
HINDSIGHT_PROJECTION_BENCH_DOCS=160 cargo test --release -p hs-store --lib typed_chunk_and_streamed_rank_projections_match -- --ignored --nocapture
HINDSIGHT_GRAPH_BENCH_ROWS=20000 cargo test --release -p hs-store --lib observation_posting_limit_matches_window_rank -- --ignored --nocapture
```
