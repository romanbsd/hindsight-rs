# 06 — Recall (TEMPR) (`hs-engine::recall`)

Phase W2. Two agents: (a) retrieval arms (SQL, store group A5), (b) fusion, ranking, packing,
response assembly (pure Rust, unit-testable on fixtures). Depends on docs 02 and 04.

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
  config `recall_prefer_observations`.
- `thinking_budget` (candidate pool size) from `budget` (default `mid`):
  `recall_budget_function = fixed` → low/mid/high = 100/300/1000 (bank-configurable);
  `adaptive` → `round(max_tokens × {0.025, 0.075, 0.25})` clamped to [20, 2000].
- `query_timestamp` → `now` for recency and anchor for date parsing (default: wall clock).
- `temporal_window` given → use it, skip date extraction. Else run the query date parser
  (doc 04 §4) unless the bank disabled temporal search.
- Query with no word characters → empty result (not an error); blank query → 422.
- `tags` and `tag_groups` both present → 422. Fuzzy tag leaves (`resolve:"fuzzy"`) resolve
  to bank tags with trigram similarity ≥ 0.45 first (`tag_resolution.py`).
- `min_scores.reranker` with a rank-only reranker (decision model / typesafe) → 400.

## 2. Pipeline (port `_search_with_retries` step by step)

```
1   embed query (Embedder::embed_query)                     ┐ concurrently with
1b  date window (text2date or temporal_window)              ┘
2   retrieval, all fact types in parallel (tokio::join!):
      a. semantic + BM25   — ONE SQL query, UNION ALL per fact type (store A5)
      b. graph             — link expansion from semantic seeds (needs a's seeds)
      c. temporal          — only when a window exists
    optional per-source cap (recall_max_candidates_per_source, 0 = off)
3   fuse: RRF k=60 (default) or interleave (reranking = "interleave")
4   trim to reranker_max_candidates (300, or per-budget override) keeping
    strategy-boosted candidates (`trim_merged_candidates`); rerank with the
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
    `PgStore::hydrate_results` query for all of them plus 5.5's chunks (doc 18 A12);
    budgets are applied in Rust on the returned rows
8   assemble RecallResponse (+ trace when trace=true)
```

Steps run per request in one task; arms run concurrently on separate pool connections. Wrap
the whole retrieval in a retry for transient DB errors (`_search_with_retries`).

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

### 3.2 Graph (`link_expansion.py::LinkExpansionRetriever`)

One CTE query, three signals with a `source` column:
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
activation 0.8. Observations traverse through their source facts (#3857). Timeout
`link_expansion_timeout` (10 s) → drop the entity signal, keep the rest. Apply tag filtering
in SQL and the in-memory tag check afterwards (`filter_results_by_tag_groups`).

### 3.3 Temporal (`retrieve_temporal_combined_sql`)

Candidates whose effective date `COALESCE(occurred_start, mentioned_at, occurred_end)`
falls in or near the window, with semantic similarity ≥ `temporal_semantic_min_similarity`
(0.1); pick `limit` entry points spread over the window (`_select_with_temporal_coverage`:
N buckets, round-robin by similarity tier), then spread along `temporal` links
(spreading activation). Measure-first (doc 18 B2): replace the stored-link hop with a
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
  `1 − 0.9 × rrf_rank/(n−1)`.
- **Combined** (`apply_combined_scoring`):
  ```
  recency   = linear: clamp(1 − age_days/365, 0.1, 1.0)   (exponential: 0.5^(age/90); none: 0.5)
              age from occurred_start | mentioned_at | occurred_end; future → 1.0;
              coarse date (span = exactly one calendar month or year ±1 day): age from END,
              capped at 0.5
  temporal  = temporal_proximity or 0.5
  proof     = clamp(0.5 + ln(proof_count)/10, 0, 1) for proof_count ≥ 1, else 0.5
  final     = reranker × (1 + 0.2(recency−0.5)) × (1 + 0.2(temporal−0.5)) × (1 + 0.1(proof−0.5))
  ```
  Alphas and decay function are bank-configurable (`recall_*` fields in doc 01).
  Strategy boosts from `recall_boost.py` (e.g. entity-label / mental-model boosts) — port.
- Decision-model ranking (doc 04 §3): pointwise questions from
  `decision_rerank_interface.py`, optional `prune`/`dedup` (`request.rerank` or bank config);
  `scores.reranker = null` in output.

## 5. Token packing (`fact_budget.py`)

Walk results in score order; count tokens of `text` only (o200k, doc 01 tokens module);
include if it fits the remaining `max_tokens`, **skip** (not stop) if it does not; if
nothing fit, return the top result whole (over budget). `max_tokens = 0` → no facts
(chunks may still be returned).

## 6. Response

`RecallResult` fields as in openapi; `scores {final, reranker, semantic, keyword}`;
`proof_count` always for observations; `source_fact_ids` only with include.source_facts;
`entities` map `{canonical_name → {entity_id, canonical_name, observations}}`; `chunks`
map `{chunk_id → {id, text, chunk_index, truncated}}`. Trace object shape from
`search/trace.py` (`SearchTrace`) — P1, but always record phase timings for logs/metrics.

## 7. Crates

Nothing new: `sqlx`, `pgvector`, `futures`/`tokio`. Pure-Rust parts (RRF, scoring,
packing, temporal coverage selection) live in `hs-engine::recall::rank` with no I/O.

## 8. Tests

- Unit (port tables from Python tests `test_reranking*.py`, `test_fusion*.py`,
  `test_recall_boost*.py`, `test_fact_budget*.py`, `test_temporal_coverage*.py`):
  recency/coarse-date cases, proof norm, RRF ties, token packing skip/top-one rule.
- Integration on PG: each arm returns expected ids for a seeded bank; partial HNSW index
  used (EXPLAIN contains `Index Scan using idx_mu_emb_`).
- System stories: `test_01_retain_and_recall`, `test_06_tag_filtering`,
  `test_07_temporal`, recall `min_scores`/`include` stories (doc 17).
