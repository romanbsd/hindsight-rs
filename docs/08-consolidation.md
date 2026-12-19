# 08 — Consolidation & observations (`hs-engine::consolidation`)

Phase W3. Two agents: (a) job driver (selection, scopes, strategies, batching, locking,
rounds), (b) LLM batch call + answer→actions + apply (create/update/delete/dedup/history).
Depends on 02 (A6), 03, 04, 06 (`_find_related_observations` uses recall).

Python references: `hindsight-docs/docs/developer/observations.mdx` (behaviour),
`engine/consolidation/consolidator.py` (4.5k LOC; entry `run_consolidation_job` L1922 →
`_run_consolidation_job` L1990 → `_process_memory_batch` L2849 →
`_consolidate_batch_with_llm` L4158), `consolidation/prompts.py` (**verbatim**),
`consolidation/triage.py` (decision-model triage), `engine/memories/pg/consolidation.py`
(SQL), `engine/observation_tree.py` (observations tree/scopes endpoints).

## 1. What an observation is

A `memory_units` row with `fact_type='observation'`: text, embedding, `source_memory_ids`
(evidence), `proof_count`, tags = the consolidation scope's tags, temporal bounds
aggregated from sources (`_aggregate_source_fields`: min start / max end / max mentioned),
optional "earlier states" notes appended in brackets (`_with_earlier_states`, at most
`_MAX_EARLIER_STATES`). Each rewrite stores a pre-update snapshot in `observation_history`
(cap `observation_history_max_entries` 50) when `enable_observation_history`.

## 2. Triggering

- After each retain (if `enable_observations` and `enable_auto_consolidation`, both default
  true): enqueue a `consolidation` operation for the bank, **coalesced** — one pending op per
  bank; extra triggers merge into it (doc 10 serialization key).
- `POST /banks/{id}/consolidate` (`caller_requested=true`: drains the backlog even if auto
  is off).
- Reconciler every `consolidation_reconcile_interval_seconds` (300): enqueue for banks
  returned by `public.banks_needing_consolidation()` (crash recovery).

## 3. Job driver

```
config = resolve_full_config(bank)
loop rounds (each ≤ consolidation_max_memories_per_round = 100 facts):
    rows = unconsolidated facts (consolidated_at IS NULL AND consolidation_failed_at IS NULL,
           fact_type in world/experience), oldest first, fair across groups (_fair_group_slice),
           optionally restricted to requested observation_scopes
    group rows by write scope (§3.1) and by batch key (_consolidation_batch_key)
    for each group, up to consolidation_llm_parallelism (4) concurrently:
        groups whose write-scope sets intersect never run at the same time (in-process
        scheduler; Python's per-scope advisory locks are replaced, doc 18 A3 — the job is
        already single per bank via its serialization key)
        split into LLM batches of consolidation_llm_batch_size (8)
        _process_memory_batch (§4)
    if backlog remains → re-queue a follow-up op carrying pending_refresh_tags
    (persisted in the op row so a crash doesn't lose them)
final round: trigger mental-model refreshes (refresh_after_consolidation, doc 09)
             for models whose tag scope intersects pending_refresh_tags
webhooks: consolidation.consolidating / consolidation.refreshing_mental_models /
          consolidation.completed
```

Wall timeout `consolidation_wall_timeout` (7200 s); failed batches retried
`consolidation_max_attempts` (3); provider outages (`_classify_batch_failure`) retried
`consolidation_max_outage_retries` (5) with backoff, then facts marked
`consolidation_failed_at`.

### 3.1 Scopes

Per-fact `observation_scopes` (set at retain; default from `default_observation_scopes`):
`combined` (default — one scope = the fact's full tag set), `per_tag` (one scope per tag),
`all_combinations`, `shared` (one global untagged scope), or explicit `[[tags…]…]` with
`*` globs matched against the fact's own tags (`_expand_scope_globs`). Port
`_resolve_obs_tags_list` / `_resolve_write_scopes` exactly.

### 3.2 Consolidation strategies & scope limits (P1)

`consolidation_strategies`: ordered list of `{scopes:[{tags:[globs], tags_match: all|exact}],
…settings}`; first strategy whose pattern claims the scope wins; its settings overlay the
bank config for that scope (`_config_for_scope`). Glob matching with compiled `glob` patterns (D-085).
`observation_scope_limits`: per-scope observation caps (`_effective_scope_limit`).

## 4. One batch (`_process_memory_batch`)

1. Check the source IDs, versions and pending state before model work (`_filter_live_source_memories`).
2. **Related observations — one query per batch** (doc 18 A4). Python runs a full
   `recall_async` per fact (`_find_related_observations`: interleave fusion, no
   cross-encoder, `max_tokens` 512). Rust: one statement
   `unnest($fact_ids, $embeddings, $tsqueries)` + `LATERAL` semantic top-k and BM25 top-k
   over `fact_type='observation'` rows matching the scope's tags (`all_strict`, as Python —
   it's a cross-scope leak guard), then interleave per fact in Rust (semantic #1 first, so
   the near-duplicate twin is always shown), pack to 512 tokens per fact, and one
   narrow source-evidence fetch for the union (budgets `consolidation_source_facts_max_tokens` /
   `_per_observation`). Query-role embeddings are batched and reused by text across scope
   passes and replans within a 16 MiB accounted query cache. Identical text
   within the same scope pass shares its ranked search and token packing (D-032).
   Small finite source budgets use tokenizer-safe prefixes to reject
   oversized evidence, hydrating complete text when a prefix cannot prove rejection.
   Graph and temporal arms are dropped here. Parity test: same
   semantic/keyword candidate sets as the corresponding recall arms on a fixture bank.
   D-032 records the omitted graph/temporal arms, native keyword projection and
   explicit empty-scope visibility.
3. **Triage** (if `consolidation_use_decision_model` and a decision model is configured;
   P1): decision model decides per fact `repeats existing O` (attach as evidence),
   `momentary` (skip), or "needs LLM". Only the rest go to the LLM.
4. **LLM call**: prompt from `prompts.py` (mission = `observations_mission` or
   `_DEFAULT_MISSION`, language rule, `_RULES`), facts and observations with short ids
   `F1…`/`O1…` and times in one format (`_prompt_time`, "stated after" marks). Response
   schema cached by batch size and strictness (`_build_fact_response_model`: fact ids
   and effect enums pinned):
   ```
   {facts: [{fact_id, about, kind: momentary|lasting,
             existing: [{observation_id, observation_about, effect: unrelated|repeats|changes|ends,
                         observation_text, text}],
             new: [string], adds: yes|no}]}
   ```
   One re-ask on schema miss or incomplete answers (`_call_with_one_reask`,
   `_IncompleteAnswerError`).
5. **Answer → actions** in `consolidation::normalize` (doc 18 A9)
   (`_FactBatchResponse.with_real_ids` + `to_actions`): creates,
   updates (one per observation, all citing facts merged, including `ends` rewrites),
   explicit top-level deletes, and skips. Port this
   function with its tests — it encodes many model-error repairs (missing fact_ids,
   invented observation ids, older-fact-as-earlier-state notes).
6. **Review hook** (P1): `OperationValidator.filter_consolidation_actions` (doc 13).
7. **Embed** new/updated texts in one embedder call.
8. **Dedup** (`consolidation_dedup_threshold` 0.97, Postgres): new/updated observation with
   cosine ≥ threshold to an in-scope one → focused 1:1 LLM "merge or keep" decision
   (`_dedup_adjudicate`) → fold into the twin. All probes share a LATERAL statement.
   Independent twins are adjudicated with at most four concurrent calls using the
   shared model permits. Competing writes for one twin follow action order and
   keep first-merge ownership (D-085).
9. **Apply** inside `PgStore::with_bank_commit` (doc 02 §5), one transaction per batch:
   history snapshot, update/create/delete, `source_memory_ids`, `proof_count`,
   `search_vector` (text only), mark facts `consolidated_at = now()`. Inside the lock,
   compare the `updated_at` of the batch's source facts and of the observations it read
   against what was read in step 2; facts edited meanwhile are left for the next round
   (Python's `_sources_changed_since_read`, #4831); if a read observation changed (a
   curation edit), re-run this batch once, else leave its facts for the next round.
   Check remaining exact-scope capacity again under the bank lock before creates,
   and replan if a concurrent writer filled the scope (D-085). Distinct observation
   rewrites, history snapshots, history trimming, inserts and proof counts use batch
   statements within the same transaction.

## 5. Invalidation on delete / edit

Deleting or editing a fact removes every stale observation citing that fact and
resets `consolidated_at` on its surviving sources so they are reconsolidated. The
pinned reference invalidates the entire observation because its text may depend
on the removed evidence. Tag-only changes that preserve resolved write scopes
retain their observations (D-085). Port from `engine/memories/pg/consolidation.py` + `writes.py`.

## 6. Read endpoints

`GET /observations/tree`, `GET /observations/scopes` (scopes + counts),
`GET /memories/{id}/history` for observations — `observation_tree.py`. P1.

## 7. Tests

- Port unit tests for `to_actions`, scope resolution, globs, strategies
  (`tests/test_consolidation*.py`, `test_observation_scopes*.py`).
- MockLlm integration: retain 3 facts → consolidate → 1 observation with proof_count 3;
  contradiction → update with earlier-state note; `ends` → rewrite; explicit delete → retire.
- System stories: `*observation*`, `*consolidation*` (doc 17).

## 8. Implementation

The engine exposes `submit_consolidation`, `run_queued_consolidation` and
`reconcile_consolidations`. Retain already queues the former task type under
its bank commit lock. Explicit requests coalesce with pending work, and an
older queued task without a serialization key participates in the same
bank-scoped FIFO. Successful rounds checkpoint their response alongside the
follow-up operation or final refresh/event tasks. Actual worker polling, the
HTTP trigger, the interval timer and webhook transport are Doc 10–11. An explicit
schema context limits reconciliation to that schema, and an internal unscoped
worker context discovers all schemas.

`hs_core::scopes::write_scopes` is shared with memory edits. It canonicalizes
write-scope sets, expands explicit globs against a fact's tags, drops unmatched
glob-only scopes, preserves intentionally untagged scopes, and bounds fan-out
(D-085). The scheduler chooses fairly from an oldest-first bounded window and
runs mutually nonintersecting write-scope groups concurrently. Larger fivefold
overfetch windows read scheduling headers before hydrating only selected facts.
Resolved scope sets and the four effective strategy overrides are reused within
the round. Within each
scope, a fact-indexed answer is normalized against the exact displayed ID
pool. A malformed answer or missing batch judgment gets a corrective turn and,
if necessary, bisection. Exact same-batch duplicate sentences share their
sources. The final scope stamps source facts only in the observation write
transaction. An edit/deletion invalidates a response, and a changed observation
permits one fresh attempt. `ends` rewrites the observation, whereas the reply's
`deletes` field removes it. The pinned history shape and configured history limits
are applied to rewrites. A semantic twin is adjudicated separately using the
reference dedup prompt. Merged texts differing from their freshly embedded
write text are re-embedded before the bank lock.

The batch search uses PostgreSQL 18 LATERAL semantic and keyword retrieval
(D-032), a per-fact interleave and cached whole-fact token packing, and narrow
observation and evidence projections. Large CPU inputs share immutable rows,
response schemas and per-source serialized evidence. A shared batch index preserves
short IDs through prompt generation, action normalization and evidence merging.
Hydrated source text is released before the model call. A zero related-observation budget
skips retrieval while preserving write deduplication (D-032). Repeated write
embeddings share a document-role round cache with a 16 MiB accounted
input/vector budget, separate from query embeddings (D-085).
The empty write scope is restricted to untagged observations. Limits and
ordered scope strategy overlays apply during prompt construction and writes.
The native Rig completion slot preserves provider errors. Large prompt packing and
response normalization share the engine CPU workers established by the earlier
slices. Exhausted transient failures isolate a fact and increment persisted outage
counts at most once per 30 minutes. Explicit quota-reset replies are propagated
for worker deferral (D-086).
Invalid singleton replies and exhausted outage counts mark the affected facts
failed. The final round queues tag-intersecting mental-model refresh requests
and subscribed lifecycle events through a single ordered batch (D-086).
Observation proof counts are prepared for creates and rewrites before the lock; payloads are
encoded before the bank commit lock and vector-index maintenance is checked
once across the combined write (D-085). Doc 09 owns the full stale/retracted grounding
check and Doc 10 owns dispatch/retry. Decision-model triage, extension review
hooks and the P1 tree/history HTTP endpoints remain assigned to their later
scope. The PostgreSQL integration suite exercises the real Retain → queued
consolidation → observation path with a loopback Rig model.

### Verification

Rust 1.100.1 and PostgreSQL 18.7 pass the default and all-features workspace
suites (205 tests each), plus 106 distinct live database contracts including
22 consolidation integration cases. The latter exercise coalescing, replay,
scoped reconciliation, fair fan-out, overlapping scope serialization and document
embedding reuse, both retrieval arms, capacity limits,
source and observation version races, a concurrent scope-capacity race, atomic
bulk history and proof updates, hidden-twin deduplication, unchanged write
embedding reuse, budgeted shared and empty evidence, explicit evidence merges,
source and document invalidation, provider failures,
large CPU-worker inputs and writes, durable refresh and webhook tasks, and
locked-target and processing-job guard failures. Cached local
and ONNX model query batches match individual query vectors with minimum cosine
1.000000. The reference 50-document embedding and reranker parity checks also pass.
The original global discovery accumulated relation locks across hundreds of
tenants in one transaction. Scoped recovery now queries the requested tenant,
and global discovery uses up to four concurrent scans, releasing relation locks
after each tenant while retaining the reference eligibility and 250 ms DDL skip policy (D-086). The preceding
sequential per-tenant implementation completed a sweep across 440 tables in
3.66 s, with a single-tenant query taking 1.20 ms. The bounded-concurrency
comparison is recorded in §11.

Combined workspace line coverage is 82.44% with the database
contracts, local model parity and nine parity-asserting benchmark fixtures
included. Consolidation-specific modules range from 86.46% to
99.51% line coverage. Full-file percentages include existing logic and the
remaining ignored benchmark helpers.

| Changed module | Line coverage |
|---|---:|
| Core scopes | 94.29% |
| Core token accounting | 75.81% |
| Core prompt helpers | 100.00% |
| Engine consolidation coordinator | 92.70% |
| Engine consolidation batch | 98.06% |
| Engine consolidation LLM | 86.46% |
| Engine consolidation normalization | 92.89% |
| Engine consolidation prompt | 97.97% |
| Engine consolidation scope | 95.29% |
| Engine shared query analysis | 94.94% |
| Store consolidation | 97.15% |
| Store tenant discovery | 99.51% |
| Store observations | 94.71% |
| Store operations | 87.79% |
| Store documents | 93.05% |
| Store banks | 78.06% |
| Store units | 79.50% |
| Store retain | 76.57% |
| Engine recall | 70.36% |
| Engine recall ranking | 77.91% |
| Engine retain | 94.32% |
| Engine retain chunking | 88.14% |
| Engine retain types | 91.73% |
| Embedding interface | 83.33% |
| Embedding coalescer | 76.58% |
| Remote embeddings | 76.62% |
| Local models | 74.61% |

Remaining uncovered branches include malformed or legacy scope encodings,
alternate budget and malformed config variants, database-error guards,
provider output-limit and retry-delay paths, an
observation disappearing from a locked validated target set, and hardware-specific
local model initialization. Global storage discovery and scoped engine
reconciliation are tested, including missing and locked tenant tables. The
unexpected database-error return remains uncovered. The global engine reconciler entry and bank-wide clearing depend on
worker and lifecycle integration in Docs 10 and 15. Uncovered write-encoding
errors require a SQLx encoding failure with otherwise validated typed data.
Event-position, resolved-scope index and missing-vector guards protect invariants
established by the SQL ordinality, scope interning and successful provider output.
The streamed prompt field error is unreachable with the pinned template;
proof-count conversion failure requires more than i32::MAX distinct sources.
The empty embedding guard protects an input excluded by the write-preparation
and merged-text checks. The failure-short-circuit test deliberately avoids
executing later successful judgment branches after the first error.
The token-probe saturating-arithmetic exit protects against unrepresentable
input sizes. The UTF-8 truncation fallback and unrelated previous benchmark
helpers account for other uncovered token-accounting lines. The unresolved
merge-target reset is checked in the action-preparation unit test and uses the
existing tested storage reset operation. Large response parsing and encoded
writes are tested on the shared CPU worker, with the 16 MiB rejection path
bounded by the input guard. Integer conversion
failures require batches too large to represent in the supported process.

## 9. Optimization comparisons

Release-mode comparisons use Rust 1.100.1, PostgreSQL 18.7 with pgvector, and
a loopback OpenAI-compatible provider fixture with 12 ms response latency.
The database fixture contains 2,500 facts and 2,400 observations across 12
scopes. One quarter of its facts contain long multi-sentence evidence.
Each pair alternates execution order over seven trials, discards the
first trial and reports the median. Scope predicates use 20 alternating
measured trials. The backlog index is measured over 20 trials before and after
index creation. Candidate results are compared to the corresponding
baseline results, including selected IDs and text, query vector ordering,
dedup targets, observation proofs, vectors, and history contents.

| Candidate | Workload | Baseline | Candidate | Result |
|---|---|---:|---:|---|
| Scheduling headers then selected fact hydration | 100 of 500 | 2.59 ms | 1.33 ms | Adopt wider overfetch |
| Scheduling headers then selected fact hydration | 500 of 2,500 | 10.19 ms | 3.89 ms | Adopt |
| Query-role embedding batches | 8 queries, 8 vs 1 requests | 29.47 ms | 14.23 ms | Adopt |
| Query-role embedding batches | 32 queries, 32 vs 1 requests | 117.40 ms | 15.44 ms | Adopt |
| One LATERAL statement for dedup probes | 8 probes | 4.93 ms | 2.23 ms | Adopt |
| One LATERAL statement for dedup probes | 32 probes | 21.91 ms | 8.46 ms | Adopt |
| Batched observation history, updates and inserts | 8 updates + 8 inserts | 11.05 ms | 1.97 ms | Adopt |
| Batched observation history, updates and inserts | 32 updates + 32 inserts | 44.49 ms | 3.31 ms | Adopt |
| Evidence prefixes, mixed text sizes | 20 sources, 256 tokens | 0.30 ms | 0.26 ms | Adopt small finite budgets |
| Evidence prefixes, mixed text sizes | 200 sources, 256 tokens | 1.56 ms | 1.08 ms | Adopt |
| Evidence prefixes, short text only | 200 sources, 256 tokens | 0.29 ms | 0.43 ms | Small absolute overhead |
| Evidence prefixes, mixed text sizes | 200 sources, 4,096 tokens | 1.84 ms | 5.03 ms | Full narrow hydration |
| Explicit empty/nonempty scope SQL | 2,400 observations | 0.49 / 0.52 ms | 0.48 / 0.50 ms | Adopt direct predicates |
| Failed-row-excluding pending index | 90% failed backlog, fetch 100 | 0.54 ms | 0.27 ms | Defer index migration |

The scheduling comparison uses a representative fair-selection projection
workload. Production stages reads when the overfetch window exceeds 128
candidates and is larger than the selected round. The engine tests verify
the actual group's ordering and fan-out.
The observation and dedup comparisons use the same validated repository
paths in singleton and batch form. The prefix comparison includes a
tokenizer-safe fallback to complete text. Production uses prefixes for at
least 20 distinct sources at a finite cap of at most 256 tokens. Section 12
covers the specialized zero-budget query and scaled prefixes. For a short-only result set, the extra PostgreSQL projection has a
small latency cost. The 4,096-token case retains direct narrow hydration.
The backlog index reduces latency in a failure-heavy fixture. The existing
baseline index is retained to avoid adding a migration and extra index
maintenance for that workload.

Reproduce the database and provider comparisons with:

```sh
HINDSIGHT_STORAGE_TEST_URL=postgresql://... cargo test --release --locked \
  -p hs-store --test consolidation_bench -- --ignored --nocapture
cargo test --release --locked -p hs-models --test providers \
  benchmark_query_role_batching -- --ignored --nocapture
```

## 10. Second optimization pass

Release comparisons used the same PostgreSQL 18.7 fixture and Rust 1.100.1
as §9. Each DB pair alternated test order across seven trials, discarded the
first and checked IDs, rank order, versions, observation/history contents and
proof counts before comparing medians. The engine comparisons use the same
12 ms loopback fixture for document embeddings, and compare scheduling order,
exact prompt bytes, tolerant parsed answers and safe prefix test results.

| Candidate | Workload | Baseline | Candidate | Result |
|---|---|---:|---:|---|
| Fused candidate search and unique hydration | 32 distinct probes | 109.75 ms | 113.98 ms | Keep staged hydration |
| Fused candidate search and unique hydration | 32 repeated probes | 46.68 ms | 47.98 ms | Keep staged hydration |
| Shared twin projection | 32 distinct probes | 17.53 ms | 20.65 ms | Keep direct batched projection |
| Shared twin projection | 32 repeated probes | 4.41 ms | 4.40 ms | Keep direct batched projection |
| Set-based locked snapshot guard | 8 rows | 181.75 µs | 263.54 µs | Keep current row guard |
| Set-based locked snapshot guard | 500 rows | 749.92 µs | 973.17 µs | Keep current row guard |
| Pre-encoded mixed observation writes, lock-held | 1 rewrite + 1 create | 4.27 ms | 2.87 ms | Adopt |
| Pre-encoded mixed observation writes, lock-held | 32 rewrites + 32 creates | 15.06 ms | 13.14 ms | Adopt |
| Pre-encoded mixed observation writes, lock-held | 128 rewrites + 128 creates | 48.27 ms | 40.46 ms | Adopt |
| Pre-encoded mixed observation writes, total | 128 rewrites + 128 creates | 48.55 ms | 40.91 ms | Adopt |
| Hybrid scheduling head and headers | 8 facts | 1.30 ms | 1.08 ms | Keep existing small-window full read |
| Hybrid scheduling head and headers | 100 of 500 | 3.41 ms | 4.93 ms | Keep staged scheduling |
| Hybrid scheduling head and headers | 500 of 2,500 | 7.55 ms | 11.45 ms | Keep staged scheduling |
| Document-role round cache | 4 distinct batches × 8 | 59.45 ms | 58.36 ms | Adopt |
| Document-role round cache | 4 identical batches × 8 | 59.06 ms | 15.08 ms | Adopt (4 requests → 1) |
| Interned concrete scope scheduling | 300 groups | 96.79 µs | 51.75 µs | Adopt |
| Interned concrete scope scheduling | 3,000 groups | 851.75 µs | 464.83 µs | Adopt |
| Borrowed streaming prompt rows | 128 observations | 883.44 µs | 543.26 µs | Adopt |
| Borrowed streaming prompt rows | 512 observations | 4.13 ms | 2.32 ms | Adopt |
| Borrowed raw-value tolerant answer parser | 512 fact decisions | 1.17 ms | 2.44 ms | Keep existing tolerant parser |
| Count-only safe evidence prefix rejection | 256 tokens | 2.87 µs | 1.66 µs | Adopt |

Smaller search and lock workloads also favored the retained query paths. The
hybrid scheduling candidate's small-bank comparison uses the two-query
baseline. Production already uses a single full projection for small windows.
The write candidate avoids the follow-up proof-count update and performs
index-maintenance checks once. A second run after consolidating the write
paths measured 63.93 → 54.09 ms under the lock for 128 rewrites and 128
creates, again preserving row and history contents. The rejected SQL and
raw-value parser experiments were removed from production.
The retained benchmarks use the existing fixture paths and compare observed
content and order. The model fixture checks distinct query/document roles,
input-to-vector alignment and provider request count. The global discovery
benchmark also verified the original large disposable tenant database.

```sh
cargo test --release --locked -p hs-engine --lib \
  benchmark_document_embedding_reuse -- --ignored --nocapture
cargo test --release --locked -p hs-engine --lib \
  benchmark_integer_scope_scheduling -- --ignored --nocapture
cargo test --release --locked -p hs-engine --lib \
  benchmark_streamed_prompt_rows -- --ignored --nocapture
cargo test --release --locked -p hs-core --lib \
  benchmark_count_only_prefix -- --ignored --nocapture
HINDSIGHT_STORAGE_TEST_URL=postgresql://... cargo test --release --locked \
  -p hs-store --test consolidation_bench benchmark_global_consolidation_discovery \
  -- --ignored --nocapture
```

## 11. Third optimization pass

The direct changes share the fact/observation position index across prompt
rendering, answer normalization and write preparation. Observation creates are
indexed by normalized text, duplicate deletes share one membership set, and
normalization skips scanning observation texts when an answer creates nothing.
Historical notes are parsed once, retain the three lexically newest unique
notes by the existing timestamp representation, and are rendered only once
for each surviving rewrite. Embedding input text stays borrowed, semantic
merges materialize only the final vector, and the two role-specific round
caches each account for at most 16 MiB of inputs and vectors. The prompt's
per-source state combines token accounting, charged status and serialization.
Evidence text is released before the LLM runs. Scope cache lookups borrow raw
tag and scope inputs, and scheduling consumes owned rows. Observation rewrites
share the distinct proof-count helper with inserts, and history and observation
deletions use one statement.

Release comparisons use the same PostgreSQL 18 fixture as §9–10. The
deduplication benchmark uses a Rig-compatible loopback completion provider
with 12 ms response latency, verifies the number of provider requests, and
checks the same decisions in action order. An independent simulated-latency
run gave equivalent relative results.

| Candidate | Workload | Baseline | Candidate | Result |
|---|---|---:|---:|---|
| Independent twin adjudications | 8 distinct twins, Rig loopback | 118.91 ms | 30.36 ms | Adopt |
| Independent twin adjudications | 32 distinct twins, Rig loopback | 476.21 ms | 119.37 ms | Adopt |
| Independent twin adjudications | 32 writes, 16 twins (keep then merge) | 473.67 ms | 120.59 ms | Adopt |
| Share identical retrieval probes | 32 probes, 32 unique | 69.98 ms | 67.52 ms | Adopt |
| Share identical retrieval probes | 8 probes, 2 unique | 19.22 ms | 5.78 ms | Adopt |
| Share identical retrieval probes | 32 probes, 2 unique | 69.71 ms | 5.46 ms | Adopt |
| Share identical retrieval probes | 32 probes, 1 unique | 63.45 ms | 2.93 ms | Adopt |
| Check durable tags during job lock | Repeated scope | 178.54 µs | 110.42 µs | Adopt |
| Check durable tags during job lock | New scope | 144.42 µs | 147.96 µs | Adopt |
| History insert in rewrite statement | 1 rewrite | 1.06 ms | 1.13 ms | Keep separate history statement |
| History insert in rewrite statement | 8 rewrites | 2.08 ms | 2.27 ms | Keep separate history statement |
| History insert in rewrite statement | 32 rewrites | 5.11 ms | 5.39 ms | Keep separate history statement |
| History insert in rewrite statement | 128 rewrites | 15.89 ms | 15.78 ms | Keep separate history statement |
| Stream complete prompt | 8 observations | 17.42 µs | 16.89 µs | Adopt |
| Stream complete prompt | 128 observations | 252.75 µs | 231.15 µs | Adopt |
| Stream complete prompt | 512 observations | 1.04 ms | 0.97 ms | Adopt |
| Concurrent global discovery | 439 tenants, 2 scans | 692.56 ms | 381.73 ms | Use four scans |
| Concurrent global discovery | 439 tenants, 4 scans | 707.85 ms | 174.55 ms | Adopt |
| Concurrent global discovery | 439 tenants, 8 scans | 638.21 ms | 164.89 ms | Use four scans to bound pool pressure |

The SQL comparisons alternated execution order, checked ranked hit identities,
observation text, proof counts and retained history, durable refresh payloads,
and discovered bank sets. The identical-query comparison re-expanded the
ranked hits to every input fact for parity. Production also reuses the packed
candidate lists for equivalent probes. The history experiment retained the
original history contents and cap but regressed typical rewrite batches, so
the separate statements were retained. Full prompt rendering checks exact
output bytes. Four tenant scans gave most of the available improvement while
using half the maximum connections of the eight-scan experiment. All scans
retain the reference eligibility and 250 ms DDL skip policy (D-086).

Retained comparisons can be reproduced with:

```sh
cargo test --release --locked -p hs-engine --lib \
  benchmark_parallel_twin_judgments -- --ignored --nocapture
cargo test --release --locked -p hs-engine --lib \
  benchmark_complete_prompt_streaming -- --ignored --nocapture
HINDSIGHT_STORAGE_TEST_URL=postgresql://... cargo test --release --locked \
  -p hs-store --test consolidation_bench benchmark_consolidation_storage \
  -- --ignored --nocapture
HINDSIGHT_STORAGE_TEST_URL=postgresql://... cargo test --release --locked \
  -p hs-store --lib benchmark_parallel_discovery -- --ignored --nocapture
```

## 12. Fourth optimization pass

Ordinary creates, updates and plain deletes skip merge-only indexes. Completed
prompts and ranking data are released after answer normalization, and the
shared position index is released after preparation. Fact timestamps and
closest-observation labels are streamed into the prompt without intermediate
formatted lists. Zero source-evidence budgets fetch only empty texts, retaining
eligible empty evidence and the original distinct proof count.

The release comparisons use Rust 1.100.1 and a disposable UTF-8 PostgreSQL
18.7 database. Trials alternate order, discard the first run and report
medians. SQL results are the median of three independent trial medians. The packing and worker
comparisons use the final release run.
The source fixture includes long, short, multilingual and unbroken text. The
candidate hydration fixture uses overlapping 32-hit windows with a 512-token
per-query budget. The write tests verify live rows and saved history content.

| Candidate | Workload | Baseline | Candidate | Result |
|---|---|---:|---:|---|
| Scale evidence prefixes | 200 mixed sources, 16 tokens | 2.94 ms | 1.91 ms | Adopt |
| Scale evidence prefixes | 200 mixed sources, 64 tokens | 2.86 ms | 1.93 ms | Adopt |
| Scale evidence prefixes | 200 mixed sources, 256 tokens | 3.14 ms | 2.87 ms | Adopt |
| Scale evidence prefixes | 200 short sources, 16 tokens | 1.49 ms | 1.76 ms | Small absolute overhead |
| Scale evidence prefixes | 200 short sources, 64 tokens | 1.79 ms | 1.81 ms | Comparable |
| Scale evidence prefixes | 200 short sources, 256 tokens | 1.44 ms | 1.44 ms | Comparable |
| Scale evidence prefixes | 32 mixed sources, one unbroken fallback | 5.07 ms | 4.83 ms | Retain full-text fallback |
| Prefix candidate hydration | 32 mixed observations | 1.98 ms | 3.87 ms | Keep direct hydration |
| Prefix candidate hydration | 128 mixed observations | 3.56 ms | 7.15 ms | Keep direct hydration |
| Prefix candidate hydration | 512 mixed observations | 13.65 ms | 18.56 ms | Keep direct hydration |
| Prefix candidate hydration | 384 short observations | 1.51 ms | 3.35 ms | Keep direct hydration |
| Reuse locked snapshot | 1 rewrite | 3.44 ms | 3.20 ms | Adopt |
| Reuse locked snapshot | 8 rewrites | 3.59 ms | 3.35 ms | Adopt |
| Reuse locked snapshot | 32 rewrites | 12.41 ms | 10.63 ms | Adopt |
| Reuse locked snapshot | 128 rewrites | 29.26 ms | 29.18 ms | Comparable |
| Combined bank/job guard | Without tag check | 188.92 µs | 212.13 µs | Keep separate locks |
| Combined bank/job guard | With tag check | 139.75 µs | 104.63 µs | Adopt |
| Stream ranked candidate packing | 32 candidates | 4.56 µs | 4.72 µs | Keep current packing |
| Stream ranked candidate packing | 256 candidates | 33.09 µs | 34.06 µs | Keep current packing |
| Stream ranked candidate packing | 1,024 candidates | 140.07 µs | 146.84 µs | Keep current packing |
| Owned encoding on bounded worker | 4 × 256-byte texts | 65.42 µs | 96.75 µs | Inline |
| Owned encoding on bounded worker | 32 × 64 KiB texts | 1.14 ms | 1.33 ms | Offload large payloads |
| Owned encoding on bounded worker | 128 × 64 KiB texts | 5.80 ms | 6.10 ms | Offload large payloads |
| Executor timer delay while encoding | 128 × 64 KiB texts | 4.83 ms | 1.55 ms | Offload large payloads |

The evidence prefix query now requests `8 * budget + 1024` characters for
eligible finite caps. Safe tokenizer cuts and complete-text fallback still
protect multilingual and long unbroken inputs. Short-only latency differences
are small and variable. Prefix-based candidate hydration required additional
queries and regressed both mixed and short cases, while streaming candidate
packing provided no consistent latency benefit. Their production paths retain
whole-row hydration and the existing packing helper.

The version check, exact-scope capacity check, target membership validation,
deletions and observation writes now share one store commit method (D-085).
Rewrites use the already locked targets only after checking that every target
is in the live snapshot and disjoint from deletions. Standalone observation
updates retain their own validation. The combined tagged processing-job query locks
the bank incarnation before its operation and preserves stale-bank, missing-job
and refresh-tag results (D-086). Tag-free jobs retain the two narrow lock
statements because the fused query regressed in two of the three initial runs.
Snapshot
reuse consistently improved small rewrites, while the 32- and 128-row
comparisons varied across runs. The final isolated rerun measured tagged locks
at 130.63 → 121.71 µs and the experimental tag-free combination at
146.92 → 115.00 µs, confirming the variability of the tag-free path. All
four final snapshot workloads improved in that run, including eight rewrites
at 1.85 → 1.70 ms and 128 rewrites at 12.60 → 12.25 ms. Encoded argument
batches can detach their small identity metadata from the original source rows.
Large preparation uses
the existing bounded worker threshold of 256 KiB, trading modest completion
latency for less executor delay. Existing retain callers continue borrowing
encoded batch metadata.

Reproduce the comparisons with:

```sh
HINDSIGHT_STORAGE_TEST_URL=postgresql://... cargo test --release --locked \
  -p hs-store --test consolidation_bench benchmark_fourth_pass_storage \
  -- --ignored --nocapture
cargo test --release --locked -p hs-engine --lib benchmark_related_packing \
  -- --ignored --nocapture
HINDSIGHT_STORAGE_TEST_URL=postgresql://... cargo test --release --locked \
  -p hs-engine --lib benchmark_write_encoding_worker -- --ignored --nocapture
```
