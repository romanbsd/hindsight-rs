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
bank config for that scope (`_config_for_scope`). Glob matching with `globset`.
`observation_scope_limits`: per-scope observation caps (`_effective_scope_limit`).

## 4. One batch (`_process_memory_batch`)

1. Drop source facts deleted meanwhile (`_filter_live_source_memories`).
2. **Related observations — one query per batch** (doc 18 A4). Python runs a full
   `recall_async` per fact (`_find_related_observations`: interleave fusion, no
   cross-encoder, `max_tokens` 512). Rust: one statement
   `unnest($fact_ids, $embeddings, $tsqueries)` + `LATERAL` semantic top-k and BM25 top-k
   over `fact_type='observation'` rows matching the scope's tags (`all_strict`, as Python —
   it's a cross-scope leak guard), then interleave per fact in Rust (semantic #1 first, so
   the near-duplicate twin is always shown), pack to 512 tokens per fact, and one
   source-fact fetch for the union (budgets `consolidation_source_facts_max_tokens` /
   `_per_observation`). Graph and temporal arms are dropped here. Parity test: same
   observation sets as the Python recall path on a fixture bank (order may differ only
   within interleave ties).
3. **Triage** (if `consolidation_use_decision_model` and a decision model is configured;
   P1): decision model decides per fact `repeats existing O` (attach as evidence),
   `momentary` (skip), or "needs LLM". Only the rest go to the LLM.
4. **LLM call**: prompt from `prompts.py` (mission = `observations_mission` or
   `_DEFAULT_MISSION`, language rule, `_RULES`), facts and observations with short ids
   `F1…`/`O1…` and times in one format (`_prompt_time`, "stated after" marks). Response
   schema built per batch (`_build_fact_response_model`: fact ids and effect enums pinned):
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
   updates (one per observation, all citing facts merged), deletes (`ends`), skips. Port this
   function with its tests — it encodes many model-error repairs (missing fact_ids,
   invented observation ids, older-fact-as-earlier-state notes).
6. **Review hook** (P1): `OperationValidator.filter_consolidation_actions` (doc 13).
7. **Embed** new/updated texts in one embedder call.
8. **Dedup** (`consolidation_dedup_threshold` 0.97, Postgres): new/updated observation with
   cosine ≥ threshold to an in-scope one → focused 1:1 LLM "merge or keep" decision
   (`_dedup_adjudicate`) → fold into the twin.
9. **Apply** inside `PgStore::with_bank_commit` (doc 02 §5), one transaction per batch:
   history snapshot, update/create/delete, `source_memory_ids`, `proof_count`,
   `search_vector` (text only), mark facts `consolidated_at = now()`. Inside the lock,
   compare the `updated_at` of the batch's source facts and of the observations it read
   against what was read in step 2; facts edited meanwhile are left for the next round
   (Python's `_sources_changed_since_read`, #4831); if a read observation changed (a
   curation edit), re-run this batch once, else leave its facts for the next round.

## 5. Invalidation on delete / edit

Deleting or editing a fact (doc 14) removes it from observations' `source_memory_ids`;
observations left with no sources are deleted; edited facts get `consolidated_at = NULL`
so they are reconsolidated. Port from `engine/memories/pg/consolidation.py` + `writes.py`.

## 6. Read endpoints

`GET /observations/tree`, `GET /observations/scopes` (scopes + counts),
`GET /memories/{id}/history` for observations — `observation_tree.py`. P1.

## 7. Tests

- Port unit tests for `to_actions`, scope resolution, globs, strategies
  (`tests/test_consolidation*.py`, `test_observation_scopes*.py`).
- MockLlm integration: retain 3 facts → consolidate → 1 observation with proof_count 3;
  contradiction → update with earlier-state note; `ends` → delete.
- System stories: `*observation*`, `*consolidation*` (doc 17).
