# 07 — Reflect (`hs-engine::reflect`)

Phase W3. P0 engine entry point `MemoryEngine::reflect`; depends on recall (06),
Rig completion models (03), and store directives and mental models (02). Decision
orchestration and abstain are P1 (D-083); full page-refresh and linked-knowledge
integration are Doc 09 (D-082, D-084).

Python references: `hindsight-docs/docs/developer/api/reflect.mdx` (contract),
`engine/memory_engine.py::reflect_async` (search `async def reflect_async`),
`engine/reflect/agent.py` (`run_reflect_agent` L563, `_run_reflect_agent_inner` L613),
`reflect/tools.py` (tool callbacks), `reflect/tools_schema.py` (tool schemas),
`reflect/prompts.py` (all prompt builders — **port verbatim**), `reflect/models.py`,
`reflect/presentation.py`, `providers/tools_via_schema.py`, `engine/directives/`.

## 1. Contract

`ReflectRequest` / `ReflectResponse`: see openapi (`text`, `abstained`, `based_on`
{memories, mental_models, directives}, `structured_output`, `structured_output_error`,
`usage`, `trace` {tool_calls, llm_calls} when `include.tool_calls`). Defaults: `budget=low`,
`max_tokens=4096` (visible length of the answer, **not** `max_completion_tokens`).

## 2. Inputs assembled before the loop

- Bank profile: name, mission (`reflect_mission` / legacy `mission`), disposition traits
  (skepticism, literalism, empathy 1–5; `bank_disposition_line`).
- Directives: active directives of the bank filtered by request tags
  (`apply_all_directives=true` → ignore tags). Rendered as a section near the top and a
  reminder at the end of the prompt (`build_directives_section`, `build_directives_reminder`).
- Tool availability: `search_mental_models`/`read_mental_models` only if the bank has
  mental models and not `exclude_mental_models`; `search_observations` if observations
  enabled and `observation` ∈ `fact_types`; `recall` if `world`/`experience` ∈ `fact_types`.
- Token limits per tool (`ReflectToolTokenLimits`): request overrides
  `reflect_search_*_max_tokens`, else bank config; `max_context_tokens` (100k default).
- Current date/time in the bank's timezone (`_current_datetime_section`).

## 3. Loop (`_run_reflect_agent_inner`)

```
messages = [system(build_system_prompt_for_tools), user(build_agent_user_prompt)]
for i in 0..max_iterations (base 10 × low 0.5 / mid 1 / high 2, at least 1):
    if budget exhausted / context near limit → break to final synthesis
    choice = (i == 0 && has_mental_models) ? Forced("search_mental_models")
           : Required                                         // any tool incl. done
    call = rig_model.call(request_with_output_schema)         // declared functions, D-045/D-084
    for each call (parallel batch allowed; unique wire ids):
        done → validate (_process_done_tool): answer present, cited ids ⊆ retrieved
               (_with_cited_handles / _cited_ids); else re-ask with _missing_done_answer
        other → execute with timing, cancellation check, append result as user turn
    drop evidence already shown in earlier rounds (_drop_shown_evidence)
    optional decision-model hooks: evidence_is_sufficient → jump to done request;
                                   prune_round → drop irrelevant items
final: if no done → build_done_request_prompt (closing turn asking for done) →
       if still none → build_final_prompt text synthesis (no tools)
       context too big → split_context_history → map (build_chunk_claims_prompt) +
                          reduce (build_reduce_prompt)
post:  over visible length → _rewrite_to_length_budget
       response_schema → _generate_structured_output (second LLM call, strict schema;
       folding it into the `done` call is measure-first, doc 18 B6)
```

Tools (schemas in `tools_schema.py`, names exact):

| Tool | Args | Implementation |
|---|---|---|
| `search_mental_models` | query, max_results | bounded vector/native text rank fusion, scoped batched freshness (D-082, Doc 09) |
| `read_mental_models` | ids, max_tokens | full content |
| `search_observations` | query, max_tokens | recall restricted to `observation`, optionally with source facts |
| `recall` | query, max_tokens, max_chunk_tokens | recall over world+experience (doc 06), `budget` from request |
| `expand` | memory_ids, depth (`chunk`/`document`) | fetch chunk/document text for facts |
| `done` | answer, memory_ids, mental_model_ids, observation_ids, answer_found | finish |

All tool results are rendered as JSON blocks with handles (short ids) the model cites;
`based_on` maps handles back to real ids. Tool errors → `ReflectToolExecutionError`
(fail the request, evidence incomplete) — do not continue silently.

Temperature follows the configured reflect slot for reasoning and answer writing. Map and
structured extraction use 0 when a temperature is configured. Every LLM call has a
`reflect_*` trace scope and epoch-millisecond start time.

## 4. Abstain mode (`abstain=true`)

P1, tracked in D-083. Requires a decision model. Each round's evidence pool is presented to the decision
model (`_pick_round`); if nothing states the answer → `abstained=true`, empty text; else
answer from picked memories only (`build_abstain_answer_system_prompt`,
`build_abstain_answer_prompt`). P1.

## 5. Decision-model orchestration (P1)

`evidence_is_sufficient` (score question) short-circuits the loop; `prune_evidence`
drops low-relevance candidates. Question texts live in `agent.py` / `decision_model.py`
(`evidence_is_sufficient`) — port verbatim.

## 6. Answer-as-document

Mental-model refresh (doc 09) reuses this loop with `answer_as_document=true`. The
reference `done` schema carries a markdown document with headings and blocks, using
the refresh model slot. Canonical document parsing and persistence belong to Doc 09
(D-084).

## 7. Error mapping

`ReflectNoAnswerError` / `ReflectToolCallError` → 500 with message (Python behaviour; check
`api/http.py` reflect handler for the exact status); LLM context overflow
(`_is_context_overflow_error`) → shrink and retry once; cancellation (client disconnect)
→ abort LLM calls via `CancellationToken`.

## 8. Tests

- Scripted Rig-provider loops (Wiremock): immediate done; recall→done; invalid done → re-ask; no done
  after max iterations → final synthesis; parallel tool calls; cited-id filtering.
- Golden system, user, closing and synthesis prompts with/without directives, disposition,
  mission, mental models and document mode, compared with Python-generated snapshots
  (doc 17).
- System stories: `*reflect*` (doc 17).

## 9. Rust implementation notes

- `reflect_wall_timeout` defaults to 300 seconds. The request cancellation token and
  wall deadline bound the entire operation, including nested tools.
- The generated prompt fragments, function declarations and representative Python
  snapshots are checked by `scripts/golden/prompts.py --check`. Bank identity,
  directives, language, disposition and time zone are assembled at request time.
- Rig's response schema carries a named tool's arguments or the free-turn call
  envelope. The engine prepares typed tool definitions, the free schema and
  only the named schemas for tools that can be forced. The 32 uncustomized
  combinations of tool availability and document mode share lazily prepared
  schemas and function declarations. Directive or language customization
  prepares request-specific definitions. The engine replays textual calls and
  results and accepts Rig-decoded native calls (D-084).
- A request's response schema is validated with the maintained `jsonschema` crate
  (external schema retrieval features disabled). Structured extraction remains
  a separate completion. The visible-length budget never becomes a transport cap.
- Directive isolation is part of the store query. Raw source expansion checks
  both memory and document tag visibility. A retrieved page only becomes cited
  evidence after its content has been read. Mental-model search and reads stream a
  narrow page projection through shared token packing. One conditional state
  query checks page eligibility and pending observation work for enabled tools.
  Packed pages use the Doc 09 scoped batched watermark and retraction checks. Expansion reads visible facts and distinct visible source prefixes in a
  read-only repeatable-read snapshot (three statements in the usual document-depth
  case, with full-text completion only when a needed prefix is insufficient).
  The first eight distinct sources per kind and sources up to 1,024 bytes
  receive eager prefixes. Later required prefixes are read in ordered batches
  of eight. Full-text reads can batch up to four eligible sources when the previous
  completion leaves more than half the budget. A needed source of at least
  2 MiB may get one 262,144-character intermediate probe if at most 1,000
  tokens remain and the initial prefix contains a safe tokenizer cut.
  Unproven coverage still requires a complete read in the same snapshot.
  Large sources are excluded from speculative full-text prefetch. Exact counts
  for completely tokenized sources are reused while each full source fits.
  Once all endpoints are known, unused suffixes are discarded before JSON
  projection. The store returns the packed byte ranges from token-budget accounting. Each packed memory holds its eligible
  source keys and text endpoints, and the expansion view exposes only packed text.
  Chunk-depth requests skip document
  text reads (D-082, D-084).
- Reflect resolves configuration and reads the four legacy profile fields
  concurrently, validating the provider before creating a missing bank.
  Nested recall uses the initial resolved configuration and resolved tag/time filter
  with typed fact types. Recall and page search share a request-local query entry
  for embedding and temporal analysis. Identical embedding inputs share one
  successful embedding; temporal analysis
  shares successes (including a genuine absent window) by normalized query and
  anchor day. Failures can be retried, and search results still come from the live
  store. Read calls are validated into their effective arguments, including
  resolved IDs, defaults and clamped limits. Equivalent calls within a native
  batch share execution regardless of their reasoning notes; trace inputs and
  output order are preserved (D-084). Reflect uses recall's fact and source
  projection without constructing
  the unused entity summary, scores or chunk attachment payloads (D-084).
- Evidence presentation moves owned result entries into prompt JSON. Full citation
  payloads are retained for requests with `include.facts`, using typed UUID keys;
  byte-identical repeated chunk, source-fact and expanded document/chunk payloads are represented by
  their already-shown handles; changed text, dates or metadata are replayed
  (D-084). Primary recall and observation rows remain typed until presentation.
  Previously shown rows scan the same UUID-bearing fields without materializing
  their JSON. Identical retrievals grouped within a native batch scan the raw
  UUID-bearing fields once, while each presentation and trace remains ordered.
  Citation maps preserve first-insertion order and the latest page payload.
  Raw tool traces materialize every row when requested. Large
  evidence serialization, reasoning prompt token counting, answer tokenization,
  page/source packing, claim packing and overflow repacking use the shared bounded
  CPU workers (around 256 KiB). Work estimation stops when the threshold is crossed
  and counts full citation payloads and original trace fanout when raw outputs
  are requested. Large prompt framing, history replies and answer UUID scans
  use the same workers. A terminal
  single done call transfers its answer directly. History and presentation
  deduplication state are released before rewrite or structured extraction.
  Schema compilation and output validation use the same bounded workers.
  Customized done schemas reuse prepared declarations and forceable schemas
  for the unaffected tools.
- Oversized retrieval history packs multiple complete entries per JSON block
  using ranges into the owned Rig user messages. Packed evidence keeps its tool
  name, JSON range and verified token cost across map retries. Collection
  entries are serialized a group at a time to limit temporary allocations
  while preserving the same ordering, framing and final tokenizer checks. Reduction prompts
  are rendered and counted once per level, and completed map calls retain only
  their claims, usage, trace and errors. Reasoning instructions count
  toward the context budget; synthesis reserves prompt framing before packing.
  Claim extraction keeps at most four independent Rig completions in flight,
  replenishes finished slots, stops submitting after a failure and restores
  evidence order before reduction. A context rejection repacks and retries only
  the affected group once. If the combined extracted claims exceed the final
  context allowance or the provider rejects their context, up to three bounded
  claim-consolidation levels instruct the model to preserve provenance and
  conflicting claims, reusing successful extraction (D-084). Early reasoning turns include the
  same visible-length guidance as closing synthesis to avoid unnecessary rewrite
  calls, with the hard token check still applied to the final answer (D-084).
- Doc 09 provides scoped mental-model freshness, grouped scope queries and
  batched retraction checks (D-082). Linked knowledge documents and pictures,
  P1 abstain and decision orchestration remain tracked in D-082–D-083.

## 10. First reflect optimization measurements

On PostgreSQL 18, batched source expansion replaces the single fact lookup
plus per-fact document/chunk reads (up to 201 statements for 100 facts) with at
most three statements. A 30 ms delayed query-embedding fixture making three
identical searches dropped from three embeddings (144 ms end to end) to one
(84–87 ms in two runs). Repeated auxiliary evidence in the tokenizer fixture dropped from
1,829 to 19 tokens, while changed auxiliary text is sent again. The generated
function table stores 11 unique schemas for the 22 variant entries and the
pipeline asset decreased from 59,582 to 45,919 bytes.

A temporary 100,000-row, four-bank PostgreSQL 18 freshness fixture measured
2,000 probes at 6.78 ms for `max(updated_at)` and 4.70 ms for the equivalent
indexed latest-row form. The latter is used. An 80-query scoped, 20,000-page,
64-dimensional vector fixture measured 289.31 ms for the existing semantic
arm and 286.04 ms for an ANN shortlist with a second ordering step, with all
80 ranked sets identical. The current query already used HNSW and incremental
sorting, so the shortlist alternative was not adopted. These are synthetic
measurements, and the embedder delay is simulated.

The combined structured-answer experiment (Doc 18 B6) changed prose in three
of four local Qwen4 cases, including a casing difference in extracted items.
Reflect retains separate structured extraction to preserve the answering turn.

## 11. Second reflect optimization measurements

The following fixtures compare the previous first-pass implementation with the
second-pass alternatives. The database measurements use PostgreSQL 18.7 COPY
to a local sink; timings are SQL transfer measurements rather than end-to-end
reflect latency. The remaining measurements isolate model or in-memory work.

| Experiment | Before | After | Result |
|---|---:|---:|---|
| 100 source texts, 282,000 UTF-8 bytes each, 1,000-token probe | 28,200,000 text bytes, 28.32–32.24 ms | 902,400 text bytes, 4.85–5.18 ms | Adopt prefix transfer with tokenizer verification and same-snapshot full-text fallback |
| Same sources, 16,000-token allowance | 28,200,000 text bytes, 18.74–22.30 ms | 1,184,400 text bytes, 3.58–4.63 ms with one completion | Cap each speculative probe at 9,024 characters; the uncapped 129,024-character alternative took 36.25–39.73 ms |
| Page prefix projection, first page full and remaining rows with lengths | 28,200,000 text bytes, 28.32–32.24 ms | 1,175,376 text bytes, 37.06–41.15 ms | Keep full page projection and stream rows into the packer; the extra character-length work regressed transfer time |
| Exact repeated document/chunk expansion, tokenizer fixture | 2,663 tokens | 52 tokens | Adopt already-shown references; changed content and metadata still replay |
| 12 simulated map completions, two 160 ms and ten 20 ms | 346 ms | 185 ms | Adopt four replenished slots, preserving evidence order and draining started calls on failure |
| Three tool result blocks in one retained reasoning turn | 780,269 payload bytes | 390,194 payload bytes | Adopt shared Rig-message ranges; figures exclude allocation overhead and optional raw traces |

The source-prefix projection is speculative: a bounded query transfers eight
characters per token plus look-ahead, up to 9,024 characters per source. The
configured tokenizer proves that the prefix covers the remaining budget before
it is used. A needed source whose prefix cannot prove coverage gets a targeted
full-text read in the same snapshot. A test compares
ordered bounded and full expansion on long multilingual and highly compressible
sources, including a full-text fallback. Streaming page reads preserve the
first-full-page, snippet, omission and visibility rules.

Initial length guidance was measured against local Ollama
`qwen4:35b-a3b-dflash2-nvfp4` with three synthetic schema-constrained questions,
at budgets of 25, 20 and 28 visible tokens. All baseline answers exceeded the
budget (33, 52 and 33 o200k tokens); the guided answers used 23, 12 and 20 tokens
and retained all expected facts. Guided answering therefore avoided the need
for a visible-length rewrite in all three cases. The reasoning prompt now
contains the existing closing-turn length guidance (D-084). This comparison
does not establish provider-independent quality or latency gains.

## 12. Third reflect optimization measurements

| Experiment | Before | After | Result |
|---|---:|---:|---|
| PostgreSQL 18.7, twenty compressible 100,000-byte full-text reads | 20 queries, 4.91–5.95 ms | 5 four-source queries, 3.50–3.81 ms | Adaptive batching after a completion leaves more than half the remaining budget |
| Eight native tool calls with three distinct resolved argument sets | 8 executions | 3 executions | Share reads within the batch, preserve trace order and output |
| Four repeated presentations of a raw traced fixture with 100 large entries | 11.44 ms | 9.00 ms | Borrow raw trace and copy only the prompt projection; avoid 3,104,208 bytes of cloning per turn |
| Large history packing, synthetic debug single-thread executor timer | 327.32 ms timer delay | 3.82 ms timer delay | Use shared bounded CPU workers for payloads over 256 KiB; packed result unchanged |

The store now returns packed byte lengths alongside the source snapshot so the
engine need not repeat tokenization. Rig request and replay history share the
same owned messages. The fixtures isolate transfer, computation and executor
responsiveness individually.

An overflow fixture verifies that a failed map group is split and retried
without replaying its successful sibling, and that large extracted claims are
consolidated before final synthesis. A local Ollama
`qwen4:35b-a3b-dflash2-nvfp4` synthetic conflict fixture compressed 2,234 bytes
of claims to 555 bytes, retaining all six expected facts and five provenance
handles. The direct answer took 14.62 s and consolidation followed by answering
took 42.45 s. Consolidation is therefore conditional on an oversized final
prompt or provider context rejection, with explicit termination on no progress
or exhaustion of the three-level limit. Claim preservation was measured on
this single local model fixture.

## 13. Fourth reflect optimization measurements

| Experiment | Before | After | Result |
|---|---:|---:|---|
| Eight native retrieval calls, distinct reasoning notes and equivalent effective limits | 8 executions | 3 executions | Adopt effective-argument grouping; preserve trace inputs and original per-batch ceiling |
| 320 schema/declaration preparations spanning all 32 static variants, warm cache, release fixture | 19.21 ms | 0.008 ms | Adopt the finite cache; exact declarations, named/free schemas and availability match a fresh build |
| Six repeated presentations, 100 facts of 35,000 bytes each, preallocated equivalent inputs, release fixture | 5.48 ms | 3.53 ms | Adopt lazy typed primary projection and direct UUID scanning; preserve raw traces and citation order |
| PostgreSQL 18, 1 root, median of five runs | 0.446 ms (three reads) | 0.370 ms (one typed union) | Keep scoped batched reads |
| PostgreSQL 18, 20 roots, median of five runs | 1.985 ms | 2.038 ms | Keep scoped batched reads |
| PostgreSQL 18, 100 roots, median of five runs | 8.163 ms | 7.577 ms | Keep scoped batched reads |

The release-mode in-memory fixtures measure isolated preparation and presentation
work. The SQL comparison used a local COPY sink, tagged visible memories, documents
and matching chunks with bounded prefixes. The three-read and typed-union
projections had identical result multisets at all three sizes. The small and
inconsistent timing improvement does not justify the added union projection.

A local Ollama `qwen4:35b-a3b-dflash2-nvfp4` comparison tested an additional
reasoning instruction after two identical already-shown retrievals, using the
normalized recall/done schema and simulated live retrieval. Across two cases,
both variants used one subsequent model call per case. Both answered the
complete-evidence conflict correctly. Both prematurely finished the
missing-owner case without searching for the available owner record. The added
instruction yielded no call-count or answer-quality improvement in these
fixtures, so the existing reasoning loop is retained.


## 14. Fifth reflect optimization measurements

The fifth pass shares context-limit accounting, nested recall filter resolution,
query analysis entries, and reasoning/closing-turn preparation. Owned primary and
source result fields move into their compact JSON projection when citations do not
require a separate copy. Terminal answers move directly out of the done call;
synthesis and replay avoid redundant renderings. The store exposes only packed
source expansion, with source parity tested against independent scoped full reads.

| Experiment | Before | After | Decision |
|---|---:|---:|---|
| 3,528,322-byte history packing, release | 110.22 ms materialized | 166.02 ms borrowed raw JSON | Retain the materialized ordered projection |
| Six auxiliary chunk/document presentations, release | 435.08 ms materialized | 433.79 ms borrowed normalized projection | Retain the simpler materialized projection |
| 8 MiB compressible source, 1,000-token allowance, real PostgreSQL 18.7 release fixture | 15.19 ms full-source oracle | 5.57 ms staged snapshot | Adopt a selective intermediate probe and exact tokenizer verification |
| 512 KiB full-source fallback, release, single-thread Tokio | 329.07 ms snapshot, 320.65 ms maximum timer delay | 198.63 ms snapshot, 10.72 ms maximum timer delay | Adopt bounded worker |
| 512 KiB page tokenization, release, single-thread Tokio | 153.54 ms row fold, 153.62 ms maximum timer delay | 151.62 ms row fold, 13.62 ms maximum timer delay | Adopt bounded worker |

The database fixtures assert byte-identical packed source text and unchanged page
token counts. The large source and page worker timings measure a single release
run against local PostgreSQL, including the connection lease and computation.
The worker permits remain held until CPU work finishes. The initial and full
source paths remain available for inputs whose intermediate probe cannot prove
coverage. The staging fixture includes repeated whitespace and token boundaries;
unbroken whitespace uses the complete fallback.

Against local Ollama `qwen4:35b-a3b-dflash2-nvfp4`, omitting the textual schema
while supplying the same transport schema reduced input tokens across four basic
extraction fixtures from 1,483 to 1,136 (23.4%). All four returned the expected
values, but generation used 130 instead of 91 output tokens. The fifth fixture
used nested fields whose meanings came only from their schema descriptions.
The full prompt returned both exact ISO dates. The shortened prompt placed the
entire answer in both fields. Retain the full textual schema and separate
extraction call to preserve nested schema semantics.


## 15. Sixth reflect optimization measurements

This pass preserves the exact displayed JSON and trace order while scanning
UUIDs once per shared native retrieval result. Ordered citation maps use the
existing locked `indexmap` package. Owned source projections, Rig reply text,
native arguments and directive citations move without duplicating their complete
payloads. Known oversized retries split directly. Large prompt framing, reply
tokenization and answer UUID processing share the bounded CPU scheduling helper.

| Release experiment | Before | After | Decision |
|---|---:|---:|---|
| 40 batches of 100 shared source references, 16,000-token allowance | 6.941 ms | 0.372 ms | Reuse exact complete-source token counts |
| 12 large source buffers after packing, 1,000-token allowance | 13,369,344 bytes retained capacity | 6,799 bytes | Release unused suffixes after packing (mean 8.44 µs compaction) |
| 3,528,322-byte history collection packing | 87.06 ms, 7,043,380 bytes temporary serialized-entry capacity | 78.40 ms, 140,868 bytes | Stream entry serialization, retain ordered materialized parsing |
| PostgreSQL 18.7, 100 long roots, 1,000 tokens | 11.19 ms, 1,722,400 text bytes | 2.23 ms, 137,792 text bytes | Selective initial prefix window |
| PostgreSQL 18.7, 100 long roots, 16,000 tokens | 11.22 ms, 1,942,900 text bytes | 2.46 ms, 358,292 text bytes | Selective initial prefix window |
| PostgreSQL 18.7, 100 short roots, 16,000 tokens | 1.57 ms, 34,400 text bytes | 1.31 ms, 34,400 text bytes | Keep short sources eager |
| PostgreSQL 18.7, 100 medium roots, 16,000 tokens | 4.12 ms, 516,000 text bytes | 2.09 ms, 82,560 text bytes | Selective initial prefix window |
| 100 customized schema preparations, 1 directive | 7.77 ms | 6.00 ms | Reuse prepared non-custom tools |
| 100 customized schema preparations, 8 directives | 8.63 ms | 6.93 ms | Reuse prepared non-custom tools |
| 100 customized schema preparations, 32 directives | 11.64 ms | 9.91 ms | Reuse prepared non-custom tools |

The source and history measurements verify identical byte endpoints and
exact ordered packed groups. Buffer sizes measure the specified live
allocations at the projection/serialization stage, rather than process RSS
or total pipeline peak. The source compaction figure uses five trials; the
paired timing comparisons use seven alternating trials and report medians.

The original eight-source window deferred even short texts and took 6.84 ms
for 100 short roots compared with 2.84 ms eager transfer. The adopted hybrid
also probes texts of at most 1,024 bytes eagerly and bypasses the window entirely
when eight or fewer sources are requested per kind. The short-source workload
then transfers the same bytes with comparable latency. For the long 20-root
fixture at 1,000 tokens, the hybrid transferred 137,792 instead of 344,480
bytes (1.93 versus 2.85 ms). The one-root case remained approximately 1 ms.
All paired PostgreSQL runs used the same tag-scoped repeatable-read snapshot
and asserted equal packed texts in request order. Full-text and intermediate
fallbacks remain tokenizer-verified.

Customized schema comparisons assert byte-identical declarations and equal
free and named turn schemas and instructions. The existing Python golden
prompt fixtures continue checking custom language, directives, and document mode.


## 16. Seventh reflect optimization measurements

Finalization selects cited evidence as soon as reasoning ends and releases the
remaining reasoning messages, tool schemas, prompt state and uncited evidence.
Reverse handles are discarded after answer resolution and the UUID allowlist
after verification. A valid terminal native batch still charges its assistant
reply when calculating the retrieval ceiling. It executes the reads, registers
all evidence and records requested traces without serializing a subsequent
reasoning turn. Rewrites count a candidate only up to the largest token count
that could improve the current answer. Source completion streams rows into the
existing snapshot. An exhausted page read skips worker dispatch for nonempty
omitted pages and still includes empty pages and the first available full page.

Structured extraction prepares the ordered field instructions, full textual
schema, named Rig schema and validator together before reasoning starts. Invalid
schemas fail at request validation, and extraction preparation errors retain the
separate structured-output error. The engine reuses successful plans keyed by
the exact ordered caller schema. A bounded structural estimate precedes serialization; serialized keys are limited to 32 KiB and the cache to
512 KiB of estimated weight with a 4 KiB minimum entry weight (at most 128
entries by weight). Large schemas bypass the cache and use the shared CPU worker.
The limit estimates retained schema data because validator allocation is opaque.

| Release experiment | Before | After | Decision |
|---|---:|---:|---|
| 200 warm structured preparations, one nested field | 5.90 ms | 0.34 ms | Cache successful prepared plans |
| 200 warm structured preparations, eight nested fields | 11.53 ms | 1.64 ms | Cache successful prepared plans |
| 200 warm structured preparations, 32 nested fields | 31.16 ms | 5.72 ms | Cache successful prepared plans |
| 30 presentations of four small pages | 169.50 µs, 1,945 estimated payload bytes | 155.54 µs, 1,337 bytes | Defer full-page projection |
| 30 presentations of eight large pages | 3.28 ms, 3,041,437 estimated payload bytes | 2.12 ms, 1,521,437 bytes | Defer full-page projection |
| First presentation of eight large pages | 116.00 µs, 3,041,437 estimated payload bytes | 119.58 µs, 1,521,437 bytes | Use the same deferred projection, materialize novel rows and raw traces |
| 200 ordinary JSON payload digests (58,862 bytes each) | 36.71 ms | 36.57 ms | Keep direct SHA-256 streaming |
| 200 escape-heavy JSON payload digests (110,027 bytes each) | 76.92 ms | 79.40 ms | Keep direct SHA-256 streaming |
| 200 many-field JSON payload digests (41,891 bytes each) | 34.03 ms | 33.04 ms | Keep direct SHA-256 streaming |
| 200 small JSON payload digests (80 bytes each) | 90.96 µs | 97.50 µs | Keep direct SHA-256 streaming |
| PostgreSQL 18.7, 100 long roots, 1,000 tokens | 1.91 ms, 137,792 B peak | 1.93 ms, 137,792 B peak | Compact sources after packing |
| PostgreSQL 18.7, 100 medium roots, 16,000 tokens | 2.07 ms, 82,560 B peak | 2.10 ms, 82,560 B peak | Compact sources after packing |
| PostgreSQL 18.7, 100 short roots, 16,000 tokens | 1.30 ms, 34,400 B peak | 1.39 ms, 34,400 B peak | Compact sources after packing |
| PostgreSQL 18.7, 20 compressible 250 kB sources, 16,000 tokens | 566.24 ms, 3,036,096 B peak | 602.18 ms, 3,036,096 B peak | Compact sources after packing |

The timings are medians of seven alternating release trials. Digest candidates
produce the same SHA-256 bytes. Page projection preserves byte-identical JSON,
raw traces and latest citations, including UUIDs found in repeated page content.
The payload figure is the pre-presentation worker-size estimate, including the
citation and tool payload. First-time large-page projection pays a modest
materialization cost while repeated full-page reads avoid the extra text copy.
Schema tests preserve ordered field instructions, the named transport schema,
validation and the two distinct classes of schema errors. The PostgreSQL
comparison checks identical transferred bytes and packed text in request order,
including a duplicate root. The peak is the sum of simultaneously retained
source-string capacities in the snapshot during packing. Last-reference
compaction did not reduce this peak in the four fixtures.


## 17. Eighth reflect optimization measurements

A traced result's final presentation transfers owned citations while borrowing
its raw JSON. Terminal mixed batches register visible UUIDs, primary handles,
related aliases and citations without materializing unused prompt projections,
formatting dates or hashing auxiliary payloads. Nonterminal presentations of
one shared native result reuse its normalized auxiliary digests by row order.
Each digest is compared with the latest global presentation, so an intervening
changed chunk or document still causes the earlier payload to be replayed.

Large source-fact/chunk projection and document expansion use the existing
bounded CPU worker pool after estimating the actual projection work. Expansion
estimation accounts for repeated source-prefix and metadata copies. The shared
snapshot reader owns initial, intermediate and full-text completion policy.
Directive text and final answer instructions are prepared once per request,
and synthesis prompts reserve their evidence capacity before appending text.
Answer post-processing bypasses the alias scan for an empty reverse map and
UUID verification for text shorter than a UUID.

Concurrent first use of an identical cacheable schema coalesces preparation
into a single successful plan. Invalid schema, deferred extraction preparation
and worker errors keep their existing error timing; unsuccessful plans are not
cached. Oversized keys still bypass the cache.

Direct page reads of at most four requested IDs retain the eager stream. Longer
reads use one read-only repeatable-read snapshot. The first four requested
positions and contents up to 32 KiB are read eagerly, including empty pages.
Eager results and nonempty omissions after budget exhaustion stream directly to
the consumer. Larger deferred pages are fetched only while the consumer needs
content, up to four initially and then doubling to at most sixteen if further
deferred reads are needed. Missing or invisible IDs and omitted nonempty pages
remain in the requested omission order. Deferred reads cannot observe changes
after the initial scoped query.

| Release experiment | Before | After | Decision |
|---|---:|---:|---|
| Terminal registration, 8 × 3 small results, no raw trace | 732 µs | 182 µs | Register terminal evidence directly |
| Terminal registration, 8 × 3 results, 2,421,870 estimated bytes each, no raw trace | 107.32 ms | 2.03 ms | Register terminal evidence directly |
| Terminal registration, 8 × 3 results, 2,904,142 estimated bytes each, with raw trace | 105.67 ms | 2.19 ms | Keep raw traces and register terminal evidence directly |
| 12 repeated small auxiliary presentations | 300 µs | 142 µs | Reuse grouped normalized digests |
| 12 repeated large auxiliary presentations, 2,421,870 estimated bytes per result | 54.37 ms | 5.77 ms | Reuse grouped normalized digests |
| 12 interleaved changed large auxiliary presentations | 55.17 ms | 10.69 ms | Reuse digests and compare with latest global presentation |
| 40 cold schema caches × 16 concurrent requests, one nested field | 6.68 ms | 1.76 ms | Coalesce concurrent preparation |
| 40 cold schema caches × 16 concurrent requests, 32 nested fields | 48.27 ms | 15.20 ms | Coalesce concurrent preparation |
| PostgreSQL 18.7, 1 long page, 1,000 tokens | 626 µs, 220,500 text bytes | 664 µs, 220,500 bytes | Keep small requests eager |
| PostgreSQL 18.7, 20 long pages, 1,000 tokens | 2.45 ms, 4,410,000 text bytes | 1.73 ms, 882,000 bytes | Demand-driven direct page reads |
| PostgreSQL 18.7, 100 long pages, 1,000 tokens | 10.26 ms, 22,050,000 text bytes | 1.44 ms, 882,000 bytes | Demand-driven direct page reads |
| PostgreSQL 18.7, 20 long pages, 16,000 tokens | 2.63 ms, 4,410,000 text bytes | 1.26 ms, 882,000 bytes | Demand-driven direct page reads |
| PostgreSQL 18.7, 100 medium pages, 16,000 tokens | 1.88 ms, 392,000 text bytes | 2.14 ms, 392,000 bytes | Keep medium pages eager within the snapshot |
| PostgreSQL 18.7, 100 24.5 kB pages, 16,000 tokens | 9.06 ms, 2,450,000 text bytes | 8.76 ms, 2,450,000 bytes | Keep these pages eager within the snapshot |
| PostgreSQL 18.7, 100 49 kB pages, 16,000 tokens | 13.00 ms, 4,900,000 text bytes | 16.34 ms, 4,900,000 bytes | Accept additional reads when a nonzero allowance requires checking every deferred page |
| PostgreSQL 18.7, 4 short pages, 16,000 tokens | 239 µs, 784 text bytes | 245 µs, 784 bytes | Keep small requests eager |
| PostgreSQL 18.7, 100 short pages, 16,000 tokens | 1.16 ms, 19,600 text bytes | 1.32 ms, 19,600 bytes | Keep short pages eager within the snapshot |

These are medians of seven alternating release trials. Presentation tests compare
answer state, citation order and exact rendered JSON including interleaved
updates. Terminal timings exclude retrieval, raw-trace materialization and
provider calls. Schema timings include concurrent lookup and preparation, with
parity assertions outside the measurement. Sixteen distinct prepared plans per
cold wave became one. The page fixtures assert equal returned contents, omissions
and remaining allowance. Text transfer excludes page metadata and protocol
framing. A concurrent update test confirms deferred reads use the original
snapshot.

The initial 1 KiB eager cutoff caused the 100-medium-page workload to take
3.67 ms versus 1.33 ms eager. The adopted 32 KiB cutoff and direct streaming of
eager rows eliminate those deferred reads and limit additional snapshot overhead.
The 49 kB fixture retains a nonzero budget, requiring all content to be checked;
there is no transfer saving and additional round trips cost about 3.34 ms. The
large exhausted-budget case transfers just 4% of the original text, justifying
the hybrid for large reads despite that nonzero-budget trade-off.

## 18. Ninth reflect optimization measurements

Fact UUID visibility uses the same typed scan for fresh, repeated and terminal
rows. Shared, already-materialized memory citations transfer their owned values at
the first presentation, preserving first-write-wins semantics. Page citations
still follow the latest presentation. Recall types and observation source
options are normalized once per reflect request, and cacheable structured
schemas reuse their exact ordered JSON for extraction framing.

Observation source facts stay typed through retrieval. They are compacted for
a novel presentation or raw trace; a grouped unchanged payload can be elided
before compaction. Terminal expansion batches without raw output inspect the
scoped, packed source strings and metadata directly for UUID visibility, and
register only the aliases and requested citations. Document and chunk JSON are
constructed when a model turn or raw trace requires them.

| Release experiment | Baseline | Candidate | Decision |
|---|---:|---:|---|
| Terminal source facts, 32 rows, 479,114 estimated bytes | 121.3 µs | 46.6 µs | Lazy typed projection |
| Novel source facts, same rows | 1.73 ms | 1.75 ms | Lazy typed projection |
| 12 presentations of the same large source facts | 1.99 ms | 1.78 ms | Lazy typed projection |
| Terminal document expansion, 32 roots, 62,000-byte source text | 19.29 ms | 14.62 ms | Register typed source visibility |
| 5,000 group lookups, 4 distinct calls | 320 µs | 977 µs | Keep linear grouping |
| 5,000 group lookups, 100 distinct calls | 68.48 ms | 19.48 ms | Keep linear grouping |
| 5,000 group lookups, 100 calls with 4 distinct values | 4.86 ms | 18.02 ms | Keep linear grouping |
| PostgreSQL 18.7, 4 different fact budgets with a fixed shared ranking snapshot | 20.88 ms | 17.28 ms | Keep independent non-equivalent calls |
| Map assembly, 1.05 MB | 66.7 µs | 411 µs | Keep inline assembly |
| Map assembly, 8.39 MB | 1.45 ms | 1.31 ms | Keep inline assembly |

The source and expansion fixtures compare exact rendered JSON, alias mappings,
UUID visibility and ordered citations. The map assembly experiments compare
identical prompt bytes; at 1.05 MB, scheduler delay was 70 µs inline and 9 µs
with a worker. At 8.39 MB it was 1.46 ms and 22 µs, respectively. Ordinary
prompt assembly is short and moving ownership across the worker boundary adds
latency. Token accounting and packing still use the bounded CPU worker pool.

Two deferred-page prefix strategies were evaluated against the same 100-page,
49 kB, 16,000-token fixture with PostgreSQL 18.7. The current demand-read
strategy took 13.80 ms (11.54 ms eager-stream control). The first safe-prefix
candidate took 17.36 ms (13.26 ms control), and the longer-prefix candidate
took 36.66 ms (10.78 ms control). All returned the same packed pages,
omissions and remaining allowance, but neither eliminated the full reads.
Both candidates were withdrawn.

The fixed-snapshot ranking experiment used 600 facts, identical ranking
parameters, deterministic vectors, RRF, disabled recency and four fact-token
budgets. Each response, including independent packing and hydration, compared
equal. Actual Reflect calls can have different effective adaptive budgets,
ranking timestamps, reranker evaluations and database snapshots. Sharing the
entire ranking would require additional eligibility checks and lifetime
management, so the existing identical-call grouping and query-analysis reuse
remain in place. The hash lookup saved about 10 µs per 100 distinct calls but
cost more for small and duplicate-heavy batches.

Measurements are release-mode medians of alternating trials on the local
fixture. Provider latency is excluded. They do not change the Python-visible
contracts or introduce additional dependencies.
