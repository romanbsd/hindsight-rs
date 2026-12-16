# 07 — Reflect (`hs-engine::reflect`)

Phase W3. Two agents: (a) agent loop + tools + prompts, (b) synthesis variants (structured
output, split/map-reduce synthesis, length rewrite, abstain). Depends on recall (06), LLM
(03), mental models search (09, can be stubbed), directives (store A7).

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
for i in 0..max_iterations (10):
    if budget exhausted / context near limit → break to final synthesis
    choice = (i == 0 && has_mental_models) ? Forced("search_mental_models")
           : Required                                         // any tool incl. done
    call = llm.call_with_tools(messages, tools, choice)       // schema emulation, doc 03 §1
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
| `search_mental_models` | query, max_results | mental model vector/BM25 search (doc 09) incl. freshness flags |
| `read_mental_models` | ids, max_tokens | full content |
| `search_observations` | query, max_tokens | recall restricted to `observation`, optionally with source facts |
| `recall` | query, max_tokens, max_chunk_tokens | recall over world+experience (doc 06), `budget` from request |
| `expand` | memory_ids, depth (`chunk`/`document`) | fetch chunk/document text for facts |
| `done` | answer, memory_ids, mental_model_ids, observation_ids, answer_found | finish |

All tool results are rendered as JSON blocks with handles (short ids) the model cites;
`based_on` maps handles back to real ids. Tool errors → `ReflectToolExecutionError`
(fail the request, evidence incomplete) — do not continue silently.

Temperature: `_deterministic_temperature` (0 when the provider allows). Tracing: every
LLM call scope `reflect_*`; trace entries with `_now_ms`.

## 4. Abstain mode (`abstain=true`)

Requires a decision model. Each round's evidence pool is presented to the decision
model (`_pick_round`); if nothing states the answer → `abstained=true`, empty text; else
answer from picked memories only (`build_abstain_answer_system_prompt`,
`build_abstain_answer_prompt`). P1.

## 5. Decision-model orchestration (P1)

`evidence_is_sufficient` (score question) short-circuits the loop; `prune_evidence`
drops low-relevance candidates. Question texts live in `agent.py` / `decision_model.py`
(`evidence_is_sufficient`) — port verbatim.

## 6. Answer-as-document

Mental-model refresh (doc 09) reuses this loop with `answer_as_document=true`: `done`
carries a structured document (headings/blocks, `structured_doc.py`) instead of prose.
Keep the loop generic over the `done` payload type.

## 7. Error mapping

`ReflectNoAnswerError` / `ReflectToolCallError` → 500 with message (Python behaviour; check
`api/http.py` reflect handler for the exact status); LLM context overflow
(`_is_context_overflow_error`) → shrink and retry once; cancellation (client disconnect)
→ abort LLM calls via `CancellationToken`.

## 8. Tests

- MockLlm-scripted loops: immediate done; recall→done; invalid done → re-ask; no done
  after max iterations → final synthesis; parallel tool calls; cited-id filtering.
- Golden prompt snapshots (`insta`) for system/user prompts with/without directives,
  disposition, mission, mental models (compare against Python output captured by the
  script in doc 17).
- System stories: `*reflect*` (doc 17).
