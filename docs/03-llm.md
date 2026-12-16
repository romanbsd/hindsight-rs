# 03 — LLM providers (`hs-models::llm`)

Phase W1. 1–2 agents (OpenAI-compatible + core wrapper; Anthropic + Gemini/Vertex).
Independent of storage; depends only on `hs-core`.

Python references: `engine/llm_interface.py` (contract), `engine/llm_wrapper.py`
(`create_llm_provider`, retries, semaphores, JSON parsing, `call_with_tools`),
`engine/providers/{openai_compatible_llm,anthropic_llm,gemini_llm,gemini_cache,mock_llm,none_llm,
tools_via_schema,openai_responses_llm,fireworks_llm,llamacpp_llm}.py`, `engine/multi_llm.py`,
`engine/structured_output.py`, `engine/remote_retry.py`, `engine/llm_trace.py`.

## 1. Key design fact

**Hindsight never uses native provider tool calling.** Every structured interaction is a
**response-schema** (JSON Schema) call; "tool calls" are emulated by asking for a reply
matching a schema that encodes "one of these functions with its arguments"
(`providers/tools_via_schema.py`). So the provider surface is small: *chat completion
with an optional JSON schema*. Port the emulation layer once, provider-agnostic.

## 2. Contract (W0 freeze)

```rust
pub struct ChatMessage { pub role: Role, pub content: Content }       // Role: System|User|Assistant
pub enum Content { Text(String), Parts(Vec<Part>) }                    // Part: Text | Image{media_type, data_b64}

pub struct ResponseSchema { pub name: String, pub schema: serde_json::Value, pub strict: bool }

pub struct LlmRequest<'a> {
    pub messages: &'a [ChatMessage],
    pub response_schema: Option<&'a ResponseSchema>,
    pub max_completion_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub scope: &'static str,                 // "retain_extract_facts", "consolidation", "reflect", ... (trace + semaphore bucket)
    pub retry: RetryPolicy,                  // max_retries (default 10), initial_backoff 1s, max_backoff 60s
    pub skip_validation: bool,               // return raw JSON Value, caller validates leniently
    pub prompt_cache: Option<PromptCachePrefix>, // system prefix + schema to cache (Gemini/Anthropic)
    pub accept_reply: Option<&'a (dyn Fn(&Value) -> bool + Sync)>, // reject reply → next failover member
}

pub struct LlmResponse { pub content: LlmContent /* Text(String) | Json(Value) */, pub usage: TokenUsage,
                         pub provider: String, pub model: String, pub finish_reason: Option<String> }

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn call(&self, req: LlmRequest<'_>) -> Result<LlmResponse, LlmError>;
    fn supports_vision(&self) -> Option<bool>;           // None = unknowable (gateways)
    fn supports_prompt_caching(&self) -> bool { false }
    async fn verify_connection(&self) -> Result<(), LlmError>;
    fn describe(&self) -> ProviderInfo;                   // provider, model, base_url (for traces/health)
}

pub enum LlmError {           // mirrors llm_interface.py exceptions
    OutputTooLong,            // finish_reason=length → caller splits chunk & retries
    ContentPolicy(String),    // refuse; no retry
    Auth(String),             // 401/403; no retry
    RateLimitReset { at: jiff::Timestamp },
    Transport(String), Status{code:u16, body:String}, Parse(String), Cancelled,
}
```

`ConfiguredLlm` = `Arc<dyn LlmProvider>` + per-bank settings (temperature per op, Gemini
safety settings, trace context) — port `ConfiguredLLMProvider`/`with_config`.

### 2.1 Behaviour owned by the wrapper (not by each provider)

Port from `llm_wrapper.py::LLMProvider.call/_call`:
1. **Concurrency**: global + per-operation semaphores (`_build_per_op_semaphores`,
   `_scope_to_operation`); permits held **per upstream attempt**, never during backoff.
2. **Retries**: exponential backoff with jitter on 429/5xx/transport errors (`backon`),
   honour `Retry-After`; no retry on auth/content-policy/400 schema errors.
3. **Text sanitation**: `sanitize_text`/`sanitize_value` (strip lone surrogates/control
   chars) on every response string.
4. **JSON parsing**: `parse_llm_json` order: strip code fences → `serde_json` → escape raw
   control chars inside strings → `llm_json::repair_json` → error. `validate_reply`:
   decode fields the model sent as JSON-encoded strings.
5. **Re-ask**: `reask_messages(messages, refused_reply, hint)` builds a corrective turn
   (used by retain/consolidation on shape errors).
6. **Tracing**: every call emits a `llm_requests` row via the trace recorder (doc 16) and
   a `tracing` span with GenAI semantic attributes.
7. **Tool-call emulation**: `call_with_tools(messages, tools, choice)` → builds the
   schema from `tools_via_schema.py`, calls `call`, returns `LlmToolCall {name, args}`.

## 3. Providers

| Provider name(s) | Impl | Crate | Phase |
|---|---|---|---|
| `openai`, `groq`, `ollama`, `ollama-cloud`, `lmstudio`, `minimax`, `deepseek`, `volcano`, `openrouter`, `requesty`, `zai`, `opencode-go`, `atlas`, `meta`, `fireworks`, `llamacpp` (external server), `litellm` (proxy), `bedrock` (via LiteLLM proxy or OpenAI-compatible endpoint) | `OpenAiCompatible` (base URL table from `config.py`) | `async-openai` (chat completions; `response_format: json_schema{strict}` or `json_object`) | P0 |
| `openai-responses` | Responses API | `async-openai` | P1 |
| `anthropic` | `Anthropic` | in-house `reqwest` client (~400 LOC): Messages API, `cache_control` on system prefix, structured output via schema-in-prompt + prefill / tool-forced JSON as Python does (`anthropic_llm.py`) | P0 |
| `gemini`, `vertexai` | `Gemini` | in-house `reqwest` client: `generateContent` with `responseSchema`/`responseMimeType`, `CachedContent` API for prompt caching (`gemini_cache.py`), safety settings; Vertex auth via `gcp_auth` crate (ADC/service account) | P0 (gemini), P1 (vertex, caching) |
| `mock` | `MockLlm` | scripted responses + call recording for tests (port `mock_llm.py`) | P0 |
| `none` | `NoneLlm` | errors on any call; allows chunks-mode-only deployments | P0 |
| `claude-code`, `openai-codex`, `chatgpt`, `cursor`, `github-copilot`, `xai-oauth`, `nous`, `antigravity`, `litellmrouter`, custom `module:Class` | — | **not ported**; config validation fails with a clear message | — |

Why not `genai`/`rig`: we need strict-schema control per call, Gemini cache handles,
Anthropic cache markers, detailed usage (cached/thinking tokens), finish-reason handling for
chunk splitting, and failover semantics. Those crates prioritise breadth over this depth;
our surface is a single method, so thin clients are cheaper to own.

Structured-output strategy per provider (port exactly; it is behaviour, not style):
- OpenAI-compatible: `strict_schema=true` → `response_format={type:json_schema, json_schema:{name, schema, strict:true}}`
  (schema must be OpenAI-strict-compatible: all props required, `additionalProperties:false`;
  port `structured_output.py` transforms incl. `_with_optional_dimensions`,
  `_null_instead_of_na`, optional `pattern` stripping when
  `HINDSIGHT_API_LLM_SUPPORTS_STRING_PATTERN=false`). Otherwise `json_object` + schema in
  the system prompt.
- Ollama native options (`num_ctx` → `_validate_ollama_num_ctx`), reasoning effort,
  `service_tier` (Groq/OpenAI) are request extras.

## 4. Schemas

Generate JSON schemas with `schemars` from Rust structs, **then post-process to match
Python's Pydantic output** (names, `required` lists, descriptions — descriptions are part
of the prompt the model sees). Keep a golden-file test per schema: dump the Python schema
once (`Model.model_json_schema()`; script in doc 17) into `crates/hs-engine/tests/schemas/*.json`
and assert equality. Schema **names** (e.g. the `response_format.json_schema.name`) must
match Python's — the system-test stub routes on them.

## 5. Batch API (P1)

`supports_batch_api`, `submit_batch`, `get_batch_status`, `retrieve_batch_results` for
OpenAI and Groq (JSONL upload → `/v1/batches`). Used by retain when
`HINDSIGHT_API_RETAIN_BATCH_ENABLED=true` (`fact_extraction.py::extract_facts_from_contents_batch_api`);
the retain operation parks in `processing` and the worker polls the batch.

## 6. Multi-LLM routing (P1)

`MultiLlm` implements `LlmProvider` over members configured as `HINDSIGHT_API_LLM_<n>_*`
(and per-op `..._RETAIN_LLM_<n>_*`). Strategies: `failover` (next member on
`_should_failover` errors or `accept_reply` false), `round_robin`, `weighted` (nginx smooth
weighted RR), `metadata` routing (retain item metadata key/value → member). Port
`engine/multi_llm.py` (400 LOC). `supports_vision` = all members; batch = any member.

## 7. Per-operation slots

Separate `ConfiguredLlm` instances, each falling back to the base slot:
`retain`, `vlm` (images only, doc 14), `reflect`, `consolidation`, `mental_model_refresh`,
`decision`… (enumerate from `config.py` `*_LLM_PROVIDER` env names). Built once at startup
in `MemoryEngine::new`.

## 8. Tests

- `wiremock` fixtures per provider: success, schema reply, 429 with Retry-After, 500 then
  success, 401, finish_reason=length → `OutputTooLong`, malformed JSON repaired.
- Golden schemas (§4).
- `MockLlm` used by every engine unit test; it records requests so tests can assert prompt
  substrings deterministically.
