# 03 — LLM providers (`hs-models::llm`)

The model layer builds native Rig models from Hindsight configuration. It depends on
`hs-core` for settings and can run independently of PostgreSQL and the memory engine.

Python references: `engine/llm_interface.py`, `engine/llm_wrapper.py`,
`engine/providers/`, `engine/multi_llm.py`, `engine/structured_output.py`, and
`engine/llm_trace.py`.

## 1. Library choice

`rig-core` 0.47 provides chat, streaming, multimodal messages, structured output,
provider errors, usage, Anthropic cache markers, and Gemini cache resources.
`rig-reqwest` supplies the HTTP transport. Standard builds use the HTTP providers.
Enable the `vertexai` Cargo feature on `hs-models` to include Rig's Vertex
prediction-service client. Use Rig's models directly so new capabilities are
available at the call site. The lockfile is verified with Rust 1.100.x.

[GenAI](https://docs.rs/genai/latest/genai/) provides another unified chat client.
[async-openai](https://docs.rs/async-openai/latest/async_openai/) covers OpenAI including
batch jobs. Rig's [provider wires](https://docs.rs/rig-core/0.47.2/rig_core/providers/)
and [Gemini cache resources](https://docs.rs/crate/rig-core/0.47.2/source/README.md)
cover more of this layer directly.

## 2. Rust interface

At engine construction, build `LlmModels::from_config(&config)`. It resolves
the base, retain, reflect, consolidation, mental-model refresh, and vision slots
using `hs-core`'s configuration. `ModelSlot::model()` borrows the native Rig
completion model when the slot is enabled. `provider()` and `vision()` expose
the resolved slot metadata. A call site can create a native Rig `CompletionRequest`
with the slot's defaults, customize it, and call the model directly.

```rust
let slot = &models.retain;
if let Some(model) = slot.model() {
    let request = slot.request("Extract the facts in this passage.");
    let response = model.call(request).await?;
    // Read response.choice, response.usage, and response.finish_reason().
}
```

The provider catalog defines the canonical configuration names and default model IDs.
Environment and serialized settings use the same slot inheritance rules. In a
serialized slot, an omitted field inherits and `null` clears an optional field.
Slot temperatures and numeric limits
use the same validation for environment settings, serialized settings, and direct
Rust construction. Reflect uses its own timeout if set, then the explicit global
`LLM_TIMEOUT`, then its 30-second default. Each slot resolves Rig generation
options before creating its transport. Configuration errors identify the operation
and the invalid setting when applicable. Slots with the same timeouts and no default
headers can share an HTTP client across origins. Clients with default headers are
scoped to one origin. The HTTPS transport uses bundled Mozilla roots and supports
HTTP/2 negotiation (D-043).

An operation that changes provider starts with that provider's defaults. Explicit
URL overrides inherit credentials and request options when the full normalized
endpoint matches the inherited explicit URL. A different endpoint requires its
own credentials and headers (D-048).

Rig owns the completion response, including usage, finish reasons, refusal
information, provider request IDs and errors. Engine call sites can use these
details for chunk splitting, cancellation, and tracing. The model layer follows
Rig's provider defaults and option mappings (D-043). The engine uses Rig's
normalized finish reason and error report to reject content-policy and invalid
credential failures permanently. A provider-reported quota reset defers the
queued operation without spending its retry allowance. Retain probes the document
embedding backend before extraction only after a transient embedding failure.
For additional provider-specific headers, use `DEFAULT_HEADERS`. The engine
owns workload retries, concurrency limits, corrective turns, connectivity probes
and the model-call log.

## 3. Providers

| Provider names | Rig API |
|---|---|
| `openai`, `groq`, `lmstudio`, `minimax`, `deepseek`, `volcano`, `openrouter`, `requesty`, `zai`, `opencode-go`, `atlas`, `meta`, `fireworks`, `ollama-cloud` | Chat Completions using the vendor dialect where available, or the compatible OpenAI wire with the configured endpoint |
| `litellm`, `bedrock` | Chat Completions through an explicit OpenAI-compatible gateway URL |
| `llamacpp` | Chat Completions on an explicitly configured external llama.cpp server (D-018) |
| `openai-responses` | Responses API |
| `ollama` | Native Ollama chat for all requests. `OLLAMA_NUM_CTX` sets Rig's native context option. `EXTRA_BODY` can override it (D-018) |
| `anthropic` | Messages, including native structured output and Rig cache points |
| `gemini` | GenerateContent with optional safety settings. `ModelSlot::gemini_cached_contents()` exposes Rig's cache resource on the slot's client |
| `vertexai` | Vertex GenerateContent with the `hs-models/vertexai` Cargo feature, using ADC or a configured service account file (D-047) |
| `none` | Disabled slot |

Selecting `vertexai` in a standard build reports the required Cargo feature at
model construction. With that feature, slots with the same project, region, and
credential source share Rig's Vertex client (D-047).

The `mock` configuration is available only through a test fixture endpoint or
Rig's test facilities (D-046). The omitted provider names in D-002 are rejected by
configuration. HTTP endpoints must be HTTP(S) origins with optional paths.
Credential and option inputs belong in the provider settings (D-048).
The specialized decision-model protocols are outside this completion registry
(D-049).

Anthropic Messages also supports workload identity federation with an empty API
key and the standard `ANTHROPIC_FEDERATION_RULE_ID`, `ANTHROPIC_ORGANIZATION_ID`,
and `ANTHROPIC_IDENTITY_TOKEN_FILE` (or `ANTHROPIC_IDENTITY_TOKEN`) variables.
Optional `ANTHROPIC_SERVICE_ACCOUNT_ID` and `ANTHROPIC_WORKSPACE_ID` scope the
exchange. Rig's native HTTP middleware attaches a short-lived bearer token,
coalesces refreshes across matching operation slots, and rereads the projected
identity token at exchange time. Explicit API keys take precedence. Workload
identity is scoped to the configured origin and rejects conflicting custom
`Authorization` or `x-api-key` headers. The exchange follows the
[Anthropic WIF reference](https://platform.claude.com/docs/en/manage-claude/wif-reference).


## 4. Structured outputs, tools, and caching

Supply a native Rig output schema generated from the downstream Rust type or
from a raw JSON Schema. Keep Python schema names and descriptions for engine
calls that rely on them, and check the serialized requests when those schema
types are implemented. Rig normalizes supported response schemas for each
provider. The Python schema-prompt fallback and automatic JSON repair are
separate behaviors (D-042).

The registry sends no tool declarations on its own. Callers can use Rig's tool
facilities or send a response schema for an engine-specific turn. The Python
schema-tool emulator and its replay and corrective-turn rules are outside the
direct Rig integration (D-045).

Use Rig cache points for Anthropic. For Gemini explicit caching, create or
retrieve a handle through `slot.gemini_cached_contents()`. The slot pairs the
cache resource and completion model when it creates the Gemini client. Set
`cachedContent` through the request's `additional_params` and send it through
`slot.model()`. Cache lifetimes and cleanup belong to the caller.

Gemini and Vertex slots share a global safety default. The registry validates
and normalizes it when the first slot uses it. Array entries require nonempty
string `category` and `threshold` fields. A category-to-threshold object
requires nonempty category keys and string thresholds. A slot's explicit
`EXTRA_BODY.safetySettings` replaces the global default (D-043).

## 5. Batch API

The direct integration covers live completions (D-016). Python exposes batch
submission, status, and results for OpenAI, Groq, Anthropic, Gemini, and Fireworks.

## 6. Multi-LLM routing

A slot selects one model. Configure an OpenAI-compatible gateway for provider
routing. Configuration loading rejects numbered member settings and legacy
routing strategies and identifies the offending environment key (D-044).

## 7. Tests

Use local HTTP fixtures to check outbound prompts, credentials, request limits
and schema names for the Rig protocols, then check typed replies, usage,
finish reasons and provider errors. A local HTTPS fixture verifies HTTP/2
negotiation. Vertex can use Rig's native SDK for live verification when Google
credentials and a project are configured.

For a live smoke test against an installed model on local Ollama, run
`cargo run -p hs-models --example ollama_smoke -- MODEL`.
An optional second argument sets the context window. The example requires a
valid extracted fact, a stop finish reason, and positive output-token usage.
