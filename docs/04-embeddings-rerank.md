# 04 — Embeddings, rerankers, decision models, query date parser (`hs-models`)

Phase W1. Three agents can split this: (a) embeddings, (b) rerankers + decision model,
(c) text2date port. Depends only on `hs-core`.

Python references: `engine/embeddings.py` (2.9k LOC), `engine/cross_encoder.py` (2.7k),
`engine/tei_retry.py`, `engine/remote_retry.py`, `engine/retain/embedding_coalescer.py`,
`engine/decision_model.py`, `engine/decision_rerank_interface.py`,
`engine/search/decision_reranker.py`, `engine/query_analyzer.py`, and the `text2date`
package (installed in the Python venv: `site-packages/text2date/{runtime,resolve}.py`,
`weights/model.safetensors`, `holidays.json`).

## 1. Embeddings

```rust
#[async_trait]
pub trait Embedder: Send + Sync {
    fn dimension(&self) -> usize;                                     // detected at init
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>>;      // may use a different prompt/model
    fn describe(&self) -> ProviderInfo;
}
```

| Provider | Impl | Phase |
|---|---|---|
| `local` (default; `BAAI/bge-small-en-v1.5`, 384-d) | `fastembed::TextEmbedding` (ONNX Runtime via `ort`); model cached under `HINDSIGHT_API_EMBEDDINGS_LOCAL_CACHE_DIR`/HF cache. Run in `spawn_blocking`. Query prefix for BGE models as sentence-transformers' `encode_query` applies it (check `embeddings.py` LocalST). | P0 |
| `onnx` (any HF ONNX export) | `fastembed` `UserDefinedEmbeddingModel` + `tokenizers` | P0 |
| `hindsight` (`hs-embed-1`) | same as `onnx` with the HF repo id, or remote TEI | P1 |
| `tei` | `reqwest` → `/embed` (batch size, retry policy from `tei_retry.py`) | P0 |
| `openai`, `openrouter`, `requesty`, `nvidia`, `litellm`(proxy) | `async-openai` embeddings (pass `dimensions` when `..._OPENAI_DIMENSIONS` set — system tests use it); separate query model via `HINDSIGHT_API_QUERY_EMBEDDINGS_OPENAI_MODEL` | P0 |
| `cohere` | `reqwest` → `/v2/embed` with `input_type` search_document/search_query | P0 |
| `google` | Gemini `batchEmbedContents` (task types) | P1 |
| `zeroentropy` | `reqwest` | P1 |
| `openai-codex`, `litellm-sdk` | not ported | — |

OpenAI and Gemini embedding clients should call
`HindsightConfig::embedding_api_key(base_url)` after resolving the base URL
they will use. An explicit embedding key takes precedence. The base LLM key
can be reused only for the same provider family (OpenAI Chat or Responses,
or Gemini) at the same normalized scheme, host, port, and base path (D-058).
Gateway providers resolve their own credentials.

Wrappers (generic, port once):
- `CoalescingEmbedder` — batches concurrent `embed_documents` callers into one backend call
  (`embedding_coalescer.py`): `tokio::sync::mpsc` + short flush window.
- Max batch / max input token truncation per provider (`embedding_utils.py`).
- Trace every remote call into `llm_requests` with scope `embedding_*` (doc 16).

**Dimension contract**: startup computes `dimension()` and hands it to the storage check
(doc 02 §3.1). Changing model = `hindsight-admin reembed`.

## 2. Rerankers (cross-encoders)

```rust
pub struct RerankResult { pub scores: Vec<f32>, pub provider: String, pub normalized: bool }
#[async_trait]
pub trait Reranker: Send + Sync {
    async fn rerank(&self, query: &str, docs: &[String]) -> Result<RerankResult>;
    fn is_passthrough(&self) -> bool { false }        // true for "rrf"
}
```

| Provider | Impl | Phase |
|---|---|---|
| `local` (default `hindsight-ai/hs-rerank-1`) | `fastembed::TextRerank::try_new_from_user_defined` (ONNX + tokenizer files from the HF repo); batch 32 | P0 |
| `onnx` | same, arbitrary model | P0 |
| `tei` | `/rerank`, batch 128 | P0 |
| `cohere` (and Cohere-compatible URLs: `siliconflow`, `alibaba`, `zeroentropy`, `nvidia`, `openrouter`, `litellm` proxy) | one `CohereCompatible` client parameterised by base URL/path/auth (`/v2/rerank` body `{model, query, documents, top_n}`) | P0 (`cohere`, `siliconflow` — the system tests use it), P1 rest |
| `typesafe` (decision-model reranker), `hindsight` | via `DecisionModel` (§3) pointwise rank, optional prune | P0 (system tests use `typesafe`) |
| `google` | Vertex ranking API | P1 |
| `rrf` | passthrough (no scores; recall uses RRF-derived scores) | P0 |
| `flashrank`, `jina-mlx`, `litellm-sdk` | not ported | — |

Measure-first (doc 18 B4): the local reranker scores up to 300 pairs per recall and is
recall's main CPU cost. Candidates: a `BatchingReranker` wrapper that collects concurrent
`rerank` calls for ≤ 5 ms into one ONNX run (same pattern as `CoalescingEmbedder`), an int8
ONNX export, and per-budget candidate caps (`reranker_max_candidates_{low,mid,high}`
already exist). Gate on Spearman ≥ 0.99 vs the Python scores (§5).

Score normalisation (recall depends on it): scores already in [0,1] pass through; otherwise
`sigmoid(logit)` (`reranking.py`). Failover chain `HINDSIGHT_API_RERANKER_<n>_*` with `rrf`
as the terminal fallback (P1; port the chain logic from `cross_encoder.py`).

## 3. Decision model client (P0 for `typesafe` in recall; rest P1)

A decision model answers typed questions (System One shape): `choice`, `score`, `noul`
(yes/no-ish). Port `decision_model.py`:

```rust
pub struct DecisionQuestion { pub id: String, pub kind: QuestionKind, pub text: String, pub options: Vec<String> }
pub struct DecisionAnswer { pub id: String, pub choice: Option<String>, pub probability: Option<f32>, pub scores: Option<BTreeMap<String,f32>> }
#[async_trait]
pub trait DecisionModel: Send + Sync {
    async fn ask(&self, state: &str, qs: &[DecisionQuestion], assets: &[Asset]) -> Result<DecisionResponse>;
    async fn ask_all(&self, state: &str, qs: &[DecisionQuestion]) -> Result<DecisionResponse>; // splits to fit window (≤54k tokens/request default)
}
```
Providers: `typesafe` / `hindsight` → `POST {base}/v1/systemone`; responses from a
self-hosted `hindsight` endpoint must carry `x-hindsight-decision-*` headers else
`NotServedByPlugin` error. `cloudflare`, `openai` (Decisions API), `gemini` wire formats:
P2. Circuit breaker: endpoint marked down after consecutive failures
(`DecisionModelUnavailableError`, #7251) — a small `AtomicU64` "down until" timestamp.

Consumers: recall ranking (doc 06 §5), consolidation triage (doc 08 §4), reflect
orchestration (doc 07 §5), mental-model delta gate (doc 09 §4). The **question texts** live
in `decision_rerank_interface.py`, `consolidation/triage.py`, `reflect/agent.py`,
`mental_model_refresh.py` — port verbatim like prompts.

## 4. Query date parser: port of `text2date`

Recall's temporal arm needs `query → Option<(start_date, end_date)>`. Python's default is
`text2date` (`hs-date-1`): a ~9 MB byte-level encoder-decoder (attention + conv) in
`safetensors`, run with numpy, greedy decoding to a small "meaning code" vocabulary, then a
calendar resolver (`resolve.py`, holidays from `holidays.json`, southern-hemisphere
seasons by timezone).

Port plan (one agent, ~650 LOC + tests):
1. `dates/model.rs`: load weights with the `safetensors` crate into `ndarray::Array2/3`;
   implement `_norm`, `_attn_qkv`, `_attn1`, `_conv`, `_fold` and `Parser.code()` greedy
   decode op-for-op from `runtime.py` (MAX_BYTES 256, MAX_OUT 24, `MIN_CONFIDENCE` 0.5,
   vocabulary construction must be byte-identical incl. the "added later" tail).
   Alternative if numerics are painful: `candle-core` (CPU) — same weights file.
2. `dates/resolve.rs`: port `resolve.py` (344 LOC) using Jiff civil dates and bank timezones. Embed `holidays.json`
   with `include_str!`.
3. Ship `model.safetensors` via build-time download into `OUT_DIR` (checksum-pinned) or
   `include_bytes!` from a git-LFS path — decide in W0 (licence: check the HF repo).
4. Parity test: start from the existing fixture
   `hindsight-api-slim/tests/data/query_analyzer_golden.json` (query × anchor → window),
   extend to ~500 multilingual queries generated with the Python package (script in
   doc 17). Must match 100%.
5. Runs in `spawn_blocking` (~1 ms/query). Global lazy-loaded `OnceLock<Parser>`.

Semantics to keep (`query_analyzer.py::Text2DateQueryAnalyzer`): use the **first** range
only; one-sided ranges → no constraint; ranges are whole days in the caller's clock
(`query_timestamp` or now in bank timezone) → `start 00:00:00`, `end 23:59:59.999999`.
Also port `_query_can_score`/`_is_bare_year_span` guards that prevent bare numbers being read
as years (check where they are applied — they live in the dateparser path but some are
shared).

## 5. Done criteria

- Local embeddings produce vectors with cosine ≥ 0.999 vs sentence-transformers for 50
  sample texts (golden file).
- Local reranker scores Spearman ≥ 0.99 vs Python CrossEncoder on 50 pairs.
- text2date parity test 100%.
- `wiremock` tests for TEI/OpenAI/Cohere/typesafe, incl. retries and batch splitting.
