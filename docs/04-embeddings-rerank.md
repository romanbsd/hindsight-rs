# 04 — Embeddings, rerankers, decision models, and temporal queries

W1 adds these providers under `hs-models`. Retain and recall construct the
providers once and reuse them. The model crate depends on `hs-core`. Engine
startup, storage initialization, and recall fallback policy belong to docs 02,
05, and 06.

The Python references are `engine/embeddings.py`, `engine/cross_encoder.py`,
`engine/decision_model.py`, `engine/decision_rerank_interface.py`,
`engine/query_analyzer.py`, and `text2date` 0.1.3.

## 1. Embeddings

`embed::from_config` initializes an `Embedder`. The interface exposes
`dimension()`, batched `embed_documents()`, single-text `embed_query()`, and
`describe()`. Use the document model and observed dimension to check the vector
space against storage. A separately configured OpenAI query model is probed at
startup and must match that dimension.

| Provider | Implementation |
|---|---|
| `local` | FastEmbed and ONNX Runtime. The default uses the ONNX export of `BAAI/bge-small-en-v1.5`, with its 384-dimensional CLS pooling and no query prefix. |
| `onnx` | FastEmbed with a local ONNX graph or Hugging Face export, plus separate query and passage prefixes, configurable pooling, output selection, and normalization. |
| `tei` | TEI `/info` and `/embed`. |
| `openai`, `openrouter`, `requesty`, `litellm` | OpenAI-compatible JSON requests with configurable dimensions. OpenAI supports `HINDSIGHT_API_QUERY_EMBEDDINGS_OPENAI_MODEL`. |
| `cohere` | Cohere Embed with `search_document` and `search_query`. The v2 route supports configurable output dimension. |
| `google` | Gemini Developer API `batchEmbedContents` with one content per text. |
| `nvidia`, `zeroentropy` | Native asymmetric text inputs using each provider's HTTP contract. |
| `hindsight` | `hs-embed-1` on Hindsight Inference. |

OpenAI and Gemini resolve keys after choosing the destination. An explicit
embedding key takes precedence. The global LLM key can be reused only for the
same provider family and normalized base URL (D-058). Other providers use their
own keys (D-059). Azure deployment and multimodal embedding variants can use
their own provider-specific integrations in a later slice.

`CoalescingEmbedder` lets retain merge concurrent document batches without
delaying queries and preserves the failure type for each caller. Remote providers
split requests into configured batches with bounded concurrency and reassemble
vectors in input order. They reject missing vectors, invalid indices,
inconsistent dimensions or non-finite values.
Large document calls submit up to four configured batches (and normally no more
than 16 MiB of input) at a time, releasing the queue between waves. A 64 MiB
weighted input budget applies before copying borrowed texts into the queue.
A single oversized text can acquire the budget exclusively. Logical call
telemetry accumulates provider usage across all its waves (D-059).
Remote HTTP attempts use bounded backoff and classify quota exhaustion from
small error envelopes, even on the final attempt. An unreadable quota envelope
falls back to the HTTP status and `Retry-After`. Cohere, Gemini, NVIDIA, and
ZeroEntropy share `EMBEDDINGS_RETRY_BUDGET` seconds across a provider dispatch,
including its physical batches. Each wave of a large logical call is a separate
dispatch (D-059). Other
providers apply retry limits per request (D-059). Gemini normalizes vectors
when an output dimension is configured. Attempts emit structured
events with provider, status and duration. Bank attribution and writing traces
into `llm_requests` belong to the engine and observability slice (D-063, doc 16).

## 2. Rerankers

`rerank::from_config` initializes a `Reranker`. Scores align with the input
documents. Scores in `[0, 1]` pass through. If a result contains logits, sigmoid
normalizes the result while omitted remote candidates retain a score of zero.
The `rrf` backend returns an empty score list so recall can preserve fusion order.

| Provider | Implementation |
|---|---|
| `local` | `hindsight-ai/hs-rerank-1` ONNX export and FastEmbed. |
| `onnx` | FastEmbed with a configured Hugging Face or local graph and tokenizer. |
| `tei` | TEI `/rerank` with bounded request fan-out. |
| `cohere`, `siliconflow`, `openrouter`, `zeroentropy`, `litellm` | One client for Cohere-compatible requests. Use a full rerank URL for custom Cohere endpoints. |
| `typesafe`, `hindsight` | System One pointwise scoring with optional pruning. |
| `rrf` | Preserve RRF ordering. |

For additional gateways, the P1 work covers Alibaba, NVIDIA, and Google
Vertex Ranking. `FailoverReranker` accepts an ordered list of configured
members and ends in RRF order. Numbered environment configuration and
per-member health tracking are P1 (D-064). Measure candidates and batching
before adding quantization or automatic batch tuning (doc 18 B4).

### Local runtime

The default `local-models` Cargo feature uses a dynamically loaded ONNX
Runtime. Set `ORT_DYLIB_PATH` to the installed shared library if it is outside
the loader's search path. FastEmbed 8 uses ONNX Runtime API 24 or newer.
Local model initialization and inference run on Tokio blocking workers. Each
model shares one session and admission waits asynchronously. CUDA for the
`onnx` embedder also needs the `cuda` Cargo feature and a compatible ONNX
Runtime CUDA distribution (D-061). Hugging Face downloads occur only when the
configured graph and tokenizer are absent from the cache. A model directory
can be used for offline inference.

On macOS the `local` provider always runs on the CPU, as the reference does;
Core ML compiles and keeps a plan for every input shape. Inputs are grouped
longest first, so similar lengths share a padded forward pass, and results are
returned in input order. The configured batch size is an upper limit: on the
CPU a pass also holds at most 4,000 bytes of padded text unless a single input
is longer. ONNX Runtime keeps the memory of the largest pass it has run, so
this bounds memory as well as padding. A local rerank stops after its current
pass when its caller times out or disconnects (D-061).

## 3. Decision model

`decide::DecisionModel` handles the operation-specific `typesafe` and
`hindsight` System One providers. An operation can opt out with `none`.
It posts typed Noul, choice, and score questions to `/v1/systemone`, with
optional image assets. Self-hosted Hindsight endpoints must identify the
serving plugin before the client reads their answer. A proxy's HTTP 413 can
still trigger splitting without a plugin header (D-062). The model client
validates the whole batch plan before sending requests, merges answers by
question ID, and accumulates usage. It splits on
configured limits and HTTP 413 and applies a cooldown
after repeated transport or server failures. The shared Hindsight Inference
endpoint fits the token window itself (D-062).

The TypeSafe reranker asks the reference pointwise relevance question for
each candidate. Ties preserve input order, and optional pruning keeps at
least the best candidate. The legacy `typesafe` setting uses this same
implementation (D-062). The broader recall, consolidation, reflect, and
knowledge-page decision workflows live in docs 06–09. Cloudflare, OpenAI
Decisions, and Gemini Decisions are P2.

## 4. Temporal query parser

`dates::Text2Date` ports the pinned text2date 0.1.3 network to ndarray and
loads its weights with safetensors. Jiff resolves the meaning codes using the
caller-local civil anchor and timezone. Recall uses only the first range.
Both bounds must be present. The window runs from midnight through
`23:59:59.999999` on the last day. Inference stops once it finds the first
range. Decoding stops when confidence falls below the configured cutoff, which
defaults to 0.5.

Run `python3 scripts/fetch-text2date-model.py` to install the public
MIT-licensed weights in the local cache. The installer verifies the pinned
archive and weight checksums. Alternatively set `TEXT2DATE_WEIGHTS` to a
compatible safetensors file. Deployments can preload the verified cache
artifact. The Rust parser runs fully offline once the weights are installed
(D-060).

## 5. Verification

- Run `cargo test -p hs-models --test providers --test dates` for local HTTP
  contracts and calendar tests.
- Run `scripts/golden/model_providers.py` with the pinned Python model
  dependencies and the local model directories. Set
  `HINDSIGHT_MODEL_PARITY_DIR` and run
  `cargo test -p hs-models --test local_models -- --ignored --nocapture`.
  Require cosine ≥ 0.999 for 50 BGE document vectors and Spearman ≥ 0.99 for
  the same 50 rerank pairs.
- Run `scripts/golden/date_windows.py` with Python text2date 0.1.3 and tzdata
  2025.2 to replay the 2,538 vendored dateparser inputs. The expected outputs
  come from text2date. With `TEXT2DATE_WEIGHTS` and
  `HINDSIGHT_TEXT2DATE_GOLDEN` set, run
  `cargo test -p hs-models --release --test dates -- --ignored --nocapture`.
  Require every date window to match.
