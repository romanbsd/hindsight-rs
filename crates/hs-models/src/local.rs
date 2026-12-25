use std::{
    borrow::Cow,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::Context;
use async_trait::async_trait;
use fastembed::{
    InitOptionsUserDefined, OutputKey, Pooling, RerankInitOptionsUserDefined, TextEmbedding,
    TextRerank, TokenizerFiles, UserDefinedEmbeddingModel, UserDefinedRerankingModel,
};
use hf_hub::{HFClient, HFRepositorySync, RepoTypeModel, split_id};
use hs_core::{Error, Result, config::HindsightConfig};
use once_cell::sync::OnceCell;
use ort::{environment::Environment, session::builder::AutoDevicePolicy};
use tokio::sync::Mutex;

use crate::{
    embed::{Embedder, ProviderInfo, check_vectors, normalize_vector, single_vector},
    http::positive_size,
    rerank::{RerankResult, Reranker, scored},
};

enum ModelFiles {
    Local(PathBuf),
    Hub(Box<HFRepositorySync<RepoTypeModel>>),
}

impl ModelFiles {
    fn new(source: &str, cache: Option<&str>) -> Result<Self> {
        if Path::new(source).is_dir() {
            return Ok(Self::Local(source.into()));
        }
        let mut builder = HFClient::builder();
        if let Some(cache) = cache {
            builder = builder.cache_dir(cache);
        }
        let client = builder
            .build_sync()
            .context("creating Hugging Face model client")?;
        let (owner, name) = split_id(source);
        Ok(Self::Hub(Box::new(client.model(owner, name))))
    }

    fn path(&self, name: &str) -> Result<PathBuf> {
        match self {
            Self::Local(directory) => Ok(directory.join(name)),
            Self::Hub(repo) => Ok(repo
                .download_file()
                .filename(name)
                .send()
                .with_context(|| format!("retrieving model file {name}"))?),
        }
    }

    fn read(&self, name: &str) -> Result<Vec<u8>> {
        Ok(fs::read(self.path(name)?).with_context(|| format!("reading model file {name}"))?)
    }

    fn tokenizer(&self) -> Result<TokenizerFiles> {
        let tokenizer_config_file = self.read("tokenizer_config.json")?;
        let config = serde_json::from_slice::<hs_core::types::JsonObject>(&tokenizer_config_file)
            .context("reading tokenizer configuration")?;
        // Some repositories only store the special tokens in tokenizer_config.json.
        let special_tokens = config
            .into_iter()
            .filter(|(key, _)| key.ends_with("_token"))
            .collect::<hs_core::types::JsonObject>();
        Ok(TokenizerFiles {
            tokenizer_file: self.read("tokenizer.json")?,
            config_file: self.read("config.json")?,
            special_tokens_map_file: serde_json::to_vec(&special_tokens)
                .map_err(anyhow::Error::from)?,
            tokenizer_config_file,
        })
    }
}

fn environment() -> Result<Environment> {
    static ENVIRONMENT: OnceCell<Environment> = OnceCell::new();
    Ok(ENVIRONMENT.get_or_try_init(open_environment)?.clone())
}

fn open_environment() -> Result<Environment> {
    let path = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|path| !path.is_empty())
        .map_or_else(
            || {
                PathBuf::from(format!(
                    "{}onnxruntime{}",
                    std::env::consts::DLL_PREFIX,
                    std::env::consts::DLL_SUFFIX
                ))
            },
            PathBuf::from,
        );
    let builder = ort::init_from(path).context("loading ONNX Runtime (ORT_DYLIB_PATH)")?;
    Ok(builder
        .with_telemetry(false)
        .build()
        .map_err(anyhow::Error::new)?)
}

/// Text bytes in one CPU forward pass, padding included. Larger passes are slower
/// on CPU, and ONNX Runtime keeps the memory of the largest pass it has run.
const CPU_PASS_BYTES: usize = 4_000;

/// Whether a `local` model must run on the CPU. macOS always does, as in the
/// reference: Core ML compiles and keeps a plan for every input shape.
const fn cpu_only(force_cpu: bool) -> bool {
    force_cpu || cfg!(target_os = "macos")
}

/// Padded bytes allowed in one pass. GPU builds keep full batches unless the
/// session is limited to the CPU.
const fn pass_bytes(cpu: bool) -> usize {
    if cpu || cfg!(not(feature = "cuda")) {
        CPU_PASS_BYTES
    } else {
        usize::MAX
    }
}

/// Group input positions into forward passes, longest first. A pass is padded to
/// its longest input, so similar lengths share one. Padding is masked, so the
/// grouping does not change results beyond float rounding (D-061).
fn passes(lengths: &[usize], batch_size: usize, max_bytes: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(lengths[index]));
    let mut rest = order.as_slice();
    let mut passes = Vec::new();
    while let Some(&longest) = rest.first() {
        let fit = max_bytes / lengths[longest].max(1);
        let (pass, tail) = rest.split_at(fit.clamp(1, batch_size.max(1)).min(rest.len()));
        passes.push(pass.to_vec());
        rest = tail;
    }
    passes
}

pub(crate) async fn embedder(config: &HindsightConfig) -> Result<Arc<dyn Embedder>> {
    let config = config.clone();
    let embedder = tokio::task::spawn_blocking(move || LocalEmbedder::open(&config))
        .await
        .context("starting local embedding model")??;
    Ok(Arc::new(embedder))
}

struct LocalEmbedder {
    model: Arc<Mutex<TextEmbedding>>,
    info: ProviderInfo,
    options: Arc<EmbeddingOptions>,
}

struct EmbeddingOptions {
    batch_size: usize,
    pass_bytes: usize,
    query_prefix: String,
    passage_prefix: String,
    pooling: Pooling,
    normalize: bool,
    output_name: Option<String>,
}

fn check_count(actual: usize, expected: usize) -> Result<()> {
    if actual == expected {
        return Ok(());
    }
    Err(Error::Upstream(format!(
        "ONNX model returned {actual} results for {expected} inputs"
    )))
}

fn user_embedding_graph(
    model_path: &Path,
    tokenizer_files: TokenizerFiles,
    pooling: Pooling,
) -> Result<UserDefinedEmbeddingModel> {
    let graph = fs::read(model_path).context("reading ONNX embedding graph")?;
    let mut model = UserDefinedEmbeddingModel::new(graph, tokenizer_files).with_pooling(pooling);
    let external = model_path.with_extension("onnx_data");
    if external.is_file() {
        let name = external
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| Error::BadRequest("Invalid ONNX external data filename".into()))?;
        model = model.with_external_initializer(
            name.into(),
            fs::read(&external).context("reading ONNX external data")?,
        );
    }
    Ok(model)
}

fn embedding_session(
    config: &HindsightConfig,
    onnx: bool,
    max_length: usize,
    threads: usize,
) -> Result<InitOptionsUserDefined> {
    let mut settings = InitOptionsUserDefined::new()
        .with_environment(environment()?)
        .with_max_length(max_length);
    if threads != 0 {
        settings = settings.with_intra_threads(threads);
    }
    if onnx && config.embeddings_onnx_device == "cuda" {
        #[cfg(not(feature = "cuda"))]
        return Err(Error::BadRequest(
            "CUDA embeddings require the hs-models/cuda feature".into(),
        ));
        #[cfg(feature = "cuda")]
        {
            let device = i32::try_from(config.embeddings_onnx_cuda_device_id)
                .ok()
                .filter(|&id| id >= 0)
                .ok_or_else(|| Error::BadRequest("Invalid ONNX CUDA device ID".into()))?;
            settings = settings.with_execution_providers(vec![
                ort::ep::CUDA::default()
                    .with_device_id(device)
                    .build()
                    .error_on_failure(),
            ]);
        }
    } else if onnx && config.embeddings_onnx_device != "cpu" {
        return Err(Error::BadRequest(
            "ONNX embedding device must be cpu or cuda".into(),
        ));
    } else if onnx || cpu_only(config.embeddings_local_force_cpu) {
        settings = settings.with_auto_device(AutoDevicePolicy::PreferCPU);
    }

    Ok(settings)
}

impl LocalEmbedder {
    fn open(config: &HindsightConfig) -> Result<Self> {
        let onnx = config.embeddings_provider.trim() == "onnx";
        let (provider, model_name, model_path, tokenizer, file, max_length, threads, options) =
            if onnx {
                let pooling = match config.embeddings_onnx_pooling.as_str() {
                    "cls" => Pooling::Cls,
                    "mean" => Pooling::Mean,
                    _ => {
                        return Err(Error::BadRequest(
                            "ONNX embedding pooling must be cls or mean".into(),
                        ));
                    }
                };
                (
                    "onnx",
                    config.embeddings_onnx_model_id.as_str(),
                    config.embeddings_onnx_model_path.as_deref(),
                    config.embeddings_onnx_tokenizer_name_or_path.as_deref(),
                    config.embeddings_onnx_file.as_str(),
                    positive_size(
                        config.embeddings_onnx_max_tokens,
                        "ONNX embedding token limit",
                    )?,
                    0,
                    EmbeddingOptions {
                        batch_size: positive_size(
                            config.embeddings_onnx_batch_size,
                            "ONNX embedding batch size",
                        )?,
                        pass_bytes: pass_bytes(config.embeddings_onnx_device == "cpu"),
                        query_prefix: config.embeddings_onnx_query_prefix.clone(),
                        passage_prefix: config.embeddings_onnx_passage_prefix.clone(),
                        pooling,
                        normalize: config.embeddings_onnx_normalize,
                        output_name: config.embeddings_onnx_output_name.clone(),
                    },
                )
            } else {
                if config.embeddings_local_trust_remote_code {
                    return Err(Error::BadRequest(
                        "Local embeddings accept ONNX graphs and tokenizer data (D-061)".into(),
                    ));
                }
                (
                    "local",
                    config.embeddings_local_model.as_str(),
                    None,
                    None,
                    "onnx/model.onnx",
                    512,
                    positive_size(
                        config.embeddings_local_max_concurrent,
                        "local embedding threads",
                    )?,
                    EmbeddingOptions {
                        batch_size: 32,
                        pass_bytes: pass_bytes(cpu_only(config.embeddings_local_force_cpu)),
                        query_prefix: String::new(),
                        passage_prefix: String::new(),
                        pooling: Pooling::Cls,
                        normalize: true,
                        output_name: None,
                    },
                )
            };
        let cache = config.embeddings_local_cache_dir.as_deref();
        let tokenizer_source = ModelFiles::new(tokenizer.unwrap_or(model_name), cache)?;
        let tokenizer_files = tokenizer_source.tokenizer()?;
        let model_path = match model_path {
            Some(path) => PathBuf::from(path),
            None if tokenizer.is_none_or(|source| source == model_name) => {
                tokenizer_source.path(file)?
            }
            None => ModelFiles::new(model_name, cache)?.path(file)?,
        };
        let model = user_embedding_graph(&model_path, tokenizer_files, options.pooling.clone())?;
        let settings = embedding_session(config, onnx, max_length, threads)?;

        let mut model = TextEmbedding::try_new_from_user_defined(model, settings)
            .context("initializing ONNX embedding model")?;
        let probe = options.run(&mut model, &["hindsight startup probe"])?;
        let actual = probe.first().map_or(0, Vec::len);
        let dimension = if onnx {
            config
                .embeddings_onnx_dimensions
                .map(|dim| positive_size(dim, "ONNX embedding width"))
                .transpose()?
                .unwrap_or(actual)
        } else {
            actual
        };
        check_vectors(&probe, 1, dimension)?;
        Ok(Self {
            model: Arc::new(Mutex::new(model)),
            info: ProviderInfo {
                provider,
                model: model_name.into(),
                dimension,
            },
            options: Arc::new(options),
        })
    }

    async fn embed(&self, texts: Cow<'_, [String]>, query: bool) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut model = self.model.clone().lock_owned().await;
        let options = self.options.clone();
        let mut texts = texts.into_owned();
        let dimension = self.dimension();
        tokio::task::spawn_blocking(move || {
            let prefix = if query {
                &options.query_prefix
            } else {
                &options.passage_prefix
            };
            if !prefix.is_empty() {
                for text in &mut texts {
                    text.insert_str(0, prefix);
                }
            }
            let vectors = options.run(&mut model, &texts)?;
            check_vectors(&vectors, texts.len(), dimension)?;
            Ok(vectors)
        })
        .await
        .context("running ONNX embedding model")?
    }
}

impl EmbeddingOptions {
    fn run<S: AsRef<str> + Send + Sync>(
        &self,
        model: &mut TextEmbedding,
        texts: &[S],
    ) -> Result<Vec<Vec<f32>>> {
        let texts: Vec<&str> = texts.iter().map(AsRef::as_ref).collect();
        let lengths: Vec<usize> = texts.iter().map(|text| text.len()).collect();
        let mut vectors = vec![Vec::new(); texts.len()];
        for pass in passes(&lengths, self.batch_size, self.pass_bytes) {
            let batch: Vec<&str> = pass.iter().map(|&index| texts[index]).collect();
            let output = self.run_pass(model, &batch)?;
            check_count(output.len(), pass.len())?;
            for (index, vector) in pass.into_iter().zip(output) {
                vectors[index] = vector;
            }
        }
        Ok(vectors)
    }

    fn run_pass(&self, model: &mut TextEmbedding, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if self.normalize && self.output_name.is_none() {
            return Ok(model
                .embed(texts, Some(texts.len()))
                .context("computing embeddings")?);
        }
        let mut vectors = Vec::with_capacity(texts.len());
        let output = model
            .transform(texts, Some(texts.len()))
            .context("computing embedding outputs")?;
        for batch in output.into_raw() {
            let order = match &self.output_name {
                Some(name) => batch
                    .outputs
                    .iter()
                    .position(|(key, _)| key == name)
                    .ok_or_else(|| {
                        Error::BadRequest("ONNX embedding graph has no configured output".into())
                    })?,
                None => ["sentence_embedding", "last_hidden_state"]
                    .iter()
                    .find_map(|name| batch.outputs.iter().position(|(key, _)| key == name))
                    .unwrap_or(0),
            };
            let values = batch
                .select_and_pool_output(&&OutputKey::ByOrder(order), Some(self.pooling.clone()))
                .context("pooling ONNX embedding outputs")?;
            for row in values.rows() {
                let mut vector = row.to_vec();
                if self.normalize {
                    normalize_vector(&mut vector);
                }
                vectors.push(vector);
            }
        }
        Ok(vectors)
    }
}

#[async_trait]
impl Embedder for LocalEmbedder {
    fn dimension(&self) -> usize {
        self.info.dimension
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(Cow::Borrowed(texts), false).await
    }

    async fn embed_documents_owned(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.embed(Cow::Owned(texts), false).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        single_vector(self.embed(Cow::Owned(vec![text.into()]), true).await?)
    }

    async fn embed_queries(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(Cow::Borrowed(texts), true).await
    }

    fn describe(&self) -> ProviderInfo {
        self.info.clone()
    }
}

pub(crate) async fn reranker(config: &HindsightConfig) -> Result<Arc<dyn Reranker>> {
    let config = config.clone();
    let reranker = tokio::task::spawn_blocking(move || LocalReranker::open(&config))
        .await
        .context("starting ONNX reranker")??;
    Ok(Arc::new(reranker))
}

struct LocalReranker {
    provider: &'static str,
    model_name: String,
    model: Arc<Mutex<TextRerank>>,
    batch_size: usize,
    pass_bytes: usize,
    timeout: Duration,
}

impl LocalReranker {
    fn open(config: &HindsightConfig) -> Result<Self> {
        let onnx = config.reranker_provider.trim() == "onnx";
        if !onnx && (config.reranker_local_trust_remote_code || config.reranker_local_fp16) {
            return Err(Error::BadRequest(
                "Use an exported ONNX reranker graph for custom code or precision (D-061)".into(),
            ));
        }
        let (provider, model, path, tokenizer, batch, threads, timeout) = if onnx {
            (
                "onnx",
                config.reranker_onnx_model_id.as_str(),
                config.reranker_onnx_model_path.as_deref(),
                config.reranker_onnx_tokenizer_name_or_path.as_deref(),
                config.reranker_onnx_batch_size,
                config.reranker_onnx_threads,
                config.reranker_onnx_timeout,
            )
        } else {
            (
                "local",
                config.reranker_local_model.as_str(),
                None,
                None,
                config.reranker_local_batch_size,
                config.reranker_local_max_concurrent,
                config.reranker_local_timeout,
            )
        };
        let timeout = Duration::try_from_secs_f64(timeout)
            .ok()
            .filter(|time| !time.is_zero())
            .ok_or_else(|| {
                Error::BadRequest("Local reranker timeout must be positive and finite".into())
            })?;
        let batch_size = positive_size(batch, "local reranker batch size")?;
        let files = ModelFiles::new(model, None)?;
        let graph = match path {
            Some(path) => PathBuf::from(path),
            None => files.path(&config.reranker_onnx_file)?,
        };
        let tokenizer = match tokenizer {
            Some(tokenizer) => ModelFiles::new(tokenizer, None)?.tokenizer()?,
            None => files.tokenizer()?,
        };
        let length = if onnx {
            positive_size(config.reranker_onnx_max_tokens, "ONNX reranker token limit")?
        } else {
            8_192
        };
        let mut settings = RerankInitOptionsUserDefined::new()
            .with_environment(environment()?)
            .with_max_length(length);
        if threads != 0 {
            settings =
                settings.with_intra_threads(positive_size(threads, "ONNX reranker threads")?);
        }
        let cpu = onnx || cpu_only(config.reranker_local_force_cpu);
        if cpu {
            settings = settings.with_auto_device(AutoDevicePolicy::PreferCPU);
        }
        let graph = UserDefinedRerankingModel::new(graph, tokenizer);
        let model_name = model.to_owned();
        let model = TextRerank::try_new_from_user_defined(graph, settings)
            .context("initializing ONNX reranker")?;
        Ok(Self {
            provider,
            model_name,
            model: Arc::new(Mutex::new(model)),
            batch_size,
            pass_bytes: pass_bytes(cpu),
            timeout,
        })
    }
}

#[async_trait]
impl Reranker for LocalReranker {
    async fn rerank(&self, query: &str, docs: &[String]) -> Result<RerankResult> {
        if docs.is_empty() {
            return Ok(scored(self.provider, Vec::new()));
        }
        crate::rerank::trace_rerank(self.provider, &self.model_name, query, docs, async {
            let inference = async {
                let mut model = self.model.clone().lock_owned().await;
                let query = query.to_owned();
                let docs = docs.to_vec();
                let lengths: Vec<usize> = docs.iter().map(|doc| query.len() + doc.len()).collect();
                let passes = passes(&lengths, self.batch_size, self.pass_bytes);
                // Dropped with this future on timeout or disconnect, so the blocking
                // task stops after its current pass and releases the model.
                let caller = Arc::new(());
                let waiting = Arc::downgrade(&caller);
                let scores = tokio::task::spawn_blocking(move || -> Result<Vec<f64>> {
                    let mut scores = vec![0.0; docs.len()];
                    for pass in passes {
                        if waiting.strong_count() == 0 {
                            return Err(Error::Upstream("Local rerank was abandoned".into()));
                        }
                        let batch: Vec<&str> =
                            pass.iter().map(|&index| docs[index].as_str()).collect();
                        let hits = model
                            .rerank(query.as_str(), &batch, false, Some(batch.len()))
                            .context("scoring rerank candidates")?;
                        check_count(hits.len(), pass.len())?;
                        for hit in hits {
                            let index = *pass.get(hit.index).ok_or_else(|| {
                                Error::Upstream(
                                    "ONNX reranker returned an invalid document index".into(),
                                )
                            })?;
                            scores[index] = f64::from(hit.score);
                        }
                    }
                    Ok(scores)
                })
                .await;
                drop(caller);
                scores.context("running ONNX reranker")?
            };
            let scores = tokio::time::timeout(self.timeout, inference)
                .await
                .map_err(|_| Error::Upstream("Local reranker timed out".into()))??;
            Ok(scored(self.provider, scores))
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_group_similar_lengths_within_both_limits() {
        assert_eq!(passes(&[], 32, 100).len(), 0);
        // One oversized input runs alone; the rest fill passes, longest first.
        assert_eq!(
            passes(&[10, 500, 40, 0, 50], 3, 100),
            [vec![1], vec![4, 2], vec![0, 3]]
        );
        // The configured batch size still caps a pass of short inputs.
        assert_eq!(passes(&[1; 5], 2, 100).len(), 3);
        assert_eq!(passes(&[7, 9, 8], 32, usize::MAX), [vec![1, 2, 0]]);
    }

    #[test]
    fn macos_never_selects_core_ml() {
        assert!(cpu_only(true));
        assert_eq!(cpu_only(false), cfg!(target_os = "macos"));
    }
}
