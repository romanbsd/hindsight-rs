//! Manual benchmark gate for the two seeded, disposable PG18 workloads.

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use hs_core::{RequestContext, config::HindsightConfig};
use hs_engine::{
    MemoryEngine,
    recall::RecallRequest,
    retain::{RetainItem, RetainOptions},
};
use hs_models::{
    embed::{Embedder, ProviderInfo},
    rerank::Reranker,
};
use hs_store::{PgStore, Schema, Vector};
use serde::Deserialize;
use serde_json::{Value, json};
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{method, path},
};

#[path = "architecture/writes.rs"]
mod writes;

const TOPICS: [&str; 8] = [
    "compiler", "travel", "garden", "music", "research", "database", "project", "family",
];

struct Embeddings(Vec<Vec<f32>>);

impl Embeddings {
    fn vector(&self, text: &str) -> Vec<f32> {
        let index = text.bytes().fold(0_usize, |seed, byte| {
            seed.wrapping_mul(31).wrapping_add(usize::from(byte))
        }) % self.0.len();
        self.0[index].clone()
    }
}

#[async_trait::async_trait]
impl Embedder for Embeddings {
    fn dimension(&self) -> usize {
        384
    }
    async fn embed_documents(&self, texts: &[String]) -> hs_core::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|text| self.vector(text)).collect())
    }
    async fn embed_query(&self, text: &str) -> hs_core::Result<Vec<f32>> {
        Ok(self.vector(text))
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "benchmark",
            model: "deterministic-384".into(),
            dimension: 384,
        }
    }
}

fn statistics(mut samples: Vec<f64>) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    let midpoint = samples.len() / 2;
    let median = if samples.len().is_multiple_of(2) {
        f64::midpoint(samples[midpoint - 1], samples[midpoint])
    } else {
        samples[midpoint]
    };
    let p95 = samples[(samples.len() * 95).div_ceil(100) - 1];
    (median, p95)
}

async fn stub() -> MockServer {
    let provider = MockServer::start().await;
    let counter = AtomicUsize::new(0);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_: &Request| {
            let id = counter.fetch_add(1, Ordering::Relaxed);
            let output = json!({
                "facts": [{
                    "what": format!("Benchmark retained statement {id} about compiler design and indexing."),
                    "fact_kind": "event", "fact_type": "world", "who": "N/A", "when": "N/A",
                    "where": "N/A", "entities": [], "causal_relations": null
                }]
            }).to_string();
            ResponseTemplate::new(200).set_body_json(json!({
                "id": "benchmark", "object": "chat.completion", "created": 0, "model": "fixture",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": output}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3200, "completion_tokens": 70, "total_tokens": 3270}
            }))
        }).mount(&provider).await;
    Mock::given(method("POST"))
        .and(path("/v1/rerank"))
        .respond_with(|req: &Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let count = body["documents"].as_array().map_or(0, Vec::len);
            let results: Vec<_> = (0..count)
                .map(|index| {
                    let fraction = f64::from(u32::try_from(index).unwrap_or(u32::MAX))
                        / f64::from(u32::try_from(count.max(1)).unwrap_or(u32::MAX));
                    json!({"index": index, "relevance_score": 1.0 - fraction * 0.5})
                })
                .collect();
            ResponseTemplate::new(200).set_body_json(json!({"results": results}))
        })
        .mount(&provider)
        .await;
    provider
}

fn topic_request(topic: &str, budget: &str) -> Result<RecallRequest> {
    Ok(serde_json::from_value(json!({
        "query": format!("What do the notebook entries say about {topic}?"),
        "budget": budget, "max_tokens": 4096, "query_timestamp": "2025-06-01T00:00:00Z",
        "temporal_window": {"start": "2025-01-01T00:00:00Z", "end": "2025-01-31T00:00:00Z"}
    }))?)
}

async fn recall_samples(
    engine: &MemoryEngine,
    bank: &str,
    label: &str,
    samples: usize,
) -> Result<Vec<Vec<String>>> {
    let ctx = RequestContext::default();
    let mut top_tens = Vec::new();
    for budget in ["low", "mid", "high"] {
        let mut timing = Vec::new();
        for iteration in 0..samples + 3 {
            let topic = TOPICS[iteration % TOPICS.len()];
            let request = topic_request(topic, budget)?;
            let started = Instant::now();
            let result = engine.recall(bank, request, &ctx).await?;
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            ensure!(
                !result.results.is_empty(),
                "empty recall for {bank}/{budget}"
            );
            if iteration < TOPICS.len() {
                top_tens.push(
                    result
                        .results
                        .iter()
                        .take(10)
                        .map(|row| row.id.to_string())
                        .collect(),
                );
            }
            if iteration >= 3 {
                timing.push(elapsed);
            }
        }
        let (p50, p95) = statistics(timing);
        println!("recall,{label},{budget},{p50:.3},{p95:.3},{samples}");
    }
    Ok(top_tens)
}

async fn retain_five(
    engine: &MemoryEngine,
    bank: &str,
    iteration: usize,
    ctx: &RequestContext,
) -> Result<f64> {
    let items = (0..5)
        .map(|i| {
            serde_json::from_value(json!({
                "content": format!("Compiler indexing benchmark document {iteration}-{i}."),
                "document_id": format!("benchmark-retain-{iteration}-{i}"),
                "timestamp": "2025-01-15T00:00:00Z"
            }))
        })
        .collect::<std::result::Result<Vec<RetainItem>, _>>()?;
    let start = Instant::now();
    let outcome = engine
        .retain_batch(bank, items, RetainOptions::default(), ctx)
        .await?;
    let facts: usize = outcome.unit_ids.iter().map(Vec::len).sum();
    ensure!(facts == 5, "stub retain lost facts");
    Ok(start.elapsed().as_secs_f64() * 1000.0)
}

async fn retain_samples(engine: &MemoryEngine, bank: &str, samples: usize) -> Result<()> {
    let ctx = RequestContext::default();
    let mut times = Vec::new();
    for iteration in 0..=samples {
        let elapsed = retain_five(engine, bank, iteration, &ctx).await?;
        if iteration != 0 {
            times.push(elapsed);
        }
    }
    let elapsed: f64 = times.iter().sum();
    let (p50, p95) = statistics(times);
    println!(
        "retain,{bank},docs_per_batch=5,{p50:.3},{p95:.3},facts_per_second={:.3}",
        f64::from(u32::try_from(samples)?) * 5000.0 / elapsed
    );
    Ok(())
}

async fn planning(
    store: &PgStore,
    label: &str,
    bank: &str,
    vector: &[f32],
    count: usize,
) -> Result<()> {
    let mut p = Vec::new();
    let mut e = Vec::new();
    for i in 0..count + 2 {
        let report: Value = sqlx::query_scalar("EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) SELECT id FROM memory_units WHERE bank_id=$1 AND fact_type='world' ORDER BY embedding <=> $2::vector LIMIT 100")
            .bind(bank).bind(Vector::from(vector.to_vec())).persistent(false).fetch_one(store.pool()).await?;
        if i >= 2 {
            p.push(
                report[0]["Planning Time"]
                    .as_f64()
                    .context("planning time")?,
            );
            e.push(
                report[0]["Execution Time"]
                    .as_f64()
                    .context("execution time")?,
            );
        }
    }
    let (planning_p50, planning_p95) = statistics(p);
    let (execution_p50, execution_p95) = statistics(e);
    println!(
        "planning,{label},{bank},{planning_p50:.3},{planning_p95:.3},{execution_p50:.3},{execution_p95:.3}"
    );
    Ok(())
}

#[derive(Deserialize)]
struct RerankGolden {
    query: String,
    texts: Vec<String>,
    scores: Vec<f64>,
}

fn spearman(reference: &[f64], candidate: &[f64]) -> f64 {
    let ranks = |scores: &[f64]| {
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&i, &j| scores[i].total_cmp(&scores[j]));
        let mut ranks = vec![0.0; scores.len()];
        let mut start = 0;
        while start < order.len() {
            let end = start
                + order[start..]
                    .partition_point(|&i| scores[i].total_cmp(&scores[order[start]]).is_eq());
            let average = f64::from(u32::try_from(start + end - 1).unwrap_or(u32::MAX)) / 2.0;
            for &index in &order[start..end] {
                ranks[index] = average;
            }
            start = end;
        }
        ranks
    };
    let count = f64::from(u32::try_from(reference.len()).unwrap_or(0));
    let mean = (count - 1.0) / 2.0;
    let (reference_ranks, candidate_ranks) = (ranks(reference), ranks(candidate));
    let (mut cross, mut reference_squared, mut candidate_squared) = (0.0, 0.0, 0.0);
    for (reference_rank, candidate_rank) in reference_ranks.iter().zip(candidate_ranks) {
        let reference_delta = reference_rank - mean;
        let candidate_delta = candidate_rank - mean;
        cross += reference_delta * candidate_delta;
        reference_squared += reference_delta * reference_delta;
        candidate_squared += candidate_delta * candidate_delta;
    }
    cross / (reference_squared * candidate_squared).sqrt()
}

async fn open_local_reranker(root: std::path::PathBuf) -> Result<Arc<dyn Reranker>> {
    let config: HindsightConfig = serde_json::from_value(json!({
        "reranker_provider": "onnx", "reranker_onnx_model_path": root.join("onnx/model.onnx"),
        "reranker_onnx_tokenizer_name_or_path": root, "reranker_onnx_batch_size": 32, "reranker_onnx_threads": 2
    }))?;
    Ok(hs_models::rerank::from_config(&config).await?)
}

async fn local_rerank(samples: usize) -> Result<()> {
    let Some(root) = std::env::var_os("HINDSIGHT_ARCH_RERANK_MODEL") else {
        ensure!(
            std::env::var_os("HINDSIGHT_ARCH_LOCAL_ONLY").is_none(),
            "set HINDSIGHT_ARCH_RERANK_MODEL for the local-only gate"
        );
        println!("local_rerank,asset_path_unset");
        return Ok(());
    };
    let golden: RerankGolden =
        serde_json::from_str(include_str!("../tests/golden/architecture_rerank.json"))?;
    ensure!(
        golden.texts.len() == 50 && golden.scores.len() == golden.texts.len(),
        "expected 50 pinned Python scores"
    );
    let mut models = vec![("base", open_local_reranker(root.into()).await?)];
    if let Some(candidate) = std::env::var_os("HINDSIGHT_ARCH_QUANT_RERANK_MODEL") {
        models.push(("int8", open_local_reranker(candidate.into()).await?));
    }
    for (label, model) in &models {
        let candidate = model.rerank(&golden.query, &golden.texts).await?;
        let correlation = spearman(&candidate.scores, &golden.scores);
        ensure!(
            candidate.scores.len() == golden.texts.len() && correlation.is_finite(),
            "invalid {label} scores"
        );
        if *label == "base" {
            ensure!(correlation >= 0.99, "base rerank Spearman {correlation}");
        }
        println!(
            "rerank_parity,{label},{},spearman={correlation:.6},meets_gate={}",
            golden.texts.len(),
            correlation >= 0.99
        );
    }
    let docs: Vec<_> = (0..300)
        .map(|i| {
            let n = i * 137 % 300;
            format!(
                "{} — example {}",
                golden.texts[n % golden.texts.len()],
                n / golden.texts.len()
            )
        })
        .collect();
    rerank_counts(&models, &golden.query, &docs, samples.min(7)).await?;
    same_query_batch(models[0].1.as_ref(), &golden.query, &docs).await
}

async fn rerank_counts(
    models: &[(&str, Arc<dyn Reranker>)],
    query: &str,
    docs: &[String],
    samples: usize,
) -> Result<()> {
    let mut rankings = Vec::new();
    for count in [50, 100, 300] {
        let mut timings = vec![Vec::new(); models.len()];
        let mut scores = vec![Vec::new(); models.len()];
        for (_, model) in models {
            let _ = model.rerank(query, &docs[..count]).await?;
        }
        for trial in 0..samples {
            for offset in 0..models.len() {
                let i = (trial + offset) % models.len();
                let start = Instant::now();
                let result = models[i].1.rerank(query, &docs[..count]).await?;
                timings[i].push(start.elapsed().as_secs_f64() * 1000.0);
                ensure!(result.scores.len() == count, "local rerank lost scores");
                scores[i] = result.scores;
            }
        }
        for (i, ((label, _), timings)) in models.iter().zip(timings).enumerate() {
            let mut ranked: Vec<_> = (0..count).collect();
            ranked.sort_by(|&a, &b| {
                scores[i][b]
                    .total_cmp(&scores[i][a])
                    .then_with(|| a.cmp(&b))
            });
            ranked.truncate(10);
            rankings.push((*label, count, ranked));
            let (p50, p95) = statistics(timings);
            println!("local_rerank,{label},{count},batch=32,{p50:.3},{p95:.3}");
        }
    }
    let (_, _, full) = rankings
        .iter()
        .find(|(label, count, _)| *label == "base" && *count == 300)
        .context("full rerank")?;
    for (label, count, rank) in &rankings {
        println!(
            "candidate_cap,{label},{count},top10_overlap={}",
            rank.iter().filter(|id| full.contains(id)).count()
        );
    }
    Ok(())
}

async fn same_query_batch(model: &dyn Reranker, query: &str, docs: &[String]) -> Result<()> {
    // Same-query requests can share one native pass; heterogeneous queries are
    // not representable by the current FastEmbed rerank API.
    let mut serial_times = Vec::new();
    let mut combined_times = Vec::new();
    let mut max_difference = 0.0_f64;
    for trial in 0..5 {
        let mut results = [Vec::new(), Vec::new()];
        for mode in [trial % 2, 1 - trial % 2] {
            let start = Instant::now();
            if mode == 0 {
                for group in docs.chunks(75) {
                    results[0].extend(model.rerank(query, group).await?.scores);
                }
                serial_times.push(start.elapsed().as_secs_f64() * 1000.0);
            } else {
                results[1] = model.rerank(query, docs).await?.scores;
                combined_times.push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        ensure!(
            results.iter().all(|v| v.len() == 300),
            "reranker batching size mismatch"
        );
        max_difference = max_difference.max(
            results[0]
                .iter()
                .zip(&results[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max),
        );
    }
    println!(
        "same_query_batch,serial_ms={:.3},combined_ms={:.3},max_score_difference={max_difference:.8}",
        statistics(serial_times).0,
        statistics(combined_times).0
    );
    Ok(())
}

fn bench_config(database: &str, fixture: &MockServer) -> Result<HindsightConfig> {
    let mut config: HindsightConfig = serde_json::from_value(json!({
        "database_url": database, "db_pool_min_size": 2, "db_pool_max_size": 8,
        "vector_index_min_rows": 10000, "enable_observations": false,
        "llm": {"provider": "openai", "base_url": format!("{}/v1", fixture.uri()), "api_key": "benchmark", "model": "fixture"},
        "reranker_provider": "siliconflow", "reranker_siliconflow_base_url": format!("{}/v1", fixture.uri()),
        "reranker_siliconflow_api_key": "benchmark"
    }))?;
    // The write fixture can build three large HNSW indexes before warm-up.
    config.db_command_timeout = config.db_statement_timeout;
    if std::env::var_os("HINDSIGHT_ARCH_SPLIT_POOL").is_some() {
        config.read_database_url = config.database_url.clone();
        config.read_db_pool_min_size = 1;
        config.db_pool_min_size = 1;
        config.read_db_pool_max_size = 6;
        config.db_pool_max_size = 2;
    }
    Ok(config)
}

#[tokio::main]
async fn main() -> Result<()> {
    let samples: usize = std::env::var("HINDSIGHT_ARCH_BENCH_SAMPLES")
        .unwrap_or_else(|_| "15".into())
        .parse()?;
    ensure!((5..=100).contains(&samples), "use 5–100 samples");
    if std::env::var_os("HINDSIGHT_ARCH_LOCAL_ONLY").is_some() {
        return local_rerank(samples).await;
    }
    let database = std::env::var("HINDSIGHT_ARCH_BENCH_DATABASE_URL")
        .context("set a disposable seeded database URL")?;
    let fixture = stub().await;
    let mode = std::env::var("HINDSIGHT_ARCH_WRITES").ok();
    let config = bench_config(&database, &fixture)?;
    let store = Arc::new(PgStore::connect(&config).await?);
    if let Some(mode) = mode {
        return writes::run(&store, &config, &mode).await;
    }
    let banks: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM banks WHERE bank_id LIKE 'small-%' OR bank_id LIKE 'large-%'",
    )
    .fetch_one(store.pool())
    .await?;
    let marker: Option<String> =
        sqlx::query_scalar("SELECT to_regclass('public.hindsight_architecture_benchmark')::text")
            .fetch_one(store.pool())
            .await?;
    ensure!(
        marker.is_some(),
        "benchmark database is missing the disposable seed marker"
    );
    let fixture: (String, i64, i64) = sqlx::query_as(
        "SELECT fixture,initial_units,initial_links FROM hindsight_architecture_benchmark",
    )
    .fetch_one(store.pool())
    .await?;
    ensure!(
        banks == 1010 && fixture == ("doc18".into(), 2_000_000, 8_000_000),
        "benchmark database is not the expected disposable seed"
    );
    let unit_count: i64 = sqlx::query_scalar("SELECT count(*) FROM memory_units")
        .fetch_one(store.pool())
        .await?;
    let existing_hnsw: i64 = sqlx::query_scalar("SELECT count(*) FROM pg_indexes WHERE schemaname='public' AND tablename='memory_units' AND indexdef ILIKE '%USING hnsw%'").fetch_one(store.pool()).await?;
    ensure!(
        unit_count == 2_000_000 && existing_hnsw == 0,
        "benchmark requires the fresh two-million-unit seed before HNSW and retain writes"
    );
    let exact_vectors: Vec<Vector> = sqlx::query_scalar(
        "SELECT embedding FROM memory_units WHERE bank_id='small-0001' ORDER BY id LIMIT 64",
    )
    .fetch_all(store.pool())
    .await?;
    let vectors: Vec<_> = exact_vectors.into_iter().map(|v| v.to_vec()).collect();
    let vector = vectors.first().context("seed vectors")?.clone();
    let engine = MemoryEngine::new(
        store.clone(),
        Arc::new(config),
        Arc::new(Embeddings(vectors)),
    )?;
    println!("metric,workload,variant,p50_ms,p95_ms,samples_or_rate");
    planning(&store, "small_no_hnsw", "small-0001", &vector, 9).await?;
    planning(&store, "large_no_hnsw", "large-01", &vector, 9).await?;
    recall_samples(&engine, "small-0001", "small_exact", samples).await?;
    let exact = recall_samples(&engine, "large-01", "large_exact", samples).await?;
    let schema = Schema::new("public")?;
    let indexes = store.maintain_vector_indexes(&schema, "large-01").await?;
    ensure!(indexes == 3, "expected all three fact-type indexes");
    println!("hnsw_indexes_built,{indexes}");
    planning(&store, "large_hnsw", "large-01", &vector, 9).await?;
    let approximate = recall_samples(&engine, "large-01", "large_hnsw", samples).await?;
    ensure!(approximate.len() == exact.len(), "unmatched query samples");
    let mut matches = 0;
    let mut exact_count = 0;
    let mut approximate_count = 0;
    let mut minimum = 10;
    for (reference, indexed) in exact.iter().zip(&approximate) {
        let overlap = indexed.iter().filter(|id| reference.contains(id)).count();
        matches += overlap;
        exact_count += reference.len();
        approximate_count += indexed.len();
        minimum = minimum.min(overlap);
    }
    println!(
        "hnsw_top10_overlap,{matches},exact={exact_count},approximate={approximate_count},queries={},minimum={minimum}",
        exact.len()
    );
    retain_samples(&engine, "small-0001", 5).await?;
    retain_samples(&engine, "large-01", 5).await?;
    local_rerank(samples).await?;
    Ok(())
}
