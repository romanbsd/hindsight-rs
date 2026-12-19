#![cfg(feature = "local-models")]

use std::{fs, num::NonZeroUsize, path::PathBuf, time::Duration};

use hs_core::config::HindsightConfig;
use hs_models::{
    embed::{self, Embedder},
    rerank,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Golden {
    query: String,
    texts: Vec<String>,
    embeddings: Vec<Vec<f32>>,
    scores: Vec<f32>,
}

#[tokio::test]
#[ignore = "requires the pinned ONNX model directories and the Python parity fixture"]
async fn local_models_match_python_reference() {
    let root = PathBuf::from(
        std::env::var_os("HINDSIGHT_MODEL_PARITY_DIR").expect("set HINDSIGHT_MODEL_PARITY_DIR"),
    );
    let golden: Golden =
        serde_json::from_slice(&fs::read(root.join("golden.json")).unwrap()).unwrap();
    assert_eq!(golden.texts.len(), 50);
    let config: HindsightConfig = serde_json::from_value(json!({
        "embeddings_local_model":root.join("bge-small-en-v1.5"),
        "embeddings_local_force_cpu":true,
        "reranker_local_model":root.join("hs-rerank-1"),
        "reranker_local_force_cpu":true,
    }))
    .unwrap();
    let embedder = embed::from_config(&config).await.unwrap();
    assert_eq!(embedder.dimension(), 384);
    let coalescer = embed::CoalescingEmbedder::new(
        embedder.clone(),
        NonZeroUsize::new(50).unwrap(),
        Duration::ZERO,
    )
    .unwrap();
    let vectors = coalescer
        .embed_documents_owned(golden.texts.clone())
        .await
        .unwrap();
    let min_cosine = vectors
        .iter()
        .zip(&golden.embeddings)
        .map(|(actual, expected)| cosine(actual, expected))
        .fold(1.0, f64::min);
    assert!(
        min_cosine >= 0.999,
        "minimum embedding cosine was {min_cosine}"
    );
    let onnx: HindsightConfig = serde_json::from_value(json!({
        "embeddings_provider":"onnx",
        "embeddings_onnx_model_id":root.join("bge-small-en-v1.5"),
        "embeddings_onnx_pooling":"cls",
        "embeddings_onnx_output_name":"last_hidden_state",
    }))
    .unwrap();
    let onnx = embed::from_config(&onnx).await.unwrap();
    let vectors = onnx
        .embed_documents_owned(vec![golden.texts[0].clone()])
        .await
        .unwrap();
    let expected = embedder
        .embed_documents(&[format!("passage: {}", golden.texts[0])])
        .await
        .unwrap();
    assert!(cosine(&vectors[0], &expected[0]) >= 0.999);
    let norm = vectors[0]
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>();
    assert!((norm - 1.0).abs() < 1e-6);
    let expected = embedder
        .embed_query(&format!("query: {}", golden.query))
        .await
        .unwrap();
    let query = onnx.embed_query(&golden.query).await.unwrap();
    assert!(cosine(&query, &expected) >= 0.999);
    let queries = [
        golden.query.clone(),
        golden.texts[0].clone(),
        golden.texts[1].clone(),
    ];
    let mut batch_cosine = 1.0_f64;
    for backend in [onnx.as_ref(), &coalescer as &dyn Embedder] {
        let vectors = backend.embed_queries(&queries).await.unwrap();
        assert_eq!(vectors.len(), queries.len());
        for (text, vector) in queries.iter().zip(vectors) {
            let direct = backend.embed_query(text).await.unwrap();
            batch_cosine = batch_cosine.min(cosine(&vector, &direct));
        }
    }
    assert!(
        batch_cosine >= 0.999,
        "query batch minimum cosine {batch_cosine}"
    );
    println!("Local and ONNX query batch minimum cosine {batch_cosine:.6}");
    let reranker = rerank::from_config(&config).await.unwrap();
    let scores = reranker
        .rerank(&golden.query, &golden.texts)
        .await
        .unwrap()
        .scores;
    let correlation = spearman(&scores, &golden.scores);
    assert!(
        correlation >= 0.99,
        "reranker Spearman correlation was {correlation}"
    );
    println!("50 documents: minimum cosine {min_cosine:.6}; reranker Spearman {correlation:.6}");
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let dot = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>();
    let norm = |vector: &[f32]| {
        vector
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    dot / (norm(a) * norm(b))
}

fn spearman(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let ranks = |scores: &[f32]| {
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
        let mut ranks = vec![0.0; scores.len()];
        for (rank, index) in order.into_iter().enumerate() {
            ranks[index] = f64::from(u32::try_from(rank).unwrap());
        }
        ranks
    };
    let squared_difference = ranks(a)
        .into_iter()
        .zip(ranks(b))
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>();
    let n = f64::from(u32::try_from(a.len()).unwrap());
    1.0 - (6.0 * squared_difference) / (n * (n * n - 1.0))
}
