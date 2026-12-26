//! Release probes for mixed traffic and knowledge publication on disposable seeds.
use super::{
    Arc, Context, Embeddings, HindsightConfig, Instant, MemoryEngine, PgStore, RequestContext,
    Result, Schema, TOPICS, Vector, ensure, retain_five, statistics, topic_request,
};
use futures_util::future::try_join_all;
use hs_core::telemetry::OperationTrace;
use hs_store::knowledge::{KnowledgePassage, KnowledgeSource, PassageWrite};
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
};

const LARGE: &str = "large-01";
const WRITES: &str = "arch-writes";

// Cumulative sums belong to just this writer. Readers emit distinct recall metrics.
fn phases(store: &PgStore) -> BTreeMap<String, f64> {
    store
        .telemetry()
        .render()
        .lines()
        .filter_map(|line| {
            if !line.contains("_phase_duration_seconds_sum{")
                || !(line.contains("_retain_") || line.contains("_knowledge_ingest_"))
            {
                return None;
            }
            let (_, fields) = line.split_once("phase=\"")?;
            let (name, _) = fields.split_once('"')?;
            let seconds = line.split_whitespace().nth(1)?.parse::<f64>().ok()?;
            Some((name.to_owned(), seconds * 1000.0))
        })
        .collect()
}

fn sample(
    case: &str,
    n: usize,
    ms: f64,
    current: &BTreeMap<String, f64>,
    last: &BTreeMap<String, f64>,
) {
    println!("duration,{case},{n},total,{ms:.6}");
    for (phase, sum) in current {
        let elapsed = sum - last.get(phase).copied().unwrap_or_default();
        println!("duration,{case},{n},{phase},{elapsed:.6}");
    }
}

pub(super) async fn run(store: &Arc<PgStore>, config: &HindsightConfig, mode: &str) -> Result<()> {
    let marker: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM hindsight_architecture_benchmark
         WHERE (fixture,initial_units,initial_links) IN (('doc18',2000000,8000000),('writes',101000,404000))
           AND initial_units = (SELECT count(*) FROM memory_units))"
    ).fetch_one(store.pool()).await?;
    ensure!(marker, "use a disposable architecture seed");
    let count = std::env::var("HINDSIGHT_ARCH_WRITE_SAMPLES")
        .map_or(Ok(if mode == "publish" { 10 } else { 200 }), |s| {
            s.parse::<usize>()
        })?;
    ensure!((5..=10000).contains(&count), "use 5–10000 samples");
    if mode == "publish" {
        return publication(store, count).await;
    }
    let (scope, clients) = mode
        .split_once('-')
        .context("use same-N, separate-N, or publish")?;
    ensure!(matches!(scope, "same" | "separate"), "unknown writer scope");
    let clients: usize = clients.parse()?;
    ensure!(matches!(clients, 0 | 1 | 4 | 8), "use 0, 1, 4 or 8 clients");
    let bank = if scope == "same" { LARGE } else { WRITES };
    let clean: bool = sqlx::query_scalar(
        "SELECT NOT EXISTS (SELECT 1 FROM documents WHERE bank_id=$1 AND id LIKE 'benchmark-retain-%')"
    )
    .bind(bank)
    .fetch_one(store.pool())
    .await?;
    ensure!(clean, "restore a fresh disposable copy before each trial");
    // Install the same bank-local candidate indexes as the full architecture gate
    // before warming either side. Clone a pre-indexed seed to amortize this step.
    store
        .maintain_vector_indexes(&Schema::public(), LARGE)
        .await?;
    let vectors: Vec<Vector> = sqlx::query_scalar(
        "SELECT embedding FROM memory_units WHERE bank_id='small-0001' ORDER BY id LIMIT 64",
    )
    .fetch_all(store.pool())
    .await?;
    ensure!(vectors.len() == 64, "missing 384-dimensional fixture");
    let engine = MemoryEngine::new(
        store.clone(),
        Arc::new(config.clone()),
        Arc::new(Embeddings(
            vectors.into_iter().map(|v| v.to_vec()).collect(),
        )),
    )?;
    mixed(store, &engine, mode, bank, clients, count).await
}

async fn mixed(
    store: &PgStore,
    engine: &MemoryEngine,
    mode: &str,
    bank: &str,
    clients: usize,
    count: usize,
) -> Result<()> {
    let ctx = RequestContext::default();
    retain_five(engine, bank, 0, &ctx).await?;
    let barrier = tokio::sync::Barrier::new(clients + 1);
    let done = AtomicBool::new(false);
    let readers = try_join_all((0..clients).map(|i| {
        let barrier = &barrier;
        let done = &done;
        let ctx = &ctx;
        async move {
            let mut spans = Vec::new();
            for n in 0.. {
                let query = topic_request(TOPICS[(i + n) % TOPICS.len()], "mid")?;
                let start = Instant::now();
                let result = engine.recall(LARGE, query, ctx).await?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                ensure!(!result.results.is_empty(), "empty recall");
                if n == 0 {
                    barrier.wait().await;
                } else {
                    spans.push(ms);
                    if done.load(Ordering::Acquire) {
                        break;
                    }
                }
            }
            Ok::<_, anyhow::Error>(spans)
        }
    }));
    let writer = async {
        barrier.wait().await;
        let mut previous = phases(store);
        let mut times = Vec::with_capacity(count);
        for i in 1..=count {
            let ms = retain_five(engine, bank, i, &ctx).await?;
            let current = phases(store);
            sample(mode, i, ms, &current, &previous);
            previous = current;
            times.push(ms);
        }
        done.store(true, Ordering::Release);
        Ok::<_, anyhow::Error>(times)
    };
    let (reads, times) = tokio::try_join!(readers, writer)?;
    let (mid, tail) = statistics(times);
    println!("mixed,{mode},retain,{mid:.3},{tail:.3},{count}");
    if clients > 0 {
        let reads: Vec<_> = reads.into_iter().flatten().collect();
        let n = reads.len();
        for (i, ms) in reads.iter().enumerate() {
            println!("reader,{mode},{i},{ms:.6}");
        }
        let (mid, tail) = statistics(reads);
        println!("mixed,{mode},recall,{mid:.3},{tail:.3},{n}");
    }
    Ok(())
}

fn passages(rows: i32, change: i32) -> Vec<PassageWrite> {
    (0..rows)
        .map(|i| {
            let edited = i < change;
            PassageWrite {
                passage: KnowledgePassage {
                    index: i,
                    text: Some(
                        if edited {
                            "altered details "
                        } else {
                            "compiler details "
                        }
                        .repeat(48),
                    ),
                    page: None,
                    start_ms: None,
                    end_ms: None,
                    media_key: None,
                },
                modality: "text".into(),
                embedding: vec![if edited { 0.3 } else { 0.1 }; 384],
                tokens: 128,
                asset: None,
                extra_vectors: vec![(
                    "window".into(),
                    0,
                    vec![if edited { 0.4 } else { 0.2 }; 384],
                )],
            }
        })
        .collect()
}

async fn publication(store: &PgStore, count: usize) -> Result<()> {
    let s = Schema::new("public")?;
    store.create_knowledge_bank(&s, WRITES).await?;
    let ctx = RequestContext::default();
    for rows in [128, 2048] {
        for (name, change) in [
            ("new", 0),
            ("identical", 0),
            ("partial", rows / 8),
            ("full", rows),
        ] {
            let mut times = Vec::new();
            for i in 0..=count {
                let source = KnowledgeSource {
                    document_id: format!("{name}-{rows}-{i}"),
                    filename: "long.md".into(),
                    content_type: "text/plain".into(),
                    media_type: "text".into(),
                    size_bytes: 0,
                    storage_key: "tmp".into(),
                    content_hash: "pass".into(),
                    tags: vec![],
                };
                sqlx::query(
                    "INSERT INTO kb_documents(bank_id,document_id,filename,content_type,media_type,storage_key,content_hash)
                     VALUES ($1,$2,$3,$4,$5,$6,$7)"
                )
                .bind(WRITES)
                .bind(&source.document_id)
                .bind(&source.filename)
                .bind(&source.content_type)
                .bind(&source.media_type)
                .bind(&source.storage_key)
                .bind(&source.content_hash)
                .execute(store.pool()).await?;
                let publish = |writes| {
                    OperationTrace::new(
                        store.telemetry().clone(),
                        store.trace_sink(),
                        WRITES,
                        "knowledge_ingest",
                        &ctx,
                    )
                    .scope(store.publish_knowledge_source(&s, WRITES, &source, writes, None))
                };
                if name != "new" {
                    ensure!(publish(passages(rows, 0)).await?.0);
                }
                let writes = passages(rows, change);
                let wal_start: String =
                    sqlx::query_scalar("SELECT pg_current_wal_insert_lsn()::text")
                        .fetch_one(store.pool())
                        .await?;
                let previous = phases(store);
                let start = Instant::now();
                ensure!(publish(writes).await?.0);
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                if i > 0 {
                    let bytes: i64 = sqlx::query_scalar(
                        "SELECT pg_wal_lsn_diff(pg_current_wal_insert_lsn(),$1::pg_lsn)::bigint",
                    )
                    .bind(&wal_start)
                    .fetch_one(store.pool())
                    .await?;
                    println!("wal,{name}-{rows},{i},{bytes}");
                    sample(
                        &format!("{name}-{rows}"),
                        i,
                        elapsed,
                        &phases(store),
                        &previous,
                    );
                    times.push(elapsed);
                }
                let actual: (i64,i64,i64) = sqlx::query_as(
                    "SELECT count(*),
                            count(*) FILTER(WHERE p.text LIKE 'altered%' AND (p.embedding::real[])[1]=0.3::real
                                                AND (v.embedding::real[])[1]=0.4::real),
                            count(*) FILTER (WHERE p.search_vector=to_tsvector('simple',p.text))
                     FROM kb_passages p JOIN kb_passage_vectors v USING(bank_id,document_id,idx)
                     WHERE p.bank_id=$1 AND p.document_id=$2"
                ).bind(WRITES).bind(&source.document_id).fetch_one(store.pool()).await?;
                ensure!(
                    actual == (i64::from(rows), i64::from(change), i64::from(rows)),
                    "unexpected stored passages {actual:?}"
                );
            }
            let (mid, tail) = statistics(times);
            println!("publish,{name},{rows},{mid:.3},{tail:.3},{count}");
        }
    }
    Ok(())
}
