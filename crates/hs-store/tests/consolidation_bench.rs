//! Reproducible release comparisons against disposable PostgreSQL 18.
use hs_core::{
    config::HindsightConfig,
    tokens::Encoding,
    types::{FactType, MemoryId},
};
use hs_store::{
    BankDefaults, ConsolidationHit, ConsolidationProbe, ConsolidationSearch,
    ConsolidationTwinProbe, NewUnit, ObservationRewrite, PgStore, Schema, Vector, tags::TagFilter,
};
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    time::{Duration, Instant},
};
use uuid::Uuid;

fn report(label: &str, mut old: Vec<Duration>, mut new: Vec<Duration>) {
    old.sort_unstable();
    new.sort_unstable();
    eprintln!(
        "{label}: baseline {:?}, candidate {:?}",
        old[old.len() / 2],
        new[new.len() / 2]
    );
}

async fn fixture() -> (PgStore, String) {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_consolidation_bench_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    store.ensure_embedding_dimension(&schema, 3).await.unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    (store, name)
}

fn fact(n: usize, words: usize) -> NewUnit {
    let mut unit = NewUnit::new(
        format!(
            "Fact {n}: {}",
            "A source document records evidence. ".repeat(words)
        ),
        FactType::World,
    );
    unit.tags = vec![format!("scope:{}", n % 12)];
    unit.embedding = Some(Vector::from(vec![1., 0.1, 0.]));
    unit
}

fn observation(n: usize, source: MemoryId) -> NewUnit {
    let mut row = NewUnit::new(format!("Observation {n}"), FactType::Observation);
    // Distinct directions so the semantic comparison has an unambiguous answer.
    #[allow(clippy::cast_precision_loss)]
    let angle = (n as f32) * 0.0007;
    row.embedding = Some(Vector::from(vec![angle.cos(), angle.sin(), 0.1]));
    if !n.is_multiple_of(12) {
        row.tags = vec![format!("scope:{}", n % 12)];
    }
    row.source_memory_ids = vec![source, source];
    row
}

fn fair_ids<'a>(
    rows: impl Iterator<Item = (MemoryId, &'a [String])>,
    limit: usize,
) -> Vec<MemoryId> {
    let mut chosen = Vec::new();
    let mut quota = HashMap::<&[String], usize>::new();
    let mut overflow = Vec::new();
    for (id, tags) in rows {
        let count = quota.entry(tags).or_default();
        if *count < limit.div_ceil(12) {
            *count += 1;
            chosen.push(id);
            if chosen.len() == limit {
                return chosen;
            }
        } else {
            overflow.push(id);
        }
    }
    let remaining = limit - chosen.len();
    chosen.extend(overflow.into_iter().take(remaining));
    chosen
}

async fn compare_schedule(store: &PgStore, s: &Schema<'_>) {
    for limit in [10, 100, 500] {
        let mut full = Vec::new();
        let mut staged = Vec::new();
        let mut expected = None;
        for trial in 0..7 {
            for headers in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                let ids = if headers {
                    let rows = store
                        .consolidation_headers(s, "bank", &TagFilter::default(), limit * 5)
                        .await
                        .unwrap();
                    let ids = fair_ids(
                        rows.iter().map(|row| (row.id, row.tags.as_slice())),
                        usize::try_from(limit).unwrap(),
                    );
                    let hydrated = store.consolidation_units(s, "bank", &ids).await.unwrap();
                    assert_eq!(hydrated.len(), ids.len());
                    let by_id: HashMap<_, _> = hydrated.iter().map(|row| (row.id, row)).collect();
                    ids.into_iter()
                        .map(|id| (id, by_id[&id].text.len()))
                        .collect::<Vec<_>>()
                } else {
                    let rows = store
                        .consolidation_facts(s, "bank", &TagFilter::default(), limit * 5)
                        .await
                        .unwrap();
                    let ids = fair_ids(
                        rows.iter().map(|row| (row.id, row.tags.as_slice())),
                        usize::try_from(limit).unwrap(),
                    );
                    let by_id: HashMap<_, _> = rows.iter().map(|row| (row.id, row)).collect();
                    ids.into_iter()
                        .map(|id| (id, by_id[&id].text.len()))
                        .collect()
                };
                assert_eq!(&ids, expected.get_or_insert_with(|| ids.clone()));
                if trial > 0 {
                    if headers {
                        staged.push(start.elapsed());
                    } else {
                        full.push(start.elapsed());
                    }
                }
            }
        }
        report(
            &format!("fair selection {limit} of {}", limit * 5),
            full,
            staged,
        );
    }
}

async fn compare_evidence(store: &PgStore, s: &Schema<'_>, sources: &[MemoryId]) {
    let encoding = Encoding::default();
    for (count, budget) in [(20, 256), (200, 256), (200, 4096)] {
        let ids = &sources[..count];
        let mut full = Vec::new();
        let mut staged = Vec::new();
        let mut expected = None;
        let mut fetched = 0;
        for trial in 0..7 {
            for prefixes in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                let mut rows = if prefixes {
                    let mut complete = Vec::new();
                    let mut unresolved = Vec::new();
                    for prefix in store
                        .consolidation_evidence_prefixes(
                            s,
                            "bank",
                            ids,
                            i32::try_from((budget * 12 + 1024).max(4096)).unwrap(),
                        )
                        .await
                        .unwrap()
                    {
                        if prefix.complete {
                            complete.push(prefix.evidence);
                        } else if !encoding.prefix_exceeds_budget(&prefix.evidence.text, budget) {
                            unresolved.push(prefix.evidence.id);
                        }
                    }
                    fetched = unresolved.len();
                    complete.extend(
                        store
                            .consolidation_evidence(s, "bank", &unresolved)
                            .await
                            .unwrap(),
                    );
                    complete
                } else {
                    store.consolidation_evidence(s, "bank", ids).await.unwrap()
                };
                rows.retain(|row| encoding.count_at_most(&row.text, budget).is_some());
                let result: HashMap<_, _> =
                    rows.into_iter().map(|row| (row.id, row.text)).collect();
                assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
                if trial > 0 {
                    if prefixes {
                        staged.push(start.elapsed());
                    } else {
                        full.push(start.elapsed());
                    }
                }
            }
        }
        report(
            &format!("evidence {count} cap={budget} full fallbacks={fetched}"),
            full,
            staged,
        );
    }
}

async fn compare_twins(store: &PgStore, s: &Schema<'_>, rows: &[NewUnit], obs_ids: &[MemoryId]) {
    let scope = ["scope:1".to_owned()];
    for count in [1, 8, 32] {
        let indices: Vec<_> = (0..count).map(|n| n * 12 + 1).collect();
        let vectors: Vec<_> = indices
            .iter()
            .map(|&n| rows[n].embedding.as_ref().unwrap().to_vec())
            .collect();
        let probes: Vec<_> = vectors
            .iter()
            .zip(indices)
            .map(|(embedding, n)| ConsolidationTwinProbe {
                embedding,
                exclude: Some(obs_ids[n]),
            })
            .collect();
        let mut single = Vec::new();
        let mut batch = Vec::new();
        let mut expected = None;
        for trial in 0..7 {
            for batched in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                let result = if batched {
                    store
                        .consolidation_twins(s, "bank", &scope, &probes, 0.95)
                        .await
                        .unwrap()
                        .into_iter()
                        .map(|row| row.map(|row| row.id))
                        .collect::<Vec<_>>()
                } else {
                    let mut result = Vec::new();
                    for probe in &probes {
                        result.push(
                            store
                                .consolidation_twins(
                                    s,
                                    "bank",
                                    &scope,
                                    std::slice::from_ref(probe),
                                    0.95,
                                )
                                .await
                                .unwrap()
                                .pop()
                                .flatten()
                                .map(|row| row.id),
                        );
                    }
                    result
                };
                assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
                if trial > 0 {
                    if batched {
                        batch.push(start.elapsed());
                    } else {
                        single.push(start.elapsed());
                    }
                }
            }
        }
        report(&format!("semantic twins n={count}"), single, batch);
    }
}

async fn compare_writes(store: &PgStore, s: &Schema<'_>, obs_ids: &[MemoryId], source: MemoryId) {
    let table = s.qualify("memory_units");
    let history = s.qualify("observation_history");
    for count in [1, 8, 32] {
        let mut updates: Vec<_> = (0..count).map(|n| observation(n + 5000, source)).collect();
        for unit in &mut updates {
            unit.text.push_str(" updated");
        }
        let creates: Vec<_> = (0..count).map(|n| observation(n + 6000, source)).collect();
        let rewrites: Vec<_> = obs_ids
            .iter()
            .zip(&updates)
            .map(|(&id, unit)| ObservationRewrite { id, unit })
            .collect();
        let update_ids = &obs_ids[..count];
        let mut single = Vec::new();
        let mut batch = Vec::new();
        let mut expected = None;
        for trial in 0..7 {
            for batched in [trial % 2 == 0, trial % 2 != 0] {
                let mut tx = store.pool().begin().await.unwrap();
                let start = Instant::now();
                let inserted = if batched {
                    store
                        .update_observations_with_history(&mut tx, s, "bank", &rewrites, Some(2))
                        .await
                        .unwrap();
                    store
                        .insert_observations(&mut tx, s, "bank", &creates)
                        .await
                        .unwrap()
                } else {
                    for rewrite in &rewrites {
                        store
                            .update_observation_with_history(
                                &mut tx,
                                s,
                                "bank",
                                rewrite.id,
                                rewrite.unit,
                                Some(2),
                            )
                            .await
                            .unwrap();
                    }
                    let mut added = Vec::new();
                    for unit in &creates {
                        added.push(
                            store
                                .insert_observation(&mut tx, s, "bank", unit)
                                .await
                                .unwrap(),
                        );
                    }
                    added
                };
                let elapsed = start.elapsed();
                let ids: Vec<_> = update_ids.iter().chain(&inserted).copied().collect();
                let data:Vec<Value>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_object('text',text,'tags',tags,'sources',source_memory_ids,'proof',proof_count,'event',event_date,'search',search_vector::text,'embedding',embedding::text) FROM {table} WHERE id=ANY($1) ORDER BY text")))
                    .bind(&ids).fetch_all(&mut *tx).await.unwrap();
                let prior:Vec<Value>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT content FROM {history} WHERE observation_id=ANY($1) ORDER BY observation_id,changed_at,id")))
                    .bind(update_ids).fetch_all(&mut *tx).await.unwrap();
                assert_eq!(data.len(), count * 2);
                assert_eq!(prior.len(), count);
                let state = (data, prior);
                assert_eq!(&state, expected.get_or_insert_with(|| state.clone()));
                tx.rollback().await.unwrap();
                if trial > 0 {
                    if batched {
                        batch.push(elapsed);
                    } else {
                        single.push(elapsed);
                    }
                }
            }
        }
        report(
            &format!("observation writes {count} updates + {count} inserts"),
            single,
            batch,
        );
    }
}

async fn compare_scope_and_backlog(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("memory_units");
    for scope in [vec![], vec!["scope:1".to_owned()]] {
        let old = "CASE WHEN cardinality($1::varchar[])=0 THEN cardinality(tags)=0 ELSE tags @> $1::varchar[] END";
        let new = if scope.is_empty() {
            "tags='{}'::varchar[] AND cardinality($1::varchar[])=0"
        } else {
            "tags @> $1::varchar[]"
        };
        let mut old_samples = Vec::new();
        let mut new_samples = Vec::new();
        let mut expected = None;
        for trial in 0..21 {
            for indexed in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                let predicate = if indexed { new } else { old };
                let ids:Vec<MemoryId>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT id FROM {table} WHERE bank_id='bank' AND fact_type='observation' AND ({predicate}) ORDER BY id")))
                    .persistent(false).bind(&scope).fetch_all(store.pool()).await.unwrap();
                assert_eq!(&ids, expected.get_or_insert_with(|| ids.clone()));
                if trial > 0 {
                    if indexed {
                        new_samples.push(start.elapsed());
                    } else {
                        old_samples.push(start.elapsed());
                    }
                }
            }
        }
        report(
            &format!("scope predicate {scope:?}"),
            old_samples,
            new_samples,
        );
    }
    // A failure-heavy backlog: the baseline index still contains failed rows.
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET consolidation_failed_at=clock_timestamp() WHERE id IN (SELECT id FROM {table} WHERE fact_type='world' ORDER BY created_at,id LIMIT 2250)")))
        .execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
        .execute(store.pool())
        .await
        .unwrap();
    let mut baseline = Vec::new();
    let mut indexed = Vec::new();
    let mut expected = None;
    for candidate in [false, true] {
        if candidate {
            sqlx::query(sqlx::AssertSqlSafe(format!("CREATE INDEX consolidation_pending_candidate ON {table}(bank_id,created_at,id) WHERE consolidated_at IS NULL AND consolidation_failed_at IS NULL AND fact_type IN ('world','experience')")))
                .execute(store.pool()).await.unwrap();
            sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
                .execute(store.pool())
                .await
                .unwrap();
        }
        for trial in 0..21 {
            let start = Instant::now();
            let headers = store
                .consolidation_headers(s, "bank", &TagFilter::default(), 100)
                .await
                .unwrap();
            let ids: Vec<_> = headers.iter().map(|row| row.id).collect();
            assert_eq!(&ids, expected.get_or_insert_with(|| ids.clone()));
            if trial > 0 {
                if candidate {
                    indexed.push(start.elapsed());
                } else {
                    baseline.push(start.elapsed());
                }
            }
        }
    }
    report("failure-heavy pending backlog 100", baseline, indexed);
}

#[tokio::test]
#[ignore = "release consolidation benchmarks against disposable PostgreSQL 18"]
async fn benchmark_consolidation_storage() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    let facts: Vec<_> = (0..2500)
        .map(|n| fact(n, if n % 4 == 0 { 900 } else { 8 }))
        .collect();
    let source_ids = store
        .with_bank_commit(&s, "bank", async |tx| {
            store.insert_facts_batch(tx, &s, "bank", &facts).await
        })
        .await
        .unwrap();
    let rows: Vec<_> = (0..2400).map(|n| observation(n, source_ids[n])).collect();
    let obs_ids = store
        .with_bank_commit(&s, "bank", async |tx| {
            store.insert_observations(tx, &s, "bank", &rows).await
        })
        .await
        .unwrap();
    let distinct: HashSet<_> = source_ids.iter().collect();
    assert_eq!(distinct.len(), facts.len());
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "ANALYZE {}",
        s.qualify("memory_units")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    compare_repeated_probes(&store, &s, &rows, &source_ids).await;
    compare_durable_refresh_tags(&store, &s).await;
    compare_encoded_writes(&store, &s, &obs_ids, source_ids[0]).await;
    compare_schedule(&store, &s).await;
    compare_evidence(&store, &s, &source_ids).await;
    eprintln!("short-only evidence:");
    let short: Vec<_> = source_ids
        .iter()
        .enumerate()
        .filter_map(|(n, id)| (!n.is_multiple_of(4)).then_some(*id))
        .collect();
    compare_evidence(&store, &s, &short).await;
    compare_twins(&store, &s, &rows, &obs_ids).await;
    compare_writes(&store, &s, &obs_ids, source_ids[0]).await;
    compare_scope_and_backlog(&store, &s).await;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(s.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

async fn compare_durable_refresh_tags(store: &PgStore, s: &Schema<'_>) {
    let identity = store.get_bank_identity(s, "bank").await.unwrap().unwrap();
    let operation = store
        .with_bank_commit(s, "bank", async |tx| {
            PgStore::enqueue_consolidation_in(
                tx,
                s,
                "bank",
                &hs_store::ConsolidationTask::default(),
            )
            .await
        })
        .await
        .unwrap();
    let claimed = store
        .claim_batch(s, "worker", &["consolidation".into()], 1)
        .await
        .unwrap();
    assert_eq!(claimed[0].operation_id, operation);
    store
        .with_bank_commit(s, "bank", async |tx| {
            PgStore::save_consolidation_refresh_tags(tx, s, "bank", operation, &["shared".into()])
                .await
        })
        .await
        .unwrap();
    for repeat in [true, false] {
        compare_refresh_tag_case(store, s, identity, operation, repeat).await;
    }
    assert!(
        store
            .finish_operation(
                s,
                "bank",
                operation,
                "worker",
                &hs_store::OperationOutcome::Completed(serde_json::Map::new())
            )
            .await
            .unwrap()
    );
}

async fn compare_refresh_tag_case(
    store: &PgStore,
    s: &Schema<'_>,
    identity: Uuid,
    operation: Uuid,
    repeat: bool,
) {
    let mut baseline = Vec::new();
    let mut candidate = Vec::new();
    let tags = if repeat {
        vec!["shared".into()]
    } else {
        vec!["new".into()]
    };
    let payload = if repeat {
        serde_json::json!(["shared"])
    } else {
        serde_json::json!(["new", "shared"])
    };
    for trial in 0..21 {
        for checked in [trial % 2 == 0, trial % 2 != 0] {
            let mut tx = store.pool().begin().await.unwrap();
            let start = Instant::now();
            if checked {
                let persisted = PgStore::require_consolidation_job_with_tags(
                    &mut tx, s, "bank", identity, operation, &tags,
                )
                .await
                .unwrap();
                assert_eq!(persisted, repeat);
                if !persisted {
                    PgStore::save_consolidation_refresh_tags(&mut tx, s, "bank", operation, &tags)
                        .await
                        .unwrap();
                }
            } else {
                PgStore::require_consolidation_job(&mut tx, s, "bank", identity, Some(operation))
                    .await
                    .unwrap();
                PgStore::save_consolidation_refresh_tags(&mut tx, s, "bank", operation, &tags)
                    .await
                    .unwrap();
            }
            let elapsed = start.elapsed();
            let state: Value = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT task_payload->'pending_refresh_tags' FROM {} WHERE operation_id=$1",
                s.qualify("async_operations")
            )))
            .bind(operation)
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            assert_eq!(state, payload);
            tx.rollback().await.unwrap();
            if trial > 0 {
                if checked {
                    candidate.push(elapsed);
                } else {
                    baseline.push(elapsed);
                }
            }
        }
    }
    report(
        &format!("refresh tags repeated={repeat}"),
        baseline,
        candidate,
    );
}

async fn compare_repeated_probes(
    store: &PgStore,
    s: &Schema<'_>,
    rows: &[NewUnit],
    ids: &[MemoryId],
) {
    for (count, unique) in [(1, 1), (8, 8), (32, 32), (8, 2), (32, 2), (32, 1)] {
        let probes: Vec<_> = (0..count)
            .map(|n| ConsolidationProbe {
                id: ids[n],
                text: &rows[(n % unique) * 12].text,
                embedding: rows[(n % unique) * 12]
                    .embedding
                    .as_ref()
                    .unwrap()
                    .as_slice(),
            })
            .collect();
        let mut baseline = Vec::new();
        let mut candidate = Vec::new();
        let mut expected = None;
        for trial in 0..7 {
            for grouped in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                let mut representatives = HashMap::new();
                let mut distinct = Vec::new();
                if grouped {
                    for probe in &probes {
                        representatives.entry(probe.text).or_insert_with(|| {
                            distinct.push(ConsolidationProbe {
                                id: probe.id,
                                text: probe.text,
                                embedding: probe.embedding,
                            });
                            probe.id
                        });
                    }
                }
                let search = ConsolidationSearch {
                    scope: &[],
                    probes: if grouped { &distinct } else { &probes },
                    limit: 40,
                    min_semantic: 0.0,
                    min_keyword: 0.0,
                    keywords: true,
                };
                let hits = store
                    .consolidation_candidates(s, "bank", &search)
                    .await
                    .unwrap();
                let result = if grouped {
                    let mut by_id = HashMap::<MemoryId, Vec<_>>::new();
                    for hit in hits {
                        by_id.entry(hit.fact).or_default().push(hit);
                    }
                    probes
                        .iter()
                        .flat_map(|probe| {
                            by_id
                                .get(&representatives[probe.text])
                                .into_iter()
                                .flatten()
                                .map(move |hit| ConsolidationHit {
                                    fact: probe.id,
                                    observation: hit.observation,
                                    source: hit.source,
                                })
                        })
                        .collect::<Vec<_>>()
                } else {
                    hits
                };
                let elapsed = start.elapsed();
                assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
                if trial > 0 {
                    if grouped {
                        candidate.push(elapsed);
                    } else {
                        baseline.push(elapsed);
                    }
                }
            }
        }
        report(
            &format!("identical retrieval probes n={count} unique={unique}"),
            baseline,
            candidate,
        );
    }
}

async fn compare_encoded_writes(
    store: &PgStore,
    s: &Schema<'_>,
    obs_ids: &[MemoryId],
    source: MemoryId,
) {
    let table = s.qualify("memory_units");
    let history = s.qualify("observation_history");
    for count in [1, 8, 32, 128] {
        let mut updates: Vec<_> = (0..count).map(|n| observation(n + 8000, source)).collect();
        let mut creates: Vec<_> = (0..count).map(|n| observation(n + 9000, source)).collect();
        for unit in updates.iter_mut().chain(&mut creates) {
            unit.text.push_str(&" evidence words".repeat(100));
        }
        let rewrites: Vec<_> = obs_ids
            .iter()
            .zip(&updates)
            .map(|(&id, unit)| ObservationRewrite { id, unit })
            .collect();
        let (mut total_old, mut total_new) = (Vec::new(), Vec::new());
        let mut lock_old = Vec::new();
        let mut lock_new = Vec::new();
        let mut expected = None;
        for trial in 0..7 {
            for encoded in [trial % 2 == 0, trial % 2 != 0] {
                let start = Instant::now();
                let mut rows = Vec::new();
                let mut batch = None;
                let mut encoded_creates = None;
                let mut encoded_updates = None;
                if encoded {
                    rows = creates.iter().map(hs_store::FactWrite::from).collect();
                    batch = Some(hs_store::FactBatch::observations(&rows).unwrap());
                    encoded_creates = Some(
                        store
                            .encode_fact_batch("bank", batch.as_ref().unwrap())
                            .unwrap(),
                    );
                    encoded_updates = Some(
                        store
                            .encode_observation_rewrites("bank", &rewrites, Some(2))
                            .unwrap(),
                    );
                }
                let mut tx = store.pool().begin().await.unwrap();
                let locked = Instant::now();
                let inserted = if encoded {
                    let entities: Vec<_> = rows.iter().map(|row| row.entity_ids).collect();
                    store
                        .commit_observation_writes(
                            &mut tx,
                            s,
                            "bank",
                            encoded_updates.unwrap(),
                            encoded_creates.unwrap(),
                            &entities,
                        )
                        .await
                        .unwrap();
                    batch.as_ref().unwrap().ids().to_vec()
                } else {
                    store
                        .update_observations_with_history(&mut tx, s, "bank", &rewrites, Some(2))
                        .await
                        .unwrap();
                    let ids = store
                        .insert_facts_batch(&mut tx, s, "bank", &creates)
                        .await
                        .unwrap();
                    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET proof_count=(SELECT count(DISTINCT source)::int FROM unnest(source_memory_ids) source) WHERE bank_id=$1 AND id=ANY($2)")))
                        .bind("bank").bind(&ids).execute(&mut *tx).await.unwrap();
                    ids
                };
                let (elapsed, total) = (locked.elapsed(), start.elapsed());
                let keys: Vec<_> = obs_ids[..count].iter().chain(&inserted).copied().collect();
                let data:Vec<Value>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_object('text',text,'tags',tags,'sources',source_memory_ids,'proof',proof_count,'event',event_date,'search',search_vector::text,'embedding',embedding::text) FROM {table} WHERE id=ANY($1) ORDER BY text"))).bind(&keys).fetch_all(&mut *tx).await.unwrap();
                let prior:Vec<Value>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT content FROM {history} WHERE observation_id=ANY($1) ORDER BY observation_id,changed_at,id"))).bind(&obs_ids[..count]).fetch_all(&mut *tx).await.unwrap();
                assert_eq!(
                    &(data.clone(), prior.clone()),
                    expected.get_or_insert((data, prior))
                );
                tx.rollback().await.unwrap();
                if trial > 0 {
                    if encoded {
                        lock_new.push(elapsed);
                        total_new.push(total);
                    } else {
                        lock_old.push(elapsed);
                        total_old.push(total);
                    }
                }
            }
        }
        report(
            &format!("encoded writes n={count} lock"),
            lock_old,
            lock_new,
        );
        report(
            &format!("encoded writes n={count} total"),
            total_old,
            total_new,
        );
    }
}

/// Also works on a disposable database with hundreds of migrated test tenants.
#[tokio::test]
#[ignore = "release global discovery benchmark against disposable PostgreSQL 18"]
async fn benchmark_global_consolidation_discovery() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    store
        .with_bank_commit(&schema, "bank", async |tx| {
            store
                .insert_facts_batch(tx, &schema, "bank", &[fact(1, 8)])
                .await
        })
        .await
        .unwrap();
    let count: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM pg_catalog.pg_class WHERE relname='memory_units' AND relkind='r'",
    )
    .fetch_one(store.pool())
    .await
    .unwrap();
    let start = Instant::now();
    let scoped = store.banks_needing_consolidation_in(&schema).await.unwrap();
    let scoped_elapsed = start.elapsed();
    let start = Instant::now();
    let all = store.banks_needing_consolidation().await.unwrap();
    let global_elapsed = start.elapsed();
    assert_eq!(scoped.len(), 1);
    assert!(
        all.iter()
            .any(|bank| bank.schema_name == name && bank.bank_id == "bank")
    );
    eprintln!(
        "global discovery across {count} tenant tables: {global_elapsed:?}; one tenant {scoped_elapsed:?}"
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "release fourth-pass consolidation comparisons against PostgreSQL 18"]
async fn benchmark_fourth_pass_storage() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    let facts: Vec<_> = (0..512)
        .map(|n| {
            let mut row = fact(n, if n % 4 == 0 { 1800 } else { 8 });
            if n % 16 == 0 {
                row.text = "證據の詳細について。 ".repeat(3000);
            }
            if n % 32 == 0 {
                row.text = "a".repeat(24000);
            }
            row
        })
        .collect();
    let source_ids = store
        .with_bank_commit(&s, "bank", async |tx| {
            store.insert_facts_batch(tx, &s, "bank", &facts).await
        })
        .await
        .unwrap();
    for budget in [16, 64, 256] {
        for mixed in [true, false] {
            let ids: Vec<_> = source_ids
                .iter()
                .enumerate()
                .filter_map(|(i, id)| (i % 32 != 0 && (mixed || i % 4 != 0)).then_some(*id))
                .take(200)
                .collect();
            compare_scaled_evidence(&store, &s, &ids, budget, mixed).await;
        }
    }
    compare_scaled_evidence(&store, &s, &source_ids[..32], 16, true).await;
    let rows: Vec<_> = (0..512)
        .map(|n| {
            let mut row = observation(n, source_ids[n]);
            row.tags.clear();
            if n % 4 == 0 {
                row.text
                    .push_str(&" abundant observation text".repeat(3000));
            }
            row
        })
        .collect();
    let obs_ids = store
        .with_bank_commit(&s, "bank", async |tx| {
            store.insert_observations(tx, &s, "bank", &rows).await
        })
        .await
        .unwrap();
    for count in [32, 128, 512] {
        for mixed in [true, false] {
            let ids: Vec<_> = obs_ids
                .iter()
                .enumerate()
                .filter_map(|(i, id)| (mixed || i % 4 != 0).then_some(*id))
                .take(count)
                .collect();
            compare_candidate_prefixes(&store, &s, &ids, mixed).await;
        }
    }
    compare_locked_rewrites(&store, &s, &obs_ids, source_ids[0]).await;
    compare_combined_job_lock(&store, &s).await;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(s.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

async fn compare_scaled_evidence(
    store: &PgStore,
    s: &Schema<'_>,
    ids: &[MemoryId],
    budget: usize,
    mixed: bool,
) {
    let encoding = Encoding::default();
    let mut baseline = Vec::new();
    let mut candidate = Vec::new();
    let mut expected = None;
    let mut fallback_counts = [0; 2];
    for trial in 0..9 {
        for scaled in [trial % 2 == 0, trial % 2 != 0] {
            let start = Instant::now();
            let chars = if scaled {
                i32::try_from((budget * 8 + 1024).min(4096)).unwrap()
            } else {
                4096
            };
            let mut complete = Vec::new();
            let mut unresolved = Vec::new();
            for row in store
                .consolidation_evidence_prefixes(s, "bank", ids, chars)
                .await
                .unwrap()
            {
                if row.complete {
                    complete.push(row.evidence);
                } else if !encoding.prefix_exceeds_budget(&row.evidence.text, budget) {
                    unresolved.push(row.evidence.id);
                }
            }
            fallback_counts[usize::from(scaled)] = unresolved.len();
            complete.extend(
                store
                    .consolidation_evidence(s, "bank", &unresolved)
                    .await
                    .unwrap(),
            );
            complete.retain(|row| encoding.count_at_most(&row.text, budget).is_some());
            let result: HashMap<_, _> =
                complete.into_iter().map(|row| (row.id, row.text)).collect();
            let elapsed = start.elapsed();
            assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
            if trial > 0 {
                (if scaled {
                    &mut candidate
                } else {
                    &mut baseline
                })
                .push(elapsed);
            }
        }
    }
    report(
        &format!("scaled evidence cap={budget} mixed={mixed} fallbacks={fallback_counts:?}"),
        baseline,
        candidate,
    );
}

fn packed_candidate_ids(
    ids: &[MemoryId],
    counts: &HashMap<MemoryId, Option<usize>>,
    budget: usize,
) -> Vec<MemoryId> {
    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    // One whole-row packing budget per ranked query with overlapping candidates.
    for start in (0..ids.len()).step_by(16) {
        let window = &ids[start..(start + 32).min(ids.len())];
        let mask = hs_core::tokens::pack_complete(window.len(), budget, |i, remaining| {
            counts[&window[i]].filter(|cost| *cost <= remaining)
        });
        for (&id, keep) in window.iter().zip(mask) {
            if keep && seen.insert(id) {
                selected.push(id);
            }
        }
    }
    selected
}

async fn compare_candidate_prefixes(
    store: &PgStore,
    s: &Schema<'_>,
    ids: &[MemoryId],
    mixed: bool,
) {
    let encoding = Encoding::default();
    let budget = 512;
    let table = s.qualify("memory_units");
    let mut baseline = Vec::new();
    let mut staged = Vec::new();
    let mut expected = None;
    for trial in 0..9 {
        for prefix in [trial % 2 == 0, trial % 2 != 0] {
            let start = Instant::now();
            let result = if prefix {
                let rows: Vec<(MemoryId, String, i32)> = sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT id,left(text,5120),octet_length(text) FROM {table} WHERE bank_id=$1 AND id=ANY($2) AND fact_type='observation' AND cardinality(tags)=0")))
                    .bind("bank").bind(ids).fetch_all(store.pool()).await.unwrap();
                let mut counts = HashMap::new();
                let mut unresolved = Vec::new();
                for (id, text, bytes) in rows {
                    if usize::try_from(bytes).unwrap() == text.len() {
                        counts.insert(id, encoding.count_at_most(&text, budget));
                    } else if encoding.prefix_exceeds_budget(&text, budget) {
                        counts.insert(id, None);
                    } else {
                        unresolved.push(id);
                    }
                }
                for row in store
                    .consolidation_units(s, "bank", &unresolved)
                    .await
                    .unwrap()
                {
                    counts.insert(row.id, encoding.count_at_most(&row.text, budget));
                }
                let selected = packed_candidate_ids(ids, &counts, budget);
                let mut rows: HashMap<_, _> = store
                    .consolidation_units(s, "bank", &selected)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|row| (row.id, row))
                    .collect();
                selected
                    .into_iter()
                    .map(|id| {
                        let row = rows.remove(&id).unwrap();
                        (id, row.text, row.updated_at, row.source_memory_ids)
                    })
                    .collect::<Vec<_>>()
            } else {
                let mut rows: HashMap<_, _> = store
                    .consolidation_units(s, "bank", ids)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|row| (row.id, row))
                    .collect();
                let counts = rows
                    .iter()
                    .map(|(&id, row)| (id, encoding.count_at_most(&row.text, budget)))
                    .collect();
                packed_candidate_ids(ids, &counts, budget)
                    .into_iter()
                    .map(|id| {
                        let row = rows.remove(&id).unwrap();
                        (id, row.text, row.updated_at, row.source_memory_ids)
                    })
                    .collect()
            };
            let elapsed = start.elapsed();
            assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
            if trial > 0 {
                (if prefix { &mut staged } else { &mut baseline }).push(elapsed);
            }
        }
    }
    report(
        &format!("candidate hydration n={} mixed={mixed}", ids.len()),
        baseline,
        staged,
    );
}

async fn compare_locked_rewrites(
    store: &PgStore,
    s: &Schema<'_>,
    obs_ids: &[MemoryId],
    source: MemoryId,
) {
    for count in [1, 8, 32, 128] {
        let snapshot: Vec<_> = store
            .consolidation_units(s, "bank", &obs_ids[..count])
            .await
            .unwrap()
            .into_iter()
            .map(std::sync::Arc::new)
            .collect();
        let replacements: Vec<_> = (0..count).map(|n| observation(n + 8000, source)).collect();
        let rewrites: Vec<_> = obs_ids
            .iter()
            .zip(&replacements)
            .map(|(&id, unit)| ObservationRewrite { id, unit })
            .collect();
        let batch = hs_store::FactBatch::observations(&[]).unwrap();
        let mut baseline = Vec::new();
        let mut candidate = Vec::new();
        let mut expected = None;
        for trial in 0..9 {
            for locked in [trial % 2 == 0, trial % 2 != 0] {
                let updates = store
                    .encode_observation_rewrites("bank", &rewrites, Some(2))
                    .unwrap();
                let creates = store.encode_fact_batch("bank", &batch).unwrap();
                let mut tx = store.pool().begin().await.unwrap();
                let start = Instant::now();
                if locked {
                    store
                        .commit_consolidation_observation_writes(
                            &mut tx,
                            s,
                            "bank",
                            updates,
                            creates,
                            hs_store::ConsolidationCommit {
                                facts: &[],
                                observations: &snapshot,
                                deleted: &[],
                                capacity: None,
                                entities: &[],
                            },
                        )
                        .await
                        .unwrap();
                } else {
                    PgStore::require_consolidation_snapshot(&mut tx, s, "bank", &[], &snapshot)
                        .await
                        .unwrap();
                    store
                        .commit_observation_writes(&mut tx, s, "bank", updates, creates, &[])
                        .await
                        .unwrap();
                }
                let elapsed = start.elapsed();
                let values: Vec<Value>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_array(text, tags, source_memory_ids, proof_count) FROM {} WHERE bank_id='bank' AND id=ANY($1) ORDER BY id",s.qualify("memory_units")))).bind(&obs_ids[..count]).fetch_all(&mut *tx).await.unwrap();
                let history:Vec<Value>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT content FROM {} WHERE bank_id='bank' AND observation_id=ANY($1) ORDER BY observation_id,changed_at,id",s.qualify("observation_history")))).bind(&obs_ids[..count]).fetch_all(&mut *tx).await.unwrap();
                let result = (values, history);
                assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
                tx.rollback().await.unwrap();
                if trial > 0 {
                    (if locked {
                        &mut candidate
                    } else {
                        &mut baseline
                    })
                    .push(elapsed);
                }
            }
        }
        report(
            &format!("reuse snapshot lock n={count}"),
            baseline,
            candidate,
        );
    }
}

async fn compare_combined_job_lock(store: &PgStore, s: &Schema<'_>) {
    let identity = store.get_bank_identity(s, "bank").await.unwrap().unwrap();
    let operation = store
        .with_bank_commit(s, "bank", async |tx| {
            PgStore::enqueue_consolidation_in(
                tx,
                s,
                "bank",
                &hs_store::ConsolidationTask::default(),
            )
            .await
        })
        .await
        .unwrap();
    store
        .claim_batch(s, "worker", &["consolidation".into()], 1)
        .await
        .unwrap();
    let tags = vec!["scope".to_owned()];
    store
        .with_bank_commit(s, "bank", async |tx| {
            PgStore::save_consolidation_refresh_tags(tx, s, "bank", operation, &tags).await
        })
        .await
        .unwrap();
    for requested in [None, Some(tags.as_slice())] {
        let mut baseline = Vec::new();
        let mut candidate = Vec::new();
        for trial in 0..21 {
            for combined in [trial % 2 == 0, trial % 2 != 0] {
                let mut tx = store.pool().begin().await.unwrap();
                let start = Instant::now();
                if combined {
                    if let Some(tags) = requested {
                        assert!(
                            PgStore::require_consolidation_job_with_tags(
                                &mut tx, s, "bank", identity, operation, tags
                            )
                            .await
                            .unwrap()
                        );
                    } else {
                        // The tag-free combined query is retained only in the comparison.
                        let (valid,persisted):(bool,Option<bool>)=sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH bank_row AS MATERIALIZED (SELECT internal_id FROM {} WHERE bank_id=$1 FOR KEY SHARE), job AS MATERIALIZED (SELECT false AS persisted FROM {} o JOIN bank_row b ON b.internal_id=$3 WHERE o.bank_id=$1 AND o.operation_id=$2 AND o.operation_type='consolidation' AND o.status='processing' FOR UPDATE OF o) SELECT EXISTS(SELECT 1 FROM bank_row WHERE internal_id=$3), (SELECT persisted FROM job)",s.qualify("banks"),s.qualify("async_operations")))).bind("bank").bind(operation).bind(identity).fetch_one(&mut *tx).await.unwrap();
                        assert!(valid);
                        assert_eq!(persisted, Some(false));
                    }
                } else if requested.is_none() {
                    PgStore::require_consolidation_job(
                        &mut tx,
                        s,
                        "bank",
                        identity,
                        Some(operation),
                    )
                    .await
                    .unwrap();
                } else {
                    let actual: Uuid = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                        "SELECT internal_id FROM {} WHERE bank_id=$1 FOR KEY SHARE",
                        s.qualify("banks")
                    )))
                    .bind("bank")
                    .fetch_one(&mut *tx)
                    .await
                    .unwrap();
                    assert_eq!(actual, identity);
                    let persisted: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT CASE WHEN $3::text[] IS NULL THEN false ELSE coalesce(task_payload->'pending_refresh_tags','[]'::jsonb) @> to_jsonb($3::text[]) END FROM {} WHERE bank_id=$1 AND operation_id=$2 AND operation_type='consolidation' AND status='processing' FOR UPDATE",s.qualify("async_operations")))).bind("bank").bind(operation).bind(requested).fetch_one(&mut *tx).await.unwrap();
                    assert_eq!(persisted, requested.is_some());
                }
                let elapsed = start.elapsed();
                tx.rollback().await.unwrap();
                if trial > 0 {
                    (if combined {
                        &mut candidate
                    } else {
                        &mut baseline
                    })
                    .push(elapsed);
                }
            }
        }
        report(
            &format!("combined bank/job lock tags={}", requested.is_some()),
            baseline,
            candidate,
        );
    }
}
