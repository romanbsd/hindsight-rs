use super::*;
use hs_core::types::FactType;
use hs_store::{NewUnit, PgTx, Vector, transfer::RestoreSection};
use sqlx::types::Json;
use std::{
    collections::HashSet,
    time::{Duration, Instant},
};

fn median(mut samples: Vec<Duration>) -> f64 {
    samples.sort_unstable();
    samples[samples.len() / 2].as_secs_f64() * 1000.
}
async fn seed_facts(f: &common::Fixture, s: &Schema<'_>, bank: &str) -> Vec<Uuid> {
    f.store
        .ensure_bank(s, bank, &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let facts: Vec<_> = ["first source", "second source"]
        .into_iter()
        .map(|text| {
            let mut unit = NewUnit::new(text.into(), FactType::World);
            unit.embedding = Some(Vector::from(vec![1., 0., 0.]));
            unit
        })
        .collect();
    f.store
        .with_bank_commit(s, bank, async |tx| {
            f.store.insert_facts_batch(tx, s, bank, &facts).await
        })
        .await
        .unwrap()
}

async fn observation_run(
    f: &common::Fixture,
    s: &Schema<'_>,
    bank: &str,
    units: &[NewUnit],
    batched: bool,
) -> Duration {
    let mut tx = f.store.pool().begin().await.unwrap();
    let start = Instant::now();
    if batched {
        for batch in units.chunks(500) {
            let ids = f
                .store
                .insert_observations(&mut tx, s, bank, batch)
                .await
                .unwrap();
            let stamps = ids.into_iter().map(lifecycle).collect::<Vec<_>>();
            legacy_restore_fact_lifecycle_in(&mut tx, s, bank, &stamps)
                .await
                .unwrap();
            let sources = batch
                .iter()
                .flat_map(|unit| unit.source_memory_ids.iter().copied())
                .collect::<HashSet<_>>();
            hs_store::PgStore::mark_transfer_sources_in(
                &mut tx,
                s,
                bank,
                &sources.into_iter().collect::<Vec<_>>(),
            )
            .await
            .unwrap();
        }
    } else {
        for unit in units {
            let id = f
                .store
                .insert_observation(&mut tx, s, bank, unit)
                .await
                .unwrap();
            legacy_restore_fact_lifecycle_in(&mut tx, s, bank, &[lifecycle(id)])
                .await
                .unwrap();
            hs_store::PgStore::mark_transfer_sources_in(&mut tx, s, bank, &unit.source_memory_ids)
                .await
                .unwrap();
        }
    }
    let elapsed = start.elapsed();
    let table = s.qualify("memory_units");
    let actual: Vec<(String,Option<i32>,Vec<Uuid>)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT text,proof_count,source_memory_ids FROM {table} WHERE bank_id=$1 AND fact_type='observation' ORDER BY text")))
        .bind(bank).fetch_all(&mut *tx).await.unwrap();
    let mut expected: Vec<_> = units
        .iter()
        .map(|unit| (unit.text.clone(), Some(2), unit.source_memory_ids.clone()))
        .collect();
    expected.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(actual, expected);
    let marked: i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {table} WHERE bank_id=$1 AND fact_type='world' AND consolidated_at IS NOT NULL"))).bind(bank).fetch_one(&mut *tx).await.unwrap();
    assert_eq!(marked, 2);
    tx.rollback().await.unwrap();
    elapsed
}
#[derive(Default, serde::Serialize)]
struct LegacyLifecycle {
    id: Uuid,
    created_at: Option<String>,
    consolidated_at: Option<String>,
    consolidation_failed_at: Option<String>,
    proof_count: Option<i32>,
}
/// Restore imported lifecycle stamps in a batch after deterministic writes.
///
/// # Errors
/// Propagates database errors.
async fn legacy_restore_fact_lifecycle_in(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    rows: &[LegacyLifecycle],
) -> hs_core::Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} m SET created_at=coalesce(r.created_at,m.created_at),consolidated_at=r.consolidated_at,consolidation_failed_at=CASE WHEN r.consolidated_at IS NULL THEN r.consolidation_failed_at END,proof_count=coalesce(r.proof_count,m.proof_count) FROM jsonb_to_recordset($2) r(id uuid,created_at timestamptz,consolidated_at timestamptz,consolidation_failed_at timestamptz,proof_count integer) WHERE m.bank_id=$1 AND m.id=r.id",s.qualify("memory_units"))))
            .bind(bank).bind(Json(rows)).execute(&mut **tx).await.map_err(anyhow::Error::from)?;
    Ok(())
}

fn lifecycle(id: Uuid) -> LegacyLifecycle {
    LegacyLifecycle {
        id,
        created_at: Some("2025-01-01T00:00:00Z".into()),
        proof_count: Some(2),
        ..Default::default()
    }
}

async fn section_run(
    f: &common::Fixture,
    s: &Schema<'_>,
    bank: &str,
    rows: &[Value],
    batched: bool,
) -> Duration {
    let mut tx = f.store.pool().begin().await.unwrap();
    let rows = rows.to_vec();
    let start = Instant::now();
    let count = if batched {
        hs_store::PgStore::restore_transfer_rows_in(
            &mut tx,
            s,
            bank,
            RestoreSection::Directive,
            rows,
        )
        .await
        .unwrap()
    } else {
        baseline_directive_rows(&mut tx, s, bank, rows).await
    };
    let elapsed = start.elapsed();
    assert_eq!(count, 1000);
    let directives = s.qualify("directives");
    let actual: Vec<(String, i32)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT name,priority FROM {directives} WHERE bank_id=$1 ORDER BY name"
    )))
    .bind(bank)
    .fetch_all(&mut *tx)
    .await
    .unwrap();
    assert_eq!(
        actual,
        (0..1000)
            .map(|i| (format!("rule-{i:04}"), if i % 17 == 0 { 0 } else { 2 }))
            .collect::<Vec<_>>()
    );
    tx.rollback().await.unwrap();
    elapsed
}
async fn baseline_directive_rows(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    rows: Vec<Value>,
) -> u64 {
    let table = s.qualify("directives");
    let mut count = 0;
    for mut row in rows {
        row["bank_id"] = json!(bank);
        let columns = if row.get("priority").is_some() {
            "bank_id,id,name,content,priority"
        } else {
            "bank_id,id,name,content"
        };
        count+=sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table} ({columns}) SELECT {columns} FROM jsonb_populate_record(NULL::{table},$1) ON CONFLICT DO NOTHING")))
            .bind(Json(row)).execute(&mut **tx).await.unwrap().rows_affected();
    }
    count
}

#[tokio::test]
#[ignore = "release PostgreSQL 18 paired transfer write benchmarks"]
async fn benchmark_transfer_batched_writes() {
    let f = common::fixture().await;
    let s = Schema::new(&f.schema).unwrap();
    let bank = "transfer-write-bench";
    let ids = seed_facts(&f, &s, bank).await;
    let units: Vec<_> = (0..1000)
        .map(|i| {
            let mut unit = NewUnit::new(format!("observation {i}"), FactType::Observation);
            unit.embedding = Some(Vector::from(vec![1., 0., 0.]));
            unit.source_memory_ids.clone_from(&ids);
            unit
        })
        .collect();
    let rows:Vec<_>=(0..1000).map(|i|{
        let mut row=json!({"id":Uuid::new_v4(),"name":format!("rule-{i:04}"),"content":"transfer directive"});
        if i%17!=0 {row["priority"]=json!(2);}
        row
    }).collect();
    let mut old_obs = Vec::new();
    let mut new_obs = Vec::new();
    let mut old_sections = Vec::new();
    let mut new_sections = Vec::new();
    for round in 0..7 {
        for batched in [round % 2 == 0, round % 2 != 0] {
            let obs = observation_run(&f, &s, bank, &units, batched).await;
            let sections = section_run(&f, &s, bank, &rows, batched).await;
            if round > 0 {
                if batched {
                    new_obs.push(obs);
                    new_sections.push(sections);
                } else {
                    old_obs.push(obs);
                    old_sections.push(sections);
                }
            }
        }
    }
    println!(
        "TRANSFER #10 1000 observations median ms old {:.3}, batch {:.3}",
        median(old_obs),
        median(new_obs)
    );
    println!(
        "TRANSFER #11 1000 section rows median ms old {:.3}, batch {:.3}",
        median(old_sections),
        median(new_sections)
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "release PostgreSQL 18 paired selected transfer export benchmark"]
#[allow(clippy::too_many_lines)] // Both queries run against the same populated bank and ordered result sets.
async fn benchmark_transfer_selected_edges_and_observations() {
    let f = common::fixture().await;
    let s = Schema::new(&f.schema).unwrap();
    let bank = "transfer-export-bench";
    f.store
        .ensure_bank(&s, bank, &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let docs = s.qualify("documents");
    let units = s.qualify("memory_units");
    let links = s.qualify("memory_links");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {docs}(bank_id,id) SELECT $1,'doc-'||i FROM generate_series(1,2000) i"
    )))
    .bind(bank)
    .execute(f.store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,document_id,text,fact_type) SELECT $1,'doc-'||i,'fact-'||j,'world' FROM generate_series(1,2000) i CROSS JOIN generate_series(1,10) j")))
        .bind(bank).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {links}(bank_id,from_unit_id,to_unit_id,link_type) SELECT $1,id,destination,'caused_by' FROM (SELECT id,lead(id) OVER(PARTITION BY document_id ORDER BY id) destination FROM {units} WHERE bank_id=$1) t WHERE destination IS NOT NULL")))
        .bind(bank).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids) SELECT $1,'observation','observation',array_agg(id ORDER BY id) FROM {units} WHERE bank_id=$1 AND fact_type='world' GROUP BY document_id")))
        .bind(bank).execute(f.store.pool()).await.unwrap();
    // Add a cross-document observation which overlaps the selected set but cannot travel.
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids) SELECT $1,'mixed','observation',array_agg(id) FROM (SELECT DISTINCT ON(document_id) id FROM {units} WHERE bank_id=$1 AND document_id IN ('doc-1','doc-2000') ORDER BY document_id,id) a")))
        .bind(bank).execute(f.store.pool()).await.unwrap();
    let selected: Vec<_> = (1..=10).map(|i| format!("doc-{i}")).collect();
    let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT id FROM {units} WHERE bank_id=$1 AND document_id=ANY($2)"
    )))
    .bind(bank)
    .bind(selected)
    .fetch_all(f.store.pool())
    .await
    .unwrap();
    let filter: HashSet<_> = ids.iter().copied().collect();
    let base_edges = format!(
        "SELECT from_unit_id,to_unit_id,link_type FROM {links} WHERE bank_id=$1 AND link_type IN ('causes','caused_by','enables','prevents')"
    );
    let base_obs = format!(
        "SELECT id,source_memory_ids FROM {units} WHERE bank_id=$1 AND fact_type='observation'"
    );
    let order_edges = " ORDER BY from_unit_id,to_unit_id,link_type";
    let old_edges = format!("{base_edges}{order_edges}");
    let new_edges =
        format!("{base_edges} AND from_unit_id=ANY($2) AND to_unit_id=ANY($2){order_edges}");
    let old_obs = format!("{base_obs} ORDER BY created_at,id");
    let new_obs = format!(
        "{base_obs} AND source_memory_ids && $2 AND source_memory_ids <@ $2 ORDER BY created_at,id"
    );
    let mut baseline = Vec::new();
    let mut optimized = Vec::new();
    for round in 0..9 {
        let mut prior = None;
        let mut current = None;
        for filtered in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let edges: Vec<(Uuid, Uuid, String)> = if filtered {
                sqlx::query_as(sqlx::AssertSqlSafe(new_edges.clone()))
                    .bind(bank)
                    .bind(&ids)
                    .fetch_all(f.store.pool())
                    .await
                    .unwrap()
            } else {
                let all: Vec<(Uuid, Uuid, String)> =
                    sqlx::query_as(sqlx::AssertSqlSafe(old_edges.clone()))
                        .bind(bank)
                        .fetch_all(f.store.pool())
                        .await
                        .unwrap();
                all.into_iter()
                    .filter(|(from, to, _)| filter.contains(from) && filter.contains(to))
                    .collect()
            };
            let observations: Vec<(Uuid, Vec<Uuid>)> = if filtered {
                sqlx::query_as(sqlx::AssertSqlSafe(new_obs.clone()))
                    .bind(bank)
                    .bind(&ids)
                    .fetch_all(f.store.pool())
                    .await
                    .unwrap()
            } else {
                let rows: Vec<(Uuid, Vec<Uuid>)> =
                    sqlx::query_as(sqlx::AssertSqlSafe(old_obs.clone()))
                        .bind(bank)
                        .fetch_all(f.store.pool())
                        .await
                        .unwrap();
                rows.into_iter()
                    .filter(|(_, sources)| {
                        !sources.is_empty() && sources.iter().all(|id| filter.contains(id))
                    })
                    .collect()
            };
            let elapsed = start.elapsed();
            if filtered {
                current = Some((edges, observations));
                if round > 0 {
                    optimized.push(elapsed);
                }
            } else {
                prior = Some((edges, observations));
                if round > 0 {
                    baseline.push(elapsed);
                }
            }
        }
        assert_eq!(prior, current);
        let (edges, observations) = current.unwrap();
        assert_eq!((edges.len(), observations.len()), (90, 10));
    }
    println!(
        "TRANSFER #13 20000 facts, 100 selected, median ms old {:.3}, filtered {:.3}",
        median(baseline),
        median(optimized)
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "release PostgreSQL 18 paired conflict-decision benchmark"]
async fn benchmark_transfer_pass2_bulk_conflicts() {
    let f = common::fixture().await;
    let s = Schema::new(&f.schema).unwrap();
    let bank = "conflict-bench";
    f.store
        .ensure_bank(&s, bank, &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let table = s.qualify("documents");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {table}(bank_id,id) SELECT $1,'doc-'||i FROM generate_series(0,998,2) i"
    )))
    .bind(bank)
    .execute(f.store.pool())
    .await
    .unwrap();
    let ids: Vec<_> = (0..1000).map(|i| format!("doc-{i}")).collect();
    let expected: HashSet<_> = ids.iter().step_by(2).cloned().collect();
    let mut baseline = Vec::new();
    let mut bulk = Vec::new();
    for round in 0..6 {
        for old in [round % 2 == 0, round % 2 != 0] {
            let elapsed = f
                .store
                .with_bank_commit(&s, bank, async |tx| {
                    let start = Instant::now();
                    let found = if old {
                        let query = format!(
                            "SELECT EXISTS(SELECT 1 FROM {table} WHERE bank_id=$1 AND id=$2)"
                        );
                        let mut found = HashSet::new();
                        for id in &ids {
                            if sqlx::query_scalar(sqlx::AssertSqlSafe(query.clone()))
                                .bind(bank)
                                .bind(id)
                                .fetch_one(&mut **tx)
                                .await
                                .unwrap()
                            {
                                found.insert(id.clone());
                            }
                        }
                        found
                    } else {
                        hs_store::PgStore::existing_transfer_documents_in(tx, &s, bank, &ids)
                            .await?
                    };
                    let elapsed = start.elapsed();
                    assert_eq!(found, expected);
                    Ok(elapsed)
                })
                .await
                .unwrap();
            if round > 0 {
                if old {
                    baseline.push(elapsed);
                } else {
                    bulk.push(elapsed);
                }
            }
        }
    }
    println!(
        "TRANSFER pass2 #11 1k documents/half present: {:.3} -> {:.3} ms",
        median(baseline),
        median(bulk)
    );
    f.cleanup().await;
}

// Same provider, archive and fixture for the before/after pass. Run this test
// on both revisions; separate receipts distinguish the replay workloads.
#[tokio::test]
#[ignore = "Doc 14 third-pass release fixture, isolated PostgreSQL 18"]
#[allow(clippy::too_many_lines)]
async fn benchmark_transfer_pass3_replay_and_export() {
    use hs_store::transfer::ExportSelection;
    let embedder = Arc::new(ControlledEmbedder::default());
    let f = common::fixture_with_embedder(|_| {}, ExtensionSet::default(), embedder.clone()).await;
    let s = Schema::new(&f.schema).unwrap();
    let source = "pass3-source";
    f.store
        .ensure_bank(&s, source, &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let docs = s.qualify("documents");
    let chunks = s.qualify("chunks");
    let units = s.qualify("memory_units");
    let entities = s.qualify("entities");
    let postings = s.qualify("unit_entities");
    let models = s.qualify("mental_models");
    let webhooks = s.qualify("webhooks");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {docs}(bank_id,id,original_text,tags,created_at) SELECT $1,'doc-'||i,'document '||i,ARRAY['a'],'2025-01-01' FROM generate_series(1,160)i"))).bind(source).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {chunks}(bank_id,document_id,chunk_id,chunk_index,chunk_text) SELECT $1,id,$1||'_'||id||'_0',0,original_text FROM {docs} WHERE bank_id=$1"))).bind(source).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,document_id,chunk_id,text,fact_type,created_at,consolidated_at,metadata,tags) SELECT $1,d.id,c.chunk_id,'fact '||d.id||'-'||i,'world','2025-01-02','2025-01-03',jsonb_build_object('k',i),ARRAY['a'] FROM {docs} d JOIN {chunks} c ON c.bank_id=d.bank_id AND c.document_id=d.id CROSS JOIN generate_series(1,4)i WHERE d.bank_id=$1"))).bind(source).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {entities}(bank_id,canonical_name) SELECT $1,'entity-'||i FROM generate_series(1,4)i"))).bind(source).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {postings}(unit_id,entity_id) SELECT m.id,e.id FROM {units} m CROSS JOIN {entities} e WHERE m.bank_id=$1 AND e.bank_id=$1"))).bind(source).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,created_at,proof_count,source_memory_ids) SELECT $1,'obs '||document_id,'observation','2025-01-04',4,array_agg(id ORDER BY id) FROM {units} WHERE bank_id=$1 GROUP BY document_id"))).bind(source).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {models}(bank_id,id,name,source_query,content,subtype,created_at) SELECT $1,'model-'||i,'model '||i,'query','content','pinned','2025-01-05' FROM generate_series(1,96)i"))).bind(source).execute(f.store.pool()).await.unwrap();
    let selection = ExportSelection {
        document_ids: None,
        scope: None,
        observations: true,
        knowledge_base: true,
    };
    let reference = f
        .store
        .export_transfer(&s, source, &selection)
        .await
        .unwrap();
    assert_eq!(reference.documents.len(), 160);
    assert_eq!(reference.observations.len(), 160);
    let exact = serde_json::to_value(&reference.documents).unwrap();
    let mut export_times = Vec::new();
    let mut selected_times = Vec::new();
    for i in 0..7 {
        let start = Instant::now();
        let rows = f
            .store
            .export_transfer(&s, source, &selection)
            .await
            .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(serde_json::to_value(rows.documents).unwrap(), exact);
        if i > 0 {
            export_times.push(elapsed);
        }
        let selection = ExportSelection {
            document_ids: Some(vec!["doc-1".into(), "doc-2".into()]),
            knowledge_base: false,
            ..selection.clone()
        };
        let start = Instant::now();
        let rows = f
            .store
            .export_transfer(&s, source, &selection)
            .await
            .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(rows.documents.len(), 2);
        assert_eq!(rows.documents[0].facts[0].entities.len(), 4);
        if i > 0 {
            selected_times.push(elapsed);
        }
    }
    let submitted=post(&f,&format!("{BASE}/{source}/document-transfer/export?include_observations=true&include_knowledge_base=true"),None,StatusCode::ACCEPTED).await;
    let archive = download(
        &f,
        &run_job(&f, source, "export_documents", &submitted).await,
    )
    .await;
    let mut times = [Vec::new(), Vec::new(), Vec::new()];
    for i in 0..6 {
        let bank = format!("pass3-replay-{i}");
        f.store
            .ensure_bank(&s, &bank, &hs_store::BankDefaults::default())
            .await
            .unwrap();
        for (variant, samples) in times.iter_mut().enumerate() {
            let target = if variant == 1 {
                format!("{bank}-webhooks")
            } else {
                bank.clone()
            };
            if variant == 1 {
                f.store
                    .ensure_bank(&s, &target, &hs_store::BankDefaults::default())
                    .await
                    .unwrap();
                sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {webhooks}(bank_id,url,event_types) VALUES($1,'https://example.invalid',ARRAY['retain.completed','retain.extract_and_embed'])"))).bind(&target).execute(f.store.pool()).await.unwrap();
            }
            let (status, sub) =
                submit_zip(&f, &format!("{BASE}/{target}/document-transfer"), &archive).await;
            assert_eq!(status, StatusCode::ACCEPTED, "{sub}");
            embedder.calls.lock().unwrap().clear();
            let start = Instant::now();
            let result = run_job(&f, &target, "import_documents", &sub).await;
            let elapsed = start.elapsed();
            if variant == 2 {
                assert_eq!(result["documents_skipped"], 160);
                assert_eq!(result["mental_models_imported"], 0);
                assert!(embedder.calls.lock().unwrap().is_empty());
            } else {
                assert_eq!(result["documents_imported"], 160);
                assert_eq!(result["facts_imported"], 640);
                assert_eq!(result["observations_imported"], 160);
                assert_eq!(result["mental_models_imported"], 96);
            }
            let counts:(i64,i64,i64)=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT count(*) FILTER(WHERE fact_type='world' AND created_at='2025-01-02' AND consolidated_at='2025-01-03'),count(*) FILTER(WHERE fact_type='observation' AND created_at='2025-01-04' AND proof_count=4),(SELECT count(*) FROM {models} WHERE bank_id=$1 AND created_at='2025-01-05') FROM {units} WHERE bank_id=$1"))).bind(&target).fetch_one(f.store.pool()).await.unwrap();
            assert_eq!(counts, (640, 160, 96));
            if variant == 1 {
                let deliveries:i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {} WHERE bank_id=$1 AND operation_type='webhook_delivery'",s.qualify("async_operations")))).bind(&target).fetch_one(f.store.pool()).await.unwrap();
                assert_eq!(deliveries, 320);
            }
            if i > 0 {
                samples.push(elapsed);
            }
        }
    }
    println!(
        "PASS3 replay 160 docs/640 facts/160 observations/96 models: {:.3} ms; webhooks {:.3} ms; skip {:.3} ms; export {:.3} ms; selected 2 docs {:.3} ms",
        median(std::mem::take(&mut times[0])),
        median(std::mem::take(&mut times[1])),
        median(std::mem::take(&mut times[2])),
        median(export_times),
        median(selected_times)
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "paired release third-pass lifecycle, model, and webhook writes"]
#[allow(clippy::too_many_lines)]
async fn benchmark_pass3_transfer_subpaths() {
    use hs_store::{PgStore, transfer::RestoreLifecycle};
    let f = common::fixture().await;
    let s = Schema::new(&f.schema).unwrap();
    let bank = "pass3-subpaths";
    let sources = seed_facts(&f, &s, bank).await;
    let units_table = s.qualify("memory_units");
    let documents = s.qualify("documents");
    let webhook_table = s.qualify("webhooks");
    let model_table = s.qualify("mental_models");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {documents}(id,bank_id) SELECT 'doc-'||i,$1 FROM generate_series(1,200)i"
    )))
    .bind(bank)
    .execute(f.store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {webhook_table}(bank_id,url,event_types) VALUES($1,'https://example.invalid',ARRAY['retain.completed','retain.extract_and_embed'])"))).bind(bank).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {model_table}(id,bank_id,name,source_query,content,subtype,created_at) VALUES('template',$1,'template','query','content','pinned','2025-01-01')"))).bind(bank).execute(f.store.pool()).await.unwrap();
    let model = f
        .store
        .get_mental_model(&s, bank, "template")
        .await
        .unwrap()
        .unwrap();
    let models: Vec<_> = (0..200)
        .map(|i| {
            let mut model = model.clone();
            model.id = format!("new-{i}");
            model.embedding = Some(vec![1., 0., 0.]);
            model
        })
        .collect();
    let observations: Vec<_> = (0..500)
        .map(|i| {
            let mut row = NewUnit::new(format!("obs-{i}"), FactType::Observation);
            row.embedding = Some(Vector::from(vec![1., 0., 0.]));
            row.source_memory_ids.clone_from(&sources);
            row
        })
        .collect();
    let stamps = vec![
        RestoreLifecycle {
            created_at: Some("2025-01-01T00:00:00Z".into()),
            consolidated_at: None,
            consolidation_failed_at: Some("2025-01-02T00:00:00Z".into()),
            proof_count: Some(5)
        };
        observations.len()
    ];
    let doc_ids: Vec<_> = (1..=200).map(|i| format!("doc-{i}")).collect();
    let tags = vec!["fixture".into()];
    let events: Vec<_> = doc_ids
        .iter()
        .map(|id| (id.as_str(), tags.as_slice()))
        .collect();
    let mut times: [[Vec<Duration>; 2]; 3] = std::array::from_fn(|_| [Vec::new(), Vec::new()]);
    for round in 0..7 {
        for variant in [round % 2, 1 - round % 2] {
            let mut tx = f.store.pool().begin().await.unwrap();
            let start = Instant::now();
            let ids = if variant == 0 {
                let ids = f
                    .store
                    .insert_observations(&mut tx, &s, bank, &observations)
                    .await
                    .unwrap();
                let rows: Vec<_> = ids
                    .iter()
                    .zip(&stamps)
                    .map(|(&id, stamp)| LegacyLifecycle {
                        id,
                        created_at: stamp.created_at.clone(),
                        consolidated_at: stamp.consolidated_at.clone(),
                        consolidation_failed_at: stamp.consolidation_failed_at.clone(),
                        proof_count: stamp.proof_count,
                    })
                    .collect();
                legacy_restore_fact_lifecycle_in(&mut tx, &s, bank, &rows)
                    .await
                    .unwrap();
                ids
            } else {
                f.store
                    .insert_transfer_facts_in(&mut tx, &s, bank, &observations, &stamps, true)
                    .await
                    .unwrap()
            };
            let elapsed = start.elapsed();
            let count:i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {units_table} WHERE id=ANY($1) AND created_at='2025-01-01' AND consolidation_failed_at='2025-01-02' AND proof_count=5"))).bind(&ids).fetch_one(&mut *tx).await.unwrap();
            assert_eq!(count, 500);
            tx.rollback().await.unwrap();
            if round > 0 {
                times[0][variant].push(elapsed);
            }
            let mut tx = f.store.pool().begin().await.unwrap();
            let start = Instant::now();
            if variant == 0 {
                for model in &models {
                    assert!(
                        PgStore::insert_transfer_mental_model_in(&mut tx, &s, model)
                            .await
                            .unwrap()
                    );
                }
            } else {
                assert_eq!(
                    PgStore::insert_transfer_mental_models_in(&mut tx, &s, &models)
                        .await
                        .unwrap()
                        .len(),
                    200
                );
            }
            let elapsed = start.elapsed();
            let count:i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {model_table} WHERE bank_id=$1 AND id LIKE 'new-%' AND created_at='2025-01-01' AND embedding='[1,0,0]'::public.vector"))).bind(bank).fetch_one(&mut *tx).await.unwrap();
            assert_eq!(count, 200);
            tx.rollback().await.unwrap();
            if round > 0 {
                times[1][variant].push(elapsed);
            }
            let mut tx = f.store.pool().begin().await.unwrap();
            let start = Instant::now();
            if variant == 0 {
                for (id, tags) in &events {
                    f.store
                        .queue_retain_events_in(&mut tx, &s, bank, id, tags, None)
                        .await
                        .unwrap();
                }
            } else {
                f.store
                    .queue_retain_events_batch_in(&mut tx, &s, bank, &events, None)
                    .await
                    .unwrap();
            }
            let elapsed = start.elapsed();
            let rows:Vec<(String,String,i64)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT task_payload->>'event', task_payload->'data'->>'document_id',(task_payload->'data'->>'memory_unit_count')::bigint FROM {} WHERE bank_id=$1 AND operation_type='webhook_delivery' ORDER BY 1,2",s.qualify("async_operations")))).bind(bank).fetch_all(&mut *tx).await.unwrap();
            let mut expected: Vec<_> = events
                .iter()
                .flat_map(|(id, _)| {
                    ["retain.completed", "retain.extract_and_embed"]
                        .map(|event| (event.to_owned(), (*id).to_owned(), 0))
                })
                .collect();
            expected.sort();
            assert_eq!(rows, expected);
            tx.rollback().await.unwrap();
            if round > 0 {
                times[2][variant].push(elapsed);
            }
        }
    }
    for (name, [old, new]) in [
        "lifecycle 500 observations",
        "200 mental models",
        "200 docs / 400 webhook deliveries",
    ]
    .into_iter()
    .zip(times)
    {
        println!("PASS3 {name}: {:.3} -> {:.3} ms", median(old), median(new));
    }
    f.cleanup().await;
}
