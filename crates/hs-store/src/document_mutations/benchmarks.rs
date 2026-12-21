//! Paired Doc 14 benchmarks using real PostgreSQL 18 rows and repository paths.
use super::*;
use crate as hs_store;
use hs_core::config::HindsightConfig;
use hs_store::{BankDefaults, DocumentEvent, tags::TagFilter};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fmt::Debug,
    hint::black_box,
    time::{Duration, Instant},
};
use uuid::Uuid;

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

async fn paired<T: Debug + PartialEq>(
    label: &str,
    before: impl AsyncFn() -> T,
    after: impl AsyncFn() -> T,
) {
    let expected = before().await;
    assert_eq!(expected, after().await, "{label}");
    let mut old = Vec::new();
    let mut new = Vec::new();
    for round in 0..13 {
        for baseline in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let result = if baseline {
                before().await
            } else {
                after().await
            };
            let elapsed = start.elapsed();
            black_box(&result);
            assert_eq!(result, expected);
            if round > 1 {
                if baseline {
                    old.push(elapsed);
                } else {
                    new.push(elapsed);
                }
            }
        }
    }
    eprintln!("{label}: {:?} -> {:?}", median(&mut old), median(&mut new));
}

#[derive(Default)]
struct LegacyTally {
    counts: DocumentDeleteCounts,
    sources: HashSet<Uuid>,
    observations: HashSet<Uuid>,
    co_sources: HashSet<Uuid>,
}
impl LegacyTally {
    fn add(&mut self, batch: DocumentDeleteBatch) {
        self.counts.documents += batch.documents;
        self.counts.memory_units += batch.memory_units;
        self.sources.extend(batch.source_ids);
        self.observations.extend(batch.observation_ids);
        self.co_sources.extend(batch.co_sources);
    }

    fn counts(&self) -> DocumentDeleteCounts {
        DocumentDeleteCounts {
            observations: self.observations.len(),
            sources_requeued: self.co_sources.difference(&self.sources).count(),
            ..self.counts.clone()
        }
    }
}

async fn previous_preview(
    store: &PgStore,
    schema: &Schema<'_>,
    selector: &DocumentSelector,
) -> DocumentDeleteCounts {
    let ids = store
        .select_delete_documents(schema, "bank", selector)
        .await
        .unwrap();
    let mut tally = LegacyTally::default();
    for ids in ids.chunks(100) {
        tally.add(
            store
                .preview_delete_document_batch(schema, "bank", ids)
                .await
                .unwrap(),
        );
    }
    tally.counts()
}

async fn previous_history(store: &PgStore, schema: &Schema<'_>, document: &str) -> (i64, Value) {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "WITH matched AS (SELECT operation_id,created_at,result_metadata FROM {}
         WHERE bank_id='bank' AND result_metadata->'document_events' @> $1::jsonb),
         paged AS (SELECT operation_id,created_at,result_metadata FROM matched
            ORDER BY created_at DESC,operation_id DESC LIMIT 50 OFFSET 0)
         SELECT (SELECT count(*) FROM matched),
         coalesce((SELECT jsonb_agg(jsonb_set(e,'{{operation_id}}',to_jsonb(operation_id))
         ORDER BY (e->>'created_at')::timestamptz DESC,operation_id DESC)
         FROM paged CROSS JOIN LATERAL jsonb_array_elements(result_metadata->'document_events') e
         WHERE e->>'document_id'=$2),'[]'::jsonb)",
        schema.qualify("async_operations")
    )))
    .bind(json!([{"document_id":document}]))
    .bind(document)
    .fetch_one(store.pool())
    .await
    .unwrap()
}

async fn seed_document_benchmark(store: &PgStore, schema: &Schema<'_>) {
    let docs = schema.qualify("documents");
    let units = schema.qualify("memory_units");
    let chunks = schema.qualify("chunks");
    let ops = schema.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {docs}(id,bank_id,tags,retain_params)
        SELECT CASE WHEN i%2=0 THEN 'delete-' ELSE 'keep-' END||i,'bank',
            ARRAY['fixture']::varchar[],jsonb_build_object('metadata',jsonb_build_object('group',(i%3)::text))
        FROM generate_series(1,4000)i")))
        .execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {chunks}(chunk_id,document_id,bank_id,chunk_index,chunk_text)
        SELECT 'bank_'||id||'_0',id,'bank',0,'fixture chunk' FROM {docs} WHERE bank_id='bank'"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {units}(id,bank_id,document_id,chunk_id,text,fact_type)
        SELECT md5('fact-'||i||'-'||j)::uuid,'bank',CASE WHEN j%4<>0 THEN d.id END,
            CASE WHEN j%2=0 THEN 'bank_'||d.id||'_0' END,'fact '||i||'-'||j,'world'
        FROM generate_series(1,4000)i CROSS JOIN generate_series(1,8)j
        CROSS JOIN LATERAL (SELECT CASE WHEN i%2=0 THEN 'delete-' ELSE 'keep-' END||i AS id)d"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids)
        SELECT 'bank','observation '||i,'observation',
          ARRAY[md5('fact-'||i||'-1')::uuid,md5('fact-'||(i%4000+1)||'-1')::uuid,
                md5('fact-'||((i+199)%4000+1)||'-2')::uuid]
        FROM generate_series(1,4000)i"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let event = serde_json::to_value(DocumentEvent::new("fixture", "retain")).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {ops}(bank_id,operation_type,status,result_metadata,created_at)
        SELECT 'bank','retain','completed',
            jsonb_build_object('document_events',jsonb_build_array(jsonb_set($1::jsonb,'{{document_id}}',
                to_jsonb(CASE WHEN i%1000=0 THEN 'target' ELSE 'document-'||i END))),
                'progress',i),
            now()+make_interval(secs=>i)
        FROM generate_series(1,100000)i")))
        .bind(event).execute(store.pool()).await.unwrap();
    for table in [&ops, &docs, &units, &chunks] {
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
            .execute(store.pool())
            .await
            .unwrap();
    }
}

#[tokio::test]
#[ignore = "paired release-mode PostgreSQL 18 benchmark"]
async fn benchmark_doc14_history_and_delete_preview() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_doc14_bench_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    store
        .ensure_bank(&schema, "bank", &BankDefaults::default())
        .await
        .unwrap();
    seed_document_benchmark(&store, &schema).await;

    let selector = DocumentSelector {
        id_prefix: Some("delete-".into()),
        ..Default::default()
    };
    let scope = TagFilter::default();
    paired(
        "14 history, 100,000 operations / 100 matching",
        async || previous_history(&store, &schema, "target").await,
        async || {
            let result = store
                .document_history(&schema, "bank", "target", &scope, 50, 0)
                .await
                .unwrap()
                .unwrap();
            (result.total, serde_json::to_value(result.items).unwrap())
        },
    )
    .await;
    for (label, selector) in [
        ("14 preview, 2,000 documents / 16,000 facts", selector),
        (
            "14 preview, metadata-restricted",
            DocumentSelector {
                id_prefix: Some("delete-".into()),
                metadata: Some([("group".into(), "1".into())].into_iter().collect()),
                ..Default::default()
            },
        ),
        (
            "14 preview, one explicit document",
            DocumentSelector {
                document_ids: Some(vec!["delete-2".into()]),
                ..Default::default()
            },
        ),
        (
            "14 preview, 50 explicit documents",
            DocumentSelector {
                document_ids: Some((1..=50).map(|i| format!("delete-{}", i * 2)).collect()),
                ..Default::default()
            },
        ),
    ] {
        paired(
            label,
            async || previous_preview(&store, &schema, &selector).await,
            async || {
                store
                    .preview_document_delete(&schema, "bank", &selector)
                    .await
                    .unwrap()
            },
        )
        .await;
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

fn progress_batch(offset: usize) -> DocumentDeleteBatch {
    let first = (offset * 100) as u128;
    DocumentDeleteBatch {
        documents: 100,
        memory_units: 100,
        source_ids: (first..first + 100).map(Uuid::from_u128).collect(),
        observation_ids: (first..first + 300)
            .map(|i| Uuid::from_u128(i + 10_000_000))
            .collect(),
        co_sources: (first..first + 600)
            .map(|i| Uuid::from_u128(i + 20_000))
            .collect(),
        ..Default::default()
    }
}

#[test]
fn progress_tally_preserves_distinct_and_later_deleted_sources() {
    let mut old = LegacyTally::default();
    let mut new = DocumentDeleteTally::default();
    for index in 0..300 {
        old.add(progress_batch(index));
        new.add(progress_batch(index));
        assert_eq!(old.counts(), new.counts());
    }
}

#[test]
#[ignore = "paired release-mode bulk delete progress benchmark"]
fn benchmark_doc14_progress_tally() {
    let mut old_samples = Vec::new();
    let mut new_samples = Vec::new();
    for round in 0..9 {
        for baseline in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            if baseline {
                let mut tally = LegacyTally::default();
                for index in 0..500 {
                    tally.add(progress_batch(index));
                    black_box(tally.counts());
                }
                old_samples.push(start.elapsed());
            } else {
                let mut tally = DocumentDeleteTally::default();
                for index in 0..500 {
                    tally.add(progress_batch(index));
                    black_box(tally.counts());
                }
                new_samples.push(start.elapsed());
            }
        }
    }
    eprintln!(
        "14 progress, 500 batches / 50,000 sources: {:?} -> {:?}",
        median(&mut old_samples),
        median(&mut new_samples)
    );
}

async fn seed_progress_benchmark(
    store: &PgStore,
    schema: &Schema<'_>,
    bank: &str,
) -> hs_core::WorkerClaim {
    store
        .ensure_bank(schema, bank, &BankDefaults::default())
        .await
        .unwrap();
    let docs = schema.qualify("documents");
    let chunks = schema.qualify("chunks");
    let units = schema.qualify("memory_units");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {docs}(id,bank_id) SELECT CASE WHEN i=0 THEN 'keep' ELSE 'delete-'||i END,$1 FROM generate_series(0,500)i"))).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {chunks}(chunk_id,bank_id,document_id,chunk_index,chunk_text) SELECT $1||'_'||id,$1,id,0,'fixture' FROM {docs} WHERE bank_id=$1"))).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,document_id,chunk_id,text,fact_type) SELECT md5($1||':'||i||':'||j)::uuid,$1,CASE WHEN j%4<>0 THEN d.id END,CASE WHEN j%2=0 THEN $1||'_'||d.id END,'fact','world' FROM generate_series(0,500)i CROSS JOIN generate_series(1,4)j CROSS JOIN LATERAL (SELECT CASE WHEN i=0 THEN 'keep' ELSE 'delete-'||i END AS id)d"))).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids) SELECT $1,'observation','observation',ARRAY[md5($1||':'||i||':1')::uuid,md5($1||':'||(i%500+1)||':2')::uuid,md5($1||':0:1')::uuid] FROM generate_series(1,500)i"))).bind(bank).execute(store.pool()).await.unwrap();
    let operation = Uuid::new_v4();
    store
        .insert_operation(
            schema,
            bank,
            &hs_store::NewOperation {
                id: operation,
                operation_type: "delete_documents".into(),
                payload: json!({"type":"delete_documents"}),
                serialization_key: Some("delete_documents".into()),
            },
        )
        .await
        .unwrap();
    let row = store
        .claim_batch(schema, bank, &["delete_documents".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(row.operation_id, operation);
    hs_core::WorkerClaim {
        operation_id: operation,
        worker_id: bank.into(),
        claimed_at: row.claimed_at.unwrap(),
    }
}
async fn legacy_progress_delete(
    store: &PgStore,
    schema: &Schema<'_>,
    bank: &str,
    claim: &hs_core::WorkerClaim,
    selector: &DocumentSelector,
) -> DocumentDeleteCounts {
    let docs = store
        .select_delete_documents(schema, bank, selector)
        .await
        .unwrap();
    let ctx = hs_core::RequestContext {
        worker_claim: Some(claim.clone()),
        ..Default::default()
    };
    let operation = claim.operation_id;
    let mut tally = DocumentDeleteTally::default();
    for batch in docs.chunks(100) {
        let removed = store
            .delete_document_batch(schema, bank, batch, &ctx)
            .await
            .unwrap();
        tally.add(removed);
        store
            .record_document_delete_progress(
                schema,
                bank,
                operation,
                &tally.counts(),
                docs.len(),
                &ctx,
            )
            .await
            .unwrap();
    }
    tally.counts()
}
async fn durable_progress_delete(
    store: &PgStore,
    schema: &Schema<'_>,
    bank: &str,
    claim: &hs_core::WorkerClaim,
    selector: &DocumentSelector,
) -> DocumentDeleteCounts {
    let ctx = hs_core::RequestContext {
        worker_claim: Some(claim.clone()),
        ..Default::default()
    };
    let operation = claim.operation_id;
    loop {
        let progress = store
            .advance_document_delete(schema, bank, operation, selector, 100, &ctx)
            .await
            .unwrap();
        if !progress.pending {
            break;
        }
    }
    store
        .finish_document_delete(schema, bank, operation, false, &ctx)
        .await
        .unwrap()
        .counts
}
#[tokio::test]
#[ignore = "paired release-mode PostgreSQL 18 bulk-delete transaction benchmark"]
async fn benchmark_doc14_delete_progress_transactions() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_delete_progress_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    let selector = DocumentSelector {
        id_prefix: Some("delete-".into()),
        ..Default::default()
    };
    let expected = DocumentDeleteCounts {
        documents: 500,
        memory_units: 2000,
        observations: 500,
        sources_requeued: 1,
    };
    let mut old = Vec::new();
    let mut new = Vec::new();
    for round in 0..7 {
        let old_bank = format!("old-{round}");
        let new_bank = format!("new-{round}");
        let old_operation = seed_progress_benchmark(&store, &schema, &old_bank).await;
        let new_operation = seed_progress_benchmark(&store, &schema, &new_bank).await;
        for baseline in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let result = if baseline {
                legacy_progress_delete(&store, &schema, &old_bank, &old_operation, &selector).await
            } else {
                durable_progress_delete(&store, &schema, &new_bank, &new_operation, &selector).await
            };
            let elapsed = start.elapsed();
            assert_eq!(result, expected);
            black_box(&result);
            if round > 0 {
                if baseline {
                    old.push(elapsed);
                } else {
                    new.push(elapsed);
                }
            }
        }
        let before = store
            .get_operation(&schema, &old_bank, old_operation.operation_id)
            .await
            .unwrap()
            .unwrap();
        let after = store
            .get_operation(&schema, &new_bank, new_operation.operation_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(before.result_metadata, after.result_metadata);
    }
    eprintln!(
        "14 delete progress, 500 documents / 2,000 facts / 5 batches: {:?} -> {:?}; 10 -> 6 bank commits",
        median(&mut old),
        median(&mut new)
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

#[derive(Default)]
struct DocumentDeleteTally {
    counts: DocumentDeleteCounts,
    sources: HashSet<MemoryId>,
    observations: HashSet<MemoryId>,
    co_sources: HashSet<MemoryId>,
}
impl DocumentDeleteTally {
    fn add(&mut self, batch: DocumentDeleteBatch) {
        self.counts.documents += batch.documents;
        self.counts.memory_units += batch.memory_units;
        for source in batch.source_ids {
            if self.sources.insert(source) {
                self.co_sources.remove(&source);
            }
        }
        self.observations.extend(batch.observation_ids);
        self.co_sources.extend(
            batch
                .co_sources
                .into_iter()
                .filter(|id| !self.sources.contains(id)),
        );
    }
    #[must_use]
    fn counts(&self) -> DocumentDeleteCounts {
        DocumentDeleteCounts {
            observations: self.observations.len(),
            sources_requeued: self.co_sources.len(),
            ..self.counts.clone()
        }
    }
}

impl PgStore {
    /// Select documents using the reference's intersection semantics.
    /// # Errors
    /// Rejects invalid selectors and propagates database errors.
    async fn select_delete_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        selector: &DocumentSelector,
    ) -> Result<Vec<String>> {
        let filter = deletion_filter(selector);
        let mut sql = QueryBuilder::new("");
        push_selected_documents(&mut sql, s, bank, selector, &filter)?;
        sql.push(" ORDER BY id");
        sql.build_query_scalar()
            .fetch_all(self.pool())
            .await
            .map_err(db)
    }
    /// Compute distinct source and dependent observation counts without writing.
    /// # Errors
    /// Propagates database errors.
    async fn preview_delete_document_batch(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<DocumentDeleteBatch> {
        let mut conn = self.acquire().await?;
        legacy_read_delete_batch(&mut conn, s, bank, ids).await
    }
    /// Delete a set of selected documents in a bounded bank commit.
    /// # Errors
    /// Propagates storage and claim errors.
    async fn delete_document_batch(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        ctx: &RequestContext,
    ) -> Result<DocumentDeleteBatch> {
        self.with_bank_commit(s, bank, async |tx| {
            ctx.check_cancelled()?;
            Self::require_worker_claim_in(tx, s, bank, ctx.worker_claim.as_ref()).await?;
            let batch = legacy_read_delete_batch(tx, s, bank, ids).await?;
            if !self.native_file_storage {
                let _ = Self::document_file_keys_in(tx, s, bank, ids).await?;
            }
            Self::delete_document_ids_in(tx, s, bank, ids, &batch.affected_ids).await?;
            Ok(batch)
        })
        .await
    }
    /// Record completed-batch progress on the live bulk-delete claim.
    /// # Errors
    /// Propagates claim and storage failures.
    async fn record_document_delete_progress(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: hs_core::types::OperationId,
        counts: &DocumentDeleteCounts,
        selected: usize,
        ctx: &RequestContext,
    ) -> Result<()> {
        self.with_bank_commit(s, bank, async |tx| {
            Self::require_worker_claim_in(tx, s, bank, ctx.worker_claim.as_ref()).await?;
            write_delete_operation_progress(tx, s, bank, operation, counts, selected).await
        })
        .await
    }
}
async fn legacy_read_delete_batch(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[String],
) -> Result<DocumentDeleteBatch> {
    let docs = s.qualify("documents");
    let units = s.qualify("memory_units");
    let documents: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {docs} WHERE bank_id=$1 AND id=ANY($2)"
    )))
    .bind(bank)
    .bind(ids)
    .fetch_one(&mut *conn)
    .await
    .map_err(db)?;
    let affected = affected_document_units_sql(s, "m.id,m.fact_type");
    let rows: Vec<(MemoryId, String)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "WITH selected AS (SELECT unnest($2::text[]) AS id) {affected}"
    )))
    .bind(bank)
    .bind(ids)
    .fetch_all(&mut *conn)
    .await
    .map_err(db)?;
    let memory_units = rows.len();
    let affected_ids = rows.iter().map(|(id, _)| *id).collect();
    let sources: Vec<_> = rows
        .into_iter()
        .filter(|(_, kind)| kind == "world" || kind == "experience")
        .map(|(id, _)| id)
        .collect();
    let observations:Vec<(MemoryId,Vec<MemoryId>)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT id,coalesce(source_memory_ids,ARRAY[]::uuid[]) FROM {units} WHERE bank_id=$1 AND fact_type='observation' AND source_memory_ids && $2"))).bind(bank).bind(&sources).fetch_all(conn).await.map_err(db)?;
    Ok(DocumentDeleteBatch {
        documents: usize::try_from(documents).map_err(anyhow::Error::from)?,
        memory_units,
        source_ids: sources,
        affected_ids,
        observation_ids: observations.iter().map(|(id, _)| *id).collect(),
        co_sources: observations.into_iter().flat_map(|(_, ids)| ids).collect(),
    })
}

impl PgStore {
    async fn previous_advance_document_delete(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        selector: &DocumentSelector,
        limit: i64,
        ctx: &RequestContext,
    ) -> Result<DocumentDeleteProgress> {
        if !(1..=100).contains(&limit) {
            return Err(Error::BadRequest(
                "Invalid document-delete batch size".into(),
            ));
        }
        self.with_bank_commit(s, bank, async |tx| {
            require_delete_operation(tx, s, bank, operation, ctx).await?;
            let (ids, initialized) =
                if let Some(ids) = pending_delete_targets(tx, s, operation, limit).await? {
                    (ids, false)
                } else {
                    initialize_delete_selection(tx, s, bank, operation, selector).await?;
                    (
                        pending_delete_targets(tx, s, operation, limit)
                            .await?
                            .ok_or(Error::Replan)?,
                        true,
                    )
                };
            if ids.is_empty() {
                let progress = read_delete_progress(tx, s, operation).await?;
                if initialized {
                    write_delete_operation_progress(
                        tx,
                        s,
                        bank,
                        operation,
                        &progress.counts,
                        progress.selected,
                    )
                    .await?;
                }
                return Ok(progress);
            }
            let batch = legacy_read_delete_batch(tx, s, bank, &ids).await?;
            let retired_files = if self.native_file_storage {
                Vec::new()
            } else {
                Self::document_file_keys_in(tx, s, bank, &ids).await?
            };
            Self::delete_document_ids_in(tx, s, bank, &ids, &batch.affected_ids).await?;
            let mut progress =
                checkpoint_delete_batch(tx, s, bank, operation, &ids, &batch).await?;
            progress.retired_files = retired_files;
            Ok(progress)
        })
        .await
    }
}

#[tokio::test]
#[ignore = "paired release durable delete receipt benchmark"]
async fn benchmark_doc14_pass3_delete_receipt() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_pass3_delete_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    let selector = DocumentSelector {
        id_prefix: Some("delete-".into()),
        ..Default::default()
    };
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..7 {
        let banks = [format!("before-{round}"), format!("after-{round}")];
        let claims = [
            seed_progress_benchmark(&store, &schema, &banks[0]).await,
            seed_progress_benchmark(&store, &schema, &banks[1]).await,
        ];
        for variant in [round % 2, 1 - round % 2] {
            let bank = &banks[variant];
            let claim = &claims[variant];
            let ctx = hs_core::RequestContext {
                worker_claim: Some(claim.clone()),
                ..Default::default()
            };
            let op = claim.operation_id;
            let start = Instant::now();
            loop {
                let progress = if variant == 0 {
                    store
                        .previous_advance_document_delete(&schema, bank, op, &selector, 100, &ctx)
                        .await
                        .unwrap()
                } else {
                    store
                        .advance_document_delete(&schema, bank, op, &selector, 100, &ctx)
                        .await
                        .unwrap()
                };
                if !progress.pending {
                    break;
                }
            }
            let counts = store
                .finish_document_delete(&schema, bank, op, false, &ctx)
                .await
                .unwrap()
                .counts;
            let elapsed = start.elapsed();
            assert_eq!(
                counts,
                DocumentDeleteCounts {
                    documents: 500,
                    memory_units: 2000,
                    observations: 500,
                    sources_requeued: 1
                }
            );
            if round > 0 {
                times[variant].push(elapsed);
            }
        }
    }
    println!(
        "PASS3 durable delete 500 documents/2000 facts: {:?} -> {:?}",
        median(&mut times[0]),
        median(&mut times[1])
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        crate::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}
