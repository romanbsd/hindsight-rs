//! Live PostgreSQL 18 repository contracts.
//!
//! Set `HINDSIGHT_STORAGE_TEST_URL` to a disposable pgvector database and run
//! `cargo test -p hs-store --test storage -- --ignored`.

use std::{sync::Arc, time::Duration};

use hs_core::{
    Error, RequestContext,
    config::{BankConfigStore, ConfigResolver, HindsightConfig},
    time::utc_now,
    types::{
        Chunk, Directive, Document, FactType, JsonObject, LinkType, MentalModel, OperationStatus,
        TagGroup, TagResolution, TagsMatch, Webhook,
    },
};
use hs_store::{
    AuditRecord, BankDefaults, BankListFilter, BankPatch, DocumentListFilter, FactBatch, FactWrite,
    HalfVector, KnowledgePage, KnowledgePageKind, LlmRequest, NewEntity, NewLink, NewOperation,
    NewUnit, Page, PgStore, RetentionTable, Schema, UnitEdit, UnitListQuery, Vector,
    bank_index_name,
    recall::{
        ChunkFetch, CombinedRecall, HydrateOptions, HydrationTarget, LinkExpansion, RecallFilter,
        RecallSource, ResponseHydration, TemporalQuery, TemporalRecall,
    },
    tags::TagFilter,
};
use serde_json::json;
use sqlx::{QueryBuilder, types::Json};
use tokio::sync::Notify;
use uuid::Uuid;

async fn fixture() -> (PgStore, String) {
    let database_url = std::env::var("HINDSIGHT_STORAGE_TEST_URL")
        .expect("set HINDSIGHT_STORAGE_TEST_URL to a disposable PostgreSQL 18 database");
    let config = HindsightConfig {
        database_url: Some(database_url),
        db_pool_min_size: 0,
        db_pool_max_size: 8,
        vector_index_min_rows: 2,
        ..HindsightConfig::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_test_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    store.ensure_embedding_dimension(&schema, 3).await.unwrap();
    (store, name)
}

async fn clean(store: &PgStore, s: &Schema<'_>) {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(s.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

async fn bank(store: &PgStore, s: &Schema<'_>, name: &str) -> hs_core::types::Bank {
    store
        .ensure_bank(s, name, &BankDefaults::default())
        .await
        .unwrap()
        .0
}

fn document(bank: &str, id: &str) -> Document {
    let now = utc_now();
    Document {
        id: id.into(),
        bank_id: bank.into(),
        original_text: Some("ginger and tea".into()),
        content_hash: Some("first".into()),
        created_at: now,
        updated_at: now,
        retain_params: Some(json!({"mode":"append"})),
        tags: vec!["tea".into()],
        file_storage_key: None,
        file_original_name: None,
        file_content_type: None,
    }
}

fn chunk(bank: &str, document: &str) -> Chunk {
    Chunk {
        chunk_id: format!("{bank}_{document}_0"),
        bank_id: bank.into(),
        document_id: document.into(),
        chunk_index: 0,
        chunk_text: "ginger and tea".into(),
        created_at: utc_now(),
        content_hash: Some("chunk".into()),
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn retain_snapshot_checks_bank_incarnation_and_optional_document_together() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "guard").await;
    let identity = store
        .get_bank_identity(&schema, "guard")
        .await
        .unwrap()
        .unwrap();
    let doc = store
        .upsert_document(&schema, &document("guard", "saved"))
        .await
        .unwrap();
    let version = hs_store::DocumentVersion::from(&doc);
    let mut tx = store.begin_bank_commit(&schema, "guard").await.unwrap();
    let check = async |tx: &mut hs_store::PgTx,
                       id: &str,
                       key,
                       prior: Option<&hs_store::DocumentVersion>| {
        PgStore::require_retain_snapshot(tx, &schema, "guard", key, id, prior).await
    };
    check(&mut tx, "new", identity, None).await.unwrap();
    check(&mut tx, "saved", identity, Some(&version))
        .await
        .unwrap();
    assert!(matches!(
        check(&mut tx, "saved", identity, None).await,
        Err(Error::Replan)
    ));
    assert!(matches!(
        check(&mut tx, "new", identity, Some(&version)).await,
        Err(Error::Replan)
    ));
    assert!(matches!(
        check(&mut tx, "new", Uuid::new_v4(), None).await,
        Err(Error::NotFound(_))
    ));
    tx.rollback().await.unwrap();
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // All failures and successful normalization exercise one shared document.
async fn metadata_patch_checks_legacy_scope_and_preserves_noop_units() {
    use hs_store::DocumentPatch;
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bank(&store, &s, "bank").await;
    store
        .upsert_document(&s, &document("bank", "doc"))
        .await
        .unwrap();
    let chunk = chunk("bank", "doc");
    store
        .replace_chunks(&s, "bank", "doc", std::slice::from_ref(&chunk))
        .await
        .unwrap();
    let ids = [Uuid::new_v4(), Uuid::new_v4()];
    let units = s.qualify("memory_units");
    // The first fact reaches the document twice. The second reaches it only
    // through a legacy chunk reference, so both authorization and update must include it.
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,document_id,chunk_id,text,fact_type,tags,observation_scopes) VALUES ($1,'bank','doc',$3,'direct','world',ARRAY['tea'],'null'::jsonb),($2,'bank',NULL,$3,'legacy','world',ARRAY['private'],NULL)")))
        .bind(ids[0]).bind(ids[1]).bind(&chunk.chunk_id).execute(store.pool()).await.unwrap();
    let patch = DocumentPatch {
        metadata: Some([("reviewed".into(), "yes".into())].into_iter().collect()),
        ..Default::default()
    };
    let ctx = RequestContext {
        tag_scope: vec![TagGroup::Leaf {
            tags: vec!["tea".into()],
            r#match: TagsMatch::AllStrict,
            resolve: TagResolution::Exact,
        }]
        .into(),
        write_tag_scope: Some(vec!["tea".into()].into()),
        ..Default::default()
    };
    let config = HindsightConfig::default();
    assert!(matches!(
        store
            .patch_document(&s, "bank", "doc", &patch, &config, &ctx)
            .await,
        Err(Error::Forbidden(_))
    ));
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {units} SET tags=ARRAY['tea'],observation_scopes=$2 WHERE id=$1"
    )))
    .bind(ids[1])
    .bind(json!([["forbidden"]]))
    .execute(store.pool())
    .await
    .unwrap();
    assert!(matches!(
        store
            .patch_document(&s, "bank", "doc", &patch, &config, &ctx)
            .await,
        Err(Error::Forbidden(_))
    ));
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {units} SET observation_scopes=$2 WHERE id=$1"
    )))
    .bind(ids[1])
    .bind(json!("invalid_mode"))
    .execute(store.pool())
    .await
    .unwrap();
    assert!(matches!(
        store
            .patch_document(&s, "bank", "doc", &patch, &config, &ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {units} SET observation_scopes=$2 WHERE id=$1"
    )))
    .bind(ids[1])
    .bind(json!("\"combined\""))
    .execute(store.pool())
    .await
    .unwrap();
    assert!(
        store
            .patch_document(&s, "bank", "doc", &patch, &config, &ctx)
            .await
            .unwrap()
    );
    let mut before = store.get_units(&s, "bank", &ids).await.unwrap();
    assert_eq!(before.len(), 2);
    for unit in &before {
        assert_eq!(unit.metadata["reviewed"], "yes");
    }
    assert_eq!(
        before
            .iter()
            .find(|unit| unit.id == ids[0])
            .unwrap()
            .observation_scopes,
        None
    );
    assert_eq!(
        before
            .iter()
            .find(|unit| unit.id == ids[1])
            .unwrap()
            .observation_scopes,
        Some(json!("combined"))
    );
    assert!(
        store
            .patch_document(&s, "bank", "doc", &patch, &config, &ctx)
            .await
            .unwrap()
    );
    let mut after = store.get_units(&s, "bank", &ids).await.unwrap();
    before.sort_by_key(|unit| unit.id);
    after.sort_by_key(|unit| unit.id);
    assert_eq!(
        before, after,
        "metadata equality must not change a fact's version or consolidation state"
    );
    clean(&store, &s).await;
}

async fn seed_delete_resume_fixture(store: &PgStore, s: &Schema<'_>) {
    for id in ["delete-a", "delete-b", "keep"] {
        store
            .upsert_document(s, &document("bank", id))
            .await
            .unwrap();
    }
    let first = chunk("bank", "delete-a");
    store
        .replace_chunks(s, "bank", "delete-a", std::slice::from_ref(&first))
        .await
        .unwrap();
    let ids = [
        Uuid::new_v4(),
        Uuid::new_v4(),
        Uuid::new_v4(),
        Uuid::new_v4(),
    ];
    let units = s.qualify("memory_units");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,document_id,chunk_id,text,fact_type) VALUES ($1,'bank','delete-a',$5,'a','world'),($2,'bank',NULL,$5,'legacy','world'),($3,'bank','delete-b',NULL,'b','world'),($4,'bank','keep',NULL,'keep','world')")))
        .bind(ids[0]).bind(ids[1]).bind(ids[2]).bind(ids[3]).bind(&first.chunk_id).execute(store.pool()).await.unwrap();
    for sources in [
        vec![ids[0], ids[2], ids[3]],
        vec![ids[1], ids[3]],
        vec![ids[2], ids[3]],
    ] {
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,source_memory_ids) VALUES ('bank','derived','observation',$1)"))).bind(sources).execute(store.pool()).await.unwrap();
    }
}
async fn delete_claim(store: &PgStore, s: &Schema<'_>, worker: &str) -> hs_core::WorkerClaim {
    let row = store
        .claim_batch(s, worker, &["delete_documents".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    hs_core::WorkerClaim {
        operation_id: row.operation_id,
        worker_id: worker.into(),
        claimed_at: row.claimed_at.unwrap(),
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // Verify the full persisted claim lifecycle and operation cascade.
async fn bulk_delete_retries_keep_frozen_selection_and_distinct_progress() {
    use hs_store::{DocumentDeleteCounts, DocumentSelector, OperationOutcome};
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bank(&store, &s, "bank").await;
    seed_delete_resume_fixture(&store, &s).await;
    let selector = DocumentSelector {
        id_prefix: Some("delete-".into()),
        ..Default::default()
    };
    let expected = store
        .preview_document_delete(&s, "bank", &selector)
        .await
        .unwrap();
    assert_eq!(
        expected,
        DocumentDeleteCounts {
            documents: 2,
            memory_units: 3,
            observations: 3,
            sources_requeued: 1
        }
    );
    let operation = Uuid::new_v4();
    store
        .insert_operation(
            &s,
            "bank",
            &NewOperation {
                id: operation,
                operation_type: "delete_documents".into(),
                payload: json!({"selector":selector}),
                serialization_key: Some("delete_documents".into()),
            },
        )
        .await
        .unwrap();
    let claim = delete_claim(&store, &s, "delete-before-retry").await;
    let old_ctx = RequestContext {
        worker_claim: Some(claim),
        ..Default::default()
    };
    let first = store
        .advance_document_delete(&s, "bank", operation, &selector, 1, &old_ctx)
        .await
        .unwrap();
    assert_eq!(first.selected, 2);
    assert_eq!(
        first.counts,
        DocumentDeleteCounts {
            documents: 1,
            memory_units: 2,
            observations: 2,
            sources_requeued: 2
        }
    );
    assert!(first.pending);
    assert!(matches!(
        store
            .finish_document_delete(&s, "bank", operation, true, &old_ctx)
            .await,
        Err(Error::Replan)
    ));
    let op = store
        .get_operation(&s, "bank", operation)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(op.result_metadata["sources_requeued"], 2);
    assert!(store.cancel_operation(&s, "bank", operation).await.unwrap());
    assert!(matches!(
        store
            .advance_document_delete(&s, "bank", operation, &selector, 1, &old_ctx)
            .await,
        Err(Error::Cancelled)
    ));
    // A matching document recreated after an already committed batch and a
    // newly matching document are outside the durable original target list.
    for id in ["delete-a", "delete-c"] {
        store
            .upsert_document(&s, &document("bank", id))
            .await
            .unwrap();
    }
    assert!(
        store
            .retry_operation_now(&s, "bank", operation)
            .await
            .unwrap()
    );
    let claim = delete_claim(&store, &s, "delete-after-retry").await;
    let ctx = RequestContext {
        worker_claim: Some(claim.clone()),
        ..Default::default()
    };
    let progress = store
        .advance_document_delete(&s, "bank", operation, &selector, 100, &ctx)
        .await
        .unwrap();
    assert_eq!(progress.counts, expected);
    assert_eq!(progress.selected, 2);
    assert!(!progress.pending && !progress.finalized);
    let receipt = store
        .finish_document_delete(&s, "bank", operation, true, &ctx)
        .await
        .unwrap();
    assert!(receipt.finalized);
    let repeated = store
        .finish_document_delete(&s, "bank", operation, true, &ctx)
        .await
        .unwrap();
    assert_eq!(repeated.counts, receipt.counts);
    let consolidation_count: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {} WHERE bank_id='bank' AND operation_type='consolidation'",
        s.qualify("async_operations")
    )))
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(consolidation_count, 1);
    let replay = store
        .advance_document_delete(&s, "bank", operation, &selector, 100, &ctx)
        .await
        .unwrap();
    assert_eq!(replay.counts, expected);
    assert!(replay.finalized);
    for id in ["delete-a", "delete-c", "keep"] {
        assert!(store.get_document(&s, "bank", id).await.unwrap().is_some());
    }
    assert!(
        store
            .get_document(&s, "bank", "delete-b")
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        store
            .finish_owned_claim(
                &s,
                "bank",
                &claim,
                OperationOutcome::Completed(JsonObject::new()),
                JsonObject::new()
            )
            .await
            .unwrap()
    );
    let completed = store
        .advance_document_delete(
            &s,
            "bank",
            operation,
            &selector,
            100,
            &RequestContext::default(),
        )
        .await
        .unwrap();
    assert!(completed.finalized);
    assert_eq!(completed.counts, expected);
    assert_eq!(
        store
            .delete_terminal_operation_with_archive(&s, "bank", operation)
            .await
            .unwrap()
            .0,
        hs_store::DeleteOperationOutcome::Deleted
    );
    assert_delete_checkpoint_empty(&store, &s, operation).await;
    let empty_operation = Uuid::new_v4();
    let empty_selector = DocumentSelector {
        document_ids: Some(vec!["not-present".into()]),
        ..Default::default()
    };
    store
        .insert_operation(
            &s,
            "bank",
            &NewOperation {
                id: empty_operation,
                operation_type: "delete_documents".into(),
                payload: json!({"selector":empty_selector}),
                serialization_key: Some("delete_documents".into()),
            },
        )
        .await
        .unwrap();
    let empty_ctx = RequestContext {
        worker_claim: Some(delete_claim(&store, &s, "delete-empty").await),
        ..Default::default()
    };
    let empty = store
        .advance_document_delete(
            &s,
            "bank",
            empty_operation,
            &empty_selector,
            100,
            &empty_ctx,
        )
        .await
        .unwrap();
    assert_eq!(empty.counts, DocumentDeleteCounts::default());
    assert_eq!(empty.selected, 0);
    assert!(!empty.pending);
    let receipt = store
        .finish_document_delete(&s, "bank", empty_operation, true, &empty_ctx)
        .await
        .unwrap();
    assert!(receipt.finalized);
    assert_eq!(receipt.counts, empty.counts);
    clean(&store, &s).await;
}

async fn assert_delete_checkpoint_empty(store: &PgStore, s: &Schema<'_>, operation: Uuid) {
    for table in [
        "document_delete_runs",
        "document_delete_targets",
        "document_delete_evidence",
    ] {
        let count: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT count(*) FROM {} WHERE operation_id=$1",
            s.qualify(table)
        )))
        .bind(operation)
        .fetch_one(store.pool())
        .await
        .unwrap();
        assert_eq!(count, 0);
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn bulk_delete_checkpoint_rejects_other_task_claims_and_cascades_partial_pruning() {
    use hs_store::{DeleteOperationOutcome, DocumentSelector};
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bank(&store, &s, "bank").await;
    seed_delete_resume_fixture(&store, &s).await;
    let selector = DocumentSelector {
        id_prefix: Some("delete-".into()),
        ..Default::default()
    };
    let wrong = Uuid::new_v4();
    store
        .insert_operation(
            &s,
            "bank",
            &NewOperation {
                id: wrong,
                operation_type: "retain".into(),
                payload: json!({"type":"retain"}),
                serialization_key: None,
            },
        )
        .await
        .unwrap();
    let claim = store
        .claim_batch(&s, "retain-worker", &["retain".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    let ctx = RequestContext {
        worker_claim: Some(hs_core::WorkerClaim {
            operation_id: wrong,
            worker_id: "retain-worker".into(),
            claimed_at: claim.claimed_at.unwrap(),
        }),
        ..Default::default()
    };
    assert!(matches!(
        store
            .advance_document_delete(&s, "bank", wrong, &selector, 1, &ctx)
            .await,
        Err(Error::Cancelled)
    ));
    assert_delete_checkpoint_empty(&store, &s, wrong).await;
    let operation = Uuid::new_v4();
    store
        .insert_operation(
            &s,
            "bank",
            &NewOperation {
                id: operation,
                operation_type: "delete_documents".into(),
                payload: json!({"type":"delete_documents"}),
                serialization_key: Some("delete_documents".into()),
            },
        )
        .await
        .unwrap();
    let ctx = RequestContext {
        worker_claim: Some(delete_claim(&store, &s, "delete-worker").await),
        ..Default::default()
    };
    let step = store
        .advance_document_delete(&s, "bank", operation, &selector, 1, &ctx)
        .await
        .unwrap();
    assert!(step.pending);
    for table in ["document_delete_targets", "document_delete_evidence"] {
        let rows: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT count(*) FROM {} WHERE operation_id=$1",
            s.qualify(table)
        )))
        .bind(operation)
        .fetch_one(store.pool())
        .await
        .unwrap();
        assert!(rows > 0);
    }
    assert!(store.cancel_operation(&s, "bank", operation).await.unwrap());
    assert_eq!(
        store
            .delete_terminal_operation_with_archive(&s, "bank", operation)
            .await
            .unwrap()
            .0,
        DeleteOperationOutcome::Deleted
    );
    assert_delete_checkpoint_empty(&store, &s, operation).await;
    clean(&store, &s).await;
}

async fn verify_worker_index_upgrade(store: &PgStore, schema: &Schema<'_>) {
    let ledger = schema.qualify("_sqlx_migrations");
    // Replay the migration from a version-3 index layout, preserving imported rows.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DELETE FROM {ledger} WHERE version=4"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    for index in [
        "idx_async_operations_effective_serialization_key",
        "idx_async_operations_worker_id",
    ] {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP INDEX {}",
            schema.qualify(index)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "CREATE INDEX idx_async_operations_worker_id ON {}(worker_id) WHERE worker_id IS NOT NULL",
        schema.qualify("async_operations")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    store.migrate(schema).await.unwrap();
    let indexes: Vec<String> = sqlx::query_scalar("SELECT indexdef FROM pg_indexes WHERE schemaname=$1 AND indexname IN ('idx_async_operations_effective_serialization_key','idx_async_operations_worker_id')")
        .bind(schema.as_str()).fetch_all(store.pool()).await.unwrap();
    assert_eq!(indexes.len(), 2);
    assert!(
        indexes
            .iter()
            .any(|definition| definition.contains("COALESCE(serialization_key"))
    );
    assert!(
        indexes
            .iter()
            .any(|definition| definition.contains("worker_id IS NOT NULL")
                && definition.contains("status = 'processing'"))
    );
    assert_eq!(
        sqlx::query_scalar::<_, i64>(sqlx::AssertSqlSafe(format!(
            "SELECT count(*) FROM {ledger} WHERE version=4 AND success"
        )))
        .fetch_one(store.pool())
        .await
        .unwrap(),
        1
    );
}

async fn verify_page_index_upgrade(store: &PgStore, schema: &Schema<'_>) {
    let ledger = schema.qualify("_sqlx_migrations");
    // A deployed schema must pick up the new lookup index on its next migration.
    let lookup_index = schema.qualify("idx_kp_bank_model_lookup");
    assert!(
        sqlx::query_scalar::<_, bool>("SELECT to_regclass($1) IS NOT NULL")
            .bind(&lookup_index)
            .fetch_one(store.pool())
            .await
            .unwrap()
    );
    sqlx::query(sqlx::AssertSqlSafe(format!("DROP INDEX {lookup_index}")))
        .execute(store.pool())
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DELETE FROM {ledger} WHERE version=7"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    store.migrate(schema).await.unwrap();
    assert!(
        sqlx::query_scalar::<_, bool>("SELECT to_regclass($1) IS NOT NULL")
            .bind(&lookup_index)
            .fetch_one(store.pool())
            .await
            .unwrap()
    );
    assert_eq!(
        sqlx::query_scalar::<_, i64>(sqlx::AssertSqlSafe(format!(
            "SELECT count(*) FROM {ledger} WHERE version=7 AND success"
        )))
        .fetch_one(store.pool())
        .await
        .unwrap(),
        1
    );
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn baseline_adoption_and_tenancy() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let ledger = schema.qualify("_sqlx_migrations");
    let alembic = schema.qualify("alembic_version");
    let half: HalfVector = sqlx::query_scalar("SELECT '[1,2]'::public.halfvec")
        .fetch_one(store.pool())
        .await
        .unwrap();
    let bound: String = sqlx::query_scalar("SELECT $1::public.halfvec::text")
        .bind(&half)
        .fetch_one(store.pool())
        .await
        .unwrap();
    assert_eq!(bound, "[1,2]");
    let (first, created) = store
        .ensure_bank(&schema, "a", &BankDefaults::default())
        .await
        .unwrap();
    assert!(created);
    assert!(
        !store
            .ensure_bank(&schema, "a", &BankDefaults::default())
            .await
            .unwrap()
            .1
    );
    let version: String = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT version_num FROM {alembic}"
    )))
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(version, "d8f3b1a6c2e9");
    assert!(
        sqlx::query_scalar::<_, bool>("SELECT to_regprocedure($1) IS NULL")
            .bind(format!("{name}.banks_needing_consolidation()"))
            .fetch_one(store.pool())
            .await
            .unwrap()
    );

    verify_worker_index_upgrade(&store, &schema).await;
    verify_page_index_upgrade(&store, &schema).await;

    sqlx::query(sqlx::AssertSqlSafe(format!("DROP TABLE {ledger}")))
        .execute(store.pool())
        .await
        .unwrap();
    store.migrate(&schema).await.unwrap();
    assert_eq!(
        store
            .get_bank(&schema, "a")
            .await
            .unwrap()
            .unwrap()
            .internal_id,
        first.internal_id
    );
    let adopted: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {ledger} WHERE version=1 AND success"
    )))
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(adopted, 1);
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {alembic} SET version_num='old'"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    assert!(matches!(
        store.migrate(&schema).await,
        Err(Error::Conflict(_))
    ));
    let (other, other_name) = fixture().await;
    let other_schema = Schema::new(&other_name).unwrap();
    assert!(store.get_bank(&other_schema, "a").await.unwrap().is_none());
    clean(&other, &other_schema).await;
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn bank_config_lock_and_versions() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let ctx = RequestContext {
        schema: Some(name.clone()),
        ..RequestContext::default()
    };
    let resolver = ConfigResolver::new(
        Arc::new(HindsightConfig::default()),
        Arc::new(store.clone()),
        None,
    );
    let patch = JsonObject::from_iter([("retain_chunk_size".into(), json!(800))]);
    resolver.update("one", patch, &ctx).await.unwrap();
    assert_eq!(
        resolver
            .resolve("one", &ctx)
            .await
            .unwrap()
            .retain_chunk_size,
        800
    );
    resolver.reset("one", &ctx).await.unwrap();
    assert!(store.load("one", &ctx).await.unwrap().unwrap().is_empty());
    let doc = document("one", "doc");
    store.upsert_document(&schema, &doc).await.unwrap();
    Box::pin(exercise_commit_outcomes(&store, &schema)).await;
    Box::pin(exercise_commit_locks(&store, &schema, doc)).await;
    store
        .update_bank(
            &schema,
            "one",
            &BankPatch {
                name: Some(Some("Tea bank".into())),
                ..BankPatch::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .list_banks(
                &schema,
                Page::default(),
                &BankListFilter {
                    name_contains: Some("tea".into()),
                    ..BankListFilter::default()
                }
            )
            .await
            .unwrap()
            .items
            .len(),
        1
    );
    clean(&store, &schema).await;
}

async fn exercise_commit_outcomes(store: &PgStore, schema: &Schema<'_>) {
    let rename = async |name: &str, outcome: Option<Result<(), Error>>| {
        hs_store::bank_commit!(store, schema, "one", async |tx| {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "UPDATE {} SET name=$1 WHERE bank_id='one'",
                schema.qualify("banks")
            )))
            .bind(name)
            .execute(&mut **tx)
            .await
            .unwrap();
            if let Some(outcome) = outcome {
                return outcome;
            }
            std::future::pending().await
        })
        .await
    };
    let name = async || {
        let bank = store.get_bank(schema, "one").await.unwrap().unwrap();
        bank.name.unwrap()
    };
    // An early return commits; an error or a dropped future rolls back.
    rename("early", Some(Ok(()))).await.unwrap();
    assert_eq!(name().await, "early");
    assert!(matches!(
        rename("failed", Some(Err(Error::Replan))).await,
        Err(Error::Replan)
    ));
    assert_eq!(name().await, "early");
    tokio::time::timeout(Duration::from_millis(200), rename("dropped", None))
        .await
        .unwrap_err();
    assert_eq!(name().await, "early");
}

async fn exercise_commit_locks(store: &PgStore, schema: &Schema<'_>, mut doc: Document) {
    let taking_lock = Notify::new();
    let other_committed = Notify::new();
    doc.content_hash = Some("committed".into());
    let first = hs_store::bank_commit!(store, schema, "one", async |tx| {
        taking_lock.notify_waiters();
        other_committed.notified().await;
        PgStore::upsert_document_in(tx, schema, &doc).await
    });
    let same_bank_wait = taking_lock.notified();
    let other_bank_wait = taking_lock.notified();
    tokio::pin!(same_bank_wait, other_bank_wait);
    same_bank_wait.as_mut().enable();
    other_bank_wait.as_mut().enable();
    let second = async {
        same_bank_wait.await;
        hs_store::bank_commit!(store, schema, "one", async |tx| {
            let hash: String = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT content_hash FROM {} WHERE bank_id='one' AND id='doc'",
                schema.qualify("documents")
            )))
            .fetch_one(&mut **tx)
            .await
            .unwrap();
            assert_eq!(hash, "committed");
            Ok(())
        })
        .await
        .unwrap();
    };
    let different = async {
        other_bank_wait.await;
        hs_store::bank_commit!(store, schema, "two", async |_| Ok(()))
            .await
            .unwrap();
        other_committed.notify_one();
    };
    let (result, (), ()) = Box::pin(tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(first, second, different)
    }))
    .await
    .unwrap();
    assert_eq!(result.unwrap().content_hash.as_deref(), Some("committed"));
}

fn fact(text: &str, kind: FactType) -> NewUnit {
    let mut fact = NewUnit::new(text.into(), kind);
    fact.embedding = Some(Vector::from(vec![1.0, 0.25, 0.0]));
    fact.tags.push("tea".into());
    fact.event_date = Some(utc_now());
    fact.occurred_start = fact.event_date;
    fact
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn rejected_fact_batches_leave_the_bank_transaction_clean() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "target").await;
    bank(&store, &schema, "other").await;
    let other_entity = hs_store::bank_commit!(store, &schema, "other", async |tx| {
        store
            .insert_entities(
                tx,
                &schema,
                "other",
                &[NewEntity {
                    canonical_name: "Other bank entity".into(),
                    metadata: JsonObject::new(),
                    label: false,
                }],
            )
            .await
    })
    .await
    .unwrap()[0];
    let orphan_document = NewUnit {
        document_id: Some("absent".into()),
        ..fact("Invalid document", FactType::World)
    };
    let orphan_chunk = NewUnit {
        chunk_id: Some("absent".into()),
        ..fact("Invalid chunk", FactType::World)
    };
    let foreign_entity = NewUnit {
        entity_ids: vec![other_entity],
        ..fact("Invalid entity", FactType::World)
    };
    let id = hs_store::bank_commit!(store, &schema, "target", async |tx| {
        let fact_row = fact("Misaligned entity list", FactType::World);
        let rows = [FactWrite::from(&fact_row)];
        let batch = FactBatch::new(&rows);
        assert!(matches!(
            store
                .insert_prepared_fact_batch(tx, &schema, "target", &batch, &[])
                .await,
            Err(Error::BadRequest(_))
        ));
        for bad in [orphan_document, orphan_chunk, foreign_entity] {
            let failure = store
                .insert_facts_batch(
                    tx,
                    &schema,
                    "target",
                    &[fact("Should roll back with batch", FactType::World), bad],
                )
                .await;
            assert!(matches!(failure, Err(Error::BadRequest(_))), "{failure:?}");
        }
        let kept = store
            .insert_facts_batch(
                tx,
                &schema,
                "target",
                &[fact("Good batch", FactType::World)],
            )
            .await?;
        Ok(kept[0])
    })
    .await
    .unwrap();
    let units = store
        .list_units(&schema, "target", &UnitListQuery::default())
        .await
        .unwrap();
    assert_eq!(
        units.items.iter().map(|unit| unit.id).collect::<Vec<_>>(),
        [id]
    );
    assert_eq!(
        store
            .list_operations(&schema, "target", None, Page::default())
            .await
            .unwrap()
            .items,
        []
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One lifecycle verifies creation, deduplication and reclamation of the same indexes.
async fn vector_index_eligibility_combines_fact_types_and_deduplicates_work() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "vectors";
    let bank = bank(&store, &schema, bank_id).await;
    let kinds = [FactType::World, FactType::Experience, FactType::Observation];
    let batch: Vec<_> = kinds
        .into_iter()
        .flat_map(|kind| [fact("First", kind), fact("Second", kind)])
        .collect();
    hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
        store
            .insert_facts_batch(tx, &schema, bank_id, &batch)
            .await?;
        store
            .insert_facts_batch(tx, &schema, bank_id, &[fact("Third", FactType::World)])
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    // Remove the scheduled job without building indexes, so the sweep must
    // rediscover only the eligible bank. A bank with one row stays unqueued.
    let small = "small-vectors";
    store
        .ensure_bank(&schema, small, &BankDefaults::default())
        .await
        .unwrap();
    hs_store::bank_commit!(store, &schema, small, async |tx| {
        store
            .insert_facts_batch(
                tx,
                &schema,
                small,
                &[fact("below threshold", FactType::World)],
            )
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DELETE FROM {} WHERE bank_id=$1 AND operation_type='vector_index_maintenance'",
        schema.qualify("async_operations")
    )))
    .bind(bank_id)
    .execute(store.pool())
    .await
    .unwrap();
    store.reconcile_vector_maintenance(&schema).await.unwrap();
    store.reconcile_vector_maintenance(&schema).await.unwrap();
    assert_eq!(
        store
            .list_operations(&schema, small, None, Page::default())
            .await
            .unwrap()
            .items
            .len(),
        0
    );
    let jobs = store
        .list_operations(&schema, bank_id, None, Page::default())
        .await
        .unwrap()
        .items;
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].operation_type, "vector_index_maintenance");
    assert_eq!(
        jobs[0].serialization_key.as_deref(),
        Some("vector_index_maintenance")
    );
    assert_eq!(
        store
            .maintain_vector_indexes(&schema, bank_id)
            .await
            .unwrap(),
        3
    );
    for kind in kinds {
        let index = schema.qualify(&bank_index_name(kind, bank.internal_id));
        assert!(index_exists(&store, &index).await);
    }
    assert_eq!(
        store
            .maintain_vector_indexes(&schema, bank_id)
            .await
            .unwrap(),
        0
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DELETE FROM {} WHERE bank_id=$1 AND operation_type='vector_index_maintenance'",
        schema.qualify("async_operations")
    )))
    .bind(bank_id)
    .execute(store.pool())
    .await
    .unwrap();
    assert_eq!(
        store
            .clear_bank_memories(&schema, bank_id, Some(FactType::World), false)
            .await
            .unwrap()
            .0,
        3
    );
    let jobs = store
        .list_operations(&schema, bank_id, None, Page::default())
        .await
        .unwrap()
        .items;
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].operation_type, "vector_index_maintenance");
    assert_eq!(
        store
            .maintain_vector_indexes(&schema, bank_id)
            .await
            .unwrap(),
        0
    );
    assert!(
        !index_exists(
            &store,
            &schema.qualify(&bank_index_name(FactType::World, bank.internal_id))
        )
        .await
    );
    assert!(
        index_exists(
            &store,
            &schema.qualify(&bank_index_name(FactType::Experience, bank.internal_id))
        )
        .await
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn typed_clear_reconsolidates_surviving_sources() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "typed-clear").await;
    let (survivor, observation) =
        hs_store::bank_commit!(store, &schema, "typed-clear", async |tx| {
            let sources = store
                .insert_facts_batch(
                    tx,
                    &schema,
                    "typed-clear",
                    &[
                        fact("world", FactType::World),
                        fact("experience", FactType::Experience),
                    ],
                )
                .await?;
            let mut derived = fact("derived", FactType::Observation);
            derived.source_memory_ids.clone_from(&sources);
            let observation = store
                .insert_observation(tx, &schema, "typed-clear", &derived)
                .await?;
            store
                .mark_consolidated(tx, &schema, "typed-clear", &sources)
                .await?;
            Ok((sources[1], observation))
        })
        .await
        .unwrap();
    assert_eq!(
        store
            .clear_bank_memories(&schema, "typed-clear", Some(FactType::World), true)
            .await
            .unwrap()
            .0,
        1
    );
    let table = schema.qualify("memory_units");
    let pending: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT consolidated_at IS NULL FROM {table} WHERE id=$1"
    )))
    .bind(survivor)
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert!(pending);
    let exists: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT EXISTS(SELECT 1 FROM {table} WHERE id=$1)"
    )))
    .bind(observation)
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert!(!exists);
    let jobs = store
        .list_operations(&schema, "typed-clear", None, Page::default())
        .await
        .unwrap()
        .items;
    assert_eq!(
        jobs.iter()
            .filter(|job| job.operation_type == "consolidation")
            .count(),
        1
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn cloud_retirement_survives_bank_deletion_and_rechecks_recreated_references() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        file_storage_type: "s3".into(),
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_cleanup_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    let bank_id = "cleanup";
    bank(&store, &schema, bank_id).await;
    let key = format!(
        "{}documents/source",
        hs_store::file_key_prefix(&schema, bank_id)
    );
    let docs = schema.qualify("documents");
    let insert = format!("INSERT INTO {docs}(bank_id,id,file_storage_key) VALUES($1,'doc',$2)");
    sqlx::query(sqlx::AssertSqlSafe(insert.clone()))
        .bind(bank_id)
        .bind(&key)
        .execute(store.pool())
        .await
        .unwrap();
    store.delete_bank(&schema, bank_id).await.unwrap();
    assert_eq!(
        store.due_cloud_cleanup(&schema).await.unwrap(),
        vec![(bank_id.to_owned(), vec![key.clone()])]
    );
    let keys = vec![key.clone()];
    let failed = store
        .process_cloud_cleanup(&schema, bank_id, &keys, async |safe: Vec<String>| {
            assert_eq!(safe, keys);
            Err(Error::Upstream("cloud outage".into()))
        })
        .await;
    assert!(failed.is_err());
    assert_eq!(
        store.due_cloud_cleanup(&schema).await.unwrap(),
        [] as [(String, Vec<String>); 0]
    );
    bank(&store, &schema, bank_id).await;
    sqlx::query(sqlx::AssertSqlSafe(insert.clone()))
        .bind(bank_id)
        .bind(&key)
        .execute(store.pool())
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET next_attempt_at=clock_timestamp()",
        schema.qualify("cloud_file_cleanup")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    store
        .process_cloud_cleanup(&schema, bank_id, &keys, async |safe: Vec<String>| {
            assert_eq!(safe, [] as [String; 0]);
            Ok(())
        })
        .await
        .unwrap();
    assert_eq!(
        store.due_cloud_cleanup(&schema).await.unwrap(),
        [] as [(String, Vec<String>); 0]
    );
    store.delete_bank(&schema, bank_id).await.unwrap();
    store
        .process_cloud_cleanup(&schema, bank_id, &keys, async |safe: Vec<String>| {
            assert_eq!(safe, keys);
            Ok(())
        })
        .await
        .unwrap();
    assert_eq!(
        store.due_cloud_cleanup(&schema).await.unwrap(),
        [] as [(String, Vec<String>); 0]
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn documents_entities_memories_and_vector_threshold() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "a'quoted bank";
    let bank = bank(&store, &schema, bank_id).await;
    let first = seed_document_entities(&store, &schema, bank_id).await;
    let index = schema.qualify(&bank_index_name(FactType::World, bank.internal_id));
    let second = exercise_vector_threshold(&store, &schema, bank_id, &index, first).await;
    exercise_recall(&store, &schema, bank_id, first, second).await;
    let edit = UnitEdit {
        text: "Ginger was served".into(),
        context: None,
        text_signals: None,
        embedding: Some(Vector::from(vec![1.0, 0.25, 0.0])),
        tags: vec!["tea".into()],
        reason: Some("curation".into()),
    };
    assert_eq!(
        store
            .update_unit(&schema, bank_id, first, &edit)
            .await
            .unwrap()
            .text,
        edit.text
    );
    assert_eq!(
        store
            .list_documents(
                &schema,
                bank_id,
                &DocumentListFilter::default(),
                Page::default()
            )
            .await
            .unwrap()
            .items
            .len(),
        1
    );
    assert_eq!(
        store
            .delete_document(
                &schema,
                bank_id,
                "doc",
                &hs_core::RequestContext::default(),
                true
            )
            .await
            .unwrap(),
        Some(vec![first])
    );
    store.delete_bank(&schema, bank_id).await.unwrap();
    assert!(!index_exists(&store, &index).await);
    clean(&store, &schema).await;
}

async fn seed_document_entities(store: &PgStore, schema: &Schema<'_>, bank_id: &str) -> Uuid {
    let document = document(bank_id, "doc");
    let chunk = chunk(bank_id, "doc");
    store.upsert_document(schema, &document).await.unwrap();
    store
        .replace_chunks(schema, bank_id, "doc", std::slice::from_ref(&chunk))
        .await
        .unwrap();
    assert_eq!(
        store
            .get_chunks_for_document(schema, bank_id, "doc")
            .await
            .unwrap()[0]
            .content_hash,
        chunk.content_hash
    );
    let (first, entity) = hs_store::bank_commit!(store, schema, bank_id, async |tx| {
        let entities = store
            .insert_entities(
                tx,
                schema,
                bank_id,
                &[
                    NewEntity {
                        canonical_name: "Ginger".into(),
                        metadata: JsonObject::new(),
                        label: false,
                    },
                    NewEntity {
                        canonical_name: "Tea".into(),
                        metadata: JsonObject::new(),
                        label: false,
                    },
                ],
            )
            .await?;
        store
            .bump_entity_stats(tx, schema, bank_id, &[entities[0], entities[0]])
            .await?;
        store
            .upsert_cooccurrences(
                tx,
                schema,
                bank_id,
                &[(entities[0], entities[1]), (entities[1], entities[0])],
            )
            .await?;
        let mut first = fact("Ginger tea tastes good", FactType::World);
        first.document_id = Some(document.id.clone());
        first.chunk_id = Some(chunk.chunk_id.clone());
        first.entity_ids.push(entities[0]);
        let rows = store
            .insert_facts_batch(tx, schema, bank_id, &[first])
            .await?;
        Ok((rows[0], entities[0]))
    })
    .await
    .unwrap();
    assert_eq!(
        store
            .find_entity_candidates(schema, bank_id, &["ginger".into()], 0.3)
            .await
            .unwrap()[0]
            .entity
            .id,
        entity
    );
    assert_eq!(
        store
            .entity_graph(schema, bank_id, entity)
            .await
            .unwrap()
            .unwrap()
            .edges[0]
            .cooccurrence_count,
        2
    );
    first
}

async fn exercise_vector_threshold(
    store: &PgStore,
    schema: &Schema<'_>,
    bank_id: &str,
    index: &str,
    first: Uuid,
) -> Uuid {
    assert!(!index_exists(store, index).await);
    assert_eq!(
        store
            .list_operations(schema, bank_id, None, Page::default())
            .await
            .unwrap()
            .items,
        []
    );
    assert_eq!(
        store
            .semantic_bm25_capped(
                schema,
                bank_id,
                &CombinedRecall {
                    embedding: Some(&[1.0, 0.25, 0.0]),
                    text: None,
                    fact_types: &[FactType::World],
                    filter: &RecallFilter::default(),
                    limit_per_type: 5,
                    min_semantic: 0.2,
                    min_keyword: 0.0,
                },
                0,
                0,
            )
            .await
            .unwrap()[0]
            .id,
        first
    );
    let second = hs_store::bank_commit!(store, schema, bank_id, async |tx| {
        let ids = store
            .insert_facts_batch(
                tx,
                schema,
                bank_id,
                &[fact("Tea is served later", FactType::World)],
            )
            .await?;
        store
            .insert_links(
                tx,
                schema,
                &[NewLink {
                    from_unit_id: first,
                    to_unit_id: ids[0],
                    link_type: LinkType::Causes,
                    entity_id: None,
                    weight: 0.8,
                }],
            )
            .await?;
        Ok(ids[0])
    })
    .await
    .unwrap();
    assert_eq!(
        store
            .list_operations(schema, bank_id, None, Page::default())
            .await
            .unwrap()
            .items[0]
            .operation_type,
        "vector_index_maintenance"
    );
    assert_eq!(
        store
            .maintain_vector_indexes(schema, bank_id)
            .await
            .unwrap(),
        1
    );
    assert!(index_exists(store, index).await);
    second
}

async fn index_exists(store: &PgStore, index: &str) -> bool {
    sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
        .bind(index)
        .fetch_one(store.pool())
        .await
        .unwrap()
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn wide_vectors_keep_exact_recall() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    let bank_id = "wide";
    let model_index = s.qualify("idx_mental_models_embedding");
    store.ensure_embedding_dimension(&s, 3072).await.unwrap();
    assert!(!index_exists(&store, &model_index).await);
    store.ensure_embedding_dimension(&s, 384).await.unwrap();
    assert!(index_exists(&store, &model_index).await);
    store.ensure_embedding_dimension(&s, 3072).await.unwrap();
    let bank = bank(&store, &s, bank_id).await;
    let mut embedding = vec![0.0; 3072];
    embedding[0] = 1.0;
    let mut first = fact("First", FactType::World);
    first.embedding = Some(Vector::from(embedding.clone()));
    let mut second = fact("Second", FactType::World);
    embedding[1] = 0.5;
    second.embedding = Some(Vector::from(embedding.clone()));
    let ids = hs_store::bank_commit!(store, &s, bank_id, async |tx| {
        store
            .insert_facts_batch(tx, &s, bank_id, &[first, second])
            .await
    })
    .await
    .unwrap();
    assert_eq!(
        store
            .list_operations(&s, bank_id, None, Page::default())
            .await
            .unwrap()
            .items,
        []
    );
    assert_eq!(store.maintain_vector_indexes(&s, bank_id).await.unwrap(), 0);
    assert!(
        !index_exists(
            &store,
            &s.qualify(&bank_index_name(FactType::World, bank.internal_id))
        )
        .await
    );
    assert_eq!(
        store
            .semantic_bm25_capped(
                &s,
                bank_id,
                &CombinedRecall {
                    embedding: Some(&embedding),
                    text: None,
                    fact_types: &[FactType::World],
                    filter: &RecallFilter::default(),
                    limit_per_type: 1,
                    min_semantic: 0.1,
                    min_keyword: 0.0,
                },
                0,
                0,
            )
            .await
            .unwrap()[0]
            .id,
        ids[1],
    );
    clean(&store, &s).await;
}

#[allow(clippy::too_many_lines)] // One seeded fixture exercises every recall arm.
async fn exercise_recall(store: &PgStore, s: &Schema<'_>, bank: &str, first: Uuid, second: Uuid) {
    let filter = RecallFilter::default();
    let query = CombinedRecall {
        embedding: Some(&[1.0, 0.25, 0.0]),
        text: Some("Ginger!!"),
        fact_types: &[FactType::World],
        filter: &filter,
        limit_per_type: 10,
        min_semantic: 0.0,
        min_keyword: 0.0,
    };
    let recall = store
        .semantic_bm25_capped(s, bank, &query, 0, 0)
        .await
        .unwrap();
    assert!(
        recall
            .iter()
            .any(|result| result.id == first && result.source == RecallSource::Keyword)
    );
    assert!(
        recall
            .iter()
            .any(|result| result.id == second && result.source == RecallSource::Semantic)
    );
    let keywords = store
        .semantic_bm25_capped(
            s,
            bank,
            &CombinedRecall {
                embedding: None,
                ..query
            },
            0,
            0,
        )
        .await
        .unwrap();
    assert!(
        keywords.iter().eq(recall
            .iter()
            .filter(|hit| hit.source == RecallSource::Keyword))
    );
    let semantic = store
        .semantic_bm25_capped(
            s,
            bank,
            &CombinedRecall {
                text: None,
                ..query
            },
            0,
            0,
        )
        .await
        .unwrap();
    assert!(
        semantic.iter().eq(recall
            .iter()
            .filter(|hit| hit.source == RecallSource::Semantic))
    );
    let graph = store
        .link_expansion(
            s,
            bank,
            &LinkExpansion {
                seeds: &[first],
                fact_type: FactType::World,
                limit: 5,
                per_entity_limit: 5,
                filter: &filter,
            },
            std::time::Duration::from_secs(10),
        )
        .await
        .unwrap();
    assert_eq!(graph[0].id, second);
    assert_eq!(graph[0].score, 0.8);
    let at = utc_now();
    let span = jiff::SignedDuration::from_secs(60);
    assert_eq!(
        store
            .temporal_candidates(
                s,
                bank,
                &TemporalRecall {
                    start: at.checked_sub(span).unwrap(),
                    end: at.checked_add(span).unwrap(),
                    embedding: &[1.0, 0.25, 0.0],
                    min_similarity: 0.0,
                    fact_type: FactType::World,
                    limit: 5,
                    filter: &filter,
                }
            )
            .await
            .unwrap()
            .len(),
        2
    );
    exercise_hydration(store, s, bank, first, second).await;
}

async fn exercise_hydration(
    store: &PgStore,
    s: &Schema<'_>,
    bank: &str,
    first: Uuid,
    second: Uuid,
) {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {} (bank_id, attachment_hash, short_id, media_type, byte_size, storage_key, document_id)
         VALUES ($1,'example-hash','example','image/png',24,'example.png','doc')",
        s.qualify("attachments")
    ))).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET attachment_ids=ARRAY['example'] WHERE id=$1",
        s.qualify("memory_units")
    )))
    .bind(first)
    .execute(store.pool())
    .await
    .unwrap();
    let hydrated = store
        .hydrate_results(
            s,
            bank,
            &[second, first],
            &HydrateOptions {
                entities: true,
                chunks: Some(TagFilter::default()),
                attachments: true,
                ..HydrateOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(hydrated[0].unit.id, second);
    assert!(hydrated[0].chunk.is_none());
    assert_eq!(hydrated[1].entities[0].canonical_name, "Ginger");
    assert_eq!(hydrated[1].chunk.as_ref().unwrap().chunk_index, 0);
    assert_eq!(hydrated[1].attachments[0].storage_key, "example.png");
    assert!(hydrated[1].unit.embedding.is_none());
    assert!(hydrated[1].unit.search_vector.is_none());
    let stored = store.get_units(s, bank, &[first]).await.unwrap();
    assert!(stored[0].embedding.is_some());
    assert!(stored[0].search_vector.is_some());
    let plain = store
        .hydrate_results(s, bank, &[first], &HydrateOptions::default())
        .await
        .unwrap();
    assert_eq!(plain[0].unit, hydrated[1].unit);
    assert_eq!(&plain[0].entities, &[]);
    assert_eq!(&plain[0].attachments, &[]);
    assert!(plain[0].chunk.is_none());
    // Multiple facts sharing a chunk only produce one chunk payload. A chunk-only
    // fact does not inherit the result-only entity and attachment relations.
    let chunk_id = hydrated[1].unit.chunk_id.as_ref().unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET chunk_id=$1,document_id='doc',attachment_ids=ARRAY['example'] WHERE id=$2",
        s.qualify("memory_units")
    )))
    .bind(chunk_id)
    .bind(second)
    .execute(store.pool())
    .await
    .unwrap();
    assert_hydration_roles(store, s, bank, first, second).await;
    // The enclosing document-deletion test expects the second fact to be unlinked.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET chunk_id=NULL,document_id=NULL,attachment_ids=$1 WHERE id=$2",
        s.qualify("memory_units")
    )))
    .bind(&hydrated[0].unit.attachment_ids)
    .bind(second)
    .execute(store.pool())
    .await
    .unwrap();
}

async fn assert_hydration_roles(
    store: &PgStore,
    s: &Schema<'_>,
    bank: &str,
    first: Uuid,
    second: Uuid,
) {
    let mut chunks = Vec::new();
    let roles = store
        .hydrate_response(
            s,
            bank,
            ResponseHydration {
                targets: &[
                    HydrationTarget {
                        id: first,
                        result: false,
                        chunk: true,
                    },
                    HydrationTarget {
                        id: second,
                        result: true,
                        chunk: true,
                    },
                ],
                include: &HydrateOptions {
                    entities: true,
                    chunks: Some(TagFilter::default()),
                    source_facts: false,
                    attachments: true,
                },
                filter: &RecallFilter::default(),
                chunk_fetch: ChunkFetch::Inline,
                shared_relations: false,
                source_fetch: hs_store::recall::SourceFetch::All,
            },
            |chunk| {
                chunks.push(chunk);
                true
            },
        )
        .await
        .unwrap()
        .units;
    assert_eq!(chunks.len(), 1);
    assert_eq!(roles[&second].attachments.len(), 1);
    assert_eq!(roles[&first].attachments.len(), 0);
    assert!(roles[&first].entities.is_empty());
    assert!(roles[&first].fact.is_none());
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn temporal_recall_uses_first_present_date_and_includes_window_edges() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "dates";
    bank(&store, &schema, bank_id).await;
    let start = jiff::Timestamp::UNIX_EPOCH;
    let day = jiff::SignedDuration::from_hours(24);
    let end = start.checked_add(day).unwrap();
    let outside = end.checked_add(day).unwrap();
    let dates = [
        (Some(start), Some(outside), None),
        (Some(outside), Some(start), None),
        (None, Some(start), Some(outside)),
        (None, Some(outside), Some(start)),
        (None, None, Some(end)),
        (None, None, None),
    ];
    let batch: Vec<_> = dates
        .into_iter()
        .map(|(occurred_start, mentioned_at, occurred_end)| NewUnit {
            occurred_start,
            mentioned_at,
            occurred_end,
            ..fact("Temporal precedence", FactType::World)
        })
        .collect();
    let inserted = hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
        store.insert_facts_batch(tx, &schema, bank_id, &batch).await
    })
    .await
    .unwrap();
    let found = store
        .temporal_candidates(
            &schema,
            bank_id,
            &TemporalRecall {
                start,
                end,
                embedding: &[1.0, 0.25, 0.0],
                min_similarity: 0.0,
                fact_type: FactType::World,
                limit: 20,
                filter: &RecallFilter::default(),
            },
        )
        .await
        .unwrap();
    let mut expected = [inserted[0], inserted[2], inserted[4]];
    expected.sort_unstable();
    assert_eq!(found.iter().map(|hit| hit.id).collect::<Vec<_>>(), expected);
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn compound_tags_match_postgres_on_generated_inputs() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let modes = [
        TagsMatch::Any,
        TagsMatch::All,
        TagsMatch::AnyStrict,
        TagsMatch::AllStrict,
        TagsMatch::Exact,
    ];
    let mut state = 1_u64;
    for index in 0..128 {
        let row_tags: Vec<_> = (0..16)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 60 != 0)
                    .then(|| numbered_tags(usize::from((state >> 32).to_le_bytes()[0])))
            })
            .collect();
        let payload: Vec<_> = row_tags
            .iter()
            .enumerate()
            .map(|(id, tags)| json!({"id":id,"tags":tags}))
            .collect();
        let filter = TagFilter {
            tags: numbered_tags(index >> 3),
            mode: modes[index % modes.len()],
            groups: vec![TagGroup::Or {
                or: vec![
                    TagGroup::Not {
                        not: Box::new(leaf(numbered_tags(index + 1), TagsMatch::Exact)),
                    },
                    TagGroup::And {
                        and: vec![
                            leaf(numbered_tags(index >> 2), modes[(index + 1) % modes.len()]),
                            leaf(numbered_tags(index >> 4), modes[(index + 3) % modes.len()]),
                        ],
                    },
                ],
            }],
        };
        let mut query = QueryBuilder::new("SELECT t.id FROM jsonb_to_recordset(");
        query
            .push_bind(Json(payload))
            .push(") AS t(id int,tags varchar[]) WHERE true");
        filter.push_sql(&mut query, "t.tags").unwrap();
        query.push(" ORDER BY t.id");
        let actual: Vec<i32> = query
            .build_query_scalar()
            .fetch_all(store.pool())
            .await
            .unwrap();
        let expected: Vec<i32> = row_tags
            .iter()
            .enumerate()
            .filter(|(_, tags)| filter.matches(tags.as_deref()))
            .map(|(id, _)| i32::try_from(id).unwrap())
            .collect();
        assert_eq!(actual, expected, "{filter:?}");
    }
    clean(&store, &schema).await;
}

fn numbered_tags(bits: usize) -> Vec<String> {
    ["a", "b", "c", "d"]
        .into_iter()
        .enumerate()
        .filter(|(bit, _)| bits & (1 << bit) != 0)
        .map(|(_, tag)| tag.to_owned())
        .collect()
}

fn leaf(tags: Vec<String>, mode: TagsMatch) -> TagGroup {
    TagGroup::Leaf {
        tags,
        r#match: mode,
        resolve: TagResolution::Exact,
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn observations_pages_and_directives() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "writing";
    bank(&store, &schema, bank_id).await;
    let (source, observation) = hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
        let source = store
            .insert_facts_batch(
                tx,
                &schema,
                bank_id,
                &[fact("Uses blue ink", FactType::Experience)],
            )
            .await?[0];
        let mut observation = fact("Prefers blue ink", FactType::Observation);
        observation.source_memory_ids.push(source);
        let id = store
            .insert_observation(tx, &schema, bank_id, &observation)
            .await?;
        observation.text = "Prefers blue fountain pen ink".into();
        let updated = store
            .update_observation(tx, &schema, bank_id, id, &observation)
            .await?;
        assert_eq!(updated.proof_count, Some(1));
        store
            .mark_consolidated(tx, &schema, bank_id, &[source])
            .await?;
        Ok((source, id))
    })
    .await
    .unwrap();
    assert_eq!(
        store
            .unconsolidated_units(&schema, bank_id, &TagFilter::default(), 10)
            .await
            .unwrap(),
        []
    );
    store
        .reset_consolidation(&schema, bank_id, &[source])
        .await
        .unwrap();
    assert_eq!(
        store
            .unconsolidated_units(&schema, bank_id, &TagFilter::default(), 10)
            .await
            .unwrap()[0]
            .id,
        source
    );
    assert_eq!(
        store
            .observations_for_scope(&schema, bank_id, &["tea".into()], Page::default())
            .await
            .unwrap()
            .items[0]
            .id,
        observation
    );
    assert_eq!(
        store
            .observation_scopes(&schema, bank_id, Page::default())
            .await
            .unwrap()
            .items,
        vec![vec!["tea"]]
    );
    assert_eq!(
        store
            .hydrate_results(
                &schema,
                bank_id,
                &[observation],
                &HydrateOptions {
                    source_facts: true,
                    ..HydrateOptions::default()
                }
            )
            .await
            .unwrap()[0]
            .source_facts[0]
            .id,
        source
    );
    exercise_pages_and_directives(&store, &schema, bank_id).await;
    clean(&store, &schema).await;
}

fn mental_model(bank: &str) -> MentalModel {
    let now = utc_now();
    MentalModel {
        id: "model".into(),
        bank_id: bank.into(),
        name: "Inks".into(),
        source_query: "Favorite inks".into(),
        content: "Blue ink".into(),
        embedding: Some(vec![1.0, 0.25, 0.0]),
        tags: None,
        last_refreshed_at: now,
        created_at: now,
        search_vector: None,
        reflect_response: None,
        max_tokens: 2048,
        trigger: json!({"refresh_after_consolidation":false}),
        last_refreshed_source_query: None,
        structured_content: None,
        subtype: "structural".into(),
        description: String::new(),
        entity_id: None,
        observations: None,
        links: None,
        last_updated: None,
        last_memory_seen_at: None,
        last_refresh_failed_at: None,
        last_full_refreshed_at: None,
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn retracted_pages_defer_to_unrelated_pending_consolidation_only_when_enabled() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    for (bank_id, observations, pending) in [
        ("defer", true, true),
        ("disabled", false, true),
        ("quiet", true, false),
    ] {
        bank(&store, &schema, bank_id).await;
        store
            .set_config_overrides(
                &schema,
                bank_id,
                &JsonObject::from_iter([("enable_observations".into(), json!(observations))]),
            )
            .await
            .unwrap();
        let mut model = mental_model(bank_id);
        model.tags = Some(vec!["person:ananya".into()]);
        model.trigger = json!({"refresh_after_consolidation":true,"fact_types":["world"]});
        model.reflect_response = Some(
            json!({"based_on":{"world":[{"id":Uuid::new_v4(),"type":"world","text":"Retired phone number"}]}}),
        );
        store.upsert_mental_model(&schema, &model).await.unwrap();
        if pending {
            hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
                store
                    .insert_facts_batch(
                        tx,
                        &schema,
                        bank_id,
                        &[fact("Unrelated tea preference", FactType::World)],
                    )
                    .await?;
                Ok(())
            })
            .await
            .unwrap();
        }
        let queued = store
            .queue_retracted_mental_models(&schema, bank_id, None)
            .await
            .unwrap();
        assert_eq!(queued, usize::from(!(observations && pending)), "{bank_id}");
        if observations && pending {
            // Consolidation's unrelated tag scope still notices the retracted page.
            let count = hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "UPDATE {} SET consolidated_at=clock_timestamp() WHERE bank_id=$1",
                    schema.qualify("memory_units")
                )))
                .bind(bank_id)
                .execute(&mut **tx)
                .await
                .unwrap();
                store
                    .queue_consolidation_completion_in(
                        tx,
                        &schema,
                        bank_id,
                        &[],
                        &json!({}),
                        Uuid::new_v4(),
                    )
                    .await
            })
            .await
            .unwrap();
            assert_eq!(count, 1);
        }
        assert_eq!(
            store
                .queue_retracted_mental_models(&schema, bank_id, Some(observations))
                .await
                .unwrap(),
            0,
            "in-flight refresh deduplication"
        );
    }
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn cross_schema_maintenance() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    store.migrate(&Schema::public()).await.unwrap();
    let bank_id = "maintenance";
    bank(&store, &schema, bank_id).await;
    hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
        store
            .insert_facts_batch(
                tx,
                &schema,
                bank_id,
                &[fact("Schedule maintenance", FactType::World)],
            )
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    check_tenant_discovery(&store, &schema, &name, bank_id).await;
    let mut model = mental_model(bank_id);
    model.trigger = json!({"refresh_cron":"0 * * * *"});
    store.upsert_mental_model(&schema, &model).await.unwrap();
    let scheduled = store.mental_models_with_cron().await.unwrap();
    let entry = scheduled
        .iter()
        .find(|row| row.bank.schema_name == name)
        .unwrap();
    assert_eq!(entry.mental_model_id, model.id);
    assert_eq!(entry.refresh_cron.as_deref(), Some("0 * * * *"));
    assert!(entry.last_refreshed_at.is_some());
    assert!(
        store
            .banks_with_attachments_in_window(jiff::Timestamp::UNIX_EPOCH, utc_now())
            .await
            .unwrap()
            .iter()
            .all(|row| row.schema_name != name)
    );
    exercise_retention(&store, &schema, bank_id).await;
    clean(&store, &schema).await;
}

async fn check_tenant_discovery(store: &PgStore, schema: &Schema<'_>, name: &str, bank_id: &str) {
    let other_name = format!("{name}_other");
    let unrelated = Schema::new(&other_name).unwrap();
    store.migrate(&unrelated).await.unwrap();
    store
        .ensure_embedding_dimension(&unrelated, 3)
        .await
        .unwrap();
    bank(store, &unrelated, bank_id).await;
    hs_store::bank_commit!(store, &unrelated, bank_id, async |tx| {
        store
            .insert_facts_batch(
                tx,
                &unrelated,
                bank_id,
                &[fact("Other tenant", FactType::World)],
            )
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    let mut lock = store.pool().begin().await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "LOCK TABLE {} IN ACCESS EXCLUSIVE MODE",
        unrelated.qualify("memory_units")
    )))
    .execute(&mut *lock)
    .await
    .unwrap();
    let scoped = store.banks_needing_consolidation_in(schema).await.unwrap();
    assert_eq!(scoped.len(), 1);
    assert_eq!(
        (scoped[0].schema_name.as_str(), scoped[0].bank_id.as_str()),
        (name, bank_id)
    );
    let work = store.banks_needing_consolidation().await.unwrap();
    assert!(
        work.iter()
            .any(|row| row.schema_name == name && row.bank_id == bank_id)
    );
    assert!(!work.iter().any(|row| row.schema_name == other_name));
    lock.rollback().await.unwrap();
    let work = store.banks_needing_consolidation().await.unwrap();
    assert!(
        work.iter()
            .any(|row| row.schema_name == other_name && row.bank_id == bank_id)
    );
    let legacy: Vec<(String, String)> =
        sqlx::query_as("SELECT * FROM public.banks_needing_consolidation()")
            .fetch_all(store.pool())
            .await
            .unwrap();
    let sort_selected = |rows: Vec<(String, String)>| {
        let mut rows: Vec<_> = rows
            .into_iter()
            .filter(|(schema, _)| schema == name || schema == &other_name)
            .collect();
        rows.sort_unstable();
        rows
    };
    assert_eq!(
        sort_selected(
            work.into_iter()
                .map(|row| (row.schema_name, row.bank_id))
                .collect()
        ),
        sort_selected(legacy)
    );
    Box::pin(check_single_connection_discovery(
        name,
        &other_name,
        bank_id,
    ))
    .await;
    clean(store, &unrelated).await;
    assert!(
        store
            .banks_needing_consolidation_in(&unrelated)
            .await
            .unwrap()
            .is_empty()
    );
}

async fn check_single_connection_discovery(name: &str, other_name: &str, bank_id: &str) {
    let single_connection = PgStore::connect(&HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        db_pool_max_size: 1,
        ..Default::default()
    })
    .await
    .unwrap();
    let discovered = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        single_connection.banks_needing_consolidation(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        discovered
            .iter()
            .any(|row| row.schema_name == name && row.bank_id == bank_id)
    );
    assert!(
        discovered
            .iter()
            .any(|row| row.schema_name == other_name && row.bank_id == bank_id)
    );
}

async fn exercise_retention(store: &PgStore, s: &Schema<'_>, bank: &str) {
    let parent = Uuid::new_v4();
    let cancelled = Uuid::new_v4();
    let completed = Uuid::new_v4();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {} (operation_id, bank_id, operation_type, status, updated_at, result_metadata)
         VALUES ($1,$4,'retain','pending',now(),'{{}}'),
                ($2,$4,'retain','cancelled',now() - interval '3 days',jsonb_build_object('parent_operation_id',$1::uuid)),
                ($3,$4,'retain','completed',now() - interval '3 days',jsonb_build_object('parent_operation_id',$1::uuid))",
        s.qualify("async_operations")
    ))).bind(parent).bind(cancelled).bind(completed).bind(bank).execute(store.pool()).await.unwrap();
    // Repeating the schema bypasses the single-schema shortcut and runs the probe.
    let schemas = [s.as_str().to_owned(), s.as_str().to_owned()];
    let plan = store
        .scoped_retention_plan(
            &schemas,
            &[
                (RetentionTable::Operations, 1),
                (RetentionTable::AuditLog, 1),
                (RetentionTable::LlmRequests, 0),
            ],
        )
        .await
        .unwrap();
    assert!(
        plan[s.as_str()]
            .iter()
            .all(|(table, _)| *table == RetentionTable::Operations)
    );
    let cutoff = utc_now()
        .checked_sub(jiff::SignedDuration::from_hours(24))
        .unwrap();
    assert_eq!(
        store
            .delete_expired_rows(s, RetentionTable::Operations, cutoff, 5)
            .await
            .unwrap(),
        1
    );
    assert!(
        store
            .get_operation(s, bank, cancelled)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        store
            .get_operation(s, bank, completed)
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(
        store
            .get_operation(s, bank, parent)
            .await
            .unwrap()
            .unwrap()
            .status,
        OperationStatus::Cancelled,
    );
}

async fn exercise_pages_and_directives(store: &PgStore, s: &Schema<'_>, bank: &str) {
    let mut model = mental_model(bank);
    assert!(
        store
            .upsert_mental_model(s, &model)
            .await
            .unwrap()
            .search_vector
            .is_some()
    );
    model.content = "Blue fountain pen ink".into();
    store.upsert_mental_model(s, &model).await.unwrap();
    assert_eq!(
        store
            .get_mental_model(s, bank, "model")
            .await
            .unwrap()
            .unwrap()
            .content,
        model.content
    );
    let folder = KnowledgePage {
        id: "folder".into(),
        bank_id: bank.into(),
        parent_id: None,
        kind: KnowledgePageKind::Folder,
        name: "Notes".into(),
        mental_model_id: None,
        sort_order: 0,
        managed: false,
        created_at: utc_now(),
        updated_at: utc_now(),
    };
    store.upsert_page(s, &folder).await.unwrap();
    let page = KnowledgePage {
        id: "model-page".into(),
        kind: KnowledgePageKind::Page,
        mental_model_id: Some("model".into()),
        parent_id: Some("folder".into()),
        ..folder.clone()
    };
    store.upsert_page(s, &page).await.unwrap();
    assert!(
        store
            .page_tree(s, bank)
            .await
            .unwrap()
            .iter()
            .any(|row| row.node.id == "model-page"
                && row.node.parent_id.as_deref() == Some("folder"))
    );
    assert!(matches!(
        store
            .upsert_page(
                s,
                &KnowledgePage {
                    parent_id: Some("folder".into()),
                    ..folder
                }
            )
            .await,
        Err(Error::BadRequest(_))
    ));
    exercise_directives(store, s, bank).await;
    assert!(store.delete_mental_model(s, bank, "model").await.unwrap());
    assert!(
        store
            .get_page(s, bank, "model-page")
            .await
            .unwrap()
            .is_none()
    );
}

async fn exercise_directives(store: &PgStore, s: &Schema<'_>, bank: &str) {
    let now = utc_now();
    let directive = Directive {
        id: Uuid::new_v4(),
        bank_id: bank.into(),
        name: "Rule".into(),
        content: "Use log entries".into(),
        priority: 10,
        is_active: true,
        tags: Some(vec!["tea".into()]),
        created_at: now,
        updated_at: now,
    };
    store.upsert_directive(s, &directive).await.unwrap();
    assert_eq!(
        store
            .list_directives(
                s,
                bank,
                true,
                &TagFilter {
                    tags: vec!["tea".into()],
                    mode: TagsMatch::Exact,
                    groups: Vec::new()
                },
                Page::default(),
                false,
            )
            .await
            .unwrap()
            .items[0]
            .id,
        directive.id
    );
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn operation_claims_webhooks_and_observability() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "delivery";
    bank(&store, &schema, bank_id).await;
    let operation = NewOperation {
        id: Uuid::new_v4(),
        operation_type: "retain".into(),
        payload: json!({"type":"retain"}),
        serialization_key: Some("same".into()),
    };
    store
        .insert_operation(&schema, bank_id, &operation)
        .await
        .unwrap();
    let second = NewOperation {
        id: Uuid::new_v4(),
        ..operation.clone()
    };
    store
        .insert_operation(&schema, bank_id, &second)
        .await
        .unwrap();
    let types = ["retain".to_owned()];
    let (left, right) = tokio::join!(
        store.claim_batch(&schema, "worker-1", &types, 5),
        store.claim_batch(&schema, "worker-2", &types, 5)
    );
    let claims: Vec<_> = left.unwrap().into_iter().chain(right.unwrap()).collect();
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].operation_id, operation.id);
    assert!(
        !store
            .complete_operation(
                &schema,
                bank_id,
                operation.id,
                "wrong-worker",
                JsonObject::new()
            )
            .await
            .unwrap()
    );
    let worker = claims[0].worker_id.as_deref().unwrap();
    assert!(
        store
            .complete_operation(&schema, bank_id, operation.id, worker, JsonObject::new())
            .await
            .unwrap()
    );
    assert_eq!(
        store.claim_batch(&schema, worker, &types, 5).await.unwrap()[0].operation_id,
        second.id
    );
    assert!(
        store
            .cancel_operation(&schema, bank_id, second.id)
            .await
            .unwrap()
    );
    assert_eq!(
        store
            .get_operation(&schema, bank_id, second.id)
            .await
            .unwrap()
            .unwrap()
            .status,
        OperationStatus::Cancelled
    );
    assert!(matches!(
        store
            .consolidation_task_payload(&schema, bank_id, second.id)
            .await,
        Err(Error::BadRequest(_))
    ));
    assert!(matches!(
        store
            .consolidation_task_payload(&schema, bank_id, Uuid::new_v4())
            .await,
        Err(Error::Cancelled)
    ));
    let invalid: Uuid = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(bank_id,operation_type) VALUES($1,'consolidation') RETURNING operation_id",
        schema.qualify("async_operations")
    )))
    .bind(bank_id)
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert!(matches!(
        store
            .consolidation_task_payload(&schema, bank_id, invalid)
            .await,
        Err(Error::BadRequest(_))
    ));
    exercise_delivery(&store, &schema, bank_id).await;
    exercise_observability(&store, &schema, bank_id).await;
    clean(&store, &schema).await;
}

async fn exercise_delivery(store: &PgStore, schema: &Schema<'_>, bank_id: &str) {
    let now = utc_now();
    let hook = Webhook {
        id: Uuid::new_v4(),
        bank_id: Some(bank_id.into()),
        url: "https://example.invalid/hook".into(),
        secret: Some("secret-should-stay-in-subscription".into()),
        event_types: vec!["consolidation.completed".into()],
        enabled: true,
        created_at: now,
        updated_at: now,
        http_config: JsonObject::new(),
    };
    store.upsert_webhook(schema, &hook).await.unwrap();
    let delivery = store
        .enqueue_webhook_delivery(
            schema,
            bank_id,
            Some(bank_id),
            hook.id,
            "consolidation.completed",
            json!({"facts":2}),
        )
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET result_metadata=jsonb_build_object('last_response_body','upstream body','last_status_code',200) WHERE operation_id=$1",schema.qualify("async_operations"))))
        .bind(delivery.operation_id).execute(store.pool()).await.unwrap();
    let visible = store
        .get_operation_view(schema, bank_id, delivery.operation_id, true)
        .await
        .unwrap()
        .unwrap();
    let hidden = store
        .get_operation_view(schema, bank_id, delivery.operation_id, false)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        visible.result_metadata["last_response_body"],
        "upstream body"
    );
    assert!(!hidden.result_metadata.contains_key("last_response_body"));
    assert_eq!(
        visible.result_metadata["last_status_code"],
        hidden.result_metadata["last_status_code"]
    );
    let payload = delivery.task_payload.unwrap();
    assert_eq!(payload["webhook_id"], hook.id.to_string());
    assert!(
        !payload
            .to_string()
            .contains("secret-should-stay-in-subscription")
    );
}

async fn exercise_observability(store: &PgStore, s: &Schema<'_>, bank: &str) {
    let at = utc_now();
    let cutoff = at.checked_add(jiff::SignedDuration::from_secs(1)).unwrap();
    store
        .insert_audit(
            s,
            &AuditRecord {
                id: Uuid::new_v4(),
                action: "retain".into(),
                transport: "http".into(),
                bank_id: Some(bank.into()),
                started_at: at,
                ended_at: None,
                request: None,
                response: None,
                metadata: JsonObject::new(),
            },
        )
        .await
        .unwrap();
    store
        .insert_llm_requests(
            s,
            &[LlmRequest {
                id: Uuid::new_v4(),
                bank_id: Some(bank.into()),
                operation: Some("retain".into()),
                scope: None,
                trace_id: None,
                span_id: None,
                parent_span_id: None,
                provider: Some("mock".into()),
                model: Some("mock-model".into()),
                status: "success".into(),
                started_at: at,
                ended_at: None,
                duration_ms: None,
                input_tokens: Some(12),
                output_tokens: Some(7),
                cached_tokens: None,
                total_tokens: Some(19),
                thoughts_tokens: None,
                input: None,
                output: None,
                error: None,
                llm_info: JsonObject::new(),
                metadata: JsonObject::new(),
            }],
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .delete_expired_rows(s, RetentionTable::LlmRequests, cutoff, 5)
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        store
            .delete_expired_rows(s, RetentionTable::AuditLog, cutoff, 5)
            .await
            .unwrap(),
        1
    );
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn operations_enqueued_in_one_transaction_claim_in_submission_order() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "fifo-batch";
    bank(&store, &schema, bank_id).await;
    let operations: Vec<_> = [3, 2, 1]
        .into_iter()
        .map(|id| NewOperation {
            id: Uuid::from_u128(id),
            operation_type: "retain".into(),
            payload: json!({"type":"retain"}),
            serialization_key: Some("document".into()),
        })
        .collect();
    let expected: Vec<_> = operations.iter().map(|op| op.id).collect();
    let ids = hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
        PgStore::insert_operations_in(tx, &schema, bank_id, &operations).await
    })
    .await
    .unwrap();
    assert_eq!(ids, expected);
    for id in expected {
        let claims = store
            .claim_batch(&schema, "fifo-worker", &["retain".into()], 10)
            .await
            .unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].operation_id, id);
        assert!(
            store
                .complete_operation(&schema, bank_id, id, "fifo-worker", JsonObject::new())
                .await
                .unwrap()
        );
    }
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn typed_link_batches_validate_endpoints_and_keep_entity_ids() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "links").await;
    bank(&store, &schema, "other").await;
    let (ids, entity) = hs_store::bank_commit!(store, &schema, "links", async |tx| {
        let ids = store
            .insert_facts_batch(
                tx,
                &schema,
                "links",
                &[
                    fact("First", FactType::World),
                    fact("Second", FactType::World),
                ],
            )
            .await?;
        let entities = store
            .insert_entities(
                tx,
                &schema,
                "links",
                &[NewEntity {
                    canonical_name: "Ada".into(),
                    metadata: JsonObject::new(),
                    label: false,
                }],
            )
            .await?;
        Ok((ids, entities[0]))
    })
    .await
    .unwrap();
    let other = hs_store::bank_commit!(store, &schema, "other", async |tx| {
        store
            .insert_facts_batch(tx, &schema, "other", &[fact("Other", FactType::World)])
            .await
    })
    .await
    .unwrap();
    let kinds = [
        LinkType::Temporal,
        LinkType::Semantic,
        LinkType::Entity,
        LinkType::Causes,
        LinkType::CausedBy,
        LinkType::Enables,
        LinkType::Prevents,
    ];
    let links: Vec<_> = kinds
        .into_iter()
        .map(|kind| NewLink {
            from_unit_id: ids[0],
            to_unit_id: ids[1],
            link_type: kind,
            entity_id: (kind == LinkType::Entity).then_some(entity),
            weight: 0.8,
        })
        .collect();
    hs_store::bank_commit!(store, &schema, "links", async |tx| {
        store.insert_links(tx, &schema, &links).await?;
        store.insert_links(tx, &schema, &links).await?;
        let mut invalid = links[0].clone();
        invalid.to_unit_id = other[0];
        assert!(matches!(
            store.insert_links(tx, &schema, &[invalid]).await,
            Err(Error::BadRequest(_))
        ));
        let mut invalid = links[2].clone();
        invalid.entity_id = Some(Uuid::new_v4());
        assert!(matches!(
            store.insert_links(tx, &schema, &[invalid]).await,
            Err(Error::BadRequest(_))
        ));
        Ok(())
    })
    .await
    .unwrap();
    assert_link_rows(&store, &schema, &links).await;
    assert_compact_candidates(&store, &schema).await;
    clean(&store, &schema).await;
}

async fn assert_link_rows(store: &PgStore, schema: &Schema<'_>, links: &[NewLink]) {
    let persisted: Vec<(String, Option<Uuid>, f64)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT link_type,entity_id,weight FROM {} ORDER BY link_type",
        schema.qualify("memory_links"),
    )))
    .fetch_all(store.pool())
    .await
    .unwrap();
    let mut expected: Vec<_> = links
        .iter()
        .map(|link| {
            (
                serde_json::to_value(link.link_type)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_owned(),
                link.entity_id,
                link.weight,
            )
        })
        .collect();
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(persisted, expected);
}

async fn assert_compact_candidates(store: &PgStore, schema: &Schema<'_>) {
    let names = ["Ada".into()];
    let full = store
        .find_entity_candidates(schema, "links", &names, 0.3)
        .await
        .unwrap();
    let compact = store
        .find_retain_entity_candidates(schema, "links", &names, 0.3)
        .await
        .unwrap();
    assert_eq!(compact.len(), 1);
    assert_eq!(compact[0].id, full[0].entity.id);
    assert_eq!(compact[0].canonical_name, full[0].entity.canonical_name);
    assert_eq!(compact[0].last_seen, full[0].entity.last_seen);
    assert!((compact[0].similarity - full[0].similarity).abs() < f32::EPSILON);
    assert!(matches!(
        store
            .find_retain_entity_candidates(schema, "links", &names, -0.1)
            .await,
        Err(Error::BadRequest(_))
    ));
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn retain_entity_identity_rechecks_a_concurrent_insert_winner() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "identity").await;
    let table = schema.qualify("entities");
    let winner = Uuid::new_v4();
    let mut external = store.pool().begin().await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {table}(bank_id,id,canonical_name) VALUES('identity',$1,'Already')"
    )))
    .bind(winner)
    .execute(&mut *external)
    .await
    .unwrap();
    let names = ["Already", "ALREADY", "Fresh"];
    let resolve = hs_store::bank_commit!(store, &schema, "identity", async |tx| {
        PgStore::ensure_retain_entities_in(tx, &schema, "identity", &names, &[false, false, false])
            .await
    });
    let release = async {
        tokio::time::timeout(Duration::from_secs(5),async {
            loop {
                let blocked:bool=sqlx::query_scalar(
                    "SELECT EXISTS(SELECT 1 FROM pg_stat_activity WHERE wait_event_type='Lock' AND query LIKE $1 AND query LIKE '%WITH input AS MATERIALIZED%')"
                ).bind(format!("%{table}%")).fetch_one(store.pool()).await.unwrap();
                if blocked { break; }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }).await.unwrap();
        external.commit().await.unwrap();
    };
    let (resolved, ()) = tokio::join!(resolve, release);
    let (matches, created) = resolved.unwrap();
    assert_eq!(matches.len(), 3);
    assert_eq!(created.len(), 1);
    let matches: std::collections::HashMap<_, _> = matches.into_iter().collect();
    assert_eq!(matches["Already"], winner);
    assert_eq!(matches["ALREADY"], winner);
    assert_eq!(matches["Fresh"], created[0]);
    clean(&store, &schema).await;
}

// A small deterministic parity fixture in CI. Set HINDSIGHT_RECALL_BENCH_ROWS
// (e.g. 1200) and run in release mode for a larger local timing comparison.
#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn temporal_batch_and_capped_recall_match_individual_arms() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "batch-recall";
    let count = std::env::var("HINDSIGHT_RECALL_BENCH_ROWS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(64)
        .clamp(40, 4000);
    let kinds = [FactType::World, FactType::Experience, FactType::Observation];
    store
        .ensure_embedding_dimension(&schema, 384)
        .await
        .unwrap();
    bank(&store, &schema, bank_id).await;
    let groups = seed_recall_benchmark(&store, &schema, bank_id, count).await;
    store
        .maintain_vector_indexes(&schema, bank_id)
        .await
        .unwrap();
    let filter = RecallFilter::default();
    let mut embedding = vec![0.0; 384];
    embedding[0] = 1.0;
    let query = CombinedRecall {
        embedding: Some(&embedding),
        text: Some("compiler optimization"),
        fact_types: &kinds,
        filter: &filter,
        limit_per_type: 300,
        min_semantic: 0.3,
        min_keyword: 0.0,
    };
    let full = || async {
        store
            .semantic_bm25_capped(&schema, bank_id, &query, 0, 0)
            .await
            .unwrap()
    };
    let capped = || async {
        store
            .semantic_bm25_capped(&schema, bank_id, &query, 25, 20)
            .await
            .unwrap()
    };
    let full_rows = full().await;
    let capped_rows = capped().await;
    for kind in kinds {
        for arm in [RecallSource::Semantic, RecallSource::Keyword] {
            let expected: Vec<_> = full_rows
                .iter()
                .filter(|r| r.fact_type == kind && r.source == arm)
                .take(25)
                .collect();
            let actual: Vec<_> = capped_rows
                .iter()
                .filter(|r| r.fact_type == kind && r.source == arm)
                .collect();
            assert_eq!(actual, expected);
        }
    }
    assert!(capped_rows.len() < full_rows.len());
    let seed_head = store
        .semantic_bm25_capped(&schema, bank_id, &query, 3, 20)
        .await
        .unwrap();
    for kind in kinds {
        for (arm, limit) in [(RecallSource::Semantic, 20), (RecallSource::Keyword, 3)] {
            let expected: Vec<_> = full_rows
                .iter()
                .filter(|r| r.fact_type == kind && r.source == arm)
                .take(limit)
                .collect();
            let actual: Vec<_> = seed_head
                .iter()
                .filter(|r| r.fact_type == kind && r.source == arm)
                .collect();
            assert_eq!(actual, expected);
        }
    }

    compare_temporal_queries(&store, &schema, bank_id, &groups, &filter, &embedding).await;

    if count >= 1000 {
        let (before, after) = compare_queries(full, capped).await;
        println!(
            "dense/keyword uncapped vs early cap median: {before:.3} ms -> {after:.3} ms; rows {} -> {}",
            full_rows.len(),
            capped_rows.len()
        );
    }
    clean(&store, &schema).await;
}

async fn compare_temporal_queries(
    store: &PgStore,
    schema: &Schema<'_>,
    bank_id: &str,
    groups: &[(FactType, Vec<Uuid>)],
    filter: &RecallFilter,
    embedding: &[f32],
) {
    let kinds = [FactType::World, FactType::Experience, FactType::Observation];
    let now = utc_now();
    let span = jiff::SignedDuration::from_secs(3600);
    let temporal = TemporalQuery {
        start: now.checked_sub(span).unwrap(),
        end: now.checked_add(span).unwrap(),
        embedding,
        min_similarity: 0.1,
        limit: 60,
        filter,
    };
    let pools = store
        .temporal_pools(schema, bank_id, &temporal, &kinds)
        .await
        .unwrap();
    let mut reference_pools = Vec::new();
    let mut reference_neighbors = Vec::new();
    for (kind, seeds) in groups {
        reference_pools.extend(
            store
                .temporal_pools(schema, bank_id, &temporal, &[*kind])
                .await
                .unwrap(),
        );
        let typed_seeds: Vec<_> = seeds.iter().map(|&id| (id, *kind)).collect();
        reference_neighbors.extend(
            store
                .temporal_neighbor_batch(schema, bank_id, &temporal, &typed_seeds)
                .await
                .unwrap(),
        );
    }
    let seeds: Vec<_> = groups
        .iter()
        .flat_map(|(kind, ids)| ids.iter().map(move |id| (*id, *kind)))
        .collect();
    let neighbors = store
        .temporal_neighbor_batch(schema, bank_id, &temporal, &seeds)
        .await
        .unwrap();
    assert_eq!(temporal_signals(pools), temporal_signals(reference_pools));
    assert_eq!(
        temporal_signals(neighbors),
        temporal_signals(reference_neighbors)
    );
}

#[allow(clippy::cast_precision_loss)]
async fn seed_recall_benchmark(
    store: &PgStore,
    s: &Schema<'_>,
    bank: &str,
    count: usize,
) -> Vec<(FactType, Vec<Uuid>)> {
    let kinds = [FactType::World, FactType::Experience, FactType::Observation];
    hs_store::bank_commit!(store, s, bank, async |tx| {
        let mut groups = Vec::new();
        for fact_type in kinds {
            let facts: Vec<_> = (0..count)
                .map(|index| {
                    let mut row = fact(&format!("compiler optimization note {index}"), fact_type);
                    let mut vector = vec![0.0_f32; 384];
                    vector[0] = 1.0;
                    vector[1] = 0.05 + (index as f32 + 1.0) / (count as f32 + 1.0);
                    // Realistic vector width, varied similarity and no exact ties within each type.
                    for (i, value) in vector.iter_mut().enumerate().skip(2) {
                        *value = ((index.wrapping_mul(17 + i * 11) % 997) as f32 - 498.0) * 0.0001;
                    }
                    row.embedding = Some(Vector::from(vector));
                    row
                })
                .collect();
            let ids = store.insert_facts_batch(tx, s, bank, &facts).await?;
            let seeds = ids[..20].to_vec();
            let links: Vec<_> = seeds
                .iter()
                .enumerate()
                .flat_map(|(position, &seed)| {
                    let ids = &ids;
                    (20..count.min(220))
                        .filter(move |i| (i + position) % 3 == 0)
                        .map(move |i| NewLink {
                            from_unit_id: seed,
                            to_unit_id: ids[i],
                            link_type: if i % 2 == 0 {
                                LinkType::Semantic
                            } else {
                                LinkType::Causes
                            },
                            entity_id: None,
                            weight: 0.5 + (i % 99) as f64 / 200.0,
                        })
                })
                .collect();
            store.insert_links(tx, s, &links).await?;
            groups.push((fact_type, seeds));
        }
        Ok(groups)
    })
    .await
    .unwrap()
}

fn temporal_signals(
    mut rows: Vec<hs_store::recall::TemporalCandidate>,
) -> Vec<(Uuid, Option<Uuid>, f64, f64)> {
    rows.sort_by(|a, b| {
        a.candidate
            .id
            .cmp(&b.candidate.id)
            .then(a.parent.cmp(&b.parent))
            .then(a.weight.total_cmp(&b.weight))
    });
    rows.into_iter()
        .map(|row| {
            (
                row.candidate.id,
                row.parent,
                row.candidate.score,
                row.weight,
            )
        })
        .collect()
}

async fn compare_queries<A, B, FA, FB, T>(a: A, b: B) -> (f64, f64)
where
    A: Fn() -> FA,
    B: Fn() -> FB,
    FA: Future<Output = T>,
    FB: Future<Output = T>,
{
    let mut samples = [Vec::new(), Vec::new()];
    for i in 0..20 {
        for which in [i % 2, 1 - i % 2] {
            let start = std::time::Instant::now();
            if which == 0 {
                std::hint::black_box(a().await);
            } else {
                std::hint::black_box(b().await);
            }
            samples[which].push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    for sample in &mut samples {
        sample.sort_by(f64::total_cmp);
    }
    (samples[0][10], samples[1][10])
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn budgeted_chunk_hydration_matches_single_statement() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let count = std::env::var("HINDSIGHT_CHUNK_BENCH_ROWS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(96)
        .clamp(64, 2000);
    let repeats = std::env::var("HINDSIGHT_CHUNK_BENCH_REPEATS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(400)
        .clamp(1, 1000);
    let targets = seed_chunk_hydration(&store, &schema, count, repeats).await;
    let filter = RecallFilter {
        tags: TagFilter {
            tags: vec!["tea".into()],
            mode: TagsMatch::AnyStrict,
            ..Default::default()
        },
        ..Default::default()
    };
    let include = HydrateOptions {
        entities: true,
        chunks: Some(filter.tags.clone()),
        source_facts: true,
        attachments: true,
    };
    let run = |chunk_fetch, remaining| {
        collect_hydrated_chunks(
            &store,
            &schema,
            ResponseHydration {
                targets: &targets,
                include: &include,
                filter: &filter,
                chunk_fetch,
                shared_relations: false,
                source_fetch: hs_store::recall::SourceFetch::All,
            },
            remaining,
        )
    };
    let full = || run(ChunkFetch::Inline, Some(8192));
    let bounded = || run(ChunkFetch::Batched, Some(8192));
    let expected = full().await;
    assert_eq!(expected, bounded().await);
    assert_ne!(expected.0, []);
    assert!(expected.0.len() <= usize::try_from(count).unwrap());
    assert!(
        expected
            .0
            .iter()
            .all(|chunk| chunk.document_id == "visible")
    );
    let ids: Vec<_> = targets.iter().map(|target| target.id).collect();
    assert_chunk_hints(&store, &schema, &ids, count).await;
    if std::env::var_os("HINDSIGHT_CHUNK_BENCH_ROWS").is_none() {
        let all = run(ChunkFetch::Inline, None).await;
        assert_eq!(all.0.len(), usize::try_from(count - count / 7).unwrap());
        assert_eq!(all, run(ChunkFetch::Batched, None).await);
    } else {
        let (before, after) = compare_queries(full, bounded).await;
        println!(
            "chunk hydration ({count} unique chunks, repeat {repeats}, 8192 tokens): {before:.3} ms -> {after:.3} ms; retained {} chunks",
            expected.0.len()
        );
        let baseline = || async {
            store
                .recall_units(&schema, "chunks", &ids, false)
                .await
                .unwrap();
            full().await
        };
        let selected_path = || async {
            let hints = store
                .recall_units(&schema, "chunks", &ids, true)
                .await
                .unwrap();
            let size: i64 = hints
                .iter()
                .filter_map(|row| row.chunk_hint.as_ref().map(|(_, size)| i64::from(*size)))
                .sum();
            if size > 256 * 1024 {
                bounded().await
            } else {
                full().await
            }
        };
        let (before, after) = compare_queries(baseline, selected_path).await;
        println!("ranking projection + selected response path: {before:.3} ms -> {after:.3} ms");
    }
    clean(&store, &schema).await;
}

async fn collect_hydrated_chunks(
    store: &PgStore,
    schema: &Schema<'_>,
    request: ResponseHydration<'_>,
    mut remaining: Option<usize>,
) -> (Vec<hs_store::recall::HydratedChunk>, usize) {
    let targets = request.targets;
    let mut selected = Vec::new();
    let units = store
        .hydrate_response(schema, "chunks", request, |chunk| {
            if let Some(remaining) = &mut remaining {
                pack_benchmark_chunk(chunk, remaining, &mut selected)
            } else {
                selected.push(chunk);
                true
            }
        })
        .await
        .unwrap()
        .units;
    assert!(units[&targets[0].id].fact.is_some());
    assert!(units[&targets[1].id].fact.is_some());
    assert!(units[&targets[8].id].fact.is_none());
    (selected, units.len())
}

async fn assert_chunk_hints(store: &PgStore, schema: &Schema<'_>, ids: &[Uuid], count: i32) {
    let hints = store
        .recall_units(schema, "chunks", ids, true)
        .await
        .unwrap();
    assert_eq!(hints.len(), ids.len());
    assert_eq!(
        hints.iter().filter(|row| row.chunk_hint.is_some()).count(),
        usize::try_from(count).unwrap()
    );
}

fn pack_benchmark_chunk(
    mut chunk: hs_store::recall::HydratedChunk,
    remaining: &mut usize,
    selected: &mut Vec<hs_store::recall::HydratedChunk>,
) -> bool {
    let (prefix, count) =
        hs_core::tokens::Encoding::O200kBase.truncate_and_count(&chunk.chunk_text, *remaining);
    let len = prefix.len();
    let used = if len == chunk.chunk_text.len() {
        count
    } else {
        *remaining
    };
    chunk.chunk_text.truncate(len);
    selected.push(chunk);
    *remaining -= used;
    *remaining > 0
}

async fn seed_chunk_hydration(
    store: &PgStore,
    s: &Schema<'_>,
    count: i32,
    repeats: i32,
) -> Vec<HydrationTarget> {
    bank(store, s, "chunks").await;
    store
        .upsert_document(s, &document("chunks", "visible"))
        .await
        .unwrap();
    let mut hidden = document("chunks", "hidden");
    hidden.tags = vec!["hidden".into()];
    store.upsert_document(s, &hidden).await.unwrap();
    let chunks = s.qualify("chunks");
    let units = s.qualify("memory_units");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {chunks}(chunk_id,document_id,bank_id,chunk_index,chunk_text)
        SELECT 'c'||n,CASE WHEN mod(n,7)=0 THEN 'hidden' ELSE 'visible' END,'chunks',n,
            repeat('Local memory text for recall example '||n||'。 ',$2)
        FROM generate_series(1,$1) n"
    )))
    .bind(count)
    .bind(repeats)
    .execute(store.pool())
    .await
    .unwrap();
    let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH inserted AS (
        INSERT INTO {units}(id,bank_id,document_id,chunk_id,text,fact_type,tags,metadata)
        SELECT md5('chunkfact'||n)::uuid,'chunks',CASE WHEN mod(n,7)=0 THEN 'hidden' ELSE 'visible' END,
            'c'||n,'fact '||n,'world',ARRAY['tea'],jsonb_build_object('payload',repeat('x',2048))
        FROM generate_series(1,$1) n RETURNING id,text)
        SELECT id FROM inserted ORDER BY substring(text from 6)::int")))
        .bind(count).fetch_all(store.pool()).await.unwrap();
    let observation: Uuid = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {units}(bank_id,text,fact_type,tags,source_memory_ids)
        VALUES ('chunks','observation','observation',ARRAY['tea'],$1) RETURNING id"
    )))
    .bind(vec![ids[0], ids[6], ids[0], ids[1]])
    .fetch_one(store.pool())
    .await
    .unwrap();
    std::iter::once(HydrationTarget {
        id: observation,
        result: true,
        chunk: true,
    })
    .chain(
        ids.into_iter()
            .enumerate()
            .map(|(index, id)| HydrationTarget {
                id,
                result: index < 3,
                chunk: true,
            }),
    )
    .collect()
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn decision_vector_fetch_survivors_match_full_fetch() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bank(&store, &s, "vectors").await;
    store.ensure_embedding_dimension(&s, 384).await.unwrap();
    let count = std::env::var("HINDSIGHT_VECTOR_BENCH_ROWS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(300)
        .clamp(300, 6000);
    let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(bank_id,text,embedding) SELECT 'vectors','fact '||n,
        array_fill(0.01::real,ARRAY[384])::public.vector FROM generate_series(1,$1) n RETURNING id",
        s.qualify("memory_units")
    )))
    .bind(count)
    .fetch_all(store.pool())
    .await
    .unwrap();
    for count in [300, 1200, ids.len()]
        .into_iter()
        .filter(|&n| n <= ids.len())
        .collect::<std::collections::BTreeSet<_>>()
    {
        let candidates = &ids[..count];
        let survivors: Vec<_> = candidates.iter().step_by(10).copied().collect();
        let all = || async {
            store
                .recall_embeddings(&s, "vectors", candidates)
                .await
                .unwrap()
        };
        let selected = || async {
            store
                .recall_embeddings(&s, "vectors", &survivors)
                .await
                .unwrap()
        };
        let full = all().await;
        let pruned = selected().await;
        assert_eq!(full.len(), count);
        assert_eq!(pruned.len(), survivors.len());
        for (id, vector) in &pruned {
            assert_eq!(vector, &full[id]);
        }
        if std::env::var_os("HINDSIGHT_VECTOR_BENCH_ROWS").is_some() {
            let (before, after) = compare_queries(all, selected).await;
            let parallel = || async {
                let ((), vectors) =
                    tokio::join!(tokio::time::sleep(Duration::from_millis(25)), all());
                vectors
            };
            let after_rank = || async {
                tokio::time::sleep(Duration::from_millis(25)).await;
                selected().await
            };
            let (parallel, serial) = compare_queries(parallel, after_rank).await;
            println!(
                "decision vectors {count} -> {}: fetch {before:.3} ms -> {after:.3} ms; rank+fetch {parallel:.3} ms -> {serial:.3} ms",
                survivors.len()
            );
        }
    }
    clean(&store, &s).await;
}

async fn assert_invalid_observation_rewrites(
    store: &PgStore,
    tx: &mut hs_store::PgTx,
    schema: &Schema<'_>,
    id: Uuid,
    first: &NewUnit,
    second: &NewUnit,
) {
    use hs_store::ObservationRewrite;
    let missing = [
        ObservationRewrite { id, unit: second },
        ObservationRewrite {
            id: Uuid::new_v4(),
            unit: first,
        },
    ];
    assert!(matches!(
        store
            .update_observations_with_history(tx, schema, "bank", &missing, Some(1))
            .await,
        Err(Error::NotFound(_))
    ));
    let duplicate = [
        ObservationRewrite { id, unit: first },
        ObservationRewrite { id, unit: second },
    ];
    assert!(matches!(
        store
            .update_observations_with_history(tx, schema, "bank", &duplicate, Some(1))
            .await,
        Err(Error::BadRequest(_))
    ));
}

async fn assert_invalid_encoded_observation_writes(
    store: &PgStore,
    tx: &mut hs_store::PgTx,
    schema: &Schema<'_>,
    id: Uuid,
    replacement: &NewUnit,
) {
    use hs_store::{FactBatch, FactWrite, ObservationRewrite};
    let rewrites = [ObservationRewrite {
        id,
        unit: replacement,
    }];
    let rows = [FactWrite::from(replacement)];
    let facts = FactBatch::observations(&rows).unwrap();
    let generic = FactBatch::new(&rows);
    let entities = [rows[0].entity_ids];
    let source = fact("Not an observation", FactType::World);
    assert!(matches!(
        FactBatch::observations(&[FactWrite::from(&source)]),
        Err(Error::BadRequest(_))
    ));
    let encoded = store
        .encode_fact_batch("bank", &facts)
        .unwrap()
        .into_owned();
    assert!(matches!(
        store
            .insert_encoded_fact_batch(tx, schema, encoded, &[])
            .await,
        Err(Error::BadRequest(_))
    ));
    for (rewrite_bank, create_bank, batch, linked) in [
        ("other", "bank", &facts, entities.as_slice()),
        ("bank", "other", &facts, entities.as_slice()),
        ("bank", "bank", &generic, entities.as_slice()),
        ("bank", "bank", &facts, &[][..]),
    ] {
        let updates = store
            .encode_observation_rewrites(rewrite_bank, &rewrites, Some(1))
            .unwrap();
        let creates = store.encode_fact_batch(create_bank, batch).unwrap();
        assert!(matches!(
            store
                .commit_observation_writes(tx, schema, "bank", updates, creates, linked)
                .await,
            Err(Error::BadRequest(_))
        ));
    }
}

async fn observation_history_content(
    store: &PgStore,
    schema: &Schema<'_>,
    id: Uuid,
) -> Vec<serde_json::Value> {
    let table = schema.qualify("observation_history");
    sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT content FROM {table} WHERE observation_id=$1 ORDER BY id"
    )))
    .bind(id)
    .fetch_all(store.pool())
    .await
    .unwrap()
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn batched_observations_preserve_history_caps_and_reject_missing_targets_atomically() {
    use hs_store::ObservationRewrite;
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "bank").await;
    let (source_ids, obs_ids) = hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let sources = store
            .insert_facts_batch(
                tx,
                &schema,
                "bank",
                &[
                    fact("First", FactType::World),
                    fact("Second", FactType::World),
                ],
            )
            .await?;
        let mut first = fact("First observation", FactType::Observation);
        first.source_memory_ids = vec![sources[0], sources[0]];
        let mut second = fact("Second observation", FactType::Observation);
        second.source_memory_ids = vec![sources[1]];
        let ids = store
            .insert_observations(tx, &schema, "bank", &[first, second])
            .await?;
        Ok((sources, ids))
    })
    .await
    .unwrap();
    let original = store.get_units(&schema, "bank", &obs_ids).await.unwrap();
    assert!(original.iter().all(|row| row.proof_count == Some(1)));
    let mut first = fact("Updated first", FactType::Observation);
    first.source_memory_ids = source_ids.clone();
    let mut second = fact("Updated second", FactType::Observation);
    second.source_memory_ids = vec![source_ids[1], source_ids[0], source_ids[0]];
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let existing = [
            ObservationRewrite {
                id: obs_ids[0],
                unit: &first,
            },
            ObservationRewrite {
                id: obs_ids[1],
                unit: &second,
            },
        ];
        store
            .update_observations_with_history(tx, &schema, "bank", &existing, Some(1))
            .await?;
        assert_invalid_observation_rewrites(&store, tx, &schema, obs_ids[0], &first, &second).await;
        assert_invalid_encoded_observation_writes(&store, tx, &schema, obs_ids[0], &second).await;
        Ok(())
    })
    .await
    .unwrap();
    let updated = store.get_units(&schema, "bank", &obs_ids).await.unwrap();
    assert_eq!(updated[0].text, "Updated first");
    assert_eq!(updated[1].text, "Updated second");
    assert!(updated.iter().all(|row| row.proof_count == Some(2)));
    assert_eq!(updated[0].event_date, original[0].event_date);
    assert_eq!(
        updated[1].source_memory_ids.as_deref(),
        Some(&[source_ids[1], source_ids[0], source_ids[0]][..])
    );
    let content = observation_history_content(&store, &schema, obs_ids[0]).await;
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["previous_text"], "First observation");
    assert_eq!(content[0]["new_source_memory_ids"], json!([source_ids[1]]));
    first.text = "Final first".into();
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        let encoded = store.encode_observation_rewrites(
            "bank",
            &[ObservationRewrite {
                id: obs_ids[0],
                unit: &first,
            }],
            Some(1),
        )?;
        let empty = FactBatch::observations(&[])?;
        let creates = store.encode_fact_batch("bank", &empty)?;
        store
            .commit_observation_writes(tx, &schema, "bank", encoded, creates, &[])
            .await
    })
    .await
    .unwrap();
    let content = observation_history_content(&store, &schema, obs_ids[0]).await;
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["previous_text"], "Updated first");
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn consolidation_job_guard_preserves_bank_and_operation_errors() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "bank").await;
    let identity = store
        .get_bank_identity(&schema, "bank")
        .await
        .unwrap()
        .unwrap();
    let operation = hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        PgStore::enqueue_consolidation_in(
            tx,
            &schema,
            "bank",
            &hs_store::ConsolidationTask::default(),
        )
        .await
    })
    .await
    .unwrap();
    let mut tx = store.pool().begin().await.unwrap();
    PgStore::require_consolidation_job(&mut tx, &schema, "bank", identity, None)
        .await
        .unwrap();
    assert!(matches!(
        PgStore::require_consolidation_job(&mut tx, &schema, "bank", identity, Some(operation))
            .await,
        Err(Error::Cancelled)
    ));
    tx.rollback().await.unwrap();
    store
        .claim_batch(&schema, "worker", &["consolidation".into()], 1)
        .await
        .unwrap();
    let mut tx = store.pool().begin().await.unwrap();
    for (bank, identity) in [("bank", Uuid::new_v4()), ("missing", identity)] {
        assert!(matches!(
            PgStore::require_consolidation_job(&mut tx, &schema, bank, identity, Some(operation))
                .await,
            Err(Error::NotFound(_))
        ));
        assert!(matches!(
            PgStore::require_consolidation_job_with_tags(
                &mut tx,
                &schema,
                bank,
                identity,
                operation,
                &[]
            )
            .await,
            Err(Error::NotFound(_))
        ));
    }
    assert!(matches!(
        PgStore::require_consolidation_job(
            &mut tx,
            &schema,
            "bank",
            identity,
            Some(Uuid::new_v4())
        )
        .await,
        Err(Error::Cancelled)
    ));
    PgStore::require_consolidation_job(&mut tx, &schema, "bank", identity, Some(operation))
        .await
        .unwrap();
    let tags = ["scope".into()];
    let check_tags = async |tx: &mut hs_store::PgTx| {
        PgStore::require_consolidation_job_with_tags(
            tx, &schema, "bank", identity, operation, &tags,
        )
        .await
    };
    assert!(!check_tags(&mut tx).await.unwrap());
    PgStore::save_consolidation_refresh_tags(&mut tx, &schema, "bank", operation, &tags)
        .await
        .unwrap();
    assert!(check_tags(&mut tx).await.unwrap());
    tx.commit().await.unwrap();
    assert!(
        store
            .finish_operation(
                &schema,
                "bank",
                operation,
                "worker",
                &hs_store::OperationOutcome::Completed(serde_json::Map::new())
            )
            .await
            .unwrap()
    );
    let mut tx = store.pool().begin().await.unwrap();
    assert!(matches!(check_tags(&mut tx).await, Err(Error::Cancelled)));
    tx.rollback().await.unwrap();
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn consolidation_rewrites_require_a_live_locked_target_and_disjoint_deletes() {
    use hs_store::{ConsolidationCommit, ObservationRewrite};
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "bank").await;
    let first = fact("Prior observation", FactType::Observation);
    let id = hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        store.insert_observation(tx, &schema, "bank", &first).await
    })
    .await
    .unwrap();
    let snapshot: Vec<_> = store
        .consolidation_units(&schema, "bank", &[id])
        .await
        .unwrap()
        .into_iter()
        .map(Arc::new)
        .collect();
    let replacement = fact("Rewritten observation", FactType::Observation);
    let rewrites = [ObservationRewrite {
        id,
        unit: &replacement,
    }];
    let empty = FactBatch::observations(&[]).unwrap();
    let deleted = [id];
    let unknown = [Uuid::new_v4()];
    let commit = async |observations: &[Arc<hs_store::ConsolidationUnit>], removed: &[Uuid]| {
        hs_store::bank_commit!(store, &schema, "bank", async |tx| {
            let updates = store.encode_observation_rewrites("bank", &rewrites, Some(2))?;
            let creates = store.encode_fact_batch("bank", &empty)?;
            store
                .commit_consolidation_observation_writes(
                    tx,
                    &schema,
                    "bank",
                    updates,
                    creates,
                    ConsolidationCommit {
                        facts: &[],
                        observations,
                        deleted: removed,
                        capacity: None,
                        entities: &[],
                    },
                )
                .await
        })
        .await
    };
    for (observations, removed) in [
        (&[][..], &[][..]),
        (snapshot.as_slice(), deleted.as_slice()),
        (snapshot.as_slice(), unknown.as_slice()),
    ] {
        let result = commit(observations, removed).await;
        assert!(matches!(result, Err(Error::NotFound(_))));
        assert_eq!(
            store.get_units(&schema, "bank", &[id]).await.unwrap()[0].text,
            first.text
        );
        assert_eq!(
            observation_history_content(&store, &schema, id).await,
            [] as [serde_json::Value; 0]
        );
    }
    hs_store::bank_commit!(store, &schema, "bank", async |tx| {
        store
            .update_observation(tx, &schema, "bank", id, &replacement)
            .await?;
        Ok(())
    })
    .await
    .unwrap();
    let result = commit(&snapshot, &[]).await;
    assert!(matches!(result, Err(Error::Replan)));
    assert_eq!(
        store.get_units(&schema, "bank", &[id]).await.unwrap()[0].text,
        replacement.text
    );
    assert_eq!(
        observation_history_content(&store, &schema, id).await.len(),
        1
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn graph_maintenance_prunes_entity_only_queue_and_preserves_empty_result() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    let bank_id = "entity-only";
    bank(&store, &s, bank_id).await;
    let (id, entities) = hs_store::bank_commit!(store, &s, bank_id, async |tx| {
        let entities = store
            .insert_entities(
                tx,
                &s,
                bank_id,
                &[
                    NewEntity {
                        canonical_name: "First".into(),
                        metadata: JsonObject::new(),
                        label: false,
                    },
                    NewEntity {
                        canonical_name: "Second".into(),
                        metadata: JsonObject::new(),
                        label: false,
                    },
                    NewEntity {
                        canonical_name: "Survivor".into(),
                        metadata: JsonObject::new(),
                        label: false,
                    },
                ],
            )
            .await?;
        store
            .upsert_cooccurrences(tx, &s, bank_id, &[(entities[0], entities[1])])
            .await?;
        let mut unit = fact("Entity-only graph victim", FactType::World);
        unit.entity_ids = entities.clone();
        let mut survivor = fact("Unchanged entity mention", FactType::World);
        survivor.entity_ids = vec![entities[2]];
        let ids = store
            .insert_facts_batch(tx, &s, bank_id, &[unit, survivor])
            .await?;
        store
            .bump_entity_stats(
                tx,
                &s,
                bank_id,
                &[entities[0], entities[1], entities[2], entities[2]],
            )
            .await?;
        Ok((ids[0], entities))
    })
    .await
    .unwrap();
    store.delete_units(&s, bank_id, &[id]).await.unwrap();
    let repaired = store
        .graph_maintenance_batch(&s, bank_id, None, 0.5)
        .await
        .unwrap();
    assert_eq!(repaired.relink_units_processed, 0);
    assert_eq!(repaired.entities_examined, 3);
    assert_eq!(repaired.orphan_entities_pruned, 2);
    assert_eq!(repaired.stale_cooccurrences_pruned, 1);
    assert!(repaired.queues_drained);
    for entity in &entities[..2] {
        assert!(
            store
                .get_entity(&s, bank_id, *entity)
                .await
                .unwrap()
                .is_none()
        );
    }
    let survivor = store
        .get_entity(&s, bank_id, entities[2])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(survivor.mention_count, 1);
    let empty = store
        .graph_maintenance_batch(&s, bank_id, None, 0.5)
        .await
        .unwrap();
    assert_eq!(empty.entities_examined, 0);
    assert_eq!(empty.relink_units_processed, 0);
    assert!(empty.queues_drained);
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn prioritized_claim_preserves_legacy_consolidation_fifo() {
    use std::collections::BTreeMap;
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bank(&store, &s, "ordinary").await;
    bank(&store, &s, "priority").await;
    let ordinary = Uuid::new_v4();
    let legacy = Uuid::new_v4();
    let keyed = Uuid::new_v4();
    for (bank, id, key) in [
        ("ordinary", ordinary, Some("consolidation".into())),
        ("priority", legacy, None),
        ("priority", keyed, Some("consolidation".into())),
    ] {
        store
            .insert_operation(
                &s,
                bank,
                &NewOperation {
                    id,
                    operation_type: "consolidation".into(),
                    payload: json!({"type":"consolidation"}),
                    serialization_key: key,
                },
            )
            .await
            .unwrap();
    }
    let priority = BTreeMap::from([("priority".into(), 3), ("*".into(), 1)]);
    let types = ["consolidation"];
    let first = store
        .claim_batch_prioritized(&s, "worker", &types, 1, &priority)
        .await
        .unwrap();
    assert_eq!(first[0].operation_id, legacy);
    let second = store
        .claim_batch_prioritized(&s, "worker", &types, 1, &priority)
        .await
        .unwrap();
    assert_eq!(second[0].operation_id, ordinary);
    assert_eq!(
        store
            .claim_batch_prioritized(&s, "worker", &types, 1, &priority)
            .await
            .unwrap(),
        [] as [hs_core::types::AsyncOperation; 0]
    );
    store
        .finish_owned_claim(
            &s,
            &first[0].bank_id,
            &hs_core::WorkerClaim::from_operation(&first[0]).unwrap(),
            hs_store::OperationOutcome::Completed(JsonObject::new()),
            JsonObject::new(),
        )
        .await
        .unwrap();
    let next = store
        .claim_batch_prioritized(&s, "worker", &types, 1, &priority)
        .await
        .unwrap();
    assert_eq!(next[0].operation_id, keyed);
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn graph_maintenance_repairs_represented_types_and_entity_only_batches() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bank(&store, &s, "graph").await;
    let units = s.qualify("memory_units");
    let graph = s.qualify("graph_maintenance_queue");
    let entities = s.qualify("entities");
    let entity_queue = s.qualify("entity_maintenance_queue");
    let mut seeds = Vec::new();
    for kind in ["world", "experience", "observation"] {
        let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,fact_type,embedding) VALUES ('graph','seed',$1,'[1,0,0]'::public.vector),('graph','neighbor',$1,'[1,0.1,0]'::public.vector) RETURNING id")))
            .bind(kind).fetch_all(store.pool()).await.unwrap();
        seeds.push(ids[0]);
    }
    assert_eq!(
        store
            .retain_semantic_links_by_id(&s, "graph", &[], &[], 0.7, true)
            .await
            .unwrap()
            .len(),
        0
    );
    assert!(matches!(
        store
            .retain_semantic_links_by_id(&s, "graph", &seeds, &[], -1.0, true)
            .await,
        Err(Error::BadRequest(_))
    ));
    let expected = store
        .retain_semantic_links_by_id(&s, "graph", &seeds, &[], 0.7, true)
        .await
        .unwrap();
    let expected_edges: std::collections::BTreeSet<_> = expected
        .iter()
        .map(|link| (link.from_unit_id, link.to_unit_id))
        .collect();
    assert_eq!(expected_edges.len(), 3);
    // A deleted seed is still a queue item, but generates no new edges.
    seeds.push(Uuid::new_v4());
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {graph}(bank_id,unit_id) SELECT 'graph',unnest($1::uuid[])"
    )))
    .bind(&seeds)
    .execute(store.pool())
    .await
    .unwrap();
    let result = store
        .graph_maintenance_batch(&s, "graph", None, 0.7)
        .await
        .unwrap();
    assert_eq!(result.relink_units_processed, 4);
    assert_eq!(result.relink_links_added, 3);
    assert!(result.queues_drained);
    let edges: Vec<(Uuid, Uuid)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT from_unit_id,to_unit_id FROM {} WHERE bank_id='graph'",
        s.qualify("memory_links")
    )))
    .fetch_all(store.pool())
    .await
    .unwrap();
    assert_eq!(
        edges.into_iter().collect::<std::collections::BTreeSet<_>>(),
        expected_edges
    );

    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {graph}(bank_id,unit_id) VALUES ('graph',$1)"
    )))
    .bind(Uuid::new_v4())
    .execute(store.pool())
    .await
    .unwrap();
    let stale = store
        .graph_maintenance_batch(&s, "graph", None, 0.7)
        .await
        .unwrap();
    assert_eq!(stale.relink_units_processed, 1);
    assert_eq!(stale.relink_links_added, 0);
    assert!(stale.queues_drained);

    let entity: Uuid = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {entities}(bank_id,canonical_name) VALUES ('graph','orphan') RETURNING id"
    )))
    .fetch_one(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {entity_queue}(bank_id,entity_id) VALUES ('graph',$1)"
    )))
    .bind(entity)
    .execute(store.pool())
    .await
    .unwrap();
    let result = store
        .graph_maintenance_batch(&s, "graph", None, 0.7)
        .await
        .unwrap();
    assert_eq!(result.relink_units_processed, 0);
    assert_eq!(result.entities_examined, 1);
    assert_eq!(result.orphan_entities_pruned, 1);
    assert!(result.queues_drained);
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn scoped_detail_respects_hidden_live_precedence_and_visible_sources() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "scoped";
    bank(&store, &schema, bank_id).await;
    let [hidden, visible, archived, good, bad, unrelated] = std::array::from_fn(|_| Uuid::new_v4());
    let units = schema.qualify("memory_units");
    let archive = schema.qualify("invalidated_memory_units");
    for (id, tag, sources) in [
        (hidden, "hidden", vec![unrelated]),
        (visible, "allowed", vec![good, bad]),
        (good, "allowed", Vec::new()),
        (bad, "hidden", Vec::new()),
        (unrelated, "allowed", Vec::new()),
    ] {
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(id,bank_id,text,tags,source_memory_ids) VALUES($1,$2,'live',ARRAY[$3]::varchar[],$4)")))
            .bind(id).bind(bank_id).bind(tag).bind(&sources).execute(store.pool()).await.unwrap();
    }
    for id in [hidden, archived] {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {archive}(id,bank_id,text,tags) VALUES($1,$2,'archived',ARRAY['allowed'])"
        )))
        .bind(id)
        .bind(bank_id)
        .execute(store.pool())
        .await
        .unwrap();
    }
    let scope = TagFilter {
        tags: vec!["allowed".into()],
        mode: TagsMatch::AnyStrict,
        groups: Vec::new(),
    };
    let read = store
        .lookup_memories_scoped(&schema, bank_id, &[hidden, visible, archived], &scope)
        .await
        .unwrap();
    assert_eq!(read.items.len(), 2);
    assert!(!read.items.iter().any(|item| item.0 == hidden));
    let (_, sources, body) = read.items.iter().find(|row| row.0 == visible).unwrap();
    assert_eq!(sources, &[good]);
    assert_eq!(body["source_memory_ids"], json!([good]));
    assert_eq!(read.sources.keys().copied().collect::<Vec<_>>(), vec![good]);
    let unrestricted = store
        .lookup_memories_scoped(&schema, bank_id, &[hidden], &TagFilter::default())
        .await
        .unwrap();
    assert_eq!(unrestricted.items[0].2["text"], "live");
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
#[allow(clippy::too_many_lines)] // One fixture verifies the rollback and cross-bank isolation of export cleanup.
async fn native_operation_file_deletion_is_atomic_and_scoped() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "archive").await;
    bank(&store, &schema, "other").await;
    let operations = schema.qualify("async_operations");
    let files = schema.qualify("file_storage");
    let operation = Uuid::new_v4();
    let key = format!(
        "{}exports/{operation}/archive.zip",
        hs_store::file_key_prefix(&schema, "archive")
    );
    let other_key = format!(
        "{}exports/{operation}/archive.zip",
        hs_store::file_key_prefix(&schema, "other")
    );
    store
        .put_file(&schema, "archive", &key, b"archive")
        .await
        .unwrap();
    store
        .put_file(&schema, "other", &other_key, b"other archive")
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {operations}(operation_id,bank_id,operation_type,status,result_metadata)
        VALUES($1,'archive','export_documents','completed',$2)"
    )))
    .bind(operation)
    .bind(json!({"storage_key":key}))
    .execute(store.pool())
    .await
    .unwrap();

    // Force the blob deletion to fail. The operation and blob must both survive the rollback.
    let fail = schema.qualify("reject_fixture_file_delete");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "CREATE FUNCTION {fail}() RETURNS trigger LANGUAGE plpgsql
        AS $$ BEGIN RAISE EXCEPTION 'fixture file deletion failure'; END $$"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "CREATE TRIGGER fail_delete BEFORE DELETE ON {files}
        FOR EACH ROW EXECUTE FUNCTION {fail}()"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    assert!(
        store
            .delete_terminal_operation_with_archive(&schema, "archive", operation)
            .await
            .is_err()
    );
    assert!(
        store
            .get_operation(&schema, "archive", operation)
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(
        store.get_file(&schema, &key).await.unwrap().as_deref(),
        Some(b"archive".as_slice())
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP TRIGGER fail_delete ON {files}"
    )))
    .execute(store.pool())
    .await
    .unwrap();

    let (outcome, cloud_key) = store
        .delete_terminal_operation_with_archive(&schema, "archive", operation)
        .await
        .unwrap();
    assert_eq!(outcome, hs_store::DeleteOperationOutcome::Deleted);
    assert!(cloud_key.is_none());
    assert!(store.get_file(&schema, &key).await.unwrap().is_none());

    let operation = Uuid::new_v4();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {operations}(operation_id,bank_id,operation_type,status,result_metadata)
        VALUES($1,'archive','export_documents','completed',$2)"
    )))
    .bind(operation)
    .bind(json!({"storage_key":other_key}))
    .execute(store.pool())
    .await
    .unwrap();
    assert_eq!(
        store
            .delete_terminal_operation_with_archive(&schema, "archive", operation)
            .await
            .unwrap()
            .0,
        hs_store::DeleteOperationOutcome::Deleted
    );
    assert_eq!(
        store
            .get_file(&schema, &other_key)
            .await
            .unwrap()
            .as_deref(),
        Some(b"other archive".as_slice())
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
async fn conversion_checkpoint_is_private_and_removed_with_operation_or_bank() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "bank").await;
    let operations = schema.qualify("async_operations");
    let first = Uuid::new_v4();
    let second = Uuid::new_v4();
    let third = Uuid::new_v4();
    let key = |operation| hs_store::file_conversion_checkpoint_key(&schema, "bank", operation);
    for operation in [first, second, third] {
        let checkpoint = key(operation);
        store
            .put_file(&schema, "bank", &checkpoint, b"converted text")
            .await
            .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {operations}(operation_id,bank_id,operation_type,status,result_metadata,updated_at)
            VALUES($1,'bank','file_convert_retain','failed',$2,now()-interval '2 days')")))
            .bind(operation)
            .bind(json!({"file_conversion_checkpoint":checkpoint,"parser":"markitdown"}))
            .execute(store.pool()).await.unwrap();
    }
    let view = store
        .get_operation_view(&schema, "bank", first, true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(view.result_metadata["parser"], "markitdown");
    assert!(
        !view
            .result_metadata
            .contains_key("file_conversion_checkpoint")
    );
    let (view, _) = store
        .operation_http_detail(&schema, "bank", first, false)
        .await
        .unwrap()
        .unwrap();
    assert!(
        !view
            .result_metadata
            .contains_key("file_conversion_checkpoint")
    );
    assert_eq!(
        store
            .delete_terminal_operation_with_archive(&schema, "bank", first)
            .await
            .unwrap()
            .0,
        hs_store::DeleteOperationOutcome::Deleted
    );
    assert!(
        store
            .get_file(&schema, &key(first))
            .await
            .unwrap()
            .is_none()
    );

    // Select one remaining terminal operation by age, leaving the other for bank deletion.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {operations} SET updated_at=now() WHERE operation_id=$1"
    )))
    .bind(third)
    .execute(store.pool())
    .await
    .unwrap();
    assert_eq!(
        store
            .delete_expired_rows(
                &schema,
                RetentionTable::Operations,
                utc_now() - jiff::SignedDuration::from_secs(86400),
                100
            )
            .await
            .unwrap(),
        1
    );
    assert!(
        store
            .get_file(&schema, &key(second))
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(
        store
            .get_file(&schema, &key(third))
            .await
            .unwrap()
            .as_deref(),
        Some(b"converted text".as_slice())
    );
    store.delete_bank(&schema, "bank").await.unwrap();
    assert!(
        store
            .get_file(&schema, &key(third))
            .await
            .unwrap()
            .is_none()
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn transfer_insert_preserves_creation_times_and_duplicate_model() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let bank_id = "transfer-times";
    bank(&store, &schema, bank_id).await;
    let archived: jiff::Timestamp = "2020-02-03T04:05:06Z".parse().unwrap();
    let mut doc = document(bank_id, "normal");
    doc.created_at = archived;
    let ordinary = store.upsert_document(&schema, &doc).await.unwrap();
    assert!(ordinary.created_at > archived);
    assert_eq!(
        store
            .upsert_document(&schema, &doc)
            .await
            .unwrap()
            .created_at,
        ordinary.created_at
    );
    let mut model = mental_model(bank_id);
    model.created_at = archived;
    hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
        PgStore::write_transfer_document_in(tx, &schema, &doc).await?;
        assert!(PgStore::insert_transfer_mental_model_in(tx, &schema, &model).await?);
        Ok(())
    })
    .await
    .unwrap();
    assert_eq!(
        store
            .get_document(&schema, bank_id, &doc.id)
            .await
            .unwrap()
            .unwrap()
            .created_at,
        archived
    );
    let original_content = model.content.clone();
    model.content = "duplicate input".into();
    model.created_at = utc_now();
    assert!(
        !hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
            PgStore::insert_transfer_mental_model_in(tx, &schema, &model).await
        })
        .await
        .unwrap()
    );
    let retained = store
        .get_mental_model(&schema, bank_id, &model.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(retained.created_at, archived);
    assert_eq!(retained.content, original_content);
    doc.id = "imported".into();
    hs_store::bank_commit!(store, &schema, bank_id, async |tx| {
        PgStore::write_transfer_document_in(tx, &schema, &doc).await
    })
    .await
    .unwrap();
    assert_eq!(
        store
            .get_document(&schema, bank_id, &doc.id)
            .await
            .unwrap()
            .unwrap()
            .created_at,
        archived
    );
    clean(&store, &schema).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn scoped_session_retention_plans_only_saved_turns_and_expired_moments() {
    let (store, first) = fixture().await;
    let second = format!("hs_test_{}", Uuid::new_v4().simple());
    let a = Schema::new(&first).unwrap();
    let b = Schema::new(&second).unwrap();
    store.migrate(&b).await.unwrap();
    for schema in [a, b] {
        bank(&store, &schema, "session-retention").await;
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,session_id,document_id,saved_seq,settings) VALUES('session-retention','open','doc',0,'{{\"document\":true}}')",schema.qualify("sessions"))))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,session_id,seq,role,message_id,created_at) VALUES('session-retention','open',1,'user','msg',now()-interval '2 days')",schema.qualify("session_turns"))))
            .execute(store.pool()).await.unwrap();
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET saved_seq=1",
        a.qualify("sessions")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,session_id,seq,at,record) VALUES('session-retention','open',1,now()-interval '2 days','{{}}')",b.qualify("session_moments"))))
        .execute(store.pool()).await.unwrap();
    let schemas = [first.clone(), second.clone()];
    let policies = [
        (RetentionTable::SessionTurns, 1),
        (RetentionTable::SessionMoments, 1),
    ];
    let plan = store
        .scoped_retention_plan(&schemas, &policies)
        .await
        .unwrap();
    assert_eq!(
        plan[&first]
            .iter()
            .map(|(table, _)| *table)
            .collect::<Vec<_>>(),
        [RetentionTable::SessionTurns]
    );
    assert_eq!(
        plan[&second]
            .iter()
            .map(|(table, _)| *table)
            .collect::<Vec<_>>(),
        [RetentionTable::SessionMoments]
    );
    for (schema, entries) in &plan {
        let schema = Schema::new(schema).unwrap();
        for &(table, cutoff) in entries {
            assert_eq!(
                store
                    .delete_expired_rows(&schema, table, cutoff, 1000)
                    .await
                    .unwrap(),
                1
            );
        }
    }
    assert!(
        store
            .scoped_retention_plan(&schemas, &policies)
            .await
            .unwrap()
            .is_empty()
    );
    let remaining: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {}",
        b.qualify("session_turns")
    )))
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(remaining, 1, "unsaved turns survive cleanup");
    clean(&store, &a).await;
    clean(&store, &b).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn shared_observability_writer_recovers_and_fences_deleted_banks() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    let old_identity = bank(&store, &schema, "trace").await.internal_id;
    let trace = Uuid::new_v4().to_string();
    let row = |started_at| LlmRequest {
        id: Uuid::new_v4(),
        bank_id: Some("trace".into()),
        operation: Some("retain".into()),
        scope: Some("embedding_document".into()),
        trace_id: Some(trace.clone()),
        span_id: None,
        parent_span_id: None,
        provider: Some("mock".into()),
        model: Some("mock".into()),
        status: "success".into(),
        started_at,
        ended_at: None,
        duration_ms: Some(1),
        input_tokens: Some(1),
        output_tokens: None,
        cached_tokens: None,
        total_tokens: Some(1),
        thoughts_tokens: None,
        input: Some(json!({"texts":["sample"]})),
        output: None,
        error: None,
        llm_info: JsonObject::new(),
        metadata: serde_json::from_value(json!({"document_id":"doc"})).unwrap(),
    };
    let sink = store.trace_sink();
    // Failure in an obsolete tenant must not stop subsequent valid rows.
    sink.enqueue("hs_missing_telemetry_fixture", row(utc_now()));
    let previous = row(utc_now());
    sink.enqueue(&name, previous.clone());
    let memory = Uuid::new_v4();
    sink.attach_memory_ids(&name, &trace, "doc", &[memory]);
    store.flush_observability().await.unwrap();
    let persisted: serde_json::Value = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT metadata FROM {} WHERE id=$1",
        schema.qualify("llm_requests")
    )))
    .bind(previous.id)
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(persisted["memory_ids"], json!([memory]));
    // Delete the bank with a late trace still waiting on an independent provider.
    let late = row(utc_now());
    store.delete_bank(&schema, "trace").await.unwrap();
    let new_identity = bank(&store, &schema, "trace").await.internal_id;
    assert_ne!(old_identity, new_identity);
    sink.enqueue(&name, late);
    let mut stale = row(utc_now());
    stale
        .metadata
        .insert("bank_internal_id".into(), json!(old_identity));
    sink.enqueue(&name, stale);
    let mut fresh = row(utc_now());
    fresh
        .metadata
        .insert("bank_internal_id".into(), json!(new_identity));
    sink.enqueue(&name, fresh.clone());
    store.shutdown_observability().await.unwrap();
    let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT id FROM {}",
        schema.qualify("llm_requests")
    )))
    .fetch_all(store.pool())
    .await
    .unwrap();
    assert_eq!(ids, vec![fresh.id]);
    assert!(
        store
            .telemetry()
            .render()
            .contains("hindsight_llm_trace_dropped_total")
    );
    clean(&store, &schema).await;
}
