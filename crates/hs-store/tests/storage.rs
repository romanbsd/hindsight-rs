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
        CombinedRecall, HydrateOptions, LinkExpansion, RecallFilter, RecallSource, TemporalRecall,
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
    sqlx::query(&format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(s.as_str())
    ))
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
    let version: String = sqlx::query_scalar(&format!("SELECT version_num FROM {alembic}"))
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

    sqlx::query(&format!("DROP TABLE {ledger}"))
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
    let adopted: i64 = sqlx::query_scalar(&format!(
        "SELECT count(*) FROM {ledger} WHERE version=1 AND success"
    ))
    .fetch_one(store.pool())
    .await
    .unwrap();
    assert_eq!(adopted, 1);
    sqlx::query(&format!("UPDATE {alembic} SET version_num='old'"))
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
    assert!(matches!(
        store
            .with_bank_commit(&schema, "one", async |tx| {
                PgStore::require_document_version(tx, &schema, "one", "doc", Some(Some("stale")))
                    .await
            })
            .await,
        Err(Error::Replan)
    ));

    exercise_commit_locks(&store, &schema, doc).await;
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

async fn exercise_commit_locks(store: &PgStore, schema: &Schema<'_>, mut doc: Document) {
    let taking_lock = Notify::new();
    let other_committed = Notify::new();
    doc.content_hash = Some("committed".into());
    let first = store.with_bank_commit(schema, "one", async |tx| {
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
        store
            .with_bank_commit(schema, "one", async |tx| {
                PgStore::require_document_version(tx, schema, "one", "doc", Some(Some("committed")))
                    .await
            })
            .await
            .unwrap();
    };
    let different = async {
        other_bank_wait.await;
        store
            .with_bank_commit(schema, "two", async |_| Ok(()))
            .await
            .unwrap();
        other_committed.notify_one();
    };
    let (result, (), ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(first, second, different)
    })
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
    let other_entity = store
        .with_bank_commit(&schema, "other", async |tx| {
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
    let id = store
        .with_bank_commit(&schema, "target", async |tx| {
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
    store
        .with_bank_commit(&schema, bank_id, async |tx| {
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
            .delete_document(&schema, bank_id, "doc")
            .await
            .unwrap(),
        vec![first]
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
    assert_eq!(
        store
            .document_chunk_hashes(schema, bank_id, "doc")
            .await
            .unwrap()[&0],
        chunk.content_hash
    );
    let (first, entity) = store
        .with_bank_commit(schema, bank_id, async |tx| {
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
            .semantic_neighbors(
                schema,
                bank_id,
                &[1.0, 0.25, 0.0],
                FactType::World,
                5,
                0.2,
                &[]
            )
            .await
            .unwrap()[0]
            .0,
        first
    );
    let second = store
        .with_bank_commit(schema, bank_id, async |tx| {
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
    let ids = store
        .with_bank_commit(&s, bank_id, async |tx| {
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
            .semantic_neighbors(&s, bank_id, &embedding, FactType::World, 1, 0.1, &[])
            .await
            .unwrap()[0]
            .0,
        ids[1],
    );
    clean(&store, &s).await;
}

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
    let recall = store.semantic_bm25_combined(s, bank, &query).await.unwrap();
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
        .semantic_bm25_combined(
            s,
            bank,
            &CombinedRecall {
                embedding: None,
                ..query
            },
        )
        .await
        .unwrap();
    assert!(
        keywords.iter().eq(recall
            .iter()
            .filter(|hit| hit.source == RecallSource::Keyword))
    );
    let semantic = store
        .semantic_bm25_combined(
            s,
            bank,
            &CombinedRecall {
                text: None,
                ..query
            },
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
    sqlx::query(&format!(
        "INSERT INTO {} (bank_id, attachment_hash, short_id, media_type, byte_size, storage_key, document_id)
         VALUES ($1,'example-hash','example','image/png',24,'example.png','doc')",
        s.qualify("attachments")
    )).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(&format!(
        "UPDATE {} SET attachment_ids=ARRAY['example'] WHERE id=$1",
        s.qualify("memory_units")
    ))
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
    let inserted = store
        .with_bank_commit(&schema, bank_id, async |tx| {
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
    let (source, observation) = store
        .with_bank_commit(&schema, bank_id, async |tx| {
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
async fn cross_schema_maintenance() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    store.migrate(&Schema::public()).await.unwrap();
    let bank_id = "maintenance";
    bank(&store, &schema, bank_id).await;
    store
        .with_bank_commit(&schema, bank_id, async |tx| {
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
    let work = store.banks_needing_consolidation().await.unwrap();
    assert!(
        work.iter()
            .any(|row| row.schema_name == name && row.bank_id == bank_id)
    );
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

async fn exercise_retention(store: &PgStore, s: &Schema<'_>, bank: &str) {
    let parent = Uuid::new_v4();
    let cancelled = Uuid::new_v4();
    let completed = Uuid::new_v4();
    sqlx::query(&format!(
        "INSERT INTO {} (operation_id, bank_id, operation_type, status, updated_at, result_metadata)
         VALUES ($1,$4,'retain','pending',now(),'{{}}'),
                ($2,$4,'retain','cancelled',now() - interval '3 days',jsonb_build_object('parent_operation_id',$1::uuid)),
                ($3,$4,'retain','completed',now() - interval '3 days',jsonb_build_object('parent_operation_id',$1::uuid))",
        s.qualify("async_operations")
    )).bind(parent).bind(cancelled).bind(completed).bind(bank).execute(store.pool()).await.unwrap();
    assert!(
        store
            .schemas_with_expired_rows(RetentionTable::Operations, 1)
            .await
            .unwrap()
            .iter()
            .any(|name| name == s.as_str())
    );
    assert!(
        store
            .schemas_with_expired_rows(RetentionTable::AuditLog, 1)
            .await
            .unwrap()
            .iter()
            .all(|name| name != s.as_str())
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
    assert_eq!(
        store
            .list_pages(s, bank, Some("folder"), Page::default())
            .await
            .unwrap()
            .items[0]
            .id,
        "model-page"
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
                Page::default()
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
    let writer = store.llm_request_writer(s, 16).unwrap();
    writer
        .try_send(LlmRequest {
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
        })
        .unwrap();
    writer.shutdown().await.unwrap();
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
    let ids = store
        .with_bank_commit(&schema, bank_id, async |tx| {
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
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL 18 with pgvector"]
async fn typed_link_batches_validate_endpoints_and_keep_entity_ids() {
    let (store, name) = fixture().await;
    let schema = Schema::new(&name).unwrap();
    bank(&store, &schema, "links").await;
    bank(&store, &schema, "other").await;
    let (ids, entity) = store
        .with_bank_commit(&schema, "links", async |tx| {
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
    let other = store
        .with_bank_commit(&schema, "other", async |tx| {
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
    store
        .with_bank_commit(&schema, "links", async |tx| {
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
    let persisted: Vec<(String, Option<Uuid>, f64)> = sqlx::query_as(&format!(
        "SELECT link_type,entity_id,weight FROM {} ORDER BY link_type",
        schema.qualify("memory_links"),
    ))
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
    sqlx::query(&format!(
        "INSERT INTO {table}(bank_id,id,canonical_name) VALUES('identity',$1,'Already')"
    ))
    .bind(winner)
    .execute(&mut *external)
    .await
    .unwrap();
    let names = ["Already", "ALREADY", "Fresh"];
    let resolve = store.with_bank_commit(&schema, "identity", async |tx| {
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
