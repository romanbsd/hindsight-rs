//! Doc 09 engine CRUD, tree scope, export and directive contracts.
use std::{
    io::{Cursor, Read},
    sync::Arc,
};

use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{FactType, OperationStatus, TagsMatch},
};
use hs_engine::{
    MemoryEngine,
    mental_models::{
        CreateDirective, CreateFolder, CreateMentalModel, CreatePage, DirectivePatch,
        MentalModelPatch, PageNodePatch, PageParent,
    },
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{NewUnit, Page, PgStore, Schema, tags::TagFilter};
use serde_json::json;
use uuid::Uuid;

struct EmbeddingFixture;

fn vector(text: &str) -> Vec<f32> {
    let bytes = text
        .bytes()
        .fold(0u16, |sum, byte| sum.wrapping_add(u16::from(byte)));
    vec![1., f32::from(bytes) / 65_536., 0.1]
}
#[async_trait::async_trait]
impl Embedder for EmbeddingFixture {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|text| vector(text)).collect())
    }
    async fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        Ok(vector(query))
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 3,
        }
    }
}

async fn fixture() -> (MemoryEngine, Arc<PgStore>, RequestContext) {
    let mut config: HindsightConfig = serde_json::from_value(json!({
        "llm":{"provider":"none"},
        "page_default_trigger":{"budget":"high","mode":"delta"},
        "enable_mental_model_history":true
    }))
    .unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("PostgreSQL18 fixture"));
    config.db_pool_min_size = 0;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let name = format!("hs_crud_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    store.ensure_embedding_dimension(&schema, 3).await.unwrap();
    let engine =
        MemoryEngine::new(store.clone(), Arc::new(config), Arc::new(EmbeddingFixture)).unwrap();
    (
        engine,
        store,
        RequestContext {
            schema: Some(name),
            ..Default::default()
        },
    )
}
fn scope(tag: &str) -> TagFilter {
    TagFilter {
        tags: vec![tag.into()],
        mode: TagsMatch::AllStrict,
        ..Default::default()
    }
}
fn request(name: &str, tag: &str) -> CreateMentalModel {
    CreateMentalModel {
        name: name.into(),
        source_query: "Summarize project facts".into(),
        tags: vec![tag.into()],
        ..Default::default()
    }
}
async fn clean(store: &PgStore, ctx: &RequestContext) {
    let schema = Schema::from_context(ctx).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn reflect_page_freshness_uses_the_stored_scope_and_evidence() {
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let alpha = scope("alpha");
    let mut input = request("Status", "alpha");
    input.id = Some("status".into());
    input.trigger = Some(json!({"fact_types":["world"]}).as_object().unwrap().clone());
    let mut model = engine
        .create_mental_model("bank", input, &alpha, &ctx)
        .await
        .unwrap()
        .model;
    model.last_memory_seen_at = Some(jiff::Timestamp::UNIX_EPOCH);
    store.upsert_mental_model(&s, &model).await.unwrap();
    let mut beta_world = NewUnit::new("Unrelated fact".into(), FactType::World);
    beta_world.tags = vec!["beta".into()];
    let mut alpha_experience = NewUnit::new("Different type".into(), FactType::Experience);
    alpha_experience.tags = vec!["alpha".into()];
    store
        .with_bank_commit(&s, "bank", async |tx| {
            store
                .insert_facts_batch(tx, &s, "bank", &[beta_world, alpha_experience])
                .await
        })
        .await
        .unwrap();
    let freshness = store
        .reflect_page_staleness(&s, "bank", &["status", "status", "missing"], &alpha)
        .await
        .unwrap();
    assert_eq!(freshness.len(), 1);
    assert!(!freshness["status"].1);
    assert!(
        store
            .reflect_page_staleness(&s, "bank", &["status"], &scope("beta"))
            .await
            .unwrap()
            .is_empty()
    );

    let mut alpha_world = NewUnit::new("A relevant fact".into(), FactType::World);
    alpha_world.tags = vec!["alpha".into()];
    store
        .with_bank_commit(&s, "bank", async |tx| {
            store
                .insert_facts_batch(tx, &s, "bank", &[alpha_world])
                .await
        })
        .await
        .unwrap();
    assert!(
        store
            .reflect_page_staleness(&s, "bank", &["status"], &alpha)
            .await
            .unwrap()["status"]
            .1
    );
    // An already-retracted citation invalidates a page even if no live
    // matching facts have arrived since its last watermark.
    model.last_memory_seen_at = Some("2090-01-01T00:00:00Z".parse().unwrap());
    model.reflect_response = Some(json!({"based_on":{"world":[{"id":Uuid::new_v4()}]}}));
    store.upsert_mental_model(&s, &model).await.unwrap();
    assert!(
        store
            .reflect_page_staleness(&s, "bank", &["status"], &alpha)
            .await
            .unwrap()["status"]
            .1
    );
    let id = Uuid::new_v4();
    let other = Uuid::new_v4();
    model.reflect_response = Some(
        json!({"based_on":{"world":[{"id":id},{"id":format!("{{{id}}}")},{"id":id.simple().to_string()},{"id":format!("URN:UUID:{other}")},{"id":"bad"},{"id":42}],"experience":[{"id":other}],"mental-models":[{"id":Uuid::new_v4()}],"observation":"malformed"}}),
    );
    store.upsert_mental_model(&s, &model).await.unwrap();
    let actual: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT hs_citation_ids FROM {} WHERE bank_id=$1 AND id=$2",
        s.qualify("mental_models")
    )))
    .bind("bank")
    .bind(&model.id)
    .fetch_one(store.pool())
    .await
    .unwrap();
    let expected = hs_store::mental_model_citations(&model);
    assert_eq!(
        actual.into_iter().collect::<std::collections::HashSet<_>>(),
        expected.into_iter().collect()
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
#[allow(clippy::too_many_lines)] // One fixture verifies the model lifecycle, history and no-op update contract.
async fn create_patch_clear_history_and_delete_models() {
    let (engine, store, ctx) = fixture().await;
    let schema = Schema::from_context(&ctx).unwrap();
    let alpha = scope("alpha");
    let beta = scope("beta");
    let mut input = request("Status", "alpha");
    input.id = Some("status".into());
    input.trigger = Some(
        json!({"refresh_after_consolidation":true})
            .as_object()
            .unwrap()
            .clone(),
    );
    let created = engine
        .create_mental_model("bank", input.clone(), &alpha, &ctx)
        .await
        .unwrap();
    assert_eq!(created.model.id, "status");
    assert_eq!(created.model.content, "");
    assert!(
        hs_engine::mental_models::render_page_markdown(&created.model, true)
            .contains("No content yet.")
    );
    assert!(
        !hs_engine::mental_models::render_page_markdown(&created.model, false)
            .contains("No content yet.")
    );
    assert_eq!(created.model.trigger["budget"], "high");
    assert_eq!(created.model.trigger["mode"], "delta");
    assert_eq!(
        created.model.trigger["scope_tag_groups"][0]["tags"],
        json!(["alpha"])
    );
    // A no-op update returns the existing document without changing its
    // revision or causing an otherwise unnecessary row update.
    let (_, before) = store
        .get_versioned_mental_model(&schema, "bank", "status")
        .await
        .unwrap()
        .unwrap();
    let unchanged = engine
        .update_mental_model(
            "bank",
            "status",
            &MentalModelPatch::default(),
            &TagFilter::default(),
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
    let (_, after) = store
        .get_versioned_mental_model(&schema, "bank", "status")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(unchanged, created.model);
    assert_eq!(before, after);
    let job = store
        .get_operation(&schema, "bank", created.operation_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(job.status, OperationStatus::Pending);
    assert_eq!(job.task_payload.unwrap()["mental_model_id"], "status");
    assert!(matches!(
        engine
            .create_mental_model("bank", input, &alpha, &ctx)
            .await,
        Err(Error::Conflict(_))
    ));
    assert!(
        engine
            .get_mental_model("bank", "status", &beta, &ctx)
            .await
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        engine
            .create_mental_model("bank", request("Disallowed", "beta"), &alpha, &ctx)
            .await,
        Err(Error::Forbidden(_))
    ));
    let updated = engine
        .update_mental_model(
            "bank",
            "status",
            &MentalModelPatch {
                content: Some("# Summary\n\nA new fact.".into()),
                trigger: Some(
                    json!({"refresh_cron":"0 3 * * *"})
                        .as_object()
                        .unwrap()
                        .clone(),
                ),
                ..Default::default()
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
    assert!(updated.content.contains("A new fact."));
    assert_eq!(
        updated.embedding,
        Some(vector(&format!("{} {}", updated.name, updated.content)))
    );
    assert_eq!(updated.trigger["mode"], "delta");
    assert!(updated.trigger.get("refresh_after_consolidation").is_none());
    assert_eq!(updated.trigger["refresh_cron"], "0 3 * * *");
    let history = engine
        .mental_model_history("bank", "status", &alpha, Page::default(), &ctx)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(history.items.len(), 1);
    assert_eq!(history.items[0].previous_content.as_deref(), Some(""));
    assert_parallel_edits_and_clear(&engine, &alpha, &beta, &ctx).await;
    clean(&store, &ctx).await;
}

async fn assert_parallel_edits_and_clear(
    engine: &MemoryEngine,
    alpha: &TagFilter,
    beta: &TagFilter,
    ctx: &RequestContext,
) {
    // Both independent patches must survive a race on the same model.
    let name = MentalModelPatch {
        name: Some("Renamed".into()),
        ..Default::default()
    };
    let query = MentalModelPatch {
        source_query: Some("New query".into()),
        ..Default::default()
    };
    let (renamed, queried) = tokio::join!(
        engine.update_mental_model("bank", "status", &name, alpha, ctx),
        engine.update_mental_model("bank", "status", &query, alpha, ctx),
    );
    assert!(renamed.unwrap().is_some());
    assert!(queried.unwrap().is_some());
    let model = engine
        .get_mental_model("bank", "status", alpha, ctx)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(model.name, "Renamed");
    assert_eq!(model.source_query, "New query");
    let cleared = engine
        .clear_mental_model("bank", "status", alpha, ctx)
        .await
        .unwrap()
        .unwrap();
    assert!(cleared.content.is_empty() && cleared.structured_content.is_none());
    assert_eq!(cleared.embedding, Some(vector("Renamed ")));
    assert_eq!(cleared.last_refreshed_source_query, None);
    assert!(
        !engine
            .delete_mental_model("bank", "status", beta, ctx)
            .await
            .unwrap()
    );
    assert!(
        engine
            .delete_mental_model("bank", "status", alpha, ctx)
            .await
            .unwrap()
    );
    assert!(
        engine
            .mental_model_history("bank", "status", alpha, Page::default(), ctx)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn scoped_tree_search_archive_and_atomic_subtree_mutations() {
    let (engine, store, ctx) = fixture().await;
    let all = TagFilter::default();
    let alpha = scope("alpha");
    let folder = engine
        .create_page_folder(
            "tree",
            CreateFolder {
                name: "Projects".into(),
                ..Default::default()
            },
            &all,
            &ctx,
        )
        .await
        .unwrap();
    let first = engine
        .create_page(
            "tree",
            CreatePage {
                model: request("Visible", "alpha"),
                parent_id: Some(folder.id.clone()),
                managed: true,
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap();
    let second = engine
        .create_page(
            "tree",
            CreatePage {
                model: request("Hidden", "beta"),
                parent_id: Some(folder.id.clone()),
                managed: false,
            },
            &all,
            &ctx,
        )
        .await
        .unwrap();
    let empty = engine
        .create_page_folder(
            "tree",
            CreateFolder {
                name: "Empty".into(),
                ..Default::default()
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap();
    assert_scoped_tree_and_rejections(
        &engine,
        &ctx,
        &all,
        &alpha,
        [&folder.id, &first.node.id, &second.node.id, &empty.id],
    )
    .await;
    let changed = engine
        .update_page_node(
            "tree",
            &first.node.id,
            &PageNodePatch {
                parent: PageParent::Folder(empty.id.clone()),
                model: MentalModelPatch {
                    name: Some("Moved".into()),
                    content: Some("New content".into()),
                    ..Default::default()
                },
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(changed.parent_id, Some(empty.id.clone()));
    let page = engine
        .get_page("tree", &first.node.id, &alpha, &ctx)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(page.model.name, "Moved");
    assert!(page.model.content.contains("New content"));
    assert_scoped_search_and_archive(&engine, &ctx, &alpha, &first.node.id, &second.node.id).await;
    assert_subtree_delete_preserves_moved_page(
        &engine,
        &ctx,
        &all,
        &folder.id,
        &second.model.id,
        &first.node.id,
    )
    .await;
    clean(&store, &ctx).await;
}

async fn assert_subtree_delete_preserves_moved_page(
    engine: &MemoryEngine,
    ctx: &RequestContext,
    all: &TagFilter,
    folder: &str,
    removed_model: &str,
    moved_page: &str,
) {
    assert!(
        engine
            .delete_page_node("tree", folder, all, ctx)
            .await
            .unwrap()
    );
    assert!(
        engine
            .get_mental_model("tree", removed_model, all, ctx)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        engine
            .get_page("tree", moved_page, all, ctx)
            .await
            .unwrap()
            .is_some()
    );
}

async fn assert_scoped_tree_and_rejections(
    engine: &MemoryEngine,
    ctx: &RequestContext,
    all: &TagFilter,
    alpha: &TagFilter,
    [folder, first, second, empty]: [&str; 4],
) {
    let tree = engine.page_tree("tree", alpha, None, ctx).await.unwrap();
    assert!(tree.iter().any(|row| row.node.id == folder));
    assert!(tree.iter().any(|row| row.node.id == first));
    assert!(tree.iter().any(|row| row.node.id == empty));
    assert!(!tree.iter().any(|row| row.node.id == second));
    assert!(
        engine
            .get_page("tree", second, alpha, ctx)
            .await
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        engine.delete_page_node("tree", folder, alpha, ctx).await,
        Err(Error::Forbidden(_))
    ));
    let duplicate = CreatePage {
        model: request("VISIBLE", "alpha"),
        parent_id: Some(folder.to_owned()),
        managed: false,
    };
    assert!(matches!(
        engine.create_page("tree", duplicate, all, ctx).await,
        Err(Error::Conflict(_))
    ));
    assert_eq!(
        engine
            .list_mental_models("tree", all, Page::default(), ctx)
            .await
            .unwrap()
            .items
            .len(),
        2
    );
    let cycle = PageNodePatch {
        parent: PageParent::Folder(folder.to_owned()),
        model: MentalModelPatch {
            name: Some("Failed name".into()),
            ..Default::default()
        },
    };
    assert!(matches!(
        engine
            .update_page_node("tree", folder, &cycle, all, ctx)
            .await,
        Err(Error::BadRequest(_))
    ));
    assert!(
        engine
            .page_tree("tree", all, None, ctx)
            .await
            .unwrap()
            .iter()
            .any(|row| row.node.name == "Projects")
    );
}

async fn assert_scoped_search_and_archive(
    engine: &MemoryEngine,
    ctx: &RequestContext,
    alpha: &TagFilter,
    first: &str,
    second: &str,
) {
    engine
        .create_mental_model("tree", request("Standalone", "alpha"), alpha, ctx)
        .await
        .unwrap();
    assert_eq!(
        engine
            .search_pages("tree", "content", 50, alpha, ctx)
            .await
            .unwrap()
            .iter()
            .map(|hit| hit.id.as_str())
            .collect::<Vec<_>>(),
        vec![first]
    );
    let hits = engine
        .search_mental_models("tree", "content", 50, alpha, ctx)
        .await
        .unwrap();
    assert!(
        hits.iter()
            .any(|hit| hit.name == "Standalone" && hit.snippet == "No content yet.")
    );
    assert!(hits.iter().any(|hit| hit.name == "Moved"
        && hit.snippet == "New content"
        && hit.score > 0.0
        && hit.score <= 1.0
        && hit.source_query == "Summarize project facts"));
    let archive = engine.export_pages_zip("tree", alpha, ctx).await.unwrap();
    let mut zip = zip::ZipArchive::new(Cursor::new(archive)).unwrap();
    let mut markdown = String::new();
    zip.by_name(&format!("{first}.md"))
        .unwrap()
        .read_to_string(&mut markdown)
        .unwrap();
    assert!(markdown.contains("New content"));
    assert!(markdown.contains(&format!("id: \"{first}\"")));
    assert!(zip.by_name(&format!("{first}.log.md")).is_ok());
    assert!(zip.by_name(&format!("{second}.md")).is_err());
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn directive_crud_keeps_bankwide_reads_and_scope_writes_distinct() {
    let (engine, store, ctx) = fixture().await;
    let all = TagFilter::default();
    let alpha = scope("alpha");
    let beta = scope("beta");
    let global = engine
        .create_directive(
            "directives",
            CreateDirective {
                name: "Global".into(),
                content: "Use citations".into(),
                ..Default::default()
            },
            &all,
            &ctx,
        )
        .await
        .unwrap();
    let local = engine
        .create_directive(
            "directives",
            CreateDirective {
                name: "Local".into(),
                content: "Be concise".into(),
                priority: 8,
                tags: vec!["alpha".into()],
                ..Default::default()
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap();
    let directives = engine
        .list_directives("directives", true, &alpha, Page::default(), &ctx)
        .await
        .unwrap();
    assert_eq!(
        directives.items.iter().map(|d| d.id).collect::<Vec<_>>(),
        vec![local.id, global.id]
    );
    assert!(
        engine
            .get_directive("directives", local.id, &beta, &ctx)
            .await
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        engine
            .delete_directive("directives", global.id, &alpha, &ctx)
            .await,
        Err(Error::Forbidden(_))
    ));
    let updated = engine
        .update_directive(
            "directives",
            local.id,
            DirectivePatch {
                is_active: Some(false),
                ..Default::default()
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
    assert!(!updated.is_active);
    assert_eq!(
        engine
            .list_directives("directives", true, &alpha, Page::default(), &ctx)
            .await
            .unwrap()
            .items
            .len(),
        1
    );
    assert!(
        engine
            .delete_directive("directives", local.id, &alpha, &ctx)
            .await
            .unwrap()
    );
    clean(&store, &ctx).await;
}

/// Compare the per-model query path with the batched path, including more than
/// one batch of distinct scopes, repeated scopes and retracted citation IDs.
#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector; paired freshness measurement"]
async fn benchmark_batched_page_freshness() {
    use sqlx::Connection;
    use std::{collections::HashMap, time::Instant};
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let all = TagFilter::default();
    let template = engine
        .create_mental_model("bench", request("Template", "base"), &all, &ctx)
        .await
        .unwrap()
        .model;
    let mut units = Vec::new();
    for i in 0..20 {
        let mut unit = NewUnit::new(format!("fact {i}"), FactType::World);
        unit.tags = vec![format!("tag-{i}")];
        units.push(unit);
    }
    let ids: Vec<_> = (0..160).map(|i| format!("page-{i}")).collect();
    store.with_bank_commit(&s,"bench",async |tx| {
        store.insert_facts_batch(tx,&s,"bench",&units).await?;
        for (i,id) in ids.iter().enumerate(){
            let mut model=template.clone();
            model.id.clone_from(id);
            model.content="A retained document paragraph. ".repeat(512);
            model.tags=Some(vec![format!("tag-{}",i%40)]);
            model.trigger=json!({"fact_types":["world"]});
            model.last_memory_seen_at=Some(if i%3==0 {"2090-01-01T00:00:00Z".parse().unwrap()} else {jiff::Timestamp::UNIX_EPOCH});
            if i%7==0 { model.reflect_response=Some(json!({"based_on":{"world":[{"id":Uuid::new_v4()},{"id":"malformed"}],"mental-models":[{"id":Uuid::new_v4()}]}})); }
            PgStore::upsert_mental_model_in(tx,&s,&model,false).await?;
        }
        Ok(())
    }).await.unwrap();
    let borrowed = ids.iter().map(String::as_str).collect::<Vec<_>>();
    let start = Instant::now();
    let expected = {
        let mut conn = store.pool().acquire().await.unwrap();
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .unwrap();
        let mut results = HashMap::new();
        for id in &borrowed {
            let model = PgStore::get_mental_model_in(&mut tx, &s, "bench", id, false)
                .await
                .unwrap()
                .unwrap();
            let stale = PgStore::mental_model_is_stale_in(&mut tx, &s, &model)
                .await
                .unwrap();
            results.insert(model.id, (model.last_refreshed_at, stale));
        }
        tx.commit().await.unwrap();
        results
    };
    let scalar_elapsed = start.elapsed();
    let start = Instant::now();
    let actual = store
        .reflect_page_staleness(&s, "bench", &borrowed, &all)
        .await
        .unwrap();
    let batch_elapsed = start.elapsed();
    assert_eq!(actual, expected);
    assert!(actual.values().any(|(_, stale)| *stale));
    assert!(actual.values().any(|(_, stale)| !*stale));
    eprintln!(
        "freshness {} pages/40 scopes: scalar {scalar_elapsed:?}, batch {batch_elapsed:?}",
        ids.len()
    );
    let filtered = store
        .reflect_page_staleness(&s, "bench", &borrowed, &scope("tag-0"))
        .await
        .unwrap();
    assert_eq!(filtered.len(), 4);
    assert!(
        filtered
            .iter()
            .all(|(id, result)| expected.get(id) == Some(result))
    );
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn export_stream_preserves_long_history_order_and_page_boundaries() {
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let alpha = scope("alpha");
    let first = engine
        .create_page(
            "export",
            CreatePage {
                model: request("First", "alpha"),
                parent_id: None,
                managed: false,
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap();
    let second = engine
        .create_page(
            "export",
            CreatePage {
                model: request("Second", "alpha"),
                parent_id: None,
                managed: false,
            },
            &alpha,
            &ctx,
        )
        .await
        .unwrap();
    let hidden = engine
        .create_page(
            "export",
            CreatePage {
                model: request("Hidden", "beta"),
                parent_id: None,
                managed: false,
            },
            &scope("beta"),
            &ctx,
        )
        .await
        .unwrap();
    let sql = format!(
        "INSERT INTO {} (bank_id,mental_model_id,content,changed_at) SELECT 'export',$1,jsonb_build_object('previous_content',concat($2,'-',n)),TIMESTAMPTZ '2024-01-01' + n * interval '1 second' FROM generate_series(1,120) n",
        s.qualify("mental_model_history")
    );
    for (model, label) in [
        (&first.model, "first"),
        (&second.model, "second"),
        (&hidden.model, "hidden"),
    ] {
        sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(&model.id)
            .bind(label)
            .execute(store.pool())
            .await
            .unwrap();
    }
    let ids = [first.model.id.clone(), second.model.id.clone()];
    for limit in [1, first.model.source_query.len() + 1] {
        let tiny = hs_store::PageExportQuery {
            ids: &ids,
            tags: &alpha,
            max_history_bytes: limit,
        };
        assert!(matches!(
            store
                .fold_export_pages_prepared(
                    &s,
                    "export",
                    &tiny,
                    &ctx,
                    (),
                    |(), _| Ok(((), limit)),
                    |(), _| async { Ok(((), limit)) }
                )
                .await,
            Err(Error::BadRequest(_))
        ));
    }
    let bundle = engine.export_pages("export", &alpha, &ctx).await.unwrap();
    for (page, label) in [(&first.node, "first"), (&second.node, "second")] {
        let log = bundle
            .files
            .iter()
            .find(|file| file.path == format!("{}.log.md", page.id))
            .unwrap();
        let actual: Vec<_> = log
            .content
            .lines()
            .filter(|line| line.starts_with(&format!("{label}-")))
            .collect();
        let expected: Vec<_> = (1..=120).rev().map(|n| format!("{label}-{n}")).collect();
        assert_eq!(actual, expected);
        assert!(!log.content.contains("hidden-"));
    }
    assert_eq!(bundle.files.len(), 5);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn refresh_cutoff_still_respects_open_client_transactions() {
    use sqlx::Connection;
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let all = TagFilter::default();
    let model = engine
        .create_mental_model("cutoff", request("Cutoff", "alpha"), &all, &ctx)
        .await
        .unwrap()
        .model;
    let mut conn = store.pool().acquire().await.unwrap();
    let mut earlier = conn.begin().await.unwrap();
    sqlx::query("SELECT 1")
        .execute(&mut *earlier)
        .await
        .unwrap();
    let mut unit = NewUnit::new("A fact retained before refresh".into(), FactType::World);
    unit.tags = vec!["alpha".into()];
    store
        .with_bank_commit(&s, "cutoff", async |tx| {
            store.insert_facts_batch(tx, &s, "cutoff", &[unit]).await
        })
        .await
        .unwrap();
    let filter = scope("alpha");
    let plan = store
        .get_model_plan(&s, "cutoff", &model.id, true)
        .await
        .unwrap()
        .unwrap();
    let revision = plan.revision;
    let during = store
        .mental_model_snapshot(
            &s,
            hs_store::MentalModelSnapshotQuery {
                model: &plan,
                scope: &filter,
                fact_types: &[FactType::World],
                since: None,
                exclude_pages: None,
                observations_enabled: true,
            },
        )
        .await
        .unwrap();
    assert!(during.newest.is_none());
    earlier.commit().await.unwrap();
    let after = store
        .mental_model_snapshot(
            &s,
            hs_store::MentalModelSnapshotQuery {
                model: &plan,
                scope: &filter,
                fact_types: &[FactType::World],
                since: None,
                exclude_pages: None,
                observations_enabled: true,
            },
        )
        .await
        .unwrap();
    assert!(after.newest.is_some());
    assert!(after.watermark.is_some());
    // A direct legacy-client metadata write invalidates the same revision guard.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET trigger=trigger || $2::jsonb WHERE bank_id='cutoff' AND id=$1",
        s.qualify("mental_models")
    )))
    .bind(&model.id)
    .bind(sqlx::types::Json(json!({"keep_trace":true})))
    .execute(store.pool())
    .await
    .unwrap();
    let (updated, next_revision) = store
        .get_versioned_mental_model(&s, "cutoff", &model.id)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(revision, next_revision);
    assert_eq!(updated.trigger["keep_trace"], true);
    assert!(matches!(
        store
            .mental_model_snapshot(
                &s,
                hs_store::MentalModelSnapshotQuery {
                    model: &plan,
                    scope: &filter,
                    fact_types: &[FactType::World],
                    since: None,
                    exclude_pages: None,
                    observations_enabled: true
                }
            )
            .await,
        Err(Error::Replan)
    ));

    clean(&store, &ctx).await;
}

/// Compare full-row guards, history reads, and ZIP materialization against
/// the bounded alternatives on the same bank and data.
#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector; paired release-mode payload benchmarks"]
#[allow(clippy::too_many_lines, clippy::items_after_statements)] // A paired fixture shares data and timing for all measured paths.
async fn benchmark_doc09_page_payloads() {
    use hs_store::{ExportPage, KnowledgePage, KnowledgePageKind, PageExportQuery};
    use std::{
        hash::{DefaultHasher, Hash, Hasher},
        io::Write as _,
        time::Instant,
    };
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let all = TagFilter::default();
    let template = engine
        .create_mental_model("payloads", request("Template", "alpha"), &all, &ctx)
        .await
        .unwrap()
        .model;
    let ids = (0..64).map(|i| format!("model-{i:02}")).collect::<Vec<_>>();
    let content =
        "Detailed supporting evidence café 中文 🌍. Each paragraph records a unique topic. "
            .repeat(420);
    let moment = hs_core::time::utc_now();
    store.with_bank_commit(&s,"payloads",async |tx| {
        for (i,id) in ids.iter().enumerate() {
            let mut model=template.clone();
            model.id.clone_from(id);
            model.name=format!("Supporting evidence {i}");
            model.content=format!("{i} {content}");
            model.reflect_response=Some(json!({"based_on":{"world":(0..32).map(|n| json!({"id":Uuid::from_u128(n),"text":content[..content.floor_char_boundary(1200)].to_owned()})).collect::<Vec<_>>()}}));
            PgStore::upsert_mental_model_in(tx,&s,&model,false).await?;
            let node=KnowledgePage { id:format!("kp-{i:02}"),bank_id:"payloads".into(),parent_id:None,kind:KnowledgePageKind::Page,name:model.name,mental_model_id:Some(id.clone()),sort_order:0,managed:false,created_at:moment,updated_at:moment};
            PgStore::upsert_page_in(tx,&s,&node).await?;
        }
        let history=s.qualify("mental_model_history");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {history}(bank_id,mental_model_id,content,changed_at) SELECT 'payloads',id,jsonb_build_object('previous_content',concat(id,' / ',n,' / ',$2)),TIMESTAMPTZ '2024-01-01' + n*interval '1 second' FROM unnest($1::text[]) id CROSS JOIN generate_series(1,8) n")))
            .bind(&ids).bind(&content[..content.floor_char_boundary(18_000)]).execute(&mut **tx).await.unwrap();
        Ok(())
    }).await.unwrap();

    let table = s.qualify("mental_models");
    let mut conn = store.pool().acquire().await.unwrap();
    let revisions = sqlx::query_as::<_, (String, Uuid)>(sqlx::AssertSqlSafe(format!(
        "SELECT id,hs_revision FROM {table} WHERE bank_id='payloads'"
    )))
    .fetch_all(&mut *conn)
    .await
    .unwrap()
    .into_iter()
    .collect::<std::collections::HashMap<_, _>>();
    for _ in 0..2 {
        let start = Instant::now();
        for id in ids.iter().cycle().take(256) {
            let baseline = PgStore::get_mental_model_in(&mut conn, &s, "payloads", id, true)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(&baseline.id, id);
        }
        let full = start.elapsed();
        let start = Instant::now();
        for id in ids.iter().cycle().take(256) {
            let revision: Uuid = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT hs_revision FROM {table} WHERE bank_id=$1 AND id=$2 FOR UPDATE"
            )))
            .bind("payloads")
            .bind(id)
            .fetch_one(&mut *conn)
            .await
            .unwrap();
            assert_eq!(revision, revisions[id]);
        }
        eprintln!(
            "256 locked model guards: full {full:?}, revision {:?}",
            start.elapsed()
        );
    }
    drop(conn);

    async fn export_digest(mut state: Vec<u64>, page: ExportPage) -> Result<(Vec<u64>, usize)> {
        let mut digest = DefaultHasher::new();
        page.position.hash(&mut digest);
        page.model.id.hash(&mut digest);
        page.model.content.hash(&mut digest);
        for history in &page.history {
            history.previous_content.hash(&mut digest);
            history.changed_at.hash(&mut digest);
        }
        state.push(digest.finish());
        Ok((state, 64 * 1024 * 1024))
    }
    let query = PageExportQuery {
        ids: &ids,
        tags: &all,
        max_history_bytes: 64 * 1024 * 1024,
    };
    let start = Instant::now();
    let before = store
        .fold_export_pages(&s, "payloads", &query, &ctx, Vec::new(), export_digest)
        .await
        .unwrap();
    let full = start.elapsed();
    let start = Instant::now();
    let after = store
        .fold_export_pages_prepared(
            &s,
            "payloads",
            &query,
            &ctx,
            Vec::new(),
            |state, index| {
                assert_eq!(index.len(), ids.len());
                Ok((state, 64 * 1024 * 1024))
            },
            export_digest,
        )
        .await
        .unwrap();
    assert_eq!(before, after);
    eprintln!(
        "64 pages, 512 history rows (9 MiB history): single {full:?}, bounded {:?}",
        start.elapsed()
    );

    let start = Instant::now();
    let (mut digests, last) = store
        .fold_export_rows_prepared(
            &s,
            "payloads",
            &query,
            &ctx,
            (Vec::<u64>::new(), None::<DefaultHasher>),
            |state, index| {
                assert_eq!(index.len(), ids.len());
                Ok((state, 64 * 1024 * 1024))
            },
            |mut state, item| async move {
                match item {
                    hs_store::ExportRow::Page { position, model } => {
                        if let Some(previous) = state.1.take() {
                            state.0.push(previous.finish());
                        }
                        let mut digest = DefaultHasher::new();
                        position.hash(&mut digest);
                        model.id.hash(&mut digest);
                        model.content.hash(&mut digest);
                        state.1 = Some(digest);
                    }
                    hs_store::ExportRow::History {
                        changed_at,
                        previous_content,
                    } => {
                        let digest = state.1.as_mut().unwrap();
                        previous_content.hash(digest);
                        changed_at.hash(digest);
                    }
                }
                Ok((state, 64 * 1024 * 1024))
            },
        )
        .await
        .unwrap();
    if let Some(last) = last {
        digests.push(last.finish());
    }
    assert_eq!(before, digests);
    eprintln!("64 pages, incremental history rows: {:?}", start.elapsed());

    let start = Instant::now();
    let bundle = engine.export_pages("payloads", &all, &ctx).await.unwrap();
    let raw_bytes = bundle.files.iter().map(|f| f.content.len()).sum::<usize>();
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for file in bundle.files {
        writer
            .start_file(
                file.path,
                zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        writer.write_all(file.content.as_bytes()).unwrap();
    }
    let archive = writer.finish().unwrap().into_inner();
    let buffered = start.elapsed();
    let start = Instant::now();
    let streamed = engine
        .export_pages_zip("payloads", &all, &ctx)
        .await
        .unwrap();
    assert_eq!(archive, streamed);
    eprintln!(
        "ZIP {raw_bytes} rendered bytes: buffered {buffered:?}, streamed {:?}",
        start.elapsed()
    );

    benchmark_refresh_payloads(&store, &s, &ids).await;
    clean(&store, &ctx).await;
}

// Use the same large documents and evidence as the export test, with paired
// real store reads and writes. Timing excludes the fixture and parity reads.
async fn benchmark_refresh_payloads(store: &PgStore, s: &Schema<'_>, ids: &[String]) {
    use std::time::Instant;
    let bank = "payloads";
    for _ in 0..3 {
        let start = Instant::now();
        let mut plans = Vec::new();
        for id in ids {
            plans.push(
                store
                    .get_model_plan(s, bank, id, true)
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        let eager = start.elapsed();
        let now = hs_core::time::utc_now();
        let start = Instant::now();
        let mut schedules = Vec::new();
        for id in ids {
            let plan = store
                .get_automatic_model_plan(s, bank, id, now, 3600)
                .await
                .unwrap()
                .unwrap();
            let hs_store::AutomaticModelPlan::Deferred(schedule) = plan else {
                panic!("expected deferral")
            };
            schedules.push(schedule);
        }
        let deferred = start.elapsed();
        let start = Instant::now();
        let mut due_plans = Vec::new();
        for id in ids {
            let plan = store
                .get_automatic_model_plan(s, bank, id, now, 0)
                .await
                .unwrap()
                .unwrap();
            let hs_store::AutomaticModelPlan::Ready(plan) = plan else {
                panic!("expected full plan")
            };
            due_plans.push(plan);
        }
        let due = start.elapsed();
        let start = Instant::now();
        for (old, deferred_plan) in plans.iter().zip(&due_plans) {
            let decoded = store
                .get_model_plan_grounding(s, deferred_plan)
                .await
                .unwrap();
            assert_eq!(decoded, old.based_on);
        }
        let grounding = start.elapsed();
        for ((old, new), due) in plans.iter().zip(schedules).zip(due_plans) {
            assert_eq!(old.tags, new.tags);
            assert_eq!(old.trigger, new.trigger);
            assert_eq!(old.last_refreshed_at, new.last_refreshed_at);
            assert_eq!(old.content, due.content);
            assert!(due.based_on.is_none());
            assert_eq!(old.revision, due.revision);
        }
        eprintln!(
            "64 refresh planning reads: eager {eager:?}, deferred {deferred:?}, due without old grounding {due:?}, deferred grounding load {grounding:?}"
        );
        benchmark_noop_payloads(store, s, &plans).await;
    }
}

async fn benchmark_noop_payloads(store: &PgStore, s: &Schema<'_>, plans: &[hs_store::ModelPlan]) {
    use hs_store::{ModelMutation, ModelResponseMutation};
    use std::time::Instant;
    let bank = "payloads";
    let start = Instant::now();
    for plan in plans {
        let based_on = plan
            .based_on
            .as_ref()
            .and_then(serde_json::Value::as_object)
            .map_or_default(|groups| {
                groups
                    .iter()
                    .filter(|(_, v)| v.is_array())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect::<serde_json::Map<_, _>>()
            });
        let response = json!({"based_on":based_on,"outcome":"content_preserved_no_new_facts"});
        store
            .with_bank_commit(s, bank, async |tx| {
                PgStore::mutate_mental_model_in(
                    tx,
                    s,
                    plan,
                    ModelMutation {
                        reflect_response: Some(ModelResponseMutation::Replace(Some(response))),
                        ..Default::default()
                    },
                    false,
                    false,
                )
                .await?;
                Ok(())
            })
            .await
            .unwrap();
    }
    let old = start.elapsed();
    let start = Instant::now();
    for plan in plans {
        let response = json!({"outcome":"content_preserved_no_new_facts"});
        store
            .with_bank_commit(s, bank, async |tx| {
                PgStore::mutate_mental_model_in(
                    tx,
                    s,
                    plan,
                    ModelMutation {
                        reflect_response: Some(ModelResponseMutation::ReplaceKeepingGrounding(
                            response,
                        )),
                        ..Default::default()
                    },
                    false,
                    false,
                )
                .await?;
                Ok(())
            })
            .await
            .unwrap();
    }
    let patched = start.elapsed();
    for plan in plans {
        let model = store
            .get_mental_model(s, bank, &plan.id)
            .await
            .unwrap()
            .unwrap();
        let response = model.reflect_response.unwrap();
        assert_eq!(
            response["based_on"],
            plan.based_on.as_ref().unwrap().clone()
        );
        assert_eq!(response["outcome"], "content_preserved_no_new_facts");
    }
    eprintln!("64 no-op response writes: Rust round-trip {old:?}, SQL preservation {patched:?}");
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
#[allow(clippy::too_many_lines)] // Shared fixture verifies batching, legacy deduplication and discovery lock recovery.
async fn cron_batches_regular_and_full_refreshes_with_legacy_deduplication() {
    use sqlx::Connection;
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let all = TagFilter::default();
    let created = engine
        .create_mental_model("cron-batch", request("Template", "alpha"), &all, &ctx)
        .await
        .unwrap();
    let mut template = created.model;
    template.last_refreshed_at = "2024-01-01T00:00:00Z".parse().unwrap();
    template.trigger = json!({"refresh_cron":"* * * * *","fact_types":["world"]});
    store
        .with_bank_commit(&s, "cron-batch", async |tx| {
            PgStore::upsert_mental_model_in(tx, &s, &template, false).await?;
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "UPDATE {} SET serialization_key=NULL WHERE operation_id=$1",
                s.qualify("async_operations")
            )))
            .bind(created.operation_id)
            .execute(&mut **tx)
            .await
            .unwrap();
            for n in 0..132 {
                let mut model = template.clone();
                model.id = format!("cron-{n:03}");
                if n == 0 {
                    model.trigger["full_refresh_cron"] = json!("* * * * *");
                }
                if n == 131 {
                    model.tags = Some(vec!["beta".into()]);
                }
                PgStore::upsert_mental_model_in(tx, &s, &model, false).await?;
            }
            let mut unit = NewUnit::new("New in-scope fact".into(), FactType::World);
            unit.tags = vec!["alpha".into()];
            store
                .insert_facts_batch(tx, &s, "cron-batch", &[unit])
                .await?;
            Ok(())
        })
        .await
        .unwrap();
    let manual = engine
        .submit_mental_model_refresh(
            "cron-batch",
            &template.id,
            Some(hs_engine::mental_models::RefreshMode::Full),
            &all,
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(manual, created.operation_id);
    let now = hs_core::time::utc_now();
    assert_eq!(
        engine
            .reconcile_mental_model_refreshes_at(now, &ctx)
            .await
            .unwrap(),
        131
    );
    assert_eq!(
        engine
            .reconcile_mental_model_refreshes_at(now, &ctx)
            .await
            .unwrap(),
        0
    );
    let internal = ctx.derive(|ctx| {
        ctx.schema = None;
        ctx.internal = true;
    });
    assert_eq!(
        engine
            .reconcile_mental_model_refreshes_at(now, &internal)
            .await
            .unwrap(),
        0
    );
    let full: i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {} WHERE bank_id='cron-batch' AND operation_type='refresh_mental_model' AND task_payload->>'_mode'='full'",s.qualify("async_operations")))).fetch_one(store.pool()).await.unwrap();
    assert_eq!(full, 2);
    let global = store.mental_models_with_cron().await.unwrap();
    let discovered = global
        .iter()
        .filter(|row| row.bank.schema_name == s.as_str())
        .map(|row| row.mental_model_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(discovered, ["cron-131"]);
    // Global cron discovery skips a tenant whose table is locked by DDL.
    let mut conn = store.pool().acquire().await.unwrap();
    let mut tx = conn.begin().await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "LOCK TABLE {} IN ACCESS EXCLUSIVE MODE",
        s.qualify("mental_models")
    )))
    .execute(&mut *tx)
    .await
    .unwrap();
    let global = store.mental_models_with_cron().await.unwrap();
    assert!(!global.iter().any(|row| row.bank.schema_name == s.as_str()));
    tx.rollback().await.unwrap();
    drop(conn);
    store
        .with_bank_commit(&s, "cron-batch", async |tx| {
            assert!(matches!(
                PgStore::enqueue_mental_model_refresh_in(
                    tx,
                    &s,
                    "cron-batch",
                    &template.id,
                    Some("invalid"),
                    true
                )
                .await,
                Err(Error::BadRequest(_))
            ));
            assert!(matches!(
                PgStore::enqueue_mental_model_refresh_in(
                    tx,
                    &s,
                    "cron-batch",
                    "missing",
                    None,
                    true
                )
                .await,
                Err(Error::NotFound(_))
            ));
            let operation = PgStore::enqueue_mental_model_refresh_in(
                tx,
                &s,
                "cron-batch",
                &template.id,
                Some("delta"),
                true,
            )
            .await?;
            assert_eq!(operation, manual);
            Ok(())
        })
        .await
        .unwrap();
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
#[allow(clippy::too_many_lines)] // A shared fixture checks snapshot visibility, scope and export budgets.
async fn export_tree_and_documents_share_the_snapshot() {
    use hs_store::{ExportRow, PageExportQuery};
    let (engine, store, ctx) = fixture().await;
    let schema = Schema::from_context(&ctx).unwrap();
    let scope = TagFilter::default();
    let mut model = request("Original", "alpha");
    model.content = "Original body.".into();
    let page = engine
        .create_page(
            "shared-export",
            CreatePage {
                model,
                parent_id: None,
                managed: false,
            },
            &scope,
            &ctx,
        )
        .await
        .unwrap();
    let (mut tx, tree) = store
        .page_export_snapshot(&schema, "shared-export")
        .await
        .unwrap();
    assert_eq!(tree[0].node.name, "Original");
    engine
        .update_page_node(
            "shared-export",
            &page.node.id,
            &PageNodePatch {
                model: MentalModelPatch {
                    name: Some("Renamed".into()),
                    content: Some("Changed body.".into()),
                    ..Default::default()
                },
                parent: PageParent::Keep,
            },
            &scope,
            &ctx,
        )
        .await
        .unwrap()
        .unwrap();
    let ids = [page.model.id];
    let contents = PgStore::fold_export_rows_prepared_in(
        &mut tx,
        &schema,
        "shared-export",
        &PageExportQuery {
            ids: &ids,
            tags: &scope,
            max_history_bytes: 1024,
        },
        &ctx,
        Vec::new(),
        |state, index| {
            assert_eq!(index.len(), 1);
            Ok((state, 1024))
        },
        |mut state, row| async move {
            match row {
                ExportRow::Page { model, .. } => state.push((model.name, model.content)),
                ExportRow::History { .. } => {
                    panic!("History created after snapshot must be invisible")
                }
            }
            Ok((state, 1024))
        },
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    assert_eq!(
        contents,
        vec![("Original".to_owned(), "Original body.\n".to_owned())]
    );
    let current = engine
        .export_pages("shared-export", &scope, &ctx)
        .await
        .unwrap();
    assert!(
        current
            .files
            .iter()
            .any(|file| file.content.contains("Changed body."))
    );
    let alpha = TagFilter {
        tags: vec!["alpha".into()],
        mode: TagsMatch::Any,
        groups: Vec::new(),
    };
    let beta = TagFilter {
        tags: vec!["beta".into()],
        ..alpha.clone()
    };
    assert_eq!(
        engine
            .page_tree("shared-export", &scope, Some(&alpha), &ctx)
            .await
            .unwrap()
            .len(),
        1
    );
    assert!(
        engine
            .page_tree("shared-export", &scope, Some(&beta), &ctx)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        engine.export_pages("missing-bank", &scope, &ctx).await,
        Err(Error::NotFound(_))
    ));
    for maximum in [1, 32] {
        let query = PageExportQuery {
            ids: &ids,
            tags: &scope,
            max_history_bytes: maximum,
        };
        assert!(matches!(
            store
                .fold_export_pages(&schema, "shared-export", &query, &ctx, (), |(), _| async {
                    Ok(((), maximum))
                })
                .await,
            Err(Error::BadRequest(_))
        ));
    }
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
#[allow(clippy::too_many_lines)] // Keep successive callers, trace identity, and reauthorization in one scenario.
async fn queued_model_refresh_keeps_caller_scope_and_coalesces_equivalent_requests() {
    use hs_core::types::{TagGroup, TagResolution};
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let scope = scope("private:a");
    let caller = ctx.derive(|ctx| {
        ctx.tenant_id = Some("first-user".into());
        ctx.api_key_id = Some("first-key".into());
        ctx.traceparent = Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".into());
        ctx.tag_scope = vec![TagGroup::Leaf {
            tags: scope.tags.clone(),
            r#match: scope.mode,
            resolve: TagResolution::Exact,
        }]
        .into();
        ctx.write_tag_scope = Some(vec!["private:a".into()].into());
    });
    let trusted = TagFilter {
        groups: caller.tag_scope.to_vec(),
        ..Default::default()
    };
    let created = engine
        .create_mental_model("scoped", request("Scoped", "private:a"), &trusted, &caller)
        .await
        .unwrap();
    let bank_identity = store
        .get_bank_identity(&s, "scoped")
        .await
        .unwrap()
        .unwrap();
    let later = caller.derive(|ctx| {
        ctx.traceparent = Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b8-01".into());
        ctx.trace_bank_identity = Some(("scoped".into(), bank_identity));
    });
    let folded = engine
        .submit_mental_model_refresh("scoped", &created.model.id, None, &trusted, &later)
        .await
        .unwrap();
    assert_eq!(folded, created.operation_id);
    let other = caller.derive(|ctx| ctx.api_key_id = Some("second-key".into()));
    let other_id = engine
        .submit_mental_model_refresh("scoped", &created.model.id, None, &trusted, &other)
        .await
        .unwrap();
    assert_ne!(other_id, created.operation_id);
    let automatic = store
        .with_bank_commit(&s, "scoped", async |tx| {
            PgStore::enqueue_mental_model_refresh_in(
                tx,
                &s,
                "scoped",
                &created.model.id,
                None,
                false,
            )
            .await
        })
        .await
        .unwrap();
    assert_ne!(automatic, created.operation_id);
    assert_ne!(automatic, other_id);
    let first = store
        .get_operation(&s, "scoped", created.operation_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        first.task_payload.as_ref().unwrap()["_api_key_id"],
        "first-key"
    );
    assert_eq!(
        first.task_payload.as_ref().unwrap()["_tag_scope"],
        json!(&*caller.tag_scope)
    );
    assert_eq!(
        first.task_payload.as_ref().unwrap()["_write_tag_scope"],
        json!(["private:a"])
    );
    assert_eq!(
        first.task_payload.as_ref().unwrap()["_traceparent"],
        json!(caller.traceparent)
    );
    // A model can change before the worker obtains its claim. Persisted
    // authorization must be checked against the freshly loaded plan.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET tags=ARRAY['private:b']::varchar[] WHERE bank_id='scoped' AND id=$1",
        s.qualify("mental_models")
    )))
    .bind(&created.model.id)
    .execute(store.pool())
    .await
    .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(job.operation_id, first.operation_id);
    let worker = RequestContext::internal(s.as_str());
    assert!(matches!(
        engine
            .run_queued_mental_model_refresh("scoped", &job, &worker)
            .await,
        Err(Error::Forbidden(_) | Error::NotFound(_))
    ));
    let after = store
        .get_mental_model(&s, "scoped", &created.model.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(after.content, created.model.content);
    clean(&store, &ctx).await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn queued_refresh_rechecks_persisted_read_scope() {
    use hs_core::types::{TagGroup, TagResolution};
    let (engine, store, ctx) = fixture().await;
    let s = Schema::from_context(&ctx).unwrap();
    let caller = ctx.derive(|ctx| {
        ctx.tag_scope = vec![TagGroup::Leaf {
            tags: vec!["private:a".into()],
            r#match: TagsMatch::AllStrict,
            resolve: TagResolution::Exact,
        }]
        .into();
    });
    let filter = TagFilter {
        groups: caller.tag_scope.to_vec(),
        ..Default::default()
    };
    let created = engine
        .create_mental_model("scoped", request("Scoped", "private:a"), &filter, &caller)
        .await
        .unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .remove(0);
    assert_eq!(job.operation_id, created.operation_id);
    let worker = RequestContext::internal(s.as_str());
    // Remove the persisted grounding restriction while the task is pending.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET trigger=trigger-'scope_tag_groups' WHERE bank_id='scoped' AND id=$1",
        s.qualify("mental_models")
    )))
    .bind(&created.model.id)
    .execute(store.pool())
    .await
    .unwrap();
    assert!(matches!(
        engine
            .run_queued_mental_model_refresh("scoped", &job, &worker)
            .await,
        Err(Error::Forbidden(_))
    ));
    // A read-only restriction must also reject a now invisible model.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET tags=ARRAY['private:b']::varchar[] WHERE bank_id='scoped' AND id=$1",
        s.qualify("mental_models")
    )))
    .bind(&created.model.id)
    .execute(store.pool())
    .await
    .unwrap();
    assert!(matches!(
        engine
            .run_queued_mental_model_refresh("scoped", &job, &worker)
            .await,
        Err(Error::NotFound(_))
    ));
    clean(&store, &ctx).await;
}

struct ScopedPolicy(std::sync::atomic::AtomicUsize);
#[async_trait::async_trait]
impl hs_engine::ext::OperationValidator for ScopedPolicy {
    async fn validate_bank_write(
        &self,
        access: hs_engine::ext::BankAccess<'_>,
    ) -> hs_engine::ext::Validation {
        if access.ctx.internal
            && access.ctx.user_initiated
            && access.ctx.api_key_id.as_deref() == Some("revoked")
        {
            return hs_engine::ext::Validation::reject("Caller write permission revoked");
        }
        hs_engine::ext::Validation::Accept
    }

    async fn resolve_scopes(
        &self,
        access: hs_engine::ext::BankAccess<'_>,
    ) -> Result<(Option<Vec<hs_core::types::TagGroup>>, Option<Vec<String>>)> {
        use hs_core::types::{TagGroup, TagResolution};
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let tag = format!("{}:{}", access.bank, access.operation);
        Ok((
            Some(vec![TagGroup::Leaf {
                tags: vec![tag.clone()],
                r#match: TagsMatch::AllStrict,
                resolve: if access.bank == "fuzzy" {
                    TagResolution::Fuzzy
                } else {
                    TagResolution::Exact
                },
            }]),
            Some(vec![tag]),
        ))
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn resolved_access_tracks_bank_operation_and_identity() {
    use std::sync::atomic::Ordering;
    let (_, store, ctx) = fixture().await;
    let policy = Arc::new(ScopedPolicy(std::sync::atomic::AtomicUsize::new(0)));
    let config = Arc::new(HindsightConfig {
        database_schema: ctx.schema.clone().unwrap(),
        ..serde_json::from_value(json!({"llm":{"provider":"none"}})).unwrap()
    });
    let engine = MemoryEngine::with_extensions(
        store.clone(),
        config,
        Arc::new(EmbeddingFixture),
        hs_engine::ext::ExtensionSet {
            validator: Some(policy.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ctx.clone();
    engine
        .resolve_access("first", "retain", &mut context)
        .await
        .unwrap();
    engine
        .resolve_access("first", "retain", &mut context)
        .await
        .unwrap();
    assert_eq!(policy.0.load(Ordering::SeqCst), 1);
    let mut child = context.derive(|ctx| ctx.sub_operation = true);
    engine
        .resolve_access("first", "recall", &mut child)
        .await
        .unwrap();
    assert_eq!(policy.0.load(Ordering::SeqCst), 1);
    assert_eq!(child.tag_scope, context.tag_scope);
    engine
        .resolve_access("second", "retain", &mut context)
        .await
        .unwrap();
    assert!(hs_core::scopes::check_write_tags(&context, &["first:retain".into()]).is_err());
    assert!(hs_core::scopes::check_write_tags(&context, &["second:retain".into()]).is_ok());
    engine
        .resolve_access("second", "recall", &mut context)
        .await
        .unwrap();
    assert!(hs_core::scopes::check_write_tags(&context, &["second:recall".into()]).is_ok());
    context.api_key_id = Some("new-key".into());
    engine
        .resolve_access("second", "recall", &mut context)
        .await
        .unwrap();
    assert_eq!(policy.0.load(Ordering::SeqCst), 4);
    Arc::make_mut(&mut context.extra_headers).insert("permission".into(), "changed".into());
    engine
        .resolve_access("second", "recall", &mut context)
        .await
        .unwrap();
    assert_eq!(policy.0.load(Ordering::SeqCst), 5);
    assert!(matches!(
        engine.resolve_access("fuzzy", "recall", &mut context).await,
        Err(Error::BadRequest(_))
    ));
    assert!(hs_core::scopes::check_write_tags(&context, &["second:recall".into()]).is_ok());
    let caller = ctx.derive(|ctx| ctx.api_key_id = Some("revoked".into()));
    let created = engine
        .create_mental_model(
            "policy",
            request("Scoped", "private:a"),
            &TagFilter::default(),
            &caller,
        )
        .await
        .unwrap();
    let s = Schema::from_context(&ctx).unwrap();
    let job = store
        .claim_batch(&s, "worker", &["refresh_mental_model".into()], 1)
        .await
        .unwrap()
        .remove(0);
    assert_eq!(job.operation_id, created.operation_id);
    assert!(matches!(
        engine
            .run_queued_mental_model_refresh("policy", &job, &RequestContext::internal(s.as_str()))
            .await,
        Err(Error::Rejected { status: 403, .. })
    ));
    clean(&store, &ctx).await;
}
