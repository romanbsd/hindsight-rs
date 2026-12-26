mod common;

use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode},
};
use hs_core::{QueuedAuthorization, RequestContext, WorkerClaim};
use hs_engine::ext::{BankAccess, ExtensionSet, OperationValidator, Validation};
use hs_store::{OperationOutcome, Schema};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;
use uuid::Uuid;

const BASE: &str = "/v1/default/banks";
const PYTHON_ARCHIVE: &[u8] = include_bytes!("fixtures/transfer_v1_python.zip");

async fn submit_zip(f: &common::Fixture, path: &str, archive: &[u8]) -> (StatusCode, Value) {
    let boundary = "hindsight-transfer-fixture";
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"transfer.zip\"\r\nContent-Type: application/zip\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(archive);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let response = f
        .router
        .clone()
        .oneshot(
            Request::post(path)
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap())
}

async fn run_job(f: &common::Fixture, bank: &str, kind: &str, submitted: &Value) -> Value {
    let id = serde_json::from_value::<Uuid>(submitted["operation_id"].clone()).unwrap();
    assert_eq!(submitted["status"], "pending");
    let schema = Schema::new(&f.schema).unwrap();
    let operations = f
        .store
        .claim_batch(&schema, "transfer-fixture", &[kind.into()], 1)
        .await
        .unwrap();
    assert_eq!(operations.len(), 1);
    let operation = &operations[0];
    assert_eq!(operation.operation_id, id);
    let claim = WorkerClaim::from_operation(operation).unwrap();
    let ctx = RequestContext {
        schema: Some(f.schema.clone()),
        worker_claim: Some(claim.clone()),
        ..Default::default()
    };
    let ctx = QueuedAuthorization::worker_context(operation.task_payload.as_ref(), &ctx, id, true)
        .unwrap();
    let result = f
        .engine
        .run_queued_transfer(bank, operation, &ctx)
        .await
        .unwrap();
    assert!(
        f.store
            .finish_owned_claim(
                &schema,
                bank,
                &claim,
                OperationOutcome::Completed(result.clone()),
                serde_json::Map::default()
            )
            .await
            .unwrap()
    );
    let (_, operation, _) = f
        .request(Method::GET, &format!("{BASE}/{bank}/operations/{id}"), None)
        .await;
    assert_eq!(operation["status"], "completed");
    Value::Object(result)
}

async fn post(f: &common::Fixture, path: &str, body: Option<Value>, status: StatusCode) -> Value {
    let (actual, value, _) = f.request(Method::POST, path, body).await;
    assert_eq!(actual, status, "{path}: {value}");
    value
}

async fn download(f: &common::Fixture, export: &Value) -> Vec<u8> {
    let response = f
        .router
        .clone()
        .oneshot(
            Request::get(export["download_url"].as_str().unwrap())
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "application/zip");
    assert!(
        response.headers()["content-disposition"]
            .to_str()
            .unwrap()
            .contains(export["filename"].as_str().unwrap())
    );
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    assert!(bytes.starts_with(b"PK"));
    bytes.to_vec()
}

async fn assert_facts(f: &common::Fixture, bank: &str) {
    let schema = Schema::new(&f.schema).unwrap();
    let doc = f
        .store
        .get_document(&schema, bank, "from_python")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        doc.created_at,
        "2025-01-01T00:00:00Z".parse::<jiff::Timestamp>().unwrap()
    );
    assert_eq!(
        doc.original_text.as_deref(),
        Some("Alice likes tea. She brews it.")
    );
    let rows = f
        .store
        .retained_units(&schema, bank, "from_python")
        .await
        .unwrap();
    assert_eq!(rows.len(), 2);
    let units = f
        .store
        .get_units(
            &schema,
            bank,
            &rows.iter().map(|row| row.id).collect::<Vec<_>>(),
        )
        .await
        .unwrap();
    assert!(
        units
            .iter()
            .all(|unit| unit.embedding.as_ref().unwrap().as_slice() == [1.0, 0.0, 0.0])
    );
    let unit_table = schema.qualify("memory_units");
    let (observations, proof): (i64, i64) = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT count(*),SUM(cardinality(source_memory_ids)) FROM {unit_table} WHERE bank_id=$1 AND fact_type='observation'"
    ))).bind(bank).fetch_one(f.store.pool()).await.unwrap();
    assert_eq!((observations, proof), (1, 2));
    let causal = sqlx::query_scalar::<_, i64>(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {} l JOIN {unit_table} m ON m.id=l.from_unit_id WHERE l.bank_id=$1 AND l.link_type='caused_by' AND m.document_id='from_python'",
        schema.qualify("memory_links")
    )))
    .bind(bank)
    .fetch_one(f.store.pool())
    .await
    .unwrap();
    assert_eq!(causal, 1);
}

async fn assert_selected_export(f: &common::Fixture, bank: &str, other_document: &str) {
    let schema = Schema::new(&f.schema).unwrap();
    let selected = f
        .store
        .retained_units(&schema, bank, "from_python")
        .await
        .unwrap();
    let other = f
        .store
        .retained_units(&schema, bank, other_document)
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(bank_id,text,fact_type,source_memory_ids) VALUES($1,'cross-document observation','observation',$2)",
        schema.qualify("memory_units")
    ))).bind(bank).bind(vec![selected[0].id,other[0].id]).execute(f.store.pool()).await.unwrap();
    let mut selection = hs_store::transfer::ExportSelection {
        document_ids: Some(vec!["from_python".into()]),
        scope: None,
        observations: true,
        knowledge_base: false,
    };
    let rows = f
        .store
        .export_transfer(&schema, bank, &selection)
        .await
        .unwrap();
    assert_eq!(rows.documents.len(), 1);
    assert_eq!(rows.documents[0].id, "from_python");
    assert_eq!(rows.documents[0].facts.len(), 2);
    assert_eq!(
        rows.documents[0]
            .facts
            .iter()
            .flat_map(|fact| &fact.causal_relations)
            .filter(|relation| relation.relation_type == hs_core::types::LinkType::CausedBy)
            .count(),
        1
    );
    assert_eq!(rows.observations.len(), 1);
    assert_eq!(rows.observations[0].sources.len(), 2);
    assert!(
        rows.observations[0]
            .sources
            .iter()
            .all(|source| source.document_id == "from_python")
    );
    let all = f
        .store
        .export_transfer(
            &schema,
            bank,
            &hs_store::transfer::ExportSelection {
                document_ids: None,
                ..selection.clone()
            },
        )
        .await
        .unwrap();
    let full_document = all
        .documents
        .iter()
        .find(|doc| doc.id == "from_python")
        .unwrap();
    assert_eq!(
        serde_json::to_value(&rows.documents[0]).unwrap(),
        serde_json::to_value(full_document).unwrap()
    );
    assert!(
        all.observations
            .iter()
            .any(|observation| observation.text == "cross-document observation")
    );
    selection.document_ids = Some(vec!["missing-document".into()]);
    let empty = f
        .store
        .export_transfer(&schema, bank, &selection)
        .await
        .unwrap();
    assert!(empty.documents.is_empty());
    assert!(empty.observations.is_empty());
}

const TRANSFER_ATTACHMENTS: [(&str, &[u8]); 2] = [
    (
        "b1f51a511f1da0cd348b8f8598db32e61cb963e5fc69e2b41485bf99590ed75a",
        b"red",
    ),
    (
        "16477688c0e00699c6cfa4497a3612d7e83c532062b64b250fed8908128ed548",
        b"blue",
    ),
];

async fn seed_carried_data(f: &common::Fixture, s: &Schema<'_>, bank: &str) {
    hs_store::bank_commit!(f.store, s, bank, async |tx| {
        let records: Vec<_> = TRANSFER_ATTACHMENTS.iter().map(|(hash, bytes)| hs_store::StoredAttachment {
            bank_id: bank.into(), document_id: "from_python".into(), attachment_hash: (*hash).into(),
            short_id: hash[..12].into(), storage_key: hs_engine::files::attachment_key(s,bank,"from_python",hash),
            media_type: "text/plain".into(), byte_size: i64::try_from(bytes.len()).unwrap(), kind: "file".into(), filename: None,
        }).collect();
        let pending: Vec<_> = records.iter().zip(TRANSFER_ATTACHMENTS).map(|(record,(_,bytes))|(record,bytes)).collect();
        hs_store::PgStore::ensure_native_attachments_in(tx,s,&pending).await?;
        let entities=s.qualify("entities");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {} (bank_id,entity_id) SELECT $1,id FROM {entities} WHERE bank_id=$1 ON CONFLICT DO NOTHING",s.qualify("entity_maintenance_queue"))))
            .bind(bank).execute(&mut **tx).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {} (bank_id,document_id,text,entity_ids) SELECT $1,'from_python','archived '||i,ARRAY(SELECT id FROM {entities} WHERE bank_id=$1 ORDER BY id) FROM generate_series(1,2) i",s.qualify("invalidated_memory_units"))))
            .bind(bank).execute(&mut **tx).await.unwrap();
        Ok(())
    }).await.unwrap();
}

async fn assert_carried_data(f: &common::Fixture, s: &Schema<'_>, bank: &str) {
    let rows = f
        .store
        .document_attachments(s, bank, "from_python")
        .await
        .unwrap();
    assert_eq!(rows.len(), 2);
    for (hash, bytes) in TRANSFER_ATTACHMENTS {
        let row = rows.iter().find(|row| row.attachment_hash == hash).unwrap();
        assert_eq!(
            row.storage_key,
            hs_engine::files::attachment_key(s, bank, "from_python", hash)
        );
        assert_eq!(
            f.store
                .get_file(s, &row.storage_key)
                .await
                .unwrap()
                .as_deref(),
            Some(bytes)
        );
    }
    let entities = s.qualify("entities");
    let queue: Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT e.canonical_name FROM {} q JOIN {entities} e ON e.bank_id=q.bank_id AND e.id=q.entity_id WHERE q.bank_id=$1 ORDER BY e.canonical_name",s.qualify("entity_maintenance_queue"))))
        .bind(bank).fetch_all(f.store.pool()).await.unwrap();
    assert_eq!(queue, ["Alice", "tea"]);
    let archived:Vec<(String,Vec<String>)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT a.text,ARRAY(SELECT e.canonical_name FROM {entities} e WHERE e.bank_id=a.bank_id AND e.id=ANY(a.entity_ids) ORDER BY e.canonical_name) FROM {} a WHERE a.bank_id=$1 ORDER BY a.text",s.qualify("invalidated_memory_units"))))
        .bind(bank).fetch_all(f.store.pool()).await.unwrap();
    assert_eq!(
        archived,
        vec![
            ("archived 1".into(), queue.clone()),
            ("archived 2".into(), queue)
        ]
    );
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // Exercise the complete dependent transfer flow against one isolated bank.
async fn python_document_roundtrip_conflicts_and_bank_operations() {
    let f = common::fixture().await;
    let source = "transfer-source";
    let path = format!("{BASE}/{source}/document-transfer");
    let (status, submitted) = submit_zip(&f, &path, PYTHON_ARCHIVE).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{submitted}");
    common::validate_schema("DocumentImportSubmitResponse", &submitted);
    let receipt = run_job(&f, source, "import_documents", &submitted).await;
    assert_eq!(receipt["documents_imported"], 1);
    assert_eq!(receipt["facts_imported"], 2);
    assert_eq!(receipt["observations_imported"], 1);
    assert_facts(&f, source).await;

    let (status, skipped) = submit_zip(&f, &path, PYTHON_ARCHIVE).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{skipped}");
    let receipt = run_job(&f, source, "import_documents", &skipped).await;
    assert_eq!(receipt["documents_skipped"], 1);

    let exported = post(
        &f,
        &format!("{path}/export?include_observations=true"),
        None,
        StatusCode::ACCEPTED,
    )
    .await;
    common::validate_schema("DocumentExportSubmitResponse", &exported);
    let result = run_job(&f, source, "export_documents", &exported).await;
    assert_eq!(result["filename"], format!("{source}-documents.zip"));
    assert!(result["byte_size"].as_u64().unwrap() > 0);
    let archive = download(&f, &result).await;
    let copy = "transfer-copy";
    let (status, imported) =
        submit_zip(&f, &format!("{BASE}/{copy}/document-transfer"), &archive).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{imported}");
    run_job(&f, copy, "import_documents", &imported).await;
    assert_facts(&f, copy).await;

    let copy_path = format!("{BASE}/{copy}/document-transfer");
    let (status, replaced) = submit_zip(
        &f,
        &format!("{copy_path}?on_conflict=replace"),
        PYTHON_ARCHIVE,
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{replaced}");
    assert_eq!(
        run_job(&f, copy, "import_documents", &replaced).await["documents_imported"],
        1
    );
    assert_facts(&f, copy).await;
    let (status, reidentified) = submit_zip(
        &f,
        &format!("{copy_path}?on_conflict=new-id"),
        PYTHON_ARCHIVE,
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{reidentified}");
    let receipt = run_job(&f, copy, "import_documents", &reidentified).await;
    let new_id = receipt["remapped_document_ids"]["from_python"]
        .as_str()
        .unwrap();
    assert_ne!(new_id, "from_python");
    let schema = Schema::new(&f.schema).unwrap();
    assert_eq!(
        f.store
            .get_document(&schema, copy, new_id)
            .await
            .unwrap()
            .unwrap()
            .created_at,
        "2025-01-01T00:00:00Z".parse::<jiff::Timestamp>().unwrap()
    );
    assert_selected_export(&f, copy, new_id).await;

    let template = json!({
        "version":"1",
        "bank":{"retain_extraction_mode":"chunks"},
        "mental_models":[{"id":"tea-model","name":"Tea notes","source_query":"What tea does Alice like?","max_tokens":512}],
        "directives":[{"name":"rule","content":"Use direct prose","priority":2}]
    });
    let result = post(
        &f,
        &format!("{BASE}/{source}/import"),
        Some(template.clone()),
        StatusCode::OK,
    )
    .await;
    common::validate_schema("BankTemplateImportResponse", &result);
    assert_eq!(result["directives_created"], json!(["rule"]));
    assert_eq!(result["mental_models_created"], json!(["tea-model"]));
    assert_eq!(result["config_applied"], true);
    assert_eq!(result["operation_ids"].as_array().unwrap().len(), 1);
    let (status, manifest, _) = f
        .request(Method::GET, &format!("{BASE}/{source}/export"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{manifest}");
    common::validate_schema("BankTemplateManifest", &manifest);
    assert_eq!(manifest["directives"][0]["name"], "rule");
    assert_eq!(manifest["mental_models"][0]["id"], "tea-model");
    assert_eq!(manifest["bank"]["retain_extraction_mode"], "chunks");
    let second = post(
        &f,
        &format!("{BASE}/{source}/import"),
        Some(template),
        StatusCode::OK,
    )
    .await;
    assert_eq!(second["directives_created"], json!([]));
    assert_eq!(second["mental_models_updated"], json!([]));
    assert_eq!(second["operation_ids"], json!([]));
    let model_created: jiff::Timestamp = "2025-02-03T04:05:06.123456Z".parse().unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET created_at=$3::text::timestamptz WHERE bank_id=$1 AND id=$2",
        schema.qualify("mental_models")
    )))
    .bind(source)
    .bind("tea-model")
    .bind(model_created.to_string())
    .execute(f.store.pool())
    .await
    .unwrap();
    let submitted = post(
        &f,
        &format!("{path}/export?include_knowledge_base=true"),
        None,
        StatusCode::ACCEPTED,
    )
    .await;
    let result = run_job(&f, source, "export_documents", &submitted).await;
    let knowledge = download(&f, &result).await;
    let (status, submitted) = submit_zip(&f, &path, &knowledge).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let receipt = run_job(&f, source, "import_documents", &submitted).await;
    assert_eq!(receipt["documents_skipped"], 1);
    assert_eq!(receipt["mental_models_imported"], 0);
    assert_eq!(
        f.store
            .get_mental_model(&schema, source, "tea-model")
            .await
            .unwrap()
            .unwrap()
            .created_at,
        model_created
    );
    seed_carried_data(&f, &schema, source).await;
    let clone = "transfer-clone";
    let submitted = post(
        &f,
        &format!("{BASE}/{source}/clone?target_bank_id={clone}"),
        None,
        StatusCode::ACCEPTED,
    )
    .await;
    common::validate_schema("BankTransferSubmitResponse", &submitted);
    let receipt = run_job(&f, source, "clone_bank", &submitted).await;
    assert_eq!(receipt["target_bank_id"], clone);
    assert!(receipt["archive_byte_size"].as_u64().unwrap() > 0);
    assert_eq!(receipt["directives_imported"], 1);
    assert_eq!(receipt["mental_models_imported"], 1);
    assert_facts(&f, clone).await;
    assert_eq!(receipt["attachments_imported"], 2);
    assert_carried_data(&f, &schema, clone).await;
    assert_eq!(
        f.store
            .get_mental_model(&schema, clone, "tea-model")
            .await
            .unwrap()
            .unwrap()
            .created_at,
        model_created
    );

    let submitted = post(
        &f,
        &format!("{BASE}/{source}/transfer/export"),
        None,
        StatusCode::ACCEPTED,
    )
    .await;
    let exported = run_job(&f, source, "export_bank", &submitted).await;
    assert_eq!(exported["filename"], format!("{source}-bank.zip"));
    let bank_archive = download(&f, &exported).await;
    let restored = "transfer-restored";
    let (status, imported) = submit_zip(
        &f,
        &format!("{BASE}/{source}/transfer/import?target_bank_id={restored}"),
        &bank_archive,
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{imported}");
    let receipt = run_job(&f, source, "import_bank", &imported).await;
    assert_eq!(receipt["target_bank_id"], restored);
    assert_eq!(receipt["directives_imported"], 1);
    assert_eq!(receipt["mental_models_imported"], 1);
    assert_facts(&f, restored).await;
    assert_eq!(receipt["attachments_imported"], 2);
    assert_carried_data(&f, &schema, restored).await;
    assert_eq!(
        f.store
            .get_mental_model(&schema, restored, "tea-model")
            .await
            .unwrap()
            .unwrap()
            .created_at,
        model_created
    );

    let id = submitted["operation_id"].as_str().unwrap();
    let (status, response, _) = f
        .request(
            Method::DELETE,
            &format!("{BASE}/{source}/operations/{id}/delete"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let (status, _, _) = f
        .request(
            Method::GET,
            exported["download_url"].as_str().unwrap(),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(
        f.store
            .get_file(
                &Schema::new(&f.schema).unwrap(),
                exported["storage_key"].as_str().unwrap()
            )
            .await
            .unwrap()
            .is_none()
    );
    f.cleanup().await;
}

struct DenyImport;
#[async_trait::async_trait]
impl OperationValidator for DenyImport {
    async fn validate_import(&self, access: BankAccess<'_>, docs: &[(&str, &str)]) -> Validation {
        assert_eq!(access.bank, "denied");
        assert_eq!(docs, [("from_python", "Alice likes tea. She brews it.")]);
        Validation::reject("Import fixture denied")
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn import_validator_precedes_archive_and_bank_persistence() {
    let f = common::fixture_with_extensions(
        |_| {},
        ExtensionSet {
            validator: Some(Arc::new(DenyImport)),
            ..Default::default()
        },
    )
    .await;
    let (status, body) = submit_zip(
        &f,
        &format!("{BASE}/denied/document-transfer"),
        PYTHON_ARCHIVE,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let schema = Schema::new(&f.schema).unwrap();
    assert!(f.store.get_bank(&schema, "denied").await.unwrap().is_none());
    f.cleanup().await;
}

struct DeleteDuringEmbedding {
    store: Arc<hs_store::PgStore>,
    schema: String,
}
struct DeleteModelDuringEmbedding {
    store: Arc<hs_store::PgStore>,
    schema: String,
    bank: String,
    id: String,
}
#[derive(Default)]
struct ControlledEmbedder {
    calls: std::sync::Mutex<Vec<usize>>,
    delete: std::sync::Mutex<Option<DeleteDuringEmbedding>>,
    delete_model: std::sync::Mutex<Option<DeleteModelDuringEmbedding>>,
}
#[async_trait::async_trait]
impl hs_models::embed::Embedder for ControlledEmbedder {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> hs_core::Result<Vec<Vec<f32>>> {
        self.calls.lock().unwrap().push(texts.len());
        let action = self.delete.lock().unwrap().take();
        if let Some(action) = action {
            let schema = Schema::new(&action.schema)?;
            // The embedder's Send future cannot call the local transaction adapter;
            // remove the fixture observation and document in one SQL transaction.
            let mut tx = action
                .store
                .pool()
                .begin()
                .await
                .map_err(anyhow::Error::from)?;
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE bank_id='transfer-race' AND fact_type='observation'",
                schema.qualify("memory_units")
            )))
            .execute(&mut *tx)
            .await
            .map_err(anyhow::Error::from)?;
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE bank_id='transfer-race' AND id='from_python'",
                schema.qualify("documents")
            )))
            .execute(&mut *tx)
            .await
            .map_err(anyhow::Error::from)?;
            tx.commit().await.map_err(anyhow::Error::from)?;
        }
        let model = self.delete_model.lock().unwrap().take();
        if let Some(model) = model {
            let schema = Schema::new(&model.schema)?;
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
                schema.qualify("mental_models")
            )))
            .bind(&model.bank)
            .bind(&model.id)
            .execute(model.store.pool())
            .await
            .map_err(anyhow::Error::from)?;
        }
        Ok(vec![vec![1., 0., 0.]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> hs_core::Result<Vec<f32>> {
        Ok(vec![1., 0., 0.])
    }
    fn describe(&self) -> hs_models::embed::ProviderInfo {
        hs_models::embed::ProviderInfo {
            provider: "fixture",
            model: "controlled".into(),
            dimension: 3,
        }
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn skip_preflight_avoids_fact_embeddings_and_replans_a_deleted_document() {
    let embedder = Arc::new(ControlledEmbedder::default());
    let f = common::fixture_with_embedder(|_| {}, ExtensionSet::default(), embedder.clone()).await;
    let bank = "transfer-race";
    let path = format!("{BASE}/{bank}/document-transfer");
    let (status, submitted) = submit_zip(&f, &path, PYTHON_ARCHIVE).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(
        run_job(&f, bank, "import_documents", &submitted).await["facts_imported"],
        2
    );
    assert_eq!(*embedder.calls.lock().unwrap(), vec![2, 1]);
    embedder.calls.lock().unwrap().clear();

    let (status, submitted) = submit_zip(&f, &path, PYTHON_ARCHIVE).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let receipt = run_job(&f, bank, "import_documents", &submitted).await;
    assert_eq!(receipt["documents_skipped"], 1);
    assert_eq!(receipt["observations_skipped"], 1);
    assert!(embedder.calls.lock().unwrap().is_empty());
    embedder.calls.lock().unwrap().clear();

    *embedder.delete.lock().unwrap() = Some(DeleteDuringEmbedding {
        store: f.store.clone(),
        schema: f.schema.clone(),
    });
    let (status, submitted) =
        submit_zip(&f, &path, include_bytes!("fixtures/transfer_v1_race.zip")).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let receipt = run_job(&f, bank, "import_documents", &submitted).await;
    assert_eq!(receipt["documents_imported"], 2);
    assert_eq!(receipt["facts_imported"], 4);
    assert_eq!(receipt["observations_imported"], 1);
    assert_eq!(*embedder.calls.lock().unwrap(), vec![2, 2, 1]);
    assert_facts(&f, bank).await;
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn skipped_model_is_embedded_if_identity_disappears_before_commit() {
    let provider = Arc::new(ControlledEmbedder::default());
    let f = common::fixture_with_embedder(|_| {}, ExtensionSet::default(), provider.clone()).await;
    let s = Schema::new(&f.schema).unwrap();
    let models = s.qualify("mental_models");
    for bank in ["model-source", "model-target"] {
        f.store
            .ensure_bank(&s, bank, &hs_store::BankDefaults::default())
            .await
            .unwrap();
    }
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {models}(bank_id,id,name,source_query,content,subtype,created_at) VALUES('model-source','first','First','query','archive first','pinned','2025-01-01'),('model-source','second','Second','query','archive second','pinned','2025-01-02'),('model-target','first','Existing','query','existing','pinned',now())"))).execute(f.store.pool()).await.unwrap();
    let submitted = post(
        &f,
        &format!("{BASE}/model-source/document-transfer/export?include_knowledge_base=true"),
        None,
        StatusCode::ACCEPTED,
    )
    .await;
    let archive = download(
        &f,
        &run_job(&f, "model-source", "export_documents", &submitted).await,
    )
    .await;
    *provider.delete_model.lock().unwrap() = Some(DeleteModelDuringEmbedding {
        store: f.store.clone(),
        schema: f.schema.clone(),
        bank: "model-target".into(),
        id: "first".into(),
    });
    provider.calls.lock().unwrap().clear();
    let (status, submitted) = submit_zip(
        &f,
        &format!("{BASE}/model-target/document-transfer"),
        &archive,
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{submitted}");
    let result = run_job(&f, "model-target", "import_documents", &submitted).await;
    assert_eq!(result["mental_models_imported"], 2);
    assert_eq!(*provider.calls.lock().unwrap(), vec![1, 1]);
    let first = f
        .store
        .get_mental_model(&s, "model-target", "first")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.content, "archive first");
    assert_eq!(first.embedding.unwrap(), vec![1., 0., 0.]);
    assert_eq!(
        first.created_at,
        "2025-01-01T00:00:00Z".parse::<jiff::Timestamp>().unwrap()
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn carried_rows_preserve_defaults_and_first_conflicting_row() {
    use hs_store::transfer::RestoreSection;
    let f = common::fixture().await;
    let schema = Schema::new(&f.schema).unwrap();
    let bank = "transfer-defaults";
    f.store
        .ensure_bank(&schema, bank, &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let first = Uuid::new_v4();
    let rows = vec![
        json!({"id":first,"name":"first","content":"earliest"}),
        json!({"id":first,"name":"later","content":"discard","priority":9}),
        json!({"id":Uuid::new_v4(),"name":"third","content":"explicit","priority":8}),
        json!({"id":Uuid::new_v4(),"name":"fourth","content":"default"}),
    ];
    hs_store::bank_commit!(f.store, &schema, bank, async |tx| {
        assert_eq!(
            hs_store::PgStore::restore_transfer_rows_in(
                tx,
                &schema,
                bank,
                RestoreSection::Directive,
                rows
            )
            .await?,
            3
        );
        Ok(())
    })
    .await
    .unwrap();
    let actual: Vec<(String, i32)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT name,priority FROM {} WHERE bank_id=$1 ORDER BY name",
        schema.qualify("directives")
    )))
    .bind(bank)
    .fetch_all(f.store.pool())
    .await
    .unwrap();
    assert_eq!(
        actual,
        vec![
            ("first".into(), 0),
            ("fourth".into(), 0),
            ("third".into(), 8)
        ]
    );
    f.cleanup().await;
}

#[path = "transfer/benchmarks.rs"]
mod benchmarks;

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn native_archive_rolls_back_with_queue_failure() {
    let f = common::fixture().await;
    let schema = Schema::new(&f.schema).unwrap();
    let func = schema.qualify("reject_transfer_queue");
    let operations = schema.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("CREATE FUNCTION {func}() RETURNS trigger LANGUAGE plpgsql AS $$BEGIN RAISE EXCEPTION 'fixture rejection'; END;$$")))
        .execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("CREATE TRIGGER reject_transfer BEFORE INSERT ON {operations} FOR EACH ROW EXECUTE FUNCTION {func}()")))
        .execute(f.store.pool()).await.unwrap();
    let bank = "rollback-native-transfer";
    let (status, _) = submit_zip(
        &f,
        &format!("{BASE}/{bank}/document-transfer"),
        PYTHON_ARCHIVE,
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let files: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {}",
        schema.qualify("file_storage")
    )))
    .fetch_one(f.store.pool())
    .await
    .unwrap();
    assert_eq!(files, 0);
    let banks: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {} WHERE bank_id=$1",
        schema.qualify("banks")
    )))
    .bind(bank)
    .fetch_one(f.store.pool())
    .await
    .unwrap();
    assert_eq!(banks, 0);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn download_keeps_the_permit_until_the_last_chunk_owner_drops() {
    use axum::body::HttpBody;
    use std::{future::poll_fn, pin::Pin, time::Duration};
    let f = common::fixture_with(|c| c.process_buffer_budget_mb = 1).await;
    let schema = Schema::new(&f.schema).unwrap();
    let bank = "slow-download";
    f.store
        .ensure_bank(&schema, bank, &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let ctx = RequestContext::default();
    let one_mb = 1024 * 1024;
    let mut data = vec![7; one_mb];
    data.extend_from_slice(b"end");
    let key = f
        .engine
        .store_bank_file(bank, data, "slow-download-bank.zip", &ctx)
        .await
        .unwrap();
    let response = f
        .router
        .clone()
        .oneshot(
            Request::get(format!("/v1/default/files/download/{key}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    let first = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx))
        .await
        .unwrap()
        .unwrap()
        .into_data()
        .unwrap();
    assert_eq!(first.len(), one_mb);
    drop(body);
    assert!(matches!(
        f.engine
            .reserve_buffers(1, Some(Duration::from_millis(10)), &ctx)
            .await,
        Err(hs_core::Error::Overloaded(_))
    ));
    drop(first);
    assert!(
        f.engine
            .reserve_buffers(one_mb, Some(Duration::from_millis(10)), &ctx)
            .await
            .unwrap()
            .is_some()
    );
    let stream = f
        .engine
        .download_bank_file(bank, &key, None, &ctx)
        .await
        .unwrap()
        .unwrap();
    // A slow consumer must release the first frame before the next read.
    let mut body = Body::from_stream(stream.chunks);
    for expected in [one_mb, 3] {
        let frame = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx))
            .await
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        assert_eq!(frame.len(), expected);
        if expected == 3 {
            assert_eq!(frame.as_ref(), b"end");
        }
    }
    assert!(
        poll_fn(|cx| Pin::new(&mut body).poll_frame(cx))
            .await
            .is_none()
    );
    f.cleanup().await;
}
