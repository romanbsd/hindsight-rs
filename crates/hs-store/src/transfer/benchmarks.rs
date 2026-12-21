use super::*;
use hs_core::config::HindsightConfig;
use std::time::Instant;

#[allow(clippy::too_many_lines)] // The document, chunk, fact and edge streams share the ordinal maps.
async fn baseline_read_documents(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    selection: &ExportSelection,
    rows: &mut TransferRows,
    budget: &mut ArchiveBudget,
) -> Result<Locations> {
    let mut ids = HashMap::new();
    let docs = s.qualify("documents");
    let statement = format!(
        "SELECT jsonb_build_object('id',id,'original_text',original_text,'retain_params',retain_params,'tags',coalesce(tags,'{{}}'),'created_at',created_at) FROM {docs} WHERE bank_id=$1 AND ($2::text[] IS NULL OR id=ANY($2)) ORDER BY created_at,id"
    );
    let mut read = sqlx::query_scalar::<_, Json<Value>>(sqlx::AssertSqlSafe(statement.clone()))
        .bind(bank)
        .bind(selection.document_ids.as_deref())
        .fetch(&mut *conn);
    while let Some(Json(value)) = read.try_next().await.map_err(db)? {
        budget.charge(&value)?;
        let doc: TransferDocument = decode(value)?;
        ids.insert(doc.id.clone(), rows.documents.len());
        rows.documents.push(doc);
    }
    drop(read);
    if ids.is_empty() {
        return Ok(HashMap::new());
    }
    let selected: Vec<_> = ids.keys().cloned().collect();
    let chunks = s.qualify("chunks");
    let statement = format!(
        "SELECT document_id,jsonb_build_object('chunk_index',chunk_index,'chunk_text',chunk_text) AS payload FROM {chunks} WHERE bank_id=$1 AND document_id=ANY($2) ORDER BY document_id,chunk_index"
    );
    let mut read = sqlx::query(sqlx::AssertSqlSafe(statement.clone()))
        .bind(bank)
        .bind(&selected)
        .fetch(&mut *conn);
    while let Some(row) = read.try_next().await.map_err(db)? {
        let doc: String = row.try_get("document_id").map_err(db)?;
        let Json(value): Json<Value> = row.try_get("payload").map_err(db)?;
        budget.charge(&value)?;
        rows.documents[ids[&doc]].chunks.push(decode(value)?);
    }
    drop(read);
    let units = s.qualify("memory_units");
    let entities = s.qualify("entities");
    let joins = s.qualify("unit_entities");
    let lifecycle = selection.observations || selection.scope.is_some_and(|scope| scope.data);
    let statement=format!("SELECT m.document_id,m.id,m.metadata,m.chunk_id,
      jsonb_build_object('text',m.text,'source_id',m.id,'fact_type',m.fact_type,'context',m.context,
      'event_date',m.event_date,'occurred_start',m.occurred_start,'occurred_end',m.occurred_end,
      'mentioned_at',m.mentioned_at,'tags',m.tags,'observation_scopes',m.observation_scopes,
      'created_at',CASE WHEN $3 THEN m.created_at ELSE NULL END,
      'consolidated_at',CASE WHEN $3 THEN m.consolidated_at ELSE NULL END,
      'consolidation_failed_at',CASE WHEN $3 THEN m.consolidation_failed_at ELSE NULL END,
      'entities',ARRAY(SELECT DISTINCT e.canonical_name FROM {joins} ue JOIN {entities} e ON e.id=ue.entity_id AND e.bank_id=m.bank_id WHERE ue.unit_id=m.id ORDER BY e.canonical_name)) AS payload
      FROM {units} m WHERE m.bank_id=$1 AND m.document_id=ANY($2) AND m.fact_type IN ('world','experience') ORDER BY m.document_id,m.created_at,m.id");
    let mut read = sqlx::query(sqlx::AssertSqlSafe(statement.clone()))
        .bind(bank)
        .bind(&selected)
        .bind(lifecycle)
        .fetch(&mut *conn);
    let mut locations = Locations::new();
    while let Some(row) = read.try_next().await.map_err(db)? {
        let doc: String = row.try_get("document_id").map_err(db)?;
        let id: Uuid = row.try_get("id").map_err(db)?;
        let Json(mut value): Json<Value> = row.try_get("payload").map_err(db)?;
        let Json(metadata): Json<Map<String, Value>> = row.try_get("metadata").map_err(db)?;
        value["metadata"] = Value::Object(
            metadata
                .into_iter()
                .map(|(key, value)| {
                    let text = value
                        .as_str()
                        .map_or_else(|| value.to_string(), str::to_owned);
                    (key, Value::String(text))
                })
                .collect(),
        );
        let chunk: Option<String> = row.try_get("chunk_id").map_err(db)?;
        if let Some(index) = chunk
            .as_deref()
            .and_then(|chunk| chunk.rsplit('_').next())
            .and_then(|index| index.parse::<i32>().ok())
        {
            value["chunk_index"] = Value::from(index);
        }
        budget.charge(&value)?;
        let index = ids[&doc];
        let facts = &mut rows.documents[index].facts;
        locations.insert(id, (index, facts.len()));
        facts.push(decode(value)?);
    }
    drop(read);
    let links = s.qualify("memory_links");
    let selected_facts: Option<Vec<Uuid>> = selection
        .document_ids
        .as_ref()
        .map(|_| locations.keys().copied().collect());
    let condition = if selected_facts.is_some() {
        " AND from_unit_id=ANY($2) AND to_unit_id=ANY($2)"
    } else {
        ""
    };
    let statement = format!(
        "SELECT from_unit_id,to_unit_id,link_type FROM {links} WHERE bank_id=$1 AND link_type IN ('causes','caused_by','enables','prevents'){condition} ORDER BY from_unit_id,to_unit_id,link_type"
    );
    let query = sqlx::query(sqlx::AssertSqlSafe(statement.clone())).bind(bank);
    let query = if let Some(ids) = &selected_facts {
        query.bind(ids)
    } else {
        query
    };
    let mut read = query.fetch(&mut *conn);
    while let Some(row) = read.try_next().await.map_err(db)? {
        let from: Uuid = row.try_get("from_unit_id").map_err(db)?;
        let to: Uuid = row.try_get("to_unit_id").map_err(db)?;
        if let (Some(&(from_doc, from_fact)), Some(&(to_doc, to_fact))) =
            (locations.get(&from), locations.get(&to))
            && from_doc == to_doc
        {
            budget.charge_relation()?;
            let kind: String = row.try_get("link_type").map_err(db)?;
            let relation_type = decode(Value::String(kind))?;
            rows.documents[from_doc].facts[from_fact]
                .causal_relations
                .push(TransferCausalRelation {
                    relation_type,
                    target_fact_index: to_fact,
                });
        }
    }
    Ok(locations)
}

#[tokio::test]
#[ignore = "paired release export projection benchmark, PostgreSQL 18"]
#[allow(clippy::too_many_lines)]
async fn benchmark_pass3_export_projection() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_pass3_export_{}", Uuid::new_v4().simple());
    let s = Schema::new(&name).unwrap();
    store.migrate(&s).await.unwrap();
    let bank = "projection";
    store
        .ensure_bank(&s, bank, &crate::BankDefaults::default())
        .await
        .unwrap();
    let docs = s.qualify("documents");
    let units = s.qualify("memory_units");
    let entities = s.qualify("entities");
    let links = s.qualify("unit_entities");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {docs}(bank_id,id,original_text) SELECT $1,'doc-'||i,repeat('x',512) FROM generate_series(1,1600)i"))).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,document_id,text,fact_type,context,metadata,tags,event_date) SELECT $1,d.id,'text '||i,'world','context',jsonb_build_object('int',i,'text','val'),ARRAY['a'],'2025-01-01' FROM {docs} d CROSS JOIN generate_series(1,8)i WHERE bank_id=$1"))).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {entities}(bank_id,canonical_name) SELECT $1,'entity-'||i FROM generate_series(1,4)i"))).bind(bank).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {links}(unit_id,entity_id) SELECT m.id,e.id FROM {units} m CROSS JOIN {entities} e WHERE m.bank_id=$1 AND e.bank_id=$1"))).bind(bank).execute(store.pool()).await.unwrap();
    for table in [&docs, &units, &entities, &links] {
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
            .execute(store.pool())
            .await
            .unwrap();
    }
    let mut conn = store.acquire().await.unwrap();
    for selected in [Some(2), Some(160), None] {
        let selection = ExportSelection {
            document_ids: selected.map(|n| (1..=n).map(|i| format!("doc-{i}")).collect()),
            scope: None,
            observations: true,
            knowledge_base: false,
        };
        let mut baseline_budget = ArchiveBudget::default();
        let mut baseline = TransferRows::default();
        let expected = baseline_read_documents(
            &mut conn,
            &s,
            bank,
            &selection,
            &mut baseline,
            &mut baseline_budget,
        )
        .await
        .unwrap();
        let exact = serde_json::to_value(baseline.documents).unwrap();
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..7 {
            for variant in [round % 2, 1 - round % 2] {
                let mut rows = TransferRows::default();
                let mut budget = ArchiveBudget::default();
                let start = Instant::now();
                let ids = if variant == 0 {
                    baseline_read_documents(&mut conn, &s, bank, &selection, &mut rows, &mut budget)
                        .await
                        .unwrap()
                } else {
                    read_documents(&mut conn, &s, bank, &selection, &mut rows, &mut budget)
                        .await
                        .unwrap()
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(ids, expected);
                assert_eq!(serde_json::to_value(rows.documents).unwrap(), exact);
                assert_eq!(
                    (budget.bytes, budget.rows),
                    (baseline_budget.bytes, baseline_budget.rows)
                );
                if round > 0 {
                    times[variant].push(elapsed);
                }
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        println!(
            "PASS3 export typed projection {} docs / {} facts: {:.3} -> {:.3} ms",
            selected.unwrap_or(1600),
            expected.len(),
            times[0][3],
            times[1][3]
        );
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        crate::quote_ident(s.as_str())
    )))
    .execute(&mut *conn)
    .await
    .unwrap();
}
