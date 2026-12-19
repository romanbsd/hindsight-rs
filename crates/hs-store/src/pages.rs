use futures_util::TryStreamExt;
use hs_core::{
    Error, Result,
    types::{Directive, MentalModel},
};
use jiff::Timestamp;
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use sqlx::{Connection, Postgres, QueryBuilder, Row, postgres::PgRow, types::Json};
use std::collections::{HashMap, VecDeque};
use uuid::Uuid;

use crate::{
    Page, Paged, PgStore, Schema, db,
    tags::TagFilter,
    types::{json, moment, optional_json, optional_moment, to_pg_time},
};

/// The two kinds of nodes in the knowledge-page tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KnowledgePageKind {
    Folder,
    Page,
}

impl KnowledgePageKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Folder => "folder",
            Self::Page => "page",
        }
    }
}

/// A tenant bank's page or folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KnowledgePage {
    pub id: String,
    pub bank_id: String,
    pub parent_id: Option<String>,
    pub kind: KnowledgePageKind,
    pub name: String,
    pub mental_model_id: Option<String>,
    pub sort_order: i32,
    pub managed: bool,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// Mental-model fields consumed by both reflect search and direct reads.
pub struct ReflectPage {
    pub id: String,
    pub name: String,
    pub content: String,
    pub tags: Option<Vec<String>>,
    pub last_refreshed_at: Timestamp,
    pub last_memory_seen_at: Option<Timestamp>,
}

const REFLECT_PAGE_FIELDS: &str =
    "m.id,m.name,m.content,m.tags,m.last_refreshed_at,m.last_memory_seen_at";

/// Page read result in scoped request order. A deferred nonempty page can be
/// omitted only after the consumer's text budget has been exhausted.
pub enum ReflectPageRead {
    Full(ReflectPage),
    Omitted(String),
}

fn decode_reflect_page(row: &PgRow) -> Result<ReflectPage> {
    decode_page_content(row, row.try_get("content").map_err(db)?)
}

fn decode_page_content(row: &PgRow, content: String) -> Result<ReflectPage> {
    Ok(ReflectPage {
        id: row.try_get("id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        content,
        tags: row.try_get("tags").map_err(db)?,
        last_refreshed_at: moment(row, "last_refreshed_at")?,
        last_memory_seen_at: optional_moment(row, "last_memory_seen_at")?,
    })
}

fn reflect_page_read_query<'a>(
    s: &Schema<'_>,
    bank: &'a str,
    ids: &'a [String],
    tags: &'a TagFilter,
    exclude: &'a [String],
    fields: &str,
) -> Result<QueryBuilder<'a, Postgres>> {
    let mut sql = QueryBuilder::new(format!(
        "SELECT {fields} FROM {} m JOIN unnest(",
        s.qualify("mental_models")
    ));
    sql.push_bind(ids).push("::text[]) WITH ORDINALITY requested(id,position) ON requested.id=m.id WHERE m.bank_id=")
        .push_bind(bank).push(" AND NOT (m.id=ANY(").push_bind(exclude).push("))");
    tags.push_sql(&mut sql, "m.tags")?;
    sql.push(" ORDER BY requested.position");
    Ok(sql)
}

/// Inputs shared by reflect's bounded mental-model search arms.
pub struct ReflectPageQuery<'a> {
    pub query: &'a str,
    pub embedding: &'a [f32],
    pub tags: &'a TagFilter,
    pub exclude: &'a [String],
    pub text_search: bool,
    pub limit: i64,
}

/// Availability and freshness for the tools enabled on a reflect request.
#[derive(Debug, Default)]
pub struct ReflectToolState {
    pub pages: bool,
    pub pending: i64,
    pub last_write: Option<Timestamp>,
}

impl PgStore {
    /// Fetch one mental model from a bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn get_mental_model(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<MentalModel>> {
        let mut conn = self.acquire().await?;
        sqlx::query(&format!(
            "SELECT *,search_vector::text AS search_vector_text FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("mental_models")
        ))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_mental_model)
        .transpose()
    }

    /// List mental models visible to a tag predicate.
    ///
    /// # Errors
    ///
    /// Propagates invalid tags and database errors.
    pub async fn list_mental_models(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        page: Page,
    ) -> Result<Paged<MentalModel>> {
        let mut sql = QueryBuilder::new(format!(
            "SELECT m.*,m.search_vector::text AS search_vector_text FROM {} m WHERE bank_id=",
            s.qualify("mental_models")
        ));
        sql.push_bind(bank);
        tags.push_sql(&mut sql, "m.tags")?;
        sql.push(" ORDER BY m.id LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(
            rows.iter()
                .map(decode_mental_model)
                .collect::<Result<_>>()?,
        ))
    }

    /// Stream the eligible pages in requested order so the consumer can pack
    /// full contents or discard them before advancing to the next row.
    /// # Errors
    /// Propagates database, predicate, decoding, or consumer errors.
    // The scoped read parameters and the independent fold state/consumer are
    // explicit at this storage boundary.
    #[allow(clippy::too_many_arguments)]
    pub async fn fold_reflect_pages<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        tags: &TagFilter,
        exclude: &[String],
        mut state: T,
        mut visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPage) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        if ids.is_empty() {
            return Ok(state);
        }
        let mut sql = reflect_page_read_query(s, bank, ids, tags, exclude, REFLECT_PAGE_FIELDS)?;
        let mut conn = self.acquire().await?;
        let mut rows = sql.build().fetch(&mut *conn);
        while let Some(row) = rows.try_next().await.map_err(db)? {
            state = visit(state, decode_reflect_page(&row)?).await?;
        }
        Ok(state)
    }

    /// Read pages in request order, fetching potentially large deferred
    /// contents only while the consumer needs them. Initial and later reads
    /// share the same read-only repeatable-read snapshot. Small batches use
    /// the existing eager stream and empty pages are always delivered fully.
    /// # Errors
    /// Propagates database, visibility, decoding and consumer errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn fold_reflect_pages_demand<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        tags: &TagFilter,
        exclude: &[String],
        mut state: T,
        needs_content: impl Fn(&T) -> bool + Send,
        mut visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPageRead) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        const WINDOW: usize = 4;
        const EAGER_PAGE_BYTES: usize = 32 * 1024;
        if ids.len() <= WINDOW {
            return self
                .fold_reflect_pages(s, bank, ids, tags, exclude, state, |state, page| {
                    visit(state, ReflectPageRead::Full(page))
                })
                .await;
        }
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let fields = format!(
            "m.id,m.name,CASE WHEN requested.position<={WINDOW} OR octet_length(m.content)<={EAGER_PAGE_BYTES} THEN m.content END AS content,m.tags,m.last_refreshed_at,m.last_memory_seen_at"
        );
        let mut sql = reflect_page_read_query(s, bank, ids, tags, exclude, &fields)?;
        let mut queue = VecDeque::new();
        {
            let mut rows = sql.build().fetch(&mut *tx);
            while let Some(row) = rows.try_next().await.map_err(db)? {
                let content: Option<String> = row.try_get("content").map_err(db)?;
                let pending = content.is_none();
                let page = decode_page_content(&row, content.unwrap_or_default())?;
                // Stream eager rows and already-exhausted omissions directly.
                // Buffer only if a deferred page needs a later snapshot read.
                if queue.is_empty() && !pending {
                    state = visit(state, ReflectPageRead::Full(page)).await?;
                } else if queue.is_empty() && !needs_content(&state) {
                    state = visit(state, ReflectPageRead::Omitted(page.id)).await?;
                } else {
                    queue.push_back((page, pending));
                }
            }
        }
        let mut prefetch = WINDOW;
        while let Some((mut page, pending)) = queue.pop_front() {
            if pending && !needs_content(&state) {
                state = visit(state, ReflectPageRead::Omitted(page.id)).await?;
                continue;
            }
            if pending {
                let mut ids = vec![page.id.clone()];
                for (later, deferred) in &queue {
                    if *deferred && !ids.contains(&later.id) {
                        ids.push(later.id.clone());
                        if ids.len() == prefetch {
                            break;
                        }
                    }
                }
                // Only IDs from the scoped initial query are read again, in
                // the same snapshot; no visibility/predicate can change.
                let query = format!(
                    "SELECT id,content FROM {} WHERE bank_id=$1 AND id=ANY($2)",
                    s.qualify("mental_models")
                );
                let mut texts = sqlx::query_as::<_, (String, String)>(&query)
                    .bind(bank)
                    .bind(&ids)
                    .fetch(&mut *tx);
                let mut content = HashMap::new();
                while let Some((id, text)) = texts.try_next().await.map_err(db)? {
                    content.insert(id, text);
                }
                if content.len() != ids.len() {
                    return Err(anyhow::anyhow!("Missing reflect page in snapshot").into());
                }
                page.content = content
                    .remove(&page.id)
                    .ok_or_else(|| anyhow::anyhow!("Missing reflect page text"))?;
                // The previous window left enough budget for another read.
                // Grow only after a successful demand batch, up to 16 pages.
                prefetch = (prefetch * 2).min(16);
                for (later, deferred) in &mut queue {
                    if *deferred && let Some(text) = content.remove(&later.id) {
                        later.content = text;
                        *deferred = false;
                    }
                }
            }
            state = visit(state, ReflectPageRead::Full(page)).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(state)
    }

    /// Stream ranked mental-model results with the same scoped rank fusion.
    /// # Errors
    /// Propagates database, predicate, decoding, or consumer errors.
    pub async fn fold_search_reflect_mental_models<T, F, Fut>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        search: &ReflectPageQuery<'_>,
        mut state: T,
        mut visit: F,
    ) -> Result<T>
    where
        T: Send,
        F: FnMut(T, ReflectPage, f64) -> Fut + Send,
        Fut: Future<Output = Result<T>> + Send,
    {
        crate::recall::validate_embedding(search.embedding)?;
        if !(1..=100).contains(&search.limit) {
            return Err(Error::BadRequest(
                "Invalid mental model search limit".into(),
            ));
        }
        let mut sql = QueryBuilder::new(format!(
            "WITH eligible AS NOT MATERIALIZED (SELECT m.* FROM {} m WHERE m.bank_id=",
            s.qualify("mental_models")
        ));
        sql.push_bind(bank)
            .push(" AND NOT (m.id = ANY(")
            .push_bind(search.exclude)
            .push("))");
        search.tags.push_sql(&mut sql, "m.tags")?;
        sql.push(
            "), semantic AS (SELECT id, row_number() OVER (ORDER BY distance,id) AS rank FROM
            (SELECT id,embedding <=> ",
        )
        .push_bind(Vector::from(search.embedding.to_vec()))
        .push(" AS distance FROM eligible WHERE embedding IS NOT NULL ORDER BY distance,id LIMIT ")
        .push_bind(search.limit)
        .push(") ranked), ranks AS (SELECT id,rank FROM semantic");
        if search.text_search {
            sql.push(
                " UNION ALL SELECT id,row_number() OVER (ORDER BY score DESC,id) FROM
                (SELECT id,ts_rank_cd(search_vector,query) AS score FROM eligible,
                websearch_to_tsquery('english',",
            )
            .push_bind(search.query)
            .push(") query WHERE search_vector @@ query ORDER BY score DESC,id LIMIT ")
            .push_bind(search.limit)
            .push(") ranked");
        }
        sql.push(
            "), fused AS (SELECT id,sum(1.0/(60+rank))::float8 AS relevance FROM ranks
            GROUP BY id ORDER BY relevance DESC,id LIMIT ",
        )
        .push_bind(search.limit)
        .push(format!(
            ") SELECT {REFLECT_PAGE_FIELDS},f.relevance
                FROM fused f JOIN eligible m USING(id) ORDER BY f.relevance DESC,f.id"
        ));
        let mut conn = self.acquire().await?;
        let mut rows = sql.build().fetch(&mut *conn);
        while let Some(row) = rows.try_next().await.map_err(db)? {
            state = visit(
                state,
                decode_reflect_page(&row)?,
                row.try_get("relevance").map_err(db)?,
            )
            .await?;
        }
        Ok(state)
    }

    /// Check only the enabled reflect tools. `page_exclusions` is `None` when
    /// page tools are disabled. The bank write watermark is needed only when
    /// an eligible page exists; observation freshness uses a bounded count.
    ///
    /// # Errors
    /// Propagates invalid visibility predicates or database errors.
    pub async fn reflect_tool_state(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        page_exclusions: Option<&[String]>,
        observations: bool,
    ) -> Result<ReflectToolState> {
        if page_exclusions.is_none() && !observations {
            return Ok(ReflectToolState::default());
        }
        let table = s.qualify("memory_units");
        let mut sql = QueryBuilder::new("WITH available AS MATERIALIZED (SELECT ");
        if let Some(exclude) = page_exclusions {
            sql.push(format!(
                "EXISTS(SELECT 1 FROM {} m WHERE m.bank_id=",
                s.qualify("mental_models")
            ))
            .push_bind(bank)
            .push(" AND NOT (m.id=ANY(")
            .push_bind(exclude)
            .push("))");
            tags.push_sql(&mut sql, "m.tags")?;
            sql.push(")");
        } else {
            sql.push("false");
        }
        sql.push(" AS pages) SELECT pages,");
        if observations {
            sql.push(format!("(SELECT count(*) FROM (SELECT 1 FROM {table} m WHERE m.bank_id="))
                .push_bind(bank).push(" AND m.fact_type IN ('world','experience') AND m.consolidated_at IS NULL AND m.consolidation_failed_at IS NULL");
            tags.push_sql(&mut sql, "m.tags")?;
            sql.push(" LIMIT 10) pending)");
        } else {
            sql.push("0::bigint");
        }
        sql.push(format!(", CASE WHEN pages THEN (SELECT m.updated_at FROM {table} m WHERE m.bank_id="))
            .push_bind(bank)
            .push(" AND m.fact_type IN ('world','experience') ORDER BY m.updated_at DESC LIMIT 1) END AS last_write FROM available");
        let mut conn = self.acquire().await?;
        let row = sql.build().fetch_one(&mut *conn).await.map_err(db)?;
        Ok(ReflectToolState {
            pages: row.try_get(0).map_err(db)?,
            pending: row.try_get(1).map_err(db)?,
            last_write: optional_moment(&row, "last_write")?,
        })
    }

    /// Insert or update a mental model and store the previous content when it changes.
    ///
    /// # Errors
    ///
    /// Propagates schema constraints and database errors.
    pub async fn upsert_mental_model(
        &self,
        s: &Schema<'_>,
        model: &MentalModel,
    ) -> Result<MentalModel> {
        self.with_bank_commit(s, &model.bank_id, async |tx| {
            let table = s.qualify("mental_models");
            let history = s.qualify("mental_model_history");
            sqlx::query(&format!(
                "INSERT INTO {history} (mental_model_id,bank_id,content)
                 SELECT id,bank_id,jsonb_build_object('content',content,'structured_content',structured_content,
                 'source_query',source_query) FROM {table} WHERE bank_id=$1 AND id=$2
                 AND (content IS DISTINCT FROM $3 OR structured_content IS DISTINCT FROM $4::jsonb)",
            )).bind(&model.bank_id).bind(&model.id).bind(&model.content)
                .bind(model.structured_content.as_ref().map(Json)).execute(&mut **tx).await.map_err(db)?;
            let row = sqlx::query(&format!(
                "INSERT INTO {table} (id, bank_id, name, source_query, content, embedding, tags,
                  last_refreshed_at, reflect_response, max_tokens, trigger, last_refreshed_source_query,
                  structured_content, subtype, description, entity_id, observations, links, last_updated,
                  last_memory_seen_at,last_refresh_failed_at,last_full_refreshed_at)
                 VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22)
                 ON CONFLICT (id,bank_id) DO UPDATE SET name=EXCLUDED.name,source_query=EXCLUDED.source_query,
                  content=EXCLUDED.content,embedding=EXCLUDED.embedding,tags=EXCLUDED.tags,
                  last_refreshed_at=EXCLUDED.last_refreshed_at,reflect_response=EXCLUDED.reflect_response,
                  max_tokens=EXCLUDED.max_tokens,trigger=EXCLUDED.trigger,last_refreshed_source_query=EXCLUDED.last_refreshed_source_query,
                  structured_content=EXCLUDED.structured_content,subtype=EXCLUDED.subtype,description=EXCLUDED.description,
                  entity_id=EXCLUDED.entity_id,observations=EXCLUDED.observations,links=EXCLUDED.links,
                  last_updated=EXCLUDED.last_updated,last_memory_seen_at=EXCLUDED.last_memory_seen_at,
                  last_refresh_failed_at=EXCLUDED.last_refresh_failed_at,last_full_refreshed_at=EXCLUDED.last_full_refreshed_at
                 RETURNING *,search_vector::text AS search_vector_text",
            )).bind(&model.id).bind(&model.bank_id).bind(&model.name).bind(&model.source_query)
            .bind(&model.content).bind(model.embedding.clone().map(Vector::from)).bind(&model.tags)
            .bind(to_pg_time(model.last_refreshed_at)?).bind(model.reflect_response.as_ref().map(Json))
            .bind(model.max_tokens).bind(Json(&model.trigger)).bind(&model.last_refreshed_source_query)
            .bind(model.structured_content.as_ref().map(Json)).bind(&model.subtype).bind(&model.description)
            .bind(model.entity_id).bind(model.observations.as_ref().map(Json)).bind(&model.links)
            .bind(model.last_updated.map(to_pg_time).transpose()?).bind(model.last_memory_seen_at.map(to_pg_time).transpose()?)
            .bind(model.last_refresh_failed_at.map(to_pg_time).transpose()?).bind(model.last_full_refreshed_at.map(to_pg_time).transpose()?)
            .fetch_one(&mut **tx).await.map_err(db)?;
            decode_mental_model(&row)
        }).await
    }

    /// Remove a mental model and cascade its dependent pages and history.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_mental_model(&self, s: &Schema<'_>, bank: &str, id: &str) -> Result<bool> {
        self.with_bank_commit(s, bank, async |tx| {
            Ok(sqlx::query(&format!(
                "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
                s.qualify("mental_models")
            ))
            .bind(bank)
            .bind(id)
            .execute(&mut **tx)
            .await
            .map_err(db)?
            .rows_affected()
                > 0)
        })
        .await
    }

    /// Fetch one page or folder within a bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn get_page(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<KnowledgePage>> {
        let mut conn = self.acquire().await?;
        sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("knowledge_pages")
        ))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_page)
        .transpose()
    }

    /// List the requested folder's children, with `None` selecting root nodes.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL and decoding errors.
    pub async fn list_pages(
        &self,
        s: &Schema<'_>,
        bank: &str,
        parent: Option<&str>,
        page: Page,
    ) -> Result<Paged<KnowledgePage>> {
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND parent_id IS NOT DISTINCT FROM $2
            ORDER BY sort_order,id LIMIT $3 OFFSET $4",
            s.qualify("knowledge_pages")
        ))
        .bind(bank)
        .bind(parent)
        .bind(page.limit + 1)
        .bind(page.offset)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_page).collect::<Result<_>>()?))
    }

    /// Insert or move a page or folder after checking its parent is in the same bank.
    ///
    /// # Errors
    ///
    /// Rejects cyclic or cross-bank hierarchy changes and propagates database errors.
    pub async fn upsert_page(&self, s: &Schema<'_>, page: &KnowledgePage) -> Result<KnowledgePage> {
        self.with_bank_commit(s, &page.bank_id, async |tx| {
            let table = s.qualify("knowledge_pages");
            if let Some(parent) = &page.parent_id {
                let valid: bool = sqlx::query_scalar(&format!(
                    "WITH RECURSIVE ancestors AS (
                       SELECT id,parent_id FROM {table} WHERE bank_id=$1 AND id=$2 AND kind='folder'
                       UNION SELECT p.id,p.parent_id FROM {table} p JOIN ancestors a ON a.parent_id=p.id WHERE p.bank_id=$1
                     ) SELECT EXISTS (SELECT 1 FROM ancestors) AND NOT EXISTS (SELECT 1 FROM ancestors WHERE id=$3)",
                )).bind(&page.bank_id).bind(parent).bind(&page.id).fetch_one(&mut **tx).await.map_err(db)?;
                if !valid { return Err(Error::BadRequest("Invalid knowledge page parent".into())); }
            }
            if page.kind == KnowledgePageKind::Page {
                let has_children: bool = sqlx::query_scalar(&format!(
                    "SELECT EXISTS (SELECT 1 FROM {table} WHERE bank_id=$1 AND parent_id=$2)",
                )).bind(&page.bank_id).bind(&page.id).fetch_one(&mut **tx).await.map_err(db)?;
                if has_children { return Err(Error::BadRequest("A page cannot have children".into())); }
            }
            let row = sqlx::query(&format!(
                "INSERT INTO {table} AS current (id,bank_id,parent_id,kind,name,mental_model_id,sort_order,managed)
                 VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                 ON CONFLICT(id) DO UPDATE SET parent_id=EXCLUDED.parent_id,kind=EXCLUDED.kind,name=EXCLUDED.name,
                  mental_model_id=EXCLUDED.mental_model_id,sort_order=EXCLUDED.sort_order,managed=EXCLUDED.managed,
                  updated_at=clock_timestamp() WHERE current.bank_id=EXCLUDED.bank_id RETURNING *",
            )).bind(&page.id).bind(&page.bank_id).bind(&page.parent_id).bind(page.kind.as_str())
            .bind(&page.name).bind(&page.mental_model_id).bind(page.sort_order).bind(page.managed)
            .fetch_optional(&mut **tx).await.map_err(db)?
            .ok_or_else(|| Error::Conflict("Page ID is already in use".into()))?;
            decode_page(&row)
        }).await
    }

    /// Remove a page or folder and its descendants from the bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_page(&self, s: &Schema<'_>, bank: &str, id: &str) -> Result<bool> {
        self.with_bank_commit(s, bank, async |tx| {
            Ok(sqlx::query(&format!(
                "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
                s.qualify("knowledge_pages")
            ))
            .bind(bank)
            .bind(id)
            .execute(&mut **tx)
            .await
            .map_err(db)?
            .rows_affected()
                > 0)
        })
        .await
    }

    /// Read a directive within its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_directive(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: Uuid,
    ) -> Result<Option<Directive>> {
        let mut conn = self.acquire().await?;
        sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("directives")
        ))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_directive)
        .transpose()
    }

    /// List directives in priority order and apply shared tag visibility.
    ///
    /// # Errors
    ///
    /// Propagates invalid filters and PostgreSQL errors.
    pub async fn list_directives(
        &self,
        s: &Schema<'_>,
        bank: &str,
        active_only: bool,
        tags: &TagFilter,
        page: Page,
    ) -> Result<Paged<Directive>> {
        let mut conn = self.acquire().await?;
        let mut sql = QueryBuilder::new(format!(
            "SELECT d.* FROM {} d WHERE d.bank_id=",
            s.qualify("directives")
        ));
        sql.push_bind(bank);
        if active_only {
            sql.push(" AND is_active");
        }
        tags.push_sql(&mut sql, "d.tags")?;
        sql.push(" ORDER BY d.priority DESC,d.id LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_directive).collect::<Result<_>>()?))
    }

    /// Fetch every active directive applicable to a reflect. Untagged
    /// directives apply in every mode, and an unscoped reflect sees only those.
    ///
    /// # Errors
    /// Propagates invalid filters or database errors.
    pub async fn reflect_directives(
        &self,
        s: &Schema<'_>,
        bank: &str,
        tags: &TagFilter,
        all: bool,
    ) -> Result<Vec<Directive>> {
        let mut sql = QueryBuilder::new(format!(
            "SELECT d.* FROM {} d WHERE d.bank_id=",
            s.qualify("directives")
        ));
        sql.push_bind(bank).push(" AND d.is_active");
        if !all {
            sql.push(" AND ((d.tags IS NULL OR d.tags='{}')");
            if !tags.tags.is_empty() || !tags.groups.is_empty() {
                sql.push(" OR (TRUE");
                tags.push_sql(&mut sql, "d.tags")?;
                sql.push(")");
            }
            sql.push(")");
        }
        sql.push(" ORDER BY d.priority DESC,d.id");
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter().map(decode_directive).collect()
    }

    /// Insert or update a bank directive.
    ///
    /// # Errors
    ///
    /// Propagates conflicts and PostgreSQL errors.
    pub async fn upsert_directive(
        &self,
        s: &Schema<'_>,
        directive: &Directive,
    ) -> Result<Directive> {
        self.with_bank_commit(s, &directive.bank_id, async |tx| {
            let table = s.qualify("directives");
            let row = sqlx::query(&format!(
                "INSERT INTO {table} AS current (id,bank_id,name,content,priority,is_active,tags)
                 VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT(id) DO UPDATE SET name=EXCLUDED.name,
                  content=EXCLUDED.content,priority=EXCLUDED.priority,is_active=EXCLUDED.is_active,
                  tags=EXCLUDED.tags,updated_at=clock_timestamp()
                 WHERE current.bank_id=EXCLUDED.bank_id RETURNING *",
            ))
            .bind(directive.id)
            .bind(&directive.bank_id)
            .bind(&directive.name)
            .bind(&directive.content)
            .bind(directive.priority)
            .bind(directive.is_active)
            .bind(&directive.tags)
            .fetch_optional(&mut **tx)
            .await
            .map_err(db)?
            .ok_or_else(|| Error::Conflict("Directive ID is already in use".into()))?;
            decode_directive(&row)
        })
        .await
    }

    /// Delete a directive in its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_directive(&self, s: &Schema<'_>, bank: &str, id: Uuid) -> Result<bool> {
        self.with_bank_commit(s, bank, async |tx| {
            Ok(sqlx::query(&format!(
                "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
                s.qualify("directives")
            ))
            .bind(bank)
            .bind(id)
            .execute(&mut **tx)
            .await
            .map_err(db)?
            .rows_affected()
                > 0)
        })
        .await
    }
}

fn decode_mental_model(row: &PgRow) -> Result<MentalModel> {
    Ok(MentalModel {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        source_query: row.try_get("source_query").map_err(db)?,
        content: row.try_get("content").map_err(db)?,
        embedding: row
            .try_get::<Option<Vector>, _>("embedding")
            .map_err(db)?
            .map(|vector| vector.to_vec()),
        tags: row.try_get("tags").map_err(db)?,
        last_refreshed_at: moment(row, "last_refreshed_at")?,
        created_at: moment(row, "created_at")?,
        search_vector: row.try_get("search_vector_text").map_err(db)?,
        reflect_response: optional_json(row, "reflect_response")?,
        max_tokens: row.try_get("max_tokens").map_err(db)?,
        trigger: json(row, "trigger")?,
        last_refreshed_source_query: row.try_get("last_refreshed_source_query").map_err(db)?,
        structured_content: optional_json(row, "structured_content")?,
        subtype: row.try_get("subtype").map_err(db)?,
        description: row.try_get("description").map_err(db)?,
        entity_id: row.try_get("entity_id").map_err(db)?,
        observations: optional_json(row, "observations")?,
        links: row.try_get("links").map_err(db)?,
        last_updated: optional_moment(row, "last_updated")?,
        last_memory_seen_at: optional_moment(row, "last_memory_seen_at")?,
        last_refresh_failed_at: optional_moment(row, "last_refresh_failed_at")?,
        last_full_refreshed_at: optional_moment(row, "last_full_refreshed_at")?,
    })
}

fn decode_page(row: &PgRow) -> Result<KnowledgePage> {
    let kind = match row.try_get::<&str, _>("kind").map_err(db)? {
        "folder" => KnowledgePageKind::Folder,
        "page" => KnowledgePageKind::Page,
        _ => return Err(anyhow::anyhow!("Unknown stored knowledge page kind").into()),
    };
    Ok(KnowledgePage {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        parent_id: row.try_get("parent_id").map_err(db)?,
        kind,
        name: row.try_get("name").map_err(db)?,
        mental_model_id: row.try_get("mental_model_id").map_err(db)?,
        sort_order: row.try_get("sort_order").map_err(db)?,
        managed: row.try_get("managed").map_err(db)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
    })
}

fn decode_directive(row: &PgRow) -> Result<Directive> {
    Ok(Directive {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        name: row.try_get("name").map_err(db)?,
        content: row.try_get("content").map_err(db)?,
        priority: row.try_get("priority").map_err(db)?,
        is_active: row.try_get("is_active").map_err(db)?,
        tags: row.try_get("tags").map_err(db)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
    })
}

#[cfg(test)]
mod reflect_read_tests {
    use super::*;
    use hs_core::tokens::Encoding;
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct ReadFixture {
        remaining: usize,
        pages: Vec<(String, String)>,
        omitted: Vec<String>,
        transferred: usize,
    }

    fn pack_fixture(mut state: ReadFixture, page: ReflectPageRead) -> ReadFixture {
        match page {
            ReflectPageRead::Full(page) => {
                state.transferred += page.content.len();
                let cost = Encoding::default().count_at_most(&page.content, state.remaining);
                if state.pages.is_empty() || cost.is_some() {
                    state.remaining = cost.map_or(0, |cost| state.remaining.saturating_sub(cost));
                    state.pages.push((page.id, page.content));
                } else {
                    state.omitted.push(page.id);
                }
            }
            ReflectPageRead::Omitted(id) => state.omitted.push(id),
        }
        state
    }

    async fn read_fixture(
        store: &PgStore,
        schema: &Schema<'_>,
        ids: &[String],
        budget: usize,
        demand: bool,
    ) -> (Duration, ReadFixture) {
        let filter = TagFilter {
            tags: vec!["team".into()],
            mode: hs_core::types::TagsMatch::AnyStrict,
            groups: Vec::new(),
        };
        let excluded = ["excluded".into()];
        let state = ReadFixture {
            remaining: budget,
            ..Default::default()
        };
        let start = Instant::now();
        let state = if demand {
            store
                .fold_reflect_pages_demand(
                    schema,
                    "bank",
                    ids,
                    &filter,
                    &excluded,
                    state,
                    |state| state.remaining > 0 || state.pages.is_empty(),
                    |state, row| async move { Ok(pack_fixture(state, row)) },
                )
                .await
                .unwrap()
        } else {
            store.fold_reflect_pages(schema,"bank",ids,&filter,&excluded,state, |state,page| async move { Ok(pack_fixture(state,ReflectPageRead::Full(page))) }).await.unwrap()
        };
        (start.elapsed(), state)
    }

    #[tokio::test]
    #[ignore = "release-mode PostgreSQL 18 direct page read benchmark"]
    async fn benchmark_demand_driven_page_reads() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_reflect_page_window_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let table = schema.qualify("mental_models");
        for (kind, repeats) in [
            ("long", 4500),
            ("short", 4),
            ("medium", 80),
            ("midlarge", 500),
            ("bigmedium", 1000),
        ] {
            sqlx::query(&format!("INSERT INTO {table}(id,bank_id,name,source_query,content,tags) SELECT $1||n,'bank','Compiler','Compiler',repeat('Compiler evidence and source provenance. 中華. ',$2),ARRAY['team'] FROM generate_series(1,100) n")).bind(kind).bind(repeats).execute(store.pool()).await.unwrap();
        }
        sqlx::query(&format!("INSERT INTO {table}(id,bank_id,name,source_query,content,tags) VALUES ('empty','bank','Compiler','Compiler','',ARRAY['team']),('hidden','bank','Compiler','Compiler','hidden',ARRAY['private']),('excluded','bank','Compiler','Compiler','excluded',ARRAY['team'])")).execute(store.pool()).await.unwrap();
        for (kind, count, budget) in [
            ("long", 1, 1000),
            ("long", 20, 1000),
            ("long", 100, 1000),
            ("long", 20, 16000),
            ("medium", 100, 16000),
            ("midlarge", 100, 16000),
            ("bigmedium", 100, 16000),
            ("short", 4, 16000),
            ("short", 100, 16000),
        ] {
            let ids: Vec<_> = (1..=count).map(|n| format!("{kind}{n}")).collect();
            let (_, baseline) = read_fixture(&store, &schema, &ids, budget, false).await;
            let (_, candidate) = read_fixture(&store, &schema, &ids, budget, true).await;
            assert_eq!(
                (&baseline.pages, &baseline.omitted, baseline.remaining),
                (&candidate.pages, &candidate.omitted, candidate.remaining)
            );
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for index in [trial % 2, 1 - trial % 2] {
                    let (elapsed, result) =
                        read_fixture(&store, &schema, &ids, budget, index == 1).await;
                    assert_eq!(
                        (&baseline.pages, &baseline.omitted, baseline.remaining),
                        (&result.pages, &result.omitted, result.remaining)
                    );
                    times[index].push(elapsed);
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "page read {kind} n={count} tokens={budget}: stream {:?} {} text bytes, demand {:?} {} text bytes",
                times[0][3], baseline.transferred, times[1][3], candidate.transferred
            );
        }
        let ids = [
            "missing1", "hidden", "excluded", "missing2", "long1", "long2", "empty", "long1",
            "missing3",
        ]
        .map(str::to_owned);
        let (_, baseline) = read_fixture(&store, &schema, &ids, 1000, false).await;
        let (_, candidate) = read_fixture(&store, &schema, &ids, 1000, true).await;
        assert_eq!(
            (&baseline.pages, &baseline.omitted, baseline.remaining),
            (&candidate.pages, &candidate.omitted, candidate.remaining)
        );
        assert_eq!(
            candidate
                .pages
                .iter()
                .map(|(id, _)| id.as_str())
                .collect::<Vec<_>>(),
            ["long1", "empty"]
        );
        assert_eq!(candidate.omitted, ["long2", "long1"]);
        sqlx::query(&format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        ))
        .execute(store.pool())
        .await
        .unwrap();
    }
}
