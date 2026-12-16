use hs_core::{
    Error, Result,
    types::{Directive, MentalModel},
};
use jiff::Timestamp;
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use sqlx::{QueryBuilder, Row, postgres::PgRow, types::Json};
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
