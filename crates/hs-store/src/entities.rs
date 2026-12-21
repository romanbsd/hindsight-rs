use hs_core::{
    Error, Result,
    types::{Entity, EntityId, JsonObject},
};
use sqlx::{QueryBuilder, Row, postgres::PgRow, types::Json};
use uuid::Uuid;

use crate::{
    Page, Paged, PgStore, PgTx, Schema, db,
    types::{json, moment},
};

/// A tenant-scoped trigram candidate and the supplied name it matched.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityCandidate {
    pub input: String,
    pub entity: Entity,
    pub similarity: f32,
}

/// The fields needed to score a retain entity match.
#[derive(Clone, Debug, PartialEq)]
pub struct RetainEntityCandidate {
    pub input: String,
    pub id: EntityId,
    pub canonical_name: String,
    pub last_seen: jiff::Timestamp,
    pub similarity: f32,
}

/// Canonical entity data for a retention write.
#[derive(Clone, Debug)]
pub struct NewEntity {
    pub canonical_name: String,
    pub metadata: JsonObject,
    pub label: bool,
}

/// One ordered co-occurrence pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, sqlx::FromRow)]
pub struct Cooccurrence {
    pub entity_id_1: EntityId,
    pub entity_id_2: EntityId,
    pub cooccurrence_count: i32,
}

/// Entity graph nodes and their co-occurrence edges.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityGraph {
    pub entity: Entity,
    pub edges: Vec<Cooccurrence>,
}

impl PgStore {
    /// Find trigram candidates using the bank's non-label expression index.
    ///
    /// # Errors
    ///
    /// Rejects invalid bounds and propagates PostgreSQL errors.
    pub async fn find_entity_candidates(
        &self,
        s: &Schema<'_>,
        bank: &str,
        names: &[String],
        minimum: f32,
    ) -> Result<Vec<EntityCandidate>> {
        self.query_entity_candidates(s, bank, names, minimum, "e.*", |row| {
            Ok(EntityCandidate {
                input: row.try_get("input_name").map_err(db)?,
                similarity: row.try_get("similarity").map_err(db)?,
                entity: decode_entity(row)?,
            })
        })
        .await
    }

    /// Find the same trigram candidates with only the retain scoring fields.
    ///
    /// # Errors
    /// Rejects invalid bounds and propagates database errors.
    pub async fn find_retain_entity_candidates(
        &self,
        s: &Schema<'_>,
        bank: &str,
        names: &[String],
        minimum: f32,
    ) -> Result<Vec<RetainEntityCandidate>> {
        self.query_entity_candidates(
            s,
            bank,
            names,
            minimum,
            "e.id,e.canonical_name,e.last_seen",
            |row| {
                Ok(RetainEntityCandidate {
                    input: row.try_get("input_name").map_err(db)?,
                    id: row.try_get("id").map_err(db)?,
                    canonical_name: row.try_get("canonical_name").map_err(db)?,
                    last_seen: moment(row, "last_seen")?,
                    similarity: row.try_get("similarity").map_err(db)?,
                })
            },
        )
        .await
    }

    async fn query_entity_candidates<T>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        names: &[String],
        minimum: f32,
        projection: &str,
        decode: impl Fn(&PgRow) -> Result<T>,
    ) -> Result<Vec<T>> {
        if !(0.0..=1.0).contains(&minimum) {
            return Err(Error::BadRequest(
                "Trigram similarity must be between 0 and 1".into(),
            ));
        }
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let entities = s.qualify("entities");
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query("SELECT set_config('pg_trgm.similarity_threshold', $1, true)")
            .bind(minimum.to_string())
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let mut candidates = Vec::new();
        for batch in names.chunks(self.entity_candidate_batch) {
            let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
                "SELECT n.name AS input_name, found.* FROM unnest($1::text[]) WITH ORDINALITY n(name, position)
                 CROSS JOIN LATERAL (
                   SELECT {projection}, public.similarity(lower(e.canonical_name), lower(n.name)) AS similarity
                   FROM {entities} e WHERE e.bank_id = $2 AND e.entity_kind <> 'label'
                     AND lower(e.canonical_name) OPERATOR(public.%) lower(n.name)
                   ORDER BY similarity DESC, e.id LIMIT $3
                 ) found ORDER BY n.position, found.similarity DESC, found.id",
            ))).bind(batch).bind(bank).bind(self.entity_candidate_limit)
                .fetch_all(&mut *tx).await.map_err(db)?;
            for row in rows {
                candidates.push(decode(&row)?);
            }
        }
        tx.commit().await.map_err(db)?;
        Ok(candidates)
    }

    /// Insert entities in a bank write transaction, preserving input order.
    ///
    /// # Errors
    ///
    /// Propagates database and row decoding errors.
    pub async fn insert_entities(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        entities: &[NewEntity],
    ) -> Result<Vec<EntityId>> {
        if entities.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<_> = entities.iter().map(|_| Uuid::new_v4()).collect();
        let names: Vec<_> = entities
            .iter()
            .map(|entity| entity.canonical_name.as_str())
            .collect();
        let metadata: Vec<_> = entities
            .iter()
            .map(|entity| Json(&entity.metadata))
            .collect();
        let kinds: Vec<_> = entities
            .iter()
            .map(|entity| if entity.label { "label" } else { "regular" })
            .collect();
        let table = s.qualify("entities");
        let inserted = sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} (bank_id,id,canonical_name,metadata,entity_kind)
             SELECT $1,u.* FROM unnest($2::uuid[], $3::text[], $4::jsonb[], $5::text[]) u
             WHERE EXISTS (SELECT 1 FROM {} WHERE bank_id=$1)",
            s.qualify("banks"),
        )))
        .bind(bank)
        .bind(&ids)
        .bind(names)
        .bind(metadata)
        .bind(kinds)
        .execute(&mut **tx)
        .await
        .map_err(db)?
        .rows_affected();
        if usize::try_from(inserted).ok() != Some(entities.len()) {
            return Err(Error::NotFound("Bank does not exist".into()));
        }
        Ok(ids)
    }

    /// Increment mention counts and advance last-seen for the supplied IDs.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn bump_entity_stats(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        mentions: &[EntityId],
    ) -> Result<u64> {
        let counts: Vec<_> = mentions.iter().map(|id| (*id, 1)).collect();
        self.bump_entity_counts(tx, s, bank, &counts).await
    }

    /// Apply aggregated entity mention counts.
    ///
    /// # Errors
    /// Propagates invalid counts and PostgreSQL errors.
    pub async fn bump_entity_counts(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        mentions: &[(EntityId, i32)],
    ) -> Result<u64> {
        if mentions.iter().any(|(_, count)| *count <= 0) {
            return Err(Error::BadRequest("Entity counts must be positive".into()));
        }
        let (ids, counts): (Vec<_>, Vec<_>) = mentions.iter().copied().unzip();
        let table = s.qualify("entities");
        Ok(sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {table} e SET mention_count=e.mention_count+u.n::int,last_seen=clock_timestamp()
             FROM (SELECT id,sum(count) AS n FROM unnest($2::uuid[],$3::int[]) AS input(id,count) GROUP BY id) u
             WHERE e.bank_id=$1 AND e.id=u.id"
        ))).bind(bank).bind(ids).bind(counts).execute(&mut **tx).await.map_err(db)?.rows_affected())
    }

    /// Record entity co-occurrences, canonicalizing the pair order and combining duplicate pairs.
    ///
    /// # Errors
    ///
    /// Propagates database errors.
    pub async fn upsert_cooccurrences(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        pairs: &[(EntityId, EntityId)],
    ) -> Result<()> {
        let counts: Vec<_> = pairs.iter().map(|pair| (*pair, 1)).collect();
        self.upsert_cooccurrence_counts(tx, s, bank, &counts).await
    }

    /// Apply aggregated co-occurrence pair counts.
    ///
    /// # Errors
    /// Propagates invalid counts and PostgreSQL errors.
    pub async fn upsert_cooccurrence_counts(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        pairs: &[((EntityId, EntityId), i32)],
    ) -> Result<()> {
        if pairs.iter().any(|(_, count)| *count <= 0) {
            return Err(Error::BadRequest(
                "Co-occurrence counts must be positive".into(),
            ));
        }
        let (keys, counts): (Vec<_>, Vec<_>) = pairs.iter().copied().unzip();
        let (left, right): (Vec<_>, Vec<_>) = keys.into_iter().unzip();
        let table = s.qualify("entity_cooccurrences");
        let entities = s.qualify("entities");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} AS current (entity_id_1, entity_id_2, cooccurrence_count)
             SELECT least(u.a,u.b), greatest(u.a,u.b), sum(u.count)::int
             FROM unnest($2::uuid[], $3::uuid[], $4::int[]) u(a,b,count)
             JOIN {entities} e1 ON e1.id=u.a AND e1.bank_id=$1
             JOIN {entities} e2 ON e2.id=u.b AND e2.bank_id=$1
             WHERE u.a <> u.b GROUP BY least(u.a,u.b), greatest(u.a,u.b)
             ON CONFLICT (entity_id_1,entity_id_2) DO UPDATE SET
                cooccurrence_count=current.cooccurrence_count + EXCLUDED.cooccurrence_count,
                last_cooccurred=clock_timestamp()",
        )))
        .bind(bank)
        .bind(left)
        .bind(right)
        .bind(counts)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }

    /// Get edges incident to the supplied entity IDs within a bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn cooccurrences(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[EntityId],
    ) -> Result<Vec<Cooccurrence>> {
        let mut conn = self.acquire().await?;
        let table = s.qualify("entity_cooccurrences");
        let entities = s.qualify("entities");
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT c.entity_id_1,c.entity_id_2,c.cooccurrence_count FROM {table} c
             JOIN {entities} a ON a.id=c.entity_id_1 AND a.bank_id=$1
             JOIN {entities} b ON b.id=c.entity_id_2 AND b.bank_id=$1
             WHERE c.entity_id_1=ANY($2) OR c.entity_id_2=ANY($2)
             ORDER BY c.cooccurrence_count DESC, c.entity_id_1, c.entity_id_2",
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)
    }

    /// List entities, optionally matching a substring of the canonical name.
    ///
    /// # Errors
    ///
    /// Propagates database and decoding errors.
    pub async fn list_entities(
        &self,
        s: &Schema<'_>,
        bank: &str,
        search: Option<&str>,
        page: Page,
    ) -> Result<Paged<Entity>> {
        let mut conn = self.acquire().await?;
        let mut sql = QueryBuilder::new(format!(
            "SELECT * FROM {} WHERE bank_id=",
            s.qualify("entities")
        ));
        sql.push_bind(bank);
        if let Some(search) = search {
            sql.push(" AND strpos(lower(canonical_name), lower(")
                .push_bind(search)
                .push(")) > 0");
        }
        sql.push(" ORDER BY canonical_name,id LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_entity).collect::<Result<_>>()?))
    }

    /// Fetch one entity within its bank.
    ///
    /// # Errors
    ///
    /// Propagates database and decoding errors.
    pub async fn get_entity(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: EntityId,
    ) -> Result<Option<Entity>> {
        let mut conn = self.acquire().await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT * FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("entities")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_entity)
        .transpose()
    }

    /// Fetch an entity and its co-occurrence edges.
    ///
    /// # Errors
    ///
    /// Propagates database and decoding errors.
    pub async fn entity_graph(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: EntityId,
    ) -> Result<Option<EntityGraph>> {
        let Some(entity) = self.get_entity(s, bank, id).await? else {
            return Ok(None);
        };
        let edges = self.cooccurrences(s, bank, &[id]).await?;
        Ok(Some(EntityGraph { entity, edges }))
    }
}

pub(crate) fn decode_entity(row: &PgRow) -> Result<Entity> {
    Ok(Entity {
        id: row.try_get("id").map_err(db)?,
        canonical_name: row.try_get("canonical_name").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        metadata: json(row, "metadata")?,
        first_seen: moment(row, "first_seen")?,
        last_seen: moment(row, "last_seen")?,
        mention_count: row.try_get("mention_count").map_err(db)?,
        entity_kind: row.try_get("entity_kind").map_err(db)?,
    })
}
