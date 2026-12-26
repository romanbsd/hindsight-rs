//! PostgreSQL worker discovery, notification, ownership and recovery.
use crate::{
    PgStore, Schema, db,
    operations::{notify_work, update_parent},
    to_pg_time,
};
use hs_core::{ClaimStamp, Error, RequestContext, Result, WorkerClaim};
use jiff::Timestamp;
use sqlx::{
    Connection, PgConnection,
    postgres::{PgListener, PgPoolOptions},
};

/// Session advisory lock, released when its dedicated connection closes.
pub struct WorkerLease(PgConnection);
impl WorkerLease {
    /// Acquire another named session lock on this dedicated connection.
    /// # Errors
    /// Propagates database failures.
    pub async fn try_lock(&mut self, key: &str) -> Result<bool> {
        sqlx::query_scalar("SELECT pg_try_advisory_lock(hashtextextended($1,0))")
            .bind(key)
            .fetch_one(&mut self.0)
            .await
            .map_err(db)
    }

    /// Release a session lock before reusing the connection for another tenant.
    /// # Errors
    /// Propagates database failures or a missing lock.
    pub async fn unlock(&mut self, key: &str) -> Result<()> {
        let locked: bool = sqlx::query_scalar("SELECT pg_advisory_unlock(hashtextextended($1,0))")
            .bind(key)
            .fetch_one(&mut self.0)
            .await
            .map_err(db)?;
        if !locked {
            return Err(Error::Conflict(
                "Maintenance advisory lock was not held".into(),
            ));
        }
        Ok(())
    }

    /// Verify that the connection holding the session lock is still alive.
    /// # Errors
    /// Propagates connection errors.
    pub async fn check(&mut self) -> Result<()> {
        sqlx::query("SELECT 1")
            .execute(&mut self.0)
            .await
            .map_err(db)?;
        Ok(())
    }
}

/// Dedicated connection for committed queue notifications.
pub struct WorkListener(PgListener);
impl WorkListener {
    /// Receive a schema name, or `None` after a reconnect (requiring a full scan).
    /// # Errors
    /// Propagates connection errors.
    pub async fn recv(&mut self) -> Result<Option<String>> {
        Ok(self
            .0
            .try_recv()
            .await
            .map_err(db)?
            .map(|notice| notice.payload().to_owned()))
    }
}

pub(crate) fn database_error_code(error: &Error) -> Option<std::borrow::Cow<'_, str>> {
    if let Error::Db(source) = error {
        return source
            .downcast_ref::<sqlx::Error>()?
            .as_database_error()?
            .code();
    }
    None
}

/// Check an error produced by a tenant being removed during discovery or execution.
#[must_use]
pub fn missing_relation(error: &Error) -> bool {
    database_error_code(error).is_some_and(|code| matches!(code.as_ref(), "42P01" | "3F000"))
}

pub(crate) fn probe_lock_conflict(error: &Error) -> bool {
    database_error_code(error).is_some_and(|code| matches!(code.as_ref(), "55P03" | "40P01"))
}

impl PgStore {
    /// Check database connectivity for service readiness.
    /// # Errors
    /// Propagates storage errors.
    pub async fn ping(&self) -> Result<()> {
        self.ping_acquire_time().await.map(|_| ())
    }

    /// Check readiness and report the pool acquisition duration separately.
    /// # Errors
    /// Propagates pool and database errors.
    pub async fn ping_acquire_time(&self) -> Result<std::time::Duration> {
        let started = std::time::Instant::now();
        let mut conn = self.acquire().await?;
        let elapsed = started.elapsed();
        sqlx::query("SELECT 1")
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        Ok(elapsed)
    }

    /// Discover tenant schemas with the operation table, including public if migrated.
    /// # Errors
    /// Propagates storage errors.
    pub async fn worker_schemas(&self) -> Result<Vec<String>> {
        let mut conn = self.acquire().await?;
        sqlx::query_scalar("SELECT n.nspname FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE c.relname='async_operations' AND c.relkind='r' ORDER BY n.nspname").fetch_all(&mut *conn).await.map_err(db)
    }

    /// Discover migrated schemas from the caller's allowed tenant catalog (D-101).
    /// # Errors
    /// Propagates storage errors.
    pub async fn worker_schemas_for(&self, names: &[&str]) -> Result<Vec<String>> {
        if names.is_empty() {
            return Ok(Vec::new());
        }
        for name in names {
            Schema::new(name)?;
        }
        let mut conn = self.acquire().await?;
        sqlx::query_scalar("SELECT DISTINCT allowed.name FROM unnest($1::text[]) AS allowed(name) JOIN pg_catalog.pg_class c ON c.oid=pg_catalog.to_regclass(format('%I.async_operations',allowed.name)) AND c.relkind='r' ORDER BY allowed.name")
            .bind(names).fetch_all(&mut *conn).await.map_err(db)
    }

    /// Cheap existence probe for ready work; the claim query remains authoritative.
    /// # Errors
    /// Propagates storage errors.
    pub async fn schema_has_work(&self, s: &Schema<'_>, types: &[&str]) -> Result<bool> {
        let mut conn = self.acquire().await?;
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {} WHERE status='pending' AND task_payload IS NOT NULL AND operation_type=ANY($1) AND (next_retry_at IS NULL OR next_retry_at<=now()))",s.qualify("async_operations")))).bind(types).fetch_one(&mut *conn).await.map_err(db)
    }

    /// Probe ready work in bounded chunks of authorized schemas. The claim
    /// statement remains authoritative if work changes after the probe.
    /// # Errors
    /// Rejects invalid schema names and propagates database errors.
    pub async fn schemas_with_work(&self, names: &[&str], types: &[&str]) -> Result<Vec<String>> {
        Ok(self
            .ready_operation_types(names, types, false)
            .await?
            .into_iter()
            .map(|(name, _)| name)
            .collect())
    }

    /// Return a readiness hint for each schema. When requested, probe each
    /// eligible type with EXISTS, so queue depth cannot inflate the result.
    /// Unfiltered probes and individual DDL fallback return None to allow all eligible types.
    /// # Errors
    /// Rejects invalid schemas and propagates storage errors.
    pub async fn ready_operation_types(
        &self,
        names: &[&str],
        types: &[&str],
        by_type: bool,
    ) -> Result<Vec<(String, Option<Vec<String>>)>> {
        if names.is_empty() || types.is_empty() {
            return Ok(Vec::new());
        }
        let mut ready = Vec::new();
        for chunk in names.chunks(32) {
            if by_type || chunk.len() >= 4 {
                let result = self.probe_work_chunk(chunk, types, by_type).await;
                match result {
                    Ok(rows) => {
                        ready.extend(rows);
                        continue;
                    }
                    Err(error) if missing_relation(&error) || probe_lock_conflict(&error) => {}
                    Err(error) => return Err(error),
                }
            }
            for name in chunk {
                let schema = Schema::new(name)?;
                match self.schema_has_work(&schema, types).await {
                    Ok(true) => ready.push(((*name).to_owned(), None)),
                    Ok(false) => {}
                    Err(error) if missing_relation(&error) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(ready)
    }

    async fn probe_work_chunk(
        &self,
        names: &[&str],
        types: &[&str],
        by_type: bool,
    ) -> Result<Vec<(String, Option<Vec<String>>)>> {
        let mut query = sqlx::QueryBuilder::new("WITH eligible AS (SELECT ");
        query.push_bind(types).push("::text[] AS types) ");
        for (index, name) in names.iter().enumerate() {
            let schema = Schema::new(name)?;
            if index > 0 {
                query.push(" UNION ALL ");
            }
            query.push("SELECT ").push_bind(*name).push("::text,");
            if by_type {
                query.push("ARRAY(SELECT kind FROM unnest(eligible.types) tasks(kind) WHERE EXISTS (SELECT 1 FROM ");
            } else {
                query.push("NULL::text[] FROM eligible WHERE EXISTS (SELECT 1 FROM ");
            }
            query.push(schema.qualify("async_operations"))
                .push(" WHERE status='pending' AND task_payload IS NOT NULL AND (next_retry_at IS NULL OR next_retry_at<=now()) AND ");
            if by_type {
                query.push("operation_type=kind)) FROM eligible");
            } else {
                query.push("operation_type=ANY(eligible.types))");
            }
        }
        // Release locks on other tenants before falling back to the original
        // individual probe when a schema is undergoing DDL.
        let mut conn = self.acquire().await?;
        let mut tx = conn.begin_with("BEGIN READ ONLY").await.map_err(db)?;
        sqlx::query("SET LOCAL lock_timeout = '250ms'")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let result = query
            .build_query_as::<(String, Option<Vec<String>>)>()
            .persistent(false)
            .fetch_all(&mut *tx)
            .await;
        match result {
            Ok(mut rows) => {
                tx.commit().await.map_err(db)?;
                rows.retain(|(_, types)| types.as_ref().is_none_or(|values| !values.is_empty()));
                Ok(rows)
            }
            Err(error) => {
                tx.rollback().await.map_err(db)?;
                Err(db(error))
            }
        }
    }

    /// Listen on a dedicated connection pool so a sleeping worker does not consume a data slot.
    /// # Errors
    /// Propagates connection and LISTEN errors.
    pub async fn listen_work(&self) -> Result<WorkListener> {
        let pool = PgPoolOptions::new()
            .max_connections(1)
            .connect_with((*self.pool().connect_options()).clone())
            .await
            .map_err(db)?;
        let mut listener = PgListener::connect_with(&pool).await.map_err(db)?;
        listener.listen("hs_work").await.map_err(db)?;
        Ok(WorkListener(listener))
    }

    /// Acquire a named session advisory lock without occupying a pooled data connection.
    /// # Errors
    /// Propagates connection errors.
    pub async fn try_worker_lease(&self, key: &str) -> Result<Option<WorkerLease>> {
        let mut conn = self.worker_lease_connection().await?;
        Ok(conn.try_lock(key).await?.then_some(conn))
    }

    /// Open a dedicated session for a sequence of advisory locks. Dropping
    /// this connection releases any held locks, including on cancellation.
    /// # Errors
    /// Propagates connection errors.
    pub async fn worker_lease_connection(&self) -> Result<WorkerLease> {
        PgConnection::connect_with(&self.pool().connect_options())
            .await
            .map(WorkerLease)
            .map_err(db)
    }

    /// Acquire the exclusive lease of a worker ID.
    /// # Errors
    /// Propagates connection and advisory-lock errors.
    pub async fn try_worker_identity_lease(&self, worker: &str) -> Result<Option<WorkerLease>> {
        self.try_worker_lease(&format!("hs-worker:{worker}")).await
    }

    /// Lock and verify a worker claim before a bank commit. Direct callers have no claim.
    /// # Errors
    /// Returns `Cancelled` for a retired claim; propagates database errors.
    pub async fn require_worker_claim_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        claim: Option<&WorkerClaim>,
    ) -> Result<()> {
        let Some(claim) = claim else { return Ok(()) };
        let live:Option<bool>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT true FROM {} WHERE bank_id=$1 AND operation_id=$2 AND status='processing' AND worker_id=$3 AND claimed_at=$4 FOR UPDATE",s.qualify("async_operations"))))
            .bind(bank).bind(claim.operation_id).bind(&claim.worker_id).bind(to_pg_time(claim.claimed_at)?).fetch_optional(conn).await.map_err(db)?;
        if live.is_none() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    /// Return only claims that are no longer owned by this worker.
    /// # Errors
    /// Propagates PostgreSQL and timestamp errors.
    pub async fn invalid_claims(
        &self,
        s: &Schema<'_>,
        worker: &str,
        claims: &[ClaimStamp],
    ) -> Result<Vec<ClaimStamp>> {
        if claims.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<_> = claims.iter().map(|claim| claim.operation_id).collect();
        let stamps = claims
            .iter()
            .map(|claim| to_pg_time(claim.claimed_at))
            .collect::<Result<Vec<_>>>()?;
        let mut conn = self.acquire().await?;
        let positions: Vec<i64> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT c.position FROM unnest($2::uuid[],$3::timestamptz[]) WITH ORDINALITY c(id,stamp,position) WHERE NOT EXISTS (SELECT 1 FROM {} o WHERE o.operation_id=c.id AND o.claimed_at=c.stamp AND o.status='processing' AND o.worker_id=$1)",s.qualify("async_operations"))))
            .bind(worker).bind(ids).bind(stamps).fetch_all(&mut *conn).await.map_err(db)?;
        positions
            .into_iter()
            .map(|position| {
                usize::try_from(position - 1)
                    .ok()
                    .and_then(|index| claims.get(index).copied())
                    .ok_or_else(|| anyhow::anyhow!("Invalid claim position").into())
            })
            .collect()
    }

    /// Requeue claims at shutdown, or spend a retry for recovered crash claims.
    /// Batch-managed Python operations are left to the reference batch poller.
    /// # Errors
    /// Propagates database errors.
    pub async fn reclaim_worker_claims(
        &self,
        s: &Schema<'_>,
        worker: &str,
        max_retries: Option<i64>,
        before: Option<Timestamp>,
    ) -> Result<u64> {
        let table = s.qualify("async_operations");
        let before = before.map(to_pg_time).transpose()?;
        let eligible = "worker_id=$1 AND status='processing' AND result_metadata->>'batch_id' IS NULL AND ($2::timestamptz IS NULL OR claimed_at IS NULL OR claimed_at<$2)";
        let banks: Vec<String> = {
            let mut conn = self.acquire().await?;
            sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT DISTINCT bank_id FROM {table} WHERE {eligible} ORDER BY bank_id"
            )))
            .bind(worker)
            .bind(before)
            .fetch_all(&mut *conn)
            .await
            .map_err(db)?
        };
        let mut recovered = 0;
        for bank in banks {
            recovered += crate::bank_commit!(self, s,&bank,async |tx| {
                let (count,pending,parents): (i64,bool,Vec<String>) = sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH recovered AS (UPDATE {table} SET status=CASE WHEN $3::bigint IS NOT NULL AND retry_count >= $3 THEN 'failed' ELSE 'pending' END,
                    retry_count=CASE WHEN $3::bigint IS NOT NULL AND retry_count < $3 THEN retry_count+1 ELSE retry_count END,
                    error_message=CASE WHEN $3::bigint IS NOT NULL AND retry_count >= $3 THEN 'Worker recovery exhausted retries' ELSE error_message END,
                    completed_at=CASE WHEN $3::bigint IS NOT NULL AND retry_count >= $3 THEN clock_timestamp() ELSE NULL END,
                    worker_id=NULL,claimed_at=NULL,updated_at=clock_timestamp()
                    WHERE {eligible} AND bank_id=$4 RETURNING status,result_metadata->>'parent_operation_id' AS parent_id) SELECT count(*),coalesce(bool_or(status='pending'),false),ARRAY(SELECT DISTINCT parent_id FROM recovered WHERE status='failed' AND parent_id IS NOT NULL ORDER BY parent_id) FROM recovered")))
                    .bind(worker).bind(before).bind(max_retries).bind(&bank).fetch_one(&mut **tx).await.map_err(db)?;
                for parent in &parents {
                    update_parent(tx,s,&bank,Some(parent)).await?;
                }
                if pending {
                    notify_work(tx,s).await?;
                }
                u64::try_from(count).map_err(|error| anyhow::Error::from(error).into())
            }).await?;
        }
        Ok(recovered)
    }

    /// Reap eligible claims across schemas, acquiring each abandoned worker's
    /// identity lease once while recovering all of its candidate banks.
    /// # Errors
    /// Propagates cancellation and storage errors, except for removed tenants.
    pub async fn reclaim_stale_workers(
        &self,
        schemas: &[String],
        cutoff: Timestamp,
        retries: i64,
        ctx: &RequestContext,
    ) -> Result<u64> {
        let mut candidates = std::collections::BTreeMap::<String, Vec<&str>>::new();
        for name in schemas {
            ctx.check_cancelled()?;
            let schema = Schema::new(name)?;
            match self.stale_worker_ids(&schema, cutoff).await {
                Ok(workers) => {
                    for worker in workers {
                        candidates.entry(worker).or_default().push(name);
                    }
                }
                Err(error) if missing_relation(&error) => {}
                Err(error) => return Err(error),
            }
        }
        let mut recovered = 0;
        for (worker, names) in candidates {
            ctx.check_cancelled()?;
            let Some(_lease) = self.try_worker_identity_lease(&worker).await? else {
                continue;
            };
            for name in names {
                ctx.check_cancelled()?;
                let schema = Schema::new(name)?;
                match self
                    .reclaim_worker_claims(&schema, &worker, Some(retries), Some(cutoff))
                    .await
                {
                    Ok(count) => recovered += count,
                    Err(error) if missing_relation(&error) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(recovered)
    }

    /// Find older default Rust worker IDs whose leases may have been lost.
    /// # Errors
    /// Propagates database errors.
    pub async fn stale_worker_ids(&self, s: &Schema<'_>, cutoff: Timestamp) -> Result<Vec<String>> {
        let mut conn = self.acquire().await?;
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT DISTINCT worker_id FROM {} WHERE status='processing' AND worker_id LIKE 'hs-rs:%' AND claimed_at<$1",s.qualify("async_operations")))).bind(to_pg_time(cutoff)?).fetch_all(&mut *conn).await.map_err(db)
    }
}
