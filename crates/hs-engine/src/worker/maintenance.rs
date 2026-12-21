//! Advisory-lock coordinated periodic work.
use super::{Transition, after, jitter};
use crate::MemoryEngine;
use hs_core::{RequestContext, Result, types::AsyncOperation};
use hs_store::{GraphMaintenanceBatch, OperationOutcome, RetentionTable, Schema, missing_relation};
use std::{sync::Arc, time::Duration};
use tokio::{
    task::JoinSet,
    time::{Instant, MissedTickBehavior},
};
use tokio_util::sync::CancellationToken;

#[derive(Clone, Copy)]
enum Job {
    Consolidation,
    Cron,
    Retention,
    Graph,
    Vector,
    StaleWorkers,
}
impl Job {
    fn name(self) -> &'static str {
        match self {
            Self::Consolidation => "consolidation",
            Self::Cron => "mental-model-cron",
            Self::Retention => "retention",
            Self::Graph => "graph",
            Self::Vector => "vector",
            Self::StaleWorkers => "stale-workers",
        }
    }
    fn period(self, engine: &MemoryEngine) -> Duration {
        Duration::from_secs(match self {
            Self::Consolidation => {
                u64::try_from(engine.config.consolidation_reconcile_interval_seconds)
                    .unwrap_or(300)
                    .max(1)
            }
            Self::Cron | Self::Graph => 60,
            Self::Retention => u64::try_from(engine.config.retention_sweep_interval_seconds)
                .unwrap_or(3600)
                .max(1),
            Self::StaleWorkers => 300,
            Self::Vector => 3600,
        })
    }
}

pub(super) async fn run(
    engine: Arc<MemoryEngine>,
    schemas: Option<Arc<[String]>>,
    stop: CancellationToken,
) {
    let mut tasks = JoinSet::new();
    for job in [
        Job::Consolidation,
        Job::Cron,
        Job::Retention,
        Job::Graph,
        Job::Vector,
        Job::StaleWorkers,
    ] {
        if matches!(job, Job::Retention) && engine.config.retention_sweep_interval_seconds == 0 {
            continue;
        }
        let engine = engine.clone();
        let schemas = schemas.clone();
        let stop = stop.child_token();
        tasks.spawn_local(async move{
            let jitter_max=u64::try_from(engine.config.maintenance_start_jitter_seconds).unwrap_or_default();
            let initial=jitter(jitter_max/2).min(Duration::from_secs(jitter_max));
            tokio::select!{()=stop.cancelled()=>return,()=tokio::time::sleep(initial)=>{}}
            let mut ticks=tokio::time::interval(job.period(&engine));ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop{
                tokio::select!{()=stop.cancelled()=>return,_=ticks.tick()=>{}}
                let work=Box::pin(run_once(&engine,job,schemas.as_deref(),&stop));
                tokio::select!{()=stop.cancelled()=>return,result=work=>if let Err(error)=result{tracing::warn!(job=job.name(),%error,"Maintenance tick failed")}}
            }
        });
    }
    stop.cancelled().await;
    tasks.shutdown().await;
}
async fn run_once(
    engine: &MemoryEngine,
    job: Job,
    schemas: Option<&[String]>,
    stop: &CancellationToken,
) -> Result<()> {
    let names = match schemas {
        Some(schemas) => std::borrow::Cow::Borrowed(schemas),
        None => std::borrow::Cow::Owned(engine.worker_schemas().await?),
    };
    if matches!(job, Job::Retention) {
        return retention(engine, &names, stop).await;
    }
    if matches!(job, Job::StaleWorkers) {
        // Reaping already acquires a lease per stale worker ID. Preserve the
        // batched candidate sweep across this process's authorized schemas.
        let ctx = RequestContext {
            internal: true,
            transport: hs_core::Transport::System,
            cancel: stop.child_token(),
            ..Default::default()
        };
        return reap(engine, &names, &ctx).await;
    }
    if names.is_empty() {
        return Ok(());
    }
    let mut lease = engine.store.worker_lease_connection().await?;
    for name in names.iter() {
        let ctx = RequestContext {
            cancel: stop.child_token(),
            ..RequestContext::internal(name)
        };
        ctx.check_cancelled()?;
        let key = maintenance_key(job, name);
        if !lease.try_lock(&key).await? {
            continue;
        }
        let schema = Schema::new(name)?;
        let result = match job {
            Job::Consolidation => engine.reconcile_consolidations(&ctx).await.map(|_| ()),
            Job::Cron => engine
                .reconcile_mental_model_refreshes(&ctx)
                .await
                .map(|_| ()),
            Job::Graph => engine
                .store
                .reconcile_graph_maintenance(&schema)
                .await
                .map(|_| ()),
            Job::Vector => engine.store.reconcile_vector_maintenance(&schema).await,
            Job::StaleWorkers | Job::Retention => unreachable!("batched jobs handled above"),
        };
        // No unlock round trip is needed for a single schema; dropping the
        // dedicated connection releases its final lock.
        if names.len() > 1 {
            lease.unlock(&key).await?;
        }
        if let Err(error) = result
            && !missing_relation(&error)
        {
            return Err(error);
        }
    }
    Ok(())
}

fn maintenance_key(job: Job, name: &str) -> String {
    format!("hs-maintenance:{}:{name}", job.name())
}

async fn retention(
    engine: &MemoryEngine,
    schemas: &[String],
    stop: &CancellationToken,
) -> Result<()> {
    let config = &engine.config;
    let policies = [
        (RetentionTable::Operations, config.operation_retention_days),
        (RetentionTable::AuditLog, config.audit_log_retention_days),
        (RetentionTable::LlmRequests, config.llm_trace_retention_days),
        (
            RetentionTable::SessionTurns,
            if config.enable_sessions {
                config.session_retention_days
            } else {
                0
            },
        ),
        (
            RetentionTable::SessionMoments,
            if config.enable_sessions {
                config.session_retention_days
            } else {
                0
            },
        ),
    ]
    .into_iter()
    .filter(|(_, days)| *days > 0)
    .map(|(table, days)| Ok((table, i32::try_from(days).map_err(anyhow::Error::from)?)))
    .collect::<Result<Vec<_>>>()?;
    let candidates = engine
        .store
        .scoped_retention_plan(schemas, &policies)
        .await?;
    if candidates.is_empty() {
        return Ok(());
    }
    let multiple = candidates.len() > 1;
    let mut lease = engine.store.worker_lease_connection().await?;
    for (name, policies) in candidates {
        let ctx = RequestContext {
            cancel: stop.child_token(),
            ..RequestContext::internal(&name)
        };
        ctx.check_cancelled()?;
        let key = maintenance_key(Job::Retention, &name);
        if !lease.try_lock(&key).await? {
            continue;
        }
        let schema = Schema::new(&name)?;
        for (table, cutoff) in policies {
            ctx.check_cancelled()?;
            let limit = match table {
                RetentionTable::SessionTurns | RetentionTable::SessionMoments => 1000,
                _ => config.operation_cleanup_batch_size.clamp(1, 10000),
            };
            let result = if table == hs_store::RetentionTable::Operations {
                engine
                    .store
                    .prune_operations_with_archives(&schema, cutoff, limit)
                    .await
                    .map(|rows| {
                        rows.into_iter()
                            .filter_map(|(bank, key)| key.map(|key| (bank, key)))
                            .collect::<Vec<_>>()
                    })
            } else {
                engine
                    .store
                    .delete_expired_rows(&schema, table, cutoff, limit)
                    .await
                    .map(|_| Vec::new())
            };
            match result {
                Ok(archives) => {
                    for (bank, key) in archives {
                        if let Err(error) = engine.delete_bank_file(&bank, &key, &ctx).await {
                            tracing::warn!(%error,"Could not remove expired export archive");
                        }
                    }
                }
                Err(error) if missing_relation(&error) => {}
                Err(error) => return Err(error),
            }
        }
        if multiple {
            lease.unlock(&key).await?;
        }
    }
    Ok(())
}
async fn reap(engine: &MemoryEngine, schemas: &[String], ctx: &RequestContext) -> Result<()> {
    // Only generated Rust worker IDs share this advisory lease contract. Use a
    // conservative minimum age so a Python worker is never reclaimed by age alone.
    let config = &engine.config;
    let limit = config
        .retain_wall_timeout
        .max(config.consolidation_wall_timeout)
        .max(config.reflect_wall_timeout)
        .max(86400);
    let cutoff = jiff::Timestamp::now()
        .checked_sub(Duration::from_secs(
            u64::try_from(limit).map_err(anyhow::Error::from)?,
        ))
        .map_err(anyhow::Error::from)?;
    engine
        .store
        .reclaim_stale_workers(schemas, cutoff, config.worker_max_retries.max(0), ctx)
        .await?;
    Ok(())
}
pub(super) async fn graph_task(
    engine: &MemoryEngine,
    schema: &Schema<'_>,
    op: &AsyncOperation,
    ctx: &RequestContext,
) -> Result<Transition> {
    let config = engine.resolver.resolve(&op.bank_id, ctx).await?;
    let deadline = Instant::now() + Duration::from_secs(240);
    let mut total = GraphMaintenanceBatch::default();
    loop {
        ctx.check_cancelled()?;
        let batch = engine
            .store
            .graph_maintenance_batch(
                schema,
                &op.bank_id,
                ctx.worker_claim.as_ref(),
                config.semantic_link_min_similarity,
            )
            .await?;
        total.relink_units_processed += batch.relink_units_processed;
        total.relink_links_added += batch.relink_links_added;
        total.entities_examined += batch.entities_examined;
        total.orphan_entities_pruned += batch.orphan_entities_pruned;
        total.stale_cooccurrences_pruned += batch.stale_cooccurrences_pruned;
        total.queues_drained = batch.queues_drained;
        if batch.queues_drained {
            return Transition::completed(&total);
        }
        if Instant::now() >= deadline {
            return Ok(Transition::new(OperationOutcome::Retry {
                at: after(Duration::from_secs(1))?,
                message: None,
                consume_retry: false,
            }));
        }
    }
}
