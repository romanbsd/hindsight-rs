use crate::{Schema, db};
use hs_core::{Result, telemetry::Telemetry};
use metrics::Label;
use sqlx::PgPool;
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

type Counts = BTreeMap<(&'static str, Vec<(String, String)>), i64>;
pub(crate) struct BacklogMonitor {
    stop: CancellationToken,
    task: tokio::task::JoinHandle<()>,
}
impl BacklogMonitor {
    pub(crate) fn start(pool: PgPool, telemetry: Arc<Telemetry>, per_bank: bool) -> Self {
        let stop = CancellationToken::new();
        let cancelled = stop.clone();
        let task = tokio::spawn(async move {
            let mut previous = Counts::new();
            loop {
                let result = tokio::select! {()=cancelled.cancelled()=>return,result=collect(&pool,per_bank)=>result};
                match result {
                    Ok(current) => {
                        for (key, count) in &current {
                            record(&telemetry, key, *count);
                        }
                        for key in previous.keys().filter(|key| !current.contains_key(*key)) {
                            record(&telemetry, key, 0);
                        }
                        previous = current;
                    }
                    Err(error) => tracing::warn!(%error, "Backlog metrics refresh failed"),
                }
                tokio::select! {()=cancelled.cancelled()=>return,()=tokio::time::sleep(Duration::from_secs(30))=>{}}
            }
        });
        Self { stop, task }
    }
    pub(crate) async fn shutdown(mut self) {
        self.stop.cancel();
        let _ = (&mut self.task).await;
    }
}
impl Drop for BacklogMonitor {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}
#[allow(clippy::cast_precision_loss)] // Metric counts use f64 by design.
fn record(metrics: &Telemetry, key: &(&'static str, Vec<(String, String)>), count: i64) {
    let labels: Vec<_> = key.1.iter().map(Label::from).collect();
    metrics.gauge(key.0, &labels, count as f64);
}
async fn collect(pool: &PgPool, per_bank: bool) -> Result<Counts> {
    let schemas:Vec<String>=sqlx::query_scalar("SELECT n.nspname FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE c.relname='async_operations' AND c.relkind='r' ORDER BY n.nspname").fetch_all(pool).await.map_err(db)?;
    let mut counts = Counts::new();
    for name in schemas {
        let s = Schema::new(&name)?;
        let bank = if per_bank { "bank_id" } else { "NULL::text" };
        let ops:Vec<(Option<String>,String,String,i64)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT {bank},operation_type,status,count(*) FROM {} WHERE status IN ('pending','processing','failed') GROUP BY 1,2,3",s.qualify("async_operations")))).fetch_all(pool).await.map_err(db)?;
        let consolidation:Vec<(Option<String>,i64,i64)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT {bank},count(*) FILTER(WHERE consolidated_at IS NULL AND consolidation_failed_at IS NULL),count(*) FILTER(WHERE consolidation_failed_at IS NOT NULL) FROM {} WHERE fact_type IN ('world','experience') GROUP BY 1",s.qualify("memory_units")))).fetch_all(pool).await.map_err(db)?;
        for (bank, op, status, count) in ops {
            let mut labels = labels(&name, bank);
            labels.extend([("operation_type".into(), op), ("status".into(), status)]);
            counts.insert(("hindsight_async_operations", labels), count);
        }
        for (bank, pending, failed) in consolidation {
            let labels = labels(&name, bank);
            counts.insert(("hindsight_consolidation_backlog", labels.clone()), pending);
            counts.insert(("hindsight_consolidation_failed", labels), failed);
        }
    }
    Ok(counts)
}
fn labels(schema: &str, bank: Option<String>) -> Vec<(String, String)> {
    let mut labels = vec![("tenant".into(), schema.to_owned())];
    if let Some(bank) = bank {
        labels.push(("bank_id".into(), bank));
    }
    labels
}
