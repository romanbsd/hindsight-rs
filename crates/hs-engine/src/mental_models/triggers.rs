//! Cron discovery, exact scope staleness and deduplicated automatic enqueueing.
use super::{RefreshMode, refresh::refresh_not_before};
use crate::MemoryEngine;
use croner::Cron;
use hs_core::{Error, RequestContext, Result, time::utc_now};
use hs_store::{PgStore, Schema};
use jiff::{Timestamp, tz::TimeZone};
use std::{
    collections::{BTreeMap, HashMap},
    str::FromStr,
};

impl MemoryEngine {
    /// Evaluate the scheduled refreshes for the caller's tenant, or all tenants
    /// during an internal unscoped worker sweep. Due full refreshes take precedence.
    /// # Errors
    /// Propagates discovery and database errors. Invalid legacy cron expressions
    /// are reported and skipped without blocking other models.
    pub async fn reconcile_mental_model_refreshes(&self, ctx: &RequestContext) -> Result<usize> {
        self.reconcile_mental_model_refreshes_at(utc_now(), ctx)
            .await
    }

    /// Evaluate schedules at the supplied database-independent clock instant.
    /// # Errors
    /// Propagates discovery and database failures.
    #[allow(clippy::too_many_lines)] // Discovery and locked revalidation form one scheduling flow.
    pub async fn reconcile_mental_model_refreshes_at(
        &self,
        now: Timestamp,
        ctx: &RequestContext,
    ) -> Result<usize> {
        ctx.check_cancelled()?;
        let scoped = ctx
            .schema
            .as_deref()
            .or_else(|| (!ctx.internal).then_some(self.config.database_schema.as_str()));
        let rows = if let Some(schema) = scoped {
            self.store
                .mental_models_with_cron_in(&Schema::new(schema)?)
                .await?
        } else {
            self.store.mental_models_with_cron().await?
        };
        let mut fires = HashMap::<String, Option<Timestamp>>::new();
        let mut banks = BTreeMap::<(String, String), Vec<String>>::new();
        for row in rows {
            ctx.check_cancelled()?;
            if due_schedule(
                row.refresh_cron.as_deref(),
                row.full_refresh_cron.as_deref(),
                row.last_refreshed_at,
                row.last_full_refreshed_at,
                now,
                &mut fires,
            )
            .is_none()
            {
                continue;
            }
            banks
                .entry((row.bank.schema_name, row.bank.bank_id))
                .or_default()
                .push(row.mental_model_id);
        }
        let mut scheduled = 0;
        for ((schema, bank), ids) in banks {
            let s = Schema::new(&schema)?;
            let scoped_ctx = ctx.derive(|ctx| ctx.schema = Some(schema.clone()));
            let config = self.resolver.resolve(&bank, &scoped_ctx).await?;
            for chunk in ids.chunks(128) {
                ctx.check_cancelled()?;
                let enqueued = self
                    .store
                    .with_bank_commit(&s, &bank, async |tx| {
                        let candidates =
                            PgStore::cron_refresh_candidates_in(tx, &s, &bank, chunk).await?;
                        let mut due = Vec::new();
                        let mut regular = Vec::new();
                        for model in &candidates {
                            match due_schedule(
                                model.trigger.refresh_cron.as_deref(),
                                model.trigger.full_refresh_cron.as_deref(),
                                Some(model.last_refreshed_at()),
                                model.last_full_refreshed_at,
                                now,
                                &mut fires,
                            ) {
                                Some(DueSchedule::Full) => {
                                    due.push((model, Some(RefreshMode::Full)));
                                }
                                Some(DueSchedule::Regular) => regular.push(model),
                                None => {}
                            }
                        }
                        let stale =
                            PgStore::stale_cron_candidates_in(tx, &s, &bank, &regular).await?;
                        due.extend(
                            regular
                                .iter()
                                .filter(|model| stale.contains(model.id()))
                                .map(|model| (*model, None)),
                        );
                        let requests = due
                            .into_iter()
                            .map(|(model, mode)| {
                                let at = refresh_not_before(
                                    model.last_refreshed_at(),
                                    model.trigger.min_refresh_interval_seconds,
                                    &config,
                                )?
                                .filter(|at| *at > now);
                                Ok((model.id(), mode, at))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        PgStore::enqueue_cron_batch_in(tx, &s, &bank, &requests).await
                    })
                    .await;
                match enqueued {
                    Ok(count) => scheduled += count,
                    Err(Error::NotFound(_)) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(scheduled)
    }
}

enum DueSchedule {
    Full,
    Regular,
}
fn due_schedule(
    regular: Option<&str>,
    full: Option<&str>,
    last: Option<Timestamp>,
    last_full: Option<Timestamp>,
    now: Timestamp,
    cache: &mut HashMap<String, Option<Timestamp>>,
) -> Option<DueSchedule> {
    if fired_since(full, last_full, now, cache) && (last_full.is_none() || last > last_full) {
        Some(DueSchedule::Full)
    } else if fired_since(regular, last, now, cache) {
        Some(DueSchedule::Regular)
    } else {
        None
    }
}

fn fired_since(
    expression: Option<&str>,
    last: Option<Timestamp>,
    now: Timestamp,
    cache: &mut HashMap<String, Option<Timestamp>>,
) -> bool {
    let Some(expression) = expression.filter(|e| !e.trim().is_empty()) else {
        return false;
    };
    if let Some(fire) = cache.get(expression) {
        return fire.is_some_and(|fire| last.is_none_or(|last| fire > last));
    }
    let fire = cache.entry(expression.to_owned()).or_insert_with(|| {
        let cron = match Cron::from_str(expression) {
            Ok(cron) => cron,
            Err(error) => {
                tracing::warn!(%error,"Skipping invalid mental-model cron");
                return None;
            }
        };
        cron.find_previous_occurrence(&now.to_zoned_datetime(TimeZone::UTC), false)
            .ok()
            .map(|date| date.timestamp())
    });
    fire.is_some_and(|fire| last.is_none_or(|last| fire > last))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn due_cron_uses_utc_and_ignores_invalid_legacy_patterns() {
        let now = "2025-01-02T12:01:00Z".parse().unwrap();
        let recently = "2025-01-02T12:00:30Z".parse().unwrap();
        let old = "2025-01-02T11:59:59Z".parse().unwrap();
        let mut cache = HashMap::new();
        assert!(fired_since(Some("0 * * * *"), Some(old), now, &mut cache));
        assert!(!fired_since(
            Some("0 * * * *"),
            Some(recently),
            now,
            &mut cache
        ));
        assert!(!fired_since(Some("invalid"), None, now, &mut cache));
        assert_eq!(cache.len(), 2);
    }
}
