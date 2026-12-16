use hs_core::Result;
use jiff::Timestamp;
use sqlx::{FromRow, postgres::PgRow};

use crate::{PgStore, db, to_pg_time, types::optional_moment};

/// A bank selected for a background task.
#[derive(Debug, FromRow)]
pub struct BankWork {
    pub schema_name: String,
    pub bank_id: String,
}

/// A mental model with one or both scheduled refresh modes.
#[derive(Debug)]
pub struct CronModel {
    pub bank: BankWork,
    pub mental_model_id: String,
    pub refresh_cron: Option<String>,
    pub last_refreshed_at: Option<Timestamp>,
    pub full_refresh_cron: Option<String>,
    pub last_full_refreshed_at: Option<Timestamp>,
}

impl PgStore {
    /// Discover banks with unconsolidated facts and no pending consolidation.
    ///
    /// # Errors
    /// Propagates any database error.
    pub async fn banks_needing_consolidation(&self) -> Result<Vec<BankWork>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as("SELECT * FROM public.banks_needing_consolidation()")
            .fetch_all(&mut *conn)
            .await
            .map_err(db)
    }

    /// Discover banks with attachments created in the half-open time window.
    ///
    /// # Errors
    /// Propagates invalid timestamps and database errors.
    pub async fn banks_with_attachments_in_window(
        &self,
        after: Timestamp,
        before: Timestamp,
    ) -> Result<Vec<BankWork>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as("SELECT * FROM public.banks_with_attachments_in_window($1, $2)")
            .bind(to_pg_time(after)?)
            .bind(to_pg_time(before)?)
            .fetch_all(&mut *conn)
            .await
            .map_err(db)
    }

    /// Discover configured cron refreshes with no corresponding operation in flight.
    ///
    /// # Errors
    /// Propagates database and timestamp decoding errors.
    pub async fn mental_models_with_cron(&self) -> Result<Vec<CronModel>> {
        let mut conn = self.acquire().await?;
        sqlx::query("SELECT * FROM public.mental_models_with_cron()")
            .fetch_all(&mut *conn)
            .await
            .map_err(db)?
            .iter()
            .map(decode_cron_model)
            .collect()
    }
}

fn decode_cron_model(row: &PgRow) -> Result<CronModel> {
    use sqlx::Row;

    Ok(CronModel {
        bank: BankWork::from_row(row).map_err(db)?,
        mental_model_id: row.try_get("mental_model_id").map_err(db)?,
        refresh_cron: row.try_get("refresh_cron").map_err(db)?,
        last_refreshed_at: optional_moment(row, "last_refreshed_at")?,
        full_refresh_cron: row.try_get("full_refresh_cron").map_err(db)?,
        last_full_refreshed_at: optional_moment(row, "last_full_refreshed_at")?,
    })
}
