use crate::to_pg_time;
use crate::{PgStore, Schema, db, types::moment};
use hs_core::{Error, Result, types::JsonObject};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::Row;
use std::collections::BTreeMap;
use tokio::time::{Instant, timeout_at};

/// Aggregates for a single UTC time bucket.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct MemoryBucket {
    pub world: i64,
    pub experience: i64,
    pub observation: i64,
}

impl PgStore {
    /// Count facts in UTC minute, hour, or day buckets.
    /// # Errors
    /// Rejects unsupported timestamp fields and returns query failures.
    pub async fn bank_memory_timeseries(
        &self,
        s: &Schema<'_>,
        bank: &str,
        time_field: &str,
        trunc: &str,
        start: Timestamp,
        end: Option<Timestamp>,
    ) -> Result<BTreeMap<Timestamp, MemoryBucket>> {
        self.bank_memory_timeseries_scoped(
            s,
            bank,
            time_field,
            trunc,
            start,
            end,
            &crate::tags::TagFilter::default(),
        )
        .await
    }

    /// Count facts in UTC time buckets inside a tag scope.
    /// # Errors
    /// Rejects unsupported timestamps and invalid filters or database failures.
    #[allow(clippy::too_many_arguments)] // Existing time-series request plus the trusted scope.
    pub async fn bank_memory_timeseries_scoped(
        &self,
        s: &Schema<'_>,
        bank: &str,
        time_field: &str,
        trunc: &str,
        start: Timestamp,
        end: Option<Timestamp>,
        scope: &crate::tags::TagFilter,
    ) -> Result<BTreeMap<Timestamp, MemoryBucket>> {
        let field = match time_field {
            "created_at" => "created_at",
            "mentioned_at" => "coalesce(mentioned_at,created_at)",
            "occurred_start" => "coalesce(occurred_start,created_at)",
            _ => return Err(Error::BadRequest("Invalid time field".into())),
        };
        if !matches!(trunc, "minute" | "hour" | "day") {
            return Err(Error::BadRequest("Invalid time bucket".into()));
        }
        let units = s.qualify("memory_units");
        let mut conn = self.acquire().await?;
        let mut query = sqlx::QueryBuilder::new("SELECT date_trunc(");
        query.push_bind(trunc).push(format!(",{field},'UTC') AS bucket,count(*) FILTER (WHERE fact_type='world') AS world,count(*) FILTER (WHERE fact_type='experience') AS experience,count(*) FILTER (WHERE fact_type='observation') AS observation FROM {units} WHERE bank_id=")).push_bind(bank).push(format!(" AND {field}>=")).push_bind(to_pg_time(start)?);
        if let Some(end) = end {
            query
                .push(format!(" AND {field}<"))
                .push_bind(to_pg_time(end)?);
        }
        scope.push_sql(&mut query, "tags")?;
        query.push(" GROUP BY bucket ORDER BY bucket");
        let rows = query.build().fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter()
            .map(|row| {
                Ok((
                    moment(row, "bucket")?,
                    MemoryBucket {
                        world: row.try_get("world").map_err(db)?,
                        experience: row.try_get("experience").map_err(db)?,
                        observation: row.try_get("observation").map_err(db)?,
                    },
                ))
            })
            .collect()
    }

    /// Compute the optional statistics for a bounded time window using one
    /// shared deadline. Expensive aggregate queries may omit their own result.
    /// # Errors
    /// Returns any database error other than query deadline expiration.
    pub async fn bank_summary_aggregates(
        &self,
        s: &Schema<'_>,
        bank: &str,
        start: Timestamp,
        end: Timestamp,
    ) -> Result<JsonObject> {
        let units = s.qualify("memory_units");
        let documents = s.qualify("documents");
        let unit_entities = s.qualify("unit_entities");
        let entities = s.qualify("entities");
        let timestamp = "coalesce(mentioned_at,created_at)";
        let window = format!(
            "(SELECT id,text,fact_type,proof_count,{timestamp} AS ts FROM {units}
            WHERE bank_id=$1 AND {timestamp}>=$2 AND {timestamp}<$3) AS mu"
        );
        let docs = format!(
            "(SELECT tags FROM {documents} WHERE bank_id=$1 AND created_at>=$2 AND created_at<$3) AS d"
        );
        let formatted_time =
            "to_char(ts AT TIME ZONE 'UTC','YYYY-MM-DD\"T\"HH24:MI:SS.US') || '+00:00'";
        let queries=[
            ("first_memory",format!("SELECT jsonb_build_object('text',text,'time',{formatted_time},'proof_count',NULL) FROM {window} ORDER BY ts LIMIT 1")),
            ("documents",format!("SELECT to_jsonb(count(*)) FROM {docs}")),
            ("harnesses",format!("SELECT coalesce(jsonb_agg(jsonb_build_object('name',name,'count',n) ORDER BY n DESC,name),'[]')
                FROM (SELECT substr(tag,9) name,count(*) n FROM {docs},unnest(tags) tag WHERE tag LIKE 'harness:%' GROUP BY tag) names")),
            ("strongest_observation",format!("SELECT jsonb_build_object('text',text,'time',{formatted_time},'proof_count',coalesce(nullif(proof_count,0),1))
                FROM {window} WHERE fact_type='observation' ORDER BY proof_count DESC NULLS LAST,ts LIMIT 1")),
            ("entities",format!("SELECT coalesce(jsonb_agg(jsonb_build_object('name',name,'count',n) ORDER BY n DESC,name),'[]')
                FROM (SELECT e.canonical_name name,count(*) n FROM {window}
                    JOIN {unit_entities} ue ON ue.unit_id=mu.id JOIN {entities} e ON ue.entity_id=e.id
                    GROUP BY e.canonical_name ORDER BY n DESC,name LIMIT 50) names")),
        ];
        let mut conn = self.acquire().await?;
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        let mut values = JsonObject::new();
        let start = to_pg_time(start)?;
        let end = to_pg_time(end)?;
        for (key, sql) in queries {
            let result = timeout_at(
                deadline,
                sqlx::query_scalar::<_, Value>(sqlx::AssertSqlSafe(sql.clone()))
                    .bind(bank)
                    .bind(start)
                    .bind(end)
                    .fetch_optional(&mut *conn),
            )
            .await;
            let mut value = match result {
                Ok(result) => result.map_err(db)?.unwrap_or(Value::Null),
                Err(_) => Value::Null,
            };
            // The JSON aggregate's two quoted memories carry known timestamp fields.
            if let Some(timestamp) = value.get("time").and_then(Value::as_str) {
                let parsed = timestamp
                    .parse::<Timestamp>()
                    .map_err(|error| Error::Other(anyhow::Error::new(error)))?;
                value["time"] = Value::String(hs_core::time::isoformat_utc(parsed));
            }
            values.insert(key.into(), value);
        }
        Ok(values)
    }
}
