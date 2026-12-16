use hs_core::types::FactType;
use serde::{Deserialize, de::value::StrDeserializer};
use sqlx::{
    Decode, Encode, Postgres, Type,
    encode::IsNull,
    error::BoxDynError,
    postgres::{PgArgumentBuffer, PgTypeInfo, PgValueRef},
};

/// `SQLx` adapter for the existing PostgreSQL `fact_type` text columns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PgFactType(pub FactType);

impl Type<Postgres> for PgFactType {
    fn type_info() -> PgTypeInfo {
        <&str as Type<Postgres>>::type_info()
    }

    fn compatible(ty: &PgTypeInfo) -> bool {
        <&str as Type<Postgres>>::compatible(ty)
    }
}

impl Encode<'_, Postgres> for PgFactType {
    fn encode_by_ref(&self, buf: &mut PgArgumentBuffer) -> Result<IsNull, BoxDynError> {
        self.0.as_str().encode_by_ref(buf)
    }
}

impl<'r> Decode<'r, Postgres> for PgFactType {
    fn decode(value: PgValueRef<'r>) -> Result<Self, BoxDynError> {
        let text = <&str as Decode<Postgres>>::decode(value)?;
        let fact_type =
            FactType::deserialize(StrDeserializer::<serde::de::value::Error>::new(text))?;
        Ok(Self(fact_type))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::TypeInfo;

    #[test]
    fn binds_fact_types_as_existing_text_values() {
        assert_eq!(PgFactType::type_info().name(), "TEXT");
        for (domain, stored) in [
            (FactType::World, "world"),
            (FactType::Experience, "experience"),
            (FactType::Observation, "observation"),
        ] {
            let mut buffer = PgArgumentBuffer::default();
            assert!(matches!(
                PgFactType(domain).encode_by_ref(&mut buffer).unwrap(),
                IsNull::No
            ));
            assert_eq!(&buffer[..], stored.as_bytes());
            let decoded =
                FactType::deserialize(StrDeserializer::<serde::de::value::Error>::new(stored))
                    .unwrap();
            assert_eq!(decoded, domain);
        }
    }
}

use hs_core::{Error, Result as StoreResult};
use jiff::Timestamp;
use serde::de::DeserializeOwned;
use sqlx::{Row, postgres::PgRow, types::Json};
use time::OffsetDateTime;

use crate::db;

/// Convert a domain timestamp at the PostgreSQL boundary.
///
/// # Errors
///
/// Returns an error if the timestamp is outside the SQL adapter's range.
pub fn to_pg_time(value: Timestamp) -> StoreResult<OffsetDateTime> {
    OffsetDateTime::from_unix_timestamp_nanos(value.as_nanosecond())
        .map_err(|error| Error::BadRequest(format!("Invalid PostgreSQL timestamp: {error}")))
}

/// Convert the database timestamp's instant to the domain timestamp.
///
/// # Errors
///
/// Returns an error if the value is outside the domain's timestamp range.
pub fn from_pg_time(value: OffsetDateTime) -> StoreResult<Timestamp> {
    Timestamp::from_nanosecond(value.unix_timestamp_nanos())
        .map_err(|error| Error::Db(Box::new(error)))
}

pub(crate) fn moment(row: &PgRow, column: &str) -> StoreResult<Timestamp> {
    from_pg_time(row.try_get(column).map_err(db)?)
}

pub(crate) fn optional_moment(row: &PgRow, column: &str) -> StoreResult<Option<Timestamp>> {
    row.try_get::<Option<OffsetDateTime>, _>(column)
        .map_err(db)?
        .map(from_pg_time)
        .transpose()
}

pub(crate) fn json<T: DeserializeOwned>(row: &PgRow, column: &str) -> StoreResult<T> {
    Ok(row.try_get::<Json<T>, _>(column).map_err(db)?.0)
}

pub(crate) fn optional_json<T: DeserializeOwned>(
    row: &PgRow,
    column: &str,
) -> StoreResult<Option<T>> {
    Ok(row
        .try_get::<Option<Json<T>>, _>(column)
        .map_err(db)?
        .map(|value| value.0))
}

/// A bounded offset page for repository lists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Page {
    pub(crate) offset: i64,
    pub(crate) limit: i64,
}

impl Page {
    /// Construct a page with a maximum size of 1,000.
    ///
    /// # Errors
    ///
    /// Rejects negative offsets and sizes outside 1 through 1,000.
    pub fn new(offset: i64, limit: i64) -> StoreResult<Self> {
        if offset < 0 || !(1..=1_000).contains(&limit) {
            return Err(Error::BadRequest("Invalid page offset or size".into()));
        }
        Ok(Self { offset, limit })
    }

    pub(crate) fn finish<T>(self, mut items: Vec<T>) -> Paged<T> {
        let limit = usize::try_from(self.limit).unwrap_or(1_000);
        let next_offset = (items.len() > limit).then(|| self.offset.saturating_add(self.limit));
        items.truncate(limit);
        Paged { items, next_offset }
    }
}

impl Default for Page {
    fn default() -> Self {
        Self {
            offset: 0,
            limit: 100,
        }
    }
}

/// A deterministic repository page and the offset of the next page, if any.
#[derive(Debug, PartialEq, Eq)]
pub struct Paged<T> {
    pub items: Vec<T>,
    pub next_offset: Option<i64>,
}
