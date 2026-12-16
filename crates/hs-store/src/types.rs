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
