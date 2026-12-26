use hs_core::{Error, RequestContext, Result};

/// A PostgreSQL schema selected by the authenticated tenant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Schema<'a>(&'a str);

impl<'a> Schema<'a> {
    /// Validate a schema name without relying on PostgreSQL identifier truncation.
    ///
    /// # Errors
    ///
    /// Rejects identifiers outside the reference tenant naming rules and reserved schemas.
    pub fn new(name: &'a str) -> Result<Self> {
        let mut bytes = name.bytes();
        if name.len() > 63
            || !bytes
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
            || !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || name.starts_with("pg_")
            || name == "information_schema"
        {
            return Err(Error::BadRequest("Invalid PostgreSQL tenant schema".into()));
        }
        Ok(Self(name))
    }

    /// Resolve the request's explicit schema or the single-tenant default.
    ///
    /// # Errors
    ///
    /// Rejects invalid schema names.
    pub fn from_context(ctx: &'a RequestContext) -> Result<Self> {
        Self::new(ctx.schema.as_deref().unwrap_or("public"))
    }

    /// The single-tenant schema.
    #[must_use]
    pub const fn public() -> Schema<'static> {
        Schema("public")
    }

    /// The unquoted schema name, for bind parameters and catalog queries.
    #[must_use]
    pub const fn as_str(self) -> &'a str {
        self.0
    }

    /// Quote and qualify a repository table or index name.
    #[must_use]
    pub fn qualify(self, name: &str) -> String {
        format!("{}.{}", quote_ident(self.0), quote_ident(name))
    }
}

/// Quote one PostgreSQL identifier, including embedded double quotes.
#[must_use]
pub fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// Quote a literal pattern fragment for PostgreSQL LIKE/ILIKE with the default escape.
pub(crate) fn escape_like(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if matches!(c, '\\' | '%' | '_') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_escaping_distinguishes_literals_and_tag_globs() {
        let input = r"α%_\*";
        assert_eq!(super::escape_like(input), r"α\%\_\\*");
        assert_eq!(crate::tags::tag_pattern(input), r"α\%\_\\%");
        assert_eq!(crate::tags::tag_pattern(""), "");
    }

    #[test]
    fn schema_identifiers_cannot_change_statement_structure() {
        assert_eq!(
            Schema::new("Mixed_123").unwrap().qualify("test"),
            "\"Mixed_123\".\"test\""
        );
        assert_eq!(quote_ident("a\"b"), "\"a\"\"b\"");
        for name in [
            "",
            "1tenant",
            "tenant; DROP SCHEMA",
            "pg_catalog",
            "information_schema",
        ] {
            assert!(Schema::new(name).is_err());
        }
        assert!(Schema::new(&"a".repeat(64)).is_err());
    }
}
