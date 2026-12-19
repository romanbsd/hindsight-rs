//! Shared in-memory and PostgreSQL tag visibility rules.

use hs_core::{
    Error, Result,
    types::{TagGroup, TagsMatch},
};
use sqlx::{Postgres, QueryBuilder};

pub(crate) const MAX_TAG_FILTER_NODES: usize = 1024;

/// A top-level tag predicate followed by zero or more compound groups.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TagFilter {
    pub tags: Vec<String>,
    pub mode: TagsMatch,
    pub groups: Vec<TagGroup>,
}

impl TagFilter {
    /// Evaluate the same predicate used by PostgreSQL.
    #[must_use]
    pub fn matches(&self, tags: Option<&[String]>) -> bool {
        let tags = tags.unwrap_or_default();
        (self.tags.is_empty() && self.mode != TagsMatch::Exact
            || matches_leaf(tags, &self.tags, self.mode))
            && self.groups.iter().all(|group| matches_group(tags, group))
    }

    /// Validate the bound on the number and nesting depth of compound groups.
    /// # Errors
    /// Rejects filters too complex to resolve or bind safely.
    pub fn validate(&self) -> Result<()> {
        let mut budget = MAX_TAG_FILTER_NODES;
        for group in &self.groups {
            validate_group(group, 0, &mut budget)?;
        }
        Ok(())
    }

    /// Append predicates against a trusted SQL expression of type `varchar[]`.
    ///
    /// # Errors
    ///
    /// Rejects filters large enough to exhaust query parameters or nesting resources.
    pub fn push_sql<'a>(
        &'a self,
        sql: &mut QueryBuilder<'a, Postgres>,
        column: &'static str,
    ) -> Result<()> {
        self.validate()?;
        if !self.tags.is_empty() || self.mode == TagsMatch::Exact {
            sql.push(" AND ");
            push_leaf(sql, column, &self.tags, self.mode);
        }
        for group in &self.groups {
            sql.push(" AND ");
            push_group(sql, column, group);
        }
        Ok(())
    }
}

fn matches_leaf(tags: &[String], wanted: &[String], mode: TagsMatch) -> bool {
    if tags.is_empty() {
        return match mode {
            TagsMatch::Any | TagsMatch::All => true,
            TagsMatch::Exact => wanted.is_empty(),
            TagsMatch::AnyStrict | TagsMatch::AllStrict => false,
        };
    }
    match mode {
        TagsMatch::Any | TagsMatch::AnyStrict => wanted.iter().any(|tag| tags.contains(tag)),
        TagsMatch::All | TagsMatch::AllStrict => wanted.iter().all(|tag| tags.contains(tag)),
        TagsMatch::Exact => {
            wanted.iter().all(|tag| tags.contains(tag))
                && tags.iter().all(|tag| wanted.contains(tag))
        }
    }
}

fn matches_group(tags: &[String], group: &TagGroup) -> bool {
    match group {
        TagGroup::Leaf {
            tags: wanted,
            r#match: mode,
            ..
        } => matches_leaf(tags, wanted, *mode),
        TagGroup::And { and } => and.iter().all(|child| matches_group(tags, child)),
        TagGroup::Or { or } => or.iter().any(|child| matches_group(tags, child)),
        TagGroup::Not { not } => !matches_group(tags, not),
    }
}

fn push_leaf<'a>(
    sql: &mut QueryBuilder<'a, Postgres>,
    column: &str,
    tags: &'a [String],
    mode: TagsMatch,
) {
    sql.push("(").push(column);
    if mode == TagsMatch::Exact && tags.is_empty() {
        sql.push(" IS NULL OR ").push(column).push(" = '{}')");
        return;
    }
    let include_untagged = matches!(mode, TagsMatch::Any | TagsMatch::All);
    if include_untagged {
        sql.push(" IS NULL OR ").push(column).push(" = '{}' OR ");
    } else {
        // D-041: exact predicates are Boolean on NULL, including under NOT.
        sql.push(" IS NOT NULL AND ")
            .push(column)
            .push(" <> '{}' AND ");
    }
    let operator = if matches!(mode, TagsMatch::Any | TagsMatch::AnyStrict) {
        " && "
    } else {
        " @> "
    };
    sql.push(column)
        .push(operator)
        .push_bind(tags)
        .push("::varchar[]");
    if mode == TagsMatch::Exact {
        sql.push(" AND ")
            .push(column)
            .push(" <@ ")
            .push_bind(tags)
            .push("::varchar[]");
    }
    sql.push(")");
}

fn push_group<'a>(sql: &mut QueryBuilder<'a, Postgres>, column: &str, group: &'a TagGroup) {
    match group {
        TagGroup::Leaf {
            tags,
            r#match: mode,
            ..
        } => push_leaf(sql, column, tags, *mode),
        TagGroup::Not { not } => {
            sql.push("(NOT ");
            push_group(sql, column, not);
            sql.push(")");
        }
        TagGroup::And { and } => push_join(sql, column, and, " AND ", "TRUE"),
        TagGroup::Or { or } => push_join(sql, column, or, " OR ", "FALSE"),
    }
}

fn push_join<'a>(
    sql: &mut QueryBuilder<'a, Postgres>,
    column: &str,
    children: &'a [TagGroup],
    join: &str,
    empty: &str,
) {
    sql.push("(");
    if let Some((first, others)) = children.split_first() {
        push_group(sql, column, first);
        for child in others {
            sql.push(join);
            push_group(sql, column, child);
        }
    } else {
        sql.push(empty);
    }
    sql.push(")");
}

fn validate_group(group: &TagGroup, depth: usize, budget: &mut usize) -> Result<()> {
    if depth > 32 || *budget == 0 {
        return Err(Error::BadRequest("Tag filter is too complex".into()));
    }
    *budget -= 1;
    match group {
        TagGroup::Leaf { .. } => Ok(()),
        TagGroup::Not { not } => validate_group(not, depth + 1, budget),
        TagGroup::And { and: children } | TagGroup::Or { or: children } => children
            .iter()
            .try_for_each(|child| validate_group(child, depth + 1, budget)),
    }
}
