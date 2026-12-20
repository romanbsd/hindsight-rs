//! Shared HTTP query values with endpoint-specific validation policies.
use crate::{ApiResult, AppState, error::validation, extract::BankPath};
use hs_core::{
    Error,
    types::{TagGroup, TagsMatch},
};
use hs_store::tags::TagFilter;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
#[serde(default)]
pub(crate) struct Paging {
    pub limit: i64,
    pub offset: i64,
}

impl Default for Paging {
    fn default() -> Self {
        Self {
            limit: 100,
            offset: 0,
        }
    }
}

pub(crate) fn check_offset(offset: i64) -> ApiResult<()> {
    if offset < 0 {
        return Err(validation(
            json!(["query", "offset"]),
            "Input should be greater than or equal to 0",
            "greater_than_equal",
        ));
    }
    Ok(())
}

pub(crate) fn check_limit(limit: i64, minimum: i64, maximum: i64) -> ApiResult<i64> {
    if limit < minimum {
        return Err(validation(
            json!(["query", "limit"]),
            format!("Input should be greater than or equal to {minimum}"),
            "greater_than_equal",
        ));
    }
    Ok(limit.min(maximum))
}

impl Paging {
    pub fn checked(&self, maximum: i64, minimum: i64) -> ApiResult<(i64, i64)> {
        let limit = check_limit(self.limit, minimum, maximum)?;
        check_offset(self.offset)?;
        Ok((self.offset, limit))
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct TagQuery {
    pub tags: Vec<String>,
    pub tags_match: TagsMatch,
    pub tag_groups: Option<String>,
}
impl TagQuery {
    fn groups(raw: Option<&str>, detailed: bool) -> ApiResult<Vec<TagGroup>> {
        raw.map(serde_json::from_str)
            .transpose()
            .map(Option::unwrap_or_default)
            .map_err(|error| {
                Error::BadRequest(if detailed {
                    format!("Invalid tag_groups: {error}")
                } else {
                    "Invalid tag_groups JSON".into()
                })
                .into()
            })
    }

    fn into_filter(self, groups: Vec<TagGroup>) -> TagFilter {
        TagFilter {
            tags: self.tags,
            mode: self.tags_match,
            groups,
        }
    }

    // Memory/document queries require exclusive flat or compound tags.
    pub fn filter(self) -> ApiResult<TagFilter> {
        let raw = self
            .tag_groups
            .as_deref()
            .filter(|value| !value.trim().is_empty());
        if raw.is_some() && !self.tags.is_empty() {
            return Err(Error::BadRequest("'tags' and 'tag_groups' are mutually exclusive. Use 'tag_groups' for compound filtering.".into()).into());
        }
        let groups = Self::groups(raw, false)?;
        let filter = self.into_filter(groups);
        filter.validate()?;
        Ok(filter)
    }

    // Model/page search permits combined flat and compound tags.
    pub fn combined(self) -> ApiResult<TagFilter> {
        let groups = Self::groups(
            self.tag_groups
                .as_deref()
                .filter(|value| !value.trim().is_empty()),
            true,
        )?;
        let filter = self.into_filter(groups);
        filter.validate()?;
        Ok(filter)
    }

    // The observation tree treats an explicit empty string as malformed JSON.
    pub fn observation(self) -> ApiResult<TagFilter> {
        let groups = Self::groups(self.tag_groups.as_deref(), false)?;
        Ok(self.into_filter(groups))
    }

    pub async fn resolved(self, s: &AppState, path: &BankPath) -> ApiResult<TagFilter> {
        Ok(s.engine
            .resolve_browse_tags(&path.bank, self.filter()?, &path.ctx)
            .await?)
    }
}
