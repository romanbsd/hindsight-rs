//! Shared helpers for assembling LLM prompts.

use std::borrow::Cow;

use crate::{Error, Result};

/// A reference prompt with the byte offsets of its substitution fields.
pub struct PromptTemplate {
    text: &'static str,
    fields: &'static [(usize, &'static str)],
}

impl PromptTemplate {
    /// Create a template from the source text and its fields in source order.
    #[must_use]
    pub const fn new(text: &'static str, fields: &'static [(usize, &'static str)]) -> Self {
        Self { text, fields }
    }

    /// Copy literal text and insert field values verbatim in one pass.
    ///
    /// # Errors
    ///
    /// Returns an error if a field value is missing or the field offsets do not match the text.
    pub fn render(&self, values: &[(&str, &str)]) -> Result<String> {
        let mut rendered = String::with_capacity(self.text.len());
        let mut end = 0;
        for &(start, name) in self.fields {
            let literal = self.text.get(end..start).ok_or_else(invalid_template)?;
            let remaining = self
                .text
                .get(start..)
                .and_then(|text| text.strip_prefix('{'))
                .and_then(|text| text.strip_prefix(name))
                .and_then(|text| text.strip_prefix('}'))
                .ok_or_else(invalid_template)?;
            let (_, value) = values
                .iter()
                .find(|(field, _)| *field == name)
                .ok_or_else(|| Error::BadRequest(format!("Missing prompt field: {name}")))?;
            rendered.push_str(literal);
            rendered.push_str(value);
            end = self.text.len() - remaining.len();
        }
        rendered.push_str(&self.text[end..]);
        Ok(rendered)
    }
}

fn invalid_template() -> Error {
    anyhow::anyhow!("Prompt field does not match its source offset").into()
}

/// Double an isolated opening or closing brace. Existing brace runs are preserved.
/// Use when inserting text into an intermediate template that will still be formatted.
#[must_use]
pub fn escape_for_prompt(text: &str) -> String {
    let mut chars = text.chars().peekable();
    let mut previous = None;
    let mut escaped = String::with_capacity(text.len());
    while let Some(ch) = chars.next() {
        escaped.push(ch);
        if matches!(ch, '{' | '}') && previous != Some(ch) && chars.peek() != Some(&ch) {
            escaped.push(ch);
        }
        previous = Some(ch);
    }
    escaped
}

/// Append a default language rule only when there is no explicit language.
#[must_use]
pub fn default_language_section(default_rule: &str, language: Option<&str>) -> String {
    if language.is_none_or(str::is_empty) {
        format!("{default_rule}\n\n")
    } else {
        String::new()
    }
}

/// Produce the reference server's directive for an explicit output language.
#[must_use]
pub fn output_language_directive(language: Option<&str>) -> String {
    language.filter(|value| !value.is_empty()).map_or_else(String::new, |language| {
        format!("\n\nIMPORTANT: Respond exclusively in {language}. Translate any source content into {language}. All output text — including fact text, observations, entity names, and the final response — must be in {language}.")
    })
}

/// Maximum number of source characters included in a fact's prompt context.
pub const PROMPT_CONTEXT_MAX_CHARS: usize = 200;

/// Cap a fact's prompt context at 200 Unicode characters.
#[must_use]
pub fn truncate_context_for_prompt(context: Option<&str>) -> Option<Cow<'_, str>> {
    context.map(|text| {
        text.char_indices()
            .nth(PROMPT_CONTEXT_MAX_CHARS)
            .map_or(Cow::Borrowed(text), |(end, _)| {
                Cow::Owned(format!("{}...", &text[..end]))
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_each_placeholder_once_without_rewriting_values() {
        let template = PromptTemplate::new(
            "前 {name} {next} {name} { literal }",
            &[(4, "name"), (11, "next"), (18, "name")],
        );
        assert_eq!(
            template
                .render(&[("name", "{next}"), ("next", "{name}")])
                .unwrap(),
            "前 {next} {name} {next} { literal }"
        );
        assert!(matches!(
            template.render(&[("name", "only one field")]),
            Err(Error::BadRequest(_))
        ));
        assert!(
            PromptTemplate::new("前 {name}", &[(1, "name")])
                .render(&[("name", "value")])
                .is_err()
        );
    }

    #[test]
    fn escaping_preserves_existing_brace_runs() {
        let escaped = escape_for_prompt(r#"{{{keep}}} {"猫":1} {{keep}}"#);
        assert_eq!(escaped, r#"{{{keep}}} {{"猫":1}} {{keep}}"#);
        assert_eq!(escape_for_prompt(&escaped), escaped);
    }

    #[test]
    fn language_rules_are_exclusive() {
        assert_eq!(default_language_section("Default", None), "Default\n\n");
        assert_eq!(default_language_section("Default", Some("Spanish")), "");
        assert_eq!(output_language_directive(Some("")), "");
        assert_eq!(
            output_language_directive(Some("Spanish")),
            "\n\nIMPORTANT: Respond exclusively in Spanish. Translate any source content into Spanish. All output text — including fact text, observations, entity names, and the final response — must be in Spanish."
        );
    }
}
