//! D-054: Convert model output to typed facts before the storage stages.

use std::{
    borrow::Cow,
    collections::{BTreeSet, HashSet},
};

use hs_core::{
    config::EntityLabels,
    time::parse_iso,
    types::{FactType, JsonObject, LinkType},
};
use jiff::{Span, Timestamp, tz::TimeZone};
use serde_json::{Value, json};

use super::{
    BudgetReservation,
    chunk::placeholders,
    types::{Item, clean},
};

#[derive(Clone, Debug)]
pub(super) struct Mention {
    pub(super) text: String,
    pub(super) label: bool,
    pub(super) resolve: bool,
}

#[derive(Debug)]
pub(super) struct Fact {
    pub(super) text: String,
    pub(super) kind: FactType,
    pub(super) start: Option<Timestamp>,
    pub(super) end: Option<Timestamp>,
    pub(super) entities: Vec<Mention>,
    pub(super) causal: Vec<(usize, LinkType)>,
    pub(super) attachments: Vec<String>,
    pub(super) attachment_positions: Vec<usize>,
    pub(super) reviewed_tags: Option<Vec<String>>,
}

impl Fact {
    pub(super) fn text_signals(&self) -> Option<String> {
        let (first, rest) = self.entities.split_first()?;
        let mut text = String::with_capacity(
            first.text.len()
                + rest
                    .iter()
                    .map(|mention| 1 + mention.text.len())
                    .sum::<usize>(),
        );
        text.push_str(&first.text);
        for mention in rest {
            text.push(' ');
            text.push_str(&mention.text);
        }
        Some(text)
    }

    pub(super) fn chunk(text: &str) -> Self {
        let (attachments, attachment_positions) = attachments(text, None);
        Self {
            text: display_text(text),
            kind: FactType::World,
            start: None,
            end: None,
            entities: Vec::new(),
            causal: Vec::new(),
            attachments,
            attachment_positions,
            reviewed_tags: None,
        }
    }

    pub(super) fn owned_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.text.capacity())
            .saturating_add(
                self.entities
                    .iter()
                    .map(|mention| mention.text.capacity())
                    .sum::<usize>(),
            )
            .saturating_add(
                self.entities
                    .capacity()
                    .saturating_mul(size_of::<Mention>()),
            )
            .saturating_add(self.attachments.iter().map(String::capacity).sum::<usize>())
            .saturating_add(
                self.attachment_positions
                    .capacity()
                    .saturating_mul(size_of::<usize>()),
            )
            .saturating_add(
                self.attachments
                    .capacity()
                    .saturating_mul(size_of::<String>()),
            )
            .saturating_add(
                self.causal
                    .capacity()
                    .saturating_mul(size_of::<(usize, LinkType)>()),
            )
    }

    pub(super) fn with_caller_entities(&mut self, item: &Item) {
        let labels = &item.profile.labels;
        let mut seen = self
            .entities
            .iter()
            .map(|entity| entity.text.to_lowercase())
            .collect::<HashSet<_>>();
        self.entities
            .extend(item.input.entities.iter().flatten().filter_map(|entity| {
                let text = entity_name(entity.text.clone())?;
                if !seen.insert(text.to_lowercase()) {
                    return None;
                }
                Some(Mention {
                    label: labels.is_label(&text),
                    text,
                    resolve: item.input.resolve_entities,
                })
            }));
    }
}

/// Compiled entity label rules shared by every item using the same retain profile.
pub(super) struct LabelRules {
    groups: Vec<LabelGroup>,
}

struct LabelGroup {
    key: String,
    folded: String,
    tag: bool,
    field: LabelField,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LabelKind {
    Text,
    MultiText,
    Value,
    MultiValues,
    Map,
    Other,
}

struct LabelField {
    kind: LabelKind,
    optional: bool,
    description: Option<String>,
    allowed: Vec<String>,
    folded: HashSet<String>,
    fields: Vec<LabelGroup>,
}

impl LabelField {
    fn compile(spec: &Value) -> Self {
        let kind = match spec["type"].as_str() {
            Some("text") => LabelKind::Text,
            Some("multi-text") => LabelKind::MultiText,
            Some("value") => LabelKind::Value,
            Some("multi-values") => LabelKind::MultiValues,
            Some("map") => LabelKind::Map,
            Some(_) => LabelKind::Other,
            None if spec["free_values"] == true => LabelKind::Text,
            None if spec["multi_value"] == true => LabelKind::MultiValues,
            None => LabelKind::Value,
        };
        let allowed: Vec<_> = spec["values"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|value| value["value"].as_str().or_else(|| value.as_str()))
            .map(str::to_owned)
            .collect();
        let folded = allowed.iter().map(|value| value.to_lowercase()).collect();
        let fields = spec["fields"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(key, value)| LabelGroup::compile(key, value))
            .collect();
        Self {
            kind,
            optional: spec["optional"] != false,
            description: spec["description"].as_str().map(str::to_owned),
            allowed,
            folded,
            fields,
        }
    }

    fn matches(&self, name: &str) -> bool {
        match self.kind {
            LabelKind::Text | LabelKind::MultiText => !name.is_empty(),
            LabelKind::Map => name.split_once(':').is_some_and(|(key, value)| {
                let key = key.to_lowercase();
                self.fields
                    .iter()
                    .any(|field| field.folded == key && field.field.matches(value))
            }),
            _ => self.folded.contains(&name.to_lowercase()),
        }
    }

    fn entities(&self, value: &Value, path: &str, names: &mut Vec<String>) {
        if self.kind == LabelKind::Map {
            for value in values(value) {
                for field in &self.fields {
                    field.field.entities(
                        &value[&field.key],
                        &format!("{path}:{}", field.key),
                        names,
                    );
                }
            }
            return;
        }
        for text in values(value)
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
        {
            if !text.is_empty()
                && !["none", "null", "n/a"]
                    .iter()
                    .any(|marker| text.eq_ignore_ascii_case(marker))
                && self.matches(text)
            {
                names.push(clean(format!("{path}:{text}")));
            }
        }
    }

    fn schema(&self) -> Option<Value> {
        let field = match self.kind {
            LabelKind::Text | LabelKind::MultiText => json!({"type":"string"}),
            LabelKind::Map => {
                let properties: JsonObject = self
                    .fields
                    .iter()
                    .filter_map(|group| {
                        group.field.schema().map(|field| (group.key.clone(), field))
                    })
                    .collect();
                if properties.is_empty() {
                    return None;
                }
                json!({"type":"object","properties":properties})
            }
            _ => {
                if self.allowed.is_empty() {
                    return None;
                }
                json!({"type":"string","enum":self.allowed})
            }
        };
        let mut schema = if matches!(
            self.kind,
            LabelKind::MultiText | LabelKind::MultiValues | LabelKind::Map
        ) {
            json!({"type":"array","items":field})
        } else if self.kind == LabelKind::Text || self.optional {
            json!({"anyOf":[field,{"type":"null"}]})
        } else {
            field
        };
        if let Some(description) = &self.description {
            schema["description"] = json!(description);
        }
        Some(schema)
    }
}

impl LabelGroup {
    fn compile(key: &str, spec: &Value) -> Self {
        Self {
            key: key.into(),
            folded: key.to_lowercase(),
            tag: spec["tag"] == true,
            field: LabelField::compile(spec),
        }
    }
}

fn values(value: &Value) -> &[Value] {
    value
        .as_array()
        .map_or_else(|| std::slice::from_ref(value), Vec::as_slice)
}

impl LabelRules {
    pub(super) fn emits_tags(&self) -> bool {
        self.groups.iter().any(|group| group.tag)
    }
    pub(super) fn compile(labels: Option<&EntityLabels>) -> Self {
        let groups = labels.map_or(&[][..], EntityLabels::groups);
        Self {
            groups: groups
                .iter()
                .filter_map(|spec| {
                    spec["key"]
                        .as_str()
                        .map(|key| LabelGroup::compile(key, spec))
                })
                .collect(),
        }
    }

    pub(super) fn is_label(&self, text: &str) -> bool {
        text.split_once(':').is_some_and(|(prefix, name)| {
            let prefix = prefix.to_lowercase();
            self.groups
                .iter()
                .any(|group| group.folded == prefix && group.field.matches(name))
        })
    }

    pub(super) fn tags<'a>(&'a self, fact: &'a Fact) -> impl Iterator<Item = String> + 'a {
        fact.entities
            .iter()
            .filter(|entity| {
                entity.label
                    && entity.text.split_once(':').is_some_and(|(prefix, _)| {
                        let prefix = prefix.to_lowercase();
                        self.groups
                            .iter()
                            .any(|group| group.tag && group.folded == prefix)
                    })
            })
            .map(|entity| entity.text.clone())
    }

    pub(super) fn schema(&self) -> Option<Value> {
        let mut props = JsonObject::new();
        let mut required = Vec::new();
        for group in self.groups.iter().filter(|group| !group.key.is_empty()) {
            let Some(schema) = group.field.schema() else {
                continue;
            };
            if group.field.kind == LabelKind::Value && !group.field.optional {
                required.push(&group.key);
            }
            props.insert(group.key.clone(), schema);
        }
        (!props.is_empty()).then(|| json!({"type":"object","properties":props,"required":required}))
    }
}

pub(super) struct Parsed {
    pub(super) facts: Vec<Fact>,
    pub(super) malformed: usize,
    pub(super) total: usize,
    pub(super) foreign_keys: BTreeSet<String>,
}

const TEXT_KEYS: &[&str] = &["what", "factual_core", "text"];

pub(super) fn parse(
    raw: &[Value],
    text: &str,
    item: &Item,
    at: Option<Timestamp>,
    expected: &[String],
    reservation: &mut BudgetReservation,
) -> hs_core::Result<Parsed> {
    parse_rows(
        raw.iter().map(Cow::Borrowed),
        text,
        item,
        at,
        expected,
        reservation,
    )
}

/// Normalize rows preserving their original positions for causal links.
pub(super) fn parse_rows<'a>(
    raw: impl ExactSizeIterator<Item = Cow<'a, Value>>,
    text: &str,
    item: &Item,
    at: Option<Timestamp>,
    expected: &[String],
    reservation: &mut BudgetReservation,
) -> hs_core::Result<Parsed> {
    let mut result = Parsed {
        facts: Vec::new(),
        malformed: 0,
        total: raw.len(),
        foreign_keys: BTreeSet::new(),
    };
    let verbatim = item.profile.config.retain_extraction_mode == "verbatim";
    let mut positions = Vec::with_capacity(raw.len());
    for value in raw {
        let position = result.facts.len();
        let fact = value.as_object().and_then(|fields| {
            let what = TEXT_KEYS.iter().find_map(|key| nonempty(fields.get(*key)?));
            if !verbatim && what.is_none() {
                if !TEXT_KEYS.iter().any(|key| fields.contains_key(*key)) {
                    result.malformed += 1;
                    result
                        .foreign_keys
                        .extend(fields.keys().filter(|key| !expected.contains(key)).cloned());
                }
                return None;
            }
            Some(parse_fact(
                &value,
                what.unwrap_or_default(),
                text,
                item,
                at,
                &positions,
            ))
        });
        if !value.is_object() {
            result.malformed += 1;
        }
        positions.push(fact.as_ref().map(|_| position));
        if let Some(fact) = fact {
            reservation.add(fact.owned_bytes())?;
            result.facts.push(fact);
        }
    }
    if verbatim && result.facts.len() > 1 {
        let tail = result.facts.split_off(1);
        if let Some(first) = result.facts.first_mut() {
            let mut seen = first
                .entities
                .iter()
                .map(|entity| entity.text.to_lowercase())
                .collect::<HashSet<_>>();
            first.entities.extend(
                tail.into_iter()
                    .flat_map(|fact| fact.entities)
                    .filter(|entity| seen.insert(entity.text.to_lowercase())),
            );
        }
    }
    Ok(result)
}

fn entity_name(text: String) -> Option<String> {
    let text = clean(text).split_whitespace().collect::<Vec<_>>().join(" ");
    (!text.is_empty() && super::chunk::width(&text) <= 512).then_some(text)
}

fn nonempty(value: &Value) -> Option<&str> {
    value
        .as_str()
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("N/A"))
}

fn parse_fact(
    value: &Value,
    what: &str,
    text: &str,
    item: &Item,
    at: Option<Timestamp>,
    positions: &[Option<usize>],
) -> Fact {
    let verbatim = item.profile.config.retain_extraction_mode == "verbatim";
    let combined = if verbatim {
        display_text(text)
    } else {
        let mut parts = vec![what.to_owned()];
        for (key, prefix) in [
            ("when", "When: "),
            ("where", "Where: "),
            ("who", "Involving: "),
            ("why", ""),
        ] {
            if let Some(part) = nonempty(&value[key]) {
                parts.push(format!("{prefix}{part}"));
            }
        }
        clean(parts.join(" | "))
    };
    let kind = match value["fact_type"].as_str() {
        Some("assistant") => FactType::Experience,
        Some("world") => FactType::World,
        _ if value["fact_kind"] == "assistant" => FactType::Experience,
        _ => FactType::World,
    };
    let (start, end) = if value["fact_kind"] == "event" {
        let start = nonempty(&value["occurred_start"]).map_or_else(
            || infer_date(&combined, at, &item.zone),
            |s| parse_iso(s, &item.zone).ok(),
        );
        let end = nonempty(&value["occurred_end"]).map_or(start, |s| parse_iso(s, &item.zone).ok());
        (start, end)
    } else {
        (None, None)
    };

    let entities = parse_entities(value, item);
    let causal = if item.profile.config.retain_extract_causal_links && !verbatim {
        value["causal_relations"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|relation| {
                let index = usize::try_from(relation["target_index"].as_u64()?).ok()?;
                let target = (*positions.get(index)?)?;
                let kind = serde_json::from_value(relation["relation_type"].clone()).ok()?;
                matches!(
                    kind,
                    LinkType::CausedBy | LinkType::Causes | LinkType::Enables | LinkType::Prevents
                )
                .then_some((target, kind))
            })
            .collect()
    } else {
        Vec::new()
    };
    let attachment_numbers = if verbatim {
        None
    } else {
        Some(
            value["from_attachments"]
                .as_array()
                .map_or(&[][..], Vec::as_slice),
        )
    };
    let (attachments, attachment_positions) = attachments(text, attachment_numbers);
    Fact {
        text: combined,
        kind,
        start,
        end,
        entities,
        causal,
        attachments,
        attachment_positions,
        reviewed_tags: None,
    }
}

fn parse_entities(value: &Value, item: &Item) -> Vec<Mention> {
    let labels = &item.profile.labels;
    let mut names = value["entities"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entity| match entity {
            Value::Number(n) => Some(n.to_string()),
            Value::Object(_) => nonempty(&entity["text"]).map(str::to_owned),
            _ => nonempty(entity).map(str::to_owned),
        })
        .collect::<Vec<_>>();
    for group in labels.groups.iter().filter(|group| !group.key.is_empty()) {
        group
            .field
            .entities(&value["labels"][&group.key], &group.key, &mut names);
    }
    let mut seen = HashSet::new();
    names
        .into_iter()
        .filter_map(|text| {
            let text = entity_name(text)?;
            let label = labels.is_label(&text);
            ((label || item.profile.config.entities_allow_free_form)
                && seen.insert(text.to_lowercase()))
            .then_some(Mention {
                text,
                label,
                resolve: true,
            })
        })
        .collect()
}

fn infer_date(text: &str, at: Option<Timestamp>, zone: &TimeZone) -> Option<Timestamp> {
    let at = at?.to_zoned_datetime(zone.clone());
    let text = text.to_lowercase();
    for (phrase, days) in [
        ("last night", -1),
        ("yesterday", -1),
        ("today", 0),
        ("this morning", 0),
        ("this afternoon", 0),
        ("this evening", 0),
        ("tonight", 0),
        ("tonigt", 0),
        ("tomorrow", 1),
        ("last week", -7),
        ("this week", 0),
        ("next week", 7),
        ("last month", -30),
        ("this month", 0),
        ("next month", 30),
    ] {
        if text.match_indices(phrase).any(|(start, word)| {
            let boundary = |ch: char| !ch.is_alphanumeric() && ch != '_';
            text[..start].chars().next_back().is_none_or(boundary)
                && text[start + word.len()..]
                    .chars()
                    .next()
                    .is_none_or(boundary)
        }) {
            let date = at.date().checked_add(Span::new().days(days)).ok()?;
            return date
                .at(0, 0, 0, 0)
                .to_zoned_datetime(zone.clone())
                .ok()
                .map(|zoned| zoned.timestamp());
        }
    }
    None
}

fn attachments(text: &str, numbers: Option<&[Value]>) -> (Vec<String>, Vec<usize>) {
    let ids = placeholders(text).map(|(_, _, id)| id).collect::<Vec<_>>();
    let positions = numbers.map_or_else(
        || (0..ids.len()).collect::<Vec<_>>(),
        |numbers| {
            numbers
                .iter()
                .filter_map(|n| {
                    usize::try_from(n.as_u64()?)
                        .ok()?
                        .checked_sub(1)
                        .filter(|index| *index < ids.len())
                })
                .collect()
        },
    );
    let mut selected = HashSet::new();
    let positions: Vec<_> = positions
        .into_iter()
        .filter(|position| selected.insert(*position))
        .collect();
    let mut seen = HashSet::new();
    let attachments = positions
        .iter()
        .map(|index| ids[*index])
        .filter(|id| seen.insert(*id))
        .map(str::to_owned)
        .collect();
    (attachments, positions)
}

fn display_text(text: &str) -> String {
    let mut output = String::new();
    let mut start = 0;
    for (offset, placeholder, _) in placeholders(text) {
        output.push_str(&text[start..offset]);
        output.push_str("[attachment]");
        start = offset + placeholder.len();
    }
    output.push_str(&text[start..]);
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use hs_core::config::HindsightConfig;
    use std::sync::Arc;

    #[test]
    fn compiled_labels_share_legacy_nested_schema_and_validation() {
        let labels = serde_json::from_value::<EntityLabels>(json!({"attributes":[
            {"key":"topic","free_values":true,"description":"Topic","tag":true},
            {"key":"state","multi_value":true,"values":["open",{"value":"closed"}]},
            {"key":"details","type":"map","fields":{
                "owner":{"type":"text"},
                "level":{"type":"value","optional":false,"values":["high","low"]}
            }},
            {"key":"required","type":"value","optional":false,"values":["yes"]},
            {"key":"empty","type":"map","fields":{}}
        ]}))
        .unwrap();
        let rules = LabelRules::compile(Some(&labels));
        let schema = rules.schema().unwrap();
        assert_eq!(schema["required"], json!(["required"]));
        assert_eq!(schema["properties"]["topic"]["description"], "Topic");
        assert_eq!(
            schema["properties"]["state"]["items"]["enum"],
            json!(["open", "closed"])
        );
        assert!(schema["properties"]["empty"].is_null());
        assert!(rules.is_label("DETAILS:LEVEL:HIGH"));
        assert!(!rules.is_label("details:level:invalid"));
        assert!(rules.is_label("topic:custom"));
        let mut names = Vec::new();
        let group = &rules.groups[2];
        group.field.entities(
            &json!([{"owner":"Ada","level":"HIGH"},{"owner":"N/A","level":"invalid"}]),
            "details",
            &mut names,
        );
        assert_eq!(names, ["details:owner:Ada", "details:level:HIGH"]);
    }

    #[test]
    fn fact_repairs_map_dates_labels_and_causal_indexes() {
        let config = serde_json::from_value::<HindsightConfig>(json!({
            "entity_labels":[{"key":"topic","type":"value","values":[{"value":"rust"}],"tag":true}],
        }))
        .unwrap();
        let item = Item::new(
            0,
            serde_json::from_value(json!({"content":"source"})).unwrap(),
            Arc::new(super::super::RetainProfile::build(Arc::new(config), false).unwrap()),
            TimeZone::fixed(jiff::tz::offset(3)),
            Some("2025-02-10T10:00:00Z".parse().unwrap()),
            &[],
        )
        .unwrap();
        let budget = super::super::MemoryBudget::new(usize::MAX);
        let mut reservation = budget.reserve(0).unwrap();
        let extracted = parse(
            &[
                json!({"text":"first","fact_kind":"assistant","entities":["  A\t  name  "]}),
                json!({"what":"N/A"}),
                json!({"what":"yesterday the build passed","fact_kind":"event","when":"N/A",
                "labels":{"topic":"rust"},"causal_relations":[
                    {"target_index":1,"relation_type":"caused_by"},
                    {"target_index":0,"relation_type":"caused_by"}
                ]}),
                json!({"summary":"unreadable"}),
            ],
            "source",
            &item,
            item.at,
            &["what".into()],
            &mut reservation,
        )
        .unwrap();
        assert_eq!(extracted.malformed, 1);
        assert_eq!(
            extracted.foreign_keys,
            BTreeSet::from(["summary".to_owned()])
        );
        assert_eq!(extracted.facts.len(), 2);
        assert_eq!(extracted.facts[0].kind, FactType::Experience);
        assert_eq!(extracted.facts[0].entities[0].text, "A name");
        let event = &extracted.facts[1];
        assert_eq!(event.text, "yesterday the build passed");
        assert_eq!(event.start.unwrap().to_string(), "2025-02-08T21:00:00Z");
        assert_eq!(event.start, event.end);
        assert_eq!(event.causal, [(0, LinkType::CausedBy)]);
        assert_eq!(
            item.profile.labels.tags(event).collect::<Vec<_>>(),
            ["topic:rust"]
        );
    }
}
