//! Assemble the bounded Cytoscape graph from visible memory rows and links.
use super::{BTreeMap, BTreeSet, BrowsePage, Value, json, memory_dates};

const MAX_EDGES: usize = 10_000;
const NEIGHBORS: usize = 10;

#[derive(Default)]
struct Edges<'a> {
    items: Vec<Value>,
    seen: std::collections::HashSet<(&'a str, &'a str, &'a str, &'a str)>,
}
impl<'a> Edges<'a> {
    fn add(
        &mut self,
        source: &'a str,
        target: &'a str,
        kind: &'a str,
        entity: &'a str,
        weight: f64,
    ) {
        if source == target || !self.seen.insert((source, target, kind, entity)) {
            return;
        }
        let (color, style) = match kind {
            "temporal" => ("#00bcd4", "dashed"),
            "semantic" => ("#ff69b4", "solid"),
            "entity" => ("#ffd700", "solid"),
            _ => ("#999999", "solid"),
        };
        self.items.push(json!({"data":{"id":format!("{source}-{target}-{kind}"),"source":source,"target":target,"linkType":kind,"weight":weight,"entityName":entity,"color":color,"lineStyle":style}}));
    }
}
fn ids(value: &Value) -> impl Iterator<Item = &str> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

fn derived_links<'a>(
    edges: &mut Edges<'a>,
    by_source: &BTreeMap<&'a str, Vec<&'a str>>,
    by_entity: &BTreeMap<&'a str, Vec<&'a str>>,
) {
    let budget = edges.items.len() + MAX_EDGES;
    for observations in by_source.values() {
        for (index, source) in observations.iter().enumerate() {
            for target in &observations[index + 1..] {
                if edges.items.len() >= budget {
                    return;
                }
                edges.add(source, target, "semantic", "", 1.0);
            }
        }
    }
    let mut entities: Vec<_> = by_entity.iter().collect();
    entities.sort_by_key(|(_, units)| units.len());
    for (entity, units) in entities {
        for (i, source) in units.iter().enumerate() {
            for target in units.iter().skip(i + 1).take(NEIGHBORS) {
                if edges.items.len() >= budget {
                    return;
                }
                edges.add(source, target, "entity", entity, 1.0);
            }
        }
    }
}

fn stored_links<'a>(
    edges: &mut Edges<'a>,
    links: &'a [Value],
    visible: &BTreeSet<&str>,
    by_source: &BTreeMap<&'a str, Vec<&'a str>>,
) {
    for link in links {
        let link = &link["data"];
        let source = link["source"].as_str().unwrap_or_default();
        let target = link["target"].as_str().unwrap_or_default();
        if visible.contains(source) && visible.contains(target) {
            edges.add(
                source,
                target,
                link["linkType"].as_str().unwrap_or_default(),
                link["entityName"].as_str().unwrap_or_default(),
                link["weight"].as_f64().unwrap_or_default(),
            );
        }
        if edges.items.len() >= MAX_EDGES {
            return;
        }
    }
    for link in links {
        let link = &link["data"];
        let source = link["source"].as_str().unwrap_or_default();
        let target = link["target"].as_str().unwrap_or_default();
        let kind = link["linkType"].as_str().unwrap_or_default();
        let entity = link["entityName"].as_str().unwrap_or_default();
        let weight = link["weight"].as_f64().unwrap_or_default();
        let visible_target = if visible.contains(target) {
            Some(target)
        } else {
            by_source.get(target).and_then(|obs| obs.first().copied())
        };
        if let Some(target) = visible_target {
            for observation in by_source.get(source).into_iter().flatten() {
                edges.add(observation, target, kind, entity, weight);
                if edges.items.len() >= MAX_EDGES {
                    return;
                }
            }
        }
        if visible.contains(source) {
            for observation in by_source.get(target).into_iter().flatten() {
                edges.add(source, observation, kind, entity, weight);
                if edges.items.len() >= MAX_EDGES {
                    return;
                }
            }
        }
    }
}
pub(super) fn assemble(mut page: BrowsePage, links: &[Value], limit: i64) -> Value {
    for row in &mut page.items {
        memory_dates(row);
    }
    let mut by_source = BTreeMap::<&str, Vec<&str>>::new();
    let mut by_entity = BTreeMap::<&str, Vec<&str>>::new();
    let mut visible = BTreeSet::new();
    let mut nodes = Vec::with_capacity(page.items.len());
    let mut rows = Vec::with_capacity(page.items.len());
    for item in &page.items {
        let id = item["id"].as_str().unwrap_or_default();
        visible.insert(id);
        for source in ids(&item["source_memory_ids"]) {
            by_source.entry(source).or_default().push(id);
        }
        let entities: Vec<_> = ids(&item["entities"]).collect();
        for entity in &entities {
            by_entity.entry(entity).or_default().push(id);
        }
        let color = match entities.len() {
            0 => "#e0e0e0",
            1 => "#90caf9",
            _ => "#42a5f5",
        };
        let entities = if entities.is_empty() {
            "None".into()
        } else {
            entities.join(", ")
        };
        let text = item["text"].as_str().unwrap_or_default();
        let mut label = text.chars().take(30).collect::<String>();
        if text.chars().count() > 30 {
            label.push_str("...");
        }
        let context = item["context"].as_str().unwrap_or_default();
        nodes.push(json!({"data":{"id":id,"label":label,"text":text,"date":item["date"],"context":context,"entities":entities,"color":color}}));
        let date = item["date"]
            .as_str()
            .and_then(|date| date.parse::<jiff::Timestamp>().ok())
            .map_or_else(
                || "N/A".into(),
                |date| {
                    date.to_zoned_datetime(jiff::tz::TimeZone::UTC)
                        .strftime("%Y-%m-%d %H:%M")
                        .to_string()
                },
            );
        rows.push(json!({"id":id,"text":text,"context":if context.is_empty(){"N/A"}else{context},"occurred_start":item["occurred_start"],"occurred_end":item["occurred_end"],"mentioned_at":item["mentioned_at"],"date":date,"entities":entities,"document_id":item["document_id"],"chunk_id":item["chunk_id"],"fact_type":item["fact_type"],"tags":item["tags"],"created_at":item["created_at"],"proof_count":item["proof_count"]}));
    }
    let mut edges = Edges::default();
    stored_links(&mut edges, links, &visible, &by_source);
    derived_links(&mut edges, &by_source, &by_entity);
    json!({"nodes":nodes,"edges":edges.items,"table_rows":rows,"total_units":page.total,"limit":limit})
}

#[cfg(test)]
mod pass_benchmark {
    use super::*;
    use std::{collections::HashSet, hint::black_box, time::Instant};
    use uuid::Uuid;
    #[test]
    #[ignore = "release benchmark for graph edge identity"]
    fn benchmark_http_graph() {
        let ids: Vec<_> = (0..5000).map(|i| Uuid::from_u128(i).to_string()).collect();
        let edges: Vec<_> = (0..30000)
            .map(|i| {
                (
                    ids[i % 5000].as_str(),
                    ids[(i * 317 + 1) % 5000].as_str(),
                    "entity",
                    "a long entity name",
                )
            })
            .collect();
        let old = || {
            edges
                .iter()
                .map(|&(s, t, k, e)| (s.to_owned(), t.to_owned(), k.to_owned(), e.to_owned()))
                .collect::<BTreeSet<_>>()
        };
        let new = || edges.iter().copied().collect::<HashSet<_>>();
        assert_eq!(old().len(), new().len());
        let start = Instant::now();
        for _ in 0..30 {
            black_box(old());
        }
        let baseline = start.elapsed();
        let start = Instant::now();
        for _ in 0..30 {
            black_box(new());
        }
        eprintln!("15 edge identities: {baseline:?} -> {:?}", start.elapsed());
    }
}
