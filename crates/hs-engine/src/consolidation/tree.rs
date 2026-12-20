//! Deterministic, entity-weighted observation trees and OKF Markdown rendering.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
    sync::LazyLock,
};

use hs_core::{Error, Result};
use hs_store::ObservationTreeRow;
use jiff::{Timestamp, tz::TimeZone};
use regex::Regex;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const LEAF_MAX: usize = 120;
const LEAF_MIN: usize = 15;
const SMALL_TOPIC_MIN: usize = 5;
const MAX_DEPTH: usize = 6;
const BRANCH: usize = 8;

static ID_LIKE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"#\d|^(pr|issue|gh)[\s#-]*\d+$|^\d+$|:|\d+\.\d+\.\d+\.\d+")
        .expect("valid entity ID pattern")
});
static HEX_LIKE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[0-9a-f]{7,}\b").expect("valid hexadecimal identifier pattern")
});
static SLUG_MARKS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^\p{L}\p{N}\p{M}]+").expect("valid unicode slug separators"));

type Features = Vec<Vec<(usize, f64)>>;
type LocalFeatures<'a> = Vec<std::borrow::Cow<'a, [(usize, f64)]>>;
type Counter = BTreeMap<usize, usize>;

fn float(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

fn useful(name: &str) -> bool {
    let lower = name.trim().to_lowercase();
    !lower.is_empty()
        && !matches!(lower.as_str(), "user" | "agent" | "assistant")
        && !ID_LIKE.is_match(&lower)
        && !HEX_LIKE
            .find_iter(&lower)
            .any(|m| m.as_str().bytes().any(|b| b.is_ascii_digit()))
}

fn normalize(row: &mut [(usize, f64)]) {
    let norm = row.iter().map(|(_, v)| v * v).sum::<f64>().sqrt();
    if norm > 0. {
        for (_, weight) in row {
            *weight /= norm;
        }
    }
}

fn features(observations: &[ObservationTreeRow]) -> (Vec<String>, Features) {
    let mut frequency: BTreeMap<&str, usize> = BTreeMap::new();
    let sets: Vec<BTreeSet<&str>> = observations
        .iter()
        .map(|row| {
            row.entities
                .iter()
                .map(String::as_str)
                .filter(|name| useful(name))
                .collect()
        })
        .collect();
    for names in &sets {
        for name in names {
            *frequency.entry(name).or_default() += 1;
        }
    }
    let vocab: Vec<String> = frequency
        .iter()
        .filter(|(_, count)| **count >= 2 && float(**count) <= 0.33 * float(observations.len()))
        .map(|(name, _)| (*name).to_owned())
        .collect();
    let weights: BTreeMap<&str, (usize, f64)> = vocab
        .iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name.as_str(),
                (
                    i,
                    (float(observations.len()) / float(frequency[name.as_str()])).ln(),
                ),
            )
        })
        .collect();
    let features = sets
        .into_iter()
        .map(|names| {
            let mut row: Vec<_> = names
                .iter()
                .filter_map(|name| weights.get(name).copied())
                .collect();
            normalize(&mut row);
            row
        })
        .collect();
    (vocab, features)
}

struct Node {
    members: Vec<usize>,
    clustered: bool,
    children: Vec<Node>,
    about: Vec<String>,
    slug: String,
    path: String,
    seed: Option<usize>,
    rest: bool,
}
impl Node {
    fn new(members: Vec<usize>, clustered: bool) -> Self {
        Self {
            members,
            clustered,
            children: Vec::new(),
            about: Vec::new(),
            slug: String::new(),
            path: String::new(),
            seed: None,
            rest: false,
        }
    }
    fn title(&self) -> String {
        if self.about.is_empty() {
            self.slug.clone()
        } else {
            self.about
                .iter()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .join(" · ")
        }
    }
    fn file_path(&self) -> String {
        if self.path.is_empty() {
            "index.md".into()
        } else if self.children.is_empty() {
            format!("{}.md", self.path)
        } else {
            format!("{}/index.md", self.path)
        }
    }
}

fn count_entities(members: &[usize], features: &Features) -> Counter {
    let mut counts = Counter::new();
    for &i in members {
        for &(entity, _) in &features[i] {
            *counts.entry(entity).or_default() += 1;
        }
    }
    counts
}

fn local_features<'a>(members: &[usize], all: &'a Features, leftovers: bool) -> LocalFeatures<'a> {
    use std::borrow::Cow;
    if leftovers {
        return members
            .iter()
            .map(|&index| Cow::Borrowed(all[index].as_slice()))
            .collect();
    }
    let counts = count_entities(members, all);
    // Each entity's local inverse frequency is identical across its members.
    let weights: HashMap<_, _> = counts
        .into_iter()
        .map(|(entity, count)| (entity, (float(members.len()) / float(count)).ln()))
        .collect();
    members
        .iter()
        .map(|&index| {
            let mut row = all[index].clone();
            for (entity, weight) in &mut row {
                *weight *= weights[entity];
            }
            normalize(&mut row);
            Cow::Owned(row)
        })
        .collect()
}

fn seeds(
    local: &[std::borrow::Cow<'_, [(usize, f64)]>],
    ancestors: &BTreeSet<usize>,
    minimum: usize,
    maximum: usize,
) -> Vec<usize> {
    let mut rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut mass = BTreeMap::new();
    for (i, row) in local.iter().enumerate() {
        for &(entity, weight) in row.iter().filter(|(_, weight)| *weight > 0.) {
            rows.entry(entity).or_default().push(i);
            *mass.entry(entity).or_insert(0.) += weight;
        }
    }
    let mut candidates: Vec<_> = rows
        .iter()
        .filter(|(entity, members)| members.len() >= minimum && !ancestors.contains(entity))
        .map(|(&entity, _)| entity)
        .collect();
    candidates.sort_by(|a, b| {
        (mass[b] * 1e9_f64)
            .round()
            .total_cmp(&(mass[a] * 1e9_f64).round())
            .then_with(|| a.cmp(b))
    });
    let mut chosen = Vec::new();
    let mut seeds_on = vec![Vec::<usize>::new(); local.len()];
    for entity in candidates {
        let members = &rows[&entity];
        let mut overlap = Counter::new();
        for &i in members {
            for &seed in &seeds_on[i] {
                *overlap.entry(seed).or_default() += 1;
            }
        }
        if overlap.iter().any(|(seed, &shared)| {
            float(shared) / float(members.len() + rows[seed].len() - shared) > 0.5
        }) {
            continue;
        }
        for &i in members {
            seeds_on[i].push(entity);
        }
        chosen.push(entity);
        if chosen.len() == maximum {
            break;
        }
    }
    chosen
}

fn assign(
    local: &[std::borrow::Cow<'_, [(usize, f64)]>],
    seeds: &[usize],
    minimum: usize,
) -> Vec<usize> {
    let rest = seeds.len();
    let lookup: HashMap<_, _> = seeds
        .iter()
        .enumerate()
        .map(|(group, &entity)| (entity, group))
        .collect();
    let mut labels = vec![rest; local.len()];
    let mut counts = BTreeMap::<(usize, usize), usize>::new();
    for (i, row) in local.iter().enumerate() {
        let mut best: f64 = 0.;
        for &(entity, weight) in row.iter() {
            if let Some(&group) = lookup.get(&entity)
                && (weight > best
                    || (weight.total_cmp(&best).is_eq() && weight > 0. && group < labels[i]))
            {
                best = weight;
                labels[i] = group;
            }
        }
        if labels[i] != rest {
            for &(entity, _) in row.iter() {
                *counts.entry((entity, labels[i])).or_default() += 1;
            }
        }
    }
    let mut carried: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for ((entity, group), count) in counts {
        if count >= 2 {
            carried.entry(entity).or_default().push(group);
        }
    }
    for (i, row) in local.iter().enumerate() {
        if labels[i] != rest {
            continue;
        }
        let mut shared = BTreeMap::<usize, f64>::new();
        let total = row.iter().map(|(_, weight)| weight).sum::<f64>();
        if total <= 0. {
            continue;
        }
        for &(entity, weight) in row.iter() {
            for &group in carried.get(&entity).into_iter().flatten() {
                *shared.entry(group).or_default() += weight;
            }
        }
        let mut best = 0.25;
        for (group, weight) in shared {
            let ratio = weight / total;
            if ratio > best || (ratio.total_cmp(&best).is_eq() && group < labels[i]) {
                best = ratio;
                labels[i] = group;
            }
        }
    }
    let mut group_sizes = vec![0; rest + 1];
    for &label in &labels {
        group_sizes[label] += 1;
    }
    for label in &mut labels {
        if *label != rest && group_sizes[*label] < minimum {
            *label = rest;
        }
    }
    labels
}

fn split(
    members: Vec<usize>,
    features: &Features,
    depth: usize,
    ancestors: &BTreeSet<usize>,
    leftovers: bool,
    cancel: &CancellationToken,
) -> Result<Node> {
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let mut node = Node::new(members, true);
    if (node.members.len() <= LEAF_MAX && !leftovers) || depth >= MAX_DEPTH {
        return Ok(node);
    }
    let minimum = if leftovers { SMALL_TOPIC_MIN } else { LEAF_MIN };
    let local = local_features(&node.members, features, leftovers);
    let seeds = seeds(
        &local,
        ancestors,
        minimum,
        if leftovers { usize::MAX } else { BRANCH },
    );
    if seeds.len() < if leftovers { 1 } else { 2 } {
        return Ok(node);
    }
    let labels = assign(&local, &seeds, minimum);
    let rest = seeds.len();
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for (&member, &label) in node.members.iter().zip(&labels) {
        groups.entry(label).or_default().push(member);
    }
    if groups.len() < 2 && (!leftovers || groups.contains_key(&rest)) {
        return Ok(node);
    }
    for (label, members) in groups {
        let seed = seeds.get(label).copied();
        let mut inherited = ancestors.clone();
        if let Some(seed) = seed {
            inherited.insert(seed);
        }
        let mut child = split(
            members,
            features,
            depth + 1,
            &inherited,
            label == rest,
            cancel,
        )?;
        child.seed = seed;
        child.rest = label == rest;
        if child.rest && !child.children.is_empty() {
            node.children.extend(child.children);
        } else {
            node.children.push(child);
        }
    }
    Ok(node)
}

fn distinctive(
    members: &[usize],
    parent: &Counter,
    parent_size: usize,
    features: &Features,
    vocab: &[String],
    taken: &BTreeSet<String>,
) -> Vec<String> {
    let mut scored: Vec<_> = count_entities(members, features)
        .into_iter()
        .filter_map(|(entity, count)| {
            let name = &vocab[entity];
            if count < 2 || taken.contains(name) {
                return None;
            }
            let fraction = float(count) / float(members.len());
            let score = fraction * (fraction / (float(parent[&entity]) / float(parent_size))).ln();
            (score > 0.).then_some((score, name))
        })
        .collect();
    scored.sort_by(|(a, an), (b, bn)| b.total_cmp(a).then_with(|| bn.cmp(an)));
    scored
        .into_iter()
        .take(5)
        .map(|(_, name)| name.clone())
        .collect()
}

fn slug(text: &str) -> String {
    let lower = text.to_lowercase();
    let slug = SLUG_MARKS
        .replace_all(&lower, "-")
        .chars()
        .take(40)
        .collect::<String>();
    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        "topic".into()
    } else {
        slug.into()
    }
}
fn join(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.into()
    } else {
        format!("{parent}/{name}")
    }
}

fn name_children(node: &mut Node, features: &Features, vocab: &[String], taken: &BTreeSet<String>) {
    let parent = count_entities(&node.members, features);
    let mut used = BTreeSet::new();
    for child in &mut node.children {
        child.about = distinctive(
            &child.members,
            &parent,
            node.members.len(),
            features,
            vocab,
            taken,
        );
        if child.about.is_empty() && !child.rest {
            let mut common: Vec<_> = count_entities(&child.members, features)
                .into_iter()
                .filter(|(entity, count)| *count >= 2 && !taken.contains(&vocab[*entity]))
                .collect();
            common.sort_by(|(a, ac), (b, bc)| bc.cmp(ac).then_with(|| a.cmp(b)));
            child.about = common
                .into_iter()
                .take(5)
                .map(|(entity, _)| vocab[entity].clone())
                .collect();
        }
        let mut base = if child.rest {
            "misc".into()
        } else {
            child
                .seed
                .map_or_else(|| "all".into(), |seed| slug(&vocab[seed]))
        };
        if !child.rest
            && (matches!(base.as_str(), "index" | "log" | "misc") || base.starts_with("misc-"))
        {
            base.push_str("-topic");
        }
        let mut name = base.clone();
        let mut suffix = 2;
        while !used.insert(name.clone()) {
            name = format!("{base}-{suffix}");
            suffix += 1;
        }
        child.slug = name;
        child.path = join(&node.path, &child.slug);
        let mut taken = taken.clone();
        taken.extend(child.about.iter().take(2).cloned());
        name_children(child, features, vocab, &taken);
    }
}

fn shown(row: &ObservationTreeRow) -> Option<Timestamp> {
    row.occurred_start.or(row.occurred_end).or(row.mentioned_at)
}
fn stamp(value: Option<Timestamp>, zone: &TimeZone, format: &str) -> String {
    value.map_or_else(String::new, |value| {
        value
            .to_zoned_datetime(zone.clone())
            .strftime(format)
            .to_string()
    })
}
fn split_misc(
    node: &mut Node,
    observations: &[ObservationTreeRow],
    zone: &TimeZone,
    features: &Features,
    vocab: &[String],
) {
    let mut children = Vec::new();
    let parent = count_entities(&node.members, features);
    for mut child in std::mem::take(&mut node.children) {
        if child.rest && child.children.is_empty() && child.members.len() > LEAF_MAX {
            let mut months = BTreeMap::<String, Vec<usize>>::new();
            for member in child.members {
                let month = shown(&observations[member])
                    .map_or_else(|| "undated".into(), |time| stamp(Some(time), zone, "%Y-%m"));
                months.entry(month).or_default().push(member);
            }
            let mut buckets = BTreeMap::<String, Vec<usize>>::new();
            for (month, group) in months {
                if month == "undated" || group.len() <= LEAF_MAX {
                    buckets.insert(month, group);
                } else {
                    for member in group {
                        let week = stamp(shown(&observations[member]), zone, "%G-w%V");
                        buckets.entry(week).or_default().push(member);
                    }
                }
            }
            for (key, members) in buckets {
                let mut bucket = Node::new(members, false);
                bucket.about = distinctive(
                    &bucket.members,
                    &parent,
                    node.members.len(),
                    features,
                    vocab,
                    &BTreeSet::new(),
                );
                bucket.slug = format!("misc-{key}");
                bucket.path = join(&node.path, &bucket.slug);
                bucket.rest = true;
                children.push(bucket);
            }
        } else {
            split_misc(&mut child, observations, zone, features, vocab);
            children.push(child);
        }
    }
    node.children = children;
}

fn collect_leaves<'a>(node: &'a Node, leaves: &mut Vec<&'a Node>) {
    if node.children.is_empty() {
        if node.clustered && !node.path.is_empty() {
            leaves.push(node);
        }
    } else {
        for child in &node.children {
            collect_leaves(child, leaves);
        }
    }
}

fn best_related(scores: &mut Vec<(usize, f64)>) {
    let order =
        |(a, sa): &(usize, f64), (b, sb): &(usize, f64)| sb.total_cmp(sa).then_with(|| a.cmp(b));
    if scores.len() > 3 {
        scores.select_nth_unstable_by(3, order);
        scores.truncate(3);
    }
    scores.sort_unstable_by(order);
}

fn related(
    root: &Node,
    features: &Features,
    cancel: &CancellationToken,
) -> Result<HashMap<String, Vec<String>>> {
    let mut leaves = Vec::new();
    collect_leaves(root, &mut leaves);
    let mut inverted = BTreeMap::<usize, Vec<(usize, f64)>>::new();
    let centroids: Vec<Vec<(usize, f64)>> = leaves
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let mut weights = BTreeMap::<usize, f64>::new();
            for &i in &node.members {
                for &(entity, weight) in &features[i] {
                    *weights.entry(entity).or_default() += weight;
                }
            }
            let mut centroid: Vec<_> = weights.into_iter().collect();
            normalize(&mut centroid);
            for &(entity, weight) in &centroid {
                inverted.entry(entity).or_default().push((index, weight));
            }
            centroid
        })
        .collect();
    let mut related = HashMap::new();
    for (i, centroid) in centroids.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let mut similarities = BTreeMap::<usize, f64>::new();
        for &(entity, weight) in centroid {
            for &(other, value) in &inverted[&entity] {
                if other != i
                    && leaves[i].path.rsplit_once('/').map(|(p, _)| p)
                        != leaves[other].path.rsplit_once('/').map(|(p, _)| p)
                {
                    *similarities.entry(other).or_default() += weight * value;
                }
            }
        }
        let mut scores: Vec<_> = similarities
            .into_iter()
            .filter(|(_, score)| *score > 0.)
            .collect();
        best_related(&mut scores);
        related.insert(
            leaves[i].path.clone(),
            scores
                .into_iter()
                .take(3)
                .map(|(other, _)| leaves[other].path.clone())
                .collect(),
        );
    }
    Ok(related)
}

fn ranked<'a>(node: &Node, rows: &'a [ObservationTreeRow]) -> Vec<&'a ObservationTreeRow> {
    let mut observations: Vec<_> = node.members.iter().map(|&index| &rows[index]).collect();
    observations.sort_by(|a, b| {
        b.proof_count
            .cmp(&a.proof_count)
            .then_with(|| a.text.cmp(&b.text))
    });
    observations
}
fn iso(value: Timestamp, zone: &TimeZone) -> String {
    let dt = value.to_zoned_datetime(zone.clone());
    let base = dt.strftime("%Y-%m-%dT%H:%M:%S").to_string();
    let fraction = dt.strftime("%6f").to_string();
    let offset = dt.strftime("%:z").to_string();
    if fraction == "000000" {
        format!("{base}{offset}")
    } else {
        format!("{base}.{fraction}{offset}")
    }
}
fn observation_json(row: &ObservationTreeRow, zone: &TimeZone) -> Value {
    let convert = |value: Option<Timestamp>| value.map(|value| iso(value, zone));
    json!({"id":row.id,"text":row.text,"proof_count":row.proof_count,"tags":row.tags,
        "occurred_start":convert(row.occurred_start),"occurred_end":convert(row.occurred_end),
        "mentioned_at":convert(row.mentioned_at),"updated_at":convert(row.updated_at)})
}
fn line(row: &ObservationTreeRow, zone: &TimeZone) -> String {
    let start = stamp(row.occurred_start, zone, "%Y-%m-%d %H:%M");
    let end = stamp(row.occurred_end, zone, "%Y-%m-%d %H:%M");
    let when = match (start.is_empty(), end.is_empty()) {
        (false, false) if start != end => format!("{start}..{end}"),
        (false, _) => start,
        (_, false) => end,
        _ => stamp(row.mentioned_at, zone, "%Y-%m-%d %H:%M"),
    };
    let sources = format!(
        "{} source{}",
        row.proof_count,
        if row.proof_count == 1 { "" } else { "s" }
    );
    let meta = if when.is_empty() {
        sources
    } else {
        format!("{when} · {sources}")
    };
    format!(
        "- {} ({meta})",
        row.text.split_whitespace().collect::<Vec<_>>().join(" ")
    )
}
fn title_quote(title: &str) -> String {
    json!(title).to_string()
}
fn tags_quote(tags: &[String]) -> String {
    format!(
        "[{}]",
        tags.iter()
            .map(|tag| title_quote(tag))
            .collect::<Vec<_>>()
            .join(", ")
    )
}
fn link(source: &str, target: &str) -> String {
    let source: Vec<_> = source
        .rsplit_once('/')
        .map_or("", |(parent, _)| parent)
        .split('/')
        .filter(|x| !x.is_empty())
        .collect();
    let target: Vec<_> = target.split('/').collect();
    let common = source
        .iter()
        .zip(&target)
        .take_while(|(a, b)| a == b)
        .count();
    let prefix = if common == source.len() {
        "./".into()
    } else {
        "../".repeat(source.len() - common)
    };
    format!("{prefix}{}", target[common..].join("/"))
}
fn render_topic(
    node: &Node,
    rows: &[ObservationTreeRow],
    related: &HashMap<String, Vec<String>>,
    zone: &TimeZone,
    zone_name: &str,
) -> Value {
    let title = node.title();
    let ranked = ranked(node, rows);
    let paths = related.get(&node.path).map_or(&[][..], Vec::as_slice);
    let description = format!(
        "{} observations{}.",
        ranked.len(),
        if node.about.is_empty() {
            String::new()
        } else {
            format!(
                " about {}",
                node.about
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    );
    let mut content = format!(
        "---\ntype: Memory Topic\ntitle: {}\ndescription: {}\ntags: {}\n",
        title_quote(&title),
        title_quote(&description),
        tags_quote(&node.about)
    );
    if let Some(latest) = ranked
        .iter()
        .filter_map(|row| row.updated_at.or(row.mentioned_at))
        .max()
    {
        let at = iso(latest, &TimeZone::UTC);
        let _ = write!(
            content,
            "timestamp: {at}\ngenerated:\n  by: hindsight/{}\n  at: {at}\n",
            env!("CARGO_PKG_VERSION")
        );
    }
    let _ = write!(
        content,
        "---\n\n# {title}\n\n{} observations. Times are {zone_name}.\n",
        ranked.len()
    );
    if !node.about.is_empty() {
        let _ = write!(content, "\n**About:** {}\n", node.about.join(", "));
    }
    let file = node.file_path();
    let related_files: Vec<_> = paths.iter().map(|path| format!("{path}.md")).collect();
    if !paths.is_empty() {
        let links: Vec<_> = paths
            .iter()
            .zip(&related_files)
            .map(|(path, target)| format!("[{path}]({})", link(&file, target)))
            .collect();
        let _ = write!(content, "\n**Related:** {}\n", links.join(", "));
    }
    content.push_str("\n## Observations\n\n");
    for row in &ranked {
        let _ = writeln!(content, "{}", line(row, zone));
    }
    let observations: Vec<_> = ranked
        .iter()
        .map(|row| observation_json(row, zone))
        .collect();
    json!({"path":file,"name":format!("{}.md",node.slug),"kind":"topic","title":title,
        "observation_count":node.members.len(),"about":node.about,"related":related_files,
        "observations":observations,"content":content})
}
fn render(
    node: &Node,
    rows: &[ObservationTreeRow],
    related: &HashMap<String, Vec<String>>,
    title: &str,
    zone: &TimeZone,
    zone_name: &str,
) -> Value {
    let ranked = ranked(node, rows);
    let mut children: Vec<_> = node.children.iter().collect();
    children.sort_by_key(|child| std::cmp::Reverse(child.members.len()));
    let mut content = if node.path.is_empty() {
        "---\nokf_version: \"0.2\"\n---\n\n".to_owned()
    } else {
        String::new()
    };
    let _ = write!(
        content,
        "# {title}\n\n{} observations in {} topics.\n",
        ranked.len(),
        children.len()
    );
    if !node.about.is_empty() {
        let _ = write!(content, "\n**About:** {}\n", node.about.join(", "));
    }
    content.push_str("\n## Topics\n\n");
    let file = node.file_path();
    for child in &children {
        let about = if child.about.is_empty() {
            String::new()
        } else {
            format!(
                "; about {}",
                child
                    .about
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let _ = writeln!(
            content,
            "* [{}]({}) - {} observations{about}",
            child.title(),
            link(&file, &child.file_path()),
            child.members.len()
        );
    }
    content.push_str("\n## Best supported\n\n");
    for row in ranked.iter().take(10) {
        let _ = writeln!(content, "{}", line(row, zone));
    }
    let observations: Vec<_> = ranked
        .iter()
        .take(10)
        .map(|row| observation_json(row, zone))
        .collect();
    let mut files = vec![
        json!({"path":file,"name":"index.md","kind":"index","title":title,
        "observation_count":node.members.len(),"about":node.about,"related":[],"observations":observations,"content":content}),
    ];
    let mut folders = Vec::new();
    for child in children {
        if child.children.is_empty() {
            files.push(render_topic(child, rows, related, zone, zone_name));
        } else {
            folders.push(render(
                child,
                rows,
                related,
                &child.title(),
                zone,
                zone_name,
            ));
        }
    }
    json!({"path":node.path,"name":node.slug,"title":title,"observation_count":node.members.len(),"folders":folders,"files":files})
}

pub(super) fn build(
    mut observations: Vec<ObservationTreeRow>,
    bank: &str,
    zone: &TimeZone,
    zone_name: &str,
    cancel: &CancellationToken,
) -> Result<Value> {
    observations.sort_by_key(|row| row.id);
    for observation in &mut observations {
        if observation.proof_count == 0 {
            observation.proof_count = 1;
        }
    }
    let (vocab, features) = features(&observations);
    let (with, without): (Vec<_>, Vec<_>) =
        (0..observations.len()).partition(|&index| !features[index].is_empty());
    let mut root = Node::new((0..observations.len()).collect(), false);
    if !with.is_empty() {
        let mut topics = split(with, &features, 0, &BTreeSet::new(), false, cancel)?;
        root.children = if topics.children.is_empty() {
            vec![topics]
        } else {
            std::mem::take(&mut topics.children)
        };
    }
    name_children(&mut root, &features, &vocab, &BTreeSet::new());
    if !without.is_empty() {
        if let Some(rest) = root
            .children
            .iter_mut()
            .find(|node| node.rest && node.children.is_empty())
        {
            rest.members.extend(without);
        } else {
            let mut misc = Node::new(without, false);
            misc.rest = true;
            misc.slug = "misc".into();
            misc.path = "misc".into();
            root.children.push(misc);
        }
    }
    split_misc(&mut root, &observations, zone, &features, &vocab);
    let related = related(&root, &features, cancel)?;
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(render(
        &root,
        &observations,
        &related,
        bank,
        zone,
        zone_name,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;
    fn observation(i: u128, text: &str, entities: &[&str]) -> ObservationTreeRow {
        ObservationTreeRow {
            id: Uuid::from_u128(i),
            text: text.into(),
            proof_count: 1,
            entities: entities.iter().map(|item| (*item).into()).collect(),
            occurred_start: None,
            occurred_end: None,
            mentioned_at: None,
            updated_at: None,
            tags: vec![],
        }
    }
    #[test]
    fn empty_and_misc_tree_have_reserved_okf_index() {
        let cancel = CancellationToken::new();
        let empty = build(vec![], "bank", &TimeZone::UTC, "UTC", &cancel).unwrap();
        assert_eq!(empty["files"][0]["name"], "index.md");
        assert_eq!(empty["observation_count"], 0);
        let single = build(
            vec![observation(1, "One fact", &[])],
            "bank",
            &TimeZone::UTC,
            "UTC",
            &cancel,
        )
        .unwrap();
        assert_eq!(single["files"][1]["path"], "misc.md");
        assert_eq!(single["files"][1]["observations"][0]["text"], "One fact");
        assert!(
            single["files"][1]["content"]
                .as_str()
                .unwrap()
                .contains("- One fact (1 source)")
        );
    }
    #[test]
    fn groups_split_by_distinct_entities_and_are_stable() {
        let cancel = CancellationToken::new();
        let rows = (0..160)
            .map(|i| {
                observation(
                    i,
                    &format!("Fact {i}"),
                    &[["a", "b", "c", "d"][usize::try_from(i / 40).unwrap()]],
                )
            })
            .collect();
        let tree = build(rows, "bank", &TimeZone::UTC, "UTC", &cancel).unwrap();
        let files = tree["files"].as_array().unwrap();
        assert_eq!(files.len(), 5);
        assert_eq!(files[1]["path"], "a.md");
        assert_eq!(files[1]["observation_count"], 40);
        assert_eq!(files[4]["observation_count"], 40);
    }
    #[test]
    fn local_zone_dates_match_observation_lines() {
        let zone = TimeZone::get("Asia/Tokyo").unwrap();
        let at: Timestamp = "2026-09-17T22:00:00Z".parse().unwrap();
        let mut row = observation(1, "Local time", &[]);
        row.occurred_start = Some(at);
        assert_eq!(iso(at, &zone), "2026-09-18T07:00:00+09:00");
        assert!(line(&row, &zone).contains("2026-09-18 07:00"));
    }
    #[test]
    fn calendar_buckets_use_months_and_iso_weeks() {
        let cancel = CancellationToken::new();
        let rows = (0..240)
            .map(|i| {
                let mut row = observation(i, "One-off", &[]);
                row.mentioned_at = Some(
                    format!("2026-11-{:02}T00:00:00Z", 2 + i % 14)
                        .parse()
                        .unwrap(),
                );
                row
            })
            .collect();
        let tree = build(rows, "bank", &TimeZone::UTC, "UTC", &cancel).unwrap();
        let files = tree["files"].as_array().unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(files[1]["path"], "misc-2026-w45.md");
        assert_eq!(files[2]["path"], "misc-2026-w46.md");
        assert_eq!(
            files[1]["observation_count"].as_u64().unwrap()
                + files[2]["observation_count"].as_u64().unwrap(),
            240
        );
    }

    #[test]
    fn unicode_reserved_and_small_bank_paths_stay_unique() {
        let cancel = CancellationToken::new();
        let rows = (0..160)
            .map(|i| {
                observation(
                    i,
                    "Fact",
                    &[["Index", "Log", "Misc", "हिन्दी"][usize::try_from(i / 40).unwrap()]],
                )
            })
            .collect();
        let tree = build(rows, "bank", &TimeZone::UTC, "UTC", &cancel).unwrap();
        let paths: BTreeSet<_> = tree["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|file| file["path"].as_str().unwrap())
            .collect();
        assert!(paths.contains("index-topic.md"));
        assert!(paths.contains("log-topic.md"));
        assert!(paths.contains("misc-topic.md"));
        assert!(paths.contains("हिन्दी.md"));
        let rows = (0..8)
            .map(|i| {
                observation(
                    i,
                    "Fact",
                    &[["Kafka", "Nginx", "Postgres", "Redis"][usize::try_from(i / 2).unwrap()]],
                )
            })
            .collect();
        let tree = build(rows, "bank", &TimeZone::UTC, "UTC", &cancel).unwrap();
        assert_eq!(tree["files"][1]["path"], "all.md");
        assert_eq!(tree["files"][1]["title"], "Kafka · Nginx");
    }

    #[test]
    fn build_honors_cancellation() {
        let cancel = CancellationToken::new();
        cancel.cancel();
        assert!(matches!(
            build(
                vec![observation(1, "Fact", &[])],
                "bank",
                &TimeZone::UTC,
                "UTC",
                &cancel
            ),
            Err(Error::Cancelled)
        ));
    }
}

#[cfg(test)]
mod pass_benchmark {
    use super::*;
    use std::{hint::black_box, time::Instant};
    #[test]
    #[ignore = "release benchmark for HTTP tree features and related leaves"]
    fn benchmark_http_tree() {
        fn before(members: &[usize], all: &Features, leftovers: bool) -> Features {
            let counts = count_entities(members, all);
            members
                .iter()
                .map(|&index| {
                    let mut row = all[index].clone();
                    if !leftovers {
                        for (entity, weight) in &mut row {
                            *weight *= (float(members.len()) / float(counts[entity])).ln();
                        }
                        normalize(&mut row);
                    }
                    row
                })
                .collect()
        }
        let all: Features = (0..30000)
            .map(|i| (0..8).map(|j| ((i + j * 17) % 2500, 1.0 / 8.0)).collect())
            .collect();
        let members: Vec<_> = (0..all.len()).collect();
        for leftovers in [false, true] {
            let expected = before(&members, &all, leftovers);
            let actual = local_features(&members, &all, leftovers);
            assert!(
                expected
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.as_slice() == b.as_ref())
            );
            let start = Instant::now();
            for _ in 0..20 {
                black_box(before(&members, &all, leftovers));
            }
            let baseline = start.elapsed();
            let start = Instant::now();
            for _ in 0..20 {
                black_box(local_features(&members, &all, leftovers));
            }
            eprintln!(
                "15 sparse features leftovers={leftovers}: {baseline:?} -> {:?}",
                start.elapsed()
            );
        }
        let scores: Vec<_> = (0..10000).map(|i| (i, float((i * 397) % 87))).collect();
        let mut old = scores.clone();
        old.sort_by(|(a, sa), (b, sb)| sb.total_cmp(sa).then_with(|| a.cmp(b)));
        let mut new = scores.clone();
        best_related(&mut new);
        assert_eq!(new, old[..3]);
        let start = Instant::now();
        for _ in 0..1000 {
            let mut row = scores.clone();
            row.sort_by(|(a, sa), (b, sb)| sb.total_cmp(sa).then_with(|| a.cmp(b)));
            black_box(&row[..3]);
        }
        let baseline = start.elapsed();
        let start = Instant::now();
        for _ in 0..1000 {
            let mut row = scores.clone();
            best_related(&mut row);
            black_box(row);
        }
        eprintln!("15 top three: {baseline:?} -> {:?}", start.elapsed());
    }
}
