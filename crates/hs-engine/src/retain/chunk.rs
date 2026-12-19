//! Chunk boundaries and JSON formatting shared with the Python retain pipeline.

use std::io::{self, Write};

use serde::Serialize;
use serde_json::{Serializer, Value, ser::Formatter};

const SEPARATORS: &[&str] = &["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""];
const STRING_CUTS: &[&str] = &["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "];
const PLACEHOLDER: &str = "⟦hs-att:";

pub(super) fn width(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().count()
    }
}

pub(super) fn chunks(text: &str, limit: usize, structured: usize, images: usize) -> Vec<String> {
    chunks_parsed(text, limit, structured, images, None)
}

pub(super) fn chunks_parsed(
    text: &str,
    limit: usize,
    structured: usize,
    images: usize,
    parsed: Option<Value>,
) -> Vec<String> {
    let mut result = Vec::new();
    let size = width(text);
    if images > 0 && placeholders(text).next().is_some() {
        image_chunks(text, limit, images, &mut result);
    } else if size <= limit {
        result.push(text.into());
    } else {
        let parsed = parsed.or_else(|| parse_structure(text));
        match parsed {
            Some(Value::Array(turns)) if turns.iter().all(Value::is_object) => {
                conversation_chunks(turns, limit, structured, &mut result);
            }
            Some(object @ Value::Object(_)) if size > structured => {
                oversized_object(text, &object, limit, &mut result);
            }
            Some(Value::Object(_)) => result.push(text.into()),
            _ => {
                if let Some(lines) = parse_jsonl(text, structured) {
                    jsonl_chunks(lines, limit, structured, &mut result);
                } else {
                    prose_chunks(text, limit, SEPARATORS, &mut result);
                }
            }
        }
    }
    result
}

fn parse_structure(text: &str) -> Option<Value> {
    if text.trim_start().starts_with(['[', '{']) {
        serde_json::from_str(text).ok()
    } else {
        None
    }
}

fn parse_jsonl(text: &str, structured: usize) -> Option<Vec<(&str, Option<Value>)>> {
    // A JSONL candidate starts with an object and contains at least two non-empty lines.
    if !text.trim_start().starts_with('{') || lines(text).take(2).count() != 2 {
        return None;
    }
    lines(text)
        .map(|line| {
            let value = serde_json::from_str::<Value>(line).ok()?;
            if !value.is_object() {
                return None;
            }
            Some((line, (width(line) > structured).then_some(value)))
        })
        .collect()
}

pub(super) fn conversation(text: &str) -> Option<Vec<Value>> {
    let Value::Array(entries) = parse_structure(text)? else {
        return None;
    };
    entries.iter().all(Value::is_object).then_some(entries)
}

/// Join a document while retaining parsed conversations for chunk planning.
pub(super) fn join_parts(parts: &[&str]) -> (String, Vec<Option<Vec<Value>>>) {
    if parts.iter().all(|text| text.trim_start().starts_with('[')) {
        let parsed: Vec<_> = parts.iter().map(|text| conversation(text)).collect();
        if parsed.iter().all(Option::is_some) {
            let entries: Vec<_> = parsed.iter().flatten().flatten().collect();
            return (dumps(&entries), parsed);
        }
        return (parts.join("\n"), parsed);
    }
    (parts.join("\n"), (0..parts.len()).map(|_| None).collect())
}

/// Join an append boundary, using already parsed source arrays where available.
pub(super) fn join_pair(
    left: &str,
    right: &str,
    cached_left: Option<Vec<Value>>,
    cached_right: Option<Vec<Value>>,
) -> (String, Option<Value>) {
    if left.trim_start().starts_with('[')
        && right.trim_start().starts_with('[')
        && let (Some(mut left), Some(right)) = (
            cached_left.or_else(|| conversation(left)),
            cached_right.or_else(|| conversation(right)),
        )
    {
        left.extend(right);
        let value = Value::Array(left);
        return (dumps(&value), Some(value));
    }
    (format!("{left}\n{right}"), None)
}

fn flush(buffer: &mut String, output: &mut Vec<String>) {
    if !buffer.trim().is_empty() {
        output.push(buffer.trim().to_owned());
    }
    buffer.clear();
}

fn prose_chunks(text: &str, limit: usize, separators: &[&str], output: &mut Vec<String>) {
    visit_prose_chunks(text, limit, separators, &mut |chunk| {
        output.push(chunk.to_owned());
    });
}

/// The separator pieces are successive slices of the original prose. Retain
/// their byte interval until emission, avoiding an intermediate string buffer.
fn visit_prose_chunks<'a>(
    text: &'a str,
    limit: usize,
    separators: &[&str],
    emit: &mut impl FnMut(&'a str),
) {
    let Some((separator, remaining)) = separators.split_first() else {
        emit(text);
        return;
    };
    if !separator.is_empty() && !text.contains(separator) {
        visit_prose_chunks(text, limit, remaining, emit);
        return;
    }

    let mut buffer: Option<std::ops::Range<usize>> = None;
    let mut used = 0;
    let mut push = |start, end| {
        let piece = &text[start..end];
        let size = width(piece);
        if size >= limit || used + size > limit {
            if let Some(range) = buffer.take() {
                let chunk = text[range].trim();
                if !chunk.is_empty() {
                    emit(chunk);
                }
            }
            used = 0;
        }
        if size >= limit {
            visit_prose_chunks(piece, limit, remaining, emit);
        } else {
            if let Some(range) = &mut buffer {
                range.end = end;
            } else {
                buffer = Some(start..end);
            }
            used += size;
        }
    };
    if separator.is_empty() {
        for (start, ch) in text.char_indices() {
            push(start, start + ch.len_utf8());
        }
    } else {
        let mut start = 0;
        for (end, _) in text.match_indices(separator) {
            if end > start {
                push(start, end);
            }
            start = end;
        }
        if start < text.len() {
            push(start, text.len());
        }
    }
    if let Some(range) = buffer {
        let chunk = text[range].trim();
        if !chunk.is_empty() {
            emit(chunk);
        }
    }
}

#[cfg(test)]
fn prose_chunks_eager(text: &str, limit: usize, separators: &[&str], output: &mut Vec<String>) {
    let Some((separator, remaining)) = separators.split_first() else {
        output.push(text.into());
        return;
    };
    if !separator.is_empty() && !text.contains(separator) {
        prose_chunks_eager(text, limit, remaining, output);
        return;
    }

    let mut buffer = String::new();
    let mut used = 0;
    let mut push = |piece: &str| {
        let size = width(piece);
        if size >= limit || used + size > limit {
            flush(&mut buffer, output);
            used = 0;
        }
        if size >= limit {
            prose_chunks_eager(piece, limit, remaining, output);
        } else {
            buffer.push_str(piece);
            used += size;
        }
    };
    if separator.is_empty() {
        for (start, ch) in text.char_indices() {
            push(&text[start..start + ch.len_utf8()]);
        }
    } else {
        let mut start = 0;
        for (end, _) in text.match_indices(separator) {
            if end > start {
                push(&text[start..end]);
            }
            start = end;
        }
        if start < text.len() {
            push(&text[start..]);
        }
    }
    flush(&mut buffer, output);
}

pub(super) fn placeholders(text: &str) -> impl Iterator<Item = (usize, &str, &str)> {
    text.match_indices(PLACEHOLDER).filter_map(|(start, _)| {
        let body = &text[start + PLACEHOLDER.len()..];
        let id = body.get(..12)?;
        if !id
            .bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
            || !body[12..].starts_with('⟧')
        {
            return None;
        }
        Some((
            start,
            &text[start..start + PLACEHOLDER.len() + 12 + '⟧'.len_utf8()],
            id,
        ))
    })
}

fn image_chunks(text: &str, limit: usize, image_limit: usize, output: &mut Vec<String>) {
    let mut image_count = 0;
    let mut buffer = String::new();
    let mut used = 0;
    let mut start = 0;
    let segments = placeholders(text).flat_map(|(offset, placeholder, _)| {
        let prose = &text[start..offset];
        start = offset + placeholder.len();
        [(prose, false), (placeholder, true)]
    });
    // The final prose run follows the last placeholder.
    let end = placeholders(text)
        .last()
        .map_or(0, |(offset, placeholder, _)| offset + placeholder.len());
    for (segment, image) in segments.chain([(&text[end..], false)]) {
        let size = width(segment);
        if image {
            if !buffer.is_empty() && (used + size > limit || image_count == image_limit) {
                flush(&mut buffer, output);
                used = 0;
                image_count = 0;
            }
            buffer.push_str(segment);
            used += size;
            image_count += 1;
        } else if used + size <= limit {
            buffer.push_str(segment);
            used += size;
        } else {
            let room = limit.saturating_sub(used);
            let budget = if !buffer.is_empty() && room >= (limit / 4).max(1) {
                room
            } else {
                flush(&mut buffer, output);
                used = 0;
                image_count = 0;
                limit
            };
            let mut prose = Vec::new();
            prose_chunks(segment, budget, SEPARATORS, &mut prose);
            for piece in prose {
                let size = width(&piece);
                if !buffer.is_empty() && used + size > limit {
                    flush(&mut buffer, output);
                    used = 0;
                    image_count = 0;
                }
                buffer.push_str(&piece);
                used += size;
            }
        }
    }
    flush(&mut buffer, output);
}

fn lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().filter(|line| !line.trim().is_empty())
}

fn jsonl_chunks(
    lines: Vec<(&str, Option<Value>)>,
    limit: usize,
    structured: usize,
    output: &mut Vec<String>,
) {
    let mut buffer = String::new();
    let mut used = 0;
    for (line, parsed) in lines {
        let size = width(line);
        if (size > structured || used + size + 1 > limit) && !buffer.is_empty() {
            output.push(std::mem::take(&mut buffer));
            used = 0;
        }
        if size > structured {
            if let Some(object) = parsed {
                oversized_object(line, &object, structured.min(limit), output);
            }
            continue;
        }
        if !buffer.is_empty() {
            buffer.push('\n');
        }
        buffer.push_str(line);
        used += size + 1;
    }
    if !buffer.is_empty() {
        output.push(buffer);
    }
}

fn conversation_chunks(
    turns: Vec<Value>,
    limit: usize,
    structured: usize,
    output: &mut Vec<String>,
) {
    let mut group = Vec::new();
    let mut used = 2;
    for turn in turns {
        let size = json_width(&turn);
        if (size > structured || used + size + 1 > limit) && !group.is_empty() {
            output.push(dumps(&Value::Array(std::mem::take(&mut group))));
            used = 2;
        }
        if size > structured {
            let fragment_limit = structured.min(limit);
            let budget = fragment_limit.saturating_sub(2);
            if let Some(pieces) = split_value(&turn, budget, floor(budget)) {
                output.extend(
                    pieces
                        .into_iter()
                        .map(|piece| dumps(&Value::Array(vec![piece]))),
                );
            } else {
                prose_chunks(&dumps(&turn), fragment_limit, SEPARATORS, output);
            }
        } else {
            group.push(turn);
            used += size + 1;
        }
    }
    if !group.is_empty() || output.is_empty() {
        output.push(dumps(&Value::Array(group)));
    }
}

const fn floor(limit: usize) -> usize {
    limit - limit / 4
}

fn oversized_object(text: &str, object: &Value, limit: usize, output: &mut Vec<String>) {
    if let Some(pieces) = split_value(object, limit, floor(limit)) {
        output.extend(pieces.iter().map(dumps));
    } else {
        prose_chunks(text, limit, SEPARATORS, output);
    }
}

fn split_value(value: &Value, budget: usize, floor: usize) -> Option<Vec<Value>> {
    let size = json_width(value);
    if size <= budget {
        return Some(vec![value.clone()]);
    }
    if budget < floor {
        return None;
    }
    match value {
        Value::String(text) => split_string(text, budget),
        Value::Array(items) => split_list(items, budget, floor),
        Value::Object(object) => {
            let (key, inner_width, inner) = object
                .iter()
                .map(|(key, v)| (key, json_width(v), v))
                .reduce(|a, b| if a.1 >= b.1 { a } else { b })?;
            let empty = match inner {
                Value::String(_) => Value::String(String::new()),
                Value::Array(_) => Value::Array(Vec::new()),
                Value::Object(_) => Value::Object(serde_json::Map::new()),
                _ => return None,
            };
            let inner_budget = budget.checked_add(inner_width)?.checked_sub(size)?;
            let mut repeated = object.clone();
            repeated.insert(key.clone(), empty);
            Some(
                split_value(inner, inner_budget, floor)?
                    .into_iter()
                    .map(|part| {
                        repeated.insert(key.clone(), part);
                        Value::Object(repeated.clone())
                    })
                    .collect(),
            )
        }
        _ => None,
    }
}

fn split_list(items: &[Value], budget: usize, floor: usize) -> Option<Vec<Value>> {
    let mut result = Vec::new();
    let mut group = Vec::new();
    let mut used = 2;
    for item in items {
        let size = json_width(item);
        if !group.is_empty() && used + size + 2 > budget {
            result.push(Value::Array(std::mem::take(&mut group)));
            used = 2;
        }
        if used + size + usize::from(!group.is_empty()) * 2 <= budget {
            used += size + usize::from(!group.is_empty()) * 2;
            group.push(item.clone());
        } else {
            result.extend(
                split_value(item, budget.checked_sub(2)?, floor)?
                    .into_iter()
                    .map(|part| Value::Array(vec![part])),
            );
        }
    }
    if !group.is_empty() {
        result.push(Value::Array(group));
    }
    Some(result)
}

fn split_string(mut text: &str, budget: usize) -> Option<Vec<Value>> {
    let mut result = Vec::new();
    while !text.is_empty() {
        let mut used = 2;
        let (mut end, mut count) = (0, 0);
        for (start, ch) in text.char_indices() {
            used += escaped_width(ch);
            if used > budget {
                break;
            }
            end = start + ch.len_utf8();
            count += 1;
        }
        if end == 0 {
            return None;
        }
        if end < text.len() {
            for separator in STRING_CUTS {
                if let Some(at) = text[..end].rfind(separator) {
                    let cut = at + separator.len();
                    if width(&text[..cut]) > count / 2 {
                        end = cut;
                        break;
                    }
                }
            }
        }
        result.push(Value::String(text[..end].into()));
        text = &text[end..];
    }
    Some(result)
}

// Python's json.dumps(..., ensure_ascii=False) uses spaces between fields and
// preserves key order. Both details affect persisted chunk hashes.
pub(super) fn dumps<T: Serialize + ?Sized>(value: &T) -> String {
    let mut bytes = Vec::new();
    // A JSON Value is serializable, and writing to a Vec cannot fail.
    value
        .serialize(&mut Serializer::with_formatter(&mut bytes, PythonSpacing))
        .expect("JSON value serializes into memory");
    String::from_utf8(bytes).expect("JSON serialization emits valid UTF-8")
}

struct PythonSpacing;

impl Formatter for PythonSpacing {
    fn begin_array_value<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(writer, first)
    }

    fn begin_object_value<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

const fn escaped_width(ch: char) -> usize {
    match ch {
        '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 2,
        '\u{0}'..='\u{1f}' => 6,
        _ => 1,
    }
}

fn string_width(text: &str) -> usize {
    2 + text.chars().map(escaped_width).sum::<usize>()
}

fn json_width(value: &Value) -> usize {
    match value {
        Value::Array(values) => {
            2 + values.len().saturating_sub(1) * 2 + values.iter().map(json_width).sum::<usize>()
        }
        Value::Object(fields) => {
            2 + fields.len().saturating_sub(1) * 2
                + fields
                    .iter()
                    .map(|(key, value)| string_width(key) + 2 + json_width(value))
                    .sum::<usize>()
        }
        Value::String(text) => string_width(text),
        scalar => scalar.to_string().len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prose_intervals_preserve_recursive_chunk_boundaries() {
        for text in [
            "  one two three.  we go.\n\nnext paragraph.",
            "中華 emoji 🌈 and a long word.",
            "xxxxxxxxxxxxx",
            " ",
            "",
        ] {
            for limit in [1, 2, 5, 20] {
                let mut baseline = Vec::new();
                let mut candidate = Vec::new();
                prose_chunks_eager(text, limit, SEPARATORS, &mut baseline);
                prose_chunks(text, limit, SEPARATORS, &mut candidate);
                assert_eq!(baseline, candidate);
            }
        }
    }

    #[test]
    #[ignore = "release-mode prose interval benchmark"]
    fn benchmark_prose_intervals() {
        use std::{hint::black_box, time::Instant};
        for (kind, text) in [
            ("small", "A compiler makes programs. ".repeat(20)),
            (
                "large",
                "Compiler evidence 中華.\nAnother line with a source.\n\n".repeat(100_000),
            ),
            ("unbroken", "中華".repeat(50_000)),
        ] {
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            let mut old = Vec::new();
            prose_chunks_eager(&text, 700, SEPARATORS, &mut old);
            for round in 0..7 {
                for which in [round % 3, (round + 1) % 3, (round + 2) % 3] {
                    let start = Instant::now();
                    if which == 2 {
                        let mut slices = Vec::new();
                        visit_prose_chunks(black_box(&text), 700, SEPARATORS, &mut |part| {
                            slices.push(part);
                        });
                        times[which].push(start.elapsed());
                        assert_eq!(slices, old.iter().map(String::as_str).collect::<Vec<_>>());
                    } else {
                        let mut out = Vec::new();
                        if which == 0 {
                            prose_chunks_eager(black_box(&text), 700, SEPARATORS, &mut out);
                        } else {
                            prose_chunks(black_box(&text), 700, SEPARATORS, &mut out);
                        }
                        times[which].push(start.elapsed());
                        assert_eq!(out, old);
                    }
                }
            }
            for sample in &mut times {
                sample.sort_unstable();
            }
            println!(
                "prose {kind} {} bytes {} chunks: buffered {:?}, intervals owned {:?}, intervals borrowed {:?}",
                text.len(),
                old.len(),
                times[0][3],
                times[1][3],
                times[2][3]
            );
        }
    }

    #[test]
    fn mixed_document_join_preserves_original_sources() {
        let valid = r#"[{"role":"user","content":"Hi"}]"#;
        let invalid = "[plain text]";
        let (joined, parsed) = join_parts(&[valid, invalid]);
        assert_eq!(joined, format!("{valid}\n{invalid}"));
        assert!(parsed[0].is_some() && parsed[1].is_none());
        let (joined, parsed) = join_pair(valid, invalid, parsed[0].clone(), None);
        assert_eq!(joined, format!("{valid}\n{invalid}"));
        assert!(parsed.is_none());
    }

    #[test]
    fn json_width_matches_formatted_unicode_and_escapes() {
        let value = serde_json::json!({"界":["\"\n\r\t\\\u{0}\u{8}\u{c}\u{1f}",true,null,10,1.5], "nested":{"emoji":"🚀"}});
        let encoded = dumps(&value);
        assert_eq!(
            encoded,
            r#"{"界": ["\"\n\r\t\\\u0000\b\f\u001f", true, null, 10, 1.5], "nested": {"emoji": "🚀"}}"#
        );
        assert_eq!(json_width(&value), width(&encoded));
        assert_eq!(serde_json::from_str::<Value>(&encoded).unwrap(), value);
    }

    #[test]
    fn chunk_boundaries_match_python() {
        type Case = (String, usize, usize, usize, Vec<String>);
        let cases: Vec<Case> =
            serde_json::from_str(include_str!("../../tests/golden/chunks.json")).unwrap();
        assert!(cases.len() >= 100);
        for (index, (text, max, structured, images, expected)) in cases.into_iter().enumerate() {
            assert_eq!(
                chunks(&text, max, structured, images),
                expected,
                "Python case {index}"
            );
        }
    }
}
