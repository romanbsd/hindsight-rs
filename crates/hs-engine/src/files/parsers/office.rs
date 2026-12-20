//! Bounded Office Open XML text extraction with the maintained ZIP and XML parsers.
//! D-105: common DOCX and PPTX document structure, without the old `OfficeMD` dependency graph.

use hs_core::{Error, Result};
use roxmltree::{Document, Node, ParsingOptions};
use std::{
    collections::HashMap,
    fmt::Write as _,
    io::{Cursor, Read as _},
};
use zip::ZipArchive;

const MAX_EXPANDED: u64 = 256 * 1024 * 1024;
const MAX_XML_BYTES: u64 = 16 * 1024 * 1024;
const MAX_XML_NODES: u32 = 500_000;
const WML: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const DRAWING: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
const REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

type OfficeZip<'a> = ZipArchive<Cursor<&'a [u8]>>;

fn invalid(error: impl std::fmt::Display) -> Error {
    Error::BadRequest(format!("Office conversion failed: {error}"))
}

pub(super) fn archive(data: &[u8]) -> Result<OfficeZip<'_>> {
    let mut archive = ZipArchive::new(Cursor::new(data)).map_err(invalid)?;
    if archive.len() > 10_000 {
        return Err(invalid("archive contains too many entries"));
    }
    archive.validate_header_consistency().map_err(invalid)?;
    let mut expanded = 0u64;
    for index in 0..archive.len() {
        let file = archive.by_index_raw(index).map_err(invalid)?;
        expanded = expanded
            .checked_add(file.size())
            .ok_or_else(|| invalid("archive size overflow"))?;
        if expanded > MAX_EXPANDED || file.is_symlink() || file.encrypted() {
            return Err(invalid(
                "archive exceeds safe expansion limits or contains protected entries",
            ));
        }
    }
    Ok(archive)
}

fn xml_part(archive: &mut OfficeZip<'_>, name: &str) -> Result<String> {
    let file = archive.by_name(name).map_err(invalid)?;
    if file.size() > MAX_XML_BYTES {
        return Err(invalid("XML part is too large"));
    }
    let mut data = String::new();
    file.take(MAX_XML_BYTES + 1)
        .read_to_string(&mut data)
        .map_err(invalid)?;
    if u64::try_from(data.len()).unwrap_or(u64::MAX) > MAX_XML_BYTES {
        return Err(invalid("XML part exceeds expansion limit"));
    }
    Ok(data)
}

fn parse(text: &str) -> Result<Document<'_>> {
    let document = Document::parse_with_options(
        text,
        ParsingOptions {
            nodes_limit: MAX_XML_NODES,
            ..Default::default()
        },
    )
    .map_err(invalid)?;
    let mut ends = Vec::with_capacity(32);
    for node in document.descendants() {
        let id = node.id().get();
        while ends.last().is_some_and(|end| id > *end) {
            ends.pop();
        }
        if ends.len() == 256 {
            return Err(invalid("XML nesting depth exceeds limit"));
        }
        ends.push(
            node.descendants()
                .next_back()
                .map_or(id, |last| last.id().get()),
        );
    }
    Ok(document)
}

fn paragraph_text(paragraph: Node<'_, '_>, namespace: &str) -> String {
    let mut text = String::new();
    for part in paragraph
        .descendants()
        .filter(|node| node.tag_name().namespace() == Some(namespace))
    {
        match part.tag_name().name() {
            "t" => text.push_str(part.text().unwrap_or_default()),
            "tab" => text.push('\t'),
            "br" | "cr" => text.push('\n'),
            _ => {}
        }
    }
    text
}

fn word_paragraph(node: Node<'_, '_>, output: &mut String) {
    let text = paragraph_text(node, WML);
    if text.trim().is_empty() {
        return;
    }
    let style = node
        .descendants()
        .find(|child| child.has_tag_name((WML, "pStyle")))
        .and_then(|child| child.attribute((WML, "val")));
    let heading = style
        .and_then(|style| style.strip_prefix("Heading"))
        .and_then(|number| number.parse::<usize>().ok())
        .filter(|number| (1..=6).contains(number));
    if let Some(level) = heading {
        output.push_str(&"#".repeat(level));
        output.push(' ');
    } else if node
        .descendants()
        .any(|child| child.has_tag_name((WML, "numPr")))
    {
        output.push_str("- ");
    }
    output.push_str(&text);
    output.push_str("\n\n");
}

fn push_markdown(output: &mut String, text: &str) -> Result<()> {
    if text.len() > super::MAX_MARKDOWN.saturating_sub(output.len()) {
        return Err(invalid("converted content exceeds size limit"));
    }
    output.push_str(text);
    Ok(())
}

fn word_table(table: Node<'_, '_>, output: &mut String) -> Result<()> {
    let rows = table.children().filter(|row| row.has_tag_name((WML, "tr")));
    for (index, row) in rows.enumerate() {
        let mut count = 0;
        for cell in row.children().filter(|cell| cell.has_tag_name((WML, "tc"))) {
            push_markdown(output, "| ")?;
            for (i, paragraph) in cell
                .descendants()
                .filter(|p| p.has_tag_name((WML, "p")))
                .enumerate()
            {
                if i > 0 {
                    push_markdown(output, "<br>")?;
                }
                let text = paragraph_text(paragraph, WML);
                let mut start = 0;
                for (offset, marker) in text.match_indices(['|', '\n']) {
                    push_markdown(output, &text[start..offset])?;
                    push_markdown(output, if marker == "|" { "\\|" } else { "<br>" })?;
                    start = offset + 1;
                }
                push_markdown(output, &text[start..])?;
            }
            push_markdown(output, " ")?;
            count += 1;
        }
        push_markdown(output, "|\n")?;
        if index == 0 {
            for _ in 0..count {
                push_markdown(output, "| --- ")?;
            }
            push_markdown(output, "|\n")?;
        }
    }
    push_markdown(output, "\n")
}

pub(super) fn docx(data: &[u8]) -> Result<String> {
    let mut archive = archive(data)?;
    let source = xml_part(&mut archive, "word/document.xml")?;
    let document = parse(&source)?;
    let mut output = String::new();
    let mut table_end = 0;
    for node in document
        .descendants()
        .filter(|node| node.has_tag_name((WML, "p")) || node.has_tag_name((WML, "tbl")))
    {
        if node.id().get() <= table_end {
            continue;
        }
        if node.has_tag_name((WML, "p")) {
            word_paragraph(node, &mut output);
        } else {
            word_table(node, &mut output)?;
            table_end = node
                .descendants()
                .next_back()
                .map_or(node.id().get(), |last| last.id().get());
        }
        if output.len() > super::MAX_MARKDOWN {
            return Err(invalid("converted content exceeds size limit"));
        }
    }
    Ok(output)
}

fn slide_paths(archive: &mut OfficeZip<'_>) -> Result<Vec<String>> {
    let manifest = xml_part(archive, "ppt/presentation.xml")?;
    let rels = xml_part(archive, "ppt/_rels/presentation.xml.rels")?;
    let presentation = parse(&manifest)?;
    let relationships = parse(&rels)?;
    let targets: HashMap<_, _> = relationships
        .descendants()
        .filter(|node| node.has_tag_name("Relationship"))
        .filter_map(|node| Some((node.attribute("Id")?, node.attribute("Target")?)))
        .collect();
    presentation
        .descendants()
        .filter(|node| node.has_tag_name("sldId"))
        .map(|node| {
            let relation = node
                .attribute((REL, "id"))
                .ok_or_else(|| invalid("missing slide relationship"))?;
            let target = targets
                .get(relation)
                .ok_or_else(|| invalid("missing slide target"))?;
            let path = target.strip_prefix("/ppt/").unwrap_or(target);
            if !path.starts_with("slides/")
                || path.split('/').any(|part| matches!(part, "" | "." | ".."))
                || !std::path::Path::new(path)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("xml"))
            {
                return Err(invalid("invalid slide path"));
            }
            Ok(format!("ppt/{path}"))
        })
        .collect()
}

pub(super) fn pptx(data: &[u8]) -> Result<String> {
    let mut archive = archive(data)?;
    let paths = slide_paths(&mut archive)?;
    let mut output = String::new();
    for (index, path) in paths.iter().enumerate() {
        let source = xml_part(&mut archive, path)?;
        let slide = parse(&source)?;
        writeln!(output, "## Slide {}\n", index + 1).map_err(invalid)?;
        for paragraph in slide
            .descendants()
            .filter(|node| node.has_tag_name((DRAWING, "p")))
        {
            let text = paragraph_text(paragraph, DRAWING);
            if !text.trim().is_empty() {
                output.push_str(&text);
                output.push_str("\n\n");
            }
        }
        if output.len() > super::MAX_MARKDOWN {
            return Err(invalid("converted content exceeds size limit"));
        }
    }
    Ok(output)
}

#[cfg(test)]
mod pass3_benchmarks {
    use super::*;
    use std::time::Instant;
    fn legacy_table(table: Node<'_, '_>, output: &mut String) {
        let rows = table.children().filter(|row| row.has_tag_name((WML, "tr")));
        for (index, row) in rows.enumerate() {
            let mut count = 0;
            for cell in row.children().filter(|cell| cell.has_tag_name((WML, "tc"))) {
                let content = cell
                    .descendants()
                    .filter(|p| p.has_tag_name((WML, "p")))
                    .map(|p| {
                        paragraph_text(p, WML)
                            .replace('|', "\\|")
                            .replace('\n', "<br>")
                    })
                    .collect::<Vec<_>>()
                    .join("<br>");
                let _ = write!(output, "| {content} ");
                count += 1;
            }
            output.push_str("|\n");
            if index == 0 {
                for _ in 0..count {
                    output.push_str("| --- ");
                }
                output.push_str("|\n");
            }
        }
        output.push('\n');
    }

    #[test]
    #[ignore = "paired release Office XML traversal and escaping benchmark"]
    fn benchmark_pass3_office_tables() {
        let rows="<w:tr><w:tc><w:p><w:r><w:t>text | value</w:t><w:br/><w:t>more</w:t></w:r></w:p><w:p><w:r><w:t>next</w:t></w:r></w:p></w:tc></w:tr>".repeat(10000);
        let xml = format!(
            "<w:document xmlns:w=\"{WML}\"><w:body><w:tbl>{rows}</w:tbl></w:body></w:document>"
        );
        let mut times = [Vec::new(), Vec::new()];
        let mut expected = None;
        for round in 0..9 {
            for variant in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                let document = if variant == 0 {
                    let doc = Document::parse_with_options(
                        &xml,
                        ParsingOptions {
                            nodes_limit: MAX_XML_NODES,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert!(
                        !doc.descendants()
                            .any(|node| node.ancestors().take(257).count() == 257)
                    );
                    doc
                } else {
                    parse(&xml).unwrap()
                };
                let table = document
                    .descendants()
                    .find(|node| node.has_tag_name((WML, "tbl")))
                    .unwrap();
                let mut output = String::new();
                if variant == 0 {
                    legacy_table(table, &mut output);
                } else {
                    word_table(table, &mut output).unwrap();
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                if let Some(prior) = &expected {
                    assert_eq!(&output, prior);
                } else {
                    expected = Some(output);
                }
                if round > 0 {
                    times[variant].push(elapsed);
                }
            }
        }
        for time in &mut times {
            time.sort_by(f64::total_cmp);
        }
        println!(
            "PASS3 Office 10k table rows {:.3} -> {:.3} ms",
            times[0][4], times[1][4]
        );
    }
}
