//! Portable Markdown rendering and ZIP export of the visible page tree.

use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    io::{Cursor, Write},
};

use hs_core::{Error, RequestContext, Result, cpu, types::MentalModel};
use hs_store::{
    ExportRow, KnowledgePageKind, PageExportQuery, PgStore, ReflectPage, ScopedPageNode,
    tags::TagFilter,
};
use serde::Serialize;
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

use crate::MemoryEngine;

const MAX_EXPORT_NODES: usize = 10_000;
const MAX_EXPORT_BYTES: usize = 64 * 1024 * 1024;

/// An export's flat file representation, also usable by the HTTP bundle adapter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PageBundleFile {
    pub path: String,
    pub content: String,
}

/// The portable page bundle, with a root index and individual document/history files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PageBundle {
    pub files: Vec<PageBundleFile>,
}

fn quote(text: &str) -> String {
    format!(
        "\"{}\"",
        text.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\r', "")
    )
}

fn field(out: &mut String, key: &str, value: &str) {
    let _ = writeln!(out, "{key}: {}", quote(value));
}

/// Derive the document type and display tags from stored page tags.
#[must_use]
pub fn page_type(tags: &[String]) -> (&str, Vec<&str>) {
    let mut kind = "page";
    let mut display = Vec::new();
    for tag in tags {
        if let Some(suffix) = tag.strip_prefix("type:") {
            let suffix = suffix.trim();
            if kind == "page" && !suffix.is_empty() {
                kind = suffix;
            }
        } else {
            display.push(tag.as_str());
        }
    }
    (kind, display)
}

/// Render a stored mental model as a Markdown document with YAML frontmatter.
/// Empty-content notices are presentation-only and excluded from export files.
#[must_use]
pub fn render_page_markdown(model: &MentalModel, notice_when_empty: bool) -> String {
    render_page(
        &MarkdownPage {
            id: &model.id,
            name: &model.name,
            source_query: &model.source_query,
            content: &model.content,
            tags: model.tags.as_deref().unwrap_or_default(),
            last_refreshed_at: model.last_refreshed_at,
        },
        notice_when_empty,
    )
}
struct MarkdownPage<'a> {
    id: &'a str,
    name: &'a str,
    source_query: &'a str,
    content: &'a str,
    tags: &'a [String],
    last_refreshed_at: jiff::Timestamp,
}
fn render_page(page: &MarkdownPage<'_>, notice_when_empty: bool) -> String {
    let (kind, tags) = page_type(page.tags);
    let mut out = String::from("---\n");
    field(&mut out, "id", page.id);
    field(&mut out, "type", kind);
    field(&mut out, "title", page.name);
    field(&mut out, "description", page.source_query);
    if !tags.is_empty() {
        out.push_str("tags:\n");
        for tag in tags {
            let _ = writeln!(out, "  - {}", quote(tag));
        }
    }
    field(
        &mut out,
        "timestamp",
        &hs_core::time::isoformat_utc(page.last_refreshed_at),
    );
    out.push_str("---\n");
    let body = page.content.trim();
    if !body.is_empty() {
        out.push('\n');
        out.push_str(body);
        out.push('\n');
    } else if notice_when_empty {
        out.push_str("\nNo content yet.\n");
    }
    out
}

struct PendingLog {
    id: String,
    name: String,
    raw_bytes: usize,
    text: Option<String>,
}
impl PendingLog {
    fn new(id: String, name: String) -> Self {
        Self {
            id,
            name,
            raw_bytes: 0,
            text: None,
        }
    }
    fn append(
        &mut self,
        changed_at: jiff::Timestamp,
        previous_content: Option<&str>,
        budget: usize,
    ) -> Result<()> {
        self.raw_bytes = self
            .raw_bytes
            .saturating_add(previous_content.map_or(0, str::len).saturating_add(128));
        if self.raw_bytes > budget {
            return Err(Error::BadRequest(
                "Page export exceeds the size limit".into(),
            ));
        }
        let out = self.text.get_or_insert_with(|| {
            let name = if self.name.is_empty() {
                &self.id
            } else {
                &self.name
            };
            let title = format!("{name} — history");
            let mut out = String::from("---\n");
            field(&mut out, "type", "log");
            field(&mut out, "title", &title);
            let _ = write!(out, "---\n\n# {title}\n\n");
            out
        });
        let _ = writeln!(out, "## {changed_at}\n");
        let text = previous_content.unwrap_or_default().trim();
        out.push_str(if text.is_empty() { "_(empty)_" } else { text });
        out.push_str("\n\n");
        Ok(())
    }
    fn finish(mut self) -> Option<(String, String)> {
        self.text.take().map(|mut text| {
            text.truncate(text.trim_end().len());
            text.push('\n');
            (format!("{}.log.md", self.id), text)
        })
    }
}

fn safe_page_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id == "index"
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
    {
        return Err(Error::BadRequest(
            "Page contains an unsafe export filename".into(),
        ));
    }
    Ok(())
}

fn render_index<'a>(
    nodes: impl IntoIterator<Item = &'a ScopedPageNode>,
    descriptions: &HashMap<&str, String>,
) -> Result<String> {
    let mut out = String::from("---\ntype: \"index\"\ntitle: \"Pages\"\n---\n\n# Pages\n\n");
    let mut children: HashMap<Option<&str>, Vec<&ScopedPageNode>> = HashMap::new();
    for row in nodes {
        children
            .entry(row.node.parent_id.as_deref())
            .or_default()
            .push(row);
    }
    for siblings in children.values_mut() {
        siblings.sort_by(|a, b| {
            (a.node.sort_order, &a.node.name, &a.node.id).cmp(&(
                b.node.sort_order,
                &b.node.name,
                &b.node.id,
            ))
        });
    }
    let mut stack: Vec<_> = children
        .get(&None)
        .into_iter()
        .flatten()
        .rev()
        .map(|row| (*row, 0usize))
        .collect();
    let mut visited = HashSet::new();
    while let Some((row, depth)) = stack.pop() {
        if !visited.insert(row.node.id.as_str()) || depth > 1000 {
            return Err(Error::BadRequest("Invalid or oversized page tree".into()));
        }
        let indent = "  ".repeat(depth);
        match row.node.kind {
            KnowledgePageKind::Folder => {
                let _ = writeln!(out, "{indent}- **{}/**", row.node.name);
                if let Some(nested) = children.get(&Some(row.node.id.as_str())) {
                    stack.extend(nested.iter().rev().map(|child| (*child, depth + 1)));
                }
            }
            KnowledgePageKind::Page => {
                safe_page_id(&row.node.id)?;
                let _ = write!(out, "{indent}- [{}](./{}.md)", row.node.name, row.node.id);
                if let Some(description) = descriptions
                    .get(row.node.id.as_str())
                    .filter(|text| !text.is_empty())
                {
                    let _ = write!(out, " — {description}");
                }
                out.push('\n');
            }
        }
        if out.len() > MAX_EXPORT_BYTES {
            return Err(Error::BadRequest(
                "Page export exceeds the size limit".into(),
            ));
        }
    }
    if visited.is_empty() {
        out.push_str("_No pages yet._\n");
    }
    Ok(out)
}

struct ZipSink {
    writer: ZipWriter<Cursor<Vec<u8>>>,
    paths: HashSet<String>,
}
impl ZipSink {
    fn new() -> Self {
        Self {
            writer: ZipWriter::new(Cursor::new(Vec::new())),
            paths: HashSet::new(),
        }
    }
    fn add(&mut self, file: PageBundleFile) -> Result<()> {
        if file.path.is_empty()
            || file.path == "."
            || file.path == ".."
            || file.path.contains(['/', '\\', ':'])
            || file.path.chars().any(char::is_control)
            || !self.paths.insert(file.path.clone())
        {
            return Err(Error::BadRequest(
                "Invalid or duplicate page archive path".into(),
            ));
        }
        self.writer
            .start_file(
                file.path,
                SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
            )
            .map_err(anyhow::Error::from)?;
        self.writer
            .write_all(file.content.as_bytes())
            .map_err(anyhow::Error::from)?;
        Ok(())
    }
    fn finish(self) -> Result<Vec<u8>> {
        Ok(self
            .writer
            .finish()
            .map_err(anyhow::Error::from)?
            .into_inner())
    }
}
#[cfg(test)]
fn write_zip(bundle: PageBundle) -> Result<Vec<u8>> {
    let mut sink = ZipSink::new();
    for file in bundle.files {
        sink.add(file)?;
    }
    sink.finish()
}

enum ExportSink {
    Bundle(Vec<PageBundleFile>),
    Zip(Box<ZipSink>),
}
struct ExportState {
    budget: usize,
    sink: ExportSink,
    log: Option<PendingLog>,
}
impl ExportState {
    fn new(sink: ExportSink) -> Self {
        Self {
            budget: MAX_EXPORT_BYTES,
            sink,
            log: None,
        }
    }
    fn add(&mut self, path: String, content: String) -> Result<()> {
        if !cpu::charge(&mut self.budget, path.len())
            || !cpu::charge(&mut self.budget, content.len())
        {
            return Err(Error::BadRequest(
                "Page export exceeds the size limit".into(),
            ));
        }
        let file = PageBundleFile { path, content };
        match &mut self.sink {
            ExportSink::Bundle(files) => files.push(file),
            ExportSink::Zip(writer) => writer.add(file)?,
        }
        Ok(())
    }
}

impl MemoryEngine {
    /// Export all visible pages and their refresh history as a portable Markdown bundle.
    /// A bank-wide archive is limited to 10,000 nodes and 64 MiB of rendered content.
    ///
    /// # Errors
    /// Rejects oversized or malformed trees, cancellation and database errors.
    pub async fn export_pages(
        &self,
        bank: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<PageBundle> {
        match self
            .export_pages_into(bank, scope, ctx, ExportSink::Bundle(Vec::new()))
            .await?
        {
            ExportSink::Bundle(files) => Ok(PageBundle { files }),
            ExportSink::Zip(_) => Err(anyhow::anyhow!("Unexpected ZIP export sink").into()),
        }
    }

    async fn export_pages_into(
        &self,
        bank: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
        sink: ExportSink,
    ) -> Result<ExportSink> {
        let ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        ctx.check_cancelled()?;
        super::crud::validate_scope(scope)?;
        let (mut tx, tree) = self.store.page_export_snapshot(&schema, bank).await?;
        let tree = super::crud::filter_page_tree(tree, scope, None)?;
        if tree.len() > MAX_EXPORT_NODES {
            return Err(Error::BadRequest(
                "Page export exceeds the node limit".into(),
            ));
        }
        let mut page_rows = Vec::new();
        let mut ids = Vec::new();
        for row in tree
            .iter()
            .filter(|row| row.node.kind == KnowledgePageKind::Page)
        {
            safe_page_id(&row.node.id)?;
            if let Some(id) = &row.node.mental_model_id {
                page_rows.push(row);
                ids.push(id.clone());
            }
        }
        let page_rows = &page_rows;
        let state = PgStore::fold_export_rows_prepared_in(
            &mut tx,
            &schema,
            bank,
            &PageExportQuery {
                ids: &ids,
                tags: scope,
                max_history_bytes: MAX_EXPORT_BYTES,
            },
            &ctx,
            ExportState::new(sink),
            |mut state, index| {
                let descriptions: HashMap<_, _> = index
                    .into_iter()
                    .map(|(position, source)| {
                        let row = page_rows
                            .get(position)
                            .ok_or_else(|| anyhow::anyhow!("Invalid export page position"))?;
                        Ok((row.node.id.as_str(), source))
                    })
                    .collect::<Result<_>>()?;
                let visible = tree.iter().filter(|row| {
                    row.node.kind == KnowledgePageKind::Folder
                        || descriptions.contains_key(row.node.id.as_str())
                });
                state.add("index.md".into(), render_index(visible, &descriptions)?)?;
                let remaining = state.budget;
                Ok((state, remaining))
            },
            |mut state, item| async move {
                state = match item {
                    ExportRow::Page { position, model } => {
                        let row = page_rows
                            .get(position)
                            .ok_or_else(|| anyhow::anyhow!("Invalid export page position"))?;
                        let state = self.flush_export_log(state).await?;
                        self.add_export_page(state, model, row).await?
                    }
                    ExportRow::History {
                        changed_at,
                        previous_content,
                    } => {
                        let bytes = previous_content.as_deref().map_or(0, str::len);
                        cpu::bounded_cpu_if_large(&self.cpu_slots, bytes, move || {
                            let log = state.log.as_mut().ok_or_else(|| {
                                anyhow::anyhow!("Export history arrived without a page")
                            })?;
                            log.append(changed_at, previous_content.as_deref(), state.budget)?;
                            Ok::<_, Error>(state)
                        })
                        .await??
                    }
                };
                let remaining = state.budget;
                Ok((state, remaining))
            },
        )
        .await?;
        let sink = self.flush_export_log(state).await?.sink;
        tx.commit()
            .await
            .map_err(|error| Error::Db(Box::new(error)))?;
        Ok(sink)
    }

    async fn flush_export_log(&self, mut state: ExportState) -> Result<ExportState> {
        if let Some((path, text)) = state.log.take().and_then(PendingLog::finish) {
            state = cpu::bounded_cpu_if_large(&self.cpu_slots, text.len(), move || {
                state.add(path, text)?;
                Ok::<_, Error>(state)
            })
            .await??;
        }
        Ok(state)
    }

    async fn add_export_page(
        &self,
        mut state: ExportState,
        model: ReflectPage,
        row: &ScopedPageNode,
    ) -> Result<ExportState> {
        if model.content.len() > state.budget {
            return Err(Error::BadRequest(
                "Page export exceeds the size limit".into(),
            ));
        }
        let id = row.node.id.clone();
        let name = row.node.name.clone();
        let bytes = model.content.len();
        cpu::bounded_cpu_if_large(&self.cpu_slots, bytes, move || {
            let rendered = render_page(
                &MarkdownPage {
                    id: &id,
                    name: &name,
                    source_query: &model.source_query,
                    content: &model.content,
                    tags: model.tags.as_deref().unwrap_or_default(),
                    last_refreshed_at: model.last_refreshed_at,
                },
                false,
            );
            state.add(format!("{id}.md"), rendered)?;
            state.log = Some(PendingLog::new(id, name));
            Ok::<_, Error>(state)
        })
        .await?
    }

    /// Export the same bundle as a flat ZIP archive with stored Markdown entries.
    ///
    /// # Errors
    /// Propagates scope, storage, size and archive errors.
    pub async fn export_pages_zip(
        &self,
        bank: &str,
        scope: &TagFilter,
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        let sink = self
            .export_pages_into(bank, scope, ctx, ExportSink::Zip(Box::new(ZipSink::new())))
            .await?;
        ctx.check_cancelled()?;
        match sink {
            ExportSink::Zip(writer) => writer.finish(),
            ExportSink::Bundle(_) => Err(anyhow::anyhow!("Unexpected bundle export sink").into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hs_core::time::utc_now;
    use hs_store::KnowledgePage;

    fn node(id: &str, name: &str, parent: Option<&str>, kind: KnowledgePageKind) -> ScopedPageNode {
        ScopedPageNode {
            node: KnowledgePage {
                id: id.into(),
                bank_id: "bank".into(),
                name: name.into(),
                parent_id: parent.map(str::to_owned),
                kind,
                mental_model_id: (kind == KnowledgePageKind::Page).then(|| format!("mm-{id}")),
                sort_order: 0,
                managed: false,
                created_at: utc_now(),
                updated_at: utc_now(),
            },
            tags: None,
        }
    }

    #[test]
    fn markdown_index_preserves_hierarchy_and_refuses_unsafe_paths() {
        let nodes = [
            node("kf-a", "Runbooks", None, KnowledgePageKind::Folder),
            node("kp-one", "Orders", Some("kf-a"), KnowledgePageKind::Page),
        ];
        assert_eq!(
            render_index(&nodes, &HashMap::from([("kp-one", "q?".into())])).unwrap(),
            "---\ntype: \"index\"\ntitle: \"Pages\"\n---\n\n# Pages\n\n- **Runbooks/**\n  - [Orders](./kp-one.md) — q?\n"
        );
        let unsafe_node = [node("../escape", "Unsafe", None, KnowledgePageKind::Page)];
        assert!(render_index(&unsafe_node, &HashMap::new()).is_err());
        assert!(
            write_zip(PageBundle {
                files: vec![PageBundleFile {
                    path: "../escape.md".into(),
                    content: String::new()
                }]
            })
            .is_err()
        );
    }

    #[test]
    fn document_type_and_scalar_rendering_are_stable() {
        let tags = vec!["type:runbook".into(), "type:guide".into(), "sales".into()];
        assert_eq!(page_type(&tags), ("runbook", vec!["sales"]));
        assert_eq!(quote("true \"x\"\n"), "\"true \\\"x\\\"\\n\"");
        assert_eq!(page_type(&[]), ("page", vec![]));
    }
}
