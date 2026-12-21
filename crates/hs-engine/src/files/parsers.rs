mod office;

use crate::MemoryEngine;
use bytes::Bytes;
use hs_core::{Error, RequestContext, Result, config::HindsightConfig};
use rig_core::message::{ImageMediaType, Message, MimeType, UserContent};
use serde_json::{Value, json};
use std::time::Duration;

const NAMES: [&str; 3] = ["markitdown", "iris", "llama_parse"];
const PARSE_TIMEOUT: Duration = Duration::from_secs(300);
// D-105: finite parser response and expansion bounds; native format libraries.
pub(super) const MAX_MARKDOWN: usize = 32 * 1024 * 1024;
const MAX_REMOTE_RESPONSE: usize = 64 * 1024 * 1024;

pub(super) fn validate_chain(config: &HindsightConfig, names: &[String]) -> Result<()> {
    if names.is_empty() || names.len() > NAMES.len() {
        return Err(Error::BadRequest("Invalid parser fallback chain".into()));
    }
    for name in names {
        if !NAMES.contains(&name.as_str())
            || config
                .file_parser_allowlist
                .as_ref()
                .is_some_and(|allowed| !allowed.contains(name))
        {
            return Err(Error::BadRequest(format!(
                "Parser '{name}' is not available"
            )));
        }
    }
    Ok(())
}

impl MemoryEngine {
    /// Convert an uploaded file using a validated, ordered parser chain.
    /// # Errors
    /// Returns cancellation, missing parser configuration or conversion errors.
    pub async fn convert_file(
        &self,
        data: &[u8],
        filename: &str,
        mime: &str,
        chain: &[String],
        ctx: &RequestContext,
    ) -> Result<(String, String)> {
        self.convert_file_bytes(Bytes::copy_from_slice(data), filename, mime, chain, ctx)
            .await
    }

    pub(super) async fn convert_file_bytes(
        &self,
        data: Bytes,
        filename: &str,
        mime: &str,
        chain: &[String],
        ctx: &RequestContext,
    ) -> Result<(String, String)> {
        validate_chain(&self.config, chain)?;
        let declared = mime.split(';').next().unwrap_or(mime);
        let mime = mime_guess::from_path(filename)
            .first_raw()
            .or_else(|| (!declared.is_empty()).then_some(declared))
            .unwrap_or("application/octet-stream")
            .to_ascii_lowercase();
        let mime = mime.as_str();
        let mut errors = Vec::new();
        for parser in chain {
            ctx.check_cancelled()?;
            let convert = async {
                match parser.as_str() {
                    "markitdown" => self.local_parse(data.clone(), mime).await,
                    "iris" => {
                        iris(
                            self.file_parser_client
                                .get_or_try_init(|| async { client() })
                                .await?,
                            &self.config,
                            data.clone(),
                            filename,
                            mime,
                        )
                        .await
                    }
                    "llama_parse" => {
                        llama_parse(
                            self.file_parser_client
                                .get_or_try_init(|| async { client() })
                                .await?,
                            &self.config,
                            data.clone(),
                            filename,
                            mime,
                        )
                        .await
                    }
                    _ => Err(Error::BadRequest("Unknown file parser".into())),
                }
            };
            let result = tokio::select! {
                ()=ctx.cancel.cancelled()=>return Err(Error::Cancelled),
                result=tokio::time::timeout(PARSE_TIMEOUT,convert)=>result.unwrap_or_else(|_| Err(Error::Upstream("File conversion timed out".into()))),
            };
            match result {
                Ok(mut text) if !text.trim().is_empty() && text.len() <= MAX_MARKDOWN => {
                    if text.contains('\0') {
                        text.retain(|c| c != '\0');
                    }
                    return Ok((text, parser.clone()));
                }
                Ok(_) => errors.push(format!("{parser}: empty or oversized conversion")),
                Err(err) => errors.push(format!("{parser}: {err}")),
            }
        }
        Err(Error::Upstream(format!(
            "All file parsers failed: {}",
            errors.join("; ")
        )))
    }

    async fn local_parse(&self, data: Bytes, mime: &str) -> Result<String> {
        if mime.starts_with("image/") {
            if !self.config.file_parser_markitdown_ocr_enabled {
                return Err(Error::BadRequest("Image OCR is disabled".into()));
            }
            let media = ImageMediaType::from_mime_type(mime)
                .ok_or_else(|| Error::BadRequest("Unsupported OCR image type".into()))?;
            let slot = &self.models.vlm;
            let model = slot.model().ok_or_else(|| {
                Error::BadRequest("Image OCR requires a configured vision LLM".into())
            })?;
            let request = slot.request(Message::User {
                content: vec![
                    UserContent::text(&self.config.file_parser_markitdown_ocr_prompt),
                    UserContent::image_raw(data.to_vec(), Some(media), None),
                ],
            });
            let result = hs_models::llm::model_call(model, "file_ocr", request)
                .await
                .map_err(|_| Error::Upstream("Image OCR completion failed".into()))?;
            return Ok(result.text());
        }
        let mime = mime.to_owned();
        hs_core::cpu::bounded_cpu(&self.cpu_slots, move || local_document(&data, &mime)).await?
    }
}

pub(crate) fn local_document(data: &[u8], mime: &str) -> Result<String> {
    let failure = |err: &dyn std::fmt::Display| {
        Error::BadRequest(format!("Document conversion failed: {err}"))
    };
    match mime {
        "application/pdf" => pdf_text(data),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => {
            office::docx(data)
        }
        "application/vnd.openxmlformats-officedocument.presentationml.presentation" => {
            office::pptx(data)
        }
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        | "application/vnd.ms-excel.sheet.binary.macroenabled"
        | "application/vnd.ms-excel.sheet.macroenabled.12"
        | "application/vnd.oasis.opendocument.spreadsheet" => {
            office::archive(data)?;
            spreadsheet(data)
        }
        "application/vnd.ms-excel" => spreadsheet(data),
        "text/html" | "application/xhtml+xml" => {
            let text = std::str::from_utf8(data).map_err(|err| failure(&err))?;
            let result = mdream::html_to_markdown_result(
                text,
                mdream::HtmlToMarkdownOptions {
                    max_node_bytes: MAX_MARKDOWN,
                    ..Default::default()
                },
            );
            if result.truncated {
                return Err(Error::BadRequest(
                    "HTML conversion exceeds size limit".into(),
                ));
            }
            Ok(result.markdown)
        }
        value
            if value.starts_with("text/")
                || matches!(value, "application/json" | "application/xml") =>
        {
            String::from_utf8(data.to_vec()).map_err(|err| failure(&err))
        }
        _ => Err(Error::BadRequest(format!(
            "Unsupported local parser media type: {mime}"
        ))),
    }
}

fn pdf_text(data: &[u8]) -> Result<String> {
    let failure =
        |error: lopdf::Error| Error::BadRequest(format!("PDF conversion failed: {error}"));
    let document = lopdf::Document::load_mem_with_options(
        data,
        lopdf::LoadOptions::with_max_decompressed_size(MAX_MARKDOWN),
    )
    .map_err(failure)?;
    let pages = document.get_pages();
    if pages.len() > 10_000 {
        return Err(Error::BadRequest("PDF has too many pages".into()));
    }
    let mut text = String::new();
    for page in pages.keys() {
        let fragment = document
            .extract_text_with_limit(&[*page], MAX_MARKDOWN)
            .map_err(failure)?;
        if text.len().saturating_add(fragment.len()) > MAX_MARKDOWN {
            return Err(Error::BadRequest(
                "PDF conversion exceeds size limit".into(),
            ));
        }
        text.push_str(&fragment);
    }
    Ok(text)
}

fn spreadsheet(data: &[u8]) -> Result<String> {
    use calamine::Reader;
    use std::fmt::Write;
    let mut workbook = calamine::open_workbook_auto_from_rs(std::io::Cursor::new(data))
        .map_err(|err| Error::BadRequest(format!("Spreadsheet parse failed: {err}")))?;
    let mut markdown = String::new();
    for name in workbook.sheet_names() {
        let sheet = workbook
            .worksheet_range(&name)
            .map_err(|err| Error::BadRequest(format!("Spreadsheet parse failed: {err}")))?;
        writeln!(&mut markdown, "## {name}").map_err(anyhow::Error::from)?;
        for (idx, row) in sheet.rows().enumerate() {
            for cell in row {
                write!(
                    &mut markdown,
                    "| {} ",
                    cell.to_string().replace('|', "\\|").replace('\n', " ")
                )
                .map_err(anyhow::Error::from)?;
            }
            markdown.push_str("|\n");
            if idx == 0 {
                for _ in row {
                    markdown.push_str("| --- ");
                }
                markdown.push_str("|\n");
            }
            if markdown.len() > MAX_MARKDOWN {
                return Err(Error::BadRequest(
                    "Spreadsheet conversion exceeds maximum output size".into(),
                ));
            }
        }
        markdown.push('\n');
    }
    Ok(markdown)
}

fn client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(120))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|_| Error::Upstream("Could not initialize file parser HTTP client".into()))
}
fn upstream(_: reqwest::Error) -> Error {
    Error::Upstream("File parser HTTP request failed".into())
}
async fn json_response(mut response: reqwest::Response) -> Result<Value> {
    if !response.status().is_success() {
        return Err(Error::Upstream(format!(
            "File parser returned HTTP {}",
            response.status()
        )));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(upstream)? {
        if body.len().saturating_add(chunk.len()) > MAX_REMOTE_RESPONSE {
            return Err(Error::Upstream(
                "File parser response exceeds size limit".into(),
            ));
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body)
        .map_err(|_| Error::Upstream("Invalid file parser JSON response".into()))
}
fn text_field<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| Error::Upstream(format!("Missing parser response field '{key}'")))
}
async fn iris(
    client: &reqwest::Client,
    config: &HindsightConfig,
    data: Bytes,
    filename: &str,
    mime: &str,
) -> Result<String> {
    const BASE: &str = "https://api.vectorize.io/v1";
    let token = super::config_value(
        config.file_parser_iris_token.as_deref(),
        "FILE_PARSER_IRIS_TOKEN",
    )?;
    let org = super::config_value(
        config.file_parser_iris_org_id.as_deref(),
        "FILE_PARSER_IRIS_ORG_ID",
    )?;
    let root = format!("{BASE}/org/{}", super::key_segment(org));
    let upload = json_response(
        client
            .post(format!("{root}/files"))
            .bearer_auth(token)
            .json(&json!({"name":filename,"contentType":mime}))
            .send()
            .await
            .map_err(upstream)?,
    )
    .await?;
    let file_id = text_field(&upload, "fileId")?;
    let url = url::Url::parse(text_field(&upload, "uploadUrl")?)
        .map_err(|_| Error::Upstream("Invalid presigned parser upload URL".into()))?;
    if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
        return Err(Error::Upstream("Unsafe presigned parser upload URL".into()));
    }
    let uploaded = client
        .put(url)
        .header("content-type", mime)
        .body(data)
        .send()
        .await
        .map_err(upstream)?;
    if !uploaded.status().is_success() {
        return Err(Error::Upstream("Parser upload failed".into()));
    }
    let created = json_response(
        client
            .post(format!("{root}/extraction"))
            .bearer_auth(token)
            .json(&json!({"fileId":file_id}))
            .send()
            .await
            .map_err(upstream)?,
    )
    .await?;
    let extraction = super::key_segment(text_field(&created, "extractionId")?);
    loop {
        let status = json_response(
            client
                .get(format!("{root}/extraction/{extraction}"))
                .bearer_auth(token)
                .send()
                .await
                .map_err(upstream)?,
        )
        .await?;
        if status["ready"] == true {
            if status["data"]["success"] != true {
                return Err(Error::Upstream("Iris extraction failed".into()));
            }
            return text_field(&status["data"], "text").map(str::to_owned);
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}
async fn llama_parse(
    client: &reqwest::Client,
    config: &HindsightConfig,
    data: Bytes,
    filename: &str,
    mime: &str,
) -> Result<String> {
    const BASE: &str = "https://api.cloud.llamaindex.ai/api/v2/parse";
    let token = super::config_value(
        config.file_parser_llama_parse_api_key.as_deref(),
        "FILE_PARSER_LLAMA_PARSE_API_KEY",
    )?;
    let length = u64::try_from(data.len()).map_err(anyhow::Error::from)?;
    let part = reqwest::multipart::Part::stream_with_length(data, length)
        .file_name(filename.to_owned())
        .mime_str(mime)
        .map_err(upstream)?;
    let form = reqwest::multipart::Form::new().part("file", part).text(
        "configuration",
        r#"{"tier":"cost_effective","version":"latest"}"#,
    );
    let job = json_response(
        client
            .post(format!("{BASE}/upload"))
            .bearer_auth(token)
            .multipart(form)
            .send()
            .await
            .map_err(upstream)?,
    )
    .await?;
    let id = super::key_segment(text_field(&job, "id")?);
    loop {
        let status = json_response(
            client
                .get(format!("{BASE}/{id}"))
                .bearer_auth(token)
                .send()
                .await
                .map_err(upstream)?,
        )
        .await?;
        match status["job"]["status"].as_str() {
            Some("COMPLETED") => break,
            Some("FAILED" | "CANCELLED") => {
                return Err(Error::Upstream("LlamaParse extraction failed".into()));
            }
            _ => {}
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    let result = json_response(
        client
            .get(format!("{BASE}/{id}?expand=markdown_full"))
            .bearer_auth(token)
            .send()
            .await
            .map_err(upstream)?,
    )
    .await?;
    text_field(&result, "markdown_full").map(str::to_owned)
}

#[cfg(test)]
pub(crate) fn pdf_fixture() -> Vec<u8> {
    pdf_fixture_pages(1)
}

#[cfg(test)]
pub(crate) fn pdf_fixture_pages(pages: usize) -> Vec<u8> {
    use std::fmt::Write;
    let stream = "BT /F1 12 Tf 72 700 Td (Hello PDF) Tj ET";
    let kids = (5..pages + 5)
        .map(|id| format!("{id} 0 R"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
        format!(
            "<< /Length {} >>\nstream\n{stream}\nendstream",
            stream.len()
        ),
    ];
    objects.extend((0..pages).map(|_|"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>".to_owned()));
    let mut pdf = "%PDF-1.4\n".to_owned();
    let mut offsets = Vec::new();
    let size = objects.len() + 1;
    for (idx, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        writeln!(pdf, "{} 0 obj\n{object}\nendobj", idx + 1).unwrap();
    }
    let start = pdf.len();
    writeln!(pdf, "xref\n0 {size}\n0000000000 65535 f ").unwrap();
    for offset in offsets {
        writeln!(pdf, "{offset:010} 00000 n ").unwrap();
    }
    write!(
        pdf,
        "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    )
    .unwrap();
    pdf.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_native_files() {
        let html = local_document(b"<h1>Article title</h1><p>The body.</p>", "text/html").unwrap();
        // These normalized golden values are from Python MarkItDown 0.1.5b1
        // (the version in hindsight/uv.lock), using the same generated fixtures.
        let normalize = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(normalize(&html), "# Article title The body.");
        assert_eq!(
            local_document(b"Plain text", "text/plain").unwrap(),
            "Plain text"
        );
        let pdf = local_document(&pdf_fixture(), "application/pdf").unwrap();
        assert_eq!(normalize(&pdf), "Hello PDF");
        assert!(
            local_document(
                b"not a zip",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )
            .is_err()
        );
        assert!(local_document(b"not text", "audio/wav").is_err());
        let docx = docx_fixture();
        let word = local_document(
            &docx,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        .unwrap();
        assert_eq!(normalize(&word), "Hello DOCX");
    }

    fn docx_fixture() -> Vec<u8> {
        zip_fixture(&[
            (
                "[Content_Types].xml",
                r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#,
            ),
            (
                "_rels/.rels",
                r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#,
            ),
            (
                "word/document.xml",
                r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello DOCX</w:t></w:r></w:p></w:body></w:document>"#,
            ),
        ])
    }

    fn zip_fixture(parts: &[(&str, &str)]) -> Vec<u8> {
        use std::io::Write;
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (name, xml) in parts {
            zip.start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(xml.as_bytes()).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    #[test]
    fn office_slides_and_spreadsheets() {
        let pptx = zip_fixture(&[
            (
                "ppt/presentation.xml",
                r#"<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst><p:sldId id="258" r:id="r2"/><p:sldId id="257" r:id="r1"/></p:sldIdLst></p:presentation>"#,
            ),
            (
                "ppt/_rels/presentation.xml.rels",
                r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Target="slides/slide1.xml"/><Relationship Id="r2" Target="slides/slide2.xml"/></Relationships>"#,
            ),
            (
                "ppt/slides/slide1.xml",
                r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>Second page</a:t></a:r></a:p></p:sld>"#,
            ),
            (
                "ppt/slides/slide2.xml",
                r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>First page</a:t></a:r></a:p></p:sld>"#,
            ),
        ]);
        let text = local_document(
            &pptx,
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
        .unwrap();
        assert!(text.contains("## Slide 1\n\nFirst page"), "{text}");
        assert!(text.contains("## Slide 2\n\nSecond page"), "{text}");

        let xlsx = zip_fixture(&[
            (
                "[Content_Types].xml",
                r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/></Types>"#,
            ),
            (
                "_rels/.rels",
                r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#,
            ),
            (
                "xl/workbook.xml",
                r#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Numbers" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
            ),
            (
                "xl/_rels/workbook.xml.rels",
                r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#,
            ),
            (
                "xl/worksheets/sheet1.xml",
                r#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Name</t></is></c><c r="B1" t="inlineStr"><is><t>Score</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>Ada</t></is></c><c r="B2"><v>42</v></c></row></sheetData></worksheet>"#,
            ),
        ]);
        let text = local_document(
            &xlsx,
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        .unwrap();
        assert!(text.contains("## Numbers"), "{text}");
        assert!(text.contains("| Name | Score |"), "{text}");
        assert!(text.contains("| Ada | 42 |"), "{text}");
    }

    #[test]
    fn parser_chain_allowlist() {
        let mut config = HindsightConfig::default();
        assert!(validate_chain(&config, &["markitdown".into(), "iris".into()]).is_ok());
        assert!(validate_chain(&config, &[]).is_err());
        config.file_parser_allowlist = Some(vec!["markitdown".into()]);
        assert!(validate_chain(&config, &["iris".into()]).is_err());
        assert!(validate_chain(&config, &["unknown".into()]).is_err());
    }
}
