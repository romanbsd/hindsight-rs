//! Version-one ZIP wire format. Bounded streamed output with PKZIP data descriptors (D-106).
use bytes::Bytes;
use hs_core::{Error, Result, time::isoformat_utc};
use hs_store::transfer::{
    ArchiveType, ExportSelection, MAX_TRANSFER_BYTES, MAX_TRANSFER_ROWS, RestoreSection,
    TransferDocument, TransferManifest, TransferObservation, TransferRows,
};
use jiff::Timestamp;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Cursor, Read, Seek, Write},
};
use tokio_util::sync::CancellationToken;
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

const MANIFEST: &str = "manifest.json";
const DOCUMENT_PREFIX: &str = "documents/";
const OBSERVATIONS: &str = "observations.json";

pub(super) struct Archive {
    pub(super) manifest: TransferManifest,
    pub(super) rows: TransferRows,
    pub(super) blobs: BTreeMap<String, Bytes>,
}

fn archive_error(error: impl std::fmt::Display) -> Error {
    Error::BadRequest(format!("Invalid transfer archive: {error}"))
}
fn write_error(error: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::Other(anyhow::Error::new(error))
}
fn section_count(rows: &TransferRows, name: &str) -> usize {
    rows.sections.get(name).map_or(0, Vec::len)
}

pub(super) fn manifest(
    bank: &str,
    selection: &ExportSelection,
    rows: &TransferRows,
) -> TransferManifest {
    let scope = selection.scope;
    let page_models: BTreeSet<_> = rows
        .sections
        .get("knowledge_pages")
        .into_iter()
        .flatten()
        .filter_map(|page| page["mental_model_id"].as_str())
        .collect();
    let models = rows
        .sections
        .get("mental_models")
        .into_iter()
        .flatten()
        .filter(|model| {
            !model["id"]
                .as_str()
                .is_some_and(|id| page_models.contains(id))
        })
        .count();
    TransferManifest {
        schema_version: 1,
        source_bank_id: bank.into(),
        exported_at: Some(isoformat_utc(Timestamp::now())),
        archive_type: if scope.is_some() {
            ArchiveType::Bank
        } else {
            ArchiveType::Documents
        },
        document_count: rows.documents.len(),
        fact_count: rows.documents.iter().map(|doc| doc.facts.len()).sum(),
        observation_count: rows.observations.len(),
        mental_model_count: models,
        knowledge_page_count: section_count(rows, "knowledge_pages"),
        directive_count: section_count(rows, "directives"),
        webhook_count: section_count(rows, "webhooks"),
        includes_history: scope.is_some_and(|scope| scope.history),
        scope,
        attachment_count: section_count(rows, "attachments"),
        operation_count: section_count(rows, "data/async_operations"),
        invalidated_memory_count: section_count(rows, "data/invalidated_memory_units"),
        bank_rows_json_encoding: Some("decoded".into()),
    }
}
struct EntryBudget<'a, W> {
    writer: &'a mut W,
    remaining: &'a mut usize,
}
impl<W: Write> Write for EntryBudget<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > *self.remaining {
            *self.remaining = 0;
            return Err(io::Error::other("Transfer exceeds expanded archive limit"));
        }
        let written = self.writer.write(bytes)?;
        *self.remaining -= written;
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}
fn entry<W: Write + Seek, T: Serialize>(
    zip: &mut ZipWriter<W>,
    name: &str,
    value: &T,
    remaining: &mut usize,
) -> Result<()> {
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    zip.start_file(name, options).map_err(write_error)?;
    serde_json::to_writer(
        EntryBudget {
            writer: zip,
            remaining,
        },
        value,
    )
    .map_err(|error| {
        if *remaining == 0 {
            Error::BadRequest("Transfer exceeds 128 MiB expanded archive size".into())
        } else {
            write_error(error)
        }
    })
}

struct OutputBudget<W> {
    writer: W,
    size: usize,
    exceeded: bool,
}
impl<W: Write> Write for OutputBudget<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_TRANSFER_BYTES - self.size {
            self.exceeded = true;
            return Err(io::Error::other(
                "Transfer exceeds compressed archive limit",
            ));
        }
        let written = self.writer.write(bytes)?;
        self.size += written;
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}
fn write_archive<W: Write>(archive: &Archive, cancel: &CancellationToken, writer: W) -> Result<()> {
    let mut zip = ZipWriter::new_stream(writer);
    let mut remaining = MAX_TRANSFER_BYTES;
    for (position, document) in archive.rows.documents.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        entry(
            &mut zip,
            &format!("documents/{position:06}.json"),
            document,
            &mut remaining,
        )?;
    }
    if !archive.rows.observations.is_empty() {
        entry(
            &mut zip,
            OBSERVATIONS,
            &archive.rows.observations,
            &mut remaining,
        )?;
    }
    for (name, rows) in &archive.rows.sections {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        entry(&mut zip, &format!("{name}.json"), rows, &mut remaining)?;
    }
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for (name, bytes) in &archive.blobs {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        remaining = remaining.checked_sub(bytes.len()).ok_or_else(|| {
            Error::BadRequest("Transfer exceeds 128 MiB expanded archive size".into())
        })?;
        zip.start_file(name, options).map_err(write_error)?;
        zip.write_all(bytes).map_err(write_error)?;
    }
    entry(&mut zip, MANIFEST, &archive.manifest, &mut remaining)?;
    zip.finish().map_err(write_error)?;
    Ok(())
}
fn compress<W: Write>(
    archive: &Archive,
    cancel: &CancellationToken,
    writer: W,
) -> Result<(W, usize)> {
    let mut output = OutputBudget {
        writer,
        size: 0,
        exceeded: false,
    };
    let result = write_archive(archive, cancel, &mut output);
    if output.exceeded {
        return Err(Error::BadRequest("Transfer ZIP exceeds 128 MiB".into()));
    }
    result?;
    Ok((output.writer, output.size))
}
pub(super) fn encoded_len(archive: &Archive, cancel: &CancellationToken) -> Result<usize> {
    compress(archive, cancel, io::sink()).map(|(_, size)| size)
}
pub(super) fn encode(archive: &Archive, cancel: &CancellationToken) -> Result<Vec<u8>> {
    compress(archive, cancel, Vec::new()).map(|(bytes, _)| bytes)
}

fn read_json<R: Read + Seek, T: DeserializeOwned>(
    zip: &mut ZipArchive<R>,
    name: &str,
) -> Result<T> {
    let file = zip.by_name(name).map_err(archive_error)?;
    serde_json::from_reader(io::BufReader::new(file)).map_err(archive_error)
}

fn is_document(name: &str) -> bool {
    name.strip_prefix(DOCUMENT_PREFIX)
        .and_then(|name| name.strip_suffix(".json"))
        .is_some_and(|ordinal| !ordinal.is_empty() && ordinal.bytes().all(|b| b.is_ascii_digit()))
}
fn known(name: &str) -> bool {
    name == MANIFEST
        || name == OBSERVATIONS
        || is_document(name)
        || name.starts_with("blobs/")
        || name
            .strip_suffix(".json")
            .is_some_and(|name| RestoreSection::from_path(name).is_some())
}
pub(super) fn decode(bytes: &[u8], cancel: &CancellationToken) -> Result<Archive> {
    if bytes.len() > MAX_TRANSFER_BYTES {
        return Err(Error::BadRequest("Transfer ZIP exceeds 128 MiB".into()));
    }
    let mut zip = ZipArchive::new(Cursor::new(bytes)).map_err(archive_error)?;
    if zip.len() > MAX_TRANSFER_ROWS {
        return Err(archive_error("too many ZIP entries"));
    }
    let mut names = BTreeSet::new();
    let mut size = 0u64;
    for index in 0..zip.len() {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let file = zip.by_index(index).map_err(archive_error)?;
        if file.is_dir() {
            continue;
        }
        let name = file.name().map_err(archive_error)?;
        if !known(name.as_ref())
            || file.enclosed_name().is_none()
            || !names.insert(name.into_owned())
        {
            return Err(archive_error("unknown, duplicate or unsafe ZIP entry"));
        }
        size = size
            .checked_add(file.size())
            .ok_or_else(|| archive_error("archive is too large"))?;
        if size > u64::try_from(MAX_TRANSFER_BYTES).map_err(anyhow::Error::from)? {
            return Err(archive_error("archive expands beyond 128 MiB"));
        }
    }
    let manifest: TransferManifest = read_json(&mut zip, MANIFEST)?;
    if manifest.schema_version != 1 {
        return Err(archive_error("unsupported schema version"));
    }
    if manifest.source_bank_id.is_empty() {
        return Err(archive_error("source bank is missing"));
    }
    let mut rows = TransferRows::default();
    let mut blobs = BTreeMap::new();
    for name in names {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if is_document(&name) {
            let document: TransferDocument = read_json(&mut zip, &name)?;
            rows.documents.push(document);
        } else if name == OBSERVATIONS {
            rows.observations = read_json::<_, Vec<TransferObservation>>(&mut zip, &name)?;
        } else if name.starts_with("blobs/") {
            let mut bytes = Vec::new();
            zip.by_name(&name)
                .map_err(archive_error)?
                .read_to_end(&mut bytes)
                .map_err(archive_error)?;
            blobs.insert(name, bytes.into());
        } else if name != MANIFEST {
            let rows_for_section: Vec<Value> = read_json(&mut zip, &name)?;
            if let Some(section) = name.strip_suffix(".json") {
                rows.sections.insert(section.into(), rows_for_section);
            }
        }
    }
    validate_rows(&rows, &blobs)?;
    Ok(Archive {
        manifest,
        rows,
        blobs,
    })
}
pub(super) fn validate_rows(rows: &TransferRows, blobs: &BTreeMap<String, Bytes>) -> Result<()> {
    let mut ids = BTreeSet::new();
    let mut source_ids = BTreeSet::new();
    let mut count = rows.observations.len();
    for doc in &rows.documents {
        if doc.id.is_empty() || doc.id.contains('\0') || !ids.insert(doc.id.as_str()) {
            return Err(archive_error("invalid or duplicate document id"));
        }
        count = count
            .saturating_add(doc.facts.len())
            .saturating_add(doc.chunks.len())
            .saturating_add(1);
        let mut chunks = BTreeSet::new();
        for chunk in &doc.chunks {
            if chunk.chunk_index < 0
                || !chunks.insert(chunk.chunk_index)
                || chunk.chunk_text.contains('\0')
            {
                return Err(archive_error("invalid or duplicate chunk"));
            }
        }
        for fact in &doc.facts {
            count = count.saturating_add(fact.causal_relations.len());
            if fact.text.contains('\0')
                || fact.fact_type == hs_core::types::FactType::Observation
                || fact.source_id.is_some_and(|id| !source_ids.insert(id))
                || fact
                    .causal_relations
                    .iter()
                    .any(|relation| relation.target_fact_index >= doc.facts.len())
            {
                return Err(archive_error("invalid fact or causal reference"));
            }
        }
    }
    for observation in &rows.observations {
        if observation.text.contains('\0')
            || observation
                .source_id
                .is_some_and(|id| !source_ids.insert(id))
            || observation.proof_count < 1
        {
            return Err(archive_error("invalid observation"));
        }
    }
    for values in rows.sections.values() {
        if values.iter().any(|value| !value.is_object()) {
            return Err(archive_error("transfer section entries must be objects"));
        }
        count = count.saturating_add(values.len());
    }
    if count > MAX_TRANSFER_ROWS {
        return Err(archive_error("too many rows"));
    }
    let mut used_entries = BTreeSet::new();
    let mut references = BTreeSet::new();
    for attachment in rows.sections.get("attachments").into_iter().flatten() {
        let entry = attachment["entry"]
            .as_str()
            .ok_or_else(|| archive_error("attachment lacks its ZIP entry"))?;
        let bytes = blobs
            .get(entry)
            .ok_or_else(|| archive_error("attachment ZIP entry is missing"))?;
        let doc = attachment["document_id"]
            .as_str()
            .ok_or_else(|| archive_error("attachment lacks its document id"))?;
        let hash = attachment["attachment_hash"]
            .as_str()
            .ok_or_else(|| archive_error("attachment lacks its hash"))?;
        if attachment["byte_size"].as_u64() != u64::try_from(bytes.len()).ok()
            || hash != format!("{:x}", Sha256::digest(bytes))
            || attachment["short_id"]
                .as_str()
                .is_none_or(|id| id.len() != 12)
            || attachment["media_type"].as_str().is_none_or(str::is_empty)
            || !ids.contains(doc)
            || !used_entries.insert(entry)
            || !references.insert((doc, hash))
        {
            return Err(archive_error(
                "attachment bytes, document or metadata mismatch",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_archive_roundtrips_and_rejects_invalid_input() {
        let cancel = CancellationToken::new();
        let fixture = include_bytes!("../../../hs-api/tests/fixtures/transfer_v1_python.zip");
        let archive = decode(fixture, &cancel).unwrap();
        assert_eq!(archive.manifest.source_bank_id, "python-source");
        assert_eq!(archive.rows.documents[0].facts.len(), 2);
        assert_eq!(archive.rows.observations[0].sources.len(), 2);
        let bytes = encode(&archive, &cancel).unwrap();
        let decoded = decode(&bytes, &cancel).unwrap();
        assert_eq!(decoded.rows.documents[0].id, "from_python");
        assert_eq!(decoded.rows.observations[0].proof_count, 2);
        assert!(matches!(
            decode(b"not zip", &cancel),
            Err(Error::BadRequest(_))
        ));
        cancel.cancel();
        assert!(matches!(decode(&bytes, &cancel), Err(Error::Cancelled)));
    }

    #[test]
    #[ignore = "requires Python 3 with Pydantic and the pinned reference checkout"]
    fn python_reference_reads_rust_streaming_zip() {
        let cancel = CancellationToken::new();
        let fixture = include_bytes!("../../../hs-api/tests/fixtures/transfer_v1_python.zip");
        let archive = decode(fixture, &cancel).unwrap();
        let output = encode(&archive, &cancel).unwrap();
        let path = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(path.path(), output).unwrap();
        let reference = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../hindsight/hindsight-api-slim/hindsight_api/engine");
        // Load only the reference schema and its date module, without starting the
        // Python server or importing unrelated optional ML backends.
        let python = r"
import importlib
import sys
import types
from pathlib import Path
from zipfile import ZipFile
from json import loads
engine = Path(sys.argv[1])
for name, directory in [('reference_engine', engine), ('reference_engine.transfer', engine / 'transfer')]:
    package = types.ModuleType(name)
    package.__path__ = [str(directory)]
    sys.modules[name] = package
schema = importlib.import_module('reference_engine.transfer.schema')
with ZipFile(sys.argv[2]) as archive:
    assert archive.testzip() is None
    manifest = schema.TransferManifest.model_validate_json(archive.read('manifest.json'))
    document = schema.TransferDocument.model_validate_json(archive.read('documents/000000.json'))
    observation = schema.TransferObservation.model_validate(loads(archive.read('observations.json'))[0])
    assert manifest.schema_version == schema.SCHEMA_VERSION
    assert document.id == 'from_python'
    assert len(document.facts) == 2
    assert len(observation.sources) == 2
";
        let status = std::process::Command::new("python3")
            .arg("-c")
            .arg(python)
            .arg(reference)
            .arg(path.path())
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    #[ignore = "requires the pinned Python reference environment and local PostgreSQL 18"]
    fn python_reference_replays_rust_streaming_zip() {
        let python = std::env::var_os("HINDSIGHT_TRANSFER_REFERENCE_PYTHON")
            .expect("Python interpreter with the pinned hindsight-api-slim installed");
        let cancel = CancellationToken::new();
        let fixture = include_bytes!("../../../hs-api/tests/fixtures/transfer_v1_python.zip");
        let archive = decode(fixture, &cancel).unwrap();
        let output = encode(&archive, &cancel).unwrap();
        let path = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(path.path(), output).unwrap();
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/transfer-interop.py");
        let status = std::process::Command::new(python)
            .arg(script)
            .arg(path.path())
            .status()
            .unwrap();
        assert!(status.success());
    }

    fn median(mut samples: Vec<std::time::Duration>) -> f64 {
        samples.sort_unstable();
        samples[samples.len() / 2].as_secs_f64() * 1000.
    }

    #[test]
    #[ignore = "release paired ZIP transfer output benchmark"]
    fn benchmark_transfer_zip_output() {
        use std::io::SeekFrom;
        use std::time::Instant;
        let cancel = CancellationToken::new();
        let fixture = include_bytes!("../../../hs-api/tests/fixtures/transfer_v1_python.zip");
        let mut archive = decode(fixture, &cancel).unwrap();
        let sample = archive.rows.documents[0].clone();
        archive.rows.documents = (0..1_000)
            .map(|i| {
                let mut doc = sample.clone();
                doc.id = format!("doc-{i}");
                for fact in &mut doc.facts {
                    fact.source_id = None;
                }
                doc
            })
            .collect();
        archive.blobs.insert(
            "blobs/000000.bin".into(),
            (0..8 * 1024 * 1024)
                .map(|i| {
                    let n = u32::try_from(i).unwrap().wrapping_mul(2_654_435_761);
                    n.rotate_left(n & 15).to_le_bytes()[2]
                })
                .collect(),
        );
        let baseline_bytes = {
            let mut file = tempfile::tempfile().unwrap();
            write_archive(&archive, &cancel, &mut file).unwrap();
            file.seek(SeekFrom::Start(0)).unwrap();
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes).unwrap();
            bytes
        };
        let mut tempfile_times = Vec::new();
        let mut buffer_times = Vec::new();
        let mut count_times = Vec::new();
        let mut tempfile_count_times = Vec::new();
        for i in 0..7 {
            let start = Instant::now();
            let mut file = tempfile::tempfile().unwrap();
            write_archive(&archive, &cancel, &mut file).unwrap();
            file.seek(SeekFrom::Start(0)).unwrap();
            let mut bytes = Vec::with_capacity(baseline_bytes.len());
            file.read_to_end(&mut bytes).unwrap();
            let old = start.elapsed();
            assert_eq!(bytes, baseline_bytes);
            let start = Instant::now();
            let bytes = encode(&archive, &cancel).unwrap();
            let new = start.elapsed();
            assert_eq!(bytes, baseline_bytes);
            let start = Instant::now();
            let mut file = tempfile::tempfile().unwrap();
            write_archive(&archive, &cancel, &mut file).unwrap();
            let old_size = usize::try_from(file.seek(SeekFrom::End(0)).unwrap()).unwrap();
            let tempfile_count = start.elapsed();
            assert_eq!(old_size, baseline_bytes.len());
            let start = Instant::now();
            let size = encoded_len(&archive, &cancel).unwrap();
            let count = start.elapsed();
            assert_eq!(size, baseline_bytes.len());
            if i > 0 {
                tempfile_times.push(old);
                buffer_times.push(new);
                tempfile_count_times.push(tempfile_count);
                count_times.push(count);
            }
        }
        println!(
            "TRANSFER #17 ZIP {} compressed bytes: median ms export tempfile {:.3}, bounded buffer {:.3}; clone tempfile {:.3}, counting sink {:.3}",
            baseline_bytes.len(),
            median(tempfile_times),
            median(buffer_times),
            median(tempfile_count_times),
            median(count_times)
        );
    }

    #[test]
    fn output_budget_rejects_oversize_compressed_data() {
        let mut output = OutputBudget {
            writer: Vec::new(),
            size: MAX_TRANSFER_BYTES - 2,
            exceeded: false,
        };
        assert!(output.write_all(b"12").is_ok());
        assert!(output.write_all(b"3").is_err());
        assert_eq!(output.writer, b"12");
        assert_eq!(output.size, MAX_TRANSFER_BYTES);
        assert!(output.exceeded);
    }

    #[test]
    fn entry_budget_rejects_oversize_uncompressed_data() {
        let mut remaining = 4;
        let mut bytes = Vec::new();
        let mut writer = EntryBudget {
            writer: &mut bytes,
            remaining: &mut remaining,
        };
        assert!(writer.write_all(b"12").is_ok());
        assert!(writer.write_all(b"345").is_err());
        assert_eq!(bytes, b"12");
        assert_eq!(remaining, 0);
    }
}

#[cfg(test)]
#[test]
#[ignore = "paired release ZIP JSON decoding benchmark"]
fn benchmark_pass3_buffered_zip_json() {
    use std::time::Instant;
    let expected: Vec<_> = (0..4000).map(|i| serde_json::json!({"id":i,"text":"text with escaped \" characters ".repeat(32),"tags":["a","b"]})).collect();
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    writer
        .start_file(
            "rows.json",
            SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
        )
        .unwrap();
    serde_json::to_writer(&mut writer, &expected).unwrap();
    let bytes = writer.finish().unwrap().into_inner();
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..9 {
        for variant in [round % 2, 1 - round % 2] {
            let mut zip = ZipArchive::new(Cursor::new(&bytes)).unwrap();
            let start = Instant::now();
            let actual: Vec<Value> = if variant == 0 {
                serde_json::from_reader(zip.by_name("rows.json").unwrap()).unwrap()
            } else {
                read_json(&mut zip, "rows.json").unwrap()
            };
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(actual, expected);
            if round > 0 {
                times[variant].push(elapsed);
            }
        }
    }
    for time in &mut times {
        time.sort_by(f64::total_cmp);
    }
    println!(
        "PASS3 buffered ZIP JSON 4k rows {:.3} -> {:.3} ms",
        times[0][4], times[1][4]
    );
}
