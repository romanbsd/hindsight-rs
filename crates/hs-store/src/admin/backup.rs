//! Python v2 binary COPY archive compatibility, including native persistent tables (D-111).
use super::catalog_tables;
use crate::{PgStore, Schema, db, quote_ident};
use futures_util::StreamExt;
use hs_core::{Error, Result};
use serde::{Deserialize, Serialize};
use sqlx::PgConnection;
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{self, Read, Write},
    path::Path,
};
use tokio::sync::mpsc;
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

const MANIFEST_LIMIT: u64 = 4 * 1024 * 1024;
const COPY_SIGNATURE: &[u8] = b"PGCOPY\n\xff\r\n\0";
const CHUNK: usize = 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize, sqlx::FromRow)]
pub struct BackupColumn {
    pub name: String,
    pub type_name: String,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BackupTable {
    pub rows: u64,
    pub size_bytes: u64,
    pub columns: Vec<BackupColumn>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BackupManifest {
    pub version: String,
    pub created_at: jiff::Timestamp,
    pub schema: String,
    pub tables: BTreeMap<String, BackupTable>,
}
struct RestorePlan {
    source_fields: usize,
    kept: Vec<bool>,
    columns: Vec<String>,
}

enum Message {
    Table(String),
    Chunk(bytes::Bytes),
    Finish(BackupManifest),
}

fn invalid(message: impl Into<String>) -> Error {
    Error::BadRequest(message.into())
}
fn io_error(error: impl std::error::Error + Send + Sync + 'static) -> Error {
    anyhow::Error::new(error).into()
}
fn zip_options() -> SimpleFileOptions {
    SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .large_file(true)
}
fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

async fn table_columns(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    tables: &[String],
) -> Result<BTreeMap<String, Vec<BackupColumn>>> {
    let rows: Vec<(String, String, String)> = sqlx::query_as("SELECT c.relname,a.attname,pg_catalog.format_type(a.atttypid,a.atttypmod) FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relname=ANY($2::text[]) AND a.attnum>0 AND NOT a.attisdropped AND a.attgenerated='' ORDER BY c.relname,a.attnum")
        .bind(s.as_str()).bind(tables).fetch_all(conn).await.map_err(db)?;
    let mut columns: BTreeMap<String, Vec<BackupColumn>> = BTreeMap::new();
    for (table, name, type_name) in rows {
        columns
            .entry(table)
            .or_default()
            .push(BackupColumn { name, type_name });
    }
    Ok(columns)
}
fn column_sql<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    names
        .into_iter()
        .map(quote_ident)
        .collect::<Vec<_>>()
        .join(",")
}

fn archive_writer(
    path: &Path,
    mut input: mpsc::Receiver<Message>,
) -> Result<tempfile::NamedTempFile> {
    let mut temp = tempfile::NamedTempFile::new_in(parent(path)).map_err(io_error)?;
    {
        let mut zip = ZipWriter::new(temp.as_file_mut());
        loop {
            match input.blocking_recv() {
                Some(Message::Table(table)) => zip
                    .start_file(format!("{table}.bin"), zip_options())
                    .map_err(io_error)?,
                Some(Message::Chunk(bytes)) => zip.write_all(&bytes).map_err(io_error)?,
                Some(Message::Finish(manifest)) => {
                    zip.start_file("manifest.json", zip_options())
                        .map_err(io_error)?;
                    serde_json::to_writer_pretty(&mut zip, &manifest).map_err(io_error)?;
                    zip.finish().map_err(io_error)?;
                    break;
                }
                None => return Err(Error::Cancelled),
            }
        }
    }
    temp.as_file().sync_all().map_err(io_error)?;
    Ok(temp)
}
async fn send(sender: &mpsc::Sender<Message>, value: Message) -> Result<()> {
    sender
        .send(value)
        .await
        .map_err(|_| Error::Upstream("Backup archive writer stopped".into()))
}

impl PgStore {
    /// Stream every persistent table into a Python-compatible backup archive.
    /// # Errors
    /// Propagates PostgreSQL, archive and filesystem errors; incomplete output never replaces the destination.
    pub async fn backup_schema(&self, s: &Schema<'_>, output: &Path) -> Result<BackupManifest> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let (sender, receiver) = mpsc::channel(2);
        let path = output.to_owned();
        let writer = tokio::task::spawn_blocking(move || archive_writer(&path, receiver));
        let scan = async {
            let tables = catalog_tables(&mut tx, s).await?;
            if tables.is_empty() {
                return Err(invalid("Source schema has no persistent data tables"));
            }
            let mut manifest = BackupManifest {
                version: "2".into(),
                created_at: jiff::Timestamp::now(),
                schema: s.as_str().into(),
                tables: BTreeMap::new(),
            };
            let mut columns = table_columns(&mut tx, s, &tables).await?;
            for table in tables {
                let cols = columns.remove(&table).unwrap_or_default();
                let relation = s.qualify(&table);
                let names = column_sql(cols.iter().map(|c| c.name.as_str()));
                send(&sender, Message::Table(table.clone())).await?;
                let mut size = 0_u64;
                {
                    let copy = format!("COPY {relation}({names}) TO STDOUT (FORMAT BINARY)");
                    let mut stream = tx.copy_out_raw(&copy).await.map_err(db)?;
                    while let Some(part) = stream.next().await {
                        let bytes = part.map_err(db)?;
                        size = size
                            .checked_add(u64::try_from(bytes.len()).map_err(io_error)?)
                            .ok_or_else(|| invalid("Backup member too large"))?;
                        send(&sender, Message::Chunk(bytes)).await?;
                    }
                }
                let count: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                    "SELECT count(*) FROM {relation}"
                )))
                .fetch_one(&mut *tx)
                .await
                .map_err(db)?;
                manifest.tables.insert(
                    table,
                    BackupTable {
                        rows: u64::try_from(count).map_err(io_error)?,
                        size_bytes: size,
                        columns: cols,
                    },
                );
            }
            tx.commit().await.map_err(db)?;
            send(&sender, Message::Finish(manifest.clone())).await?;
            Ok::<_, Error>(manifest)
        }
        .await;
        drop(sender);
        let archive = writer.await.map_err(io_error)?;
        let manifest = scan?;
        let archive = archive?;
        archive.persist(output).map_err(io_error)?;
        Ok(manifest)
    }

    /// Restore a binary COPY archive in one transaction.
    /// # Errors
    /// Rejects incompatible or malformed archives and rolls back on a failed COPY or sequence repair.
    pub async fn restore_schema(&self, s: &Schema<'_>, input: &Path) -> Result<BackupManifest> {
        let path = input.to_owned();
        let manifest = tokio::task::spawn_blocking(move || read_manifest(&path))
            .await
            .map_err(io_error)??;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let tables = catalog_tables(&mut tx, s).await?;
        let plans = validate_plans(&mut tx, s, &manifest, &tables).await?;
        if tables.is_empty() {
            return Err(invalid("Target schema has no persistent data tables"));
        }
        let relations = tables
            .iter()
            .map(|t| s.qualify(t))
            .collect::<Vec<_>>()
            .join(",");
        // All owned persistent tables participate, so a foreign-key reference
        // from another schema refuses restoration instead of being erased.
        sqlx::query(sqlx::AssertSqlSafe(format!("TRUNCATE {relations}")))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let cache = s.qualify("bank_stats_cache");
        let present: bool = sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
            .bind(&cache)
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
        if present {
            sqlx::query(sqlx::AssertSqlSafe(format!("TRUNCATE {cache}")))
                .execute(&mut *tx)
                .await
                .map_err(db)?;
        }
        for table in &tables {
            let Some(plan) = plans.get(table) else {
                continue;
            };
            let entry = format!("{table}.bin");
            let input_path = input.to_owned();
            let kept = plan.kept.clone();
            let source_fields = plan.source_fields;
            let (sender, mut receiver) = mpsc::channel(2);
            let producer = tokio::task::spawn_blocking(move || {
                produce_member(&input_path, &entry, &kept, source_fields, sender)
            });
            let statement = format!(
                "COPY {}({}) FROM STDIN (FORMAT BINARY)",
                s.qualify(table),
                column_sql(plan.columns.iter().map(String::as_str))
            );
            let mut copy = tx.copy_in_raw(&statement).await.map_err(db)?;
            let mut send_error = None;
            while let Some(chunk) = receiver.recv().await {
                if let Err(error) = copy.send(chunk).await {
                    send_error = Some(db(error));
                    break;
                }
            }
            drop(receiver);
            let read = producer.await.map_err(io_error)?;
            if let Some(error) = send_error {
                let _ = copy.abort("Restore COPY failed").await;
                return Err(error);
            }
            if let Err(error) = read {
                let _ = copy.abort("Malformed backup COPY stream").await;
                return Err(error);
            }
            let rows = copy.finish().await.map_err(db)?;
            if rows != manifest.tables[table].rows {
                return Err(invalid(format!(
                    "{table}: manifest row count does not match COPY stream"
                )));
            }
        }
        sync_sequences(&mut tx, s, &tables).await?;
        tx.commit().await.map_err(db)?;
        Ok(manifest)
    }
}

fn read_manifest(path: &Path) -> Result<BackupManifest> {
    let f = File::open(path).map_err(io_error)?;
    let mut archive = ZipArchive::new(f).map_err(io_error)?;
    let mut names = HashSet::new();
    for name in archive.file_names() {
        if !names.insert(name.map_err(io_error)?.into_owned()) {
            return Err(invalid("Duplicate backup archive member"));
        }
    }
    let member = archive.by_name("manifest.json").map_err(io_error)?;
    if member.size() > MANIFEST_LIMIT {
        return Err(invalid("Backup manifest exceeds limit"));
    }
    let manifest: BackupManifest = serde_json::from_reader(member).map_err(io_error)?;
    if manifest.version != "2" {
        return Err(invalid(format!(
            "Unsupported backup version: {}",
            manifest.version
        )));
    }
    for (table, spec) in &manifest.tables {
        let member = archive.by_name(&format!("{table}.bin")).map_err(io_error)?;
        if member.size() != spec.size_bytes {
            return Err(invalid(format!(
                "{table}: backup member size does not match manifest"
            )));
        }
    }
    Ok(manifest)
}
async fn validate_plans(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    manifest: &BackupManifest,
    tables: &[String],
) -> Result<BTreeMap<String, RestorePlan>> {
    let mut out = BTreeMap::new();
    let mut columns = table_columns(conn, s, tables).await?;
    for table in tables {
        let Some(source) = manifest.tables.get(table) else {
            continue;
        };
        let target = columns
            .remove(table)
            .unwrap_or_default()
            .into_iter()
            .map(|c| (c.name, c.type_name))
            .collect::<BTreeMap<_, _>>();
        let mut seen = HashSet::new();
        let mut kept = Vec::with_capacity(source.columns.len());
        let mut names = Vec::new();
        for column in &source.columns {
            if !seen.insert(&column.name) {
                return Err(invalid(format!(
                    "{table}: duplicate backup column {}",
                    column.name
                )));
            }
            match target.get(&column.name) {
                Some(kind) if kind != &column.type_name => {
                    return Err(invalid(format!(
                        "{table}.{}: incompatible column types (backup {}, target {kind})",
                        column.name, column.type_name
                    )));
                }
                Some(_) => {
                    kept.push(true);
                    names.push(column.name.clone());
                }
                None => {
                    kept.push(false);
                    tracing::info!(table,column=%column.name,"Ignoring removed backup column");
                }
            }
        }
        if names.is_empty() {
            return Err(invalid(format!("{table}: no compatible backup columns")));
        }
        out.insert(
            table.clone(),
            RestorePlan {
                source_fields: source.columns.len(),
                kept,
                columns: names,
            },
        );
    }
    Ok(out)
}

struct ChunkWriter {
    sender: mpsc::Sender<Vec<u8>>,
    bytes: Vec<u8>,
}
impl Write for ChunkWriter {
    fn write(&mut self, mut input: &[u8]) -> io::Result<usize> {
        let len = input.len();
        while !input.is_empty() {
            let n = input.len().min(CHUNK - self.bytes.len());
            self.bytes.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.bytes.len() == CHUNK {
                self.flush()?;
            }
        }
        Ok(len)
    }
    fn flush(&mut self) -> io::Result<()> {
        if !self.bytes.is_empty() {
            let bytes = std::mem::replace(&mut self.bytes, Vec::with_capacity(CHUNK));
            self.sender
                .blocking_send(bytes)
                .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "COPY receiver closed"))?;
        }
        Ok(())
    }
}
fn produce_member(
    input: &Path,
    entry: &str,
    kept: &[bool],
    fields: usize,
    sender: mpsc::Sender<Vec<u8>>,
) -> Result<()> {
    let mut archive = ZipArchive::new(File::open(input).map_err(io_error)?).map_err(io_error)?;
    let mut read = archive.by_name(entry).map_err(io_error)?;
    let mut writer = ChunkWriter {
        sender,
        bytes: Vec::with_capacity(CHUNK),
    };
    if kept.iter().all(|x| *x) {
        io::copy(&mut read, &mut writer).map_err(io_error)?;
    } else {
        strip_copy(&mut read, &mut writer, kept, fields).map_err(io_error)?;
    }
    writer.flush().map_err(io_error)
}
fn strip_copy(
    src: &mut impl Read,
    out: &mut impl Write,
    kept: &[bool],
    fields: usize,
) -> io::Result<()> {
    let mut header = [0u8; 19];
    src.read_exact(&mut header)?;
    if !header.starts_with(COPY_SIGNATURE) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid binary COPY signature",
        ));
    }
    let ext = u64::from(u32::from_be_bytes(
        header[15..19].try_into().map_err(io::Error::other)?,
    ));
    out.write_all(&header)?;
    copy_exact(src, out, ext)?;
    let field_count = i16::try_from(fields).map_err(io::Error::other)?;
    let kept_count =
        i16::try_from(kept.iter().filter(|x| **x).count()).map_err(io::Error::other)?;
    loop {
        let mut raw = [0u8; 2];
        src.read_exact(&mut raw)?;
        let count = i16::from_be_bytes(raw);
        if count == -1 {
            out.write_all(&raw)?;
            let mut extra = [0u8; 1];
            if src.read(&mut extra)? != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Trailing COPY bytes",
                ));
            }
            return Ok(());
        }
        if count != field_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "COPY fields do not match manifest",
            ));
        }
        out.write_all(&kept_count.to_be_bytes())?;
        for &keep in kept {
            let mut raw = [0u8; 4];
            src.read_exact(&mut raw)?;
            let count = i32::from_be_bytes(raw);
            if count < -1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid COPY field length",
                ));
            }
            if keep {
                out.write_all(&raw)?;
            }
            if count >= 0 {
                let len = u64::try_from(count).map_err(io::Error::other)?;
                if keep {
                    copy_exact(src, out, len)?;
                } else {
                    copy_exact(src, &mut io::sink(), len)?;
                }
            }
        }
    }
}
fn copy_exact(src: &mut impl Read, out: &mut impl Write, n: u64) -> io::Result<()> {
    if io::copy(&mut src.take(n), out)? != n {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "COPY stream ends mid-field",
        ));
    }
    Ok(())
}

#[derive(sqlx::FromRow)]
struct IdentityColumn {
    table_name: String,
    column_name: String,
    sequence_schema: String,
    sequence_name: String,
    sequence_start: i64,
    sequence_increment: i64,
    sequence_min: i64,
    sequence_max: i64,
}
async fn sync_sequences(conn: &mut PgConnection, s: &Schema<'_>, tables: &[String]) -> Result<()> {
    let rows:Vec<IdentityColumn>=sqlx::query_as("SELECT tbl.relname AS table_name,attr.attname AS column_name,seq_ns.nspname AS sequence_schema,seq.relname AS sequence_name,pg_seq.seqstart AS sequence_start,pg_seq.seqincrement AS sequence_increment,pg_seq.seqmin AS sequence_min,pg_seq.seqmax AS sequence_max FROM pg_class tbl JOIN pg_namespace tbl_ns ON tbl_ns.oid=tbl.relnamespace JOIN pg_attribute attr ON attr.attrelid=tbl.oid AND attr.attnum>0 AND NOT attr.attisdropped JOIN pg_depend dep ON dep.refobjid=tbl.oid AND dep.refobjsubid=attr.attnum AND dep.classid='pg_class'::regclass AND dep.refclassid='pg_class'::regclass AND dep.deptype='i' JOIN pg_class seq ON seq.oid=dep.objid AND seq.relkind='S' JOIN pg_namespace seq_ns ON seq_ns.oid=seq.relnamespace JOIN pg_sequence pg_seq ON pg_seq.seqrelid=seq.oid WHERE tbl_ns.nspname=$1 AND tbl.relname=ANY($2) AND attr.attidentity<>'' AND NOT pg_seq.seqcycle ORDER BY tbl.relname,attr.attnum")
        .bind(s.as_str()).bind(tables).fetch_all(&mut *conn).await.map_err(db)?;
    for seq in rows {
        let table = s.qualify(&seq.table_name);
        let col = quote_ident(&seq.column_name);
        let agg = if seq.sequence_increment > 0 {
            "max"
        } else {
            "min"
        };
        let edge: Option<i64> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT {agg}({col})::bigint FROM {table} WHERE {col} BETWEEN $1 AND $2"
        )))
        .bind(seq.sequence_min)
        .bind(seq.sequence_max)
        .fetch_one(&mut *conn)
        .await
        .map_err(db)?;
        let sequence = format!(
            "{}.{}",
            quote_ident(&seq.sequence_schema),
            quote_ident(&seq.sequence_name)
        );
        let restart = edge.unwrap_or(seq.sequence_start);
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "ALTER SEQUENCE {sequence} RESTART WITH {restart}"
        )))
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        if edge.is_some() {
            sqlx::query("SELECT nextval($1::regclass)")
                .bind(&sequence)
                .execute(&mut *conn)
                .await
                .map_err(db)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strips_dropped_copy_fields_and_rejects_truncation() {
        let mut bytes = COPY_SIGNATURE.to_vec();
        bytes.extend_from_slice(&[0; 8]);
        bytes.extend_from_slice(&2_i16.to_be_bytes());
        bytes.extend_from_slice(&3_i32.to_be_bytes());
        bytes.extend_from_slice(b"one");
        bytes.extend_from_slice(&2_i32.to_be_bytes());
        bytes.extend_from_slice(b"xx");
        bytes.extend_from_slice(&(-1_i16).to_be_bytes());
        let mut result = Vec::new();
        strip_copy(&mut bytes.as_slice(), &mut result, &[true, false], 2).unwrap();
        assert_eq!(
            &result[19..],
            &[0, 1, 0, 0, 0, 3, b'o', b'n', b'e', 255, 255]
        );
        assert!(
            strip_copy(
                &mut &bytes[..bytes.len() - 1],
                &mut Vec::new(),
                &[true, false],
                2
            )
            .is_err()
        );
    }
}
