//! Canonical inline content blocks and durable attachment references.
use super::{
    AttachmentSource, BudgetReservation, CommitScope, Content, ContentBlock, MemoryBudget, Plan,
    RetainGroup, RetainRequestScope, chunk::placeholders, types::clean,
};
use crate::MemoryEngine;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use hs_core::{
    Error, RequestContext, Result,
    config::{HindsightConfig, LlmProvider},
};
use hs_models::llm::ModelSlot;
use hs_store::{PgStore, PgTx, Schema, StoredAttachment};
use rig_core::message::{DocumentMediaType, ImageMediaType, Message, MimeType, UserContent};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write as _,
    sync::Arc,
};
use tokio::sync::OnceCell;

pub(super) struct AttachmentData {
    pub record: StoredAttachment,
    pub bytes: Bytes,
}
pub(super) type AttachmentBatch = HashMap<String, Vec<AttachmentData>>;

fn neutralize(text: &str, allowed: &BTreeSet<String>) -> String {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("⟦hs-att:") {
        output.push_str(&rest[..start]);
        let tail = &rest[start..];
        let Some(end) = tail.find('⟧') else {
            output.push_str(tail);
            return output;
        };
        let end = end + '⟧'.len_utf8();
        let token = &tail[..end];
        let id = token
            .strip_prefix("⟦hs-att:")
            .and_then(|token| token.strip_suffix('⟧'));
        if id.is_some_and(|id| allowed.contains(id)) {
            output.push_str(token);
        }
        rest = &tail[end..];
    }
    output.push_str(rest);
    output
}
fn blank_line(text: &mut String) {
    if text.is_empty() || text.ends_with("\n\n") {
        return;
    }
    if text.ends_with('\n') {
        text.push('\n');
    } else {
        text.push_str("\n\n");
    }
}

fn decode(
    config: &HindsightConfig,
    s: &Schema<'_>,
    bank: &str,
    document: &str,
    source: AttachmentSource,
    kind: &str,
    filename: Option<String>,
) -> Result<AttachmentData> {
    let AttachmentSource::Base64 { media_type, data } = source;
    // D-105: native HTTP and Rig media types use printable ASCII MIME tokens.
    let valid_mime_part = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"_.+-".contains(&byte))
    };
    if !media_type
        .split_once('/')
        .is_some_and(|(kind, subtype)| valid_mime_part(kind) && valid_mime_part(subtype))
    {
        return Err(Error::BadRequest("Invalid attachment media type".into()));
    }
    let max = usize::try_from(config.retain_attachment_max_size_mb)
        .ok()
        .and_then(|value| value.checked_mul(1024 * 1024))
        .ok_or_else(|| Error::BadRequest("Invalid attachment size limit".into()))?;
    if data.len() > max.div_ceil(3).saturating_mul(4) {
        return Err(Error::BadRequest(
            "Inline attachment exceeds configured size limit".into(),
        ));
    }
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| Error::BadRequest("Attachment source data is not valid base64".into()))?;
    if bytes.len() > max || bytes.is_empty() {
        return Err(Error::BadRequest(
            "Invalid or oversized inline attachment".into(),
        ));
    }
    let hash = hex::encode(Sha256::digest(&bytes));
    let short_id = hash[..12].to_owned();
    let mut storage_key = crate::files::attachment_key(s, bank, document, &hash);
    // D-115: a new cloud reference gets a fresh object generation so a
    // previously interrupted deletion cannot affect a recreated attachment.
    // The existing write-state lookup continues to reuse committed keys.
    if config.file_storage_type != "native" {
        let _ = write!(storage_key, "-{}", uuid::Uuid::new_v4());
    }
    let record = StoredAttachment {
        bank_id: bank.into(),
        document_id: document.into(),
        short_id,
        attachment_hash: hash,
        media_type,
        byte_size: i64::try_from(bytes.len()).map_err(anyhow::Error::from)?,
        storage_key,
        kind: kind.into(),
        filename: filename.map(clean),
    };
    Ok(AttachmentData {
        record,
        bytes: bytes.into(),
    })
}

pub(super) fn canonicalize(
    content: Content,
    config: &HindsightConfig,
    s: &Schema<'_>,
    bank: &str,
    document: &str,
    allowed: &BTreeSet<String>,
    pending: &mut BTreeMap<String, AttachmentData>,
) -> Result<String> {
    let Content::Blocks(blocks) = content else {
        let Content::Text(text) = content else {
            unreachable!()
        };
        return Ok(clean(neutralize(&text, allowed)));
    };
    let max = usize::try_from(config.retain_attachment_max_count)
        .map_err(|_| Error::BadRequest("Invalid attachment count limit".into()))?;
    let mut body = String::new();
    let mut count = 0usize;
    let mut after = false;
    for block in blocks {
        let data = match block {
            ContentBlock::Text { text } => {
                if after {
                    blank_line(&mut body);
                }
                body.push_str(&clean(neutralize(&text, allowed)));
                after = false;
                continue;
            }
            ContentBlock::Image { source } => {
                decode(config, s, bank, document, source, "image", None)?
            }
            ContentBlock::File { source, filename } => {
                decode(config, s, bank, document, source, "file", filename)?
            }
        };
        count += 1;
        if count > max {
            return Err(Error::BadRequest(
                "Inline attachment count exceeds the configured maximum".into(),
            ));
        }
        if let Some(prior) = pending.get(&data.record.short_id)
            && prior.record.attachment_hash != data.record.attachment_hash
        {
            return Err(Error::Conflict("Attachment short ID collision".into()));
        }
        blank_line(&mut body);
        let _ = write!(body, "⟦hs-att:{}⟧", data.record.short_id);
        pending.entry(data.record.short_id.clone()).or_insert(data);
        after = true;
    }
    Ok(body)
}

fn authored_markers(content: &Content) -> bool {
    let has_marker = |text: &str| text.contains("⟦hs-att:");
    match content {
        Content::Text(text) => has_marker(text),
        Content::Blocks(blocks) => blocks
            .iter()
            .any(|block| matches!(block, ContentBlock::Text{text} if has_marker(text))),
    }
}

impl MemoryEngine {
    pub(super) async fn canonicalize_and_screen_groups(
        &self,
        mut groups: Vec<RetainGroup>,
        request: &RetainRequestScope<'_>,
        config: &HindsightConfig,
    ) -> Result<(Vec<RetainGroup>, AttachmentBatch)> {
        let attachments = self
            .canonicalize_retain_groups(request.schema, request.bank, &mut groups, request.ctx)
            .await?;
        let groups = self.screen_retain_groups(groups, request, config).await?;
        Ok((groups, attachments))
    }

    pub(super) async fn attachment_reader<'a>(
        &'a self,
        scope: &CommitScope<'a>,
        plan: &Plan,
    ) -> Result<Option<AttachmentReader<'a>>> {
        // Count distinct chunks, because repetitions within one message already reuse
        // the raw message part and corrections share the same Rig request.
        let mut uses = BTreeMap::<&str, usize>::new();
        for text in plan
            .chunks
            .iter()
            .filter(|chunk| !chunk.kept() && scope.input.items[chunk.item].profile.prompt.is_some())
            .filter_map(|chunk| chunk.text.as_deref())
        {
            for id in placeholders(text)
                .map(|(_, _, id)| id)
                .collect::<BTreeSet<_>>()
            {
                *uses.entry(id).or_default() += 1;
            }
        }
        if uses.is_empty() {
            return Ok(None);
        }
        let fresh = scope
            .attachments
            .iter()
            .map(|item| (item.record.short_id.as_str(), item))
            .collect::<BTreeMap<_, _>>();
        let missing = uses
            .keys()
            .filter(|id| !fresh.contains_key(*id))
            .map(|id| (*id).to_owned())
            .collect::<Vec<_>>();
        let stored: BTreeMap<_, _> = self
            .store
            .document_attachments_by_id(scope.schema, scope.input.bank, scope.input.id, &missing)
            .await?
            .into_iter()
            .map(|record| (record.short_id.clone(), record))
            .collect();
        let budget = usize::try_from(scope.input.items[0].profile.config.retain_memory_budget_mb)
            .unwrap_or_default()
            .saturating_mul(1024 * 1024);
        let cache = AttachmentBlobCache::new(&stored, &uses, budget);
        Ok(Some(AttachmentReader {
            engine: self,
            bank: scope.input.bank,
            ctx: scope.ctx,
            fresh,
            stored,
            cache,
        }))
    }

    pub(super) async fn canonicalize_retain_groups(
        &self,
        s: &Schema<'_>,
        bank: &str,
        groups: &mut [RetainGroup],
        ctx: &RequestContext,
    ) -> Result<AttachmentBatch> {
        let candidates = groups.iter().enumerate().filter_map(|(index,(_,items))| {
            let markers = items.iter().any(|(_,item)| authored_markers(&item.content));
            let raw = items.iter().any(|(_,item)| matches!(&item.content,Content::Blocks(blocks) if blocks.iter().any(|block|!matches!(block,ContentBlock::Text {..}))));
            (markers || raw).then_some((index,markers))
        }).collect::<Vec<_>>();
        let mut batch = AttachmentBatch::new();
        if candidates.is_empty() {
            return Ok(batch);
        }
        let docs_with_markers = candidates
            .iter()
            .filter(|(_, markers)| *markers)
            .map(|(index, _)| groups[*index].0.clone())
            .collect::<Vec<_>>();
        let mut records = self
            .store
            .attachments_for_retain_documents(s, bank, &docs_with_markers, !ctx.internal)
            .await?;
        let tags = if ctx.has_tag_scope() {
            let ids = candidates
                .iter()
                .map(|(index, _)| groups[*index].0.clone())
                .collect::<Vec<_>>();
            self.store.file_document_tags(s, bank, &ids).await?
        } else {
            HashMap::new()
        };
        for (index, _) in candidates {
            let (document, items) = &mut groups[index];
            if let Some(tags) = tags.get(document) {
                if !hs_store::tags::TagFilter::matches_groups(&ctx.tag_scope, Some(tags)) {
                    return Err(Error::NotFound("Document not found".into()));
                }
                crate::ext::check_write_tags(ctx, tags)?;
            }
            let allowed = records
                .remove(document)
                .into_iter()
                .flatten()
                .map(|record| record.short_id)
                .collect();
            let mut pending = BTreeMap::new();
            for (_, item) in items {
                let content = std::mem::replace(&mut item.content, Content::Text(String::new()));
                let text = canonicalize(
                    content,
                    &self.config,
                    s,
                    bank,
                    document,
                    &allowed,
                    &mut pending,
                )?;
                if placeholders(&text).next().is_some() {
                    self.require_attachment_vision()?;
                }
                item.content = Content::Text(text);
            }
            if !pending.is_empty() {
                batch.insert(document.clone(), pending.into_values().collect());
            }
        }
        Ok(batch)
    }

    pub(super) fn require_attachment_vision(&self) -> Result<()> {
        let slot = &self.models.vlm;
        let vision = slot.vision().unwrap_or_else(|| {
            matches!(
                slot.provider(),
                LlmProvider::OpenAi
                    | LlmProvider::OpenAiResponses
                    | LlmProvider::Anthropic
                    | LlmProvider::Gemini
                    | LlmProvider::VertexAi
            )
        });
        if !vision || slot.model().is_none() {
            return Err(Error::BadRequest(
                "Retain attachments require a vision-capable LLM; configure VLM_MODEL or set VLM_VISION=true for a vision-capable gateway".into(),
            ));
        }
        Ok(())
    }

    pub(super) async fn commit_attachments_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        pending: &[AttachmentData],
    ) -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let Some(cloud) = self.cloud_files().await? else {
            let pending = pending
                .iter()
                .map(|item| (&item.record, item.bytes.as_ref()))
                .collect::<Vec<_>>();
            return PgStore::ensure_native_attachments_in(tx, s, &pending).await;
        };
        let records = pending.iter().map(|item| &item.record).collect::<Vec<_>>();
        let states = PgStore::attachment_write_states_in(tx, s, &records).await?;
        let states = states
            .iter()
            .map(|state| (state.proposed_key.as_str(), state))
            .collect::<HashMap<_, _>>();
        let mut new_records = Vec::new();
        for item in pending {
            let state = states
                .get(item.record.storage_key.as_str())
                .ok_or_else(|| Error::Conflict("Missing attachment write state".into()))?;
            if !state.reference_exists {
                new_records.push(&item.record);
            }
            // Existing references may have been externally deleted. HEAD is cheap,
            // and writes stay serialized with reference cleanup.
            let path = object_store::path::Path::from(state.storage_key.as_str());
            let missing = if state.reference_exists {
                match object_store::ObjectStoreExt::head(cloud.as_ref(), &path).await {
                    Ok(_) => false,
                    Err(object_store::Error::NotFound { .. }) => true,
                    Err(error) => return Err(crate::files::storage_error(error)),
                }
            } else {
                true
            };
            if missing {
                self.put_scoped_file(
                    s,
                    &item.record.bank_id,
                    &state.storage_key,
                    item.bytes.clone(),
                )
                .await?;
            }
        }
        PgStore::insert_attachment_records_in(tx, s, &new_records).await
    }
}

/// Lazy per-plan cache of *recurring* stored payloads. A small reserved portion
/// of every part's existing memory budget covers these shared bytes, including
/// in-flight or overlapping streamed parts.
#[derive(Default)]
pub(super) struct AttachmentBlobCache {
    blobs: BTreeMap<String, OnceCell<Bytes>>,
    reserved_bytes: usize,
}

impl AttachmentBlobCache {
    fn new(
        stored: &BTreeMap<String, StoredAttachment>,
        uses: &BTreeMap<&str, usize>,
        budget: usize,
    ) -> Self {
        let limit = (budget / 16).min(32 * 1024 * 1024);
        let mut cache = Self::default();
        for (id, record) in stored
            .iter()
            .filter(|(id, _)| uses.get(id.as_str()).copied().unwrap_or_default() > 1)
        {
            if let Ok(size) = usize::try_from(record.byte_size)
                && size > 0
                && size <= limit - cache.reserved_bytes
            {
                cache.reserved_bytes += size;
                cache.blobs.insert(id.clone(), OnceCell::new());
            }
        }
        cache
    }

    async fn get(&self, id: &str, load: impl AsyncFnOnce() -> Result<Bytes>) -> Result<Bytes> {
        if let Some(cell) = self.blobs.get(id) {
            Ok(cell
                .get_or_try_init(|| async move { load().await })
                .await?
                .clone())
        } else {
            load().await
        }
    }
}

pub(super) struct AttachmentReader<'a> {
    pub engine: &'a MemoryEngine,
    pub bank: &'a str,
    pub ctx: &'a RequestContext,
    pub fresh: BTreeMap<&'a str, &'a AttachmentData>,
    pub stored: BTreeMap<String, StoredAttachment>,
    pub cache: AttachmentBlobCache,
}
impl AttachmentReader<'_> {
    async fn resolve(&self, id: &str) -> Result<(&StoredAttachment, Vec<u8>)> {
        if let Some(attachment) = self.fresh.get(id) {
            return Ok((&attachment.record, attachment.bytes.to_vec()));
        }
        let record = self
            .stored
            .get(id)
            .ok_or_else(|| Error::NotFound("Missing document attachment".into()))?;
        let bytes = self
            .cache
            .get(id, async || {
                let bytes = self
                    .engine
                    .load_expected_bank_bytes(
                        self.bank,
                        &record.storage_key,
                        record.byte_size,
                        self.ctx,
                    )
                    .await?
                    .ok_or_else(|| Error::NotFound("Missing attachment bytes".into()))?;
                if i64::try_from(bytes.len()).ok() != Some(record.byte_size) {
                    return Err(Error::Conflict(
                        "Stored attachment size does not match its reference".into(),
                    ));
                }
                Ok(bytes)
            })
            .await?;
        Ok((record, Vec::from(bytes)))
    }

    pub fn reserved_bytes(&self) -> usize {
        self.cache.reserved_bytes
    }

    fn record(&self, id: &str) -> Result<&StoredAttachment> {
        self.fresh
            .get(id)
            .map(|item| &item.record)
            .or_else(|| self.stored.get(id))
            .ok_or_else(|| Error::NotFound("Missing document attachment".into()))
    }

    pub async fn message(
        &self,
        before: &str,
        frame: &str,
        after: &str,
        budget: &Arc<MemoryBudget>,
    ) -> Result<(Message, BudgetReservation)> {
        let mut charge = budget.reserve(0)?;
        let mut content = vec![UserContent::text(before)];
        let mut start = 0;
        let mut number = 0;
        let mut resolved = HashMap::<&str, usize>::new();
        for (offset, placeholder, id) in placeholders(frame) {
            if offset > start {
                content.push(UserContent::text(&frame[start..offset]));
            }
            number += 1;
            let bytes = usize::try_from(self.record(id)?.byte_size)
                .map_err(|_| Error::BadRequest("Invalid attachment size".into()))?;
            // Reserve the decoded bytes held by the reusable Rig request. The
            // extractor separately reserves provider serialization on each attempt.
            charge.add(bytes)?;
            content.push(UserContent::text(format!("[Attachment {number}]")));
            if let Some(index) = resolved.get(id) {
                content.push(content[*index].clone());
                start = offset + placeholder.len();
                continue;
            }
            let (record, data) = self.resolve(id).await?;
            if data.len() != bytes {
                return Err(Error::Conflict(
                    "Stored attachment size does not match its reference".into(),
                ));
            }
            resolved.insert(id, content.len());
            if record.kind == "file" {
                let media =
                    DocumentMediaType::from_mime_type(&record.media_type).ok_or_else(|| {
                        Error::BadRequest(
                            "File attachment media type is not supported by the LLM".into(),
                        )
                    })?;
                content.push(UserContent::document_raw(data, Some(media)));
            } else {
                let media =
                    ImageMediaType::from_mime_type(&record.media_type).ok_or_else(|| {
                        Error::BadRequest(
                            "Image attachment media type is not supported by the LLM".into(),
                        )
                    })?;
                content.push(UserContent::image_raw(data, Some(media), None));
            }
            start = offset + placeholder.len();
        }
        if start < frame.len() {
            content.push(UserContent::text(&frame[start..]));
        }
        content.push(UserContent::text(after));
        content.push(UserContent::text("Read the attachments in their original positions. Extract facts from text and attachments. Attribute facts to the attachment numbers they depend on using from_attachments; omit attachment numbers for facts stated in text alone."));
        Ok((Message::User { content }, charge))
    }
    pub fn vision(&self) -> &ModelSlot {
        &self.engine.models.vlm
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn record(id: &str, size: i64) -> StoredAttachment {
        StoredAttachment {
            bank_id: "bank".into(),
            document_id: "doc".into(),
            attachment_hash: id.into(),
            short_id: id.into(),
            media_type: "image/png".into(),
            byte_size: size,
            storage_key: id.into(),
            kind: "image".into(),
            filename: None,
        }
    }

    #[tokio::test]
    async fn plan_cache_only_retains_repeated_ids_within_reserved_budget() {
        let records = BTreeMap::from([
            ("a".into(), record("a", 64)),
            ("b".into(), record("b", 100)),
            ("c".into(), record("c", 24)),
        ]);
        let uses = BTreeMap::from([("a", 4), ("b", 3), ("c", 1)]);
        let cache = AttachmentBlobCache::new(&records, &uses, 16 * 96);
        assert_eq!(cache.reserved_bytes, 64);
        assert_eq!(
            cache.blobs.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["a"]
        );
        let loads = AtomicUsize::new(0);
        let load = async || {
            loads.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            Ok(Bytes::from(vec![7; 64]))
        };
        let (left, right) = tokio::join!(cache.get("a", load), cache.get("a", load));
        assert_eq!(left.unwrap(), right.unwrap());
        assert_eq!(
            cache.get("a", load).await.unwrap(),
            Bytes::from(vec![7; 64])
        );
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        cache.get("b", load).await.unwrap();
        cache.get("b", load).await.unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 3);
    }
}
