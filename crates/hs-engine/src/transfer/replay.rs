//! Restore logical archives through one fenced bank transaction with regenerated IDs and embeddings (D-106).
use super::{ImportMode, archive::Archive, object};
use crate::{
    MemoryEngine,
    files::attachment_key,
    retain::{PreparedTransferDocument, transfer_date},
};
use bytes::Bytes;
use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{FactType, JsonObject, MemoryId, MentalModel},
};
use hs_store::{
    NewUnit, PgStore, PgTx, Schema, StoredAttachment, Vector,
    transfer::{
        ArchiveType, ImportConflict, MAX_TRANSFER_BYTES, RestoreLifecycle, RestoreSection,
        TransferDocument, TransferObservation, TransferScope,
    },
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use uuid::Uuid;

#[derive(Default)]
struct ReplayReceipt {
    documents_imported: usize,
    documents_skipped: usize,
    facts_imported: usize,
    observations_imported: usize,
    observations_skipped: usize,
    skipped_document_ids: Vec<String>,
    remapped_document_ids: BTreeMap<String, String>,
    document_ids: HashMap<String, String>,
    fact_ids: HashMap<String, Vec<MemoryId>>,
    fact_types: HashSet<FactType>,
    unit_ids: HashMap<Uuid, Uuid>,
    sections: BTreeMap<&'static str, u64>,
}
impl ReplayReceipt {
    fn result(&self, options: &RestoreOptions, clone_size: Option<usize>) -> Result<JsonObject> {
        let mut out = object(json!({
            "documents_imported": self.documents_imported,
            "facts_imported": self.facts_imported,
            "observations_imported": self.observations_imported,
            "mental_models_imported": 0,
            "knowledge_pages_imported": 0
        }))?;
        if options.fresh {
            out.extend(object(json!({
                "target_bank_id": options.bank,
                "mental_model_history_imported": 0, "directives_imported": 0,
                "webhooks_imported": 0, "history_rows_imported": 0,
                "attachments_imported": 0, "operations_imported": 0,
                "maintenance_queue_rows_imported": 0, "invalidated_memories_imported": 0
            }))?);
            if let Some(size) = clone_size {
                out.insert("archive_byte_size".into(), json!(size));
            }
        } else {
            out.extend(object(json!({
                "documents_skipped": self.documents_skipped,
                "observations_skipped": self.observations_skipped,
                "skipped_document_ids": self.skipped_document_ids,
                "remapped_document_ids": self.remapped_document_ids
            }))?);
        }
        for (key, count) in &self.sections {
            if let Some(value) = out.get_mut(*key) {
                *value = json!(count);
            }
        }
        Ok(out)
    }
    fn increment(&mut self, key: &'static str, count: u64) {
        *self.sections.entry(key).or_default() += count;
    }
}
struct RestoreOptions {
    bank: String,
    fresh: bool,
    scope: TransferScope,
    conflict: ImportConflict,
}
fn restore_options(
    operation_bank: &str,
    archive: &Archive,
    mode: ImportMode,
) -> Result<RestoreOptions> {
    match mode {
        ImportMode::Merge(conflict) => Ok(RestoreOptions {
            bank: operation_bank.into(),
            fresh: false,
            scope: TransferScope {
                data: true,
                bank_config: false,
                history: false,
            },
            conflict,
        }),
        ImportMode::Restore { target, scope } => {
            if archive.manifest.archive_type != ArchiveType::Bank {
                return Err(Error::BadRequest("Not a whole-bank archive".into()));
            }
            let archived = archive.manifest.scope.unwrap_or(TransferScope {
                data: true,
                bank_config: true,
                history: archive.manifest.includes_history,
            });
            let scope = scope.intersection(archived).validate()?;
            let bank = target.unwrap_or_else(|| archive.manifest.source_bank_id.clone());
            hs_store::validate_new_bank_id(&bank)?;
            Ok(RestoreOptions {
                bank,
                fresh: true,
                scope,
                conflict: ImportConflict::Skip,
            })
        }
    }
}
fn normalize_rows(archive: &mut Archive) -> Result<()> {
    let encoded = archive.manifest.bank_rows_json_encoding.as_deref() == Some("serialized")
        || (archive.manifest.archive_type == ArchiveType::Documents
            && archive.manifest.bank_rows_json_encoding.is_none());
    if !encoded {
        return Ok(());
    }
    for (section, rows) in &mut archive.rows.sections {
        let keys =
            RestoreSection::from_path(section).map_or(&[][..], RestoreSection::serialized_fields);
        for row in rows {
            for &key in keys {
                if let Some(value) = row.get_mut(key)
                    && let Some(text) = value.as_str()
                {
                    *value = serde_json::from_str(text).map_err(|error| {
                        Error::BadRequest(format!(
                            "Invalid serialized JSON in transfer {key}: {error}"
                        ))
                    })?;
                }
            }
        }
    }
    Ok(())
}
#[derive(Default)]
struct PreparedDocuments {
    ready: Vec<(usize, PreparedTransferDocument)>,
    skipped: Vec<(usize, TransferDocument)>,
}
impl PreparedDocuments {
    fn document_ids(&self) -> Vec<String> {
        self.ready
            .iter()
            .map(|(_, doc)| doc.id.clone())
            .chain(self.skipped.iter().map(|(_, doc)| doc.id.clone()))
            .collect()
    }
}
#[derive(Default)]
struct PreparedObservations {
    ready: Vec<(usize, TransferObservation, Vector)>,
    deferred: Vec<(usize, TransferObservation)>,
}
struct PreparedImport {
    config: std::sync::Arc<HindsightConfig>,
    docs: PreparedDocuments,
    observations: PreparedObservations,
    models: Vec<MentalModel>,
}
fn apply_replay_overrides(config: &mut HindsightConfig, overrides: &Value) {
    if let Some(value) = overrides["default_timezone"].as_str() {
        config.default_timezone = value.into();
    }
    if let Some(value) = overrides["store_document_text"].as_bool() {
        config.store_document_text = value;
    }
    if let Some(value) = overrides["entity_trgm_similarity_threshold"].as_f64() {
        config.entity_trgm_similarity_threshold = value;
    }
    if let Some(value) = overrides["entity_merge_min_similarity"].as_f64() {
        config.entity_merge_min_similarity = value;
    }
    if let Some(value) = overrides["entity_intrabatch_merge_similarity"].as_f64() {
        config.entity_intrabatch_merge_similarity = value;
    }
}

struct StagedAttachments {
    native: bool,
    rows: Vec<StagedAttachment>,
    keys: Vec<String>,
}
struct StagedAttachment {
    reference: StoredAttachment,
    native_bytes: Option<Bytes>,
}
#[derive(Default)]
struct ObservationBatch {
    units: Vec<NewUnit>,
    lifecycle: Vec<(Option<Uuid>, RestoreLifecycle)>,
    sources: HashSet<Uuid>,
}
struct ReplayState {
    archive: Archive,
    prepared: PreparedImport,
    attachments: Vec<StagedAttachment>,
    native: bool,
    clone_size: Option<usize>,
}
#[derive(Clone, Copy)]
struct ReplayStorage<'a> {
    native: bool,
    store_text: bool,
    existing: &'a HashSet<String>,
}
fn check_embedding_budget(archive: &Archive, dimension: usize) -> Result<()> {
    let count = archive
        .rows
        .documents
        .iter()
        .map(|doc| doc.facts.len())
        .sum::<usize>()
        .saturating_add(archive.rows.observations.len())
        .saturating_add(
            archive
                .rows
                .sections
                .get("mental_models")
                .map_or(0, Vec::len),
        );
    if count
        .saturating_mul(dimension)
        .saturating_mul(size_of::<f32>())
        > MAX_TRANSFER_BYTES
    {
        return Err(Error::BadRequest(
            "Transfer embeddings exceed 128 MiB".into(),
        ));
    }
    Ok(())
}
impl MemoryEngine {
    async fn prepare_import(
        &self,
        s: &Schema<'_>,
        bank: &str,
        archive: &mut Archive,
        options: &RestoreOptions,
        ctx: &RequestContext,
    ) -> Result<PreparedImport> {
        let mut config = self.resolver.resolve(bank, ctx).await?;
        // Restore the configuration relevant to deterministic replay before the
        // row exists. The target's embedding provider remains authoritative.
        if options.fresh
            && options.scope.bank_config
            && let Some(row) = archive
                .rows
                .sections
                .get("banks")
                .and_then(|rows| rows.first())
        {
            apply_replay_overrides(std::sync::Arc::make_mut(&mut config), &row["config"]);
        }
        if !options.scope.data {
            return Ok(PreparedImport {
                config,
                docs: PreparedDocuments::default(),
                observations: PreparedObservations::default(),
                models: vec![],
            });
        }
        check_embedding_budget(archive, self.embedder.dimension())?;
        let docs = self
            .prepare_document_conflicts(
                s,
                options,
                std::mem::take(&mut archive.rows.documents),
                &config,
                ctx,
            )
            .await?;
        let observations = self
            .prepare_observations(std::mem::take(&mut archive.rows.observations), &docs, ctx)
            .await?;
        let mut models = Vec::new();
        if let Some(rows) = archive.rows.sections.get_mut("mental_models") {
            for mut row in std::mem::take(rows) {
                let object = row
                    .as_object_mut()
                    .ok_or_else(|| Error::BadRequest("Invalid mental model archive row".into()))?;
                object.insert("bank_id".into(), json!(bank));
                object.insert("entity_id".into(), Value::Null);
                object.entry("description").or_insert(json!(""));
                object.entry("subtype").or_insert(json!("pinned"));
                object.entry("trigger").or_insert(json!({}));
                object.entry("max_tokens").or_insert(json!(2048));
                object
                    .entry("last_refreshed_at")
                    .or_insert(json!(jiff::Timestamp::now()));
                object
                    .entry("created_at")
                    .or_insert(json!(jiff::Timestamp::now()));
                let mut model: MentalModel = serde_json::from_value(row).map_err(|error| {
                    Error::BadRequest(format!("Invalid mental model transfer: {error}"))
                })?;
                model.embedding = None;
                models.push(model);
            }
        }
        self.prepare_missing_models(s, bank, &mut models, options.fresh, ctx)
            .await?;
        Ok(PreparedImport {
            config,
            docs,
            observations,
            models,
        })
    }
    async fn prepare_missing_models(
        &self,
        s: &Schema<'_>,
        bank: &str,
        models: &mut [MentalModel],
        fresh: bool,
        ctx: &RequestContext,
    ) -> Result<()> {
        let ids: Vec<_> = models
            .iter()
            .filter(|model| model.embedding.is_none())
            .map(|model| model.id.clone())
            .collect();
        let existing = if fresh || ids.is_empty() {
            HashSet::new()
        } else {
            self.store.existing_transfer_models(s, bank, &ids).await?
        };
        let indices: Vec<_> = models
            .iter()
            .enumerate()
            .filter(|(_, model)| model.embedding.is_none() && !existing.contains(&model.id))
            .map(|(index, _)| index)
            .collect();
        let texts = indices
            .iter()
            .map(|&index| format!("{} {}", models[index].name, models[index].content))
            .collect();
        let vectors = self.checked_document_embeddings(texts, ctx).await?;
        for (index, vector) in indices.into_iter().zip(vectors) {
            models[index].embedding = Some(vector);
        }
        Ok(())
    }

    async fn prepare_observations(
        &self,
        observations: Vec<TransferObservation>,
        documents: &PreparedDocuments,
        ctx: &RequestContext,
    ) -> Result<PreparedObservations> {
        // D-106: defer observations with skipped source documents until a lock
        // recheck requires replanning; otherwise they never need embeddings.
        let skipped: HashSet<_> = documents
            .skipped
            .iter()
            .map(|(_, doc)| doc.id.as_str())
            .collect();
        let (deferred, ready): (Vec<_>, Vec<_>) =
            observations
                .into_iter()
                .enumerate()
                .partition(|(_, observation)| {
                    observation
                        .sources
                        .iter()
                        .any(|source| skipped.contains(source.document_id.as_str()))
                });
        Ok(PreparedObservations {
            ready: self.prepare_indexed_observations(ready, ctx).await?,
            deferred,
        })
    }

    async fn prepare_indexed_observations(
        &self,
        observations: Vec<(usize, TransferObservation)>,
        ctx: &RequestContext,
    ) -> Result<Vec<(usize, TransferObservation, Vector)>> {
        let texts = observations
            .iter()
            .map(|(_, row)| row.text.clone())
            .collect();
        let embeddings = self.checked_document_embeddings(texts, ctx).await?;
        Ok(observations
            .into_iter()
            .zip(embeddings)
            .map(|((index, observation), vector)| (index, observation, Vector::from(vector)))
            .collect())
    }

    async fn prepare_document_conflicts(
        &self,
        s: &Schema<'_>,
        options: &RestoreOptions,
        documents: Vec<TransferDocument>,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<PreparedDocuments> {
        let existing = if !options.fresh && options.conflict == ImportConflict::Skip {
            let ids: Vec<_> = documents.iter().map(|doc| doc.id.clone()).collect();
            self.store
                .existing_transfer_documents(s, &options.bank, &ids)
                .await?
        } else {
            std::collections::HashSet::new()
        };
        let (mut skipped, mut ready) = (Vec::new(), Vec::new());
        for (index, doc) in documents.into_iter().enumerate() {
            if existing.contains(&doc.id) {
                skipped.push((index, doc));
            } else {
                ready.push((index, doc));
            }
        }
        Ok(PreparedDocuments {
            ready: self
                .prepare_indexed_documents(s, &options.bank, ready, config, ctx)
                .await?,
            skipped,
        })
    }

    async fn prepare_indexed_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        documents: Vec<(usize, TransferDocument)>,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<Vec<(usize, PreparedTransferDocument)>> {
        let (positions, docs): (Vec<_>, Vec<_>) = documents.into_iter().unzip();
        let prepared = self
            .prepare_transfer_documents(s, bank, docs, config, ctx)
            .await?;
        Ok(positions.into_iter().zip(prepared).collect())
    }

    async fn replan_skipped_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        prepared: &mut PreparedImport,
        ctx: &RequestContext,
    ) -> Result<()> {
        // A skipped document disappeared between preflight and the commit lock.
        // Prepare all skipped documents now, outside the lock, to guarantee that
        // the next attempt can reproduce the original conflict semantics.
        let skipped = std::mem::take(&mut prepared.docs.skipped);
        let additional = self
            .prepare_indexed_documents(s, bank, skipped, &prepared.config, ctx)
            .await?;
        prepared.docs.ready.extend(additional);
        prepared
            .docs
            .ready
            .sort_unstable_by_key(|(index, _)| *index);
        let deferred = std::mem::take(&mut prepared.observations.deferred);
        let observations = self.prepare_indexed_observations(deferred, ctx).await?;
        prepared.observations.ready.extend(observations);
        prepared
            .observations
            .ready
            .sort_unstable_by_key(|(index, _, _)| *index);
        self.prepare_missing_models(s, bank, &mut prepared.models, false, ctx)
            .await?;
        Ok(())
    }

    pub(super) async fn replay_archive(
        &self,
        operation_bank: &str,
        mut archive: Archive,
        mode: ImportMode,
        clone_size: Option<usize>,
        ctx: &RequestContext,
    ) -> Result<JsonObject> {
        let options = restore_options(operation_bank, &archive, mode)?;
        let bank = &options.bank;
        let schema = self.schema(ctx)?;
        normalize_rows(&mut archive)?;
        let (trace, deferred) = self.creation_trace(bank, "import_bank", ctx).await;
        let prepared = trace
            .clone()
            .scope(Box::pin(self.prepare_import(
                &schema,
                bank,
                &mut archive,
                &options,
                ctx,
            )))
            .await?;
        let StagedAttachments {
            native,
            rows,
            keys: staged,
        } = self
            .stage_attachments(&schema, &options, &mut archive, ctx)
            .await?;
        let mut state = ReplayState {
            archive,
            prepared,
            attachments: rows,
            native,
            clone_size,
        };
        let result = loop {
            let attempt = self
                .store
                .with_bank_commit(&schema, bank, async |tx| {
                    self.commit_replay(tx, &schema, operation_bank, &options, &mut state, ctx)
                        .await
                })
                .await;
            match attempt {
                Ok(None) => {
                    if let Err(error) = trace
                        .clone()
                        .scope(Box::pin(self.replan_skipped_documents(
                            &schema,
                            bank,
                            &mut state.prepared,
                            ctx,
                        )))
                        .await
                    {
                        break Err(error);
                    }
                }
                Ok(Some(committed)) => break Ok(committed),
                Err(error) => break Err(error),
            }
        };
        match result {
            Ok((receipt, _, identity)) => {
                if let Some(deferred) = deferred {
                    deferred.publish(identity);
                }
                self.resolver.invalidate_bank(bank, ctx).await;
                Ok(receipt)
            }
            Err(error) => {
                self.clean_staged(bank, &staged, ctx).await;
                Err(error)
            }
        }
    }
    async fn commit_replay(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        operation_bank: &str,
        options: &RestoreOptions,
        state: &mut ReplayState,
        ctx: &RequestContext,
    ) -> Result<Option<(JsonObject, Vec<String>, Uuid)>> {
        let bank = &options.bank;
        ctx.check_cancelled()?;
        PgStore::require_worker_claim_in(tx, s, operation_bank, ctx.worker_claim.as_ref()).await?;
        let existing = if options.fresh {
            HashSet::new()
        } else {
            PgStore::existing_transfer_documents_in(
                tx,
                s,
                bank,
                &state.prepared.docs.document_ids(),
            )
            .await?
        };
        if state
            .prepared
            .docs
            .skipped
            .iter()
            .any(|(_, doc)| !existing.contains(&doc.id))
        {
            return Ok(None);
        }
        if skipped_models_changed(tx, s, bank, &state.prepared.models).await? {
            return Ok(None);
        }
        let identity = self
            .prepare_destination(tx, s, options, &state.archive)
            .await?;
        let config = &state.prepared.config;
        let (mut receipt, retired_files) = self
            .restore_documents(
                tx,
                s,
                options,
                std::mem::take(&mut state.prepared.docs),
                ReplayStorage {
                    native: state.native,
                    store_text: config.store_document_text,
                    existing: &existing,
                },
                ctx,
            )
            .await?;
        restore_graph(tx, s, bank, &receipt, config.semantic_link_min_similarity).await?;
        let observations = std::mem::take(&mut state.prepared.observations);
        receipt.observations_skipped += observations.deferred.len();
        self.restore_observation_rows(
            tx,
            s,
            bank,
            observations
                .ready
                .into_iter()
                .map(|(_, observation, vector)| (observation, vector))
                .collect(),
            &mut receipt,
        )
        .await?;
        restore_models(
            tx,
            s,
            std::mem::take(&mut state.prepared.models),
            &state.archive,
            &mut receipt,
        )
        .await?;
        if options.fresh && options.scope.data {
            restore_attachment_rows(
                tx,
                s,
                std::mem::take(&mut state.attachments),
                state.native,
                &mut receipt,
            )
            .await?;
        }
        restore_selected_sections(tx, s, options, &mut state.archive, &mut receipt).await?;
        if !options.fresh
            && config.enable_auto_consolidation
            && config.enable_observations
            && receipt.documents_imported > 0
        {
            PgStore::queue_retain_consolidation_in(tx, s, bank).await?;
        }
        let result = receipt.result(options, state.clone_size)?;
        PgStore::checkpoint_transfer_in(tx, s, operation_bank, ctx, &Value::Object(result.clone()))
            .await?;
        Ok(Some((result, retired_files, identity)))
    }

    async fn prepare_destination(
        &self,
        tx: &mut PgTx,
        schema: &Schema<'_>,
        options: &RestoreOptions,
        archive: &Archive,
    ) -> Result<Uuid> {
        let bank = &options.bank;
        let identity = self
            .store
            .ensure_transfer_bank_in(tx, schema, bank, options.fresh)
            .await?;
        if options.fresh && options.scope.bank_config {
            let row = archive
                .rows
                .sections
                .get("banks")
                .and_then(|rows| rows.first())
                .ok_or_else(|| Error::BadRequest("Archive carries no bank profile".into()))?;
            PgStore::restore_bank_profile_in(
                tx,
                schema,
                bank,
                &archive.manifest.source_bank_id,
                row,
            )
            .await?;
        }
        Ok(identity)
    }

    async fn stage_attachments(
        &self,
        schema: &Schema<'_>,
        options: &RestoreOptions,
        archive: &mut Archive,
        ctx: &RequestContext,
    ) -> Result<StagedAttachments> {
        let bank = &options.bank;
        let native = self.cloud_files().await?.is_none();
        let mut rows = Vec::new();
        let mut keys = Vec::new();
        if options.fresh && options.scope.data {
            let attachments = archive
                .rows
                .sections
                .remove("attachments")
                .unwrap_or_default();
            // Validate all rows and claim their bytes before performing any cloud write.
            for row in attachments {
                let entry = required_str(&row, "entry")?;
                let bytes = archive
                    .blobs
                    .remove(entry)
                    .ok_or_else(|| Error::BadRequest("Missing attachment entry".into()))?;
                let document_id = required_str(&row, "document_id")?;
                let hash = required_str(&row, "attachment_hash")?;
                let mut key = attachment_key(schema, bank, document_id, hash);
                if !native {
                    key = format!("{key}-{}", Uuid::new_v4());
                }
                let reference = StoredAttachment {
                    bank_id: bank.into(),
                    document_id: document_id.into(),
                    storage_key: key,
                    attachment_hash: hash.into(),
                    short_id: required_str(&row, "short_id")?.into(),
                    media_type: required_str(&row, "media_type")?.into(),
                    byte_size: i64::try_from(bytes.len()).map_err(anyhow::Error::from)?,
                    kind: row["kind"].as_str().unwrap_or("image").into(),
                    filename: row["filename"].as_str().map(str::to_owned),
                };
                rows.push(StagedAttachment {
                    reference,
                    native_bytes: Some(bytes),
                });
            }
            // Native bytes participate in the transaction; cloud bytes are moved
            // into their unique upload and are released as soon as it completes.
            if !native {
                let cloud = self
                    .cloud_files()
                    .await?
                    .ok_or_else(|| Error::Upstream("Cloud storage unavailable".into()))?;
                let uploads = rows
                    .iter()
                    .map(|attachment| {
                        let key = attachment.reference.storage_key.as_str();
                        hs_store::validate_scoped_file_key(schema, bank, key)?;
                        Ok((
                            key,
                            attachment.native_bytes.as_ref().ok_or_else(|| {
                                Error::BadRequest("Missing attachment entry".into())
                            })?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                keys.extend(uploads.iter().map(|(key, _)| (*key).to_owned()));
                if let Err(error) =
                    crate::files::put_cloud_files(cloud.as_ref(), &uploads, ctx).await
                {
                    self.clean_staged(bank, &keys, ctx).await;
                    return Err(error);
                }
                for attachment in &mut rows {
                    attachment.native_bytes = None;
                }
            }
        }
        Ok(StagedAttachments { native, rows, keys })
    }

    #[allow(clippy::too_many_lines)] // Keep conflict decisions and bounded batch flushes in archive order.
    async fn restore_documents(
        &self,
        tx: &mut PgTx,
        schema: &Schema<'_>,
        options: &RestoreOptions,
        documents: PreparedDocuments,
        storage: ReplayStorage<'_>,
        ctx: &RequestContext,
    ) -> Result<(ReplayReceipt, Vec<String>)> {
        let bank = &options.bank;
        let mut receipt = ReplayReceipt::default();
        let retired_files = if !storage.native && options.conflict == ImportConflict::Replace {
            let replaced = documents
                .ready
                .iter()
                .map(|(_, doc)| &doc.id)
                .filter(|id| storage.existing.contains(*id))
                .cloned()
                .collect::<Vec<_>>();
            PgStore::document_file_keys_in(tx, schema, bank, &replaced).await?
        } else {
            Vec::new()
        };
        let mut skipped: Vec<_> = documents
            .skipped
            .into_iter()
            .map(|(index, doc)| (index, doc.id))
            .collect();
        let mut pending = Vec::new();
        let mut pending_facts = 0usize;
        let mut pending_bytes = 0usize;
        let mut events = Vec::new();
        for (index, doc) in documents.ready {
            ctx.check_cancelled()?;
            let source = doc.id.clone();
            let replacing =
                storage.existing.contains(&source) && options.conflict == ImportConflict::Replace;
            let target = if storage.existing.contains(&source) {
                match options.conflict {
                    ImportConflict::Skip => {
                        skipped.push((index, source));
                        continue;
                    }
                    ImportConflict::NewId => Uuid::new_v4().to_string(),
                    ImportConflict::Replace => source.clone(),
                }
            } else {
                source.clone()
            };
            let facts = doc.fact_count();
            let bytes = doc.byte_size();
            if !pending.is_empty()
                && (replacing
                    || pending.len() == 64
                    || pending_facts.saturating_add(facts) > 500
                    || pending_bytes.saturating_add(bytes) > 8 * 1024 * 1024)
            {
                self.flush_transfer_documents(
                    tx,
                    schema,
                    bank,
                    storage.store_text,
                    &mut pending,
                    &mut receipt,
                    &mut events,
                )
                .await?;
                pending_facts = 0;
                pending_bytes = 0;
            }
            if replacing {
                PgStore::replace_transfer_document_in(tx, schema, bank, &source).await?;
            }
            pending.push((target, doc));
            pending_facts = pending_facts.saturating_add(facts);
            pending_bytes = pending_bytes.saturating_add(bytes);
            if replacing {
                self.flush_transfer_documents(
                    tx,
                    schema,
                    bank,
                    storage.store_text,
                    &mut pending,
                    &mut receipt,
                    &mut events,
                )
                .await?;
                pending_facts = 0;
                pending_bytes = 0;
            }
        }
        self.flush_transfer_documents(
            tx,
            schema,
            bank,
            storage.store_text,
            &mut pending,
            &mut receipt,
            &mut events,
        )
        .await?;
        if !options.fresh {
            let events = events
                .iter()
                .map(|(id, tags)| (id.as_str(), tags.as_slice()))
                .collect::<Vec<_>>();
            self.store
                .queue_retain_events_batch_in(tx, schema, bank, &events, ctx.operation_id)
                .await?;
        }
        skipped.sort_unstable_by_key(|(index, _)| *index);
        receipt.documents_skipped = skipped.len();
        receipt.skipped_document_ids = skipped.into_iter().map(|(_, id)| id).collect();
        PgStore::queue_cloud_cleanup_in(tx, schema, bank, &retired_files).await?;
        Ok((receipt, retired_files))
    }

    #[allow(clippy::too_many_arguments)] // The bounded group shares one bank transaction and receipt.
    async fn flush_transfer_documents(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        store_text: bool,
        pending: &mut Vec<(String, PreparedTransferDocument)>,
        receipt: &mut ReplayReceipt,
        events: &mut Vec<(String, Vec<String>)>,
    ) -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let metadata = pending
            .iter()
            .map(|(target, doc)| {
                let refs = doc.fact_refs().collect::<Vec<_>>();
                (doc.id.clone(), target.clone(), refs)
            })
            .collect::<Vec<_>>();
        let results = PreparedTransferDocument::write_many(
            &self.store,
            tx,
            s,
            bank,
            std::mem::take(pending),
            store_text,
        )
        .await?;
        for ((source, target, refs), (ids, tags)) in metadata.into_iter().zip(results) {
            for ((old, kind), &new) in refs.into_iter().zip(&ids) {
                receipt.fact_types.insert(kind);
                if let Some(old) = old {
                    receipt.unit_ids.insert(old, new);
                }
            }
            receipt.facts_imported += ids.len();
            receipt.documents_imported += 1;
            if source != target {
                receipt
                    .remapped_document_ids
                    .insert(source.clone(), target.clone());
            }
            receipt.document_ids.insert(source.clone(), target.clone());
            receipt.fact_ids.insert(source, ids);
            events.push((target, tags));
        }
        Ok(())
    }

    async fn clean_staged(&self, bank: &str, keys: &[String], ctx: &RequestContext) {
        if keys.is_empty() {
            return;
        }
        let cleanup = async {
            let schema = self.schema(ctx)?;
            for key in keys {
                hs_store::validate_scoped_file_key(&schema, bank, key)?;
            }
            let cloud = self
                .cloud_files()
                .await?
                .ok_or_else(|| Error::Upstream("Cloud storage unavailable".into()))?;
            crate::files::delete_cloud_files(cloud.as_ref(), keys).await
        }
        .await;
        if let Err(error) = cleanup {
            tracing::warn!(%error,"Could not clean staged transfer attachment");
        }
    }
    async fn restore_observation_rows(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        observations: Vec<(TransferObservation, Vector)>,
        receipt: &mut ReplayReceipt,
    ) -> Result<()> {
        let mut batch = ObservationBatch::default();
        for (observation, vector) in observations {
            let Some(sources) = observation
                .sources
                .iter()
                .map(|source| {
                    receipt
                        .fact_ids
                        .get(&source.document_id)?
                        .get(source.fact_index)
                        .copied()
                })
                .collect::<Option<Vec<_>>>()
                .filter(|sources| !sources.is_empty())
            else {
                receipt.observations_skipped += 1;
                continue;
            };
            let mut unit = NewUnit::new(observation.text, FactType::Observation);
            unit.embedding = Some(vector);
            unit.tags = observation.tags;
            batch.sources.extend(sources.iter().copied());
            unit.source_memory_ids = sources;
            unit.event_date = transfer_date(observation.event_date.as_deref())?;
            unit.occurred_start = transfer_date(observation.occurred_start.as_deref())?;
            unit.occurred_end = transfer_date(observation.occurred_end.as_deref())?;
            unit.mentioned_at = transfer_date(observation.mentioned_at.as_deref())?;
            unit.observation_scopes = observation.observation_scopes;
            batch.units.push(unit);
            batch.lifecycle.push((
                observation.source_id,
                RestoreLifecycle {
                    created_at: observation.created_at,
                    proof_count: Some(observation.proof_count),
                    ..Default::default()
                },
            ));
            if batch.units.len() == 500 {
                self.flush_transfer_observations(tx, s, bank, &mut batch, receipt)
                    .await?;
            }
        }
        self.flush_transfer_observations(tx, s, bank, &mut batch, receipt)
            .await
    }

    async fn flush_transfer_observations(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        batch: &mut ObservationBatch,
        receipt: &mut ReplayReceipt,
    ) -> Result<()> {
        if batch.units.is_empty() {
            return Ok(());
        }
        let (source_ids, stamps): (Vec<_>, Vec<_>) = batch.lifecycle.drain(..).unzip();
        let ids = self
            .store
            .insert_transfer_facts_in(tx, s, bank, &batch.units, &stamps, true)
            .await?;
        for (old, id) in source_ids.into_iter().zip(&ids) {
            if let Some(old) = old {
                receipt.unit_ids.insert(old, *id);
            }
        }
        let sources: Vec<_> = batch.sources.drain().collect();
        PgStore::mark_transfer_sources_in(tx, s, bank, &sources).await?;
        receipt.observations_imported += ids.len();
        batch.units.clear();
        Ok(())
    }
}
async fn restore_attachment_rows(
    tx: &mut PgTx,
    s: &Schema<'_>,
    mut attachments: Vec<StagedAttachment>,
    native: bool,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    attachments.retain_mut(|attachment| {
        let Some(target) = receipt.document_ids.get(&attachment.reference.document_id) else {
            return false;
        };
        attachment.reference.document_id.clone_from(target);
        true
    });
    if native {
        let pending = attachments
            .iter()
            .map(|attachment| {
                let bytes = attachment
                    .native_bytes
                    .as_ref()
                    .ok_or_else(|| Error::Upstream("Missing native transfer attachment".into()))?;
                Ok((&attachment.reference, bytes.as_ref()))
            })
            .collect::<Result<Vec<_>>>()?;
        PgStore::ensure_native_attachments_in(tx, s, &pending).await?;
    } else {
        let refs: Vec<_> = attachments
            .iter()
            .map(|attachment| &attachment.reference)
            .collect();
        PgStore::attachment_write_states_in(tx, s, &refs).await?;
        PgStore::insert_attachment_records_in(tx, s, &refs).await?;
    }
    receipt.increment(
        "attachments_imported",
        u64::try_from(attachments.len()).map_err(anyhow::Error::from)?,
    );
    Ok(())
}
fn required_str<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row[key]
        .as_str()
        .ok_or_else(|| Error::BadRequest(format!("Transfer row lacks {key}")))
}
fn remap_evidence(value: &mut Value, ids: &HashMap<Uuid, Uuid>) {
    let Some(based_on) = value.get_mut("based_on").and_then(Value::as_object_mut) else {
        return;
    };
    for entries in based_on.values_mut().filter_map(Value::as_array_mut) {
        for entry in entries {
            if let Some(target) = entry["id"]
                .as_str()
                .and_then(|id| id.parse::<Uuid>().ok())
                .and_then(|id| ids.get(&id))
            {
                entry["id"] = json!(target);
            }
        }
    }
}
async fn skipped_models_changed(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    models: &[MentalModel],
) -> Result<bool> {
    let skipped: Vec<_> = models
        .iter()
        .filter(|model| model.embedding.is_none())
        .map(|model| model.id.clone())
        .collect();
    if skipped.is_empty() {
        return Ok(false);
    }
    let existing = PgStore::existing_transfer_models_in(tx, s, bank, &skipped).await?;
    Ok(existing.len() != skipped.iter().collect::<HashSet<_>>().len())
}

async fn restore_graph(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    receipt: &ReplayReceipt,
    minimum: f64,
) -> Result<()> {
    let imported: Vec<_> = receipt.fact_ids.values().flatten().copied().collect();
    PgStore::transfer_graph_in(tx, s, bank, &imported, &receipt.fact_types, minimum).await
}
async fn restore_models(
    tx: &mut PgTx,
    s: &Schema<'_>,
    models: Vec<MentalModel>,
    archive: &Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    let page_models: BTreeSet<_> = archive
        .rows
        .sections
        .get("knowledge_pages")
        .into_iter()
        .flatten()
        .filter_map(|row| row["mental_model_id"].as_str())
        .collect();
    let mut ready: Vec<_> = models
        .into_iter()
        .filter(|model| model.embedding.is_some())
        .collect();
    for model in &mut ready {
        if let Some(response) = &mut model.reflect_response {
            remap_evidence(response, &receipt.unit_ids);
        }
    }
    for id in PgStore::insert_transfer_mental_models_in(tx, s, &ready).await? {
        if !page_models.contains(id.as_str()) {
            receipt.increment("mental_models_imported", 1);
        }
    }
    Ok(())
}
fn order_transfer_pages(pages: Vec<Value>) -> Result<Vec<Value>> {
    let mut ids = HashMap::with_capacity(pages.len());
    for (index, page) in pages.iter().enumerate() {
        if ids.insert(required_str(page, "id")?, index).is_some() {
            return Err(Error::BadRequest("Duplicate transfer page identity".into()));
        }
    }
    let invalid_tree =
        || Error::BadRequest("Transfer page tree has missing or cyclic parents".into());
    let mut children = vec![Vec::new(); pages.len()];
    let mut ready = VecDeque::new();
    for (index, page) in pages.iter().enumerate() {
        if let Some(parent) = page["parent_id"].as_str() {
            children[*ids.get(parent).ok_or_else(invalid_tree)?].push(index);
        } else {
            ready.push_back(index);
        }
    }
    // Reproduce the previous stable scan order in linear time. A child whose
    // parent appeared later in the archive waits for the next original pass.
    let mut passes = vec![0usize; pages.len()];
    let mut processed = 0;
    while let Some(parent) = ready.pop_front() {
        processed += 1;
        for &child in &children[parent] {
            passes[child] = passes[parent] + usize::from(parent > child);
            ready.push_back(child);
        }
    }
    if processed != pages.len() {
        return Err(invalid_tree());
    }
    let mut ordered = vec![Vec::new(); passes.iter().copied().max().unwrap_or(0) + 1];
    for (page, pass) in pages.into_iter().zip(passes) {
        ordered[pass].push(page);
    }
    Ok(ordered.into_iter().flatten().collect())
}

async fn restore_pages(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    archive: &mut Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    let pages = order_transfer_pages(
        archive
            .rows
            .sections
            .remove("knowledge_pages")
            .unwrap_or_default(),
    )?;
    let ids: Vec<String> = pages
        .iter()
        .map(|page| required_str(page, "id").map(str::to_owned))
        .collect::<Result<_>>()?;
    let collisions = PgStore::transfer_page_collisions_in(tx, s, bank, &ids).await?;
    let map: HashMap<_, _> = ids
        .into_iter()
        .map(|id| {
            let target = if collisions.contains(&id) {
                Uuid::new_v4().to_string()
            } else {
                id.clone()
            };
            (id, target)
        })
        .collect();
    let mut pages = pages;
    for page in &mut pages {
        if let Some(parent) = page["parent_id"].as_str() {
            page["parent_id"] = json!(map[parent]);
        }
        page["id"] = json!(map[required_str(page, "id")?]);
    }
    let count = u64::try_from(pages.len()).map_err(anyhow::Error::from)?;
    PgStore::restore_transfer_rows_in(tx, s, bank, RestoreSection::Page, pages).await?;
    receipt.increment("knowledge_pages_imported", count);
    Ok(())
}

async fn restore_selected_sections(
    tx: &mut PgTx,
    s: &Schema<'_>,
    options: &RestoreOptions,
    archive: &mut Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    let bank = &options.bank;
    if options.scope.data {
        restore_pages(tx, s, bank, archive, receipt).await?;
    }
    if options.fresh && options.scope.data {
        restore_data_sections(tx, s, bank, archive, receipt).await?;
    }
    if options.fresh && options.scope.bank_config {
        restore_config_sections(tx, s, bank, archive, receipt).await?;
    }
    if options.fresh && options.scope.history {
        restore_history(tx, s, bank, archive, receipt).await?;
    }
    Ok(())
}
async fn restore_config_sections(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    archive: &mut Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    for (name, kind, count) in [
        (
            "directives",
            RestoreSection::Directive,
            "directives_imported",
        ),
        ("webhooks", RestoreSection::Webhook, "webhooks_imported"),
    ] {
        let mut rows = archive.rows.sections.remove(name).unwrap_or_default();
        for row in &mut rows {
            row["id"] = json!(Uuid::new_v4());
        }
        let count_rows = PgStore::restore_transfer_rows_in(tx, s, bank, kind, rows).await?;
        receipt.increment(count, count_rows);
    }
    Ok(())
}
async fn restore_history(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    archive: &mut Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    for (name, kind) in [
        ("history/audit_log", RestoreSection::Audit),
        ("history/llm_requests", RestoreSection::Llm),
    ] {
        let rows = archive.rows.sections.remove(name).unwrap_or_default();
        let count = PgStore::restore_transfer_rows_in(tx, s, bank, kind, rows).await?;
        receipt.increment("history_rows_imported", count);
    }
    Ok(())
}

async fn restore_data_sections(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    archive: &mut Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    let mut history = archive
        .rows
        .sections
        .remove("mental_model_history")
        .unwrap_or_default();
    for row in &mut history {
        if let Some(previous) = row
            .get_mut("content")
            .and_then(|content| content.get_mut("previous_reflect_response"))
        {
            remap_evidence(previous, &receipt.unit_ids);
        }
    }
    let count =
        PgStore::restore_transfer_rows_in(tx, s, bank, RestoreSection::ModelHistory, history)
            .await?;
    receipt.increment("mental_model_history_imported", count);
    let mut operations = archive
        .rows
        .sections
        .remove("data/async_operations")
        .unwrap_or_default();
    operations.retain_mut(|row| {
        if !matches!(
            row["status"].as_str(),
            Some("completed" | "failed" | "cancelled")
        ) {
            return false;
        }
        row["operation_id"] = json!(Uuid::new_v4());
        if let Some(metadata) = row
            .get_mut("result_metadata")
            .and_then(Value::as_object_mut)
        {
            metadata.remove("file_conversion_checkpoint");
        }
        true
    });
    let count =
        PgStore::restore_transfer_rows_in(tx, s, bank, RestoreSection::Operations, operations)
            .await?;
    receipt.increment("operations_imported", count);
    let mut graph = archive
        .rows
        .sections
        .remove("data/graph_maintenance_queue")
        .unwrap_or_default();
    graph.retain_mut(|row| {
        let Some(id) = row["unit_id"]
            .as_str()
            .and_then(|id| id.parse::<Uuid>().ok())
            .and_then(|id| receipt.unit_ids.get(&id))
        else {
            return false;
        };
        row["unit_id"] = json!(id);
        true
    });
    let count =
        PgStore::restore_transfer_rows_in(tx, s, bank, RestoreSection::GraphQueue, graph).await?;
    receipt.increment("maintenance_queue_rows_imported", count);
    restore_entity_sections(tx, s, bank, archive, receipt).await?;
    restore_sessions(tx, s, bank, archive, receipt).await
}

async fn restore_sessions(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    archive: &mut Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    for (name, kind) in [
        ("data/sessions", RestoreSection::Session),
        ("data/session_turns", RestoreSection::SessionTurn),
        ("data/session_moments", RestoreSection::SessionMoment),
    ] {
        let mut rows = archive.rows.sections.remove(name).unwrap_or_default();
        for row in &mut rows {
            if let Some(doc) = row["document_id"]
                .as_str()
                .and_then(|id| receipt.document_ids.get(id))
            {
                row["document_id"] = json!(doc);
            }
        }
        let count = PgStore::restore_transfer_rows_in(tx, s, bank, kind, rows).await?;
        if name == "data/sessions" {
            receipt.increment("sessions_imported", count);
        }
    }
    Ok(())
}

async fn restore_entity_sections(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    archive: &mut Archive,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    let queue = archive
        .rows
        .sections
        .remove("data/entity_maintenance_queue")
        .unwrap_or_default();
    let archived = archive
        .rows
        .sections
        .remove("data/invalidated_memory_units")
        .unwrap_or_default();
    let mut names = HashSet::new();
    for row in &queue {
        names.insert(required_str(row, "canonical_name")?.to_owned());
    }
    for row in &archived {
        names.extend(
            row["entity_names"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_owned),
        );
    }
    let names: Vec<_> = names.into_iter().collect();
    let lookup = PgStore::transfer_entity_name_ids_in(tx, s, bank, &names).await?;
    let mut entities = Vec::with_capacity(queue.len());
    for mut row in queue {
        let name = required_str(&row, "canonical_name")?;
        let Some(id) = lookup.get(name).and_then(|ids| ids.first()) else {
            continue;
        };
        row["entity_id"] = json!(id);
        entities.push(row);
    }
    let count =
        PgStore::restore_transfer_rows_in(tx, s, bank, RestoreSection::EntityQueue, entities)
            .await?;
    receipt.increment("maintenance_queue_rows_imported", count);
    restore_archived_rows(tx, s, bank, archived, &lookup, receipt).await
}

async fn restore_archived_rows(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    mut rows: Vec<Value>,
    lookup: &HashMap<String, Vec<Uuid>>,
    receipt: &mut ReplayReceipt,
) -> Result<()> {
    for row in &mut rows {
        row["id"] = json!(Uuid::new_v4());
        let doc = row["document_id"].as_str().map(|id| {
            receipt
                .document_ids
                .get(id)
                .map_or(id, String::as_str)
                .to_owned()
        });
        row["document_id"] = json!(doc);
        row["chunk_id"] = row["chunk_index"]
            .as_i64()
            .and_then(|index| {
                doc.as_ref()
                    .map(|doc| json!(format!("{bank}_{doc}_{index}")))
            })
            .unwrap_or(Value::Null);
        let mut ids: Vec<_> = row["entity_names"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter_map(|name| lookup.get(name))
            .flatten()
            .copied()
            .collect();
        ids.sort_unstable();
        ids.dedup();
        row["entity_ids"] = json!(ids);
        if let Some(sources) = row.get_mut("source_memory_ids") {
            *sources = json!(
                sources
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|id| id
                        .as_str()?
                        .parse::<Uuid>()
                        .ok()
                        .and_then(|id| receipt.unit_ids.get(&id)))
                    .collect::<Vec<_>>()
            );
        }
        if let Some(items) = row.get_mut("causal_links").and_then(Value::as_array_mut) {
            items.retain_mut(|edge| {
                for key in ["from_unit_id", "to_unit_id"] {
                    let Some(mapped) = edge[key]
                        .as_str()
                        .and_then(|id| id.parse::<Uuid>().ok())
                        .and_then(|id| receipt.unit_ids.get(&id))
                    else {
                        return false;
                    };
                    edge[key] = json!(mapped);
                }
                true
            });
        }
    }
    let count =
        PgStore::restore_transfer_rows_in(tx, s, bank, RestoreSection::Archived, rows).await?;
    receipt.increment("invalidated_memories_imported", count);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hs_models::embed::{Embedder, ProviderInfo};
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::{Duration, Instant},
    };

    #[test]
    fn page_order_preserves_stable_passes_and_rejects_bad_trees() {
        let pages = vec![
            json!({"id":"grandchild","parent_id":"child"}),
            json!({"id":"root-b","parent_id":null}),
            json!({"id":"child","parent_id":"root"}),
            json!({"id":"root","parent_id":null}),
            json!({"id":"sibling","parent_id":"root"}),
        ];
        let ordered = order_transfer_pages(pages).unwrap();
        let ids: Vec<_> = ordered
            .iter()
            .map(|page| page["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["root-b", "root", "sibling", "child", "grandchild"]);
        for invalid in [
            vec![json!({"id":"orphan","parent_id":"missing"})],
            vec![
                json!({"id":"a","parent_id":"b"}),
                json!({"id":"b","parent_id":"a"}),
            ],
            vec![json!({"id":"a"}), json!({"id":"a"})],
        ] {
            assert!(matches!(
                order_transfer_pages(invalid),
                Err(Error::BadRequest(_))
            ));
        }
    }

    #[derive(Default)]
    struct CountedEmbedder {
        calls: AtomicUsize,
    }
    #[async_trait::async_trait]
    impl Embedder for CountedEmbedder {
        fn dimension(&self) -> usize {
            3
        }
        async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(vec![vec![1., 0., 0.]; texts.len()])
        }
        async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
            Ok(vec![1., 0., 0.])
        }
        fn describe(&self) -> ProviderInfo {
            ProviderInfo {
                provider: "fixture",
                model: "counter".into(),
                dimension: 3,
            }
        }
    }
    fn median_ms(mut samples: Vec<Duration>) -> f64 {
        samples.sort_unstable();
        samples[samples.len() / 2].as_secs_f64() * 1000.
    }
    #[tokio::test]
    #[ignore = "release PostgreSQL 18 paired observation preparation benchmark"]
    #[allow(clippy::too_many_lines)] // Keep the shared fixture and both timed code paths together.
    async fn benchmark_transfer_pass2_deferred_observations() {
        let mut config: HindsightConfig =
            serde_json::from_value(json!({"llm":{"provider":"none"},"reranker_provider":"none"}))
                .unwrap();
        config.database_url = Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap());
        config.db_pool_min_size = 0;
        config.database_schema = format!("transfer_obs_{}", Uuid::new_v4().simple());
        let config = Arc::new(config);
        let s = Schema::new(&config.database_schema).unwrap();
        let store = Arc::new(PgStore::connect(&config).await.unwrap());
        store.migrate(&s).await.unwrap();
        store.ensure_embedding_dimension(&s, 3).await.unwrap();
        let embedder = Arc::new(CountedEmbedder::default());
        let engine = MemoryEngine::with_extensions(
            store.clone(),
            config.clone(),
            embedder.clone(),
            crate::ext::ExtensionSet::default(),
        )
        .unwrap();
        let ctx = RequestContext {
            schema: Some(config.database_schema.clone()),
            ..Default::default()
        };
        engine.initialize_tenants().await.unwrap();
        let fixture = include_bytes!("../../../hs-api/tests/fixtures/transfer_v1_python.zip");
        let rows = super::super::archive::decode(fixture, &ctx.cancel)
            .unwrap()
            .rows;
        let skipped = (0..512)
            .step_by(2)
            .map(|i| {
                let mut doc = rows.documents[0].clone();
                doc.id = format!("doc-{i}");
                (i, doc)
            })
            .collect();
        let documents = PreparedDocuments {
            ready: Vec::new(),
            skipped,
        };
        let observations: Vec<_> = (0..512)
            .map(|i| {
                let mut row = rows.observations[0].clone();
                row.text = format!("observation {i}");
                for source in &mut row.sources {
                    source.document_id = format!("doc-{i}");
                }
                row
            })
            .collect();
        let expected: Vec<_> = (0..512).filter(|i| i % 2 == 1).collect();
        let mut before = Vec::new();
        let mut after = Vec::new();
        let mut calls = [0, 0];
        for round in 0..6 {
            for old in [round % 2 == 0, round % 2 != 0] {
                embedder.calls.store(0, Ordering::Relaxed);
                let input = observations.clone();
                let start = Instant::now();
                let ready = if old {
                    engine
                        .prepare_indexed_observations(input.into_iter().enumerate().collect(), &ctx)
                        .await
                        .unwrap()
                        .into_iter()
                        .filter(|(i, _, _)| i % 2 == 1)
                        .collect()
                } else {
                    let prepared = engine
                        .prepare_observations(input, &documents, &ctx)
                        .await
                        .unwrap();
                    assert_eq!(prepared.deferred.len(), 256);
                    prepared.ready
                };
                let elapsed = start.elapsed();
                assert_eq!(
                    ready.into_iter().map(|(i, _, _)| i).collect::<Vec<_>>(),
                    expected
                );
                calls[usize::from(!old)] = embedder.calls.load(Ordering::Relaxed);
                if round > 0 {
                    if old {
                        before.push(elapsed);
                    } else {
                        after.push(elapsed);
                    }
                }
            }
        }
        assert!(calls[0] > calls[1]);
        println!(
            "TRANSFER pass2 #10 512 obs half skipped: {:.3} -> {:.3} ms, provider calls {} -> {}, texts 512 -> 256",
            median_ms(before),
            median_ms(after),
            calls[0],
            calls[1]
        );
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(s.as_str())
        )))
        .execute(store.pool())
        .await
        .unwrap();
        store.pool().close().await;
    }

    #[tokio::test]
    #[ignore = "release PostgreSQL 18 paired document preparation benchmark"]
    #[allow(clippy::too_many_lines)] // The three timing variants share one isolated fixture and parity assertion.
    async fn benchmark_transfer_skip_preflight_and_document_embeddings() {
        let mut config: HindsightConfig =
            serde_json::from_value(json!({"llm":{"provider":"none"},"reranker_provider":"none"}))
                .unwrap();
        config.database_url =
            Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("PostgreSQL 18 fixture"));
        config.db_pool_min_size = 0;
        config.database_schema = format!("hs_transfer_bench_{}", Uuid::new_v4().simple());
        let config = Arc::new(config);
        let s = Schema::new(&config.database_schema).unwrap();
        let store = Arc::new(PgStore::connect(&config).await.unwrap());
        store.migrate(&s).await.unwrap();
        store.ensure_embedding_dimension(&s, 3).await.unwrap();
        let embedder = Arc::new(CountedEmbedder::default());
        let engine = MemoryEngine::with_extensions(
            store.clone(),
            config.clone(),
            embedder.clone(),
            crate::ext::ExtensionSet::default(),
        )
        .unwrap();
        let ctx = RequestContext {
            schema: Some(config.database_schema.clone()),
            ..Default::default()
        };
        engine.initialize_tenants().await.unwrap();
        let bank = "prepare-bench";
        store
            .ensure_bank(&s, bank, &hs_store::BankDefaults::default())
            .await
            .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {}(bank_id,id) SELECT $1,'doc-'||i FROM generate_series(0,510,2) i",
            s.qualify("documents")
        )))
        .bind(bank)
        .execute(store.pool())
        .await
        .unwrap();
        let fixture = include_bytes!("../../../hs-api/tests/fixtures/transfer_v1_python.zip");
        let sample = super::super::archive::decode(fixture, &ctx.cancel)
            .unwrap()
            .rows
            .documents
            .remove(0);
        let docs: Vec<_> = (0..512)
            .map(|i| {
                let mut doc = sample.clone();
                doc.id = format!("doc-{i}");
                for fact in &mut doc.facts {
                    fact.entities.clear();
                    fact.source_id = None;
                }
                doc
            })
            .collect();
        let options = RestoreOptions {
            bank: bank.into(),
            fresh: false,
            scope: TransferScope::default(),
            conflict: ImportConflict::Skip,
        };
        let expected: Vec<_> = docs
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == 1)
            .map(|(_, doc)| doc.id.clone())
            .collect();
        let mut baseline = Vec::new();
        let mut all_batched = Vec::new();
        let mut preflight = Vec::new();
        for _ in 0..3 {
            embedder.calls.store(0, Ordering::Relaxed);
            let start = Instant::now();
            let mut ready = Vec::new();
            for (index, document) in docs.clone().into_iter().enumerate() {
                let prepared = engine
                    .prepare_transfer_documents(&s, bank, vec![document], &config, &ctx)
                    .await
                    .unwrap();
                if index % 2 == 1 {
                    ready.extend(prepared.into_iter().map(|p| p.id));
                }
            }
            baseline.push(start.elapsed());
            assert_eq!(ready, expected);
            assert_eq!(embedder.calls.load(Ordering::Relaxed), 512);

            embedder.calls.store(0, Ordering::Relaxed);
            let start = Instant::now();
            let ready = engine
                .prepare_transfer_documents(&s, bank, docs.clone(), &config, &ctx)
                .await
                .unwrap();
            all_batched.push(start.elapsed());
            assert_eq!(
                ready
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| i % 2 == 1)
                    .map(|(_, p)| p.id)
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(embedder.calls.load(Ordering::Relaxed), 8);

            embedder.calls.store(0, Ordering::Relaxed);
            let start = Instant::now();
            let prepared = engine
                .prepare_document_conflicts(&s, &options, docs.clone(), &config, &ctx)
                .await
                .unwrap();
            preflight.push(start.elapsed());
            assert_eq!(prepared.skipped.len(), 256);
            assert_eq!(
                prepared
                    .ready
                    .into_iter()
                    .map(|(_, p)| p.id)
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(embedder.calls.load(Ordering::Relaxed), 4);
        }
        println!(
            "TRANSFER #12 512 documents, half present: median ms old {:.3}, batched {:.3}, preflight {:.3}; calls 512 / 8 / 4",
            median_ms(baseline),
            median_ms(all_batched),
            median_ms(preflight)
        );
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(s.as_str())
        )))
        .execute(store.pool())
        .await
        .unwrap();
        store.pool().close().await;
    }
}
