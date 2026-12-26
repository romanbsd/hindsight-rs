//! PostgreSQL storage for Hindsight.

pub mod admin;
mod banks;
mod consolidation;
mod curation;
mod discovery;
mod document_history;
mod document_mutations;
mod documents;
mod entities;
mod files;
mod graph_maintenance;
pub mod knowledge;
mod mental_models;
mod migrations;
mod observability;
pub mod observability_reads;
mod observations;
mod operations;
mod pages;
mod pool;
pub mod recall;
pub mod reembed;
mod reflect;
mod retain;
mod schema;
pub mod sessions;
pub mod tags;
mod text_search;
pub mod transfer;
mod types;
mod units;
mod vectors;
mod webhooks;
mod worker;

pub use banks::{
    BankAliasEntry, BankDefaults, BankListFilter, BankListRow, BankPatch, BankStats, MemoryBucket,
    validate_new_bank_id,
};
pub use consolidation::{
    ConsolidationEvidence, ConsolidationEvidencePrefix, ConsolidationHeader, ConsolidationHit,
    ConsolidationProbe, ConsolidationSearch, ConsolidationTask, ConsolidationTwinProbe,
    ConsolidationUnit,
};
pub use curation::{CurationSnapshot, CurationUnit, CurationValues};
pub use discovery::{BankWork, CronModel};
pub use document_history::{
    DocumentEvent, DocumentHistory, ObservationHistoryChange, ObservationHistoryKind,
    ObservationIdSample,
};
pub use document_mutations::{
    DocumentDeleteCounts, DocumentDeleteProgress, DocumentPatch, DocumentSelector,
};
pub use documents::{ChunkWrite, DocumentListFilter, DocumentVersion, RetainChunk};
pub use entities::{Cooccurrence, EntityCandidate, EntityGraph, NewEntity, RetainEntityCandidate};
pub use files::{
    AttachmentWriteState, DocumentFileFields, StoredAttachment, file_conversion_checkpoint_key,
    file_key_prefix, file_key_segment, validate_file_read_sizes, validate_scoped_file_key,
};
pub use mental_models::{
    ClaimedRefresh, CronRefreshCandidate, MentalModelCommit, MentalModelSnapshot,
    MentalModelSnapshotQuery, RefreshCommitOutcome, RefreshTask, mental_model_citations,
    mental_model_tag_filter, model_tag_filter, optional_trigger,
};
pub use migrations::run_migrations;
pub use observability::{AuditRecord, LlmRequest, RetentionTable};
pub use observations::{
    ConsolidationCommit, EncodedObservationRewrites, ObservationRewrite, ObservationTreeRow,
};
pub use operations::{
    DeleteOperationOutcome, NewOperation, OperationChild, OperationOutcome, OperationView,
};
pub use pages::{
    AutomaticModelPlan, ExportRow, KnowledgePage, KnowledgePageKind, MentalModelHistory,
    ModelMutation, ModelPlan, ModelRead, ModelReadDetail, ModelRefreshSchedule,
    ModelResponseMutation, PageExportQuery, ReflectPage, ReflectPageQuery, ReflectPageRead,
    ReflectToolState, ScopedPageNode,
};
pub use pgvector::{HalfVector, Vector};
pub use pool::{PgStore, PgTx, observe_bank_write};
pub use reflect::{
    PackedChunk, PackedDocument, ReflectExpansion, ReflectExpansions, ReflectMemory,
    ReflectSourceBudget,
};
pub use retain::{
    RetainAnnCheckpoint, RetainCompleted, RetainMetadata, RetainNeighbor, RetainPartCheckpoint,
    RetainProbe, RetainedChunkUnits, RetainedUnit,
};
pub use schema::{Schema, quote_ident};
pub use sqlx::PgConnection;
pub use text_search::TextSearchBackend;
pub use types::{Page, Paged, PgFactType, from_pg_time, to_pg_time};
pub use units::{
    DeleteOutcome, EncodedFactBatch, FactBatch, FactWrite, NewLink, NewUnit, UnitEdit,
    UnitListQuery,
};
pub use vectors::bank_index_name;
pub use webhooks::{WebhookDeliveryView, WebhookDestination, WebhookPatch};

fn db(error: sqlx::Error) -> hs_core::Error {
    // D-111: pgvector can reject an old model's dimensions before the
    // re-embedding write guard runs. Both cases are retryable backpressure.
    if let sqlx::Error::Database(ref source) = error {
        let message = source.message();
        if source.code().as_deref() == Some("HS503")
            || (source.code().as_deref() == Some("22000")
                && (message.contains("different vector dimensions")
                    || (message.contains("expected ") && message.contains(" dimensions, not "))))
        {
            return hs_core::Error::Overloaded(
                "Embedding model changed; restart with the configured model".into(),
            );
        }
    }
    hs_core::Error::Db(Box::new(error))
}

pub use worker::{WorkListener, WorkerLease, missing_relation};

pub use graph_maintenance::GraphMaintenanceBatch;

mod http_reads;
pub use http_reads::{
    BrowsePage, BrowseTimestamp, ChunkListRow, ConsolidationState, DocumentAfter, DocumentBrowse,
    DocumentListRow, DocumentOrder, EntityListRow, MemoryBrowse, MemoryDetailRead, MemoryListRow,
    MemoryTimeField, ObservationHistoryRead, TimeBounds,
};
