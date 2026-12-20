-- D-104: freeze bulk-delete targets at the first worker claim and checkpoint
-- distinct evidence in the same transaction that retires each target batch.
-- Failed and cancelled operations keep their resumable state until retried or
-- pruned. Deleting an operation (including bank deletion) cascades all state.
CREATE TABLE IF NOT EXISTS document_delete_runs (
    operation_id uuid PRIMARY KEY REFERENCES async_operations(operation_id) ON DELETE CASCADE,
    documents_selected bigint NOT NULL DEFAULT 0 CHECK (documents_selected >= 0),
    documents bigint NOT NULL DEFAULT 0 CHECK (documents >= 0),
    memory_units bigint NOT NULL DEFAULT 0 CHECK (memory_units >= 0),
    observations bigint NOT NULL DEFAULT 0 CHECK (observations >= 0),
    sources_requeued bigint NOT NULL DEFAULT 0 CHECK (sources_requeued >= 0),
    finalized boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS document_delete_targets (
    operation_id uuid NOT NULL REFERENCES document_delete_runs(operation_id) ON DELETE CASCADE,
    document_id text NOT NULL,
    PRIMARY KEY (operation_id, document_id)
);

CREATE TABLE IF NOT EXISTS document_delete_evidence (
    operation_id uuid NOT NULL REFERENCES document_delete_runs(operation_id) ON DELETE CASCADE,
    memory_id uuid NOT NULL,
    -- Source = 1, dependent observation = 2, requeued co-source = 4.
    flags smallint NOT NULL CHECK (flags BETWEEN 1 AND 7),
    PRIMARY KEY (operation_id, memory_id)
);
