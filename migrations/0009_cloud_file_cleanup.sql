-- D-115: durable cloud-object retirement survives bank deletion and worker restarts.
CREATE TABLE IF NOT EXISTS cloud_file_cleanup (
    bank_id TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    attempts INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (bank_id, storage_key)
);
CREATE INDEX IF NOT EXISTS idx_cloud_file_cleanup_due
    ON cloud_file_cleanup (next_attempt_at, bank_id, storage_key);
