-- D-098: resolve only ranked model IDs to their page nodes.
CREATE INDEX IF NOT EXISTS idx_kp_bank_model_lookup
    ON knowledge_pages (bank_id, mental_model_id)
    WHERE mental_model_id IS NOT NULL;
