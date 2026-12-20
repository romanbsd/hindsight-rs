-- D-098: default bank-scoped memory and unscoped entity browse ordering.
CREATE INDEX IF NOT EXISTS idx_memory_units_http_list_order
    ON memory_units (bank_id, mentioned_at DESC NULLS LAST, created_at DESC, id);

CREATE INDEX IF NOT EXISTS idx_entities_http_list_order
    ON entities (bank_id, mention_count DESC, last_seen DESC, id);
