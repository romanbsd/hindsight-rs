-- D-090: Match the worker's effective FIFO serialization key, including
-- legacy consolidation rows whose serialization_key is NULL.
CREATE INDEX IF NOT EXISTS idx_async_operations_effective_serialization_key
    ON async_operations (
        bank_id,
        (coalesce(serialization_key, CASE WHEN operation_type = 'consolidation' THEN 'consolidation' END)),
        created_at,
        operation_id
    )
    WHERE status IN ('pending', 'processing');

-- Only live claims need the worker lookup index. Completed operations keep
-- their worker identity for historical status reads.
DO $$
BEGIN
    EXECUTE format('DROP INDEX IF EXISTS %I.idx_async_operations_worker_id', current_schema());
END
$$;
CREATE INDEX idx_async_operations_worker_id ON async_operations (worker_id)
    WHERE worker_id IS NOT NULL AND status = 'processing';
