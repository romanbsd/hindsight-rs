-- D-098: default document page and webhook delivery history order.
CREATE INDEX IF NOT EXISTS idx_documents_bank_http_order
    ON documents (bank_id, updated_at DESC, created_at DESC, id);

CREATE INDEX IF NOT EXISTS idx_async_operations_webhook_history
    ON async_operations (bank_id, (task_payload->>'webhook_id'), created_at DESC, operation_id DESC)
    WHERE operation_type = 'webhook_delivery';
