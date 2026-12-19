//! Bounded CPU work for asynchronous pipelines.

use crate::{Error, Result};
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::Semaphore;

pub const CPU_WORK_BYTES: usize = 256 * 1024;

/// Keep a bounded CPU permit with the worker even if its async caller is
/// cancelled. Callers share a semaphore for related workloads.
/// # Errors
/// Returns cancellation if the semaphore closes or an error if the worker fails.
pub async fn bounded_cpu<T: Send + 'static>(
    slots: &Arc<Semaphore>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T> {
    let permit = slots
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Error::Cancelled)?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work()
    })
    .await
    .map_err(|error| anyhow::Error::from(error).into())
}

/// Run owned CPU work inline for small payloads and on the bounded worker
/// pool for larger payloads.
/// # Errors
/// Propagates worker cancellation or join failure.
pub async fn bounded_cpu_if_large<T: Send + 'static>(
    slots: &Arc<Semaphore>,
    bytes: usize,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T> {
    if bytes >= CPU_WORK_BYTES {
        bounded_cpu(slots, work).await
    } else {
        Ok(work())
    }
}

/// Charge a bounded estimate, stopping once the remaining budget is exhausted.
pub fn charge(remaining: &mut usize, bytes: usize) -> bool {
    if bytes > *remaining {
        *remaining = 0;
        false
    } else {
        *remaining -= bytes;
        true
    }
}

/// Charge the structure and string bytes of JSON without serializing it.
pub fn charge_value(remaining: &mut usize, value: &Value) -> bool {
    if !charge(remaining, 8) {
        return false;
    }
    match value {
        Value::String(text) => charge(remaining, text.len()),
        Value::Array(items) => items.iter().all(|value| charge_value(remaining, value)),
        Value::Object(fields) => charge_object(remaining, fields),
        _ => true,
    }
}

/// Charge an ordered JSON object without serializing it.
pub fn charge_object(remaining: &mut usize, fields: &crate::types::JsonObject) -> bool {
    fields
        .iter()
        .all(|(key, value)| charge(remaining, key.len()) && charge_value(remaining, value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn small_work_runs_without_a_slot_and_large_work_observes_cancellation() {
        let slots = Arc::new(Semaphore::new(1));
        slots.close();
        assert_eq!(
            bounded_cpu_if_large(&slots, CPU_WORK_BYTES - 1, || "small")
                .await
                .unwrap(),
            "small"
        );
        let result = bounded_cpu_if_large(&slots, CPU_WORK_BYTES, || "large").await;
        assert!(matches!(result, Err(Error::Cancelled)));
    }
}
