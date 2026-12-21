//! Native and object-store maintenance helpers for the administrative CLI (D-111).
use hs_core::{Error, Result, config::HindsightConfig};
use hs_store::{
    PgStore, Schema,
    admin::{BankRepair, RenameResult},
    file_key_prefix, validate_scoped_file_key,
};
use object_store::{ObjectStoreExt, path::Path};

/// Rename a bank and its files. For external storage, copy first and switch
/// references atomically; only then remove the original objects.
/// # Errors
/// Returns conflicts and database or object storage failures.
pub async fn rename_bank(
    store: &PgStore,
    config: &HindsightConfig,
    schema: &Schema<'_>,
    old: &str,
    new: &str,
    dry: bool,
) -> Result<RenameResult> {
    if dry || config.file_storage_type == "native" {
        return store.admin_rename_bank(schema, old, new, dry, None).await;
    }
    store
        .admin_rename_bank(schema, old, new, true, None)
        .await?;
    let cloud = crate::files::cloud_storage(config)?
        .ok_or_else(|| Error::Upstream("Cloud storage unavailable".into()))?;
    let keys = store.admin_rename_keys(schema, old).await?;
    let old_prefix = file_key_prefix(schema, old);
    let new_prefix = file_key_prefix(schema, new);
    for key in &keys {
        validate_scoped_file_key(schema, old, key)?;
        let suffix = key
            .strip_prefix(&old_prefix)
            .ok_or_else(|| Error::BadRequest("Invalid bank file prefix".into()))?;
        let destination = format!("{new_prefix}{suffix}");
        cloud
            .copy(&Path::from(key.as_str()), &Path::from(destination))
            .await
            .map_err(crate::files::storage_error)?;
    }
    let result = store
        .admin_rename_bank(schema, old, new, false, Some(&keys))
        .await?;
    if let Err(error) =
        crate::files::delete_cloud_files(cloud.as_ref(), &result.moved_cloud_keys).await
    {
        tracing::warn!(%error,"Could not remove old cloud objects; bank references have switched");
    }
    Ok(result)
}

/// Repair memory-bank derived state and remove retired cloud objects.
/// # Errors
/// Propagates database or cloud errors.
pub async fn repair_bank(
    store: &PgStore,
    config: &HindsightConfig,
    schema: &Schema<'_>,
    bank: &str,
    dry: bool,
    attachments: bool,
) -> Result<BankRepair> {
    let result = store
        .admin_repair_bank(schema, bank, dry, attachments)
        .await?;
    if !result.retired_cloud_keys.is_empty() {
        let cloud = crate::files::cloud_storage(config)?
            .ok_or_else(|| Error::Upstream("Cloud storage unavailable".into()))?;
        store
            .with_bank_commit(schema, bank, async |tx| {
                let keys = PgStore::unreferenced_file_keys_in(
                    tx,
                    schema,
                    bank,
                    &result.retired_cloud_keys,
                )
                .await?;
                for key in &keys {
                    validate_scoped_file_key(schema, bank, key)?;
                }
                crate::files::delete_cloud_files(cloud.as_ref(), &keys).await
            })
            .await?;
    }
    Ok(result)
}
