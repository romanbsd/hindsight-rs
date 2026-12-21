//! Administrative commands for Hindsight (D-111).
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
    time::Duration,
};

use clap::{Arg, ArgAction, ArgGroup, ArgMatches, Command, value_parser};
use hs_core::{
    RequestContext,
    config::{HindsightConfig, render_config_docs},
};
use hs_engine::{
    admin,
    reembed::{ReembedOptions, reembed_schema},
    transfer::{self, MAX_TRANSFER_BYTES, TransferScope},
};
use hs_store::{PgStore, Schema};

type Result<T = ()> = anyhow::Result<T>;

fn flag(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name)
        .long(name)
        .help(help)
        .action(ArgAction::SetTrue)
}
fn option(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name).long(name).help(help).num_args(1)
}
fn schema() -> Arg {
    option("schema", "Database schema").short('s')
}
fn yes() -> Arg {
    flag("yes", "Skip confirmation").short('y')
}
fn dry() -> Arg {
    flag("dry-run", "Report changes and leave data untouched")
}
fn bank() -> Arg {
    option("bank", "Canonical bank ID").short('b')
}
fn history() -> Arg {
    flag(
        "include-history",
        "Include operation and invalidation history",
    )
}
fn path(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name)
        .help(help)
        .required(true)
        .value_parser(value_parser!(PathBuf))
}
#[allow(clippy::too_many_lines)] // Declarative inventory keeps the reference flags visible together.
fn cli() -> Command {
    Command::new("hindsight-admin")
        .about("Hindsight administration")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(Command::new("openapi").about("Print the OpenAPI document"))
        .subcommand(
            Command::new("config-docs")
                .about("Generate configuration reference")
                .arg(flag("check", "Check generated files")),
        )
        .subcommand(
            Command::new("run-db-migration")
                .about("Apply migrations")
                .arg(schema())
                .arg(
                    option("embedding-dimension", "Expected embedding dimension")
                        .value_parser(value_parser!(usize)),
                )
                .arg(flag(
                    "skip-extension-reconcile",
                    "Skip backend index reconciliation",
                )),
        )
        .subcommand(
            Command::new("worker-status")
                .about("Show processing worker tasks")
                .arg(schema()),
        )
        .subcommand(
            Command::new("decommission-worker")
                .about("Release one worker's tasks")
                .arg(schema())
                .arg(yes())
                .arg(Arg::new("worker-id").required(true)),
        )
        .subcommand(
            Command::new("decommission-workers")
                .about("Release all worker tasks")
                .arg(schema())
                .arg(yes()),
        )
        .subcommand(
            Command::new("backup")
                .about("Back up a schema in COPY ZIP format")
                .arg(schema())
                .arg(path("output", "Output ZIP path")),
        )
        .subcommand(
            Command::new("restore")
                .about("Replace schema data with a backup")
                .arg(schema())
                .arg(yes())
                .arg(path("input", "Input ZIP path")),
        )
        .subcommand(
            Command::new("repair-bank")
                .about("Repair memory bank derived state")
                .arg(schema())
                .arg(bank())
                .arg(dry())
                .arg(flag("all", "Repair every memory bank"))
                .arg(flag("attachments", "Remove unreferenced attachments"))
                .group(
                    ArgGroup::new("selection")
                        .args(["bank", "all"])
                        .required(true),
                ),
        )
        .subcommand(
            Command::new("rename-bank")
                .about("Rename a canonical bank atomically")
                .arg(schema())
                .arg(dry())
                .arg(option("from", "Current bank ID").required(true))
                .arg(option("to", "New bank ID").required(true)),
        )
        .subcommand(
            Command::new("export-bank")
                .about("Export bank data and configuration")
                .arg(schema())
                .arg(bank().required(true))
                .arg(history())
                .arg(path("output", "Output ZIP path").long("output").short('o')),
        )
        .subcommand(
            Command::new("import-bank")
                .about("Restore a portable bank archive")
                .arg(schema())
                .arg(history())
                .arg(path("archive", "Input ZIP path").long("archive").short('a'))
                .arg(option("target-bank", "Override the archived bank ID")),
        )
        .subcommand(
            Command::new("reembed")
                .about("Migrate stored embeddings to the configured model")
                .arg(schema())
                .arg(flag("all-schemas", "Re-embed all tenant schemas"))
                .arg(flag(
                    "finish",
                    "Remove the completed rollout's old-model write guard",
                ))
                .arg(
                    option("batch-size", "Rows per embedding batch")
                        .value_parser(value_parser!(usize))
                        .default_value("256"),
                )
                .arg(
                    option("concurrency", "Maximum parallel embedding batches")
                        .value_parser(value_parser!(usize))
                        .default_value("4"),
                )
                .arg(
                    option("sleep", "Seconds to sleep between waves")
                        .value_parser(value_parser!(f64))
                        .default_value("0"),
                )
                .group(
                    ArgGroup::new("selection")
                        .args(["schema", "all-schemas"])
                        .required(true),
                ),
        )
        .subcommand(
            Command::new("repair-knowledge-bank")
                .about("Repair knowledge-bank derived state")
                .arg(schema())
                .arg(dry())
                .arg(flag("all", "Repair every knowledge bank").required(true)),
        )
}
fn get<'a, T: Clone + Send + Sync + 'static>(matches: &'a ArgMatches, name: &str) -> Result<&'a T> {
    matches
        .get_one(name)
        .ok_or_else(|| anyhow::anyhow!("Missing {name}"))
}
fn str_arg<'a>(matches: &'a ArgMatches, name: &str) -> Result<&'a str> {
    Ok(get::<String>(matches, name)?.as_str())
}
fn selected(matches: &ArgMatches) -> Option<&str> {
    matches.get_one::<String>("schema").map(String::as_str)
}
fn confirm(matches: &ArgMatches, message: &str) -> Result {
    if matches.get_flag("yes") {
        return Ok(());
    }
    print!("{message} [y/N] ");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    anyhow::ensure!(
        matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
        "Aborted"
    );
    Ok(())
}
async fn schemas(
    store: &PgStore,
    config: &HindsightConfig,
    selection: Option<&str>,
) -> Result<Vec<String>> {
    if let Some(schema) = selection {
        return Ok(vec![schema.into()]);
    }
    let mut names = store.worker_schemas().await?;
    if !names.contains(&config.database_schema) {
        names.push(config.database_schema.clone());
    }
    names.sort_unstable();
    Ok(names)
}
fn scope(matches: &ArgMatches) -> TransferScope {
    TransferScope {
        history: matches.get_flag("include-history"),
        ..TransferScope::default()
    }
}
fn atomic_output(path: &Path, bytes: &[u8]) -> Result {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(bytes)?;
    temp.persist(path)?;
    Ok(())
}
fn archive_input(path: &Path) -> Result<Vec<u8>> {
    let mut file = fs::File::open(path)?;
    let max = u64::try_from(MAX_TRANSFER_BYTES)?;
    anyhow::ensure!(
        file.metadata()?.len() <= max,
        "Transfer exceeds archive size limit"
    );
    let mut data = Vec::new();
    (&mut file).take(max + 1).read_to_end(&mut data)?;
    anyhow::ensure!(
        data.len() <= MAX_TRANSFER_BYTES,
        "Transfer exceeds archive size limit"
    );
    Ok(data)
}
async fn migrate(store: &PgStore, config: &HindsightConfig, matches: &ArgMatches) -> Result {
    for name in schemas(store, config, selected(matches)).await? {
        let schema = Schema::new(&name)?;
        hs_store::run_migrations(config, &schema).await?;
        if let Some(dimension) = matches.get_one::<usize>("embedding-dimension") {
            store
                .ensure_embedding_dimension(&schema, *dimension)
                .await?;
        }
        println!("Database migrations applied for {name}");
    }
    Ok(())
}
async fn repair(store: &PgStore, config: &HindsightConfig, matches: &ArgMatches) -> Result {
    let dry = matches.get_flag("dry-run");
    let all = matches.get_flag("all");
    let mut found = false;
    let mut failures = 0;
    for name in schemas(store, config, selected(matches)).await? {
        let s = Schema::new(&name)?;
        let banks = match store.admin_bank_ids(&s).await {
            Ok(banks) => banks,
            Err(error) => {
                eprintln!("{name}: FAILED: {error}");
                failures += 1;
                continue;
            }
        };
        for bank in banks
            .iter()
            .filter(|bank| all || matches.get_one::<String>("bank") == Some(*bank))
        {
            found = true;
            match admin::repair_bank(
                store,
                config,
                &s,
                bank,
                dry,
                matches.get_flag("attachments"),
            )
            .await
            {
                Ok(result) => println!("{name}/{bank}: {}", serde_json::to_string(&result)?),
                Err(error) => {
                    eprintln!("{name}/{bank}: FAILED: {error}");
                    failures += 1;
                }
            }
        }
        if all {
            match store.admin_drop_orphan_indexes(&s, dry).await {
                Ok(removed) => println!("{name}: {removed} orphan indexes"),
                Err(error) => {
                    eprintln!("{name}: orphan-index repair FAILED: {error}");
                    failures += 1;
                }
            }
        }
    }
    anyhow::ensure!(
        failures == 0,
        "{failures} repair step(s) failed; re-run once the cause is cleared"
    );
    anyhow::ensure!(all || found, "Bank not found");
    Ok(())
}
async fn run_reembed(store: &PgStore, config: &HindsightConfig, matches: &ArgMatches) -> Result {
    let embedding = if matches.get_flag("finish") {
        None
    } else {
        Some(hs_models::embed::from_config(config).await?)
    };
    if let Some(model) = embedding.as_ref() {
        println!(
            "New embedding model: {}",
            model.describe().storage_model_id()
        );
    }
    let zone = jiff::tz::TimeZone::get(&config.default_timezone)?;
    let opts = ReembedOptions {
        batch_size: *get(matches, "batch-size")?,
        concurrency: *get(matches, "concurrency")?,
        sleep: Duration::try_from_secs_f64(*get(matches, "sleep")?)?,
    };
    for name in schemas(store, config, selected(matches)).await? {
        let result = reembed_schema(
            store,
            &Schema::new(&name)?,
            embedding.as_deref(),
            &zone,
            opts,
        )
        .await?;
        println!(
            "  {name}: {} ({} rows)",
            result.status, result.rows_embedded
        );
    }
    if embedding.is_some() {
        println!(
            "Next: restart every server with the new model, then run hindsight-admin reembed --finish."
        );
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let matches = cli().get_matches();
    let Some((cmd, matches)) = matches.subcommand() else {
        return ExitCode::FAILURE;
    };
    match Box::pin(run(cmd, matches)).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hindsight-admin: {error:#}");
            ExitCode::FAILURE
        }
    }
}

async fn import_bank(mut config: HindsightConfig, matches: &ArgMatches) -> Result {
    if let Some(schema) = selected(matches) {
        Schema::new(schema)?;
        config.database_schema = schema.into();
    }
    let path = get::<PathBuf>(matches, "archive")?.clone();
    let bytes = tokio::task::spawn_blocking(move || archive_input(&path)).await??;
    let ctx = RequestContext::internal(&config.database_schema);
    let runtime = hindsight::initialize_engine(Arc::new(config)).await?;
    let target = matches.get_one::<String>("target-bank").cloned();
    let receipt = runtime
        .engine
        .admin_import_bank(bytes, target, scope(matches), &ctx)
        .await?;
    println!("Imported bank: {}", serde_json::to_string(&receipt)?);
    Ok(())
}

#[allow(clippy::too_many_lines)] // One visible dispatch for the administrative command surface.
async fn run(cmd: &str, matches: &ArgMatches) -> Result {
    match cmd {
        "openapi" => return dump_openapi(),
        "config-docs" => return generate(matches.get_flag("check")),
        _ => {}
    }
    let config = HindsightConfig::from_env()?;
    hindsight::initialize_logging(&config)?;
    if cmd == "import-bank" {
        return Box::pin(import_bank(config, matches)).await;
    }
    let store = PgStore::connect(&config).await?;
    let default = if matches!(
        cmd,
        "worker-status" | "decommission-worker" | "decommission-workers" | "backup" | "restore"
    ) {
        "public"
    } else {
        &config.database_schema
    };
    let name = selected(matches).unwrap_or(default);
    let s = Schema::new(name)?;
    match cmd {
        "run-db-migration" => migrate(&store, &config, matches).await?,
        "worker-status" => {
            let tasks = store.admin_worker_status(&s).await?;
            if tasks.is_empty() {
                println!("No processing tasks found");
            }
            for task in tasks {
                println!(
                    "Worker: {}: {} {} (bank {}, claimed {:?})",
                    task.worker_id.as_deref().unwrap_or("unknown"),
                    task.operation_id,
                    task.operation_type,
                    task.bank_id,
                    task.claimed_at
                );
            }
        }
        "decommission-worker" | "decommission-workers" => {
            let worker = matches
                .try_get_one::<String>("worker-id")
                .ok()
                .flatten()
                .map(String::as_str);
            confirm(
                matches,
                "Release selected worker claims? Stop those workers first.",
            )?;
            let released = store.admin_decommission(&s, worker).await?;
            let total: i64 = released.iter().map(|r| r.count).sum();
            println!("Released {total} task(s)");
            for row in released {
                println!(
                    "  {}: {} task(s)",
                    row.worker_id.as_deref().unwrap_or("unknown"),
                    row.count
                );
            }
        }
        "backup" => {
            let output = get::<PathBuf>(matches, "output")?.with_extension("zip");
            let manifest = store.backup_schema(&s, &output).await?;
            println!(
                "Backed up {} rows across {} tables",
                manifest.tables.values().map(|t| t.rows).sum::<u64>(),
                manifest.tables.len()
            );
            println!("Backup saved to {}", output.display());
        }
        "restore" => {
            let input = get::<PathBuf>(matches, "input")?;
            anyhow::ensure!(input.is_file(), "File not found: {}", input.display());
            confirm(
                matches,
                "This will DELETE all existing data and replace it with the backup. Continue?",
            )?;
            let manifest = store.restore_schema(&s, input).await?;
            println!(
                "Restored {} rows across {} tables",
                manifest.tables.values().map(|t| t.rows).sum::<u64>(),
                manifest.tables.len()
            );
        }
        "repair-bank" => repair(&store, &config, matches).await?,
        "rename-bank" => {
            let old = str_arg(matches, "from")?;
            let new = str_arg(matches, "to")?;
            let result =
                admin::rename_bank(&store, &config, &s, old, new, matches.get_flag("dry-run"))
                    .await?;
            for (table, rows) in result.rows {
                println!("  {table}: {rows}");
            }
            if matches.get_flag("dry-run") {
                println!("Dry run: rolled back.");
            } else {
                println!("Renamed bank '{old}' to '{new}'");
            }
        }
        "export-bank" => {
            let bank = str_arg(matches, "bank")?;
            let path = get::<PathBuf>(matches, "output")?.clone();
            let bytes =
                transfer::admin_export_bank(&store, &config, &s, bank, scope(matches)).await?;
            let size = bytes.len();
            tokio::task::spawn_blocking(move || atomic_output(&path, &bytes)).await??;
            println!("Exported bank '{bank}' ({size} bytes)");
        }
        "reembed" => run_reembed(&store, &config, matches).await?,
        "repair-knowledge-bank" => {
            let mut failures = 0;
            for name in schemas(&store, &config, selected(matches)).await? {
                match store
                    .admin_repair_knowledge(&Schema::new(&name)?, matches.get_flag("dry-run"))
                    .await
                {
                    Ok(count) => println!("  {name}: {count} passages"),
                    Err(error) => {
                        eprintln!("  {name}: FAILED: {error}");
                        failures += 1;
                    }
                }
            }
            anyhow::ensure!(
                failures == 0,
                "{failures} schema repair(s) failed; re-run once the cause is cleared"
            );
        }
        _ => anyhow::bail!("Unknown command: {cmd}"),
    }
    Ok(())
}

fn generate(check: bool) -> Result {
    let (markdown, dotenv) = render_config_docs()?;
    for (path, content) in [
        ("docs/configuration.md", markdown),
        (".env.example", dotenv),
    ] {
        if check {
            if fs::read_to_string(path)? != content {
                return Err(io::Error::other(format!(
                    "{path} is out of date. Run hindsight-admin config-docs."
                ))
                .into());
            }
        } else {
            fs::write(path, content)?;
        }
    }
    Ok(())
}

fn dump_openapi() -> Result {
    serde_json::to_writer_pretty(io::stdout().lock(), hs_api::openapi())?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_reference_flags_and_rejects_conflicting_selectors() {
        for args in [
            vec![
                "hindsight-admin",
                "run-db-migration",
                "-s",
                "tenant",
                "--embedding-dimension",
                "256",
                "--skip-extension-reconcile",
            ],
            vec!["hindsight-admin", "decommission-worker", "worker", "-y"],
            vec!["hindsight-admin", "backup", "example.zip", "-s", "tenant"],
            vec![
                "hindsight-admin",
                "restore",
                "example.zip",
                "-s",
                "tenant",
                "-y",
            ],
            vec![
                "hindsight-admin",
                "repair-bank",
                "-b",
                "example",
                "--attachments",
                "--dry-run",
            ],
            vec![
                "hindsight-admin",
                "rename-bank",
                "--from",
                "one",
                "--to",
                "two",
            ],
            vec![
                "hindsight-admin",
                "export-bank",
                "-b",
                "example",
                "-o",
                "example.zip",
                "--include-history",
            ],
            vec![
                "hindsight-admin",
                "import-bank",
                "-a",
                "example.zip",
                "--target-bank",
                "renamed",
            ],
            vec![
                "hindsight-admin",
                "reembed",
                "--schema",
                "tenant",
                "--concurrency",
                "4",
                "--batch-size",
                "32",
                "--sleep",
                "0.01",
            ],
            vec!["hindsight-admin", "reembed", "--all-schemas", "--finish"],
            vec![
                "hindsight-admin",
                "repair-knowledge-bank",
                "--all",
                "--dry-run",
            ],
        ] {
            assert!(cli().try_get_matches_from(args.clone()).is_ok(), "{args:?}");
        }
        for args in [
            vec!["hindsight-admin", "repair-bank", "--all", "-b", "example"],
            vec!["hindsight-admin", "reembed"],
            vec![
                "hindsight-admin",
                "reembed",
                "--all-schemas",
                "--schema",
                "tenant",
            ],
            vec!["hindsight-admin", "repair-knowledge-bank"],
        ] {
            assert!(cli().try_get_matches_from(args).is_err());
        }
    }
}
