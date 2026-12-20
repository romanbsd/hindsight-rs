//! Administrative commands for Hindsight.

use std::{env, fs, io, process::ExitCode};

use hs_core::config::{HindsightConfig, render_config_docs};
use hs_store::Schema;

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [command] if command == "openapi" => dump_openapi(),
        [command] if command == "config-docs" => generate(false),
        [command, flag] if command == "config-docs" && flag == "--check" => generate(true),
        [command] if command == "run-db-migration" => migrate("public").await,
        [command, flag, schema] if command == "run-db-migration" && flag == "--schema" => {
            match schema.to_str() {
                Some(schema) => migrate(schema).await,
                None => Err(io::Error::other("Schema must be valid UTF-8").into()),
            }
        }
        _ => {
            eprintln!(
                "Usage: hindsight-admin openapi | config-docs [--check] | run-db-migration [--schema NAME]"
            );
            return ExitCode::FAILURE;
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hindsight-admin: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn migrate(schema: &str) -> Result<(), Box<dyn std::error::Error>> {
    let config = HindsightConfig::from_env()?;
    hs_store::run_migrations(&config, &Schema::new(schema)?).await?;
    println!("Database migrations applied for {schema}");
    Ok(())
}

fn generate(check: bool) -> Result<(), Box<dyn std::error::Error>> {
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

fn dump_openapi() -> Result<(), Box<dyn std::error::Error>> {
    serde_json::to_writer_pretty(io::stdout().lock(), hs_api::openapi())?;
    println!();
    Ok(())
}
