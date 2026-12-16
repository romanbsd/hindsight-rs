//! Administrative commands for Hindsight.

use std::{env, fs, io, process::ExitCode};

use hs_core::config::render_config_docs;

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let check = match args.as_slice() {
        [command] if command == "config-docs" => false,
        [command, flag] if command == "config-docs" && flag == "--check" => true,
        _ => {
            eprintln!("Usage: hindsight-admin config-docs [--check] (run from the workspace root)");
            return ExitCode::FAILURE;
        }
    };

    match generate(check) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hindsight-admin config-docs: {error}");
            ExitCode::FAILURE
        }
    }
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
