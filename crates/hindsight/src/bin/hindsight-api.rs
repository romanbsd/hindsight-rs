//! Hindsight HTTP API and optional embedded operation worker.
use std::process::ExitCode;
#[tokio::main]
async fn main() -> ExitCode {
    match hindsight::run(hs_engine::ext::ExtensionSet::default()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("API startup or service failed: {error}");
            ExitCode::FAILURE
        }
    }
}
