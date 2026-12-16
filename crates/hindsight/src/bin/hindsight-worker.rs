//! Storage startup for the Hindsight service entry point.

use std::process::ExitCode;

#[tokio::main]
async fn main() -> ExitCode {
    match hindsight::initialize_storage().await {
        Ok(store) => {
            store.pool().close().await;
            eprintln!("Storage initialized. The service runtime is not implemented yet.");
        }
        Err(error) => eprintln!("Storage startup failed: {error}"),
    }
    ExitCode::FAILURE
}
