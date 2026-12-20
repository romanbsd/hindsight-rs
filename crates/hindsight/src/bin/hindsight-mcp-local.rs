//! Single-bank MCP over stdin and stdout. Diagnostics go to stderr.
use hs_core::{Error, Result, config::HindsightConfig};
use std::{process::ExitCode, sync::Arc};
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> ExitCode {
    match Box::pin(run()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Local MCP failed: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<()> {
    let config = Arc::new(HindsightConfig::from_env()?);
    let mut arguments = std::env::args().skip(1);
    let bank = match arguments.next().as_deref() {
        Some("--bank-id") => arguments
            .next()
            .ok_or_else(|| Error::BadRequest("--bank-id requires a value".into()))?,
        Some("--help" | "-h") => {
            println!("Usage: hindsight-mcp-local [--bank-id BANK_ID]");
            return Ok(());
        }
        None => config.mcp_default_bank_id.clone(),
        Some(_) => {
            return Err(Error::BadRequest(
                "Usage: hindsight-mcp-local [--bank-id BANK_ID]".into(),
            ));
        }
    };
    if arguments.next().is_some() || bank.is_empty() || bank.contains('\0') {
        return Err(Error::BadRequest("Invalid local MCP arguments".into()));
    }
    let hindsight::ServiceRuntime {
        state,
        store,
        worker,
    } = hindsight::initialize_service(config, false).await?;
    let shutdown = CancellationToken::new();
    let stdio = hs_api::mcp::serve_stdio(state.clone(), bank);
    hindsight::supervise_service(&state, &store, worker, shutdown, stdio).await
}
