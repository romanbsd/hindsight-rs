//! Exercise Hindsight's direct Rig completion path against a locally installed Ollama model.

use std::{error::Error, time::Instant};

use hs_core::config::HindsightConfig;
use hs_models::llm::{FinishReason, LlmModels};
use rig_core::completion::Reasoning;
use serde_json::{Value, json};

#[derive(schemars::JsonSchema)]
#[expect(dead_code, reason = "the type defines the smoke test's output schema")]
struct Fact {
    city: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let tag = args.next().ok_or("Usage: ollama_smoke MODEL [NUM_CTX]")?;
    let context = args.next();
    if args.next().is_some() {
        return Err("Usage: ollama_smoke MODEL [NUM_CTX]".into());
    }
    let config = HindsightConfig::from_env_vars(
        [
            ("HINDSIGHT_API_LLM_PROVIDER", "ollama"),
            ("HINDSIGHT_API_LLM_MODEL", tag.as_str()),
            ("HINDSIGHT_API_LLM_BASE_URL", "http://127.0.0.1:11434"),
        ]
        .into_iter()
        .chain(
            context
                .as_deref()
                .map(|value| ("HINDSIGHT_API_LLM_OLLAMA_NUM_CTX", value)),
        ),
    )?;
    let models = LlmModels::from_config(&config)?;
    let slot = &models.retain;
    let model = slot.model().ok_or("Ollama model is missing")?;
    let request = slot
        .request("Extract the city as JSON with one field named city. Text: Lina lives in Kyoto.")
        .temperature(0.0)
        .reasoning(Reasoning::Off)
        .max_tokens(64)
        .output_schema(schemars::schema_for!(Fact));
    let start = Instant::now();
    let response = model.call(request).await?;
    let elapsed = start.elapsed().as_secs_f64();
    let text = response.text();
    let fact = serde_json::from_str::<Value>(&text)?;
    if fact != json!({"city": "Kyoto"}) || response.finish_reason() != Some(FinishReason::Stop) {
        return Err(format!(
            "Unexpected Ollama result ({:?}): {text}",
            response.finish_reason()
        )
        .into());
    }
    let tokens = response
        .usage
        .output_tokens
        .filter(|&count| count > 0)
        .ok_or("Ollama did not report positive output token usage")?;
    println!("{tag} returned {fact} in {elapsed:.2}s (Stop, {tokens} output tokens)");
    Ok(())
}
