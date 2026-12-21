//! Hindsight memory engine.

pub mod admin;
pub mod consolidation;
pub mod documents;
mod engine;
pub mod ext;
pub mod files;
pub mod knowledge;
mod llm_health;
mod provider_health;
pub mod reembed;
pub mod sessions;
mod telemetry;
pub mod transfer;
pub use llm_health::LlmOperationHealth;
pub mod audit;
pub mod mental_models;
pub mod prompts;
pub mod recall;
pub mod reflect;
pub mod retain;
mod trigram;
pub mod worker;

pub use engine::MemoryEngine;

#[cfg(test)]
mod tests {
    use super::prompts::reflect::{FINAL_SYSTEM_PROMPT, FINAL_SYSTEM_PROMPT_TEMPLATE};

    #[test]
    fn generated_prompt_offsets_match_the_reference_asset() {
        let replacement = "前 {current_datetime_section}";
        let rendered = FINAL_SYSTEM_PROMPT_TEMPLATE
            .render(&[("current_datetime_section", replacement)])
            .unwrap();
        assert_eq!(
            rendered,
            FINAL_SYSTEM_PROMPT.replace("{current_datetime_section}", replacement)
        );
    }
}
