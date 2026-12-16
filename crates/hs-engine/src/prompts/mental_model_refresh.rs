//! Verbatim mental model refresh prompt text.

use hs_core::prompt::PromptTemplate;

// hindsight_api/engine/reflect/prompts.py:1370
pub const STRUCTURED_DELTA_SYSTEM_PROMPT: &str =
    include_str!("../../../../prompts/mental_model_refresh__structured_delta_system_prompt.txt");

// hindsight_api/engine/reflect/prompts.py:1864
pub const STRUCTURED_RETRACTION_SYSTEM_PROMPT: &str = include_str!(
    "../../../../prompts/mental_model_refresh__structured_retraction_system_prompt.txt"
);

// hindsight_api/engine/reflect/prompts.py:2023
pub const DELTA_SYSTEM_PROMPT: &str =
    include_str!("../../../../prompts/mental_model_refresh__delta_system_prompt.txt");

// hindsight_api/engine/reflect/prompts.py:1661
pub const DELTA_REFRESH_CONTEXT: &str =
    include_str!("../../../../prompts/mental_model_refresh__delta_refresh_context.txt");
pub const DELTA_REFRESH_CONTEXT_TEMPLATE: PromptTemplate =
    PromptTemplate::new(DELTA_REFRESH_CONTEXT, &[(35, "name")]);

// hindsight_api/engine/reflect/prompts.py:1661
pub const FULL_REFRESH_CONTEXT: &str =
    include_str!("../../../../prompts/mental_model_refresh__full_refresh_context.txt");
pub const FULL_REFRESH_CONTEXT_TEMPLATE: PromptTemplate =
    PromptTemplate::new(FULL_REFRESH_CONTEXT, &[(35, "name")]);
