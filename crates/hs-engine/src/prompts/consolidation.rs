//! Verbatim consolidation prompt text.

use hs_core::prompt::PromptTemplate;

// hindsight_api/engine/consolidation/prompts.py:14
pub const DEFAULT_MISSION: &str =
    include_str!("../../../../prompts/consolidation__default_mission.txt");

// hindsight_api/engine/consolidation/prompts.py:26
pub const DEFAULT_LANGUAGE_RULE: &str =
    include_str!("../../../../prompts/consolidation__default_language_rule.txt");

// hindsight_api/engine/consolidation/prompts.py:32
pub const OBSERVATION_FIELDS: &str =
    include_str!("../../../../prompts/consolidation__observation_fields.txt");

// hindsight_api/engine/consolidation/prompts.py:42
pub const SPLIT_INPUT_SECTION: &str =
    include_str!("../../../../prompts/consolidation__split_input_section.txt");
pub const SPLIT_INPUT_SECTION_TEMPLATE: PromptTemplate = PromptTemplate::new(
    SPLIT_INPUT_SECTION,
    &[(25, "facts_text"), (66, "observations_text")],
);

// hindsight_api/engine/consolidation/prompts.py:116
pub const RULES: &str = include_str!("../../../../prompts/consolidation__rules.txt");

// hindsight_api/engine/consolidation/prompts.py:159
pub const TIME_RULE: &str = include_str!("../../../../prompts/consolidation__time_rule.txt");

// hindsight_api/engine/consolidation/prompts.py:167
pub const OUTPUT_SECTION: &str =
    include_str!("../../../../prompts/consolidation__output_section.txt");

// hindsight_api/engine/consolidation/prompts.py:223
pub const INPUT_FORMAT: &str = include_str!("../../../../prompts/consolidation__input_format.txt");

// hindsight_api/engine/consolidation/prompts.py:241
pub const SYSTEM_PROMPT: &str =
    include_str!("../../../../prompts/consolidation__system_prompt.txt");
pub const SYSTEM_PROMPT_TEMPLATE: PromptTemplate = PromptTemplate::new(
    SYSTEM_PROMPT,
    &[
        (254, "language_section"),
        (13009, "output_language_directive"),
    ],
);

// hindsight_api/engine/consolidation/consolidator.py:211
pub const DEDUP_PROMPT: &str = include_str!("../../../../prompts/consolidation__dedup_prompt.txt");
pub const DEDUP_PROMPT_TEMPLATE: PromptTemplate =
    PromptTemplate::new(DEDUP_PROMPT, &[(138, "new"), (155, "existing")]);
