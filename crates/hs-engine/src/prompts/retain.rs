//! Verbatim retain prompt text.

use hs_core::prompt::PromptTemplate;

// hindsight_api/engine/retain/fact_extraction.py:1194
pub const DEFAULT_LANGUAGE_RULE: &str =
    include_str!("../../../../prompts/retain__default_language_rule.txt");

// hindsight_api/engine/retain/fact_extraction.py:1202
pub const LANGUAGE_REMINDER: &str =
    include_str!("../../../../prompts/retain__language_reminder.txt");

// hindsight_api/engine/retain/fact_extraction.py:1208
pub const CUSTOM_INSTRUCTIONS_REMINDER: &str =
    include_str!("../../../../prompts/retain__custom_instructions_reminder.txt");

// hindsight_api/engine/retain/fact_extraction.py:1216
pub const ENTITIES_SECTION: &str = include_str!("../../../../prompts/retain__entities_section.txt");

// hindsight_api/engine/retain/fact_extraction.py:1230
pub const VERBATIM_ENTITIES_RULE: &str =
    include_str!("../../../../prompts/retain__verbatim_entities_rule.txt");

// hindsight_api/engine/retain/fact_extraction.py:1238
pub const SOURCE_SECTION: &str = include_str!("../../../../prompts/retain__source_section.txt");

// hindsight_api/engine/retain/fact_extraction.py:1262
pub const BASE_FACT_EXTRACTION_PROMPT: &str =
    include_str!("../../../../prompts/retain__base_fact_extraction_prompt.txt");
pub const BASE_FACT_EXTRACTION_PROMPT_TEMPLATE: PromptTemplate = PromptTemplate::new(
    BASE_FACT_EXTRACTION_PROMPT,
    &[
        (101, "language_section"),
        (119, "retain_mission_section"),
        (143, "extraction_guidelines"),
        (6411, "entities_section"),
        (6429, "examples"),
    ],
);

// hindsight_api/engine/retain/fact_extraction.py:1323
pub const CONCISE_GUIDELINES: &str =
    include_str!("../../../../prompts/retain__concise_guidelines.txt");

// hindsight_api/engine/retain/fact_extraction.py:1347
pub const CONCISE_EXAMPLES: &str = include_str!("../../../../prompts/retain__concise_examples.txt");

// hindsight_api/engine/retain/fact_extraction.py:1390
pub const CONCISE_FACT_EXTRACTION_PROMPT: &str =
    include_str!("../../../../prompts/retain__concise_fact_extraction_prompt.txt");
pub const CONCISE_FACT_EXTRACTION_PROMPT_TEMPLATE: PromptTemplate = PromptTemplate::new(
    CONCISE_FACT_EXTRACTION_PROMPT,
    &[(101, "language_section"), (119, "retain_mission_section")],
);

// hindsight_api/engine/retain/fact_extraction.py:1399
pub const CUSTOM_FACT_EXTRACTION_PROMPT: &str =
    include_str!("../../../../prompts/retain__custom_fact_extraction_prompt.txt");
pub const CUSTOM_FACT_EXTRACTION_PROMPT_TEMPLATE: PromptTemplate = PromptTemplate::new(
    CUSTOM_FACT_EXTRACTION_PROMPT,
    &[
        (101, "language_section"),
        (119, "retain_mission_section"),
        (143, "custom_instructions"),
    ],
);

// hindsight_api/engine/retain/fact_extraction.py:1408
pub const VERBATIM_GUIDELINES: &str =
    include_str!("../../../../prompts/retain__verbatim_guidelines.txt");
pub const VERBATIM_GUIDELINES_TEMPLATE: PromptTemplate =
    PromptTemplate::new(VERBATIM_GUIDELINES, &[(698, "verbatim_entities_rule")]);

// hindsight_api/engine/retain/fact_extraction.py:1421
pub const VERBATIM_FACT_EXTRACTION_PROMPT: &str =
    include_str!("../../../../prompts/retain__verbatim_fact_extraction_prompt.txt");
pub const VERBATIM_FACT_EXTRACTION_PROMPT_TEMPLATE: PromptTemplate = PromptTemplate::new(
    VERBATIM_FACT_EXTRACTION_PROMPT,
    &[(101, "language_section"), (119, "retain_mission_section")],
);

// hindsight_api/engine/retain/fact_extraction.py:1430
pub const VERBOSE_ENTITIES_SECTION: &str =
    include_str!("../../../../prompts/retain__verbose_entities_section.txt");

// hindsight_api/engine/retain/fact_extraction.py:1448
pub const VERBOSE_FACT_EXTRACTION_PROMPT: &str =
    include_str!("../../../../prompts/retain__verbose_fact_extraction_prompt.txt");
pub const VERBOSE_FACT_EXTRACTION_PROMPT_TEMPLATE: PromptTemplate = PromptTemplate::new(
    VERBOSE_FACT_EXTRACTION_PROMPT,
    &[(103, "language_section"), (121, "retain_mission_section")],
);

// hindsight_api/engine/retain/fact_extraction.py:1566
pub const CAUSAL_RELATIONSHIPS_SECTION: &str =
    include_str!("../../../../prompts/retain__causal_relationships_section.txt");

// hindsight_api/engine/retain/fact_extraction.py:1733
pub const OPTIONAL_DIMENSIONS_SECTION: &str =
    include_str!("../../../../prompts/retain__optional_dimensions_section.txt");
