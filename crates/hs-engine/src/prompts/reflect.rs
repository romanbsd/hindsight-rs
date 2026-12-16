//! Verbatim reflect prompt text.

use hs_core::prompt::PromptTemplate;

// hindsight_api/engine/reflect/prompts.py:31
pub const DEFAULT_ROLE: &str = include_str!("../../../../prompts/reflect__default_role.txt");

// hindsight_api/engine/reflect/prompts.py:32
pub const DEFAULT_FINAL_ROLE: &str =
    include_str!("../../../../prompts/reflect__default_final_role.txt");

// hindsight_api/engine/reflect/prompts.py:138
pub const TOOLS_LANGUAGE_RULE: &str =
    include_str!("../../../../prompts/reflect__tools_language_rule.txt");

// hindsight_api/engine/reflect/prompts.py:146
pub const TOOLS_LANGUAGE_RULE_WITH_DIRECTIVES: &str =
    include_str!("../../../../prompts/reflect__tools_language_rule_with_directives.txt");

// hindsight_api/engine/reflect/prompts.py:240
pub const CODE_IS_STATE: &str = include_str!("../../../../prompts/reflect__code_is_state.txt");

// hindsight_api/engine/reflect/prompts.py:736
pub const GROUNDING_BOUNDARY: &str =
    include_str!("../../../../prompts/reflect__grounding_boundary.txt");

// hindsight_api/engine/reflect/prompts.py:755
pub const NO_IDS_IN_TEXT_RULE: &str =
    include_str!("../../../../prompts/reflect__no_ids_in_text_rule.txt");

// hindsight_api/engine/reflect/prompts.py:762
pub const SYNTHESIS_INSTRUCTIONS: &str =
    include_str!("../../../../prompts/reflect__synthesis_instructions.txt");

// hindsight_api/engine/reflect/prompts.py:772
pub const FINAL_INSTRUCTIONS: &str =
    include_str!("../../../../prompts/reflect__final_instructions.txt");

// hindsight_api/engine/reflect/prompts.py:779
pub const DONE_INSTRUCTIONS: &str =
    include_str!("../../../../prompts/reflect__done_instructions.txt");

// hindsight_api/engine/reflect/prompts.py:1061
pub const DOCUMENT_SHAPE_INSTRUCTIONS: &str =
    include_str!("../../../../prompts/reflect__document_shape_instructions.txt");

// hindsight_api/engine/reflect/prompts.py:1109
pub const ROUND_SEARCH_QUERY_SYSTEM_PROMPT: &str =
    include_str!("../../../../prompts/reflect__round_search_query_system_prompt.txt");

// hindsight_api/engine/reflect/prompts.py:1126
pub const CLAIMS_SYSTEM_PROMPT: &str =
    include_str!("../../../../prompts/reflect__claims_system_prompt.txt");

// hindsight_api/engine/reflect/prompts.py:1207
pub const FINAL_SYSTEM_PROMPT_BASE: &str =
    include_str!("../../../../prompts/reflect__final_system_prompt_base.txt");
pub const FINAL_SYSTEM_PROMPT_BASE_TEMPLATE: PromptTemplate = PromptTemplate::new(
    FINAL_SYSTEM_PROMPT_BASE,
    &[
        (120, "role_section"),
        (506, "grounding_boundary"),
        (1209, "no_ids_rule"),
    ],
);

// hindsight_api/engine/reflect/prompts.py:1253
pub const FINAL_LANGUAGE_RULE: &str =
    include_str!("../../../../prompts/reflect__final_language_rule.txt");

// hindsight_api/engine/reflect/prompts.py:1258
pub const FINAL_LANGUAGE_DIRECTIVES_PRECEDENCE: &str =
    include_str!("../../../../prompts/reflect__final_language_directives_precedence.txt");

// hindsight_api/engine/reflect/prompts.py:1314
pub const ABSTAIN_ANSWER_HEAD: &str =
    include_str!("../../../../prompts/reflect__abstain_answer_head.txt");

// hindsight_api/engine/reflect/prompts.py:1319
pub const ABSTAIN_ANSWER_DECIDE: &str =
    include_str!("../../../../prompts/reflect__abstain_answer_decide.txt");

// hindsight_api/engine/reflect/prompts.py:1324
pub const ABSTAIN_ANSWER_SETTLED: &str =
    include_str!("../../../../prompts/reflect__abstain_answer_settled.txt");

// hindsight_api/engine/reflect/prompts.py:1327
pub const ABSTAIN_ANSWER_TAIL: &str =
    include_str!("../../../../prompts/reflect__abstain_answer_tail.txt");

// hindsight_api/engine/reflect/prompts.py:247
pub const TOOLS_SYSTEM_PROMPT: &str =
    include_str!("../../../../prompts/reflect__tools_system_prompt.txt");

// hindsight_api/engine/reflect/prompts.py:1264
pub const FINAL_SYSTEM_PROMPT: &str =
    include_str!("../../../../prompts/reflect__final_system_prompt.txt");
pub const FINAL_SYSTEM_PROMPT_TEMPLATE: PromptTemplate =
    PromptTemplate::new(FINAL_SYSTEM_PROMPT, &[(2488, "current_datetime_section")]);
