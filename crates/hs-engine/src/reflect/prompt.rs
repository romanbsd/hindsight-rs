use std::{
    borrow::Cow,
    collections::HashMap,
    fmt::Write as _,
    sync::{Arc, LazyLock, OnceLock},
};

use hs_core::{
    Result,
    config::BankProfile,
    prompt::{default_language_section, escape_for_prompt, output_language_directive},
    types::Budget,
};
use jiff::{Timestamp, tz::TimeZone};
use serde::Deserialize;
use serde_json::Value;

use super::{
    DirectiveEvidence, ReflectRequest,
    protocol::{ToolDefinition, ToolName, Turns},
};
use crate::prompts::reflect as reference;

#[derive(Deserialize)]
struct Routing {
    retrieval: String,
    steps: Vec<String>,
}

#[derive(Deserialize)]
struct Assets {
    routing: Vec<Routing>,
    depth: HashMap<String, String>,
    output: HashMap<String, String>,
    functions: Vec<ToolDefinition>,
    tools: HashMap<String, Vec<usize>>,
    directive_done: HashMap<String, ToolDefinition>,
}

// The generator and golden check validate this bundled, immutable reference data.
static ASSETS: LazyLock<Assets> = LazyLock::new(|| {
    let mut assets: Assets =
        serde_json::from_str(include_str!("../../../../prompts/reflect__pipeline.json"))
            .expect("generated reflect prompt assets");
    for tool in &mut assets.functions {
        tool.prepare().expect("generated reflect tool schema");
    }
    assets
});

// Independent feature switches mirror the tools exposed in each turn.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy)]
pub(super) struct Availability {
    pub pages: bool,
    pub observations: bool,
    pub recall: bool,
    pub expand: bool,
}

impl Availability {
    fn mask(self) -> usize {
        usize::from(self.pages)
            | usize::from(self.observations) << 1
            | usize::from(self.recall) << 2
    }
}

pub(super) struct Prompts<'a> {
    pub request: &'a ReflectRequest,
    pub profile: &'a BankProfile,
    pub directives: Vec<DirectiveEvidence>,
    pub language: Option<&'a str>,
    pub zone: &'a TimeZone,
    pub now: Timestamp,
    pub available: Availability,
    rules: OnceLock<Vec<String>>,
    identity: OnceLock<String>,
    length: OnceLock<String>,
    directive_text: OnceLock<(String, String)>,
    answer_tail: OnceLock<String>,
}

// All uncustomized variants are determined by four availability switches
// and document mode. No caller-specific directives or language enter this cache.
static STATIC_TURNS: [OnceLock<Arc<Turns>>; 32] = [const { OnceLock::new() }; 32];

impl<'a> Prompts<'a> {
    pub(super) fn new(
        request: &'a ReflectRequest,
        profile: &'a BankProfile,
        directives: Vec<DirectiveEvidence>,
        language: Option<&'a str>,
        zone: &'a TimeZone,
        now: Timestamp,
        available: Availability,
    ) -> Self {
        Self {
            request,
            profile,
            directives,
            language,
            zone,
            now,
            available,
            rules: OnceLock::new(),
            identity: OnceLock::new(),
            length: OnceLock::new(),
            directive_text: OnceLock::new(),
            answer_tail: OnceLock::new(),
        }
    }

    pub(super) fn name(&self) -> &str {
        self.profile.name.as_deref().unwrap_or("Assistant")
    }

    fn rules(&self) -> &[String] {
        self.rules.get_or_init(|| {
            self.directives
                .iter()
                .filter(|d| !d.content.is_empty())
                .map(|d| {
                    if d.name.is_empty() {
                        d.content.clone()
                    } else {
                        format!("**{}**: {}", d.name, d.content)
                    }
                })
                .collect()
        })
    }

    fn directive_text(&self) -> &(String, String) {
        self.directive_text.get_or_init(|| {
            let rules = self.rules();
            if rules.is_empty() { return (String::new(), String::new()); }
            let mut bullets = String::new();
            for (i, rule) in rules.iter().enumerate() {
                if i > 0 { bullets.push('\n'); }
                let _ = write!(bullets, "- {rule}");
            }
            (
                format!("## DIRECTIVES (MANDATORY)\nThese are hard rules you MUST follow in ALL responses:\n\n{bullets}\n\nNEVER violate these directives, even if other context suggests otherwise.\nIMPORTANT: Do NOT explain or justify how you handled directives in your answer. Just follow them silently.\n"),
                format!("\n## REMINDER: MANDATORY DIRECTIVES\nBefore responding, ensure your answer complies with ALL of these directives:\n\n{}\n\nYour response will be REJECTED if it violates any directive above.\nDo NOT include any commentary about how you handled directives - just follow them.", numbered(rules, 1)),
            )
        })
    }

    pub(super) fn directives_section(&self) -> &str {
        &self.directive_text().0
    }
    fn reminder(&self) -> &str {
        &self.directive_text().1
    }

    pub(super) fn disposition(&self, described: bool) -> String {
        let d = self.profile.disposition;
        let mut line = format!(
            "Disposition: skepticism={}, literalism={}, empathy={}",
            d.skepticism, d.literalism, d.empathy
        );
        if described && d != hs_core::types::Disposition::default() {
            let levels = ["very low", "low", "moderate", "high", "very high"];
            let descriptions = [
                [
                    "You are very trusting and tend to take information at face value.",
                    "You tend to trust information but may question obvious inconsistencies.",
                    "You have a balanced approach to information, neither too trusting nor too skeptical.",
                    "You are somewhat skeptical and often question the reliability of information.",
                    "You are highly skeptical and critically examine all information for accuracy and hidden motives.",
                ],
                [
                    "You interpret information very flexibly, reading between the lines and inferring intent.",
                    "You tend to consider context and implied meaning alongside literal statements.",
                    "You balance literal interpretation with contextual understanding.",
                    "You prefer to interpret information more literally and precisely.",
                    "You interpret information very literally and focus on exact wording and commitments.",
                ],
                [
                    "You focus primarily on facts and data, setting aside emotional context.",
                    "You consider facts first but acknowledge emotional factors exist.",
                    "You balance factual analysis with emotional understanding.",
                    "You give significant weight to emotional context and human factors.",
                    "You strongly consider the emotional state and circumstances of others when forming memories.",
                ],
            ];
            line.push_str("\nYour disposition traits:");
            for (index, (name, score)) in [
                ("Skepticism", d.skepticism),
                ("Literalism", d.literalism),
                ("Empathy", d.empathy),
            ]
            .into_iter()
            .enumerate()
            {
                let level = usize::from(score.clamp(1, 5) - 1);
                let _ = write!(
                    line,
                    "\n- {name} ({}): {}",
                    levels[level], descriptions[index][level]
                );
            }
        }
        line
    }

    fn datetime(&self) -> String {
        let zoned = self.now.to_zoned_datetime(self.zone.clone());
        let zone_name = self.zone.iana_name().unwrap_or("UTC");
        let offset = if zone_name == "UTC" {
            String::new()
        } else {
            format!(" (UTC{})", zoned.strftime("%:z"))
        };
        format!(
            "## Current Date and Time\nThe current date and time is {} {zone_name}{offset}. Every time in the tool results is in this zone.",
            zoned.strftime("%Y-%m-%d %H:%M")
        )
    }

    pub fn system(&self) -> String {
        let (head, rest) = reference::TOOLS_SYSTEM_PROMPT
            .split_once(reference::DEFAULT_ROLE)
            .expect("reference role");
        let (_, common) = rest
            .split_once("## CRITICAL RULES")
            .expect("reference rules");
        let (common, _) = common
            .split_once("## HIERARCHICAL RETRIEVAL STRATEGY")
            .expect("reference retrieval heading");
        let mut prompt = head.to_owned();
        if !self.directives.is_empty() {
            prompt.push_str(self.directives_section());
            prompt.push('\n');
        }
        prompt.push_str(
            self.profile
                .mission
                .as_deref()
                .map_or(reference::DEFAULT_ROLE, str::trim),
        );
        prompt.push_str("\n\nAnswer the user's question by reasoning over retrieved memories.\n\n");
        prompt.push_str(&default_language_section(
            if self.directives.is_empty() {
                reference::TOOLS_LANGUAGE_RULE
            } else {
                reference::TOOLS_LANGUAGE_RULE_WITH_DIRECTIVES
            },
            self.language,
        ));
        prompt.push_str("## CRITICAL RULES");
        prompt.push_str(common);
        prompt.push_str("## HIERARCHICAL RETRIEVAL STRATEGY\n");
        let routing = &ASSETS.routing[self.available.mask()];
        prompt.push_str(&routing.retrieval);
        let depth = match self.request.budget {
            Budget::Low => "low",
            Budget::Mid => "mid",
            Budget::High => "high",
        };
        let next = self.available.recall || self.available.mask().count_ones() > 1;
        let guidance = &ASSETS.depth[&format!("{depth}:{}", u8::from(next))];
        if self.available.expand && self.request.budget == Budget::High {
            prompt.push_str(&guidance.replace("- Take time to synthesize", "- Use expand() to get full context on important memories\n- Take time to synthesize"));
        } else {
            prompt.push_str(guidance);
        }
        prompt.push_str("## Workflow\n");
        let mut steps = routing.steps.clone();
        if self.available.expand {
            steps.insert(
                steps.len() - 1,
                "Use expand() if you need more context on specific memories".into(),
            );
        }
        prompt.push_str(&numbered(&steps, 1));
        prompt.push_str("\n\n");
        prompt.push_str(&ASSETS.output[&u8::from(self.request.answer_as_document).to_string()]);
        let _ = write!(prompt, "\n\n## Memory Bank: {}", self.name());
        if let Some(mission) = &self.profile.mission {
            let _ = write!(prompt, "\nMission: {mission}");
        }
        let _ = write!(prompt, "\n{}", self.disposition(true));
        if let Some(context) = self.request.context.as_deref().filter(|v| !v.is_empty()) {
            let _ = write!(prompt, "\n\n## Additional Context\n{context}");
        }
        if !self.directives.is_empty() {
            let _ = write!(prompt, "\n{}", self.reminder());
        }
        prompt
    }

    pub fn user(&self) -> String {
        let mission = self
            .profile
            .mission
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map_or_else(String::new, |v| {
                format!("\n\n## Bank mission (it governs what you search and how you answer)\n{v}")
            });
        let abstain = if self.request.abstain {
            "\n\nIf what you retrieved does not state what this asks for, answer nothing: call done with answer_found false and an empty answer. Never write an answer saying that nothing was found."
        } else {
            ""
        };
        format!(
            "{}\n\n{}{mission}{}{abstain}",
            self.datetime(),
            self.request.query,
            output_language_directive(self.language)
        )
    }

    pub fn tools(&self) -> Vec<Cow<'static, ToolDefinition>> {
        let key = format!(
            "{}:{}",
            u8::from(self.available.recall),
            u8::from(self.request.answer_as_document)
        );
        let mut tools: Vec<_> = ASSETS.tools[&key]
            .iter()
            .map(|index| &ASSETS.functions[*index])
            .filter(|tool| match tool.name {
                ToolName::SearchMentalModels | ToolName::ReadMentalModels => self.available.pages,
                ToolName::SearchObservations => self.available.observations,
                ToolName::Recall => self.available.recall,
                ToolName::Expand => self.available.expand,
                ToolName::Done => true,
            })
            .map(Cow::Borrowed)
            .collect();
        if let Some(done) = tools.last_mut() {
            let rules = self.rules();
            if !rules.is_empty() {
                *done = Cow::Owned(ASSETS.directive_done[&key].clone());
                let done = done.to_mut();
                let rules = numbered(rules, 1)
                    .lines()
                    .map(|line| format!("  {line}"))
                    .collect::<Vec<_>>()
                    .join("\n");
                done.description = done.description.replace("  1. {directive_rules}", &rules);
                substitute(&mut done.parameters, "  1. {directive_rules}", &rules);
            }
            if let Some(language) = self.language.filter(|value| !value.is_empty()) {
                let done = done.to_mut();
                done.invalidate();
                let default = " LANGUAGE: Write in the SAME language as the user's question.";
                done.description = done.description.replace(default, "");
                substitute(&mut done.parameters, default, "");
                let _ = write!(
                    done.description,
                    " LANGUAGE: Write the answer exclusively in {language}, whatever language the question and the retrieved memories are in."
                );
            }
        }
        tools
    }

    pub fn turns(&self) -> Result<Arc<Turns>> {
        if !self.rules().is_empty() || self.language.is_some_and(|lang| !lang.is_empty()) {
            return Turns::new(self.tools()).map(Arc::new);
        }
        let key = self.available.mask()
            | usize::from(self.available.expand) << 3
            | usize::from(self.request.answer_as_document) << 4;
        let cache = &STATIC_TURNS[key];
        if let Some(turns) = cache.get() {
            return Ok(turns.clone());
        }
        let turns = Arc::new(Turns::new(self.tools())?);
        let _ = cache.set(turns.clone());
        Ok(cache.get().cloned().unwrap_or(turns))
    }

    pub(super) fn length(&self) -> &str {
        self.length.get_or_init(|| {
            let limit = self.request.max_tokens;
            let target = if self.request.answer_as_document {
                format!("Aim for a complete, self-contained answer of approximately {limit} tokens. ")
            } else {
                format!(
                    "Keep the answer under {limit} tokens. Write only as much as the question needs: a simple question gets a short answer. "
                )
            };
            format!(
                "\n## Length\n{target}Finishing cleanly matters more than length: end on a complete sentence and NEVER stop mid-word, mid-list, or mid-code-fence. If you near the budget, wrap up gracefully rather than cutting off."
            )
        })
    }

    pub fn done(&self) -> String {
        let document = if self.request.answer_as_document {
            format!("\n{}", reference::DOCUMENT_SHAPE_INSTRUCTIONS)
        } else {
            String::new()
        };
        format!(
            "## Answer now\nStop retrieving. Call the `done` tool with your final answer, built from the tool results above.\nThis is the ANSWER, not a summary of it: carry over every relevant fact, date and number from the tool results, at the same depth you would write for a reader who cannot see them.\n\n## Question\n{}\n\n## Instructions\n{}{document}\n{}{}",
            self.request.query,
            reference::DONE_INSTRUCTIONS,
            self.length(),
            output_language_directive(self.language)
        )
    }

    pub fn final_system(&self) -> Result<String> {
        let role = self
            .profile
            .mission
            .as_deref()
            .map_or(reference::DEFAULT_FINAL_ROLE, str::trim);
        let base = reference::FINAL_SYSTEM_PROMPT_BASE_TEMPLATE.render(&[
            ("role_section", &escape_for_prompt(role)),
            ("grounding_boundary", reference::GROUNDING_BOUNDARY),
            ("no_ids_rule", reference::NO_IDS_IN_TEXT_RULE),
        ])?;
        let mut language = reference::FINAL_LANGUAGE_RULE.to_owned();
        if !self.directives.is_empty() {
            language.push_str(reference::FINAL_LANGUAGE_DIRECTIVES_PRECEDENCE);
        }
        let language = default_language_section(&language, self.language);
        let datetime = self.datetime();
        Ok([
            self.directives_section(),
            &base,
            &language,
            self.reminder(),
            &datetime,
        ]
        .iter()
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n"))
    }

    fn identity(&self) -> &str {
        self.identity.get_or_init(|| {
            let mut text = format!("## Memory Bank Context\nName: {}", self.name());
            if let Some(mission) = &self.profile.mission {
                let _ = write!(text, "\nMission: {mission}");
            }
            let _ = write!(text, "\n{}", self.disposition(false));
            if let Some(context) = self.request.context.as_deref().filter(|v| !v.is_empty()) {
                let _ = write!(text, "\n\n## Additional Context\n{context}");
            }
            text
        })
    }

    fn answer_tail(&self) -> &str {
        self.answer_tail.get_or_init(|| {
            format!(
                "{}\n{}{}",
                reference::FINAL_INSTRUCTIONS,
                self.length(),
                output_language_directive(self.language)
            )
        })
    }

    fn answer_prompt(&self, evidence_bytes: usize) -> String {
        let identity = self.identity();
        let bytes = identity
            .len()
            .saturating_add(evidence_bytes)
            .saturating_add(self.request.query.len())
            .saturating_add(self.answer_tail().len())
            .saturating_add(512);
        let mut prompt = String::with_capacity(bytes);
        prompt.push_str(identity);
        prompt
    }

    fn append_answer_tail(&self, prompt: &mut String, extra: &str) {
        let _ = write!(
            prompt,
            "\n\n## Question\n{}\n\n## Instructions\n{extra}{}",
            self.request.query,
            self.answer_tail()
        );
    }

    pub fn final_user(&self, blocks: &[super::history::MapEntry]) -> String {
        let mut prompt = self.answer_prompt(entries_bytes(blocks));
        if blocks.is_empty() {
            prompt.push_str("\n\n## Retrieved Data\nNo data was retrieved.");
        } else {
            prompt.push_str("\n\n## Retrieved Data (synthesize and reason from this data)\n");
            append_entries(&mut prompt, blocks);
        }
        self.append_answer_tail(&mut prompt, "");
        prompt
    }

    pub fn claims(&self, blocks: &[super::history::MapEntry]) -> String {
        let mut prompt = String::with_capacity(
            entries_bytes(blocks)
                .saturating_add(self.request.query.len())
                .saturating_add(512),
        );
        prompt.push_str("## Retrieved Data (extract relevant claims from this data)\n");
        append_entries(&mut prompt, blocks);
        let _ = write!(
            prompt,
            "\n\n## Question\n{}\n\n## Instructions\nList every claim in the retrieved data relevant to the question, one bullet per claim, each with its (mentioned_at: ...; occurred: ...; memory_ids: ...) provenance. Do not answer the question.",
            self.request.query
        );
        prompt
    }

    pub fn compress_claims(&self, claims: &[super::history::MapEntry], target: usize) -> String {
        let mut prompt = String::with_capacity(
            entries_bytes(claims)
                .saturating_add(self.request.query.len())
                .saturating_add(512),
        );
        prompt.push_str("## Retrieved Evidence (consolidate claims)\n");
        append_entries(&mut prompt, claims);
        let _ = write!(
            prompt,
            "\n\n## Question\n{}\n\n## Instructions\nMerge repeated claims and shorten wording to approximately {target} tokens. Preserve every distinct claim relevant to the question, its dates, numbers and memory IDs. Preserve conflicting accounts and their provenance so the final answer can resolve them. Return claims as bullets. Do not answer the question.",
            self.request.query
        );
        prompt
    }

    pub fn reduce(&self, claims: &[String]) -> String {
        let evidence_bytes = claims
            .iter()
            .map(|claim| claim.len().saturating_add(32))
            .fold(0, usize::saturating_add);
        let mut prompt = self.answer_prompt(evidence_bytes);
        prompt.push_str("\n\n## Retrieved Evidence (synthesize and reason from these claims)\nThe retrieved data was processed in parallel passes; each section below holds one pass's extracted claims with provenance dates and memory ids. Treat the sections as ONE evidence pool: related and conflicting claims may appear in different sections.\n");
        for (i, text) in claims.iter().enumerate() {
            if i > 0 {
                prompt.push('\n');
            }
            let _ = write!(prompt, "\n### Evidence pass {}:\n{text}", i + 1);
        }
        self.append_answer_tail(&mut prompt, "When claims about the same fact conflict, the claim with the LATEST mentioned_at date is authoritative — later statements supersede earlier ones, regardless of which section they appear in. If equally-recent claims disagree and nothing resolves them, say so explicitly rather than picking one.\n\n");
        prompt
    }
}

fn substitute(value: &mut Value, from: &str, to: &str) {
    match value {
        Value::String(text) => *text = text.replace(from, to),
        Value::Array(items) => items.iter_mut().for_each(|v| substitute(v, from, to)),
        Value::Object(fields) => fields.values_mut().for_each(|v| substitute(v, from, to)),
        _ => {}
    }
}

fn entries_bytes(entries: &[super::history::MapEntry]) -> usize {
    entries
        .iter()
        .map(|entry| entry.text().len().saturating_add(1))
        .fold(0, usize::saturating_add)
}

fn append_entries(text: &mut String, entries: &[super::history::MapEntry]) {
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            text.push('\n');
        }
        text.push_str(entry.text());
    }
}

fn numbered(lines: &[String], start: usize) -> String {
    let mut text = String::new();
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            text.push('\n');
        }
        let _ = write!(text, "{}. {line}", i + start);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflect::DirectiveEvidence;
    use serde_json::json;

    fn assert_turns_equal(fresh: &Turns, cached: &Turns) {
        let mut old = String::new();
        let mut new = String::new();
        fresh.append_declarations(&mut old);
        cached.append_declarations(&mut new);
        assert_eq!(old, new);
        for forced in [
            None,
            Some(ToolName::Recall),
            Some(ToolName::SearchMentalModels),
            Some(ToolName::Done),
        ] {
            match (fresh.turn(forced), cached.turn(forced)) {
                (Ok(a), Ok(b)) => assert_eq!(a, b),
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                _ => panic!("Cache changed tool availability"),
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "release-mode synthesis assembly scheduler benchmark"]
    async fn benchmark_synthesis_assembly_worker() {
        use hs_core::{cpu::bounded_cpu, tokens::Encoding};
        use std::{hint::black_box, time::Instant};
        let request = ReflectRequest {
            query: "How does the compiler work?".into(),
            ..Default::default()
        };
        let profile = BankProfile {
            bank_id: "bank".into(),
            name: None,
            disposition: hs_core::types::Disposition::default(),
            mission: None,
        };
        let available = Availability {
            pages: true,
            observations: true,
            recall: true,
            expand: true,
        };
        let zone = TimeZone::UTC;
        let make = || {
            Prompts::new(
                &request,
                &profile,
                Vec::new(),
                None,
                &zone,
                Timestamp::UNIX_EPOCH,
                available,
            )
        };
        let prompts = make();
        let slots = Arc::new(tokio::sync::Semaphore::new(4));
        for size in [4096, 256 * 1024, 1024 * 1024, 8 * 1024 * 1024] {
            let text = "Compiler evidence and source details. ".repeat(size / 38);
            let mut group =
                super::super::history::pack_claims(vec![text], Encoding::default(), size)
                    .unwrap()
                    .pop()
                    .unwrap();
            let expected = prompts.claims(&group.entries);
            let mut times = [Vec::new(), Vec::new()];
            let mut delays = [Vec::new(), Vec::new()];
            for trial in 0..15 {
                for index in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    let pulse = tokio::spawn(async move { start.elapsed() });
                    let prompt;
                    if index == 0 {
                        prompt = prompts.claims(&group.entries);
                    } else {
                        let request = request.clone();
                        let profile = profile.clone();
                        (group, prompt) = bounded_cpu(&slots, move || {
                            let zone = TimeZone::UTC;
                            let prompts = Prompts::new(
                                &request,
                                &profile,
                                Vec::new(),
                                None,
                                &zone,
                                Timestamp::UNIX_EPOCH,
                                available,
                            );
                            let prompt = prompts.claims(&group.entries);
                            (group, prompt)
                        })
                        .await
                        .unwrap();
                    }
                    times[index].push(start.elapsed());
                    delays[index].push(pulse.await.unwrap());
                    assert_eq!(black_box(prompt), expected);
                }
            }
            for sample in times.iter_mut().chain(&mut delays) {
                sample.sort_unstable();
            }
            println!(
                "prompt {} bytes: inline {:?}, worker {:?}, scheduler delay {:?} -> {:?}",
                expected.len(),
                times[0][7],
                times[1][7],
                delays[0][7],
                delays[1][7]
            );
        }
    }

    #[test]
    fn static_turn_cache_matches_uncached_variants_and_avoids_rebuilding() {
        let profile = BankProfile {
            bank_id: "bank".into(),
            name: None,
            disposition: hs_core::types::Disposition::default(),
            mission: None,
        };
        let mut baseline = std::time::Duration::ZERO;
        let mut cached = std::time::Duration::ZERO;
        for key in 0..32 {
            let request = ReflectRequest {
                answer_as_document: key & 16 != 0,
                ..ReflectRequest::default()
            };
            let prompts = Prompts {
                request: &request,
                profile: &profile,
                directives: Vec::new(),
                language: None,
                zone: &TimeZone::UTC,
                now: Timestamp::UNIX_EPOCH,
                available: Availability {
                    pages: key & 1 != 0,
                    observations: key & 2 != 0,
                    recall: key & 4 != 0,
                    expand: key & 8 != 0,
                },
                rules: OnceLock::new(),
                identity: OnceLock::new(),
                length: OnceLock::new(),
                directive_text: OnceLock::new(),
                answer_tail: OnceLock::new(),
            };
            let fresh = Turns::new(prompts.tools()).unwrap();
            let warm = prompts.turns().unwrap();
            assert!(Arc::ptr_eq(&warm, &prompts.turns().unwrap()));
            assert_turns_equal(&fresh, &warm);
            let start = std::time::Instant::now();
            for _ in 0..10 {
                std::hint::black_box(Turns::new(prompts.tools()).unwrap());
            }
            baseline += start.elapsed();
            let start = std::time::Instant::now();
            for _ in 0..10 {
                std::hint::black_box(prompts.turns().unwrap());
            }
            cached += start.elapsed();
        }
        println!("320 static schema/declaration preparations: fresh {baseline:?}, warm {cached:?}");
    }

    #[test]
    #[ignore = "release-mode customized schema preparation benchmark"]
    fn benchmark_customized_turns() {
        use std::time::Instant;
        let profile = BankProfile {
            bank_id: "bank".into(),
            name: None,
            disposition: hs_core::types::Disposition::default(),
            mission: None,
        };
        let request = ReflectRequest::new("compiler");
        for count in [1, 8, 32] {
            let directives = (0..count)
                .map(|i| DirectiveEvidence {
                    id: i.to_string(),
                    name: format!("Rule {i}"),
                    content: "Ground claims in retrieved memory and preserve dates. ".repeat(12),
                })
                .collect();
            let prompts = Prompts {
                request: &request,
                profile: &profile,
                directives,
                language: Some("English"),
                zone: &TimeZone::UTC,
                now: "2026-12-19T06:00:00Z".parse().unwrap(),
                available: Availability {
                    pages: true,
                    observations: true,
                    recall: true,
                    expand: true,
                },
                rules: OnceLock::new(),
                identity: OnceLock::new(),
                length: OnceLock::new(),
                directive_text: OnceLock::new(),
                answer_tail: OnceLock::new(),
            };
            let baseline =
                Turns::new_materialized(prompts.tools().into_iter().map(Cow::into_owned).collect())
                    .unwrap();
            let candidate = Turns::new(prompts.tools()).unwrap();
            assert_turns_equal(&baseline, &candidate);
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                for i in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    for _ in 0..100 {
                        let tools = prompts.tools();
                        std::hint::black_box(if i == 0 {
                            Turns::new_materialized(
                                tools.into_iter().map(Cow::into_owned).collect(),
                            )
                            .unwrap()
                        } else {
                            Turns::new(tools).unwrap()
                        });
                    }
                    times[i].push(start.elapsed());
                }
            }
            for runs in &mut times {
                runs.sort_unstable();
            }
            println!(
                "100 customized schema turns, {count} directives: materialized {:?}, prepared {:?}",
                times[0][3], times[1][3]
            );
        }
    }

    #[test]
    fn prompts_match_pinned_python() {
        let snapshots: Vec<Value> =
            serde_json::from_str(include_str!("../../../../prompts/reflect__golden.json")).unwrap();
        for case in snapshots {
            let mut profile_json = case["profile"].clone();
            profile_json["bank_id"] = json!("bank");
            let profile: BankProfile = serde_json::from_value(profile_json).unwrap();
            let directives: Vec<_> = case["directives"]
                .as_array()
                .unwrap()
                .iter()
                .map(|directive| DirectiveEvidence {
                    id: "fixture".into(),
                    name: directive["name"].as_str().unwrap().into(),
                    content: directive["content"].as_str().unwrap().into(),
                })
                .collect();
            let request = ReflectRequest {
                query: case["query"].as_str().unwrap().into(),
                context: Some(case["context"].as_str().unwrap().into()),
                budget: serde_json::from_value(case["budget"].clone()).unwrap(),
                answer_as_document: case["document"].as_bool().unwrap(),
                ..ReflectRequest::default()
            };
            let mask = case["mask"].as_u64().unwrap();
            let prompts = Prompts {
                request: &request,
                profile: &profile,
                directives: directives.clone(),
                language: case["language"].as_str(),
                zone: &TimeZone::UTC,
                now: "2026-12-19T06:00:00Z".parse().unwrap(),
                available: Availability {
                    pages: mask & 1 != 0,
                    observations: mask & 2 != 0,
                    recall: mask & 4 != 0,
                    expand: case["expand"].as_bool().unwrap(),
                },
                rules: OnceLock::new(),
                identity: OnceLock::new(),
                length: OnceLock::new(),
                directive_text: OnceLock::new(),
                answer_tail: OnceLock::new(),
            };
            assert_eq!(
                serde_json::to_value(prompts.tools()).unwrap(),
                case["functions"],
                "tool definitions differ for mask {mask}"
            );
            let prepared = prompts.tools();
            let mut uncached = prepared.clone();
            for tool in &mut uncached {
                tool.to_mut().invalidate();
            }
            let fresh = Turns::new(prepared).unwrap();
            let cached = prompts.turns().unwrap();
            assert_turns_equal(&fresh, &cached);
            if !directives.is_empty() || prompts.language.is_some() {
                assert!(!Arc::ptr_eq(&cached, &prompts.turns().unwrap()));
            }
            assert_turns_equal(&Turns::new(uncached).unwrap(), &cached);
            for (name, actual) in [
                ("system", prompts.system()),
                ("user", prompts.user()),
                ("done", prompts.done()),
                ("final_system", prompts.final_system().unwrap()),
            ] {
                let expected = case[name]
                    .as_str()
                    .unwrap()
                    .replace("{current_datetime_section}", &prompts.datetime());
                if expected != actual {
                    let offset = expected
                        .chars()
                        .zip(actual.chars())
                        .take_while(|(a, b)| a == b)
                        .count();
                    let expected_tail: String = expected
                        .chars()
                        .skip(offset.saturating_sub(40))
                        .take(200)
                        .collect();
                    let actual_tail: String = actual
                        .chars()
                        .skip(offset.saturating_sub(40))
                        .take(200)
                        .collect();
                    panic!(
                        "{name} for mask {mask} differs at character {offset}: expected {expected_tail:?}; actual {actual_tail:?}"
                    );
                }
            }
        }
    }
}
