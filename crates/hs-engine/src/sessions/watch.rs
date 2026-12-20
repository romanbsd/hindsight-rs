//! Session watcher state and deterministic moment rules.
use super::{FileChange, MessageRole, SessionMessage, arguments};
use hs_store::sessions::SessionTurn;
use jiff::Timestamp;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use std::{
    collections::{BTreeMap, HashSet},
    sync::LazyLock,
};

pub(super) const QUESTION: &str = include_str!("question.txt");
const CUT_MARK: &str = " [… shortened by the watcher, not by the agent]";
const REQUEST_FILE_SEP: &str = "\n\n(next file my request points to)\n";
static REQUEST_FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\w./~-]+\.(?:md|txt|ya?ml|json|toml)\b").expect("constant regex")
});
static OWN_NOTE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"Hindsight thought #\d+:").expect("constant regex"));
static WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z_][a-z0-9_]{2,}|\d+(?:\.\d+)?").expect("constant regex"));
static REQUEST_WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{L}\p{N}][\w'-]*").expect("constant regex"));
static SLASH_OR_URL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|\s)/[\w:.-]+|https?://\S+").expect("constant regex"));
static REF_ID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:\s+(?:in|from))?\s*[(\[]?\s*REF-ID:?\s*[\w:.-]+[)\]]?").expect("constant regex")
});
static NO_PROBLEM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)no longer holds|replaces? (?:the|that|this) (?:recorded )?(?:rule|decision)|(?:is being )?followed by your|follows? (?:your|the) (?:request|decision|rule)|cannot (?:tell|determine)|does not contradict|no conflict|nothing (?:conflicts|to flag)|^\s*(?:nothing in memory|i (?:do not|don't) have any)|memory (?:holds|has) nothing").expect("constant regex")
});
static INSTRUCTIONS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:JOB|CLAUDE|AGENTS|SKILL)\.md\b").expect("constant regex")
});
static CONFLICT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:violat\w*|break\w*|fails?|but|instead|mandates|contradict\w*|against)\b")
        .expect("constant regex")
});

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Trigger {
    Request,
    Work,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct Pending {
    pub trigger: Trigger,
    pub text: String,
    pub seq: i64,
    pub from_seq: i64,
    pub at: String,
}
impl Default for Pending {
    fn default() -> Self {
        Self {
            trigger: Trigger::Request,
            text: String::new(),
            seq: 0,
            from_seq: 0,
            at: String::new(),
        }
    }
}
#[derive(Default, Debug, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct WatchState {
    pub recent: Vec<String>,
    pub tools: BTreeMap<String, (String, Value)>,
    pub pending: Option<Pending>,
    pub goal: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_check: Option<Pending>,
    pub earlier_goals: Vec<String>,
    pub files: Vec<FileChange>,
    pub sent: Vec<String>,
    pub sent_memories: Vec<String>,
    pub judged: Vec<String>,
    pub set_aside: Vec<i32>,
    pub found_wrong: Vec<i32>,
    #[serde(skip)]
    pub request_file: String,
    pub batch: Vec<String>,
    pub batch_from: i64,
    pub batch_actions: usize,
    pub batch_ready: bool,
    pub inherited: bool,
}

pub(super) fn clip(text: &str, n: usize) -> String {
    if let Some((i, _)) = text.char_indices().nth(n) {
        format!("{}{CUT_MARK}", &text[..i])
    } else {
        text.to_owned()
    }
}
pub(super) fn chars(text: &str, n: usize) -> &str {
    &text[..text.char_indices().nth(n).map_or(text.len(), |(i, _)| i)]
}
fn tail(text: &str, n: usize) -> &str {
    let mut iter = text.char_indices().rev();
    &text[iter.nth(n.saturating_sub(1)).map_or(0, |(i, _)| i)..]
}
pub(super) fn push_kept<T>(items: &mut Vec<T>, item: T, max: usize) {
    items.push(item);
    if items.len() > max {
        items.drain(..items.len() - max);
    }
}

impl WatchState {
    fn reset_batch(&mut self) {
        self.batch.clear();
        self.batch_ready = false;
        self.batch_actions = 0;
    }
    fn own_note(&self, text: &str) -> bool {
        OWN_NOTE.is_match(text)
            || self
                .sent
                .iter()
                .any(|s| s.chars().count() >= 40 && text.contains(chars(s, 80)))
    }
    fn remember(&mut self, line: String) {
        push_kept(&mut self.recent, line, 12);
    }
    fn request(&mut self, text: &str, seq: i64, at: Timestamp) -> Option<(Pending, &'static str)> {
        if self.own_note(text) || text.starts_with('<') {
            return None;
        }
        self.remember(format!("the user asked: {}", clip(text, 200)));
        if !self.goal.is_empty() {
            push_kept(&mut self.earlier_goals, clip(&self.goal, 1000), 2);
        }
        self.goal = clip(text, 4000);
        self.request_file.clear();
        self.reset_batch();
        self.pending
            .replace(Pending {
                trigger: Trigger::Request,
                text: self.goal.clone(),
                seq,
                from_seq: seq,
                at: at.to_string(),
            })
            .map(|p| {
                let reason = if p.trigger == Trigger::Request {
                    "replaced by a newer request"
                } else {
                    "a new request came first"
                };
                (p, reason)
            })
    }
    pub fn end(&mut self) -> Option<(Pending, &'static str)> {
        self.reset_batch();
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.trigger == Trigger::Work)
        {
            self.pending
                .take()
                .map(|p| (p, "the turn ended before it was checked"))
        } else {
            None
        }
    }
    fn work(&mut self, line: String, seq: i64, at: Timestamp) {
        self.remember(line.clone());
        if let Some(p) = self.pending.as_mut().filter(|p| p.trigger == Trigger::Work) {
            tail(&format!("{}\n{line}", p.text), 6000).clone_into(&mut p.text);
            p.seq = seq;
            return;
        }
        if self.batch.is_empty() {
            self.batch_from = seq;
        }
        self.batch.push(line);
        // Bound the aggregate context even while waiting for a request heads-up.
        let mut bytes = self.batch.iter().map(String::len).sum::<usize>();
        while bytes > 24_000 && self.batch.len() > 1 {
            bytes -= self.batch.remove(0).len();
        }
        if self.pending.is_none() && (self.batch_ready || self.batch_actions >= 5) {
            self.pending = Some(Pending {
                trigger: Trigger::Work,
                text: tail(&self.batch.join("\n"), 6000).into(),
                seq,
                from_seq: self.batch_from.max(1),
                at: at.to_string(),
            });
            self.reset_batch();
        }
    }
    pub fn read(
        &mut self,
        m: &SessionMessage,
        turn: Option<&SessionTurn>,
        seq: i64,
        at: Timestamp,
    ) -> Option<(Pending, &'static str)> {
        let text = turn.map_or("", |t| t.content.as_str());
        match m.role {
            MessageRole::User if !text.trim().is_empty() => return self.request(text, seq, at),
            MessageRole::Assistant => {
                if !text.trim().is_empty() {
                    self.batch_ready |= text.chars().count() >= 60;
                    self.work(format!("agent said: {}", clip(text, 1500)), seq, at);
                }
                for call in m.tool_calls.iter().flatten() {
                    let args = arguments(&call.function.arguments);
                    if self.tools.len() >= 64
                        && let Some(id) = self.tools.keys().next().cloned()
                    {
                        self.tools.remove(&id);
                    }
                    self.tools
                        .insert(call.id.clone(), (call.function.name.clone(), args.clone()));
                    self.batch_actions = self.batch_actions.saturating_add(1);
                    self.work(
                        format!(
                            "agent called {}: {}",
                            call.function.name,
                            clip(&args.to_string(), 600)
                        ),
                        seq,
                        at,
                    );
                }
            }
            MessageRole::Tool => {
                let (tool, args) = self
                    .tools
                    .remove(m.tool_call_id.as_deref().unwrap_or_default())
                    .unwrap_or_default();
                let path = REQUEST_FILE
                    .find_iter(&self.goal)
                    .map(|m| m.as_str())
                    .find(|path| {
                        args.as_object().is_some_and(|args| {
                            args.values().filter_map(Value::as_str).any(|v| {
                                v.contains(path)
                                    || v.contains(path.rsplit('/').next().unwrap_or(path))
                            })
                        })
                    });
                if let Some(path) = path.filter(|_| !m.is_error) {
                    let mut blocks = self
                        .request_file
                        .split(REQUEST_FILE_SEP)
                        .filter(|b| !b.is_empty())
                        .map(str::to_owned)
                        .collect::<Vec<_>>();
                    let heading = format!("{path}:\n");
                    let read = format!("{heading}{}", chars(text, 8000));
                    if let Some(block) = blocks.iter_mut().find(|b| b.starts_with(&heading)) {
                        if read.len() > block.len() {
                            *block = read;
                        }
                    } else if blocks.iter().map(String::len).sum::<usize>() + read.len() <= 24000 {
                        blocks.push(read);
                    }
                    self.request_file = blocks.join(REQUEST_FILE_SEP);
                }
                if self.own_note(text) {
                    self.remember("the agent was given the watcher's note".into());
                } else if m.is_error {
                    self.batch_ready = true;
                    self.work(
                        format!(
                            "{} failed: {}",
                            if tool.is_empty() { "a tool" } else { &tool },
                            tail(text, 300)
                        ),
                        seq,
                        at,
                    );
                }
            }
            _ => {}
        }
        None
    }
    pub fn skip_reason(&mut self, p: &Pending) -> Option<&'static str> {
        if p.trigger == Trigger::Request
            && REQUEST_WORD
                .find_iter(&SLASH_OR_URL.replace_all(&p.text, " "))
                .count()
                < 5
        {
            return Some("request names no work");
        }
        if p.text.trim().is_empty() {
            return Some("nothing to judge");
        }
        // Python's JSON dumps adds a space between array entries and escapes
        // non-ASCII. Preserve its stable keys for session interchange.
        let trigger = if p.trigger == Trigger::Request {
            "request"
        } else {
            "work"
        };
        let raw = json!(p.text.trim()).to_string();
        let mut ascii = String::new();
        for c in raw.chars() {
            if c.is_ascii() {
                ascii.push(c);
            } else {
                use std::fmt::Write;
                for code in c.encode_utf16(&mut [0; 2]) {
                    let _ = write!(ascii, "\\u{code:04x}");
                }
            }
        }
        let key = format!("{:x}", Sha1::digest(format!("[\"{trigger}\", {ascii}]")));
        if self.judged.contains(&key) {
            return Some("already judged");
        }
        push_kept(&mut self.judged, key, 200);
        None
    }
    pub fn situation(&self, p: &Pending, aside: &[String]) -> String {
        let mut parts = vec![format!(
            "MY REQUEST:\n{}",
            chars(
                if self.goal.is_empty() {
                    &p.text
                } else {
                    &self.goal
                },
                3000
            )
        )];
        if p.trigger != Trigger::Request {
            if let Some(last) = p.text.trim().lines().last() {
                parts.insert(0, format!("MY LATEST STEP:\n{last}"));
            }
            if !self.earlier_goals.is_empty() {
                parts.insert(
                    0,
                    format!(
                        "EARLIER IN THIS SESSION I ASKED (still part of my request):\n{}",
                        self.earlier_goals.join("\n")
                    ),
                );
            }
            parts.push(format!("WHAT I DID SINCE THE LAST CHECK:\n{}", p.text));
            if !self.recent.is_empty() {
                parts.push(format!(
                    "MY RECENT STEPS:\n{}",
                    self.recent[self.recent.len().saturating_sub(8)..].join("\n")
                ));
            }
            if !self.files.is_empty() {
                parts.push(format!(
                    "FILES I CHANGED SO FAR: {}",
                    self.files
                        .iter()
                        .take(40)
                        .map(|f| format!("{} (+{} -{})", f.path, f.added, f.removed))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
        if !self.request_file.is_empty() {
            parts.push(format!("THE FILE MY REQUEST POINTS TO (its rules are part of my request and are current: where memory says otherwise, the file wins and memory is out of date):\n{}",self.request_file));
        }
        if !self.sent.is_empty() {
            parts.push(format!("ALREADY TOLD ME:\n{}", self.sent.join("\n")));
        }
        if !aside.is_empty() {
            parts.push(format!(
                "I SET THESE ASIDE OR ALREADY DID THEM (never raise them again):\n{}",
                aside.join("\n")
            ));
        }
        parts.join("\n\n")
    }
    pub fn record_note(&mut self, text: &str, ids: &[String]) {
        push_kept(&mut self.sent, text.trim().to_owned(), 100);
        for id in ids {
            if !self.sent_memories.contains(id) {
                push_kept(&mut self.sent_memories, id.clone(), 300);
            }
        }
    }
}
pub(super) fn clean_answer(text: &str) -> String {
    let text = REF_ID.replace_all(text, "").trim().to_owned();
    if NO_PROBLEM.is_match(&text) || (INSTRUCTIONS.is_match(&text) && !CONFLICT.is_match(&text)) {
        String::new()
    } else {
        text
    }
}
fn words(text: &str) -> HashSet<String> {
    WORD.find_iter(&text.to_lowercase())
        .map(|m| m.as_str().to_owned())
        .collect()
}
pub(super) fn rewords(text: &str, earlier: &str, share: f64) -> bool {
    let w = words(text);
    #[allow(clippy::cast_precision_loss)]
    {
        !w.is_empty() && (w.intersection(&words(earlier)).count() as f64) >= share * w.len() as f64
    }
}
pub(super) fn repeat_reason(
    state: &WatchState,
    text: &str,
    ids: &[String],
    aside: &[String],
    recent: &[String],
    spent: &[String],
    stuck: bool,
) -> Option<&'static str> {
    if state.sent.iter().any(|s| s == text.trim()) {
        Some("same_words")
    } else if !ids.is_empty()
        && ids.iter().all(|i| state.sent_memories.contains(i))
        && (!stuck || state.sent.iter().any(|s| rewords(text, s, 0.7)))
    {
        Some("same_memories")
    } else if aside.iter().any(|s| rewords(text, s, 0.7))
        || spent.iter().any(|s| rewords(text, s, 0.5))
    {
        Some("set_aside")
    } else if recent.iter().filter(|s| rewords(text, s, 0.7)).count() > 1 {
        Some("recent")
    } else {
        None
    }
}
pub(super) fn moment_record(p: &Pending, outcome: &str, now: Timestamp) -> Value {
    let mut lines = p.text.trim().lines().peekable();
    let label = if p.trigger == Trigger::Request {
        p.text.trim()
    } else {
        let last_say = p.text.lines().rfind(|l| l.starts_with("agent said: "));
        last_say.or_else(|| lines.next_back()).unwrap_or("")
    };
    let steps = if p.trigger == Trigger::Request {
        1
    } else {
        p.text
            .lines()
            .filter(|l| {
                l.starts_with("agent called ")
                    || l.starts_with("agent said: ")
                    || l.contains(" failed: ")
            })
            .count()
    };
    json!({"at":now,"seen_at":p.at.parse::<Timestamp>().ok(),"started_at":null,"trigger":p.trigger,"moment":chars(label,200),"turn_seq":p.seq,"from_seq":p.from_seq,"outcome":outcome,"steps":steps,"ms":null,"thought_number":null,"repeat_reason":null,"repeat_of":null,"thought":null})
}

pub(super) fn quote_score(sentence: &str, like: &str) -> Option<i32> {
    let want = words(like);
    let words = words(sentence);
    let shared = words.intersection(&want).count();
    let foreign = words
        .difference(&want)
        .filter(|w| w.starts_with(|c: char| c.is_ascii_digit()))
        .count();
    (shared > 0).then(|| {
        i32::try_from(shared)
            .unwrap_or(i32::MAX)
            .saturating_sub(2_i32.saturating_mul(i32::try_from(foreign).unwrap_or(i32::MAX)))
    })
}
fn readable(text: &str) -> String {
    if let Ok(Value::Array(messages)) = serde_json::from_str::<Value>(text) {
        return messages
            .iter()
            .filter_map(|m| m["content"].as_str())
            .collect::<Vec<_>>()
            .join("\n");
    }
    text.lines()
        .map(|line| {
            serde_json::from_str::<Value>(line)
                .ok()
                .and_then(|v| v["content"].as_str().map(str::to_owned))
                .unwrap_or_else(|| line.into())
        })
        .collect::<Vec<_>>()
        .join("\n")
}
pub(super) fn best_sentence(chunk: &str, like: &str, context: &str) -> Option<(String, i32)> {
    let text = readable(chunk);
    let seen = words(context);
    let mut best = None;
    for sentence in text.split_inclusive(['.', '!', '?', '\n']).map(str::trim) {
        if !(20..=300).contains(&sentence.chars().count()) {
            continue;
        }
        let ws = words(sentence);
        if !seen.is_empty()
            && ws.intersection(&seen).count().saturating_mul(5) >= ws.len().saturating_mul(4)
        {
            continue;
        }
        if let Some(score) = quote_score(sentence, like)
            && best.as_ref().is_none_or(|(_, old)| score >= *old)
        {
            best = Some((sentence.into(), score));
        }
    }
    best
}
