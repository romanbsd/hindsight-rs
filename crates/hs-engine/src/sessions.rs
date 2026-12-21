//! Live conversation sessions and durable watcher/save operations.
mod watch;

use crate::{
    MemoryEngine,
    reflect::{FactsInclude, ReflectInclude, ReflectRequest, ToolCallsInclude},
    retain::{Content, RetainItem, TimestampArg, UpdateMode},
};
use hs_core::{
    Error, QueuedAuthorization, RequestContext, Result,
    config::{HindsightConfig, ObservationScopes},
    prompt::sanitize_text,
    types::{AsyncOperation, FactType},
};
use hs_models::decide::{
    DecisionModel, DecisionOperation, DecisionQuestion, Instructions, Question,
};
use hs_store::{
    NewOperation, PgStore, PgTx, Schema,
    sessions::{
        SessionListFilter, SessionRow, SessionSearch, SessionSettings, SessionTurn, TurnRole,
    },
};
use jiff::Timestamp;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    sync::LazyLock,
    time::{Duration, Instant},
};
use uuid::Uuid;
use watch::{Pending, Trigger, WatchState};

const SAVE_CONTEXT: &str = "conversation between a user and an assistant: user turns are the user's words and decisions, assistant turns are the assistant's. When an assistant turn says something is done or works, record it as the assistant's claim, not as an established fact.";
const SYNC: &str = "session_sync";

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    User,
    Assistant,
    Tool,
    System,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}
#[derive(Clone, Debug, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ToolArguments {
    Text(String),
    Object(BTreeMap<String, Value>),
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ToolFunction {
    pub name: String,
    pub arguments: ToolArguments,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default)]
    pub kind: ToolKind,
    pub function: ToolFunction,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolKind {
    #[default]
    Function,
}
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelCall {
    id: Option<String>,
    model: Option<String>,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
}
#[derive(Clone, Debug, Deserialize)]
pub struct SessionMessage {
    pub id: String,
    pub role: MessageRole,
    pub content: Option<MessageContent>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub is_error: bool,
    pub model_call: Option<ModelCall>,
    pub timestamp: Option<String>,
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SessionOptions {
    document_id: Option<String>,
    document: Option<bool>,
    thoughts: Option<bool>,
    drop_saved_turns: Option<bool>,
    index_tool_output: Option<bool>,
    tags: Option<Vec<String>>,
    context: Option<String>,
    strategy: Option<String>,
    observation_scopes: Option<ObservationScopes>,
    metadata: Option<BTreeMap<String, String>>,
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SessionUpdate {
    document: Option<bool>,
    thoughts: Option<bool>,
    drop_saved_turns: Option<bool>,
    index_tool_output: Option<bool>,
}
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct FileChange {
    pub path: String,
    #[serde(default)]
    pub added: u64,
    #[serde(default)]
    pub removed: u64,
}
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SessionState {
    pub files: Option<Vec<FileChange>>,
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SessionAppend {
    pub messages: Vec<SessionMessage>,
    pub state: Option<SessionState>,
    pub turn_end: bool,
    pub acked_thought: Option<i32>,
    pub session: Option<SessionOptions>,
}

impl SessionOptions {
    fn apply(&self, settings: &mut SessionSettings) {
        SessionUpdate {
            document: self.document,
            thoughts: self.thoughts,
            drop_saved_turns: self.drop_saved_turns,
            index_tool_output: self.index_tool_output,
        }
        .apply(settings);
        if let Some(x) = &self.tags {
            settings.tags = Some(x.iter().cloned().map(sanitize_text).collect());
        }
        if let Some(x) = &self.context {
            settings.context = Some(sanitize_text(x.clone()));
        }
        if let Some(x) = &self.strategy {
            settings.strategy = Some(sanitize_text(x.clone()));
        }
        if let Some(x) = &self.observation_scopes {
            settings.observation_scopes = Some(x.clone());
        }
    }
}
impl SessionUpdate {
    fn apply(&self, s: &mut SessionSettings) {
        s.document = self.document.unwrap_or(s.document);
        s.thoughts = self.thoughts.unwrap_or(s.thoughts);
        s.drop_saved_turns = self.drop_saved_turns.unwrap_or(s.drop_saved_turns);
        s.index_tool_output = self.index_tool_output.unwrap_or(s.index_tool_output);
    }
}
fn defaults(config: &HindsightConfig) -> SessionSettings {
    SessionSettings {
        document: config.session_document,
        thoughts: config.session_thoughts,
        drop_saved_turns: config.session_drop_saved_turns,
        index_tool_output: config.session_index_tool_output,
        ..Default::default()
    }
}
fn absent() -> Error {
    Error::NotFound("Session not found".into())
}
fn empty_response() -> Value {
    json!({"thoughts":[],"checking":false})
}
fn validate_string(s: &str, min: usize, max: usize, name: &str) -> Result<()> {
    let len = s.chars().count();
    if len < min || len > max || s.contains('\0') {
        return Err(Error::BadRequest(format!(
            "Invalid {name} length or NUL character"
        )));
    }
    Ok(())
}
fn validate_append(id: &str, r: &SessionAppend) -> Result<()> {
    validate_string(id, 1, 256, "session_id")?;
    if id == "search" {
        return Err(Error::BadRequest(
            "'search' is reserved; pick another session id".into(),
        ));
    }
    if r.messages.len() > 500 || r.acked_thought.is_some_and(|a| a < 0) {
        return Err(Error::BadRequest(
            "Invalid session messages or acknowledgement".into(),
        ));
    }
    if let Some(opts) = &r.session {
        for (text, max, key) in [
            (&opts.document_id, 512, "document_id"),
            (&opts.context, 2000, "context"),
            (&opts.strategy, 256, "strategy"),
        ] {
            if let Some(text) = text {
                validate_string(text, 0, max, key)?;
            }
        }
    }
    if let Some(files) = r.state.as_ref().and_then(|s| s.files.as_ref()) {
        if files.len() > 500 {
            return Err(Error::BadRequest("Too many session files".into()));
        }
        for f in files {
            validate_string(&f.path, 1, 1024, "path")?;
        }
    }
    for m in &r.messages {
        validate_string(&m.id, 1, 256, "message id")?;
        if let Some(id) = &m.tool_call_id {
            validate_string(id, 0, 256, "tool_call_id")?;
        }
        for c in m.tool_calls.iter().flatten() {
            validate_string(&c.id, 1, 256, "tool call id")?;
            validate_string(&c.function.name, 0, 256, "tool name")?;
        }
        if let Some(model) = &m.model_call {
            for text in [&model.id, &model.model].into_iter().flatten() {
                validate_string(text, 0, 256, "model call")?;
            }
        }
    }
    Ok(())
}
fn sanitize_json(value: &mut Value) {
    match value {
        Value::String(s) => *s = sanitize_text(std::mem::take(s)),
        Value::Array(a) => a.iter_mut().for_each(sanitize_json),
        Value::Object(m) => {
            let prev = std::mem::take(m);
            for (k, mut v) in prev {
                sanitize_json(&mut v);
                m.insert(sanitize_text(k), v);
            }
        }
        _ => {}
    }
}
fn arguments(raw: &ToolArguments) -> Value {
    let mut args = match raw {
        ToolArguments::Object(o) => json!(o),
        ToolArguments::Text(s) => serde_json::from_str::<Value>(s)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({"arguments":watch::chars(s,100_000)})),
    };
    sanitize_json(&mut args);
    args
}
fn turn_of(m: &SessionMessage, seq: i64, at: Timestamp) -> Result<Option<SessionTurn>> {
    let role = match m.role {
        MessageRole::User => TurnRole::User,
        MessageRole::Assistant => TurnRole::Assistant,
        MessageRole::Tool => TurnRole::Tool,
        MessageRole::System => return Ok(None),
    };
    let text = match &m.content {
        Some(MessageContent::Text(s)) => s.clone(),
        Some(MessageContent::Parts(parts)) => parts
            .iter()
            .filter(|p| p.kind == "text")
            .filter_map(|p| p.text.as_deref())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        None => String::new(),
    };
    let content = sanitize_text(watch::chars(&text, 100_000).to_owned());
    let at = m
        .timestamp
        .as_deref()
        .map(|s| hs_core::time::parse_iso(s, &jiff::tz::TimeZone::UTC))
        .transpose()?
        .map_or(at, |t| t.min(at));
    let mut data = match role {
        TurnRole::Assistant => {
            json!({"tool_calls":m.tool_calls.as_deref().unwrap_or_default(),"model_call":m.model_call})
        }
        TurnRole::Tool => {
            json!({"tool_call_id":m.tool_call_id.as_deref().unwrap_or_default(),"is_error":m.is_error})
        }
        TurnRole::User => json!({}),
    };
    sanitize_json(&mut data);
    Ok(Some(SessionTurn {
        role,
        seq,
        id: m.id.clone(),
        at,
        content,
        data,
    }))
}
fn read_watch(row: &SessionRow) -> Result<WatchState> {
    let mut state: WatchState =
        serde_json::from_value(row.watch_state.clone()).map_err(anyhow::Error::from)?;
    state.request_file = row.request_file.clone().unwrap_or_default();
    Ok(state)
}
fn write_watch(row: &mut SessionRow, state: &WatchState) -> Result<()> {
    row.request_file = (!state.request_file.is_empty()).then(|| state.request_file.clone());
    row.watch_state = serde_json::to_value(state).map_err(anyhow::Error::from)?;
    Ok(())
}
fn due(row: &SessionRow, config: &HindsightConfig) -> bool {
    i64::from(row.turns_since_save) >= config.session_save_every_turns.max(1)
        || row.header.last_seq.saturating_sub(row.header.saved_seq) >= 600
}
fn after_ms(at: Timestamp, ms: i64) -> Result<Timestamp> {
    at.checked_add(Duration::from_millis(u64::try_from(ms.max(0)).unwrap_or(0)))
        .map_err(|_| Error::BadRequest("Session timer outside timestamp range".into()))
}
fn sync_task(bank: &str, row: &SessionRow, ctx: &RequestContext) -> Result<NewOperation> {
    let id = Uuid::new_v4();
    Ok(NewOperation {
        id,
        operation_type: SYNC.into(),
        serialization_key: Some(format!("session:{}", row.header.session_id)),
        payload: QueuedAuthorization::attach(
            ctx,
            json!({"type":SYNC,"bank_id":bank,"operation_id":id,"session_id":row.header.session_id,"session_created_at":row.header.created_at}),
        )?,
    })
}
async fn queue_if_needed(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    row: &SessionRow,
    config: &HindsightConfig,
    ctx: &RequestContext,
) -> Result<()> {
    let pending = row.header.settings.thoughts
        && (row.header.pending_since.is_some() || row.header.checking_since.is_some());
    if pending || (row.header.settings.document && row.header.last_seq > row.header.saved_seq) {
        PgStore::queue_session_sync_in(
            tx,
            s,
            bank,
            &row.header.session_id,
            &sync_task(bank, row, ctx)?,
            pending || due(row, config),
        )
        .await?;
    }
    Ok(())
}
async fn poll_in(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    row: &mut SessionRow,
    ack: Option<i32>,
    now: Timestamp,
) -> Result<Value> {
    row.header.acked_thought = row.header.acked_thought.max(ack.unwrap_or(0));
    let thoughts = PgStore::session_deliver_notes(
        tx,
        s,
        bank,
        &row.header.session_id,
        row.header.acked_thought,
        now,
    )
    .await?;
    Ok(json!({"thoughts":thoughts,"checking":row.header.checking(now)}))
}
fn note_seq(note: &Value) -> Result<i32> {
    note["seq"]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .ok_or_else(|| Error::Conflict("Invalid stored session thought".into()))
}
async fn record(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    row: &mut SessionRow,
    record: &Value,
    thought: Option<(i32, i32, &Value)>,
) -> Result<()> {
    let outcome = record["outcome"].as_str().unwrap_or("error").to_owned();
    let count = row.header.outcomes.entry(outcome).or_default();
    *count = count.saturating_add(1);
    PgStore::record_session_moment(
        tx,
        s,
        bank,
        &row.header.session_id,
        Timestamp::now(),
        record,
        thought,
    )
    .await
}

static CREDIT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:From Hindsight memory \(live session |Hindsight thought )(?P<n>#\d+(?:\s*(?:/|,|and)\s*#\d+)*)[^\n]*?\*\*|From Hindsight memory \(live session (?P<old>#\d+[^)]*)\)").expect("constant regex")
});
static DISMISS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:Hindsight note \(live session |🧠 Hindsight thoughts? |^\s*>?\s*(?:[-*]\s+|\d+\.\s+)?Hindsight thoughts? )(?P<n>#\d+(?:\s*(?:/|,|and)\s*#\d+)*)(?:\)|\s*[—–:-])?").expect("constant regex")
});
static NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"#(\d+)").expect("constant regex"));
fn feedback(text: &str) -> HashMap<i32, Value> {
    let mut out = HashMap::new();
    for line in text.lines() {
        for m in CREDIT.captures_iter(line) {
            let numbers = m.name("n").or_else(|| m.name("old"));
            let rest = m
                .get(0)
                .map_or("", |m| &line[m.end()..])
                .trim_matches([' ', ',', '—', ':', '*', '-']);
            for number in numbers
                .into_iter()
                .flat_map(|n| NUMBER.captures_iter(n.as_str()))
                .filter_map(|c| c[1].parse().ok())
            {
                out.insert(
                    number,
                    json!({"verdict":"used","reason":watch::chars(rest,1000)}),
                );
            }
        }
        for m in DISMISS.captures_iter(line) {
            let rest = m
                .get(0)
                .map_or("", |m| &line[m.end()..])
                .trim_matches([' ', ',', '—', ':', '*', '-']);
            let lower = rest.to_lowercase();
            let (verdict, reason) = [
                "outdated",
                "wrong",
                "already had it",
                "already done",
                "all clear",
                "no change",
            ]
            .iter()
            .find_map(|word| {
                lower.find(word).map(|i| {
                    let v = match *word {
                        "outdated" | "wrong" => "outdated",
                        "already had it" | "already done" => "known",
                        _ => "all_clear",
                    };
                    (
                        v,
                        rest.get(i + word.len()..)
                            .unwrap_or(rest)
                            .trim_matches([' ', ':', ';', '.', '—']),
                    )
                })
            })
            .unwrap_or(("all_clear", rest));
            for number in NUMBER
                .captures_iter(&m["n"])
                .filter_map(|c| c[1].parse().ok())
            {
                out.entry(number).or_insert_with(
                    || json!({"verdict":verdict,"reason":watch::chars(reason,1000)}),
                );
            }
        }
    }
    out
}
async fn apply_feedback(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    row: &mut SessionRow,
    state: &mut WatchState,
    feedback: &HashMap<i32, Value>,
) -> Result<()> {
    if feedback.is_empty() {
        return Ok(());
    }
    let numbers = feedback.keys().copied().collect::<Vec<_>>();
    let mut updates = Vec::new();
    for note in
        PgStore::session_feedback_notes(tx, s, bank, &row.header.session_id, &numbers).await?
    {
        let Some(number) = note["number"].as_i64().and_then(|n| i32::try_from(n).ok()) else {
            continue;
        };
        let Some(fb) = feedback.get(&number) else {
            continue;
        };
        let before = note["feedback"]["verdict"].as_str();
        if before == Some("used") {
            continue;
        }
        let verdict = fb["verdict"].as_str().unwrap_or("all_clear");
        if let Some(before) = before {
            let n = row.header.verdicts.entry(before.into()).or_default();
            *n = n.saturating_sub(1).max(0);
        }
        let n = row.header.verdicts.entry(verdict.into()).or_default();
        *n = n.saturating_add(1);
        if verdict == "used" {
            state.set_aside.retain(|n| *n != number);
            state.found_wrong.retain(|n| *n != number);
        } else {
            if before.is_none() {
                watch::push_kept(&mut state.set_aside, number, 20);
            }
            if verdict == "outdated" && !state.found_wrong.contains(&number) {
                watch::push_kept(&mut state.found_wrong, number, 20);
            }
        }
        updates.push(json!({"seq":note_seq(&note)?,"feedback":fb}));
    }
    PgStore::session_feedback_update(tx, s, bank, &row.header.session_id, &updates).await?;

    Ok(())
}

impl MemoryEngine {
    async fn session_access(
        &self,
        bank: &str,
        operation: &str,
        write: bool,
        ctx: &RequestContext,
    ) -> Result<RequestContext> {
        if !self.config.enable_sessions {
            return Err(Error::NotFound(
                "Sessions are not enabled on this server".into(),
            ));
        }
        let mut ctx = self.context(ctx);
        ctx.check_cancelled()?;
        let schema = self.schema(&ctx)?;
        if self.validator().is_some()
            && !ctx
                .resolved_access
                .as_ref()
                .is_some_and(|a| a.covers(&ctx, schema.as_str(), bank, operation))
        {
            let creates = operation == "append_session"
                && self.store.get_bank_identity(&schema, bank).await?.is_none();
            self.authorize_bank(bank, operation, write, creates, &mut ctx)
                .await?;
        }
        if ctx.has_tag_scope() {
            return Err(Error::Forbidden(
                "Tag-scoped callers cannot use sessions".into(),
            ));
        }
        Ok(ctx)
    }
    /// Append idempotent messages and return the unacknowledged watcher thoughts.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    #[allow(clippy::too_many_lines)] // One transaction coordinates deduplication, watcher state, turns and acknowledgement.
    pub async fn append_session(
        &self,
        bank: &str,
        id: &str,
        request: SessionAppend,
        ctx: &RequestContext,
    ) -> Result<Value> {
        validate_append(id, &request)?;
        let ctx = self
            .session_access(bank, "append_session", true, ctx)
            .await?;
        let s = self.schema(&ctx)?;
        let poll = request.messages.is_empty()
            && !request.turn_end
            && request.session.is_none()
            && request.state.is_none();
        if poll {
            if let Some(reply) = self
                .store
                .session_poll_read(&s, bank, id, request.acked_thought)
                .await?
            {
                return Ok(reply);
            }
            return self
                .store
                .with_bank_commit(&s, bank, async |tx| {
                    let Some(mut row) = PgStore::session_in(tx, &s, bank, id, true).await? else {
                        return Ok(empty_response());
                    };
                    let now = row.db_now;
                    let out = poll_in(tx, &s, bank, &mut row, request.acked_thought, now).await?;
                    PgStore::session_ack_in(tx, &s, bank, id, row.header.acked_thought).await?;
                    Ok(out)
                })
                .await;
        }
        // Resolve defaults outside the write lock. Existing session settings
        // stay fixed unless the append supplies an explicit override.
        let config = self.resolver.resolve(bank, &ctx).await?;
        let (response, created) = self
            .store
            .with_bank_commit(&s, bank, async |tx| {
                let mut created = None;
                let mut row = if let Some(row) = PgStore::session_in(tx, &s, bank, id, true).await?
                {
                    row
                } else {
                    let mut settings = defaults(&config);
                    if let Some(opts) = &request.session {
                        opts.apply(&mut settings);
                    }
                    let doc = request
                        .session
                        .as_ref()
                        .and_then(|s| s.document_id.as_deref())
                        .filter(|d| !d.is_empty())
                        .map_or_else(|| format!("session:{id}"), str::to_owned);
                    created = self
                        .store
                        .create_session_in(tx, &s, bank, id, &doc, &settings)
                        .await?;
                    PgStore::session_in(tx, &s, bank, id, true)
                        .await?
                        .ok_or_else(absent)?
                };
                let now = row.db_now;
                if let Some(opts) = &request.session {
                    opts.apply(&mut row.header.settings);
                    if let Some(metadata) = &opts.metadata {
                        row.header.metadata.extend(metadata.iter().map(|(k, v)| {
                            (sanitize_text(k.clone()), json!(sanitize_text(v.clone())))
                        }));
                    }
                }
                let mut state = read_watch(&row)?;
                let ids = request
                    .messages
                    .iter()
                    .map(|m| m.id.clone())
                    .collect::<Vec<_>>();
                let mut seen = PgStore::session_stored_ids(tx, &s, bank, id, &ids).await?;
                let mut turns = Vec::new();
                let mut fresh = 0_i32;
                let mut verdicts = HashMap::new();
                for m in &request.messages {
                    if !seen.insert(m.id.clone()) {
                        continue;
                    }
                    let seq = row.header.last_seq.checked_add(1).ok_or_else(|| {
                        Error::BadRequest("Session sequence exceeded limit".into())
                    })?;
                    let turn = turn_of(m, seq, now)?;
                    if turn.is_some() {
                        row.header.last_seq = seq;
                    }
                    if row.header.settings.thoughts
                        && let Some((p, why)) =
                            state.read(m, turn.as_ref(), row.header.last_seq, now)
                    {
                        record(
                            tx,
                            &s,
                            bank,
                            &mut row,
                            &watch::moment_record(&p, &format!("not checked: {why}"), now),
                            None,
                        )
                        .await?;
                    }
                    if let Some(t) = turn {
                        if t.role == TurnRole::Assistant {
                            for (n, fb) in feedback(&t.content) {
                                if !verdicts.contains_key(&n) || fb["verdict"] == "used" {
                                    verdicts.insert(n, fb);
                                }
                            }
                        }
                        turns.push(t);
                    }
                    fresh = fresh.saturating_add(1);
                }
                PgStore::append_session_turns(
                    tx,
                    &s,
                    bank,
                    id,
                    &turns,
                    row.header.settings.index_tool_output,
                )
                .await?;
                if let Some(files) = request.state.and_then(|s| s.files)
                    && row.header.settings.thoughts
                {
                    state.files = files.into_iter().take(200).collect();
                }
                if request.turn_end {
                    let last = if let Some(m) = request.messages.last() {
                        Some(m.id.clone())
                    } else {
                        PgStore::session_message_id(tx, &s, bank, id, row.header.last_seq)
                            .await?
                            .or_else(|| row.last_turn_end.clone())
                    };
                    if last != row.last_turn_end {
                        row.last_turn_end = last;
                        row.turns_since_save = row.turns_since_save.saturating_add(1);
                        if row.header.settings.thoughts
                            && let Some((p, why)) = state.end()
                        {
                            record(
                                tx,
                                &s,
                                bank,
                                &mut row,
                                &watch::moment_record(&p, &format!("not checked: {why}"), now),
                                None,
                            )
                            .await?;
                        }
                    }
                }
                if fresh > 0 {
                    row.header.last_event_at = Some(now);
                }
                row.header.message_count = row.header.message_count.saturating_add(fresh);
                apply_feedback(tx, &s, bank, &mut row, &mut state, &verdicts).await?;
                if row.header.settings.thoughts
                    && !state.inherited
                    && state.goal.chars().count() >= 40
                {
                    state.inherited = true;
                    let (aside, wrong) =
                        PgStore::session_inherited_notes(tx, &s, bank, id, &state.goal).await?;
                    for n in aside.into_iter().chain(wrong.iter().copied()) {
                        if !state.set_aside.contains(&n) {
                            watch::push_kept(&mut state.set_aside, n, 20);
                        }
                    }
                    for n in wrong {
                        if !state.found_wrong.contains(&n) {
                            watch::push_kept(&mut state.found_wrong, n, 20);
                        }
                    }
                }
                row.header.pending_since = state
                    .pending
                    .as_ref()
                    .map(|_| row.header.pending_since.unwrap_or(now));
                write_watch(&mut row, &state)?;
                let out = poll_in(tx, &s, bank, &mut row, request.acked_thought, now).await?;
                PgStore::update_session_in(tx, &s, bank, &row, true).await?;
                queue_if_needed(tx, &s, bank, &row, &config, &ctx).await?;
                Ok((out, created))
            })
            .await?;
        self.apply_default_bank_resources(bank, created, &ctx).await;
        Ok(response)
    }

    /// Read a session summary, watcher context and retained thought log.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    pub async fn get_session(&self, bank: &str, id: &str, ctx: &RequestContext) -> Result<Value> {
        let ctx = self.session_access(bank, "get_session", false, ctx).await?;
        self.store
            .session_details(
                &self.schema(&ctx)?,
                bank,
                id,
                self.config.session_save_every_turns,
            )
            .await?
            .ok_or_else(absent)
    }
    /// List bank sessions matching the paging and time filters.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    pub async fn list_sessions(
        &self,
        bank: &str,
        filter: SessionListFilter,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .session_access(bank, "list_sessions", false, ctx)
            .await?;
        let s = self.schema(&ctx)?;
        if self.store.get_bank_identity(&s, bank).await?.is_none() {
            return Err(Error::NotFound("Bank not found".into()));
        }
        if filter.limit < 0 || filter.offset < 0 {
            return Err(Error::BadRequest("Invalid session pagination".into()));
        }
        self.store
            .list_sessions(
                &s,
                bank,
                &SessionListFilter {
                    limit: filter.limit.min(500),
                    ..filter
                },
            )
            .await
    }
    /// Search the bank’s stored session turns without embeddings.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    pub async fn search_sessions(
        &self,
        bank: &str,
        filter: SessionSearch,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .session_access(bank, "search_sessions", false, ctx)
            .await?;
        let s = self.schema(&ctx)?;
        if self.store.get_bank_identity(&s, bank).await?.is_none() {
            return Err(Error::NotFound("Bank not found".into()));
        }
        validate_string(&filter.query, 1, 2000, "q")?;
        if filter.limit < 1 || filter.role == Some(TurnRole::Tool) {
            return Err(Error::BadRequest("Invalid session search".into()));
        }
        self.store
            .search_session_turns(
                &s,
                bank,
                &SessionSearch {
                    limit: filter.limit.min(100),
                    ..filter
                },
            )
            .await
    }
    /// Read consecutive session turns in their original order.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    pub async fn read_session_turns(
        &self,
        bank: &str,
        id: &str,
        from: i64,
        to: Option<i64>,
        limit: i64,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self.session_access(bank, "get_session", false, ctx).await?;
        let s = self.schema(&ctx)?;
        if from < 1 || to.is_some_and(|n| n < 1) || limit < 1 {
            return Err(Error::BadRequest("Invalid session turn range".into()));
        }
        if !self.store.session_exists(&s, bank, id).await? {
            return Err(absent());
        }
        let limit = limit.min(1000);
        let mut turns = self
            .store
            .session_turns(&s, bank, id, from, to, limit + 1)
            .await?;
        let more = i64::try_from(turns.len()).unwrap_or(i64::MAX) > limit;
        turns.truncate(usize::try_from(limit).unwrap_or(0));
        Ok(json!({"items":turns.iter().map(SessionTurn::wire).collect::<Vec<_>>(),"more":more}))
    }
    /// Patch only the supplied session flags and wake a newly enabled save.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    pub async fn update_session(
        &self,
        bank: &str,
        id: &str,
        request: SessionUpdate,
        ctx: &RequestContext,
    ) -> Result<Value> {
        let ctx = self
            .session_access(bank, "update_session", true, ctx)
            .await?;
        let s = self.schema(&ctx)?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        self.store
            .with_bank_commit(&s, bank, async |tx| {
                let mut row = PgStore::session_in(tx, &s, bank, id, true)
                    .await?
                    .ok_or_else(absent)?;
                request.apply(&mut row.header.settings);
                PgStore::update_session_in(tx, &s, bank, &row, true).await?;
                queue_if_needed(tx, &s, bank, &row, &config, &ctx).await?;
                Ok(row.header.summary(row.db_now))
            })
            .await
    }
    /// Remove a session and its details while preserving the saved document.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    pub async fn delete_session(&self, bank: &str, id: &str, ctx: &RequestContext) -> Result<()> {
        let ctx = self
            .session_access(bank, "delete_session", true, ctx)
            .await?;
        if self
            .store
            .delete_session(&self.schema(&ctx)?, bank, id)
            .await?
        {
            Ok(())
        } else {
            Err(absent())
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
struct SavePlan {
    to_seq: i64,
    operation_id: Uuid,
}
#[derive(Clone)]
struct SyncTarget {
    id: String,
    created_at: Option<Timestamp>,
}
impl SyncTarget {
    fn matches(&self, row: &SessionRow) -> bool {
        self.created_at.is_none_or(|t| t == row.header.created_at)
    }
}
enum CheckWork {
    Nothing,
    Waiting(Timestamp),
    Skipped,
    Run(Pending, Box<WatchState>, String, Timestamp),
}

impl MemoryEngine {
    /// Execute a durable watcher/save operation, returning its next wake time.
    ///
    /// # Errors
    /// Returns validation, cancellation, or PostgreSQL errors.
    pub async fn run_session_sync(
        &self,
        bank: &str,
        op: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<Option<Timestamp>> {
        if op.operation_type != SYNC || op.bank_id != bank {
            return Err(Error::BadRequest("Invalid session sync operation".into()));
        }
        if !self.config.enable_sessions {
            return Ok(None);
        }
        let payload = op
            .task_payload
            .as_ref()
            .ok_or_else(|| Error::BadRequest("Session sync payload missing".into()))?;
        let id = payload["session_id"]
            .as_str()
            .ok_or_else(|| Error::BadRequest("Session ID missing".into()))?;
        let target = SyncTarget {
            id: id.to_owned(),
            created_at: payload["session_created_at"]
                .as_str()
                .map(str::parse)
                .transpose()
                .map_err(anyhow::Error::from)?,
        };
        let ctx = QueuedAuthorization::worker_context(Some(payload), ctx, op.operation_id, true)?;
        let config = self.resolver.resolve(bank, &ctx).await?;
        let mut check_wake = None;
        for _ in 0..4 {
            match self
                .take_session_check(bank, &target, &config, &ctx)
                .await?
            {
                CheckWork::Nothing => {
                    check_wake = None;
                    break;
                }
                CheckWork::Waiting(at) => {
                    check_wake = Some(at);
                    break;
                }
                CheckWork::Skipped => {}
                CheckWork::Run(p, state, document, created) => {
                    self.check_session_moment(bank, &target, created, &p, &state, &document, &ctx)
                        .await?;
                }
            }
            check_wake = Some(Timestamp::now());
        }
        let save = self.save_session(bank, &target, &config, &ctx).await?;
        Ok(check_wake.into_iter().chain(save).min())
    }
    async fn take_session_check(
        &self,
        bank: &str,
        target: &SyncTarget,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<CheckWork> {
        let s = self.schema(ctx)?;
        self.store
            .with_bank_commit(&s, bank, async |tx| {
                PgStore::require_worker_claim_in(tx, &s, bank, ctx.worker_claim.as_ref()).await?;
                let Some(mut row) = PgStore::session_in(tx, &s, bank, &target.id, true)
                    .await?
                    .filter(|r| target.matches(r))
                else {
                    return Ok(CheckWork::Nothing);
                };
                if !row.header.settings.thoughts {
                    return Ok(CheckWork::Nothing);
                }
                let now = row.db_now;
                let mut state = read_watch(&row)?;
                if state.active_check.is_none() {
                    if let (Some(pending), Some(event)) =
                        (row.header.pending_since, row.header.last_event_at)
                    {
                        let settle = after_ms(event, config.session_check_quiet_ms)?
                            .min(after_ms(pending, config.session_check_max_wait_ms)?);
                        if settle > now {
                            return Ok(CheckWork::Waiting(settle));
                        }
                    }
                    let Some(p) = state.pending.take() else {
                        return Ok(CheckWork::Nothing);
                    };
                    row.header.pending_since = None;
                    if let Some(reason) = state.skip_reason(&p) {
                        row.header.checking_since = None;
                        record(
                            tx,
                            &s,
                            bank,
                            &mut row,
                            &watch::moment_record(&p, &format!("skipped: {reason}"), now),
                            None,
                        )
                        .await?;
                        write_watch(&mut row, &state)?;
                        PgStore::update_session_in(tx, &s, bank, &row, true).await?;
                        return Ok(CheckWork::Skipped);
                    }
                    state.active_check = Some(p);
                }
                let p = state.active_check.clone().ok_or(Error::Replan)?;
                row.header.checking_since = Some(now);
                write_watch(&mut row, &state)?;
                PgStore::update_session_in(tx, &s, bank, &row, false).await?;
                Ok(CheckWork::Run(
                    p,
                    Box::new(state),
                    row.header.document_id,
                    row.header.created_at,
                ))
            })
            .await
    }
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)] // A settled check carries one captured moment through evidence, trace and its guarded commit.
    async fn check_session_moment(
        &self,
        bank: &str,
        target: &SyncTarget,
        created: Timestamp,
        p: &Pending,
        state: &WatchState,
        document: &str,
        ctx: &RequestContext,
    ) -> Result<()> {
        let s = self.schema(ctx)?;
        let aside_notes = self
            .store
            .session_numbered_notes(&s, bank, &state.set_aside)
            .await?;
        let aside = aside_notes
            .iter()
            .filter_map(|n| n["text"].as_str().map(str::to_owned))
            .collect::<Vec<_>>();
        let notes = self
            .store
            .session_note_evidence(&s, bank, &target.id)
            .await?;
        let context = state.situation(p, &aside);
        let started = Timestamp::now();
        let elapsed = Instant::now();
        let req = ReflectRequest {
            query: watch::QUESTION.into(),
            context: Some(context.clone()),
            max_tokens: 600,
            fact_types: Some(vec![FactType::Observation]),
            exclude_mental_models: true,
            abstain: true,
            include: ReflectInclude {
                facts: Some(FactsInclude {}),
                tool_calls: Some(ToolCallsInclude { output: true }),
            },
            ..Default::default()
        };
        let check = tokio::time::timeout(Duration::from_secs(60), async {
            if self
                .session_should_abstain(&s, bank, p, &context, ctx)
                .await?
            {
                return Ok(crate::reflect::ReflectResponse {
                    abstained: true,
                    ..Default::default()
                });
            }
            self.reflect_session(bank, req, ctx).await
        })
        .await;
        let (mut text, memories, trace, error) = match check {
            Ok(Ok(result)) => (
                watch::clean_answer(&result.text),
                result.based_on.unwrap_or_default().memories,
                result.trace,
                false,
            ),
            Ok(Err(Error::Cancelled)) => return Err(Error::Cancelled),
            Ok(Err(err)) => {
                tracing::warn!(error=%err,"Session watcher check failed");
                (String::new(), Vec::new(), None, true)
            }
            Err(_) => (String::new(), Vec::new(), None, true),
        };
        let ids = memories
            .iter()
            .map(|m| m.id.to_string())
            .collect::<Vec<_>>();
        let recent = notes
            .iter()
            .filter(|n| {
                n["created_at"]
                    .as_str()
                    .and_then(|t| t.parse::<Timestamp>().ok())
                    .is_some_and(|t| started.as_second().saturating_sub(t.as_second()) <= 600)
            })
            .filter_map(|n| n["text"].as_str().map(str::to_owned))
            .collect::<Vec<_>>();
        let spent = notes
            .iter()
            .filter(|n| {
                matches!(
                    n["feedback"]["verdict"].as_str(),
                    Some("all_clear" | "outdated")
                ) && n["memory_ids"].as_array().is_some_and(|a| {
                    a.iter()
                        .any(|i| i.as_str().is_some_and(|i| ids.iter().any(|id| id == i)))
                })
            })
            .filter_map(|n| n["text"].as_str().map(str::to_owned))
            .collect::<Vec<_>>();
        let mut repeat = None;
        let mut source = None;
        let mut quote_score = None;
        if !text.is_empty() && !error {
            repeat = watch::repeat_reason(
                state,
                &text,
                &ids,
                &aside,
                &recent,
                &spent,
                p.trigger == Trigger::Request || p.text.contains(" failed: "),
            );
            if repeat.is_none() && !ids.is_empty() {
                match self
                    .session_thought_source(
                        &s,
                        bank,
                        &memories.iter().map(|m| m.id).collect::<Vec<_>>(),
                        document,
                        &text,
                        &context,
                    )
                    .await
                {
                    Ok((true, _, _)) => repeat = Some("own_session"),
                    Ok((false, src, score)) => {
                        source = src;
                        quote_score = score;
                    }
                    Err(err) => tracing::warn!(error=%err,"Session thought source lookup failed"),
                }
            }
        }
        let outcome = if error {
            "error"
        } else if text.is_empty() {
            "silent"
        } else if repeat.is_some() {
            "repeat"
        } else {
            "thought"
        };
        if outcome == "silent" {
            text.clear();
        }
        let now = Timestamp::now();
        let ms = u64::try_from(elapsed.elapsed().as_millis()).unwrap_or(u64::MAX);
        let mut moment = watch::moment_record(p, outcome, now);
        moment["started_at"] = json!(started);
        moment["ms"] = json!(ms);
        moment["repeat_reason"] = json!(repeat);
        if repeat.is_some() {
            moment["thought"] = json!(watch::chars(&text, 1000));
            moment["repeat_of"] = notes
                .iter()
                .rev()
                .find(|n| {
                    n["text"]
                        .as_str()
                        .is_some_and(|n| n == text || watch::rewords(&text, n, 0.7))
                })
                .map_or(Value::Null, |n| n["number"].clone());
        }
        let mut steps = Vec::new();
        if let Some(trace) = trace {
            steps.extend(trace.tool_calls.into_iter().map(|t|{
                let found=t.output.iter().flat_map(|o|o.values()).filter_map(Value::as_array).map(Vec::len).sum::<usize>();
                (t.started_at_ms,json!({"kind":t.tool,"ms":t.duration_ms,"detail":format!("{} -> {found} found",t.input.get("query").and_then(Value::as_str).unwrap_or_default())}))
            }));
            steps.extend(trace.llm_calls.into_iter().map(|t| {
                (
                    t.started_at_ms,
                    json!({"kind":t.scope,"ms":t.duration_ms,"detail":""}),
                )
            }));
            steps.sort_by_key(|(at, _)| *at);
        }
        let trace = json!({"question":watch::QUESTION,"context":watch::chars(&context,4000),"steps":steps.into_iter().map(|(_,v)|v).collect::<Vec<_>>(),"memories":memories.iter().map(|m|json!({"id":m.id,"text":watch::chars(&m.text,500)})).collect::<Vec<_>>(),"answer":text,"quote_score":quote_score,"reflect_ms":ms});
        self.store.with_bank_commit(&s,bank,async|tx|{
            PgStore::require_worker_claim_in(tx,&s,bank,ctx.worker_claim.as_ref()).await?;
            let Some(mut row)=PgStore::session_in(tx,&s,bank,&target.id,true).await?.filter(|r|r.header.created_at==created)else{return Ok(());};
            let mut current=read_watch(&row)?;current.active_check=None;row.header.checking_since=None;
            let mut thought=None;
            if outcome=="thought"&&row.header.settings.thoughts{
                let number=PgStore::next_session_thought_number(tx,&s,bank).await?;
                row.header.thought_count=row.header.thought_count.checked_add(1).ok_or(Error::Replan)?;row.last_thought_number=row.last_thought_number.max(number);
                moment["thought_number"]=json!(number);
                current.record_note(&text,&ids);
                thought=Some((row.header.thought_count,number,json!({"seq":row.header.thought_count,"number":number,"text":text,"trigger":p.trigger,"moment":moment["moment"],
                    "turn_seq":p.seq,"from_seq":p.from_seq,"memory_ids":ids,"source":source,"trace":trace,"created_at":now,"delivered_at":null,"feedback":null})));
            }else if outcome=="thought"{moment["outcome"]=json!("not checked: watcher disabled");}
            write_watch(&mut row,&current)?;
            record(tx,&s,bank,&mut row,&moment,thought.as_ref().map(|(seq,n,v)|(*seq,*n,v))).await?;
            PgStore::update_session_in(tx,&s,bank,&row,true).await
        }).await
    }
    /// Decision gate for settled watcher moments. Suppress only when the
    /// observation set is absent or the configured decision model rates none
    /// at the reference's >=0.9 threshold. Provider failure keeps Reflect
    /// available for the moment.
    async fn session_should_abstain(
        &self,
        s: &Schema<'_>,
        bank: &str,
        p: &Pending,
        context: &str,
        ctx: &RequestContext,
    ) -> Result<bool> {
        if !self.config.enable_observations || !self.store.session_has_observations(s, bank).await?
        {
            return Ok(true);
        }
        let model = self
            .session_decision
            .get_or_try_init(|| async {
                DecisionModel::from_config(&self.config, DecisionOperation::Reflect)
            })
            .await?;
        let Some(model) = model else {
            return Ok(false);
        };
        let recall = self
            .recall(
                bank,
                crate::recall::RecallRequest {
                    query: p.text.clone(),
                    types: Some(vec!["observation".into()]),
                    max_tokens: 8192,
                    budget: hs_core::types::Budget::Low,
                    reranking: crate::recall::Reranking::Rrf,
                    ..Default::default()
                },
                ctx,
            )
            .await;
        let memories = match recall {
            Ok(r) => r.results,
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(error) => {
                tracing::warn!(%error,"Session decision retrieval failed");
                return Ok(false);
            }
        };
        if memories.is_empty() {
            return Ok(true);
        }
        let mut criteria = BTreeMap::from([(
            "none".into(),
            Some("none: the answer is no or nothing".into()),
        )]);
        let mut state = format!("{}\n\nMEMORY:\n", watch::chars(context, 12000));
        for (i, memory) in memories.iter().take(8).enumerate() {
            use std::fmt::Write as _;
            let _ = writeln!(state, "[{}] {}", i + 1, watch::chars(&memory.text, 800));
            criteria.insert(
                format!("c{i}"),
                Some(format!(
                    "memory [{}]: {}",
                    i + 1,
                    watch::chars(&memory.text, 300)
                )),
            );
        }
        let instruction = format!(
            "{} Pick the memory the answer depends on. Pick none when the answer is no or nothing, or when no memory is about exactly what the question concerns.",
            watch::QUESTION
        );
        let question = DecisionQuestion {
            id: "pick".into(),
            question: Question::Choice {
                instructions: Instructions::Text(instruction),
                criteria,
            },
        };
        match model.ask(&state, &[question], &[]).await {
            Ok(r) => Ok(r
                .answers
                .get("pick")
                .and_then(|answer| answer.probabilities.get("none"))
                .is_some_and(|&p| p >= 0.9)),
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(error) => {
                tracing::warn!(%error,"Session decision choice failed");
                Ok(false)
            }
        }
    }

    async fn session_thought_source(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[Uuid],
        document: &str,
        text: &str,
        context: &str,
    ) -> Result<(bool, Option<Value>, Option<i32>)> {
        let units = self.store.session_cited_units(s, bank, ids).await?;
        let by_id = units
            .iter()
            .filter_map(|u| u["id"].as_str().map(|id| (id, u)))
            .collect::<HashMap<_, _>>();
        let mut selected = ids
            .iter()
            .filter_map(|id| by_id.get(id.to_string().as_str()).copied())
            .collect::<Vec<_>>();
        for unit in &selected {
            let sources = unit["source_memory_ids"].as_array();
            let only_own = match sources {
                Some(sources) if !sources.is_empty() => sources.iter().all(|id| {
                    id.as_str()
                        .and_then(|id| by_id.get(id))
                        .and_then(|u| u["document_id"].as_str())
                        == Some(document)
                }),
                _ => unit["document_id"].as_str() == Some(document),
            };
            if only_own {
                return Ok((true, None, None));
            }
        }
        selected.sort_by_key(|u| {
            std::cmp::Reverse(watch::quote_score(
                u["text"].as_str().unwrap_or_default(),
                text,
            ))
        });
        let mut fallback = None;
        let mut best: Option<(Value, i32)> = None;
        for memory in selected.into_iter().take(3) {
            let mut group = vec![memory];
            if let Some(sources) = memory["source_memory_ids"].as_array() {
                group.extend(
                    sources
                        .iter()
                        .take(12)
                        .filter_map(|id| id.as_str().and_then(|id| by_id.get(id).copied())),
                );
            }
            group
                .sort_by_key(|u| std::cmp::Reverse(u["mentioned_at"].as_str().unwrap_or_default()));
            let mut seen_chunks = std::collections::HashSet::new();
            for unit in group {
                if let Some(doc) = unit["document_id"].as_str() {
                    let source =
                        json!({"document_id":doc,"quote":"","mentioned_at":unit["mentioned_at"]});
                    if fallback.is_none() {
                        fallback = Some(source.clone());
                    }
                    if let Some(id) = unit["chunk_id"]
                        .as_str()
                        .filter(|id| seen_chunks.insert(*id))
                        && let Some(chunk) = self.store.get_chunk(s, bank, id).await?
                        && let Some((quote, score)) =
                            watch::best_sentence(&chunk.chunk_text, text, context)
                        && best.as_ref().is_none_or(|(_, old)| score > *old)
                    {
                        let mut source = source;
                        if score >= 3 {
                            source["quote"] = json!(quote);
                        }
                        best = Some((source, score));
                    }
                }
            }
            if best.as_ref().is_some_and(|(_, score)| *score >= 3) {
                break;
            }
        }
        Ok(match best {
            Some((src, score)) => (false, Some(src), Some(score)),
            None => (false, fallback, None),
        })
    }

    #[allow(clippy::too_many_lines)] // Keep the durable plan, retained append and fenced checkpoint together.
    async fn save_session(
        &self,
        bank: &str,
        target: &SyncTarget,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<Option<Timestamp>> {
        let s = self.schema(ctx)?;
        let Some(row) = self
            .store
            .session(&s, bank, &target.id)
            .await?
            .filter(|r| target.matches(r))
        else {
            return Ok(None);
        };
        if !row.header.settings.document || row.header.saved_seq >= row.header.last_seq {
            return Ok(None);
        }
        let now = row.db_now;
        let plan = if let Some(plan) = row.save_plan.as_ref() {
            serde_json::from_value::<SavePlan>(plan.clone()).map_err(anyhow::Error::from)?
        } else {
            if !due(&row, config)
                && let Some(last) = row.header.last_event_at
            {
                let idle = after_ms(last, config.session_idle_ms)?;
                if idle > now {
                    return Ok(Some(idle));
                }
            }
            SavePlan {
                to_seq: row
                    .header
                    .last_seq
                    .min(row.header.saved_seq.saturating_add(2000)),
                operation_id: Uuid::new_v4(),
            }
        };
        let turns = self
            .store
            .session_turns(
                &s,
                bank,
                &target.id,
                row.header.saved_seq + 1,
                Some(plan.to_seq),
                2000,
            )
            .await?;
        let mut lines = saved_lines(&turns);
        if !lines.is_empty() && row.header.saved_seq == 0 {
            lines.insert(0,json!({"role":"system","content":format!("REF-ID: {}",row.header.document_id),"timestamp":lines[0]["timestamp"]}));
        }
        let operation = if lines.is_empty() {
            None
        } else {
            let mut metadata = row
                .header
                .metadata
                .iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        v.as_str().map_or_else(|| v.to_string(), str::to_owned),
                    )
                })
                .collect::<BTreeMap<_, _>>();
            metadata.insert("session_id".into(), target.id.clone());
            let item = RetainItem {
                content: Content::Text(
                    lines
                        .iter()
                        .map(Value::to_string)
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                timestamp: TimestampArg::At(row.header.created_at.to_string()),
                context: Some(
                    row.header
                        .settings
                        .context
                        .clone()
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| SAVE_CONTEXT.into()),
                ),
                metadata: Some(metadata),
                document_id: Some(row.header.document_id.clone()),
                entities: None,
                resolve_entities: true,
                tags: row.header.settings.tags.clone(),
                observation_scopes: row.header.settings.observation_scopes.clone(),
                strategy: row.header.settings.strategy.clone(),
                update_mode: Some(UpdateMode::Append),
            };
            Some(
                self.prepare_session_retain(bank, item, plan.operation_id, ctx)
                    .await?,
            )
        };
        let created = row.header.created_at;
        let saved = row.header.saved_seq;
        // D-107: the save queue entry and checkpoint commit together. A Python
        // plan from an interrupted submission is also recognized.
        self.store
            .with_bank_commit(&s, bank, async |tx| {
                PgStore::require_worker_claim_in(tx, &s, bank, ctx.worker_claim.as_ref()).await?;
                let Some(mut current) = PgStore::session_in(tx, &s, bank, &target.id, true)
                    .await?
                    .filter(|r| r.header.created_at == created)
                else {
                    return Ok(None);
                };
                if current.header.saved_seq != saved {
                    return Ok(Some(Timestamp::now()));
                }
                if !current.header.settings.document && current.save_plan.is_none() {
                    return Ok(None);
                }
                if let Some(operation) = operation.as_ref()
                    && !PgStore::session_operation_exists_in(tx, &s, bank, plan.operation_id)
                        .await?
                {
                    PgStore::insert_operation_in(tx, &s, bank, operation).await?;
                }
                current.header.saved_seq = plan.to_seq;
                current.turns_since_save = if current.header.last_seq > plan.to_seq {
                    current
                        .turns_since_save
                        .saturating_sub(row.turns_since_save)
                } else {
                    0
                };
                current.save_plan = None;
                if current.header.settings.drop_saved_turns {
                    PgStore::drop_saved_session_turns(tx, &s, bank, &target.id, plan.to_seq)
                        .await?;
                }
                PgStore::update_session_in(tx, &s, bank, &current, false).await?;
                Ok((current.header.last_seq > current.header.saved_seq).then(Timestamp::now))
            })
            .await
    }
}

fn saved_lines(turns: &[SessionTurn]) -> Vec<Value> {
    let mut lines = Vec::new();
    for turn in turns {
        if turn.role == TurnRole::Tool {
            continue;
        }
        let text = if turn.role == TurnRole::Assistant {
            turn.content
                .lines()
                .filter(|line| !CREDIT.is_match(line) && !DISMISS.is_match(line))
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            turn.content.clone()
        };
        if !text.trim().is_empty() {
            lines.push(json!({"role":turn.role,"content":text,"timestamp":turn.at}));
        }
        if turn.role == TurnRole::Assistant
            && let Some(calls) = turn.data["tool_calls"].as_array()
        {
            for call in calls {
                let Some(name) = call["function"]["name"].as_str() else {
                    continue;
                };
                let args =
                    serde_json::from_value::<ToolArguments>(call["function"]["arguments"].clone())
                        .ok()
                        .map_or_default(|a| arguments(&a));
                let target = [
                    "file_path",
                    "path",
                    "notebook_path",
                    "command",
                    "cmd",
                    "pattern",
                    "query",
                    "url",
                    "name",
                    "id",
                ]
                .iter()
                .filter_map(|k| args[*k].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .find_map(|s| s.lines().next())
                .unwrap_or_default();
                let target = if target.chars().count() > 100 {
                    format!("{}…", watch::chars(target, 100))
                } else {
                    target.to_owned()
                };
                lines.push(json!({"role":"action","content":format!("{name} {target}").trim(),"timestamp":turn.at}));
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    fn message(value: Value) -> SessionMessage {
        serde_json::from_value(value).unwrap()
    }
    #[test]
    fn watch_pending_request_work_and_feedback() {
        let now: Timestamp = "2026-01-01T00:00:00Z".parse().unwrap();
        let mut state = WatchState::default();
        let m = message(
            json!({"id":"u","role":"user","content":"Please implement a measured search feature"}),
        );
        let t = turn_of(&m, 1, now).unwrap().unwrap();
        assert!(state.read(&m, Some(&t), 1, now).is_none());
        let p = state.pending.take().unwrap();
        assert_eq!(p.trigger, Trigger::Request);
        assert!(state.skip_reason(&p).is_none());
        assert_eq!(state.skip_reason(&p), Some("already judged"));
        let short = Pending {
            trigger: Trigger::Request,
            text: "ok go on".into(),
            ..p.clone()
        };
        assert_eq!(state.skip_reason(&short), Some("request names no work"));
        let assistant = message(
            json!({"id":"a","role":"assistant","content":"The next action is to run a controlled benchmark on this feature to assess our improvements."}),
        );
        let t = turn_of(&assistant, 2, now).unwrap().unwrap();
        state.read(&assistant, Some(&t), 2, now);
        assert_eq!(state.pending.as_ref().unwrap().trigger, Trigger::Work);
        assert!(
            state
                .situation(state.pending.as_ref().unwrap(), &[])
                .contains("MY LATEST STEP")
        );
        assert_eq!(
            state.end().unwrap().1,
            "the turn ended before it was checked"
        );
        let f = feedback(
            "> 🧠 **Thanks to Hindsight thought #12**, I read K as binary.\nHindsight thought #13 — ...; outdated: old value",
        );
        assert_eq!(
            f[&12],
            json!({"verdict":"used","reason":"I read K as binary."})
        );
        assert_eq!(f[&13]["verdict"], "outdated");
        assert_eq!(watch::clean_answer("No conflict with your request"), "");
        assert_eq!(
            watch::clean_answer("Past work used 1024 (REF-ID: doc:1)"),
            "Past work used 1024"
        );
        state.record_note("Past work used 1024", &["m".into()]);
        assert_eq!(
            watch::repeat_reason(&state, "Past work used 1024", &[], &[], &[], &[], false),
            Some("same_words")
        );
    }
    #[test]
    fn turn_serialization_and_source_quotes() {
        let now: Timestamp = "2026-01-01T00:00:00Z".parse().unwrap();
        let assistant = message(
            json!({"id":"a","role":"assistant","content":"🧠 **Thanks to Hindsight thought #1**, I fixed it.\nI changed it.\0","timestamp":"2027-01-01T00:00:00Z","tool_calls":[{"id":"a","function":{"name":"edit","arguments":r#"{"path":"foo.rs"}"#}}]}),
        );
        let turn = turn_of(&assistant, 1, now).unwrap().unwrap();
        assert_eq!(turn.at, now);
        assert!(!turn.content.contains('\0'));
        let lines = saved_lines(&[turn]);
        assert_eq!(lines[0]["content"], "I changed it.");
        assert_eq!(lines[1]["content"], "edit foo.rs");
        let (quote, score) = watch::best_sentence(
            "The old limit was 10 tests. The team changed the limit to 7 tests.",
            "The team changed the limit to 7 tests.",
            "",
        )
        .unwrap();
        assert_eq!(quote, "The team changed the limit to 7 tests.");
        assert!(score >= 3);
    }
}
