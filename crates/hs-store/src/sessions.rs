//! PostgreSQL session rows, messages and checked moments.
use crate::{
    BankDefaults, NewOperation, PgStore, PgTx, Schema, db,
    operations::notify_work,
    types::{moment, optional_moment, to_pg_time},
};
use hs_core::{Error, Result, config::ObservationScopes};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{PgConnection, QueryBuilder, Row, postgres::PgRow};
use std::collections::{BTreeMap, HashSet};

#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SessionSettings {
    pub document: bool,
    pub thoughts: bool,
    pub drop_saved_turns: bool,
    pub index_tool_output: bool,
    pub tags: Option<Vec<String>>,
    pub context: Option<String>,
    pub strategy: Option<String>,
    pub observation_scopes: Option<ObservationScopes>,
}
impl Default for SessionSettings {
    fn default() -> Self {
        Self {
            document: true,
            thoughts: false,
            drop_saved_turns: false,
            index_tool_output: true,
            tags: None,
            context: None,
            strategy: None,
            observation_scopes: None,
        }
    }
}

/// Compact summary fields, without the watcher's potentially large state.
#[derive(Debug)]
pub struct SessionHeader {
    pub session_id: String,
    pub document_id: String,
    pub settings: SessionSettings,
    pub metadata: BTreeMap<String, Value>,
    pub outcomes: BTreeMap<String, i64>,
    pub verdicts: BTreeMap<String, i64>,
    pub message_count: i32,
    pub last_seq: i64,
    pub saved_seq: i64,
    pub acked_thought: i32,
    pub thought_count: i32,
    pub checking_since: Option<Timestamp>,
    pub pending_since: Option<Timestamp>,
    pub last_event_at: Option<Timestamp>,
    pub created_at: Timestamp,
}
impl SessionHeader {
    fn from_row(r: &PgRow) -> Result<Self> {
        use crate::types::json;
        Ok(Self {
            session_id: r.try_get("session_id").map_err(db)?,
            document_id: r.try_get("document_id").map_err(db)?,
            settings: json(r, "settings")?,
            metadata: json(r, "metadata")?,
            outcomes: json(r, "outcomes")?,
            verdicts: json(r, "verdicts")?,
            message_count: r.try_get("message_count").map_err(db)?,
            last_seq: r.try_get("last_seq").map_err(db)?,
            saved_seq: r.try_get("saved_seq").map_err(db)?,
            acked_thought: r.try_get("acked_thought").map_err(db)?,
            thought_count: r.try_get("thought_count").map_err(db)?,
            checking_since: optional_moment(r, "checking_since")?,
            pending_since: optional_moment(r, "pending_since")?,
            last_event_at: optional_moment(r, "last_event_at")?,
            created_at: moment(r, "created_at")?,
        })
    }
    #[must_use]
    pub fn checking(&self, now: Timestamp) -> bool {
        self.settings.thoughts
            && (self.pending_since.is_some()
                || self
                    .checking_since
                    .is_some_and(|t| now.as_second().saturating_sub(t.as_second()) < 300))
    }
    #[must_use]
    pub fn summary(&self, now: Timestamp) -> Value {
        let checked: i64 = self
            .outcomes
            .iter()
            .filter(|(k, _)| !k.starts_with("skipped") && !k.starts_with("not checked"))
            .map(|(_, v)| v)
            .sum();
        json!({"session_id":self.session_id,"document_id":self.document_id,"settings":self.settings,
            "message_count":self.message_count,"checked_count":checked,"thought_count":self.thought_count,
            "verdicts":self.verdicts,"turn_count":self.last_seq,"saved_turn_count":self.saved_seq,
            "unsaved_turn_count":self.last_seq-self.saved_seq,"acked_thought":self.acked_thought,
            "checking":self.checking(now),"created_at":self.created_at,"last_event_at":self.last_event_at,"metadata":self.metadata})
    }
}

#[derive(Debug)]
pub struct SessionRow {
    pub header: SessionHeader,
    pub db_now: Timestamp,
    pub watch_state: Value,
    pub request_file: Option<String>,
    pub turns_since_save: i32,
    pub last_turn_end: Option<String>,
    pub last_thought_number: i32,
    pub save_plan: Option<Value>,
}
impl SessionRow {
    fn from_row(r: &PgRow) -> Result<Self> {
        use crate::types::{json, optional_json};
        Ok(Self {
            header: SessionHeader::from_row(r)?,
            db_now: moment(r, "db_now")?,
            watch_state: json(r, "watch_state")?,
            request_file: r.try_get("request_file").map_err(db)?,
            turns_since_save: r.try_get("turns_since_save").map_err(db)?,
            last_turn_end: r.try_get("last_turn_end").map_err(db)?,
            last_thought_number: r.try_get("last_thought_number").map_err(db)?,
            save_plan: optional_json(r, "save_plan")?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurnRole {
    User,
    Assistant,
    Tool,
}
impl TurnRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}
impl TryFrom<&str> for TurnRole {
    type Error = Error;
    fn try_from(value: &str) -> Result<Self> {
        match value {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            _ => Err(Error::Conflict("Invalid stored session turn role".into())),
        }
    }
}
#[derive(Clone, Debug)]
pub struct SessionTurn {
    pub role: TurnRole,
    pub seq: i64,
    pub id: String,
    pub at: Timestamp,
    pub content: String,
    /// Role-specific extra fields in the reference turn data column.
    pub data: Value,
}
impl SessionTurn {
    fn from_row(r: &PgRow) -> Result<Self> {
        let mut data: Value = crate::types::json(r, "data")?;
        let text: Option<String> = r.try_get("text").map_err(db)?;
        let content = text.unwrap_or_else(|| {
            data.get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .into()
        });
        if let Some(obj) = data.as_object_mut() {
            obj.remove("content");
            obj.remove("id");
        }
        Ok(Self {
            role: TurnRole::try_from(r.try_get::<&str, _>("role").map_err(db)?)?,
            seq: r.try_get("seq").map_err(db)?,
            id: r.try_get("message_id").map_err(db)?,
            at: moment(r, "created_at")?,
            content,
            data,
        })
    }
    #[must_use]
    pub fn wire(&self) -> Value {
        let mut value = self.data.clone();
        if !value.is_object() {
            value = json!({});
        }
        value["role"] = json!(self.role);
        value["seq"] = json!(self.seq);
        value["id"] = json!(self.id);
        value["at"] = json!(self.at);
        value["content"] = json!(self.content);
        match self.role {
            TurnRole::Assistant => {
                if value.get("tool_calls").is_none() {
                    value["tool_calls"] = json!([]);
                }
                if value.get("model_call").is_none() {
                    value["model_call"] = Value::Null;
                }
            }
            TurnRole::Tool => {
                if value.get("tool_call_id").is_none() {
                    value["tool_call_id"] = json!("");
                }
                if value.get("is_error").is_none() {
                    value["is_error"] = json!(false);
                }
            }
            TurnRole::User => {}
        }
        value
    }
}

#[derive(Deserialize)]
#[serde(default)]
pub struct SessionListFilter {
    pub q: Option<String>,
    #[serde(alias = "start_date")]
    pub start: Option<Timestamp>,
    #[serde(alias = "end_date")]
    pub end: Option<Timestamp>,
    pub limit: i64,
    pub offset: i64,
}
impl Default for SessionListFilter {
    fn default() -> Self {
        Self {
            q: None,
            start: None,
            end: None,
            limit: 50,
            offset: 0,
        }
    }
}
fn session_search_limit() -> i64 {
    25
}
#[derive(Deserialize)]
pub struct SessionSearch {
    #[serde(alias = "q")]
    pub query: String,
    #[serde(default)]
    pub session_ids: Vec<String>,
    #[serde(alias = "start_date")]
    pub start: Option<Timestamp>,
    #[serde(alias = "end_date")]
    pub end: Option<Timestamp>,
    pub role: Option<TurnRole>,
    #[serde(default = "session_search_limit")]
    pub limit: i64,
}

const SESSION_HEADER_COLUMNS: &str = "session_id,document_id,settings,metadata,outcomes,verdicts,message_count,last_seq,saved_seq,acked_thought,thought_count,checking_since,pending_since,last_event_at,created_at";
const SESSION_DETAIL_COLUMNS: &str =
    "watch_state,request_file,turns_since_save,last_turn_end,last_thought_number,save_plan";
const TURN_COLUMNS: &str = "seq,role,created_at,text,data,message_id";

impl PgStore {
    /// Read the current acknowledgement and unacknowledged thought projection.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_poll_read(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ack: Option<i32>,
    ) -> Result<Option<Value>> {
        let sessions = s.qualify("sessions");
        let moments = s.qualify("session_moments");
        let found=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT s.acked_thought,coalesce((s.settings->>'thoughts')::boolean,false) AND (s.pending_since IS NOT NULL OR coalesce(s.checking_since>now()-interval '300 seconds',false)) AS checking,n.notes,n.undelivered FROM {sessions} s CROSS JOIN LATERAL(SELECT coalesce(jsonb_agg(jsonb_build_object('seq',thought->'seq','number',thought->'number','text',thought->'text','source',thought->'source') ORDER BY thought_seq),'[]'::jsonb) AS notes,coalesce(bool_or(thought->>'delivered_at' IS NULL),false) AS undelivered FROM {moments} m WHERE m.bank_id=s.bank_id AND m.session_id=s.session_id AND m.thought_seq>greatest(s.acked_thought,$3)) n WHERE s.bank_id=$1 AND s.session_id=$2")))
            .bind(bank).bind(id).bind(ack.unwrap_or(0)).fetch_optional(&mut *self.acquire().await?).await.map_err(db)?;
        let Some(row) = found else {
            return Ok(Some(json!({"thoughts":[],"checking":false})));
        };
        if row.try_get::<i32, _>("acked_thought").map_err(db)? < ack.unwrap_or(0)
            || row.try_get::<bool, _>("undelivered").map_err(db)?
        {
            return Ok(None);
        }
        Ok(Some(
            json!({"thoughts":row.try_get::<Value,_>("notes").map_err(db)?,"checking":row.try_get::<bool,_>("checking").map_err(db)?}),
        ))
    }
    /// Mark and return the thoughts after the session acknowledgement.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_deliver_notes(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        after: i32,
        now: Timestamp,
    ) -> Result<Vec<Value>> {
        let table = s.qualify("session_moments");
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH visible AS MATERIALIZED(SELECT thought_seq,thought FROM {table} WHERE bank_id=$1 AND session_id=$2 AND thought_seq>$3), delivered AS (UPDATE {table} t SET thought=jsonb_set(t.thought,'{{delivered_at}}',to_jsonb($4::timestamptz)) FROM visible v WHERE t.bank_id=$1 AND t.session_id=$2 AND t.thought_seq=v.thought_seq AND t.thought->>'delivered_at' IS NULL) SELECT jsonb_build_object('seq',thought->'seq','number',thought->'number','text',thought->'text','source',thought->'source') FROM visible ORDER BY thought_seq")))
            .bind(bank).bind(id).bind(after).bind(to_pg_time(now)?).fetch_all(&mut **tx).await.map_err(db)
    }
    /// Raise the acknowledgement without modifying other session fields.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_ack_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ack: i32,
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET acked_thought=greatest(acked_thought,$3) WHERE bank_id=$1 AND session_id=$2 AND acked_thought<$3",s.qualify("sessions"))))
            .bind(bank).bind(id).bind(ack).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Create the implicitly addressed bank and then its session within the write lock.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn create_session_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        document: &str,
        settings: &SessionSettings,
    ) -> Result<Option<uuid::Uuid>> {
        let (bank_row, created) = self
            .ensure_bank_in(tx, s, bank, &BankDefaults::default())
            .await?;
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,session_id,document_id,settings) VALUES($1,$2,$3,$4) ON CONFLICT DO NOTHING",s.qualify("sessions"))))
          .bind(bank).bind(id).bind(document).bind(sqlx::types::Json(settings)).execute(&mut **tx).await.map_err(db)?;
        Ok(created.then_some(bank_row.internal_id))
    }
    /// Load a session, optionally locking its row in the current transaction.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        lock: bool,
    ) -> Result<Option<SessionRow>> {
        let tail = if lock { " FOR UPDATE" } else { "" };
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT {SESSION_HEADER_COLUMNS},{SESSION_DETAIL_COLUMNS},clock_timestamp() AS db_now FROM {} WHERE bank_id=$1 AND session_id=$2{tail}",
            s.qualify("sessions")
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(conn)
        .await
        .map_err(db)?
        .as_ref().map(SessionRow::from_row)
        .transpose()
    }
    /// Load one complete session by its bank and session identity.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<SessionRow>> {
        Self::session_in(&mut *self.acquire().await?, s, bank, id, false).await
    }
    /// Persist a locked session state in one update.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn update_session_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        row: &SessionRow,
        touch: bool,
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET settings=$3,metadata=$4,watch_state=$5,request_file=$6,outcomes=$7,verdicts=$8,message_count=$9,last_seq=$10,saved_seq=$11,turns_since_save=$12,last_turn_end=$13,acked_thought=$14,last_thought_number=$15,thought_count=$16,checking_since=$17,pending_since=$18,last_event_at=$19,save_plan=$20,updated_at=CASE WHEN $21 THEN now() ELSE updated_at END WHERE bank_id=$1 AND session_id=$2",s.qualify("sessions"))))
            .bind(bank).bind(&row.header.session_id).bind(sqlx::types::Json(&row.header.settings)).bind(sqlx::types::Json(&row.header.metadata)).bind(&row.watch_state).bind(&row.request_file).bind(sqlx::types::Json(&row.header.outcomes)).bind(sqlx::types::Json(&row.header.verdicts))
            .bind(row.header.message_count).bind(row.header.last_seq).bind(row.header.saved_seq).bind(row.turns_since_save).bind(&row.last_turn_end).bind(row.header.acked_thought).bind(row.last_thought_number).bind(row.header.thought_count)
            .bind(row.header.checking_since.map(to_pg_time).transpose()?).bind(row.header.pending_since.map(to_pg_time).transpose()?).bind(row.header.last_event_at.map(to_pg_time).transpose()?).bind(&row.save_plan).bind(touch)
            .execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }
    /// Return the set of incoming message IDs already present.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_stored_ids(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ids: &[String],
    ) -> Result<HashSet<String>> {
        if ids.is_empty() {
            return Ok(HashSet::new());
        }
        Ok(sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT message_id FROM {} WHERE bank_id=$1 AND session_id=$2 AND message_id=ANY($3)",
            s.qualify("session_turns")
        )))
        .bind(bank)
        .bind(id)
        .bind(ids)
        .fetch_all(&mut **tx)
        .await
        .map_err(db)?
        .into_iter()
        .collect())
    }
    /// Read the message identifier at a specific turn sequence.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_message_id(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        seq: i64,
    ) -> Result<Option<String>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT message_id FROM {} WHERE bank_id=$1 AND session_id=$2 AND seq=$3",
            s.qualify("session_turns")
        )))
        .bind(bank)
        .bind(id)
        .bind(seq)
        .fetch_optional(conn)
        .await
        .map_err(db)
    }
    /// Insert a bounded append batch and precomputed searchable text.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn append_session_turns(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        turns: &[SessionTurn],
        index_tool_output: bool,
    ) -> Result<()> {
        if turns.is_empty() {
            return Ok(());
        }
        let mut rows = Vec::with_capacity(turns.len());
        for turn in turns {
            let indexed = turn.role != TurnRole::Tool || index_tool_output;
            let mut data = turn.data.clone();
            data["id"] = json!(turn.id);
            if !indexed {
                data["content"] = json!(turn.content);
            }
            rows.push(json!({"seq":turn.seq,"role":turn.role.as_str(),"created_at":turn.at,"text":indexed.then_some(&turn.content),"data":data,"message_id":turn.id,"indexed":indexed.then(||index_text(&turn.content))}));
        }
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,session_id,seq,role,created_at,text,data,message_id,search_vector) SELECT $1,$2,r.seq,r.role,r.created_at,r.text,r.data,r.message_id,to_tsvector('simple',r.indexed) FROM jsonb_to_recordset($3) r(seq bigint, role text,created_at timestamptz,text text,data jsonb,message_id text,indexed text)",s.qualify("session_turns"))))
            .bind(bank).bind(id).bind(json!(rows)).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }
    /// Read a sequence range of visible turns, excluding dropped placeholders.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_turns(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        from: i64,
        to: Option<i64>,
        limit: i64,
    ) -> Result<Vec<SessionTurn>> {
        let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT {TURN_COLUMNS} FROM {} WHERE bank_id=$1 AND session_id=$2 AND role<>'dropped' AND seq >= $3 AND ($4::bigint IS NULL OR seq <= $4) ORDER BY seq LIMIT $5",s.qualify("session_turns"))))
          .bind(bank).bind(id).bind(from).bind(to).bind(limit).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        rows.iter().map(SessionTurn::from_row).collect()
    }
    /// Drop saved content while preserving the most recent resend identities.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn drop_saved_session_turns(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        to: i64,
    ) -> Result<()> {
        let table = s.qualify("session_turns");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {table} WHERE bank_id=$1 AND session_id=$2 AND seq<=$3-200"
        )))
        .bind(bank)
        .bind(id)
        .bind(to)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET role='dropped',text=NULL,data='{{}}',search_vector=NULL WHERE bank_id=$1 AND session_id=$2 AND seq<=$3 AND role<>'dropped'")))
            .bind(bank).bind(id).bind(to).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }
    /// Inherit set-aside notes from the latest matching scheduled requests.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_inherited_notes(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        goal: &str,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT coalesce(watch_state->'set_aside','[]') AS aside,coalesce(watch_state->'found_wrong','[]') AS wrong,coalesce((verdicts->>'used')::int,0) AS used FROM {} WHERE bank_id=$1 AND session_id<>$2 AND regexp_replace(watch_state->>'goal','[0-9]+','#','g')=regexp_replace($3,'[0-9]+','#','g') ORDER BY updated_at DESC LIMIT 5",s.qualify("sessions")))).bind(bank).bind(id).bind(goal).fetch_all(&mut **tx).await.map_err(db)?;
        let mut aside = Vec::new();
        let mut wrong = Vec::new();
        for r in rows {
            if r.try_get::<i32, _>("used").map_err(db)? == 0 {
                aside.extend(crate::types::json::<Vec<i32>>(&r, "aside")?);
            }
            wrong.extend(crate::types::json::<Vec<i32>>(&r, "wrong")?);
        }
        Ok((aside, wrong))
    }
    /// Read full thought records after a sequence number.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_notes(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        after: i32,
    ) -> Result<Vec<Value>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT thought FROM {} WHERE bank_id=$1 AND session_id=$2 AND thought_seq>$3 ORDER BY thought_seq",s.qualify("session_moments"))))
            .bind(bank).bind(id).bind(after).fetch_all(conn).await.map_err(db)
    }
    /// Read the latest 200 completed moments in chronological order.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn recent_session_moments(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Vec<Value>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT record FROM (SELECT seq,record FROM {} WHERE bank_id=$1 AND session_id=$2 ORDER BY seq DESC LIMIT 200) m ORDER BY seq",s.qualify("session_moments"))))
            .bind(bank).bind(id).fetch_all(conn).await.map_err(db)
    }
    /// Read feedback for the thoughts named in newly received messages.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_feedback_notes(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        numbers: &[i32],
    ) -> Result<Vec<Value>> {
        if numbers.is_empty() {
            return Ok(Vec::new());
        }
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_object('seq',thought_seq,'number',thought_number,'feedback',thought->'feedback') FROM {} WHERE bank_id=$1 AND session_id=$2 AND thought_number=ANY($3)",s.qualify("session_moments"))))
            .bind(bank).bind(id).bind(numbers).fetch_all(&mut **tx).await.map_err(db)
    }
    /// Update the feedback fields of all evaluated thoughts in one statement.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_feedback_update(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        notes: &[Value],
    ) -> Result<()> {
        if notes.is_empty() {
            return Ok(());
        }
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} m SET thought=jsonb_set(m.thought,'{{feedback}}',n.feedback) FROM jsonb_to_recordset($3) n(seq int,feedback jsonb) WHERE m.bank_id=$1 AND m.session_id=$2 AND m.thought_seq=n.seq",s.qualify("session_moments"))))
            .bind(bank).bind(id).bind(json!(notes)).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }
    /// Allocate the next bank-wide thought number under its bank lock.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn next_session_thought_number(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<i32> {
        // The bank advisory lock serializes native writers; the bank row also
        // serializes allocation with a Python session worker.
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT bank_id FROM {} WHERE bank_id=$1 FOR UPDATE",
            s.qualify("banks")
        )))
        .bind(bank)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT COALESCE(MAX(last_thought_number),0)+1 FROM {} WHERE bank_id=$1",
            s.qualify("sessions")
        )))
        .bind(bank)
        .fetch_one(&mut **tx)
        .await
        .map_err(db)
    }
    /// Append a completed moment and optionally its thought.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn record_session_moment(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        at: Timestamp,
        record: &Value,
        thought: Option<(i32, i32, &Value)>,
    ) -> Result<()> {
        let table = s.qualify("session_moments");
        let (seq, number, note) =
            thought.map_or((None, None, None), |(a, b, c)| (Some(a), Some(b), Some(c)));
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,session_id,seq,at,thought_seq,thought_number,record,thought) SELECT $1,$2,coalesce(max(seq),0)+1,$3,$4,$5,$6,$7 FROM {table} WHERE bank_id=$1 AND session_id=$2")))
            .bind(bank).bind(id).bind(to_pg_time(at)?).bind(seq).bind(number).bind(record).bind(note).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }
    /// Project the session detail, recent moments, and full thought log.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_details(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        save_every: i64,
    ) -> Result<Option<Value>> {
        let mut conn = self.acquire().await?;
        let table = s.qualify("sessions");
        let turns = s.qualify("session_turns");
        let row=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT {SESSION_HEADER_COLUMNS},coalesce(s.watch_state->>'goal','') AS goal,coalesce(s.watch_state->'files','[]') AS files,turns_since_save,last_turn_end,(SELECT t.message_id FROM {turns} t WHERE t.bank_id=$1 AND t.session_id=$2 AND t.seq=s.last_seq) AS last_id FROM {table} s WHERE bank_id=$1 AND session_id=$2"))).bind(bank).bind(id).fetch_optional(&mut *conn).await.map_err(db)?;
        let Some(row) = row else {
            return Ok(None);
        };
        let header = SessionHeader::from_row(&row)?;
        let last: Option<String> = row.try_get("last_id").map_err(db)?;
        let last_end: Option<String> = row.try_get("last_turn_end").map_err(db)?;
        let mut detail = header.summary(Timestamp::now());
        detail["request"] = json!(row.try_get::<String, _>("goal").map_err(db)?);
        detail["files"] = row.try_get("files").map_err(db)?;
        detail["turn_open"] = json!(last.is_some() && last != last_end);
        detail["outcomes"] = json!(header.outcomes);
        detail["thoughts"] = json!(Self::session_notes(&mut conn, s, bank, id, 0).await?);
        detail["recent_moments"] =
            json!(Self::recent_session_moments(&mut conn, s, bank, id).await?);
        detail["turns_since_save"] = json!(row.try_get::<i32, _>("turns_since_save").map_err(db)?);
        detail["save_every_turns"] = json!(save_every);
        Ok(Some(detail))
    }
    /// Check only the existence bit before a turn range read.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_exists(&self, s: &Schema<'_>, bank: &str, id: &str) -> Result<bool> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND session_id=$2)",
            s.qualify("sessions")
        )))
        .bind(bank)
        .bind(id)
        .fetch_one(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }
    /// Check whether a bank has any observations for watcher retrieval.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_has_observations(&self, s: &Schema<'_>, bank: &str) -> Result<bool> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND fact_type='observation')",
            s.qualify("memory_units")
        )))
        .bind(bank)
        .fetch_one(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }
    /// Read narrow provenance for cited memories and observation sources.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_cited_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[uuid::Uuid],
    ) -> Result<Vec<Value>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let table = s.qualify("memory_units");
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH wanted AS (SELECT unnest($2::uuid[]) AS id UNION SELECT unnest(source_memory_ids) FROM {table} WHERE bank_id=$1 AND id=ANY($2)) SELECT jsonb_build_object('id',m.id,'text',m.text,'chunk_id',m.chunk_id,'document_id',m.document_id,'mentioned_at',m.mentioned_at,'source_memory_ids',m.source_memory_ids) FROM wanted JOIN {table} m ON m.bank_id=$1 AND m.id=wanted.id")))
            .bind(bank).bind(ids).fetch_all(&mut *self.acquire().await?).await.map_err(db)
    }
    /// Read note wording, chronology and feedback without the reasoning trace.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_note_evidence(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Vec<Value>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_object('number',thought_number,'text',thought->'text','memory_ids',thought->'memory_ids','feedback',thought->'feedback','created_at',thought->'created_at') FROM {} WHERE bank_id=$1 AND session_id=$2 AND thought_seq IS NOT NULL ORDER BY thought_seq",s.qualify("session_moments")))).bind(bank).bind(id).fetch_all(&mut *self.acquire().await?).await.map_err(db)
    }
    /// Load earlier set-aside thought wording by bank-wide number.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_numbered_notes(
        &self,
        s: &Schema<'_>,
        bank: &str,
        numbers: &[i32],
    ) -> Result<Vec<Value>> {
        if numbers.is_empty() {
            return Ok(Vec::new());
        }
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_object('text',thought->'text') FROM {} WHERE bank_id=$1 AND thought_number=ANY($2) ORDER BY thought_number",s.qualify("session_moments")))).bind(bank).bind(numbers).fetch_all(&mut *self.acquire().await?).await.map_err(db)
    }
    /// List session summaries and count the bank-wide matching sessions and verdicts.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn list_sessions(
        &self,
        s: &Schema<'_>,
        bank: &str,
        f: &SessionListFilter,
    ) -> Result<Value> {
        let table = s.qualify("sessions");
        let moments = s.qualify("session_moments");
        let like = f.q.as_deref().filter(|q| !q.is_empty()).map(|q| {
            format!(
                "%{}%",
                q.to_lowercase()
                    .replace('\\', "\\\\")
                    .replace('%', "\\%")
                    .replace('_', "\\_")
            )
        });
        let number =
            f.q.as_deref()
                .and_then(|q| q.trim().trim_start_matches('#').parse::<i32>().ok());
        let start = f.start.map(to_pg_time).transpose()?;
        let end = f.end.map(to_pg_time).transpose()?;
        let filter = format!(
            "s.bank_id=$1 AND ($2::text IS NULL OR lower(s.session_id) LIKE $2 ESCAPE '\\' OR EXISTS (SELECT 1 FROM {moments} m WHERE m.bank_id=$1 AND m.session_id=s.session_id AND m.thought_number=$3)) AND ($4::timestamptz IS NULL OR s.updated_at >= $4) AND ($5::timestamptz IS NULL OR s.updated_at < $5)"
        );
        let agg=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT count(*) AS n,coalesce(sum(thought_count),0) AS thoughts,coalesce(sum((verdicts->>'used')::bigint),0)::bigint AS used,coalesce(sum((verdicts->>'known')::bigint),0)::bigint AS known,coalesce(sum((verdicts->>'all_clear')::bigint),0)::bigint AS all_clear,coalesce(sum((verdicts->>'outdated')::bigint),0)::bigint AS outdated FROM {table} s WHERE {filter}")))
            .bind(bank).bind(&like).bind(number).bind(start).bind(end).fetch_one(&mut *self.acquire().await?).await.map_err(db)?;
        let mut totals = BTreeMap::new();
        for verdict in ["used", "known", "all_clear", "outdated"] {
            let n: i64 = agg.try_get(verdict).map_err(db)?;
            if n > 0 {
                totals.insert(verdict, n);
            }
        }
        let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT {SESSION_HEADER_COLUMNS} FROM {table} s WHERE {filter} ORDER BY updated_at DESC,session_id LIMIT $6 OFFSET $7"))).bind(bank).bind(&like).bind(number).bind(start).bind(end).bind(f.limit).bind(f.offset).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        let now = Timestamp::now();
        let items = rows
            .into_iter()
            .map(|r| SessionHeader::from_row(&r).map(|r| r.summary(now)))
            .collect::<Result<Vec<_>>>()?;
        Ok(
            json!({"items":items,"total":agg.try_get::<i64,_>("n").map_err(db)?,"limit":f.limit,"offset":f.offset,"totals":{"thought_count":agg.try_get::<i64,_>("thoughts").map_err(db)?,"verdicts":totals}}),
        )
    }
    /// Search stored searchable turn text with the reference native IDF ranking.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn search_session_turns(
        &self,
        s: &Schema<'_>,
        bank: &str,
        f: &SessionSearch,
    ) -> Result<Value> {
        let turns = s.qualify("session_turns");
        let sessions = s.qualify("sessions");
        // Match on IDF-filtered terms in the same bounded native ranking pool as the reference.
        let mut query =
            QueryBuilder::new("WITH n AS (SELECT coalesce(sum(last_seq),0)::float8 AS n FROM ");
        query.push(&sessions).push(" WHERE bank_id=").push_bind(bank)
            .push("), df AS (SELECT w.w,df.df FROM (SELECT DISTINCT unnest(tsvector_to_array(to_tsvector('simple',")
            .push_bind(&f.query).push(")))) AS w(w), LATERAL (SELECT count(*)::float8 AS df FROM (SELECT 1 FROM ")
            .push(&turns).push(" t WHERE t.bank_id=").push_bind(bank)
            .push(" AND t.search_vector @@ to_tsquery('simple',quote_literal(w.w)) LIMIT 50000) m) df WHERE df.df>0), weights AS (SELECT df.w,ln(1+greatest(n.n-df.df,0)/(df.df+0.5)+0.5/(df.df+0.5)) AS idf FROM df,n), terms AS(SELECT * FROM weights WHERE idf >= least((SELECT max(idf)*0.5 FROM weights),2.0)), tq AS (SELECT to_tsquery('simple',string_agg(quote_literal(w),' | ')) AS q FROM terms), pool AS (SELECT t.session_id,t.seq FROM ")
            .push(&turns).push(" t WHERE t.bank_id=").push_bind(bank).push(" AND t.search_vector @@ (SELECT q FROM tq)");
        if !f.session_ids.is_empty() {
            query
                .push(" AND t.session_id=ANY(")
                .push_bind(&f.session_ids)
                .push(")");
        }
        if let Some(start) = f.start {
            query
                .push(" AND t.created_at >= ")
                .push_bind(to_pg_time(start)?);
        }
        if let Some(end) = f.end {
            query
                .push(" AND t.created_at < ")
                .push_bind(to_pg_time(end)?);
        }
        if let Some(role) = f.role {
            query.push(" AND t.role=").push_bind(role.as_str());
        }
        query.push(" ORDER BY t.created_at DESC LIMIT 2000), ranked AS(SELECT t.session_id,t.seq,row_number() OVER(ORDER BY (SELECT coalesce(sum(w.idf),0) FROM terms w WHERE t.search_vector @@ to_tsquery('simple',quote_literal(w.w))) DESC,ts_rank_cd(t.search_vector,(SELECT q FROM tq)) DESC,t.created_at DESC,t.session_id,t.seq DESC) AS rnk FROM pool p JOIN ")
            .push(&turns).push(" t ON t.bank_id=").push_bind(bank).push(" AND t.session_id=p.session_id AND t.seq=p.seq), page AS(SELECT * FROM ranked ORDER BY rnk LIMIT ").push_bind(f.limit+1).push(") SELECT t.session_id,t.seq,t.role,t.created_at,t.text,p.rnk FROM page p JOIN ").push(&turns).push(" t ON t.bank_id=").push_bind(bank).push(" AND t.session_id=p.session_id AND t.seq=p.seq ORDER BY p.rnk");
        let rows = query
            .build()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        let more = rows.len() > usize::try_from(f.limit).unwrap_or(0);
        let texts = rows
            .iter()
            .map(|r| {
                r.try_get::<Option<String>, _>("text")
                    .map(|t| index_text(t.as_deref().unwrap_or("")))
                    .map_err(db)
            })
            .collect::<Result<Vec<_>>>()?;
        let snippets:Vec<Option<String>>=sqlx::query_scalar("SELECT ts_headline('simple',x,(SELECT to_tsquery('simple',string_agg(quote_literal(w),' | ')) FROM unnest(tsvector_to_array(to_tsvector('simple',$1))) w),'MaxWords=32, MinWords=16, StartSel=\"\", StopSel=\"\"') FROM unnest($2::text[]) WITH ORDINALITY u(x,i) ORDER BY i")
            .bind(&f.query).bind(texts).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        let mut hits = Vec::new();
        for (r, snippet) in rows
            .into_iter()
            .zip(snippets)
            .take(usize::try_from(f.limit).unwrap_or(0))
        {
            let rank: i64 = r.try_get("rnk").map_err(db)?;
            #[allow(clippy::cast_precision_loss)]
            let score = (1_000_000.0 / (60 + rank) as f64).round() / 1_000_000.0;
            hits.push(json!({"session_id":r.try_get::<String,_>("session_id").map_err(db)?,"seq":r.try_get::<i64,_>("seq").map_err(db)?,"role":r.try_get::<String,_>("role").map_err(db)?,"at":moment(&r,"created_at")?,"snippet":snippet.unwrap_or_default().trim(),"score":score}));
        }
        Ok(json!({"hits":hits,"more":more}))
    }
    /// Remove the session and its turns and moments atomically, preserving its document.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn delete_session(&self, s: &Schema<'_>, bank: &str, id: &str) -> Result<bool> {
        crate::bank_commit!(self, s, bank, async |tx| {
            let n = sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {} WHERE bank_id=$1 AND session_id=$2",
                s.qualify("sessions")
            )))
            .bind(bank)
            .bind(id)
            .execute(&mut **tx)
            .await
            .map_err(db)?
            .rows_affected();
            for table in ["session_turns", "session_moments"] {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DELETE FROM {} WHERE bank_id=$1 AND session_id=$2",
                    s.qualify(table)
                )))
                .bind(bank)
                .bind(id)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
            }
            Ok(n > 0)
        })
        .await
    }
    /// Check whether a prior save submitted its identified retain operation.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn session_operation_exists_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: uuid::Uuid,
    ) -> Result<bool> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND operation_id=$2 AND operation_type='retain')",s.qualify("async_operations")))).bind(bank).bind(id).fetch_one(&mut **tx).await.map_err(db)
    }
    /// Queue a waiting sync or wake an existing deferred task.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn queue_session_sync_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        operation: &NewOperation,
        wake: bool,
    ) -> Result<()> {
        let table = s.qualify("async_operations");
        let pending:Option<uuid::Uuid>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT operation_id FROM {table} WHERE bank_id=$1 AND operation_type='session_sync' AND status='pending' AND task_payload->>'session_id'=$2 LIMIT 1 FOR UPDATE")))
            .bind(bank).bind(id).fetch_optional(&mut **tx).await.map_err(db)?;
        if let Some(pending) = pending {
            if wake {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "UPDATE {table} SET next_retry_at=NULL WHERE bank_id=$1 AND operation_id=$2"
                )))
                .bind(bank)
                .bind(pending)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
                notify_work(tx, s).await?;
            }
        } else {
            Self::insert_operation_in(tx, s, bank, operation).await?;
        }
        Ok(())
    }
    /// Drop up to the provided limit of old session moment or saved turn rows.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn prune_session_rows(
        &self,
        s: &Schema<'_>,
        cutoff: Timestamp,
        limit: i64,
        turns: bool,
    ) -> Result<u64> {
        if limit <= 0 {
            return Ok(0);
        }
        let cutoff = to_pg_time(cutoff)?;
        let sql = if turns {
            let table = s.qualify("session_turns");
            let sessions = s.qualify("sessions");
            format!(
                "DELETE FROM {table} WHERE ctid IN (SELECT t.ctid FROM {table} t JOIN {sessions} s USING(bank_id,session_id) WHERE t.created_at<$1 AND (t.seq<=s.saved_seq OR coalesce((s.settings->>'document')::boolean,true)=false) ORDER BY t.created_at LIMIT $2 FOR UPDATE OF t SKIP LOCKED)"
            )
        } else {
            let table = s.qualify("session_moments");
            format!(
                "DELETE FROM {table} WHERE ctid IN (SELECT ctid FROM {table} WHERE at<$1 ORDER BY at LIMIT $2 FOR UPDATE SKIP LOCKED)"
            )
        };
        Ok(sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
            .bind(cutoff)
            .bind(limit)
            .execute(&mut *self.acquire().await?)
            .await
            .map_err(db)?
            .rows_affected())
    }
    /// Drop an age-based maintenance batch from each session detail table.
    ///
    /// # Errors
    /// Returns database errors or invalid stored data.
    pub async fn prune_sessions(&self, s: &Schema<'_>, days: i64) -> Result<u64> {
        if days <= 0 {
            return Ok(0);
        }
        let cutoff = Timestamp::now()
            .checked_sub(std::time::Duration::from_secs(
                u64::try_from(days).unwrap_or(0).saturating_mul(86_400),
            ))
            .unwrap_or(Timestamp::MIN);
        let notes = self.prune_session_rows(s, cutoff, 1000, false).await?;
        let turns = self.prune_session_rows(s, cutoff, 1000, true).await?;
        Ok(notes + turns)
    }
}

/// Index the first and last 4 KiB of a long turn, at character boundaries.
fn index_text(text: &str) -> String {
    if text.len() <= 8192 {
        return text.to_owned();
    }
    let first = text.char_indices().nth(4096).map_or(text.len(), |(i, _)| i);
    let last = text.char_indices().rev().nth(4095).map_or(0, |(i, _)| i);
    format!("{} {}", &text[..first], &text[last..])
}
