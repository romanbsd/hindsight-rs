use crate::{ApiError, ApiResult, AppState, contract, error::validation};
use axum::{
    body::Bytes,
    extract::{FromRequest, FromRequestParts, MatchedPath, Path, Request},
    http::request::Parts,
};
use hs_core::{Error, RequestContext};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

#[derive(Clone, Default)]
pub(crate) struct Ignored(pub Arc<Mutex<BTreeSet<String>>>);
impl Ignored {
    pub(crate) fn keys(&self, keys: Vec<String>) {
        if !keys.is_empty()
            && let Ok(mut ignored) = self.0.lock()
        {
            ignored.extend(keys);
        }
    }
}

/// Bank ID resolved against the current schema for this request.
pub(crate) struct ResolvedBank {
    pub bank: String,
    pub identity: Option<(uuid::Uuid, String)>,
}
impl ResolvedBank {
    pub async fn resolve(state: &AppState, bank: &str, ctx: &RequestContext) -> ApiResult<Self> {
        Ok(
            match state.store.resolve_bank(&state.schema(ctx)?, bank).await? {
                Some((bank, internal_id, kind)) => Self {
                    bank,
                    identity: Some((internal_id, kind)),
                },
                None => Self {
                    bank: bank.to_owned(),
                    identity: None,
                },
            },
        )
    }
    pub fn is_knowledge(&self) -> bool {
        self.identity
            .as_ref()
            .is_some_and(|(_, kind)| kind == "knowledge")
    }
    pub fn into_path(self, mut ctx: RequestContext, params: PathParams) -> BankPath {
        ctx.trace_bank_identity = self
            .identity
            .as_ref()
            .map(|(id, _)| (self.bank.clone(), *id));
        BankPath {
            bank: self.bank,
            ctx,
            params,
            exists: self.identity.is_some(),
        }
    }
}

/// Common MCP paths have zero or one parameter. HTTP paths can carry arbitrary
/// named parameters, including those used by the wider HTTP surface.
#[derive(Default)]
pub(crate) enum PathParams {
    #[default]
    None,
    Single(&'static str, String),
    Http(BTreeMap<String, String>),
}

impl PathParams {
    fn get(&self, key: &str) -> Option<&str> {
        match self {
            Self::Single(name, value) if *name == key => Some(value),
            Self::Http(params) => params.get(key).map(String::as_str),
            _ => None,
        }
    }
}

/// Canonical bank ID, resource path parameters and request context.
pub(crate) struct BankPath {
    pub bank: String,
    pub ctx: RequestContext,
    params: PathParams,
    pub exists: bool,
}
impl BankPath {
    pub fn require_bank(&self) -> ApiResult<()> {
        if self.exists {
            Ok(())
        } else {
            Err(Error::NotFound("Bank not found".into()).into())
        }
    }
    pub fn require_named_bank(&self) -> ApiResult<()> {
        if self.exists {
            Ok(())
        } else {
            Err(Error::NotFound(format!("Bank '{}' not found", self.bank)).into())
        }
    }
    pub fn scope(&self) -> hs_store::tags::TagFilter {
        self.scoped(hs_store::tags::TagFilter::default())
    }
    pub fn scoped(&self, filter: hs_store::tags::TagFilter) -> hs_store::tags::TagFilter {
        hs_engine::ext::scoped_filter(&self.ctx, filter)
    }
    pub fn name(&self, key: &str) -> ApiResult<&str> {
        self.params
            .get(key)
            .ok_or_else(|| validation(json!(["path", key]), "Field required", "missing"))
    }
}
impl FromRequestParts<Arc<AppState>> for BankPath {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut Parts, state: &Arc<AppState>) -> ApiResult<Self> {
        let Path(mut params) = Path::<BTreeMap<String, String>>::from_request_parts(parts, state)
            .await
            .map_err(|error| validation(json!(["path"]), error.to_string(), "value_error"))?;
        let bank = params
            .remove("bank_id")
            .ok_or_else(|| validation(json!(["path", "bank_id"]), "Field required", "missing"))?;
        if bank.contains('\0') {
            return Err(Error::BadRequest("Bank ID contains NUL".into()).into());
        }
        let mut ctx = parts
            .extensions
            .get::<RequestContext>()
            .cloned()
            .unwrap_or_default();
        let resolved = ResolvedBank::resolve(state, &bank, &ctx).await?;
        if let Some(capture) = parts.extensions.get::<crate::audit::Capture>() {
            capture.begin(state, &resolved, &ctx).await;
        }
        if state.engine.validator().is_some() {
            let policy = operation(parts).map_or_else(
                || {
                    contract::OperationPolicy::new(
                        "bank_operation",
                        !matches!(
                            parts.method,
                            axum::http::Method::GET | axum::http::Method::HEAD
                        ),
                    )
                },
                |operation| operation.policy,
            );
            authorize_operation(
                state,
                &resolved.bank,
                policy,
                resolved.identity.is_none(),
                &mut ctx,
                parts
                    .headers
                    .get(axum::http::header::CONTENT_LENGTH)
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| value.parse().ok()),
            )
            .await?;
        }
        if resolved.is_knowledge() {
            return Err(Error::BadRequest(format!(
                "'{}' is a knowledge bank; use /v1/default/knowledge-banks/{}",
                resolved.bank, resolved.bank
            ))
            .into());
        }
        Ok(resolved.into_path(ctx, PathParams::Http(params)))
    }
}

#[derive(Clone, Copy)]
struct ResolvedOperation(Option<&'static contract::Operation>);

pub(crate) fn operation(parts: &Parts) -> Option<&'static contract::Operation> {
    if let Some(cached) = parts.extensions.get::<ResolvedOperation>() {
        return cached.0;
    }
    let path = parts.extensions.get::<MatchedPath>()?.as_str();
    let method = match parts.method {
        axum::http::Method::GET | axum::http::Method::HEAD => "get",
        axum::http::Method::POST => "post",
        axum::http::Method::PATCH => "patch",
        axum::http::Method::PUT => "put",
        axum::http::Method::DELETE => "delete",
        _ => return None,
    };
    contract::operation(path, method)
}

fn deserialize<T: DeserializeOwned>(value: Value, root: &str) -> ApiResult<T> {
    serde_path_to_error::deserialize(value).map_err(|error| {
        let mut loc = vec![json!(root)];
        for segment in error.path() {
            use serde_path_to_error::Segment;
            loc.push(match segment {
                Segment::Seq { index } => json!(index),
                Segment::Map { key } => json!(key),
                Segment::Enum { variant } => json!(variant),
                Segment::Unknown => json!("?"),
            });
        }
        validation(json!(loc), error.inner().to_string(), "value_error")
    })
}

pub(crate) struct ApiJson<T>(pub T);
impl<T: DeserializeOwned> FromRequest<Arc<AppState>> for ApiJson<T> {
    type Rejection = ApiError;
    async fn from_request(request: Request, state: &Arc<AppState>) -> ApiResult<Self> {
        let (parts, body) = request.into_parts();
        let op = operation(&parts);

        let ignored = parts.extensions.get::<Ignored>().cloned();
        let audit = parts.extensions.get::<crate::audit::Capture>().cloned();
        let bytes = Bytes::from_request(Request::from_parts(parts, body), state)
            .await
            .map_err(|error| Error::Rejected {
                status: error.status().as_u16(),
                reason: error.body_text(),
            })?;
        let value = if bytes.is_empty() {
            if op.is_some_and(|op| op.body_required) {
                return Err(validation(json!(["body"]), "Field required", "missing"));
            }
            Value::Null
        } else {
            serde_json::from_slice(&bytes)
                .map_err(|error| validation(json!(["body"]), error.to_string(), "json_invalid"))?
        };
        if let Some(capture) = audit {
            capture.request(&value);
        }
        Self::from_value(value, op, ignored)
    }
}

impl<T: DeserializeOwned> ApiJson<T> {
    pub(crate) fn from_value(
        mut value: Value,
        op: Option<&contract::Operation>,
        ignored: Option<Ignored>,
    ) -> ApiResult<Self> {
        if let Some(op) = op
            && let Some(props) = op.body_fields
            && let Some(fields) = value.as_object_mut()
        {
            let mut unknown = Vec::new();
            fields.retain(|key, _| {
                let known = props.contains_key(key) || op.accepts_native_body_field(key);
                if !known && ignored.is_some() {
                    unknown.push(key.clone());
                }
                known
            });
            if let Some(ignored) = ignored {
                ignored.keys(unknown);
            }
            for field in &op.required_body_fields {
                if !fields.contains_key(*field) {
                    return Err(validation(
                        json!(["body", field]),
                        "Field required",
                        "missing",
                    ));
                }
            }
        }
        deserialize(value, "body").map(Self)
    }
}

#[derive(Clone)]
struct QueryError {
    key: String,
    message: &'static str,
    kind: &'static str,
}
impl QueryError {
    fn response(self) -> ApiError {
        validation(json!(["query", self.key]), self.message, self.kind)
    }
}
#[derive(Clone)]
struct ParsedQuery(std::result::Result<Value, QueryError>);

pub(crate) fn prepare_query(
    parts: &mut Parts,
    ignored: Option<&Ignored>,
    operation: Option<&'static contract::Operation>,
) {
    let parsed = if operation.is_none()
        || (parts.uri.query().is_none() && operation.is_some_and(|op| !op.has_query))
    {
        Ok(Value::Object(serde_json::Map::new()))
    } else {
        parse_query(parts, operation, ignored)
    };
    parts.extensions.insert(ResolvedOperation(operation));
    parts.extensions.insert(ParsedQuery(parsed));
}

pub(crate) struct ApiQuery<T>(pub T);
impl<T: DeserializeOwned + Send> FromRequestParts<Arc<AppState>> for ApiQuery<T> {
    type Rejection = ApiError;
    fn from_request_parts(
        parts: &mut Parts,
        _: &Arc<AppState>,
    ) -> impl std::future::Future<Output = ApiResult<Self>> + Send {
        let value = parts.extensions.remove::<ParsedQuery>().map_or_else(
            || parse_query(parts, operation(parts), None),
            |query| query.0,
        );
        std::future::ready(
            value
                .map_err(QueryError::response)
                .and_then(|value| deserialize(value, "query"))
                .map(Self),
        )
    }
}

impl<T: DeserializeOwned> ApiQuery<T> {
    pub(crate) fn from_values(
        mut args: serde_json::Map<String, Value>,
        operation: Option<&contract::Operation>,
    ) -> ApiResult<Self> {
        use contract::QueryKind;
        let mut error = None;
        args.retain(|key, value| {
            let Some(parameter) = operation
                .and_then(|op| op.parameters.get(key.as_str()))
                .and_then(Option::as_ref)
            else {
                return false;
            };
            if error.is_some() {
                return false;
            }
            let parsed = match (parameter.kind, std::mem::take(value)) {
                (_, Value::Null) => return false,
                (_, Value::Array(array)) if array.is_empty() => return false,
                (QueryKind::Array, Value::Array(mut array)) => {
                    for item in &mut array {
                        if !item.is_string() {
                            *item = Value::String(query_text(std::mem::take(item)));
                        }
                    }
                    Ok(Value::Array(array))
                }
                (QueryKind::Array, value) => {
                    Ok(Value::Array(vec![Value::String(query_text(value))]))
                }
                (kind, Value::Array(array)) => array
                    .into_iter()
                    .try_fold(Value::Null, |_, value| query_scalar(kind, value)),
                (kind, value) => query_scalar(kind, value),
            };
            match parsed {
                Ok(parsed) => {
                    *value = parsed;
                    true
                }
                Err((message, kind)) => {
                    error = Some(QueryError {
                        key: key.clone(),
                        message,
                        kind,
                    });
                    false
                }
            }
        });
        if let Some(error) = error {
            return Err(error.response());
        }
        finish_query(args, operation)
            .map_err(QueryError::response)
            .and_then(|value| deserialize(value, "query"))
            .map(Self)
    }
}

fn query_text(value: Value) -> String {
    match value {
        Value::String(value) => value,
        other => other.to_string(),
    }
}

fn query_scalar(
    kind: contract::QueryKind,
    value: Value,
) -> Result<Value, (&'static str, &'static str)> {
    use contract::QueryKind;
    match (kind, value) {
        (QueryKind::Integer, Value::Number(number)) if number.is_i64() => Ok(Value::Number(number)),
        (QueryKind::Boolean, Value::Bool(value)) => Ok(Value::Bool(value)),
        (QueryKind::Integer, value) => query_text(value)
            .parse::<i64>()
            .map(Value::from)
            .map_err(|_| ("Invalid integer", "int_parsing")),
        (QueryKind::Boolean, value) => match query_text(value).to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" | "t" | "y" => Ok(Value::Bool(true)),
            "false" | "0" | "no" | "off" | "f" | "n" => Ok(Value::Bool(false)),
            _ => Err(("Invalid boolean", "bool_parsing")),
        },
        (_, value) => Ok(Value::String(query_text(value))),
    }
}

fn parse_query(
    parts: &Parts,
    operation: Option<&contract::Operation>,
    ignored: Option<&Ignored>,
) -> std::result::Result<Value, QueryError> {
    use contract::QueryKind;
    let mut values = serde_json::Map::new();
    let mut unknown = Vec::new();
    let mut error = None;
    for (key, value) in
        url::form_urlencoded::parse(parts.uri.query().unwrap_or_default().as_bytes())
    {
        let Some(parameter) = operation.and_then(|op| op.parameters.get(key.as_ref())) else {
            if operation.is_some() && ignored.is_some() {
                unknown.push(key.into_owned());
            }
            continue;
        };
        let Some(parameter) = parameter else {
            continue;
        };
        if error.is_some() {
            continue;
        }
        if matches!(parameter.kind, QueryKind::Array) {
            let entry = values
                .entry(key.into_owned())
                .or_insert_with(|| Value::Array(Vec::new()));
            if let Some(array) = entry.as_array_mut() {
                array.push(Value::String(value.into_owned()));
            }
            continue;
        }
        let parsed = query_scalar(parameter.kind, Value::String(value.into_owned()));
        match parsed {
            Ok(parsed) => {
                values.insert(key.into_owned(), parsed);
            }
            Err((message, kind)) => {
                error = Some(QueryError {
                    key: key.into_owned(),
                    message,
                    kind,
                });
            }
        }
    }
    if let Some(ignored) = ignored
        && !unknown.is_empty()
    {
        ignored.keys(unknown);
    }
    if let Some(error) = error {
        return Err(error);
    }
    finish_query(values, operation)
}

fn finish_query(
    mut values: serde_json::Map<String, Value>,
    operation: Option<&contract::Operation>,
) -> std::result::Result<Value, QueryError> {
    if let Some(operation) = operation {
        for &key in &operation.required_query_fields {
            if !values.contains_key(key) {
                return Err(QueryError {
                    key: key.into(),
                    message: "Field required",
                    kind: "missing",
                });
            }
        }
        for &(key, default) in &operation.query_defaults {
            if !values.contains_key(key) {
                values.insert(key.to_owned(), default.clone());
            }
        }
    }
    Ok(Value::Object(values))
}

#[cfg(test)]
mod body_benchmark {
    use super::*;
    use serde::Deserialize;
    use std::{hint::black_box, time::Instant};

    #[derive(Debug, Deserialize, PartialEq)]
    struct Item {
        content: String,
        tags: Vec<String>,
        metadata: BTreeMap<String, String>,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct Body {
        items: Vec<Item>,
        #[serde(default)]
        r#async: bool,
    }

    #[test]
    #[ignore = "release benchmark for typed HTTP body candidate"]
    fn benchmark_http_body() {
        let body = json!({"items":(0..100).map(|i|json!({"content":format!("{i}: {}","body ".repeat(100)),"tags":["a","b"],"metadata":{"document":"name"}})).collect::<Vec<_>>(),"async":true,"unknown":42});
        let bytes = serde_json::to_vec(&body).unwrap();
        let retained = |bytes: &[u8]| -> Body {
            let mut value: Value = serde_json::from_slice(bytes).unwrap();
            value
                .as_object_mut()
                .unwrap()
                .retain(|key, _| matches!(key.as_str(), "items" | "async"));
            deserialize(value, "body").unwrap()
        };
        let direct = |bytes: &[u8]| -> Body {
            let mut parser = serde_json::Deserializer::from_slice(bytes);
            let result = serde_path_to_error::deserialize(&mut parser).unwrap();
            parser.end().unwrap();
            result
        };
        assert_eq!(retained(&bytes), direct(&bytes));
        let start = Instant::now();
        for _ in 0..1000 {
            black_box(retained(black_box(&bytes)));
        }
        let baseline = start.elapsed();
        let start = Instant::now();
        for _ in 0..1000 {
            black_box(direct(black_box(&bytes)));
        }
        eprintln!(
            "17 direct typed body (valid inputs, excludes ignored-field reporting): {baseline:?} -> {:?}",
            start.elapsed()
        );
        let duplicate = br#"{"items":[],"async":false,"async":true}"#;
        assert!(retained(duplicate).r#async);
        assert!(serde_json::from_slice::<Body>(duplicate).is_err());
    }
}

#[cfg(test)]
mod query_tests {
    use super::*;

    #[test]
    fn direct_query_preserves_http_repeated_values_and_defaults() {
        let op = contract::operation("/v1/default/banks/{bank_id}/memories/list", "get");
        let request = axum::http::Request::builder()
            .uri("/v1/default/banks/b/memories/list?tags=alpha&tags=two+words&limit=18&offset=2&q=Rust")
            .body(()).unwrap();
        let (parts, ()) = request.into_parts();
        let expected = parse_query(&parts, op, None)
            .map_err(QueryError::response)
            .unwrap();
        let actual = ApiQuery::<Value>::from_values(
            json!({"tags":["alpha","two words"],"limit":18,"offset":2,"q":"Rust","extra":"ignored"}).as_object().unwrap().clone(), op
        ).unwrap().0;
        assert_eq!(actual, expected);
        let args = json!({"limit":[1,"oops",2]}).as_object().unwrap().clone();
        assert!(ApiQuery::<Value>::from_values(args, op).is_err());
        let args = json!({"tags":[],"offset":null})
            .as_object()
            .unwrap()
            .clone();
        let (parts, ()) = axum::http::Request::builder()
            .uri("/v1/default/banks/b/memories/list")
            .body(())
            .unwrap()
            .into_parts();
        assert_eq!(
            ApiQuery::<Value>::from_values(args, op).unwrap().0,
            parse_query(&parts, op, None)
                .map_err(QueryError::response)
                .unwrap()
        );
    }
}

/// Common HTTP/MCP authorization. The validator's scope comes from the
/// authenticated request, never from client-supplied query arguments.
pub(crate) async fn authorize_operation(
    state: &AppState,
    bank: &str,
    policy: contract::OperationPolicy,
    missing_bank: bool,
    ctx: &mut RequestContext,
    content_length: Option<u64>,
) -> ApiResult<()> {
    let Some(validator) = state.engine.validator() else {
        return Ok(());
    };
    if let Some(operation) = policy.precheck {
        validator
            .precheck(hs_engine::ext::Precheck {
                access: hs_engine::ext::BankAccess {
                    bank,
                    operation,
                    ctx,
                },
                content_length,
            })
            .await
            .accepted()?;
    }
    state
        .engine
        .authorize_bank(
            bank,
            policy.name,
            policy.write,
            missing_bank && policy.creates,
            ctx,
        )
        .await?;
    if !policy.permits_scope(ctx) {
        return Err(
            Error::Forbidden("This operation requires unrestricted bank access".into()).into(),
        );
    }
    Ok(())
}
