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

/// Canonical bank ID, resource path parameters and request context.
pub(crate) struct BankPath {
    pub bank: String,
    pub ctx: RequestContext,
    pub params: BTreeMap<String, String>,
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
    pub fn name(&self, key: &str) -> ApiResult<&str> {
        self.params
            .get(key)
            .map(String::as_str)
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
        let ctx = parts
            .extensions
            .get::<RequestContext>()
            .cloned()
            .unwrap_or_default();
        let schema = state.schema()?;
        let resolved = state.store.resolve_bank(&schema, &bank).await?;
        let exists = resolved.is_some();
        let bank = match resolved {
            Some((canonical, _, kind)) if kind == "memory" => canonical,
            Some(_) => return Err(Error::BadRequest("Expected a memory bank".into()).into()),
            None => bank,
        };
        Ok(Self {
            bank,
            ctx,
            params,
            exists,
        })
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
        let bytes = Bytes::from_request(Request::from_parts(parts, body), state)
            .await
            .map_err(|error| Error::Rejected {
                status: error.status().as_u16(),
                reason: error.body_text(),
            })?;
        let mut value = if bytes.is_empty() {
            if op.is_some_and(|op| op.body_required) {
                return Err(validation(json!(["body"]), "Field required", "missing"));
            }
            Value::Null
        } else {
            serde_json::from_slice(&bytes)
                .map_err(|error| validation(json!(["body"]), error.to_string(), "json_invalid"))?
        };
        if let Some(props) = op.and_then(|op| op.body_fields)
            && let Some(fields) = value.as_object_mut()
        {
            let mut unknown = Vec::new();
            fields.retain(|key, _| {
                let known = props.contains_key(key);
                if !known && ignored.is_some() {
                    unknown.push(key.clone());
                }
                known
            });
            if let Some(ignored) = ignored {
                ignored.keys(unknown);
            }
            if let Some(op) = op {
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
        let parsed = match parameter.kind {
            QueryKind::Integer => value
                .parse::<i64>()
                .map(Value::from)
                .map_err(|_| ("Invalid integer", "int_parsing")),
            QueryKind::Boolean => match value.to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" | "t" | "y" => Ok(Value::Bool(true)),
                "false" | "0" | "no" | "off" | "f" | "n" => Ok(Value::Bool(false)),
                _ => Err(("Invalid boolean", "bool_parsing")),
            },
            QueryKind::Array => {
                let entry = values
                    .entry(key.into_owned())
                    .or_insert_with(|| Value::Array(Vec::new()));
                if let Some(array) = entry.as_array_mut() {
                    array.push(Value::String(value.into_owned()));
                }
                continue;
            }
            QueryKind::Text => Ok(Value::String(value.into_owned())),
        };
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
        for (&key, parameter) in &operation.parameters {
            if let Some(default) = parameter.as_ref().and_then(|param| param.default)
                && !values.contains_key(key)
            {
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
