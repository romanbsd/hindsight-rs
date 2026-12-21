use axum::{
    Json,
    http::{HeaderName, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use hs_core::Error;
use serde_json::json;

/// Transport representation of a Hindsight error.
#[derive(Debug)]
pub struct ApiError(pub Error);

pub type ApiResult<T> = Result<T, ApiError>;

impl From<Error> for ApiError {
    fn from(error: Error) -> Self {
        Self(error)
    }
}

pub(crate) fn public_detail(error: &Error) -> serde_json::Value {
    match error {
        Error::Validation(value) => value.clone(),
        Error::BadRequest(message)
        | Error::NotFound(message)
        | Error::Conflict(message)
        | Error::Gone(message)
        | Error::Unauthorized(message, _)
        | Error::Forbidden(message)
        | Error::Overloaded(message)
        | Error::Upstream(message)
        | Error::Rejected {
            reason: message, ..
        } => json!(message),
        _ => json!(error.to_string()),
    }
}

impl ApiError {
    pub(crate) fn status(&self) -> StatusCode {
        match &self.0 {
            Error::BadRequest(_) => StatusCode::BAD_REQUEST,
            Error::Validation(_) | Error::ProviderContentPolicy => StatusCode::UNPROCESSABLE_ENTITY,
            Error::NotFound(_) => StatusCode::NOT_FOUND,
            Error::Conflict(_) | Error::Replan => StatusCode::CONFLICT,
            Error::Gone(_) => StatusCode::GONE,
            Error::Unauthorized(..) => StatusCode::UNAUTHORIZED,
            Error::Forbidden(_) => StatusCode::FORBIDDEN,
            Error::Overloaded(_) | Error::ProviderDeferred { .. } => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            Error::Cancelled => StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
            Error::Rejected { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
            }
            Error::Upstream(message) => {
                let message = message.to_ascii_lowercase();
                if message.contains("content_policy")
                    || message.contains("content_filter")
                    || message.contains("content policy")
                    || message.contains("content filter")
                {
                    tracing::warn!("Upstream provider refused content");
                    StatusCode::UNPROCESSABLE_ENTITY
                } else if message.contains("timed out") || message.contains("timeout") {
                    StatusCode::GATEWAY_TIMEOUT
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                }
            }
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status();
        let error = self.0;
        if status.is_server_error() {
            tracing::error!(error = ?error, "HTTP operation failed");
        }
        let detail = public_detail(&error);
        let mut response = (status, Json(json!({"detail":detail}))).into_response();
        if status == StatusCode::SERVICE_UNAVAILABLE {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        }
        if let Error::Unauthorized(_, headers) = error {
            for (name, value) in headers {
                if let (Ok(name), Ok(value)) =
                    (HeaderName::try_from(name), HeaderValue::try_from(value))
                {
                    response.headers_mut().append(name, value);
                }
            }
        }
        response
    }
}

pub(crate) fn validation(
    location: serde_json::Value,
    message: impl Into<String>,
    kind: &str,
) -> ApiError {
    let detail = serde_json::Map::from_iter([
        ("loc".into(), location),
        ("msg".into(), json!(message.into())),
        ("type".into(), json!(kind)),
    ]);
    Error::Validation(serde_json::Value::Array(vec![serde_json::Value::Object(
        detail,
    )]))
    .into()
}

pub(crate) fn missing(what: &str) -> ApiError {
    Error::NotFound(what.into()).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_error_status_and_retry_headers() {
        let cases = [
            (Error::BadRequest("bad".into()), 400),
            (Error::NotFound("missing".into()), 404),
            (Error::Conflict("conflict".into()), 409),
            (Error::Gone("gone".into()), 410),
            (Error::Forbidden("forbidden".into()), 403),
            (Error::Validation(json!([])), 422),
            (
                Error::Rejected {
                    status: 451,
                    reason: "policy".into(),
                },
                451,
            ),
            (Error::Overloaded("busy".into()), 503),
            (Error::Upstream("model timed out".into()), 504),
            (Error::Upstream("wall-clock timeout".into()), 504),
            (Error::Upstream("content_policy_violation".into()), 422),
            (Error::Cancelled, 499),
        ];
        for (error, status) in cases {
            let response = ApiError(error).into_response();
            assert_eq!(response.status().as_u16(), status);
            assert_eq!(
                response.headers().contains_key(header::RETRY_AFTER),
                status == 503
            );
        }
        let response = ApiError(Error::Unauthorized(
            "Unauthorized".into(),
            vec![("www-authenticate".into(), "Bearer".into())],
        ))
        .into_response();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(response.headers()[header::WWW_AUTHENTICATE], "Bearer");
    }
}
