//! Anthropic workload identity credentials attached through Rig HTTP middleware (D-043).

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use hs_core::{Error, Result};
use rig_core::{
    http_client::{self, Exchange, HeaderMap, HeaderValue, HttpMiddleware, StatusCode},
    wasm_compat::WasmBoxedFuture,
};
use serde::Deserialize;
use serde_json::json;
use tokio::{io::AsyncReadExt, sync::Mutex};
use url::Url;

const TOKEN_FILE_LIMIT: u64 = 64 * 1024;
const RESPONSE_LIMIT: usize = 1024 * 1024;
const OAUTH_BETA: &str = "oauth-2025-04-20";
const FEDERATION_BETA: &str = "oidc-federation-2026-04-01";

#[derive(Clone)]
pub(super) struct WorkloadIdentity(Arc<Credentials>);

struct Credentials {
    base: Url,
    endpoint: Url,
    client: reqwest::Client,
    identity_file: Option<PathBuf>,
    federation_rule: String,
    organization: String,
    service_account: Option<String>,
    workspace: Option<String>,
    token: Mutex<Option<CachedToken>>,
}

struct CachedToken {
    authorization: HeaderValue,
    refresh_at: Instant,
}

#[derive(Deserialize)]
struct TokenReply {
    access_token: String,
    token_type: String,
    expires_in: u64,
}

impl WorkloadIdentity {
    pub(super) fn from_env(base: &str, client: reqwest::Client) -> Result<Option<Self>> {
        let env = |name| std::env::var(name).ok().filter(|value| !value.is_empty());
        let federation = env("ANTHROPIC_FEDERATION_RULE_ID");
        let organization = env("ANTHROPIC_ORGANIZATION_ID");
        let identity_file = env("ANTHROPIC_IDENTITY_TOKEN_FILE").map(PathBuf::from);
        let has_inline = env("ANTHROPIC_IDENTITY_TOKEN").is_some();
        if federation.is_none() && organization.is_none() && identity_file.is_none() && !has_inline
        {
            return Ok(None);
        }
        let required = |value: Option<String>, name: &str| {
            value.ok_or_else(|| {
                Error::BadRequest(format!("Anthropic workload identity requires {name}"))
            })
        };
        if identity_file.is_none() && !has_inline {
            return Err(Error::BadRequest(
                "Anthropic workload identity requires an identity token file or environment token"
                    .into(),
            ));
        }
        let base = Url::parse(base).map_err(|_| {
            Error::BadRequest("Invalid Anthropic workload identity endpoint".into())
        })?;
        let mut endpoint = base.clone();
        endpoint.set_path(&format!(
            "{}/v1/oauth/token",
            base.path().trim_end_matches('/')
        ));
        Ok(Some(Self(Arc::new(Credentials {
            base,
            endpoint,
            client,
            identity_file,
            federation_rule: required(federation, "ANTHROPIC_FEDERATION_RULE_ID")?,
            organization: required(organization, "ANTHROPIC_ORGANIZATION_ID")?,
            service_account: env("ANTHROPIC_SERVICE_ACCOUNT_ID"),
            workspace: env("ANTHROPIC_WORKSPACE_ID"),
            token: Mutex::new(None),
        }))))
    }

    async fn authorization(&self) -> http_client::Result<HeaderValue> {
        // The lock spans token exchange to coalesce concurrent refreshes. It is
        // independent of completion calls and never held while sending a prompt.
        let mut cached = self.0.token.lock().await;
        if let Some(token) = cached
            .as_ref()
            .filter(|token| token.refresh_at > Instant::now())
        {
            return Ok(token.authorization.clone());
        }
        let token = self.0.exchange().await?;
        let header = token.authorization.clone();
        *cached = Some(token);
        Ok(header)
    }
}

impl Credentials {
    async fn identity_token(&self) -> http_client::Result<String> {
        let token = if let Some(path) = &self.identity_file {
            let file = tokio::fs::File::open(path)
                .await
                .map_err(http_client::Error::permanent)?;
            let mut bytes = Vec::new();
            file.take(TOKEN_FILE_LIMIT + 1)
                .read_to_end(&mut bytes)
                .await
                .map_err(http_client::Error::permanent)?;
            if bytes.len() > usize::try_from(TOKEN_FILE_LIMIT).unwrap_or(usize::MAX) {
                return Err(invalid("Anthropic identity token exceeds the size limit"));
            }
            String::from_utf8(bytes)
                .map_err(|_| invalid("Anthropic identity token is not UTF-8"))?
        } else {
            std::env::var("ANTHROPIC_IDENTITY_TOKEN")
                .map_err(|_| invalid("Anthropic identity token is unavailable"))?
        };
        let token = token.trim();
        if token.is_empty() || token.len() > usize::try_from(TOKEN_FILE_LIMIT).unwrap_or(usize::MAX)
        {
            return Err(invalid("Invalid Anthropic identity token length"));
        }
        Ok(token.to_owned())
    }

    async fn exchange(&self) -> http_client::Result<CachedToken> {
        let assertion = self.identity_token().await?;
        let mut body = json!({
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": assertion,
            "federation_rule_id": self.federation_rule,
            "organization_id": self.organization,
        });
        if let Some(service) = &self.service_account {
            body["service_account_id"] = json!(service);
        }
        if let Some(workspace) = &self.workspace {
            body["workspace_id"] = json!(workspace);
        }
        let mut response = self
            .client
            .post(self.endpoint.clone())
            .header("anthropic-beta", format!("{OAUTH_BETA},{FEDERATION_BETA}"))
            .json(&body)
            .send()
            .await
            .map_err(transport_error)?;
        if !response.status().is_success() {
            // The body might contain credential diagnostics. Retain only the
            // status, which Rig maps to authentication and retry semantics.
            return Err(http_client::Error::non_success_with_details(
                response.status(),
                response.headers().clone(),
                "Anthropic token exchange failed".into(),
            ));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(transport_error)? {
            if bytes.len().saturating_add(chunk.len()) > RESPONSE_LIMIT {
                return Err(invalid(
                    "Anthropic token exchange response exceeded the size limit",
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        let token: TokenReply = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("Malformed Anthropic token exchange response"))?;
        if !token.token_type.eq_ignore_ascii_case("Bearer")
            || token.access_token.is_empty()
            || token.expires_in == 0
        {
            return Err(invalid("Invalid Anthropic access token response"));
        }
        let mut authorization = HeaderValue::from_str(&format!("Bearer {}", token.access_token))
            .map_err(|_| invalid("Invalid Anthropic access token header"))?;
        authorization.set_sensitive(true);
        let ttl = Duration::from_secs(token.expires_in);
        let renew = ttl.saturating_sub(Duration::from_secs(60).min(ttl / 10));
        let refresh_at = Instant::now()
            .checked_add(renew)
            .ok_or_else(|| invalid("Invalid Anthropic token expiry"))?;
        Ok(CachedToken {
            authorization,
            refresh_at,
        })
    }
}

impl HttpMiddleware for WorkloadIdentity {
    fn before_request_headers<'a>(
        &'a self,
        exchange: Exchange<'a>,
        headers: &'a mut HeaderMap,
    ) -> WasmBoxedFuture<'a, http_client::Result<()>> {
        Box::pin(async move {
            let url = Url::parse(&exchange.uri.to_string())
                .map_err(|_| invalid("Invalid Anthropic request endpoint"))?;
            if url.origin() != self.0.base.origin() {
                return Err(invalid(
                    "Anthropic workload credentials are scoped to the configured origin",
                ));
            }
            headers.remove("x-api-key");
            headers.insert("authorization", self.authorization().await?);
            let existing = headers
                .get("anthropic-beta")
                .and_then(|header| header.to_str().ok())
                .unwrap_or_default();
            if !existing.split(',').any(|flag| flag.trim() == OAUTH_BETA) {
                let flags = if existing.is_empty() {
                    OAUTH_BETA.into()
                } else {
                    format!("{existing},{OAUTH_BETA}")
                };
                headers.insert(
                    "anthropic-beta",
                    HeaderValue::from_str(&flags)
                        .map_err(|_| invalid("Invalid Anthropic beta headers"))?,
                );
            }
            Ok(())
        })
    }

    fn after_response<'a>(
        &'a self,
        _exchange: Exchange<'a>,
        status: StatusCode,
        _headers: &'a HeaderMap,
    ) -> WasmBoxedFuture<'a, http_client::Result<()>> {
        Box::pin(async move {
            if status == StatusCode::UNAUTHORIZED {
                *self.0.token.lock().await = None;
            }
            Ok(())
        })
    }
}

fn invalid(message: &str) -> http_client::Error {
    http_client::Error::permanent(std::io::Error::other(message.to_owned()))
}

fn transport_error(error: reqwest::Error) -> http_client::Error {
    let retryable = error.is_connect() || error.is_timeout() || error.is_body();
    if retryable {
        http_client::Error::transient(error.without_url())
    } else {
        http_client::Error::permanent(error.without_url())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rig_core::http_client::{Bytes, DynHttpClient, HttpClientExt, Request};
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_partial_json, header, method, path},
    };

    #[tokio::test]
    async fn concurrent_requests_share_an_exchange_and_use_only_the_bearer() {
        let server = MockServer::start().await;
        let base = Url::parse(&server.uri()).unwrap();
        let token_file = std::env::temp_dir().join(format!(
            "hindsight-wif-{}-{}",
            std::process::id(),
            base.port().unwrap()
        ));
        tokio::fs::write(&token_file, "fixture-identity\n")
            .await
            .unwrap();
        Mock::given(method("POST"))
            .and(path("/v1/oauth/token"))
            .and(body_partial_json(json!({"assertion":"fixture-identity","federation_rule_id":"fixture-rule","organization_id":"fixture-org"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"access_token":"fixture-access","token_type":"Bearer","expires_in":3600})))
            .expect(1).mount(&server).await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("authorization", "Bearer fixture-access"))
            .respond_with(ResponseTemplate::new(200))
            .expect(2)
            .mount(&server)
            .await;
        let reqwest = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        let credential = WorkloadIdentity(Arc::new(Credentials {
            endpoint: base.join("/v1/oauth/token").unwrap(),
            base: base.clone(),
            client: reqwest.clone(),
            identity_file: Some(token_file.clone()),
            federation_rule: "fixture-rule".into(),
            organization: "fixture-org".into(),
            service_account: None,
            workspace: None,
            token: Mutex::new(None),
        }));
        let transport = DynHttpClient::new(rig_reqwest::ReqwestClient::from(reqwest))
            .with_middleware(credential);
        let model_request = || {
            Request::post(base.join("/v1/messages").unwrap().as_str())
                .header("x-api-key", "must-be-removed")
                .body(Bytes::new())
                .unwrap()
        };
        let (a, b) = tokio::join!(
            transport.send(model_request()),
            transport.send(model_request())
        );
        assert!(a.unwrap().status().is_success());
        assert!(b.unwrap().status().is_success());
        let requests = server.received_requests().await.unwrap();
        assert!(
            requests
                .iter()
                .filter(|request| request.url.path() == "/v1/messages")
                .all(|request| !request.headers.contains_key("x-api-key")
                    && request.headers["anthropic-beta"] == OAUTH_BETA)
        );
        assert!(
            transport
                .send(
                    Request::post("http://127.0.0.1:9/v1/messages")
                        .body(Bytes::new())
                        .unwrap()
                )
                .await
                .is_err()
        );
        tokio::fs::remove_file(token_file).await.unwrap();
    }
}
