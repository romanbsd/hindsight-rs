use std::{
    sync::Mutex,
    time::{Duration, SystemTime},
};

use anyhow::Context;
use hs_core::{Error, Result, config::LlmProvider};
use reqwest::{
    Client, Method, RequestBuilder, Response, StatusCode,
    header::{HeaderMap, HeaderName, HeaderValue, RETRY_AFTER},
};
use serde::de::DeserializeOwned;
use serde_json::Value;
use tokio::{sync::Semaphore, time::Instant};
use url::Url;

const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
const MAX_QUOTA_BYTES: usize = 16 * 1024;
const QUOTA_TIMEOUT: Duration = Duration::from_millis(250);
const MAX_RETRIES: usize = 10;

pub(crate) struct RetryBudget(Mutex<Duration>);

impl RetryBudget {
    pub(crate) const fn new(duration: Duration) -> Self {
        Self(Mutex::new(duration))
    }

    fn reserve_delay(&self, elapsed: Duration, delay: Option<Duration>) -> Option<Duration> {
        let mut remaining = self.0.lock().ok()?;
        *remaining = remaining.saturating_sub(elapsed);
        if remaining.is_zero() {
            return None;
        }
        let delay = delay?.min(*remaining);
        *remaining -= delay;
        Some(delay)
    }
}

/// Bounded JSON transport for embedding and reranking provider protocols.
pub struct ModelHttp {
    client: Client,
    base: Url,
    provider: &'static str,
    headers: HeaderMap,
    permits: Semaphore,
    retries: usize,
    max_backoff: Duration,
}

impl ModelHttp {
    pub(crate) const fn provider(&self) -> &'static str {
        self.provider
    }

    /// Build a client with one validated provider origin, concurrency limit, and retry policy.
    /// # Errors
    /// Rejects invalid URLs, limits, timeouts or client initialization failures.
    pub fn new(
        provider: &'static str,
        base: &str,
        timeout: f64,
        concurrency: i64,
        retries: i64,
    ) -> Result<Self> {
        let base = LlmProvider::OpenAi.http_endpoint(base).map_err(|_| {
            Error::BadRequest(format!(
                "{provider} needs an HTTP(S) base URL without credentials, query, or fragment"
            ))
        })?;
        let timeout = Duration::try_from_secs_f64(timeout)
            .ok()
            .filter(|timeout| !timeout.is_zero())
            .ok_or_else(|| {
                Error::BadRequest(format!("{provider} timeout must be positive and finite"))
            })?;
        let retries = usize::try_from(retries)
            .ok()
            .filter(|&retries| retries <= MAX_RETRIES)
            .ok_or_else(|| {
                Error::BadRequest(format!(
                    "{provider} retries must be between 0 and {MAX_RETRIES}"
                ))
            })?;
        let concurrency = positive_size(concurrency, "model request concurrency")?;
        if concurrency > Semaphore::MAX_PERMITS {
            return Err(Error::BadRequest(
                "Model request concurrency is too large".into(),
            ));
        }
        let client = Client::builder()
            .tls_backend_rustls()
            .timeout(timeout)
            .connect_timeout(timeout.min(Duration::from_secs(10)))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .context("creating model HTTP client")?;
        Ok(Self {
            client,
            base,
            provider,
            headers: HeaderMap::new(),
            permits: Semaphore::new(concurrency),
            retries,
            max_backoff: timeout.min(Duration::from_secs(30)),
        })
    }

    /// Attach a sensitive bearer credential to this provider only.
    /// # Errors
    /// Rejects invalid header values.
    pub fn with_bearer(self, key: Option<&str>) -> Result<Self> {
        self.with_key(reqwest::header::AUTHORIZATION, "Bearer ", key)
    }

    /// Attach a sensitive provider-specific credential.
    /// # Errors
    /// Rejects invalid header values.
    pub fn with_key(mut self, name: HeaderName, prefix: &str, key: Option<&str>) -> Result<Self> {
        if let Some(key) = key.filter(|key| !key.trim().is_empty()) {
            let mut header = HeaderValue::from_str(&format!("{prefix}{key}"))
                .map_err(|_| Error::BadRequest(format!("Invalid {} credential", self.provider)))?;
            header.set_sensitive(true);
            self.headers.insert(name, header);
        }
        Ok(self)
    }

    pub(crate) async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        self.send(self.request(Method::GET, path), None, None).await
    }

    pub(crate) async fn post<T: DeserializeOwned>(
        &self,
        path: &str,
        body: &Value,
        budget: Option<&RetryBudget>,
    ) -> Result<T> {
        self.send(self.request(Method::POST, path).json(body), None, budget)
            .await
    }

    /// Post a bounded JSON request to this provider using the configured retry policy.
    /// # Errors
    /// Propagates HTTP, quota, response-size and JSON decoding errors.
    pub async fn post_json<T: DeserializeOwned>(&self, path: &str, body: &Value) -> Result<T> {
        self.post(path, body, None).await
    }

    pub(crate) fn request(&self, method: Method, path: &str) -> RequestBuilder {
        let address = format!("{}{}", self.base.as_str().trim_end_matches('/'), path);
        self.client
            .request(method, address)
            .headers(self.headers.clone())
    }

    pub(crate) async fn send<T: DeserializeOwned>(
        &self,
        request: RequestBuilder,
        check_response: Option<fn(StatusCode, &HeaderMap) -> Result<()>>,
        budget: Option<&RetryBudget>,
    ) -> Result<T> {
        for attempt in 0..=self.retries {
            let permit = self.permits.acquire().await.map_err(|_| Error::Cancelled)?;
            let started = Instant::now();
            let result = request
                .try_clone()
                .ok_or_else(|| Error::Upstream("Model request body is not replayable".into()))?
                .send()
                .await;
            tracing::debug!(
                provider = self.provider,
                attempt,
                status = result.as_ref().ok().map(|reply| reply.status().as_u16()),
                elapsed = ?started.elapsed(),
                "Model HTTP request"
            );
            let (error, retryable, retry_after) = match result {
                Ok(response) => {
                    let status = response.status();
                    if let Some(check_response) = check_response {
                        check_response(status, response.headers())?;
                    }
                    if status.is_success() {
                        let bytes =
                            bounded_body(response, self.provider, MAX_RESPONSE_BYTES).await?;
                        return Ok(serde_json::from_slice(&bytes).with_context(|| {
                            format!("{} returned an invalid JSON response", self.provider)
                        })?);
                    }
                    let retry_after = response.headers().get(RETRY_AFTER).and_then(retry_delay);
                    if status == StatusCode::TOO_MANY_REQUESTS
                        && quota_exhausted(response, self.provider).await
                    {
                        return Err(Error::Overloaded(format!(
                            "{} quota exhausted",
                            self.provider
                        )));
                    }
                    (
                        status_error(self.provider, status),
                        status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS,
                        retry_after,
                    )
                }
                Err(error) => {
                    let retryable = error.is_timeout() || error.is_connect() || error.is_request();
                    (
                        anyhow::Error::new(error.without_url())
                            .context(format!("{} request failed", self.provider))
                            .into(),
                        retryable,
                        None,
                    )
                }
            };
            drop(permit);
            let delay = (retryable && attempt < self.retries).then(|| {
                let shift = u32::try_from(attempt).unwrap_or(u32::MAX);
                let backoff = Duration::from_millis(fastrand::u64(100..=150))
                    .saturating_mul(2_u32.saturating_pow(shift));
                retry_after.unwrap_or(backoff).min(self.max_backoff)
            });
            let delay = match budget {
                Some(budget) => budget.reserve_delay(started.elapsed(), delay),
                None => delay,
            };
            let Some(delay) = delay else {
                return Err(error);
            };
            tracing::warn!(
                provider = self.provider,
                attempt,
                ?delay,
                error = format_args!("{error:#}"),
                "Retrying model request"
            );
            tokio::time::sleep(delay).await;
        }
        Err(Error::Upstream(format!(
            "{} retry budget exhausted",
            self.provider
        )))
    }
}

fn retry_delay(value: &HeaderValue) -> Option<Duration> {
    let value = value.to_str().ok()?.trim();
    if let Ok(seconds) = value.parse::<f64>() {
        return Duration::try_from_secs_f64(seconds).ok();
    }
    let deadline = httpdate::parse_http_date(value).ok()?;
    Some(
        deadline
            .duration_since(SystemTime::now())
            .unwrap_or_default(),
    )
}

fn status_error(provider: &str, status: StatusCode) -> Error {
    Error::Rejected {
        status: status.as_u16(),
        reason: format!("{provider} returned an HTTP error"),
    }
}

async fn quota_exhausted(response: Response, provider: &str) -> bool {
    // D-059: inspect small quota envelopes without losing the HTTP status on read failure.
    matches!(
        tokio::time::timeout(QUOTA_TIMEOUT, bounded_body(response, provider, MAX_QUOTA_BYTES)).await,
        Ok(Ok(bytes)) if serde_json::from_slice::<Value>(&bytes)
            .is_ok_and(|value| value["error"]["code"] == "insufficient_quota")
    )
}

async fn bounded_body(mut response: Response, provider: &str, limit: usize) -> Result<Vec<u8>> {
    let too_large = || Error::Upstream(format!("{provider} response exceeds {limit} bytes"));
    if response
        .content_length()
        .is_some_and(|len| len > limit as u64)
    {
        return Err(too_large());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("Reading {provider} response"))?
    {
        if chunk.len() > limit - bytes.len() {
            return Err(too_large());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

pub(crate) fn positive_size(value: i64, name: &str) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&value| value > 0)
        .ok_or_else(|| Error::BadRequest(format!("{name} must be a positive integer")))
}

pub(crate) fn required<'a>(value: Option<&'a str>, name: &str) -> Result<&'a str> {
    value
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| Error::BadRequest(format!("{name} is required")))
}
