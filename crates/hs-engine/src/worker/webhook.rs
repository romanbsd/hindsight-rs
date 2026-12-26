//! Webhook delivery with explicit destination validation, pinned DNS, and signatures.
use super::{Transition, after};
use crate::MemoryEngine;
use hmac::{Hmac, KeyInit, Mac};
use hs_core::{
    Error, RequestContext, Result,
    types::{AsyncOperation, JsonObject},
};
use hs_store::{OperationOutcome, Schema};
use ipnet::IpNet;
use reqwest::{
    Client, Method,
    header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::Sha256;
use std::{
    collections::{BTreeMap, HashSet},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    time::Duration,
};
use url::{Host, Url};
use uuid::Uuid;

const RETRIES: &[u64] = &[5, 300, 1800, 7200, 18000];
const BODY_LIMIT: usize = 8192;

#[derive(Default)]
struct Allowlist {
    hosts: HashSet<String>,
    networks: Vec<IpNet>,
}
impl Allowlist {
    fn new(entries: &[String]) -> Self {
        let mut list = Self::default();
        for entry in entries
            .iter()
            .map(|entry| entry.trim())
            .filter(|entry| !entry.is_empty())
        {
            if let Ok(net) = entry.parse::<IpNet>() {
                list.networks.push(net);
            } else if let Ok(ip) = entry.parse::<IpAddr>() {
                list.networks.push(IpNet::from(ip));
            } else {
                list.hosts.insert(entry.to_ascii_lowercase());
            }
        }
        list
    }
    fn allows(&self, host: &str, ip: IpAddr) -> bool {
        let normalized = normalize_ip(ip);
        self.hosts.contains(&host.to_ascii_lowercase())
            || self
                .networks
                .iter()
                .any(|network| network.contains(&ip) || network.contains(&normalized))
            || public_ip(normalized)
    }
}
fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(ip) => ip.to_ipv4_mapped().map_or(IpAddr::V6(ip), IpAddr::V4),
        other @ IpAddr::V4(_) => other,
    }
}
fn public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => public_v4(ip),
        IpAddr::V6(ip) => {
            let segments = ip.segments();
            // Only global unicast; exclude reserved protocol, documentation and
            // transition ranges that can tunnel an internal IPv4 destination.
            segments[0] & 0xe000 == 0x2000
                && !(segments[0] == 0x2001 && (segments[1] < 0x0200 || segments[1] == 0x0db8))
                && segments[0] != 0x2002
                && segments[0] != 0x3fff
        }
    }
}
fn public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(matches!(a, 0 | 10 | 127 | 224..=255)
        || a == 100 && (64..=127).contains(&b)
        || a == 169 && b == 254
        || a == 172 && (16..=31).contains(&b)
        || a == 192 && (b == 168 || b == 0 && matches!(c, 0 | 2) || b == 88 && c == 99)
        || a == 198 && (matches!(b, 18 | 19) || b == 51 && c == 100)
        || a == 203 && b == 0 && c == 113)
}
fn target_url(raw: &str, allow: &Allowlist) -> Result<Url> {
    if raw.chars().any(char::is_control) {
        return Err(Error::BadRequest(
            "Webhook URL contains control characters".into(),
        ));
    }
    let url = Url::parse(raw).map_err(|_| Error::BadRequest("Invalid webhook URL".into()))?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(Error::BadRequest(
            "Webhook URL must be HTTP(S) with a host and no user credentials".into(),
        ));
    }
    match url.host() {
        Some(Host::Ipv4(ip))
            if !allow.allows(url.host_str().unwrap_or_default(), IpAddr::V4(ip)) =>
        {
            Err(Error::BadRequest("Webhook destination is blocked".into()))
        }
        Some(Host::Ipv6(ip))
            if !allow.allows(
                url.host_str().unwrap_or_default().trim_matches(['[', ']']),
                IpAddr::V6(ip),
            ) =>
        {
            Err(Error::BadRequest("Webhook destination is blocked".into()))
        }
        _ => Ok(url),
    }
}
/// Validate a destination at registration time. DNS destinations are resolved
/// and checked again when each delivery is attempted.
/// # Errors
/// Rejects malformed and disallowed URLs.
pub fn validate_webhook_url(url: &str, allowed_hosts: &[String]) -> Result<()> {
    target_url(url, &Allowlist::new(allowed_hosts)).map(|_| ())
}

/// Clients may be reused only after validating the current DNS answer, and
/// exclusively for the same origin, address list and request timeout (D-091).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct Destination {
    scheme: String,
    host: String,
    port: u16,
    addresses: Vec<SocketAddr>,
    timeout: Duration,
}

impl Destination {
    async fn resolve(url: &Url, allow: &Allowlist, timeout: Duration) -> Result<Self> {
        let port = url
            .port_or_known_default()
            .ok_or_else(|| Error::BadRequest("Invalid webhook port".into()))?;
        let mut addresses = Vec::new();
        if let Some(Host::Domain(host)) = url.host() {
            addresses = tokio::time::timeout(timeout, tokio::net::lookup_host((host, port)))
                .await
                .map_err(|_| Error::Upstream("Webhook DNS resolution timed out".into()))?
                .map_err(|_| Error::Upstream("Webhook host did not resolve".into()))?
                .collect();
            if addresses.is_empty() {
                return Err(Error::Upstream("Webhook host did not resolve".into()));
            }
            if addresses.iter().any(|addr| !allow.allows(host, addr.ip())) {
                return Err(Error::BadRequest(
                    "Webhook destination resolves to a blocked address".into(),
                ));
            }
        }
        Ok(Self {
            scheme: url.scheme().into(),
            host: url
                .host_str()
                .ok_or_else(|| Error::BadRequest("Missing webhook host".into()))?
                .into(),
            port,
            addresses,
            timeout,
        })
    }

    fn client(&self) -> std::result::Result<Client, reqwest::Error> {
        let mut builder = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(self.timeout)
            .connect_timeout(self.timeout.min(Duration::from_secs(10)));
        if !self.addresses.is_empty() {
            builder = builder.resolve_to_addrs(&self.host, &self.addresses);
        }
        builder.build()
    }
}

pub(super) struct Sender {
    allow: Allowlist,
    clients: moka::future::Cache<Destination, Client>,
}
impl Sender {
    pub(super) fn new(allowed_hosts: &[String]) -> Self {
        Self {
            allow: Allowlist::new(allowed_hosts),
            clients: moka::future::Cache::builder()
                .max_capacity(128)
                .time_to_idle(Duration::from_secs(60))
                .build(),
        }
    }

    async fn client(&self, url: &Url, timeout: Duration) -> Result<Client> {
        let destination = Destination::resolve(url, &self.allow, timeout).await?;
        self.clients
            .try_get_with_by_ref(&destination, async { destination.client() })
            .await
            .map_err(|_| Error::BadRequest("Could not construct webhook HTTP client".into()))
    }
}

/// HTTP delivery settings shared by subscription writes and legacy jobs (D-091).
#[derive(Deserialize, Serialize)]
#[serde(default)]
pub struct HttpConfig {
    method: String,
    timeout_seconds: i64,
    headers: BTreeMap<String, String>,
    params: BTreeMap<String, String>,
}
impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            method: "POST".into(),
            timeout_seconds: 30,
            headers: BTreeMap::new(),
            params: BTreeMap::new(),
        }
    }
}
impl HttpConfig {
    fn request_settings(&self) -> Result<(Method, Duration)> {
        let method = match self.method.to_ascii_uppercase().as_str() {
            "GET" => Method::GET,
            "POST" => Method::POST,
            _ => {
                return Err(Error::BadRequest(
                    "Webhook method must be GET or POST".into(),
                ));
            }
        };
        let seconds = u64::try_from(self.timeout_seconds)
            .ok()
            .filter(|seconds| (1..=300).contains(seconds))
            .ok_or_else(|| {
                Error::BadRequest("Webhook timeout must be between 1 and 300 seconds".into())
            })?;
        let timeout = Duration::from_secs(seconds);
        Ok((method, timeout))
    }

    /// Validate the settings before persisting a subscription.
    /// # Errors
    /// Rejects unsupported methods and timeouts outside 1–300 seconds.
    pub fn validated_object(&self) -> Result<JsonObject> {
        self.request_settings()?;
        let Value::Object(object) = serde_json::to_value(self).map_err(anyhow::Error::from)? else {
            return Err(anyhow::anyhow!("Expected webhook settings object").into());
        };
        Ok(object)
    }
}
struct Delivery {
    url: String,
    secret: Option<String>,
    config: HttpConfig,
    event: String,
    event_id: Option<String>,
    body: Vec<u8>,
}

fn http_config(value: Option<&Value>) -> Result<HttpConfig> {
    value
        .filter(|value| !value.is_null())
        .map_or(Ok(HttpConfig::default()), |value| {
            HttpConfig::deserialize(value)
                .map_err(|_| Error::BadRequest("Invalid webhook HTTP configuration".into()))
        })
}
fn strip_nulls(value: &mut Value) {
    match value {
        Value::Object(object) => {
            object.retain(|_, value| !value.is_null());
            for value in object.values_mut() {
                strip_nulls(value);
            }
        }
        Value::Array(items) => {
            for item in items {
                strip_nulls(item);
            }
        }
        _ => {}
    }
}
async fn target(
    engine: &MemoryEngine,
    schema: &Schema<'_>,
    op: &AsyncOperation,
) -> Result<Option<Delivery>> {
    let payload = op
        .task_payload
        .as_ref()
        .ok_or_else(|| Error::BadRequest("Missing webhook delivery payload".into()))?;
    // Legacy Python operations store the original serialized body and destination.
    if let (Some(url), Some(body)) = (
        payload.get("url").and_then(Value::as_str),
        payload.get("payload"),
    ) {
        let event = payload
            .get("event_type")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::BadRequest("Missing webhook event".into()))?;
        let body = if let Some(text) = body.as_str() {
            text.as_bytes().to_vec()
        } else {
            serde_json::to_vec(body).map_err(anyhow::Error::from)?
        };
        return Ok(Some(Delivery {
            url: url.into(),
            secret: payload
                .get("secret")
                .and_then(Value::as_str)
                .map(str::to_owned),
            config: http_config(payload.get("http_config"))?,
            event: event.into(),
            event_id: payload
                .get("event_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            body,
        }));
    }
    let event = payload
        .get("event")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::BadRequest("Missing webhook event".into()))?;
    let identity = payload
        .get("webhook_id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::BadRequest("Missing webhook subscription ID".into()))?;
    let (url, secret, config) = if identity == "global" {
        let Some(url) = engine.config.webhook_url.clone() else {
            return Ok(None);
        };
        (
            url,
            engine.config.webhook_secret.clone(),
            HttpConfig::default(),
        )
    } else {
        let id = Uuid::parse_str(identity)
            .map_err(|_| Error::BadRequest("Invalid webhook subscription ID".into()))?;
        let Some(hook) = engine
            .store
            .delivery_webhook(schema, &op.bank_id, id)
            .await?
        else {
            return Ok(None);
        };
        let config = HttpConfig::deserialize(Value::Object(hook.http_config))
            .map_err(|_| Error::BadRequest("Invalid webhook HTTP configuration".into()))?;
        (hook.url, hook.secret, config)
    };
    let event_id = payload
        .get("event_id")
        .and_then(Value::as_str)
        .map_or_else(|| op.operation_id.to_string(), str::to_owned);
    let source = payload
        .get("source_operation_id")
        .and_then(Value::as_str)
        .unwrap_or(&event_id);
    let status = payload
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("completed");
    let timestamp = payload
        .get("timestamp")
        .cloned()
        .unwrap_or_else(|| json!(op.created_at));
    let mut event_body = json!({"event_id":event_id,"event":event,"bank_id":op.bank_id,"operation_id":source,"status":status,"timestamp":timestamp,"data":payload.get("data").cloned().unwrap_or_else(||json!({}))});
    strip_nulls(&mut event_body);
    let body = serde_json::to_vec(&event_body).map_err(anyhow::Error::from)?;
    Ok(Some(Delivery {
        url,
        secret,
        config,
        event: event.into(),
        event_id: Some(event_id),
        body,
    }))
}
fn sign(secret: &str, prefix: &[u8], bytes: &[u8]) -> Result<String> {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes())
        .map_err(|_| Error::BadRequest("Invalid webhook signing secret".into()))?;
    mac.update(prefix);
    mac.update(bytes);
    Ok(hex::encode(mac.finalize().into_bytes()))
}
fn header_value(value: &str) -> Result<HeaderValue> {
    HeaderValue::from_str(value)
        .map_err(|_| Error::BadRequest("Invalid webhook header value".into()))
}
fn headers(delivery: &Delivery, id: Uuid, epoch: i64) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    for (key, value) in &delivery.config.headers {
        let key = HeaderName::from_bytes(key.as_bytes())
            .map_err(|_| Error::BadRequest("Invalid webhook header name".into()))?;
        if matches!(
            key.as_str(),
            "host"
                | "connection"
                | "content-length"
                | "transfer-encoding"
                | "proxy-authorization"
                | "proxy-connection"
                | "upgrade"
                | "te"
                | "trailer"
        ) {
            return Err(Error::BadRequest(
                "Webhook transport header is not allowed".into(),
            ));
        }
        headers.insert(key, header_value(value)?);
    }
    for name in [
        "x-hindsight-event",
        "x-hindsight-event-id",
        "x-hindsight-delivery-id",
        "x-hindsight-signature",
        "x-hub-signature-256",
        "x-hindsight-signature-v2",
    ] {
        headers.remove(name);
    }
    headers.insert("x-hindsight-event", header_value(&delivery.event)?);
    if let Some(event) = &delivery.event_id {
        headers.insert("x-hindsight-event-id", header_value(event)?);
    }
    headers.insert("x-hindsight-delivery-id", header_value(&id.to_string())?);
    if let Some(secret) = delivery
        .secret
        .as_deref()
        .filter(|secret| !secret.is_empty())
    {
        let sig = header_value(&format!("sha256={}", sign(secret, &[], &delivery.body)?))?;
        headers.insert("x-hindsight-signature", sig.clone());
        headers.insert("x-hub-signature-256", sig);
        let prefix = format!("{epoch}.");
        headers.insert(
            "x-hindsight-signature-v2",
            header_value(&format!(
                "t={epoch},v1={}",
                sign(secret, prefix.as_bytes(), &delivery.body)?
            ))?,
        );
    }
    Ok(headers)
}
async fn send_request(sender: &Sender, delivery: Delivery, id: Uuid) -> Result<reqwest::Response> {
    let mut url = target_url(&delivery.url, &sender.allow)?;
    if !delivery.config.params.is_empty() {
        url.query_pairs_mut().extend_pairs(&delivery.config.params);
    }
    let (method, timeout) = delivery.config.request_settings()?;
    let client = sender.client(&url, timeout).await?;
    let headers = headers(&delivery, id, jiff::Timestamp::now().as_second())?;
    let mut request = client.request(method.clone(), url).headers(headers);
    if method == Method::POST {
        request = request.body(delivery.body);
    }
    request.send().await.map_err(|error| {
        Error::Upstream(
            if error.is_timeout() {
                "Webhook request timed out"
            } else {
                "Webhook request failed"
            }
            .into(),
        )
    })
}

// Rejected benchmark alternative: a bounded best-effort drain of a hidden body.
#[cfg(test)]
async fn drain_small_response(response: &mut reqwest::Response) {
    if response
        .content_length()
        .is_none_or(|length| length > BODY_LIMIT as u64)
    {
        return;
    }
    let drain = async {
        let mut seen = 0;
        while let Ok(Some(chunk)) = response.chunk().await {
            seen += chunk.len();
            if seen > BODY_LIMIT {
                break;
            }
        }
    };
    let _ = tokio::time::timeout(Duration::from_millis(5), drain).await;
}

async fn send(
    sender: &Sender,
    expose_response_body: bool,
    delivery: Delivery,
    id: Uuid,
) -> Result<(u16, Option<String>)> {
    let mut response = send_request(sender, delivery, id).await?;
    let code = response.status().as_u16();
    let body = if expose_response_body {
        let mut bytes = Vec::new();
        while bytes.len() < BODY_LIMIT {
            let Some(chunk) = response
                .chunk()
                .await
                .map_err(|_| Error::Upstream("Webhook response read failed".into()))?
            else {
                break;
            };
            let take = chunk.len().min(BODY_LIMIT - bytes.len());
            bytes.extend_from_slice(&chunk[..take]);
        }
        Some(String::from_utf8_lossy(&bytes).chars().take(2048).collect())
    } else {
        None
    };
    Ok((code, body))
}
pub(super) async fn deliver(
    sender: &Sender,
    engine: &MemoryEngine,
    schema: &Schema<'_>,
    op: &AsyncOperation,
    ctx: &RequestContext,
) -> Result<Transition> {
    let Some(delivery) = target(engine, schema, op).await? else {
        return Ok(Transition::new(OperationOutcome::Cancelled(
            "Webhook subscription was removed or disabled".into(),
        )));
    };
    ctx.check_cancelled()?;
    let result = send(
        sender,
        engine.config.webhook_expose_response_body,
        delivery,
        op.operation_id,
    )
    .await;
    let mut metadata = JsonObject::new();
    metadata.insert("last_response_body".into(), Value::Null);
    metadata.insert("last_attempt_at".into(), json!(jiff::Timestamp::now()));
    let error = match result {
        Ok((code, body)) => {
            metadata.insert("last_status_code".into(), json!(code));
            if let Some(body) = body {
                metadata.insert("last_response_body".into(), json!(body));
            }
            if (200..300).contains(&code) {
                return Ok(Transition {
                    outcome: OperationOutcome::Completed(JsonObject::new()),
                    metadata,
                });
            }
            format!("Webhook returned HTTP {code}")
        }
        Err(Error::BadRequest(message)) => {
            return Ok(Transition {
                outcome: OperationOutcome::Failed(message),
                metadata,
            });
        }
        Err(error) => {
            metadata.insert("last_status_code".into(), Value::Null);
            error.to_string()
        }
    };
    let outcome = if let Some(delay) = usize::try_from(op.retry_count)
        .ok()
        .and_then(|index| RETRIES.get(index))
    {
        OperationOutcome::Retry {
            at: after(Duration::from_secs(*delay))?,
            message: Some(error),
            consume_retry: true,
        }
    } else {
        OperationOutcome::Failed(error)
    };
    Ok(Transition { outcome, metadata })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn webhook_settings_reject_impossible_deliveries_before_storage() {
        for (timeout, valid) in [
            (-1, false),
            (0, false),
            (1, true),
            (300, true),
            (301, false),
        ] {
            let config: HttpConfig =
                serde_json::from_value(json!({"method":"get","timeout_seconds":timeout})).unwrap();
            assert_eq!(config.request_settings().is_ok(), valid);
            assert_eq!(config.validated_object().is_ok(), valid);
        }
        let settings: HttpConfig = serde_json::from_value(json!({"method":"PUT"})).unwrap();
        assert!(settings.validated_object().is_err());
        assert_eq!(
            HttpConfig::default().validated_object().unwrap()["timeout_seconds"],
            30
        );
    }

    #[test]
    fn rejects_private_and_encoded_ip_literals() {
        for url in [
            "http://127.1",
            "http://2130706433",
            "http://0x7f000001",
            "http://10.0.0.1",
            "http://169.254.169.254",
            "http://100.64.0.1",
            "http://[::ffff:127.0.0.1]",
            "http://[fc00::1]",
            "http://[2001:db8::1]",
            "ftp://example.com",
        ] {
            assert!(validate_webhook_url(url, &[]).is_err(), "{url}");
        }
        assert!(validate_webhook_url("https://example.com", &[]).is_ok());
        assert!(validate_webhook_url("http://127.0.0.1", &["127.0.0.0/8".into()]).is_ok());
        assert!(validate_webhook_url("http://[::ffff:127.0.0.1]", &["127.0.0.1".into()]).is_ok());
    }
    #[test]
    fn hmac_matches_reference_bytes_and_owns_headers() {
        let delivery = Delivery {
            url: "https://example.com".into(),
            secret: Some("key".into()),
            config: HttpConfig {
                headers: BTreeMap::from([("X-Hindsight-Event".into(), "spoof".into())]),
                ..Default::default()
            },
            event: "retain.completed".into(),
            event_id: Some("event".into()),
            body: b"The quick brown fox jumps over the lazy dog".to_vec(),
        };
        let headers = headers(&delivery, Uuid::nil(), 1_700_000_000).unwrap();
        assert_eq!(headers["x-hindsight-event"], "retain.completed");
        assert_eq!(
            headers["x-hindsight-signature"],
            "sha256=f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"
        );
        assert_eq!(
            headers["x-hindsight-signature"],
            headers["x-hub-signature-256"]
        );
        assert_eq!(
            headers["x-hindsight-signature-v2"],
            "t=1700000000,v1=2f658d6aef4f246e91cd741bbcded7479e9605f9d41c9e248122a117e0e1765b"
        );
    }

    #[tokio::test]
    async fn pinned_client_key_includes_all_validated_addresses_and_timeout() {
        let sender = Sender::new(&["localhost".into()]);
        let url = Url::parse("http://localhost:8888").unwrap();
        let timeout = Duration::from_secs(1);
        let key = Destination::resolve(&url, &sender.allow, timeout)
            .await
            .unwrap();
        let (first, second, third) = tokio::join!(
            sender.client(&url, timeout),
            sender.client(&url, timeout),
            sender.client(&url, timeout)
        );
        first.unwrap();
        second.unwrap();
        third.unwrap();
        assert!(sender.clients.get(&key).await.is_some());
        let mut different = key.clone();
        different.addresses.push("127.0.0.2:8888".parse().unwrap());
        assert!(sender.clients.get(&different).await.is_none());
        different = key;
        different.timeout = Duration::from_secs(2);
        assert!(sender.clients.get(&different).await.is_none());
        assert!(matches!(
            Sender::new(&[]).client(&url, timeout).await,
            Err(Error::BadRequest(_))
        ));
    }

    #[tokio::test]
    #[ignore = "paired release-mode webhook client benchmark; loopback"]
    async fn benchmark_pinned_webhook_client_reuse() {
        use std::time::Instant;
        use wiremock::{
            Mock, MockServer, ResponseTemplate,
            matchers::{method, path},
        };
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/bench"))
            .respond_with(ResponseTemplate::new(200).set_body_string("ok"))
            .expect(600)
            .mount(&server)
            .await;
        let mut url = Url::parse(&format!("{}/bench", server.uri())).unwrap();
        url.set_host(Some("localhost")).unwrap();
        let sender = Sender::new(&["localhost".into()]);
        let timeout = Duration::from_secs(5);
        let mut previous = Vec::new();
        let mut current = Vec::new();
        for _ in 0..3 {
            let start = Instant::now();
            for _ in 0..100 {
                let client = Destination::resolve(&url, &sender.allow, timeout)
                    .await
                    .unwrap()
                    .client()
                    .unwrap();
                let body = client
                    .post(url.clone())
                    .body("fixture")
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap();
                assert_eq!(body, "ok");
            }
            previous.push(start.elapsed());
            let start = Instant::now();
            for _ in 0..100 {
                let client = sender.client(&url, timeout).await.unwrap();
                let body = client
                    .post(url.clone())
                    .body("fixture")
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap();
                assert_eq!(body, "ok");
            }
            current.push(start.elapsed());
        }
        previous.sort_unstable();
        current.sort_unstable();
        server.verify().await;
        eprintln!(
            "100 pinned POST deliveries: baseline {:?}, candidate {:?}",
            previous[1], current[1]
        );
    }
    async fn benchmark_response_server(
        delay: Duration,
    ) -> (
        String,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let accepted = Arc::new(AtomicUsize::new(0));
        let connections = accepted.clone();
        let server = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                stream.set_nodelay(true).unwrap();
                connections.fetch_add(1, Ordering::Relaxed);
                tokio::spawn(async move {
                    let (read, mut write) = stream.into_split();
                    let mut read = BufReader::new(read);
                    let body = vec![b'x'; 512];
                    loop {
                        let mut line = String::new();
                        match read.read_line(&mut line).await {
                            Ok(n) if n > 0 => {}
                            _ => break,
                        }
                        loop {
                            line.clear();
                            if read.read_line(&mut line).await.unwrap_or_default() == 0 {
                                return;
                            }
                            if line == "\r\n" {
                                break;
                            }
                        }
                        let mut headers=b"HTTP/1.1 200 OK\r\nContent-Length: 512\r\nConnection: keep-alive\r\n\r\n".to_vec();
                        if delay.is_zero() {
                            headers.extend_from_slice(&body);
                            if write.write_all(&headers).await.is_err() {
                                break;
                            }
                        } else {
                            if write.write_all(&headers).await.is_err() {
                                break;
                            }
                            tokio::time::sleep(delay).await;
                            if write.write_all(&body).await.is_err() {
                                break;
                            }
                        }
                    }
                });
            }
        });
        (url, accepted, server)
    }

    #[tokio::test]
    #[ignore = "paired release webhook connection reuse benchmark; loopback"]
    async fn benchmark_hidden_webhook_response_drain() {
        use std::{sync::atomic::Ordering, time::Instant};
        for delay in [Duration::ZERO, Duration::from_millis(2)] {
            let (url, accepted, server) = benchmark_response_server(delay).await;
            let mut old = Vec::new();
            let mut new = Vec::new();
            let mut old_connections = Vec::new();
            let mut new_connections = Vec::new();
            for round in 0..7 {
                for baseline in [round % 2 == 0, round % 2 != 0] {
                    let sender = Sender::new(&["127.0.0.1".into()]);
                    let start_connections = accepted.load(Ordering::Relaxed);
                    let start = Instant::now();
                    for _ in 0..100 {
                        let delivery = Delivery {
                            url: url.clone(),
                            secret: None,
                            config: HttpConfig {
                                method: "GET".into(),
                                ..Default::default()
                            },
                            event: "fixture".into(),
                            event_id: None,
                            body: Vec::new(),
                        };
                        let mut response = send_request(&sender, delivery, Uuid::new_v4())
                            .await
                            .unwrap();
                        assert_eq!(response.status().as_u16(), 200);
                        if !baseline {
                            drain_small_response(&mut response).await;
                        }
                    }
                    if round > 0 {
                        let count = accepted.load(Ordering::Relaxed) - start_connections;
                        if baseline {
                            old.push(start.elapsed());
                            old_connections.push(count);
                        } else {
                            new.push(start.elapsed());
                            new_connections.push(count);
                        }
                    }
                }
            }
            old.sort_unstable();
            new.sort_unstable();
            old_connections.sort_unstable();
            new_connections.sort_unstable();
            eprintln!(
                "100 hidden responses, body delay {delay:?}: baseline {:?} ({} sockets), candidate {:?} ({} sockets)",
                old[3], old_connections[3], new[3], new_connections[3]
            );
            server.abort();
        }
    }
}

#[cfg(test)]
#[path = "webhook_golden.rs"]
mod golden;
