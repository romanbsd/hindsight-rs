use std::time::Duration;

use hs_core::{
    Error, Result,
    config::{LlmSlotConfig, LlmTimeouts},
};
use reqwest::{
    Certificate, Client, ClientBuilder,
    header::{HeaderMap, HeaderName, HeaderValue},
};
use rig_reqwest::ReqwestClient;

#[derive(Default)]
pub(super) struct HttpTransports(Vec<(PoolKey, ReqwestClient)>);

#[derive(PartialEq, Eq)]
struct PoolKey {
    origin: Option<String>,
    headers: HeaderMap,
    timeout: Duration,
    connect_timeout: Duration,
}

impl HttpTransports {
    pub(super) fn connect(
        &mut self,
        config: &LlmSlotConfig,
        timeouts: LlmTimeouts,
        default_endpoint: Option<&str>,
    ) -> Result<(String, ReqwestClient)> {
        let url = config.http_endpoint(default_endpoint)?;
        let headers = headers(config)?;
        let key = PoolKey {
            // Reqwest separates connections by origin. Limit clients with default
            // headers to a single origin so those headers stay scoped (D-048).
            origin: (!headers.is_empty()).then(|| url.origin().ascii_serialization()),
            headers,
            timeout: timeouts.request,
            connect_timeout: timeouts.connect,
        };
        let address = url.as_str().trim_end_matches('/').to_owned();
        if let Some((_, client)) = self.0.iter().find(|(cached, _)| *cached == key) {
            return Ok((address, client.clone()));
        }
        let client = http_client(&key)?;
        self.0.push((key, client.clone()));
        Ok((address, client))
    }
}

fn headers(config: &LlmSlotConfig) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    for (name, value) in config.default_headers.iter().flatten() {
        let invalid =
            || Error::BadRequest("Invalid configured LLM HTTP header (DEFAULT_HEADERS)".into());
        let name = HeaderName::try_from(name).map_err(|_| invalid())?;
        let mut value =
            HeaderValue::from_str(value.as_str().ok_or_else(invalid)?).map_err(|_| invalid())?;
        value.set_sensitive(true);
        headers.append(name, value);
    }
    Ok(headers)
}

fn http_client(key: &PoolKey) -> Result<ReqwestClient> {
    let invalid = |_| Error::BadRequest("Could not configure the LLM HTTP transport".into());
    let roots = webpki_root_certs::TLS_SERVER_ROOT_CERTS
        .iter()
        .map(|cert| Certificate::from_der(cert))
        .collect::<reqwest::Result<Vec<_>>>()
        .map_err(invalid)?;
    Ok(http_builder(key)
        .tls_certs_only(roots)
        .build()
        .map_err(invalid)?
        .into())
}

fn http_builder(key: &PoolKey) -> ClientBuilder {
    // Let reqwest negotiate HTTP/2 over TLS (D-043).
    Client::builder()
        .tls_backend_rustls()
        .default_headers(key.headers.clone())
        .timeout(key.timeout)
        .connect_timeout(key.connect_timeout)
        .redirect(reqwest::redirect::Policy::none()) // D-048
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio_rustls::{
        TlsAcceptor,
        rustls::{self, pki_types::PrivatePkcs8KeyDer},
    };

    #[test]
    fn pools_are_shared_only_for_matching_transport_settings() {
        let mut pools = HttpTransports::default();
        let mut slot = LlmSlotConfig::default();
        let connect = |pools: &mut HttpTransports, slot: &LlmSlotConfig, url| {
            pools
                .connect(slot, slot.validate().unwrap(), Some(url))
                .unwrap()
                .0
        };
        let address = connect(&mut pools, &slot, "https://example.invalid/one");
        assert_eq!(address, "https://example.invalid/one");
        let address = connect(&mut pools, &slot, "https://example.invalid/two");
        assert_eq!(address, "https://example.invalid/two");
        assert_eq!(pools.0.len(), 1);

        connect(&mut pools, &slot, "https://other.invalid");
        assert_eq!(pools.0.len(), 1);
        slot.timeout += 1.0;
        connect(&mut pools, &slot, "https://example.invalid");
        slot.connect_timeout += 1.0;
        connect(&mut pools, &slot, "https://example.invalid");
        slot.default_headers = Some(serde_json::Map::from_iter([(
            "x-fixture".into(),
            serde_json::json!("private"),
        )]));
        connect(&mut pools, &slot, "https://example.invalid");
        assert_eq!(pools.0.len(), 4);
        connect(&mut pools, &slot, "https://other.invalid");
        assert_eq!(pools.0.len(), 5);
    }

    #[tokio::test] // D-043
    async fn https_negotiates_http2() {
        let fixture = rcgen::generate_simple_self_signed(["127.0.0.1".to_owned()]).unwrap();
        let root = Certificate::from_der(fixture.cert.der()).unwrap();
        let private_key = PrivatePkcs8KeyDer::from(fixture.signing_key.serialize_der());
        let mut server_tls = rustls::ServerConfig::builder_with_provider(
            rustls::crypto::aws_lc_rs::default_provider().into(),
        )
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![fixture.cert.der().clone()], private_key.into())
        .unwrap();
        server_tls.alpn_protocols = vec![b"h2".to_vec()];
        let acceptor = TlsAcceptor::from(Arc::new(server_tls));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("https://{}", listener.local_addr().unwrap());
        let client = http_builder(&PoolKey {
            origin: None,
            headers: HeaderMap::new(),
            timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(5),
        })
        .tls_certs_only([root])
        .build()
        .unwrap();

        let serve = async {
            let (socket, _) = listener.accept().await.unwrap();
            let stream = acceptor.accept(socket).await.unwrap();
            assert_eq!(stream.get_ref().1.alpn_protocol(), Some(b"h2".as_slice()));
            let mut connection = h2::server::handshake(stream).await.unwrap();
            let (request, mut response) = connection.accept().await.unwrap().unwrap();
            assert_eq!(request.uri().path(), "/probe");
            response
                .send_response(http::Response::new(()), true)
                .unwrap();
            connection.graceful_shutdown();
            match connection.accept().await {
                None => {}
                Some(Err(error)) => {
                    // A client may close its pooled TLS connection while the
                    // server drains GOAWAY. Only normal shutdown or socket
                    // closure is valid; any other protocol error is a failure.
                    assert!(
                        (error.is_go_away() && error.reason() == Some(h2::Reason::NO_ERROR))
                            || error.get_io().is_some_and(|io| matches!(
                                io.kind(),
                                std::io::ErrorKind::UnexpectedEof
                                    | std::io::ErrorKind::ConnectionReset
                                    | std::io::ErrorKind::ConnectionAborted
                                    | std::io::ErrorKind::BrokenPipe
                            )),
                        "Unexpected HTTP/2 shutdown error: {error:?}"
                    );
                }
                Some(Ok(_)) => panic!("Unexpected second HTTP request"),
            }
        };
        let request = async move {
            let response = client.get(format!("{origin}/probe")).send().await.unwrap();
            assert_eq!(response.version(), http::Version::HTTP_2);
            assert_eq!(response.status(), http::StatusCode::OK);
            assert!(response.bytes().await.unwrap().is_empty());
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(serve, request)
        })
        .await
        .unwrap();
    }
}
