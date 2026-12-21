//! Process-level optional OTLP exporter. Metrics remain per runtime.
use hs_core::{Result, config::HindsightConfig};
use opentelemetry::{KeyValue, trace::TracerProvider as _};
use opentelemetry_otlp::{Protocol, WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::{
    Resource,
    trace::{SdkTracer, SdkTracerProvider},
};
use std::{collections::HashMap, sync::OnceLock, time::Duration};

static PROVIDER: OnceLock<SdkTracerProvider> = OnceLock::new();

fn build(config: &HindsightConfig) -> Result<SdkTracerProvider> {
    let mut exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_protocol(Protocol::HttpBinary)
        .with_timeout(Duration::from_secs(5));
    if let Some(endpoint) = config.otel_exporter_otlp_endpoint.as_deref() {
        let endpoint = endpoint.trim_end_matches('/');
        exporter = exporter.with_endpoint(if endpoint.ends_with("/v1/traces") {
            endpoint.to_owned()
        } else {
            format!("{endpoint}/v1/traces")
        });
    }
    if let Some(headers) = config.otel_exporter_otlp_headers.as_deref() {
        let mut values = HashMap::new();
        for header in headers
            .split(',')
            .filter(|header| !header.trim().is_empty())
        {
            let (name, value) = header.split_once('=').ok_or_else(|| {
                hs_core::Error::BadRequest("Invalid OTLP exporter header setting".into())
            })?;
            values.insert(name.trim().to_owned(), value.trim().to_owned());
        }
        exporter = exporter.with_headers(values);
    }
    let exporter = exporter.build().map_err(anyhow::Error::from)?;
    let resource = Resource::builder()
        .with_service_name(
            config
                .otel_service_name
                .clone()
                .unwrap_or_else(|| "hindsight-api".into()),
        )
        .with_attributes([KeyValue::new(
            "deployment.environment.name",
            config.otel_deployment_environment.clone(),
        )])
        .build();
    Ok(SdkTracerProvider::builder()
        .with_resource(resource)
        .with_batch_exporter(exporter)
        .build())
}

pub(crate) fn tracer(config: &HindsightConfig) -> Option<SdkTracer> {
    if !config.otel_traces_enabled {
        return None;
    }
    // The SDK's HTTP exporter uses a blocking client on its own worker thread.
    // Construct it outside the Tokio runtime as well.
    let built = std::thread::scope(|scope| scope.spawn(|| build(config)).join());
    if let Ok(Ok(provider)) = built {
        let tracer = provider.tracer("hindsight");
        let _ = PROVIDER.set(provider);
        Some(tracer)
    } else {
        eprintln!("OpenTelemetry exporter initialization failed");
        None
    }
}

/// Flush exported spans on graceful shutdown without blocking Tokio workers.
pub async fn shutdown() {
    if let Some(provider) = PROVIDER.get().cloned() {
        let _ = tokio::task::spawn_blocking(move || {
            if provider
                .shutdown_with_timeout(Duration::from_secs(5))
                .is_err()
            {
                tracing::warn!("Could not drain OpenTelemetry exporter");
            }
        })
        .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::Bytes,
        extract::State,
        http::{HeaderMap, StatusCode},
        routing::post,
    };
    use std::sync::{Arc, Mutex};
    use tracing_subscriber::layer::SubscriberExt as _;
    #[tokio::test]
    #[ignore = "requires loopback HTTP for OTLP exporter mock"]
    async fn otlp_http_protobuf_export_and_flush() {
        let received = Arc::new(Mutex::new(Vec::<Bytes>::new()));
        let router = Router::new()
            .route(
                "/v1/traces",
                post(
                    |State(received): State<Arc<Mutex<Vec<Bytes>>>>,
                     headers: HeaderMap,
                     body: Bytes| async move {
                        assert_eq!(
                            headers.get("content-type").unwrap(),
                            "application/x-protobuf"
                        );
                        assert_eq!(headers.get("x-otel-fixture").unwrap(), "fixture");
                        received.lock().unwrap().push(body);
                        (StatusCode::OK, Bytes::new())
                    },
                ),
            )
            .with_state(received.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let config = HindsightConfig {
            otel_traces_enabled: true,
            otel_exporter_otlp_endpoint: Some(format!("http://127.0.0.1:{port}")),
            otel_exporter_otlp_headers: Some("x-otel-fixture=fixture".into()),
            ..Default::default()
        };
        let provider =
            std::thread::scope(|scope| scope.spawn(|| build(&config)).join().unwrap()).unwrap();
        let tracer = provider.tracer("hindsight-test");
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(tracing_opentelemetry::layer().with_tracer(tracer)),
            || {
                let span = tracing::info_span!("hindsight.test.otlp");
                let _enter = span.enter();
                tracing::info!("test export");
            },
        );
        tokio::task::spawn_blocking(move || {
            provider
                .shutdown_with_timeout(Duration::from_secs(5))
                .unwrap();
        })
        .await
        .unwrap();
        let received = received.lock().unwrap();
        assert_eq!(received.len(), 1);
        assert!(
            received[0]
                .windows(b"hindsight.test.otlp".len())
                .any(|value| value == b"hindsight.test.otlp")
        );
        server.abort();
    }
}
