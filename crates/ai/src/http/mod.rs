//! The HTTP seam and streaming substrate.
//!
//! [`HttpClient`] is the trait every wire-API adapter sends provider requests
//! through; the SSE decoder rides its byte streams; the WebSocket transport
//! carries the Codex wire API; and the seam-level mocks replace the
//! `globalThis.fetch` and `globalThis.WebSocket` stubs upstream tests use.
//!
//! The seam ports upstream's injectable `fetch`
//! (`packages/ai/src/types.ts:115`): `ProviderRequestOptions` carries an
//! optional client, the process default is reqwest 0.12 + rustls per the
//! stack decision, and one shared SSE decoder replaces the per-module framing
//! loops upstream repeats. The injected clock is tokio's — every timeout and
//! backoff sleep here runs on `tokio::time::sleep`, so tests pause the clock
//! with `tokio::time::pause` and the fake-timer suites drive real code.

use std::sync::{Arc, LazyLock, OnceLock, PoisonError, RwLock};

pub mod client;
pub mod mock;
pub mod reqwest_client;
pub mod sse;
pub mod websocket;

pub use client::{
    BoxHttpFuture, HttpByteStream, HttpClient, HttpError, HttpMethod, HttpRequest, HttpResponse,
    status_reason,
};
pub use mock::{
    MockBody, MockHttpClient, MockResponse, MockWebSocketPeer, MockWebSocketTransport,
    json_response, sse_response,
};
pub use reqwest_client::{HttpDispatcherConfig, ReqwestHttpClient};
pub use sse::{ServerSentEvent, SseDecoder, SseStream, collect_sse};
pub use websocket::{
    TungsteniteWebSocket, WebSocketConnection, WebSocketError, WebSocketMessage, WebSocketOutbound,
    WebSocketRequest, WebSocketTransport,
};

struct DefaultHttpState {
    config: HttpDispatcherConfig,
    client: Arc<ReqwestHttpClient>,
    no_redirect_client: Arc<ReqwestHttpClient>,
}

#[expect(
    clippy::expect_used,
    reason = "the process-default client cannot recover from a failed build; first-use failure with the builder's message beats silent degradation"
)]
static DEFAULT_HTTP_STATE: LazyLock<RwLock<DefaultHttpState>> = LazyLock::new(|| {
    let config = HttpDispatcherConfig::default();
    let client = Arc::new(
        ReqwestHttpClient::with_config(&config).expect("the process-default reqwest client builds"),
    );
    let no_redirect_client = Arc::new(
        ReqwestHttpClient::with_config_and_redirect(&config, false)
            .expect("the process-default no-redirect reqwest client builds"),
    );
    RwLock::new(DefaultHttpState {
        config,
        client,
        no_redirect_client,
    })
});

#[derive(Debug)]
struct DefaultHttpClientFacade {
    follow_redirects: bool,
}

impl DefaultHttpClientFacade {
    fn snapshot(&self) -> Arc<ReqwestHttpClient> {
        let state = DEFAULT_HTTP_STATE
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        if self.follow_redirects {
            Arc::clone(&state.client)
        } else {
            Arc::clone(&state.no_redirect_client)
        }
    }
}

impl HttpClient for DefaultHttpClientFacade {
    fn execute(&self, request: HttpRequest) -> BoxHttpFuture<Result<HttpResponse, HttpError>> {
        // Snapshot the Arc-configured client and drop the read lock before awaiting.
        let client = self.snapshot();
        Box::pin(async move { client.execute(request).await })
    }
}

static DEFAULT_HTTP_CLIENT: OnceLock<Arc<dyn HttpClient>> = OnceLock::new();
static DEFAULT_NO_REDIRECT_HTTP_CLIENT: OnceLock<Arc<dyn HttpClient>> = OnceLock::new();
static DEFAULT_WEBSOCKET_TRANSPORT: OnceLock<Arc<dyn WebSocketTransport>> = OnceLock::new();

/// Replace the active process-default HTTP configuration and rebuild clients.
///
/// Previously handed-out [`default_http_client`] and
/// [`default_no_redirect_http_client`] handles observe the new settings on
/// subsequent requests while in-flight requests retain their snapshot.
///
/// # Errors
/// Returns the reqwest builder error if the updated client cannot initialize.
pub fn configure_default_http_client(config: HttpDispatcherConfig) -> Result<(), reqwest::Error> {
    let client = Arc::new(ReqwestHttpClient::with_config(&config)?);
    let no_redirect_client = Arc::new(ReqwestHttpClient::with_config_and_redirect(&config, false)?);
    let mut state = DEFAULT_HTTP_STATE
        .write()
        .unwrap_or_else(PoisonError::into_inner);
    state.config = config;
    state.client = client;
    state.no_redirect_client = no_redirect_client;
    drop(state);
    Ok(())
}

/// Update the active settings proxy fallback on the process-default HTTP
/// client while preserving the configured inactivity timeout.
///
/// # Errors
/// Returns the reqwest builder error if the updated client cannot initialize.
pub fn update_default_http_proxy(settings_proxy: Option<String>) -> Result<(), reqwest::Error> {
    let mut next = DEFAULT_HTTP_STATE
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .config
        .clone();
    next.settings_proxy = settings_proxy;
    configure_default_http_client(next)
}

/// Update the active inactivity read timeout on the process-default HTTP
/// client while preserving the configured proxy settings.
///
/// # Errors
/// Returns the reqwest builder error if the updated client cannot initialize.
pub fn update_default_http_idle_timeout(
    idle_timeout_ms: Option<u64>,
) -> Result<(), reqwest::Error> {
    let mut next = DEFAULT_HTTP_STATE
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .config
        .clone();
    next.idle_timeout_ms = idle_timeout_ms;
    configure_default_http_client(next)
}

/// Snapshot the current process-default HTTP configuration.
#[must_use]
pub fn default_http_config() -> HttpDispatcherConfig {
    DEFAULT_HTTP_STATE
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .config
        .clone()
}

/// The process-default client, the port of ambient `globalThis.fetch`.
///
/// Returns a stable facade that snapshots the active [`ReqwestHttpClient`] at
/// execute time, so connection pooling and late dispatcher reconfiguration
/// both work across every caller.
#[must_use]
pub fn default_http_client() -> Arc<dyn HttpClient> {
    DEFAULT_HTTP_CLIENT
        .get_or_init(|| {
            Arc::new(DefaultHttpClientFacade {
                follow_redirects: true,
            })
        })
        .clone()
}

/// The process-default no-redirect client, sharing the same proxy and
/// inactivity-timeout configuration as [`default_http_client`].
#[must_use]
pub fn default_no_redirect_http_client() -> Arc<dyn HttpClient> {
    DEFAULT_NO_REDIRECT_HTTP_CLIENT
        .get_or_init(|| {
            Arc::new(DefaultHttpClientFacade {
                follow_redirects: false,
            })
        })
        .clone()
}

/// The process-default WebSocket transport, the port of ambient
/// `globalThis.WebSocket`: the tokio-tungstenite [`TungsteniteWebSocket`].
#[must_use]
pub fn default_websocket_transport() -> Arc<dyn WebSocketTransport> {
    DEFAULT_WEBSOCKET_TRANSPORT
        .get_or_init(|| Arc::new(TungsteniteWebSocket::new()))
        .clone()
}
