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

use std::sync::{Arc, OnceLock, PoisonError, RwLock};

pub mod client;
pub mod mock;
pub mod reqwest_client;
pub mod sse;
pub mod websocket;

pub use client::{
    BoxHttpFuture, HttpByteStream, HttpClient, HttpError, HttpMethod, HttpReadIdleTimeout,
    HttpRequest, HttpResponse, status_reason,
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

#[derive(Debug)]
struct DefaultHttpClients {
    client: Arc<ReqwestHttpClient>,
    no_redirect_client: Arc<ReqwestHttpClient>,
}

impl DefaultHttpClients {
    fn build(config: &HttpDispatcherConfig) -> Result<Self, reqwest::Error> {
        let client = Arc::new(ReqwestHttpClient::with_config(config)?);
        let no_redirect_client =
            Arc::new(ReqwestHttpClient::with_config_and_redirect(config, false)?);
        Ok(Self {
            client,
            no_redirect_client,
        })
    }

    fn select(&self, follow_redirects: bool) -> Arc<ReqwestHttpClient> {
        if follow_redirects {
            Arc::clone(&self.client)
        } else {
            Arc::clone(&self.no_redirect_client)
        }
    }

    fn with_idle_timeout(&self, idle_timeout_ms: Option<u64>) -> Self {
        Self {
            client: Arc::new(self.client.with_idle_timeout(idle_timeout_ms)),
            no_redirect_client: Arc::new(
                self.no_redirect_client.with_idle_timeout(idle_timeout_ms),
            ),
        }
    }
}

fn same_proxy_config(left: &HttpDispatcherConfig, right: &HttpDispatcherConfig) -> bool {
    left.settings_proxy == right.settings_proxy && left.proxy_env == right.proxy_env
}

#[derive(Debug)]
struct DefaultHttpState {
    config: HttpDispatcherConfig,
    clients: Option<DefaultHttpClients>,
}

impl DefaultHttpState {
    const fn new() -> Self {
        Self {
            config: HttpDispatcherConfig {
                settings_proxy: None,
                idle_timeout_ms: None,
                proxy_env: None,
            },
            clients: None,
        }
    }
}

#[derive(Debug)]
struct DefaultHttpStateCell(RwLock<DefaultHttpState>);

impl DefaultHttpStateCell {
    const fn new() -> Self {
        Self(RwLock::new(DefaultHttpState::new()))
    }

    fn config(&self) -> HttpDispatcherConfig {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .config
            .clone()
    }

    fn configure_with<E>(
        &self,
        config: HttpDispatcherConfig,
        build: fn(&HttpDispatcherConfig) -> Result<DefaultHttpClients, E>,
    ) -> Result<(), E> {
        let mut state = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = state.clients.as_ref()
            && same_proxy_config(&state.config, &config)
        {
            state.clients = Some(existing.with_idle_timeout(config.idle_timeout_ms));
            state.config = config;
            drop(state);
            return Ok(());
        }
        let clients = build(&config)?;
        state.config = config;
        state.clients = Some(clients);
        drop(state);
        Ok(())
    }

    fn update_proxy_with<E>(
        &self,
        settings_proxy: Option<String>,
        build: fn(&HttpDispatcherConfig) -> Result<DefaultHttpClients, E>,
    ) -> Result<(), E> {
        let mut state = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let mut next = state.config.clone();
        next.settings_proxy = settings_proxy;
        let clients = build(&next)?;
        state.config = next;
        state.clients = Some(clients);
        drop(state);
        Ok(())
    }

    fn update_idle_timeout(&self, idle_timeout_ms: Option<u64>) {
        let mut state = self.0.write().unwrap_or_else(PoisonError::into_inner);
        state.config.idle_timeout_ms = idle_timeout_ms;
        if let Some(existing) = state.clients.as_ref() {
            state.clients = Some(existing.with_idle_timeout(idle_timeout_ms));
        }
        drop(state);
    }

    fn snapshot_with(
        &self,
        follow_redirects: bool,
        build: fn(&HttpDispatcherConfig) -> Result<DefaultHttpClients, HttpError>,
    ) -> Result<Arc<ReqwestHttpClient>, HttpError> {
        let existing = self
            .0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clients
            .as_ref()
            .map(|clients| clients.select(follow_redirects));
        if let Some(client) = existing {
            return Ok(client);
        }
        let mut state = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(clients) = &state.clients {
            return Ok(clients.select(follow_redirects));
        }
        let clients = build(&state.config)?;
        let selected = clients.select(follow_redirects);
        state.clients = Some(clients);
        drop(state);
        Ok(selected)
    }
}

fn build_default_clients_transport(
    config: &HttpDispatcherConfig,
) -> Result<DefaultHttpClients, HttpError> {
    DefaultHttpClients::build(config).map_err(|error| HttpError::Transport(error.to_string()))
}

static DEFAULT_HTTP_STATE: DefaultHttpStateCell = DefaultHttpStateCell::new();

#[derive(Debug)]
struct DefaultHttpClientFacade {
    state: &'static DefaultHttpStateCell,
    follow_redirects: bool,
    build: fn(&HttpDispatcherConfig) -> Result<DefaultHttpClients, HttpError>,
}

impl DefaultHttpClientFacade {
    fn snapshot(&self) -> Result<Arc<ReqwestHttpClient>, HttpError> {
        self.state.snapshot_with(self.follow_redirects, self.build)
    }
}

impl HttpClient for DefaultHttpClientFacade {
    fn execute(&self, request: HttpRequest) -> BoxHttpFuture<Result<HttpResponse, HttpError>> {
        let client = self.snapshot();
        Box::pin(async move { client?.execute(request).await })
    }
}

static DEFAULT_HTTP_CLIENT: OnceLock<Arc<dyn HttpClient>> = OnceLock::new();
static DEFAULT_NO_REDIRECT_HTTP_CLIENT: OnceLock<Arc<dyn HttpClient>> = OnceLock::new();
static DEFAULT_WEBSOCKET_TRANSPORT: OnceLock<Arc<dyn WebSocketTransport>> = OnceLock::new();

/// Replace the active process-default HTTP configuration.
///
/// Proxy changes rebuild the client pair atomically; idle-only changes clone
/// the existing pooled clients with the updated ambient read-idle default so
/// keep-alive connection pools stay intact. Previously handed-out
/// [`default_http_client`] and [`default_no_redirect_http_client`] handles
/// observe the new settings on subsequent requests while in-flight requests
/// retain their snapshot.
///
/// # Errors
/// Returns the reqwest builder error if a proxy rebuild cannot initialize.
pub fn configure_default_http_client(config: HttpDispatcherConfig) -> Result<(), reqwest::Error> {
    DEFAULT_HTTP_STATE.configure_with(config, DefaultHttpClients::build)
}

/// Update the active settings proxy fallback on the process-default HTTP
/// client while preserving the configured inactivity timeout.
///
/// # Errors
/// Returns the reqwest builder error if the updated client cannot initialize.
pub fn update_default_http_proxy(settings_proxy: Option<String>) -> Result<(), reqwest::Error> {
    DEFAULT_HTTP_STATE.update_proxy_with(settings_proxy, DefaultHttpClients::build)
}

/// Update the active ambient read-idle timeout on the process-default HTTP
/// client while preserving the configured proxy settings and existing
/// connection pools.
///
/// # Errors
/// Reserved for signature compatibility; idle-only updates reuse existing
/// pooled clients and never fail to build.
pub fn update_default_http_idle_timeout(
    idle_timeout_ms: Option<u64>,
) -> Result<(), reqwest::Error> {
    DEFAULT_HTTP_STATE.update_idle_timeout(idle_timeout_ms);
    Ok(())
}

/// Snapshot the current process-default HTTP configuration.
#[must_use]
pub fn default_http_config() -> HttpDispatcherConfig {
    DEFAULT_HTTP_STATE.config()
}

/// The process-default client, the port of ambient `globalThis.fetch`.
///
/// Returns a stable facade that lazily initializes and snapshots the active
/// [`ReqwestHttpClient`] at execute time, returning client-build failures as
/// [`HttpError::Transport`], so connection pooling and late dispatcher
/// reconfiguration both work across every caller.
#[must_use]
pub fn default_http_client() -> Arc<dyn HttpClient> {
    DEFAULT_HTTP_CLIENT
        .get_or_init(|| {
            Arc::new(DefaultHttpClientFacade {
                state: &DEFAULT_HTTP_STATE,
                follow_redirects: true,
                build: build_default_clients_transport,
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
                state: &DEFAULT_HTTP_STATE,
                follow_redirects: false,
                build: build_default_clients_transport,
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

#[cfg(test)]
mod tests;
