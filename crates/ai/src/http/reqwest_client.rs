//! The process-default [`HttpClient`]: reqwest 0.12 + rustls, the stack
//! decision's wire client behind the seam.

use std::collections::BTreeMap;
use std::future::Future;
use std::net::IpAddr;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::task::Poll;
use std::time::Duration;

use bytes::Bytes;
use futures_core::Stream;
use tokio_util::sync::CancellationToken;

use crate::http::client::{
    BoxHttpFuture, HttpByteStream, HttpClient, HttpError, HttpMethod, HttpRequest, HttpResponse,
};

/// Explicit proxy and inactivity-timeout configuration for [`ReqwestHttpClient`].
///
/// Proxy resolution follows environment conventions without mutating process
/// environment variables: lowercase `*_proxy`/`no_proxy` take precedence over
/// uppercase `*_PROXY`/`NO_PROXY`, explicit empty values disable proxying
/// rather than falling back, `settings_proxy` fills unset uppercase
/// `HTTP_PROXY`/`HTTPS_PROXY` (matching upstream's `??=`), and unset HTTPS
/// proxy falls back to HTTP proxy.
///
/// Restatement: `reqwest` forwards plain HTTP proxy requests in standard
/// absolute-form rather than Undici's CONNECT-for-plain-HTTP tunnel; HTTPS
/// targets tunnel with `CONNECT` as usual.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HttpDispatcherConfig {
    /// Fallback proxy URL from settings (`httpProxy`), applied when
    /// `HTTP_PROXY` / `HTTPS_PROXY` are unset.
    pub settings_proxy: Option<String>,
    /// Ambient default response-header and inter-chunk read-idle timeout in
    /// milliseconds, applied when [`HttpRequest::read_idle_timeout`] is
    /// [`crate::http::HttpReadIdleTimeout::Inherit`]. Distinct from
    /// per-request total deadlines ([`HttpRequest::timeout_ms`]).
    /// `None` or `Some(0)` disables the ambient read-idle timeout.
    pub idle_timeout_ms: Option<u64>,
    /// Optional explicit environment map used instead of reading the process
    /// environment, keeping proxy resolution tests hermetic without `set_var`.
    pub proxy_env: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Clone)]
struct ResolvedProxyConfig {
    http: Option<reqwest::Url>,
    https: Option<reqwest::Url>,
    bypass: String,
}

impl ResolvedProxyConfig {
    fn from_dispatcher(config: &HttpDispatcherConfig) -> Self {
        let lookup = |key: &str| -> Option<String> {
            config
                .proxy_env
                .as_ref()
                .map_or_else(|| std::env::var(key).ok(), |env| env.get(key).cloned())
        };
        let settings_proxy = config
            .settings_proxy
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);

        let upper_http = lookup("HTTP_PROXY").or_else(|| settings_proxy.clone());
        let upper_https = lookup("HTTPS_PROXY").or(settings_proxy);

        let raw_http = lookup("http_proxy").or(upper_http);
        let raw_https = lookup("https_proxy")
            .or(upper_https)
            .or_else(|| raw_http.clone());
        let raw_all = lookup("all_proxy").or_else(|| lookup("ALL_PROXY"));
        let raw_no_proxy = lookup("no_proxy").or_else(|| lookup("NO_PROXY"));

        let effective_http = raw_http.or_else(|| raw_all.clone());
        let effective_https = raw_https.or(raw_all);

        Self {
            http: parse_proxy_url(effective_http.as_deref(), "http"),
            https: parse_proxy_url(effective_https.as_deref(), "http"),
            bypass: raw_no_proxy.unwrap_or_default().to_ascii_lowercase(),
        }
    }

    fn proxy_for(&self, target: &reqwest::Url) -> Option<reqwest::Url> {
        let host = target.host_str()?;
        let port = target.port_or_known_default().unwrap_or(0);
        if is_no_proxy_match(host, port, &self.bypass) {
            return None;
        }
        match target.scheme() {
            "http" => self.http.clone(),
            "https" => self.https.clone(),
            _ => None,
        }
    }

    const fn has_any_proxy(&self) -> bool {
        self.http.is_some() || self.https.is_some()
    }
}

fn parse_proxy_url(raw: Option<&str>, default_scheme: &str) -> Option<reqwest::Url> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let with_scheme = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("{default_scheme}://{trimmed}")
    };
    let parsed = reqwest::Url::parse(&with_scheme).ok()?;
    matches!(parsed.scheme(), "http" | "https").then_some(parsed)
}

fn strip_ipv6_brackets(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host)
}

fn parse_no_proxy_entry(entry: &str) -> Option<(String, u16)> {
    let trimmed = entry.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(closing) = rest.find(']')
    {
        let host = &rest[..closing];
        let suffix = &rest[closing + 1..];
        if suffix.is_empty() {
            return Some((host.to_owned(), 0));
        }
        if let Some(port_str) = suffix.strip_prefix(':') {
            let port = port_str.parse::<u16>().ok()?;
            return Some((host.to_owned(), port));
        }
        if suffix.starts_with('/') {
            return Some((format!("{host}{suffix}"), 0));
        }
        return None;
    }
    if trimmed.matches(':').count() == 1
        && let Some((host, port_str)) = trimmed.split_once(':')
        && let Ok(port) = port_str.parse::<u16>()
    {
        return Some((host.to_owned(), port));
    }
    Some((trimmed, 0))
}

fn parse_cidr(entry: &str) -> Option<(IpAddr, u32)> {
    let (addr_str, prefix_str) = entry.split_once('/')?;
    let network: IpAddr = addr_str.parse().ok()?;
    let prefix: u32 = prefix_str.parse().ok()?;
    let max_prefix = match network {
        IpAddr::V4(_) => 32,
        IpAddr::V6(_) => 128,
    };
    (prefix <= max_prefix).then_some((network, prefix))
}

fn ip_matches_cidr(target: IpAddr, network: IpAddr, prefix: u32) -> bool {
    match (target, network) {
        (IpAddr::V4(target), IpAddr::V4(network)) => {
            if prefix == 0 {
                return true;
            }
            let mask = u32::MAX << (32 - prefix);
            (u32::from(target) & mask) == (u32::from(network) & mask)
        }
        (IpAddr::V6(target), IpAddr::V6(network)) => {
            if prefix == 0 {
                return true;
            }
            let mask = u128::MAX << (128 - prefix);
            (u128::from(target) & mask) == (u128::from(network) & mask)
        }
        _ => false,
    }
}

pub(crate) fn is_no_proxy_match(hostname: &str, port: u16, no_proxy: &str) -> bool {
    if no_proxy.is_empty() {
        return false;
    }
    if no_proxy.trim() == "*" {
        return true;
    }
    let target_host = strip_ipv6_brackets(&hostname.to_ascii_lowercase()).to_owned();
    let target_ip = target_host.parse::<IpAddr>().ok();
    no_proxy
        .split(|ch: char| ch == ',' || ch.is_whitespace())
        .any(|entry| {
            let Some((raw_host, entry_port)) = parse_no_proxy_entry(entry) else {
                return false;
            };
            if entry_port != 0 && entry_port != port {
                return false;
            }
            let domain = strip_ipv6_brackets(&raw_host);
            if let Some(target_ip) = target_ip {
                if let Some((network, prefix)) = parse_cidr(domain) {
                    return ip_matches_cidr(target_ip, network, prefix);
                }
                if let Ok(entry_ip) = domain.parse::<IpAddr>() {
                    return target_ip == entry_ip;
                }
            }
            let domain = domain
                .strip_prefix("*.")
                .or_else(|| domain.strip_prefix('.'))
                .or_else(|| domain.strip_prefix('*'))
                .unwrap_or(domain);
            if domain.is_empty() {
                return false;
            }
            target_host == domain || target_host.ends_with(&format!(".{domain}"))
        })
}

/// The reqwest-backed [`HttpClient`], the port of `globalThis.fetch` as the
/// ambient default (`packages/ai/src/types.ts:115`).
#[derive(Debug, Clone)]
pub struct ReqwestHttpClient {
    client: reqwest::Client,
    default_read_idle_timeout: Option<NonZeroU64>,
}

impl ReqwestHttpClient {
    /// Build the client with rustls, webpki trust roots, and explicit env proxy
    /// support.
    ///
    /// # Errors
    /// Returns the builder's error when the TLS backend or the proxy
    /// configuration the environment describes cannot initialize.
    pub fn new() -> Result<Self, reqwest::Error> {
        Self::with_config(&HttpDispatcherConfig::default())
    }

    /// Build the client from explicit proxy and inactivity-timeout settings.
    ///
    /// # Errors
    /// Returns the builder's error when the TLS backend cannot initialize.
    pub fn with_config(config: &HttpDispatcherConfig) -> Result<Self, reqwest::Error> {
        Self::with_config_and_redirect(config, true)
    }

    /// Build the client from explicit proxy and inactivity-timeout settings,
    /// optionally refusing redirects (used by managed-tool release probes).
    ///
    /// # Errors
    /// Returns the builder's error when the TLS backend cannot initialize.
    pub fn with_config_and_redirect(
        config: &HttpDispatcherConfig,
        follow_redirects: bool,
    ) -> Result<Self, reqwest::Error> {
        let proxy_config = ResolvedProxyConfig::from_dispatcher(config);
        let mut builder = reqwest::Client::builder().no_proxy();
        if !follow_redirects {
            builder = builder.redirect(reqwest::redirect::Policy::none());
        }
        if proxy_config.has_any_proxy() {
            builder = builder.proxy(reqwest::Proxy::custom(move |url| {
                proxy_config.proxy_for(url)
            }));
        }
        Ok(Self {
            client: builder.build()?,
            default_read_idle_timeout: config.idle_timeout_ms.and_then(NonZeroU64::new),
        })
    }

    /// Clone this client with an updated ambient read-idle default while
    /// sharing the existing reqwest connection pool.
    #[must_use]
    pub(crate) fn with_idle_timeout(&self, idle_timeout_ms: Option<u64>) -> Self {
        Self {
            client: self.client.clone(),
            default_read_idle_timeout: idle_timeout_ms.and_then(NonZeroU64::new),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn default_read_idle_timeout(&self) -> Option<NonZeroU64> {
        self.default_read_idle_timeout
    }
}

impl Default for ReqwestHttpClient {
    fn default() -> Self {
        // The process default cannot hand a build failure to a caller — every
        // provider request rides this client — so a broken TLS or proxy
        // environment must fail loudly here rather than degrade silently.
        #[expect(
            clippy::expect_used,
            reason = "the process-default client cannot recover from a failed build; first-use failure with the builder's message beats silent degradation"
        )]
        Self::new().expect("the process-default reqwest client must build")
    }
}

/// Map a reqwest failure to the seam's error vocabulary.
fn transport_error(error: &reqwest::Error) -> HttpError {
    if error.is_timeout() {
        HttpError::Timeout
    } else {
        HttpError::Transport(error.to_string())
    }
}

/// Race awaiting response headers against request cancellation and an optional
/// read-idle timer, giving cancellation highest priority.
async fn send_with_policy(
    send: impl Future<Output = Result<reqwest::Response, reqwest::Error>>,
    signal: &CancellationToken,
    read_idle: Option<Duration>,
) -> Result<reqwest::Response, HttpError> {
    match read_idle {
        None => {
            tokio::select! {
                biased;
                () = signal.cancelled() => Err(HttpError::Aborted),
                result = send => result.map_err(|error| transport_error(&error)),
            }
        }
        Some(limit) => {
            tokio::select! {
                biased;
                () = signal.cancelled() => Err(HttpError::Aborted),
                result = send => result.map_err(|error| transport_error(&error)),
                () = tokio::time::sleep(limit) => Err(HttpError::Timeout),
            }
        }
    }
}

/// Race a body read against the request's cancellation token and optional
/// inter-chunk read-idle timer, resetting on each successful chunk and fusing
/// after any terminal error or EOF.
fn raced_body(
    body: impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
    signal: CancellationToken,
    read_idle: Option<Duration>,
) -> HttpByteStream {
    let mut body = Box::pin(body);
    let mut cancelled = Box::pin(signal.cancelled_owned());
    let mut idle_sleep: Option<Pin<Box<tokio::time::Sleep>>> = None;
    let mut terminated = false;
    HttpByteStream::new(futures_util::stream::poll_fn(move |cx| {
        if terminated {
            return Poll::Ready(None);
        }
        if cancelled.as_mut().poll(cx).is_ready() {
            terminated = true;
            idle_sleep = None;
            return Poll::Ready(Some(Err(HttpError::Aborted)));
        }
        match body.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                idle_sleep = None;
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(error))) => {
                terminated = true;
                idle_sleep = None;
                Poll::Ready(Some(Err(transport_error(&error))))
            }
            Poll::Ready(None) => {
                terminated = true;
                idle_sleep = None;
                Poll::Ready(None)
            }
            Poll::Pending => {
                if let Some(limit) = read_idle {
                    let sleep =
                        idle_sleep.get_or_insert_with(|| Box::pin(tokio::time::sleep(limit)));
                    if sleep.as_mut().poll(cx).is_ready() {
                        terminated = true;
                        idle_sleep = None;
                        return Poll::Ready(Some(Err(HttpError::Timeout)));
                    }
                }
                Poll::Pending
            }
        }
    }))
}

/// Convert the wire header pairs to reqwest's map, preserving duplicates and
/// order.
///
/// # Errors
/// Returns [`HttpError::Transport`] when a pair is not a valid HTTP header.
fn header_map(pairs: &[(String, String)]) -> Result<reqwest::header::HeaderMap, HttpError> {
    let mut headers = reqwest::header::HeaderMap::new();
    for (name, value) in pairs {
        let name = reqwest::header::HeaderName::from_bytes(name.as_bytes()).map_err(|error| {
            HttpError::Transport(format!("invalid header name {name:?}: {error}"))
        })?;
        let value = reqwest::header::HeaderValue::from_str(value).map_err(|error| {
            HttpError::Transport(format!("invalid header value {value:?}: {error}"))
        })?;
        headers.append(name, value);
    }
    Ok(headers)
}

impl HttpClient for ReqwestHttpClient {
    fn execute(&self, request: HttpRequest) -> BoxHttpFuture<Result<HttpResponse, HttpError>> {
        let client = self.client.clone();
        let default_read_idle_timeout = self.default_read_idle_timeout;
        Box::pin(async move {
            if request.signal.is_cancelled() {
                return Err(HttpError::Aborted);
            }
            let read_idle = request.read_idle_timeout.resolve(default_read_idle_timeout);

            let method = match &request.method {
                HttpMethod::Get => reqwest::Method::GET,
                HttpMethod::Post => reqwest::Method::POST,
                HttpMethod::Put => reqwest::Method::PUT,
                HttpMethod::Delete => reqwest::Method::DELETE,
                HttpMethod::Patch => reqwest::Method::PATCH,
                HttpMethod::Head => reqwest::Method::HEAD,
                HttpMethod::Custom(method) => reqwest::Method::from_bytes(method.as_bytes())
                    .map_err(|error| {
                        HttpError::Transport(format!("invalid method {method:?}: {error}"))
                    })?,
            };

            let mut request_builder = client
                .request(method, &request.url)
                .headers(header_map(&request.headers)?);
            if let Some(timeout_ms) = request.timeout_ms {
                request_builder = request_builder.timeout(Duration::from_millis(timeout_ms));
            }
            if let Some(body) = request.body {
                request_builder = request_builder.body(body.to_vec());
            }

            let response =
                send_with_policy(request_builder.send(), &request.signal, read_idle).await?;

            let status = response.status().as_u16();
            let headers = response
                .headers()
                .iter()
                .map(|(name, value)| {
                    (
                        name.as_str().to_owned(),
                        String::from_utf8_lossy(value.as_bytes()).into_owned(),
                    )
                })
                .collect::<Vec<(String, String)>>();
            let body = raced_body(response.bytes_stream(), request.signal, read_idle);

            Ok(HttpResponse {
                status,
                headers,
                body,
            })
        })
    }
}
