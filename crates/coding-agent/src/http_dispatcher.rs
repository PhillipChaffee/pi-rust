//! HTTP dispatcher settings and configuration, upstream's
//! `src/core/http-dispatcher.ts` at pin
//! `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.
//!
//! Upstream installs an undici `EnvHttpProxyAgent` as the process-global
//! dispatcher with idle/header timeouts and tunnels. The port applies the same
//! settings proxy fallback and ambient response-header / inter-chunk read-idle
//! default (`0` disabled) onto the process-default reqwest facade in `pi-ai`
//! without mutating process environment variables (edition 2024 makes
//! `std::env::set_var` unsafe and this workspace forbids `unsafe`); per-request
//! and session-scoped `HttpReadIdleTimeout` policies override or disable that
//! ambient default while sharing the pooled client.
//!
//! Restatement: `reqwest` uses standard absolute-form forwarding for plain HTTP
//! proxy requests and `CONNECT` for HTTPS targets; it does not duplicate
//! Undici's `CONNECT`-for-plain-HTTP tunneling mechanism.

use serde_json::Value;

use crate::config::EnvLookup;

/// The default idle timeout, upstream's `DEFAULT_HTTP_IDLE_TIMEOUT_MS`
/// (Node's undici default would terminate valid long streams; pi raises it).
pub const DEFAULT_HTTP_IDLE_TIMEOUT_MS: i64 = 300_000;

/// One selectable idle-timeout choice, upstream's `HTTP_IDLE_TIMEOUT_CHOICES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpIdleTimeoutChoice {
    /// The settings-UI label, upstream's `label`.
    pub label: &'static str,
    /// The timeout in milliseconds; `0` disables the idle timeout.
    pub timeout_ms: i64,
}

/// The choices upstream's `HTTP_IDLE_TIMEOUT_CHOICES` table carries.
pub const HTTP_IDLE_TIMEOUT_CHOICES: [HttpIdleTimeoutChoice; 5] = [
    HttpIdleTimeoutChoice {
        label: "30 sec",
        timeout_ms: 30_000,
    },
    HttpIdleTimeoutChoice {
        label: "1 min",
        timeout_ms: 60_000,
    },
    HttpIdleTimeoutChoice {
        label: "2 min",
        timeout_ms: 120_000,
    },
    HttpIdleTimeoutChoice {
        label: "5 min",
        timeout_ms: 300_000,
    },
    HttpIdleTimeoutChoice {
        label: "disabled",
        timeout_ms: 0,
    },
];

/// Parse a settings value into an idle timeout, upstream's
/// `parseHttpIdleTimeoutMs`.
///
/// A `"disabled"` string (case-insensitive) means `0`; an empty or
/// whitespace-only string is no setting; a decimal number string parses like
/// JS `Number` (the hex forms node accepts are not ported); a non-negative
/// finite number floors to milliseconds. Anything else is `None`
/// (upstream's `undefined`).
#[must_use]
pub fn parse_http_idle_timeout_ms(value: &Value) -> Option<i64> {
    match value {
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("disabled") {
                return Some(0);
            }
            if trimmed.is_empty() {
                return None;
            }
            parse_http_idle_timeout_ms(&Value::from(trimmed.parse::<f64>().ok()?))
        }
        Value::Number(number) => {
            let value = number.as_f64()?;
            if !value.is_finite() || value < 0.0 {
                return None;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "floor made the value integral; the cast converts the representation only"
            )]
            let floored = value.floor() as i64;
            Some(floored)
        }
        _ => None,
    }
}

/// Format an idle timeout for display, upstream's `formatHttpIdleTimeoutMs`.
///
/// A table label when the value matches a choice, else seconds with the
/// fractional part kept (`1500` → `"1.5 sec"`), mirroring JS number
/// division's shortest round-trip rendering.
#[must_use]
pub fn format_http_idle_timeout_ms(timeout_ms: i64) -> String {
    if let Some(choice) = HTTP_IDLE_TIMEOUT_CHOICES
        .iter()
        .find(|c| c.timeout_ms == timeout_ms)
    {
        return choice.label.to_string();
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "the timeout is a millisecond duration; the mantissa would only lose precision past 2^53 ms"
    )]
    let seconds = timeout_ms as f64 / 1000.0;
    if seconds.fract() == 0.0 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the fract check made the value integral; the cast converts the representation only"
        )]
        let whole = seconds as i64;
        format!("{whole} sec")
    } else {
        format!("{seconds} sec")
    }
}

/// The proxy-env pairs `applyHttpProxySettings` would write, upstream's
/// `process.env.HTTP_PROXY ??= proxy` / `HTTPS_PROXY ??= proxy`.
///
/// A blank proxy applies nothing (upstream's `if (!proxy) return`), and a
/// variable that is set at all — including set to the empty string, which
/// JS nullish assignment keeps — is left untouched. The pairs are ordered
/// `HTTP_PROXY` then `HTTPS_PROXY`, the order the upstream writes run in.
#[must_use]
pub fn http_proxy_env_overrides(
    http_proxy: Option<&str>,
    lookup: &EnvLookup,
) -> Vec<(String, String)> {
    let Some(proxy) = http_proxy.map(str::trim).filter(|proxy| !proxy.is_empty()) else {
        return Vec::new();
    };
    ["HTTP_PROXY", "HTTPS_PROXY"]
        .into_iter()
        .filter(|name| lookup(name).is_none())
        .map(|name| (name.to_string(), proxy.to_string()))
        .collect()
}

/// Apply the settings `httpProxy` fallback to the process-default HTTP client
/// without mutating process environment variables, upstream's
/// `applyHttpProxySettings`.
///
/// A blank value clears the settings fallback (leaving process environment
/// proxy variables in effect). When non-blank, it acts as the fallback for
/// unset `HTTP_PROXY` and `HTTPS_PROXY` while preserving any explicitly set
/// (including explicitly empty) environment variables.
///
/// # Errors
/// Returns an error if the underlying reqwest client cannot rebuild.
pub fn apply_http_proxy_settings(http_proxy: Option<&str>) -> Result<(), String> {
    let proxy = http_proxy
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    pi_ai::http::update_default_http_proxy(proxy).map_err(|error| error.to_string())
}

/// Configure the process-default HTTP client's inactivity read timeout,
/// upstream's `configureHttpDispatcher`.
///
/// Passing `None` applies [`DEFAULT_HTTP_IDLE_TIMEOUT_MS`]; passing `Some(0)`
/// disables the inactivity timeout. Negative values fail with upstream's
/// invalid-timeout wording.
///
/// # Errors
/// Returns an error if `timeout_ms` is negative or if the underlying reqwest
/// client cannot rebuild.
pub fn configure_http_dispatcher(timeout_ms: Option<i64>) -> Result<(), String> {
    let raw = timeout_ms.unwrap_or(DEFAULT_HTTP_IDLE_TIMEOUT_MS);
    let Some(normalized) = parse_http_idle_timeout_ms(&Value::from(raw)) else {
        return Err(format!("Invalid HTTP idle timeout: {raw}"));
    };
    let idle_timeout_ms = u64::try_from(normalized).ok().filter(|ms| *ms > 0);
    pi_ai::http::update_default_http_idle_timeout(idle_timeout_ms)
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests;
