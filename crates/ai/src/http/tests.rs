#![expect(
    clippy::expect_used,
    reason = "unit tests assert exact state transitions and fail immediately on setup errors"
)]

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use super::{
    DefaultHttpClientFacade, DefaultHttpClients, DefaultHttpStateCell, HttpClient,
    HttpDispatcherConfig, HttpError, HttpMethod, HttpReadIdleTimeout, HttpRequest,
    build_default_clients_transport,
};

fn test_request(url: &str) -> HttpRequest {
    HttpRequest {
        method: HttpMethod::Get,
        url: url.to_owned(),
        headers: Vec::new(),
        body: None,
        timeout_ms: None,
        read_idle_timeout: HttpReadIdleTimeout::Inherit,
        signal: CancellationToken::new(),
    }
}

fn failing_execute_build(_config: &HttpDispatcherConfig) -> Result<DefaultHttpClients, HttpError> {
    Err(HttpError::Transport("simulated tls failure".to_owned()))
}

fn failing_configure_build(
    _config: &HttpDispatcherConfig,
) -> Result<DefaultHttpClients, &'static str> {
    Err("simulated reconfigure failure")
}

#[tokio::test]
async fn lazy_http_state_returns_transport_error_on_cold_build_failure() {
    static STATE: DefaultHttpStateCell = DefaultHttpStateCell::new();

    assert_eq!(STATE.config(), HttpDispatcherConfig::default());
    assert!(
        STATE
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clients
            .is_none()
    );

    let failing_facade = DefaultHttpClientFacade {
        state: &STATE,
        follow_redirects: true,
        build: failing_execute_build,
    };
    let error = failing_facade
        .execute(test_request("http://example.invalid/cold-failure"))
        .await
        .expect_err("build failure must surface as HttpError::Transport");
    assert_eq!(
        error,
        HttpError::Transport("simulated tls failure".to_owned())
    );
    assert!(
        STATE
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clients
            .is_none()
    );

    let failed_config = HttpDispatcherConfig {
        settings_proxy: Some("http://127.0.0.1:8080".to_owned()),
        idle_timeout_ms: Some(1_000),
        proxy_env: None,
    };
    assert_eq!(
        STATE.configure_with(failed_config, failing_configure_build),
        Err("simulated reconfigure failure")
    );
    assert_eq!(STATE.config(), HttpDispatcherConfig::default());
    assert!(
        STATE
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clients
            .is_none()
    );
}

#[test]
fn lazy_http_state_installs_and_reconfigures_client_pair_atomically() {
    static STATE: DefaultHttpStateCell = DefaultHttpStateCell::new();
    static BUILD_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn counting_build(config: &HttpDispatcherConfig) -> Result<DefaultHttpClients, HttpError> {
        BUILD_CALLS.fetch_add(1, Ordering::SeqCst);
        build_default_clients_transport(config)
    }

    let follow_facade = DefaultHttpClientFacade {
        state: &STATE,
        follow_redirects: true,
        build: counting_build,
    };
    let no_redirect_facade = DefaultHttpClientFacade {
        state: &STATE,
        follow_redirects: false,
        build: counting_build,
    };
    assert!(format!("{follow_facade:?}").contains("DefaultHttpClientFacade"));

    let first_follow = follow_facade.snapshot().expect("lazy pair init succeeds");
    let first_no_redirect = no_redirect_facade
        .snapshot()
        .expect("no-redirect facade reuses initialized pair");
    let second_follow = follow_facade
        .snapshot()
        .expect("follow facade reuses initialized pair");
    assert_eq!(BUILD_CALLS.load(Ordering::SeqCst), 1);
    assert!(Arc::ptr_eq(&first_follow, &second_follow));
    assert!(!Arc::ptr_eq(&first_follow, &first_no_redirect));

    let next_config = HttpDispatcherConfig {
        settings_proxy: Some("http://127.0.0.1:9090".to_owned()),
        idle_timeout_ms: Some(2_500),
        proxy_env: None,
    };
    STATE
        .configure_with(next_config.clone(), DefaultHttpClients::build)
        .expect("reconfigure installs replacement pair");
    assert_eq!(STATE.config(), next_config);

    let updated_follow = follow_facade.snapshot().expect("updated follow client");
    let updated_no_redirect = no_redirect_facade
        .snapshot()
        .expect("updated no-redirect client");
    assert!(!Arc::ptr_eq(&first_follow, &updated_follow));
    assert!(!Arc::ptr_eq(&first_no_redirect, &updated_no_redirect));

    let rejected_config = HttpDispatcherConfig {
        settings_proxy: Some("http://127.0.0.1:8080".to_owned()),
        idle_timeout_ms: Some(1_000),
        proxy_env: None,
    };
    assert_eq!(
        STATE.configure_with(rejected_config, failing_configure_build),
        Err("simulated reconfigure failure")
    );
    assert_eq!(STATE.config(), next_config);
    assert!(Arc::ptr_eq(
        &follow_facade.snapshot().expect("follow preserved"),
        &updated_follow
    ));
    assert!(Arc::ptr_eq(
        &no_redirect_facade
            .snapshot()
            .expect("no-redirect preserved"),
        &updated_no_redirect
    ));
}

#[test]
fn no_proxy_matcher_handles_ipv4_ipv6_cidrs_ports_and_malformed_entries() {
    use super::reqwest_client::is_no_proxy_match;

    assert!(is_no_proxy_match("127.0.0.1", 8080, "127.0.0.0/8"));
    assert!(is_no_proxy_match("127.255.0.1", 80, "127.0.0.0/8"));
    assert!(!is_no_proxy_match("10.0.0.1", 80, "127.0.0.0/8"));
    assert!(is_no_proxy_match("192.168.1.42", 443, "0.0.0.0/0"));
    assert!(!is_no_proxy_match("::1", 443, "0.0.0.0/0"));
    assert!(is_no_proxy_match("127.0.0.1", 8080, "127.0.0.0/8:8080"));
    assert!(!is_no_proxy_match("127.0.0.1", 9090, "127.0.0.0/8:8080"));

    assert!(is_no_proxy_match("[::1]", 8080, "::1/128"));
    assert!(is_no_proxy_match("[::1]", 8080, "[::1]/128"));
    assert!(is_no_proxy_match("[::1]", 8080, "[::1]"));
    assert!(is_no_proxy_match("[::1]", 8080, "0:0:0:0:0:0:0:1"));
    assert!(is_no_proxy_match("[fe80::42]", 443, "fe80::/10"));
    assert!(!is_no_proxy_match("[fe00::1]", 443, "fe80::/10"));
    assert!(is_no_proxy_match("[fd00::1]", 443, "::/0"));
    assert!(!is_no_proxy_match("127.0.0.1", 443, "::/0"));

    assert!(!is_no_proxy_match("127.0.0.1", 80, "127.0.0.0/33"));
    assert!(!is_no_proxy_match("[::1]", 80, "::1/129"));
    assert!(!is_no_proxy_match("[::1]", 80, "[::1]bad"));
    assert!(!is_no_proxy_match("[::1]", 80, "[::1]:badport"));
    assert!(is_no_proxy_match(
        "api.example.com",
        443,
        "*.example.com, 10.0.0.0/8"
    ));
}

#[test]
fn http_read_idle_timeout_maps_resolves_and_projects_wire_values() {
    let ms_200 = NonZeroU64::new(200).expect("non-zero");
    let ms_500 = NonZeroU64::new(500).expect("non-zero");

    assert_eq!(HttpReadIdleTimeout::default(), HttpReadIdleTimeout::Inherit);
    assert_eq!(
        HttpReadIdleTimeout::from_ms(0),
        HttpReadIdleTimeout::Disabled
    );
    assert_eq!(
        HttpReadIdleTimeout::from_ms(200),
        HttpReadIdleTimeout::After(ms_200)
    );

    assert_eq!(HttpReadIdleTimeout::Inherit.resolve(None), None);
    assert_eq!(
        HttpReadIdleTimeout::Inherit.resolve(Some(ms_200)),
        Some(Duration::from_millis(200))
    );
    assert_eq!(HttpReadIdleTimeout::Disabled.resolve(None), None);
    assert_eq!(HttpReadIdleTimeout::Disabled.resolve(Some(ms_200)), None);
    assert_eq!(
        HttpReadIdleTimeout::After(ms_500).resolve(None),
        Some(Duration::from_millis(500))
    );
    assert_eq!(
        HttpReadIdleTimeout::After(ms_500).resolve(Some(ms_200)),
        Some(Duration::from_millis(500))
    );

    assert_eq!(HttpReadIdleTimeout::Inherit.as_wire_ms(), None);
    assert_eq!(HttpReadIdleTimeout::Disabled.as_wire_ms(), Some(0));
    assert_eq!(HttpReadIdleTimeout::After(ms_500).as_wire_ms(), Some(500));
}

#[test]
fn default_http_state_idle_only_updates_reuse_clients_and_preserve_proxy_atomically() {
    static STATE: DefaultHttpStateCell = DefaultHttpStateCell::new();
    static BUILD_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn counting_build(config: &HttpDispatcherConfig) -> Result<DefaultHttpClients, HttpError> {
        BUILD_CALLS.fetch_add(1, Ordering::SeqCst);
        build_default_clients_transport(config)
    }

    // Updating idle timeout before first use keeps initialization lazy.
    STATE.update_idle_timeout(Some(150));
    assert_eq!(STATE.config().idle_timeout_ms, Some(150));
    assert!(
        STATE
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clients
            .is_none()
    );

    let follow_facade = DefaultHttpClientFacade {
        state: &STATE,
        follow_redirects: true,
        build: counting_build,
    };
    let no_redirect_facade = DefaultHttpClientFacade {
        state: &STATE,
        follow_redirects: false,
        build: counting_build,
    };

    let initial_follow = follow_facade.snapshot().expect("initial follow");
    let initial_probe = no_redirect_facade.snapshot().expect("initial probe");
    assert_eq!(BUILD_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(
        initial_follow.default_read_idle_timeout(),
        NonZeroU64::new(150)
    );
    assert_eq!(
        initial_probe.default_read_idle_timeout(),
        NonZeroU64::new(150)
    );

    // Proxy update preserves idle_timeout_ms and rebuilds once; failures roll back.
    STATE
        .update_proxy_with(Some("http://127.0.0.1:9191".to_owned()), counting_build)
        .expect("proxy update succeeds");
    assert_eq!(BUILD_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(
        STATE.config().settings_proxy.as_deref(),
        Some("http://127.0.0.1:9191")
    );
    assert_eq!(STATE.config().idle_timeout_ms, Some(150));

    assert_eq!(
        STATE.update_proxy_with(
            Some("http://127.0.0.1:9292".to_owned()),
            failing_configure_build,
        ),
        Err("simulated reconfigure failure")
    );
    assert_eq!(
        STATE.config().settings_proxy.as_deref(),
        Some("http://127.0.0.1:9191")
    );

    let before_idle_update = follow_facade
        .snapshot()
        .expect("snapshot before idle update");
    STATE.update_idle_timeout(Some(750));
    assert_eq!(BUILD_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(STATE.config().idle_timeout_ms, Some(750));
    assert_eq!(
        STATE.config().settings_proxy.as_deref(),
        Some("http://127.0.0.1:9191")
    );
    let after_idle_update = follow_facade
        .snapshot()
        .expect("snapshot after idle update");
    assert_eq!(
        before_idle_update.default_read_idle_timeout(),
        NonZeroU64::new(150)
    );
    assert_eq!(
        after_idle_update.default_read_idle_timeout(),
        NonZeroU64::new(750)
    );
    assert_eq!(
        no_redirect_facade
            .snapshot()
            .expect("probe after idle update")
            .default_read_idle_timeout(),
        NonZeroU64::new(750)
    );

    // configure_with with identical proxy config also avoids rebuilding.
    let mut same_proxy_disabled = STATE.config();
    same_proxy_disabled.idle_timeout_ms = None;
    STATE
        .configure_with(same_proxy_disabled, counting_build)
        .expect("idle-only configure reuses existing clients");
    assert_eq!(BUILD_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(
        follow_facade
            .snapshot()
            .expect("disabled snapshot")
            .default_read_idle_timeout(),
        None
    );
}
