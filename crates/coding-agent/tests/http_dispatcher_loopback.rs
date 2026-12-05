//! Loopback tests for the configurable reqwest HTTP dispatcher facade,
//! explicit proxy selection, inactivity vs deadline timeouts, and offline
//! automatic-request suppression.

#![expect(
    clippy::expect_used,
    reason = "loopback servers and HTTP assertions must fail the test immediately on setup error"
)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use pi_ai::http::{
    HttpClient, HttpDispatcherConfig, HttpError, HttpMethod, HttpRequest, ReqwestHttpClient,
    configure_default_http_client, default_http_client, default_http_config,
    default_no_redirect_http_client,
};
use pi_ai::models::ModelsRefreshOptions;
use pi_coding_agent::http_dispatcher::{apply_http_proxy_settings, configure_http_dispatcher};
use pi_coding_agent::model_runtime::{CreateModelRuntimeOptions, ModelRuntime};
use pi_coding_agent::models_store::InMemoryCodingAgentModelsStore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

static DEFAULT_CLIENT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct RestoreDefaultHttp {
    previous: HttpDispatcherConfig,
}

impl RestoreDefaultHttp {
    fn capture() -> Self {
        Self {
            previous: default_http_config(),
        }
    }
}

impl Drop for RestoreDefaultHttp {
    fn drop(&mut self) {
        let _ = configure_default_http_client(self.previous.clone());
    }
}

async fn read_http_headers(socket: &mut tokio::net::TcpStream) -> Option<String> {
    let mut buf = vec![0_u8; 4096];
    let mut total = 0;
    loop {
        let n = socket.read(&mut buf[total..]).await.ok()?;
        if n == 0 {
            break;
        }
        total += n;
        if buf[..total].windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    Some(String::from_utf8_lossy(&buf[..total]).into_owned())
}

async fn spawn_proxy_server(
    status_line: &'static str,
    body: &'static str,
) -> (String, tokio::task::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind proxy");
    let addr = listener.local_addr().expect("local addr");
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept proxy client");
        let raw = read_http_headers(&mut socket)
            .await
            .expect("read proxy request");
        let response = format!(
            "{status_line}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = socket.write_all(response.as_bytes()).await;
        let _ = socket.shutdown().await;
        raw
    });
    (format!("http://{addr}"), handle)
}

async fn spawn_origin_server(body: &'static str) -> (String, Arc<AtomicUsize>) {
    spawn_counting_server("127.0.0.1:0", body).await
}

fn get_request(url: String, timeout_ms: Option<u64>) -> HttpRequest {
    HttpRequest {
        method: HttpMethod::Get,
        url,
        headers: Vec::new(),
        body: None,
        timeout_ms,
        read_idle_timeout: pi_ai::http::HttpReadIdleTimeout::Inherit,
        signal: CancellationToken::new(),
    }
}

#[tokio::test]
async fn settings_proxy_delivers_plain_http_in_absolute_form_and_honors_lowercase_precedence() {
    let (proxy_a, req_a) = spawn_proxy_server("HTTP/1.1 200 OK", "from-proxy-a").await;
    let (proxy_b, req_b) = spawn_proxy_server("HTTP/1.1 200 OK", "from-proxy-b").await;

    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: Some(proxy_a.clone()),
        idle_timeout_ms: None,
        proxy_env: Some(BTreeMap::new()),
    })
    .expect("client with settings proxy");
    let response = client
        .execute(get_request(
            "http://example.invalid/via-settings".to_owned(),
            None,
        ))
        .await
        .expect("settings proxy response");
    assert_eq!(response.status, 200);
    assert_eq!(
        pi_ai::http::client::read_body_text(response.body)
            .await
            .expect("body"),
        "from-proxy-a"
    );
    let raw_request = req_a.await.expect("captured proxy request");
    assert!(
        raw_request.starts_with("GET http://example.invalid/via-settings HTTP/1.1"),
        "unexpected proxy request line: {raw_request}"
    );

    let env = BTreeMap::from([
        ("http_proxy".to_owned(), proxy_b),
        ("HTTP_PROXY".to_owned(), proxy_a),
    ]);
    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: Some("http://127.0.0.1:1".to_owned()),
        idle_timeout_ms: None,
        proxy_env: Some(env),
    })
    .expect("client with lowercase proxy");
    let response = client
        .execute(get_request(
            "http://example.invalid/via-lower".to_owned(),
            None,
        ))
        .await
        .expect("lowercase proxy response");
    assert_eq!(
        pi_ai::http::client::read_body_text(response.body)
            .await
            .expect("body"),
        "from-proxy-b"
    );
    let raw_lower = req_b.await.expect("captured lower request");
    assert!(raw_lower.starts_with("GET http://example.invalid/via-lower HTTP/1.1"));
}

#[tokio::test]
async fn explicit_empty_proxy_env_disables_fallback_and_no_proxy_bypasses_matching_host() {
    let (origin_url, origin_hits) = spawn_origin_server("direct-origin").await;

    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: Some("http://127.0.0.1:1".to_owned()),
        idle_timeout_ms: None,
        proxy_env: Some(BTreeMap::from([
            ("http_proxy".to_owned(), String::new()),
            ("HTTP_PROXY".to_owned(), "http://127.0.0.1:1".to_owned()),
        ])),
    })
    .expect("client");
    let response = client
        .execute(get_request(format!("{origin_url}/empty-lower"), None))
        .await
        .expect("direct response");
    assert_eq!(
        pi_ai::http::client::read_body_text(response.body)
            .await
            .expect("body"),
        "direct-origin"
    );
    assert_eq!(origin_hits.load(Ordering::SeqCst), 1);

    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: Some("http://127.0.0.1:1".to_owned()),
        idle_timeout_ms: None,
        proxy_env: Some(BTreeMap::from([("HTTP_PROXY".to_owned(), String::new())])),
    })
    .expect("client");
    let response = client
        .execute(get_request(format!("{origin_url}/empty-upper"), None))
        .await
        .expect("direct response");
    assert_eq!(
        pi_ai::http::client::read_body_text(response.body)
            .await
            .expect("body"),
        "direct-origin"
    );
    assert_eq!(origin_hits.load(Ordering::SeqCst), 2);

    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: Some("http://127.0.0.1:1".to_owned()),
        idle_timeout_ms: None,
        proxy_env: Some(BTreeMap::from([(
            "NO_PROXY".to_owned(),
            "127.0.0.1,localhost".to_owned(),
        )])),
    })
    .expect("client");
    let response = client
        .execute(get_request(format!("{origin_url}/no-proxy"), None))
        .await
        .expect("bypassed response");
    assert_eq!(
        pi_ai::http::client::read_body_text(response.body)
            .await
            .expect("body"),
        "direct-origin"
    );
    assert_eq!(origin_hits.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn https_fallback_sends_connect_to_http_proxy_unless_https_proxy_is_explicitly_empty() {
    let (proxy_url, captured) =
        spawn_proxy_server("HTTP/1.1 502 Bad Gateway", "connect-observed").await;
    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: None,
        proxy_env: Some(BTreeMap::from([("HTTP_PROXY".to_owned(), proxy_url)])),
    })
    .expect("client");
    let _ = client
        .execute(get_request(
            "https://example.invalid/secure".to_owned(),
            None,
        ))
        .await;
    let raw = captured.await.expect("connect request");
    assert!(
        raw.starts_with("CONNECT example.invalid:443 HTTP/1.1"),
        "expected CONNECT tunnel request, got: {raw}"
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let unused_proxy = format!("http://{}", listener.local_addr().expect("addr"));
    let proxy_hits = Arc::new(AtomicUsize::new(0));
    let hits = Arc::clone(&proxy_hits);
    let accept_task = tokio::spawn(async move {
        if listener.accept().await.is_ok() {
            hits.fetch_add(1, Ordering::SeqCst);
        }
    });
    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: Some(250),
        proxy_env: Some(BTreeMap::from([
            ("HTTP_PROXY".to_owned(), unused_proxy),
            ("HTTPS_PROXY".to_owned(), String::new()),
        ])),
    })
    .expect("client");
    let _ = client
        .execute(get_request(
            "https://127.0.0.1:1/no-https-fallback".to_owned(),
            Some(500),
        ))
        .await;
    accept_task.abort();
    assert_eq!(proxy_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn inactivity_read_timeout_is_distinct_from_total_deadline_and_zero_disables_it() {
    let stall_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let stall_addr = stall_listener.local_addr().expect("addr");
    tokio::spawn(async move {
        if let Ok((mut socket, _)) = stall_listener.accept().await {
            let mut buf = [0_u8; 512];
            let _ = socket.read(&mut buf).await;
            tokio::time::sleep(Duration::from_millis(600)).await;
        }
    });
    let short_idle = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: Some(120),
        proxy_env: Some(BTreeMap::new()),
    })
    .expect("client");
    let error = short_idle
        .execute(get_request(format!("http://{stall_addr}/stall"), None))
        .await
        .expect_err("stalled response must time out");
    assert_eq!(error, HttpError::Timeout);

    let drip_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let drip_addr = drip_listener.local_addr().expect("addr");
    tokio::spawn(async move {
        if let Ok((mut socket, _)) = drip_listener.accept().await {
            let mut buf = [0_u8; 512];
            let _ = socket.read(&mut buf).await;
            let _ = socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                )
                .await;
            for _ in 0..5 {
                tokio::time::sleep(Duration::from_millis(50)).await;
                let _ = socket.write_all(b"2\r\nok\r\n").await;
                let _ = socket.flush().await;
            }
            let _ = socket.write_all(b"0\r\n\r\n").await;
            let _ = socket.shutdown().await;
        }
    });
    let idle_client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: Some(160),
        proxy_env: Some(BTreeMap::new()),
    })
    .expect("client");
    let response = idle_client
        .execute(get_request(format!("http://{drip_addr}/drip"), None))
        .await
        .expect("dripping response starts");
    let body = pi_ai::http::client::read_body_text(response.body)
        .await
        .expect("dripping stream completes");
    assert_eq!(body, "okokokokok");

    let pause_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let pause_addr = pause_listener.local_addr().expect("addr");
    tokio::spawn(async move {
        if let Ok((mut socket, _)) = pause_listener.accept().await {
            let mut buf = [0_u8; 512];
            let _ = socket.read(&mut buf).await;
            tokio::time::sleep(Duration::from_millis(220)).await;
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndone")
                .await;
            let _ = socket.shutdown().await;
        }
    });
    let disabled_idle = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: Some(0),
        proxy_env: Some(BTreeMap::new()),
    })
    .expect("client");
    let response = disabled_idle
        .execute(get_request(format!("http://{pause_addr}/pause"), None))
        .await
        .expect("disabled timeout completes");
    assert_eq!(
        pi_ai::http::client::read_body_text(response.body)
            .await
            .expect("body"),
        "done"
    );
}

#[tokio::test]
async fn late_reconfiguration_updates_previously_captured_default_and_probe_clients() {
    let _lock = DEFAULT_CLIENT_LOCK.lock().await;
    let _restore = RestoreDefaultHttp::capture();

    let captured_default = default_http_client();
    let captured_probe = default_no_redirect_http_client();

    let (proxy_url, proxy_req) = spawn_proxy_server("HTTP/1.1 200 OK", "via-reconfigured").await;
    let (probe_proxy_url, probe_req) = spawn_proxy_server(
        "HTTP/1.1 302 Found\r\nLocation: https://example.invalid/v1.0.0",
        "",
    )
    .await;

    apply_http_proxy_settings(Some(&proxy_url)).expect("apply proxy");
    configure_http_dispatcher(Some(0)).expect("disable idle timeout");
    assert_eq!(default_http_config().idle_timeout_ms, None);
    assert!(configure_http_dispatcher(Some(-1)).is_err());

    let response = captured_default
        .execute(get_request(
            "http://example.invalid/late-default".to_owned(),
            None,
        ))
        .await
        .expect("captured default sees late proxy");
    assert_eq!(
        pi_ai::http::client::read_body_text(response.body)
            .await
            .expect("body"),
        "via-reconfigured"
    );
    let raw = proxy_req.await.expect("captured request");
    assert!(raw.starts_with("GET http://example.invalid/late-default HTTP/1.1"));

    apply_http_proxy_settings(Some(&probe_proxy_url)).expect("apply probe proxy");
    let response = captured_probe
        .execute(get_request(
            "http://example.invalid/late-probe".to_owned(),
            None,
        ))
        .await
        .expect("captured probe sees late proxy");
    assert_eq!(response.status, 302);
    let raw_probe = probe_req.await.expect("captured probe request");
    assert!(raw_probe.starts_with("GET http://example.invalid/late-probe HTTP/1.1"));
}

#[tokio::test]
async fn offline_model_runtime_suppresses_initial_and_later_default_catalog_refreshes() {
    let (catalog_url, hits) = spawn_origin_server(r#"{"models":[]}"#).await;

    let runtime = ModelRuntime::create(CreateModelRuntimeOptions {
        credentials: Some(Arc::new(pi_coding_agent::auth_storage::AuthStorage::<
            pi_coding_agent::auth_storage::InMemoryAuthStorageBackend,
        >::in_memory(&serde_json::Map::new()))),
        models_path: Some(None),
        models_store: Some(Arc::new(InMemoryCodingAgentModelsStore::default())),
        catalog_base_url: Some(catalog_url),
        allow_model_network: true,
        refresh_on_create: Some(true),
        offline: true,
        ..CreateModelRuntimeOptions::default()
    })
    .await
    .expect("offline model runtime");

    let _ = runtime.refresh(ModelsRefreshOptions::default()).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "offline runtime must never fetch remote catalogs automatically"
    );
}

#[tokio::test]
async fn schemeless_proxy_and_no_proxy_wildcard_ipv6_and_port_rules() {
    let (proxy_url, proxy_req) = spawn_proxy_server("HTTP/1.1 200 OK", "via-schemeless").await;
    let schemeless_proxy = proxy_url.trim_start_matches("http://").to_owned();
    let (origin_url, origin_hits) = spawn_origin_server("direct-origin").await;
    let origin_host_port = origin_url.trim_start_matches("http://").to_owned();

    let mut env_schemeless = BTreeMap::new();
    env_schemeless.insert("http_proxy".to_owned(), schemeless_proxy.clone());
    env_schemeless.insert(
        "no_proxy".to_owned(),
        " , [::1]:8080 , . , 127.0.0.1:1 ".to_owned(),
    );
    let client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: None,
        proxy_env: Some(env_schemeless),
    })
    .expect("client");
    let resp = client
        .execute(get_request(
            "http://example.invalid/schemeless".to_owned(),
            None,
        ))
        .await
        .expect("schemeless proxy ok");
    assert_eq!(
        pi_ai::http::client::read_body_text(resp.body)
            .await
            .expect("body"),
        "via-schemeless"
    );
    assert!(
        proxy_req
            .await
            .expect("req")
            .starts_with("GET http://example.invalid/schemeless HTTP/1.1")
    );

    for bypass in ["*", &format!(" , [::1]:8080 , {origin_host_port} , . ")] {
        let mut env_bypass = BTreeMap::new();
        env_bypass.insert("http_proxy".to_owned(), schemeless_proxy.clone());
        env_bypass.insert("no_proxy".to_owned(), bypass.to_owned());
        let direct_client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
            settings_proxy: None,
            idle_timeout_ms: None,
            proxy_env: Some(env_bypass),
        })
        .expect("direct client");
        let resp = direct_client
            .execute(get_request(format!("{origin_url}/bypass"), None))
            .await
            .expect("direct origin ok");
        assert_eq!(
            pi_ai::http::client::read_body_text(resp.body)
                .await
                .expect("body"),
            "direct-origin"
        );
    }
    assert_eq!(origin_hits.load(Ordering::SeqCst), 2);
}

async fn spawn_counting_server(bind_addr: &str, body: &'static str) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind(bind_addr).await.expect("bind server");
    let addr = listener.local_addr().expect("local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                if read_http_headers(&mut socket).await.is_none() {
                    return;
                }
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    let url = if addr.is_ipv6() {
        format!("http://[{}]:{}", addr.ip(), addr.port())
    } else {
        format!("http://{addr}")
    };
    (url, hits)
}

#[tokio::test]
async fn no_proxy_cidr_bypasses_proxy_for_ipv4_and_ipv6_with_separate_counters() {
    let (proxy_url, proxy_hits) = spawn_counting_server("127.0.0.1:0", "from-proxy").await;
    let (v4_origin_url, v4_origin_hits) = spawn_counting_server("127.0.0.1:0", "direct-v4").await;
    let (v6_origin_url, v6_origin_hits) = spawn_counting_server("[::1]:0", "direct-v6").await;

    let bypass_client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: None,
        proxy_env: Some(BTreeMap::from([
            ("HTTP_PROXY".to_owned(), proxy_url.clone()),
            ("NO_PROXY".to_owned(), "127.0.0.0/8, ::1/128".to_owned()),
        ])),
    })
    .expect("cidr bypass client");

    let v4_resp = bypass_client
        .execute(get_request(format!("{v4_origin_url}/cidr-v4"), None))
        .await
        .expect("ipv4 cidr bypass request");
    assert_eq!(
        pi_ai::http::client::read_body_text(v4_resp.body)
            .await
            .expect("v4 body"),
        "direct-v4"
    );
    assert_eq!(v4_origin_hits.load(Ordering::SeqCst), 1);
    assert_eq!(proxy_hits.load(Ordering::SeqCst), 0);

    let v6_resp = bypass_client
        .execute(get_request(format!("{v6_origin_url}/cidr-v6"), None))
        .await
        .expect("ipv6 cidr bypass request");
    assert_eq!(
        pi_ai::http::client::read_body_text(v6_resp.body)
            .await
            .expect("v6 body"),
        "direct-v6"
    );
    assert_eq!(v6_origin_hits.load(Ordering::SeqCst), 1);
    assert_eq!(proxy_hits.load(Ordering::SeqCst), 0);

    let non_matching_client = ReqwestHttpClient::with_config(&HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: None,
        proxy_env: Some(BTreeMap::from([
            ("HTTP_PROXY".to_owned(), proxy_url),
            ("NO_PROXY".to_owned(), "10.0.0.0/8, fd00::/8".to_owned()),
        ])),
    })
    .expect("non-matching cidr client");

    let proxied_resp = non_matching_client
        .execute(get_request(format!("{v4_origin_url}/proxied"), None))
        .await
        .expect("proxied request");
    assert_eq!(
        pi_ai::http::client::read_body_text(proxied_resp.body)
            .await
            .expect("proxied body"),
        "from-proxy"
    );
    assert_eq!(proxy_hits.load(Ordering::SeqCst), 1);
    assert_eq!(v4_origin_hits.load(Ordering::SeqCst), 1);
}

async fn spawn_keep_alive_server(pause: Duration) -> (String, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind keep-alive server");
    let addr = listener.local_addr().expect("keep-alive local addr");
    let tcp_accepts = Arc::new(AtomicUsize::new(0));
    let http_requests = Arc::new(AtomicUsize::new(0));
    let accepts = Arc::clone(&tcp_accepts);
    let requests = Arc::clone(&http_requests);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            accepts.fetch_add(1, Ordering::SeqCst);
            let requests = Arc::clone(&requests);
            tokio::spawn(async move {
                loop {
                    let Some(headers) = read_http_headers(&mut socket).await else {
                        return;
                    };
                    if headers.is_empty() {
                        return;
                    }
                    requests.fetch_add(1, Ordering::SeqCst);
                    if headers.starts_with("GET /pause ") {
                        tokio::time::sleep(pause).await;
                    }
                    let response =
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok";
                    if socket.write_all(response).await.is_err() || socket.flush().await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    (format!("http://{addr}"), tcp_accepts, http_requests)
}

#[tokio::test]
async fn default_http_client_reuses_one_keep_alive_pool_across_read_idle_policies_and_ambient_updates()
 {
    use pi_ai::http::HttpReadIdleTimeout;

    let _lock = DEFAULT_CLIENT_LOCK.lock().await;
    let _restore = RestoreDefaultHttp::capture();

    configure_default_http_client(HttpDispatcherConfig {
        settings_proxy: None,
        idle_timeout_ms: Some(150),
        proxy_env: Some(BTreeMap::new()),
    })
    .expect("configure direct loopback default client");

    let (base_url, tcp_accepts, http_requests) =
        spawn_keep_alive_server(Duration::from_millis(220)).await;
    let client = default_http_client();

    let send = |path: &str, policy: HttpReadIdleTimeout| {
        let client = Arc::clone(&client);
        let mut req = get_request(format!("{base_url}{path}"), None);
        req.read_idle_timeout = policy;
        async move {
            let response = client.execute(req).await.expect("keep-alive request");
            assert_eq!(response.status, 200);
            assert_eq!(
                pi_ai::http::client::read_body_text(response.body)
                    .await
                    .expect("keep-alive body"),
                "ok"
            );
        }
    };

    // 1-3: Inherit (150ms ambient), Disabled override, and longer After(500) override share pool.
    send("/fast", HttpReadIdleTimeout::Inherit).await;
    send("/pause", HttpReadIdleTimeout::Disabled).await;
    send("/pause", HttpReadIdleTimeout::from_ms(500)).await;

    // 4-5: Idle-only ambient updates reuse the same reqwest connection pool without rebuilding.
    configure_http_dispatcher(Some(600)).expect("raise ambient idle timeout");
    send("/pause", HttpReadIdleTimeout::Inherit).await;
    configure_http_dispatcher(Some(0)).expect("disable ambient idle timeout");
    send("/pause", HttpReadIdleTimeout::Inherit).await;

    assert_eq!(http_requests.load(Ordering::SeqCst), 5);
    assert_eq!(
        tcp_accepts.load(Ordering::SeqCst),
        1,
        "one keep-alive connection pool must be reused across policies and idle-only ambient updates"
    );
}
