//! Loopback OpenAI-completions SSE server fixtures for HTTP read-idle tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// How the loopback OpenAI-completions SSE server paces response frames.
#[derive(Clone, Copy, Debug)]
pub enum OpenAiSseScript {
    /// Emit ten single-character deltas spaced by `step_delay`, then finish cleanly.
    Drip {
        /// Delay between consecutive SSE delta frames.
        step_delay: Duration,
    },
    /// Emit an initial `"partial"` delta, hold the open stream silent for `pause`,
    /// then finish cleanly with `"-resumed"` and `finish_reason: "stop"`.
    StallThenResume {
        /// Silence window after the first SSE frame before resuming.
        pause: Duration,
    },
}

/// Drain one HTTP/1.1 request (headers plus `Content-Length` body) from a loopback socket.
pub async fn consume_http_request(socket: &mut tokio::net::TcpStream) {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0_u8; 1024];
    let header_end = loop {
        let Ok(read) = socket.read(&mut chunk).await else {
            return;
        };
        if read == 0 {
            return;
        }
        buf.extend_from_slice(&chunk[..read]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end]);
    let content_length = header_text
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    let mut remaining = content_length.saturating_sub(buf.len() - header_end);
    while remaining > 0 {
        let to_read = remaining.min(chunk.len());
        let Ok(read) = socket.read(&mut chunk[..to_read]).await else {
            return;
        };
        if read == 0 {
            break;
        }
        remaining = remaining.saturating_sub(read);
    }
}

async fn write_chunk(socket: &mut tokio::net::TcpStream, frame: &str) -> bool {
    let chunk = format!("{:x}\r\n{frame}\r\n", frame.len());
    socket.write_all(chunk.as_bytes()).await.is_ok() && socket.flush().await.is_ok()
}

fn delta_sse_frame(id: &str, role: Option<&str>, content: &str) -> String {
    let delta = role.map_or_else(
        || json!({ "content": content }),
        |role| json!({ "role": role, "content": content }),
    );
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "loopback-1",
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": serde_json::Value::Null,
        }]
    });
    format!("data: {payload}\n\n")
}

fn finish_sse_frame(id: &str) -> String {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "loopback-1",
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop",
        }]
    });
    format!("data: {payload}\n\ndata: [DONE]\n\n")
}

/// Spawn a loopback OpenAI-completions SSE server implementing `script`.
///
/// Returns `(base_url, hit_counter)` where `base_url` ends in `/v1`.
#[allow(
    clippy::expect_used,
    reason = "loopback fixture panics only if local port bind fails"
)]
pub async fn spawn_openai_sse_server(script: OpenAiSseScript) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback OpenAI SSE server");
    let addr = listener.local_addr().expect("loopback SSE local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_for_task = Arc::clone(&hits);

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            hits_for_task.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                consume_http_request(&mut socket).await;
                let head = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Transfer-Encoding: chunked\r\n",
                    "Connection: close\r\n\r\n",
                );
                if socket.write_all(head.as_bytes()).await.is_err() || socket.flush().await.is_err()
                {
                    return;
                }

                match script {
                    OpenAiSseScript::Drip { step_delay } => {
                        for (index, piece) in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
                            .iter()
                            .enumerate()
                        {
                            if !step_delay.is_zero() {
                                tokio::time::sleep(step_delay).await;
                            }
                            let role = (index == 0).then_some("assistant");
                            if !write_chunk(
                                &mut socket,
                                &delta_sse_frame("chatcmpl-drip", role, piece),
                            )
                            .await
                            {
                                return;
                            }
                        }
                        if !write_chunk(&mut socket, &finish_sse_frame("chatcmpl-drip")).await {
                            return;
                        }
                    }
                    OpenAiSseScript::StallThenResume { pause } => {
                        if !write_chunk(
                            &mut socket,
                            &delta_sse_frame("chatcmpl-stall", Some("assistant"), "partial"),
                        )
                        .await
                        {
                            return;
                        }
                        tokio::time::sleep(pause).await;
                        if !write_chunk(
                            &mut socket,
                            &delta_sse_frame("chatcmpl-stall", None, "-resumed"),
                        )
                        .await
                        {
                            return;
                        }
                        if !write_chunk(&mut socket, &finish_sse_frame("chatcmpl-stall")).await {
                            return;
                        }
                    }
                }

                let _ = socket.write_all(b"0\r\n\r\n").await;
                let _ = socket.shutdown().await;
            });
        }
    });

    (format!("http://{addr}/v1"), hits)
}

/// Register a loopback `openai-completions` provider on `runtime` and return its [`pi_ai::types::Model`].
#[allow(
    clippy::expect_used,
    reason = "loopback test fixture panics only if provider registration fails"
)]
pub fn register_loopback_openai_model(
    runtime: &pi_coding_agent::model_runtime::ModelRuntime,
    provider_id: &str,
    base_url: &str,
) -> pi_ai::types::Model {
    use pi_ai::types::{Api, Modality, Model, ProviderId};
    use pi_coding_agent::provider_composer::ProviderConfigInput;

    let model = Model {
        id: "loopback-1".to_owned(),
        name: "Loopback HTTP".to_owned(),
        api: Api::from("openai-completions"),
        provider: ProviderId(provider_id.to_owned()),
        base_url: base_url.to_owned(),
        reasoning: false,
        thinking_level_map: None,
        input: vec![Modality::Text],
        cost: super::model_layer::zero_cost(),
        context_window: 128_000,
        max_tokens: 4096,
        sampling_params: None,
        headers: None,
        compat: None,
    };
    runtime
        .register_provider(
            provider_id,
            ProviderConfigInput {
                base_url: Some(base_url.to_owned()),
                api: Some(Api::from("openai-completions")),
                api_key: Some("loopback-http-key".to_owned()),
                models: Some(vec![super::sdk_fixture::provider_model(
                    "loopback-1",
                    false,
                    vec![Modality::Text],
                )]),
                ..ProviderConfigInput::default()
            },
        )
        .expect("register loopback OpenAI provider");
    model
}

/// Register a loopback `openai-codex-responses` provider on `runtime` and return its [`pi_ai::types::Model`].
#[allow(
    clippy::expect_used,
    reason = "loopback test fixture panics only if provider registration fails"
)]
pub fn register_loopback_codex_model(
    runtime: &pi_coding_agent::model_runtime::ModelRuntime,
    provider_id: &str,
    model_id: &str,
    base_url: &str,
    account_id: &str,
) -> pi_ai::types::Model {
    use base64::Engine as _;
    use pi_ai::types::{Api, Modality, Model, ProviderId};
    use pi_coding_agent::provider_composer::ProviderConfigInput;

    let claims =
        json!({ "https://api.openai.com/auth": { "chatgpt_account_id": account_id } }).to_string();
    let token = format!(
        "hdr.{}.sig",
        base64::engine::general_purpose::STANDARD.encode(claims.as_bytes())
    );
    let model = Model {
        id: model_id.to_owned(),
        name: "Loopback Codex".to_owned(),
        api: Api::from("openai-codex-responses"),
        provider: ProviderId(provider_id.to_owned()),
        base_url: base_url.to_owned(),
        reasoning: true,
        thinking_level_map: None,
        input: vec![Modality::Text],
        cost: super::model_layer::zero_cost(),
        context_window: 128_000,
        max_tokens: 4096,
        sampling_params: None,
        headers: None,
        compat: None,
    };
    runtime
        .register_provider(
            provider_id,
            ProviderConfigInput {
                base_url: Some(base_url.to_owned()),
                api: Some(Api::from("openai-codex-responses")),
                api_key: Some(token),
                models: Some(vec![super::sdk_fixture::provider_model(
                    model_id,
                    true,
                    vec![Modality::Text],
                )]),
                ..ProviderConfigInput::default()
            },
        )
        .expect("register loopback Codex provider");
    model
}
