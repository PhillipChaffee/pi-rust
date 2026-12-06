//! The SDK stream-option wiring, upstream's `test/sdk-stream-options.test.ts`
//! at pin `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "the tests pin outcomes; an unexpected result panics by design"
)]

mod common;

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use pi_ai::api::openai_codex_responses;
use pi_ai::http::{
    HttpDispatcherConfig, MockWebSocketPeer, MockWebSocketTransport, WebSocketMessage,
    WebSocketOutbound, configure_default_http_client, default_http_config,
};
use pi_ai::types::Api;
use pi_ai::types::AssistantBlock;
use pi_ai::types::AssistantMessage;
use pi_ai::types::AssistantMessageEvent;
use pi_ai::types::Context;
use pi_ai::types::Modality;
use pi_ai::types::Model;
use pi_ai::types::ProviderId;
use pi_ai::types::ProviderResponse;
use pi_ai::types::SimpleStreamOptions;
use pi_ai::types::StopReason;
use pi_ai::types::TextContent;
use pi_ai::types::Transport;
use pi_ai::utils::event_stream::assistant_message_event_stream;
use pi_coding_agent::core::agent_session::AgentSession;
use pi_coding_agent::core::sdk::CreateAgentSessionOptions;
use pi_coding_agent::core::sdk::create_agent_session;
use pi_coding_agent::extensions::api::InlineExtension;
use pi_coding_agent::extensions::events::ExtensionEvent;
use pi_coding_agent::extensions::results::HandlerResult;
use pi_coding_agent::provider_composer::ProviderConfigInput;
use pi_coding_agent::resource_loader::DefaultResourceLoader;
use pi_coding_agent::resource_loader::DefaultResourceLoaderOptions;
use pi_coding_agent::session_manager::SessionManager;
use pi_coding_agent::settings_manager::InMemorySettingsStorage;
use pi_coding_agent::settings_manager::Settings;
use pi_coding_agent::settings_manager::SettingsManager;
use pi_coding_agent::settings_manager::SettingsManagerCreateOptions;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;

fn capture_model() -> Model {
    Model {
        id: "capture-model".to_owned(),
        name: "Capture Model".to_owned(),
        api: Api::from("openai-completions"),
        provider: ProviderId("capture-provider".to_owned()),
        base_url: "https://capture.invalid/v1".to_owned(),
        reasoning: false,
        thinking_level_map: None,
        input: vec![Modality::Text],
        cost: common::model_layer::zero_cost(),
        context_window: 128_000,
        max_tokens: 4096,
        sampling_params: None,
        headers: Some(std::collections::BTreeMap::from([(
            "x-model".to_owned(),
            "model".to_owned(),
        )])),
        compat: None,
    }
}

fn done_message(api: &Api) -> AssistantMessage {
    AssistantMessage {
        content: vec![AssistantBlock::Text(TextContent {
            text: "ok".to_owned(),
            text_signature: None,
        })],
        api: api.clone(),
        provider: ProviderId("capture-provider".to_owned()),
        model: "capture-model".to_owned(),
        response_model: None,
        response_id: None,
        provider_thinking_level: None,
        diagnostics: None,
        usage: pi_ai::types::Usage::default(),
        stop_reason: StopReason::Stop,
        deferred: None,
        error_message: None,
        raw_stop_reason: None,
        end_turn: None,
        timestamp: 1,
    }
}

fn header_hook() -> InlineExtension {
    InlineExtension {
        name: None,
        hidden: false,
        factory: Arc::new(|api: Arc<pi_coding_agent::extensions::api::ExtensionApi>| {
            Box::pin(async move {
                api.on(
                    "before_provider_headers",
                    Arc::new(|event: ExtensionEvent, _ctx| {
                        Box::pin(async move {
                            let ExtensionEvent::BeforeProviderHeaders { mut headers } = event
                            else {
                                return HandlerResult::None;
                            };
                            let value = ["x-provider", "x-model", "x-explicit"]
                                .iter()
                                .map(|key| {
                                    headers.get(*key).and_then(Clone::clone).unwrap_or_default()
                                })
                                .collect::<Vec<_>>()
                                .join(":");
                            headers.insert("x-hook".to_owned(), Some(value));
                            HandlerResult::BeforeProviderHeaders(headers)
                        })
                    }),
                )
                .expect("the handler registers");
                Ok(())
            })
        }),
    }
}

async fn build_session(
    cwd: &std::path::Path,
    agent_dir: &std::path::Path,
    runtime: pi_coding_agent::model_runtime::ModelRuntime,
    model: Model,
    settings: &Settings,
    extensions: Vec<InlineExtension>,
) -> Arc<AgentSession<InMemorySettingsStorage>> {
    let settings_manager =
        SettingsManager::in_memory(settings, SettingsManagerCreateOptions::default());
    let lifecycle = pi_coding_agent::core::runtime_terminal::RuntimeLifecycle::new();
    let mut loader = DefaultResourceLoader::new(
        DefaultResourceLoaderOptions {
            cwd: cwd.display().to_string(),
            agent_dir: agent_dir.display().to_string(),
            extension_factories: extensions,
            ..DefaultResourceLoaderOptions::default()
        },
        settings_manager,
        lifecycle.clone(),
    );
    loader.reload(None).await;

    let result = create_agent_session::<InMemorySettingsStorage>(CreateAgentSessionOptions {
        lifecycle,
        cwd: Some(cwd.display().to_string()),
        agent_dir: Some(agent_dir.display().to_string()),
        model_runtime: Some(runtime),
        model: Some(model),
        thinking_level: None,
        scoped_models: None,
        no_tools: None,
        tools: None,
        exclude_tools: None,
        custom_tools: None,
        resource_loader: Some(pi_coding_agent::resource_loader::shared_resource_loader(
            loader,
        )),
        session_manager: Some(
            SessionManager::in_memory(Some(&cwd.display().to_string()), None, None)
                .expect("session"),
        ),
        settings_manager: None,
        session_start_event: None,
    })
    .await
    .expect("session creates");
    result.session
}

async fn capture_stream_options(
    settings: Settings,
    request: Option<SimpleStreamOptions>,
    extensions: Vec<InlineExtension>,
) -> Capture {
    let temp = TempDir::new().expect("tempdir");
    let cwd = temp.path().join("project");
    let agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&cwd).expect("cwd");
    std::fs::create_dir_all(&agent_dir).expect("agent dir");

    let model = capture_model();
    let registry = common::model_layer::create_in_memory_model_registry(
        common::model_layer::empty_auth_storage(),
    )
    .await;
    let runtime = registry.runtime().clone();
    let captured: Arc<Mutex<Option<SimpleStreamOptions>>> = Arc::new(Mutex::new(None));
    let captured_cell = Arc::clone(&captured);
    runtime
        .register_provider(
            "capture-provider",
            ProviderConfigInput {
                base_url: Some("https://capture.invalid/v1".to_owned()),
                api: Some(Api::from("openai-completions")),
                api_key: Some("test-api-key".to_owned()),
                headers: Some(std::collections::BTreeMap::from([(
                    "x-provider".to_owned(),
                    "provider".to_owned(),
                )])),
                stream_simple: Some(Arc::new(move |model, _context, options| {
                    *captured_cell.lock().unwrap_or_else(PoisonError::into_inner) =
                        options.cloned();
                    let stream = assistant_message_event_stream();
                    let sink = stream.clone();
                    let model = model.clone();
                    let on_payload =
                        options.and_then(|options| options.transport_options.on_payload.clone());
                    let on_response =
                        options.and_then(|options| options.transport_options.on_response.clone());
                    tokio::spawn(async move {
                        if let Some(on_payload) = on_payload {
                            let _ = on_payload.call(json!({"probe": true}), model.clone()).await;
                        }
                        if let Some(on_response) = on_response {
                            on_response
                                .call(
                                    ProviderResponse {
                                        status: 200,
                                        headers: std::collections::BTreeMap::new(),
                                    },
                                    model,
                                )
                                .await;
                        }
                        sink.push(AssistantMessageEvent::Done {
                            reason: StopReason::Stop,
                            message: done_message(&Api::from("openai-completions")),
                        });
                    });
                    stream
                })),
                models: Some(vec![common::sdk_fixture::provider_model(
                    "capture-model",
                    false,
                    vec![Modality::Text],
                )]),
                ..ProviderConfigInput::default()
            },
        )
        .expect("the provider registers");

    let session = build_session(
        &cwd,
        &agent_dir,
        runtime,
        model.clone(),
        &settings,
        extensions,
    )
    .await;

    let stream_fn = session.agent().stream_function().expect("stream fn");
    let stream = stream_fn(
        &model,
        &common::model_layer::empty_context(),
        request.as_ref(),
    );
    let result = stream.result().await;
    let options = captured
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    Capture {
        session,
        options,
        result,
    }
}

struct Capture {
    session: Arc<AgentSession<InMemorySettingsStorage>>,
    options: Option<SimpleStreamOptions>,
    result: AssistantMessage,
}

#[tokio::test]
async fn http_idle_timeout_leaves_request_deadline_unset_while_provider_retry_timeout_forwards() {
    let Capture {
        session, options, ..
    } = capture_stream_options(
        Settings::from_iter([("httpIdleTimeoutMs".to_owned(), json!(1234))]),
        None,
        Vec::new(),
    )
    .await;
    let idle_only_options = options.expect("captured");
    assert_eq!(idle_only_options.timeout_ms, None);
    assert_eq!(idle_only_options.websocket_idle_timeout_ms, Some(1234));
    session.dispose();
    drop(session);

    let Capture {
        session, options, ..
    } = capture_stream_options(
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(1234)),
            ("retry".to_owned(), json!({"provider": {"timeoutMs": 5678}})),
        ]),
        None,
        Vec::new(),
    )
    .await;
    let explicit_options = options.expect("captured");
    assert_eq!(explicit_options.timeout_ms, Some(5678));
    assert_eq!(explicit_options.websocket_idle_timeout_ms, Some(1234));
    session.dispose();
    drop(session);
}

#[tokio::test]
async fn request_timeout_overrides_the_setting() {
    let capture = capture_stream_options(
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(1234)),
            ("retry".to_owned(), json!({"provider": {"timeoutMs": 5678}})),
        ]),
        Some(SimpleStreamOptions {
            timeout_ms: Some(0),
            ..SimpleStreamOptions::default()
        }),
        Vec::new(),
    )
    .await;
    assert_eq!(capture.options.expect("captured").timeout_ms, Some(0));
    capture.session.dispose();
    drop(capture.session);
}

#[tokio::test]
async fn forwards_the_websocket_connect_timeout() {
    let capture = capture_stream_options(
        Settings::from_iter([("websocketConnectTimeoutMs".to_owned(), json!(1234))]),
        None,
        Vec::new(),
    )
    .await;
    assert_eq!(
        capture
            .options
            .expect("captured")
            .websocket_connect_timeout_ms,
        Some(1234)
    );
    capture.session.dispose();
    drop(capture.session);
}

#[tokio::test]
async fn forwards_provider_retry_settings() {
    let Capture {
        session, options, ..
    } = capture_stream_options(
        Settings::from_iter([(
            "retry".to_owned(),
            json!({"provider": {"maxRetries": 2, "maxRetryDelayMs": 3000}}),
        )]),
        None,
        Vec::new(),
    )
    .await;
    let options = options.expect("captured");
    assert_eq!(options.max_retries, Some(2));
    assert_eq!(options.max_retry_delay_ms, Some(3000));
    session.dispose();
    drop(session);
}

#[tokio::test]
async fn runs_before_provider_headers_on_assembled_headers() {
    let Capture {
        session, options, ..
    } = capture_stream_options(
        Settings::new(),
        Some(SimpleStreamOptions {
            headers: Some(std::collections::BTreeMap::from([(
                "x-explicit".to_owned(),
                Some("explicit".to_owned()),
            )])),
            ..SimpleStreamOptions::default()
        }),
        vec![header_hook()],
    )
    .await;
    let headers = options.expect("captured").headers.expect("headers");
    assert_eq!(
        headers.get("x-provider"),
        Some(&Some("provider".to_owned()))
    );
    assert_eq!(headers.get("x-model"), Some(&Some("model".to_owned())));
    assert_eq!(
        headers.get("x-explicit"),
        Some(&Some("explicit".to_owned()))
    );
    assert_eq!(
        headers.get("x-hook"),
        Some(&Some("provider:model:explicit".to_owned()))
    );
    session.dispose();
    drop(session);
}

#[test]
fn block_images_replaces_and_dedupes_placeholders() {
    let settings = Settings::from_iter([("images".to_owned(), json!({"blockImages": true}))]);
    let manager = SettingsManager::in_memory(&settings, SettingsManagerCreateOptions::default());
    let user = pi_ai::types::UserMessage {
        content: pi_ai::types::UserContent::Blocks(vec![
            pi_ai::types::UserBlock::Image(pi_ai::types::ImageContent {
                data: "aGk=".to_owned(),
                mime_type: "image/png".to_owned(),
            }),
            pi_ai::types::UserBlock::Image(pi_ai::types::ImageContent {
                data: "aGk=".to_owned(),
                mime_type: "image/png".to_owned(),
            }),
        ]),
        timestamp: 1,
    };
    let converted = pi_coding_agent::core::sdk::convert_to_llm_with_block_images(
        &[pi_agent_core::types::AgentMessage::Standard(
            pi_ai::types::Message::User(user),
        )],
        &manager,
    );
    let pi_ai::types::Message::User(user) = &converted[0] else {
        panic!("user message");
    };
    let pi_ai::types::UserContent::Blocks(blocks) = &user.content else {
        panic!("blocks");
    };
    assert_eq!(blocks.len(), 1, "consecutive placeholders dedupe");
    assert!(matches!(
        &blocks[0],
        pi_ai::types::UserBlock::Text(text) if text.text == "Image reading is disabled."
    ));
}

#[test]
fn block_images_off_keeps_images() {
    let manager =
        SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default());
    let user = pi_ai::types::UserMessage {
        content: pi_ai::types::UserContent::Blocks(vec![pi_ai::types::UserBlock::Image(
            pi_ai::types::ImageContent {
                data: "aGk=".to_owned(),
                mime_type: "image/png".to_owned(),
            },
        )]),
        timestamp: 1,
    };
    let converted = pi_coding_agent::core::sdk::convert_to_llm_with_block_images(
        &[pi_agent_core::types::AgentMessage::Standard(
            pi_ai::types::Message::User(user),
        )],
        &manager,
    );
    let pi_ai::types::Message::User(user) = &converted[0] else {
        panic!("user message");
    };
    assert!(matches!(
        &user.content,
        pi_ai::types::UserContent::Blocks(blocks)
            if matches!(&blocks[0], pi_ai::types::UserBlock::Image(_))
    ));
}

fn hooks_factory(log: Arc<Mutex<Vec<String>>>) -> InlineExtension {
    InlineExtension {
        name: None,
        hidden: false,
        factory: Arc::new(
            move |api: Arc<pi_coding_agent::extensions::api::ExtensionApi>| {
                let log = Arc::clone(&log);
                Box::pin(async move {
                    let payload_log = Arc::clone(&log);
                    api.on(
                        "before_provider_request",
                        Arc::new(move |event, _ctx| {
                            payload_log
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .push("payload".to_owned());
                            let ExtensionEvent::BeforeProviderRequest { payload } = event else {
                                return Box::pin(async { HandlerResult::None });
                            };
                            Box::pin(async move { HandlerResult::BeforeProviderRequest(payload) })
                        }),
                    )
                    .expect("payload handler");
                    let response_log = Arc::clone(&log);
                    api.on(
                        "after_provider_response",
                        Arc::new(move |_event, _ctx| {
                            response_log
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .push("response".to_owned());
                            Box::pin(async { HandlerResult::None })
                        }),
                    )
                    .expect("response handler");
                    let context_log = Arc::clone(&log);
                    api.on(
                        "context",
                        Arc::new(move |event, _ctx| {
                            context_log
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .push("context".to_owned());
                            let ExtensionEvent::Context { messages } = event else {
                                return Box::pin(async { HandlerResult::None });
                            };
                            Box::pin(async move {
                                HandlerResult::Context(
                                    pi_coding_agent::extensions::results::ContextResult {
                                        messages: Some(messages),
                                    },
                                )
                            })
                        }),
                    )
                    .expect("context handler");
                    Ok(())
                })
            },
        ),
    }
}

#[tokio::test]
async fn runs_the_payload_response_and_context_hooks() {
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let capture =
        capture_stream_options(Settings::new(), None, vec![hooks_factory(Arc::clone(&log))]).await;
    capture
        .session
        .prompt("hello".to_owned(), None)
        .await
        .expect("prompt");
    capture.session.wait_for_idle().await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !log
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .any(|entry| entry == "response")
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let entries = log.lock().unwrap_or_else(PoisonError::into_inner).clone();
    assert!(
        entries.iter().any(|entry| entry == "payload"),
        "{entries:?}"
    );
    assert!(
        entries.iter().any(|entry| entry == "response"),
        "{entries:?}"
    );
    assert!(
        entries.iter().any(|entry| entry == "context"),
        "{entries:?}"
    );
    capture.session.dispose();
}

#[tokio::test]
async fn invalid_timeout_settings_fail_the_stream() {
    let capture = capture_stream_options(
        Settings::from_iter([("httpIdleTimeoutMs".to_owned(), json!("bogus"))]),
        None,
        Vec::new(),
    )
    .await;
    assert_eq!(capture.result.stop_reason, StopReason::Error);
    assert!(
        capture
            .result
            .error_message
            .as_deref()
            .unwrap_or_default()
            .contains("Invalid httpIdleTimeoutMs")
    );
    capture.session.dispose();
    drop(capture);

    let capture = capture_stream_options(
        Settings::from_iter([("websocketConnectTimeoutMs".to_owned(), json!("bogus"))]),
        None,
        Vec::new(),
    )
    .await;
    assert_eq!(capture.result.stop_reason, StopReason::Error);
    assert!(
        capture
            .result
            .error_message
            .as_deref()
            .unwrap_or_default()
            .contains("Invalid websocketConnectTimeoutMs")
    );
    capture.session.dispose();
    drop(capture);
}

#[test]
fn block_images_filters_tool_result_images() {
    let settings = Settings::from_iter([("images".to_owned(), json!({"blockImages": true}))]);
    let manager = SettingsManager::in_memory(&settings, SettingsManagerCreateOptions::default());
    let message = pi_ai::types::ToolResultMessage {
        tool_call_id: "call".to_owned(),
        tool_name: "read".to_owned(),
        content: vec![
            pi_ai::types::ToolResultBlock::Image(pi_ai::types::ImageContent {
                data: "aGk=".to_owned(),
                mime_type: "image/png".to_owned(),
            }),
            pi_ai::types::ToolResultBlock::Image(pi_ai::types::ImageContent {
                data: "aGk=".to_owned(),
                mime_type: "image/png".to_owned(),
            }),
        ],
        details: None,
        usage: None,
        added_tool_names: None,
        is_error: false,
        timestamp: 1,
    };
    let converted = pi_coding_agent::core::sdk::convert_to_llm_with_block_images(
        &[pi_agent_core::types::AgentMessage::Standard(
            pi_ai::types::Message::ToolResult(message),
        )],
        &manager,
    );
    let pi_ai::types::Message::ToolResult(message) = &converted[0] else {
        panic!("tool result message");
    };
    assert_eq!(message.content.len(), 1, "consecutive placeholders dedupe");
    assert!(matches!(
        &message.content[0],
        pi_ai::types::ToolResultBlock::Text(text)
            if text.text == "Image reading is disabled."
    ));
}

#[tokio::test]
async fn request_websocket_and_retry_values_override_settings() {
    let Capture {
        session, options, ..
    } = capture_stream_options(
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(1234)),
            ("websocketConnectTimeoutMs".to_owned(), json!(1234)),
            (
                "retry".to_owned(),
                json!({"provider": {"maxRetries": 2, "maxRetryDelayMs": 3000}}),
            ),
        ]),
        Some(SimpleStreamOptions {
            websocket_connect_timeout_ms: Some(0),
            websocket_idle_timeout_ms: Some(0),
            max_retries: Some(5),
            max_retry_delay_ms: Some(10),
            ..SimpleStreamOptions::default()
        }),
        Vec::new(),
    )
    .await;
    let options = options.expect("captured");
    assert_eq!(options.websocket_connect_timeout_ms, Some(0));
    assert_eq!(options.websocket_idle_timeout_ms, Some(0));
    assert_eq!(options.max_retries, Some(5));
    assert_eq!(options.max_retry_delay_ms, Some(10));
    session.dispose();
    drop(session);
}

#[tokio::test]
async fn negative_retry_settings_fall_back_to_request_values() {
    let Capture {
        session, options, ..
    } = capture_stream_options(
        Settings::from_iter([(
            "retry".to_owned(),
            json!({"provider": {"maxRetries": -1, "maxRetryDelayMs": -1, "timeoutMs": -1}}),
        )]),
        None,
        Vec::new(),
    )
    .await;
    let options = options.expect("captured");
    assert_eq!(options.max_retries, None);
    session.dispose();
    drop(session);
}

#[test]
fn block_images_leaves_plain_text_content_alone() {
    let settings = Settings::from_iter([("images".to_owned(), json!({"blockImages": true}))]);
    let manager = SettingsManager::in_memory(&settings, SettingsManagerCreateOptions::default());
    let user = pi_ai::types::UserMessage {
        content: pi_ai::types::UserContent::Text("plain".to_owned()),
        timestamp: 1,
    };
    let converted = pi_coding_agent::core::sdk::convert_to_llm_with_block_images(
        &[pi_agent_core::types::AgentMessage::Standard(
            pi_ai::types::Message::User(user),
        )],
        &manager,
    );
    assert!(matches!(
        &converted[0],
        pi_ai::types::Message::User(user)
            if matches!(&user.content, pi_ai::types::UserContent::Text(text) if text == "plain")
    ));
}

static CODEX_SDK_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct CodexRuntimeGuard {
    previous_http: HttpDispatcherConfig,
}

impl CodexRuntimeGuard {
    fn install(transport: Arc<MockWebSocketTransport>, idle_timeout_ms: Option<u64>) -> Self {
        let previous_http = default_http_config();
        openai_codex_responses::close_openai_codex_websocket_sessions(None);
        openai_codex_responses::reset_openai_codex_websocket_debug_stats(None);
        openai_codex_responses::set_websocket_transport(Some(transport));
        configure_default_http_client(HttpDispatcherConfig {
            settings_proxy: None,
            idle_timeout_ms,
            proxy_env: Some(std::collections::BTreeMap::new()),
        })
        .expect("configure loopback default HTTP client");
        Self { previous_http }
    }
}

impl Drop for CodexRuntimeGuard {
    fn drop(&mut self) {
        openai_codex_responses::set_websocket_transport(None);
        openai_codex_responses::close_openai_codex_websocket_sessions(None);
        openai_codex_responses::reset_openai_codex_websocket_debug_stats(None);
        let _ = configure_default_http_client(self.previous_http.clone());
    }
}

fn fake_codex_oauth_token(account_id: &str) -> String {
    let claims =
        json!({ "https://api.openai.com/auth": { "chatgpt_account_id": account_id } }).to_string();
    let encoded = base64::engine::general_purpose::STANDARD.encode(claims.as_bytes());
    format!("hdr.{encoded}.sig")
}

fn codex_hello_events(text: &str) -> Vec<Value> {
    let chunks: Vec<String> = text.chars().map(|ch| ch.to_string()).collect();
    let mut events = vec![
        json!({
            "type": "response.output_item.added",
            "item": {
                "type": "message",
                "id": "msg_sdk",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        }),
        json!({
            "type": "response.content_part.added",
            "part": { "type": "output_text", "text": "" },
        }),
    ];
    for chunk in chunks {
        events.push(json!({
            "type": "response.output_text.delta",
            "delta": chunk,
        }));
    }
    events.push(json!({
        "type": "response.output_item.done",
        "item": {
            "type": "message",
            "id": "msg_sdk",
            "role": "assistant",
            "status": "completed",
            "content": [{ "type": "output_text", "text": text }],
        },
    }));
    events.push(json!({
        "type": "response.completed",
        "response": {
            "status": "completed",
            "incomplete_details": Value::Null,
            "usage": {
                "input_tokens": 5,
                "output_tokens": 3,
                "total_tokens": 8,
                "input_tokens_details": { "cached_tokens": 0 },
            },
        },
    }));
    events
}

async fn spawn_codex_sse_drip_server(
    text: &'static str,
    step_delay: std::time::Duration,
) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind codex SSE loopback");
    let addr = listener.local_addr().expect("codex SSE local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_for_task = Arc::clone(&hits);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            hits_for_task.fetch_add(1, Ordering::SeqCst);
            let events = codex_hello_events(text);
            tokio::spawn(async move {
                common::sse_loopback::consume_http_request(&mut socket).await;
                let head = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Transfer-Encoding: chunked\r\n",
                    "Connection: close\r\n\r\n",
                );
                if socket.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                for (index, event) in events.iter().enumerate() {
                    if index > 0 && !step_delay.is_zero() {
                        tokio::time::sleep(step_delay).await;
                    }
                    let frame = format!("data: {event}\n\n");
                    let chunk = format!("{:x}\r\n{frame}\r\n", frame.len());
                    if socket.write_all(chunk.as_bytes()).await.is_err() {
                        return;
                    }
                    if socket.flush().await.is_err() {
                        return;
                    }
                }
                let _ = socket.write_all(b"0\r\n\r\n").await;
                let _ = socket.shutdown().await;
            });
        }
    });
    (format!("http://{addr}/backend-api"), hits)
}

async fn create_codex_sdk_session(
    base_url: &str,
    settings: Settings,
) -> (Arc<AgentSession<InMemorySettingsStorage>>, Model, TempDir) {
    let temp = TempDir::new().expect("tempdir");
    let cwd = temp.path().join("project");
    let agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&cwd).expect("cwd");
    std::fs::create_dir_all(&agent_dir).expect("agent dir");

    let model = Model {
        id: "codex-sdk-model".to_owned(),
        name: "Codex SDK Model".to_owned(),
        api: Api::from("openai-codex-responses"),
        provider: ProviderId("openai-codex-sdk".to_owned()),
        base_url: base_url.to_owned(),
        reasoning: true,
        thinking_level_map: None,
        input: vec![Modality::Text],
        cost: common::model_layer::zero_cost(),
        context_window: 128_000,
        max_tokens: 4096,
        sampling_params: None,
        headers: None,
        compat: None,
    };

    let registry = common::model_layer::create_in_memory_model_registry(
        common::model_layer::empty_auth_storage(),
    )
    .await;
    let runtime = registry.runtime().clone();
    runtime
        .register_provider(
            "openai-codex-sdk",
            ProviderConfigInput {
                base_url: Some(base_url.to_owned()),
                api: Some(Api::from("openai-codex-responses")),
                api_key: Some(fake_codex_oauth_token("acc_sdk_test")),
                models: Some(vec![common::sdk_fixture::provider_model(
                    "codex-sdk-model",
                    true,
                    vec![Modality::Text],
                )]),
                ..ProviderConfigInput::default()
            },
        )
        .expect("register codex provider");

    let session = build_session(
        &cwd,
        &agent_dir,
        runtime,
        model.clone(),
        &settings,
        Vec::new(),
    )
    .await;
    (session, model, temp)
}

async fn accept_codex_ws_peer(transport: &MockWebSocketTransport) -> MockWebSocketPeer {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut peer = loop {
        if let Some(peer) = transport.next_peer() {
            break peer;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for Codex WebSocket connection"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    };
    let outbound = tokio::time::timeout(std::time::Duration::from_secs(2), peer.next_sent())
        .await
        .expect("timed out waiting for response.create")
        .expect("WebSocket sent a frame");
    let WebSocketOutbound::Message(WebSocketMessage::Text(payload)) = outbound else {
        panic!("expected response.create text frame, got {outbound:?}");
    };
    let parsed: Value = serde_json::from_str(&payload).expect("valid request JSON");
    assert_eq!(parsed.get("type"), Some(&json!("response.create")));
    peer
}

fn codex_user_context() -> Context {
    Context {
        system_prompt: None,
        messages: vec![pi_ai::types::Message::User(pi_ai::types::UserMessage {
            content: pi_ai::types::UserContent::Text("ping".to_owned()),
            timestamp: 1,
        })],
        tools: None,
    }
}

fn assistant_text(message: &AssistantMessage) -> String {
    message
        .content
        .iter()
        .filter_map(|block| match block {
            AssistantBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn sdk_codex_websocket_idle_before_first_event_falls_back_to_healthy_sse_drip() {
    let _lock = CODEX_SDK_LOCK.lock().await;
    let transport = Arc::new(MockWebSocketTransport::new());
    let _guard = CodexRuntimeGuard::install(Arc::clone(&transport), Some(250));
    let (base_url, sse_hits) =
        spawn_codex_sse_drip_server("Hello", std::time::Duration::from_millis(65)).await;
    let (session, model, _temp) = create_codex_sdk_session(
        &base_url,
        Settings::from_iter([("httpIdleTimeoutMs".to_owned(), json!(250))]),
    )
    .await;

    let stream_fn = session.agent().stream_function().expect("stream fn");
    let stream = stream_fn(
        &model,
        &codex_user_context(),
        Some(&SimpleStreamOptions {
            session_id: Some("sdk-codex-idle-fallback".to_owned()),
            ..SimpleStreamOptions::default()
        }),
    );

    let _silent_peer = accept_codex_ws_peer(&transport).await;
    let result = tokio::time::timeout(std::time::Duration::from_secs(4), stream.result())
        .await
        .expect(
            "Codex WebSocket through SDK must time out on httpIdleTimeoutMs and fall back to SSE",
        );

    assert_eq!(result.stop_reason, StopReason::Stop, "{result:?}");
    assert_eq!(assistant_text(&result), "Hello");
    assert_eq!(sse_hits.load(Ordering::SeqCst), 1);
    let stats =
        openai_codex_responses::get_openai_codex_websocket_debug_stats("sdk-codex-idle-fallback")
            .expect("recorded websocket debug stats");
    assert_eq!(stats.websocket_failures, 1);
    assert_eq!(stats.sse_fallbacks, 1);
    assert_eq!(
        stats.last_web_socket_error.as_deref(),
        Some("WebSocket idle timeout after 250ms")
    );
    session.dispose();
}

#[tokio::test]
async fn sdk_codex_websocket_idle_after_first_event_fails_without_sse_fallback() {
    let _lock = CODEX_SDK_LOCK.lock().await;
    let transport = Arc::new(MockWebSocketTransport::new());
    let _guard = CodexRuntimeGuard::install(Arc::clone(&transport), Some(200));
    let (base_url, sse_hits) =
        spawn_codex_sse_drip_server("Unused", std::time::Duration::ZERO).await;
    let (session, model, _temp) = create_codex_sdk_session(
        &base_url,
        Settings::from_iter([("httpIdleTimeoutMs".to_owned(), json!(200))]),
    )
    .await;

    let stream_fn = session.agent().stream_function().expect("stream fn");
    let stream = stream_fn(
        &model,
        &codex_user_context(),
        Some(&SimpleStreamOptions {
            session_id: Some("sdk-codex-idle-after-start".to_owned()),
            ..SimpleStreamOptions::default()
        }),
    );

    let silent_peer = accept_codex_ws_peer(&transport).await;
    silent_peer
        .send_text(
            json!({
                "type": "response.output_item.added",
                "item": {
                    "type": "message",
                    "id": "msg_mid",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            })
            .to_string(),
        )
        .expect("send initial event");
    let first = tokio::time::timeout(std::time::Duration::from_secs(2), stream.next())
        .await
        .expect("receive start event");
    assert!(matches!(first, Some(AssistantMessageEvent::Start { .. })));

    let result = tokio::time::timeout(std::time::Duration::from_secs(3), stream.result())
        .await
        .expect("Codex WebSocket through SDK must enforce httpIdleTimeoutMs after first event");
    drop(silent_peer);

    assert_eq!(result.stop_reason, StopReason::Error);
    assert_eq!(
        result.error_message.as_deref(),
        Some("WebSocket idle timeout after 200ms")
    );
    assert_eq!(sse_hits.load(Ordering::SeqCst), 0);
    session.dispose();
}

#[tokio::test]
async fn sdk_codex_websocket_disabled_http_idle_timeout_waits_past_pause_and_completes() {
    let _lock = CODEX_SDK_LOCK.lock().await;
    let transport = Arc::new(MockWebSocketTransport::new());
    let _guard = CodexRuntimeGuard::install(Arc::clone(&transport), None);
    let (base_url, sse_hits) =
        spawn_codex_sse_drip_server("Unused", std::time::Duration::ZERO).await;
    let (session, model, _temp) = create_codex_sdk_session(
        &base_url,
        Settings::from_iter([("httpIdleTimeoutMs".to_owned(), json!(0))]),
    )
    .await;

    let stream_fn = session.agent().stream_function().expect("stream fn");
    let stream = stream_fn(
        &model,
        &codex_user_context(),
        Some(&SimpleStreamOptions {
            session_id: Some("sdk-codex-idle-disabled".to_owned()),
            ..SimpleStreamOptions::default()
        }),
    );

    let peer = accept_codex_ws_peer(&transport).await;
    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    for event in codex_hello_events("ok") {
        peer.send_text(event.to_string()).expect("send event");
    }
    let result = tokio::time::timeout(std::time::Duration::from_secs(3), stream.result())
        .await
        .expect("disabled idle timeout completes once peer resumes");

    assert_eq!(result.stop_reason, StopReason::Stop, "{result:?}");
    assert_eq!(assistant_text(&result), "ok");
    assert_eq!(sse_hits.load(Ordering::SeqCst), 0);
    session.dispose();
}

#[tokio::test]
async fn sdk_codex_sse_explicit_retry_timeout_enforces_deadline_with_long_http_idle_timeout() {
    let _lock = CODEX_SDK_LOCK.lock().await;
    let transport = Arc::new(MockWebSocketTransport::new());
    let _guard = CodexRuntimeGuard::install(Arc::clone(&transport), Some(5_000));
    let (base_url, sse_hits) =
        spawn_codex_sse_drip_server("Hello", std::time::Duration::from_millis(75)).await;
    let (session, model, _temp) = create_codex_sdk_session(
        &base_url,
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(5_000)),
            (
                "retry".to_owned(),
                json!({ "provider": { "timeoutMs": 180, "maxRetries": 0 } }),
            ),
        ]),
    )
    .await;

    let stream_fn = session.agent().stream_function().expect("stream fn");
    let stream = stream_fn(
        &model,
        &codex_user_context(),
        Some(&SimpleStreamOptions {
            transport: Some(Transport::Sse),
            ..SimpleStreamOptions::default()
        }),
    );

    let result = tokio::time::timeout(std::time::Duration::from_secs(3), stream.result())
        .await
        .expect("explicit retry.provider.timeoutMs deadline must finish promptly");
    assert_eq!(result.stop_reason, StopReason::Error);
    assert_eq!(sse_hits.load(Ordering::SeqCst), 1);
    session.dispose();
}

struct RestoreHttpDispatcherGuard {
    previous: HttpDispatcherConfig,
}

impl RestoreHttpDispatcherGuard {
    fn install(idle_timeout_ms: Option<u64>) -> Self {
        let previous = default_http_config();
        configure_default_http_client(HttpDispatcherConfig {
            settings_proxy: None,
            idle_timeout_ms,
            proxy_env: Some(std::collections::BTreeMap::new()),
        })
        .expect("configure loopback default HTTP client");
        Self { previous }
    }
}

impl Drop for RestoreHttpDispatcherGuard {
    fn drop(&mut self) {
        let _ = configure_default_http_client(self.previous.clone());
    }
}

async fn create_openai_sdk_session(
    base_url: &str,
    settings: Settings,
) -> (Arc<AgentSession<InMemorySettingsStorage>>, Model, TempDir) {
    let temp = TempDir::new().expect("tempdir");
    let cwd = temp.path().join("project");
    let agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&cwd).expect("cwd");
    std::fs::create_dir_all(&agent_dir).expect("agent dir");

    let registry = common::model_layer::create_in_memory_model_registry(
        common::model_layer::empty_auth_storage(),
    )
    .await;
    let runtime = registry.runtime().clone();
    let model = common::sse_loopback::register_loopback_openai_model(
        &runtime,
        "openai-sdk-loopback",
        base_url,
    );
    let session = build_session(
        &cwd,
        &agent_dir,
        runtime,
        model.clone(),
        &settings,
        Vec::new(),
    )
    .await;
    (session, model, temp)
}

#[tokio::test]
async fn sdk_standalone_http_sse_drip_succeeds_and_mid_stream_stall_times_out_without_dispatcher_setup()
 {
    let _lock = CODEX_SDK_LOCK.lock().await;
    assert_eq!(
        default_http_config().idle_timeout_ms,
        None,
        "standalone SDK test must run without preconfigured process-default HTTP idle timeout"
    );

    let (drip_url, drip_hits) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::Drip {
            step_delay: std::time::Duration::from_millis(70),
        },
    )
    .await;
    let (stall_url, stall_hits) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::StallThenResume {
            pause: std::time::Duration::from_millis(1_200),
        },
    )
    .await;
    let settings = Settings::from_iter([
        ("httpIdleTimeoutMs".to_owned(), json!(220)),
        (
            "retry".to_owned(),
            json!({ "enabled": false, "provider": { "maxRetries": 0 } }),
        ),
    ]);

    let (drip_session, drip_model, _drip_temp) =
        create_openai_sdk_session(&drip_url, settings.clone()).await;
    let drip_stream = drip_session.agent().stream_function().expect("stream fn")(
        &drip_model,
        &codex_user_context(),
        None,
    );
    let drip_result = tokio::time::timeout(std::time::Duration::from_secs(4), drip_stream.result())
        .await
        .expect("healthy SSE drip longer than httpIdleTimeoutMs settles");
    assert_eq!(drip_result.stop_reason, StopReason::Stop, "{drip_result:?}");
    assert_eq!(assistant_text(&drip_result), "abcdefghij");
    assert_eq!(drip_hits.load(Ordering::SeqCst), 1);
    drip_session.dispose();

    let (stall_session, stall_model, _stall_temp) =
        create_openai_sdk_session(&stall_url, settings).await;
    let stall_stream = stall_session.agent().stream_function().expect("stream fn")(
        &stall_model,
        &codex_user_context(),
        None,
    );
    let stall_result =
        tokio::time::timeout(std::time::Duration::from_secs(4), stall_stream.result())
            .await
            .expect("stalled SSE stream settles within watchdog");
    assert_eq!(stall_hits.load(Ordering::SeqCst), 1);
    assert_eq!(
        stall_result.stop_reason,
        StopReason::Error,
        "standalone SDK SSE stall must time out on httpIdleTimeoutMs without caller dispatcher setup; got text={:?} result={stall_result:?}",
        assistant_text(&stall_result)
    );
    stall_session.dispose();
}

#[tokio::test]
async fn sdk_two_live_sessions_enforce_distinct_http_idle_timeouts_without_cross_contamination() {
    let _lock = CODEX_SDK_LOCK.lock().await;
    assert_eq!(
        default_http_config().idle_timeout_ms,
        None,
        "multi-session isolation test must start with unconfigured ambient idle timeout"
    );

    let (stall_url, hits) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::StallThenResume {
            pause: std::time::Duration::from_millis(1_000),
        },
    )
    .await;

    let (short_session, short_model, _short_temp) = create_openai_sdk_session(
        &stall_url,
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(200)),
            (
                "retry".to_owned(),
                json!({ "enabled": false, "provider": { "maxRetries": 0 } }),
            ),
        ]),
    )
    .await;
    let (disabled_session, disabled_model, _disabled_temp) = create_openai_sdk_session(
        &stall_url,
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(0)),
            (
                "retry".to_owned(),
                json!({ "enabled": false, "provider": { "maxRetries": 0 } }),
            ),
        ]),
    )
    .await;

    let short_fn = short_session.agent().stream_function().expect("short fn");
    let disabled_fn = disabled_session
        .agent()
        .stream_function()
        .expect("disabled fn");

    let first_short_stream = short_fn(&short_model, &codex_user_context(), None);
    let first_disabled_stream = disabled_fn(&disabled_model, &codex_user_context(), None);
    let (first_short, first_disabled) = tokio::join!(
        tokio::time::timeout(
            std::time::Duration::from_secs(4),
            first_short_stream.result(),
        ),
        tokio::time::timeout(
            std::time::Duration::from_secs(4),
            first_disabled_stream.result(),
        ),
    );
    let first_short = first_short.expect("first short settles");
    let first_disabled = first_disabled.expect("first disabled settles");
    assert_eq!(
        first_short.stop_reason,
        StopReason::Error,
        "session with httpIdleTimeoutMs=200 must time out while sibling session has 0; got {first_short:?}"
    );
    assert_eq!(
        first_disabled.stop_reason,
        StopReason::Stop,
        "session with httpIdleTimeoutMs=0 must complete past pause; got {first_disabled:?}"
    );
    assert_eq!(assistant_text(&first_disabled), "partial-resumed");

    let second_short = tokio::time::timeout(
        std::time::Duration::from_secs(4),
        short_fn(&short_model, &codex_user_context(), None).result(),
    )
    .await
    .expect("second short settles");
    let second_disabled = tokio::time::timeout(
        std::time::Duration::from_secs(4),
        disabled_fn(&disabled_model, &codex_user_context(), None).result(),
    )
    .await
    .expect("second disabled settles");
    assert_eq!(
        second_short.stop_reason,
        StopReason::Error,
        "sibling disabled session must not clear short session's next-request idle timeout; got {second_short:?}"
    );
    assert_eq!(
        second_disabled.stop_reason,
        StopReason::Stop,
        "sibling short session must not impose idle timeout on disabled session; got {second_disabled:?}"
    );
    assert_eq!(assistant_text(&second_disabled), "partial-resumed");
    assert_eq!(hits.load(Ordering::SeqCst), 4);
    assert_eq!(
        default_http_config().idle_timeout_ms,
        None,
        "session requests must not mutate process-default HTTP dispatcher config"
    );
    short_session.dispose();
    disabled_session.dispose();
}

#[tokio::test]
async fn sdk_explicit_zero_http_idle_timeout_overrides_positive_ambient_dispatcher_while_explicit_deadline_stays_separate()
 {
    let _lock = CODEX_SDK_LOCK.lock().await;
    let _guard = RestoreHttpDispatcherGuard::install(Some(150));

    let (stall_url, _) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::StallThenResume {
            pause: std::time::Duration::from_millis(600),
        },
    )
    .await;
    let (drip_url, _) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::Drip {
            step_delay: std::time::Duration::from_millis(70),
        },
    )
    .await;

    let (disabled_session, disabled_model, _disabled_temp) = create_openai_sdk_session(
        &stall_url,
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(0)),
            (
                "retry".to_owned(),
                json!({ "enabled": false, "provider": { "maxRetries": 0 } }),
            ),
        ]),
    )
    .await;
    let disabled_result = tokio::time::timeout(
        std::time::Duration::from_secs(4),
        disabled_session
            .agent()
            .stream_function()
            .expect("disabled fn")(&disabled_model, &codex_user_context(), None)
        .result(),
    )
    .await
    .expect("explicit zero session settles");
    assert_eq!(
        disabled_result.stop_reason,
        StopReason::Stop,
        "session with httpIdleTimeoutMs=0 must disable read-idle even when ambient dispatcher has 150ms; got {disabled_result:?}"
    );
    assert_eq!(assistant_text(&disabled_result), "partial-resumed");
    disabled_session.dispose();

    let (deadline_session, deadline_model, _deadline_temp) = create_openai_sdk_session(
        &drip_url,
        Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(5_000)),
            (
                "retry".to_owned(),
                json!({ "enabled": false, "provider": { "timeoutMs": 220, "maxRetries": 0 } }),
            ),
        ]),
    )
    .await;
    let deadline_result = tokio::time::timeout(
        std::time::Duration::from_secs(4),
        deadline_session
            .agent()
            .stream_function()
            .expect("deadline fn")(&deadline_model, &codex_user_context(), None)
        .result(),
    )
    .await
    .expect("explicit total deadline settles");
    assert_eq!(
        deadline_result.stop_reason,
        StopReason::Error,
        "explicit retry.provider.timeoutMs total deadline must remain enforced separately from httpIdleTimeoutMs; got {deadline_result:?}"
    );
    deadline_session.dispose();
}

#[tokio::test]
async fn sdk_read_idle_timeout_captures_positive_zero_caller_overrides_and_keeps_http_client_slot_clean()
 {
    use pi_ai::http::{HttpReadIdleTimeout, MockHttpClient};
    use pi_ai::types::TransportOptions;

    async fn capture_case(
        setting_ms: i64,
        request: Option<SimpleStreamOptions>,
    ) -> SimpleStreamOptions {
        let Capture {
            session, options, ..
        } = capture_stream_options(
            Settings::from_iter([("httpIdleTimeoutMs".to_owned(), json!(setting_ms))]),
            request,
            Vec::new(),
        )
        .await;
        let opts = options.expect("captured options");
        session.dispose();
        drop(session);
        opts
    }

    let positive = capture_case(1234, None).await;
    assert_eq!(
        positive.transport_options.read_idle_timeout,
        HttpReadIdleTimeout::from_ms(1234)
    );
    assert!(positive.transport_options.http_client.is_none());
    assert_eq!(positive.timeout_ms, None);
    assert_eq!(positive.websocket_idle_timeout_ms, Some(1234));

    let disabled = capture_case(0, None).await;
    assert_eq!(
        disabled.transport_options.read_idle_timeout,
        HttpReadIdleTimeout::Disabled
    );
    assert!(disabled.transport_options.http_client.is_none());
    assert_eq!(disabled.timeout_ms, None);
    assert_eq!(disabled.websocket_idle_timeout_ms, Some(0));

    for (setting_ms, caller_policy) in [
        (1234, HttpReadIdleTimeout::Disabled),
        (0, HttpReadIdleTimeout::from_ms(9_999)),
    ] {
        let captured = capture_case(
            setting_ms,
            Some(SimpleStreamOptions {
                transport_options: TransportOptions {
                    read_idle_timeout: caller_policy,
                    ..TransportOptions::default()
                },
                ..SimpleStreamOptions::default()
            }),
        )
        .await;
        assert_eq!(captured.transport_options.read_idle_timeout, caller_policy);
    }

    let injected = capture_case(
        1234,
        Some(SimpleStreamOptions {
            transport_options: TransportOptions {
                http_client: Some(Arc::new(MockHttpClient::new())),
                ..TransportOptions::default()
            },
            ..SimpleStreamOptions::default()
        }),
    )
    .await;
    assert!(injected.transport_options.http_client.is_some());
    assert_eq!(
        injected.transport_options.read_idle_timeout,
        HttpReadIdleTimeout::from_ms(1234)
    );
}

async fn create_anthropic_sdk_session(
    settings: Settings,
) -> (Arc<AgentSession<InMemorySettingsStorage>>, Model, TempDir) {
    let temp = TempDir::new().expect("tempdir");
    let cwd = temp.path().join("project");
    let agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&cwd).expect("cwd");
    std::fs::create_dir_all(&agent_dir).expect("agent dir");

    let mut model = capture_model();
    "claude-sdk-auth-check".clone_into(&mut model.id);
    "Claude SDK Auth Check".clone_into(&mut model.name);
    model.api = Api::from("anthropic-messages");
    model.provider = ProviderId("anthropic".to_owned());
    "http://127.0.0.1:9".clone_into(&mut model.base_url);
    model.headers = None;

    let registry = common::model_layer::create_in_memory_model_registry(
        common::model_layer::empty_auth_storage(),
    )
    .await;
    let session = build_session(
        &cwd,
        &agent_dir,
        registry.runtime().clone(),
        model.clone(),
        &settings,
        Vec::new(),
    )
    .await;
    (session, model, temp)
}

#[tokio::test]
async fn sdk_anthropic_stream_keeps_missing_auth_guard_and_injected_client_auth_bypass() {
    use pi_ai::http::{HttpReadIdleTimeout, MockHttpClient, sse_response};
    use pi_ai::types::TransportOptions;

    let (session, model, _temp) = create_anthropic_sdk_session(Settings::from_iter([
        ("httpIdleTimeoutMs".to_owned(), json!(350)),
        (
            "retry".to_owned(),
            json!({ "enabled": false, "provider": { "maxRetries": 0 } }),
        ),
    ]))
    .await;
    let stream_fn = session.agent().stream_function().expect("stream fn");
    let auth_env = Some(std::collections::BTreeMap::from([(
        "ANTHROPIC_AUTH_TOKEN".to_owned(),
        "sdk-token".to_owned(),
    )]));

    // 1. Default client (http_client=None) with SDK-scoped read_idle_timeout still rejects missing auth.
    let no_auth_result = stream_fn(
        &model,
        &codex_user_context(),
        Some(&SimpleStreamOptions {
            env: auth_env.clone(),
            headers: Some(std::collections::BTreeMap::from([(
                "Authorization".to_owned(),
                None,
            )])),
            ..SimpleStreamOptions::default()
        }),
    )
    .result()
    .await;
    assert_eq!(no_auth_result.stop_reason, StopReason::Error);
    assert_eq!(
        no_auth_result.error_message.as_deref(),
        Some("No API key for provider: anthropic")
    );

    // 2. Caller-injected custom client through SDK stream_simple receives auth headers and SDK policy.
    let mock = MockHttpClient::new();
    let mount_done = |mock: &MockHttpClient| {
        mock.on(|request| request.url.contains("/v1/messages"))
            .respond(sse_response(
                200,
                &[
                    (
                        "message_start",
                        r#"{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-sdk-auth-check","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}"#,
                    ),
                    (
                        "message_delta",
                        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}"#,
                    ),
                    ("message_stop", r#"{"type":"message_stop"}"#),
                ],
            ));
    };
    mount_done(&mock);
    let injected_result = stream_fn(
        &model,
        &codex_user_context(),
        Some(&SimpleStreamOptions {
            env: auth_env,
            transport_options: TransportOptions {
                http_client: Some(Arc::new(mock.clone())),
                ..TransportOptions::default()
            },
            ..SimpleStreamOptions::default()
        }),
    )
    .result()
    .await;
    assert_eq!(
        injected_result.stop_reason,
        StopReason::Stop,
        "{injected_result:?}"
    );
    let recorded = mock.recorded();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0].read_idle_timeout,
        HttpReadIdleTimeout::from_ms(350)
    );
    assert!(recorded[0].headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("authorization") && value == "Bearer sdk-token"
    }));
    session.dispose();
}
