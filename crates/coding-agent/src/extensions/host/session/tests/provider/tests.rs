//! Provider stream proxies.

use std::sync::Arc;

use pi_ai::types::{AssistantMessageEvent, StopReason};

use super::*;
use crate::extensions::runtime::ContextActions;

use support::{assistant_message, demo_provider};

async fn provider_session() -> (
    HostSession<DuplexStream>,
    Link<DuplexStream>,
    Arc<Mutex<Vec<ExtensionError>>>,
) {
    ready_session_with(vec![demo_provider()], ContextActions::default(), None).await
}

#[tokio::test]
async fn provider_streams_relay_events() {
    let (mut session, mut child, _errors) = provider_session().await;
    let (stream, model, call) = support::start_provider(&mut session, &mut child).await;
    let message = assistant_message(&model);
    child
        .write_frame(&Frame::StreamEvent {
            call,
            event: serde_json::to_value(AssistantMessageEvent::Done {
                reason: StopReason::Stop,
                message: message.clone(),
            })
            .expect("event"),
        })
        .await
        .expect("stream event");
    child
        .write_frame(&Frame::StreamEnd { call })
        .await
        .expect("stream end");
    assert!(matches!(
        stream.next().await,
        Some(AssistantMessageEvent::Done { .. })
    ));
    assert_eq!(stream.result().await, message);
    assert_eq!(stream.next().await, None);
}

#[tokio::test]
async fn provider_failures_end_the_stream_with_an_error() {
    let (mut session, mut child, _errors) = provider_session().await;
    let (stream, _model, call) = support::start_provider(&mut session, &mut child).await;
    child
        .write_frame(&Frame::CallError {
            call,
            code: "provider_failed".to_string(),
            message: "down".to_string(),
            stack: None,
        })
        .await
        .expect("failure");
    assert!(matches!(
        stream.next().await,
        Some(AssistantMessageEvent::Error { .. })
    ));
    assert_eq!(
        stream.result().await.error_message.as_deref(),
        Some("provider_failed: down")
    );
}

#[tokio::test]
async fn malformed_stream_event_fails_closed_with_protocol_cause() {
    let (mut session, mut child, errors) = provider_session().await;
    let registration = session
        .take_provider_registrations()
        .pop()
        .expect("one provider");
    let stream_simple = Arc::clone(
        registration
            .config
            .stream_simple
            .as_ref()
            .expect("the proxy is bound"),
    );
    let model = support::demo_model();
    let stream = stream_simple(&model, &pi_ai::types::Context::default(), None);
    let Some(Frame::CallProvider { call, .. }) = child.read_frame().await.expect("call") else {
        panic!("the host sends a call provider");
    };
    child
        .write_frame(&Frame::StreamEvent {
            call,
            event: serde_json::json!(5),
        })
        .await
        .expect("malformed stream event");
    assert!(matches!(
        stream.next().await,
        Some(AssistantMessageEvent::Error { .. })
    ));
    let message = stream
        .result()
        .await
        .error_message
        .expect("malformed stream event fails the stream");
    assert!(
        message.contains("provider stream event is malformed"),
        "{message}"
    );
    assert!(session.is_dead());
    assert_eq!(errors.lock().expect("errors").len(), 1);

    let after = stream_simple(&model, &pi_ai::types::Context::default(), None);
    let after_message = after
        .result()
        .await
        .error_message
        .expect("poisoned session fails subsequent streams without writing");
    assert!(
        after_message.contains("provider stream event is malformed"),
        "{after_message}"
    );
    drop(child);
    drop(session);
}

async fn dispatch_wire_provider_options(
    session: &mut HostSession<DuplexStream>,
    child: &mut Link<DuplexStream>,
    cases: &[(
        pi_ai::http::HttpReadIdleTimeout,
        Option<u64>,
        Option<u64>,
        serde_json::Value,
    )],
) {
    let registration = session
        .take_provider_registrations()
        .pop()
        .expect("one provider");
    let stream_simple = Arc::clone(
        registration
            .config
            .stream_simple
            .as_ref()
            .expect("the proxy is bound"),
    );
    let model = support::demo_model();
    for &(policy, timeout_ms, ws_idle_ms, ref expected_wire) in cases {
        let mut options = pi_ai::types::SimpleStreamOptions {
            timeout_ms,
            websocket_connect_timeout_ms: Some(1_500),
            websocket_idle_timeout_ms: ws_idle_ms,
            ..pi_ai::types::SimpleStreamOptions::default()
        };
        options.transport_options.read_idle_timeout = policy;
        let stream = stream_simple(&model, &pi_ai::types::Context::default(), Some(&options));
        let Some(Frame::CallProvider { call, request, .. }) =
            child.read_frame().await.expect("call")
        else {
            panic!("the host sends a call provider");
        };
        assert_eq!(&request["options"]["httpIdleTimeoutMs"], expected_wire);
        assert_eq!(
            request["options"]["timeoutMs"],
            serde_json::json!(timeout_ms)
        );
        assert_eq!(
            request["options"]["websocketConnectTimeoutMs"],
            serde_json::json!(1_500)
        );
        assert_eq!(
            request["options"]["websocketIdleTimeoutMs"],
            serde_json::json!(ws_idle_ms)
        );
        child
            .write_frame(&Frame::StreamEvent {
                call,
                event: serde_json::to_value(AssistantMessageEvent::Done {
                    reason: StopReason::Stop,
                    message: assistant_message(&model),
                })
                .expect("event"),
            })
            .await
            .expect("stream event");
        child
            .write_frame(&Frame::StreamEnd { call })
            .await
            .expect("stream end");
        let _ = stream.result().await;
    }
}

#[tokio::test]
async fn provider_streams_forward_distinct_timeout_options_on_the_wire() {
    use pi_ai::http::HttpReadIdleTimeout;

    let (mut session, mut child, _errors) = provider_session().await;
    dispatch_wire_provider_options(
        &mut session,
        &mut child,
        &[
            (
                HttpReadIdleTimeout::Inherit,
                Some(9_000),
                Some(4_500),
                serde_json::Value::Null,
            ),
            (
                HttpReadIdleTimeout::from_ms(2_250),
                None,
                Some(4_500),
                serde_json::json!(2_250),
            ),
            (
                HttpReadIdleTimeout::Disabled,
                Some(9_000),
                Some(4_500),
                serde_json::json!(0),
            ),
            (
                HttpReadIdleTimeout::Inherit,
                Some(3_000),
                None,
                serde_json::Value::Null,
            ),
        ],
    )
    .await;
}
