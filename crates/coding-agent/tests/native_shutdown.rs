//! CI-only controller shutdown regressions over real v1 child processes.

#![cfg(unix)]
#![expect(
    clippy::expect_used,
    reason = "fixture construction and behavioral assertions must fail the regression"
)]

mod common;

use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use pi_coding_agent::core::agent_session_runtime::AgentSessionRuntime;
use pi_coding_agent::core::runtime_terminal::RuntimeLifecycle;
use pi_coding_agent::extensions::api::InlineExtension;
use pi_coding_agent::extensions::events::ExtensionEvent;
use pi_coding_agent::extensions::host::spawn::NativeExtensionBackend;
use pi_coding_agent::extensions::reasons::SessionShutdownReason;
use pi_coding_agent::extensions::results::HandlerResult;
use pi_coding_agent::extensions::runner::NewSessionOptions;
use pi_coding_agent::modes::session_commands::{RuntimeSessionState, SessionCommandHandle};
use pi_coding_agent::settings_manager::InMemorySettingsStorage;
use serde_json::{Value, json};
use tokio::sync::Notify;

use common::sdk_fixture::Fixture;
use common::sdk_fixture::native_peer::{
    NativeRuntimeConfig, assert_cleanup_report, assert_spawned_pids_reaped, create_native_runtime,
    read_records, seal_peer_package, write_peer_script,
};

struct Peer {
    root: PathBuf,
    state: PathBuf,
}

impl Peer {
    fn new(fixture: &Fixture, name: &str, hold_switch: bool, hold_quit: bool) -> Self {
        let root = PathBuf::from(&fixture.cwd).join(name);
        let state = PathBuf::from(&fixture.cwd).join(format!("{name}-control"));
        std::fs::create_dir_all(&root).expect("peer directory");
        std::fs::create_dir_all(&state).expect("control directory");
        let _entry = write_peer_script(&root, include_str!("common/native_shutdown_child.py"));
        seal_peer_package(
            &root,
            "crate:shutdown-peer",
            1,
            &json!({
                "hold_switch": hold_switch,
                "hold_quit": hold_quit,
                "state": state,
            }),
        );
        Self { root, state }
    }

    fn records(&self) -> Vec<Value> {
        read_records(&self.state)
    }

    async fn pending(&self, channel: &str) {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if self
                    .records()
                    .iter()
                    .any(|value| value["kind"] == "pending" && value["channel"] == channel)
                {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("actual child entered callback");
    }

    fn assert_quit(&self, expected: usize) {
        let records = self.records();
        assert_eq!(
            records
                .iter()
                .filter(|value| value["kind"] == "callback"
                    && value["channel"] == "session_shutdown"
                    && value["reason"] == "quit")
                .count(),
            expected,
            "{records:?}"
        );
    }

    fn assert_reaped(&self, expected: usize) {
        assert_spawned_pids_reaped(&self.records(), expected);
    }
}

fn quit_observer(count: Arc<AtomicUsize>) -> InlineExtension {
    InlineExtension {
        name: Some("inline-quit-observer".to_owned()),
        hidden: false,
        factory: Arc::new(move |api| {
            let count = count.clone();
            Box::pin(async move {
                api.on(
                    "session_shutdown",
                    Arc::new(move |event, _| {
                        let count = count.clone();
                        Box::pin(async move {
                            if matches!(
                                event,
                                ExtensionEvent::SessionShutdown {
                                    reason: SessionShutdownReason::Quit,
                                    ..
                                }
                            ) {
                                count.fetch_add(1, Ordering::SeqCst);
                            }
                            HandlerResult::None
                        })
                    }),
                )?;
                Ok(())
            })
        }),
    }
}

async fn runtime(
    fixture: &Fixture,
    peers: &[&Peer],
    quits: Arc<AtomicUsize>,
    lifecycle: RuntimeLifecycle,
) -> AgentSessionRuntime<InMemorySettingsStorage> {
    let paths: Vec<_> = peers
        .iter()
        .map(|peer| peer.root.join("peer").display().to_string())
        .collect();
    create_native_runtime(
        fixture,
        lifecycle,
        NativeRuntimeConfig {
            extension_paths: paths,
            native_backend: NativeExtensionBackend::default(),
            no_extensions: true,
            inline_extensions: Arc::new(move || vec![quit_observer(quits.clone())]),
            on_session: Arc::new(|result| {
                assert!(result.extensions_result.errors.is_empty());
            }),
        },
    )
    .await
}

struct TwoPeerSetup {
    _fixture: Fixture,
    a: Peer,
    b: Peer,
    lifecycle: RuntimeLifecycle,
    quits: Arc<AtomicUsize>,
}

async fn setup_two_peers(
    hold_a_switch: bool,
) -> (TwoPeerSetup, AgentSessionRuntime<InMemorySettingsStorage>) {
    let fixture = Fixture::new();
    let a = Peer::new(&fixture, "a", hold_a_switch, false);
    let b = Peer::new(&fixture, "b", false, false);
    let lifecycle = RuntimeLifecycle::new();
    let quits = Arc::new(AtomicUsize::new(0));
    let runtime = runtime(&fixture, &[&a, &b], quits.clone(), lifecycle.clone()).await;
    (
        TwoPeerSetup {
            _fixture: fixture,
            a,
            b,
            lifecycle,
            quits,
        },
        runtime,
    )
}

async fn terminate_and_assert_closed(
    handle: &SessionCommandHandle<InMemorySettingsStorage>,
    message: &str,
) {
    tokio::time::timeout(Duration::from_secs(10), handle.terminate())
        .await
        .expect(message);
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
}

#[tokio::test]
async fn cancelled_inline_rebind_preserves_both_healthy_native_quit_callbacks() {
    let (setup, runtime) = setup_two_peers(false).await;
    let entered = Arc::new(Notify::new());
    let barrier = entered.clone();
    let handle = SessionCommandHandle::spawn(
        runtime,
        Arc::new(move |_, _, _| {
            let barrier = barrier.clone();
            Box::pin(async move {
                barrier.notify_one();
                std::future::pending().await
            })
        }),
    )
    .expect("owner");
    let requester = handle.clone();
    let request =
        tokio::spawn(async move { requester.new_session(NewSessionOptions::default()).await });
    tokio::time::timeout(Duration::from_secs(10), entered.notified())
        .await
        .expect("inline rebind entered");
    terminate_and_assert_closed(&handle, "termination completes").await;
    drop(handle);
    assert!(request.await.expect("request task").is_err());
    setup.a.assert_quit(1);
    setup.b.assert_quit(1);
    assert_eq!(setup.quits.load(Ordering::SeqCst), 1);
    setup.a.assert_reaped(2);
    setup.b.assert_reaped(2);
    assert_cleanup_report(&setup.lifecycle, 4);
}

#[tokio::test]
async fn interrupted_native_call_preserves_other_child_and_inline_quit_callbacks() {
    let (setup, runtime) = setup_two_peers(true).await;
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    let requester = handle.clone();
    let request =
        tokio::spawn(async move { requester.new_session(NewSessionOptions::default()).await });
    setup.a.pending("session_before_switch").await;
    terminate_and_assert_closed(
        &handle,
        "stubborn interrupted child cannot hang termination",
    )
    .await;
    drop(handle);
    assert!(request.await.expect("request task").is_err());
    setup.a.assert_quit(0);
    setup.b.assert_quit(1);
    assert_eq!(setup.quits.load(Ordering::SeqCst), 1);
    setup.a.assert_reaped(1);
    setup.b.assert_reaped(1);
    assert_cleanup_report(&setup.lifecycle, 2);
}

#[tokio::test]
async fn terminate_cancels_pending_native_quit_but_retains_rebind_error() {
    let fixture = Fixture::new();
    let peer = Peer::new(&fixture, "pending-quit", false, true);
    let lifecycle = RuntimeLifecycle::new();
    let runtime = runtime(
        &fixture,
        &[&peer],
        Arc::new(AtomicUsize::new(0)),
        lifecycle.clone(),
    )
    .await;
    let handle = SessionCommandHandle::spawn(
        runtime,
        Arc::new(|_, _, _| Box::pin(async { Err("rebind boom".to_owned()) })),
    )
    .expect("owner");
    let requester = handle.clone();
    let mut request =
        tokio::spawn(async move { requester.new_session(NewSessionOptions::default()).await });
    peer.pending("session_shutdown").await;
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    assert!(lifecycle.cleanup_report().is_none());
    assert!(handle.current_session().await.is_err());
    assert_eq!(
        handle.reload().await.expect_err("admission closed"),
        "Session runtime is closed"
    );
    assert!(futures_util::poll!(&mut request).is_pending());
    terminate_and_assert_closed(&handle, "explicit stop interrupts callback work").await;
    drop(handle);
    assert_eq!(
        request
            .await
            .expect("request task")
            .expect_err("rebind failure"),
        "rebind boom"
    );
    peer.assert_quit(1);
    peer.assert_reaped(2);
    assert_cleanup_report(&lifecycle, 2);
}
