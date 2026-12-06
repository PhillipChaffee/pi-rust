//! CI-only controller shutdown regressions over real v1 child processes.

#![cfg(unix)]
#![expect(
    clippy::expect_used,
    reason = "fixture construction and behavioral assertions must fail the regression"
)]

mod common;

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt as _;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use pi_coding_agent::core::agent_session_runtime::{
    AgentSessionRuntime, CreateAgentSessionRuntimeFactory, CreateAgentSessionRuntimeOptions,
    CreateAgentSessionRuntimeResult, create_agent_session_runtime,
};
use pi_coding_agent::core::agent_session_services::{
    CreateAgentSessionFromServicesOptions, CreateAgentSessionServicesOptions,
    create_agent_session_from_services, create_agent_session_services,
};
use pi_coding_agent::core::runtime_terminal::RuntimeLifecycle;
use pi_coding_agent::core::sdk::CreateAgentSessionError;
use pi_coding_agent::extensions::api::InlineExtension;
use pi_coding_agent::extensions::events::ExtensionEvent;
use pi_coding_agent::extensions::reasons::SessionShutdownReason;
use pi_coding_agent::extensions::results::HandlerResult;
use pi_coding_agent::extensions::runner::NewSessionOptions;
use pi_coding_agent::modes::session_commands::{RuntimeSessionState, SessionCommandHandle};
use pi_coding_agent::package_manager::{INSTALL_RECEIPT_FILE, InstallReceipt};
use pi_coding_agent::resource_loader::DefaultResourceLoaderOptions;
use pi_coding_agent::session_manager::SessionManager;
use pi_coding_agent::settings_manager::InMemorySettingsStorage;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio::sync::Notify;

use common::sdk_fixture::{Fixture, faux_model, registry_with_faux};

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
        let entry = root.join("peer");
        std::fs::write(&entry, include_str!("common/native_shutdown_child.py")).expect("peer");
        std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(0o755))
            .expect("executable");
        std::fs::write(
            root.join("config.json"),
            serde_json::to_vec(&json!({
                "hold_switch": hold_switch,
                "hold_quit": hold_quit,
                "state": state,
            }))
            .expect("config"),
        )
        .expect("write config");
        let files = ["peer", "config.json"]
            .into_iter()
            .map(|name| {
                let bytes = std::fs::read(root.join(name)).expect("artifact");
                (name.to_owned(), format!("{:x}", Sha256::digest(bytes)))
            })
            .collect::<BTreeMap<_, _>>();
        let receipt = InstallReceipt {
            channel: "crate".to_owned(),
            source: "crate:shutdown-peer".to_owned(),
            resolved_version: Some("1".to_owned()),
            resolved_ref: None,
            protocol_version: Some(1),
            files,
        };
        std::fs::write(
            root.join(INSTALL_RECEIPT_FILE),
            serde_json::to_vec(&receipt.to_value()).expect("receipt"),
        )
        .expect("write receipt");
        Self { root, state }
    }

    fn records(&self) -> Vec<Value> {
        std::fs::read_to_string(self.state.join("events.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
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
        let records = self.records();
        let pids: Vec<_> = records
            .iter()
            .filter(|value| value["kind"] == "spawn")
            .map(|value| i32::try_from(value["pid"].as_i64().expect("pid")).expect("pid range"))
            .collect();
        assert_eq!(pids.len(), expected, "{records:?}");
        for pid in pids {
            assert_eq!(
                nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None),
                Err(nix::errno::Errno::ESRCH)
            );
            assert_eq!(
                nix::sys::wait::waitpid(
                    nix::unistd::Pid::from_raw(pid),
                    Some(nix::sys::wait::WaitPidFlag::WNOHANG)
                ),
                Err(nix::errno::Errno::ECHILD)
            );
        }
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
    let registry = registry_with_faux().await;
    let model_runtime = registry.runtime().clone();
    let factory: CreateAgentSessionRuntimeFactory<InMemorySettingsStorage> =
        Arc::new(move |options| {
            let paths = paths.clone();
            let model_runtime = model_runtime.clone();
            let quits = quits.clone();
            Box::pin(async move {
                let services = create_agent_session_services::<InMemorySettingsStorage>(
                    CreateAgentSessionServicesOptions {
                        lifecycle: options.lifecycle,
                        cwd: options.cwd.clone(),
                        agent_dir: Some(options.agent_dir.clone()),
                        model_runtime: Some(model_runtime),
                        resource_loader_options: Some(DefaultResourceLoaderOptions {
                            cwd: options.cwd,
                            agent_dir: options.agent_dir,
                            additional_extension_paths: paths,
                            extension_factories: vec![quit_observer(quits)],
                            no_extensions: true,
                            no_skills: true,
                            no_prompt_templates: true,
                            no_themes: true,
                            no_context_files: true,
                            ..DefaultResourceLoaderOptions::default()
                        }),
                        ..CreateAgentSessionServicesOptions::default()
                    },
                )
                .await
                .map_err(CreateAgentSessionError::ModelRuntime)?;
                let result =
                    create_agent_session_from_services(CreateAgentSessionFromServicesOptions {
                        services: services.clone(),
                        session_manager: options.session_manager,
                        session_start_event: options.session_start_event,
                        model: Some(faux_model()),
                        thinking_level: None,
                        scoped_models: None,
                        tools: Some(Vec::new()),
                        exclude_tools: None,
                        no_tools: None,
                        custom_tools: None,
                    })
                    .await?;
                assert!(result.extensions_result.errors.is_empty());
                Ok(CreateAgentSessionRuntimeResult {
                    session: result.session,
                    extensions_result: result.extensions_result,
                    model_fallback_message: result.model_fallback_message,
                    diagnostics: services.diagnostics.clone(),
                    services,
                })
            })
        });
    create_agent_session_runtime(
        factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle,
            cwd: fixture.cwd.clone(),
            agent_dir: fixture.agent_dir.clone(),
            session_manager: SessionManager::in_memory(Some(&fixture.cwd), None, None)
                .expect("manager"),
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("native runtime")
}

fn assert_cleanup(lifecycle: &RuntimeLifecycle, reaped: usize) {
    let report = lifecycle.cleanup_report().expect("actual cleanup report");
    assert_eq!(report.reaped, reaped, "{report:?}");
    assert_eq!(report.reap_failed, 0, "{report:?}");
    assert_eq!(report.reaping_incomplete, 0, "{report:?}");
}

#[tokio::test]
async fn cancelled_inline_rebind_preserves_both_healthy_native_quit_callbacks() {
    let fixture = Fixture::new();
    let a = Peer::new(&fixture, "a", false, false);
    let b = Peer::new(&fixture, "b", false, false);
    let lifecycle = RuntimeLifecycle::new();
    let quits = Arc::new(AtomicUsize::new(0));
    let runtime = runtime(&fixture, &[&a, &b], quits.clone(), lifecycle.clone()).await;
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
    tokio::time::timeout(Duration::from_secs(10), handle.terminate())
        .await
        .expect("termination completes");
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    drop(handle);
    assert!(request.await.expect("request task").is_err());
    a.assert_quit(1);
    b.assert_quit(1);
    assert_eq!(quits.load(Ordering::SeqCst), 1);
    a.assert_reaped(2);
    b.assert_reaped(2);
    assert_cleanup(&lifecycle, 4);
}

#[tokio::test]
async fn interrupted_native_call_preserves_other_child_and_inline_quit_callbacks() {
    let fixture = Fixture::new();
    let a = Peer::new(&fixture, "a", true, false);
    let b = Peer::new(&fixture, "b", false, false);
    let lifecycle = RuntimeLifecycle::new();
    let quits = Arc::new(AtomicUsize::new(0));
    let runtime = runtime(&fixture, &[&a, &b], quits.clone(), lifecycle.clone()).await;
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    let requester = handle.clone();
    let request =
        tokio::spawn(async move { requester.new_session(NewSessionOptions::default()).await });
    a.pending("session_before_switch").await;
    tokio::time::timeout(Duration::from_secs(10), handle.terminate())
        .await
        .expect("stubborn interrupted child cannot hang termination");
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    drop(handle);
    assert!(request.await.expect("request task").is_err());
    a.assert_quit(0);
    b.assert_quit(1);
    assert_eq!(quits.load(Ordering::SeqCst), 1);
    a.assert_reaped(1);
    b.assert_reaped(1);
    assert_cleanup(&lifecycle, 2);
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
    tokio::time::timeout(Duration::from_secs(10), handle.terminate())
        .await
        .expect("explicit stop interrupts callback work");
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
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
    assert_cleanup(&lifecycle, 2);
}
