use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use tokio::sync::Notify;

use crate::core::agent_session::AgentSession;
use crate::core::agent_session_runtime::{
    AgentSessionRuntime, AgentSessionRuntimeError, CreateAgentSessionRuntimeFactory,
    CreateAgentSessionRuntimeOptions, CreateAgentSessionRuntimeResult,
    create_agent_session_runtime,
};
use crate::core::agent_session_services::{
    CreateAgentSessionFromServicesOptions, CreateAgentSessionServicesOptions,
    create_agent_session_from_services, create_agent_session_services,
};
use crate::core::sdk::CreateAgentSessionError;
use crate::extensions::lifecycle::NewSessionInvocation;
use crate::extensions::runner::{CommandContextActions, NewSessionOptions, SetupSessionFn};
use crate::modes::session_commands::{RuntimeSessionState, SessionCommandHandle};
use crate::resource_loader::DefaultResourceLoaderOptions;
use crate::session_manager::{ManagerAccessError, SessionManager};
use crate::settings_manager::InMemorySettingsStorage;

use super::super::{ControllerFixture as Fixture, Registration, RuntimeLifecycle};

type SessionSlot = Arc<Mutex<Option<Arc<AgentSession<InMemorySettingsStorage>>>>>;

fn factory(
    fail: Arc<AtomicBool>,
    slot: SessionSlot,
) -> CreateAgentSessionRuntimeFactory<InMemorySettingsStorage> {
    Arc::new(move |options| {
        let fail = fail.clone();
        let slot = slot.clone();
        Box::pin(async move {
            if fail.load(Ordering::SeqCst) {
                return Err(CreateAgentSessionError::ModelRuntime(
                    "factory boom".to_owned(),
                ));
            }
            let services = create_agent_session_services(CreateAgentSessionServicesOptions::<
                InMemorySettingsStorage,
            > {
                lifecycle: options.lifecycle,
                cwd: options.cwd,
                agent_dir: Some(options.agent_dir),
                offline: true,
                resource_loader_options: Some(DefaultResourceLoaderOptions {
                    no_extensions: true,
                    no_skills: true,
                    no_prompt_templates: true,
                    no_themes: true,
                    no_context_files: true,
                    ..DefaultResourceLoaderOptions::default()
                }),
                ..CreateAgentSessionServicesOptions::default()
            })
            .await
            .expect("services");
            let result =
                create_agent_session_from_services(CreateAgentSessionFromServicesOptions {
                    services: services.clone(),
                    session_manager: options.session_manager,
                    session_start_event: options.session_start_event,
                    model: Some(
                        pi_ai::providers::catalog::get_builtin_model(
                            "anthropic",
                            "claude-sonnet-4-5",
                        )
                        .expect("builtin model"),
                    ),
                    thinking_level: None,
                    scoped_models: None,
                    tools: Some(Vec::new()),
                    exclude_tools: None,
                    no_tools: None,
                    custom_tools: None,
                })
                .await?;
            *slot.lock().expect("installed slot") = Some(result.session.clone());
            Ok(CreateAgentSessionRuntimeResult {
                session: result.session,
                extensions_result: result.extensions_result,
                model_fallback_message: result.model_fallback_message,
                diagnostics: services.diagnostics.clone(),
                services,
            })
        })
    })
}

impl Fixture {
    pub(crate) async fn runtime() -> (Self, AgentSessionRuntime<InMemorySettingsStorage>) {
        let root = tempfile::tempdir().expect("fixture root");
        let cwd = root.path().display().to_string();
        let lifecycle = RuntimeLifecycle::new();
        let fail_factory = Arc::new(AtomicBool::new(false));
        let installed = SessionSlot::default();
        let runtime = create_agent_session_runtime(
            factory(fail_factory.clone(), installed.clone()),
            CreateAgentSessionRuntimeOptions {
                lifecycle: lifecycle.clone(),
                cwd: cwd.clone(),
                agent_dir: root.path().join("agent").display().to_string(),
                session_manager: SessionManager::in_memory(Some(&cwd), None, None)
                    .expect("manager"),
                session_start_event: None,
                project_trust_context: None,
            },
        )
        .await
        .expect("runtime");
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let notify = entered.clone();
        let barrier = release.clone();
        lifecycle.register(Registration {
            live: Box::new(|| true),
            cleanup: Arc::new(move || {
                let notify = notify.clone();
                let barrier = barrier.clone();
                Box::pin(async move {
                    notify.notify_one();
                    barrier.notified().await;
                })
            }),
        });
        (
            Self {
                _root: root,
                lifecycle,
                fail_factory,
                installed,
                entered,
                release,
            },
            runtime,
        )
    }

    pub(crate) async fn assert_cleanup_pending(
        &self,
        handle: &SessionCommandHandle<InMemorySettingsStorage>,
    ) {
        tokio::time::timeout(Duration::from_secs(5), self.entered.notified())
            .await
            .expect("cleanup reaches barrier");
        assert!(handle.current_session().await.is_err());
        assert!(matches!(
            handle.state_snapshot(),
            RuntimeSessionState::Closed
        ));
        assert!(self.lifecycle.cleanup_report().is_none());
        assert_eq!(
            handle.reload().await.expect_err("admission closed"),
            "Session runtime is closed"
        );
    }

    pub(crate) async fn spawn_with_command_actions() -> (
        Self,
        SessionCommandHandle<InMemorySettingsStorage>,
        CommandContextActions,
    ) {
        let (fixture, runtime) = Self::runtime().await;
        let initial = runtime.session().clone();
        let handle =
            SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
                .expect("owner");
        let actions = handle.command_context_factory(&initial)(Arc::new(|| Ok(())));
        drop(initial);
        (fixture, handle, actions)
    }

    pub(crate) async fn finish_cleanup(&self) {
        self.release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), self.lifecycle.finished())
            .await
            .expect("independent cleanup finishes")
            .ensure_reaped()
            .expect("cleanup outcome");
        assert!(
            self.lifecycle
                .cleanup_report()
                .expect("actual report")
                .cancelled
                > 0
        );
    }

    pub(crate) fn assert_ownership_interrupted(error: &AgentSessionRuntimeError) {
        assert!(matches!(
            error,
            AgentSessionRuntimeError::ManagerAccess(ManagerAccessError::OwnershipInterrupted)
        ));
        assert_eq!(
            error.to_string(),
            "Session manager ownership was interrupted"
        );
    }

    pub(crate) async fn assert_closed_and_terminate(
        handle: &SessionCommandHandle<InMemorySettingsStorage>,
    ) {
        assert!(matches!(
            handle.state_snapshot(),
            RuntimeSessionState::Closed
        ));
        handle.terminate().await;
    }

    async fn await_new_session_error(
        &self,
        handle: &SessionCommandHandle<InMemorySettingsStorage>,
    ) -> String {
        let requester = handle.clone();
        let request = async move { requester.new_session(NewSessionOptions::default()).await };
        tokio::pin!(request);
        tokio::select! {
            () = self.assert_cleanup_pending(handle) => {}
            result = &mut request => panic!("reply must wait for cleanup: {result:?}"),
        }
        assert!(futures_util::poll!(&mut request).is_pending());
        self.finish_cleanup().await;
        request.await.expect_err("new_session failure")
    }
}

#[tokio::test]
async fn controller_retains_exact_factory_error_while_cleanup_is_pending() {
    let (fixture, runtime) = Fixture::runtime().await;
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    fixture.fail_factory.store(true, Ordering::SeqCst);
    assert_eq!(
        fixture.await_new_session_error(&handle).await,
        "factory boom"
    );
    Fixture::assert_closed_and_terminate(&handle).await;
    drop(handle);
}

#[tokio::test]
async fn controller_retains_exact_rebind_error_while_cleanup_is_pending() {
    let (fixture, runtime) = Fixture::runtime().await;
    let handle = SessionCommandHandle::spawn(
        runtime,
        Arc::new(|_, _, _| Box::pin(async { Err("rebind boom".to_owned()) })),
    )
    .expect("owner");
    assert_eq!(
        fixture.await_new_session_error(&handle).await,
        "rebind boom"
    );
    Fixture::assert_closed_and_terminate(&handle).await;
    drop(handle);
}

#[tokio::test]
async fn controller_retains_typed_native_lease_interruption_while_cleanup_is_pending() {
    let (fixture, handle, actions) = Fixture::spawn_with_command_actions().await;
    let installed = fixture.installed.clone();
    let setup: SetupSessionFn = Arc::new(move |_| {
        let session = installed
            .lock()
            .expect("installed slot")
            .clone()
            .expect("session");
        Box::pin(async move {
            let (lease, manager) = session.session_manager.checkout().expect("native lease");
            drop(manager);
            drop(lease);
            std::future::pending().await
        })
    });
    let request = (actions.new_session)(NewSessionInvocation::Inline(NewSessionOptions {
        setup: Some(setup),
        ..NewSessionOptions::default()
    }));
    tokio::pin!(request);
    tokio::select! {
        () = fixture.assert_cleanup_pending(&handle) => {}
        result = &mut request => panic!("reply must wait for cleanup: {result:?}"),
    }
    assert!(futures_util::poll!(&mut request).is_pending());
    fixture.finish_cleanup().await;
    let error = request.await.expect_err("typed interruption");
    Fixture::assert_ownership_interrupted(&error);
    Fixture::assert_closed_and_terminate(&handle).await;
    drop(handle);
}

#[tokio::test]
async fn termination_drops_hung_setup_lease_but_retains_typed_reply() {
    let (fixture, handle, actions) = Fixture::spawn_with_command_actions().await;
    let installed = fixture.installed.clone();
    let checked_out = Arc::new(Notify::new());
    let setup_started = checked_out.clone();
    let setup: SetupSessionFn = Arc::new(move |_| {
        let session = installed
            .lock()
            .expect("installed slot")
            .clone()
            .expect("session");
        let started = setup_started.clone();
        Box::pin(async move {
            let (lease, manager) = session.session_manager.checkout().expect("native lease");
            started.notify_one();
            std::future::pending::<()>().await;
            drop((lease, manager));
            Ok(())
        })
    });
    let request = (actions.new_session)(NewSessionInvocation::Inline(NewSessionOptions {
        setup: Some(setup),
        ..NewSessionOptions::default()
    }));
    tokio::pin!(request);
    tokio::select! {
        () = checked_out.notified() => {}
        result = &mut request => panic!("setup must stay pending: {result:?}"),
    }
    fixture
        .lifecycle
        .begin_forced(super::super::RuntimeStopReason::Requested);
    let terminator = handle.clone();
    let termination = async move { terminator.terminate().await };
    tokio::pin!(termination);
    tokio::select! {
        () = fixture.assert_cleanup_pending(&handle) => {}
        () = &mut termination => panic!("termination must wait for independent cleanup"),
        result = &mut request => panic!("reply must wait for cleanup: {result:?}"),
    }
    assert!(futures_util::poll!(&mut request).is_pending());
    fixture.finish_cleanup().await;
    let error = request.await.expect_err("lease lost on cancellation");
    Fixture::assert_ownership_interrupted(&error);
    termination.await;
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    drop(handle);
}

async fn runtime_with_extensions(
    extensions: Vec<crate::extensions::api::InlineExtension>,
    with_native_loader: bool,
) -> (
    tempfile::TempDir,
    RuntimeLifecycle,
    AgentSessionRuntime<InMemorySettingsStorage>,
) {
    let root = tempfile::tempdir().expect("tempdir");
    let cwd = root.path().display().to_string();
    let agent_dir = root.path().join("agent").display().to_string();
    let lifecycle = RuntimeLifecycle::new();
    let ext_factory = Arc::new(extensions);
    let factory: CreateAgentSessionRuntimeFactory<InMemorySettingsStorage> =
        Arc::new(move |opts| {
            let ext_factory = Arc::clone(&ext_factory);
            Box::pin(async move {
                let services = create_agent_session_services(CreateAgentSessionServicesOptions::<
                    InMemorySettingsStorage,
                > {
                    lifecycle: opts.lifecycle,
                    cwd: opts.cwd,
                    agent_dir: Some(opts.agent_dir),
                    offline: true,
                    resource_loader_options: Some(DefaultResourceLoaderOptions {
                        extension_factories: (*ext_factory).clone(),
                        no_extensions: !with_native_loader,
                        no_skills: true,
                        no_prompt_templates: true,
                        no_themes: true,
                        no_context_files: true,
                        ..DefaultResourceLoaderOptions::default()
                    }),
                    ..CreateAgentSessionServicesOptions::default()
                })
                .await
                .expect("services");
                let result =
                    create_agent_session_from_services(CreateAgentSessionFromServicesOptions {
                        services: services.clone(),
                        session_manager: opts.session_manager,
                        session_start_event: opts.session_start_event,
                        model: Some(
                            pi_ai::providers::catalog::get_builtin_model(
                                "anthropic",
                                "claude-sonnet-4-5",
                            )
                            .expect("builtin model"),
                        ),
                        thinking_level: None,
                        scoped_models: None,
                        tools: Some(Vec::new()),
                        exclude_tools: None,
                        no_tools: None,
                        custom_tools: None,
                    })
                    .await?;
                Ok(CreateAgentSessionRuntimeResult {
                    session: result.session,
                    extensions_result: result.extensions_result,
                    model_fallback_message: result.model_fallback_message,
                    diagnostics: services.diagnostics.clone(),
                    services,
                })
            })
        });
    let runtime = create_agent_session_runtime(
        factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle: lifecycle.clone(),
            cwd: cwd.clone(),
            agent_dir,
            session_manager: SessionManager::in_memory(Some(&cwd), None, None).expect("manager"),
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("runtime");
    (root, lifecycle, runtime)
}

fn barrier_extension(
    channel: &'static str,
    entered: Arc<Notify>,
) -> crate::extensions::api::InlineExtension {
    use crate::extensions::api::{ExtensionApi, InlineExtension};
    use crate::extensions::results::HandlerResult;

    InlineExtension {
        name: Some(format!("barrier-{channel}")),
        hidden: false,
        factory: Arc::new(move |api: Arc<ExtensionApi>| {
            let entered = Arc::clone(&entered);
            Box::pin(async move {
                api.on(
                    channel,
                    Arc::new(move |_event, _ctx| {
                        let entered = Arc::clone(&entered);
                        Box::pin(async move {
                            entered.notify_one();
                            std::future::pending::<HandlerResult>().await
                        })
                    }),
                )
                .expect("register barrier hook");
                Ok(())
            })
        }),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn controller_rejects_stale_origins_checked_out_reload_and_stopping_snapshots() {
    use crate::core::runtime_terminal::RuntimeStopReason;
    use crate::extensions::runner::{ForkOptions, NavigateTreeOptions, SwitchSessionOptions};

    let (_root, lifecycle, runtime) = runtime_with_extensions(Vec::new(), true).await;
    let initial = runtime.session().clone();
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    let stale = handle.command_context_factory(&initial)(Arc::new(|| Err("stale origin".into())));

    assert_eq!(
        (stale.new_session)(NewSessionInvocation::Inline(NewSessionOptions::default()))
            .await
            .expect_err("stale new_session")
            .to_string(),
        "stale origin"
    );
    assert_eq!(
        (stale.fork)("e1".into(), ForkOptions::default())
            .await
            .expect_err("stale fork"),
        "stale origin"
    );
    assert_eq!(
        (stale.switch_session)("/tmp/missing.jsonl".into(), SwitchSessionOptions::default())
            .await
            .expect_err("stale switch"),
        "stale origin"
    );
    assert_eq!(
        (stale.navigate_tree)("e1".into(), NavigateTreeOptions::default())
            .await
            .expect_err("stale navigate"),
        "stale origin"
    );
    assert_eq!(
        (stale.reload)().await.expect_err("stale reload"),
        "stale origin"
    );

    // Checked-out manager causes reload to fail closed and report "reload" access failure.
    let (lease, manager) = initial.session_manager.checkout().expect("checkout");
    drop(initial);
    let reload_err = handle.reload().await.expect_err("checked out reload");
    assert!(reload_err.contains("checked out"), "{reload_err}");
    assert_eq!(
        lifecycle.last_manager_access_failure(),
        Some(("reload", ManagerAccessError::CheckedOut))
    );
    lease.adopt(manager).expect("adopt");
    assert!(matches!(
        AgentSessionRuntimeError::from(ManagerAccessError::CheckedOut),
        AgentSessionRuntimeError::ManagerAccess(ManagerAccessError::CheckedOut)
    ));
    // Dispose invalidates the default native extension loader cleanly.
    handle.dispose().await;
    drop(handle);

    // Stopping lifecycle is observed immediately by state_snapshot and current_session before owner wakes.
    let (_root2, lifecycle2, runtime2) = runtime_with_extensions(Vec::new(), false).await;
    let handle2 =
        SessionCommandHandle::spawn(runtime2, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner2");
    lifecycle2.begin_forced(RuntimeStopReason::Requested);
    assert!(matches!(
        handle2.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    assert_eq!(
        handle2.current_session().await.expect_err("stopping"),
        "Session runtime is closed"
    );
    handle2.terminate().await;
    drop(handle2);
}

fn seed_two_user_entries(session: &AgentSession<InMemorySettingsStorage>) -> String {
    use pi_agent_core::types::AgentMessage;
    use pi_ai::types::{Message, UserContent, UserMessage};

    session
        .manager_update(|manager| {
            let first = manager
                .append_message(AgentMessage::Standard(Message::User(UserMessage {
                    content: UserContent::Text("first".into()),
                    timestamp: 1,
                })))
                .expect("first msg");
            let _ = manager
                .append_message(AgentMessage::Standard(Message::User(UserMessage {
                    content: UserContent::Text("second".into()),
                    timestamp: 2,
                })))
                .expect("second msg");
            first
        })
        .expect("seed entries")
}

#[tokio::test(flavor = "current_thread")]
async fn controller_interrupts_fork_switch_navigate_reload_and_drops_queued_replacement() {
    use crate::core::runtime_terminal::RuntimeStopReason;
    use crate::extensions::runner::{NavigateTreeOptions, SwitchSessionOptions};
    use pi_agent_core::types::AgentMessage;
    use pi_ai::types::{Message, UserContent, UserMessage};

    let entered = Arc::new(Notify::new());
    let (_r1, lc1, rt1) = runtime_with_extensions(
        vec![barrier_extension("session_before_fork", entered.clone())],
        false,
    )
    .await;
    let entry_id = seed_two_user_entries(rt1.session());
    let h1 = SessionCommandHandle::spawn(rt1, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
        .expect("h1");
    {
        let fork_fut = h1.fork(entry_id, None, None);
        let queued_fut = h1.new_session(NewSessionOptions::default());
        tokio::pin!(fork_fut, queued_fut);
        assert!(futures_util::poll!(&mut fork_fut).is_pending());
        assert!(futures_util::poll!(&mut queued_fut).is_pending());
        entered.notified().await;
        lc1.begin_forced(RuntimeStopReason::ManagerOwnershipInterrupted);
        let fork_err = fork_fut.await.expect_err("interrupted fork");
        assert!(fork_err.contains("interrupted"), "{fork_err}");
        assert_eq!(
            queued_fut.await.expect_err("dropped queued replacement"),
            "Session runtime is closed"
        );
    }
    h1.terminate().await;
    drop(h1);

    for (channel, kind) in [
        ("session_before_switch", 0u8),
        ("session_before_tree", 1u8),
        ("session_shutdown", 2u8),
    ] {
        let gate = Arc::new(Notify::new());
        let (dir, lc, rt) =
            runtime_with_extensions(vec![barrier_extension(channel, gate.clone())], false).await;
        let first_id = seed_two_user_entries(rt.session());
        let target_path = if kind == 0 {
            let sdir = dir.path().join("sessions").display().to_string();
            let mut sm =
                SessionManager::create(&dir.path().display().to_string(), Some(&sdir), None)
                    .expect("target session");
            let _ = sm.append_message(AgentMessage::Standard(Message::User(UserMessage {
                content: UserContent::Text("target".into()),
                timestamp: 3,
            })));
            sm.session_file().expect("file").to_owned()
        } else {
            String::new()
        };
        let handle =
            SessionCommandHandle::spawn(rt, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
                .expect("owner");
        {
            let work = async {
                match kind {
                    0 => handle
                        .switch_session(target_path, SwitchSessionOptions::default())
                        .await
                        .map(|_| ()),
                    1 => handle
                        .navigate_tree(first_id, NavigateTreeOptions::default())
                        .await
                        .map(|_| ()),
                    _ => handle.reload().await,
                }
            };
            tokio::pin!(work);
            assert!(futures_util::poll!(&mut work).is_pending());
            gate.notified().await;
            lc.begin_forced(RuntimeStopReason::Requested);
            assert_eq!(
                work.await.expect_err("interrupted op"),
                "Session runtime is closed"
            );
        }
        handle.terminate().await;
        drop(handle);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn controller_settle_and_publish_ready_reject_concurrent_stop() {
    use crate::core::runtime_terminal::RuntimeStopReason;
    use crate::extensions::api::{ExtensionApi, InlineExtension};
    use crate::extensions::results::{HandlerResult, SessionBeforeResult};

    let make_stop_ext =
        |channel: &'static str, cancel_switch: bool, slot: Arc<Mutex<Option<RuntimeLifecycle>>>| {
            InlineExtension {
                name: Some(format!("stop-{channel}")),
                hidden: false,
                factory: Arc::new(move |api: Arc<ExtensionApi>| {
                    let slot = Arc::clone(&slot);
                    Box::pin(async move {
                        api.on(
                            channel,
                            Arc::new(move |_event, _ctx| {
                                let slot = Arc::clone(&slot);
                                Box::pin(async move {
                                    if let Some(lc) = slot.lock().expect("slot").as_ref() {
                                        lc.begin_forced(RuntimeStopReason::Requested);
                                    }
                                    if cancel_switch {
                                        HandlerResult::SessionBefore(SessionBeforeResult::Switch {
                                            cancel: true,
                                        })
                                    } else {
                                        HandlerResult::None
                                    }
                                })
                            }),
                        )
                        .expect("register stop hook");
                        Ok(())
                    })
                }),
            }
        };

    let stop_slot: Arc<Mutex<Option<RuntimeLifecycle>>> = Arc::default();
    let (_r3, lc3, rt3) = runtime_with_extensions(
        vec![make_stop_ext(
            "session_before_switch",
            true,
            Arc::clone(&stop_slot),
        )],
        false,
    )
    .await;
    *stop_slot.lock().expect("slot") = Some(lc3);
    let h3 = SessionCommandHandle::spawn(rt3, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
        .expect("h3");
    assert_eq!(
        h3.new_session(NewSessionOptions::default())
            .await
            .expect_err("stopping after cancelled switch"),
        "Session runtime is closed"
    );
    h3.terminate().await;
    drop(h3);

    let reload_slot: Arc<Mutex<Option<RuntimeLifecycle>>> = Arc::default();
    let (_r4, lc4, rt4) = runtime_with_extensions(
        vec![make_stop_ext(
            "resources_discover",
            false,
            Arc::clone(&reload_slot),
        )],
        false,
    )
    .await;
    rt4.session()
        .bind_extensions(crate::core::agent_session::ExtensionBindings {
            on_error: Some(Arc::new(|_| {})),
            ..crate::core::agent_session::ExtensionBindings::default()
        })
        .await
        .expect("bind");
    *reload_slot.lock().expect("slot") = Some(lc4);
    let h4 = SessionCommandHandle::spawn(rt4, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
        .expect("h4");
    assert_eq!(
        h4.reload().await.expect_err("stopping on publish_ready"),
        "Session runtime is closed"
    );
    h4.terminate().await;
    drop(h4);
}

#[tokio::test(flavor = "current_thread")]
async fn runtime_force_shutdown_emits_shutdown_error_when_reaping_fails() {
    use crate::core::runtime_terminal::RuntimeStopReason;

    let (_r5, lc5, rt5) = runtime_with_extensions(Vec::new(), false).await;
    lc5.ensure_started().expect("start coordinator");
    let reported: Arc<Mutex<Vec<(String, String)>>> = Arc::default();
    let sink = Arc::clone(&reported);
    rt5.session()
        .bind_extensions(crate::core::agent_session::ExtensionBindings {
            on_error: Some(Arc::new(move |err| {
                sink.lock()
                    .expect("reported")
                    .push((err.event.clone(), err.error.clone()));
            })),
            ..crate::core::agent_session::ExtensionBindings::default()
        })
        .await
        .expect("bind error sink");
    super::super::CleanupPublisher::new(lc5.inner.finished.clone()).complete(
        super::super::CleanupReport {
            reap_failed: 1,
            ..Default::default()
        },
    );
    rt5.force_shutdown(RuntimeStopReason::Requested).await;
    let errors = reported.lock().expect("reported").clone();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].0, "shutdown");
    assert!(errors[0].1.contains("child waits failed"), "{errors:?}");
}

struct StdoutCapture {
    lines: Arc<Mutex<Vec<serde_json::Value>>>,
    notify: Arc<Notify>,
    previous: Option<crate::core::output_guard::RawStdoutWriter>,
}

impl StdoutCapture {
    fn install() -> Self {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let notify = Arc::new(Notify::new());
        let buf = Arc::new(Mutex::new(String::new()));
        let sink_lines = Arc::clone(&lines);
        let sink_notify = Arc::clone(&notify);
        let previous = crate::core::output_guard::set_raw_writer_for_test(Some(Arc::new(
            move |text: &str| {
                let complete_lines: Vec<String> = {
                    let mut out = Vec::new();
                    let mut acc = buf.lock().expect("buf");
                    acc.push_str(text);
                    while let Some(pos) = acc.find('\n') {
                        out.push(acc.drain(..=pos).collect());
                    }
                    drop(acc);
                    out
                };
                for line in complete_lines {
                    let trimmed = line.trim();
                    if !trimmed.is_empty()
                        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
                    {
                        sink_lines.lock().expect("lines").push(val);
                        sink_notify.notify_waiters();
                    }
                }
                Ok(())
            },
        )));
        Self {
            lines,
            notify,
            previous,
        }
    }

    async fn wait_for_id(&self, id: &str) -> serde_json::Value {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let notified = self.notify.notified();
                let found = self
                    .lines
                    .lock()
                    .expect("lines")
                    .iter()
                    .find(|v| v.get("id").and_then(serde_json::Value::as_str) == Some(id))
                    .cloned();
                if let Some(found) = found {
                    return found;
                }
                notified.await;
            }
        })
        .await
        .expect("rpc response arrived")
    }
}

impl Drop for StdoutCapture {
    fn drop(&mut self) {
        crate::core::output_guard::set_raw_writer_for_test(self.previous.take());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn rpc_and_print_modes_fail_closed_for_stopping_and_checked_out_manager() {
    use crate::core::runtime_terminal::RuntimeStopReason;
    use crate::modes::print_mode::{PrintModeKind, PrintModeOptions, run_print_mode};
    use crate::modes::rpc::rpc_mode::run_rpc_mode;

    // Stopping runtime returns exit code 1 in both RPC and print modes.
    let (_r1, lc1, rt1) = runtime_with_extensions(Vec::new(), false).await;
    lc1.begin_forced(RuntimeStopReason::Requested);
    let (_tx1, rx1) = tokio::sync::mpsc::unbounded_channel();
    assert_eq!(run_rpc_mode(rt1, rx1).await, 1);

    let (_r2, lc2, rt2) = runtime_with_extensions(Vec::new(), false).await;
    lc2.begin_forced(RuntimeStopReason::Requested);
    assert_eq!(run_print_mode(rt2, PrintModeOptions::default()).await, 1);

    // Print JSON mode handles in-memory Ok(None) header and rejects checked-out manager metadata.
    let capture = StdoutCapture::install();
    let (_r3, _lc3, rt3) = runtime_with_extensions(Vec::new(), false).await;
    assert_eq!(
        run_print_mode(
            rt3,
            PrintModeOptions {
                mode: PrintModeKind::Json,
                ..PrintModeOptions::default()
            },
        )
        .await,
        0
    );
    let (_r4, lc4, rt4) = runtime_with_extensions(Vec::new(), false).await;
    let (lease4, mgr4) = rt4
        .session()
        .session_manager
        .checkout()
        .expect("checkout print");
    assert_eq!(
        run_print_mode(
            rt4,
            PrintModeOptions {
                mode: PrintModeKind::Json,
                ..PrintModeOptions::default()
            },
        )
        .await,
        1
    );
    lease4.adopt(mgr4).expect("adopt print");
    drop(lc4);

    // Live RPC mode rejects all checked-manager commands while manager is checked out and recovers after adopt.
    let (_r5, lc5, rt5) = runtime_with_extensions(Vec::new(), false).await;
    let s5 = rt5.session().clone();
    s5.model_runtime()
        .set_runtime_api_key("anthropic", "test-key".to_owned(), None)
        .await
        .expect("api key");
    assert!(s5.model_runtime().get_available_snapshot().len() >= 2);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let rpc_task = tokio::spawn(run_rpc_mode(rt5, rx));

    tx.send(r#"{"type":"get_commands","id":"0"}"#.to_owned())
        .expect("send warm-up");
    assert_eq!(capture.wait_for_id("0").await["success"], true);

    let (lease, mgr) = s5.session_manager.checkout().expect("checkout rpc");
    drop(s5);
    let commands = [
        ("1", r#"{"type":"get_state","id":"1"}"#),
        ("2", r#"{"type":"cycle_model","id":"2"}"#),
        (
            "3",
            r#"{"type":"set_thinking_level","id":"3","level":"medium"}"#,
        ),
        ("4", r#"{"type":"cycle_thinking_level","id":"4"}"#),
        ("5", r#"{"type":"get_session_stats","id":"5"}"#),
        ("6", r#"{"type":"clone","id":"6"}"#),
        ("7", r#"{"type":"get_fork_messages","id":"7"}"#),
        ("8", r#"{"type":"get_entries","id":"8"}"#),
        ("9", r#"{"type":"get_tree","id":"9"}"#),
        (
            "10",
            r#"{"type":"set_session_name","id":"10","name":"demo"}"#,
        ),
    ];
    for (_, payload) in commands {
        tx.send(payload.to_owned()).expect("send command");
    }
    for (id, _) in commands {
        let resp = capture.wait_for_id(id).await;
        assert_eq!(resp["success"], false, "cmd {id}: {resp}");
        assert!(
            resp["error"]
                .as_str()
                .is_some_and(|msg| msg.contains("checked out")),
            "cmd {id}: {resp}"
        );
    }
    assert_eq!(
        lc5.last_manager_access_failure(),
        Some(("set_session_name", ManagerAccessError::CheckedOut))
    );
    lease.adopt(mgr).expect("adopt rpc");

    tx.send(r#"{"type":"get_state","id":"11"}"#.to_owned())
        .expect("send recovery");
    assert_eq!(capture.wait_for_id("11").await["success"], true);
    drop(tx);
    assert_eq!(rpc_task.await.expect("rpc join"), 0);
    drop(capture);
}

#[tokio::test(flavor = "current_thread")]
async fn resource_loader_rejects_stopping_and_mismatched_lifecycles() {
    use crate::core::runtime_terminal::RuntimeStopReason;
    use crate::extensions::host::spawn::NativeExtensionBackend;
    use crate::extensions::host::v2::transport::NativeHostRuntime;
    use crate::resource_loader::DefaultResourceLoader;
    use crate::settings_manager::{Settings, SettingsManager, SettingsManagerCreateOptions};

    let dir = tempfile::tempdir().expect("loader dir");
    let cwd = dir.path().display().to_string();
    let agent_dir = dir.path().join("agent").display().to_string();
    let ext_file = dir.path().join("fake-ext");
    std::fs::write(&ext_file, "#!/bin/sh\n").expect("ext file");
    let ext_path = ext_file.display().to_string();
    let settings =
        || SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default());

    let stopped = RuntimeLifecycle::new();
    stopped.begin_forced(RuntimeStopReason::Requested);
    let mut stopping_loader = DefaultResourceLoader::new(
        DefaultResourceLoaderOptions {
            cwd: cwd.clone(),
            agent_dir: agent_dir.clone(),
            additional_extension_paths: vec![ext_path.clone()],
            no_extensions: true,
            no_skills: true,
            no_prompt_templates: true,
            no_themes: true,
            no_context_files: true,
            ..DefaultResourceLoaderOptions::default()
        },
        settings(),
        stopped,
    );
    stopping_loader.reload(None).await;
    let ext_errors = stopping_loader.get_extensions().errors;
    drop(stopping_loader);
    assert_eq!(ext_errors.len(), 1);
    assert!(ext_errors[0].error.contains("stopping"), "{ext_errors:?}");

    let host_lc = RuntimeLifecycle::new();
    let loader_lc = RuntimeLifecycle::new();
    NativeHostRuntime::new(host_lc)
        .run(|client| async move {
            let mut mismatch_loader = DefaultResourceLoader::new(
                DefaultResourceLoaderOptions {
                    cwd,
                    agent_dir,
                    additional_extension_paths: vec![ext_path],
                    native_extension_backend: NativeExtensionBackend::InactiveV2(client),
                    no_extensions: true,
                    no_skills: true,
                    no_prompt_templates: true,
                    no_themes: true,
                    no_context_files: true,
                    ..DefaultResourceLoaderOptions::default()
                },
                settings(),
                loader_lc,
            );
            mismatch_loader.reload(None).await;
            let errs = mismatch_loader.get_extensions().errors;
            drop(mismatch_loader);
            assert_eq!(errs.len(), 1);
            assert!(
                errs[0].error.contains("different runtime lifecycles"),
                "{errs:?}"
            );
        })
        .await
        .expect("host runtime finishes cleanly");
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn resource_loader_resolves_staged_theme_symlinks_and_source_info_edges() {
    use crate::resource_loader::{DefaultResourceLoader, ThemeHandle};
    use crate::settings_manager::{Settings, SettingsManager, SettingsManagerCreateOptions};
    use crate::skills::Skill;
    use crate::source_info::{SourceInfo, SourceOrigin, SourceScope};

    let dir = tempfile::tempdir().expect("loader dir");
    let cwd = dir.path().display().to_string();
    let agent_dir = dir.path().join("agent").display().to_string();
    let themes_dir = dir.path().join("themes-dir");
    let external_theme = dir.path().join("external.json");
    std::fs::create_dir_all(&themes_dir).expect("themes dir");
    std::fs::write(&external_theme, r#"{"name":"symlink-theme"}"#).expect("ext theme");
    std::os::unix::fs::symlink(&external_theme, themes_dir.join("linked.json")).expect("symlink");
    std::os::unix::fs::symlink(
        dir.path().join("missing.json"),
        themes_dir.join("broken.json"),
    )
    .expect("broken symlink");
    let themes_dir_str = themes_dir.display().to_string();
    let synthetic_dir = dir.path().join("dir-theme");
    std::fs::create_dir_all(&synthetic_dir).expect("dir theme");
    let synthetic_dir_str = synthetic_dir.display().to_string();

    let mut staged_loader = DefaultResourceLoader::new(
        DefaultResourceLoaderOptions {
            cwd,
            agent_dir,
            additional_theme_paths: vec![themes_dir_str.clone(), themes_dir_str],
            no_extensions: true,
            no_skills: true,
            no_prompt_templates: true,
            no_themes: true,
            no_context_files: true,
            skills_override: Some(Box::new(|mut loaded| {
                let dummy_info = SourceInfo {
                    path: String::new(),
                    source: "local".into(),
                    scope: SourceScope::Temporary,
                    origin: SourceOrigin::TopLevel,
                    base_dir: None,
                };
                for (name, file_path) in [("empty", ""), ("anon", "<>")] {
                    loaded.skills.push(Skill {
                        name: name.into(),
                        description: "d".into(),
                        file_path: file_path.into(),
                        base_dir: String::new(),
                        source_info: dummy_info.clone(),
                        disable_model_invocation: false,
                    });
                }
                loaded
            })),
            themes_override: Some(Box::new(move |mut loaded| {
                loaded.themes.push(ThemeHandle {
                    name: Some("dir-backed".into()),
                    source_path: Some(synthetic_dir_str.clone()),
                    source_info: None,
                });
                loaded
            })),
            ..DefaultResourceLoaderOptions::default()
        },
        SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default()),
        RuntimeLifecycle::new(),
    );
    staged_loader.reload(None).await;
    let themes = staged_loader.get_themes().themes;
    let skills = staged_loader.get_skills().skills;
    drop(staged_loader);
    assert!(
        themes
            .iter()
            .any(|t| t.name.as_deref() == Some("symlink-theme"))
    );
    assert!(themes.iter().any(|t| {
        t.name.as_deref() == Some("dir-backed")
            && t.source_info
                .as_ref()
                .and_then(|s| s.base_dir.as_deref())
                .is_some()
    }));
    assert!(
        skills
            .iter()
            .any(|s| s.name == "anon" && s.source_info.source == "temporary")
    );
}

struct NullTerminal;

impl pi_tui::terminal::Terminal for NullTerminal {
    fn start(&mut self, _: pi_tui::terminal::InputHandler, _: pi_tui::terminal::ResizeHandler) {}
    fn stop(&mut self) {}
    fn drain_input(&mut self, _: u64, _: u64) {}
    fn write(&mut self, _: &str) {}
    fn columns(&self) -> u16 {
        80
    }
    fn rows(&self) -> u16 {
        24
    }
    fn is_kitty_protocol_active(&self) -> bool {
        false
    }
    fn move_by(&mut self, _: i32) {}
    fn hide_cursor(&mut self) {}
    fn show_cursor(&mut self) {}
    fn clear_line(&mut self) {}
    fn clear_from_cursor(&mut self) {}
    fn clear_screen(&mut self) {}
    fn set_title(&mut self, _: &str) {}
    fn set_progress(&mut self, _: bool) {}
    fn poll(&mut self, _: Duration) {}
}

struct StubFooterData;

impl crate::modes::interactive::components::footer::FooterData for StubFooterData {
    fn get_git_branch(&self) -> Option<String> {
        None
    }
    fn get_extension_statuses(&self) -> Vec<(String, String)> {
        Vec::new()
    }
    fn get_available_provider_count(&self) -> usize {
        1
    }
}

struct FailingFooterSession {
    fail_stage: u8,
    reported: std::cell::RefCell<Vec<(&'static str, ManagerAccessError)>>,
}

impl crate::modes::interactive::components::footer::FooterSession for FailingFooterSession {
    fn model(&self) -> Option<crate::modes::interactive::components::footer::FooterModel> {
        None
    }
    fn thinking_level(&self) -> pi_agent_core::types::ThinkingLevel {
        pi_agent_core::types::ThinkingLevel::Off
    }
    fn context_usage(
        &self,
    ) -> Result<Option<crate::extensions::runtime::ContextUsage>, ManagerAccessError> {
        if self.fail_stage == 1 {
            Err(ManagerAccessError::CheckedOut)
        } else {
            Ok(None)
        }
    }
    fn cwd(&self) -> String {
        "/cwd".into()
    }
    fn session_name(&self) -> Result<Option<String>, ManagerAccessError> {
        Err(ManagerAccessError::CheckedOut)
    }
    fn is_using_subscription(&self, _: &str) -> bool {
        false
    }
    fn for_each_entry(
        &self,
        _: &mut dyn FnMut(&crate::session_manager::FileEntry),
    ) -> Result<(), ManagerAccessError> {
        if self.fail_stage == 0 {
            Err(ManagerAccessError::CheckedOut)
        } else {
            Ok(())
        }
    }
    fn report_manager_access_failure(&self, op: &'static str, error: ManagerAccessError) {
        self.reported.borrow_mut().push((op, error));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn footer_component_degrades_across_all_three_manager_access_failure_seams() {
    use crate::modes::interactive::components::footer::{FooterComponent, FooterSession};
    use pi_tui::tui::Component;
    use std::rc::Rc;

    crate::modes::interactive::theme::theme::init_theme(Some("dark"), false);

    // 1. AgentSession::FooterSession reports manager access failure to lifecycle.
    let (_r, lc, rt) = runtime_with_extensions(Vec::new(), false).await;
    let session = rt.session().clone();
    FooterSession::report_manager_access_failure(
        session.as_ref(),
        "footer",
        ManagerAccessError::CheckedOut,
    );
    assert_eq!(
        lc.last_manager_access_failure(),
        Some(("footer", ManagerAccessError::CheckedOut))
    );
    drop(session);

    // 2. FooterComponent degrades across entries, context_usage, and session_name failure seams.
    for fail_stage in [0u8, 1, 2] {
        let src = Rc::new(FailingFooterSession {
            fail_stage,
            reported: std::cell::RefCell::new(Vec::new()),
        });
        let cloned = Rc::clone(&src);
        let dyn_src: Rc<dyn FooterSession> = cloned;
        let comp = FooterComponent::new(dyn_src, Rc::new(StubFooterData));
        let rendered = comp.render(80);
        assert!(rendered.iter().any(|l| l.contains("Session unavailable")));
        assert_eq!(
            *src.reported.borrow(),
            vec![("footer", ManagerAccessError::CheckedOut)]
        );
    }
}

async fn exercise_checked_out_interactive_commands(
    mode: &crate::modes::interactive::interactive_mode::InteractiveMode<InMemorySettingsStorage>,
    lc: &RuntimeLifecycle,
) {
    use crate::core::agent_session::CycleDirection;
    use pi_agent_core::types::ThinkingLevel;

    let assert_op = |op: &'static str| {
        assert_eq!(
            lc.last_manager_access_failure(),
            Some((op, ManagerAccessError::CheckedOut)),
            "expected {op}"
        );
    };
    mode.setup_autocomplete_provider();
    assert_op("autocomplete");
    mode.cycle_thinking_level();
    assert_op("cycle_thinking_level");
    mode.cycle_model(CycleDirection::Forward).await;
    assert_op("cycle_model");
    mode.select_thinking_level(ThinkingLevel::Medium, false);
    assert_op("set_thinking_level");
    mode.show_tree_selector(None).await;
    assert_op("tree_selector");
    mode.show_user_message_selector();
    assert_op("fork_selector");
    mode.show_session_selector().await;
    assert_op("session_selector");
    mode.show_trust_selector();
    assert_op("trust_selector");
    mode.navigate_tree("e1").await;
    assert_op("navigate_tree");
    mode.handle_clone_command().await;
    assert_op("clone");
    mode.handle_name_command("/name");
    assert_op("session_name");
    mode.handle_name_command("/name demo");
    assert_op("set_session_name");
    mode.handle_session_command();
    assert_op("session_info");
    mode.handle_reload_command().await;
    assert_op("reload");
}

#[tokio::test(flavor = "current_thread")]
async fn interactive_mode_degrades_gracefully_across_checked_out_manager_consumers() {
    use crate::compaction::CompactionResult;
    use crate::core::agent_session::AgentSessionEvent;
    use crate::extensions::reasons::CompactionReason;
    use crate::modes::interactive::interactive_mode::{InteractiveMode, InteractiveModeOptions};
    use pi_ai::types::{Api, AssistantMessage, ProviderId, StopReason, Usage};
    use pi_tui::tui::Component;

    crate::modes::interactive::theme::theme::init_theme(Some("dark"), false);

    // InteractiveMode::new fails closed before touching TTY when initial manager is checked out.
    let (_r0, _lc0, rt0) = runtime_with_extensions(Vec::new(), false).await;
    let (lease0, mgr0) = rt0.session().session_manager.checkout().expect("checkout0");
    assert_eq!(
        InteractiveMode::new(rt0, InteractiveModeOptions::default()).expect_err("checked out init"),
        ManagerAccessError::CheckedOut
    );
    lease0.adopt(mgr0).expect("adopt0");

    let (_r, lc, rt) = runtime_with_extensions(Vec::new(), false).await;
    let session = rt.session().clone();
    session
        .model_runtime()
        .set_runtime_api_key("anthropic", "test-key".to_owned(), None)
        .await
        .expect("api key");
    session
        .settings_manager()
        .lock()
        .expect("settings")
        .set_show_cache_miss_notices(true);
    let mode = InteractiveMode::new_with_terminal(
        rt,
        InteractiveModeOptions::default(),
        Some(Box::new(NullTerminal)),
    )
    .expect("headless interactive mode");

    let (lease, mgr) = session.session_manager.checkout().expect("checkout");
    exercise_checked_out_interactive_commands(&mode, &lc).await;
    let assert_op = |op: &'static str| {
        assert_eq!(
            lc.last_manager_access_failure(),
            Some((op, ManagerAccessError::CheckedOut)),
            "expected {op}"
        );
    };
    mode.render_initial_messages();
    assert_op("render_initial_messages");
    mode.show_loaded_resources(true);
    assert_op("loaded_resources");
    mode.maybe_show_cache_miss_notice(&AssistantMessage {
        content: Vec::new(),
        api: Api::from("openai-completions"),
        provider: ProviderId("anthropic".into()),
        model: "claude-sonnet-4-5".into(),
        response_model: None,
        response_id: None,
        provider_thinking_level: None,
        diagnostics: None,
        usage: Usage::default(),
        stop_reason: StopReason::Stop,
        deferred: None,
        error_message: None,
        raw_stop_reason: None,
        end_turn: None,
        timestamp: 1,
    });
    assert_op("cache_miss_notice");
    mode.update_terminal_title();
    assert_op("terminal_title");
    mode.apply_runtime_settings();
    assert_op("runtime_settings");
    mode.handle_event(AgentSessionEvent::CompactionEnd {
        reason: CompactionReason::Manual,
        result: Some(CompactionResult {
            summary: "sum".into(),
            first_kept_entry_id: "e1".into(),
            tokens_before: 100,
            estimated_tokens_after: Some(20),
            usage: Usage::default(),
            details: None,
        }),
        aborted: false,
        will_retry: false,
        error_message: None,
    });
    assert_op("compaction_render");
    let footer_lines = mode.footer_component().render(80);
    assert!(
        footer_lines
            .iter()
            .any(|l| l.contains("Session unavailable"))
    );
    assert_op("footer");

    lease.adopt(mgr).expect("adopt");
    mode.handle_name_command("/name recovered");
    drop(mode);
    assert_eq!(
        session.session_name().expect("name").as_deref(),
        Some("recovered")
    );
    drop(session);
}
