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
use crate::extensions::runner::{NewSessionOptions, SetupSessionFn};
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
}

#[tokio::test]
async fn controller_retains_exact_factory_error_while_cleanup_is_pending() {
    let (fixture, runtime) = Fixture::runtime().await;
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    fixture.fail_factory.store(true, Ordering::SeqCst);
    let requester = handle.clone();
    let request = async move { requester.new_session(NewSessionOptions::default()).await };
    tokio::pin!(request);
    tokio::select! {
        () = fixture.assert_cleanup_pending(&handle) => {}
        result = &mut request => panic!("reply must wait for cleanup: {result:?}"),
    }
    assert!(futures_util::poll!(&mut request).is_pending());
    fixture.finish_cleanup().await;
    assert_eq!(request.await.expect_err("factory failure"), "factory boom");
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    handle.terminate().await;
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
    let requester = handle.clone();
    let request = async move { requester.new_session(NewSessionOptions::default()).await };
    tokio::pin!(request);
    tokio::select! {
        () = fixture.assert_cleanup_pending(&handle) => {}
        result = &mut request => panic!("reply must wait for cleanup: {result:?}"),
    }
    assert!(futures_util::poll!(&mut request).is_pending());
    fixture.finish_cleanup().await;
    assert_eq!(request.await.expect_err("rebind failure"), "rebind boom");
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    handle.terminate().await;
    drop(handle);
}

#[tokio::test]
async fn controller_retains_typed_native_lease_interruption_while_cleanup_is_pending() {
    let (fixture, runtime) = Fixture::runtime().await;
    let initial = runtime.session().clone();
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    let actions = handle.command_context_factory(&initial)(Arc::new(|| Ok(())));
    drop(initial);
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
    assert!(matches!(
        error,
        AgentSessionRuntimeError::ManagerAccess(ManagerAccessError::OwnershipInterrupted)
    ));
    assert_eq!(
        error.to_string(),
        "Session manager ownership was interrupted"
    );
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    handle.terminate().await;
    drop(handle);
}

#[tokio::test]
async fn termination_drops_hung_setup_lease_but_retains_typed_reply() {
    let (fixture, runtime) = Fixture::runtime().await;
    let initial = runtime.session().clone();
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    let actions = handle.command_context_factory(&initial)(Arc::new(|| Ok(())));
    drop(initial);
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
    assert!(matches!(
        error,
        AgentSessionRuntimeError::ManagerAccess(ManagerAccessError::OwnershipInterrupted)
    ));
    assert_eq!(
        error.to_string(),
        "Session manager ownership was interrupted"
    );
    termination.await;
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    drop(handle);
}
