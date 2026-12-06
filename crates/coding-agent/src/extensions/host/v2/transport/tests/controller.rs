use crate::core::agent_session_runtime::AgentSessionRuntimeError;
use crate::core::runtime_terminal::ControllerFixture as Fixture;
use crate::extensions::lifecycle::{
    NativeLifecycleRoute, NativeNewSessionRequest, NewSessionInvocation,
};
use crate::modes::session_commands::{RuntimeSessionState, SessionCommandHandle};
use crate::session_manager::ManagerAccessError;

use super::*;

#[tokio::test]
async fn native_setup_eof_retains_controller_error_before_wire_conversion() {
    let (fixture, runtime) = Fixture::runtime().await;
    let initial = runtime.session().clone();
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("owner");
    let actions = handle.command_context_factory(&initial)(Arc::new(|| Ok(())));
    drop(initial);
    let reply_task = Rc::new(RefCell::new(None));
    let capture = reply_task.clone();
    let application = Application {
        begin: Box::new(move |request| {
            let ApplicationRequest::Lifecycle { context, .. } = request else {
                panic!("lifecycle request");
            };
            let request = NativeNewSessionRequest {
                parent_session: None,
                has_setup: true,
                route: NativeLifecycleRoute::new(context, Arc::new(())),
            };
            *capture.borrow_mut() = Some(tokio::spawn((actions.new_session)(
                NewSessionInvocation::Native(request),
            )));
            Box::pin(std::future::pending())
        }),
    };
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let _ = driver
        .drive_until(async {
            tokio::join!(
                async {
                    started_call(&mut peer).await;
                    send(
                        &mut peer,
                        Frame::LifecycleCall {
                            access: access(1, 1),
                            request: request(1),
                            action: LifecycleAction::NewSession {
                                parent_session: None,
                                setup: Some(RegistrationId::new(1).expect("setup")),
                                with_session: None,
                            },
                        },
                    )
                    .await;
                    assert!(matches!(
                        read(&mut peer).await,
                        Frame::GenerationAdvanced { .. }
                    ));
                    assert!(matches!(read(&mut peer).await, Frame::SetupInvoke { .. }));
                    drop(peer);
                    std::future::pending::<()>().await;
                },
                async {
                    let _ = ready_command(&endpoint, "replace").await.result().await;
                    std::future::pending::<()>().await;
                },
            );
        })
        .await;
    drop(endpoint);
    let mut reply = reply_task.borrow_mut().take().expect("controller request");
    fixture.assert_cleanup_pending(&handle).await;
    assert!(futures_util::poll!(&mut reply).is_pending());
    fixture.finish_cleanup().await;
    let error = reply
        .await
        .expect("request task")
        .expect_err("native error");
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
