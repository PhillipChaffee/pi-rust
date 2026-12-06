use crate::core::runtime_terminal::ControllerFixture as Fixture;
use crate::extensions::lifecycle::{
    NativeLifecycleRoute, NativeNewSessionRequest, NewSessionInvocation,
};

use super::*;

#[tokio::test]
async fn native_setup_eof_retains_controller_error_before_wire_conversion() {
    let (fixture, handle, actions) = Fixture::spawn_with_command_actions().await;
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
    let _ = drive_closable_peer(
        &application,
        TransportPolicy::default(),
        async |peer| {
            let stream = peer.as_mut().expect("open peer");
            started_call(stream).await;
            send(
                stream,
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
                read(stream).await,
                Frame::GenerationAdvanced { .. }
            ));
            assert!(matches!(read(stream).await, Frame::SetupInvoke { .. }));
            drop(peer.take());
            std::future::pending::<()>().await;
        },
        async |endpoint| {
            let _ = ready_command(endpoint, "replace").await.result().await;
            std::future::pending::<()>().await;
        },
    )
    .await;
    let mut reply = reply_task.borrow_mut().take().expect("controller request");
    fixture.assert_cleanup_pending(&handle).await;
    assert!(futures_util::poll!(&mut reply).is_pending());
    fixture.finish_cleanup().await;
    let error = reply
        .await
        .expect("request task")
        .expect_err("native error");
    Fixture::assert_ownership_interrupted(&error);
    Fixture::assert_closed_and_terminate(&handle).await;
    drop(handle);
}
