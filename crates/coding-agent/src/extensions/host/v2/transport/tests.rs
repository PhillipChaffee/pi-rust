#![expect(clippy::expect_used, reason = "fixture failures must panic the test")]
#![expect(clippy::panic, reason = "unexpected peer frames must fail the fixture")]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream};

use super::support::*;
use super::*;
use crate::session_manager::SessionManager;

mod controller;

#[test]
fn scoped_handles_do_not_inherit_the_local_applications_send_constraint() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Endpoint>();
    assert_send_sync::<RequestContext>();
    assert_send_sync::<AppliedRequest>();
}

fn connect(
    application: &dyn LocalApplication,
    policy: TransportPolicy,
) -> (Connection<'_>, DuplexStream) {
    let (host, peer) = tokio::io::duplex(1024);
    let (read, write) = tokio::io::split(host);
    let control = control(policy.shutdown_grace);
    let connection = Connection::connect(
        Box::new(read),
        Box::new(write),
        policy,
        application,
        control,
        None,
    )
    .expect("connect");
    (connection, peer)
}

async fn send(peer: &mut DuplexStream, frame: Frame) {
    peer.write_all(&encode_frame(&frame).expect("encode"))
        .await
        .expect("write");
}

async fn read(peer: &mut DuplexStream) -> Frame {
    let mut prefix = [0; 4];
    peer.read_exact(&mut prefix).await.expect("prefix");
    let mut body = vec![0; u32::from_be_bytes(prefix) as usize];
    peer.read_exact(&mut body).await.expect("body");
    decode_frame(&body).expect("decode")
}

async fn handshake(peer: &mut DuplexStream) {
    send_hello(peer, "fixture").await;
    assert!(matches!(
        read(peer).await,
        Frame::Welcome {
            protocol_version: 2
        }
    ));
    send(peer, Frame::Ready).await;
}

async fn started_call(peer: &mut DuplexStream) {
    handshake(peer).await;
    let _ = read(peer).await;
}

async fn finish_call(peer: &mut DuplexStream, id: u64, value: Value) {
    send(peer, complete(id, value)).await;
    retired(peer, id).await;
}

fn signal_application(receive: watch::Receiver<bool>) -> Application {
    let receive = RefCell::new(Some(receive));
    Application {
        begin: Box::new(move |_| {
            let receive = receive.borrow_mut().take().expect("one signal");
            Box::pin(async move {
                ApplicationCompletion::Service(ServiceReply {
                    value: json!(false),
                    outcome: CallbackOutcome::Ok,
                    signal: Some(receive),
                })
            })
        }),
    }
}

fn manager() -> ManagerTransfer {
    ManagerTransfer::take(SessionManager::in_memory(Some("/cwd"), None, None).expect("manager"))
}
fn failure() -> RemoteError {
    RemoteError {
        code: "fixture_error".into(),
        message: "partial state".into(),
        stack: None,
    }
}

async fn retired(peer: &mut DuplexStream, root: u64) {
    assert!(matches!(read(peer).await,
        Frame::ScopeRetired { scope: ScopeId::Dispatch(id), reason: RetireReason::Completed } if id == call(root)));
}

async fn send_hello(peer: &mut DuplexStream, name: &str) {
    send(
        peer,
        Frame::Hello {
            protocol_version: PROTOCOL_VERSION,
            name: name.into(),
            version: "1".into(),
        },
    )
    .await;
}

async fn drive_closable_peer<P, U>(
    application: &dyn LocalApplication,
    policy: TransportPolicy,
    peer_work: P,
    user_work: U,
) -> Result<Driven<()>, TransportError>
where
    P: AsyncFnOnce(&mut Option<DuplexStream>),
    U: AsyncFnOnce(&Endpoint),
{
    let (Connection { endpoint, driver }, peer) = connect(application, policy);
    let mut peer = Some(peer);
    driver
        .drive_until(async {
            tokio::join!(peer_work(&mut peer), user_work(&endpoint));
        })
        .await
}

async fn drive_peer<P, U>(
    application: &dyn LocalApplication,
    policy: TransportPolicy,
    peer_work: P,
    user_work: U,
) -> Result<Driven<()>, TransportError>
where
    P: AsyncFnOnce(&mut DuplexStream),
    U: AsyncFnOnce(&Endpoint),
{
    drive_closable_peer(
        application,
        policy,
        async |peer| peer_work(peer.as_mut().expect("open peer")).await,
        user_work,
    )
    .await
}

async fn drive_command<P>(application: &dyn LocalApplication, command: &str, peer_work: P)
where
    P: AsyncFnOnce(&mut DuplexStream),
{
    drive_peer(
        application,
        TransportPolicy::default(),
        async |peer| {
            started_call(peer).await;
            peer_work(peer).await;
        },
        async |endpoint| {
            command_result(endpoint, command).await;
        },
    )
    .await
    .expect("drive");
}

async fn invoke_switch_continuation(peer: &mut DuplexStream) -> (CallbackAddress, Access) {
    send(
        peer,
        Frame::LifecycleCall {
            access: access(1, 1),
            request: request(1),
            action: LifecycleAction::SwitchSession {
                session_path: "/next".into(),
                with_session: Some(RegistrationId::new(1).expect("slot")),
            },
        },
    )
    .await;
    assert!(matches!(read(peer).await, Frame::GenerationAdvanced { .. }));
    let Frame::WithSessionInvoke { address, .. } = read(peer).await else {
        panic!("continuation");
    };
    let continuation = Access {
        call: call(1),
        scope: ScopeId::Continuation(address.invocation),
        generation: generation(2),
    };
    (address, continuation)
}

fn spawn_piped_child(
    program: &str,
    args: &[&str],
    extra_arg: Option<&std::path::Path>,
) -> tokio::process::Child {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args);
    if let Some(arg) = extra_arg {
        cmd.arg(arg);
    }
    cmd.stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("child")
}

async fn run_bootstrap_failure<P>(
    policy: TransportPolicy,
    peer_work: P,
) -> (
    Result<Closed, TransportError>,
    Result<Vec<(DeclarationKind, Value)>, TransportError>,
)
where
    P: AsyncFnOnce(&mut DuplexStream),
{
    let application = quiet();
    let (Connection { endpoint, driver }, mut peer) = connect(&application, policy);
    let (driver_result, declarations, ()) =
        tokio::join!(driver.run(), endpoint.declarations(), peer_work(&mut peer));
    (driver_result, declarations)
}

async fn run_pending_dispatch_failure<P>(
    command: &str,
    peer_work: P,
) -> (
    Result<Closed, TransportError>,
    Result<DispatchResult, TransportError>,
    Result<DispatchTicket, TransportError>,
)
where
    P: AsyncFnOnce(&mut DuplexStream),
{
    let application = quiet();
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (driver_result, ((), (ticket_result, after_result))) = tokio::join!(driver.run(), async {
        tokio::join!(
            async {
                started_call(&mut peer).await;
                peer_work(&mut peer).await;
            },
            async {
                let ticket = ready_command(&endpoint, command).await;
                let first = ticket.result().await;
                let second = endpoint.command("after".into(), String::new()).await;
                (first, second)
            }
        )
    });
    (driver_result, ticket_result, after_result)
}

#[tokio::test(flavor = "current_thread")]
async fn out_of_order_dispatch_results_and_stream_updates() {
    let application = quiet();
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let work = async {
        let peer_work = async {
            handshake(&mut peer).await;
            assert!(
                matches!(read(&mut peer).await, Frame::Dispatch { call: id, .. } if id == call(1))
            );
            assert!(
                matches!(read(&mut peer).await, Frame::Dispatch { call: id, .. } if id == call(2))
            );
            send(
                &mut peer,
                Frame::DispatchUpdate {
                    call: call(2),
                    value: json!({"delta":"x"}),
                },
            )
            .await;
            finish_call(&mut peer, 2, json!("second")).await;
            finish_call(&mut peer, 1, json!("first")).await;
        };
        let user = async {
            endpoint.ready().await.expect("ready");
            let first = endpoint
                .command("one".into(), String::new())
                .await
                .expect("first");
            let mut second = endpoint
                .dispatch(Dispatch::Provider {
                    provider: "p".into(),
                    request: Value::Null,
                })
                .await
                .expect("second");
            assert_eq!(second.update().await.expect("update"), json!({"delta":"x"}));
            assert_eq!(
                second.result().await.expect("second result").value,
                json!("second")
            );
            assert_eq!(
                first.result().await.expect("first result").value,
                json!("first")
            );
        };
        tokio::join!(peer_work, user);
    };
    let outcome = driver.drive_until(work).await.expect("drive");
    assert!(outcome.closed.reaped);
}

#[tokio::test(flavor = "current_thread")]
async fn non_send_application_reenters_retiring_child_through_live_request_only() {
    let count = Rc::new(Cell::new(0));
    let retained = Rc::new(RefCell::new(None::<RequestContext>));
    let count_in_app = count.clone();
    let retained_in_app = retained.clone();
    let application = Application {
        begin: Box::new(move |request| {
            let count = count_in_app.clone();
            let retained = retained_in_app.clone();
            Box::pin(async move {
                let ApplicationRequest::Lifecycle { context, .. } = request else {
                    panic!("lifecycle");
                };
                context.endpoint.retire();
                assert!(matches!(
                    context
                        .endpoint
                        .command("ordinary".into(), String::new())
                        .await,
                    Err(TransportError::Retiring)
                ));
                *retained.borrow_mut() = Some(context.clone());
                count.set(count.get() + 1);
                let nested = context
                    .event("session_start".into(), Value::Null)
                    .await
                    .expect("nested");
                nested.result().await.expect("nested result");
                ApplicationCompletion::Lifecycle(Ok(LifecycleValue::Unit))
            })
        }),
    };
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let work = async {
        let peer_work = async {
            started_call(&mut peer).await;
            send(
                &mut peer,
                Frame::LifecycleCall {
                    access: access(1, 1),
                    request: request(1),
                    action: LifecycleAction::WaitForIdle,
                },
            )
            .await;
            assert!(
                matches!(read(&mut peer).await, Frame::Dispatch { call: id, operation: Dispatch::Event { .. }, .. } if id == call(2))
            );
            finish_call(&mut peer, 2, Value::Null).await;
            assert!(
                matches!(read(&mut peer).await, Frame::LifecycleResult { owner: key, value: LifecycleValue::Unit } if key == owner(1, 1))
            );
            finish_call(&mut peer, 1, Value::Null).await;
        };
        let user = async {
            command_result(&endpoint, "replace").await;
            assert_eq!(count.get(), 1);
        };
        tokio::join!(peer_work, user);
    };
    driver.drive_until(work).await.expect("drive");
    let expired = retained.borrow_mut().take().expect("retained");
    assert!(matches!(
        expired.event("late".into(), Value::Null).await,
        Err(TransportError::Closed | TransportError::Cancelled)
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn denied_ordinary_lifecycle_request_is_exactly_correlated_and_not_dispatched() {
    let calls = Rc::new(Cell::new(0));
    let in_app = calls.clone();
    let application = Application {
        begin: Box::new(move |_| {
            in_app.set(in_app.get() + 1);
            Box::pin(std::future::pending())
        }),
    };
    drive_peer(
        &application,
        TransportPolicy::default(),
        async |peer| {
            started_call(peer).await;
            send(
                peer,
                Frame::LifecycleCall {
                    access: access(1, 1),
                    request: request(1),
                    action: LifecycleAction::WaitForIdle,
                },
            )
            .await;
            assert!(matches!(
                read(peer).await,
                Frame::LifecycleError { owner: key, error }
                    if key == owner(1, 1) && error.code == "command_context_required"
            ));
            finish_call(peer, 1, Value::Null).await;
        },
        async |endpoint| {
            endpoint.ready().await.expect("ready");
            endpoint
                .dispatch(Dispatch::Event {
                    channel: "event".into(),
                    payload: Value::Null,
                })
                .await
                .expect("event")
                .result()
                .await
                .expect("result");
        },
    )
    .await
    .expect("drive");
    assert_eq!(calls.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn denied_message_does_not_query_or_construct_application_handler() {
    struct ObservedMessages(Cell<usize>);
    impl LocalApplication for ObservedMessages {
        fn begin(&self, _: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion> {
            panic!("denied request must not start");
        }

        fn messages(&self) -> Option<&dyn LocalMessageApplication> {
            self.0.set(self.0.get() + 1);
            Some(self)
        }
    }
    impl LocalMessageApplication for ObservedMessages {
        fn begin_message(
            &self,
            _: RequestContext,
            _: AwaitedMessage,
        ) -> LocalFuture<'_, CallbackOutcome> {
            panic!("denied message must not construct handler");
        }
    }
    let application = ObservedMessages(Cell::new(0));
    drive_command(&application, "message", async |peer| {
        send(
            peer,
            Frame::MessageCall {
                access: access(1, 1),
                request: request(1),
                message: AwaitedMessage::User {
                    content: pi_ai::types::UserContent::Text("denied".into()),
                    options: None,
                },
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::MessageComplete { owner: key, outcome: CallbackOutcome::Error(error) }
                if key == owner(1, 1) && error.code == "continuation_required"
        ));
        finish_call(peer, 1, Value::Null).await;
    })
    .await;
    assert_eq!(application.0.get(), 0);
}

#[test]
fn capacity_rejection_does_not_start_message_application() {
    let application = quiet();
    let policy = TransportPolicy {
        jobs: 0,
        ..TransportPolicy::default()
    };
    let (Connection { mut driver, .. }, _peer) = connect(&application, policy);
    let started = Cell::new(false);
    let charge = driver.state.budget.reserve(1024).expect("charge");
    let result = driver.begin(
        owner(1, 1),
        access(1, 1),
        state::RequestKind::Message,
        None,
        None,
        || {
            started.set(true);
            panic!("capacity rejection must precede application start");
        },
        charge,
    );
    assert_eq!(result, Err(TransportError::Capacity));
    assert!(!started.get());
    assert!(driver.state.requests.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn absent_message_capability_returns_correlated_unsupported_outcome() {
    assert!(
        application::NativeApplication {
            connection: Arc::new(())
        }
        .messages()
        .is_none()
    );
    let application = Application {
        begin: Box::new(|request| {
            Box::pin(async move {
                let ApplicationRequest::Lifecycle { context, .. } = request else {
                    panic!("unexpected service");
                };
                let applied = context.applied().await.expect("applied");
                assert_eq!(
                    applied
                        .with_session(snapshot("/cwd"))
                        .await
                        .expect("continuation"),
                    CallbackOutcome::Ok
                );
                ApplicationCompletion::Lifecycle(Err(failure()))
            })
        }),
    };
    drive_command(&application, "message", async |peer| {
        let (address, access) = invoke_switch_continuation(peer).await;
        send(
            peer,
            Frame::MessageCall {
                access,
                request: request(2),
                message: AwaitedMessage::User {
                    content: pi_ai::types::UserContent::Text("unsupported".into()),
                    options: None,
                },
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::MessageComplete { owner: key, outcome: CallbackOutcome::Error(error) }
                if key.scope == access.scope
                    && key.request == request(2)
                    && error.code == "unsupported_inactive_slice"
        ));
        send(
            peer,
            Frame::WithSessionComplete {
                address,
                outcome: CallbackOutcome::Ok,
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::ScopeRetired { scope, .. } if scope == access.scope
        ));
        assert!(matches!(
            read(peer).await,
            Frame::LifecycleError { owner: key, .. } if key == owner(1, 1)
        ));
        finish_call(peer, 1, Value::Null).await;
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn setup_error_returns_manager_before_lifecycle_error() {
    let returned = Rc::new(Cell::new(false));
    let returned_in_app = returned.clone();
    let application = Application {
        begin: Box::new(move |request| {
            let returned = returned_in_app.clone();
            Box::pin(async move {
                let ApplicationRequest::Lifecycle { context, .. } = request else {
                    panic!("lifecycle");
                };
                let fresh = context.applied().await.expect("applied");
                let original = manager();
                let setup = fresh
                    .setup(original.clone())
                    .await
                    .expect("manager returned on error");
                assert_eq!(setup.manager, original);
                assert_eq!(setup.outcome, CallbackOutcome::Error(failure()));
                returned.set(true);
                ApplicationCompletion::Lifecycle(Err(failure()))
            })
        }),
    };
    drive_command(&application, "replace", async |peer| {
        send(
            peer,
            Frame::LifecycleCall {
                access: access(1, 1),
                request: request(1),
                action: LifecycleAction::NewSession {
                    parent_session: None,
                    setup: Some(RegistrationId::new(1).expect("slot")),
                    with_session: None,
                },
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::GenerationAdvanced { previous, current }
                if previous == generation(1) && current == generation(2)
        ));
        let Frame::SetupInvoke { address, manager } = read(peer).await else {
            panic!("setup");
        };
        send(
            peer,
            Frame::SetupComplete {
                address,
                manager,
                outcome: CallbackOutcome::Error(failure()),
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::LifecycleError { owner: key, .. } if key == owner(1, 1)
        ));
        finish_call(peer, 1, Value::Null).await;
    })
    .await;
    assert!(returned.get());
}

#[tokio::test(flavor = "current_thread")]
async fn fresh_continuation_dispatches_awaited_message_and_returns_callback_error() {
    let application = MessageApplication {
        application: Application {
            begin: Box::new(|request| {
                Box::pin(async move {
                    match request {
                        ApplicationRequest::Lifecycle { context, .. } => {
                            let fresh = context.applied().await.expect("applied");
                            let outcome = fresh
                                .with_session(snapshot("/cwd"))
                                .await
                                .expect("callback returned");
                            assert_eq!(outcome, CallbackOutcome::Error(failure()));
                            ApplicationCompletion::Lifecycle(Err(failure()))
                        }
                        ApplicationRequest::Service { .. } => panic!("unexpected service"),
                    }
                })
            }),
        },
        message: Box::new(|context, message| {
            assert_eq!(context.access().generation, generation(2));
            let AwaitedMessage::User { content, options } = message else {
                panic!("expected user message");
            };
            assert!(matches!(content, pi_ai::types::UserContent::Text(text) if text == "hello"));
            let options = options.expect("message options");
            assert_eq!(
                options.deliver_as,
                Some(super::super::frame::UserDelivery::FollowUp)
            );
            assert_eq!(options.expand_prompt_templates, Some(false));
            Box::pin(async { CallbackOutcome::Ok })
        }),
    };
    drive_command(&application, "switch", async |peer| {
        let (address, continuation) = invoke_switch_continuation(peer).await;
        send(
            peer,
            Frame::MessageCall {
                access: continuation,
                request: request(2),
                message: AwaitedMessage::User {
                    content: pi_ai::types::UserContent::Text("hello".into()),
                    options: Some(super::super::frame::SendUserMessageOptions {
                        deliver_as: Some(super::super::frame::UserDelivery::FollowUp),
                        expand_prompt_templates: Some(false),
                    }),
                },
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::MessageComplete { owner: key, outcome: CallbackOutcome::Ok }
                if key.scope == continuation.scope && key.request == request(2)
        ));
        send(
            peer,
            Frame::WithSessionComplete {
                address,
                outcome: CallbackOutcome::Error(failure()),
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::ScopeRetired { scope, reason: RetireReason::Completed }
                if scope == continuation.scope
        ));
        assert!(matches!(
            read(peer).await,
            Frame::LifecycleError { owner: key, .. } if key == owner(1, 1)
        ));
        finish_call(peer, 1, Value::Null).await;
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_interrupts_hung_application_without_callback_deadline() {
    struct DropFlag(Rc<Cell<bool>>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let (started, receive) = oneshot::channel();
    let started = RefCell::new(Some(started));
    let dropped = Rc::new(Cell::new(false));
    let dropped_in_app = dropped.clone();
    let application = Application {
        begin: Box::new(move |_| {
            let started = started.borrow_mut().take().expect("one hung request");
            let flag = DropFlag(dropped_in_app.clone());
            Box::pin(async move {
                let _flag = flag;
                let _ = started.send(());
                std::future::pending().await
            })
        }),
    };
    drive_peer(
        &application,
        TransportPolicy::default(),
        async |peer| {
            started_call(peer).await;
            send(
                peer,
                Frame::ServiceCall {
                    access: access(1, 1),
                    request: request(1),
                    service: Service::Context,
                    method: "get_cwd".into(),
                    params: None,
                },
            )
            .await;
            assert!(matches!(
                read(peer).await,
                Frame::CancelScope { scope } if scope == ScopeId::Dispatch(call(1))
            ));
            assert!(matches!(
                read(peer).await,
                Frame::ScopeRetired {
                    reason: RetireReason::Cancelled,
                    ..
                }
            ));
        },
        async |endpoint| {
            let ticket = ready_command(endpoint, "hang").await;
            receive.await.expect("started");
            ticket.cancel();
            assert!(matches!(
                ticket.result().await,
                Err(TransportError::Cancelled)
            ));
        },
    )
    .await
    .expect("drive");
    assert!(dropped.get(), "cancelled hung application must be dropped");
}

#[tokio::test(flavor = "current_thread")]
async fn signals_are_dropped_before_root_compaction() {
    let (signal, receive) = watch::channel(false);
    let application = signal_application(receive);
    drive_command(&application, "signals", async |peer| {
        send(
            peer,
            Frame::ServiceCall {
                access: access(1, 1),
                request: request(1),
                service: Service::Context,
                method: "get_signal".into(),
                params: None,
            },
        )
        .await;
        assert!(matches!(read(peer).await, Frame::ServiceComplete { .. }));
        signal.send(true).expect("signal live");
        assert!(matches!(
            read(peer).await,
            Frame::Signal { access: captured, request: id, aborted: true }
                if captured == access(1, 1) && id == request(1)
        ));
        finish_call(peer, 1, Value::Null).await;
        assert_eq!(signal.receiver_count(), 0);
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn closed_roots_compact_without_resetting_call_ids() {
    let application = quiet();
    let policy = TransportPolicy {
        metadata: 2,
        ..TransportPolicy::default()
    };
    let (Connection { endpoint, driver }, mut peer) = connect(&application, policy);
    driver.drive_until(async {
        tokio::join!(async {
            handshake(&mut peer).await;
            for id in 1..=20 {
                assert!(matches!(read(&mut peer).await, Frame::Dispatch { call: key, .. } if key == call(id)));
                finish_call(&mut peer, id, json!(id)).await;
            }
        }, async {
            endpoint.ready().await.expect("ready");
            for id in 1..=20 {
                let result = endpoint.command("repeat".into(), String::new()).await.expect("command").result().await.expect("result");
                assert_eq!(result.value, json!(id));
            }
        });
    }).await.expect("drive");
}

#[tokio::test(flavor = "current_thread")]
async fn strict_partial_eof_is_not_an_empty_connection_close() {
    let application = quiet();
    let (Connection { driver, .. }, mut peer) = connect(&application, TransportPolicy::default());
    let peer_work = async {
        peer.write_all(&[0, 0]).await.expect("prefix");
        peer.shutdown().await.expect("EOF");
    };
    let (result, ()) = tokio::join!(driver.run(), peer_work);
    assert!(
        matches!(result, Err(TransportError::Protocol(message)) if message.contains("truncated"))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn writer_backpressure_does_not_block_shutdown_or_full_queue() {
    let application = quiet();
    let policy = TransportPolicy {
        queued_intents: 1,
        shutdown_grace: Duration::from_millis(50),
        ..TransportPolicy::default()
    };
    let (Connection { endpoint, driver }, mut peer) = connect(&application, policy);
    let (blocked, receive) = oneshot::channel();
    let work = async {
        tokio::join!(
            async {
                handshake(&mut peer).await;
                blocked.send(()).expect("ready");
                std::future::pending::<()>().await;
            },
            async {
                receive.await.expect("handshake");
                endpoint.ready().await.expect("ready");
                let _ticket = endpoint
                    .command("x".repeat(8192), String::new())
                    .await
                    .expect("admitted");
                endpoint.shutdown();
            }
        );
    };
    let result = tokio::time::timeout(Duration::from_secs(1), driver.drive_until(work))
        .await
        .expect("bounded shutdown");
    assert!(matches!(result, Err(TransportError::Closed)));
}

#[tokio::test(flavor = "current_thread")]
async fn byte_quota_rejects_intents_before_enqueue() {
    let application = quiet();
    let policy = TransportPolicy {
        bytes: 2048,
        ..TransportPolicy::default()
    };
    let (Connection { endpoint, driver }, _peer) = connect(&application, policy);
    assert!(matches!(
        endpoint.command("x".repeat(100), String::new()).await,
        Err(TransportError::Capacity)
    ));
    drop(driver);
}

#[tokio::test(flavor = "current_thread")]
async fn dense_wire_nodes_exhaust_budget_before_schema_decode() {
    let mut payload = vec![0x99, 0x10, 0x00];
    payload.resize(4099, 0xf6);
    let mut wire = u32::try_from(payload.len())
        .expect("length")
        .to_be_bytes()
        .to_vec();
    wire.extend_from_slice(&payload);
    let budget = Budget(Arc::new(Semaphore::new(64 * 1024)));
    let mut reader = io::Reader::new(
        Box::new(std::io::Cursor::new(wire)),
        pi_protocol::DEFAULT_MAX_FRAME_LENGTH,
        budget,
    );
    assert!(matches!(reader.next().await, Err(TransportError::Capacity)));
}

#[tokio::test(flavor = "current_thread")]
async fn successful_drive_delivers_one_shutdown_before_eof() {
    let application = quiet();
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (result, ()) = tokio::join!(driver.drive_until(endpoint.ready()), async {
        handshake(&mut peer).await;
        assert!(matches!(read(&mut peer).await, Frame::Shutdown));
        assert_eq!(peer.read(&mut [0]).await.expect("EOF"), 0);
    });
    assert!(result.expect("driver").output.is_ok());
}

#[tokio::test(flavor = "current_thread")]
async fn explicit_shutdown_delivers_one_shutdown_before_eof() {
    let application = quiet();
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (result, ()) = tokio::join!(driver.run(), async {
        handshake(&mut peer).await;
        endpoint.ready().await.expect("ready");
        endpoint.shutdown();
        assert!(matches!(read(&mut peer).await, Frame::Shutdown));
        assert_eq!(peer.read(&mut [0]).await.expect("EOF"), 0);
    });
    assert!(result.expect("driver").reaped);
}

#[tokio::test(flavor = "current_thread")]
async fn piped_stderr_is_rejected_instead_of_silently_discarded() {
    let application = quiet();
    let child = spawn_piped_child("sh", &["-c", "printf diagnostic >&2"], None);
    assert!(matches!(
        Connection::host(child, TransportPolicy::default(), &application),
        Err(TransportError::Io(message)) if message.contains("inherit stderr")
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn piped_stderr_rejection_supervises_and_reaps_lingering_child() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let pid_file = dir.path().join("pid");
    let application = quiet();
    let child = spawn_piped_child(
        "python3",
        &[
            "-c",
            "import os, signal, sys, time; from pathlib import Path; p = Path(sys.argv[1]); tmp = p.with_suffix('.tmp'); tmp.write_text(str(os.getpid())); tmp.replace(p); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
        ],
        Some(&pid_file),
    );
    let pid = read_pid_file(&pid_file).await;
    let policy = TransportPolicy {
        shutdown_grace: Duration::from_millis(200),
        ..TransportPolicy::default()
    };
    assert!(matches!(
        Connection::host(child, policy, &application),
        Err(TransportError::Io(message)) if message.contains("inherit stderr")
    ));
    wait_for_pid_reaped(pid).await;
}

#[tokio::test(flavor = "current_thread")]
async fn bootstrap_failures_preserve_version_protocol_io_and_capacity_causes() {
    let (driver_result, declarations) =
        run_bootstrap_failure(TransportPolicy::default(), async |peer| {
            peer.write_all(&raw_frame(&json!({
                "type": "hello",
                "protocol_version": 1,
                "name": "wrong-version",
                "version": "1",
            })))
            .await
            .expect("wrong-version bytes");
            peer.flush().await.expect("flush");
        })
        .await;
    assert!(matches!(
        declarations,
        Err(TransportError::Protocol(ref message))
            if message.contains("v2 requires exact protocol_version 2")
    ));
    assert!(matches!(
        driver_result,
        Err(TransportError::Protocol(ref message))
            if message.contains("v2 requires exact protocol_version 2")
    ));

    let (driver_result, declarations) =
        run_bootstrap_failure(TransportPolicy::default(), async |peer| {
            peer.write_all(&[0, 0, 0, 1, 0xff])
                .await
                .expect("malformed bytes");
            peer.flush().await.expect("flush");
        })
        .await;
    assert!(matches!(
        declarations,
        Err(TransportError::Protocol(ref message)) if !message.contains("protocol_version")
    ));
    assert!(matches!(
        driver_result,
        Err(TransportError::Protocol(ref message)) if !message.contains("protocol_version")
    ));

    let (driver_result, declarations) =
        run_bootstrap_failure(TransportPolicy::default(), async |peer| {
            send_hello(peer, "eof").await;
            let _ = read(peer).await;
            peer.shutdown().await.expect("eof");
        })
        .await;
    assert!(matches!(
        declarations,
        Err(TransportError::Io(ref message)) if message.contains("EOF")
    ));
    assert!(matches!(driver_result, Err(TransportError::Io(_))));

    let policy = TransportPolicy {
        declarations: 1,
        ..TransportPolicy::default()
    };
    let (driver_result, declarations) = run_bootstrap_failure(policy, async |peer| {
        send_hello(peer, "capacity").await;
        let _ = read(peer).await;
        for _ in 0..2 {
            send(
                peer,
                Frame::Declaration {
                    kind: DeclarationKind::Event,
                    value: json!("session_start"),
                },
            )
            .await;
        }
    })
    .await;
    assert_eq!(declarations, Err(TransportError::Capacity));
    assert_eq!(driver_result, Err(TransportError::Capacity));
}

#[tokio::test(flavor = "current_thread")]
async fn pending_dispatch_retains_actual_transport_cause_instead_of_closed() {
    let (driver_result, ticket_result, after_result) =
        run_pending_dispatch_failure("boom", async |peer| {
            peer.write_all(&[0, 0, 0, 1, 0xff])
                .await
                .expect("malformed");
            peer.flush().await.expect("flush");
        })
        .await;
    assert!(matches!(ticket_result, Err(TransportError::Protocol(_))));
    assert!(matches!(after_result, Err(TransportError::Protocol(_))));
    assert!(matches!(driver_result, Err(TransportError::Protocol(_))));

    let (driver_result, ticket_result, after_result) =
        run_pending_dispatch_failure("eof", async |peer| {
            peer.shutdown().await.expect("eof");
        })
        .await;
    assert!(matches!(
        ticket_result,
        Err(TransportError::Io(ref message)) if message.contains("EOF")
    ));
    assert!(matches!(
        after_result,
        Err(TransportError::Io(ref message)) if message.contains("EOF")
    ));
    assert!(matches!(driver_result, Err(TransportError::Io(_))));
}

#[tokio::test(flavor = "current_thread")]
async fn already_aborted_signals_publish_once_then_watch_changes() {
    for initially_true in [true, false] {
        let (signal, mut receive) = watch::channel(initially_true);
        if !initially_true {
            signal.send(true).expect("abort");
            assert!(*receive.borrow_and_update());
        }
        let application = signal_application(receive);
        let (Connection { endpoint, driver }, mut peer) =
            connect(&application, TransportPolicy::default());
        driver
            .drive_until(async {
                tokio::join!(
                    async {
                        handshake(&mut peer).await;
                        assert!(matches!(read(&mut peer).await, Frame::Dispatch { .. }));
                        send(
                            &mut peer,
                            Frame::ServiceCall {
                                access: access(1, 1),
                                request: request(1),
                                service: Service::Context,
                                method: "get_signal".into(),
                                params: None,
                            },
                        )
                        .await;
                        assert!(matches!(
                            read(&mut peer).await,
                            Frame::ServiceComplete { .. }
                        ));
                        assert!(matches!(
                            read(&mut peer).await,
                            Frame::Signal { aborted: true, .. }
                        ));
                        signal.send(false).expect("change");
                        assert!(matches!(
                            read(&mut peer).await,
                            Frame::Signal { aborted: false, .. }
                        ));
                        finish_call(&mut peer, 1, Value::Null).await;
                    },
                    async {
                        endpoint
                            .command("signal".into(), String::new())
                            .await
                            .expect("command")
                            .result()
                            .await
                            .expect("result");
                    }
                );
            })
            .await
            .expect("drive");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn forged_callback_owner_fails_closed() {
    let application = Application {
        begin: Box::new(|request| {
            Box::pin(async move {
                let ApplicationRequest::Lifecycle { context, .. } = request else {
                    panic!("lifecycle");
                };
                let fresh = context.applied().await.expect("applied");
                let _ = fresh.setup(manager()).await;
                ApplicationCompletion::Lifecycle(Err(failure()))
            })
        }),
    };
    let result = drive_peer(
        &application,
        TransportPolicy::default(),
        async |peer| {
            started_call(peer).await;
            send(
                peer,
                Frame::LifecycleCall {
                    access: access(1, 1),
                    request: request(1),
                    action: LifecycleAction::NewSession {
                        parent_session: None,
                        setup: Some(RegistrationId::new(1).expect("slot")),
                        with_session: None,
                    },
                },
            )
            .await;
            let _ = read(peer).await;
            let Frame::SetupInvoke {
                mut address,
                manager,
            } = read(peer).await
            else {
                panic!("setup");
            };
            address.owner.request = request(2);
            send(
                peer,
                Frame::SetupComplete {
                    address,
                    manager,
                    outcome: CallbackOutcome::Ok,
                },
            )
            .await;
            std::future::pending::<()>().await;
        },
        async |endpoint| {
            let _ = ready_command(endpoint, "replace").await.result().await;
            std::future::pending::<()>().await;
        },
    )
    .await;
    assert!(matches!(result, Err(TransportError::Protocol(_))));
}

#[tokio::test(flavor = "current_thread")]
async fn one_live_chain_cannot_evade_retained_metadata_quota() {
    let application = Application {
        begin: Box::new(|_| {
            Box::pin(async {
                ApplicationCompletion::Service(ServiceReply {
                    value: Value::Null,
                    outcome: CallbackOutcome::Ok,
                    signal: None,
                })
            })
        }),
    };
    let policy = TransportPolicy {
        metadata: 3,
        ..TransportPolicy::default()
    };
    let result = drive_peer(
        &application,
        policy,
        async |peer| {
            started_call(peer).await;
            for id in 1..=2 {
                send(
                    peer,
                    Frame::ServiceCall {
                        access: access(1, 1),
                        request: request(id),
                        service: Service::Context,
                        method: "get_cwd".into(),
                        params: None,
                    },
                )
                .await;
                assert!(
                    matches!(read(peer).await, Frame::ServiceComplete { owner: key, .. } if key.request == request(id))
                );
            }
            send(
                peer,
                Frame::ServiceCall {
                    access: access(1, 1),
                    request: request(3),
                    service: Service::Context,
                    method: "get_cwd".into(),
                    params: None,
                },
            )
            .await;
            std::future::pending::<()>().await;
        },
        async |endpoint| {
            let _ = ready_command(endpoint, "metadata").await.result().await;
            std::future::pending::<()>().await;
        },
    )
    .await;
    assert!(matches!(result, Err(TransportError::Capacity)));
}

#[tokio::test(flavor = "current_thread")]
async fn replay_after_compaction_is_rejected() {
    let application = quiet();
    let result = drive_peer(
        &application,
        TransportPolicy::default(),
        async |peer| {
            started_call(peer).await;
            finish_call(peer, 1, Value::Null).await;
            send(peer, complete(1, Value::Null)).await;
            std::future::pending::<()>().await;
        },
        async |endpoint| {
            command_result(endpoint, "replay").await;
            std::future::pending::<()>().await;
        },
    )
    .await;
    assert!(matches!(result, Err(TransportError::Protocol(_))));
}

#[tokio::test(flavor = "current_thread")]
async fn retirement_rejects_queued_ordinary_work_before_wire_admission() {
    let application = quiet();
    let (
        Connection {
            endpoint,
            mut driver,
        },
        _peer,
    ) = connect(&application, TransportPolicy::default());
    let (reply, result) = oneshot::channel();
    endpoint
        .enqueue(
            Intent::Dispatch {
                operation: Dispatch::Command {
                    name: "late".into(),
                    args: String::new(),
                },
                capability: None,
                target: None,
                reply,
            },
            endpoint.budget.reserve(1024).expect("charge"),
        )
        .expect("enqueue");
    endpoint.retire();
    let intent = driver.intents.try_recv().expect("queued");
    driver.intent(intent.value).expect("local rejection");
    assert!(matches!(
        result.await.expect("reply"),
        Err(TransportError::Retiring)
    ));
    assert_eq!(driver.state.calls_issued, 0);
    assert!(!driver.writer.pending());
}

#[tokio::test(flavor = "current_thread")]
async fn completed_request_handle_cannot_dispatch_while_its_root_is_live() {
    let retained = Rc::new(RefCell::new(None::<RequestContext>));
    let retained_in_app = retained.clone();
    let application = Application {
        begin: Box::new(move |request| {
            let ApplicationRequest::Service { context, .. } = request else {
                panic!("service");
            };
            *retained_in_app.borrow_mut() = Some(context);
            Box::pin(async {
                ApplicationCompletion::Service(ServiceReply {
                    value: Value::Null,
                    outcome: CallbackOutcome::Ok,
                    signal: None,
                })
            })
        }),
    };
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (settled, receive) = oneshot::channel();
    let (checked, check) = oneshot::channel();
    driver
        .drive_until(async {
            tokio::join!(
                async {
                    started_call(&mut peer).await;
                    send(
                        &mut peer,
                        Frame::ServiceCall {
                            access: access(1, 1),
                            request: request(1),
                            service: Service::Context,
                            method: "get_cwd".into(),
                            params: None,
                        },
                    )
                    .await;
                    assert!(matches!(
                        read(&mut peer).await,
                        Frame::ServiceComplete { .. }
                    ));
                    settled.send(()).expect("settled");
                    check.await.expect("checked");
                    finish_call(&mut peer, 1, Value::Null).await;
                },
                async {
                    endpoint.ready().await.expect("ready");
                    let ticket = endpoint
                        .command("live".into(), String::new())
                        .await
                        .expect("command");
                    receive.await.expect("service");
                    let context = retained.borrow_mut().take().expect("retained");
                    assert!(matches!(
                        context.event("late".into(), Value::Null).await,
                        Err(TransportError::Cancelled)
                    ));
                    checked.send(()).expect("checked");
                    ticket.result().await.expect("result");
                }
            );
        })
        .await
        .expect("drive");
}

#[tokio::test(flavor = "current_thread")]
async fn declarations_are_delivered_with_bounded_storage() {
    let application = quiet();
    drive_peer(
        &application,
        TransportPolicy::default(),
        async |peer| {
            send_hello(peer, "declarations").await;
            let _ = read(peer).await;
            send(
                peer,
                Frame::Declaration {
                    kind: DeclarationKind::Event,
                    value: json!("session_start"),
                },
            )
            .await;
            send(peer, Frame::Ready).await;
        },
        async |endpoint| {
            let declarations = endpoint.declarations().await.expect("declarations");
            assert_eq!(
                declarations,
                vec![(DeclarationKind::Event, json!("session_start"))]
            );
        },
    )
    .await
    .expect("drive");
}

#[tokio::test(flavor = "current_thread")]
async fn full_intent_queue_cannot_suppress_out_of_band_shutdown() {
    let application = quiet();
    let policy = TransportPolicy {
        queued_intents: 1,
        ..TransportPolicy::default()
    };
    let (Connection { endpoint, driver }, _peer) = connect(&application, policy);
    let (reply, receive) = oneshot::channel();
    endpoint
        .enqueue(
            Intent::Dispatch {
                operation: Dispatch::Command {
                    name: "queued".into(),
                    args: String::new(),
                },
                capability: None,
                target: None,
                reply,
            },
            endpoint.budget.reserve(1024).expect("charge"),
        )
        .expect("fill queue");
    assert_eq!(endpoint.sender.capacity(), 0);
    endpoint.shutdown();
    assert!(driver.run().await.expect("closed").reaped);
    assert!(receive.await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn generation_advance_denies_fresh_old_scope_work_but_allows_recorded_settlement() {
    let (release, pending) = oneshot::channel();
    let pending = Rc::new(RefCell::new(Some(pending)));
    let application = Application {
        begin: Box::new(move |request| {
            let ApplicationRequest::Lifecycle { context, action } = request else {
                panic!("lifecycle");
            };
            let pending = if matches!(action, LifecycleAction::WaitForIdle) {
                pending.borrow_mut().take()
            } else {
                None
            };
            Box::pin(async move {
                if let Some(pending) = pending {
                    pending.await.expect("release");
                    ApplicationCompletion::Lifecycle(Ok(LifecycleValue::Unit))
                } else {
                    let _ = context.applied().await.expect("applied");
                    ApplicationCompletion::Lifecycle(Ok(LifecycleValue::Replacement {
                        cancelled: false,
                    }))
                }
            })
        }),
    };
    drive_command(&application, "replace", async |peer| {
        send(
            peer,
            Frame::LifecycleCall {
                access: access(1, 1),
                request: request(1),
                action: LifecycleAction::WaitForIdle,
            },
        )
        .await;
        send(
            peer,
            Frame::LifecycleCall {
                access: access(1, 1),
                request: request(2),
                action: LifecycleAction::NewSession {
                    parent_session: None,
                    setup: None,
                    with_session: None,
                },
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::GenerationAdvanced { current, .. } if current == generation(2)
        ));
        assert!(matches!(
            read(peer).await,
            Frame::LifecycleResult { owner: key, .. } if key == owner(1, 2)
        ));
        send(
            peer,
            Frame::ServiceCall {
                access: access(1, 1),
                request: request(3),
                service: Service::Context,
                method: "get_cwd".into(),
                params: None,
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::ServiceComplete { owner: key, outcome: CallbackOutcome::Error(error), .. }
                if key == owner(1, 3) && error.code == "stale_context"
        ));
        release.send(()).expect("release");
        assert!(matches!(
            read(peer).await,
            Frame::LifecycleResult { owner: key, .. } if key == owner(1, 1)
        ));
        finish_call(peer, 1, Value::Null).await;
    })
    .await;
}

async fn send_new_session_and_expect_generation(
    peer: &mut DuplexStream,
    call_id: u64,
    req_id: u64,
    epoch: u64,
) {
    send(
        peer,
        Frame::LifecycleCall {
            access: access(call_id, epoch),
            request: request(req_id),
            action: LifecycleAction::NewSession {
                parent_session: None,
                setup: None,
                with_session: None,
            },
        },
    )
    .await;
    assert!(matches!(
        read(peer).await,
        Frame::GenerationAdvanced { previous, current }
            if previous == generation(epoch) && current == generation(epoch + 1)
    ));
}

fn stale_epoch_probe_app(
    first_applied: oneshot::Sender<()>,
    second_applied: oneshot::Sender<()>,
    release_first: oneshot::Receiver<()>,
    checks: Rc<RefCell<Vec<&'static str>>>,
) -> Application {
    let first_applied = RefCell::new(Some(first_applied));
    let second_applied = RefCell::new(Some(second_applied));
    let release_first = RefCell::new(Some(release_first));
    Application {
        begin: Box::new(move |request| match request {
            ApplicationRequest::Lifecycle { context, .. } => {
                let first_release = release_first.borrow_mut().take();
                let first_done = first_applied.borrow_mut().take();
                let second_done = if first_release.is_none() {
                    second_applied.borrow_mut().take()
                } else {
                    None
                };
                let checks = Rc::clone(&checks);
                Box::pin(async move {
                    if let Some(release) = first_release {
                        let applied_1 = context.applied().await.expect("first applied");
                        let applied_2 = context.applied().await.expect("idempotent applied");
                        assert_eq!(applied_1.generation, applied_2.generation);
                        assert!(matches!(
                            applied_1
                                .setup(manager())
                                .await
                                .expect("no-op setup")
                                .outcome,
                            CallbackOutcome::Ok
                        ));
                        assert!(matches!(
                            applied_1
                                .with_session(snapshot("/cwd"))
                                .await
                                .expect("no-op continuation"),
                            CallbackOutcome::Ok
                        ));
                        checks.borrow_mut().push("applied_and_absent_callbacks");
                        if let Some(done) = first_done {
                            let _ = done.send(());
                        }
                        release.await.expect("release first");
                        assert_eq!(
                            applied_1.setup(manager()).await.expect_err("stale setup"),
                            TransportError::OwnershipInterrupted
                        );
                        assert_eq!(
                            applied_1
                                .with_session(snapshot("/cwd"))
                                .await
                                .expect_err("stale continuation"),
                            TransportError::OwnershipInterrupted
                        );
                        checks.borrow_mut().push("stale_callbacks_interrupted");
                    } else {
                        assert_eq!(
                            context.applied().await.expect("second").generation,
                            generation(3)
                        );
                        if let Some(done) = second_done {
                            let _ = done.send(());
                        }
                    }
                    ApplicationCompletion::Lifecycle(Ok(LifecycleValue::Replacement {
                        cancelled: false,
                    }))
                })
            }
            ApplicationRequest::Service { context, .. } => {
                let checks = Rc::clone(&checks);
                Box::pin(async move {
                    assert_eq!(
                        context.applied().await.err(),
                        Some(TransportError::Cancelled)
                    );
                    checks.borrow_mut().push("service_applied_cancelled");
                    ApplicationCompletion::Service(ServiceReply {
                        value: Value::Null,
                        outcome: CallbackOutcome::Ok,
                        signal: None,
                    })
                })
            }
        }),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn state_machine_handles_applied_idempotency_absent_callbacks_and_stale_epochs() {
    let (first_applied_tx, first_applied_rx) = oneshot::channel::<()>();
    let (second_applied_tx, second_applied_rx) = oneshot::channel::<()>();
    let (release_first_tx, release_first_rx) = oneshot::channel::<()>();
    let checks = Rc::new(RefCell::new(Vec::<&'static str>::new()));
    let application = stale_epoch_probe_app(
        first_applied_tx,
        second_applied_tx,
        release_first_rx,
        Rc::clone(&checks),
    );

    drive_peer(
        &application,
        TransportPolicy::default(),
        async |peer| {
            started_call(peer).await;
            let (_, outcome) = service_roundtrip(peer, 1, 1, Service::Context, "cwd").await;
            assert!(matches!(outcome, CallbackOutcome::Ok));
            send_new_session_and_expect_generation(peer, 1, 2, 1).await;
            assert!(matches!(
                read(peer).await,
                Frame::Dispatch { call: c, generation: g, .. }
                    if c == call(2) && g == generation(2)
            ));
            send_new_session_and_expect_generation(peer, 2, 3, 2).await;
            assert!(
                matches!(read(peer).await, Frame::LifecycleResult { owner: key, .. } if key == owner(2, 3))
            );
            finish_call(peer, 2, Value::Null).await;
            second_applied_rx.await.expect("second applied");
            release_first_tx.send(()).expect("release first");
            assert!(
                matches!(read(peer).await, Frame::LifecycleResult { owner: key, .. } if key == owner(1, 2))
            );
            finish_call(peer, 1, Value::Null).await;
        },
        async |endpoint| {
            let first = ready_command(endpoint, "first").await;
            first_applied_rx.await.expect("first applied");
            let second = endpoint
                .command("second".into(), String::new())
                .await
                .expect("second command");
            second.result().await.expect("second result");
            first.result().await.expect("first result");
        },
    )
    .await
    .expect("drive state edges");
    assert_eq!(checks.borrow().len(), 3);
}

#[tokio::test(flavor = "current_thread")]
async fn state_machine_continuation_interrupt_and_signal_retirement_cleanup() {
    let (signal_tx, signal_rx) = watch::channel(false);
    let signal_rx = RefCell::new(Some(signal_rx));
    let application = Application {
        begin: Box::new(move |request| match request {
            ApplicationRequest::Lifecycle { context, .. } => Box::pin(async move {
                let applied = context.applied().await.expect("applied");
                let outcome = applied
                    .with_session(snapshot("/next"))
                    .await
                    .expect("continuation");
                assert!(matches!(outcome, CallbackOutcome::Ok));
                ApplicationCompletion::Lifecycle(Ok(LifecycleValue::Replacement {
                    cancelled: false,
                }))
            }),
            ApplicationRequest::Service { .. } => {
                let rx = signal_rx.borrow_mut().take().expect("signal rx");
                Box::pin(async move {
                    ApplicationCompletion::Service(ServiceReply {
                        value: json!(false),
                        outcome: CallbackOutcome::Ok,
                        signal: Some(rx),
                    })
                })
            }
        }),
    };
    drive_command(&application, "cont_signal", async |peer| {
        let (address, continuation) = invoke_switch_continuation(peer).await;
        send(
            peer,
            Frame::ServiceCall {
                access: continuation,
                request: request(2),
                service: Service::Context,
                method: "get_signal".into(),
                params: None,
            },
        )
        .await;
        assert!(matches!(read(peer).await, Frame::ServiceComplete { .. }));
        assert_eq!(signal_tx.receiver_count(), 1);
        send(
            peer,
            Frame::WithSessionComplete {
                address,
                outcome: CallbackOutcome::Ok,
            },
        )
        .await;
        assert!(matches!(
            read(peer).await,
            Frame::ScopeRetired {
                scope: ScopeId::Continuation(_),
                reason: RetireReason::Completed,
            }
        ));
        assert_eq!(signal_tx.receiver_count(), 0);
        assert!(matches!(
            read(peer).await,
            Frame::LifecycleResult { owner: key, .. } if key == owner(1, 1)
        ));
        finish_call(peer, 1, Value::Null).await;
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn state_machine_continuation_eof_interrupts_pending_callback() {
    let entered = Rc::new(Cell::new(false));
    let entered_in_app = Rc::clone(&entered);
    let interrupt_app = Application {
        begin: Box::new(move |request| {
            let entered = Rc::clone(&entered_in_app);
            Box::pin(async move {
                let ApplicationRequest::Lifecycle { context, .. } = request else {
                    panic!("lifecycle");
                };
                let applied = context.applied().await.expect("applied");
                entered.set(true);
                let _ = applied.with_session(snapshot("/next")).await;
                ApplicationCompletion::Lifecycle(Err(failure()))
            })
        }),
    };
    let (Connection { endpoint, driver }, peer) =
        connect(&interrupt_app, TransportPolicy::default());
    let mut peer = Some(peer);
    let (driver_result, ((), ticket_result)) = tokio::join!(driver.run(), async {
        tokio::join!(
            async {
                let open = peer.as_mut().expect("open");
                started_call(open).await;
                let _ = invoke_switch_continuation(open).await;
                drop(peer.take());
            },
            async { ready_command(&endpoint, "cont_eof").await.result().await }
        )
    });
    assert!(
        matches!(driver_result, Err(TransportError::Io(ref msg)) if msg.contains("EOF")),
        "{driver_result:?}"
    );
    assert!(
        matches!(ticket_result, Err(TransportError::Io(ref msg)) if msg.contains("EOF")),
        "{ticket_result:?}"
    );
    assert!(entered.get());
}

fn accept_incoming_frame(driver: &mut Driver<'_>, frame: Frame) {
    let charged = driver.state.budget.charged(frame).expect("charge frame");
    driver.incoming(charged).expect("accept incoming frame");
}

fn handshake_driver_to_ready(driver: &mut Driver<'_>) {
    accept_incoming_frame(
        driver,
        Frame::Hello {
            protocol_version: PROTOCOL_VERSION,
            name: "direct".into(),
            version: "1".into(),
        },
    );
    accept_incoming_frame(driver, Frame::Ready);
}

async fn apply_lifecycle_request(driver: &mut Driver<'_>, owner: RequestKey) -> Generation {
    let (tx, rx) = oneshot::channel();
    driver
        .intent(Intent::Applied { owner, reply: tx })
        .expect("apply lifecycle");
    rx.await.expect("apply reply").expect("applied generation")
}

async fn admit_driver_dispatch(
    driver: &mut Driver<'_>,
    operation: Dispatch,
    target: Option<RequestKey>,
) -> Result<DispatchTicket, TransportError> {
    let (reply, rx) = oneshot::channel();
    driver.intent(Intent::Dispatch {
        operation,
        target,
        capability: None,
        reply,
    })?;
    rx.await.expect("dispatch reply")
}

async fn assert_closed_dispatch_retains_cause(
    driver: &mut Driver<'_>,
    endpoint: &Endpoint,
    root_owner: RequestKey,
) {
    driver
        .terminal
        .record_cause(&TransportError::Protocol("stopped".into()));
    endpoint.shutdown();
    for (target, operation) in [
        (
            None,
            Dispatch::Command {
                name: "after_close".into(),
                args: String::new(),
            },
        ),
        (
            Some(root_owner),
            Dispatch::Event {
                channel: "session_start".into(),
                payload: Value::Null,
            },
        ),
    ] {
        assert_eq!(
            admit_driver_dispatch(driver, operation, target).await.err(),
            Some(TransportError::Protocol("stopped".into()))
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn state_machine_enforces_cancellation_capacity_and_closed_admission() {
    let application = quiet();
    let policy = TransportPolicy {
        roots: 2,
        frame_bytes: 128,
        bytes: 64 * 1024,
        ..TransportPolicy::default()
    };
    let (
        Connection {
            endpoint,
            mut driver,
        },
        _peer,
    ) = connect(&application, policy);
    handshake_driver_to_ready(&mut driver);

    let _ticket1 = admit_driver_dispatch(
        &mut driver,
        Dispatch::Command {
            name: "root".into(),
            args: String::new(),
        },
        None,
    )
    .await
    .expect("admit root");
    accept_incoming_frame(
        &mut driver,
        Frame::LifecycleCall {
            access: access(1, 1),
            request: request(1),
            action: LifecycleAction::WaitForIdle,
        },
    );
    let root_owner = owner(1, 1);
    let _ticket2 = admit_driver_dispatch(
        &mut driver,
        Dispatch::Event {
            channel: "session_start".into(),
            payload: Value::Null,
        },
        Some(root_owner),
    )
    .await
    .expect("admit child");
    accept_incoming_frame(
        &mut driver,
        Frame::ServiceCall {
            access: access(2, 1),
            request: request(2),
            service: Service::Context,
            method: "cwd".into(),
            params: None,
        },
    );
    let child_owner = owner(2, 2);

    assert_eq!(
        admit_driver_dispatch(
            &mut driver,
            Dispatch::Command {
                name: "third".into(),
                args: String::new(),
            },
            None,
        )
        .await
        .err(),
        Some(TransportError::Capacity)
    );

    driver.state.calls[&call(1)]
        .cancelled
        .store(true, Ordering::SeqCst);
    assert_eq!(
        driver.state.live_request_chain(root_owner).err(),
        Some(TransportError::Cancelled)
    );
    assert_eq!(
        driver.state.live_request_chain(child_owner).err(),
        Some(TransportError::Cancelled)
    );
    driver.state.calls[&call(1)]
        .cancelled
        .store(false, Ordering::SeqCst);

    assert_closed_dispatch_retains_cause(&mut driver, &endpoint, root_owner).await;
}

async fn expect_intent_err<T>(
    driver: &mut Driver<'_>,
    intent: Intent,
    rx: oneshot::Receiver<Result<T, TransportError>>,
    expected_driver: TransportError,
    expected_reply: TransportError,
) {
    assert_eq!(driver.intent(intent), Err(expected_driver));
    assert_eq!(rx.await.expect("intent reply").err(), Some(expected_reply));
}

async fn setup_driver_with_lifecycle_request(
    application: &dyn LocalApplication,
    frame_bytes: usize,
    action: LifecycleAction,
) -> (Driver<'_>, RequestKey, DispatchTicket, DuplexStream) {
    let policy = TransportPolicy {
        roots: 8,
        frame_bytes,
        bytes: 64 * 1024,
        ..TransportPolicy::default()
    };
    let (Connection { mut driver, .. }, peer) = connect(application, policy);
    handshake_driver_to_ready(&mut driver);
    let ticket = admit_driver_dispatch(
        &mut driver,
        Dispatch::Command {
            name: "root".into(),
            args: String::new(),
        },
        None,
    )
    .await
    .expect("admit root");
    accept_incoming_frame(
        &mut driver,
        Frame::LifecycleCall {
            access: access(1, 1),
            request: request(1),
            action,
        },
    );
    (driver, owner(1, 1), ticket, peer)
}

async fn expect_setup_interrupted(
    driver: &mut Driver<'_>,
    owner: RequestKey,
    gen_epoch: Generation,
    mgr: ManagerTransfer,
) {
    let (tx, rx) = oneshot::channel();
    expect_intent_err(
        driver,
        Intent::Setup {
            owner,
            generation: gen_epoch,
            manager: mgr,
            reply: tx,
        },
        rx,
        TransportError::Capacity,
        TransportError::OwnershipInterrupted,
    )
    .await;
}

async fn expect_continuation_interrupted(
    driver: &mut Driver<'_>,
    owner: RequestKey,
    gen_epoch: Generation,
    ctx: ContextSnapshot,
) {
    let (tx, rx) = oneshot::channel();
    expect_intent_err(
        driver,
        Intent::Continuation {
            owner,
            generation: gen_epoch,
            context: Box::new(ctx),
            reply: tx,
        },
        rx,
        TransportError::Capacity,
        TransportError::OwnershipInterrupted,
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn state_machine_enforces_budget_limits_across_intents() {
    let application = quiet();
    let (mut driver, root_owner, _ticket, _peer) = setup_driver_with_lifecycle_request(
        &application,
        128,
        LifecycleAction::NewSession {
            parent_session: None,
            setup: None,
            with_session: None,
        },
    )
    .await;
    let gen2 = apply_lifecycle_request(&mut driver, root_owner).await;

    let permits = u32::try_from(driver.state.budget.0.available_permits()).expect("permits");
    let drained = driver
        .state
        .budget
        .0
        .clone()
        .try_acquire_many_owned(permits)
        .expect("drain budget");
    let (decl_tx, decl_rx) = oneshot::channel();
    expect_intent_err(
        &mut driver,
        Intent::Declarations { reply: decl_tx },
        decl_rx,
        TransportError::Capacity,
        TransportError::Capacity,
    )
    .await;
    expect_setup_interrupted(&mut driver, root_owner, gen2, manager()).await;
    expect_continuation_interrupted(&mut driver, root_owner, gen2, snapshot("/cwd")).await;
    drop(drained);
}

fn assert_validator_accepts_host(driver: &Driver<'_>, frame: &Frame, label: &str) {
    assert!(
        driver
            .state
            .validator
            .clone()
            .accept(Direction::HostToChild, frame)
            .is_ok(),
        "{label} fixture must satisfy validator before frame-limit check"
    );
}

async fn assert_frame_limits_for_applied_and_dispatch(application: &dyn LocalApplication) {
    let (mut driver, applied_owner, _applied_ticket, _applied_peer) =
        setup_driver_with_lifecycle_request(application, 128, LifecycleAction::WaitForIdle).await;
    let oversized_dispatch = Dispatch::Command {
        name: "oversize".into(),
        args: "y".repeat(64),
    };
    assert_validator_accepts_host(
        &driver,
        &Frame::GenerationAdvanced {
            previous: generation(1),
            current: generation(2),
        },
        "applied",
    );
    assert_validator_accepts_host(
        &driver,
        &Frame::Dispatch {
            call: call(2),
            generation: generation(1),
            operation: oversized_dispatch.clone(),
        },
        "dispatch",
    );
    driver.state.policy.frame_bytes = 4;
    let (applied_big_tx, applied_big_rx) = oneshot::channel();
    expect_intent_err(
        &mut driver,
        Intent::Applied {
            owner: applied_owner,
            reply: applied_big_tx,
        },
        applied_big_rx,
        TransportError::Capacity,
        TransportError::Capacity,
    )
    .await;
    let (dispatch_big_tx, dispatch_big_rx) = oneshot::channel();
    expect_intent_err(
        &mut driver,
        Intent::Dispatch {
            operation: oversized_dispatch,
            target: None,
            capability: None,
            reply: dispatch_big_tx,
        },
        dispatch_big_rx,
        TransportError::Capacity,
        TransportError::Capacity,
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn state_machine_enforces_frame_limits_across_intents() {
    let application = quiet();
    let reg = RegistrationId::new(1).expect("reg");
    let invocation = InvocationId::new(1).expect("inv");

    let (mut setup_driver, setup_owner, _setup_ticket, _setup_peer) =
        setup_driver_with_lifecycle_request(
            &application,
            128,
            LifecycleAction::NewSession {
                parent_session: None,
                setup: Some(reg),
                with_session: None,
            },
        )
        .await;
    let setup_gen = apply_lifecycle_request(&mut setup_driver, setup_owner).await;
    assert_validator_accepts_host(
        &setup_driver,
        &Frame::SetupInvoke {
            address: CallbackAddress {
                owner: setup_owner,
                registration: reg,
                invocation,
                generation: setup_gen,
            },
            manager: manager(),
        },
        "setup",
    );
    let large_cwd = format!("/{}", "a".repeat(200));
    let large_manager = ManagerTransfer::take(
        SessionManager::in_memory(Some(&large_cwd), None, None).expect("mgr"),
    );
    expect_setup_interrupted(&mut setup_driver, setup_owner, setup_gen, large_manager).await;

    let (mut cont_driver, cont_owner, _cont_ticket, _cont_peer) =
        setup_driver_with_lifecycle_request(
            &application,
            128,
            LifecycleAction::SwitchSession {
                session_path: "/next".into(),
                with_session: Some(reg),
            },
        )
        .await;
    let cont_gen = apply_lifecycle_request(&mut cont_driver, cont_owner).await;
    assert_validator_accepts_host(
        &cont_driver,
        &Frame::WithSessionInvoke {
            address: CallbackAddress {
                owner: cont_owner,
                registration: reg,
                invocation,
                generation: cont_gen,
            },
            context: Box::new(snapshot("/next")),
        },
        "continuation",
    );
    expect_continuation_interrupted(
        &mut cont_driver,
        cont_owner,
        cont_gen,
        snapshot(&"x".repeat(200)),
    )
    .await;

    assert_frame_limits_for_applied_and_dispatch(&application).await;
}

async fn offline_model_runtime() -> crate::model_runtime::ModelRuntime {
    use crate::model_runtime::{CreateModelRuntimeOptions, ModelRuntime};
    use pi_ai::auth::credential_store::InMemoryCredentialStore;

    ModelRuntime::create(CreateModelRuntimeOptions {
        credentials: Some(Arc::new(InMemoryCredentialStore::default())),
        models_path: Some(None),
        allow_model_network: false,
        refresh_on_create: Some(false),
        ..CreateModelRuntimeOptions::default()
    })
    .await
    .expect("offline model runtime")
}

#[tokio::test(flavor = "current_thread")]
async fn transport_policy_stdio_and_process_exit_edges() {
    for (error, expected) in [
        (TransportError::Closed, "native transport closed"),
        (TransportError::Retiring, "native transport is retiring"),
        (TransportError::Cancelled, "native call cancelled"),
        (
            TransportError::Capacity,
            "native transport capacity exceeded",
        ),
        (
            TransportError::OwnershipInterrupted,
            "native setup ownership interrupted",
        ),
        (
            TransportError::Protocol("bad".into()),
            "protocol error: bad",
        ),
        (TransportError::Io("eof".into()), "io error: eof"),
        (
            TransportError::ReapingIncomplete(Box::new(TransportError::Closed)),
            "native transport closed (child reaping incomplete)",
        ),
    ] {
        assert_eq!(error.to_string(), expected);
    }

    let application = quiet();
    let (host, _peer) = tokio::io::duplex(64);
    let (read_half, write_half) = tokio::io::split(host);
    let ctrl = control(Duration::from_millis(50));
    assert_eq!(
        Connection::connect(
            Box::new(read_half),
            Box::new(write_half),
            TransportPolicy {
                queued_intents: 0,
                ..TransportPolicy::default()
            },
            &application,
            ctrl.clone(),
            None,
        )
        .err(),
        Some(TransportError::Capacity)
    );
    assert_eq!(ctrl.admission.load(Ordering::SeqCst), 2);

    for (missing_stdin, expected) in [
        (true, "missing piped stdin"),
        (false, "missing piped stdout"),
    ] {
        let mut command = tokio::process::Command::new("/bin/sh");
        command
            .arg("-c")
            .arg("exec sleep 30")
            .stdin(if missing_stdin {
                std::process::Stdio::null()
            } else {
                std::process::Stdio::piped()
            })
            .stdout(if missing_stdin {
                std::process::Stdio::piped()
            } else {
                std::process::Stdio::null()
            })
            .stderr(std::process::Stdio::inherit());
        let child = command.spawn().expect("spawn missing stdio child");
        let pid = i32::try_from(child.id().expect("pid")).expect("i32 pid");
        let err = SupervisedStdio::new(child, Duration::from_millis(200))
            .err()
            .expect("missing stdio rejected");
        assert!(
            matches!(err, TransportError::Io(ref msg) if msg == expected),
            "{err:?}"
        );
        wait_for_pid_reaped(pid).await;
    }
}

#[tokio::test(flavor = "current_thread")]
async fn process_watch_surfaces_reap_failure_and_unexpected_exit() {
    let application = quiet();
    for (state, expected_cause) in [
        (io::ProcessState::ReapFailed, "child reaper wait failed"),
        (io::ProcessState::Reaped, "child exited unexpectedly"),
    ] {
        let (tx, rx) = watch::channel(io::ProcessState::Running);
        let handle = ProcessHandle {
            control: control(Duration::from_millis(50)),
            state: rx.clone(),
            pid: None,
        };
        let (host, _peer) = tokio::io::duplex(1024);
        let (read_half, write_half) = tokio::io::split(host);
        let Connection { endpoint, driver } = Connection::connect(
            Box::new(read_half),
            Box::new(write_half),
            TransportPolicy {
                shutdown_grace: Duration::from_millis(20),
                ..TransportPolicy::default()
            },
            &application,
            control(Duration::from_millis(20)),
            Some(rx),
        )
        .expect("connect with process watch");
        let run = driver.run();
        tokio::pin!(run);
        assert!(futures_util::poll!(&mut run).is_pending());
        tx.send(state).expect("publish process state");
        let err = run.await.expect_err("process exit error");
        let cause = TransportError::Io(expected_cause.to_owned());
        if matches!(state, io::ProcessState::ReapFailed) {
            assert_eq!(
                err,
                TransportError::ReapingIncomplete(Box::new(cause.clone()))
            );
            assert_eq!(endpoint.ready().await, Err(cause));
            assert_eq!(
                handle.finished().await,
                Err(TransportError::Io("child wait failed".to_owned()))
            );
        } else {
            assert_eq!(err, cause.clone());
            assert_eq!(endpoint.ready().await, Err(cause));
            assert_eq!(handle.finished().await, Ok(Closed { reaped: true }));
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn endpoint_queue_and_dropped_driver_retain_terminal_cause() {
    let application = quiet();
    let (Connection { endpoint, driver }, _peer) = connect(
        &application,
        TransportPolicy {
            queued_intents: 1,
            ..TransportPolicy::default()
        },
    );
    let (r1, _rx1) = oneshot::channel();
    endpoint
        .enqueue(
            Intent::Declarations { reply: r1 },
            endpoint.budget.reserve(1024).expect("charge"),
        )
        .expect("first enqueue");
    let (r2, _rx2) = oneshot::channel();
    assert_eq!(
        endpoint.enqueue(
            Intent::Declarations { reply: r2 },
            endpoint.budget.reserve(1024).expect("charge"),
        ),
        Err(TransportError::Capacity)
    );
    driver
        .terminal
        .record_cause(&TransportError::Protocol("driver gone".into()));
    drop(driver);
    assert_eq!(
        endpoint.ready().await,
        Err(TransportError::Protocol("driver gone".into()))
    );
    let (r3, _rx3) = oneshot::channel();
    assert_eq!(
        endpoint.enqueue(
            Intent::Declarations { reply: r3 },
            endpoint.budget.reserve(1024).expect("charge"),
        ),
        Err(TransportError::Protocol("driver gone".into()))
    );

    let (Connection { endpoint, driver }, _peer) =
        connect(&application, TransportPolicy::default());
    driver.ready.send_replace(ReadyState::Ready);
    let request_ctx = RequestContext {
        endpoint: endpoint.clone(),
        owner: owner(1, 1),
        access: access(1, 1),
        capability: None,
    };
    let decl_fut = endpoint.declarations();
    let disp_fut = endpoint.command("dropped".into(), String::new());
    let applied_fut = request_ctx.applied();
    tokio::pin!(decl_fut, disp_fut, applied_fut);
    assert!(futures_util::poll!(&mut decl_fut).is_pending());
    assert!(futures_util::poll!(&mut disp_fut).is_pending());
    assert!(futures_util::poll!(&mut applied_fut).is_pending());
    driver
        .terminal
        .record_cause(&TransportError::Io("dropped driver".into()));
    drop(driver);
    let expected = Some(TransportError::Io("dropped driver".into()));
    assert_eq!(decl_fut.await.err(), expected);
    assert_eq!(disp_fut.await.err(), expected);
    assert_eq!(applied_fut.await.err(), expected);
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_state_reporter_flush_and_completion_kind_mismatch_edges() {
    let collect = |terminal: &TerminalState, path: &str| {
        let emitted = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&emitted);
        terminal.bind_reporter(
            path.into(),
            Arc::new(move |error| sink.lock().expect("sink").push(error.error)),
        );
        emitted
    };
    let pre_bind = TerminalState::default();
    pre_bind.report_idle_failure(&TransportError::Io("before bind".into()));
    assert_eq!(
        *collect(&pre_bind, "ext-a").lock().expect("sink"),
        vec!["io error: before bind"]
    );
    let panic_terminal = TerminalState::default();
    panic_terminal.record_cause(&TransportError::Io(PANIC_PLACEHOLDER.to_owned()));
    panic_terminal.report_join_failure(&TransportError::Io("real join boom".into()));
    assert_eq!(
        *collect(&panic_terminal, "ext-b").lock().expect("sink"),
        vec!["io error: real join boom"]
    );
    let live_terminal = TerminalState::default();
    let live_emitted = collect(&live_terminal, "ext-c");
    live_terminal.report_join_failure(&TransportError::Io("live join boom".into()));
    assert_eq!(
        *live_emitted.lock().expect("sink"),
        vec!["io error: live join boom"]
    );

    let mismatch_app = Application {
        begin: Box::new(|_| {
            Box::pin(async { ApplicationCompletion::Message(CallbackOutcome::Ok) })
        }),
    };
    let (Connection { endpoint, driver }, mut peer) =
        connect(&mismatch_app, TransportPolicy::default());
    let (driver_result, ((), ticket_result)) = tokio::join!(driver.run(), async {
        tokio::join!(
            async {
                started_call(&mut peer).await;
                send(
                    &mut peer,
                    Frame::ServiceCall {
                        access: access(1, 1),
                        request: request(1),
                        service: Service::Context,
                        method: "cwd".into(),
                        params: None,
                    },
                )
                .await;
            },
            async { ready_command(&endpoint, "mismatch").await.result().await }
        )
    });
    assert!(
        matches!(driver_result, Err(TransportError::Protocol(ref msg)) if msg.contains("mismatch")),
        "{driver_result:?}"
    );
    assert!(
        matches!(ticket_result, Err(TransportError::Protocol(ref msg)) if msg.contains("mismatch")),
        "{ticket_result:?}"
    );
}

struct StubOkUi;

impl crate::extensions::host::UiCallHandler for StubOkUi {
    fn call(
        &self,
        method: &str,
        _params: Option<Value>,
    ) -> pi_ai::types::BoxedFuture<'static, Result<Value, crate::extensions::host::HostCallError>>
    {
        let method = method.to_owned();
        Box::pin(async move { Ok(json!({ "ui_method": method })) })
    }
}

fn build_native_command_cap(
    model_runtime: &crate::model_runtime::ModelRuntime,
    ui: Option<Arc<dyn crate::extensions::host::UiCallHandler>>,
    active: Result<(), &'static str>,
    usage: Result<Option<crate::extensions::runtime::ContextUsage>, &'static str>,
    new_session_err: crate::session_manager::ManagerAccessError,
    wait_result: Result<(), &'static str>,
) -> ScopeCapability {
    use crate::core::agent_session_runtime::AgentSessionRuntimeError;
    use crate::extensions::reasons::ExtensionMode;
    use crate::extensions::runner::{CommandContextActions, ExtensionCommandContext};
    use crate::extensions::runtime::{ContextActions, HandlerContext};
    use crate::model_registry::ModelRegistry;

    let mut actions = CommandContextActions::no_ops();
    actions.wait_for_idle =
        Arc::new(move || Box::pin(async move { wait_result.map_err(str::to_owned) }));
    actions.new_session = Arc::new(move |_| {
        Box::pin(async move { Err(AgentSessionRuntimeError::ManagerAccess(new_session_err)) })
    });
    let ctx_actions = ContextActions {
        get_context_usage: Some(Arc::new(move || usage.clone().map_err(str::to_owned))),
        ..ContextActions::default()
    };
    let handler = HandlerContext::new(
        "/native-cwd".to_owned(),
        ExtensionMode::Rpc,
        ui,
        SessionManager::in_memory(Some("/native-cwd"), None, None).expect("manager"),
        ModelRegistry::new(model_runtime.clone()),
        Arc::new(move || active.map_err(str::to_owned)),
        Arc::new(ctx_actions),
    );
    ScopeCapability::Command(Arc::new(ExtensionCommandContext::new(handler, actions)))
}

async fn service_roundtrip(
    peer: &mut DuplexStream,
    call_id: u64,
    req_id: u64,
    service: Service,
    method: &str,
) -> (Value, CallbackOutcome) {
    send(
        peer,
        Frame::ServiceCall {
            access: access(call_id, 1),
            request: request(req_id),
            service,
            method: method.into(),
            params: None,
        },
    )
    .await;
    let Frame::ServiceComplete { value, outcome, .. } = read(peer).await else {
        panic!("service complete");
    };
    (value, outcome)
}

async fn new_session_error_code(peer: &mut DuplexStream, call_id: u64, req_id: u64) -> String {
    send(
        peer,
        Frame::LifecycleCall {
            access: access(call_id, 1),
            request: request(req_id),
            action: LifecycleAction::NewSession {
                parent_session: None,
                setup: None,
                with_session: None,
            },
        },
    )
    .await;
    let Frame::LifecycleError { error, .. } = read(peer).await else {
        panic!("lifecycle error");
    };
    error.code
}

async fn assert_service_err(
    peer: &mut DuplexStream,
    call_id: u64,
    req_id: u64,
    service: Service,
    method: &str,
    code: &str,
    message_fragment: &str,
) {
    let (_, out) = service_roundtrip(peer, call_id, req_id, service, method).await;
    assert!(
        matches!(out, CallbackOutcome::Error(e) if e.code == code && e.message.contains(message_fragment))
    );
}

async fn assert_wait_outcome(
    peer: &mut DuplexStream,
    call_id: u64,
    req_id: u64,
    expected: Result<(), &str>,
) {
    send(
        peer,
        Frame::LifecycleCall {
            access: access(call_id, 1),
            request: request(req_id),
            action: LifecycleAction::WaitForIdle,
        },
    )
    .await;
    match expected {
        Ok(()) => assert!(matches!(read(peer).await,
            Frame::LifecycleResult { owner: key, value: LifecycleValue::Unit }
                if key == owner(call_id, req_id))),
        Err(message) => assert!(matches!(read(peer).await,
            Frame::LifecycleError { owner: key, error }
                if key == owner(call_id, req_id) && error.code == "runtime_error"
                    && error.message == message)),
    }
}

async fn drive_native_application_peer(peer: &mut DuplexStream) {
    handshake(peer).await;
    assert!(matches!(read(peer).await, Frame::Dispatch { call: c, .. } if c == call(1)));
    let (val, out) = service_roundtrip(peer, 1, 1, Service::Context, "cwd").await;
    assert!(matches!(out, CallbackOutcome::Ok) && val == json!("/native-cwd"));
    assert_service_err(
        peer,
        1,
        2,
        Service::Context,
        "get_signal",
        "unsupported_inactive_slice",
        "",
    )
    .await;
    let (val, out) = service_roundtrip(peer, 1, 3, Service::Context, "get_context_usage").await;
    assert!(matches!(out, CallbackOutcome::Ok) && val["tokens"] == json!(42));
    let (val, out) = service_roundtrip(peer, 1, 4, Service::Ui, "notify").await;
    assert!(matches!(out, CallbackOutcome::Ok) && val == json!({ "ui_method": "notify" }));
    assert_eq!(
        new_session_error_code(peer, 1, 5).await,
        "manager_checked_out"
    );
    assert_wait_outcome(peer, 1, 6, Ok(())).await;
    finish_call(peer, 1, Value::Null).await;

    assert!(matches!(read(peer).await, Frame::Dispatch { call: c, .. } if c == call(2)));
    assert_service_err(
        peer,
        2,
        7,
        Service::Ui,
        "notify",
        "unsupported",
        "No UI is bound",
    )
    .await;
    assert_service_err(
        peer,
        2,
        8,
        Service::Context,
        "get_context_usage",
        "runtime_error",
        "manager checked out",
    )
    .await;
    assert_eq!(
        new_session_error_code(peer, 2, 9).await,
        "ownership_interrupted"
    );
    assert_wait_outcome(peer, 2, 10, Err("idle handler failed")).await;
    finish_call(peer, 2, Value::Null).await;

    assert!(matches!(read(peer).await, Frame::Dispatch { call: c, .. } if c == call(3)));
    assert_service_err(peer, 3, 11, Service::Ui, "notify", "stale", "context stale").await;
    assert_wait_outcome(peer, 3, 12, Err("context stale")).await;
    finish_call(peer, 3, Value::Null).await;
}

#[tokio::test(flavor = "current_thread")]
async fn native_application_dispatches_context_ui_and_maps_manager_access_errors() {
    use crate::extensions::runtime::ContextUsage;
    use crate::session_manager::ManagerAccessError;

    let model_runtime = offline_model_runtime().await;
    let application = application::NativeApplication {
        connection: Arc::new(()),
    };
    let caps = [
        (
            "ok",
            build_native_command_cap(
                &model_runtime,
                Some(Arc::new(StubOkUi)),
                Ok(()),
                Ok(Some(ContextUsage {
                    tokens: Some(42),
                    context_window: 1000,
                    percent: Some(4.2),
                })),
                ManagerAccessError::CheckedOut,
                Ok(()),
            ),
        ),
        (
            "no_ui",
            build_native_command_cap(
                &model_runtime,
                None,
                Ok(()),
                Err("manager checked out"),
                ManagerAccessError::OwnershipInterrupted,
                Err("idle handler failed"),
            ),
        ),
        (
            "stale",
            build_native_command_cap(
                &model_runtime,
                Some(Arc::new(StubOkUi)),
                Err("context stale"),
                Ok(None),
                ManagerAccessError::CheckedOut,
                Err("must not call a stale handler"),
            ),
        ),
    ];

    drive_peer(
        &application,
        TransportPolicy::default(),
        async |peer| drive_native_application_peer(peer).await,
        async |endpoint| {
            endpoint.ready().await.expect("ready");
            for (name, cap) in caps {
                endpoint
                    .dispatch_scoped(
                        Dispatch::Command {
                            name: name.into(),
                            args: String::new(),
                        },
                        cap,
                    )
                    .await
                    .expect("dispatch")
                    .result()
                    .await
                    .expect("result");
            }
        },
    )
    .await
    .expect("drive native application");
}

#[tokio::test(flavor = "current_thread")]
async fn native_lifecycle_route_debug_and_closed_installed_error() {
    use crate::core::agent_session_runtime::AgentSessionRuntimeError;
    use crate::extensions::lifecycle::NativeLifecycleRoute;

    let quiet_app = quiet();
    let (Connection { endpoint, driver }, _peer) = connect(&quiet_app, TransportPolicy::default());
    drop(driver);
    let route = NativeLifecycleRoute::new(
        RequestContext {
            endpoint,
            owner: owner(1, 1),
            access: access(1, 1),
            capability: None,
        },
        Arc::new(()),
    );
    assert!(format!("{route:?}").contains("NativeLifecycleRoute"));
    assert!(matches!(
        route.installed().await,
        Err(AgentSessionRuntimeError::Message(ref msg)) if msg.contains("closed")
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn native_binding_rejects_unsupported_declarations() {
    let quiet_app = quiet();
    let (Connection { endpoint, .. }, _peer) = connect(&quiet_app, TransportPolicy::default());
    let connection = Arc::new(());
    let listener: crate::extensions::runner::ExtensionErrorListener = Arc::new(|_| {});
    for (decl, expected) in [
        (
            (DeclarationKind::Event, json!("tool_call")),
            "unsupported native event channel",
        ),
        ((DeclarationKind::Command, json!({})), "name"),
        (
            (DeclarationKind::Tool, json!({"name": "bad"})),
            "unsupported native declaration family",
        ),
    ] {
        let err = binding::bind("ext", "/ext", &endpoint, &connection, vec![decl], &listener)
            .expect_err("rejected declaration");
        assert!(err.contains(expected), "expected {expected} in {err}");
    }
}

async fn reply_to_dispatches(peer: &mut DuplexStream, replies: [(u64, Value, CallbackOutcome); 3]) {
    handshake(peer).await;
    for (id, result, outcome) in replies {
        assert!(matches!(read(peer).await, Frame::Dispatch { call: c, .. } if c == call(id)));
        send(
            peer,
            Frame::DispatchComplete {
                call: call(id),
                result,
                outcome,
            },
        )
        .await;
        retired(peer, id).await;
    }
}

#[tokio::test(flavor = "current_thread")]
async fn native_binding_reports_peer_wire_and_closed_handler_failures() {
    use crate::extensions::events::ExtensionEvent;
    use crate::extensions::reasons::{ExtensionMode, SessionShutdownReason};
    use crate::extensions::results::HandlerResult;
    use crate::extensions::runner::{CommandContextActions, ExtensionCommandContext};
    use crate::extensions::runtime::{ContextActions, ExtensionError, HandlerContext};
    use crate::model_registry::ModelRegistry;

    let quiet_app = quiet();
    let (Connection { endpoint, driver }, mut peer) =
        connect(&quiet_app, TransportPolicy::default());
    let errors: Arc<Mutex<Vec<ExtensionError>>> = Arc::default();
    let sink = Arc::clone(&errors);
    let listener: crate::extensions::runner::ExtensionErrorListener =
        Arc::new(move |error: &ExtensionError| sink.lock().expect("errors").push(error.clone()));
    let extension = binding::bind(
        "ext",
        "/ext",
        &endpoint,
        &Arc::new(()),
        vec![
            (DeclarationKind::Event, json!("session_before_switch")),
            (
                DeclarationKind::Command,
                json!({ "name": "boom", "description": "fails" }),
            ),
        ],
        &listener,
    )
    .expect("valid binding");

    let handler_ctx = HandlerContext::new(
        "/ext".to_owned(),
        ExtensionMode::Rpc,
        None,
        SessionManager::in_memory(Some("/ext"), None, None).expect("manager"),
        ModelRegistry::new(offline_model_runtime().await),
        Arc::new(|| Ok(())),
        Arc::new(ContextActions::default()),
    );
    let make_cmd_ctx =
        || ExtensionCommandContext::new(handler_ctx.clone(), CommandContextActions::no_ops());
    let command = extension.commands.lock().expect("commands")[0].clone();
    let event_handler =
        extension.handlers.lock().expect("handlers")["session_before_switch"][0].clone();
    let switch_ev = || ExtensionEvent::SessionBeforeSwitch {
        reason: SessionShutdownReason::New,
        target_session_file: None,
    };

    let remote_err = |code: &str, message: &str| {
        CallbackOutcome::Error(RemoteError {
            code: code.into(),
            message: message.into(),
            stack: None,
        })
    };
    driver
        .drive_until(async {
            tokio::join!(
                reply_to_dispatches(
                    &mut peer,
                    [
                        (1, Value::Null, remote_err("c", "cmd boom")),
                        (2, Value::Null, remote_err("e", "evt boom")),
                        (3, json!(42), CallbackOutcome::Ok),
                    ],
                ),
                async {
                    endpoint.ready().await.expect("ready");
                    (command.handler)(String::new(), make_cmd_ctx()).await;
                    for _ in 0..2 {
                        assert!(matches!(
                            event_handler(switch_ev(), handler_ctx.clone()).await,
                            HandlerResult::None
                        ));
                    }
                }
            );
        })
        .await
        .expect("drive binding");

    (command.handler)(String::new(), make_cmd_ctx()).await;
    assert!(matches!(
        event_handler(switch_ev(), handler_ctx).await,
        HandlerResult::None
    ));

    let captured: Vec<(String, String)> = errors
        .lock()
        .expect("errors")
        .iter()
        .map(|e| (e.event.clone(), e.error.clone()))
        .collect();
    assert_eq!(captured.len(), 5, "{captured:?}");
    assert_eq!(captured[0], ("command".into(), "cmd boom".into()));
    assert_eq!(
        captured[1],
        ("session_before_switch".into(), "evt boom".into())
    );
    assert!(captured[2].1.contains("session_before_switch"));
    assert!(captured[3].1.contains("closed") && captured[4].1.contains("closed"));
}
