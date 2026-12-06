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
    send(
        peer,
        Frame::Hello {
            protocol_version: 2,
            name: "fixture".into(),
            version: "1".into(),
        },
    )
    .await;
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver.drive_until(async {
        tokio::join!(async {
            started_call(&mut peer).await;
            send(&mut peer, Frame::LifecycleCall { access: access(1, 1), request: request(1), action: LifecycleAction::WaitForIdle }).await;
            assert!(matches!(read(&mut peer).await,
                Frame::LifecycleError { owner: key, error } if key == owner(1, 1) && error.code == "command_context_required"));
            finish_call(&mut peer, 1, Value::Null).await;
        }, async {
            endpoint.ready().await.expect("ready");
            endpoint.dispatch(Dispatch::Event { channel: "event".into(), payload: Value::Null }).await.expect("event").result().await.expect("result");
        });
    }).await.expect("drive");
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver
        .drive_until(async {
            tokio::join!(
                async {
                    started_call(&mut peer).await;
                    send(
                        &mut peer,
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
                    assert!(matches!(read(&mut peer).await,
                Frame::MessageComplete { owner: key, outcome: CallbackOutcome::Error(error) }
                if key == owner(1, 1) && error.code == "continuation_required"));
                    finish_call(&mut peer, 1, Value::Null).await;
                },
                async {
                    command_result(&endpoint, "message").await;
                }
            );
        })
        .await
        .expect("drive");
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver.drive_until(async {
        tokio::join!(async {
            started_call(&mut peer).await;
            send(&mut peer, Frame::LifecycleCall {
                access: access(1, 1), request: request(1),
                action: LifecycleAction::SwitchSession {
                    session_path: "/next".into(),
                    with_session: Some(RegistrationId::new(1).expect("slot")),
                },
            }).await;
            assert!(matches!(read(&mut peer).await, Frame::GenerationAdvanced { .. }));
            let Frame::WithSessionInvoke { address, .. } = read(&mut peer).await else {
                panic!("continuation");
            };
            let access = Access {
                call: call(1), scope: ScopeId::Continuation(address.invocation), generation: generation(2),
            };
            send(&mut peer, Frame::MessageCall {
                access, request: request(2),
                message: AwaitedMessage::User {
                    content: pi_ai::types::UserContent::Text("unsupported".into()), options: None,
                },
            }).await;
            assert!(matches!(read(&mut peer).await,
                Frame::MessageComplete { owner: key, outcome: CallbackOutcome::Error(error) }
                if key.scope == access.scope && key.request == request(2) && error.code == "unsupported_inactive_slice"));
            send(&mut peer, Frame::WithSessionComplete { address, outcome: CallbackOutcome::Ok }).await;
            assert!(matches!(read(&mut peer).await, Frame::ScopeRetired { scope, .. } if scope == access.scope));
            assert!(matches!(read(&mut peer).await, Frame::LifecycleError { owner: key, .. } if key == owner(1, 1)));
            finish_call(&mut peer, 1, Value::Null).await;
        }, async {
            command_result(&endpoint, "message").await;
        });
    }).await.expect("drive");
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver.drive_until(async {
        tokio::join!(async {
            started_call(&mut peer).await;
            send(&mut peer, Frame::LifecycleCall { access: access(1, 1), request: request(1), action: LifecycleAction::NewSession {
                parent_session: None, setup: Some(RegistrationId::new(1).expect("slot")), with_session: None,
            } }).await;
            assert!(matches!(read(&mut peer).await, Frame::GenerationAdvanced { previous, current } if previous == generation(1) && current == generation(2)));
            let Frame::SetupInvoke { address, manager } = read(&mut peer).await else { panic!("setup"); };
            send(&mut peer, Frame::SetupComplete { address, manager, outcome: CallbackOutcome::Error(failure()) }).await;
            assert!(matches!(read(&mut peer).await, Frame::LifecycleError { owner: key, .. } if key == owner(1, 1)));
            finish_call(&mut peer, 1, Value::Null).await;
        }, async {
            command_result(&endpoint, "replace").await;
        });
    }).await.expect("drive");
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver.drive_until(async {
        tokio::join!(async {
            started_call(&mut peer).await;
            send(&mut peer, Frame::LifecycleCall { access: access(1, 1), request: request(1), action: LifecycleAction::SwitchSession {
                session_path: "/next".into(), with_session: Some(RegistrationId::new(1).expect("slot")),
            } }).await;
            assert!(matches!(read(&mut peer).await, Frame::GenerationAdvanced { .. }));
            let Frame::WithSessionInvoke { address, .. } = read(&mut peer).await else { panic!("continuation"); };
            let continuation = Access { call: call(1), scope: ScopeId::Continuation(address.invocation), generation: generation(2) };
            send(&mut peer, Frame::MessageCall { access: continuation, request: request(2),
                 message: AwaitedMessage::User { content: pi_ai::types::UserContent::Text("hello".into()), options: Some(super::super::frame::SendUserMessageOptions {
                    deliver_as: Some(super::super::frame::UserDelivery::FollowUp), expand_prompt_templates: Some(false),
                 }) } }).await;
            assert!(matches!(read(&mut peer).await, Frame::MessageComplete { owner: key, outcome: CallbackOutcome::Ok } if key.scope == continuation.scope && key.request == request(2)));
            send(&mut peer, Frame::WithSessionComplete { address, outcome: CallbackOutcome::Error(failure()) }).await;
            assert!(matches!(read(&mut peer).await, Frame::ScopeRetired { scope, reason: RetireReason::Completed } if scope == continuation.scope));
            assert!(matches!(read(&mut peer).await, Frame::LifecycleError { owner: key, .. } if key == owner(1, 1)));
            finish_call(&mut peer, 1, Value::Null).await;
        }, async {
            command_result(&endpoint, "switch").await;
        });
    }).await.expect("drive");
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver.drive_until(async {
        tokio::join!(async {
            started_call(&mut peer).await;
            send(&mut peer, Frame::ServiceCall { access: access(1, 1), request: request(1), service: Service::Context,
                method: "get_cwd".into(), params: None }).await;
            assert!(matches!(read(&mut peer).await, Frame::CancelScope { scope } if scope == ScopeId::Dispatch(call(1))));
            assert!(matches!(read(&mut peer).await, Frame::ScopeRetired { reason: RetireReason::Cancelled, .. }));
        }, async {
            endpoint.ready().await.expect("ready");
            let ticket = endpoint.command("hang".into(), String::new()).await.expect("command");
            receive.await.expect("started");
            ticket.cancel();
            assert!(matches!(ticket.result().await, Err(TransportError::Cancelled)));
        });
    }).await.expect("drive");
    assert!(dropped.get(), "cancelled hung application must be dropped");
}

#[tokio::test(flavor = "current_thread")]
async fn signals_are_dropped_before_root_compaction() {
    let (signal, receive) = watch::channel(false);
    let application = signal_application(receive);
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver.drive_until(async {
        tokio::join!(async {
            started_call(&mut peer).await;
            send(&mut peer, Frame::ServiceCall { access: access(1, 1), request: request(1), service: Service::Context,
                method: "get_signal".into(), params: None }).await;
            assert!(matches!(read(&mut peer).await, Frame::ServiceComplete { .. }));
            signal.send(true).expect("signal live");
            assert!(matches!(read(&mut peer).await, Frame::Signal { access: captured, request: id, aborted: true }
                if captured == access(1, 1) && id == request(1)));
            finish_call(&mut peer, 1, Value::Null).await;
            assert_eq!(signal.receiver_count(), 0);
        }, async {
            command_result(&endpoint, "signals").await;
        });
    }).await.expect("drive");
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
    let child = tokio::process::Command::new("sh")
        .args(["-c", "printf diagnostic >&2"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("child");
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
    let child = tokio::process::Command::new("python3")
        .args([
            "-c",
            "import os, signal, sys, time; from pathlib import Path; p = Path(sys.argv[1]); tmp = p.with_suffix('.tmp'); tmp.write_text(str(os.getpid())); tmp.replace(p); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
        ])
        .arg(&pid_file)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("lingering child");
    let pid: i32 = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Ok(text) = std::fs::read_to_string(&pid_file)
                && let Ok(pid) = text.parse()
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("child started");
    let policy = TransportPolicy {
        shutdown_grace: Duration::from_millis(200),
        ..TransportPolicy::default()
    };
    assert!(matches!(
        Connection::host(child, policy, &application),
        Err(TransportError::Io(message)) if message.contains("inherit stderr")
    ));
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if matches!(
                nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None),
                Err(nix::errno::Errno::ESRCH)
            ) && matches!(
                nix::sys::wait::waitpid(
                    nix::unistd::Pid::from_raw(pid),
                    Some(nix::sys::wait::WaitPidFlag::WNOHANG)
                ),
                Err(nix::errno::Errno::ECHILD)
            ) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("independent supervisor must kill and reap rejected piped-stderr child");
}

#[tokio::test(flavor = "current_thread")]
async fn bootstrap_failures_preserve_version_protocol_io_and_capacity_causes() {
    let application = quiet();

    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (driver_result, declarations, ()) =
        tokio::join!(driver.run(), endpoint.declarations(), async {
            send(
                &mut peer,
                Frame::Hello {
                    protocol_version: 1,
                    name: "wrong-version".into(),
                    version: "1".into(),
                },
            )
            .await;
        });
    assert!(matches!(
        declarations,
        Err(TransportError::Protocol(ref message))
            if message.contains("wrong handshake phase or version")
    ));
    assert!(matches!(driver_result, Err(TransportError::Protocol(_))));

    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (driver_result, declarations, ()) =
        tokio::join!(driver.run(), endpoint.declarations(), async {
            peer.write_all(&[0, 0, 0, 1, 0xff])
                .await
                .expect("malformed bytes");
            peer.flush().await.expect("flush");
        });
    assert!(matches!(declarations, Err(TransportError::Protocol(_))));
    assert!(matches!(driver_result, Err(TransportError::Protocol(_))));

    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (driver_result, declarations, ()) =
        tokio::join!(driver.run(), endpoint.declarations(), async {
            send(
                &mut peer,
                Frame::Hello {
                    protocol_version: 2,
                    name: "eof".into(),
                    version: "1".into(),
                },
            )
            .await;
            let _ = read(&mut peer).await;
            peer.shutdown().await.expect("eof");
        });
    assert!(matches!(
        declarations,
        Err(TransportError::Io(ref message)) if message.contains("EOF")
    ));
    assert!(matches!(driver_result, Err(TransportError::Io(_))));

    let policy = TransportPolicy {
        declarations: 1,
        ..TransportPolicy::default()
    };
    let (Connection { endpoint, driver }, mut peer) = connect(&application, policy);
    let (driver_result, declarations, ()) =
        tokio::join!(driver.run(), endpoint.declarations(), async {
            send(
                &mut peer,
                Frame::Hello {
                    protocol_version: 2,
                    name: "capacity".into(),
                    version: "1".into(),
                },
            )
            .await;
            let _ = read(&mut peer).await;
            for _ in 0..2 {
                send(
                    &mut peer,
                    Frame::Declaration {
                        kind: DeclarationKind::Event,
                        value: json!("session_start"),
                    },
                )
                .await;
            }
        });
    assert_eq!(declarations, Err(TransportError::Capacity));
    assert_eq!(driver_result, Err(TransportError::Capacity));
}

#[tokio::test(flavor = "current_thread")]
async fn pending_dispatch_retains_actual_transport_cause_instead_of_closed() {
    let application = quiet();

    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (driver_result, ()) = tokio::join!(driver.run(), async {
        tokio::join!(
            async {
                started_call(&mut peer).await;
                peer.write_all(&[0, 0, 0, 1, 0xff])
                    .await
                    .expect("malformed");
                peer.flush().await.expect("flush");
            },
            async {
                let ticket = ready_command(&endpoint, "boom").await;
                assert!(matches!(
                    ticket.result().await,
                    Err(TransportError::Protocol(_))
                ));
                assert!(matches!(
                    endpoint.command("after".into(), String::new()).await,
                    Err(TransportError::Protocol(_))
                ));
            }
        );
    });
    assert!(matches!(driver_result, Err(TransportError::Protocol(_))));

    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let (driver_result, ()) = tokio::join!(driver.run(), async {
        tokio::join!(
            async {
                started_call(&mut peer).await;
                peer.shutdown().await.expect("eof");
            },
            async {
                let ticket = ready_command(&endpoint, "eof").await;
                assert!(matches!(
                    ticket.result().await,
                    Err(TransportError::Io(ref message)) if message.contains("EOF")
                ));
                assert!(matches!(
                    endpoint.command("after".into(), String::new()).await,
                    Err(TransportError::Io(ref message)) if message.contains("EOF")
                ));
            }
        );
    });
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let work = async {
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
                            setup: Some(RegistrationId::new(1).expect("slot")),
                            with_session: None,
                        },
                    },
                )
                .await;
                let _ = read(&mut peer).await;
                let Frame::SetupInvoke {
                    mut address,
                    manager,
                } = read(&mut peer).await
                else {
                    panic!("setup");
                };
                address.owner.request = request(2);
                send(
                    &mut peer,
                    Frame::SetupComplete {
                        address,
                        manager,
                        outcome: CallbackOutcome::Ok,
                    },
                )
                .await;
                std::future::pending::<()>().await;
            },
            async {
                endpoint.ready().await.expect("ready");
                let _ = endpoint
                    .command("replace".into(), String::new())
                    .await
                    .expect("command")
                    .result()
                    .await;
                std::future::pending::<()>().await;
            }
        );
    };
    assert!(matches!(
        driver.drive_until(work).await,
        Err(TransportError::Protocol(_))
    ));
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
    let (Connection { endpoint, driver }, mut peer) = connect(&application, policy);
    let work = async {
        tokio::join!(
            async {
                started_call(&mut peer).await;
                for id in 1..=2 {
                    send(
                        &mut peer,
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
                        matches!(read(&mut peer).await, Frame::ServiceComplete { owner: key, .. } if key.request == request(id))
                    );
                }
                send(
                    &mut peer,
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
            async {
                endpoint.ready().await.expect("ready");
                let _ = endpoint
                    .command("metadata".into(), String::new())
                    .await
                    .expect("command")
                    .result()
                    .await;
                std::future::pending::<()>().await;
            }
        );
    };
    assert!(matches!(
        driver.drive_until(work).await,
        Err(TransportError::Capacity)
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn replay_after_compaction_is_rejected() {
    let application = quiet();
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    let work = async {
        tokio::join!(
            async {
                started_call(&mut peer).await;
                finish_call(&mut peer, 1, Value::Null).await;
                send(&mut peer, complete(1, Value::Null)).await;
                std::future::pending::<()>().await;
            },
            async {
                command_result(&endpoint, "replay").await;
                std::future::pending::<()>().await;
            }
        );
    };
    assert!(matches!(
        driver.drive_until(work).await,
        Err(TransportError::Protocol(_))
    ));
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver
        .drive_until(async {
            tokio::join!(
                async {
                    send(
                        &mut peer,
                        Frame::Hello {
                            protocol_version: 2,
                            name: "declarations".into(),
                            version: "1".into(),
                        },
                    )
                    .await;
                    let _ = read(&mut peer).await;
                    send(
                        &mut peer,
                        Frame::Declaration {
                            kind: DeclarationKind::Event,
                            value: json!("session_start"),
                        },
                    )
                    .await;
                    send(&mut peer, Frame::Ready).await;
                },
                async {
                    let declarations = endpoint.declarations().await.expect("declarations");
                    assert_eq!(
                        declarations,
                        vec![(DeclarationKind::Event, json!("session_start"))]
                    );
                }
            );
        })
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
    let (Connection { endpoint, driver }, mut peer) =
        connect(&application, TransportPolicy::default());
    driver.drive_until(async {
        tokio::join!(async {
            started_call(&mut peer).await;
            send(&mut peer, Frame::LifecycleCall { access: access(1, 1), request: request(1), action: LifecycleAction::WaitForIdle }).await;
            send(&mut peer, Frame::LifecycleCall { access: access(1, 1), request: request(2), action: LifecycleAction::NewSession {
                parent_session: None, setup: None, with_session: None,
            } }).await;
            assert!(matches!(read(&mut peer).await, Frame::GenerationAdvanced { current, .. } if current == generation(2)));
            assert!(matches!(read(&mut peer).await, Frame::LifecycleResult { owner: key, .. } if key == owner(1, 2)));
            send(&mut peer, Frame::ServiceCall { access: access(1, 1), request: request(3), service: Service::Context,
                method: "get_cwd".into(), params: None }).await;
            assert!(matches!(read(&mut peer).await, Frame::ServiceComplete { owner: key, outcome: CallbackOutcome::Error(error), .. }
                if key == owner(1, 3) && error.code == "stale_context"));
            release.send(()).expect("release");
            assert!(matches!(read(&mut peer).await, Frame::LifecycleResult { owner: key, .. } if key == owner(1, 1)));
            finish_call(&mut peer, 1, Value::Null).await;
        }, async {
            command_result(&endpoint, "replace").await;
        });
    }).await.expect("drive");
}
