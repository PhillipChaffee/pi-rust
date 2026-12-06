#![expect(clippy::expect_used, reason = "fixture failures must fail the test")]
#![expect(
    clippy::panic,
    reason = "unexpected application requests fail the fixture"
)]

use std::cell::Cell;
use std::process::Stdio;
use std::rc::Rc;

use serde_json::json;
use tempfile::TempDir;
use tokio::process::{Child, Command};

use super::super::support::*;
use super::super::*;
use crate::session_manager::SessionManager;

struct Peer {
    root: TempDir,
    steps: Vec<Value>,
}

impl Peer {
    fn new() -> Self {
        Self {
            root: TempDir::new().expect("fixture directory"),
            steps: Vec::new(),
        }
    }

    fn frame(&mut self, direction: &str, frame: Frame) {
        let name = format!("{}.bin", self.steps.len());
        let bytes = encode_frame(&frame).expect("fixture frame");
        drop(frame);
        std::fs::write(self.root.path().join(&name), bytes).expect("write frame");
        self.steps.push(json!({(direction): name}));
    }

    fn send(&mut self, frame: Frame) {
        self.frame("send", frame);
    }

    fn expect(&mut self, frame: Frame) {
        self.frame("expect", frame);
    }

    fn handshake(&mut self) {
        self.send(Frame::Hello {
            protocol_version: 2,
            name: "pipe-peer".into(),
            version: "1".into(),
        });
        self.expect(Frame::Welcome {
            protocol_version: 2,
        });
        self.send(Frame::Ready);
    }

    fn retired(&mut self, call: CallId, reason: RetireReason) {
        self.expect(Frame::ScopeRetired {
            scope: ScopeId::Dispatch(call),
            reason,
        });
    }

    fn shutdown(&mut self) {
        self.expect(Frame::Shutdown);
        self.steps.push(json!({"eof":true}));
        self.steps.push(json!({"mark":"finished"}));
    }

    fn spawn(&self) -> Child {
        std::fs::write(
            self.root.path().join("plan.json"),
            serde_json::to_vec(&self.steps).expect("plan"),
        )
        .expect("write plan");
        Command::new("python3")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/common/native_v2_peer.py"
            ))
            .arg(self.root.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn fixture peer")
    }

    fn finished(&self) -> bool {
        self.root.path().join("finished").exists()
    }

    fn connect<'a>(&self, application: &'a dyn LocalApplication) -> Connection<'a> {
        Connection::host(self.spawn(), TransportPolicy::default(), application).expect("connect")
    }
}

async fn run_bounded(
    driver: Driver<'_>,
    work: impl Future<Output = ()>,
    seconds: u64,
    message: &str,
) -> Result<Closed, TransportError> {
    let (closed, ()) = tokio::time::timeout(Duration::from_secs(seconds), async {
        tokio::join!(driver.run(), work)
    })
    .await
    .expect(message);
    closed
}

async fn run_reaped(
    driver: Driver<'_>,
    work: impl Future<Output = ()>,
    seconds: u64,
    message: &str,
) {
    assert!(
        run_bounded(driver, work, seconds, message)
            .await
            .expect("closed")
            .reaped
    );
}

fn dispatch(id: u64, epoch: u64, operation: Dispatch) -> Frame {
    Frame::Dispatch {
        call: call(id),
        generation: generation(epoch),
        operation,
    }
}

fn command(name: &str) -> Dispatch {
    Dispatch::Command {
        name: name.into(),
        args: String::new(),
    }
}

fn continuation_peer() -> (Peer, ContextSnapshot, Access) {
    let address = CallbackAddress {
        owner: owner(1, 1),
        registration: RegistrationId::new(1).expect("registration"),
        invocation: InvocationId::new(1).expect("invocation"),
        generation: generation(2),
    };
    let snapshot = snapshot("/replacement");
    let continuation = Access {
        call: call(1),
        scope: ScopeId::Continuation(address.invocation),
        generation: generation(2),
    };
    let nested_owner = RequestKey {
        scope: continuation.scope,
        request: request(2),
    };
    let mut peer = Peer::new();
    peer.handshake();
    peer.expect(dispatch(1, 1, command("replace")));
    peer.send(Frame::LifecycleCall {
        access: access(1, 1),
        request: request(1),
        action: LifecycleAction::NewSession {
            parent_session: None,
            setup: None,
            with_session: Some(address.registration),
        },
    });
    peer.expect(Frame::GenerationAdvanced {
        previous: generation(1),
        current: generation(2),
    });
    peer.expect(Frame::WithSessionInvoke {
        address,
        context: Box::new(snapshot.clone()),
    });
    peer.send(Frame::ServiceCall {
        access: continuation,
        request: nested_owner.request,
        service: Service::Context,
        method: "cwd".into(),
        params: None,
    });
    peer.expect(Frame::ServiceComplete {
        owner: nested_owner,
        value: json!("/replacement"),
        outcome: CallbackOutcome::Ok,
    });
    peer.send(Frame::WithSessionComplete {
        address,
        outcome: CallbackOutcome::Ok,
    });
    peer.expect(Frame::ScopeRetired {
        scope: continuation.scope,
        reason: RetireReason::Completed,
    });
    peer.expect(Frame::LifecycleResult {
        owner: owner(1, 1),
        value: LifecycleValue::Replacement { cancelled: false },
    });
    peer.send(complete(1, Value::Null));
    peer.retired(call(1), RetireReason::Completed);
    peer.shutdown();
    (peer, snapshot, continuation)
}

#[tokio::test(flavor = "current_thread")]
async fn real_child_continuation_keeps_fresh_authority_after_retirement() {
    let (peer, snapshot, continuation) = continuation_peer();
    let application = Application {
        begin: Box::new(move |request| {
            let snapshot = snapshot.clone();
            Box::pin(async move {
                match request {
                    ApplicationRequest::Lifecycle { context, .. } => {
                        context.endpoint.retire();
                        let applied = context.applied().await.expect("applied generation");
                        assert_eq!(
                            applied.with_session(snapshot).await.expect("continuation"),
                            CallbackOutcome::Ok
                        );
                        ApplicationCompletion::Lifecycle(Ok(LifecycleValue::Replacement {
                            cancelled: false,
                        }))
                    }
                    ApplicationRequest::Service { context, .. } => {
                        assert_eq!(context.access(), continuation);
                        ApplicationCompletion::Service(ServiceReply {
                            value: json!("/replacement"),
                            outcome: CallbackOutcome::Ok,
                            signal: None,
                        })
                    }
                    ApplicationRequest::Message { .. } => panic!("unexpected message"),
                }
            })
        }),
    };
    let Connection { endpoint, driver } = peer.connect(&application);
    let work = async {
        command_result(&endpoint, "replace").await;
    };
    run_reaped(
        driver,
        work,
        10,
        "retained native continuation must complete",
    )
    .await;
    assert!(peer.finished());
}

#[tokio::test(flavor = "current_thread")]
async fn real_child_delivers_reverse_results_to_their_own_calls() {
    let mut peer = Peer::new();
    peer.handshake();
    peer.expect(dispatch(1, 1, command("first")));
    peer.expect(dispatch(2, 1, command("second")));
    peer.send(complete(2, json!("second")));
    peer.retired(call(2), RetireReason::Completed);
    peer.send(complete(1, json!("first")));
    peer.retired(call(1), RetireReason::Completed);
    peer.shutdown();
    let application = quiet();
    let Connection { endpoint, driver } = peer.connect(&application);
    let work = async {
        endpoint.ready().await.expect("ready");
        let first = endpoint
            .command("first".into(), String::new())
            .await
            .expect("first");
        let second = endpoint
            .command("second".into(), String::new())
            .await
            .expect("second");
        assert_eq!(
            second.result().await.expect("second result").value,
            json!("second")
        );
        assert_eq!(
            first.result().await.expect("first result").value,
            json!("first")
        );
        endpoint.retire();
    };
    run_reaped(driver, work, 10, "bounded real-pipe routing").await;
    assert!(peer.finished(), "the peer observed complete ordered frames");
}

#[tokio::test(flavor = "current_thread")]
async fn retiring_real_child_handles_nested_event_while_command_awaits_host() {
    let mut peer = Peer::new();
    peer.handshake();
    peer.expect(dispatch(1, 1, command("replace")));
    peer.send(Frame::LifecycleCall {
        access: access(1, 1),
        request: request(1),
        action: LifecycleAction::WaitForIdle,
    });
    peer.expect(dispatch(
        2,
        1,
        Dispatch::Event {
            channel: "session_start".into(),
            payload: Value::Null,
        },
    ));
    peer.send(complete(2, json!("nested")));
    peer.retired(call(2), RetireReason::Completed);
    peer.expect(Frame::LifecycleResult {
        owner: owner(1, 1),
        value: LifecycleValue::Unit,
    });
    peer.send(complete(1, json!("outer")));
    peer.retired(call(1), RetireReason::Completed);
    peer.shutdown();
    let nested = Rc::new(Cell::new(false));
    let nested_in_app = nested.clone();
    let application = Application {
        begin: Box::new(move |request| {
            let nested = nested_in_app.clone();
            Box::pin(async move {
                let ApplicationRequest::Lifecycle { context, .. } = request else {
                    panic!("expected lifecycle work");
                };
                context.endpoint.retire();
                assert!(matches!(
                    context
                        .endpoint
                        .command("not-admitted".into(), String::new())
                        .await,
                    Err(TransportError::Retiring)
                ));
                let result = context
                    .event("session_start".into(), Value::Null)
                    .await
                    .expect("request-bound event")
                    .result()
                    .await
                    .expect("nested result");
                assert_eq!(result.value, json!("nested"));
                nested.set(true);
                ApplicationCompletion::Lifecycle(Ok(LifecycleValue::Unit))
            })
        }),
    };
    let Connection { endpoint, driver } = peer.connect(&application);
    let work = async {
        let result = command_result(&endpoint, "replace").await;
        assert_eq!(result.value, json!("outer"));
    };
    run_reaped(
        driver,
        work,
        10,
        "nested dispatch must not wait on the parent call",
    )
    .await;
    assert!(nested.get());
    assert!(peer.finished());
}

#[tokio::test(flavor = "current_thread")]
async fn shutdown_reaps_real_child_with_pending_host_work_and_ignored_term() {
    let mut peer = Peer::new();
    peer.handshake();
    peer.expect(dispatch(1, 1, command("hang")));
    peer.steps.push(json!({"ignore_term":true}));
    peer.send(Frame::ServiceCall {
        access: access(1, 1),
        request: request(1),
        service: Service::Ui,
        method: "confirm".into(),
        params: None,
    });
    peer.steps.push(json!({"hang":true}));
    let (started, mut waiting) = watch::channel(false);
    let application = Application {
        begin: Box::new(move |_| {
            started.send_replace(true);
            Box::pin(std::future::pending())
        }),
    };
    let policy = TransportPolicy {
        shutdown_grace: Duration::from_millis(500),
        ..TransportPolicy::default()
    };
    let Connection { endpoint, driver } =
        Connection::host(peer.spawn(), policy, &application).expect("connect");
    let work = async {
        let ticket = ready_command(&endpoint, "hang").await;
        waiting
            .wait_for(|started| *started)
            .await
            .expect("host work started");
        endpoint.shutdown();
        assert!(matches!(ticket.result().await, Err(TransportError::Closed)));
    };
    run_reaped(driver, work, 5, "shutdown must not await the UI future").await;
}

#[tokio::test(flavor = "current_thread")]
async fn malformed_real_child_releases_pending_call_and_is_reaped() {
    let mut peer = Peer::new();
    peer.handshake();
    peer.expect(dispatch(1, 1, command("malformed")));
    std::fs::write(peer.root.path().join("malformed.bin"), [0, 0, 0, 1, 0xff])
        .expect("malformed frame");
    peer.steps.push(json!({"send":"malformed.bin"}));
    peer.steps.push(json!({"hang":true}));
    let application = quiet();
    let Connection { endpoint, driver } = peer.connect(&application);
    let work = async {
        let ticket = ready_command(&endpoint, "malformed").await;
        assert!(matches!(ticket.result().await, Err(TransportError::Closed)));
    };
    let closed = run_bounded(
        driver,
        work,
        5,
        "malformed child must not retain a pending call",
    )
    .await;
    assert!(matches!(closed, Err(TransportError::Protocol(_))));
}

fn pending_callback_peer(manager: Option<ManagerTransfer>) -> Peer {
    let address = CallbackAddress {
        owner: owner(1, 1),
        registration: RegistrationId::new(1).expect("registration"),
        invocation: InvocationId::new(1).expect("invocation"),
        generation: generation(2),
    };
    let mut peer = Peer::new();
    peer.handshake();
    peer.expect(dispatch(1, 1, command("cancel")));
    let setup = manager.is_some();
    peer.send(Frame::LifecycleCall {
        access: access(1, 1),
        request: request(1),
        action: LifecycleAction::NewSession {
            parent_session: None,
            setup: setup.then_some(address.registration),
            with_session: (!setup).then_some(address.registration),
        },
    });
    peer.expect(Frame::GenerationAdvanced {
        previous: generation(1),
        current: generation(2),
    });
    peer.expect(manager.map_or_else(
        || Frame::WithSessionInvoke {
            address,
            context: Box::new(snapshot("/callback")),
        },
        |manager| Frame::SetupInvoke { address, manager },
    ));
    peer.send(Frame::DispatchUpdate {
        call: call(1),
        value: json!("callback owns execution"),
    });
    peer.expect(Frame::CancelScope {
        scope: access(1, 1).scope,
    });
    peer.retired(call(1), RetireReason::Cancelled);
    peer.shutdown();
    peer
}

async fn cancel_native_callback(setup: bool) {
    let manager = setup.then(|| {
        ManagerTransfer::take(
            SessionManager::in_memory(Some("/callback"), None, None).expect("manager"),
        )
    });
    let peer = pending_callback_peer(manager.clone());
    let application = Application {
        begin: Box::new(move |request| {
            let manager = manager.clone();
            Box::pin(async move {
                let ApplicationRequest::Lifecycle { context, .. } = request else {
                    panic!("expected lifecycle");
                };
                let applied = context.applied().await.expect("generation advanced");
                match manager {
                    Some(manager) => {
                        let _ = applied.setup(manager).await;
                    }
                    None => {
                        let _ = applied.with_session(snapshot("/callback")).await;
                    }
                }
                panic!("cancelled callback application must not resume");
            })
        }),
    };
    let Connection { endpoint, driver } = peer.connect(&application);
    let work = async {
        let mut ticket = ready_command(&endpoint, "cancel").await;
        assert_eq!(
            ticket.update().await,
            Some(json!("callback owns execution"))
        );
        endpoint.retire();
        ticket.cancel();
        assert!(matches!(
            ticket.result().await,
            Err(TransportError::Cancelled)
        ));
    };
    run_reaped(
        driver,
        work,
        5,
        "callback cancellation cannot wait for completion",
    )
    .await;
    assert!(peer.finished());
}

#[tokio::test(flavor = "current_thread")]
async fn real_child_setup_ownership_can_be_cancelled_without_recovery() {
    cancel_native_callback(true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn real_child_continuation_can_be_cancelled_without_waiting_for_its_return() {
    cancel_native_callback(false).await;
}
