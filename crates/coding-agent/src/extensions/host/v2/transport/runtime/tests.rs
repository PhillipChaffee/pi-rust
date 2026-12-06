#![expect(clippy::expect_used, reason = "fixture failures must fail the test")]

use std::cell::Cell;
use std::path::PathBuf;
use std::process::Stdio;
use std::rc::Rc;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::sync::{Notify, watch};

use super::super::support::{assert_pid_reaped, raw_frame, read_pid_file, wait_for_pid_exit};
use super::super::{
    Access, ApplicationCompletion, ApplicationRequest, CallId, CallbackOutcome, DeclarationKind,
    Dispatch, DispatchTicket, Frame, Generation, LocalFuture, ProcessHandle, RemoteError,
    RequestKey, RetireReason, ScopeId, Service, encode_frame, io::ProcessState,
};
use super::*;
use crate::extensions::host::spawn::{ExtensionLoader, NativeExtensionBackend};
use crate::extensions::host::v2::RequestId;
use crate::extensions::reasons::ExtensionMode;
use crate::extensions::runner::{
    CommandContextActions, ExtensionCommandContext, ExtensionErrorListener,
};
use crate::extensions::runtime::{ContextActions, ExtensionError, HandlerContext};
use crate::model_registry::ModelRegistry;
use crate::model_runtime::{CreateModelRuntimeOptions, ModelRuntime};
use crate::session_manager::SessionManager;
use pi_ai::auth::credential_store::InMemoryCredentialStore;

struct LocalProbe {
    application: NativeApplication,
    completions: Rc<Cell<usize>>,
}

impl LocalApplication for LocalProbe {
    fn begin(&self, request: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion> {
        Box::pin(async move {
            tokio::task::yield_now().await;
            let result = self.application.begin(request).await;
            self.completions.set(self.completions.get() + 1);
            result
        })
    }
}

fn service_probe_peer() -> ScriptedPeer {
    let call = CallId::new(1).expect("call");
    let generation = Generation::new(1).expect("generation");
    let scope = ScopeId::Dispatch(call);
    let request = RequestId::new(1).expect("request");
    ScriptedPeer::from_frames(
        vec![
            (
                "send",
                Frame::Hello {
                    protocol_version: 2,
                    name: "local-probe".to_owned(),
                    version: "1".to_owned(),
                },
            ),
            (
                "expect",
                Frame::Welcome {
                    protocol_version: 2,
                },
            ),
            ("send", Frame::Ready),
            (
                "expect",
                Frame::Dispatch {
                    call,
                    generation,
                    operation: Dispatch::Command {
                        name: "probe".to_owned(),
                        args: String::new(),
                    },
                },
            ),
            (
                "send",
                Frame::ServiceCall {
                    access: Access {
                        call,
                        scope,
                        generation,
                    },
                    request,
                    service: Service::Context,
                    method: "cwd".to_owned(),
                    params: None,
                },
            ),
            (
                "expect",
                Frame::ServiceComplete {
                    owner: RequestKey { scope, request },
                    value: Value::Null,
                    outcome: CallbackOutcome::Error(RemoteError {
                        code: "unsupported".to_owned(),
                        message: "No admitted host capability".to_owned(),
                        stack: None,
                    }),
                },
            ),
            (
                "send",
                Frame::DispatchComplete {
                    call,
                    result: json!("actual child completed"),
                    outcome: CallbackOutcome::Ok,
                },
            ),
            (
                "expect",
                Frame::ScopeRetired {
                    scope,
                    reason: RetireReason::Completed,
                },
            ),
            ("expect", Frame::Shutdown),
        ],
        false,
    )
}

async fn attach_and_dispatch(
    client: &NativeHostClient,
    peer: &ScriptedPeer,
    command: &str,
) -> DispatchTicket {
    let (endpoint, _) = client
        .attach(
            peer.entry.to_str().expect("path"),
            peer.root.path().to_str().expect("cwd"),
        )
        .await
        .expect("attach");
    endpoint.declarations().await.expect("handshake");
    endpoint
        .command(command.to_owned(), String::new())
        .await
        .expect("dispatch")
}

fn assert_cleanup_reaped(lifecycle: &RuntimeLifecycle, expected: usize, pids: &[i32]) {
    let report = lifecycle.cleanup_report().expect("actual cleanup report");
    assert_eq!(report.reaped, expected, "{report:?}");
    assert_eq!(report.reap_failed, 0);
    assert_eq!(report.reaping_incomplete, 0);
    assert_eq!(pids.len(), expected);
    for &pid in pids {
        assert_pid_reaped(pid);
    }
}

#[tokio::test]
async fn local_owner_polls_a_genuinely_non_send_borrowed_application_future() {
    let peer = service_probe_peer();
    let lifecycle = RuntimeLifecycle::new();
    let completions = Rc::new(Cell::new(0));
    let peer_ref = &peer;
    NativeHostRuntime::new(lifecycle.clone())
        .run_with_application(
            |client| async move {
                let ticket = attach_and_dispatch(&client, peer_ref, "probe").await;
                assert_eq!(
                    ticket.result().await.expect("child reply").value,
                    json!("actual child completed")
                );
            },
            || {
                let connection = Arc::new(());
                (
                    LocalProbe {
                        application: NativeApplication {
                            connection: connection.clone(),
                        },
                        completions: completions.clone(),
                    },
                    connection,
                )
            },
        )
        .await
        .expect("local host");
    assert_eq!(completions.get(), 1);
    assert_cleanup_reaped(&lifecycle, 1, &[peer.pid().await]);
    assert!(
        peer.root.path().join("finished").is_file(),
        "peer observed exact terminal frames"
    );
}

#[tokio::test]
async fn rejected_attach_handoff_retains_the_supervised_child() {
    let peer = ScriptedPeer::from_frames(Vec::new(), true);
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.ensure_started().expect("coordinator");
    let (sender, mut incoming) = mpsc::channel(1);
    let client = NativeHostClient {
        sender,
        lifecycle: lifecycle.clone(),
    };
    let path = peer.entry.to_string_lossy().into_owned();
    let cwd = peer.root.path().to_string_lossy().into_owned();
    let attach = tokio::spawn(async move { client.attach(&path, &cwd).await });
    let admitted = incoming.recv().await.expect("supervised before handoff");
    let pid = peer.pid().await;
    drop(admitted);
    assert!(
        attach
            .await
            .expect("attach task")
            .err()
            .expect("rejected reply")
            .contains("dropped during attach")
    );
    lifecycle.begin_forced(RuntimeStopReason::Requested);
    lifecycle
        .finished()
        .await
        .ensure_reaped()
        .expect("cleanup completed");
    assert_cleanup_reaped(&lifecycle, 1, &[pid]);
}

#[tokio::test]
async fn local_host_surfaces_incomplete_cleanup_instead_of_success() {
    let peer = ScriptedPeer::from_frames(Vec::new(), true);
    let lifecycle = RuntimeLifecycle::new();
    // Withhold the observation, not kill/wait ownership, so this error branch
    // does not depend on OS scheduler delays.
    let (observation, receive) = watch::channel(ProcessState::Running);
    let result = NativeHostRuntime::new(lifecycle.clone())
        .run(|_| async {
            let parts = lifecycle
                .admit_process(|| {
                    let child = tokio::process::Command::new(&peer.entry)
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::inherit())
                        .kill_on_drop(true)
                        .spawn()
                        .map_err(|error| error.to_string())?;
                    let parts = SupervisedStdio::new(child, Duration::from_millis(100))
                        .map_err(|error| format!("{error:?}"))?;
                    let observed = ProcessHandle {
                        control: parts.process.control.clone(),
                        state: receive,
                        pid: None,
                    };
                    Ok((parts, observed))
                })
                .expect("admitted process");
            let _pid = peer.pid().await;
            drop(parts);
        })
        .await;
    assert!(
        result
            .expect_err("incomplete observation must not produce host success")
            .contains("still reaping")
    );
    drop(observation);
    let report = lifecycle.cleanup_report().expect("report");
    assert_eq!(report.reaped, 0);
    assert_eq!(report.reaping_incomplete, 1);
    assert_eq!(report.reap_failed, 0);
    let pid = peer.pid().await;
    wait_for_pid_exit(pid).await;
    assert_pid_reaped(pid);
}

const SCRIPTED_PEER_BODY: &str = r#"#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True
import json, os, struct, time
from pathlib import Path

root = Path(__file__).parent
tmp = root / "pid.tmp"
tmp.write_text(str(os.getpid()))
tmp.replace(root / "pid")
plan = json.loads((root / "plan.json").read_text())

def read_exact(size):
    result = bytearray()
    while len(result) < size:
        chunk = sys.stdin.buffer.read(size - len(result))
        if not chunk:
            raise EOFError("host closed an incomplete fixture frame")
        result.extend(chunk)
    return bytes(result)

for step in plan:
    if "send" in step:
        try:
            sys.stdout.buffer.write((root / step["send"]).read_bytes())
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            sys.exit(0)
    elif "send_repeat" in step:
        data = (root / step["send_repeat"]["file"]).read_bytes()
        try:
            for _ in range(int(step["send_repeat"]["count"])):
                sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            sys.exit(0)
    elif "expect" in step:
        prefix = read_exact(4)
        size = struct.unpack(">I", prefix)[0]
        actual = prefix + read_exact(size)
        assert actual == (root / step["expect"]).read_bytes(), step["expect"]
    elif "expect_any" in step:
        prefix = read_exact(4)
        size = struct.unpack(">I", prefix)[0]
        _ = read_exact(size)
    elif "wait" in step:
        target = root / step["wait"]
        while not target.exists():
            time.sleep(0.005)
    elif "mark" in step:
        (root / step["mark"]).write_text("reached")
    elif "exit" in step:
        sys.exit(int(step["exit"]))
    elif "hang" in step:
        while True:
            time.sleep(1)
    elif "eof" in step:
        assert not sys.stdin.buffer.read(1), "expected the host to close stdin"
    else:
        raise AssertionError(step)
"#;

struct ScriptedPeer {
    root: TempDir,
    entry: PathBuf,
    steps: Vec<Value>,
}

impl ScriptedPeer {
    fn new() -> Self {
        use std::os::unix::fs::PermissionsExt as _;

        let root = TempDir::new().expect("scripted peer root");
        let entry = root.path().join("peer");
        std::fs::write(&entry, SCRIPTED_PEER_BODY).expect("write scripted peer");
        std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        Self {
            root,
            entry,
            steps: Vec::new(),
        }
    }

    fn from_frames(frames: Vec<(&str, Frame)>, linger: bool) -> Self {
        let mut peer = Self::new();
        for (direction, frame) in frames {
            let name = peer.write_frame(&frame);
            peer.steps.push(json!({direction: name}));
        }
        if linger {
            peer.hang();
        } else {
            peer.steps.push(json!({"eof": true}));
            peer.mark("finished");
        }
        peer.seal();
        peer
    }

    fn write_frame(&self, frame: &Frame) -> String {
        let name = format!("{}.bin", self.steps.len());
        std::fs::write(
            self.root.path().join(&name),
            encode_frame(frame).expect("encode frame"),
        )
        .expect("write frame");
        name
    }

    fn write_raw(&self, bytes: &[u8]) -> String {
        let name = format!("{}.bin", self.steps.len());
        std::fs::write(self.root.path().join(&name), bytes).expect("write raw");
        name
    }

    fn send(&mut self, frame: &Frame) {
        let name = self.write_frame(frame);
        self.steps.push(json!({"send": name}));
    }

    fn send_repeat(&mut self, frame: &Frame, count: usize) {
        let name = self.write_frame(frame);
        self.steps
            .push(json!({"send_repeat": {"file": name, "count": count}}));
    }

    fn send_raw(&mut self, bytes: &[u8]) {
        let name = self.write_raw(bytes);
        self.steps.push(json!({"send": name}));
    }

    fn expect(&mut self, frame: &Frame) {
        let name = self.write_frame(frame);
        self.steps.push(json!({"expect": name}));
    }

    fn expect_any(&mut self) {
        self.steps.push(json!({"expect_any": true}));
    }

    fn handshake(&mut self, name: &str) {
        self.send(&Frame::Hello {
            protocol_version: 2,
            name: name.to_owned(),
            version: "1".to_owned(),
        });
        self.expect(&Frame::Welcome {
            protocol_version: 2,
        });
    }

    fn wait_file(&mut self, name: &str) {
        self.steps.push(json!({"wait": name}));
    }

    fn mark(&mut self, name: &str) {
        self.steps.push(json!({"mark": name}));
    }

    fn exit(&mut self, code: i32) {
        self.steps.push(json!({"exit": code}));
    }

    fn hang(&mut self) {
        self.steps.push(json!({"hang": true}));
    }

    fn expect_shutdown_and_finish(&mut self) {
        self.expect(&Frame::Shutdown);
        self.steps.push(json!({"eof": true}));
        self.mark("finished");
    }

    fn seal(&self) {
        std::fs::write(
            self.root.path().join("plan.json"),
            serde_json::to_vec(&self.steps).expect("encode plan"),
        )
        .expect("write plan");
    }

    fn path_string(&self) -> String {
        self.entry.to_string_lossy().into_owned()
    }

    fn trigger(&self, name: &str) {
        std::fs::write(self.root.path().join(name), b"go").expect("trigger");
    }

    async fn pid(&self) -> i32 {
        read_pid_file(&self.root.path().join("pid")).await
    }

    async fn wait_mark(&self, name: &str) {
        tokio::time::timeout(Duration::from_secs(30), async {
            while !self.root.path().join(name).is_file() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("scripted peer mark");
    }
}

async fn test_handler_context(cwd: &str) -> HandlerContext {
    let runtime = ModelRuntime::create(CreateModelRuntimeOptions {
        credentials: Some(Arc::new(InMemoryCredentialStore::default())),
        models_path: Some(None),
        allow_model_network: false,
        refresh_on_create: Some(false),
        ..CreateModelRuntimeOptions::default()
    })
    .await
    .expect("offline model runtime");
    HandlerContext::new(
        cwd.to_owned(),
        ExtensionMode::Print,
        None,
        SessionManager::in_memory(Some(cwd), None, None).expect("manager"),
        ModelRegistry::new(runtime),
        Arc::new(|| Ok(())),
        Arc::new(ContextActions::default()),
    )
}

async fn bind_collecting_loader(
    client: NativeHostClient,
    cwd: &str,
    captured: &Arc<Mutex<Vec<ExtensionError>>>,
) -> (ExtensionLoader, HandlerContext) {
    let loader = ExtensionLoader::with_backend(NativeExtensionBackend::InactiveV2(client));
    let context = test_handler_context(cwd).await;
    let sink = captured.clone();
    loader.bind(
        context.clone(),
        Some(Arc::new(move |error: &ExtensionError| {
            sink.lock().expect("captured errors").push(error.clone());
        })),
    );
    (loader, context)
}

fn assert_bootstrap_error(message: &str, expected_cause: &str) {
    assert!(
        message.contains("native handshake failed") && message.contains(expected_cause),
        "expected {expected_cause} in {message}"
    );
}

#[tokio::test]
async fn loader_bootstrap_diagnostics_preserve_version_protocol_io_and_capacity_causes() {
    let workdir = TempDir::new().expect("workdir");
    let cwd = workdir.path().to_string_lossy().into_owned();

    let mut wrong_version = ScriptedPeer::new();
    wrong_version.send_raw(&raw_frame(&json!({
        "type": "hello",
        "protocol_version": 1,
        "name": "wrong-version",
        "version": "1",
    })));
    wrong_version.hang();
    wrong_version.seal();

    let mut malformed = ScriptedPeer::new();
    malformed.send_raw(&[0, 0, 0, 1, 0xff]);
    malformed.hang();
    malformed.seal();

    let mut bootstrap_eof = ScriptedPeer::new();
    bootstrap_eof.handshake("eof-before-ready");
    bootstrap_eof.exit(0);
    bootstrap_eof.seal();

    let mut capacity = ScriptedPeer::new();
    capacity.handshake("too-many-declarations");
    capacity.send_repeat(
        &Frame::Declaration {
            kind: DeclarationKind::Event,
            value: json!("session_start"),
        },
        1025,
    );
    capacity.hang();
    capacity.seal();

    let paths = vec![
        wrong_version.path_string(),
        malformed.path_string(),
        bootstrap_eof.path_string(),
        capacity.path_string(),
    ];
    let relay_errors: Arc<Mutex<Vec<ExtensionError>>> = Arc::default();
    let lifecycle = RuntimeLifecycle::new();
    let mut pids = Vec::new();
    NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async {
            let (loader, _) = bind_collecting_loader(client, &cwd, &relay_errors).await;
            let result = loader.load(&paths, &cwd, None).await;
            assert!(result.extensions.is_empty(), "{:?}", result.errors);
            assert_eq!(result.errors.len(), 4, "{:?}", result.errors);
            assert_bootstrap_error(
                &result.errors[0].error,
                "v2 requires exact protocol_version 2",
            );
            assert_bootstrap_error(&result.errors[1].error, "protocol error");
            assert!(!result.errors[1].error.contains("protocol_version"));
            assert_bootstrap_error(&result.errors[2].error, "io error");
            assert_bootstrap_error(&result.errors[3].error, "capacity");
            pids.push(wrong_version.pid().await);
            pids.push(malformed.pid().await);
            pids.push(bootstrap_eof.pid().await);
            pids.push(capacity.pid().await);
        })
        .await
        .expect("bootstrap load failures must not fail the host");
    assert!(
        relay_errors.lock().expect("relay errors").is_empty(),
        "bootstrap failures must report via load errors without stray transport diagnostics"
    );
    assert_cleanup_reaped(&lifecycle, 4, &pids);
}

fn build_idle_failure_peers() -> (ScriptedPeer, ScriptedPeer, ScriptedPeer, ScriptedPeer) {
    let mut early_exit = ScriptedPeer::new();
    early_exit.handshake("early-exit");
    early_exit.send(&Frame::Ready);
    early_exit.wait_file("go");
    early_exit.exit(0);
    early_exit.seal();

    let mut malformed = ScriptedPeer::new();
    malformed.handshake("idle-malformed");
    malformed.send(&Frame::Ready);
    malformed.wait_file("go");
    malformed.send_raw(&[0, 0, 0, 1, 0xff]);
    malformed.hang();
    malformed.seal();

    let mut idle_exit = ScriptedPeer::new();
    idle_exit.handshake("idle-exit");
    idle_exit.send(&Frame::Ready);
    idle_exit.wait_file("go");
    idle_exit.exit(0);
    idle_exit.seal();

    let mut healthy = ScriptedPeer::new();
    healthy.handshake("healthy-sibling");
    healthy.send(&Frame::Declaration {
        kind: DeclarationKind::Command,
        value: json!({"name": "ping"}),
    });
    healthy.send(&Frame::Ready);
    healthy.expect_any();
    let call_one = CallId::new(1).expect("call");
    healthy.send(&Frame::DispatchComplete {
        call: call_one,
        result: json!("pong"),
        outcome: CallbackOutcome::Ok,
    });
    healthy.expect(&Frame::ScopeRetired {
        scope: ScopeId::Dispatch(call_one),
        reason: RetireReason::Completed,
    });
    healthy.expect_shutdown_and_finish();
    healthy.seal();

    (early_exit, malformed, idle_exit, healthy)
}

fn assert_single_transport_diagnostic(errors: &[ExtensionError], path: &str, expected_cause: &str) {
    let entries: Vec<&ExtensionError> = errors
        .iter()
        .filter(|entry| entry.extension_path == path)
        .collect();
    assert_eq!(entries.len(), 1, "{errors:?}");
    assert_eq!(entries[0].event, "transport");
    assert!(entries[0].error.contains(expected_cause), "{entries:?}");
}

fn assert_idle_diagnostics(
    errors: &[ExtensionError],
    early_path: &str,
    malformed_path: &str,
    idle_exit_path: &str,
    healthy_path: &str,
) {
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert_single_transport_diagnostic(errors, early_path, "io error");
    assert_single_transport_diagnostic(errors, malformed_path, "protocol error");
    assert_single_transport_diagnostic(errors, idle_exit_path, "io error");
    assert!(
        !errors
            .iter()
            .any(|entry| entry.extension_path == healthy_path),
        "{errors:?}"
    );
}

async fn invoke_first_command(
    extension: &Arc<crate::extensions::runtime::Extension>,
    context: HandlerContext,
) {
    let command = extension
        .commands
        .lock()
        .expect("commands")
        .first()
        .expect("registered command")
        .clone();
    let command_context = ExtensionCommandContext::new(context, CommandContextActions::no_ops());
    (command.handler)(String::new(), command_context).await;
}

fn build_reentrant_listener(
    loader: Arc<ExtensionLoader>,
    context: HandlerContext,
    captured: Arc<Mutex<Vec<ExtensionError>>>,
    notify: Arc<Notify>,
    reentrant_bind_done: Arc<AtomicBool>,
) -> ExtensionErrorListener {
    let record_only: ExtensionErrorListener = {
        let captured = captured.clone();
        let notify = notify.clone();
        Arc::new(move |error: &ExtensionError| {
            captured.lock().expect("captured").push(error.clone());
            notify.notify_waiters();
        })
    };
    Arc::new(move |error: &ExtensionError| {
        captured.lock().expect("captured").push(error.clone());
        if !reentrant_bind_done.swap(true, Ordering::SeqCst) {
            loader.bind(context.clone(), Some(record_only.clone()));
        }
        notify.notify_waiters();
    })
}

#[tokio::test]
async fn idle_post_ready_malformed_frame_and_exit_emit_one_diagnostic_unlocked() {
    let workdir = TempDir::new().expect("workdir");
    let cwd = workdir.path().to_string_lossy().into_owned();
    let (early_exit, malformed, idle_exit, healthy) = build_idle_failure_peers();
    let early_path = early_exit.path_string();
    let malformed_path = malformed.path_string();
    let idle_exit_path = idle_exit.path_string();
    let healthy_path = healthy.path_string();

    let captured: Arc<Mutex<Vec<ExtensionError>>> = Arc::default();
    let notify = Arc::new(Notify::new());
    let reentrant_bind_done = Arc::new(AtomicBool::new(false));
    let lifecycle = RuntimeLifecycle::new();
    let mut pids = Vec::new();
    NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async {
            let loader = Arc::new(ExtensionLoader::with_backend(
                NativeExtensionBackend::InactiveV2(client),
            ));
            let first = loader
                .load(std::slice::from_ref(&early_path), &cwd, None)
                .await;
            assert!(first.errors.is_empty(), "{:?}", first.errors);
            let early_pid = early_exit.pid().await;
            pids.push(early_pid);
            early_exit.trigger("go");
            wait_for_pid_exit(early_pid).await;
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }

            let context = test_handler_context(&cwd).await;
            let reentrant_listener = build_reentrant_listener(
                loader.clone(),
                context.clone(),
                captured.clone(),
                notify.clone(),
                reentrant_bind_done.clone(),
            );
            loader.bind(context.clone(), Some(reentrant_listener));

            let batch = loader
                .load(
                    &[
                        early_path.clone(),
                        malformed_path.clone(),
                        idle_exit_path.clone(),
                        healthy_path.clone(),
                    ],
                    &cwd,
                    None,
                )
                .await;
            assert!(batch.errors.is_empty(), "{:?}", batch.errors);
            assert_eq!(batch.extensions.len(), 4);
            pids.push(malformed.pid().await);
            pids.push(idle_exit.pid().await);
            pids.push(healthy.pid().await);

            malformed.trigger("go");
            idle_exit.trigger("go");

            tokio::time::timeout(Duration::from_secs(30), async {
                loop {
                    let notified = notify.notified();
                    if captured.lock().expect("captured").len() >= 3 {
                        break;
                    }
                    notified.await;
                }
            })
            .await
            .expect("all three idle failures must emit diagnostics");

            let healthy_ext = batch.extensions[3].record.clone().expect("healthy record");
            invoke_first_command(&healthy_ext, context).await;

            loader.invalidate().await;
            healthy.wait_mark("finished").await;
        })
        .await
        .expect("idle extension failures must not make the host fatal");

    assert!(
        reentrant_bind_done.load(Ordering::SeqCst),
        "reentrant loader.bind inside listener must complete without lock deadlock"
    );
    let errors = captured.lock().expect("captured");
    assert_idle_diagnostics(
        &errors,
        &early_path,
        &malformed_path,
        &idle_exit_path,
        &healthy_path,
    );
    drop(errors);

    assert_cleanup_reaped(&lifecycle, 4, &pids);
}

#[tokio::test]
async fn pending_command_failure_reports_actual_transport_cause_once() {
    let workdir = TempDir::new().expect("workdir");
    let cwd = workdir.path().to_string_lossy().into_owned();

    let mut peer = ScriptedPeer::new();
    peer.handshake("pending-boom");
    peer.send(&Frame::Declaration {
        kind: DeclarationKind::Command,
        value: json!({"name": "boom"}),
    });
    peer.send(&Frame::Ready);
    peer.expect_any();
    peer.send_raw(&[0, 0, 0, 1, 0xff]);
    peer.hang();
    peer.seal();

    let path = peer.path_string();
    let captured: Arc<Mutex<Vec<ExtensionError>>> = Arc::default();
    let lifecycle = RuntimeLifecycle::new();
    let mut pid = 0;
    NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async {
            let (loader, context) = bind_collecting_loader(client, &cwd, &captured).await;
            let result = loader.load(std::slice::from_ref(&path), &cwd, None).await;
            assert!(result.errors.is_empty(), "{:?}", result.errors);
            pid = peer.pid().await;
            let extension = result.extensions[0].record.clone().expect("record");
            invoke_first_command(&extension, context).await;
            wait_for_pid_exit(pid).await;
        })
        .await
        .expect("pending command transport failure must not fail host");

    let errors = captured.lock().expect("captured");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].extension_path, path);
    assert_eq!(errors[0].event, "command");
    assert!(errors[0].error.contains("protocol error"), "{errors:?}");
    drop(errors);

    assert_cleanup_reaped(&lifecycle, 1, &[pid]);
}

#[tokio::test]
async fn normal_retirement_and_owner_shutdown_remain_quiet() {
    let workdir = TempDir::new().expect("workdir");
    let cwd = workdir.path().to_string_lossy().into_owned();

    let make_healthy = |name: &str| {
        let mut peer = ScriptedPeer::new();
        peer.handshake(name);
        peer.send(&Frame::Ready);
        peer.expect_shutdown_and_finish();
        peer.seal();
        peer
    };
    let retained_out = make_healthy("retained-out");
    let invalidated = make_healthy("invalidated");
    let owner_shutdown = make_healthy("owner-shutdown");

    let captured: Arc<Mutex<Vec<ExtensionError>>> = Arc::default();
    let lifecycle = RuntimeLifecycle::new();
    let mut pids = Vec::new();
    NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async {
            let (loader, _) = bind_collecting_loader(client, &cwd, &captured).await;
            let first = loader
                .load(
                    &[retained_out.path_string(), invalidated.path_string()],
                    &cwd,
                    None,
                )
                .await;
            assert!(first.errors.is_empty(), "{:?}", first.errors);
            pids.push(retained_out.pid().await);
            pids.push(invalidated.pid().await);

            loader
                .retain(std::slice::from_ref(&invalidated.path_string()), &cwd)
                .await;
            retained_out.wait_mark("finished").await;

            loader.invalidate().await;
            invalidated.wait_mark("finished").await;

            let second = loader
                .load(
                    std::slice::from_ref(&owner_shutdown.path_string()),
                    &cwd,
                    None,
                )
                .await;
            assert!(second.errors.is_empty(), "{:?}", second.errors);
            pids.push(owner_shutdown.pid().await);
        })
        .await
        .expect("orderly retirement and owner shutdown");

    assert!(
        captured.lock().expect("captured").is_empty(),
        "expected retirement and shutdown must remain quiet"
    );
    owner_shutdown.wait_mark("finished").await;
    assert_cleanup_reaped(&lifecycle, 3, &pids);
}

fn service_hang_peer(name: &str) -> ScriptedPeer {
    let call = CallId::new(1).expect("call");
    let generation = Generation::new(1).expect("generation");
    let scope = ScopeId::Dispatch(call);
    let request = RequestId::new(1).expect("request");
    let mut peer = ScriptedPeer::new();
    peer.handshake(name);
    peer.send(&Frame::Ready);
    peer.expect_any();
    peer.send(&Frame::ServiceCall {
        access: Access {
            call,
            scope,
            generation,
        },
        request,
        service: Service::Context,
        method: "cwd".to_owned(),
        params: None,
    });
    peer.hang();
    peer.seal();
    peer
}

#[tokio::test]
async fn unexpected_local_task_panic_is_not_swallowed_and_still_reaps_child() {
    struct PanickingApplication;
    impl LocalApplication for PanickingApplication {
        #[expect(
            clippy::panic,
            reason = "explicitly tests local task panic propagation"
        )]
        fn begin(&self, _request: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion> {
            panic!("fixture application panic")
        }
    }

    let peer = service_hang_peer("panic-peer");

    let lifecycle = RuntimeLifecycle::new();
    let peer_ref = &peer;
    let result = NativeHostRuntime::new(lifecycle.clone())
        .run_with_application(
            |client| async move {
                let ticket = attach_and_dispatch(&client, peer_ref, "panic").await;
                let error = ticket
                    .result()
                    .await
                    .expect_err("panicking task must wake pending dispatch with an error");
                assert!(
                    matches!(error, TransportError::Io(ref message) if message.contains("panicked")),
                    "{error:?}"
                );
            },
            || (PanickingApplication, Arc::new(())),
        )
        .await;
    let error = result.expect_err("panicking local task must not return Ok");
    assert!(error.contains("Native host task panicked"), "{error}");
    assert!(error.contains("fixture application panic"), "{error}");
    assert_cleanup_reaped(&lifecycle, 1, &[peer.pid().await]);
}

fn spawn_pending_terminal(
    path: &str,
    tasks: &mut JoinSet<()>,
    task_terminals: &mut HashMap<Id, TerminalState>,
) -> (
    TerminalState,
    Arc<Mutex<Vec<ExtensionError>>>,
    tokio::task::AbortHandle,
) {
    let errors: Arc<Mutex<Vec<ExtensionError>>> = Arc::default();
    let terminal = TerminalState::default();
    let sink = errors.clone();
    terminal.bind_reporter(
        path.to_owned(),
        Arc::new(move |error| {
            sink.lock().expect("errors").push(error);
        }),
    );
    let handle = tasks.spawn_local(std::future::pending::<()>());
    task_terminals.insert(handle.id(), terminal.clone());
    (terminal, errors, handle)
}

#[tokio::test]
async fn unexpected_join_cancellation_is_recorded_while_shutdown_abort_stays_quiet() {
    LocalSet::new()
        .run_until(async {
            let mut tasks = JoinSet::new();
            let mut task_terminals = HashMap::new();
            let mut task_failure = None;

            let (unexpected_terminal, errors, handle) =
                spawn_pending_terminal("ext-unexpected", &mut tasks, &mut task_terminals);
            handle.abort();
            let joined = tasks.join_next_with_id().await.expect("cancelled join");
            record_join_outcome(joined, false, &mut task_terminals, &mut task_failure);
            assert!(
                task_failure
                    .as_deref()
                    .is_some_and(|message| message.contains("terminated unexpectedly")),
                "{task_failure:?}"
            );
            assert!(matches!(
                unexpected_terminal.cause(),
                Some(TransportError::Io(ref message)) if message.contains("terminated unexpectedly")
            ));
            {
                let captured = errors.lock().expect("errors");
                assert_eq!(captured.len(), 1, "{captured:?}");
                assert_eq!(captured[0].extension_path, "ext-unexpected");
                assert_eq!(captured[0].event, "transport");
            }

            let mut shutdown_failure = None;
            let (_shutdown_terminal, quiet_errors, _handle) =
                spawn_pending_terminal("ext-shutdown", &mut tasks, &mut task_terminals);
            tasks.abort_all();
            let joined = tasks.join_next_with_id().await.expect("shutdown abort");
            record_join_outcome(joined, true, &mut task_terminals, &mut shutdown_failure);
            assert!(shutdown_failure.is_none(), "{shutdown_failure:?}");
            assert!(quiet_errors.lock().expect("errors").is_empty());
        })
        .await;
}

struct StringPanickingApp;

impl LocalApplication for StringPanickingApp {
    fn begin(&self, _request: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion> {
        Box::pin(async {
            let expected = 225;
            assert_eq!(0, expected, "owned panic {expected}");
            ApplicationCompletion::Message(CallbackOutcome::Ok)
        })
    }
}

struct ShellSleepPeer {
    root: TempDir,
    entry: PathBuf,
}

impl ShellSleepPeer {
    fn new() -> Self {
        use std::os::unix::fs::PermissionsExt as _;

        let root = TempDir::new().expect("shell peer root");
        let entry = root.path().join("sleep-peer");
        std::fs::write(&entry, "#!/bin/sh\nexec sleep 30\n").expect("write shell peer");
        std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        Self { root, entry }
    }

    fn path_string(&self) -> String {
        self.entry.to_string_lossy().into_owned()
    }

    fn cwd(&self) -> &str {
        self.root.path().to_str().expect("cwd")
    }
}

async fn wait_for_pending_diagnostics(loader: &ExtensionLoader, expected: &[&str]) {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let (_, notify) = loader.pending_diagnostic_paths();
            let notified = notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let (paths, _) = loader.pending_diagnostic_paths();
            if expected
                .iter()
                .all(|resolved| paths.iter().any(|queued| queued == resolved))
            {
                return;
            }
            notified.await;
        }
    })
    .await
    .expect("pre-bind pending diagnostics queued");
}

#[tokio::test]
async fn native_host_client_rejects_missing_binary_closed_channel_and_dropped_attach() {
    let lifecycle = RuntimeLifecycle::new();
    let escaped_client = NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async move {
            assert!(format!("{client:?}").contains("NativeHostClient"));
            let missing_err = client
                .attach("/nonexistent/pi-rust-missing-native-host", "/tmp")
                .await
                .err()
                .expect("missing executable must fail");
            assert!(!missing_err.is_empty());
            client
        })
        .await
        .expect("runtime completes without spawning children");

    let closed_lifecycle = RuntimeLifecycle::new();
    let (closed_sender, closed_rx) = mpsc::channel(1);
    drop(closed_rx);
    let closed_client = NativeHostClient {
        sender: closed_sender,
        lifecycle: closed_lifecycle.clone(),
    };
    let peer_closed = ShellSleepPeer::new();
    let closed_err = closed_client
        .attach(&peer_closed.path_string(), peer_closed.cwd())
        .await
        .err()
        .expect("closed attach channel rejected");
    assert_eq!(closed_err, "Native host attach admission is closed or full");
    let closed_pids = closed_lifecycle.admitted_pids();
    assert_eq!(
        closed_pids.len(),
        1,
        "closed channel must still track spawned child"
    );
    closed_lifecycle.ensure_started().expect("start cleanup");
    closed_lifecycle.begin_forced(RuntimeStopReason::Requested);
    closed_lifecycle
        .finished()
        .await
        .ensure_reaped()
        .expect("reaped rejected peer");
    assert_cleanup_reaped(&closed_lifecycle, 1, &closed_pids);
    assert!(
        escaped_client
            .attach(&peer_closed.path_string(), peer_closed.cwd())
            .await
            .err()
            .expect("stopping lifecycle rejects attach")
            .contains("stopping")
    );
    assert!(
        lifecycle.admitted_pids().is_empty(),
        "stopping lifecycle must reject before spawning"
    );

    // Dropped attach reply shuts down the freshly connected endpoint; queued attach drains on exit.
    let peer_drop = ShellSleepPeer::new();
    let peer_queued = ShellSleepPeer::new();
    let drop_lifecycle = RuntimeLifecycle::new();
    let drop_observer = drop_lifecycle.clone();
    let drop_ref = &peer_drop;
    let queued_ref = &peer_queued;
    NativeHostRuntime::new(drop_lifecycle.clone())
        .run(|client| async move {
            {
                let path = drop_ref.path_string();
                let cwd = drop_ref.cwd().to_owned();
                let cancelled_attach = client.attach(&path, &cwd);
                tokio::pin!(cancelled_attach);
                assert!(futures_util::poll!(&mut cancelled_attach).is_pending());
            }
            let drop_pids = drop_observer.admitted_pids();
            assert_eq!(drop_pids.len(), 1, "dropped attach must admit one process");
            wait_for_pid_exit(drop_pids[0]).await;
            assert_eq!(
                client.sender.capacity(),
                client.sender.max_capacity(),
                "dropped attach must be consumed from incoming before queueing the next"
            );
            {
                let queued_path = queued_ref.path_string();
                let queued_cwd = queued_ref.cwd().to_owned();
                let pending_attach = client.attach(&queued_path, &queued_cwd);
                tokio::pin!(pending_attach);
                assert!(futures_util::poll!(&mut pending_attach).is_pending());
                assert_eq!(
                    client.sender.capacity(),
                    client.sender.max_capacity() - 1,
                    "queued attach must stay buffered in incoming until runtime exit drains it"
                );
            }
        })
        .await
        .expect("dropped and queued attaches clean up cleanly");
    let pids = drop_lifecycle.admitted_pids();
    assert_cleanup_reaped(&drop_lifecycle, 2, &pids);
}

#[tokio::test]
async fn native_host_runtime_combines_cleanup_failure_and_owned_string_task_panic() {
    let panic_peer = service_hang_peer("string-panic");

    let combined_lifecycle = RuntimeLifecycle::new();
    let inject_lifecycle = combined_lifecycle.clone();
    let (failed_tx, failed_rx) = watch::channel(ProcessState::ReapFailed);
    let panic_ref = &panic_peer;
    let combined_err = NativeHostRuntime::new(combined_lifecycle.clone())
        .run_with_application(
            |client| async move {
                let admit_reap_failed = || {
                    inject_lifecycle
                        .admit_process(|| {
                            let handle = ProcessHandle {
                                control: super::super::control(Duration::from_millis(20)),
                                state: failed_rx.clone(),
                                pid: None,
                            };
                            Ok(((), handle))
                        })
                        .expect("admit failed-wait handle");
                };
                // Pruned and tallied on the next admit_process call, then a second
                // failed handle remains pending until shutdown coordinator collection.
                admit_reap_failed();
                let ticket = attach_and_dispatch(&client, panic_ref, "boom").await;
                admit_reap_failed();
                let _ = ticket.result().await;
            },
            || (StringPanickingApp, Arc::new(())),
        )
        .await
        .expect_err("both cleanup and task failure must surface");
    drop(failed_tx);
    assert!(
        combined_err.contains("2 child waits failed") && combined_err.contains("owned panic 225"),
        "{combined_err}"
    );
    let report = combined_lifecycle.cleanup_report().expect("report");
    assert_eq!(report.reaped, 1);
    assert_eq!(report.reap_failed, 2);
    assert_eq!(report.reaping_incomplete, 0);
    assert_pid_reaped(panic_peer.pid().await);
}

#[tokio::test]
async fn loader_rejects_unsupported_v2_binding_and_retain_drops_removed_pending_diagnostics() {
    let mut unsupported_peer = ScriptedPeer::new();
    unsupported_peer.handshake("bad-decl");
    unsupported_peer.send(&Frame::Declaration {
        kind: DeclarationKind::Event,
        value: json!("tool_call"),
    });
    unsupported_peer.send(&Frame::Ready);
    unsupported_peer.hang();
    unsupported_peer.seal();

    let make_crashing_peer = |name: &str| {
        let mut peer = ScriptedPeer::new();
        peer.handshake(name);
        peer.send(&Frame::Ready);
        peer.wait_file("crash");
        peer.exit(1);
        peer.seal();
        peer
    };
    let removed_crash = make_crashing_peer("crash-removed");
    let kept_crash = make_crashing_peer("crash-kept");
    let workdir = TempDir::new().expect("workdir");
    let shared_cwd = workdir.path().to_string_lossy().into_owned();

    let lifecycle = RuntimeLifecycle::new();
    let bad_ref = &unsupported_peer;
    let removed_ref = &removed_crash;
    let kept_ref = &kept_crash;
    let cwd_ref = &shared_cwd;
    let captured: Arc<Mutex<Vec<ExtensionError>>> = Arc::default();
    let sink_captured = Arc::clone(&captured);

    NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async move {
            let loader = ExtensionLoader::with_backend(NativeExtensionBackend::InactiveV2(client));
            let bad_cwd = bad_ref.root.path().to_str().expect("cwd");
            let rejected = loader.load(&[bad_ref.path_string()], bad_cwd, None).await;
            assert!(rejected.extensions.is_empty());
            assert_eq!(rejected.errors.len(), 1);
            assert!(
                rejected.errors[0]
                    .error
                    .contains("unsupported native event channel"),
                "{:?}",
                rejected.errors
            );
            let bad_pid = bad_ref.pid().await;
            wait_for_pid_exit(bad_pid).await;

            // Pre-bind crashes queue pending diagnostics; retain keeps only the remaining path's diagnostic.
            let removed_path = removed_ref.path_string();
            let kept_path = kept_ref.path_string();
            let loaded_pair = loader
                .load(&[removed_path.clone(), kept_path.clone()], cwd_ref, None)
                .await;
            assert_eq!(loaded_pair.extensions.len(), 2);
            let removed_resolved = loaded_pair.extensions[0].resolved_path.clone();
            let kept_resolved = loaded_pair.extensions[1].resolved_path.clone();
            let removed_pid = removed_ref.pid().await;
            let kept_pid = kept_ref.pid().await;
            removed_ref.trigger("crash");
            kept_ref.trigger("crash");
            wait_for_pid_exit(removed_pid).await;
            wait_for_pid_exit(kept_pid).await;
            wait_for_pending_diagnostics(&loader, &[&removed_resolved, &kept_resolved]).await;
            loader.retain(&[kept_path], cwd_ref).await;
            assert_eq!(loader.pending_diagnostic_paths().0, vec![kept_resolved]);

            let context = test_handler_context(cwd_ref).await;
            let sink = Arc::clone(&sink_captured);
            loader.bind(
                context,
                Some(Arc::new(move |error: &ExtensionError| {
                    sink.lock().expect("errors").push(error.clone());
                })),
            );
        })
        .await
        .expect("runtime completes");

    let recorded = captured.lock().expect("errors").clone();
    assert_single_transport_diagnostic(&recorded, &kept_crash.path_string(), "io error");
    assert_eq!(recorded.len(), 1, "{recorded:?}");
    assert_cleanup_reaped(
        &lifecycle,
        3,
        &[
            unsupported_peer.pid().await,
            removed_crash.pid().await,
            kept_crash.pid().await,
        ],
    );
}
