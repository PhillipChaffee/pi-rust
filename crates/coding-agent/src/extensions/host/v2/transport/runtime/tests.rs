#![expect(clippy::expect_used, reason = "fixture failures must fail the test")]

use std::cell::Cell;
use std::path::PathBuf;
use std::process::Stdio;
use std::rc::Rc;
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::sync::watch;

use super::super::{
    Access, ApplicationCompletion, ApplicationRequest, CallId, CallbackOutcome, Dispatch, Frame,
    Generation, LocalFuture, ProcessHandle, RemoteError, RequestKey, RetireReason, ScopeId,
    Service, encode_frame, io::ProcessState,
};
use super::*;
use crate::extensions::host::v2::RequestId;

struct Peer {
    root: TempDir,
    entry: PathBuf,
}

impl Peer {
    fn new(frames: Vec<(&str, Frame)>, linger: bool) -> Self {
        use std::os::unix::fs::PermissionsExt as _;

        let root = TempDir::new().expect("peer root");
        let entry = root.path().join("peer");
        let script = format!(
            "#!/usr/bin/env python3\nimport os, sys\nfrom pathlib import Path\nroot = Path({:?})\n(root / 'pid').write_text(str(os.getpid()))\nsys.argv = [__file__, str(root)]\n{}",
            root.path().to_string_lossy(),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/common/native_v2_peer.py"
            )),
        );
        std::fs::write(&entry, script).expect("peer executable");
        std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        let mut plan = Vec::new();
        for (index, (direction, frame)) in frames.into_iter().enumerate() {
            let name = format!("{index}.bin");
            std::fs::write(
                root.path().join(&name),
                encode_frame(&frame).expect("frame"),
            )
            .expect("write");
            plan.push(json!({direction: name}));
        }
        if linger {
            plan.push(json!({"hang":true}));
        } else {
            plan.push(json!({"eof":true}));
            plan.push(json!({"mark":"finished"}));
        }
        std::fs::write(
            root.path().join("plan.json"),
            serde_json::to_vec(&plan).expect("plan"),
        )
        .expect("write plan");
        Self { root, entry }
    }

    async fn pid(&self) -> i32 {
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                if let Ok(text) = std::fs::read_to_string(self.root.path().join("pid"))
                    && let Ok(pid) = text.parse()
                {
                    return pid;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("spawn barrier")
    }

    fn assert_reaped(pid: i32) {
        assert!(matches!(
            nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None),
            Err(nix::errno::Errno::ESRCH)
        ));
        assert!(matches!(
            nix::sys::wait::waitpid(
                nix::unistd::Pid::from_raw(pid),
                Some(nix::sys::wait::WaitPidFlag::WNOHANG)
            ),
            Err(nix::errno::Errno::ECHILD)
        ));
    }
}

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

fn service_probe_peer() -> Peer {
    let call = CallId::new(1).expect("call");
    let generation = Generation::new(1).expect("generation");
    let scope = ScopeId::Dispatch(call);
    let request = RequestId::new(1).expect("request");
    Peer::new(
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

#[tokio::test]
async fn local_owner_polls_a_genuinely_non_send_borrowed_application_future() {
    let peer = service_probe_peer();
    let lifecycle = RuntimeLifecycle::new();
    let completions = Rc::new(Cell::new(0));
    let peer_ref = &peer;
    NativeHostRuntime::new(lifecycle.clone())
        .run_with_application(
            |client| async move {
                let (endpoint, _) = client
                    .attach(
                        peer_ref.entry.to_str().expect("path"),
                        peer_ref.root.path().to_str().expect("cwd"),
                    )
                    .await
                    .expect("attach");
                endpoint.declarations().await.expect("handshake");
                let ticket = endpoint
                    .command("probe".to_owned(), String::new())
                    .await
                    .expect("dispatch");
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
    assert_eq!(lifecycle.cleanup_report().expect("report").reaped, 1);
    Peer::assert_reaped(peer.pid().await);
    assert!(
        peer.root.path().join("finished").is_file(),
        "peer observed exact terminal frames"
    );
}

#[tokio::test]
async fn rejected_attach_handoff_retains_the_supervised_child() {
    let peer = Peer::new(Vec::new(), true);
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
    let report = lifecycle.cleanup_report().expect("actual cleanup report");
    assert_eq!(report.reaped, 1, "{report:?}");
    assert_eq!(report.reap_failed, 0);
    assert_eq!(report.reaping_incomplete, 0);
    Peer::assert_reaped(pid);
}

#[tokio::test]
async fn local_host_surfaces_incomplete_cleanup_instead_of_success() {
    let peer = Peer::new(Vec::new(), true);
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
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if matches!(
                nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None),
                Err(nix::errno::Errno::ESRCH)
            ) {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("independent real child exit");
    Peer::assert_reaped(pid);
}
