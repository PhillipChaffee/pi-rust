use super::*;

fn write_peer(
    root: &std::path::Path,
    startup: bool,
    stubborn: bool,
    has_ui: bool,
) -> (String, NativeChildCleanup) {
    use std::os::unix::fs::PermissionsExt as _;

    let path = root.join("native-ui.py");
    std::fs::write(&path, include_str!("native_rpc_child.py")).expect("write peer");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod peer");
    std::fs::write(
        root.join("native-ui-config.json"),
        serde_json::to_vec(&json!({"startup":startup,"stubborn":stubborn,"has_ui":has_ui}))
            .expect("encode config"),
    )
    .expect("write config");
    (
        path.to_string_lossy().into_owned(),
        NativeChildCleanup {
            pid_file: root.join("native-pids.log"),
        },
    )
}

async fn native_runtime(
    fixture: &Fixture,
    path: String,
) -> AgentSessionRuntime<InMemorySettingsStorage> {
    let registry = registry_with_faux().await;
    create_agent_session_runtime(
        native_extension_runtime_factory(registry.runtime().clone(), path),
        CreateAgentSessionRuntimeOptions {
            lifecycle: RuntimeLifecycle::new(),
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

async fn answer_dialog(
    captured: &CapturedStdout,
    tx: &mpsc::UnboundedSender<String>,
    title: &str,
    occurrence: usize,
    response: Value,
) {
    let deadline = Instant::now() + Duration::from_secs(5);
    let request = loop {
        if let Some(request) = captured
            .parsed()
            .into_iter()
            .filter(|line| line["type"] == "extension_ui_request" && line["title"] == title)
            .nth(occurrence)
        {
            break request;
        }
        assert!(
            Instant::now() < deadline,
            "missing {title}: {:?}",
            captured.parsed()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    let (method, field, value) = match title {
        "Native select" => ("select", "options", json!(["red", "blue"])),
        "Native input" => ("input", "placeholder", json!("text")),
        "Native confirm" => ("confirm", "message", json!("continue?")),
        _ => {
            assert_eq!(title, "Native startup");
            ("confirm", "message", json!("ready?"))
        }
    };
    assert_eq!(request["method"], method);
    assert_eq!(request[field], value);
    let mut response = response;
    response["type"] = json!("extension_ui_response");
    response["id"] = request["id"].clone();
    tx.send(serialize_json_line(&response))
        .expect("reply to dialog");
}

fn records(fixture: &Fixture) -> Vec<Value> {
    std::fs::read_to_string(std::path::Path::new(&fixture.cwd).join("native-ui-results.jsonl"))
        .unwrap_or_default()
        .lines()
        .map(|line| serde_json::from_str(line).expect("peer log"))
        .collect()
}

async fn wait_for_replacement(captured: &CapturedStdout, id: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if captured
            .parsed()
            .iter()
            .any(|line| line["id"] == id && line["success"] == true)
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "replacement failed: {:?}",
            captured.parsed()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn assert_retired(cleanup: &NativeChildCleanup, count: usize) {
    let pids = cleanup.recorded_pids();
    assert_eq!(pids.len(), count);
    assert_pids_retired(&pids).await;
}

async fn assert_pids_retired(pids: &[i32]) {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if pids.iter().all(|pid| {
            matches!(
                nix::sys::signal::kill(nix::unistd::Pid::from_raw(*pid), None),
                Err(nix::errno::Errno::ESRCH)
            )
        }) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "native children remain alive: {pids:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn native_dialogs_round_trip_during_startup_and_replacement_then_rebind() {
    let fixture = Fixture::new();
    let (path, cleanup) = write_peer(std::path::Path::new(&fixture.cwd), true, false, true);
    let captured;
    let tx;
    let mode = {
        let runtime = native_runtime(&fixture, path).await;
        take_over_stdout();
        captured = CapturedStdout::new();
        let (input, rx) = mpsc::unbounded_channel();
        tx = input;
        tokio::spawn(run_rpc_mode(runtime, rx))
    };
    answer_dialog(
        &captured,
        &tx,
        "Native startup",
        0,
        json!({"confirmed":true}),
    )
    .await;
    for index in 0..2 {
        let previous = records(&fixture).len();
        let id = format!("native-{index}");
        tx.send(serialize_json_line(&json!({"id":id,"type":"new_session"})))
            .expect("replace");
        answer_dialog(
            &captured,
            &tx,
            "Native confirm",
            index,
            json!({"confirmed":true}),
        )
        .await;
        answer_dialog(
            &captured,
            &tx,
            "Native select",
            index,
            json!({"value":"blue"}),
        )
        .await;
        answer_dialog(
            &captured,
            &tx,
            "Native input",
            index,
            json!({"value":"native input"}),
        )
        .await;
        answer_dialog(
            &captured,
            &tx,
            "Native startup",
            index + 1,
            json!({"confirmed":true}),
        )
        .await;
        wait_for_replacement(&captured, &id).await;
        let log = records(&fixture);
        for (method, value) in [
            ("confirm", json!(true)),
            ("select", json!("blue")),
            ("input", json!("native input")),
        ] {
            assert!(
                log[previous..]
                    .iter()
                    .any(|record| record["method"] == method && record["answer"]["value"] == value),
                "{log:?}"
            );
        }
        for (request_id, code) in [
            (13, "invalid_params"),
            (14, "unknown_method"),
            (15, "invalid_params"),
        ] {
            assert!(
                log[previous..]
                    .iter()
                    .any(|record| record["answer"]["id"] == request_id
                        && record["answer"]["code"] == code),
                "{log:?}"
            );
        }
        assert_pids_retired(&cleanup.recorded_pids()[..=index]).await;
    }
    drop(tx);
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), mode)
            .await
            .expect("bounded EOF")
            .expect("mode task"),
        0
    );
    assert_retired(&cleanup, 3).await;
}

struct BlockedFlush {
    previous: Option<RawStdoutWriter>,
    attempts: Arc<AtomicUsize>,
}

impl BlockedFlush {
    fn new(captured: &CapturedStdout) -> Self {
        let buffer = Arc::clone(&captured.buffer);
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempted = Arc::clone(&attempts);
        let previous = set_raw_writer_for_test(Some(Arc::new(move |text| {
            if text.is_empty() {
                attempted.fetch_add(1, Ordering::SeqCst);
                return Err(std::io::ErrorKind::WouldBlock.into());
            }
            buffer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(text.as_bytes());
            Ok(())
        })));
        Self { previous, attempts }
    }
}

impl Drop for BlockedFlush {
    fn drop(&mut self) {
        set_raw_writer_for_test(self.previous.take());
    }
}

async fn pending_shutdown(
    signal: Option<nix::sys::signal::Signal>,
    startup: bool,
    block_flush: bool,
) {
    let fixture = Fixture::new();
    let (path, cleanup) = write_peer(std::path::Path::new(&fixture.cwd), startup, true, true);
    let captured;
    let tx;
    let mode = {
        let runtime = native_runtime(&fixture, path).await;
        take_over_stdout();
        captured = CapturedStdout::new();
        let (input, rx) = mpsc::unbounded_channel();
        tx = input;
        tokio::spawn(run_rpc_mode(runtime, rx))
    };
    let title = if startup {
        "Native startup"
    } else {
        tx.send(serialize_json_line(&json!({"type":"new_session"})))
            .expect("replace");
        "Native confirm"
    };
    let _id = wait_for_confirm_request_id(&captured, title).await;
    let blocked_flush = block_flush.then(|| BlockedFlush::new(&captured));
    let expected = match signal {
        Some(nix::sys::signal::Signal::SIGTERM) => 143,
        Some(nix::sys::signal::Signal::SIGHUP) => 129,
        _ => 0,
    };
    if let Some(signal) = signal {
        nix::sys::signal::raise(signal).expect("signal");
    }
    drop(tx);
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), mode)
            .await
            .expect("bounded native shutdown")
            .expect("mode task"),
        expected
    );
    assert_retired(&cleanup, 1).await;
    if let Some(blocked_flush) = &blocked_flush {
        assert!(
            blocked_flush.attempts.load(Ordering::SeqCst) > 1,
            "terminal flush must encounter persistent backpressure"
        );
    }
    let log = records(&fixture);
    assert!(
        log.iter().any(|record| record["stubborn"] == true),
        "{log:?}"
    );
    if signal.is_none() {
        assert!(
            log.iter()
                .any(|record| record["method"] == "confirm" && record["answer"]["value"] == false),
            "{log:?}"
        );
    }
}

#[tokio::test]
async fn native_pending_eof_reaps_stubborn_child() {
    pending_shutdown(None, false, false).await;
}

#[tokio::test]
async fn native_pending_eof_with_blocked_flush_reaps_stubborn_child() {
    pending_shutdown(None, false, true).await;
}

#[tokio::test]
async fn native_pending_hup_with_blocked_flush_reaps_stubborn_child() {
    pending_shutdown(Some(nix::sys::signal::Signal::SIGHUP), false, true).await;
}

#[tokio::test]
async fn native_pending_term_reaps_stubborn_child() {
    pending_shutdown(Some(nix::sys::signal::Signal::SIGTERM), false, false).await;
}

#[tokio::test]
async fn native_pending_hup_reaps_stubborn_child() {
    pending_shutdown(Some(nix::sys::signal::Signal::SIGHUP), false, false).await;
}

#[tokio::test]
async fn native_startup_dialog_eof_is_bounded() {
    pending_shutdown(None, true, false).await;
}

async fn immediate_eof(startup: bool) {
    let fixture = Fixture::new();
    let (path, cleanup) = write_peer(std::path::Path::new(&fixture.cwd), startup, true, true);
    let runtime = native_runtime(&fixture, path).await;
    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    if !startup {
        tx.send(serialize_json_line(&json!({"type":"new_session"})))
            .expect("queue replacement");
    }
    drop(tx);
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), run_rpc_mode(runtime, rx))
            .await
            .expect("bounded immediate EOF"),
        0
    );
    assert_retired(&cleanup, 1).await;
    assert!(
        captured
            .parsed()
            .iter()
            .all(|line| line["type"] != "extension_ui_request"),
        "EOF must close the UI before the dialog"
    );
    let log = records(&fixture);
    assert!(
        log.iter()
            .any(|record| record["method"] == "confirm" && record["answer"]["value"] == false),
        "{log:?}"
    );
    assert!(
        log.iter().any(|record| record["stubborn"] == true),
        "{log:?}"
    );
}

#[tokio::test]
async fn native_immediate_eof_before_startup_dialog_reaps_stubborn_child() {
    immediate_eof(true).await;
}

#[tokio::test]
async fn native_immediate_eof_before_replacement_dialog_reaps_stubborn_child() {
    immediate_eof(false).await;
}

#[tokio::test]
async fn native_unbound_ui_reports_absent_and_unsupported() {
    use pi_coding_agent::core::agent_session::ExtensionBindings;

    let fixture = Fixture::new();
    let (path, cleanup) = write_peer(std::path::Path::new(&fixture.cwd), false, false, false);
    let runtime = native_runtime(&fixture, path).await;
    tokio::time::timeout(
        Duration::from_secs(5),
        runtime
            .session()
            .bind_extensions(ExtensionBindings::default()),
    )
    .await
    .expect("unbound dialog answers promptly")
    .expect("bind");
    let log = records(&fixture);
    assert!(
        log.iter()
            .any(|record| record["method"] == "has_ui" && record["answer"]["value"] == false)
    );
    assert!(
        log.iter().any(
            |record| record["method"] == "confirm" && record["answer"]["code"] == "unsupported"
        )
    );
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("command owner");
    handle.dispose().await;
    assert_retired(&cleanup, 1).await;
    drop(handle);
}
