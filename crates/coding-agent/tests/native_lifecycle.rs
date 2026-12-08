//! Inactive native v2 setup fixture invariants: sealed receipt-verified
//! packages stay separate from mutable peer logs, and tests serialize stdout
//! capture through `OUTPUT`.

#![expect(
    clippy::expect_used,
    reason = "fixture construction and behavioral assertions must fail the acceptance test"
)]

mod common;
#[path = "common/native_lifecycle.rs"]
mod fixture;

use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pi_coding_agent::core::agent_session::ModelMutationOptions;
use pi_coding_agent::core::output_guard::take_over_stdout;
use pi_coding_agent::core::runtime_terminal::RuntimeLifecycle;
use pi_coding_agent::extensions::host::v2::{LifecycleAction, NativeHostRuntime, RegistrationId};
use pi_coding_agent::modes::print_mode::{PrintModeKind, PrintModeOptions};
use pi_coding_agent::modes::rpc::jsonl::serialize_json_line;
use pi_coding_agent::modes::rpc::rpc_mode::{RpcUiContext, run_rpc_mode};
use pi_coding_agent::session_manager::ManagerAccessError;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use fixture::{Capture, GatedRun, Package, Sessions, print_mode as run_print_mode, runtime};

static OUTPUT: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn sessions() -> Sessions {
    Arc::new(Mutex::new(Vec::new()))
}

fn send(tx: &mpsc::UnboundedSender<String>, value: &Value) {
    tx.send(serialize_json_line(value)).expect("RPC input");
}

fn command(tx: &mpsc::UnboundedSender<String>) {
    send(
        tx,
        &json!({"id":"slash","type":"prompt","message":"/native-c2"}),
    );
}

fn command_print_options() -> PrintModeOptions {
    PrintModeOptions {
        messages: vec!["/native-c2".to_owned()],
        ..PrintModeOptions::default()
    }
}

async fn run_print_acceptance(
    package: &Package,
    lifecycle: &RuntimeLifecycle,
    created: &Sessions,
    options: PrintModeOptions,
    expect_msg: &str,
) -> (i32, Capture) {
    let capture = Capture::new();
    let code = NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async {
            let runtime = runtime(package, client, lifecycle.clone(), created.clone()).await;
            Box::pin(run_print_mode(runtime, options)).await
        })
        .await
        .expect(expect_msg);
    (code, capture)
}

async fn run_rpc_acceptance<F, Fut>(
    package: &Package,
    lifecycle: &RuntimeLifecycle,
    body: F,
) -> (i32, Sessions)
where
    F: FnOnce(mpsc::UnboundedSender<String>, Arc<Capture>, Sessions) -> Fut,
    Fut: Future<Output = mpsc::UnboundedSender<String>>,
{
    let created = sessions();
    take_over_stdout();
    let capture = Arc::new(Capture::new());
    let code = NativeHostRuntime::new(lifecycle.clone())
        .run(|client| {
            let capture = Arc::clone(&capture);
            let sessions = created.clone();
            async move {
                let (tx, rx) = mpsc::unbounded_channel();
                let mode = tokio::spawn(run_rpc_mode(
                    runtime(package, client, lifecycle.clone(), sessions.clone()).await,
                    rx,
                ));
                let tx = body(tx, capture, sessions).await;
                drop(tx);
                mode.await.expect("RPC")
            }
        })
        .await
        .expect("host cleanup");
    (code, created)
}

async fn wait_for_cleanup_report(lifecycle: &RuntimeLifecycle, expect_msg: &str) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while lifecycle.cleanup_report().is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect(expect_msg);
}

fn damage_package(package: &Package, damage: &str) -> &'static str {
    match damage {
        "version" => {
            package.seal(1);
            "host speaks 2"
        }
        "changed" => {
            std::fs::write(package.root.join("config.json"), b"changed").expect("change");
            "changed since install"
        }
        "missing" => {
            std::fs::remove_file(package.root.join("config.json")).expect("remove");
            "file is missing"
        }
        _ => {
            std::fs::write(package.root.join("extra"), b"unlisted").expect("extra");
            "file the receipt does not list"
        }
    }
}

fn package_with_hold() -> Package {
    let mut package = Package::new();
    package.config["hold"] = json!(true);
    package.seal(2);
    package
}

fn wait_package() -> Package {
    let mut package = Package::new();
    package.config["actions"] = json!([LifecycleAction::WaitForIdle]);
    package.seal(2);
    package
}

fn assert_wait_unchanged(package: &Package, created: &Sessions) {
    assert_eq!(created.lock().expect("sessions").len(), 1);
    let records = package.records();
    assert!(!records.iter().any(
        |record| record["kind"] == "setup" || record["frame"]["type"] == "generation_advanced"
    ));
}

fn assert_wait_completed(package: &Package) {
    let records = package.records();
    let requests: Vec<_> = records
        .iter()
        .filter(|record| {
            record["kind"] == "lifecycle_sent" && record["action"]["type"] == "wait_for_idle"
        })
        .collect();
    let request = requests.last().expect("command wait request");
    let results: Vec<_> = records
        .iter()
        .filter(|record| record["kind"] == "action_result")
        .collect();
    assert_eq!(results.len(), 1, "{records:?}");
    assert_eq!(results[0]["frame"]["type"], "lifecycle_result");
    assert_eq!(results[0]["frame"]["value"], json!({"type":"unit"}));
    assert_eq!(results[0]["frame"]["owner"]["request"], request["request"]);
    assert_eq!(
        results[0]["frame"]["owner"]["scope"],
        request["access"]["scope"]
    );
}

#[tokio::test]
async fn native_idle_wait_requires_command_authority_and_completes_without_replacement() {
    let _output = OUTPUT.lock().await;
    let mut package = wait_package();
    package.config["event_wait"] = json!(true);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let (code, _) = run_print_acceptance(
        &package,
        &lifecycle,
        &created,
        command_print_options(),
        "idle wait cleanup",
    )
    .await;
    assert_eq!(code, 0);
    let records = package.records();
    let denied: Vec<_> = records
        .iter()
        .filter(|record| record["kind"] == "event_wait_denied")
        .collect();
    assert_eq!(denied.len(), 1, "{records:?}");
    assert_eq!(
        denied[0]["frame"]["error"]["code"],
        "command_context_required"
    );
    assert_wait_completed(&package);
    assert_wait_unchanged(&package, &created);
    package.assert_peer_completed(1);
    package.assert_reaped(&lifecycle, 1);
}

#[tokio::test]
async fn native_busy_wait_pumps_context_requests_until_provider_is_released() {
    let _output = OUTPUT.lock().await;
    let mut package = wait_package();
    package.config["wait_probe"] = json!(true);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let pkg = &package;
    let (code, created) = run_rpc_acceptance(pkg, &lifecycle, |tx, capture, sessions| async move {
        let session = sessions.lock().expect("sessions")[0].clone();
        let gate = GatedRun::default();
        gate.install(&session);
        let prompt_session = session.clone();
        let prompt =
            tokio::spawn(
                async move { prompt_session.prompt("C2 gated run".to_owned(), None).await },
            );
        gate.wait().await;
        assert!(session.is_streaming());
        drop(session);
        command(&tx);
        let records = pkg.wait("wait_probe_result").await;
        let request = records
            .iter()
            .find(|record| record["kind"] == "lifecycle_sent")
            .expect("wait request barrier");
        let probe = records
            .iter()
            .find(|record| record["kind"] == "wait_probe_result")
            .expect("driver pump barrier");
        assert_ne!(probe["frame"]["owner"]["request"], request["request"]);
        assert_eq!(probe["frame"]["owner"]["scope"], request["access"]["scope"]);
        assert_eq!(probe["frame"]["value"], false);
        assert_eq!(probe["frame"]["outcome"], json!({"type":"ok"}));
        assert!(
            !records
                .iter()
                .any(|record| record["kind"] == "action_result")
        );
        assert!(!prompt.is_finished());
        assert!(!capture.lines().iter().any(|line| line["id"] == "slash"));
        gate.release();
        prompt
            .await
            .expect("owned prompt task")
            .expect("gated prompt");
        pkg.wait("command_done").await;
        assert_eq!(capture.response("slash").await["success"], true);
        tx
    })
    .await;
    assert_eq!(code, 0);
    assert_wait_completed(&package);
    assert_wait_unchanged(&package, &created);
    package.assert_peer_completed(1);
    package.assert_reaped(&lifecycle, 1);
}

#[tokio::test]
async fn native_outer_mode_cancellation_aborts_pending_wait_without_late_completion() {
    let _output = OUTPUT.lock().await;
    let mut package = wait_package();
    package.config["wait_probe"] = json!(true);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let _capture = Capture::new();
    NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async {
            let runtime = runtime(&package, client, lifecycle.clone(), created.clone()).await;
            let session = runtime.session().clone();
            let gate = GatedRun::default();
            gate.install(&session);
            let prompt =
                tokio::spawn(
                    async move { session.prompt("C2 cancelled wait".to_owned(), None).await },
                );
            gate.wait().await;
            let mode = tokio::spawn(async move {
                Box::pin(run_print_mode(runtime, command_print_options())).await
            });
            let records = package.wait("wait_probe_result").await;
            assert!(records.iter().any(|record| {
                record["kind"] == "wait_probe_result" && record["frame"]["value"] == false
            }));
            assert!(!prompt.is_finished());
            assert!(
                !records
                    .iter()
                    .any(|record| record["kind"] == "action_result")
            );
            mode.abort();
            assert!(mode.await.expect_err("outer mode cancelled").is_cancelled());
            wait_for_cleanup_report(&lifecycle, "pending wait cleanup").await;
            gate.release();
            let _ = prompt.await.expect("owned prompt task");
        })
        .await
        .expect("host cleanup");
    assert_wait_unchanged(&package, &created);
    assert!(
        !package.records().iter().any(|record| {
            record["kind"] == "action_result" || record["kind"] == "command_done"
        })
    );
    assert!(lifecycle.cleanup_report().expect("report").cancelled > 0);
    package.assert_reaped(&lifecycle, 1);
}

#[tokio::test]
async fn native_local_host_drop_reaps_child_with_pending_idle_wait() {
    let _output = OUTPUT.lock().await;
    let mut package = wait_package();
    package.config["wait_probe"] = json!(true);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let _capture = Capture::new();
    let gate = GatedRun::default();
    let mut prompt = None;
    let mut owner = Box::pin(
        NativeHostRuntime::new(lifecycle.clone()).run(|client| async {
            let runtime = runtime(&package, client, lifecycle.clone(), created.clone()).await;
            let session = runtime.session().clone();
            gate.install(&session);
            prompt = Some(tokio::spawn(async move {
                session
                    .prompt("C2 local cancelled wait".to_owned(), None)
                    .await
            }));
            gate.wait().await;
            Box::pin(run_print_mode(runtime, command_print_options())).await
        }),
    );
    tokio::select! {
        _ = &mut owner => panic!("native host must retain the pending wait"),
        records = package.wait("wait_probe_result") => {
            assert!(records.iter().any(|record| {
                record["kind"] == "wait_probe_result" && record["frame"]["value"] == false
            }));
            assert!(!records.iter().any(|record| record["kind"] == "action_result"));
        }
    }
    drop(owner);
    wait_for_cleanup_report(&lifecycle, "local pending wait cleanup").await;
    gate.release();
    let _ = prompt
        .expect("owned prompt task")
        .await
        .expect("prompt joined");
    assert_wait_unchanged(&package, &created);
    assert!(
        !package.records().iter().any(|record| {
            record["kind"] == "action_result" || record["kind"] == "command_done"
        })
    );
    assert!(lifecycle.cleanup_report().expect("report").cancelled > 0);
    package.assert_reaped(&lifecycle, 1);
}

fn assert_setup_publication(package: &Package, created: &Sessions) {
    let records = package.records();
    let setup = records
        .iter()
        .position(|event| event["kind"] == "setup")
        .expect("setup");
    let invocation = &records[setup];
    let advance = records[..setup]
        .iter()
        .find_map(|event| {
            (event["frame"]["type"] == "generation_advanced").then_some(&event["frame"])
        })
        .expect("generation published before setup");
    assert_eq!(advance["current"], invocation["address"]["generation"]);
    let created = created.lock().expect("sessions");
    assert_eq!(created.len(), 2);
    assert!(created[0].is_disposed());
    assert_eq!(
        created[1].session_id().expect("adopted manager"),
        invocation["manager"]["session_id"]
            .as_str()
            .expect("installed identity")
    );
    assert_ne!(
        created[0].session_id().expect("old identity"),
        created[1].session_id().expect("new identity")
    );
}

#[tokio::test]
async fn native_setup_rebuilds_messages_before_rebind() {
    let _output = OUTPUT.lock().await;
    let package = Package::new();
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let (code, capture) = run_print_acceptance(
        &package,
        &lifecycle,
        &created,
        PrintModeOptions {
            mode: PrintModeKind::Json,
            messages: vec!["/native-c2".to_owned(), "C2 next turn".to_owned()],
            ..PrintModeOptions::default()
        },
        "host cleanup",
    )
    .await;
    assert_eq!(code, 0);
    assert_setup_publication(&package, &created);
    let records = package.records();
    let returned = records
        .iter()
        .position(|record| record["kind"] == "returning")
        .expect("returned");
    assert!(
        records[returned..]
            .iter()
            .any(|record| { record["frame"]["operation"]["channel"] == "session_start" }),
        "{records:?}"
    );
    assert!(
        records
            .iter()
            .any(|record| record["kind"] == "action_result"
                && record["frame"]["value"] == json!({"type":"replacement","cancelled":false}))
    );
    assert!(capture.lines().iter().any(|line| line["type"] == "session"));
    assert!(package.state.join("immediate-effect").is_file());
    let starts = package.starts.lock().expect("starts");
    assert_eq!(starts.len(), 2, "{starts:?}");
    assert_eq!(starts[1]["name"], "C2 seeded");
    assert_eq!(
        starts[1]["messages"]
            .as_array()
            .expect("seeded messages")
            .len(),
        2
    );
    assert!(starts[1]["messages"].to_string().contains("C2 user seed"));
    assert!(
        starts[1]["messages"]
            .to_string()
            .contains("C2 assistant seed")
    );
    drop(starts);
    assert_eq!(
        *package
            .stream_observations
            .lock()
            .expect("stream observations"),
        vec![1]
    );
    assert_eq!(
        created.lock().expect("sessions")[1]
            .session_stats()
            .expect("persisted")
            .assistant_messages,
        2
    );
    package.assert_reaped(&lifecycle, 2);
    package.assert_peer_completed(2);
}

#[tokio::test]
async fn native_setup_adopts_returned_manager_before_ordinary_error() {
    let _output = OUTPUT.lock().await;
    let mut package = Package::new();
    package.ordinary_error();
    let lifecycle = RuntimeLifecycle::new();
    let pkg = &package;
    let (code, created) = run_rpc_acceptance(pkg, &lifecycle, |tx, capture, sessions| async move {
        command(&tx);
        pkg.wait("command_done").await;
        let replacement = sessions.lock().expect("sessions")[1].clone();
        assert_eq!(
            replacement.session_name().expect("adopted").as_deref(),
            Some("C2 seeded")
        );
        assert_eq!(
            replacement.session_stats().expect("adopted").user_messages,
            1
        );
        assert!(
            replacement.agent().state().messages.is_empty(),
            "error must skip rebuild"
        );
        assert!(!replacement.is_disposed());
        assert_eq!(
            std::fs::read_to_string(pkg.state.join("immediate-effect")).expect("disk effect"),
            "written before callback return"
        );
        send(&tx, &json!({"id":"state","type":"get_state"}));
        assert_eq!(
            capture.response("state").await["data"]["sessionName"],
            "C2 seeded"
        );
        send(&tx, &json!({"id":"entries","type":"get_entries"}));
        let actual = capture.response("entries").await;
        let manager = pkg.returned_manager();
        assert_eq!(actual["success"], true, "{actual}");
        assert_eq!(
            actual["data"]["entries"],
            serde_json::to_value(manager.entries()).expect("returned entries")
        );
        assert_eq!(
            replacement.leaf_id().expect("leaf").as_deref(),
            manager.get_leaf_id()
        );
        assert_eq!(
            replacement.session_file().expect("path").as_deref(),
            manager.session_file()
        );
        send(&tx, &json!({"id":"tree","type":"get_tree"}));
        assert_eq!(
            capture.response("tree").await["data"]["tree"],
            serde_json::to_value(manager.get_tree()).expect("returned indices and labels")
        );
        send(
            &tx,
            &json!({"id":"usable","type":"bash","command":"printf C2-usable"}),
        );
        let usable = capture.response("usable").await;
        assert_eq!(usable["success"], true);
        assert_eq!(usable["data"]["output"], "C2-usable");
        tx
    })
    .await;
    assert_eq!(code, 0);
    assert_setup_publication(&package, &created);
    let records = package.records();
    assert!(records.iter().any(|record| {
        record["frame"]["error"]["code"] == "runtime_error"
            && record["frame"]["error"]["message"]
                .as_str()
                .is_some_and(|text| text.contains("C2 ordinary callback error"))
    }));
    let returned = records
        .iter()
        .position(|record| record["kind"] == "returning")
        .expect("return");
    assert!(
        !records[returned..]
            .iter()
            .any(|record| { record["frame"]["operation"]["channel"] == "session_start" }),
        "error must skip success rebind"
    );
    assert_eq!(package.starts.lock().expect("starts").len(), 1);
    package.assert_reaped(&lifecycle, 2);
    package.assert_peer_completed(2);
}

#[tokio::test]
async fn native_setup_interruption_closes_runtime_and_rejects_queued_work() {
    let _output = OUTPUT.lock().await;
    let mut package = Package::new();
    package.config["hold"] = json!(true);
    package.config["eof"] = json!(true);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let pkg = &package;
    let _ = run_rpc_acceptance(pkg, &lifecycle, |tx, capture, sessions| async move {
        command(&tx);
        pkg.wait("setup").await;
        let replacement = sessions.lock().expect("sessions")[1].clone();
        assert_eq!(
            replacement.session_id(),
            Err(ManagerAccessError::CheckedOut)
        );
        assert_eq!(
            replacement.set_session_name("must not be committed"),
            Err(ManagerAccessError::CheckedOut)
        );
        let thinking = replacement.thinking_level();
        assert_eq!(
            replacement.set_thinking_level(
                pi_agent_core::types::ThinkingLevel::High,
                ModelMutationOptions::default(),
            ),
            Err(ManagerAccessError::CheckedOut)
        );
        assert_eq!(replacement.thinking_level(), thinking);
        send(&tx, &json!({"id":"queued","type":"get_state"}));
        std::fs::write(pkg.state.join("release"), b"release").expect("release child");
        let response = capture.response("queued").await;
        assert_eq!(response["success"], false, "{response}");
        assert_eq!(
            replacement.session_id(),
            Err(ManagerAccessError::OwnershipInterrupted)
        );
        tx
    })
    .await;
    assert!(
        !package
            .records()
            .iter()
            .any(|record| record["kind"] == "returning")
    );
    assert_eq!(
        std::fs::read_to_string(package.state.join("immediate-effect"))
            .expect("interrupted disk effect"),
        "written before callback return"
    );
    package.assert_reaped(&lifecycle, 2);
}

#[tokio::test]
async fn native_immediate_request_and_ordinary_event_authority_are_distinct() {
    let _output = OUTPUT.lock().await;
    let mut package = Package::new();
    package.config["actions"] = json!([LifecycleAction::NewSession {
        parent_session: None,
        setup: None,
        with_session: None
    }]);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let (code, _capture) = run_print_acceptance(
        &package,
        &lifecycle,
        &created,
        command_print_options(),
        "host cleanup",
    )
    .await;
    assert_eq!(code, 0);
    assert_eq!(created.lock().expect("sessions").len(), 2);
    let records = package.records();
    assert!(
        records
            .iter()
            .any(|record| record["frame"]["error"]["code"] == "command_context_required")
    );
    assert!(
        records
            .iter()
            .any(|record| record["kind"] == "action_result"
                && record["frame"]["value"]["cancelled"] == false)
    );
    package.assert_reaped(&lifecycle, 2);
    package.assert_peer_completed(2);
}

#[tokio::test]
async fn native_unsupported_offers_and_actions_do_not_mutate_session() {
    let _output = OUTPUT.lock().await;
    let mut package = Package::new();
    package.config["actions"] = json!([
        LifecycleAction::NewSession {
            parent_session: None,
            setup: Some(RegistrationId::new(1).expect("setup")),
            with_session: Some(RegistrationId::new(2).expect("continuation")),
        },
        LifecycleAction::Reload,
        LifecycleAction::Fork {
            entry_id: "absent".to_owned(),
            position: None,
            with_session: None
        },
        LifecycleAction::NavigateTree {
            target_id: "absent".to_owned(),
            summarize: None,
            custom_instructions: None,
            replace_instructions: None,
            label: None,
        },
        LifecycleAction::SwitchSession {
            session_path: "absent".to_owned(),
            with_session: None
        },
    ]);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let _ = run_print_acceptance(
        &package,
        &lifecycle,
        &created,
        command_print_options(),
        "host cleanup",
    )
    .await;
    assert_eq!(created.lock().expect("sessions").len(), 1);
    let records = package.records();
    let results: Vec<_> = records
        .iter()
        .filter(|record| record["kind"] == "action_result")
        .collect();
    assert_eq!(results.len(), 5, "{records:?}");
    assert!(
        results
            .iter()
            .all(|record| record["frame"]["error"]["code"] == "unsupported_inactive_slice")
    );
    assert!(!records.iter().any(
        |record| record["kind"] == "setup" || record["frame"]["type"] == "generation_advanced"
    ));
    package.assert_reaped(&lifecycle, 1);
    package.assert_peer_completed(1);
}

#[tokio::test]
async fn native_inactive_v2_receipts_remain_fail_closed_on_replacement_spawn() {
    let _output = OUTPUT.lock().await;
    for damage in ["version", "changed", "missing", "additional"] {
        let package = Package::new();
        let lifecycle = RuntimeLifecycle::new();
        let created = sessions();
        let _capture = Capture::new();
        let mut expected = "";
        NativeHostRuntime::new(lifecycle.clone())
            .run(|client| async {
                let (tx, rx) = mpsc::unbounded_channel();
                let mode = {
                    let runtime =
                        runtime(&package, client, lifecycle.clone(), created.clone()).await;
                    expected = damage_package(&package, damage);
                    tokio::spawn(run_rpc_mode(runtime, rx))
                };
                command(&tx);
                package.wait("command_done").await;
                drop(tx);
                let _ = mode.await.expect("RPC");
            })
            .await
            .expect("host cleanup");
        assert_eq!(
            created.lock().expect("sessions").len(),
            2,
            "load refusal need not roll back replacement"
        );
        let records = package.records();
        assert_eq!(
            records
                .iter()
                .filter(|record| record["kind"] == "spawn")
                .count(),
            1,
            "{damage}: {records:?}"
        );
        let loads = package.loads.lock().expect("loads");
        assert!(loads[0].is_empty(), "{loads:?}");
        let diagnostic = loads[1].join("\n");
        assert!(diagnostic.contains(expected), "{damage}: {diagnostic}");
        drop(loads);
        package.assert_reaped(&lifecycle, 1);
    }
}

#[tokio::test]
async fn native_local_owner_drop_retains_active_and_retired_reaping_ownership() {
    let _output = OUTPUT.lock().await;
    let package = package_with_hold();
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let _capture = Capture::new();
    let mut owner = Box::pin(
        NativeHostRuntime::new(lifecycle.clone()).run(|client| async {
            let runtime = runtime(&package, client, lifecycle.clone(), created.clone()).await;
            Box::pin(run_print_mode(runtime, command_print_options())).await
        }),
    );
    tokio::select! {
        _ = &mut owner => panic!("setup must stay pending at the child barrier"),
        _ = package.wait("setup") => {}
    }
    drop(owner);
    wait_for_cleanup_report(&lifecycle, "independent cleanup").await;
    package.assert_reaped(&lifecycle, 2);
}

#[tokio::test]
async fn native_outer_mode_owner_drop_interrupts_setup_while_local_host_stays_alive() {
    let _output = OUTPUT.lock().await;
    let package = package_with_hold();
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    let _capture = Capture::new();
    NativeHostRuntime::new(lifecycle.clone())
        .run(|client| async {
            let runtime = runtime(&package, client, lifecycle.clone(), created.clone()).await;
            let mode = tokio::spawn(async move {
                Box::pin(run_print_mode(runtime, command_print_options())).await
            });
            package.wait("setup").await;
            mode.abort();
            assert!(
                mode.await
                    .expect_err("outer owner cancelled")
                    .is_cancelled()
            );
            wait_for_cleanup_report(&lifecycle, "cleanup without dropping native host").await;
            let replacement = created.lock().expect("sessions")[1].clone();
            assert_eq!(
                replacement.session_id(),
                Err(ManagerAccessError::OwnershipInterrupted)
            );
            assert!(replacement.is_disposed());
            drop(replacement);
        })
        .await
        .expect("independent cleanup");
    package.assert_reaped(&lifecycle, 2);
}

#[tokio::test]
async fn native_initial_receipt_refusal_is_a_load_diagnostic_without_spawn() {
    let _output = OUTPUT.lock().await;
    for damage in ["version", "changed", "missing", "additional"] {
        let package = Package::new();
        let expected = damage_package(&package, damage);
        let lifecycle = RuntimeLifecycle::new();
        let _ = run_print_acceptance(
            &package,
            &lifecycle,
            &sessions(),
            PrintModeOptions::default(),
            "host without admitted child",
        )
        .await;
        let loads = package.loads.lock().expect("loads");
        assert_eq!(loads.len(), 1);
        assert!(loads[0].join("\n").contains(expected), "{loads:?}");
        drop(loads);
        assert!(
            package.records().is_empty(),
            "verification must precede spawn"
        );
        package.assert_reaped(&lifecycle, 0);
    }
}

#[tokio::test]
async fn native_handshake_refusal_retains_real_child_reaping() {
    let _output = OUTPUT.lock().await;
    let mut package = Package::new();
    package.config["hello"]["protocol_version"] = json!(1);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let _ = run_print_acceptance(
        &package,
        &lifecycle,
        &sessions(),
        PrintModeOptions::default(),
        "refused child cleanup",
    )
    .await;
    let loads = package.loads.lock().expect("loads");
    assert_eq!(loads.len(), 1);
    assert_eq!(loads[0].len(), 1, "{loads:?}");
    assert!(loads[0][0].contains("native handshake failed"), "{loads:?}");
    assert!(
        loads[0][0].contains("v2 requires exact protocol_version 2"),
        "{loads:?}"
    );
    drop(loads);
    package.assert_reaped(&lifecycle, 1);
}

#[tokio::test]
async fn native_local_owner_drop_cancels_supported_pending_rpc_dialog() {
    let _output = OUTPUT.lock().await;
    let mut package = Package::new();
    package.config["dialog"] = json!(true);
    package.seal(2);
    let lifecycle = RuntimeLifecycle::new();
    let created = sessions();
    take_over_stdout();
    let capture = Capture::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mut owner = Box::pin(
        NativeHostRuntime::new(lifecycle.clone()).run(|client| async {
            let runtime = runtime(&package, client, lifecycle.clone(), created.clone()).await;
            run_rpc_mode(runtime, rx).await
        }),
    );
    tokio::select! {
        _ = &mut owner => panic!("dialog must await its actual RPC response"),
        () = async {
            tokio::time::timeout(Duration::from_secs(30), async {
                loop {
                    if capture.lines().iter().any(|line| line["type"] == "extension_ui_request" && line["title"] == "C2 pending") {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            }).await.expect("dialog barrier");
        } => {}
    }
    let context = created.lock().expect("sessions")[0]
        .extension_runner()
        .context();
    let ui: Arc<dyn std::any::Any + Send + Sync> =
        context.ui().expect("bound context").expect("RPC UI");
    drop(context);
    let ui = ui.downcast::<RpcUiContext>().expect("actual RPC UI");
    drop(owner);
    drop(tx);
    wait_for_cleanup_report(&lifecycle, "dialog cleanup").await;
    assert!(
        !tokio::time::timeout(
            Duration::from_secs(30),
            ui.confirm("C2 closed".to_owned(), "must not open".to_owned(), None),
        )
        .await
        .expect("actual UI must close, not leave its pending map alive")
    );
    assert!(
        !ui.cancel_pending(),
        "cleanup must leave no pending dialogs"
    );
    assert!(lifecycle.cleanup_report().expect("report").cancelled > 0);
    package.assert_reaped(&lifecycle, 1);
}
