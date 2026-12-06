//! Hermetic non-interactive lifecycle tests for print mode, RPC mode, and
//! [`SessionCommandHandle`]: all six command-context actions, setup
//! persistence and error propagation, nested `with_session` continuation,
//! stale-context checks after replacement and in-place reload, teardown
//! failure isolation, and RPC UI dialogs during active replacement.

#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "lifecycle tests assert exact outcomes and panic on setup failures"
)]

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use pi_ai::types::UserContent;
use pi_coding_agent::core::agent_session::AgentSession;
use pi_coding_agent::core::agent_session_runtime::{
    AgentSessionRuntime, CreateAgentSessionRuntimeOptions, NewSessionRequest,
    create_agent_session_runtime,
};
use pi_coding_agent::core::output_guard::{
    RawStdoutWriter, set_raw_writer_for_test, take_over_stdout,
};
use pi_coding_agent::core::runtime_terminal::RuntimeLifecycle;
use pi_coding_agent::core::sdk::CreateAgentSessionError;
use pi_coding_agent::extensions::api::{ExtensionApi, InlineExtension};
use pi_coding_agent::extensions::reasons::CustomMessagePayload;
use pi_coding_agent::extensions::results::{HandlerResult, SessionBeforeResult};
use pi_coding_agent::extensions::runner::{
    ForkOptions, ForkPosition, NavigateTreeOptions, NewSessionOptions, SwitchSessionOptions,
};
use pi_coding_agent::modes::print_mode::{PrintModeKind, PrintModeOptions, run_print_mode};
use pi_coding_agent::modes::rpc::jsonl::{serialize_json_line, spawn_sync_jsonl_reader};
use pi_coding_agent::modes::rpc::rpc_mode::{RpcUiContext, run_rpc_mode};
use pi_coding_agent::modes::session_commands::{RuntimeSessionState, SessionCommandHandle};
use pi_coding_agent::session_manager::SessionManager;
use pi_coding_agent::settings_manager::InMemorySettingsStorage;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use common::agent_session::{RuntimeFactoryOptions, runtime_factory};
use common::sdk_fixture::{
    Fixture, assistant_message, faux_model, registry_with_faux, user_message,
};

struct CapturedStdout {
    buffer: Arc<Mutex<Vec<u8>>>,
    previous: Option<RawStdoutWriter>,
}

impl CapturedStdout {
    fn new() -> Self {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&buffer);
        let previous = set_raw_writer_for_test(Some(Arc::new(move |text: &str| {
            sink.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(text.as_bytes());
            Ok(())
        })));
        Self { buffer, previous }
    }

    fn text(&self) -> String {
        String::from_utf8(
            self.buffer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        )
        .expect("utf8 stdout")
    }

    fn parsed(&self) -> Vec<Value> {
        self.text()
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).expect("json line"))
            .collect()
    }
}

impl Drop for CapturedStdout {
    fn drop(&mut self) {
        set_raw_writer_for_test(self.previous.take());
    }
}

async fn build_runtime(
    fixture: &Fixture,
    persisted: bool,
    extensions: Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync>,
) -> AgentSessionRuntime<InMemorySettingsStorage> {
    let registry = registry_with_faux().await;
    let factory = runtime_factory(RuntimeFactoryOptions {
        runtime: registry.runtime().clone(),
        model: faux_model(),
        extensions,
        no_extensions: true,
        tools: None,
    });
    let session_manager = if persisted {
        let session_dir = format!("{}/sessions", fixture.agent_dir);
        SessionManager::create(&fixture.cwd, Some(&session_dir), None).expect("persisted manager")
    } else {
        SessionManager::in_memory(Some(&fixture.cwd), None, None).expect("in-memory manager")
    };
    create_agent_session_runtime(
        factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle: RuntimeLifecycle::default(),
            cwd: fixture.cwd.clone(),
            agent_dir: fixture.agent_dir.clone(),
            session_manager,
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("runtime")
}

fn lifecycle_exercise_extension(
    log: Arc<Mutex<Vec<String>>>,
    switch_path: String,
) -> Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync> {
    Arc::new(move || {
        let log = Arc::clone(&log);
        let switch_path = switch_path.clone();
        vec![InlineExtension {
            name: Some("lifecycle-exercise".to_owned()),
            hidden: false,
            factory: Arc::new(move |api: Arc<ExtensionApi>| {
                let log = Arc::clone(&log);
                let switch_path = switch_path.clone();
                Box::pin(async move {
                    register_exercise_commands(&api, log, switch_path);
                    Ok(())
                })
            }),
        }]
    })
}

fn register_exercise_commands(
    api: &ExtensionApi,
    log: Arc<Mutex<Vec<String>>>,
    switch_path: String,
) {
    let log_exercise = Arc::clone(&log);
    api.register_command(
        "exercise".to_owned(),
        Some("exercise idle wait and reload".to_owned()),
        Arc::new(move |_args, ctx| {
            let log = Arc::clone(&log_exercise);
            Box::pin(async move {
                ctx.wait_for_idle().await.expect("wait_for_idle");
                log.lock().unwrap().push("idle:ok".to_owned());
                ctx.reload().await.expect("reload");
                assert!(ctx.reload().await.is_err(), "old ctx stale after reload");
                log.lock().unwrap().push("reload:stale-checked".to_owned());
            })
        }),
    )
    .expect("register exercise");

    api.register_command(
        "replace".to_owned(),
        Some("exercise setup, nested with_session, fork, navigate, switch".to_owned()),
        Arc::new(move |_args, ctx| {
            let log = Arc::clone(&log);
            let switch_path = switch_path.clone();
            Box::pin(async move {
                let outcome = ctx
                    .new_session(build_nested_new_session_options(
                        Arc::clone(&log),
                        switch_path,
                    ))
                    .await
                    .expect("new_session chain succeeds");
                assert!(!outcome.cancelled);
                assert!(ctx.new_session(NewSessionOptions::default()).await.is_err());
                log.lock().unwrap().push("replace:done".to_owned());
            })
        }),
    )
    .expect("register replace");
}

fn build_nested_new_session_options(
    log: Arc<Mutex<Vec<String>>>,
    switch_path: String,
) -> NewSessionOptions {
    NewSessionOptions {
        parent_session: None,
        setup: Some(Arc::new(|manager| {
            Box::pin(async move {
                manager
                    .with_manager(|manager| manager.append_session_info("setup-persisted"))
                    .map_err(|err| err.to_string())?
                    .map_err(|err| err.to_string())?;
                Ok(())
            })
        })),
        with_session: Some(Arc::new(move |replaced_ctx| {
            let log = Arc::clone(&log);
            let switch_path = switch_path.clone();
            Box::pin(async move {
                let name = replaced_ctx.session_manager()?.get_session_name();
                log.lock()
                    .unwrap()
                    .push(format!("setup-name:{}", name.unwrap_or_default()));

                replaced_ctx
                    .send_message(
                        CustomMessagePayload {
                            custom_type: "note".to_owned(),
                            content: vec![pi_ai::types::UserBlock::Text(
                                pi_ai::types::TextContent {
                                    text: "seeded".to_owned(),
                                    text_signature: None,
                                },
                            )],
                            display: true,
                            details: None,
                        },
                        None,
                    )
                    .await?;
                replaced_ctx
                    .send_user_message(UserContent::Text("nested turn".to_owned()), None)
                    .await?;
                let leaf = replaced_ctx
                    .session_manager()?
                    .get_leaf_id()
                    .map(str::to_owned)
                    .expect("leaf after turn");

                let nav = replaced_ctx
                    .navigate_tree(leaf.clone(), NavigateTreeOptions::default())
                    .await?;
                assert!(!nav.cancelled);
                log.lock().unwrap().push("navigate:ok".to_owned());

                let fork_outcome = replaced_ctx
                    .fork(
                        leaf,
                        build_nested_fork_options(Arc::clone(&log), switch_path),
                    )
                    .await?;
                assert!(!fork_outcome.cancelled);
                assert!(replaced_ctx.get_model().is_err());
                Ok(())
            })
        })),
    }
}

fn build_nested_fork_options(log: Arc<Mutex<Vec<String>>>, switch_path: String) -> ForkOptions {
    ForkOptions {
        position: Some(ForkPosition::At),
        with_session: Some(Arc::new(move |forked_ctx| {
            let log = Arc::clone(&log);
            let switch_path = switch_path.clone();
            Box::pin(async move {
                log.lock().unwrap().push("fork:ok".to_owned());
                let sw_log = Arc::clone(&log);
                let switched = forked_ctx
                    .switch_session(
                        switch_path,
                        SwitchSessionOptions {
                            with_session: Some(Arc::new(move |switched_ctx| {
                                let log = Arc::clone(&sw_log);
                                Box::pin(async move {
                                    let switched_name = switched_ctx
                                        .session_manager()?
                                        .get_session_name()
                                        .unwrap_or_default();
                                    log.lock().unwrap().push(format!("switch:{switched_name}"));
                                    Ok(())
                                })
                            })),
                        },
                    )
                    .await?;
                assert!(!switched.cancelled);
                assert!(
                    forked_ctx
                        .send_user_message(UserContent::Text("stale".to_owned()), None)
                        .await
                        .is_err()
                );
                Ok(())
            })
        })),
    }
}

#[tokio::test]
async fn print_mode_exercises_all_six_actions_setup_persistence_nested_continuation_and_stale_guards()
 {
    let fixture = Fixture::new();
    let other_session_dir = format!("{}/sessions", fixture.agent_dir);
    let mut other_manager =
        SessionManager::create(&fixture.cwd, Some(&other_session_dir), None).expect("other");
    other_manager
        .append_session_info("switched-target")
        .expect("name");
    other_manager
        .append_message(assistant_message("seeded"))
        .expect("flush session file");
    let other_path = other_manager.session_file().expect("path").to_owned();

    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let extensions = lifecycle_exercise_extension(Arc::clone(&log), other_path);
    let captured;
    let code = {
        let runtime = build_runtime(&fixture, true, extensions).await;
        captured = CapturedStdout::new();
        Box::pin(run_print_mode(
            runtime,
            PrintModeOptions {
                mode: PrintModeKind::Json,
                messages: vec![
                    "/exercise".to_owned(),
                    "/replace".to_owned(),
                    "after-switch".to_owned(),
                ],
                ..PrintModeOptions::default()
            },
        ))
        .await
    };

    assert_eq!(code, 0);
    let recorded = log.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![
            "idle:ok",
            "reload:stale-checked",
            "setup-name:setup-persisted",
            "navigate:ok",
            "fork:ok",
            "switch:switched-target",
            "replace:done",
        ]
    );
    let events = captured.parsed();
    assert!(
        events
            .iter()
            .any(|event| event["type"] == "message_end" && event["message"]["role"] == "assistant")
    );
}

#[tokio::test]
async fn setup_failure_keeps_replacement_ready() {
    let fixture = Fixture::new();

    let runtime = build_runtime(&fixture, false, Arc::new(Vec::new)).await;
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("command owner");
    let err = handle
        .new_session(NewSessionOptions {
            parent_session: None,
            setup: Some(Arc::new(|_manager| {
                Box::pin(async { Err("setup exploded".to_owned()) })
            })),
            with_session: None,
        })
        .await
        .expect_err("setup failure must return Err, not cancelled");
    assert!(err.contains("setup exploded"), "{err}");
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Ready(_)
    ));
    assert!(
        !handle
            .current_session()
            .await
            .expect("replacement remains current")
            .is_disposed()
    );
    handle
        .current_session()
        .await
        .expect("replacement")
        .prompt("still usable".to_owned(), None)
        .await
        .expect("prompt after setup failure");
    handle.dispose().await;
    drop(handle);
}

#[tokio::test]
async fn factory_failure_closes_runtime() {
    let fixture = Fixture::new();
    let fail_next = Arc::new(AtomicBool::new(false));
    let fail_flag = Arc::clone(&fail_next);
    let registry = registry_with_faux().await;
    let base_factory = runtime_factory(RuntimeFactoryOptions {
        runtime: registry.runtime().clone(),
        model: faux_model(),
        extensions: Arc::new(Vec::new),
        no_extensions: true,
        tools: None,
    });
    let flaky_factory: pi_coding_agent::core::agent_session_runtime::CreateAgentSessionRuntimeFactory<
        InMemorySettingsStorage,
    > = Arc::new(move |opts| {
        if fail_flag.load(Ordering::SeqCst) {
            Box::pin(async {
                Err(CreateAgentSessionError::ModelRuntime(
                    "factory boom".to_owned(),
                ))
            })
        } else {
            base_factory(opts)
        }
    });
    let runtime = create_agent_session_runtime(
        flaky_factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle: RuntimeLifecycle::default(),
            cwd: fixture.cwd.clone(),
            agent_dir: fixture.agent_dir.clone(),
            session_manager: SessionManager::in_memory(Some(&fixture.cwd), None, None)
                .expect("manager"),
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("initial runtime");
    let initial_session = Arc::clone(runtime.session());
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("command owner");

    let fork_err = handle
        .fork("nonexistent-entry".to_owned(), None, None)
        .await
        .expect_err("invalid fork id must error");
    assert!(fork_err.contains("Invalid entry ID"), "{fork_err}");
    assert!(!initial_session.is_disposed());
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Ready(_)
    ));

    fail_next.store(true, Ordering::SeqCst);
    let replace_err = handle
        .new_session(NewSessionOptions::default())
        .await
        .expect_err("factory boom must error");
    assert!(replace_err.contains("factory boom"), "{replace_err}");
    assert!(initial_session.is_disposed());
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    assert!(handle.current_session().await.is_err());

    handle.dispose().await;
    handle.dispose().await;
    drop(handle);
    drop(initial_session);
}

#[tokio::test]
async fn with_session_failure_preserves_current_or_nested_replacement() {
    for nested in [false, true] {
        let fixture = Fixture::new();
        let runtime = build_runtime(&fixture, false, Arc::new(Vec::new)).await;
        let original = Arc::clone(runtime.session());
        let handle = SessionCommandHandle::spawn(
            runtime,
            Arc::new(|session, handle, route| {
                let actions = handle.command_context_factory(session);
                let session = Arc::clone(session);
                Box::pin(async move {
                    session
                        .bind_extensions(pi_coding_agent::core::agent_session::ExtensionBindings {
                            lifecycle_route: route,
                            command_context_actions_factory: Some(actions),
                            ..Default::default()
                        })
                        .await
                })
            }),
        )
        .expect("command owner");
        let final_id = Arc::new(Mutex::new(None));
        let recorded_id = Arc::clone(&final_id);
        let error = handle
            .new_session(NewSessionOptions {
                with_session: Some(Arc::new(move |ctx| {
                    let recorded_id = Arc::clone(&recorded_id);
                    Box::pin(async move {
                        if nested {
                            let outcome = ctx
                                .new_session(NewSessionOptions {
                                    with_session: Some(Arc::new(move |ctx| {
                                        let recorded_id = Arc::clone(&recorded_id);
                                        Box::pin(async move {
                                            *recorded_id.lock().unwrap() = Some(
                                                ctx.session_manager()?.session_id().to_owned(),
                                            );
                                            Ok(())
                                        })
                                    })),
                                    ..NewSessionOptions::default()
                                })
                                .await?;
                            assert!(!outcome.cancelled);
                        } else {
                            *recorded_id.lock().unwrap() =
                                Some(ctx.session_manager()?.session_id().to_owned());
                        }
                        Err("withSession failed".to_owned())
                    })
                })),
                ..NewSessionOptions::default()
            })
            .await
            .expect_err("callback failure");
        assert!(error.contains("withSession failed"));
        let current = handle
            .current_session()
            .await
            .expect("replacement remains ready");
        assert_eq!(
            Some(current.session_id().expect("manager")),
            *final_id.lock().unwrap()
        );
        assert!(original.is_disposed());
        assert!(!current.is_disposed());
        handle.dispose().await;
        drop(current);
        drop(handle);
        drop(original);
    }
}

fn setup_failure_extension(
    log: Arc<Mutex<Vec<String>>>,
) -> Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync> {
    Arc::new(move || {
        let log = Arc::clone(&log);
        vec![InlineExtension {
            name: Some("setup-failure".to_owned()),
            hidden: false,
            factory: Arc::new(move |api| {
                let log = Arc::clone(&log);
                Box::pin(async move {
                    api.register_command(
                        "fail-setup".to_owned(),
                        None,
                        Arc::new(move |_, ctx| {
                            let log = Arc::clone(&log);
                            Box::pin(async move {
                                let error = ctx
                                    .new_session(NewSessionOptions {
                                        setup: Some(Arc::new(|manager| {
                                            Box::pin(async move {
                                                manager
                                                    .with_manager(|manager| {
                                                        manager.append_session_info("partial")
                                                    })
                                                    .map_err(|error| error.to_string())?
                                                    .map_err(|error| error.to_string())?;
                                                Err("setup error".to_owned())
                                            })
                                        })),
                                        ..NewSessionOptions::default()
                                    })
                                    .await
                                    .expect_err("setup error");
                                assert!(error.contains("setup error"));
                                log.lock().unwrap().push("setup error".to_owned());
                            })
                        }),
                    )?;
                    Ok(())
                })
            }),
        }]
    })
}

#[tokio::test]
async fn print_and_rpc_continue_on_the_replacement_after_setup_error() {
    let fixture = Fixture::new();
    let log = Arc::new(Mutex::new(Vec::new()));
    let extensions = setup_failure_extension(Arc::clone(&log));
    let runtime = build_runtime(&fixture, false, Arc::clone(&extensions)).await;
    let captured = CapturedStdout::new();
    assert_eq!(
        Box::pin(run_print_mode(
            runtime,
            PrintModeOptions {
                mode: PrintModeKind::Text,
                messages: vec!["/fail-setup".to_owned(), "later turn".to_owned()],
                ..PrintModeOptions::default()
            }
        ))
        .await,
        0
    );
    assert_eq!(*log.lock().unwrap(), vec!["setup error"]);
    assert!(captured.text().contains("ok"));

    log.lock().unwrap().clear();
    let runtime = build_runtime(&fixture, false, extensions).await;
    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mode_task = tokio::spawn(async move { run_rpc_mode(runtime, rx).await });
    tx.send(serialize_json_line(
        &json!({"id": "failure", "type": "prompt", "message": "/fail-setup"}),
    ))
    .expect("prompt");
    tokio::time::timeout(Duration::from_secs(5), async {
        while log.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("setup error returns");
    tx.send(serialize_json_line(
        &json!({"id": "later", "type": "bash", "command": "printf usable"}),
    ))
    .expect("later command");
    tx.send(serialize_json_line(
        &json!({"id": "state", "type": "get_state"}),
    ))
    .expect("state");
    drop(tx);
    assert_eq!(mode_task.await.expect("RPC completes"), 0);
    assert_eq!(*log.lock().unwrap(), vec!["setup error"]);
    let lines = captured.parsed();
    assert!(lines.iter().any(|line| line["id"] == "state"
        && line["success"] == true
        && line["data"]["sessionName"] == "partial"));
    assert!(lines.iter().any(|line| line["id"] == "later"
        && line["success"] == true
        && line["data"]["output"] == "usable"));
}

#[tokio::test]
async fn queued_mutation_from_pre_reload_runner_is_rejected_as_stale_at_dequeue() {
    let fixture = Fixture::new();
    let runtime = build_runtime(&fixture, false, Arc::new(Vec::new)).await;
    let initial_session = Arc::clone(runtime.session());
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("command owner");
    let runner_active = initial_session.extension_runner().assert_active_fn();
    let actions = handle.command_context_factory(&initial_session)(runner_active);

    let first = (actions.reload)();
    let second = (actions.reload)();
    let (res1, res2) = tokio::join!(first, second);
    assert!(res1.is_ok(), "first reload succeeds: {res1:?}");
    let stale_err = res2.expect_err("queued second reload must fail stale check at dequeue");
    assert!(stale_err.contains("stale"), "{stale_err}");

    drop(initial_session);
    handle.dispose().await;
    assert!(
        (actions.wait_for_idle)().await.is_ok(),
        "wait_for_idle with expired weak session resolves cleanly"
    );
    drop(handle);
}

#[tokio::test]
async fn real_cancellation_is_distinct_from_failure() {
    let fixture = Fixture::new();
    let extensions: Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync> = Arc::new(|| {
        vec![InlineExtension {
            name: Some("canceller".to_owned()),
            hidden: false,
            factory: Arc::new(|api: Arc<ExtensionApi>| {
                Box::pin(async move {
                    api.on(
                        "session_before_switch",
                        Arc::new(|_event, _ctx| {
                            Box::pin(async {
                                HandlerResult::SessionBefore(SessionBeforeResult::Switch {
                                    cancel: true,
                                })
                            })
                        }),
                    )
                    .expect("hook");
                    Ok(())
                })
            }),
        }]
    });
    let runtime = build_runtime(&fixture, false, extensions).await;
    let initial = Arc::clone(runtime.session());
    let handle =
        SessionCommandHandle::spawn(runtime, Arc::new(|_, _, _| Box::pin(async { Ok(()) })))
            .expect("command owner");

    let setup_called = Arc::new(AtomicBool::new(false));
    let setup_flag = Arc::clone(&setup_called);
    let outcome = handle
        .new_session(NewSessionOptions {
            setup: Some(Arc::new(move |_| {
                setup_flag.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            })),
            ..NewSessionOptions::default()
        })
        .await
        .expect("cancellation returns Ok(cancelled: true)");
    assert!(outcome.cancelled);
    assert!(!setup_called.load(Ordering::SeqCst));
    assert!(!initial.is_disposed());
    assert!(Arc::ptr_eq(
        &handle.current_session().await.expect("still active"),
        &initial
    ));
    handle.dispose().await;
    drop(handle);
    drop(initial);
}

fn rpc_confirm_before_switch_extension(
    prompt_calls: Arc<AtomicUsize>,
) -> Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync> {
    Arc::new(move || {
        let prompt_counter = Arc::clone(&prompt_calls);
        vec![InlineExtension {
            name: Some("rpc-ui-before-switch".to_owned()),
            hidden: false,
            factory: Arc::new(move |api: Arc<ExtensionApi>| {
                let prompt_counter = Arc::clone(&prompt_counter);
                Box::pin(async move {
                    api.on(
                        "session_before_switch",
                        Arc::new(move |_event, ctx| {
                            let prompt_counter = Arc::clone(&prompt_counter);
                            Box::pin(async move {
                                prompt_counter.fetch_add(1, Ordering::SeqCst);
                                let ui = ctx
                                    .ui()
                                    .ok()
                                    .flatten()
                                    .and_then(|ui| {
                                        let any: Arc<dyn std::any::Any + Send + Sync> = ui;
                                        any.downcast::<RpcUiContext>().ok()
                                    })
                                    .expect("RpcUiContext bound");
                                let confirmed = ui
                                    .confirm(
                                        "Confirm switch".to_owned(),
                                        "Allow new session?".to_owned(),
                                        None,
                                    )
                                    .await;
                                HandlerResult::SessionBefore(SessionBeforeResult::Switch {
                                    cancel: !confirmed,
                                })
                            })
                        }),
                    )
                    .expect("register before_switch");
                    Ok(())
                })
            }),
        }]
    })
}

#[tokio::test]
async fn rpc_input_demux_delivers_ui_response_during_replacement_while_get_state_is_queued() {
    let fixture = Fixture::new();
    let prompt_calls = Arc::new(AtomicUsize::new(0));
    let extensions = rpc_confirm_before_switch_extension(Arc::clone(&prompt_calls));

    let initial_id;
    let captured;
    let tx;
    let mode_task = {
        let runtime = build_runtime(&fixture, false, extensions).await;
        initial_id = runtime.session().session_id().expect("manager");
        take_over_stdout();
        captured = CapturedStdout::new();
        let (input, rx) = mpsc::unbounded_channel();
        tx = input;
        tokio::spawn(run_rpc_mode(runtime, rx))
    };

    tx.send(serialize_json_line(&json!({
        "id": "new-1",
        "type": "new_session"
    })))
    .expect("send new_session");

    let deadline = Instant::now() + Duration::from_secs(5);
    let ui_request_id = loop {
        if let Some(id) = captured.parsed().iter().find_map(|line| {
            (line["type"] == "extension_ui_request" && line["method"] == "confirm")
                .then(|| line["id"].as_str().map(str::to_owned))
                .flatten()
        }) {
            break id;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for confirm request"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };

    tx.send(serialize_json_line(&json!({
        "id": "state-after",
        "type": "get_state"
    })))
    .expect("send get_state");
    tx.send(serialize_json_line(&json!({
        "type": "extension_ui_response",
        "id": ui_request_id,
        "confirmed": true
    })))
    .expect("send ui response");

    let deadline = Instant::now() + Duration::from_secs(5);
    let lines = loop {
        let lines = captured.parsed();
        if lines.iter().any(|l| l["id"] == "new-1")
            && lines.iter().any(|l| l["id"] == "state-after")
        {
            break lines;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for responses; saw {lines:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };

    drop(tx);
    let exit_code = mode_task.await.expect("rpc task");
    assert_eq!(exit_code, 0);
    assert_eq!(prompt_calls.load(Ordering::SeqCst), 1);

    let new_resp = lines
        .iter()
        .find(|l| l["id"] == "new-1")
        .expect("new_session resp");
    assert_eq!(new_resp["success"], true);
    assert_eq!(new_resp["data"]["cancelled"], false);

    let state_resp = lines
        .iter()
        .find(|l| l["id"] == "state-after")
        .expect("get_state resp");
    assert_eq!(state_resp["success"], true);
    assert_ne!(
        state_resp["data"]["sessionId"].as_str(),
        Some(initial_id.as_str()),
        "get_state after confirmed replacement must observe the new session"
    );
}

#[tokio::test]
async fn rpc_eof_drains_slow_bash_and_queued_get_state() {
    let fixture = Fixture::new();
    let runtime = build_runtime(&fixture, false, Arc::new(Vec::new)).await;
    let session = Arc::clone(runtime.session());
    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(serialize_json_line(&json!({
        "id": "slow-bash",
        "type": "bash",
        "command": "sleep 2; printf 'drained bash'"
    })))
    .expect("send bash");
    tx.send(serialize_json_line(&json!({
        "id": "queued-state",
        "type": "get_state"
    })))
    .expect("send get_state");
    drop(tx);

    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), run_rpc_mode(runtime, rx))
            .await
            .expect("ordinary commands drain after EOF"),
        0
    );
    let lines = captured.parsed();
    let replies: Vec<_> = lines
        .iter()
        .filter(|line| line["type"] == "response")
        .collect();
    assert_eq!(replies.len(), 2, "{lines:?}");
    assert_eq!(replies[0]["id"], "slow-bash");
    assert_eq!(replies[0]["success"], true);
    assert_eq!(replies[0]["data"]["exitCode"], 0);
    assert_eq!(replies[0]["data"]["output"], "drained bash");
    assert_eq!(replies[1]["id"], "queued-state");
    assert_eq!(replies[1]["success"], true);
    assert!(
        serde_json::to_value(&session.agent().state().messages)
            .expect("serialize transcript")
            .as_array()
            .expect("messages")
            .iter()
            .any(|message| message["role"] == "bashExecution"
                && message["output"] == "drained bash"
                && message["exitCode"] == 0)
    );
}

#[tokio::test]
async fn rpc_ui_cancel_pending_unwinds_waiters_and_sync_jsonl_reader_frames_lf_only() {
    let ui = RpcUiContext::new();
    let _captured = CapturedStdout::new();
    let ui_wait = Arc::clone(&ui);
    let waiter =
        tokio::spawn(async move { ui_wait.confirm("t".to_owned(), "m".to_owned(), None).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(ui.cancel_pending());
    assert!(!waiter.await.expect("waiter resolves cleanly"));
    assert!(!ui.cancel_pending());
    assert!(
        !ui.confirm("late".to_owned(), "closed".to_owned(), None)
            .await
    );

    let payload = "{\"a\":\"x\u{2028}y\"}\r\n{\"b\":2}\n{\"tail\":3}";
    let mut rx = spawn_sync_jsonl_reader(std::io::Cursor::new(payload.as_bytes().to_vec()));
    let mut decoded = Vec::new();
    while let Some(line) = rx.recv().await {
        decoded.push(line);
    }
    assert_eq!(
        decoded,
        vec!["{\"a\":\"x\u{2028}y\"}", "{\"b\":2}", "{\"tail\":3}"]
    );
}

#[tokio::test]
async fn session_command_handle_direct_actions_debug_and_closed_after_dispose() {
    let fixture = Fixture::new();
    let extensions: Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync> = Arc::new(Vec::new);
    let runtime = build_runtime(&fixture, false, extensions).await;
    let handle = SessionCommandHandle::spawn(
        runtime,
        Arc::new(|_session, _handle, _route| Box::pin(async { Ok(()) })),
    )
    .expect("command owner");

    assert!(format!("{handle:?}").contains("SessionCommandHandle"));
    let snap = handle.state_snapshot();
    assert!(format!("{snap:?}").contains("Ready"));
    assert!(matches!(snap, RuntimeSessionState::Ready(_)));

    let session = handle.current_session().await.expect("ready session");
    session
        .prompt("hello".to_owned(), None)
        .await
        .expect("prompt succeeds");
    let leaf = session.leaf_id().expect("manager").expect("leaf");

    let nav = handle
        .navigate_tree(leaf.clone(), NavigateTreeOptions::default())
        .await
        .expect("navigate_tree");
    assert!(!nav.cancelled);
    handle.reload().await.expect("reload");

    let user_entry_id = session
        .user_messages_for_forking()
        .expect("manager")
        .into_iter()
        .next()
        .map(|(entry_id, _)| entry_id)
        .expect("user entry id for fork");

    let forked = handle
        .fork(
            user_entry_id,
            Some(pi_coding_agent::extensions::reasons::ForkPosition::Before),
            None,
        )
        .await
        .expect("fork before");
    assert!(!forked.cancelled);

    handle.dispose().await;
    handle.dispose().await;
    assert!(matches!(
        handle.state_snapshot(),
        RuntimeSessionState::Closed
    ));
    assert!(format!("{:?}", handle.state_snapshot()).contains("Closed"));
    assert!(handle.current_session().await.is_err());
    assert!(
        handle
            .new_session(NewSessionOptions::default())
            .await
            .is_err()
    );
    assert!(handle.fork("missing".to_owned(), None, None).await.is_err());
    assert!(
        handle
            .switch_session("missing".to_owned(), SwitchSessionOptions::default())
            .await
            .is_err()
    );
    assert!(
        handle
            .navigate_tree("missing".to_owned(), NavigateTreeOptions::default())
            .await
            .is_err()
    );
    assert!(handle.reload().await.is_err());
    drop(session);
    drop(snap);
    drop(handle);
}

#[tokio::test]
async fn print_mode_text_output_and_rpc_commands_and_parse_error_paths() {
    let fixture = Fixture::new();
    let extensions: Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync> = Arc::new(|| {
        vec![InlineExtension {
            name: Some("slash-ext".to_owned()),
            hidden: false,
            factory: Arc::new(|api: Arc<ExtensionApi>| {
                Box::pin(async move {
                    api.register_command(
                        "ping".to_owned(),
                        Some("ping desc".to_owned()),
                        Arc::new(|_args, _ctx| Box::pin(async {})),
                    )?;
                    Ok(())
                })
            }),
        }]
    });

    let captured;
    let code = {
        let runtime = build_runtime(&fixture, false, Arc::clone(&extensions)).await;
        captured = CapturedStdout::new();
        Box::pin(run_print_mode(
            runtime,
            PrintModeOptions {
                mode: PrintModeKind::Text,
                initial_message: Some("first".to_owned()),
                initial_images: Vec::new(),
                messages: vec!["second".to_owned()],
            },
        ))
        .await
    };
    assert_eq!(code, 0);
    assert!(captured.text().contains("ok"));

    let rpc_captured;
    let rpc_code = {
        let rpc_runtime = build_runtime(&fixture, false, extensions).await;
        take_over_stdout();
        rpc_captured = CapturedStdout::new();
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send("{not-valid-json".to_owned()).unwrap();
        tx.send(serialize_json_line(&json!({
            "id": "cmds-1",
            "type": "get_commands"
        })))
        .unwrap();
        tx.send(serialize_json_line(&json!({
            "id": "fork-bad",
            "type": "fork",
            "entryId": "nonexistent-entry"
        })))
        .unwrap();
        drop(tx);
        run_rpc_mode(rpc_runtime, rx).await
    };
    assert_eq!(rpc_code, 0);
    let lines = rpc_captured.parsed();
    assert!(
        lines
            .iter()
            .any(|l| l["command"] == "parse" && l["success"] == false)
    );
    assert!(
        lines
            .iter()
            .any(|l| l["id"] == "fork-bad" && l["success"] == false)
    );
    let cmds = lines
        .iter()
        .find(|l| l["id"] == "cmds-1")
        .expect("get_commands response");
    assert_eq!(cmds["success"], true);
    assert!(
        cmds["data"]["commands"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["name"] == "ping")
    );
}

#[tokio::test]
async fn print_mode_reports_prompt_errors_and_exits_nonzero() {
    let fixture = Fixture::new();
    let empty_registry = common::model_layer::create_in_memory_model_registry(
        common::model_layer::empty_auth_storage(),
    )
    .await;
    let no_model_factory = runtime_factory(RuntimeFactoryOptions {
        runtime: empty_registry.runtime().clone(),
        model: faux_model(),
        extensions: Arc::new(Vec::new),
        no_extensions: true,
        tools: None,
    });
    let _captured;
    let code_init = {
        let runtime_init = create_agent_session_runtime(
            no_model_factory.clone(),
            CreateAgentSessionRuntimeOptions {
                lifecycle: RuntimeLifecycle::default(),
                cwd: fixture.cwd.clone(),
                agent_dir: fixture.agent_dir.clone(),
                session_manager: SessionManager::in_memory(Some(&fixture.cwd), None, None).unwrap(),
                session_start_event: None,
                project_trust_context: None,
            },
        )
        .await
        .expect("runtime");
        _captured = CapturedStdout::new();
        Box::pin(run_print_mode(
            runtime_init,
            PrintModeOptions {
                mode: PrintModeKind::Text,
                initial_message: Some("fail-initial".to_owned()),
                initial_images: Vec::new(),
                messages: Vec::new(),
            },
        ))
        .await
    };
    assert_eq!(code_init, 1);

    let code_msg = {
        let runtime_msg = create_agent_session_runtime(
            no_model_factory,
            CreateAgentSessionRuntimeOptions {
                lifecycle: RuntimeLifecycle::default(),
                cwd: fixture.cwd.clone(),
                agent_dir: fixture.agent_dir.clone(),
                session_manager: SessionManager::in_memory(Some(&fixture.cwd), None, None).unwrap(),
                session_start_event: None,
                project_trust_context: None,
            },
        )
        .await
        .expect("runtime");
        Box::pin(run_print_mode(
            runtime_msg,
            PrintModeOptions {
                mode: PrintModeKind::Text,
                initial_message: None,
                initial_images: Vec::new(),
                messages: vec!["fail-message".to_owned()],
            },
        ))
        .await
    };
    assert_eq!(code_msg, 1);
}

#[tokio::test]
async fn session_config_and_services_debug_and_default_shapes() {
    use pi_coding_agent::core::agent_session::{
        BashExecutionOptions, ExtensionBindings, PromptOptions,
    };
    use pi_coding_agent::core::agent_session_services::CreateAgentSessionServicesOptions;

    let prompt_opts = PromptOptions::default();
    assert!(format!("{prompt_opts:?}").contains("PromptOptions"));
    let bindings = ExtensionBindings::default();
    assert!(format!("{bindings:?}").contains("ExtensionBindings"));
    drop(bindings);
    let bash_opts = BashExecutionOptions::default();
    assert!(format!("{bash_opts:?}").contains("BashExecutionOptions"));
    let svc_opts = CreateAgentSessionServicesOptions::<InMemorySettingsStorage>::default();
    assert!(format!("{svc_opts:?}").contains("CreateAgentSessionServicesOptions"));

    let fixture = Fixture::new();
    let runtime = build_runtime(&fixture, false, Arc::new(Vec::new)).await;
    let services_dbg = format!("{:?}", runtime.services());
    assert!(services_dbg.contains("AgentSessionServices"));
}

#[tokio::test]
async fn new_session_setup_failure_keeps_installed_replacement_and_skips_success_callbacks() {
    let fixture = Fixture::new();
    let registry = registry_with_faux().await;
    let base_factory = runtime_factory(RuntimeFactoryOptions {
        runtime: registry.runtime().clone(),
        model: faux_model(),
        extensions: Arc::new(Vec::new),
        no_extensions: true,
        tools: None,
    });
    let created_sessions: Arc<Mutex<Vec<Arc<AgentSession<InMemorySettingsStorage>>>>> =
        Arc::new(Mutex::new(Vec::new()));
    let recorded_sessions = Arc::clone(&created_sessions);
    let observing_factory: pi_coding_agent::core::agent_session_runtime::CreateAgentSessionRuntimeFactory<
        InMemorySettingsStorage,
    > = Arc::new(move |opts| {
        let recorded = Arc::clone(&recorded_sessions);
        let fut = base_factory(opts);
        Box::pin(async move {
            let result = fut.await?;
            recorded
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Arc::clone(&result.session));
            Ok(result)
        })
    });
    let mut runtime = create_agent_session_runtime(
        observing_factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle: RuntimeLifecycle::default(),
            cwd: fixture.cwd.clone(),
            agent_dir: fixture.agent_dir.clone(),
            session_manager: SessionManager::in_memory(Some(&fixture.cwd), None, None)
                .expect("manager"),
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("initial runtime");
    let rebind_called = Arc::new(AtomicBool::new(false));
    let rebind_flag = Arc::clone(&rebind_called);
    runtime.set_rebind_session(Some(Arc::new(move |_, _route| {
        rebind_flag.store(true, Ordering::SeqCst);
        Box::pin(async {})
    })));
    let with_session_called = Arc::new(AtomicBool::new(false));
    let with_session_flag = Arc::clone(&with_session_called);

    let initial_session = Arc::clone(runtime.session());
    let (mutated_tx, mutated_rx) = tokio::sync::oneshot::channel();
    let (resume_tx, resume_rx) = tokio::sync::oneshot::channel();
    let observed_sessions = Arc::clone(&created_sessions);
    let observer = async move {
        mutated_rx.await.expect("setup suspended");
        let replacement = Arc::clone(&observed_sessions.lock().unwrap()[1]);
        assert_pending_partial_setup(&replacement);
        drop(replacement);
        resume_tx.send(()).expect("resume setup");
    };
    let replacement = runtime.new_session(NewSessionRequest {
        parent_session: None,
        setup: Some(Box::new(move |manager| {
            Box::pin(async move {
                manager
                    .with_manager(seed_partial_setup)
                    .map_err(|error| error.to_string())?;
                mutated_tx.send(()).expect("publish mutations");
                resume_rx.await.expect("observer");
                Err("setup failed".to_owned())
            })
        })),
        with_session: Some(Box::new(move |_| {
            with_session_flag.store(true, Ordering::SeqCst);
            Box::pin(async { Ok(()) })
        })),
    });
    let (result, ()) = tokio::join!(replacement, observer);
    let err = result.expect_err("setup error must fail new_session");
    assert!(err.to_string().contains("setup failed"), "{err}");

    let sessions = created_sessions
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(sessions.len(), 2);
    assert!(!Arc::ptr_eq(runtime.session(), &initial_session));
    assert!(Arc::ptr_eq(runtime.session(), &sessions[1]));
    assert!(initial_session.is_disposed());
    assert!(!sessions[1].is_disposed());
    assert!(sessions[1].agent().state().messages.is_empty());
    assert!(!rebind_called.load(Ordering::SeqCst));
    assert!(!with_session_called.load(Ordering::SeqCst));
    runtime.dispose().await;
    drop(initial_session);
    drop(runtime);
}

fn seed_partial_setup(manager: &mut SessionManager) {
    manager.append_session_info("partial").expect("name");
    manager
        .append_message(user_message("partial message"))
        .expect("message");
}

fn assert_pending_partial_setup(session: &AgentSession<InMemorySettingsStorage>) {
    assert_eq!(
        session.session_name().expect("manager").as_deref(),
        Some("partial")
    );
    assert_eq!(session.session_stats().expect("manager").user_messages, 1);
    assert!(session.agent().state().messages.is_empty());
    assert!(!session.is_disposed());
}

#[tokio::test]
async fn new_session_setup_restores_messages_on_replacement_before_rebind() {
    let fixture = Fixture::new();
    let mut runtime = build_runtime(&fixture, false, Arc::new(Vec::new)).await;
    let initial_session = Arc::clone(runtime.session());
    let rebind_saw_seeded_state = Arc::new(AtomicBool::new(false));
    let rebind_flag = Arc::clone(&rebind_saw_seeded_state);
    runtime.set_rebind_session(Some(Arc::new(move |session, _route| {
        let seeded = session.session_name().expect("manager").as_deref()
            == Some("seeded-before-apply")
            && session.agent().state().messages.len() == 1;
        rebind_flag.store(seeded, Ordering::SeqCst);
        Box::pin(async {})
    })));

    let outcome = runtime
        .new_session(NewSessionRequest {
            parent_session: None,
            setup: Some(Box::new(|manager| {
                Box::pin(async move {
                    manager
                        .with_manager(|manager| {
                            manager
                                .append_session_info("seeded-before-apply")
                                .map_err(|error| error.to_string())?;
                            manager
                                .append_message(user_message("seeded message"))
                                .map_err(|error| error.to_string())?;
                            Ok(())
                        })
                        .map_err(|error| error.to_string())?
                })
            })),
            with_session: None,
        })
        .await
        .expect("new_session setup succeeds");
    assert!(!outcome.cancelled);
    assert!(!Arc::ptr_eq(runtime.session(), &initial_session));
    assert!(initial_session.is_disposed());
    assert!(!runtime.session().is_disposed());
    assert!(rebind_saw_seeded_state.load(Ordering::SeqCst));
    assert_eq!(
        runtime
            .session()
            .session_name()
            .expect("manager")
            .as_deref(),
        Some("seeded-before-apply")
    );
    assert_eq!(runtime.session().agent().state().messages.len(), 1);
    runtime.dispose().await;
    drop(initial_session);
    drop(runtime);
}

fn rpc_shutdown_dialog_extension(
    quit_shutdowns: Arc<AtomicUsize>,
    late_dialog_calls: Arc<AtomicUsize>,
) -> Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync> {
    use pi_coding_agent::extensions::events::ExtensionEvent;
    use pi_coding_agent::extensions::reasons::SessionShutdownReason;

    Arc::new(move || {
        let quit_shutdowns = Arc::clone(&quit_shutdowns);
        let late_dialog_calls = Arc::clone(&late_dialog_calls);
        vec![InlineExtension {
            name: Some("rpc-shutdown-dialog".to_owned()),
            hidden: false,
            factory: Arc::new(move |api: Arc<ExtensionApi>| {
                let quit_shutdowns = Arc::clone(&quit_shutdowns);
                let late_dialog_calls = Arc::clone(&late_dialog_calls);
                Box::pin(async move {
                    let switch_late = Arc::clone(&late_dialog_calls);
                    api.on(
                        "session_before_switch",
                        Arc::new(move |_event, ctx| {
                            let switch_late = Arc::clone(&switch_late);
                            Box::pin(async move {
                                let ui = ctx
                                    .ui()
                                    .ok()
                                    .flatten()
                                    .and_then(|ui| {
                                        let any: Arc<dyn std::any::Any + Send + Sync> = ui;
                                        any.downcast::<RpcUiContext>().ok()
                                    })
                                    .expect("RpcUiContext bound");
                                let confirmed = ui
                                    .confirm(
                                        "Confirm switch".to_owned(),
                                        "Allow new session?".to_owned(),
                                        None,
                                    )
                                    .await;
                                if !confirmed {
                                    switch_late.fetch_add(1, Ordering::SeqCst);
                                    let _ = ui
                                        .confirm(
                                            "Follow-up switch".to_owned(),
                                            "Second dialog during unwind".to_owned(),
                                            None,
                                        )
                                        .await;
                                }
                                HandlerResult::SessionBefore(SessionBeforeResult::Switch {
                                    cancel: !confirmed,
                                })
                            })
                        }),
                    )
                    .expect("register before_switch");

                    api.on(
                        "session_shutdown",
                        Arc::new(move |event, ctx| {
                            let quit_shutdowns = Arc::clone(&quit_shutdowns);
                            let late_dialog_calls = Arc::clone(&late_dialog_calls);
                            Box::pin(async move {
                                if matches!(
                                    event,
                                    ExtensionEvent::SessionShutdown {
                                        reason: SessionShutdownReason::Quit,
                                        ..
                                    }
                                ) {
                                    quit_shutdowns.fetch_add(1, Ordering::SeqCst);
                                    if let Some(ui) = ctx.ui().ok().flatten().and_then(|ui| {
                                        let any: Arc<dyn std::any::Any + Send + Sync> = ui;
                                        any.downcast::<RpcUiContext>().ok()
                                    }) {
                                        late_dialog_calls.fetch_add(1, Ordering::SeqCst);
                                        let _ = ui
                                            .confirm(
                                                "Cleanup confirm".to_owned(),
                                                "Cleanup dialog on quit".to_owned(),
                                                None,
                                            )
                                            .await;
                                    }
                                }
                                HandlerResult::None
                            })
                        }),
                    )
                    .expect("register shutdown");
                    Ok(())
                })
            }),
        }]
    })
}

async fn wait_for_confirm_request_id(captured: &CapturedStdout, title: &str) -> String {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(id) = captured.parsed().iter().find_map(|line| {
            (line["type"] == "extension_ui_request"
                && line["method"] == "confirm"
                && line["title"] == title)
                .then(|| line["id"].as_str().map(str::to_owned))
                .flatten()
        }) {
            return id;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for confirm request {title:?}; saw {:?}",
            captured.parsed()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn rpc_eof_with_outstanding_confirmation_cancels_dialog_and_exits_boundedly() {
    let fixture = Fixture::new();
    let quit_shutdowns = Arc::new(AtomicUsize::new(0));
    let late_dialog_calls = Arc::new(AtomicUsize::new(0));
    let runtime = build_runtime(
        &fixture,
        false,
        rpc_shutdown_dialog_extension(Arc::clone(&quit_shutdowns), Arc::clone(&late_dialog_calls)),
    )
    .await;

    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mode_task = tokio::spawn(async move { run_rpc_mode(runtime, rx).await });

    tx.send(serialize_json_line(&json!({
        "id": "new-eof",
        "type": "new_session"
    })))
    .expect("send new_session");

    let _request_id = wait_for_confirm_request_id(&captured, "Confirm switch").await;
    drop(tx);

    let exit_code = tokio::time::timeout(Duration::from_secs(3), mode_task)
        .await
        .expect("RPC EOF must unwind outstanding confirmation without hanging")
        .expect("rpc task");
    assert_eq!(exit_code, 0);
    assert_eq!(quit_shutdowns.load(Ordering::SeqCst), 1);
    assert!(late_dialog_calls.load(Ordering::SeqCst) >= 2);
    assert!(
        captured
            .parsed()
            .iter()
            .all(|line| line["title"] != "Follow-up switch" && line["title"] != "Cleanup confirm"),
        "closed UI must reject late dialogs without emitting new prompts: {:?}",
        captured.parsed()
    );
}

#[cfg(unix)]
async fn assert_rpc_signal_exits_with_late_dialogs(
    signal: nix::sys::signal::Signal,
    expected_code: i32,
) {
    let fixture = Fixture::new();
    let quit_shutdowns = Arc::new(AtomicUsize::new(0));
    let late_dialog_calls = Arc::new(AtomicUsize::new(0));
    let runtime = build_runtime(
        &fixture,
        false,
        rpc_shutdown_dialog_extension(Arc::clone(&quit_shutdowns), Arc::clone(&late_dialog_calls)),
    )
    .await;

    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mode_task = tokio::spawn(async move { run_rpc_mode(runtime, rx).await });

    tx.send(serialize_json_line(&json!({
        "id": "new-signal",
        "type": "new_session"
    })))
    .expect("send new_session");

    let _request_id = wait_for_confirm_request_id(&captured, "Confirm switch").await;
    nix::sys::signal::raise(signal).expect("deliver signal");

    let exit_code = tokio::time::timeout(Duration::from_secs(3), mode_task)
        .await
        .expect("RPC signal shutdown must reject late cleanup dialogs without hanging")
        .expect("rpc task");
    drop(tx);
    assert_eq!(exit_code, expected_code);
    assert_eq!(quit_shutdowns.load(Ordering::SeqCst), 1);
    assert!(late_dialog_calls.load(Ordering::SeqCst) >= 1);
    assert!(
        captured
            .parsed()
            .iter()
            .all(|line| line["title"] != "Follow-up switch" && line["title"] != "Cleanup confirm"),
        "closed UI must reject late dialogs during signal shutdown: {:?}",
        captured.parsed()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn rpc_sigterm_with_open_stdin_rejects_late_cleanup_dialogs_and_disposes_once() {
    assert_rpc_signal_exits_with_late_dialogs(nix::sys::signal::Signal::SIGTERM, 143).await;
}

#[cfg(unix)]
#[tokio::test]
async fn rpc_sighup_with_open_stdin_rejects_late_cleanup_dialogs_and_disposes_once() {
    assert_rpc_signal_exits_with_late_dialogs(nix::sys::signal::Signal::SIGHUP, 129).await;
}

#[tokio::test]
async fn rpc_session_replacement_releases_previous_session_while_runtime_is_live() {
    use std::sync::Weak;

    let fixture = Fixture::new();
    let registry = registry_with_faux().await;
    let base_factory = runtime_factory(RuntimeFactoryOptions {
        runtime: registry.runtime().clone(),
        model: faux_model(),
        extensions: Arc::new(Vec::new),
        no_extensions: true,
        tools: None,
    });
    let created_weaks: Arc<Mutex<Vec<Weak<AgentSession<InMemorySettingsStorage>>>>> =
        Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&created_weaks);
    let observing_factory: pi_coding_agent::core::agent_session_runtime::CreateAgentSessionRuntimeFactory<
        InMemorySettingsStorage,
    > = Arc::new(move |opts| {
        let recorded = Arc::clone(&recorded);
        let fut = base_factory(opts);
        Box::pin(async move {
            let result = fut.await?;
            recorded
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Arc::downgrade(&result.session));
            Ok(result)
        })
    });
    let runtime = create_agent_session_runtime(
        observing_factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle: RuntimeLifecycle::default(),
            cwd: fixture.cwd.clone(),
            agent_dir: fixture.agent_dir.clone(),
            session_manager: SessionManager::in_memory(Some(&fixture.cwd), None, None)
                .expect("manager"),
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("initial runtime");

    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mode_task = tokio::spawn(async move { run_rpc_mode(runtime, rx).await });

    for (idx, req_id) in ["rep-1", "rep-2"].into_iter().enumerate() {
        send_new_session_and_wait(&tx, &captured, req_id).await;
        let release_deadline = Instant::now() + Duration::from_secs(2);
        let released = loop {
            let is_gone = created_weaks.lock().unwrap_or_else(PoisonError::into_inner)[idx]
                .upgrade()
                .is_none();
            if is_gone {
                break true;
            }
            if Instant::now() >= release_deadline {
                break false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert!(
            released,
            "replaced session #{idx} must drop while RPC runtime remains live"
        );
    }

    assert!(
        created_weaks.lock().unwrap_or_else(PoisonError::into_inner)[2]
            .upgrade()
            .is_some(),
        "active session must remain alive before shutdown"
    );

    drop(tx);
    let exit_code = tokio::time::timeout(Duration::from_secs(3), mode_task)
        .await
        .expect("rpc exits cleanly")
        .expect("rpc task");
    assert_eq!(exit_code, 0);
}

#[cfg(unix)]
struct NativeChildCleanup {
    pid_file: std::path::PathBuf,
}

#[cfg(unix)]
#[path = "common/native_rpc_ui.rs"]
mod native_rpc_ui;

#[cfg(unix)]
impl NativeChildCleanup {
    fn recorded_pids(&self) -> Vec<i32> {
        std::fs::read_to_string(&self.pid_file)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| line.trim().parse::<i32>().ok())
            .collect()
    }
}

#[cfg(unix)]
impl Drop for NativeChildCleanup {
    fn drop(&mut self) {
        for pid in self.recorded_pids() {
            let _ = nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(pid),
                nix::sys::signal::Signal::SIGKILL,
            );
        }
    }
}

#[cfg(unix)]
fn write_native_retire_script(root: &std::path::Path) -> (std::path::PathBuf, NativeChildCleanup) {
    use std::os::unix::fs::PermissionsExt as _;

    use pi_coding_agent::extensions::host::{
        EXTENSION_PROTOCOL_VERSION, ExtensionIdentity, Frame, encode_frame,
    };

    let hello_path = root.join("native-hello.bin");
    let reg_path = root.join("native-reg.bin");
    let ready_path = root.join("native-ready.bin");
    let pid_file = root.join("native-pids.log");
    let script_path = root.join("native-ext.sh");

    std::fs::write(
        &hello_path,
        encode_frame(&Frame::Hello {
            protocol_version: EXTENSION_PROTOCOL_VERSION,
            extension: ExtensionIdentity {
                name: "retire-probe".to_owned(),
                version: "0.1.0".to_owned(),
            },
        })
        .expect("hello frame"),
    )
    .expect("write hello");
    std::fs::write(
        &reg_path,
        encode_frame(&Frame::RegisterEvent {
            channel: "agent_start".to_owned(),
        })
        .expect("reg frame"),
    )
    .expect("write reg");
    std::fs::write(
        &ready_path,
        encode_frame(&Frame::Ready).expect("ready frame"),
    )
    .expect("write ready");
    let body = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$$\" >> '{pids}'\ncat '{hello}' '{reg}' '{ready}'\nwhile IFS= read -r _; do :; done\n",
        pids = pid_file.display(),
        hello = hello_path.display(),
        reg = reg_path.display(),
        ready = ready_path.display(),
    );
    std::fs::write(&script_path, body).expect("write native script");
    std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod native script");
    (script_path, NativeChildCleanup { pid_file })
}

#[cfg(unix)]
fn native_extension_runtime_factory(
    model_runtime: pi_coding_agent::model_runtime::ModelRuntime,
    ext_path: String,
) -> pi_coding_agent::core::agent_session_runtime::CreateAgentSessionRuntimeFactory<
    InMemorySettingsStorage,
> {
    use pi_coding_agent::core::agent_session_runtime::CreateAgentSessionRuntimeResult;
    use pi_coding_agent::core::agent_session_services::{
        CreateAgentSessionFromServicesOptions, CreateAgentSessionServicesOptions,
        create_agent_session_from_services, create_agent_session_services,
    };
    use pi_coding_agent::resource_loader::DefaultResourceLoaderOptions;

    Arc::new(move |options: CreateAgentSessionRuntimeOptions| {
        let model_runtime = model_runtime.clone();
        let ext_path = ext_path.clone();
        Box::pin(async move {
            let services = create_agent_session_services::<InMemorySettingsStorage>(
                CreateAgentSessionServicesOptions {
                    lifecycle: options.lifecycle.clone(),
                    cwd: options.cwd.clone(),
                    agent_dir: Some(options.agent_dir.clone()),
                    settings_manager: None,
                    model_runtime: Some(model_runtime),
                    model_runtime_signal: None,
                    extension_flag_values: None,
                    resource_loader_options: Some(DefaultResourceLoaderOptions {
                        cwd: options.cwd.clone(),
                        agent_dir: options.agent_dir.clone(),
                        additional_extension_paths: vec![ext_path],
                        no_extensions: true,
                        no_skills: true,
                        no_prompt_templates: true,
                        no_themes: true,
                        no_context_files: true,
                        ..DefaultResourceLoaderOptions::default()
                    }),
                    resource_loader_reload_options: None,
                    offline: false,
                },
            )
            .await
            .map_err(CreateAgentSessionError::ModelRuntime)?;
            let services_for_result = services.clone();
            let diagnostics = services.diagnostics.clone();
            let result =
                create_agent_session_from_services(CreateAgentSessionFromServicesOptions {
                    services,
                    session_manager: options.session_manager,
                    session_start_event: options.session_start_event,
                    model: Some(faux_model()),
                    thinking_level: None,
                    scoped_models: None,
                    tools: None,
                    exclude_tools: None,
                    no_tools: None,
                    custom_tools: None,
                })
                .await?;
            Ok(CreateAgentSessionRuntimeResult {
                session: result.session,
                extensions_result: result.extensions_result,
                model_fallback_message: result.model_fallback_message,
                services: services_for_result,
                diagnostics,
            })
        })
    })
}

async fn send_new_session_and_wait(
    tx: &mpsc::UnboundedSender<String>,
    captured: &CapturedStdout,
    req_id: &str,
) {
    tx.send(serialize_json_line(&json!({
        "id": req_id,
        "type": "new_session"
    })))
    .expect("send new_session");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if captured
            .parsed()
            .iter()
            .any(|line| line["id"] == req_id && line["success"] == true)
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {req_id} response"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(unix)]
#[tokio::test]
async fn rpc_session_replacement_retires_native_extension_children_while_live() {
    let fixture = Fixture::new();
    let root = std::path::PathBuf::from(&fixture.cwd);
    let (script_path, cleanup) = write_native_retire_script(&root);

    let registry = registry_with_faux().await;
    let factory = native_extension_runtime_factory(
        registry.runtime().clone(),
        script_path.to_string_lossy().into_owned(),
    );
    let runtime = create_agent_session_runtime(
        factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle: RuntimeLifecycle::default(),
            cwd: fixture.cwd.clone(),
            agent_dir: fixture.agent_dir.clone(),
            session_manager: SessionManager::in_memory(Some(&fixture.cwd), None, None)
                .expect("manager"),
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("native runtime");

    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mode_task = tokio::spawn(async move { run_rpc_mode(runtime, rx).await });

    let pids = cleanup.recorded_pids();
    assert_eq!(pids.len(), 1, "initial native child spawned: {pids:?}");

    for (idx, req_id) in ["native-new-1", "native-new-2"].into_iter().enumerate() {
        send_new_session_and_wait(&tx, &captured, req_id).await;

        let pids = cleanup.recorded_pids();
        assert_eq!(
            pids.len(),
            idx + 2,
            "replacement {req_id} must spawn a fresh native child: {pids:?}"
        );
        let retired_pid = nix::unistd::Pid::from_raw(pids[idx]);
        let retire_deadline = Instant::now() + Duration::from_secs(3);
        let exited = loop {
            if matches!(
                nix::sys::signal::kill(retired_pid, None),
                Err(nix::errno::Errno::ESRCH)
            ) {
                break true;
            }
            if Instant::now() >= retire_deadline {
                break false;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert!(
            exited,
            "retired native child pid {} must exit after {req_id} while RPC stays live",
            pids[idx]
        );
    }

    drop(tx);
    let exit_code = tokio::time::timeout(Duration::from_secs(3), mode_task)
        .await
        .expect("rpc exits cleanly")
        .expect("rpc task");
    assert_eq!(exit_code, 0);
}

#[cfg(unix)]
#[tokio::test]
async fn rpc_abort_bash_cancels_running_bash_command_before_natural_exit() {
    let fixture = Fixture::new();
    let runtime = build_runtime(&fixture, false, Arc::new(Vec::new)).await;
    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mode_task = tokio::spawn(async move { run_rpc_mode(runtime, rx).await });

    tx.send(serialize_json_line(&json!({
        "id": "b-long",
        "type": "bash",
        "command": "echo started; sleep 5"
    })))
    .expect("send bash");

    let start_deadline = Instant::now() + Duration::from_secs(4);
    loop {
        if captured.parsed().iter().any(|line| {
            line["type"] == "bash_execution_update"
                && line["id"] == "b-long"
                && line["delta"]
                    .as_str()
                    .is_some_and(|delta| delta.contains("started"))
        }) {
            break;
        }
        assert!(
            Instant::now() < start_deadline,
            "timed out waiting for bash_execution_update; saw {:?}",
            captured.parsed()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let sent_abort = Instant::now();
    tx.send(serialize_json_line(&json!({
        "id": "ab-1",
        "type": "abort_bash"
    })))
    .expect("send abort_bash");

    let cancel_deadline = Instant::now() + Duration::from_secs(2);
    let lines = loop {
        let lines = captured.parsed();
        let has_abort = lines
            .iter()
            .any(|l| l["type"] == "response" && l["id"] == "ab-1");
        let has_bash = lines
            .iter()
            .any(|l| l["type"] == "response" && l["id"] == "b-long");
        if has_abort && has_bash {
            break lines;
        }
        assert!(
            Instant::now() < cancel_deadline,
            "abort_bash did not cancel running bash within 2s; saw {lines:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert!(sent_abort.elapsed() < Duration::from_secs(2));

    let abort_resp = lines
        .iter()
        .find(|l| l["type"] == "response" && l["id"] == "ab-1")
        .expect("abort_bash response");
    assert_eq!(abort_resp["success"], true);

    let bash_resp = lines
        .iter()
        .find(|l| l["type"] == "response" && l["id"] == "b-long")
        .expect("bash response");
    assert_eq!(bash_resp["success"], true);
    assert_eq!(bash_resp["data"]["cancelled"], true);

    drop(tx);
    let exit_code = tokio::time::timeout(Duration::from_secs(3), mode_task)
        .await
        .expect("rpc exits cleanly")
        .expect("rpc task");
    assert_eq!(exit_code, 0);
}

#[tokio::test]
async fn rpc_abort_bash_during_pending_ui_replacement_does_not_block_ui_response() {
    let fixture = Fixture::new();
    let prompt_calls = Arc::new(AtomicUsize::new(0));
    let runtime = build_runtime(
        &fixture,
        false,
        rpc_confirm_before_switch_extension(Arc::clone(&prompt_calls)),
    )
    .await;

    take_over_stdout();
    let captured = CapturedStdout::new();
    let (tx, rx) = mpsc::unbounded_channel();
    let mode_task = tokio::spawn(async move { run_rpc_mode(runtime, rx).await });

    tx.send(serialize_json_line(&json!({
        "id": "new-ui",
        "type": "new_session"
    })))
    .expect("send new_session");

    let ui_request_id = wait_for_confirm_request_id(&captured, "Confirm switch").await;

    tx.send(serialize_json_line(&json!({
        "id": "ab-mid",
        "type": "abort_bash"
    })))
    .expect("send abort_bash while UI awaits");
    tx.send(serialize_json_line(&json!({
        "type": "extension_ui_response",
        "id": ui_request_id,
        "confirmed": true
    })))
    .expect("send extension_ui_response");

    let deadline = Instant::now() + Duration::from_secs(3);
    let lines = loop {
        let lines = captured.parsed();
        if lines.iter().any(|l| l["id"] == "new-ui") && lines.iter().any(|l| l["id"] == "ab-mid") {
            break lines;
        }
        assert!(
            Instant::now() < deadline,
            "abort_bash must not block demux on current_session while UI awaits; saw {lines:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };

    let new_resp = lines
        .iter()
        .find(|l| l["id"] == "new-ui")
        .expect("new_session response");
    assert_eq!(new_resp["success"], true);
    assert_eq!(new_resp["data"]["cancelled"], false);

    let abort_resp = lines
        .iter()
        .find(|l| l["id"] == "ab-mid")
        .expect("abort_bash response");
    assert_eq!(abort_resp["success"], true);

    drop(tx);
    let exit_code = tokio::time::timeout(Duration::from_secs(3), mode_task)
        .await
        .expect("rpc exits cleanly")
        .expect("rpc task");
    assert_eq!(exit_code, 0);
}
