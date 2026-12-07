#![expect(
    unreachable_pub,
    reason = "shared acceptance helpers are compiled as a private integration-test module"
)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

use pi_coding_agent::core::agent_session::{AgentSession, AgentSessionEvent};
use pi_coding_agent::core::agent_session_runtime::AgentSessionRuntime;
use pi_coding_agent::core::output_guard::{RawStdoutWriter, set_raw_writer_for_test};
use pi_coding_agent::core::runtime_terminal::RuntimeLifecycle;
use pi_coding_agent::extensions::api::InlineExtension;
use pi_coding_agent::extensions::host::spawn::NativeExtensionBackend;
use pi_coding_agent::extensions::host::v2::{
    CallbackOutcome, DeclarationKind, Frame, LifecycleAction, NativeHostClient, RegistrationId,
    RemoteError,
};
use pi_coding_agent::modes::print_mode::PrintModeOptions;
use pi_coding_agent::session_manager::{SessionManager, transfer::ManagerTransfer};
use pi_coding_agent::settings_manager::InMemorySettingsStorage;
use serde_json::{Value, json};

use super::common::sdk_fixture::native_peer::{
    NativeRuntimeConfig, assert_cleanup_report, assert_spawned_pids_reaped, create_native_runtime,
    read_records, seal_peer_package, write_peer_script,
};
use super::common::sdk_fixture::{Fixture, assistant_message, user_message};

pub type Session = AgentSession<InMemorySettingsStorage>;
pub type Sessions = Arc<Mutex<Vec<Arc<Session>>>>;

#[derive(Default)]
pub struct GatedRun {
    stream: Arc<Mutex<Option<pi_ai::utils::event_stream::AssistantMessageEventStream>>>,
    started: Arc<tokio::sync::Notify>,
}

impl GatedRun {
    pub(super) fn install(&self, session: &Session) {
        let pending = self.stream.clone();
        let started = self.started.clone();
        session
            .agent()
            .set_stream_function(Some(Arc::new(move |_, _, _| {
                let stream = pi_ai::utils::event_stream::assistant_message_event_stream();
                stream.push(pi_ai::types::AssistantMessageEvent::Start {
                    partial: super::common::sdk_fixture::done_message(),
                });
                *pending.lock().expect("gated stream") = Some(stream.clone());
                started.notify_one();
                stream
            })));
    }

    pub(super) async fn wait(&self) {
        tokio::time::timeout(Duration::from_secs(30), self.started.notified())
            .await
            .expect("provider run-start barrier");
    }

    pub(super) fn release(&self) {
        let stream = self.stream.lock().expect("gated stream").take();
        if let Some(stream) = stream {
            stream.push(pi_ai::types::AssistantMessageEvent::Done {
                reason: pi_ai::types::StopReason::Stop,
                message: super::common::sdk_fixture::done_message(),
            });
        }
    }
}

impl Drop for GatedRun {
    fn drop(&mut self) {
        self.release();
    }
}

pub struct Package {
    pub fixture: Fixture,
    pub root: PathBuf,
    pub state: PathBuf,
    pub entry: PathBuf,
    pub config: Value,
    pub loads: Arc<Mutex<Vec<Vec<String>>>>,
    pub starts: Arc<Mutex<Vec<Value>>>,
    pub stream_observations: Arc<Mutex<Vec<usize>>>,
}

impl Package {
    pub(super) fn new() -> Self {
        let fixture = Fixture::new();
        let root = Path::new(&fixture.cwd).join("installed");
        let state = Path::new(&fixture.cwd).join("control");
        std::fs::create_dir_all(&root).expect("package");
        std::fs::create_dir_all(&state).expect("control");
        let entry = write_peer_script(&root, include_str!("native_lifecycle_child.py"));
        let mut manager =
            SessionManager::in_memory(Some(&fixture.cwd), None, None).expect("seed manager");
        manager.append_session_info("C2 seeded").expect("seed name");
        manager
            .append_message(user_message("C2 user seed"))
            .expect("user seed");
        manager
            .append_message(assistant_message("C2 assistant seed"))
            .expect("assistant seed");
        let custom = manager
            .append_custom_entry("C2 null", Some(Value::Null))
            .expect("null custom entry");
        manager
            .append_label_change(&custom, Some("C2 label"))
            .expect("label");
        let config = json!({
            "state": state,
            "hello": Frame::Hello {
                protocol_version: 2,
                name: "c2-peer".to_owned(),
                version: "1".to_owned(),
            },
            "declarations": [
                Frame::Declaration { kind: DeclarationKind::Command, value: json!({"name":"native-c2"}) },
                Frame::Declaration { kind: DeclarationKind::Event, value: json!("session_before_switch") },
                Frame::Declaration { kind: DeclarationKind::Event, value: json!("session_start") },
                Frame::Declaration { kind: DeclarationKind::Event, value: json!("session_shutdown") },
            ],
            "actions": [LifecycleAction::NewSession {
                parent_session: None,
                setup: Some(RegistrationId::new(1).expect("registration")),
                with_session: None,
            }],
            "seed": ManagerTransfer::take(manager),
            "outcome": CallbackOutcome::Ok,
            "hold": false,
            "eof": false,
            "dialog": false,
        });
        let package = Self {
            fixture,
            root,
            state,
            entry,
            config,
            loads: Arc::default(),
            starts: Arc::default(),
            stream_observations: Arc::default(),
        };
        package.seal(2);
        package
    }

    pub(super) fn seal(&self, version: u64) {
        seal_peer_package(&self.root, "crate:c2-peer", version, &self.config);
    }

    pub(super) fn ordinary_error(&mut self) {
        self.config["outcome"] = serde_json::to_value(CallbackOutcome::Error(RemoteError {
            code: "fixture_callback".to_owned(),
            message: "C2 ordinary callback error".to_owned(),
            stack: None,
        }))
        .expect("outcome");
        self.seal(2);
    }

    pub(super) fn records(&self) -> Vec<Value> {
        read_records(&self.state)
    }

    pub(super) async fn wait(&self, kind: &str) -> Vec<Value> {
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let records = self.records();
                if records.iter().any(|record| record["kind"] == kind) {
                    return records;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("peer barrier")
    }

    pub(super) fn assert_reaped(&self, lifecycle: &RuntimeLifecycle, count: usize) {
        assert_cleanup_report(lifecycle, count);
        assert_spawned_pids_reaped(&self.records(), count);
    }

    pub(super) fn assert_peer_completed(&self, count: usize) {
        let records = self.records();
        let exits = records
            .iter()
            .filter(|record| record["kind"] == "exit")
            .count();
        assert_eq!(
            exits, count,
            "peer must reach its terminal branch without a fixture assertion: {records:?}"
        );
    }

    pub(super) fn returned_manager(&self) -> SessionManager {
        let records = self.records();
        let returned = records
            .iter()
            .find(|record| record["kind"] == "returning")
            .expect("returned state");
        serde_json::from_value::<ManagerTransfer>(returned["manager"].clone())
            .expect("exact transfer schema")
            .restore()
    }
}

fn start_observer(
    starts: Arc<Mutex<Vec<Value>>>,
    sessions: Weak<Mutex<Vec<Arc<Session>>>>,
) -> InlineExtension {
    InlineExtension {
        name: Some("c2-start-observer".to_owned()),
        hidden: false,
        factory: Arc::new(move |api| {
            let starts = starts.clone();
            let sessions = sessions.clone();
            Box::pin(async move {
                api.on(
                    "session_start",
                    Arc::new(move |_, context| {
                        let starts = starts.clone();
                        let sessions = sessions.clone();
                        Box::pin(async move {
                            let manager = context.session_manager().expect("start context");
                            let sessions = sessions.upgrade().expect("live session observations");
                            let session = sessions
                                .lock()
                                .expect("sessions")
                                .last()
                                .expect("installed")
                                .clone();
                            starts.lock().expect("starts").push(json!({
                                "id": manager.session_id(),
                                "name": manager.get_session_name(),
                                "messages": session.agent().state().messages,
                            }));
                            pi_coding_agent::extensions::results::HandlerResult::None
                        })
                    }),
                )?;
                Ok(())
            })
        }),
    }
}

fn observe_stream(session: &Arc<Session>, observations: Arc<Mutex<Vec<usize>>>) {
    let weak = Arc::downgrade(session);
    let _unsubscribe = session.subscribe(Arc::new(move |event| {
        if let AgentSessionEvent::MessageEnd { message, .. } = event
            && serde_json::to_value(message).expect("message")["role"] == "assistant"
        {
            let session = weak.upgrade().expect("live event sender");
            observations.lock().expect("stream observations").push(
                session
                    .session_stats()
                    .expect("listener manager access")
                    .assistant_messages,
            );
        }
    }));
}

pub async fn runtime(
    package: &Package,
    client: NativeHostClient,
    lifecycle: RuntimeLifecycle,
    sessions: Sessions,
) -> AgentSessionRuntime<InMemorySettingsStorage> {
    let starts = package.starts.clone();
    let observed_sessions = Arc::downgrade(&sessions);
    let loads = package.loads.clone();
    let stream_observations = package.stream_observations.clone();
    create_native_runtime(
        &package.fixture,
        lifecycle,
        NativeRuntimeConfig {
            extension_paths: vec![package.entry.to_string_lossy().into_owned()],
            native_backend: NativeExtensionBackend::InactiveV2(client),
            no_extensions: false,
            inline_extensions: Arc::new(move || {
                vec![start_observer(starts.clone(), observed_sessions.clone())]
            }),
            on_session: Arc::new(move |result| {
                observe_stream(&result.session, stream_observations.clone());
                loads.lock().expect("loads").push(
                    result
                        .extensions_result
                        .errors
                        .iter()
                        .map(|error| error.error.clone())
                        .collect(),
                );
                sessions
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(result.session.clone());
            }),
        },
    )
    .await
}

pub async fn print_mode(
    runtime: AgentSessionRuntime<InMemorySettingsStorage>,
    options: PrintModeOptions,
) -> i32 {
    tokio::time::timeout(
        Duration::from_secs(60),
        Box::pin(pi_coding_agent::modes::print_mode::run_print_mode(
            runtime, options,
        )),
    )
    .await
    .expect("print acceptance deadlock guard")
}

pub struct Capture {
    buffer: Arc<Mutex<String>>,
    previous: Option<RawStdoutWriter>,
}

impl Capture {
    pub(super) fn new() -> Self {
        let buffer = Arc::new(Mutex::new(String::new()));
        let sink = buffer.clone();
        let previous = set_raw_writer_for_test(Some(Arc::new(move |text| {
            sink.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push_str(text);
            Ok(())
        })));
        Self { buffer, previous }
    }

    pub(super) fn lines(&self) -> Vec<Value> {
        self.buffer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }

    pub(super) async fn response(&self, id: &str) -> Value {
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                if let Some(value) = self.lines().into_iter().find(|value| value["id"] == id) {
                    return value;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("RPC response barrier")
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        set_raw_writer_for_test(self.previous.take());
    }
}
