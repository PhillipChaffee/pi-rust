#![expect(
    unreachable_pub,
    reason = "shared acceptance helpers are compiled as a private integration-test module"
)]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

use pi_coding_agent::core::agent_session::{AgentSession, AgentSessionEvent};
use pi_coding_agent::core::agent_session_runtime::{
    AgentSessionRuntime, CreateAgentSessionRuntimeFactory, CreateAgentSessionRuntimeOptions,
    CreateAgentSessionRuntimeResult, create_agent_session_runtime,
};
use pi_coding_agent::core::agent_session_services::{
    CreateAgentSessionFromServicesOptions, CreateAgentSessionServicesOptions,
    create_agent_session_from_services, create_agent_session_services,
};
use pi_coding_agent::core::output_guard::{RawStdoutWriter, set_raw_writer_for_test};
use pi_coding_agent::core::runtime_terminal::RuntimeLifecycle;
use pi_coding_agent::core::sdk::CreateAgentSessionError;
use pi_coding_agent::extensions::api::InlineExtension;
use pi_coding_agent::extensions::host::spawn::NativeExtensionBackend;
use pi_coding_agent::extensions::host::v2::{
    CallbackOutcome, DeclarationKind, Frame, LifecycleAction, NativeHostClient, RegistrationId,
    RemoteError,
};
use pi_coding_agent::modes::print_mode::PrintModeOptions;
use pi_coding_agent::package_manager::{INSTALL_RECEIPT_FILE, InstallReceipt};
use pi_coding_agent::resource_loader::DefaultResourceLoaderOptions;
use pi_coding_agent::session_manager::{SessionManager, transfer::ManagerTransfer};
use pi_coding_agent::settings_manager::InMemorySettingsStorage;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::common::sdk_fixture::{
    Fixture, assistant_message, faux_model, registry_with_faux, user_message,
};

pub type Session = AgentSession<InMemorySettingsStorage>;
pub type Sessions = Arc<Mutex<Vec<Arc<Session>>>>;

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
        let entry = root.join("peer");
        std::fs::write(&entry, include_str!("native_lifecycle_child.py")).expect("peer");
        std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(0o755)).expect("chmod");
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
        std::fs::write(
            self.root.join("config.json"),
            serde_json::to_vec(&self.config).expect("config"),
        )
        .expect("write config");
        let files = ["peer", "config.json"]
            .into_iter()
            .map(|name| {
                let bytes = std::fs::read(self.root.join(name)).expect("artifact");
                (name.to_owned(), format!("{:x}", Sha256::digest(bytes)))
            })
            .collect::<BTreeMap<_, _>>();
        let receipt = InstallReceipt {
            channel: "crate".to_owned(),
            source: "crate:c2-peer".to_owned(),
            resolved_version: Some("1".to_owned()),
            resolved_ref: None,
            protocol_version: Some(version),
            files,
        };
        std::fs::write(
            self.root.join(INSTALL_RECEIPT_FILE),
            serde_json::to_vec(&receipt.to_value()).expect("receipt"),
        )
        .expect("write receipt");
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
        let text = std::fs::read_to_string(self.state.join("events.jsonl")).unwrap_or_default();
        text.lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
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
        let report = lifecycle.cleanup_report().expect("retained cleanup report");
        assert_eq!(report.reaped, count, "{report:?}");
        assert_eq!(report.reap_failed, 0, "{report:?}");
        assert_eq!(report.reaping_incomplete, 0, "{report:?}");
        let records = self.records();
        let pids: Vec<_> = records
            .iter()
            .filter(|record| record["kind"] == "spawn")
            .map(|record| i32::try_from(record["pid"].as_i64().expect("pid")).expect("pid range"))
            .collect();
        assert_eq!(pids.len(), count, "{records:?}");
        for pid in pids {
            assert!(
                matches!(
                    nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None),
                    Err(nix::errno::Errno::ESRCH)
                ),
                "child {pid} still exists after supervisor wait"
            );
            assert!(
                matches!(
                    nix::sys::wait::waitpid(
                        nix::unistd::Pid::from_raw(pid),
                        Some(nix::sys::wait::WaitPidFlag::WNOHANG)
                    ),
                    Err(nix::errno::Errno::ECHILD)
                ),
                "supervisor did not consume child {pid} wait status"
            );
        }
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
    let registry = registry_with_faux().await;
    let model_runtime = registry.runtime().clone();
    let path = package.entry.to_string_lossy().into_owned();
    let loads = package.loads.clone();
    let starts = package.starts.clone();
    let stream_observations = package.stream_observations.clone();
    let factory: CreateAgentSessionRuntimeFactory<InMemorySettingsStorage> =
        Arc::new(move |options| {
            let model_runtime = model_runtime.clone();
            let path = path.clone();
            let client = client.clone();
            let observed_sessions = Arc::downgrade(&sessions);
            let sessions = sessions.clone();
            let loads = loads.clone();
            let starts = starts.clone();
            let stream_observations = stream_observations.clone();
            Box::pin(async move {
                let services = create_agent_session_services::<InMemorySettingsStorage>(
                    CreateAgentSessionServicesOptions {
                        lifecycle: options.lifecycle.clone(),
                        cwd: options.cwd.clone(),
                        agent_dir: Some(options.agent_dir.clone()),
                        model_runtime: Some(model_runtime),
                        resource_loader_options: Some(DefaultResourceLoaderOptions {
                            cwd: options.cwd,
                            agent_dir: options.agent_dir,
                            additional_extension_paths: vec![path],
                            native_extension_backend: NativeExtensionBackend::InactiveV2(client),
                            extension_factories: vec![start_observer(starts, observed_sessions)],
                            no_skills: true,
                            no_prompt_templates: true,
                            no_themes: true,
                            no_context_files: true,
                            ..DefaultResourceLoaderOptions::default()
                        }),
                        ..CreateAgentSessionServicesOptions::default()
                    },
                )
                .await
                .map_err(CreateAgentSessionError::ModelRuntime)?;
                let diagnostics = services.diagnostics.clone();
                let result =
                    create_agent_session_from_services(CreateAgentSessionFromServicesOptions {
                        services: services.clone(),
                        session_manager: options.session_manager,
                        session_start_event: options.session_start_event,
                        model: Some(faux_model()),
                        thinking_level: None,
                        scoped_models: None,
                        tools: Some(Vec::new()),
                        exclude_tools: None,
                        no_tools: None,
                        custom_tools: None,
                    })
                    .await?;
                observe_stream(&result.session, stream_observations);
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
                Ok(CreateAgentSessionRuntimeResult {
                    session: result.session,
                    extensions_result: result.extensions_result,
                    model_fallback_message: result.model_fallback_message,
                    services,
                    diagnostics,
                })
            })
        });
    create_agent_session_runtime(
        factory,
        CreateAgentSessionRuntimeOptions {
            lifecycle,
            cwd: package.fixture.cwd.clone(),
            agent_dir: package.fixture.agent_dir.clone(),
            session_manager: SessionManager::in_memory(Some(&package.fixture.cwd), None, None)
                .expect("manager"),
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .expect("runtime")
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
