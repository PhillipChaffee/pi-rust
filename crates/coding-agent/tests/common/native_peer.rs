//! Shared packaging, reaping, and runtime setup helpers for native peer integration tests.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nix::errno::Errno;
use nix::sys::signal::kill;
use nix::sys::wait::{WaitPidFlag, waitpid};
use nix::unistd::Pid;
use pi_coding_agent::core::agent_session_runtime::{
    AgentSessionRuntime, CreateAgentSessionRuntimeFactory, CreateAgentSessionRuntimeOptions,
    CreateAgentSessionRuntimeResult, create_agent_session_runtime,
};
use pi_coding_agent::core::agent_session_services::{
    CreateAgentSessionFromServicesOptions, CreateAgentSessionServicesOptions,
    create_agent_session_from_services, create_agent_session_services,
};
use pi_coding_agent::core::runtime_terminal::RuntimeLifecycle;
use pi_coding_agent::core::sdk::{CreateAgentSessionError, CreateAgentSessionResult};
use pi_coding_agent::extensions::api::InlineExtension;
use pi_coding_agent::extensions::host::spawn::NativeExtensionBackend;
use pi_coding_agent::package_manager::{INSTALL_RECEIPT_FILE, InstallReceipt};
use pi_coding_agent::resource_loader::DefaultResourceLoaderOptions;
use pi_coding_agent::session_manager::SessionManager;
use pi_coding_agent::settings_manager::InMemorySettingsStorage;
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use super::{Fixture, faux_model, registry_with_faux};

/// Factory returning the inline extensions registered for each created session.
pub type InlineExtensionsFactory = Arc<dyn Fn() -> Vec<InlineExtension> + Send + Sync>;

/// Hook invoked after each session is constructed from services.
pub type SessionHook =
    Arc<dyn Fn(&CreateAgentSessionResult<InMemorySettingsStorage>) + Send + Sync>;

/// Parameters controlling how a native-extension test runtime constructs sessions.
pub struct NativeRuntimeConfig {
    /// Additional native extension entry paths passed to the resource loader.
    pub extension_paths: Vec<String>,
    /// Native extension backend (v1 default or inactive v2 client).
    pub native_backend: NativeExtensionBackend,
    /// Whether automatic extension discovery is disabled.
    pub no_extensions: bool,
    /// Inline extensions attached to every created session.
    pub inline_extensions: InlineExtensionsFactory,
    /// Observation callback run after each session is created.
    pub on_session: SessionHook,
}

/// Write an executable Python peer script prefixed with the shared CBOR framing library.
///
/// # Panics
/// Panics if writing or marking the fixture script executable fails.
#[must_use]
pub fn write_peer_script(root: &Path, body: &str) -> PathBuf {
    let entry = root.join("peer");
    let script = format!("{}\n{body}", include_str!("native_peer_cbor.py"));
    std::fs::write(&entry, script).expect("peer");
    std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    entry
}

/// Write `config.json` and a matching SHA-256 install receipt for `["peer", "config.json"]`.
///
/// # Panics
/// Panics if encoding or writing the fixture config or receipt fails.
pub fn seal_peer_package(root: &Path, source: &str, protocol_version: u64, config: &Value) {
    std::fs::write(
        root.join("config.json"),
        serde_json::to_vec(config).expect("config"),
    )
    .expect("write config");
    let files = ["peer", "config.json"]
        .into_iter()
        .map(|name| {
            let bytes = std::fs::read(root.join(name)).expect("artifact");
            (name.to_owned(), format!("{:x}", Sha256::digest(bytes)))
        })
        .collect::<BTreeMap<_, _>>();
    let receipt = InstallReceipt {
        channel: "crate".to_owned(),
        source: source.to_owned(),
        resolved_version: Some("1".to_owned()),
        resolved_ref: None,
        protocol_version: Some(protocol_version),
        files,
    };
    std::fs::write(
        root.join(INSTALL_RECEIPT_FILE),
        serde_json::to_vec(&receipt.to_value()).expect("receipt"),
    )
    .expect("write receipt");
}

/// Read all valid JSON lines written to `events.jsonl` in the peer control directory.
#[must_use]
pub fn read_records(state: &Path) -> Vec<Value> {
    std::fs::read_to_string(state.join("events.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// Assert the lifecycle recorded exact reaping with zero failures or incomplete waits.
///
/// # Panics
/// Panics if no cleanup report exists or any count mismatches.
pub fn assert_cleanup_report(lifecycle: &RuntimeLifecycle, expected: usize) {
    let report = lifecycle.cleanup_report().expect("actual cleanup report");
    assert_eq!(report.reaped, expected, "{report:?}");
    assert_eq!(report.reap_failed, 0, "{report:?}");
    assert_eq!(report.reaping_incomplete, 0, "{report:?}");
}

/// Assert every spawned peer PID in `records` no longer exists (`ESRCH`) and is reaped (`ECHILD`).
///
/// # Panics
/// Panics if the spawned PID count differs or any child process remains alive or unreaped.
pub fn assert_spawned_pids_reaped(records: &[Value], expected: usize) {
    let pids: Vec<_> = records
        .iter()
        .filter(|record| record["kind"] == "spawn")
        .map(|record| i32::try_from(record["pid"].as_i64().expect("pid")).expect("pid range"))
        .collect();
    assert_eq!(pids.len(), expected, "{records:?}");
    for pid in pids {
        let raw = Pid::from_raw(pid);
        assert_eq!(
            kill(raw, None),
            Err(Errno::ESRCH),
            "child {pid} still exists after supervisor wait"
        );
        assert_eq!(
            waitpid(raw, Some(WaitPidFlag::WNOHANG)),
            Err(Errno::ECHILD),
            "supervisor did not consume child {pid} wait status"
        );
    }
}

/// Create an in-memory [`AgentSessionRuntime`] wired to the faux model registry and native peers.
///
/// # Panics
/// Panics if constructing the test runtime fails.
pub async fn create_native_runtime(
    fixture: &Fixture,
    lifecycle: RuntimeLifecycle,
    config: NativeRuntimeConfig,
) -> AgentSessionRuntime<InMemorySettingsStorage> {
    let registry = registry_with_faux().await;
    let model_runtime = registry.runtime().clone();
    let factory: CreateAgentSessionRuntimeFactory<InMemorySettingsStorage> =
        Arc::new(move |options| {
            let model_runtime = model_runtime.clone();
            let extension_paths = config.extension_paths.clone();
            let native_backend = config.native_backend.clone();
            let no_extensions = config.no_extensions;
            let inline_extensions = Arc::clone(&config.inline_extensions);
            let on_session = Arc::clone(&config.on_session);
            Box::pin(async move {
                let services = create_agent_session_services::<InMemorySettingsStorage>(
                    CreateAgentSessionServicesOptions {
                        lifecycle: options.lifecycle,
                        cwd: options.cwd.clone(),
                        agent_dir: Some(options.agent_dir.clone()),
                        model_runtime: Some(model_runtime),
                        resource_loader_options: Some(DefaultResourceLoaderOptions {
                            cwd: options.cwd,
                            agent_dir: options.agent_dir,
                            additional_extension_paths: extension_paths,
                            native_extension_backend: native_backend,
                            extension_factories: inline_extensions(),
                            no_extensions,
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
                on_session(&result);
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
