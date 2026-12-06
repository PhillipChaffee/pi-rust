//! CLI entry coordinator, upstream's `src/main.ts` and `src/cli/setup.ts` at
//! pin `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.
//!
//! Assembles the landed CLI, auth, package/config, trust, session, resource,
//! HTTP dispatcher, theme, and mode modules in pinned upstream dispatch order.
//!
//! Recorded restatements:
//! - Node's `process.title`, `process.emitWarning`, and ambient
//!   `PI_CODING_AGENT`/`AI_AGENT` environment stamping (`cli/setup.ts`) have no
//!   safe Rust library counterpart (edition 2024 makes `std::env::set_var`
//!   unsafe and this workspace forbids `unsafe`). The `--offline` overlay
//!   propagates explicitly through [`EnvLookupProvider`], model runtime
//!   options, resource loader options, and interactive mode options instead of
//!   mutating process environment variables.
//! - Windows self-update quarantine cleanup and Windows-only `update` exit
//!   workarounds are omitted because Windows is out of scope for this port.
//! - [`run_cli`] returns an exit code rather than calling `std::process::exit`,
//!   letting RAII guards restore stdout routing and stop theme watchers cleanly.

mod auth;
mod runtime_factory;
mod session;

use std::collections::{HashMap, HashSet};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pi_ai::http::default_http_client;
use pi_ai::models::ModelsRefreshOptions;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::auth_guidance::format_no_models_available_message;
use crate::cli::args::{
    Args, DiagnosticKind, ListModels, Mode, normalize_session_name, parse_args, print_help,
};
use crate::cli::file_processor::{ProcessFileOptions, process_file_arguments};
use crate::cli::initial_message::{
    InitialMessageInput, InitialMessageResult, build_initial_message,
};
use crate::cli::list_models::list_models_into;
use crate::cli::startup_ui::{should_run_first_time_setup_with, show_first_time_setup};
use crate::config::{
    APP_NAME, ENV_SESSION_DIR, EnvLookup, VERSION, default_env_lookup, get_agent_dir_with,
    home_dir, process_cwd,
};
use crate::core::agent_session_runtime::{
    CreateAgentSessionRuntimeOptions, create_agent_session_runtime,
};
use crate::core::agent_session_services::{
    AgentSessionRuntimeDiagnostic, AgentSessionRuntimeDiagnosticKind,
};
use crate::core::keybindings::migrate_keybindings_config_value;
use crate::core::output_guard::{RoutedStdout, StdoutTakeoverGuard};
use crate::core::timings::{print_timings, reset_timings, time};
use crate::export_html::{ExportOptions, export_from_file};
use crate::extensions::api::InlineExtension;
use crate::extensions::built_in::extension_factories as merge_extension_factories;
use crate::extensions::runtime::ExtensionFlag;
use crate::http_dispatcher::{apply_http_proxy_settings, configure_http_dispatcher};
use crate::migrations::{EXTENSIONS_DOC_URL, MIGRATION_GUIDE_URL, run_migrations_with};
use crate::modes::interactive::interactive_mode::{InteractiveMode, InteractiveModeOptions};
use crate::modes::interactive::theme::theme::{
    Theme, ThemeSystemSource, init_theme, load_theme_from_path, set_registered_themes,
    stop_theme_watcher,
};
use crate::modes::print_mode::{PrintModeKind, PrintModeOptions, run_print_mode};
use crate::modes::rpc::jsonl::spawn_stdin_jsonl_reader;
use crate::modes::rpc::rpc_mode::run_rpc_mode;
use crate::package_manager_cli::{
    ConfigCommandOptions, EnvLookupProvider, PackageCommandRuntime, cleanup_managed_install_with,
    handle_config_command, handle_package_command,
};
use crate::project_trust::AppMode;
use crate::resource_loader::ResourceLoaderHandle;
use crate::session_cwd::{MissingSessionCwdError, get_missing_session_cwd_issue};
use crate::session_manager::SessionManager;
use crate::settings_diagnostics::{SettingsDiagnostic, collect_settings_diagnostics};
use crate::settings_manager::{
    FileSettingsStorage, Settings, SettingsManager, SettingsManagerCreateOptions, SettingsStorage,
};
use crate::trust_manager::{ProjectTrustStore, has_trust_requiring_project_resources};
use crate::utils::paths::{
    PathInputOptions, expand_tilde, is_local_path, normalize_path, resolve_path,
};

use self::auth::run_auth_command;
use self::runtime_factory::{RuntimeFactoryConfig, build_runtime_factory};
use self::session::{
    SessionSelection, create_session_manager, prompt_for_missing_session_cwd, validate_fork_flags,
    validate_session_id_flags,
};

const TIMING_NAMESPACE: &str = "main";
pub(super) const DEFAULT_OPERATION_TIMEOUT_MS: u64 = 15_000;

/// Options passed into [`run_cli`], upstream's `MainOptions`.
#[derive(Default)]
pub struct EntryOptions {
    /// Inline extension factories appended after built-in extensions.
    pub extension_factories: Vec<InlineExtension>,
}

impl std::fmt::Debug for EntryOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EntryOptions")
            .field("extension_factories", &self.extension_factories.len())
            .finish()
    }
}

struct ThemeWatcherGuard;

impl Drop for ThemeWatcherGuard {
    fn drop(&mut self) {
        stop_theme_watcher();
    }
}

pub(super) fn write_stderr_line(message: &str) {
    let mut stderr = std::io::stderr().lock();
    let _ = writeln!(stderr, "{message}");
}

pub(super) fn write_stdout_line(message: &str) {
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "{message}");
}

pub(super) fn write_routed_line(message: &str) {
    let mut out = RoutedStdout;
    let _ = writeln!(out, "{message}");
}

fn is_truthy_env_flag(value: Option<&str>) -> bool {
    let Some(value) = value else {
        return false;
    };
    value == "1" || value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("yes")
}

pub(super) fn timeout_token(millis: u64) -> CancellationToken {
    let token = CancellationToken::new();
    let cancel = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(millis)).await;
        cancel.cancel();
    });
    token
}

fn build_env_provider(offline_mode: bool) -> EnvLookupProvider {
    Arc::new(move || -> EnvLookup {
        if offline_mode {
            Box::new(|key| {
                if key == "PI_OFFLINE" || key == "PI_SKIP_VERSION_CHECK" {
                    Some("1".to_owned())
                } else {
                    std::env::var(key).ok()
                }
            })
        } else {
            default_env_lookup()
        }
    })
}

fn resolve_app_mode(parsed: &Args, stdin_is_tty: bool, stdout_is_tty: bool) -> AppMode {
    if parsed.mode == Some(Mode::Rpc) {
        return AppMode::Rpc;
    }
    if parsed.mode == Some(Mode::Json) {
        return AppMode::Json;
    }
    if parsed.print || !stdin_is_tty || !stdout_is_tty {
        return AppMode::Print;
    }
    AppMode::Interactive
}

const fn to_print_output_mode(app_mode: AppMode) -> PrintModeKind {
    if matches!(app_mode, AppMode::Json) {
        PrintModeKind::Json
    } else {
        PrintModeKind::Text
    }
}

const fn is_plain_runtime_metadata_command(parsed: &Args) -> bool {
    !parsed.print && parsed.mode.is_none() && (parsed.help || parsed.list_models.is_some())
}

fn report_diagnostics(diagnostics: &[AgentSessionRuntimeDiagnostic]) {
    for diagnostic in diagnostics {
        let prefix = match diagnostic.kind {
            AgentSessionRuntimeDiagnosticKind::Error => "Error: ",
            AgentSessionRuntimeDiagnosticKind::Warning => "Warning: ",
            AgentSessionRuntimeDiagnosticKind::Info => "",
        };
        write_stderr_line(&format!("{prefix}{}", diagnostic.message));
    }
}

pub(super) fn map_settings_diagnostics(
    diagnostics: Vec<SettingsDiagnostic>,
) -> Vec<AgentSessionRuntimeDiagnostic> {
    diagnostics
        .into_iter()
        .map(|diagnostic| AgentSessionRuntimeDiagnostic {
            kind: match diagnostic.diagnostic_type.as_str() {
                "error" => AgentSessionRuntimeDiagnosticKind::Error,
                "info" => AgentSessionRuntimeDiagnosticKind::Info,
                _ => AgentSessionRuntimeDiagnosticKind::Warning,
            },
            message: diagnostic.message,
        })
        .collect()
}

fn deduplicate_runtime_diagnostics(
    diagnostics: Vec<AgentSessionRuntimeDiagnostic>,
) -> Vec<AgentSessionRuntimeDiagnostic> {
    let mut seen: HashSet<(u8, String)> = HashSet::new();
    diagnostics
        .into_iter()
        .filter(|diagnostic| {
            let tag = match diagnostic.kind {
                AgentSessionRuntimeDiagnosticKind::Info => 0,
                AgentSessionRuntimeDiagnosticKind::Warning => 1,
                AgentSessionRuntimeDiagnosticKind::Error => 2,
            };
            seen.insert((tag, diagnostic.message.clone()))
        })
        .collect()
}

fn resolve_cli_paths(cwd: &str, paths: Option<&[String]>) -> Vec<String> {
    let home = home_dir();
    paths
        .unwrap_or_default()
        .iter()
        .map(|value| {
            if is_local_path(value) {
                resolve_path(value, cwd, &home)
            } else {
                value.clone()
            }
        })
        .collect()
}

fn load_registered_themes<S: SettingsStorage + 'static>(
    resource_loader: &ResourceLoaderHandle<S>,
) -> Vec<Arc<Theme>> {
    let handles = crate::core::agent_session::lock(resource_loader)
        .as_ref()
        .map(|loader| loader.get_themes().themes)
        .unwrap_or_default();
    handles
        .into_iter()
        .filter_map(|handle| handle.source_path)
        .filter_map(|path| load_theme_from_path(Path::new(&path), None).ok())
        .map(Arc::new)
        .collect()
}

fn collect_extension_flags<S: SettingsStorage + 'static>(
    resource_loader: &ResourceLoaderHandle<S>,
) -> Vec<ExtensionFlag> {
    let extensions = crate::core::agent_session::lock(resource_loader)
        .as_ref()
        .map(|loader| loader.get_extensions().extensions)
        .unwrap_or_default();
    let mut flags = Vec::new();
    for entry in extensions {
        if let Some(record) = entry.record {
            flags.extend(record.flags());
        }
    }
    flags
}

async fn read_piped_stdin() -> Option<String> {
    if std::io::stdin().is_terminal() {
        return None;
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        use std::io::Read as _;
        let mut data = String::new();
        let _ = std::io::stdin().read_to_string(&mut data);
        let trimmed = data.trim();
        let result = (!trimmed.is_empty()).then(|| trimmed.to_owned());
        let _ = tx.send(result);
    });
    rx.await.ok().flatten()
}

async fn show_deprecation_warnings(warnings: &[String]) {
    if warnings.is_empty() {
        return;
    }
    for warning in warnings {
        write_routed_line(&format!("Warning: {warning}"));
    }
    write_routed_line("\nMove your extensions to the extensions/ directory.");
    write_routed_line(&format!("Migration guide: {MIGRATION_GUIDE_URL}"));
    write_routed_line(&format!("Documentation: {EXTENSIONS_DOC_URL}"));
    write_routed_line("\nPress any key to continue...");
    if std::io::stdin().is_terminal() {
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            use std::io::Read as _;
            let mut buf = [0_u8; 1];
            let _ = std::io::stdin().read(&mut buf);
            let _ = tx.send(());
        });
        let _ = rx.await;
    }
    write_routed_line("");
}

async fn prepare_initial_message(
    parsed: &mut Args,
    cwd: &str,
    auto_resize_images: bool,
    stdin_content: Option<&str>,
) -> Result<InitialMessageResult, String> {
    if parsed.file_args.is_empty() {
        return Ok(build_initial_message(InitialMessageInput {
            parsed,
            file_text: None,
            file_images: None,
            stdin_content,
        }));
    }
    let processed = process_file_arguments(
        &parsed.file_args,
        cwd,
        Some(&ProcessFileOptions {
            auto_resize_images: Some(auto_resize_images),
        }),
    )
    .await
    .map_err(|error| error.to_string())?;
    Ok(build_initial_message(InitialMessageInput {
        parsed,
        file_text: Some(&processed.text),
        file_images: Some(processed.images),
        stdin_content,
    }))
}

fn settings_http_proxy(settings: &Settings) -> Option<&str> {
    settings.get("httpProxy").and_then(Value::as_str)
}

/// Process-startup setup before dispatching the CLI, upstream's `setupCli`.
///
/// Configures the process-default HTTP dispatcher's default idle timeout so
/// provider and management HTTP calls start with upstream's 5-minute budget.
pub fn setup_cli() {
    let _ = configure_http_dispatcher(None);
}

/// Run the full coding-agent CLI dispatch, upstream's `main(args, options)`.
///
/// Returns the process exit status without terminating the process directly so
/// RAII guards restore stdout routing and stop theme watchers cleanly.
#[expect(
    clippy::too_many_lines,
    reason = "the entry coordinator follows upstream main.ts stage by stage in one linear dispatch ladder so ordering invariants stay auditable"
)]
pub async fn run_cli(args: &[String], options: EntryOptions) -> i32 {
    setup_cli();
    reset_timings(TIMING_NAMESPACE);
    let _theme_guard = ThemeWatcherGuard;

    let extension_factories = merge_extension_factories(options.extension_factories);
    let offline_mode = args.iter().any(|arg| arg == "--offline")
        || is_truthy_env_flag(std::env::var("PI_OFFLINE").ok().as_deref());
    let effective_env = build_env_provider(offline_mode);

    if let Some(code) = run_auth_command(args, &effective_env).await {
        return code;
    }

    cleanup_managed_install_with(&(effective_env)());

    let cwd = process_cwd();
    let agent_dir = get_agent_dir_with(&(effective_env)());
    let agent_dir_str = agent_dir.display().to_string();
    let bootstrap_settings = SettingsManager::<FileSettingsStorage>::create(
        &cwd,
        &agent_dir_str,
        SettingsManagerCreateOptions {
            project_trusted: Some(false),
        },
    );
    let bootstrap_global = bootstrap_settings.get_global_settings();
    if let Err(error) = apply_http_proxy_settings(settings_http_proxy(&bootstrap_global)) {
        write_stderr_line(&format!("Error: {error}"));
        return 1;
    }
    if let Err(error) = configure_http_dispatcher(None) {
        write_stderr_line(&format!("Error: {error}"));
        return 1;
    }

    let http_client = default_http_client();
    if let Some(code) = try_package_or_config_command(
        args,
        &cwd,
        &agent_dir,
        &agent_dir_str,
        &effective_env,
        &extension_factories,
        &http_client,
    )
    .await
    {
        return code;
    }

    let mut parsed = parse_args(args);
    if !parsed.diagnostics.is_empty() {
        let mut has_error = false;
        for diagnostic in &parsed.diagnostics {
            let prefix = match diagnostic.kind {
                DiagnosticKind::Error => {
                    has_error = true;
                    "Error"
                }
                DiagnosticKind::Warning => "Warning",
            };
            write_stderr_line(&format!("{prefix}: {}", diagnostic.message));
        }
        if has_error {
            return 1;
        }
    }
    time("parseArgs", TIMING_NAMESPACE);

    if parsed.version {
        write_stdout_line(VERSION);
        return 0;
    }

    if let Some(export_path) = parsed.export.as_deref() {
        let output_path = parsed.messages.first().cloned();
        return match export_from_file(
            export_path,
            ExportOptions {
                output_path,
                ..ExportOptions::default()
            },
            &ThemeSystemSource,
        ) {
            Ok(result) => {
                write_stdout_line(&format!("Exported to: {result}"));
                0
            }
            Err(error) => {
                write_stderr_line(&format!("Error: {error}"));
                1
            }
        };
    }

    let mut app_mode = resolve_app_mode(
        &parsed,
        std::io::stdin().is_terminal(),
        std::io::stdout().is_terminal(),
    );
    let should_take_over_stdout =
        app_mode != AppMode::Interactive && !is_plain_runtime_metadata_command(&parsed);
    let _stdout_guard = StdoutTakeoverGuard::new(should_take_over_stdout);

    if parsed.mode == Some(Mode::Rpc) && !parsed.file_args.is_empty() {
        write_stderr_line("Error: @file arguments are not supported in RPC mode");
        return 1;
    }
    if let Err(error) = validate_fork_flags(&parsed) {
        write_stderr_line(&format!("Error: {error}"));
        return 1;
    }
    if let Err(error) = validate_session_id_flags(&parsed) {
        write_stderr_line(&format!("Error: {error}"));
        return 1;
    }

    let migration_report = run_migrations_with(
        &(effective_env)(),
        &cwd,
        &mut |line| write_routed_line(line),
        &mut migrate_keybindings_config_value,
    );
    time("runMigrations", TIMING_NAMESPACE);

    let mut startup_settings_manager = SettingsManager::<FileSettingsStorage>::create(
        &cwd,
        &agent_dir_str,
        SettingsManagerCreateOptions::default(),
    );
    let startup_settings_diagnostics =
        map_settings_diagnostics(collect_settings_diagnostics(&mut startup_settings_manager));

    if app_mode == AppMode::Interactive
        && !parsed.help
        && parsed.list_models.is_none()
        && should_run_first_time_setup_with(&(effective_env)(), &agent_dir.join("settings.json"))
    {
        show_first_time_setup(&mut startup_settings_manager).await;
        time("firstTimeSetup", TIMING_NAMESPACE);
    }

    if app_mode == AppMode::Interactive
        && let Some(use_theme) = parsed.use_theme.as_deref()
    {
        let mut overrides = Settings::new();
        overrides.insert("theme".to_owned(), Value::String(use_theme.to_owned()));
        startup_settings_manager.apply_overrides(&overrides);
    }

    let session_dir = if let Some(cli_session_dir) = parsed.session_dir.as_deref() {
        match normalize_path(cli_session_dir, &PathInputOptions::default()) {
            Ok(normalized) => Some(normalized),
            Err(error) => {
                write_stderr_line(&format!("Error: {error}"));
                return 1;
            }
        }
    } else if let Some(env_session_dir) = (effective_env)()(ENV_SESSION_DIR) {
        Some(expand_tilde(&env_session_dir, &home_dir()))
    } else {
        startup_settings_manager.get_session_dir()
    };

    let mut session_manager = match create_session_manager(
        &parsed,
        &cwd,
        session_dir.as_deref(),
        &startup_settings_manager,
    )
    .await
    {
        SessionSelection::Selected(manager) => *manager,
        SessionSelection::Exit(code) => return code,
    };

    if let Some(issue) = get_missing_session_cwd_issue(&session_manager, &cwd) {
        if app_mode == AppMode::Interactive {
            let Some(selected_cwd) =
                prompt_for_missing_session_cwd(&issue, &startup_settings_manager).await
            else {
                return 0;
            };
            let session_file = issue.session_file.as_deref().unwrap_or_default();
            match SessionManager::open(session_file, session_dir.as_deref(), Some(&selected_cwd)) {
                Ok(opened) => session_manager = opened,
                Err(error) => {
                    write_stderr_line(&format!("Error: {error}"));
                    return 1;
                }
            }
        } else {
            write_stderr_line(&MissingSessionCwdError::new(issue).to_string());
            return 1;
        }
    }

    if let Some(raw_name) = parsed.name.as_deref() {
        let Some(name) = normalize_session_name(raw_name) else {
            write_stderr_line("Error: --name requires a non-empty value");
            return 1;
        };
        if let Err(error) = session_manager.append_session_info(&name) {
            write_stderr_line(&format!("Error: {error}"));
            return 1;
        }
    }
    time("createSessionManager", TIMING_NAMESPACE);

    let session_cwd = session_manager.cwd().to_owned();
    let auto_trust_on_reload_cwd = (parsed.project_trust_override.is_none()
        && !has_trust_requiring_project_resources(&session_cwd))
    .then_some(session_cwd.clone());
    let trust_prompt_mode = if parsed.help || parsed.list_models.is_some() {
        AppMode::Print
    } else {
        app_mode
    };
    let create_runtime = build_runtime_factory(RuntimeFactoryConfig {
        parsed: Arc::new(parsed.clone()),
        startup_settings_manager: Arc::new(startup_settings_manager),
        trust_store: Arc::new(ProjectTrustStore::new(&agent_dir_str)),
        project_trust_by_cwd: Arc::new(Mutex::new(HashMap::new())),
        extension_factories,
        effective_env: Arc::clone(&effective_env),
        offline_mode,
        trust_prompt_mode,
        app_mode,
        resolved_extension_paths: resolve_cli_paths(&cwd, parsed.extensions.as_deref()),
        resolved_skill_paths: resolve_cli_paths(&cwd, parsed.skills.as_deref()),
        resolved_prompt_template_paths: resolve_cli_paths(&cwd, parsed.prompt_templates.as_deref()),
        resolved_theme_paths: resolve_cli_paths(&cwd, parsed.themes.as_deref()),
    });
    time("createRuntime", TIMING_NAMESPACE);

    let runtime = match create_agent_session_runtime(
        create_runtime,
        CreateAgentSessionRuntimeOptions {
            lifecycle: crate::core::runtime_terminal::RuntimeLifecycle::new(),
            cwd: session_cwd,
            agent_dir: agent_dir_str,
            session_manager,
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    {
        Ok(runtime) => runtime,
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            return 1;
        }
    };
    time("createAgentSessionRuntime", TIMING_NAMESPACE);

    let (capability_overrides, runtime_proxy, runtime_idle_timeout, image_auto_resize, theme_name) = {
        let settings = crate::core::agent_session::lock(&runtime.services().settings_manager);
        let global = settings.get_global_settings();
        (
            settings.get_terminal_capability_overrides(),
            settings_http_proxy(&global).map(str::to_owned),
            settings.get_http_idle_timeout_ms(),
            settings.get_image_auto_resize(),
            settings.get_theme(),
        )
    };
    pi_tui::terminal_image::set_capability_overrides(capability_overrides);
    if let Err(error) = apply_http_proxy_settings(runtime_proxy.as_deref()) {
        write_stderr_line(&format!("Error: {error}"));
        return 1;
    }
    let idle_timeout_ms = match runtime_idle_timeout {
        Ok(timeout_ms) => timeout_ms,
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            return 1;
        }
    };
    if let Err(error) = configure_http_dispatcher(Some(idle_timeout_ms)) {
        write_stderr_line(&format!("Error: {error}"));
        return 1;
    }

    if parsed.help {
        report_diagnostics(&startup_settings_diagnostics);
        let extension_flags = collect_extension_flags(&runtime.services().resource_loader);
        let _ = print_help(RoutedStdout, Some(&extension_flags));
        return 0;
    }

    if let Some(list_models_arg) = &parsed.list_models {
        report_diagnostics(&startup_settings_diagnostics);
        let search_pattern = match list_models_arg {
            ListModels::All => None,
            ListModels::Search(pattern) => Some(pattern.as_str()),
        };
        let mut out = RoutedStdout;
        let mut err = std::io::stderr();
        if let Err(error) = list_models_into(
            &mut out,
            &mut err,
            &runtime.services().model_runtime,
            search_pattern,
            Some(timeout_token(DEFAULT_OPERATION_TIMEOUT_MS)),
        )
        .await
        {
            let _ = writeln!(err, "Error: {error}");
            return 1;
        }
        return 0;
    }

    let mut stdin_content: Option<String> = None;
    if app_mode != AppMode::Rpc {
        stdin_content = read_piped_stdin().await;
        if stdin_content.is_some() && app_mode == AppMode::Interactive {
            app_mode = AppMode::Print;
        }
    }
    time("readPipedStdin", TIMING_NAMESPACE);

    let InitialMessageResult {
        initial_message,
        initial_images,
    } = match prepare_initial_message(
        &mut parsed,
        &cwd,
        image_auto_resize,
        stdin_content.as_deref(),
    )
    .await
    {
        Ok(result) => result,
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            return 1;
        }
    };
    time("prepareInitialMessage", TIMING_NAMESPACE);

    let _ = set_registered_themes(load_registered_themes(&runtime.services().resource_loader));
    init_theme(theme_name.as_deref(), app_mode == AppMode::Interactive);
    time("initTheme", TIMING_NAMESPACE);

    if app_mode == AppMode::Interactive && !migration_report.deprecation_warnings.is_empty() {
        show_deprecation_warnings(&migration_report.deprecation_warnings).await;
    }

    time("resolveModelScope", TIMING_NAMESPACE);
    let mut combined_diagnostics = startup_settings_diagnostics;
    combined_diagnostics.extend(runtime.diagnostics().iter().cloned());
    let startup_diagnostics = deduplicate_runtime_diagnostics(combined_diagnostics);
    let has_runtime_errors = runtime
        .diagnostics()
        .iter()
        .any(|diagnostic| diagnostic.kind == AgentSessionRuntimeDiagnosticKind::Error);
    if app_mode != AppMode::Interactive || has_runtime_errors {
        report_diagnostics(&startup_diagnostics);
    }
    if has_runtime_errors {
        if runtime
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.message.contains("Failed to load extension"))
        {
            write_stderr_line(&format!(
                "Hint: Start without extensions using \"{APP_NAME} -ne\"."
            ));
        }
        return 1;
    }
    time("createAgentSession", TIMING_NAMESPACE);

    if app_mode != AppMode::Interactive && runtime.session().model().is_none() {
        write_stderr_line(&format_no_models_available_message());
        return 1;
    }

    let startup_benchmark =
        is_truthy_env_flag((effective_env)()("PI_STARTUP_BENCHMARK").as_deref());
    if startup_benchmark && app_mode != AppMode::Interactive {
        write_stderr_line("Error: PI_STARTUP_BENCHMARK only supports interactive mode");
        return 1;
    }

    if !offline_mode && app_mode == AppMode::Rpc {
        let model_runtime = runtime.services().model_runtime.clone();
        let signal = timeout_token(DEFAULT_OPERATION_TIMEOUT_MS);
        tokio::spawn(async move {
            let _ = model_runtime
                .refresh(ModelsRefreshOptions {
                    signal: Some(signal),
                    ..ModelsRefreshOptions::default()
                })
                .await;
        });
    }

    match (app_mode, runtime) {
        (AppMode::Rpc, runtime) => {
            print_timings();
            let lines = spawn_stdin_jsonl_reader();
            run_rpc_mode(runtime, lines).await
        }
        (AppMode::Interactive, runtime) => {
            let model_fallback_message = runtime.model_fallback_message().map(str::to_owned);
            let fullscreen_exit_output =
                crate::core::agent_session::lock(&runtime.services().settings_manager)
                    .get_fullscreen_exit_output();
            let interactive_mode = match InteractiveMode::new(
                runtime,
                InteractiveModeOptions {
                    migrated_providers: migration_report.migrated_auth_providers,
                    startup_diagnostics,
                    model_fallback_message,
                    auto_trust_on_reload_cwd,
                    initial_message,
                    initial_images: initial_images.unwrap_or_default(),
                    initial_messages: parsed.messages,
                    verbose: parsed.verbose,
                    tui_mode: parsed.tui_mode,
                    initial_theme_setting: parsed.use_theme,
                    skip_managed_tool_setup: false,
                    offline: offline_mode,
                },
            ) {
                Ok(mode) => mode,
                Err(error) => {
                    write_stderr_line(&error.to_string());
                    return 1;
                }
            };
            if startup_benchmark {
                interactive_mode.init().await;
                time("interactiveMode.init", TIMING_NAMESPACE);
                tokio::time::sleep(Duration::from_millis(150)).await;
                interactive_mode.stop(fullscreen_exit_output);
                stop_theme_watcher();
                print_timings();
                let _ = std::io::stdout().flush();
                let _ = std::io::stderr().flush();
                return 0;
            }
            print_timings();
            Box::pin(interactive_mode.run()).await
        }
        (AppMode::Print | AppMode::Json, runtime) => {
            print_timings();
            let exit_code = run_print_mode(
                runtime,
                PrintModeOptions {
                    mode: to_print_output_mode(app_mode),
                    messages: parsed.messages,
                    initial_message,
                    initial_images: initial_images.unwrap_or_default(),
                },
            )
            .await;
            stop_theme_watcher();
            exit_code
        }
    }
}

async fn try_package_or_config_command(
    args: &[String],
    cwd: &str,
    agent_dir: &Path,
    agent_dir_str: &str,
    effective_env: &EnvLookupProvider,
    extension_factories: &[InlineExtension],
    http_client: &Arc<dyn pi_ai::http::HttpClient>,
) -> Option<i32> {
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    let pkg_settings = Arc::new(Mutex::new(SettingsManager::<FileSettingsStorage>::create(
        cwd,
        agent_dir_str,
        SettingsManagerCreateOptions {
            project_trusted: Some(false),
        },
    )));
    match handle_package_command(
        args,
        PackageCommandRuntime {
            settings: pkg_settings,
            agent_dir: agent_dir.to_path_buf(),
            cwd: PathBuf::from(cwd),
            env: Arc::clone(effective_env),
            command_runner: None,
            extension_factories: extension_factories.to_vec(),
        },
        http_client,
        &mut stdout,
        &mut stderr,
    )
    .await
    {
        Ok((true, exit)) => return Some(exit.0.unwrap_or(0)),
        Ok((false, _)) => {}
        Err(error) => {
            let _ = writeln!(stderr, "Error: {error}");
            return Some(1);
        }
    }

    match handle_config_command(
        args,
        ConfigCommandOptions {
            cwd: Some(PathBuf::from(cwd)),
            env: Arc::clone(effective_env),
            extension_factories: extension_factories.to_vec(),
            http_client: Some(Arc::clone(http_client)),
            command_runner: None,
            selector: None,
        },
        &mut stdout,
        &mut stderr,
    )
    .await
    {
        Ok((true, exit)) => Some(exit.0.unwrap_or(0)),
        Ok((false, _)) => None,
        Err(error) => {
            let _ = writeln!(stderr, "Error: {error}");
            Some(1)
        }
    }
}

#[cfg(test)]
mod tests;
