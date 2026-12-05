//! Session flag validation, path/local/global resolution, picker handoff, and
//! CLI session-option projection for the entry coordinator.

use std::io::Write;
use std::rc::Rc;

use pi_ai::models::models_are_equal;

use crate::cli::args::Args;
use crate::cli::session_picker::{
    PickerOutcome, SessionProgress, SessionsLoader, select_session_outcome,
};
use crate::cli::startup_ui::show_startup_selector;
use crate::config::home_dir;
use crate::core::agent_session_services::{
    AgentSessionRuntimeDiagnostic, AgentSessionRuntimeDiagnosticKind,
};
use crate::core::output_guard::RoutedStdout;
use crate::core::sdk::{CreateAgentSessionOptions, NoTools};
use crate::model_resolver::{ResolveCliModelOptions, ScopedModel, resolve_cli_model};
use crate::model_runtime::ModelRuntime;
use crate::modes::interactive::theme::theme::stop_theme_watcher;
use crate::session_cwd::{SessionCwdIssue, format_missing_session_cwd_prompt};
use crate::session_manager::{
    NewSessionOptions as SessionNewOptions, SessionInfo, SessionManager, assert_valid_session_id,
};
use crate::settings_manager::{FileSettingsStorage, SettingsManager, SettingsStorage};
use crate::utils::paths::resolve_path;

use super::{write_routed_line, write_stderr_line};

pub(super) fn validate_fork_flags(parsed: &Args) -> Result<(), String> {
    if parsed.fork.is_none() {
        return Ok(());
    }
    let mut conflicts = Vec::new();
    if parsed.session.is_some() {
        conflicts.push("--session");
    }
    if parsed.continue_session {
        conflicts.push("--continue");
    }
    if parsed.resume {
        conflicts.push("--resume");
    }
    if parsed.no_session {
        conflicts.push("--no-session");
    }
    if !conflicts.is_empty() {
        return Err(format!(
            "--fork cannot be combined with {}",
            conflicts.join(", ")
        ));
    }
    Ok(())
}

pub(super) fn validate_session_id_flags(parsed: &Args) -> Result<(), String> {
    let Some(session_id) = parsed.session_id.as_deref() else {
        return Ok(());
    };
    let mut conflicts = Vec::new();
    if parsed.session.is_some() {
        conflicts.push("--session");
    }
    if parsed.continue_session {
        conflicts.push("--continue");
    }
    if parsed.resume {
        conflicts.push("--resume");
    }
    if !conflicts.is_empty() {
        return Err(format!(
            "--session-id cannot be combined with {}",
            conflicts.join(", ")
        ));
    }
    assert_valid_session_id(session_id).map_err(|error| error.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ResolvedSession {
    Path(String),
    Local(String),
    Global { path: String, cwd: String },
    NotFound(String),
}

async fn list_all_sessions(session_dir: Option<&str>) -> Vec<SessionInfo> {
    match session_dir {
        Some(dir) => SessionManager::list_all_from_dir(dir, None)
            .await
            .unwrap_or_default(),
        None => SessionManager::list_all(None).await,
    }
}

pub(super) async fn find_local_session_by_exact_id(
    session_id: &str,
    cwd: &str,
    session_dir: Option<&str>,
) -> Option<String> {
    let sessions = SessionManager::list(cwd, session_dir, None)
        .await
        .unwrap_or_default();
    sessions
        .into_iter()
        .find(|session| session.id == session_id)
        .map(|session| session.path)
}

pub(super) async fn resolve_session_path(
    session_arg: &str,
    cwd: &str,
    session_dir: Option<&str>,
) -> ResolvedSession {
    if session_arg.contains('/')
        || session_arg.contains('\\')
        || std::path::Path::new(session_arg)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
    {
        return ResolvedSession::Path(resolve_path(session_arg, cwd, &home_dir()));
    }

    let local_sessions = SessionManager::list(cwd, session_dir, None)
        .await
        .unwrap_or_default();
    if let Some(matched) = local_sessions
        .iter()
        .find(|session| session.id == session_arg)
        .or_else(|| {
            local_sessions
                .iter()
                .find(|session| session.id.starts_with(session_arg))
        })
    {
        return ResolvedSession::Local(matched.path.clone());
    }

    let all_sessions = list_all_sessions(session_dir).await;
    if let Some(matched) = all_sessions
        .iter()
        .find(|session| session.id == session_arg)
        .or_else(|| {
            all_sessions
                .iter()
                .find(|session| session.id.starts_with(session_arg))
        })
    {
        return ResolvedSession::Global {
            path: matched.path.clone(),
            cwd: matched.cwd.clone(),
        };
    }

    ResolvedSession::NotFound(session_arg.to_owned())
}

pub(super) fn read_confirm_answer(reader: &mut dyn std::io::BufRead) -> bool {
    let mut line = String::new();
    reader.read_line(&mut line).is_ok_and(|_| {
        let trimmed = line.trim();
        trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes")
    })
}

async fn prompt_confirm(message: &str) -> bool {
    let mut out = RoutedStdout;
    let _ = write!(out, "{message} [y/N] ");
    let _ = out.flush();
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let _ = tx.send(read_confirm_answer(&mut stdin));
    });
    rx.await.unwrap_or(false)
}

pub(super) enum SessionSelection {
    Selected(Box<SessionManager>),
    Exit(i32),
}

fn open_session_or_exit(path: &str, session_dir: Option<&str>) -> SessionSelection {
    match SessionManager::open(path, session_dir, None) {
        Ok(manager) => SessionSelection::Selected(Box::new(manager)),
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            SessionSelection::Exit(1)
        }
    }
}

fn fork_session_or_exit(
    source_path: &str,
    cwd: &str,
    session_dir: Option<&str>,
    session_id: Option<&str>,
) -> SessionSelection {
    let options = session_id.map(|id| SessionNewOptions {
        id: Some(id.to_owned()),
        parent_session: None,
    });
    match SessionManager::fork_from(source_path, cwd, session_dir, options) {
        Ok(manager) => SessionSelection::Selected(Box::new(manager)),
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            SessionSelection::Exit(1)
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "mirrors upstream createSessionManager selection ladder in exact precedence order"
)]
pub(super) async fn create_session_manager<S: SettingsStorage>(
    parsed: &Args,
    cwd: &str,
    session_dir: Option<&str>,
    settings_manager: &SettingsManager<S>,
) -> SessionSelection {
    if parsed.no_session || parsed.help || parsed.list_models.is_some() {
        let options = parsed.session_id.as_ref().map(|id| SessionNewOptions {
            id: Some(id.clone()),
            parent_session: None,
        });
        return match SessionManager::in_memory(Some(cwd), options, None) {
            Ok(manager) => SessionSelection::Selected(Box::new(manager)),
            Err(error) => {
                write_stderr_line(&format!("Error: {error}"));
                SessionSelection::Exit(1)
            }
        };
    }

    if let Some(fork_arg) = parsed.fork.as_deref() {
        if let Some(session_id) = parsed.session_id.as_deref()
            && find_local_session_by_exact_id(session_id, cwd, session_dir)
                .await
                .is_some()
        {
            write_stderr_line(&format!("Session already exists with id '{session_id}'"));
            return SessionSelection::Exit(1);
        }
        return match resolve_session_path(fork_arg, cwd, session_dir).await {
            ResolvedSession::Path(path)
            | ResolvedSession::Local(path)
            | ResolvedSession::Global { path, .. } => {
                fork_session_or_exit(&path, cwd, session_dir, parsed.session_id.as_deref())
            }
            ResolvedSession::NotFound(arg) => {
                write_stderr_line(&format!("No session found matching '{arg}'"));
                SessionSelection::Exit(1)
            }
        };
    }

    if let Some(session_arg) = parsed.session.as_deref() {
        return match resolve_session_path(session_arg, cwd, session_dir).await {
            ResolvedSession::Path(path) | ResolvedSession::Local(path) => {
                open_session_or_exit(&path, session_dir)
            }
            ResolvedSession::Global {
                path,
                cwd: other_cwd,
            } => {
                write_routed_line(&format!("Session found in different project: {other_cwd}"));
                if !prompt_confirm("Fork this session into current directory?").await {
                    write_routed_line("Aborted.");
                    return SessionSelection::Exit(0);
                }
                fork_session_or_exit(&path, cwd, session_dir, None)
            }
            ResolvedSession::NotFound(arg) => {
                write_stderr_line(&format!("No session found matching '{arg}'"));
                SessionSelection::Exit(1)
            }
        };
    }

    if parsed.resume {
        let cwd_owned = cwd.to_owned();
        let dir_owned = session_dir.map(str::to_owned);
        let current_loader: SessionsLoader = Rc::new({
            let cwd_owned = cwd_owned.clone();
            let dir_owned = dir_owned.clone();
            move |progress: SessionProgress| {
                let cwd_owned = cwd_owned.clone();
                let dir_owned = dir_owned.clone();
                Box::pin(async move {
                    let progress_cb = |loaded: u64, total: u64| progress(loaded, total);
                    SessionManager::list(&cwd_owned, dir_owned.as_deref(), Some(&progress_cb))
                        .await
                        .map_err(|error| error.to_string())
                })
            }
        });
        let all_loader: SessionsLoader = Rc::new({
            let dir_owned = dir_owned.clone();
            move |progress: SessionProgress| {
                let dir_owned = dir_owned.clone();
                Box::pin(async move {
                    let progress_cb = |loaded: u64, total: u64| progress(loaded, total);
                    match dir_owned.as_deref() {
                        Some(dir) => SessionManager::list_all_from_dir(dir, Some(&progress_cb))
                            .await
                            .map_err(|error| error.to_string()),
                        None => Ok(SessionManager::list_all(Some(&progress_cb)).await),
                    }
                })
            }
        });
        let outcome = select_session_outcome(current_loader, all_loader, settings_manager).await;
        stop_theme_watcher();
        return match outcome {
            PickerOutcome::Selected(path) => open_session_or_exit(&path, session_dir),
            PickerOutcome::Cancelled => {
                write_routed_line("No session selected");
                SessionSelection::Exit(0)
            }
            PickerOutcome::Exit => SessionSelection::Exit(0),
        };
    }

    if parsed.continue_session {
        return match SessionManager::continue_recent(cwd, session_dir) {
            Ok(manager) => SessionSelection::Selected(Box::new(manager)),
            Err(error) => {
                write_stderr_line(&format!("Error: {error}"));
                SessionSelection::Exit(1)
            }
        };
    }

    if let Some(session_id) = parsed.session_id.as_deref() {
        if let Some(existing) = find_local_session_by_exact_id(session_id, cwd, session_dir).await {
            return open_session_or_exit(&existing, session_dir);
        }
        write_stderr_line(&format!(
            "Warning: No project session found with id '{session_id}'; creating a new session with that id."
        ));
    }

    let options = parsed.session_id.as_ref().map(|id| SessionNewOptions {
        id: Some(id.clone()),
        parent_session: None,
    });
    match SessionManager::create(cwd, session_dir, options) {
        Ok(manager) => SessionSelection::Selected(Box::new(manager)),
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            SessionSelection::Exit(1)
        }
    }
}

pub(super) async fn prompt_for_missing_session_cwd<S: SettingsStorage>(
    issue: &SessionCwdIssue,
    settings_manager: &SettingsManager<S>,
) -> Option<String> {
    show_startup_selector(
        settings_manager,
        &format_missing_session_cwd_prompt(issue),
        vec![
            ("Continue".to_owned(), Some(issue.fallback_cwd.clone())),
            ("Cancel".to_owned(), None),
        ],
    )
    .await
    .flatten()
}

pub(super) struct BuiltSessionOptions {
    pub(super) options: CreateAgentSessionOptions<FileSettingsStorage>,
    pub(super) cli_thinking_from_model: bool,
    pub(super) diagnostics: Vec<AgentSessionRuntimeDiagnostic>,
}

pub(super) fn build_session_options<S: SettingsStorage>(
    parsed: &Args,
    scoped_models: &[ScopedModel],
    has_existing_session: bool,
    model_runtime: &ModelRuntime,
    settings_manager: &SettingsManager<S>,
) -> BuiltSessionOptions {
    let mut options = CreateAgentSessionOptions::<FileSettingsStorage> {
        cwd: None,
        agent_dir: None,
        model_runtime: None,
        model: None,
        thinking_level: None,
        scoped_models: None,
        no_tools: None,
        tools: None,
        exclude_tools: None,
        custom_tools: None,
        resource_loader: None,
        session_manager: None,
        settings_manager: None,
        session_start_event: None,
    };
    let mut diagnostics = Vec::new();
    let mut cli_thinking_from_model = false;

    if let Some(cli_model) = parsed.model.as_deref() {
        let resolved = resolve_cli_model(ResolveCliModelOptions {
            cli_provider: parsed.provider.as_deref(),
            cli_model: Some(cli_model),
            cli_thinking: parsed.thinking,
            model_runtime,
        });
        if let Some(warning) = resolved.warning {
            diagnostics.push(AgentSessionRuntimeDiagnostic {
                kind: AgentSessionRuntimeDiagnosticKind::Warning,
                message: warning,
            });
        }
        if let Some(error) = resolved.error {
            diagnostics.push(AgentSessionRuntimeDiagnostic {
                kind: AgentSessionRuntimeDiagnosticKind::Error,
                message: error,
            });
        }
        if let Some(model) = resolved.model {
            options.model = Some(model);
            if parsed.thinking.is_none()
                && let Some(level) = resolved.thinking_level
            {
                options.thinking_level = Some(level);
                cli_thinking_from_model = true;
            }
        }
    }

    if options.model.is_none() && !scoped_models.is_empty() && !has_existing_session {
        let saved_model = settings_manager
            .get_default_provider()
            .zip(settings_manager.get_default_model())
            .and_then(|(provider, model_id)| model_runtime.get_model(&provider, &model_id));
        let chosen = saved_model
            .as_ref()
            .and_then(|saved| {
                scoped_models
                    .iter()
                    .find(|scoped| models_are_equal(Some(&scoped.model), Some(saved)))
            })
            .unwrap_or(&scoped_models[0]);
        options.model = Some(chosen.model.clone());
        if parsed.thinking.is_none()
            && let Some(level) = chosen.thinking_level
        {
            options.thinking_level = Some(level);
        }
    }

    if let Some(thinking) = parsed.thinking {
        options.thinking_level = Some(thinking);
    }

    if !scoped_models.is_empty() {
        options.scoped_models = Some(scoped_models.to_vec());
    }

    if parsed.no_tools {
        options.no_tools = Some(NoTools::All);
    } else if parsed.no_builtin_tools {
        options.no_tools = Some(NoTools::Builtin);
    }
    if let Some(tools) = &parsed.tools {
        options.tools = Some(tools.clone());
    }
    if let Some(exclude_tools) = &parsed.exclude_tools {
        options.exclude_tools = Some(exclude_tools.clone());
    }

    BuiltSessionOptions {
        options,
        cli_thinking_from_model,
        diagnostics,
    }
}
