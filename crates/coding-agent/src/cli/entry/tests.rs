#![expect(
    clippy::unwrap_used,
    reason = "unit tests unwrap fixture setup and JSON assertions directly"
)]

use std::sync::Arc;

use pi_agent_core::types::ThinkingLevel;
use pi_ai::auth::types::AuthType;
use pi_ai::types::{Api, Model, ModelCost, ProviderId};
use serde_json::json;

use super::auth::{args_to_auth_command_args, format_auth_check_output, run_auth_command};
use super::runtime_factory::{
    RuntimeFactoryConfig, build_runtime_factory, ordered_extension_flag_values,
    validated_theme_load_fn,
};
use super::session::{
    ResolvedSession, SessionSelection, build_session_options, create_session_manager,
    read_confirm_answer, resolve_session_path, validate_fork_flags, validate_session_id_flags,
};
use super::{
    build_env_provider, collect_extension_flags, deduplicate_runtime_diagnostics,
    is_plain_runtime_metadata_command, is_truthy_env_flag, load_registered_themes,
    map_settings_diagnostics, report_diagnostics, resolve_app_mode, resolve_cli_paths,
    show_deprecation_warnings, timeout_token, to_print_output_mode,
};
use crate::cli::args::{Args, Mode, parse_args};
use crate::cli::auth_check::{AuthCheckReason, AuthCheckResult, AuthCheckStatus};
use crate::cli::project_trust::{LoadedExtensionTrustGate, create_project_trust_context};
use crate::core::agent_session_services::{
    AgentSessionRuntimeDiagnostic, AgentSessionRuntimeDiagnosticKind,
};
use crate::core::sdk::NoTools;
use crate::extensions::api::{ExtensionApi, ExtensionRuntime, InlineExtension};
use crate::extensions::results::{HandlerResult, ProjectTrustDecision, ProjectTrustResult};
use crate::extensions::runtime::{Extension, FlagValue};
use crate::model_resolver::ScopedModel;
use crate::model_runtime::{CreateModelRuntimeOptions, ModelRuntime};
use crate::models_store::InMemoryCodingAgentModelsStore;
use crate::modes::print_mode::PrintModeKind;
use crate::project_trust::{AppMode, ResolveProjectTrustedOptions, resolve_project_trusted};
use crate::resource_loader::{ExtensionEntry, ExtensionLoadResult};
use crate::session_manager::{NewSessionOptions as SessionNewOptions, SessionManager};
use crate::settings_diagnostics::SettingsDiagnostic;
use crate::settings_manager::{
    DefaultProjectTrust, Settings, SettingsManager, SettingsManagerCreateOptions,
};
use crate::trust_manager::ProjectTrustStore;

fn sample_model(provider: &str, id: &str, reasoning: bool) -> Model {
    Model {
        id: id.to_owned(),
        name: id.to_owned(),
        api: Api::from("openai-completions"),
        provider: ProviderId::from(provider),
        base_url: "https://example.invalid/v1".to_owned(),
        reasoning,
        thinking_level_map: None,
        input: Vec::new(),
        cost: ModelCost::default(),
        context_window: 128_000,
        max_tokens: 8_192,
        sampling_params: None,
        headers: None,
        compat: None,
    }
}

#[test]
fn resolves_app_mode_and_metadata_command_precedence() {
    let default_args = Args::default();
    assert_eq!(
        resolve_app_mode(&default_args, true, true),
        AppMode::Interactive
    );
    assert_eq!(resolve_app_mode(&default_args, false, true), AppMode::Print);
    assert_eq!(resolve_app_mode(&default_args, true, false), AppMode::Print);

    let json_args = parse_args(&["--mode", "json"]);
    assert_eq!(resolve_app_mode(&json_args, true, true), AppMode::Json);
    assert_eq!(to_print_output_mode(AppMode::Json), PrintModeKind::Json);
    assert_eq!(to_print_output_mode(AppMode::Print), PrintModeKind::Text);

    let rpc_args = parse_args(&["--mode", "rpc"]);
    assert_eq!(resolve_app_mode(&rpc_args, true, true), AppMode::Rpc);

    let plain_help = parse_args(&["--help"]);
    assert!(is_plain_runtime_metadata_command(&plain_help));
    let json_help = parse_args(&["--mode", "json", "--help"]);
    assert!(!is_plain_runtime_metadata_command(&json_help));
    let print_help = parse_args(&["-p", "--help"]);
    assert!(!is_plain_runtime_metadata_command(&print_help));
    let list_models = parse_args(&["--list-models", "sonnet"]);
    assert!(is_plain_runtime_metadata_command(&list_models));
}

#[test]
fn parses_truthy_env_flags_and_deduplicates_diagnostics() {
    assert!(is_truthy_env_flag(Some("1")));
    assert!(is_truthy_env_flag(Some("TRUE")));
    assert!(is_truthy_env_flag(Some("yes")));
    assert!(!is_truthy_env_flag(Some("0")));
    assert!(!is_truthy_env_flag(Some("")));
    assert!(!is_truthy_env_flag(None));

    let mapped = map_settings_diagnostics(vec![
        SettingsDiagnostic {
            diagnostic_type: "warning".to_owned(),
            message: "dup".to_owned(),
        },
        SettingsDiagnostic {
            diagnostic_type: "error".to_owned(),
            message: "bad".to_owned(),
        },
        SettingsDiagnostic {
            diagnostic_type: "info".to_owned(),
            message: "note".to_owned(),
        },
    ]);
    let deduped = deduplicate_runtime_diagnostics(vec![
        mapped[0].clone(),
        mapped[0].clone(),
        mapped[1].clone(),
        mapped[2].clone(),
        AgentSessionRuntimeDiagnostic {
            kind: AgentSessionRuntimeDiagnosticKind::Error,
            message: "dup".to_owned(),
        },
    ]);
    assert_eq!(deduped.len(), 4);
}

#[test]
fn validates_fork_and_session_id_conflicts_and_preserves_flag_order() {
    let fork_conflict = parse_args(&["--fork", "abc", "--continue", "--no-session"]);
    let err = validate_fork_flags(&fork_conflict).unwrap_err();
    assert!(err.contains("--continue"));
    assert!(err.contains("--no-session"));

    let id_conflict = parse_args(&["--session-id", "valid-id", "--resume"]);
    let err = validate_session_id_flags(&id_conflict).unwrap_err();
    assert!(err.contains("--resume"));

    let bad_id = parse_args(&["--session-id", "../escape"]);
    assert!(validate_session_id_flags(&bad_id).is_err());

    let ok_args = parse_args(&["--fork", "abc", "--session-id", "good-id"]);
    assert!(validate_fork_flags(&ok_args).is_ok());
    assert!(validate_session_id_flags(&ok_args).is_ok());

    let ordered = parse_args(&["--zeta", "1", "--alpha", "--middle=two"]);
    let flags = ordered_extension_flag_values(&ordered);
    let keys: Vec<&str> = flags.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["zeta", "alpha", "middle"]);
    assert_eq!(flags["zeta"], FlagValue::Text("1".to_owned()));
    assert_eq!(flags["alpha"], FlagValue::Bool(true));
    assert_eq!(flags["middle"], FlagValue::Text("two".to_owned()));

    let auth_args = args_to_auth_command_args(&ordered);
    let auth_keys: Vec<&str> = auth_args.unknown_flags.keys().map(String::as_str).collect();
    assert_eq!(auth_keys, vec!["zeta", "alpha", "middle"]);
}

#[test]
fn formats_auth_check_output_in_camel_case_json_and_plain_text() {
    let ready = AuthCheckResult {
        status: AuthCheckStatus::Ready,
        provider: "openai".to_owned(),
        reason: None,
        auth_type: Some(AuthType::ApiKey),
    };
    let json_text = format_auth_check_output(&ready, Some("sk-secret".to_owned()), true);
    let parsed: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(
        parsed,
        json!({
            "status": "ready",
            "provider": "openai",
            "authType": "api_key",
            "credentials": "sk-secret",
        })
    );
    assert_eq!(
        format_auth_check_output(&ready, Some("sk-secret".to_owned()), false),
        "sk-secret"
    );
    assert_eq!(format_auth_check_output(&ready, None, false), "ready");

    let not_ready = AuthCheckResult {
        status: AuthCheckStatus::NotReady,
        provider: "missing".to_owned(),
        reason: Some(AuthCheckReason::ProviderNotFound),
        auth_type: None,
    };
    let parsed: serde_json::Value =
        serde_json::from_str(&format_auth_check_output(&not_ready, None, true)).unwrap();
    assert_eq!(
        parsed,
        json!({
            "status": "not_ready",
            "provider": "missing",
            "reason": "provider_not_found",
        })
    );
}

#[test]
fn validated_theme_loader_rejects_name_only_invalid_theme_and_accepts_complete_theme() {
    let dir = tempfile::tempdir().unwrap();
    let invalid = dir.path().join("broken.json");
    std::fs::write(&invalid, r#"{"name": "broken"}"#).unwrap();

    let loader = validated_theme_load_fn();
    let error = loader(&invalid.display().to_string()).unwrap_err();
    assert!(
        error.contains("colors") || error.contains("Invalid theme"),
        "{error}"
    );

    let valid = dir.path().join("custom-dark.json");
    let dark = include_str!("../../modes/interactive/theme/dark.json");
    let custom = dark.replace("\"name\": \"dark\"", "\"name\": \"custom-dark\"");
    std::fs::write(&valid, custom).unwrap();
    assert_eq!(
        loader(&valid.display().to_string()).unwrap().as_deref(),
        Some("custom-dark")
    );
}

fn flush_assistant_message() -> pi_agent_core::types::AgentMessage {
    pi_agent_core::types::AgentMessage::Standard(pi_ai::types::Message::Assistant(
        pi_ai::types::AssistantMessage {
            content: vec![pi_ai::types::AssistantBlock::Text(
                pi_ai::types::TextContent {
                    text: "seeded".to_owned(),
                    text_signature: None,
                },
            )],
            api: Api::from("openai-completions"),
            provider: ProviderId::from("openai"),
            model: "test-model".to_owned(),
            response_model: None,
            response_id: None,
            provider_thinking_level: None,
            diagnostics: None,
            usage: pi_ai::types::Usage::default(),
            stop_reason: pi_ai::types::StopReason::Stop,
            deferred: None,
            error_message: None,
            raw_stop_reason: None,
            end_turn: None,
            timestamp: 1,
        },
    ))
}

fn seed_flushed_session(cwd: &str, session_dir: &str, id: &str, name: &str) -> String {
    let mut manager = SessionManager::create(
        cwd,
        Some(session_dir),
        Some(SessionNewOptions {
            id: Some(id.to_owned()),
            parent_session: None,
        }),
    )
    .unwrap();
    manager.append_session_info(name).unwrap();
    manager.append_message(flush_assistant_message()).unwrap();
    manager.session_file().unwrap().to_owned()
}

#[tokio::test]
async fn resolve_session_path_prefers_exact_over_prefix_and_local_over_global() {
    let dir = tempfile::tempdir().unwrap();
    let project_a = dir.path().join("proj-a");
    let project_b = dir.path().join("proj-b");
    let session_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&project_a).unwrap();
    std::fs::create_dir_all(&project_b).unwrap();
    std::fs::create_dir_all(&session_dir).unwrap();

    let cwd_a = project_a.display().to_string();
    let cwd_b = project_b.display().to_string();
    let sdir = session_dir.display().to_string();

    let exact_path = seed_flushed_session(&cwd_a, &sdir, "abc", "exact");
    let prefixed_path = seed_flushed_session(&cwd_a, &sdir, "abcdef", "prefixed");
    let remote_path = seed_flushed_session(&cwd_b, &sdir, "remote-99", "remote");

    assert_eq!(
        resolve_session_path("abc", &cwd_a, Some(&sdir)).await,
        ResolvedSession::Local(exact_path)
    );
    assert_eq!(
        resolve_session_path("abcd", &cwd_a, Some(&sdir)).await,
        ResolvedSession::Local(prefixed_path)
    );
    assert_eq!(
        resolve_session_path("remote-", &cwd_a, Some(&sdir)).await,
        ResolvedSession::Global {
            path: remote_path,
            cwd: cwd_b,
        }
    );
    assert_eq!(
        resolve_session_path("does-not-exist", &cwd_a, Some(&sdir)).await,
        ResolvedSession::NotFound("does-not-exist".to_owned())
    );
    assert!(matches!(
        resolve_session_path("./explicit.jsonl", &cwd_a, Some(&sdir)).await,
        ResolvedSession::Path(path) if path.ends_with("/explicit.jsonl")
    ));
}

#[tokio::test]
async fn build_session_options_projects_scoped_models_thinking_and_tools() {
    let runtime = ModelRuntime::create(CreateModelRuntimeOptions {
        credentials: Some(Arc::new(crate::auth_storage::AuthStorage::<
            crate::auth_storage::InMemoryAuthStorageBackend,
        >::in_memory(&serde_json::Map::new()))),
        models_path: Some(None),
        models_store: Some(Arc::new(InMemoryCodingAgentModelsStore::default())),
        allow_model_network: false,
        refresh_on_create: Some(false),
        offline: true,
        ..CreateModelRuntimeOptions::default()
    })
    .await
    .unwrap();

    let first = sample_model("openai", "m1", true);
    let second = sample_model("openai", "m2", true);
    let scoped = vec![
        ScopedModel {
            model: first,
            thinking_level: Some(ThinkingLevel::Low),
        },
        ScopedModel {
            model: second,
            thinking_level: Some(ThinkingLevel::High),
        },
    ];
    let settings =
        SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default());

    let parsed = parse_args(&[
        "--no-builtin-tools",
        "--tools",
        "read,edit",
        "--exclude-tools",
        "edit",
    ]);
    let built = build_session_options(
        &parsed,
        &scoped,
        false,
        &runtime,
        &settings,
        crate::core::runtime_terminal::RuntimeLifecycle::new(),
    );
    assert_eq!(
        built.options.model.as_ref().map(|m| m.id.as_str()),
        Some("m1")
    );
    assert_eq!(built.options.thinking_level, Some(ThinkingLevel::Low));
    assert_eq!(built.options.no_tools, Some(NoTools::Builtin));
    assert_eq!(
        built.options.tools,
        Some(vec!["read".to_owned(), "edit".to_owned()])
    );
    assert_eq!(built.options.exclude_tools, Some(vec!["edit".to_owned()]));
    assert!(!built.cli_thinking_from_model);
    drop(built);

    let explicit_thinking = parse_args(&["--thinking", "high", "--no-tools"]);
    let built = build_session_options(
        &explicit_thinking,
        &scoped,
        false,
        &runtime,
        &settings,
        crate::core::runtime_terminal::RuntimeLifecycle::new(),
    );
    assert_eq!(built.options.thinking_level, Some(ThinkingLevel::High));
    assert_eq!(built.options.no_tools, Some(NoTools::All));
}

#[tokio::test]
async fn pre_trust_extension_gate_honors_decision_and_remember_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let project_dir = dir.path().join("proj");
    let agent_dir = dir.path().join("agent");
    std::fs::create_dir_all(project_dir.join(".pi")).unwrap();
    std::fs::write(project_dir.join(".pi/settings.json"), "{}").unwrap();
    std::fs::create_dir_all(&agent_dir).unwrap();

    let cwd = project_dir.display().to_string();
    let store = ProjectTrustStore::new(&agent_dir.display().to_string());
    let ext = Arc::new(Extension::new(
        "<inline:trust-gate>".to_owned(),
        "<inline:trust-gate>".to_owned(),
        false,
        crate::source_info::create_synthetic_source_info(
            "<inline:trust-gate>",
            &crate::source_info::SyntheticSourceOptions::default(),
        ),
    ));
    let api = ExtensionApi::new(
        Arc::clone(&ext),
        ExtensionRuntime::new(),
        crate::core::event_bus::EventBus::default(),
        cwd.clone(),
    );
    api.on(
        "project_trust",
        Arc::new(|_event, _ctx| {
            Box::pin(async {
                HandlerResult::ProjectTrust(ProjectTrustResult {
                    trusted: Some(ProjectTrustDecision::Yes),
                    remember: Some(true),
                })
            })
        }),
    )
    .unwrap();

    let load_result = ExtensionLoadResult {
        extensions: vec![ExtensionEntry {
            path: "<inline:trust-gate>".to_owned(),
            resolved_path: "<inline:trust-gate>".to_owned(),
            hidden: false,
            source_info: None,
            record: Some(ext),
        }],
        errors: Vec::new(),
        runtime: ExtensionRuntime::new(),
    };
    let settings = Arc::new(SettingsManager::in_memory(
        &Settings::new(),
        SettingsManagerCreateOptions::default(),
    ));
    let trust_ctx = Arc::new(create_project_trust_context(
        cwd.clone(),
        AppMode::Print,
        settings,
        false,
    ));
    let gate = LoadedExtensionTrustGate::new(&load_result, &trust_ctx, None);

    let trusted = resolve_project_trusted(ResolveProjectTrustedOptions {
        cwd: &cwd,
        trust_store: &store,
        trust_override: None,
        default_project_trust: Some(DefaultProjectTrust::Never),
        extension_gate: Some(&gate),
        project_trust_context: trust_ctx.as_ref(),
        on_extension_error: None,
    })
    .await
    .unwrap();
    assert!(trusted);
    assert_eq!(store.get(&cwd).unwrap(), Some(true));
}

#[test]
fn inline_extension_and_mode_shapes_cover_entry_options() {
    let ext = InlineExtension {
        name: Some("demo".to_owned()),
        hidden: false,
        factory: Arc::new(|_api| Box::pin(async { Ok(()) })),
    };
    let options = super::EntryOptions {
        extension_factories: vec![ext],
    };
    assert!(format!("{options:?}").contains("extension_factories: 1"));
    assert_eq!(Mode::Rpc, Mode::Rpc);
}

#[test]
fn confirm_answer_and_cli_path_helpers_cover_every_branch() {
    assert!(read_confirm_answer(&mut std::io::Cursor::new("y\n")));
    assert!(read_confirm_answer(&mut std::io::Cursor::new("YES\n")));
    assert!(!read_confirm_answer(&mut std::io::Cursor::new("no\n")));
    assert!(!read_confirm_answer(&mut std::io::Cursor::new("")));

    let resolved = resolve_cli_paths(
        "/tmp/work",
        Some(&[
            "./local-ext.rs".to_owned(),
            "git:github.com/org/repo".to_owned(),
        ]),
    );
    assert_eq!(resolved[0], "/tmp/work/local-ext.rs");
    assert_eq!(resolved[1], "git:github.com/org/repo");
    assert!(resolve_cli_paths("/tmp/work", None).is_empty());

    assert!(validate_fork_flags(&parse_args(&["--fork", "a", "--session", "b"])).is_err());
    assert!(validate_fork_flags(&parse_args(&["--fork", "a", "--continue"])).is_err());
    assert!(validate_fork_flags(&parse_args(&["--fork", "a", "--resume"])).is_err());
    assert!(validate_fork_flags(&parse_args(&["--fork", "a", "--no-session"])).is_err());
    assert!(
        validate_session_id_flags(&parse_args(&["--session-id", "a", "--session", "b"])).is_err()
    );
    assert!(validate_session_id_flags(&parse_args(&["--session-id", "a", "--continue"])).is_err());
    assert!(validate_session_id_flags(&parse_args(&["--session-id", "a", "--resume"])).is_err());
}

#[tokio::test]
async fn create_session_manager_covers_no_session_and_fork_paths() {
    let dir = tempfile::tempdir().unwrap();
    let proj_a = dir.path().join("proj-a");
    let proj_b = dir.path().join("proj-b");
    let sdir = dir.path().join("sessions");
    std::fs::create_dir_all(&proj_a).unwrap();
    std::fs::create_dir_all(&proj_b).unwrap();
    std::fs::create_dir_all(&sdir).unwrap();
    let cwd_a = proj_a.display().to_string();
    let cwd_b = proj_b.display().to_string();
    let sdir_str = sdir.display().to_string();
    let settings =
        SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default());

    let _local = seed_flushed_session(&cwd_a, &sdir_str, "local-1", "Local");
    let _global = seed_flushed_session(&cwd_b, &sdir_str, "global-1", "Global");

    assert!(matches!(
        create_session_manager(
            &parse_args(&["--no-session", "--session-id", "mem-1"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Selected(m) if m.session_id() == "mem-1"
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--fork", "local-1", "--session-id", "local-1"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--fork", "local-1", "--session-id", "forked-2"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Selected(m) if m.session_id() == "forked-2"
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--fork", "global-1"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Selected(_)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--fork", "missing-id"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
}

#[tokio::test]
async fn create_session_manager_covers_session_continue_and_session_id_paths() {
    let dir = tempfile::tempdir().unwrap();
    let proj_a = dir.path().join("proj-a");
    let sdir = dir.path().join("sessions");
    std::fs::create_dir_all(&proj_a).unwrap();
    std::fs::create_dir_all(&sdir).unwrap();
    let cwd_a = proj_a.display().to_string();
    let sdir_str = sdir.display().to_string();
    let settings =
        SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default());
    let local_path = seed_flushed_session(&cwd_a, &sdir_str, "local-1", "Local");

    assert!(matches!(
        create_session_manager(
            &parse_args(&["--session", "local-1"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Selected(m) if m.session_file() == Some(local_path.as_str())
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--session", "missing-id"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--continue"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Selected(_)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--session-id", "local-1"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Selected(m) if m.session_id() == "local-1"
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--session-id", "fresh-9"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Selected(m) if m.session_id() == "fresh-9"
    ));
}

fn provider_model_input(id: &str) -> crate::provider_composer::ProviderModelInput {
    crate::provider_composer::ProviderModelInput {
        id: id.to_owned(),
        name: id.to_owned(),
        api: Some(Api::from("openai-completions")),
        base_url: None,
        reasoning: true,
        thinking_level_map: None,
        input: vec![pi_ai::types::Modality::Text],
        cost: ModelCost::default(),
        context_window: 128_000,
        max_tokens: 4096,
        sampling_params: None,
        headers: None,
        compat: None,
    }
}

async fn test_openai_model_runtime() -> ModelRuntime {
    let runtime = ModelRuntime::create(CreateModelRuntimeOptions {
        credentials: Some(Arc::new(crate::auth_storage::AuthStorage::<
            crate::auth_storage::InMemoryAuthStorageBackend,
        >::in_memory(&serde_json::Map::new()))),
        models_path: Some(None),
        models_store: Some(Arc::new(InMemoryCodingAgentModelsStore::default())),
        allow_model_network: false,
        refresh_on_create: Some(false),
        offline: true,
        ..CreateModelRuntimeOptions::default()
    })
    .await
    .unwrap();
    runtime
        .register_provider(
            "openai",
            crate::provider_composer::ProviderConfigInput {
                base_url: Some("http://127.0.0.1:9/v1".to_owned()),
                api: Some(Api::from("openai-completions")),
                api_key: Some("k".to_owned()),
                models: Some(vec![provider_model_input("m1"), provider_model_input("m2")]),
                ..crate::provider_composer::ProviderConfigInput::default()
            },
        )
        .unwrap();
    runtime
}

#[tokio::test]
async fn build_session_options_covers_cli_model_diagnostics_and_saved_default_selection() {
    let runtime = test_openai_model_runtime().await;

    let settings_empty =
        SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default());
    let built_cli = build_session_options(
        &parse_args(&["--model", "openai/m1:high"]),
        &[],
        false,
        &runtime,
        &settings_empty,
        crate::core::runtime_terminal::RuntimeLifecycle::new(),
    );
    assert_eq!(
        built_cli.options.model.as_ref().map(|m| m.id.as_str()),
        Some("m1")
    );
    assert_eq!(built_cli.options.thinking_level, Some(ThinkingLevel::High));
    assert!(built_cli.cli_thinking_from_model);
    drop(built_cli);

    let built_warn = build_session_options(
        &parse_args(&["--model", "openai/does-not-exist"]),
        &[],
        false,
        &runtime,
        &settings_empty,
        crate::core::runtime_terminal::RuntimeLifecycle::new(),
    );
    assert!(
        built_warn
            .diagnostics
            .iter()
            .any(|d| d.kind == AgentSessionRuntimeDiagnosticKind::Warning)
    );
    drop(built_warn);

    let built_err = build_session_options(
        &parse_args(&["--provider", "nonexistent-provider", "--model", "nope"]),
        &[],
        false,
        &runtime,
        &settings_empty,
        crate::core::runtime_terminal::RuntimeLifecycle::new(),
    );
    assert!(
        built_err
            .diagnostics
            .iter()
            .any(|d| d.kind == AgentSessionRuntimeDiagnosticKind::Error)
    );
    drop(built_err);

    let mut saved_global = Settings::new();
    saved_global.insert(
        "defaultProvider".to_owned(),
        serde_json::Value::String("openai".to_owned()),
    );
    saved_global.insert(
        "defaultModel".to_owned(),
        serde_json::Value::String("m2".to_owned()),
    );
    let settings_saved =
        SettingsManager::in_memory(&saved_global, SettingsManagerCreateOptions::default());
    let scoped = vec![
        ScopedModel {
            model: sample_model("openai", "m1", true),
            thinking_level: Some(ThinkingLevel::Low),
        },
        ScopedModel {
            model: sample_model("openai", "m2", true),
            thinking_level: Some(ThinkingLevel::Medium),
        },
    ];
    let built_saved = build_session_options(
        &parse_args::<&str>(&[]),
        &scoped,
        false,
        &runtime,
        &settings_saved,
        crate::core::runtime_terminal::RuntimeLifecycle::new(),
    );
    assert_eq!(
        built_saved.options.model.as_ref().map(|m| m.id.as_str()),
        Some("m2")
    );
    assert_eq!(
        built_saved.options.thinking_level,
        Some(ThinkingLevel::Medium)
    );
}

#[tokio::test]
async fn auth_command_dispatch_covers_help_errors_print_and_check_paths() {
    let dir = tempfile::tempdir().unwrap();
    let agent_dir = dir.path().join("agent");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::write(
        agent_dir.join("auth.json"),
        json!({ "openai": { "type": "api_key", "key": "sk-unit-check" } }).to_string(),
    )
    .unwrap();
    let agent_dir_str = agent_dir.display().to_string();

    let env: crate::package_manager_cli::EnvLookupProvider = Arc::new(move || {
        let agent_dir_str = agent_dir_str.clone();
        Box::new(move |key| (key == "PI_CODING_AGENT_DIR").then(|| agent_dir_str.clone()))
    });
    let to_args = |items: &[&str]| items.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();

    assert_eq!(
        run_auth_command(&to_args(&["auth", "--help"]), &env).await,
        Some(0)
    );
    assert_eq!(run_auth_command(&to_args(&["--version"]), &env).await, None);
    assert_eq!(
        run_auth_command(&to_args(&["auth", "unknown-sub"]), &env).await,
        Some(1)
    );
    assert_eq!(
        run_auth_command(&to_args(&["auth", "check", "--bogus-flag"]), &env).await,
        Some(1)
    );
    assert_eq!(
        run_auth_command(&to_args(&["auth", "check", "-z"]), &env).await,
        Some(2)
    );
    assert_eq!(
        run_auth_command(&to_args(&["auth", "print-api-key", "-z"]), &env).await,
        Some(1)
    );
    assert_eq!(
        run_auth_command(&to_args(&["auth", "check"]), &env).await,
        Some(2)
    );
    assert_eq!(
        run_auth_command(
            &to_args(&[
                "auth",
                "check",
                "--provider",
                "openai",
                "--no-refresh",
                "--credentials",
                "--json"
            ]),
            &env
        )
        .await,
        Some(0)
    );
    assert_eq!(
        run_auth_command(
            &to_args(&["auth", "check", "--provider", "anthropic", "--no-refresh"]),
            &env
        )
        .await,
        Some(1)
    );
    assert_eq!(
        run_auth_command(
            &to_args(&["auth", "print-api-key", "--provider", "openai"]),
            &env
        )
        .await,
        Some(0)
    );
    assert_eq!(
        run_auth_command(
            &to_args(&["auth", "print-bearer-token", "--provider", "anthropic"]),
            &env
        )
        .await,
        Some(1)
    );

    std::fs::write(agent_dir.join("auth.json"), "{broken-json").unwrap();
    assert_eq!(
        run_auth_command(
            &to_args(&["auth", "check", "--provider", "openai", "--no-refresh"]),
            &env
        )
        .await,
        Some(2)
    );
}

#[tokio::test]
async fn session_manager_error_paths_and_entry_helpers_cover_remaining_branches() {
    let token = timeout_token(5);
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    assert!(token.is_cancelled());

    let offline_env = build_env_provider(true);
    assert_eq!((offline_env)()("PI_OFFLINE").as_deref(), Some("1"));
    assert_eq!(
        (offline_env)()("PI_SKIP_VERSION_CHECK").as_deref(),
        Some("1")
    );
    let _ = (offline_env)()("PATH");
    let online_env = build_env_provider(false);
    let _ = (online_env)()("PATH");

    report_diagnostics(&[
        AgentSessionRuntimeDiagnostic {
            kind: AgentSessionRuntimeDiagnosticKind::Error,
            message: "err".to_owned(),
        },
        AgentSessionRuntimeDiagnostic {
            kind: AgentSessionRuntimeDiagnosticKind::Warning,
            message: "warn".to_owned(),
        },
        AgentSessionRuntimeDiagnostic {
            kind: AgentSessionRuntimeDiagnosticKind::Info,
            message: "info".to_owned(),
        },
    ]);

    let dir = tempfile::tempdir().unwrap();
    let proj_a = dir.path().join("proj-a");
    let proj_b = dir.path().join("proj-b");
    let sdir = dir.path().join("sessions");
    std::fs::create_dir_all(&proj_a).unwrap();
    std::fs::create_dir_all(&proj_b).unwrap();
    std::fs::create_dir_all(&sdir).unwrap();
    let cwd_a = proj_a.display().to_string();
    let cwd_b = proj_b.display().to_string();
    let sdir_str = sdir.display().to_string();
    let settings =
        SettingsManager::in_memory(&Settings::new(), SettingsManagerCreateOptions::default());
    let _global = seed_flushed_session(&cwd_b, &sdir_str, "global-only", "Global");

    assert!(matches!(
        create_session_manager(
            &parse_args(&["--session", "global-only"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Exit(0)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--no-session", "--session-id", "bad/id"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--fork", "./does-not-exist.jsonl"]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--session", &format!("{sdir_str}/")]),
            &cwd_a,
            Some(&sdir_str),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args(&["--continue"]),
            &cwd_a,
            Some("file://remote-host/bad"),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
    assert!(matches!(
        create_session_manager(
            &parse_args::<&str>(&[]),
            &cwd_a,
            Some("file://remote-host/bad"),
            &settings,
        )
        .await,
        SessionSelection::Exit(1)
    ));
}

#[tokio::test]
async fn entry_deprecation_extension_flags_themes_and_runtime_factory_work() {
    show_deprecation_warnings(&[]).await;
    show_deprecation_warnings(&["legacy hook dir".to_owned()]).await;

    let dir = tempfile::tempdir().unwrap();
    let project_dir = dir.path().join("project");
    let agent_dir = dir.path().join("agent");
    std::fs::create_dir_all(project_dir.join(".pi")).unwrap();
    std::fs::write(project_dir.join(".pi/settings.json"), "{}").unwrap();
    std::fs::create_dir_all(&agent_dir).unwrap();

    let theme_path = dir.path().join("demo.json");
    std::fs::write(
        &theme_path,
        include_str!("../../modes/interactive/theme/dark.json"),
    )
    .unwrap();

    let env_pairs = vec![
        (
            "PI_CODING_AGENT_DIR".to_owned(),
            agent_dir.display().to_string(),
        ),
        ("PI_OFFLINE".to_owned(), "1".to_owned()),
    ];
    let effective_env: crate::package_manager_cli::EnvLookupProvider = Arc::new(move || {
        let pairs = env_pairs.clone();
        Box::new(move |key| {
            pairs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.clone())
        })
    });

    let flag_ext = InlineExtension {
        name: Some("flag-and-trust".to_owned()),
        hidden: false,
        factory: Arc::new(|api: Arc<ExtensionApi>| {
            Box::pin(async move {
                api.register_flag(
                    "custom-cli-flag".to_owned(),
                    Some("custom flag".to_owned()),
                    crate::extensions::runtime::FlagType::Boolean,
                    None,
                )?;
                api.on(
                    "project_trust",
                    Arc::new(|_ev, _ctx| {
                        Box::pin(async {
                            HandlerResult::ProjectTrust(ProjectTrustResult {
                                trusted: Some(ProjectTrustDecision::Yes),
                                remember: Some(false),
                            })
                        })
                    }),
                )?;
                Ok(())
            })
        }),
    };
    let failing_ext = InlineExtension {
        name: Some("failing-ext".to_owned()),
        hidden: false,
        factory: Arc::new(|_api: Arc<ExtensionApi>| {
            Box::pin(async { Err("factory-load-boom".to_owned()) })
        }),
    };

    let startup_settings = Arc::new(SettingsManager::<
        crate::settings_manager::FileSettingsStorage,
    >::create(
        &project_dir.display().to_string(),
        &agent_dir.display().to_string(),
        SettingsManagerCreateOptions::default(),
    ));
    let factory = build_runtime_factory(RuntimeFactoryConfig {
        parsed: Arc::new(parse_args(&[
            "--no-session",
            "--offline",
            "--models",
            "openai/*",
            "--theme",
            &theme_path.display().to_string(),
        ])),
        startup_settings_manager: startup_settings,
        trust_store: Arc::new(ProjectTrustStore::new(&agent_dir.display().to_string())),
        project_trust_by_cwd: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        extension_factories: vec![flag_ext, failing_ext],
        effective_env,
        offline_mode: true,
        trust_prompt_mode: AppMode::Print,
        app_mode: AppMode::Print,
        resolved_extension_paths: Vec::new(),
        resolved_skill_paths: Vec::new(),
        resolved_prompt_template_paths: Vec::new(),
        resolved_theme_paths: vec![theme_path.display().to_string()],
    });

    let sm =
        SessionManager::in_memory(Some(&project_dir.display().to_string()), None, None).unwrap();
    let runtime = crate::core::agent_session_runtime::create_agent_session_runtime(
        factory,
        crate::core::agent_session_runtime::CreateAgentSessionRuntimeOptions {
            lifecycle: crate::core::runtime_terminal::RuntimeLifecycle::new(),
            cwd: project_dir.display().to_string(),
            agent_dir: agent_dir.display().to_string(),
            session_manager: sm,
            session_start_event: None,
            project_trust_context: None,
        },
    )
    .await
    .unwrap();

    let flags = collect_extension_flags(&runtime.services().resource_loader);
    assert!(flags.iter().any(|f| f.name == "custom-cli-flag"));
    let themes = load_registered_themes(&runtime.services().resource_loader);
    assert!(!themes.is_empty());
    assert!(
        runtime
            .diagnostics()
            .iter()
            .any(|d| d.message.contains("factory-load-boom"))
    );
    drop(runtime);
}
