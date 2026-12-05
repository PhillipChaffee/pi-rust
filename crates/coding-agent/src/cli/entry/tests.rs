//! Unit tests for CLI entry dispatch helpers, trust adapter, theme validation,
//! and session/option projection.

#![expect(
    clippy::unwrap_used,
    reason = "unit tests unwrap fixture setup and JSON assertions directly"
)]

use std::sync::Arc;

use pi_agent_core::types::ThinkingLevel;
use pi_ai::auth::types::AuthType;
use pi_ai::types::{Api, Model, ModelCost, ProviderId};
use serde_json::json;

use super::auth::{args_to_auth_command_args, format_auth_check_output};
use super::runtime_factory::{ordered_extension_flag_values, validated_theme_load_fn};
use super::session::{
    ResolvedSession, build_session_options, resolve_session_path, validate_fork_flags,
    validate_session_id_flags,
};
use super::{
    deduplicate_runtime_diagnostics, is_plain_runtime_metadata_command, is_truthy_env_flag,
    map_settings_diagnostics, resolve_app_mode, to_print_output_mode,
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

    let mut exact = SessionManager::create(
        &cwd_a,
        Some(&sdir),
        Some(SessionNewOptions {
            id: Some("abc".to_owned()),
            parent_session: None,
        }),
    )
    .unwrap();
    exact.append_session_info("exact").unwrap();
    let exact_path = exact.session_file().unwrap().to_owned();

    let mut prefixed = SessionManager::create(
        &cwd_a,
        Some(&sdir),
        Some(SessionNewOptions {
            id: Some("abcdef".to_owned()),
            parent_session: None,
        }),
    )
    .unwrap();
    prefixed.append_session_info("prefixed").unwrap();
    let prefixed_path = prefixed.session_file().unwrap().to_owned();

    let mut remote = SessionManager::create(
        &cwd_b,
        Some(&sdir),
        Some(SessionNewOptions {
            id: Some("remote-99".to_owned()),
            parent_session: None,
        }),
    )
    .unwrap();
    remote.append_session_info("remote").unwrap();
    let remote_path = remote.session_file().unwrap().to_owned();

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
    let built = build_session_options(&parsed, &scoped, false, &runtime, &settings);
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

    let explicit_thinking = parse_args(&["--thinking", "high", "--no-tools"]);
    let built = build_session_options(&explicit_thinking, &scoped, false, &runtime, &settings);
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
