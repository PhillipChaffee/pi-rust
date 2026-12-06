use std::sync::Mutex;

use super::*;
use crate::extensions::host::UiCallHandler;
use crate::settings_manager::{Settings, SettingsManagerCreateOptions};

#[derive(Debug, PartialEq, Eq)]
enum Prompt {
    Select(String, Vec<String>),
    Input(String, Option<String>),
}

#[derive(Debug, Default)]
struct Prompts {
    calls: Mutex<Vec<Prompt>>,
    answer: Option<String>,
}

impl StartupPrompts for Prompts {
    fn select<'a>(
        &'a self,
        title: &'a str,
        options: Vec<String>,
    ) -> LocalBoxFuture<'a, Option<String>> {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(Prompt::Select(title.to_string(), options));
        Box::pin(async { self.answer.clone() })
    }

    fn input<'a>(
        &'a self,
        title: &'a str,
        placeholder: Option<&'a str>,
    ) -> LocalBoxFuture<'a, Option<String>> {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(Prompt::Input(
                title.to_string(),
                placeholder.map(str::to_string),
            ));
        Box::pin(async { self.answer.clone() })
    }
}

fn context(mode: AppMode, has_ui: bool) -> ProjectTrustContext {
    create_project_trust_context(
        "/project".to_string(),
        mode,
        Arc::new(SettingsManager::in_memory(
            &Settings::new(),
            SettingsManagerCreateOptions::default(),
        )),
        has_ui,
    )
}

#[tokio::test]
async fn mode_and_capability_gate_every_prompt_independently() {
    for mode in [
        AppMode::Interactive,
        AppMode::Print,
        AppMode::Json,
        AppMode::Rpc,
    ] {
        for has_ui in [false, true] {
            let mut context = context(mode, has_ui);
            let prompts = Arc::new(Prompts {
                answer: Some("Yes".to_string()),
                ..Prompts::default()
            });
            context.ui = prompts.clone();
            assert_eq!(context.cwd, "/project");
            assert_eq!(ProjectTrustSelector::has_ui(&context), has_ui);
            let interactive = mode == AppMode::Interactive && has_ui;
            assert_eq!(
                context.select("Pick", vec!["Yes".to_string()]).await,
                interactive.then(|| "Yes".to_string())
            );
            assert_eq!(context.confirm("Trust", "Allow?").await, interactive);
            assert_eq!(
                context.input("Name", Some("hint")).await,
                interactive.then(|| "Yes".to_string())
            );
            let calls = prompts
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if interactive {
                assert_eq!(
                    *calls,
                    vec![
                        Prompt::Select("Pick".to_string(), vec!["Yes".to_string()]),
                        Prompt::Select(
                            "Trust\nAllow?".to_string(),
                            vec!["Yes".to_string(), "No".to_string()]
                        ),
                        Prompt::Input("Name".to_string(), Some("hint".to_string())),
                    ]
                );
            } else {
                assert!(calls.is_empty());
            }
            drop(calls);
        }
    }
}

#[tokio::test]
async fn cancelled_prompts_and_no_confirmation_refuse() {
    for answer in [None, Some("No".to_string())] {
        let mut context = context(AppMode::Interactive, true);
        context.ui = Arc::new(Prompts {
            answer: answer.clone(),
            ..Prompts::default()
        });
        assert!(!context.confirm("Trust", "Allow?").await);
        assert_eq!(context.select("Pick", Vec::new()).await, answer);
        assert_eq!(context.input("Name", None).await, answer);
    }
}

#[tokio::test]
async fn ui_calls_preserve_prompt_arguments_and_json_answers() {
    use serde_json::json;

    for answer in [Some("Yes"), Some("No"), None] {
        let mut context = context(AppMode::Interactive, true);
        let prompts = Arc::new(Prompts {
            answer: answer.map(str::to_string),
            ..Prompts::default()
        });
        context.ui = prompts.clone();
        assert_eq!(
            UiCallHandler::call(
                &context,
                "confirm",
                Some(json!({"title": "Trust", "message": "Allow?"})),
            )
            .await,
            Ok(json!(answer == Some("Yes")))
        );
        assert_eq!(
            *prompts
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![Prompt::Select(
                "Trust\nAllow?".to_string(),
                vec!["Yes".to_string(), "No".to_string()]
            )]
        );
    }

    for answer in [Some("Allow once"), Some(""), None] {
        let mut context = context(AppMode::Interactive, true);
        let prompts = Arc::new(Prompts {
            answer: answer.map(str::to_string),
            ..Prompts::default()
        });
        context.ui = prompts.clone();
        assert_eq!(
            UiCallHandler::call(
                &context,
                "select",
                Some(json!({"title": "Pick", "options": ["Allow once", "Deny"]})),
            )
            .await,
            Ok(json!(answer))
        );
        for placeholder in [Some("hint"), None] {
            assert_eq!(
                UiCallHandler::call(
                    &context,
                    "input",
                    Some(json!({"title": "Name", "placeholder": placeholder})),
                )
                .await,
                Ok(json!(answer))
            );
        }
        assert_eq!(
            *prompts
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![
                Prompt::Select(
                    "Pick".to_string(),
                    vec!["Allow once".to_string(), "Deny".to_string()]
                ),
                Prompt::Input("Name".to_string(), Some("hint".to_string())),
                Prompt::Input("Name".to_string(), None),
            ]
        );
    }
}

#[tokio::test]
async fn ui_calls_without_interactive_ui_return_refusal_without_prompting() {
    use serde_json::json;

    for (mode, has_ui) in [
        (AppMode::Interactive, false),
        (AppMode::Print, true),
        (AppMode::Json, true),
        (AppMode::Rpc, true),
    ] {
        let mut context = context(mode, has_ui);
        let prompts = Arc::new(Prompts {
            answer: Some("Yes".to_string()),
            ..Prompts::default()
        });
        context.ui = prompts.clone();
        for (method, params, expected) in [
            (
                "confirm",
                json!({"title": "Trust", "message": "Allow?"}),
                json!(false),
            ),
            (
                "select",
                json!({"title": "Pick", "options": ["Yes"]}),
                json!(null),
            ),
            ("input", json!({"title": "Name"}), json!(null)),
        ] {
            assert_eq!(
                UiCallHandler::call(&context, method, Some(params)).await,
                Ok(expected)
            );
        }
        assert!(
            prompts
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );
    }
}

#[tokio::test]
async fn ui_calls_reject_malformed_params_and_unknown_methods_without_prompting() {
    use serde_json::json;

    let mut context = context(AppMode::Interactive, true);
    let prompts = Arc::new(Prompts::default());
    context.ui = prompts.clone();
    for (method, params) in [
        ("confirm", None),
        ("confirm", Some(json!({"title": 7, "message": "Allow?"}))),
        ("confirm", Some(json!({"title": "Trust"}))),
        ("confirm", Some(json!({"title": "Trust", "message": false}))),
        ("select", Some(json!({"title": "Pick"}))),
        ("select", Some(json!({"title": "Pick", "options": "Yes"}))),
        ("select", Some(json!({"title": "Pick", "options": [7]}))),
        ("select", Some(json!({"options": ["Yes"]}))),
        ("input", None),
        ("input", Some(json!({"title": false}))),
    ] {
        let result = UiCallHandler::call(&context, method, params).await;
        assert!(
            matches!(result, Err(ref error) if error.code() == "invalid_params"),
            "{method}: {result:?}"
        );
    }
    assert_eq!(
        UiCallHandler::call(&context, "missing", None).await,
        Err(crate::extensions::host::HostCallError::unknown_method(
            "missing"
        ))
    );
    assert!(
        prompts
            .calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    );
}

#[tokio::test]
async fn resolver_uses_the_same_gate_and_prompt_adapter() {
    let mut context = context(AppMode::Interactive, true);
    let prompts = Arc::new(Prompts {
        answer: Some("Allow".to_string()),
        ..Prompts::default()
    });
    context.ui = prompts.clone();
    assert_eq!(
        ProjectTrustSelector::select(&context, "Trust".to_string(), vec!["Allow".to_string()])
            .await,
        Some("Allow".to_string())
    );
    assert_eq!(
        *prompts
            .calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![Prompt::Select(
            "Trust".to_string(),
            vec!["Allow".to_string()]
        )]
    );
    context.has_ui = false;
    assert_eq!(
        ProjectTrustSelector::select(&context, "Trust".to_string(), Vec::new()).await,
        None
    );
}

#[test]
fn notification_policy_ignores_capability_but_respects_mode() {
    for (mode, reported) in [
        (AppMode::Interactive, ProjectTrustMode::Tui),
        (AppMode::Print, ProjectTrustMode::Print),
        (AppMode::Json, ProjectTrustMode::Json),
        (AppMode::Rpc, ProjectTrustMode::Rpc),
    ] {
        for has_ui in [false, true] {
            let context = context(mode, has_ui);
            assert_eq!(context.mode, reported);
            for (kind, code) in [
                (TrustNotification::default(), 36),
                (TrustNotification::Warning, 33),
                (TrustNotification::Error, 31),
            ] {
                for color in [false, true] {
                    let mut output = Vec::new();
                    assert!(
                        context
                            .notify_to("message", kind, &mut output, color)
                            .is_ok()
                    );
                    let expected = if mode == AppMode::Interactive {
                        String::new()
                    } else if color {
                        format!("\x1b[{code}mmessage\x1b[39m\n")
                    } else {
                        "message\n".to_string()
                    };
                    assert_eq!(output, expected.as_bytes());
                }
            }
        }
    }
}

#[test]
fn interactive_notifications_remain_silent_through_the_public_adapter() {
    let context = context(AppMode::Interactive, false);
    context.notify("not a text-mode notification", TrustNotification::Error);
    let diagnostic = format!("{context:?}");
    assert!(diagnostic.contains("cwd: \"/project\""));
    assert!(diagnostic.contains("mode: Tui"));
    assert!(diagnostic.contains("has_ui: false"));
}

fn build_trust_extension_load_result(
    decision: Option<crate::extensions::results::ProjectTrustResult>,
) -> ExtensionLoadResult {
    use crate::core::event_bus::EventBus;
    use crate::extensions::api::{ExtensionApi, ExtensionRuntime};
    use crate::extensions::results::HandlerResult;
    use crate::extensions::runtime::Extension;
    use crate::resource_loader::ExtensionEntry;
    use crate::source_info::{SyntheticSourceOptions, create_synthetic_source_info};

    let ext = Arc::new(Extension::new(
        "trust-ext".to_owned(),
        "trust-ext".to_owned(),
        false,
        create_synthetic_source_info("trust-ext", &SyntheticSourceOptions::default()),
    ));
    let api = ExtensionApi::new(
        Arc::clone(&ext),
        ExtensionRuntime::new(),
        EventBus::default(),
        "/project".to_owned(),
    );
    let registered = api.on(
        "project_trust",
        Arc::new(move |_event, _ctx| {
            let decision = decision.clone();
            Box::pin(
                async move { decision.map_or(HandlerResult::None, HandlerResult::ProjectTrust) },
            )
        }),
    );
    assert!(registered.is_ok());
    ExtensionLoadResult {
        extensions: vec![ExtensionEntry {
            path: "trust-ext".to_owned(),
            resolved_path: "trust-ext".to_owned(),
            hidden: false,
            source_info: None,
            record: Some(ext),
        }],
        errors: Vec::new(),
        runtime: ExtensionRuntime::new(),
    }
}

#[tokio::test]
async fn loaded_extension_trust_gate_handles_decisions_modes_and_injected_runtime() {
    use crate::extensions::api::ExtensionRuntime;
    use crate::extensions::results::{ProjectTrustDecision, ProjectTrustResult};

    let model_runtime = ModelRuntime::create(CreateModelRuntimeOptions {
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
    .await;
    assert!(model_runtime.is_ok());
    let Ok(model_runtime) = model_runtime else {
        return;
    };

    for (mode, has_ui) in [
        (AppMode::Interactive, true),
        (AppMode::Print, false),
        (AppMode::Json, false),
        (AppMode::Rpc, false),
    ] {
        let trust_ctx = Arc::new(context(mode, has_ui));
        let empty_gate = LoadedExtensionTrustGate::new(
            &ExtensionLoadResult {
                extensions: Vec::new(),
                errors: Vec::new(),
                runtime: ExtensionRuntime::new(),
            },
            &trust_ctx,
            None,
        );
        assert!(format!("{empty_gate:?}").contains("LoadedExtensionTrustGate"));
        let (outcome, errs) = empty_gate
            .emit_project_trust(&ExtensionTrustEvent {
                cwd: "/project".to_owned(),
            })
            .await;
        assert!(outcome.is_none());
        assert!(errs.is_empty());
    }

    let trust_ctx = Arc::new(context(AppMode::Interactive, true));
    let no_gate = LoadedExtensionTrustGate::new(
        &build_trust_extension_load_result(Some(ProjectTrustResult {
            trusted: Some(ProjectTrustDecision::No),
            remember: Some(true),
        })),
        &trust_ctx,
        Some(model_runtime.clone()),
    );
    let (no_outcome, no_errs) = no_gate
        .emit_project_trust(&ExtensionTrustEvent {
            cwd: "/project".to_owned(),
        })
        .await;
    assert!(matches!(
        no_outcome,
        Some(ExtensionTrustOutcome {
            trusted_is_yes: false,
            remember: true,
        })
    ));
    assert!(no_errs.is_empty());

    let undecided_gate = LoadedExtensionTrustGate::new(
        &build_trust_extension_load_result(Some(ProjectTrustResult {
            trusted: Some(ProjectTrustDecision::Undecided),
            remember: None,
        })),
        &trust_ctx,
        None,
    );
    let (undecided, _) = undecided_gate
        .emit_project_trust(&ExtensionTrustEvent {
            cwd: "/project".to_owned(),
        })
        .await;
    assert!(undecided.is_none());

    let fallthrough_gate = LoadedExtensionTrustGate::new(
        &build_trust_extension_load_result(None),
        &trust_ctx,
        Some(model_runtime),
    );
    let (fallthrough, errs) = fallthrough_gate
        .emit_project_trust(&ExtensionTrustEvent {
            cwd: "/project".to_owned(),
        })
        .await;
    assert!(fallthrough.is_none());
    assert!(errs.is_empty());
}
