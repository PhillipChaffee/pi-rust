use std::sync::Mutex;

use super::*;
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
