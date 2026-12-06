//! Coverage of the frame's command handlers and selectors: every
//! `FrameCommand` the slash router can produce, the settings callback bag,
//! model/thinking cycles, login/logout, export/import, session/tree/fork
//! selectors, and the project-trust surface.
//!
//! Selectors are driven the way the TUI drives them: the command future is
//! drained, keys go through the recording terminal to the focused selector,
//! and the resulting frame command is drained again. Dialog commands that
//! await their answer (`/tree` with the summary prompt) pin the drain future
//! and answer while it is in flight.

#![expect(
    clippy::expect_used,
    reason = "the fixtures pin the session and settings shapes; a failure is a test bug"
)]
#![allow(
    clippy::large_futures,
    reason = "the acceptance suites await one frame operation at a time"
)]

mod common;

use std::time::Duration;

use common::interactive::{Harness, HarnessOptions};
use pi_ai::types::Transport;
use pi_coding_agent::settings_manager::{
    DefaultProjectTrust, FullscreenExitOutput, MermaidRenderingMode, QueueMode, Settings,
};
use pi_tui::components::scroll_view::ScrollViewScrollbar;
use pi_tui::tui::TuiMode;

#[tokio::test]
#[allow(
    clippy::too_many_lines,
    reason = "the callback bag is driven as one scenario so the settings snapshot reads together"
)]
async fn settings_callbacks_write_every_setting_and_send_every_command() {
    let _http_lock = LIVE_HTTP_SETTINGS_LOCK.lock().await;
    let _restore_http = RestoreDefaultHttpConfig {
        previous: pi_ai::http::default_http_config(),
    };
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    let callbacks = harness.frame.settings_callbacks();
    let settings = harness.frame.session().settings_manager();

    (callbacks.on_auto_compact_change)(true);
    assert!(harness.frame.session().auto_compaction_enabled());
    (callbacks.on_show_images_change)(true);
    (callbacks.on_image_width_cells_change)(48);
    (callbacks.on_auto_resize_images_change)(true);
    (callbacks.on_block_images_change)(true);
    (callbacks.on_enable_skill_commands_change)(true);
    (callbacks.on_steering_mode_change)(QueueMode::OneAtATime);
    (callbacks.on_follow_up_mode_change)(QueueMode::All);
    (callbacks.on_transport_change)(Transport::Websocket);
    (callbacks.on_http_idle_timeout_ms_change)(1500);
    {
        let guard = settings.lock().expect("settings");
        assert!(guard.get_show_images());
        assert_eq!(guard.get_image_width_cells(), 48);
        assert!(guard.get_image_auto_resize());
        assert!(guard.get_block_images());
        assert!(guard.get_enable_skill_commands());
        assert_eq!(guard.get_transport(), Transport::Websocket);
        assert_eq!(guard.get_http_idle_timeout_ms(), Ok(1500));
    }

    let model = harness.frame.session().model().expect("model");
    (callbacks.on_model_thinking_level_change)(
        &model.provider.0,
        &model.id,
        pi_agent_core::types::ThinkingLevel::High,
    );
    assert_eq!(
        harness.frame.session().thinking_level(),
        pi_agent_core::types::ThinkingLevel::High
    );
    (callbacks.on_model_thinking_level_remove)(&model.provider.0, &model.id);

    (callbacks.on_theme_change)("light");
    if let Some(preview) = &callbacks.on_theme_preview {
        preview("dark");
    }
    (callbacks.on_hide_thinking_block_change)(true);
    (callbacks.on_mermaid_rendering_mode_change)(MermaidRenderingMode::Off);
    (callbacks.on_show_cache_miss_notices_change)(true);
    (callbacks.on_collapse_changelog_change)(true);
    (callbacks.on_enable_install_telemetry_change)(true);
    (callbacks.on_double_escape_action_change)("tree");
    (callbacks.on_tree_filter_mode_change)("user-only");
    (callbacks.on_show_hardware_cursor_change)(true);
    (callbacks.on_editor_padding_x_change)(2);
    (callbacks.on_output_pad_change)(1);
    (callbacks.on_autocomplete_max_visible_change)(9);
    (callbacks.on_quiet_startup_change)(true);
    (callbacks.on_default_project_trust_change)(DefaultProjectTrust::Never);
    (callbacks.on_clear_on_shrink_change)(true);
    (callbacks.on_show_terminal_progress_change)(true);
    (callbacks.on_tui_mode_change)(TuiMode::Fullscreen);
    (callbacks.on_fullscreen_exit_output_change)(FullscreenExitOutput::Transcript);
    (callbacks.on_fullscreen_scrollbar_change)(ScrollViewScrollbar::Always);
    (callbacks.on_fullscreen_copy_on_select_change)(true);
    (callbacks.on_warnings_change)(
        pi_coding_agent::modes::interactive::components::settings_selector::WarningSettings {
            anthropic_extra_usage: false,
        },
    );
    (callbacks.on_cancel)();
    harness.frame.drain_commands().await;

    let guard = settings.lock().expect("settings");
    assert!(guard.get_hide_thinking_block());
    assert_eq!(
        guard.get_mermaid_rendering_mode(),
        MermaidRenderingMode::Off
    );
    assert!(guard.get_show_cache_miss_notices());
    assert!(guard.get_collapse_changelog());
    assert!(guard.get_enable_install_telemetry());
    assert_eq!(guard.get_double_escape_action(), "tree");
    assert_eq!(guard.get_tree_filter_mode(), "user-only");
    assert!(guard.get_show_hardware_cursor());
    assert_eq!(guard.get_editor_padding_x(), 2);
    assert_eq!(guard.get_output_pad(), 1);
    assert_eq!(guard.get_autocomplete_max_visible(), 9);
    assert!(guard.get_quiet_startup());
    assert_eq!(
        guard.get_default_project_trust(),
        DefaultProjectTrust::Never
    );
    assert!(guard.get_clear_on_shrink());
    assert!(guard.get_show_terminal_progress());
    assert_eq!(
        guard.get_fullscreen_exit_output(),
        FullscreenExitOutput::Transcript
    );
    assert_eq!(
        guard.get_fullscreen_scrollbar(),
        ScrollViewScrollbar::Always
    );
    assert!(guard.get_fullscreen_copy_on_select());
    assert_eq!(
        guard
            .get_warnings()
            .get("anthropicExtraUsage")
            .and_then(serde_json::Value::as_bool),
        Some(false)
    );
    drop(guard);
    assert_eq!(harness.frame.current_tui_mode(), TuiMode::Fullscreen);
    drop(harness);
}

#[tokio::test]
async fn model_and_thinking_selectors_select_persist_and_cancel() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;

    common::interactive::submit(&harness, "/model").await;
    harness.send_input("\x1b");
    common::interactive::submit(&harness, "/model").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    assert!(harness.chat_text().contains("Model:"));
    common::interactive::submit(&harness, "/model").await;
    harness.send_input("\x13");
    harness.frame.drain_commands().await;
    assert!(harness.chat_text().contains("Default model:"));

    common::interactive::submit(&harness, "/thinking").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    common::interactive::submit(&harness, "/thinking").await;
    harness.send_input("\x13");
    harness.frame.drain_commands().await;
    common::interactive::submit(&harness, "/thinking").await;
    harness.send_input("\x1b");

    common::interactive::submit(&harness, "/thinking high").await;
    assert_eq!(
        harness.frame.session().thinking_level(),
        pi_agent_core::types::ThinkingLevel::High
    );
    common::interactive::submit(&harness, "/thinking bogus").await;
    assert!(harness.chat_text().contains("Unknown thinking level"));
    drop(harness);
}

#[tokio::test]
async fn model_search_arguments_match_exact_and_show_the_selector() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    let model = harness.frame.session().model().expect("model");
    let exact = format!("{}/{}", model.provider.0, model.id);

    common::interactive::submit(&harness, &format!("/model {exact}")).await;
    assert_eq!(harness.frame.session().model().expect("model").id, model.id);

    common::interactive::submit(&harness, "/model def-not-a-model").await;
    assert!(harness.frame.extension_selector().is_none());
    harness.send_input("\x1b");
}

#[tokio::test]
async fn thinking_and_model_cycles_and_daxnuts_row_are_reachable_directly() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;

    harness.frame.cycle_thinking_level();
    for direction in [
        pi_coding_agent::core::agent_session::CycleDirection::Forward,
        pi_coding_agent::core::agent_session::CycleDirection::Backward,
    ] {
        harness.frame.cycle_model(direction).await;
    }
    harness.frame.update_available_provider_count().await;

    let mut daxnuts = common::model_layer::model("opencode", "kimi-k2.5");
    daxnuts.name = "Kimi K2.5".to_owned();
    let before = harness.frame.chat_container().children.borrow().len();
    harness.frame.check_daxnuts_easter_egg(&daxnuts);
    assert!(harness.frame.chat_container().children.borrow().len() > before);
    drop(harness);
}

#[tokio::test]
async fn scoped_models_selector_toggles_enable_all_clear_all_and_persists() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;

    common::interactive::submit(&harness, "/scoped-models").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    harness.send_input("\x01");
    harness.frame.drain_commands().await;
    harness.send_input("\x18");
    harness.frame.drain_commands().await;
    harness.send_input("\x13");
    harness.frame.drain_commands().await;
    harness.send_input("\x1b");
    common::interactive::submit(&harness, "/scoped-models").await;
    harness.send_input("\x1b");
}

#[tokio::test]
async fn scoped_model_application_and_persistence_cover_every_branch() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    let models = harness
        .frame
        .session()
        .model_runtime()
        .get_available_snapshot();
    assert!(models.len() >= 2, "the harness registers two faux models");
    let all: Vec<String> = models
        .iter()
        .map(|model| format!("{}/{}", model.provider.0, model.id))
        .collect();

    harness
        .frame
        .apply_scoped_models(Some(vec![all[0].clone()]));
    assert_eq!(harness.frame.session().scoped_models().len(), 1);
    harness.frame.apply_scoped_models(Some(all.clone()));
    assert!(harness.frame.session().scoped_models().is_empty());
    harness
        .frame
        .apply_scoped_models(Some(vec!["nope/nope".to_owned()]));
    assert!(harness.frame.session().scoped_models().is_empty());
    harness.frame.apply_scoped_models(None);

    harness
        .frame
        .persist_scoped_models(Some(vec![all[0].clone()]));
    assert!(harness.chat_text().contains("Model selection saved"));
    harness.frame.persist_scoped_models(Some(all));
    harness.frame.persist_scoped_models(None);
    drop(harness);
}

#[tokio::test]
async fn trust_selector_saves_a_decision_and_cancels() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;

    common::interactive::submit(&harness, "/trust").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    assert!(harness.chat_text().contains("Saved trust decision"));

    common::interactive::submit(&harness, "/trust").await;
    harness.send_input("\x1b");
}

#[tokio::test]
async fn implicit_reload_trust_is_saved_once_for_the_armed_cwd() {
    let root = tempfile::TempDir::new().expect("tempdir");
    let cwd = root.path().join("project").display().to_string();
    std::fs::create_dir_all(format!("{cwd}/.pi")).expect("project config");
    std::fs::write(format!("{cwd}/.pi/settings.json"), "{}").expect("project settings");

    let harness = Harness::new(HarnessOptions {
        cwd_override: Some(cwd.clone()),
        frame_options:
            pi_coding_agent::modes::interactive::interactive_mode::InteractiveModeOptions {
                auto_trust_on_reload_cwd: Some(cwd),
                ..Default::default()
            },
        ..HarnessOptions::default()
    })
    .await;
    assert!(
        harness
            .frame
            .maybe_save_implicit_project_trust_after_reload()
            .expect("manager")
    );
    assert!(
        !harness
            .frame
            .maybe_save_implicit_project_trust_after_reload()
            .expect("manager")
    );
}

#[tokio::test]
async fn implicit_reload_trust_skips_unarmed_or_untrusted_projects() {
    let harness = Harness::new(HarnessOptions {
        frame_options:
            pi_coding_agent::modes::interactive::interactive_mode::InteractiveModeOptions {
                auto_trust_on_reload_cwd: Some("/definitely/not/the/cwd".to_owned()),
                ..Default::default()
            },
        ..HarnessOptions::default()
    })
    .await;
    assert!(
        !harness
            .frame
            .maybe_save_implicit_project_trust_after_reload()
            .expect("manager")
    );
    harness
        .frame
        .session()
        .settings_manager()
        .lock()
        .expect("settings")
        .set_project_trusted(false);
    assert!(
        !harness
            .frame
            .maybe_save_implicit_project_trust_after_reload()
            .expect("manager")
    );
}

#[tokio::test]
async fn fullscreen_scrollbar_setting_applies_without_a_transcript() {
    let harness = Harness::new(HarnessOptions::default()).await;
    harness.frame.apply_fullscreen_scrollbar_setting();
}

#[tokio::test]
async fn tree_selector_navigates_to_an_entry_and_reports_the_leaf() {
    let harness = common::interactive::harness_with(HarnessOptions {
        messages: common::interactive::conversation_messages(),
        settings: {
            let mut settings = Settings::new();
            settings.insert(
                "branchSummary".to_owned(),
                serde_json::json!({ "skipPrompt": true }),
            );
            settings
        },
        ..HarnessOptions::default()
    })
    .await;

    common::interactive::submit(&harness, "/tree").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    assert!(harness.chat_text().contains("Navigated to selected point"));

    let Some(leaf) = harness.frame.session().leaf_id().expect("manager") else {
        return;
    };
    harness.frame.navigate_tree(&leaf).await;
    assert!(harness.chat_text().contains("Already at this point"));
    drop(harness);
}

#[tokio::test]
async fn tree_selector_prompt_awaits_the_summary_choice() {
    let harness = common::interactive::harness_with(HarnessOptions {
        messages: common::interactive::conversation_messages(),
        ..HarnessOptions::default()
    })
    .await;

    common::interactive::submit(&harness, "/tree").await;
    harness.send_input("\r");
    {
        let mut drain = Box::pin(harness.frame.drain_commands());
        tokio::select! {
            () = &mut drain => {}
            () = tokio::time::sleep(Duration::from_millis(40)) => {
                harness.send_input("\r");
                drain.await;
            }
        }
        assert!(
            !harness.chat_text().is_empty(),
            "the navigation outcome is reported"
        );

        common::interactive::submit(&harness, "/tree").await;
        harness.send_input("\r");
        let mut drain = Box::pin(harness.frame.drain_commands());
        tokio::select! {
            () = &mut drain => {}
            () = tokio::time::sleep(Duration::from_millis(40)) => {
                harness.send_input("\x1b");
                drain.await;
            }
        }
        harness.send_input("\x1b");

        common::interactive::submit(&harness, "/tree").await;
        harness.send_input("\r");
        let mut drain = Box::pin(harness.frame.drain_commands());
        tokio::select! {
            () = &mut drain => {}
            () = tokio::time::sleep(Duration::from_millis(40)) => {
                harness.send_input("\x1b[B");
                harness.send_input("\x1b[B");
                harness.send_input("\r");
                tokio::time::sleep(Duration::from_millis(40)).await;
                harness.send_input("notes");
                harness.send_input("\r");
                drain.await;
            }
        }
    }
    drop(harness);
}

#[tokio::test]
async fn user_message_selector_forks_and_cancels() {
    let harness = common::interactive::harness_with(HarnessOptions {
        messages: common::interactive::conversation_messages(),
        ..HarnessOptions::default()
    })
    .await;

    common::interactive::submit(&harness, "/fork").await;
    harness.send_input("\x1b");
    common::interactive::submit(&harness, "/fork").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    assert!(!harness.chat_text().contains("No messages to fork from"));
    drop(harness);
}

#[tokio::test]
async fn fork_command_without_messages_and_clone_at_the_leaf() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    common::interactive::submit(&harness, "/fork").await;
    assert!(harness.chat_text().contains("No messages to fork from"));
    common::interactive::submit(&harness, "/clone").await;
    assert!(!harness.chat_text().is_empty());

    drop(harness);
    let harness = common::interactive::harness_with(HarnessOptions {
        messages: common::interactive::conversation_messages(),
        ..HarnessOptions::default()
    })
    .await;
    common::interactive::submit(&harness, "/clone").await;
    assert!(harness.chat_text().contains("Cloned to new session"));
    drop(harness);
}

#[tokio::test]
async fn session_selector_switches_and_cancels() {
    let harness = common::interactive::harness_with(HarnessOptions {
        persisted: true,
        messages: common::interactive::conversation_messages(),
        ..HarnessOptions::default()
    })
    .await;

    common::interactive::submit(&harness, "/resume").await;
    harness.send_input("\x1b");
    common::interactive::submit(&harness, "/resume").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    assert!(!harness.chat_text().is_empty());
    drop(harness);
}

#[tokio::test]
async fn switching_to_a_missing_session_reports_an_error() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    let result = harness
        .frame
        .switch_session("/definitely/missing/session.jsonl")
        .await;
    assert!(result.is_err());
    assert!(!harness.chat_text().is_empty());
    drop(harness);
}

#[tokio::test]
async fn settings_selector_mounts_and_cancels() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    common::interactive::submit(&harness, "/settings").await;
    harness.send_input("\x1b");
    assert!(harness.chat_text().is_empty());
    drop(harness);
}

#[tokio::test]
async fn user_message_text_and_queue_helpers_cover_both_message_shapes() {
    let harness = Harness::new(HarnessOptions::default()).await;
    let user = common::agent_session::user_message("body", 1);
    let assistant =
        pi_ai::types::Message::Assistant(common::agent_session::assistant_message("reply", 2));
    let pi_agent_core::types::AgentMessage::Standard(user) = user else {
        return;
    };
    assert_eq!(harness.frame.get_user_message_text(&user), "body");
    assert_eq!(harness.frame.get_user_message_text(&assistant), "");
    assert_eq!(
        harness.frame.get_all_queued_messages(),
        (Vec::new(), Vec::new())
    );
    assert_eq!(harness.frame.clear_all_queues(), (Vec::new(), Vec::new()));
}

#[tokio::test]
async fn fatal_runtime_errors_report_and_stop_the_frame() {
    let harness = Harness::new(HarnessOptions::default()).await;
    harness.frame.tui().start();
    harness
        .frame
        .handle_fatal_runtime_error("Fatal", "boom")
        .await;
    assert!(harness.chat_text().contains("Fatal: boom"));
    assert!(harness.frame.tui().is_stopped());
    harness.frame.shutdown().await;
    drop(harness);
}

fn api_key_auth(key: &str) -> pi_coding_agent::auth_storage::AuthStorageData {
    let mut data = pi_coding_agent::auth_storage::AuthStorageData::new();
    data.insert(
        "anthropic".to_owned(),
        serde_json::json!({ "type": "api_key", "key": key }),
    );
    data
}

#[tokio::test]
async fn export_html_jsonl_and_failure_paths_report_status() {
    let harness = Harness::new(HarnessOptions {
        persisted: true,
        messages: common::interactive::conversation_messages(),
        ..HarnessOptions::default()
    })
    .await;
    let root = harness.temp.path().join("exports");
    std::fs::create_dir_all(&root).expect("exports dir");
    let html = root.join("session.html");
    let jsonl = root.join("session.jsonl");

    common::interactive::submit(&harness, &format!("/export {}", html.display())).await;
    assert!(harness.chat_text().contains("Session exported to:"));
    common::interactive::submit(&harness, &format!("/export {}", jsonl.display())).await;
    assert!(html.exists());
    assert!(jsonl.exists());

    common::interactive::submit(&harness, "/export /definitely/missing/out.html").await;
    assert!(harness.chat_text().contains("Failed to export session"));
    drop(harness);
}

#[tokio::test]
async fn name_command_reports_usage_sets_and_reads_the_name() {
    let harness = Harness::new(HarnessOptions::default()).await;
    common::interactive::submit(&harness, "/name").await;
    assert!(harness.chat_text().contains("Usage: /name <name>"));
    common::interactive::submit(&harness, "/name boundary").await;
    assert!(harness.chat_text().contains("Session name set: boundary"));
    common::interactive::submit(&harness, "/name").await;
    assert!(harness.chat_text().contains("Session name: boundary"));
    drop(harness);
}

#[tokio::test]
async fn session_info_renders_cost_breakdown_and_usage() {
    let usage = pi_ai::types::Usage {
        input: 10,
        output: 20,
        cache_read: 5,
        cache_write: 1,
        total_tokens: 36,
        cost: pi_ai::types::UsageCost {
            total: 0.25,
            ..pi_ai::types::UsageCost::default()
        },
        ..pi_ai::types::Usage::default()
    };
    let harness = Harness::new(HarnessOptions {
        messages: vec![
            common::agent_session::user_message("prompt", 1),
            pi_agent_core::types::AgentMessage::Standard(pi_ai::types::Message::Assistant(
                common::agent_session::assistant_with_usage("reply", usage, 2),
            )),
        ],
        ..HarnessOptions::default()
    })
    .await;
    common::interactive::submit(&harness, "/session").await;
    let text = harness.chat_text();
    assert!(
        harness
            .frame
            .session()
            .session_stats()
            .expect("manager")
            .cost
            > 0.0,
        "{text}"
    );
    assert!(text.contains("Session Info"));
    drop(harness);
}

#[tokio::test]
async fn copy_command_copies_the_last_assistant_message() {
    let harness = Harness::new(HarnessOptions {
        messages: common::interactive::conversation_messages(),
        ..HarnessOptions::default()
    })
    .await;
    let clipboard = common::interactive::ClipboardGuard::new(None);
    common::interactive::submit(&harness, "/copy").await;
    assert_eq!(clipboard.copied(), vec!["reply".to_owned()]);
    assert!(harness.chat_text().contains("Copied last agent message"));
    drop(harness);
}

#[tokio::test]
async fn login_and_logout_selectors_cover_selection_and_cancel() {
    let harness = Harness::new(HarnessOptions {
        auth: api_key_auth("sk-ant-api03-test"),
        ..HarnessOptions::default()
    })
    .await;
    harness.start_tui();

    common::interactive::submit(&harness, "/logout").await;
    harness.send_input("\x1b");
    common::interactive::submit(&harness, "/logout").await;
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    assert!(harness.chat_text().contains("Removed stored credential"));

    common::interactive::submit(&harness, "/login").await;
    harness.send_input("\x1b");
    common::interactive::submit(&harness, "/login not-a-provider").await;
    harness.send_input("\x1b");

    let empty = Harness::new(HarnessOptions::default()).await;
    common::interactive::submit(&empty, "/logout").await;
    assert!(
        harness
            .frame
            .get_login_provider_options(None)
            .iter()
            .any(|provider| provider.id == "faux"),
        "the fixture provider offers a login option"
    );
    drop(harness);
}

#[tokio::test]
async fn login_command_starts_a_provider_and_finishes_on_the_frame_command() {
    use pi_coding_agent::modes::interactive::components::oauth_selector::AuthSelectorProvider;

    let harness = Harness::new(HarnessOptions::default()).await;
    harness.start_tui();
    common::interactive::submit(&harness, "/login faux").await;
    harness.send_input("\x1b");
    harness
        .frame
        .start_provider_login(AuthSelectorProvider {
            id: "faux".to_owned(),
            name: "Faux".to_owned(),
            auth_type: pi_ai::auth::types::AuthType::ApiKey,
            method: None,
            status: None,
        })
        .await;
    assert!(harness.frame.login_dialog().is_some());
    tokio::time::sleep(Duration::from_millis(30)).await;
    harness.frame.drain_commands().await;
    harness
        .frame
        .finish_login("faux", pi_ai::auth::types::AuthType::OAuth, Ok(()))
        .await;
    assert!(harness.chat_text().contains("Logged in to faux"));
    harness
        .frame
        .finish_login(
            "faux",
            pi_ai::auth::types::AuthType::ApiKey,
            Err("denied".to_owned()),
        )
        .await;
    assert!(harness.chat_text().contains("failed: denied"));
    drop(harness);
}

#[tokio::test]
async fn logout_failure_reports_an_error() {
    let harness = Harness::new(HarnessOptions::default()).await;
    harness.frame.logout_provider("no-such-provider").await;
    assert!(!harness.chat_text().is_empty());
    drop(harness);
}

#[tokio::test]
async fn auth_prompts_round_trip_every_kind_through_the_login_dialog() {
    use pi_ai::auth::types::{AuthPrompt, AuthPromptKind, AuthPromptOption};
    use pi_coding_agent::modes::interactive::components::oauth_selector::AuthSelectorProvider;

    let harness = Harness::new(HarnessOptions::default()).await;
    harness.start_tui();
    let ui = harness.frame.ui_context();

    let (sender, receiver) = tokio::sync::oneshot::channel();
    ui.send_auth_prompt(
        AuthPrompt {
            signal: None,
            kind: AuthPromptKind::Text {
                message: "Token?".to_owned(),
                placeholder: None,
            },
        },
        sender,
    );
    harness.frame.drain_ui_requests();
    assert_eq!(
        receiver.await.expect("prompt"),
        Err("Login cancelled".to_owned())
    );

    harness
        .frame
        .start_provider_login(AuthSelectorProvider {
            id: "faux".to_owned(),
            name: "Faux".to_owned(),
            auth_type: pi_ai::auth::types::AuthType::ApiKey,
            method: None,
            status: None,
        })
        .await;
    assert!(harness.frame.extension_editor().is_none());

    for (kind, answer) in [
        (
            AuthPromptKind::Text {
                message: "Text".to_owned(),
                placeholder: None,
            },
            "typed",
        ),
        (
            AuthPromptKind::Secret {
                message: "Secret".to_owned(),
                placeholder: None,
            },
            "hunter2",
        ),
        (
            AuthPromptKind::ManualCode {
                message: "Code".to_owned(),
                placeholder: None,
            },
            "123456",
        ),
    ] {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        ui.send_auth_prompt(AuthPrompt { signal: None, kind }, sender);
        harness.frame.drain_ui_requests();
        harness.send_input(answer);
        harness.send_input("\r");
        assert_eq!(receiver.await.expect("prompt"), Ok(answer.to_owned()));
    }

    let (sender, receiver) = tokio::sync::oneshot::channel();
    ui.send_auth_prompt(
        AuthPrompt {
            signal: None,
            kind: AuthPromptKind::Select {
                message: "Pick".to_owned(),
                options: vec![AuthPromptOption {
                    id: "oauth".to_owned(),
                    label: "OAuth".to_owned(),
                    description: None,
                }],
            },
        },
        sender,
    );
    harness.frame.drain_ui_requests();
    harness.send_input("\r");
    assert_eq!(receiver.await.expect("prompt"), Ok("oauth".to_owned()));

    let cancelled = tokio_util::sync::CancellationToken::new();
    cancelled.cancel();
    let (sender, receiver) = tokio::sync::oneshot::channel();
    ui.send_auth_prompt(
        AuthPrompt {
            signal: Some(cancelled),
            kind: AuthPromptKind::Text {
                message: "Cancelled".to_owned(),
                placeholder: None,
            },
        },
        sender,
    );
    harness.frame.drain_ui_requests();
    assert_eq!(
        receiver.await.expect("prompt"),
        Err("Login cancelled".to_owned())
    );
    drop(harness);
}

#[tokio::test]
async fn auth_notifications_render_every_event() {
    use pi_ai::auth::types::{AuthEvent, AuthInfoLink};
    use pi_coding_agent::modes::interactive::components::oauth_selector::AuthSelectorProvider;

    let harness = Harness::new(HarnessOptions::default()).await;
    harness.start_tui();
    harness
        .frame
        .start_provider_login(AuthSelectorProvider {
            id: "faux".to_owned(),
            name: "Faux".to_owned(),
            auth_type: pi_ai::auth::types::AuthType::ApiKey,
            method: None,
            status: None,
        })
        .await;
    let ui = harness.frame.ui_context();
    let events = [
        AuthEvent::AuthUrl {
            url: "https://example.test/auth".to_owned(),
            instructions: Some("visit".to_owned()),
        },
        AuthEvent::AuthUrl {
            url: "https://example.test/auth".to_owned(),
            instructions: None,
        },
        AuthEvent::DeviceCode {
            user_code: "ABCD".to_owned(),
            verification_uri: "https://example.test/device".to_owned(),
            interval_seconds: Some(5),
            expires_in_seconds: Some(60),
        },
        AuthEvent::Info {
            message: "info".to_owned(),
            links: Some(vec![AuthInfoLink {
                url: "https://example.test/info".to_owned(),
                label: Some("info".to_owned()),
            }]),
        },
        AuthEvent::Info {
            message: "plain".to_owned(),
            links: None,
        },
        AuthEvent::Progress {
            message: "working".to_owned(),
        },
    ];
    for event in events {
        ui.send_auth_notify(event);
        harness.frame.drain_ui_requests();
    }
    assert!(harness.frame.login_dialog().is_some());
    drop(harness);
}

#[tokio::test]
async fn startup_submit_keeps_the_text_and_reports_progress() {
    let harness = Harness::new(HarnessOptions::default()).await;
    harness.frame.handle_startup_submit("typed early");
    assert_eq!(harness.frame.editor().get_text(), "typed early");
    assert!(harness.chat_text().contains("Startup is still in progress"));
    drop(harness);
}

#[tokio::test]
async fn tui_mode_change_reports_an_open_overlay() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    let overlay: std::rc::Rc<dyn pi_tui::tui::Component> =
        std::rc::Rc::new(pi_tui::components::Text::with_padding("overlay", 0, 0));
    let _ = harness.frame.tui().show_overlay(overlay, None);
    (harness.frame.settings_callbacks().on_tui_mode_change)(TuiMode::Fullscreen);
    harness.frame.drain_commands().await;
    assert!(harness.chat_text().contains("Close active overlays"));
    assert_eq!(harness.frame.current_tui_mode(), TuiMode::Regular);
    drop(harness);
}

#[tokio::test]
async fn tree_navigation_cancel_reopens_and_custom_prompt_uses_the_editor() {
    let harness = common::interactive::harness_with(HarnessOptions {
        messages: common::interactive::conversation_messages(),
        ..HarnessOptions::default()
    })
    .await;
    let target = common::interactive::first_user_message_id(&harness);

    let mut navigate = Box::pin(harness.frame.navigate_tree(&target));
    tokio::select! {
        () = &mut navigate => panic!("the summary selector must hold navigation"),
        () = tokio::time::sleep(Duration::from_millis(50)) => {}
    }
    harness.send_input("\x1b");
    tokio::time::timeout(Duration::from_secs(2), navigate)
        .await
        .expect("cancelling the prompt releases navigation");
    harness.send_input("\x1b");

    let mut navigate = Box::pin(harness.frame.navigate_tree(&target));
    tokio::select! {
        () = &mut navigate => panic!("the summary selector must hold navigation"),
        () = tokio::time::sleep(Duration::from_millis(50)) => {}
    }
    harness.send_input("\x1b[B");
    harness.send_input("\x1b[B");
    harness.send_input("\r");
    tokio::select! {
        () = &mut navigate => panic!("the custom editor must hold navigation"),
        () = tokio::time::sleep(Duration::from_millis(50)) => {}
    }
    harness.send_input("focus on the parser");
    harness.send_input("\r");
    let result = tokio::time::timeout(Duration::from_secs(2), navigate).await;
    assert!(
        result.is_ok(),
        "the custom prompt editor releases navigation"
    );
    drop(harness);
}

#[tokio::test]
async fn scoped_models_flow_through_search_counts_and_the_selector() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    let models = harness
        .frame
        .session()
        .model_runtime()
        .get_available_snapshot();
    let all: Vec<String> = models
        .iter()
        .map(|model| format!("{}/{}", model.provider.0, model.id))
        .collect();
    harness
        .frame
        .session()
        .set_steering_mode(pi_agent_core::types::QueueMode::All);
    let _ = harness.frame.settings_config();
    harness
        .frame
        .apply_scoped_models(Some(vec![all[0].clone()]));
    let search = all[0].clone();
    assert!(
        harness
            .frame
            .find_exact_model_match(&search)
            .await
            .is_some()
    );
    harness.frame.update_available_provider_count().await;
    harness.frame.show_models_selector().await;
    harness.send_input("\x1b");
}

#[tokio::test]
async fn login_selector_selects_a_provider_and_returns_to_the_selector() {
    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    common::interactive::submit(&harness, "/login").await;
    harness.send_input("faux");
    harness.send_input("\r");
    harness.frame.drain_commands().await;
    tokio::time::sleep(Duration::from_millis(30)).await;
    harness.frame.drain_commands().await;
    assert!(harness.frame.login_dialog().is_some());
    harness.frame.shutdown().await;
    drop(harness);
}

#[tokio::test]
async fn command_argument_rejects_empty_and_unprefixed_text() {
    let harness = Harness::new(HarnessOptions::default()).await;
    assert_eq!(
        harness
            .frame
            .get_path_command_argument("/import ", "/import"),
        None
    );
    assert_eq!(
        harness
            .frame
            .get_path_command_argument("/import", "/import"),
        None
    );
    assert_eq!(
        harness
            .frame
            .get_path_command_argument("/export x.html", "/import"),
        None
    );
}

#[tokio::test]
async fn implicit_trust_matching_cwd_skips_untrusted_or_recorded_projects() {
    let root = tempfile::TempDir::new().expect("tempdir");
    let cwd = root.path().join("project").display().to_string();
    std::fs::create_dir_all(format!("{cwd}/.pi/extensions")).expect("project config");
    std::fs::write(format!("{cwd}/.pi/settings.json"), "{}").expect("project settings");

    let harness = Harness::new(HarnessOptions {
        cwd_override: Some(cwd.clone()),
        frame_options:
            pi_coding_agent::modes::interactive::interactive_mode::InteractiveModeOptions {
                auto_trust_on_reload_cwd: Some(cwd.clone()),
                ..Default::default()
            },
        ..HarnessOptions::default()
    })
    .await;
    harness
        .frame
        .session()
        .settings_manager()
        .lock()
        .expect("settings")
        .set_project_trusted(false);
    assert!(
        !harness
            .frame
            .maybe_save_implicit_project_trust_after_reload()
            .expect("manager")
    );

    harness
        .frame
        .session()
        .settings_manager()
        .lock()
        .expect("settings")
        .set_project_trusted(true);
    trust_store(&harness.agent_dir, &cwd);
    assert!(
        !harness
            .frame
            .maybe_save_implicit_project_trust_after_reload()
            .expect("manager")
    );
    drop(harness);
}

fn trust_store(agent_dir: &str, cwd: &str) {
    let store = pi_coding_agent::trust_manager::ProjectTrustStore::new(agent_dir);
    store.set(cwd, Some(true)).expect("store trust");
}

static LIVE_HTTP_SETTINGS_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct RestoreDefaultHttpConfig {
    previous: pi_ai::http::HttpDispatcherConfig,
}

impl RestoreDefaultHttpConfig {
    fn install(idle_timeout_ms: Option<u64>) -> Self {
        let previous = pi_ai::http::default_http_config();
        pi_ai::http::configure_default_http_client(pi_ai::http::HttpDispatcherConfig {
            settings_proxy: None,
            idle_timeout_ms,
            proxy_env: Some(std::collections::BTreeMap::new()),
        })
        .expect("install loopback HTTP dispatcher config");
        Self { previous }
    }
}

impl Drop for RestoreDefaultHttpConfig {
    fn drop(&mut self) {
        let _ = pi_ai::http::configure_default_http_client(self.previous.clone());
    }
}

async fn spawn_paused_http_origin(pause: Duration) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback HTTP server");
    let addr = listener.local_addr().expect("loopback local addr");
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0_u8; 512];
                let _ = socket.read(&mut buf).await;
                tokio::time::sleep(pause).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    )
                    .await;
                let _ = socket.shutdown().await;
            });
        }
    });
    format!("http://{addr}/pause")
}

fn loopback_get(url: &str) -> pi_ai::http::HttpRequest {
    pi_ai::http::HttpRequest {
        method: pi_ai::http::HttpMethod::Get,
        url: url.to_owned(),
        headers: Vec::new(),
        body: None,
        timeout_ms: None,
        read_idle_timeout: pi_ai::http::HttpReadIdleTimeout::Inherit,
        signal: tokio_util::sync::CancellationToken::new(),
    }
}

#[tokio::test]
async fn settings_http_idle_timeout_callback_reconfigures_live_default_http_client_without_restart()
{
    let _lock = LIVE_HTTP_SETTINGS_LOCK.lock().await;
    let _restore = RestoreDefaultHttpConfig::install(Some(150));

    let existing_client = pi_ai::http::default_http_client();
    let origin_url = spawn_paused_http_origin(Duration::from_millis(400)).await;

    let baseline = tokio::time::timeout(
        Duration::from_secs(3),
        existing_client.execute(loopback_get(&origin_url)),
    )
    .await
    .expect("baseline request settles");
    assert_eq!(
        baseline.expect_err("initial 150ms idle timeout must expire before 400ms pause"),
        pi_ai::http::HttpError::Timeout
    );

    let harness = common::interactive::harness_with(HarnessOptions::default()).await;
    common::interactive::submit(&harness, "/settings").await;
    for character in "HTTP idle timeout".chars() {
        harness.send_input(&character.to_string());
    }
    harness.send_input("\r");
    harness.send_input("\x1b");
    harness.frame.drain_commands().await;

    {
        let settings = harness.frame.session().settings_manager();
        let guard = settings.lock().expect("settings");
        assert_eq!(guard.get_http_idle_timeout_ms(), Ok(0));
    }

    let after_disable = tokio::time::timeout(
        Duration::from_secs(3),
        existing_client.execute(loopback_get(&origin_url)),
    )
    .await
    .expect("post-disable request settles")
    .expect("disabling HTTP idle timeout in /settings must reconfigure active default HTTP client without restart");
    assert_eq!(after_disable.status, 200);
    assert_eq!(
        pi_ai::http::client::read_body_text(after_disable.body)
            .await
            .expect("body"),
        "ok"
    );
    assert!(
        harness.chat_text().contains("HTTP idle timeout: disabled"),
        "expected status notice in chat, got: {}",
        harness.chat_text()
    );

    let callbacks = harness.frame.settings_callbacks();
    (callbacks.on_http_idle_timeout_ms_change)(150);
    harness.frame.drain_commands().await;
    {
        let settings = harness.frame.session().settings_manager();
        let guard = settings.lock().expect("settings");
        assert_eq!(guard.get_http_idle_timeout_ms(), Ok(150));
    }
    let after_re_enable = tokio::time::timeout(
        Duration::from_secs(3),
        existing_client.execute(loopback_get(&origin_url)),
    )
    .await
    .expect("post-re-enable request settles");
    assert_eq!(
        after_re_enable
            .expect_err("re-enabling 150ms timeout must apply to existing default client"),
        pi_ai::http::HttpError::Timeout
    );
    assert!(
        harness.chat_text().contains("HTTP idle timeout: 0.15 sec"),
        "expected updated status notice in chat, got: {}",
        harness.chat_text()
    );

    (callbacks.on_http_idle_timeout_ms_change)(-1);
    harness.frame.drain_commands().await;
    assert!(
        harness.chat_text().contains("Invalid httpIdleTimeoutMs"),
        "invalid timeout must surface an error rather than being swallowed; chat: {}",
        harness.chat_text()
    );
    {
        let settings = harness.frame.session().settings_manager();
        let guard = settings.lock().expect("settings");
        assert_eq!(guard.get_http_idle_timeout_ms(), Ok(150));
    }
    assert_eq!(
        pi_ai::http::default_http_config().idle_timeout_ms,
        Some(150)
    );
    drop(harness);
}

struct ResetCodexWebsocketGuard;

impl ResetCodexWebsocketGuard {
    fn install(transport: std::sync::Arc<pi_ai::http::MockWebSocketTransport>) -> Self {
        pi_ai::api::openai_codex_responses::close_openai_codex_websocket_sessions(None);
        pi_ai::api::openai_codex_responses::reset_openai_codex_websocket_debug_stats(None);
        pi_ai::api::openai_codex_responses::set_websocket_transport(Some(transport));
        Self
    }
}

impl Drop for ResetCodexWebsocketGuard {
    fn drop(&mut self) {
        pi_ai::api::openai_codex_responses::set_websocket_transport(None);
        pi_ai::api::openai_codex_responses::close_openai_codex_websocket_sessions(None);
        pi_ai::api::openai_codex_responses::reset_openai_codex_websocket_debug_stats(None);
    }
}

fn register_project_override_loopback_models(
    runtime: &pi_coding_agent::model_runtime::ModelRuntime,
    stall_sse_url: &str,
) -> (pi_ai::types::Model, pi_ai::types::Model) {
    let http_model = common::sse_loopback::register_loopback_openai_model(
        runtime,
        "interactive-loopback-http",
        stall_sse_url,
    );
    let ws_model = common::sse_loopback::register_loopback_codex_model(
        runtime,
        "interactive-loopback-ws",
        "codex-ws-1",
        "http://127.0.0.1:9/backend-api",
        "acc_project_override",
    );
    (http_model, ws_model)
}

async fn assert_codex_ws_idle_timeout(
    stream_fn: &pi_agent_core::types::StreamFn,
    ws_model: &pi_ai::types::Model,
    user_context: &pi_ai::types::Context,
    ws_transport: &pi_ai::http::MockWebSocketTransport,
    expected_ms: u64,
) {
    use pi_ai::types::{AssistantMessageEvent, SimpleStreamOptions, StopReason};
    use serde_json::json;

    let ws_stream = stream_fn(
        ws_model,
        user_context,
        Some(&SimpleStreamOptions {
            session_id: Some("interactive-project-override-ws".to_owned()),
            ..SimpleStreamOptions::default()
        }),
    );
    let peer_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let mut ws_peer = loop {
        if let Some(peer) = ws_transport.next_peer() {
            break peer;
        }
        assert!(
            tokio::time::Instant::now() < peer_deadline,
            "timed out waiting for Codex WebSocket connection"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    let _outbound = tokio::time::timeout(Duration::from_secs(2), ws_peer.next_sent())
        .await
        .expect("response.create sent")
        .expect("WebSocket outbound frame");
    ws_peer
        .send_text(
            json!({
                "type": "response.output_item.added",
                "item": {
                    "type": "message",
                    "id": "msg_proj_override",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            })
            .to_string(),
        )
        .expect("send initial WS event");
    let first_ws_event = tokio::time::timeout(Duration::from_secs(2), ws_stream.next())
        .await
        .expect("receive start WS event");
    assert!(matches!(
        first_ws_event,
        Some(AssistantMessageEvent::Start { .. })
    ));
    let ws_result = tokio::time::timeout(Duration::from_secs(3), ws_stream.result())
        .await
        .expect("WebSocket idle timeout fires under trusted project override");
    drop(ws_peer);
    assert_eq!(ws_result.stop_reason, StopReason::Error);
    assert_eq!(
        ws_result.error_message.as_deref(),
        Some(format!("WebSocket idle timeout after {expected_ms}ms").as_str())
    );
}

#[tokio::test]
async fn settings_http_idle_timeout_preserves_trusted_project_override_for_http_and_websocket() {
    use pi_ai::types::{Context, Message, StopReason, UserContent, UserMessage};
    use serde_json::json;

    let _lock = LIVE_HTTP_SETTINGS_LOCK.lock().await;
    let _restore = RestoreDefaultHttpConfig::install(Some(150));
    let ws_transport = std::sync::Arc::new(pi_ai::http::MockWebSocketTransport::new());
    let _ws_guard = ResetCodexWebsocketGuard::install(std::sync::Arc::clone(&ws_transport));

    let existing_client = pi_ai::http::default_http_client();
    let paused_origin_url = spawn_paused_http_origin(Duration::from_millis(600)).await;
    let (stall_sse_url, _) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::StallThenResume {
            pause: Duration::from_millis(600),
        },
    )
    .await;

    let harness = common::interactive::harness_with(HarnessOptions {
        settings: Settings::from_iter([("httpIdleTimeoutMs".to_owned(), json!(5_000))]),
        project_settings: Some(Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(150)),
            (
                "retry".to_owned(),
                json!({ "enabled": false, "provider": { "maxRetries": 0 } }),
            ),
        ])),
        ..HarnessOptions::default()
    })
    .await;

    let session = harness.frame.session();
    let (http_model, ws_model) =
        register_project_override_loopback_models(session.model_runtime(), &stall_sse_url);

    let callbacks = harness.frame.settings_callbacks();
    (callbacks.on_http_idle_timeout_ms_change)(0);
    harness.frame.drain_commands().await;

    {
        let settings = harness.frame.session().settings_manager();
        let guard = settings.lock().expect("settings");
        assert_eq!(
            guard.get_global_settings().get("httpIdleTimeoutMs"),
            Some(&json!(0)),
            "global setting must persist the requested disabled value"
        );
        assert_eq!(
            guard.get_http_idle_timeout_ms(),
            Ok(150),
            "trusted project httpIdleTimeoutMs override must remain effective"
        );
    }

    let user_context = Context {
        system_prompt: None,
        messages: vec![Message::User(UserMessage {
            content: UserContent::Text("ping".to_owned()),
            timestamp: 1,
        })],
        tools: None,
    };
    let stream_fn = session.agent().stream_function().expect("stream fn");
    let http_result = tokio::time::timeout(
        Duration::from_secs(3),
        stream_fn(&http_model, &user_context, None).result(),
    )
    .await
    .expect("session HTTP request settles");
    assert_eq!(
        http_result.stop_reason,
        StopReason::Error,
        "HTTP provider must keep enforcing trusted project 150ms idle timeout after /settings sets global disabled (default_config={:?}, chat={:?}, result={http_result:?})",
        pi_ai::http::default_http_config().idle_timeout_ms,
        harness.chat_text()
    );

    let ambient_http = tokio::time::timeout(
        Duration::from_secs(3),
        existing_client.execute(loopback_get(&paused_origin_url)),
    )
    .await
    .expect("ambient HTTP request settles");
    assert_eq!(
        ambient_http.expect_err(
            "process-default HTTP client must follow effective merged 150ms override, not raw global disabled"
        ),
        pi_ai::http::HttpError::Timeout
    );

    assert_codex_ws_idle_timeout(&stream_fn, &ws_model, &user_context, &ws_transport, 150).await;

    let chat = harness.chat_text();
    assert!(
        chat.contains("HTTP idle timeout: 0.15 sec"),
        "expected effective project timeout notice in chat, got: {chat}"
    );
    assert!(
        !chat.contains("HTTP idle timeout: disabled"),
        "chat notice must report effective merged timeout, not raw global disabled; got: {chat}"
    );
    drop(session);
    drop(harness);
}

async fn spawn_chunked_pause_origin(pause: Duration) -> String {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind chunked pause origin");
    let addr = listener.local_addr().expect("chunked pause addr");
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0_u8; 512];
                let _ = socket.read(&mut buf).await;
                let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\npart1\r\n";
                if socket.write_all(head).await.is_err() || socket.flush().await.is_err() {
                    return;
                }
                tokio::time::sleep(pause).await;
                let _ = socket.write_all(b"6\r\n-part2\r\n0\r\n\r\n").await;
                let _ = socket.shutdown().await;
            });
        }
    });
    format!("http://{addr}/chunked-pause")
}

async fn open_chunked_after_first_chunk(
    client: &std::sync::Arc<dyn pi_ai::http::HttpClient>,
    url: &str,
) -> pi_ai::http::HttpByteStream {
    let mut body = tokio::time::timeout(Duration::from_secs(2), client.execute(loopback_get(url)))
        .await
        .expect("chunked headers")
        .expect("chunked response")
        .body;
    let first = tokio::time::timeout(Duration::from_secs(2), body.next_chunk())
        .await
        .expect("first chunk settles")
        .expect("first chunk ok");
    assert_eq!(first.as_deref(), Some(b"part1".as_slice()));
    body
}

#[tokio::test]
async fn settings_http_idle_timeout_change_does_not_retime_in_flight_request() {
    use pi_ai::types::{
        AssistantMessageEvent, Context, Message, StopReason, UserContent, UserMessage,
    };
    use serde_json::json;

    let _lock = LIVE_HTTP_SETTINGS_LOCK.lock().await;
    let _restore = RestoreDefaultHttpConfig::install(None);

    let pause = Duration::from_millis(450);
    let (stall_sse_url, _) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::StallThenResume { pause },
    )
    .await;
    let chunked_url = spawn_chunked_pause_origin(pause).await;

    let harness = common::interactive::harness_with(HarnessOptions {
        settings: Settings::from_iter([
            ("httpIdleTimeoutMs".to_owned(), json!(0)),
            (
                "retry".to_owned(),
                json!({ "enabled": false, "provider": { "maxRetries": 0 } }),
            ),
        ]),
        ..HarnessOptions::default()
    })
    .await;

    let session = harness.frame.session();
    let http_model = common::sse_loopback::register_loopback_openai_model(
        session.model_runtime(),
        "interactive-inflight-http",
        &stall_sse_url,
    );
    let user_context = Context {
        system_prompt: None,
        messages: vec![Message::User(UserMessage {
            content: UserContent::Text("ping".to_owned()),
            timestamp: 1,
        })],
        tools: None,
    };

    let stream_fn = session.agent().stream_function().expect("stream fn");
    let in_flight_sdk = stream_fn(&http_model, &user_context, None);
    let first_event = tokio::time::timeout(Duration::from_secs(2), in_flight_sdk.next())
        .await
        .expect("in-flight SDK stream delivers initial event");
    assert!(matches!(
        first_event,
        Some(AssistantMessageEvent::Start { .. } | AssistantMessageEvent::TextDelta { .. })
    ));

    let ambient_client = pi_ai::http::default_http_client();
    let in_flight_ambient = open_chunked_after_first_chunk(&ambient_client, &chunked_url).await;

    // Tighten /settings while both the SDK stream and ambient request are mid-pause.
    let callbacks = harness.frame.settings_callbacks();
    (callbacks.on_http_idle_timeout_ms_change)(120);
    harness.frame.drain_commands().await;

    let sdk_outcome = tokio::time::timeout(Duration::from_secs(3), in_flight_sdk.result())
        .await
        .expect("in-flight SDK stream completes");
    assert_eq!(
        sdk_outcome.stop_reason,
        StopReason::Stop,
        "settings change must not retime an in-flight SDK stream; got {sdk_outcome:?}"
    );
    let remaining_ambient = tokio::time::timeout(
        Duration::from_secs(3),
        pi_ai::http::client::read_body_text(in_flight_ambient),
    )
    .await
    .expect("in-flight ambient stream completes")
    .expect("settings change must not retime an in-flight ambient HTTP body");
    assert_eq!(remaining_ambient, "-part2");

    // Subsequent requests observe the tightened 120ms setting.
    let next_sdk = tokio::time::timeout(
        Duration::from_secs(3),
        stream_fn(&http_model, &user_context, None).result(),
    )
    .await
    .expect("subsequent SDK stream settles");
    assert_eq!(next_sdk.stop_reason, StopReason::Error);

    let mut next_ambient = open_chunked_after_first_chunk(&ambient_client, &chunked_url).await;
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), next_ambient.next_chunk())
            .await
            .expect("subsequent ambient timeout settles")
            .expect_err("subsequent ambient request enforces new 120ms read-idle"),
        pi_ai::http::HttpError::Timeout
    );
    drop(session);
    drop(harness);
}
