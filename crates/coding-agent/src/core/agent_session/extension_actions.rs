//! The message/entry/tool action bundle the extension runner binds.

use std::sync::Arc;

use pi_ai::types::BoxedFuture;

use crate::core::slash_commands::SlashCommandInfo;
use crate::core::slash_commands::SlashCommandSource;
use crate::extensions::runner::ExtensionActions;
use crate::settings_manager::SettingsStorage;

impl<S: SettingsStorage + 'static> super::AgentSession<S> {
    #[expect(
        clippy::too_many_lines,
        reason = "the action bundle mirrors upstream's single bindCore object literal"
    )]
    pub(crate) fn extension_actions(&self) -> ExtensionActions {
        let weak = self.self_weak();
        let weak_user = weak.clone();
        let weak_append = weak.clone();
        let weak_name = weak.clone();
        let weak_read_name = weak.clone();
        let weak_label = weak.clone();
        let weak_active = weak.clone();
        let weak_all = weak.clone();
        let weak_set_active = weak.clone();
        let weak_refresh = weak.clone();
        let weak_commands = weak.clone();
        let weak_model = weak.clone();
        let weak_thinking = weak.clone();
        let weak_set_thinking = weak.clone();
        let weak_message = weak.clone();
        drop(weak);
        ExtensionActions {
            send_message: Arc::new(move |message, options| {
                if let Some(session) = weak_message.upgrade() {
                    let runner = session.extension_runner();
                    tokio::spawn(async move {
                        match session.send_custom_message_checked(message, options).await {
                            Ok(()) => {}
                            Err(super::SessionOperationError::ManagerAccess(error)) => {
                                session.report_manager_access_failure("send_message", error);
                            }
                            Err(super::SessionOperationError::Operation(error)) => runner
                                .emit_error(&extension_error("<runtime>", "send_message", &error)),
                        }
                    });
                }
            }),
            send_user_message: Arc::new(move |content, options| {
                if let Some(session) = weak_user.upgrade() {
                    let runner = session.extension_runner();
                    tokio::spawn(async move {
                        match session.send_user_message_checked(content, options).await {
                            Ok(()) => {}
                            Err(super::SessionOperationError::ManagerAccess(error)) => {
                                session.report_manager_access_failure("send_user_message", error);
                            }
                            Err(super::SessionOperationError::Operation(error)) => runner
                                .emit_error(&extension_error(
                                    "<runtime>",
                                    "send_user_message",
                                    &error,
                                )),
                        }
                    });
                }
            }),
            append_entry: Arc::new(move |custom_type, data| {
                let session = weak_append.upgrade().ok_or("the session is gone")?;
                let entry = session
                    .manager_update(|manager| {
                        let entry_id = manager.append_custom_entry(&custom_type, data).ok();
                        entry_id.and_then(|id| manager.get_entry(&id).cloned())
                    })
                    .map_err(|error| session.manager_error("append_entry", error))?;
                if let Some(crate::session_manager::FileEntry::Entry(entry)) = entry {
                    session.emit(super::types::AgentSessionEvent::EntryAppended { entry });
                }
                drop(session);
                Ok(())
            }),
            set_session_name: Arc::new(move |name| {
                let session = weak_name.upgrade().ok_or("the session is gone")?;
                session
                    .set_session_name(&name)
                    .map_err(|error| session.manager_error("set_session_name", error))
            }),
            get_session_name: Arc::new(move || {
                let session = weak_read_name.upgrade().ok_or("the session is gone")?;
                session
                    .session_name()
                    .map_err(|error| session.manager_error("get_session_name", error))
            }),
            set_label: Arc::new(move |entry_id, label| {
                let session = weak_label.upgrade().ok_or("the session is gone")?;
                session
                    .manager_update(|manager| {
                        let _ = manager.append_label_change(&entry_id, label.as_deref());
                    })
                    .map_err(|error| session.manager_error("set_label", error))
            }),
            get_active_tools: Arc::new(move || {
                weak_active
                    .upgrade()
                    .map_or_else(Vec::new, |session| session.active_tool_names())
            }),
            get_all_tools: Arc::new(move || {
                weak_all
                    .upgrade()
                    .map_or_else(Vec::new, |session| session.get_all_tools())
            }),
            set_active_tools: Arc::new(move |names| {
                if let Some(session) = weak_set_active.upgrade() {
                    session.set_active_tools_by_name(&names);
                }
            }),
            refresh_tools: Arc::new(move || {
                if let Some(session) = weak_refresh.upgrade() {
                    session.refresh_tool_registry(None, false);
                }
            }),
            get_commands: Arc::new(move || {
                weak_commands
                    .upgrade()
                    .map_or_else(Vec::new, |session| session.command_infos())
            }),
            set_model: Arc::new(move |model| {
                let weak = weak_model.clone();
                let future: BoxedFuture<'static, Result<bool, String>> = Box::pin(async move {
                    let session = weak.upgrade().ok_or("the session is gone")?;
                    match session
                        .set_model_checked(
                            model,
                            crate::core::agent_session::ModelMutationOptions::default(),
                        )
                        .await
                    {
                        Ok(()) => Ok(true),
                        Err(super::SessionOperationError::Operation(_)) => Ok(false),
                        Err(super::SessionOperationError::ManagerAccess(error)) => {
                            Err(session.manager_error("set_model", error))
                        }
                    }
                });
                future
            }),
            get_thinking_level: Arc::new(move || {
                weak_thinking
                    .upgrade()
                    .map_or(pi_agent_core::types::ThinkingLevel::Off, |session| {
                        session.thinking_level()
                    })
            }),
            set_thinking_level: Arc::new(move |level| {
                let session = weak_set_thinking.upgrade().ok_or("the session is gone")?;
                session
                    .set_thinking_level(
                        level,
                        crate::core::agent_session::ModelMutationOptions::default(),
                    )
                    .map_err(|error| session.manager_error("set_thinking_level", error))
            }),
        }
    }

    pub(crate) fn command_infos(&self) -> Vec<SlashCommandInfo> {
        let runner = self.extension_runner();
        let mut commands: Vec<SlashCommandInfo> = runner
            .get_registered_commands()
            .into_iter()
            .map(|command| SlashCommandInfo {
                name: command.invocation_name,
                description: command.description,
                source: SlashCommandSource::Extension,
                source_info: command.source_info,
            })
            .collect();
        commands.extend(
            self.prompt_templates()
                .into_iter()
                .map(|template| SlashCommandInfo {
                    name: template.name,
                    description: Some(template.description),
                    source: SlashCommandSource::Prompt,
                    source_info: template.source_info,
                }),
        );
        let skills = self.with_loader(|loader| loader.get_skills().skills);
        commands.extend(skills.into_iter().map(|skill| SlashCommandInfo {
            name: format!("skill:{}", skill.name),
            description: Some(skill.description),
            source: SlashCommandSource::Skill,
            source_info: skill.source_info,
        }));
        commands
    }
}

fn extension_error(
    path: &str,
    event: &str,
    error: &str,
) -> crate::extensions::runtime::ExtensionError {
    crate::extensions::runtime::ExtensionError {
        extension_path: path.to_owned(),
        event: event.to_owned(),
        error: error.to_owned(),
        stack: None,
    }
}

impl<S: SettingsStorage + 'static> super::AgentSession<S> {
    /// The provider actions the runner binds, upstream's extension `bindCore`
    /// provider half.
    pub(crate) fn provider_actions(&self) -> crate::extensions::runner::ProviderActions {
        let weak = self.self_weak();
        let weak_unregister = self.self_weak();
        crate::extensions::runner::ProviderActions {
            register_provider: Arc::new(move |name, config| {
                let Some(session) = weak.upgrade() else {
                    return Err("the session is gone".to_owned());
                };
                session.model_runtime.register_provider(&name, config)?;
                session.refresh_current_model_from_registry();
                Ok(())
            }),
            unregister_provider: Arc::new(move |name| {
                let Some(session) = weak_unregister.upgrade() else {
                    return Err("the session is gone".to_owned());
                };
                session.model_runtime.unregister_provider(&name);
                session.refresh_current_model_from_registry();
                Ok(())
            }),
        }
    }
}
