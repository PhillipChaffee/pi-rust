use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use indexmap::IndexMap;
use pi_agent_core::types::ThinkingLevel;
use pi_ai::auth::types::AuthOptions;

use crate::cli::args::{Args, UnknownFlagValue as ArgsUnknownFlagValue};
use crate::cli::project_trust::{LoadedExtensionTrustGate, create_project_trust_context};
use crate::core::agent_session::ModelMutationOptions;
use crate::core::agent_session_runtime::{
    CreateAgentSessionRuntimeFactory, CreateAgentSessionRuntimeOptions,
    CreateAgentSessionRuntimeResult,
};
use crate::core::agent_session_services::{
    AgentSessionRuntimeDiagnostic, AgentSessionRuntimeDiagnosticKind,
    CreateAgentSessionFromServicesOptions, CreateAgentSessionServicesOptions,
    create_agent_session_from_services, create_agent_session_services,
};
use crate::core::sdk::CreateAgentSessionError;
use crate::extensions::api::InlineExtension;
use crate::extensions::runtime::FlagValue;
use crate::model_resolver::resolve_model_scope;
use crate::modes::interactive::theme::theme::load_theme_from_path;
use crate::package_manager_cli::EnvLookupProvider;
use crate::project_trust::{AppMode, ResolveProjectTrustedOptions, resolve_project_trusted};
use crate::resource_loader::{
    DefaultResourceLoaderOptions, ResourceLoaderReloadOptions, ThemeLoadFn,
};
use crate::settings_diagnostics::collect_settings_diagnostics;
use crate::settings_manager::{FileSettingsStorage, SettingsManager, SettingsManagerCreateOptions};
use crate::trust_manager::{ProjectTrustStore, has_trust_requiring_project_resources};

use super::session::{BuiltSessionOptions, build_session_options};
use super::{DEFAULT_OPERATION_TIMEOUT_MS, map_settings_diagnostics, timeout_token};

pub(super) struct RuntimeFactoryConfig {
    pub(super) parsed: Arc<Args>,
    pub(super) startup_settings_manager: Arc<SettingsManager<FileSettingsStorage>>,
    pub(super) trust_store: Arc<ProjectTrustStore>,
    pub(super) project_trust_by_cwd: Arc<Mutex<HashMap<String, bool>>>,
    pub(super) extension_factories: Vec<InlineExtension>,
    pub(super) effective_env: EnvLookupProvider,
    pub(super) offline_mode: bool,
    pub(super) trust_prompt_mode: AppMode,
    pub(super) app_mode: AppMode,
    pub(super) resolved_extension_paths: Vec<String>,
    pub(super) resolved_skill_paths: Vec<String>,
    pub(super) resolved_prompt_template_paths: Vec<String>,
    pub(super) resolved_theme_paths: Vec<String>,
}

pub(super) fn ordered_extension_flag_values(parsed: &Args) -> IndexMap<String, FlagValue> {
    parsed
        .unknown_flags
        .iter()
        .map(|(name, value)| {
            let mapped = match value {
                ArgsUnknownFlagValue::Set => FlagValue::Bool(true),
                ArgsUnknownFlagValue::Value(text) => FlagValue::Text(text.clone()),
            };
            (name.clone(), mapped)
        })
        .collect()
}

pub(super) fn validated_theme_load_fn() -> ThemeLoadFn {
    Arc::new(|theme_path: &str| {
        load_theme_from_path(Path::new(theme_path), None)
            .map(|theme| theme.name().map(str::to_owned))
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "mirrors upstream createRuntime's trust resolution, services assembly, model scoping, API-key override, and session creation in one flow"
)]
pub(super) fn build_runtime_factory(
    config: RuntimeFactoryConfig,
) -> CreateAgentSessionRuntimeFactory<FileSettingsStorage> {
    let config = Arc::new(config);
    Arc::new(move |runtime_options: CreateAgentSessionRuntimeOptions| {
        let config = Arc::clone(&config);
        Box::pin(async move {
            let CreateAgentSessionRuntimeOptions {
                lifecycle,
                cwd,
                agent_dir,
                session_manager,
                session_start_event,
                project_trust_context,
            } = runtime_options;
            let is_initial_runtime = session_start_event.is_none();
            let project_trust_diagnostics: Arc<Mutex<Vec<AgentSessionRuntimeDiagnostic>>> =
                Arc::new(Mutex::new(Vec::new()));
            let cached_project_trust = config
                .project_trust_by_cwd
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&cwd)
                .copied();
            let has_trust_resources = has_trust_requiring_project_resources(&cwd);
            let should_resolve_project_trust = config.parsed.project_trust_override.is_none()
                && cached_project_trust.is_none()
                && has_trust_resources;
            let project_trusted = if should_resolve_project_trust {
                false
            } else {
                cached_project_trust
                    .or(config.parsed.project_trust_override)
                    .unwrap_or_else(|| {
                        !has_trust_resources
                            || config.trust_store.get(&cwd).ok().flatten() == Some(true)
                    })
            };

            let runtime_settings_manager = SettingsManager::<FileSettingsStorage>::create(
                &cwd,
                &agent_dir,
                SettingsManagerCreateOptions {
                    project_trusted: Some(project_trusted),
                },
            );

            let reload_options = should_resolve_project_trust.then(|| {
                let trust_cwd = cwd.clone();
                let trust_store = Arc::clone(&config.trust_store);
                let trust_cache = Arc::clone(&config.project_trust_by_cwd);
                let startup_settings = Arc::clone(&config.startup_settings_manager);
                let trust_diags = Arc::clone(&project_trust_diagnostics);
                let override_flag = config.parsed.project_trust_override;
                let injected_selector = project_trust_context;
                let trust_prompt_mode = config.trust_prompt_mode;
                let mode = if is_initial_runtime {
                    trust_prompt_mode
                } else {
                    config.app_mode
                };
                ResourceLoaderReloadOptions {
                    resolve_project_trust: Some(Box::new(move |extensions_result| {
                        let trust_cwd = trust_cwd.clone();
                        let trust_store = Arc::clone(&trust_store);
                        let trust_cache = Arc::clone(&trust_cache);
                        let startup_settings = Arc::clone(&startup_settings);
                        let trust_diags = Arc::clone(&trust_diags);
                        let injected_selector = injected_selector.clone();
                        Box::pin(async move {
                            let default_trust = startup_settings.get_default_project_trust();
                            let default_ctx = Arc::new(create_project_trust_context(
                                trust_cwd.clone(),
                                mode,
                                Arc::clone(&startup_settings),
                                injected_selector.as_ref().map_or(
                                    is_initial_runtime && trust_prompt_mode == AppMode::Interactive,
                                    |selector| selector.has_ui(),
                                ),
                            ));
                            let gate = LoadedExtensionTrustGate::new(
                                &extensions_result,
                                &default_ctx,
                                None,
                            );
                            let report_error = |message: &str| {
                                trust_diags
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .push(AgentSessionRuntimeDiagnostic {
                                        kind: AgentSessionRuntimeDiagnosticKind::Warning,
                                        message: message.to_owned(),
                                    });
                            };
                            let selector_ref: &dyn crate::project_trust::ProjectTrustSelector =
                                match injected_selector.as_deref() {
                                    Some(selector) => selector,
                                    None => default_ctx.as_ref(),
                                };
                            let trusted = resolve_project_trusted(ResolveProjectTrustedOptions {
                                cwd: &trust_cwd,
                                trust_store: &trust_store,
                                trust_override: override_flag,
                                default_project_trust: Some(default_trust),
                                extension_gate: Some(&gate),
                                project_trust_context: selector_ref,
                                on_extension_error: Some(&report_error),
                            })
                            .await
                            .unwrap_or(false);
                            trust_cache
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .insert(trust_cwd, trusted);
                            trusted
                        })
                    })),
                }
            });

            let services = create_agent_session_services(CreateAgentSessionServicesOptions {
                lifecycle,
                cwd: cwd.clone(),
                agent_dir: Some(agent_dir),
                settings_manager: Some(runtime_settings_manager),
                model_runtime: None,
                model_runtime_signal: Some(timeout_token(DEFAULT_OPERATION_TIMEOUT_MS)),
                extension_flag_values: Some(ordered_extension_flag_values(&config.parsed)),
                resource_loader_options: Some(DefaultResourceLoaderOptions {
                    cwd,
                    agent_dir: String::new(),
                    additional_extension_paths: config.resolved_extension_paths.clone(),
                    additional_skill_paths: config.resolved_skill_paths.clone(),
                    additional_prompt_template_paths: config.resolved_prompt_template_paths.clone(),
                    additional_theme_paths: config.resolved_theme_paths.clone(),
                    no_extensions: config.parsed.no_extensions,
                    extension_factories: config.extension_factories.clone(),
                    no_skills: config.parsed.no_skills,
                    no_prompt_templates: config.parsed.no_prompt_templates,
                    no_themes: config.parsed.no_themes,
                    no_context_files: config.parsed.no_context_files,
                    system_prompt: config.parsed.system_prompt.clone(),
                    append_system_prompt: config.parsed.append_system_prompt.clone(),
                    theme_load_fn: Some(validated_theme_load_fn()),
                    env: Some((config.effective_env)()),
                    ..DefaultResourceLoaderOptions::default()
                }),
                resource_loader_reload_options: reload_options,
                offline: config.offline_mode,
            })
            .await
            .map_err(CreateAgentSessionError::ModelRuntime)?;

            let mut diagnostics = project_trust_diagnostics
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            diagnostics.extend(services.diagnostics.clone());
            {
                let mut settings = crate::core::agent_session::lock(&services.settings_manager);
                diagnostics.extend(map_settings_diagnostics(collect_settings_diagnostics(
                    &mut settings,
                )));
            }
            let extension_errors = crate::core::agent_session::lock(&services.resource_loader)
                .as_ref()
                .map(|loader| loader.get_extensions().errors)
                .unwrap_or_default();
            for error in extension_errors {
                diagnostics.push(AgentSessionRuntimeDiagnostic {
                    kind: AgentSessionRuntimeDiagnosticKind::Error,
                    message: format!(
                        "Failed to load extension \"{}\": {}",
                        error.path, error.error
                    ),
                });
            }

            let model_patterns = config.parsed.models.clone().or_else(|| {
                crate::core::agent_session::lock(&services.settings_manager).get_enabled_models()
            });
            let scoped_models = match model_patterns.as_deref() {
                Some(patterns) if !patterns.is_empty() => {
                    let signal = timeout_token(DEFAULT_OPERATION_TIMEOUT_MS);
                    resolve_model_scope(
                        patterns,
                        &services.model_runtime,
                        Some(&AuthOptions {
                            signal: Some(signal),
                        }),
                    )
                    .await
                }
                _ => Vec::new(),
            };
            let has_existing_session = !session_manager.build_session_context().messages.is_empty();
            let BuiltSessionOptions {
                options: session_options,
                cli_thinking_from_model,
                diagnostics: session_option_diagnostics,
            } = {
                let settings = crate::core::agent_session::lock(&services.settings_manager);
                build_session_options(
                    &config.parsed,
                    &scoped_models,
                    has_existing_session,
                    &services.model_runtime,
                    &settings,
                    services.lifecycle.clone(),
                )
            };
            diagnostics.extend(session_option_diagnostics);

            if let Some(api_key) = config.parsed.api_key.as_deref() {
                if let Some(model) = &session_options.model {
                    if let Err(error) = services
                        .model_runtime
                        .set_runtime_api_key(&model.provider.0, api_key.to_owned(), None)
                        .await
                    {
                        diagnostics.push(AgentSessionRuntimeDiagnostic {
                            kind: AgentSessionRuntimeDiagnosticKind::Error,
                            message: error.to_string(),
                        });
                    }
                } else {
                    diagnostics.push(AgentSessionRuntimeDiagnostic {
                        kind: AgentSessionRuntimeDiagnosticKind::Error,
                        message: "--api-key requires a model to be specified via --model, --provider/--model, or --models".to_owned(),
                    });
                }
            }

            let services_for_result = services.clone();
            let created =
                create_agent_session_from_services(CreateAgentSessionFromServicesOptions {
                    services,
                    session_manager,
                    session_start_event,
                    model: session_options.model,
                    thinking_level: session_options.thinking_level,
                    scoped_models: session_options.scoped_models,
                    tools: session_options.tools,
                    exclude_tools: session_options.exclude_tools,
                    no_tools: session_options.no_tools,
                    custom_tools: session_options.custom_tools,
                })
                .await?;

            let cli_thinking_override = config.parsed.thinking.is_some() || cli_thinking_from_model;
            if created.session.model().is_some() && cli_thinking_override {
                let level: ThinkingLevel = created.session.thinking_level();
                created
                    .session
                    .set_thinking_level(level, ModelMutationOptions::default())
                    .map_err(|error| {
                        created
                            .session
                            .report_manager_access_failure("startup_thinking", error);
                        CreateAgentSessionError::SessionManager(
                            crate::session_manager::SessionManagerError::ManagerAccess(error),
                        )
                    })?;
            }

            Ok(CreateAgentSessionRuntimeResult {
                session: created.session,
                extensions_result: created.extensions_result,
                model_fallback_message: created.model_fallback_message,
                services: services_for_result,
                diagnostics,
            })
        })
    })
}
