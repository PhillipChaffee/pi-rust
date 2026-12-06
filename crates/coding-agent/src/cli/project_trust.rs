use std::io::{IsTerminal, Write};
use std::sync::Arc;

use futures_util::future::LocalBoxFuture;
use pi_ai::types::BoxedFuture;

use super::startup_ui::{show_startup_input, show_startup_selector};
use crate::extensions::events::ExtensionEvent;
use crate::extensions::reasons::ExtensionMode;
use crate::extensions::results::ProjectTrustDecision;
use crate::extensions::runner::emit_project_trust_event;
use crate::extensions::runtime::{ContextActions, Extension, HandlerContext};
use crate::model_registry::ModelRegistry;
use crate::model_runtime::{CreateModelRuntimeOptions, ModelRuntime};
use crate::models_store::InMemoryCodingAgentModelsStore;
use crate::project_trust::{
    AppMode, ExtensionTrustEvent, ExtensionTrustGate, ExtensionTrustOutcome, ExtensionTrustResult,
};
use crate::resource_loader::ExtensionLoadResult;
use crate::session_manager::SessionManager;
use crate::settings_manager::{SettingsManager, SettingsStorage};
use crate::trust_manager::ProjectTrustSelector;

/// The extension-facing mode; interactive startup is exposed as `tui`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectTrustMode {
    /// Interactive terminal prompts.
    Tui,
    /// One-shot text output.
    Print,
    /// JSON events.
    Json,
    /// RPC transport.
    Rpc,
}

/// Notification severity; the default is upstream's `info`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TrustNotification {
    /// Cyan text.
    #[default]
    Info,
    /// Yellow text.
    Warning,
    /// Red text.
    Error,
}

/// Trust context before an interactive session exists.
#[derive(Clone, Debug)]
pub struct ProjectTrustContext {
    /// Working directory passed to extension trust handlers.
    pub cwd: String,
    /// Interactive startup is reported as `tui`, not `interactive`.
    pub mode: ProjectTrustMode,
    /// Host capability, independent of the mode.
    pub has_ui: bool,
    ui: Arc<dyn StartupPrompts>,
}

trait StartupPrompts: std::fmt::Debug + Send + Sync {
    fn select<'a>(
        &'a self,
        title: &'a str,
        options: Vec<String>,
    ) -> LocalBoxFuture<'a, Option<String>>;
    fn input<'a>(
        &'a self,
        title: &'a str,
        placeholder: Option<&'a str>,
    ) -> LocalBoxFuture<'a, Option<String>>;
}

struct StartupTrustUi<S: SettingsStorage>(Arc<SettingsManager<S>>);

impl<S: SettingsStorage> std::fmt::Debug for StartupTrustUi<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StartupTrustUi").field(&self.0).finish()
    }
}

impl<S: SettingsStorage> StartupPrompts for StartupTrustUi<S> {
    fn select<'a>(
        &'a self,
        title: &'a str,
        options: Vec<String>,
    ) -> LocalBoxFuture<'a, Option<String>> {
        Box::pin(show_startup_selector(
            &self.0,
            title,
            options
                .into_iter()
                .map(|label| (label.clone(), label))
                .collect(),
        ))
    }

    fn input<'a>(
        &'a self,
        title: &'a str,
        placeholder: Option<&'a str>,
    ) -> LocalBoxFuture<'a, Option<String>> {
        Box::pin(show_startup_input(&self.0, title, placeholder))
    }
}

/// Build the startup context without opening a terminal.
#[must_use]
pub fn create_project_trust_context<S: SettingsStorage + 'static>(
    cwd: String,
    mode: AppMode,
    settings_manager: Arc<SettingsManager<S>>,
    has_ui: bool,
) -> ProjectTrustContext {
    ProjectTrustContext {
        cwd,
        mode: match mode {
            AppMode::Interactive => ProjectTrustMode::Tui,
            AppMode::Print => ProjectTrustMode::Print,
            AppMode::Json => ProjectTrustMode::Json,
            AppMode::Rpc => ProjectTrustMode::Rpc,
        },
        has_ui,
        ui: Arc::new(StartupTrustUi(settings_manager)),
    }
}

impl ProjectTrustContext {
    const fn can_prompt(&self) -> bool {
        self.has_ui && matches!(self.mode, ProjectTrustMode::Tui)
    }

    /// Return `None` on cancellation or when interactive UI is unavailable.
    pub async fn select(&self, title: &str, options: Vec<String>) -> Option<String> {
        if !self.can_prompt() {
            return None;
        }
        self.ui.select(title, options).await
    }

    /// Cancellation and unavailable UI both refuse confirmation.
    pub async fn confirm(&self, title: &str, message: &str) -> bool {
        self.select(
            &format!("{title}\n{message}"),
            vec!["Yes".to_string(), "No".to_string()],
        )
        .await
        .as_deref()
            == Some("Yes")
    }

    /// Return `None` on cancellation or when interactive UI is unavailable.
    pub async fn input(&self, title: &str, placeholder: Option<&str>) -> Option<String> {
        if !self.can_prompt() {
            return None;
        }
        self.ui.input(title, placeholder).await
    }

    /// Text modes write to stderr even without UI; interactive startup is silent.
    pub fn notify(&self, message: &str, kind: TrustNotification) {
        let stderr = std::io::stderr();
        let _ = self.notify_to(message, kind, &mut stderr.lock(), stderr.is_terminal());
    }

    fn notify_to(
        &self,
        message: &str,
        kind: TrustNotification,
        writer: &mut dyn Write,
        color: bool,
    ) -> std::io::Result<()> {
        if self.mode == ProjectTrustMode::Tui {
            return Ok(());
        }
        if color {
            let code = match kind {
                TrustNotification::Info => 36,
                TrustNotification::Warning => 33,
                TrustNotification::Error => 31,
            };
            writeln!(writer, "\x1b[{code}m{message}\x1b[39m")
        } else {
            writeln!(writer, "{message}")
        }
    }
}

impl crate::extensions::host::UiCallHandler for ProjectTrustContext {
    fn call(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> BoxedFuture<'static, Result<serde_json::Value, crate::extensions::host::HostCallError>>
    {
        use crate::extensions::host::HostCallError;

        let context = self.clone();
        let method = method.to_owned();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                tokio::runtime::Handle::current().block_on(async move {
                    let params = params.unwrap_or(serde_json::Value::Null);
                    let text = |name: &str| {
                        params
                            .get(name)
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| {
                                HostCallError::new(
                                    "invalid_params",
                                    format!("missing string `{name}`"),
                                )
                            })
                    };
                    match method.as_str() {
                        "confirm" => Ok(serde_json::Value::Bool(
                            context.confirm(text("title")?, text("message")?).await,
                        )),
                        "select" => {
                            let options = serde_json::from_value(
                                params.get("options").cloned().unwrap_or_default(),
                            )
                            .map_err(|error| {
                                HostCallError::new("invalid_params", error.to_string())
                            })?;
                            Ok(context
                                .select(text("title")?, options)
                                .await
                                .map_or(serde_json::Value::Null, serde_json::Value::String))
                        }
                        "input" => Ok(context
                            .input(
                                text("title")?,
                                params
                                    .get("placeholder")
                                    .and_then(serde_json::Value::as_str),
                            )
                            .await
                            .map_or(serde_json::Value::Null, serde_json::Value::String)),
                        _ => Err(HostCallError::unknown_method(&method)),
                    }
                })
            })
            .await
            .map_err(|error| HostCallError::new("ui_error", error.to_string()))?
        })
    }
}

impl ProjectTrustSelector for ProjectTrustContext {
    fn has_ui(&self) -> bool {
        self.has_ui
    }

    fn select(&self, prompt: String, options: Vec<String>) -> BoxedFuture<'static, Option<String>> {
        if !self.can_prompt() {
            return Box::pin(async { None });
        }
        let ui = Arc::clone(&self.ui);
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                tokio::runtime::Handle::current().block_on(ui.select(&prompt, options))
            })
            .await
            .ok()
            .flatten()
        })
    }
}

/// Adapter implementing [`ExtensionTrustGate`] over the pre-trust extensions
/// loaded before project trust resolves.
pub struct LoadedExtensionTrustGate {
    extensions: Vec<Arc<Extension>>,
    cwd: String,
    mode: ExtensionMode,
    ui: Option<Arc<dyn crate::extensions::host::UiCallHandler>>,
    model_runtime: Option<ModelRuntime>,
}

impl std::fmt::Debug for LoadedExtensionTrustGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedExtensionTrustGate")
            .field("extensions", &self.extensions.len())
            .field("cwd", &self.cwd)
            .field("mode", &self.mode)
            .field("has_ui", &self.ui.is_some())
            .finish_non_exhaustive()
    }
}

impl LoadedExtensionTrustGate {
    /// Build a pre-trust gate over the loaded extensions and startup trust
    /// context.
    #[must_use]
    pub fn new(
        extensions_result: &ExtensionLoadResult,
        trust_context: &Arc<ProjectTrustContext>,
        model_runtime: Option<ModelRuntime>,
    ) -> Self {
        let extensions = extensions_result
            .extensions
            .iter()
            .filter_map(|entry| entry.record.clone())
            .collect();
        let mode = match trust_context.mode {
            ProjectTrustMode::Tui => ExtensionMode::Tui,
            ProjectTrustMode::Print => ExtensionMode::Print,
            ProjectTrustMode::Json => ExtensionMode::Json,
            ProjectTrustMode::Rpc => ExtensionMode::Rpc,
        };
        let ui = trust_context.has_ui.then(|| {
            let cloned = Arc::clone(trust_context);
            let handle: Arc<dyn crate::extensions::host::UiCallHandler> = cloned;
            handle
        });
        Self {
            extensions,
            cwd: trust_context.cwd.clone(),
            mode,
            ui,
            model_runtime,
        }
    }

    fn has_project_trust_handlers(&self) -> bool {
        self.extensions.iter().any(|extension| {
            extension
                .handlers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get("project_trust")
                .is_some_and(|handlers| !handlers.is_empty())
        })
    }
}

impl ExtensionTrustGate for LoadedExtensionTrustGate {
    fn emit_project_trust<'a>(
        &'a self,
        event: &'a ExtensionTrustEvent,
    ) -> BoxedFuture<'a, ExtensionTrustResult> {
        Box::pin(async move {
            if !self.has_project_trust_handlers() {
                return (None, Vec::new());
            }
            let model_runtime = if let Some(runtime) = &self.model_runtime {
                runtime.clone()
            } else {
                let Ok(runtime) = ModelRuntime::create(CreateModelRuntimeOptions {
                    credentials: Some(Arc::new(crate::auth_storage::AuthStorage::<
                        crate::auth_storage::InMemoryAuthStorageBackend,
                    >::in_memory(
                        &serde_json::Map::new()
                    ))),
                    models_path: Some(None),
                    models_store: Some(Arc::new(InMemoryCodingAgentModelsStore::default())),
                    allow_model_network: false,
                    refresh_on_create: Some(false),
                    offline: true,
                    ..CreateModelRuntimeOptions::default()
                })
                .await
                else {
                    return (None, Vec::new());
                };
                runtime
            };
            let Ok(session_manager) = SessionManager::in_memory(Some(&self.cwd), None, None) else {
                return (None, Vec::new());
            };
            let context = HandlerContext::new(
                self.cwd.clone(),
                self.mode,
                self.ui.clone(),
                session_manager,
                ModelRegistry::new(model_runtime),
                Arc::new(|| Ok(())),
                Arc::new(ContextActions::default()),
            );
            let outcome = emit_project_trust_event(
                &self.extensions,
                ExtensionEvent::ProjectTrust {
                    cwd: event.cwd.clone(),
                },
                context,
            )
            .await;
            let mapped_result = outcome.result.and_then(|result| match result.trusted {
                Some(ProjectTrustDecision::Yes) => Some(ExtensionTrustOutcome {
                    trusted_is_yes: true,
                    remember: result.remember.unwrap_or(false),
                }),
                Some(ProjectTrustDecision::No) => Some(ExtensionTrustOutcome {
                    trusted_is_yes: false,
                    remember: result.remember.unwrap_or(false),
                }),
                Some(ProjectTrustDecision::Undecided) | None => None,
            });
            let errors = outcome
                .errors
                .into_iter()
                .map(|error| (error.extension_path, error.error))
                .collect();
            (mapped_result, errors)
        })
    }
}

#[cfg(test)]
mod tests;
