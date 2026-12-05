//! Startup trust prompts at upstream pin
//! `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759` (#184).

use std::io::{IsTerminal, Write};
use std::sync::Arc;

use futures_util::future::LocalBoxFuture;
use pi_ai::types::BoxedFuture;

use super::startup_ui::{show_startup_input, show_startup_selector};
use crate::project_trust::AppMode;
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
#[derive(Debug)]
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

impl ProjectTrustSelector for ProjectTrustContext {
    fn has_ui(&self) -> bool {
        self.has_ui
    }

    fn select(&self, prompt: String, options: Vec<String>) -> BoxedFuture<'static, Option<String>> {
        if !self.can_prompt() {
            return Box::pin(async { None });
        }
        let ui = Arc::clone(&self.ui);
        // The resolver requires a Send future; the TUI owns Rc components and
        // must stay on one thread for its entire lifetime.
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

#[cfg(test)]
mod tests;
