//! Read-only state access and the session getters.

use std::sync::Arc;

use pi_ai::types::Model;

use super::lock;
use super::types::AgentSessionEvent;
use crate::extensions::runner::ExtensionRunner;
use crate::model_resolver::ScopedModel;
use crate::session_manager::ManagerAccessError;
use crate::settings_manager::SettingsStorage;

impl<S: SettingsStorage + 'static> super::AgentSession<S> {
    /// The session id.
    ///
    /// # Errors
    /// Returns an availability error when native setup owns or has lost the manager.
    pub fn session_id(&self) -> Result<String, ManagerAccessError> {
        self.manager_read(|manager| manager.session_id().to_owned())
    }

    /// The session file path, absent for in-memory sessions.
    ///
    /// # Errors
    /// Returns an availability error when native setup owns or has lost the manager.
    pub fn session_file(&self) -> Result<Option<String>, ManagerAccessError> {
        self.manager_read(|manager| manager.session_file().map(str::to_owned))
    }

    /// The session display name.
    ///
    /// # Errors
    /// Returns an availability error when native setup owns or has lost the manager.
    pub fn session_name(&self) -> Result<Option<String>, ManagerAccessError> {
        self.manager_read(crate::session_manager::SessionManager::get_session_name)
    }

    /// The session header, upstream's `sessionManager.getHeader()`.
    ///
    /// # Errors
    /// Returns an availability error when native setup owns or has lost the manager.
    pub fn session_header(
        &self,
    ) -> Result<Option<crate::session_manager::SessionHeader>, ManagerAccessError> {
        self.manager_read(|manager| manager.get_header().cloned())
    }

    /// The current leaf id, absent before any entry.
    ///
    /// # Errors
    /// Returns an availability error when native setup owns or has lost the manager.
    pub fn leaf_id(&self) -> Result<Option<String>, ManagerAccessError> {
        self.manager_read(|manager| manager.get_leaf_id().map(str::to_owned))
    }

    /// Clear the leaf pointer, upstream's `sessionManager.resetLeaf()`.
    ///
    /// # Errors
    /// Returns an availability error without changing the pointer when the manager is unavailable.
    pub fn reset_leaf(&self) -> Result<(), ManagerAccessError> {
        self.manager_update(crate::session_manager::SessionManager::reset_leaf)
    }

    /// The current model, returning `None` when the underlying agent holds
    /// its unset `unknown` placeholder model.
    #[must_use]
    pub fn model(&self) -> Option<Model> {
        let model = self.agent.state().model.clone();
        if is_unset_placeholder_model(&model) {
            None
        } else {
            Some(model)
        }
    }

    /// Whether [`Self::dispose`] has torn this session down.
    #[must_use]
    pub fn is_disposed(&self) -> bool {
        self.disposed.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The current thinking level.
    #[must_use]
    pub fn thinking_level(&self) -> pi_agent_core::types::ThinkingLevel {
        self.agent.state().thinking_level
    }

    /// The current effective system prompt.
    #[must_use]
    pub fn system_prompt(&self) -> String {
        self.agent.state().system_prompt.clone()
    }

    /// The scoped models.
    #[must_use]
    pub fn scoped_models(&self) -> Vec<ScopedModel> {
        lock(&self.scoped_models).clone()
    }

    /// Replace the scoped models.
    pub fn set_scoped_models(&self, models: Vec<ScopedModel>) {
        *lock(&self.scoped_models) = models;
    }

    /// Set the session display name.
    ///
    /// # Errors
    /// Returns an availability error without emitting a name change when the manager is unavailable.
    pub fn set_session_name(&self, name: &str) -> Result<(), ManagerAccessError> {
        let name = self.manager_update(|manager| {
            let _ = manager.append_session_info(name);
            manager.get_session_name()
        })?;
        self.emit(AgentSessionEvent::SessionInfoChanged { name: name.clone() });
        let runner = self.extension_runner();
        // The emit is fire-and-forget, upstream's `void emit`; a caller
        // outside a runtime (a sync UI thread) simply has no extension
        // handlers to reach.
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                runner
                    .emit(crate::extensions::events::ExtensionEvent::SessionInfoChanged { name })
                    .await;
            });
        }
        Ok(())
    }

    /// The extension runner.
    #[must_use]
    pub fn extension_runner(&self) -> Arc<ExtensionRunner> {
        Arc::clone(&lock(&self.extension_runner))
    }

    /// Whether extensions handle an event type.
    #[must_use]
    pub fn has_extension_handlers(&self, event_type: &str) -> bool {
        self.extension_runner().has_handlers(event_type)
    }

    /// The active tool names.
    #[must_use]
    pub fn active_tool_names(&self) -> Vec<String> {
        self.agent
            .state()
            .tools
            .iter()
            .map(|tool| tool.name().to_owned())
            .collect()
    }
}

fn is_unset_placeholder_model(model: &Model) -> bool {
    model.id == "unknown"
        && model.name == "unknown"
        && model.provider.0 == "unknown"
        && model.api.0 == "unknown"
        && model.base_url.is_empty()
        && model.context_window == 0
        && model.max_tokens == 0
}
