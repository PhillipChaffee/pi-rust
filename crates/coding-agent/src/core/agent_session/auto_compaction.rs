//! Threshold and overflow compaction, plus the abort handles.

use std::sync::atomic::Ordering;

use super::helpers::model_key;
use super::lock;
use super::types::AgentSessionEvent;
use crate::extensions::reasons::CompactionReason;
use crate::session_manager::FileEntry;
use crate::session_manager::SessionEntry;
use crate::settings_manager::SettingsStorage;
use tokio_util::sync::CancellationToken;

impl<S: SettingsStorage + 'static> super::AgentSession<S> {
    /// The post-turn compaction ladder, upstream's `_checkCompaction`.
    #[expect(
        clippy::suspicious_operation_groupings,
        reason = "the assistant carries `model`, not `id`; the comparison is upstream's"
    )]
    /// The post-turn compaction ladder, upstream's `_checkCompaction`.
    /// Hidden from docs; the auto-compaction suite drives it directly.
    #[doc(hidden)]
    pub async fn check_compaction(
        &self,
        message: &pi_ai::types::AssistantMessage,
        skip_aborted_check: bool,
    ) -> Result<bool, crate::session_manager::ManagerAccessError> {
        self.manager_read(|_| ())?;
        let Some(model) = self.model() else {
            return Ok(false);
        };
        let settings =
            { lock(&self.settings_manager).get_compaction_settings(Some(&model_key(&model))) };
        let Ok(settings) = settings else {
            return Ok(false);
        };
        if !settings.enabled {
            return Ok(false);
        }
        if skip_aborted_check && message.stop_reason == pi_ai::types::StopReason::Aborted {
            return Ok(false);
        }
        let same_model = model.provider.0 == message.provider.0 && model.id == message.model;
        let compaction_timestamp = self.latest_compaction_timestamp()?;
        if compaction_timestamp.is_some_and(|timestamp| message.timestamp <= timestamp) {
            return Ok(false);
        }
        let overflow = same_model
            && pi_ai::utils::overflow::is_context_overflow(message, Some(model.context_window));
        let recoverable =
            same_model && pi_ai::utils::overflow::is_recoverable_length(message, model.max_tokens);
        if overflow || recoverable {
            if message.stop_reason == pi_ai::types::StopReason::Stop {
                return self
                    .run_auto_compaction(CompactionReason::Overflow, false)
                    .await;
            }
            if self.overflow_recovery_attempted.load(Ordering::Relaxed) {
                let error_message = if overflow {
                    "Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model."
                } else {
                    "Truncated response recovery failed after one compact-and-retry attempt."
                };
                self.emit(AgentSessionEvent::CompactionEnd {
                    reason: CompactionReason::Overflow,
                    result: None,
                    aborted: false,
                    will_retry: false,
                    error_message: Some(error_message.to_owned()),
                });
                return Ok(false);
            }
            self.manager_read(|_| {
                self.overflow_recovery_attempted
                    .store(true, Ordering::Relaxed);
                self.drop_trailing_assistant();
            })?;
            return self
                .run_auto_compaction(CompactionReason::Overflow, true)
                .await;
        }
        let direct_tokens = crate::compaction::calculate_context_tokens(&message.usage);
        let tokens =
            if message.stop_reason == pi_ai::types::StopReason::Error || direct_tokens == 0 {
                let estimate =
                    crate::compaction::estimate_context_tokens(&self.agent.state().messages);
                if let Some(index) = estimate.last_usage_index
                    && let Some(timestamp) = compaction_timestamp
                {
                    let stale =
                        self.agent.state().messages.get(index).is_some_and(
                            |message| match message {
                                pi_agent_core::types::AgentMessage::Standard(
                                    pi_ai::types::Message::Assistant(assistant),
                                ) => assistant.timestamp <= timestamp,
                                _ => false,
                            },
                        );
                    if stale {
                        return Ok(false);
                    }
                }
                estimate.tokens
            } else {
                direct_tokens
            };
        if crate::compaction::should_compact(tokens, model.context_window, &settings) {
            return self
                .run_auto_compaction(CompactionReason::Threshold, false)
                .await;
        }
        Ok(false)
    }

    /// The latest compaction boundary's timestamp, in epoch milliseconds.
    fn latest_compaction_timestamp(
        &self,
    ) -> Result<Option<i64>, crate::session_manager::ManagerAccessError> {
        let timestamp = self.manager_read(|manager| {
            let branch = manager.get_branch(None);
            branch.iter().rev().find_map(|entry| match entry {
                FileEntry::Entry(SessionEntry::Compaction(compaction)) => {
                    Some(compaction.base.timestamp.clone())
                }
                _ => None,
            })
        })?;
        Ok(timestamp.and_then(|timestamp| {
            pi_agent_core::harness::session::jsonl::codec::parse_iso8601_millis(&timestamp)
        }))
    }

    /// Execute threshold or overflow compaction, upstream's
    /// `_runAutoCompaction`. Hidden from docs; the auto-compaction suite
    /// drives it directly.
    #[doc(hidden)]
    pub async fn run_auto_compaction(
        &self,
        reason: CompactionReason,
        will_retry: bool,
    ) -> Result<bool, crate::session_manager::ManagerAccessError> {
        let token = CancellationToken::new();
        self.manager_read(|_| {
            *lock(&self.auto_compaction_abort) = Some(token.clone());
        })?;
        self.emit(AgentSessionEvent::CompactionStart { reason });
        let outcome = self.compact_once(reason, None, &token, will_retry).await;
        *lock(&self.auto_compaction_abort) = None;
        self.resolve_idle_wait_if_idle();
        match outcome {
            Ok(Some(result)) => {
                self.emit(AgentSessionEvent::CompactionEnd {
                    reason,
                    result: Some(result),
                    aborted: false,
                    will_retry,
                    error_message: None,
                });
                if will_retry {
                    self.manager_read(|_| self.drop_trailing_assistant())?;
                    return Ok(true);
                }
                Ok(self.agent.has_queued_messages())
            }
            Ok(None) => Ok(false),
            Err(super::SessionOperationError::ManagerAccess(error)) => Err(error),
            Err(super::SessionOperationError::Operation(error)) => {
                let aborted = error == "Compaction cancelled";
                self.emit(AgentSessionEvent::CompactionEnd {
                    reason,
                    result: None,
                    aborted,
                    will_retry: false,
                    error_message: (!aborted).then(|| format!("Auto-compaction failed: {error}")),
                });
                Ok(false)
            }
        }
    }

    pub(crate) fn drop_trailing_assistant(&self) {
        let mut state = self.agent.state();
        if matches!(
            state.messages.last(),
            Some(pi_agent_core::types::AgentMessage::Standard(
                pi_ai::types::Message::Assistant(_)
            ))
        ) {
            state.messages.pop();
        }
    }

    pub(crate) fn branch_entries(
        &self,
    ) -> Result<Vec<SessionEntry>, crate::session_manager::ManagerAccessError> {
        self.manager_read(|manager| {
            manager
                .get_branch(None)
                .into_iter()
                .filter_map(|entry| match entry {
                    FileEntry::Entry(entry) => Some(entry.clone()),
                    _ => None,
                })
                .collect()
        })
    }

    /// Cancel an in-progress compaction.
    pub fn abort_compaction(&self) {
        if let Some(token) = lock(&self.compaction_abort).as_ref() {
            token.cancel();
        }
        if let Some(token) = lock(&self.auto_compaction_abort).as_ref() {
            token.cancel();
        }
    }

    /// Cancel an in-progress branch summarization.
    pub fn abort_branch_summary(&self) {
        if let Some(token) = lock(&self.branch_summary_abort).as_ref() {
            token.cancel();
        }
    }

    pub(crate) fn summarization_callbacks(
        &self,
        reason: CompactionReason,
    ) -> pi_ai::utils::retry::RetryCallbacks {
        pi_ai::utils::retry::RetryCallbacks {
            on_retry_scheduled: Some(std::sync::Arc::new({
                let weak = self.self_weak();
                move |attempt, max_attempts, delay_ms, error_message| {
                    if let Some(session) = weak.upgrade() {
                        session.emit(AgentSessionEvent::SummarizationRetryScheduled {
                            attempt,
                            max_attempts,
                            delay_ms,
                            error_message: error_message.to_owned(),
                        });
                    }
                }
            })),
            on_retry_attempt_start: Some(std::sync::Arc::new({
                let weak = self.self_weak();
                move || {
                    if let Some(session) = weak.upgrade() {
                        session.emit(AgentSessionEvent::SummarizationRetryAttemptStart {
                            source: super::types::SummarizationSource::Compaction(reason),
                        });
                    }
                }
            })),
            on_retry_finished: Some(std::sync::Arc::new({
                let weak = self.self_weak();
                move |_success, _attempt, _error| {
                    if let Some(session) = weak.upgrade() {
                        session.emit(AgentSessionEvent::SummarizationRetryFinished);
                    }
                }
            })),
        }
    }
}
