//! Child callback contracts, without a transport or runtime binding.

use std::sync::Arc;

use pi_ai::types::{BoxedFuture, UserContent};

use crate::extensions::reasons::CustomMessagePayload;
use crate::extensions::runner::SessionReplaceOutcome;
use crate::session_manager::{SessionManager, transfer::ManagerTransfer};

use super::{
    CallbackOutcome, ForkPosition, RemoteError, SendMessageOptions, SendUserMessageOptions,
};

/// Concrete synchronous reads/mutations borrow the exclusive transferred manager.
///
/// Persistence executes immediately on the shared local filesystem. Returning
/// `Err` preserves partial memory and filesystem effects, not a rollback.
pub type SetupCallback = Arc<
    dyn for<'a> Fn(&'a mut SessionManager) -> BoxedFuture<'a, Result<(), String>> + Send + Sync,
>;

/// Explicit fresh command continuation, including nested replacement.
pub type WithSessionCallback =
    Arc<dyn Fn(Arc<dyn Continuation>) -> BoxedFuture<'static, Result<(), String>> + Send + Sync>;

/// Child new-session arguments hide all registration and invocation identities.
#[derive(Clone, Default)]
pub struct NewSessionOptions {
    /// Upstream `parentSession`.
    pub parent_session: Option<String>,
    /// Runs after the replacement is applied, before message rebuilding.
    pub setup: Option<SetupCallback>,
    /// Runs after rebinding and session_start.
    pub with_session: Option<WithSessionCallback>,
}

/// Child fork arguments.
#[derive(Clone, Default)]
pub struct ForkOptions {
    /// Omission preserves the runtime default.
    pub position: Option<ForkPosition>,
    /// Fresh explicit continuation.
    pub with_session: Option<WithSessionCallback>,
}

/// Child tree-navigation arguments preserve omission separately from false.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NavigateTreeOptions {
    /// Request summarization.
    pub summarize: Option<bool>,
    /// Upstream `customInstructions`.
    pub custom_instructions: Option<String>,
    /// Replace rather than append instructions.
    pub replace_instructions: Option<bool>,
    /// Optional label.
    pub label: Option<String>,
}

/// Child switch-session arguments.
#[derive(Clone, Default)]
pub struct SwitchSessionOptions {
    /// Fresh explicit continuation.
    pub with_session: Option<WithSessionCallback>,
}

impl std::fmt::Debug for NewSessionOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NewSessionOptions")
            .field("parent_session", &self.parent_session)
            .field("setup", &self.setup.is_some())
            .field("with_session", &self.with_session.is_some())
            .finish()
    }
}

impl std::fmt::Debug for ForkOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ForkOptions")
            .field("position", &self.position)
            .field("with_session", &self.with_session.is_some())
            .finish()
    }
}

impl std::fmt::Debug for SwitchSessionOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SwitchSessionOptions")
            .field("with_session", &self.with_session.is_some())
            .finish()
    }
}

/// Inactive binding contract, not a functioning v2 client.
///
/// A future SDK implementation captures an immutable validated scope. Every
/// operation checks current-generation authority; completion uses recorded
/// ownership instead. Implementations must not route lifecycle through v1.
pub trait CommandContext: Send + Sync {
    /// Await idle.
    ///
    /// # Errors
    /// Reports stale context, cancellation, or runtime failure.
    fn wait_for_idle(&self) -> BoxedFuture<'_, Result<(), String>>;
    /// Apply a replacement and await both offered callbacks.
    ///
    /// # Errors
    /// Callback failure keeps the replacement and returned setup state.
    fn new_session(
        &self,
        options: NewSessionOptions,
    ) -> BoxedFuture<'_, Result<SessionReplaceOutcome, String>>;
    /// Fork and await the explicit continuation.
    ///
    /// # Errors
    /// Reports stale context, cancellation, or callback/runtime failure.
    fn fork(
        &self,
        entry_id: String,
        options: ForkOptions,
    ) -> BoxedFuture<'_, Result<SessionReplaceOutcome, String>>;
    /// Navigate with upstream summary options.
    ///
    /// # Errors
    /// Reports stale context, cancellation, or runtime failure.
    fn navigate_tree(
        &self,
        target_id: String,
        options: NavigateTreeOptions,
    ) -> BoxedFuture<'_, Result<SessionReplaceOutcome, String>>;
    /// Switch files and await the explicit continuation.
    ///
    /// # Errors
    /// Failure does not undo the replacement or nested replacements.
    fn switch_session(
        &self,
        path: String,
        options: SwitchSessionOptions,
    ) -> BoxedFuture<'_, Result<SessionReplaceOutcome, String>>;
    /// Reload and invalidate the captured context.
    ///
    /// # Errors
    /// Reports stale context, cancellation, or runtime failure.
    fn reload(&self) -> BoxedFuture<'_, Result<(), String>>;
}

/// Full command-capable replacement continuation, never a notification.
pub trait Continuation: CommandContext {
    /// Await custom-message delivery.
    ///
    /// # Errors
    /// Reports stale context, cancellation, or delivery failure.
    fn send_message(
        &self,
        message: CustomMessagePayload,
        options: Option<SendMessageOptions>,
    ) -> BoxedFuture<'_, Result<(), String>>;
    /// Await user-message delivery using the narrower user delivery schema.
    ///
    /// # Errors
    /// Reports stale context, cancellation, or delivery failure.
    fn send_user_message(
        &self,
        content: UserContent,
        options: Option<SendUserMessageOptions>,
    ) -> BoxedFuture<'_, Result<(), String>>;
}

/// Exact state and callback outcome are independent, including ordinary errors.
#[derive(Clone, Debug, PartialEq)]
pub struct SetupCompletion {
    /// Must be adopted before success or error is propagated.
    pub manager: ManagerTransfer,
    /// Ordinary error is not cancellation or interrupted ownership.
    pub outcome: CallbackOutcome,
}

/// Runs a borrowed concrete callback and unconditionally returns its final state.
///
/// No replay, flush, rollback, filesystem read, or constructor occurs at the
/// transfer boundary. Panic, killed futures, EOF, and unencodable completions
/// cannot recover unreported memory; existing filesystem effects remain.
pub async fn invoke_setup(callback: &SetupCallback, state: ManagerTransfer) -> SetupCompletion {
    let mut manager = state.restore();
    let outcome = match callback(&mut manager).await {
        Ok(()) => CallbackOutcome::Ok,
        Err(message) => CallbackOutcome::Error(RemoteError {
            code: "setup_failed".to_owned(),
            message,
            stack: None,
        }),
    };
    SetupCompletion {
        manager: ManagerTransfer::take(manager),
        outcome,
    }
}
