//! Typed session replacement requests and request-bound native setup authority.

use std::sync::Arc;

use crate::core::agent_session_runtime::AgentSessionRuntimeError;
use crate::session_manager::{ManagerAccessError, SessionManagerCell, transfer::ManagerTransfer};

use super::host::v2::{
    CallbackOutcome,
    transport::{AppliedRequest, RequestContext},
};

/// New-session work keeps native routing separate from inline callbacks.
#[derive(Debug)]
pub enum NewSessionInvocation {
    /// An in-process extension's setup and continuation.
    Inline(super::runner::NewSessionOptions),
    /// A validated native command's new-session request.
    Native(NativeNewSessionRequest),
}

/// A native request cannot be constructed without an admitted transport scope.
#[derive(Debug)]
pub struct NativeNewSessionRequest {
    pub(crate) parent_session: Option<String>,
    pub(crate) has_setup: bool,
    pub(crate) route: NativeLifecycleRoute,
}

/// Request-bound causal routing on one native connection.
#[derive(Clone)]
pub struct NativeLifecycleRoute {
    context: Arc<RequestContext>,
    connection: Arc<()>,
}

impl std::fmt::Debug for NativeLifecycleRoute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeLifecycleRoute")
            .finish_non_exhaustive()
    }
}

impl NativeLifecycleRoute {
    pub(crate) fn new(context: RequestContext, connection: Arc<()>) -> Self {
        Self {
            context: Arc::new(context),
            connection,
        }
    }

    pub(crate) fn belongs_to(&self, connection: &Arc<()>) -> bool {
        Arc::ptr_eq(&self.connection, connection)
    }

    pub(crate) async fn event(
        &self,
        channel: String,
        payload: serde_json::Value,
        context: super::runtime::HandlerContext,
    ) -> Result<
        super::host::v2::transport::DispatchTicket,
        super::host::v2::transport::TransportError,
    > {
        self.context.event_scoped(channel, payload, context).await
    }

    pub(crate) async fn installed(&self) -> Result<AppliedRequest, AgentSessionRuntimeError> {
        self.context
            .applied()
            .await
            .map_err(|error| AgentSessionRuntimeError::Message(format!("{error:?}")))
    }

    pub(crate) async fn setup(
        &self,
        applied: &AppliedRequest,
        cell: Arc<SessionManagerCell>,
    ) -> Result<(), AgentSessionRuntimeError> {
        let (lease, manager): (crate::session_manager::SessionManagerLease, _) = cell.checkout()?;
        let completion = applied
            .setup(ManagerTransfer::take(manager))
            .await
            .map_err(|_| {
                AgentSessionRuntimeError::ManagerAccess(ManagerAccessError::OwnershipInterrupted)
            })?;
        lease.adopt(completion.manager.restore())?;
        match completion.outcome {
            CallbackOutcome::Ok => Ok(()),
            CallbackOutcome::Error(error) => Err(AgentSessionRuntimeError::Message(error.message)),
        }
    }
}
