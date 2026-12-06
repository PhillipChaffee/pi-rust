use std::sync::Arc;

use super::{ManagerAccessError, SessionManager, SessionManagerCell};

/// Live access to the installed replacement manager during new-session setup.
///
/// Mutations remain visible even if setup fails or its future is dropped.
#[derive(Clone, Debug)]
pub struct SetupSessionManager {
    inner: Arc<SessionManagerCell>,
}

impl SetupSessionManager {
    pub(crate) const fn new(inner: Arc<SessionManagerCell>) -> Self {
        Self { inner }
    }

    /// Access the manager without holding its lock across an await.
    ///
    /// The closure must not re-enter this handle or other accessors of the same
    /// session manager. Poisoned locks recover their contained manager.
    /// # Errors
    /// Returns an availability error while native setup owns the manager or
    /// after that ownership is interrupted.
    pub fn with_manager<R>(
        &self,
        update: impl FnOnce(&mut SessionManager) -> R,
    ) -> Result<R, ManagerAccessError> {
        self.inner.with_mut(update)
    }
}
