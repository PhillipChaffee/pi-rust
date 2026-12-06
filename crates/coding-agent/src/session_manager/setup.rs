use std::sync::{Arc, Mutex, PoisonError};

use super::SessionManager;

/// Live access to the installed replacement manager during new-session setup.
///
/// Mutations remain visible even if setup fails or its future is dropped.
#[derive(Clone, Debug)]
pub struct SetupSessionManager {
    inner: Arc<Mutex<SessionManager>>,
}

impl SetupSessionManager {
    pub(crate) const fn new(inner: Arc<Mutex<SessionManager>>) -> Self {
        Self { inner }
    }

    /// Access the manager without holding its lock across an await.
    ///
    /// The closure must not re-enter this handle or other accessors of the same
    /// session manager. Poisoned locks recover their contained manager.
    pub fn with_manager<R>(&self, update: impl FnOnce(&mut SessionManager) -> R) -> R {
        let mut manager = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        update(&mut manager)
    }
}
