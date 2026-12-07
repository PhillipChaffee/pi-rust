use std::sync::{Arc, Mutex, PoisonError};

use crate::core::runtime_terminal::RuntimeTerminal;

use super::SessionManager;

#[cfg(test)]
mod tests;

/// Installed manager memory is unavailable while native setup owns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagerAccessError {
    /// A setup callback has exclusive ownership.
    CheckedOut,
    /// Setup ended without returning authoritative memory.
    OwnershipInterrupted,
}

impl std::fmt::Display for ManagerAccessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::CheckedOut => "Session manager is checked out for native setup",
            Self::OwnershipInterrupted => "Session manager ownership was interrupted",
        })
    }
}

impl std::error::Error for ManagerAccessError {}

type LeaseToken = Arc<()>;

#[derive(Debug)]
enum ManagerOwnership {
    Host(Box<SessionManager>),
    Child(LeaseToken),
    Interrupted,
}

#[derive(Debug)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "the private ownership module re-exports this type at crate scope"
)]
pub(crate) struct SessionManagerCell {
    state: Mutex<ManagerOwnership>,
    terminal: RuntimeTerminal,
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "the private ownership module re-exports this type at crate scope"
)]
pub(crate) struct SessionManagerLease {
    cell: Arc<SessionManagerCell>,
    token: LeaseToken,
    settled: bool,
}

impl SessionManagerCell {
    pub(crate) fn new(manager: SessionManager, terminal: RuntimeTerminal) -> Self {
        Self {
            state: Mutex::new(ManagerOwnership::Host(Box::new(manager))),
            terminal,
        }
    }

    pub(crate) fn with<R>(
        &self,
        read: impl FnOnce(&SessionManager) -> R,
    ) -> Result<R, ManagerAccessError> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match &*state {
            ManagerOwnership::Host(manager) => Ok(read(manager)),
            ManagerOwnership::Child(_) => Err(ManagerAccessError::CheckedOut),
            ManagerOwnership::Interrupted => Err(ManagerAccessError::OwnershipInterrupted),
        }
    }

    pub(crate) fn with_mut<R>(
        &self,
        update: impl FnOnce(&mut SessionManager) -> R,
    ) -> Result<R, ManagerAccessError> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match &mut *state {
            ManagerOwnership::Host(manager) => Ok(update(manager)),
            ManagerOwnership::Child(_) => Err(ManagerAccessError::CheckedOut),
            ManagerOwnership::Interrupted => Err(ManagerAccessError::OwnershipInterrupted),
        }
    }

    pub(crate) fn checkout(
        self: &Arc<Self>,
    ) -> Result<(SessionManagerLease, SessionManager), ManagerAccessError> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match &*state {
            ManagerOwnership::Child(_) => return Err(ManagerAccessError::CheckedOut),
            ManagerOwnership::Interrupted => return Err(ManagerAccessError::OwnershipInterrupted),
            ManagerOwnership::Host(_) => {}
        }
        let token = Arc::new(());
        let ManagerOwnership::Host(manager) =
            std::mem::replace(&mut *state, ManagerOwnership::Child(Arc::clone(&token)))
        else {
            unreachable!("ownership was checked while holding the same lock");
        };
        drop(state);
        Ok((
            SessionManagerLease {
                cell: Arc::clone(self),
                token,
                settled: false,
            },
            *manager,
        ))
    }
}

impl SessionManagerLease {
    pub(crate) fn adopt(mut self, manager: SessionManager) -> Result<(), ManagerAccessError> {
        let mut state = self
            .cell
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if matches!(&*state, ManagerOwnership::Child(token) if Arc::ptr_eq(token, &self.token)) {
            *state = ManagerOwnership::Host(Box::new(manager));
            drop(state);
            self.settled = true;
            Ok(())
        } else {
            Err(ManagerAccessError::OwnershipInterrupted)
        }
    }
}

impl Drop for SessionManagerLease {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let interrupted = {
            let mut state = self
                .cell
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if matches!(&*state, ManagerOwnership::Child(token) if Arc::ptr_eq(token, &self.token))
            {
                *state = ManagerOwnership::Interrupted;
                true
            } else {
                false
            }
        };
        if interrupted {
            self.cell
                .terminal
                .report("native setup", ManagerAccessError::OwnershipInterrupted);
        }
    }
}
