//! Manager-independent ownership notifications and shared runtime cleanup state.

use crate::session_manager::ManagerAccessError;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

#[cfg(test)]
mod tests;

#[cfg(test)]
type ControllerSession =
    super::agent_session::AgentSession<crate::settings_manager::InMemorySettingsStorage>;

#[cfg(test)]
pub(crate) struct ControllerFixture {
    _root: tempfile::TempDir,
    lifecycle: RuntimeLifecycle,
    fail_factory: Arc<std::sync::atomic::AtomicBool>,
    installed: Arc<Mutex<Option<Arc<ControllerSession>>>>,
    entered: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

type Cleanup = Arc<dyn Fn() -> pi_ai::types::BoxedFuture<'static, ()> + Send + Sync>;

pub(crate) struct DialogRegistration {
    _live: Arc<()>,
}

struct Registration {
    live: Box<dyn Fn() -> bool + Send + Sync>,
    cleanup: Cleanup,
}

/// Completion of manager-independent cancellation.
#[derive(Clone, Debug, Default)]
pub struct CleanupReport {
    /// Registered resource cancellation callbacks invoked.
    pub cancelled: usize,
    /// Children whose independent supervisor completed wait.
    pub reaped: usize,
    /// Children whose supervisor reported a wait failure.
    pub reap_failed: usize,
    /// Children still owned by their supervisor at the shutdown deadline.
    pub reaping_incomplete: usize,
}

impl CleanupReport {
    pub(crate) fn ensure_reaped(&self) -> Result<(), String> {
        if self.reap_failed != 0 || self.reaping_incomplete != 0 {
            return Err(format!(
                "Native host cleanup failed: {} child waits failed, {} children still reaping",
                self.reap_failed, self.reaping_incomplete
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum CleanupCompletion {
    Completed(CleanupReport),
    CoordinatorInterrupted,
}

impl CleanupCompletion {
    pub(crate) fn ensure_reaped(&self) -> Result<(), String> {
        match self {
            Self::Completed(report) => report.ensure_reaped(),
            Self::CoordinatorInterrupted => Err(
                "Native host cleanup coordinator interrupted; child reaping is unconfirmed"
                    .to_owned(),
            ),
        }
    }
}

#[derive(Default)]
struct CleanupCompletionCell {
    value: OnceLock<CleanupCompletion>,
    changed: tokio::sync::Notify,
}

impl CleanupCompletionCell {
    async fn wait(&self) -> CleanupCompletion {
        loop {
            let notified = self.changed.notified();
            if let Some(completion) = self.value.get() {
                return completion.clone();
            }
            notified.await;
        }
    }

    fn publish(&self, completion: CleanupCompletion) {
        self.value.get_or_init(|| completion);
        self.changed.notify_waiters();
    }
}

struct CleanupPublisher {
    cell: Option<Arc<CleanupCompletionCell>>,
}

impl CleanupPublisher {
    const fn new(cell: Arc<CleanupCompletionCell>) -> Self {
        Self { cell: Some(cell) }
    }

    fn complete(mut self, report: CleanupReport) {
        if let Some(cell) = self.cell.take() {
            cell.publish(CleanupCompletion::Completed(report));
        }
    }
}

impl Drop for CleanupPublisher {
    fn drop(&mut self) {
        if let Some(cell) = self.cell.take() {
            cell.publish(CleanupCompletion::CoordinatorInterrupted);
        }
    }
}

/// Shared terminal notification and cleanup ownership across replacements.
#[derive(Clone)]
pub struct RuntimeLifecycle {
    inner: Arc<LifecycleState>,
    _owner: Arc<LifecycleOwner>,
}

struct LifecycleOwner(RuntimeTerminal);

impl Drop for LifecycleOwner {
    fn drop(&mut self) {
        self.0.stop(RuntimeStopReason::OuterOwnerDropped);
    }
}

struct LifecycleState {
    terminal: RuntimeTerminal,
    started: Mutex<bool>,
    cancellations: Mutex<Vec<Registration>>,
    finished: Arc<CleanupCompletionCell>,
    processes: Mutex<ProcessRegistry>,
    #[cfg(test)]
    admitted_pids: Mutex<Vec<i32>>,
}

#[derive(Default)]
struct ProcessRegistry {
    pending: Vec<crate::extensions::host::v2::transport::ProcessHandle>,
    completed: CleanupReport,
}

impl std::fmt::Debug for RuntimeLifecycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeLifecycle").finish_non_exhaustive()
    }
}

impl Default for RuntimeLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeLifecycle {
    /// Construct synchronous state without requiring an executor.
    #[must_use]
    pub fn new() -> Self {
        let terminal = RuntimeTerminal::new();
        Self {
            inner: Arc::new(LifecycleState {
                terminal: terminal.clone(),
                started: Mutex::new(false),
                cancellations: Mutex::new(Vec::new()),
                finished: Arc::new(CleanupCompletionCell::default()),
                processes: Mutex::new(ProcessRegistry::default()),
                #[cfg(test)]
                admitted_pids: Mutex::new(Vec::new()),
            }),
            _owner: Arc::new(LifecycleOwner(terminal)),
        }
    }

    pub(crate) fn terminal(&self) -> RuntimeTerminal {
        self.inner.terminal.clone()
    }

    pub(crate) fn ensure_started(&self) -> Result<(), String> {
        if self.is_stopping() {
            return Err("Session runtime is stopping".to_owned());
        }
        let mut started = self
            .inner
            .started
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if *started {
            return Ok(());
        }
        let handle = tokio::runtime::Handle::try_current().map_err(|error| error.to_string())?;
        let mut notices = self.inner.terminal.subscribe();
        let inner = self.inner.clone();
        let publisher = CleanupPublisher::new(inner.finished.clone());
        handle.spawn(async move {
            loop {
                let stopping = matches!(
                    *notices.borrow_and_update(),
                    RuntimeNoticeState::Stopping(_)
                );
                if stopping {
                    let cancellations: Vec<_> = std::mem::take(
                        &mut *inner
                            .cancellations
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner),
                    )
                    .into_iter()
                    .filter(|entry| (entry.live)())
                    .collect();
                    let registry = std::mem::take(
                        &mut *inner
                            .processes
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner),
                    );
                    let processes = registry.pending;
                    for process in &processes {
                        process.shutdown();
                    }
                    let cancelled = cancellations.len();
                    futures_util::future::join_all(
                        cancellations.into_iter().map(|entry| (entry.cleanup)()),
                    )
                    .await;
                    let mut report = registry.completed;
                    report.cancelled = cancelled;
                    for result in futures_util::future::join_all(
                        processes
                            .iter()
                            .map(crate::extensions::host::v2::transport::ProcessHandle::finished),
                    )
                    .await
                    {
                        match result {
                            Ok(closed) if closed.reaped => report.reaped += 1,
                            Ok(_) => report.reaping_incomplete += 1,
                            Err(_) => report.reap_failed += 1,
                        }
                    }
                    publisher.complete(report);
                    break;
                }
                if notices.changed().await.is_err() {
                    break;
                }
            }
        });
        *started = true;
        drop(started);
        Ok(())
    }

    pub(crate) fn register_session<S: crate::settings_manager::SettingsStorage + 'static>(
        &self,
        session: &Arc<super::agent_session::AgentSession<S>>,
    ) {
        let weak = Arc::downgrade(session);
        let live = Arc::downgrade(session);
        self.register(Registration {
            live: Box::new(move || live.upgrade().is_some_and(|session| !session.is_disposed())),
            cleanup: Arc::new(move || {
                if let Some(session) = weak.upgrade() {
                    session.abort_now();
                    session.abort_bash();
                    session.dispose();
                }
                Box::pin(async {})
            }),
        });
    }

    pub(crate) fn register_loader(&self, loader: &Arc<crate::extensions::host::ExtensionLoader>) {
        let weak = Arc::downgrade(loader);
        let live = Arc::downgrade(loader);
        self.register(Registration {
            live: Box::new(move || live.strong_count() > 0),
            cleanup: Arc::new(move || {
                let weak = weak.clone();
                Box::pin(async move {
                    if let Some(loader) = weak.upgrade() {
                        loader.invalidate().await;
                    }
                })
            }),
        });
    }

    pub(crate) fn register_dialogs(
        &self,
        cancel: Arc<dyn Fn() + Send + Sync>,
    ) -> DialogRegistration {
        let live = Arc::new(());
        let weak = Arc::downgrade(&live);
        self.register(Registration {
            live: Box::new(move || weak.strong_count() > 0),
            cleanup: Arc::new(move || {
                cancel();
                Box::pin(async {})
            }),
        });
        DialogRegistration { _live: live }
    }

    pub(crate) fn prune_completed(&self) {
        self.inner
            .cancellations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|entry| (entry.live)());
    }

    fn register(&self, entry: Registration) {
        let mut entries = self
            .inner
            .cancellations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        entries.retain(|entry| (entry.live)());
        if self.is_stopping() {
            drop(entries);
            let cleanup = (entry.cleanup)();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(cleanup);
            }
        } else {
            entries.push(entry);
        }
    }

    pub(crate) fn is_stopping(&self) -> bool {
        self.stop_reason().is_some()
    }

    pub(crate) fn publish_if_running(&self, publish: impl FnOnce()) -> bool {
        let notice = self.inner.terminal.0.borrow();
        if matches!(*notice, RuntimeNoticeState::Stopping(_)) {
            return false;
        }
        publish();
        drop(notice);
        true
    }

    pub(crate) fn same_runtime(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub(crate) fn stop_reason(&self) -> Option<RuntimeStopReason> {
        match *self.inner.terminal.0.borrow() {
            RuntimeNoticeState::Stopping(reason) => Some(reason),
            RuntimeNoticeState::Running { .. } => None,
        }
    }

    /// Most recent temporary manager access failure while the runtime is running.
    #[must_use]
    pub fn last_manager_access_failure(&self) -> Option<(&'static str, ManagerAccessError)> {
        match &*self.inner.terminal.0.borrow() {
            RuntimeNoticeState::Running {
                last_access_failure,
            } => last_access_failure
                .as_ref()
                .map(|failure| (failure.operation, failure.error)),
            RuntimeNoticeState::Stopping(_) => None,
        }
    }

    /// Retained terminal cleanup result, when cancellation has completed.
    #[must_use]
    pub fn cleanup_report(&self) -> Option<CleanupReport> {
        match self.inner.finished.value.get() {
            Some(CleanupCompletion::Completed(report)) => Some(report.clone()),
            Some(CleanupCompletion::CoordinatorInterrupted) | None => None,
        }
    }

    pub(crate) fn admit_process<T>(
        &self,
        spawn: impl FnOnce()
            -> Result<(T, crate::extensions::host::v2::transport::ProcessHandle), String>,
    ) -> Result<T, String> {
        let mut registry = self
            .inner
            .processes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.is_stopping() {
            return Err("Session runtime is stopping".to_owned());
        }
        let (value, process) = spawn()?;
        let ProcessRegistry { pending, completed } = &mut *registry;
        pending.retain(|process| {
            if !process.is_finished() {
                return true;
            }
            if process.was_reaped() {
                completed.reaped += 1;
            } else {
                completed.reap_failed += 1;
            }
            false
        });
        #[cfg(test)]
        if let Some(pid) = process.pid().and_then(|pid| i32::try_from(pid).ok()) {
            self.inner
                .admitted_pids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(pid);
        }
        pending.push(process);
        drop(registry);
        Ok(value)
    }

    #[cfg(test)]
    pub(crate) fn admitted_pids(&self) -> Vec<i32> {
        self.inner
            .admitted_pids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn begin_forced(&self, reason: RuntimeStopReason) {
        self.inner.terminal.stop(reason);
    }

    pub(crate) async fn finished(&self) -> CleanupCompletion {
        self.inner.finished.wait().await
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ManagerAccessFailure {
    pub(crate) operation: &'static str,
    pub(crate) error: ManagerAccessError,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RuntimeStopReason {
    ManagerOwnershipInterrupted,
    Requested,
    OuterOwnerDropped,
    NativeHostDropped,
}

#[derive(Clone, Debug)]
pub(crate) enum RuntimeNoticeState {
    Running {
        last_access_failure: Option<ManagerAccessFailure>,
    },
    Stopping(RuntimeStopReason),
}

#[derive(Clone, Debug)]
pub(crate) struct RuntimeTerminal(tokio::sync::watch::Sender<RuntimeNoticeState>);

impl RuntimeTerminal {
    pub(crate) fn new() -> Self {
        Self(
            tokio::sync::watch::channel(RuntimeNoticeState::Running {
                last_access_failure: None,
            })
            .0,
        )
    }

    pub(crate) fn report(&self, operation: &'static str, error: ManagerAccessError) {
        self.0.send_if_modified(|state| {
            if matches!(state, RuntimeNoticeState::Stopping(_)) {
                return false;
            }
            *state = if error == ManagerAccessError::OwnershipInterrupted {
                RuntimeNoticeState::Stopping(RuntimeStopReason::ManagerOwnershipInterrupted)
            } else {
                RuntimeNoticeState::Running {
                    last_access_failure: Some(ManagerAccessFailure { operation, error }),
                }
            };
            true
        });
    }

    pub(crate) fn stop(&self, reason: RuntimeStopReason) {
        self.0.send_if_modified(|state| {
            if matches!(state, RuntimeNoticeState::Stopping(_)) {
                false
            } else {
                *state = RuntimeNoticeState::Stopping(reason);
                true
            }
        });
    }

    pub(crate) fn subscribe(&self) -> tokio::sync::watch::Receiver<RuntimeNoticeState> {
        self.0.subscribe()
    }
}
