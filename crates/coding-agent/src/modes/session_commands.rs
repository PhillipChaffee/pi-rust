//! Single-owner lifecycle controller for non-interactive modes (`print` and
//! `rpc`).
//!
//! Owns [`AgentSessionRuntime`] inside one background task and exposes a
//! cloneable [`SessionCommandHandle`] so extension command-context actions
//! (`wait_for_idle`, `new_session`, `fork`, `navigate_tree`, `switch_session`,
//! `reload`) and host RPC commands serialize mutations without locking the
//! runtime across callbacks or deadlocking nested replacements.

use std::sync::{Arc, Mutex, PoisonError};

use pi_ai::types::BoxedFuture;
use tokio::sync::{mpsc, oneshot, watch};

use crate::core::agent_session::{AgentSession, NavigateTreeOptions as CoreNavigateTreeOptions};
use crate::core::agent_session_runtime::{
    AgentSessionRuntime, AgentSessionRuntimeError, ForkOptions as CoreForkOptions, ForkOutcome,
    NewSessionRequest, NewSessionSetup, SwitchOutcome,
    SwitchSessionOptions as CoreSwitchSessionOptions,
};
use crate::core::runtime_terminal::{RuntimeLifecycle, RuntimeStopReason};
use crate::extensions::lifecycle::{
    NativeLifecycleRoute, NativeNewSessionRequest, NewSessionInvocation,
};
use crate::extensions::reasons::ForkPosition as CoreForkPosition;
use crate::extensions::runner::{
    CommandContextActions, CommandContextActionsFactory, ForkOptions,
    ForkPosition as RunnerForkPosition, NavigateTreeOptions, NewSessionOptions,
    ReplacedSessionContext, SessionReplaceOutcome, SetupSessionFn, SwitchSessionOptions,
    WithSessionFn,
};
use crate::extensions::runtime::AssertActiveFn;
use crate::settings_manager::SettingsStorageKind;

/// Published session availability for non-interactive callers.
pub enum RuntimeSessionState<S: SettingsStorageKind> {
    /// An active, non-disposed session is ready for reads and prompts.
    Ready(Arc<AgentSession<S>>),
    /// A session replacement, reload, or teardown is in progress.
    Replacing,
    /// The runtime has been disposed or failed after teardown.
    Closed,
}

impl<S: SettingsStorageKind> Clone for RuntimeSessionState<S> {
    fn clone(&self) -> Self {
        match self {
            Self::Ready(session) => Self::Ready(Arc::clone(session)),
            Self::Replacing => Self::Replacing,
            Self::Closed => Self::Closed,
        }
    }
}

impl<S: SettingsStorageKind> std::fmt::Debug for RuntimeSessionState<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ready(_) => f.write_str("RuntimeSessionState::Ready(..)"),
            Self::Replacing => f.write_str("RuntimeSessionState::Replacing"),
            Self::Closed => f.write_str("RuntimeSessionState::Closed"),
        }
    }
}

/// Callback invoked whenever the runtime installs a replacement session.
pub type RebindCallback<S> = Arc<
    dyn Fn(
            &Arc<AgentSession<S>>,
            &SessionCommandHandle<S>,
            Option<NativeLifecycleRoute>,
        ) -> BoxedFuture<'static, Result<(), String>>
        + Send
        + Sync,
>;

type ReplacementReply<T> =
    oneshot::Sender<Result<(T, Option<ReplacedSessionContext>), AgentSessionRuntimeError>>;

enum ControllerNewSession {
    Inline {
        parent_session: Option<String>,
        setup: Option<SetupSessionFn>,
    },
    Native(NativeNewSessionRequest),
}

enum ControllerCommand<S: SettingsStorageKind> {
    NewSession {
        origin: Option<AssertActiveFn>,
        invocation: ControllerNewSession,
        reply: ReplacementReply<SwitchOutcome>,
    },
    Fork {
        origin: Option<AssertActiveFn>,
        entry_id: String,
        position: Option<CoreForkPosition>,
        reply: ReplacementReply<ForkOutcome>,
    },
    SwitchSession {
        origin: Option<AssertActiveFn>,
        session_path: String,
        reply: ReplacementReply<SwitchOutcome>,
    },
    NavigateTree {
        origin: Option<AssertActiveFn>,
        target_id: String,
        options: NavigateTreeOptions,
        reply: oneshot::Sender<Result<SessionReplaceOutcome, String>>,
    },
    Reload {
        origin: Option<AssertActiveFn>,
        reply: oneshot::Sender<Result<(), String>>,
    },
    Dispose {
        reply: oneshot::Sender<()>,
    },
    #[doc(hidden)]
    _Marker(std::marker::PhantomData<S>),
}

/// Cloneable handle to the single-owner lifecycle controller.
pub struct SessionCommandHandle<S: SettingsStorageKind> {
    owner: Option<Arc<OwnerGuard>>,
    tx: mpsc::UnboundedSender<ControllerCommand<S>>,
    state: watch::Receiver<RuntimeSessionState<S>>,
    terminal: Arc<tokio::sync::Notify>,
    terminated: watch::Receiver<bool>,
}

impl<S: SettingsStorageKind> Clone for SessionCommandHandle<S> {
    fn clone(&self) -> Self {
        Self {
            owner: self.owner.clone(),
            tx: self.tx.clone(),
            state: self.state.clone(),
            terminal: Arc::clone(&self.terminal),
            terminated: self.terminated.clone(),
        }
    }
}

impl<S: SettingsStorageKind> std::fmt::Debug for SessionCommandHandle<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionCommandHandle")
            .field("state", &*self.state.borrow())
            .finish_non_exhaustive()
    }
}

impl<S: SettingsStorageKind> SessionCommandHandle<S> {
    /// Transfer `runtime` ownership to a dedicated controller task and return
    /// a cloneable handle.
    /// # Errors
    /// Returns an error if the cleanup coordinator cannot start or is stopping.
    pub fn spawn(
        mut runtime: AgentSessionRuntime<S>,
        on_rebind: RebindCallback<S>,
    ) -> Result<Self, String> {
        runtime.session().lifecycle.ensure_started()?;
        let initial = Arc::clone(runtime.session());
        let (state_tx, state_rx) = watch::channel(RuntimeSessionState::Replacing);
        if !runtime.session().lifecycle.publish_if_running(|| {
            state_tx.send_replace(RuntimeSessionState::Ready(initial));
        }) {
            return Err("Session runtime is stopping".to_owned());
        }
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (terminated_tx, terminated_rx) = watch::channel(false);
        let handle = Self {
            owner: Some(Arc::new(OwnerGuard(runtime.session().lifecycle.clone()))),
            tx: cmd_tx,
            state: state_rx,
            terminal: Arc::new(tokio::sync::Notify::new()),
            terminated: terminated_rx,
        };
        let rebind_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let rebind_handle = handle.internal_clone();
        let rebind_error_slot = Arc::clone(&rebind_error);
        runtime.set_rebind_session(Some(Arc::new(move |session, route| {
            let on_rebind = Arc::clone(&on_rebind);
            let handle = rebind_handle.clone();
            let error_slot = Arc::clone(&rebind_error_slot);
            let session = Arc::clone(session);
            Box::pin(async move {
                if let Err(error) = on_rebind(&session, &handle, route).await {
                    *error_slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                }
            })
        })));
        tokio::spawn(run_owner_loop(
            runtime,
            cmd_rx,
            state_tx,
            rebind_error,
            Arc::clone(&handle.terminal),
            terminated_tx,
        ));
        Ok(handle)
    }

    /// Return the currently active session, waiting if a replacement or reload
    /// is in flight.
    ///
    /// # Errors
    /// Returns an error once the runtime is closed or failed after teardown.
    pub async fn current_session(&self) -> Result<Arc<AgentSession<S>>, String> {
        let mut rx = self.state.clone();
        loop {
            let state = rx.borrow_and_update().clone();
            match state {
                RuntimeSessionState::Ready(session) => {
                    if session.lifecycle.is_stopping() {
                        return Err("Session runtime is closed".to_owned());
                    }
                    return Ok(session);
                }
                RuntimeSessionState::Closed => {
                    return Err("Session runtime is closed".to_owned());
                }
                RuntimeSessionState::Replacing => {
                    if rx.changed().await.is_err() {
                        return Err("Session runtime is closed".to_owned());
                    }
                }
            }
        }
    }

    /// Snapshot the current published state without waiting.
    #[must_use]
    pub fn state_snapshot(&self) -> RuntimeSessionState<S> {
        let state = self.state.borrow().clone();
        match state {
            RuntimeSessionState::Ready(session) if session.lifecycle.is_stopping() => {
                RuntimeSessionState::Closed
            }
            state => state,
        }
    }

    /// Build a per-runner [`CommandContextActionsFactory`] binding all six
    /// extension command-context actions to this controller and capturing each
    /// runner's exact [`AssertActiveFn`] across reloads.
    #[must_use]
    pub fn command_context_factory(
        &self,
        session: &Arc<AgentSession<S>>,
    ) -> CommandContextActionsFactory {
        let handle = self.internal_clone();
        // Hold a weak session ref so the factory stored back on the session
        // cannot form a strong self-cycle that retains replaced loaders/children.
        let captured_session = Arc::downgrade(session);
        Arc::new(move |origin: AssertActiveFn| {
            let wait_session = captured_session.clone();
            let new_handle = handle.clone();
            let new_origin = Arc::clone(&origin);
            let fork_handle = handle.clone();
            let fork_origin = Arc::clone(&origin);
            let nav_handle = handle.clone();
            let nav_origin = Arc::clone(&origin);
            let switch_handle = handle.clone();
            let switch_origin = Arc::clone(&origin);
            let reload_handle = handle.clone();
            let reload_origin = origin;

            CommandContextActions {
                wait_for_idle: Arc::new(move || {
                    let session = wait_session.clone();
                    Box::pin(async move {
                        if let Some(session) = session.upgrade() {
                            session.wait_for_idle().await;
                        }
                        Ok(())
                    })
                }),
                new_session: Arc::new(move |invocation| {
                    let handle = new_handle.clone();
                    let origin = Arc::clone(&new_origin);
                    Box::pin(async move {
                        let outcome = handle
                            .new_session_invocation(Some(origin), invocation)
                            .await?;
                        Ok(SessionReplaceOutcome {
                            cancelled: outcome.cancelled,
                        })
                    })
                }),
                fork: Arc::new(move |entry_id: String, options: ForkOptions| {
                    let handle = fork_handle.clone();
                    let origin = Arc::clone(&fork_origin);
                    Box::pin(async move {
                        let position = options.position.map(to_core_fork_position);
                        let outcome = handle
                            .fork_from(Some(origin), entry_id, position, options.with_session)
                            .await?;
                        Ok(SessionReplaceOutcome {
                            cancelled: outcome.cancelled,
                        })
                    })
                }),
                navigate_tree: Arc::new(move |target_id: String, options: NavigateTreeOptions| {
                    let handle = nav_handle.clone();
                    let origin = Arc::clone(&nav_origin);
                    Box::pin(async move {
                        handle
                            .navigate_tree_from(Some(origin), target_id, options)
                            .await
                    })
                }),
                switch_session: Arc::new(
                    move |session_path: String, options: SwitchSessionOptions| {
                        let handle = switch_handle.clone();
                        let origin = Arc::clone(&switch_origin);
                        Box::pin(async move {
                            let outcome = handle
                                .switch_session_from(Some(origin), session_path, options)
                                .await?;
                            Ok(SessionReplaceOutcome {
                                cancelled: outcome.cancelled,
                            })
                        })
                    },
                ),
                reload: Arc::new(move || {
                    let handle = reload_handle.clone();
                    let origin = Arc::clone(&reload_origin);
                    Box::pin(async move { handle.reload_from(Some(origin)).await })
                }),
            }
        })
    }

    /// Start a new session as a host-level operation.
    ///
    /// # Errors
    /// Propagates setup, creation, rebind, or `with_session` failures.
    pub async fn new_session(&self, options: NewSessionOptions) -> Result<SwitchOutcome, String> {
        self.new_session_from(None, options).await
    }

    /// Fork the current session as a host-level operation.
    ///
    /// # Errors
    /// Propagates fork, creation, rebind, or `with_session` failures.
    pub async fn fork(
        &self,
        entry_id: String,
        position: Option<CoreForkPosition>,
        with_session: Option<WithSessionFn>,
    ) -> Result<ForkOutcome, String> {
        self.fork_from(None, entry_id, position, with_session).await
    }

    /// Switch to another session file as a host-level operation.
    ///
    /// # Errors
    /// Propagates open, cwd, creation, rebind, or `with_session` failures.
    pub async fn switch_session(
        &self,
        session_path: String,
        options: SwitchSessionOptions,
    ) -> Result<SwitchOutcome, String> {
        self.switch_session_from(None, session_path, options).await
    }

    /// Navigate the session tree as a host-level operation.
    ///
    /// # Errors
    /// Propagates tree-navigation failures.
    pub async fn navigate_tree(
        &self,
        target_id: String,
        options: NavigateTreeOptions,
    ) -> Result<SessionReplaceOutcome, String> {
        self.navigate_tree_from(None, target_id, options).await
    }

    /// Reload extensions and resources in place as a host-level operation.
    ///
    /// # Errors
    /// Returns an error if the runtime is closed.
    pub async fn reload(&self) -> Result<(), String> {
        self.reload_from(None).await
    }

    /// Dispose the owned runtime once and wait for shutdown to finish.
    pub async fn dispose(&self) {
        let (reply_tx, reply_rx) = oneshot::channel();
        if self
            .tx
            .send(ControllerCommand::Dispose { reply: reply_tx })
            .is_ok()
        {
            let _ = reply_rx.await;
        }
    }

    /// Cancel an in-flight lifecycle operation and retire owned native children.
    pub async fn terminate(&self) {
        self.terminal.notify_one();
        let mut terminated = self.terminated.clone();
        loop {
            if *terminated.borrow_and_update() {
                break;
            }
            if terminated.changed().await.is_err() {
                break;
            }
        }
    }

    async fn new_session_from(
        &self,
        origin: Option<AssertActiveFn>,
        options: NewSessionOptions,
    ) -> Result<SwitchOutcome, String> {
        self.new_session_invocation(origin, NewSessionInvocation::Inline(options))
            .await
            .map_err(|error| error.to_string())
    }

    async fn new_session_invocation(
        &self,
        origin: Option<AssertActiveFn>,
        invocation: NewSessionInvocation,
    ) -> Result<SwitchOutcome, AgentSessionRuntimeError> {
        let (invocation, with_session) = match invocation {
            NewSessionInvocation::Inline(options) => {
                let NewSessionOptions {
                    parent_session,
                    setup,
                    with_session,
                } = options;
                (
                    ControllerNewSession::Inline {
                        parent_session,
                        setup,
                    },
                    with_session,
                )
            }
            NewSessionInvocation::Native(request) => (ControllerNewSession::Native(request), None),
        };
        let (outcome, replaced_ctx) = self
            .send_replacement_request(|reply| ControllerCommand::NewSession {
                origin,
                invocation,
                reply,
            })
            .await?;
        if let (Some(with_session), Some(ctx)) = (with_session, replaced_ctx) {
            with_session(ctx)
                .await
                .map_err(AgentSessionRuntimeError::Message)?;
        }
        Ok(outcome)
    }

    async fn fork_from(
        &self,
        origin: Option<AssertActiveFn>,
        entry_id: String,
        position: Option<CoreForkPosition>,
        with_session: Option<WithSessionFn>,
    ) -> Result<ForkOutcome, String> {
        let (outcome, replaced_ctx) = self
            .send_replacement_request(|reply| ControllerCommand::Fork {
                origin,
                entry_id,
                position,
                reply,
            })
            .await
            .map_err(|error| error.to_string())?;
        if let (Some(with_session), Some(ctx)) = (with_session, replaced_ctx) {
            with_session(ctx).await?;
        }
        Ok(outcome)
    }

    async fn switch_session_from(
        &self,
        origin: Option<AssertActiveFn>,
        session_path: String,
        options: SwitchSessionOptions,
    ) -> Result<SwitchOutcome, String> {
        let SwitchSessionOptions { with_session } = options;
        let (outcome, replaced_ctx) = self
            .send_replacement_request(|reply| ControllerCommand::SwitchSession {
                origin,
                session_path,
                reply,
            })
            .await
            .map_err(|error| error.to_string())?;
        if let (Some(with_session), Some(ctx)) = (with_session, replaced_ctx) {
            with_session(ctx).await?;
        }
        Ok(outcome)
    }

    async fn navigate_tree_from(
        &self,
        origin: Option<AssertActiveFn>,
        target_id: String,
        options: NavigateTreeOptions,
    ) -> Result<SessionReplaceOutcome, String> {
        self.send_owner_request(|reply| ControllerCommand::NavigateTree {
            origin,
            target_id,
            options,
            reply,
        })
        .await
    }

    async fn reload_from(&self, origin: Option<AssertActiveFn>) -> Result<(), String> {
        self.send_owner_request(|reply| ControllerCommand::Reload { origin, reply })
            .await
    }

    async fn send_owner_request<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<Result<T, String>>) -> ControllerCommand<S>,
    ) -> Result<T, String> {
        if matches!(self.state_snapshot(), RuntimeSessionState::Closed) {
            return Err("Session runtime is closed".to_owned());
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx.send(build(reply_tx)).map_err(closed_error)?;
        reply_rx.await.map_err(closed_error)?
    }

    async fn send_replacement_request<T>(
        &self,
        build: impl FnOnce(ReplacementReply<T>) -> ControllerCommand<S>,
    ) -> Result<(T, Option<ReplacedSessionContext>), AgentSessionRuntimeError> {
        if matches!(self.state_snapshot(), RuntimeSessionState::Closed) {
            return Err(terminal_error(RuntimeStopReason::Requested));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(build(reply_tx))
            .map_err(|error| AgentSessionRuntimeError::Message(closed_error(error)))?;
        reply_rx
            .await
            .map_err(|error| AgentSessionRuntimeError::Message(closed_error(error)))?
    }

    fn internal_clone(&self) -> Self {
        let mut handle = self.clone();
        handle.owner = None;
        handle
    }
}

fn closed_error<E>(_: E) -> String {
    "Session runtime is closed".to_owned()
}

const fn to_core_fork_position(position: RunnerForkPosition) -> CoreForkPosition {
    match position {
        RunnerForkPosition::Before => CoreForkPosition::Before,
        RunnerForkPosition::At => CoreForkPosition::At,
    }
}

fn check_origin(origin: Option<&AssertActiveFn>) -> Result<(), String> {
    if let Some(assert_active) = origin {
        assert_active()?;
    }
    Ok(())
}

fn clear_rebind_error(slot: &Mutex<Option<String>>) {
    *slot.lock().unwrap_or_else(PoisonError::into_inner) = None;
}

fn take_rebind_error(slot: &Mutex<Option<String>>) -> Option<String> {
    slot.lock().unwrap_or_else(PoisonError::into_inner).take()
}

async fn settle_replacement<S: SettingsStorageKind, T>(
    runtime_slot: &mut Option<AgentSessionRuntime<S>>,
    state_tx: &watch::Sender<RuntimeSessionState<S>>,
    rebind_error: &Mutex<Option<String>>,
    result: Result<(T, bool), AgentSessionRuntimeError>,
    interrupted: Option<RuntimeStopReason>,
) -> Result<(T, Option<ReplacedSessionContext>), AgentSessionRuntimeError> {
    let Some(runtime) = runtime_slot.as_mut() else {
        let _ = state_tx.send(RuntimeSessionState::Closed);
        return Err(AgentSessionRuntimeError::Message(
            "Session runtime is closed".to_owned(),
        ));
    };
    if let Err(AgentSessionRuntimeError::ManagerAccess(error)) = &result {
        runtime
            .session()
            .report_manager_access_failure("session replacement", *error);
    }
    let rebind_error = take_rebind_error(rebind_error);
    if matches!(
        &result,
        Err(AgentSessionRuntimeError::ManagerAccess(
            crate::session_manager::ManagerAccessError::OwnershipInterrupted
        ))
    ) || runtime.session().lifecycle.is_stopping()
        || interrupted.is_some()
    {
        state_tx.send_replace(RuntimeSessionState::Closed);
        let reason = runtime
            .session()
            .lifecycle
            .stop_reason()
            .or(interrupted)
            .unwrap_or(RuntimeStopReason::ManagerOwnershipInterrupted);
        shutdown_runtime(runtime, reason, interrupted.is_some()).await;
        return match result {
            Err(error) => Err(error),
            Ok(_) => Err(rebind_error
                .map_or_else(|| terminal_error(reason), AgentSessionRuntimeError::Message)),
        };
    }
    match result {
        Ok((outcome, true)) => {
            publish_ready(runtime, state_tx).await?;
            Ok((outcome, None))
        }
        Ok((outcome, false)) => {
            if let Some(error) = rebind_error {
                state_tx.send_replace(RuntimeSessionState::Closed);
                shutdown_runtime(runtime, RuntimeStopReason::Requested, false).await;
                return Err(AgentSessionRuntimeError::Message(error));
            }
            let ctx = runtime.session().create_replaced_session_context();
            publish_ready(runtime, state_tx).await?;
            Ok((outcome, Some(ctx)))
        }
        Err(error) => {
            if runtime.session().is_disposed() {
                state_tx.send_replace(RuntimeSessionState::Closed);
                runtime.force_shutdown(RuntimeStopReason::Requested).await;
            } else {
                let _ = publish_ready(runtime, state_tx).await;
            }
            Err(error)
        }
    }
}

fn terminal_error(reason: RuntimeStopReason) -> AgentSessionRuntimeError {
    if reason == RuntimeStopReason::ManagerOwnershipInterrupted {
        AgentSessionRuntimeError::ManagerAccess(
            crate::session_manager::ManagerAccessError::OwnershipInterrupted,
        )
    } else {
        AgentSessionRuntimeError::Message("Session runtime is closed".to_owned())
    }
}

fn interruption_error<S: SettingsStorageKind>(
    runtime: Option<&AgentSessionRuntime<S>>,
    reason: RuntimeStopReason,
) -> AgentSessionRuntimeError {
    let Some(runtime) = runtime else {
        return terminal_error(reason);
    };
    if let Err(error @ crate::session_manager::ManagerAccessError::OwnershipInterrupted) =
        runtime.session().session_manager.with(|_| ())
    {
        return AgentSessionRuntimeError::ManagerAccess(error);
    }
    terminal_error(runtime.session().lifecycle.stop_reason().unwrap_or(reason))
}

async fn publish_ready<S: SettingsStorageKind>(
    runtime: &AgentSessionRuntime<S>,
    state_tx: &watch::Sender<RuntimeSessionState<S>>,
) -> Result<(), AgentSessionRuntimeError> {
    if runtime.session().lifecycle.publish_if_running(|| {
        state_tx.send_replace(RuntimeSessionState::Ready(Arc::clone(runtime.session())));
    }) {
        return Ok(());
    }
    state_tx.send_replace(RuntimeSessionState::Closed);
    let reason = runtime
        .session()
        .lifecycle
        .stop_reason()
        .unwrap_or(RuntimeStopReason::Requested);
    runtime.force_shutdown(reason).await;
    Err(terminal_error(reason))
}

async fn run_owner_loop<S: SettingsStorageKind>(
    runtime: AgentSessionRuntime<S>,
    cmd_rx: mpsc::UnboundedReceiver<ControllerCommand<S>>,
    state_tx: watch::Sender<RuntimeSessionState<S>>,
    rebind_error: Arc<Mutex<Option<String>>>,
    terminal: Arc<tokio::sync::Notify>,
    terminated: watch::Sender<bool>,
) {
    let lifecycle = runtime.session().lifecycle.clone();
    let _guard = OwnerGuard(lifecycle.clone());
    let mut stop = OwnerStop {
        terminal,
        notices: lifecycle.terminal().subscribe(),
        reason: None,
    };
    let mut runtime_slot = Some(runtime);
    drive_owner_loop(
        &mut runtime_slot,
        cmd_rx,
        &state_tx,
        &rebind_error,
        &mut stop,
    )
    .await;
    state_tx.send_replace(RuntimeSessionState::Closed);
    if let Some(runtime) = runtime_slot.as_mut() {
        shutdown_runtime(runtime, RuntimeStopReason::Requested, stop.reason.is_some()).await;
    }
    drop(runtime_slot);
    let _ = state_tx.send(RuntimeSessionState::Closed);
    let _ = terminated.send(true);
}

async fn shutdown_runtime<S: SettingsStorageKind>(
    runtime: &mut AgentSessionRuntime<S>,
    reason: RuntimeStopReason,
    interrupted_work: bool,
) {
    // A cancelled v1 call leaves its single-flight link unable to receive quit callbacks.
    if interrupted_work
        && !runtime.session().lifecycle.is_stopping()
        && let Some(loader) = runtime.session().with_resource_loader(
            crate::resource_loader::DefaultResourceLoader::default_native_extension_loader,
        )
    {
        loader.invalidate().await;
    }
    if !runtime.session().lifecycle.is_stopping()
        && !runtime.session().is_disposed()
        && runtime.session().session_manager.with(|_| ()).is_ok()
    {
        let mut notices = runtime.session().lifecycle.terminal().subscribe();
        tokio::select! {
            () = runtime.dispose() => {}
            _ = wait_for_stopping(&mut notices) => {}
        }
    }
    runtime.force_shutdown(reason).await;
}

async fn wait_for_stopping(
    notices: &mut watch::Receiver<crate::core::runtime_terminal::RuntimeNoticeState>,
) -> RuntimeStopReason {
    loop {
        if let crate::core::runtime_terminal::RuntimeNoticeState::Stopping(reason) =
            *notices.borrow_and_update()
        {
            return reason;
        }
        if notices.changed().await.is_err() {
            return RuntimeStopReason::OuterOwnerDropped;
        }
    }
}

struct OwnerStop {
    terminal: Arc<tokio::sync::Notify>,
    notices: watch::Receiver<crate::core::runtime_terminal::RuntimeNoticeState>,
    reason: Option<RuntimeStopReason>,
}

impl OwnerStop {
    async fn wait(&mut self) -> RuntimeStopReason {
        if let Some(reason) = self.reason {
            return reason;
        }
        tokio::select! {
            () = self.terminal.notified() => RuntimeStopReason::Requested,
            reason = wait_for_stopping(&mut self.notices) => reason,
        }
    }

    fn run<'a, F: Future + 'a>(
        &'a mut self,
        work: F,
    ) -> impl Future<Output = Result<F::Output, RuntimeStopReason>> + 'a {
        let work = Box::pin(work);
        async move {
            tokio::select! {
                biased;
                result = work => Ok(result),
                reason = self.wait() => {
                    self.reason = Some(reason);
                    Err(reason)
                },
            }
        }
    }
}

struct OwnerGuard(RuntimeLifecycle);

impl Drop for OwnerGuard {
    fn drop(&mut self) {
        self.0.begin_forced(RuntimeStopReason::OuterOwnerDropped);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the owner loop serializes every lifecycle mutation in one linear dispatch"
)]
async fn drive_owner_loop<S: SettingsStorageKind>(
    runtime_slot: &mut Option<AgentSessionRuntime<S>>,
    mut cmd_rx: mpsc::UnboundedReceiver<ControllerCommand<S>>,
    state_tx: &watch::Sender<RuntimeSessionState<S>>,
    rebind_error: &Arc<Mutex<Option<String>>>,
    stop: &mut OwnerStop,
) {
    while let Some(command) = tokio::select! {
        biased;
        _ = stop.wait() => None,
        command = cmd_rx.recv() => command,
    } {
        if runtime_slot
            .as_ref()
            .is_none_or(|runtime| runtime.session().lifecycle.is_stopping())
        {
            break;
        }
        match command {
            ControllerCommand::NewSession {
                origin,
                invocation,
                reply,
            } => {
                if let Err(stale) = check_origin(origin.as_ref()) {
                    let _ = reply.send(Err(AgentSessionRuntimeError::Message(stale)));
                    continue;
                }
                if runtime_slot.is_none() {
                    let _ = reply.send(Err(AgentSessionRuntimeError::Message(
                        "Session runtime is closed".to_owned(),
                    )));
                    continue;
                }
                let _ = state_tx.send(RuntimeSessionState::Replacing);
                clear_rebind_error(rebind_error);
                let result = stop
                    .run(async {
                        if let Some(runtime) = runtime_slot.as_mut() {
                            match invocation {
                                ControllerNewSession::Inline {
                                    parent_session,
                                    setup,
                                } => {
                                    let core_setup: Option<NewSessionSetup> = setup.map(|setup| {
                                        let boxed: NewSessionSetup =
                                            Box::new(move |manager| setup(manager));
                                        boxed
                                    });
                                    runtime
                                        .new_session(NewSessionRequest {
                                            parent_session,
                                            setup: core_setup,
                                            with_session: None,
                                        })
                                        .await
                                }
                                ControllerNewSession::Native(request) => {
                                    runtime.new_session_native(request).await
                                }
                            }
                            .map(|outcome| {
                                let cancelled = outcome.cancelled;
                                (outcome, cancelled)
                            })
                        } else {
                            Err(terminal_error(RuntimeStopReason::Requested))
                        }
                    })
                    .await
                    .unwrap_or_else(|reason| {
                        Err(interruption_error(runtime_slot.as_ref(), reason))
                    });
                let settled =
                    settle_replacement(runtime_slot, state_tx, rebind_error, result, stop.reason)
                        .await;
                let _ = reply.send(settled);
            }
            ControllerCommand::Fork {
                origin,
                entry_id,
                position,
                reply,
            } => {
                if let Err(stale) = check_origin(origin.as_ref()) {
                    let _ = reply.send(Err(AgentSessionRuntimeError::Message(stale)));
                    continue;
                }
                if runtime_slot.is_none() {
                    let _ = reply.send(Err(AgentSessionRuntimeError::Message(
                        "Session runtime is closed".to_owned(),
                    )));
                    continue;
                }
                let _ = state_tx.send(RuntimeSessionState::Replacing);
                clear_rebind_error(rebind_error);
                let result = stop
                    .run(async {
                        if let Some(runtime) = runtime_slot.as_mut() {
                            runtime
                                .fork(
                                    &entry_id,
                                    CoreForkOptions {
                                        position,
                                        with_session: None,
                                    },
                                )
                                .await
                                .map(|outcome| {
                                    let cancelled = outcome.cancelled;
                                    (outcome, cancelled)
                                })
                        } else {
                            Err(terminal_error(RuntimeStopReason::Requested))
                        }
                    })
                    .await
                    .unwrap_or_else(|reason| {
                        Err(interruption_error(runtime_slot.as_ref(), reason))
                    });
                let settled =
                    settle_replacement(runtime_slot, state_tx, rebind_error, result, stop.reason)
                        .await;
                let _ = reply.send(settled);
            }
            ControllerCommand::SwitchSession {
                origin,
                session_path,
                reply,
            } => {
                if let Err(stale) = check_origin(origin.as_ref()) {
                    let _ = reply.send(Err(AgentSessionRuntimeError::Message(stale)));
                    continue;
                }
                if runtime_slot.is_none() {
                    let _ = reply.send(Err(AgentSessionRuntimeError::Message(
                        "Session runtime is closed".to_owned(),
                    )));
                    continue;
                }
                let _ = state_tx.send(RuntimeSessionState::Replacing);
                clear_rebind_error(rebind_error);
                let result = stop
                    .run(async {
                        if let Some(runtime) = runtime_slot.as_mut() {
                            runtime
                                .switch_session(
                                    &session_path,
                                    CoreSwitchSessionOptions {
                                        cwd_override: None,
                                        with_session: None,
                                        project_trust_context_factory: None,
                                    },
                                )
                                .await
                                .map(|outcome| {
                                    let cancelled = outcome.cancelled;
                                    (outcome, cancelled)
                                })
                        } else {
                            Err(terminal_error(RuntimeStopReason::Requested))
                        }
                    })
                    .await
                    .unwrap_or_else(|reason| {
                        Err(interruption_error(runtime_slot.as_ref(), reason))
                    });
                let settled =
                    settle_replacement(runtime_slot, state_tx, rebind_error, result, stop.reason)
                        .await;
                let _ = reply.send(settled);
            }
            ControllerCommand::NavigateTree {
                origin,
                target_id,
                options,
                reply,
            } => {
                if let Err(stale) = check_origin(origin.as_ref()) {
                    let _ = reply.send(Err(stale));
                    continue;
                }
                let outcome = stop
                    .run(async {
                        if let Some(runtime) = runtime_slot.as_ref() {
                            runtime
                                .session()
                                .navigate_tree(
                                    &target_id,
                                    CoreNavigateTreeOptions {
                                        summarize: options.summarize,
                                        custom_instructions: options.custom_instructions,
                                        replace_instructions: options.replace_instructions,
                                        label: options.label,
                                    },
                                )
                                .await
                                .map(|result| SessionReplaceOutcome {
                                    cancelled: result.cancelled,
                                })
                        } else {
                            Err("Session runtime is closed".to_owned())
                        }
                    })
                    .await
                    .unwrap_or_else(|reason| {
                        Err(interruption_error(runtime_slot.as_ref(), reason).to_string())
                    });
                let _ = reply.send(outcome);
            }
            ControllerCommand::Reload { origin, reply } => {
                if let Err(stale) = check_origin(origin.as_ref()) {
                    let _ = reply.send(Err(stale));
                    continue;
                }
                if let Some(runtime) = runtime_slot.as_mut() {
                    let _ = state_tx.send(RuntimeSessionState::Replacing);
                    let outcome = match stop.run(runtime.session().reload(None)).await {
                        Ok(outcome) => outcome,
                        Err(reason) => {
                            let _ = reply.send(Err(terminal_error(reason).to_string()));
                            break;
                        }
                    };
                    if let Err(error) = &outcome {
                        runtime
                            .session()
                            .report_manager_access_failure("reload", *error);
                    }
                    let outcome = match publish_ready(runtime, state_tx).await {
                        Ok(()) => outcome.map_err(|error| error.to_string()),
                        Err(error) => Err(error.to_string()),
                    };
                    let _ = reply.send(outcome);
                } else {
                    let _ = reply.send(Err("Session runtime is closed".to_owned()));
                }
            }
            ControllerCommand::Dispose { reply } => {
                if let Some(runtime) = runtime_slot.as_mut() {
                    state_tx.send_replace(RuntimeSessionState::Closed);
                    let _ = stop
                        .run(async {
                            runtime.dispose().await;
                            if let Some(loader) = runtime.session().with_resource_loader(
                                crate::resource_loader::DefaultResourceLoader::default_native_extension_loader,
                            ) {
                                loader.invalidate().await;
                            }
                        })
                        .await;
                    runtime.force_shutdown(RuntimeStopReason::Requested).await;
                }
                runtime_slot.take();
                let _ = state_tx.send(RuntimeSessionState::Closed);
                let _ = reply.send(());
            }
            ControllerCommand::_Marker(_) => {}
        }
        if stop.reason.is_some() {
            break;
        }
    }
}
