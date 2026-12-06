#![allow(
    clippy::redundant_pub_crate,
    reason = "the integration seam must remain explicitly crate-private when runtime binding moves modules"
)]
#![allow(
    clippy::significant_drop_tightening,
    reason = "byte permits and cancellation guards transfer ownership; early drop suggestions can release accounting before delivery"
)]

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, AtomicU8, Ordering},
};
use std::time::Duration;

#[cfg(test)]
use futures_util::FutureExt;
use futures_util::{StreamExt, future::AbortHandle, future::Abortable, stream::FuturesUnordered};
use serde::Serialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc, oneshot, watch};
use tokio::time::Instant;

#[cfg(test)]
use super::super::ContextSnapshot;
use super::{
    Acceptance, Access, AwaitedMessage, CallId, CallbackAddress, CallbackOutcome, DeclarationKind,
    Direction, Dispatch, Frame, Generation, InvocationId, LifecycleAction, LifecycleValue,
    PROTOCOL_VERSION, RegistrationId, RemoteError, RequestKey, RetireReason, ScopeId, Service,
    SetupCompletion, Validator, decode_frame, encode_frame,
};
use crate::session_manager::transfer::ManagerTransfer;

mod application;
pub(crate) mod binding;
mod io;
mod runtime;
mod state;
pub use runtime::{NativeHostClient, NativeHostRuntime};
#[cfg(test)]
mod support;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod process {
    mod tests;
}

pub(crate) type LocalFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;
type Reply<T> = oneshot::Sender<Result<Charged<T>, TransportError>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TransportError {
    Closed,
    Retiring,
    Cancelled,
    Capacity,
    OwnershipInterrupted,
    Protocol(String),
    Io(String),
    ReapingIncomplete(Box<Self>),
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Closed => f.write_str("native transport closed"),
            Self::Retiring => f.write_str("native transport is retiring"),
            Self::Cancelled => f.write_str("native call cancelled"),
            Self::Capacity => f.write_str("native transport capacity exceeded"),
            Self::OwnershipInterrupted => f.write_str("native setup ownership interrupted"),
            Self::Protocol(message) => write!(f, "protocol error: {message}"),
            Self::Io(message) => write!(f, "io error: {message}"),
            Self::ReapingIncomplete(inner) => {
                write!(f, "{inner} (child reaping incomplete)")
            }
        }
    }
}

impl From<super::super::WireError> for TransportError {
    fn from(error: super::super::WireError) -> Self {
        Self::Protocol(error.to_string())
    }
}

#[derive(Clone, Debug)]
enum ReadyState {
    Pending,
    Ready,
    Failed(TransportError),
}

pub(crate) type TransportErrorSink =
    Arc<dyn Fn(crate::extensions::runtime::ExtensionError) + Send + Sync>;

#[derive(Clone)]
struct TransportReporter {
    extension_path: String,
    emit: TransportErrorSink,
}

#[derive(Default)]
struct TerminalInner {
    cause: Option<TransportError>,
    reporter: Option<TransportReporter>,
    idle_failure: Option<TransportError>,
    reported: bool,
}

const PANIC_PLACEHOLDER: &str = "native transport task panicked";

/// Per-connection terminal transport cause and one-shot idle-failure relay.
#[derive(Clone, Default)]
pub(super) struct TerminalState(Arc<Mutex<TerminalInner>>);

impl TerminalState {
    fn lock(&self) -> std::sync::MutexGuard<'_, TerminalInner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn record_cause(&self, error: &TransportError) {
        let mut inner = self.lock();
        if inner.cause.is_none() {
            inner.cause = Some(error.clone());
        }
    }

    pub(super) fn cause(&self) -> Option<TransportError> {
        self.lock().cause.clone()
    }

    pub(super) fn or_closed(&self) -> TransportError {
        self.cause().unwrap_or(TransportError::Closed)
    }

    pub(super) fn mark_dispatch_notified(&self) {
        self.lock().reported = true;
    }

    pub(super) fn bind_reporter(&self, extension_path: String, emit: TransportErrorSink) {
        let pending = {
            let mut inner = self.lock();
            let reporter = TransportReporter {
                extension_path,
                emit,
            };
            inner.reporter = Some(reporter.clone());
            if !inner.reported
                && let Some(error) = inner.idle_failure.take()
            {
                inner.reported = true;
                Some((reporter, error))
            } else {
                None
            }
        };
        if let Some((reporter, error)) = pending {
            emit_transport_error(&reporter, &error);
        }
    }

    pub(super) fn report_idle_failure(&self, error: &TransportError) {
        self.report_failure(error, false);
    }

    pub(super) fn report_join_failure(&self, error: &TransportError) {
        self.report_failure(error, true);
    }

    fn report_failure(&self, error: &TransportError, replace_panic_placeholder: bool) {
        let target = {
            let mut inner = self.lock();
            if inner.cause.is_none()
                || (replace_panic_placeholder
                    && matches!(
                        &inner.cause,
                        Some(TransportError::Io(message)) if message == PANIC_PLACEHOLDER
                    ))
            {
                inner.cause = Some(error.clone());
            }
            if inner.reported {
                None
            } else if let Some(reporter) = inner.reporter.clone() {
                inner.reported = true;
                Some((
                    reporter,
                    inner.cause.clone().unwrap_or_else(|| error.clone()),
                ))
            } else {
                let retained = inner.cause.clone().unwrap_or_else(|| error.clone());
                if replace_panic_placeholder {
                    inner.idle_failure = Some(retained);
                } else {
                    inner.idle_failure.get_or_insert(retained);
                }
                None
            }
        };
        if let Some((reporter, error)) = target {
            emit_transport_error(&reporter, &error);
        }
    }
}

fn emit_transport_error(reporter: &TransportReporter, error: &TransportError) {
    (reporter.emit)(crate::extensions::runtime::ExtensionError {
        extension_path: reporter.extension_path.clone(),
        event: "transport".to_owned(),
        error: error.to_string(),
        stack: None,
    });
}

#[derive(Clone, Debug)]
pub(crate) struct TransportPolicy {
    pub(crate) bytes: usize,
    pub(crate) frame_bytes: usize,
    pub(crate) queued_intents: usize,
    pub(crate) roots: usize,
    pub(crate) jobs: usize,
    pub(crate) metadata: usize,
    pub(crate) declarations: usize,
    pub(crate) updates: usize,
    pub(crate) shutdown_grace: Duration,
}

impl Default for TransportPolicy {
    fn default() -> Self {
        Self {
            bytes: 64 * 1024 * 1024,
            frame_bytes: pi_protocol::DEFAULT_MAX_FRAME_LENGTH,
            queued_intents: 64,
            roots: 64,
            jobs: 128,
            metadata: 4096,
            declarations: 1024,
            updates: 32,
            shutdown_grace: Duration::from_secs(2),
        }
    }
}

/// `reaped` is false when the supervisor still owns the child after the deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Closed {
    pub(crate) reaped: bool,
}

#[derive(Clone)]
pub(crate) struct ProcessHandle {
    control: Control,
    state: watch::Receiver<io::ProcessState>,
    #[cfg(test)]
    pid: Option<u32>,
}

impl ProcessHandle {
    pub(crate) fn supervise(child: tokio::process::Child, grace: Duration) -> Self {
        #[cfg(test)]
        let pid = child.id();
        let control = control(grace);
        let state = io::supervise(child, control.closing.subscribe());
        Self {
            control,
            state,
            #[cfg(test)]
            pid,
        }
    }

    #[cfg(test)]
    pub(crate) const fn pid(&self) -> Option<u32> {
        self.pid
    }

    pub(crate) fn shutdown(&self) {
        self.control.shutdown();
    }

    pub(crate) fn is_finished(&self) -> bool {
        !matches!(*self.state.borrow(), io::ProcessState::Running)
    }

    pub(crate) fn was_reaped(&self) -> bool {
        self.state.borrow().reaped()
    }

    pub(crate) async fn finished(&self) -> Result<Closed, TransportError> {
        self.shutdown();
        let mut state = self.state.clone();
        let deadline = (*self.control.closing.borrow()).unwrap_or_else(Instant::now);
        loop {
            let current = *state.borrow_and_update();
            match current {
                io::ProcessState::Reaped => return Ok(Closed { reaped: true }),
                io::ProcessState::ReapFailed => {
                    return Err(TransportError::Io("child wait failed".to_owned()));
                }
                io::ProcessState::Running => {}
            }
            tokio::select! {
                () = tokio::time::sleep_until(deadline) => return Ok(Closed { reaped: state.borrow().reaped() }),
                result = state.changed() => if result.is_err() { return Err(TransportError::Closed); },
            }
        }
    }
}

struct SupervisedStdio {
    reader: Option<Box<dyn AsyncRead + Unpin + Send>>,
    writer: Option<Box<dyn AsyncWrite + Unpin + Send>>,
    process: ProcessHandle,
}

impl SupervisedStdio {
    fn new(mut child: tokio::process::Child, grace: Duration) -> Result<Self, TransportError> {
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let piped_stderr = child.stderr.is_some();
        let process = ProcessHandle::supervise(child, grace);
        if piped_stderr {
            process.shutdown();
            return Err(TransportError::Io(
                "piped stderr is unsupported; inherit stderr to preserve diagnostics".to_owned(),
            ));
        }
        match (stdin, stdout) {
            (Some(stdin), Some(stdout)) => Ok(Self {
                reader: Some(Box::new(stdout)),
                writer: Some(Box::new(stdin)),
                process,
            }),
            (None, _) => {
                process.shutdown();
                Err(TransportError::Io("missing piped stdin".to_owned()))
            }
            (_, None) => {
                process.shutdown();
                Err(TransportError::Io("missing piped stdout".to_owned()))
            }
        }
    }
}

impl Drop for SupervisedStdio {
    fn drop(&mut self) {
        if self.reader.is_some() || self.writer.is_some() {
            self.process.shutdown();
        }
    }
}

#[cfg(test)]
pub(crate) struct Driven<T> {
    pub(crate) output: T,
    pub(crate) closed: Closed,
}

#[derive(Clone)]
struct Control {
    admission: Arc<AtomicU8>,
    wake: Arc<Notify>,
    closing: watch::Sender<Option<Instant>>,
    grace: Duration,
}

impl Control {
    fn retire(&self) {
        self.admission.fetch_max(1, Ordering::SeqCst);
        self.wake.notify_one();
    }

    fn shutdown(&self) {
        self.admission.store(2, Ordering::SeqCst);
        self.closing.send_if_modified(|deadline| {
            if deadline.is_none() {
                *deadline = Some(Instant::now() + self.grace);
                true
            } else {
                false
            }
        });
        self.wake.notify_one();
    }
}

#[derive(Clone)]
struct Budget(Arc<Semaphore>);

struct Charged<T> {
    value: T,
    charge: OwnedSemaphorePermit,
}

struct Counter(usize);

impl std::io::Write for Counter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(bytes.len());
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Budget {
    fn reserve(&self, bytes: usize) -> Result<OwnedSemaphorePermit, TransportError> {
        let bytes = u32::try_from(bytes).map_err(|_| TransportError::Capacity)?;
        self.0
            .clone()
            .try_acquire_many_owned(bytes)
            .map_err(|_| TransportError::Capacity)
    }

    fn value<T: Serialize>(&self, value: &T) -> Result<OwnedSemaphorePermit, TransportError> {
        let mut count = Counter(0);
        serde_json::to_writer(&mut count, value)
            .map_err(|error| TransportError::Protocol(error.to_string()))?;
        // Small CBOR/JSON scalars can expand into heap-backed map nodes. This
        // conservative charge includes decoded structure, not just wire bytes.
        self.reserve(count.0.saturating_mul(64).saturating_add(1024))
    }

    fn charged<T: Serialize>(&self, value: T) -> Result<Charged<T>, TransportError> {
        Ok(Charged {
            charge: self.value(&value)?,
            value,
        })
    }
}

#[derive(Clone)]
pub(crate) struct Endpoint {
    sender: mpsc::Sender<Charged<Intent>>,
    budget: Budget,
    control: Control,
    ready: watch::Receiver<ReadyState>,
    terminal: TerminalState,
}

impl Endpoint {
    pub(crate) fn bind_error_reporter(&self, extension_path: String, emit: TransportErrorSink) {
        self.terminal.bind_reporter(extension_path, emit);
    }

    pub(crate) async fn ready(&self) -> Result<(), TransportError> {
        let mut ready = self.ready.clone();
        loop {
            let state = ready.borrow_and_update().clone();
            match state {
                ReadyState::Ready => return Ok(()),
                ReadyState::Failed(error) => return Err(error),
                ReadyState::Pending => {}
            }
            if ready.changed().await.is_err() {
                return Err(self.terminal.or_closed());
            }
        }
    }

    pub(crate) async fn declarations(
        &self,
    ) -> Result<Vec<(DeclarationKind, Value)>, TransportError> {
        self.ready().await?;
        let (reply, receive) = oneshot::channel();
        self.enqueue(Intent::Declarations { reply }, self.budget.reserve(1024)?)?;
        Ok(receive.await.map_err(|_| self.terminal.or_closed())??.value)
    }

    #[cfg(test)]
    pub(crate) async fn command(
        &self,
        name: String,
        args: String,
    ) -> Result<DispatchTicket, TransportError> {
        self.dispatch(Dispatch::Command { name, args }).await
    }

    #[cfg(test)]
    pub(crate) async fn dispatch(
        &self,
        operation: Dispatch,
    ) -> Result<DispatchTicket, TransportError> {
        self.dispatch_to(operation, None, None).await
    }

    pub(crate) async fn dispatch_scoped(
        &self,
        operation: Dispatch,
        capability: ScopeCapability,
    ) -> Result<DispatchTicket, TransportError> {
        self.dispatch_to(operation, None, Some(capability)).await
    }

    async fn dispatch_to(
        &self,
        operation: Dispatch,
        target: Option<RequestKey>,
        capability: Option<ScopeCapability>,
    ) -> Result<DispatchTicket, TransportError> {
        let mode = self.control.admission.load(Ordering::SeqCst);
        if mode == 2 {
            return Err(self.terminal.or_closed());
        }
        if mode == 1 && target.is_none() {
            return Err(TransportError::Retiring);
        }
        let charge = self.budget.value(&operation)?;
        self.ready().await?;
        let (reply, receive) = oneshot::channel();
        self.enqueue(
            Intent::Dispatch {
                operation,
                target,
                capability,
                reply,
            },
            charge,
        )?;
        receive.await.map_err(|_| self.terminal.or_closed())?
    }

    fn enqueue(&self, value: Intent, charge: OwnedSemaphorePermit) -> Result<(), TransportError> {
        self.sender
            .try_send(Charged { value, charge })
            .map_err(|error| match error {
                mpsc::error::TrySendError::Full(_) => TransportError::Capacity,
                mpsc::error::TrySendError::Closed(_) => self.terminal.or_closed(),
            })
    }

    pub(crate) fn retire(&self) {
        self.control.retire();
    }
    pub(crate) fn shutdown(&self) {
        self.control.shutdown();
    }
}

#[derive(Debug)]
pub(crate) struct DispatchResult {
    pub(crate) value: Value,
    pub(crate) outcome: CallbackOutcome,
}

pub(crate) struct DispatchTicket {
    terminal: oneshot::Receiver<Result<Charged<(Value, CallbackOutcome)>, TransportError>>,
    terminal_state: TerminalState,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Retains the update channel until the dispatch ticket settles; inactive bindings do not consume updates"
        )
    )]
    updates: mpsc::Receiver<Charged<Value>>,
    cancelled: Arc<AtomicBool>,
    wake: Arc<Notify>,
    settled: bool,
}

impl DispatchTicket {
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.wake.notify_one();
    }

    #[cfg(test)]
    pub(crate) async fn update(&mut self) -> Option<Value> {
        self.updates.recv().await.map(|value| value.value)
    }

    pub(crate) async fn result(mut self) -> Result<DispatchResult, TransportError> {
        let reply = (&mut self.terminal)
            .await
            .map_err(|_| self.terminal_state.or_closed())?;
        self.settled = true;
        let (value, outcome) = reply?.value;
        Ok(DispatchResult { value, outcome })
    }
}

impl Drop for DispatchTicket {
    fn drop(&mut self) {
        if !self.settled {
            self.cancel();
        }
    }
}

#[derive(Clone)]
pub(crate) enum ScopeCapability {
    Ordinary(crate::extensions::runtime::HandlerContext),
    Command(Arc<crate::extensions::runner::ExtensionCommandContext>),
}

impl ScopeCapability {
    fn ordinary(&self) -> &crate::extensions::runtime::HandlerContext {
        match self {
            Self::Ordinary(context) => context,
            Self::Command(context) => context,
        }
    }
}

#[derive(Clone)]
pub(crate) struct RequestContext {
    endpoint: Endpoint,
    owner: RequestKey,
    #[cfg(test)]
    access: Access,
    capability: Option<ScopeCapability>,
}

impl RequestContext {
    #[cfg(test)]
    pub(crate) const fn access(&self) -> Access {
        self.access
    }

    #[cfg(test)]
    pub(crate) async fn event(
        &self,
        channel: String,
        payload: Value,
    ) -> Result<DispatchTicket, TransportError> {
        self.endpoint
            .dispatch_to(Dispatch::Event { channel, payload }, Some(self.owner), None)
            .await
    }

    pub(crate) async fn event_scoped(
        &self,
        channel: String,
        payload: Value,
        context: crate::extensions::runtime::HandlerContext,
    ) -> Result<DispatchTicket, TransportError> {
        self.endpoint
            .dispatch_to(
                Dispatch::Event { channel, payload },
                Some(self.owner),
                Some(ScopeCapability::Ordinary(context)),
            )
            .await
    }

    /// Certifies transport publication, not the external runtime mutation.
    pub(crate) async fn applied(&self) -> Result<AppliedRequest, TransportError> {
        let (reply, receive) = oneshot::channel();
        self.endpoint.enqueue(
            Intent::Applied {
                owner: self.owner,
                reply,
            },
            self.endpoint.budget.reserve(1024)?,
        )?;
        let generation = receive
            .await
            .map_err(|_| self.endpoint.terminal.or_closed())??;
        Ok(AppliedRequest {
            context: self.clone(),
            generation,
        })
    }
}

/// Opaque request-bound epoch. No caller can supply callback addresses.
pub(crate) struct AppliedRequest {
    context: RequestContext,
    generation: Generation,
}

impl AppliedRequest {
    pub(crate) async fn setup(
        &self,
        manager: ManagerTransfer,
    ) -> Result<SetupCompletion, TransportError> {
        let charge = self
            .context
            .endpoint
            .budget
            .value(&manager)
            .map_err(|_| TransportError::OwnershipInterrupted)?;
        let (reply, receive) = oneshot::channel();
        self.context
            .endpoint
            .enqueue(
                Intent::Setup {
                    owner: self.context.owner,
                    generation: self.generation,
                    manager,
                    reply,
                },
                charge,
            )
            .map_err(|_| TransportError::OwnershipInterrupted)?;
        let (manager, outcome) = receive
            .await
            .map_err(|_| TransportError::OwnershipInterrupted)??
            .value;
        Ok(SetupCompletion { manager, outcome })
    }

    #[cfg(test)]
    pub(crate) async fn with_session(
        &self,
        context: ContextSnapshot,
    ) -> Result<CallbackOutcome, TransportError> {
        let charge = self.context.endpoint.budget.value(&context)?;
        let (reply, receive) = oneshot::channel();
        self.context.endpoint.enqueue(
            Intent::Continuation {
                owner: self.context.owner,
                generation: self.generation,
                context: Box::new(context),
                reply,
            },
            charge,
        )?;
        Ok(receive
            .await
            .map_err(|_| TransportError::OwnershipInterrupted)??
            .value)
    }
}

pub(crate) enum ApplicationRequest {
    Lifecycle {
        context: RequestContext,
        action: LifecycleAction,
    },
    Service {
        context: RequestContext,
        service: Service,
        method: String,
        params: Option<Value>,
    },
}

pub(crate) struct ServiceReply {
    pub(crate) value: Value,
    pub(crate) outcome: CallbackOutcome,
    pub(crate) signal: Option<watch::Receiver<bool>>,
}

pub(crate) enum ApplicationCompletion {
    Lifecycle(Result<LifecycleValue, RemoteError>),
    Message(CallbackOutcome),
    Service(ServiceReply),
}

pub(crate) trait LocalApplication {
    fn begin(&self, request: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion>;

    fn messages(&self) -> Option<&dyn LocalMessageApplication> {
        None
    }
}

pub(crate) trait LocalMessageApplication {
    fn begin_message(
        &self,
        context: RequestContext,
        message: AwaitedMessage,
    ) -> LocalFuture<'_, CallbackOutcome>;
}

fn unsupported() -> RemoteError {
    RemoteError {
        code: "unsupported_inactive_slice".to_owned(),
        message: "This operation is outside the inactive native new-session slice".to_owned(),
        stack: None,
    }
}

enum Intent {
    Declarations {
        reply: Reply<Vec<(DeclarationKind, Value)>>,
    },
    Dispatch {
        operation: Dispatch,
        target: Option<RequestKey>,
        capability: Option<ScopeCapability>,
        reply: oneshot::Sender<Result<DispatchTicket, TransportError>>,
    },
    Applied {
        owner: RequestKey,
        reply: oneshot::Sender<Result<Generation, TransportError>>,
    },
    Setup {
        owner: RequestKey,
        generation: Generation,
        manager: ManagerTransfer,
        reply: Reply<(ManagerTransfer, CallbackOutcome)>,
    },
    #[cfg(test)]
    Continuation {
        owner: RequestKey,
        generation: Generation,
        context: Box<ContextSnapshot>,
        reply: Reply<CallbackOutcome>,
    },
}

pub(crate) struct Connection<'a> {
    pub(crate) endpoint: Endpoint,
    pub(crate) driver: Driver<'a>,
}

impl<'a> Connection<'a> {
    #[cfg(test)]
    pub(crate) fn host(
        child: tokio::process::Child,
        policy: TransportPolicy,
        application: &'a dyn LocalApplication,
    ) -> Result<Self, TransportError> {
        Self::supervised_with_terminal(
            SupervisedStdio::new(child, policy.shutdown_grace)?,
            policy,
            application,
            TerminalState::default(),
        )
    }

    fn supervised_with_terminal(
        mut parts: SupervisedStdio,
        policy: TransportPolicy,
        application: &'a dyn LocalApplication,
        terminal: TerminalState,
    ) -> Result<Self, TransportError> {
        let reader = parts.reader.take().ok_or(TransportError::Closed)?;
        let writer = parts.writer.take().ok_or(TransportError::Closed)?;
        Self::connect_with_terminal(
            reader,
            writer,
            policy,
            application,
            parts.process.control.clone(),
            Some(parts.process.state.clone()),
            terminal,
        )
    }

    #[cfg(test)]
    fn connect(
        reader: Box<dyn AsyncRead + Unpin + Send>,
        writer: Box<dyn AsyncWrite + Unpin + Send>,
        policy: TransportPolicy,
        application: &'a dyn LocalApplication,
        control: Control,
        process: Option<watch::Receiver<io::ProcessState>>,
    ) -> Result<Self, TransportError> {
        Self::connect_with_terminal(
            reader,
            writer,
            policy,
            application,
            control,
            process,
            TerminalState::default(),
        )
    }

    fn connect_with_terminal(
        reader: Box<dyn AsyncRead + Unpin + Send>,
        writer: Box<dyn AsyncWrite + Unpin + Send>,
        policy: TransportPolicy,
        application: &'a dyn LocalApplication,
        control: Control,
        process: Option<watch::Receiver<io::ProcessState>>,
        terminal: TerminalState,
    ) -> Result<Self, TransportError> {
        if policy.queued_intents == 0
            || policy.updates == 0
            || policy.frame_bytes == 0
            || policy.frame_bytes > pi_protocol::DEFAULT_MAX_FRAME_LENGTH
            || policy.bytes > u32::MAX as usize
        {
            control.shutdown();
            return Err(TransportError::Capacity);
        }
        let budget = Budget(Arc::new(Semaphore::new(policy.bytes)));
        let (sender, intents) = mpsc::channel(policy.queued_intents);
        let (ready, ready_rx) = watch::channel(ReadyState::Pending);
        let endpoint = Endpoint {
            sender,
            budget: budget.clone(),
            control: control.clone(),
            ready: ready_rx,
            terminal: terminal.clone(),
        };
        let driver = Driver {
            application,
            endpoint: endpoint.clone(),
            intents,
            ready,
            control,
            terminal,
            process,
            reader: io::Reader::new(reader, policy.frame_bytes, budget.clone()),
            writer: io::Writer::new(writer, budget.clone()),
            state: state::State::new(policy, budget)?,
            jobs: FuturesUnordered::new(),
            signals: BTreeMap::new(),
            shutdown_queued: false,
        };
        Ok(Self { endpoint, driver })
    }
}

fn control(grace: Duration) -> Control {
    Control {
        admission: Arc::new(AtomicU8::new(0)),
        wake: Arc::new(Notify::new()),
        closing: watch::channel(None).0,
        grace,
    }
}

type Job<'a> = LocalFuture<
    'a,
    (
        RequestKey,
        Result<ApplicationCompletion, futures_util::future::Aborted>,
        OwnedSemaphorePermit,
    ),
>;
type SignalJob<'a> = LocalFuture<'a, Option<(Access, bool, watch::Receiver<bool>)>>;

struct SignalEntry<'a> {
    call: CallId,
    future: SignalJob<'a>,
    _charge: OwnedSemaphorePermit,
}

pub(crate) struct Driver<'a> {
    application: &'a dyn LocalApplication,
    endpoint: Endpoint,
    intents: mpsc::Receiver<Charged<Intent>>,
    ready: watch::Sender<ReadyState>,
    control: Control,
    terminal: TerminalState,
    process: Option<watch::Receiver<io::ProcessState>>,
    reader: io::Reader,
    writer: io::Writer,
    state: state::State,
    jobs: FuturesUnordered<Job<'a>>,
    signals: BTreeMap<RequestKey, SignalEntry<'a>>,
    shutdown_queued: bool,
}

impl Drop for Driver<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let error = TransportError::Io(PANIC_PLACEHOLDER.to_owned());
            self.record_terminal_failure(&error);
            if !self.state.calls.is_empty() {
                self.terminal.mark_dispatch_notified();
            }
        }
        self.control.shutdown();
    }
}

impl Driver<'_> {
    fn record_terminal_failure(&self, error: &TransportError) {
        self.terminal.record_cause(error);
        self.ready.send_replace(ReadyState::Failed(error.clone()));
    }

    fn close_pending_ready(&self) {
        self.ready.send_if_modified(|state| {
            if matches!(state, ReadyState::Pending) {
                *state = ReadyState::Failed(self.terminal.or_closed());
                true
            } else {
                false
            }
        });
    }

    fn is_expected_stop(&self) -> bool {
        let mode = self.control.admission.load(Ordering::SeqCst);
        mode == 2 || (mode == 1 && self.state.calls.is_empty())
    }

    fn process_exit_error(&mut self) -> TransportError {
        match self
            .process
            .as_mut()
            .map(|process| *process.borrow_and_update())
        {
            Some(io::ProcessState::ReapFailed) => {
                TransportError::Io("child reaper wait failed".to_owned())
            }
            _ => TransportError::Io("child exited unexpectedly".to_owned()),
        }
    }

    /// The driver must be polled wherever handle work is awaited.
    #[cfg(test)]
    pub(crate) async fn drive_until<F: Future>(
        mut self,
        work: F,
    ) -> Result<Driven<F::Output>, TransportError> {
        tokio::pin!(work);
        let outcome = {
            let run = self.pump();
            tokio::pin!(run);
            tokio::select! {
                result = &mut work => Ok(Some(result)),
                result = &mut run => result.map(|()| None),
            }
        };
        let failure = outcome.as_ref().err().cloned();
        if let Some(error) = &failure {
            self.record_terminal_failure(error);
        } else {
            self.close_pending_ready();
        }
        self.control.shutdown();
        let (outcome, closed) = if matches!(outcome, Ok(None)) {
            let finish = self.finish(failure.as_ref());
            tokio::pin!(finish);
            tokio::select! {
                output = &mut work => (Ok(output), finish.await),
                closed = &mut finish => (
                    work.as_mut().now_or_never().ok_or(TransportError::Closed),
                    closed,
                ),
            }
        } else {
            let closed = self.finish(failure.as_ref()).await;
            (
                outcome.and_then(|output| output.ok_or(TransportError::Closed)),
                closed,
            )
        };
        outcome
            .map(|output| Driven { output, closed })
            .map_err(|error| {
                if closed.reaped {
                    error
                } else {
                    TransportError::ReapingIncomplete(Box::new(error))
                }
            })
    }

    pub(crate) async fn run(mut self) -> Result<Closed, TransportError> {
        let result = self.pump().await;
        let failure = result.as_ref().err().cloned();
        if let Some(error) = &failure {
            self.record_terminal_failure(error);
        } else {
            self.close_pending_ready();
        }
        self.control.shutdown();
        let report = self.finish(failure.as_ref()).await;
        result.map(|()| report).map_err(|error| {
            if report.reaped {
                error
            } else {
                TransportError::ReapingIncomplete(Box::new(error))
            }
        })
    }

    async fn finish(&mut self, failure: Option<&TransportError>) -> Closed {
        self.jobs.clear();
        self.signals.clear();
        let interrupt_cause = failure.cloned().unwrap_or(TransportError::Closed);
        let mut delivered_to_dispatch = self.state.interrupt(&interrupt_cause);
        self.intents.close();
        while let Ok(intent) = self.intents.try_recv() {
            if let Intent::Dispatch { reply, .. } = intent.value
                && !reply.is_closed()
            {
                delivered_to_dispatch = true;
            }
        }
        if let Some(error) = failure {
            if delivered_to_dispatch {
                self.terminal.mark_dispatch_notified();
            } else {
                self.terminal.report_idle_failure(error);
            }
        }
        let deadline = (*self.control.closing.borrow()).unwrap_or_else(Instant::now);
        if !self.shutdown_queued {
            let _ = self.send(Frame::Shutdown);
        }
        while self.writer.pending() && Instant::now() < deadline {
            if !matches!(
                tokio::time::timeout_at(deadline, self.writer.write_one_frame()).await,
                Ok(Ok(()))
            ) {
                break;
            }
        }
        self.writer.close();
        let Some(process) = &mut self.process else {
            return Closed { reaped: true };
        };
        loop {
            if process.borrow_and_update().reaped() {
                return Closed { reaped: true };
            }
            tokio::select! {
                () = tokio::time::sleep_until(deadline) => return Closed { reaped: process.borrow().reaped() },
                result = process.changed() => if result.is_err() { return Closed { reaped: false }; },
            }
        }
    }
}

impl<'a> Driver<'a> {
    async fn pump(&mut self) -> Result<(), TransportError> {
        loop {
            if self.control.admission.load(Ordering::SeqCst) == 2 {
                return Ok(());
            }
            self.cancel_requested()?;
            if self.control.admission.load(Ordering::SeqCst) == 1 && self.state.calls.is_empty() {
                self.control.shutdown();
                return Ok(());
            }
            tokio::select! {
                () = self.control.wake.notified() => {}
                frame = self.reader.next() => {
                    match frame {
                        Ok(Some(frame)) => self.incoming(frame)?,
                        Ok(None) => {
                            if self.is_expected_stop() {
                                self.control.shutdown();
                                return Ok(());
                            }
                            return Err(TransportError::Io("child stdout EOF".into()));
                        }
                        Err(error) => {
                            if self.is_expected_stop() {
                                self.control.shutdown();
                                return Ok(());
                            }
                            return Err(error);
                        }
                    }
                }
                result = self.writer.write_one_frame(), if self.writer.pending() => {
                    if let Err(error) = result {
                        if self.is_expected_stop() {
                            self.control.shutdown();
                            return Ok(());
                        }
                        return Err(error);
                    }
                }
                intent = self.intents.recv() => {
                    if let Some(intent) = intent { self.intent(intent.value)?; }
                }
                job = self.jobs.next(), if !self.jobs.is_empty() => {
                    if let Some((owner, completion, _charge)) = job
                        && let Ok(completion) = completion
                        && self.state.requests.contains_key(&owner)
                    {
                        self.complete(owner, completion)?;
                    }
                }
                signal = std::future::poll_fn(|cx| {
                    for (owner, entry) in &mut self.signals {
                        if let std::task::Poll::Ready(value) = entry.future.as_mut().poll(cx) {
                            return std::task::Poll::Ready((*owner, value));
                        }
                    }
                    std::task::Poll::Pending
                }), if !self.signals.is_empty() => {
                    let (owner, signal) = signal;
                    self.signals.remove(&owner);
                    if let Some((access, aborted, receive)) = signal {
                        self.send(Frame::Signal { access, request: owner.request, aborted })?;
                        self.signal(owner, access, receive)?;
                    }
                }
                () = async {
                    match &mut self.process {
                        Some(process) => {
                            if matches!(*process.borrow(), io::ProcessState::Running) {
                                let _ = process.changed().await;
                            }
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    if self.is_expected_stop() {
                        self.control.shutdown();
                        return Ok(());
                    }
                    let drain_deadline =
                        Instant::now() + self.control.grace.min(Duration::from_millis(50));
                    loop {
                        match tokio::time::timeout_at(drain_deadline, self.reader.next()).await {
                            Ok(Ok(Some(frame))) => self.incoming(frame)?,
                            Ok(Ok(None)) | Err(_) => break,
                            Ok(Err(error)) => return Err(error),
                        }
                    }
                    return Err(self.process_exit_error());
                }
            }
        }
    }

    fn signal(
        &mut self,
        owner: RequestKey,
        access: Access,
        mut receive: watch::Receiver<bool>,
    ) -> Result<(), TransportError> {
        let charge = self.state.budget.reserve(1024)?;
        self.signals.insert(
            owner,
            SignalEntry {
                call: access.call,
                _charge: charge,
                future: Box::pin(async move {
                    receive.changed().await.ok()?;
                    let aborted = *receive.borrow_and_update();
                    Some((access, aborted, receive))
                }),
            },
        );
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one exhaustive accepted-frame table keeps request and terminal routing together"
    )]
    fn incoming(&mut self, frame: Charged<Frame>) -> Result<(), TransportError> {
        let metadata_charge = match &frame.value {
            Frame::LifecycleCall { access, action, .. } => {
                Some((access.call, self.state.budget.value(action)?))
            }
            _ => None,
        };
        let acceptance = self
            .state
            .validator
            .accept(Direction::ChildToHost, &frame.value)?;
        if let Some((root, charge)) = metadata_charge {
            self.state
                .metadata_charges
                .entry(root)
                .or_default()
                .push(charge);
        }
        self.state.quota()?;
        if let Acceptance::Denied { owner, code } = acceptance {
            let error = RemoteError {
                code: code.into(),
                message: code.into(),
                stack: None,
            };
            let response = match frame.value {
                Frame::LifecycleCall { .. } => Frame::LifecycleError { owner, error },
                Frame::MessageCall { .. } => Frame::MessageComplete {
                    owner,
                    outcome: CallbackOutcome::Error(error),
                },
                Frame::ServiceCall { .. } => Frame::ServiceComplete {
                    owner,
                    value: Value::Null,
                    outcome: CallbackOutcome::Error(error),
                },
                _ => return Err(TransportError::Protocol("denial without request".into())),
            };
            return self.send(response);
        }
        match frame.value {
            Frame::Hello { .. } => self.send(Frame::Welcome {
                protocol_version: PROTOCOL_VERSION,
            })?,
            Frame::Declaration { kind, value } => {
                if self.state.declarations.len() >= self.state.policy.declarations {
                    return Err(TransportError::Capacity);
                }
                self.state
                    .declarations
                    .push(self.state.budget.charged((kind, value))?);
            }
            Frame::Ready => {
                self.ready.send_replace(ReadyState::Ready);
            }
            Frame::DispatchComplete {
                call,
                result,
                outcome,
            } => {
                let reply = self.state.budget.charged((result, outcome))?;
                self.retire_scope(ScopeId::Dispatch(call), RetireReason::Completed)?;
                let pending = self
                    .state
                    .calls
                    .remove(&call)
                    .ok_or_else(|| TransportError::Protocol("missing call route".into()))?;
                self.state.validator.compact_closed_root(call)?;
                self.state.metadata_charges.remove(&call);
                let _ = pending.terminal.send(Ok(reply));
            }
            Frame::DispatchUpdate { call, value } => {
                let value = self.state.budget.charged(value)?;
                self.state
                    .calls
                    .get(&call)
                    .ok_or_else(|| TransportError::Protocol("missing update route".into()))?
                    .updates
                    .try_send(value)
                    .map_err(|_| TransportError::Capacity)?;
            }
            Frame::SetupComplete {
                address,
                manager,
                outcome,
            } => {
                let pending = self.callback(address)?;
                #[cfg(not(test))]
                let state::CallbackReply::Setup(reply) = pending.reply;
                #[cfg(test)]
                let state::CallbackReply::Setup(reply) = pending.reply else {
                    return Err(TransportError::Protocol("callback kind mismatch".into()));
                };
                let _ = reply.send(Ok(self.state.budget.charged((manager, outcome))?));
            }
            #[cfg(not(test))]
            Frame::WithSessionComplete { address, .. } => {
                self.callback(address)?;
                return Err(TransportError::Protocol(
                    "unsupported continuation completion".into(),
                ));
            }
            #[cfg(test)]
            Frame::WithSessionComplete { address, outcome } => {
                let pending = self.callback(address)?;
                let state::CallbackReply::Continuation(reply) = pending.reply else {
                    return Err(TransportError::Protocol("callback kind mismatch".into()));
                };
                self.retire_scope(
                    ScopeId::Continuation(address.invocation),
                    RetireReason::Completed,
                )?;
                let _ = reply.send(Ok(self.state.budget.charged(outcome)?));
            }
            Frame::LifecycleCall {
                access,
                request,
                action,
            } => {
                let owner = RequestKey {
                    scope: access.scope,
                    request,
                };
                let setup = action.offers().0;
                #[cfg(test)]
                let continuation = action.offers().1;
                let context = self.context(owner, access);
                let application = self.application;
                self.begin(
                    owner,
                    access,
                    state::RequestKind::Lifecycle,
                    setup,
                    #[cfg(test)]
                    continuation,
                    move || application.begin(ApplicationRequest::Lifecycle { context, action }),
                    frame.charge,
                )?;
            }
            Frame::MessageCall {
                access,
                request,
                message,
            } => {
                let owner = RequestKey {
                    scope: access.scope,
                    request,
                };
                let context = self.context(owner, access);
                let application = self.application;
                self.begin(
                    owner,
                    access,
                    state::RequestKind::Message,
                    None,
                    #[cfg(test)]
                    None,
                    move || match application.messages() {
                        Some(handler) => {
                            let future = handler.begin_message(context, message);
                            Box::pin(async move { ApplicationCompletion::Message(future.await) })
                        }
                        None => Box::pin(async {
                            ApplicationCompletion::Message(CallbackOutcome::Error(unsupported()))
                        }),
                    },
                    frame.charge,
                )?;
            }
            Frame::ServiceCall {
                access,
                request,
                service,
                method,
                params,
            } => {
                let owner = RequestKey {
                    scope: access.scope,
                    request,
                };
                let context = self.context(owner, access);
                let application = self.application;
                self.begin(
                    owner,
                    access,
                    state::RequestKind::Service,
                    None,
                    #[cfg(test)]
                    None,
                    move || {
                        application.begin(ApplicationRequest::Service {
                            context,
                            service,
                            method,
                            params,
                        })
                    },
                    frame.charge,
                )?;
            }
            _ => return Err(TransportError::Protocol("unexpected child frame".into())),
        }
        Ok(())
    }

    fn context(&self, owner: RequestKey, access: Access) -> RequestContext {
        RequestContext {
            endpoint: self.endpoint.clone(),
            owner,
            #[cfg(test)]
            access,
            capability: self
                .state
                .calls
                .get(&access.call)
                .and_then(|call| call.capability.clone()),
        }
    }

    #[cfg_attr(
        test,
        expect(
            clippy::too_many_arguments,
            reason = "one accepted request installs one correlated local job"
        )
    )]
    fn begin(
        &mut self,
        owner: RequestKey,
        access: Access,
        kind: state::RequestKind,
        setup: Option<RegistrationId>,
        #[cfg(test)] continuation: Option<RegistrationId>,
        start: impl FnOnce() -> LocalFuture<'a, ApplicationCompletion>,
        charge: OwnedSemaphorePermit,
    ) -> Result<(), TransportError> {
        if self.jobs.len() >= self.state.policy.jobs {
            return Err(TransportError::Capacity);
        }
        let (abort, registration) = AbortHandle::new_pair();
        self.state.requests.insert(
            owner,
            state::PendingRequest {
                access,
                kind,
                setup,
                #[cfg(test)]
                continuation,
                generation: None,
                abort,
            },
        );
        let future = start();
        self.jobs.push(Box::pin(async move {
            let result = Abortable::new(future, registration).await;
            (owner, result, charge)
        }));
        Ok(())
    }

    fn callback(
        &mut self,
        address: CallbackAddress,
    ) -> Result<state::PendingCallback, TransportError> {
        let pending = self
            .state
            .callbacks
            .remove(&address.invocation)
            .ok_or_else(|| TransportError::Protocol("unknown callback route".into()))?;
        if pending.address != address {
            return Err(TransportError::Protocol("cross-owner callback".into()));
        }
        Ok(pending)
    }

    fn complete(
        &mut self,
        owner: RequestKey,
        completion: ApplicationCompletion,
    ) -> Result<(), TransportError> {
        let pending = self
            .state
            .requests
            .get(&owner)
            .ok_or(TransportError::Cancelled)?;
        let access = pending.access;
        let (frame, signal) = match (pending.kind, completion) {
            (state::RequestKind::Lifecycle, ApplicationCompletion::Lifecycle(result)) => (
                match result {
                    Ok(value) => Frame::LifecycleResult { owner, value },
                    Err(error) => Frame::LifecycleError { owner, error },
                },
                None,
            ),
            (state::RequestKind::Message, ApplicationCompletion::Message(outcome)) => {
                (Frame::MessageComplete { owner, outcome }, None)
            }
            (state::RequestKind::Service, ApplicationCompletion::Service(reply)) => (
                Frame::ServiceComplete {
                    owner,
                    value: reply.value,
                    outcome: reply.outcome,
                },
                reply.signal,
            ),
            _ => {
                return Err(TransportError::Protocol(
                    "application completion kind mismatch".into(),
                ));
            }
        };
        let _charge = self.state.budget.value(&frame)?;
        self.send(frame)?;
        self.state.requests.remove(&owner);
        if let Some(mut receive) = signal {
            let aborted = *receive.borrow_and_update();
            if aborted {
                self.send(Frame::Signal {
                    access,
                    request: owner.request,
                    aborted,
                })?;
            }
            self.signal(owner, access, receive)?;
        }
        Ok(())
    }

    fn retire_scope(&mut self, scope: ScopeId, reason: RetireReason) -> Result<(), TransportError> {
        match scope {
            ScopeId::Dispatch(call) => {
                self.signals.retain(|_, entry| entry.call != call);
            }
            ScopeId::Continuation(_) => {
                self.signals.retain(|owner, _| owner.scope != scope);
            }
        }
        self.send(Frame::ScopeRetired { scope, reason })
    }

    fn cancel_requested(&mut self) -> Result<(), TransportError> {
        let chains: Vec<_> = self
            .state
            .calls
            .values()
            .filter(|call| call.cancelled.load(Ordering::SeqCst))
            .map(|call| call.chain)
            .collect();
        let roots: Vec<_> = self
            .state
            .calls
            .iter()
            .filter(|(_, call)| chains.contains(&call.chain))
            .map(|(id, _)| *id)
            .collect();
        for root in roots {
            self.send(Frame::CancelScope {
                scope: ScopeId::Dispatch(root),
            })?;
            let owners: Vec<_> = self
                .state
                .requests
                .iter()
                .filter(|(_, request)| request.access.call == root)
                .map(|(owner, _)| *owner)
                .collect();
            for owner in &owners {
                if let Some(request) = self.state.requests.remove(owner) {
                    request.abort.abort();
                }
            }
            let invocations: Vec<_> = self
                .state
                .callbacks
                .iter()
                .filter(|(_, callback)| owners.contains(&callback.address.owner))
                .map(|(id, _)| *id)
                .collect();
            for invocation in invocations {
                if let Some(callback) = self.state.callbacks.remove(&invocation) {
                    match callback.reply {
                        state::CallbackReply::Setup(reply) => {
                            let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                        }
                        #[cfg(test)]
                        state::CallbackReply::Continuation(reply) => {
                            let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                        }
                    }
                }
            }
            self.retire_scope(ScopeId::Dispatch(root), RetireReason::Cancelled)?;
            self.state.validator.compact_closed_root(root)?;
            self.state.metadata_charges.remove(&root);
            if let Some(call) = self.state.calls.remove(&root) {
                let _ = call.terminal.send(Err(TransportError::Cancelled));
            }
        }
        Ok(())
    }
}
