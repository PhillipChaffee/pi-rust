use std::{cell::Cell, fmt, future::Future, marker::PhantomData, pin::Pin, rc::Rc};

use serde::{Serialize, de::DeserializeOwned};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use super::{
    PluginError, Result, codec,
    contract::{
        Arguments, Implementation, Keyed, LocalMember, Method, NativePayload, Service, Singleton,
        StateMember, sealed::Pending,
    },
    invalid,
    setup::{Cleanup, Requirement, Spawner},
    state::{Producer, Source},
    wire::{self, Capability, Operation, Outcome, Owner, Payload, Request, Target},
};

/// A future that may retain single-threaded plugin objects.
pub type LocalFuture<T> = Pin<Box<dyn Future<Output = T> + 'static>>;

/// Serializable invocation metadata. V1 declares no arbitrary context fields.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InvocationMetadata {}

/// A cancellation notification, independent of retained callback lifetime.
#[derive(Clone)]
pub struct Cancellation(pub(super) CancellationToken);
impl fmt::Debug for Cancellation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cancellation")
            .field("cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}
impl Cancellation {
    /// Whether cancellation has been accepted for this invocation.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }
    /// Waits without blocking the conversation reader.
    pub async fn cancelled(&self) {
        self.0.cancelled().await;
    }
}

/// An immutable call context capturing the exact owner and cancellation child.
#[derive(Clone)]
pub struct Invocation {
    pub(super) runtime: Runtime,
    pub(super) request: Option<Request>,
    pub(super) cancellation: Cancellation,
    metadata: InvocationMetadata,
}
impl fmt::Debug for Invocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Invocation")
            .field("metadata", &self.metadata)
            .field("cancellation", &self.cancellation)
            .finish_non_exhaustive()
    }
}
impl Invocation {
    pub(super) const fn new(
        runtime: Runtime,
        request: Option<Request>,
        token: CancellationToken,
    ) -> Self {
        Self {
            runtime,
            request,
            cancellation: Cancellation(token),
            metadata: InvocationMetadata {},
        }
    }
    /// The declared serializable metadata, never arbitrary chord Context objects.
    #[must_use]
    pub const fn metadata(&self) -> &InvocationMetadata {
        &self.metadata
    }
    /// Cancellation for this invocation.
    #[must_use]
    pub const fn cancellation(&self) -> &Cancellation {
        &self.cancellation
    }
    /// The lifecycle-bound runtime for this invocation's owner.
    #[must_use]
    pub const fn runtime(&self) -> &Runtime {
        &self.runtime
    }
}

#[derive(Clone)]
pub(super) struct Mailbox {
    pub(super) commands: mpsc::Sender<Command>,
    pub(super) control: mpsc::Sender<Control>,
    pub(super) failure: CancellationToken,
}
impl Mailbox {
    fn post_control(&self, control: Control) {
        if self.control.try_send(control).is_err() {
            self.failure.cancel();
        }
    }
}

/// A lifecycle-bound runtime. It cannot add setup declarations.
#[derive(Clone)]
pub struct Runtime {
    pub(super) domain: Rc<()>,
    pub(super) owner: Owner,
    pub(super) mailbox: Mailbox,
    pub(super) lifetime: CancellationToken,
}
impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime").finish_non_exhaustive()
    }
}

pub(super) enum Action {
    CheckLive,
    Wire(Operation),
    Call {
        target: Target,
        args: Pending,
        args_layout: wire::Layout,
        result: wire::Layout,
    },
    Invoke {
        capability: Capability,
        args: Pending,
        args_layout: wire::Layout,
        result: wire::Layout,
    },
    Spawn {
        spawner: Spawner,
        implementation: Implementation<Keyed>,
        key: String,
    },
    CreateSource(Source),
    Publish {
        source: Source,
        edit: EditBody,
    },
    Own(Cleanup),
    Subscribe {
        target: Target,
        delivery: mpsc::Sender<Result<RawDelivery>>,
    },
    Resolve {
        slot: wire::SlotId,
        member: String,
    },
}
pub(super) type EditBody =
    Box<dyn FnOnce(&pi_chord::delta::Tracker) -> Result<super::state::PreparedEdit>>;

#[derive(Clone)]
pub(super) enum Answer {
    Wire(Outcome),
    Local(Rc<dyn std::any::Any>),
}

pub(super) struct Command {
    pub(super) owner: Owner,
    pub(super) context: Option<Invocation>,
    pub(super) action: Action,
    pub(super) ticket: Rc<()>,
    pub(super) reply: ReplySink,
}

type ReplySender = Option<oneshot::Sender<Result<Answer>>>;
#[derive(Clone)]
pub(super) struct ReplySink(Rc<std::cell::RefCell<ReplySender>>);
impl ReplySink {
    pub(super) fn new(reply: oneshot::Sender<Result<Answer>>) -> Self {
        Self(Rc::new(std::cell::RefCell::new(Some(reply))))
    }
    pub(super) fn send(&self, answer: Result<Answer>) -> std::result::Result<(), ()> {
        self.0
            .borrow_mut()
            .take()
            .map_or(Ok(()), |reply| reply.send(answer).map_err(|_| ()))
    }
}
pub(super) enum Control {
    Abandon(Rc<()>),
    Release {
        owner: Owner,
        capability: Capability,
    },
    Unsubscribe {
        owner: Owner,
        subscription: wire::SubscriptionId,
    },
}

struct Awaiting {
    ticket: Rc<()>,
    control: mpsc::Sender<Control>,
    failure: CancellationToken,
    armed: bool,
}
impl Drop for Awaiting {
    fn drop(&mut self) {
        if self.armed
            && self
                .control
                .try_send(Control::Abandon(self.ticket.clone()))
                .is_err()
        {
            self.failure.cancel();
        }
    }
}

impl Runtime {
    pub(super) fn decode<P: NativePayload>(&self, payload: Payload) -> Result<P> {
        let mut capabilities = Vec::new();
        payload_capabilities(&payload, &mut capabilities);
        let decoded = P::decode(payload, self);
        if decoded.is_err() {
            for capability in capabilities {
                self.mailbox.post_control(Control::Release {
                    owner: self.owner,
                    capability,
                });
            }
        }
        decoded
    }

    pub(super) async fn execute(
        &self,
        action: Action,
        context: Option<&Invocation>,
    ) -> Result<Answer> {
        if let Some(context) = context {
            if context.runtime.owner != self.owner
                || !Rc::ptr_eq(&context.runtime.domain, &self.domain)
            {
                return Err(invalid("invocation belongs to another owner"));
            }
            if context.cancellation.is_cancelled() {
                return Err(PluginError::Cancelled);
            }
        }
        let owner = match &action {
            Action::Publish { source, .. } => source.bound()?.0,
            _ => self.owner,
        };
        let ticket = Rc::new(());
        let mut awaiting = Awaiting {
            ticket: ticket.clone(),
            control: self.mailbox.control.clone(),
            failure: self.mailbox.failure.clone(),
            armed: true,
        };
        let (reply, receive) = oneshot::channel();
        let command = Command {
            owner,
            context: context.cloned(),
            action,
            ticket,
            reply: ReplySink::new(reply),
        };
        if let Err(error) = self.mailbox.commands.try_send(command) {
            let closed = matches!(error, mpsc::error::TrySendError::Closed(_));
            let command = error.into_inner();
            awaiting.armed = false;
            if let Action::Own(cleanup) = command.action {
                cleanup().await?;
            }
            return Err(if closed {
                PluginError::ConnectionLost
            } else {
                PluginError::Limit
            });
        }
        let answer = receive.await.map_err(|_| PluginError::ConnectionLost)?;
        awaiting.armed = false;
        answer
    }

    /// Acquires a declared requirement. Calls still validate the live activation grant.
    ///
    /// # Errors
    /// Rejects a requirement recorded by another facet.
    pub fn service(&self, requirement: &Requirement<Singleton>) -> Result<ServiceView<Singleton>> {
        if requirement.owner.facet() != self.owner.facet()
            || !Rc::ptr_eq(&requirement.domain, &self.domain)
        {
            return Err(invalid("foreign requirement"));
        }
        Ok(ServiceView {
            runtime: self.clone(),
            service: requirement.service.clone(),
            address: Address::Slot(requirement.slot),
        })
    }

    /// Creates an empty-metadata lifecycle invocation for activation work.
    #[must_use]
    pub fn background_invocation(&self) -> Invocation {
        Invocation::new(self.clone(), None, self.lifetime.child_token())
    }

    /// Creates a typed origin-owned callback. Export occurs atomically with a call or reply.
    ///
    /// # Errors
    /// Rejects a closed conversation.
    pub fn callback<A: Arguments, R: NativePayload>(
        &self,
        body: impl Fn(Invocation, A) -> LocalFuture<Result<R>> + 'static,
    ) -> Result<Callback<A, R>> {
        if self.mailbox.commands.is_closed() || self.lifetime.is_cancelled() {
            return Err(PluginError::Retired);
        }
        let body = Rc::new(body);
        let local_body = body.clone();
        Ok(Callback {
            value: CallbackValue::Local(Rc::new(LocalCallback {
                runtime: self.clone(),
                args: A::layout(),
                result: R::layout(),
                body: Rc::new(move |context, payload| {
                    let args = context.runtime().decode::<A>(payload);
                    let body = body.clone();
                    Box::pin(async move { body(context, args?).await?.encode() })
                }),
            })),
            local_body: Some(local_body),
            marker: PhantomData,
        })
    }

    /// Creates a runtime producer only after host acknowledgement.
    ///
    /// # Errors
    /// Returns codec, ownership, capacity, remote, or connection errors.
    pub async fn state<T: Serialize + DeserializeOwned + 'static>(
        &self,
        initial: T,
    ) -> Result<Producer<T>> {
        let producer = Producer::new(initial)?;
        expect(
            self.execute(Action::CreateSource(producer.source.clone()), None)
                .await?,
            |outcome| matches!(outcome, Outcome::StateCreated),
        )?;
        Ok(producer)
    }

    /// Registers an owned cleanup only after host acknowledgement.
    ///
    /// # Errors
    /// Returns ownership, capacity, remote, or connection errors. Rejected cleanup still runs once.
    pub async fn own(
        &self,
        cleanup: impl FnOnce() -> LocalFuture<Result<()>> + 'static,
    ) -> Result<()> {
        expect(
            self.execute(Action::Own(Box::new(cleanup)), None).await?,
            |outcome| matches!(outcome, Outcome::Owned),
        )
    }

    /// Spawns the exact declared keyed implementation and returns its incarnation lease.
    ///
    /// # Errors
    /// Rejects foreign spawners, duplicate keys, invalid shapes, retirement, and peer failures.
    pub async fn spawn(
        &self,
        provision: &Spawner,
        key: &str,
        implementation: Implementation<Keyed>,
    ) -> Result<InstanceLease> {
        super::name(key)?;
        if provision.owner.facet() != self.owner.facet()
            || !Rc::ptr_eq(&provision.domain, &self.domain)
            || !Rc::ptr_eq(
                &provision.service.contract,
                &implementation.service.contract,
            )
        {
            return Err(invalid("foreign keyed provision or implementation"));
        }
        implementation.validate()?;
        let answer = self
            .execute(
                Action::Spawn {
                    spawner: provision.clone(),
                    key: key.into(),
                    implementation,
                },
                None,
            )
            .await?;
        match outcome(answer)? {
            Outcome::Spawned { instance, lease } => Ok(InstanceLease {
                runtime: self.clone(),
                instance,
                lease,
            }),
            _ => Err(super::protocol("wrong spawn answer")),
        }
    }

    /// Awaits host-selected exact local-object resolution, then borrows the actual object.
    ///
    /// # Errors
    /// Rejects foreign descriptors, cross-child or retired routes, type mismatches, and peer failure.
    pub async fn with_value<T: 'static, R>(
        &self,
        view: &ServiceView<Singleton>,
        member: &LocalMember<T>,
        read: impl FnOnce(&T) -> R,
    ) -> Result<R> {
        if self.owner != view.runtime.owner
            || !Rc::ptr_eq(&self.domain, &view.runtime.domain)
            || !view.service.matches(&member.identity)
        {
            return Err(invalid("foreign local view or member"));
        }
        let Address::Slot(slot) = view.address else {
            return Err(invalid("local reads require a singleton view"));
        };
        let Answer::Local(value) = self
            .execute(
                Action::Resolve {
                    slot,
                    member: member.name.clone(),
                },
                None,
            )
            .await?
        else {
            return Err(super::protocol("wrong local resolution answer"));
        };
        let value = value
            .downcast_ref::<T>()
            .ok_or_else(|| invalid("local object type mismatch"))?;
        Ok(read(value))
    }

    pub(super) async fn publish(
        &self,
        source: Source,
        edit: EditBody,
        context: &Invocation,
    ) -> Result<()> {
        let result = outcome(
            self.execute(Action::Publish { source, edit }, Some(context))
                .await?,
        )?;
        match result {
            Outcome::Publication {
                delivery: wire::DeliveryOutcome::Delivered,
                ..
            } => Ok(()),
            Outcome::Publication {
                delivery: wire::DeliveryOutcome::Failed(message),
                ..
            } => Err(PluginError::Delivery(message)),
            Outcome::PublicationRejected { message } => Err(PluginError::Remote(message)),
            _ => Err(super::protocol("wrong publication answer")),
        }
    }
}

pub(super) struct LocalCallback {
    pub(super) runtime: Runtime,
    pub(super) args: wire::Layout,
    pub(super) result: wire::Layout,
    pub(super) body: super::contract::MethodBody,
}

pub(super) struct ImportedCallback {
    runtime: Runtime,
    capability: Capability,
    released: Cell<bool>,
}
impl Drop for ImportedCallback {
    fn drop(&mut self) {
        if !self.released.get() {
            self.runtime.mailbox.post_control(Control::Release {
                owner: self.runtime.owner,
                capability: self.capability.clone(),
            });
        }
    }
}

#[derive(Clone)]
pub(super) enum CallbackValue {
    Local(Rc<LocalCallback>),
    Imported(Rc<ImportedCallback>),
}

/// A typed callback backed by an origin closure or one receiver-specific lease.
type TypedCallback<A, R> = Rc<dyn Fn(Invocation, A) -> LocalFuture<Result<R>>>;

/// A typed callback backed by an origin closure or one receiver-specific lease.
pub struct Callback<A: Arguments, R: NativePayload> {
    pub(super) value: CallbackValue,
    local_body: Option<TypedCallback<A, R>>,
    marker: PhantomData<fn(A) -> R>,
}
impl<A: Arguments, R: NativePayload> fmt::Debug for Callback<A, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Callback").finish_non_exhaustive()
    }
}
impl<A: Arguments, R: NativePayload> Clone for Callback<A, R> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            local_body: self.local_body.clone(),
            marker: PhantomData,
        }
    }
}
impl<A: Arguments, R: NativePayload> Callback<A, R> {
    pub(super) fn import(runtime: Runtime, capability: Capability) -> Self {
        Self {
            value: CallbackValue::Imported(Rc::new(ImportedCallback {
                runtime,
                capability,
                released: Cell::new(false),
            })),
            local_body: None,
            marker: PhantomData,
        }
    }

    /// Calls through this exact lease, preserving typed arguments and results.
    ///
    /// # Errors
    /// Rejects revoked authority, invalid payloads, cancellation, and peer failures.
    pub async fn call(&self, args: A, context: &Invocation) -> Result<R> {
        match &self.value {
            CallbackValue::Local(local) => {
                if local.runtime.owner != context.runtime.owner
                    || !Rc::ptr_eq(&local.runtime.domain, &context.runtime.domain)
                {
                    return Err(invalid("foreign local callback"));
                }
                local
                    .runtime
                    .execute(Action::CheckLive, Some(context))
                    .await?;
                let body = self
                    .local_body
                    .as_ref()
                    .ok_or_else(|| invalid("missing origin callback body"))?;
                body(context.clone(), args).await
            }
            CallbackValue::Imported(imported) => {
                let answer = imported
                    .runtime
                    .execute(
                        Action::Invoke {
                            capability: imported.capability.clone(),
                            args: args.encode()?,
                            args_layout: A::layout(),
                            result: R::layout(),
                        },
                        Some(context),
                    )
                    .await?;
                decode_value(answer, &imported.runtime)
            }
        }
    }

    /// Releases this receiver lease. Clones share the same release.
    ///
    /// # Errors
    /// Returns remote or connection errors; release never rolls back admitted invocations.
    pub async fn release(&self) -> Result<()> {
        match &self.value {
            CallbackValue::Local(_) => Err(invalid(
                "origin callbacks have no imported lease to release",
            )),
            CallbackValue::Imported(imported) => {
                if imported.released.get() {
                    return Ok(());
                }
                expect(
                    imported
                        .runtime
                        .execute(
                            Action::Wire(Operation::Release {
                                capability: imported.capability.clone(),
                            }),
                            None,
                        )
                        .await?,
                    |outcome| matches!(outcome, Outcome::Released),
                )?;
                imported.released.set(true);
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Address {
    Slot(wire::SlotId),
    Instance(wire::InstanceId),
}

/// A typed live service view. Its binding is selected by the host, not cached by name.
pub struct ServiceView<C> {
    pub(super) runtime: Runtime,
    pub(super) service: Service<C>,
    pub(super) address: Address,
}
impl<C> fmt::Debug for ServiceView<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceView")
            .field("service", &self.service.contract.name)
            .finish_non_exhaustive()
    }
}
impl<C> Clone for ServiceView<C> {
    fn clone(&self) -> Self {
        Self {
            runtime: self.runtime.clone(),
            service: self.service.clone(),
            address: self.address,
        }
    }
}
impl<C> ServiceView<C> {
    fn target(&self, member: &str) -> Target {
        match self.address {
            Address::Slot(slot) => Target::Service {
                slot,
                member: member.into(),
            },
            Address::Instance(instance) => Target::Instance {
                instance,
                member: member.into(),
            },
        }
    }

    /// Calls a declared typed method and awaits its exact correlated result.
    ///
    /// # Errors
    /// Rejects foreign members, invalid data, cancellation, retired grants, and peer failure.
    pub async fn call<A: Arguments, R: NativePayload>(
        &self,
        member: &Method<A, R>,
        args: A,
        context: &Invocation,
    ) -> Result<R> {
        if !self.service.matches(&member.identity) {
            return Err(invalid("foreign method descriptor"));
        }
        let answer = self
            .runtime
            .execute(
                Action::Call {
                    target: self.target(&member.name),
                    args: args.encode()?,
                    args_layout: A::layout(),
                    result: R::layout(),
                },
                Some(context),
            )
            .await?;
        decode_value(answer, &self.runtime)
    }

    /// Installs and enqueues hydration before acknowledging the snapshot.
    ///
    /// # Errors
    /// Rejects foreign members, sequence violations, buffer overflow, and peer failure.
    pub async fn subscribe<T: Serialize + DeserializeOwned + 'static>(
        &self,
        member: &StateMember<T>,
    ) -> Result<StateSubscription<T>> {
        if !self.service.matches(&member.identity) {
            return Err(invalid("foreign state descriptor"));
        }
        let (delivery, receive) = mpsc::channel(wire::LIMIT);
        match outcome(
            self.runtime
                .execute(
                    Action::Subscribe {
                        target: self.target(&member.name),
                        delivery,
                    },
                    None,
                )
                .await?,
        )? {
            Outcome::Snapshot { subscription, .. } => Ok(StateSubscription {
                runtime: self.runtime.clone(),
                subscription,
                receive,
                closed: false,
                marker: PhantomData,
            }),
            _ => Err(super::protocol("wrong subscription answer")),
        }
    }
}

/// An exact keyed incarnation lease. A delayed close cannot address its successor by key.
#[derive(Clone)]
pub struct InstanceLease {
    runtime: Runtime,
    instance: wire::InstanceId,
    lease: wire::LeaseId,
}
impl fmt::Debug for InstanceLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InstanceLease").finish_non_exhaustive()
    }
}
impl InstanceLease {
    /// Closes this exact incarnation idempotently.
    ///
    /// # Errors
    /// Returns ownership, remote, or connection failures.
    pub async fn close(&self) -> Result<()> {
        expect(
            self.runtime
                .execute(
                    Action::Wire(Operation::CloseInstance {
                        instance: self.instance,
                        lease: self.lease,
                    }),
                    None,
                )
                .await?,
            |outcome| matches!(outcome, Outcome::InstanceClosed),
        )
    }
}

/// Ordered source delivery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delivery<T> {
    /// Initial installed snapshot.
    Hydrate(T),
    /// A later accepted revision.
    Update(T),
    /// The exact source became unavailable.
    Unavailable,
}
pub(super) enum RawDelivery {
    Hydrate(serde_json::Value),
    Update(serde_json::Value),
    Unavailable,
}

/// A bounded ordered state stream.
pub struct StateSubscription<T> {
    runtime: Runtime,
    subscription: wire::SubscriptionId,
    receive: mpsc::Receiver<Result<RawDelivery>>,
    closed: bool,
    marker: PhantomData<fn() -> T>,
}
impl<T> fmt::Debug for StateSubscription<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateSubscription").finish_non_exhaustive()
    }
}
impl<T: DeserializeOwned> StateSubscription<T> {
    /// Receives hydration before updates, without affecting acknowledgement progress.
    ///
    /// # Errors
    /// Returns data, delivery, sequence, or terminal connection errors.
    pub async fn next(&mut self) -> Result<Option<Delivery<T>>> {
        self.receive
            .recv()
            .await
            .map(|delivery| match delivery? {
                RawDelivery::Hydrate(value) => Ok(Delivery::Hydrate(
                    serde_json::from_value(value).map_err(codec)?,
                )),
                RawDelivery::Update(value) => Ok(Delivery::Update(
                    serde_json::from_value(value).map_err(codec)?,
                )),
                RawDelivery::Unavailable => Ok(Delivery::Unavailable),
            })
            .transpose()
    }

    /// Closes this subscription idempotently.
    ///
    /// # Errors
    /// Returns remote or connection errors.
    pub async fn close(&mut self) -> Result<()> {
        if !self.closed {
            expect(
                self.runtime
                    .execute(
                        Action::Wire(Operation::Unsubscribe {
                            subscription: self.subscription,
                        }),
                        None,
                    )
                    .await?,
                |outcome| matches!(outcome, Outcome::Unsubscribed),
            )?;
            self.closed = true;
        }
        Ok(())
    }
}
impl<T> Drop for StateSubscription<T> {
    fn drop(&mut self) {
        if !self.closed {
            self.runtime.mailbox.post_control(Control::Unsubscribe {
                owner: self.runtime.owner,
                subscription: self.subscription,
            });
        }
    }
}

fn outcome(answer: Answer) -> Result<Outcome> {
    let Answer::Wire(outcome) = answer else {
        return Err(super::protocol("unexpected local-object answer"));
    };
    match outcome {
        Outcome::Error { message } => Err(PluginError::Remote(message)),
        Outcome::Cancelled => Err(PluginError::Cancelled),
        outcome => Ok(outcome),
    }
}
fn expect(answer: Answer, matches: impl FnOnce(&Outcome) -> bool) -> Result<()> {
    if matches(&outcome(answer)?) {
        Ok(())
    } else {
        Err(super::protocol("wrong operation answer"))
    }
}
fn decode_value<R: NativePayload>(answer: Answer, runtime: &Runtime) -> Result<R> {
    let Outcome::Value { payload, .. } = outcome(answer)? else {
        return Err(super::protocol("wrong method answer"));
    };
    runtime.decode::<R>(payload)
}

fn payload_capabilities(payload: &Payload, capabilities: &mut Vec<Capability>) {
    match payload {
        Payload::Callback(capability) => capabilities.push(capability.clone()),
        Payload::Tuple(values) | Payload::List(values) => {
            for value in values {
                payload_capabilities(value, capabilities);
            }
        }
        Payload::Some(value) | Payload::Present(value) => payload_capabilities(value, capabilities),
        Payload::Data(_) | Payload::None | Payload::Absent => {}
    }
}
