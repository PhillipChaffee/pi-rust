//! Replicated state, ported from upstream `src/services/state.ts` and
//! `state-internals.ts`.
//!
//! A [`MutableReplicatedState`] owns a tracked value: producers mutate it
//! through the tracker ([`MutableReplicatedState::mutate`], the Proxy-write
//! restatement) and publish flushed operation batches; a
//! [`ReplicatedStateReplica`] is the cold read-only state consumers hold
//! until a complete snapshot arrives. Upstream registers state internals in
//! a `WeakMap` so the provider can discover them on a member object; the
//! handle type itself carries those roles here, so the registry disappears.

use std::cell::RefCell;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};

use crate::context::{Context, background_context};
use crate::delta::{Op, Tracker, apply_immutable, is_base};
use crate::errors::ChordError;
use crate::facets::preparation::FacetScope;
use crate::handle::{ErrorReporter, no_error_reporter};
use crate::types::{JsonValue, ReplicatedStateDelivery, ReplicatedStateDeliveryKind, Unsubscribe};

/// The context for synthetic service deliveries without a caller.
#[must_use]
pub fn service_delivery_context() -> Context {
    background_context()
}

/// A value-delivery listener, upstream's `(value, context, delivery) => void`.
pub type ValueListener = Rc<dyn Fn(&JsonValue, &Context, &ReplicatedStateDelivery)>;
/// An operation-batch listener; the provider's replication plumbing
/// publishes through it, and a failure propagates out of
/// [`MutableReplicatedState::publish`].
pub type SourceListener = Rc<dyn Fn(&[Op], u64, &Context) -> Result<(), ChordError>>;

/// Listeners keyed by a stable id so an unsubscribe handle removes exactly
/// its own registration, upstream's `Set` plus `() => set.delete(fn)`.
struct ListenerList<T> {
    next_id: u64,
    entries: Vec<(u64, T)>,
}

impl<T> ListenerList<T> {
    const fn new() -> Self {
        Self {
            next_id: 1,
            entries: Vec::new(),
        }
    }

    fn add(&mut self, listener: T) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.entries.push((id, listener));
        id
    }

    fn remove(&mut self, id: u64) {
        self.entries.retain(|(stored, _)| *stored != id);
    }
}

/// Locks one of the state mutexes, panicking with the lock's label when the
/// lock is poisoned.
#[allow(
    clippy::expect_used,
    reason = "a poisoned state lock panics with its label, the port's single-threaded contract; recovering differently would change the observable panic"
)]
fn lock_state<'a, T>(mutex: &'a Mutex<T>, label: &'static str) -> MutexGuard<'a, T> {
    mutex.lock().expect(label)
}

struct MutableStateInner {
    tracker: Tracker,
    published: JsonValue,
    sequence: u64,
    listeners: ListenerList<ValueListener>,
    source_listeners: ListenerList<SourceListener>,
}

/// Initialized mutable state a producer exposes through a service implementation.
///
/// Reads see the last published value, writes go through the tracked
/// surface, and [`publish`](Self::publish) emits the flushed operation
/// batch to every consumer.
#[derive(Clone)]
pub struct MutableReplicatedState(Rc<Mutex<MutableStateInner>>);

impl std::fmt::Debug for MutableReplicatedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = lock_state(&self.0, "state lock");
        f.debug_struct("MutableReplicatedState")
            .field("sequence", &inner.sequence)
            .field("published", &inner.published)
            .finish()
    }
}

impl MutableReplicatedState {
    /// Tracks `initial`; the first publication is a base batch.
    ///
    /// # Panics
    /// Only if the tracker's own base flush fails to apply, which its
    /// emitted vocabulary cannot make happen; a panic here is a port bug,
    /// not a runtime condition.
    #[must_use]
    pub fn new(initial: JsonValue) -> Self {
        let mut tracker = Tracker::new(initial);
        #[allow(
            clippy::expect_used,
            reason = "the tracker's own base flush applies to an empty value by construction; a failure is a port bug"
        )]
        let published = apply_immutable(None, &tracker.flush())
            .expect("the tracker's base flush applies to an empty value");
        Self(Rc::new(Mutex::new(MutableStateInner {
            tracker,
            published,
            sequence: 0,
            listeners: ListenerList::new(),
            source_listeners: ListenerList::new(),
        })))
    }

    /// The last published value. Later publications do not mutate a value a
    /// listener previously received, because each publication owns a fresh
    /// tree.
    ///
    /// # Panics
    /// Never in the single-threaded runtime chord runs on: the state lock
    /// is uncontended.
    #[must_use]
    pub fn value(&self) -> JsonValue {
        lock_state(&self.0, "state lock").published.clone()
    }

    /// The publication sequence, `0` before the first publication.
    #[must_use]
    pub fn sequence(&self) -> u64 {
        lock_state(&self.0, "state lock").sequence
    }

    /// Accesses the tracked surface, the `state.` proxy writes upstream
    /// producers make: every mutation records an intent, and the next
    /// [`publish`](Self::publish) flushes it.
    pub fn mutate<R>(&self, mutate: impl FnOnce(&mut Tracker) -> R) -> R {
        let mut inner = lock_state(&self.0, "state lock");
        mutate(&mut inner.tracker)
    }

    /// Emits the operation batch the mutations since the last publication
    /// produce, and delivers the new value. A flush with no operations is a
    /// no-op, upstream's `ops.length === 0` early return. The source
    /// listeners (the provider's replication plumbing) hear the batch
    /// before the value listeners, upstream's delivery order, and both run
    /// with the state lock released so listener bodies may read state.
    ///
    /// # Errors
    /// [`ChordError`] when a source listener rejects the flushed batch,
    /// propagated before any value listener runs.
    ///
    /// # Panics
    /// Only if the tracker's own flush fails to apply, which its emitted
    /// vocabulary cannot make happen; a panic here is a port bug, not a
    /// runtime condition.
    pub fn publish(&self, context: &Context) -> Result<(), ChordError> {
        let (ops, sequence, published, sources, listeners) = {
            let mut inner = lock_state(&self.0, "state lock");
            let ops = inner.tracker.flush();
            if ops.is_empty() {
                return Ok(());
            }
            inner.sequence += 1;
            #[allow(
                clippy::expect_used,
                reason = "tracker-emitted ops apply to their own baseline by construction; a failure is a port bug"
            )]
            let published = apply_immutable(Some(inner.published.clone()), &ops)
                .expect("tracker-emitted ops apply to their own baseline");
            inner.published = published.clone();
            (
                ops,
                inner.sequence,
                published,
                inner
                    .source_listeners
                    .entries
                    .iter()
                    .map(|(_, l)| l.clone())
                    .collect::<Vec<SourceListener>>(),
                inner
                    .listeners
                    .entries
                    .iter()
                    .map(|(_, l)| l.clone())
                    .collect::<Vec<ValueListener>>(),
            )
        };
        for source in &sources {
            source(&ops, sequence, context)?;
        }
        let delivery = ReplicatedStateDelivery {
            kind: ReplicatedStateDeliveryKind::Update,
            sequence,
        };
        for listener in &listeners {
            listener(&published, context, &delivery);
        }
        Ok(())
    }

    /// Subscribes to value deliveries. Pending mutations flush first —
    /// upstream publishes before registering — and the listener then
    /// receives one hydrate delivery with the current value.
    ///
    /// # Errors
    /// [`ChordError`] when the flush-before-hydrate publication fails.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "the listener is registered and then invoked for the hydrate delivery; the by-value signature is the ported public surface"
    )]
    pub fn subscribe(&self, listener: ValueListener) -> Result<Unsubscribe, ChordError> {
        let context = service_delivery_context();
        self.publish(&context)?;
        let mut inner = lock_state(&self.0, "state lock");
        let id = inner.listeners.add(listener.clone());
        let delivery = ReplicatedStateDelivery {
            kind: ReplicatedStateDeliveryKind::Hydrate,
            sequence: inner.sequence,
        };
        listener(&inner.published, &context, &delivery);
        drop(inner);
        let state = self.clone();
        Ok(Box::new(move || {
            lock_state(&state.0, "state lock").listeners.remove(id);
        }))
    }

    /// Registers an operation-batch listener; the provider's replication
    /// plumbing publishes through it.
    #[must_use]
    pub(crate) fn source_subscribe(&self, listener: SourceListener) -> Unsubscribe {
        let id = lock_state(&self.0, "state lock")
            .source_listeners
            .add(listener);
        let state = self.clone();
        Box::new(move || {
            lock_state(&state.0, "state lock")
                .source_listeners
                .remove(id);
        })
    }
}

struct ReplicaInner {
    value: Option<JsonValue>,
    sequence: Option<u64>,
    listeners: ListenerList<ValueListener>,
    report_error: ErrorReporter,
}

/// A cold read-only state used by service consumers until a complete snapshot arrives, upstream's `ReplicatedStateReplica`.
///
/// Sequence fencing is strict: an update that skips a sequence clears the
/// replica before the error propagates. Listener failures are reported to
/// the constructor's reporter, the try/catch shape upstream wraps every
/// delivery in.
#[derive(Clone)]
pub struct ReplicatedStateReplica(Rc<Mutex<ReplicaInner>>);

impl std::fmt::Debug for ReplicatedStateReplica {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = lock_state(&self.0, "replica lock");
        f.debug_struct("ReplicatedStateReplica")
            .field("sequence", &inner.sequence)
            .field("value", &inner.value)
            .finish()
    }
}

impl ReplicatedStateReplica {
    /// A replica that reports listener failures to `report_error`.
    #[must_use]
    pub fn new(report_error: ErrorReporter) -> Self {
        Self(Rc::new(Mutex::new(ReplicaInner {
            value: None,
            sequence: None,
            listeners: ListenerList::new(),
            report_error,
        })))
    }

    /// The current value, or [`None`] until hydration; a cleared replica
    /// reports [`None`] again.
    #[must_use]
    pub fn value(&self) -> Option<JsonValue> {
        lock_state(&self.0, "replica lock").value.clone()
    }

    /// Subscribes; an already-hydrated replica delivers one hydrate
    /// immediately.
    #[must_use]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "the listener is registered and then invoked for a possible hydrate delivery; the by-value signature is the ported public surface"
    )]
    pub fn subscribe(&self, listener: ValueListener) -> Unsubscribe {
        let mut inner = lock_state(&self.0, "replica lock");
        let id = inner.listeners.add(listener.clone());
        if let Some(value) = inner.value.clone()
            && let Some(sequence) = inner.sequence
        {
            let delivery = ReplicatedStateDelivery {
                kind: ReplicatedStateDeliveryKind::Hydrate,
                sequence,
            };
            listener(&value, &service_delivery_context(), &delivery);
        }
        drop(inner);
        let replica = self.clone();
        Box::new(move || {
            lock_state(&replica.0, "replica lock").listeners.remove(id);
        })
    }

    /// Installs the complete initial value from a base batch.
    ///
    /// # Errors
    /// [`ChordError`] when the batch is not a base operation batch.
    pub fn hydrate(&self, sequence: u64, ops: &[Op], context: &Context) -> Result<(), ChordError> {
        if !is_base(ops) {
            return Err(ChordError::Message(
                "Replicated state snapshot is not a base operation batch".to_string(),
            ));
        }
        let value = apply_immutable(None, ops)?;
        let mut inner = lock_state(&self.0, "replica lock");
        inner.sequence = Some(sequence);
        inner.value = Some(value);
        let delivery = ReplicatedStateDelivery {
            kind: ReplicatedStateDeliveryKind::Hydrate,
            sequence,
        };
        deliver_all(&inner, context, &delivery);
        drop(inner);
        Ok(())
    }

    /// Applies one incremental revision.
    ///
    /// # Errors
    /// [`ChordError`] when an update arrives before hydration, or when the
    /// sequence is not exactly one past the applied one — the gap clears the
    /// replica before the error surfaces.
    pub fn update(&self, sequence: u64, ops: &[Op], context: &Context) -> Result<(), ChordError> {
        let mut inner = lock_state(&self.0, "replica lock");
        let ReplicaInner {
            value,
            sequence: applied_sequence,
            ..
        } = &mut *inner;
        apply_revision(value, applied_sequence, sequence, ops)?;
        let delivery = ReplicatedStateDelivery {
            kind: ReplicatedStateDeliveryKind::Update,
            sequence,
        };
        deliver_all(&inner, context, &delivery);
        drop(inner);
        Ok(())
    }

    /// Drops the retained value and sequence, the cold state a consumer
    /// restarts from.
    pub fn clear(&self) {
        let mut inner = lock_state(&self.0, "replica lock");
        inner.value = None;
        inner.sequence = None;
    }
}

/// A complete producer snapshot. Subscription bases keep the producer sequence.
#[derive(Clone, Debug)]
pub struct StateSnapshot {
    /// Producer-owned revision, including a nonzero initial revision.
    pub sequence: u64,
    /// Complete base operation batch.
    pub ops: Vec<Op>,
}

/// One original producer publication, forwarded without renumbering or rewriting.
#[derive(Clone, Debug)]
pub struct StatePublication {
    /// Producer-owned next revision.
    pub sequence: u64,
    /// Original incremental batch.
    pub ops: Vec<Op>,
}

/// Outcome of committing one [`StatePublication`] to an [`IncomingState`].
///
/// Separates pre-commit rejection (no revision consumed) from an accepted
/// producer revision whose downstream delivery succeeded or failed.
#[must_use]
#[derive(Debug, Clone)]
pub enum PublicationCommit {
    /// The source rejected the batch before advancing its revision.
    Rejected(ChordError),
    /// The source committed `sequence`. `delivery` reports whether provider
    /// and value fan-out completed without error.
    Accepted {
        /// Producer revision committed on this source.
        sequence: u64,
        /// Outcome of delivering the accepted batch to registered listeners.
        delivery: Result<(), ChordError>,
    },
}

impl PublicationCommit {
    /// Projects this commit outcome to the [`Result`] that
    /// [`IncomingState::accept`] returns.
    ///
    /// # Errors
    /// Returns the pre-commit rejection error or the downstream delivery error.
    pub fn into_result(self) -> Result<(), ChordError> {
        match self {
            Self::Rejected(error) => Err(error),
            Self::Accepted { delivery, .. } => delivery,
        }
    }
}

struct IncomingInner {
    scope: FacetScope,
    owner: Option<Rc<()>>,
    retired: bool,
    delivering: bool,
    value: Option<JsonValue>,
    sequence: Option<u64>,
    snapshot_ops: Vec<Op>,
    listeners: ListenerList<ValueListener>,
    sources: ListenerList<SourceListener>,
    reporter: ErrorReporter,
}

/// A sealed provider source: either a local writer or incoming read-only state.
#[derive(Clone)]
pub struct PublishedState(PublicationSource);

#[derive(Clone)]
enum PublicationSource {
    Local(MutableReplicatedState),
    Incoming(Rc<RefCell<IncomingInner>>),
}

impl std::fmt::Debug for PublishedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PublishedState")
            .field("value", &self.value())
            .finish()
    }
}

impl From<MutableReplicatedState> for PublishedState {
    fn from(state: MutableReplicatedState) -> Self {
        Self(PublicationSource::Local(state))
    }
}

/// The bridge's sole ingress capability. Consumers receive only `source()`.
pub struct IncomingState(Rc<RefCell<IncomingInner>>);

impl std::fmt::Debug for IncomingState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IncomingState")
            .field("source", &self.source())
            .finish()
    }
}

impl IncomingState {
    pub(crate) fn new(
        scope: FacetScope,
        initial: StateSnapshot,
        reporter: ErrorReporter,
    ) -> Result<Self, ChordError> {
        if !is_base(&initial.ops) {
            return Err(ChordError::Message(
                "Incoming state snapshot is not a base operation batch".into(),
            ));
        }
        let value = apply_immutable(None, &initial.ops)?;
        Ok(Self(Rc::new(RefCell::new(IncomingInner {
            scope,
            owner: None,
            retired: false,
            delivering: false,
            value: Some(value),
            sequence: Some(initial.sequence),
            snapshot_ops: initial.ops,
            listeners: ListenerList::new(),
            sources: ListenerList::new(),
            reporter,
        }))))
    }

    /// Retains this exact producer source, never a replacement's member slot.
    #[must_use]
    pub fn source(&self) -> PublishedState {
        PublishedState(PublicationSource::Incoming(self.0.clone()))
    }

    /// Retires this ingress so later publications and new snapshots reject,
    /// while preserving retained read-only [`PublishedState::value`] reads.
    pub fn close(&self) {
        self.0.borrow_mut().retired = true;
    }

    /// Applies the next batch and reports commit acceptance separately from
    /// downstream listener delivery.
    ///
    /// Once the producer revision commits, this method returns
    /// [`PublicationCommit::Accepted`] even if a source listener fails or
    /// retirement halts remaining fan-out. While the source stays live, the
    /// next sequential revision remains eligible.
    pub fn accept_with_status(
        &self,
        batch: &StatePublication,
        context: &Context,
    ) -> PublicationCommit {
        struct DeliveryGuard<'a>(&'a RefCell<IncomingInner>);

        impl Drop for DeliveryGuard<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().delivering = false;
            }
        }

        let source = &self.0;
        let committed = {
            let mut inner = source.borrow_mut();
            if let Err(error) = inner.scope.assert_live() {
                return PublicationCommit::Rejected(error);
            }
            if inner.retired || inner.delivering {
                return PublicationCommit::Rejected(ChordError::Message(
                    "Incoming state is retired or delivering a publication".into(),
                ));
            }
            let IncomingInner {
                value, sequence, ..
            } = &mut *inner;
            let value = match apply_revision(value, sequence, batch.sequence, &batch.ops) {
                Ok(value) => value,
                Err(error) => return PublicationCommit::Rejected(error),
            };
            inner.snapshot_ops = vec![Op::Replace(value.clone())];
            inner.delivering = true;
            (
                value,
                inner
                    .sources
                    .entries
                    .iter()
                    .map(|(_, listener)| listener.clone())
                    .collect::<Vec<_>>(),
                inner
                    .listeners
                    .entries
                    .iter()
                    .map(|(_, listener)| listener.clone())
                    .collect::<Vec<_>>(),
                inner.reporter.clone(),
            )
        };
        let _guard = DeliveryGuard(source);
        let (value, sources, listeners, reporter) = committed;
        let delivery = (|| {
            for listener in sources {
                if source.borrow().retired || source.borrow().scope.assert_live().is_err() {
                    break;
                }
                listener(&batch.ops, batch.sequence, context)?;
            }
            let delivery = ReplicatedStateDelivery {
                kind: ReplicatedStateDeliveryKind::Update,
                sequence: batch.sequence,
            };
            for listener in listeners {
                if source.borrow().retired || source.borrow().scope.assert_live().is_err() {
                    break;
                }
                if let Err(panic) = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    listener(&value, context, &delivery);
                })) {
                    reporter(&ChordError::Message(panic_message(&*panic)));
                }
            }
            Ok(())
        })();
        PublicationCommit::Accepted {
            sequence: batch.sequence,
            delivery,
        }
    }

    /// Applies the next batch before forwarding it to provider and value listeners.
    /// Delivery failures do not undo an accepted producer revision.
    ///
    /// # Errors
    /// Rejects retirement, gaps, malformed operations, reentrant publication,
    /// or downstream source-listener delivery failure.
    pub fn accept(&self, batch: &StatePublication, context: &Context) -> Result<(), ChordError> {
        self.accept_with_status(batch, context).into_result()
    }
}

impl PublishedState {
    /// Last accepted value; retirement preserves retained source reads.
    #[must_use]
    pub fn value(&self) -> Option<JsonValue> {
        match &self.0 {
            PublicationSource::Local(state) => Some(state.value()),
            PublicationSource::Incoming(state) => state.borrow().value.clone(),
        }
    }

    /// Subscribes without granting producer mutation authority.
    ///
    /// # Errors
    /// Propagates a local pending-publication failure or an unavailable source.
    pub fn subscribe(&self, listener: ValueListener) -> Result<Unsubscribe, ChordError> {
        match &self.0 {
            PublicationSource::Local(state) => state.subscribe(listener),
            PublicationSource::Incoming(state) => {
                let snapshot = self.snapshot()?;
                let value = self
                    .value()
                    .ok_or_else(|| ChordError::Message("Incoming state is unavailable".into()))?;
                let id = state.borrow_mut().listeners.add(listener.clone());
                listener(
                    &value,
                    &service_delivery_context(),
                    &ReplicatedStateDelivery {
                        kind: ReplicatedStateDeliveryKind::Hydrate,
                        sequence: snapshot.sequence,
                    },
                );
                let state = state.clone();
                Ok(Box::new(move || state.borrow_mut().listeners.remove(id)))
            }
        }
    }

    pub(crate) fn snapshot(&self) -> Result<StateSnapshot, ChordError> {
        match &self.0 {
            PublicationSource::Local(state) => Ok(StateSnapshot {
                sequence: state.sequence(),
                ops: vec![Op::Replace(state.value())],
            }),
            PublicationSource::Incoming(state) => {
                let inner = state.borrow();
                inner.scope.assert_live()?;
                if inner.retired {
                    return Err(ChordError::Message("Incoming state is retired".into()));
                }
                let (Some(sequence), Some(_)) = (inner.sequence, inner.value.as_ref()) else {
                    return Err(ChordError::Message("Incoming state is unavailable".into()));
                };
                Ok(StateSnapshot {
                    sequence,
                    ops: inner.snapshot_ops.clone(),
                })
            }
        }
    }

    pub(crate) fn publish(&self, context: &Context) -> Result<(), ChordError> {
        match &self.0 {
            PublicationSource::Local(state) => state.publish(context),
            PublicationSource::Incoming(_) => Ok(()),
        }
    }

    pub(crate) fn source_subscribe(&self, listener: SourceListener) -> Unsubscribe {
        match &self.0 {
            PublicationSource::Local(state) => state.source_subscribe(listener),
            PublicationSource::Incoming(state) => {
                let id = state.borrow_mut().sources.add(listener);
                let state = state.clone();
                Box::new(move || state.borrow_mut().sources.remove(id))
            }
        }
    }

    pub(crate) fn check_scope(&self, scope: &FacetScope) -> Result<(), ChordError> {
        if let PublicationSource::Incoming(state) = &self.0 {
            let inner = state.borrow();
            inner.scope.assert_live()?;
            if inner.retired || !inner.scope.same(scope) {
                return Err(ChordError::Message(
                    "Incoming state belongs to a different or retired facet scope".into(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn claim(&self, scope: &FacetScope, owner: &Rc<()>) -> Result<(), ChordError> {
        self.check_owner(scope, owner)?;
        if let PublicationSource::Incoming(state) = &self.0 {
            let mut inner = state.borrow_mut();
            inner.owner = Some(owner.clone());
        }
        Ok(())
    }

    pub(crate) fn check_owner(&self, scope: &FacetScope, owner: &Rc<()>) -> Result<(), ChordError> {
        self.check_scope(scope)?;
        if let PublicationSource::Incoming(state) = &self.0
            && state
                .borrow()
                .owner
                .as_ref()
                .is_some_and(|existing| !Rc::ptr_eq(existing, owner))
        {
            return Err(ChordError::Message(
                "Incoming state already belongs to an independently retiring owner".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn retire(&self) {
        if let PublicationSource::Incoming(state) = &self.0 {
            state.borrow_mut().retired = true;
        }
    }
}

fn apply_revision(
    value: &mut Option<JsonValue>,
    sequence: &mut Option<u64>,
    next: u64,
    ops: &[Op],
) -> Result<JsonValue, ChordError> {
    let (Some(applied_sequence), Some(applied_value)) = (*sequence, value.clone()) else {
        return Err(ChordError::Message(
            "Replicated state received an update before hydration".into(),
        ));
    };
    if applied_sequence.checked_add(1) != Some(next) {
        *value = None;
        *sequence = None;
        return Err(ChordError::Message(
            "Replicated state update sequence has a gap".into(),
        ));
    }
    let applied = apply_immutable(Some(applied_value), ops)?;
    *value = Some(applied.clone());
    *sequence = Some(next);
    Ok(applied)
}

fn deliver_all(inner: &ReplicaInner, context: &Context, delivery: &ReplicatedStateDelivery) {
    let Some(value) = inner.value.clone() else {
        return;
    };
    let listeners: Vec<ValueListener> = inner
        .listeners
        .entries
        .iter()
        .map(|(_, l)| l.clone())
        .collect();
    for listener in listeners {
        let result =
            std::panic::catch_unwind(AssertUnwindSafe(|| listener(&value, context, delivery)));
        if let Err(panic) = result {
            (inner.report_error)(&ChordError::Message(panic_message(&*panic)));
        }
    }
}

/// The text a panic payload carries, upstream's `String(error)` fallback.
#[must_use]
pub fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(text) = panic.downcast_ref::<String>() {
        return text.clone();
    }
    if let Some(text) = panic.downcast_ref::<&str>() {
        return (*text).to_string();
    }
    String::new()
}

/// A reporter that drops everything, the default the consumer plumbing
/// passes when the binding owns none.
#[must_use]
pub fn default_reporter() -> ErrorReporter {
    no_error_reporter()
}

#[cfg(test)]
mod tests;
