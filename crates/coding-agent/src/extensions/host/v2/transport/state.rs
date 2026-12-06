use super::{
    AbortHandle, Access, Arc, AtomicBool, BTreeMap, Budget, CallId, CallbackAddress,
    CallbackOutcome, Charged, DeclarationKind, Direction, Dispatch, DispatchTicket, Driver, Frame,
    Generation, Intent, InvocationId, ManagerTransfer, Ordering, RegistrationId, Reply, RequestKey,
    TransportError, TransportPolicy, Validator, Value, mpsc, oneshot,
};

pub(super) struct PendingCall {
    pub(super) capability: Option<super::ScopeCapability>,
    pub(super) chain: CallId,
    pub(super) terminal: Reply<(Value, CallbackOutcome)>,
    pub(super) updates: mpsc::Sender<Charged<Value>>,
    pub(super) cancelled: Arc<AtomicBool>,
}

#[derive(Clone, Copy)]
pub(super) enum RequestKind {
    Lifecycle,
    Message,
    Service,
}

pub(super) struct PendingRequest {
    pub(super) access: Access,
    pub(super) kind: RequestKind,
    pub(super) setup: Option<RegistrationId>,
    #[cfg(test)]
    pub(super) continuation: Option<RegistrationId>,
    pub(super) generation: Option<Generation>,
    pub(super) abort: AbortHandle,
}

pub(super) enum CallbackReply {
    Setup(Reply<(ManagerTransfer, CallbackOutcome)>),
    #[cfg(test)]
    Continuation(Reply<CallbackOutcome>),
}

pub(super) struct PendingCallback {
    pub(super) address: CallbackAddress,
    pub(super) reply: CallbackReply,
}

pub(super) struct State {
    pub(super) validator: Validator,
    pub(super) calls: BTreeMap<CallId, PendingCall>,
    pub(super) requests: BTreeMap<RequestKey, PendingRequest>,
    pub(super) callbacks: BTreeMap<InvocationId, PendingCallback>,
    pub(super) metadata_charges: BTreeMap<CallId, Vec<super::OwnedSemaphorePermit>>,
    pub(super) declarations: Vec<Charged<(DeclarationKind, Value)>>,
    pub(super) generation: Generation,
    pub(super) calls_issued: u64,
    pub(super) invocations_issued: u64,
    pub(super) budget: Budget,
    pub(super) policy: TransportPolicy,
}

impl State {
    pub(super) fn new(policy: TransportPolicy, budget: Budget) -> Result<Self, TransportError> {
        let generation = Generation::new(1)?;
        Ok(Self {
            validator: Validator::new(generation),
            generation,
            policy,
            budget,
            calls: BTreeMap::new(),
            requests: BTreeMap::new(),
            callbacks: BTreeMap::new(),
            metadata_charges: BTreeMap::new(),
            declarations: Vec::new(),
            calls_issued: 0,
            invocations_issued: 0,
        })
    }

    pub(super) fn quota(&self) -> Result<(), TransportError> {
        let retained = self.validator.retained_metadata();
        if retained
            .scopes
            .saturating_add(retained.requests)
            .saturating_add(retained.callbacks)
            > self.policy.metadata
        {
            Err(TransportError::Capacity)
        } else {
            Ok(())
        }
    }

    pub(super) fn live_request_chain(
        &self,
        owner: RequestKey,
    ) -> Result<&PendingRequest, TransportError> {
        let request = self.requests.get(&owner).ok_or(TransportError::Cancelled)?;
        let call = self
            .calls
            .get(&request.access.call)
            .ok_or(TransportError::Cancelled)?;
        if call.cancelled.load(Ordering::SeqCst) {
            return Err(TransportError::Cancelled);
        }
        if self
            .calls
            .values()
            .any(|other| other.chain == call.chain && other.cancelled.load(Ordering::SeqCst))
        {
            return Err(TransportError::Cancelled);
        }
        Ok(request)
    }

    pub(super) fn interrupt(&mut self, cause: &TransportError) -> bool {
        for (_, request) in std::mem::take(&mut self.requests) {
            request.abort.abort();
        }
        for (_, callback) in std::mem::take(&mut self.callbacks) {
            match callback.reply {
                CallbackReply::Setup(reply) => {
                    let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                }
                #[cfg(test)]
                CallbackReply::Continuation(reply) => {
                    let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                }
            }
        }
        let mut delivered_to_dispatch = false;
        for (_, call) in std::mem::take(&mut self.calls) {
            if call.terminal.send(Err(cause.clone())).is_ok() {
                delivered_to_dispatch = true;
            }
        }
        self.declarations.clear();
        delivered_to_dispatch
    }
}

impl Driver<'_> {
    pub(super) fn send(&mut self, frame: Frame) -> Result<(), TransportError> {
        let bytes = self.writer.prepare(&frame, self.state.policy.frame_bytes)?;
        self.state
            .validator
            .accept(Direction::HostToChild, &frame)?;
        self.state.quota()?;
        if matches!(frame, Frame::Shutdown) {
            self.shutdown_queued = true;
        }
        drop(frame);
        self.writer.enqueue(bytes);
        Ok(())
    }

    fn admit_dispatch(
        &mut self,
        operation: Dispatch,
        chain: CallId,
        capability: Option<super::ScopeCapability>,
    ) -> Result<DispatchTicket, TransportError> {
        let call = CallId::new(self.state.calls_issued + 1)?;
        let (terminal, terminal_rx) = oneshot::channel();
        let (updates, updates_rx) = mpsc::channel(self.state.policy.updates);
        let cancelled = Arc::new(AtomicBool::new(false));
        let frame = Frame::Dispatch {
            call,
            generation: self.state.generation,
            operation,
        };
        let bytes = self.writer.prepare(&frame, self.state.policy.frame_bytes)?;
        self.state
            .validator
            .accept(Direction::HostToChild, &frame)?;
        self.state.quota()?;
        self.state.calls_issued = call.get();
        self.state.calls.insert(
            call,
            PendingCall {
                capability,
                chain,
                terminal,
                updates,
                cancelled: cancelled.clone(),
            },
        );
        self.writer.enqueue(bytes);
        Ok(DispatchTicket {
            terminal: terminal_rx,
            terminal_state: self.terminal.clone(),
            updates: updates_rx,
            cancelled,
            wake: self.control.wake.clone(),
            settled: false,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one exhaustive intent table keeps host allocation and publication in the same owner"
    )]
    pub(super) fn intent(&mut self, intent: Intent) -> Result<(), TransportError> {
        match intent {
            Intent::Declarations { reply } => {
                let values: Vec<_> = self
                    .state
                    .declarations
                    .iter()
                    .map(|entry| &entry.value)
                    .collect();
                let charge = match self.state.budget.value(&values) {
                    Ok(charge) => charge,
                    Err(error) => {
                        self.record_terminal_failure(&error);
                        let _ = reply.send(Err(error.clone()));
                        return Err(error);
                    }
                };
                let values = values.into_iter().cloned().collect();
                let _ = reply.send(Ok(Charged {
                    value: values,
                    charge,
                }));
            }
            Intent::Dispatch {
                operation,
                target,
                capability,
                reply,
            } => {
                let mode = self.control.admission.load(Ordering::SeqCst);
                let chain = if let Some(owner) = target {
                    match self.state.live_request_chain(owner) {
                        Ok(request) if matches!(operation, Dispatch::Event { .. }) => {
                            self.state.calls[&request.access.call].chain
                        }
                        _ => {
                            let _ = reply.send(Err(TransportError::Cancelled));
                            return Ok(());
                        }
                    }
                } else {
                    if mode != 0 {
                        let _ = reply.send(Err(if mode == 1 {
                            TransportError::Retiring
                        } else {
                            self.terminal.or_closed()
                        }));
                        return Ok(());
                    }
                    match CallId::new(self.state.calls_issued + 1) {
                        Ok(id) => id,
                        Err(error) => {
                            let error = TransportError::from(error);
                            self.record_terminal_failure(&error);
                            if reply.send(Err(error.clone())).is_ok() {
                                self.terminal.mark_dispatch_notified();
                            }
                            return Err(error);
                        }
                    }
                };
                if mode == 2 {
                    let _ = reply.send(Err(self.terminal.or_closed()));
                    return Ok(());
                }
                let retained = self.state.validator.retained_metadata();
                if self.state.calls.len() >= self.state.policy.roots
                    || retained
                        .scopes
                        .saturating_add(retained.requests)
                        .saturating_add(retained.callbacks)
                        >= self.state.policy.metadata
                {
                    let _ = reply.send(Err(TransportError::Capacity));
                    return Ok(());
                }
                match self.admit_dispatch(operation, chain, capability) {
                    Ok(ticket) => {
                        let _ = reply.send(Ok(ticket));
                    }
                    Err(error) => {
                        self.record_terminal_failure(&error);
                        if reply.send(Err(error.clone())).is_ok() {
                            self.terminal.mark_dispatch_notified();
                        }
                        return Err(error);
                    }
                }
            }
            Intent::Applied { owner, reply } => {
                let pending = match self.state.live_request_chain(owner) {
                    Ok(pending) if matches!(pending.kind, RequestKind::Lifecycle) => pending,
                    _ => {
                        let _ = reply.send(Err(TransportError::Cancelled));
                        return Ok(());
                    }
                };
                if let Some(generation) = pending.generation {
                    let _ = reply.send(Ok(generation));
                    return Ok(());
                }
                let previous = self.state.generation;
                let current = match Generation::new(previous.get() + 1)
                    .map_err(TransportError::from)
                    .and_then(|current| {
                        self.send(Frame::GenerationAdvanced { previous, current })?;
                        Ok(current)
                    }) {
                    Ok(current) => current,
                    Err(error) => {
                        self.record_terminal_failure(&error);
                        let _ = reply.send(Err(error.clone()));
                        return Err(error);
                    }
                };
                self.state.generation = current;
                self.state
                    .requests
                    .get_mut(&owner)
                    .ok_or(TransportError::Cancelled)?
                    .generation = Some(current);
                let _ = reply.send(Ok(current));
            }
            Intent::Setup {
                owner,
                generation,
                manager,
                reply,
            } => {
                let pending = match self.state.live_request_chain(owner) {
                    Ok(pending)
                        if pending.generation == Some(generation)
                            && generation == self.state.generation =>
                    {
                        pending
                    }
                    _ => {
                        let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                        return Ok(());
                    }
                };
                let Some(registration) = pending.setup else {
                    match self.state.budget.charged((manager, CallbackOutcome::Ok)) {
                        Ok(completion) => {
                            let _ = reply.send(Ok(completion));
                            return Ok(());
                        }
                        Err(error) => {
                            self.record_terminal_failure(&error);
                            let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                            return Err(error);
                        }
                    }
                };
                let invocation = match InvocationId::new(self.state.invocations_issued + 1) {
                    Ok(id) => id,
                    Err(error) => {
                        let error = TransportError::from(error);
                        self.record_terminal_failure(&error);
                        let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                        return Err(error);
                    }
                };
                let address = CallbackAddress {
                    owner,
                    registration,
                    invocation,
                    generation,
                };
                if let Err(error) = self.send(Frame::SetupInvoke { address, manager }) {
                    self.record_terminal_failure(&error);
                    let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                    return Err(error);
                }
                self.state.invocations_issued = invocation.get();
                self.state.callbacks.insert(
                    invocation,
                    PendingCallback {
                        address,
                        reply: CallbackReply::Setup(reply),
                    },
                );
            }
            #[cfg(test)]
            Intent::Continuation {
                owner,
                generation,
                context,
                reply,
            } => {
                let pending = match self.state.live_request_chain(owner) {
                    Ok(pending)
                        if pending.generation == Some(generation)
                            && generation == self.state.generation =>
                    {
                        pending
                    }
                    _ => {
                        let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                        return Ok(());
                    }
                };
                let Some(registration) = pending.continuation else {
                    match self.state.budget.charged(CallbackOutcome::Ok) {
                        Ok(completion) => {
                            let _ = reply.send(Ok(completion));
                            return Ok(());
                        }
                        Err(error) => {
                            self.record_terminal_failure(&error);
                            let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                            return Err(error);
                        }
                    }
                };
                let invocation = match InvocationId::new(self.state.invocations_issued + 1) {
                    Ok(id) => id,
                    Err(error) => {
                        let error = TransportError::from(error);
                        self.record_terminal_failure(&error);
                        let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                        return Err(error);
                    }
                };
                let address = CallbackAddress {
                    owner,
                    registration,
                    invocation,
                    generation,
                };
                if let Err(error) = self.send(Frame::WithSessionInvoke { address, context }) {
                    self.record_terminal_failure(&error);
                    let _ = reply.send(Err(TransportError::OwnershipInterrupted));
                    return Err(error);
                }
                self.state.invocations_issued = invocation.get();
                self.state.callbacks.insert(
                    invocation,
                    PendingCallback {
                        address,
                        reply: CallbackReply::Continuation(reply),
                    },
                );
            }
        }
        Ok(())
    }
}
