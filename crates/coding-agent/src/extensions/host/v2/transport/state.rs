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

    pub(super) fn interrupt(&mut self) {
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
        for (_, call) in std::mem::take(&mut self.calls) {
            let _ = call.terminal.send(Err(TransportError::Closed));
        }
        self.declarations.clear();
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
                let charge = self.state.budget.value(&values)?;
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
                            TransportError::Closed
                        }));
                        return Ok(());
                    }
                    CallId::new(self.state.calls_issued + 1)?
                };
                if mode == 2 {
                    let _ = reply.send(Err(TransportError::Closed));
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
                let ticket = DispatchTicket {
                    terminal: terminal_rx,
                    updates: updates_rx,
                    cancelled,
                    wake: self.control.wake.clone(),
                    settled: false,
                };
                let _ = reply.send(Ok(ticket));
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
                let current = Generation::new(previous.get() + 1)?;
                self.send(Frame::GenerationAdvanced { previous, current })?;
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
                    let completion = self.state.budget.charged((manager, CallbackOutcome::Ok))?;
                    let _ = reply.send(Ok(completion));
                    return Ok(());
                };
                let invocation = InvocationId::new(self.state.invocations_issued + 1)?;
                let address = CallbackAddress {
                    owner,
                    registration,
                    invocation,
                    generation,
                };
                self.send(Frame::SetupInvoke { address, manager })?;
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
                    let _ = reply.send(Ok(self.state.budget.charged(CallbackOutcome::Ok)?));
                    return Ok(());
                };
                let invocation = InvocationId::new(self.state.invocations_issued + 1)?;
                let address = CallbackAddress {
                    owner,
                    registration,
                    invocation,
                    generation,
                };
                self.send(Frame::WithSessionInvoke { address, context })?;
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
