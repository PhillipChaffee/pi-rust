//! Pure, connection-owned validation. Rejection never partially accepts work.

use std::collections::{BTreeMap, BTreeSet};

use super::super::WireError;
use super::{
    Access, CallId, CallbackAddress, CallbackOutcome, Dispatch, Frame, Generation, LifecycleAction,
    LifecycleValue, RegistrationId, RequestKey, RetireReason, ScopeId,
};

/// Which peer emitted a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Host-authored authority and replies.
    HostToChild,
    /// Child-authored work and completions.
    ChildToHost,
}

/// Only accepted frames may be dispatched by the future transport owner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Acceptance {
    /// The complete structural/stateful transition is accepted.
    Accepted,
    /// A valid request receives a correlated error and must not execute.
    Denied {
        /// Request to settle once through its normal error frame.
        owner: RequestKey,
        /// Staleness, cancellation, or insufficient authority.
        code: &'static str,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Hello,
    Welcome,
    Declarations,
    Ready,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Open,
    Cancelling,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Authority {
    Ordinary,
    Command,
    Continuation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Scope {
    call: CallId,
    parent: Option<ScopeId>,
    generation: Generation,
    authority: Authority,
    status: Status,
    completed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SlotState {
    Offered,
    Running(CallbackAddress),
    Finished(bool),
    Released,
    Interrupted,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Slot {
    registration: RegistrationId,
    state: SlotState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Operation {
    Lifecycle(LifecycleAction),
    Message,
    Service { signal: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Request {
    operation: Operation,
    setup: Option<Slot>,
    continuation: Option<Slot>,
    done: bool,
    denied: Option<&'static str>,
}

/// Transport-independent authority, callback ownership, and terminal validator.
///
/// Validate both directions on the same connection. The transport owner may
/// compact retired root chains; connection-wide counters prevent identity reuse.
/// No process, session, callback closure, or manager is retained here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Validator {
    phase: Phase,
    current: Generation,
    calls: u64,
    requests_issued: u64,
    registrations: u64,
    invocations: u64,
    scopes: BTreeMap<ScopeId, Scope>,
    requests: BTreeMap<RequestKey, Request>,
}

/// Retained records, including terminal records awaiting root compaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RetainedMetadata {
    pub(super) scopes: usize,
    pub(super) requests: usize,
    pub(super) callbacks: usize,
}

fn violation(message: &str) -> WireError {
    WireError::new(message)
}

fn next(issued: &mut u64, incoming: u64) -> Result<(), WireError> {
    if issued.checked_add(1) != Some(incoming) {
        return Err(violation("duplicate or out-of-order identifier"));
    }
    *issued = incoming;
    Ok(())
}

impl Validator {
    /// Begins an inactive connection at its host-selected initial generation.
    #[must_use]
    pub const fn new(initial: Generation) -> Self {
        Self {
            phase: Phase::Hello,
            current: initial,
            calls: 0,
            requests_issued: 0,
            registrations: 0,
            invocations: 0,
            scopes: BTreeMap::new(),
            requests: BTreeMap::new(),
        }
    }

    /// Validates a transition atomically without executing its payload.
    ///
    /// # Errors
    /// Rejects wrong direction/phase, unknown, duplicate, expired, cross-owner,
    /// or forged-generation identities, and callback/result ordering violations.
    /// Errors leave the validator byte-for-byte equivalent to its previous state.
    pub fn accept(&mut self, direction: Direction, frame: &Frame) -> Result<Acceptance, WireError> {
        let mut candidate = self.clone();
        let acceptance = candidate.transition(direction, frame)?;
        *self = candidate;
        Ok(acceptance)
    }

    pub(super) fn retained_metadata(&self) -> RetainedMetadata {
        RetainedMetadata {
            scopes: self.scopes.len(),
            requests: self.requests.len(),
            callbacks: self
                .requests
                .values()
                .map(|request| {
                    usize::from(request.setup.is_some())
                        + usize::from(request.continuation.is_some())
                })
                .sum(),
        }
    }

    /// Preserves issued-ID high-water marks after removing a retired chain.
    ///
    /// # Errors
    /// Rejects unknown roots, non-retired scopes, or references across roots.
    /// Rejection leaves every retained record and counter unchanged.
    pub(super) fn compact_closed_root(&mut self, call: CallId) -> Result<(), WireError> {
        let root = ScopeId::Dispatch(call);
        if !self.scopes.contains_key(&root) {
            return Err(violation("unknown dispatch root"));
        }
        let chain: BTreeSet<_> = self
            .scopes
            .iter()
            .filter_map(|(id, scope)| (scope.call == call).then_some(*id))
            .collect();
        if !chain.contains(&root)
            || self.scopes.iter().any(|(id, scope)| {
                let inside = chain.contains(id);
                (inside && scope.status != Status::Retired)
                    || scope.parent.map_or_else(
                        || inside && *id != root,
                        |parent| inside != chain.contains(&parent),
                    )
            })
        {
            return Err(violation("root chain is live or crosses dispatch roots"));
        }
        for (key, request) in &self.requests {
            let inside = chain.contains(&key.scope);
            if inside && !request.done {
                return Err(violation("root chain retains pending work"));
            }
            for slot in [&request.setup, &request.continuation]
                .into_iter()
                .flatten()
            {
                if let SlotState::Running(address) = slot.state
                    && (inside
                        || address.owner != *key
                        || chain.contains(&ScopeId::Continuation(address.invocation)))
                {
                    return Err(violation("callback reference crosses dispatch roots"));
                }
            }
        }
        self.requests.retain(|key, _| !chain.contains(&key.scope));
        self.scopes.retain(|id, _| !chain.contains(id));
        Ok(())
    }

    fn scope(&self, id: ScopeId) -> Result<&Scope, WireError> {
        let scope = self
            .scopes
            .get(&id)
            .ok_or_else(|| violation("unknown scope identifier"))?;
        if scope.status == Status::Retired || scope.completed {
            return Err(violation("expired scope identifier"));
        }
        Ok(scope)
    }

    fn pending(&self, owner: RequestKey) -> Result<&Request, WireError> {
        self.scope(owner.scope)?;
        let request = self
            .requests
            .get(&owner)
            .ok_or_else(|| violation("unknown or cross-scope request"))?;
        if request.done {
            return Err(violation("expired request identifier"));
        }
        Ok(request)
    }

    fn has_pending(&self, scope: ScopeId) -> bool {
        self.requests
            .iter()
            .any(|(key, request)| key.scope == scope && !request.done)
    }

    fn request(
        &mut self,
        access: Access,
        id: super::RequestId,
        operation: Operation,
    ) -> Result<Acceptance, WireError> {
        let scope = self.scope(access.scope)?;
        if scope.call != access.call || scope.generation != access.generation {
            return Err(violation("cross-scope or forged generation"));
        }
        let denied = if scope.status == Status::Cancelling {
            Some("cancelled")
        } else if access.generation != self.current {
            Some("stale_context")
        } else {
            match (&operation, scope.authority) {
                (Operation::Lifecycle(_), Authority::Ordinary) => Some("command_context_required"),
                (Operation::Message, Authority::Ordinary | Authority::Command) => {
                    Some("continuation_required")
                }
                _ => None,
            }
        };
        next(&mut self.requests_issued, id.get())?;
        let (setup, continuation) = match &operation {
            Operation::Lifecycle(action) => action.offers(),
            Operation::Message | Operation::Service { .. } => (None, None),
        };
        for registration in [setup, continuation].into_iter().flatten() {
            next(&mut self.registrations, registration.get())?;
        }
        let slot = |registration| Slot {
            registration,
            state: if denied.is_some() {
                SlotState::Released
            } else {
                SlotState::Offered
            },
        };
        let owner = RequestKey {
            scope: access.scope,
            request: id,
        };
        self.requests.insert(
            owner,
            Request {
                operation,
                setup: setup.map(slot),
                continuation: continuation.map(slot),
                done: false,
                denied,
            },
        );
        Ok(
            denied.map_or(Acceptance::Accepted, |code| Acceptance::Denied {
                owner,
                code,
            }),
        )
    }

    fn invoke(&mut self, address: CallbackAddress, setup: bool) -> Result<(), WireError> {
        let request = self.pending(address.owner)?;
        if request.denied.is_some() || self.scope(address.owner.scope)?.status != Status::Open {
            return Err(violation("callback owner is denied or cancelling"));
        }
        let origin = self.scope(address.owner.scope)?;
        if address.generation != self.current {
            return Err(violation("callback generation is not current"));
        }
        if address.generation <= origin.generation {
            return Err(violation(
                "callback requires applied replacement generation",
            ));
        }
        if !setup
            && request
                .setup
                .as_ref()
                .is_some_and(|slot| slot.state != SlotState::Finished(true))
        {
            return Err(violation("continuation must follow successful setup"));
        }
        let slot = if setup {
            &request.setup
        } else {
            &request.continuation
        };
        if !slot.as_ref().is_some_and(|slot| {
            slot.registration == address.registration && slot.state == SlotState::Offered
        }) {
            return Err(violation(
                "unknown, cross-owner, or expired callback registration",
            ));
        }
        let call = origin.call;
        next(&mut self.invocations, address.invocation.get())?;
        if !setup {
            self.scopes.insert(
                ScopeId::Continuation(address.invocation),
                Scope {
                    call,
                    parent: Some(address.owner.scope),
                    generation: address.generation,
                    authority: Authority::Continuation,
                    status: Status::Open,
                    completed: false,
                },
            );
        }
        let request = self
            .requests
            .get_mut(&address.owner)
            .ok_or_else(|| violation("missing owner"))?;
        let slot = if setup {
            &mut request.setup
        } else {
            &mut request.continuation
        };
        slot.as_mut()
            .ok_or_else(|| violation("missing slot"))?
            .state = SlotState::Running(address);
        Ok(())
    }

    fn callback_complete(
        &mut self,
        address: CallbackAddress,
        setup: bool,
        outcome: &CallbackOutcome,
    ) -> Result<(), WireError> {
        let request = self.pending(address.owner)?;
        let slot = if setup {
            &request.setup
        } else {
            &request.continuation
        };
        if !slot
            .as_ref()
            .is_some_and(|slot| slot.state == SlotState::Running(address))
        {
            return Err(violation("unknown, cross-owner, or expired invocation"));
        }
        if !setup {
            let id = ScopeId::Continuation(address.invocation);
            self.scope(id)?;
            if self.has_pending(id) {
                return Err(violation("continuation has pending descendants"));
            }
            self.scopes
                .get_mut(&id)
                .ok_or_else(|| violation("missing continuation"))?
                .completed = true;
        }
        let request = self
            .requests
            .get_mut(&address.owner)
            .ok_or_else(|| violation("missing owner"))?;
        let slot = if setup {
            &mut request.setup
        } else {
            &mut request.continuation
        };
        slot.as_mut()
            .ok_or_else(|| violation("missing slot"))?
            .state = SlotState::Finished(matches!(outcome, CallbackOutcome::Ok));
        Ok(())
    }

    fn settle(
        &mut self,
        owner: RequestKey,
        value: Option<&LifecycleValue>,
        error: Option<&super::RemoteError>,
        expected: &Operation,
    ) -> Result<(), WireError> {
        let request = self.pending(owner)?;
        if std::mem::discriminant(&request.operation) != std::mem::discriminant(expected) {
            return Err(violation("request/result kind mismatch"));
        }
        if let Some(code) = request.denied
            && error.map(|error| error.code.as_str()) != Some(code)
        {
            return Err(violation("denied request requires its correlated error"));
        }
        let cancelled = matches!(value, Some(LifecycleValue::Replacement { cancelled: true }));
        if let Operation::Lifecycle(action) = &request.operation {
            if let Some(value) = value
                && action.unit_result() != matches!(value, LifecycleValue::Unit)
            {
                return Err(violation("lifecycle result kind mismatch"));
            }
            if error.is_none()
                && !cancelled
                && !matches!(
                    action,
                    LifecycleAction::WaitForIdle | LifecycleAction::NavigateTree { .. }
                )
                && self.current <= self.scope(owner.scope)?.generation
            {
                return Err(violation(
                    "successful replacement or reload requires generation advance",
                ));
            }
        }
        for slot in [&request.setup, &request.continuation]
            .into_iter()
            .flatten()
        {
            if slot.state == SlotState::Interrupted
                && error.map(|error| error.code.as_str()) != Some("ownership_interrupted")
            {
                return Err(violation(
                    "retired callback requires interrupted-ownership error",
                ));
            }
            match slot.state {
                SlotState::Running(_) => return Err(violation("callback still owns pending work")),
                SlotState::Finished(_) | SlotState::Interrupted if cancelled => {
                    return Err(violation("callback ran before cancellation"));
                }
                SlotState::Offered | SlotState::Finished(false) | SlotState::Interrupted
                    if error.is_none() && !cancelled =>
                {
                    return Err(violation("success requires successful callbacks"));
                }
                _ => {}
            }
        }
        let request = self
            .requests
            .get_mut(&owner)
            .ok_or_else(|| violation("missing owner"))?;
        for slot in [&mut request.setup, &mut request.continuation]
            .into_iter()
            .flatten()
        {
            if slot.state == SlotState::Offered {
                slot.state = SlotState::Released;
            }
        }
        request.done = true;
        if error.is_some()
            && let Operation::Service { signal } = &mut request.operation
        {
            *signal = false;
        }
        Ok(())
    }

    fn descendants(&self, root: ScopeId) -> Vec<ScopeId> {
        let mut result = vec![root];
        let mut index = 0;
        while index < result.len() {
            let parent = result[index];
            result.extend(
                self.scopes
                    .iter()
                    .filter_map(|(id, scope)| (scope.parent == Some(parent)).then_some(*id)),
            );
            index += 1;
        }
        result
    }

    fn close(&mut self, root: ScopeId, retire: bool, normal: bool) -> Result<(), WireError> {
        let scope = self
            .scopes
            .get(&root)
            .ok_or_else(|| violation("unknown scope"))?;
        if scope.status == Status::Retired
            || (!retire && (scope.status != Status::Open || scope.completed))
        {
            return Err(violation("expired scope"));
        }
        let descendants = self.descendants(root);
        if normal && (!scope.completed || descendants.iter().any(|id| self.has_pending(*id))) {
            return Err(violation("normal retirement cannot interrupt pending work"));
        }
        for id in descendants {
            if let Some(scope) = self.scopes.get_mut(&id) {
                scope.status = if retire {
                    Status::Retired
                } else {
                    Status::Cancelling
                };
            }
            if retire {
                for (key, request) in &mut self.requests {
                    if let Some(slot) = request.continuation.as_mut()
                        && let SlotState::Running(address) = slot.state
                        && ScopeId::Continuation(address.invocation) == id
                    {
                        slot.state = SlotState::Interrupted;
                    }
                    if key.scope == id {
                        request.done = true;
                        for slot in [&mut request.setup, &mut request.continuation]
                            .into_iter()
                            .flatten()
                        {
                            slot.state = SlotState::Released;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn transition(&mut self, direction: Direction, frame: &Frame) -> Result<Acceptance, WireError> {
        if self.phase == Phase::Closed {
            return Err(violation("connection is closed"));
        }
        if direction != frame_direction(frame) {
            return Err(violation("wrong frame direction"));
        }
        if self.phase != Phase::Ready {
            return self.handshake(frame);
        }
        self.ready(frame)
    }

    fn handshake(&mut self, frame: &Frame) -> Result<Acceptance, WireError> {
        self.phase = match (self.phase, frame) {
            (
                Phase::Hello,
                Frame::Hello {
                    protocol_version: 2,
                    ..
                },
            ) => Phase::Welcome,
            (
                Phase::Welcome,
                Frame::Welcome {
                    protocol_version: 2,
                },
            )
            | (Phase::Declarations, Frame::Declaration { .. }) => Phase::Declarations,
            (Phase::Welcome, Frame::HelloError { .. }) | (_, Frame::Shutdown) => Phase::Closed,
            (Phase::Declarations, Frame::Ready) => Phase::Ready,
            _ => return Err(violation("wrong handshake phase or version")),
        };
        Ok(Acceptance::Accepted)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one exhaustive frame transition table keeps the direction and ownership vocabulary auditable"
    )]
    fn ready(&mut self, frame: &Frame) -> Result<Acceptance, WireError> {
        match frame {
            Frame::Dispatch {
                call,
                generation,
                operation,
            } => {
                if *generation != self.current {
                    return Err(violation("dispatch generation is not current"));
                }
                next(&mut self.calls, call.get())?;
                self.scopes.insert(
                    ScopeId::Dispatch(*call),
                    Scope {
                        call: *call,
                        parent: None,
                        generation: *generation,
                        authority: if matches!(operation, Dispatch::Command { .. }) {
                            Authority::Command
                        } else {
                            Authority::Ordinary
                        },
                        status: Status::Open,
                        completed: false,
                    },
                );
            }
            Frame::LifecycleCall {
                access,
                request,
                action,
            } => return self.request(*access, *request, Operation::Lifecycle(action.clone())),
            Frame::MessageCall {
                access, request, ..
            } => return self.request(*access, *request, Operation::Message),
            Frame::ServiceCall {
                access,
                request,
                service,
                method,
                ..
            } => {
                let signal = *service == super::Service::Context && method == "get_signal";
                return self.request(*access, *request, Operation::Service { signal });
            }
            Frame::LifecycleResult { owner, value } => self.settle(
                *owner,
                Some(value),
                None,
                &Operation::Lifecycle(LifecycleAction::WaitForIdle),
            )?,
            Frame::LifecycleError { owner, error } => self.settle(
                *owner,
                None,
                Some(error),
                &Operation::Lifecycle(LifecycleAction::WaitForIdle),
            )?,
            Frame::MessageComplete { owner, outcome } => {
                self.settle(*owner, None, outcome_error(outcome), &Operation::Message)?;
            }
            Frame::ServiceComplete { owner, outcome, .. } => self.settle(
                *owner,
                None,
                outcome_error(outcome),
                &Operation::Service { signal: false },
            )?,
            Frame::SetupInvoke { address, .. } => self.invoke(*address, true)?,
            Frame::WithSessionInvoke { address, .. } => self.invoke(*address, false)?,
            Frame::SetupComplete {
                address, outcome, ..
            } => self.callback_complete(*address, true, outcome)?,
            Frame::WithSessionComplete { address, outcome } => {
                self.callback_complete(*address, false, outcome)?;
            }
            Frame::GenerationAdvanced { previous, current } => {
                if *previous != self.current || previous.get().checked_add(1) != Some(current.get())
                {
                    return Err(violation("invalid generation advance"));
                }
                self.current = *current;
            }
            Frame::CancelScope { scope } => self.close(*scope, false, false)?,
            Frame::ScopeRetired { scope, reason } => {
                self.close(*scope, true, *reason == RetireReason::Completed)?;
            }
            Frame::DispatchComplete { call, .. } => {
                let id = ScopeId::Dispatch(*call);
                self.scope(id)?;
                if self.has_pending(id) {
                    return Err(violation("dispatch has pending work"));
                }
                self.scopes
                    .get_mut(&id)
                    .ok_or_else(|| violation("missing dispatch"))?
                    .completed = true;
            }
            Frame::DispatchUpdate { call, .. } => {
                self.scope(ScopeId::Dispatch(*call))?;
            }
            Frame::Signal {
                access, request, ..
            } => {
                let scope = self.scope(access.scope)?;
                let key = RequestKey {
                    scope: access.scope,
                    request: *request,
                };
                let record = self
                    .requests
                    .get(&key)
                    .ok_or_else(|| violation("unknown signal request"))?;
                if scope.call != access.call
                    || scope.generation != access.generation
                    || !record.done
                    || record.denied.is_some()
                    || record.operation != (Operation::Service { signal: true })
                {
                    return Err(violation("cross-scope or unallocated signal"));
                }
            }
            Frame::Shutdown => {
                self.phase = Phase::Closed;
            }
            Frame::Hello { .. }
            | Frame::Welcome { .. }
            | Frame::HelloError { .. }
            | Frame::Ready
            | Frame::Declaration { .. } => return Err(violation("handshake already finished")),
        }
        Ok(Acceptance::Accepted)
    }
}

const fn outcome_error(outcome: &CallbackOutcome) -> Option<&super::RemoteError> {
    match outcome {
        CallbackOutcome::Ok => None,
        CallbackOutcome::Error(error) => Some(error),
    }
}

const fn frame_direction(frame: &Frame) -> Direction {
    match frame {
        Frame::Hello { .. }
        | Frame::Ready
        | Frame::Declaration { .. }
        | Frame::DispatchComplete { .. }
        | Frame::DispatchUpdate { .. }
        | Frame::LifecycleCall { .. }
        | Frame::MessageCall { .. }
        | Frame::ServiceCall { .. }
        | Frame::SetupComplete { .. }
        | Frame::WithSessionComplete { .. } => Direction::ChildToHost,
        Frame::Welcome { .. }
        | Frame::HelloError { .. }
        | Frame::Dispatch { .. }
        | Frame::LifecycleResult { .. }
        | Frame::LifecycleError { .. }
        | Frame::MessageComplete { .. }
        | Frame::ServiceComplete { .. }
        | Frame::SetupInvoke { .. }
        | Frame::WithSessionInvoke { .. }
        | Frame::GenerationAdvanced { .. }
        | Frame::CancelScope { .. }
        | Frame::ScopeRetired { .. }
        | Frame::Signal { .. }
        | Frame::Shutdown => Direction::HostToChild,
    }
}

#[cfg(test)]
mod compaction {
    mod tests;
}
