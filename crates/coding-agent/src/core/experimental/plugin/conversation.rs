use futures_util::{FutureExt, StreamExt, future::Shared, stream::FuturesUnordered};
use pi_protocol::{FrameDecoder, FrameDecoderOptions};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    rc::Rc,
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    sync::{mpsc, oneshot},
};
use tokio_util::sync::CancellationToken;

use super::{
    PluginError, Result,
    contract::sealed::Pending,
    invalid, protocol,
    runtime::{
        Action, Address, Answer, CallbackValue, Command, Control, Invocation, LocalCallback,
        LocalFuture, Mailbox, RawDelivery, ReplySink, Runtime, ServiceView,
    },
    setup::{Cleanup, CleanupSlot, Object, PluginDefinition, Recorded},
    state::{Source, decode_ops, encode_ops, from_chord},
    wire::{
        self, Binding, CallbackId, CancellationId, Capability, Declaration, DeliveryOutcome,
        Generation, InstanceId, Issuer, Layout, LeaseId, Member, Message,
        NATIVE_PLUGIN_PROTOCOL_VERSION, ObjectId, ObservationEvent, Offer, Operation, Outcome,
        Owner, Payload, Request, RequestId, SlotId, Snapshot, SourceId, StateOrigin,
        SubscriptionId, Target,
    },
};

const OUTPUT_LIMIT: usize = 32;
const CONTROL_LIMIT: usize = 64;
const CLEANUP_GRACE: Duration = Duration::from_secs(5);
const MAX_CLEANUP_ERRORS: usize = 16;
const MAX_CLEANUP_DIAGNOSTIC: usize = 1024;

mod authority;
mod history;
use authority::RequestMeta;
use history::History;

#[cfg(test)]
mod tests;

/// Serves one selected plugin entry over stdin/stdout. Stderr remains available for diagnostics.
///
/// This future drives non-Send user code itself and needs no nested runtime or `LocalSet`.
///
/// # Errors
/// Returns compatibility, setup, protocol, lifecycle, or uncertain transport failures.
pub async fn serve(definition: PluginDefinition) -> Result<()> {
    serve_over(definition, tokio::io::stdin(), tokio::io::stdout()).await
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Life {
    Prepared,
    Bound,
    Activating,
    Active,
    Deactivating,
    Retired,
}

#[derive(Clone, Copy)]
enum ObservationAdmission<'a> {
    Added(&'a [InstanceId]),
    Replaced { old: InstanceId, new: InstanceId },
}

#[derive(Clone)]
struct Lease {
    owner: Owner,
    capability: Capability,
    args: Layout,
    result: Layout,
    state: LeaseState,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum LeaseState {
    Live,
    Releasing,
    NeedsCleanup,
    Released,
}
#[derive(Clone)]
struct Incoming {
    owner: Owner,
    result: Option<Layout>,
    operation: RequestMeta,
    cancelled: bool,
}
#[derive(Clone)]
struct PendingMeta {
    owner: Owner,
    cancellation: CancellationId,
    operation: RequestMeta,
    result: Option<Layout>,
    cancelled: bool,
    parent: Option<Request>,
    cancel_acknowledged: bool,
    cancel_sent: bool,
}
#[derive(Clone)]
struct Instance {
    owner: Owner,
    slot: SlotId,
    key: String,
    lease: LeaseId,
    live: bool,
}
#[derive(Clone)]
struct ReleasedLeases {
    issuer: Issuer,
    owner: Owner,
    args: Layout,
    result: Layout,
    identities: History<2>,
}
#[derive(Clone, Default)]
struct Authority {
    generation: Option<Generation>,
    accepted: bool,
    disposed: bool,
    owners: BTreeMap<Owner, Life>,
    uses: BTreeSet<(Owner, SlotId)>,
    spawners: BTreeSet<(Owner, SlotId)>,
    pending: BTreeMap<Request, PendingMeta>,
    incoming: BTreeMap<Request, Incoming>,
    host_calls: BTreeMap<Owner, History<2>>,
    leases: BTreeMap<(Issuer, LeaseId), Lease>,
    released_leases: Vec<ReleasedLeases>,
    instances: BTreeMap<InstanceId, Instance>,
    observed_contracts: BTreeMap<InstanceId, wire::Contract>,
    sources: BTreeMap<SourceId, (Owner, u64, bool)>,
    next: u64,
    host_high_water: u64,
    host_cancellations: History<1>,
    disposal: Option<(Request, bool)>,
    observations_seen: BTreeSet<SubscriptionId>,
    cancelling_terminals: BTreeSet<Request>,
    child_requests: History<1>,
    pending_objects: BTreeSet<ObjectId>,
    resources: BTreeSet<ObjectId>,
    remote_sources: BTreeMap<SourceId, Option<InstanceId>>,
}
impl Authority {
    fn fresh(&mut self) -> Result<u64> {
        let next = self.next.checked_add(1).ok_or(PluginError::Limit)?;
        RequestId::try_from(next).map_err(|_| PluginError::Limit)?;
        self.next = next;
        Ok(self.next)
    }

    fn known_request(&self, request: Request) -> bool {
        match request.issuer {
            Issuer::Host => self
                .host_calls
                .values()
                .any(|calls| calls.contains_at(0, request.id.0)),
            Issuer::Child => self.child_requests.contains([request.id.0]),
        }
    }

    fn released(&self, owner: Owner, capability: &Capability) -> bool {
        self.released_leases.iter().any(|leases| {
            leases.issuer == capability.issuer
                && leases.owner == owner
                && leases
                    .identities
                    .contains([capability.callback.0, capability.lease.0])
        })
    }

    fn reclaim_leases(&mut self) {
        let released = self
            .leases
            .iter()
            .filter_map(|(key, lease)| (lease.state == LeaseState::Released).then_some(*key))
            .collect::<Vec<_>>();
        for key in released {
            if let Some(lease) = self.leases.remove(&key) {
                let index = self
                    .released_leases
                    .iter()
                    .position(|history| {
                        history.issuer == lease.capability.issuer
                            && history.owner == lease.owner
                            && history.args == lease.args
                            && history.result == lease.result
                    })
                    .unwrap_or_else(|| {
                        self.released_leases.push(ReleasedLeases {
                            issuer: lease.capability.issuer,
                            owner: lease.owner,
                            args: lease.args,
                            result: lease.result,
                            identities: History::default(),
                        });
                        self.released_leases.len() - 1
                    });
                let history = &mut self.released_leases[index];
                history
                    .identities
                    .insert([lease.capability.callback.0, lease.capability.lease.0]);
            }
        }
    }
    fn live(&self, owner: Owner) -> Result<()> {
        if matches!(
            self.owners.get(&owner),
            Some(Life::Active | Life::Activating)
        ) && !self.disposed
        {
            Ok(())
        } else {
            Err(PluginError::Retired)
        }
    }
    fn generation(&self, generation: Generation) -> Result<()> {
        if self.generation != Some(generation) {
            return Err(protocol("stale child generation"));
        }
        Ok(())
    }
    fn retire(&mut self, owner: Owner) {
        let affected = self
            .owners
            .keys()
            .copied()
            .filter(|candidate| self.contains(owner, *candidate))
            .collect::<Vec<_>>();
        for owner in affected {
            self.retire_exact(owner);
        }
    }

    fn contains(&self, owner: Owner, mut candidate: Owner) -> bool {
        for _ in 0..=self.instances.len().saturating_mul(2) {
            if candidate == owner
                || matches!(owner, Owner::Facet { facet } if candidate.facet() == facet)
            {
                return true;
            }
            candidate = match candidate {
                Owner::Instance { instance, .. } => match self.instances.get(&instance) {
                    Some(parent) => parent.owner,
                    None => return false,
                },
                Owner::Observation { instance, .. } => match self.instances.get(&instance) {
                    Some(provider) => Owner::Instance {
                        facet: provider.owner.facet(),
                        instance,
                    },
                    None => return false,
                },
                Owner::Facet { .. } => return false,
            };
        }
        false
    }

    fn retire_exact(&mut self, owner: Owner) {
        if let Owner::Instance { instance, .. } = owner
            && let Some(instance) = self.instances.get_mut(&instance)
        {
            instance.live = false;
            instance.key = String::new();
        }
        self.owners.insert(owner, Life::Retired);
        self.uses.retain(|(candidate, _)| *candidate != owner);
        self.spawners.retain(|(candidate, _)| *candidate != owner);
        for lease in self
            .leases
            .values_mut()
            .filter(|lease| lease.owner == owner)
        {
            if lease.state == LeaseState::Live {
                lease.state = LeaseState::NeedsCleanup;
            }
        }
        for (_, _, live) in self
            .sources
            .values_mut()
            .filter(|(candidate, _, _)| *candidate == owner)
        {
            *live = false;
        }
        for call in self.pending.values_mut().filter(|call| call.owner == owner) {
            call.cancelled = true;
        }
        for call in self
            .incoming
            .values_mut()
            .filter(|call| call.owner == owner)
        {
            call.cancelled = true;
        }
    }
}

struct Waiting {
    ticket: Rc<()>,
    reply: Option<ReplySink>,
    effect: Effect,
    followers: Vec<ReplySink>,
}
struct Unreceived {
    ticket: std::rc::Weak<()>,
    owner: Owner,
    cleanup: Vec<ReceiptCleanup>,
}
enum ReceiptCleanup {
    Callback(Capability),
    Subscription(SubscriptionId),
    Instance(InstanceId, LeaseId),
}
enum Effect {
    None,
    Source(Source),
    Publish(SourceId),
    Own(ObjectId),
    Spawn {
        objects: Vec<ObjectId>,
        slot: SlotId,
        key: String,
    },
    Subscribe {
        id: SubscriptionId,
        delivery: mpsc::Sender<Result<RawDelivery>>,
    },
    Resolve {
        slot: SlotId,
        member: String,
    },
}
struct Replica {
    owner: Owner,
    target: Target,
    sequence: u64,
    value: Option<pi_chord::types::JsonValue>,
    delivery: mpsc::Sender<Result<RawDelivery>>,
    origin: StateOrigin,
}
struct Completion {
    request: Option<Request>,
    result: Result<CompletionValue>,
}
enum CompletionValue {
    Payload(Pending),
    Outcome(Outcome),
}
struct Conversation {
    authority: Authority,
    recorded: Recorded,
    mailbox: Mailbox,
    commands: mpsc::Receiver<Command>,
    control: mpsc::Receiver<Control>,
    waiting: BTreeMap<Request, Waiting>,
    callbacks: BTreeMap<CallbackId, Rc<LocalCallback>>,
    replicas: BTreeMap<SubscriptionId, Replica>,
    observations: BTreeMap<SubscriptionId, (Owner, ObjectId, BTreeSet<InstanceId>)>,
    tokens: BTreeMap<Request, CancellationToken>,
    owner_tokens: BTreeMap<Owner, CancellationToken>,
    task_owners: BTreeMap<Request, Owner>,
    running: FuturesUnordered<LocalFuture<Completion>>,
    deferred: BTreeMap<SourceId, VecDeque<Command>>,
    output: VecDeque<Vec<u8>>,
    abandoned: Vec<Rc<()>>,
    orphan_cleanups: Vec<CleanupSlot>,
    cleanup_runs: BTreeMap<Owner, Shared<LocalFuture<Result<()>>>>,
    unreceived: BTreeMap<Request, Unreceived>,
}
impl Conversation {
    fn new() -> Self {
        let (send, commands) = mpsc::channel(wire::LIMIT);
        let (control_send, control) = mpsc::channel(CONTROL_LIMIT);
        Self {
            authority: Authority::default(),
            recorded: Recorded::default(),
            mailbox: Mailbox {
                commands: send,
                control: control_send,
                failure: CancellationToken::new(),
            },
            commands,
            control,
            waiting: BTreeMap::new(),
            callbacks: BTreeMap::new(),
            replicas: BTreeMap::new(),
            observations: BTreeMap::new(),
            tokens: BTreeMap::new(),
            owner_tokens: BTreeMap::new(),
            task_owners: BTreeMap::new(),
            running: FuturesUnordered::new(),
            deferred: BTreeMap::new(),
            output: VecDeque::new(),
            abandoned: Vec::new(),
            orphan_cleanups: Vec::new(),
            cleanup_runs: BTreeMap::new(),
            unreceived: BTreeMap::new(),
        }
    }
    fn generation(&self) -> Result<Generation> {
        self.authority
            .generation
            .ok_or_else(|| protocol("handshake not selected"))
    }
    fn runtime(&mut self, owner: Owner) -> Runtime {
        Runtime {
            domain: self.recorded.domain.clone(),
            owner,
            mailbox: self.mailbox.clone(),
            lifetime: self.owner_tokens.entry(owner).or_default().clone(),
        }
    }
    fn enqueue(&mut self, message: &Message) -> Result<()> {
        if self.output.len() >= OUTPUT_LIMIT {
            return Err(PluginError::Limit);
        }
        self.output.push_back(wire::encode(message)?);
        Ok(())
    }
    fn reply(&mut self, request: Request, outcome: Outcome) -> Result<()> {
        self.enqueue(&Message::Reply {
            generation: self.generation()?,
            request,
            outcome,
        })
    }
    fn check_target(
        &self,
        authority: &Authority,
        owner: Owner,
        target: &Target,
        state: bool,
    ) -> Result<()> {
        let contract = match target {
            Target::Service { slot, .. } => {
                if !authority.uses.contains(&(
                    Owner::Facet {
                        facet: owner.facet(),
                    },
                    *slot,
                )) {
                    return Err(protocol("undeclared or ungranted requirement"));
                }
                &self
                    .recorded
                    .slots
                    .get(slot)
                    .ok_or_else(|| protocol("unknown requirement"))?
                    .1
            }
            Target::Instance { instance, .. } => {
                Self::instance_live(authority, owner, *instance)?;
                if let Some(contract) = authority.observed_contracts.get(instance) {
                    contract
                } else {
                    let instance = authority
                        .instances
                        .get(instance)
                        .ok_or_else(|| protocol("unknown instance"))?;
                    if instance.owner.facet() != owner.facet() || !instance.live {
                        return Err(protocol("foreign or retired instance"));
                    }
                    &self
                        .recorded
                        .slots
                        .get(&instance.slot)
                        .ok_or_else(|| protocol("unknown keyed contract"))?
                        .1
                }
            }
            Target::Object { .. } => {
                return Err(protocol(
                    "child outbound call cannot target arbitrary object",
                ));
            }
        };
        let member_name = match target {
            Target::Service { member, .. } | Target::Instance { member, .. } => member,
            Target::Object { .. } => return Err(protocol("invalid target")),
        };
        if contract.members.iter().any(|member| {
            member.name() == member_name
                && matches!(
                    (member, state),
                    (Member::State { .. }, true) | (Member::Method { .. }, false)
                )
        }) {
            Ok(())
        } else {
            Err(protocol("undeclared member or wrong member kind"))
        }
    }
    fn instance_live(authority: &Authority, owner: Owner, instance: InstanceId) -> Result<()> {
        if authority
            .instances
            .get(&instance)
            .is_some_and(|instance| !instance.live)
        {
            return Err(PluginError::Retired);
        }
        if let Owner::Observation {
            instance: granted, ..
        } = owner
        {
            if granted != instance {
                return Err(protocol("instance is not granted to this observation"));
            }
            authority.live(owner)
        } else {
            authority.live(Owner::Instance {
                facet: owner.facet(),
                instance,
            })
        }
    }
    fn import_offers(
        authority: &mut Authority,
        owner: Owner,
        offers: &[Offer],
        issuer: Issuer,
    ) -> Result<()> {
        let active = authority
            .leases
            .values()
            .filter(|lease| {
                lease.state != LeaseState::Released && authority.live(lease.owner).is_ok()
            })
            .count();
        if offers.len() > wire::LIMIT || active + offers.len() > wire::LIMIT {
            return Err(PluginError::Limit);
        }
        for offer in offers {
            if offer.owner != owner || offer.capability.issuer != issuer {
                return Err(protocol("callback offer has foreign owner or issuer"));
            }
            let key = (issuer, offer.capability.lease);
            if authority.leases.values().any(|lease| {
                lease.capability.issuer == issuer
                    && lease.capability.callback == offer.capability.callback
                    && (lease.owner != owner
                        || lease.args != offer.args
                        || lease.result != offer.result)
            }) || authority.released_leases.iter().any(|leases| {
                leases.issuer == issuer
                    && leases
                        .identities
                        .contains_at(0, offer.capability.callback.0)
                    && (leases.owner != owner
                        || leases.args != offer.args
                        || leases.result != offer.result)
            }) {
                return Err(protocol("callback identity changed owner or signature"));
            }
            if authority.leases.contains_key(&key)
                || authority.released_leases.iter().any(|leases| {
                    leases.issuer == issuer
                        && leases.identities.contains_at(1, offer.capability.lease.0)
                })
            {
                return Err(protocol("duplicate callback lease"));
            }
            authority.leases.insert(
                key,
                Lease {
                    owner,
                    capability: offer.capability.clone(),
                    args: offer.args.clone(),
                    result: offer.result.clone(),
                    state: LeaseState::Live,
                },
            );
        }
        Ok(())
    }
    fn payload(
        authority: &Authority,
        owner: Owner,
        payload: &Payload,
        layout: &Layout,
        used: &mut BTreeSet<(Issuer, LeaseId)>,
    ) -> Result<()> {
        match (payload, layout) {
            (Payload::Data(_), Layout::Data)
            | (Payload::None, Layout::Optional(_))
            | (Payload::Absent, Layout::Presence(_)) => Ok(()),
            (Payload::Tuple(values), Layout::Tuple(layouts)) if values.len() == layouts.len() => {
                for (value, layout) in values.iter().zip(layouts) {
                    Self::payload(authority, owner, value, layout, used)?;
                }
                Ok(())
            }
            (Payload::List(values), Layout::List(layout)) => {
                for value in values {
                    Self::payload(authority, owner, value, layout, used)?;
                }
                Ok(())
            }
            (Payload::Some(value), Layout::Optional(layout))
            | (Payload::Present(value), Layout::Presence(layout)) => {
                Self::payload(authority, owner, value, layout, used)
            }
            (Payload::Callback(capability), Layout::Callback { args, result }) => {
                let lease = authority
                    .leases
                    .get(&(capability.issuer, capability.lease))
                    .ok_or_else(|| protocol("unknown callback offer"))?;
                if lease.state != LeaseState::Live
                    || lease.owner != owner
                    || lease.capability != *capability
                    || lease.args != **args
                    || lease.result != **result
                {
                    return Err(protocol("callback signature, owner, or lease mismatch"));
                }
                if !used.insert((capability.issuer, capability.lease)) {
                    return Err(protocol("duplicate callback position"));
                }
                Ok(())
            }
            _ => Err(protocol("payload does not match declared layout")),
        }
    }
    fn offered_payload(
        authority: &mut Authority,
        owner: Owner,
        payload: &Payload,
        layout: &Layout,
        offers: &[Offer],
        issuer: Issuer,
    ) -> Result<()> {
        Self::import_offers(authority, owner, offers, issuer)?;
        let mut used = BTreeSet::new();
        Self::payload(authority, owner, payload, layout, &mut used)?;
        let offered = offers
            .iter()
            .map(|offer| (offer.capability.issuer, offer.capability.lease))
            .collect::<BTreeSet<_>>();
        if used != offered {
            return Err(protocol(
                "callback positions must match fresh offers exactly",
            ));
        }
        Ok(())
    }
    fn pack(
        &self,
        authority: &mut Authority,
        owner: Owner,
        pending: Pending,
        offers: &mut Vec<Offer>,
        bodies: &mut Vec<(CallbackId, Rc<LocalCallback>)>,
    ) -> Result<Payload> {
        Ok(match pending {
            Pending::Ready(payload) => payload,
            Pending::Tuple(values) => Payload::Tuple(
                values
                    .into_iter()
                    .map(|value| self.pack(authority, owner, value, offers, bodies))
                    .collect::<Result<_>>()?,
            ),
            Pending::List(values) => Payload::List(
                values
                    .into_iter()
                    .map(|value| self.pack(authority, owner, value, offers, bodies))
                    .collect::<Result<_>>()?,
            ),
            Pending::Some(value) => Payload::Some(Box::new(
                self.pack(authority, owner, *value, offers, bodies)?,
            )),
            Pending::Present(value) => Payload::Present(Box::new(
                self.pack(authority, owner, *value, offers, bodies)?,
            )),
            Pending::Callback(CallbackValue::Imported(_)) => {
                return Err(invalid("callback delegation is not permitted"));
            }
            Pending::Callback(CallbackValue::Local(body)) => {
                if body.runtime.owner != owner
                    || !Rc::ptr_eq(&body.runtime.domain, &self.recorded.domain)
                {
                    return Err(invalid("callback export belongs to another owner"));
                }
                authority.live(owner)?;
                let callback = self
                    .callbacks
                    .iter()
                    .find_map(|(id, candidate)| Rc::ptr_eq(candidate, &body).then_some(*id))
                    .or_else(|| {
                        bodies
                            .iter()
                            .find_map(|(id, candidate)| Rc::ptr_eq(candidate, &body).then_some(*id))
                    });
                let callback = match callback {
                    Some(id) => id,
                    None => CallbackId(authority.fresh()?),
                };
                let capability = Capability {
                    issuer: Issuer::Child,
                    callback,
                    lease: LeaseId(authority.fresh()?),
                };
                offers.push(Offer {
                    capability: capability.clone(),
                    owner,
                    args: body.args.clone(),
                    result: body.result.clone(),
                });
                bodies.push((callback, body));
                Payload::Callback(capability)
            }
        })
    }
    #[expect(
        clippy::too_many_lines,
        reason = "closed host operations share one transactional admission boundary"
    )]
    fn admit(
        &self,
        candidate: &mut Authority,
        request: Request,
        owner: Owner,
        cancellation: CancellationId,
        operation: &Operation,
    ) -> Result<()> {
        if !candidate.accepted
            || candidate.disposed
            || request.issuer != Issuer::Host
            || request.id.0 <= candidate.host_high_water
        {
            return Err(protocol("invalid host request phase or identity"));
        }
        if candidate.incoming.len() >= wire::LIMIT {
            return Err(PluginError::Limit);
        }
        if !candidate.host_cancellations.insert([cancellation.0]) {
            return Err(protocol("reused host cancellation identity"));
        }
        let life = candidate
            .owners
            .get(&owner)
            .copied()
            .ok_or_else(|| protocol("unknown owner"))?;
        let mut result = None;
        match operation {
            Operation::Bind { uses, spawners } => {
                if life != Life::Prepared {
                    return Err(protocol("duplicate or late bind"));
                }
                let mut seen = BTreeSet::new();
                for (slots, keyed) in [(uses, false), (spawners, true)] {
                    for slot in slots {
                        let (slot_owner, contract) = self
                            .recorded
                            .slots
                            .get(slot)
                            .ok_or_else(|| protocol("undeclared binding"))?;
                        if *slot_owner != owner || contract.keyed != keyed || !seen.insert(*slot) {
                            return Err(protocol("foreign or duplicate binding"));
                        }
                        if keyed {
                            candidate.spawners.insert((owner, *slot));
                        } else {
                            candidate.uses.insert((owner, *slot));
                        }
                    }
                }
                candidate.owners.insert(owner, Life::Bound);
            }
            Operation::Activate => {
                if life != Life::Bound {
                    return Err(protocol("activation requires bound owner"));
                }
                candidate.owners.insert(owner, Life::Activating);
            }
            Operation::Deactivate | Operation::Retire => {
                if matches!(life, Life::Retired | Life::Deactivating)
                    || (life == Life::Prepared && matches!(operation, Operation::Deactivate))
                {
                    return Err(protocol("invalid retirement phase"));
                }
                candidate.retire(owner);
                candidate.owners.insert(owner, Life::Deactivating);
            }
            Operation::Call {
                target: Target::Object { object },
                args,
                offers,
            } => {
                candidate.live(owner)?;
                if candidate.pending_objects.contains(object) {
                    return Err(protocol("instance object has not been acknowledged"));
                }
                let Some(Object::Method {
                    owner: object_owner,
                    args: layout,
                    result: output,
                    ..
                }) = self.recorded.objects.get(object)
                else {
                    return Err(protocol("undeclared method object"));
                };
                if *object_owner != owner {
                    return Err(protocol("cross-owner method"));
                }
                Self::offered_payload(candidate, owner, args, layout, offers, Issuer::Host)?;
                result = Some(output.clone());
            }
            Operation::Invoke {
                capability,
                args,
                offers,
            } => {
                candidate.live(owner)?;
                let lease = candidate
                    .leases
                    .get(&(capability.issuer, capability.lease))
                    .filter(|lease| {
                        lease.state == LeaseState::Live
                            && lease.owner == owner
                            && lease.capability == *capability
                            && capability.issuer == Issuer::Child
                    })
                    .ok_or_else(|| protocol("unknown, foreign, or released callback"))?
                    .clone();
                Self::offered_payload(candidate, owner, args, &lease.args, offers, Issuer::Host)?;
                result = Some(lease.result);
            }
            Operation::Release { capability } => {
                if capability.issuer != Issuer::Child {
                    return Err(protocol("foreign callback release"));
                }
                if !candidate.released(owner, capability) {
                    let lease = candidate
                        .leases
                        .get_mut(&(capability.issuer, capability.lease))
                        .filter(|lease| lease.owner == owner && lease.capability == *capability)
                        .ok_or_else(|| protocol("foreign callback release"))?;
                    lease.state = LeaseState::Released;
                }
            }
            Operation::DisposeResource { object } => {
                if !candidate.resources.contains(object)
                    || !matches!(self.recorded.objects.get(object), Some(Object::Own { owner: object_owner, .. }) if *object_owner == owner)
                {
                    return Err(protocol("foreign cleanup resource"));
                }
            }
            Operation::ObservationStart {
                object,
                subscription,
                instances,
            } => {
                if !matches!(life, Life::Bound | Life::Activating | Life::Active) {
                    return Err(protocol("observation before binding"));
                }
                if self.observations.contains_key(subscription)
                    || instances.len() > wire::LIMIT
                    || !matches!(self.recorded.objects.get(object), Some(Object::Observe { owner: object_owner, .. }) if *object_owner == owner)
                {
                    return Err(protocol("invalid observation declaration"));
                }
                if !candidate.observations_seen.insert(*subscription) {
                    return Err(protocol("reused observation subscription"));
                }
                self.observation_instances(
                    candidate,
                    owner,
                    *object,
                    *subscription,
                    ObservationAdmission::Added(instances),
                )?;
            }
            Operation::Observed {
                subscription,
                event,
            } => {
                if !matches!(life, Life::Bound | Life::Activating | Life::Active) {
                    return Err(PluginError::Retired);
                }
                let (_, object, instances) = self
                    .observations
                    .get(subscription)
                    .filter(|(candidate, ..)| *candidate == owner)
                    .ok_or_else(|| protocol("unknown or foreign observation"))?;
                match event {
                    ObservationEvent::Spawned { instance } => self.observation_instances(
                        candidate,
                        owner,
                        *object,
                        *subscription,
                        ObservationAdmission::Added(&[*instance]),
                    )?,
                    ObservationEvent::Closed { instance } => {
                        if !instances.contains(instance) {
                            return Err(protocol("unknown observed close"));
                        }
                    }
                    ObservationEvent::Replaced { old, new } => {
                        if !instances.contains(old) {
                            return Err(protocol("unknown observed replacement"));
                        }
                        self.observation_instances(
                            candidate,
                            owner,
                            *object,
                            *subscription,
                            ObservationAdmission::Replaced {
                                old: *old,
                                new: *new,
                            },
                        )?;
                    }
                    ObservationEvent::Unavailable => {}
                }
            }
            Operation::ObservationClose { subscription } => {
                if self
                    .observations
                    .get(subscription)
                    .is_none_or(|(subscription_owner, ..)| *subscription_owner != owner)
                {
                    return Err(protocol("unknown or foreign observation"));
                }
            }
            _ => return Err(protocol("operation has wrong native direction or target")),
        }
        candidate.host_high_water = request.id.0;
        candidate
            .host_calls
            .entry(owner)
            .or_default()
            .insert([request.id.0, cancellation.0]);
        candidate.incoming.insert(
            request,
            Incoming {
                owner,
                result,
                operation: RequestMeta::from(operation),
                cancelled: false,
            },
        );
        Ok(())
    }

    fn observation_instances(
        &self,
        authority: &Authority,
        owner: Owner,
        object: ObjectId,
        subscription: SubscriptionId,
        admission: ObservationAdmission<'_>,
    ) -> Result<()> {
        let (instances, retiring) = match &admission {
            ObservationAdmission::Added(instances) => (*instances, 0),
            ObservationAdmission::Replaced { old, new } => {
                let scope = Owner::Observation {
                    facet: owner.facet(),
                    subscription,
                    instance: *old,
                };
                if authority
                    .owners
                    .get(&scope)
                    .is_none_or(|life| *life == Life::Retired)
                {
                    return Err(protocol("unknown or retired observed replacement"));
                }
                (std::slice::from_ref(new), 1)
            }
        };
        let admitted = authority
            .owners
            .values()
            .filter(|life| **life != Life::Retired)
            .count();
        if admitted - retiring + instances.len() > wire::LIMIT
            || instances.iter().collect::<BTreeSet<_>>().len() != instances.len()
        {
            return Err(PluginError::Limit);
        }
        let Some(Object::Observe { service, .. }) = self.recorded.objects.get(&object) else {
            return Err(protocol("unknown observation object"));
        };
        for instance in instances {
            let scope = Owner::Observation {
                facet: owner.facet(),
                subscription,
                instance: *instance,
            };
            if authority.owners.contains_key(&scope) {
                return Err(protocol("reused observation incarnation"));
            }
            if let Some(contract) = authority.observed_contracts.get(instance)
                && *contract != *service.contract
            {
                return Err(protocol("observed instance changed contract"));
            }
        }
        Ok(())
    }
}

impl Conversation {
    fn schedule(
        &mut self,
        request: Request,
        owner: Owner,
        token: CancellationToken,
        future: LocalFuture<Result<CompletionValue>>,
    ) {
        let cancelled = token.clone();
        self.tokens.insert(request, token);
        self.task_owners.insert(request, owner);
        self.running.push(Box::pin(async move {
            let result = tokio::select! {
                biased;
                () = cancelled.cancelled() => Err(PluginError::Cancelled),
                result = future => result,
            };
            Completion {
                request: Some(request),
                result,
            }
        }));
    }
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive native dispatch keeps non-Send execution outside the reader"
    )]
    fn incoming(
        &mut self,
        generation: Generation,
        request: Request,
        owner: Owner,
        cancellation: CancellationId,
        parent: Option<Request>,
        operation: Operation,
    ) -> Result<()> {
        self.authority.generation(generation)?;
        if let Some(parent) = parent
            && !self.authority.known_request(parent)
        {
            return Err(protocol("unknown causal parent"));
        }
        let mut candidate = self.authority.clone();
        if let Err(error) = self.admit(&mut candidate, request, owner, cancellation, &operation) {
            if error != PluginError::Retired {
                return Err(error);
            }
            self.reply(
                request,
                Outcome::Error {
                    message: error.to_string(),
                },
            )?;
            self.authority.host_high_water = request.id.0;
            self.authority.host_cancellations.insert([cancellation.0]);
            self.authority
                .host_calls
                .entry(owner)
                .or_default()
                .insert([request.id.0, cancellation.0]);
            return Ok(());
        }
        self.authority = candidate;
        self.authority.reclaim_leases();
        self.reap_callbacks();
        let runtime = self.runtime(owner);
        let token = if matches!(operation, Operation::Deactivate | Operation::Retire) {
            CancellationToken::new()
        } else {
            runtime.lifetime.child_token()
        };
        let context = Invocation::new(runtime.clone(), Some(request), token.clone());
        let future: LocalFuture<Result<CompletionValue>> = match operation {
            Operation::Bind { .. } => {
                Box::pin(async { Ok(CompletionValue::Outcome(Outcome::Bound)) })
            }
            Operation::Activate => {
                let hooks = self
                    .recorded
                    .objects
                    .values()
                    .filter_map(|object| match object {
                        Object::Activate {
                            owner: hook_owner,
                            body,
                        } if *hook_owner == owner => Some(body.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                Box::pin(async move {
                    for hook in hooks {
                        hook(runtime.clone()).await?;
                    }
                    Ok(CompletionValue::Outcome(Outcome::Activated))
                })
            }
            Operation::Deactivate | Operation::Retire => {
                self.fence(owner);
                let cleanup = self.cleanup_owner(owner);
                let retired = matches!(operation, Operation::Retire);
                Box::pin(async move {
                    cleanup.await?;
                    Ok(CompletionValue::Outcome(if retired {
                        Outcome::Retired
                    } else {
                        Outcome::Deactivated
                    }))
                })
            }
            Operation::Call {
                target: Target::Object { object },
                args,
                ..
            } => {
                let Some(Object::Method { body, .. }) = self.recorded.objects.get(&object) else {
                    return Err(protocol("missing admitted method"));
                };
                let future = body(context, args);
                Box::pin(async move { Ok(CompletionValue::Payload(future.await?)) })
            }
            Operation::Invoke {
                capability, args, ..
            } => {
                let body = self
                    .callbacks
                    .get(&capability.callback)
                    .ok_or_else(|| protocol("missing callback closure"))?
                    .body
                    .clone();
                let future = body(context, args);
                Box::pin(async move { Ok(CompletionValue::Payload(future.await?)) })
            }
            Operation::Release { .. } => {
                Box::pin(async { Ok(CompletionValue::Outcome(Outcome::Released)) })
            }
            Operation::DisposeResource { object } => {
                let cleanup = match self.recorded.objects.get(&object) {
                    Some(Object::Own { cleanup, .. }) => Some(cleanup.clone()),
                    _ => None,
                };
                let cleanup: LocalFuture<Result<()>> =
                    Box::pin(run_cleanups(cleanup.into_iter().collect()));
                let cleanup = cleanup.shared();
                let detached = cleanup.clone();
                self.running.push(Box::pin(async move {
                    // The request and owner cleanup join the stored result; cancellation must
                    // not stop polling the cleanup or turn its error into a connection failure.
                    let _ = detached.await;
                    Completion {
                        request: None,
                        result: Ok(CompletionValue::Outcome(Outcome::ResourceDisposed)),
                    }
                }));
                Box::pin(async move {
                    cleanup.await?;
                    Ok(CompletionValue::Outcome(Outcome::ResourceDisposed))
                })
            }
            Operation::ObservationStart {
                object,
                subscription,
                instances,
            } => {
                let unique = instances.iter().copied().collect::<BTreeSet<_>>();
                if unique.len() != instances.len() {
                    return Err(protocol("duplicate observed instance"));
                }
                self.observations
                    .insert(subscription, (owner, object, unique));
                self.observe_tasks(object, subscription, instances, &runtime)?;
                Box::pin(async { Ok(CompletionValue::Outcome(Outcome::ObservationReady)) })
            }
            Operation::Observed {
                subscription,
                event,
            } => {
                let (observation_owner, object, instances) = self
                    .observations
                    .get_mut(&subscription)
                    .ok_or_else(|| protocol("missing observation"))?;
                let object = *object;
                let observation_owner = *observation_owner;
                let (new, retired) = match event {
                    ObservationEvent::Spawned { instance } => {
                        if !instances.insert(instance) {
                            return Err(protocol("duplicate observed spawn"));
                        }
                        (vec![instance], Vec::new())
                    }
                    ObservationEvent::Closed { instance } => {
                        if !instances.remove(&instance) {
                            return Err(protocol("stale observed close"));
                        }
                        (Vec::new(), vec![instance])
                    }
                    ObservationEvent::Replaced { old, new } => {
                        if !instances.remove(&old) || !instances.insert(new) {
                            return Err(protocol("stale observed replacement"));
                        }
                        (vec![new], vec![old])
                    }
                    ObservationEvent::Unavailable => {
                        (Vec::new(), std::mem::take(instances).into_iter().collect())
                    }
                };
                for instance in retired {
                    self.retire_observation(observation_owner, subscription, instance);
                }
                self.observe_tasks(object, subscription, new, &runtime)?;
                Box::pin(async { Ok(CompletionValue::Outcome(Outcome::Observed)) })
            }
            Operation::ObservationClose { subscription } => {
                if let Some((owner, _, instances)) = self.observations.remove(&subscription) {
                    for instance in instances {
                        self.retire_observation(owner, subscription, instance);
                    }
                }
                Box::pin(async { Ok(CompletionValue::Outcome(Outcome::ObservationClosed)) })
            }
            _ => return Err(protocol("invalid admitted request")),
        };
        self.schedule(request, owner, token, future);
        Ok(())
    }
    fn observe_tasks(
        &mut self,
        object: ObjectId,
        subscription: SubscriptionId,
        instances: Vec<InstanceId>,
        runtime: &Runtime,
    ) -> Result<()> {
        let Some(Object::Observe { service, body, .. }) = self.recorded.objects.get(&object) else {
            return Err(protocol("missing observer"));
        };
        let service = service.clone();
        let body = body.clone();
        for instance in instances {
            let instance_owner = Owner::Observation {
                facet: runtime.owner.facet(),
                subscription,
                instance,
            };
            if self
                .authority
                .owners
                .insert(instance_owner, Life::Active)
                .is_some()
            {
                return Err(protocol("reused observed identity"));
            }
            self.authority
                .observed_contracts
                .insert(instance, (*service.contract).clone());
            let request = Request {
                issuer: Issuer::Child,
                id: RequestId(self.authority.fresh()?),
            };
            let runtime = self.runtime(instance_owner);
            let view = ServiceView {
                runtime: runtime.clone(),
                service: service.clone(),
                address: Address::Instance(instance),
            };
            let token = CancellationToken::new();
            let invocation = Invocation::new(runtime.clone(), None, token.clone());
            let future = body(runtime, view, invocation);
            self.schedule(
                request,
                instance_owner,
                token,
                Box::pin(async move {
                    future.await?;
                    Ok(CompletionValue::Outcome(Outcome::Observed))
                }),
            );
        }
        Ok(())
    }
    fn fence(&mut self, owner: Owner) {
        let affected = |candidate: Owner| self.authority.contains(owner, candidate);
        let cancellations = self
            .authority
            .pending
            .iter()
            .filter_map(|(request, pending)| affected(pending.owner).then_some(*request))
            .collect::<Vec<_>>();
        for (candidate, token) in &self.owner_tokens {
            if affected(*candidate) {
                token.cancel();
            }
        }
        for (request, task_owner) in &self.task_owners {
            if affected(*task_owner)
                && let Some(token) = self.tokens.get(request)
            {
                token.cancel();
            }
        }
        for (request, incoming) in &self.authority.incoming {
            if affected(incoming.owner)
                && incoming.cancelled
                && let Some(token) = self.tokens.get(request)
            {
                token.cancel();
            }
        }
        for (request, pending) in &self.authority.pending {
            if affected(pending.owner)
                && let Some(waiting) = self.waiting.get_mut(request)
            {
                for reply in waiting
                    .reply
                    .take()
                    .into_iter()
                    .chain(waiting.followers.drain(..))
                {
                    let _ = reply.send(Err(PluginError::Retired));
                }
            }
        }
        for replica in self
            .replicas
            .values()
            .filter(|replica| affected(replica.owner))
        {
            let _ = replica.delivery.try_send(Ok(RawDelivery::Unavailable));
        }
        self.replicas.retain(|_, replica| !affected(replica.owner));
        let sources = self
            .recorded
            .sources
            .iter()
            .filter_map(|(id, source)| {
                source
                    .bound()
                    .ok()
                    .filter(|(source_owner, _)| affected(*source_owner))
                    .map(|_| *id)
            })
            .collect::<Vec<_>>();
        for source in sources {
            self.recorded.sources.remove(&source);
            if let Some(queue) = self.deferred.remove(&source) {
                for command in queue {
                    let _ = command.reply.send(Err(PluginError::Retired));
                }
            }
        }
        for request in cancellations {
            if self.cancel_outgoing(request).is_err() {
                self.mailbox.failure.cancel();
            }
        }
        self.recorded.objects.retain(|_, object| {
            matches!(object, Object::Own { .. } | Object::Deactivate { .. })
                || !self.authority.contains(owner, object.owner())
        });
        for plan in &mut self.recorded.plans {
            if self
                .authority
                .contains(owner, Owner::Facet { facet: plan.facet })
            {
                plan.declarations.retain(|declaration| {
                    !matches!(
                        declaration,
                        Declaration::State { .. } | Declaration::LocalState { .. }
                    )
                });
            }
        }
    }
    fn retire_observation(
        &mut self,
        parent: Owner,
        subscription: SubscriptionId,
        instance: InstanceId,
    ) {
        let owner = Owner::Observation {
            facet: parent.facet(),
            subscription,
            instance,
        };
        self.authority.retire(owner);
        self.fence(owner);
        self.reap_callbacks();
        let cleanup = self.cleanup_owner(owner);
        self.running.push(Box::pin(async move {
            Completion {
                request: None,
                result: cleanup
                    .await
                    .map(|()| CompletionValue::Outcome(Outcome::ResourceDisposed)),
            }
        }));
    }
    fn completed(&mut self, completion: Completion) -> Result<()> {
        let Some(request) = completion.request else {
            self.orphan_cleanups.retain(CleanupSlot::pending);
            return completion.result.map(|_| ());
        };
        if self.authority.disposal == Some((request, false)) {
            return self.finish_disposal(request, completion.result);
        }
        self.tokens.remove(&request);
        self.task_owners.remove(&request);
        let Some(incoming) = self.authority.incoming.get(&request).cloned() else {
            if request.issuer == Issuer::Child {
                return match completion.result {
                    Err(PluginError::Cancelled | PluginError::Retired) => Ok(()),
                    result => result.map(|_| ()),
                };
            }
            return Err(protocol("unknown user completion"));
        };
        let mut candidate = self.authority.clone();
        let mut bodies = Vec::new();
        let mut outcome = if incoming.cancelled {
            Outcome::Cancelled
        } else {
            match completion.result {
                Ok(CompletionValue::Outcome(outcome)) => outcome,
                Ok(CompletionValue::Payload(pending)) => {
                    match self.result_payload(&mut candidate, &incoming, pending, &mut bodies) {
                        Ok(outcome) => outcome,
                        Err(error) => {
                            candidate = self.authority.clone();
                            bodies.clear();
                            Outcome::Error {
                                message: error.to_string(),
                            }
                        }
                    }
                }
                Err(PluginError::Cancelled) => Outcome::Cancelled,
                Err(error) => Outcome::Error {
                    message: error.to_string(),
                },
            }
        };
        if !incoming.operation.accepts(&outcome) {
            return Err(protocol("wrong user completion kind"));
        }
        if let Err(error) = wire::encode(&Message::Reply {
            generation: self.generation()?,
            request,
            outcome: outcome.clone(),
        }) {
            candidate = self.authority.clone();
            bodies.clear();
            outcome = Outcome::Error {
                message: error.to_string(),
            };
        }
        match (&incoming.operation, &outcome) {
            (RequestMeta::Activate, Outcome::Activated) => {
                candidate.owners.insert(incoming.owner, Life::Active);
            }
            (RequestMeta::Activate | RequestMeta::Deactivate | RequestMeta::Retire, _) => {
                candidate.retire(incoming.owner);
            }
            _ => {}
        }
        candidate.incoming.remove(&request);
        self.reply(request, outcome)?;
        self.authority = candidate;
        self.callbacks.extend(bodies);
        self.reap_callbacks();
        if matches!(incoming.operation, RequestMeta::Activate)
            && self.authority.owners.get(&incoming.owner) == Some(&Life::Retired)
        {
            self.fence(incoming.owner);
            let cleanup = self.cleanup_owner(incoming.owner);
            self.running.push(Box::pin(async move {
                Completion {
                    request: None,
                    result: cleanup
                        .await
                        .map(|()| CompletionValue::Outcome(Outcome::ResourceDisposed)),
                }
            }));
        }
        Ok(())
    }

    fn result_payload(
        &self,
        candidate: &mut Authority,
        incoming: &Incoming,
        pending: Pending,
        bodies: &mut Vec<(CallbackId, Rc<LocalCallback>)>,
    ) -> Result<Outcome> {
        let mut offers = Vec::new();
        let payload = self.pack(candidate, incoming.owner, pending, &mut offers, bodies)?;
        let layout = incoming
            .result
            .as_ref()
            .ok_or_else(|| protocol("missing result layout"))?;
        Self::offered_payload(
            candidate,
            incoming.owner,
            &payload,
            layout,
            &offers,
            Issuer::Child,
        )?;
        Ok(Outcome::Value { payload, offers })
    }

    fn finish_disposal(&mut self, request: Request, result: Result<CompletionValue>) -> Result<()> {
        let outcome = match result {
            Ok(_) => Outcome::Disposed,
            Err(error) => Outcome::Error {
                message: error.to_string(),
            },
        };
        self.reply(request, outcome)?;
        self.authority.disposal = Some((request, true));
        Ok(())
    }

    fn cleanup_owner(&mut self, owner: Owner) -> LocalFuture<Result<()>> {
        let mut owners = self
            .authority
            .owners
            .keys()
            .copied()
            .filter(|candidate| self.authority.contains(owner, *candidate))
            .collect::<Vec<_>>();
        owners.sort_unstable_by(|left, right| right.cmp(left));
        let mut runs = Vec::new();
        for owner in owners {
            let run = self.cleanup_runs.entry(owner).or_insert_with(|| {
                let cleanups = self.recorded.cleanup(Some(owner));
                let future: LocalFuture<Result<()>> = Box::pin(run_cleanups(cleanups));
                future.shared()
            });
            runs.push(run.clone());
        }
        Box::pin(async move {
            tokio::time::timeout(CLEANUP_GRACE, async move {
                let mut errors = Vec::new();
                for run in runs {
                    if let Err(error) = run.await {
                        cleanup_error(&mut errors, &error);
                    }
                }
                if errors.is_empty() {
                    Ok(())
                } else {
                    Err(PluginError::Remote(errors.join("; ")))
                }
            })
            .await
            .map_err(|_| PluginError::Remote("plugin cleanup grace expired".into()))?
        })
    }

    fn dispose(&mut self, generation: Generation, request: Request) -> Result<()> {
        self.authority.generation(generation)?;
        if request.issuer != Issuer::Host
            || request.id.0 <= self.authority.host_high_water
            || self.authority.disposed
        {
            return Err(protocol("invalid or duplicate disposal"));
        }
        self.authority.host_high_water = request.id.0;
        self.authority.disposed = true;
        self.authority.disposal = Some((request, false));
        let owners = self.authority.owners.keys().copied().collect::<Vec<_>>();
        for owner in owners {
            self.authority.retire(owner);
            self.fence(owner);
        }
        #[expect(
            clippy::needless_collect,
            reason = "end the plan borrow before creating shared owner cleanup futures"
        )]
        let owners = self
            .recorded
            .plans
            .iter()
            .rev()
            .map(|plan| Owner::Facet { facet: plan.facet })
            .collect::<Vec<_>>();
        let cleanups = owners
            .into_iter()
            .map(|owner| self.cleanup_owner(owner))
            .collect::<Vec<_>>();
        self.running.push(Box::pin(async move {
            let result = tokio::time::timeout(CLEANUP_GRACE, async move {
                let mut errors = Vec::new();
                for cleanup in cleanups {
                    if let Err(error) = cleanup.await {
                        cleanup_error(&mut errors, &error);
                    }
                }
                if errors.is_empty() {
                    Ok(CompletionValue::Outcome(Outcome::Disposed))
                } else {
                    Err(PluginError::Remote(errors.join("; ")))
                }
            })
            .await
            .unwrap_or_else(|_| Err(PluginError::Remote("plugin cleanup grace expired".into())));
            Completion {
                request: Some(request),
                result,
            }
        }));
        Ok(())
    }

    fn reap_callbacks(&mut self) {
        self.callbacks.retain(|id, _| {
            self.authority.leases.values().any(|lease| {
                lease.state == LeaseState::Live
                    && lease.capability.issuer == Issuer::Child
                    && lease.capability.callback == *id
            })
        });
    }
    fn command(&mut self, command: Command) -> Result<()> {
        let reply = command.reply.clone();
        match self.perform_command(command) {
            Ok(()) => Ok(()),
            Err(error) => {
                let terminal = matches!(
                    error,
                    PluginError::Protocol(_) | PluginError::Limit | PluginError::ConnectionLost
                );
                let _ = reply.send(Err(error.clone()));
                if terminal { Err(error) } else { Ok(()) }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "typed commands are committed with their exact wire request and retained effects"
    )]
    fn perform_command(&mut self, command: Command) -> Result<()> {
        if let Some(index) = self
            .abandoned
            .iter()
            .position(|ticket| Rc::ptr_eq(ticket, &command.ticket))
        {
            self.abandoned.swap_remove(index);
            if let Action::Own(cleanup) = command.action {
                self.detached_cleanup(cleanup)?;
            }
            let _ = command.reply.send(Err(PluginError::Cancelled));
            return Ok(());
        }
        if let Err(error) = self.authority.live(command.owner) {
            if let Action::Own(cleanup) = command.action {
                self.detached_cleanup(cleanup)?;
            }
            let _ = command.reply.send(Err(error));
            return Ok(());
        }
        if let Action::Wire(
            operation @ (Operation::Release { .. }
            | Operation::CloseInstance { .. }
            | Operation::Unsubscribe { .. }),
        ) = &command.action
            && let Some(request) = self
                .authority
                .pending
                .iter()
                .find_map(|(request, pending)| {
                    (pending.owner == command.owner
                        && pending.operation == RequestMeta::from(operation))
                    .then_some(*request)
                })
        {
            let waiting = self
                .waiting
                .get_mut(&request)
                .ok_or_else(|| protocol("missing shared release continuation"))?;
            if waiting.followers.len() >= wire::LIMIT {
                return Err(PluginError::Limit);
            }
            waiting.followers.push(command.reply);
            return Ok(());
        }
        if command
            .context
            .as_ref()
            .is_some_and(|context| context.cancellation().is_cancelled())
        {
            let _ = command.reply.send(Err(PluginError::Cancelled));
            return Ok(());
        }
        if let Action::Publish { source, .. } = &command.action {
            let (_, id) = source.bound()?;
            if !self
                .recorded
                .sources
                .get(&id)
                .is_some_and(|known| Rc::ptr_eq(&known.0, &source.0))
            {
                return Err(invalid("producer belongs to another conversation"));
            }
            let source = id;
            if self.authority.pending.values().any(|pending| {
                matches!(pending.operation,
                RequestMeta::Publish { source: pending_source, .. } if pending_source == source)
            }) {
                let queue = self.deferred.entry(source).or_default();
                if queue.len() >= wire::LIMIT {
                    return Err(PluginError::Limit);
                }
                queue.push_back(command);
                return Ok(());
            }
        }
        if matches!(command.action, Action::CheckLive) {
            let _ = command.reply.send(Ok(Answer::Wire(Outcome::Owned)));
            return Ok(());
        }
        let mut candidate = self.authority.clone();
        if candidate.pending.len() >= wire::LIMIT {
            return Err(PluginError::Limit);
        }
        let request = Request {
            issuer: Issuer::Child,
            id: RequestId(candidate.fresh()?),
        };
        let cancellation = CancellationId(candidate.fresh()?);
        let mut result_layout = None;
        let mut effect = Effect::None;
        let mut bodies = Vec::new();
        let operation = match command.action {
            Action::CheckLive => return Err(protocol("unexpected live check")),
            Action::Wire(operation) => {
                match &operation {
                    Operation::Release { capability } => {
                        if capability.issuer != Issuer::Host {
                            return Err(protocol("unknown imported lease"));
                        }
                        if candidate.released(command.owner, capability) {
                            let _ = command.reply.send(Ok(Answer::Wire(Outcome::Released)));
                            return Ok(());
                        }
                        let lease = candidate
                            .leases
                            .get_mut(&(capability.issuer, capability.lease))
                            .filter(|lease| {
                                lease.owner == command.owner
                                    && lease.capability == *capability
                                    && capability.issuer == Issuer::Host
                            })
                            .ok_or_else(|| protocol("unknown imported lease"))?;
                        if lease.state == LeaseState::Released {
                            let _ = command.reply.send(Ok(Answer::Wire(Outcome::Released)));
                            return Ok(());
                        }
                        lease.state = LeaseState::Releasing;
                    }
                    Operation::CloseInstance { instance, lease } => {
                        let instance = candidate
                            .instances
                            .get(instance)
                            .filter(|instance| {
                                instance.owner == command.owner && instance.lease == *lease
                            })
                            .ok_or_else(|| protocol("foreign exact instance close"))?;
                        if !instance.live {
                            let _ = command
                                .reply
                                .send(Ok(Answer::Wire(Outcome::InstanceClosed)));
                            return Ok(());
                        }
                    }
                    Operation::Unsubscribe { subscription } => {
                        if self
                            .replicas
                            .get(subscription)
                            .is_none_or(|replica| replica.owner != command.owner)
                        {
                            let _ = command.reply.send(Ok(Answer::Wire(Outcome::Unsubscribed)));
                            return Ok(());
                        }
                    }
                    _ => return Err(protocol("invalid internal wire command")),
                }
                operation
            }
            Action::Call {
                target,
                args,
                args_layout,
                result,
            } => {
                self.check_target(&candidate, command.owner, &target, false)?;
                let mut offers = Vec::new();
                let args = self.pack(
                    &mut candidate,
                    command.owner,
                    args,
                    &mut offers,
                    &mut bodies,
                )?;
                Self::offered_payload(
                    &mut candidate,
                    command.owner,
                    &args,
                    &args_layout,
                    &offers,
                    Issuer::Child,
                )?;
                result_layout = Some(result);
                Operation::Call {
                    target,
                    args,
                    offers,
                }
            }
            Action::Invoke {
                capability,
                args,
                args_layout,
                result,
            } => {
                candidate
                    .leases
                    .get(&(capability.issuer, capability.lease))
                    .filter(|lease| {
                        lease.state == LeaseState::Live
                            && lease.owner == command.owner
                            && lease.capability == capability
                            && capability.issuer == Issuer::Host
                            && lease.args == args_layout
                            && lease.result == result
                    })
                    .ok_or(PluginError::Retired)?;
                let mut offers = Vec::new();
                let args = self.pack(
                    &mut candidate,
                    command.owner,
                    args,
                    &mut offers,
                    &mut bodies,
                )?;
                Self::offered_payload(
                    &mut candidate,
                    command.owner,
                    &args,
                    &args_layout,
                    &offers,
                    Issuer::Child,
                )?;
                result_layout = Some(result);
                Operation::Invoke {
                    capability,
                    args,
                    offers,
                }
            }
            Action::CreateSource(source) => {
                let id = SourceId(candidate.fresh()?);
                let snapshot = source.snapshot()?;
                candidate
                    .sources
                    .insert(id, (command.owner, snapshot.sequence, false));
                effect = Effect::Source(source);
                Operation::CreateState {
                    source: id,
                    snapshot,
                }
            }
            Action::Publish { source, edit } => {
                let (owner, id) = source.bound()?;
                if !self
                    .recorded
                    .sources
                    .get(&id)
                    .is_some_and(|recorded| Rc::ptr_eq(&recorded.0, &source.0))
                {
                    return Err(invalid("producer belongs to another conversation"));
                }
                let (_, sequence, _) = candidate
                    .sources
                    .get(&id)
                    .filter(|(owner, _, live)| *owner == command.owner && *live)
                    .copied()
                    .ok_or(PluginError::Retired)?;
                if owner != command.owner {
                    return Err(PluginError::Retired);
                }
                let prepared = edit(&source.0.borrow().tracker)?;
                let mut data = source.0.borrow_mut();
                prepared
                    .replay(&mut data.tracker)
                    .map_err(|error| protocol(format!("validated state replay failed: {error}")))?;
                let ops = encode_ops(data.tracker.flush())?;
                if ops.is_empty() {
                    let _ = command.reply.send(Ok(Answer::Wire(Outcome::Publication {
                        accepted_sequence: sequence,
                        delivery: DeliveryOutcome::Delivered,
                    })));
                    return Ok(());
                }
                let sequence = sequence.checked_add(1).ok_or(PluginError::Limit)?;
                effect = Effect::Publish(id);
                Operation::Publish {
                    source: id,
                    sequence,
                    ops,
                }
            }
            Action::Own(cleanup) => {
                self.recorded.next = self.recorded.next.max(candidate.next);
                let object = self.recorded.object(Object::Own {
                    owner: command.owner,
                    cleanup: cleanup_slot(cleanup),
                })?;
                candidate.next = candidate.next.max(self.recorded.next);
                effect = Effect::Own(object);
                Operation::Own { object }
            }
            Action::Spawn {
                spawner,
                implementation,
                key,
            } => {
                if !candidate.spawners.contains(&(spawner.owner, spawner.slot)) {
                    let _ = command.reply.send(Err(PluginError::Retired));
                    return Ok(());
                }
                if candidate.instances.values().any(|instance| instance.live && instance.slot == spawner.slot && instance.key == key)
                    || candidate.pending.values().any(|pending| matches!(&pending.operation,
                        RequestMeta::Spawn { slot, key: old_key } if *slot == spawner.slot && *old_key == key)) {
                    let _ = command.reply.send(Err(invalid("duplicate keyed instance"))); return Ok(());
                }
                self.recorded.next = self.recorded.next.max(candidate.next);
                let members = self
                    .recorded
                    .implementation(command.owner, implementation)?;
                candidate.next = candidate.next.max(self.recorded.next);
                let objects = members
                    .iter()
                    .filter_map(|binding| match binding {
                        Binding::Method { object, .. } | Binding::Local { object, .. } => {
                            Some(*object)
                        }
                        Binding::State { .. } => None,
                    })
                    .collect::<Vec<_>>();
                candidate.pending_objects.extend(objects.iter().copied());
                effect = Effect::Spawn {
                    objects,
                    slot: spawner.slot,
                    key: key.clone(),
                };
                Operation::Spawn {
                    slot: spawner.slot,
                    key,
                    members,
                }
            }
            Action::Subscribe { target, delivery } => {
                self.check_target(&candidate, command.owner, &target, true)?;
                let id = SubscriptionId(candidate.fresh()?);
                effect = Effect::Subscribe { id, delivery };
                Operation::Subscribe {
                    target,
                    subscription: id,
                }
            }
            Action::Resolve { slot, member } => {
                let contract = &self
                    .recorded
                    .slots
                    .get(&slot)
                    .filter(|(owner, _)| owner.facet() == command.owner.facet())
                    .ok_or_else(|| protocol("foreign local requirement"))?
                    .1;
                if !candidate.uses.contains(&(
                    Owner::Facet {
                        facet: command.owner.facet(),
                    },
                    slot,
                )) || !contract.local
                    || !contract
                        .members
                        .iter()
                        .any(|item| matches!(item, Member::Local { name } if *name == member))
                {
                    return Err(protocol("undeclared local member"));
                }
                effect = Effect::Resolve {
                    slot,
                    member: member.clone(),
                };
                Operation::ResolveLocal { slot, member }
            }
        };
        let parent = command.context.as_ref().and_then(|context| context.request);
        self.enqueue(&Message::Request {
            generation: self.generation()?,
            request,
            owner: command.owner,
            cancellation,
            parent,
            operation: operation.clone(),
        })
        .map_err(|error| protocol(error.to_string()))?;
        candidate.pending.insert(
            request,
            PendingMeta {
                owner: command.owner,
                cancellation,
                operation: RequestMeta::from(&operation),
                result: result_layout,
                cancelled: false,
                parent,
                cancel_acknowledged: false,
                cancel_sent: false,
            },
        );
        candidate.child_requests.insert([request.id.0]);
        self.authority = candidate;
        self.callbacks.extend(bodies);
        self.waiting.insert(
            request,
            Waiting {
                ticket: command.ticket,
                reply: Some(command.reply),
                effect,
                followers: Vec::new(),
            },
        );
        Ok(())
    }
    fn detached_cleanup(&mut self, cleanup: Cleanup) -> Result<()> {
        let cleanup = cleanup_slot(cleanup);
        self.orphan_cleanups.retain(CleanupSlot::pending);
        self.orphan_cleanups.push(cleanup.clone());
        if self.orphan_cleanups.len() > wire::LIMIT {
            return Err(PluginError::Limit);
        }
        let cleanups = vec![cleanup];
        self.running.push(Box::pin(async move {
            Completion {
                request: None,
                result: run_cleanups(cleanups)
                    .await
                    .map(|()| CompletionValue::Outcome(Outcome::ResourceDisposed)),
            }
        }));
        Ok(())
    }
}

impl Conversation {
    #[expect(
        clippy::too_many_lines,
        reason = "reply validation and exact pending resource commitment form one transaction"
    )]
    fn peer_reply(
        &mut self,
        generation: Generation,
        request: Request,
        outcome: Outcome,
    ) -> Result<()> {
        self.authority.generation(generation)?;
        let pending = self
            .authority
            .pending
            .get(&request)
            .cloned()
            .ok_or_else(|| protocol("unknown or duplicate reply"))?;
        if !pending.operation.accepts(&outcome) {
            return Err(protocol("wrong correlated reply kind"));
        }
        let mut candidate = self.authority.clone();
        if let Outcome::Value { payload, offers } = &outcome {
            let layout = pending
                .result
                .as_ref()
                .ok_or_else(|| protocol("missing outgoing result layout"))?;
            let mut validation = candidate.clone();
            Self::offered_payload(
                &mut validation,
                pending.owner,
                payload,
                layout,
                offers,
                Issuer::Host,
            )?;
            if candidate.live(pending.owner).is_ok() {
                candidate = validation;
            }
        }
        match (&pending.operation, &outcome) {
            (RequestMeta::Release(capability), Outcome::Released) => {
                candidate
                    .leases
                    .get_mut(&(capability.issuer, capability.lease))
                    .ok_or_else(|| protocol("unknown release acknowledgement"))?
                    .state = LeaseState::Released;
            }
            (RequestMeta::Release(capability), Outcome::Error { .. } | Outcome::Cancelled) => {
                candidate
                    .leases
                    .get_mut(&(capability.issuer, capability.lease))
                    .ok_or_else(|| protocol("unknown failed release"))?
                    .state = LeaseState::NeedsCleanup;
            }
            (
                RequestMeta::Publish {
                    source, sequence, ..
                },
                Outcome::Publication {
                    accepted_sequence, ..
                },
            ) => {
                if sequence != accepted_sequence {
                    return Err(protocol("publication acknowledgement sequence mismatch"));
                }
                candidate
                    .sources
                    .get_mut(source)
                    .ok_or_else(|| protocol("unknown producer acknowledgement"))?
                    .1 = *sequence;
            }
            (
                RequestMeta::Publish { source, .. },
                Outcome::PublicationRejected { .. } | Outcome::Error { .. } | Outcome::Cancelled,
            ) => {
                candidate
                    .sources
                    .get_mut(source)
                    .ok_or_else(|| protocol("unknown rejected producer"))?
                    .2 = false;
            }
            (RequestMeta::CloseInstance { instance, .. }, Outcome::InstanceClosed) => {
                candidate
                    .instances
                    .get_mut(instance)
                    .ok_or_else(|| protocol("unknown closed instance"))?
                    .live = false;
                candidate.retire(Owner::Instance {
                    facet: pending.owner.facet(),
                    instance: *instance,
                });
            }
            _ => {}
        }
        let waiting = self
            .waiting
            .remove(&request)
            .ok_or_else(|| protocol("missing pending continuation"))?;
        let mut answer = None;
        let failed = matches!(outcome, Outcome::Error { .. } | Outcome::Cancelled);
        match waiting.effect {
            Effect::None => {}
            Effect::Source(source) => {
                if let (
                    RequestMeta::CreateState {
                        source: id,
                        sequence,
                    },
                    Outcome::StateCreated,
                ) = (&pending.operation, &outcome)
                    && candidate.live(pending.owner).is_ok()
                {
                    candidate
                        .sources
                        .insert(*id, (pending.owner, *sequence, true));
                    source.attach(pending.owner, *id)?;
                    self.recorded.sources.insert(*id, source);
                }
            }
            Effect::Publish(source) => {
                if let Some((_, sequence, _)) = candidate.sources.get(&source)
                    && let Some(source) = self.recorded.sources.get(&source)
                {
                    source.0.borrow_mut().sequence = *sequence;
                }
            }
            Effect::Own(object) => {
                if matches!(outcome, Outcome::Owned) && candidate.live(pending.owner).is_ok() {
                    candidate.resources.insert(object);
                }
                if failed
                    && let Some(Object::Own { cleanup, .. }) = self.recorded.objects.get(&object)
                {
                    let cleanup = cleanup.clone();
                    self.running.push(Box::pin(async move {
                        Completion {
                            request: None,
                            result: run_cleanups(vec![cleanup])
                                .await
                                .map(|()| CompletionValue::Outcome(Outcome::ResourceDisposed)),
                        }
                    }));
                }
            }
            Effect::Spawn { objects, slot, key } => {
                for object in &objects {
                    candidate.pending_objects.remove(object);
                }
                if let Outcome::Spawned { instance, lease } = &outcome {
                    if candidate.instances.contains_key(instance)
                        || candidate.observed_contracts.contains_key(instance)
                        || candidate
                            .instances
                            .values()
                            .any(|candidate| candidate.lease == *lease)
                    {
                        return Err(protocol("reused exact instance or lease"));
                    }
                    let owner = Owner::Instance {
                        facet: pending.owner.facet(),
                        instance: *instance,
                    };
                    let live = candidate.live(pending.owner).is_ok();
                    candidate.instances.insert(
                        *instance,
                        Instance {
                            owner: pending.owner,
                            slot,
                            key: if live { key } else { String::new() },
                            lease: *lease,
                            live,
                        },
                    );
                    candidate
                        .owners
                        .insert(owner, if live { Life::Active } else { Life::Retired });
                    for object in objects {
                        if !live {
                            self.recorded.objects.remove(&object);
                            continue;
                        }
                        if let Some(object) = self.recorded.objects.get_mut(&object) {
                            match object {
                                Object::Method {
                                    owner: object_owner,
                                    ..
                                }
                                | Object::Local {
                                    owner: object_owner,
                                    ..
                                } => *object_owner = owner,
                                _ => return Err(protocol("invalid pending spawn object")),
                            }
                        }
                    }
                } else {
                    for object in objects {
                        self.recorded.objects.remove(&object);
                    }
                }
            }
            Effect::Subscribe { id, delivery } => {
                if let Outcome::Snapshot {
                    subscription,
                    origin,
                    snapshot,
                } = &outcome
                {
                    if id != *subscription {
                        return Err(protocol("snapshot subscription mismatch"));
                    }
                    let RequestMeta::Subscribe { target, .. } = &pending.operation else {
                        return Err(protocol("missing subscription target"));
                    };
                    let instance = match target {
                        Target::Instance { instance, .. } => Some(*instance),
                        Target::Service { .. } => None,
                        Target::Object { .. } => {
                            return Err(protocol("invalid state subscription target"));
                        }
                    };
                    if origin.instance != instance
                        || candidate
                            .remote_sources
                            .get(&origin.source)
                            .is_some_and(|known| *known != origin.instance)
                    {
                        return Err(protocol("state snapshot producer or instance mismatch"));
                    }
                    candidate
                        .remote_sources
                        .insert(origin.source, origin.instance);
                    let value = pi_chord::delta::apply(None, decode_ops(snapshot.ops.clone())?)
                        .map_err(super::codec)?;
                    if !delivery.is_closed() {
                        delivery
                            .try_send(Ok(RawDelivery::Hydrate(from_chord(&value)?)))
                            .map_err(|_| PluginError::Limit)?;
                    }
                    self.enqueue(&Message::SnapshotAck {
                        generation,
                        subscription: id,
                        sequence: snapshot.sequence,
                    })?;
                    if candidate.live(pending.owner).is_ok() {
                        self.replicas.insert(
                            id,
                            Replica {
                                owner: pending.owner,
                                target: target.clone(),
                                sequence: snapshot.sequence,
                                value: Some(value),
                                delivery,
                                origin: *origin,
                            },
                        );
                    }
                }
            }
            Effect::Resolve { slot, member } => {
                if let Outcome::Local { provider, object } = &outcome {
                    let contract = &self
                        .recorded
                        .slots
                        .get(&slot)
                        .ok_or_else(|| protocol("missing local requirement"))?
                        .1;
                    let valid = self.recorded.plans.iter().filter(|plan| Owner::Facet { facet: plan.facet } == *provider)
                        .flat_map(|plan| &plan.declarations).any(|declaration| matches!(declaration,
                            Declaration::Provide { contract: provided, members } if provided == contract
                                && members.iter().any(|binding| matches!(binding,
                                    Binding::Local { member: provided_member, object: provided_object }
                                        if *provided_member == member && *provided_object == *object))));
                    if !valid {
                        return Err(protocol(
                            "host-selected object does not implement the required member",
                        ));
                    }
                    if !pending.cancelled && candidate.live(pending.owner).is_ok() {
                        candidate.live(*provider)?;
                        let Some(Object::Local { owner, value }) =
                            self.recorded.objects.get(object)
                        else {
                            return Err(protocol(
                                "local route does not select an actual child object",
                            ));
                        };
                        if *owner != *provider {
                            return Err(protocol("local route provider mismatch"));
                        }
                        answer = Some(Answer::Local(value.clone()));
                    }
                }
            }
        }
        if let (RequestMeta::Unsubscribe { subscription }, Outcome::Unsubscribed) =
            (&pending.operation, &outcome)
        {
            self.replicas.remove(subscription);
        }
        candidate.pending.remove(&request);
        candidate.reclaim_leases();
        if pending.cancel_sent && !pending.cancel_acknowledged {
            if candidate.cancelling_terminals.len() >= wire::LIMIT {
                return Err(PluginError::Limit);
            }
            candidate.cancelling_terminals.insert(request);
        }
        self.authority = candidate;
        self.reap_callbacks();
        if pending.cancelled && self.authority.live(pending.owner).is_ok() {
            match &outcome {
                Outcome::Value { offers, .. } => {
                    for offer in offers {
                        self.background_command(
                            pending.owner,
                            Operation::Release {
                                capability: offer.capability.clone(),
                            },
                        )?;
                    }
                }
                Outcome::Spawned { instance, lease } => self.background_command(
                    pending.owner,
                    Operation::CloseInstance {
                        instance: *instance,
                        lease: *lease,
                    },
                )?,
                _ => {}
            }
        }
        if let Outcome::Snapshot { subscription, .. } = &outcome
            && self
                .replicas
                .get(subscription)
                .is_some_and(|replica| replica.delivery.is_closed())
        {
            self.background_command(
                pending.owner,
                Operation::Unsubscribe {
                    subscription: *subscription,
                },
            )?;
        }
        if let (RequestMeta::CloseInstance { instance, .. }, Outcome::InstanceClosed) =
            (&pending.operation, &outcome)
        {
            let owner = Owner::Instance {
                facet: pending.owner.facet(),
                instance: *instance,
            };
            self.fence(owner);
            let cleanup = self.cleanup_owner(owner);
            self.running.push(Box::pin(async move {
                Completion {
                    request: None,
                    result: cleanup
                        .await
                        .map(|()| CompletionValue::Outcome(Outcome::ResourceDisposed)),
                }
            }));
        }
        let result = if pending.cancelled {
            Err(PluginError::Cancelled)
        } else {
            Ok(answer.unwrap_or(Answer::Wire(outcome)))
        };
        if !pending.cancelled
            && waiting.reply.is_some()
            && let Ok(Answer::Wire(outcome)) = &result
        {
            self.track_receipt(request, pending.owner, &waiting.ticket, outcome)?;
        }
        for reply in waiting.followers {
            let _ = reply.send(result.clone());
        }
        if let Some(reply) = waiting.reply {
            let _ = reply.send(result);
        }
        if let RequestMeta::Publish { source, .. } = pending.operation {
            let live = self
                .authority
                .sources
                .get(&source)
                .is_some_and(|(_, _, live)| *live);
            if live {
                while !self.authority.pending.values().any(|pending| matches!(pending.operation, RequestMeta::Publish { source: current, .. } if current == source)) {
                    let Some(command) = self.deferred.get_mut(&source).and_then(VecDeque::pop_front) else { break; };
                    self.command(command)?;
                }
            } else {
                for command in self.deferred.remove(&source).into_iter().flatten() {
                    let _ = command.reply.send(Err(PluginError::Retired));
                }
            }
        }
        Ok(())
    }

    fn track_receipt(
        &mut self,
        request: Request,
        owner: Owner,
        ticket: &Rc<()>,
        outcome: &Outcome,
    ) -> Result<()> {
        let cleanup: Vec<ReceiptCleanup> = match outcome {
            Outcome::Value { offers, .. } => offers
                .iter()
                .map(|offer| ReceiptCleanup::Callback(offer.capability.clone()))
                .collect(),
            Outcome::Snapshot { subscription, .. } => {
                vec![ReceiptCleanup::Subscription(*subscription)]
            }
            Outcome::Spawned { instance, lease } => {
                vec![ReceiptCleanup::Instance(*instance, *lease)]
            }
            _ => return Ok(()),
        };
        if cleanup.is_empty() {
            return Ok(());
        }
        self.unreceived
            .retain(|_, receipt| receipt.ticket.strong_count() > 0);
        if self.unreceived.len() >= wire::LIMIT {
            return Err(PluginError::Limit);
        }
        self.unreceived.insert(
            request,
            Unreceived {
                ticket: Rc::downgrade(ticket),
                owner,
                cleanup,
            },
        );
        Ok(())
    }
    fn delta(
        &mut self,
        generation: Generation,
        owner: Owner,
        subscription: SubscriptionId,
        origin: StateOrigin,
        snapshot: Snapshot,
    ) -> Result<()> {
        self.authority.generation(generation)?;
        self.authority.live(owner)?;
        let replica = self
            .replicas
            .get_mut(&subscription)
            .filter(|replica| replica.owner == owner)
            .ok_or_else(|| protocol("unknown or cross-owner subscription"))?;
        if replica.origin != origin {
            return Err(protocol("state delta changed producer or instance"));
        }
        if let Target::Instance { instance, .. } = replica.target {
            Self::instance_live(&self.authority, owner, instance)?;
        }
        if replica.sequence.checked_add(1) != Some(snapshot.sequence) {
            replica.value = None;
            let _ = replica.delivery.try_send(Err(protocol(
                "state sequence gap or duplicate; replica cleared",
            )));
            return Err(protocol("state sequence gap or duplicate"));
        }
        let value = pi_chord::delta::apply(replica.value.clone(), decode_ops(snapshot.ops)?)
            .map_err(super::codec)?;
        replica
            .delivery
            .try_send(Ok(RawDelivery::Update(from_chord(&value)?)))
            .map_err(|_| PluginError::Limit)?;
        replica.value = Some(value);
        replica.sequence = snapshot.sequence;
        self.enqueue(&Message::DeltaAck {
            generation,
            subscription,
            sequence: snapshot.sequence,
            delivery: DeliveryOutcome::Delivered,
        })
    }
    fn unavailable(
        &mut self,
        generation: Generation,
        owner: Owner,
        subscription: SubscriptionId,
        origin: StateOrigin,
    ) -> Result<()> {
        self.authority.generation(generation)?;
        let replica = self
            .replicas
            .get(&subscription)
            .filter(|replica| replica.owner == owner && replica.origin == origin)
            .ok_or_else(|| protocol("unknown, cross-owner, or stale unavailable source"))?;
        if !replica.delivery.is_closed() {
            replica
                .delivery
                .try_send(Ok(RawDelivery::Unavailable))
                .map_err(|_| PluginError::Limit)?;
        }
        self.enqueue(&Message::UnavailableAck {
            generation,
            subscription,
            origin,
        })?;
        self.replicas.remove(&subscription);
        Ok(())
    }

    fn cancel(
        &mut self,
        generation: Generation,
        request: Request,
        owner: Owner,
        cancellation: CancellationId,
    ) -> Result<()> {
        self.authority.generation(generation)?;
        if request.issuer != Issuer::Host
            || !self
                .authority
                .host_calls
                .get(&owner)
                .is_some_and(|calls| calls.contains([request.id.0, cancellation.0]))
        {
            return Err(protocol("unknown or foreign cancellation"));
        }
        let settled = !self.authority.incoming.contains_key(&request);
        if let Some(incoming) = self.authority.incoming.get_mut(&request) {
            incoming.cancelled = true;
            if let Some(token) = self.tokens.get(&request) {
                token.cancel();
            }
        }
        self.enqueue(&Message::CancelAck {
            generation,
            request,
            settled,
        })?;
        let children = self
            .authority
            .pending
            .iter()
            .filter_map(|(child, pending)| (pending.parent == Some(request)).then_some(*child))
            .collect::<Vec<_>>();
        for child in children {
            self.cancel_outgoing(child)?;
        }
        Ok(())
    }
    fn cancel_outgoing(&mut self, request: Request) -> Result<()> {
        let Some(pending) = self.authority.pending.get_mut(&request) else {
            return Ok(());
        };
        if pending.cancel_sent {
            return Ok(());
        }
        pending.cancelled = true;
        pending.cancel_sent = true;
        let owner = pending.owner;
        let cancellation = pending.cancellation;
        self.enqueue(&Message::Cancel {
            generation: self.generation()?,
            request,
            owner,
            cancellation,
        })
    }

    fn acknowledge_cancel(&mut self, generation: Generation, request: Request) -> Result<()> {
        self.authority.generation(generation)?;
        if let Some(pending) = self.authority.pending.get_mut(&request) {
            if !pending.cancel_sent || pending.cancel_acknowledged {
                return Err(protocol("unsolicited or duplicate cancel acknowledgement"));
            }
            pending.cancel_acknowledged = true;
        } else if !self.authority.cancelling_terminals.remove(&request) {
            return Err(protocol("unknown cancel acknowledgement"));
        }
        Ok(())
    }
    fn control(&mut self, control: Control) -> Result<()> {
        match control {
            Control::Abandon(ticket) => {
                let request = self.waiting.iter().find_map(|(request, waiting)| {
                    Rc::ptr_eq(&ticket, &waiting.ticket).then_some(*request)
                });
                if let Some(request) = request {
                    self.cancel_outgoing(request)?;
                } else if let Some(request) =
                    self.unreceived.iter().find_map(|(request, receipt)| {
                        std::rc::Weak::ptr_eq(&receipt.ticket, &Rc::downgrade(&ticket))
                            .then_some(*request)
                    })
                {
                    let receipt = self
                        .unreceived
                        .remove(&request)
                        .ok_or_else(|| protocol("missing reply receipt"))?;
                    for cleanup in receipt.cleanup {
                        let operation = match cleanup {
                            ReceiptCleanup::Callback(capability) => {
                                Operation::Release { capability }
                            }
                            ReceiptCleanup::Subscription(subscription) => {
                                Operation::Unsubscribe { subscription }
                            }
                            ReceiptCleanup::Instance(instance, lease) => {
                                Operation::CloseInstance { instance, lease }
                            }
                        };
                        self.background_command(receipt.owner, operation)?;
                    }
                } else if Rc::strong_count(&ticket) > 1 {
                    if self.abandoned.len() >= wire::LIMIT {
                        return Err(PluginError::Limit);
                    }
                    self.abandoned.push(ticket);
                }
            }
            Control::Release { owner, capability } => {
                self.background_command(owner, Operation::Release { capability })?;
            }
            Control::Unsubscribe {
                owner,
                subscription,
            } => self.background_command(owner, Operation::Unsubscribe { subscription })?,
        }
        Ok(())
    }
    fn background_command(&mut self, owner: Owner, operation: Operation) -> Result<()> {
        let (reply, _) = oneshot::channel();
        self.command(Command {
            owner,
            context: None,
            action: Action::Wire(operation),
            ticket: Rc::new(()),
            reply: ReplySink::new(reply),
        })
    }
    async fn fail(&mut self) -> Result<()> {
        self.commands.close();
        self.control.close();
        for token in self.tokens.values() {
            token.cancel();
        }
        for token in self.owner_tokens.values() {
            token.cancel();
        }
        self.running.clear();
        self.cleanup_runs.clear();
        for (_, mut waiting) in std::mem::take(&mut self.waiting) {
            for reply in waiting.followers {
                let _ = reply.send(Err(PluginError::ConnectionLost));
            }
            if let Some(reply) = waiting.reply.take() {
                let _ = reply.send(Err(PluginError::ConnectionLost));
            }
        }
        while let Ok(command) = self.commands.try_recv() {
            if let Action::Own(cleanup) = command.action {
                self.orphan_cleanups.push(cleanup_slot(cleanup));
            }
            let _ = command.reply.send(Err(PluginError::ConnectionLost));
        }
        for replica in self.replicas.values() {
            let _ = replica.delivery.try_send(Err(PluginError::ConnectionLost));
        }
        self.authority.disposed = true;
        let owners = self.authority.owners.keys().copied().collect::<Vec<_>>();
        for owner in owners {
            self.authority.retire(owner);
        }
        let mut cleanups = std::mem::take(&mut self.orphan_cleanups);
        cleanups.reverse();
        cleanups.extend(self.recorded.cleanup(None));
        run_cleanups(cleanups).await
    }
}

fn cleanup_slot(cleanup: Cleanup) -> CleanupSlot {
    CleanupSlot::new(cleanup)
}

fn cleanup_error(errors: &mut Vec<String>, error: &PluginError) {
    if errors.len() < MAX_CLEANUP_ERRORS {
        errors.push(
            error
                .to_string()
                .chars()
                .take(MAX_CLEANUP_DIAGNOSTIC)
                .collect(),
        );
    }
}

async fn run_cleanups(cleanups: Vec<CleanupSlot>) -> Result<()> {
    let unattempted = cleanups.clone();
    let future = async move {
        let mut errors = Vec::new();
        for cleanup in cleanups {
            if let Err(error) = cleanup.run().await {
                cleanup_error(&mut errors, &error);
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(PluginError::Remote(errors.join("; ")))
        }
    };
    tokio::time::timeout(CLEANUP_GRACE, future)
        .await
        .unwrap_or_else(|_| {
            for slot in unattempted {
                let _ = slot.run().now_or_never();
                slot.expire();
            }
            Err(PluginError::Remote(
                "plugin cleanup grace expired; remaining cleanup was attempted without waiting"
                    .into(),
            ))
        })
}

pub(super) async fn serve_over<R: AsyncRead + Unpin, W: AsyncWrite + Unpin>(
    definition: PluginDefinition,
    input: R,
    output: W,
) -> Result<()> {
    let mut conversation = Conversation::new();
    let result = drive(&mut conversation, definition, input, output).await;
    let cleanup = conversation.fail().await;
    result.and(cleanup)
}

#[expect(
    clippy::too_many_lines,
    reason = "one fair I/O loop owns all native message families"
)]
async fn drive<R: AsyncRead + Unpin, W: AsyncWrite + Unpin>(
    conversation: &mut Conversation,
    mut definition: PluginDefinition,
    mut input: R,
    output: W,
) -> Result<()> {
    conversation.enqueue(&Message::Hello {
        version: NATIVE_PLUGIN_PROTOCOL_VERSION,
        compatibility: definition.compatibility.clone(),
        entries: definition.entries.iter().map(|(entry, _)| *entry).collect(),
    })?;
    let (write_send, mut write_receive) = mpsc::channel::<Vec<u8>>(OUTPUT_LIMIT);
    let (flushed_send, mut flushed_receive) = mpsc::channel::<()>(OUTPUT_LIMIT);
    let writer = async move {
        let mut output = output;
        while let Some(frame) = write_receive.recv().await {
            tokio::time::timeout(CLEANUP_GRACE, async {
                output.write_all(&frame).await?;
                output.flush().await
            })
            .await
            .map_err(|_| PluginError::ConnectionLost)?
            .map_err(|_| PluginError::ConnectionLost)?;
            flushed_send
                .send(())
                .await
                .map_err(|_| PluginError::ConnectionLost)?;
        }
        Ok::<(), PluginError>(())
    };
    tokio::pin!(writer);
    let mut decoder = FrameDecoder::new(FrameDecoderOptions::default()).map_err(super::codec)?;
    let mut buffer = [0_u8; 8192];
    let mut outstanding = 0_usize;
    let mut terminal_error = None;
    loop {
        while let Some(frame) = conversation.output.pop_front() {
            match write_send.try_send(frame) {
                Ok(()) => {
                    outstanding += 1;
                }
                Err(mpsc::error::TrySendError::Full(frame)) => {
                    conversation.output.push_front(frame);
                    break;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(PluginError::ConnectionLost);
                }
            }
        }
        tokio::select! {
            () = conversation.mailbox.failure.cancelled() => return Err(PluginError::Limit),
            result = &mut writer => return result.and(Err(PluginError::ConnectionLost)),
            permit = write_send.reserve(), if !conversation.output.is_empty() => {
                let permit = permit.map_err(|_| PluginError::ConnectionLost)?;
                if let Some(frame) = conversation.output.pop_front() { permit.send(frame); outstanding += 1; }
            }
            Some(()) = flushed_receive.recv() => {
                outstanding = outstanding.checked_sub(1).ok_or_else(|| protocol("unexpected writer completion"))?;
                if outstanding == 0 && conversation.output.is_empty() && let Some(error) = terminal_error.take() {
                    return Err(error);
                }
            }
            read = input.read(&mut buffer), if terminal_error.is_none() => {
                let length = read.map_err(|_| PluginError::ConnectionLost)?;
                if length == 0 {
                    decoder.end().map_err(super::codec)?;
                    return Err(PluginError::ConnectionLost);
                }
                for bytes in decoder.push(&buffer[..length]).map_err(super::codec)? {
                    match wire::decode(&bytes)? {
                        Message::Dispose { generation, request } => conversation.dispose(generation, request)?,
                        Message::Select { version: _, compatibility, generation, entry } => {
                            if conversation.authority.generation.is_some() || compatibility != definition.compatibility {
                                return Err(protocol("inexact native compatibility or duplicate selection"));
                            }
                            let position = definition.entries.iter().position(|(candidate, _)| *candidate == entry)
                                .ok_or_else(|| protocol("selected entry is absent"))?;
                            let (_, facets) = definition.entries.remove(position);
                            conversation.authority.generation = Some(generation);
                            if let Err(error) = conversation.recorded.record(facets) {
                                conversation.enqueue(&Message::PrepareFailed { generation, message: error.to_string() })?;
                                terminal_error = Some(error);
                                break;
                            }
                            conversation.authority.next = conversation.recorded.next;
                            for plan in &conversation.recorded.plans {
                                conversation.authority.owners.insert(Owner::Facet { facet: plan.facet }, Life::Prepared);
                            }
                            for (source, value) in &conversation.recorded.sources {
                                let (owner, _) = value.bound()?;
                                conversation.authority.sources.insert(*source, (owner, value.0.borrow().sequence, true));
                            }
                            for (object, value) in &conversation.recorded.objects {
                                if matches!(value, Object::Own { .. }) { conversation.authority.resources.insert(*object); }
                            }
                            conversation.enqueue(&Message::Prepared { generation, entry, plans: conversation.recorded.plans.clone() })?;
                        }
                        Message::PreparationAccepted { generation } => {
                            conversation.authority.generation(generation)?;
                            if conversation.authority.accepted { return Err(protocol("duplicate preparation decision")); }
                            conversation.authority.accepted = true;
                        }
                        Message::PreparationRejected { generation, message } => {
                            conversation.authority.generation(generation)?;
                            return Err(PluginError::Remote(message));
                        }
                        Message::Request { generation, request, owner, cancellation, parent, operation } =>
                            conversation.incoming(generation, request, owner, cancellation, parent, operation)?,
                        Message::Reply { generation, request, outcome } => conversation.peer_reply(generation, request, outcome)?,
                        Message::Delta { generation, owner, subscription, origin, snapshot } => conversation.delta(generation, owner, subscription, origin, snapshot)?,
                        Message::StateUnavailable { generation, owner, subscription, origin } => conversation.unavailable(generation, owner, subscription, origin)?,
                        Message::Cancel { generation, request, owner, cancellation } => conversation.cancel(generation, request, owner, cancellation)?,
                        Message::CancelAck { generation, request, .. } => {
                            conversation.acknowledge_cancel(generation, request)?;
                        }
                        Message::Close { generation } => {
                            conversation.authority.generation(generation)?;
                            if !conversation.authority.disposal.is_some_and(|(_, complete)| complete) { return Err(protocol("close before disposal completion")); }
                            return Ok(());
                        }
                        Message::Fatal { message } => return Err(protocol(message)),
                        Message::Hello { .. } | Message::Prepared { .. } | Message::PrepareFailed { .. }
                        | Message::SnapshotAck { .. } | Message::DeltaAck { .. } | Message::UnavailableAck { .. } =>
                            return Err(protocol("message has wrong native direction")),
                    }
                }
            }
            Some(command) = conversation.commands.recv() => conversation.command(command)?,
            Some(control) = conversation.control.recv() => conversation.control(control)?,
            Some(completion) = conversation.running.next(), if !conversation.running.is_empty() =>
                conversation.completed(completion)?,
        }
    }
}
