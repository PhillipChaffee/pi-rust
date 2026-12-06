//! Correlation retains only expected outcomes and identity metadata, never application payloads.

use super::{
    Capability, InstanceId, LeaseId, Operation, Outcome, SlotId, SourceId, SubscriptionId, Target,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RequestMeta {
    Bind,
    Activate,
    Deactivate,
    Retire,
    Value,
    Release(Capability),
    Spawn {
        slot: SlotId,
        key: String,
    },
    CloseInstance {
        instance: InstanceId,
        lease: LeaseId,
    },
    CreateState {
        source: SourceId,
        sequence: u64,
    },
    Publish {
        source: SourceId,
        sequence: u64,
    },
    Subscribe {
        target: Target,
        subscription: SubscriptionId,
    },
    Unsubscribe {
        subscription: SubscriptionId,
    },
    ResolveLocal,
    Own,
    DisposeResource,
    ObservationStart,
    Observed,
    ObservationClose,
}

impl From<&Operation> for RequestMeta {
    fn from(operation: &Operation) -> Self {
        match operation {
            Operation::Bind { .. } => Self::Bind,
            Operation::Activate => Self::Activate,
            Operation::Deactivate => Self::Deactivate,
            Operation::Retire => Self::Retire,
            Operation::Call { .. } | Operation::Invoke { .. } => Self::Value,
            Operation::Release { capability } => Self::Release(capability.clone()),
            Operation::Spawn { slot, key, .. } => Self::Spawn {
                slot: *slot,
                key: key.clone(),
            },
            Operation::CloseInstance { instance, lease } => Self::CloseInstance {
                instance: *instance,
                lease: *lease,
            },
            Operation::CreateState { source, snapshot } => Self::CreateState {
                source: *source,
                sequence: snapshot.sequence,
            },
            Operation::Publish {
                source, sequence, ..
            } => Self::Publish {
                source: *source,
                sequence: *sequence,
            },
            Operation::Subscribe {
                target,
                subscription,
            } => Self::Subscribe {
                target: target.clone(),
                subscription: *subscription,
            },
            Operation::Unsubscribe { subscription } => Self::Unsubscribe {
                subscription: *subscription,
            },
            Operation::ResolveLocal { .. } => Self::ResolveLocal,
            Operation::Own { .. } => Self::Own,
            Operation::DisposeResource { .. } => Self::DisposeResource,
            Operation::ObservationStart { .. } => Self::ObservationStart,
            Operation::Observed { .. } => Self::Observed,
            Operation::ObservationClose { .. } => Self::ObservationClose,
        }
    }
}

impl RequestMeta {
    pub(super) const fn accepts(&self, outcome: &Outcome) -> bool {
        if matches!(outcome, Outcome::Error { .. } | Outcome::Cancelled) {
            return true;
        }
        match self {
            Self::Bind => matches!(outcome, Outcome::Bound),
            Self::Activate => matches!(outcome, Outcome::Activated),
            Self::Deactivate => matches!(outcome, Outcome::Deactivated),
            Self::Retire => matches!(outcome, Outcome::Retired),
            Self::Value => matches!(outcome, Outcome::Value { .. }),
            Self::Release(_) => matches!(outcome, Outcome::Released),
            Self::Spawn { .. } => matches!(outcome, Outcome::Spawned { .. }),
            Self::CloseInstance { .. } => matches!(outcome, Outcome::InstanceClosed),
            Self::CreateState { .. } => matches!(outcome, Outcome::StateCreated),
            Self::Publish { .. } => matches!(
                outcome,
                Outcome::Publication { .. } | Outcome::PublicationRejected { .. }
            ),
            Self::Subscribe { .. } => matches!(outcome, Outcome::Snapshot { .. }),
            Self::Unsubscribe { .. } => matches!(outcome, Outcome::Unsubscribed),
            Self::ResolveLocal => matches!(outcome, Outcome::Local { .. }),
            Self::Own => matches!(outcome, Outcome::Owned),
            Self::DisposeResource => matches!(outcome, Outcome::ResourceDisposed),
            Self::ObservationStart => matches!(outcome, Outcome::ObservationReady),
            Self::Observed => matches!(outcome, Outcome::Observed),
            Self::ObservationClose => matches!(outcome, Outcome::ObservationClosed),
        }
    }
}
