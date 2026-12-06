//! Closed native-plugin v1 vocabulary. Identifiers are never public SDK data.

use pi_protocol::{CborOptions, CborValue, DEFAULT_MAX_FRAME_LENGTH, decode_cbor, encode_cbor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Result, codec, protocol};

pub(super) const NATIVE_PLUGIN_PROTOCOL_VERSION: u32 = 1;
pub(super) const LIMIT: usize = 4096;
const MAX_ID: u64 = (1 << 53) - 1;

macro_rules! identities {
    ($($name:ident),+ $(,)?) => {$(
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(try_from = "u64", into = "u64")]
        pub(super) struct $name(pub(super) u64);
        impl TryFrom<u64> for $name {
            type Error = String;
            fn try_from(value: u64) -> std::result::Result<Self, String> {
                if value == 0 || value > MAX_ID { return Err("invalid native identity".into()); }
                Ok(Self(value))
            }
        }
        impl From<$name> for u64 {
            fn from(value: $name) -> Self { value.0 }
        }
    )+};
}

identities!(
    Generation,
    FacetId,
    ObjectId,
    SlotId,
    InstanceId,
    SourceId,
    SubscriptionId,
    CallbackId,
    LeaseId,
    CancellationId,
    RequestId
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Issuer {
    Host,
    Child,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub(super) issuer: Issuer,
    pub(super) id: RequestId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Owner {
    Facet {
        facet: FacetId,
    },
    Instance {
        facet: FacetId,
        instance: InstanceId,
    },
    Observation {
        facet: FacetId,
        subscription: SubscriptionId,
        instance: InstanceId,
    },
}

impl Owner {
    pub(super) const fn facet(self) -> FacetId {
        match self {
            Self::Facet { facet }
            | Self::Instance { facet, .. }
            | Self::Observation { facet, .. } => facet,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Entry {
    Session,
    Presentation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Compatibility {
    pub(super) plugin: String,
    pub(super) release: String,
    pub(super) bridge: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(super) enum Layout {
    Data,
    Tuple(Vec<Self>),
    List(Box<Self>),
    Optional(Box<Self>),
    Presence(Box<Self>),
    Callback { args: Box<Self>, result: Box<Self> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Member {
    Method {
        name: String,
        args: Layout,
        result: Layout,
    },
    State {
        name: String,
    },
    Local {
        name: String,
    },
}

impl Member {
    pub(super) fn name(&self) -> &str {
        match self {
            Self::Method { name, .. } | Self::State { name } | Self::Local { name } => name,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Contract {
    pub(super) name: String,
    pub(super) keyed: bool,
    pub(super) local: bool,
    pub(super) members: Vec<Member>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Binding {
    Method { member: String, object: ObjectId },
    State { member: String, source: SourceId },
    Local { member: String, object: ObjectId },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Declaration {
    Provide {
        contract: Contract,
        members: Vec<Binding>,
    },
    ProvideMany {
        slot: SlotId,
        contract: Contract,
    },
    Use {
        slot: SlotId,
        contract: Contract,
    },
    Observe {
        object: ObjectId,
        contract: Contract,
    },
    State {
        source: SourceId,
        snapshot: Snapshot,
    },
    LocalState {
        source: SourceId,
        snapshot: Snapshot,
    },
    Own {
        object: ObjectId,
    },
    Activate {
        object: ObjectId,
    },
    Deactivate {
        object: ObjectId,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
    pub(super) facet: FacetId,
    pub(super) name: String,
    pub(super) declarations: Vec<Declaration>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(super) enum Payload {
    Data(Value),
    Tuple(Vec<Self>),
    List(Vec<Self>),
    None,
    Some(Box<Self>),
    Absent,
    Present(Box<Self>),
    Callback(Capability),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Capability {
    pub(super) issuer: Issuer,
    pub(super) callback: CallbackId,
    pub(super) lease: LeaseId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Offer {
    pub(super) capability: Capability,
    pub(super) owner: Owner,
    pub(super) args: Layout,
    pub(super) result: Layout,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Delta {
    Replace {
        value: Value,
    },
    Set {
        path: Vec<Segment>,
        value: Value,
    },
    Delete {
        path: Vec<Segment>,
    },
    Append {
        path: Vec<Segment>,
        suffix: String,
    },
    Truncate {
        path: Vec<Segment>,
        count: usize,
    },
    Splice {
        path: Vec<Segment>,
        index: usize,
        remove: usize,
        items: Vec<Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(super) enum Segment {
    Field(String),
    Index(usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Snapshot {
    pub(super) sequence: u64,
    pub(super) ops: Vec<Delta>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StateOrigin {
    pub(super) source: SourceId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) instance: Option<InstanceId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Target {
    Service {
        slot: SlotId,
        member: String,
    },
    Object {
        object: ObjectId,
    },
    Instance {
        instance: InstanceId,
        member: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Operation {
    Bind {
        uses: Vec<SlotId>,
        spawners: Vec<SlotId>,
    },
    Activate,
    Deactivate,
    Retire,
    Call {
        target: Target,
        args: Payload,
        offers: Vec<Offer>,
    },
    Invoke {
        capability: Capability,
        args: Payload,
        offers: Vec<Offer>,
    },
    Release {
        capability: Capability,
    },
    Spawn {
        slot: SlotId,
        key: String,
        members: Vec<Binding>,
    },
    CloseInstance {
        instance: InstanceId,
        lease: LeaseId,
    },
    CreateState {
        source: SourceId,
        snapshot: Snapshot,
    },
    Publish {
        source: SourceId,
        sequence: u64,
        ops: Vec<Delta>,
    },
    Subscribe {
        target: Target,
        subscription: SubscriptionId,
    },
    Unsubscribe {
        subscription: SubscriptionId,
    },
    ResolveLocal {
        slot: SlotId,
        member: String,
    },
    Own {
        object: ObjectId,
    },
    DisposeResource {
        object: ObjectId,
    },
    ObservationStart {
        object: ObjectId,
        subscription: SubscriptionId,
        instances: Vec<InstanceId>,
    },
    Observed {
        subscription: SubscriptionId,
        event: ObservationEvent,
    },
    ObservationClose {
        subscription: SubscriptionId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum ObservationEvent {
    Spawned { instance: InstanceId },
    Closed { instance: InstanceId },
    Replaced { old: InstanceId, new: InstanceId },
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "message",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(super) enum DeliveryOutcome {
    Delivered,
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Outcome {
    Bound,
    Activated,
    Deactivated,
    Retired,
    Value {
        payload: Payload,
        offers: Vec<Offer>,
    },
    Released,
    Spawned {
        instance: InstanceId,
        lease: LeaseId,
    },
    InstanceClosed,
    StateCreated,
    Publication {
        accepted_sequence: u64,
        delivery: DeliveryOutcome,
    },
    PublicationRejected {
        message: String,
    },
    Snapshot {
        subscription: SubscriptionId,
        origin: StateOrigin,
        snapshot: Snapshot,
    },
    Unsubscribed,
    Local {
        provider: Owner,
        object: ObjectId,
    },
    Owned,
    ResourceDisposed,
    ObservationReady,
    Observed,
    ObservationClosed,
    Disposed,
    Error {
        message: String,
    },
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Message {
    Dispose {
        generation: Generation,
        request: Request,
    },
    Hello {
        version: u32,
        compatibility: Compatibility,
        entries: Vec<Entry>,
    },
    Select {
        version: u32,
        compatibility: Compatibility,
        generation: Generation,
        entry: Entry,
    },
    Prepared {
        generation: Generation,
        entry: Entry,
        plans: Vec<Plan>,
    },
    PrepareFailed {
        generation: Generation,
        message: String,
    },
    PreparationAccepted {
        generation: Generation,
    },
    PreparationRejected {
        generation: Generation,
        message: String,
    },
    Request {
        generation: Generation,
        request: Request,
        owner: Owner,
        cancellation: CancellationId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent: Option<Request>,
        operation: Operation,
    },
    Reply {
        generation: Generation,
        request: Request,
        outcome: Outcome,
    },
    SnapshotAck {
        generation: Generation,
        subscription: SubscriptionId,
        sequence: u64,
    },
    Delta {
        generation: Generation,
        owner: Owner,
        subscription: SubscriptionId,
        origin: StateOrigin,
        snapshot: Snapshot,
    },
    StateUnavailable {
        generation: Generation,
        owner: Owner,
        subscription: SubscriptionId,
        origin: StateOrigin,
    },
    UnavailableAck {
        generation: Generation,
        subscription: SubscriptionId,
        origin: StateOrigin,
    },
    DeltaAck {
        generation: Generation,
        subscription: SubscriptionId,
        sequence: u64,
        delivery: DeliveryOutcome,
    },
    Cancel {
        generation: Generation,
        request: Request,
        owner: Owner,
        cancellation: CancellationId,
    },
    CancelAck {
        generation: Generation,
        request: Request,
        settled: bool,
    },
    Close {
        generation: Generation,
    },
    Fatal {
        message: String,
    },
}

pub(super) fn encode(message: &Message) -> Result<Vec<u8>> {
    let value = serde_json::to_value(message).map_err(codec)?;
    let _: Message = serde_json::from_value(value.clone()).map_err(codec)?;
    validate_version(message)?;
    let payload = encode_cbor(&to_cbor(&value)?, &CborOptions::default()).map_err(codec)?;
    if payload.len() > DEFAULT_MAX_FRAME_LENGTH {
        return Err(super::PluginError::Limit);
    }
    pi_protocol::encode_frame(&payload).map_err(codec)
}

pub(super) fn decode(payload: &[u8]) -> Result<Message> {
    if payload.len() > DEFAULT_MAX_FRAME_LENGTH {
        return Err(super::PluginError::Limit);
    }
    let value = from_cbor(decode_cbor(payload, &CborOptions::default()).map_err(codec)?)?;
    let message: Message = serde_json::from_value(value.clone()).map_err(codec)?;
    if serde_json::to_value(&message).map_err(codec)? != value {
        return Err(protocol(
            "noncanonical native schema, including structural null",
        ));
    }
    validate_version(&message)?;
    Ok(message)
}

fn validate_version(message: &Message) -> Result<()> {
    match message {
        Message::Hello { version, .. } | Message::Select { version, .. }
            if *version != NATIVE_PLUGIN_PROTOCOL_VERSION =>
        {
            Err(protocol("native protocol requires exact v1"))
        }
        _ => Ok(()),
    }
}

fn to_cbor(value: &Value) -> Result<CborValue> {
    Ok(match value {
        Value::Null => CborValue::Null,
        Value::Bool(value) => CborValue::Bool(*value),
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                if value.unsigned_abs() > MAX_ID {
                    return Err(codec("unsafe integer"));
                }
                CborValue::Int(value)
            } else {
                let value = number.as_f64().ok_or_else(|| codec("invalid number"))?;
                if !value.is_finite()
                    || (value.fract() == 0.0 && value.abs() > 9_007_199_254_740_991.0)
                {
                    return Err(codec("unsafe number"));
                }
                CborValue::Float(value)
            }
        }
        Value::String(value) => CborValue::Text(value.clone()),
        Value::Array(values) => {
            CborValue::Array(values.iter().map(to_cbor).collect::<Result<_>>()?)
        }
        Value::Object(values) => CborValue::Map(
            values
                .iter()
                .map(|(key, value)| Ok((key.clone(), to_cbor(value)?)))
                .collect::<Result<_>>()?,
        ),
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) fn test_value(text: &str) -> Result<Vec<u8>> {
    let value: Value = serde_json::from_str(text).map_err(codec)?;
    let payload = encode_cbor(&to_cbor(&value)?, &CborOptions::default()).map_err(codec)?;
    pi_protocol::encode_frame(&payload).map_err(codec)
}

fn from_cbor(value: CborValue) -> Result<Value> {
    Ok(match value {
        CborValue::Null => Value::Null,
        CborValue::Bool(value) => Value::Bool(value),
        CborValue::Int(value) => value.into(),
        CborValue::Float(value) => serde_json::Number::from_f64(value)
            .ok_or_else(|| codec("nonfinite number"))?
            .into(),
        CborValue::Text(value) => Value::String(value),
        CborValue::Array(values) => {
            Value::Array(values.into_iter().map(from_cbor).collect::<Result<_>>()?)
        }
        CborValue::Map(values) => Value::Object(
            values
                .into_iter()
                .map(|(key, value)| Ok((key, from_cbor(value)?)))
                .collect::<Result<_>>()?,
        ),
        CborValue::Bytes(_) => return Err(codec("byte strings are not native application data")),
    })
}
