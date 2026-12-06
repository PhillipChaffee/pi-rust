//! Closed v2 envelopes. Open values occur only in established domain payloads.

use super::super::ContextSnapshot;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Access, CallId, Generation, InvocationId, RegistrationId, RequestKey, ScopeId};
use crate::session_manager::transfer::ManagerTransfer;

/// An application error, distinct from refusal or interrupted ownership.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteError {
    /// Stable error category.
    pub code: String,
    /// Diagnostic from the failing side.
    pub message: String,
    /// Optional child stack.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack: Option<String>,
}

/// Callback settlement always accompanies setup state on setup completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "error",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum CallbackOutcome {
    /// Callback returned normally.
    Ok,
    /// Callback returned an application error.
    Error(RemoteError),
}

/// Where the replacement fork is positioned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForkPosition {
    /// Before the selected entry.
    Before,
    /// At the selected entry.
    At,
}

/// All six command actions. Callback offers are atomic with this record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum LifecycleAction {
    /// Await idle.
    WaitForIdle,
    /// Replace the session; setup precedes the explicit continuation.
    NewSession {
        /// Upstream `parentSession`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent_session: Option<String>,
        /// One-shot concrete-manager callback offer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        setup: Option<RegistrationId>,
        /// One-shot command-capable continuation offer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        with_session: Option<RegistrationId>,
    },
    /// Fork from the selected entry.
    Fork {
        /// Upstream `entryId`.
        entry_id: String,
        /// Omission leaves defaulting to the runtime.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        position: Option<ForkPosition>,
        /// Explicit continuation offer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        with_session: Option<RegistrationId>,
    },
    /// Navigate the current tree.
    NavigateTree {
        /// Upstream `targetId`.
        target_id: String,
        /// Upstream optional summary request.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summarize: Option<bool>,
        /// Upstream `customInstructions`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        custom_instructions: Option<String>,
        /// Upstream `replaceInstructions`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        replace_instructions: Option<bool>,
        /// Optional branch label.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// Open another session file.
    SwitchSession {
        /// Upstream `sessionPath`.
        session_path: String,
        /// Explicit continuation offer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        with_session: Option<RegistrationId>,
    },
    /// Reload runtime resources.
    Reload,
}

impl LifecycleAction {
    pub(super) const fn offers(&self) -> (Option<RegistrationId>, Option<RegistrationId>) {
        match self {
            Self::NewSession {
                setup,
                with_session,
                ..
            } => (*setup, *with_session),
            Self::Fork { with_session, .. } | Self::SwitchSession { with_session, .. } => {
                (None, *with_session)
            }
            Self::WaitForIdle | Self::NavigateTree { .. } | Self::Reload => (None, None),
        }
    }

    pub(super) const fn unit_result(&self) -> bool {
        matches!(self, Self::WaitForIdle | Self::Reload)
    }
}

/// Action-specific success; errors never masquerade as cancellation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum LifecycleValue {
    /// Only idle and reload return unit.
    Unit,
    /// Replacement or navigation result.
    Replacement {
        /// True only when refused before callbacks run.
        cancelled: bool,
    },
}

/// Custom message delivery includes next-turn queuing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MessageDelivery {
    /// Steer an active turn.
    Steer,
    /// Queue a follow-up.
    FollowUp,
    /// Queue until the next turn.
    NextTurn,
}

/// User messages cannot select next-turn custom-message delivery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UserDelivery {
    /// Steer an active turn.
    Steer,
    /// Queue a follow-up.
    FollowUp,
}

/// Exact optional custom-message arguments.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SendMessageOptions {
    /// Upstream `triggerTurn`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_turn: Option<bool>,
    /// Upstream `deliverAs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deliver_as: Option<MessageDelivery>,
}

/// Exact optional user-message arguments.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SendUserMessageOptions {
    /// Upstream `deliverAs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deliver_as: Option<UserDelivery>,
    /// Upstream `expandPromptTemplates`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expand_prompt_templates: Option<bool>,
}

/// Awaited delivery, available only in an explicit continuation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum AwaitedMessage {
    /// Established custom-message domain payload.
    Custom {
        /// Upstream message fields.
        #[serde(with = "custom_message")]
        message: crate::extensions::reasons::CustomMessagePayload,
        /// Omitted options remain omitted.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        options: Option<SendMessageOptions>,
    },
    /// Text or text/image block content.
    User {
        /// Upstream user content.
        content: pi_ai::types::UserContent,
        /// User-specific option schema.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        options: Option<SendUserMessageOptions>,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(
    remote = "crate::extensions::reasons::CustomMessagePayload",
    rename_all = "camelCase",
    deny_unknown_fields
)]
struct CustomMessage {
    custom_type: String,
    content: Vec<pi_ai::types::UserBlock>,
    display: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present_details"
    )]
    details: Option<Value>,
}

use CustomMessage as custom_message;

fn present_details<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

/// Dispatch payload fixes authority; ordinary dispatch never inherits a command.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Dispatch {
    /// Command authority.
    Command {
        /// Registered command name.
        name: String,
        /// Unparsed arguments.
        args: String,
    },
    /// Ordinary event authority.
    Event {
        /// Event channel.
        channel: String,
        /// Established event payload.
        payload: Value,
    },
    /// Ordinary tool authority.
    Tool {
        /// Tool name.
        tool: String,
        /// Provider-issued tool call id, not a wire capability.
        tool_call_id: String,
        /// Tool inputs.
        params: Value,
        /// Established context snapshot.
        context: Box<ContextSnapshot>,
    },
    /// Ordinary provider authority.
    Provider {
        /// Registered provider.
        provider: String,
        /// Established provider request.
        request: Value,
    },
}

/// Callback correlation is checked as one indivisible ownership tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CallbackAddress {
    /// Owning lifecycle request.
    pub owner: RequestKey,
    /// Offered closure identity.
    pub registration: RegistrationId,
    /// Fresh host invocation identity.
    pub invocation: InvocationId,
    /// Replacement generation, retained when nested work invalidates it.
    pub generation: Generation,
}

/// Reason for explicit terminal scope retirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetireReason {
    /// Normal chain completion.
    Completed,
    /// Explicit cancellation.
    Cancelled,
    /// Runtime shutdown, including interrupted manager ownership.
    Shutdown,
}

/// V2-only envelopes. No variant wraps a v1 envelope.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Frame {
    /// Child starts an exact-version handshake.
    Hello {
        /// Must equal two.
        protocol_version: u64,
        /// Package name.
        name: String,
        /// Package version.
        version: String,
    },
    /// Host accepts the exact version.
    Welcome {
        /// Must equal two.
        protocol_version: u64,
    },
    /// Host refuses the handshake.
    HelloError {
        /// Failure, not a negotiated downgrade.
        error: RemoteError,
    },
    /// Child finishes declarations.
    Ready,
    /// Load-time declarations retain existing payload codecs.
    Declaration {
        /// Which established declaration schema applies.
        kind: DeclarationKind,
        /// Descriptor or event channel.
        value: Value,
    },
    /// Atomic host dispatch and generation grant.
    Dispatch {
        /// Fresh host call.
        call: CallId,
        /// Current epoch.
        generation: Generation,
        /// Dispatch-specific authority and payload.
        operation: Dispatch,
    },
    /// Child dispatch terminal.
    DispatchComplete {
        /// Exact root.
        call: CallId,
        /// Established result payload, including unit/null.
        result: Value,
        /// Application outcome.
        outcome: CallbackOutcome,
    },
    /// Tool/provider streaming update, never a terminal.
    DispatchUpdate {
        /// Live root dispatch.
        call: CallId,
        /// Established update/event payload.
        value: Value,
    },
    /// Child requests lifecycle work and atomically offers callbacks.
    LifecycleCall {
        /// Captured authority.
        access: Access,
        /// Child request identity.
        request: super::RequestId,
        /// Closed action schema.
        action: LifecycleAction,
    },
    /// Host reports action success.
    LifecycleResult {
        /// Exact pending request.
        owner: RequestKey,
        /// Action-specific value.
        value: LifecycleValue,
    },
    /// Host reports lifecycle failure.
    LifecycleError {
        /// Exact pending request.
        owner: RequestKey,
        /// Error without rollback.
        error: RemoteError,
    },
    /// Host transfers exclusive concrete-manager ownership.
    SetupInvoke {
        /// Exact offered setup slot.
        address: CallbackAddress,
        /// Replacement already applied, before setup runs.
        manager: ManagerTransfer,
    },
    /// Child always returns state, even when setup fails.
    SetupComplete {
        /// Echoed lease identity.
        address: CallbackAddress,
        /// Adopt before observing outcome.
        manager: ManagerTransfer,
        /// Callback result independent of state ownership.
        outcome: CallbackOutcome,
    },
    /// Host grants fresh command-capable continuation authority.
    WithSessionInvoke {
        /// Exact offered continuation.
        address: CallbackAddress,
        /// Rebound replacement context after session_start.
        context: Box<ContextSnapshot>,
    },
    /// Child finishes the explicit continuation chain.
    WithSessionComplete {
        /// Recorded epoch, not necessarily current.
        address: CallbackAddress,
        /// Error preserves any nested replacement.
        outcome: CallbackOutcome,
    },
    /// Child awaits replacement-session message delivery.
    MessageCall {
        /// Continuation authority.
        access: Access,
        /// Fresh child request.
        request: super::RequestId,
        /// Typed delivery schema.
        message: AwaitedMessage,
    },
    /// Host acknowledges awaited delivery.
    MessageComplete {
        /// Exact pending message.
        owner: RequestKey,
        /// Delivery outcome.
        outcome: CallbackOutcome,
    },
    /// Ordinary scoped context/UI request, with no lifecycle escape hatch.
    ServiceCall {
        /// Immutable context grant.
        access: Access,
        /// Fresh child request.
        request: super::RequestId,
        /// Context versus UI.
        service: Service,
        /// Established versioned whitelist method.
        method: String,
        /// Established payload.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        params: Option<Value>,
    },
    /// Ordinary scoped response.
    ServiceComplete {
        /// Exact pending service request.
        owner: RequestKey,
        /// Established result.
        value: Value,
        /// Unknown methods remain correlated application errors.
        outcome: CallbackOutcome,
    },
    /// Host invalidates captured contexts without rewriting them.
    GenerationAdvanced {
        /// Must be the current generation.
        previous: Generation,
        /// Exactly the next generation.
        current: Generation,
    },
    /// Host stops fresh work but permits pending settlement.
    CancelScope {
        /// Propagates through explicit descendants.
        scope: ScopeId,
    },
    /// Host expires the scope and its explicit descendants.
    ScopeRetired {
        /// Exact scope.
        scope: ScopeId,
        /// Completion or bounded interruption.
        reason: RetireReason,
    },
    /// Host updates a previously returned signal.
    Signal {
        /// Captured context owner.
        access: Access,
        /// Request that allocated the signal through get_signal.
        request: super::RequestId,
        /// Abort state.
        aborted: bool,
    },
    /// Host ends the connection without promising state recovery.
    Shutdown,
}

/// Load-time registration categories share existing descriptor mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclarationKind {
    /// Event channel.
    Event,
    /// Tool descriptor.
    Tool,
    /// Command descriptor.
    Command,
    /// Flag descriptor.
    Flag,
    /// Provider descriptor.
    Provider,
}

/// Ordinary request routing never upgrades authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Service {
    /// Existing context method whitelist.
    Context,
    /// Existing UI method whitelist.
    Ui,
}
