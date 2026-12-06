//! Transfer serde deliberately does not flatten entry fields or erase Some(null).
//!
//! Remote derives construct exhaustive domain structs. Added fields therefore
//! require an explicit transfer decision instead of silently losing state.

use super::super::{
    BranchSummaryEntry, CompactionEntry, CustomEntry, CustomMessageEntry, LabelEntry, MessageEntry,
    ModelChangeEntry, SessionEntry, SessionEntryBase, SessionHeader, SessionInfoEntry,
    ThinkingLevelChangeEntry,
};
use pi_agent_core::types::{AgentMessage, CustomAgentMessage};
use pi_ai::types::{Message, ToolResultBlock, Usage, UserContent};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

type Extras = Map<String, Value>;

#[derive(Serialize, Deserialize)]
#[serde(remote = "SessionHeader", deny_unknown_fields)]
pub(super) struct Header {
    #[serde(deserialize_with = "Option::deserialize")]
    version: Option<i64>,
    id: String,
    timestamp: String,
    #[serde(deserialize_with = "Option::deserialize")]
    cwd: Option<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    parent_session: Option<String>,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "SessionEntryBase", deny_unknown_fields)]
struct Base {
    #[serde(deserialize_with = "Option::deserialize")]
    id: Option<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    parent_id: Option<String>,
    timestamp: String,
    extras: Extras,
}

#[expect(
    clippy::large_enum_variant,
    reason = "serde remote must mirror SessionEntry exactly; this schema enum is never stored"
)]
#[derive(Serialize, Deserialize)]
#[serde(
    remote = "SessionEntry",
    tag = "type",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum Entry {
    Message(#[serde(with = "MessageState")] MessageEntry),
    ThinkingLevelChange(#[serde(with = "ThinkingState")] ThinkingLevelChangeEntry),
    ModelChange(#[serde(with = "ModelState")] ModelChangeEntry),
    Compaction(#[serde(with = "Compaction")] CompactionEntry),
    BranchSummary(#[serde(with = "BranchSummary")] BranchSummaryEntry),
    Custom(#[serde(with = "CustomState")] CustomEntry),
    Label(#[serde(with = "LabelState")] LabelEntry),
    SessionInfo(#[serde(with = "Info")] SessionInfoEntry),
    CustomMessage(#[serde(with = "CustomMessage")] CustomMessageEntry),
}

pub(super) mod boxed_entry {
    use super::{Entry, SessionEntry};

    pub(in super::super) fn serialize<S: serde::Serializer>(
        entry: &SessionEntry,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Entry::serialize(entry, serializer)
    }

    pub(in super::super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Box<SessionEntry>, D::Error> {
        Entry::deserialize(deserializer).map(Box::new)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "MessageEntry", deny_unknown_fields)]
struct MessageState {
    #[serde(with = "Base")]
    base: SessionEntryBase,
    #[serde(with = "message_option")]
    message: Option<AgentMessage>,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ThinkingLevelChangeEntry", deny_unknown_fields)]
struct ThinkingState {
    #[serde(with = "Base")]
    base: SessionEntryBase,
    thinking_level: String,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ModelChangeEntry", deny_unknown_fields)]
struct ModelState {
    #[serde(with = "Base")]
    base: SessionEntryBase,
    provider: String,
    model_id: String,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CompactionEntry", deny_unknown_fields)]
struct Compaction {
    #[serde(with = "Base")]
    base: SessionEntryBase,
    summary: String,
    #[serde(deserialize_with = "Option::deserialize")]
    first_kept_entry_id: Option<String>,
    tokens_before: i64,
    #[serde(with = "json_option")]
    details: Option<Value>,
    #[serde(deserialize_with = "Option::deserialize")]
    usage: Option<Usage>,
    #[serde(deserialize_with = "Option::deserialize")]
    from_hook: Option<bool>,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "BranchSummaryEntry", deny_unknown_fields)]
struct BranchSummary {
    #[serde(with = "Base")]
    base: SessionEntryBase,
    from_id: String,
    summary: String,
    #[serde(with = "json_option")]
    details: Option<Value>,
    #[serde(deserialize_with = "Option::deserialize")]
    usage: Option<Usage>,
    #[serde(deserialize_with = "Option::deserialize")]
    from_hook: Option<bool>,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CustomEntry", deny_unknown_fields)]
struct CustomState {
    custom_type: String,
    #[serde(with = "json_option")]
    data: Option<Value>,
    #[serde(with = "Base")]
    base: SessionEntryBase,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "LabelEntry", deny_unknown_fields)]
struct LabelState {
    #[serde(with = "Base")]
    base: SessionEntryBase,
    target_id: String,
    #[serde(deserialize_with = "Option::deserialize")]
    label: Option<String>,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "SessionInfoEntry", deny_unknown_fields)]
struct Info {
    #[serde(with = "Base")]
    base: SessionEntryBase,
    #[serde(deserialize_with = "Option::deserialize")]
    name: Option<String>,
    extras: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CustomMessageEntry", deny_unknown_fields)]
struct CustomMessage {
    custom_type: String,
    #[serde(deserialize_with = "Option::deserialize")]
    content: Option<UserContent>,
    display: bool,
    #[serde(with = "json_option")]
    details: Option<Value>,
    #[serde(with = "Base")]
    base: SessionEntryBase,
    extras: Extras,
}

mod json_option {
    use super::{Deserialize, Serialize, Value};

    #[expect(
        clippy::ref_option,
        reason = "serde with requires a reference to the complete Option field"
    )]
    pub(super) fn serialize<S: serde::Serializer>(
        value: &Option<Value>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.as_slice().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Value>, D::Error> {
        let mut values = Vec::<Value>::deserialize(deserializer)?;
        if values.len() > 1 {
            return Err(serde::de::Error::custom(
                "optional JSON is an empty or singleton array",
            ));
        }
        Ok(values.pop())
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "serde remote must mirror AgentMessage exactly; this schema enum is never stored"
)]
#[derive(Serialize, Deserialize)]
#[serde(
    remote = "AgentMessage",
    tag = "type",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum Agent {
    Standard(#[serde(with = "Standard")] Message),
    Custom(#[serde(with = "CustomAgent")] CustomAgentMessage),
}

#[expect(
    clippy::large_enum_variant,
    reason = "serde remote must mirror Message exactly; this schema enum is never stored"
)]
#[derive(Serialize, Deserialize)]
#[serde(
    remote = "Message",
    tag = "type",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum Standard {
    User(pi_ai::types::UserMessage),
    Assistant(pi_ai::types::AssistantMessage),
    ToolResult(#[serde(with = "ToolResult")] pi_ai::types::ToolResultMessage),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CustomAgentMessage", deny_unknown_fields)]
struct CustomAgent {
    role: String,
    timestamp: i64,
    data: Extras,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "pi_ai::types::ToolResultMessage", deny_unknown_fields)]
struct ToolResult {
    tool_call_id: String,
    tool_name: String,
    content: Vec<ToolResultBlock>,
    #[serde(with = "json_option")]
    details: Option<Value>,
    #[serde(deserialize_with = "Option::deserialize")]
    usage: Option<Usage>,
    #[serde(deserialize_with = "Option::deserialize")]
    added_tool_names: Option<Vec<String>>,
    is_error: bool,
    timestamp: i64,
}

mod message_option {
    use super::{Agent, AgentMessage, Deserialize, Serialize};

    #[derive(Deserialize)]
    struct Owned(#[serde(with = "Agent")] AgentMessage);

    #[derive(Serialize)]
    struct Borrowed<'a>(#[serde(with = "Agent")] &'a AgentMessage);

    #[expect(
        clippy::ref_option,
        reason = "serde with requires a reference to the complete Option field"
    )]
    pub(super) fn serialize<S: serde::Serializer>(
        value: &Option<AgentMessage>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.as_ref().map(Borrowed).serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<AgentMessage>, D::Error> {
        Option::<Owned>::deserialize(deserializer).map(|value| value.map(|owned| owned.0))
    }
}
