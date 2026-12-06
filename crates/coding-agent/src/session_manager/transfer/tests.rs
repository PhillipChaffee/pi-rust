//! Exact ownership-transfer fixtures.
#![expect(clippy::expect_used, reason = "fixture failures must panic the test")]

use super::*;
use serde_json::json;

#[test]
fn all_ten_fields_survive_without_rebuild_or_disk_access() {
    for persist in [false, true] {
        for flushed in [false, true] {
            let manager = SessionManager {
                session_id: "identity".into(),
                session_file: Some("/nonexistent/no-read.jsonl".into()),
                session_dir: "relative/../verbatim".into(),
                cwd: "/captured/cwd".into(),
                persist,
                flushed,
                file_entries: vec![
                    FileEntry::Other(json!({"type":"future","id":"raw","unknown":[1,false]})),
                    FileEntry::Other(json!({"type":"session","id":"raw-known","timestamp":"now"})),
                ],
                by_id: HashMap::from([("raw".into(), 17), ("orphan".into(), 0)]),
                labels_by_id: vec![
                    ("b".into(), "second".into(), "t2".into()),
                    ("a".into(), "first".into(), "t1".into()),
                ],
                leaf_id: Some("not-the-last-entry".into()),
            };
            let transfer = ManagerTransfer::take(manager);
            let value = serde_json::to_value(&transfer).expect("encode");
            assert_eq!(value.as_object().expect("object").len(), 10);
            let decoded: ManagerTransfer = serde_json::from_value(value).expect("decode");
            assert_eq!(ManagerTransfer::take(decoded.restore()), transfer);
        }
    }
}

#[test]
fn transfer_rejects_duplicate_index_keys_and_missing_fields() {
    let manager = SessionManager::in_memory(Some("/cwd"), None, None).expect("manager");
    let mut value = serde_json::to_value(ManagerTransfer::take(manager)).expect("encode");
    value["by_id"] = json!([["x", 0], ["x", 1]]);
    assert!(serde_json::from_value::<ManagerTransfer>(value.clone()).is_err());
    value["by_id"] = json!([]);
    value.as_object_mut().expect("object").remove("flushed");
    assert!(serde_json::from_value::<ManagerTransfer>(value).is_err());
}

#[test]
fn typed_entries_keep_null_options_separate_extras_and_message_variants() {
    use crate::session_manager::{CustomEntry, MessageEntry, SessionEntryBase};
    use pi_agent_core::types::{AgentMessage, CustomAgentMessage};

    let base = SessionEntryBase {
        id: Some("entry".into()),
        parent_id: None,
        timestamp: "timestamp".into(),
        extras: serde_json::Map::from_iter([("collision".into(), json!("base"))]),
    };
    let entries = vec![
        FileEntry::Entry(SessionEntry::Custom(CustomEntry {
            custom_type: "nullable".into(),
            data: Some(Value::Null),
            base: base.clone(),
            extras: serde_json::Map::from_iter([("collision".into(), json!("entry"))]),
        })),
        FileEntry::Entry(SessionEntry::Message(MessageEntry {
            base,
            extras: serde_json::Map::new(),
            message: Some(AgentMessage::Custom(CustomAgentMessage {
                role: "user".into(),
                timestamp: 1,
                data: serde_json::Map::from_iter([("content".into(), json!("still custom"))]),
            })),
        })),
    ];
    let mut concrete = SessionManager::in_memory(Some("/cwd"), None, None).expect("manager");
    concrete.file_entries = entries.clone();
    let transfer = ManagerTransfer::take(concrete);
    let bytes = serde_json::to_vec(&transfer).expect("encode");
    let decoded: ManagerTransfer = serde_json::from_slice(&bytes).expect("decode");
    assert_eq!(decoded.restore().file_entries, entries);
}
