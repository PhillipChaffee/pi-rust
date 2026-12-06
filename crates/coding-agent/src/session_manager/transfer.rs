//! Exact, side-effect-free ownership transfer for native setup callbacks.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use super::{FileEntry, SessionEntry, SessionHeader, SessionManager};

mod entries;

/// Version-coupled manager state, not a persistence or reconstruction format.
///
/// Import and export neither access the filesystem nor rebuild derived state.
/// Entry variants are tagged to preserve even raw values resembling typed entries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManagerTransfer {
    session_id: String,
    #[serde(deserialize_with = "Option::deserialize")]
    session_file: Option<String>,
    session_dir: String,
    cwd: String,
    persist: bool,
    flushed: bool,
    file_entries: Vec<StoredEntry>,
    #[serde(deserialize_with = "unique_index")]
    by_id: Vec<(String, usize)>,
    labels_by_id: Vec<(String, String, String)>,
    #[serde(deserialize_with = "Option::deserialize")]
    leaf_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum StoredEntry {
    Session(#[serde(with = "entries::Header")] SessionHeader),
    Entry(#[serde(with = "entries::boxed_entry")] Box<SessionEntry>),
    Raw(Value),
}

fn unique_index<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(String, usize)>, D::Error> {
    let pairs = Vec::<(String, usize)>::deserialize(deserializer)?;
    let mut keys = std::collections::HashSet::new();
    for (key, _) in &pairs {
        if !keys.insert(key) {
            return Err(serde::de::Error::custom("duplicate manager index key"));
        }
    }
    Ok(pairs)
}

impl ManagerTransfer {
    /// Takes exclusive ownership without flushing or normalizing the manager.
    #[must_use]
    pub fn take(manager: SessionManager) -> Self {
        let SessionManager {
            session_id,
            session_file,
            session_dir,
            cwd,
            persist,
            flushed,
            file_entries,
            by_id,
            labels_by_id,
            leaf_id,
        } = manager;
        Self {
            session_id,
            session_file,
            session_dir,
            cwd,
            persist,
            flushed,
            file_entries: file_entries
                .into_iter()
                .map(|entry| match entry {
                    FileEntry::Session(header) => StoredEntry::Session(header),
                    FileEntry::Entry(entry) => StoredEntry::Entry(Box::new(entry)),
                    FileEntry::Other(value) => StoredEntry::Raw(value),
                })
                .collect(),
            by_id: by_id
                .into_iter()
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .collect(),
            labels_by_id,
            leaf_id,
        }
    }

    /// Returns the exact leased manager, including partially mutated error state.
    #[must_use]
    pub fn restore(self) -> SessionManager {
        let Self {
            session_id,
            session_file,
            session_dir,
            cwd,
            persist,
            flushed,
            file_entries,
            by_id,
            labels_by_id,
            leaf_id,
        } = self;
        SessionManager {
            session_id,
            session_file,
            session_dir,
            cwd,
            persist,
            flushed,
            file_entries: file_entries
                .into_iter()
                .map(|entry| match entry {
                    StoredEntry::Session(header) => FileEntry::Session(header),
                    StoredEntry::Entry(entry) => FileEntry::Entry(*entry),
                    StoredEntry::Raw(value) => FileEntry::Other(value),
                })
                .collect(),
            by_id: by_id.into_iter().collect::<HashMap<_, _>>(),
            labels_by_id,
            leaf_id,
        }
    }
}

#[cfg(test)]
mod tests;
