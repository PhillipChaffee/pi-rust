//! Producer mutation records intent, validates a shadow, then flushes the real tracker.

use std::{cell::RefCell, fmt, marker::PhantomData, rc::Rc};

use pi_chord::{
    delta::{Op, Seg, Tracker},
    types::{JsonObject, JsonValue},
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;

use super::{PluginError, Result, codec, invalid, runtime::Invocation, wire};

/// A safe state-edit path segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathSegment {
    /// An object field.
    Field(String),
    /// An array position.
    Index(usize),
}

#[derive(Clone)]
pub(super) struct Source(pub(super) Rc<RefCell<SourceData>>);

pub(super) struct SourceData {
    pub(super) tracker: Tracker,
    pub(super) sequence: u64,
    pub(super) binding: Option<(wire::Owner, wire::SourceId)>,
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Source")
            .field("sequence", &self.0.borrow().sequence)
            .finish_non_exhaustive()
    }
}

/// The sole writable handle for a child-owned producer.
#[derive(Debug)]
pub struct Producer<T> {
    pub(super) source: Source,
    marker: PhantomData<fn() -> T>,
}
impl<T> Clone for Producer<T> {
    fn clone(&self) -> Self {
        Self {
            source: self.source.clone(),
            marker: PhantomData,
        }
    }
}

/// A retained read-only source. Its last value remains readable after retirement.
#[derive(Debug)]
pub struct State<T> {
    pub(super) source: Source,
    marker: PhantomData<fn() -> T>,
}
impl<T> Clone for State<T> {
    fn clone(&self) -> Self {
        Self {
            source: self.source.clone(),
            marker: PhantomData,
        }
    }
}

impl<T: Serialize + DeserializeOwned + 'static> Producer<T> {
    /// Creates an initialized producer, unattached until setup records it.
    ///
    /// # Errors
    /// Rejects values outside the safe JSON domain.
    pub fn new(initial: T) -> Result<Self> {
        let value = serde_json::to_value(initial).map_err(codec)?;
        let _: T = serde_json::from_value(value.clone()).map_err(codec)?;
        let value = to_chord(value)?;
        let mut tracker = Tracker::new(value);
        let _ = tracker.flush();
        Ok(Self {
            source: Source(Rc::new(RefCell::new(SourceData {
                tracker,
                sequence: 0,
                binding: None,
            }))),
            marker: PhantomData,
        })
    }

    /// Retains read access even when the source is not exported as a service member.
    #[must_use]
    pub fn read_only(&self) -> State<T> {
        State {
            source: self.source.clone(),
            marker: PhantomData,
        }
    }

    /// Atomically validates an edit and awaits the host's publication barrier.
    ///
    /// # Errors
    /// Rejects invalid paths or final data, retired ownership, cancellation,
    /// failed acceptance, failed delivery, and uncertain connection loss.
    pub async fn edit_and_publish(
        &self,
        context: &Invocation,
        edit: impl FnOnce(&mut StateEdit) -> Result<()> + 'static,
    ) -> Result<()> {
        let source = self.source.clone();
        context
            .runtime()
            .publish(
                source,
                Box::new(move |tracker| {
                    let mut edit_buffer = StateEdit {
                        shadow: Tracker::new(tracker.value().clone()),
                        commands: Vec::new(),
                    };
                    edit(&mut edit_buffer)?;
                    let _: T = serde_json::from_value(from_chord(edit_buffer.shadow.value())?)
                        .map_err(codec)?;
                    Ok(PreparedEdit {
                        commands: edit_buffer.commands,
                    })
                }),
                context,
            )
            .await
    }

    /// Awaits publication of pending tracked operations. An empty flush emits nothing.
    ///
    /// # Errors
    /// Returns lifecycle, cancellation, acknowledgement, delivery, or connection errors.
    pub async fn flush(&self, context: &Invocation) -> Result<()> {
        context
            .runtime()
            .publish(
                self.source.clone(),
                Box::new(|_| Ok(PreparedEdit::empty())),
                context,
            )
            .await
    }
}

impl<T: DeserializeOwned> State<T> {
    /// Reads the exact source, including its retained value after retirement.
    ///
    /// # Errors
    /// Returns a codec error if the declared data type cannot decode the current value.
    pub fn read(&self) -> Result<T> {
        serde_json::from_value(from_chord(self.source.0.borrow().tracker.value())?).map_err(codec)
    }
}

enum Edit {
    Replace(JsonValue),
    Set(Vec<Seg>, JsonValue),
    Delete(Vec<Seg>),
    Splice(Vec<Seg>, usize, usize, Vec<JsonValue>),
    Length(Vec<Seg>, usize),
}

pub(super) struct PreparedEdit {
    commands: Vec<Edit>,
}
impl PreparedEdit {
    pub(super) const fn empty() -> Self {
        Self {
            commands: Vec::new(),
        }
    }
    pub(super) fn replay(self, tracker: &mut Tracker) -> Result<()> {
        for command in self.commands {
            command.apply(tracker)?;
        }
        Ok(())
    }
}

impl Edit {
    fn apply(&self, tracker: &mut Tracker) -> Result<()> {
        match self {
            Self::Replace(value) => {
                tracker.replace_root(value.clone());
                Ok(())
            }
            Self::Set(path, value) => tracker.set(path, value.clone()).map_err(codec),
            Self::Delete(path) => tracker.delete(path).map_err(codec),
            Self::Splice(path, start, remove, values) => tracker
                .splice(path, *start, *remove, values)
                .map(|_| ())
                .map_err(codec),
            Self::Length(path, length) => tracker.set_length(path, *length).map_err(codec),
        }
    }
}

/// A synchronous edit buffer. Errors leave the authoritative producer unchanged.
pub struct StateEdit {
    shadow: Tracker,
    commands: Vec<Edit>,
}
impl fmt::Debug for StateEdit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateEdit")
            .field("commands", &self.commands.len())
            .finish_non_exhaustive()
    }
}

impl StateEdit {
    fn append(&mut self, command: Edit) -> Result<()> {
        command.apply(&mut self.shadow)?;
        self.commands.push(command);
        Ok(())
    }

    /// Assigns a nested value. An empty path replaces the tracked root.
    ///
    /// # Errors
    /// Rejects unsafe paths, absent parents, holes, and non-JSON values.
    pub fn set<V: Serialize>(&mut self, path: &[PathSegment], value: V) -> Result<()> {
        let value = to_chord(serde_json::to_value(value).map_err(codec)?)?;
        self.append(if path.is_empty() {
            Edit::Replace(value)
        } else {
            Edit::Set(path_segments(path), value)
        })
    }

    /// Deletes an object field.
    ///
    /// # Errors
    /// Rejects root deletion, unsafe paths, absent parents, and array holes.
    pub fn delete(&mut self, path: &[PathSegment]) -> Result<()> {
        self.append(Edit::Delete(path_segments(path)))
    }

    /// Splices an array using chord's bounded index and removal semantics.
    ///
    /// # Errors
    /// Rejects unsafe paths, nonarrays, and non-JSON inserted values.
    pub fn splice<V: Serialize>(
        &mut self,
        path: &[PathSegment],
        start: usize,
        remove: usize,
        values: Vec<V>,
    ) -> Result<()> {
        let values = values
            .into_iter()
            .map(|value| to_chord(serde_json::to_value(value).map_err(codec)?))
            .collect::<Result<_>>()?;
        self.append(Edit::Splice(path_segments(path), start, remove, values))
    }

    /// Truncates an array without introducing holes.
    ///
    /// # Errors
    /// Rejects unsafe paths, nonarrays, and growth that would create holes.
    pub fn set_length(&mut self, path: &[PathSegment], length: usize) -> Result<()> {
        self.append(Edit::Length(path_segments(path), length))
    }
}

fn path_segments(path: &[PathSegment]) -> Vec<Seg> {
    path.iter()
        .map(|segment| match segment {
            PathSegment::Field(field) => Seg::Key(field.clone()),
            PathSegment::Index(index) => Seg::Index(*index),
        })
        .collect()
}

pub(super) fn to_chord(value: Value) -> Result<JsonValue> {
    Ok(match value {
        Value::Null => JsonValue::Null,
        Value::Bool(value) => JsonValue::Bool(value),
        Value::Number(value) => {
            let value = value.as_f64().ok_or_else(|| codec("invalid JSON number"))?;
            if value.fract() == 0.0 && value.abs() > 9_007_199_254_740_991.0 {
                return Err(codec("unsafe JSON integer"));
            }
            JsonValue::number(value).ok_or_else(|| codec("nonfinite JSON number"))?
        }
        Value::String(value) => JsonValue::Str(value),
        Value::Array(values) => {
            JsonValue::Array(values.into_iter().map(to_chord).collect::<Result<_>>()?)
        }
        Value::Object(values) => {
            let mut object = JsonObject::new();
            for (key, value) in values {
                object.set(key, to_chord(value)?);
            }
            JsonValue::Object(object)
        }
    })
}

pub(super) fn from_chord(value: &JsonValue) -> Result<Value> {
    serde_json::from_str(&value.to_json_string()).map_err(codec)
}

fn wire_path(path: Vec<Seg>) -> Vec<wire::Segment> {
    path.into_iter()
        .map(|seg| match seg {
            Seg::Key(key) => wire::Segment::Field(key),
            Seg::Index(index) => wire::Segment::Index(index),
        })
        .collect()
}
fn chord_path(path: Vec<wire::Segment>) -> Vec<Seg> {
    path.into_iter()
        .map(|seg| match seg {
            wire::Segment::Field(key) => Seg::Key(key),
            wire::Segment::Index(index) => Seg::Index(index),
        })
        .collect()
}

pub(super) fn encode_ops(ops: Vec<Op>) -> Result<Vec<wire::Delta>> {
    ops.into_iter()
        .map(|op| {
            Ok(match op {
                Op::Replace(value) => wire::Delta::Replace {
                    value: from_chord(&value)?,
                },
                Op::Set { path, value } => wire::Delta::Set {
                    path: wire_path(path),
                    value: from_chord(&value)?,
                },
                Op::Delete { path } => wire::Delta::Delete {
                    path: wire_path(path),
                },
                Op::Append { path, suffix } => wire::Delta::Append {
                    path: wire_path(path),
                    suffix,
                },
                Op::Truncate { path, count } => wire::Delta::Truncate {
                    path: wire_path(path),
                    count,
                },
                Op::Splice {
                    path,
                    index,
                    remove,
                    items,
                } => wire::Delta::Splice {
                    path: wire_path(path),
                    index,
                    remove,
                    items: items.iter().map(from_chord).collect::<Result<_>>()?,
                },
            })
        })
        .collect()
}

pub(super) fn decode_ops(ops: Vec<wire::Delta>) -> Result<Vec<Op>> {
    ops.into_iter()
        .map(|op| {
            Ok(match op {
                wire::Delta::Replace { value } => Op::Replace(to_chord(value)?),
                wire::Delta::Set { path, value } => Op::Set {
                    path: chord_path(path),
                    value: to_chord(value)?,
                },
                wire::Delta::Delete { path } => Op::Delete {
                    path: chord_path(path),
                },
                wire::Delta::Append { path, suffix } => Op::Append {
                    path: chord_path(path),
                    suffix,
                },
                wire::Delta::Truncate { path, count } => Op::Truncate {
                    path: chord_path(path),
                    count,
                },
                wire::Delta::Splice {
                    path,
                    index,
                    remove,
                    items,
                } => Op::Splice {
                    path: chord_path(path),
                    index,
                    remove,
                    items: items.into_iter().map(to_chord).collect::<Result<_>>()?,
                },
            })
        })
        .collect()
}

impl Source {
    pub(super) fn snapshot(&self) -> Result<wire::Snapshot> {
        let data = self.0.borrow();
        Ok(wire::Snapshot {
            sequence: data.sequence,
            ops: encode_ops(vec![Op::Replace(data.tracker.value().clone())])?,
        })
    }

    pub(super) fn attach(&self, owner: wire::Owner, id: wire::SourceId) -> Result<()> {
        let mut data = self.0.borrow_mut();
        if data.binding.is_some() {
            return Err(invalid("producer is already attached"));
        }
        data.binding = Some((owner, id));
        Ok(())
    }

    pub(super) fn bound(&self) -> Result<(wire::Owner, wire::SourceId)> {
        self.0.borrow().binding.ok_or(PluginError::Retired)
    }
}
