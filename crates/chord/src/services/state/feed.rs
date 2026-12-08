//! Exact-source feeds do not select providers or grant graph/scope authority.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::panic::AssertUnwindSafe;
use std::rc::{Rc, Weak};

use super::{StatePublication, StateSnapshot, panic_message};
use crate::context::Context;
use crate::errors::ChordError;
use crate::handle::ErrorReporter;

/// Why an exact producer feed ended. Collected revisions precede this event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateFeedEnd {
    /// The producer was cleared, replaced, closed, or destroyed.
    Retired,
    /// The bounded queue could not retain this revision. No later revisions arrive.
    Overflow {
        /// First revision not retained.
        sequence: u64,
    },
}

/// Original operations and context, or the feed's single terminal notification.
#[derive(Clone, Debug)]
pub enum StateFeedEvent {
    /// An accepted producer revision, never diffed from a value.
    Publication(StatePublication, Context),
    /// No more publications can arrive on this registration.
    End(StateFeedEnd),
}

/// Infallible delivery; a panic closes the feed and is reported when available.
pub type StateFeedListener = Rc<dyn Fn(&StateFeedEvent)>;

/// An admitted exact-source feed with a fixed baseline and bounded pending history.
///
/// This feed invokes no callback before activation. Retirement before activation
/// retains the collected history and terminal event. Dropping cancels silently.
/// This handle is not a selected-provider or graph-lifetime capability.
pub struct PendingStateFeed {
    snapshot: StateSnapshot,
    registration: Registration,
}

impl std::fmt::Debug for PendingStateFeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingStateFeed")
            .field("snapshot", &self.snapshot)
            .finish_non_exhaustive()
    }
}

impl PendingStateFeed {
    /// Immutable admission baseline, including the producer's accepted sequence.
    #[must_use]
    pub const fn snapshot(&self) -> &StateSnapshot {
        &self.snapshot
    }

    /// Consumes admission and synchronously drains retained history, then listens.
    ///
    /// An already-ended admission drains its fixed history and terminal event;
    /// it never attaches to a successor producer. Listener panics cancel delivery.
    /// The admitted capacity also bounds reentrant buffering after activation.
    #[must_use]
    pub fn activate(self, listener: StateFeedListener) -> ActiveStateFeed {
        let registration = self.registration;
        registration.0.state.borrow_mut().listener = Delivery::Active(listener);
        registration.0.drain();
        ActiveStateFeed { registration }
    }
}

/// An exact registration. Dropping cancels without a terminal callback.
pub struct ActiveStateFeed {
    registration: Registration,
}

impl std::fmt::Debug for ActiveStateFeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActiveStateFeed")
            .field("draining", &self.registration.0.draining.get())
            .finish_non_exhaustive()
    }
}

struct Registration(Rc<Feed>);

impl Drop for Registration {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

enum Delivery {
    Pending,
    Active(StateFeedListener),
    Closed,
}

struct FeedState {
    listener: Delivery,
    queue: VecDeque<(StatePublication, Context)>,
    end: Option<StateFeedEnd>,
}

struct Feed {
    state: RefCell<FeedState>,
    capacity: NonZeroUsize,
    draining: Cell<bool>,
    reporter: ErrorReporter,
}

impl Feed {
    fn collect(&self, publication: &StatePublication, context: &Context) {
        let mut state = self.state.borrow_mut();
        if state.end.is_some() || matches!(state.listener, Delivery::Closed) {
            return;
        }
        if state.queue.len() == self.capacity.get() {
            state.end = Some(StateFeedEnd::Overflow {
                sequence: publication.sequence,
            });
        } else {
            state
                .queue
                .push_back((publication.clone(), context.clone()));
        }
    }

    fn retire(&self) {
        let mut state = self.state.borrow_mut();
        if !matches!(state.listener, Delivery::Closed) && state.end.is_none() {
            state.end = Some(StateFeedEnd::Retired);
        }
    }

    fn cancel(&self) {
        let removed = {
            let mut state = self.state.borrow_mut();
            let listener = std::mem::replace(&mut state.listener, Delivery::Closed);
            (listener, std::mem::take(&mut state.queue), state.end.take())
        };
        drop(removed);
    }

    fn next(&self) -> Option<(StateFeedListener, StateFeedEvent)> {
        let mut state = self.state.borrow_mut();
        let Delivery::Active(listener) = &state.listener else {
            return None;
        };
        let listener = listener.clone();
        let event = if let Some((publication, context)) = state.queue.pop_front() {
            StateFeedEvent::Publication(publication, context)
        } else {
            StateFeedEvent::End(state.end.take()?)
        };
        Some((listener, event))
    }

    fn drain(&self) {
        struct Reset<'a>(&'a Cell<bool>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        if self.draining.replace(true) {
            return;
        }
        let _reset = Reset(&self.draining);
        while let Some((listener, event)) = self.next() {
            let terminal = matches!(event, StateFeedEvent::End(_));
            if terminal {
                self.cancel();
            }
            if let Err(panic) = std::panic::catch_unwind(AssertUnwindSafe(|| listener(&event))) {
                self.cancel();
                // Delivery also runs from Drop during a producer listener's unwind.
                // A failed reporter must neither double-unwind nor starve other feeds.
                let _report = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    (self.reporter)(&ChordError::Message(panic_message(&*panic)));
                }));
                break;
            }
        }
    }
}

#[derive(Default)]
pub(super) struct FeedRegistry(Vec<Weak<Feed>>);

impl FeedRegistry {
    pub(super) fn admit(
        &mut self,
        snapshot: StateSnapshot,
        capacity: NonZeroUsize,
        reporter: ErrorReporter,
    ) -> PendingStateFeed {
        self.0.retain(|feed| feed.strong_count() != 0);
        let feed = Rc::new(Feed {
            state: RefCell::new(FeedState {
                listener: Delivery::Pending,
                queue: VecDeque::new(),
                end: None,
            }),
            capacity,
            draining: Cell::new(false),
            reporter,
        });
        self.0.push(Rc::downgrade(&feed));
        PendingStateFeed {
            snapshot,
            registration: Registration(feed),
        }
    }

    pub(super) fn collect(
        &mut self,
        publication: &StatePublication,
        context: &Context,
    ) -> FeedDrain {
        let feeds = self.live();
        for feed in &feeds {
            feed.collect(publication, context);
        }
        FeedDrain(feeds)
    }

    fn live(&mut self) -> Vec<Rc<Feed>> {
        self.0.retain(|feed| feed.strong_count() != 0);
        self.0.iter().filter_map(Weak::upgrade).collect()
    }

    pub(super) fn retire(self) {
        drop(self);
    }
}

impl Drop for FeedRegistry {
    fn drop(&mut self) {
        let feeds = self.live();
        for feed in &feeds {
            feed.retire();
        }
        drop(FeedDrain(feeds));
    }
}

pub(super) struct FeedDrain(Vec<Rc<Feed>>);

impl Drop for FeedDrain {
    fn drop(&mut self) {
        for feed in &self.0 {
            feed.drain();
        }
    }
}

#[cfg(test)]
mod tests;
