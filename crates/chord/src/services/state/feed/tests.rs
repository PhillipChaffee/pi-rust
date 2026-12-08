use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::rc::Rc;

use super::*;
use crate::context::{background_context, create_context_key, with_context_value};
use crate::delta::{Op, Seg};
use crate::handle::no_error_reporter;
use crate::services::state::{
    IncomingState, MutableReplicatedState, PublicationCommit, PublishedState,
    ReplicatedStateReplica,
};
use crate::test_support::{jo, js};
use crate::types::Unsubscribe;

fn capacity() -> NonZeroUsize {
    let Some(capacity) = NonZeroUsize::new(16) else {
        unreachable!("the fixed capacity is nonzero")
    };
    capacity
}

fn record(events: &Rc<RefCell<Vec<StateFeedEvent>>>) -> StateFeedListener {
    let events = events.clone();
    Rc::new(move |event| events.borrow_mut().push(event.clone()))
}

fn revisions(events: &[StateFeedEvent]) -> Vec<u64> {
    events
        .iter()
        .filter_map(|event| match event {
            StateFeedEvent::Publication(publication, _) => Some(publication.sequence),
            StateFeedEvent::End(_) => None,
        })
        .collect()
}

fn isolated_incoming(
    sequence: u64,
    value: &str,
) -> (crate::facets::preparation::FacetScope, IncomingState) {
    use crate::facets::preparation::{ExecutionDomain, FacetScope};
    let scope = FacetScope::new(ExecutionDomain::isolated());
    let Ok(ingress) = scope.incoming_state(
        StateSnapshot {
            sequence,
            ops: vec![Op::Replace(js(value))],
        },
        no_error_reporter(),
    ) else {
        unreachable!("the base snapshot is valid")
    };
    (scope, ingress)
}

#[test]
fn local_admission_flushes_and_buffers_without_delivering() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(js("initial"));
    let initial = state.admit(capacity())?;
    assert_eq!(initial.snapshot().sequence, 0);
    assert_eq!(initial.snapshot().ops, vec![Op::Replace(js("initial"))]);
    state.mutate(|tracker| tracker.replace_root(js("pending")));
    let pending = PublishedState::from(state.clone()).admit(capacity())?;
    assert_eq!(pending.snapshot().sequence, 1);
    assert_eq!(pending.snapshot().ops, vec![Op::Replace(js("pending"))]);
    let events = Rc::new(RefCell::new(Vec::new()));
    for value in ["second", "third"] {
        state.mutate(|tracker| tracker.replace_root(js(value)));
        state.publish(&background_context())?;
    }
    assert!(events.borrow().is_empty());
    let active = pending.activate(record(&events));
    assert_eq!(revisions(&events.borrow()), vec![2, 3]);
    assert!(format!("{initial:?}").contains("snapshot"));
    assert!(format!("{active:?}").contains("ActiveStateFeed"));
    drop(active);
    state.mutate(|tracker| tracker.replace_root(js("cancelled")));
    state.publish(&background_context())?;
    assert_eq!(revisions(&events.borrow()), vec![2, 3]);
    Ok(())
}

#[test]
fn incoming_preserves_original_operations_context_and_unchanged_final_value()
-> Result<(), ChordError> {
    use crate::facets::preparation::{ExecutionDomain, FacetScope};

    let initial = jo(vec![
        ("text", js("a")),
        ("items", crate::test_support::ja(vec![js("x")])),
    ]);
    let scope = FacetScope::new(ExecutionDomain::isolated());
    let ingress = scope.incoming_state(
        StateSnapshot {
            sequence: 7,
            ops: vec![Op::Replace(initial.clone())],
        },
        no_error_reporter(),
    )?;
    let source = ingress.source();
    let pending = source.admit(capacity())?;
    assert_eq!(pending.snapshot().sequence, 7);
    let ops = vec![
        Op::Append {
            path: vec![Seg::Key("text".into())],
            suffix: "b".into(),
        },
        Op::Splice {
            path: vec![Seg::Key("items".into())],
            index: 0,
            remove: 1,
            items: vec![js("y")],
        },
        Op::Set {
            path: vec![Seg::Key("text".into())],
            value: js("a"),
        },
        Op::Splice {
            path: vec![Seg::Key("items".into())],
            index: 0,
            remove: 1,
            items: vec![js("x")],
        },
    ];
    let key = create_context_key::<String>("feed context");
    let context = with_context_value(&key, "original".into(), &background_context());
    ingress.accept(
        &StatePublication {
            sequence: 8,
            ops: ops.clone(),
        },
        &context,
    )?;
    assert_eq!(source.value(), Some(initial));
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = pending.activate(record(&events));
    let events = events.borrow();
    let [StateFeedEvent::Publication(publication, delivered)] = events.as_slice() else {
        unreachable!("one unchanged-value publication is retained")
    };
    assert_eq!(publication.ops, ops);
    assert_eq!(publication.sequence, 8);
    assert_eq!(delivered.value(&key), Some(&"original".to_string()));
    Ok(())
}

#[test]
fn local_feed_matches_source_batches_including_append_splice_and_set() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(jo(vec![
        ("text", js("hello")),
        ("items", crate::test_support::ja(vec![js("a")])),
        ("other", js("before")),
        ("padding", js(&"p".repeat(400))),
    ]));
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = state.admit(capacity())?.activate(record(&events));
    let originals = Rc::new(RefCell::new(Vec::new()));
    let unsubscribe = state.source_subscribe(Rc::new({
        let originals = originals.clone();
        move |ops, _, _| {
            originals.borrow_mut().push(ops.to_vec());
            Ok(())
        }
    }));
    assert!(
        state
            .mutate(|tracker| { tracker.set(&[Seg::Key("text".into())], js("hello world")) })
            .is_ok()
    );
    assert!(
        state
            .mutate(|tracker| { tracker.push(&[Seg::Key("items".into())], vec![js("b")]) })
            .is_ok()
    );
    assert!(
        state
            .mutate(|tracker| { tracker.set(&[Seg::Key("other".into())], js("after")) })
            .is_ok()
    );
    state.publish(&background_context())?;
    let events = events.borrow();
    let [StateFeedEvent::Publication(publication, _)] = events.as_slice() else {
        unreachable!("one original batch")
    };
    assert_eq!(publication.ops, originals.borrow()[0]);
    assert!(
        publication
            .ops
            .iter()
            .any(|op| matches!(op, Op::Append { .. }))
    );
    assert!(
        publication
            .ops
            .iter()
            .any(|op| matches!(op, Op::Splice { .. }))
    );
    assert!(
        publication
            .ops
            .iter()
            .any(|op| matches!(op, Op::Set { .. }))
    );
    unsubscribe();
    Ok(())
}

#[test]
fn every_feed_keeps_order_when_feed_callback_publishes() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(js("zero"));
    let first = Rc::new(RefCell::new(Vec::new()));
    let second = Rc::new(RefCell::new(Vec::new()));
    let _first = state.admit(capacity())?.activate(Rc::new({
        let state = state.clone();
        let first = first.clone();
        move |event| {
            if let StateFeedEvent::Publication(publication, context) = event {
                first.borrow_mut().push(publication.sequence);
                if publication.sequence == 1 {
                    assert_eq!(state.value(), js("one"));
                    let pending = state.admit(capacity());
                    assert!(pending.is_ok());
                    drop(pending);
                    state.mutate(|tracker| tracker.replace_root(js("two")));
                    assert!(state.publish(context).is_ok());
                }
            }
        }
    }));
    let _second = state.admit(capacity())?.activate(record(&second));
    state.mutate(|tracker| tracker.replace_root(js("one")));
    state.publish(&background_context())?;
    assert_eq!(*first.borrow(), vec![1, 2]);
    assert_eq!(revisions(&second.borrow()), vec![1, 2]);
    Ok(())
}

#[test]
fn source_reentry_and_failure_preserve_collected_feed_history() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(js("zero"));
    let first = Rc::new(RefCell::new(Vec::new()));
    let second = Rc::new(RefCell::new(Vec::new()));
    let _first = state.admit(capacity())?.activate(record(&first));
    let _second = state.admit(capacity())?.activate(record(&second));
    let order = Rc::new(RefCell::new(Vec::new()));
    let unsubscribe = state.source_subscribe(Rc::new({
        let state = state.clone();
        let order = order.clone();
        move |_, sequence, context| {
            order.borrow_mut().push(sequence);
            if sequence == 1 {
                state.mutate(|tracker| tracker.replace_root(js("two")));
                state.publish(context)?;
                order.borrow_mut().push(100);
                return Err(ChordError::Message("delivery failed".into()));
            }
            Ok(())
        }
    }));
    state.mutate(|tracker| tracker.replace_root(js("one")));
    assert!(state.publish(&background_context()).is_err());
    assert_eq!(*order.borrow(), vec![1, 2, 100]);
    assert_eq!(state.sequence(), 2);
    assert_eq!(revisions(&first.borrow()), vec![1, 2]);
    assert_eq!(revisions(&second.borrow()), vec![1, 2]);
    unsubscribe();
    Ok(())
}

#[test]
fn pending_overflow_drains_fixed_history_then_explicit_error() -> Result<(), ChordError> {
    let (_scope, ingress) = isolated_incoming(20, "base");
    let pending = ingress.source().admit(NonZeroUsize::MIN)?;
    for sequence in 21..=23 {
        ingress.accept(
            &StatePublication {
                sequence,
                ops: vec![Op::Replace(js("next"))],
            },
            &background_context(),
        )?;
    }
    ingress.close();
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = pending.activate(record(&events));
    let events = events.borrow();
    assert_eq!(revisions(&events), vec![21]);
    assert!(matches!(
        events.as_slice(),
        [
            StateFeedEvent::Publication(_, _),
            StateFeedEvent::End(StateFeedEnd::Overflow { sequence: 22 })
        ]
    ));
    assert!(ingress.source().admit(capacity()).is_err());
    Ok(())
}

#[test]
fn incoming_delivery_failure_is_accepted_and_close_during_feed_rejects_reentry()
-> Result<(), ChordError> {
    let (_scope, ingress) = isolated_incoming(30, "base");
    let ingress = Rc::new(ingress);
    let source = ingress.source();
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = source.admit(capacity())?.activate(Rc::new({
        let ingress = ingress.clone();
        let events = events.clone();
        move |event| {
            events.borrow_mut().push(event.clone());
            if let StateFeedEvent::Publication(_, context) = event {
                assert!(matches!(
                    ingress.accept_with_status(
                        &StatePublication {
                            sequence: 32,
                            ops: vec![Op::Replace(js("nested"))]
                        },
                        context,
                    ),
                    PublicationCommit::Rejected(_)
                ));
                let pending = ingress.source().admit(capacity());
                assert!(pending.is_ok());
                drop(pending);
                ingress.close();
            }
        }
    }));
    let unsubscribe = source.source_subscribe(Rc::new(|_, _, _| {
        Err(ChordError::Message("source failed".into()))
    }));
    assert!(matches!(
        ingress.accept_with_status(
            &StatePublication {
                sequence: 31,
                ops: vec![Op::Replace(js("accepted"))]
            },
            &background_context(),
        ),
        PublicationCommit::Accepted {
            sequence: 31,
            delivery: Err(_)
        }
    ));
    assert_eq!(source.value(), Some(js("accepted")));
    assert!(matches!(
        events.borrow().as_slice(),
        [
            StateFeedEvent::Publication(_, _),
            StateFeedEvent::End(StateFeedEnd::Retired),
        ]
    ));
    unsubscribe();
    Ok(())
}

#[test]
fn invalid_batches_do_not_enter_feed_and_gaps_retire_it() -> Result<(), ChordError> {
    let (_scope, ingress) = isolated_incoming(5, "base");
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = ingress
        .source()
        .admit(capacity())?
        .activate(record(&events));
    assert!(
        ingress
            .accept(
                &StatePublication {
                    sequence: 6,
                    ops: vec![Op::Set {
                        path: vec![Seg::Key("bad".into())],
                        value: js("bad")
                    }],
                },
                &background_context()
            )
            .is_err()
    );
    assert!(events.borrow().is_empty());
    ingress.accept(
        &StatePublication {
            sequence: 6,
            ops: vec![Op::Replace(js("six"))],
        },
        &background_context(),
    )?;
    assert!(
        ingress
            .accept(
                &StatePublication {
                    sequence: 8,
                    ops: vec![Op::Replace(js("gap"))]
                },
                &background_context()
            )
            .is_err()
    );
    assert!(matches!(
        events.borrow().as_slice(),
        [
            StateFeedEvent::Publication(_, _),
            StateFeedEvent::End(StateFeedEnd::Retired),
        ]
    ));
    assert!(ingress.source().admit(capacity()).is_err());
    Ok(())
}

#[test]
fn replica_replacement_and_clear_retire_exact_incarnations() -> Result<(), ChordError> {
    let replica = ReplicatedStateReplica::new(no_error_reporter());
    let context = background_context();
    assert!(replica.admit(capacity()).is_err());
    replica.hydrate(17, &[Op::Replace(js("first"))], &context)?;
    let pending = replica.admit(capacity())?;
    assert_eq!(pending.snapshot().sequence, 17);
    assert_eq!(pending.snapshot().ops, vec![Op::Replace(js("first"))]);
    replica.update(18, &[Op::Replace(js("last"))], &context)?;
    replica.hydrate(100, &[Op::Replace(js("successor"))], &context)?;
    let old = Rc::new(RefCell::new(Vec::new()));
    let _old = pending.activate(record(&old));
    let new = Rc::new(RefCell::new(Vec::new()));
    let _new = replica.admit(capacity())?.activate(record(&new));
    replica.update(101, &[Op::Replace(js("new"))], &context)?;
    replica.clear();
    replica.clear();
    assert!(matches!(
        old.borrow().as_slice(),
        [
            StateFeedEvent::Publication(StatePublication { sequence: 18, .. }, _),
            StateFeedEvent::End(StateFeedEnd::Retired),
        ]
    ));
    assert!(matches!(
        new.borrow().as_slice(),
        [
            StateFeedEvent::Publication(StatePublication { sequence: 101, .. }, _),
            StateFeedEvent::End(StateFeedEnd::Retired),
        ]
    ));
    Ok(())
}

#[test]
fn replica_original_batches_validate_before_collection() -> Result<(), ChordError> {
    let replica = ReplicatedStateReplica::new(no_error_reporter());
    let context = background_context();
    replica.hydrate(9, &[Op::Replace(jo(vec![("text", js("a"))]))], &context)?;
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = replica.admit(capacity())?.activate(record(&events));
    assert!(
        replica
            .update(
                10,
                &[Op::Append {
                    path: vec![Seg::Key("absent".into())],
                    suffix: "bad".into(),
                }],
                &context
            )
            .is_err()
    );
    let ops = vec![
        Op::Append {
            path: vec![Seg::Key("text".into())],
            suffix: "b".into(),
        },
        Op::Set {
            path: vec![Seg::Key("text".into())],
            value: js("a"),
        },
    ];
    replica.update(10, &ops, &context)?;
    assert_eq!(replica.value(), Some(jo(vec![("text", js("a"))])));
    assert!(
        replica
            .update(12, &[Op::Replace(js("gap"))], &context)
            .is_err()
    );
    let events = events.borrow();
    let [
        StateFeedEvent::Publication(publication, _),
        StateFeedEvent::End(StateFeedEnd::Retired),
    ] = events.as_slice()
    else {
        unreachable!("validated batch followed by gap retirement")
    };
    assert_eq!(publication.ops, ops);
    Ok(())
}

#[test]
fn feed_can_drop_itself_and_unsubscribe_values_without_producer_borrows() -> Result<(), ChordError>
{
    let replica = ReplicatedStateReplica::new(no_error_reporter());
    let context = background_context();
    replica.hydrate(0, &[Op::Replace(js("base"))], &context)?;
    let value_unsubscribe: Rc<RefCell<Option<Unsubscribe>>> = Rc::new(RefCell::new(None));
    *value_unsubscribe.borrow_mut() = Some(replica.subscribe(Rc::new({
        let replica = replica.clone();
        move |_, _, _| {
            let _value = replica.value();
        }
    })));
    let slot: Rc<RefCell<Option<ActiveStateFeed>>> = Rc::new(RefCell::new(None));
    *slot.borrow_mut() = Some(replica.admit(capacity())?.activate(Rc::new({
        let slot = Rc::downgrade(&slot);
        let value_unsubscribe = value_unsubscribe.clone();
        let replica = replica.clone();
        move |_| {
            assert!(replica.value().is_some());
            if let Some(unsubscribe) = value_unsubscribe.borrow_mut().take() {
                unsubscribe();
            }
            if let Some(slot) = slot.upgrade() {
                let active = slot.borrow_mut().take();
                drop(active);
            }
            replica.clear();
        }
    })));
    replica.update(1, &[Op::Replace(js("one"))], &context)?;
    assert!(slot.borrow().is_none());
    assert!(replica.value().is_none());
    Ok(())
}

#[test]
fn dropping_registrations_releases_context_and_listener_resources() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(js("base"));
    let pending = state.admit(capacity())?;
    let resource = std::sync::Arc::new(());
    let weak_context = std::sync::Arc::downgrade(&resource);
    let key = create_context_key::<std::sync::Arc<()>>("retained");
    let context = with_context_value(&key, resource, &background_context());
    state.mutate(|tracker| tracker.replace_root(js("one")));
    state.publish(&context)?;
    drop(context);
    assert!(weak_context.upgrade().is_some());
    drop(pending);
    assert!(weak_context.upgrade().is_none());
    let resource = Rc::new(());
    let weak = Rc::downgrade(&resource);
    let active = state.admit(capacity())?.activate(Rc::new(move |_| {
        assert_eq!(Rc::strong_count(&resource), 1);
    }));
    drop(active);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn feed_does_not_keep_producer_alive_and_retirement_releases_listener() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(js("base"));
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = state.admit(capacity())?.activate(record(&events));
    drop(state);
    assert!(matches!(
        events.borrow().as_slice(),
        [StateFeedEvent::End(StateFeedEnd::Retired)]
    ));
    let replica = ReplicatedStateReplica::new(no_error_reporter());
    replica.hydrate(0, &[Op::Replace(js("base"))], &background_context())?;
    let resource = Rc::new(());
    let weak = Rc::downgrade(&resource);
    let _active = replica.admit(capacity())?.activate(Rc::new({
        let replica = replica.clone();
        move |_| {
            assert_eq!(Rc::strong_count(&resource), 1);
            let _value = replica.value();
        }
    }));
    replica.clear();
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn panicked_feed_reports_and_closes_without_stopping_other_feeds() -> Result<(), ChordError> {
    use crate::facets::preparation::{ExecutionDomain, FacetScope};

    let errors = Rc::new(RefCell::new(Vec::new()));
    let scope = FacetScope::new(ExecutionDomain::isolated());
    let ingress = scope.incoming_state(
        StateSnapshot {
            sequence: 0,
            ops: vec![Op::Replace(js("base"))],
        },
        Rc::new({
            let errors = errors.clone();
            move |error| errors.borrow_mut().push(error.to_string())
        }),
    )?;
    #[allow(
        clippy::panic,
        reason = "the feed panic is caught and reported by delivery"
    )]
    let _panicked = ingress
        .source()
        .admit(capacity())?
        .activate(Rc::new(|_| panic!("feed boom")));
    let events = Rc::new(RefCell::new(Vec::new()));
    let _healthy = ingress
        .source()
        .admit(capacity())?
        .activate(record(&events));
    for sequence in 1..=2 {
        ingress.accept(
            &StatePublication {
                sequence,
                ops: vec![Op::Replace(js("next"))],
            },
            &background_context(),
        )?;
    }
    assert_eq!(errors.borrow().as_slice(), &["feed boom"]);
    assert_eq!(revisions(&events.borrow()), vec![1, 2]);
    Ok(())
}

#[test]
#[allow(clippy::panic, reason = "exercise feed reporter panic containment")]
fn panicked_feed_reporter_does_not_stop_committed_delivery() -> Result<(), ChordError> {
    let reports = Rc::new(RefCell::new(Vec::new()));
    let replica = ReplicatedStateReplica::new(Rc::new({
        let reports = reports.clone();
        move |error| {
            reports.borrow_mut().push(error.to_string());
            panic!("reporter boom");
        }
    }));
    let context = background_context();
    replica.hydrate(0, &[Op::Replace(js("base"))], &context)?;
    let _panicked = replica
        .admit(capacity())?
        .activate(Rc::new(|_| panic!("feed boom")));
    let events = Rc::new(RefCell::new(Vec::new()));
    let _healthy = replica.admit(capacity())?.activate(record(&events));
    for sequence in 1..=2 {
        replica.update(sequence, &[Op::Replace(js("next"))], &context)?;
    }
    assert_eq!(reports.borrow().as_slice(), &["feed boom"]);
    assert_eq!(revisions(&events.borrow()), vec![1, 2]);
    Ok(())
}

#[test]
#[allow(
    clippy::panic,
    reason = "the subprocess isolates a possible double-unwind abort"
)]
fn feed_reporter_panic_during_producer_unwind_is_contained() -> Result<(), ChordError> {
    const CHILD: &str = "PI_CHORD_FEED_UNWIND_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let Some((_, test_name)) = concat!(
            module_path!(),
            "::feed_reporter_panic_during_producer_unwind_is_contained"
        )
        .split_once("::") else {
            unreachable!("the test module includes the crate prefix")
        };
        let output = std::process::Command::new(
            std::env::current_exe().map_err(|error| ChordError::Message(error.to_string()))?,
        )
        .args(["--exact", test_name, "--nocapture"])
        .env(CHILD, "1")
        .output()
        .map_err(|error| ChordError::Message(error.to_string()))?;
        assert!(output.status.success(), "unwind fixture failed: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
            "the subprocess must execute its selected fixture: {output:?}"
        );
        return Ok(());
    }
    let reports = Rc::new(RefCell::new(Vec::new()));
    let replica = ReplicatedStateReplica::new(Rc::new({
        let reports = reports.clone();
        move |error| {
            reports.borrow_mut().push(error.to_string());
            panic!("original reporter panic");
        }
    }));
    let context = background_context();
    replica.hydrate(0, &[Op::Replace(js("base"))], &context)?;
    let unsubscribe = replica.subscribe(Rc::new(|_, _, delivery| {
        assert!(delivery.sequence != 1, "value boom");
    }));
    let _panicked = replica
        .admit(capacity())?
        .activate(Rc::new(|_| panic!("feed boom")));
    let events = Rc::new(RefCell::new(Vec::new()));
    let _healthy = replica.admit(capacity())?.activate(record(&events));
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        replica.update(1, &[Op::Replace(js("one"))], &context)
    }));
    let Err(panic) = result else {
        unreachable!("the original value reporter panic must propagate")
    };
    assert_eq!(panic_message(&*panic), "original reporter panic");
    assert_eq!(reports.borrow().as_slice(), &["value boom", "feed boom"]);
    assert_eq!(replica.value(), Some(js("one")));
    assert_eq!(revisions(&events.borrow()), vec![1]);
    unsubscribe();
    replica.update(2, &[Op::Replace(js("two"))], &context)?;
    assert_eq!(revisions(&events.borrow()), vec![1, 2]);
    Ok(())
}

#[test]
fn active_reentry_overflow_is_terminal_without_rejecting_commits() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(js("zero"));
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = state.admit(NonZeroUsize::MIN)?.activate(Rc::new({
        let state = state.clone();
        let events = events.clone();
        move |event| {
            events.borrow_mut().push(event.clone());
            if let StateFeedEvent::Publication(publication, context) = event
                && publication.sequence == 1
            {
                for value in ["two", "three"] {
                    state.mutate(|tracker| tracker.replace_root(js(value)));
                    assert!(state.publish(context).is_ok());
                }
            }
        }
    }));
    state.mutate(|tracker| tracker.replace_root(js("one")));
    state.publish(&background_context())?;
    state.mutate(|tracker| tracker.replace_root(js("four")));
    state.publish(&background_context())?;
    assert_eq!(state.sequence(), 4);
    assert!(matches!(
        events.borrow().as_slice(),
        [
            StateFeedEvent::Publication(StatePublication { sequence: 1, .. }, _),
            StateFeedEvent::Publication(StatePublication { sequence: 2, .. }, _),
            StateFeedEvent::End(StateFeedEnd::Overflow { sequence: 3 }),
        ]
    ));
    Ok(())
}

#[test]
fn dropping_one_registration_leaves_others_and_emits_no_terminal() -> Result<(), ChordError> {
    let (_scope, ingress) = isolated_incoming(0, "base");
    let source = ingress.source();
    let pending = source.admit(capacity())?;
    let cancelled = Rc::new(RefCell::new(Vec::new()));
    let active = source.admit(capacity())?.activate(record(&cancelled));
    let surviving = Rc::new(RefCell::new(Vec::new()));
    let _surviving = source.admit(capacity())?.activate(record(&surviving));
    drop(pending);
    drop(active);
    ingress.accept(
        &StatePublication {
            sequence: 1,
            ops: vec![Op::Replace(js("one"))],
        },
        &background_context(),
    )?;
    ingress.close();
    ingress.close();
    assert!(cancelled.borrow().is_empty());
    assert!(matches!(
        surviving.borrow().as_slice(),
        [
            StateFeedEvent::Publication(_, _),
            StateFeedEvent::End(StateFeedEnd::Retired)
        ]
    ));
    Ok(())
}

#[test]
fn scope_retirement_ends_retained_active_and_pending_incoming_feeds() -> Result<(), ChordError> {
    let (scope, ingress) = isolated_incoming(0, "base");
    let ingress = Rc::new(ingress);
    let source = ingress.source();
    let pending = source.admit(capacity())?;
    let events = Rc::new(RefCell::new(Vec::new()));
    let completed = Rc::new(Cell::new(false));
    let _active = source.admit(capacity())?.activate(Rc::new({
        let source = source.clone();
        let ingress = ingress.clone();
        let scope = scope.clone();
        let events = events.clone();
        let completed = completed.clone();
        move |event| {
            events.borrow_mut().push(event.clone());
            if matches!(event, StateFeedEvent::End(StateFeedEnd::Retired)) {
                assert!(scope.retirement_signal().aborted());
                assert_eq!(source.value(), Some(js("one")));
                assert!(source.admit(capacity()).is_err());
                assert!(source.snapshot().is_err());
                assert!(matches!(
                    ingress.accept_with_status(
                        &StatePublication {
                            sequence: 2,
                            ops: vec![Op::Replace(js("rejected"))],
                        },
                        &background_context(),
                    ),
                    PublicationCommit::Rejected(_)
                ));
                assert!(
                    scope
                        .incoming_state(
                            StateSnapshot {
                                sequence: 0,
                                ops: vec![Op::Replace(js("rejected"))],
                            },
                            no_error_reporter(),
                        )
                        .is_err()
                );
                scope.retire();
                ingress.close();
                completed.set(true);
            }
        }
    }));
    ingress.accept(
        &StatePublication {
            sequence: 1,
            ops: vec![Op::Replace(js("one"))],
        },
        &background_context(),
    )?;
    scope.retire();
    assert!(completed.get(), "the reentrant terminal callback completed");
    scope.retire();
    ingress.close();
    let pending_events = Rc::new(RefCell::new(Vec::new()));
    let _pending = pending.activate(record(&pending_events));
    for events in [&events, &pending_events] {
        assert!(matches!(
            events.borrow().as_slice(),
            [
                StateFeedEvent::Publication(StatePublication { sequence: 1, .. }, _),
                StateFeedEvent::End(StateFeedEnd::Retired),
            ]
        ));
    }
    assert_eq!(source.value(), Some(js("one")));
    Ok(())
}

#[test]
fn scope_retirement_during_source_delivery_preserves_commit_status() -> Result<(), ChordError> {
    let (scope, ingress) = isolated_incoming(0, "base");
    let source = ingress.source();
    let pending = source.admit(capacity())?;
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = source.admit(capacity())?.activate(record(&events));
    let called = Rc::new(Cell::new(false));
    let unsubscribe = source.source_subscribe(Rc::new({
        let source = source.clone();
        let called = called.clone();
        move |_, sequence, _| {
            assert_eq!(sequence, 1);
            assert_eq!(source.value(), Some(js("one")));
            scope.retire();
            called.set(true);
            Err(ChordError::Message("source delivery failed".into()))
        }
    }));
    let result = ingress.accept_with_status(
        &StatePublication {
            sequence: 1,
            ops: vec![Op::Replace(js("one"))],
        },
        &background_context(),
    );
    assert!(called.get());
    let PublicationCommit::Accepted {
        sequence: 1,
        delivery: Err(error),
    } = result
    else {
        unreachable!("retirement cannot undo the accepted revision or its delivery failure")
    };
    assert_eq!(error.to_string(), "source delivery failed");
    let pending_events = Rc::new(RefCell::new(Vec::new()));
    let _pending = pending.activate(record(&pending_events));
    for events in [&events, &pending_events] {
        assert!(matches!(
            events.borrow().as_slice(),
            [
                StateFeedEvent::Publication(StatePublication { sequence: 1, .. }, _),
                StateFeedEvent::End(StateFeedEnd::Retired),
            ]
        ));
    }
    unsubscribe();
    Ok(())
}

#[test]
fn scope_retirement_registry_does_not_retain_incoming_source() -> Result<(), ChordError> {
    let (scope, ingress) = isolated_incoming(0, "base");
    let source = ingress.source();
    let super::super::PublicationSource::Incoming(inner) = &source.0 else {
        unreachable!("the fixture creates incoming state")
    };
    let weak = Rc::downgrade(inner);
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = source.admit(capacity())?.activate(record(&events));
    drop(ingress);
    drop(source);
    assert!(weak.upgrade().is_none());
    scope.retire();
    scope.retire();
    assert!(matches!(
        events.borrow().as_slice(),
        [StateFeedEvent::End(StateFeedEnd::Retired)]
    ));
    Ok(())
}

#[test]
fn value_delivery_remains_synchronous_and_reentrant_with_feeds() -> Result<(), ChordError> {
    let state = MutableReplicatedState::new(js("base"));
    let values = Rc::new(RefCell::new(Vec::new()));
    let unsubscribe = state.subscribe(Rc::new({
        let values = values.clone();
        let state = state.clone();
        move |value, _, delivery| {
            assert_eq!(*value, state.value());
            let pending = state.admit(capacity());
            assert!(pending.is_ok());
            drop(pending);
            values.borrow_mut().push(delivery.sequence);
        }
    }))?;
    assert_eq!(*values.borrow(), vec![0]);
    let events = Rc::new(RefCell::new(Vec::new()));
    let _active = state.admit(capacity())?.activate(record(&events));
    state.mutate(|tracker| tracker.replace_root(js("one")));
    state.publish(&background_context())?;
    assert_eq!(*values.borrow(), vec![0, 1]);
    assert_eq!(revisions(&events.borrow()), vec![1]);
    unsubscribe();
    Ok(())
}

#[test]
fn unsubscribe_drops_captured_resources_outside_replica_lock() -> Result<(), ChordError> {
    struct ReadOnDrop(ReplicatedStateReplica, Rc<Cell<bool>>);

    impl ReadOnDrop {
        fn read(&self) {
            assert!(self.0.value().is_some());
        }
    }

    impl Drop for ReadOnDrop {
        fn drop(&mut self) {
            self.read();
            self.1.set(true);
        }
    }

    let replica = ReplicatedStateReplica::new(no_error_reporter());
    replica.hydrate(0, &[Op::Replace(js("base"))], &background_context())?;
    let dropped = Rc::new(Cell::new(false));
    let resource = ReadOnDrop(replica.clone(), dropped.clone());
    let unsubscribe = replica.subscribe(Rc::new(move |_, _, _| resource.read()));
    unsubscribe();
    assert!(dropped.get());
    Ok(())
}
