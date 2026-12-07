use super::*;
use crate::test_support::js;
use std::cell::RefCell;

#[test]
fn spells_the_state_surfaces() {
    let source = MutableReplicatedState::new(js("initial"));
    assert!(format!("{source:?}").contains("initial"));
    let replica = ReplicatedStateReplica::new(no_error_reporter());
    assert!(format!("{replica:?}").contains("sequence"));
}

#[test]
fn replicas_hydrate_a_base_batch_then_reject_out_of_order_updates() {
    let errors: Rc<RefCell<Vec<ChordError>>> = Rc::new(RefCell::new(Vec::new()));
    let report: ErrorReporter = {
        let errors = errors.clone();
        Rc::new(move |error: &ChordError| {
            errors.borrow_mut().push(error.clone());
        })
    };
    let replica = ReplicatedStateReplica::new(report);
    let context = background_context();
    // Updates before hydration reject.
    let Err(error) = replica.update(1, &[Op::Replace(js("one"))], &context) else {
        unreachable!("an unhydrated update rejects")
    };
    assert!(error.to_string().contains("before hydration"));
    // A non-base batch rejects hydration.
    let Err(error) = replica.hydrate(
        0,
        &[Op::Set {
            path: vec![crate::delta::Seg::Key("a".to_string())],
            value: js("one"),
        }],
        &context,
    ) else {
        unreachable!("a non-base batch rejects")
    };
    assert!(error.to_string().contains("not a base operation batch"));
    // Hydration publishes to subscribers, and the panic of one listener
    // is reported rather than propagated.
    #[allow(
        clippy::panic,
        reason = "the panicked listener is the case's subject; the delivery reports it"
    )]
    let _unsubscribe = replica.subscribe(Rc::new({
        move |_value: &JsonValue, _context: &Context, _delivery: &ReplicatedStateDelivery| {
            panic!("listener boom");
        }
    }));
    assert!(
        replica
            .hydrate(0, &[Op::Replace(js("hydrated"))], &context)
            .is_ok()
    );
    let reported = errors.borrow().clone();
    assert!(
        reported
            .iter()
            .any(|error| error.to_string().contains("listener boom")),
        "the listener panic is reported: {reported:?}"
    );
}

#[test]
fn panic_payloads_spell_their_message() {
    let payload = panic_message(&"str boom");
    assert_eq!(payload, "str boom");
    let payload = panic_message(&String::from("string boom"));
    assert_eq!(payload, "string boom");
    let payload = panic_message(&7u32);
    assert_eq!(payload, String::new());
    let reporter = default_reporter();
    reporter(&ChordError::Message("dropped".to_string()));
}

fn isolated_incoming(sequence: u64, value: &str) -> (FacetScope, IncomingState) {
    use crate::facets::preparation::ExecutionDomain;

    let scope = FacetScope::new(ExecutionDomain::isolated());
    let Ok(ingress) = scope.incoming_state(
        StateSnapshot {
            sequence,
            ops: vec![Op::Replace(js(value))],
        },
        no_error_reporter(),
    ) else {
        unreachable!("base snapshot hydrates")
    };
    (scope, ingress)
}

#[test]
fn incoming_accept_with_status_preserves_revision_on_source_delivery_failure() {
    use std::cell::Cell;

    let (_scope, ingress) = isolated_incoming(10, "base");
    let source = ingress.source();
    let fail_next = Rc::new(Cell::new(true));
    let seen_sources = Rc::new(RefCell::new(Vec::<u64>::new()));
    let _source_unsub = source.source_subscribe(Rc::new({
        let fail_next = Rc::clone(&fail_next);
        let seen_sources = Rc::clone(&seen_sources);
        move |_ops, sequence, _context| {
            seen_sources.borrow_mut().push(sequence);
            if fail_next.replace(false) {
                return Err(ChordError::Message("source delivery failed".into()));
            }
            Ok(())
        }
    }));
    let seen_values = Rc::new(RefCell::new(Vec::<(u64, JsonValue)>::new()));
    let Ok(_value_unsub) = source.subscribe(Rc::new({
        let seen_values = Rc::clone(&seen_values);
        move |value, _context, delivery| {
            seen_values
                .borrow_mut()
                .push((delivery.sequence, value.clone()));
        }
    })) else {
        unreachable!("subscribe hydrates")
    };

    let context = background_context();
    let commit = ingress.accept_with_status(
        &StatePublication {
            sequence: 11,
            ops: vec![Op::Replace(js("rev11"))],
        },
        &context,
    );
    assert!(matches!(
        commit,
        PublicationCommit::Accepted {
            sequence: 11,
            delivery: Err(ref error),
        } if error.to_string().contains("source delivery failed")
    ));
    assert_eq!(source.value(), Some(js("rev11")));
    let Ok(snapshot) = source.snapshot() else {
        unreachable!("accepted revision keeps snapshot live")
    };
    assert_eq!(snapshot.sequence, 11);
    assert_eq!(seen_values.borrow().len(), 1);

    let commit = ingress.accept_with_status(
        &StatePublication {
            sequence: 12,
            ops: vec![Op::Replace(js("rev12"))],
        },
        &context,
    );
    assert!(matches!(
        commit,
        PublicationCommit::Accepted {
            sequence: 12,
            delivery: Ok(()),
        }
    ));
    assert_eq!(seen_values.borrow().last(), Some(&(12, js("rev12"))));

    // Plain `accept` projects delivery failure as Err while preserving revision 13.
    fail_next.set(true);
    let Err(error) = ingress.accept(
        &StatePublication {
            sequence: 13,
            ops: vec![Op::Replace(js("rev13"))],
        },
        &context,
    ) else {
        unreachable!("accept projects delivery failure")
    };
    assert!(error.to_string().contains("source delivery failed"));
    assert_eq!(source.value(), Some(js("rev13")));

    // Malformed operations reject pre-commit without consuming revision 14.
    let commit = ingress.accept_with_status(
        &StatePublication {
            sequence: 14,
            ops: vec![Op::Set {
                path: vec![crate::delta::Seg::Key("bad".into())],
                value: js("nope"),
            }],
        },
        &context,
    );
    assert!(matches!(commit, PublicationCommit::Rejected(_)));
    assert!(commit.into_result().is_err());
    assert_eq!(source.value(), Some(js("rev13")));
    assert_eq!(seen_sources.borrow().as_slice(), &[11, 12, 13]);
}

#[test]
fn incoming_accept_with_status_rejects_reentry_and_keeps_commit_on_mid_delivery_close() {
    use std::cell::Cell;

    let (_scope, ingress) = isolated_incoming(13, "rev13");
    let source = ingress.source();
    let ingress_rc = Rc::new(ingress);
    let reentrant_rejected = Rc::new(Cell::new(false));
    let close_on_seq = Rc::new(Cell::new(Option::<u64>::None));
    let trailing_updates = Rc::new(Cell::new(0_u32));

    let Ok(_primary_unsub) = source.subscribe(Rc::new({
        let ingress_rc = Rc::clone(&ingress_rc);
        let reentrant_rejected = Rc::clone(&reentrant_rejected);
        let close_on_seq = Rc::clone(&close_on_seq);
        move |_value, context, delivery| {
            if delivery.sequence == 14 {
                let nested = ingress_rc.accept_with_status(
                    &StatePublication {
                        sequence: 15,
                        ops: vec![Op::Replace(js("reentrant"))],
                    },
                    context,
                );
                reentrant_rejected.set(matches!(nested, PublicationCommit::Rejected(_)));
            }
            if close_on_seq.get() == Some(delivery.sequence) {
                ingress_rc.close();
            }
        }
    })) else {
        unreachable!("primary subscribe hydrates")
    };
    let Ok(_trailing_unsub) = source.subscribe(Rc::new({
        let trailing_updates = Rc::clone(&trailing_updates);
        move |_value, _context, delivery| {
            if delivery.kind == ReplicatedStateDeliveryKind::Update {
                trailing_updates.set(trailing_updates.get() + 1);
            }
        }
    })) else {
        unreachable!("trailing subscribe hydrates")
    };

    let context = background_context();
    let commit = ingress_rc.accept_with_status(
        &StatePublication {
            sequence: 14,
            ops: vec![Op::Replace(js("rev14"))],
        },
        &context,
    );
    assert!(matches!(
        commit,
        PublicationCommit::Accepted {
            sequence: 14,
            delivery: Ok(()),
        }
    ));
    assert!(reentrant_rejected.get());
    assert_eq!(trailing_updates.get(), 1);

    // Closing ingress during delivery halts trailing listeners, keeps commit Accepted,
    // rejects later batches and snapshots, and preserves retained read-only values.
    close_on_seq.set(Some(15));
    let commit = ingress_rc.accept_with_status(
        &StatePublication {
            sequence: 15,
            ops: vec![Op::Replace(js("rev15"))],
        },
        &context,
    );
    assert!(matches!(
        commit,
        PublicationCommit::Accepted {
            sequence: 15,
            delivery: Ok(()),
        }
    ));
    assert_eq!(trailing_updates.get(), 1);
    assert_eq!(source.value(), Some(js("rev15")));
    assert!(source.snapshot().is_err());
    assert!(source.subscribe(Rc::new(|_, _, _| {})).is_err());
    let late = ingress_rc.accept_with_status(
        &StatePublication {
            sequence: 16,
            ops: vec![Op::Replace(js("late"))],
        },
        &context,
    );
    assert!(matches!(late, PublicationCommit::Rejected(_)));
    assert_eq!(source.value(), Some(js("rev15")));
}

#[test]
fn retired_scope_rejects_incoming_accept_with_status_before_commit() {
    let (scope, ingress) = isolated_incoming(1, "live");
    scope.retire();
    let commit = ingress.accept_with_status(
        &StatePublication {
            sequence: 2,
            ops: vec![Op::Replace(js("after-retire"))],
        },
        &background_context(),
    );
    assert!(matches!(
        commit,
        PublicationCommit::Rejected(ref error) if error.to_string().contains("retired")
    ));
    assert_eq!(ingress.source().value(), Some(js("live")));
}
