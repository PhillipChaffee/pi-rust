#![expect(clippy::expect_used, reason = "fixture failures must panic the test")]

use super::super::{RetainedMetadata, SlotState, Status};
use crate::extensions::host::v2::*;
use serde_json::Value;

fn call(id: u64) -> CallId {
    CallId::new(id).expect("call")
}

fn generation(id: u64) -> Generation {
    Generation::new(id).expect("generation")
}

fn access(id: u64, epoch: u64) -> Access {
    Access {
        call: call(id),
        scope: ScopeId::Dispatch(call(id)),
        generation: generation(epoch),
    }
}

fn apply(validator: &mut Validator, frame: &Frame) {
    assert_eq!(
        validator
            .accept(super::super::frame_direction(frame), frame)
            .expect("accepted"),
        Acceptance::Accepted
    );
}

fn reject(validator: &mut Validator, frame: &Frame) {
    let before = validator.clone();
    assert!(
        validator
            .accept(super::super::frame_direction(frame), frame)
            .is_err()
    );
    assert_eq!(*validator, before);
}

fn ready() -> Validator {
    let mut validator = Validator::new(generation(1));
    for frame in [
        Frame::Hello {
            protocol_version: 2,
            name: "compaction".into(),
            version: "1".into(),
        },
        Frame::Welcome {
            protocol_version: 2,
        },
        Frame::Ready,
    ] {
        apply(&mut validator, &frame);
    }
    validator
}

fn dispatch(validator: &mut Validator, id: u64, epoch: u64) {
    apply(
        validator,
        &Frame::Dispatch {
            call: call(id),
            generation: generation(epoch),
            operation: Dispatch::Command {
                name: "replace".into(),
                args: String::new(),
            },
        },
    );
}

fn lifecycle(access: Access, request: u64, registration: u64) -> Frame {
    Frame::LifecycleCall {
        access,
        request: RequestId::new(request).expect("request"),
        action: LifecycleAction::NewSession {
            parent_session: None,
            setup: None,
            with_session: Some(RegistrationId::new(registration).expect("registration")),
        },
    }
}

fn callback(validator: &mut Validator, access: Access, id: u64) -> CallbackAddress {
    apply(validator, &lifecycle(access, id, id));
    let current = generation(access.generation.get() + 1);
    apply(
        validator,
        &Frame::GenerationAdvanced {
            previous: access.generation,
            current,
        },
    );
    let address = CallbackAddress {
        owner: RequestKey {
            scope: access.scope,
            request: RequestId::new(id).expect("request"),
        },
        registration: RegistrationId::new(id).expect("registration"),
        invocation: InvocationId::new(id).expect("invocation"),
        generation: current,
    };
    apply(validator, &invoke(address));
    address
}

fn invoke(address: CallbackAddress) -> Frame {
    Frame::WithSessionInvoke {
        address,
        context: Box::new(crate::extensions::host::ContextSnapshot {
            cwd: "/cwd".into(),
            model: None,
            thinking_level: None,
            session_id: None,
            session_file: None,
        }),
    }
}

fn finish_callback(validator: &mut Validator, address: CallbackAddress) {
    apply(
        validator,
        &Frame::WithSessionComplete {
            address,
            outcome: CallbackOutcome::Ok,
        },
    );
    apply(
        validator,
        &Frame::LifecycleResult {
            owner: address.owner,
            value: LifecycleValue::Replacement { cancelled: false },
        },
    );
}

fn retire(validator: &mut Validator, id: u64) {
    apply(
        validator,
        &Frame::DispatchComplete {
            call: call(id),
            result: Value::Null,
            outcome: CallbackOutcome::Ok,
        },
    );
    apply(
        validator,
        &Frame::ScopeRetired {
            scope: ScopeId::Dispatch(call(id)),
            reason: RetireReason::Completed,
        },
    );
}

fn reject_compaction(validator: &mut Validator, id: u64) {
    let before = validator.clone();
    assert!(validator.compact_closed_root(call(id)).is_err());
    assert_eq!(*validator, before);
}

#[test]
fn normal_chain_compaction_removes_all_retained_metadata() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1);
    let address = callback(&mut validator, access(1, 1), 1);
    finish_callback(&mut validator, address);
    retire(&mut validator, 1);
    assert_eq!(
        validator.retained_metadata(),
        RetainedMetadata {
            scopes: 2,
            requests: 1,
            callbacks: 1,
        }
    );
    validator.compact_closed_root(call(1)).expect("compact");
    assert_eq!(validator.retained_metadata(), RetainedMetadata::default());
    reject_compaction(&mut validator, 1);
}

#[test]
fn unknown_live_completed_and_cancelling_roots_reject_atomically() {
    let mut validator = ready();
    reject_compaction(&mut validator, 1);
    dispatch(&mut validator, 1, 1);
    reject_compaction(&mut validator, 1);
    apply(
        &mut validator,
        &Frame::CancelScope {
            scope: access(1, 1).scope,
        },
    );
    reject_compaction(&mut validator, 1);
    apply(
        &mut validator,
        &Frame::DispatchComplete {
            call: call(1),
            result: Value::Null,
            outcome: CallbackOutcome::Ok,
        },
    );
    reject_compaction(&mut validator, 1);
}

#[test]
fn nested_continuations_compact_without_removing_another_root() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1);
    let outer = callback(&mut validator, access(1, 1), 1);
    let inner = callback(
        &mut validator,
        Access {
            scope: ScopeId::Continuation(outer.invocation),
            ..access(1, 2)
        },
        2,
    );
    finish_callback(&mut validator, inner);
    finish_callback(&mut validator, outer);
    retire(&mut validator, 1);
    dispatch(&mut validator, 2, 3);
    let other = validator.scopes.get(&access(2, 3).scope).cloned();
    assert_eq!(validator.retained_metadata().scopes, 4);
    assert_eq!(validator.retained_metadata().callbacks, 2);
    validator.compact_closed_root(call(1)).expect("compact");
    assert_eq!(validator.scopes.get(&access(2, 3).scope), other.as_ref());
    assert_eq!(
        validator.retained_metadata(),
        RetainedMetadata {
            scopes: 1,
            ..RetainedMetadata::default()
        }
    );
    reject(
        &mut validator,
        &Frame::WithSessionComplete {
            address: inner,
            outcome: CallbackOutcome::Ok,
        },
    );
}

#[test]
fn cancelled_root_compacts_outstanding_callback_and_request_records() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1);
    let address = callback(&mut validator, access(1, 1), 1);
    apply(
        &mut validator,
        &Frame::CancelScope {
            scope: access(1, 1).scope,
        },
    );
    reject_compaction(&mut validator, 1);
    apply(
        &mut validator,
        &Frame::ScopeRetired {
            scope: access(1, 1).scope,
            reason: RetireReason::Cancelled,
        },
    );
    validator.compact_closed_root(call(1)).expect("compact");
    assert_eq!(validator.retained_metadata(), RetainedMetadata::default());
    reject(&mut validator, &invoke(address));
    reject(
        &mut validator,
        &Frame::WithSessionComplete {
            address,
            outcome: CallbackOutcome::Ok,
        },
    );
}

#[test]
fn accounting_includes_both_uninvoked_callback_offers_until_compaction() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1);
    apply(
        &mut validator,
        &Frame::LifecycleCall {
            access: access(1, 1),
            request: RequestId::new(1).expect("request"),
            action: LifecycleAction::NewSession {
                parent_session: None,
                setup: Some(RegistrationId::new(1).expect("registration")),
                with_session: Some(RegistrationId::new(2).expect("registration")),
            },
        },
    );
    let retained = RetainedMetadata {
        scopes: 1,
        requests: 1,
        callbacks: 2,
    };
    assert_eq!(validator.retained_metadata(), retained);
    apply(
        &mut validator,
        &Frame::ScopeRetired {
            scope: access(1, 1).scope,
            reason: RetireReason::Shutdown,
        },
    );
    assert_eq!(validator.retained_metadata(), retained);
    validator.compact_closed_root(call(1)).expect("compact");
    assert_eq!(validator.retained_metadata(), RetainedMetadata::default());
}

#[test]
fn compaction_preserves_counters_generation_phase_and_replay_rejection() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1);
    let old = callback(&mut validator, access(1, 1), 1);
    finish_callback(&mut validator, old);
    retire(&mut validator, 1);
    let mut expected = validator.clone();
    expected.scopes.clear();
    expected.requests.clear();
    validator.compact_closed_root(call(1)).expect("compact");
    assert_eq!(validator, expected);
    reject(
        &mut validator,
        &Frame::Dispatch {
            call: call(1),
            generation: generation(2),
            operation: Dispatch::Command {
                name: "replay".into(),
                args: String::new(),
            },
        },
    );
    reject(&mut validator, &lifecycle(access(1, 1), 2, 2));
    reject(
        &mut validator,
        &Frame::LifecycleResult {
            owner: old.owner,
            value: LifecycleValue::Replacement { cancelled: false },
        },
    );
    dispatch(&mut validator, 2, 2);
    reject(&mut validator, &lifecycle(access(2, 2), 1, 2));
    reject(&mut validator, &lifecycle(access(2, 2), 2, 1));
    apply(&mut validator, &lifecycle(access(2, 2), 2, 2));
    apply(
        &mut validator,
        &Frame::GenerationAdvanced {
            previous: generation(2),
            current: generation(3),
        },
    );
    let fresh = CallbackAddress {
        owner: RequestKey {
            scope: access(2, 2).scope,
            request: RequestId::new(2).expect("request"),
        },
        registration: RegistrationId::new(2).expect("registration"),
        invocation: InvocationId::new(2).expect("invocation"),
        generation: generation(3),
    };
    reject(&mut validator, &invoke(old));
    reject(
        &mut validator,
        &invoke(CallbackAddress {
            invocation: old.invocation,
            ..fresh
        }),
    );
    apply(&mut validator, &invoke(fresh));
    finish_callback(&mut validator, fresh);
    retire(&mut validator, 2);
}

#[test]
fn repeated_short_chains_keep_retained_metadata_bounded() {
    let mut validator = ready();
    for id in 1..=128 {
        dispatch(&mut validator, id, id);
        let address = callback(&mut validator, access(id, id), id);
        finish_callback(&mut validator, address);
        retire(&mut validator, id);
        assert_eq!(
            validator.retained_metadata(),
            RetainedMetadata {
                scopes: 2,
                requests: 1,
                callbacks: 1,
            }
        );
        validator.compact_closed_root(call(id)).expect("compact");
        assert_eq!(validator.retained_metadata(), RetainedMetadata::default());
    }
}

#[test]
fn live_descendant_and_cross_root_references_reject_atomically() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1);
    let address = callback(&mut validator, access(1, 1), 1);
    finish_callback(&mut validator, address);
    retire(&mut validator, 1);
    let child = ScopeId::Continuation(address.invocation);
    validator.scopes.get_mut(&child).expect("child").status = Status::Open;
    reject_compaction(&mut validator, 1);
    validator.scopes.get_mut(&child).expect("child").status = Status::Retired;
    dispatch(&mut validator, 2, 2);
    validator.scopes.get_mut(&child).expect("child").parent = Some(access(2, 2).scope);
    reject_compaction(&mut validator, 1);
    validator.scopes.get_mut(&child).expect("child").parent = Some(access(1, 1).scope);
    let fresh = callback(&mut validator, access(2, 2), 2);
    validator
        .requests
        .get_mut(&fresh.owner)
        .expect("request")
        .continuation
        .as_mut()
        .expect("slot")
        .state = SlotState::Running(CallbackAddress {
        invocation: address.invocation,
        ..fresh
    });
    reject_compaction(&mut validator, 1);
}
