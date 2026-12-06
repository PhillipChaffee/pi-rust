//! Inactive wire and ownership acceptance fixtures.
#![expect(clippy::expect_used, reason = "fixture failures must panic the test")]

use std::sync::Arc;

use super::*;
use crate::session_manager::{SessionManager, transfer::ManagerTransfer};
use serde_json::{Value, json};

fn call(value: u64) -> CallId {
    CallId::new(value).expect("call")
}
fn request(value: u64) -> RequestId {
    RequestId::new(value).expect("request")
}
fn registration(value: u64) -> RegistrationId {
    RegistrationId::new(value).expect("registration")
}
fn invocation(value: u64) -> InvocationId {
    InvocationId::new(value).expect("invocation")
}
fn generation(value: u64) -> Generation {
    Generation::new(value).expect("generation")
}
fn access(root: u64, epoch: u64) -> Access {
    Access {
        call: call(root),
        scope: ScopeId::Dispatch(call(root)),
        generation: generation(epoch),
    }
}
fn owner(scope: ScopeId, id: u64) -> RequestKey {
    RequestKey {
        scope,
        request: request(id),
    }
}
fn address(key: RequestKey, slot: u64, id: u64, epoch: u64) -> CallbackAddress {
    CallbackAddress {
        owner: key,
        registration: registration(slot),
        invocation: invocation(id),
        generation: generation(epoch),
    }
}
fn manager() -> ManagerTransfer {
    ManagerTransfer::take(SessionManager::in_memory(Some("/cwd"), None, None).expect("manager"))
}
fn error() -> RemoteError {
    RemoteError {
        code: "callback_failed".into(),
        message: "partial state kept".into(),
        stack: Some("stack".into()),
    }
}
fn snapshot() -> Box<super::super::ContextSnapshot> {
    Box::new(super::super::ContextSnapshot {
        cwd: "/cwd".into(),
        model: None,
        thinking_level: None,
        session_id: None,
        session_file: None,
    })
}
fn wire(value: &Value) -> Vec<u8> {
    pi_protocol::encode_cbor(
        &super::super::json_to_cbor(value),
        &pi_protocol::CborOptions::default(),
    )
    .expect("CBOR")
}
fn roundtrip(frame: &Frame) {
    let bytes = encode_frame(frame).expect("encode");
    assert_eq!(
        usize::try_from(u32::from_be_bytes(bytes[..4].try_into().expect("prefix"))).expect("size"),
        bytes.len() - 4
    );
    let decoded = decode_frame(&bytes[4..]).expect("decode");
    assert_eq!(
        serde_json::to_value(decoded).expect("value"),
        serde_json::to_value(frame).expect("value")
    );
}
#[expect(
    clippy::needless_pass_by_value,
    reason = "fixtures consume each emitted frame, matching one-shot wire delivery"
)]
fn accept(validator: &mut Validator, direction: Direction, frame: Frame) {
    assert_eq!(
        validator.accept(direction, &frame).expect("accept"),
        Acceptance::Accepted
    );
}
#[expect(
    clippy::needless_pass_by_value,
    reason = "fixtures consume each rejected frame rather than retaining payloads"
)]
fn reject(validator: &mut Validator, direction: Direction, frame: Frame) {
    let before = validator.clone();
    assert!(validator.accept(direction, &frame).is_err(), "{frame:?}");
    assert_eq!(*validator, before, "rejection cannot change ownership");
}
fn ready() -> Validator {
    let mut validator = Validator::new(generation(1));
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::Hello {
            protocol_version: 2,
            name: "fixture".into(),
            version: "1".into(),
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::Welcome {
            protocol_version: 2,
        },
    );
    accept(&mut validator, Direction::ChildToHost, Frame::Ready);
    validator
}
fn dispatch(validator: &mut Validator, root: u64, epoch: u64, operation: Dispatch) {
    accept(
        validator,
        Direction::HostToChild,
        Frame::Dispatch {
            call: call(root),
            generation: generation(epoch),
            operation,
        },
    );
}
fn command() -> Dispatch {
    Dispatch::Command {
        name: "replace".into(),
        args: String::new(),
    }
}
fn advance(validator: &mut Validator, from: u64) {
    accept(
        validator,
        Direction::HostToChild,
        Frame::GenerationAdvanced {
            previous: generation(from),
            current: generation(from + 1),
        },
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the fixture table enumerates every envelope and action"
)]
fn every_envelope_action_and_outcome_roundtrips() {
    let access = access(1, 1);
    let owner = owner(access.scope, 1);
    let address = address(owner, 1, 1, 2);
    let actions = [
        LifecycleAction::WaitForIdle,
        LifecycleAction::Reload,
        LifecycleAction::NewSession {
            parent_session: Some("parent".into()),
            setup: Some(registration(1)),
            with_session: Some(registration(2)),
        },
        LifecycleAction::Fork {
            entry_id: "entry".into(),
            position: Some(ForkPosition::Before),
            with_session: Some(registration(1)),
        },
        LifecycleAction::Fork {
            entry_id: "entry".into(),
            position: Some(ForkPosition::At),
            with_session: None,
        },
        LifecycleAction::NavigateTree {
            target_id: "target".into(),
            summarize: Some(false),
            custom_instructions: Some("日本語".into()),
            replace_instructions: Some(true),
            label: Some("label".into()),
        },
        LifecycleAction::SwitchSession {
            session_path: "/session".into(),
            with_session: Some(registration(1)),
        },
        LifecycleAction::NewSession {
            parent_session: None,
            setup: None,
            with_session: None,
        },
    ];
    for action in actions {
        roundtrip(&Frame::LifecycleCall {
            access,
            request: request(1),
            action,
        });
    }
    let frames = vec![
        Frame::Hello {
            protocol_version: 2,
            name: "extension".into(),
            version: "1".into(),
        },
        Frame::Welcome {
            protocol_version: 2,
        },
        Frame::HelloError { error: error() },
        Frame::Ready,
        Frame::Dispatch {
            call: call(1),
            generation: generation(1),
            operation: command(),
        },
        Frame::DispatchComplete {
            call: call(1),
            result: Value::Null,
            outcome: CallbackOutcome::Ok,
        },
        Frame::DispatchUpdate {
            call: call(1),
            value: json!({"update":1}),
        },
        Frame::LifecycleResult {
            owner,
            value: LifecycleValue::Unit,
        },
        Frame::LifecycleResult {
            owner,
            value: LifecycleValue::Replacement { cancelled: true },
        },
        Frame::LifecycleResult {
            owner,
            value: LifecycleValue::Replacement { cancelled: false },
        },
        Frame::LifecycleError {
            owner,
            error: error(),
        },
        Frame::SetupInvoke {
            address,
            manager: manager(),
        },
        Frame::WithSessionInvoke {
            address,
            context: snapshot(),
        },
        Frame::ServiceCall {
            access,
            request: request(1),
            service: Service::Context,
            method: "cwd".into(),
            params: None,
        },
        Frame::ServiceCall {
            access,
            request: request(1),
            service: Service::Ui,
            method: "input".into(),
            params: Some(json!({})),
        },
        Frame::GenerationAdvanced {
            previous: generation(1),
            current: generation(2),
        },
        Frame::CancelScope {
            scope: access.scope,
        },
        Frame::Signal {
            access,
            request: request(1),
            aborted: true,
        },
        Frame::Shutdown,
    ];
    for frame in frames {
        roundtrip(&frame);
    }
    for kind in [
        DeclarationKind::Event,
        DeclarationKind::Tool,
        DeclarationKind::Command,
        DeclarationKind::Flag,
        DeclarationKind::Provider,
    ] {
        roundtrip(&Frame::Declaration {
            kind,
            value: json!({"name":"fixture"}),
        });
    }
    for reason in [
        RetireReason::Completed,
        RetireReason::Cancelled,
        RetireReason::Shutdown,
    ] {
        roundtrip(&Frame::ScopeRetired {
            scope: access.scope,
            reason,
        });
    }
    for operation in [
        Dispatch::Event {
            channel: "session_start".into(),
            payload: json!({}),
        },
        Dispatch::Tool {
            tool: "tool".into(),
            tool_call_id: "id".into(),
            params: json!({}),
            context: snapshot(),
        },
        Dispatch::Provider {
            provider: "provider".into(),
            request: json!({}),
        },
    ] {
        roundtrip(&Frame::Dispatch {
            call: call(1),
            generation: generation(1),
            operation,
        });
    }
    for outcome in [CallbackOutcome::Ok, CallbackOutcome::Error(error())] {
        roundtrip(&Frame::SetupComplete {
            address,
            manager: manager(),
            outcome: outcome.clone(),
        });
        roundtrip(&Frame::WithSessionComplete {
            address,
            outcome: outcome.clone(),
        });
        roundtrip(&Frame::MessageComplete {
            owner,
            outcome: outcome.clone(),
        });
        roundtrip(&Frame::ServiceComplete {
            owner,
            value: json!({"n":3}),
            outcome,
        });
    }
    for deliver_as in [
        MessageDelivery::Steer,
        MessageDelivery::FollowUp,
        MessageDelivery::NextTurn,
    ] {
        roundtrip(&Frame::MessageCall {
            access,
            request: request(1),
            message: AwaitedMessage::Custom {
                message: crate::extensions::reasons::CustomMessagePayload {
                    custom_type: "fixture".into(),
                    content: vec![],
                    display: false,
                    details: Some(Value::Null),
                },
                options: Some(SendMessageOptions {
                    trigger_turn: Some(false),
                    deliver_as: Some(deliver_as),
                }),
            },
        });
    }
    for deliver_as in [UserDelivery::Steer, UserDelivery::FollowUp] {
        roundtrip(&Frame::MessageCall {
            access,
            request: request(1),
            message: AwaitedMessage::User {
                content: pi_ai::types::UserContent::Text("hello".into()),
                options: Some(SendUserMessageOptions {
                    deliver_as: Some(deliver_as),
                    expand_prompt_templates: Some(false),
                }),
            },
        });
    }
}

#[test]
fn closed_schemas_and_integer_boundaries_reject_malformed_input() {
    for value in [
        json!({"type":"future"}),
        json!({"type":"welcome","protocol_version":1}),
        json!({"type":"ready","extra":true}),
        json!({"type":"setup_complete","address":{},"outcome":{"type":"error","error":{"code":"x","message":"x"}}}),
        json!({"type":"lifecycle_call","access":{"call":1,"scope":{"type":"dispatch","id":1},"generation":1},"request":1,"action":{"type":"reload","setup":1}}),
        json!({"type":"lifecycle_call","access":{"call":1,"scope":{"type":"dispatch","id":1},"generation":1},"request":1,"action":{"type":"new_session","parent_session":null}}),
        json!({"type":"message_call","access":{"call":1,"scope":{"type":"dispatch","id":1},"generation":1},"request":1,"message":{"type":"user","content":"x","options":{"deliver_as":"nextTurn"}}}),
        json!({"type":"message_call","access":{"call":1,"scope":{"type":"dispatch","id":1},"generation":1},"request":1,"message":{"type":"user","content":"x","options":{"trigger_turn":false}}}),
    ] {
        assert!(decode_frame(&wire(&value)).is_err(), "{value}");
    }
    for id in [
        json!(0),
        json!(-1),
        json!(1.5),
        json!(9_007_199_254_740_992_u64),
    ] {
        let value = json!({"type":"dispatch","call":id,"generation":1,"operation":{"type":"command","name":"x","args":""}});
        assert!(decode_frame(&wire(&value)).is_err());
    }
    assert!(CallId::new(0).is_err());
    assert!(CallId::new(9_007_199_254_740_992).is_err());
    roundtrip(&Frame::Dispatch {
        call: call(9_007_199_254_740_991),
        generation: generation(1),
        operation: command(),
    });
    let duplicate = pi_protocol::CborValue::Map(vec![
        ("type".into(), pi_protocol::CborValue::Text("ready".into())),
        ("type".into(), pi_protocol::CborValue::Text("ready".into())),
    ]);
    assert!(
        pi_protocol::encode_cbor(&duplicate, &pi_protocol::CborOptions::default())
            .map_or(true, |bytes| decode_frame(&bytes).is_err())
    );
    let mut trailing = wire(&json!({"type":"ready"}));
    trailing.push(0);
    assert!(decode_frame(&trailing).is_err());
    assert_eq!(super::super::EXTENSION_PROTOCOL_VERSION, 1);
    let bytes = encode_frame(&Frame::LifecycleCall {
        access: access(1, 1),
        request: request(1),
        action: LifecycleAction::Reload,
    })
    .expect("v2");
    assert!(super::super::decode_frame(&bytes[4..]).is_err());
}

#[test]
fn malformed_completion_cannot_omit_state_or_change_the_outcome_schema() {
    let key = owner(ScopeId::Dispatch(call(1)), 1);
    let completion = Frame::SetupComplete {
        address: address(key, 1, 1, 2),
        manager: manager(),
        outcome: CallbackOutcome::Error(error()),
    };
    let valid = serde_json::to_value(completion).expect("value");
    for field in ["address", "manager", "outcome"] {
        let mut value = valid.clone();
        value.as_object_mut().expect("object").remove(field);
        assert!(decode_frame(&wire(&value)).is_err(), "{field}");
    }
    for outcome in [
        json!({"type":"unknown"}),
        json!({"type":"error"}),
        json!({"type":"ok","error":{"code":"x","message":"x"}}),
        json!({"type":"error","error":{"code":"x","message":"x","extra":1}}),
    ] {
        let mut value = valid.clone();
        value["outcome"] = outcome;
        assert!(decode_frame(&wire(&value)).is_err());
    }
    for bytes in [
        b"\xa2\x64type\x65ready\x64type\x65ready".as_slice(),
        b"\x9f\xff".as_slice(),
        b"\xc0\x60".as_slice(),
        b"\x40".as_slice(),
    ] {
        assert!(decode_frame(bytes).is_err());
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the trace proves nested replacement and old-generation unwinding as one conversation"
)]
fn nested_replacement_keeps_old_completion_but_not_old_access() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1, command());
    let root = access(1, 1);
    let key = owner(root.scope, 1);
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: root,
            request: request(1),
            action: LifecycleAction::NewSession {
                parent_session: None,
                setup: Some(registration(1)),
                with_session: Some(registration(2)),
            },
        },
    );
    advance(&mut validator, 1);
    let setup = address(key, 1, 1, 2);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::SetupInvoke {
            address: setup,
            manager: manager(),
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::WithSessionInvoke {
            address: address(key, 2, 2, 2),
            context: snapshot(),
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::SetupComplete {
            address: setup,
            manager: manager(),
            outcome: CallbackOutcome::Ok,
        },
    );
    let continuation = address(key, 2, 2, 2);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::WithSessionInvoke {
            address: continuation,
            context: snapshot(),
        },
    );
    let fresh = Access {
        call: call(1),
        scope: ScopeId::Continuation(invocation(2)),
        generation: generation(2),
    };
    let nested = owner(fresh.scope, 2);
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: fresh,
            request: request(2),
            action: LifecycleAction::Fork {
                entry_id: "entry".into(),
                position: Some(ForkPosition::At),
                with_session: Some(registration(3)),
            },
        },
    );
    advance(&mut validator, 2);
    let inner = address(nested, 3, 3, 3);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::WithSessionInvoke {
            address: inner,
            context: snapshot(),
        },
    );
    let newest = Access {
        call: call(1),
        scope: ScopeId::Continuation(invocation(3)),
        generation: generation(3),
    };
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::MessageCall {
            access: newest,
            request: request(3),
            message: AwaitedMessage::User {
                content: pi_ai::types::UserContent::Text("continue".into()),
                options: None,
            },
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::WithSessionComplete {
            address: inner,
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::MessageComplete {
            owner: owner(newest.scope, 3),
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: newest,
            request: request(4),
            action: LifecycleAction::Reload,
        },
    );
    advance(&mut validator, 3);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: owner(newest.scope, 4),
            value: LifecycleValue::Unit,
        },
    );
    assert_eq!(
        validator
            .accept(
                Direction::ChildToHost,
                &Frame::LifecycleCall {
                    access: fresh,
                    request: request(5),
                    action: LifecycleAction::WaitForIdle
                }
            )
            .expect("stale"),
        Acceptance::Denied {
            owner: owner(fresh.scope, 5),
            code: "stale_context"
        }
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleError {
            owner: owner(fresh.scope, 5),
            error: RemoteError {
                code: "stale_context".into(),
                message: "stale".into(),
                stack: None,
            },
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::WithSessionComplete {
            address: inner,
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: nested,
            value: LifecycleValue::Replacement { cancelled: false },
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::WithSessionComplete {
            address: continuation,
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: key,
            value: LifecycleValue::Replacement { cancelled: false },
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::DispatchComplete {
            call: call(1),
            result: Value::Null,
            outcome: CallbackOutcome::Ok,
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::WithSessionComplete {
            address: continuation,
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::ScopeRetired {
            scope: root.scope,
            reason: RetireReason::Completed,
        },
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the identity mutation matrix shares one valid ownership trace"
)]
fn wrong_direction_unknown_duplicate_and_cross_owner_frames_are_atomic() {
    let mut validator = ready();
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::Dispatch {
            call: call(1),
            generation: generation(1),
            operation: command(),
        },
    );
    dispatch(&mut validator, 1, 1, command());
    dispatch(&mut validator, 2, 1, command());
    let root = access(1, 1);
    let key = owner(root.scope, 1);
    let offered = Frame::LifecycleCall {
        access: root,
        request: request(1),
        action: LifecycleAction::NewSession {
            parent_session: None,
            setup: Some(registration(1)),
            with_session: Some(registration(2)),
        },
    };
    accept(&mut validator, Direction::ChildToHost, offered.clone());
    reject(&mut validator, Direction::ChildToHost, offered);
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: Access {
                call: call(2),
                ..root
            },
            request: request(2),
            action: LifecycleAction::Reload,
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: access(3, 1),
            request: request(2),
            action: LifecycleAction::Reload,
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: access(1, 2),
            request: request(2),
            action: LifecycleAction::Reload,
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: access(2, 1),
            request: request(2),
            action: LifecycleAction::SwitchSession {
                session_path: "other".into(),
                with_session: Some(registration(2)),
            },
        },
    );
    advance(&mut validator, 1);
    for address in [
        address(owner(ScopeId::Dispatch(call(2)), 1), 1, 1, 2),
        address(owner(root.scope, 2), 1, 1, 2),
        address(key, 2, 1, 2),
        address(key, 1, 2, 2),
        address(key, 1, 1, 3),
    ] {
        reject(
            &mut validator,
            Direction::HostToChild,
            Frame::SetupInvoke {
                address,
                manager: manager(),
            },
        );
    }
    let lease = address(key, 1, 1, 2);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::SetupInvoke {
            address: lease,
            manager: manager(),
        },
    );
    for address in [
        address(key, 2, 1, 2),
        address(key, 1, 2, 2),
        address(key, 1, 1, 1),
        address(owner(ScopeId::Dispatch(call(2)), 1), 1, 1, 2),
    ] {
        reject(
            &mut validator,
            Direction::ChildToHost,
            Frame::SetupComplete {
                address,
                manager: manager(),
                outcome: CallbackOutcome::Ok,
            },
        );
    }
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::SetupComplete {
            address: lease,
            manager: manager(),
            outcome: CallbackOutcome::Error(error()),
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::SetupComplete {
            address: lease,
            manager: manager(),
            outcome: CallbackOutcome::Ok,
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::WithSessionInvoke {
            address: address(key, 2, 2, 2),
            context: snapshot(),
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: key,
            value: LifecycleValue::Replacement { cancelled: false },
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleError {
            owner: key,
            error: error(),
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleError {
            owner: key,
            error: error(),
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::WithSessionInvoke {
            address: address(key, 2, 2, 2),
            context: snapshot(),
        },
    );
}

#[test]
fn ordinary_dispatch_cannot_gain_command_or_continuation_authority() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1, command());
    let ordinary = [
        Dispatch::Event {
            channel: "session_start".into(),
            payload: json!({}),
        },
        Dispatch::Tool {
            tool: "tool".into(),
            tool_call_id: "id".into(),
            params: json!({}),
            context: snapshot(),
        },
        Dispatch::Provider {
            provider: "provider".into(),
            request: json!({}),
        },
    ];
    for (index, operation) in ordinary.into_iter().enumerate() {
        let id = u64::try_from(index).expect("index") + 2;
        dispatch(&mut validator, id, 1, operation);
        let access = access(id, 1);
        let key = owner(access.scope, id - 1);
        assert_eq!(
            validator
                .accept(
                    Direction::ChildToHost,
                    &Frame::LifecycleCall {
                        access,
                        request: request(id - 1),
                        action: LifecycleAction::Reload
                    }
                )
                .expect("denied"),
            Acceptance::Denied {
                owner: key,
                code: "command_context_required"
            }
        );
        reject(
            &mut validator,
            Direction::HostToChild,
            Frame::LifecycleResult {
                owner: key,
                value: LifecycleValue::Unit,
            },
        );
        accept(
            &mut validator,
            Direction::HostToChild,
            Frame::LifecycleError {
                owner: key,
                error: RemoteError {
                    code: "command_context_required".into(),
                    message: "ordinary".into(),
                    stack: None,
                },
            },
        );
    }
    let root = access(1, 1);
    assert_eq!(
        validator
            .accept(
                Direction::ChildToHost,
                &Frame::MessageCall {
                    access: root,
                    request: request(4),
                    message: AwaitedMessage::User {
                        content: pi_ai::types::UserContent::Text("x".into()),
                        options: None
                    },
                }
            )
            .expect("denied"),
        Acceptance::Denied {
            owner: owner(root.scope, 4),
            code: "continuation_required"
        }
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the cancellation trace distinguishes offer release from active lease settlement"
)]
fn cancellation_releases_offers_and_retirement_expires_outstanding_leases() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1, command());
    let root = access(1, 1);
    let key = owner(root.scope, 1);
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: root,
            request: request(1),
            action: LifecycleAction::NewSession {
                parent_session: None,
                setup: Some(registration(1)),
                with_session: Some(registration(2)),
            },
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: key,
            value: LifecycleValue::Unit,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: key,
            value: LifecycleValue::Replacement { cancelled: true },
        },
    );
    advance(&mut validator, 1);
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::SetupInvoke {
            address: address(key, 1, 1, 2),
            manager: manager(),
        },
    );
    dispatch(&mut validator, 2, 2, command());
    let live = access(2, 2);
    let pending = owner(live.scope, 2);
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: live,
            request: request(2),
            action: LifecycleAction::NewSession {
                parent_session: None,
                setup: Some(registration(3)),
                with_session: None,
            },
        },
    );
    advance(&mut validator, 2);
    let lease = address(pending, 3, 1, 3);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::SetupInvoke {
            address: lease,
            manager: manager(),
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::CancelScope { scope: live.scope },
    );
    assert_eq!(
        validator
            .accept(
                Direction::ChildToHost,
                &Frame::LifecycleCall {
                    access: live,
                    request: request(3),
                    action: LifecycleAction::Reload
                }
            )
            .expect("cancelled"),
        Acceptance::Denied {
            owner: owner(live.scope, 3),
            code: "cancelled"
        }
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::SetupComplete {
            address: lease,
            manager: manager(),
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::ScopeRetired {
            scope: live.scope,
            reason: RetireReason::Cancelled,
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::SetupComplete {
            address: lease,
            manager: manager(),
            outcome: CallbackOutcome::Ok,
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: live,
            request: request(4),
            action: LifecycleAction::Reload,
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::ScopeRetired {
            scope: live.scope,
            reason: RetireReason::Cancelled,
        },
    );
}

#[tokio::test]
async fn concrete_setup_error_returns_memory_and_immediate_file_effects() {
    let directory = tempfile::tempdir().expect("tempdir");
    let path = directory.path().join("explicit.jsonl");
    std::fs::write(&path, "").expect("empty explicit session");
    let path_string = path.display().to_string();
    let callback_path = path_string.clone();
    let expected = Arc::new(std::sync::Mutex::new(None));
    let callback_expected = Arc::clone(&expected);
    let callback: SetupCallback = Arc::new(move |manager| {
        let path = callback_path.clone();
        let expected = Arc::clone(&callback_expected);
        Box::pin(async move {
            manager
                .set_session_file(&path)
                .map_err(|error| error.to_string())?;
            let first = manager
                .append_custom_entry("first", Some(json!({"keep":true})))
                .map_err(|error| error.to_string())?;
            assert!(manager.get_entry(&first).is_some());
            manager
                .append_label_change(&first, Some("label"))
                .map_err(|error| error.to_string())?;
            manager
                .append_custom_entry("second", None)
                .map_err(|error| error.to_string())?;
            manager.branch(&first).map_err(|error| error.to_string())?;
            assert!(
                std::fs::read_to_string(&path)
                    .map_err(|error| error.to_string())?
                    .contains("\"customType\":\"second\"")
            );
            *expected.lock().expect("capture") = Some(ManagerTransfer::take(manager.clone()));
            Err("mutated before failure".into())
        })
    });
    let concrete =
        SessionManager::create("/cwd", Some(&directory.path().display().to_string()), None)
            .expect("manager");
    let completion = invoke_setup(&callback, ManagerTransfer::take(concrete)).await;
    assert!(
        matches!(completion.outcome, CallbackOutcome::Error(RemoteError { ref message, .. }) if message == "mutated before failure")
    );
    assert_eq!(
        expected.lock().expect("capture").as_ref(),
        Some(&completion.manager)
    );
    let returned = completion.manager.restore();
    assert_eq!(returned.session_file(), Some(path_string.as_str()));
    let snapshot = serde_json::to_value(ManagerTransfer::take(returned)).expect("state");
    assert_eq!(snapshot["flushed"], true);
    assert_eq!(snapshot["labels_by_id"][0][1], "label");
    assert_eq!(snapshot["leaf_id"], snapshot["labels_by_id"][0][0]);
    let contents = std::fs::read_to_string(path).expect("shared file");
    assert_eq!(contents.matches("\"customType\":\"second\"").count(), 1);
}

#[tokio::test]
async fn persistence_error_keeps_mutation_before_failed_write() {
    let directory = tempfile::tempdir().expect("tempdir");
    let file = directory.path().join("session.jsonl");
    std::fs::write(&file, "").expect("empty session");
    let mut concrete =
        SessionManager::create("/cwd", Some(&directory.path().display().to_string()), None)
            .expect("manager");
    concrete
        .set_session_file(&file.display().to_string())
        .expect("set file");
    std::fs::remove_file(&file).expect("remove");
    std::fs::create_dir(&file).expect("directory blocks append");
    let before = ManagerTransfer::take(concrete);
    let callback: SetupCallback = Arc::new(|manager| {
        Box::pin(async move {
            manager
                .append_custom_entry("partial", None)
                .map_err(|error| error.to_string())?;
            Ok(())
        })
    });
    let completion = invoke_setup(&callback, before.clone()).await;
    assert!(matches!(completion.outcome, CallbackOutcome::Error(_)));
    let previous = serde_json::to_value(before).expect("before");
    let after = serde_json::to_value(&completion.manager).expect("after");
    assert_eq!(
        after["file_entries"].as_array().expect("entries").len(),
        previous["file_entries"].as_array().expect("entries").len() + 1
    );
    assert!(after["leaf_id"].is_string());
    let restored = completion.manager.restore();
    assert!(
        restored
            .get_entry(after["leaf_id"].as_str().expect("leaf"))
            .is_some()
    );
    assert!(file.is_dir());
}

#[tokio::test]
async fn successful_setup_flushes_once_at_first_assistant_and_appends_afterward() {
    use pi_agent_core::types::AgentMessage;
    use pi_ai::types::{AssistantMessage, KnownApi, Message, ProviderId, StopReason, Usage};

    let assistant = AgentMessage::Standard(Message::Assistant(AssistantMessage {
        content: vec![],
        api: KnownApi::AnthropicMessages.into(),
        provider: ProviderId("fixture".into()),
        model: "fixture".into(),
        response_model: None,
        response_id: None,
        provider_thinking_level: None,
        diagnostics: None,
        usage: Usage::default(),
        stop_reason: StopReason::Stop,
        deferred: None,
        error_message: None,
        raw_stop_reason: None,
        end_turn: None,
        timestamp: 0,
    }));
    let directory = tempfile::tempdir().expect("tempdir");
    let concrete =
        SessionManager::create("/cwd", Some(&directory.path().display().to_string()), None)
            .expect("manager");
    let file = concrete.session_file().expect("session file").to_owned();
    let callback: SetupCallback = Arc::new(move |manager| {
        let assistant = assistant.clone();
        Box::pin(async move {
            let path = manager.session_file().expect("file").to_owned();
            manager
                .append_custom_entry("buffered", None)
                .map_err(|error| error.to_string())?;
            assert!(!std::path::Path::new(&path).exists());
            manager
                .append_message(assistant)
                .map_err(|error| error.to_string())?;
            assert!(
                std::fs::read_to_string(&path)
                    .expect("first flush")
                    .contains("\"customType\":\"buffered\"")
            );
            manager
                .append_custom_entry("appended", None)
                .map_err(|error| error.to_string())?;
            assert!(
                std::fs::read_to_string(path)
                    .expect("append")
                    .contains("\"customType\":\"appended\"")
            );
            Ok(())
        })
    });
    let completion = invoke_setup(&callback, ManagerTransfer::take(concrete)).await;
    assert_eq!(completion.outcome, CallbackOutcome::Ok);
    let contents = std::fs::read_to_string(file).expect("file");
    assert_eq!(contents.matches("\"customType\":\"buffered\"").count(), 1);
    assert_eq!(contents.matches("\"customType\":\"appended\"").count(), 1);
    let snapshot = serde_json::to_value(completion.manager).expect("state");
    assert_eq!(snapshot["flushed"], true);
}

#[test]
fn forced_continuation_retirement_is_interrupted_ownership_not_callback_error() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1, command());
    let root = access(1, 1);
    let key = owner(root.scope, 1);
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: root,
            request: request(1),
            action: LifecycleAction::SwitchSession {
                session_path: "replacement".into(),
                with_session: Some(registration(1)),
            },
        },
    );
    advance(&mut validator, 1);
    let callback = address(key, 1, 1, 2);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::WithSessionInvoke {
            address: callback,
            context: snapshot(),
        },
    );
    let scope = ScopeId::Continuation(invocation(1));
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::ScopeRetired {
            scope,
            reason: RetireReason::Completed,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::ScopeRetired {
            scope,
            reason: RetireReason::Cancelled,
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::WithSessionComplete {
            address: callback,
            outcome: CallbackOutcome::Ok,
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: key,
            value: LifecycleValue::Replacement { cancelled: false },
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleError {
            owner: key,
            error: error(),
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleError {
            owner: key,
            error: RemoteError {
                code: "ownership_interrupted".into(),
                message: "continuation retired before completion".into(),
                stack: None,
            },
        },
    );
}

#[test]
fn concrete_entry_state_roundtrips_through_the_actual_cbor_frame() {
    let mut concrete = manager().restore();
    let first = concrete
        .append_custom_entry("nullable", Some(Value::Null))
        .expect("append");
    concrete
        .append_custom_entry("second", None)
        .expect("append");
    concrete
        .append_label_change(&first, Some("label"))
        .expect("label");
    concrete.branch(&first).expect("branch");
    concrete
        .file_entries
        .push(crate::session_manager::FileEntry::Other(
            json!({"type":"future","content":null}),
        ));
    let state = ManagerTransfer::take(concrete);
    let frame = Frame::SetupComplete {
        address: address(owner(ScopeId::Dispatch(call(1)), 1), 1, 1, 2),
        manager: state.clone(),
        outcome: CallbackOutcome::Error(error()),
    };
    let bytes = encode_frame(&frame).expect("encode");
    let manager = match decode_frame(&bytes[4..]).expect("decode") {
        Frame::SetupComplete { manager, .. } => Some(manager),
        _ => None,
    }
    .expect("setup completion");
    assert_eq!(manager, state);
}

#[test]
fn continuation_error_keeps_the_newest_generation_after_nested_reload() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1, command());
    let root = access(1, 1);
    let key = owner(root.scope, 1);
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: root,
            request: request(1),
            action: LifecycleAction::NewSession {
                parent_session: None,
                setup: None,
                with_session: Some(registration(1)),
            },
        },
    );
    advance(&mut validator, 1);
    let callback = address(key, 1, 1, 2);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::WithSessionInvoke {
            address: callback,
            context: snapshot(),
        },
    );
    let continuation = Access {
        call: call(1),
        scope: ScopeId::Continuation(invocation(1)),
        generation: generation(2),
    };
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::LifecycleCall {
            access: continuation,
            request: request(2),
            action: LifecycleAction::Reload,
        },
    );
    advance(&mut validator, 2);
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleResult {
            owner: owner(continuation.scope, 2),
            value: LifecycleValue::Unit,
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::WithSessionComplete {
            address: callback,
            outcome: CallbackOutcome::Error(error()),
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::LifecycleError {
            owner: key,
            error: error(),
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::Dispatch {
            call: call(2),
            generation: generation(2),
            operation: command(),
        },
    );
    dispatch(&mut validator, 2, 3, command());
}

#[test]
fn handshake_phase_and_closed_connection_reject_without_state_changes() {
    let mut validator = Validator::new(generation(1));
    reject(&mut validator, Direction::ChildToHost, Frame::Ready);
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::Hello {
            protocol_version: 1,
            name: "fixture".into(),
            version: "1".into(),
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::Hello {
            protocol_version: 2,
            name: "fixture".into(),
            version: "1".into(),
        },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::Declaration {
            kind: DeclarationKind::Event,
            value: json!("session_start"),
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::Welcome {
            protocol_version: 1,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::HelloError { error: error() },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::Welcome {
            protocol_version: 2,
        },
    );
    reject(&mut validator, Direction::HostToChild, Frame::Shutdown);

    let mut validator = Validator::new(generation(1));
    accept(&mut validator, Direction::HostToChild, Frame::Shutdown);
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::Hello {
            protocol_version: 2,
            name: "fixture".into(),
            version: "1".into(),
        },
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the trace proves service correlation and signal allocation through cancellation"
)]
fn services_and_signals_remain_scoped_through_cancellation() {
    let mut validator = ready();
    dispatch(&mut validator, 1, 1, command());
    let root = access(1, 1);
    let signal = Frame::Signal {
        access: root,
        request: request(1),
        aborted: true,
    };
    reject(&mut validator, Direction::HostToChild, signal.clone());
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::ServiceCall {
            access: root,
            request: request(1),
            service: Service::Context,
            method: "get_signal".into(),
            params: None,
        },
    );
    reject(&mut validator, Direction::HostToChild, signal.clone());
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::MessageComplete {
            owner: owner(root.scope, 1),
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::ServiceComplete {
            owner: owner(root.scope, 1),
            value: json!({"signal":1}),
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(&mut validator, Direction::HostToChild, signal.clone());
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::Signal {
            access: Access {
                call: call(2),
                ..root
            },
            request: request(1),
            aborted: true,
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::ServiceCall {
            access: root,
            request: request(2),
            service: Service::Context,
            method: "get_signal".into(),
            params: None,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::ServiceComplete {
            owner: owner(root.scope, 2),
            value: Value::Null,
            outcome: CallbackOutcome::Error(error()),
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::Signal {
            access: root,
            request: request(2),
            aborted: true,
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::ServiceCall {
            access: root,
            request: request(3),
            service: Service::Ui,
            method: "input".into(),
            params: Some(json!({"prompt":"x"})),
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::CancelScope { scope: root.scope },
    );
    reject(
        &mut validator,
        Direction::ChildToHost,
        Frame::DispatchComplete {
            call: call(1),
            result: Value::Null,
            outcome: CallbackOutcome::Ok,
        },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::ServiceComplete {
            owner: owner(root.scope, 3),
            value: Value::Null,
            outcome: CallbackOutcome::Error(error()),
        },
    );
    accept(
        &mut validator,
        Direction::ChildToHost,
        Frame::DispatchComplete {
            call: call(1),
            result: Value::Null,
            outcome: CallbackOutcome::Ok,
        },
    );
    reject(
        &mut validator,
        Direction::HostToChild,
        Frame::CancelScope { scope: root.scope },
    );
    accept(
        &mut validator,
        Direction::HostToChild,
        Frame::ScopeRetired {
            scope: root.scope,
            reason: RetireReason::Completed,
        },
    );
    reject(&mut validator, Direction::HostToChild, signal);
}
