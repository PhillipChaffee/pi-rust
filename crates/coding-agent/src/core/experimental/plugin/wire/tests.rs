use super::*;
use pi_protocol::{FrameDecoder, FrameDecoderOptions};
use serde_json::json;

#[test]
fn application_data_preserves_fractional_numbers_and_refuses_non_json_cbor() -> Result<()> {
    let value = json!({"fraction": -0.25, "nested": [null, true, 1.5]});
    assert_eq!(from_cbor(to_cbor(&value)?)?, value);
    assert!(from_cbor(CborValue::Bytes(vec![1, 2])).is_err());
    assert!(from_cbor(CborValue::Float(f64::NAN)).is_err());
    assert!(from_cbor(CborValue::Float(f64::INFINITY)).is_err());
    Ok(())
}

#[test]
fn frame_limits_are_enforced_before_schema_decode_and_during_encoding() -> Result<()> {
    let oversized = vec![0; DEFAULT_MAX_FRAME_LENGTH + 1];
    assert!(matches!(
        decode(&oversized),
        Err(super::super::PluginError::Limit)
    ));
    let message = Message::Fatal {
        message: "x".repeat(DEFAULT_MAX_FRAME_LENGTH),
    };
    assert_eq!(
        encode(&message),
        Err(super::super::PluginError::Codec(format!(
            "CBOR byte length exceeds configured limit of {DEFAULT_MAX_FRAME_LENGTH}"
        )))
    );
    let message = Message::Fatal {
        message: "x".repeat(DEFAULT_MAX_FRAME_LENGTH / 2),
    };
    let frames = FrameDecoder::new(FrameDecoderOptions::default())
        .map_err(codec)?
        .push(&encode(&message)?)
        .map_err(codec)?;
    assert_eq!(frames.len(), 1);
    assert_eq!(decode(&frames[0])?, message);
    Ok(())
}

fn owner() -> Owner {
    Owner::Facet { facet: FacetId(1) }
}
fn capability(issuer: Issuer) -> Capability {
    Capability {
        issuer,
        callback: CallbackId(1),
        lease: LeaseId(1),
    }
}
fn snapshot() -> Snapshot {
    Snapshot {
        sequence: 7,
        ops: vec![
            Delta::Replace {
                value: json!({"text": "old", "list": [1]}),
            },
            Delta::Set {
                path: vec![Segment::Field("text".into())],
                value: json!("new"),
            },
            Delta::Delete {
                path: vec![Segment::Field("text".into())],
            },
            Delta::Append {
                path: vec![Segment::Field("text".into())],
                suffix: "suffix".into(),
            },
            Delta::Truncate {
                path: vec![Segment::Field("text".into())],
                count: 1,
            },
            Delta::Splice {
                path: vec![Segment::Field("list".into()), Segment::Index(0)],
                index: 0,
                remove: 1,
                items: vec![json!(2)],
            },
        ],
    }
}
fn contract() -> Contract {
    Contract {
        name: "fixture".into(),
        keyed: false,
        local: true,
        members: vec![
            Member::Method {
                name: "call".into(),
                args: Layout::Tuple(vec![Layout::Data]),
                result: Layout::Data,
            },
            Member::State {
                name: "state".into(),
            },
            Member::Local {
                name: "local".into(),
            },
        ],
    }
}
fn compatibility() -> Compatibility {
    Compatibility {
        plugin: "fixture".into(),
        release: "one".into(),
        bridge: "one".into(),
    }
}

fn empty_call(target: Target) -> Operation {
    Operation::Call {
        target,
        args: Payload::Tuple(Vec::new()),
        offers: Vec::new(),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the fixture enumerates every closed operation rather than sampling families"
)]
fn operations() -> Vec<Operation> {
    vec![
        Operation::Bind {
            uses: vec![SlotId(1)],
            spawners: vec![SlotId(2)],
        },
        Operation::Activate,
        Operation::Deactivate,
        Operation::Retire,
        empty_call(Target::Service {
            slot: SlotId(1),
            member: "call".into(),
        }),
        empty_call(Target::Instance {
            instance: InstanceId(1),
            member: "call".into(),
        }),
        empty_call(Target::Object {
            object: ObjectId(1),
        }),
        Operation::Invoke {
            capability: capability(Issuer::Child),
            args: Payload::Tuple(vec![Payload::Data(json!(null))]),
            offers: Vec::new(),
        },
        Operation::Release {
            capability: capability(Issuer::Host),
        },
        Operation::Spawn {
            slot: SlotId(1),
            key: "key".into(),
            members: vec![
                Binding::Method {
                    member: "call".into(),
                    object: ObjectId(1),
                },
                Binding::State {
                    member: "state".into(),
                    source: SourceId(1),
                },
                Binding::Local {
                    member: "local".into(),
                    object: ObjectId(2),
                },
            ],
        },
        Operation::CloseInstance {
            instance: InstanceId(1),
            lease: LeaseId(1),
        },
        Operation::CreateState {
            source: SourceId(1),
            snapshot: snapshot(),
        },
        Operation::Publish {
            source: SourceId(1),
            sequence: 8,
            ops: snapshot().ops,
        },
        Operation::Subscribe {
            target: Target::Service {
                slot: SlotId(1),
                member: "state".into(),
            },
            subscription: SubscriptionId(1),
        },
        Operation::Unsubscribe {
            subscription: SubscriptionId(1),
        },
        Operation::ResolveLocal {
            slot: SlotId(1),
            member: "local".into(),
        },
        Operation::Own {
            object: ObjectId(1),
        },
        Operation::DisposeResource {
            object: ObjectId(1),
        },
        Operation::ObservationStart {
            object: ObjectId(1),
            subscription: SubscriptionId(1),
            instances: vec![InstanceId(1)],
        },
        Operation::Observed {
            subscription: SubscriptionId(1),
            event: ObservationEvent::Spawned {
                instance: InstanceId(1),
            },
        },
        Operation::Observed {
            subscription: SubscriptionId(1),
            event: ObservationEvent::Closed {
                instance: InstanceId(1),
            },
        },
        Operation::Observed {
            subscription: SubscriptionId(1),
            event: ObservationEvent::Replaced {
                old: InstanceId(1),
                new: InstanceId(2),
            },
        },
        Operation::Observed {
            subscription: SubscriptionId(1),
            event: ObservationEvent::Unavailable,
        },
        Operation::ObservationClose {
            subscription: SubscriptionId(1),
        },
    ]
}
fn outcomes() -> Vec<Outcome> {
    let signature = Layout::Callback {
        args: Box::new(Layout::Tuple(vec![Layout::Data])),
        result: Box::new(Layout::Presence(Box::new(Layout::Data))),
    };
    let offer = Offer {
        capability: capability(Issuer::Host),
        owner: owner(),
        args: Layout::Tuple(vec![Layout::Data]),
        result: signature,
    };
    vec![
        Outcome::Bound,
        Outcome::Activated,
        Outcome::Deactivated,
        Outcome::Retired,
        Outcome::Value {
            payload: Payload::Absent,
            offers: Vec::new(),
        },
        Outcome::Value {
            payload: Payload::Present(Box::new(Payload::Data(json!(null)))),
            offers: Vec::new(),
        },
        Outcome::Value {
            payload: Payload::Tuple(vec![
                Payload::List(vec![
                    Payload::None,
                    Payload::Some(Box::new(Payload::Data(json!(true)))),
                ]),
                Payload::Callback(capability(Issuer::Host)),
            ]),
            offers: vec![offer],
        },
        Outcome::Released,
        Outcome::Spawned {
            instance: InstanceId(1),
            lease: LeaseId(1),
        },
        Outcome::InstanceClosed,
        Outcome::StateCreated,
        Outcome::Publication {
            accepted_sequence: 8,
            delivery: DeliveryOutcome::Delivered,
        },
        Outcome::Publication {
            accepted_sequence: 8,
            delivery: DeliveryOutcome::Failed("listener".into()),
        },
        Outcome::PublicationRejected {
            message: "gap".into(),
        },
        Outcome::Snapshot {
            subscription: SubscriptionId(1),
            origin: StateOrigin {
                source: SourceId(1),
                instance: None,
            },
            snapshot: snapshot(),
        },
        Outcome::Unsubscribed,
        Outcome::Local {
            provider: Owner::Instance {
                facet: FacetId(1),
                instance: InstanceId(1),
            },
            object: ObjectId(1),
        },
        Outcome::Owned,
        Outcome::ResourceDisposed,
        Outcome::ObservationReady,
        Outcome::Observed,
        Outcome::ObservationClosed,
        Outcome::Disposed,
        Outcome::Error {
            message: "error".into(),
        },
        Outcome::Cancelled,
    ]
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one framed stream covers the complete closed vocabulary with fragmented and coalesced input"
)]
fn every_family_round_trips_in_fragmented_and_coalesced_frames() -> Result<()> {
    let generation = Generation(1);
    let request = Request {
        issuer: Issuer::Host,
        id: RequestId(1),
    };
    let declarations = vec![
        Declaration::Provide {
            contract: contract(),
            members: Vec::new(),
        },
        Declaration::ProvideMany {
            slot: SlotId(1),
            contract: contract(),
        },
        Declaration::Use {
            slot: SlotId(2),
            contract: contract(),
        },
        Declaration::Observe {
            object: ObjectId(1),
            contract: contract(),
        },
        Declaration::State {
            source: SourceId(1),
            snapshot: snapshot(),
        },
        Declaration::LocalState {
            source: SourceId(2),
            snapshot: snapshot(),
        },
        Declaration::Own {
            object: ObjectId(2),
        },
        Declaration::Activate {
            object: ObjectId(3),
        },
        Declaration::Deactivate {
            object: ObjectId(4),
        },
    ];
    let mut messages = vec![
        Message::Hello {
            version: 1,
            compatibility: compatibility(),
            entries: vec![Entry::Session, Entry::Presentation],
        },
        Message::Select {
            version: 1,
            compatibility: compatibility(),
            generation,
            entry: Entry::Presentation,
        },
        Message::Prepared {
            generation,
            entry: Entry::Session,
            plans: vec![Plan {
                facet: FacetId(1),
                name: "facet".into(),
                declarations,
            }],
        },
        Message::PrepareFailed {
            generation,
            message: "setup".into(),
        },
        Message::PreparationAccepted { generation },
        Message::PreparationRejected {
            generation,
            message: "rejected".into(),
        },
        Message::SnapshotAck {
            generation,
            subscription: SubscriptionId(1),
            sequence: 7,
        },
        Message::Delta {
            generation,
            owner: owner(),
            subscription: SubscriptionId(1),
            origin: StateOrigin {
                source: SourceId(1),
                instance: None,
            },
            snapshot: snapshot(),
        },
        Message::DeltaAck {
            generation,
            subscription: SubscriptionId(1),
            sequence: 8,
            delivery: DeliveryOutcome::Delivered,
        },
        Message::Cancel {
            generation,
            request,
            owner: owner(),
            cancellation: CancellationId(1),
        },
        Message::CancelAck {
            generation,
            request,
            settled: false,
        },
        Message::CancelAck {
            generation,
            request,
            settled: true,
        },
        Message::Close { generation },
        Message::StateUnavailable {
            generation,
            owner: owner(),
            subscription: SubscriptionId(1),
            origin: StateOrigin {
                source: SourceId(1),
                instance: None,
            },
        },
        Message::UnavailableAck {
            generation,
            subscription: SubscriptionId(1),
            origin: StateOrigin {
                source: SourceId(1),
                instance: None,
            },
        },
        Message::Delta {
            generation,
            owner: Owner::Observation {
                facet: FacetId(1),
                subscription: SubscriptionId(1),
                instance: InstanceId(1),
            },
            subscription: SubscriptionId(2),
            origin: StateOrigin {
                source: SourceId(2),
                instance: Some(InstanceId(1)),
            },
            snapshot: snapshot(),
        },
        Message::Dispose {
            generation,
            request,
        },
        Message::Fatal {
            message: "failure".into(),
        },
    ];
    for operation in operations() {
        for issuer in [Issuer::Host, Issuer::Child] {
            messages.push(Message::Request {
                generation,
                request: Request { issuer, ..request },
                owner: owner(),
                cancellation: CancellationId(1),
                parent: Some(request),
                operation: operation.clone(),
            });
        }
    }
    messages.extend(outcomes().into_iter().map(|outcome| Message::Reply {
        generation,
        request,
        outcome,
    }));
    let encoded = messages
        .iter()
        .map(encode)
        .collect::<Result<Vec<_>>>()?
        .concat();
    let mut decoder = FrameDecoder::new(FrameDecoderOptions::default()).map_err(codec)?;
    let mut received = Vec::new();
    for chunk in encoded.chunks(7) {
        for payload in decoder.push(chunk).map_err(codec)? {
            received.push(decode(&payload)?);
        }
    }
    decoder.end().map_err(codec)?;
    assert_eq!(received, messages);
    let mut decoder = FrameDecoder::new(FrameDecoderOptions::default()).map_err(codec)?;
    assert_eq!(decoder.push(&encoded).map_err(codec)?.len(), messages.len());
    Ok(())
}

#[test]
fn structural_rejection_is_strict_and_bounded() -> Result<()> {
    for bytes in [
        vec![
            0xa2, 0x64, b'k', b'i', b'n', b'd', 0x65, b'f', b'a', b't', b'a', b'l', 0x64, b'k',
            b'i', b'n', b'd', 0x65, b'f', b'a', b't', b'a', b'l',
        ],
        vec![0x9f, 0xff],
        vec![0xa0, 0x00],
        vec![0x5a, 0xff, 0xff, 0xff, 0xff],
    ] {
        assert!(decode(&bytes).is_err());
    }
    let malformed = [
        json!({"kind":"fatal","message":"x","extra":true}),
        json!({"kind":"fatal"}),
        json!({"kind":"close","generation":0}),
        json!({"kind":"close","generation":-1}),
        json!({"kind":"close","generation":9_007_199_254_740_992_u64}),
        json!({"kind":"request","generation":1,"request":{"issuer":"host","id":1},"owner":{"kind":"facet","facet":1},"cancellation":1,"parent":null,"operation":{"kind":"activate"}}),
        json!({"kind":"select","version":2,"compatibility":{"plugin":"x","release":"1","bridge":"1"},"generation":1,"entry":"session"}),
    ];
    for value in malformed {
        if let Ok(value) = to_cbor(&value) {
            let bytes = encode_cbor(&value, &CborOptions::default()).map_err(codec)?;
            assert!(decode(&bytes).is_err());
        }
    }
    assert!(
        encode(&Message::Close {
            generation: Generation(0)
        })
        .is_err()
    );
    assert!(
        encode(&Message::Fatal {
            message: "x".repeat(DEFAULT_MAX_FRAME_LENGTH)
        })
        .is_err()
    );
    let mut decoder = FrameDecoder::new(FrameDecoderOptions::default()).map_err(codec)?;
    assert!(decoder.push(&[1, 0, 0, 1]).is_err());
    let safe = Message::Close {
        generation: Generation(MAX_ID),
    };
    let encoded = encode(&safe)?;
    let mut safe_decoder = FrameDecoder::new(FrameDecoderOptions::default()).map_err(codec)?;
    let payload = safe_decoder
        .push(&encoded)
        .map_err(codec)?
        .pop()
        .ok_or_else(|| protocol("missing safe-id fixture"))?;
    assert_eq!(decode(&payload)?, safe);
    let deep = [vec![0x81; 1024], vec![0xf6]].concat();
    assert!(decode(&deep).is_err());
    let mut decoder = FrameDecoder::new(FrameDecoderOptions::default()).map_err(codec)?;
    assert!(decoder.push(&[1, 0, 0, 0]).is_ok());
    let mut decoder = FrameDecoder::new(FrameDecoderOptions::default()).map_err(codec)?;
    decoder.push(&[0, 0, 0, 3, 0xa0]).map_err(codec)?;
    assert!(decoder.end().is_err());
    Ok(())
}
