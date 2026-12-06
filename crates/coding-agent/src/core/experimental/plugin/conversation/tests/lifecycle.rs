//! Callback lifetime, sequence acceptance, cancellation, and exact local routing.

use super::*;
use crate::experimental::plugin::{LocalValue, State};

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the encoded trace includes origin completion, retained invocation, and idempotent release"
)]
async fn encoded_callback_result_retains_lease_until_release() -> Result<()> {
    let mut service = ServiceBuilder::singleton("fixture.callback-result")?;
    let make = service.method::<(), Callback<(Data<String>,), Presence<Data<Value>>>>("make")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.callback-result.facet", move |setup| {
        let mut implementation = service.implementation();
        implementation.method(&make, |context, ()| {
            Box::pin(async move {
                context.runtime().callback(|_, (Data(value),)| {
                    Box::pin(async move {
                        if value == "absent" {
                            Ok(Presence::Absent)
                        } else {
                            Ok(Presence::Present(Data(Value::Null)))
                        }
                    })
                })
            })
        })?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
        let owner = peer.activate(plan).await?;
        let make = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "make")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Reply {
            request,
            outcome:
                Outcome::Value {
                    payload: Payload::Callback(capability),
                    offers,
                },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("callback result missing"));
        };
        assert_eq!(request, make);
        assert_eq!(offers.len(), 1);
        assert_eq!(
            offers.first().map(|offer| &offer.capability),
            Some(&capability)
        );
        for (argument, expected) in [
            ("absent", Payload::Absent),
            (
                "null",
                Payload::Present(Box::new(Payload::Data(Value::Null))),
            ),
        ] {
            let invoke = peer
                .request(
                    owner,
                    Operation::Invoke {
                        capability: capability.clone(),
                        args: Payload::Tuple(vec![Payload::Data(json!(argument))]),
                        offers: Vec::new(),
                    },
                )
                .await?;
            assert_eq!(
                peer.read().await?,
                Message::Reply {
                    generation: Generation(1),
                    request: invoke,
                    outcome: Outcome::Value {
                        payload: expected,
                        offers: Vec::new()
                    }
                }
            );
        }
        for _ in 0..2 {
            let release = peer
                .request(
                    owner,
                    Operation::Release {
                        capability: capability.clone(),
                    },
                )
                .await?;
            assert_eq!(
                peer.read().await?,
                Message::Reply {
                    generation: Generation(1),
                    request: release,
                    outcome: Outcome::Released
                }
            );
        }
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "consecutive encoded publications prove accepted failure consumes its sequence"
)]
async fn encoded_delivery_failed_consumes_sequence_without_replay() -> Result<()> {
    let mut service = ServiceBuilder::singleton("fixture.sequences")?;
    let run = service.method::<(), Data<bool>>("run")?;
    let service = service.finish()?;
    let retained: Rc<RefCell<Option<State<Value>>>> = Rc::default();
    let source_view = retained.clone();
    let facet = FacetDefinition::new("fixture.sequences.facet", move |setup| {
        let source = setup.local_state(json!({"count":0}))?;
        *source_view.borrow_mut() = Some(source.read_only());
        let mut implementation = service.implementation();
        implementation.method(&run, move |context, ()| {
            let source = source.clone();
            Box::pin(async move {
                let retained = source.read_only();
                let aborted = source
                    .edit_and_publish(&context, move |edit| {
                        assert_eq!(retained.read()?, json!({"count":0}));
                        edit.set(&[PathSegment::Field("count".into())], 99)?;
                        Err(invalid("aborted edit"))
                    })
                    .await;
                assert_eq!(aborted, Err(invalid("aborted edit")));
                assert_eq!(source.read_only().read()?, json!({"count":0}));
                let failed = source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("count".into())], 1)
                    })
                    .await;
                assert_eq!(failed, Err(PluginError::Delivery("listener failed".into())));
                source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("count".into())], 2)
                    })
                    .await?;
                source.flush(&context).await?;
                let rejected = source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("count".into())], 3)
                    })
                    .await;
                assert_eq!(rejected, Err(PluginError::Remote("source rejected".into())));
                let fenced = source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("count".into())], 4)
                    })
                    .await;
                assert_eq!(fenced, Err(PluginError::Retired));
                Ok(Data(true))
            })
        })?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
        let owner = peer.activate(plan).await?;
        let run = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "run")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        for (sequence, delivery) in [
            (1, DeliveryOutcome::Failed("listener failed".into())),
            (2, DeliveryOutcome::Delivered),
        ] {
            let Message::Request {
                request,
                operation:
                    Operation::Publish {
                        sequence: actual,
                        ops,
                        ..
                    },
                ..
            } = peer.read().await?
            else {
                return Err(protocol(
                    "expected publication, not replay or premature completion",
                ));
            };
            assert_eq!(actual, sequence);
            assert_eq!(
                ops,
                vec![Delta::Set {
                    path: vec![Segment::Field("count".into())],
                    value: json!(sequence)
                }]
            );
            peer.reply(
                request,
                Outcome::Publication {
                    accepted_sequence: sequence,
                    delivery,
                },
            )
            .await?;
        }
        let Message::Request {
            request,
            operation: Operation::Publish { sequence: 3, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("missing pre-acceptance rejection fixture"));
        };
        peer.reply(
            request,
            Outcome::PublicationRejected {
                message: "source rejected".into(),
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: run,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    let view = retained.borrow();
    assert_eq!(
        view.as_ref()
            .ok_or_else(|| protocol("missing retained source"))?
            .read()?,
        json!({"count":3})
    );
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the encoded cancellation race includes propagation, terminal settlement, and late reply consumption"
)]
async fn encoded_cancel_pending_call_consumes_late_reply_once() -> Result<()> {
    let mut host = ServiceBuilder::singleton("fixture.pending-host")?;
    let wait = host.method::<(), Data<bool>>("wait")?;
    let host = host.finish()?;
    let mut service = ServiceBuilder::singleton("fixture.cancellable")?;
    let run = service.method::<(), Data<bool>>("run")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.cancellable.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let mut implementation = service.implementation();
        let wait = wait.clone();
        implementation.method(&run, move |context, ()| {
            let requirement = requirement.clone();
            let wait = wait.clone();
            Box::pin(async move {
                context
                    .runtime()
                    .service(&requirement)?
                    .call(&wait, (), &context)
                    .await
            })
        })?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
        let owner = peer.activate(plan).await?;
        let original = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "run")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Request {
            request: outbound, ..
        } = peer.read().await?
        else {
            return Err(protocol("no pending host call"));
        };
        peer.send(Message::Cancel {
            generation: Generation(1),
            request: original,
            owner,
            cancellation: CancellationId(original.id.0),
        })
        .await?;
        let mut seen = BTreeSet::new();
        for _ in 0..3 {
            match peer.read().await? {
                Message::CancelAck {
                    request,
                    settled: false,
                    ..
                } if request == original => {
                    seen.insert("ack");
                }
                Message::Cancel { request, .. } if request == outbound => {
                    seen.insert("propagation");
                }
                Message::Reply {
                    request,
                    outcome: Outcome::Cancelled,
                    ..
                } if request == original => {
                    seen.insert("terminal");
                }
                _ => return Err(protocol("unexpected cancellation trace")),
            }
        }
        assert_eq!(seen.len(), 3);
        peer.reply(
            outbound,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
        )
        .await?;
        peer.send(Message::CancelAck {
            generation: Generation(1),
            request: outbound,
            settled: true,
        })
        .await?;
        peer.send(Message::Cancel {
            generation: Generation(1),
            request: original,
            owner,
            cancellation: CancellationId(original.id.0),
        })
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::CancelAck {
                generation: Generation(1),
                request: original,
                settled: true
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the fixture proves old-provider activation and later live rebinding in one conversation"
)]
async fn encoded_local_read_uses_actual_old_then_new_object() -> Result<()> {
    let mut local = ServiceBuilder::singleton("fixture.local")?.local();
    let value = local.local_value::<Rc<std::cell::Cell<u32>>>("value")?;
    let local = local.finish()?;
    let old = Rc::new(std::cell::Cell::new(10));
    let new = Rc::new(std::cell::Cell::new(20));
    let make_provider = |identity: &str, object: Rc<std::cell::Cell<u32>>| {
        let local = local.clone();
        let value = value.clone();
        FacetDefinition::new(identity, move |setup| {
            let mut implementation = local.implementation();
            implementation.local_value(&value, LocalValue::new(object.clone()))?;
            setup.provide(&local, implementation)
        })
    };
    let old_provider = make_provider("fixture.old", old.clone());
    let new_provider = make_provider("fixture.new", new.clone());
    let mut consumer = ServiceBuilder::singleton("fixture.consumer")?;
    let read = consumer.method::<(), Data<u32>>("read")?;
    let consumer = consumer.finish()?;
    let consumer_facet = FacetDefinition::new("fixture.consumer.facet", move |setup| {
        let requirement = setup.use_service(&local)?;
        let activation_requirement = requirement.clone();
        let activation_member = value.clone();
        let old = old.clone();
        setup.on_activate(move |runtime| {
            let requirement = activation_requirement.clone();
            let member = activation_member.clone();
            let expected = old.clone();
            Box::pin(async move {
                let view = runtime.service(&requirement)?;
                let actual = runtime
                    .with_value(&view, &member, |actual| {
                        assert!(Rc::ptr_eq(actual, &expected));
                        actual.set(11);
                        actual.get()
                    })
                    .await?;
                assert_eq!(actual, 11);
                Ok(())
            })
        })?;
        let mut implementation = consumer.implementation();
        let member = value.clone();
        let expected = new.clone();
        implementation.method(&read, move |context, ()| {
            let requirement = requirement.clone();
            let member = member.clone();
            let expected = expected.clone();
            Box::pin(async move {
                let runtime = context.runtime();
                let view = runtime.service(&requirement)?;
                Ok(Data(
                    runtime
                        .with_value(&view, &member, |actual| {
                            assert!(Rc::ptr_eq(actual, &expected));
                            actual.get()
                        })
                        .await?,
                ))
            })
        })?;
        setup.provide(&consumer, implementation)
    });
    let definition = PluginDefinition::new("fixture.native", "release-1", "bridge-1")?.entry(
        PluginEntry::Session,
        vec![old_provider, new_provider, consumer_facet],
    )?;
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let mut plans = plans.iter();
        let old = plans.next().ok_or_else(|| protocol("missing old"))?;
        let new = plans.next().ok_or_else(|| protocol("missing new"))?;
        let consumer = plans.next().ok_or_else(|| protocol("missing consumer"))?;
        let old_owner = peer.activate(old).await?;
        let new_owner = peer.activate(new).await?;
        let owner = Owner::Facet {
            facet: consumer.facet,
        };
        let uses = consumer
            .declarations
            .iter()
            .filter_map(|declaration| match declaration {
                Declaration::Use { slot, .. } => Some(*slot),
                _ => None,
            })
            .collect();
        let bind = peer
            .request(
                owner,
                Operation::Bind {
                    uses,
                    spawners: Vec::new(),
                },
            )
            .await?;
        let Message::Reply {
            request,
            outcome: Outcome::Bound,
            ..
        } = peer.read().await?
        else {
            return Err(protocol("missing bound"));
        };
        assert_eq!(request, bind);
        let activate = peer.request(owner, Operation::Activate).await?;
        let Message::Request {
            request: resolve,
            operation: Operation::ResolveLocal { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no activation resolution"));
        };
        peer.reply(
            resolve,
            Outcome::Local {
                provider: old_owner,
                object: local_object(old)?,
            },
        )
        .await?;
        let Message::Reply {
            request,
            outcome: Outcome::Activated,
            ..
        } = peer.read().await?
        else {
            return Err(protocol("activation failed"));
        };
        assert_eq!(request, activate);
        let read = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(consumer, "read")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Request {
            request: resolve,
            operation: Operation::ResolveLocal { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no live resolution"));
        };
        peer.reply(
            resolve,
            Outcome::Local {
                provider: new_owner,
                object: local_object(new)?,
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: read,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(20)),
                    offers: Vec::new()
                }
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

fn local_object(plan: &Plan) -> Result<ObjectId> {
    plan.declarations
        .iter()
        .find_map(|declaration| match declaration {
            Declaration::Provide { members, .. } => {
                members.iter().find_map(|binding| match binding {
                    Binding::Local { object, .. } => Some(*object),
                    _ => None,
                })
            }
            _ => None,
        })
        .ok_or_else(|| protocol("no actual local object"))
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "retention, typed imported invocation, and shared clone release need one encoded lease lifetime"
)]
async fn encoded_imported_callback_argument_survives_caller_and_clones_share_release() -> Result<()>
{
    type SavedCallback = Rc<RefCell<Option<Callback<(Data<String>,), Data<bool>>>>>;
    let saved: SavedCallback = Rc::default();
    let mut service = ServiceBuilder::singleton("fixture.imported")?;
    let register =
        service.method::<(Callback<(Data<String>,), Data<bool>>,), Data<()>>("register")?;
    let use_saved = service.method::<(), Data<bool>>("use")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.imported.facet", move |setup| {
        let mut implementation = service.implementation();
        let retained = saved.clone();
        implementation.method(&register, move |_, (callback,)| {
            *retained.borrow_mut() = Some(callback);
            Box::pin(async { Ok(Data(())) })
        })?;
        let retained = saved.clone();
        implementation.method(&use_saved, move |context, ()| {
            let callback = retained.borrow().as_ref().cloned();
            Box::pin(async move {
                let callback = callback.ok_or_else(|| protocol("missing imported callback"))?;
                let result = callback.call((Data("retained".into()),), &context).await?;
                let clone = callback.clone();
                let (first, second) = tokio::join!(callback.release(), clone.release());
                first?;
                second?;
                assert_eq!(
                    clone.call((Data("released".into()),), &context).await,
                    Err(PluginError::Retired)
                );
                Ok(result)
            })
        })?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
        let owner = peer.activate(plan).await?;
        let capability = Capability {
            issuer: Issuer::Host,
            callback: CallbackId(500),
            lease: LeaseId(600),
        };
        let register = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "register")?,
                    },
                    args: Payload::Tuple(vec![Payload::Callback(capability.clone())]),
                    offers: vec![Offer {
                        capability: capability.clone(),
                        owner,
                        args: Layout::Tuple(vec![Layout::Data]),
                        result: Layout::Data,
                    }],
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: register,
                outcome: Outcome::Value {
                    payload: Payload::Data(Value::Null),
                    offers: Vec::new()
                }
            }
        );
        let use_saved = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "use")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Request {
            request: invoke,
            operation:
                Operation::Invoke {
                    capability: actual,
                    args,
                    ..
                },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("retained callback invocation missing"));
        };
        assert_eq!(actual, capability);
        assert_eq!(args, Payload::Tuple(vec![Payload::Data(json!("retained"))]));
        peer.reply(
            invoke,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
        )
        .await?;
        let Message::Request {
            request: release,
            operation: Operation::Release { capability: actual },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("release missing"));
        };
        assert_eq!(actual, capability);
        peer.reply(release, Outcome::Released).await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: use_saved,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
async fn coalesced_cancellation_before_dispatch_never_executes_the_method() -> Result<()> {
    let executed = Rc::new(std::cell::Cell::new(false));
    let effects = executed.clone();
    let mut service = ServiceBuilder::singleton("fixture.before-dispatch")?;
    let run = service.method::<(), Data<bool>>("run")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.before-dispatch.facet", move |setup| {
        let mut implementation = service.implementation();
        let effects = effects.clone();
        implementation.method(&run, move |_, ()| {
            effects.set(true);
            Box::pin(async { Ok(Data(true)) })
        })?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        peer.next += 1;
        let request = Request {
            issuer: Issuer::Host,
            id: RequestId(peer.next),
        };
        let cancellation = CancellationId(peer.next);
        let frames = [
            wire::encode(&Message::Request {
                generation: Generation(1),
                request,
                owner,
                cancellation,
                parent: None,
                operation: Operation::Call {
                    target: Target::Object {
                        object: method(plan, "run")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            })?,
            wire::encode(&Message::Cancel {
                generation: Generation(1),
                request,
                owner,
                cancellation,
            })?,
        ]
        .concat();
        peer.io
            .write_all(&frames)
            .await
            .map_err(super::super::super::codec)?;
        assert_eq!(
            peer.read().await?,
            Message::CancelAck {
                generation: Generation(1),
                request,
                settled: false
            }
        );
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request,
                outcome: Outcome::Cancelled
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    assert!(!executed.get());
    Ok(())
}

struct CallbackDrop(Rc<std::cell::Cell<usize>>);
impl Drop for CallbackDrop {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "two receiver leases must be proved independent while retaining one actual closure"
)]
async fn encoded_separate_callback_leases_release_one_closure_exactly_once() -> Result<()> {
    type BooleanCallback = Callback<(), Data<bool>>;
    let drops = Rc::new(std::cell::Cell::new(0));
    let drop_count = drops.clone();
    let mut service = ServiceBuilder::singleton("fixture.separate-leases")?;
    let pair = service.method::<(), (BooleanCallback, BooleanCallback)>("pair")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.separate-leases.facet", move |setup| {
        let mut implementation = service.implementation();
        let drop_count = drop_count.clone();
        implementation.method(&pair, move |context, ()| {
            let probe = CallbackDrop(drop_count.clone());
            Box::pin(async move {
                let callback = context.runtime().callback(move |_, ()| {
                    std::hint::black_box(&probe);
                    Box::pin(async { Ok(Data(true)) })
                })?;
                Ok((callback.clone(), callback))
            })
        })?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer_drops = drops.clone();
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        peer.request(
            owner,
            Operation::Call {
                target: Target::Object {
                    object: method(plan, "pair")?,
                },
                args: Payload::Tuple(Vec::new()),
                offers: Vec::new(),
            },
        )
        .await?;
        let Message::Reply {
            outcome:
                Outcome::Value {
                    payload: Payload::Tuple(values),
                    offers,
                },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("callback pair missing"));
        };
        let [Payload::Callback(first), Payload::Callback(second)] = values.as_slice() else {
            return Err(protocol("typed callback positions missing"));
        };
        assert_eq!(offers.len(), 2);
        assert_eq!(first.callback, second.callback);
        assert_ne!(first.lease, second.lease);
        let release = peer
            .request(
                owner,
                Operation::Release {
                    capability: first.clone(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: release,
                outcome: Outcome::Released
            }
        );
        assert_eq!(peer_drops.get(), 0);
        let invoke = peer
            .request(
                owner,
                Operation::Invoke {
                    capability: second.clone(),
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: invoke,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        let release = peer
            .request(
                owner,
                Operation::Release {
                    capability: second.clone(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: release,
                outcome: Outcome::Released
            }
        );
        assert_eq!(peer_drops.get(), 1);
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    assert_eq!(drops.get(), 1);
    Ok(())
}

#[tokio::test]
async fn encoded_delegation_and_bad_data_refuse_without_leaking_imported_leases() -> Result<()> {
    for malformed in [false, true] {
        callback_boundary(malformed).await?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "both typed-codec failure and denied delegation must prove correlated refusal and lease release"
)]
async fn callback_boundary(malformed: bool) -> Result<()> {
    type BooleanCallback = Callback<(), Data<bool>>;
    let executed = Rc::new(std::cell::Cell::new(0));
    let effects = executed.clone();
    let mut service = ServiceBuilder::singleton("fixture.callback-boundary")?;
    let delegate = service.method::<(BooleanCallback,), BooleanCallback>("delegate")?;
    let decode = service.method::<(Data<u32>, BooleanCallback), Data<bool>>("decode")?;
    let ping = service.method::<(), Data<bool>>("ping")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.callback-boundary.facet", move |setup| {
        let mut implementation = service.implementation();
        let effects = effects.clone();
        let decode_effects = effects.clone();
        implementation.method(&delegate, move |_, (callback,)| {
            effects.set(effects.get() + 1);
            Box::pin(async move { Ok(callback) })
        })?;
        implementation.method(&decode, move |_, (_, _)| {
            decode_effects.set(decode_effects.get() + 1);
            Box::pin(async { Ok(Data(true)) })
        })?;
        implementation.method(&ping, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        let capability = Capability {
            issuer: Issuer::Host,
            callback: CallbackId(500),
            lease: LeaseId(600),
        };
        let mut args = Vec::new();
        if malformed {
            args.push(Payload::Data(json!("not a u32")));
        }
        args.push(Payload::Callback(capability.clone()));
        let failed = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, if malformed { "decode" } else { "delegate" })?,
                    },
                    args: Payload::Tuple(args),
                    offers: vec![Offer {
                        owner,
                        capability: capability.clone(),
                        args: Layout::Tuple(Vec::new()),
                        result: Layout::Data,
                    }],
                },
            )
            .await?;
        for _ in 0..2 {
            match peer.read().await? {
                Message::Reply {
                    request,
                    outcome: Outcome::Error { .. },
                    ..
                } => assert_eq!(request, failed),
                Message::Request {
                    request,
                    operation: Operation::Release { capability: actual },
                    ..
                } => {
                    assert_eq!(actual, capability);
                    peer.reply(request, Outcome::Released).await?;
                }
                _ => {
                    return Err(protocol(
                        "callback boundary did not refuse and release exactly once",
                    ));
                }
            }
        }
        let ping = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "ping")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: ping,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    assert_eq!(executed.get(), u32::from(!malformed));
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "dropping an outbound future must cancel once without revoking its independently retained callback"
)]
async fn encoded_dropped_caller_cancels_once_and_retained_callback_stays_live() -> Result<()> {
    let mut host = ServiceBuilder::singleton("fixture.drop-host")?;
    let hold = host.method::<(Callback<(), Data<bool>>,), Data<bool>>("hold")?;
    let host = host.finish()?;
    let mut child = ServiceBuilder::singleton("fixture.drop-child")?;
    let run = child.method::<(), Data<bool>>("run")?;
    let child = child.finish()?;
    let facet = FacetDefinition::new("fixture.drop-child.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let mut implementation = child.implementation();
        let hold = hold.clone();
        implementation.method(&run, move |context, ()| {
            let requirement = requirement.clone();
            let hold = hold.clone();
            Box::pin(async move {
                let (send, receive) = oneshot::channel::<()>();
                let gate = Rc::new(RefCell::new(Some(send)));
                let callback = context.runtime().callback(move |_, ()| {
                    let send = gate.borrow_mut().take();
                    Box::pin(async move {
                        if let Some(send) = send {
                            let _ = send.send(());
                        }
                        Ok(Data(true))
                    })
                })?;
                let service = context.runtime().service(&requirement)?;
                tokio::select! {
                    result = service.call(&hold, (callback,), &context) => result,
                    _ = receive => Ok(Data(true)),
                }
            })
        })?;
        setup.provide(&child, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        let original = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "run")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Request {
            request: outbound,
            operation: Operation::Call { offers, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no outbound call"));
        };
        let capability = offers
            .first()
            .ok_or_else(|| protocol("no callback"))?
            .capability
            .clone();
        let trigger = peer
            .request(
                owner,
                Operation::Invoke {
                    capability: capability.clone(),
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let mut seen = BTreeSet::new();
        for _ in 0..3 {
            match peer.read().await? {
                Message::Cancel { request, .. } if request == outbound => {
                    seen.insert("cancel");
                }
                Message::Reply {
                    request,
                    outcome:
                        Outcome::Value {
                            payload: Payload::Data(value),
                            ..
                        },
                    ..
                } if request == original || request == trigger => {
                    assert_eq!(value, json!(true));
                    seen.insert(if request == original {
                        "original"
                    } else {
                        "callback"
                    });
                }
                _ => return Err(protocol("dropped caller did not settle independently")),
            }
        }
        assert_eq!(seen.len(), 3);
        peer.reply(
            outbound,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
        )
        .await?;
        peer.send(Message::CancelAck {
            generation: Generation(1),
            request: outbound,
            settled: true,
        })
        .await?;
        let retained = peer
            .request(
                owner,
                Operation::Invoke {
                    capability,
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: retained,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the encoded reply/cancel race must release a callback that no typed caller received"
)]
async fn encoded_cancel_after_reply_acceptance_releases_unreceived_callback() -> Result<()> {
    let mut host = ServiceBuilder::singleton("fixture.receipt-host")?;
    let factory = host.method::<(), Callback<(), Data<bool>>>("factory")?;
    let host = host.finish()?;
    let mut child = ServiceBuilder::singleton("fixture.receipt-child")?;
    let run = child.method::<(), Data<bool>>("run")?;
    let ping = child.method::<(), Data<bool>>("ping")?;
    let child = child.finish()?;
    let facet = FacetDefinition::new("fixture.receipt-child.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let mut implementation = child.implementation();
        let factory = factory.clone();
        implementation.method(&run, move |context, ()| {
            let requirement = requirement.clone();
            let factory = factory.clone();
            Box::pin(async move {
                let callback = context
                    .runtime()
                    .service(&requirement)?
                    .call(&factory, (), &context)
                    .await?;
                callback.call((), &context).await
            })
        })?;
        implementation.method(&ping, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
        setup.provide(&child, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        let original = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "run")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Request {
            request: outbound,
            operation: Operation::Call { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no factory call"));
        };
        let capability = Capability {
            issuer: Issuer::Host,
            callback: CallbackId(500),
            lease: LeaseId(600),
        };
        let frames = [
            wire::encode(&Message::Reply {
                generation: Generation(1),
                request: outbound,
                outcome: Outcome::Value {
                    payload: Payload::Callback(capability.clone()),
                    offers: vec![Offer {
                        owner,
                        capability: capability.clone(),
                        args: Layout::Tuple(Vec::new()),
                        result: Layout::Data,
                    }],
                },
            })?,
            wire::encode(&Message::Cancel {
                generation: Generation(1),
                request: original,
                owner,
                cancellation: CancellationId(original.id.0),
            })?,
        ]
        .concat();
        peer.io
            .write_all(&frames)
            .await
            .map_err(super::super::super::codec)?;
        let mut seen = BTreeSet::new();
        for _ in 0..3 {
            match peer.read().await? {
                Message::CancelAck {
                    request,
                    settled: false,
                    ..
                } if request == original => {
                    seen.insert("ack");
                }
                Message::Reply {
                    request,
                    outcome: Outcome::Cancelled,
                    ..
                } if request == original => {
                    seen.insert("cancelled");
                }
                Message::Request {
                    request,
                    operation: Operation::Release { capability: actual },
                    ..
                } => {
                    assert_eq!(actual, capability);
                    peer.reply(request, Outcome::Released).await?;
                    seen.insert("released");
                }
                _ => {
                    return Err(protocol(
                        "unreceived callback was invoked, leaked, or replayed",
                    ));
                }
            }
        }
        assert_eq!(seen.len(), 3);
        let ping = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "ping")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: ping,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}
