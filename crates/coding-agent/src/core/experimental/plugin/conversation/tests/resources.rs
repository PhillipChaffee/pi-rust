//! Runtime resources and initial state barriers use the encoded peer, not direct actor injection.

use super::*;
use crate::experimental::plugin::Delivery;

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "pre-activation observation, callback transfer, and exact retirement share one encoded instance"
)]
async fn encoded_observation_grants_reentry_and_retirement_fences_its_callback() -> Result<()> {
    let executed = Rc::new(std::cell::Cell::new(0));
    let executions = executed.clone();
    let mut keyed = ServiceBuilder::keyed("fixture.observed")?;
    let register = keyed.method::<(Callback<(), Data<bool>>,), Data<bool>>("register")?;
    let keyed = keyed.finish()?;
    let facet = FacetDefinition::new("fixture.observer", move |setup| {
        let register = register.clone();
        let executions = executions.clone();
        setup.observe(&keyed, move |runtime, view, context| {
            let register = register.clone();
            let executions = executions.clone();
            Box::pin(async move {
                let callback = runtime.callback(move |_, ()| {
                    executions.set(executions.get() + 1);
                    Box::pin(async { Ok(Data(true)) })
                })?;
                view.call(&register, (callback,), &context).await?;
                Ok(())
            })
        })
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
        let owner = Owner::Facet { facet: plan.facet };
        let object = plan
            .declarations
            .iter()
            .find_map(|declaration| match declaration {
                Declaration::Observe { object, .. } => Some(*object),
                _ => None,
            })
            .ok_or_else(|| protocol("missing observer"))?;
        let bind = peer
            .request(
                owner,
                Operation::Bind {
                    uses: Vec::new(),
                    spawners: Vec::new(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: bind,
                outcome: Outcome::Bound
            }
        );
        let instance = InstanceId(501);
        let subscription = SubscriptionId(601);
        let capability =
            register_observer(&mut peer, owner, object, subscription, instance).await?;
        let surviving_subscription = SubscriptionId(602);
        let surviving =
            register_observer(&mut peer, owner, object, surviving_subscription, instance).await?;
        let close = peer
            .request(owner, Operation::ObservationClose { subscription })
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: close,
                outcome: Outcome::ObservationClosed
            }
        );
        let stale = peer
            .request(
                Owner::Observation {
                    facet: owner.facet(),
                    subscription,
                    instance,
                },
                Operation::Invoke {
                    capability,
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Reply {
            request,
            outcome: Outcome::Error { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("retired observation callback was not fenced"));
        };
        assert_eq!(request, stale);
        let live = peer
            .request(
                Owner::Observation {
                    facet: owner.facet(),
                    subscription: surviving_subscription,
                    instance,
                },
                Operation::Invoke {
                    capability: surviving,
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: live,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        let activate = peer.request(owner, Operation::Activate).await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: activate,
                outcome: Outcome::Activated
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    assert_eq!(executed.get(), 1);
    Ok(())
}

async fn register_observer(
    peer: &mut Peer,
    owner: Owner,
    object: ObjectId,
    subscription: SubscriptionId,
    instance: InstanceId,
) -> Result<Capability> {
    let start = peer
        .request(
            owner,
            Operation::ObservationStart {
                object,
                subscription,
                instances: vec![instance],
            },
        )
        .await?;
    let mut registration = None;
    for _ in 0..2 {
        match peer.read().await? {
            Message::Reply {
                request,
                outcome: Outcome::ObservationReady,
                ..
            } => assert_eq!(request, start),
            Message::Request {
                request,
                owner: actual_owner,
                operation:
                    Operation::Call {
                        target:
                            Target::Instance {
                                instance: actual_instance,
                                ..
                            },
                        offers,
                        ..
                    },
                ..
            } => {
                assert_eq!(
                    actual_owner,
                    Owner::Observation {
                        facet: owner.facet(),
                        subscription,
                        instance
                    }
                );
                assert_eq!(actual_instance, instance);
                registration = Some((
                    request,
                    offers
                        .first()
                        .ok_or_else(|| protocol("missing observation callback"))?
                        .capability
                        .clone(),
                ));
            }
            _ => return Err(protocol("unexpected observation trace")),
        }
    }
    let (request, capability) =
        registration.ok_or_else(|| protocol("observation did not reenter"))?;
    peer.reply(
        request,
        Outcome::Value {
            payload: Payload::Data(json!(true)),
            offers: Vec::new(),
        },
    )
    .await?;
    Ok(capability)
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the snapshot acknowledgement is proved before application polling in one causal trace"
)]
async fn encoded_snapshot_installation_precedes_updates_without_waiting_for_next() -> Result<()> {
    let mut host = ServiceBuilder::singleton("fixture.state-host")?;
    let state = host.state::<Value>("state")?;
    let installed = host.method::<(), Data<bool>>("installed")?;
    let host = host.finish()?;
    let mut child = ServiceBuilder::singleton("fixture.state-child")?;
    let run = child.method::<(), Data<Vec<Value>>>("run")?;
    let child = child.finish()?;
    let facet = FacetDefinition::new("fixture.state-child.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let mut implementation = child.implementation();
        let state = state.clone();
        let installed = installed.clone();
        implementation.method(&run, move |context, ()| {
            let requirement = requirement.clone();
            let state = state.clone();
            let installed = installed.clone();
            Box::pin(async move {
                let service = context.runtime().service(&requirement)?;
                let mut subscription = service.subscribe(&state).await?;
                service.call(&installed, (), &context).await?;
                let initial = subscription.next().await?;
                let update = subscription.next().await?;
                let Some(Delivery::Hydrate(initial)) = initial else {
                    return Err(protocol("missing hydration"));
                };
                let Some(Delivery::Update(update)) = update else {
                    return Err(protocol("missing update"));
                };
                subscription.close().await?;
                subscription.close().await?;
                Ok(Data(vec![initial, update]))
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
            request,
            operation: Operation::Subscribe { subscription, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no subscription"));
        };
        peer.reply(
            request,
            Outcome::Snapshot {
                subscription,
                origin: StateOrigin {
                    source: SourceId(777),
                    instance: None,
                },
                snapshot: Snapshot {
                    sequence: 42,
                    ops: vec![Delta::Replace {
                        value: json!({"count":0}),
                    }],
                },
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::SnapshotAck {
                generation: Generation(1),
                subscription,
                sequence: 42
            }
        );
        let Message::Request {
            request: installed,
            operation: Operation::Call { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("subscribe awaited application next"));
        };
        peer.send(Message::Delta {
            generation: Generation(1),
            owner,
            subscription,
            origin: StateOrigin {
                source: SourceId(777),
                instance: None,
            },
            snapshot: Snapshot {
                sequence: 43,
                ops: vec![Delta::Set {
                    path: vec![Segment::Field("count".into())],
                    value: json!(1),
                }],
            },
        })
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::DeltaAck {
                generation: Generation(1),
                subscription,
                sequence: 43,
                delivery: DeliveryOutcome::Delivered
            }
        );
        peer.reply(
            installed,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
        )
        .await?;
        let Message::Request {
            request: close,
            operation: Operation::Unsubscribe {
                subscription: closed,
            },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no subscription close"));
        };
        assert_eq!(closed, subscription);
        peer.reply(close, Outcome::Unsubscribed).await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: original,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!([{"count":0}, {"count":1}])),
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
    reason = "one encoded trace covers acknowledged state, Own, and exact old/new keyed leases"
)]
async fn encoded_runtime_resources_wait_for_acks_and_close_exact_instances() -> Result<()> {
    let cleanups = Rc::new(RefCell::new(0));
    let cleanup_count = cleanups.clone();
    let mut keyed = ServiceBuilder::keyed("fixture.runtime-keyed")?;
    let echo = keyed.method::<(Data<String>,), Data<String>>("echo")?;
    let keyed = keyed.finish()?;
    let mut child = ServiceBuilder::singleton("fixture.resources")?;
    let run = child.method::<(), Data<bool>>("run")?;
    let ping = child.method::<(), Data<bool>>("ping")?;
    let child = child.finish()?;
    let facet = FacetDefinition::new("fixture.resources.facet", move |setup| {
        let spawner = setup.provide_many(&keyed)?;
        let mut implementation = child.implementation();
        implementation.method(&ping, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
        let echo = echo.clone();
        let keyed = keyed.clone();
        let cleanup_count = cleanup_count.clone();
        implementation.method(&run, move |context, ()| {
            let spawner = spawner.clone();
            let keyed = keyed.clone();
            let echo = echo.clone();
            let cleanup_count = cleanup_count.clone();
            Box::pin(async move {
                let runtime = context.runtime();
                let source = runtime.state(0_u32).await?;
                assert_eq!(source.read_only().read()?, 0);
                source
                    .edit_and_publish(&context, |edit| edit.set(&[], 1_u32))
                    .await?;
                assert_eq!(source.read_only().read()?, 1);
                runtime
                    .own(move || {
                        Box::pin(async move {
                            *cleanup_count.borrow_mut() += 1;
                            Ok(())
                        })
                    })
                    .await?;
                let instance = || -> Result<_> {
                    let mut implementation = keyed.implementation();
                    implementation
                        .method(&echo, |_, (value,)| Box::pin(async move { Ok(value) }))?;
                    Ok(implementation)
                };
                let old = runtime.spawn(&spawner, "same-key", instance()?).await?;
                old.close().await?;
                let new = runtime.spawn(&spawner, "same-key", instance()?).await?;
                old.close().await?;
                new.close().await?;
                Ok(Data(true))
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
            request,
            operation: Operation::CreateState { snapshot, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("runtime source missing"));
        };
        assert_eq!(snapshot.sequence, 0);
        assert_eq!(snapshot.ops, vec![Delta::Replace { value: json!(0) }]);
        progress_before_resource_ack(&mut peer, owner, plan).await?;
        peer.reply(request, Outcome::StateCreated).await?;
        let Message::Request {
            request,
            operation: Operation::Publish {
                sequence: 1, ops, ..
            },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("runtime scalar publication missing"));
        };
        assert_eq!(ops, vec![Delta::Replace { value: json!(1) }]);
        progress_before_resource_ack(&mut peer, owner, plan).await?;
        peer.reply(
            request,
            Outcome::Publication {
                accepted_sequence: 1,
                delivery: DeliveryOutcome::Delivered,
            },
        )
        .await?;
        let Message::Request {
            request,
            operation: Operation::Own { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("runtime Own missing"));
        };
        progress_before_resource_ack(&mut peer, owner, plan).await?;
        peer.reply(request, Outcome::Owned).await?;
        let mut old_object = None;
        for (instance, lease) in [
            (InstanceId(100), LeaseId(200)),
            (InstanceId(101), LeaseId(201)),
        ] {
            let Message::Request {
                request: spawn,
                operation: Operation::Spawn { key, members, .. },
                ..
            } = peer.read().await?
            else {
                return Err(protocol("runtime spawn missing or repeated close replayed"));
            };
            assert_eq!(key, "same-key");
            let object = members
                .iter()
                .find_map(|binding| match binding {
                    Binding::Method { object, .. } => Some(*object),
                    _ => None,
                })
                .ok_or_else(|| protocol("missing retained keyed method"))?;
            assert_ne!(old_object, Some(object));
            old_object = Some(object);
            peer.reply(spawn, Outcome::Spawned { instance, lease })
                .await?;
            let Message::Request {
                request: close,
                operation:
                    Operation::CloseInstance {
                        instance: closed,
                        lease: closed_lease,
                    },
                ..
            } = peer.read().await?
            else {
                return Err(protocol("runtime exact close missing"));
            };
            assert_eq!((closed, closed_lease), (instance, lease));
            // The instance remains callable until its close acknowledgement linearizes retirement.
            let invocation = peer
                .request(
                    Owner::Instance {
                        facet: owner.facet(),
                        instance,
                    },
                    Operation::Call {
                        target: Target::Object { object },
                        args: Payload::Tuple(vec![Payload::Data(json!("live"))]),
                        offers: Vec::new(),
                    },
                )
                .await?;
            assert_eq!(
                peer.read().await?,
                Message::Reply {
                    generation: Generation(1),
                    request: invocation,
                    outcome: Outcome::Value {
                        payload: Payload::Data(json!("live")),
                        offers: Vec::new()
                    }
                }
            );
            peer.reply(close, Outcome::InstanceClosed).await?;
        }
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: original,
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
    assert_eq!(*cleanups.borrow(), 1);
    Ok(())
}

async fn progress_before_resource_ack(peer: &mut Peer, owner: Owner, plan: &Plan) -> Result<()> {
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
    Ok(())
}

fn buffered_subscription_definition() -> Result<PluginDefinition> {
    let mut host = ServiceBuilder::singleton("fixture.buffer-host")?;
    let state = host.state::<Value>("state")?;
    let hold = host.method::<(), Data<bool>>("hold")?;
    let host = host.finish()?;
    let mut child = ServiceBuilder::singleton("fixture.buffer-child")?;
    let run = child.method::<(), Data<bool>>("run")?;
    let child = child.finish()?;
    definition(FacetDefinition::new(
        "fixture.buffer-child.facet",
        move |setup| {
            let requirement = setup.use_service(&host)?;
            let mut implementation = child.implementation();
            let state = state.clone();
            let hold = hold.clone();
            implementation.method(&run, move |context, ()| {
                let requirement = requirement.clone();
                let state = state.clone();
                let hold = hold.clone();
                Box::pin(async move {
                    let service = context.runtime().service(&requirement)?;
                    let _subscription = service.subscribe(&state).await?;
                    service.call(&hold, (), &context).await
                })
            })?;
            setup.provide(&child, implementation)
        },
    ))
}

#[derive(Clone, Copy)]
enum StateBoundary {
    BeforeSnapshot,
    Duplicate,
    Gap,
    Overflow,
    WrongProducer,
}

#[tokio::test]
async fn encoded_state_rejects_before_snapshot_duplicate_gap_and_buffer_overflow() -> Result<()> {
    for boundary in [
        StateBoundary::BeforeSnapshot,
        StateBoundary::Duplicate,
        StateBoundary::Gap,
        StateBoundary::Overflow,
        StateBoundary::WrongProducer,
    ] {
        state_boundary(boundary).await?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "one encoded subscription fixture exercises each strict ingress boundary without bypassing transport"
)]
async fn state_boundary(boundary: StateBoundary) -> Result<()> {
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(buffered_subscription_definition()?, input, output);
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
                    object: method(plan, "run")?,
                },
                args: Payload::Tuple(Vec::new()),
                offers: Vec::new(),
            },
        )
        .await?;
        let Message::Request {
            request,
            operation: Operation::Subscribe { subscription, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no subscription"));
        };
        if !matches!(boundary, StateBoundary::BeforeSnapshot) {
            peer.reply(
                request,
                Outcome::Snapshot {
                    subscription,
                    origin: StateOrigin {
                        source: SourceId(777),
                        instance: None,
                    },
                    snapshot: Snapshot {
                        sequence: 10,
                        ops: vec![Delta::Replace {
                            value: json!({"count":0}),
                        }],
                    },
                },
            )
            .await?;
            assert_eq!(
                peer.read().await?,
                Message::SnapshotAck {
                    generation: Generation(1),
                    subscription,
                    sequence: 10
                }
            );
            assert!(matches!(
                peer.read().await?,
                Message::Request {
                    operation: Operation::Call { .. },
                    ..
                }
            ));
        }
        let count = if matches!(boundary, StateBoundary::Overflow) {
            wire::LIMIT
        } else {
            1
        };
        for offset in 1..=count {
            let sequence = match boundary {
                StateBoundary::Duplicate => 10,
                StateBoundary::Gap => 12,
                StateBoundary::BeforeSnapshot
                | StateBoundary::Overflow
                | StateBoundary::WrongProducer => 10 + offset as u64,
            };
            peer.send(Message::Delta {
                generation: Generation(1),
                owner,
                subscription,
                origin: StateOrigin {
                    source: SourceId(if matches!(boundary, StateBoundary::WrongProducer) {
                        778
                    } else {
                        777
                    }),
                    instance: None,
                },
                snapshot: Snapshot {
                    sequence,
                    ops: vec![Delta::Set {
                        path: vec![Segment::Field("count".into())],
                        value: json!(offset),
                    }],
                },
            })
            .await?;
            if matches!(boundary, StateBoundary::Overflow) && offset < count {
                assert_eq!(
                    peer.read().await?,
                    Message::DeltaAck {
                        generation: Generation(1),
                        subscription,
                        sequence,
                        delivery: DeliveryOutcome::Delivered
                    }
                );
            }
        }
        let mut byte = [0];
        assert_eq!(
            peer.io
                .read(&mut byte)
                .await
                .map_err(super::super::super::codec)?,
            0
        );
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    if matches!(boundary, StateBoundary::Overflow) {
        assert_eq!(child, Err(PluginError::Limit));
    } else {
        assert!(matches!(child, Err(PluginError::Protocol(_))));
    }
    Ok(())
}

#[tokio::test]
async fn encoded_unacknowledged_runtime_resources_cannot_be_disposed_or_invoked() -> Result<()> {
    for own in [false, true] {
        unacknowledged_resource(own).await?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "the peer attempts authority before each resource acknowledgement and proves no premature execution"
)]
async fn unacknowledged_resource(own: bool) -> Result<()> {
    let executions = Rc::new(std::cell::Cell::new(0));
    let cleanups = Rc::new(std::cell::Cell::new(0));
    let method_effects = executions.clone();
    let cleanup_effects = cleanups.clone();
    let mut keyed = ServiceBuilder::keyed("fixture.pending-keyed")?;
    let invoke = keyed.method::<(), Data<bool>>("invoke")?;
    let keyed = keyed.finish()?;
    let mut service = ServiceBuilder::singleton("fixture.pending-resources")?;
    let run = service.method::<(), Data<bool>>("run")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.pending-resources.facet", move |setup| {
        let spawner = setup.provide_many(&keyed)?;
        if !own {
            let cleanups = cleanup_effects.clone();
            setup.own(move || {
                Box::pin(async move {
                    cleanups.set(cleanups.get() + 1);
                    Ok(())
                })
            })?;
        }
        let mut implementation = service.implementation();
        let keyed = keyed.clone();
        let invoke = invoke.clone();
        let executions = method_effects.clone();
        let cleanups = cleanup_effects.clone();
        implementation.method(&run, move |context, ()| {
            let spawner = spawner.clone();
            let keyed = keyed.clone();
            let invoke = invoke.clone();
            let executions = executions.clone();
            let cleanups = cleanups.clone();
            Box::pin(async move {
                if own {
                    context
                        .runtime()
                        .own(move || {
                            Box::pin(async move {
                                cleanups.set(cleanups.get() + 1);
                                Ok(())
                            })
                        })
                        .await?;
                } else {
                    let mut implementation = keyed.implementation();
                    implementation.method(&invoke, move |_, ()| {
                        executions.set(executions.get() + 1);
                        Box::pin(async { Ok(Data(true)) })
                    })?;
                    context
                        .runtime()
                        .spawn(&spawner, "pending", implementation)
                        .await?;
                }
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
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        peer.request(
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
        let Message::Request { operation, .. } = peer.read().await? else {
            return Err(protocol("no pending resource"));
        };
        let forbidden = match operation {
            Operation::Own { object } if own => Operation::DisposeResource { object },
            Operation::Spawn { members, .. } if !own => {
                let object = members
                    .iter()
                    .find_map(|member| match member {
                        Binding::Method { object, .. } => Some(*object),
                        _ => None,
                    })
                    .ok_or_else(|| protocol("no pending instance method"))?;
                Operation::Call {
                    target: Target::Object { object },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                }
            }
            _ => return Err(protocol("wrong pending resource")),
        };
        peer.request(owner, forbidden).await?;
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert!(matches!(child, Err(PluginError::Protocol(_))));
    assert_eq!(executions.get(), 0);
    assert_eq!(cleanups.get(), 1);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "source retirement must preserve queued updates and a fresh subscription must bind a distinct producer"
)]
async fn encoded_source_unavailable_orders_delivery_before_explicit_rebinding() -> Result<()> {
    let mut host = ServiceBuilder::singleton("fixture.rebinding-state")?;
    let state = host.state::<Value>("state")?;
    let host = host.finish()?;
    let mut child = ServiceBuilder::singleton("fixture.state-reader")?;
    let run = child.method::<(), Data<Vec<Value>>>("run")?;
    let child = child.finish()?;
    let facet = FacetDefinition::new("fixture.state-reader.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let mut implementation = child.implementation();
        let state = state.clone();
        implementation.method(&run, move |context, ()| {
            let requirement = requirement.clone();
            let state = state.clone();
            Box::pin(async move {
                let view = context.runtime().service(&requirement)?;
                let mut old = view.subscribe(&state).await?;
                let Some(Delivery::Hydrate(initial)) = old.next().await? else {
                    return Err(protocol("missing old hydration"));
                };
                let Some(Delivery::Update(update)) = old.next().await? else {
                    return Err(protocol("missing ordered update"));
                };
                assert_eq!(old.next().await?, Some(Delivery::Unavailable));
                assert_eq!(old.next().await?, None);
                old.close().await?;
                let mut new = view.subscribe(&state).await?;
                let Some(Delivery::Hydrate(replacement)) = new.next().await? else {
                    return Err(protocol("missing new hydration"));
                };
                new.close().await?;
                Ok(Data(vec![initial, update, replacement]))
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
            request,
            operation: Operation::Subscribe { subscription, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no old subscription"));
        };
        let origin = StateOrigin {
            source: SourceId(777),
            instance: None,
        };
        peer.reply(
            request,
            Outcome::Snapshot {
                subscription,
                origin,
                snapshot: Snapshot {
                    sequence: 10,
                    ops: vec![Delta::Replace {
                        value: json!({"count":0}),
                    }],
                },
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::SnapshotAck {
                generation: Generation(1),
                subscription,
                sequence: 10
            }
        );
        peer.send(Message::Delta {
            generation: Generation(1),
            owner,
            subscription,
            origin,
            snapshot: Snapshot {
                sequence: 11,
                ops: vec![Delta::Set {
                    path: vec![Segment::Field("count".into())],
                    value: json!(1),
                }],
            },
        })
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::DeltaAck {
                generation: Generation(1),
                subscription,
                sequence: 11,
                delivery: DeliveryOutcome::Delivered
            }
        );
        peer.send(Message::StateUnavailable {
            generation: Generation(1),
            owner,
            subscription,
            origin,
        })
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::UnavailableAck {
                generation: Generation(1),
                subscription,
                origin
            }
        );
        let Message::Request {
            request,
            operation:
                Operation::Subscribe {
                    subscription: replacement,
                    ..
                },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no explicit replacement subscription"));
        };
        assert_ne!(replacement, subscription);
        let new_origin = StateOrigin {
            source: SourceId(778),
            instance: None,
        };
        peer.reply(
            request,
            Outcome::Snapshot {
                subscription: replacement,
                origin: new_origin,
                snapshot: Snapshot {
                    sequence: 90,
                    ops: vec![Delta::Replace {
                        value: json!({"count":2}),
                    }],
                },
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::SnapshotAck {
                generation: Generation(1),
                subscription: replacement,
                sequence: 90
            }
        );
        let Message::Request {
            request: close,
            operation: Operation::Unsubscribe {
                subscription: closed,
            },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no replacement close"));
        };
        assert_eq!(closed, replacement);
        peer.reply(close, Outcome::Unsubscribed).await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: original,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!([{"count":0},{"count":1},{"count":2}])),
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
    reason = "a keyed invocation must retain the captured producer's facet ownership across instance retirement"
)]
async fn encoded_keyed_method_writes_a_captured_facet_producer_without_rebinding_it() -> Result<()>
{
    let mut keyed = ServiceBuilder::keyed("fixture.shared-writer")?;
    let update = keyed.method::<(), Data<bool>>("update")?;
    let keyed = keyed.finish()?;
    let mut child = ServiceBuilder::singleton("fixture.shared-parent")?;
    let run = child.method::<(), Data<bool>>("run")?;
    let child = child.finish()?;
    let facet = FacetDefinition::new("fixture.shared-parent.facet", move |setup| {
        let source = setup.local_state(json!({"count":0}))?;
        let spawner = setup.provide_many(&keyed)?;
        let mut implementation = child.implementation();
        let keyed = keyed.clone();
        let update = update.clone();
        implementation.method(&run, move |context, ()| {
            let keyed = keyed.clone();
            let update = update.clone();
            let source = source.clone();
            let spawner = spawner.clone();
            Box::pin(async move {
                let mut implementation = keyed.implementation();
                let writer = source.clone();
                implementation.method(&update, move |context, ()| {
                    let writer = writer.clone();
                    Box::pin(async move {
                        writer
                            .edit_and_publish(&context, |edit| {
                                edit.set(&[PathSegment::Field("count".into())], 1)
                            })
                            .await?;
                        Ok(Data(true))
                    })
                })?;
                let lease = context
                    .runtime()
                    .spawn(&spawner, "shared", implementation)
                    .await?;
                lease.close().await?;
                source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("count".into())], 2)
                    })
                    .await?;
                Ok(Data(true))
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
            request: spawn,
            operation: Operation::Spawn { members, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no spawn"));
        };
        let object = members
            .iter()
            .find_map(|member| match member {
                Binding::Method { object, .. } => Some(*object),
                _ => None,
            })
            .ok_or_else(|| protocol("no update method"))?;
        let instance = InstanceId(100);
        peer.reply(
            spawn,
            Outcome::Spawned {
                instance,
                lease: LeaseId(200),
            },
        )
        .await?;
        let Message::Request {
            request: close,
            operation: Operation::CloseInstance { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no held close"));
        };
        let update = peer
            .request(
                Owner::Instance {
                    facet: owner.facet(),
                    instance,
                },
                Operation::Call {
                    target: Target::Object { object },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Request {
            request: publication,
            owner: producer_owner,
            parent,
            operation: Operation::Publish { sequence: 1, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol(
                "captured producer could not publish from keyed method",
            ));
        };
        assert_eq!(producer_owner, owner);
        assert_eq!(parent, Some(update));
        peer.reply(
            publication,
            Outcome::Publication {
                accepted_sequence: 1,
                delivery: DeliveryOutcome::Delivered,
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: update,
                outcome: Outcome::Value {
                    payload: Payload::Data(json!(true)),
                    offers: Vec::new()
                }
            }
        );
        peer.reply(close, Outcome::InstanceClosed).await?;
        let Message::Request {
            request: publication,
            owner: producer_owner,
            operation: Operation::Publish { sequence: 2, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("instance retirement fenced the facet producer"));
        };
        assert_eq!(producer_owner, owner);
        peer.reply(
            publication,
            Outcome::Publication {
                accepted_sequence: 2,
                delivery: DeliveryOutcome::Delivered,
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: original,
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
