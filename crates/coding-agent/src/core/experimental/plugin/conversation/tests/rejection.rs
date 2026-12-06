//! Refusals are injected as bytes and cannot execute a child method.

use super::*;

#[derive(Clone, Copy)]
enum Bad {
    Stale,
    Undeclared,
    CrossOwner,
    BeforeActive,
    BeforeAccepted,
    WrongBridge,
    WrongVersion,
    DuplicateSelect,
    Truncated,
    Oversized,
    ForgedCallback,
    DuplicateOffer,
    WrongSignature,
    UnknownOffer,
    UnusedOffer,
}

#[tokio::test]
async fn encoded_refusal_never_executes_or_replays_and_cleans_once() -> Result<()> {
    for bad in [
        Bad::Stale,
        Bad::Undeclared,
        Bad::CrossOwner,
        Bad::BeforeActive,
        Bad::BeforeAccepted,
        Bad::WrongBridge,
        Bad::WrongVersion,
        Bad::DuplicateSelect,
        Bad::Truncated,
        Bad::Oversized,
        Bad::ForgedCallback,
        Bad::DuplicateOffer,
        Bad::WrongSignature,
        Bad::UnknownOffer,
        Bad::UnusedOffer,
    ] {
        refusal(bad).await?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "each malformed peer shares real setup and cleanup assertions"
)]
async fn refusal(bad: Bad) -> Result<()> {
    let executed = Rc::new(std::cell::Cell::new(0));
    let cleaned = Rc::new(std::cell::Cell::new(0));
    let executions = executed.clone();
    let cleanups = cleaned.clone();
    let mut service = ServiceBuilder::singleton("fixture.refusal")?;
    let run = service.method::<(), Data<bool>>("run")?;
    let accept = service.method::<(Callback<(), Data<bool>>,), Data<bool>>("accept")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.refusal.facet", move |setup| {
        let cleanups = cleanups.clone();
        setup.own(move || {
            Box::pin(async move {
                cleanups.set(cleanups.get() + 1);
                Ok(())
            })
        })?;
        let mut implementation = service.implementation();
        let run_executions = executions.clone();
        implementation.method(&run, move |_, ()| {
            run_executions.set(run_executions.get() + 1);
            Box::pin(async { Ok(Data(true)) })
        })?;
        let callback_executions = executions.clone();
        implementation.method(&accept, move |_, (_callback,)| {
            callback_executions.set(callback_executions.get() + 1);
            Box::pin(async { Ok(Data(true)) })
        })?;
        setup.provide(&service, implementation)
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let definition = PluginDefinition::new("fixture.native", "release-1", "bridge-1")?.entry(
        PluginEntry::Session,
        vec![facet, FacetDefinition::new("fixture.other", |_| Ok(()))],
    )?;
    let child = serve_over(definition, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let Message::Hello { compatibility, .. } = peer.read().await? else {
            return Err(protocol("no hello"));
        };
        let selected = Message::Select {
            version: 1,
            compatibility,
            generation: Generation(1),
            entry: Entry::Session,
        };
        if matches!(bad, Bad::WrongBridge | Bad::WrongVersion) {
            let mut json = serde_json::to_value(selected).map_err(super::super::super::codec)?;
            if matches!(bad, Bad::WrongBridge) {
                json["compatibility"]["bridge"] = json!("wrong");
            } else {
                json["version"] = json!(2);
            }
            let text = serde_json::to_string(&json).map_err(super::super::super::codec)?;
            // The strict schema encoder deliberately cannot encode a wrong version.
            // Encode only this hostile fixture using the real CBOR substrate.
            let value = wire::test_value(&text)?;
            peer.io
                .write_all(&value)
                .await
                .map_err(super::super::super::codec)?;
            return Ok::<_, PluginError>(());
        }
        peer.send(selected.clone()).await?;
        let Message::Prepared { plans, .. } = peer.read().await? else {
            return Err(protocol("no plan"));
        };
        let plan = plans.first().ok_or_else(|| protocol("no facet"))?;
        let owner = Owner::Facet { facet: plan.facet };
        if !matches!(bad, Bad::BeforeAccepted) {
            peer.send(Message::PreparationAccepted {
                generation: Generation(1),
            })
            .await?;
        }
        match bad {
            Bad::WrongBridge | Bad::WrongVersion => {
                return Err(protocol("unreachable fixture branch"));
            }
            Bad::DuplicateSelect => peer.send(selected).await?,
            Bad::Truncated => {
                peer.io
                    .write_all(&[0, 0, 0, 5, 0xa0])
                    .await
                    .map_err(super::super::super::codec)?;
            }
            Bad::Oversized => {
                peer.io
                    .write_all(&[1, 0, 0, 1])
                    .await
                    .map_err(super::super::super::codec)?;
            }
            Bad::BeforeAccepted => {
                peer.request(
                    owner,
                    Operation::Bind {
                        uses: Vec::new(),
                        spawners: Vec::new(),
                    },
                )
                .await?;
            }
            _ => {
                if !matches!(bad, Bad::BeforeActive) {
                    peer.activate(plan).await?;
                }
                let caller = if matches!(bad, Bad::CrossOwner) {
                    peer.activate(
                        plans
                            .get(1)
                            .ok_or_else(|| protocol("missing second owner"))?,
                    )
                    .await?
                } else {
                    owner
                };
                peer.next += 1;
                let callback_case = matches!(
                    bad,
                    Bad::ForgedCallback
                        | Bad::DuplicateOffer
                        | Bad::WrongSignature
                        | Bad::UnknownOffer
                );
                let target = if matches!(bad, Bad::Undeclared) {
                    ObjectId(99_999)
                } else if callback_case {
                    method(plan, "accept")?
                } else {
                    method(plan, "run")?
                };
                peer.send(Message::Request {
                    generation: if matches!(bad, Bad::Stale) {
                        Generation(2)
                    } else {
                        Generation(1)
                    },
                    request: Request {
                        issuer: Issuer::Host,
                        id: RequestId(peer.next),
                    },
                    owner: caller,
                    cancellation: CancellationId(peer.next),
                    parent: None,
                    operation: Operation::Call {
                        target: Target::Object { object: target },
                        args: if matches!(bad, Bad::ForgedCallback) {
                            Payload::Tuple(vec![Payload::Data(
                                json!({"issuer":"host","callback":500,"lease":600}),
                            )])
                        } else if callback_case {
                            Payload::Tuple(vec![Payload::Callback(Capability {
                                issuer: Issuer::Host,
                                callback: CallbackId(500),
                                lease: LeaseId(600),
                            })])
                        } else {
                            Payload::Tuple(Vec::new())
                        },
                        offers: if matches!(
                            bad,
                            Bad::DuplicateOffer | Bad::WrongSignature | Bad::UnusedOffer
                        ) {
                            let offer = Offer {
                                capability: Capability {
                                    issuer: Issuer::Host,
                                    callback: CallbackId(500),
                                    lease: LeaseId(600),
                                },
                                owner,
                                args: if matches!(bad, Bad::WrongSignature) {
                                    Layout::Data
                                } else {
                                    Layout::Tuple(Vec::new())
                                },
                                result: Layout::Data,
                            };
                            if matches!(bad, Bad::DuplicateOffer) {
                                vec![offer.clone(), offer]
                            } else {
                                vec![offer]
                            }
                        } else {
                            Vec::new()
                        },
                    },
                })
                .await?;
                if matches!(bad, Bad::BeforeActive) {
                    let Message::Reply {
                        outcome: Outcome::Error { .. },
                        ..
                    } = peer.read().await?
                    else {
                        return Err(protocol("inactive request was not correlated"));
                    };
                }
            }
        }
        Ok(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert!(child.is_err());
    assert_eq!(executed.get(), 0);
    let expected = u32::from(!matches!(bad, Bad::WrongBridge | Bad::WrongVersion));
    assert_eq!(cleaned.get(), expected);
    Ok(())
}

#[tokio::test]
async fn encoded_setup_failure_publishes_no_partial_plan_and_runs_tail_cleanup() -> Result<()> {
    let order = Rc::new(RefCell::new(Vec::new()));
    let captures = order.clone();
    let facet = FacetDefinition::new("fixture.failed-setup", move |setup| {
        for value in [1, 2, 3] {
            let order = captures.clone();
            setup.own(move || {
                Box::pin(async move {
                    order.borrow_mut().push(value);
                    Ok(())
                })
            })?;
        }
        Err(invalid("deliberate setup failure"))
    });
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let child = serve_over(definition(facet)?, input, output);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let Message::Hello { compatibility, .. } = peer.read().await? else {
            return Err(protocol("no hello"));
        };
        peer.send(Message::Select {
            version: 1,
            compatibility,
            generation: Generation(1),
            entry: Entry::Session,
        })
        .await?;
        assert!(matches!(peer.read().await?, Message::PrepareFailed { .. }));
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert_eq!(child, Err(invalid("deliberate setup failure")));
    assert_eq!(*order.borrow(), vec![3, 2, 1]);
    Ok(())
}
