use super::*;

#[derive(Clone, Copy, Debug)]
enum InvalidRequest {
    LateBind,
    ActivateWithoutBind,
    DeactivateBeforeBind,
    ReusedCancellation,
    DuplicateUse,
    WrongSlotMode,
    ForeignRelease,
    WrongDirection,
    UnknownObservationObject,
    ObservationBeforeBind,
    DuplicateObservation,
    UnknownObservedClose,
    UnknownObservationClose,
}

fn boundary_definition() -> Result<PluginDefinition> {
    let host = ServiceBuilder::singleton("fixture.boundary-host")?.finish()?;
    let keyed = ServiceBuilder::keyed("fixture.boundary-keyed")?.finish()?;
    let facet = FacetDefinition::new("fixture.boundary.facet", move |setup| {
        setup.use_service(&host)?;
        setup.observe(&keyed, |_, _, _| Box::pin(async { Ok(()) }))
    });
    definition(facet)
}

fn observation_object(plan: &Plan) -> Result<ObjectId> {
    plan.declarations
        .iter()
        .find_map(|declaration| match declaration {
            Declaration::Observe { object, .. } => Some(*object),
            _ => None,
        })
        .ok_or_else(|| protocol("missing observer"))
}

#[tokio::test]
async fn encoded_invalid_lifecycle_requests_fail_closed_at_the_boundary() -> Result<()> {
    for invalid in [
        InvalidRequest::LateBind,
        InvalidRequest::ActivateWithoutBind,
        InvalidRequest::DeactivateBeforeBind,
        InvalidRequest::ReusedCancellation,
        InvalidRequest::DuplicateUse,
        InvalidRequest::WrongSlotMode,
        InvalidRequest::ForeignRelease,
        InvalidRequest::WrongDirection,
        InvalidRequest::UnknownObservationObject,
        InvalidRequest::ObservationBeforeBind,
        InvalidRequest::DuplicateObservation,
        InvalidRequest::UnknownObservedClose,
        InvalidRequest::UnknownObservationClose,
    ] {
        reject_lifecycle(invalid).await?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "invalid frames share one real setup and terminal refusal assertion"
)]
async fn reject_lifecycle(invalid: InvalidRequest) -> Result<()> {
    let (child, mut peer) = connected_fixture(boundary_definition()?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = Owner::Facet { facet: plan.facet };
        let object = observation_object(&plan)?;
        let subscription = SubscriptionId(700);
        let slot = plan
            .declarations
            .iter()
            .find_map(|declaration| match declaration {
                Declaration::Use { slot, .. } => Some(*slot),
                _ => None,
            })
            .ok_or_else(|| protocol("missing use"))?;
        if !matches!(
            invalid,
            InvalidRequest::ActivateWithoutBind
                | InvalidRequest::DeactivateBeforeBind
                | InvalidRequest::DuplicateUse
                | InvalidRequest::WrongSlotMode
                | InvalidRequest::ObservationBeforeBind
        ) {
            peer.activate(&plan).await?;
        }
        if matches!(
            invalid,
            InvalidRequest::DuplicateObservation | InvalidRequest::UnknownObservedClose
        ) {
            let start = peer
                .request(
                    owner,
                    Operation::ObservationStart {
                        object,
                        subscription,
                        instances: Vec::new(),
                    },
                )
                .await?;
            expect_outcome(&mut peer, start, Outcome::ObservationReady).await?;
        }
        let operation = match invalid {
            InvalidRequest::LateBind => Operation::Bind {
                uses: Vec::new(),
                spawners: Vec::new(),
            },
            InvalidRequest::ActivateWithoutBind => Operation::Activate,
            InvalidRequest::DeactivateBeforeBind => Operation::Deactivate,
            InvalidRequest::ReusedCancellation => Operation::ObservationStart {
                object,
                subscription,
                instances: Vec::new(),
            },
            InvalidRequest::DuplicateUse => Operation::Bind {
                uses: vec![slot, slot],
                spawners: Vec::new(),
            },
            InvalidRequest::WrongSlotMode => Operation::Bind {
                uses: Vec::new(),
                spawners: vec![slot],
            },
            InvalidRequest::ForeignRelease => Operation::Release {
                capability: Capability {
                    issuer: Issuer::Host,
                    callback: CallbackId(1),
                    lease: LeaseId(1),
                },
            },
            InvalidRequest::WrongDirection => Operation::CreateState {
                source: SourceId(1),
                snapshot: Snapshot {
                    sequence: 0,
                    ops: vec![Delta::Replace { value: Value::Null }],
                },
            },
            InvalidRequest::UnknownObservationObject => Operation::ObservationStart {
                object: ObjectId(900),
                subscription,
                instances: Vec::new(),
            },
            InvalidRequest::ObservationBeforeBind | InvalidRequest::DuplicateObservation => {
                Operation::ObservationStart {
                    object,
                    subscription,
                    instances: Vec::new(),
                }
            }
            InvalidRequest::UnknownObservedClose => Operation::Observed {
                subscription,
                event: ObservationEvent::Closed {
                    instance: InstanceId(999),
                },
            },
            InvalidRequest::UnknownObservationClose => Operation::ObservationClose { subscription },
        };
        peer.next += 1;
        peer.send(Message::Request {
            generation: Generation(1),
            request: Request {
                issuer: Issuer::Host,
                id: RequestId(peer.next),
            },
            owner,
            cancellation: CancellationId(
                if matches!(invalid, InvalidRequest::ReusedCancellation) {
                    1
                } else {
                    peer.next
                },
            ),
            parent: None,
            operation,
        })
        .await?;
        peer.expect_eof().await?;
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert!(
        matches!(child, Err(PluginError::Protocol(_))),
        "{invalid:?}: {child:?}"
    );
    Ok(())
}

#[tokio::test]
async fn encoded_observation_unavailable_retires_all_instances_and_accepts_fresh_ones() -> Result<()>
{
    let (child, mut peer) = connected_fixture(boundary_definition()?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let subscription = SubscriptionId(800);
        let start = peer
            .request(
                owner,
                Operation::ObservationStart {
                    object: observation_object(&plan)?,
                    subscription,
                    instances: vec![InstanceId(10), InstanceId(11)],
                },
            )
            .await?;
        expect_outcome(&mut peer, start, Outcome::ObservationReady).await?;
        for event in [
            ObservationEvent::Unavailable,
            ObservationEvent::Spawned {
                instance: InstanceId(12),
            },
            ObservationEvent::Replaced {
                old: InstanceId(12),
                new: InstanceId(13),
            },
            ObservationEvent::Closed {
                instance: InstanceId(13),
            },
        ] {
            let request = peer
                .request(
                    owner,
                    Operation::Observed {
                        subscription,
                        event,
                    },
                )
                .await?;
            expect_outcome(&mut peer, request, Outcome::Observed).await?;
        }
        let close = peer
            .request(owner, Operation::ObservationClose { subscription })
            .await?;
        expect_outcome(&mut peer, close, Outcome::ObservationClosed).await?;
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
async fn encoded_host_preparation_rejection_remains_a_remote_error() -> Result<()> {
    let (child, mut peer) = connected_fixture(boundary_definition()?);
    let peer = async move {
        let Message::Hello { compatibility, .. } = peer.read().await? else {
            return Err(protocol("missing hello"));
        };
        peer.send(Message::Select {
            version: 1,
            compatibility,
            generation: Generation(1),
            entry: Entry::Session,
        })
        .await?;
        assert!(matches!(peer.read().await?, Message::Prepared { .. }));
        peer.send(Message::PreparationRejected {
            generation: Generation(1),
            message: "graph refused".into(),
        })
        .await?;
        peer.expect_eof().await?;
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert_eq!(child, Err(PluginError::Remote("graph refused".into())));
    Ok(())
}
