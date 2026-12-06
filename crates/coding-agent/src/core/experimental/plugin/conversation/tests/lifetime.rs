use super::*;

async fn expect_outcome(peer: &mut Peer, request: Request, outcome: Outcome) -> Result<()> {
    assert_eq!(
        peer.read().await?,
        Message::Reply {
            generation: Generation(1),
            request,
            outcome,
        }
    );
    Ok(())
}

async fn observation_event(
    peer: &mut Peer,
    owner: Owner,
    subscription: SubscriptionId,
    event: ObservationEvent,
) -> Result<()> {
    let request = peer
        .request(
            owner,
            Operation::Observed {
                subscription,
                event,
            },
        )
        .await?;
    expect_outcome(peer, request, Outcome::Observed).await
}

#[test]
fn observation_admission_preserves_live_limit_and_exact_retired_refusal() -> Result<()> {
    let mut conversation = Conversation::new();
    let owner = Owner::Facet { facet: FacetId(1) };
    let subscription = SubscriptionId(2);
    let object = ObjectId(3);
    let service = ServiceBuilder::keyed("fixture.observation-capacity")?.finish()?;
    conversation.recorded.objects.insert(
        object,
        Object::Observe {
            owner,
            service,
            body: Rc::new(|_, _, _| Box::pin(async { Ok(()) })),
        },
    );
    conversation.authority.owners.insert(owner, Life::Active);
    for index in 1..wire::LIMIT {
        let instance =
            InstanceId(u64::try_from(index).map_err(crate::experimental::plugin::codec)?);
        conversation.authority.owners.insert(
            Owner::Observation {
                facet: owner.facet(),
                subscription,
                instance,
            },
            Life::Active,
        );
    }
    let admit = |authority: &Authority, instance| {
        conversation.observation_instances(authority, owner, object, subscription, &[instance])
    };
    let mut authority = conversation.authority.clone();
    assert!(matches!(
        admit(&authority, InstanceId(9000)),
        Err(PluginError::Limit)
    ));
    authority.retire_exact(Owner::Observation {
        facet: owner.facet(),
        subscription,
        instance: InstanceId(1),
    });
    admit(&authority, InstanceId(9000))?;
    assert!(matches!(
        admit(&authority, InstanceId(1)),
        Err(PluginError::Protocol(message)) if message.contains("reused observation incarnation")
    ));
    Ok(())
}

#[tokio::test]
async fn encoded_observation_churn_reclaims_capacity_but_refuses_exact_retired_identity()
-> Result<()> {
    let keyed = ServiceBuilder::keyed("fixture.observation-lifetime")?.finish()?;
    let facet = FacetDefinition::new("fixture.observation-lifetime.facet", move |setup| {
        setup.observe(&keyed, |_, _, _| Box::pin(async { Ok(()) }))
    });
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
        let owner = peer.activate(plan).await?;
        let object = plan
            .declarations
            .iter()
            .find_map(|declaration| match declaration {
                Declaration::Observe { object, .. } => Some(*object),
                _ => None,
            })
            .ok_or_else(|| protocol("missing observer"))?;
        let subscription = SubscriptionId(700);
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
        for index in 0..=wire::LIMIT {
            let instance =
                InstanceId(u64::try_from(index).map_err(crate::experimental::plugin::codec)? + 900);
            observation_event(
                &mut peer,
                owner,
                subscription,
                ObservationEvent::Spawned { instance },
            )
            .await?;
            observation_event(
                &mut peer,
                owner,
                subscription,
                ObservationEvent::Closed { instance },
            )
            .await?;
        }
        peer.request(
            owner,
            Operation::Observed {
                subscription,
                event: ObservationEvent::Spawned {
                    instance: InstanceId(900),
                },
            },
        )
        .await?;
        // Keep the transport open so EOF cannot masquerade as replay refusal.
        let mut byte = [0];
        assert_eq!(
            peer.io
                .read(&mut byte)
                .await
                .map_err(crate::experimental::plugin::codec)?,
            0
        );
        Ok::<_, PluginError>(())
    };
    tokio::time::timeout(Duration::from_secs(60), async move {
        let (child, peer) = tokio::join!(Box::pin(child), Box::pin(peer));
        peer?;
        assert!(
            matches!(child, Err(PluginError::Protocol(ref message))
                if message.contains("reused observation incarnation")),
            "expected exact retired observation refusal, got {child:?}"
        );
        Ok(())
    })
    .await
    .map_err(|_| protocol("observation lifetime fixture exceeded its failure bound"))?
}

fn spawn_reply(
    conversation: &mut Conversation,
    owner: Owner,
    instance: InstanceId,
    key: String,
) -> Result<()> {
    let request = Request {
        issuer: Issuer::Child,
        id: RequestId(conversation.authority.fresh()?),
    };
    let cancellation = CancellationId(conversation.authority.fresh()?);
    conversation.authority.pending.insert(
        request,
        PendingMeta {
            owner,
            cancellation,
            operation: RequestMeta::Spawn {
                slot: SlotId(40),
                key: key.clone(),
            },
            result: None,
            cancelled: false,
            parent: None,
            cancel_acknowledged: false,
            cancel_sent: false,
        },
    );
    conversation.waiting.insert(
        request,
        Waiting {
            ticket: Rc::new(()),
            reply: None,
            effect: Effect::Spawn {
                objects: Vec::new(),
                slot: SlotId(40),
                key,
            },
            followers: Vec::new(),
        },
    );
    conversation.peer_reply(
        Generation(1),
        request,
        Outcome::Spawned {
            instance,
            lease: LeaseId(instance.0 + 100),
        },
    )
}

#[test]
fn retired_instance_key_allocations_leave_authority_and_its_candidates() -> Result<()> {
    let mut conversation = Conversation::new();
    let owner = Owner::Facet { facet: FacetId(1) };
    conversation.authority.generation = Some(Generation(1));
    conversation.authority.owners.insert(owner, Life::Active);
    for id in [10, 11] {
        spawn_reply(&mut conversation, owner, InstanceId(id), "key".repeat(1024))?;
    }
    conversation.authority.retire(Owner::Instance {
        facet: owner.facet(),
        instance: InstanceId(10),
    });
    let retired = &conversation.authority.instances[&InstanceId(10)];
    assert!(!retired.live);
    assert_eq!(
        retired.key.capacity(),
        0,
        "retirement must drop key storage"
    );
    assert_eq!(retired.lease, LeaseId(110));
    assert_eq!(retired.owner, owner);
    assert_eq!(retired.slot, SlotId(40));
    assert_eq!(
        conversation.authority.instances[&InstanceId(11)].key,
        "key".repeat(1024)
    );
    conversation.authority.retire(owner);
    spawn_reply(
        &mut conversation,
        owner,
        InstanceId(12),
        "late".repeat(1024),
    )?;
    for authority in [&conversation.authority, &conversation.authority.clone()] {
        for instance in authority.instances.values() {
            assert!(!instance.live);
            assert_eq!(
                instance.key.capacity(),
                0,
                "retired candidate retains a key"
            );
        }
        assert_eq!(authority.instances.len(), 3, "retain exact replay metadata");
    }
    Ok(())
}

fn keyed_fixture() -> Result<PluginDefinition> {
    let keyed = ServiceBuilder::keyed("fixture.key-lifetime")?.finish()?;
    let (service, run) = singleton_method::<(), Data<bool>>("fixture.key-driver", "run")?;
    let facet = FacetDefinition::new("fixture.key-lifetime.facet", move |setup| {
        let spawner = setup.provide_many(&keyed)?;
        let keyed = keyed.clone();
        provide_method(setup, &service, &run, move |context, ()| {
            let spawner = spawner.clone();
            let keyed = keyed.clone();
            Box::pin(async move {
                let runtime = context.runtime();
                let key = "application-key".repeat(128);
                let old = runtime
                    .spawn(&spawner, &key, keyed.implementation())
                    .await?;
                assert!(matches!(
                    runtime.spawn(&spawner, &key, keyed.implementation()).await,
                    Err(PluginError::Invalid(_))
                ));
                old.close().await?;
                let new = runtime
                    .spawn(&spawner, &key, keyed.implementation())
                    .await?;
                old.close().await?;
                assert!(matches!(
                    runtime.spawn(&spawner, &key, keyed.implementation()).await,
                    Err(PluginError::Invalid(_))
                ));
                new.close().await?;
                Ok(Data(true))
            })
        })
    });
    definition(facet)
}

async fn acknowledge_keyed_incarnation(peer: &mut Peer, instance: InstanceId) -> Result<()> {
    let Message::Request {
        request,
        operation: Operation::Spawn { key, .. },
        ..
    } = peer.read().await?
    else {
        return Err(protocol("missing keyed spawn"));
    };
    assert_eq!(key, "application-key".repeat(128));
    let lease = LeaseId(instance.0 + 100);
    peer.reply(request, Outcome::Spawned { instance, lease })
        .await?;
    let Message::Request {
        request,
        operation:
            Operation::CloseInstance {
                instance: actual,
                lease: actual_lease,
            },
        ..
    } = peer.read().await?
    else {
        return Err(protocol("duplicate key escaped or exact close missing"));
    };
    assert_eq!((actual, actual_lease), (instance, lease));
    peer.reply(request, Outcome::InstanceClosed).await
}

#[tokio::test]
async fn encoded_key_reuse_keeps_live_duplicates_and_delayed_old_close_fenced() -> Result<()> {
    let (child, mut peer) = connected_fixture(keyed_fixture()?);
    let peer = async move {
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
        for instance in [InstanceId(10), InstanceId(11)] {
            acknowledge_keyed_incarnation(&mut peer, instance).await?;
        }
        expect_outcome(
            &mut peer,
            run,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
        )
        .await?;
        peer.dispose(owner).await
    };
    tokio::time::timeout(Duration::from_secs(60), async move {
        let (child, peer) = tokio::join!(Box::pin(child), Box::pin(peer));
        peer?;
        child
    })
    .await
    .map_err(|_| protocol("key lifetime fixture exceeded its failure bound"))?
}
