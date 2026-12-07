use super::*;
use crate::experimental::plugin::Delivery;

fn subscription_definition() -> Result<PluginDefinition> {
    let mut host = ServiceBuilder::singleton("fixture.subscription-host")?;
    let state = host.state::<u32>("state")?;
    let host = host.finish()?;
    let (service, run) = singleton_method::<(), Data<bool>>("fixture.subscription-driver", "run")?;
    let facet = FacetDefinition::new("fixture.subscription.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let state = state.clone();
        provide_method(setup, &service, &run, move |context, ()| {
            let requirement = requirement.clone();
            let state = state.clone();
            Box::pin(async move {
                let view = context.runtime().service(&requirement)?;
                let diagnostic = format!("{view:?}");
                assert!(diagnostic.contains("fixture.subscription-host"));
                assert!(!diagnostic.contains("slot"));
                let mut first = view.subscribe(&state).await?;
                assert_eq!(format!("{first:?}"), "StateSubscription { .. }");
                assert_eq!(first.next().await?, Some(Delivery::Hydrate(7)));
                first.close().await?;
                first.close().await?;
                let mut second = view.subscribe(&state).await?;
                assert_eq!(second.next().await?, Some(Delivery::Hydrate(7)));
                drop(second);
                Ok(Data(true))
            })
        })
    });
    definition(facet)
}

#[tokio::test]
async fn encoded_subscription_explicit_close_is_idempotent_and_drop_unsubscribes() -> Result<()> {
    let (child, mut peer) = connected_fixture(subscription_definition()?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let run = peer.call_empty(owner, method(&plan, "run")?).await?;
        for index in 0..2 {
            let Message::Request {
                request,
                operation: Operation::Subscribe { subscription, .. },
                ..
            } = peer.read().await?
            else {
                return Err(protocol(
                    "missing subscription or repeated explicit close escaped",
                ));
            };
            peer.reply(
                request,
                Outcome::Snapshot {
                    subscription,
                    origin: StateOrigin {
                        source: SourceId(900),
                        instance: None,
                    },
                    snapshot: Snapshot {
                        sequence: 0,
                        ops: vec![Delta::Replace { value: json!(7) }],
                    },
                },
            )
            .await?;
            assert_eq!(
                peer.read().await?,
                Message::SnapshotAck {
                    generation: Generation(1),
                    subscription,
                    sequence: 0
                }
            );
            if index == 0 {
                let Message::Request {
                    request,
                    operation:
                        Operation::Unsubscribe {
                            subscription: actual,
                        },
                    ..
                } = peer.read().await?
                else {
                    return Err(protocol("explicit unsubscribe missing"));
                };
                assert_eq!(actual, subscription);
                peer.reply(request, Outcome::Unsubscribed).await?;
            } else {
                let mut returned = false;
                let mut closed = false;
                for _ in 0..2 {
                    match peer.read().await? {
                        Message::Request {
                            request,
                            operation:
                                Operation::Unsubscribe {
                                    subscription: actual,
                                },
                            ..
                        } => {
                            assert_eq!(actual, subscription);
                            closed = true;
                            peer.reply(request, Outcome::Unsubscribed).await?;
                        }
                        Message::Reply {
                            request,
                            outcome:
                                Outcome::Value {
                                    payload: Payload::Data(value),
                                    offers,
                                },
                            ..
                        } => {
                            assert_eq!(request, run);
                            assert_eq!(value, json!(true));
                            assert!(offers.is_empty());
                            returned = true;
                        }
                        message => {
                            return Err(protocol(format!(
                                "unexpected dropped subscription frame: {message:?}"
                            )));
                        }
                    }
                }
                assert!(closed && returned);
            }
        }
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
async fn encoded_snapshot_rejects_mismatched_subscription_and_instance_identity() -> Result<()> {
    for wrong_subscription in [true, false] {
        let (child, mut peer) = connected_fixture(subscription_definition()?);
        let peer = async move {
            let plan = peer.prepare_one().await?;
            let owner = peer.activate(&plan).await?;
            peer.call_empty(owner, method(&plan, "run")?).await?;
            let Message::Request {
                request,
                operation: Operation::Subscribe { subscription, .. },
                ..
            } = peer.read().await?
            else {
                return Err(protocol("missing subscription"));
            };
            peer.reply(
                request,
                Outcome::Snapshot {
                    subscription: if wrong_subscription {
                        SubscriptionId(subscription.0 + 1)
                    } else {
                        subscription
                    },
                    origin: StateOrigin {
                        source: SourceId(900),
                        instance: if wrong_subscription {
                            None
                        } else {
                            Some(InstanceId(1))
                        },
                    },
                    snapshot: Snapshot {
                        sequence: 0,
                        ops: vec![Delta::Replace { value: json!(7) }],
                    },
                },
            )
            .await?;
            peer.expect_eof().await?;
            Ok::<_, PluginError>(())
        };
        let (child, peer) = tokio::join!(child, peer);
        peer?;
        let expected = if wrong_subscription {
            "snapshot subscription mismatch"
        } else {
            "state snapshot producer or instance mismatch"
        };
        assert!(matches!(child, Err(PluginError::Protocol(message)) if message == expected));
    }
    Ok(())
}
