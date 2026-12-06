use super::*;
use crate::experimental::plugin::StateSubscription;

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "encoded subscription and partial retirement precede private retained-payload inspection"
)]
async fn encoded_retirement_reclaims_replica_payload_while_other_facet_survives() -> Result<()> {
    let retained: Rc<RefCell<Option<StateSubscription<Value>>>> = Rc::default();
    let subscription_handle = retained.clone();
    let mut host = ServiceBuilder::singleton("fixture.replica-host")?;
    let state = host.state::<Value>("state")?;
    let host = host.finish()?;
    let mut service = ServiceBuilder::singleton("fixture.replica-consumer")?;
    let subscribe = service.method::<(), Data<bool>>("subscribe")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.replica-consumer.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let mut implementation = service.implementation();
        let state = state.clone();
        let retained = retained.clone();
        implementation.method(&subscribe, move |context, ()| {
            let state = state.clone();
            let requirement = requirement.clone();
            let retained = retained.clone();
            Box::pin(async move {
                let subscription = context
                    .runtime()
                    .service(&requirement)?
                    .subscribe(&state)
                    .await?;
                *retained.borrow_mut() = Some(subscription);
                Ok(Data(true))
            })
        })?;
        setup.provide(&service, implementation)
    });
    let survivor = FacetDefinition::new("fixture.replica-survivor", |_| Ok(()));
    let definition = PluginDefinition::new("fixture.native", "release-1", "bridge-1")?
        .entry(PluginEntry::Session, vec![facet, survivor])?;
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    bounded(async move {
        let peer = async move {
            let mut peer = Peer {
                io: host_io,
                next: 0,
            };
            let plans = peer.prepare().await?;
            let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
            let survivor = plans.get(1).ok_or_else(|| protocol("missing survivor"))?;
            let owner = peer.activate(plan).await?;
            peer.activate(survivor).await?;
            let original = call(&mut peer, owner, method(plan, "subscribe")?).await?;
            let Message::Request {
                request,
                operation: Operation::Subscribe { subscription, .. },
                ..
            } = peer.read().await?
            else {
                return Err(protocol("missing Subscribe"));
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
                        sequence: 0,
                        ops: vec![Delta::Replace {
                            value: json!({"payload":"queued application value"}),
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
                    sequence: 0,
                }
            );
            value(&mut peer, original, json!(true)).await?;
            let retire = peer.request(owner, Operation::Retire).await?;
            assert_eq!(
                peer.read().await?,
                Message::Reply {
                    generation: Generation(1),
                    request: retire,
                    outcome: Outcome::Retired,
                }
            );
            subscription_handle.borrow_mut().take();
            // EOF ends only the driver; inspect before fail() destroys the whole generation.
            peer.io
                .shutdown()
                .await
                .map_err(crate::experimental::plugin::codec)?;
            Ok(())
        };
        let mut conversation = Conversation::new();
        let (child, peer) = tokio::join!(drive(&mut conversation, definition, input, output), peer);
        let retained_payloads = conversation.replicas.len();
        let live_owners = conversation
            .authority
            .owners
            .values()
            .filter(|life| **life == Life::Active)
            .count();
        let cleanup = conversation.fail().await;
        peer?;
        assert_eq!(child, Err(PluginError::ConnectionLost));
        cleanup?;
        assert_eq!(
            live_owners, 1,
            "whole-generation teardown cannot prove partial reclamation"
        );
        assert_eq!(
            retained_payloads, 0,
            "retired replica retains snapshot and delivery queue"
        );
        Ok(())
    })
    .await
}
