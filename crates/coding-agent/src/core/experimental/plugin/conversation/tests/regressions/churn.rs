use super::*;

#[tokio::test]
async fn encoded_sequential_released_imports_do_not_exhaust_lease_capacity() -> Result<()> {
    let mut host = ServiceBuilder::singleton("fixture.lease-factory")?;
    let make = host.method::<(), Callback<(), Data<bool>>>("make")?;
    let host = host.finish()?;
    let mut service = ServiceBuilder::singleton("fixture.lease-churn")?;
    let run = service.method::<(), Data<bool>>("run")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.lease-churn.facet", move |setup| {
        let requirement = setup.use_service(&host)?;
        let mut implementation = service.implementation();
        let make = make.clone();
        implementation.method(&run, move |context, ()| {
            let requirement = requirement.clone();
            let make = make.clone();
            Box::pin(async move {
                let host = context.runtime().service(&requirement)?;
                for _ in 0..=wire::LIMIT {
                    let callback = host.call(&make, (), &context).await?;
                    callback.release().await?;
                }
                Ok(Data(true))
            })
        })?;
        setup.provide(&service, implementation)
    });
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
            let owner = peer.activate(plan).await?;
            let original = call(&mut peer, owner, method(plan, "run")?).await?;
            for index in 0..=wire::LIMIT {
                let Message::Request {
                    request,
                    operation: Operation::Call { .. },
                    ..
                } = peer.read().await?
                else {
                    return Err(protocol(
                        "lease churn stopped before live capacity was reached",
                    ));
                };
                let id = u64::try_from(index).map_err(crate::experimental::plugin::codec)? + 500;
                let capability = Capability {
                    issuer: Issuer::Host,
                    callback: CallbackId(id),
                    lease: LeaseId(id),
                };
                peer.reply(
                    request,
                    Outcome::Value {
                        payload: Payload::Callback(capability.clone()),
                        offers: vec![Offer {
                            capability: capability.clone(),
                            owner,
                            args: Layout::Tuple(Vec::new()),
                            result: Layout::Data,
                        }],
                    },
                )
                .await?;
                let Message::Request {
                    request,
                    operation: Operation::Release { capability: actual },
                    ..
                } = peer.read().await?
                else {
                    return Err(protocol("fresh lease was not released"));
                };
                assert_eq!(actual, capability);
                peer.reply(request, Outcome::Released).await?;
            }
            value(&mut peer, original, json!(true)).await?;
            peer.dispose(owner).await
        };
        let (child, peer) = tokio::join!(serve_over(definition(facet)?, input, output), peer);
        peer?;
        child
    })
    .await
}

#[test]
fn identity_allocation_does_not_limit_completed_lifetime_work() -> Result<()> {
    let mut authority = Authority::default();
    let mut previous = 0;
    for _ in 0..=wire::LIMIT * 16 {
        let next = authority.fresh()?;
        assert!(next > previous, "identity reuse is not a capacity fix");
        previous = next;
    }
    Ok(())
}
