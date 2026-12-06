use super::*;

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the cancellation and late-success cleanup trace is kept in wire order"
)]
async fn encoded_abandoned_spawn_closes_the_exact_late_success() -> Result<()> {
    let keyed = ServiceBuilder::keyed("fixture.abandoned-spawn")?.finish()?;
    let (service, run) = singleton_method::<(), Data<bool>>("fixture.abandoned-driver", "run")?;
    let (abandon, abandoned) = oneshot::channel();
    let abandoned = Rc::new(RefCell::new(Some(abandoned)));
    let facet = FacetDefinition::new("fixture.abandoned.facet", move |setup| {
        let spawner = setup.provide_many(&keyed)?;
        let abandoned = abandoned.clone();
        let keyed = keyed.clone();
        provide_method(setup, &service, &run, move |context, ()| {
            let abandoned = abandoned.borrow_mut().take();
            let spawner = spawner.clone();
            let keyed = keyed.clone();
            Box::pin(async move {
                let gate = abandoned.ok_or_else(|| protocol("run repeated"))?;
                let spawn = context
                    .runtime()
                    .spawn(&spawner, "key", keyed.implementation());
                tokio::pin!(spawn);
                tokio::select! {
                    biased;
                    result = gate => result.map_err(crate::experimental::plugin::codec)?,
                    result = &mut spawn => return Err(protocol(format!("spawn completed before abandon: {result:?}"))),
                }
                Ok(Data(true))
            })
        })
    });
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let run = peer.call_empty(owner, method(&plan, "run")?).await?;
        let Message::Request {
            request: spawn,
            cancellation,
            operation: Operation::Spawn { .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("missing pending spawn"));
        };
        abandon
            .send(())
            .map_err(|()| protocol("spawn gate dropped"))?;
        let mut cancelled = false;
        let mut returned = false;
        for _ in 0..2 {
            match peer.read().await? {
                Message::Cancel {
                    request,
                    owner: actual,
                    cancellation: actual_cancel,
                    ..
                } => {
                    assert_eq!(
                        (request, actual, actual_cancel),
                        (spawn, owner, cancellation)
                    );
                    cancelled = true;
                    peer.send(Message::CancelAck {
                        generation: Generation(1),
                        request,
                        settled: false,
                    })
                    .await?;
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
                    return Err(protocol(format!("unexpected abandoned frame: {message:?}")));
                }
            }
        }
        assert!(cancelled && returned);
        peer.reply(
            spawn,
            Outcome::Spawned {
                instance: InstanceId(500),
                lease: LeaseId(600),
            },
        )
        .await?;
        let Message::Request {
            request,
            operation: Operation::CloseInstance { instance, lease },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("late spawned instance leaked"));
        };
        assert_eq!((instance, lease), (InstanceId(500), LeaseId(600)));
        peer.reply(request, Outcome::InstanceClosed).await?;
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
async fn encoded_cancelled_background_invocation_refuses_effects_after_retirement() -> Result<()> {
    let retained = Rc::new(RefCell::new(None));
    let capture = retained.clone();
    let facet = FacetDefinition::new("fixture.cancelled-background", move |setup| {
        let capture = capture.clone();
        setup.on_activate(move |runtime| {
            *capture.borrow_mut() = Some(runtime.background_invocation());
            Box::pin(async { Ok(()) })
        })
    });
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let retire = peer.request(owner, Operation::Retire).await?;
        expect_outcome(&mut peer, retire, Outcome::Retired).await?;
        let context = retained
            .borrow()
            .clone()
            .ok_or_else(|| protocol("missing retained context"))?;
        context.cancellation().cancelled().await;
        assert!(context.cancellation().is_cancelled());
        assert_eq!(
            Producer::new(0_u32)?.flush(&context).await,
            Err(PluginError::Cancelled)
        );
        assert!(matches!(
            context
                .runtime()
                .callback(|_, ()| Box::pin(async { Ok(Data(true)) })),
            Err(PluginError::Retired)
        ));
        let (cleaned, completed) = oneshot::channel();
        assert_eq!(
            context
                .runtime()
                .own(move || Box::pin(async move {
                    cleaned
                        .send(())
                        .map_err(|()| protocol("retired Own cleanup was discarded"))?;
                    Ok(())
                }))
                .await,
            Err(PluginError::Retired)
        );
        completed
            .await
            .map_err(crate::experimental::plugin::codec)?;
        peer.dispose(owner).await?;
        Ok::<_, PluginError>(context)
    };
    let (child, peer) = tokio::join!(child, peer);
    child?;
    let context = peer?;
    let count = Rc::new(std::cell::Cell::new(0));
    let count_cleanup = count.clone();
    assert_eq!(
        context
            .runtime()
            .own(move || Box::pin(async move {
                count_cleanup.set(count_cleanup.get() + 1);
                Ok(())
            }))
            .await,
        Err(PluginError::ConnectionLost)
    );
    assert_eq!(count.get(), 1);
    Ok(())
}
