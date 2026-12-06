use super::*;
use crate::experimental::plugin::{InvocationMetadata, LocalMember, Requirement, Spawner};

#[tokio::test]
async fn encoded_activation_failure_retires_the_facet_and_runs_cleanup_once() -> Result<()> {
    let count = Rc::new(std::cell::Cell::new(0));
    let cleaned = count.clone();
    let facet = FacetDefinition::new("fixture.activation-failure", move |setup| {
        let cleaned = cleaned.clone();
        setup.own(move || {
            Box::pin(async move {
                cleaned.set(cleaned.get() + 1);
                Ok(())
            })
        })?;
        setup.on_activate(|_| {
            Box::pin(async { Err(PluginError::Invalid("activation refused".into())) })
        })
    });
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = Owner::Facet { facet: plan.facet };
        let bind = peer
            .request(
                owner,
                Operation::Bind {
                    uses: Vec::new(),
                    spawners: Vec::new(),
                },
            )
            .await?;
        expect_outcome(&mut peer, bind, Outcome::Bound).await?;
        let activate = peer.request(owner, Operation::Activate).await?;
        let Message::Reply {
            request,
            outcome: Outcome::Error { message },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("failed activation was not reported"));
        };
        assert_eq!(request, activate);
        assert!(message.contains("activation refused"));
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    assert_eq!(count.get(), 1);
    Ok(())
}

struct Captured {
    runtime: Runtime,
    requirement: Requirement<Singleton>,
    spawner: Spawner,
}

#[expect(
    clippy::too_many_lines,
    reason = "two real facets exercise owner refusal without manufacturing runtime handles"
)]
fn ownership_definition() -> Result<PluginDefinition> {
    let (host, echo) = singleton_method::<(), Data<bool>>("fixture.ownership-host", "echo")?;
    let mut keyed = ServiceBuilder::keyed("fixture.ownership-keyed")?;
    keyed.method::<(), Data<bool>>("ping")?;
    let keyed = keyed.finish()?;
    let mut local = ServiceBuilder::singleton("fixture.ownership-local")?.local();
    let local_member: LocalMember<u32> = local.local_value("value")?;
    let local = local.finish()?;
    let (service, run) = singleton_method::<(), Data<bool>>("fixture.ownership-driver", "run")?;
    let captured = Rc::new(RefCell::new(None));
    let first_capture = captured.clone();
    let first_host = host.clone();
    let first_keyed = keyed.clone();
    let first = FacetDefinition::new("fixture.ownership-first", move |setup| {
        let requirement = setup.use_service(&first_host)?;
        let spawner = setup.provide_many(&first_keyed)?;
        let captured = first_capture.clone();
        setup.on_activate(move |runtime| {
            *captured.borrow_mut() = Some(Captured {
                runtime,
                requirement: requirement.clone(),
                spawner: spawner.clone(),
            });
            Box::pin(async { Ok(()) })
        })
    });
    let last = FacetDefinition::new("fixture.ownership-last", move |setup| {
        let requirement = setup.use_service(&host)?;
        let local_requirement = setup.use_service(&local)?;
        let spawner = setup.provide_many(&keyed)?;
        let captured = captured.clone();
        let keyed = keyed.clone();
        let echo = echo.clone();
        let local_member = local_member.clone();
        provide_method(setup, &service, &run, move |context, ()| {
            let captured = captured.clone();
            let keyed = keyed.clone();
            let echo = echo.clone();
            let local_member = local_member.clone();
            let requirement = requirement.clone();
            let local_requirement = local_requirement.clone();
            let spawner = spawner.clone();
            Box::pin(async move {
                let (foreign_runtime, foreign_requirement, foreign_spawner) = {
                    let capture = captured.borrow();
                    let first = capture
                        .as_ref()
                        .ok_or_else(|| protocol("first facet not activated"))?;
                    (
                        first.runtime.clone(),
                        first.requirement.clone(),
                        first.spawner.clone(),
                    )
                };
                let runtime = context.runtime();
                assert_eq!(context.metadata(), &InvocationMetadata::default());
                assert!(!context.cancellation().is_cancelled());
                assert!(runtime.service(&foreign_requirement).is_err());
                assert!(
                    runtime
                        .spawn(&foreign_spawner, "key", keyed.implementation())
                        .await
                        .is_err()
                );
                for key in ["", "$reserved", &"k".repeat(257)] {
                    assert!(
                        runtime
                            .spawn(&spawner, key, keyed.implementation())
                            .await
                            .is_err()
                    );
                }
                assert!(
                    runtime
                        .spawn(&spawner, "valid", keyed.implementation())
                        .await
                        .is_err()
                );
                let foreign_view = foreign_runtime.service(&foreign_requirement)?;
                assert!(foreign_view.call(&echo, (), &context).await.is_err());
                let callback =
                    foreign_runtime.callback(|_, ()| Box::pin(async { Ok(Data(true)) }))?;
                assert!(callback.call((), &context).await.is_err());
                assert_eq!(
                    callback
                        .call((), &foreign_runtime.background_invocation())
                        .await?,
                    Data(true)
                );
                let view = runtime.service(&requirement)?;
                let (_, wrong_method) =
                    singleton_method::<(), Data<bool>>("fixture.ownership-host", "echo")?;
                assert!(view.call(&wrong_method, (), &context).await.is_err());
                let mut wrong = ServiceBuilder::singleton("fixture.wrong-state")?;
                let state = wrong.state::<u32>("state")?;
                assert!(view.subscribe(&state).await.is_err());
                let local_view = runtime.service(&local_requirement)?;
                assert!(
                    foreign_runtime
                        .with_value(&local_view, &local_member, |value| *value)
                        .await
                        .is_err()
                );
                let background = runtime.background_invocation();
                assert!(!background.cancellation().is_cancelled());
                Ok(Data(true))
            })
        })
    });
    PluginDefinition::new("fixture.native", "release-1", "bridge-1")?
        .entry(PluginEntry::Session, vec![first, last])
}

#[tokio::test]
async fn encoded_authoring_rejections_emit_no_foreign_effects() -> Result<()> {
    let (child, mut peer) = connected_fixture(ownership_definition()?);
    let peer = async move {
        let plans = peer.prepare().await?;
        for plan in &plans {
            peer.activate(plan).await?;
        }
        let plan = plans.last().ok_or_else(|| protocol("missing driver"))?;
        let owner = Owner::Facet { facet: plan.facet };
        let run = peer.call_empty(owner, method(plan, "run")?).await?;
        expect_value(&mut peer, run, json!(true)).await?;
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
async fn encoded_cleanup_errors_are_bounded_and_all_cleanups_still_run() -> Result<()> {
    let order = Rc::new(RefCell::new(Vec::new()));
    let effects = order.clone();
    let facet = FacetDefinition::new("fixture.cleanup-errors", move |setup| {
        for index in 0..40 {
            let effects = effects.clone();
            setup.own(move || {
                Box::pin(async move {
                    effects.borrow_mut().push(index);
                    Err(PluginError::Invalid("cleanup failed ".repeat(400)))
                })
            })?;
        }
        let effects = effects.clone();
        setup.on_deactivate(move || {
            Box::pin(async move {
                effects.borrow_mut().push(40);
                Err(PluginError::Invalid("deactivation failed".into()))
            })
        })
    });
    let diagnostic = "cleanup failed ".repeat(400);
    let bounded = diagnostic
        .chars()
        .take(MAX_CLEANUP_DIAGNOSTIC)
        .collect::<String>();
    let expected = bounded.clone();
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let retire = peer.request(owner, Operation::Deactivate).await?;
        let Message::Reply {
            request,
            outcome: Outcome::Error { message },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("cleanup failures were not reported"));
        };
        assert_eq!(request, retire);
        assert_eq!(message, expected);
        peer.next += 1;
        let dispose = Request {
            issuer: Issuer::Host,
            id: RequestId(peer.next),
        };
        peer.send(Message::Dispose {
            generation: Generation(1),
            request: dispose,
        })
        .await?;
        let Message::Reply {
            request,
            outcome: Outcome::Error { message },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("disposal lost the recorded cleanup failure"));
        };
        assert_eq!(request, dispose);
        assert_eq!(message, expected);
        peer.send(Message::Close {
            generation: Generation(1),
        })
        .await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert_eq!(
        child,
        Err(PluginError::Remote(
            vec![bounded; MAX_CLEANUP_ERRORS].join("; ")
        ))
    );
    assert_eq!(
        *order.borrow(),
        (0..40).rev().chain([40]).collect::<Vec<_>>()
    );
    Ok(())
}
