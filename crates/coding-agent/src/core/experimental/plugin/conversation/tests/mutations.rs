use super::*;

fn mutation_definition() -> Result<PluginDefinition> {
    let (service, run) = singleton_method::<(), Data<Value>>("fixture.mutations", "run")?;
    let facet = FacetDefinition::new("fixture.mutations.facet", move |setup| {
        let producer = setup.local_state(json!({"items": [1, 2, 3], "remove": "old"}))?;
        provide_method(setup, &service, &run, move |context, ()| {
            let producer = producer.clone();
            Box::pin(async move {
                producer.flush(&context).await?;
                let invalid = producer
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("temporary".into())], true)?;
                        edit.set_length(&[PathSegment::Field("remove".into())], 10)
                    })
                    .await;
                assert_eq!(
                    invalid,
                    Err(PluginError::Codec("length runs on an array".into()))
                );
                assert_eq!(
                    producer.read_only().read()?,
                    json!({"items": [1, 2, 3], "remove": "old"})
                );
                producer
                    .edit_and_publish(&context, |edit| {
                        let path = [PathSegment::Field("items".into())];
                        edit.set(&[path[0].clone(), PathSegment::Index(0)], 10)?;
                        edit.splice(&path, 1, 1, vec![20, 21])?;
                        edit.set_length(&path, 3)?;
                        edit.set_length(&path, 5)?;
                        edit.delete(&[PathSegment::Field("remove".into())])
                    })
                    .await?;
                let first = producer.clone();
                let second = producer.clone();
                let (one, two) = tokio::join!(
                    first.edit_and_publish(&context, |edit| edit
                        .set(&[PathSegment::Field("first".into())], true)),
                    second.edit_and_publish(&context, |edit| edit
                        .set(&[PathSegment::Field("second".into())], false))
                );
                one?;
                two?;
                producer.flush(&context).await?;
                Ok(Data(producer.read_only().read()?))
            })
        })
    });
    definition(facet)
}

#[tokio::test]
async fn encoded_compound_edits_rollback_failures_and_serialize_publications() -> Result<()> {
    let (child, mut peer) = connected_fixture(mutation_definition()?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let run = peer.call_empty(owner, method(&plan, "run")?).await?;
        let mut replica = pi_chord::delta::Tracker::new(super::super::super::state::to_chord(
            json!({"items": [1, 2, 3], "remove": "old"}),
        )?);
        for sequence in 1..=3 {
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
                    "missing serialized publication or empty flush emitted a frame",
                ));
            };
            assert_eq!(actual, sequence);
            let ops = decode_ops(ops)?;
            let next = pi_chord::delta::apply_immutable(Some(replica.value().clone()), &ops)
                .map_err(super::super::super::codec)?;
            replica = pi_chord::delta::Tracker::new(next);
            peer.reply(
                request,
                Outcome::Publication {
                    accepted_sequence: sequence,
                    delivery: DeliveryOutcome::Delivered,
                },
            )
            .await?;
        }
        let expected = json!({"items": [10, 20, 21, null, null], "first": true, "second": false});
        assert_eq!(from_chord(replica.value())?, expected);
        expect_value(&mut peer, run, expected).await?;
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

fn rejected_resources_definition(cleanups: Rc<std::cell::Cell<u32>>) -> Result<PluginDefinition> {
    let mut keyed = ServiceBuilder::keyed("fixture.rejected-keyed")?;
    let ping = keyed.method::<(), Data<bool>>("ping")?;
    let keyed = keyed.finish()?;
    let (service, run) = singleton_method::<(), Data<bool>>("fixture.rejected-resources", "run")?;
    let facet = FacetDefinition::new("fixture.rejected-resources.facet", move |setup| {
        let spawner = setup.provide_many(&keyed)?;
        let keyed = keyed.clone();
        let ping = ping.clone();
        let cleanups = cleanups.clone();
        provide_method(setup, &service, &run, move |context, ()| {
            let spawner = spawner.clone();
            let keyed = keyed.clone();
            let ping = ping.clone();
            let cleanups = cleanups.clone();
            Box::pin(async move {
                assert_eq!(
                    context.runtime().state(0_u32).await.err(),
                    Some(PluginError::Remote("refused state".into()))
                );
                let count = cleanups.clone();
                assert_eq!(
                    context
                        .runtime()
                        .own(move || Box::pin(async move {
                            count.set(count.get() + 1);
                            Ok(())
                        }))
                        .await,
                    Err(PluginError::Remote("refused own".into()))
                );
                let mut implementation = keyed.implementation();
                implementation.method(&ping, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
                assert_eq!(
                    context
                        .runtime()
                        .spawn(&spawner, "key", implementation)
                        .await
                        .err(),
                    Some(PluginError::Remote("refused spawn".into()))
                );
                let mut retry = keyed.implementation();
                retry.method(&ping, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
                let lease = context.runtime().spawn(&spawner, "key", retry).await?;
                assert_eq!(format!("{lease:?}"), "InstanceLease { .. }");
                lease.close().await?;
                Ok(Data(true))
            })
        })
    });
    definition(facet)
}

#[tokio::test]
async fn encoded_rejected_resources_run_cleanup_and_leave_key_reusable() -> Result<()> {
    let cleanups = Rc::new(std::cell::Cell::new(0));
    let (child, mut peer) = connected_fixture(rejected_resources_definition(cleanups.clone())?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let run = peer.call_empty(owner, method(&plan, "run")?).await?;
        for expected in ["state", "own", "spawn"] {
            let Message::Request {
                request, operation, ..
            } = peer.read().await?
            else {
                return Err(protocol("missing rejected resource"));
            };
            assert!(matches!(
                (expected, operation),
                ("state", Operation::CreateState { .. })
                    | ("own", Operation::Own { .. })
                    | ("spawn", Operation::Spawn { .. })
            ));
            peer.reply(
                request,
                Outcome::Error {
                    message: format!("refused {expected}"),
                },
            )
            .await?;
        }
        let Message::Request {
            request,
            operation: Operation::Spawn { key, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("rejected key remained reserved"));
        };
        assert_eq!(key, "key");
        peer.reply(
            request,
            Outcome::Spawned {
                instance: InstanceId(100),
                lease: LeaseId(200),
            },
        )
        .await?;
        let Message::Request {
            request,
            operation:
                Operation::CloseInstance {
                    instance: InstanceId(100),
                    lease: LeaseId(200),
                },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("missing exact successful close"));
        };
        peer.reply(request, Outcome::InstanceClosed).await?;
        expect_value(&mut peer, run, json!(true)).await?;
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    assert_eq!(cleanups.get(), 1);
    Ok(())
}
