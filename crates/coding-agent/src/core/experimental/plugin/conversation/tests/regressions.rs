use super::*;
use crate::experimental::plugin::State;
use std::{cell::Cell, future::Future, time::Duration};

mod churn;
mod replica;

fn bounded(future: impl Future<Output = Result<()>> + 'static) -> LocalFuture<Result<()>> {
    let future = Box::pin(future);
    Box::pin(async move {
        tokio::time::timeout(Duration::from_secs(60), future)
            .await
            .map_err(|_| protocol("regression fixture exceeded its failure bound"))?
    })
}

async fn call(peer: &mut Peer, owner: Owner, object: ObjectId) -> Result<Request> {
    peer.request(
        owner,
        Operation::Call {
            target: Target::Object { object },
            args: Payload::Tuple(Vec::new()),
            offers: Vec::new(),
        },
    )
    .await
}

async fn value(peer: &mut Peer, request: Request, expected: Value) -> Result<()> {
    assert_eq!(
        peer.read().await?,
        Message::Reply {
            generation: Generation(1),
            request,
            outcome: Outcome::Value {
                payload: Payload::Data(expected),
                offers: Vec::new(),
            },
        }
    );
    Ok(())
}

#[tokio::test]
async fn encoded_generic_publication_error_fences_uncertain_source() -> Result<()> {
    publication_failure(Outcome::Error {
        message: "not applied".into(),
    })
    .await
}

#[tokio::test]
async fn encoded_cancelled_publication_fences_uncertain_source() -> Result<()> {
    publication_failure(Outcome::Cancelled).await
}

async fn publication_failure(outcome: Outcome) -> Result<()> {
    let mut service = ServiceBuilder::singleton("fixture.uncertain-publication")?;
    let write = service.method::<(), Data<bool>>("write")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.uncertain-publication.facet", move |setup| {
        let source = setup.local_state(json!({"a":0,"b":0}))?;
        let mut implementation = service.implementation();
        implementation.method(&write, move |context, ()| {
            let source = source.clone();
            Box::pin(async move {
                let first = source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("a".into())], 1)
                    })
                    .await;
                assert!(first.is_err());
                let second = source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("b".into())], 1)
                    })
                    .await;
                assert_eq!(second, Err(PluginError::Retired));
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
            let write = call(&mut peer, owner, method(plan, "write")?).await?;
            let Message::Request {
                request,
                operation: Operation::Publish { sequence, ops, .. },
                ..
            } = peer.read().await?
            else {
                return Err(protocol("missing first publication"));
            };
            assert_eq!(sequence, 1);
            assert_eq!(
                ops,
                vec![Delta::Set {
                    path: vec![Segment::Field("a".into())],
                    value: json!(1),
                }]
            );
            peer.reply(request, outcome).await?;
            // The peer has not applied a=1. A b-only revision cannot recover it.
            value(&mut peer, write, json!(true)).await?;
            peer.dispose(owner).await
        };
        let (child, peer) = tokio::join!(serve_over(definition(facet)?, input, output), peer);
        peer?;
        child
    })
    .await
}

#[tokio::test]
async fn encoded_caught_partial_provide_never_grants_undeclared_method() -> Result<()> {
    let executions = Rc::new(Cell::new(0));
    let count = executions.clone();
    let mut service = ServiceBuilder::singleton("fixture.partial-provide")?;
    let method_a = service.method::<(), Data<bool>>("a")?;
    let state_z = service.state::<Value>("z")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.partial-provide.facet", move |setup| {
        let mut implementation = service.implementation();
        let count = count.clone();
        implementation.method(&method_a, move |_, ()| {
            count.set(count.get() + 1);
            Box::pin(async { Ok(Data(true)) })
        })?;
        implementation.state(&state_z, Producer::new(json!({}))?.read_only())?;
        assert!(setup.provide(&service, implementation).is_err());
        Ok(())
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
            assert!(plan.declarations.is_empty());
            let owner = peer.activate(plan).await?;
            // Fresh recording allocates facet 1, then the alphabetically first method 2.
            call(&mut peer, owner, ObjectId(2)).await?;
            // Undeclared objects terminate the connection without a method reply.
            let mut byte = [0];
            assert_eq!(
                peer.io
                    .read(&mut byte)
                    .await
                    .map_err(crate::experimental::plugin::codec)?,
                0,
                "undeclared partial implementation emitted a reply"
            );
            Ok::<_, PluginError>(())
        };
        let (child, peer) = tokio::join!(serve_over(definition(facet)?, input, output), peer);
        peer?;
        assert_eq!(executions.get(), 0);
        assert_eq!(child, Err(protocol("undeclared method object")));
        Ok(())
    })
    .await
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "cleanup and retirement overlap is ordered by a surviving facet's encoded barrier"
)]
async fn encoded_retirement_joins_in_progress_resource_cleanup() -> Result<()> {
    let (started_send, started) = oneshot::channel();
    let (gate, opened) = oneshot::channel();
    let finished = Rc::new(Cell::new(0));
    let completed = finished.clone();
    let channels = Rc::new(RefCell::new(Some((started_send, opened))));
    let facet = FacetDefinition::new("fixture.cleanup-overlap", move |setup| {
        let (started, opened) = channels
            .borrow_mut()
            .take()
            .ok_or_else(|| protocol("setup repeated"))?;
        let completed = completed.clone();
        setup.own(move || {
            Box::pin(async move {
                let _ = started.send(());
                opened.await.map_err(crate::experimental::plugin::codec)?;
                completed.set(completed.get() + 1);
                Ok(())
            })
        })
    });
    let mut service = ServiceBuilder::singleton("fixture.cleanup-survivor")?;
    let ping = service.method::<(), Data<bool>>("ping")?;
    let service = service.finish()?;
    let survivor = FacetDefinition::new("fixture.cleanup-survivor.facet", move |setup| {
        let mut implementation = service.implementation();
        implementation.method(&ping, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
        setup.provide(&service, implementation)
    });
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
            let object = plan
                .declarations
                .iter()
                .find_map(|declaration| match declaration {
                    Declaration::Own { object } => Some(*object),
                    _ => None,
                })
                .ok_or_else(|| protocol("missing Own"))?;
            let owner = peer.activate(plan).await?;
            let surviving = plans.get(1).ok_or_else(|| protocol("missing survivor"))?;
            let surviving_owner = peer.activate(surviving).await?;
            let dispose = peer
                .request(owner, Operation::DisposeResource { object })
                .await?;
            started.await.map_err(crate::experimental::plugin::codec)?;
            let retire = peer.request(owner, Operation::Retire).await?;
            let barrier = call(&mut peer, surviving_owner, method(surviving, "ping")?).await?;
            let mut dispose_seen = false;
            loop {
                let Message::Reply {
                    request, outcome, ..
                } = peer.read().await?
                else {
                    return Err(protocol("unexpected cleanup barrier frame"));
                };
                assert_ne!(
                    request, retire,
                    "retirement completed while cleanup gate was closed"
                );
                if request == barrier {
                    assert!(matches!(outcome, Outcome::Value { .. }));
                    break;
                }
                assert_eq!(request, dispose);
                assert!(matches!(
                    outcome,
                    Outcome::ResourceDisposed | Outcome::Cancelled
                ));
                dispose_seen = true;
            }
            // A reply from the surviving facet proves retirement admission has run.
            let _ = gate.send(());
            let mut retired = false;
            for _ in 0..if dispose_seen { 1 } else { 2 } {
                let Message::Reply {
                    request, outcome, ..
                } = peer.read().await?
                else {
                    return Err(protocol("unexpected cleanup overlap frame"));
                };
                if request == retire {
                    assert_eq!(outcome, Outcome::Retired);
                    assert_eq!(
                        finished.get(),
                        1,
                        "retirement acknowledged unfinished cleanup"
                    );
                    retired = true;
                } else {
                    assert_eq!(request, dispose);
                    assert!(matches!(
                        outcome,
                        Outcome::ResourceDisposed | Outcome::Cancelled
                    ));
                }
            }
            assert!(retired);
            assert_eq!(finished.get(), 1);
            peer.dispose(surviving_owner).await
        };
        let (child, peer) = tokio::join!(serve_over(definition, input, output), peer);
        peer?;
        child
    })
    .await
}

#[tokio::test]
async fn encoded_sequential_calls_do_not_exhaust_live_request_capacity() -> Result<()> {
    let mut service = ServiceBuilder::singleton("fixture.request-churn")?;
    let ping = service.method::<(), Data<bool>>("ping")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.request-churn.facet", move |setup| {
        let mut implementation = service.implementation();
        implementation.method(&ping, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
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
            let object = method(plan, "ping")?;
            for _ in 0..=wire::LIMIT {
                let request = call(&mut peer, owner, object).await?;
                value(&mut peer, request, json!(true)).await?;
            }
            peer.dispose(owner).await
        };
        let (child, peer) = tokio::join!(serve_over(definition(facet)?, input, output), peer);
        peer?;
        child
    })
    .await
}

#[tokio::test]
async fn encoded_error_release_allows_exact_lease_cleanup_retry() -> Result<()> {
    release_failure(Outcome::Error {
        message: "not released".into(),
    })
    .await
}

#[tokio::test]
async fn encoded_cancelled_release_allows_exact_lease_cleanup_retry() -> Result<()> {
    release_failure(Outcome::Cancelled).await
}

async fn release_failure(outcome: Outcome) -> Result<()> {
    let mut service = ServiceBuilder::singleton("fixture.release-retry")?;
    let release = service.method::<(Callback<(), Data<bool>>,), Data<bool>>("release")?;
    let service = service.finish()?;
    let facet = FacetDefinition::new("fixture.release-retry.facet", move |setup| {
        let mut implementation = service.implementation();
        implementation.method(&release, |_, (callback,)| {
            Box::pin(async move {
                let retained = callback.clone();
                assert!(callback.release().await.is_err());
                retained.release().await?;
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
            let capability = Capability {
                issuer: Issuer::Host,
                callback: CallbackId(500),
                lease: LeaseId(600),
            };
            let original = peer
                .request(
                    owner,
                    Operation::Call {
                        target: Target::Object {
                            object: method(plan, "release")?,
                        },
                        args: Payload::Tuple(vec![Payload::Callback(capability.clone())]),
                        offers: vec![Offer {
                            capability: capability.clone(),
                            owner,
                            args: Layout::Tuple(Vec::new()),
                            result: Layout::Data,
                        }],
                    },
                )
                .await?;
            for reply in [outcome, Outcome::Released] {
                let Message::Request {
                    request,
                    operation: Operation::Release { capability: actual },
                    ..
                } = peer.read().await?
                else {
                    return Err(protocol(
                        "failed release suppressed exact lease cleanup retry",
                    ));
                };
                assert_eq!(actual, capability);
                peer.reply(request, reply).await?;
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

#[tokio::test]
async fn encoded_retirement_releases_source_payload_without_breaking_retained_state() -> Result<()>
{
    let weak = Rc::new(RefCell::new(None));
    let retained: Rc<RefCell<Option<State<Value>>>> = Rc::default();
    let weak_source = weak.clone();
    let state = retained.clone();
    let retired = FacetDefinition::new("fixture.retired-source", move |setup| {
        let producer = setup.local_state(json!({"payload":"retired application value"}))?;
        *weak_source.borrow_mut() = Some(Rc::downgrade(&producer.source.0));
        *state.borrow_mut() = Some(producer.read_only());
        Ok(())
    });
    let survivor = FacetDefinition::new("fixture.survivor", |_| Ok(()));
    let definition = PluginDefinition::new("fixture.native", "release-1", "bridge-1")?
        .entry(PluginEntry::Session, vec![retired, survivor])?;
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
            let other = plans.get(1).ok_or_else(|| protocol("missing survivor"))?;
            let owner = peer.activate(plan).await?;
            let survivor = peer.activate(other).await?;
            let retire = peer.request(owner, Operation::Retire).await?;
            assert_eq!(
                peer.read().await?,
                Message::Reply {
                    generation: Generation(1),
                    request: retire,
                    outcome: Outcome::Retired,
                }
            );
            assert_eq!(
                retained
                    .borrow()
                    .as_ref()
                    .ok_or_else(|| protocol("missing State"))?
                    .read()?,
                json!({"payload":"retired application value"}),
            );
            retained.borrow_mut().take();
            assert_eq!(
                weak.borrow()
                    .as_ref()
                    .ok_or_else(|| protocol("missing weak source"))?
                    .strong_count(),
                0,
                "conversation retains retired payload without public handles",
            );
            peer.dispose(survivor).await
        };
        let (child, peer) = tokio::join!(serve_over(definition, input, output), peer);
        peer?;
        child
    })
    .await
}
