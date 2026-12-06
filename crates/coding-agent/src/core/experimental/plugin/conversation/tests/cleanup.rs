use super::*;
use std::cell::Cell;

struct GatedCleanup {
    definition: PluginDefinition,
    started: oneshot::Receiver<()>,
    open: oneshot::Sender<()>,
    finished: oneshot::Receiver<()>,
    count: Rc<Cell<usize>>,
}

fn gated_cleanup() -> Result<GatedCleanup> {
    let (start, started) = oneshot::channel();
    let (open, gate) = oneshot::channel();
    let (finish, finished) = oneshot::channel();
    let count = Rc::new(Cell::new(0));
    let completed = count.clone();
    let channels = RefCell::new(Some((start, gate, finish)));
    let (service, ping) = singleton_method::<(), Data<bool>>("fixture.cleanup-cancel", "ping")?;
    let facet = FacetDefinition::new("fixture.cleanup-cancel.facet", move |setup| {
        let (start, gate, finish) = channels
            .borrow_mut()
            .take()
            .ok_or_else(|| protocol("setup repeated"))?;
        let completed = completed.clone();
        setup.own(move || {
            Box::pin(async move {
                let _ = start.send(());
                gate.await.map_err(crate::experimental::plugin::codec)?;
                completed.set(completed.get() + 1);
                let _ = finish.send(());
                Ok(())
            })
        })?;
        provide_method(setup, &service, &ping, |_, ()| {
            Box::pin(async { Ok(Data(true)) })
        })
    });
    Ok(GatedCleanup {
        definition: definition(facet)?,
        started,
        open,
        finished,
        count,
    })
}

#[tokio::test]
async fn encoded_explicit_cancel_does_not_stop_resource_cleanup() -> Result<()> {
    let fixture = gated_cleanup()?;
    let (child, mut peer) = connected_fixture(fixture.definition);
    let child = Box::pin(child);
    let peer = async move {
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
        let owner = peer.activate(plan).await?;
        let object = plan
            .declarations
            .iter()
            .find_map(|declaration| match declaration {
                Declaration::Own { object } => Some(*object),
                _ => None,
            })
            .ok_or_else(|| protocol("missing Own"))?;
        let dispose = peer
            .request(owner, Operation::DisposeResource { object })
            .await?;
        fixture
            .started
            .await
            .map_err(crate::experimental::plugin::codec)?;
        peer.send(Message::Cancel {
            generation: Generation(1),
            request: dispose,
            owner,
            cancellation: CancellationId(dispose.id.0),
        })
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::CancelAck {
                generation: Generation(1),
                request: dispose,
                settled: false,
            }
        );
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: dispose,
                outcome: Outcome::Cancelled,
            }
        );
        let ping = peer
            .request(
                owner,
                Operation::Call {
                    target: Target::Object {
                        object: method(plan, "ping")?,
                    },
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        assert!(matches!(peer.read().await?, Message::Reply {
            request, outcome: Outcome::Value { .. }, ..
        } if request == ping));
        assert_eq!(fixture.count.get(), 0);
        fixture
            .open
            .send(())
            .map_err(|()| protocol("cleanup was dropped"))?;
        fixture
            .finished
            .await
            .map_err(crate::experimental::plugin::codec)?;
        let repeated = peer
            .request(owner, Operation::DisposeResource { object })
            .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: repeated,
                outcome: Outcome::ResourceDisposed,
            }
        );
        assert_eq!(fixture.count.get(), 1);
        peer.dispose(owner).await
    };
    tokio::time::timeout(Duration::from_secs(60), async move {
        let (child, peer) = tokio::join!(child, peer);
        peer?;
        child
    })
    .await
    .map_err(|_| protocol("cleanup cancellation fixture exceeded its failure bound"))?
}
