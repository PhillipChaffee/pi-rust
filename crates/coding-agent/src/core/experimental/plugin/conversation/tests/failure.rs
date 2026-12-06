use super::*;
use std::{
    pin::Pin,
    task::{Context, Poll},
};

#[tokio::test]
async fn encoded_ingress_rejects_oversized_headers_and_truncated_frames() -> Result<()> {
    let cap = pi_protocol::DEFAULT_MAX_FRAME_LENGTH;
    let oversized_length = u32::try_from(cap + 1).map_err(super::super::super::codec)?;
    for (bytes, expected) in [
        (
            oversized_length.to_be_bytes().to_vec(),
            format!("Frame length {} exceeds configured limit of {cap}", cap + 1),
        ),
        (vec![0, 0], "Truncated frame at end of stream".into()),
        (
            vec![0, 0, 0, 2, 0xa0],
            "Truncated frame at end of stream".into(),
        ),
    ] {
        let (child, mut peer) =
            connected_fixture(definition(FacetDefinition::new("fixture.ingress", |_| {
                Ok(())
            }))?);
        let peer = async move {
            assert!(matches!(peer.read().await?, Message::Hello { .. }));
            peer.io
                .write_all(&bytes)
                .await
                .map_err(super::super::super::codec)?;
            peer.io
                .shutdown()
                .await
                .map_err(super::super::super::codec)?;
            peer.expect_eof().await
        };
        let (child, peer) = tokio::join!(child, peer);
        peer?;
        assert_eq!(child, Err(PluginError::Codec(expected)));
    }
    Ok(())
}

fn stalled_cleanup_definition(effects: Rc<RefCell<Vec<&'static str>>>) -> Result<PluginDefinition> {
    definition(FacetDefinition::new(
        "fixture.cleanup-deadline",
        move |setup| {
            let tail = effects.clone();
            let effects = effects.clone();
            setup.own(move || {
                Box::pin(async move {
                    tail.borrow_mut().push("tail");
                    Ok(())
                })
            })?;
            setup.own(move || {
                Box::pin(async move {
                    effects.borrow_mut().push("stalled");
                    std::future::pending::<()>().await;
                    Ok(())
                })
            })
        },
    ))
}

#[tokio::test(start_paused = true)]
async fn encoded_cleanup_deadline_reports_failure_and_attempts_tail_once() -> Result<()> {
    for deactivate in [false, true] {
        let order = Rc::new(RefCell::new(Vec::new()));
        let (child, mut peer) = connected_fixture(stalled_cleanup_definition(order.clone())?);
        let peer = async move {
            let plan = peer.prepare_one().await?;
            let owner = peer.activate(&plan).await?;
            let request = if deactivate {
                peer.request(owner, Operation::Deactivate).await?
            } else {
                peer.next += 1;
                let request = Request {
                    issuer: Issuer::Host,
                    id: RequestId(peer.next),
                };
                peer.send(Message::Dispose {
                    generation: Generation(1),
                    request,
                })
                .await?;
                request
            };
            let Message::Reply {
                request: actual,
                outcome: Outcome::Error { message },
                ..
            } = peer.read().await?
            else {
                return Err(protocol("cleanup deadline did not report failure"));
            };
            assert_eq!(actual, request);
            assert!(message.starts_with("plugin cleanup grace expired"));
            if deactivate {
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
                    outcome: Outcome::Error { .. },
                    ..
                } = peer.read().await?
                else {
                    return Err(protocol("disposal lost cleanup deadline failure"));
                };
                assert_eq!(request, dispose);
            }
            peer.send(Message::Close {
                generation: Generation(1),
            })
            .await
        };
        let (child, peer) = tokio::join!(child, peer);
        peer?;
        assert!(
            matches!(child, Err(PluginError::Remote(message)) if message.starts_with("plugin cleanup grace expired"))
        );
        assert_eq!(*order.borrow(), vec!["stalled", "tail"]);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn eof_attempts_unstarted_cleanup_after_a_stalled_cleanup_without_replay() -> Result<()> {
    let order = Rc::new(RefCell::new(Vec::new()));
    let (child, mut peer) = connected_fixture(stalled_cleanup_definition(order.clone())?);
    let peer = async move {
        peer.prepare().await?;
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert_eq!(child, Err(PluginError::ConnectionLost));
    assert_eq!(*order.borrow(), vec!["stalled", "tail"]);
    Ok(())
}

struct GatedWriter<W> {
    output: W,
    armed: Rc<std::cell::Cell<bool>>,
    reached: Option<oneshot::Sender<()>>,
}
impl<W: AsyncWrite + Unpin> AsyncWrite for GatedWriter<W> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        if self.armed.get() {
            if let Some(reached) = self.reached.take() {
                let _ = reached.send(());
            }
            Poll::Pending
        } else {
            Pin::new(&mut self.output).poll_write(context, bytes)
        }
    }
    fn poll_flush(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.output).poll_flush(context)
    }
    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.output).poll_shutdown(context)
    }
}

#[tokio::test(start_paused = true)]
async fn encoded_reply_stalled_in_writer_fails_generation_and_cleans_once() -> Result<()> {
    let count = Rc::new(std::cell::Cell::new(0));
    let cleaned = count.clone();
    let (service, run) = singleton_method::<(), Data<bool>>("fixture.stalled-writer", "run")?;
    let facet = FacetDefinition::new("fixture.stalled-writer.facet", move |setup| {
        let cleaned = cleaned.clone();
        setup.own(move || {
            Box::pin(async move {
                cleaned.set(cleaned.get() + 1);
                Ok(())
            })
        })?;
        let mut implementation = service.implementation();
        implementation.method(&run, |_, ()| Box::pin(async { Ok(Data(true)) }))?;
        setup.provide(&service, implementation)
    });
    let armed = Rc::new(std::cell::Cell::new(false));
    let (reached_send, reached) = oneshot::channel();
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    let writer = GatedWriter {
        output,
        armed: armed.clone(),
        reached: Some(reached_send),
    };
    let child = serve_over(definition(facet)?, input, writer);
    let peer = async move {
        let mut peer = Peer {
            io: host_io,
            next: 0,
        };
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("missing plan"))?;
        let owner = peer.activate(plan).await?;
        armed.set(true);
        peer.request(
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
        reached
            .await
            .map_err(|_| protocol("writer was never reached"))?;
        tokio::time::advance(CLEANUP_GRACE).await;
        let mut byte = [0];
        assert_eq!(
            peer.io
                .read(&mut byte)
                .await
                .map_err(super::super::super::codec)?,
            0
        );
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert_eq!(child, Err(PluginError::ConnectionLost));
    assert_eq!(count.get(), 1);
    Ok(())
}

#[tokio::test]
async fn encoded_empty_entry_disposes_without_inventing_a_facet_grant() -> Result<()> {
    let definition = PluginDefinition::new("fixture.native", "release-1", "bridge-1")?
        .entry(PluginEntry::Session, Vec::new())?;
    let (child, mut peer) = connected_fixture(definition);
    let peer = async move {
        assert!(peer.prepare().await?.is_empty());
        peer.next += 1;
        let request = Request {
            issuer: Issuer::Host,
            id: RequestId(peer.next),
        };
        peer.send(Message::Dispose {
            generation: Generation(1),
            request,
        })
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request,
                outcome: Outcome::Disposed
            }
        );
        peer.send(Message::Close {
            generation: Generation(1),
        })
        .await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
async fn eof_after_host_acceptance_before_publication_ack_never_replays_effects() -> Result<()> {
    let calls = Rc::new(std::cell::Cell::new(0));
    let executions = calls.clone();
    let (service, run) = singleton_method::<(), Data<bool>>("fixture.uncertain", "run")?;
    let facet = FacetDefinition::new("fixture.uncertain.facet", move |setup| {
        let source = setup.local_state(json!({"effect":0}))?;
        let executions = executions.clone();
        provide_method(setup, &service, &run, move |context, ()| {
            executions.set(executions.get() + 1);
            let source = source.clone();
            Box::pin(async move {
                source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("effect".into())], 1)
                    })
                    .await?;
                Ok(Data(true))
            })
        })
    });
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        peer.request(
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
        let Message::Request {
            operation: Operation::Publish { sequence, ops, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("no publication"));
        };
        let initial = super::super::super::state::to_chord(json!({"effect":0}))?;
        let accepted = pi_chord::delta::apply(Some(initial), decode_ops(ops)?)
            .map_err(super::super::super::codec)?;
        assert_eq!(sequence, 1);
        assert_eq!(from_chord(&accepted)?, json!({"effect":1}));
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert_eq!(child, Err(PluginError::ConnectionLost));
    assert_eq!(calls.get(), 1);
    Ok(())
}
