use serde_json::{Value, json};
use std::{cell::RefCell, rc::Rc};
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream};

use super::super::wire::{Delta, Entry, FacetId, Plan, Segment};
use super::*;
use crate::experimental::plugin::{
    Arguments, Callback, Data, FacetDefinition, Method, NativePayload, PathSegment, PluginEntry,
    Presence, Producer, Service, ServiceBuilder, Setup, Singleton,
};

mod abandoned;
mod authoring;
mod cleanup;
mod failure;
mod lifecycle;
mod lifetime;
mod mutations;
mod ownership;
mod payloads;
mod protocol_boundaries;
mod regressions;
mod rejection;
mod resources;
mod state_boundaries;
mod subscriptions;

struct Peer {
    io: DuplexStream,
    next: u64,
}
impl Peer {
    async fn send(&mut self, message: Message) -> Result<()> {
        let encoded = wire::encode(&message)?;
        for chunk in encoded.chunks(3) {
            self.io
                .write_all(chunk)
                .await
                .map_err(super::super::codec)?;
        }
        Ok(())
    }
    async fn read(&mut self) -> Result<Message> {
        let length = self.io.read_u32().await.map_err(super::super::codec)?;
        let mut bytes = vec![0; length as usize];
        self.io
            .read_exact(&mut bytes)
            .await
            .map_err(super::super::codec)?;
        wire::decode(&bytes)
    }
    async fn request(&mut self, owner: Owner, operation: Operation) -> Result<Request> {
        self.request_with_parent(owner, operation, None).await
    }
    async fn call_empty(&mut self, owner: Owner, object: ObjectId) -> Result<Request> {
        self.request(
            owner,
            Operation::Call {
                target: Target::Object { object },
                args: Payload::Tuple(Vec::new()),
                offers: Vec::new(),
            },
        )
        .await
    }
    async fn request_with_parent(
        &mut self,
        owner: Owner,
        operation: Operation,
        parent: Option<Request>,
    ) -> Result<Request> {
        self.next += 1;
        let request = Request {
            issuer: Issuer::Host,
            id: RequestId(self.next),
        };
        self.send(Message::Request {
            generation: Generation(1),
            request,
            owner,
            cancellation: CancellationId(self.next),
            parent,
            operation,
        })
        .await?;
        Ok(request)
    }
    async fn reply(&mut self, request: Request, outcome: Outcome) -> Result<()> {
        self.send(Message::Reply {
            generation: Generation(1),
            request,
            outcome,
        })
        .await
    }
    async fn prepare(&mut self) -> Result<Vec<Plan>> {
        let Message::Hello {
            compatibility,
            entries,
            version,
        } = self.read().await?
        else {
            return Err(protocol("expected hello"));
        };
        assert_eq!(version, 1);
        assert_eq!(entries, vec![Entry::Session]);
        self.send(Message::Select {
            version,
            compatibility,
            generation: Generation(1),
            entry: Entry::Session,
        })
        .await?;
        let Message::Prepared { plans, .. } = self.read().await? else {
            return Err(protocol("expected prepared"));
        };
        self.send(Message::PreparationAccepted {
            generation: Generation(1),
        })
        .await?;
        Ok(plans)
    }
    async fn activate(&mut self, plan: &Plan) -> Result<Owner> {
        let owner = Owner::Facet { facet: plan.facet };
        let uses = plan
            .declarations
            .iter()
            .filter_map(|declaration| match declaration {
                Declaration::Use { slot, .. } => Some(*slot),
                _ => None,
            })
            .collect();
        let spawners = plan
            .declarations
            .iter()
            .filter_map(|declaration| match declaration {
                Declaration::ProvideMany { slot, .. } => Some(*slot),
                _ => None,
            })
            .collect();
        let bind = self
            .request(owner, Operation::Bind { uses, spawners })
            .await?;
        expect_outcome(self, bind, Outcome::Bound).await?;
        let activate = self.request(owner, Operation::Activate).await?;
        expect_outcome(self, activate, Outcome::Activated).await?;
        Ok(owner)
    }
    async fn prepare_one(&mut self) -> Result<Plan> {
        let plans = self.prepare().await?;
        assert_eq!(plans.len(), 1);
        plans
            .into_iter()
            .next()
            .ok_or_else(|| protocol("missing plan"))
    }
    async fn expect_eof(&mut self) -> Result<()> {
        let mut byte = [0];
        assert_eq!(
            self.io.read(&mut byte).await.map_err(super::super::codec)?,
            0
        );
        Ok(())
    }
    async fn dispose(&mut self, _owner: Owner) -> Result<()> {
        self.next += 1;
        let request = Request {
            issuer: Issuer::Host,
            id: RequestId(self.next),
        };
        self.send(Message::Dispose {
            generation: Generation(1),
            request,
        })
        .await?;
        expect_outcome(self, request, Outcome::Disposed).await?;
        self.send(Message::Close {
            generation: Generation(1),
        })
        .await
    }
}

fn method(plan: &Plan, member_name: &str) -> Result<ObjectId> {
    plan.declarations
        .iter()
        .find_map(|declaration| match declaration {
            Declaration::Provide { members, .. } => {
                members.iter().find_map(|binding| match binding {
                    Binding::Method { member, object } if member == member_name => Some(*object),
                    _ => None,
                })
            }
            _ => None,
        })
        .ok_or_else(|| protocol("missing fixture method"))
}

fn definition(facet: FacetDefinition) -> Result<PluginDefinition> {
    PluginDefinition::new("fixture.native", "release-1", "bridge-1")?
        .entry(PluginEntry::Session, vec![facet])
}

fn connected_fixture(definition: PluginDefinition) -> (impl Future<Output = Result<()>>, Peer) {
    let (child_io, host_io) = tokio::io::duplex(8192);
    let (input, output) = tokio::io::split(child_io);
    (
        serve_over(definition, input, output),
        Peer {
            io: host_io,
            next: 0,
        },
    )
}

fn singleton_method<A: Arguments, R: NativePayload>(
    identity: &str,
    member: &str,
) -> Result<(Service<Singleton>, Method<A, R>)> {
    let mut service = ServiceBuilder::singleton(identity)?;
    let method = service.method::<A, R>(member)?;
    Ok((service.finish()?, method))
}

fn provide_method<A: Arguments, R: NativePayload>(
    setup: &mut Setup<'_>,
    service: &Service<Singleton>,
    method: &Method<A, R>,
    body: impl Fn(Invocation, A) -> LocalFuture<Result<R>> + 'static,
) -> Result<()> {
    let mut implementation = service.implementation();
    implementation.method(method, body)?;
    setup.provide(service, implementation)
}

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

async fn expect_value(peer: &mut Peer, request: Request, expected: Value) -> Result<()> {
    expect_outcome(
        peer,
        request,
        Outcome::Value {
            payload: Payload::Data(expected),
            offers: Vec::new(),
        },
    )
    .await
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the encoded causal trace remains readable in wire order"
)]
async fn encoded_nested_reentry_and_original_publication_barrier() -> Result<()> {
    let mut host = ServiceBuilder::singleton("fixture.host")?;
    let nested = host.method::<(Data<String>,), Data<String>>("nested")?;
    let outer = host.method::<(Callback<(Data<String>,), Data<String>>,), Data<bool>>("outer")?;
    let host = host.finish()?;
    let (child, run) = singleton_method::<(), Presence<Data<Value>>>("fixture.child", "run")?;
    let facet = FacetDefinition::new("fixture.child.facet", move |setup| {
        let source = setup.local_state(json!({"count": 0}))?;
        let requirement = setup.use_service(&host)?;
        let outer = outer.clone();
        let nested = nested.clone();
        provide_method(setup, &child, &run, move |context, ()| {
            let source = source.clone();
            let requirement = requirement.clone();
            let outer = outer.clone();
            let nested = nested.clone();
            Box::pin(async move {
                let service = context.runtime().service(&requirement)?;
                let inner_service = service.clone();
                let callback = context.runtime().callback(move |context, (Data(text),)| {
                    let service = inner_service.clone();
                    let method = nested.clone();
                    Box::pin(async move { service.call(&method, (Data(text),), &context).await })
                })?;
                let Data(accepted) = service.call(&outer, (callback,), &context).await?;
                assert!(accepted);
                source
                    .edit_and_publish(&context, |edit| {
                        edit.set(&[PathSegment::Field("count".into())], 1)
                    })
                    .await?;
                Ok(Presence::Present(Data(Value::Null)))
            })
        })
    });
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        let owner = peer.activate(plan).await?;
        let original = peer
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
        let Message::Request {
            request: outer,
            operation: Operation::Call { offers, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("expected host call"));
        };
        let capability = offers
            .first()
            .ok_or_else(|| protocol("no callback offer"))?
            .capability
            .clone();
        let callback = peer
            .request(
                owner,
                Operation::Invoke {
                    capability: capability.clone(),
                    args: Payload::Tuple(vec![Payload::Data(json!("hello"))]),
                    offers: Vec::new(),
                },
            )
            .await?;
        let Message::Request {
            request: nested,
            operation: Operation::Call { args, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("nested call did not progress"));
        };
        assert_eq!(args, Payload::Tuple(vec![Payload::Data(json!("hello"))]));
        peer.reply(
            nested,
            Outcome::Value {
                payload: Payload::Data(json!("nested-result")),
                offers: Vec::new(),
            },
        )
        .await?;
        expect_value(&mut peer, callback, json!("nested-result")).await?;
        peer.reply(
            outer,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
        )
        .await?;
        let Message::Request {
            request: publication,
            operation: Operation::Publish { sequence, ops, .. },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("missing publication"));
        };
        assert_eq!(sequence, 1);
        assert_eq!(
            ops,
            vec![Delta::Set {
                path: vec![Segment::Field("count".into())],
                value: json!(1)
            }]
        );
        let second = peer
            .request_with_parent(
                owner,
                Operation::Invoke {
                    capability: capability.clone(),
                    args: Payload::Tuple(vec![Payload::Data(json!("again"))]),
                    offers: Vec::new(),
                },
                Some(outer),
            )
            .await?;
        let Message::Request {
            request: nested, ..
        } = peer.read().await?
        else {
            return Err(protocol("barrier blocked reentry"));
        };
        let release = peer
            .request(owner, Operation::Release { capability })
            .await?;
        expect_outcome(&mut peer, release, Outcome::Released).await?;
        peer.reply(
            nested,
            Outcome::Value {
                payload: Payload::Data(json!("again")),
                offers: Vec::new(),
            },
        )
        .await?;
        let Message::Reply {
            request: completed, ..
        } = peer.read().await?
        else {
            return Err(protocol("expected callback completion"));
        };
        assert_eq!(completed, second);
        peer.reply(
            publication,
            Outcome::Publication {
                accepted_sequence: sequence,
                delivery: DeliveryOutcome::Delivered,
            },
        )
        .await?;
        assert_eq!(
            peer.read().await?,
            Message::Reply {
                generation: Generation(1),
                request: original,
                outcome: Outcome::Value {
                    payload: Payload::Present(Box::new(Payload::Data(Value::Null))),
                    offers: Vec::new()
                }
            }
        );
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}

#[tokio::test]
async fn encoded_nine_operations_and_once_only_cleanup_on_eof() -> Result<()> {
    let order = Rc::new(RefCell::new(Vec::new()));
    let captured = order.clone();
    let (singleton, echo) =
        singleton_method::<(Data<String>,), Data<String>>("fixture.singleton", "echo")?;
    let keyed = ServiceBuilder::keyed("fixture.keyed")?.finish()?;
    let facet = FacetDefinition::new("fixture.all", move |setup| {
        let mut implementation = singleton.implementation();
        implementation.method(&echo, |_, (value,)| Box::pin(async move { Ok(value) }))?;
        setup.provide(&singleton, implementation)?;
        setup.provide_many(&keyed)?;
        setup.use_service(&singleton)?;
        setup.observe(&keyed, |_, _, _| Box::pin(async { Ok(()) }))?;
        let precreated = Producer::new(json!({"hidden": true}))?;
        precreated.source.0.borrow_mut().sequence = 7;
        setup.state(precreated)?;
        setup.local_state(json!({"local": true}))?;
        let own = captured.clone();
        setup.own(move || {
            Box::pin(async move {
                own.borrow_mut().push("own");
                Ok(())
            })
        })?;
        setup.on_activate(|_| Box::pin(async { Ok(()) }))?;
        let deactivate = captured.clone();
        setup.on_deactivate(move || {
            Box::pin(async move {
                deactivate.borrow_mut().push("deactivate");
                Ok(())
            })
        })?;
        let own = captured.clone();
        setup.own(move || {
            Box::pin(async move {
                own.borrow_mut().push("last-own");
                Ok(())
            })
        })
    });
    let (child, mut peer) = connected_fixture(definition(facet)?);
    let peer = async move {
        let plans = peer.prepare().await?;
        let plan = plans.first().ok_or_else(|| protocol("no plan"))?;
        assert!(matches!(
            plan.declarations.as_slice(),
            [
                Declaration::Provide { .. },
                Declaration::ProvideMany { .. },
                Declaration::Use { .. },
                Declaration::Observe { .. },
                Declaration::State { .. },
                Declaration::LocalState { .. },
                Declaration::Own { .. },
                Declaration::Activate { .. },
                Declaration::Deactivate { .. },
                Declaration::Own { .. },
            ]
        ));
        let sequence = plan
            .declarations
            .iter()
            .find_map(|declaration| match declaration {
                Declaration::State { snapshot, .. } => Some(snapshot.sequence),
                _ => None,
            });
        assert_eq!(sequence, Some(7));
        Ok::<_, PluginError>(())
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    assert_eq!(child, Err(PluginError::ConnectionLost));
    assert_eq!(*order.borrow(), vec!["last-own", "own", "deactivate"]);
    Ok(())
}

#[test]
fn exact_local_instance_retirement_fences_dependent_observers_not_their_other_owners() {
    let provider = Owner::Facet { facet: FacetId(11) };
    let consumer = Owner::Facet { facet: FacetId(12) };
    let old = Owner::Instance {
        facet: provider.facet(),
        instance: InstanceId(100),
    };
    let new = Owner::Instance {
        facet: provider.facet(),
        instance: InstanceId(101),
    };
    let observer = Owner::Observation {
        facet: consumer.facet(),
        subscription: SubscriptionId(300),
        instance: InstanceId(100),
    };
    let mut authority = Authority::default();
    for owner in [provider, consumer, old, new, observer] {
        authority.owners.insert(owner, Life::Active);
    }
    for (instance, lease) in [
        (InstanceId(100), LeaseId(200)),
        (InstanceId(101), LeaseId(201)),
    ] {
        authority.instances.insert(
            instance,
            Instance {
                owner: provider,
                slot: SlotId(400),
                key: format!("key-{}", instance.0),
                lease,
                live: true,
            },
        );
    }
    let capability = Capability {
        issuer: Issuer::Child,
        callback: CallbackId(500),
        lease: LeaseId(600),
    };
    authority.leases.insert(
        (Issuer::Child, capability.lease),
        Lease {
            owner: observer,
            capability,
            args: Layout::Tuple(Vec::new()),
            result: Layout::Data,
            state: LeaseState::Live,
        },
    );
    authority.sources.insert(SourceId(700), (observer, 3, true));
    authority.retire(old);
    assert_eq!(authority.owners.get(&old), Some(&Life::Retired));
    assert_eq!(authority.owners.get(&observer), Some(&Life::Retired));
    assert_eq!(authority.owners.get(&provider), Some(&Life::Active));
    assert_eq!(authority.owners.get(&consumer), Some(&Life::Active));
    assert_eq!(authority.owners.get(&new), Some(&Life::Active));
    assert!(
        authority
            .leases
            .values()
            .all(|lease| lease.state != LeaseState::Live)
    );
    assert_eq!(
        authority.sources.get(&SourceId(700)),
        Some(&(observer, 3, false))
    );
}

#[test]
fn rejected_publication_fails_all_queued_callers_without_applying_their_edits() -> Result<()> {
    let (mut conversation, producer, request, source_id, owner) = publication_queue_fixture()?;
    let edits = Rc::new(std::cell::Cell::new(0));
    let mut receivers = Vec::new();
    for _ in 0..2 {
        let (reply, receive) = oneshot::channel();
        receivers.push(receive);
        let edits = edits.clone();
        conversation
            .deferred
            .entry(source_id)
            .or_default()
            .push_back(Command {
                owner,
                context: None,
                ticket: Rc::new(()),
                reply: ReplySink::new(reply),
                action: Action::Publish {
                    source: producer.source.clone(),
                    edit: Box::new(move |_| {
                        edits.set(edits.get() + 1);
                        Err(invalid("queued edit must not execute"))
                    }),
                },
            });
    }
    conversation.peer_reply(
        Generation(1),
        request,
        Outcome::PublicationRejected {
            message: "rejected".into(),
        },
    )?;
    for mut receive in receivers {
        assert!(matches!(receive.try_recv(), Ok(Err(PluginError::Retired))));
    }
    assert_eq!(edits.get(), 0);
    assert_eq!(producer.read_only().read()?, json!({"count":1}));
    Ok(())
}

fn publication_queue_fixture() -> Result<(Conversation, Producer<Value>, Request, SourceId, Owner)>
{
    let owner = Owner::Facet { facet: FacetId(1) };
    let source_id = SourceId(2);
    let producer = Producer::new(json!({"count":1}))?;
    producer.source.attach(owner, source_id)?;
    let mut conversation = Conversation::new();
    conversation.authority.generation = Some(Generation(1));
    conversation.authority.accepted = true;
    conversation.authority.next = 20;
    conversation.authority.owners.insert(owner, Life::Active);
    conversation
        .authority
        .sources
        .insert(source_id, (owner, 0, true));
    conversation
        .recorded
        .sources
        .insert(source_id, producer.source.clone());
    let request = Request {
        issuer: Issuer::Child,
        id: RequestId(10),
    };
    conversation.authority.pending.insert(
        request,
        PendingMeta {
            owner,
            cancellation: CancellationId(20),
            operation: RequestMeta::Publish {
                source: source_id,
                sequence: 1,
            },
            result: None,
            cancelled: false,
            parent: None,
            cancel_acknowledged: false,
            cancel_sent: false,
        },
    );
    let (reply, _original) = oneshot::channel();
    conversation.waiting.insert(
        request,
        Waiting {
            ticket: Rc::new(()),
            reply: Some(ReplySink::new(reply)),
            effect: Effect::Publish(source_id),
            followers: Vec::new(),
        },
    );
    Ok((conversation, producer, request, source_id, owner))
}

#[test]
fn empty_queued_flush_advances_to_the_next_queued_edit() -> Result<()> {
    let (mut conversation, producer, request, source_id, owner) = publication_queue_fixture()?;
    let edits = Rc::new(std::cell::Cell::new(0));
    let mut receivers = Vec::new();
    for index in 0..2 {
        let (reply, receive) = oneshot::channel();
        receivers.push(receive);
        let edits = edits.clone();
        conversation
            .deferred
            .entry(source_id)
            .or_default()
            .push_back(Command {
                owner,
                context: None,
                ticket: Rc::new(()),
                reply: ReplySink::new(reply),
                action: Action::Publish {
                    source: producer.source.clone(),
                    edit: Box::new(move |_| {
                        edits.set(edits.get() + 1);
                        if index == 0 {
                            Ok(super::super::state::PreparedEdit::empty())
                        } else {
                            Err(invalid("queued validation error"))
                        }
                    }),
                },
            });
    }
    conversation.peer_reply(
        Generation(1),
        request,
        Outcome::Publication {
            accepted_sequence: 1,
            delivery: DeliveryOutcome::Delivered,
        },
    )?;
    let mut receivers = receivers.into_iter();
    let mut first = receivers
        .next()
        .ok_or_else(|| protocol("missing empty flush receiver"))?;
    let mut second = receivers
        .next()
        .ok_or_else(|| protocol("missing queued edit receiver"))?;
    assert!(matches!(
        first.try_recv(),
        Ok(Ok(Answer::Wire(Outcome::Publication {
            accepted_sequence: 1,
            ..
        })))
    ));
    assert!(matches!(
        second.try_recv(),
        Ok(Err(PluginError::Invalid(_)))
    ));
    assert_eq!(edits.get(), 2);
    assert_eq!(producer.read_only().read()?, json!({"count":1}));
    Ok(())
}

struct RetiredCapture(Rc<std::cell::Cell<usize>>);
impl Drop for RetiredCapture {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn retirement_drops_preparation_snapshot_payloads_without_losing_cleanup_order() {
    let mut conversation = Conversation::new();
    let retired = Owner::Facet { facet: FacetId(1) };
    let survivor = Owner::Facet { facet: FacetId(2) };
    for owner in [retired, survivor] {
        conversation.authority.owners.insert(owner, Life::Active);
        conversation.recorded.plans.push(Plan {
            facet: owner.facet(),
            name: "fixture.snapshot-retention".into(),
            declarations: vec![
                Declaration::LocalState {
                    source: SourceId(10 + owner.facet().0),
                    snapshot: Snapshot {
                        sequence: 0,
                        ops: vec![Delta::Set {
                            path: Vec::new(),
                            value: json!({"initial":"payload"}),
                        }],
                    },
                },
                Declaration::Own {
                    object: ObjectId(20 + owner.facet().0),
                },
            ],
        });
    }
    conversation.authority.retire(retired);
    conversation.fence(retired);
    let declarations = conversation
        .recorded
        .plans
        .iter()
        .map(|plan| (plan.facet, plan.declarations.clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        declarations,
        vec![
            (
                retired.facet(),
                vec![Declaration::Own {
                    object: ObjectId(21)
                }]
            ),
            (
                survivor.facet(),
                vec![
                    Declaration::LocalState {
                        source: SourceId(12),
                        snapshot: Snapshot {
                            sequence: 0,
                            ops: vec![Delta::Set {
                                path: Vec::new(),
                                value: json!({"initial":"payload"})
                            }]
                        },
                    },
                    Declaration::Own {
                        object: ObjectId(22)
                    },
                ]
            ),
        ]
    );
}

#[test]
fn retirement_drops_owned_method_and_object_captures_but_keeps_read_only_state() -> Result<()> {
    let retired = Owner::Facet { facet: FacetId(1) };
    let surviving = Owner::Facet { facet: FacetId(2) };
    let drops = Rc::new(std::cell::Cell::new(0));
    let mut conversation = Conversation::new();
    conversation.authority.owners.insert(retired, Life::Active);
    conversation
        .authority
        .owners
        .insert(surviving, Life::Active);
    let capture = RetiredCapture(drops.clone());
    conversation.recorded.object(Object::Method {
        owner: retired,
        args: Layout::Tuple(Vec::new()),
        result: Layout::Data,
        body: Rc::new(move |_, _| {
            std::hint::black_box(&capture);
            Box::pin(async { Ok(Pending::Ready(Payload::Data(json!(true)))) })
        }),
    })?;
    conversation.recorded.object(Object::Local {
        owner: retired,
        value: Rc::new(RetiredCapture(drops.clone())),
    })?;
    conversation.recorded.object(Object::Local {
        owner: surviving,
        value: Rc::new(RetiredCapture(drops.clone())),
    })?;
    let producer = Producer::new(json!({"retained":true}))?;
    let view = producer.read_only();
    let source = SourceId(4);
    producer.source.attach(retired, source)?;
    conversation
        .recorded
        .sources
        .insert(source, producer.source);
    conversation
        .authority
        .sources
        .insert(source, (retired, 0, true));
    conversation.authority.retire(retired);
    conversation.fence(retired);
    assert_eq!(drops.get(), 2);
    assert_eq!(conversation.recorded.objects.len(), 1);
    assert_eq!(view.read()?, json!({"retained":true}));
    drop(conversation);
    assert_eq!(drops.get(), 3);
    Ok(())
}
