use super::*;

fn active() -> (Conversation, Owner) {
    let mut conversation = Conversation::new();
    let owner = Owner::Facet { facet: FacetId(1) };
    conversation.authority.generation = Some(Generation(1));
    conversation.authority.accepted = true;
    conversation.authority.owners.insert(owner, Life::Active);
    (conversation, owner)
}

fn command(owner: Owner, action: Action) -> (Command, oneshot::Receiver<Result<Answer>>) {
    let (reply, receive) = oneshot::channel();
    (
        Command {
            owner,
            context: None,
            ticket: Rc::new(()),
            reply: ReplySink::new(reply),
            action,
        },
        receive,
    )
}

fn pending(conversation: &mut Conversation, owner: Owner, operation: RequestMeta) -> Request {
    let request = Request {
        issuer: Issuer::Child,
        id: RequestId(10),
    };
    conversation.authority.pending.insert(
        request,
        PendingMeta {
            owner,
            cancellation: CancellationId(20),
            operation,
            result: None,
            cancelled: false,
            parent: None,
            cancel_acknowledged: false,
            cancel_sent: false,
        },
    );
    request
}

fn capability() -> Capability {
    Capability {
        issuer: Issuer::Host,
        callback: CallbackId(30),
        lease: LeaseId(31),
    }
}

#[test]
fn outbound_service_targets_require_both_a_grant_and_the_recorded_contract() {
    let (mut conversation, owner) = active();
    let slot = SlotId(60);
    let target = Target::Service {
        slot,
        member: "run".into(),
    };
    let check = |conversation: &Conversation, target: &Target| {
        conversation.check_target(&conversation.authority, owner, target, false)
    };
    assert_eq!(
        check(&conversation, &target),
        Err(protocol("undeclared or ungranted requirement"))
    );
    conversation.authority.uses.insert((owner, slot));
    assert_eq!(
        check(&conversation, &target),
        Err(protocol("unknown requirement"))
    );
    let contract = wire::Contract {
        name: "fixture.outbound".into(),
        keyed: false,
        local: false,
        members: vec![Member::Method {
            name: "run".into(),
            args: Layout::Tuple(Vec::new()),
            result: Layout::Data,
        }],
    };
    conversation.recorded.slots.insert(slot, (owner, contract));
    assert_eq!(check(&conversation, &target), Ok(()));
    assert_eq!(
        conversation.check_target(&conversation.authority, owner, &target, true),
        Err(protocol("undeclared member or wrong member kind"))
    );
    assert_eq!(
        check(
            &conversation,
            &Target::Object {
                object: ObjectId(99),
            },
        ),
        Err(protocol(
            "child outbound call cannot target arbitrary object"
        ))
    );
    assert_eq!(conversation.authority.next, 0);
    assert!(conversation.authority.pending.is_empty());
    assert!(conversation.output.is_empty());
}

#[test]
fn outbound_instance_targets_require_the_exact_live_instance_and_contract() -> Result<()> {
    let (mut conversation, owner) = active();
    let check = |conversation: &Conversation, target: &Target| {
        conversation.check_target(&conversation.authority, owner, target, false)
    };
    let instance = InstanceId(50);
    let instance_owner = Owner::Instance {
        facet: owner.facet(),
        instance,
    };
    conversation
        .authority
        .owners
        .insert(instance_owner, Life::Active);
    let instance_target = Target::Instance {
        instance,
        member: "run".into(),
    };
    assert_eq!(
        check(&conversation, &instance_target),
        Err(protocol("unknown instance"))
    );
    conversation.authority.instances.insert(
        instance,
        Instance {
            owner,
            slot: SlotId(61),
            key: "key".into(),
            lease: LeaseId(51),
            live: true,
        },
    );
    assert_eq!(
        check(&conversation, &instance_target),
        Err(protocol("unknown keyed contract"))
    );
    assert_eq!(
        conversation.check_target(
            &conversation.authority,
            Owner::Observation {
                facet: owner.facet(),
                subscription: SubscriptionId(70),
                instance: InstanceId(51),
            },
            &instance_target,
            false,
        ),
        Err(protocol("instance is not granted to this observation"))
    );
    conversation
        .authority
        .instances
        .get_mut(&instance)
        .ok_or_else(|| protocol("missing fixture instance"))?
        .live = false;
    assert_eq!(
        check(&conversation, &instance_target),
        Err(PluginError::Retired)
    );
    assert_eq!(conversation.authority.live(owner), Ok(()));
    assert_eq!(conversation.authority.next, 0);
    assert!(conversation.authority.pending.is_empty());
    assert!(conversation.output.is_empty());
    Ok(())
}

#[test]
fn replying_before_selection_does_not_emit_a_frame() {
    let mut conversation = Conversation::new();
    assert_eq!(
        conversation.reply(
            Request {
                issuer: Issuer::Host,
                id: RequestId(1),
            },
            Outcome::Bound,
        ),
        Err(protocol("handshake not selected"))
    );
    assert!(conversation.output.is_empty());
    assert!(conversation.authority.generation.is_none());
}

#[test]
fn correlated_acknowledgements_require_their_exact_authority_record() {
    let publication = || RequestMeta::Publish {
        source: SourceId(40),
        sequence: 1,
    };
    for (operation, outcome, diagnostic) in [
        (
            RequestMeta::Value,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
            "missing outgoing result layout",
        ),
        (
            RequestMeta::Release(capability()),
            Outcome::Released,
            "unknown release acknowledgement",
        ),
        (
            RequestMeta::Release(capability()),
            Outcome::Cancelled,
            "unknown failed release",
        ),
        (
            publication(),
            Outcome::Publication {
                accepted_sequence: 1,
                delivery: DeliveryOutcome::Delivered,
            },
            "unknown producer acknowledgement",
        ),
        (
            publication(),
            Outcome::Cancelled,
            "unknown rejected producer",
        ),
        (
            RequestMeta::CloseInstance {
                instance: InstanceId(50),
                lease: LeaseId(51),
            },
            Outcome::InstanceClosed,
            "unknown closed instance",
        ),
        (
            RequestMeta::Release(capability()),
            Outcome::Owned,
            "wrong correlated reply kind",
        ),
    ] {
        let (mut conversation, owner) = active();
        let request = pending(&mut conversation, owner, operation.clone());
        assert_eq!(
            conversation.peer_reply(Generation(1), request, outcome),
            Err(protocol(diagnostic))
        );
        let preserved = &conversation.authority.pending[&request];
        assert_eq!(preserved.operation, operation);
        assert!(!preserved.cancelled);
        assert_eq!(conversation.authority.live(owner), Ok(()));
        assert!(conversation.authority.leases.is_empty());
        assert!(conversation.authority.sources.is_empty());
        assert!(conversation.authority.instances.is_empty());
        assert!(conversation.output.is_empty());
        assert!(conversation.running.is_empty());
    }
}

#[test]
fn missing_continuation_does_not_commit_an_acknowledgement() {
    let (mut conversation, owner) = active();
    let source = SourceId(40);
    conversation
        .authority
        .sources
        .insert(source, (owner, 0, true));
    let request = pending(
        &mut conversation,
        owner,
        RequestMeta::Publish {
            source,
            sequence: 1,
        },
    );
    assert_eq!(
        conversation.peer_reply(
            Generation(1),
            request,
            Outcome::Publication {
                accepted_sequence: 1,
                delivery: DeliveryOutcome::Delivered,
            },
        ),
        Err(protocol("missing pending continuation"))
    );
    assert_eq!(conversation.authority.sources[&source], (owner, 0, true));
    assert!(conversation.authority.pending.contains_key(&request));
    assert!(conversation.output.is_empty());
}

#[test]
fn forged_outbound_authority_fails_without_allocating_or_emitting() {
    let foreign = Owner::Facet { facet: FacetId(2) };
    for (action, diagnostic) in [
        (
            Action::Wire(Operation::Release {
                capability: capability(),
            }),
            "unknown imported lease",
        ),
        (
            Action::Wire(Operation::Release {
                capability: Capability {
                    issuer: Issuer::Child,
                    ..capability()
                },
            }),
            "unknown imported lease",
        ),
        (
            Action::Wire(Operation::Activate),
            "invalid internal wire command",
        ),
        (
            Action::Wire(Operation::CloseInstance {
                instance: InstanceId(50),
                lease: LeaseId(51),
            }),
            "foreign exact instance close",
        ),
        (
            Action::Resolve {
                slot: SlotId(60),
                member: "value".into(),
            },
            "foreign local requirement",
        ),
    ] {
        let (mut conversation, owner) = active();
        conversation.authority.owners.insert(foreign, Life::Active);
        let (command, _receive) = command(owner, action);
        assert_eq!(
            conversation.perform_command(command),
            Err(protocol(diagnostic))
        );
        assert_eq!(conversation.authority.next, 0);
        assert!(conversation.authority.pending.is_empty());
        assert!(conversation.waiting.is_empty());
        assert!(conversation.output.is_empty());
        assert_eq!(conversation.authority.live(owner), Ok(()));
        assert_eq!(conversation.authority.live(foreign), Ok(()));
    }
}

#[test]
fn output_backpressure_preserves_pending_authority_and_producer_binding() -> Result<()> {
    let (mut conversation, owner) = active();
    let producer = Producer::new(json!({"count": 1}))?;
    conversation.output.resize(OUTPUT_LIMIT, vec![1, 2, 3]);
    let (command, _receive) = command(owner, Action::CreateSource(producer.source.clone()));
    assert_eq!(
        conversation.perform_command(command),
        Err(protocol(PluginError::Limit.to_string()))
    );
    assert_eq!(conversation.authority.next, 0);
    assert!(conversation.authority.pending.is_empty());
    assert!(conversation.authority.sources.is_empty());
    assert!(conversation.recorded.sources.is_empty());
    assert!(conversation.waiting.is_empty());
    assert_eq!(conversation.output.len(), OUTPUT_LIMIT);
    assert!(conversation.output.iter().all(|frame| frame == &[1, 2, 3]));
    assert_eq!(producer.read_only().read()?, json!({"count": 1}));
    assert_eq!(producer.source.bound(), Err(PluginError::Retired));
    Ok(())
}

#[tokio::test]
async fn abandoning_a_queued_command_matches_the_ticket_not_queue_position() -> Result<()> {
    let (mut conversation, owner) = active();
    let (first, first_result) = command(owner, Action::CheckLive);
    let (abandoned, abandoned_result) = command(owner, Action::CheckLive);
    conversation.control(Control::Abandon(abandoned.ticket.clone()))?;
    conversation.perform_command(first)?;
    conversation.perform_command(abandoned)?;
    assert!(matches!(
        first_result.await.map_err(super::super::super::codec)??,
        Answer::Wire(Outcome::Owned)
    ));
    assert!(matches!(
        abandoned_result.await.map_err(super::super::super::codec)?,
        Err(PluginError::Cancelled)
    ));
    assert!(conversation.abandoned.is_empty());
    assert_eq!(conversation.authority.next, 0);
    assert!(conversation.output.is_empty());
    assert_eq!(conversation.authority.live(owner), Ok(()));
    Ok(())
}

#[tokio::test]
async fn abandoned_resource_registration_runs_cleanup_without_exporting_authority() -> Result<()> {
    let (mut conversation, owner) = active();
    let cleaned = Rc::new(std::cell::Cell::new(0));
    let cleanup = cleaned.clone();
    let (abandoned, result) = command(
        owner,
        Action::Own(Box::new(move || {
            Box::pin(async move {
                cleanup.set(cleanup.get() + 1);
                Ok(())
            })
        })),
    );
    conversation.control(Control::Abandon(abandoned.ticket.clone()))?;
    conversation.perform_command(abandoned)?;
    assert!(matches!(
        result.await.map_err(super::super::super::codec)?,
        Err(PluginError::Cancelled)
    ));
    let completion = conversation
        .running
        .next()
        .await
        .ok_or_else(|| protocol("missing detached cleanup"))?;
    conversation.completed(completion)?;
    assert_eq!(cleaned.get(), 1);
    assert!(conversation.running.is_empty());
    assert!(conversation.recorded.objects.is_empty());
    assert!(conversation.authority.resources.is_empty());
    assert!(conversation.authority.pending.is_empty());
    assert!(conversation.output.is_empty());
    Ok(())
}

#[tokio::test]
async fn cancelled_invocation_refuses_an_effect_before_allocating_a_request() -> Result<()> {
    let (mut conversation, owner) = active();
    let token = CancellationToken::new();
    token.cancel();
    let context = Invocation::new(conversation.runtime(owner), None, token);
    let (mut command, result) =
        command(owner, Action::CreateSource(Producer::new(json!(1))?.source));
    command.context = Some(context);
    conversation.perform_command(command)?;
    assert!(matches!(
        result.await.map_err(super::super::super::codec)?,
        Err(PluginError::Cancelled)
    ));
    assert_eq!(conversation.authority.next, 0);
    assert!(conversation.authority.pending.is_empty());
    assert!(conversation.authority.sources.is_empty());
    assert!(conversation.output.is_empty());
    Ok(())
}

#[tokio::test]
async fn owner_fence_cancels_only_its_pending_requests_and_wakes_followers() -> Result<()> {
    let (mut conversation, owner) = active();
    let foreign = Owner::Facet { facet: FacetId(2) };
    conversation.authority.owners.insert(foreign, Life::Active);
    let request = pending(&mut conversation, owner, RequestMeta::Value);
    let (reply, result) = oneshot::channel();
    let (follower, shared_result) = oneshot::channel();
    conversation.waiting.insert(
        request,
        Waiting {
            ticket: Rc::new(()),
            reply: Some(ReplySink::new(reply)),
            effect: Effect::None,
            followers: vec![ReplySink::new(follower)],
        },
    );
    let foreign_request = Request {
        issuer: Issuer::Child,
        id: RequestId(11),
    };
    let mut foreign_pending = conversation.authority.pending[&request].clone();
    foreign_pending.owner = foreign;
    foreign_pending.cancellation = CancellationId(21);
    conversation
        .authority
        .pending
        .insert(foreign_request, foreign_pending);
    let owner_token = conversation.runtime(owner).lifetime;
    let foreign_token = conversation.runtime(foreign).lifetime;
    conversation.fence(owner);
    for receive in [result, shared_result] {
        assert!(matches!(
            receive.await.map_err(super::super::super::codec)?,
            Err(PluginError::Retired)
        ));
    }
    assert!(owner_token.is_cancelled());
    assert!(!foreign_token.is_cancelled());
    assert!(conversation.authority.pending[&request].cancelled);
    assert!(conversation.authority.pending[&request].cancel_sent);
    assert!(!conversation.authority.pending[&foreign_request].cancelled);
    assert_eq!(conversation.output.len(), 1);
    let frame = conversation.output.pop_front().ok_or(PluginError::Limit)?;
    assert_eq!(
        wire::decode(&frame[4..])?,
        Message::Cancel {
            generation: Generation(1),
            request,
            owner,
            cancellation: CancellationId(20),
        }
    );
    conversation.fence(owner);
    assert!(conversation.output.is_empty());
    let mut blocked = conversation.authority.pending[&foreign_request].clone();
    blocked.owner = owner;
    blocked.cancellation = CancellationId(22);
    let blocked_request = Request {
        issuer: Issuer::Child,
        id: RequestId(12),
    };
    conversation
        .authority
        .pending
        .insert(blocked_request, blocked);
    conversation.output.resize(OUTPUT_LIMIT, vec![1, 2, 3]);
    conversation.fence(owner);
    assert!(conversation.mailbox.failure.is_cancelled());
    assert!(conversation.authority.pending[&blocked_request].cancelled);
    assert!(!conversation.authority.pending[&foreign_request].cancelled);
    assert_eq!(conversation.output.len(), OUTPUT_LIMIT);
    Ok(())
}
