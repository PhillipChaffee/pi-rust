use super::*;
use crate::core::experimental::plugin::contract::sealed::Codec;

fn round_trip<P: NativePayload + std::fmt::Debug + PartialEq>(
    value: P,
    expected: Payload,
) -> Result<()> {
    let mut conversation = Conversation::new();
    let owner = Owner::Facet { facet: FacetId(1) };
    let runtime = conversation.runtime(owner);
    let expected_payload = expected.clone();
    let decoded = runtime.decode::<P>(expected)?;
    assert_eq!(decoded, value);
    let mut offers = Vec::new();
    let packed = conversation.pack(
        &mut conversation.authority.clone(),
        owner,
        value.encode()?,
        &mut offers,
        &mut Vec::new(),
    )?;
    assert_eq!(packed, expected_payload);
    assert!(offers.is_empty());
    Ok(())
}

#[test]
fn payload_compositions_preserve_null_none_absence_and_tuple_order() -> Result<()> {
    round_trip((), Payload::Tuple(Vec::new()))?;
    round_trip((Data(1),), Payload::Tuple(vec![Payload::Data(json!(1))]))?;
    round_trip(
        (Data(1), Data(false)),
        Payload::Tuple(vec![Payload::Data(json!(1)), Payload::Data(json!(false))]),
    )?;
    round_trip(
        (Data(1), Data(false), Data("third".to_owned())),
        Payload::Tuple(vec![
            Payload::Data(json!(1)),
            Payload::Data(json!(false)),
            Payload::Data(json!("third")),
        ]),
    )?;
    round_trip(
        (
            Data(1),
            Data(false),
            Data("third".to_owned()),
            Data(Value::Null),
        ),
        Payload::Tuple(vec![
            Payload::Data(json!(1)),
            Payload::Data(json!(false)),
            Payload::Data(json!("third")),
            Payload::Data(Value::Null),
        ]),
    )?;
    round_trip(
        vec![
            Some(Presence::Present(Data(Value::Null))),
            None,
            Some(Presence::Absent),
        ],
        Payload::List(vec![
            Payload::Some(Box::new(Payload::Present(Box::new(Payload::Data(
                Value::Null,
            ))))),
            Payload::None,
            Payload::Some(Box::new(Payload::Absent)),
        ]),
    )?;
    round_trip(Option::<Data<bool>>::None, Payload::None)?;
    round_trip(Presence::<Data<bool>>::Absent, Payload::Absent)?;
    assert_ne!(
        Option::<Data<bool>>::layout(),
        Presence::<Data<bool>>::layout()
    );
    Ok(())
}

fn decode_fails<P: NativePayload>(runtime: &Runtime, payload: Payload) {
    assert!(matches!(
        runtime.decode::<P>(payload),
        Err(PluginError::Codec(_))
    ));
}

#[test]
fn payload_decoders_reject_wrong_tags_arity_and_data_types() {
    let mut conversation = Conversation::new();
    let runtime = conversation.runtime(Owner::Facet { facet: FacetId(1) });
    decode_fails::<Data<bool>>(&runtime, Payload::None);
    decode_fails::<Data<bool>>(&runtime, Payload::Data(json!("not boolean")));
    decode_fails::<()>(&runtime, Payload::Tuple(vec![Payload::None]));
    decode_fails::<(Data<bool>,)>(&runtime, Payload::None);
    decode_fails::<(Data<bool>,)>(&runtime, Payload::Tuple(Vec::new()));
    decode_fails::<(Data<bool>,)>(
        &runtime,
        Payload::Tuple(vec![Payload::Data(json!(true)), Payload::None]),
    );
    decode_fails::<(Data<bool>, Data<bool>)>(
        &runtime,
        Payload::Tuple(vec![Payload::Data(json!(true))]),
    );
    decode_fails::<(Data<bool>, Data<bool>, Data<bool>)>(
        &runtime,
        Payload::Tuple(vec![
            Payload::Data(json!(true)),
            Payload::Data(json!(false)),
        ]),
    );
    decode_fails::<(Data<bool>, Data<bool>, Data<bool>, Data<bool>)>(
        &runtime,
        Payload::Tuple(vec![
            Payload::Data(json!(true)),
            Payload::Data(json!(false)),
            Payload::Data(json!(true)),
        ]),
    );
    decode_fails::<Vec<Data<bool>>>(&runtime, Payload::None);
    decode_fails::<Vec<Data<bool>>>(&runtime, Payload::List(vec![Payload::Data(json!(3))]));
    decode_fails::<Option<Data<bool>>>(&runtime, Payload::Absent);
    decode_fails::<Presence<Data<bool>>>(&runtime, Payload::None);
    decode_fails::<Callback<(), Data<bool>>>(&runtime, Payload::Data(json!({"callback": 1})));
}

type NestedCallbacks = Vec<Option<Presence<Callback<(), Data<bool>>>>>;

fn nested_import_definition(executions: Rc<std::cell::Cell<u32>>) -> Result<PluginDefinition> {
    let (service, run) = singleton_method::<(Data<bool>, NestedCallbacks), Data<bool>>(
        "fixture.nested-imports",
        "run",
    )?;
    let facet = FacetDefinition::new("fixture.nested-imports.facet", move |setup| {
        let executions = executions.clone();
        provide_method(
            setup,
            &service,
            &run,
            move |context, (Data(flag), callbacks)| {
                executions.set(executions.get() + 1);
                Box::pin(async move {
                    let Some(Some(Presence::Present(callback))) = callbacks.into_iter().next()
                    else {
                        return Err(protocol("missing nested callback"));
                    };
                    let clone = callback.clone();
                    let Data(answer) = callback.call((), &context).await?;
                    let (first, second) = tokio::join!(callback.release(), clone.release());
                    first?;
                    second?;
                    callback.release().await?;
                    clone.release().await?;
                    Ok(Data(flag && answer))
                })
            },
        )
    });
    definition(facet)
}

fn nested_import_args(flag: Value, lease: u64, owner: Owner) -> (Payload, Vec<Offer>) {
    let capability = Capability {
        issuer: Issuer::Host,
        callback: CallbackId(900),
        lease: LeaseId(lease),
    };
    let payload = Payload::Tuple(vec![
        Payload::Data(flag),
        Payload::List(vec![Payload::Some(Box::new(Payload::Present(Box::new(
            Payload::Callback(capability.clone()),
        ))))]),
    ]);
    (
        payload,
        vec![Offer {
            owner,
            capability,
            args: Layout::Tuple(Vec::new()),
            result: Layout::Data,
        }],
    )
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "decode failure and clone release share the same receiver-specific callback identity"
)]
async fn encoded_nested_imports_release_once_on_decode_failure_and_explicit_clone_release()
-> Result<()> {
    let executions = Rc::new(std::cell::Cell::new(0));
    let (child, mut peer) = connected_fixture(nested_import_definition(executions.clone())?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let target = Target::Object {
            object: method(&plan, "run")?,
        };
        let (args, offers) = nested_import_args(json!("not boolean"), 901, owner);
        let invalid = peer
            .request(
                owner,
                Operation::Call {
                    target: target.clone(),
                    args,
                    offers,
                },
            )
            .await?;
        let mut failed = false;
        let mut released = false;
        for _ in 0..2 {
            match peer.read().await? {
                Message::Reply {
                    request,
                    outcome: Outcome::Error { .. },
                    ..
                } => {
                    assert_eq!(request, invalid);
                    failed = true;
                }
                Message::Request {
                    request,
                    operation: Operation::Release { capability },
                    ..
                } => {
                    assert_eq!(capability.lease, LeaseId(901));
                    released = true;
                    peer.reply(request, Outcome::Released).await?;
                }
                message => {
                    return Err(protocol(format!(
                        "unexpected decode-failure frame: {message:?}"
                    )));
                }
            }
        }
        assert!(failed && released);
        let (args, offers) = nested_import_args(json!(true), 902, owner);
        let valid = peer
            .request(
                owner,
                Operation::Call {
                    target,
                    args,
                    offers,
                },
            )
            .await?;
        let Message::Request {
            request,
            operation:
                Operation::Invoke {
                    capability,
                    args,
                    offers,
                },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("nested imported callback was not invoked"));
        };
        assert_eq!(capability.lease, LeaseId(902));
        assert_eq!(args, Payload::Tuple(Vec::new()));
        assert!(offers.is_empty());
        peer.reply(
            request,
            Outcome::Value {
                payload: Payload::Data(json!(true)),
                offers: Vec::new(),
            },
        )
        .await?;
        let Message::Request {
            request,
            operation: Operation::Release { capability },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("nested imported callback was not released"));
        };
        assert_eq!(capability.lease, LeaseId(902));
        peer.reply(request, Outcome::Released).await?;
        expect_value(&mut peer, valid, json!(true)).await?;
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child?;
    assert_eq!(executions.get(), 1);
    Ok(())
}

fn nested_callback_definition() -> Result<PluginDefinition> {
    let (service, run) =
        singleton_method::<(), NestedCallbacks>("fixture.nested-callbacks", "run")?;
    let facet = FacetDefinition::new("fixture.nested-callbacks.facet", move |setup| {
        provide_method(setup, &service, &run, |context, ()| {
            Box::pin(async move {
                let callback = context
                    .runtime()
                    .callback(|_, ()| Box::pin(async { Ok(Data(true)) }))?;
                assert_eq!(format!("{callback:?}"), "Callback { .. }");
                assert_eq!(format!("{:?}", context.runtime()), "Runtime { .. }");
                let diagnostic = format!("{context:?}");
                assert!(diagnostic.contains("cancelled: false"));
                assert!(!diagnostic.contains("request"));
                assert!(!diagnostic.contains("owner"));
                assert!(matches!(
                    callback.release().await,
                    Err(PluginError::Invalid(_))
                ));
                let local = callback.call((), &context).await?;
                assert_eq!(local, Data(true));
                Ok(vec![
                    None,
                    Some(Presence::Absent),
                    Some(Presence::Present(callback)),
                ])
            })
        })
    });
    definition(facet)
}

#[tokio::test]
async fn encoded_nested_callback_result_has_one_exact_offer_and_invocable_body() -> Result<()> {
    let (child, mut peer) = connected_fixture(nested_callback_definition()?);
    let peer = async move {
        let plan = peer.prepare_one().await?;
        let owner = peer.activate(&plan).await?;
        let run = peer.call_empty(owner, method(&plan, "run")?).await?;
        let Message::Reply {
            request,
            outcome: Outcome::Value { payload, offers },
            ..
        } = peer.read().await?
        else {
            return Err(protocol("missing nested result"));
        };
        assert_eq!(request, run);
        assert_eq!(offers.len(), 1);
        let offer = offers
            .first()
            .ok_or_else(|| protocol("missing nested offer"))?;
        assert_eq!(offer.owner, owner);
        assert_eq!(offer.args, Layout::Tuple(Vec::new()));
        assert_eq!(offer.result, Layout::Data);
        assert_eq!(
            payload,
            Payload::List(vec![
                Payload::None,
                Payload::Some(Box::new(Payload::Absent)),
                Payload::Some(Box::new(Payload::Present(Box::new(Payload::Callback(
                    offer.capability.clone()
                ))))),
            ])
        );
        let invoke = peer
            .request(
                owner,
                Operation::Invoke {
                    capability: offer.capability.clone(),
                    args: Payload::Tuple(Vec::new()),
                    offers: Vec::new(),
                },
            )
            .await?;
        expect_value(&mut peer, invoke, json!(true)).await?;
        let release = peer
            .request(
                owner,
                Operation::Release {
                    capability: offer.capability.clone(),
                },
            )
            .await?;
        expect_outcome(&mut peer, release, Outcome::Released).await?;
        peer.dispose(owner).await
    };
    let (child, peer) = tokio::join!(child, peer);
    peer?;
    child
}
