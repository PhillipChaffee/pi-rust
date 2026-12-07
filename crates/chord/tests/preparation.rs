//! Checked facet preparation and state-bridge behavior.

#![allow(
    clippy::expect_used,
    reason = "fixture failures name the violated behavior"
)]
#![allow(
    clippy::too_many_lines,
    reason = "each lifecycle scenario keeps its observable trace together"
)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use pi_chord::api::{create_facet_host, define_local_service, define_service};
use pi_chord::context::background_context;
use pi_chord::delta::{Op, Seg};
use pi_chord::errors::ChordError;
use pi_chord::facets::host::FacetKernelOptions;
use pi_chord::facets::preparation::{
    Declaration, ExecutionDomain, FacetPlan, FacetRuntime, FacetScope, InstanceContract,
    PreparedMemberKind, SpawnerSlot, StateSlot, UseSlot, WeakFacetRuntime,
};
use pi_chord::future::boxed;
use pi_chord::handle::{
    ServiceImplementation, ServiceSlot, ServiceTarget, allow_access, no_error_reporter,
    sync_disposal, sync_method,
};
use pi_chord::services::provider::{RemoteServiceProvider, singleton_definition};
use pi_chord::services::state::{PublicationCommit, StatePublication, StateSnapshot};
use pi_chord::types::{
    FacetDef, JsonValue, Service, ServiceMemberSnapshot, ServiceMode, ServiceProviderUpdate,
};

fn text(value: &str) -> JsonValue {
    JsonValue::Str(value.into())
}

fn service(id: &str) -> Service {
    define_service(id).expect("valid service identity")
}

fn local(id: &str) -> Service {
    define_local_service(id).expect("valid local service identity")
}

fn scope() -> FacetScope {
    FacetScope::new(ExecutionDomain::isolated())
}

fn initial(sequence: u64, value: &str) -> StateSnapshot {
    StateSnapshot {
        sequence,
        ops: vec![Op::Replace(text(value))],
    }
}

fn method(value: &'static str) -> ServiceImplementation {
    let mut implementation = ServiceImplementation::new();
    implementation.method("read", sync_method(move |_, _| Ok(Some(text(value)))));
    implementation
}

fn planned(id: &str, scope: FacetScope, declarations: Vec<Declaration>) -> FacetDef {
    FacetDef::planned(id, scope, FacetPlan::new(declarations)).expect("valid checked plan")
}

fn options(facets: Vec<FacetDef>) -> FacetKernelOptions {
    FacetKernelOptions {
        facets,
        service_sources: vec![],
        on_error: no_error_reporter(),
    }
}

fn state_implementation(
    state: impl Into<pi_chord::services::state::PublishedState>,
) -> ServiceImplementation {
    let mut implementation = ServiceImplementation::new();
    implementation.state("value", state);
    implementation
}

#[test]
fn malformed_preparation_rejects_before_callbacks_or_graph_mutation() {
    let activated = Rc::new(Cell::new(false));
    let owner = scope();
    let foreign = scope()
        .incoming_state(initial(7, "foreign"), no_error_reporter())
        .expect("valid foreign source");
    let mut duplicate = method("first");
    duplicate.method("read", sync_method(|_, _| Ok(None)));
    let cases = vec![
        vec![Declaration::Provide {
            service: service("bad.empty"),
            implementation: ServiceImplementation::new(),
        }],
        vec![Declaration::Provide {
            service: service("bad.duplicate"),
            implementation: duplicate,
        }],
        vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: service("a"),
            },
            Declaration::Use {
                slot: UseSlot(0),
                service: service("b"),
            },
        ],
        vec![
            Declaration::Provide {
                service: service("same"),
                implementation: method("one"),
            },
            Declaration::Provide {
                service: service("same"),
                implementation: method("two"),
            },
        ],
        vec![Declaration::State {
            slot: StateSlot(0),
            state: foreign.source(),
        }],
        vec![Declaration::Provide {
            service: service("bad.owner"),
            implementation: state_implementation(foreign.source()),
        }],
        vec![Declaration::Use {
            slot: UseSlot(0),
            service: Service {
                id: String::new(),
                local: false,
            },
        }],
        vec![Declaration::Use {
            slot: UseSlot(0),
            service: Service {
                id: "$chord.internal".into(),
                local: false,
            },
        }],
        vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: service("locality"),
            },
            Declaration::Observe {
                service: local("locality"),
                handler: Rc::new(|_, _, _| {}),
            },
        ],
        vec![
            Declaration::LocalState {
                slot: StateSlot(0),
                initial: JsonValue::Null,
            },
            Declaration::LocalState {
                slot: StateSlot(0),
                initial: JsonValue::Null,
            },
        ],
        vec![
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: service("keyed.one"),
                contract: InstanceContract::new(vec![("state".into(), PreparedMemberKind::State)])
                    .expect("shape"),
            },
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: service("keyed.two"),
                contract: InstanceContract::new(vec![("state".into(), PreparedMemberKind::State)])
                    .expect("shape"),
            },
        ],
        vec![
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: service("mode"),
                contract: InstanceContract::new(vec![("state".into(), PreparedMemberKind::State)])
                    .expect("shape"),
            },
            Declaration::Use {
                slot: UseSlot(0),
                service: service("mode"),
            },
        ],
        vec![Declaration::ProvideMany {
            slot: SpawnerSlot(0),
            service: service("remote.object"),
            contract: InstanceContract::new(vec![(
                "object".into(),
                PreparedMemberKind::LocalValue,
            )])
            .expect("local shape"),
        }],
    ];
    for mut declarations in cases {
        let activated = activated.clone();
        declarations.push(Declaration::Activate(Box::new(move |_| {
            activated.set(true);
            boxed(async { Ok(()) })
        })));
        assert!(FacetDef::planned("invalid", owner.clone(), FacetPlan::new(declarations)).is_err());
    }
    assert!(!activated.get());
    assert!(
        owner
            .incoming_state(
                StateSnapshot {
                    sequence: 0,
                    ops: vec![]
                },
                no_error_reporter()
            )
            .is_err()
    );
    assert!(InstanceContract::new(vec![]).is_err());
    assert!(
        InstanceContract::new(vec![
            ("same".into(), PreparedMemberKind::State),
            ("same".into(), PreparedMemberKind::Method),
        ])
        .is_err()
    );
    assert!(FacetDef::planned("", owner, FacetPlan::new(vec![])).is_err());
}

#[tokio::test]
async fn fallible_setup_cleans_partial_records_and_checked_generations_are_claim_once() {
    let disposed = Rc::new(Cell::new(false));
    let failed = FacetDef {
        id: "fallible".into(),
        setup: pi_chord::types::FacetSetup::new({
            let disposed = disposed.clone();
            move |env| {
                let disposed = disposed.clone();
                env.own(sync_disposal(move || {
                    disposed.set(true);
                    Ok(())
                }))?;
                Err(ChordError::Message("setup refused".into()))
            }
        }),
    };
    let error = create_facet_host(options(vec![failed]))
        .await
        .expect_err("setup fails explicitly");
    assert!(error.to_string().contains("setup refused"));
    assert!(disposed.get());
    let owner = scope();
    let input = owner
        .incoming_state(initial(1, "live"), no_error_reporter())
        .expect("live base");
    let facet = planned(
        "once",
        owner,
        vec![Declaration::State {
            slot: StateSlot(0),
            state: input.source(),
        }],
    );
    let host = create_facet_host(options(vec![facet.clone()]))
        .await
        .expect("first replay");
    assert!(
        create_facet_host(options(vec![facet.clone()]))
            .await
            .is_err()
    );
    assert!(
        create_facet_host(options(vec![facet.clone(), facet.clone()]))
            .await
            .is_err()
    );
    assert!(
        create_facet_host(options(vec![failing_setup(), facet]))
            .await
            .is_err()
    );
    input
        .accept(
            &StatePublication {
                sequence: 2,
                ops: vec![Op::Replace(text("still owned"))],
            },
            &background_context(),
        )
        .expect("neither replay nor abandonment steals a live owner");
    host.dispose().await.expect("dispose first owner");
}

#[tokio::test]
async fn earlier_setup_failure_retires_unattempted_checked_plans() {
    for cleanup_fails in [false, true] {
        let trace = Rc::new(RefCell::new(Vec::new()));
        let owner = scope();
        let input = owner
            .incoming_state(initial(8, "pending"), no_error_reporter())
            .expect("pending base");
        let pending = pending_cleanup_plan(owner, input.source(), trace.clone(), cleanup_fails);
        let ordinary_called = Rc::new(Cell::new(false));
        let untouched = FacetDef {
            id: "untouched".into(),
            setup: pi_chord::types::FacetSetup::new({
                let called = ordinary_called.clone();
                move |_| {
                    called.set(true);
                    Ok(())
                }
            }),
        };
        let error = create_facet_host(options(vec![failing_setup(), pending.clone(), untouched]))
            .await
            .expect_err("earlier setup fails");
        assert!(format!("{error:?}").contains("earlier setup refused"));
        assert_eq!(&*trace.borrow(), &["deactivate", "owned"]);
        assert!(!ordinary_called.get());
        assert_eq!(
            format!("{error:?}").contains("pending cleanup refused"),
            cleanup_fails
        );
        assert_eq!(
            format!("{error:?}").contains("pending deactivation refused"),
            cleanup_fails
        );
        assert!(
            input
                .accept(
                    &StatePublication {
                        sequence: 9,
                        ops: vec![]
                    },
                    &background_context(),
                )
                .is_err()
        );
        assert!(create_facet_host(options(vec![pending])).await.is_err());
        assert_eq!(&*trace.borrow(), &["deactivate", "owned"]);
    }
}

fn failing_setup() -> FacetDef {
    FacetDef {
        id: "first".into(),
        setup: pi_chord::types::FacetSetup::new(|_| {
            Err(ChordError::Message("earlier setup refused".into()))
        }),
    }
}

fn pending_cleanup_plan(
    owner: FacetScope,
    state: pi_chord::services::state::PublishedState,
    trace: Rc<RefCell<Vec<&'static str>>>,
    cleanup_fails: bool,
) -> FacetDef {
    planned(
        "pending",
        owner,
        vec![
            Declaration::State {
                slot: StateSlot(0),
                state,
            },
            Declaration::Own(sync_disposal({
                let trace = trace.clone();
                move || {
                    trace.borrow_mut().push("owned");
                    if cleanup_fails {
                        Err(ChordError::Message("pending cleanup refused".into()))
                    } else {
                        Ok(())
                    }
                }
            })),
            Declaration::Deactivate(Box::new({
                let trace = trace.clone();
                move || {
                    let trace = trace.clone();
                    boxed(async move {
                        trace.borrow_mut().push("deactivate");
                        if cleanup_fails {
                            Err(ChordError::Message("pending deactivation refused".into()))
                        } else {
                            Ok(())
                        }
                    })
                }
            })),
            Declaration::Activate(Box::new(move |_| {
                trace.borrow_mut().push("activated");
                boxed(async { Ok(()) })
            })),
        ],
    )
}

fn untouched_setup(called: Rc<Cell<bool>>) -> FacetDef {
    FacetDef {
        id: "untouched".into(),
        setup: pi_chord::types::FacetSetup::new(move |_| {
            called.set(true);
            Ok(())
        }),
    }
}

#[tokio::test]
async fn initial_identity_rejection_disposes_all_submitted_checked_plans() {
    for empty_id in [false, true] {
        for cleanup_fails in [false, true] {
            let trace = Rc::new(RefCell::new(Vec::new()));
            let mut facets = Vec::new();
            let mut inputs = Vec::new();
            for _ in 0..2 {
                let owner = scope();
                let input = owner
                    .incoming_state(initial(8, "pending"), no_error_reporter())
                    .expect("base");
                facets.push(pending_cleanup_plan(
                    owner,
                    input.source(),
                    trace.clone(),
                    cleanup_fails,
                ));
                inputs.push(input);
            }
            if empty_id {
                facets[0].id.clear();
            }
            let claimed = facets.clone();
            let called = Rc::new(Cell::new(false));
            facets.insert(0, untouched_setup(called.clone()));
            let error = create_facet_host(options(facets))
                .await
                .expect_err("invalid initial identities");
            assert!(format!("{error:?}").contains(if empty_id {
                "Facet ID must not be empty"
            } else {
                "Facet IDs must be unique"
            }));
            assert_eq!(
                format!("{error:?}").contains("pending cleanup refused"),
                cleanup_fails
            );
            assert_eq!(
                format!("{error:?}").contains("pending deactivation refused"),
                cleanup_fails
            );
            assert!(!called.get());
            assert_eq!(
                &*trace.borrow(),
                &["deactivate", "owned", "deactivate", "owned"]
            );
            for input in inputs {
                assert!(
                    input
                        .accept(
                            &StatePublication {
                                sequence: 9,
                                ops: vec![]
                            },
                            &background_context(),
                        )
                        .is_err()
                );
            }
            assert!(create_facet_host(options(claimed)).await.is_err());
            assert_eq!(trace.borrow().len(), 4);
        }
    }
}

#[tokio::test]
async fn reload_preflight_rejection_cleans_plans_and_respects_host_ownership() {
    for rejection in ["unknown", "duplicate", "empty", "disposed", "setup"] {
        for cleanup_fails in [false, true] {
            let live_scope = scope();
            let live_input = live_scope
                .incoming_state(initial(1, "live"), no_error_reporter())
                .expect("live base");
            let live = planned(
                "pending",
                live_scope,
                vec![Declaration::State {
                    slot: StateSlot(0),
                    state: live_input.source(),
                }],
            );
            let kernel = pi_chord::facets::host::FacetKernel::new(options(vec![live.clone()]))
                .await
                .expect("kernel");
            if rejection != "setup" {
                kernel.activate().await.expect("activation");
            }
            if rejection == "disposed" {
                kernel.dispose().await.expect("disposal");
            }
            let trace = Rc::new(RefCell::new(Vec::new()));
            let owner = scope();
            let input = owner
                .incoming_state(initial(8, "pending"), no_error_reporter())
                .expect("candidate base");
            let mut candidate =
                pending_cleanup_plan(owner, input.source(), trace.clone(), cleanup_fails);
            if rejection == "unknown" {
                candidate.id = "unknown".into();
            } else if rejection == "empty" {
                candidate.id.clear();
            }
            let called = Rc::new(Cell::new(false));
            let mut facets = vec![candidate.clone(), untouched_setup(called.clone())];
            if rejection == "duplicate" {
                let owner = scope();
                let second = owner
                    .incoming_state(initial(8, "second"), no_error_reporter())
                    .expect("second base");
                facets.push(pending_cleanup_plan(
                    owner,
                    second.source(),
                    trace.clone(),
                    cleanup_fails,
                ));
            }
            // A claimed clone belongs to the live record, not this rejected submission.
            if rejection != "setup" {
                facets.push(live.clone());
            }
            let error = kernel
                .reload(facets)
                .await
                .expect_err("preflight rejection");
            assert!(format!("{error:?}").contains(match rejection {
                "unknown" => "Facet unknown is not active",
                "duplicate" => "Reloaded facet IDs must be unique",
                "empty" => "Facet ID must not be empty",
                "disposed" => "cannot reload while dead",
                _ => "cannot reload while setup",
            }));
            assert_eq!(
                format!("{error:?}").contains("pending cleanup refused"),
                cleanup_fails
            );
            assert_eq!(
                format!("{error:?}").contains("pending deactivation refused"),
                cleanup_fails
            );
            assert!(!called.get());
            let expected = if rejection == "duplicate" { 4 } else { 2 };
            assert_eq!(trace.borrow().len(), expected);
            assert!(!trace.borrow().contains(&"activated"));
            assert!(
                input
                    .accept(
                        &StatePublication {
                            sequence: 9,
                            ops: vec![]
                        },
                        &background_context(),
                    )
                    .is_err()
            );
            assert!(kernel.reload(vec![candidate]).await.is_err());
            assert_eq!(trace.borrow().len(), expected);
            if rejection == "setup" {
                kernel
                    .activate()
                    .await
                    .expect("setup rejection preserves pending startup");
            }
            let retired = rejection == "disposed" || (cleanup_fails && rejection != "setup");
            assert_eq!(
                live_input
                    .accept(
                        &StatePublication {
                            sequence: 2,
                            ops: vec![]
                        },
                        &background_context(),
                    )
                    .is_err(),
                retired
            );
            if rejection == "disposed" {
                assert!(
                    kernel.activate().await.is_err(),
                    "cannot resurrect dead kernel"
                );
            }
            kernel.dispose().await.expect("dispose or already aborted");
        }
    }
}

#[tokio::test]
async fn reentrant_preflight_cleanup_cannot_abort_or_release_another_reload() {
    let host = create_facet_host(options(vec![planned("live", scope(), vec![])]))
        .await
        .expect("host");
    let release = Rc::new(tokio::sync::Notify::new());
    let waiting = planned(
        "unknown",
        scope(),
        vec![Declaration::Deactivate(Box::new({
            let release = release.clone();
            move || {
                let release = release.clone();
                boxed(async move {
                    release.notified().await;
                    Ok(())
                })
            }
        }))],
    );
    let operation = boxed({
        let host = host.clone();
        async move { host.reload(vec![waiting]).await }
    });
    let pending = pi_chord::future::drive_once(operation)
        .expect_err("preflight awaits asynchronous disposal");
    let trace = Rc::new(RefCell::new(Vec::new()));
    let owner = scope();
    let input = owner
        .incoming_state(initial(8, "reentrant"), no_error_reporter())
        .expect("base");
    let rejected = pending_cleanup_plan(owner, input.source(), trace.clone(), true);
    let error = host
        .reload(vec![rejected])
        .await
        .expect_err("already reloading");
    assert!(format!("{error:?}").contains("cannot reload while reloading"));
    assert!(format!("{error:?}").contains("pending cleanup refused"));
    assert!(format!("{error:?}").contains("pending deactivation refused"));
    assert_eq!(&*trace.borrow(), &["deactivate", "owned"]);
    assert!(
        input
            .accept(
                &StatePublication {
                    sequence: 9,
                    ops: vec![]
                },
                &background_context(),
            )
            .is_err()
    );
    assert!(
        host.dispose().await.is_err(),
        "first operation still owns phase"
    );
    release.notify_one();
    assert!(pending.await.is_err());
    host.reload(vec![planned("live", scope(), vec![])])
        .await
        .expect("isolated rejection did not abort host");
    host.dispose().await.expect("dispose");
}

#[tokio::test]
async fn failed_reload_cleans_unattempted_plans_and_preserves_old_graph_unless_cleanup_fails() {
    for cleanup_fails in [false, true] {
        let old_owner = scope();
        let old_input = old_owner
            .incoming_state(initial(3, "old"), no_error_reporter())
            .expect("old base");
        let old_runtime = Rc::new(RefCell::new(None));
        let output = service("pending.old");
        let views = Rc::new(RefCell::new(Vec::new()));
        let host = create_facet_host(options(vec![
            planned("first", scope(), vec![]),
            planned(
                "pending",
                old_owner,
                vec![
                    Declaration::Provide {
                        service: output.clone(),
                        implementation: state_implementation(old_input.source()),
                    },
                    Declaration::Activate(Box::new({
                        let runtime = old_runtime.clone();
                        move |active| {
                            *runtime.borrow_mut() = Some(active);
                            boxed(async { Ok(()) })
                        }
                    })),
                ],
            ),
            planned(
                "reader",
                scope(),
                vec![
                    Declaration::Use {
                        slot: UseSlot(0),
                        service: output,
                    },
                    Declaration::Activate(Box::new({
                        let views = views.clone();
                        move |runtime| {
                            views
                                .borrow_mut()
                                .push(runtime.service(UseSlot(0)).expect("old slot"));
                            boxed(async { Ok(()) })
                        }
                    })),
                ],
            ),
        ]))
        .await
        .expect("old graph");
        let next_owner = scope();
        let next_input = next_owner
            .incoming_state(initial(8, "pending"), no_error_reporter())
            .expect("candidate base");
        let trace = Rc::new(RefCell::new(Vec::new()));
        let pending = pending_cleanup_plan(
            next_owner,
            next_input.source(),
            trace.clone(),
            cleanup_fails,
        );
        let error = host
            .reload(vec![failing_setup(), pending.clone()])
            .await
            .expect_err("setup failed before second candidate");
        assert!(format!("{error:?}").contains("earlier setup refused"));
        assert_eq!(
            format!("{error:?}").contains("pending cleanup refused"),
            cleanup_fails
        );
        assert_eq!(
            format!("{error:?}").contains("pending deactivation refused"),
            cleanup_fails
        );
        assert_eq!(&*trace.borrow(), &["deactivate", "owned"]);
        assert!(
            next_input
                .accept(
                    &StatePublication {
                        sequence: 9,
                        ops: vec![]
                    },
                    &background_context(),
                )
                .is_err()
        );
        let update = old_input.accept(
            &StatePublication {
                sequence: 4,
                ops: vec![Op::Replace(text("still old"))],
            },
            &background_context(),
        );
        assert_eq!(update.is_err(), cleanup_fails);
        let view = views.borrow()[0].clone();
        if cleanup_fails {
            assert!(view.state("value").is_err());
        } else {
            assert_eq!(
                view.state("value")
                    .expect("live old view")
                    .value()
                    .expect("old value"),
                Some(text("still old"))
            );
            assert!(
                old_runtime
                    .borrow()
                    .as_ref()
                    .expect("old runtime")
                    .replicated_state(text("live"))
                    .is_ok()
            );
        }
        assert!(create_facet_host(options(vec![pending])).await.is_err());
        assert_eq!(&*trace.borrow(), &["deactivate", "owned"]);
        host.dispose().await.expect("dispose or already aborted");
    }
}

#[tokio::test]
async fn replay_failure_disposes_even_resources_declared_after_the_failed_operation() {
    let owner = scope();
    let input = owner
        .incoming_state(initial(2, "prepared"), no_error_reporter())
        .expect("valid base");
    let trace = Rc::new(RefCell::new(Vec::new()));
    let facet = planned(
        "faulted-before-replay",
        owner,
        vec![
            Declaration::Provide {
                service: service("faulted"),
                implementation: state_implementation(input.source()),
            },
            Declaration::Own(sync_disposal({
                let trace = trace.clone();
                move || {
                    trace.borrow_mut().push("owned");
                    Ok(())
                }
            })),
            Declaration::Deactivate(Box::new({
                let trace = trace.clone();
                move || {
                    trace.borrow_mut().push("deactivate");
                    boxed(async { Ok(()) })
                }
            })),
            Declaration::Activate(Box::new({
                let trace = trace.clone();
                move |_| {
                    trace.borrow_mut().push("activated");
                    boxed(async { Ok(()) })
                }
            })),
        ],
    );
    assert!(
        input
            .accept(
                &StatePublication {
                    sequence: 4,
                    ops: vec![]
                },
                &background_context()
            )
            .is_err()
    );
    assert!(create_facet_host(options(vec![facet])).await.is_err());
    assert_eq!(&*trace.borrow(), &["deactivate", "owned"]);
    assert!(
        input
            .accept(
                &StatePublication {
                    sequence: 3,
                    ops: vec![]
                },
                &background_context()
            )
            .is_err()
    );
}

#[tokio::test]
async fn reload_skips_staged_instances_retired_by_reentrant_observers() {
    let stream = local("reentrant.staged");
    let close_b: Rc<RefCell<Option<pi_chord::facets::preparation::InstanceLease>>> =
        Rc::new(RefCell::new(None));
    let inputs = Rc::new(RefCell::new(Vec::new()));
    let views = Rc::new(RefCell::new(Vec::new()));
    let provider = |populate: bool| {
        let mut declarations = vec![Declaration::ProvideMany {
            slot: SpawnerSlot(0),
            service: stream.clone(),
            contract: InstanceContract::new(vec![("value".into(), PreparedMemberKind::State)])
                .expect("state contract"),
        }];
        if populate {
            declarations.push(Declaration::Activate(Box::new({
                let close_b = close_b.clone();
                let inputs = inputs.clone();
                move |runtime| {
                    for key in ["A", "B", "C"] {
                        let input = runtime
                            .incoming_state(initial(10, key), no_error_reporter())
                            .expect("candidate incoming state");
                        let close = runtime
                            .spawn(SpawnerSlot(0), key, state_implementation(input.source()))
                            .expect("stage instance");
                        if key == "B" {
                            *close_b.borrow_mut() = Some(close);
                        }
                        inputs.borrow_mut().push(input);
                    }
                    boxed(async { Ok(()) })
                }
            })));
        }
        planned("provider", scope(), declarations)
    };
    let observer = planned(
        "observer",
        scope(),
        vec![Declaration::Observe {
            service: stream.clone(),
            handler: Rc::new({
                let views = views.clone();
                let close_b = close_b.clone();
                move |_, view, _| {
                    let value = view
                        .state("value")
                        .expect("observed state")
                        .value()
                        .expect("value");
                    if value == Some(text("A")) {
                        let close = close_b.borrow().as_ref().expect("staged B lease").clone();
                        close.close().expect("retire B during A installation");
                    }
                    views.borrow_mut().push(view);
                }
            }),
        }],
    );
    let host = create_facet_host(options(vec![provider(false), observer]))
        .await
        .expect("initial graph");
    host.reload(vec![provider(true)])
        .await
        .expect("reentrant retirement does not abort reload");
    assert_eq!(views.borrow().len(), 2);
    for (view, expected) in views.borrow().iter().zip(["A", "C"]) {
        assert_eq!(
            view.state("value")
                .expect("surviving instance")
                .value()
                .expect("value"),
            Some(text(expected))
        );
    }
    for (index, input) in inputs.borrow().iter().enumerate() {
        let update = input.accept(
            &StatePublication {
                sequence: 11,
                ops: vec![Op::Replace(text("updated"))],
            },
            &background_context(),
        );
        assert_eq!(update.is_err(), index == 1);
    }
    for view in views.borrow().iter() {
        assert_eq!(
            view.state("value")
                .expect("live instance")
                .value()
                .expect("updated value"),
            Some(text("updated"))
        );
    }
    close_b
        .borrow()
        .as_ref()
        .expect("old B close")
        .close()
        .expect("idempotent retirement");
    host.dispose().await.expect("dispose live host");
}

#[tokio::test]
async fn complete_vocabulary_uses_existing_lifecycle_and_exact_keyed_retirement() {
    let trace = Rc::new(RefCell::new(Vec::new()));
    let retained_runtime: Rc<RefCell<Option<FacetRuntime>>> = Rc::new(RefCell::new(None));
    let keyed_views = Rc::new(RefCell::new(Vec::new()));
    let owner = scope();
    let incoming = Rc::new(
        owner
            .incoming_state(initial(9, "setup"), no_error_reporter())
            .expect("base"),
    );
    let host_service = service("vocabulary.host");
    let output_service = service("vocabulary.output");
    let keyed_service = local("vocabulary.keyed");
    let host_provider = FacetDef {
        id: "host".into(),
        setup: pi_chord::types::FacetSetup::new({
            let host_service = host_service.clone();
            let trace = trace.clone();
            move |env| {
                env.provide(&host_service, method("host"))?;
                let trace = trace.clone();
                env.on_activate(Box::new(move |_| {
                    trace.borrow_mut().push("host active");
                    boxed(async { Ok(()) })
                }))?;
                Ok(())
            }
        }),
    };
    let facet = planned(
        "native",
        owner,
        vec![
            Declaration::Use {
                slot: UseSlot(3),
                service: host_service,
            },
            Declaration::LocalState {
                slot: StateSlot(1),
                initial: text("local setup"),
            },
            Declaration::State {
                slot: StateSlot(2),
                state: incoming.source(),
            },
            Declaration::Provide {
                service: output_service,
                implementation: state_implementation(incoming.source()),
            },
            Declaration::ProvideMany {
                slot: SpawnerSlot(4),
                service: keyed_service.clone(),
                contract: InstanceContract::new(vec![("value".into(), PreparedMemberKind::State)])
                    .expect("state shape"),
            },
            Declaration::Observe {
                service: keyed_service,
                handler: Rc::new({
                    let views = keyed_views.clone();
                    move |_, view, _| views.borrow_mut().push(view)
                }),
            },
            Declaration::Own(sync_disposal({
                let trace = trace.clone();
                move || {
                    trace.borrow_mut().push("owned setup");
                    Ok(())
                }
            })),
            Declaration::Deactivate(Box::new({
                let trace = trace.clone();
                move || {
                    trace.borrow_mut().push("deactivate");
                    boxed(async { Ok(()) })
                }
            })),
            Declaration::Activate(Box::new({
                let trace = trace.clone();
                let retained = retained_runtime.clone();
                let views = keyed_views.clone();
                move |runtime| {
                    *retained.borrow_mut() = Some(runtime.clone());
                    let trace = trace.clone();
                    let views = views.clone();
                    boxed(async move {
                        assert_eq!(
                            runtime
                                .service(UseSlot(3))?
                                .call("read", vec![], background_context())
                                .await?,
                            Some(text("host"))
                        );
                        assert!(runtime.service(UseSlot(99)).is_err());
                        assert!(runtime.state(StateSlot(99)).is_err());
                        assert_eq!(
                            runtime.state(StateSlot(1))?.value(),
                            Some(text("local setup"))
                        );
                        assert_eq!(runtime.state(StateSlot(2))?.value(), Some(text("setup")));
                        trace.borrow_mut().push("native active");
                        let state = runtime.replicated_state(text("runtime local"))?;
                        state.publish(&background_context())?;
                        runtime.own(sync_disposal({
                            let trace = trace.clone();
                            move || {
                                trace.borrow_mut().push("owned active");
                                Ok(())
                            }
                        }))?;
                        let first =
                            runtime.incoming_state(initial(20, "first"), no_error_reporter())?;
                        let close_first = runtime.spawn(
                            SpawnerSlot(4),
                            "same",
                            state_implementation(first.source()),
                        )?;
                        assert_eq!(
                            views.borrow()[0].state("value")?.value()?,
                            Some(text("first"))
                        );
                        assert!(
                            runtime
                                .spawn(SpawnerSlot(99), "unknown", method("bad"))
                                .is_err()
                        );
                        assert!(
                            runtime
                                .spawn(SpawnerSlot(4), "wrong", method("wrong shape"))
                                .is_err()
                        );
                        assert!(
                            runtime
                                .spawn(
                                    SpawnerSlot(4),
                                    "other",
                                    state_implementation(first.source())
                                )
                                .is_err()
                        );
                        close_first.close()?;
                        assert!(
                            first
                                .accept(
                                    &StatePublication {
                                        sequence: 21,
                                        ops: vec![Op::Replace(text("late"))]
                                    },
                                    &background_context()
                                )
                                .is_err()
                        );
                        let second =
                            runtime.incoming_state(initial(30, "second"), no_error_reporter())?;
                        runtime.spawn(
                            SpawnerSlot(4),
                            "same",
                            state_implementation(second.source()),
                        )?;
                        close_first.close()?;
                        second.accept(
                            &StatePublication {
                                sequence: 31,
                                ops: vec![Op::Replace(text("second update"))],
                            },
                            &background_context(),
                        )?;
                        assert_eq!(
                            views.borrow()[1].state("value")?.value()?,
                            Some(text("second update"))
                        );
                        assert!(views.borrow()[0].state("value").is_err());
                        Ok(())
                    })
                }
            })),
        ],
    );
    let host = create_facet_host(options(vec![facet, host_provider]))
        .await
        .expect("complete vocabulary activates");
    assert_eq!(&*trace.borrow(), &["host active", "native active"]);
    let runtime = retained_runtime
        .borrow()
        .as_ref()
        .expect("runtime retained")
        .clone();
    host.dispose().await.expect("dispose resources");
    assert_eq!(
        &*trace.borrow(),
        &[
            "host active",
            "native active",
            "owned active",
            "deactivate",
            "owned setup"
        ]
    );
    assert!(runtime.replicated_state(JsonValue::Null).is_err());
    assert!(
        runtime
            .incoming_state(initial(0, "late"), no_error_reporter())
            .is_err()
    );
    assert!(runtime.own(sync_disposal(|| Ok(()))).is_err());
    assert!(
        incoming
            .accept(
                &StatePublication {
                    sequence: 10,
                    ops: vec![Op::Replace(text("late"))]
                },
                &background_context()
            )
            .is_err()
    );
}

#[tokio::test]
async fn mixed_graph_cycles_and_activation_interleaving_use_one_coordinator() {
    let a = service("mixed.a");
    let b = service("mixed.b");
    let c = service("mixed.c");
    let builtin = |id: &'static str,
                   provide: Service,
                   require: Option<Service>,
                   trace: Rc<RefCell<Vec<&'static str>>>| FacetDef {
        id: id.into(),
        setup: pi_chord::types::FacetSetup::new(move |env| {
            env.provide(&provide, method(id))?;
            if let Some(require) = &require {
                env.use_service(require)?;
            }
            let trace = trace.clone();
            env.on_activate(Box::new(move |_| {
                trace.borrow_mut().push(id);
                boxed(async { Ok(()) })
            }))?;
            Ok(())
        }),
    };
    let trace = Rc::new(RefCell::new(Vec::new()));
    let native = |trace: Rc<RefCell<Vec<&'static str>>>| {
        planned(
            "native",
            scope(),
            vec![
                Declaration::Use {
                    slot: UseSlot(0),
                    service: a.clone(),
                },
                Declaration::Provide {
                    service: b.clone(),
                    implementation: method("native"),
                },
                Declaration::Activate(Box::new(move |_| {
                    trace.borrow_mut().push("native");
                    boxed(async { Ok(()) })
                })),
            ],
        )
    };
    let error = create_facet_host(options(vec![
        builtin("a", a.clone(), Some(c.clone()), trace.clone()),
        native(trace.clone()),
        builtin("c", c.clone(), Some(b.clone()), trace.clone()),
    ]))
    .await
    .expect_err("mixed cycle");
    assert!(error.to_string().contains("cycle"));
    assert!(trace.borrow().is_empty());
    let host = create_facet_host(options(vec![
        builtin("c", c, Some(b.clone()), trace.clone()),
        native(trace.clone()),
        builtin("a", a.clone(), None, trace.clone()),
    ]))
    .await
    .expect("acyclic mixed graph");
    assert_eq!(&*trace.borrow(), &["a", "native", "c"]);
    host.dispose().await.expect("dispose");
}

#[tokio::test]
async fn domain_grants_keep_objects_local_and_reject_raw_cross_domain_edges() {
    let domain = ExecutionDomain::isolated();
    let object = Rc::new(String::from("actual object"));
    let local_service = local("domain.object");
    let activations = Rc::new(Cell::new(0));
    let provider = |domain: ExecutionDomain| {
        let mut implementation = ServiceImplementation::new();
        implementation.domain_value("object", domain.clone(), object.clone());
        planned(
            "provider",
            FacetScope::new(domain),
            vec![
                Declaration::Provide {
                    service: local_service.clone(),
                    implementation,
                },
                Declaration::Activate(Box::new({
                    let activations = activations.clone();
                    move |_| {
                        activations.set(activations.get() + 1);
                        boxed(async { Ok(()) })
                    }
                })),
            ],
        )
    };
    let observed = Rc::new(Cell::new(false));
    let consumer = |domain: ExecutionDomain| {
        planned(
            "consumer",
            FacetScope::new(domain),
            vec![
                Declaration::Use {
                    slot: UseSlot(0),
                    service: local_service.clone(),
                },
                Declaration::Activate(Box::new({
                    let observed = observed.clone();
                    let object = object.clone();
                    move |runtime| {
                        let object = object.clone();
                        let observed = observed.clone();
                        boxed(async move {
                            let view = runtime.service(UseSlot(0))?;
                            assert!(view.with_value("object", |_| ()).is_err());
                            runtime.with_value(&view, "object", |value| {
                                assert!(std::ptr::eq(
                                    value.downcast_ref::<String>().expect("actual string"),
                                    object.as_ref()
                                ));
                            })?;
                            observed.set(true);
                            Ok(())
                        })
                    }
                })),
            ],
        )
    };
    let host = create_facet_host(options(vec![
        provider(domain.clone()),
        consumer(domain.clone()),
    ]))
    .await
    .expect("same domain retains actual object");
    assert!(observed.get());
    assert!(
        host.reload(vec![provider(ExecutionDomain::isolated())])
            .await
            .is_err()
    );
    assert_eq!(
        activations.get(),
        1,
        "replacement domain checked before activation"
    );
    host.dispose().await.expect("dispose");
    observed.set(false);
    let error = create_facet_host(options(vec![
        provider(domain),
        consumer(ExecutionDomain::isolated()),
    ]))
    .await
    .expect_err("different domains cannot share raw objects");
    assert!(error.to_string().contains("Unsupported local-value"));
    assert!(!observed.get());
}

#[tokio::test]
async fn keyed_observation_gets_same_domain_object_grants_before_activation_hooks() {
    let domain = ExecutionDomain::isolated();
    let keyed = local("domain.keyed");
    let object = Rc::new(String::from("keyed object"));
    let observed = Rc::new(Cell::new(false));
    let provider = planned(
        "keyed-provider",
        FacetScope::new(domain.clone()),
        vec![
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: keyed.clone(),
                contract: InstanceContract::new(vec![(
                    "object".into(),
                    PreparedMemberKind::LocalValue,
                )])
                .expect("object contract"),
            },
            Declaration::Activate(Box::new({
                let domain = domain.clone();
                let object = object.clone();
                move |runtime| {
                    let mut implementation = ServiceImplementation::new();
                    implementation.domain_value("object", domain.clone(), object.clone());
                    boxed(async move {
                        runtime.spawn(SpawnerSlot(0), "object", implementation)?;
                        Ok(())
                    })
                }
            })),
        ],
    );
    let consumer = planned(
        "keyed-observer",
        FacetScope::new(domain),
        vec![
            Declaration::Observe {
                service: keyed,
                handler: Rc::new({
                    let object = object.clone();
                    let observed = observed.clone();
                    move |runtime, view, _| {
                        runtime
                            .with_value(&view, "object", |value| {
                                assert!(std::ptr::eq(
                                    value.downcast_ref::<String>().expect("actual object"),
                                    object.as_ref()
                                ));
                            })
                            .expect("grant available during initial observation");
                        observed.set(true);
                    }
                }),
            },
            Declaration::Activate(Box::new({
                let observed = observed.clone();
                move |_| {
                    assert!(observed.get(), "initial observation precedes hooks");
                    boxed(async { Ok(()) })
                }
            })),
        ],
    );
    let host = create_facet_host(options(vec![consumer, provider]))
        .await
        .expect("same-domain keyed edge");
    assert!(observed.get());
    host.dispose().await.expect("dispose");
}

#[tokio::test]
async fn host_and_native_raw_object_edges_fail_in_both_directions() {
    let object_service = local("boundary.raw");
    let host_provider = FacetDef {
        id: "host-provider".into(),
        setup: pi_chord::types::FacetSetup::new({
            let service = object_service.clone();
            move |env| {
                let mut implementation = ServiceImplementation::new();
                implementation.value("object", Rc::new(String::from("host object")));
                env.provide(&service, implementation)?;
                Ok(())
            }
        }),
    };
    let native_consumer = planned(
        "native-consumer",
        scope(),
        vec![Declaration::Use {
            slot: UseSlot(0),
            service: object_service.clone(),
        }],
    );
    let error = create_facet_host(options(vec![host_provider, native_consumer]))
        .await
        .expect_err("host raw object cannot cross");
    assert!(error.to_string().contains("Unsupported local-value"));
    let domain = ExecutionDomain::isolated();
    let mut implementation = ServiceImplementation::new();
    implementation.domain_value(
        "object",
        domain.clone(),
        Rc::new(String::from("child object")),
    );
    let native_provider = planned(
        "native-provider",
        FacetScope::new(domain),
        vec![Declaration::Provide {
            service: object_service.clone(),
            implementation,
        }],
    );
    let host_consumer = FacetDef {
        id: "host-consumer".into(),
        setup: pi_chord::types::FacetSetup::new(move |env| {
            env.use_service(&object_service)?;
            Ok(())
        }),
    };
    let error = create_facet_host(options(vec![native_provider, host_consumer]))
        .await
        .expect_err("native raw object cannot cross");
    assert!(error.to_string().contains("Unsupported local-value"));
}

#[tokio::test]
async fn same_domain_candidate_object_reads_resolve_live_old_provider_identity() {
    let domain = ExecutionDomain::isolated();
    let object_service = local("staging.object");
    let reads = Rc::new(RefCell::new(Vec::new()));
    let attempted = Rc::new(Cell::new(0));
    let current_runtime = Rc::new(RefCell::new(None));
    let provider = |domain: ExecutionDomain, value: &'static str| {
        let mut implementation = ServiceImplementation::new();
        implementation.domain_value("object", domain.clone(), Rc::new(String::from(value)));
        planned(
            "provider",
            FacetScope::new(domain),
            vec![Declaration::Provide {
                service: object_service.clone(),
                implementation,
            }],
        )
    };
    let consumer = |domain: ExecutionDomain| {
        planned(
            "consumer",
            FacetScope::new(domain),
            vec![
                Declaration::Use {
                    slot: UseSlot(0),
                    service: object_service.clone(),
                },
                Declaration::Activate(Box::new({
                    let reads = reads.clone();
                    let attempted = attempted.clone();
                    let current = current_runtime.clone();
                    move |runtime| {
                        attempted.set(attempted.get() + 1);
                        let reads = reads.clone();
                        let current = current.clone();
                        boxed(async move {
                            let view = runtime.service(UseSlot(0))?;
                            let value = runtime.with_value(&view, "object", |value| {
                                value
                                    .downcast_ref::<String>()
                                    .expect("actual object")
                                    .clone()
                            })?;
                            reads.borrow_mut().push(value);
                            *current.borrow_mut() = Some(runtime);
                            Ok(())
                        })
                    }
                })),
            ],
        )
    };
    let host = create_facet_host(options(vec![
        consumer(domain.clone()),
        provider(domain.clone(), "old"),
    ]))
    .await
    .expect("initial same-domain graph");
    host.reload(vec![provider(domain.clone(), "new"), consumer(domain)])
        .await
        .expect("same-domain staging");
    assert_eq!(
        &*reads.borrow(),
        &["old", "old"],
        "candidate read the old object, not its candidate provision"
    );
    let runtime = current_runtime
        .borrow()
        .as_ref()
        .expect("active runtime")
        .clone();
    let view = runtime.service(UseSlot(0)).expect("active view");
    let value = runtime
        .with_value(&view, "object", |value| {
            value
                .downcast_ref::<String>()
                .expect("actual object")
                .clone()
        })
        .expect("same domain");
    assert_eq!(value, "new");
    let new_domain = ExecutionDomain::isolated();
    assert!(
        host.reload(vec![
            provider(new_domain.clone(), "foreign"),
            consumer(new_domain)
        ])
        .await
        .is_err()
    );
    assert_eq!(
        attempted.get(),
        2,
        "cross-domain live staging edge rejected before activation"
    );
    host.dispose().await.expect("dispose");
}

#[test]
fn incoming_publications_keep_original_sequence_batches_and_subscription_order() {
    let owner = scope();
    let base = JsonValue::Array(vec![text("base")]);
    let ingress = Rc::new(
        owner
            .incoming_state(
                StateSnapshot {
                    sequence: 41,
                    ops: vec![Op::Replace(base.clone())],
                },
                no_error_reporter(),
            )
            .expect("hydrate"),
    );
    let stream = service("incoming.order");
    let provider =
        RemoteServiceProvider::new(vec![singleton_definition(stream.clone())]).expect("provider");
    provider
        .provide(&stream, state_implementation(ingress.source()))
        .expect("provide");
    let updates = Rc::new(RefCell::new(Vec::new()));
    let subscription = provider
        .subscribe(
            &stream.id,
            ServiceMode::Singleton,
            Rc::new({
                let updates = updates.clone();
                move |update, _| updates.borrow_mut().push(update.clone())
            }),
        )
        .expect("snapshot");
    assert!(matches!(&subscription.snapshot.instances[0].members[0],
        ServiceMemberSnapshot::State { sequence: 41, ops, .. } if *ops == vec![Op::Replace(base)]));
    let batch = vec![Op::Splice {
        path: vec![],
        index: 0,
        remove: 1,
        items: vec![text("next")],
    }];
    ingress
        .accept(
            &StatePublication {
                sequence: 42,
                ops: batch.clone(),
            },
            &background_context(),
        )
        .expect("next");
    assert!(updates.borrow().is_empty());
    (subscription.activate)().expect("buffer activation");
    assert!(
        matches!(&updates.borrow()[0], ServiceProviderUpdate::State { sequence: 42, ops, .. } if *ops == batch)
    );
    let late = provider
        .subscribe(&stream.id, ServiceMode::Singleton, Rc::new(|_, _| {}))
        .expect("late base");
    assert!(matches!(&late.snapshot.instances[0].members[0],
        ServiceMemberSnapshot::State { sequence: 42, ops, .. } if *ops == vec![Op::Replace(JsonValue::Array(vec![text("next")]))]));
    assert_eq!(
        updates.borrow().len(),
        1,
        "host snapshotting does not invent publications"
    );

    let retained = ingress.source();
    let read_during_delivery = Rc::new(Cell::new(false));
    let unsubscribe = retained
        .subscribe(Rc::new({
            let source = retained.clone();
            let read = read_during_delivery.clone();
            let ingress = ingress.clone();
            let updates = updates.clone();
            move |value, context, delivery| {
                assert_eq!(source.value().as_ref(), Some(value));
                assert!(matches!(updates.borrow().last(), Some(ServiceProviderUpdate::State { sequence, .. }) if *sequence == delivery.sequence));
                if delivery.kind == pi_chord::types::ReplicatedStateDeliveryKind::Update {
                    assert!(ingress.accept(&StatePublication {
                        sequence: delivery.sequence + 1,
                        ops: vec![Op::Replace(text("recursive"))],
                    }, context).is_err());
                }
                read.set(true);
            }
        }))
        .expect("reentrant reads do not borrow-lock listeners");
    assert!(read_during_delivery.get());
    read_during_delivery.set(false);
    ingress
        .accept(
            &StatePublication {
                sequence: 43,
                ops: vec![Op::Splice {
                    path: vec![],
                    index: 0,
                    remove: 1,
                    items: vec![text("latest")],
                }],
            },
            &background_context(),
        )
        .expect("listeners may read during update");
    assert!(read_during_delivery.get());
    unsubscribe();
    assert!(
        ingress
            .accept(
                &StatePublication {
                    sequence: 45,
                    ops: vec![Op::Replace(text("gap"))]
                },
                &background_context()
            )
            .is_err()
    );
    assert_eq!(retained.value(), None);
    assert!(
        provider
            .subscribe(&stream.id, ServiceMode::Singleton, Rc::new(|_, _| {}))
            .is_err()
    );
    assert!(
        ingress
            .accept(
                &StatePublication {
                    sequence: 44,
                    ops: batch
                },
                &background_context()
            )
            .is_err()
    );
    assert_eq!(updates.borrow().len(), 2);
    provider.dispose().expect("dispose");
}

#[test]
fn malformed_and_overflowing_incoming_updates_never_publish_or_panic() {
    let owner = scope();
    let ingress = owner
        .incoming_state(initial(3, "string"), no_error_reporter())
        .expect("base");
    assert!(
        ingress
            .accept(
                &StatePublication {
                    sequence: 4,
                    ops: vec![Op::Set {
                        path: vec![Seg::Key("invalid".into())],
                        value: text("bad")
                    }],
                },
                &background_context()
            )
            .is_err()
    );
    assert_eq!(ingress.source().value(), Some(text("string")));
    ingress
        .accept(
            &StatePublication {
                sequence: 4,
                ops: vec![Op::Replace(text("valid"))],
            },
            &background_context(),
        )
        .expect("malformed ops did not advance");
    assert!(
        ingress
            .accept(
                &StatePublication {
                    sequence: 4,
                    ops: vec![]
                },
                &background_context()
            )
            .is_err()
    );
    assert_eq!(
        ingress.source().value(),
        None,
        "duplicate sequence faults the stream"
    );
    let max = owner
        .incoming_state(initial(u64::MAX, "last"), no_error_reporter())
        .expect("max base");
    assert!(
        max.accept(
            &StatePublication {
                sequence: 0,
                ops: vec![Op::Replace(text("wrapped"))]
            },
            &background_context()
        )
        .is_err()
    );
    assert_eq!(max.source().value(), None);
}

#[tokio::test]
async fn staged_candidates_read_live_old_providers_and_retained_sources_do_not_retarget() {
    let output = local("staging.output");
    let trace = Rc::new(RefCell::new(Vec::new()));
    let facades = Rc::new(RefCell::new(Vec::new()));
    let owner = scope();
    let first = Rc::new(
        owner
            .incoming_state(initial(5, "old"), no_error_reporter())
            .expect("old base"),
    );
    let provider = |owner: FacetScope, source, fail: bool| {
        planned(
            "provider",
            owner,
            vec![
                Declaration::Provide {
                    service: output.clone(),
                    implementation: state_implementation(source),
                },
                Declaration::Deactivate(Box::new({
                    let trace = trace.clone();
                    move || {
                        trace.borrow_mut().push("provider retired");
                        boxed(async { Ok(()) })
                    }
                })),
                Declaration::Activate(Box::new(move |_| {
                    boxed(async move {
                        if fail {
                            Err(ChordError::Message("candidate failed".into()))
                        } else {
                            Ok(())
                        }
                    })
                })),
            ],
        )
    };
    let consumer = |expected: &'static str| {
        planned(
            "consumer",
            scope(),
            vec![
                Declaration::Use {
                    slot: UseSlot(0),
                    service: output.clone(),
                },
                Declaration::Activate(Box::new({
                    let views = facades.clone();
                    move |runtime| {
                        let views = views.clone();
                        boxed(async move {
                            let view = runtime.service(UseSlot(0))?;
                            assert_eq!(view.state("value")?.value()?, Some(text(expected)));
                            views.borrow_mut().push(view);
                            Ok(())
                        })
                    }
                })),
                Declaration::Deactivate(Box::new({
                    let trace = trace.clone();
                    move || {
                        trace.borrow_mut().push("consumer retired");
                        boxed(async { Ok(()) })
                    }
                })),
            ],
        )
    };
    let reader_view = Rc::new(RefCell::new(None));
    let reader = FacetDef {
        id: "unchanged-reader".into(),
        setup: pi_chord::types::FacetSetup::new({
            let output = output.clone();
            let view = reader_view.clone();
            move |env| {
                *view.borrow_mut() = Some(env.use_service(&output)?);
                Ok(())
            }
        }),
    };
    let host = create_facet_host(options(vec![
        provider(owner, first.source(), false),
        consumer("old"),
        reader,
    ]))
    .await
    .expect("initial");
    let retained = reader_view
        .borrow()
        .as_ref()
        .expect("unchanged reader")
        .state("value")
        .expect("retain direct source");
    let failed_owner = scope();
    let failed = failed_owner
        .incoming_state(initial(20, "failed"), no_error_reporter())
        .expect("failed candidate source");
    assert!(
        host.reload(vec![provider(failed_owner, failed.source(), true)])
            .await
            .is_err()
    );
    assert_eq!(
        facades.borrow()[0]
            .state("value")
            .expect("old view")
            .value()
            .expect("old value"),
        Some(text("old"))
    );
    assert!(
        failed
            .accept(
                &StatePublication {
                    sequence: 21,
                    ops: vec![Op::Replace(text("late"))]
                },
                &background_context()
            )
            .is_err()
    );
    trace.borrow_mut().clear();
    let next_owner = scope();
    let next = next_owner
        .incoming_state(initial(50, "new"), no_error_reporter())
        .expect("new source");
    host.reload(vec![
        provider(next_owner, next.source(), false),
        consumer("old"),
    ])
    .await
    .expect("candidate reads old before cutover");
    assert_eq!(&*trace.borrow(), &["consumer retired", "provider retired"]);
    assert_eq!(
        retained.value().expect("retained source"),
        Some(text("old"))
    );
    assert_eq!(
        facades.borrow()[1]
            .state("value")
            .expect("stable view")
            .value()
            .expect("new value"),
        Some(text("new"))
    );
    assert!(
        first
            .accept(
                &StatePublication {
                    sequence: 6,
                    ops: vec![Op::Replace(text("late old"))]
                },
                &background_context()
            )
            .is_err()
    );
    next.accept(
        &StatePublication {
            sequence: 51,
            ops: vec![Op::Replace(text("new update"))],
        },
        &background_context(),
    )
    .expect("new producer");
    assert_eq!(
        retained.value().expect("retained old source"),
        Some(text("old"))
    );
    host.dispose().await.expect("dispose");
}

#[tokio::test]
async fn retained_facade_members_follow_replacement_but_direct_sources_do_not() {
    use pi_chord::consumer::{RemoteServiceBindingOptions, create_remote_service_binding};
    use pi_chord::services::loopback::create_loopback_service_transport;
    use pi_chord::types::ReplicatedStateDeliveryKind::{Hydrate, Update};

    let stream = service("retention.remote");
    let errors = Rc::new(RefCell::new(Vec::new()));
    let report_error: pi_chord::handle::ErrorReporter = Rc::new({
        let errors = errors.clone();
        move |error| errors.borrow_mut().push(error.to_string())
    });
    let old = Rc::new(
        scope()
            .incoming_state(initial(70, "old"), report_error.clone())
            .expect("old base"),
    );
    let provider =
        RemoteServiceProvider::new(vec![singleton_definition(stream.clone())]).expect("provider");
    let mut implementation = state_implementation(old.source());
    implementation.method(
        "update",
        sync_method({
            let old = old.clone();
            move |_, context| {
                old.accept(
                    &StatePublication {
                        sequence: 71,
                        ops: vec![Op::Replace(text("updated"))],
                    },
                    context,
                )?;
                Ok(None)
            }
        }),
    );
    provider.provide(&stream, implementation).expect("provide");
    let direct = ServiceSlot::new(&stream.id);
    direct.bind(ServiceTarget::Local(
        provider
            .use_service(&stream)
            .expect("source implementation"),
    ));
    let direct_member = direct
        .view(allow_access())
        .state("value")
        .expect("direct source");
    let binding = create_remote_service_binding(RemoteServiceBindingOptions {
        services: vec![stream.clone()],
        transport: create_loopback_service_transport(&provider),
        bound: true,
        on_error: report_error.clone(),
        assert_access: None,
    })
    .expect("binding");
    let view = binding.use_service(&stream).expect("facade");
    let facade_member = view.state("value").expect("retain facade slot");
    binding
        .ready(background_context())
        .await
        .expect("snapshot ready");
    assert!(errors.borrow().is_empty(), "{:?}", errors.borrow());
    assert_eq!(
        facade_member.value().expect("initial facade snapshot"),
        Some(text("old")),
        "readiness must install the acquired service's base before its update"
    );
    assert_eq!(
        direct_member.value().expect("initial direct source"),
        Some(text("old"))
    );
    let deliveries = Rc::new(RefCell::new(Vec::new()));
    let stop = facade_member
        .subscribe(Rc::new({
            let deliveries = deliveries.clone();
            move |value, _, delivery| {
                deliveries
                    .borrow_mut()
                    .push((delivery.kind, delivery.sequence, value.clone()));
            }
        }))
        .expect("retain facade subscription");
    assert_eq!(&*deliveries.borrow(), &[(Hydrate, 70, text("old"))]);
    view.call("update", vec![], background_context())
        .await
        .expect("causal publication");
    assert!(errors.borrow().is_empty(), "{:?}", errors.borrow());
    assert_eq!(
        &*deliveries.borrow(),
        &[(Hydrate, 70, text("old")), (Update, 71, text("updated"))],
        "the original producer revision must arrive before the method reply"
    );
    assert_eq!(
        facade_member.value().expect("applied before method reply"),
        Some(text("updated"))
    );
    let new = scope()
        .incoming_state(initial(90, "new"), report_error)
        .expect("new base");
    let mut replacement = state_implementation(new.source());
    replacement.method("update", sync_method(|_, _| Ok(None)));
    provider.replace(&stream, replacement).expect("replacement");
    assert!(errors.borrow().is_empty(), "{:?}", errors.borrow());
    assert_eq!(
        facade_member.value().expect("same facade slot"),
        Some(text("new"))
    );
    assert_eq!(
        direct_member.value().expect("same source object"),
        Some(text("updated"))
    );
    new.accept(
        &StatePublication {
            sequence: 91,
            ops: vec![Op::Replace(text("latest"))],
        },
        &background_context(),
    )
    .expect("new input");
    assert!(errors.borrow().is_empty(), "{:?}", errors.borrow());
    assert_eq!(
        &*deliveries.borrow(),
        &[
            (Hydrate, 70, text("old")),
            (Update, 71, text("updated")),
            (Hydrate, 90, text("new")),
            (Update, 91, text("latest")),
        ],
        "the retained facade subscription follows replacement without renumbering"
    );
    assert_eq!(
        facade_member.value().expect("new publication"),
        Some(text("latest"))
    );
    assert_eq!(
        direct_member.value().expect("old source"),
        Some(text("updated"))
    );
    stop();
    binding
        .dispose(background_context())
        .await
        .expect("binding disposal");
    provider.dispose().expect("provider disposal");
}

#[tokio::test]
async fn partial_bundle_replacement_retires_only_the_replaced_facet_scope() {
    let domain = ExecutionDomain::isolated();
    let one_scope = FacetScope::new(domain.clone());
    let two_scope = FacetScope::new(domain.clone());
    let one = one_scope
        .incoming_state(initial(1, "one"), no_error_reporter())
        .expect("one");
    let two = two_scope
        .incoming_state(initial(8, "two"), no_error_reporter())
        .expect("two");
    let one_service = service("bundle.one");
    let two_service = service("bundle.two");
    let provider = |id: &str, owner, service, state| {
        planned(
            id,
            owner,
            vec![Declaration::Provide {
                service,
                implementation: state_implementation(state),
            }],
        )
    };
    let host = create_facet_host(options(vec![
        provider("one", one_scope, one_service.clone(), one.source()),
        provider("two", two_scope, two_service, two.source()),
    ]))
    .await
    .expect("shared domain, independent facet owners");
    let next_scope = FacetScope::new(domain);
    let next = next_scope
        .incoming_state(initial(3, "new one"), no_error_reporter())
        .expect("replacement");
    host.reload(vec![provider(
        "one",
        next_scope,
        one_service,
        next.source(),
    )])
    .await
    .expect("partial replacement");
    assert!(
        one.accept(
            &StatePublication {
                sequence: 2,
                ops: vec![Op::Replace(text("late"))]
            },
            &background_context()
        )
        .is_err()
    );
    two.accept(
        &StatePublication {
            sequence: 9,
            ops: vec![Op::Replace(text("still live"))],
        },
        &background_context(),
    )
    .expect("unchanged sibling remains live");
    assert_eq!(two.source().value(), Some(text("still live")));
    host.dispose().await.expect("dispose");
    assert!(
        two.accept(
            &StatePublication {
                sequence: 10,
                ops: vec![]
            },
            &background_context()
        )
        .is_err()
    );
}

#[tokio::test]
async fn faulted_staged_keyed_state_preserves_live_old_instances_before_cutover() {
    let keyed = local("staged.keyed");
    let seen = Rc::new(RefCell::new(Vec::new()));
    let consumer = planned(
        "observer",
        scope(),
        vec![Declaration::Observe {
            service: keyed.clone(),
            handler: Rc::new({
                let seen = seen.clone();
                move |_, view, _| seen.borrow_mut().push(view)
            }),
        }],
    );
    let provider =
        |owner: FacetScope, input: Rc<pi_chord::services::state::IncomingState>, fault: bool| {
            planned(
                "provider",
                owner,
                vec![
                    Declaration::ProvideMany {
                        slot: SpawnerSlot(0),
                        service: keyed.clone(),
                        contract: InstanceContract::new(vec![(
                            "value".into(),
                            PreparedMemberKind::State,
                        )])
                        .expect("shape"),
                    },
                    Declaration::Activate(Box::new(move |runtime| {
                        let input = input.clone();
                        boxed(async move {
                            runtime.spawn(
                                SpawnerSlot(0),
                                "same",
                                state_implementation(input.source()),
                            )?;
                            if fault {
                                assert!(
                                    input
                                        .accept(
                                            &StatePublication {
                                                sequence: 99,
                                                ops: vec![]
                                            },
                                            &background_context()
                                        )
                                        .is_err()
                                );
                            }
                            Ok(())
                        })
                    })),
                ],
            )
        };
    let first_scope = scope();
    let first = Rc::new(
        first_scope
            .incoming_state(initial(1, "old"), no_error_reporter())
            .expect("old source"),
    );
    let host = create_facet_host(options(vec![
        provider(first_scope, first.clone(), false),
        consumer,
    ]))
    .await
    .expect("initial");
    assert_eq!(seen.borrow().len(), 1);
    let bad_scope = scope();
    let bad = Rc::new(
        bad_scope
            .incoming_state(initial(10, "bad"), no_error_reporter())
            .expect("bad candidate base"),
    );
    assert!(
        host.reload(vec![provider(bad_scope, bad.clone(), true)])
            .await
            .is_err()
    );
    assert_eq!(
        seen.borrow().len(),
        1,
        "candidate did not install or close live instances"
    );
    first
        .accept(
            &StatePublication {
                sequence: 2,
                ops: vec![Op::Replace(text("old remains live"))],
            },
            &background_context(),
        )
        .expect("old producer remains active");
    assert_eq!(
        seen.borrow()[0]
            .state("value")
            .expect("old view")
            .value()
            .expect("old value"),
        Some(text("old remains live"))
    );
    let next_scope = scope();
    let next = Rc::new(
        next_scope
            .incoming_state(initial(30, "new"), no_error_reporter())
            .expect("new base"),
    );
    host.reload(vec![provider(next_scope, next, false)])
        .await
        .expect("valid keyed cutover");
    assert_eq!(seen.borrow().len(), 2);
    assert!(
        seen.borrow()[0].state("value").is_err(),
        "old observation is cancelled"
    );
    assert_eq!(
        seen.borrow()[1]
            .state("value")
            .expect("new view")
            .value()
            .expect("new value"),
        Some(text("new"))
    );
    assert!(
        first
            .accept(
                &StatePublication {
                    sequence: 3,
                    ops: vec![]
                },
                &background_context()
            )
            .is_err()
    );
    host.dispose().await.expect("dispose");
}

#[test]
fn unavailable_state_is_rejected_before_replacement_or_spawn_events() {
    use pi_chord::services::provider::ServiceProviderDefinition;

    let singleton = service("snapshot.singleton");
    let keyed = service("snapshot.keyed");
    let provider = RemoteServiceProvider::new(vec![
        singleton_definition(singleton.clone()),
        ServiceProviderDefinition {
            service: keyed.clone(),
            mode: ServiceMode::Keyed,
        },
    ])
    .expect("provider");
    let old = scope()
        .incoming_state(initial(3, "live"), no_error_reporter())
        .expect("old base");
    provider
        .provide(&singleton, state_implementation(old.source()))
        .expect("provide old");
    let updates = Rc::new(RefCell::new(Vec::new()));
    let listener: pi_chord::types::ServiceProviderListener = Rc::new({
        let updates = updates.clone();
        move |update, _| updates.borrow_mut().push(update.clone())
    });
    let singleton_subscription = provider
        .subscribe(&singleton.id, ServiceMode::Singleton, listener.clone())
        .expect("singleton");
    let keyed_subscription = provider
        .subscribe(&keyed.id, ServiceMode::Keyed, listener)
        .expect("keyed");
    (singleton_subscription.activate)().expect("activate");
    (keyed_subscription.activate)().expect("activate");
    let bad = scope()
        .incoming_state(initial(5, "bad"), no_error_reporter())
        .expect("initial");
    assert!(
        bad.accept(
            &StatePublication {
                sequence: 7,
                ops: vec![]
            },
            &background_context()
        )
        .is_err()
    );
    assert!(
        provider
            .replace(&singleton, state_implementation(bad.source()))
            .is_err()
    );
    assert!(
        provider
            .spawn(&keyed, "key", state_implementation(bad.source()))
            .is_err()
    );
    assert!(
        updates.borrow().is_empty(),
        "no structural events for invalid sources"
    );
    let snapshot = provider
        .subscribe(&singleton.id, ServiceMode::Singleton, Rc::new(|_, _| {}))
        .expect("old remains");
    assert!(matches!(
        &snapshot.snapshot.instances[0].members[0],
        ServiceMemberSnapshot::State { sequence: 3, .. }
    ));
    let close = provider
        .spawn(&keyed, "key", state_implementation(old.source()))
        .expect("key not occupied by failed spawn");
    close().expect("close");
    provider.dispose().expect("dispose");
}

#[test]
fn ordinary_host_reads_cannot_dereference_domain_bindings() {
    let slot = ServiceSlot::new("domain.binding");
    let mut implementation = ServiceImplementation::new();
    implementation.domain_value("opaque", ExecutionDomain::isolated(), Rc::new(7_u64));
    slot.bind(ServiceTarget::Local(Rc::new(implementation)));
    assert!(
        slot.view(allow_access())
            .with_value("opaque", |_| ())
            .is_err()
    );
}

#[tokio::test]
async fn cutover_retires_attached_scopes_and_fences_handles_before_teardown_drains() {
    let domain = ExecutionDomain::isolated();
    let base_service = service("cutover.base");
    let provider_service = service("cutover.provider");
    let keyed_service = local("cutover.keyed");
    let sibling_service = service("cutover.sibling");

    let base_facet = FacetDef {
        id: "base".into(),
        setup: pi_chord::types::FacetSetup::new({
            let base_service = base_service.clone();
            let keyed_service = keyed_service.clone();
            move |env| {
                let mut implementation = method("base");
                implementation.state("value", env.replicated_state(text("base-state"))?);
                env.provide(&base_service, implementation)?;
                let spawner = env.provide_many(&keyed_service)?;
                env.on_activate(Box::new(move |_| {
                    let spawner = Rc::clone(&spawner);
                    boxed(async move {
                        spawner.spawn("item", method("keyed-item"))?;
                        Ok(())
                    })
                }))?;
                Ok(())
            }
        }),
    };

    let provider_v1_scope = FacetScope::new(domain.clone());
    let provider_v1_signal = provider_v1_scope.retirement_signal();
    let provider_v1_input = provider_v1_scope
        .incoming_state(initial(1, "p1"), no_error_reporter())
        .expect("p1 base");
    let provider_v1_weak: Rc<RefCell<Option<WeakFacetRuntime>>> = Rc::new(RefCell::new(None));
    let provider_v1_view: Rc<RefCell<Option<pi_chord::handle::ServiceView>>> =
        Rc::new(RefCell::new(None));
    let provider_v1_state: Rc<RefCell<Option<pi_chord::handle::StateMemberView>>> =
        Rc::new(RefCell::new(None));
    let provider_v1_disposed = Rc::new(Cell::new(false));
    let provider_v1 = planned(
        "provider",
        provider_v1_scope.clone(),
        vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: base_service.clone(),
            },
            Declaration::Provide {
                service: provider_service.clone(),
                implementation: state_implementation(provider_v1_input.source()),
            },
            Declaration::Deactivate(Box::new({
                let provider_v1_disposed = Rc::clone(&provider_v1_disposed);
                move || {
                    provider_v1_disposed.set(true);
                    boxed(async { Ok(()) })
                }
            })),
            Declaration::Activate(Box::new({
                let provider_v1_weak = Rc::clone(&provider_v1_weak);
                let provider_v1_view = Rc::clone(&provider_v1_view);
                let provider_v1_state = Rc::clone(&provider_v1_state);
                move |runtime| {
                    *provider_v1_weak.borrow_mut() = Some(runtime.downgrade());
                    let view = runtime.service(UseSlot(0)).expect("base view");
                    let state = view.state("value").expect("base state view");
                    *provider_v1_view.borrow_mut() = Some(view);
                    *provider_v1_state.borrow_mut() = Some(state);
                    boxed(async { Ok(()) })
                }
            })),
        ],
    );

    let consumer_v1_scope = FacetScope::new(domain.clone());
    let consumer_v1_signal = consumer_v1_scope.retirement_signal();
    let consumer_v1_view: Rc<RefCell<Option<pi_chord::handle::ServiceView>>> =
        Rc::new(RefCell::new(None));
    let consumer_v1_observed: Rc<RefCell<Option<pi_chord::handle::ServiceView>>> =
        Rc::new(RefCell::new(None));
    let release_teardown = Rc::new(tokio::sync::Notify::new());
    let teardown_entered = Rc::new(Cell::new(false));
    let consumer_v1 = planned(
        "consumer",
        consumer_v1_scope.clone(),
        vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: provider_service.clone(),
            },
            Declaration::Observe {
                service: keyed_service.clone(),
                handler: Rc::new({
                    let consumer_v1_observed = Rc::clone(&consumer_v1_observed);
                    move |_, view, _| {
                        *consumer_v1_observed.borrow_mut() = Some(view);
                    }
                }),
            },
            Declaration::Deactivate(Box::new({
                let release_teardown = Rc::clone(&release_teardown);
                let teardown_entered = Rc::clone(&teardown_entered);
                move || {
                    let release_teardown = Rc::clone(&release_teardown);
                    let teardown_entered = Rc::clone(&teardown_entered);
                    boxed(async move {
                        teardown_entered.set(true);
                        release_teardown.notified().await;
                        Ok(())
                    })
                }
            })),
            Declaration::Activate(Box::new({
                let consumer_v1_view = Rc::clone(&consumer_v1_view);
                move |runtime| {
                    *consumer_v1_view.borrow_mut() =
                        Some(runtime.service(UseSlot(0)).expect("provider view"));
                    boxed(async { Ok(()) })
                }
            })),
        ],
    );

    let sibling_scope = FacetScope::new(domain.clone());
    let sibling_signal = sibling_scope.retirement_signal();
    let sibling_input = sibling_scope
        .incoming_state(initial(5, "sib"), no_error_reporter())
        .expect("sibling base");
    let sibling_view: Rc<RefCell<Option<pi_chord::handle::ServiceView>>> =
        Rc::new(RefCell::new(None));
    let sibling = planned(
        "sibling",
        sibling_scope.clone(),
        vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: base_service.clone(),
            },
            Declaration::Provide {
                service: sibling_service,
                implementation: state_implementation(sibling_input.source()),
            },
            Declaration::Activate(Box::new({
                let sibling_view = Rc::clone(&sibling_view);
                move |runtime| {
                    *sibling_view.borrow_mut() =
                        Some(runtime.service(UseSlot(0)).expect("sibling base view"));
                    boxed(async { Ok(()) })
                }
            })),
        ],
    );

    let host = create_facet_host(options(vec![base_facet, consumer_v1, provider_v1, sibling]))
        .await
        .expect("initial host");

    let provider_v2_scope = FacetScope::new(domain.clone());
    let provider_v2_input = provider_v2_scope
        .incoming_state(initial(10, "p2"), no_error_reporter())
        .expect("p2 base");
    let provider_v2 = planned(
        "provider",
        provider_v2_scope,
        vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: base_service,
            },
            Declaration::Provide {
                service: provider_service.clone(),
                implementation: state_implementation(provider_v2_input.source()),
            },
        ],
    );
    let consumer_v2 = planned(
        "consumer",
        FacetScope::new(domain),
        vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: provider_service,
            },
            Declaration::Observe {
                service: keyed_service,
                handler: Rc::new(|_, _, _| {}),
            },
        ],
    );

    let provider_wait = provider_v1_signal.wait();
    let reload = boxed({
        let host = host.clone();
        async move { host.reload(vec![provider_v2, consumer_v2]).await }
    });
    let pending_reload = pi_chord::future::drive_once(reload)
        .expect_err("reload parks while consumer_v1 awaits teardown");
    assert!(teardown_entered.get());
    assert!(
        !provider_v1_disposed.get(),
        "provider_v1 has not started disposing yet"
    );

    // Cutover already retired both replaced scopes and fenced every access path.
    assert!(provider_v1_scope.is_retired());
    assert!(consumer_v1_scope.is_retired());
    assert!(provider_v1_signal.aborted());
    assert!(consumer_v1_signal.aborted());
    assert!(
        pi_chord::future::drive_once(boxed(provider_wait)).is_ok(),
        "retirement signal resolves immediately at cutover"
    );

    let old_provider_view = provider_v1_view
        .borrow()
        .as_ref()
        .expect("provider_v1 view")
        .clone();
    let error = old_provider_view
        .call("read", vec![], background_context())
        .await
        .expect_err("retired provider scope fences singleton view immediately");
    assert!(error.to_string().contains("retired"));

    let error = provider_v1_state
        .borrow()
        .as_ref()
        .expect("provider_v1 state view")
        .value()
        .expect_err("retired provider scope fences state view immediately");
    assert!(error.to_string().contains("retired"));

    let old_consumer_view = consumer_v1_view
        .borrow()
        .as_ref()
        .expect("consumer_v1 view")
        .clone();
    assert!(
        old_consumer_view
            .state("value")
            .expect_err("retired consumer scope fences singleton view")
            .to_string()
            .contains("retired")
    );
    let old_observed = consumer_v1_observed
        .borrow()
        .as_ref()
        .expect("consumer_v1 observed view")
        .clone();
    assert!(
        old_observed
            .call("read", vec![], background_context())
            .await
            .expect_err("retired consumer scope fences keyed observation view")
            .to_string()
            .contains("retired")
    );

    let weak = provider_v1_weak
        .borrow()
        .as_ref()
        .expect("provider_v1 weak runtime")
        .clone();
    let upgraded = weak
        .upgrade()
        .expect("provider_v1 runtime stays installed until its dispose begins");
    assert!(
        upgraded
            .service(UseSlot(0))
            .expect_err("retired scope fences runtime capabilities during cutover")
            .to_string()
            .contains("retired")
    );
    drop(upgraded);

    let late_commit = provider_v1_input.accept_with_status(
        &StatePublication {
            sequence: 2,
            ops: vec![Op::Replace(text("late"))],
        },
        &background_context(),
    );
    assert!(matches!(late_commit, PublicationCommit::Rejected(_)));

    // Unchanged sibling in the same ExecutionDomain stays live during cutover.
    assert!(!sibling_scope.is_retired());
    assert!(!sibling_signal.aborted());
    let sibling_handle = sibling_view
        .borrow()
        .as_ref()
        .expect("sibling view")
        .clone();
    assert_eq!(
        sibling_handle
            .call("read", vec![], background_context())
            .await
            .expect("sibling view remains usable"),
        Some(text("base"))
    );
    assert!(matches!(
        sibling_input.accept_with_status(
            &StatePublication {
                sequence: 6,
                ops: vec![Op::Replace(text("sib-next"))],
            },
            &background_context(),
        ),
        PublicationCommit::Accepted {
            sequence: 6,
            delivery: Ok(()),
        }
    ));

    release_teardown.notify_one();
    pending_reload.await.expect("reload completes");
    assert!(provider_v1_disposed.get());
    assert!(
        weak.upgrade().is_none(),
        "replaced facet runtime drops after disposal"
    );
    host.dispose().await.expect("dispose");
}

#[tokio::test]
async fn setup_state_slot_can_back_first_keyed_instance_and_refuses_second_owner() {
    let keyed = local("setup.state.keyed");
    let singleton = service("setup.state.singleton");
    let observed: Rc<RefCell<Vec<pi_chord::handle::ServiceView>>> =
        Rc::new(RefCell::new(Vec::new()));

    let owner = scope();
    let setup_keyed_input = Rc::new(
        owner
            .incoming_state(initial(10, "from-setup"), no_error_reporter())
            .expect("setup keyed base"),
    );
    let setup_singleton_input = Rc::new(
        owner
            .incoming_state(initial(20, "singleton-owned"), no_error_reporter())
            .expect("setup singleton base"),
    );

    let provider = planned(
        "provider",
        owner,
        vec![
            Declaration::State {
                slot: StateSlot(0),
                state: setup_keyed_input.source(),
            },
            Declaration::State {
                slot: StateSlot(1),
                state: setup_singleton_input.source(),
            },
            Declaration::Provide {
                service: singleton,
                implementation: state_implementation(setup_singleton_input.source()),
            },
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: keyed.clone(),
                contract: InstanceContract::new(vec![("value".into(), PreparedMemberKind::State)])
                    .expect("state shape"),
            },
            Declaration::Activate(Box::new({
                let setup_keyed_input = Rc::clone(&setup_keyed_input);
                let observed = Rc::clone(&observed);
                move |runtime| {
                    let setup_keyed_input = Rc::clone(&setup_keyed_input);
                    let observed = Rc::clone(&observed);
                    boxed(async move {
                        let keyed_state = runtime.state(StateSlot(0))?;
                        assert_eq!(keyed_state.value(), Some(text("from-setup")));

                        // First keyed instance claims the unclaimed setup state slot.
                        let lease = runtime.spawn(
                            SpawnerSlot(0),
                            "first",
                            state_implementation(keyed_state.clone()),
                        )?;
                        assert_eq!(
                            observed.borrow()[0].state("value")?.value()?,
                            Some(text("from-setup"))
                        );
                        assert!(matches!(
                            setup_keyed_input.accept_with_status(
                                &StatePublication {
                                    sequence: 11,
                                    ops: vec![Op::Replace(text("published"))],
                                },
                                &background_context(),
                            ),
                            PublicationCommit::Accepted {
                                sequence: 11,
                                delivery: Ok(()),
                            }
                        ));
                        assert_eq!(
                            observed.borrow()[0].state("value")?.value()?,
                            Some(text("published"))
                        );

                        // A second independently retiring keyed instance is refused.
                        let second_error = runtime
                            .spawn(
                                SpawnerSlot(0),
                                "second",
                                state_implementation(keyed_state.clone()),
                            )
                            .expect_err("second keyed owner must be refused");
                        assert!(
                            second_error
                                .to_string()
                                .contains("independently retiring owner")
                        );

                        // A setup state already claimed by Provide cannot back a keyed instance.
                        let singleton_state = runtime.state(StateSlot(1))?;
                        let singleton_conflict = runtime
                            .spawn(
                                SpawnerSlot(0),
                                "singleton-conflict",
                                state_implementation(singleton_state),
                            )
                            .expect_err("singleton-claimed state cannot back keyed instance");
                        assert!(
                            singleton_conflict
                                .to_string()
                                .contains("independently retiring owner")
                        );

                        // Closing the first instance retires its publication and refuses reuse.
                        lease.close()?;
                        assert!(matches!(
                            setup_keyed_input.accept_with_status(
                                &StatePublication {
                                    sequence: 12,
                                    ops: vec![Op::Replace(text("late"))],
                                },
                                &background_context(),
                            ),
                            PublicationCommit::Rejected(_)
                        ));
                        assert_eq!(
                            keyed_state.value(),
                            Some(text("published")),
                            "retained read-only value survives instance retirement"
                        );
                        assert!(
                            runtime
                                .spawn(SpawnerSlot(0), "first", state_implementation(keyed_state))
                                .is_err(),
                            "retired setup state cannot be reused by a successor instance"
                        );
                        Ok(())
                    })
                }
            })),
        ],
    );

    let watcher = planned(
        "observer",
        scope(),
        vec![Declaration::Observe {
            service: keyed,
            handler: Rc::new({
                let observed = Rc::clone(&observed);
                move |_, view, _| observed.borrow_mut().push(view)
            }),
        }],
    );

    let host = create_facet_host(options(vec![watcher, provider]))
        .await
        .expect("setup state backs first keyed instance cleanly");
    host.dispose().await.expect("dispose");
}

#[test]
fn incoming_state_accepted_delivery_failure_preserves_revision_for_next_batch() {
    let stream = service("incoming.delivery.failure");
    let owner = scope();
    let ingress = owner
        .incoming_state(initial(10, "base"), no_error_reporter())
        .expect("base");
    let provider =
        RemoteServiceProvider::new(vec![singleton_definition(stream.clone())]).expect("provider");
    provider
        .provide(&stream, state_implementation(ingress.source()))
        .expect("provide");

    let healthy_sequences = Rc::new(RefCell::new(Vec::<u64>::new()));
    let healthy = provider
        .subscribe(
            &stream.id,
            ServiceMode::Singleton,
            Rc::new({
                let healthy_sequences = Rc::clone(&healthy_sequences);
                move |update, _| {
                    if let ServiceProviderUpdate::State { sequence, .. } = update {
                        healthy_sequences.borrow_mut().push(*sequence);
                    }
                }
            }),
        )
        .expect("healthy subscribe");
    (healthy.activate)().expect("healthy activate");

    let fail_once = Rc::new(Cell::new(true));
    #[expect(
        clippy::panic,
        reason = "provider subscriber failure is signaled by panic and collected by emit"
    )]
    let flaky = provider
        .subscribe(
            &stream.id,
            ServiceMode::Singleton,
            Rc::new({
                let fail_once = Rc::clone(&fail_once);
                move |update, _| {
                    if matches!(update, ServiceProviderUpdate::State { .. })
                        && fail_once.replace(false)
                    {
                        panic!("subscriber delivery boom");
                    }
                }
            }),
        )
        .expect("flaky subscribe");
    (flaky.activate)().expect("flaky activate");

    let first = ingress.accept_with_status(
        &StatePublication {
            sequence: 11,
            ops: vec![Op::Replace(text("eleven"))],
        },
        &background_context(),
    );
    assert!(matches!(
        first,
        PublicationCommit::Accepted {
            sequence: 11,
            delivery: Err(ref error),
        } if error.to_string().contains("subscriber delivery boom")
    ));
    assert_eq!(ingress.source().value(), Some(text("eleven")));

    // Revision 11 committed despite delivery failure, so revision 12 succeeds next.
    let second = ingress.accept_with_status(
        &StatePublication {
            sequence: 12,
            ops: vec![Op::Replace(text("twelve"))],
        },
        &background_context(),
    );
    assert!(matches!(
        second,
        PublicationCommit::Accepted {
            sequence: 12,
            delivery: Ok(()),
        }
    ));
    assert_eq!(ingress.source().value(), Some(text("twelve")));
    assert_eq!(healthy_sequences.borrow().as_slice(), &[11, 12]);

    // Retrying revision 12 is rejected as a duplicate sequence.
    let retry = ingress.accept_with_status(
        &StatePublication {
            sequence: 12,
            ops: vec![Op::Replace(text("dup"))],
        },
        &background_context(),
    );
    assert!(matches!(retry, PublicationCommit::Rejected(_)));
    provider.dispose().expect("dispose");
}

#[tokio::test]
async fn abandonment_marks_scope_attached_and_fires_retirement_signal() {
    let pending_scope = scope();
    let signal = pending_scope.retirement_signal();
    let input = pending_scope
        .incoming_state(initial(1, "pending"), no_error_reporter())
        .expect("base");
    let trace = Rc::new(RefCell::new(Vec::new()));
    let pending = pending_cleanup_plan(pending_scope.clone(), input.source(), trace, false);
    assert!(!pending_scope.is_attached());
    assert!(!pending_scope.is_retired());
    assert!(!signal.aborted());

    assert!(
        create_facet_host(options(vec![failing_setup(), pending]))
            .await
            .is_err()
    );
    assert!(pending_scope.is_attached());
    assert!(pending_scope.is_retired());
    assert!(signal.aborted());
}
