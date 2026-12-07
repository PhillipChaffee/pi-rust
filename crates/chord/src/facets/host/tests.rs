use super::*;

#[test]
fn spells_the_internal_registry_and_slot_debug_surfaces() {
    let reporter = crate::handle::no_error_reporter();
    let registry = LocalKeyedServiceRegistry::new(Vec::new(), &reporter);
    assert!(format!("{registry:?}").starts_with("LocalKeyedServiceRegistry { disposed: false"));
    let slots = HostServiceSlots::new();
    assert!(format!("{slots:?}").starts_with("HostServiceSlots"));
}

#[test]
fn ordinary_environment_has_no_planned_runtime_and_dropped_spawner_rejects() {
    let slots = Rc::new(HostServiceSlots::new());
    let record = Rc::new(RuntimeRecord {
        facet_id: "ordinary".into(),
        requires: RefCell::new(Vec::new()),
        provides: RefCell::new(Vec::new()),
        provisions: RefCell::new(Vec::new()),
        singleton_views: RefCell::new(HashMap::new()),
        lifecycle: Rc::new(FacetLifecycle::new("ordinary")),
    });
    let mut env = FacetEnvironment {
        runtime: Rc::clone(&record),
        slots,
    };
    let Err(error) = env.planned_runtime() else {
        unreachable!("ordinary setup has no installed planned runtime")
    };
    assert!(error.to_string().contains("no installed planned runtime"));

    let Ok(service) = crate::api::define_local_service("test.dropped.spawner") else {
        unreachable!("valid local service")
    };
    let Ok(spawner) = env.provide_many(&service) else {
        unreachable!("provide_many succeeds during setup")
    };
    let Ok(view) = env.use_service(&service) else {
        unreachable!("use_service succeeds during setup")
    };
    let weak_lifecycle = env.weak_lifecycle();
    assert!(format!("{weak_lifecycle:?}").contains("alive: true"));

    drop(env);
    drop(record);
    assert!(format!("{weak_lifecycle:?}").contains("alive: false"));

    let Err(error) = spawner.spawn("k", ServiceImplementation::new()) else {
        unreachable!("dropped lifecycle cannot spawn")
    };
    assert!(
        error
            .to_string()
            .contains("can spawn service instances only while active")
    );
    let Err(error) = view.state("missing") else {
        unreachable!("dropped lifecycle cannot access service views")
    };
    assert!(error.to_string().contains("cannot be used while dead"));
}

async fn bounded<F: Future>(future: F) -> F::Output {
    crate::test_support::ok(tokio::time::timeout(std::time::Duration::from_secs(5), future).await)
}

fn keyed_state_impl(label: &'static str) -> ServiceImplementation {
    let mut implementation = ServiceImplementation::new();
    implementation.method(
        "read",
        crate::handle::sync_method(move |_, _| Ok(Some(crate::test_support::js(label)))),
    );
    implementation.state(
        "value",
        MutableReplicatedState::new(crate::test_support::js(label)),
    );
    implementation
}

#[tokio::test]
async fn initial_local_keyed_observer_can_spawn_another_key_without_reborrow_panic() {
    use crate::api::{create_facet_host, define_local_service};
    use crate::test_support::{js, ok, some};
    use crate::types::FacetSetup;

    let keyed = ok(define_local_service("test.local.initial.reentrant.spawn"));
    let shared_spawner: Rc<RefCell<Option<Rc<StagedServiceSpawner>>>> = Rc::new(RefCell::new(None));
    let observed_values: Rc<RefCell<Vec<Option<crate::types::JsonValue>>>> =
        Rc::new(RefCell::new(Vec::new()));
    let observed_views: Rc<RefCell<Vec<ServiceView>>> = Rc::new(RefCell::new(Vec::new()));
    let spawned_b = Rc::new(Cell::new(false));
    let spawn_b_result: Rc<RefCell<Option<Result<(), ChordError>>>> = Rc::new(RefCell::new(None));
    let reported_errors: Rc<RefCell<Vec<ChordError>>> = Rc::new(RefCell::new(Vec::new()));

    let provider = FacetDef {
        id: "provider".into(),
        setup: FacetSetup::new({
            let keyed = keyed.clone();
            let shared_spawner = Rc::clone(&shared_spawner);
            move |env| {
                let spawner = env.provide_many(&keyed)?;
                *shared_spawner.borrow_mut() = Some(Rc::clone(&spawner));
                env.on_activate(Box::new(move |_| {
                    let spawner = Rc::clone(&spawner);
                    boxed(async move {
                        let _close = spawner.spawn("A", keyed_state_impl("A"))?;
                        Ok(())
                    })
                }))
            }
        }),
    };

    let observer = FacetDef {
        id: "observer".into(),
        setup: FacetSetup::new({
            let keyed = keyed.clone();
            let shared_spawner = Rc::clone(&shared_spawner);
            let observed_values = Rc::clone(&observed_values);
            let observed_views = Rc::clone(&observed_views);
            let spawned_b = Rc::clone(&spawned_b);
            let spawn_b_result = Rc::clone(&spawn_b_result);
            move |env| {
                let shared_spawner = Rc::clone(&shared_spawner);
                let observed_values = Rc::clone(&observed_values);
                let observed_views = Rc::clone(&observed_views);
                let spawned_b = Rc::clone(&spawned_b);
                let spawn_b_result = Rc::clone(&spawn_b_result);
                env.observe_service(
                    &keyed,
                    Rc::new(move |view, _context| {
                        let value = ok(ok(view.state("value")).value());
                        observed_values.borrow_mut().push(value.clone());
                        observed_views.borrow_mut().push(view);
                        if value == Some(js("A")) && !spawned_b.replace(true) {
                            let result = some(shared_spawner.borrow().as_ref())
                                .spawn("B", keyed_state_impl("B"))
                                .map(|_| ());
                            *spawn_b_result.borrow_mut() = Some(result);
                        }
                    }),
                )
            }
        }),
    };

    let host = ok(bounded(create_facet_host(FacetKernelOptions {
        facets: vec![observer, provider],
        service_sources: vec![],
        on_error: Rc::new({
            let reported_errors = Rc::clone(&reported_errors);
            move |error| reported_errors.borrow_mut().push(error.clone())
        }),
    }))
    .await);

    assert!(
        reported_errors.borrow().is_empty(),
        "initial keyed observer must not panic on registration reborrow: {:?}",
        reported_errors.borrow()
    );
    ok(some(spawn_b_result.borrow_mut().take()));
    assert_eq!(
        observed_values.borrow().as_slice(),
        &[Some(js("A")), Some(js("B"))]
    );
    let views = observed_views.borrow().clone();
    assert_eq!(views.len(), 2);
    assert_eq!(
        ok(bounded(views[0].call("read", vec![], background_context())).await),
        Some(js("A"))
    );
    assert_eq!(
        ok(bounded(views[1].call("read", vec![], background_context())).await),
        Some(js("B"))
    );
    ok(bounded(host.dispose()).await);
}

#[derive(Default)]
struct TeardownObservation {
    values: RefCell<Vec<Result<Option<crate::types::JsonValue>, ChordError>>>,
    views: RefCell<Vec<ServiceView>>,
}

fn parked_ordinary_observer(
    keyed: Service,
    release_cleanup: Rc<tokio::sync::Notify>,
    cleanup_entered: Rc<Cell<bool>>,
    observed: Rc<TeardownObservation>,
) -> FacetDef {
    FacetDef {
        id: "observer".into(),
        setup: crate::types::FacetSetup::new(move |env| {
            let observed = Rc::clone(&observed);
            env.observe_service(
                &keyed,
                Rc::new(move |view, _context| {
                    let value = view.state("value").and_then(|state| state.value());
                    observed.values.borrow_mut().push(value);
                    observed.views.borrow_mut().push(view);
                }),
            )?;
            let release_cleanup = Rc::clone(&release_cleanup);
            let cleanup_entered = Rc::clone(&cleanup_entered);
            env.on_activate(Box::new(move |env| {
                let release_cleanup = Rc::clone(&release_cleanup);
                let cleanup_entered = Rc::clone(&cleanup_entered);
                let owned = env.own(Box::new(move || {
                    let release_cleanup = Rc::clone(&release_cleanup);
                    let cleanup_entered = Rc::clone(&cleanup_entered);
                    boxed(async move {
                        cleanup_entered.set(true);
                        release_cleanup.notified().await;
                        Ok(())
                    })
                }));
                boxed(async move { owned })
            }))
        }),
    }
}

#[tokio::test]
async fn ordinary_observer_receives_and_reads_spawns_while_activation_cleanup_is_parked() {
    use crate::api::{create_facet_host, define_local_service};
    use crate::test_support::{js, ok, some};
    use crate::types::FacetSetup;

    let keyed = ok(define_local_service("test.ordinary.teardown.observe"));
    let shared_spawner: Rc<RefCell<Option<Rc<StagedServiceSpawner>>>> = Rc::new(RefCell::new(None));
    let release_cleanup = Rc::new(tokio::sync::Notify::new());
    let cleanup_entered = Rc::new(Cell::new(false));
    let capture = Rc::new(TeardownObservation::default());
    let reported_errors: Rc<RefCell<Vec<ChordError>>> = Rc::new(RefCell::new(Vec::new()));

    let provider = FacetDef {
        id: "provider".into(),
        setup: FacetSetup::new({
            let keyed = keyed.clone();
            let shared_spawner = Rc::clone(&shared_spawner);
            move |env| {
                let spawner = env.provide_many(&keyed)?;
                *shared_spawner.borrow_mut() = Some(spawner);
                Ok(())
            }
        }),
    };
    let observer = parked_ordinary_observer(
        keyed,
        Rc::clone(&release_cleanup),
        Rc::clone(&cleanup_entered),
        Rc::clone(&capture),
    );

    let host = ok(bounded(create_facet_host(FacetKernelOptions {
        facets: vec![observer, provider],
        service_sources: vec![],
        on_error: Rc::new({
            let reported_errors = Rc::clone(&reported_errors);
            move |error| reported_errors.borrow_mut().push(error.clone())
        }),
    }))
    .await);

    let dispose = boxed({
        let host = host.clone();
        async move { host.dispose().await }
    });
    let Err(pending_dispose) = crate::future::drive_once(dispose) else {
        unreachable!("dispose parks while activation-owned cleanup awaits release")
    };
    assert!(cleanup_entered.get());

    let _close = ok(some(shared_spawner.borrow().as_ref())
        .spawn("teardown", keyed_state_impl("during-teardown")));
    assert!(
        reported_errors.borrow().is_empty(),
        "ordinary observer callback must not report errors during teardown: {:?}",
        reported_errors.borrow()
    );
    assert_eq!(capture.values.borrow().len(), 1);
    assert_eq!(
        ok(capture.values.borrow()[0].clone()),
        Some(js("during-teardown"))
    );
    let view = capture.views.borrow()[0].clone();
    assert_eq!(
        ok(bounded(view.call("read", vec![], background_context())).await),
        Some(js("during-teardown"))
    );

    release_cleanup.notify_one();
    ok(bounded(pending_dispose).await);

    let Err(error) = bounded(view.call("read", vec![], background_context())).await else {
        unreachable!("retained ordinary observer view must reject once disposal completes")
    };
    assert!(error.to_string().contains("cannot be used while dead"));
}
