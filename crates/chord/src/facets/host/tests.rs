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
