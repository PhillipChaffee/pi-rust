use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::*;
use crate::api::{define_service, replicated_state};
use crate::context::background_context;
use crate::future::drive_once;
use crate::handle::sync_method;
use crate::test_support::{js, ok};
use crate::types::ServiceProviderUpdate;

type CloseFn = Box<dyn Fn() -> Result<(), ChordError>>;

fn keyed_provider(service: &Service) -> RemoteServiceProvider {
    ok(RemoteServiceProvider::new(vec![
        ServiceProviderDefinition {
            service: service.clone(),
            mode: ServiceMode::Keyed,
        },
    ]))
}

fn stateful_instance(
    label: &'static str,
    state: &crate::services::state::MutableReplicatedState,
) -> ServiceImplementation {
    let mut implementation = ServiceImplementation::new();
    implementation.state("value", state.clone());
    implementation.method("read", sync_method(move |_, _| Ok(Some(js(label)))));
    implementation
}

fn invoke_read(
    provider: &RemoteServiceProvider,
    service: &Service,
    key: &str,
    generation: u64,
) -> Result<Option<JsonValue>, ChordError> {
    let Ok(result) = drive_once(provider.invoke(
        ServiceCall {
            service_id: service.id.clone(),
            instance: Some(ServiceInstanceAddress {
                key: key.into(),
                generation,
            }),
            member: "read".into(),
            args: vec![],
        },
        background_context(),
    )) else {
        unreachable!("sync read settles immediately")
    };
    result
}

fn subscribe_flaky(
    provider: &RemoteServiceProvider,
    service: &Service,
    fail_spawn: &Rc<Cell<bool>>,
    fail_close: &Rc<Cell<bool>>,
) -> ServiceSubscription {
    #[expect(
        clippy::panic,
        reason = "provider subscribers fail via panics caught by emit; this exercises spawn failure cleanup"
    )]
    let sub = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new({
            let fail_spawn = Rc::clone(fail_spawn);
            let fail_close = Rc::clone(fail_close);
            move |update, _| match update {
                ServiceProviderUpdate::Spawned { .. } if fail_spawn.get() => {
                    panic!("spawn delivery boom");
                }
                ServiceProviderUpdate::Closed { .. } if fail_close.get() => {
                    panic!("close delivery boom");
                }
                _ => {}
            }
        }),
    ));
    ok((sub.activate)());
    sub
}

#[test]
fn spawn_emission_failure_removes_exact_entry_and_detaches_listeners() {
    let service = ok(define_service("test.spawn.cleanup"));
    let provider = keyed_provider(&service);
    let observed = Rc::new(RefCell::new(Vec::<ServiceProviderUpdate>::new()));
    let recording_sub = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new({
            let observed = Rc::clone(&observed);
            move |update, _| observed.borrow_mut().push(update.clone())
        }),
    ));
    ok((recording_sub.activate)());

    let fail_spawn = Rc::new(Cell::new(true));
    let fail_close = Rc::new(Cell::new(false));
    let _flaky = subscribe_flaky(&provider, &service, &fail_spawn, &fail_close);

    let failed_state = replicated_state(js("first"));
    let Err(error) = provider.spawn(&service, "alpha", stateful_instance("first", &failed_state))
    else {
        unreachable!("spawn fails when subscriber panics")
    };
    assert!(error.to_string().contains("spawn delivery boom"));
    assert_eq!(observed.borrow().len(), 2);
    assert!(matches!(
        &observed.borrow()[0],
        ServiceProviderUpdate::Spawned { instance }
            if instance.instance == Some(ServiceInstanceAddress { key: "alpha".into(), generation: 1 })
    ));
    assert!(matches!(
        &observed.borrow()[1],
        ServiceProviderUpdate::Closed { instance }
            if *instance == ServiceInstanceAddress { key: "alpha".into(), generation: 1 }
    ));

    let Err(ChordError::Remote(remote)) = invoke_read(&provider, &service, "alpha", 1) else {
        unreachable!("cleaned spawn entry is not callable")
    };
    assert_eq!(remote.code, RemoteServiceErrorCode::ServiceInstanceNotFound);

    failed_state.mutate(|tracker| tracker.replace_root(js("stale-update")));
    ok(failed_state.publish(&background_context()));
    assert_eq!(
        observed.borrow().len(),
        2,
        "detached failed-instance state listener emits nothing"
    );

    fail_spawn.set(false);
    let replacement = replicated_state(js("second-alpha"));
    let close = ok(provider.spawn(
        &service,
        "alpha",
        stateful_instance("second-alpha", &replacement),
    ));
    assert_eq!(
        ok(invoke_read(&provider, &service, "alpha", 2)),
        Some(js("second-alpha"))
    );
    replacement.mutate(|tracker| tracker.replace_root(js("live-alpha")));
    ok(replacement.publish(&background_context()));
    assert!(matches!(
        observed.borrow().last(),
        Some(ServiceProviderUpdate::State {
            instance: Some(ServiceInstanceAddress { key, generation: 2 }),
            ..
        }) if key == "alpha"
    ));

    ok(close());
    ok(close());
    ok(provider.dispose());
}

#[test]
fn spawn_emission_failure_aggregates_close_error_without_orphaning_key() {
    let service = ok(define_service("test.spawn.aggregate"));
    let provider = keyed_provider(&service);
    let fail_spawn = Rc::new(Cell::new(true));
    let fail_close = Rc::new(Cell::new(true));
    let _flaky = subscribe_flaky(&provider, &service, &fail_spawn, &fail_close);

    let both_state = replicated_state(js("both"));
    let Err(error) = provider.spawn(&service, "beta", stateful_instance("both", &both_state))
    else {
        unreachable!("spawn and cleanup both fail")
    };
    assert!(matches!(error, ChordError::Aggregate(ref errors, _) if errors.len() == 2));
    assert!(error.to_string().contains("spawn delivery boom"));
    assert!(error.to_string().contains("close delivery boom"));

    let Err(ChordError::Remote(remote)) = invoke_read(&provider, &service, "beta", 1) else {
        unreachable!("failed spawn entry is removed even when close emission fails")
    };
    assert_eq!(remote.code, RemoteServiceErrorCode::ServiceInstanceNotFound);

    fail_spawn.set(false);
    fail_close.set(false);
    let replacement = replicated_state(js("second-beta"));
    let close = ok(provider.spawn(
        &service,
        "beta",
        stateful_instance("second-beta", &replacement),
    ));
    assert_eq!(
        ok(invoke_read(&provider, &service, "beta", 2)),
        Some(js("second-beta"))
    );
    ok(close());
    ok(provider.dispose());
}

fn address(key: &str, generation: u64) -> ServiceInstanceAddress {
    ServiceInstanceAddress {
        key: key.into(),
        generation,
    }
}

fn assert_remote_code(
    result: Result<Option<JsonValue>, ChordError>,
    expected: RemoteServiceErrorCode,
) {
    let Err(ChordError::Remote(remote)) = result else {
        unreachable!("expected remote error {expected:?}")
    };
    assert_eq!(remote.code, expected);
}

fn find_live_instance(registration: &RefCell<Registration>, key: &str) -> Option<KeyedInstance> {
    registration
        .borrow()
        .instances
        .iter()
        .find(|entry| entry.address.key == key)
        .cloned()
}

fn subscribe_generation_panic(
    provider: &RemoteServiceProvider,
    service: &Service,
    key: &'static str,
    generation: u64,
    message: &'static str,
) -> ServiceSubscription {
    #[expect(
        clippy::panic,
        reason = "provider subscribers fail via panics caught by emit; this fails only the targeted generation"
    )]
    let sub = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new(move |update, _| {
            if let ServiceProviderUpdate::Spawned { instance } = update
                && instance.instance == Some(address(key, generation))
            {
                panic!("{message}");
            }
        }),
    ));
    ok((sub.activate)());
    sub
}

fn subscribe_reentrant_replacer(
    provider: &RemoteServiceProvider,
    service: &Service,
    registration: &Rc<RefCell<Registration>>,
    observed: &Rc<RefCell<Vec<ServiceProviderUpdate>>>,
    replacement_close: &Rc<RefCell<Option<CloseFn>>>,
) -> ServiceSubscription {
    let sub = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new({
            let provider = provider.clone();
            let service = service.clone();
            let registration = Rc::clone(registration);
            let observed = Rc::clone(observed);
            let replacement_close = Rc::clone(replacement_close);
            move |update, _| {
                observed.borrow_mut().push(update.clone());
                if let ServiceProviderUpdate::Spawned { instance } = update
                    && instance.instance == Some(address("same", 1))
                    && let Some(gen1) = find_live_instance(&registration, "same")
                {
                    ok(close_keyed_instance(&registration, &gen1));
                    let state = replicated_state(js("replacement"));
                    let close = ok(provider.spawn(
                        &service,
                        "same",
                        stateful_instance("replacement", &state),
                    ));
                    *replacement_close.borrow_mut() = Some(Box::new(close));
                }
            }
        }),
    ));
    ok((sub.activate)());
    sub
}

struct NestedSpawnProbe {
    state: crate::services::state::MutableReplicatedState,
    result: Rc<RefCell<Option<Result<CloseFn, ChordError>>>>,
    removed_synchronously: Rc<Cell<bool>>,
}

fn subscribe_nested_spawn_probe(
    provider: &RemoteServiceProvider,
    service: &Service,
    registration: &Rc<RefCell<Registration>>,
    observed: &Rc<RefCell<Vec<ServiceProviderUpdate>>>,
) -> (ServiceSubscription, NestedSpawnProbe) {
    let state = replicated_state(js("gen2"));
    let result: Rc<RefCell<Option<Result<CloseFn, ChordError>>>> = Rc::new(RefCell::new(None));
    let removed_synchronously = Rc::new(Cell::new(false));
    let sub = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new({
            let provider = provider.clone();
            let service = service.clone();
            let registration = Rc::clone(registration);
            let observed = Rc::clone(observed);
            let state = state.clone();
            let result = Rc::clone(&result);
            let removed_synchronously = Rc::clone(&removed_synchronously);
            move |update, _| {
                observed.borrow_mut().push(update.clone());
                if let ServiceProviderUpdate::Spawned { instance } = update
                    && instance.instance == Some(address("same", 1))
                    && let Some(gen1) = find_live_instance(&registration, "same")
                {
                    ok(close_keyed_instance(&registration, &gen1));
                    let outcome = provider
                        .spawn(&service, "same", stateful_instance("gen2", &state))
                        .map(|close| -> CloseFn { Box::new(close) });
                    let removed = matches!(
                        invoke_read(&provider, &service, "same", 2),
                        Err(ChordError::Remote(ref remote))
                            if remote.code == RemoteServiceErrorCode::ServiceInstanceNotFound
                    );
                    removed_synchronously.set(removed);
                    *result.borrow_mut() = Some(outcome);
                }
            }
        }),
    ));
    ok((sub.activate)());
    (
        sub,
        NestedSpawnProbe {
            state,
            result,
            removed_synchronously,
        },
    )
}

async fn attach_loopback_observer(
    provider: &RemoteServiceProvider,
    service: &Service,
) -> (
    crate::consumer::RemoteServiceBinding,
    Unsubscribe,
    Rc<RefCell<Vec<(crate::handle::ServiceView, Context)>>>,
) {
    let binding = ok(crate::consumer::create_remote_service_binding(
        crate::consumer::RemoteServiceBindingOptions {
            services: vec![service.clone()],
            transport: crate::services::loopback::create_loopback_service_transport(provider),
            bound: true,
            on_error: crate::handle::no_error_reporter(),
            assert_access: None,
        },
    ));
    let views: Rc<RefCell<Vec<(crate::handle::ServiceView, Context)>>> =
        Rc::new(RefCell::new(Vec::new()));
    let stop = ok(binding.observe(
        service,
        Rc::new({
            let views = Rc::clone(&views);
            move |view, context| views.borrow_mut().push((view, context))
        }),
    ));
    ok(binding.ready(background_context()).await);
    (binding, stop, views)
}

#[tokio::test]
async fn spawn_emission_failure_preserves_reentrant_replacement_for_same_key() {
    let service = ok(define_service("test.spawn.reentrant"));
    let provider = keyed_provider(&service);
    let registration = ok(provider.registration(&service.id, ServiceMode::Keyed));
    let observed = Rc::new(RefCell::new(Vec::<ServiceProviderUpdate>::new()));
    let replacement_close: Rc<RefCell<Option<CloseFn>>> = Rc::new(RefCell::new(None));

    let _failing = subscribe_generation_panic(&provider, &service, "same", 1, "gen1 spawn failed");
    let _replacer = subscribe_reentrant_replacer(
        &provider,
        &service,
        &registration,
        &observed,
        &replacement_close,
    );
    let (binding, stop_loopback, loopback_views) =
        attach_loopback_observer(&provider, &service).await;

    let gen1_state = replicated_state(js("gen1"));
    let Err(error) = provider.spawn(&service, "same", stateful_instance("gen1", &gen1_state))
    else {
        unreachable!("gen1 spawn fails when subscriber 1 panics")
    };
    assert!(error.to_string().contains("gen1 spawn failed"));

    let closed_gen2 = observed.borrow().iter().any(|update| {
        matches!(
            update,
            ServiceProviderUpdate::Closed { instance } if *instance == address("same", 2)
        )
    });
    assert!(!closed_gen2, "failed gen-1 cleanup must not close gen-2");
    assert_eq!(
        ok(invoke_read(&provider, &service, "same", 2)),
        Some(js("replacement"))
    );
    assert_remote_code(
        invoke_read(&provider, &service, "same", 1),
        RemoteServiceErrorCode::ServiceStaleInstance,
    );

    let views = loopback_views.borrow().clone();
    assert_eq!(
        views.len(),
        1,
        "later loopback observer receives live gen-2 and skips obsolete outer gen-1"
    );
    assert!(
        !views[0]
            .1
            .abort_signal()
            .is_some_and(|signal| signal.aborted()),
        "generation 2 view remains live on the loopback consumer"
    );
    assert_eq!(
        ok(views[0].0.call("read", vec![], background_context()).await),
        Some(js("replacement"))
    );

    stop_loopback();
    ok(binding.dispose(background_context()).await);
    let close = replacement_close.borrow_mut().take();
    if let Some(close) = close {
        ok(close());
    }
    ok(provider.dispose());
}

#[test]
fn inactive_later_subscriber_skips_obsolete_spawn_after_reentrant_replace() {
    let service = ok(define_service("test.spawn.reentrant.inactive"));
    let provider = keyed_provider(&service);
    let registration = ok(provider.registration(&service.id, ServiceMode::Keyed));
    let observed = Rc::new(RefCell::new(Vec::<ServiceProviderUpdate>::new()));
    let replacement_close: Rc<RefCell<Option<CloseFn>>> = Rc::new(RefCell::new(None));

    let _replacer = subscribe_reentrant_replacer(
        &provider,
        &service,
        &registration,
        &observed,
        &replacement_close,
    );

    let buffered = Rc::new(RefCell::new(Vec::<ServiceProviderUpdate>::new()));
    let inactive = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new({
            let buffered = Rc::clone(&buffered);
            move |update, _| buffered.borrow_mut().push(update.clone())
        }),
    ));

    let gen1_state = replicated_state(js("gen1"));
    let close_gen1 = ok(provider.spawn(&service, "same", stateful_instance("gen1", &gen1_state)));
    ok((inactive.activate)());

    let updates = buffered.borrow().clone();
    assert_eq!(updates.len(), 2);
    assert!(matches!(
        &updates[0],
        ServiceProviderUpdate::Closed { instance } if *instance == address("same", 1)
    ));
    assert!(matches!(
        &updates[1],
        ServiceProviderUpdate::Spawned { instance } if instance.instance == Some(address("same", 2))
    ));

    ok(close_gen1());
    let close = replacement_close.borrow_mut().take();
    if let Some(close) = close {
        ok(close());
    }
    ok(provider.dispose());
}

#[tokio::test]
async fn nested_reentrant_spawn_failure_returns_err_synchronously_and_rolls_back_successor() {
    let service = ok(define_service("test.spawn.reentrant.nested_failure"));
    let provider = keyed_provider(&service);
    let registration = ok(provider.registration(&service.id, ServiceMode::Keyed));
    let observed = Rc::new(RefCell::new(Vec::<ServiceProviderUpdate>::new()));

    let (_replacer, probe) =
        subscribe_nested_spawn_probe(&provider, &service, &registration, &observed);
    let _failing = subscribe_generation_panic(&provider, &service, "same", 2, "gen2 spawn failed");
    let (binding, stop_loopback, loopback_views) =
        attach_loopback_observer(&provider, &service).await;

    let gen1_state = replicated_state(js("gen1"));
    let close_gen1 = ok(provider.spawn(&service, "same", stateful_instance("gen1", &gen1_state)));

    let outcome = probe.result.borrow_mut().take();
    let Some(Err(nested_error)) = outcome else {
        unreachable!("nested spawn itself returns Err synchronously when its delivery fails")
    };
    assert!(nested_error.to_string().contains("gen2 spawn failed"));
    assert!(
        probe.removed_synchronously.get(),
        "failed nested spawn rolls back gen-2 before returning"
    );

    let updates = observed.borrow().clone();
    assert_eq!(updates.len(), 4);
    assert!(matches!(
        &updates[0],
        ServiceProviderUpdate::Spawned { instance } if instance.instance == Some(address("same", 1))
    ));
    assert!(matches!(
        &updates[1],
        ServiceProviderUpdate::Closed { instance } if *instance == address("same", 1)
    ));
    assert!(matches!(
        &updates[2],
        ServiceProviderUpdate::Spawned { instance } if instance.instance == Some(address("same", 2))
    ));
    assert!(matches!(
        &updates[3],
        ServiceProviderUpdate::Closed { instance } if *instance == address("same", 2)
    ));

    assert_remote_code(
        invoke_read(&provider, &service, "same", 1),
        RemoteServiceErrorCode::ServiceInstanceNotFound,
    );
    assert_remote_code(
        invoke_read(&provider, &service, "same", 2),
        RemoteServiceErrorCode::ServiceInstanceNotFound,
    );

    probe
        .state
        .mutate(|tracker| tracker.replace_root(js("orphan-state")));
    ok(probe.state.publish(&background_context()));
    assert_eq!(
        observed.borrow().len(),
        4,
        "detached failed nested-instance state listener emits nothing"
    );

    let views = loopback_views.borrow().clone();
    assert_eq!(
        views.len(),
        1,
        "loopback observer sees rolled-back gen-2 and never obsolete outer gen-1"
    );
    assert!(
        views[0]
            .1
            .abort_signal()
            .is_some_and(|signal| signal.aborted())
    );
    assert_remote_code(
        views[0].0.call("read", vec![], background_context()).await,
        RemoteServiceErrorCode::ServiceStaleInstance,
    );

    ok(close_gen1());

    let gen3_state = replicated_state(js("gen3"));
    let close_gen3 = ok(provider.spawn(&service, "same", stateful_instance("gen3", &gen3_state)));
    assert_eq!(
        ok(invoke_read(&provider, &service, "same", 3)),
        Some(js("gen3"))
    );
    let views = loopback_views.borrow().clone();
    assert_eq!(views.len(), 2);
    assert_eq!(
        ok(views[1].0.call("read", vec![], background_context()).await),
        Some(js("gen3"))
    );

    ok(close_gen3());
    stop_loopback();
    ok(binding.dispose(background_context()).await);
    ok(provider.dispose());
}

#[test]
fn nested_state_publish_preserves_synchronous_source_barrier() {
    let service = ok(define_service("test.spawn.state.barrier"));
    let provider = keyed_provider(&service);
    let state = replicated_state(js("initial"));
    let value_updates = Rc::new(Cell::new(0_u32));
    let _value_sub = ok(state.subscribe(Rc::new({
        let value_updates = Rc::clone(&value_updates);
        move |_, _, delivery| {
            if delivery.kind == crate::types::ReplicatedStateDeliveryKind::Update {
                value_updates.set(value_updates.get() + 1);
            }
        }
    })));

    let publish_result: Rc<RefCell<Option<Result<(), ChordError>>>> = Rc::new(RefCell::new(None));
    let publisher_sub = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new({
            let state = state.clone();
            let publish_result = Rc::clone(&publish_result);
            move |update, _| {
                if matches!(update, ServiceProviderUpdate::Spawned { .. }) {
                    state.mutate(|tracker| tracker.replace_root(js("nested-update")));
                    *publish_result.borrow_mut() = Some(state.publish(&background_context()));
                }
            }
        }),
    ));
    ok((publisher_sub.activate)());

    #[expect(
        clippy::panic,
        reason = "provider subscribers fail via panics caught by emit; this fails nested state delivery"
    )]
    let failing_state_sub = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new(|update, _| {
            if matches!(update, ServiceProviderUpdate::State { .. }) {
                panic!("state delivery boom");
            }
        }),
    ));
    ok((failing_state_sub.activate)());

    let close = ok(provider.spawn(&service, "alpha", stateful_instance("alpha", &state)));
    let outcome = publish_result.borrow_mut().take();
    let Some(Err(error)) = outcome else {
        unreachable!("nested state.publish returns Err synchronously on subscriber failure")
    };
    assert!(error.to_string().contains("state delivery boom"));
    assert_eq!(
        value_updates.get(),
        0,
        "value listeners must not run when synchronous source delivery fails"
    );

    ok(close());
    ok(provider.dispose());
}
