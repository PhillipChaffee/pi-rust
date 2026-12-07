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

#[test]
fn spawn_emission_failure_preserves_reentrant_replacement_for_same_key() {
    let service = ok(define_service("test.spawn.reentrant"));
    let provider = keyed_provider(&service);
    let registration = ok(provider.registration(&service.id, ServiceMode::Keyed));
    let observed = Rc::new(RefCell::new(Vec::<ServiceProviderUpdate>::new()));
    let replacement_close: Rc<RefCell<Option<CloseFn>>> = Rc::new(RefCell::new(None));

    // Subscriber 1 closes generation 1 during its Spawned delivery and spawns a
    // generation-2 replacement under the same key before Subscriber 2 fails.
    let replacer = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new({
            let provider = provider.clone();
            let service = service.clone();
            let registration = Rc::clone(&registration);
            let observed = Rc::clone(&observed);
            let replacement_close = Rc::clone(&replacement_close);
            move |update, _| {
                observed.borrow_mut().push(update.clone());
                if let ServiceProviderUpdate::Spawned { instance } = update
                    && instance.instance
                        == Some(ServiceInstanceAddress {
                            key: "same".into(),
                            generation: 1,
                        })
                {
                    let gen1 = registration
                        .borrow()
                        .instances
                        .iter()
                        .find(|(k, _)| k == "same")
                        .map(|(_, entry)| Rc::clone(entry));
                    if let Some(gen1) = gen1 {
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
            }
        }),
    ));
    ok((replacer.activate)());

    #[expect(
        clippy::panic,
        reason = "provider subscribers fail via panics caught by emit; this fails only generation 1"
    )]
    let failing = ok(provider.subscribe(
        &service.id,
        ServiceMode::Keyed,
        Rc::new(|update, _| {
            if let ServiceProviderUpdate::Spawned { instance } = update
                && instance.instance
                    == Some(ServiceInstanceAddress {
                        key: "same".into(),
                        generation: 1,
                    })
            {
                panic!("gen1 spawn failed");
            }
        }),
    ));
    ok((failing.activate)());

    let gen1_state = replicated_state(js("gen1"));
    let Err(error) = provider.spawn(&service, "same", stateful_instance("gen1", &gen1_state))
    else {
        unreachable!("gen1 spawn fails when subscriber 2 panics")
    };
    assert!(error.to_string().contains("gen1 spawn failed"));

    let closed_gen2 = observed.borrow().iter().any(|update| {
        matches!(
            update,
            ServiceProviderUpdate::Closed { instance }
                if *instance == ServiceInstanceAddress { key: "same".into(), generation: 2 }
        )
    });
    assert!(!closed_gen2, "failed gen-1 cleanup must not close gen-2");
    assert_eq!(
        ok(invoke_read(&provider, &service, "same", 2)),
        Some(js("replacement"))
    );

    if let Some(close) = replacement_close.borrow_mut().take() {
        ok(close());
    }
    ok(provider.dispose());
}
