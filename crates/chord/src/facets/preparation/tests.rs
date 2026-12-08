use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll, Wake, Waker};

use super::*;
use crate::api::{FacetHost, create_facet_host, define_local_service, define_service};
use crate::context::{AbortReason, background_context};
use crate::delta::Op;
use crate::facets::host::FacetKernelOptions;
use crate::future::{LocalBoxFuture, boxed};
use crate::handle::{
    ServiceImplementation, ServiceView, StateMemberView, no_error_reporter, sync_disposal,
    sync_method,
};
use crate::services::state::{PublicationCommit, StatePublication, StateSnapshot};
use crate::test_support::{js, ok, some};
use crate::types::{
    KeyedViewHandler, RemoteServiceSource, RemoteServiceSourceOpenOptions, RemoteServices,
    ServiceCatalogueEntry, Unsubscribe,
};

fn base_snapshot(sequence: u64, text: &str) -> StateSnapshot {
    StateSnapshot {
        sequence,
        ops: vec![Op::Replace(js(text))],
    }
}

fn read_impl(label: &'static str) -> ServiceImplementation {
    let mut implementation = ServiceImplementation::new();
    implementation.method("read", sync_method(move |_, _| Ok(Some(js(label)))));
    implementation
}

struct WakerCell(std::sync::atomic::AtomicBool, AbortSignal);

impl Wake for WakerCell {
    fn wake(self: Arc<Self>) {
        self.0
            .store(self.1.aborted(), std::sync::atomic::Ordering::SeqCst);
    }
}

#[test]
fn scope_attachment_and_retirement_signal_share_single_state() {
    let scope = FacetScope::new(ExecutionDomain::isolated());
    let signal = scope.retirement_signal();
    assert!(!scope.is_attached());
    assert!(!scope.is_retired());
    assert!(!signal.aborted());

    ok(scope.attach());
    assert!(scope.is_attached());
    let Err(error) = scope.attach() else {
        unreachable!("a scope cannot attach twice")
    };
    assert!(error.to_string().contains("already attached"));

    let mut wait = signal.wait();
    let tracker = Arc::new(WakerCell(
        std::sync::atomic::AtomicBool::new(false),
        signal.clone(),
    ));
    let waker = Waker::from(Arc::clone(&tracker));
    let mut cx = TaskContext::from_waker(&waker);
    assert_eq!(std::pin::pin!(&mut wait).poll(&mut cx), Poll::Pending);

    scope.retire();
    assert!(scope.is_retired());
    assert!(signal.aborted());
    assert!(
        tracker.0.load(std::sync::atomic::Ordering::SeqCst),
        "waker runs after retirement state commits and without lock reentry deadlock"
    );
    assert_eq!(
        std::pin::pin!(&mut wait).poll(&mut cx),
        Poll::Ready(AbortReason::Caller(
            "Facet publication scope is retired".into()
        ))
    );
}

#[test]
fn local_retirement_callbacks_are_weak_pruned_and_immediate_after_retirement() {
    let scope = FacetScope::new(ExecutionDomain::isolated());
    for _ in 0..16 {
        let callback: Rc<dyn Fn()> = Rc::new(|| {});
        scope.on_retire(&callback);
        assert_eq!(scope.0.retirement_callbacks.borrow().len(), 1);
    }
    let calls = Rc::new(Cell::new(0));
    let callback: Rc<dyn Fn()> = Rc::new({
        let scope = scope.clone();
        let calls = calls.clone();
        move || {
            assert!(scope.is_retired());
            assert!(scope.0.retirement_callbacks.borrow().is_empty());
            scope.retire();
            let immediate: Rc<dyn Fn()> = Rc::new({
                let calls = calls.clone();
                move || calls.set(calls.get() + 1)
            });
            scope.on_retire(&immediate);
            calls.set(calls.get() + 1);
        }
    });
    scope.on_retire(&callback);
    scope.retire();
    scope.retire();
    assert_eq!(calls.get(), 2);
    assert!(scope.0.retirement_callbacks.borrow().is_empty());
}

#[derive(Default)]
struct ProxyState {
    runtime: Option<WeakFacetRuntime>,
    singleton_view: Option<ServiceView>,
    observed_view: Option<ServiceView>,
    state_view: Option<StateMemberView>,
    lease: Option<InstanceLease>,
}

struct OwnedProxy {
    dropped: Rc<Cell<bool>>,
    scope: FacetScope,
    signal: AbortSignal,
    state: RefCell<ProxyState>,
}

impl Drop for OwnedProxy {
    fn drop(&mut self) {
        self.dropped.set(true);
    }
}

struct WeakRuntimeFixture {
    host: FacetHost,
    scope: FacetScope,
    signal: AbortSignal,
    dropped: Rc<Cell<bool>>,
    weak_runtime: WeakFacetRuntime,
    strong_runtime: Option<FacetRuntime>,
    retained_view: ServiceView,
    setup_input: IncomingState,
    runtime_input: IncomingState,
    external_provider: Option<crate::services::provider::RemoteServiceProvider>,
    external_binding_view: Option<ServiceView>,
}

struct LoopbackExternalSource {
    provider: crate::services::provider::RemoteServiceProvider,
    opened: Rc<RefCell<Option<crate::consumer::RemoteServiceBinding>>>,
}

impl RemoteServiceSource for LoopbackExternalSource {
    fn accepts_unavailable_services(&self) -> bool {
        false
    }

    fn catalogue(
        &self,
        _context: Context,
    ) -> LocalBoxFuture<Result<Vec<ServiceCatalogueEntry>, ChordError>> {
        boxed(std::future::ready(Ok(self.provider.catalogue().to_vec())))
    }

    fn open(&self, options: RemoteServiceSourceOpenOptions) -> Rc<dyn RemoteServices> {
        let binding = ok(crate::consumer::create_remote_service_binding(
            crate::consumer::RemoteServiceBindingOptions {
                services: options.services,
                transport: crate::services::loopback::create_loopback_service_transport(
                    &self.provider,
                ),
                bound: true,
                on_error: options.on_error,
                assert_access: Some(options.assert_access),
            },
        ));
        *self.opened.borrow_mut() = Some(binding.clone());
        Rc::new(binding)
    }
}

fn base_provider_facet(service: Service) -> FacetDef {
    let base_state = MutableReplicatedState::new(js("initial"));
    FacetDef {
        id: "base".into(),
        setup: FacetSetup::new(move |env| {
            let mut implementation = read_impl("ok");
            implementation.state("value", base_state.clone());
            env.provide(&service, implementation)
        }),
    }
}

fn install_proxy_handles(
    proxy: &OwnedProxy,
    runtime: &FacetRuntime,
    weak: WeakFacetRuntime,
) -> ServiceView {
    assert!(proxy.scope.is_attached());
    assert!(!proxy.signal.aborted());
    let view = ok(runtime.service(UseSlot(0)));
    let state_view = ok(view.state("value"));
    let lease = ok(runtime.spawn(SpawnerSlot(0), "k1", read_impl("k1")));
    let mut state = proxy.state.borrow_mut();
    state.runtime = Some(weak);
    state.singleton_view = Some(view.clone());
    state.state_view = Some(state_view);
    state.lease = Some(lease);
    view
}

struct ExternalBindingSetup {
    service: Service,
    provider: crate::services::provider::RemoteServiceProvider,
    source: Rc<dyn RemoteServiceSource>,
    opened: Rc<RefCell<Option<crate::consumer::RemoteServiceBinding>>>,
}

fn setup_external_binding() -> ExternalBindingSetup {
    let service = ok(define_service("test.weak.external"));
    let provider = ok(crate::services::provider::RemoteServiceProvider::new(vec![
        crate::services::provider::singleton_definition(service.clone()),
    ]));
    ok(provider.provide(&service, read_impl("external-ok")));
    let opened = Rc::new(RefCell::new(None));
    let source = Rc::new(LoopbackExternalSource {
        provider: provider.clone(),
        opened: Rc::clone(&opened),
    });
    ExternalBindingSetup {
        service,
        provider,
        source,
        opened,
    }
}

struct ProxyFixtureSlots {
    weak: Rc<RefCell<Option<WeakFacetRuntime>>>,
    strong: Rc<RefCell<Option<FacetRuntime>>>,
    view: Rc<RefCell<Option<ServiceView>>>,
    runtime_input: Rc<RefCell<Option<IncomingState>>>,
}

struct ProxyFacetSpec {
    base_service: Service,
    keyed_service: Service,
    external_service: Option<Service>,
    setup_state: PublishedState,
    keep_strong: bool,
}

fn build_proxy_facet(
    proxy: &Rc<OwnedProxy>,
    spec: ProxyFacetSpec,
    slots: &ProxyFixtureSlots,
) -> FacetDef {
    let weak_proxy = Rc::downgrade(proxy);
    let keep_strong = spec.keep_strong;
    let mut declarations = vec![
        Declaration::Own(sync_disposal({
            let proxy = Rc::clone(proxy);
            move || {
                let _keep_owned = &proxy;
                Ok(())
            }
        })),
        Declaration::Use {
            slot: UseSlot(0),
            service: spec.base_service,
        },
        Declaration::State {
            slot: StateSlot(0),
            state: spec.setup_state,
        },
        Declaration::ProvideMany {
            slot: SpawnerSlot(0),
            service: spec.keyed_service.clone(),
            contract: ok(InstanceContract::new(vec![(
                "read".into(),
                PreparedMemberKind::Method,
            )])),
        },
        Declaration::Observe {
            service: spec.keyed_service,
            handler: Rc::new({
                let weak_proxy = weak_proxy.clone();
                move |_runtime, view, _context| {
                    if let Some(proxy) = weak_proxy.upgrade() {
                        proxy.state.borrow_mut().observed_view = Some(view);
                    }
                }
            }),
        },
        Declaration::Activate(Box::new({
            let weak_slot = Rc::clone(&slots.weak);
            let strong_slot = Rc::clone(&slots.strong);
            let view_slot = Rc::clone(&slots.view);
            let runtime_input_slot = Rc::clone(&slots.runtime_input);
            move |runtime| {
                let weak = runtime.downgrade();
                assert!(!runtime.retirement_signal().aborted());
                assert!(format!("{weak:?}").starts_with("WeakFacetRuntime"));
                assert!(format!("{runtime:?}").contains("WeakFacetLifecycle"));
                *weak_slot.borrow_mut() = Some(weak.clone());
                if keep_strong {
                    *strong_slot.borrow_mut() = Some(runtime.clone());
                }
                *runtime_input_slot.borrow_mut() = Some(ok(
                    runtime.incoming_state(base_snapshot(10, "runtime"), no_error_reporter())
                ));
                if let Some(proxy) = weak_proxy.upgrade() {
                    *view_slot.borrow_mut() = Some(install_proxy_handles(&proxy, &runtime, weak));
                }
                boxed(async { Ok(()) })
            }
        })),
    ];
    if let Some(service) = spec.external_service {
        declarations.push(Declaration::Use {
            slot: UseSlot(1),
            service,
        });
    }
    ok(FacetDef::planned(
        "proxy-facet",
        proxy.scope.clone(),
        FacetPlan::new(declarations),
    ))
}

async fn setup_weak_runtime_fixture(keep_strong: bool, with_external: bool) -> WeakRuntimeFixture {
    let base_service = ok(define_service("test.weak.base"));
    let keyed_service = ok(define_local_service("test.weak.keyed"));
    let base_provider = base_provider_facet(base_service.clone());
    let external = with_external.then(setup_external_binding);
    let service_sources = external
        .as_ref()
        .map(|setup| vec![Rc::clone(&setup.source)])
        .unwrap_or_default();

    let scope = FacetScope::new(ExecutionDomain::isolated());
    let signal = scope.retirement_signal();
    let setup_input = ok(scope.incoming_state(base_snapshot(1, "setup"), no_error_reporter()));
    let dropped = Rc::new(Cell::new(false));
    let proxy = Rc::new(OwnedProxy {
        dropped: Rc::clone(&dropped),
        scope: scope.clone(),
        signal: signal.clone(),
        state: RefCell::new(ProxyState::default()),
    });
    let slots = ProxyFixtureSlots {
        weak: Rc::new(RefCell::new(None)),
        strong: Rc::new(RefCell::new(None)),
        view: Rc::new(RefCell::new(None)),
        runtime_input: Rc::new(RefCell::new(None)),
    };
    let planned = build_proxy_facet(
        &proxy,
        ProxyFacetSpec {
            base_service,
            keyed_service,
            external_service: external.as_ref().map(|setup| setup.service.clone()),
            setup_state: setup_input.source(),
            keep_strong,
        },
        &slots,
    );
    assert!(!scope.is_attached());
    drop(proxy);

    let host = ok(create_facet_host(FacetKernelOptions {
        facets: vec![base_provider, planned],
        service_sources,
        on_error: no_error_reporter(),
    })
    .await);
    assert!(scope.is_attached());
    assert!(!scope.is_retired());
    assert!(!dropped.get());

    let (external_provider, external_binding_view) = match external {
        Some(setup) => {
            let binding = some(setup.opened.borrow_mut().take());
            (
                Some(setup.provider),
                Some(ok(binding.use_service(&setup.service))),
            )
        }
        None => (None, None),
    };

    WeakRuntimeFixture {
        host,
        scope,
        signal,
        dropped,
        weak_runtime: some(slots.weak.borrow_mut().take()),
        strong_runtime: slots.strong.borrow_mut().take(),
        retained_view: some(slots.view.borrow_mut().take()),
        setup_input,
        runtime_input: some(slots.runtime_input.borrow_mut().take()),
        external_provider,
        external_binding_view,
    }
}

async fn assert_host_drop_retires_scope_and_fences_handles(fixture: WeakRuntimeFixture) {
    let WeakRuntimeFixture {
        host,
        scope,
        signal,
        dropped,
        weak_runtime,
        retained_view,
        setup_input,
        runtime_input,
        external_provider,
        external_binding_view,
        ..
    } = fixture;

    let mut wait = signal.wait();
    let tracker = Arc::new(WakerCell(
        std::sync::atomic::AtomicBool::new(false),
        signal.clone(),
    ));
    let waker = Waker::from(Arc::clone(&tracker));
    let mut cx = TaskContext::from_waker(&waker);
    assert_eq!(std::pin::pin!(&mut wait).poll(&mut cx), Poll::Pending);

    drop(host);
    assert!(
        dropped.get(),
        "dropping host releases owned proxy without reference cycles"
    );
    assert!(weak_runtime.upgrade().is_none());
    assert!(scope.is_retired());
    assert!(signal.aborted());
    assert!(
        tracker.0.load(std::sync::atomic::Ordering::SeqCst),
        "dropping host synchronously wakes retirement signal waiters"
    );
    assert_eq!(
        std::pin::pin!(&mut wait).poll(&mut cx),
        Poll::Ready(AbortReason::Caller(
            "Facet publication scope is retired".into()
        ))
    );
    assert!(matches!(
        setup_input.accept_with_status(
            &StatePublication {
                sequence: 2,
                ops: vec![Op::Replace(js("late-setup"))],
            },
            &background_context(),
        ),
        PublicationCommit::Rejected(_)
    ));
    assert!(matches!(
        runtime_input.accept_with_status(
            &StatePublication {
                sequence: 11,
                ops: vec![Op::Replace(js("late-runtime"))],
            },
            &background_context(),
        ),
        PublicationCommit::Rejected(_)
    ));
    let Err(error) = retained_view
        .call("read", vec![], background_context())
        .await
    else {
        unreachable!("retained view rejects after host drop")
    };
    assert!(error.to_string().contains("cannot be used while dead"));

    if let Some(external_view) = external_binding_view {
        let Err(error) = external_view
            .call("read", vec![], background_context())
            .await
        else {
            unreachable!("external binding access guard rejects after host drop")
        };
        assert!(
            error
                .to_string()
                .contains("Facet service targets cannot be used during dead")
        );
    }
    if let Some(provider) = external_provider {
        ok(provider.dispose());
    }
}

#[tokio::test]
async fn weak_facet_runtime_drops_without_cycles_on_host_drop() {
    let fixture = setup_weak_runtime_fixture(false, false).await;
    let upgraded = some(fixture.weak_runtime.upgrade());
    assert_eq!(ok(upgraded.state(StateSlot(0))).value(), Some(js("setup")));
    let active_view = ok(upgraded.service(UseSlot(0)));
    assert_eq!(
        ok(active_view.call("read", vec![], background_context()).await),
        Some(js("ok"))
    );
    drop(active_view);
    drop(upgraded);

    assert_host_drop_retires_scope_and_fences_handles(fixture).await;
}

#[tokio::test]
async fn host_drop_with_external_binding_retires_scope_and_fences_external_access() {
    let fixture = setup_weak_runtime_fixture(false, true).await;
    let external_view = some(fixture.external_binding_view.as_ref());
    assert_eq!(
        ok(external_view
            .call("read", vec![], background_context())
            .await),
        Some(js("external-ok"))
    );
    assert_host_drop_retires_scope_and_fences_handles(fixture).await;
}

#[tokio::test]
async fn weak_facet_runtime_clears_and_strong_runtime_rejects_after_dispose() {
    let mut fixture = setup_weak_runtime_fixture(true, false).await;
    ok(fixture.host.dispose().await);
    assert!(fixture.scope.is_retired());
    assert!(fixture.signal.aborted());
    assert!(fixture.dropped.get());

    let strong = some(fixture.strong_runtime.take());
    assert!(strong.service(UseSlot(0)).is_err());
    assert!(strong.state(StateSlot(0)).is_err());
    assert!(strong.replicated_state(JsonValue::Null).is_err());
    assert!(strong.own(sync_disposal(|| Ok(()))).is_err());
    assert!(
        strong
            .incoming_state(base_snapshot(2, "late"), no_error_reporter())
            .is_err()
    );
    assert!(
        strong
            .spawn(SpawnerSlot(0), "late", read_impl("late"))
            .is_err()
    );
    drop(strong);
    assert!(fixture.weak_runtime.upgrade().is_none());

    let Err(error) = fixture
        .retained_view
        .call("read", vec![], background_context())
        .await
    else {
        unreachable!("retained view rejects after disposal")
    };
    assert!(error.to_string().contains("cannot be used while dead"));
}

struct StaleObserverSource {
    service: Service,
    captured: Rc<RefCell<Option<KeyedViewHandler>>>,
}

struct StaleRemoteServices {
    captured: Rc<RefCell<Option<KeyedViewHandler>>>,
}

impl RemoteServices for StaleRemoteServices {
    fn use_service(&self, _service: &Service) -> Result<ServiceView, ChordError> {
        Err(ChordError::Message("unused".into()))
    }

    fn observe(
        &self,
        _service: &Service,
        handler: KeyedViewHandler,
    ) -> Result<Unsubscribe, ChordError> {
        *self.captured.borrow_mut() = Some(handler);
        Ok(Box::new(|| {}))
    }

    fn ready(&self, _context: Context) -> LocalBoxFuture<Result<(), ChordError>> {
        boxed(std::future::ready(Ok(())))
    }

    fn dispose(&self, _context: Context) -> LocalBoxFuture<Result<(), ChordError>> {
        boxed(std::future::ready(Ok(())))
    }
}

impl RemoteServiceSource for StaleObserverSource {
    fn accepts_unavailable_services(&self) -> bool {
        false
    }

    fn catalogue(
        &self,
        _context: Context,
    ) -> LocalBoxFuture<Result<Vec<ServiceCatalogueEntry>, ChordError>> {
        let entry = ServiceCatalogueEntry {
            service_id: self.service.id.clone(),
            mode: ServiceMode::Keyed,
        };
        boxed(std::future::ready(Ok(vec![entry])))
    }

    fn open(&self, _options: RemoteServiceSourceOpenOptions) -> Rc<dyn RemoteServices> {
        Rc::new(StaleRemoteServices {
            captured: Rc::clone(&self.captured),
        })
    }
}

#[tokio::test]
async fn stale_observer_callback_after_disposal_skips_dropped_runtime() {
    let keyed = ok(define_service("test.stale.observed"));
    let captured = Rc::new(RefCell::new(None));
    let source = Rc::new(StaleObserverSource {
        service: keyed.clone(),
        captured: Rc::clone(&captured),
    });
    let invocations = Rc::new(Cell::new(0_u32));
    let strong_runtime: Rc<RefCell<Option<FacetRuntime>>> = Rc::new(RefCell::new(None));
    let facet = ok(FacetDef::planned(
        "observer",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![
            Declaration::Observe {
                service: keyed.clone(),
                handler: Rc::new({
                    let invocations = Rc::clone(&invocations);
                    move |_runtime, _view, _context| {
                        invocations.set(invocations.get() + 1);
                    }
                }),
            },
            Declaration::Activate(Box::new({
                let strong_runtime = Rc::clone(&strong_runtime);
                move |runtime| {
                    *strong_runtime.borrow_mut() = Some(runtime);
                    boxed(async { Ok(()) })
                }
            })),
        ]),
    ));
    let host = ok(create_facet_host(FacetKernelOptions {
        facets: vec![facet],
        service_sources: vec![source],
        on_error: no_error_reporter(),
    })
    .await);
    let retained_runtime = some(strong_runtime.borrow_mut().take());
    ok(host.dispose().await);

    let handler = some(captured.borrow_mut().take());
    let slot = crate::handle::ServiceSlot::new(&keyed.id);
    handler(
        slot.view(crate::handle::allow_access()),
        background_context(),
    );
    assert_eq!(
        invocations.get(),
        0,
        "retained strong runtime must not admit observer delivery after disposal"
    );

    drop(retained_runtime);
    handler(
        slot.view(crate::handle::allow_access()),
        background_context(),
    );
    assert_eq!(
        invocations.get(),
        0,
        "dropped weak runtime skips late observer delivery"
    );
}

fn cutover_replacement_pair(dep: &Service, keyed: &Service) -> Vec<FacetDef> {
    let observer_v2 = ok(FacetDef::planned(
        "observer",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![
            Declaration::Provide {
                service: dep.clone(),
                implementation: read_impl("dep-v2"),
            },
            Declaration::Observe {
                service: keyed.clone(),
                handler: Rc::new(|_, _, _| {}),
            },
        ]),
    ));
    let blocker_v2 = ok(FacetDef::planned(
        "blocker",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![Declaration::Use {
            slot: UseSlot(0),
            service: dep.clone(),
        }]),
    ));
    vec![observer_v2, blocker_v2]
}

fn blocking_teardown_facet(
    dep: &Service,
    release_teardown: &Rc<tokio::sync::Notify>,
    teardown_entered: &Rc<Cell<bool>>,
) -> FacetDef {
    ok(FacetDef::planned(
        "blocker",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![
            Declaration::Use {
                slot: UseSlot(0),
                service: dep.clone(),
            },
            Declaration::Deactivate(Box::new({
                let release_teardown = Rc::clone(release_teardown);
                let teardown_entered = Rc::clone(teardown_entered);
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
        ]),
    ))
}

#[tokio::test]
async fn cutover_retired_observer_skips_late_callback_before_teardown_drains() {
    let keyed = ok(define_service("test.cutover.stale.keyed"));
    let dep = ok(define_service("test.cutover.stale.dep"));
    let captured = Rc::new(RefCell::new(None));
    let source = Rc::new(StaleObserverSource {
        service: keyed.clone(),
        captured: Rc::clone(&captured),
    });

    let observer_v1_scope = FacetScope::new(ExecutionDomain::isolated());
    let observer_v1_weak: Rc<RefCell<Option<WeakFacetRuntime>>> = Rc::new(RefCell::new(None));
    let observer_v1_disposed = Rc::new(Cell::new(false));
    let invocations = Rc::new(Cell::new(0_u32));
    let observer_v1 = ok(FacetDef::planned(
        "observer",
        observer_v1_scope.clone(),
        FacetPlan::new(vec![
            Declaration::Provide {
                service: dep.clone(),
                implementation: read_impl("dep-v1"),
            },
            Declaration::Observe {
                service: keyed.clone(),
                handler: Rc::new({
                    let invocations = Rc::clone(&invocations);
                    move |_runtime, _view, _context| {
                        invocations.set(invocations.get() + 1);
                    }
                }),
            },
            Declaration::Activate(Box::new({
                let observer_v1_weak = Rc::clone(&observer_v1_weak);
                move |runtime| {
                    *observer_v1_weak.borrow_mut() = Some(runtime.downgrade());
                    boxed(async { Ok(()) })
                }
            })),
            Declaration::Deactivate(Box::new({
                let observer_v1_disposed = Rc::clone(&observer_v1_disposed);
                move || {
                    observer_v1_disposed.set(true);
                    boxed(async { Ok(()) })
                }
            })),
        ]),
    ));

    let release_teardown = Rc::new(tokio::sync::Notify::new());
    let teardown_entered = Rc::new(Cell::new(false));
    let blocker_v1 = blocking_teardown_facet(&dep, &release_teardown, &teardown_entered);

    let host = ok(bounded(create_facet_host(FacetKernelOptions {
        facets: vec![blocker_v1, observer_v1],
        service_sources: vec![source],
        on_error: no_error_reporter(),
    }))
    .await);
    let observer_v1_handler = some(captured.borrow_mut().take());

    let reload = boxed({
        let host = host.clone();
        let replacements = cutover_replacement_pair(&dep, &keyed);
        async move { host.reload(replacements).await }
    });
    let Err(pending_reload) = crate::future::drive_once(reload) else {
        unreachable!("reload parks while blocker_v1 awaits teardown")
    };
    assert!(teardown_entered.get());
    assert!(!observer_v1_disposed.get());
    assert!(observer_v1_scope.is_retired());
    assert!(some(observer_v1_weak.borrow().as_ref()).upgrade().is_some());

    let slot = crate::handle::ServiceSlot::new(&keyed.id);
    observer_v1_handler(
        slot.view(crate::handle::allow_access()),
        background_context(),
    );
    assert_eq!(
        invocations.get(),
        0,
        "cutover-retired lifecycle must fence observation callbacks before draining starts"
    );

    release_teardown.notify_one();
    ok(bounded(pending_reload).await);
    assert!(observer_v1_disposed.get());
    ok(bounded(host.dispose()).await);
}

#[tokio::test]
async fn immediately_ready_keyed_observer_can_own_cleanup_once() {
    let keyed = ok(define_local_service("test.ready.observer.own"));
    let reported_errors = Rc::new(RefCell::new(Vec::<ChordError>::new()));
    let observed = Rc::new(Cell::new(0_u32));
    let cleanups = Rc::new(Cell::new(0_u32));

    let provider = ok(FacetDef::planned(
        "provider",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: keyed.clone(),
                contract: ok(InstanceContract::new(vec![(
                    "read".into(),
                    PreparedMemberKind::Method,
                )])),
            },
            Declaration::Activate(Box::new(|runtime| {
                let _lease = ok(runtime.spawn(SpawnerSlot(0), "existing", read_impl("ready")));
                boxed(async { Ok(()) })
            })),
        ]),
    ));

    let watcher = ok(FacetDef::planned(
        "observer",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![Declaration::Observe {
            service: keyed,
            handler: Rc::new({
                let observed = Rc::clone(&observed);
                let cleanups = Rc::clone(&cleanups);
                move |runtime, _view, _context| {
                    observed.set(observed.get() + 1);
                    let cleanups = Rc::clone(&cleanups);
                    ok(runtime.own(sync_disposal(move || {
                        cleanups.set(cleanups.get() + 1);
                        Ok(())
                    })));
                }
            }),
        }]),
    ));

    let host = ok(create_facet_host(FacetKernelOptions {
        facets: vec![watcher, provider],
        service_sources: vec![],
        on_error: Rc::new({
            let reported_errors = Rc::clone(&reported_errors);
            move |error| reported_errors.borrow_mut().push(error.clone())
        }),
    })
    .await);
    assert!(
        reported_errors.borrow().is_empty(),
        "immediately ready observer must not panic on RefCell reborrow: {:?}",
        reported_errors.borrow()
    );
    assert_eq!(observed.get(), 1);
    assert_eq!(cleanups.get(), 0);

    ok(host.dispose().await);
    assert_eq!(cleanups.get(), 1);
}

async fn bounded<F: Future>(future: F) -> F::Output {
    ok(tokio::time::timeout(std::time::Duration::from_secs(5), future).await)
}

#[derive(Default)]
struct DropCallbackProbe {
    scope_retired: Cell<bool>,
    signal_aborted: Cell<bool>,
    deactivate_ran: Cell<bool>,
    commit: RefCell<Option<PublicationCommit>>,
}

fn drop_probe_provider(
    keyed: Service,
    scope: FacetScope,
    state: PublishedState,
    deactivate_ran: Rc<Cell<bool>>,
    runtime_slot: Rc<RefCell<Option<FacetRuntime>>>,
) -> FacetDef {
    ok(FacetDef::planned(
        "provider",
        scope,
        FacetPlan::new(vec![
            Declaration::State {
                slot: StateSlot(0),
                state,
            },
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: keyed,
                contract: ok(InstanceContract::new(vec![(
                    "read".into(),
                    PreparedMemberKind::Method,
                )])),
            },
            Declaration::Deactivate(Box::new(move || {
                deactivate_ran.set(true);
                boxed(async { Ok(()) })
            })),
            Declaration::Activate(Box::new(move |runtime| {
                *runtime_slot.borrow_mut() = Some(runtime);
                boxed(async { Ok(()) })
            })),
        ]),
    ))
}

#[tokio::test]
async fn kernel_drop_during_spawn_callback_retires_scope_before_spawn_returns() {
    let keyed = ok(define_local_service("test.drop.during.spawn.keyed"));
    let provider_scope = FacetScope::new(ExecutionDomain::isolated());
    let provider_signal = provider_scope.retirement_signal();
    let provider_input = Rc::new(ok(
        provider_scope.incoming_state(base_snapshot(1, "init"), no_error_reporter())
    ));
    let provider_runtime: Rc<RefCell<Option<FacetRuntime>>> = Rc::new(RefCell::new(None));
    let deactivate_ran = Rc::new(Cell::new(false));
    let host_slot: Rc<RefCell<Option<FacetHost>>> = Rc::new(RefCell::new(None));
    let probe = Rc::new(DropCallbackProbe::default());
    let reported_errors: Rc<RefCell<Vec<ChordError>>> = Rc::new(RefCell::new(Vec::new()));

    let provider = drop_probe_provider(
        keyed.clone(),
        provider_scope.clone(),
        provider_input.source(),
        Rc::clone(&deactivate_ran),
        Rc::clone(&provider_runtime),
    );

    let observer = ok(FacetDef::planned(
        "observer",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![Declaration::Observe {
            service: keyed,
            handler: Rc::new({
                let host_slot = Rc::clone(&host_slot);
                let provider_scope = provider_scope.clone();
                let provider_signal = provider_signal.clone();
                let provider_input = Rc::clone(&provider_input);
                let deactivate_ran = Rc::clone(&deactivate_ran);
                let probe = Rc::clone(&probe);
                move |_runtime, _view, _context| {
                    drop(host_slot.borrow_mut().take());
                    probe.scope_retired.set(provider_scope.is_retired());
                    probe.signal_aborted.set(provider_signal.aborted());
                    probe.deactivate_ran.set(deactivate_ran.get());
                    *probe.commit.borrow_mut() = Some(provider_input.accept_with_status(
                        &StatePublication {
                            sequence: 2,
                            ops: vec![Op::Replace(js("after-kernel-drop"))],
                        },
                        &background_context(),
                    ));
                }
            }),
        }]),
    ));

    let host = ok(bounded(create_facet_host(FacetKernelOptions {
        facets: vec![observer, provider],
        service_sources: vec![],
        on_error: Rc::new({
            let reported_errors = Rc::clone(&reported_errors);
            move |error| reported_errors.borrow_mut().push(error.clone())
        }),
    }))
    .await);
    *host_slot.borrow_mut() = Some(host);

    let runtime = some(provider_runtime.borrow_mut().take());
    let spawn_result = runtime.spawn(SpawnerSlot(0), "trigger", read_impl("v1"));

    assert!(
        reported_errors.borrow().is_empty(),
        "spawn callback dropping host must not panic: {:?}",
        reported_errors.borrow()
    );
    assert!(host_slot.borrow().is_none());
    assert!(probe.scope_retired.get());
    assert!(probe.signal_aborted.get());
    assert!(!probe.deactivate_ran.get());
    assert!(!deactivate_ran.get());
    assert!(
        matches!(
            probe.commit.borrow().as_ref(),
            Some(PublicationCommit::Rejected(_))
        ),
        "retained ingress must reject immediately after kernel drop before spawn returns"
    );
    assert!(spawn_result.is_err());
}

struct PanickingWaker;

impl Wake for PanickingWaker {
    #[expect(
        clippy::panic,
        reason = "test fixture verifies AbortSignal::abort isolates panicking retirement wakers"
    )]
    fn wake(self: Arc<Self>) {
        panic!("retirement waker boom");
    }
}

fn arm_healthy_waiter(signal: &AbortSignal) -> (crate::context::WaitAborted, Arc<WakerCell>) {
    let mut wait = signal.wait();
    let tracker = Arc::new(WakerCell(
        std::sync::atomic::AtomicBool::new(false),
        signal.clone(),
    ));
    let waker = Waker::from(Arc::clone(&tracker));
    let mut cx = TaskContext::from_waker(&waker);
    assert_eq!(std::pin::pin!(&mut wait).poll(&mut cx), Poll::Pending);
    (wait, tracker)
}

#[tokio::test]
async fn panicking_retirement_waker_does_not_unwind_kernel_drop_or_block_healthy_waiters() {
    let first_scope = FacetScope::new(ExecutionDomain::isolated());
    let second_scope = FacetScope::new(ExecutionDomain::isolated());
    let first_signal = first_scope.retirement_signal();
    let second_signal = second_scope.retirement_signal();

    let first = ok(FacetDef::planned(
        "first",
        first_scope.clone(),
        FacetPlan::new(vec![]),
    ));
    let second = ok(FacetDef::planned(
        "second",
        second_scope.clone(),
        FacetPlan::new(vec![]),
    ));
    let host = ok(bounded(create_facet_host(FacetKernelOptions {
        facets: vec![first, second],
        service_sources: vec![],
        on_error: no_error_reporter(),
    }))
    .await);

    let (mut before_wait, before_tracker) = arm_healthy_waiter(&first_signal);
    let mut panic_wait = first_signal.wait();
    let panic_waker = Waker::from(Arc::new(PanickingWaker));
    let mut panic_cx = TaskContext::from_waker(&panic_waker);
    assert_eq!(
        std::pin::pin!(&mut panic_wait).poll(&mut panic_cx),
        Poll::Pending
    );
    let (mut after_wait, after_tracker) = arm_healthy_waiter(&first_signal);
    let (mut second_wait, second_tracker) = arm_healthy_waiter(&second_signal);

    drop(host);

    assert!(first_scope.is_retired());
    assert!(second_scope.is_retired());
    assert!(before_tracker.0.load(std::sync::atomic::Ordering::SeqCst));
    assert!(
        after_tracker.0.load(std::sync::atomic::Ordering::SeqCst),
        "later healthy waiter on the same signal must still be notified"
    );
    assert!(
        second_tracker.0.load(std::sync::atomic::Ordering::SeqCst),
        "later facet scope must still retire during KernelCore drop"
    );

    let expected = Poll::Ready(AbortReason::Caller(
        "Facet publication scope is retired".into(),
    ));
    let noop = Waker::noop();
    let mut noop_cx = TaskContext::from_waker(noop);
    assert_eq!(
        std::pin::pin!(&mut before_wait).poll(&mut noop_cx),
        expected
    );
    assert_eq!(std::pin::pin!(&mut panic_wait).poll(&mut noop_cx), expected);
    assert_eq!(std::pin::pin!(&mut after_wait).poll(&mut noop_cx), expected);
    assert_eq!(
        std::pin::pin!(&mut second_wait).poll(&mut noop_cx),
        expected
    );
}
