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
use crate::services::state::StateSnapshot;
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
        // Verifies AbortSignal drops its lock before waking registered wakers.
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

async fn setup_weak_runtime_fixture(keep_strong: bool) -> WeakRuntimeFixture {
    let base_service = ok(define_service("test.weak.base"));
    let keyed_service = ok(define_local_service("test.weak.keyed"));
    let base_provider = base_provider_facet(base_service.clone());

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
    let weak_proxy = Rc::downgrade(&proxy);
    let weak_slot: Rc<RefCell<Option<WeakFacetRuntime>>> = Rc::new(RefCell::new(None));
    let strong_slot: Rc<RefCell<Option<FacetRuntime>>> = Rc::new(RefCell::new(None));
    let view_slot: Rc<RefCell<Option<ServiceView>>> = Rc::new(RefCell::new(None));

    let planned = ok(FacetDef::planned(
        "proxy-facet",
        scope.clone(),
        FacetPlan::new(vec![
            Declaration::Own(sync_disposal({
                let proxy = Rc::clone(&proxy);
                move || {
                    let _keep_owned = &proxy;
                    Ok(())
                }
            })),
            Declaration::Use {
                slot: UseSlot(0),
                service: base_service,
            },
            Declaration::State {
                slot: StateSlot(0),
                state: setup_input.source(),
            },
            Declaration::ProvideMany {
                slot: SpawnerSlot(0),
                service: keyed_service.clone(),
                contract: ok(InstanceContract::new(vec![(
                    "read".into(),
                    PreparedMemberKind::Method,
                )])),
            },
            Declaration::Observe {
                service: keyed_service,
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
                let weak_slot = Rc::clone(&weak_slot);
                let strong_slot = Rc::clone(&strong_slot);
                let view_slot = Rc::clone(&view_slot);
                move |runtime| {
                    let weak = runtime.downgrade();
                    assert!(!runtime.retirement_signal().aborted());
                    assert!(format!("{weak:?}").starts_with("WeakFacetRuntime"));
                    assert!(format!("{runtime:?}").contains("WeakFacetLifecycle"));
                    *weak_slot.borrow_mut() = Some(weak.clone());
                    if keep_strong {
                        *strong_slot.borrow_mut() = Some(runtime.clone());
                    }
                    if let Some(proxy) = weak_proxy.upgrade() {
                        *view_slot.borrow_mut() =
                            Some(install_proxy_handles(&proxy, &runtime, weak));
                    }
                    boxed(async { Ok(()) })
                }
            })),
        ]),
    ));
    assert!(!scope.is_attached());
    drop(proxy);

    let host = ok(create_facet_host(FacetKernelOptions {
        facets: vec![base_provider, planned],
        service_sources: vec![],
        on_error: no_error_reporter(),
    })
    .await);
    assert!(scope.is_attached());
    assert!(!scope.is_retired());
    assert!(!dropped.get());

    WeakRuntimeFixture {
        host,
        scope,
        signal,
        dropped,
        weak_runtime: some(weak_slot.borrow_mut().take()),
        strong_runtime: strong_slot.borrow_mut().take(),
        retained_view: some(view_slot.borrow_mut().take()),
    }
}

#[tokio::test]
async fn weak_facet_runtime_drops_without_cycles_on_host_drop() {
    let fixture = setup_weak_runtime_fixture(false).await;
    let upgraded = some(fixture.weak_runtime.upgrade());
    assert_eq!(ok(upgraded.state(StateSlot(0))).value(), Some(js("setup")));
    let active_view = ok(upgraded.service(UseSlot(0)));
    assert_eq!(
        ok(active_view.call("read", vec![], background_context()).await),
        Some(js("ok"))
    );
    drop(active_view);
    drop(upgraded);

    drop(fixture.host);
    assert!(
        fixture.dropped.get(),
        "dropping host releases owned proxy without reference cycles"
    );
    assert!(fixture.weak_runtime.upgrade().is_none());
    let Err(error) = fixture
        .retained_view
        .call("read", vec![], background_context())
        .await
    else {
        unreachable!("retained view rejects after host drop")
    };
    assert!(error.to_string().contains("cannot be used while dead"));
}

#[tokio::test]
async fn weak_facet_runtime_clears_and_strong_runtime_rejects_after_dispose() {
    let mut fixture = setup_weak_runtime_fixture(true).await;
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
    let facet = ok(FacetDef::planned(
        "observer",
        FacetScope::new(ExecutionDomain::isolated()),
        FacetPlan::new(vec![Declaration::Observe {
            service: keyed.clone(),
            handler: Rc::new({
                let invocations = Rc::clone(&invocations);
                move |_runtime, _view, _context| {
                    invocations.set(invocations.get() + 1);
                }
            }),
        }]),
    ));
    let host = ok(create_facet_host(FacetKernelOptions {
        facets: vec![facet],
        service_sources: vec![source],
        on_error: no_error_reporter(),
    })
    .await);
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
        "dropped weak runtime skips late observer delivery"
    );
}
