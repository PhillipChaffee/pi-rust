//! Checked synchronous declarations over the ordinary facet environment.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::{Rc, Weak};

use crate::context::{AbortController, AbortSignal, Context};
use crate::errors::ChordError;
use crate::future::LocalBoxFuture;
use crate::handle::{Disposal, ErrorReporter, ServiceImplementation, ServiceView};
use crate::services::state::{
    IncomingState, MutableReplicatedState, PublishedState, StateSnapshot,
};
use crate::types::{FacetDef, FacetSetup, FacetSetupKind, JsonValue, Service, ServiceMode};

use super::host::{FacetEnvironment, StagedServiceSpawner, TeardownCallback, WeakFacetLifecycle};

/// Execution locality is object identity, not an adapter-supplied process number.
#[derive(Clone, Debug)]
pub struct ExecutionDomain(Rc<()>);

thread_local! {
    static HOST_DOMAIN: ExecutionDomain = ExecutionDomain::isolated();
}

impl ExecutionDomain {
    /// Creates an independent locality shared only by clones of this token.
    #[must_use]
    pub fn isolated() -> Self {
        Self(Rc::new(()))
    }

    pub(crate) fn host() -> Self {
        HOST_DOMAIN.with(Clone::clone)
    }

    pub(crate) fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

/// Revocation belongs to a facet, never to all facets sharing a domain.
#[derive(Clone, Debug)]
pub struct FacetScope(Rc<ScopeInner>);

#[derive(Debug)]
struct ScopeInner {
    domain: ExecutionDomain,
    retirement: AbortController,
    claimed: Cell<bool>,
    attached: Cell<bool>,
    retirement_callbacks: RefCell<Vec<Weak<dyn Fn()>>>,
}

impl FacetScope {
    /// Creates a fresh preparation generation in `domain`.
    #[must_use]
    pub fn new(domain: ExecutionDomain) -> Self {
        Self(Rc::new(ScopeInner {
            domain,
            retirement: AbortController::new(),
            claimed: Cell::new(false),
            attached: Cell::new(false),
            retirement_callbacks: RefCell::new(Vec::new()),
        }))
    }

    /// Hydrates a child-authoritative source without creating a host writer.
    ///
    /// # Errors
    /// Rejects retired scopes or an invalid initial base batch.
    pub fn incoming_state(
        &self,
        initial: StateSnapshot,
        reporter: ErrorReporter,
    ) -> Result<IncomingState, ChordError> {
        self.assert_live()?;
        IncomingState::new(self.clone(), initial, reporter)
    }

    /// Whether replay or abandonment has attached this scope to a facet
    /// environment.
    #[must_use]
    pub fn is_attached(&self) -> bool {
        self.0.attached.get()
    }

    /// Whether this scope has retired.
    #[must_use]
    pub fn is_retired(&self) -> bool {
        self.0.retirement.signal().aborted()
    }

    /// Read-only signal backed by this scope's single retirement state.
    ///
    /// Fires synchronously when cutover, disposal, abandonment, or host abort
    /// retires the scope so downstream owners can fence before teardown effects
    /// finish draining.
    #[must_use]
    pub fn retirement_signal(&self) -> AbortSignal {
        self.0.retirement.signal().clone()
    }

    pub(crate) fn domain(&self) -> ExecutionDomain {
        self.0.domain.clone()
    }

    pub(crate) fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn assert_live(&self) -> Result<(), ChordError> {
        if self.is_retired() {
            return Err(error("Facet publication scope is retired"));
        }
        Ok(())
    }

    pub(crate) fn claim(&self) -> Result<(), ChordError> {
        self.assert_live()?;
        if self.0.claimed.replace(true) {
            return Err(error("Facet preparation scope is already claimed"));
        }
        Ok(())
    }

    pub(crate) fn attach(&self) -> Result<(), ChordError> {
        self.assert_live()?;
        if self.0.attached.replace(true) {
            return Err(error("Facet preparation scope is already attached"));
        }
        Ok(())
    }

    pub(crate) fn on_retire(&self, callback: &Rc<dyn Fn()>) {
        if self.is_retired() {
            callback();
            return;
        }
        let mut callbacks = self.0.retirement_callbacks.borrow_mut();
        callbacks.retain(|callback| callback.strong_count() != 0);
        callbacks.push(Rc::downgrade(callback));
    }

    pub(crate) fn retire(&self) {
        if self.is_retired() {
            return;
        }
        self.0
            .retirement
            .abort("Facet publication scope is retired");
        let callbacks = std::mem::take(&mut *self.0.retirement_callbacks.borrow_mut());
        for callback in callbacks {
            if let Some(callback) = callback.upgrade() {
                callback();
            }
        }
    }
}

/// Typed result slot for a declared singleton requirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UseSlot(pub u32);

/// Typed result slot for a declared keyed provision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpawnerSlot(pub u32);

/// Typed result slot for setup-created or incoming publication state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateSlot(pub u32);

/// Member contracts distinguish raw values from replicated state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedMemberKind {
    /// Serializable method boundary.
    Method,
    /// Read-only publication boundary.
    State,
    /// Actual object confined to its execution domain.
    LocalValue,
}

/// A checked keyed shape is required before instances exist, so graph validation
/// can reject unsupported object edges before activation.
#[derive(Clone, Debug)]
pub struct InstanceContract(Vec<(String, PreparedMemberKind)>);

impl InstanceContract {
    /// Checks member identities without first collapsing duplicate names.
    ///
    /// # Errors
    /// Rejects empty shapes, empty names, or duplicate members.
    pub fn new(mut members: Vec<(String, PreparedMemberKind)>) -> Result<Self, ChordError> {
        members.sort_by(|left, right| left.0.cmp(&right.0));
        if members.is_empty()
            || members.iter().any(|(name, _)| name.trim().is_empty())
            || members.windows(2).any(|pair| pair[0].0 == pair[1].0)
        {
            return Err(error("Invalid instance member contract"));
        }
        Ok(Self(members))
    }

    pub(crate) fn has_values(&self) -> bool {
        self.0
            .iter()
            .any(|(_, kind)| *kind == PreparedMemberKind::LocalValue)
    }

    pub(crate) fn check(&self, implementation: &ServiceImplementation) -> Result<(), ChordError> {
        use crate::handle::ServiceMember;
        let actual: Vec<_> = implementation
            .members()
            .map(|(name, member)| {
                let kind = match member {
                    ServiceMember::Method(_) => PreparedMemberKind::Method,
                    ServiceMember::State(_) => PreparedMemberKind::State,
                    ServiceMember::Value(_) | ServiceMember::DomainValue(_, _) => {
                        PreparedMemberKind::LocalValue
                    }
                };
                (name.clone(), kind)
            })
            .collect();
        if actual != self.0 {
            return Err(error(
                "Keyed implementation does not match its checked member contract",
            ));
        }
        Ok(())
    }
}

/// Activation can use resources, but cannot add graph edges or setup hooks.
pub type PlannedActivation = Box<dyn Fn(FacetRuntime) -> LocalBoxFuture<Result<(), ChordError>>>;

/// Observation starts before activation hooks, so it receives runtime grants directly.
pub type PlannedObservation = Rc<dyn Fn(FacetRuntime, ServiceView, Context)>;

/// Every declaration replays in registration order, including cleanup effects.
pub enum Declaration {
    /// Installs a singleton with its already-resolved members.
    Provide {
        /// Identity and catalogue locality.
        service: Service,
        /// Bound methods, publications, or domain-local objects.
        implementation: ServiceImplementation,
    },
    /// Declares the only graph authority required for later keyed spawns.
    ProvideMany {
        /// Runtime spawn capability destination.
        slot: SpawnerSlot,
        /// Identity and catalogue locality.
        service: Service,
        /// Shape checked before activation and on every spawn.
        contract: InstanceContract,
    },
    /// Acquires a lifecycle-gated singleton view.
    Use {
        /// Runtime requirement destination.
        slot: UseSlot,
        /// Identity and catalogue locality.
        service: Service,
    },
    /// Defers observation until activation.
    Observe {
        /// Keyed identity and catalogue locality.
        service: Service,
        /// Receives lifecycle-fenced views, not unrestricted implementations.
        handler: PlannedObservation,
    },
    /// Installs a scope-checked read slot for an initialized publication without
    /// claiming its independently retiring publication owner.
    State {
        /// Runtime read-only state destination.
        slot: StateSlot,
        /// Already-hydrated source belonging to this preparation scope.
        state: PublishedState,
    },
    /// Creates an ordinary local producer during setup.
    LocalState {
        /// Runtime read-only state destination.
        slot: StateSlot,
        /// Local producer baseline.
        initial: JsonValue,
    },
    /// Registers one owned lease in the existing reverse effect stack.
    Own(Disposal),
    /// Registers awaitable initialization.
    Activate(PlannedActivation),
    /// Registers final cleanup in declaration order.
    Deactivate(TeardownCallback),
}

/// Unchecked input; only `FacetDef::planned` can install it.
pub struct FacetPlan {
    declarations: Vec<Declaration>,
}

impl std::fmt::Debug for Declaration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Self::Provide { .. } => "Provide",
            Self::ProvideMany { .. } => "ProvideMany",
            Self::Use { .. } => "Use",
            Self::Observe { .. } => "Observe",
            Self::State { .. } => "State",
            Self::LocalState { .. } => "LocalState",
            Self::Own(_) => "Own",
            Self::Activate(_) => "Activate",
            Self::Deactivate(_) => "Deactivate",
        };
        f.debug_tuple(kind).finish_non_exhaustive()
    }
}

impl std::fmt::Debug for FacetPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FacetPlan")
            .field("declarations", &self.declarations)
            .finish()
    }
}

impl FacetPlan {
    /// Keeps declaration order intact until validation and replay.
    #[must_use]
    pub const fn new(declarations: Vec<Declaration>) -> Self {
        Self { declarations }
    }
}

pub(crate) struct CheckedPlan {
    scope: FacetScope,
    declarations: Vec<Declaration>,
}

impl CheckedPlan {
    fn check(scope: FacetScope, plan: FacetPlan) -> Result<Self, ChordError> {
        scope.assert_live()?;
        let mut services = HashMap::new();
        let mut provisions = HashSet::new();
        let mut uses = HashSet::new();
        let mut spawners = HashSet::new();
        let mut states = HashSet::new();
        for declaration in &plan.declarations {
            let service = match declaration {
                Declaration::Provide {
                    service,
                    implementation,
                } => {
                    if !provisions.insert(service.id.clone()) {
                        return Err(error("Duplicate service provision"));
                    }
                    implementation.check_preparation(&scope)?;
                    if !service.local {
                        crate::handle::validate_remote_implementation(&service.id, implementation)?;
                    }
                    Some(service)
                }
                Declaration::ProvideMany {
                    slot,
                    service,
                    contract,
                } => {
                    if !provisions.insert(service.id.clone()) || !spawners.insert(*slot) {
                        return Err(error("Duplicate keyed provision or spawner slot"));
                    }
                    if !service.local && contract.has_values() {
                        return Err(error("Remote keyed contract contains local values"));
                    }
                    Some(service)
                }
                Declaration::Use { slot, service } => {
                    if !uses.insert(*slot) {
                        return Err(error("Duplicate requirement slot"));
                    }
                    Some(service)
                }
                Declaration::Observe { service, .. } => Some(service),
                Declaration::State { slot, state } => {
                    if !states.insert(*slot) {
                        return Err(error("Duplicate state slot"));
                    }
                    state.check_scope(&scope)?;
                    state.snapshot()?;
                    None
                }
                Declaration::LocalState { slot, .. } => {
                    if !states.insert(*slot) {
                        return Err(error("Duplicate state slot"));
                    }
                    None
                }
                Declaration::Own(_) | Declaration::Activate(_) | Declaration::Deactivate(_) => None,
            };
            if let Some(service) = service {
                let mode = match declaration {
                    Declaration::ProvideMany { .. } | Declaration::Observe { .. } => {
                        ServiceMode::Keyed
                    }
                    _ => ServiceMode::Singleton,
                };
                if service.id.trim().is_empty() {
                    return Err(error("Service identity must not be empty"));
                }
                crate::api::define_service(&service.id)?;
                if let Some(previous) = services.insert(service.id.clone(), (service.local, mode))
                    && previous != (service.local, mode)
                {
                    return Err(error("Inconsistent service locality or mode"));
                }
            }
        }
        Ok(Self {
            scope,
            declarations: plan.declarations,
        })
    }

    fn replay(self, env: &mut FacetEnvironment) -> Result<(), ChordError> {
        env.attach_scope(self.scope.clone())?;
        let runtime = FacetRuntime::new(env.weak_lifecycle(), self.scope);
        env.install_planned_runtime(runtime.inner());
        let mut declarations = self.declarations.into_iter();
        while let Some(declaration) = declarations.next() {
            let result = (|| {
                match declaration {
                    Declaration::Provide {
                        service,
                        implementation,
                    } => env.provide(&service, implementation)?,
                    Declaration::ProvideMany {
                        slot,
                        service,
                        contract,
                    } => {
                        let spawner = env.provide_many(&service)?;
                        *spawner.contract.borrow_mut() = Some(contract);
                        runtime.0.spawners.borrow_mut().insert(slot, spawner);
                    }
                    Declaration::Use { slot, service } => {
                        runtime
                            .0
                            .services
                            .borrow_mut()
                            .insert(slot, env.use_service(&service)?);
                    }
                    Declaration::Observe { service, handler } => {
                        let weak_runtime = runtime.downgrade();
                        env.observe_service(
                            &service,
                            Rc::new(move |view, context| {
                                if let Some(runtime) = weak_runtime.upgrade() {
                                    handler(runtime, view, context);
                                }
                            }),
                        )?;
                    }
                    Declaration::State { slot, state } => {
                        state.check_scope(&runtime.0.scope)?;
                        state.snapshot()?;
                        runtime.0.states.borrow_mut().insert(slot, state);
                    }
                    Declaration::LocalState { slot, initial } => {
                        runtime
                            .0
                            .states
                            .borrow_mut()
                            .insert(slot, env.replicated_state(initial)?.into());
                    }
                    Declaration::Own(disposal) => env.own(disposal)?,
                    Declaration::Activate(callback) => {
                        env.on_activate(Box::new(move |env| match env.planned_runtime() {
                            Ok(runtime) => callback(runtime),
                            Err(error) => crate::future::boxed(std::future::ready(Err(error))),
                        }))?;
                    }
                    Declaration::Deactivate(callback) => env.on_deactivate(callback)?,
                }
                Ok(())
            })();
            if let Err(error) = result {
                let mut errors = vec![error];
                for pending in declarations {
                    let result = match pending {
                        Declaration::Own(disposal) => env.own(disposal),
                        Declaration::Deactivate(callback) => env.on_deactivate(callback),
                        _ => Ok(()),
                    };
                    if let Err(error) = result {
                        errors.push(error);
                    }
                }
                return Err(ChordError::Aggregate(
                    errors,
                    "Checked facet replay failed".into(),
                ));
            }
        }
        Ok(())
    }

    fn abandon(self, env: &mut FacetEnvironment) -> Result<(), ChordError> {
        env.attach_scope(self.scope)?;
        for declaration in self.declarations {
            match declaration {
                Declaration::Own(disposal) => env.own(disposal)?,
                Declaration::Deactivate(callback) => env.on_deactivate(callback)?,
                _ => {}
            }
        }
        Ok(())
    }
}

impl FacetSetup {
    /// Creates a reusable synchronous setup callback.
    pub fn new(
        callback: impl Fn(&mut FacetEnvironment) -> Result<(), ChordError> + 'static,
    ) -> Self {
        Self(Rc::new(FacetSetupKind::Callback(Box::new(callback))))
    }

    /// Compares setup ownership, including shared claim-once generations.
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn run(&self, env: &mut FacetEnvironment) -> Result<(), ChordError> {
        match &*self.0 {
            FacetSetupKind::Callback(callback) => callback(env),
            FacetSetupKind::Planned(checked) => checked
                .borrow_mut()
                .take()
                .ok_or_else(|| error("Checked facet generation has already been claimed"))?
                .replay(env),
        }
    }

    pub(crate) fn abandon(&self, env: &mut FacetEnvironment) -> Result<(), ChordError> {
        if let FacetSetupKind::Planned(checked) = &*self.0
            && let Some(checked) = checked.borrow_mut().take()
        {
            checked.abandon(env)?;
        }
        Ok(())
    }
}

impl FacetDef {
    /// Checks the complete plan and retains its cleanup until replay or abandonment.
    /// A checked generation is claim-once; reload loaders prepare fresh scopes.
    ///
    /// # Errors
    /// Rejects malformed declarations, foreign state ownership, or empty IDs.
    pub fn planned(
        id: impl Into<String>,
        scope: FacetScope,
        plan: FacetPlan,
    ) -> Result<Self, ChordError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(error("Facet identity must not be empty"));
        }
        let checked = CheckedPlan::check(scope, plan)?;
        checked.scope.claim()?;
        Ok(Self {
            id,
            setup: FacetSetup(Rc::new(FacetSetupKind::Planned(RefCell::new(Some(
                checked,
            ))))),
        })
    }
}

#[derive(Debug)]
pub(super) struct FacetRuntimeInner {
    lifecycle: WeakFacetLifecycle,
    scope: FacetScope,
    services: RefCell<HashMap<UseSlot, ServiceView>>,
    spawners: RefCell<HashMap<SpawnerSlot, Rc<StagedServiceSpawner>>>,
    states: RefCell<HashMap<StateSlot, PublishedState>>,
}

/// Restricted active resource capabilities over the same record and lifecycle.
#[derive(Clone, Debug)]
pub struct FacetRuntime(Rc<FacetRuntimeInner>);

/// Non-owning handle to an installed facet's [`FacetRuntime`].
///
/// Retained bridge or proxy objects hold a weak handle so they do not form a
/// reference cycle back through owned facet disposal effects.
#[derive(Clone, Debug)]
pub struct WeakFacetRuntime(Weak<FacetRuntimeInner>);

impl WeakFacetRuntime {
    /// Upgrades to the active runtime handle while this facet remains installed.
    #[must_use]
    pub fn upgrade(&self) -> Option<FacetRuntime> {
        self.0.upgrade().map(FacetRuntime)
    }
}

impl FacetRuntime {
    fn new(lifecycle: WeakFacetLifecycle, scope: FacetScope) -> Self {
        Self(Rc::new(FacetRuntimeInner {
            lifecycle,
            scope,
            services: RefCell::new(HashMap::new()),
            spawners: RefCell::new(HashMap::new()),
            states: RefCell::new(HashMap::new()),
        }))
    }

    pub(super) const fn from_inner(inner: Rc<FacetRuntimeInner>) -> Self {
        Self(inner)
    }

    fn inner(&self) -> Rc<FacetRuntimeInner> {
        Rc::clone(&self.0)
    }

    /// Creates a non-owning handle that upgrades only while this facet remains
    /// installed.
    #[must_use]
    pub fn downgrade(&self) -> WeakFacetRuntime {
        WeakFacetRuntime(Rc::downgrade(&self.0))
    }

    /// Read-only signal backed by this facet's single scope retirement state.
    #[must_use]
    pub fn retirement_signal(&self) -> AbortSignal {
        self.0.scope.retirement_signal()
    }

    /// Uses a real local object only through a matching domain grant.
    ///
    /// # Errors
    /// Rejects inactive facets, nonlocal members, or mismatched domains.
    pub fn with_value<R>(
        &self,
        view: &ServiceView,
        member: &str,
        read: impl FnOnce(&dyn std::any::Any) -> R,
    ) -> Result<R, ChordError> {
        self.0.lifecycle.assert_active()?;
        view.with_domain_value(&self.0.scope.domain(), member, read)
    }

    /// Resolves a declared requirement; the view retains its lifecycle gate.
    ///
    /// # Errors
    /// Rejects an unknown slot or an inactive facet.
    pub fn service(&self, slot: UseSlot) -> Result<ServiceView, ChordError> {
        self.0.lifecycle.assert_active()?;
        self.0
            .services
            .borrow()
            .get(&slot)
            .cloned()
            .ok_or_else(|| error("Unknown requirement slot"))
    }

    /// Reads a setup publication without granting incoming write authority.
    ///
    /// # Errors
    /// Rejects an unknown slot or an inactive facet.
    pub fn state(&self, slot: StateSlot) -> Result<PublishedState, ChordError> {
        self.0.lifecycle.assert_active()?;
        self.0
            .states
            .borrow()
            .get(&slot)
            .cloned()
            .ok_or_else(|| error("Unknown state slot"))
    }

    /// Creates a child-authoritative runtime state owned by this facet.
    ///
    /// # Errors
    /// Rejects inactive facets or malformed bases.
    pub fn incoming_state(
        &self,
        initial: StateSnapshot,
        reporter: ErrorReporter,
    ) -> Result<IncomingState, ChordError> {
        self.0.lifecycle.assert_active()?;
        self.0.scope.incoming_state(initial, reporter)
    }

    /// Creates a local runtime producer.
    ///
    /// # Errors
    /// Rejects inactive facets.
    pub fn replicated_state(
        &self,
        initial: JsonValue,
    ) -> Result<MutableReplicatedState, ChordError> {
        self.0.lifecycle.assert_active()?;
        Ok(MutableReplicatedState::new(initial))
    }

    /// Adds a resource to the existing lifecycle effect stack.
    ///
    /// # Errors
    /// Rejects inactive facets.
    pub fn own(&self, disposal: Disposal) -> Result<(), ChordError> {
        self.0.lifecycle.own(disposal)
    }

    /// Spawns through a declared keyed provision, with exact-instance retirement.
    ///
    /// # Errors
    /// Rejects unknown slots, invalid members, duplicate keys, or inactive facets.
    pub fn spawn(
        &self,
        slot: SpawnerSlot,
        key: &str,
        implementation: ServiceImplementation,
    ) -> Result<InstanceLease, ChordError> {
        self.0.lifecycle.assert_active()?;
        implementation.check_preparation(&self.0.scope)?;
        let spawner = self
            .0
            .spawners
            .borrow()
            .get(&slot)
            .cloned()
            .ok_or_else(|| error("Unknown spawner slot"))?;
        Ok(InstanceLease {
            close: spawner.spawn(key, implementation)?,
        })
    }
}

/// A close capability for one identity, not every future instance of its key.
#[derive(Clone)]
pub struct InstanceLease {
    close: Rc<dyn Fn() -> Result<(), ChordError>>,
}

impl std::fmt::Debug for InstanceLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InstanceLease").finish_non_exhaustive()
    }
}

impl InstanceLease {
    /// Closes once; repeated or delayed closes cannot affect a successor.
    ///
    /// # Errors
    /// Propagates provider retirement delivery failures.
    pub fn close(&self) -> Result<(), ChordError> {
        (self.close)()
    }
}

fn error(message: &str) -> ChordError {
    ChordError::Message(message.to_string())
}

#[cfg(test)]
mod tests;
