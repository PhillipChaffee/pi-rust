use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    marker::PhantomData,
    rc::Rc,
};

use serde::{Serialize, de::DeserializeOwned};

use super::{
    PluginError, Result,
    contract::{Implementation, Installed, Keyed, Service, Singleton},
    invalid, name,
    runtime::{Invocation, LocalFuture, Runtime, ServiceView},
    state::{Producer, Source},
    wire::{self, Declaration, FacetId, ObjectId, Owner, Plan, SlotId, SourceId},
};

/// A package entry, selected exactly during handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginEntry {
    /// Session-side facets.
    Session,
    /// Presentation-side facets.
    Presentation,
}
impl From<PluginEntry> for wire::Entry {
    fn from(entry: PluginEntry) -> Self {
        match entry {
            PluginEntry::Session => Self::Session,
            PluginEntry::Presentation => Self::Presentation,
        }
    }
}

/// Child package identity, exact compatibility, and available entries.
#[derive(Debug)]
pub struct PluginDefinition {
    pub(super) compatibility: wire::Compatibility,
    pub(super) entries: Vec<(wire::Entry, Vec<FacetDefinition>)>,
}

impl PluginDefinition {
    /// Declares exact plugin-release and bridge compatibility, without version negotiation.
    ///
    /// # Errors
    /// Rejects invalid identity or compatibility strings.
    pub fn new(identity: &str, release: &str, bridge: &str) -> Result<Self> {
        name(identity)?;
        name(release)?;
        name(bridge)?;
        Ok(Self {
            compatibility: wire::Compatibility {
                plugin: identity.into(),
                release: release.into(),
                bridge: bridge.into(),
            },
            entries: Vec::new(),
        })
    }

    /// Adds an entry. An absent optional entry remains absent rather than falling back.
    ///
    /// # Errors
    /// Rejects duplicate entries, duplicate facet identities, and oversized plans.
    pub fn entry(mut self, entry: PluginEntry, facets: Vec<FacetDefinition>) -> Result<Self> {
        let entry = entry.into();
        if self.entries.iter().any(|(old, _)| *old == entry) {
            return Err(invalid("duplicate plugin entry"));
        }
        let mut names = BTreeSet::new();
        for facet in &facets {
            name(&facet.identity)?;
            if !names.insert(&facet.identity) {
                return Err(invalid("duplicate facet identity"));
            }
        }
        if facets.len() > wire::LIMIT {
            return Err(PluginError::Limit);
        }
        self.entries.push((entry, facets));
        Ok(self)
    }
}

type SetupBody = Box<dyn Fn(&mut Setup<'_>) -> Result<()>>;

/// A synchronous setup closure. It records declarations but cannot resolve graph edges.
pub struct FacetDefinition {
    identity: String,
    body: SetupBody,
}
impl fmt::Debug for FacetDefinition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FacetDefinition")
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}
impl FacetDefinition {
    /// Retains a setup closure for the selected entry.
    #[must_use]
    pub fn new(identity: &str, setup: impl Fn(&mut Setup<'_>) -> Result<()> + 'static) -> Self {
        Self {
            identity: identity.into(),
            body: Box::new(setup),
        }
    }
}

/// A facet-bound declared singleton requirement.
pub struct Requirement<C> {
    pub(super) domain: Rc<()>,
    pub(super) owner: Owner,
    pub(super) slot: SlotId,
    pub(super) service: Service<C>,
}
impl<C> fmt::Debug for Requirement<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Requirement")
            .field("service", &self.service.contract.name)
            .finish_non_exhaustive()
    }
}
impl<C> Clone for Requirement<C> {
    fn clone(&self) -> Self {
        Self {
            domain: self.domain.clone(),
            owner: self.owner,
            slot: self.slot,
            service: self.service.clone(),
        }
    }
}

/// A facet-bound keyed provision. Runtime spawning cannot declare another service.
#[derive(Clone)]
pub struct Spawner {
    pub(super) domain: Rc<()>,
    pub(super) owner: Owner,
    pub(super) slot: SlotId,
    pub(super) service: Service<Keyed>,
}
impl fmt::Debug for Spawner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Spawner")
            .field("service", &self.service.contract.name)
            .finish_non_exhaustive()
    }
}

pub(super) type Cleanup = Box<dyn FnOnce() -> LocalFuture<Result<()>>>;
#[derive(Clone)]
pub(super) struct CleanupSlot(Rc<std::cell::RefCell<CleanupState>>);
enum CleanupState {
    Ready(Cleanup),
    Running(futures_util::future::Shared<LocalFuture<Result<()>>>),
    Done(Result<()>),
}
impl CleanupSlot {
    pub(super) fn new(cleanup: Cleanup) -> Self {
        Self(Rc::new(std::cell::RefCell::new(CleanupState::Ready(
            cleanup,
        ))))
    }

    pub(super) fn pending(&self) -> bool {
        !matches!(*self.0.borrow(), CleanupState::Done(_))
    }

    pub(super) fn expire(&self) {
        if self.pending() {
            *self.0.borrow_mut() = CleanupState::Done(Err(PluginError::Remote(
                "plugin cleanup grace expired".into(),
            )));
        }
    }

    pub(super) async fn run(&self) -> Result<()> {
        use futures_util::FutureExt as _;
        let run = {
            let mut state = self.0.borrow_mut();
            match std::mem::replace(&mut *state, CleanupState::Done(Ok(()))) {
                CleanupState::Done(result) => {
                    *state = CleanupState::Done(result.clone());
                    return result;
                }
                CleanupState::Running(run) => {
                    *state = CleanupState::Running(run.clone());
                    run
                }
                CleanupState::Ready(cleanup) => {
                    let future: LocalFuture<Result<()>> = Box::pin(async move { cleanup().await });
                    let run = future.shared();
                    *state = CleanupState::Running(run.clone());
                    run
                }
            }
        };
        let result = run.await;
        *self.0.borrow_mut() = CleanupState::Done(result.clone());
        result
    }
}
pub(super) type Activation = Rc<dyn Fn(Runtime) -> LocalFuture<Result<()>>>;
pub(super) type Observation =
    Rc<dyn Fn(Runtime, ServiceView<Keyed>, Invocation) -> LocalFuture<Result<()>>>;

pub(super) enum Object {
    Method {
        owner: Owner,
        body: super::contract::MethodBody,
        args: wire::Layout,
        result: wire::Layout,
    },
    Local {
        owner: Owner,
        value: Rc<dyn std::any::Any>,
    },
    Own {
        owner: Owner,
        cleanup: CleanupSlot,
    },
    Activate {
        owner: Owner,
        body: Activation,
    },
    Deactivate {
        owner: Owner,
        cleanup: CleanupSlot,
    },
    Observe {
        owner: Owner,
        service: Service<Keyed>,
        body: Observation,
    },
}
impl Object {
    pub(super) const fn owner(&self) -> Owner {
        match self {
            Self::Method { owner, .. }
            | Self::Local { owner, .. }
            | Self::Own { owner, .. }
            | Self::Activate { owner, .. }
            | Self::Deactivate { owner, .. }
            | Self::Observe { owner, .. } => *owner,
        }
    }
}
#[derive(Default)]
pub(super) struct Recorded {
    pub(super) domain: Rc<()>,
    pub(super) plans: Vec<Plan>,
    pub(super) objects: BTreeMap<ObjectId, Object>,
    pub(super) sources: BTreeMap<SourceId, Source>,
    pub(super) slots: BTreeMap<SlotId, (Owner, wire::Contract)>,
    pub(super) next: u64,
}

impl Recorded {
    pub(super) fn fresh(&mut self) -> Result<u64> {
        self.next = self.next.checked_add(1).ok_or(PluginError::Limit)?;
        if self.next > (wire::LIMIT * 16) as u64 {
            return Err(PluginError::Limit);
        }
        Ok(self.next)
    }

    pub(super) fn object(&mut self, object: Object) -> Result<ObjectId> {
        let id = ObjectId(self.fresh()?);
        self.objects.insert(id, object);
        Ok(id)
    }

    pub(super) fn implementation<C>(
        &mut self,
        owner: Owner,
        implementation: Implementation<C>,
    ) -> Result<Vec<wire::Binding>> {
        implementation.validate()?;
        let mut bindings = Vec::new();
        let mut objects = BTreeMap::new();
        for (member, installed) in implementation.members {
            bindings.push(match installed {
                Installed::Method { body, args, result } => {
                    let object = ObjectId(self.fresh()?);
                    objects.insert(
                        object,
                        Object::Method {
                            owner,
                            body,
                            args,
                            result,
                        },
                    );
                    wire::Binding::Method { member, object }
                }
                Installed::Local(value) => {
                    let object = ObjectId(self.fresh()?);
                    objects.insert(object, Object::Local { owner, value });
                    wire::Binding::Local { member, object }
                }
                Installed::State(source) => {
                    let (source_owner, source) = source.bound()?;
                    if source_owner != owner {
                        return Err(invalid("state belongs to another owner"));
                    }
                    wire::Binding::State { member, source }
                }
            });
        }
        self.objects.extend(objects);
        Ok(bindings)
    }

    pub(super) fn record(&mut self, facets: Vec<FacetDefinition>) -> Result<()> {
        for facet in facets {
            let owner = Owner::Facet {
                facet: FacetId(self.fresh()?),
            };
            let mut declarations = Vec::new();
            let result = (facet.body)(&mut Setup {
                owner,
                recorded: self,
                declarations: &mut declarations,
                marker: PhantomData,
            });
            self.plans.push(Plan {
                facet: owner.facet(),
                name: facet.identity,
                declarations,
            });
            result?;
        }
        let mut contracts = BTreeMap::new();
        for plan in &self.plans {
            for declaration in &plan.declarations {
                let contract = match declaration {
                    Declaration::Provide { contract, .. }
                    | Declaration::ProvideMany { contract, .. }
                    | Declaration::Use { contract, .. }
                    | Declaration::Observe { contract, .. } => contract,
                    Declaration::State { .. }
                    | Declaration::LocalState { .. }
                    | Declaration::Own { .. }
                    | Declaration::Activate { .. }
                    | Declaration::Deactivate { .. } => continue,
                };
                if let Some(previous) = contracts.insert(&contract.name, contract)
                    && previous != contract
                {
                    return Err(invalid(
                        "service identity has inconsistent mode, locality, or members",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn cleanup(&self, owner: Option<Owner>) -> Vec<CleanupSlot> {
        let matching = |candidate: Owner| owner.is_none_or(|owner| owner == candidate);
        let mut cleanups = Vec::new();
        for object in self.objects.values().rev() {
            if let Object::Own { owner, cleanup } = object
                && matching(*owner)
            {
                cleanups.push(cleanup.clone());
            }
        }
        for object in self.objects.values() {
            if let Object::Deactivate { owner, cleanup } = object
                && matching(*owner)
            {
                cleanups.push(cleanup.clone());
            }
        }
        cleanups
    }
}

/// A borrowed recorder that cannot escape synchronous setup.
pub struct Setup<'recording> {
    owner: Owner,
    recorded: &'recording mut Recorded,
    declarations: &'recording mut Vec<Declaration>,
    marker: PhantomData<&'recording mut ()>,
}
impl fmt::Debug for Setup<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Setup")
            .field("declarations", &self.declarations.len())
            .finish_non_exhaustive()
    }
}

impl Setup<'_> {
    fn append(&mut self, declaration: Declaration) -> Result<()> {
        if self.declarations.len() >= wire::LIMIT {
            return Err(PluginError::Limit);
        }
        self.declarations.push(declaration);
        Ok(())
    }

    fn slot<C>(&mut self, service: &Service<C>) -> Result<SlotId> {
        let slot = SlotId(self.recorded.fresh()?);
        self.recorded
            .slots
            .insert(slot, (self.owner, (*service.contract).clone()));
        Ok(slot)
    }

    /// Records a complete singleton implementation.
    ///
    /// # Errors
    /// Rejects mismatched contracts, duplicate provisions, incomplete members, and foreign sources.
    pub fn provide(
        &mut self,
        service: &Service<Singleton>,
        implementation: Implementation<Singleton>,
    ) -> Result<()> {
        if !Rc::ptr_eq(&service.contract, &implementation.service.contract) {
            return Err(invalid("implementation belongs to another service"));
        }
        if self.declarations.iter().any(|declaration| {
            matches!(declaration,
            Declaration::Provide { contract, .. } | Declaration::ProvideMany { contract, .. }
                if contract.name == service.contract.name)
        }) {
            return Err(invalid("duplicate provision"));
        }
        if self.declarations.len() >= wire::LIMIT {
            return Err(PluginError::Limit);
        }
        let members = self.recorded.implementation(self.owner, implementation)?;
        self.append(Declaration::Provide {
            contract: (*service.contract).clone(),
            members,
        })
    }

    /// Records a keyed provision, retaining the exact allowed member shape.
    ///
    /// # Errors
    /// Rejects duplicate provisions and exhausted declaration capacity.
    pub fn provide_many(&mut self, service: &Service<Keyed>) -> Result<Spawner> {
        if self.declarations.iter().any(|declaration| {
            matches!(declaration,
            Declaration::Provide { contract, .. } | Declaration::ProvideMany { contract, .. }
                if contract.name == service.contract.name)
        }) {
            return Err(invalid("duplicate provision"));
        }
        let slot = self.slot(service)?;
        self.append(Declaration::ProvideMany {
            slot,
            contract: (*service.contract).clone(),
        })?;
        Ok(Spawner {
            domain: self.recorded.domain.clone(),
            owner: self.owner,
            slot,
            service: service.clone(),
        })
    }

    /// Records a singleton requirement without resolving or invoking it.
    ///
    /// # Errors
    /// Rejects exhausted declaration capacity.
    pub fn use_service(&mut self, service: &Service<Singleton>) -> Result<Requirement<Singleton>> {
        let slot = self.slot(service)?;
        self.append(Declaration::Use {
            slot,
            contract: (*service.contract).clone(),
        })?;
        Ok(Requirement {
            domain: self.recorded.domain.clone(),
            owner: self.owner,
            slot,
            service: service.clone(),
        })
    }

    /// Records a keyed observation callback.
    ///
    /// # Errors
    /// Rejects exhausted declaration or object capacity.
    pub fn observe(
        &mut self,
        service: &Service<Keyed>,
        body: impl Fn(Runtime, ServiceView<Keyed>, Invocation) -> LocalFuture<Result<()>> + 'static,
    ) -> Result<()> {
        let object = self.recorded.object(Object::Observe {
            owner: self.owner,
            service: service.clone(),
            body: Rc::new(body),
        })?;
        self.append(Declaration::Observe {
            object,
            contract: (*service.contract).clone(),
        })
    }

    /// Attaches a preinitialized source at this declaration position.
    ///
    /// # Errors
    /// Rejects reattachment, foreign ownership, invalid data, and capacity exhaustion.
    pub fn state<T: Serialize + DeserializeOwned + 'static>(
        &mut self,
        producer: Producer<T>,
    ) -> Result<Producer<T>> {
        self.attach(producer, false)
    }

    /// Creates and records a producer, including state not exposed by any service.
    ///
    /// # Errors
    /// Rejects invalid data and capacity exhaustion.
    pub fn local_state<T: Serialize + DeserializeOwned + 'static>(
        &mut self,
        initial: T,
    ) -> Result<Producer<T>> {
        self.attach(Producer::new(initial)?, true)
    }

    fn attach<T>(&mut self, producer: Producer<T>, local: bool) -> Result<Producer<T>> {
        let source = SourceId(self.recorded.fresh()?);
        let snapshot = producer.source.snapshot()?;
        producer.source.attach(self.owner, source)?;
        self.recorded
            .sources
            .insert(source, producer.source.clone());
        self.append(if local {
            Declaration::LocalState { source, snapshot }
        } else {
            Declaration::State { source, snapshot }
        })?;
        Ok(producer)
    }

    /// Registers one cleanup on the reverse owned-effect stack.
    ///
    /// # Errors
    /// Rejects exhausted declaration or object capacity.
    pub fn own(
        &mut self,
        cleanup: impl FnOnce() -> LocalFuture<Result<()>> + 'static,
    ) -> Result<()> {
        let object = self.recorded.object(Object::Own {
            owner: self.owner,
            cleanup: CleanupSlot::new(Box::new(cleanup)),
        })?;
        self.append(Declaration::Own { object })
    }

    /// Registers initialization that runs only after host binding.
    ///
    /// # Errors
    /// Rejects exhausted declaration or object capacity.
    pub fn on_activate(
        &mut self,
        body: impl Fn(Runtime) -> LocalFuture<Result<()>> + 'static,
    ) -> Result<()> {
        let object = self.recorded.object(Object::Activate {
            owner: self.owner,
            body: Rc::new(body),
        })?;
        self.append(Declaration::Activate { object })
    }

    /// Registers final cleanup in declaration order, distinct from reverse Own cleanup.
    ///
    /// # Errors
    /// Rejects exhausted declaration or object capacity.
    pub fn on_deactivate(
        &mut self,
        cleanup: impl FnOnce() -> LocalFuture<Result<()>> + 'static,
    ) -> Result<()> {
        let object = self.recorded.object(Object::Deactivate {
            owner: self.owner,
            cleanup: CleanupSlot::new(Box::new(cleanup)),
        })?;
        self.append(Declaration::Deactivate { object })
    }
}
