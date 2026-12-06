//! Typed contracts and the sealed data/capability payload algebra.

use std::{any::Any, collections::BTreeMap, fmt, marker::PhantomData, rc::Rc};

use serde::{Serialize, de::DeserializeOwned};

use super::{
    Result, codec, invalid, name,
    runtime::{Callback, Invocation, LocalFuture, Runtime},
    state::State,
    wire::{self, Layout, Member, Payload},
};

/// An application-data leaf. Serialization never grants callback authority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Data<T>(pub T);

/// Distinguishes a void result from an explicit data value, including JSON null.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Presence<T> {
    /// No result was returned.
    Absent,
    /// A result was returned.
    Present(T),
}

pub(super) mod sealed {
    use super::{Layout, Payload, Result, Runtime};
    use crate::core::experimental::plugin::runtime::CallbackValue;

    pub(in crate::core::experimental::plugin) enum Pending {
        Ready(Payload),
        Tuple(Vec<Self>),
        List(Vec<Self>),
        Some(Box<Self>),
        Present(Box<Self>),
        Callback(CallbackValue),
    }

    pub(in crate::core::experimental::plugin) trait Codec:
        Sized + 'static
    {
        fn layout() -> Layout;
        fn encode(self) -> Result<Pending>;
        fn decode(payload: Payload, runtime: &Runtime) -> Result<Self>;
    }

    pub trait Tuple {}
}

/// SDK-defined payload compositions. External serde implementations cannot mint capabilities.
#[expect(
    private_bounds,
    reason = "sealing prevents external serializers from minting callback authority"
)]
pub trait NativePayload: sealed::Codec {}
impl<T: sealed::Codec> NativePayload for T {}

/// Ordered method arguments, restricted to SDK tuple compositions.
pub trait Arguments: NativePayload + sealed::Tuple {}
impl<T: NativePayload + sealed::Tuple> Arguments for T {}

impl<T: Serialize + DeserializeOwned + 'static> sealed::Codec for Data<T> {
    fn layout() -> Layout {
        Layout::Data
    }
    fn encode(self) -> Result<sealed::Pending> {
        Ok(sealed::Pending::Ready(Payload::Data(
            serde_json::to_value(self.0).map_err(codec)?,
        )))
    }
    fn decode(payload: Payload, _: &Runtime) -> Result<Self> {
        let Payload::Data(value) = payload else {
            return Err(codec("expected data payload"));
        };
        Ok(Self(serde_json::from_value(value).map_err(codec)?))
    }
}

impl sealed::Codec for () {
    fn layout() -> Layout {
        Layout::Tuple(Vec::new())
    }
    fn encode(self) -> Result<sealed::Pending> {
        Ok(sealed::Pending::Tuple(Vec::new()))
    }
    fn decode(payload: Payload, _: &Runtime) -> Result<Self> {
        if matches!(payload, Payload::Tuple(values) if values.is_empty()) {
            Ok(())
        } else {
            Err(codec("expected empty argument tuple"))
        }
    }
}
impl sealed::Tuple for () {}

macro_rules! tuple {
    ($($type:ident : $value:ident),+) => {
        impl<$($type: NativePayload),+> sealed::Codec for ($($type,)+) {
            fn layout() -> Layout { Layout::Tuple(vec![$($type::layout()),+]) }
            fn encode(self) -> Result<sealed::Pending> {
                let ($($value,)+) = self;
                Ok(sealed::Pending::Tuple(vec![$($value.encode()?),+]))
            }
            fn decode(payload: Payload, runtime: &Runtime) -> Result<Self> {
                let Payload::Tuple(values) = payload else { return Err(codec("expected tuple")); };
                let mut values = values.into_iter();
                let result = ($($type::decode(values.next().ok_or_else(|| codec("short tuple"))?, runtime)?,)+);
                if values.next().is_some() { return Err(codec("long tuple")); }
                Ok(result)
            }
        }
        impl<$($type: NativePayload),+> sealed::Tuple for ($($type,)+) {}
    };
}
tuple!(A: a);
tuple!(A: a, B: b);
tuple!(A: a, B: b, C: c);
tuple!(A: a, B: b, C: c, D: d);

impl<P: NativePayload> sealed::Codec for Vec<P> {
    fn layout() -> Layout {
        Layout::List(Box::new(P::layout()))
    }
    fn encode(self) -> Result<sealed::Pending> {
        Ok(sealed::Pending::List(
            self.into_iter().map(P::encode).collect::<Result<_>>()?,
        ))
    }
    fn decode(payload: Payload, runtime: &Runtime) -> Result<Self> {
        let Payload::List(values) = payload else {
            return Err(codec("expected list"));
        };
        values
            .into_iter()
            .map(|value| P::decode(value, runtime))
            .collect()
    }
}

impl<P: NativePayload> sealed::Codec for Option<P> {
    fn layout() -> Layout {
        Layout::Optional(Box::new(P::layout()))
    }
    fn encode(self) -> Result<sealed::Pending> {
        match self {
            None => Ok(sealed::Pending::Ready(Payload::None)),
            Some(value) => Ok(sealed::Pending::Some(Box::new(value.encode()?))),
        }
    }
    fn decode(payload: Payload, runtime: &Runtime) -> Result<Self> {
        match payload {
            Payload::None => Ok(None),
            Payload::Some(value) => Ok(Some(P::decode(*value, runtime)?)),
            _ => Err(codec("expected tagged option")),
        }
    }
}

impl<P: NativePayload> sealed::Codec for Presence<P> {
    fn layout() -> Layout {
        Layout::Presence(Box::new(P::layout()))
    }
    fn encode(self) -> Result<sealed::Pending> {
        match self {
            Self::Absent => Ok(sealed::Pending::Ready(Payload::Absent)),
            Self::Present(value) => Ok(sealed::Pending::Present(Box::new(value.encode()?))),
        }
    }
    fn decode(payload: Payload, runtime: &Runtime) -> Result<Self> {
        match payload {
            Payload::Absent => Ok(Self::Absent),
            Payload::Present(value) => Ok(Self::Present(P::decode(*value, runtime)?)),
            _ => Err(codec("expected tagged presence")),
        }
    }
}

impl<A: Arguments, R: NativePayload> sealed::Codec for Callback<A, R> {
    fn layout() -> Layout {
        Layout::Callback {
            args: Box::new(A::layout()),
            result: Box::new(R::layout()),
        }
    }
    fn encode(self) -> Result<sealed::Pending> {
        Ok(sealed::Pending::Callback(self.value))
    }
    fn decode(payload: Payload, runtime: &Runtime) -> Result<Self> {
        let Payload::Callback(capability) = payload else {
            return Err(codec("expected callback"));
        };
        Ok(Self::import(runtime.clone(), capability))
    }
}

/// A singleton service mode.
#[derive(Debug, Clone, Copy)]
pub struct Singleton;
/// A keyed service mode.
#[derive(Debug, Clone, Copy)]
pub struct Keyed;

/// An immutable service contract. Descriptors alone do not grant runtime access.
#[derive(Debug)]
pub struct Service<C> {
    pub(super) contract: Rc<wire::Contract>,
    identity: Rc<()>,
    marker: PhantomData<fn() -> C>,
}
impl<C> Clone for Service<C> {
    fn clone(&self) -> Self {
        Self {
            contract: self.contract.clone(),
            identity: self.identity.clone(),
            marker: PhantomData,
        }
    }
}

/// A service contract under construction.
#[derive(Debug)]
pub struct ServiceBuilder<C> {
    contract: wire::Contract,
    identity: Rc<()>,
    marker: PhantomData<fn() -> C>,
}

/// A typed method descriptor tied to one builder identity.
#[derive(Debug)]
pub struct Method<A: Arguments, R: NativePayload> {
    pub(super) identity: Rc<()>,
    pub(super) name: String,
    marker: PhantomData<fn(A) -> R>,
}
impl<A: Arguments, R: NativePayload> Clone for Method<A, R> {
    fn clone(&self) -> Self {
        Self {
            identity: self.identity.clone(),
            name: self.name.clone(),
            marker: PhantomData,
        }
    }
}

/// A serializable state member descriptor.
#[derive(Debug)]
pub struct StateMember<T> {
    pub(super) identity: Rc<()>,
    pub(super) name: String,
    marker: PhantomData<fn() -> T>,
}
impl<T> Clone for StateMember<T> {
    fn clone(&self) -> Self {
        Self {
            identity: self.identity.clone(),
            name: self.name.clone(),
            marker: PhantomData,
        }
    }
}

/// A same-child raw-object member descriptor. It is not a process payload.
#[derive(Debug)]
pub struct LocalMember<T> {
    pub(super) identity: Rc<()>,
    pub(super) name: String,
    marker: PhantomData<fn() -> T>,
}
impl<T> Clone for LocalMember<T> {
    fn clone(&self) -> Self {
        Self {
            identity: self.identity.clone(),
            name: self.name.clone(),
            marker: PhantomData,
        }
    }
}

/// A retained child-local object, never serialized.
#[derive(Debug)]
pub struct LocalValue<T>(pub(super) Rc<T>);
impl<T> LocalValue<T> {
    /// Retains the actual object for same-child borrowed reads.
    #[must_use]
    pub fn new(value: T) -> Self {
        Self(Rc::new(value))
    }
}
impl<T> Clone for LocalValue<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

pub(super) type MethodBody =
    Rc<dyn Fn(Invocation, Payload) -> LocalFuture<Result<sealed::Pending>>>;

pub(super) enum Installed {
    Method {
        body: MethodBody,
        args: Layout,
        result: Layout,
    },
    State(super::state::Source),
    Local(Rc<dyn Any>),
}

/// An implementation whose members must exactly cover its immutable contract.
pub struct Implementation<C> {
    pub(super) service: Service<C>,
    pub(super) members: BTreeMap<String, Installed>,
}
impl<C> fmt::Debug for Implementation<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Implementation")
            .field("members", &self.members.keys())
            .finish_non_exhaustive()
    }
}

impl ServiceBuilder<Singleton> {
    /// Starts a singleton contract.
    ///
    /// # Errors
    /// Rejects empty, oversized, or reserved names.
    pub fn singleton(identity: &str) -> Result<Self> {
        Self::new(identity, false)
    }
}
impl ServiceBuilder<Keyed> {
    /// Starts a keyed contract.
    ///
    /// # Errors
    /// Rejects empty, oversized, or reserved names.
    pub fn keyed(identity: &str) -> Result<Self> {
        Self::new(identity, true)
    }
}

impl<C> ServiceBuilder<C> {
    fn new(identity: &str, keyed: bool) -> Result<Self> {
        name(identity)?;
        Ok(Self {
            contract: wire::Contract {
                name: identity.into(),
                keyed,
                local: false,
                members: Vec::new(),
            },
            identity: Rc::new(()),
            marker: PhantomData,
        })
    }

    /// Restricts the contract to local catalogue visibility.
    #[must_use]
    pub const fn local(mut self) -> Self {
        self.contract.local = true;
        self
    }

    fn member(&mut self, member: Member) -> Result<()> {
        name(member.name())?;
        if self
            .contract
            .members
            .iter()
            .any(|old| old.name() == member.name())
        {
            return Err(invalid("duplicate service member"));
        }
        self.contract.members.push(member);
        Ok(())
    }

    /// Declares an ordered-argument method.
    ///
    /// # Errors
    /// Rejects invalid or duplicate names.
    pub fn method<A: Arguments, R: NativePayload>(&mut self, member: &str) -> Result<Method<A, R>> {
        self.member(Member::Method {
            name: member.into(),
            args: A::layout(),
            result: R::layout(),
        })?;
        Ok(Method {
            identity: self.identity.clone(),
            name: member.into(),
            marker: PhantomData,
        })
    }

    /// Declares a serializable state member.
    ///
    /// # Errors
    /// Rejects invalid or duplicate names.
    pub fn state<T: Serialize + DeserializeOwned + 'static>(
        &mut self,
        member: &str,
    ) -> Result<StateMember<T>> {
        self.member(Member::State {
            name: member.into(),
        })?;
        Ok(StateMember {
            identity: self.identity.clone(),
            name: member.into(),
            marker: PhantomData,
        })
    }

    /// Declares a raw object available only through same-child resolution.
    ///
    /// # Errors
    /// Rejects nonlocal contracts and invalid or duplicate names.
    pub fn local_value<T: 'static>(&mut self, member: &str) -> Result<LocalMember<T>> {
        if !self.contract.local {
            return Err(invalid("raw objects require a local contract"));
        }
        self.member(Member::Local {
            name: member.into(),
        })?;
        Ok(LocalMember {
            identity: self.identity.clone(),
            name: member.into(),
            marker: PhantomData,
        })
    }

    /// Freezes all member shapes.
    ///
    /// # Errors
    /// Rejects contracts exceeding the private declaration bound.
    pub fn finish(self) -> Result<Service<C>> {
        if self.contract.members.len() > wire::LIMIT {
            return Err(super::PluginError::Limit);
        }
        Ok(Service {
            contract: Rc::new(self.contract),
            identity: self.identity,
            marker: PhantomData,
        })
    }
}

impl<C> Service<C> {
    pub(super) fn matches(&self, identity: &Rc<()>) -> bool {
        Rc::ptr_eq(&self.identity, identity)
    }

    /// Starts an implementation retaining actual closures and objects.
    #[must_use]
    pub fn implementation(&self) -> Implementation<C> {
        Implementation {
            service: self.clone(),
            members: BTreeMap::new(),
        }
    }
}

impl<C> Implementation<C> {
    fn install(&mut self, identity: &Rc<()>, member: &str, value: Installed) -> Result<()> {
        if !self.service.matches(identity) {
            return Err(invalid("member belongs to another contract"));
        }
        if self.members.contains_key(member) {
            return Err(invalid("duplicate implementation member"));
        }
        self.members.insert(member.into(), value);
        Ok(())
    }

    /// Installs a typed asynchronous method.
    ///
    /// # Errors
    /// Rejects foreign descriptors and duplicate implementations.
    pub fn method<A: Arguments, R: NativePayload>(
        &mut self,
        member: &Method<A, R>,
        body: impl Fn(Invocation, A) -> LocalFuture<Result<R>> + 'static,
    ) -> Result<()> {
        let body = Rc::new(body);
        self.install(
            &member.identity,
            &member.name,
            Installed::Method {
                args: A::layout(),
                result: R::layout(),
                body: Rc::new(move |context, payload| {
                    let args = context.runtime().decode::<A>(payload);
                    let body = body.clone();
                    Box::pin(async move { body(context, args?).await?.encode() })
                }),
            },
        )
    }

    /// Installs a read-only producer source.
    ///
    /// # Errors
    /// Rejects foreign descriptors and duplicate implementations.
    pub fn state<T: Serialize + DeserializeOwned + 'static>(
        &mut self,
        member: &StateMember<T>,
        state: State<T>,
    ) -> Result<()> {
        self.install(
            &member.identity,
            &member.name,
            Installed::State(state.source),
        )
    }

    /// Installs the actual local object, without serializing it.
    ///
    /// # Errors
    /// Rejects foreign descriptors and duplicate implementations.
    pub fn local_value<T: 'static>(
        &mut self,
        member: &LocalMember<T>,
        value: LocalValue<T>,
    ) -> Result<()> {
        self.install(&member.identity, &member.name, Installed::Local(value.0))
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.members.len() != self.service.contract.members.len() {
            return Err(invalid("implementation must cover every declared member"));
        }
        Ok(())
    }
}
