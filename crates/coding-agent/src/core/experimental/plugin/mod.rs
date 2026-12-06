//! Typed native child plugins over a private, exact-version process conversation.
//!
//! Setup is synchronous. Runtime calls are awaitable and local futures may retain
//! `Rc` captures. Only declared data and typed callbacks cross the boundary.
//! Production loading and host graph proxies are separate from this child SDK.
//!
//! Wire identities cannot be imported by plugin authors:
//!
//! ```compile_fail
//! use pi_coding_agent::experimental::plugin::wire::Message;
//! ```
//!
//! Runtime handles cannot add graph declarations:
//!
//! ```compile_fail
//! use pi_coding_agent::experimental::plugin::Runtime;
//! fn declare(runtime: Runtime) {
//!     runtime.provide("undeclared");
//! }
//! ```

mod contract;
mod conversation;
mod runtime;
mod setup;
mod state;
mod wire;

pub use contract::{
    Arguments, Data, Implementation, Keyed, LocalMember, LocalValue, Method, NativePayload,
    Presence, Service, ServiceBuilder, Singleton, StateMember,
};
pub use conversation::serve;
pub use runtime::{
    Callback, Cancellation, Delivery, InstanceLease, Invocation, InvocationMetadata, LocalFuture,
    Runtime, ServiceView, StateSubscription,
};
pub use setup::{FacetDefinition, PluginDefinition, PluginEntry, Requirement, Setup, Spawner};
pub use state::{PathSegment, Producer, State, StateEdit};

use std::fmt;

/// Failure at a typed plugin boundary, without exposing transport identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginError {
    /// A declaration or member does not match its contract.
    Invalid(String),
    /// Application data cannot be encoded or decoded as its declared type.
    Codec(String),
    /// The owning facet, instance, or lease is no longer usable.
    Retired,
    /// Cancellation won the request's completion race.
    Cancelled,
    /// The peer returned an application error.
    Remote(String),
    /// A revision was accepted but downstream delivery failed.
    Delivery(String),
    /// The conversation violated its closed protocol.
    Protocol(String),
    /// A bounded conversation resource was exhausted.
    Limit,
    /// The connection failed; effects of pending requests may have happened.
    ConnectionLost,
}

impl fmt::Display for PluginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message)
            | Self::Codec(message)
            | Self::Remote(message)
            | Self::Delivery(message)
            | Self::Protocol(message) => f.write_str(message),
            Self::Retired => f.write_str("plugin owner is inactive or retired"),
            Self::Cancelled => f.write_str("plugin invocation cancelled"),
            Self::Limit => f.write_str("plugin conversation resource limit"),
            Self::ConnectionLost => f.write_str("plugin connection lost; outcome unknown"),
        }
    }
}

impl std::error::Error for PluginError {}

type Result<T> = std::result::Result<T, PluginError>;

fn invalid(message: impl Into<String>) -> PluginError {
    PluginError::Invalid(message.into())
}

fn protocol(message: impl Into<String>) -> PluginError {
    PluginError::Protocol(message.into())
}

fn codec(error: impl fmt::Display) -> PluginError {
    PluginError::Codec(error.to_string())
}

fn name(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > 256 || value.starts_with('$') {
        return Err(invalid("names must be nonempty, bounded, and not reserved"));
    }
    Ok(())
}
