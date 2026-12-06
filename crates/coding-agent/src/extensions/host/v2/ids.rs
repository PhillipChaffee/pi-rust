//! Separate connection-local identity namespaces.

use serde::{Deserialize, Serialize};

use super::super::WireError;

macro_rules! identifier {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(
            Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
        )]
        #[serde(try_from = "u64", into = "u64")]
        pub struct $name(u64);

        impl $name {
            /// Checks the positive, JavaScript-safe pi-protocol integer range.
            ///
            /// # Errors
            /// Rejects zero and integers greater than 2^53 minus one.
            pub fn new(value: u64) -> Result<Self, WireError> {
                if (1..=9_007_199_254_740_991).contains(&value) {
                    Ok(Self(value))
                } else {
                    Err(WireError::new(
                        "identifier outside positive safe integer range",
                    ))
                }
            }

            /// The wire integer, without granting any authority.
            #[must_use]
            pub const fn get(self) -> u64 {
                self.0
            }
        }

        impl TryFrom<u64> for $name {
            type Error = WireError;
            fn try_from(value: u64) -> Result<Self, Self::Error> {
                Self::new(value)
            }
        }

        impl From<$name> for u64 {
            fn from(value: $name) -> Self {
                value.0
            }
        }
    };
}

identifier!(CallId, "Host-issued root dispatch identity.");
identifier!(RequestId, "Child-issued request identity.");
identifier!(
    RegistrationId,
    "Child-issued one-shot callback offer identity."
);
identifier!(InvocationId, "Host-issued callback invocation identity.");
identifier!(Generation, "Host-issued immutable session/runtime epoch.");

/// An explicit owner, not an ancestry-based authority grant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "id",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum ScopeId {
    /// A root dispatch.
    Dispatch(CallId),
    /// Only an explicitly invoked continuation receives this scope.
    Continuation(InvocationId),
}

/// Captured context identity. Its generation never changes after replacement.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Access {
    /// Root dispatch owning this entire explicit chain.
    pub call: CallId,
    /// Exact root or continuation owner.
    pub scope: ScopeId,
    /// Epoch at which the context was bound.
    pub generation: Generation,
}

/// A request's exact owner; numeric identity alone is insufficient.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestKey {
    /// Exact context scope.
    pub scope: ScopeId,
    /// Connection-wide child allocation.
    pub request: RequestId,
}
