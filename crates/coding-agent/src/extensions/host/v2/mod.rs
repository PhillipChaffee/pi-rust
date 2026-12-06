//! Approved, inactive lifecycle contract. Production still speaks version one.
//!
//! This namespace has no serve loop, runtime binding, or receipt negotiation.
//! The caller-polled transport validates both directions. Its application and
//! process-ownership seam is inactive until runtime binding; v1 grants no authority.

mod callbacks;
mod codec;
mod frame;
mod ids;
mod scope;
#[allow(
    dead_code,
    reason = "the transport is inactive until issue 225 binds the runtime"
)]
pub(crate) mod transport;

pub use callbacks::*;
pub use codec::{decode_frame, encode_frame};
pub use frame::*;
pub use ids::*;
pub use scope::{Acceptance, Direction, Validator};

/// The prepared wire version, never used by the production handshake.
pub const PROTOCOL_VERSION: u64 = 2;

#[cfg(test)]
mod tests;
