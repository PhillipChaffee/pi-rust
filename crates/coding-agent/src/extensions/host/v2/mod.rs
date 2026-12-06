//! Approved, inactive lifecycle contract. Production still speaks version one.
//!
//! This namespace has no serve loop, runtime binding, or receipt negotiation.
//! A future connection actor must validate every incoming and outgoing frame
//! before dispatching it; ordinary v1 frames confer no v2 authority.

mod callbacks;
mod codec;
mod frame;
mod ids;
mod scope;

pub use callbacks::*;
pub use codec::{decode_frame, encode_frame};
pub use frame::*;
pub use ids::*;
pub use scope::{Acceptance, Direction, Validator};

/// The prepared wire version, never used by the production handshake.
pub const PROTOCOL_VERSION: u64 = 2;

#[cfg(test)]
mod tests;
