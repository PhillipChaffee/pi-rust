//! Approved, inactive lifecycle contract. Production still speaks version one.

mod callbacks;
mod codec;
mod frame;
mod ids;
mod scope;
pub(crate) mod transport;

pub use callbacks::*;
pub use codec::{decode_frame, encode_frame};
pub use frame::*;
pub use ids::*;
pub use scope::{Acceptance, Direction, Validator};
pub use transport::{NativeHostClient, NativeHostRuntime};

/// The prepared wire version, never used by the production handshake.
pub const PROTOCOL_VERSION: u64 = 2;

#[cfg(test)]
mod tests;
