//! Strict structural decoding reuses the active wire's CBOR/JSON substrate.

use pi_protocol::{CborOptions, decode_cbor, encode_cbor};

use super::super::{WireError, cbor_to_json, json_to_cbor};
use super::{Frame, PROTOCOL_VERSION};

fn value(frame: &Frame) -> Result<serde_json::Value, WireError> {
    if matches!(frame, Frame::Hello { protocol_version, .. } | Frame::Welcome { protocol_version }
        if *protocol_version != PROTOCOL_VERSION)
    {
        return Err(WireError::new("v2 requires exact protocol_version 2"));
    }
    serde_json::to_value(frame).map_err(|error| WireError::new(error.to_string()))
}

/// Encodes v2 with the unchanged length prefix and 16 MiB cap.
///
/// # Errors
/// Rejects wrong handshake versions, unrepresentable numbers, or oversized frames.
pub fn encode_frame(frame: &Frame) -> Result<Vec<u8>, WireError> {
    let value = value(frame)?;
    let _: Frame =
        serde_json::from_value(value.clone()).map_err(|error| WireError::new(error.to_string()))?;
    let payload = encode_cbor(&json_to_cbor(&value), &CborOptions::default())?;
    pi_protocol::encode_frame(&payload).map_err(|error| WireError::new(error.message()))
}

/// Decodes one payload without its four-byte length prefix.
///
/// # Errors
/// Rejects substrate violations, unknown/extra/missing fields, null optional
/// fields, wrong action schemas, invalid identities, or a non-v2 handshake.
pub fn decode_frame(payload: &[u8]) -> Result<Frame, WireError> {
    let decoded = decode_cbor(payload, &CborOptions::default())?;
    let input = cbor_to_json(&decoded)?;
    let frame: Frame =
        serde_json::from_value(input.clone()).map_err(|error| WireError::new(error.to_string()))?;
    if value(&frame)? != input {
        return Err(WireError::new(
            "noncanonical v2 schema, including explicit null optional field",
        ));
    }
    Ok(frame)
}
