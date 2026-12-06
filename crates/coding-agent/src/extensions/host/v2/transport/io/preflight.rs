use super::TransportError;

#[cfg(test)]
mod tests;

/// Covers simultaneously live CBOR, JSON, cloned JSON and typed values, including
/// map allocation overhead and geometric vector growth. The raw input is charged separately.
pub(super) fn allocation_bound(payload: &[u8]) -> Result<usize, TransportError> {
    let mut input = payload;
    let mut nodes = 0_usize;
    item(&mut input, 0, &mut nodes)?;
    if !input.is_empty() {
        return Err(malformed());
    }
    payload
        .len()
        .checked_mul(16)
        .and_then(|bytes| nodes.checked_mul(1024)?.checked_add(bytes))
        .and_then(|bytes| bytes.checked_add(4096))
        .ok_or(TransportError::Capacity)
}

fn malformed() -> TransportError {
    TransportError::Protocol("invalid CBOR allocation shape".into())
}

fn take<'a>(input: &mut &'a [u8], count: usize) -> Result<&'a [u8], TransportError> {
    let (head, tail) = input.split_at_checked(count).ok_or_else(malformed)?;
    *input = tail;
    Ok(head)
}

fn argument(input: &mut &[u8], additional: u8) -> Result<u64, TransportError> {
    let width = match additional {
        0..=23 => return Ok(u64::from(additional)),
        24 => 1,
        25 => 2,
        26 => 4,
        27 => 8,
        _ => return Err(malformed()),
    };
    Ok(take(input, width)?
        .iter()
        .fold(0, |value, byte| (value << 8) | u64::from(*byte)))
}

fn item(input: &mut &[u8], depth: usize, nodes: &mut usize) -> Result<(), TransportError> {
    if depth > pi_protocol::CborOptions::default().max_depth {
        return Err(malformed());
    }
    let initial = take(input, 1)?[0];
    *nodes += 1;
    let major = initial >> 5;
    let value = argument(input, initial & 31)?;
    match major {
        2 | 3 => {
            take(input, usize::try_from(value).map_err(|_| malformed())?)?;
        }
        4 | 5 => {
            let count = usize::try_from(value)
                .ok()
                .and_then(|length| length.checked_mul(if major == 5 { 2 } else { 1 }))
                .ok_or_else(malformed)?;
            // Each child needs at least one byte. Reject false length claims
            // before the allocating decoder can reserve a container.
            if count > input.len() {
                return Err(malformed());
            }
            for _ in 0..count {
                item(input, depth + 1, nodes)?;
            }
        }
        // The codec owns supported scalar, tag, UTF-8, key and schema checks.
        6 => item(input, depth + 1, nodes)?,
        _ => {}
    }
    Ok(())
}
