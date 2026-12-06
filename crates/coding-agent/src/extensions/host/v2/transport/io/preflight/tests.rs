use super::*;

#[test]
fn dense_scalars_are_charged_for_decoded_nodes() {
    let mut payload = vec![0x99, 0x10, 0x00];
    payload.resize(4099, 0xf6);
    let bound = allocation_bound(&payload);
    assert!(matches!(bound, Ok(bytes) if bytes > 4 * 1024 * 1024));
}

#[test]
fn false_container_lengths_fail_before_allocation() {
    for payload in [
        &[0x9a, 0xff, 0xff, 0xff, 0xff][..],
        &[0xba, 0xff, 0xff, 0xff, 0xff][..],
        &[0x82, 0xf6][..],
        &[0xa1, 0x61, b'a'][..],
    ] {
        assert!(matches!(
            allocation_bound(payload),
            Err(TransportError::Protocol(_))
        ));
    }
}

#[test]
fn nesting_is_bounded_without_allocating_a_stack() {
    let mut payload = vec![0x81; pi_protocol::CborOptions::default().max_depth + 1];
    payload.push(0xf6);
    assert!(matches!(
        allocation_bound(&payload),
        Err(TransportError::Protocol(_))
    ));
}

#[test]
fn string_payload_bytes_are_not_counted_as_nodes() {
    let mut payload = vec![0x59, 0x10, 0x00];
    payload.resize(4099, 0xff);
    assert!(matches!(allocation_bound(&payload), Ok(bytes) if bytes < 128 * 1024));
}
