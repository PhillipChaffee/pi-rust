//! Verifies that stopping a Unix [`ProcessTerminal`] stdin reader on an open
//! file descriptor joins promptly without stealing subsequent bytes from the
//! next terminal reader (startup TUI -> interactive TUI handoff).

#![cfg(unix)]
#![expect(
    clippy::expect_used,
    reason = "pipe setup and thread join failures must abort the test"
)]

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use pi_tui::terminal::read_fd_input_chunks;

#[test]
fn stopping_fd_reader_hands_open_stream_to_next_reader_without_stealing_bytes() {
    let (mut reader1, mut writer) = std::io::pipe().expect("os pipe");
    let mut reader2 = reader1.try_clone().expect("clone read end");

    let stop1 = Arc::new(AtomicBool::new(false));
    let (tx1, rx1) = std::sync::mpsc::channel();
    let stop1_thread = Arc::clone(&stop1);
    let handle1 = std::thread::spawn(move || {
        read_fd_input_chunks(&mut reader1, &tx1, &stop1_thread);
    });

    // Deliver one initial keystroke to the first reader (startup prompt).
    writer.write_all(b"\r").expect("write enter");
    let first = rx1
        .recv_timeout(Duration::from_secs(2))
        .expect("reader 1 receives initial byte");
    assert_eq!(first, b"\r");

    // Stop reader 1 while the write end remains open, simulating startup TUI teardown.
    stop1.store(true, Ordering::Relaxed);
    handle1.join().expect("reader 1 exits cleanly after stop");
    drop(rx1);

    // Write the next user keystroke AFTER reader 1 stopped; reader 2 must receive every byte.
    let stop2 = Arc::new(AtomicBool::new(false));
    let (tx2, rx2) = std::sync::mpsc::channel();
    let stop2_thread = Arc::clone(&stop2);
    let handle2 = std::thread::spawn(move || {
        read_fd_input_chunks(&mut reader2, &tx2, &stop2_thread);
    });

    writer.write_all(b"hello").expect("write next input");
    let received = rx2
        .recv_timeout(Duration::from_secs(2))
        .expect("reader 2 receives full input without theft");
    assert_eq!(received, b"hello");

    stop2.store(true, Ordering::Relaxed);
    handle2.join().expect("reader 2 exits cleanly");
}
