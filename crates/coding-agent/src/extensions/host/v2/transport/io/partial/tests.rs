#![expect(clippy::expect_used, reason = "fixture failures must fail the test")]

use std::pin::Pin;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::task::{Context, Poll};

use futures_util::FutureExt;
use tokio::io::AsyncWrite;
use tokio::sync::Semaphore;

use super::super::{Budget, Frame, Writer, encode_frame};

struct Fragmented {
    bytes: Arc<Mutex<Vec<u8>>>,
    flush_ready: Arc<AtomicBool>,
    yield_write: bool,
}

impl AsyncWrite for Fragmented {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        input: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        self.yield_write = !self.yield_write;
        if self.yield_write {
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        let count = input.len().min(3);
        self.bytes
            .lock()
            .expect("bytes")
            .extend_from_slice(&input[..count]);
        Poll::Ready(Ok(count))
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        if self.flush_ready.load(Ordering::SeqCst) {
            Poll::Ready(Ok(()))
        } else {
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[tokio::test]
async fn repeated_cancelled_writes_preserve_offsets_and_pending_flush() {
    let bytes = Arc::new(Mutex::new(Vec::new()));
    let flush_ready = Arc::new(AtomicBool::new(false));
    let output = Fragmented {
        bytes: bytes.clone(),
        flush_ready: flush_ready.clone(),
        yield_write: false,
    };
    let budget = Budget(Arc::new(Semaphore::new(1024 * 1024)));
    let mut writer = Writer::new(Box::new(output), budget);
    let frame = Frame::Shutdown;
    let expected = encode_frame(&frame).expect("frame");
    let encoded = writer.prepare(&frame, 1024).expect("prepare");
    writer.enqueue(encoded);
    for _ in 0..expected.len() + 2 {
        assert!(writer.write_one_frame().now_or_never().is_none());
    }
    assert_eq!(*bytes.lock().expect("bytes"), expected);
    assert!(
        writer.pending(),
        "an unwritten flush remains owned after cancellation"
    );
    flush_ready.store(true, Ordering::SeqCst);
    writer.write_one_frame().await.expect("finish flush");
    assert!(!writer.pending());
    assert_eq!(*bytes.lock().expect("bytes"), expected);
}
