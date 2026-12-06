use std::collections::VecDeque;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::watch;
use tokio::time::Instant;

use super::{
    Budget, Charged, Frame, OwnedSemaphorePermit, TransportError, decode_frame, encode_frame,
};

mod preflight;
#[cfg(test)]
mod partial {
    mod tests;
}

pub(super) struct Reader {
    input: Box<dyn AsyncRead + Unpin + Send>,
    prefix: [u8; 4],
    prefix_read: usize,
    body: Vec<u8>,
    body_read: usize,
    body_charge: Option<OwnedSemaphorePermit>,
    maximum: usize,
    budget: Budget,
}

impl Reader {
    pub(super) fn new(
        input: Box<dyn AsyncRead + Unpin + Send>,
        maximum: usize,
        budget: Budget,
    ) -> Self {
        Self {
            input,
            prefix: [0; 4],
            prefix_read: 0,
            body: Vec::new(),
            body_read: 0,
            body_charge: None,
            maximum,
            budget,
        }
    }

    /// Offsets live in the reader, so losing a select never discards partial I/O.
    pub(super) async fn next(&mut self) -> Result<Option<Charged<Frame>>, TransportError> {
        while self.prefix_read < 4 {
            let count = self
                .input
                .read(&mut self.prefix[self.prefix_read..])
                .await
                .map_err(|error| TransportError::Io(error.to_string()))?;
            if count == 0 {
                return if self.prefix_read == 0 {
                    Ok(None)
                } else {
                    Err(TransportError::Protocol("truncated frame prefix".into()))
                };
            }
            self.prefix_read += count;
        }
        if self.body_charge.is_none() {
            let length = u32::from_be_bytes(self.prefix) as usize;
            if length == 0 || length > self.maximum {
                return Err(TransportError::Protocol(
                    "frame length outside configured bounds".into(),
                ));
            }
            self.body_charge = Some(self.budget.reserve(length)?);
            self.body = vec![0; length];
        }
        while self.body_read < self.body.len() {
            let count = self
                .input
                .read(&mut self.body[self.body_read..])
                .await
                .map_err(|error| TransportError::Io(error.to_string()))?;
            if count == 0 {
                return Err(TransportError::Protocol("truncated frame body".into()));
            }
            self.body_read += count;
        }
        let charge = self
            .budget
            .reserve(preflight::allocation_bound(&self.body)?)?;
        let frame = Charged {
            value: decode_frame(&self.body)?,
            charge,
        };
        self.body = Vec::new();
        self.body_charge = None;
        self.body_read = 0;
        self.prefix_read = 0;
        Ok(Some(frame))
    }
}

pub(super) struct Writer {
    output: Option<Box<dyn AsyncWrite + Unpin + Send>>,
    queue: VecDeque<Charged<Vec<u8>>>,
    offset: usize,
    flushing: bool,
    budget: Budget,
}

impl Writer {
    pub(super) fn new(output: Box<dyn AsyncWrite + Unpin + Send>, budget: Budget) -> Self {
        Self {
            output: Some(output),
            queue: VecDeque::new(),
            offset: 0,
            flushing: false,
            budget,
        }
    }

    pub(super) fn prepare(
        &self,
        frame: &Frame,
        maximum: usize,
    ) -> Result<Charged<Vec<u8>>, TransportError> {
        let bytes = encode_frame(frame)?;
        if bytes.len().saturating_sub(4) > maximum {
            return Err(TransportError::Capacity);
        }
        let charge = self.budget.reserve(bytes.len().saturating_add(256))?;
        Ok(Charged {
            value: bytes,
            charge,
        })
    }

    pub(super) fn enqueue(&mut self, bytes: Charged<Vec<u8>>) {
        self.queue.push_back(bytes);
    }
    pub(super) fn pending(&self) -> bool {
        self.flushing || !self.queue.is_empty()
    }
    pub(super) fn close(&mut self) {
        self.output = None;
        self.queue.clear();
        self.flushing = false;
    }

    pub(super) async fn write_one_frame(&mut self) -> Result<(), TransportError> {
        let output = self.output.as_mut().ok_or(TransportError::Closed)?;
        if self.flushing {
            output
                .flush()
                .await
                .map_err(|error| TransportError::Io(error.to_string()))?;
            self.flushing = false;
            return Ok(());
        }
        if let Some(frame) = self.queue.front() {
            while self.offset < frame.value.len() {
                let count = output
                    .write(&frame.value[self.offset..])
                    .await
                    .map_err(|error| TransportError::Io(error.to_string()))?;
                if count == 0 {
                    return Err(TransportError::Io("zero-length write".into()));
                }
                self.offset += count;
            }
            self.queue.pop_front();
            self.offset = 0;
            self.flushing = true;
        }
        output
            .flush()
            .await
            .map_err(|error| TransportError::Io(error.to_string()))?;
        self.flushing = false;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ProcessState {
    Running,
    Reaped,
    ReapFailed,
}

struct ReapingChild(tokio::process::Child);

impl Drop for ReapingChild {
    fn drop(&mut self) {
        let _ = self.0.start_kill();
    }
}

impl ProcessState {
    pub(super) const fn reaped(self) -> bool {
        matches!(self, Self::Reaped)
    }
}

/// This task owns the actual child until wait completes, even after every
/// application future and driver has gone away. It captures no local runtime.
pub(super) fn supervise(
    child: tokio::process::Child,
    mut closing: watch::Receiver<Option<Instant>>,
) -> watch::Receiver<ProcessState> {
    let (state, receive) = watch::channel(ProcessState::Running);
    tokio::spawn(async move {
        let mut child = ReapingChild(child);
        let mut stopping = false;
        let mut kill_at = None;
        loop {
            if !stopping && (closing.borrow().is_some() || closing.has_changed().is_err()) {
                let now = Instant::now();
                let deadline = (*closing.borrow()).unwrap_or(now);
                kill_at.get_or_insert_with(|| now + deadline.saturating_duration_since(now) / 2);
            }
            tokio::select! {
                result = child.0.wait() => {
                    state.send_replace(if result.is_ok() { ProcessState::Reaped } else { ProcessState::ReapFailed });
                    break;
                }
                () = async {
                    match kill_at {
                        Some(deadline) => tokio::time::sleep_until(deadline).await,
                        None => std::future::pending().await,
                    }
                }, if !stopping => {
                    let _ = child.0.start_kill();
                    stopping = true;
                }
                _ = closing.changed(), if !stopping && kill_at.is_none() => {}
            }
        }
    });
    receive
}
