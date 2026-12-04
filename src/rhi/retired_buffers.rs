//! Driver releases for dedicated buffers from already-retired frame slots.
use super::*;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc,
};
use std::thread::JoinHandle;

enum Job {
    Release(Box<Buffer>),
    Drain(mpsc::Sender<()>),
}

pub(super) struct RetiredBuffers {
    sender: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    pending: Arc<AtomicU64>,
    limit: u64,
}

impl RetiredBuffers {
    /// An optional shrink can wait for the next retired use of the slot. Leave
    /// oversized allocations that can never enter this queue on the normal path.
    pub(super) fn delay_shrink(&self, buffer: &Buffer) -> bool {
        let bytes = buffer.allocation.allocated_bytes;
        !buffer.allocation.pooled
            && bytes > allocator::MAX_POOLED_BUFFER
            && bytes <= self.limit
            && self.pending.load(Ordering::Acquire) > self.limit - bytes
    }

    pub fn new(limit: u64) -> Result<Self> {
        let pending = Arc::new(AtomicU64::new(0));
        let mut queue = Self {
            sender: None,
            worker: None,
            pending: pending.clone(),
            limit,
        };
        if limit != 0 {
            let (send, recv) = mpsc::channel();
            queue.worker = Some(
                std::thread::Builder::new()
                    .name("RHI buffer retirement".into())
                    .spawn(move || {
                        while let Ok(job) = recv.recv() {
                            match job {
                                Job::Release(buffer) => {
                                    let bytes = buffer.allocation.allocated_bytes;
                                    drop(buffer);
                                    pending.fetch_sub(bytes, Ordering::Release);
                                }
                                Job::Drain(done) => {
                                    let _ = done.send(());
                                }
                            }
                        }
                    })?,
            );
            queue.sender = Some(send);
        }
        Ok(queue)
    }

    /// Only the RHI thread enqueues. The worker can only decrease the charged bytes.
    pub fn take(&self, resource: &mut Physical) -> Result<u64> {
        let (Some(sender), Physical::Buffer(buffer)) = (&self.sender, &*resource) else {
            return Ok(0);
        };
        let bytes = buffer.allocation.allocated_bytes;
        if buffer.allocation.pooled
            || bytes <= allocator::MAX_POOLED_BUFFER
            || bytes
                > self
                    .limit
                    .saturating_sub(self.pending.load(Ordering::Acquire))
        {
            return Ok(0);
        }
        let Physical::Buffer(buffer) = std::mem::replace(resource, Physical::Vacant) else {
            unreachable!()
        };
        self.pending.fetch_add(bytes, Ordering::Relaxed);
        if sender.send(Job::Release(Box::new(buffer))).is_err() {
            self.pending.fetch_sub(bytes, Ordering::Release);
            anyhow::bail!("buffer retirement worker stopped");
        }
        Ok(bytes)
    }

    pub fn has_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire) != 0
    }

    pub fn drain(&self) -> Result<()> {
        if self.has_pending()
            && let Some(sender) = &self.sender
        {
            let (done, wait) = mpsc::channel();
            sender
                .send(Job::Drain(done))
                .map_err(|_| anyhow::anyhow!("buffer retirement worker stopped"))?;
            wait.recv()?;
        }
        Ok(())
    }
}
impl Drop for RetiredBuffers {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
