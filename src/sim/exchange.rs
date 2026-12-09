//! Lock-free, zero-`unsafe` cross-thread exchange primitives for simulation, physics, and UAF animation.
//!
//! - [`TripleBuffer`] provides wait-free, zero-contention latest-snapshot transfer between one
//!   producer thread and one consumer thread (or multiple consumers via [`SnapshotBroadcast`]).
//! - [`CommandBuffer`] provides low-overhead double-buffered FIFO command transfer with recycled
//!   backing storage (steady-state zero allocation).

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU8, Ordering},
};

const IDX_MASK: u8 = 0b11;
const DIRTY_BIT: u8 = 0b100;

struct TripleInner<T> {
    slots: [Mutex<T>; 3],
    /// Lower 2 bits hold the index of the shared middle slot (`0..=2`);
    /// bit 2 (`DIRTY_BIT`) is set when the producer has published a newer value.
    middle: AtomicU8,
}

/// Producer endpoint of a zero-`unsafe` triple buffer.
///
/// The invariant `{writer.back, inner.middle & 3, reader.front} == {0, 1, 2}` holds across
/// every atomic swap, so `slots[self.back]` is guaranteed exclusively owned by the writer and
/// locking it never contends with the reader.
pub struct TripleWriter<T> {
    inner: Arc<TripleInner<T>>,
    back: u8,
}

/// Consumer endpoint of a zero-`unsafe` triple buffer.
pub struct TripleReader<T> {
    inner: Arc<TripleInner<T>>,
    front: u8,
}

/// Create a linked `(TripleWriter, TripleReader)` pair initialized with `initial`.
pub fn triple_buffer<T: Clone>(initial: T) -> (TripleWriter<T>, TripleReader<T>) {
    let inner = Arc::new(TripleInner {
        slots: [
            Mutex::new(initial.clone()),
            Mutex::new(initial.clone()),
            Mutex::new(initial),
        ],
        middle: AtomicU8::new(1),
    });
    (
        TripleWriter {
            inner: inner.clone(),
            back: 0,
        },
        TripleReader { inner, front: 2 },
    )
}

impl<T> TripleWriter<T> {
    /// Publish a new snapshot into the writer's private back buffer and swap it atomically
    /// into the middle slot for the consumer.
    pub fn write(&mut self, value: T) {
        let mut slot = self.inner.slots[usize::from(self.back)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *slot = value;
        drop(slot);
        let prev = self
            .inner
            .middle
            .swap(self.back | DIRTY_BIT, Ordering::AcqRel);
        self.back = prev & IDX_MASK;
    }

    /// Mutate the private back slot in place and publish it atomically.
    pub fn write_with(&mut self, f: impl FnOnce(&mut T)) {
        let mut slot = self.inner.slots[usize::from(self.back)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f(&mut slot);
        drop(slot);
        let prev = self
            .inner
            .middle
            .swap(self.back | DIRTY_BIT, Ordering::AcqRel);
        self.back = prev & IDX_MASK;
    }
}

impl<T> TripleReader<T> {
    /// Advance to the latest published snapshot if one is available. Returns `true` if a new
    /// snapshot was acquired.
    pub fn refresh(&mut self) -> bool {
        let state = self.inner.middle.load(Ordering::Acquire);
        if (state & DIRTY_BIT) == 0 {
            return false;
        }
        let prev = self.inner.middle.swap(self.front, Ordering::AcqRel);
        self.front = prev & IDX_MASK;
        true
    }

    /// Refresh if newer data exists and inspect the consumer's private front buffer without
    /// contending with the producer.
    pub fn read_with<R>(&mut self, f: impl FnOnce(&T) -> R) -> R {
        self.refresh();
        let slot = self.inner.slots[usize::from(self.front)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f(&slot)
    }

    /// Refresh and clone the latest snapshot (`O(1)` when `T` is `Arc<...>`).
    pub fn read_cloned(&mut self) -> T
    where
        T: Clone,
    {
        self.read_with(Clone::clone)
    }
}

/// Multi-subscriber wait-free publisher fanning out `Arc<T>` snapshots to dedicated
/// [`TripleReader`] endpoints (e.g., Main Thread and UAF Animation Workers) with zero
/// reader-reader or writer-reader contention.
pub struct SnapshotBroadcast<T> {
    writers: Vec<TripleWriter<Arc<T>>>,
    latest: Arc<T>,
}

impl<T> SnapshotBroadcast<T> {
    pub fn new(initial: Arc<T>) -> Self {
        Self {
            writers: Vec::new(),
            latest: initial,
        }
    }

    /// Register a new independent subscriber initialized with the latest snapshot.
    pub fn subscribe(&mut self) -> TripleReader<Arc<T>> {
        let (writer, reader) = triple_buffer(self.latest.clone());
        self.writers.push(writer);
        reader
    }

    /// Publish a new immutable snapshot to every subscriber (`O(subscribers)` atomic swaps).
    pub fn publish(&mut self, value: Arc<T>) {
        self.latest = value.clone();
        for writer in &mut self.writers {
            writer.write(value.clone());
        }
    }

    pub fn latest(&self) -> &Arc<T> {
        &self.latest
    }
}

struct CommandInner<C> {
    pending: Mutex<Vec<C>>,
    has_pending: AtomicBool,
}

/// Thread-safe cloneable producer handle for [`command_buffer`].
pub struct CommandSender<C> {
    inner: Arc<CommandInner<C>>,
}

impl<C> Clone for CommandSender<C> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

/// Consumer handle for [`command_buffer`] that drains commands by swapping a recycled buffer.
pub struct CommandReceiver<C> {
    inner: Arc<CommandInner<C>>,
    scratch: Vec<C>,
}

/// Create a double-buffered command channel with recycled backing memory.
pub fn command_buffer<C>() -> (CommandSender<C>, CommandReceiver<C>) {
    let inner = Arc::new(CommandInner {
        pending: Mutex::new(Vec::new()),
        has_pending: AtomicBool::new(false),
    });
    (
        CommandSender {
            inner: inner.clone(),
        },
        CommandReceiver {
            inner,
            scratch: Vec::new(),
        },
    )
}

impl<C> CommandSender<C> {
    pub fn push(&self, cmd: C) {
        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(cmd);
        self.inner.has_pending.store(true, Ordering::Release);
    }

    pub fn extend(&self, iter: impl IntoIterator<Item = C>) {
        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        let before = pending.len();
        pending.extend(iter);
        if pending.len() > before {
            self.inner.has_pending.store(true, Ordering::Release);
        }
    }

    pub fn has_pending(&self) -> bool {
        self.inner.has_pending.load(Ordering::Acquire)
    }
}

impl<C> CommandReceiver<C> {
    /// Swap out all pending commands in O(1) time without holding the lock during processing.
    pub fn drain(&mut self) -> &[C] {
        self.scratch.clear();
        if !self.inner.has_pending.swap(false, Ordering::AcqRel) {
            return &self.scratch;
        }
        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::swap(&mut *pending, &mut self.scratch);
        &self.scratch
    }

    /// Take ownership of all pending commands into `out`, reusing `out`'s allocation.
    pub fn drain_into(&mut self, out: &mut Vec<C>) {
        out.clear();
        if !self.inner.has_pending.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::swap(&mut *pending, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn triple_buffer_preserves_monotonic_snapshots_under_concurrent_stress() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Frame {
            seq: u64,
            checksum: u64,
        }
        let (mut writer, mut reader) = triple_buffer(Frame {
            seq: 0,
            checksum: 0,
        });
        let done = Arc::new(AtomicBool::new(false));
        let done_r = done.clone();

        let consumer = thread::spawn(move || {
            let mut last_seq = 0u64;
            let mut reads = 0u64;
            while !done_r.load(Ordering::Acquire) || reader.refresh() {
                let f = reader.read_cloned();
                assert_eq!(f.checksum, f.seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                assert!(f.seq >= last_seq, "non-monotonic triple buffer read");
                last_seq = f.seq;
                reads += 1;
            }
            (last_seq, reads)
        });

        for seq in 1..=20_000u64 {
            writer.write(Frame {
                seq,
                checksum: seq.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            });
        }
        done.store(true, Ordering::Release);
        let (final_seq, reads) = consumer.join().expect("consumer panicked");
        assert_eq!(final_seq, 20_000);
        assert!(reads > 0);
    }

    #[test]
    fn snapshot_broadcast_delivers_independently_to_multiple_readers() {
        let mut hub = SnapshotBroadcast::new(Arc::new(0u64));
        let mut main_r = hub.subscribe();
        let mut anim_r = hub.subscribe();
        hub.publish(Arc::new(42));
        assert_eq!(*main_r.read_cloned(), 42);
        assert_eq!(*anim_r.read_cloned(), 42);
        hub.publish(Arc::new(99));
        assert_eq!(*anim_r.read_cloned(), 99);
        assert_eq!(*main_r.read_cloned(), 99);
    }

    #[test]
    fn command_buffer_preserves_fifo_order_across_threads() {
        let (tx, mut rx) = command_buffer::<u64>();
        let tx2 = tx.clone();
        let p = thread::spawn(move || {
            for i in 0..5000 {
                tx2.push(i);
            }
        });
        p.join().expect("producer panicked");
        let mut out = Vec::new();
        rx.drain_into(&mut out);
        assert_eq!(out.len(), 5000);
        assert!(out.iter().enumerate().all(|(i, &v)| i as u64 == v));
        assert!(rx.drain().is_empty());
    }
}
