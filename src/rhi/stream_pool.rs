//! Fixed-size stream pages share device buffers. Frame slots and leases retain each range
//! until all GPU readers have retired on their respective queue timelines.
use super::*;
use crate::streaming::PAGE_BYTES;
use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};

const PAGES_PER_SLAB: usize = 512;

enum ReturnRange {
    Page(Arc<Mutex<Vec<u16>>>, Arc<AtomicU64>),
    Transient(Arc<Mutex<allocator::FreeRanges>>),
}
pub(super) struct BufferRange {
    pub buffer: Arc<Buffer>,
    pub offset: u64,
    pub size: u64,
    pub copy_ready: std::sync::OnceLock<(u64, usize, u64)>,
    returned: Option<ReturnRange>,
}

impl BufferRange {
    pub fn transient(
        buffer: Arc<Buffer>,
        offset: u64,
        size: u64,
        heap: Arc<Mutex<allocator::FreeRanges>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            buffer,
            offset,
            size,
            copy_ready: Default::default(),
            returned: Some(ReturnRange::Transient(heap)),
        })
    }
    pub fn staging(buffer: Arc<Buffer>, offset: u64, size: u64) -> Arc<Self> {
        Arc::new(Self {
            buffer,
            offset,
            size,
            copy_ready: Default::default(),
            returned: None,
        })
    }
}
impl Drop for BufferRange {
    fn drop(&mut self) {
        match &self.returned {
            Some(ReturnRange::Page(free, retired)) => {
                free.lock()
                    .unwrap()
                    .push((self.offset / PAGE_BYTES as u64) as u16);
                retired.fetch_add(1, Ordering::Relaxed);
            }
            Some(ReturnRange::Transient(free)) => free
                .lock()
                .unwrap()
                .release(self.offset..self.offset + self.size),
            None => (),
        }
    }
}

struct Slab {
    buffer: Arc<Buffer>,
    free: Arc<Mutex<Vec<u16>>>,
    last_active: u64,
}
impl Slab {
    fn take(&mut self, epoch: u64, retired: &Arc<AtomicU64>) -> Option<Arc<BufferRange>> {
        let slot = self.free.lock().unwrap().pop()?;
        self.last_active = epoch;
        Some(Arc::new(BufferRange {
            buffer: self.buffer.clone(),
            offset: u64::from(slot) * PAGE_BYTES as u64,
            size: PAGE_BYTES as u64,
            copy_ready: Default::default(),
            returned: Some(ReturnRange::Page(self.free.clone(), retired.clone())),
        }))
    }
}

#[derive(Default)]
pub(super) struct StreamPagePool {
    slabs: Vec<Slab>,
    created: u64,
    destroyed: u64,
    relocated: u64,
    retired: Arc<AtomicU64>,
}
impl StreamPagePool {
    pub fn counters(&self) -> memory::StreamPageCounters {
        memory::StreamPageCounters {
            created: self.created,
            destroyed: self.destroyed,
            relocated: self.relocated,
            retired: self.retired.load(Ordering::Relaxed),
        }
    }
    pub fn record_relocated(&mut self, pages: u64) {
        self.relocated += pages;
    }
    pub fn trim(&mut self, epoch: u64, standby: u64) {
        let destroyed = &mut self.destroyed;
        self.slabs.retain_mut(|s| {
            if Arc::strong_count(&s.buffer) > 1 {
                s.last_active = epoch;
                true
            } else if epoch.saturating_sub(s.last_active) < standby {
                true
            } else {
                *destroyed += s.buffer.size / PAGE_BYTES as u64;
                false
            }
        });
    }
    pub fn allocate(
        &mut self,
        gpu: &Arc<Gpu>,
        usage: vk::BufferUsageFlags,
        epoch: u64,
    ) -> Result<Arc<BufferRange>> {
        if let Some(page) = self
            .slabs
            .iter_mut()
            .filter(|s| s.buffer.usage.contains(usage))
            .find_map(|s| s.take(epoch, &self.retired))
        {
            self.created += 1;
            return Ok(page);
        }
        let available = gpu.allocator.lock().unwrap().stats.stream_available();
        let mut pages = (available / PAGE_BYTES as u64).clamp(1, PAGES_PER_SLAB as u64);
        // Small budgets and driver fragmentation can still admit a smaller slab.
        let buffer = loop {
            match Buffer::device(
                gpu,
                pages * PAGE_BYTES as u64,
                usage,
                Class::StreamPage.named("Stream page slab"),
            ) {
                Ok(b) => break Arc::new(b),
                Err(e) if pages > 1 && slot::memory_pressure(&e) => pages /= 2,
                Err(e) => return Err(e),
            }
        };
        let mut slab = Slab {
            buffer,
            free: Arc::new(Mutex::new((0..pages as u16).rev().collect())),
            last_active: epoch,
        };
        let page = slab.take(epoch, &self.retired).unwrap();
        self.created += 1;
        self.slabs.push(slab);
        Ok(page)
    }
}

pub(super) type ResidentPages =
    HashMap<(u64, usize), (Weak<crate::streaming::Lease>, Arc<BufferRange>)>;

pub(super) struct Move {
    pub key: (u64, usize),
    pub from: Arc<BufferRange>,
    pub to: Arc<BufferRange>,
    pub uploaded: Option<(usize, u64)>,
}
impl StreamPagePool {
    /// Move only initialized pages, only into already committed earlier slabs. Limiting
    /// each batch keeps copy bandwidth bounded and guarantees progress toward fewer slabs.
    pub fn pack(&mut self, pages: &ResidentPages, generation: u64, epoch: u64) -> Vec<Move> {
        let mut result = Vec::new();
        for i in (1..self.slabs.len()).rev() {
            let (earlier, later) = self.slabs.split_at_mut(i);
            let source = &later[0];
            let capacity = source.buffer.size / PAGE_BYTES as u64;
            let used = capacity - source.free.lock().unwrap().len() as u64;
            if used == 0 || used > capacity / 4 {
                continue;
            }
            let usage = source.buffer.usage;
            if !earlier.iter().any(|slab| {
                slab.buffer.usage.contains(usage) && !slab.free.lock().unwrap().is_empty()
            }) {
                continue;
            }
            for (&key, (weak, from)) in pages {
                if !Arc::ptr_eq(&source.buffer, &from.buffer) {
                    continue;
                }
                let Some(lease) = weak
                    .upgrade()
                    .filter(|lease| lease.is_complete() && !lease.is_detached())
                else {
                    continue;
                };
                let Some(to) = earlier
                    .iter_mut()
                    .filter(|s| s.buffer.usage.contains(usage))
                    .find_map(|s| s.take(epoch, &self.retired))
                else {
                    break;
                };
                result.push(Move {
                    key,
                    from: from.clone(),
                    to,
                    uploaded: lease.wait_point(generation),
                });
                if result.len() == 8 {
                    return result;
                }
            }
        }
        result
    }
}

#[derive(Default)]
pub(super) struct Compaction {
    recorder: Option<Recorder>,
    pending: Option<(usize, u64, Vec<Move>)>,
}
impl Compaction {
    pub fn advance(
        &mut self,
        gpu: &Arc<Gpu>,
        queue: &mut queues::Timelines,
        pool: &mut StreamPagePool,
        pages: &mut ResidentPages,
        epoch: u64,
    ) -> Result<usize> {
        if let Some((q, point, _)) = &self.pending {
            if !queue.point_complete(*q, *point)? {
                return Ok(0);
            }
            self.pending.take();
        }
        if pool.slabs.len() < 2 || !epoch.is_multiple_of(16) {
            return Ok(0);
        }
        let moves = pool.pack(pages, queue.generation, epoch);
        if moves.is_empty() {
            return Ok(0);
        }
        if self.recorder.is_none() {
            let q = queues::physical_queue(Queue::Transfer, gpu.queues.len());
            self.recorder = Some(Recorder::new_for_queue(gpu, q)?);
        }
        let recorder = self.recorder.as_ref().unwrap();
        unsafe {
            gpu.dev
                .reset_command_pool(recorder.pool, vk::CommandPoolResetFlags::empty())?;
            gpu.dev.begin_command_buffer(
                recorder.cmd,
                &vk::CommandBufferBeginInfo::builder()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for m in &moves {
                let copy = vk::BufferCopy::builder()
                    .src_offset(m.from.offset)
                    .dst_offset(m.to.offset)
                    .size(m.from.size);
                gpu.dev
                    .cmd_copy_buffer(recorder.cmd, m.from.buffer.raw, m.to.buffer.raw, &[copy]);
            }
            gpu.dev.end_command_buffer(recorder.cmd)?;
        }
        let (q, point) = queue.submit_moves(recorder.cmd, &moves)?;
        for m in &moves {
            m.to.copy_ready
                .set((queue.generation, q, point))
                .expect("new destination range");
            pages.get_mut(&m.key).unwrap().1 = m.to.clone();
        }
        let n = moves.len();
        pool.record_relocated(n as u64);
        // Keep both sides alive even if the logical page is evicted during this copy.
        self.pending = Some((q, point, moves));
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    #[ignore = "requires Vulkan"]
    fn thousand_warm_pages_reuse_two_buffers_and_pin_old_ranges() -> Result<()> {
        let gpu = Gpu::open(false, crate::config::rhi()?)?;
        let mut pool = StreamPagePool::default();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let mut load = |epoch| {
            (0..1000)
                .map(|_| pool.allocate(&gpu, usage, epoch))
                .collect::<Result<Vec<_>>>()
        };
        let mut warm = load(0)?;
        let handles: HashSet<_> = warm.iter().map(|r| r.buffer.raw).collect();
        assert_eq!(handles.len(), 2);
        let pinned = warm.pop().unwrap();
        drop(warm);
        let before = gpu.allocator.lock().unwrap().stats.activity.clone();
        let (next, driver) = driver_profile::capture(|| load(1));
        let next = next?;
        assert_eq!((driver.buffers_created, driver.buffers_destroyed), (0, 0));
        let mut ranges = HashSet::new();
        for r in &next {
            assert!(handles.contains(&r.buffer.raw));
            assert!(ranges.insert((r.buffer.raw, r.offset)));
            assert!(r.offset.is_multiple_of(PAGE_BYTES as u64));
            assert!(r.offset + r.size <= r.buffer.size);
        }
        assert!(!ranges.contains(&(pinned.buffer.raw, pinned.offset)));
        let after = gpu.allocator.lock().unwrap().stats.activity.clone();
        assert_eq!(
            (before.allocations, before.frees),
            (after.allocations, after.frees)
        );
        drop(next);
        pool.trim(2, 0);
        assert_eq!(pool.slabs.len(), 1);
        drop(pinned);
        pool.trim(3, 0);
        assert!(pool.slabs.is_empty());
        let counters = pool.counters();
        assert_eq!(counters.created, 2000);
        assert_eq!(counters.retired, 2000);
        assert_eq!(counters.destroyed, 2 * PAGES_PER_SLAB as u64);
        assert_eq!(counters.relocated, 0);
        Ok(())
    }
}
