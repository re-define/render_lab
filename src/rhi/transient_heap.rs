//! Cross-slot device-local scratch ranges. Only the last retired frame reference returns
//! an interval to its heap. RDG's queue-lifetime proof can share one interval within a frame.
use super::stream_pool::BufferRange;
use super::*;
use std::sync::Mutex;

struct Block {
    buffer: Arc<Buffer>,
    mapping: Option<ring_staging::Mapping>,
    ranges: Arc<Mutex<allocator::FreeRanges>>,
    last_active: u64,
}
pub(super) struct TransientHeapPool {
    buffer_block_bytes: u64,
    image_block_bytes: u64,
    blocks: Vec<Block>,
    images: Vec<ImageHeap>,
}
impl TransientHeapPool {
    pub fn new(config: crate::config::Rhi) -> Self {
        Self {
            buffer_block_bytes: u64::from(config.transient_heap_mib) << 20,
            image_block_bytes: u64::from(config.transient_image_heap_mib) << 20,
            blocks: Vec::new(),
            images: Vec::new(),
        }
    }
    pub fn trim(&mut self, epoch: u64, standby: u64) {
        self.images.retain_mut(|h| {
            if Arc::strong_count(&h.block) > 1 {
                h.last_active = epoch;
                true
            } else {
                epoch.saturating_sub(h.last_active) < standby
            }
        });
        self.blocks.retain_mut(|b| {
            if Arc::strong_count(&b.buffer) > 1 + usize::from(b.mapping.is_some()) {
                b.last_active = epoch;
                true
            } else {
                epoch.saturating_sub(b.last_active) < standby
            }
        });
    }
    pub fn allocate(
        &mut self,
        gpu: &Arc<Gpu>,
        bytes: u64,
        epoch: u64,
        header: Option<&[u8]>,
    ) -> Result<Arc<BufferRange>> {
        ensure!(
            bytes > 0 && bytes <= u64::from(gpu.limits.max_storage_buffer_range),
            "transient range exceeds device binding limit"
        );
        let alignment = gpu.limits.min_storage_buffer_offset_alignment.max(256);
        for b in &mut self.blocks {
            if b.mapping.is_some() == header.is_some()
                && let Some(offset) = b.ranges.lock().unwrap().take(bytes, alignment)
            {
                b.last_active = epoch;
                if let (Some(map), Some(data)) = (&mut b.mapping, header) {
                    map.write(offset, data);
                }
                return Ok(BufferRange::transient(
                    b.buffer.clone(),
                    offset,
                    bytes,
                    b.ranges.clone(),
                ));
            }
        }
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER;
        if gpu.ray.is_some() {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        let target = bytes
            .checked_next_multiple_of(self.buffer_block_bytes)
            .unwrap_or(bytes)
            .min(u64::from(gpu.limits.max_storage_buffer_range));
        let make = |size| {
            if header.is_some() {
                Buffer::new(
                    gpu,
                    size,
                    usage,
                    true,
                    Class::Transient.named("Transient append heap"),
                )
            } else {
                Buffer::device(
                    gpu,
                    size,
                    usage,
                    Class::Transient.named("Transient device heap"),
                )
            }
        };
        let buffer = Arc::new(match make(target) {
            Err(e) if target > bytes && slot::memory_pressure(&e) => make(bytes)?,
            other => other?,
        });
        let mut free = allocator::FreeRanges::new(buffer.size);
        let offset = free
            .take(bytes, alignment)
            .context("cannot place first transient range")?;
        let ranges = Arc::new(Mutex::new(free));
        let range = BufferRange::transient(buffer.clone(), offset, bytes, ranges.clone());
        let mapping = if let Some(data) = header {
            let mut map = ring_staging::Mapping::open(buffer.clone())?;
            map.write(offset, data);
            Some(map)
        } else {
            None
        };
        self.blocks.push(Block {
            mapping,
            buffer,
            ranges,
            last_active: epoch,
        });
        Ok(range)
    }
}

struct ImageHeap {
    block: Arc<device::ImageBlock>,
    free: Arc<Mutex<allocator::FreeRanges>>,
    last_active: u64,
}
impl TransientHeapPool {
    /// Optimal-tiling images have a separate memory domain from linear buffers. Each
    /// allocation base satisfies the strongest image alignment in the RDG alias group.
    pub fn image(
        &mut self,
        gpu: &Arc<Gpu>,
        plan: &transient::ArenaPlan,
        epoch: u64,
    ) -> Result<Arc<device::ImageArena>> {
        let alignment = plan.alignment.max(gpu.limits.buffer_image_granularity);
        for heap in &mut self.images {
            if heap.block.allocation.memory_type == plan.memory_type
                && let Some(offset) = heap.free.lock().unwrap().take(plan.size, alignment)
            {
                heap.last_active = epoch;
                return Ok(Arc::new(device::ImageArena {
                    block: heap.block.clone(),
                    offset,
                    bytes: plan.size,
                    free: heap.free.clone(),
                }));
            }
        }
        let (exact, pressured) = {
            let a = gpu.allocator.lock().unwrap();
            (a.stats.budget_bytes.is_some(), a.stats.driver_pressure)
        };
        let target = if exact || pressured {
            plan.size
        } else {
            plan.size
                .checked_next_multiple_of(self.image_block_bytes)
                .unwrap_or(plan.size)
        };
        let make = |n| {
            device::ImageBlock::new(
                gpu,
                plan.memory_type,
                n,
                Class::Transient.named("Transient optimal image heap"),
            )
        };
        let block = Arc::new(match make(target) {
            Err(e) if target > plan.size && slot::memory_pressure(&e) => make(plan.size)?,
            r => r?,
        });
        let mut ranges = allocator::FreeRanges::new(block.allocation.allocated_bytes);
        let offset = ranges
            .take(plan.size, alignment)
            .context("transient image range exceeds block")?;
        let free = Arc::new(Mutex::new(ranges));
        let arena = Arc::new(device::ImageArena {
            block: block.clone(),
            offset,
            bytes: plan.size,
            free: free.clone(),
        });
        self.images.push(ImageHeap {
            block,
            free,
            last_active: epoch,
        });
        Ok(arena)
    }
}
