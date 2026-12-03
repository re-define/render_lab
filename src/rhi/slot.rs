//! Physical allocations owned by one timeline-retired frame slot.
use super::*;

#[derive(Hash, PartialEq, Eq)]
struct BindingKey {
    label: String,
    owner: Option<u64>,
    occurrence: usize,
}

pub(super) struct FrameSlot {
    // Drop command buffers before releasing the descriptor heap address.
    pub recorders: Vec<Recorder>,
    pub heap: Heap,
    pub resources: Vec<Physical>,
    pub image_arenas: Vec<Arc<device::ImageArena>>,
    layout: Vec<BindingKey>,
    // Only opted-in work buffers survive a missing producer, for a bounded number of slot uses.
    idle: HashMap<BindingKey, (Physical, u64)>,
    epoch: u64,
}

impl FrameSlot {
    pub fn new(g: &Arc<Gpu>, index: usize) -> Result<Self> {
        Ok(Self {
            heap: Heap::new(g, 16, index)?,
            resources: Vec::new(),
            image_arenas: Vec::new(),
            recorders: Vec::new(),
            layout: Vec::new(),
            idle: HashMap::new(),
            epoch: 0,
        })
    }

    pub fn clear(&mut self) {
        self.resources.clear();
        self.image_arenas.clear();
        self.layout.clear();
        self.idle.clear();
        self.heap.slots.fill(None);
    }

    pub fn has_spare_buffer_capacity(&self) -> bool {
        self.resources.iter().any(|resource| {
            matches!(resource, Physical::Buffer(buffer) if buffer.size > buffer.used_bytes())
        })
    }

    pub fn bind_layout(&mut self, graph: &Graph) {
        self.epoch += 1;
        self.idle.retain(|_, (_, last)| self.epoch - *last <= 120);
        let bindings = graph.resources.iter().enumerate().map(|(i, (name, _))| {
            (
                name.as_str(),
                graph.scratch_owners.get(&Resource(i)).copied(),
            )
        });
        let prefix = self
            .layout
            .iter()
            .zip(bindings.clone())
            .take_while(|(key, (name, owner))| key.label == *name && key.owner == *owner)
            .count();
        if prefix == self.layout.len() && prefix == graph.resources.len() {
            return;
        }

        // An inserted pass may shift every following descriptor index. Rebind by identity
        // before checking Vulkan usage, storage shape, and byte range in Backend::prepare.
        let mut available = std::mem::take(&mut self.idle);
        for (key, item) in self
            .layout
            .drain(prefix..)
            .zip(self.resources.drain(prefix..))
        {
            available.insert(key, (item, self.epoch));
        }
        let mut occurrences = HashMap::new();
        // Count duplicate names in the retained prefix so suffix identities remain stable.
        for binding in bindings.clone().take(prefix) {
            *occurrences.entry(binding).or_insert(0) += 1;
        }
        for (name, owner) in bindings.skip(prefix) {
            let next = occurrences.entry((name, owner)).or_insert(0);
            let key = BindingKey {
                label: name.into(),
                owner,
                occurrence: *next,
            };
            *next += 1;
            let item = available
                .remove(&key)
                .map_or(Physical::Vacant, |(item, _)| item);
            self.resources.push(item);
            self.layout.push(key);
        }
        available.retain(|key, (item, _)| {
            if key.owner.is_some() {
                match item {
                    Physical::Buffer(buffer) => {
                        buffer.use_bytes(0);
                        true
                    }
                    Physical::Acceleration(_) => true,
                    _ => false,
                }
            } else {
                false
            }
        });
        self.idle = available;
        self.heap.slots[prefix..].fill(None);
    }
}

// Alternating 1x and 1.5x power-of-two tiers cap growth slack at 50%.
fn tier(bytes: u64, limit: u64) -> u64 {
    let upper = bytes.next_power_of_two();
    let mid = upper - upper / 4;
    (if bytes <= mid { mid } else { upper })
        .min(limit)
        .max(bytes)
}

/// Use the configured quantum for large requests. Requests below a quarter quantum stay exact,
/// and dedicated-sized buffers reserve growth headroom to amortize expensive driver frees.
pub(super) fn transient_capacity(bytes: u64, quantum: u64, limit: u64) -> u64 {
    if quantum == 0 || bytes < quantum.div_ceil(4) || bytes >= limit {
        return bytes;
    }
    let step = quantum.min((1u64 << bytes.ilog2()).div_ceil(4));
    let target = if bytes > allocator::MAX_POOLED_BUFFER {
        bytes.saturating_add(bytes / 4)
    } else {
        bytes
    };
    target
        .checked_next_multiple_of(step)
        .filter(|&n| n <= limit)
        .unwrap_or(bytes)
}

/// Keep the high-water mark across noise near a bucket boundary, but retire large stale
/// capacities after a material decrease in demand (e.g. switching to a sparse camera).
pub(super) fn transient_fits(capacity: u64, bytes: u64, quantum: u64) -> bool {
    capacity == bytes || (quantum != 0 && bytes < capacity && capacity <= bytes.saturating_mul(2))
}

pub(super) fn memory_pressure(error: &anyhow::Error) -> bool {
    error.is::<memory::BudgetExceeded>()
        || matches!(
            error.downcast_ref::<vk::ErrorCode>(),
            Some(&vk::ErrorCode::OUT_OF_DEVICE_MEMORY | &vk::ErrorCode::OUT_OF_HOST_MEMORY)
        )
}

pub(super) fn allocate_transient(
    g: &Arc<Gpu>,
    bytes: u64,
    quantum: u64,
    usage: vk::BufferUsageFlags,
    prefer_local: bool,
    prefer_host_cached: bool,
    tag: Purpose<'_>,
) -> Result<Buffer> {
    let padded = transient_capacity(bytes, quantum, u64::from(g.limits.max_storage_buffer_range));
    if padded > bytes && g.allocator.lock().unwrap().stats.allows(true, padded) {
        match Buffer::try_padded(g, padded, usage, prefer_local, prefer_host_cached, tag) {
            Err(e) if memory_pressure(&e) || e.is::<allocator::NoCompatibleMemoryType>() => {}
            other => return other,
        }
    }
    Buffer::new_mapped(g, bytes, usage, prefer_local, prefer_host_cached, tag)
}

pub(super) fn allocate_scratch(
    g: &Arc<Gpu>,
    bytes: u64,
    usage: vk::BufferUsageFlags,
    tag: Purpose<'_>,
) -> Result<Buffer> {
    let limit = u64::from(g.limits.max_storage_buffer_range);
    ensure!(bytes <= limit, "storage buffer exceeds device limit");
    let headroom = {
        let allocator = g.allocator.lock().unwrap();
        let ledger = &allocator.stats;
        ledger.budget_bytes.map_or(limit, |cap| {
            limit.min(cap.saturating_sub(ledger.device_local.total()))
        })
    };
    let capacity = tier(bytes, headroom);
    let memory_pressure = |error: &anyhow::Error| {
        error.is::<memory::BudgetExceeded>()
            || error.downcast_ref::<vk::ErrorCode>() == Some(&vk::ErrorCode::OUT_OF_DEVICE_MEMORY)
    };
    if capacity > bytes {
        match Buffer::device(g, capacity, usage, tag) {
            Err(error) if memory_pressure(&error) => {}
            result => return result,
        }
    }
    match Buffer::device(g, bytes, usage, tag) {
        Err(error) if memory_pressure(&error) => Buffer::new(g, bytes, usage, true, tag),
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::{tier, transient_capacity, transient_fits};

    #[test]
    fn retained_capacity_bounds_size_rounding_and_shrinkage() {
        const MIB: u64 = 1 << 20;
        let quantum = 4 * MIB;
        for (request, limit, expected) in [
            (0, u64::MAX, 0),
            (16, u64::MAX, 16),
            (MIB - 1, u64::MAX, MIB - 1),
            (MIB + 1, u64::MAX, MIB + MIB / 4),
            (16 * MIB + 1, u64::MAX, 24 * MIB),
            (16 * MIB + 1, 17 * MIB, 16 * MIB + 1),
            (u64::MAX - 1, u64::MAX, u64::MAX - 1),
        ] {
            assert_eq!(transient_capacity(request, quantum, limit), expected);
            assert_eq!(transient_capacity(request, 0, limit), request);
        }
        assert!(transient_fits(20 * MIB, 10 * MIB, quantum));
        assert!(!transient_fits(20 * MIB, 10 * MIB - 1, quantum));
        assert!(!transient_fits(20 * MIB, 20 * MIB + 1, quantum));
        assert!(!transient_fits(20 * MIB, 20 * MIB - 1, 0));
        assert!(transient_fits(20 * MIB, 20 * MIB, 0));
    }

    #[test]
    fn capacity_tiers_respect_range_and_budget_without_truncating_requests() {
        for (requested, limit, expected) in [
            (1024, 4096, 1024),
            (1025, 4096, 1536),
            (1537, 4096, 2048),
            (1537, 1600, 1600),
            (1537, 0, 1537),
            (u32::MAX as u64, u32::MAX as u64, u32::MAX as u64),
        ] {
            assert_eq!(tier(requested, limit), expected);
        }
    }
}
