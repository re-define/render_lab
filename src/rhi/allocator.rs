//! Device-memory blocks partitioned by memory type and Vulkan resource domain.
use super::*;
use std::{ops::Range, ptr::NonNull};

#[derive(Clone, Copy)]
pub(super) enum Target {
    Buffer(vk::Buffer, u64),
    Image(vk::Image),
}

impl Target {
    fn requirements(self, g: &Gpu) -> (vk::MemoryRequirements, bool, bool) {
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut result = vk::MemoryRequirements2::builder().push_next(&mut dedicated);
        unsafe {
            match self {
                Self::Buffer(b, _) => g.dev.get_buffer_memory_requirements2(
                    &vk::BufferMemoryRequirementsInfo2::builder().buffer(b),
                    &mut result,
                ),
                Self::Image(i) => g.dev.get_image_memory_requirements2(
                    &vk::ImageMemoryRequirementsInfo2::builder().image(i),
                    &mut result,
                ),
            }
        }
        let req = result.memory_requirements;
        let requires_dedicated = dedicated.requires_dedicated_allocation != 0;
        let prefers_dedicated = dedicated.prefers_dedicated_allocation != 0;
        (req, requires_dedicated, prefers_dedicated)
    }

    fn allocate_memory(
        self,
        g: &Gpu,
        ty: u32,
        bytes: u64,
        dedicated: bool,
        priority: f32,
    ) -> Result<vk::DeviceMemory, vk::ErrorCode> {
        let mut info = vk::MemoryAllocateInfo::builder()
            .allocation_size(bytes)
            .memory_type_index(ty);
        let mut addr =
            vk::MemoryAllocateFlagsInfo::builder().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        if matches!(self, Self::Buffer(..)) {
            info = info.push_next(&mut addr);
        }
        let mut owner = match self {
            Self::Buffer(b, _) => vk::MemoryDedicatedAllocateInfo::builder().buffer(b),
            Self::Image(i) => vk::MemoryDedicatedAllocateInfo::builder().image(i),
        };
        if dedicated {
            info = info.push_next(&mut owner);
        }
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::builder().priority(priority);
        if g.memory_priority {
            info = info.push_next(&mut prio);
        }
        driver_profile::measure(
            |t| &mut t.allocate_memory_ms,
            || unsafe { g.dev.allocate_memory(&info, None) },
        )
    }
}

const fn class_priority(class: Class) -> f32 {
    match class {
        Class::Infrastructure | Class::History | Class::Acceleration => 1.0,
        Class::Asset | Class::StreamPage | Class::StreamTexture => 0.75,
        Class::Transient | Class::BuildScratch | Class::PoolFree => 0.5,
    }
}

fn map_if_host_coherent(
    g: &Gpu,
    memory: vk::DeviceMemory,
    ty: u32,
    bytes: u64,
) -> Result<Option<Mapping>, vk::ErrorCode> {
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    if !g.memory.memory_types[ty as usize]
        .property_flags
        .contains(coherent)
    {
        return Ok(None);
    }
    let ptr = unsafe {
        g.dev
            .map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())?
    };
    Ok(Some(Mapping(
        NonNull::new(ptr.cast()).expect("mapped Vulkan pointer"),
    )))
}

#[derive(Clone, Copy)]
struct Mapping(NonNull<u8>);
// Each live Buffer owns a disjoint bound interval. Only &mut Buffer exposes its interval
// after the RHI's timeline retirement. The block stays mapped until its last interval returns.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

#[derive(Clone, Copy, Default)]
pub(super) struct Backing {
    pub memory: vk::DeviceMemory,
    mapping: Option<Mapping>,
    purpose: usize,
    capacity: u64,
    pub used: u64,
}

impl Backing {
    pub(super) fn is_mapped(&self) -> bool {
        self.mapping.is_some()
    }
    pub(super) fn host_ptr(&self, offset: u64) -> Option<NonNull<u8>> {
        self.mapping.map(|m| unsafe { m.0.add(offset as usize) })
    }
    /// The caller must exclusively own the bound range and retire conflicting GPU accesses.
    pub unsafe fn host_slice(&mut self, offset: u64, size: usize) -> Option<&mut [u8]> {
        self.mapping.map(|base| unsafe {
            std::slice::from_raw_parts_mut(base.0.as_ptr().add(offset as usize), size)
        })
    }
}

/// Vulkan returns a byte offset at release; keep the corresponding TLSF token in the owning block.
pub(super) struct FreeRanges {
    heap: xalloc::SysTlsf<u64>,
    live: HashMap<u64, xalloc::SysTlsfRegion>,
}
impl FreeRanges {
    pub(super) fn new(bytes: u64) -> Self {
        Self {
            heap: xalloc::SysTlsf::new(bytes),
            live: HashMap::new(),
        }
    }
    pub(super) fn take(&mut self, bytes: u64, alignment: u64) -> Option<u64> {
        let (token, offset) = self.heap.alloc_aligned(bytes, alignment)?;
        let prior = self.live.insert(offset, token);
        debug_assert!(prior.is_none());
        Some(offset)
    }
    pub(super) fn release(&mut self, range: Range<u64>) {
        let token = self
            .live
            .remove(&range.start)
            .expect("live allocation offset");
        // Tokens are removed exactly once from this heap’s offset map.
        unsafe {
            self.heap.dealloc_unchecked(token);
        }
    }
}
struct Block {
    local: bool,
    empty_since: Option<u64>,
    backing: Backing,
    bytes: u64,
    free: FreeRanges,
}

pub(super) struct Allocator {
    block_bytes: u64,
    pub stats: ManagedMemory,
    /// Blocks indexed by `(memory_type, is_image)` so suballocation and release avoid scanning
    /// unrelated memory types or resource domains.
    blocks: HashMap<(u32, bool), Vec<Block>>,
    tracker: purposes::Tracker,
}

#[derive(Debug)]
pub(super) struct NoCompatibleMemoryType;

impl std::fmt::Display for NoCompatibleMemoryType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no compatible memory type")
    }
}
impl std::error::Error for NoCompatibleMemoryType {}

enum BindStep {
    Pooled(Backing, AllocationInfo),
    NeedBlock {
        ty: u32,
        bytes: u64,
        local: bool,
        opener: usize,
        binding: AllocationInfo,
        is_image: bool,
    },
    NeedDedicated {
        ty: u32,
        local: bool,
        id: usize,
        binding: AllocationInfo,
    },
    OverBudget,
    StreamBudgetExceeded {
        live: u64,
        request: u64,
        limit: u64,
    },
}

impl Allocator {
    pub fn new(config: crate::config::Rhi) -> Self {
        Self {
            block_bytes: u64::from(config.persistent_heap_mib) << 20,
            stats: ManagedMemory::default(),
            blocks: HashMap::new(),
            tracker: Default::default(),
        }
    }

    /// Allocate and bind memory while releasing `g.allocator` around driver `vkAllocateMemory`
    /// and `vkMapMemory` calls so concurrent threads do not stall on driver allocations.
    pub fn allocate_unlocked(
        g: &Gpu,
        target: Target,
        flags: vk::MemoryPropertyFlags,
        prefer_local: bool,
        tag: Purpose<'_>,
    ) -> Result<(Backing, AllocationInfo)> {
        let class = tag.class;
        let is_image = matches!(target, Target::Image(_));
        let (req, requires_dedicated, prefers_dedicated) = target.requirements(g);
        // Honor driver dedicated-allocation preference for large images/attachments (>= 4 MiB)
        // to preserve lossless compression (DCC) and avoid fragmenting suballocation pools.
        let dedicated =
            requires_dedicated || (is_image && prefers_dedicated && req.size >= 4 << 20);
        let compatible = (0..g.memory.memory_type_count).filter(|&ty| {
            req.memory_type_bits & (1 << ty) != 0
                && g.memory.memory_types[ty as usize]
                    .property_flags
                    .contains(flags)
        });
        let local_type = |ty: u32| {
            g.memory.memory_types[ty as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        };
        let candidates: Vec<u32> = compatible
            .clone()
            .filter(|&ty| prefer_local && local_type(ty))
            .chain(compatible.filter(|&ty| !prefer_local || !local_type(ty)))
            .collect();
        let mut oom = None;
        let mut over_budget = false;
        let mut result_pair = None;
        for ty in candidates {
            let step = {
                let mut alloc = g.allocator.lock().unwrap();
                alloc.plan_bind(g, target, ty, req, dedicated, tag)
            };
            match step {
                BindStep::Pooled(backing, info) => {
                    result_pair = Some((backing, info));
                    break;
                }
                BindStep::StreamBudgetExceeded {
                    live,
                    request,
                    limit,
                } => {
                    return Err(memory::BudgetExceeded {
                        live,
                        request,
                        limit,
                    }
                    .into());
                }
                BindStep::OverBudget => {
                    over_budget = true;
                    continue;
                }
                BindStep::NeedBlock {
                    ty,
                    bytes,
                    local,
                    opener,
                    mut binding,
                    is_image,
                } => {
                    // Allocate and persistently map new pool block outside the allocator lock.
                    let driver_res = target
                        .allocate_memory(g, ty, bytes, false, class_priority(Class::PoolFree))
                        .and_then(|memory| {
                            let mapping = if is_image {
                                None
                            } else {
                                match map_if_host_coherent(g, memory, ty, bytes) {
                                    Ok(m) => m,
                                    Err(err) => {
                                        unsafe {
                                            g.dev.free_memory(memory, None);
                                        }
                                        return Err(err);
                                    }
                                }
                            };
                            Ok((memory, mapping))
                        });
                    match driver_res {
                        Ok((memory, mapping)) => {
                            let mut alloc = g.allocator.lock().unwrap();
                            if !alloc.stats.allows(local, bytes) {
                                drop(alloc);
                                unsafe {
                                    if mapping.is_some() {
                                        g.dev.unmap_memory(memory);
                                    }
                                    g.dev.free_memory(memory, None);
                                }
                            } else {
                                alloc.stats.allocate(Class::PoolFree, local, bytes);
                                alloc.tracker.row(opener).driver_allocated(bytes);
                                let mut block = Block {
                                    local,
                                    empty_since: None,
                                    backing: Backing {
                                        memory,
                                        mapping,
                                        purpose: opener,
                                        ..Default::default()
                                    },
                                    bytes,
                                    free: FreeRanges::new(bytes),
                                };
                                let offset = block
                                    .free
                                    .take(req.size, req.alignment)
                                    .expect("new block fits first range");
                                let backing = Backing {
                                    purpose: opener,
                                    ..block.backing
                                };
                                alloc.blocks.entry((ty, is_image)).or_default().push(block);
                                alloc.stats.pool_blocks += 1;
                                binding.pooled = true;
                                binding.offset = offset;
                                alloc.stats.range(class, local, req.size, true);
                                result_pair = Some((backing, binding));
                                break;
                            }
                        }
                        Err(
                            vk::ErrorCode::OUT_OF_DEVICE_MEMORY | vk::ErrorCode::MEMORY_MAP_FAILED,
                        ) => {
                            // Fall through to try an exact dedicated allocation for this type.
                        }
                        Err(e) => return Err(e.into()),
                    }
                    // Pool block failed (OOM or budget race): fall back to dedicated allocation.
                    let dedicated_step = {
                        let mut alloc = g.allocator.lock().unwrap();
                        alloc.plan_dedicated(g, ty, req.size, tag)
                    };
                    match dedicated_step {
                        BindStep::NeedDedicated {
                            ty,
                            local,
                            id,
                            binding,
                        } => {
                            match Self::allocate_dedicated_unlocked(
                                g, target, ty, req.size, local, id, class, binding,
                            )? {
                                Ok(pair) => {
                                    result_pair = Some(pair);
                                    break;
                                }
                                Err(e) => oom = Some(e),
                            }
                        }
                        BindStep::OverBudget => over_budget = true,
                        BindStep::StreamBudgetExceeded {
                            live,
                            request,
                            limit,
                        } => {
                            return Err(memory::BudgetExceeded {
                                live,
                                request,
                                limit,
                            }
                            .into());
                        }
                        _ => unreachable!(),
                    }
                }
                BindStep::NeedDedicated {
                    ty,
                    local,
                    id,
                    binding,
                } => {
                    match Self::allocate_dedicated_unlocked(
                        g, target, ty, req.size, local, id, class, binding,
                    )? {
                        Ok(pair) => {
                            result_pair = Some(pair);
                            break;
                        }
                        Err(e) => oom = Some(e),
                    }
                }
            }
        }
        let Some((mut backing, info)) = result_pair else {
            if let Some(e) = oom {
                return Err(e.into());
            }
            if over_budget {
                let alloc = g.allocator.lock().unwrap();
                return Err(memory::BudgetExceeded {
                    live: alloc.stats.device_local.total(),
                    request: req.size,
                    limit: alloc.stats.budget_bytes.expect("explicit limit"),
                }
                .into());
            }
            return Err(NoCompatibleMemoryType.into());
        };
        let capacity = match target {
            Target::Buffer(_, bytes) => bytes,
            Target::Image(_) => info.allocated_bytes,
        };
        {
            let mut alloc = g.allocator.lock().unwrap();
            alloc
                .tracker
                .row(backing.purpose)
                .bind(info.allocated_bytes, capacity);
        }
        backing.capacity = capacity;
        backing.used = capacity;
        Ok((backing, info))
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_dedicated_unlocked(
        g: &Gpu,
        target: Target,
        ty: u32,
        bytes: u64,
        local: bool,
        id: usize,
        class: Class,
        binding: AllocationInfo,
    ) -> Result<std::result::Result<(Backing, AllocationInfo), vk::ErrorCode>> {
        let is_image = matches!(target, Target::Image(_));
        match target.allocate_memory(g, ty, bytes, true, class_priority(class)) {
            Ok(memory) => {
                // Persistently map dedicated host-visible coherent buffers (e.g. descriptor heaps)
                // so repeated CPU writes execute zero vkMapMemory/vkUnmapMemory syscalls per frame.
                let mapping = if is_image {
                    None
                } else {
                    match map_if_host_coherent(g, memory, ty, bytes) {
                        Ok(m) => m,
                        Err(vk::ErrorCode::MEMORY_MAP_FAILED) => None,
                        Err(err) => {
                            unsafe {
                                g.dev.free_memory(memory, None);
                            }
                            return Err(err.into());
                        }
                    }
                };
                let mut alloc = g.allocator.lock().unwrap();
                alloc.stats.allocate(class, local, bytes);
                if class == Class::StreamPage {
                    alloc.stats.stream_pool_bytes += bytes;
                }
                alloc.tracker.row(id).driver_allocated(bytes);
                Ok(Ok((
                    Backing {
                        memory,
                        mapping,
                        purpose: id,
                        ..Default::default()
                    },
                    binding,
                )))
            }
            Err(e @ vk::ErrorCode::OUT_OF_DEVICE_MEMORY) => Ok(Err(e)),
            Err(e) => Err(e.into()),
        }
    }

    pub fn allocate_arena_unlocked(
        g: &Gpu,
        ty: u32,
        bytes: u64,
        tag: Purpose<'_>,
    ) -> Result<(Backing, AllocationInfo)> {
        let class = tag.class;
        let ty_info = g.memory.memory_types[ty as usize];
        let heap_index = ty_info.heap_index;
        let local = g.memory.memory_heaps[heap_index as usize]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        {
            let alloc = g.allocator.lock().unwrap();
            if !alloc.stats.allows(local, bytes) {
                return Err(memory::BudgetExceeded {
                    live: alloc.stats.device_local.total(),
                    request: bytes,
                    limit: alloc.stats.budget_bytes.expect("explicit limit"),
                }
                .into());
            }
        }
        let mut info = vk::MemoryAllocateInfo::builder()
            .allocation_size(bytes)
            .memory_type_index(ty);
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::builder().priority(class_priority(class));
        if g.memory_priority {
            info = info.push_next(&mut prio);
        }
        let memory = driver_profile::measure(
            |t| &mut t.allocate_memory_ms,
            || unsafe { g.dev.allocate_memory(&info, None) },
        )?;
        let mut alloc = g.allocator.lock().unwrap();
        let id = alloc.tracker.identify(tag, heap_index, local);
        alloc.stats.allocate(class, local, bytes);
        alloc.tracker.row(id).driver_allocated(bytes);
        alloc.tracker.row(id).bind(bytes, bytes);
        Ok((
            Backing {
                memory,
                purpose: id,
                capacity: bytes,
                used: bytes,
                mapping: None,
            },
            AllocationInfo {
                allocated_bytes: bytes,
                memory_type: ty,
                heap_index,
                device_local: local,
                ..Default::default()
            },
        ))
    }

    pub fn use_bytes(&mut self, backing: &mut Backing, used: u64) {
        debug_assert!(used <= backing.capacity);
        let row = self.tracker.row(backing.purpose);
        row.used_bytes = row.used_bytes - backing.used + used;
        backing.used = used;
    }

    pub fn snapshot(&mut self) -> ManagedMemory {
        self.stats.submission += 1;
        let mut report = self.stats.clone();
        report.purposes = self.tracker.snapshot(report.submission);
        report
    }

    fn plan_bind(
        &mut self,
        g: &Gpu,
        target: Target,
        ty: u32,
        req: vk::MemoryRequirements,
        dedicated: bool,
        tag: Purpose<'_>,
    ) -> BindStep {
        let class = tag.class;
        let is_image = matches!(target, Target::Image(_));
        let poolable = !dedicated
            && matches!(
                class,
                Class::Transient
                    | Class::History
                    | Class::Asset
                    | Class::Acceleration
                    | Class::BuildScratch
            )
            && req.size <= self.block_bytes / 2;
        let ty_info = g.memory.memory_types[ty as usize];
        let heap_index = ty_info.heap_index;
        let local = g.memory.memory_heaps[heap_index as usize]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let id = self.tracker.identify(tag, heap_index, local);
        let mut binding = AllocationInfo {
            allocated_bytes: req.size,
            memory_type: ty,
            heap_index,
            device_local: local,
            ..Default::default()
        };
        if poolable {
            if let Some(bucket) = self.blocks.get_mut(&(ty, is_image)) {
                for block in bucket.iter_mut() {
                    if let Some(offset) = block.free.take(req.size, req.alignment) {
                        block.empty_since = None;
                        binding.pooled = true;
                        binding.offset = offset;
                        self.stats.range(class, local, req.size, true);
                        return BindStep::Pooled(
                            Backing {
                                purpose: id,
                                ..block.backing
                            },
                            binding,
                        );
                    }
                }
            }
            // Progressive VMA-style block sizing: 1/8 -> 1/4 -> 1/2 -> 1x persistent_heap_mib.
            let existing = self.blocks.get(&(ty, is_image)).map_or(0, Vec::len);
            let step = match existing {
                0 => (self.block_bytes / 8).max(2 << 20),
                1 => (self.block_bytes / 4).max(2 << 20),
                2 => (self.block_bytes / 2).max(2 << 20),
                _ => self.block_bytes,
            };
            let bytes = if req.size <= 128 << 10 {
                step.min(self.block_bytes).min(2 << 20)
            } else {
                step.max(req.size.next_multiple_of(64 << 10))
                    .min(self.block_bytes)
            };
            if self.stats.allows(local, bytes) {
                return BindStep::NeedBlock {
                    ty,
                    bytes,
                    local,
                    opener: id,
                    binding,
                    is_image,
                };
            }
        }
        self.plan_dedicated(g, ty, req.size, tag)
    }

    fn plan_dedicated(&mut self, g: &Gpu, ty: u32, size: u64, tag: Purpose<'_>) -> BindStep {
        let class = tag.class;
        if class == Class::StreamPage && size > self.stats.stream_available() {
            let limit = self.stats.stream_budget_bytes.expect("limited stream pool");
            return BindStep::StreamBudgetExceeded {
                live: limit - self.stats.stream_available(),
                request: size,
                limit,
            };
        }
        let ty_info = g.memory.memory_types[ty as usize];
        let heap_index = ty_info.heap_index;
        let local = g.memory.memory_heaps[heap_index as usize]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        if !self.stats.allows(local, size) {
            return BindStep::OverBudget;
        }
        let id = self.tracker.identify(tag, heap_index, local);
        let binding = AllocationInfo {
            allocated_bytes: size,
            memory_type: ty,
            heap_index,
            device_local: local,
            ..Default::default()
        };
        BindStep::NeedDedicated {
            ty,
            local,
            id,
            binding,
        }
    }

    pub(super) fn finish_dedicated_release(&mut self, backing: Backing, info: &AllocationInfo) {
        let row = self.tracker.row(backing.purpose);
        let class = row.class;
        row.unbind(info.allocated_bytes, backing.capacity, backing.used);
        row.driver_freed(info.allocated_bytes);
        if class == Class::StreamPage {
            self.stats.stream_pool_bytes -= info.allocated_bytes;
        }
        self.stats
            .free(class, info.device_local, info.allocated_bytes);
    }

    pub fn release_pooled(&mut self, backing: Backing, info: &AllocationInfo, is_image: bool) {
        if backing.memory.is_null() {
            return;
        }
        debug_assert!(info.pooled);
        let row = self.tracker.row(backing.purpose);
        let class = row.class;
        row.unbind(info.allocated_bytes, backing.capacity, backing.used);
        let bucket = self
            .blocks
            .get_mut(&(info.memory_type, is_image))
            .expect("live pool bucket");
        let block = bucket
            .iter_mut()
            .find(|b| b.backing.memory == backing.memory)
            .expect("live buffer block");
        block
            .free
            .release(info.offset..info.offset + info.allocated_bytes);
        self.stats
            .range(class, info.device_local, info.allocated_bytes, false);
        if block.free.live.is_empty() {
            block.empty_since = Some(self.stats.submission);
        }
    }

    pub fn take_standby(&mut self, standby: u64) -> Vec<(vk::DeviceMemory, bool)> {
        let mut freed = Vec::new();
        for bucket in self.blocks.values_mut() {
            for i in (0..bucket.len()).rev() {
                if bucket[i]
                    .empty_since
                    .is_none_or(|frame| self.stats.submission.saturating_sub(frame) < standby)
                {
                    continue;
                }
                let block = bucket.swap_remove(i);
                freed.push((block.backing.memory, block.backing.mapping.is_some()));
                self.stats.free(Class::PoolFree, block.local, block.bytes);
                self.tracker
                    .row(block.backing.purpose)
                    .driver_freed(block.bytes);
                self.stats.pool_blocks -= 1;
            }
        }
        freed
    }

    pub fn free_standby(device: &vulkanalia::Device, items: Vec<(vk::DeviceMemory, bool)>) {
        for (memory, mapped) in items {
            unsafe {
                if mapped {
                    device.unmap_memory(memory);
                }
                driver_profile::measure(
                    |t| &mut t.free_memory_ms,
                    || device.free_memory(memory, None),
                );
            }
        }
    }

    pub fn trim_standby(&mut self, device: &vulkanalia::Device, standby: u64) {
        let items = self.take_standby(standby);
        Self::free_standby(device, items);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_ranges_reuse_and_coalesce_across_both_neighbors() {
        let mut ranges = FreeRanges::new(128);
        assert_eq!(ranges.take(13, 1), Some(0));
        assert_eq!(ranges.take(32, 32), Some(32));
        assert_eq!(ranges.take(16, 8), Some(16));
        assert_eq!(ranges.take(65, 1), None);
        ranges.release(32..64);
        ranges.release(0..13);
        ranges.release(16..32);
        assert_eq!(ranges.take(128, 64), Some(0));
        assert!(ranges.take(1, 1).is_none());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn buffers_share_aligned_blocks_and_return_ranges_after_drop() -> Result<()> {
        let gpu = Gpu::open(false, crate::config::rhi()?)?;
        let make = |name, bytes| {
            Buffer::new(
                &gpu,
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                true,
                Class::Transient.named(name),
            )
        };
        let mut first = make("block opener", 300)?;
        let mut middle = make("middle", 512)?;
        let mut last = make("last", 700)?;
        let offset = middle.allocation.offset;
        assert!(first.allocation.pooled && offset > 0 && last.allocation.offset > offset);
        assert_eq!(gpu.allocator.lock().unwrap().stats.pool_blocks, 1);
        first.mapped(|bytes| {
            bytes.fill(7);
            Ok(())
        })?;
        middle.mapped(|bytes| {
            bytes.fill(8);
            Ok(())
        })?;
        last.mapped(|bytes| {
            bytes.fill(9);
            Ok(())
        })?;
        drop(middle);
        {
            let mut allocator = gpu.allocator.lock().unwrap();
            let committed = allocator.stats.device_local.total();
            allocator.stats.set_budget(Some(committed))?;
        }
        let mut replacement = make("replacement", 512)?;
        assert_eq!(replacement.allocation.offset, offset);
        replacement.mapped(|bytes| {
            bytes.fill(10);
            Ok(())
        })?;
        first.mapped(|bytes| {
            assert!(bytes.iter().all(|&b| b == 7));
            Ok(())
        })?;
        last.mapped(|bytes| {
            assert!(bytes.iter().all(|&b| b == 9));
            Ok(())
        })?;
        let stats = gpu.allocator.lock().unwrap().stats.clone();
        assert_eq!(
            (stats.activity.allocations, stats.suballocations.allocations),
            (1, 4)
        );
        drop((first, last, replacement));
        let mut allocator = gpu.allocator.lock().unwrap();
        assert_eq!(allocator.stats.pool_blocks, 1);
        allocator.trim_standby(&gpu.dev, 120);
        assert_eq!(allocator.stats.activity.frees, 0);
        allocator.stats.submission += 120;
        allocator.trim_standby(&gpu.dev, 120);
        assert_eq!(allocator.stats.pool_blocks, 0);
        assert_eq!(allocator.stats.activity.frees, 1);
        assert_eq!(
            allocator.stats.device_local.total() + allocator.stats.nonlocal.total(),
            0
        );
        let snapshot = allocator.snapshot();
        let opener = snapshot
            .purposes
            .iter()
            .find(|p| p.name.as_ref() == "block opener")
            .unwrap();
        assert_eq!((opener.driver.allocations, opener.driver.frees), (1, 1));
        assert!(snapshot.purposes.iter().all(|p| p.bindings.allocations == 1
            && p.bindings.frees == 1
            && p.capacity_bytes == 0));
        allocator.stats.set_budget(Some(1 << 20))?;
        drop(allocator);
        let dedicated = Buffer::device(
            &gpu,
            64 << 10,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Class::Transient.named("budget fallback"),
        )?;
        assert!(dedicated.allocation.device_local && !dedicated.allocation.pooled);
        assert_eq!(dedicated.allocation.offset, 0);
        Ok(())
    }
}
