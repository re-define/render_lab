//! Device-memory blocks partitioned by memory type and Vulkan resource domain.
use super::*;
use std::{ops::Range, ptr::NonNull};

#[derive(Clone, Copy)]
pub(super) enum Target {
    Buffer(vk::Buffer, u64),
    Image(vk::Image),
}

impl Target {
    fn requirements(self, g: &Gpu) -> (vk::MemoryRequirements, bool) {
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
        // A driver preference does not prohibit suballocation. A hard requirement
        // still binds the resource to its own VkDeviceMemory allocation.
        let requires_dedicated = dedicated.requires_dedicated_allocation != 0;
        (req, requires_dedicated)
    }

    fn allocate_memory(
        self,
        g: &Gpu,
        ty: u32,
        bytes: u64,
        dedicated: bool,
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
        driver_profile::measure(
            |t| &mut t.allocate_memory_ms,
            || unsafe { g.dev.allocate_memory(&info, None) },
        )
    }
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
    image: bool,
    local: bool,
    empty_since: Option<u64>,
    backing: Backing,
    ty: u32,
    bytes: u64,
    free: FreeRanges,
}

pub(super) struct Allocator {
    block_bytes: u64,
    pub stats: ManagedMemory,
    blocks: Vec<Block>,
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

impl Allocator {
    pub fn new(config: crate::config::Rhi) -> Self {
        Self {
            block_bytes: u64::from(config.persistent_heap_mib) << 20,
            stats: ManagedMemory::default(),
            blocks: Vec::new(),
            tracker: Default::default(),
        }
    }

    pub fn allocate(
        &mut self,
        g: &Gpu,
        target: Target,
        flags: vk::MemoryPropertyFlags,
        prefer_local: bool,
        tag: Purpose<'_>,
    ) -> Result<(Backing, AllocationInfo)> {
        let (mut backing, info) = self.bind(g, target, flags, prefer_local, tag)?;
        let capacity = match target {
            Target::Buffer(_, bytes) => bytes,
            Target::Image(_) => info.allocated_bytes,
        };
        self.tracker
            .row(backing.purpose)
            .bind(info.allocated_bytes, capacity);
        backing.capacity = capacity;
        backing.used = capacity;
        Ok((backing, info))
    }

    pub fn allocate_arena(
        &mut self,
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
        if !self.stats.allows(local, bytes) {
            return Err(memory::BudgetExceeded {
                live: self.stats.device_local.total(),
                request: bytes,
                limit: self.stats.budget_bytes.expect("explicit limit"),
            }
            .into());
        }
        let info = vk::MemoryAllocateInfo::builder()
            .allocation_size(bytes)
            .memory_type_index(ty);
        let memory = unsafe { g.dev.allocate_memory(&info, None)? };
        let id = self.tracker.identify(tag, heap_index, local);
        self.stats.allocate(class, local, bytes);
        self.tracker.row(id).driver_allocated(bytes);
        self.tracker.row(id).bind(bytes, bytes);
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

    fn bind(
        &mut self,
        g: &Gpu,
        target: Target,
        flags: vk::MemoryPropertyFlags,
        prefer_local: bool,
        tag: Purpose<'_>,
    ) -> Result<(Backing, AllocationInfo)> {
        let class = tag.class;
        let (req, dedicated) = target.requirements(g);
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
        let mut oom = None;
        let mut over_budget = false;
        for ty in compatible
            .clone()
            .filter(|&ty| prefer_local && local_type(ty))
            .chain(compatible.filter(|&ty| !prefer_local || !local_type(ty)))
        {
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
            if poolable
                && let Some((backing, offset)) =
                    self.try_range(g, target, req.alignment, &binding, id)?
            {
                binding.pooled = true;
                binding.offset = offset;
                self.stats.range(class, local, req.size, true);
                return Ok((
                    Backing {
                        purpose: id,
                        ..backing
                    },
                    binding,
                ));
            }
            if class == Class::StreamPage && req.size > self.stats.stream_available() {
                let limit = self.stats.stream_budget_bytes.expect("limited stream pool");
                return Err(memory::BudgetExceeded {
                    live: limit - self.stats.stream_available(),
                    request: req.size,
                    limit,
                }
                .into());
            }
            // A block can exceed available budget or contiguous memory while the exact range fits.
            if !self.stats.allows(local, req.size) {
                over_budget = true;
                continue;
            }
            match target.allocate_memory(g, ty, req.size, true) {
                Ok(memory) => {
                    self.stats.allocate(class, local, req.size);
                    if class == Class::StreamPage {
                        self.stats.stream_pool_bytes += req.size;
                    }
                    self.tracker.row(id).driver_allocated(req.size);
                    return Ok((
                        Backing {
                            memory,
                            purpose: id,
                            ..Default::default()
                        },
                        binding,
                    ));
                }
                Err(e @ vk::ErrorCode::OUT_OF_DEVICE_MEMORY) => oom = Some(e),
                Err(e) => return Err(e.into()),
            }
        }
        if let Some(e) = oom {
            return Err(e.into());
        }
        if over_budget {
            return Err(memory::BudgetExceeded {
                live: self.stats.device_local.total(),
                request: req.size,
                limit: self.stats.budget_bytes.expect("explicit limit"),
            }
            .into());
        }
        Err(NoCompatibleMemoryType.into())
    }

    fn try_range(
        &mut self,
        g: &Gpu,
        target: Target,
        alignment: u64,
        info: &AllocationInfo,
        opener: usize,
    ) -> Result<Option<(Backing, u64)>> {
        let size = info.allocated_bytes;
        let ty = info.memory_type;
        for block in self
            .blocks
            .iter_mut()
            .filter(|block| block.ty == ty && block.image == matches!(target, Target::Image(_)))
        {
            if let Some(offset) = block.free.take(size, alignment) {
                block.empty_since = None;
                return Ok(Some((block.backing, offset)));
            }
        }
        // Small resources need little standby space, especially on host-visible heaps.
        let bytes = if size <= 128 << 10 {
            self.block_bytes.min(2 << 20)
        } else {
            self.block_bytes
        };
        if !self.stats.allows(info.device_local, bytes) {
            return Ok(None);
        }
        match self.open_block(g, target, ty, bytes, info.device_local, opener) {
            Ok(block) => {
                let offset = block
                    .free
                    .take(size, alignment)
                    .expect("new block fits first range");
                Ok(Some((block.backing, offset)))
            }
            Err(vk::ErrorCode::OUT_OF_DEVICE_MEMORY | vk::ErrorCode::MEMORY_MAP_FAILED) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn open_block(
        &mut self,
        g: &Gpu,
        target: Target,
        ty: u32,
        bytes: u64,
        local: bool,
        opener: usize,
    ) -> Result<&mut Block, vk::ErrorCode> {
        let memory = target.allocate_memory(g, ty, bytes, false)?;
        self.stats.allocate(Class::PoolFree, local, bytes);
        self.tracker.row(opener).driver_allocated(bytes);
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mapping = if g.memory.memory_types[ty as usize]
            .property_flags
            .contains(coherent)
        {
            match unsafe {
                g.dev
                    .map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => Some(Mapping(
                    NonNull::new(ptr.cast()).expect("mapped Vulkan pointer"),
                )),
                Err(error) => {
                    unsafe {
                        g.dev.free_memory(memory, None);
                    }
                    self.stats.free(Class::PoolFree, local, bytes);
                    self.tracker.row(opener).driver_freed(bytes);
                    return Err(error);
                }
            }
        } else {
            None
        };
        self.blocks.push(Block {
            image: matches!(target, Target::Image(_)),
            local,
            empty_since: None,
            backing: Backing {
                memory,
                mapping,
                purpose: opener,
                ..Default::default()
            },
            ty,
            bytes,
            free: FreeRanges::new(bytes),
        });
        self.stats.pool_blocks += 1;
        Ok(self.blocks.last_mut().unwrap())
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

    pub fn release(&mut self, g: &Gpu, backing: Backing, info: &AllocationInfo) {
        if backing.memory.is_null() {
            return;
        }
        if !info.pooled {
            unsafe {
                driver_profile::measure(
                    |t| &mut t.free_memory_ms,
                    || g.dev.free_memory(backing.memory, None),
                );
            }
            self.finish_dedicated_release(backing, info);
            return;
        }
        let row = self.tracker.row(backing.purpose);
        let class = row.class;
        row.unbind(info.allocated_bytes, backing.capacity, backing.used);
        let i = self
            .blocks
            .iter()
            .position(|b| b.backing.memory == backing.memory)
            .expect("live buffer block");
        let block = &mut self.blocks[i];
        block
            .free
            .release(info.offset..info.offset + info.allocated_bytes);
        self.stats
            .range(class, info.device_local, info.allocated_bytes, false);
        if block.free.live.is_empty() {
            block.empty_since = Some(self.stats.submission);
        }
    }
    pub fn trim_standby(&mut self, device: &vulkanalia::Device, standby: u64) {
        for i in (0..self.blocks.len()).rev() {
            if self.blocks[i]
                .empty_since
                .is_none_or(|frame| self.stats.submission.saturating_sub(frame) < standby)
            {
                continue;
            }
            let block = self.blocks.swap_remove(i);
            let backing = block.backing;
            unsafe {
                if backing.mapping.is_some() {
                    device.unmap_memory(backing.memory);
                }
                driver_profile::measure(
                    |t| &mut t.free_memory_ms,
                    || device.free_memory(backing.memory, None),
                );
            }
            self.stats.free(Class::PoolFree, block.local, block.bytes);
            self.tracker
                .row(block.backing.purpose)
                .driver_freed(block.bytes);
            self.stats.pool_blocks -= 1;
        }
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
