//! Per-device accounting and eviction requests. Frame plans retain immutable bindings.
use super::*;

impl Backend {
    /// Only reuse a retired slot whose image was written once and ended in shader-read layout.
    pub(super) fn prepare_atlases(
        plan: &mut FrameSubmission,
        images: &mut [Physical],
    ) -> (u64, u64, Vec<(Resource, AtlasMapping)>) {
        let mut installed = Vec::new();
        let mut uploads = 0;
        let mut allocated = 0;
        for step in &plan.commands.steps {
            let Op::UploadAtlas { image, .. } = plan.commands.graph.passes[step.index].op else {
                continue;
            };
            let Physical::Image(img, ..) = &images[image.0] else {
                continue;
            };
            allocated += img.allocation.allocated_bytes;
            let mut seen = false;
            let mut sampled = false;
            let valid = plan.commands.steps.iter().all(|s| {
                for &(r, access) in &plan.commands.pass_uses[s.index] {
                    if r != image {
                        continue;
                    }
                    if !seen && s.index == step.index {
                        seen = true;
                    } else if seen && access.is_sampled_image() {
                        sampled = true;
                    } else {
                        return false;
                    }
                }
                true
            });
            let Op::UploadAtlas {
                ref mut spans,
                ref mut preserve,
                ..
            } = plan.commands.graph.passes[step.index].op
            else {
                unreachable!()
            };
            *preserve = img.atlas_version.is_some();
            if valid
                && sampled
                && let Some((mapping, slots)) = plan.residency.atlas(image, spans)
            {
                if let Some(last) = &img.atlas_version
                    && last.owner.ptr_eq(&mapping.owner)
                    && last.generation == mapping.generation
                {
                    *spans = spans
                        .iter()
                        .zip(slots)
                        .filter_map(|(&span, &slot)| {
                            (last.tiles.get(slot) != mapping.tiles.get(slot)).then_some(span)
                        })
                        .collect();
                }
                installed.push((image, mapping.clone()));
            }
            uploads += spans
                .iter()
                .map(|s| u64::from(s.extent[0]) * u64::from(s.extent[1]) * 4)
                .sum::<u64>();
        }
        for item in images {
            if let Physical::Image(i, ..) = item {
                i.atlas_version = None;
            }
        }
        (uploads, allocated, installed)
    }

    pub(super) fn release_expired_atlases(&mut self) {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if self.pending.iter().any(|p| p.slot == index) {
                continue;
            }
            for i in 0..slot.resources.len() {
                if matches!(&slot.resources[i], Physical::Image(img, _) if img.atlas_version.as_ref().is_some_and(|m| m.owner.strong_count() == 0))
                {
                    slot.resources[i] = Physical::Vacant;
                    slot.invalidate_descriptor(i);
                }
            }
        }
    }
    /// Soft cap for mandatory roots and hard admission limit for new fine-page allocations.
    pub fn set_stream_budget(&mut self, bytes: u64) {
        self.gpu.allocator.lock().unwrap().stats.stream_budget_bytes = Some(bytes);
    }

    pub(super) fn trim_idle_allocations(&mut self, standby: u64) {
        self.stream_pool.trim(self.submitted_frames, standby);
        self.transient_heaps.trim(self.submitted_frames, standby);
        let freed = self.gpu.allocator.lock().unwrap().take_standby(standby);
        allocator::Allocator::free_standby(&self.gpu.dev, freed);
    }

    pub(super) fn update_stream_pressure(&mut self, plan: &FrameSubmission) {
        let graph = &plan.graph;
        let page_size = crate::streaming::PAGE_BYTES as u64;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        if self.gpu.memory_budget {
            unsafe {
                self.gpu.instance().get_physical_device_memory_properties2(
                    self.gpu.physical,
                    &mut vk::PhysicalDeviceMemoryProperties2::builder().push_next(&mut budget),
                );
            }
        }
        let pressure = {
            let mut a = self.gpu.allocator.lock().unwrap();
            let stats = &mut a.stats;
            let threshold = if stats.driver_pressure { 70 } else { 85 };
            let mut pressure = false;
            let mut capacity = 0u64;
            let mut usage = 0u64;
            for (i, heap) in self.gpu.memory.memory_heaps
                [..self.gpu.memory.memory_heap_count as usize]
                .iter()
                .enumerate()
            {
                if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    continue;
                }
                if self.gpu.memory_budget {
                    capacity = capacity.saturating_add(budget.heap_budget[i]);
                    usage = usage.saturating_add(budget.heap_usage[i]);
                    pressure |= budget.heap_usage[i] >= budget.heap_budget[i] / 100 * threshold;
                } else {
                    capacity = capacity.saturating_add(heap.size);
                }
            }
            if !self.gpu.memory_budget {
                usage = stats.device_local.total();
                pressure = capacity != 0 && usage >= capacity / 100 * threshold;
            }
            stats.driver_heap_budget_bytes = capacity;
            stats.driver_heap_usage_bytes = usage;
            stats.driver_pressure = pressure;
            a.stats
                .stream_budget_bytes
                .is_some_and(|cap| a.stats.stream_available() < cap / 4)
                || a.stats.driver_pressure
        };
        self.trim_idle_allocations(if pressure {
            0
        } else {
            self.standby_submissions
        });
        let mut alloc = self.gpu.allocator.lock().unwrap();
        let stats = &mut alloc.stats;
        stats.stream_live_page_bytes = self.stream_pages.len() as u64 * page_size;
        stats.stream_page_counters = self.stream_pool.counters();
        let cap = stats.stream_budget_bytes.unwrap_or(u64::MAX);
        #[cfg(lab_directstorage)]
        if let Some(adapter) = self.gpu.stream_adapter {
            stats.stream_native_reserve_bytes = cap / 4;
            stats.stream_native_staging_bytes =
                crate::streaming::directstorage::staging_budget(adapter, cap / 4);
        }
        if self.stream_pages.is_empty()
            && self.stream_roots.is_empty()
            && plan.residency.upload_sources.is_empty()
            && plan.residency.roots.is_empty()
            && stats.stream_staging_bytes == 0
            && stats.stream_root_bytes == 0
            && stats.stream_retiring_bytes == 0
        {
            stats.stream_staging_bytes = stats.stream_native_staging_bytes;
            return;
        }
        let mut roots = std::collections::HashSet::<u64>::new();
        stats.stream_root_bytes = 0;
        for key in &self.stream_roots {
            if let Some(r) = self.resident.get(key) {
                let id = match *key {
                    prepare::ResidentKey::Root(id, _) => id,
                    prepare::ResidentKey::SharedPtr(ptr, _) => ptr as u64,
                };
                roots.insert(id);
                stats.stream_root_bytes += r.buffer.allocation.allocated_bytes;
            }
        }
        // Include newly introduced roots in admission decisions for this same plan.
        for r in &plan.residency.roots {
            if let Storage::Buffer {
                initial: Some(data),
                bytes,
            } = &graph.resources[r.0].1
            {
                let id = plan
                    .residency
                    .root_bindings
                    .get(r)
                    .map_or(data.as_ptr() as u64, |(id, _)| *id);
                if roots.insert(id) {
                    stats.stream_root_bytes += *bytes as u64;
                }
            }
        }
        let mut host = std::collections::HashSet::new();
        stats.stream_staging_bytes = stats.stream_native_staging_bytes;
        for g in self
            .pending
            .iter()
            .map(|p| &p.plan.residency)
            .chain(std::iter::once(&plan.residency))
        {
            for (source, _) in g.upload_sources.values() {
                match source {
                    crate::streaming::Upload::Host(data) => {
                        if host.insert(data.as_ptr() as usize) {
                            stats.stream_staging_bytes += data.len() as u64;
                        }
                    }
                    #[cfg(lab_directstorage)]
                    crate::streaming::Upload::Direct(_) => {}
                }
            }
        }
        let usage = stats
            .stream_live_page_bytes
            .saturating_add(stats.texture_pool_bytes())
            .saturating_add(stats.stream_root_bytes)
            .saturating_add(
                stats
                    .stream_staging_bytes
                    .saturating_sub(stats.stream_native_staging_bytes),
            )
            .saturating_add(
                stats
                    .stream_native_reserve_bytes
                    .max(stats.stream_native_staging_bytes),
            )
            .saturating_add(page_size.saturating_mul(plan.residency.upload_sources.len() as u64));
        let stream_pressure = usage >= cap - cap / 10;
        let device_pressure = stats.driver_pressure
            || stats.budget_bytes.is_some_and(|limit| {
                stats
                    .device_local
                    .total()
                    .saturating_add(stats.stream_native_staging_bytes)
                    >= limit - limit / 10
            });
        let mut blocks = std::collections::BTreeMap::<_, (usize, Vec<_>)>::new();
        stats.stream_retiring_bytes = 0;
        for (lease, buffer) in self.stream_pages.values() {
            let Some(lease) = lease.upgrade() else {
                stats.stream_retiring_bytes += buffer.size;
                continue;
            };
            if lease.is_detached() {
                stats.stream_retiring_bytes += buffer.size;
                continue;
            }
            if stream_pressure || device_pressure {
                let (hot, cold) = blocks
                    .entry(buffer.buffer.memory_block().as_raw())
                    .or_default();
                if lease.eviction_candidate() {
                    cold.push(lease);
                } else {
                    *hot += 1;
                }
            }
        }
        // Reclaim nearly empty blocks first; each owner consumes the flag at its next bind.
        let mut blocks: Vec<_> = blocks.into_values().collect();
        blocks.sort_by_key(|(hot, cold)| (*hot, cold.len()));
        let target = if device_pressure {
            page_size.saturating_mul(8)
        } else {
            usage.saturating_sub(cap - cap / 4)
        };
        let mut requested = stats.stream_retiring_bytes;
        for (_, cold) in blocks {
            for lease in cold {
                if requested >= target {
                    return;
                }
                lease.request_eviction();
                stats.stream_eviction_requests += 1;
                requested += page_size;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::{Budget, PAGE_BYTES, Package, Streamer};
    #[test]
    #[ignore = "requires Vulkan 1.4 descriptor heaps"]
    fn changed_tile_keeps_its_sampled_neighbor_in_the_retired_image() -> Result<()> {
        let mut gpu = Backend::open()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        // Warm both inflight slots, change one tile, then invalidate the entire source generation.
        let owner = Arc::new(());
        for (generation, right, expected_bytes) in [
            (1, 20u8, 128),
            (1, 20, 0),
            (1, 90, 64),
            (1, 90, 0),
            (2, 80, 128),
        ] {
            for _ in 0..2 {
                let mut g = Graph::new([8, 4]);
                let mut residency = FrameResidency::default();
                g.display_extent = Some([3, 1]);
                let colors = [70, right];
                let mut spans = Vec::new();
                for (slot, red) in colors.into_iter().enumerate() {
                    let source = g.input("test tile", vec![red; 64]);
                    spans.push((
                        slot,
                        TileCopy {
                            source,
                            byte_offset: 0,
                            origin: [4 * slot as u32, 0],
                            extent: [4, 4],
                        },
                    ));
                }
                let image = g.resource(
                    "physical tiles",
                    Storage::Image(ImageDesc::new([8, 4], ImageFormat::Rgba8)),
                );
                residency.upload_atlas(
                    &mut g,
                    "upload tiles",
                    image,
                    spans,
                    AtlasMapping {
                        owner: Arc::downgrade(&owner),
                        generation,
                        tiles: vec![Some(70), Some(right.into())],
                    },
                )?;
                let depths = g.input("sampled red", vec![0; 12]);
                g.pass(
                    "sample each tile",
                    Op::Compute {
                        program: Dispatch {
                            shader: Shader::Compute(include_bytes!(concat!(
                                env!("OUT_DIR"),
                                "/atlas_sample_probe.comp.spv"
                            ))),
                            bindings: vec![
                                (image, Access::ComputeSample),
                                (depths, Access::ComputeWrite),
                            ],
                            push: vec![],
                        },
                        groups: [1, 1, 1],
                    },
                );
                assert!(
                    gpu.enqueue(
                        FrameSubmission::from_graph(g, residency, depths)?,
                        &workers,
                        None
                    )?
                    .is_none()
                );
            }
            for _ in 0..2 {
                let frame = gpu.retire_next().unwrap()?;
                assert_eq!(frame.profile.tile_atlas_copy_bytes, expected_bytes);
                for (bytes, color) in frame
                    .pixels
                    .chunks_exact(4)
                    .zip([70, right, 70u8.min(right)])
                {
                    assert!(
                        (f32::from_le_bytes(bytes.try_into().unwrap()) - f32::from(color) / 255.)
                            .abs()
                            < 1e-6
                    );
                }
            }
        }
        assert!(
            gpu.gpu
                .allocator
                .lock()
                .unwrap()
                .stats
                .device_local
                .stream_texture
                > 0
        );
        drop(owner);
        gpu.release_expired_atlases();
        assert_eq!(
            gpu.gpu
                .allocator
                .lock()
                .unwrap()
                .stats
                .device_local
                .stream_texture,
            0
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires Vulkan 1.4 descriptor heaps"]
    fn streamed_atlas_texel_survives_online_slab_compaction() -> Result<()> {
        let mut backend = Backend::open()?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let mut reserved = (0..512)
            .map(|_| backend.stream_pool.allocate(&backend.gpu, usage, 0))
            .collect::<Result<Vec<_>>>()?;
        let first_slab = reserved[0].buffer.raw;
        let mut prior = None;
        let dir = tempfile::tempdir()?;
        let mut manager = Streamer::new(
            Package::cook(
                &dir.path().join("tex.pages"),
                vec![vec![vec![0; 4], vec![91; PAGE_BYTES]]],
            )?,
            Budget {
                requests: 1,
                in_flight: 1,
                upload_pages: 1,
                pool_pages: 1,
            },
        )?;
        manager.set_minimum(0, 1)?;
        let tasks = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let mut graph = Graph::new([1, 1]);
            let mut residency = FrameResidency::default();
            let (generation, table, parts) =
                residency.bind_stream_for_test(&mut graph, &mut manager, None);
            let part = parts[0].unwrap();
            let src = graph.address_entries(table).unwrap()[part.first_page as usize].resource;
            let atlas = graph.resource(
                "One pixel",
                Storage::Image(ImageDesc::new([1, 1], ImageFormat::Rgba8)),
            );
            residency.upload_atlas(
                &mut graph,
                "Copy last texel",
                atlas,
                vec![(
                    0,
                    TileCopy {
                        source: src,
                        byte_offset: if part.level == 0 {
                            0
                        } else {
                            PAGE_BYTES as u64 - 4
                        },
                        origin: [0, 0],
                        extent: [1, 1],
                    },
                )],
                AtlasMapping {
                    owner: std::sync::Weak::new(),
                    generation,
                    tiles: vec![Some(part.level as u32)],
                },
            )?;
            let dst = graph.input("Observed texel", vec![0; 4]);
            graph.pass(
                "Read texel",
                Op::ReadPixels {
                    image: atlas,
                    buffer: dst,
                },
            );
            let f = backend.execute(FrameSubmission::from_graph(graph, residency, dst)?, &tasks)?;
            assert_eq!(f.pixels, vec![if part.level == 0 { 0 } else { 91 }; 4]);
            if part.level == 1 {
                let range = &backend.stream_pages.values().next().unwrap().1;
                if let Some(old) = &prior {
                    if range.buffer.raw == first_slab {
                        assert!(!Arc::ptr_eq(old, range));
                        assert_eq!(f.memory.managed.stream_page_moves, 1);
                        break;
                    }
                } else {
                    assert_ne!(range.buffer.raw, first_slab);
                    prior = Some(range.clone());
                    // One unrelated live page keeps the destination slab committed.
                    reserved.truncate(1);
                }
            }
            ensure!(Instant::now() < deadline, "single page was not published");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 descriptor heaps"]
    fn publishes_batched_copies_before_retiring_the_render_frame() -> Result<()> {
        let mut gpu = Backend::open()?;
        let adapter = gpu.stream_adapter();
        let directory = tempfile::tempdir()?;
        let file = directory.path().join("tiles.pages");
        let fine = vec![91; PAGE_BYTES * 3];
        let package = Package::cook(&file, vec![vec![vec![0; 4], fine]])?;
        let mut manager = Streamer::new(
            package,
            Budget {
                requests: 4,
                upload_pages: 4,
                in_flight: 4,
                pool_pages: 4,
            },
        )?;
        manager.set_minimum(0, 1)?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let deadline = Instant::now() + std::time::Duration::from_secs(15);
        let (plan, leases) = loop {
            let mut g = Graph::new([1, 1]);
            let mut residency = FrameResidency::default();
            residency.bind_stream_for_test(&mut g, &mut manager, adapter);
            if residency.upload_sources.len() == 3 {
                let leases: Vec<_> = residency
                    .upload_sources
                    .values()
                    .map(|(_, t)| t.lease.clone())
                    .collect();
                let output = g.input("readback", vec![0; 4]);
                break (FrameSubmission::from_graph(g, residency, output)?, leases);
            }
            ensure!(Instant::now() < deadline, "timed out reading batch");
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert!(gpu.enqueue(plan, &workers, None)?.is_none());
        while leases.iter().any(|l| !l.is_complete()) {
            gpu.timelines.publish_stream_copies(&gpu.pending)?;
            ensure!(
                Instant::now() < deadline,
                "timed out waiting for copy point"
            );
            std::thread::yield_now();
        }
        assert_eq!(
            gpu.pending.len(),
            1,
            "early publication must not consume a render slot"
        );
        let frame = gpu.retire_next().unwrap()?;
        if std::env::var_os("RENDER_LAB_REQUIRE_DIRECTSTORAGE").is_some() {
            assert_eq!(frame.counters["stream DirectStorage uploads"], 3);
            assert_eq!(frame.counters["stream DirectStorage source batches"], 1);
        }
        drop(leases);
        drop(manager);
        let _ = gpu.retire_ready();
        assert!(!gpu.has_stream_allocations());
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 descriptor heaps"]
    fn device_pressure_reclaims_a_cold_owner_without_releasing_a_queued_reference() -> Result<()> {
        let mut gpu = Backend::open()?;
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("one.pages");
        Package::cook(&file, vec![vec![vec![0; 4], vec![17; PAGE_BYTES]]])?;
        let mut owners: Vec<_> = (0..2)
            .map(|_| Streamer::new(Package::open(&file)?, Budget::default()))
            .collect::<Result<_>>()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let bind = |s: &mut Streamer| -> Result<(usize, FrameSubmission)> {
            let mut g = Graph::new([1, 1]);
            let mut residency = FrameResidency::default();
            let (_, _, parts) = residency.bind_stream_for_test(&mut g, s, None);
            let level = parts[0].unwrap().level;
            let output = g.input("readback", vec![0; 4]);
            Ok((level, FrameSubmission::from_graph(g, residency, output)?))
        };
        let deadline = Instant::now() + std::time::Duration::from_secs(15);
        for owner in &mut owners {
            owner.set_cache_frames(120);
            owner.set_minimum(0, 1)?;
            loop {
                let (level, p) = bind(owner)?;
                gpu.execute(p, &workers)?;
                if level == 1 {
                    break;
                }
                ensure!(Instant::now() < deadline, "owner never refined");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let (level, held) = bind(&mut owners[0])?;
        assert_eq!(level, 1);
        owners[0].set_minimum(0, 0)?;
        gpu.set_stream_budget(PAGE_BYTES as u64);
        let (level, p) = bind(&mut owners[0])?;
        assert_eq!(level, 0);
        gpu.execute(p, &workers)?;
        let (_, p) = bind(&mut owners[0])?;
        let pressured = gpu.execute(p, &workers)?;
        assert_eq!(
            pressured.memory.managed.stream_retiring_bytes,
            PAGE_BYTES as u64
        );
        assert_eq!(
            pressured.memory.managed.stream_live_page_bytes,
            (2 * PAGE_BYTES) as u64
        );
        drop(held);
        let (level, p) = bind(&mut owners[1])?;
        assert_eq!(level, 1, "pressure must preserve the hot owner");
        let f = gpu.execute(p, &workers)?;
        assert_eq!(f.memory.managed.stream_live_page_bytes, PAGE_BYTES as u64);
        assert_eq!(f.memory.managed.stream_retiring_bytes, 0);
        assert!(f.memory.managed.stream_eviction_requests >= 1);
        Ok(())
    }

    #[test]
    fn global_stream_allowance_accounts_for_slab_reserve_and_retirement() {
        let mut memory = ManagedMemory {
            stream_budget_bytes: Some(4 << 20),
            stream_root_bytes: 64 << 10,
            stream_pool_bytes: (2 << 20) + (64 << 10),
            stream_native_reserve_bytes: 1 << 20,
            stream_staging_bytes: 320 << 10,
            stream_native_staging_bytes: 256 << 10,
            ..Default::default()
        };
        let remaining = memory.stream_available();
        assert_eq!(remaining, (1 << 20) - 3 * (64 << 10));
        // A logically evicted page is still inside the already charged Vulkan block.
        memory.stream_retiring_bytes = 64 << 10;
        assert_eq!(memory.stream_available(), remaining);
        memory.stream_budget_bytes = Some(1 << 20);
        assert_eq!(memory.stream_available(), 0);
    }
}
