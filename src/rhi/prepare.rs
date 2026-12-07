//! Materialize physical resources, uploads, acceleration structures, and pipelines for a frame slot.
use super::frame::BufferPreparation;
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct UploadBytes {
    pub(super) resident: u64,
    pub(super) dynamic: u64,
    pub(super) tables: u64,
    pub(super) skin_poses: u64,
    pub(super) atlas: u64,
    pub(super) slot_setup_ms: f64,
    pub(super) materialize_ms: f64,
    pub(super) addresses_ms: f64,
    pub(super) pass_setup_ms: f64,
    pub(super) slow_resources: Vec<(String, f64)>,
    pub(super) buffers: BTreeMap<String, BufferPreparation>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum ResidentKey {
    /// Monotonic root ID + buffer usage bits (decoupled from `Arc::as_ptr()`).
    Root(u64, u32),
    /// Non-streaming shared static buffer address + buffer usage bits.
    SharedPtr(usize, u32),
}

pub(super) enum ResidentOwner {
    Bytes(Weak<[u8]>),
    Pool(Weak<()>),
}

impl ResidentOwner {
    pub(super) fn is_alive(&self) -> bool {
        match self {
            Self::Bytes(w) => w.strong_count() != 0,
            Self::Pool(w) => w.strong_count() != 0,
        }
    }
}

pub(super) struct ResidentBuffer {
    pub(super) owner: ResidentOwner,
    pub(super) buffer: Arc<Buffer>,
}

/// Do not read the clock or look up names on the normal path.
fn profiled<T>(
    sample: &mut Option<&mut BufferPreparation>,
    work: impl FnOnce() -> T,
    record: impl FnOnce(&mut BufferPreparation, &T, f64),
) -> T {
    if let Some(stats) = sample.as_deref_mut() {
        let t = Instant::now();
        let (result, calls) = driver_profile::capture(work);
        record(stats, &result, t.elapsed().as_secs_f64() * 1000.);
        stats.vk_create_buffer_ms += calls.create_buffer_ms;
        stats.vk_allocate_memory_ms += calls.allocate_memory_ms;
        stats.vk_bind_buffer_memory_ms += calls.bind_memory_ms;
        result
    } else {
        work()
    }
}

fn write_buffer_binding(
    sample: &mut Option<&mut BufferPreparation>,
    heap: &mut Heap,
    index: usize,
    buffer: &Buffer,
    bytes: u64,
) {
    let Some(s) = sample.as_deref_mut() else {
        heap.write(index, buffer, bytes);
        return;
    };
    s.bound_capacity_bytes += buffer.size;
    if buffer.allocation.device_local {
        s.local_bound_bytes += buffer.size;
    }
    let rewrite =
        heap.slots[index] != Some(super::heap::HeapBinding::Buffer(buffer.address, bytes));
    let t = Instant::now();
    heap.write(index, buffer, bytes);
    s.descriptor_ms += t.elapsed().as_secs_f64() * 1000.;
    s.descriptor_writes += usize::from(rewrite);
}

fn release_and_bind(
    sample: &mut Option<&mut BufferPreparation>,
    entry: &mut Physical,
    next: Physical,
) {
    let Some(s) = sample.as_deref_mut() else {
        *entry = next;
        return;
    };
    // Another Arc may retain a shared buffer. Count only actual final-owner releases.
    let bytes = match &*entry {
        Physical::Buffer(old) => old.size,
        Physical::SharedBuffer(old) if Arc::strong_count(old) == 1 => old.size,
        _ => 0,
    };
    let t = Instant::now();
    let ((), calls) = driver_profile::capture(|| *entry = next);
    s.vk_destroy_buffer_ms += calls.destroy_buffer_ms;
    s.vk_free_memory_ms += calls.free_memory_ms;
    s.release_ms += t.elapsed().as_secs_f64() * 1000.;
    s.releases += usize::from(bytes > 0);
    s.released_bytes += bytes;
}

fn write_addresses(slot: &mut FrameSlot, graph: &Graph) -> Result<u64> {
    let mut dynamic_bytes = 0;
    for &versions in &graph.index.cluster_caches {
        let Some(cache) = graph.resource_meta[versions.0].cluster_cache.as_ref() else {
            continue;
        };
        let Physical::Clusters(owner) = &mut slot.resources[cache.output.0] else {
            unreachable!()
        };
        let words = owner.cache_parameters(&cache.sources, cache.force_rebuild)?;
        let Physical::Buffer(params) = &mut slot.resources[cache.parameters.0] else {
            unreachable!()
        };
        params.mapped(|data| {
            data[..32].copy_from_slice(bytemuck::bytes_of(&words));
            Ok(())
        })?;
        dynamic_bytes += 32;
    }
    for &table in &graph.index.addresses {
        let Some(refs) = graph.resource_meta[table.0].addresses.as_ref() else {
            continue;
        };
        let addresses = &mut slot.address_scratch;
        addresses.clear();
        addresses.extend(
            refs.iter()
                .map(|e| slot.resources[e.resource.0].address() + e.byte_offset),
        );
        if addresses.is_empty() {
            addresses.push(0);
        }
        let Physical::Buffer(table) = &mut slot.resources[table.0] else {
            unreachable!()
        };
        table.mapped_prefix(addresses.len() * 8, |data| {
            let src = bytemuck::cast_slice(addresses);
            dynamic_bytes += src.len() as u64;
            data[..src.len()].copy_from_slice(src);
            Ok(())
        })?;
    }
    Ok(dynamic_bytes)
}

fn resident_source(plan: &FrameSubmission, r: Resource) -> Option<&Arc<[u8]>> {
    let graph = &plan.graph;
    match &graph.resources[r.0].1 {
        Storage::Buffer { initial, .. }
            if graph.resource_meta[r.0].flags.resident_input && !plan.written[r.0] =>
        {
            initial.as_ref()
        }
        _ => None,
    }
}

#[derive(Clone, Default)]
struct ResourceRequirements<'a> {
    blas_sources: Option<[&'a Arc<[u8]>; 2]>,
    ray_input: bool,
    host_read: bool,
    atlas: bool,
}

/// Translate pass accesses to Vulkan allocation requirements once per resource.
fn resource_requirements<'a>(
    g: &Gpu,
    plan: &'a FrameSubmission,
) -> Result<Vec<ResourceRequirements<'a>>> {
    let graph = &plan.graph;
    ensure!(
        graph
            .extent
            .iter()
            .chain(&graph.output_extent())
            .all(|&d| d <= g.limits.max_image_dimension_2d),
        "viewport exceeds device limits"
    );
    let mut requirements = vec![ResourceRequirements::default(); graph.resources.len()];
    let mut needs_acceleration = false;
    for &versions in &graph.index.cluster_caches {
        if let Some(cache) = graph.resource_meta[versions.0].cluster_cache.as_ref() {
            requirements[cache.parameters.0].host_read = true;
        }
    }
    for pass in &graph.passes {
        match &pass.op {
            Op::BuildBlas { builds } => {
                needs_acceleration |= !builds.is_empty();
                for b in builds {
                    requirements[b.vertices.0].ray_input = true;
                    requirements[b.indices.0].ray_input = true;
                    if b.vertex_offset == 0
                        && let (Some(v), Some(t)) = (
                            resident_source(plan, b.vertices),
                            resident_source(plan, b.topology),
                        )
                    {
                        requirements[b.output.0].blas_sources = Some([v, t]);
                    }
                }
            }
            Op::BuildClusters {
                records,
                count,
                vertices,
                indices,
                addresses,
                ..
            } => {
                needs_acceleration = true;
                for r in [records, count, vertices, indices, addresses] {
                    requirements[r.0].ray_input = true;
                }
            }
            Op::InstantiateClusters {
                records,
                count,
                vertices,
                addresses,
                ..
            } => {
                needs_acceleration = true;
                for r in [records, count, vertices, addresses] {
                    requirements[r.0].ray_input = true;
                }
            }
            Op::MoveClusters {
                records,
                count,
                addresses,
                ..
            } => {
                needs_acceleration = true;
                for r in [records, count, addresses] {
                    requirements[r.0].ray_input = true;
                }
            }
            Op::BuildClusterBottom {
                record,
                count,
                addresses,
                ..
            } => {
                needs_acceleration = true;
                for r in [record, addresses] {
                    requirements[r.0].ray_input = true;
                }
                if let Some(c) = count {
                    requirements[c.0].ray_input = true;
                }
            }
            Op::HostRead(r) | Op::Counters { buffer: r, .. } => requirements[r.0].host_read = true,
            Op::UploadAtlas { image, .. } => requirements[image.0].atlas = true,
            Op::TraceRays {
                extent, program, ..
            } => {
                ensure!(
                    g.ray_caps.pipeline,
                    "RT pass requires VK_KHR_ray_tracing_pipeline"
                );
                g.ray
                    .as_ref()
                    .context("RT experiment requires VK_KHR_ray_tracing_pipeline")?
                    .validate_dispatch(*extent, program.shader, &g.limits)
                    .with_context(|| format!("ray pass {}", pass.name))?;
            }
            Op::RayQuery { .. } => ensure!(
                g.ray_caps.inline,
                "compute ray queries require VK_KHR_ray_query"
            ),
            Op::Dlss(_) => ensure!(
                g.ngx.is_some(),
                "{}",
                g.dlss_unavailable.as_deref().unwrap_or("DLSS unavailable")
            ),
            _ => {}
        }
    }
    ensure!(
        !needs_acceleration || g.ray.is_some(),
        "acceleration structure builds require VK_KHR_acceleration_structure"
    );
    Ok(requirements)
}

impl UploadBytes {
    fn update_host_buffer(
        &mut self,
        b: &mut Buffer,
        plan: &FrameSubmission,
        resource: Resource,
        timing: &mut Option<&mut BufferPreparation>,
    ) -> Result<()> {
        let graph = &plan.graph;
        let i = resource.0;
        let meta = &graph.resource_meta[i];
        let s = &graph.resources[i].1;
        if let Some(table) = meta.table.as_ref() {
            ensure!(!plan.written[i], "snapshot table is immutable");
            if !b.table.as_ref().is_some_and(|t| t.identical(table)) {
                let old = b.table.take();
                let n = profiled(
                    timing,
                    || b.mapped_prefix(table.bytes(), |p| Ok(table.upload(old.as_ref(), p))),
                    |sample, n, ms| {
                        sample.upload_ms += ms;
                        if let Ok(n) = n {
                            sample.uploaded_bytes += *n as u64;
                        }
                    },
                )? as u64;
                if plan.telemetry.skin_pages.contains(&resource) {
                    self.skin_poses += n;
                } else {
                    self.tables += n;
                }
                self.dynamic += n;
                b.table = Some(table.clone());
            }
            b.uploaded = None;
        } else if let Storage::Buffer {
            initial: Some(data),
            bytes,
        } = s
            && meta.addresses.is_none()
        {
            b.table = None;
            let source = Arc::downgrade(data);
            let initialized = if meta.flags.append_list {
                data.len()
            } else {
                *bytes
            };
            if !b
                .uploaded
                .as_ref()
                .is_some_and(|(last, len)| last.ptr_eq(&source) && *len >= initialized)
            {
                profiled(
                    timing,
                    || {
                        b.mapped_prefix(initialized, |p| {
                            self.dynamic += data.len() as u64;
                            p[..data.len()].copy_from_slice(data);
                            p[data.len()..initialized].fill(0);
                            Ok(())
                        })
                    },
                    |sample, _, ms| {
                        sample.uploaded_bytes += data.len() as u64;
                        sample.zeroed_bytes += (initialized - data.len()) as u64;
                        sample.upload_ms += ms;
                    },
                )?;
            }
            b.uploaded = (!plan.written[i]).then_some((source, initialized));
        } else {
            b.table = None;
            b.uploaded = None;
        }
        Ok(())
    }
}

struct PhysicalRequest<'a> {
    plan: &'a FrameSubmission,
    resource: Resource,
    gpu: &'a Arc<Gpu>,
    usage: vk::BufferUsageFlags,
    prefer_local: bool,
    alias: Option<transient::ImageAlias>,
    arenas: &'a [Arc<device::ImageArena>],
}

impl PhysicalRequest<'_> {
    fn host_cached(&self) -> bool {
        self.resource == self.plan.output && self.plan.capture_output
    }

    fn exact_size(&self) -> bool {
        let meta = &self.plan.graph.resource_meta[self.resource.0];
        self.resource == self.plan.output
            || meta.history_key.is_some()
            || meta.cluster_cache.is_some()
    }

    fn matches(&self, entry: &Physical, timing: &mut Option<&mut BufferPreparation>) -> bool {
        match (entry, &self.plan.graph.resources[self.resource.0].1) {
            (Physical::Buffer(b), Storage::Buffer { bytes, .. }) => {
                let req = *bytes as u64;
                let fits = if self.exact_size() {
                    b.size == req
                } else {
                    b.size >= req && b.size <= req.saturating_mul(2).max(256)
                };
                if !fits && let Some(sample) = timing.as_deref_mut() {
                    sample.size_mismatches += 1;
                }
                fits && b.prefer_local == self.prefer_local
                    && b.prefer_host_cached == self.host_cached()
                    && b.usage == self.usage
            }
            (Physical::Clusters(c), Storage::Acceleration(shape)) => {
                let fits =
                    |alloc: u32, req: u32| alloc >= req && alloc <= req.saturating_mul(4).max(256);
                match (c.shape, *shape) {
                    (
                        AccelerationShape::TriangleClusterTemplates {
                            count: ac,
                            vertices: av,
                            triangles: at,
                            position_truncate_bits: ap,
                            implicit: true,
                        },
                        AccelerationShape::TriangleClusterTemplates {
                            count: rc,
                            vertices: rv,
                            triangles: rt,
                            position_truncate_bits: rp,
                            implicit: true,
                        },
                    ) => ap == rp && fits(ac, rc) && av >= rv && at >= rt,
                    (
                        AccelerationShape::InstantiatedClusters {
                            count: ac,
                            vertices: av,
                            triangles: at,
                            options: ao,
                        },
                        AccelerationShape::InstantiatedClusters {
                            count: rc,
                            vertices: rv,
                            triangles: rt,
                            options: ro,
                        },
                    ) if ao.implicit && ao == ro => fits(ac, rc) && av >= rv && at >= rt,
                    (
                        AccelerationShape::ClusterBottom {
                            count: ac,
                            bottom_count: ab,
                            max_per_bottom: am,
                            fast_build: af,
                        },
                        AccelerationShape::ClusterBottom {
                            count: rc,
                            bottom_count: rb,
                            max_per_bottom: rm,
                            fast_build: rf,
                        },
                    ) if rb > 1 => af == rf && am == rm && fits(ac, rc) && fits(ab, rb),
                    _ => c.shape == *shape,
                }
            }
            (Physical::PartitionedTlas(p), Storage::Acceleration(shape)) => {
                let fits =
                    |alloc: u32, req: u32| alloc >= req && alloc <= req.saturating_mul(4).max(256);
                match (p.shape, *shape) {
                    (
                        AccelerationShape::PartitionedInstances {
                            count: ac,
                            partitions: ap,
                            max_per_partition: amp,
                            max_global: ag,
                        },
                        AccelerationShape::PartitionedInstances {
                            count: rc,
                            partitions: rp,
                            max_per_partition: rmp,
                            max_global: rg,
                        },
                    ) => ap == rp && fits(ac, rc) && fits(amp, rmp) && fits(ag, rg),
                    _ => p.shape == *shape,
                }
            }
            (Physical::Acceleration(a), Storage::Acceleration(shape)) => a.shape == *shape,
            (Physical::Image(image, desc), storage) => {
                let arena_ok = match (&image.arena, self.alias) {
                    (Some(bound), Some(alias)) => {
                        Arc::ptr_eq(bound, &self.arenas[alias.arena])
                            && image.alias_offset == alias.offset
                    }
                    (None, None) => true,
                    _ => false,
                };
                arena_ok
                    && storage.image(self.plan.graph.extent) == Some(*desc)
                    && image.usage
                        == Image::usage_for(desc.format, self.plan.image_usage[self.resource.0])
            }
            _ => false,
        }
    }

    fn allocate(&self, tag: Purpose) -> Result<Physical> {
        let g = self.gpu;
        Ok(match &self.plan.graph.resources[self.resource.0].1 {
            Storage::Buffer { bytes, .. } => Physical::Buffer(Buffer::new_mapped(
                g,
                *bytes as u64,
                self.usage,
                self.prefer_local,
                self.host_cached(),
                tag,
            )?),
            storage @ (Storage::Color | Storage::Depth | Storage::Image(_)) => {
                let desc = storage.image(self.plan.graph.extent).unwrap();
                ensure!(
                    desc.extent
                        .iter()
                        .all(|&dim| dim != 0 && dim <= g.limits.max_image_dimension_2d),
                    "image dimensions exceed device limits"
                );
                let img_usage =
                    Image::usage_for(desc.format, self.plan.image_usage[self.resource.0]);
                let img = if let Some(alias) = self.alias {
                    Image::new_aliased(
                        g,
                        desc,
                        img_usage,
                        self.arenas[alias.arena].clone(),
                        alias.offset,
                    )?
                } else {
                    Image::new(g, desc, img_usage, tag)?
                };
                Physical::Image(img, desc)
            }
            Storage::Acceleration(shape) if shape.is_cluster() => {
                Physical::Clusters(Box::new(clusters::Allocation::new(g, *shape, tag)?))
            }
            Storage::Acceleration(shape @ AccelerationShape::PartitionedInstances { .. }) => {
                Physical::PartitionedTlas(Box::new(ptlas::PartitionedTlas::new(g, *shape, tag)?))
            }
            Storage::Acceleration(shape) => {
                Physical::Acceleration(Box::new(ray::Acceleration::new(g, *shape, tag)?))
            }
        })
    }
}

impl Backend {
    pub(super) fn prepare(
        &mut self,
        plan: &FrameSubmission,
        index: usize,
        reuse: &transient::Reuse,
    ) -> Result<UploadBytes> {
        let stage = Instant::now();
        self.timelines.publish_stream_copies(&self.pending)?;
        self.prune_stream_pages();
        self.release_expired_atlases();
        self.update_stream_pressure(plan);
        let moved = self.compaction.advance(
            &self.gpu,
            &mut self.timelines,
            &mut self.stream_pool,
            &mut self.stream_pages,
            self.submitted_frames,
        )?;
        if moved != 0 {
            self.gpu.allocator.lock().unwrap().stats.stream_page_moves += moved as u64;
        }

        let g = &self.gpu;
        let graph = &plan.graph;
        let slot = &mut self.slots[index];
        let requirements = resource_requirements(g, plan)?;
        slot.prepare_layout(g, plan, index)?;
        self.paged_assets
            .retain(|_, entry| entry.strong_count() > 0);
        self.resident
            .retain(|_, resource| resource.owner.is_alive());
        let frame_now = self.submitted_frames;
        for &r in &graph.index.histories {
            if let Some(key) = graph.resource_meta[r.0].history_key
                && let Storage::Buffer { bytes, .. } = graph.resources[r.0].1
                && let Some(entry) = self
                    .histories
                    .get_mut(&(key, bytes, graph.history_extent(r)))
            {
                entry.last_used_frame = frame_now;
            }
        }
        self.histories.retain(|(key, _, extent), entry| {
            let active = graph.index.histories.iter().any(|&r| {
                graph.resource_meta[r.0].history_key == Some(*key)
                    && *extent == graph.history_extent(r)
            });
            active || frame_now.saturating_sub(entry.last_used_frame) <= HISTORY_GRACE_FRAMES
        });
        self.timelines
            .histories
            .retain(|key, _| self.histories.keys().any(|(k, _, _)| k == key));
        let mut uploads = UploadBytes::default();
        let mut pooled = HashMap::<usize, Arc<Buffer>>::new();

        self.static_blas.prune(frame_now);
        let mut ranges = HashMap::<Resource, Arc<stream_pool::BufferRange>>::new();
        let mut claimed = BTreeSet::new();
        let mut prior_arenas = std::mem::take(&mut slot.image_arenas);
        // Harvest slot-owned cluster / PTLAS allocations by shape rather than volatile RDG index,
        // so ±N resource index shifts (e.g. from dynamic LOD pass count changes) never thrash
        // hundreds of MiB of acceleration-structure memory.
        let mut prior_accel: Vec<Physical> = Vec::new();
        for item in &mut slot.resources {
            if matches!(item, Physical::Clusters(_) | Physical::PartitionedTlas(_)) {
                prior_accel.push(std::mem::replace(item, Physical::Vacant));
            }
        }
        let mut frame_arenas = Vec::with_capacity(reuse.image_arenas.len());
        for arena_plan in &reuse.image_arenas {
            let reusable = prior_arenas.iter().position(|existing| {
                existing.block.allocation.memory_type == arena_plan.memory_type
                    && existing.bytes == arena_plan.size
                    && existing.offset.is_multiple_of(arena_plan.alignment)
            });
            let arena = match reusable {
                Some(idx) => prior_arenas.swap_remove(idx),
                None => self
                    .transient_heaps
                    .image(g, arena_plan, self.submitted_frames)?,
            };
            frame_arenas.push(arena);
        }
        // Any non-matching arena drops after we finish rebinding or replacing aliased images below.
        let slot_setup_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        // Sample before the next iteration so early continues are counted as well.
        static PROFILE_RESOURCES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let detailed = *PROFILE_RESOURCES
            .get_or_init(|| std::env::var_os("RENDER_LAB_PROFILE_RESOURCES").is_some());
        let mut resource_times = BTreeMap::<&str, f64>::new();
        let mut buffers = BTreeMap::<&str, BufferPreparation>::new();
        let mut previous: Option<(&str, Instant)> = None;
        for (i, (name, s)) in graph.resources.iter().enumerate() {
            if detailed {
                let now = Instant::now();
                if let Some((label, start)) = previous.replace((name.as_str(), now)) {
                    *resource_times.entry(label).or_default() +=
                        (now - start).as_secs_f64() * 1000.;
                }
            }
            let resource = Resource(i);
            let meta = &graph.resource_meta[i];
            let desc_slot = slot.descriptor_slots[i];
            let storage_slot = slot.storage_slots[i];
            if plan.unused.contains(&resource) {
                slot.resources[i] = Physical::Vacant;
                continue;
            }
            let tag = Purpose {
                name,
                class: if requirements[i].atlas {
                    Class::StreamTexture
                } else {
                    Class::Transient
                },
                owner: meta.scratch_owner,
                slot: Some(index),
            };
            let prefer_local = meta.flags.prefer_local;
            // Trace transient buffers only. The generic per-name timer above includes all assets.
            let mut timing = None;
            if detailed
                && let Storage::Buffer { bytes, .. } = s
                && *bytes >= 1 << 20
                && !meta.flags.resident_input
                && meta.history_key.is_none()
                && meta.cluster_cache.is_none()
                && !plan.residency.upload_sources.contains_key(&resource)
                && !plan.residency.physical_pages.contains_key(&resource)
                && !meta.flags.is_asset_table
            {
                let sample = buffers.entry(name).or_default();
                sample.requests += 1;
                sample.requested_bytes += *bytes as u64;
                timing = Some(sample);
            }
            let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::INDIRECT_BUFFER;
            if requirements[i].ray_input {
                usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            }
            if let Some(page) = plan.residency.physical_pages.get(&resource) {
                page.bind_device(&self.page_retirement)?;
                let entry = self.stream_pages.entry(page.key());
                let pair = match entry {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        ensure!(
                            !page.is_complete(),
                            "resident stream page belongs to another Vulkan device"
                        );
                        match self.stream_pool.allocate(g, usage, self.submitted_frames) {
                            Ok(range) => e.insert((Arc::downgrade(page), range)),
                            Err(err)
                                if err.is::<memory::BudgetExceeded>()
                                    || err.downcast_ref::<vk::ErrorCode>()
                                        == Some(&vk::ErrorCode::OUT_OF_DEVICE_MEMORY) =>
                            {
                                page.fail(crate::streaming::UploadFailure::Capacity(
                                    err.to_string(),
                                ));
                                slot.resources[i] = Physical::Vacant;
                                if desc_slot != u32::MAX {
                                    slot.heap.slots[desc_slot as usize] = None;
                                }
                                continue;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                };
                pair.0 = Arc::downgrade(page);
                let range = &pair.1;
                let bytes = match s {
                    Storage::Buffer { bytes, .. } => *bytes as u64,
                    _ => unreachable!(),
                };
                ensure!(
                    bytes <= range.size,
                    "stream binding exceeds its physical page"
                );
                if desc_slot != u32::MAX {
                    slot.heap.write_address_range(
                        desc_slot as usize,
                        range.buffer.address + range.offset,
                        bytes,
                    );
                }
                slot.resources[i] = Physical::Range(range.clone());
                continue;
            } else if let Some((source, ticket)) = plan.residency.upload_sources.get(&resource) {
                let lease = &ticket.lease;
                if lease.failed() {
                    slot.resources[i] = Physical::Vacant;
                    if desc_slot != u32::MAX {
                        slot.heap.slots[desc_slot as usize] = None;
                    }
                    continue;
                }
                match source {
                    #[cfg(lab_directstorage)]
                    crate::streaming::Upload::Direct(page) => {
                        slot.resources[i] = match directstorage::import_page(page, g.dev.handle()) {
                            Ok(import) => Physical::External(import),
                            Err(e) => {
                                lease.fail(crate::streaming::UploadFailure::Import(e.to_string()));
                                Physical::Vacant
                            }
                        };
                        if desc_slot != u32::MAX {
                            slot.heap.slots[desc_slot as usize] = None;
                        }
                        continue;
                    }
                    crate::streaming::Upload::Host(data) => {
                        let range = self.staging.upload(g, data)?;
                        if desc_slot != u32::MAX {
                            slot.heap.write_address_range(
                                desc_slot as usize,
                                range.buffer.address + range.offset,
                                range.size,
                            );
                        }
                        slot.resources[i] = Physical::Range(range);
                        continue;
                    }
                }
            }
            let leader = reuse.groups.get(&resource).copied().unwrap_or(resource);
            if let Storage::Buffer { bytes, initial } = s
                && (initial.is_none() || meta.flags.append_list)
                && prefer_local
                && let Storage::Buffer {
                    bytes: capacity, ..
                } = graph.resources[leader.0].1
                && (capacity >= 256 << 10 || meta.scratch_owner.is_some())
                && resource != plan.output
                && !requirements[i].host_read
                && meta.history_key.is_none()
                && meta.table.is_none()
                && meta.addresses.is_none()
                && meta.cluster_cache.is_none()
            {
                let range = match ranges.entry(leader) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(self.transient_heaps.allocate(
                            g,
                            capacity as u64,
                            self.submitted_frames,
                            initial.as_deref(),
                        )?)
                    }
                };
                if let Some(header) = initial {
                    uploads.dynamic += header.len() as u64;
                }
                if desc_slot != u32::MAX {
                    slot.heap.write_address_range(
                        desc_slot as usize,
                        range.buffer.address + range.offset,
                        *bytes as u64,
                    );
                }
                slot.resources[i] = Physical::Range(range.clone());
                continue;
            }
            let shared = if let Some(cache) = meta.cluster_cache.as_ref() {
                let Physical::Clusters(owner) = &slot.resources[cache.output.0] else {
                    anyhow::bail!("CLAS version table requires its preceding triangle allocation")
                };
                Some(
                    owner
                        .versions
                        .clone()
                        .context("missing CLAS version table")?,
                )
            } else if let Some(key) = meta.history_key {
                let Storage::Buffer { bytes, .. } = *s else {
                    unreachable!()
                };
                let key = (key, bytes, graph.history_extent(resource));
                let entry = match self.histories.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        let slot = entry.into_mut();
                        slot.last_used_frame = frame_now;
                        slot
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let mut buffer = Buffer::new(
                            g,
                            bytes as u64,
                            usage,
                            prefer_local,
                            Class::History.named(name),
                        )?;
                        buffer.mapped(|data| {
                            data.fill(0);
                            Ok(())
                        })?;
                        entry.insert(HistoryEntry {
                            buffer: Arc::new(buffer),
                            last_used_frame: frame_now,
                        })
                    }
                };
                Some(entry.buffer.clone())
            } else if let Some(&leader) = reuse.groups.get(&resource) {
                let Storage::Buffer { bytes, .. } = graph.resources[leader.0].1 else {
                    unreachable!()
                };
                let buffer = match pooled.entry(leader.0) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        if let Some(sample) = timing.as_deref_mut() {
                            sample.reuses += 1;
                        }
                        entry.into_mut()
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let old = slot.resources.get(leader.0).and_then(|item| match item {
                            Physical::SharedBuffer(b)
                                if b.class == Class::Transient
                                    && b.size >= bytes as u64
                                    && b.size <= (bytes as u64).saturating_mul(2).max(256)
                                    && b.usage == usage
                                    && b.prefer_local == prefer_local
                                    && claimed.insert(b.address) =>
                            {
                                Some(b.clone())
                            }
                            _ => None,
                        });
                        let b = match old {
                            Some(b) => {
                                if let Some(sample) = timing.as_deref_mut() {
                                    sample.reuses += 1;
                                }
                                b
                            }
                            None => Arc::new(profiled(
                                &mut timing,
                                || {
                                    Buffer::new(
                                        g,
                                        bytes as u64,
                                        usage,
                                        prefer_local,
                                        Purpose {
                                            name: &graph.resources[leader.0].0,
                                            ..tag
                                        },
                                    )
                                },
                                |sample, buf, ms| {
                                    sample.allocations += 1;
                                    sample.allocation_ms += ms;
                                    if let Ok(buf) = buf {
                                        sample.allocated_bytes += buf.size;
                                    }
                                },
                            )?),
                        };
                        entry.insert(b)
                    }
                };
                Some(buffer.clone())
            } else if meta.flags.is_asset_table {
                let allow_growth = meta.flags.allow_table_growth;
                let table = meta.table.as_ref().unwrap();
                let key = (table.version(), usage.bits());
                if let Some(buffer) = self.paged_assets.get(&key).and_then(Weak::upgrade) {
                    Some(buffer)
                } else {
                    let bytes = table.bytes().max(4) as u64;
                    // Editable raw atlases may grow into the remainder of one 64 KiB extent.
                    // Immutable compressed payloads and small tables keep exact sizes.
                    let capacity = if allow_growth && bytes >= 65536 {
                        bytes
                            .next_multiple_of(65536)
                            .min(u64::from(g.limits.max_storage_buffer_range))
                    } else {
                        bytes
                    };
                    // Only this retired slot may surrender its reference. A live reader
                    // retains the old immutable buffer and forces copy-on-write.
                    let old = std::mem::replace(&mut slot.resources[i], Physical::Vacant);
                    let owned = match old {
                        Physical::SharedBuffer(b)
                            if b.table.is_some() && b.size == capacity && b.usage == usage =>
                        {
                            Arc::try_unwrap(b).ok()
                        }
                        _ => None,
                    };
                    let mut b = match owned {
                        Some(buffer) => buffer,
                        None => Buffer::new(g, capacity, usage, true, Class::Asset.named(name))?,
                    };
                    b.use_bytes(bytes);
                    let prior = b.table.take();
                    let n = b.mapped(|p| Ok(table.upload(prior.as_ref(), p)))? as u64;
                    uploads.resident += n;
                    if Some(resource) == plan.telemetry.material_atlas {
                        uploads.atlas += n;
                    }
                    b.table = Some(table.clone());
                    let b = Arc::new(b);
                    self.paged_assets.insert(key, Arc::downgrade(&b));
                    Some(b)
                }
            } else if meta.flags.resident_input {
                let Storage::Buffer {
                    bytes,
                    initial: Some(source),
                } = s
                else {
                    unreachable!()
                };
                let (key, owner) = if let Some((root_id, pool_owner)) =
                    plan.residency.root_bindings.get(&resource)
                {
                    (
                        ResidentKey::Root(*root_id, usage.bits()),
                        ResidentOwner::Pool(pool_owner.clone()),
                    )
                } else {
                    (
                        ResidentKey::SharedPtr(source.as_ptr() as usize, usage.bits()),
                        ResidentOwner::Bytes(Arc::downgrade(source)),
                    )
                };
                if plan.residency.roots.contains(&resource) {
                    self.stream_roots.insert(key);
                }
                let entry = match self.resident.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let mut buffer =
                            Buffer::new(g, *bytes as u64, usage, true, Class::Asset.named(name))?;
                        buffer.mapped(|data| {
                            data[..source.len()].copy_from_slice(source);
                            data[source.len()..].fill(0);
                            Ok(())
                        })?;
                        uploads.resident += source.len() as u64;
                        entry.insert(ResidentBuffer {
                            owner,
                            buffer: Arc::new(buffer),
                        })
                    }
                };
                Some(entry.buffer.clone())
            } else {
                None
            };
            if let Some(buffer) = shared {
                let bound = match s {
                    Storage::Buffer { bytes, .. } => *bytes as u64,
                    _ => buffer.size,
                };
                if desc_slot != u32::MAX {
                    write_buffer_binding(
                        &mut timing,
                        &mut slot.heap,
                        desc_slot as usize,
                        &buffer,
                        bound,
                    );
                }
                release_and_bind(
                    &mut timing,
                    &mut slot.resources[i],
                    Physical::SharedBuffer(buffer),
                );
                continue;
            }
            if let Storage::Acceleration(shape) = s
                && let Some(sources) = requirements[i].blas_sources
            {
                slot.resources[i] = self.static_blas.bind(g, *shape, sources, frame_now, tag)?;
                if desc_slot != u32::MAX {
                    slot.heap.slots[desc_slot as usize] = None;
                }
                continue;
            }
            let physical = PhysicalRequest {
                plan,
                resource,
                gpu: g,
                usage,
                prefer_local,
                alias: reuse.image_aliases.get(&resource).copied(),
                arenas: &frame_arenas,
            };
            if !physical.matches(&slot.resources[i], &mut timing) {
                if desc_slot != u32::MAX {
                    slot.heap.slots[desc_slot as usize] = None;
                }
                if storage_slot != u32::MAX {
                    slot.heap.slots[storage_slot as usize] = None;
                }
                // Destroy any prior aliased VkImage before creating a replacement on the arena.
                release_and_bind(&mut timing, &mut slot.resources[i], Physical::Vacant);
                let recycled = matches!(s, Storage::Acceleration(_))
                    .then(|| {
                        prior_accel
                            .iter()
                            .position(|cand| physical.matches(cand, &mut None))
                            .map(|pos| prior_accel.swap_remove(pos))
                    })
                    .flatten();
                let item = match recycled {
                    Some(existing) => {
                        if let Some(sample) = timing.as_deref_mut() {
                            sample.reuses += 1;
                        }
                        existing
                    }
                    None => profiled(
                        &mut timing,
                        || physical.allocate(tag),
                        |sample, item, ms| {
                            if let Ok(Physical::Buffer(b)) = item {
                                sample.allocations += 1;
                                sample.allocated_bytes += b.size;
                                sample.allocation_ms += ms;
                            }
                        },
                    )?,
                };
                slot.resources[i] = item;
            } else if let Some(sample) = timing.as_deref_mut() {
                sample.reuses += 1;
            }
            if let Physical::Buffer(b) = &mut slot.resources[i] {
                uploads.update_host_buffer(b, plan, resource, &mut timing)?;
                let Storage::Buffer { bytes, .. } = s else {
                    unreachable!()
                };
                b.use_bytes(*bytes as u64);
                if desc_slot != u32::MAX {
                    write_buffer_binding(
                        &mut timing,
                        &mut slot.heap,
                        desc_slot as usize,
                        b,
                        *bytes as u64,
                    );
                }
            }
            if let Physical::Image(image, ..) = &slot.resources[i] {
                if desc_slot != u32::MAX && plan.image_usage[i].descriptor_sampled {
                    slot.heap.write_image(desc_slot as usize, image, false);
                }
                if storage_slot != u32::MAX && plan.image_usage[i].descriptor_storage {
                    slot.heap.write_image(storage_slot as usize, image, true);
                }
            }
        }
        slot.heap.flush(g)?;
        if let Some((label, start)) = previous {
            *resource_times.entry(label).or_default() += start.elapsed().as_secs_f64() * 1000.;
        }
        let mut slow_resources: Vec<_> = resource_times.into_iter().collect();
        slow_resources.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let slow_resources = slow_resources
            .into_iter()
            .take(12)
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        drop(prior_arenas);
        slot.image_arenas = frame_arenas;
        let materialize_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        uploads.dynamic += write_addresses(slot, graph)?;
        let addresses_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        self.prepare_passes(plan, index)?;
        uploads.slot_setup_ms = slot_setup_ms;
        uploads.materialize_ms = materialize_ms;
        uploads.addresses_ms = addresses_ms;
        uploads.pass_setup_ms = stage.elapsed().as_secs_f64() * 1000.;
        uploads.slow_resources = slow_resources;
        uploads.buffers = buffers
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        Ok(uploads)
    }

    fn prepare_passes(&mut self, plan: &FrameSubmission, index: usize) -> Result<()> {
        let slot = &mut self.slots[index];
        let graph = &plan.graph;
        let g = &self.gpu;
        let mut blas_scratch_cursor = 0u64;
        let mut tlas_scratch_peak = 0u64;
        let mut max_align = 1u64;
        let mut blas_offsets: Vec<(usize, u64)> = Vec::new();
        let mut tlas_targets: Vec<usize> = Vec::new();
        for step in &plan.steps {
            let p = &graph.passes[step.index];
            match p.op {
                Op::BuildBlas { ref builds } => {
                    for b in builds {
                        match &mut slot.resources[b.output.0] {
                            Physical::Acceleration(blas) => {
                                blas.prepare_blas(
                                    (b.vertex_offset == 0)
                                        .then(|| resident_source(plan, b.vertices))
                                        .flatten(),
                                    resident_source(plan, b.topology),
                                );
                                if blas.needs_build {
                                    let align = blas.scratch_alignment.max(1);
                                    max_align = max_align.max(align);
                                    let off = blas_scratch_cursor.next_multiple_of(align);
                                    blas_offsets.push((b.output.0, off));
                                    blas_scratch_cursor = off + blas.scratch_size;
                                }
                            }
                            Physical::StaticBlas {
                                blas,
                                needs_build: true,
                            } => {
                                let align = blas.acceleration.scratch_alignment.max(1);
                                max_align = max_align.max(align);
                                let off = blas_scratch_cursor.next_multiple_of(align);
                                blas_offsets.push((b.output.0, off));
                                blas_scratch_cursor = off + blas.acceleration.scratch_size;
                            }
                            _ => {}
                        }
                    }
                }
                Op::BuildClusters { output, .. }
                | Op::InstantiateClusters { output, .. }
                | Op::MoveClusters { output, .. }
                | Op::BuildClusterBottom { output, .. } => {
                    if let Physical::Clusters(alloc) = &slot.resources[output.0] {
                        let align = alloc.scratch_alignment.max(1);
                        max_align = max_align.max(align);
                        let off = blas_scratch_cursor.next_multiple_of(align);
                        blas_offsets.push((output.0, off));
                        blas_scratch_cursor = off + alloc.scratch_size;
                    }
                }
                Op::BuildTlas {
                    ref instances,
                    output,
                } => {
                    let is_ptlas = matches!(slot.resources[output.0], Physical::PartitionedTlas(_));
                    if is_ptlas {
                        let mut ptlas_instances = Vec::with_capacity(instances.len());
                        let mut changed_flags = Vec::with_capacity(instances.len());
                        for instance in instances {
                            let (address, changed) = match &slot.resources[instance.blas.0] {
                                Physical::Acceleration(blas) => (blas.address, blas.needs_build),
                                Physical::StaticBlas { blas, needs_build } => {
                                    (blas.acceleration.address, *needs_build)
                                }
                                Physical::Clusters(blas) => {
                                    (blas.bottom_address(instance.blas_index), true)
                                }
                                _ => unreachable!(),
                            };
                            ptlas_instances.push(ptlas::PTLASInstance {
                                transform: instance.transform,
                                instance_id: instance.first_triangle,
                                mask: instance.mask,
                                partition: instance.partition,
                                blas_address: address,
                            });
                            changed_flags.push(changed);
                        }
                        let Physical::PartitionedTlas(ptlas) = &mut slot.resources[output.0] else {
                            unreachable!()
                        };
                        ptlas.prepare(ptlas_instances, &changed_flags)?;
                        if ptlas.needs_build {
                            let align = ptlas.scratch_alignment.max(1);
                            max_align = max_align.max(align);
                            tlas_scratch_peak = tlas_scratch_peak.max(ptlas.scratch_size);
                            tlas_targets.push(output.0);
                        }
                    } else {
                        let mut rebuild = false;
                        let mut records = Vec::with_capacity(instances.len());
                        for instance in instances {
                            let (address, changed) = match &slot.resources[instance.blas.0] {
                                Physical::Acceleration(blas) => (blas.address, blas.needs_build),
                                Physical::StaticBlas { blas, needs_build } => {
                                    (blas.acceleration.address, *needs_build)
                                }
                                Physical::Clusters(blas) => {
                                    (blas.bottom_address(instance.blas_index), true)
                                }
                                _ => unreachable!(),
                            };
                            let mut record = [0u32; 16];
                            record[..12].copy_from_slice(&instance.transform.map(f32::to_bits));
                            record[12] = (u32::from(instance.mask) << 24) | instance.first_triangle;
                            record[14] = address as u32;
                            record[15] = (address >> 32) as u32;
                            records.push(record);
                            rebuild |= changed;
                        }
                        let Physical::Acceleration(tlas) = &mut slot.resources[output.0] else {
                            unreachable!()
                        };
                        tlas.prepare_tlas(records, rebuild)?;
                        if tlas.needs_build {
                            let align = tlas.scratch_alignment.max(1);
                            max_align = max_align.max(align);
                            tlas_scratch_peak = tlas_scratch_peak.max(tlas.scratch_size);
                            tlas_targets.push(output.0);
                        }
                    }
                }
                _ => (),
            }
            if let Some(d) = p.op.program() {
                let ray_bytes = if matches!(p.op, Op::TraceRays { .. } | Op::RayQuery { .. }) {
                    8
                } else {
                    0
                };
                ensure!(
                    d.bindings.len() * 4 + d.push.len() + ray_bytes
                        <= g.heap.max_push_data_size as usize
                        && d.push.len() % 4 == 0,
                    "invalid push data size"
                );
                let key = pipeline::pass_pipeline_key(graph, p).unwrap();
                if let std::collections::hash_map::Entry::Vacant(e) = self.pipes.entry(key) {
                    e.insert(
                        self.pipelines
                            .get(key)
                            .context("missing prepared pipeline")?,
                    );
                }
            }
            if let Op::Compute { groups, .. } | Op::RayQuery { groups, .. } = p.op {
                ensure!(
                    groups
                        .iter()
                        .zip(g.limits.max_compute_work_group_count)
                        .all(|(&n, limit)| n <= limit),
                    "dispatch exceeds device limits"
                );
            }
        }
        slot.as_scratch_addrs.clear();
        let peak_scratch = blas_scratch_cursor.max(tlas_scratch_peak);
        if peak_scratch > 0 {
            let required = peak_scratch + max_align - 1;
            let grow = slot.as_scratch.as_ref().is_none_or(|b| b.size < required);
            if grow {
                const LARGE_STEP: u64 = 16 << 20;
                let cap = if required >= LARGE_STEP {
                    required
                        .checked_next_multiple_of(LARGE_STEP)
                        .unwrap_or(required)
                } else {
                    required
                        .checked_next_power_of_two()
                        .unwrap_or(required)
                        .max(64 << 10)
                };
                slot.as_scratch = Some(Buffer::device(
                    g,
                    cap,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    Purpose {
                        slot: Some(index),
                        ..Class::BuildScratch.named("Pooled AS build scratch")
                    },
                )?);
            }
            let base = slot
                .as_scratch
                .as_ref()
                .unwrap()
                .address
                .next_multiple_of(max_align);
            for (res_idx, offset) in blas_offsets {
                slot.as_scratch_addrs.insert(res_idx, base + offset);
            }
            for res_idx in tlas_targets {
                // TLAS builds always depend on all BLAS builds completing first, so they reuse offset 0.
                slot.as_scratch_addrs.insert(res_idx, base);
            }
        }
        Ok(())
    }

    /// Called before acquisition or any GPU submission for the failing frame.
    pub(super) fn release_idle_resources(&mut self) {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if self.pending.iter().all(|pending| pending.slot != index) {
                slot.clear();
            }
        }
        self.resident
            .retain(|_, asset| Arc::strong_count(&asset.buffer) > 1);
        self.trim_idle_allocations(0);
    }

    pub(super) fn prepare_with_budget(
        &mut self,
        plan: &FrameSubmission,
        index: usize,
        reuse: &transient::Reuse,
    ) -> Result<UploadBytes> {
        match self.prepare(plan, index, reuse) {
            Err(e) if slot::memory_pressure(&e) => {
                self.release_idle_resources();
                let retry = self.prepare(plan, index, reuse);
                if retry.is_err() {
                    self.release_idle_resources();
                }
                retry
            }
            result => result,
        }
    }
}
