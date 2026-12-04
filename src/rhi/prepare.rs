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

pub(super) struct ResidentBuffer {
    pub(super) source: Weak<[u8]>,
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
    gpu: &Arc<Gpu>,
    index: usize,
    buffer: &Buffer,
    bytes: u64,
) -> Result<()> {
    let Some(s) = sample.as_deref_mut() else {
        return heap.write(gpu, index, buffer, bytes);
    };
    s.bound_capacity_bytes += buffer.size;
    if buffer.allocation.device_local {
        s.local_bound_bytes += buffer.size;
    }
    let rewrite =
        heap.slots[index] != Some(super::heap::HeapBinding::Buffer(buffer.address, bytes));
    let t = Instant::now();
    heap.write(gpu, index, buffer, bytes)?;
    s.descriptor_ms += t.elapsed().as_secs_f64() * 1000.;
    s.descriptor_writes += usize::from(rewrite);
    Ok(())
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

impl Backend {
    pub(super) fn prepare(
        &mut self,
        plan: &FramePlan,
        index: usize,
        reuse: &transient::Reuse,
        policy: crate::config::Rhi,
    ) -> Result<UploadBytes> {
        let quantum = policy.transient_buffer_quantum_bytes;
        let stage = Instant::now();
        self.timelines.publish_stream_copies(&self.pending)?;
        self.prune_stream_pages();
        self.release_expired_atlases();
        self.update_stream_pressure(plan);
        let g = &self.gpu;
        let graph = &plan.graph;
        let slot = &mut self.slots[index];
        ensure!(
            graph
                .extent
                .iter()
                .chain(&graph.output_extent())
                .all(|&d| d <= g.limits.max_image_dimension_2d),
            "viewport exceeds device limits"
        );
        let ray_vertices: BTreeSet<_> = graph
            .passes
            .iter()
            .flat_map(|p| match p.op {
                Op::BuildBlas { ref builds } => builds
                    .iter()
                    .flat_map(|b| [b.vertices, b.indices])
                    .collect(),
                Op::BuildClusters {
                    records,
                    count,
                    vertices,
                    indices,
                    addresses,
                    ..
                } => vec![records, count, vertices, indices, addresses],
                Op::BuildClusterBottom {
                    record, addresses, ..
                } => vec![record, addresses],
                _ => vec![],
            })
            .collect();
        for pass in &graph.passes {
            match &pass.op {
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
            ray_vertices.is_empty() || g.ray.is_some(),
            "acceleration structure builds require VK_KHR_acceleration_structure"
        );
        if slot.heap.slots.len() < graph.resources.len() {
            // A descriptor heap reservation stays bound even after timeline retirement.
            // Release every recording, including passes absent from the new graph,
            // before the allocator can reuse the old heap's address for either slot.
            for recorder in &slot.recorders {
                unsafe {
                    g.dev
                        .reset_command_pool(recorder.pool, vk::CommandPoolResetFlags::empty())?;
                }
            }
            // Streaming changes the resource count near every upload. Grow in tiers so
            // adding one page does not replace the slot's hardware heap each time.
            let needed = graph.resources.len();
            let capacity = needed.checked_next_power_of_two().unwrap_or(needed);
            slot.heap = Heap::new(g, capacity, index).or_else(|err| {
                if capacity == needed {
                    Err(err)
                } else {
                    Heap::new(g, needed, index)
                }
            })?;
        }
        slot.bind_layout(graph, &self.retired_buffers)?;
        self.paged_assets
            .retain(|_, entry| entry.strong_count() > 0);
        self.resident
            .retain(|_, resource| resource.source.strong_count() != 0);
        self.histories.retain(|(key, _, extent), _| {
            graph
                .histories
                .iter()
                .any(|(&r, &current)| current == *key && *extent == graph.history_extent(r))
        });
        let mut resident_upload_bytes = 0;
        let mut atlas_bytes = 0;
        let mut dynamic_bytes = 0;
        let mut skin_pose_bytes = 0;
        let mut table_bytes = 0;
        let mut pooled = HashMap::<usize, Arc<Buffer>>::new();

        self.static_blas.prune();
        let resident_source = |r: Resource| match &graph.resources[r.0].1 {
            Storage::Buffer { initial, .. }
                if graph.resident_inputs.contains(&r) && !plan.written[r.0] =>
            {
                initial.as_ref()
            }
            _ => None,
        };
        let mut static_inputs = BTreeMap::new();
        for p in &graph.passes {
            if let Op::BuildBlas { ref builds } = p.op {
                for b in builds {
                    if b.vertex_offset == 0
                        && let (Some(v), Some(t)) =
                            (resident_source(b.vertices), resident_source(b.topology))
                    {
                        static_inputs.insert(b.output, [v, t]);
                    }
                }
            }
        }
        let tile_images: BTreeSet<_> = graph
            .passes
            .iter()
            .filter_map(|p| match p.op {
                Op::UploadAtlas { image, .. } => Some(image),
                _ => None,
            })
            .collect();
        let mut claimed = BTreeSet::new();
        let mut prior_arenas = std::mem::take(&mut slot.image_arenas);
        let mut frame_arenas = Vec::with_capacity(reuse.image_arenas.len());
        for arena_plan in &reuse.image_arenas {
            let reusable = prior_arenas.iter().position(|existing| {
                existing.allocation.memory_type == arena_plan.memory_type
                    && existing.allocation.allocated_bytes == arena_plan.size
            });
            let arena = match reusable {
                Some(idx) => prior_arenas.swap_remove(idx),
                None => Arc::new(device::ImageArena::new(
                    g,
                    arena_plan.memory_type,
                    arena_plan.size,
                    Purpose {
                        name: &arena_plan.leader_name,
                        class: Class::Transient,
                        owner: None,
                        slot: Some(index),
                    },
                )?),
            };
            frame_arenas.push(arena);
        }
        // Any non-matching arena drops after we finish rebinding or replacing aliased images below.
        let slot_setup_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        // Sample before the next iteration so early continues are counted as well.
        let detailed = std::env::var_os("RENDER_LAB_PROFILE_RESOURCES").is_some();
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
            if plan.unused.contains(&resource) {
                slot.resources[i] = Physical::Vacant;
                slot.heap.slots[i] = None;
                continue;
            }
            let tag = Purpose {
                name,
                class: if tile_images.contains(&resource) {
                    Class::StreamTexture
                } else {
                    Class::Transient
                },
                owner: graph.scratch_owners.get(&resource).copied(),
                slot: Some(index),
            };
            let prefer_local = graph.local_buffers.contains(&resource);
            // Trace transient buffers only. The generic per-name timer above includes all assets.
            let mut timing = None;
            if detailed
                && let Storage::Buffer { bytes, .. } = s
                && *bytes >= 1 << 20
                && !graph.resident_inputs.contains(&resource)
                && !graph.histories.contains_key(&resource)
                && !graph.cluster_caches.contains_key(&resource)
                && !plan.residency.upload_sources.contains_key(&resource)
                && !plan.residency.physical_pages.contains_key(&resource)
                && !graph.asset_tables.contains_key(&resource)
            {
                let sample = buffers.entry(name).or_default();
                sample.requests += 1;
                sample.requested_bytes += *bytes as u64;
                sample.reserve_hint_bytes +=
                    graph.retained_capacity.get(&resource).copied().unwrap_or(0);
                timing = Some(sample);
            }
            let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::INDIRECT_BUFFER;
            if ray_vertices.contains(&Resource(i)) {
                usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            }
            let shared = if let Some(page) = plan.residency.physical_pages.get(&resource) {
                page.bind_device(&self.page_retirement)?;
                let entry = self.stream_pages.entry(page.key());
                let pair = match entry {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        ensure!(
                            !page.is_complete(),
                            "resident stream page belongs to another Vulkan device"
                        );
                        match Buffer::device(
                            g,
                            crate::streaming::PAGE_BYTES as u64,
                            usage,
                            Class::StreamPage.named(name),
                        ) {
                            Ok(buffer) => e.insert((Arc::downgrade(page), Arc::new(buffer))),
                            Err(err)
                                if err.is::<memory::BudgetExceeded>()
                                    || err.downcast_ref::<vk::ErrorCode>()
                                        == Some(&vk::ErrorCode::OUT_OF_DEVICE_MEMORY) =>
                            {
                                page.fail(crate::streaming::UploadFailure::Capacity(
                                    err.to_string(),
                                ));
                                slot.resources[i] = Physical::Vacant;
                                slot.heap.slots[i] = None;
                                continue;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                };
                pair.0 = Arc::downgrade(page);
                Some(pair.1.clone())
            } else if let Some((source, ticket)) = plan.residency.upload_sources.get(&resource) {
                let lease = &ticket.lease;
                if lease.failed() {
                    slot.resources[i] = Physical::Vacant;
                    slot.heap.slots[i] = None;
                    continue;
                }
                match source {
                    #[cfg(lab_directstorage)]
                    crate::streaming::Upload::Direct(page) => {
                        slot.resources[i] = match page.import(g.dev.handle()) {
                            Ok(import) => Physical::External(import),
                            Err(e) => {
                                lease.fail(crate::streaming::UploadFailure::Import(e.to_string()));
                                Physical::Vacant
                            }
                        };
                        slot.heap.slots[i] = None;
                        continue;
                    }
                    crate::streaming::Upload::Host(data) => {
                        let mut b = Buffer::new(
                            g,
                            source.bytes() as u64,
                            usage,
                            false,
                            Class::Transient.named("Stream staging"),
                        )?;
                        b.mapped(|v| {
                            v[..source.bytes()].copy_from_slice(data);
                            Ok(())
                        })?;
                        Some(Arc::new(b))
                    }
                }
            } else if let Some(cache) = graph.cluster_caches.get(&resource) {
                let Physical::Clusters(owner) = &slot.resources[cache.output.0] else {
                    anyhow::bail!("CLAS version table requires its preceding triangle allocation")
                };
                Some(
                    owner
                        .versions
                        .clone()
                        .context("missing CLAS version table")?,
                )
            } else if let Some(&key) = graph.histories.get(&resource) {
                let Storage::Buffer { bytes, .. } = *s else {
                    unreachable!()
                };
                let key = (key, bytes, graph.history_extent(resource));
                let entry = match self.histories.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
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
                        entry.insert(Arc::new(buffer))
                    }
                };
                Some(entry.clone())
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
                                    && b.size == bytes as u64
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
            } else if let Some(&allow_growth) = graph.asset_tables.get(&resource) {
                let table = &graph.tables[&resource];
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
                    resident_upload_bytes += n;
                    if Some(resource) == plan.material_atlas {
                        atlas_bytes += n;
                    }
                    b.table = Some(table.clone());
                    let b = Arc::new(b);
                    self.paged_assets.insert(key, Arc::downgrade(&b));
                    Some(b)
                }
            } else if graph.resident_inputs.contains(&resource) {
                let Storage::Buffer {
                    bytes,
                    initial: Some(source),
                } = s
                else {
                    unreachable!()
                };
                let key = (source.as_ptr() as usize, usage.bits());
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
                        resident_upload_bytes += source.len() as u64;
                        entry.insert(ResidentBuffer {
                            source: Arc::downgrade(source),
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
                write_buffer_binding(&mut timing, &mut slot.heap, g, i, &buffer, bound)?;
                release_and_bind(
                    &mut timing,
                    &mut slot.resources[i],
                    Physical::SharedBuffer(buffer),
                );
                continue;
            }
            if let Storage::Acceleration(shape) = s
                && let Some(&sources) = static_inputs.get(&resource)
            {
                slot.resources[i] = self.static_blas.bind(g, *shape, sources, tag)?;
                slot.heap.slots[i] = None;
                continue;
            }
            if let Storage::ImageView { parent, range } = s {
                let parent_img = slot.resources[parent.0].image();
                let view_matches = matches!(
                    &slot.resources[i],
                    Physical::ImageView(sub)
                        if sub.parent_raw == parent_img.raw
                            && sub.format == parent_img.format
                            && sub.range.base_mip_level == range.base_mip
                            && sub.range.level_count == range.mip_count
                            && sub.range.base_array_layer == range.base_layer
                            && sub.range.layer_count == range.layer_count
                );
                if !view_matches {
                    slot.heap.slots[i] = None;
                    slot.resources[i] =
                        Physical::ImageView(device::ImageSubView::new(g, parent_img, *range)?);
                }
                let Physical::ImageView(sub) = &slot.resources[i] else {
                    unreachable!()
                };
                if plan.image_usage[i].descriptor_sampled || plan.image_usage[i].descriptor_storage
                {
                    slot.heap.write_image_view(
                        g,
                        i,
                        super::heap::ImageViewDesc {
                            raw: sub.parent_raw,
                            format: sub.format,
                            view_type: sub.view_type,
                            range: sub.range,
                        },
                        plan.image_usage[i].descriptor_storage,
                    )?;
                }
                continue;
            }
            let growable = graph.scratch_owners.contains_key(&resource);
            let reserve = graph.retained_capacity.get(&resource).copied();
            let retained = reserve.is_some();
            let prefer_host_cached = resource == plan.output && plan.capture_output;
            let image_alias = reuse.image_aliases.get(&resource).copied();
            let matches = match (&slot.resources[i], s) {
                (Physical::Buffer(b), Storage::Buffer { bytes, .. }) => {
                    let fits = if growable {
                        b.size >= *bytes as u64
                    } else if let Some(hint) = reserve {
                        slot::retained_fits(b.size, *bytes as u64, hint, policy)
                            || (quantum != 0
                                && b.size > *bytes as u64
                                && self.retired_buffers.delay_shrink(b))
                    } else {
                        b.size == *bytes as u64
                    };
                    if !fits && let Some(sample) = timing.as_deref_mut() {
                        sample.size_mismatches += 1;
                    }
                    fits && b.prefer_local == prefer_local
                        && b.prefer_host_cached == prefer_host_cached
                        && b.usage == usage
                }
                (Physical::Clusters(c), Storage::Acceleration(shape)) => c.shape == *shape,
                (Physical::Acceleration(a), Storage::Acceleration(shape)) => a.shape == *shape,
                (Physical::Image(image, desc), _) => {
                    let arena_ok = match (&image.arena, image_alias) {
                        (Some(bound), Some(alias)) => {
                            Arc::ptr_eq(bound, &frame_arenas[alias.arena])
                                && image.alias_offset == alias.offset
                        }
                        (None, None) => true,
                        _ => false,
                    };
                    arena_ok
                        && s.image(graph.extent) == Some(*desc)
                        && image.usage == Image::usage_for(desc.format, plan.image_usage[i])
                }
                _ => false,
            };
            if !matches {
                slot.heap.slots[i] = None;
                // Destroy any prior aliased VkImage before creating a replacement on the arena.
                if retained && quantum != 0 {
                    let bytes = self.retired_buffers.take(&mut slot.resources[i])?;
                    if let Some(sample) = timing.as_deref_mut() {
                        sample.deferred_release_bytes += bytes;
                    }
                }
                release_and_bind(&mut timing, &mut slot.resources[i], Physical::Vacant);
                let item = profiled(
                    &mut timing,
                    || -> Result<Physical> {
                        Ok(match s {
                            Storage::Buffer { bytes, .. } if growable => Physical::Buffer(
                                slot::allocate_scratch(g, *bytes as u64, usage, tag)?,
                            ),
                            Storage::Buffer { bytes, .. } if retained => {
                                let bytes = *bytes as u64;
                                let padded = slot::reserved_capacity(
                                    bytes,
                                    reserve.unwrap_or_default(),
                                    policy,
                                    u64::from(g.limits.max_storage_buffer_range),
                                );
                                Physical::Buffer(slot::allocate_transient(
                                    g,
                                    bytes,
                                    padded,
                                    usage,
                                    prefer_local,
                                    prefer_host_cached,
                                    tag,
                                )?)
                            }
                            Storage::Buffer { bytes, .. } => Physical::Buffer(Buffer::new_mapped(
                                g,
                                *bytes as u64,
                                usage,
                                prefer_local,
                                prefer_host_cached,
                                tag,
                            )?),
                            Storage::Color | Storage::Depth | Storage::Image(_) => {
                                let desc = s.image(graph.extent).unwrap();
                                ensure!(
                                    desc.extent
                                        .iter()
                                        .all(|&dim| dim != 0
                                            && dim <= g.limits.max_image_dimension_2d)
                                        && desc.array_layers <= g.limits.max_image_array_layers,
                                    "image extent or array layers exceed device limits"
                                );
                                let img_usage = Image::usage_for(desc.format, plan.image_usage[i]);
                                let img = if let Some(alias) = image_alias {
                                    Image::new_aliased(
                                        g,
                                        desc,
                                        img_usage,
                                        frame_arenas[alias.arena].clone(),
                                        alias.offset,
                                    )?
                                } else {
                                    Image::new(g, desc, img_usage, tag)?
                                };
                                Physical::Image(img, desc)
                            }
                            Storage::ImageView { .. } => unreachable!(),
                            Storage::Acceleration(
                                shape @ (AccelerationShape::TriangleClusters { .. }
                                | AccelerationShape::ClusterBottom { .. }),
                            ) => Physical::Clusters(Box::new(clusters::Allocation::new(
                                g, *shape, tag,
                            )?)),
                            Storage::Acceleration(shape) => Physical::Acceleration(Box::new(
                                ray::Acceleration::new(g, *shape, tag)?,
                            )),
                        })
                    },
                    |sample, item, ms| {
                        if let Ok(Physical::Buffer(b)) = item {
                            sample.allocations += 1;
                            sample.allocated_bytes += b.size;
                            sample.allocation_ms += ms;
                        }
                    },
                )?;
                slot.resources[i] = item;
            } else if let Some(sample) = timing.as_deref_mut() {
                sample.reuses += 1;
            }
            if let Physical::Buffer(b) = &mut slot.resources[i] {
                if let Some(table) = graph.tables.get(&resource) {
                    ensure!(!plan.written[i], "snapshot table is immutable");
                    if !b.table.as_ref().is_some_and(|t| t.identical(table)) {
                        let old = b.table.take();
                        let n = profiled(
                            &mut timing,
                            || b.mapped(|p| Ok(table.upload(old.as_ref(), p))),
                            |sample, n, ms| {
                                sample.upload_ms += ms;
                                if let Ok(n) = n {
                                    sample.uploaded_bytes += *n as u64;
                                }
                            },
                        )? as u64;
                        if plan.skin_pages.contains(&resource) {
                            skin_pose_bytes += n;
                        } else {
                            table_bytes += n;
                        }
                        dynamic_bytes += n;
                        b.table = Some(table.clone());
                    }
                    b.uploaded = None;
                } else if let Storage::Buffer {
                    initial: Some(data),
                    bytes,
                } = s
                {
                    b.table = None;
                    let source = Arc::downgrade(data);
                    let initialized = if graph.append_lists.contains(&resource) {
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
                            &mut timing,
                            || {
                                b.mapped_prefix(initialized, |p| {
                                    dynamic_bytes += data.len() as u64;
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
                let Storage::Buffer { bytes, .. } = s else {
                    unreachable!()
                };
                b.use_bytes(*bytes as u64);
                b.retain_on_gap = retained
                    && quantum != 0
                    && !b.allocation.pooled
                    && b.size > allocator::MAX_POOLED_BUFFER;
                write_buffer_binding(&mut timing, &mut slot.heap, g, i, b, *bytes as u64)?;
            }
            if let Physical::Image(image, ..) = &slot.resources[i]
                && (plan.image_usage[i].descriptor_sampled
                    || plan.image_usage[i].descriptor_storage)
            {
                slot.heap
                    .write_image(g, i, image, plan.image_usage[i].descriptor_storage)?;
            }
        }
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
        for cache in graph.cluster_caches.values() {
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
        for (table, refs) in &graph.addresses {
            let addresses = refs
                .iter()
                .map(|e| slot.resources[e.resource.0].buffer().address + e.byte_offset)
                .collect::<Vec<_>>();
            let Physical::Buffer(table) = &mut slot.resources[table.0] else {
                unreachable!()
            };
            table.mapped(|data| {
                let src = bytemuck::cast_slice(&addresses);
                dynamic_bytes += src.len() as u64;
                data[..src.len()].copy_from_slice(src);
                Ok(())
            })?;
        }
        let addresses_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        for step in &plan.steps {
            let p = &graph.passes[step.index];
            match p.op {
                Op::BuildBlas { ref builds } => {
                    for b in builds {
                        if let Physical::Acceleration(blas) = &mut slot.resources[b.output.0] {
                            blas.prepare_blas(
                                (b.vertex_offset == 0)
                                    .then(|| resident_source(b.vertices))
                                    .flatten(),
                                resident_source(b.topology),
                            );
                        }
                    }
                }
                Op::BuildTlas {
                    ref instances,
                    output,
                } => {
                    let mut rebuild = false;
                    let mut records = Vec::with_capacity(instances.len());
                    for instance in instances {
                        let (address, changed) = match &slot.resources[instance.blas.0] {
                            Physical::Acceleration(blas) => (blas.address, blas.needs_build),
                            Physical::StaticBlas { blas, scratch } => {
                                (blas.acceleration.address, scratch.is_some())
                            }
                            Physical::Clusters(blas) => (blas.address, true),
                            _ => unreachable!(),
                        };
                        let mut record = [0u32; 16];
                        record[..12].copy_from_slice(&instance.transform.map(f32::to_bits));
                        record[12] = 0xff00_0000 | instance.first_triangle;
                        record[14] = address as u32;
                        record[15] = (address >> 32) as u32;
                        records.push(record);
                        rebuild |= changed;
                    }
                    let Physical::Acceleration(tlas) = &mut slot.resources[output.0] else {
                        unreachable!()
                    };
                    tlas.prepare_tlas(records, rebuild)?;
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
                let key = (d.shader, d.bindings.len());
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
        Ok(UploadBytes {
            slot_setup_ms,
            materialize_ms,
            addresses_ms,
            slow_resources,
            buffers: buffers
                .into_iter()
                .map(|(label, stats)| (label.to_owned(), stats))
                .collect(),
            pass_setup_ms: stage.elapsed().as_secs_f64() * 1000.,
            resident: resident_upload_bytes,
            dynamic: dynamic_bytes,
            tables: table_bytes,
            skin_poses: skin_pose_bytes,
            atlas: atlas_bytes,
        })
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
    }

    pub(super) fn prepare_with_budget(
        &mut self,
        plan: &FramePlan,
        index: usize,
        reuse: &transient::Reuse,
    ) -> Result<UploadBytes> {
        match self.prepare(plan, index, reuse, self.buffer_policy) {
            Err(error)
                if error.is::<memory::BudgetExceeded>()
                    || (self.buffer_policy.transient_buffer_quantum_bytes != 0
                        && slot::memory_pressure(&error)
                        && (self.retired_buffers.has_pending()
                            || !plan.graph.retained_capacity.is_empty()
                            || self.slots.iter().any(FrameSlot::has_spare_buffer_capacity))) =>
            {
                self.retired_buffers.drain()?;
                self.release_idle_resources();
                // An earlier rounded allocation can leave too little room for a later
                // exact request. The recovery pass must not consume that slack again.
                let exact = crate::config::Rhi {
                    transient_buffer_quantum_bytes: 0,
                    ..self.buffer_policy
                };
                let retry = self.prepare(plan, index, reuse, exact);
                if retry.is_err() {
                    self.release_idle_resources();
                }
                retry
            }
            result => result,
        }
    }
}
