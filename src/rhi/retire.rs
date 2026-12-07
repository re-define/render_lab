//! Frame retirement, timestamp/counter collection, memory accounting, and readback.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

impl Backend {
    /// View owning the next frame that [`Self::retire_next`] or [`Self::retire_ready`] will return.
    pub(crate) fn next_pending_view(&self) -> crate::rdg::ViewId {
        self.completed
            .front()
            .map(|f| f.profile.view_id)
            .or_else(|| self.pending.front().map(|f| f.profile.view_id))
            .unwrap_or(self.active_view)
    }

    pub(crate) fn retire_next(&mut self) -> Option<Result<Frame>> {
        self.completed
            .pop_front()
            .map(Ok)
            .or_else(|| self.retire_submitted())
    }

    /// Poll during an idle receive timeout so a new plan can still use the other frame slot.
    pub(crate) fn retire_ready(&mut self) -> Option<Result<Frame>> {
        if let Some(frame) = self.completed.pop_front() {
            return Some(Ok(frame));
        }
        if let Err(error) = self.timelines.publish_stream_copies(&self.pending) {
            return Some(if device_lost(&error) {
                Err(error)
            } else {
                self.recover().and(Err(error))
            });
        }
        self.prune_stream_pages();
        if let Some(ngx) = &self.gpu.ngx {
            let _ = ngx.collect_retired(&self.gpu, &self.timelines);
        }

        let front = self.pending.front()?;
        match self.timelines.ready(&self.gpu, &front.retire) {
            Ok(false) => None,
            Ok(true) => self.retire_submitted(),
            Err(error) if device_lost(&error) => Some(Err(error)),
            Err(error) => Some(self.recover().and(Err(error))),
        }
    }

    pub(super) fn prune_stream_pages(&mut self) {
        self.stream_roots.retain(|key| {
            if self.resident.get(key).is_some_and(|r| r.owner.is_alive()) {
                true
            } else {
                self.resident.remove(key);
                false
            }
        });
        // GPU frees run only on the RHI thread. A stale notification can follow slot reuse.
        for key in self.retired_pages.try_iter().take(256) {
            if self
                .stream_pages
                .get(&key)
                .is_some_and(|(lease, _)| lease.strong_count() == 0)
            {
                self.stream_pages.remove(&key);
            }
        }
    }

    pub(super) fn retire_submitted(&mut self) -> Option<Result<Frame>> {
        self.pending.pop_front().map(|frame| {
            let result = self.finish_frame(frame);
            self.prune_stream_pages();
            if let Some(ngx) = &self.gpu.ngx {
                let _ = ngx.collect_retired(&self.gpu, &self.timelines);
            }
            if result.as_ref().is_err_and(|e| !device_lost(e))
                && let Err(error) = self.recover()
            {
                return Err(error);
            }
            result
        })
    }

    pub(super) fn finish_frame(&mut self, work: Submitted) -> Result<Frame> {
        let Submitted {
            plan,
            slot,
            output,
            retire,
            batches,
            layout,
            start,
            mut profile,
            managed,
            recordings,
            presentation,
        } = work;
        let retire_start = Instant::now();
        if let Err(error) = self.timelines.retire(&self.gpu, &retire) {
            if device_lost(&error) && self.gpu.checkpoints {
                // Markers are opaque. Match against this live plan without dereferencing driver data.
                for (index, &q) in self.gpu.queues.iter().enumerate() {
                    unsafe {
                        let get = self.gpu.dev.commands().get_queue_checkpoint_data_nv;
                        let mut count = 0;
                        get(q, &mut count, std::ptr::null_mut());
                        let mut rows = vec![vk::CheckpointDataNV::default(); count as usize];
                        get(q, &mut count, rows.as_mut_ptr());
                        for row in rows.into_iter().take(count as usize) {
                            let name = plan
                                .graph
                                .passes
                                .iter()
                                .find(|p| {
                                    std::ptr::eq(
                                        p.name.as_ptr().cast::<std::ffi::c_void>(),
                                        row.checkpoint_marker.cast_const(),
                                    )
                                })
                                .map_or("earlier submission", |p| p.name.as_str());
                            eprintln!("GPU checkpoint queue {index} stage {:?}: {name}", row.stage);
                        }
                    }
                }
            }
            return Err(error);
        }
        profile.retire_ms = retire_start.elapsed().as_secs_f64() * 1000.;
        if let Some(surface) = &mut self.surface {
            surface.collect_retired();
        }
        if let Some(ngx) = &self.gpu.ngx {
            ngx.collect_retired(&self.gpu, &self.timelines)?;
        }
        let slot = &mut self.slots[slot];
        let recorders = &slot.recorders[..layout.chunks.len()];
        let d = &self.gpu.dev;
        let pixels =
            plan.graph.output_extent()[0] as usize * plan.graph.output_extent()[1] as usize * 4;
        let mut rows = vec![0; plan.steps.len()];
        for (row, step) in plan.steps.iter().enumerate() {
            rows[step.index] = row;
        }
        let mut passes = vec![];
        let mut clock_origin = None;
        let mut span = [0i64; 2];
        let period_ms = f64::from(self.gpu.limits.timestamp_period) * 1e-6;
        let aligned = self.gpu.common_clock || profile.physical_queues == 1;
        let query_count = 2 * plan.steps.len();
        let mut raw_queries = vec![[0_u64; 2]; query_count];
        if query_count > 0 {
            unsafe {
                d.get_query_pool_results(
                    slot.query_pool,
                    0,
                    query_count as u32,
                    bytemuck::cast_slice_mut(&mut raw_queries),
                    16,
                    vk::QueryResultFlags::_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )?;
                if raw_queries.iter().any(|entry| entry[1] == 0) {
                    d.get_query_pool_results(
                        slot.query_pool,
                        0,
                        query_count as u32,
                        bytemuck::cast_slice_mut(&mut raw_queries),
                        16,
                        vk::QueryResultFlags::_64
                            | vk::QueryResultFlags::WITH_AVAILABILITY
                            | vk::QueryResultFlags::WAIT,
                    )?;
                }
            }
        }
        let extent = plan.graph.output_extent();
        let format_bytes = |bytes: u64| -> String {
            if bytes >= 1024 * 1024 {
                format!("{:.2} MiB", bytes as f64 / (1024. * 1024.))
            } else if bytes >= 1024 {
                format!("{:.1} KiB", bytes as f64 / 1024.)
            } else {
                format!("{bytes} B")
            }
        };
        let describe_resource = |res: Resource| -> (&'static str, &'static str, String, u64) {
            let (_, storage) = &plan.graph.resources[res.0];
            let backing = if plan.residency.physical_pages.contains_key(&res)
                || plan.residency.upload_sources.contains_key(&res)
            {
                "Stream"
            } else if plan.residency.roots.contains(&res) {
                "Root"
            } else {
                match slot.resources.get(res.0) {
                    Some(Physical::Range(_)) => "Stream",
                    Some(Physical::SharedBuffer(_)) | Some(Physical::StaticBlas { .. }) => {
                        "Resident"
                    }
                    Some(Physical::Image(img, _)) if img.arena.is_some() => "Transient",
                    Some(Physical::Image(..)) => "Image",
                    Some(Physical::Acceleration(_))
                    | Some(Physical::PartitionedTlas(_))
                    | Some(Physical::Clusters(_)) => "Accel",
                    _ => "Frame",
                }
            };
            match storage {
                Storage::Buffer { bytes, .. } => {
                    let b = *bytes as u64;
                    ("Buf", backing, format_bytes(b), b)
                }
                Storage::Color => {
                    let b = u64::from(extent[0]) * u64::from(extent[1]) * 8;
                    (
                        "Vis",
                        backing,
                        format!("{}×{} RG32U", extent[0], extent[1]),
                        b,
                    )
                }
                Storage::Depth => {
                    let b = u64::from(extent[0]) * u64::from(extent[1]) * 4;
                    (
                        "Depth",
                        backing,
                        format!("{}×{} D32F", extent[0], extent[1]),
                        b,
                    )
                }
                Storage::Image(desc) => {
                    let b = u64::from(desc.extent[0])
                        * u64::from(desc.extent[1])
                        * desc.format.bytes_per_pixel();
                    (
                        "Img",
                        backing,
                        format!(
                            "{}×{} {}",
                            desc.extent[0],
                            desc.extent[1],
                            desc.format.short_name()
                        ),
                        b,
                    )
                }
                Storage::Acceleration(shape) => {
                    let bytes = match slot.resources.get(res.0) {
                        Some(Physical::Acceleration(a)) => {
                            a.allocations().map(|info| info.allocated_bytes).sum()
                        }
                        Some(Physical::PartitionedTlas(a)) => {
                            a.allocations().map(|info| info.allocated_bytes).sum()
                        }
                        Some(Physical::Clusters(a)) => {
                            a.allocations().map(|info| info.allocated_bytes).sum()
                        }
                        Some(Physical::StaticBlas { blas, .. }) => blas
                            .acceleration
                            .allocations()
                            .map(|info| info.allocated_bytes)
                            .sum(),
                        _ => 0,
                    };
                    match *shape {
                        AccelerationShape::Triangles { count, .. } => {
                            ("BLAS", backing, format!("{count} tris"), bytes)
                        }
                        AccelerationShape::Instances { count } => {
                            ("TLAS", backing, format!("{count} inst"), bytes)
                        }
                        AccelerationShape::PartitionedInstances {
                            count, partitions, ..
                        } => (
                            "PTLAS",
                            backing,
                            format!("{count} inst/{partitions}p"),
                            bytes,
                        ),
                        AccelerationShape::TriangleClusters { count, .. } => {
                            ("CLAS", backing, format!("{count} cls"), bytes)
                        }
                        AccelerationShape::TriangleClusterTemplates { count, .. } => {
                            ("CLASTpl", backing, format!("{count} tpl"), bytes)
                        }
                        AccelerationShape::InstantiatedClusters { count, .. } => {
                            ("InstCLAS", backing, format!("{count} cls"), bytes)
                        }
                        AccelerationShape::ClusterBottom {
                            count,
                            bottom_count,
                            ..
                        } => (
                            "CBLAS",
                            backing,
                            if bottom_count > 1 {
                                format!("{bottom_count}×CBLAS ({count} cls)")
                            } else {
                                format!("{count} cls")
                            },
                            bytes,
                        ),
                    }
                }
            }
        };
        let detailed_reports = detailed_reports_enabled();
        let mut resource_map = BTreeMap::<usize, ResourceReport>::new();
        for rank in 0..plan.steps.len() {
            let pair = [raw_queries[2 * rank][0], raw_queries[2 * rank + 1][0]];
            let step = &plan.steps[rank];
            let batch = &batches[rank];
            let interval = if aligned {
                let origin = *clock_origin.get_or_insert(pair[0]);
                let shift = 64 - self.gpu.timestamp_bits;
                let relative = |v: u64| ((v.wrapping_sub(origin) << shift) as i64) >> shift;
                span[0] = span[0].min(relative(pair[0]));
                span[1] = span[1].max(relative(pair[1]));
                Some([
                    relative(pair[0]) as f64 * period_ms,
                    relative(pair[1]) as f64 * period_ms,
                ])
            } else {
                None
            };
            let ticks =
                pair[1].wrapping_sub(pair[0]) & (u64::MAX >> (64 - self.gpu.timestamp_bits));
            let pass = &plan.graph.passes[step.index];
            let mut pass_resources = Vec::new();
            let barriers = if detailed_reports {
                let mut seen_res = BTreeMap::<usize, usize>::new();
                pass.op.for_each_use(|res, access| {
                    let (kind, backing, detail, bytes) = describe_resource(res);
                    let name = &plan.graph.resources[res.0].0;
                    let entry = resource_map.entry(res.0).or_insert_with(|| ResourceReport {
                        id: res.0,
                        name: name.clone(),
                        kind,
                        backing,
                        detail: detail.clone(),
                        bytes,
                        first_pass: rank,
                        last_pass: rank,
                        writers: Vec::new(),
                        readers: Vec::new(),
                    });
                    entry.first_pass = entry.first_pass.min(rank);
                    entry.last_pass = entry.last_pass.max(rank);
                    if access.writes() && entry.writers.last() != Some(&rank) {
                        entry.writers.push(rank);
                    }
                    if access.reads() && entry.readers.last() != Some(&rank) {
                        entry.readers.push(rank);
                    }
                    if let Some(&idx) = seen_res.get(&res.0) {
                        let prev: &mut PassResourceReport = &mut pass_resources[idx];
                        prev.reads |= access.reads();
                        prev.writes |= access.writes();
                        let label = format!("{access:?}");
                        if !prev.access.contains(&label) {
                            prev.access.push_str(" | ");
                            prev.access.push_str(&label);
                        }
                    } else {
                        seen_res.insert(res.0, pass_resources.len());
                        pass_resources.push(PassResourceReport {
                            id: res.0,
                            name: name.clone(),
                            kind,
                            detail,
                            access: format!("{access:?}"),
                            reads: access.reads(),
                            writes: access.writes(),
                        });
                    }
                });
                step.barriers
                    .iter()
                    .map(|b| format!("{} → {:?}", plan.graph.resources[b.resource.0].0, b.to))
                    .collect()
            } else {
                Vec::new()
            };
            passes.push(PassReport {
                batch: batch.clone(),
                interval,
                phase: pass.phase,
                queue: pass.queue,
                op: pass.op.kind_label(),
                name: pass.name.clone(),
                parents: step.parents.iter().map(|&i| rows[i]).collect(),
                barrier_count: step.barriers.len(),
                barriers,
                resources: pass_resources,
                ms: ticks as f64 * self.gpu.limits.timestamp_period as f64 * 1e-6,
            });
        }
        let resources: Vec<ResourceReport> = resource_map.into_values().collect();
        let mut counters = BTreeMap::new();
        if !plan.residency.upload_sources.is_empty() {
            let mut counts = [0u64; 3];
            #[cfg(lab_directstorage)]
            let mut source_batches = BTreeSet::new();
            for (upload, ticket) in plan.residency.upload_sources.values() {
                let index = if ticket.lease.failed() {
                    2
                } else if matches!(upload, crate::streaming::Upload::Host(_)) {
                    0
                } else {
                    1
                };
                counts[index] += 1;
                #[cfg(lab_directstorage)]
                if index == 1
                    && let crate::streaming::Upload::Direct(page) = upload
                {
                    source_batches.insert(Arc::as_ptr(&page.batch));
                }
            }
            #[cfg(lab_directstorage)]
            counters.insert(
                "stream DirectStorage source batches",
                source_batches.len() as u64,
            );
            for (label, n) in [
                "stream host uploads",
                "stream DirectStorage uploads",
                "stream deferred uploads",
            ]
            .into_iter()
            .zip(counts)
            {
                counters.insert(label, n);
            }
        }
        for pass in &plan.graph.passes {
            if let Op::Counters {
                buffer,
                first,
                ref labels,
            } = pass.op
            {
                let Physical::Buffer(b) = &mut slot.resources[buffer.0] else {
                    unreachable!()
                };
                b.mapped(|data| {
                    if first == 0
                        && let Some(feedback) = plan.residency.feedback.get(&buffer)
                    {
                        feedback.publish(data);
                    }
                    for (&name, word) in labels.iter().zip(data[first * 4..].chunks_exact(4)) {
                        *counters.entry(name).or_insert(0) +=
                            u64::from(u32::from_ne_bytes(word.try_into()?));
                    }
                    Ok(())
                })?;
            }
        }
        let mut memory = FrameMemory {
            managed,
            ..Default::default()
        };
        let mut account = |allocation: &AllocationInfo| {
            if allocation.device_local {
                memory.device_local_bytes += allocation.allocated_bytes;
            } else {
                memory.nonlocal_bytes += allocation.allocated_bytes;
            }
        };
        account(&slot.heap._buffer.allocation);
        let mut shared = BTreeSet::new();
        let mut shared_arenas = BTreeSet::new();
        #[cfg(lab_directstorage)]
        let mut external = BTreeSet::new();
        for r in &slot.resources {
            match r {
                #[cfg(lab_directstorage)]
                Physical::External(import) => {
                    if external.insert(import.buffer.as_raw()) {
                        account(&AllocationInfo {
                            allocated_bytes: import.capacity,
                            device_local: true,
                            ..Default::default()
                        });
                    }
                }
                Physical::Vacant => continue,
                Physical::Buffer(b) => account(&b.allocation),
                Physical::Range(range) => {
                    if shared.insert(range.buffer.address) {
                        account(&range.buffer.allocation);
                    }
                }
                Physical::SharedBuffer(b) => {
                    if shared.insert(b.address) {
                        account(&b.allocation);
                    }
                }
                Physical::Image(i, ..) => {
                    if let Some(arena) = &i.arena {
                        if shared_arenas.insert((arena.block.backing.memory.as_raw(), arena.offset))
                        {
                            let mut slice = arena.block.allocation.clone();
                            slice.allocated_bytes = arena.bytes;
                            slice.offset = arena.offset;
                            account(&slice);
                        }
                    } else {
                        account(&i.allocation);
                    }
                }
                Physical::Clusters(a) => a.allocations().for_each(&mut account),
                Physical::PartitionedTlas(a) => a.allocations().for_each(&mut account),
                Physical::StaticBlas { blas, .. } => {
                    if shared.insert(blas.acceleration.address) {
                        blas.acceleration.allocations().for_each(&mut account);
                    }
                }
                Physical::Acceleration(a) => a.allocations().for_each(&mut account),
            }
        }
        if let Some(r) = plan
            .telemetry
            .material_atlas
            .filter(|r| !plan.unused.contains(r))
        {
            let atlas = slot.resources[r.0].buffer();
            memory.atlas_buffer_bytes = plan.graph.resource_meta[r.0]
                .table
                .as_ref()
                .map_or(atlas.size, |t| t.bytes() as u64);
            memory.atlas = Some(atlas.allocation.clone());
        }
        let Physical::Buffer(buffer) = &mut slot.resources[output.0] else {
            unreachable!()
        };
        let mut events = vec![];
        let mut workers = BTreeSet::new();
        for (worker, start, end) in recordings {
            workers.insert(worker);
            events.extend([(start, 1i32), (end, -1)]);
        }
        events.sort_unstable();
        let mut active = 0;
        let mut peak = 0;
        for (_, delta) in events {
            active += delta;
            peak = peak.max(active);
        }
        let mut barriers = [0; 3];
        for r in recorders {
            for (total, n) in barriers.iter_mut().zip(r.barriers_count) {
                *total += n;
            }
        }
        let view = profile.view_id;
        let frame_number = self.frame_numbers.entry(view).or_insert(0);
        *frame_number += u64::from(presentation.is_none() || profile.wsi_binary_pairs != 0);
        let sequence = *frame_number;
        profile.rhi_ms = start.elapsed().as_secs_f64() * 1000.;
        profile.gpu_span_ms = aligned.then(|| (span[1] - span[0]) as f64 * period_ms);
        if let Some(ms) = profile.gpu_span_ms {
            for sink in plan.residency.feedback.values() {
                sink.report_gpu_ms(ms);
            }
        }
        for p in &mut passes {
            if let Some(interval) = &mut p.interval {
                for t in interval {
                    *t -= span[0] as f64 * period_ms;
                }
            }
        }
        let cost_sink = if profile.view_id == self.active_view {
            &mut self.timelines.cost_history
        } else {
            &mut self.parked_views.entry(profile.view_id).or_default().costs
        };
        cost_sink.observe(&passes);
        cost_sink.observe_submission(
            profile.physical_queues,
            profile.timeline_signals,
            profile.submit_ms,
        );
        profile.recording_workers = workers.len();
        profile.recording_chunks = recorders.len();
        profile.overlapping_recordings = peak as usize;
        profile.resource_count = plan.graph.resources.len().saturating_sub(plan.unused.len());
        profile.dependency_edges = plan.steps.iter().map(|s| s.parents.len()).sum();
        profile.resource_barriers = plan.steps.iter().map(|s| s.barriers.len()).sum();
        profile.barrier_calls = barriers[0];
        profile.memory_barriers = barriers[1];
        profile.image_barriers = barriers[2];
        let submits = profile.timeline_signals;
        let pixels = if plan.capture_output {
            let readback_start = Instant::now();
            let output_pixels = buffer.mapped(|p| Ok(p[..pixels].to_vec()))?;
            profile.output_readback_ms = readback_start.elapsed().as_secs_f64() * 1000.;
            output_pixels
        } else {
            vec![]
        };
        for (_, ticket) in plan.residency.upload_sources.values() {
            ticket.finish();
        }
        for r in plan
            .residency
            .physical_pages
            .keys()
            .chain(plan.residency.upload_sources.keys())
            .chain(&plan.residency.roots)
        {
            slot.resources[r.0] = Physical::Vacant;
            slot.invalidate_descriptor(r.0);
        }
        for i in 0..slot.resources.len() {
            if matches!(slot.resources[i], Physical::Range(_)) {
                slot.resources[i] = Physical::Vacant;
                slot.invalidate_descriptor(i);
            }
        }
        let completed = Instant::now();
        if let (Some(origin), Some(times)) = (plan.stamp.origin, profile.cpu_times_us.as_mut()) {
            times.retired = (completed - origin).as_micros() as u64;
        }
        profile.tick_to_completion_ms = plan
            .stamp
            .tick_started
            .map(|s| (completed - s).as_secs_f64() * 1000.);
        let first_profile = self
            .first_profile
            .entry(view)
            .or_insert_with(|| Arc::new(profile.clone()))
            .clone();
        if let Some(trace) = &mut self.live_trace
            && let (Some(times), Some(mode)) = (&profile.cpu_times_us, presentation)
        {
            trace.frame(&profile, times, plan.graph.output_extent(), mode);
        }
        Ok(Frame {
            first_profile,
            profile,
            sequence,
            completed,
            counters: Arc::new(counters),
            submissions: submits,
            presentation: presentation.map(|mode| format!("{mode:?}")),
            pixels,
            extent: plan.graph.output_extent(),
            passes,
            resources,
            gpu: self.gpu.name.clone(),
            memory,
        })
    }
}
