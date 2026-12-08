use super::*;
use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
use vulkanalia::vk::{
    ExtDescriptorHeapExtensionDeviceCommands, ExtMeshShaderExtensionDeviceCommands,
};

pub(super) struct RecordInput<'a> {
    pub(super) view_id: crate::rdg::ViewId,
    pub(super) plan: &'a Plan,
    pub(super) steps: &'a [Step],
    pub(super) base_rank: usize,
    pub(super) query_pool: vk::QueryPool,
    pub(super) res: &'a [Physical],
    pub(super) descriptor_slots: &'a [u32],
    pub(super) storage_slots: &'a [u32],
    pub(super) as_scratch_addrs: &'a HashMap<usize, u64>,
    pub(super) heap: &'a vk::BindHeapInfoEXT,
    pub(super) pipes: &'a HashMap<pipeline::PipelineKey, Arc<Pipeline>>,
    pub(super) image: Option<present::Acquired>,
}

pub(super) struct Recorder {
    pub(super) barriers_count: [usize; 3],
    pub(super) render_passes_recorded: usize,
    pub(super) gpu: Arc<Gpu>,
    pub(super) physical_queue: usize,
    stage_mask: vk::PipelineStageFlags2,
    pub(super) pool: vk::CommandPool,
    pub(super) cmd: vk::CommandBuffer,
}

#[derive(Default)]
struct RecordState {
    heap_bound: bool,
    bound_pipeline: [vk::Pipeline; 3],
    cluster_pipeline: Option<vk::Pipeline>,
}

impl RecordState {
    fn reset(&mut self) {
        self.heap_bound = false;
        self.bound_pipeline = [vk::Pipeline::null(); 3];
    }
}

impl Recorder {
    pub(super) fn new_for_queue(g: &Arc<Gpu>, physical_queue: usize) -> Result<Self> {
        let q = physical_queue.min(g.queue_family_for_queue.len().saturating_sub(1));
        let family = g.queue_family_for_queue[q];
        let stage_mask = g.queue_stage_masks[q];
        unsafe {
            let pool = g.dev.create_command_pool(
                &vk::CommandPoolCreateInfo::builder().queue_family_index(family),
                None,
            )?;
            let mut r = Self {
                barriers_count: [0; 3],
                render_passes_recorded: 0,
                gpu: g.clone(),
                physical_queue: q,
                stage_mask,
                pool,
                cmd: vk::CommandBuffer::null(),
            };
            r.cmd = g.dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::builder()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            Ok(r)
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        unsafe { self.gpu.dev.destroy_command_pool(self.pool, None) }
    }
}
pub(super) fn scope(a: Access) -> (S, A, L) {
    use Access::*;
    match a {
        Indirect => (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ, L::UNDEFINED),
        Vertex => (S::VERTEX_SHADER, A::SHADER_STORAGE_READ, L::UNDEFINED),
        Task => (S::TASK_SHADER_EXT, A::SHADER_STORAGE_READ, L::UNDEFINED),
        Mesh => (S::MESH_SHADER_EXT, A::SHADER_STORAGE_READ, L::UNDEFINED),
        MeshFragment => (
            S::MESH_SHADER_EXT | S::FRAGMENT_SHADER,
            A::SHADER_STORAGE_READ,
            L::UNDEFINED,
        ),
        Fragment => (S::FRAGMENT_SHADER, A::SHADER_STORAGE_READ, L::UNDEFINED),
        FragmentSample => (
            S::FRAGMENT_SHADER,
            A::SHADER_SAMPLED_READ,
            L::SHADER_READ_ONLY_OPTIMAL,
        ),
        ComputeRead => (S::COMPUTE_SHADER, A::SHADER_STORAGE_READ, L::UNDEFINED),
        ComputeSample => (
            S::COMPUTE_SHADER,
            A::SHADER_SAMPLED_READ,
            L::SHADER_READ_ONLY_OPTIMAL,
        ),
        ComputeWrite | ComputeDisjointWrite => {
            (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE, L::UNDEFINED)
        }
        ComputeImageWrite => (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE, L::GENERAL),
        ComputeImageReadWrite => (
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
            L::GENERAL,
        ),
        SdkImageRead => (S::ALL_COMMANDS, A::MEMORY_READ, L::GENERAL),
        SdkImageWrite => (S::ALL_COMMANDS, A::MEMORY_WRITE, L::GENERAL),
        ComputeWriteThenRead | ComputeReadWrite => (
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
            L::UNDEFINED,
        ),
        ColorClear | ColorLoad => (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE | A::COLOR_ATTACHMENT_READ,
            L::COLOR_ATTACHMENT_OPTIMAL,
        ),
        DepthClear | DepthLoad => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        ),
        CopySrc => (S::COPY, A::TRANSFER_READ, L::TRANSFER_SRC_OPTIMAL),
        CopyDst => (S::COPY, A::TRANSFER_WRITE, L::TRANSFER_DST_OPTIMAL),
        HostRead => (S::HOST, A::HOST_READ, L::UNDEFINED),
        ClusterBuildInput => (
            S::ACCELERATION_STRUCTURE_BUILD_KHR,
            A::INDIRECT_COMMAND_READ | A::SHADER_READ | A::ACCELERATION_STRUCTURE_READ_KHR,
            L::UNDEFINED,
        ),
        ClusterBuildOutput => (
            S::ACCELERATION_STRUCTURE_BUILD_KHR,
            A::ACCELERATION_STRUCTURE_WRITE_KHR | A::SHADER_STORAGE_WRITE,
            L::UNDEFINED,
        ),
        AccelerationInput => (
            S::ACCELERATION_STRUCTURE_BUILD_KHR,
            A::SHADER_READ,
            L::UNDEFINED,
        ),
        AccelerationRead => (
            S::ACCELERATION_STRUCTURE_BUILD_KHR,
            A::ACCELERATION_STRUCTURE_READ_KHR,
            L::UNDEFINED,
        ),
        AccelerationWrite => (
            S::ACCELERATION_STRUCTURE_BUILD_KHR,
            A::ACCELERATION_STRUCTURE_WRITE_KHR,
            L::UNDEFINED,
        ),
        ComputeAcceleration => (
            S::COMPUTE_SHADER,
            A::ACCELERATION_STRUCTURE_READ_KHR,
            L::UNDEFINED,
        ),
        RayAcceleration => (
            S::RAY_TRACING_SHADER_KHR,
            A::ACCELERATION_STRUCTURE_READ_KHR,
            L::UNDEFINED,
        ),
        RayRead => (
            S::RAY_TRACING_SHADER_KHR,
            A::SHADER_STORAGE_READ,
            L::UNDEFINED,
        ),
        RayReadWrite => (
            S::RAY_TRACING_SHADER_KHR,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
            L::UNDEFINED,
        ),
        RayWrite => (
            S::RAY_TRACING_SHADER_KHR,
            A::SHADER_STORAGE_WRITE,
            L::UNDEFINED,
        ),
    }
}
struct RecordContext<'a> {
    view_id: crate::rdg::ViewId,
    plan: &'a Plan,
    res: &'a [Physical],
    descriptor_slots: &'a [u32],
    storage_slots: &'a [u32],
    as_scratch_addrs: &'a HashMap<usize, u64>,
    heap: &'a vk::BindHeapInfoEXT,
    pipes: &'a HashMap<pipeline::PipelineKey, Arc<Pipeline>>,
    image: Option<present::Acquired>,
}

impl Recorder {
    unsafe fn barriers(&mut self, plan: &Plan, step: &Step, res: &[Physical]) {
        let graph = &plan.graph;
        let mut images = vec![];
        let mut memory = vk::MemoryBarrier2::default();
        let pass = &graph.passes[step.index];
        let count = self.gpu.queues.len().min(plan.queue_limit);
        let queue = queues::physical_queue(pass.queue, count);
        // Submission order alone does not establish an execution dependency.
        if pass
            .after
            .iter()
            .any(|&id| queues::physical_queue(graph.passes[id].queue, count) == queue)
        {
            memory.src_stage_mask = S::ALL_COMMANDS;
            memory.dst_stage_mask = S::ALL_COMMANDS;
        }
        for b in &step.barriers {
            let (mut src, mut access, mut old) = (S::empty(), A::empty(), L::UNDEFINED);
            for a in b.from {
                let (s, m, l) = scope(a);
                let supported = s & self.stage_mask;
                if !supported.is_empty() {
                    src |= supported;
                    // Only retain access flags when all stages for this access are supported on
                    // this queue family; cross-family writes are already made visible by the
                    // timeline semaphore wait preceding this batch.
                    if supported == s {
                        access |= m;
                    }
                }
                if !b.discard && l != L::UNDEFINED {
                    old = l;
                }
            }
            let (dst_raw, next, layout) = scope(b.to);
            let dst = dst_raw & self.stage_mask;
            let dst = if dst.is_empty() { S::ALL_COMMANDS } else { dst };
            if b.from.is_empty()
                && matches!(&pass.op,Op::UploadAtlas{image,preserve:true,..} if *image==b.resource)
            {
                // This exact physical image was last sampled by the already retired slot.
                old = L::SHADER_READ_ONLY_OPTIMAL;
            }
            match &res[b.resource.0] {
                Physical::Image(i, ..) => {
                    let mut subrange = i.range;
                    if b.subresource != ImageSubresource::ALL
                        && let Some(desc) = graph.image_desc(b.resource)
                    {
                        let resolved = b.subresource.resolve(desc);
                        subrange.base_mip_level = resolved.base_mip;
                        subrange.level_count = resolved.mip_count;
                        subrange.base_array_layer = resolved.base_layer;
                        subrange.layer_count = resolved.layer_count;
                    }
                    images.push(
                        vk::ImageMemoryBarrier2::builder()
                            // Cross-queue waits target the consuming stage. Chain that wait
                            // into the layout transition itself, including read-to-read moves.
                            .src_stage_mask(if old != L::UNDEFINED && old != layout {
                                src | dst
                            } else {
                                src
                            })
                            .src_access_mask(access)
                            .dst_stage_mask(dst)
                            .dst_access_mask(next)
                            .old_layout(old)
                            .new_layout(layout)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(i.raw)
                            .subresource_range(subrange)
                            .build(),
                    );
                }
                Physical::Buffer(_)
                | Physical::SharedBuffer(_)
                | Physical::Range(_)
                | Physical::StaticBlas { .. }
                | Physical::Acceleration(_)
                | Physical::PartitionedTlas(_)
                | Physical::Clusters(_)
                    if !src.is_empty() =>
                {
                    memory.src_stage_mask |= src;
                    memory.dst_stage_mask |= dst;
                    // A read followed by a write only needs execution order. Make only
                    // prior writes available, including writes inherited from an alias.
                    if b.from.any_write() {
                        memory.src_access_mask |= access
                            & (A::HOST_WRITE
                                | A::SHADER_STORAGE_WRITE
                                | A::TRANSFER_WRITE
                                | A::ACCELERATION_STRUCTURE_WRITE_KHR
                                | A::MEMORY_WRITE);
                        memory.dst_access_mask |= next;
                    }
                }
                _ => (),
            }
        }
        let mem = if memory.src_stage_mask.is_empty() {
            &[][..]
        } else {
            std::slice::from_ref(&memory)
        };
        self.barriers_count[0] += usize::from(!mem.is_empty() || !images.is_empty());
        self.barriers_count[1] += mem.len();
        self.barriers_count[2] += images.len();
        if !mem.is_empty() || !images.is_empty() {
            self.gpu.dev.cmd_pipeline_barrier2(
                self.cmd,
                &vk::DependencyInfo::builder()
                    .memory_barriers(mem)
                    .image_memory_barriers(&images),
            );
        }
    }
    pub(super) unsafe fn record(&mut self, input: RecordInput<'_>) -> Result<()> {
        let RecordInput {
            view_id,
            plan,
            steps,
            base_rank,
            query_pool,
            res,
            descriptor_slots,
            storage_slots,
            as_scratch_addrs,
            heap,
            pipes,
            image,
        } = input;
        let cmd = self.cmd;
        let gpu = self.gpu.clone();
        let d = &gpu.dev;
        d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::builder()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        self.barriers_count = [0; 3];
        self.render_passes_recorded = 0;
        let cx = RecordContext {
            view_id,
            plan,
            res,
            descriptor_slots,
            storage_slots,
            as_scratch_addrs,
            heap,
            pipes,
            image,
        };
        let mut state = RecordState {
            heap_bound: false,
            bound_pipeline: [vk::Pipeline::null(); 3],
            cluster_pipeline: pipes
                .iter()
                .find(|((shader, _, _), _)| shader.supports_clusters())
                .map(|(_, pipe)| pipe.1),
        };
        let queue_count = self.gpu.queues.len().min(plan.queue_limit);
        let mut offset = 0;
        while offset < steps.len() {
            if let Op::Draw { color, depth, .. } = plan.graph.passes[steps[offset].index].op {
                let mut end = offset + 1;
                while end < steps.len() {
                    let next = &steps[end];
                    let pass = &plan.graph.passes[next.index];
                    let q = queues::physical_queue(pass.queue, queue_count);
                    let intra_after = pass.after.iter().any(|&id| {
                        queues::physical_queue(plan.graph.passes[id].queue, queue_count) == q
                    });
                    let only_same_attachment_barriers = next.barriers.iter().all(|b| {
                        (b.resource == color
                            && b.to == Access::ColorLoad
                            && b.from
                                .iter()
                                .all(|a| matches!(a, Access::ColorClear | Access::ColorLoad)))
                            || (b.resource == depth
                                && b.to == Access::DepthLoad
                                && b.from
                                    .iter()
                                    .all(|a| matches!(a, Access::DepthClear | Access::DepthLoad)))
                    });
                    if matches!(
                        pass.op,
                        Op::Draw {
                            color: c2,
                            depth: d2,
                            clear: false,
                            ..
                        } if c2 == color && d2 == depth
                    ) && only_same_attachment_barriers
                        && !intra_after
                    {
                        end += 1;
                    } else {
                        break;
                    }
                }
                self.record_draw_batch(
                    &cx,
                    &mut state,
                    &steps[offset..end],
                    query_pool,
                    base_rank + offset,
                )?;
                offset = end;
            } else {
                self.record_step(
                    &cx,
                    &mut state,
                    &steps[offset],
                    query_pool,
                    base_rank + offset,
                )?;
                offset += 1;
            }
        }
        d.end_command_buffer(cmd)?;
        Ok(())
    }

    unsafe fn bind_program(
        &self,
        cx: &RecordContext<'_>,
        state: &mut RecordState,
        pass: &Pass,
        p: &Dispatch,
    ) {
        let d = &self.gpu.dev;
        let cmd = self.cmd;
        let (point, slot_idx) = match p.shader {
            Shader::Mesh(..) | Shader::TaskMesh(..) | Shader::VertexFragment(..) => {
                (vk::PipelineBindPoint::GRAPHICS, 0)
            }
            Shader::RayTracing(..) | Shader::ClusterShadows(..) | Shader::ClusterRays(..) => {
                (vk::PipelineBindPoint::RAY_TRACING_KHR, 2)
            }
            _ => (vk::PipelineBindPoint::COMPUTE, 1),
        };
        let key = pipeline::pass_pipeline_key(&cx.plan.graph, pass).unwrap();
        let pipe = cx.pipes[&key].1;
        if state.bound_pipeline[slot_idx] != pipe {
            d.cmd_bind_pipeline(cmd, point, pipe);
            state.bound_pipeline[slot_idx] = pipe;
        }
        if !state.heap_bound {
            d.cmd_bind_resource_heap_ext(cmd, cx.heap);
            state.heap_bound = true;
        }
        let ray_addr = match pass.op {
            Op::TraceRays { tlas, .. } | Op::RayQuery { tlas, .. } => Some(match &cx.res[tlas.0] {
                Physical::Acceleration(tlas) => tlas.address,
                Physical::PartitionedTlas(ptlas) => ptlas.address,
                _ => unreachable!(),
            }),
            _ => None,
        };
        let total = p.bindings.len() * 4 + p.push.len() + if ray_addr.is_some() { 8 } else { 0 };
        if total == 0 {
            return;
        }
        let mut stack = [0u8; 256];
        let mut overflow = Vec::new();
        let buf: &mut [u8] = if total <= stack.len() {
            &mut stack[..total]
        } else {
            overflow.resize(total, 0);
            &mut overflow
        };
        let mut cursor = 0usize;
        for &(r, access) in &p.bindings {
            let slot = if access.is_storage_image() {
                cx.storage_slots[r.0]
            } else {
                cx.descriptor_slots[r.0]
            };
            debug_assert_ne!(
                slot,
                u32::MAX,
                "bound resource missing descriptor heap slot"
            );
            buf[cursor..cursor + 4].copy_from_slice(&slot.to_ne_bytes());
            cursor += 4;
        }
        if !p.push.is_empty() {
            buf[cursor..cursor + p.push.len()].copy_from_slice(&p.push);
            cursor += p.push.len();
        }
        if let Some(addr) = ray_addr {
            buf[cursor..cursor + 8].copy_from_slice(&addr.to_ne_bytes());
        }
        d.cmd_push_data_ext(
            cmd,
            &vk::PushDataInfoEXT {
                data: vk::HostAddressRangeConstEXT {
                    address: buf.as_ptr().cast(),
                    size: total,
                },
                ..Default::default()
            },
        );
    }

    /// Batch consecutive compatible `Op::Draw` steps sharing `(color, depth)` targets into a single
    /// `vkCmdBeginRendering` / `vkCmdEndRendering` render pass.
    unsafe fn record_draw_batch(
        &mut self,
        cx: &RecordContext<'_>,
        state: &mut RecordState,
        batch: &[Step],
        query_pool: vk::QueryPool,
        base_rank: usize,
    ) -> Result<()> {
        let first_step = &batch[0];
        let first_pass = &cx.plan.graph.passes[first_step.index];
        let Op::Draw {
            color,
            depth,
            clear,
            ..
        } = first_pass.op
        else {
            unreachable!()
        };
        let gpu = self.gpu.clone();
        let d = &gpu.dev;
        let cmd = self.cmd;
        self.barriers(cx.plan, first_step, cx.res);
        let color_desc = cx.plan.graph.image_desc(color).unwrap();
        let [width, height] = color_desc.extent;
        let load = if clear {
            vk::AttachmentLoadOp::CLEAR
        } else {
            vk::AttachmentLoadOp::LOAD
        };
        let clear_color = match color_desc.format {
            ImageFormat::Visibility => vk::ClearColorValue { uint32: [0; 4] },
            _ => vk::ClearColorValue { float32: [0.0; 4] },
        };
        let colors = [vk::RenderingAttachmentInfo::builder()
            .image_view(cx.res[color.0].attachment_view())
            .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(load)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: clear_color })
            .build()];
        let z = vk::RenderingAttachmentInfo::builder()
            .image_view(cx.res[depth.0].attachment_view())
            .image_layout(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(load)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.,
                    stencil: 0,
                },
            });
        let rect = vk::Rect2D {
            extent: vk::Extent2D { width, height },
            ..Default::default()
        };
        d.cmd_begin_rendering(
            cmd,
            &vk::RenderingInfo::builder()
                .render_area(rect)
                .layer_count(1)
                .color_attachments(&colors)
                .depth_attachment(&z),
        );
        self.render_passes_recorded += 1;
        d.cmd_set_viewport(
            cmd,
            0,
            &[vk::Viewport {
                width: width as f32,
                height: height as f32,
                max_depth: 1.,
                ..Default::default()
            }],
        );
        d.cmd_set_scissor(cmd, 0, &[rect]);
        for (i, step) in batch.iter().enumerate() {
            let rank = base_rank + i;
            let pass = &cx.plan.graph.passes[step.index];
            d.cmd_write_timestamp2(cmd, S::TOP_OF_PIPE, query_pool, 2 * rank as u32);
            if gpu.checkpoints {
                use vulkanalia::vk::NvDeviceDiagnosticCheckpointsExtensionDeviceCommands;
                d.cmd_set_checkpoint_nv(cmd, pass.name.as_ptr().cast());
            }
            let Op::Draw {
                ref program, count, ..
            } = pass.op
            else {
                unreachable!()
            };
            self.bind_program(cx, state, pass, program);
            match count {
                DrawCount::Vertices {
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                } => d.cmd_draw(cmd, vertices, instances, first_vertex, first_instance),
                DrawCount::Mesh([x, y, z]) => d.cmd_draw_mesh_tasks_ext(cmd, x, y, z),
                DrawCount::MeshIndirect { args, offset } => d.cmd_draw_mesh_tasks_indirect_ext(
                    cmd,
                    cx.res[args.0].buffer().raw,
                    cx.res[args.0].buffer_offset() + offset,
                    1,
                    12,
                ),
            }
            d.cmd_write_timestamp2(cmd, S::BOTTOM_OF_PIPE, query_pool, 2 * rank as u32 + 1);
        }
        d.cmd_end_rendering(cmd);
        Ok(())
    }

    unsafe fn record_step(
        &mut self,
        cx: &RecordContext<'_>,
        state: &mut RecordState,
        step: &Step,
        query_pool: vk::QueryPool,
        rank: usize,
    ) -> Result<()> {
        let RecordContext {
            plan,
            res,
            as_scratch_addrs,
            pipes,
            image,
            ..
        } = *cx;
        let gpu = self.gpu.clone();
        let d = &gpu.dev;
        let cmd = self.cmd;
        d.cmd_write_timestamp2(cmd, S::TOP_OF_PIPE, query_pool, 2 * rank as u32);
        if gpu.checkpoints {
            use vulkanalia::vk::NvDeviceDiagnosticCheckpointsExtensionDeviceCommands;
            d.cmd_set_checkpoint_nv(cmd, plan.graph.passes[step.index].name.as_ptr().cast());
        }
        self.barriers(plan, step, res);
        let pass = &plan.graph.passes[step.index];
        let op = &pass.op;
        if let Some(p) = op.program() {
            self.bind_program(cx, state, pass, p);
        }
        let bind_cluster_pipe = |state: &mut RecordState| {
            if let Some(pipe) = state.cluster_pipeline
                && state.bound_pipeline[2] != pipe
            {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::RAY_TRACING_KHR, pipe);
                state.bound_pipeline[2] = pipe;
            }
        };
        match *op {
            Op::Draw { .. } => unreachable!("Op::Draw handled by record_draw_batch"),
            Op::RayQuery {
                groups: [x, y, z], ..
            }
            | Op::Compute {
                groups: [x, y, z], ..
            } => d.cmd_dispatch(cmd, x, y, z),
            Op::ComputeIndirect { args, offset, .. } => d.cmd_dispatch_indirect(
                cmd,
                res[args.0].buffer().raw,
                res[args.0].buffer_offset() + offset,
            ),
            Op::BuildClusters {
                records,
                count,
                addresses,
                output,
                ..
            }
            | Op::InstantiateClusters {
                records,
                count,
                addresses,
                output,
                ..
            } => {
                let Physical::Clusters(allocation) = &res[output.0] else {
                    unreachable!()
                };
                bind_cluster_pipe(state);
                let Storage::Acceleration(active_shape) = plan.graph.resources[output.0].1 else {
                    unreachable!()
                };
                let scratch_addr = as_scratch_addrs.get(&output.0).copied().unwrap_or(0);
                allocation.record(
                    &gpu,
                    cmd,
                    clusters::RecordArgs {
                        active_shape,
                        inputs: res[records.0].address(),
                        count: res[count.0].address(),
                        addresses: res[addresses.0].address(),
                        scratch_address: scratch_addr,
                    },
                );
            }
            Op::MoveClusters {
                records,
                count,
                addresses,
                output,
                ..
            } => {
                let Physical::Clusters(allocation) = &res[output.0] else {
                    unreachable!()
                };
                bind_cluster_pipe(state);
                let Storage::Acceleration(active_shape) = plan.graph.resources[output.0].1 else {
                    unreachable!()
                };
                let scratch_addr = as_scratch_addrs.get(&output.0).copied().unwrap_or(0);
                allocation.record_move(
                    &gpu,
                    cmd,
                    clusters::RecordArgs {
                        active_shape,
                        inputs: res[records.0].address(),
                        count: res[count.0].address(),
                        addresses: res[addresses.0].address(),
                        scratch_address: scratch_addr,
                    },
                );
            }
            Op::BuildClusterBottom {
                record: records,
                count,
                output,
                ..
            } => {
                let Physical::Clusters(allocation) = &res[output.0] else {
                    unreachable!()
                };
                bind_cluster_pipe(state);
                let Storage::Acceleration(active_shape) = plan.graph.resources[output.0].1 else {
                    unreachable!()
                };
                let scratch_addr = as_scratch_addrs.get(&output.0).copied().unwrap_or(0);
                allocation.record(
                    &gpu,
                    cmd,
                    clusters::RecordArgs {
                        active_shape,
                        inputs: res[records.0].address(),
                        count: count.map_or(0, |c| res[c.0].address()),
                        addresses: 0,
                        scratch_address: scratch_addr,
                    },
                );
            }
            Op::BuildBlas { ref builds } => {
                let mut pending = Vec::with_capacity(builds.len());
                for b in builds {
                    let (acceleration, build, scratch_addr) = match &res[b.output.0] {
                        Physical::StaticBlas { blas, needs_build } => (
                            &blas.acceleration,
                            *needs_build,
                            as_scratch_addrs.get(&b.output.0).copied().unwrap_or(0),
                        ),
                        Physical::Acceleration(a) => (
                            a.as_ref(),
                            a.needs_build,
                            as_scratch_addrs.get(&b.output.0).copied().unwrap_or(0),
                        ),
                        _ => unreachable!(),
                    };
                    if build {
                        pending.push((
                            acceleration,
                            res[b.vertices.0].address() + b.vertex_offset,
                            res[b.indices.0].address(),
                            scratch_addr,
                        ));
                    }
                }
                if !pending.is_empty() {
                    ray::Acceleration::record(&self.gpu, cmd, &pending);
                }
            }
            Op::BuildTlas { output, .. } => {
                let scratch_addr = as_scratch_addrs.get(&output.0).copied().unwrap_or(0);
                match &res[output.0] {
                    Physical::Acceleration(acceleration) => {
                        if acceleration.needs_build {
                            ray::Acceleration::record(
                                &self.gpu,
                                cmd,
                                &[(
                                    acceleration.as_ref(),
                                    acceleration.instance_address(),
                                    0,
                                    scratch_addr,
                                )],
                            );
                        }
                    }
                    Physical::PartitionedTlas(ptlas) => {
                        ptlas.record(&self.gpu, cmd, scratch_addr);
                    }
                    _ => unreachable!(),
                }
            }
            Op::TraceRays {
                ref program,
                extent,
                ..
            } => {
                pipes[&(program.shader, program.bindings.len(), None)]
                    .2
                    .as_ref()
                    .unwrap()
                    .trace(d, cmd, extent);
            }
            Op::CopyImportedBuffers { ref copies } => {
                #[cfg(lab_directstorage)]
                let mut acquires = Vec::new();
                #[cfg(lab_directstorage)]
                let mut releases = Vec::new();
                let mut grouped: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
                for copy in copies {
                    if matches!(res[copy.src.0], Physical::Vacant)
                        || matches!(res[copy.dst.0], Physical::Vacant)
                    {
                        continue;
                    }
                    let (source, offset) = match &res[copy.src.0] {
                        #[cfg(lab_directstorage)]
                        Physical::External(import) => {
                            acquires.push(
                                vk::BufferMemoryBarrier2::builder()
                                    .src_stage_mask(S::NONE)
                                    .dst_stage_mask(S::COPY)
                                    .dst_access_mask(A::TRANSFER_READ)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                                    .dst_queue_family_index(
                                        self.gpu.queue_family_for_queue[self.physical_queue],
                                    )
                                    .buffer(import.buffer)
                                    .offset(import.offset)
                                    .size(copy.bytes as u64)
                                    .build(),
                            );
                            releases.push(
                                vk::BufferMemoryBarrier2::builder()
                                    .src_stage_mask(S::COPY)
                                    .src_access_mask(A::TRANSFER_READ)
                                    .dst_stage_mask(S::NONE)
                                    .src_queue_family_index(
                                        self.gpu.queue_family_for_queue[self.physical_queue],
                                    )
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                                    .buffer(import.buffer)
                                    .offset(import.offset)
                                    .size(copy.bytes as u64)
                                    .build(),
                            );
                            (import.buffer, import.offset)
                        }
                        source => (source.buffer().raw, source.buffer_offset()),
                    };
                    let dst_buf = res[copy.dst.0].buffer().raw;
                    let region = vk::BufferCopy::builder()
                        .src_offset(offset)
                        .dst_offset(res[copy.dst.0].buffer_offset())
                        .size(copy.bytes as u64)
                        .build();
                    if let Some((_, _, regions)) = grouped
                        .iter_mut()
                        .find(|(s, dst, _)| *s == source && *dst == dst_buf)
                    {
                        regions.push(region);
                    } else {
                        grouped.push((source, dst_buf, vec![region]));
                    }
                }
                #[cfg(lab_directstorage)]
                if !acquires.is_empty() {
                    d.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::builder().buffer_memory_barriers(&acquires),
                    );
                }
                for (source, dst_buf, regions) in &grouped {
                    d.cmd_copy_buffer(cmd, *source, *dst_buf, regions);
                }
                #[cfg(lab_directstorage)]
                if !releases.is_empty() {
                    // The storage worker may reuse these slabs after the last Vulkan frame releases them.
                    d.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::builder().buffer_memory_barriers(&releases),
                    );
                }
            }
            Op::UploadAtlas {
                image, ref spans, ..
            } => {
                let layers = vk::ImageSubresourceLayers::builder()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1);
                for span in spans.iter() {
                    let rect = vk::BufferImageCopy::builder()
                        .buffer_offset(res[span.source.0].buffer_offset() + span.byte_offset)
                        .image_subresource(*layers)
                        .image_offset(vk::Offset3D {
                            x: span.origin[0] as i32,
                            y: span.origin[1] as i32,
                            z: 0,
                        })
                        .image_extent(vk::Extent3D {
                            width: span.extent[0],
                            height: span.extent[1],
                            depth: 1,
                        })
                        .build();
                    d.cmd_copy_buffer_to_image(
                        cmd,
                        res[span.source.0].buffer().raw,
                        res[image.0].image().raw,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[rect],
                    );
                }
            }
            Op::ReadPixels { image, buffer } | Op::WritePixels { image, buffer } => {
                let desc = plan.graph.image_desc(image).unwrap();
                let [width, height] = desc.extent;
                let (raw_image, sub_range) = res[image.0].image_copy_target();
                let base_offset = res[buffer.0].buffer_offset();
                let raw_buffer = res[buffer.0].buffer().raw;
                if matches!(op, Op::ReadPixels { .. }) {
                    let layers = vk::ImageSubresourceLayers::builder()
                        .aspect_mask(sub_range.aspect_mask)
                        .mip_level(sub_range.base_mip_level)
                        .base_array_layer(sub_range.base_array_layer)
                        .layer_count(1);
                    let region = vk::BufferImageCopy::builder()
                        .buffer_offset(base_offset)
                        .image_subresource(*layers)
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        })
                        .build();
                    d.cmd_copy_image_to_buffer(
                        cmd,
                        raw_image,
                        L::TRANSFER_SRC_OPTIMAL,
                        raw_buffer,
                        &[region],
                    );
                } else {
                    let bpp = desc.format.bytes_per_pixel();
                    let layer_count = desc.array_layers.max(1);
                    let mip_levels = desc.mip_levels.max(1);
                    let mut regions = Vec::with_capacity(mip_levels as usize);
                    let mut offset = base_offset;
                    for mip in 0..mip_levels {
                        let w = (width >> mip).max(1);
                        let h = (height >> mip).max(1);
                        let layers = vk::ImageSubresourceLayers::builder()
                            .aspect_mask(sub_range.aspect_mask)
                            .mip_level(sub_range.base_mip_level + mip)
                            .base_array_layer(sub_range.base_array_layer)
                            .layer_count(layer_count);
                        regions.push(
                            vk::BufferImageCopy::builder()
                                .buffer_offset(offset)
                                .image_subresource(*layers)
                                .image_extent(vk::Extent3D {
                                    width: w,
                                    height: h,
                                    depth: 1,
                                })
                                .build(),
                        );
                        offset += u64::from(w) * u64::from(h) * u64::from(layer_count) * bpp;
                    }
                    d.cmd_copy_buffer_to_image(
                        cmd,
                        raw_buffer,
                        raw_image,
                        L::TRANSFER_DST_OPTIMAL,
                        &regions,
                    );
                }
            }
            Op::Dlss(dlss) => {
                // Vendor temporal intermediates are private to the SDK and reused
                // across dispatches on this same physical queue.
                let memory = [vk::MemoryBarrier2::builder()
                    .src_stage_mask(S::ALL_COMMANDS)
                    .src_access_mask(A::MEMORY_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                    .build()];
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::builder().memory_barriers(&memory),
                );
                self.barriers_count[0] += 1;
                self.barriers_count[1] += 1;
                let images = [
                    dlss.color,
                    dlss.depth,
                    dlss.motion,
                    dlss.bias_mask,
                    dlss.output,
                ]
                .map(|r| (res[r.0].image(), plan.graph.image_desc(r).unwrap()));
                self.gpu
                    .ngx
                    .as_ref()
                    .context("DLSS unavailable")?
                    .evaluate(cx.view_id, cmd, images, dlss)?;
                // NGX binds its own pipelines and descriptor state on `cmd`.
                state.reset();
            }
            Op::Present(r) => {
                if let Some(frame) = image {
                    frame.copy(
                        d,
                        cmd,
                        res[r.0].buffer().raw,
                        res[r.0].buffer_offset(),
                        plan.graph.output_extent(),
                    );
                }
            }
            Op::HostRead(_) | Op::ExportBuffer(_) | Op::Counters { .. } => (),
        }
        d.cmd_write_timestamp2(cmd, S::BOTTOM_OF_PIPE, query_pool, 2 * rank as u32 + 1);
        Ok(())
    }
}
