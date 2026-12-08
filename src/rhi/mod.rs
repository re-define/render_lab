//! RHI-owned queues, independently recorded command pools and timeline-retired frame resources.
#![allow(unsafe_op_in_unsafe_fn)]
mod allocator;
mod backend;
mod clusters;
mod device;
#[cfg(lab_directstorage)]
mod directstorage;
mod driver_profile;
mod execution;
mod frame;
mod heap;
mod live_trace;
mod memory;
mod ngx;
mod pipeline;
mod pipeline_cache;
mod prepare;
mod present;
mod ptlas;
mod purposes;
mod queues;
mod ray;
mod record;
mod retire;
mod ring_staging;
mod slot;
mod stream_pool;
mod streaming;
pub mod timeline;
mod transient;
#[cfg(test)]
mod transient_buffer_tests;
mod transient_heap;

pub use crate::rdg::{PipelineWarmup, PostProcessState};
pub use backend::{NullRhiBackend, RhiBackend};
pub use device::QueueFamilies;
pub use execution::{FrameResidency, FrameSubmission};
pub use frame::{
    AllocationInfo, Frame, FrameCounters, FrameMemory, FrameProfile, PassReport,
    PassResourceReport, ResourcePreparationProfile, ResourceReport,
};
use heap::Heap;
#[cfg(test)]
use heap::HeapBinding;
use memory::Class;
pub use memory::{AllocationActivity, ManagedMemory, MemoryBreakdown};
use pipeline::Pipeline;
pub use pipeline::PipelineLibrary;
use prepare::{ResidentBuffer, ResidentKey};
pub use present::WindowHandle;
use purposes::Purpose;
pub use purposes::PurposeMemory;
use record::Recorder;
use slot::FrameSlot;

use crate::rdg::*;
use anyhow::{Context, Result, ensure};
use device::{Buffer, Gpu, Image};
use rayon::prelude::*;
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    sync::{Arc, Weak},
    time::Instant,
};
use vulkanalia::prelude::v1_4::*;

enum Physical {
    #[cfg(lab_directstorage)]
    External(directstorage::Imported),
    Vacant,
    Buffer(Buffer),
    SharedBuffer(Arc<Buffer>),
    Range(Arc<stream_pool::BufferRange>),
    Image(Image, ImageDesc),
    Acceleration(Box<ray::Acceleration>),
    PartitionedTlas(Box<ptlas::PartitionedTlas>),
    StaticBlas {
        blas: Arc<ray::StaticBlas>,
        needs_build: bool,
    },
    Clusters(Box<clusters::Allocation>),
}

impl Physical {
    fn image(&self) -> &Image {
        match self {
            Self::Image(i, ..) => i,
            _ => unreachable!(),
        }
    }

    fn attachment_view(&self) -> vk::ImageView {
        match self {
            Self::Image(i, ..) => i.view,
            _ => unreachable!(),
        }
    }

    fn image_copy_target(&self) -> (vk::Image, vk::ImageSubresourceRange) {
        match self {
            Self::Image(i, ..) => (i.raw, i.range),
            _ => unreachable!(),
        }
    }

    fn buffer_offset(&self) -> u64 {
        if let Self::Range(slice) = self {
            slice.offset
        } else {
            0
        }
    }
    fn address(&self) -> u64 {
        self.buffer().address + self.buffer_offset()
    }
    fn buffer(&self) -> &Buffer {
        match self {
            Self::Buffer(b) => b,
            Self::SharedBuffer(b) => b,
            Self::Range(slice) => &slice.buffer,
            _ => unreachable!(),
        }
    }
}

/// Enabled device features available when choosing a graph implementation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayCapabilities {
    pub pipeline: bool,
    pub inline: bool,
    pub clusters: bool,
    pub partitioned_tlas: bool,
}

struct HistoryEntry {
    buffer: Arc<Buffer>,
    last_used_frame: u64,
}

/// Retain inactive GPU history buffers across this many submissions so multi-view alternation
/// and single-frame skipped passes do not destroy warm temporal state.
pub(super) const HISTORY_GRACE_FRAMES: u64 = 4;

type HistoryBuffers = HashMap<(u64, usize, [u32; 2]), HistoryEntry>;

pub(crate) fn device_lost(e: &anyhow::Error) -> bool {
    e.downcast_ref::<vk::ErrorCode>() == Some(&vk::ErrorCode::DEVICE_LOST)
}

static DETAILED_REPORTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable or disable per-pass resource/barrier string reports during frame retirement
/// (automatically turned on when the RDG inspector UI is open or via env vars).
pub fn set_detailed_reports(enabled: bool) {
    DETAILED_REPORTS.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn detailed_reports_enabled() -> bool {
    static ENV_DETAILED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    DETAILED_REPORTS.load(std::sync::atomic::Ordering::Relaxed)
        || *ENV_DETAILED.get_or_init(|| {
            std::env::var_os("RENDER_LAB_PROFILE_GRAPH").is_some()
                || std::env::var_os("RENDER_LAB_INSPECT_REPORTS").is_some()
        })
}

#[derive(Default)]
struct ParkedViewState {
    histories: HistoryBuffers,
    waits: HashMap<u64, Vec<u64>>,
    costs: queues::PassCostHistory,
}

pub struct Backend {
    live_trace: Option<live_trace::Trace>,
    gpu: Arc<Gpu>,
    slots: [FrameSlot; 2],
    pending: VecDeque<Submitted>,
    completed: VecDeque<Frame>,
    pub(crate) pipelines: Arc<PipelineLibrary>,
    pipes: HashMap<pipeline::PipelineKey, Arc<Pipeline>>,
    page_retirement: Arc<std::sync::mpsc::Sender<(u64, usize)>>,
    retired_pages: std::sync::mpsc::Receiver<(u64, usize)>,
    stream_roots: BTreeSet<ResidentKey>,
    stream_pages: stream_pool::ResidentPages,
    compaction: stream_pool::Compaction,
    stream_pool: stream_pool::StreamPagePool,
    staging: ring_staging::RingStaging,
    transient_heaps: transient_heap::TransientHeapPool,
    standby_submissions: u64,
    resident: HashMap<ResidentKey, ResidentBuffer>,
    paged_assets: HashMap<(usize, u32), Weak<Buffer>>,
    static_blas: ray::StaticCache,
    histories: HistoryBuffers,
    active_view: crate::rdg::ViewId,
    parked_views: HashMap<crate::rdg::ViewId, ParkedViewState>,
    frame_numbers: HashMap<crate::rdg::ViewId, u64>,
    submitted_frames: u64,
    first_profile: HashMap<crate::rdg::ViewId, Arc<FrameProfile>>,
    timelines: queues::Timelines,
    surface: Option<present::Surface>,
}

struct Submitted {
    plan: FrameSubmission,
    slot: usize,
    output: Resource,
    retire: Vec<u64>,
    batches: Vec<Arc<frame::QueueBatch>>,
    layout: queues::RecordingLayout,
    start: Instant,
    profile: FrameProfile,
    managed: ManagedMemory,
    recordings: Vec<(usize, Instant, Instant)>,
    presentation: Option<vk::PresentModeKHR>,
}

impl Backend {
    pub(crate) fn dlss_unavailable(&self) -> Option<String> {
        self.gpu.dlss_unavailable.clone()
    }

    pub fn ray_capabilities(&self) -> RayCapabilities {
        self.gpu.ray_caps
    }

    pub(crate) fn stream_adapter(&self) -> Option<[u8; 8]> {
        self.gpu.stream_adapter
    }

    pub fn buffer_atomic64(&self) -> bool {
        self.gpu.buffer_atomic64
    }

    pub fn queue_families(&self) -> QueueFamilies {
        self.gpu.queue_families
    }

    pub fn open() -> Result<Self> {
        let config = crate::config::rhi()?;
        let live_trace = live_trace::Trace::open()?;
        let gpu = Gpu::open(live_trace.is_some(), config)?;
        if let Some(value) = std::env::var_os("RENDER_LAB_GPU_BUDGET_MIB") {
            let mib: u64 = value
                .to_str()
                .context("invalid GPU budget")?
                .parse()
                .context("GPU budget must be an integer in MiB")?;
            gpu.allocator.lock().unwrap().stats.set_budget(Some(
                mib.checked_mul(1 << 20).context("GPU budget overflow")?,
            ))?;
        }
        let stream_limit = std::env::var("RENDER_LAB_STREAM_BUDGET_MIB")
            .ok()
            .map(|v| v.parse::<u64>())
            .transpose()
            .context("invalid stream budget in MiB")?
            .unwrap_or(
                crate::streaming::settings::Settings::load()?
                    .shared
                    .resident_mib,
            )
            .checked_mul(1 << 20)
            .context("stream budget overflow")?;
        gpu.allocator.lock().unwrap().stats.stream_budget_bytes = Some(stream_limit);
        let slots = [FrameSlot::new(&gpu, 0)?, FrameSlot::new(&gpu, 1)?];
        let pipelines = Arc::new(PipelineLibrary::new(gpu.clone(), slots[0].heap.stride));
        let timelines = queues::Timelines::new(&gpu)?;
        let (page_retirement, retired_pages) = std::sync::mpsc::channel();
        Ok(Self {
            gpu,
            slots,
            pending: VecDeque::new(),
            completed: VecDeque::new(),
            pipelines,
            pipes: HashMap::new(),
            page_retirement: Arc::new(page_retirement),
            retired_pages,
            stream_pages: HashMap::new(),
            compaction: Default::default(),
            stream_pool: Default::default(),
            staging: Default::default(),
            transient_heaps: transient_heap::TransientHeapPool::new(config),
            standby_submissions: config.standby_submissions,
            stream_roots: Default::default(),
            resident: HashMap::new(),
            paged_assets: HashMap::new(),
            static_blas: Default::default(),
            histories: HashMap::new(),
            active_view: crate::rdg::ViewId::PRIMARY,
            parked_views: HashMap::new(),
            frame_numbers: HashMap::new(),
            live_trace,
            submitted_frames: 0,
            first_profile: HashMap::new(),
            timelines,
            surface: None,
        })
    }

    /// Limit device-local allocations owned by this backend. Host-visible resources can fall back to a compatible nonlocal heap.
    pub fn set_device_local_budget(&mut self, limit: Option<u64>) -> Result<()> {
        self.gpu.allocator.lock().unwrap().stats.set_budget(limit)
    }

    pub fn execute(&mut self, plan: FrameSubmission, tasks: &rayon::ThreadPool) -> Result<Frame> {
        self.execute_to(plan, tasks, None)
    }

    /// Compile the exact live shader/layout combinations of a plan without submitting GPU work.
    pub fn prewarm_plan(
        &self,
        plan: &FrameSubmission,
        tasks: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        self.pipelines.warm_plan(plan, tasks)
    }

    pub(crate) fn execute_to(
        &mut self,
        plan: FrameSubmission,
        tasks: &rayon::ThreadPool,
        window: Option<WindowHandle>,
    ) -> Result<Frame> {
        if self.pending.len() == self.slots.len() {
            let completed = self.retire_submitted().expect("full frame queue")?;
            self.completed.push_back(completed);
        }
        let first = (self.submitted_frames % self.slots.len() as u64) as usize;
        let slot = (0..self.slots.len())
            .map(|offset| (first + offset) % self.slots.len())
            .find(|idx| self.pending.iter().all(|frame| frame.slot != *idx))
            .unwrap();
        let result = self
            .submit_frame(plan, tasks, window, slot)
            .and_then(|frame| self.finish_frame(frame));
        if result
            .as_ref()
            .is_err_and(|e| !device_lost(e) && !e.is::<memory::BudgetExceeded>())
        {
            self.recover()?;
        }
        result
    }

    pub(crate) fn enqueue(
        &mut self,
        plan: FrameSubmission,
        tasks: &rayon::ThreadPool,
        window: impl Into<Option<WindowHandle>>,
    ) -> Result<Option<Frame>> {
        if self.pending.len() == self.slots.len() {
            let completed = self.retire_submitted().expect("full frame queue")?;
            self.completed.push_back(completed);
        }
        // Rotate even when the previous frame has already retired. Otherwise the
        // second slot can keep its startup-sized buffers until a camera cut is
        // the first frame that needs overlap.
        let first = (self.submitted_frames % self.slots.len() as u64) as usize;
        let slot = (0..self.slots.len())
            .map(|offset| (first + offset) % self.slots.len())
            .find(|idx| self.pending.iter().all(|frame| frame.slot != *idx))
            .unwrap();
        match self.submit_frame(plan, tasks, window.into(), slot) {
            Ok(mut frame) => {
                frame.profile.frames_in_flight = self.pending.len() + 1;
                self.pending.push_back(frame);
                Ok(self.completed.pop_front())
            }
            Err(error) => {
                if !device_lost(&error) && !error.is::<memory::BudgetExceeded>() {
                    self.recover()?;
                }
                Err(error)
            }
        }
    }

    pub(crate) fn has_stream_allocations(&self) -> bool {
        !self.stream_pages.is_empty() || !self.stream_roots.is_empty()
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.completed.is_empty() || !self.pending.is_empty()
    }

    /// Commands keep buffer references in their frame slots until the queue retires.
    /// Switches GPU history, timeline wait, and pass-cost state to `view`, retaining any
    /// parked view listed in `retain_views` (supporting arbitrary N simultaneous views).
    pub(crate) fn select_view(
        &mut self,
        view: crate::rdg::ViewId,
        retain_views: &[crate::rdg::ViewId],
    ) {
        if self.active_view != view {
            let previous = self.active_view;
            let next = self.parked_views.remove(&view).unwrap_or_default();
            let parked = ParkedViewState {
                histories: std::mem::replace(&mut self.histories, next.histories),
                waits: std::mem::replace(&mut self.timelines.histories, next.waits),
                costs: std::mem::replace(&mut self.timelines.cost_history, next.costs),
            };
            self.parked_views.insert(previous, parked);
            self.active_view = view;
        }
        self.parked_views
            .retain(|id, _| *id == crate::rdg::ViewId::PRIMARY || retain_views.contains(id));
    }

    fn recover(&mut self) -> Result<()> {
        unsafe {
            self.gpu.dev.device_wait_idle()?;
        }
        self.pending.clear();
        self.surface.take();
        self.compaction = Default::default();
        self.timelines = queues::Timelines::new(&self.gpu)?;
        self.static_blas = Default::default();
        self.histories.clear();
        self.parked_views.clear();
        for slot in &mut self.slots {
            slot.clear();
        }
        Ok(())
    }

    fn submit_frame(
        &mut self,
        mut plan: FrameSubmission,
        tasks: &rayon::ThreadPool,
        window: Option<WindowHandle>,
        index: usize,
    ) -> Result<Submitted> {
        let frame_start = Instant::now();
        let warmup = match plan.pipeline_warmup.take() {
            Some(stats) => stats,
            None => self.prewarm_plan(&plan, tasks)?,
        };
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.;
        let mut surface_create_ms = 0.;
        if let Some(handle) = window
            && self.surface.as_ref().is_none_or(|s| s.window != handle)
        {
            let start = Instant::now();
            self.surface = Some(present::Surface::new(&self.gpu, handle)?);
            surface_create_ms = ms(start);
        }
        let stage = Instant::now();
        let queue_count = self.timelines.cost_history.choose_queue_count(
            self.gpu.queues.len(),
            self.gpu.explicit_queue_count,
            &plan.commands,
        );
        plan.commands.queue_limit = queue_count;
        queues::remove_semaphore_covered_reads(&mut plan.commands, queue_count);
        let rhi_queue_plan_ms = ms(stage);
        let stage = Instant::now();
        let reuse = transient::Reuse::plan_with(&mut plan, queue_count, |desc, declared| {
            self.gpu
                .transient_image_req(desc, Image::usage_for(desc.format, declared))
        });
        let rhi_transient_plan_ms = ms(stage);
        let stage = Instant::now();
        let uploads = self.prepare_with_budget(&plan, index, &reuse)?;
        let rhi_resources_ms = ms(stage);
        let (tile_upload, tile_allocation, atlas_versions) =
            Self::prepare_atlases(&mut plan, &mut self.slots[index].resources);
        let layout = self
            .timelines
            .recording_layout(&plan, tasks.current_num_threads());
        let slot = &mut self.slots[index];
        let chunk_queues: Vec<usize> = layout
            .chunks
            .iter()
            .map(|range| {
                queues::physical_queue(
                    plan.graph.passes[plan.steps[range.start].index].queue,
                    queue_count,
                )
            })
            .collect();
        slot.acquire_recorders(&chunk_queues)?;
        let output = plan.output;
        let pixels =
            plan.graph.output_extent()[0] as usize * plan.graph.output_extent()[1] as usize * 4;
        ensure!(
            slot.resources[output.0].buffer().size >= pixels as u64,
            "output smaller than viewport"
        );
        ensure!(
            plan.graph
                .passes
                .iter()
                .any(|p| matches!(p.op, Op::Present(_)))
                == window.is_some(),
            "viewport target does not match compiled graph"
        );
        let prepare_ms = ms(frame_start);
        let query_pool = slot.prepare_queries(plan.steps.len())?;
        let recording_start = Instant::now();
        let dirs = &slot.resources;
        let descriptor_slots = &slot.descriptor_slots;
        let storage_slots = &slot.storage_slots;
        let as_scratch_addrs = &slot.as_scratch_addrs;
        let heap = slot.heap.bind;
        let pipelines = &self.pipes;
        let recorders = &mut slot.recorders[..layout.chunks.len()];
        let serial = |range: &std::ops::Range<usize>| {
            matches!(
                plan.graph.passes[plan.steps[range.start].index].op,
                Op::Dlss(_) | Op::Present(_)
            )
        };
        let active_view = self.active_view;
        let record = |rec: &mut Recorder,
                      range: &std::ops::Range<usize>,
                      worker,
                      acquired: Option<present::Acquired>|
         -> Result<_> {
            let start = Instant::now();
            unsafe {
                rec.record(record::RecordInput {
                    view_id: active_view,
                    plan: &plan,
                    steps: &plan.steps[range.clone()],
                    base_rank: range.start,
                    query_pool,
                    res: dirs,
                    descriptor_slots,
                    storage_slots,
                    as_scratch_addrs,
                    heap: &heap,
                    pipes: pipelines,
                    image: acquired,
                })?;
            }
            Ok((worker, start, Instant::now()))
        };
        // Record all scene command buffers in parallel before calling acquire_next_image_khr
        // so CPU recording overlaps with swapchain image availability.
        let mut recordings = tasks.install(|| {
            recorders
                .par_iter_mut()
                .zip(&layout.chunks)
                .filter(|(_, range)| !serial(range))
                .map(|(rec, range)| {
                    record(rec, range, rayon::current_thread_index().unwrap(), None)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let acquire_start = Instant::now();
        let mut swapchain_recreate_ms = 0.;
        let image = if window.is_some() {
            self.surface.as_mut().unwrap().acquire(
                plan.graph.output_extent(),
                index,
                &mut swapchain_recreate_ms,
            )?
        } else {
            None
        };
        let acquire_ms = ms(acquire_start);
        let serial_start = Instant::now();
        // SDK (DLSS) and Present chunks are recorded on the device-owning RHI thread.
        let mut ran_dlss = false;
        for (rec, range) in recorders
            .iter_mut()
            .zip(&layout.chunks)
            .filter(|(_, range)| serial(range))
        {
            if matches!(
                plan.graph.passes[plan.steps[range.start].index].op,
                Op::Dlss(_)
            ) {
                ran_dlss = true;
            }
            recordings.push(record(rec, range, tasks.current_num_threads(), image)?);
        }
        let record_ms =
            acquire_start.duration_since(recording_start).as_secs_f64() * 1000. + ms(serial_start);
        let submit_start = Instant::now();
        let batches =
            self.timelines
                .submit(&self.gpu, &plan, recorders, &layout, &slot.resources, image)?;
        let retire = self.timelines.targets();
        if ran_dlss && let Some(ngx) = &self.gpu.ngx {
            ngx.mark_submitted(&retire);
        }
        for (r, version) in atlas_versions {
            if let Physical::Image(i, ..) = &mut slot.resources[r.0] {
                i.atlas_version = Some(version);
            }
        }
        let starts = batches
            .iter()
            .enumerate()
            .filter(|(i, b)| *i == 0 || !Arc::ptr_eq(b, &batches[i - 1]));
        let mut queue_mask = 0u32;
        let mut submits = 0;
        let mut timeline_waits = 0;
        for (_, batch) in starts {
            queue_mask |= 1 << batch.queue;
            submits += 1;
            timeline_waits += batch.waits.len();
        }
        for (step, batch) in plan.steps.iter().zip(&batches) {
            if let Op::BuildBlas { ref builds } = plan.graph.passes[step.index].op {
                for b in builds {
                    if let Physical::StaticBlas {
                        blas,
                        needs_build: true,
                    } = &slot.resources[b.output.0]
                    {
                        let _ = blas.ready.set((batch.queue, batch.signal));
                    }
                }
            }
        }
        self.submitted_frames += 1;
        let submit_ms = ms(submit_start);
        let present_start = Instant::now();
        let presented = image
            .map(|frame| {
                self.surface.as_mut().unwrap().present(
                    frame,
                    self.submitted_frames,
                    self.live_trace.as_mut(),
                )
            })
            .transpose();
        let present_ms = ms(present_start);
        presented?;
        let stamp = plan.stamp;
        let elapsed = |pair: Option<(Instant, Instant)>| {
            pair.map_or(0., |(a, b)| b.duration_since(a).as_secs_f64() * 1000.)
        };
        let stamp_time = |origin: Instant, t: Instant| (t - origin).as_micros() as u64;
        let cpu_times_us = stamp.origin.and_then(|origin| {
            Some(frame::CpuFrameTimes {
                tick: stamp_time(origin, stamp.tick_started?),
                snapshot: stamp_time(origin, stamp.snapshot_ready?),
                render: stamp_time(origin, stamp.render_dequeued?),
                plan: stamp_time(origin, stamp.plan_ready?),
                rhi: stamp_time(origin, frame_start),
                acquire: stamp_time(origin, acquire_start),
                submit: stamp_time(origin, submit_start),
                present_return: image.map(|_| stamp_time(origin, Instant::now())),
                retired: 0,
            })
        });
        let profile = FrameProfile {
            cpu_times_us,
            view_id: self.active_view,
            secondary_view: !self.active_view.is_primary(),
            post_state: stamp.post_state,
            submission_id: self.submitted_frames,
            tick_id: stamp.tick_id,
            snapshot_id: stamp.snapshot_id,
            skipped_render_ticks: stamp.skipped_ticks,
            history_generation: stamp.generation,
            render_queue_ms: elapsed(stamp.snapshot_ready.zip(stamp.render_dequeued)),
            rhi_queue_ms: elapsed(stamp.plan_ready.map(|t| (t, frame_start))),
            tick_to_present_request_ms: stamp.tick_started.filter(|_| image.is_some()).map(ms),
            main_ms: plan.telemetry.main_ms,
            extract_ms: plan.telemetry.extract_ms,
            build_stages_us: std::mem::take(&mut plan.telemetry.build_stages_us),
            build_ms: plan.telemetry.build_ms,
            compile_ms: plan.compile_ms,
            rdg_template_hit: plan.template_hit,
            rdg_template_miss:plan.commands.template_miss.take(),
            surface_create_ms,
            swapchain_recreate_ms,
            physical_queue_limit: plan.queue_limit,
            physical_queues: queue_mask.count_ones() as usize,
            culled_passes: plan.culled_passes,
            pipeline_creations: warmup.created,
            pipeline_create_ms: warmup.elapsed_ms,
            preparation: frame::ResourcePreparationProfile {
            rhi_prepare_ms: prepare_ms,
            rhi_queue_plan_ms,
            rhi_transient_plan_ms,
            rhi_resources_ms,
            rhi_slot_setup_ms: uploads.slot_setup_ms,
            rhi_materialize_ms: uploads.materialize_ms,
            rhi_addresses_ms: uploads.addresses_ms,
            rhi_pass_setup_ms: uploads.pass_setup_ms,
            rhi_slow_resources_ms: uploads.slow_resources,
            rhi_buffer_preparation: uploads.buffers,
            },
            acquire_ms,
            record_ms,
            submit_ms,
            present_ms,
            task_workers: tasks.current_num_threads(),
            timeline_waits,
            timeline_signals: submits,
            wsi_transitions: 2 * usize::from(image.is_some()),
            wsi_binary_pairs: usize::from(image.is_some()),
            frames_in_flight: 1,
            tile_atlas_copy_bytes: tile_upload,
            tile_atlas_binding_bytes: tile_allocation,
            resident_upload_bytes: uploads.resident,
            atlas_upload_bytes: uploads.atlas,
            atlas_revision: plan.telemetry.atlas_build.0,
            atlas_version_repack_bytes: plan.telemetry.atlas_build.1,
            transient_reuse_bytes: reuse.saved_bytes,
            dynamic_upload_bytes: uploads.dynamic,
            scene_table_upload_bytes: uploads.tables,
            skin_pose_upload_bytes: uploads.skin_poses,
            geometry_instance_visits: plan.telemetry.instance_visits,
            region_model_rows: plan.telemetry.region_model_rows,
            shadow_proxy_pages: plan.telemetry.shadow_proxy_pages,
            extraction_full_rebuild: plan.telemetry.extraction.full_rebuild,
            updated_transforms: plan.telemetry.extraction.transforms_updated,
            updated_palettes: plan.telemetry.extraction.palettes_updated,
            pose_blocks_read: plan.telemetry.extraction.pose_blocks_read,
            pose_locals_read: plan.telemetry.extraction.pose_locals_read,
            palette_joints_examined: plan.telemetry.extraction.palette_joints_examined,
            extracted_entities: plan.telemetry.extraction.entities_visited,
            updated_instances: plan.telemetry.extraction.instances_updated,
            acceleration_builds: slot
                .resources
                .iter()
                .filter(|resource| {
                    matches!(
                        resource,
                        Physical::Clusters(_)
                            | Physical::StaticBlas {
                                needs_build: true,
                                ..
                            }
                    ) || matches!(resource, Physical::Acceleration(acceleration) if acceleration.needs_build && !acceleration.update)
                        || matches!(resource, Physical::PartitionedTlas(ptlas) if ptlas.needs_build && !ptlas.is_update())
                })
                .count(),
            acceleration_updates: slot
                .resources
                .iter()
                .filter(|r| {
                    matches!(r, Physical::Acceleration(a) if a.needs_build && a.update)
                        || matches!(r, Physical::PartitionedTlas(p) if p.needs_build && p.is_update())
                })
                .count(),
            ..Default::default()
        };
        Ok(Submitted {
            plan,
            slot: index,
            output,
            managed: self.gpu.allocator.lock().unwrap().snapshot(),
            retire,
            batches,
            layout,
            start: frame_start,
            profile,
            recordings,
            presentation: window.and_then(|_| self.surface.as_ref().map(|s| s.mode)),
        })
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gpu.dev.device_wait_idle();
        }
    }
}
