//! Backend-agnostic RHI execution trait and Vulkan-free CPU [`NullRhiBackend`] for headless testing.
use super::{
    Frame, FrameCounters, FrameMemory, FrameProfile, FrameSubmission, PassReport, PipelineLibrary,
    PipelineWarmup, QueueFamilies, RayCapabilities, WindowHandle, frame::QueueBatch,
};
use crate::rdg::{Op, ViewId};
use anyhow::Result;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::Arc,
    time::Instant,
};

/// Abstract GPU execution backend consumed by the engine pipeline.
/// Implemented by the Vulkan 1.4 [`super::Backend`] and the Vulkan-free [`NullRhiBackend`].
pub trait RhiBackend: Send {
    fn pipelines(&self) -> Arc<PipelineLibrary>;
    fn ray_capabilities(&self) -> RayCapabilities;
    fn buffer_atomic64(&self) -> bool;
    fn dlss_unavailable(&self) -> Option<String>;
    fn stream_adapter(&self) -> Option<[u8; 8]>;
    fn queue_families(&self) -> QueueFamilies;
    fn set_device_local_budget(&mut self, limit: Option<u64>) -> Result<()>;
    fn set_stream_budget(&mut self, bytes: u64);
    fn prewarm_plan(
        &self,
        plan: &FrameSubmission,
        tasks: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup>;
    fn select_view(&mut self, view: ViewId, retain_views: &[ViewId]);
    fn execute(&mut self, plan: FrameSubmission, tasks: &rayon::ThreadPool) -> Result<Frame>;
    fn execute_to(
        &mut self,
        plan: FrameSubmission,
        tasks: &rayon::ThreadPool,
        window: Option<WindowHandle>,
    ) -> Result<Frame>;
    fn enqueue(
        &mut self,
        plan: FrameSubmission,
        tasks: &rayon::ThreadPool,
        window: Option<WindowHandle>,
    ) -> Result<Option<Frame>>;
    fn next_pending_view(&self) -> ViewId;
    fn retire_ready(&mut self) -> Option<Result<Frame>>;
    fn retire_next(&mut self) -> Option<Result<Frame>>;
    fn has_pending(&self) -> bool;
    fn has_stream_allocations(&self) -> bool;
}

impl RhiBackend for super::Backend {
    fn pipelines(&self) -> Arc<PipelineLibrary> {
        self.pipelines.clone()
    }

    fn ray_capabilities(&self) -> RayCapabilities {
        self.ray_capabilities()
    }

    fn buffer_atomic64(&self) -> bool {
        self.buffer_atomic64()
    }

    fn dlss_unavailable(&self) -> Option<String> {
        self.dlss_unavailable()
    }

    fn stream_adapter(&self) -> Option<[u8; 8]> {
        self.stream_adapter()
    }

    fn queue_families(&self) -> QueueFamilies {
        self.queue_families()
    }

    fn set_device_local_budget(&mut self, limit: Option<u64>) -> Result<()> {
        self.set_device_local_budget(limit)
    }

    fn set_stream_budget(&mut self, bytes: u64) {
        self.set_stream_budget(bytes);
    }

    fn prewarm_plan(
        &self,
        plan: &FrameSubmission,
        tasks: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        self.prewarm_plan(plan, tasks)
    }

    fn select_view(&mut self, view: ViewId, retain_views: &[ViewId]) {
        self.select_view(view, retain_views);
    }

    fn execute(&mut self, plan: FrameSubmission, tasks: &rayon::ThreadPool) -> Result<Frame> {
        self.execute(plan, tasks)
    }

    fn execute_to(
        &mut self,
        plan: FrameSubmission,
        tasks: &rayon::ThreadPool,
        window: Option<WindowHandle>,
    ) -> Result<Frame> {
        self.execute_to(plan, tasks, window)
    }

    fn enqueue(
        &mut self,
        plan: FrameSubmission,
        tasks: &rayon::ThreadPool,
        window: Option<WindowHandle>,
    ) -> Result<Option<Frame>> {
        self.enqueue(plan, tasks, window)
    }

    fn next_pending_view(&self) -> ViewId {
        self.next_pending_view()
    }

    fn retire_ready(&mut self) -> Option<Result<Frame>> {
        self.retire_ready()
    }

    fn retire_next(&mut self) -> Option<Result<Frame>> {
        self.retire_next()
    }

    fn has_pending(&self) -> bool {
        self.has_pending()
    }

    fn has_stream_allocations(&self) -> bool {
        self.has_stream_allocations()
    }
}

/// Vulkan-free CPU mock backend implementing [`RhiBackend`].
/// Validates compiled RDG plans, tracks multi-view frame sequences, and synthesizes output
/// frames without requiring a GPU driver or Vulkan loader.
pub struct NullRhiBackend {
    pipelines: Arc<PipelineLibrary>,
    active_view: ViewId,
    frame_numbers: HashMap<ViewId, u64>,
    submitted_frames: u64,
    pending: VecDeque<Frame>,
}

impl Default for NullRhiBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl NullRhiBackend {
    pub fn new() -> Self {
        Self {
            pipelines: Arc::new(PipelineLibrary::noop()),
            active_view: ViewId::PRIMARY,
            frame_numbers: HashMap::new(),
            submitted_frames: 0,
            pending: VecDeque::new(),
        }
    }

    fn synthesize(&mut self, plan: FrameSubmission) -> Frame {
        self.submitted_frames += 1;
        let view = self.active_view;
        let sequence = self.frame_numbers.entry(view).or_insert(0);
        *sequence += 1;
        let frame_seq = *sequence;

        let extent = plan.graph.output_extent();
        let pixel_bytes = if plan.capture_output {
            extent[0] as usize * extent[1] as usize * 4
        } else {
            0
        };
        let mut counters = BTreeMap::new();
        for pass in &plan.graph.passes {
            if let Op::Counters { labels, .. } = &pass.op {
                for &label in labels {
                    counters.entry(label).or_insert(0u64);
                }
            }
        }
        let batch = Arc::new(QueueBatch {
            queue: 0,
            signal: self.submitted_frames,
            waits: Vec::new(),
        });
        let passes = plan
            .steps
            .iter()
            .map(|step| {
                let pass = &plan.graph.passes[step.index];
                PassReport {
                    batch: batch.clone(),
                    interval: None,
                    phase: pass.phase,
                    queue: pass.queue,
                    op: pass.op.kind_label(),
                    name: pass.name.clone(),
                    parents: step.parents.clone(),
                    barrier_count: step.barriers.len(),
                    barriers: Vec::new(),
                    resources: Vec::new(),
                    ms: 0.0,
                }
            })
            .collect();
        let profile = FrameProfile {
            view_id: view,
            secondary_view: !view.is_primary(),
            post_state: plan.stamp.post_state,
            submission_id: self.submitted_frames,
            tick_id: plan.stamp.tick_id,
            snapshot_id: plan.stamp.snapshot_id,
            skipped_render_ticks: plan.stamp.skipped_ticks,
            history_generation: plan.stamp.generation,
            main_ms: plan.telemetry.main_ms,
            extract_ms: plan.telemetry.extract_ms,
            build_ms: plan.telemetry.build_ms,
            compile_ms: plan.compile_ms,
            rdg_template_hit: plan.template_hit,
            resource_count: plan.graph.resources.len().saturating_sub(plan.unused.len()),
            culled_passes: plan.culled_passes,
            ..Default::default()
        };
        Frame {
            first_profile: Arc::new(profile.clone()),
            profile,
            completed: Instant::now(),
            sequence: frame_seq,
            pixels: vec![0u8; pixel_bytes],
            counters: FrameCounters::new(counters),
            extent,
            passes,
            resources: Vec::new(),
            gpu: "NullRhiBackend (CPU)".into(),
            memory: FrameMemory::default(),
            presentation: None,
            submissions: 1,
        }
    }
}

impl RhiBackend for NullRhiBackend {
    fn pipelines(&self) -> Arc<PipelineLibrary> {
        self.pipelines.clone()
    }

    fn ray_capabilities(&self) -> RayCapabilities {
        RayCapabilities::default()
    }

    fn buffer_atomic64(&self) -> bool {
        false
    }

    fn dlss_unavailable(&self) -> Option<String> {
        Some("NullRhiBackend (headless CPU mode)".into())
    }

    fn stream_adapter(&self) -> Option<[u8; 8]> {
        None
    }

    fn queue_families(&self) -> QueueFamilies {
        QueueFamilies {
            graphics: 0,
            compute: 0,
            transfer: 0,
            has_dedicated_compute: false,
            has_dedicated_transfer: false,
        }
    }

    fn set_device_local_budget(&mut self, _limit: Option<u64>) -> Result<()> {
        Ok(())
    }

    fn set_stream_budget(&mut self, _bytes: u64) {}

    fn prewarm_plan(
        &self,
        _plan: &FrameSubmission,
        _tasks: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        Ok(PipelineWarmup::default())
    }

    fn select_view(&mut self, view: ViewId, _retain_views: &[ViewId]) {
        self.active_view = view;
    }

    fn execute(&mut self, plan: FrameSubmission, _tasks: &rayon::ThreadPool) -> Result<Frame> {
        Ok(self.synthesize(plan))
    }

    fn execute_to(
        &mut self,
        plan: FrameSubmission,
        _tasks: &rayon::ThreadPool,
        _window: Option<WindowHandle>,
    ) -> Result<Frame> {
        Ok(self.synthesize(plan))
    }

    fn enqueue(
        &mut self,
        plan: FrameSubmission,
        _tasks: &rayon::ThreadPool,
        _window: Option<WindowHandle>,
    ) -> Result<Option<Frame>> {
        let frame = self.synthesize(plan);
        self.pending.push_back(frame);
        if self.pending.len() >= 2 {
            Ok(self.pending.pop_front())
        } else {
            Ok(None)
        }
    }

    fn next_pending_view(&self) -> ViewId {
        self.pending
            .front()
            .map(|f| f.profile.view_id)
            .unwrap_or(self.active_view)
    }

    fn retire_ready(&mut self) -> Option<Result<Frame>> {
        self.pending.pop_front().map(Ok)
    }

    fn retire_next(&mut self) -> Option<Result<Frame>> {
        self.pending.pop_front().map(Ok)
    }

    fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    fn has_stream_allocations(&self) -> bool {
        false
    }
}
