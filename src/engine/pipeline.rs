//! Render/RHI hand-off and completion queues for arbitrary N simultaneous views.
use super::{FrameResult, FrameTarget, Input};
use crate::{
    rdg::ViewId,
    render::{FramePlan, post},
    rhi::{Backend, Frame, ManagedMemory, NullRhiBackend, RayCapabilities, RhiBackend},
};
use anyhow::{Result, anyhow};
use rayon::ThreadPool;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Default)]
struct LastFrame {
    results: VecDeque<FrameResult>,
    memory: Option<ManagedMemory>,
}

#[derive(Default)]
pub(super) struct Completions {
    views: Mutex<BTreeMap<ViewId, LastFrame>>,
    notify: Condvar,
    ordered: AtomicBool,
}

impl Completions {
    fn publish(&self, view: ViewId, frame: FrameResult) {
        let ordered = self.ordered.load(Ordering::Acquire);
        let mut views = self.views.lock().unwrap();
        let last = views.entry(view).or_default();
        if view.is_primary()
            && let Ok(frame) = &frame
        {
            last.memory = Some(frame.memory.managed.clone());
        }
        if !ordered {
            last.results.clear();
        }
        last.results.push_back(frame);
        self.notify.notify_all();
    }

    pub(super) fn wait_for(&self, view: ViewId, timeout: Duration) -> Option<FrameResult> {
        let deadline = Instant::now() + timeout;
        let mut views = self.views.lock().unwrap();
        loop {
            if let Some(frame) = views.get_mut(&view).and_then(|v| v.results.pop_front()) {
                return Some(frame);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let (guard, result) = self.notify.wait_timeout(views, remaining).unwrap();
            views = guard;
            if result.timed_out() {
                return views.get_mut(&view).and_then(|v| v.results.pop_front());
            }
        }
    }

    pub(super) fn full(&self, view: ViewId) -> bool {
        if !self.ordered.load(Ordering::Acquire) {
            return false;
        }
        let views = self.views.lock().unwrap();
        views.get(&view).is_some_and(|v| v.results.len() >= 2)
    }

    pub(super) fn take(&self, view: ViewId) -> Option<FrameResult> {
        self.views
            .lock()
            .unwrap()
            .get_mut(&view)
            .and_then(|v| v.results.pop_front())
    }

    pub(super) fn primary_memory(&self) -> Option<ManagedMemory> {
        self.views
            .lock()
            .unwrap()
            .get(&ViewId::PRIMARY)
            .and_then(|v| v.memory.clone())
    }

    pub(super) fn set_ordered(&self, ordered: bool) {
        self.ordered.store(ordered, Ordering::Release);
        if !ordered {
            let mut views = self.views.lock().unwrap();
            for view in views.values_mut() {
                if let Some(latest) = view.results.pop_back() {
                    view.results.clear();
                    view.results.push_back(latest);
                }
            }
        }
    }
}

struct Submission {
    plan: FramePlan,
    target: FrameTarget,
    view_id: ViewId,
    retain_views: Vec<ViewId>,
}

pub(super) struct DeviceInfo {
    pub(super) pipelines: Arc<crate::rhi::PipelineLibrary>,
    pub(super) dlss_unavailable: Option<String>,
    pub(super) ray_caps: RayCapabilities,
    stream_adapter: Option<[u8; 8]>,
    buffer_atomic64: bool,
}

struct Shared {
    pool: Arc<ThreadPool>,
    completions: Completions,
    generation: AtomicU64,
}

/// Owns the single waiting snapshot slot until the render thread dequeues it.
pub(super) struct Admission(Arc<AtomicBool>);
impl Admission {
    pub(super) fn reserve(slot: &Arc<AtomicBool>) -> Option<Self> {
        slot.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self(slot.clone()))
    }
}
impl Drop for Admission {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub(super) struct Pipeline {
    admission: Arc<AtomicBool>,
    shared: Arc<Shared>,
    input: Option<SyncSender<Input>>,
    threads: Vec<JoinHandle<()>>,
}

impl Pipeline {
    pub(super) fn start(
        pool: &Arc<ThreadPool>,
        settings: super::EngineSettings,
    ) -> Result<(Self, DeviceInfo)> {
        Self::start_with_factory(pool, settings, Backend::open)
    }

    pub(super) fn start_headless(
        pool: &Arc<ThreadPool>,
        settings: super::EngineSettings,
    ) -> Result<(Self, DeviceInfo)> {
        Self::start_with_factory(pool, settings, || Ok(NullRhiBackend::new()))
    }

    fn start_with_factory<B: RhiBackend + 'static>(
        pool: &Arc<ThreadPool>,
        settings: super::EngineSettings,
        open: impl FnOnce() -> Result<B> + Send + 'static,
    ) -> Result<(Self, DeviceInfo)> {
        let (input, scenes) = mpsc::sync_channel(1);
        let (out, plans) = mpsc::sync_channel(1);
        let (ready, startup) = mpsc::sync_channel(1);
        let shared = Arc::new(Shared {
            pool: pool.clone(),
            completions: Completions::default(),
            generation: AtomicU64::new(0),
        });
        let rhi = {
            let shared = shared.clone();
            thread::Builder::new()
                .name("lab-rhi".into())
                .spawn(move || run_rhi(plans, ready, &shared, settings, open))?
        };
        let mut pipeline = Self {
            admission: Default::default(),
            shared,
            input: Some(input),
            threads: vec![rhi],
        };
        let device = startup.recv()?.map_err(anyhow::Error::msg)?;
        let shared = pipeline.shared.clone();
        let atomic64 = device.buffer_atomic64;
        let adapter = device.stream_adapter;
        let rays = device.ray_caps;
        let pipelines = device.pipelines.clone();
        let render = thread::Builder::new()
            .name("lab-render".into())
            .spawn(move || run_render(scenes, out, &shared, adapter, atomic64, rays, &pipelines))?;
        pipeline.threads.push(render);
        Ok((pipeline, device))
    }

    pub(super) fn admit(&self, active_views: &[ViewId]) -> Option<Admission> {
        let reports = self.completions();
        if reports.full(ViewId::PRIMARY) || active_views.iter().any(|&v| reports.full(v)) {
            return None;
        }
        Admission::reserve(&self.admission)
    }

    pub(super) fn completions(&self) -> &Completions {
        &self.shared.completions
    }

    pub(super) fn submit(&self, frame: Input) -> Result<()> {
        self.input
            .as_ref()
            .expect("pipeline input exists until drop")
            .send(frame)
            .map_err(|_| anyhow!("render thread exited"))
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.input.take();
        // The render thread closes the plan channel; RHI drains its in-flight frames.
        for worker in self.threads.drain(..).rev() {
            let _ = worker.join();
        }
    }
}

fn run_rhi<B: RhiBackend>(
    plans: Receiver<Submission>,
    ready: SyncSender<Result<DeviceInfo, String>>,
    shared: &Shared,
    settings: super::EngineSettings,
    open: impl FnOnce() -> Result<B>,
) {
    let mut backend = match open() {
        Ok(b) => b,
        Err(e) => {
            let _ = ready.send(Err(format!("{e:#}")));
            return;
        }
    };
    if ready
        .send(Ok(DeviceInfo {
            pipelines: backend.pipelines(),
            dlss_unavailable: backend.dlss_unavailable(),
            stream_adapter: backend.stream_adapter(),
            buffer_atomic64: backend.buffer_atomic64(),
            ray_caps: backend.ray_capabilities(),
        }))
        .is_err()
    {
        return;
    }
    let report = |result: Result<Frame>, fallback_view: ViewId| {
        let terminal = result.as_ref().is_err_and(crate::rhi::device_lost);
        if result.is_err() {
            shared.generation.fetch_add(1, Ordering::AcqRel);
        }
        let view = result
            .as_ref()
            .map_or(fallback_view, |frame| frame.profile.view_id);
        shared
            .completions
            .publish(view, result.map_err(|e| format!("{e:#}")));
        terminal
    };
    loop {
        let incoming = if backend.has_pending() {
            plans.recv_timeout(Duration::from_millis(settings.pending_frame_poll_ms))
        } else if backend.has_stream_allocations() {
            plans.recv_timeout(Duration::from_millis(settings.stream_idle_poll_ms))
        } else {
            plans.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        match incoming {
            Ok(Submission {
                plan,
                target,
                view_id,
                retain_views,
            }) => {
                if matches!(target, FrameTarget::Readback) {
                    // Drain only already-finished frames without stalling in-flight swapchain views;
                    // `backend.execute` acquires its own free frame slot.
                    loop {
                        let next_view = backend.next_pending_view();
                        let Some(frame) = backend.retire_ready() else {
                            break;
                        };
                        if report(frame, next_view) {
                            return;
                        }
                    }
                }
                backend.select_view(view_id, &retain_views);
                let id = plan.stamp.snapshot_id;
                if plan.stamp.generation != shared.generation.load(Ordering::Acquire) {
                    shared.completions.publish(
                        view_id,
                        Err(format!(
                            "skipped snapshot {id} after RHI history invalidation"
                        )),
                    );
                    continue;
                }
                let result = match target {
                    FrameTarget::Window { handle, .. } => {
                        backend.enqueue(plan, &shared.pool, Some(handle))
                    }
                    FrameTarget::GpuOnly => backend.enqueue(plan, &shared.pool, None),
                    FrameTarget::Readback => backend.execute(plan, &shared.pool).map(Some),
                };
                // Flush any completed frame that `execute` retired when all slots were busy.
                if matches!(target, FrameTarget::Readback) {
                    loop {
                        let next_view = backend.next_pending_view();
                        let Some(frame) = backend.retire_ready() else {
                            break;
                        };
                        if report(frame, next_view) {
                            return;
                        }
                    }
                }
                let terminal = match result {
                    Ok(Some(frame)) => report(Ok(frame), view_id),
                    Ok(None) => false,
                    Err(error) => report(Err(error.context(format!("snapshot {id}"))), view_id),
                };
                if terminal {
                    return;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                let next_view = backend.next_pending_view();
                if let Some(frame) = backend.retire_ready()
                    && report(frame, next_view)
                {
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    loop {
        let next_view = backend.next_pending_view();
        let Some(frame) = backend.retire_next() else {
            break;
        };
        if report(frame, next_view) {
            return;
        }
    }
}

fn run_render(
    scenes: Receiver<Input>,
    out: SyncSender<Submission>,
    shared: &Shared,
    stream_adapter: Option<[u8; 8]>,
    buffer_atomic64: bool,
    ray_caps: RayCapabilities,
    pipelines: &crate::rhi::PipelineLibrary,
) {
    let mut sequences: BTreeMap<ViewId, post::Sequence> = BTreeMap::new();
    let mut compilers: BTreeMap<ViewId, crate::rdg::Compiler> = BTreeMap::new();
    let mut previous_generation = 0;
    let mut previous_world_epoch = 0;
    let mut origin = None;
    for mut frame in scenes {
        drop(frame.admission);
        let epoch = shared.generation.load(Ordering::Acquire);
        if epoch != previous_generation || frame.world_epoch != previous_world_epoch {
            for sequence in sequences.values_mut() {
                sequence.discard();
            }
            previous_generation = epoch;
            previous_world_epoch = frame.world_epoch;
            origin = Some(frame.region_origin);
        } else if let Some(old_origin) = origin.replace(frame.region_origin)
            && old_origin != frame.region_origin
        {
            let shift = crate::scene::regions::cell_offset(frame.region_origin, old_origin);
            for sequence in sequences.values_mut() {
                sequence.rebase(shift);
            }
        }
        frame.stamp.generation = epoch;
        frame.stamp.render_dequeued = Some(Instant::now());
        frame.snapshot.stream_adapter = stream_adapter;
        frame.snapshot.buffer_atomic64 = buffer_atomic64;
        frame.snapshot.ray_caps = ray_caps;

        let mut retain_views = Vec::with_capacity(1 + frame.extra_views.len());
        retain_views.push(ViewId::PRIMARY);
        for &(id, _) in &frame.extra_views {
            if !retain_views.contains(&id) {
                retain_views.push(id);
            }
        }
        sequences.retain(|id, _| retain_views.contains(id));
        compilers.retain(|id, _| retain_views.contains(id));

        let mut views = Vec::with_capacity(1 + frame.extra_views.len());
        let primary_snapshot = frame.snapshot;
        for (id, view) in frame.extra_views {
            views.push((
                primary_snapshot.for_view(id, view.camera, view.extent),
                view.post,
            ));
        }
        views.insert(0, (primary_snapshot, frame.post));

        for (mut snapshot, settings) in views {
            let view_id = snapshot.view_id;
            let is_primary = view_id.is_primary();
            let target = if is_primary {
                frame.target
            } else {
                FrameTarget::Readback
            };
            let post_state = match settings.mode() {
                post::Mode::Off => crate::rdg::PostProcessState::Off,
                post::Mode::Taa => crate::rdg::PostProcessState::Taa,
                post::Mode::Dlss => crate::rdg::PostProcessState::Dlss,
                post::Mode::Dlaa => crate::rdg::PostProcessState::Dlaa,
            };
            let temporal = sequences.entry(view_id).or_default();
            temporal.assign(settings, &frame.technique, &mut snapshot);
            let compiler = compilers
                .entry(view_id)
                .or_insert_with(crate::rdg::Compiler::for_view);
            let result = shared.pool.install(|| {
                let started = Instant::now();
                let mut graph = frame.technique.build(&snapshot)?;
                if let FrameTarget::Window { capture, .. } = target {
                    let output = graph.present()?;
                    if capture {
                        graph.pass("Capture recording", crate::rdg::Op::HostRead(output));
                    }
                }
                let mut plan =
                    graph.compile_with(Some(compiler), matches!(target, FrameTarget::GpuOnly))?;
                plan.stamp = frame.stamp;
                plan.stamp.post_state = post_state;
                // Include finalizing skin batches, output validation and view products in build time.
                plan.telemetry.build_ms =
                    (started.elapsed().as_secs_f64() * 1000. - plan.commands.compile_ms).max(0.);
                plan.pipeline_warmup = Some(pipelines.warm_plan(&plan, &shared.pool)?);
                plan.stamp.plan_ready = Some(Instant::now());
                plan.telemetry.main_ms = frame.main_ms;
                plan.telemetry.extract_ms = if is_primary { frame.extract_ms } else { 0. };
                plan.telemetry.extraction = snapshot.scene.stats;
                Ok::<_, anyhow::Error>(plan)
            });
            match result {
                Ok(plan) => {
                    if out
                        .send(Submission {
                            plan,
                            target,
                            view_id,
                            retain_views: retain_views.clone(),
                        })
                        .is_err()
                    {
                        return;
                    }
                }
                Err(error) => {
                    temporal.discard();
                    shared
                        .completions
                        .publish(view_id, Err(format!("{error:#}")));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_completion_mode_keeps_the_latest_result_for_each_view() {
        let queues = Completions::default();
        queues.set_ordered(true);
        let third = ViewId(2);
        for (view, message) in [
            (ViewId::SECONDARY, "secondary 1"),
            (ViewId::PRIMARY, "primary 1"),
            (third, "third 1"),
            (ViewId::SECONDARY, "secondary 2"),
            (third, "third 2"),
        ] {
            queues.publish(view, Err(message.to_owned()));
        }
        assert!(!queues.full(ViewId::PRIMARY));
        assert!(queues.full(ViewId::SECONDARY));
        assert!(queues.full(third));
        queues.set_ordered(false);
        assert!(!queues.full(ViewId::SECONDARY));
        assert!(!queues.full(third));
        assert_eq!(
            queues
                .take(ViewId::SECONDARY)
                .and_then(Result::err)
                .as_deref(),
            Some("secondary 2")
        );
        assert_eq!(
            queues.take(third).and_then(Result::err).as_deref(),
            Some("third 2")
        );
        assert_eq!(
            queues
                .take(ViewId::PRIMARY)
                .and_then(Result::err)
                .as_deref(),
            Some("primary 1")
        );
        assert!(queues.take(ViewId::SECONDARY).is_none());
        assert!(queues.take(third).is_none());
    }
}
