//! Render/RHI hand-off and completion queues for the primary and offscreen views.
use super::{FrameResult, FrameTarget, Input};
use crate::{
    render::{FramePlan, post},
    rhi::{Backend, Frame, ManagedMemory, RayCapabilities},
};
use anyhow::{Result, anyhow};
use rayon::ThreadPool;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Default)]
struct LastFrame {
    results: std::collections::VecDeque<FrameResult>,
    ordered: bool,
    memory: Option<ManagedMemory>,
    counters: crate::rhi::FrameCounters,
}

#[derive(Default)]
pub(super) struct Completions {
    views: [Mutex<LastFrame>; 2],
}

impl Completions {
    fn publish(&self, secondary: bool, frame: FrameResult) {
        let mut last = self.views[usize::from(secondary)].lock().unwrap();
        if !secondary && let Ok(frame) = &frame {
            last.counters.clone_from(&frame.counters);
            last.memory = Some(frame.memory.managed.clone());
        }
        if !last.ordered {
            last.results.clear();
        }
        last.results.push_back(frame);
    }
    pub(super) fn full(&self, secondary: bool) -> bool {
        let view = self.views[usize::from(secondary)].lock().unwrap();
        view.ordered && view.results.len() >= 2
    }
    pub(super) fn take(&self, secondary: bool) -> Option<FrameResult> {
        self.views[usize::from(secondary)]
            .lock()
            .unwrap()
            .results
            .pop_front()
    }
    pub(super) fn counter(&self, key: &str) -> Option<u64> {
        self.views[0].lock().unwrap().counters.get(key).copied()
    }
    pub(super) fn primary_memory(&self) -> Option<ManagedMemory> {
        self.views[0].lock().unwrap().memory.clone()
    }
    pub(super) fn set_ordered(&self, ordered: bool) {
        for view in &self.views {
            let mut view = view.lock().unwrap();
            view.ordered = ordered;
            if !ordered && let Some(latest) = view.results.pop_back() {
                view.results.clear();
                view.results.push_back(latest);
            }
        }
    }
}

struct Submission {
    plan: FramePlan,
    target: FrameTarget,
    secondary: bool,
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
                .spawn(move || run_rhi(plans, ready, &shared, settings))?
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
    pub(super) fn admit(&self, secondary: bool) -> Option<Admission> {
        let reports = self.completions();
        if reports.full(false) || (secondary && reports.full(true)) {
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

fn run_rhi(
    plans: Receiver<Submission>,
    ready: SyncSender<Result<DeviceInfo, String>>,
    shared: &Shared,
    settings: super::EngineSettings,
) {
    let mut backend = match Backend::open() {
        Ok(b) => b,
        Err(e) => {
            let _ = ready.send(Err(format!("{e:#}")));
            return;
        }
    };
    if ready
        .send(Ok(DeviceInfo {
            pipelines: backend.pipelines.clone(),
            dlss_unavailable: backend.dlss_unavailable(),
            stream_adapter: backend.stream_adapter(),
            buffer_atomic64: backend.buffer_atomic64(),
            ray_caps: backend.ray_capabilities(),
        }))
        .is_err()
    {
        return;
    }
    let report = |result: Result<Frame>, secondary: bool| {
        let terminal = result.as_ref().is_err_and(crate::rhi::device_lost);
        if result.is_err() {
            shared.generation.fetch_add(1, Ordering::AcqRel);
        }
        shared
            .completions
            .publish(secondary, result.map_err(|e| format!("{e:#}")));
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
                secondary,
            }) => {
                if matches!(target, FrameTarget::Readback) {
                    while let Some(frame) = backend.retire_next() {
                        if report(frame, false) {
                            return;
                        }
                    }
                }
                backend.select_view(secondary, plan.stamp.has_secondary);
                let id = plan.stamp.snapshot_id;
                if plan.stamp.generation != shared.generation.load(Ordering::Acquire) {
                    shared.completions.publish(
                        secondary,
                        Err(format!(
                            "skipped snapshot {id} after RHI history invalidation"
                        )),
                    );
                    continue;
                }
                let result = match target {
                    FrameTarget::Window { handle, .. } => {
                        backend.enqueue(plan, &shared.pool, handle)
                    }
                    FrameTarget::GpuOnly => backend.enqueue(plan, &shared.pool, None),
                    FrameTarget::Readback => backend.execute(plan, &shared.pool).map(Some),
                };
                let terminal = match result {
                    Ok(Some(frame)) => report(Ok(frame), secondary),
                    Ok(None) => false,
                    Err(error) => report(Err(error.context(format!("snapshot {id}"))), secondary),
                };
                if terminal {
                    return;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if let Some(frame) = backend.retire_ready()
                    && report(frame, false)
                {
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    while let Some(frame) = backend.retire_next() {
        if report(frame, false) {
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
    let mut sequences = [post::Sequence::default(), post::Sequence::default()];
    let mut compilers = [
        crate::rdg::Compiler::for_view(),
        crate::rdg::Compiler::for_view(),
    ];
    let mut previous_generation = 0;
    let mut previous_world_epoch = 0;
    let mut origin = None;
    for mut frame in scenes {
        drop(frame.admission);
        let epoch = shared.generation.load(Ordering::Acquire);
        if epoch != previous_generation || frame.world_epoch != previous_world_epoch {
            for sequence in &mut sequences {
                sequence.discard();
            }
            previous_generation = epoch;
            previous_world_epoch = frame.world_epoch;
            origin = Some(frame.region_origin);
        } else if let Some(old_origin) = origin.replace(frame.region_origin)
            && old_origin != frame.region_origin
        {
            let shift = crate::scene::regions::cell_offset(frame.region_origin, old_origin);
            for sequence in &mut sequences {
                sequence.rebase(shift);
            }
        }
        frame.stamp.generation = epoch;
        frame.stamp.render_dequeued = Some(Instant::now());
        frame.snapshot.stream_adapter = stream_adapter;
        frame.snapshot.buffer_atomic64 = buffer_atomic64;
        frame.snapshot.ray_caps = ray_caps;
        let secondary = frame.secondary.map(|view| {
            (
                {
                    let mut snapshot = frame.snapshot.for_camera(view.camera, view.extent);
                    snapshot.selected = view.selected.map(|v| v.id);
                    snapshot
                },
                view.post,
            )
        });
        if secondary.is_none() {
            sequences[1].discard();
        }
        let views = std::iter::once((frame.snapshot, frame.post)).chain(secondary);
        for ((mut snapshot, settings), temporal) in views.zip(&mut sequences) {
            let secondary = snapshot.secondary_view;
            let target = if secondary {
                FrameTarget::Readback
            } else {
                frame.target
            };
            temporal.assign(settings, &frame.technique, &mut snapshot);
            let result = shared.pool.install(|| {
                let started = Instant::now();
                let mut graph = frame.technique.build(&snapshot)?;
                if let FrameTarget::Window { capture, .. } = target {
                    let output = graph.present()?;
                    if capture {
                        graph.pass("Capture recording", crate::rdg::Op::HostRead(output));
                    }
                }
                let mut plan = graph.compile_with(
                    Some(&mut compilers[usize::from(secondary)]),
                    matches!(target, FrameTarget::GpuOnly),
                )?;
                plan.stamp = frame.stamp;
                // Include finalizing skin batches, output validation and view products in build time.
                plan.build_ms =
                    (started.elapsed().as_secs_f64() * 1000. - plan.commands.compile_ms).max(0.);
                plan.pipeline_warmup = Some(pipelines.warm_plan(&plan, &shared.pool)?);
                plan.stamp.plan_ready = Some(Instant::now());
                plan.main_ms = frame.main_ms;
                plan.extract_ms = if secondary { 0. } else { frame.extract_ms };
                plan.extraction = snapshot.scene.stats;
                Ok::<_, anyhow::Error>(plan)
            });
            match result {
                Ok(plan) => {
                    if out
                        .send(Submission {
                            plan,
                            target,
                            secondary,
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
                        .publish(secondary, Err(format!("{error:#}")));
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
        for (secondary, message) in [
            (true, "secondary 1"),
            (false, "primary 1"),
            (true, "secondary 2"),
        ] {
            queues.publish(secondary, Err(message.to_owned()));
        }
        assert!(!queues.full(false));
        assert!(queues.full(true));
        queues.set_ordered(false);
        assert!(!queues.full(true));
        assert_eq!(
            queues.take(true).and_then(Result::err).as_deref(),
            Some("secondary 2")
        );
        assert_eq!(
            queues.take(false).and_then(Result::err).as_deref(),
            Some("primary 1")
        );
        assert!(queues.take(true).is_none());
    }
}
