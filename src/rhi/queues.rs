use super::*;
use vk::PipelineStageFlags2 as Stage;

use std::ops::Range;

const HANDOFF_MS: f64 = 0.035;
const SUBMIT_OVERHEAD_MS: f64 = 0.025;
const PROMOTE_GAIN_MS: f64 = 0.08;
const DEMOTE_GAIN_MS: f64 = 0.03;

/// Device-agnostic multi-queue cost & critical-path overlap estimator driven by
/// exponentially smoothed hardware pass timestamps, with analytical cold-start priors.
#[derive(Default)]
pub(super) struct PassCostHistory {
    by_pass: [HashMap<Box<str>, f64>; 16],
    by_phase: [Option<f64>; 16],
    last_multi_queue: bool,
    single_submit_ms: Option<f64>,
    extra_submit_ms: Option<f64>,
}

impl PassCostHistory {
    /// Learn the marginal CPU cost of issuing extra Vulkan submissions on this
    /// device. Pass timestamps cannot see time spent inside the driver's submit loop.
    pub fn observe_submission(&mut self, queues: usize, signals: usize, ms: f64) {
        if !ms.is_finite() || ms < 0. || signals == 0 {
            return;
        }
        if queues == 1 {
            let cost = ms / signals as f64;
            self.single_submit_ms = Some(
                self.single_submit_ms
                    .map_or(cost, |old| old * 0.8 + cost * 0.2),
            );
            // Age a multi-queue observation while running serially so a transient
            // driver stall cannot permanently rule out useful async work.
            if let Some(old) = &mut self.extra_submit_ms {
                *old += (SUBMIT_OVERHEAD_MS - *old) / 128.;
            }
        } else if signals > 1 {
            let base = self.single_submit_ms.unwrap_or(SUBMIT_OVERHEAD_MS);
            let cost = ((ms - base) / (signals - 1) as f64).max(0.);
            let old = self.extra_submit_ms.unwrap_or(SUBMIT_OVERHEAD_MS);
            self.extra_submit_ms = Some(old * 0.8 + cost * 0.2);
        }
    }
    pub fn observe(&mut self, passes: &[PassReport]) {
        for p in passes {
            if !p.ms.is_finite() || p.ms < 0.0 {
                continue;
            }
            if matches!(p.phase, PassPhase::Counters) && p.ms == 0.0 {
                continue;
            }
            let clamped = p.ms.clamp(0.0005, 500.0);
            let table = &mut self.by_pass[p.phase as usize];
            if let Some(ema) = table.get_mut(p.name.as_str()) {
                *ema = *ema * 0.8 + clamped * 0.2;
            } else {
                table.insert(p.name.as_str().into(), clamped);
            }
            let slot = &mut self.by_phase[p.phase as usize];
            *slot = Some(slot.map_or(clamped, |ema| ema * 0.85 + clamped * 0.15));
        }
        if self.by_pass.iter().map(HashMap::len).sum::<usize>() > 2048 {
            for table in &mut self.by_pass {
                table.clear();
            }
        }
    }

    pub fn estimate(&self, graph: &Graph, pass: &Pass) -> f64 {
        if matches!(
            pass.op,
            Op::HostRead(_) | Op::ExportBuffer(_) | Op::Counters { .. }
        ) {
            return 0.0;
        }
        if let Some(&measured) = self.by_pass[pass.phase as usize].get(pass.name.as_str()) {
            return measured;
        }
        let cold = analytical_pass_ms(graph, pass);
        match self.by_phase[pass.phase as usize] {
            Some(phase_ema) => cold * 0.65 + phase_ema * 0.35,
            None => cold,
        }
    }

    pub fn choose_queue_count(&mut self, available: usize, explicit: bool, plan: &Plan) -> usize {
        // Copy tickets record the actual submitting queue and timeline point. They can share a
        // single queue with their consumers when the graph offers little independent work.
        if explicit || available <= 1 {
            return available.max(1);
        }
        if plan.steps.len() <= 1
            || plan
                .steps
                .windows(2)
                .all(|pair| pair[1].parents.contains(&pair[0].index))
        {
            self.last_multi_queue = false;
            return 1;
        }
        let costs: Vec<f64> = plan
            .graph
            .passes
            .iter()
            .map(|p| self.estimate(&plan.graph, p))
            .collect();
        let single_ms: f64 = plan.steps.iter().map(|s| costs[s.index]).sum();
        if single_ms <= PROMOTE_GAIN_MS {
            self.last_multi_queue = false;
            return 1;
        }
        let mut queue_ready = vec![0.0_f64; available];
        let mut finish = vec![0.0_f64; plan.graph.passes.len()];
        let mut assigned = vec![0usize; plan.graph.passes.len()];
        let mut runs = 0usize;
        let mut prev_q = None;
        let mut active_mask = 0u32;
        for step in &plan.steps {
            let q = physical_queue(plan.graph.passes[step.index].queue, available);
            if costs[step.index] > 0.0 {
                active_mask |= 1 << q;
            }
            if prev_q != Some(q) {
                runs += 1;
                prev_q = Some(q);
            }
            let mut start = queue_ready[q];
            for &parent in &step.parents {
                let penalty = if assigned[parent] != q {
                    HANDOFF_MS
                } else {
                    0.0
                };
                start = start.max(finish[parent] + penalty);
            }
            let end = start + costs[step.index];
            queue_ready[q] = end;
            finish[step.index] = end;
            assigned[step.index] = q;
        }
        if active_mask.count_ones() <= 1 {
            self.last_multi_queue = false;
            return 1;
        }
        let multi_ms = queue_ready.into_iter().fold(0.0_f64, f64::max)
            + (runs.saturating_sub(1) as f64)
                * self
                    .extra_submit_ms
                    .unwrap_or(SUBMIT_OVERHEAD_MS)
                    .max(SUBMIT_OVERHEAD_MS);
        let net_gain = single_ms - multi_ms;
        let threshold = if self.last_multi_queue {
            DEMOTE_GAIN_MS
        } else {
            PROMOTE_GAIN_MS
        };
        let multi = net_gain >= threshold;
        self.last_multi_queue = multi;
        if multi { available } else { 1 }
    }
}

fn analytical_pass_ms(graph: &Graph, pass: &Pass) -> f64 {
    match &pass.op {
        Op::HostRead(_) | Op::ExportBuffer(_) | Op::Counters { .. } => 0.0,
        Op::CopyImportedBuffers { copies } => {
            let bytes: usize = copies.iter().map(|c| c.bytes).sum();
            0.02 + (bytes as f64) / 16e6
        }
        Op::UploadAtlas { spans, .. } => {
            let bytes: u64 = spans
                .iter()
                .map(|s| u64::from(s.extent[0]) * u64::from(s.extent[1]) * 4)
                .sum();
            0.02 + (bytes as f64) / 16e6
        }
        Op::ReadPixels { image, .. } | Op::WritePixels { image, .. } => {
            let pixels = graph
                .image_desc(*image)
                .map_or(0.0, |d| f64::from(d.extent[0]) * f64::from(d.extent[1]));
            0.03 + pixels / 50e6
        }
        Op::Present(_) => {
            let [w, h] = graph.output_extent();
            0.04 + (f64::from(w) * f64::from(h)) / 60e6
        }
        Op::Draw { color, .. } => {
            let pixels = graph
                .image_desc(*color)
                .map_or(0.0, |d| f64::from(d.extent[0]) * f64::from(d.extent[1]));
            0.08 + pixels * 1.2e-7
        }
        Op::Compute { groups, .. } => {
            let g = f64::from(groups[0]) * f64::from(groups[1]) * f64::from(groups[2]);
            let weight = if matches!(pass.phase, PassPhase::Denoise | PassPhase::Lighting) {
                2.5e-6
            } else {
                1.5e-6
            };
            0.02 + g * weight
        }
        Op::ComputeIndirect { .. } => 0.08,
        Op::BuildClusters { .. }
        | Op::InstantiateClusters { .. }
        | Op::MoveClusters { .. }
        | Op::BuildClusterBottom { .. } => 0.45,
        Op::BuildBlas { builds } => 0.15 + (builds.len() as f64) * 0.004,
        Op::BuildTlas { instances, .. } => 0.05 + (instances.len() as f64) * 0.002,
        Op::RayQuery { groups, .. } => {
            let g = f64::from(groups[0]) * f64::from(groups[1]) * f64::from(groups[2]);
            0.08 + g * 6e-6
        }
        Op::TraceRays { extent, .. } => 0.12 + (f64::from(extent[0]) * f64::from(extent[1])) * 4e-7,
        Op::Dlss(_) => 0.55,
    }
}

/// A command buffer never straddles a semaphore signal or a vendor call.
pub(super) struct RecordingLayout {
    pub chunks: Vec<Range<usize>>,
    submissions: Vec<(Range<usize>, Range<usize>)>,
}

pub(super) const MAX_STEPS_PER_COMMAND: usize = 32;

impl RecordingLayout {
    fn new(
        runs: Vec<Range<usize>>,
        steps: usize,
        workers: usize,
        vendor: impl Fn(usize) -> bool,
    ) -> Self {
        let max_len = steps
            .div_ceil(workers.saturating_mul(4).max(1))
            .clamp(1, MAX_STEPS_PER_COMMAND);
        let mut result = Self {
            chunks: Vec::new(),
            submissions: Vec::new(),
        };
        for run in runs {
            let first = result.chunks.len();
            let mut start = run.start;
            while start < run.end {
                let end = if vendor(start) {
                    start + 1
                } else {
                    let limit = (start + max_len).min(run.end);
                    (start + 1..limit)
                        .find(|&rank| vendor(rank))
                        .unwrap_or(limit)
                };
                result.chunks.push(start..end);
                start = end;
            }
            result.submissions.push((run, first..result.chunks.len()));
        }
        result
    }
}

/// A queue run normally shares one signal. Release the next queue at the last
/// producer it actually consumes; only the independent suffix gets its own batch.
fn submission_ranges(
    steps: &[Step],
    queue: impl Fn(&Step) -> usize,
    has_device_work: impl Fn(&Step) -> bool,
    release_ready: bool,
) -> Vec<std::ops::Range<usize>> {
    let mut ranks = vec![0; steps.len()];
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for (rank, step) in steps.iter().enumerate() {
        ranks[step.index] = rank;
        if rank == 0 || queue(step) != queue(&steps[rank - 1]) {
            runs.push(rank..rank + 1);
        } else {
            runs.last_mut().unwrap().end = rank + 1;
        }
    }
    if !release_ready {
        return runs;
    }
    let mut batches = Vec::with_capacity(runs.len());
    for (i, run) in runs.iter().enumerate() {
        let last_producer = runs.get(i + 1).and_then(|next| {
            steps[next.clone()]
                .iter()
                .flat_map(|s| &s.parents)
                .map(|&id| ranks[id])
                .filter(|rank| run.contains(rank))
                .max()
        });
        if let Some(cut) = last_producer
            .map(|rank| rank + 1)
            .filter(|&cut| steps[cut..run.end].iter().any(&has_device_work))
        {
            batches.push(run.start..cut);
            batches.push(cut..run.end);
        } else {
            batches.push(run.clone());
        }
    }
    batches
}

/// A signal/wait provides availability and visibility for a buffer read on another
/// physical queue. Preserve image transitions, host visibility, and frame-external
/// producers. Aliasing barriers are installed after this pass.
pub(super) fn remove_semaphore_covered_reads(plan: &mut Plan, queue_count: usize) {
    if queue_count == 1 {
        return;
    }
    let mut writer = vec![None; plan.graph.resources.len()];
    for step in &mut plan.steps {
        let queue = physical_queue(plan.graph.passes[step.index].queue, queue_count);
        step.barriers.retain(|barrier| {
            barrier.to.writes()
                || plan.graph.split_buffer(barrier.resource)
                || barrier.to == Access::HostRead
                || plan.graph.image_desc(barrier.resource).is_some()
                || !writer[barrier.resource.0].is_some_and(|(producer, source)| {
                    source != queue && step.parents.contains(&producer)
                })
        });
        for &(r, access) in &plan.pass_uses[step.index] {
            if access.writes() {
                writer[r.0] = Some((step.index, queue));
            }
        }
    }
}

/// Queues in one universal family share ownership of all frame resources. Each physical
/// queue has its own monotonically increasing semaphore, including on two-queue devices.
pub(super) struct Timelines {
    pub(super) generation: u64,
    gpu: Arc<Gpu>,
    sems: Vec<vk::Semaphore>,
    values: Vec<u64>,
    pub(super) histories: HashMap<u64, Vec<u64>>,
    pub(super) cost_history: PassCostHistory,
    release_ready: bool,
}
impl Timelines {
    pub fn new(g: &Arc<Gpu>) -> Result<Self> {
        let release_ready = match std::env::var("RENDER_LAB_GPU_BATCHING").as_deref() {
            Ok("compact") | Err(std::env::VarError::NotPresent) => false,
            Ok("release") => true,
            _ => anyhow::bail!("RENDER_LAB_GPU_BATCHING must be release or compact"),
        };
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let mut result = Self {
            generation: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            release_ready,
            gpu: g.clone(),
            sems: vec![],
            histories: HashMap::new(),
            cost_history: Default::default(),
            values: vec![0; g.queues.len()],
        };
        for _ in &g.queues {
            let mut ty =
                vk::SemaphoreTypeCreateInfo::builder().semaphore_type(vk::SemaphoreType::TIMELINE);
            result.sems.push(unsafe {
                g.dev.create_semaphore(
                    &vk::SemaphoreCreateInfo::builder().push_next(&mut ty),
                    None,
                )?
            });
        }
        Ok(result)
    }
    pub fn point_complete(&self, q: usize, point: u64) -> Result<bool> {
        Ok(unsafe { self.gpu.dev.get_semaphore_counter_value(self.sems[q])? } >= point)
    }
    pub fn submit_moves(
        &mut self,
        cmd: vk::CommandBuffer,
        moves: &[stream_pool::Move],
    ) -> Result<(usize, u64)> {
        let q = physical_queue(Queue::Transfer, self.sems.len());
        let value = self.values[q] + 1;
        let mut needed = vec![0u64; self.sems.len()];
        for m in moves {
            for (src, point) in m.uploaded.into_iter().chain(
                m.from
                    .copy_ready
                    .get()
                    .filter(|(gen_id, _, _)| *gen_id == self.generation)
                    .map(|&(_, q, v)| (q, v)),
            ) {
                needed[src] = needed[src].max(point);
            }
        }
        let waits: Vec<_> = needed
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .map(|(src, &v)| {
                vk::SemaphoreSubmitInfo::builder()
                    .semaphore(self.sems[src])
                    .value(v)
                    .stage_mask(Stage::COPY)
                    .build()
            })
            .collect();
        let signal = [vk::SemaphoreSubmitInfo::builder()
            .semaphore(self.sems[q])
            .value(value)
            .stage_mask(Stage::ALL_COMMANDS)];
        let commands = [vk::CommandBufferSubmitInfo::builder().command_buffer(cmd)];
        let info = vk::SubmitInfo2::builder()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&commands)
            .signal_semaphore_infos(&signal);
        unsafe {
            self.gpu
                .dev
                .queue_submit2(self.gpu.queues[q], &[info], vk::Fence::null())?;
        }
        self.values[q] = value;
        Ok((q, value))
    }
    pub fn recording_layout(&self, p: &Plan, workers: usize) -> RecordingLayout {
        let queue = |step: &Step| {
            physical_queue(
                p.graph.passes[step.index].queue,
                self.sems.len().min(p.queue_limit),
            )
        };
        let device_work = |step: &Step| {
            !matches!(
                p.graph.passes[step.index].op,
                Op::HostRead(_) | Op::ExportBuffer(_) | Op::Counters { .. }
            )
        };
        RecordingLayout::new(
            submission_ranges(&p.steps, queue, device_work, self.release_ready),
            p.steps.len(),
            workers,
            |rank| {
                matches!(
                    p.graph.passes[p.steps[rank].index].op,
                    Op::Dlss(_) | Op::Present(_)
                )
            },
        )
    }
    pub fn submit(
        &mut self,
        g: &Gpu,
        p: &FrameSubmission,
        recorders: &[Recorder],
        layout: &RecordingLayout,
        resources: &[Physical],
        image: Option<present::Acquired>,
    ) -> Result<Vec<Arc<frame::QueueBatch>>> {
        let queue = |step: &Step| {
            physical_queue(
                p.graph.passes[step.index].queue,
                g.queues.len().min(p.queue_limit),
            )
        };
        // Snapshot prior signal points without discarding grace-retained views' histories.
        let previous = self.histories.clone();
        let uses = &p.pass_uses;
        let mut signals = vec![(0, 0u64); p.steps.len()];
        let mut covered = vec![vec![(0u64, Stage::empty()); g.queues.len()]; g.queues.len()];
        let mut batches = Vec::with_capacity(p.steps.len());
        for (range, commands) in &layout.submissions {
            let (start, end) = (range.start, range.end);
            let q = queue(&p.steps[start]);
            self.values[q] += 1;
            let value = self.values[q];
            let mut needed = vec![(0u64, Stage::empty()); g.queues.len()];
            let mut require = |src: usize, value: u64, stage: Stage| {
                if value != 0 {
                    needed[src].0 = needed[src].0.max(value);
                    needed[src].1 |= stage;
                }
            };
            let mut present = false;
            for step in &p.steps[start..end] {
                if let Op::BuildBlas { ref builds } = p.graph.passes[step.index].op {
                    for b in builds {
                        if let Physical::StaticBlas { blas, .. } = &resources[b.output.0]
                            && let Some(&(src, value)) = blas.ready.get()
                            && src != q
                        {
                            require(src, value, Stage::ALL_COMMANDS);
                        }
                    }
                }
                for &parent in &step.parents {
                    let (src, v) = signals[parent];
                    if src != q {
                        let pass = &p.graph.passes[step.index];
                        let parent_uses = &uses[parent];
                        let stages = if parent_uses.len() > 8 && uses[step.index].len() > 8 {
                            let mut by_res: HashMap<Resource, bool> =
                                HashMap::with_capacity(parent_uses.len());
                            for &(prior, source) in parent_uses {
                                by_res
                                    .entry(prior)
                                    .and_modify(|writes| *writes |= source.writes())
                                    .or_insert(source.writes());
                            }
                            uses[step.index]
                                .iter()
                                .filter(|(r, access)| {
                                    by_res.get(r).is_some_and(|&prior_writes| {
                                        prior_writes
                                            || access.writes()
                                            || p.graph.image_desc(*r).is_some()
                                    })
                                })
                                .fold(Stage::empty(), |stages, (_, a)| stages | wait_stage(*a))
                        } else {
                            uses[step.index]
                                .iter()
                                .filter(|(r, access)| {
                                    let root_r = *r;
                                    parent_uses.iter().any(|(prior, source)| {
                                        *prior == root_r
                                            && (source.writes()
                                                || access.writes()
                                                || p.graph.image_desc(*r).is_some())
                                    })
                                })
                                .fold(Stage::empty(), |stages, (_, a)| stages | wait_stage(*a))
                        };
                        require(
                            src,
                            v,
                            if stages.is_empty() || pass.after.contains(&parent) {
                                Stage::ALL_COMMANDS
                            } else {
                                stages
                            },
                        );
                    }
                }
                for &(r, a) in &uses[step.index] {
                    if let Physical::Range(range) = &resources[r.0]
                        && let Some(&(generation, src, point)) = range.copy_ready.get()
                        && generation == self.generation
                    {
                        require(src, point, wait_stage(a));
                    }
                    if let Some(page) = p.residency.physical_pages.get(&r)
                        && let Some((src, point)) = page.wait_point(self.generation)
                    {
                        require(src, point, wait_stage(a));
                    }
                    if let Some(key) = p.graph.resource_meta[r.0].history_key {
                        if let Some(prior) = previous.get(&key) {
                            for (src, &point) in prior.iter().enumerate() {
                                require(src, point, wait_stage(a));
                            }
                        }
                        self.histories
                            .entry(key)
                            .or_insert_with(|| vec![0; g.queues.len()])[q] = value;
                    }
                }
                signals[step.index] = (q, value);
                present |= matches!(p.graph.passes[step.index].op, Op::Present(_));
            }
            let sem = |s, v, stage| {
                vk::SemaphoreSubmitInfo::builder()
                    .semaphore(s)
                    .value(v)
                    .stage_mask(stage)
                    .build()
            };
            let mut waits = vec![];
            #[cfg(lab_directstorage)]
            {
                let mut external = HashMap::<_, u64>::new();
                for step in &p.steps[start..end] {
                    if let Op::CopyImportedBuffers { copies } = &p.graph.passes[step.index].op {
                        for copy in copies {
                            if let Physical::External(import) = &resources[copy.src.0] {
                                let wait = external.entry(import.semaphore).or_default();
                                *wait = (*wait).max(import.point);
                            }
                        }
                    }
                }
                waits.extend(
                    external
                        .into_iter()
                        .map(|(handle, point)| sem(handle, point, Stage::COPY)),
                );
            }
            let mut sources = vec![];
            for (src, &(v, stages)) in needed.iter().enumerate() {
                let (done, mask) = &mut covered[q][src];
                if v == 0
                    || (*done >= v && (mask.contains(stages) || mask.contains(Stage::ALL_COMMANDS)))
                {
                    continue;
                }
                waits.push(sem(self.sems[src], v, stages));
                sources.push((src, v));
                if v > *done {
                    *mask = stages;
                    *done = v;
                } else if v == *done {
                    *mask |= stages;
                }
            }
            let batch = Arc::new(frame::QueueBatch {
                queue: q,
                signal: value,
                waits: sources,
            });
            batches.extend(std::iter::repeat_n(batch, end - start));
            let mut signal = vec![sem(self.sems[q], value, Stage::ALL_COMMANDS)];
            if let Some(img) = image.filter(|_| present) {
                // The acquire must also order the initial layout transition.
                waits.push(sem(img.available, 0, Stage::ALL_COMMANDS));
                signal.push(sem(img.finished, 0, Stage::ALL_COMMANDS));
            }
            let cmds = recorders[commands.clone()]
                .iter()
                .map(|r| {
                    vk::CommandBufferSubmitInfo::builder()
                        .command_buffer(r.cmd)
                        .build()
                })
                .collect::<Vec<_>>();
            let info = vk::SubmitInfo2::builder()
                .wait_semaphore_infos(&waits)
                .signal_semaphore_infos(&signal)
                .command_buffer_infos(&cmds)
                .build();
            unsafe {
                g.dev
                    .queue_submit2(g.queues[q], &[info], vk::Fence::null())?;
            }
        }
        if !p.residency.upload_sources.is_empty() {
            for step in &p.steps {
                if let Op::CopyImportedBuffers { copies } = &p.graph.passes[step.index].op {
                    let (queue, point) = signals[step.index];
                    for copy in copies {
                        let (_, ticket) = &p.residency.upload_sources[&copy.src];
                        ticket.submitted(self.generation, queue, point);
                    }
                }
            }
        }
        Ok(batches)
    }
    /// Query each contributing queue at most once, independent of unrelated render completion.
    pub fn publish_stream_copies(&self, pending: &VecDeque<Submitted>) -> Result<()> {
        if !pending
            .iter()
            .any(|frame| !frame.plan.residency.upload_sources.is_empty())
        {
            return Ok(());
        }
        let mut completed = vec![None; self.sems.len()];
        for ticket in pending
            .iter()
            .flat_map(|frame| frame.plan.residency.upload_sources.values().map(|(_, t)| t))
        {
            let lease = &ticket.lease;
            if lease.is_complete() || lease.failed() {
                continue;
            }
            let Some((queue, point)) = lease.wait_point(self.generation) else {
                continue;
            };
            let value = match completed[queue] {
                Some(value) => value,
                None => {
                    let value =
                        unsafe { self.gpu.dev.get_semaphore_counter_value(self.sems[queue])? };
                    completed[queue] = Some(value);
                    value
                }
            };
            if point <= value {
                ticket.finish();
            }
        }
        Ok(())
    }
    pub fn targets(&self) -> Vec<u64> {
        self.values.clone()
    }
    pub fn ready(&self, g: &Gpu, values: &[u64]) -> Result<bool> {
        for (&semaphore, &value) in self.sems.iter().zip(values) {
            if value != 0 && unsafe { g.dev.get_semaphore_counter_value(semaphore)? } < value {
                return Ok(false);
            }
        }
        Ok(true)
    }
    pub fn retire(&self, g: &Gpu, values: &[u64]) -> Result<()> {
        unsafe {
            g.dev.wait_semaphores(
                &vk::SemaphoreWaitInfo::builder()
                    .semaphores(&self.sems)
                    .values(values),
                u64::MAX,
            )?;
        }
        Ok(())
    }
}
pub(super) fn physical_queue(queue: Queue, count: usize) -> usize {
    match queue {
        Queue::Graphics => 0,
        Queue::Compute => 1.min(count - 1),
        Queue::Transfer if count > 2 => 2,
        Queue::Transfer => 0,
    }
}
fn wait_stage(access: Access) -> Stage {
    let stage = record::scope(access).0;
    if stage == Stage::HOST {
        Stage::ALL_COMMANDS
    } else {
        stage
    }
}
impl Drop for Timelines {
    fn drop(&mut self) {
        unsafe {
            for &s in &self.sems {
                self.gpu.dev.destroy_semaphore(s, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_upload_can_use_the_consumer_queue() -> Result<()> {
        use crate::streaming::{PAGE_BYTES, Package, Streamer};
        let temp = tempfile::tempdir()?;
        let package = Package::cook(
            &temp.path().join("serial.pages"),
            vec![vec![vec![7; 4], vec![7; PAGE_BYTES]]],
        )?;
        let mut stream = Streamer::new(package, Default::default())?;
        stream.set_minimum(0, 1)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let mut g = Graph::new([1, 1]);
            let mut residency = FrameResidency::default();
            residency.bind_stream_for_test(&mut g, &mut stream, None);
            if !residency.upload_sources.is_empty() {
                let plan = g.compile_frame()?;
                let mut history = PassCostHistory::default();
                assert_eq!(history.choose_queue_count(3, false, &plan), 1);
                assert_eq!(history.choose_queue_count(3, true, &plan), 3);
                return Ok(());
            }
            anyhow::ensure!(
                std::time::Instant::now() < deadline,
                "timed out waiting for the upload"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn queue_policy_preserves_explicit_replay_and_models_overlap_with_telemetry() -> Result<()> {
        let make_serial = || -> Result<Plan> {
            let mut g = Graph::new([1920, 1080]);
            for _ in 0..3 {
                let id = g.pass(
                    "dispatch",
                    Op::Compute {
                        program: Dispatch {
                            shader: Shader::Compute(&[]),
                            bindings: vec![],
                            push: vec![],
                        },
                        groups: [64, 64, 1],
                    },
                );
                if id != 0 {
                    g.passes[id].after.push(id - 1);
                }
            }
            g.compile()
        };
        let make_chained_pipeline = || -> Result<Plan> {
            let mut g = Graph::new([1920, 1080]);
            let color = g.resource("color", Storage::Color);
            let depth = g.resource("depth", Storage::Depth);
            let draw = g.pass(
                "raster",
                Op::Draw {
                    program: Dispatch {
                        shader: Shader::Mesh(&[], &[]),
                        bindings: vec![],
                        push: vec![],
                    },
                    color,
                    depth,
                    clear: true,
                    count: DrawCount::Mesh([16, 1, 1]),
                },
            );
            let setup = g.pass(
                "tiny setup",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![],
                        push: vec![],
                    },
                    groups: [1, 1, 1],
                },
            );
            let shade = g.pass_in(
                PassPhase::Denoise,
                "denoise",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![(depth, Access::ComputeSample)],
                        push: vec![],
                    },
                    groups: [240, 135, 1],
                },
            );
            g.passes[shade].after.extend([draw, setup]);
            let out = g.input("out", vec![0; 1920 * 1080 * 4]);
            let present = g.pass("present", Op::Present(out));
            g.passes[present].after.push(shade);
            g.compile()
        };
        let make_parallel = || -> Result<Plan> {
            let mut g = Graph::new([1920, 1080]);
            let color = g.resource("color", Storage::Color);
            let depth = g.resource("depth", Storage::Depth);
            g.pass(
                "heavy raster",
                Op::Draw {
                    program: Dispatch {
                        shader: Shader::Mesh(&[], &[]),
                        bindings: vec![],
                        push: vec![],
                    },
                    color,
                    depth,
                    clear: true,
                    count: DrawCount::Mesh([256, 1, 1]),
                },
            );
            g.pass_in(
                PassPhase::Denoise,
                "async compute",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![],
                        push: vec![],
                    },
                    groups: [512, 512, 1],
                },
            );
            g.compile()
        };

        let mut history = PassCostHistory::default();
        let serial = make_serial()?;
        assert_eq!(history.choose_queue_count(3, false, &serial), 1);
        assert_eq!(history.choose_queue_count(3, true, &serial), 3);

        // Chained Graphics -> Compute -> Graphics with negligible overlap collapses to 1 queue on any GPU.
        let chained = make_chained_pipeline()?;
        assert_eq!(history.choose_queue_count(3, false, &chained), 1);

        // Genuine independent Graphics + Compute overlap promotes to multi-queue.
        let parallel = make_parallel()?;
        assert_eq!(history.choose_queue_count(3, false, &parallel), 3);

        let mut slow_driver = PassCostHistory::default();
        slow_driver.observe_submission(1, 1, 0.3);
        for _ in 0..16 {
            slow_driver.observe_submission(3, 4, 9.);
        }
        assert_eq!(slow_driver.choose_queue_count(3, false, &parallel), 1);
        assert_eq!(slow_driver.choose_queue_count(3, true, &parallel), 3);
        for _ in 0..2048 {
            slow_driver.observe_submission(1, 1, 0.3);
        }
        assert_eq!(slow_driver.choose_queue_count(3, false, &parallel), 3);

        // Feeding GPU timestamp reports showing async compute actually takes 0.002 ms demotes back to 1 queue.
        let dummy_batch = Arc::new(frame::QueueBatch {
            queue: 0,
            signal: 1,
            waits: vec![],
        });
        for _ in 0..24 {
            history.observe(&[
                PassReport {
                    batch: dummy_batch.clone(),
                    interval: None,
                    phase: PassPhase::Raster,
                    queue: Queue::Graphics,
                    op: "Draw",
                    name: "heavy raster".into(),
                    parents: vec![],
                    barrier_count: 0,
                    barriers: vec![],
                    resources: vec![],
                    ms: 0.40,
                },
                PassReport {
                    batch: dummy_batch.clone(),
                    interval: None,
                    phase: PassPhase::Denoise,
                    queue: Queue::Compute,
                    op: "Compute",
                    name: "async compute".into(),
                    parents: vec![],
                    barrier_count: 0,
                    barriers: vec![],
                    resources: vec![],
                    ms: 0.002,
                },
            ]);
        }
        assert_eq!(history.choose_queue_count(3, false, &parallel), 1);
        Ok(())
    }

    #[test]
    fn recording_chunks_cover_every_pass_without_crossing_signals_or_sdk_calls() {
        let runs = vec![0..69, 69..121, 121..132];
        let layout = RecordingLayout::new(runs.clone(), 132, 1, |rank| rank == 41 || rank == 70);
        assert_eq!(
            layout.chunks.iter().cloned().flatten().collect::<Vec<_>>(),
            (0..132).collect::<Vec<_>>()
        );
        assert!(
            layout
                .chunks
                .iter()
                .all(|range| range.len() <= MAX_STEPS_PER_COMMAND)
        );
        assert!(layout.chunks.contains(&(41..42)) && layout.chunks.contains(&(70..71)));
        for ((steps, chunks), run) in layout.submissions.iter().zip(runs) {
            assert_eq!(*steps, run);
            assert_eq!(layout.chunks[chunks.start].start, run.start);
            assert_eq!(layout.chunks[chunks.end - 1].end, run.end);
        }
    }

    #[test]
    fn signal_after_last_producer_needed_by_the_entire_next_queue_run() {
        // Submission ranks deliberately differ from registration IDs.
        let mut steps = [
            (2, vec![]),
            (0, vec![]),
            (4, vec![]),
            (1, vec![2]),
            (3, vec![0]),
        ]
        .map(|(index, parents)| Step {
            index,
            parents,
            barriers: vec![],
        });
        let queue = |s: &Step| usize::from([1, 3].contains(&s.index));
        assert_eq!(
            submission_ranges(&steps, queue, |_| true, true),
            [0..2, 2..3, 3..5]
        );
        assert_eq!(
            submission_ranges(&steps, queue, |s| s.index != 4, true),
            [0..3, 3..5]
        );
        assert_eq!(
            submission_ranges(&steps, queue, |_| true, false),
            [0..3, 3..5]
        );
        steps[4].parents.push(4);
        assert_eq!(
            submission_ranges(&steps, queue, |_| true, true),
            [0..3, 3..5]
        );
        let single = submission_ranges(&steps, |_| 0, |_| true, true);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0], 0..5);
    }

    #[test]
    fn semaphore_covers_only_device_reads_on_distinct_physical_queues() -> Result<()> {
        for queues in 1..=3 {
            let mut g = Graph::new([1, 1]);
            let r = g.input("values", vec![0; 16]);
            for (queue, access) in [
                (Queue::Graphics, Access::ComputeWrite),
                (Queue::Transfer, Access::ComputeRead),
                (Queue::Compute, Access::ComputeRead),
            ] {
                let i = g.pass(
                    "dispatch",
                    Op::Compute {
                        program: Dispatch {
                            shader: Shader::Compute(&[]),
                            bindings: vec![(r, access)],
                            push: vec![],
                        },
                        groups: [1; 3],
                    },
                );
                g.passes[i].queue = queue;
            }
            g.pass("readback", Op::HostRead(r));
            let mut plan = g.compile()?;
            remove_semaphore_covered_reads(&mut plan, queues);
            let barrier = |id| {
                plan.steps
                    .iter()
                    .find(|s| s.index == id)
                    .unwrap()
                    .barriers
                    .len()
            };
            assert_eq!(barrier(1), usize::from(queues < 3));
            assert_eq!(barrier(2), usize::from(queues == 1));
            assert_eq!(barrier(3), 1);
        }
        Ok(())
    }
}
