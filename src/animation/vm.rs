//! Two-phase UAF virtual machine (`IUpdate` -> `EvaluationPlan` -> `IEvaluate`) and TRS pose kernels.
use super::{
    data_interface::{InjectedPose, MoverDataInterface, ParamValue, ParameterBag, SimLod},
    graph::{LayerSource, Operation, PoseProgram, RotationLayer, compile_mask_into, find_clip},
    pose::TransformTRS,
    rig::{RigMap, RigPose},
    sync::SyncGroupTable,
};
use anyhow::{Result, ensure};
use glam::Quat;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range, sync::Arc};

pub use super::sampling::SamplePair;

#[derive(Clone, Debug)]
pub enum ResolvedSource {
    Single(SamplePair),
    Blend2(SamplePair, SamplePair, f32),
}

/// Resolved additive pose evaluation descriptor produced by `IUpdate`.
#[derive(Clone, Debug)]
pub struct AdditiveTask {
    pub source: SamplePair,
    pub reference_pose: usize,
    pub scale: f32,
    pub channels: Vec<(usize, f32)>,
}

/// Bytecode instruction produced by UAF `IUpdate` for allocation-free `IEvaluate` execution.
#[derive(Clone, Debug)]
pub enum EvalTask {
    MaskedOverlay {
        source: ResolvedSource,
        channels: Vec<(usize, f32)>,
    },
    BlendRun {
        blend_slot: usize,
        layers: Vec<(ResolvedSource, usize, f32)>,
    },
    Additive(AdditiveTask),
    Inertialize,
    /// Host-registered procedural operator `program.procedural_nodes()[node]`.
    Procedural {
        node: usize,
    },
}

/// Persistent per-instance normalized cycle phases (`[0.0, 1.0)`) for `BlendSpace1D` layers.
/// Integrating phase incrementally prevents foot-phase jumps when the blend parameter changes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerPhases {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<f32>,
}

impl LayerPhases {
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    fn advance_slot(
        &mut self,
        slot: usize,
        eff_speed: f32,
        eff_len: f32,
        sync_phase: Option<f32>,
        ctx: &UpdateContext<'_>,
    ) -> f32 {
        if self.slots.len() <= slot {
            self.slots.resize(slot + 1, f32::NAN);
        }
        if let Some(p) = sync_phase {
            let norm = p.rem_euclid(1.0);
            self.slots[slot] = norm;
            return norm;
        }
        let denom = eff_len.max(1.);
        if !self.slots[slot].is_finite() {
            let seeded = ((ctx.seconds * f64::from(ctx.hz) * f64::from(eff_speed))
                / f64::from(denom))
            .rem_euclid(1.0) as f32;
            self.slots[slot] = seeded;
            return seeded;
        }
        if ctx.dt > 0. {
            self.slots[slot] =
                (self.slots[slot] + ctx.dt * ctx.hz * eff_speed / denom).rem_euclid(1.0);
        }
        self.slots[slot]
    }
}

/// Reusable compiled execution plan populated by `PoseProgram::update` (`IUpdate`) and run by `IEvaluate`.
#[derive(Default)]
pub struct EvaluationPlan {
    pub tasks: Vec<EvalTask>,
    masks: Vec<Vec<(usize, f32)>>,
    blends: Vec<Vec<(ResolvedSource, usize, f32)>>,
}

/// Context passed to custom [`PoseOperator`] implementations during UAF `IEvaluate`.
pub struct ProceduralContext<'a> {
    pub dt: f32,
    pub mover: &'a MoverDataInterface,
    pub params: &'a ParameterBag,
    pub defaults: &'a BTreeMap<String, ParamValue>,
}

/// Open, host-registered procedural pose operator evaluated in stack order during `IEvaluate`.
pub trait PoseOperator: Send + Sync {
    fn apply(&self, pose: &mut RigPose<'_>, ctx: &ProceduralContext<'_>) -> Result<()>;
}

/// Shared simulation resource key for host-registered custom [`PoseOperator`]s.
pub const PROCEDURAL_REGISTRY: &str = "engine.animation.procedural_registry";

/// Registry mapping procedural node names (e.g. `"look_at"`, `"recoil"`, `"aim_offset"`)
/// to stateless or internally synchronized [`PoseOperator`] implementations.
#[derive(Default, Clone)]
pub struct ProceduralRegistry {
    operators: BTreeMap<String, Arc<dyn PoseOperator>>,
}

impl ProceduralRegistry {
    pub fn register(
        &mut self,
        name: impl Into<String>,
        operator: Arc<dyn PoseOperator>,
    ) -> &mut Self {
        self.operators.insert(name.into(), operator);
        self
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn PoseOperator>> {
        self.operators.get(name)
    }

    pub fn apply(
        &self,
        name: &str,
        pose: &mut RigPose<'_>,
        ctx: &ProceduralContext<'_>,
    ) -> Result<bool> {
        let Some(op) = self.operators.get(name) else {
            return Ok(false);
        };
        op.apply(pose, ctx)?;
        Ok(true)
    }
}

/// Context passed to UAF `IUpdate` traversal before pose generation.
pub struct UpdateContext<'a> {
    pub seconds: f64,
    pub dt: f32,
    pub hz: f32,
    pub params: &'a ParameterBag,
    pub mover: &'a MoverDataInterface,
    pub sync_groups: &'a SyncGroupTable,
    pub injections: &'a BTreeMap<String, InjectedPose>,
    pub channels: &'a [String],
    pub clips: &'a [(Range<usize>, String)],
}

impl PoseProgram {
    pub fn defaults(&self) -> &BTreeMap<String, ParamValue> {
        &self.defaults
    }

    fn resolve_layer_source(
        &self,
        layer: &RotationLayer,
        phases: &mut LayerPhases,
        ctx: &UpdateContext<'_>,
    ) -> ResolvedSource {
        let sync_phase = layer
            .sync_group
            .as_deref()
            .and_then(|g| ctx.sync_groups.phase(g));
        match &layer.source {
            LayerSource::Clip { frames, speed } => ResolvedSource::Single(SamplePair::from_frames(
                frames,
                ctx.seconds,
                ctx.hz,
                *speed,
                sync_phase,
            )),
            LayerSource::BlendSpace1D { parameter, samples } => {
                let x = ctx
                    .params
                    .float(parameter, &self.defaults)
                    .or_else(|| ctx.mover.builtin_float(parameter))
                    .unwrap_or(samples[0].position);
                let slot = layer.phase_slot;
                let single_sample = |s: &super::graph::CompiledSample1D,
                                     phases: &mut LayerPhases|
                 -> ResolvedSource {
                    let phase = slot.map_or(sync_phase, |k| {
                        Some(phases.advance_slot(
                            k,
                            s.speed,
                            s.frames.len() as f32,
                            sync_phase,
                            ctx,
                        ))
                    });
                    ResolvedSource::Single(SamplePair::from_frames(
                        &s.frames,
                        ctx.seconds,
                        ctx.hz,
                        s.speed,
                        phase,
                    ))
                };
                if samples.len() == 1 || x <= samples[0].position {
                    return single_sample(&samples[0], phases);
                }
                let last = samples.last().unwrap();
                if x >= last.position {
                    return single_sample(last, phases);
                }
                let hi_idx = samples.partition_point(|s| s.position < x);
                let (lo, hi) = (&samples[hi_idx - 1], &samples[hi_idx]);
                let alpha = ((x - lo.position) / (hi.position - lo.position)).clamp(0., 1.);
                let eff_len = lo.frames.len() as f32
                    + (hi.frames.len() as f32 - lo.frames.len() as f32) * alpha;
                let eff_speed = lo.speed + (hi.speed - lo.speed) * alpha;
                let blended_phase = match slot {
                    Some(k) => phases.advance_slot(k, eff_speed, eff_len, sync_phase, ctx),
                    None => sync_phase.unwrap_or_else(|| {
                        ((ctx.seconds * f64::from(ctx.hz) * f64::from(eff_speed))
                            / f64::from(eff_len.max(1.)))
                        .rem_euclid(1.0) as f32
                    }),
                };
                let a = SamplePair::from_frames(
                    &lo.frames,
                    ctx.seconds,
                    ctx.hz,
                    lo.speed,
                    Some(blended_phase),
                );
                let b = SamplePair::from_frames(
                    &hi.frames,
                    ctx.seconds,
                    ctx.hz,
                    hi.speed,
                    Some(blended_phase),
                );
                ResolvedSource::Blend2(a, b, alpha)
            }
        }
    }

    /// UAF `IUpdate` phase: resolves parameters, BlendSpaces (with phase continuity in `phases`),
    /// SyncGroups, Injections, and SimLod into `plan`.
    pub fn update(
        &self,
        plan: &mut EvaluationPlan,
        phases: &mut LayerPhases,
        ctx: &UpdateContext<'_>,
    ) -> Result<()> {
        #[cfg(test)]
        let _timer = crate::cpu_probe::time("Display build evaluation plan");
        for task in plan.tasks.drain(..) {
            match task {
                EvalTask::MaskedOverlay { mut channels, .. }
                | EvalTask::Additive(AdditiveTask { mut channels, .. }) => {
                    channels.clear();
                    plan.masks.push(channels);
                }
                EvalTask::BlendRun { mut layers, .. } => {
                    layers.clear();
                    plan.blends.push(layers);
                }
                _ => (),
            }
        }
        if phases.slots.len() > self.phase_slots {
            phases.slots.truncate(self.phase_slots);
        }
        let lod = ctx.mover.sim_lod;
        let mut blend_slot = 0usize;

        for op in &self.ops {
            match op {
                Operation::BaseOverride(layer) => {
                    let w =
                        layer.resolve_weight(ctx.seconds, ctx.params, &self.defaults, ctx.mover);
                    if w > 0. {
                        let mut channels = plan.masks.pop().unwrap_or_default();
                        channels.extend(layer.channels.iter().map(|&(c, cw)| (c, cw * w)));
                        plan.tasks.push(EvalTask::MaskedOverlay {
                            source: self.resolve_layer_source(layer, phases, ctx),
                            channels,
                        });
                    }
                }
                Operation::Blend(layers) => {
                    let current_slot = blend_slot;
                    blend_slot += 1;
                    if lod == SimLod::Coarse {
                        continue;
                    }
                    let mut active = plan.blends.pop().unwrap_or_default();
                    for (layer_idx, layer) in layers.iter().enumerate() {
                        let w = layer.resolve_weight(
                            ctx.seconds,
                            ctx.params,
                            &self.defaults,
                            ctx.mover,
                        );
                        if w > 0. {
                            active.push((
                                self.resolve_layer_source(layer, phases, ctx),
                                layer_idx,
                                w,
                            ));
                        }
                    }
                    if !active.is_empty() {
                        plan.tasks.push(EvalTask::BlendRun {
                            blend_slot: current_slot,
                            layers: active,
                        });
                    } else {
                        plan.blends.push(active);
                    }
                }
                Operation::Additive(add) => {
                    if lod == SimLod::Coarse {
                        continue;
                    }
                    let param_scale = match &add.weight_param {
                        None => 1.,
                        Some(name) => ctx
                            .params
                            .float(name, &self.defaults)
                            .or_else(|| ctx.mover.builtin_float(name))
                            .unwrap_or(1.)
                            .clamp(0., 1.),
                    };
                    let scale = add.weight * param_scale;
                    if scale > 0. {
                        let sync_phase = add
                            .sync_group
                            .as_deref()
                            .and_then(|g| ctx.sync_groups.phase(g));
                        let mut channels = plan.masks.pop().unwrap_or_default();
                        channels.extend_from_slice(&add.channels);
                        plan.tasks.push(EvalTask::Additive(AdditiveTask {
                            source: SamplePair::from_frames(
                                &add.frames,
                                ctx.seconds,
                                ctx.hz,
                                add.speed,
                                sync_phase,
                            ),
                            reference_pose: add.frames.start + add.reference_frame,
                            scale,
                            channels,
                        }));
                    }
                }
                Operation::InjectionSite { slot } => {
                    if lod != SimLod::Coarse
                        && let Some(injected) = ctx.injections.get(slot)
                    {
                        push_injection_task(plan, injected, ctx)?;
                    }
                }
                Operation::Inertialize => plan.tasks.push(EvalTask::Inertialize),
                Operation::Procedural { node, max_lod } => {
                    if lod <= *max_lod {
                        plan.tasks.push(EvalTask::Procedural { node: *node });
                    }
                }
            }
        }
        Ok(())
    }
}

fn push_injection_task(
    plan: &mut EvaluationPlan,
    injected: &InjectedPose,
    ctx: &UpdateContext<'_>,
) -> Result<()> {
    match injected {
        InjectedPose::MaskedClip {
            clip,
            speed,
            weight,
            mask,
            sync_group,
        } => {
            let frames = find_clip(ctx.clips, clip)?;
            let mut channels = plan.masks.pop().unwrap_or_default();
            compile_mask_into(&mut channels, mask, *weight, ctx.channels, false)?;
            if !channels.is_empty() {
                let sync_phase = sync_group.as_deref().and_then(|g| ctx.sync_groups.phase(g));
                plan.tasks.push(EvalTask::MaskedOverlay {
                    source: ResolvedSource::Single(SamplePair::from_frames(
                        &frames,
                        ctx.seconds,
                        ctx.hz,
                        *speed,
                        sync_phase,
                    )),
                    channels,
                });
            } else {
                plan.masks.push(channels);
            }
        }
        InjectedPose::AdditiveClip {
            clip,
            reference_frame,
            speed,
            weight,
            mask,
        } => {
            let frames = find_clip(ctx.clips, clip)?;
            ensure!(
                *reference_frame < frames.len(),
                "injected additive reference_frame out of bounds"
            );
            let mut channels = plan.masks.pop().unwrap_or_default();
            compile_mask_into(&mut channels, mask, 1.0, ctx.channels, true)?;
            if *weight > 0. && !channels.is_empty() {
                plan.tasks.push(EvalTask::Additive(AdditiveTask {
                    source: SamplePair::from_frames(&frames, ctx.seconds, ctx.hz, *speed, None),
                    reference_pose: frames.start + *reference_frame,
                    scale: (*weight).clamp(0., 1.),
                    channels,
                }));
            } else {
                plan.masks.push(channels);
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct SampledFrame {
    key: Option<(usize, usize, u32)>,
    rotations: Vec<Option<Quat>>,
}

/// Two-entry MRU frame-pair cache letting adjacent layers reuse slerped clip rotations.
#[derive(Default)]
pub struct SampleCache {
    frames: [SampledFrame; 2],
    recent: usize,
}

impl SampleCache {
    fn channels(&mut self, key: (usize, usize, u32), count: usize) -> &mut [Option<Quat>] {
        if self.frames[self.recent].key != Some(key) {
            self.recent ^= 1;
            let entry = &mut self.frames[self.recent];
            if entry.key != Some(key) {
                entry.key = Some(key);
                entry.rotations.clear();
                entry.rotations.resize(count, None);
            }
        }
        &mut self.frames[self.recent].rotations
    }
}

/// Sample a single channel rotation from a `ResolvedSource` using `sample_rot(pose_idx, channel) -> Quat`.
#[inline]
pub fn sample_resolved_rotation(
    source: &ResolvedSource,
    channel: usize,
    mut sample_rot: impl FnMut(usize, usize) -> Quat,
) -> Quat {
    let pair = |p: SamplePair, f: &mut dyn FnMut(usize, usize) -> Quat| {
        p.rotation(|frame| f(frame, channel))
    };
    match *source {
        ResolvedSource::Single(p) => pair(p, &mut sample_rot),
        ResolvedSource::Blend2(a, b, alpha) => {
            let qa = pair(a, &mut sample_rot);
            let qb = pair(b, &mut sample_rot);
            qa.slerp(qb, alpha).normalize()
        }
    }
}

/// Apply a `MaskedOverlay` task (`BaseTrait` override or `InjectedPose::MaskedClip`) in `TransformTRS` space.
pub fn apply_masked_rotations(
    pose: &mut RigPose<'_>,
    map: &RigMap,
    source: &ResolvedSource,
    channels: &[(usize, f32)],
    mut sample_rot: impl FnMut(usize, usize) -> Quat,
) {
    let rig = pose.rig;
    let mut changed = false;
    for &(channel, weight) in channels {
        if weight <= 0. {
            continue;
        }
        changed = true;
        let bone = rig.corrected[rig.source_slots[channel]];
        let q = sample_resolved_rotation(source, channel, &mut sample_rot);
        pose.local[bone].rotation = pose.local[bone]
            .rotation
            .slerp(map.rotation(channel, q), weight)
            .normalize();
    }
    if changed {
        let affected = rig.affected(channels.iter().map(|&(c, _)| c));
        pose.refresh(&affected);
    }
}

/// Evaluate a fused `BlendRun` of local-space rotation layers and refresh affected subtrees once.
pub fn blend_rotation_layers(
    pose: &mut RigPose<'_>,
    map: &RigMap,
    compiled_layers: &[RotationLayer],
    resolved_layers: &[(ResolvedSource, usize, f32)],
    affected: &[usize],
    cache: &mut SampleCache,
    mut sample_rot: impl FnMut(usize, usize) -> Quat,
) {
    let rig = pose.rig;
    let channel_count = rig.source_slots.len();
    let mut changed = false;
    for (source, layer_idx, scale) in resolved_layers {
        if *scale <= 0. {
            continue;
        }
        changed = true;
        let layer = &compiled_layers[*layer_idx];
        match *source {
            ResolvedSource::Single(pair) => {
                let sampled = cache.channels(
                    (pair.frame_a, pair.frame_b, pair.fraction.to_bits()),
                    channel_count,
                );
                for &(channel, weight) in &layer.channels {
                    let bone = rig.corrected[rig.source_slots[channel]];
                    let q = *sampled[channel]
                        .get_or_insert_with(|| pair.rotation(|frame| sample_rot(frame, channel)));
                    pose.local[bone].rotation = pose.local[bone]
                        .rotation
                        .slerp(map.rotation(channel, q), weight * *scale)
                        .normalize();
                }
            }
            ResolvedSource::Blend2(..) => {
                for &(channel, weight) in &layer.channels {
                    let bone = rig.corrected[rig.source_slots[channel]];
                    let q = sample_resolved_rotation(source, channel, &mut sample_rot);
                    pose.local[bone].rotation = pose.local[bone]
                        .rotation
                        .slerp(map.rotation(channel, q), weight * *scale)
                        .normalize();
                }
            }
        }
    }
    if changed {
        pose.refresh(affected);
    }
}

/// Apply an `AdditiveTask` directly to `RigPose` in `TransformTRS` space and refresh affected joints.
pub fn apply_additive_rotations(
    pose: &mut RigPose<'_>,
    map: &RigMap,
    task: &AdditiveTask,
    mut sample_rot: impl FnMut(usize, usize) -> Quat,
) {
    let rig = pose.rig;
    let mut dirty = false;
    for &(channel, mask_w) in &task.channels {
        let w = (task.scale * mask_w).clamp(0., 1.);
        if w == 0. {
            continue;
        }
        dirty = true;
        let bone = rig.corrected[rig.source_slots[channel]];
        let anim_q = map.rotation(
            channel,
            task.source.rotation(|frame| sample_rot(frame, channel)),
        );
        let ref_q = map.rotation(channel, sample_rot(task.reference_pose, channel));
        let base = pose.local[bone];
        let anim_trs = TransformTRS::new(base.translation, anim_q, base.scale);
        let ref_trs = TransformTRS::new(base.translation, ref_q, base.scale);
        pose.local[bone] = base.apply_additive(anim_trs, ref_trs, w);
    }
    if dirty {
        let affected = rig.affected(task.channels.iter().map(|&(c, _)| c));
        pose.refresh(&affected);
    }
}
