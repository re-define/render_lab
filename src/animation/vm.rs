//! Two-phase UAF virtual machine (`IUpdate` -> `EvaluationPlan` -> `IEvaluate`) and TRS pose kernels.
use super::{
    data_interface::{InjectedPose, MoverDataInterface, ParameterBag, SimLod},
    graph::{LayerSource, Operation, PoseProgram, RotationLayer, compile_mask, find_clip},
    pose::TransformTRS,
    rig::{RigMap, RigPose},
    sync::SyncGroupTable,
};
use anyhow::{Result, ensure};
use glam::Quat;
use std::{collections::BTreeMap, ops::Range};

/// Sampled clip interpolation request emitted during `IUpdate`.
#[derive(Clone, Copy, Debug)]
pub struct SamplePair {
    pub frame_a: usize,
    pub frame_b: usize,
    pub fraction: f32,
}

impl SamplePair {
    pub fn from_frames(
        frames: &Range<usize>,
        seconds: f64,
        hz: f32,
        speed: f32,
        sync_phase: Option<f32>,
    ) -> Self {
        let len = frames.len();
        let phase = match sync_phase {
            Some(norm) => f64::from(norm.rem_euclid(1.0)) * len as f64,
            None => (seconds * f64::from(hz) * f64::from(speed)).rem_euclid(len as f64),
        };
        let i = (phase.floor() as usize).min(len - 1);
        Self {
            frame_a: frames.start + i,
            frame_b: frames.start + (i + 1) % len,
            fraction: phase.fract() as f32,
        }
    }
}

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
    PhysicalLimbs,
    FootPlacement,
    HandIk,
}

/// Reusable compiled execution plan populated by `PoseProgram::update` (`IUpdate`) and run by `IEvaluate`.
#[derive(Default)]
pub struct EvaluationPlan {
    pub tasks: Vec<EvalTask>,
}

/// Context passed to UAF `IUpdate` traversal before pose generation.
pub struct UpdateContext<'a> {
    pub seconds: f64,
    pub hz: f32,
    pub params: &'a ParameterBag,
    pub mover: &'a MoverDataInterface,
    pub sync_groups: &'a SyncGroupTable,
    pub injections: &'a BTreeMap<String, InjectedPose>,
    pub channels: &'a [String],
    pub clips: &'a [(Range<usize>, String)],
}

impl PoseProgram {
    /// UAF `IUpdate` phase: resolves parameters, BlendSpaces, SyncGroups, Injections, and SimLod into `plan`.
    pub fn update(&self, plan: &mut EvaluationPlan, ctx: &UpdateContext<'_>) -> Result<()> {
        plan.tasks.clear();
        let lod = ctx.mover.sim_lod;
        let mut blend_slot = 0usize;

        let resolve_layer_source = |layer: &RotationLayer| -> ResolvedSource {
            let sync_phase = layer
                .sync_group
                .as_deref()
                .and_then(|g| ctx.sync_groups.phase(g));
            match &layer.source {
                LayerSource::Clip { frames, speed } => ResolvedSource::Single(
                    SamplePair::from_frames(frames, ctx.seconds, ctx.hz, *speed, sync_phase),
                ),
                LayerSource::BlendSpace1D { parameter, samples } => {
                    let x = ctx
                        .params
                        .float(parameter, &self.defaults)
                        .or_else(|| ctx.mover.builtin_float(parameter))
                        .unwrap_or(samples[0].position);
                    if samples.len() == 1 || x <= samples[0].position {
                        let s = &samples[0];
                        return ResolvedSource::Single(SamplePair::from_frames(
                            &s.frames,
                            ctx.seconds,
                            ctx.hz,
                            s.speed,
                            sync_phase,
                        ));
                    }
                    let last = samples.last().unwrap();
                    if x >= last.position {
                        return ResolvedSource::Single(SamplePair::from_frames(
                            &last.frames,
                            ctx.seconds,
                            ctx.hz,
                            last.speed,
                            sync_phase,
                        ));
                    }
                    let hi_idx = samples.partition_point(|s| s.position < x);
                    let lo = &samples[hi_idx - 1];
                    let hi = &samples[hi_idx];
                    let alpha = ((x - lo.position) / (hi.position - lo.position)).clamp(0., 1.);
                    let blended_phase = sync_phase.unwrap_or_else(|| {
                        let lo_len = lo.frames.len() as f32;
                        let hi_len = hi.frames.len() as f32;
                        let eff_len = lo_len + (hi_len - lo_len) * alpha;
                        let eff_speed = lo.speed + (hi.speed - lo.speed) * alpha;
                        ((ctx.seconds * f64::from(ctx.hz) * f64::from(eff_speed))
                            / f64::from(eff_len.max(1.)))
                        .rem_euclid(1.0) as f32
                    });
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
        };

        for op in &self.ops {
            match op {
                Operation::BaseOverride(layer) => {
                    let w =
                        layer.resolve_weight(ctx.seconds, ctx.params, &self.defaults, ctx.mover);
                    if w > 0. {
                        plan.tasks.push(EvalTask::MaskedOverlay {
                            source: resolve_layer_source(layer),
                            channels: layer.channels.iter().map(|&(c, cw)| (c, cw * w)).collect(),
                        });
                    }
                }
                Operation::Blend(layers) => {
                    let current_slot = blend_slot;
                    blend_slot += 1;
                    if lod == SimLod::Coarse {
                        continue;
                    }
                    let mut active = Vec::with_capacity(layers.len());
                    for (layer_idx, layer) in layers.iter().enumerate() {
                        let w = layer.resolve_weight(
                            ctx.seconds,
                            ctx.params,
                            &self.defaults,
                            ctx.mover,
                        );
                        if w > 0. {
                            active.push((resolve_layer_source(layer), layer_idx, w));
                        }
                    }
                    if !active.is_empty() {
                        plan.tasks.push(EvalTask::BlendRun {
                            blend_slot: current_slot,
                            layers: active,
                        });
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
                            channels: add.channels.clone(),
                        }));
                    }
                }
                Operation::InjectionSite { slot } => {
                    if lod == SimLod::Coarse {
                        continue;
                    }
                    if let Some(injected) = ctx.injections.get(slot) {
                        match injected {
                            InjectedPose::MaskedClip {
                                clip,
                                speed,
                                weight,
                                mask,
                                sync_group,
                            } => {
                                let frames = find_clip(ctx.clips, clip)?;
                                let channels = compile_mask(mask, *weight, ctx.channels, false)?;
                                if !channels.is_empty() {
                                    let sync_phase = sync_group
                                        .as_deref()
                                        .and_then(|g| ctx.sync_groups.phase(g));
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
                                let channels = compile_mask(mask, 1.0, ctx.channels, true)?;
                                if *weight > 0. && !channels.is_empty() {
                                    plan.tasks.push(EvalTask::Additive(AdditiveTask {
                                        source: SamplePair::from_frames(
                                            &frames,
                                            ctx.seconds,
                                            ctx.hz,
                                            *speed,
                                            None,
                                        ),
                                        reference_pose: frames.start + *reference_frame,
                                        scale: (*weight).clamp(0., 1.),
                                        channels,
                                    }));
                                }
                            }
                        }
                    }
                }
                Operation::Inertialize => plan.tasks.push(EvalTask::Inertialize),
                Operation::PhysicalLimbs => {
                    if lod == SimLod::Full {
                        plan.tasks.push(EvalTask::PhysicalLimbs);
                    }
                }
                Operation::FootPlacement => {
                    if lod != SimLod::Coarse {
                        plan.tasks.push(EvalTask::FootPlacement);
                    }
                }
                Operation::HandIk => {
                    if lod == SimLod::Full {
                        plan.tasks.push(EvalTask::HandIk);
                    }
                }
            }
        }
        Ok(())
    }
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
        f(p.frame_a, channel).slerp(f(p.frame_b, channel), p.fraction)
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
                    let q = *sampled[channel].get_or_insert_with(|| {
                        sample_rot(pair.frame_a, channel)
                            .slerp(sample_rot(pair.frame_b, channel), pair.fraction)
                    });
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
            sample_rot(task.source.frame_a, channel).slerp(
                sample_rot(task.source.frame_b, channel),
                task.source.fraction,
            ),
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
