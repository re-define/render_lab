//! Off-Main-Thread UAF (`AnimNext`) Worker Evaluator for `motion-gym`.
//!
//! Executes entirely on `lab-task-*` Rayon threads via [`crate::animation::UafAsyncRuntime`]:
//! - Reads only immutable [`PhysicsSnapshot`] + [`GymSharedState`] (zero `&World` borrow!).
//! - Blends Silver Wolf's 21-bone locomotion (`idle`/`walk`/`run`), airborne (`jump.bin` +
//!   low-gravity float modulation), Motion-Warped `vault.bin` + Mantle pull-up, C1
//!   Inertialization, and core [`CoreHumanoidHooks`] (`FootPlacement`, `HandIk`, `PhysicalLimbs`).
//! - Publishes evaluated joint `Mat4` palettes directly into `TripleBuffer<Arc<PoseOutputBatch>>`
//!   consumed by `SceneExtractor` with zero Main Thread ECS mutations.

use super::controller::{GymAction, SharedGymState};
use crate::{
    animation::{
        ActorPoseOutput, CoreHumanoidHooks, FootAnchor, FootPlacementConfig, HumanoidRig,
        InertialState, MoverDataInterface, PhysicalLimbs, PoseScratch, RigMap, RigPose, SimLod,
        TransformTRS, UafActorEvaluator, UafEvalContext, runtime::UafProceduralHooks,
    },
    scene::{Id, PoseLayout, World},
};
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec3};
use serde::Deserialize;
use std::{sync::Arc, time::Instant};

const JOINTS: usize = 21;
const TRAVERSAL_FRAME_BYTES: usize = (4 + JOINTS * 4) * 4;
const BANK_INDEX_JSON: &str = include_str!("../../../assets/motion/bank.json");
const BANK_DATA: &[u8] = include_bytes!("../../../assets/motion/poses.bin");
const PROFILE_JSON: &str = include_str!("../../../assets/motion/character-profile.json");
const JUMP_CLIP_BYTES: &[u8] = include_bytes!("../../../assets/motion/traversal/jump.bin");
const VAULT_CLIP_BYTES: &[u8] = include_bytes!("../../../assets/motion/traversal/vault.bin");

#[derive(Deserialize)]
struct BankEntry {
    name: String,
    frames: usize,
}

#[derive(Deserialize)]
struct BankIndex {
    bones: Vec<String>,
    clips: Vec<BankEntry>,
}

#[derive(Deserialize)]
struct ProfileSubset {
    rig: RigMap,
}

struct ClipPose {
    hip: Vec3,
    rotations: [Quat; JOINTS],
}

struct TraversalClip {
    frames: Vec<ClipPose>,
}

impl TraversalClip {
    fn decode(bytes: &'static [u8]) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len().is_multiple_of(TRAVERSAL_FRAME_BYTES),
            "invalid traversal clip size"
        );
        let count = bytes.len() / TRAVERSAL_FRAME_BYTES;
        let mut frames = Vec::with_capacity(count);
        for f in 0..count {
            let base = f * TRAVERSAL_FRAME_BYTES;
            let rf = |k: usize| -> f32 {
                let o = base + k * 4;
                f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap())
            };
            let hip = Vec3::new(rf(1), rf(2), rf(3));
            let mut rotations = [Quat::IDENTITY; JOINTS];
            for (j, slot) in rotations.iter_mut().enumerate() {
                let k = 4 + j * 4;
                *slot = Quat::from_xyzw(rf(k), rf(k + 1), rf(k + 2), rf(k + 3)).normalize();
            }
            frames.push(ClipPose { hip, rotations });
        }
        Ok(Self { frames })
    }

    fn sample(&self, norm_alpha: f32) -> (Vec3, [Quat; JOINTS]) {
        let last = (self.frames.len() - 1) as f32;
        let f = (norm_alpha.clamp(0.0, 1.0) * last).clamp(0.0, last);
        let i0 = (f.floor() as usize).min(self.frames.len() - 1);
        let i1 = (i0 + 1).min(self.frames.len() - 1);
        let t = f - i0 as f32;
        let a = &self.frames[i0];
        let b = &self.frames[i1];
        let hip = a.hip.lerp(b.hip, t);
        let mut rots = [Quat::IDENTITY; JOINTS];
        for (j, slot) in rots.iter_mut().enumerate() {
            *slot = shortest_slerp(a.rotations[j], b.rotations[j], t);
        }
        (hip, rots)
    }
}

/// Shared read-only Silver Wolf locomotion & traversal clip bank for `motion-gym` UAF workers.
pub struct GymMotionBank {
    pub bone_names: Vec<String>,
    pub rig_map: RigMap,
    idle: Vec<ClipPose>,
    walk: Vec<ClipPose>,
    run: Vec<ClipPose>,
    jump: TraversalClip,
    vault: TraversalClip,
}

impl GymMotionBank {
    pub fn shared() -> Result<Arc<Self>> {
        static BANK: std::sync::OnceLock<Arc<GymMotionBank>> = std::sync::OnceLock::new();
        if let Some(b) = BANK.get() {
            return Ok(b.clone());
        }
        let loaded = Arc::new(Self::load()?);
        let _ = BANK.set(loaded.clone());
        Ok(loaded)
    }

    fn load() -> Result<Self> {
        let index: BankIndex = serde_json::from_str(BANK_INDEX_JSON)?;
        let profile: ProfileSubset = serde_json::from_str(PROFILE_JSON)?;
        ensure!(index.bones.len() == JOINTS, "expected 21 Silver Wolf bones");
        let width_floats = 28 + 4 * JOINTS;
        let frame_bytes = width_floats * 4;

        let mut offset = 0usize;
        let mut ranges = Vec::new();
        for entry in &index.clips {
            let end = offset + entry.frames;
            ranges.push((entry.name.as_str(), offset..end));
            offset = end;
        }
        let decode_range = |target_name: &str| -> Result<Vec<ClipPose>> {
            let (_, r) = ranges
                .iter()
                .find(|(n, _)| *n == target_name)
                .with_context(|| format!("missing clip {target_name}"))?;
            let mut out = Vec::with_capacity(r.len());
            for frame_idx in r.clone() {
                let base = frame_idx * frame_bytes;
                let rf = |k: usize| -> f32 {
                    let o = base + k * 4;
                    f32::from_le_bytes(BANK_DATA[o..o + 4].try_into().unwrap())
                };
                let hip = Vec3::new(rf(25), rf(26), rf(27));
                let mut rotations = [Quat::IDENTITY; JOINTS];
                for (j, slot) in rotations.iter_mut().enumerate() {
                    let k = 28 + j * 4;
                    *slot = Quat::from_xyzw(rf(k), rf(k + 1), rf(k + 2), rf(k + 3)).normalize();
                }
                out.push(ClipPose { hip, rotations });
            }
            Ok(out)
        };

        Ok(Self {
            bone_names: index.bones,
            rig_map: profile.rig,
            idle: decode_range("idle_41")?,
            walk: decode_range("walk_41")?,
            run: decode_range("run_41")?,
            jump: TraversalClip::decode(JUMP_CLIP_BYTES)?,
            vault: TraversalClip::decode(VAULT_CLIP_BYTES)?,
        })
    }

    fn sample_cycle(frames: &[ClipPose], phase: f32) -> (Vec3, [Quat; JOINTS]) {
        let len = frames.len() as f32;
        let f = phase.rem_euclid(1.0) * len;
        let i0 = (f.floor() as usize) % frames.len();
        let i1 = (i0 + 1) % frames.len();
        let t = f.fract();
        let a = &frames[i0];
        let b = &frames[i1];
        let hip = a.hip.lerp(b.hip, t);
        let mut rots = [Quat::IDENTITY; JOINTS];
        for (j, slot) in rots.iter_mut().enumerate() {
            *slot = shortest_slerp(a.rotations[j], b.rotations[j], t);
        }
        (hip, rots)
    }
}

/// Off-main-thread UAF worker evaluator bound to one `motion-gym` character.
pub struct GymUafEvaluator {
    actor: Id,
    bank: Arc<GymMotionBank>,
    shared: SharedGymState,
    rig: HumanoidRig,
    layout: PoseLayout,
    channel_to_rig: [usize; JOINTS],
    rest_trs: Vec<TransformTRS>,
    hip_origin: Vec3,
    scratch: PoseScratch,
    feet: [FootAnchor; 2],
    pelvis_offset: f32,
    hand_reach: f32,
    limbs: PhysicalLimbs,
    cycle_phase: f32,
    air_phase: f32,
    landing_crouch: f32,
    last_action: GymAction,
    inertial: Option<InertialState>,
    prev_pose_trs: Vec<TransformTRS>,
}

impl GymUafEvaluator {
    pub fn bind(world: &World, actor: Id, bones: &[Id], shared: SharedGymState) -> Result<Self> {
        let bank = GymMotionBank::shared()?;
        ensure!(bones.len() == JOINTS, "expected 21 motion bones");
        let children = crate::animation::children_map(&world.entities);
        let rig = HumanoidRig::bind(
            &world.entities,
            actor,
            bones,
            &bank.rig_map,
            None,
            &children,
        )?;
        let layout = rig.published_joints.clone();
        let mut channel_to_rig = [0usize; JOINTS];
        for (c, &bone_id) in bones.iter().enumerate() {
            channel_to_rig[c] = rig
                .ids
                .iter()
                .position(|&id| id == bone_id)
                .with_context(|| format!("missing bone {bone_id} in HumanoidRig"))?;
        }
        let rest_trs: Vec<TransformTRS> = rig
            .ids
            .iter()
            .map(|id| TransformTRS::from_mat4(world.entities[id].local))
            .collect();
        let hip_origin = world.entities[&bones[0]].local.w_axis.truncate();
        let prev_pose_trs = rest_trs.clone();

        Ok(Self {
            actor,
            bank,
            shared,
            rig,
            layout,
            channel_to_rig,
            rest_trs,
            hip_origin,
            scratch: PoseScratch::default(),
            feet: Default::default(),
            pelvis_offset: 0.0,
            hand_reach: 0.0,
            limbs: PhysicalLimbs::default(),
            cycle_phase: 0.0,
            air_phase: 0.0,
            landing_crouch: 0.0,
            last_action: GymAction::Locomotion,
            inertial: None,
            prev_pose_trs,
        })
    }
}

impl UafActorEvaluator for GymUafEvaluator {
    fn actor_id(&self) -> Id {
        self.actor
    }

    fn evaluate(&mut self, ctx: &UafEvalContext<'_>) -> Result<ActorPoseOutput> {
        let eval_start = Instant::now();
        let dt = ctx.dt.clamp(1.0 / 240.0, 0.05);

        let phys = ctx.actor_physics(self.actor);
        let telem = self
            .shared
            .read()
            .ok()
            .and_then(|s| s.actors.get(&self.actor).cloned());

        let root_local = phys.map_or(glam::Mat4::IDENTITY, |p| p.curr_local);
        let root_pos = root_local.w_axis.truncate();
        let sim_lod = ctx.sim_lod.classify(self.actor, root_pos);

        let facing_yaw = telem.as_ref().map_or(0.0, |t| t.facing_yaw);
        let yaw_rate = telem.as_ref().map_or(0.0, |t| t.yaw_rate);
        let mover = phys.map_or_else(
            || MoverDataInterface {
                sim_lod,
                ..Default::default()
            },
            |p| MoverDataInterface::from_physics_snapshot(p, facing_yaw, yaw_rate, sim_lod),
        );

        let action = telem.as_ref().map_or(
            if mover.grounded {
                GymAction::Locomotion
            } else {
                GymAction::Airborne
            },
            |t| t.action,
        );
        let action_progress = telem.as_ref().map_or(0.0, |t| t.action_progress);

        // Trigger landing squash impulse when transitioning Airborne -> Grounded.
        if phys.is_some_and(|p| p.landed_at.is_some()) {
            self.landing_crouch = (mover.landing_impulse / 320.0).clamp(0.08, 0.35);
        } else {
            self.landing_crouch *= (-dt * 10.0).exp();
        }

        // Advance locomotion phase proportionally to achieved planar speed (prevents foot sliding).
        let speed = mover.planar_speed;
        let cycle_rate = if speed < 0.15 {
            0.25
        } else {
            (speed / 1.85).clamp(0.45, 2.4)
        };
        self.cycle_phase = (self.cycle_phase + dt * cycle_rate).rem_euclid(1.0);

        // 1. Evaluate base 21-bone pose for active UAF state.
        let (hip_delta, mut rots) = match action {
            GymAction::Locomotion => {
                let (h_idle, r_idle) =
                    GymMotionBank::sample_cycle(&self.bank.idle, self.cycle_phase);
                if speed < 0.12 {
                    (h_idle, r_idle)
                } else if speed < 2.9 {
                    let w = ((speed - 0.12) / (2.9 - 0.12)).clamp(0.0, 1.0);
                    let (h_walk, r_walk) =
                        GymMotionBank::sample_cycle(&self.bank.walk, self.cycle_phase);
                    blend_pose((h_idle, r_idle), (h_walk, r_walk), w)
                } else {
                    let w = ((speed - 2.9) / 2.2).clamp(0.0, 1.0);
                    let (h_walk, r_walk) =
                        GymMotionBank::sample_cycle(&self.bank.walk, self.cycle_phase);
                    let (h_run, r_run) =
                        GymMotionBank::sample_cycle(&self.bank.run, self.cycle_phase);
                    blend_pose((h_walk, r_walk), (h_run, r_run), w)
                }
            }
            GymAction::Airborne => {
                // 4-phase Jump/Airborne state driven by vertical velocity, landing_eta & gravity_scale!
                let vy = mover.vertical_velocity;
                let low_g_factor = (1.0 - mover.gravity_scale).clamp(0.0, 1.0);
                let target_alpha = if vy > 1.2 {
                    // Takeoff & Ascent (frames 0..14)
                    (0.18 + (1.0 - (vy / 5.5).clamp(0.0, 1.0)) * 0.18).clamp(0.15, 0.38)
                } else if vy > -1.0 {
                    // Apex / Low-G Float hover (frames 14..22)
                    0.46 + 0.06 * (mover.flight_time * (2.6 - low_g_factor * 1.2)).sin()
                } else if let Some(eta) = mover.landing_eta {
                    // Landing prep dynamically stretched by physical landing_eta!
                    let prep = 1.0 - (eta / 0.45).clamp(0.0, 1.0);
                    0.56 + prep * 0.24
                } else {
                    0.62
                };
                self.air_phase += (target_alpha - self.air_phase) * (1.0 - (-dt * 12.0).exp());
                let (mut hip, mut r) = self.bank.jump.sample(self.air_phase);
                // Strip baked jump parabola hip Y so physical gravity owns flight height cleanly.
                hip.y = hip.y.clamp(-0.12, 0.12);
                // Subtle weightless arm spread & spine float in Low-Gravity zones (<0.6g)!
                if low_g_factor > 0.2 {
                    let float_wave = (mover.flight_time * 3.2).sin() * 0.14 * low_g_factor;
                    let arm_lift = Quat::from_rotation_z(0.28 * low_g_factor + float_wave);
                    r[6] = (r[6] * arm_lift).normalize(); // Right arm
                    r[10] = (r[10] * arm_lift.conjugate()).normalize(); // Left arm
                    r[2] = (r[2] * Quat::from_rotation_x(-0.10 * low_g_factor)).normalize(); // Chest lean
                }
                (hip, r)
            }
            GymAction::Vaulting => {
                let (mut hip, r) = self.bank.vault.sample(action_progress);
                // Motion Warping owns the root arc; strip excess baked hip lift.
                hip.y = (hip.y * 0.35).clamp(-0.14, 0.14);
                (hip, r)
            }
            GymAction::Mantling => {
                // Blend vault pull-up + forward torso climb posture synchronized to warp progress.
                let pull_a = (action_progress * 0.85 + 0.10).clamp(0.0, 1.0);
                let (mut hip, mut r) = self.bank.vault.sample(pull_a);
                let climb_arch = (std::f32::consts::PI * action_progress).sin();
                hip.y = (hip.y * 0.25 - 0.08 * climb_arch).clamp(-0.18, 0.12);
                // Lean chest forward over ledge & tuck knees smoothly during pull-up.
                r[2] = (r[2] * Quat::from_rotation_x(0.32 * climb_arch)).normalize();
                r[14] = (r[14] * Quat::from_rotation_x(0.45 * climb_arch)).normalize(); // Right knee
                r[18] = (r[18] * Quat::from_rotation_x(0.45 * climb_arch)).normalize(); // Left knee
                (hip, r)
            }
        };

        // Apply landing crouch compression additive on legs & spine.
        let mut final_hip_delta = hip_delta;
        if self.landing_crouch > 0.01 && mover.grounded {
            let c = self.landing_crouch;
            final_hip_delta.y -= c * 0.22;
            rots[1] = (rots[1] * Quat::from_rotation_x(c * 0.25)).normalize();
            rots[14] = (rots[14] * Quat::from_rotation_x(c * 0.45)).normalize();
            rots[18] = (rots[18] * Quat::from_rotation_x(c * 0.45)).normalize();
        }

        // 2. Write local TRS into scratch pose (respecting RigMap bind-space adapters!).
        let mut locals = self.rest_trs.clone();
        locals[0] = TransformTRS::from_mat4(root_local);
        for (c, &rot) in rots.iter().enumerate() {
            let idx = self.channel_to_rig[c];
            let adapted = self.bank.rig_map.rotation(c, rot);
            locals[idx].rotation = adapted;
        }
        let hip_idx = self.channel_to_rig[0];
        locals[hip_idx].translation =
            self.hip_origin + self.bank.rig_map.hip_offset(final_hip_delta);

        // 3. C1 Inertialization across discrete state transitions (e.g. Locomotion <-> Vault <-> Airborne).
        if action != self.last_action {
            self.inertial = InertialState::from_pose_cut(&self.prev_pose_trs, &locals, hip_idx);
            self.last_action = action;
        }
        if let Some(trans) = &mut self.inertial {
            if trans.advance(dt, locals.len()) {
                trans.apply(&mut locals, hip_idx);
            } else {
                self.inertial = None;
            }
        }
        self.prev_pose_trs.clone_from(&locals);

        // 4. Evaluate world-space FK + CoreHumanoidHooks (FootPlacement, HandIK on Vault/Mantle, PhysicalLimbs).
        let need_fk = sim_lod != SimLod::Coarse;
        let mut pose: RigPose<'_> = if need_fk {
            RigPose::from_trs(&self.rig, &mut self.scratch, |i, _, _| Ok(locals[i]))?
        } else {
            RigPose::from_trs_local_only(&self.rig, &mut self.scratch, |i, _, _| Ok(locals[i]))?
        };

        if need_fk {
            let hand_window = match action {
                GymAction::Vaulting => (0.16..=0.62).contains(&action_progress),
                GymAction::Mantling => (0.08..=0.68).contains(&action_progress),
                _ => false,
            };
            let hand_target = telem.as_ref().and_then(|t| t.apex_target);
            let foot_ik_enabled = action == GymAction::Locomotion && mover.grounded;
            let mut hooks = CoreHumanoidHooks {
                rig: &self.rig,
                mover: &mover,
                foot_config: FootPlacementConfig::default(),
                feet: &mut self.feet,
                pelvis_offset: &mut self.pelvis_offset,
                foot_ik_enabled,
                hand_target,
                hand_reach: &mut self.hand_reach,
                hand_active: hand_window && hand_target.is_some(),
                limbs: (sim_lod == SimLod::Full).then_some(&mut self.limbs),
                collision: ctx.collision(),
            };
            if sim_lod == SimLod::Full {
                let _ = hooks.run_physical_limbs(&mut pose, dt);
            }
            hooks.run_foot_placement(&mut pose, dt);
            if sim_lod == SimLod::Full {
                hooks.run_hand_ik(&mut pose, dt);
            }
        }

        let published = pose.publish_matrices();
        Ok(ActorPoseOutput {
            actor: self.actor,
            revision: ctx.revision,
            layout: self.layout.clone(),
            locals: Arc::from(published),
            root_feedback: None,
            sim_lod,
            eval_us: eval_start.elapsed().as_micros() as u64,
        })
    }
}

fn shortest_slerp(a: Quat, mut b: Quat, t: f32) -> Quat {
    if a.dot(b) < 0.0 {
        b = Quat::from_xyzw(-b.x, -b.y, -b.z, -b.w);
    }
    a.slerp(b, t).normalize()
}

fn blend_pose(
    a: (Vec3, [Quat; JOINTS]),
    b: (Vec3, [Quat; JOINTS]),
    t: f32,
) -> (Vec3, [Quat; JOINTS]) {
    let hip = a.0.lerp(b.0, t);
    let mut rots = [Quat::IDENTITY; JOINTS];
    for (j, slot) in rots.iter_mut().enumerate() {
        *slot = shortest_slerp(a.1[j], b.1[j], t);
    }
    (hip, rots)
}
