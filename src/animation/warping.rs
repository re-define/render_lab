//! Generic Unreal-style Motion Warping (`SkewWarp`, `ScaleWarp`, `DirectBlend`) supporting
//! multi-phase warp windows (e.g. obstacle vault hand-plant apex -> far-side landing),
//! moving-platform anchored targets, and floating-origin rebasing.

use crate::scene::Id;
use anyhow::{Result, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use crate::scene::keys::WARP_STATE;

/// Mathematical strategy for deforming authored root motion across a [`WarpWindow`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarpMode {
    /// Distributes remaining `(target - predicted_end)` error across the window proportionally
    /// to authored root travel (blended safely with time progress when travel is small),
    /// preserving the original clip's acceleration and deceleration rhythm.
    #[default]
    SkewWarp,
    /// Scales authored horizontal/vertical travel to span the exact remaining distance to target.
    ScaleWarp,
    /// Smooth Hermite convergence to target position and orientation across the window,
    /// ideal for height-adaptive mantles where authored vertical root motion is near zero.
    DirectBlend,
}

/// Named spatial target aligned by one or more [`WarpWindow`]s.
///
/// When `anchor_entity` is `Some`, the target rides with that moving platform/turntable
/// (`anchor_world * anchor_local_pos`) and remains invariant across floating-origin rebases.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpTarget {
    pub name: String,
    pub position: Vec3,
    pub rotation: Quat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_entity: Option<Id>,
    #[serde(default)]
    pub anchor_local_pos: Vec3,
    #[serde(default = "default_identity_quat")]
    pub anchor_local_rot: Quat,
}

fn default_identity_quat() -> Quat {
    Quat::IDENTITY
}

impl WarpTarget {
    pub fn world(name: impl Into<String>, position: Vec3, rotation: Quat) -> Self {
        Self {
            name: name.into(),
            position,
            rotation: rotation.normalize(),
            anchor_entity: None,
            anchor_local_pos: Vec3::ZERO,
            anchor_local_rot: Quat::IDENTITY,
        }
    }

    pub fn anchored(
        name: impl Into<String>,
        anchor_entity: Id,
        anchor_world: Mat4,
        world_position: Vec3,
        world_rotation: Quat,
    ) -> Self {
        let inv = anchor_world.inverse();
        let (_, anchor_rot, _) = anchor_world.to_scale_rotation_translation();
        let local_pos = inv.transform_point3(world_position);
        let local_rot = (anchor_rot.conjugate() * world_rotation).normalize();
        Self {
            name: name.into(),
            position: world_position,
            rotation: world_rotation.normalize(),
            anchor_entity: Some(anchor_entity),
            anchor_local_pos: local_pos,
            anchor_local_rot: local_rot,
        }
    }

    /// Resolve the live target pose in parent space given an optional moving-anchor transform.
    pub fn resolve(&self, anchor_transform: Option<Mat4>) -> (Vec3, Quat) {
        if let (Some(_), Some(anchor)) = (self.anchor_entity, anchor_transform) {
            let (_, rot, _) = anchor.to_scale_rotation_translation();
            let pos = anchor.transform_point3(self.anchor_local_pos);
            let q = (rot * self.anchor_local_rot).normalize();
            (pos, q)
        } else {
            (self.position, self.rotation.normalize())
        }
    }

    /// Shift unanchored world coordinates during floating-origin rebasing.
    pub fn rebase(&mut self, shift: Vec3) {
        self.position -= shift;
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(!self.name.is_empty(), "warp target name must be non-empty");
        ensure!(
            self.position.is_finite()
                && self.rotation.is_finite()
                && self.anchor_local_pos.is_finite()
                && self.anchor_local_rot.is_finite(),
            "non-finite warp target '{}'",
            self.name
        );
        Ok(())
    }
}

/// Normalized clip phase interval `[start_alpha, end_alpha]` warping root motion toward a named target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpWindow {
    pub target_name: String,
    pub start_alpha: f32,
    pub end_alpha: f32,
    #[serde(default)]
    pub mode: WarpMode,
    #[serde(default = "default_true")]
    pub warp_translation: bool,
    #[serde(default = "default_true")]
    pub warp_vertical: bool,
    #[serde(default = "default_true")]
    pub warp_rotation: bool,
    /// Optional vertical arch clearance added sinusoidally across this window (metres).
    #[serde(default)]
    pub arch_height_m: f32,
}

fn default_true() -> bool {
    true
}

impl WarpWindow {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.target_name.is_empty(), "empty warp window target");
        ensure!(
            self.start_alpha.is_finite()
                && self.end_alpha.is_finite()
                && self.start_alpha >= 0.0
                && self.end_alpha <= 1.0
                && self.end_alpha > self.start_alpha + 1e-4,
            "invalid warp window range [{}, {}]",
            self.start_alpha,
            self.end_alpha
        );
        ensure!(
            self.arch_height_m.is_finite() && self.arch_height_m.abs() <= 4.0,
            "invalid arch_height_m {}",
            self.arch_height_m
        );
        Ok(())
    }
}

/// Persistent per-actor Motion Warping state tracking targets, active windows, and window entry poses.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MotionWarpState {
    pub targets: BTreeMap<String, WarpTarget>,
    pub windows: Vec<WarpWindow>,
    pub active_window: Option<usize>,
    pub window_entry_pos: Vec3,
    pub window_entry_rot: Quat,
}

impl MotionWarpState {
    pub fn set_target(&mut self, target: WarpTarget) {
        self.targets.insert(target.name.clone(), target);
    }

    pub fn clear(&mut self) {
        self.targets.clear();
        self.windows.clear();
        self.active_window = None;
    }

    pub fn rebase(&mut self, shift: Vec3) {
        for target in self.targets.values_mut() {
            target.rebase(shift);
        }
        self.window_entry_pos -= shift;
    }

    pub fn validate(&self) -> Result<()> {
        for target in self.targets.values() {
            target.validate()?;
        }
        for window in &self.windows {
            window.validate()?;
        }
        Ok(())
    }
}

/// Output of one Motion Warping evaluation step.
#[derive(Clone, Debug)]
pub struct WarpStepResult {
    pub root_position: Vec3,
    pub root_rotation: Quat,
    pub root_velocity: Vec3,
    pub active_window: Option<usize>,
    pub active_target: Option<String>,
    pub window_progress: f32,
    pub target_position: Option<Vec3>,
}

/// Stateless Motion Warping mathematical solver invoked by UAF evaluators or traversal controllers.
pub struct MotionWarpSolver;

impl MotionWarpSolver {
    /// Advance a warped root trajectory from `prev_alpha` to `next_alpha` over `dt` seconds.
    ///
    /// `sample_authored_root(alpha)` returns `(local_offset_m, local_rotation)` of the unwarped
    /// clip root relative to clip start in the actor's clip-start frame.
    /// `resolve_anchor(entity_id)` supplies the live transform of any moving platform anchor.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        state: &mut MotionWarpState,
        current_pos: Vec3,
        current_rot: Quat,
        clip_start_rot: Quat,
        prev_alpha: f32,
        next_alpha: f32,
        dt: f32,
        sample_authored_root: impl Fn(f32) -> (Vec3, Quat),
        resolve_anchor: impl Fn(Id) -> Option<Mat4>,
    ) -> WarpStepResult {
        let prev_a = prev_alpha.clamp(0.0, 1.0);
        let next_a = next_alpha.clamp(prev_a, 1.0);
        let (auth_prev_p, auth_prev_r) = sample_authored_root(prev_a);
        let (auth_next_p, auth_next_r) = sample_authored_root(next_a);
        let auth_delta_world = clip_start_rot * (auth_next_p - auth_prev_p);
        let auth_rot_delta = auth_next_r * auth_prev_r.conjugate();

        // Find active window containing `next_a` (or just crossed at `next_a`).
        let win_idx = state
            .windows
            .iter()
            .position(|w| prev_a < w.end_alpha && next_a > w.start_alpha);

        let Some(idx) = win_idx else {
            state.active_window = None;
            let pos = current_pos + auth_delta_world;
            let rot = (current_rot * auth_rot_delta).normalize();
            let vel = if dt > 1e-6 {
                (pos - current_pos) / dt
            } else {
                Vec3::ZERO
            };
            return WarpStepResult {
                root_position: pos,
                root_rotation: rot,
                root_velocity: vel,
                active_window: None,
                active_target: None,
                window_progress: 0.0,
                target_position: None,
            };
        };

        let window = state.windows[idx].clone();
        if state.active_window != Some(idx) {
            state.active_window = Some(idx);
            state.window_entry_pos = current_pos;
            state.window_entry_rot = current_rot.normalize();
        }

        let Some(target) = state.targets.get(&window.target_name) else {
            let pos = current_pos + auth_delta_world;
            let rot = (current_rot * auth_rot_delta).normalize();
            let vel = if dt > 1e-6 {
                (pos - current_pos) / dt
            } else {
                Vec3::ZERO
            };
            return WarpStepResult {
                root_position: pos,
                root_rotation: rot,
                root_velocity: vel,
                active_window: Some(idx),
                active_target: None,
                window_progress: 0.0,
                target_position: None,
            };
        };

        let anchor_mat = target.anchor_entity.and_then(&resolve_anchor);
        let (target_pos, target_rot) = target.resolve(anchor_mat);

        let win_len = (window.end_alpha - window.start_alpha).max(1e-4);
        let u_prev = ((prev_a - window.start_alpha) / win_len).clamp(0.0, 1.0);
        let u_next = ((next_a - window.start_alpha) / win_len).clamp(0.0, 1.0);
        let rem_u = (1.0 - u_prev).max(1e-5);
        let step_u_frac = ((u_next - u_prev) / rem_u).clamp(0.0, 1.0);

        let (auth_end_p, _) = sample_authored_root(window.end_alpha);
        let auth_rem_world = clip_start_rot * (auth_end_p - auth_prev_p);

        let arch_prev = window.arch_height_m * (std::f32::consts::PI * u_prev).sin();
        let arch_next = window.arch_height_m * (std::f32::consts::PI * u_next).sin();
        let arch_step = arch_next - arch_prev;

        let mut next_pos = current_pos + auth_delta_world;
        if u_next >= 1.0 - 1e-4 {
            // Exact convergence on the closing boundary of the warp window.
            if window.warp_translation {
                next_pos.x = target_pos.x;
                next_pos.z = target_pos.z;
            }
            if window.warp_vertical {
                next_pos.y = target_pos.y;
            }
        } else {
            match window.mode {
                WarpMode::SkewWarp => {
                    let predicted_end = current_pos + auth_rem_world;
                    let err = target_pos - predicted_end;

                    if window.warp_translation {
                        let rem_xz = Vec3::new(auth_rem_world.x, 0.0, auth_rem_world.z).length();
                        let step_xz =
                            Vec3::new(auth_delta_world.x, 0.0, auth_delta_world.z).length();
                        let travel_frac = if rem_xz > 0.05 {
                            (step_xz / rem_xz).clamp(0.0, 1.0)
                        } else {
                            step_u_frac
                        };
                        // Blend authored travel cadence with time fraction so low-speed lead-ins never stall.
                        let w_xz = (0.7 * travel_frac + 0.3 * step_u_frac).clamp(0.0, 1.0);
                        next_pos.x = current_pos.x + auth_delta_world.x + err.x * w_xz;
                        next_pos.z = current_pos.z + auth_delta_world.z + err.z * w_xz;
                    }
                    if window.warp_vertical {
                        let base_y = current_pos.y - arch_prev;
                        let predicted_end_y = base_y + auth_rem_world.y;
                        let err_y = target_pos.y - predicted_end_y;
                        let w_y = step_u_frac;
                        next_pos.y = base_y + auth_delta_world.y + err_y * w_y + arch_next;
                    }
                }
                WarpMode::ScaleWarp => {
                    if window.warp_translation {
                        let rem_target_xz = Vec3::new(
                            target_pos.x - current_pos.x,
                            0.0,
                            target_pos.z - current_pos.z,
                        );
                        let rem_auth_xz = Vec3::new(auth_rem_world.x, 0.0, auth_rem_world.z);
                        let delta_xz = if rem_auth_xz.length() > 0.05 {
                            let scale =
                                (rem_target_xz.length() / rem_auth_xz.length()).clamp(0.25, 3.5);
                            let step_len = Vec3::new(auth_delta_world.x, 0.0, auth_delta_world.z)
                                .length()
                                * scale;
                            rem_target_xz.normalize_or_zero() * step_len.min(rem_target_xz.length())
                        } else {
                            rem_target_xz * step_u_frac
                        };
                        next_pos.x = current_pos.x + delta_xz.x;
                        next_pos.z = current_pos.z + delta_xz.z;
                    }
                    if window.warp_vertical {
                        let base_y = current_pos.y - arch_prev;
                        next_pos.y = base_y + (target_pos.y - base_y) * step_u_frac + arch_next;
                    }
                }
                WarpMode::DirectBlend => {
                    let s_next = u_next * u_next * (3.0 - 2.0 * u_next);
                    if window.warp_translation {
                        let interp = state.window_entry_pos.lerp(target_pos, s_next);
                        next_pos.x = interp.x;
                        next_pos.z = interp.z;
                    }
                    if window.warp_vertical {
                        let interp_y = state.window_entry_pos.y
                            + (target_pos.y - state.window_entry_pos.y) * s_next;
                        next_pos.y = interp_y + arch_next;
                    } else if arch_step.abs() > 0.0 {
                        next_pos.y += arch_step;
                    }
                }
            }
        }

        let next_rot = if window.warp_rotation {
            let mut q_target = target_rot.normalize();
            let q_cur = current_rot.normalize();
            if q_cur.dot(q_target) < 0.0 {
                q_target = Quat::from_xyzw(-q_target.x, -q_target.y, -q_target.z, -q_target.w);
            }
            if u_next >= 1.0 - 1e-4 {
                q_target
            } else {
                q_cur.slerp(q_target, step_u_frac).normalize()
            }
        } else {
            (current_rot * auth_rot_delta).normalize()
        };

        let vel = if dt > 1e-6 {
            (next_pos - current_pos) / dt
        } else {
            Vec3::ZERO
        };

        WarpStepResult {
            root_position: next_pos,
            root_rotation: next_rot,
            root_velocity: vel,
            active_window: Some(idx),
            active_target: Some(window.target_name),
            window_progress: u_next,
            target_position: Some(target_pos),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_window_vault_skew_warp_converges_across_varied_obstacle_sizes() {
        // Synthetic authored vault clip moving 1.8m forward with 0.9m apex.
        let authored = |a: f32| -> (Vec3, Quat) {
            let z = -1.8 * a;
            let y = 0.9 * (std::f32::consts::PI * a).sin();
            (Vec3::new(0.0, y, z), Quat::IDENTITY)
        };

        for (height, depth) in [(0.65f32, 0.30f32), (0.95, 0.70), (1.20, 1.10)] {
            let mut state = MotionWarpState::default();
            let apex_target = Vec3::new(0.0, height, -0.7 - depth * 0.5);
            let land_target = Vec3::new(0.0, 0.0, -0.7 - depth - 0.65);
            state.set_target(WarpTarget::world("vault_apex", apex_target, Quat::IDENTITY));
            state.set_target(WarpTarget::world("vault_land", land_target, Quat::IDENTITY));
            state.windows = vec![
                WarpWindow {
                    target_name: "vault_apex".into(),
                    start_alpha: 0.0,
                    end_alpha: 0.5,
                    mode: WarpMode::SkewWarp,
                    warp_translation: true,
                    warp_vertical: true,
                    warp_rotation: true,
                    arch_height_m: 0.12,
                },
                WarpWindow {
                    target_name: "vault_land".into(),
                    start_alpha: 0.5,
                    end_alpha: 1.0,
                    mode: WarpMode::SkewWarp,
                    warp_translation: true,
                    warp_vertical: true,
                    warp_rotation: true,
                    arch_height_m: 0.08,
                },
            ];

            let mut pos = Vec3::ZERO;
            let mut rot = Quat::IDENTITY;
            let steps = 40;
            let dt = 1.0 / 60.0;
            let mut apex_pos = Vec3::ZERO;
            for i in 0..steps {
                let prev_a = i as f32 / steps as f32;
                let next_a = (i + 1) as f32 / steps as f32;
                let res = MotionWarpSolver::step(
                    &mut state,
                    pos,
                    rot,
                    Quat::IDENTITY,
                    prev_a,
                    next_a,
                    dt,
                    authored,
                    |_| None,
                );
                pos = res.root_position;
                rot = res.root_rotation;
                if i + 1 == steps / 2 {
                    apex_pos = pos;
                }
            }
            assert!(
                (apex_pos - apex_target).length() < 0.01,
                "height={height}, depth={depth}: apex mismatch {apex_pos:?} vs {apex_target:?}"
            );
            assert!(
                (pos - land_target).length() < 0.01,
                "height={height}, depth={depth}: land mismatch {pos:?} vs {land_target:?}"
            );
        }
    }

    #[test]
    fn moving_anchor_warp_target_tracks_rotating_platform() {
        let anchor_id: Id = 42;
        let init_platform = Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0));
        let mut state = MotionWarpState::default();
        state.set_target(WarpTarget::anchored(
            "land",
            anchor_id,
            init_platform,
            Vec3::new(5.0, 0.5, 0.0),
            Quat::IDENTITY,
        ));
        state.windows = vec![WarpWindow {
            target_name: "land".into(),
            start_alpha: 0.0,
            end_alpha: 1.0,
            mode: WarpMode::DirectBlend,
            warp_translation: true,
            warp_vertical: true,
            warp_rotation: true,
            arch_height_m: 0.25,
        }];

        let mut pos = Vec3::new(2.0, 0.0, 0.0);
        let mut rot = Quat::IDENTITY;
        let steps = 30;
        let mut final_platform = init_platform;
        for i in 0..steps {
            let next_a = (i + 1) as f32 / steps as f32;
            let angle = next_a * std::f32::consts::FRAC_PI_2;
            final_platform = Mat4::from_rotation_translation(
                Quat::from_rotation_y(angle),
                Vec3::new(4.0, 0.0, 0.0),
            );
            let res = MotionWarpSolver::step(
                &mut state,
                pos,
                rot,
                Quat::IDENTITY,
                i as f32 / steps as f32,
                next_a,
                1.0 / 60.0,
                |_| (Vec3::ZERO, Quat::IDENTITY),
                |id| (id == anchor_id).then_some(final_platform),
            );
            pos = res.root_position;
            rot = res.root_rotation;
        }
        let expected = final_platform.transform_point3(Vec3::new(1.0, 0.5, 0.0));
        assert!(
            (pos - expected).length() < 0.01,
            "anchored warp missed moving platform: {pos:?} vs {expected:?}"
        );
    }

    #[test]
    fn warp_state_rebase_preserves_relative_offsets() {
        let mut state = MotionWarpState::default();
        state.set_target(WarpTarget::world(
            "mantle",
            Vec3::new(1024.0, 1.6, -2048.0),
            Quat::IDENTITY,
        ));
        state.window_entry_pos = Vec3::new(1023.0, 0.0, -2047.0);
        let shift = Vec3::new(1024.0, 0.0, -2048.0);
        state.rebase(shift);
        assert_eq!(state.targets["mantle"].position, Vec3::new(0.0, 1.6, 0.0));
        assert_eq!(state.window_entry_pos, Vec3::new(-1.0, 0.0, 1.0));
    }
}
