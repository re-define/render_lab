//! Critically damped C1-continuous Inertialization offsets for UAF trait transitions and LOD promotions.
use super::pose::TransformTRS;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Built-in values for callers that need compile-time constants. Runtime transitions use the project defaults.
pub use crate::config::builtin_presets::{DEFAULT_DECAY_RATE, DEFAULT_HORIZON_SECONDS};

/// Critically damped spring offset preserving position and first-derivative velocity across a pose cut.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InertialOffset {
    pub value: Vec3,
    pub velocity: Vec3,
}

impl InertialOffset {
    #[inline]
    pub fn at(self, elapsed: f32) -> Vec3 {
        self.at_with_rate(
            elapsed,
            crate::config::simulation::animation().inertial_decay_per_s,
        )
    }

    #[inline]
    pub fn at_with_rate(self, elapsed: f32, rate: f32) -> Vec3 {
        (self.value + (self.velocity + self.value * rate) * elapsed) * (-rate * elapsed).exp()
    }
}

/// Shortest-arc scaled-axis rotation difference `end * start^-1`.
#[inline]
pub fn rotation_difference(start: Quat, end: Quat) -> Vec3 {
    let relative = (end * start.conjugate()).normalize();
    (if relative.w < 0. { -relative } else { relative }).to_scaled_axis()
}

/// Per-actor inertialization state across skeletal joints and pelvis translation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InertialState {
    pub elapsed: f32,
    pub hip: InertialOffset,
    pub joints: Vec<InertialOffset>,
}

impl InertialState {
    pub fn advance(&mut self, dt: f32, expected_joints: usize) -> bool {
        self.elapsed += dt;
        self.elapsed < crate::config::simulation::animation().inertial_horizon_s
            && self.joints.len() == expected_joints
    }

    /// Capture a pose discontinuity with zero initial velocity (C0-continuous when no prior
    /// pose sample is available to estimate outgoing velocity).
    pub fn from_pose_cut(
        previous: &[TransformTRS],
        target: &[TransformTRS],
        pelvis: usize,
    ) -> Option<Self> {
        if previous.len() != target.len() || pelvis >= previous.len() {
            return None;
        }
        let joints = previous
            .iter()
            .zip(target)
            .map(|(prev, dst)| InertialOffset {
                value: rotation_difference(dst.rotation, prev.rotation),
                velocity: Vec3::ZERO,
            })
            .collect();
        Some(Self {
            elapsed: 0.,
            hip: InertialOffset {
                value: previous[pelvis].translation - target[pelvis].translation,
                velocity: Vec3::ZERO,
            },
            joints,
        })
    }

    /// Capture a C1-continuous pose cut matching both the outgoing pose (`previous`) and its
    /// outgoing angular/linear velocity estimated from `(prev_prev, previous)` over `dt` seconds.
    pub fn from_pose_cut_c1(
        prev_prev: &[TransformTRS],
        previous: &[TransformTRS],
        target: &[TransformTRS],
        pelvis: usize,
        dt: f32,
    ) -> Option<Self> {
        if !dt.is_finite() || dt <= 1e-5 || prev_prev.len() != previous.len() {
            return Self::from_pose_cut(previous, target, pelvis);
        }
        if previous.len() != target.len() || pelvis >= previous.len() {
            return None;
        }
        let inv_dt = 1. / dt;
        let joints = prev_prev
            .iter()
            .zip(previous)
            .zip(target)
            .map(|((p0, p1), dst)| {
                let velocity =
                    (rotation_difference(p0.rotation, p1.rotation) * inv_dt).clamp_length_max(12.0);
                InertialOffset {
                    value: rotation_difference(dst.rotation, p1.rotation),
                    velocity,
                }
            })
            .collect();
        let hip_velocity = ((previous[pelvis].translation - prev_prev[pelvis].translation)
            * inv_dt)
            .clamp_length_max(6.0);
        Some(Self {
            elapsed: 0.,
            hip: InertialOffset {
                value: previous[pelvis].translation - target[pelvis].translation,
                velocity: hip_velocity,
            },
            joints,
        })
    }

    /// Apply active inertial offsets onto `pose` in `TransformTRS` space without matrix decomposition.
    pub fn apply(&self, pose: &mut [TransformTRS], pelvis: usize) {
        if self.joints.len() != pose.len() {
            return;
        }
        let rate = crate::config::simulation::animation().inertial_decay_per_s;
        for (i, joint) in pose.iter_mut().enumerate() {
            let offset = self.joints[i].at_with_rate(self.elapsed, rate);
            if offset != Vec3::ZERO {
                joint.rotation = (Quat::from_scaled_axis(offset) * joint.rotation).normalize();
            }
            if i == pelvis {
                joint.translation += self.hip.at_with_rate(self.elapsed, rate);
            }
        }
    }
}
