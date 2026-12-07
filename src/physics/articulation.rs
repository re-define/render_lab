//! An anchored two-link constraint island for physical animation. Positions use metres
//! in the character parent's frame. Supports walkable faces, torso capsule self-collision,
//! and nearby solid box obstacle pushout.
mod drive;
use super::SupportFace;
use anyhow::{Result, ensure};
pub use drive::{BendRange, LimbDrive};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Character torso capsule used to prevent secondary physical limbs from clipping through the body.
#[derive(Clone, Copy, Debug)]
pub struct TorsoCapsule {
    pub base: Vec3,
    pub top: Vec3,
    pub radius: f32,
}

impl TorsoCapsule {
    fn push_out(self, point: &mut Vec3, joint_radius: f32) {
        let seg = self.top - self.base;
        let len_sq = seg.length_squared();
        let closest = if len_sq > 1e-8 {
            self.base + seg * ((*point - self.base).dot(seg) / len_sq).clamp(0., 1.)
        } else {
            self.base
        };
        let min_dist = self.radius + joint_radius;
        let delta = *point - closest;
        let dist_sq = delta.length_squared();
        if dist_sq < min_dist * min_dist {
            let dist = dist_sq.sqrt();
            let dir = if dist > 1e-5 { delta / dist } else { Vec3::X };
            *point = closest + dir * min_dist;
        }
    }
}

/// Environmental and self-collision context passed to `LimbIsland::advance`.
#[derive(Clone, Copy)]
pub struct LimbEnv<'a> {
    pub gravity: Vec3,
    pub faces: &'a [SupportFace],
    pub torso: Option<TorsoCapsule>,
    pub solid_boxes: &'a [Mat4],
    pub dt: f32,
}

impl Default for LimbEnv<'_> {
    fn default() -> Self {
        Self {
            gravity: Vec3::NEG_Y * crate::config::simulation::physics().gravity_m_s2,
            faces: &[],
            torso: None,
            solid_boxes: &[],
            dt: 1. / 60.,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ContactBox {
    world: Mat4,
    inverse: Mat4,
}
impl ContactBox {
    pub(crate) fn new(world: Mat4) -> Option<Self> {
        (world.is_finite() && world.determinant().abs() > 1e-12).then(|| Self {
            world,
            inverse: world.inverse(),
        })
    }
    pub(crate) fn push(self, point: &mut Vec3, joint_radius: f32) {
        let Self {
            world: box_world,
            inverse: inv,
        } = self;
        let local = inv.transform_point3(*point);
        let clamped = local.clamp(Vec3::splat(-0.5), Vec3::splat(0.5));
        let world_closest = box_world.transform_point3(clamped);
        let delta = *point - world_closest;
        let dist_sq = delta.length_squared();
        if dist_sq > 1e-10 && dist_sq < joint_radius * joint_radius {
            let dist = dist_sq.sqrt();
            *point = world_closest + (delta / dist) * joint_radius;
        } else if dist_sq <= 1e-10 {
            let to_face = Vec3::splat(0.5) - local.abs();
            let (local_n, local_edge) = if to_face.x <= to_face.y && to_face.x <= to_face.z {
                let s = if local.x >= 0. { 1. } else { -1. };
                (Vec3::X * s, Vec3::new(0.5 * s, local.y, local.z))
            } else if to_face.z <= to_face.y {
                let s = if local.z >= 0. { 1. } else { -1. };
                (Vec3::Z * s, Vec3::new(local.x, local.y, 0.5 * s))
            } else {
                let s = if local.y >= 0. { 1. } else { -1. };
                (Vec3::Y * s, Vec3::new(local.x, 0.5 * s, local.z))
            };
            let mut world_n = inv
                .transpose()
                .transform_vector3(local_n)
                .normalize_or_zero();
            if world_n.dot(box_world.transform_vector3(local_n)) < 0. {
                world_n = -world_n;
            }
            *point = box_world.transform_point3(local_edge) + world_n * joint_radius;
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LimbIsland {
    position: [Vec3; 3],
    velocity: [Vec3; 3],
    last_target: [Vec3; 3],
}

impl LimbIsland {
    pub fn new(pose: [Vec3; 3]) -> Self {
        Self {
            position: pose,
            velocity: [Vec3::ZERO; 3],
            last_target: pose,
        }
    }

    pub fn flexion_degrees(&self) -> Option<f32> {
        let [a, b, c] = self.position;
        let upper = (b - a).try_normalize()?;
        let lower = (c - b).try_normalize()?;
        Some(
            upper
                .cross(lower)
                .length()
                .atan2(upper.dot(lower))
                .to_degrees(),
        )
    }

    /// XPBD position drives and fixed-length links with unilateral walkable-face contact,
    /// torso capsule self-collision, and nearby solid-box pushout.
    pub fn advance(
        &mut self,
        targets: [Vec3; 3],
        drive: LimbDrive,
        env: &LimbEnv<'_>,
    ) -> Result<[Vec3; 3]> {
        drive.validate()?;
        let limit = drive.bend.map(BendRange::projection);
        ensure!(
            env.dt.is_finite()
                && env.dt > 0.
                && env.gravity.is_finite()
                && targets
                    .iter()
                    .chain(&self.position)
                    .chain(&self.velocity)
                    .chain(&self.last_target)
                    .all(|p| p.is_finite()),
            "invalid physical animation state"
        );
        if env.dt > 0.25 || self.last_target[0].distance(targets[0]) > 1.0 {
            *self = Self::new(targets);
            if let Some(limit) = &limit {
                limit.apply(&mut self.position, targets, targets);
            }
            return Ok(self.position);
        }
        let physics = crate::config::simulation::physics();
        let steps = (env.dt * f32::from(physics.limb_substep_hz)).ceil().max(1.) as u32;
        let h = env.dt / steps as f32;
        let inv_mass = [1. / drive.masses[0], 1. / drive.masses[1]];
        let inv_sum = inv_mass[0] + inv_mass[1];
        let alpha = if drive.compliance == 0. {
            0.
        } else {
            drive.compliance / (h * h)
        };
        let drag = (-drive.damping * h).exp();
        let boxes: Vec<_> = env
            .solid_boxes
            .iter()
            .copied()
            .filter_map(ContactBox::new)
            .collect();
        for step in 1..=steps {
            let t = step as f32 / steps as f32;
            let goals = std::array::from_fn::<_, 3, _>(|i| self.last_target[i].lerp(targets[i], t));
            let lengths = [goals[0].distance(goals[1]), goals[1].distance(goals[2])];
            let previous = self.position;
            self.position[0] = goals[0];
            let mut multipliers = [Vec3::ZERO; 3];
            for i in 1..3 {
                self.velocity[i] = self.velocity[i] * drag + env.gravity * h;
                self.position[i] += self.velocity[i] * h;
            }
            for _ in 0..physics.limb_solver_iterations {
                for i in 1..3 {
                    let w = inv_mass[i - 1];
                    let delta_lambda = if alpha.is_finite() {
                        (goals[i] - self.position[i] - alpha * multipliers[i]) / (w + alpha)
                    } else {
                        -multipliers[i]
                    };
                    self.position[i] += w * delta_lambda;
                    multipliers[i] += delta_lambda;
                    if let Some(torso) = env.torso {
                        torso.push_out(&mut self.position[i], 0.025);
                    }
                    for solid in &boxes {
                        solid.push(&mut self.position[i], 0.025);
                    }
                    let link = self.position[i] - self.position[i - 1];
                    if let Some(axis) = link.try_normalize() {
                        let correction = axis * (link.length() - lengths[i - 1]);
                        if i == 1 {
                            self.position[i] -= correction;
                        } else {
                            self.position[i - 1] += correction * (inv_mass[0] / inv_sum);
                            self.position[i] -= correction * (inv_mass[1] / inv_sum);
                        }
                    }
                    if i == 2
                        && let Some(limit) = &limit
                    {
                        limit.apply(&mut self.position, previous, goals);
                    }
                    for face in env.faces {
                        if let Some(point) = face.below(self.position[i]) {
                            let separation = (self.position[i] - point).dot(face.normal);
                            if separation < 0.015
                                && (previous[i] - point).dot(face.normal) >= -0.015
                            {
                                self.position[i] += face.normal * (0.015 - separation);
                            }
                        }
                    }
                }
            }
            for (i, last) in previous.iter().enumerate().skip(1) {
                self.velocity[i] = (self.position[i] - *last) / h;
            }
        }
        self.last_target = targets;
        Ok(self.position)
    }
}

#[cfg(test)]
mod tests;
