//! Rigid rotation about the centre of mass. Angular momentum and external torque are
//! expressed in the parent simulation frame. Principal inertias use the body's local frame.
use super::Particle;
use crate::scene::{Id, World};
use anyhow::{Result, ensure};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

pub use crate::scene::keys::ANGULAR_BODY;
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AngularBody {
    /// Diagonal principal moments (kg m²).
    pub inertia: Vec3,
    pub momentum: Vec3,
    pub torque: Vec3,
}
impl AngularBody {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.inertia.is_finite()
                && self.inertia.min_element() > 0.
                && self.momentum.is_finite()
                && self.torque.is_finite(),
            "invalid angular dynamics"
        );
        Ok(())
    }
    fn velocity(self, orientation: Quat, momentum: Vec3) -> Vec3 {
        orientation * ((orientation.conjugate() * momentum) / self.inertia)
    }
    /// Current parent-space angular velocity (rad/s) for a given orientation.
    pub fn angular_velocity(self, orientation: Quat) -> Vec3 {
        self.velocity(orientation, self.momentum)
    }
    /// Midpoint integration on rotations. Keep the parent-space momentum constant in free flight.
    pub fn advance(&mut self, orientation: Quat, dt: f32) -> Result<Quat> {
        self.validate()?;
        ensure!(
            orientation.is_finite() && orientation.is_normalized() && dt.is_finite() && dt >= 0.,
            "invalid angular integration input"
        );
        let next = self.momentum + self.torque * dt;
        let angle = self.momentum.length().max(next.length()) * dt / self.inertia.min_element();
        ensure!(angle.is_finite(), "angular step overflow");
        // Resolve asymmetric-body precession even at a coarse outer update frequency.
        let count = (angle / 0.25).ceil().clamp(1., 256.) as u32;
        let step = dt / count as f32;
        let mut q = orientation;
        for i in 0..count {
            let l = self.momentum + self.torque * (step * (i as f32 + 0.5));
            let half = (Quat::from_scaled_axis(self.velocity(q, l) * (0.5 * step)) * q).normalize();
            q = (Quat::from_scaled_axis(self.velocity(half, l) * step) * q).normalize();
        }
        ensure!(q.is_finite(), "non-finite angular solution");
        self.momentum = next;
        Ok(q)
    }
    /// Apply the same impulse to the centre of mass and its lever arm.
    pub fn impulse_at(&mut self, body: &mut Particle, point: Vec3, impulse: Vec3) -> Result<()> {
        ensure!(
            point.is_finite() && impulse.is_finite(),
            "invalid rigid impulse"
        );
        let momentum = self.momentum + (point - body.position).cross(impulse);
        ensure!(
            momentum.is_finite() && (body.momentum + impulse).is_finite(),
            "rigid impulse overflow"
        );
        body.impulse(impulse);
        self.momentum = momentum;
        Ok(())
    }
}
impl World {
    pub fn angular_body(&self, id: Id) -> Result<Option<AngularBody>> {
        Ok(self
            .typed_component::<AngularBody>(id, ANGULAR_BODY)?
            .map(|body| *body))
    }

    pub fn set_angular_body(&mut self, id: Id, body: AngularBody) -> Result<()> {
        ensure!(
            self.linear_body(id)?.is_some(),
            "angular integration requires a linear body on entity {id}"
        );
        body.validate()?;
        crate::physics::register_scene_hooks();
        self.set_typed_component(id, ANGULAR_BODY, body);
        Ok(())
    }

    /// Impulse is in N·s, the optional application point in parent-space metres.
    /// The ordinary rigid body uses its entity origin as its centre of mass.
    pub fn apply_body_impulse(&mut self, id: Id, impulse: Vec3, point: Option<Vec3>) -> Result<()> {
        use crate::scene::MotionPolicy;
        use anyhow::Context;
        ensure!(
            self.motion_policy(id, MotionPolicy::KINEMATIC)? == MotionPolicy::DYNAMIC,
            "impulses require a movable, simulated body"
        );
        let mut linear = self
            .linear_body(id)?
            .context("impulse requires an ordinary linear body")?;
        linear.validate()?;
        let center = self.entities[&id].local.w_axis.truncate();
        let at = point.unwrap_or(center);
        ensure!(
            impulse.is_finite() && at.is_finite() && center.is_finite(),
            "non-finite impulse or point"
        );
        let mut particle = Particle {
            position: center,
            mass: linear.mass,
            momentum: linear.momentum,
        };
        let mut angular = self.angular_body(id)?;
        if let Some(a) = &mut angular {
            a.validate()?;
            a.impulse_at(&mut particle, at, impulse)?;
        } else {
            ensure!(
                (at - center).cross(impulse) == Vec3::ZERO,
                "an off-centre torque requires angular inertia"
            );
            particle.impulse(impulse);
        }
        // Stage both momentum changes before publishing either component.
        linear.momentum = particle.momentum;
        self.set_linear_body(id, linear)?;
        if let Some(a) = angular {
            self.set_typed_component(id, ANGULAR_BODY, a);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eccentric_impulse_free_precession_and_applied_torque() -> Result<()> {
        let mut p = Particle {
            position: Vec3::new(4., 1., 2.),
            momentum: Vec3::ZERO,
            mass: 2.,
        };
        let mut body = AngularBody {
            inertia: Vec3::new(1., 2., 3.),
            momentum: Vec3::ZERO,
            torque: Vec3::ZERO,
        };
        let arm = p.position + Vec3::X;
        body.impulse_at(&mut p, arm, Vec3::Y * 6.)?;
        assert_eq!(p.velocity(), Vec3::Y * 3.);
        assert_eq!(body.momentum, Vec3::Z * 6.);
        let q = body.advance(Quat::IDENTITY, 0.5)?;
        assert!(q.abs_diff_eq(Quat::from_rotation_z(1.), 1e-5));
        body.momentum = Vec3::new(0.3, 1.7, 2.4);
        let l = body.momentum;
        let initial_energy = 0.5 * l.dot(body.velocity(q, l));
        let mut r = q;
        for _ in 0..600 {
            r = body.advance(r, 1. / 120.)?;
        }
        assert_eq!(body.momentum, l);
        assert!((0.5 * l.dot(body.velocity(r, l)) - initial_energy).abs() < 1e-4);
        body.torque = Vec3::X * 1.3;
        body.advance(r, 0.25)?;
        assert!(body.momentum.abs_diff_eq(l + Vec3::X * 0.325, 1e-5));
        Ok(())
    }
}
