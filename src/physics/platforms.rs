//! Shared dynamic support platforms: spring-damper plates, multi-occupant `SpringSet`, and yaw turntables.
use crate::{
    engine::{
        SimulationData::{Component, LocalTransformsById},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
    scene::{Id, MOTION_POLICY, Mobility, MotionPolicy, PhysicsParticipation, World},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const TURNTABLE: &str = "lab.physics.turntable";
pub const SPRING: &str = "lab.physics.spring_plate";
pub const PLATE_MASS: f32 = 22.;

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Spring {
    pub rest_y: f32,
    pub velocity: f32,
}

impl Spring {
    pub fn advance(&mut self, plate: &mut Mat4, dt: f32) {
        let old_y = plate.w_axis.y;
        self.velocity += (-7200. * (old_y - self.rest_y) - 670. * self.velocity) * dt / PLATE_MASS;
        let y = old_y + self.velocity * dt;
        plate.w_axis.y = self.clamp_height(y);
        if y != plate.w_axis.y {
            self.velocity = 0.;
        }
    }

    pub fn clamp_height(self, y: f32) -> f32 {
        y.clamp(self.rest_y - 0.075, self.rest_y + 0.01)
    }
}

/// Pre-predicted substep state of one `Spring` plate shared across parallel solvers.
#[derive(Clone, Copy)]
pub struct PredictedSpring {
    pub before_local: Mat4,
    pub local: Mat4,
    pub before_spring: Spring,
    pub spring: Spring,
    pub active: bool,
    pub predicted_y: f32,
}

/// Substep accumulator predicting all `Spring` plates once, reducing impulses deterministically, and committing writes.
#[derive(Default)]
pub struct SpringSet {
    plates: BTreeMap<Id, PredictedSpring>,
}

impl SpringSet {
    pub fn predict(cx: &SystemContext<'_>, dt: f32, advance_springs: bool) -> Result<Self> {
        let mut plates = BTreeMap::new();
        for &plate_id in cx.component_owners(SPRING)? {
            let before_local = cx.local(plate_id)?.context("missing spring plate")?;
            let mut local = before_local;
            let before_spring = *cx
                .component::<Spring>(plate_id, SPRING)?
                .context("missing spring state")?;
            let mut spring = before_spring;
            let plate_policy = cx.motion_policy(plate_id, MotionPolicy::DYNAMIC)?;
            let active = plate_policy.physics == PhysicsParticipation::Simulated;
            if advance_springs {
                if active {
                    spring.advance(&mut local, dt);
                } else {
                    spring.velocity = 0.;
                }
            }
            let predicted_y = local.w_axis.y;
            plates.insert(
                plate_id,
                PredictedSpring {
                    before_local,
                    local,
                    before_spring,
                    spring,
                    active,
                    predicted_y,
                },
            );
        }
        Ok(Self { plates })
    }

    pub fn get(&self, id: Id) -> Option<&PredictedSpring> {
        self.plates.get(&id)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Id, &PredictedSpring)> {
        self.plates.iter()
    }

    pub fn is_active(&self, id: Id) -> bool {
        self.plates.get(&id).is_some_and(|sp| sp.active)
    }

    pub fn apply_impulse(&mut self, plate_id: Id, dv: f32, dy: f32) {
        if let Some(sp) = self.plates.get_mut(&plate_id) {
            sp.spring.velocity += dv;
            if sp.active {
                sp.local.w_axis.y = sp.spring.clamp_height(sp.local.w_axis.y + dy);
            }
        }
    }

    /// Post-reduction vertical correction for bodies/capsules resting on an active `Spring` plate.
    pub fn snap_delta(&self, support: Option<Id>) -> Option<(Id, f32)> {
        let id = support?;
        let sp = self.plates.get(&id).filter(|sp| sp.active)?;
        Some((id, sp.local.w_axis.y - sp.predicted_y))
    }

    pub fn commit(self, cx: &mut SystemContext<'_>) -> Result<()> {
        for (plate_id, sp) in self.plates {
            if sp.active && sp.local != sp.before_local {
                cx.set_pose([(plate_id, sp.local)])?;
            }
            if sp.spring != sp.before_spring {
                cx.set_bound_state(plate_id, SPRING, sp.spring)?;
            }
        }
        Ok(())
    }
}

impl World {
    pub fn set_spring(&mut self, id: Id, spring: Spring) -> Result<()> {
        ensure!(
            self.entities.contains_key(&id),
            "unknown spring plate owner {id}"
        );
        ensure!(
            spring.rest_y.is_finite() && spring.velocity.is_finite(),
            "non-finite spring plate state"
        );
        self.set_typed_component(id, SPRING, spring);
        Ok(())
    }

    pub fn set_turntable(&mut self, id: Id, radians_per_second: f32) -> Result<()> {
        ensure!(
            self.entities.contains_key(&id),
            "unknown turntable owner {id}"
        );
        ensure!(radians_per_second.is_finite(), "non-finite turntable speed");
        self.set_typed_component(id, TURNTABLE, radians_per_second);
        Ok(())
    }
}

/// Optional yaw drive on a fixed clock. Its state is the support entity's transform
/// plus its speed in radians per second.
pub struct Turntables;

impl SimulationSystem for Turntables {
    fn order(&self) -> SystemOrder {
        SystemOrder {
            key: Some(TURNTABLE),
            after: &[],
        }
    }

    fn access(&self) -> SystemAccess {
        SystemAccess {
            name: "Rotating support drives",
            reads: &[
                Component(TURNTABLE),
                Component(MOTION_POLICY),
                LocalTransformsById,
            ],
            writes: &[LocalTransformsById],
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let ids = bindings.component_owners(TURNTABLE)?.to_vec();
        Ok(TransformTargets {
            reads: ids.clone(),
            writes: ids,
        })
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        for id in cx.component_owners(TURNTABLE)?.to_vec() {
            let rate = *cx
                .component::<f32>(id, TURNTABLE)?
                .context("missing turntable speed")?;
            let policy = cx.motion_policy(id, MotionPolicy::MOVING_COLLIDER)?;
            if policy.mobility == Mobility::Static {
                continue;
            }
            ensure!(
                policy.physics != PhysicsParticipation::Simulated,
                "turntable {id} is a kinematic drive; a dynamic angular solver is required for simulated rotation"
            );
            let angle = rate * dt;
            ensure!(angle.is_finite(), "non-finite turntable rotation");
            if angle != 0. {
                let transform = cx.local(id)?.context("missing turntable transform")?;
                let (scale, rotation, translation) = transform.to_scale_rotation_translation();
                let rotated = (Quat::from_rotation_y(angle) * rotation).normalize();
                cx.set_pose([(
                    id,
                    Mat4::from_scale_rotation_translation(scale, rotated, translation),
                )])?;
            }
        }
        Ok(())
    }
}
