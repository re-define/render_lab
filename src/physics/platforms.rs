//! Shared dynamic support platforms: spring-damper plates, multi-occupant `SpringSet`, and yaw turntables.
use crate::{
    scene::{Id, MOTION_POLICY, Mobility, MotionPolicy, PhysicsParticipation, World},
    sim::{
        SimulationData::{Component, LocalTransformsById},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use crate::scene::keys::{SPRING, TURNTABLE};
/// Canonical engine-namespaced aliases alongside the legacy `lab.physics.*` keys.
pub const ENGINE_SPRING: &str = "engine.physics.spring_plate";
pub const ENGINE_TURNTABLE: &str = "engine.physics.turntable";

fn default_plate_mass() -> f32 {
    crate::config::simulation::physics().spring.mass_kg
}
fn default_stiffness() -> f32 {
    crate::config::simulation::physics().spring.stiffness_n_m
}
fn default_damping() -> f32 {
    crate::config::simulation::physics().spring.damping_ns_m
}
fn default_min_travel() -> f32 {
    crate::config::simulation::physics().spring.min_travel_m
}
fn default_max_travel() -> f32 {
    crate::config::simulation::physics().spring.max_travel_m
}

/// Vertical spring-damper support plate with per-plate SI mass, stiffness, damping, and travel limits.
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Spring {
    pub rest_y: f32,
    pub velocity: f32,
    /// Plate mass in kg.
    #[serde(default = "default_plate_mass")]
    pub mass: f32,
    /// Spring constant in N/m.
    #[serde(default = "default_stiffness")]
    pub stiffness: f32,
    /// Viscous damping in N·s/m.
    #[serde(default = "default_damping")]
    pub damping: f32,
    /// Minimum vertical travel relative to `rest_y` in metres.
    #[serde(default = "default_min_travel")]
    pub min_travel: f32,
    /// Maximum vertical travel relative to `rest_y` in metres.
    #[serde(default = "default_max_travel")]
    pub max_travel: f32,
}

impl Default for Spring {
    fn default() -> Self {
        Self::new(0.)
    }
}

impl Spring {
    pub fn new(rest_y: f32) -> Self {
        let s = crate::config::simulation::physics().spring;
        Self {
            rest_y,
            velocity: 0.,
            mass: s.mass_kg,
            stiffness: s.stiffness_n_m,
            damping: s.damping_ns_m,
            min_travel: s.min_travel_m,
            max_travel: s.max_travel_m,
        }
    }

    pub fn validate(self) -> Result<()> {
        ensure!(
            self.rest_y.is_finite()
                && self.velocity.is_finite()
                && self.mass.is_finite()
                && self.mass > 0.
                && self.stiffness.is_finite()
                && self.stiffness >= 0.
                && self.damping.is_finite()
                && self.damping >= 0.
                && self.min_travel.is_finite()
                && self.max_travel.is_finite()
                && self.min_travel <= self.max_travel,
            "invalid spring plate parameters"
        );
        Ok(())
    }

    pub fn advance(&mut self, plate: &mut Mat4, dt: f32) {
        let old_y = plate.w_axis.y;
        self.velocity += (-self.stiffness * (old_y - self.rest_y) - self.damping * self.velocity)
            * dt
            / self.mass;
        let y = old_y + self.velocity * dt;
        let clamped = self.clamp_height(y);
        plate.w_axis.y = clamped;
        let min_y = self.rest_y + self.min_travel;
        let max_y = self.rest_y + self.max_travel;
        if (clamped <= min_y && self.velocity < 0.) || (clamped >= max_y && self.velocity > 0.) {
            self.velocity = 0.;
        } else if (clamped - self.rest_y).abs() < 1e-5 && self.velocity.abs() < 1e-4 {
            plate.w_axis.y = self.rest_y;
            self.velocity = 0.;
        }
    }

    pub fn clamp_height(self, y: f32) -> f32 {
        y.clamp(self.rest_y + self.min_travel, self.rest_y + self.max_travel)
    }

    fn clamp_stop_velocity(&mut self, y: f32) {
        let min_y = self.rest_y + self.min_travel;
        let max_y = self.rest_y + self.max_travel;
        if (y <= min_y && self.velocity < 0.) || (y >= max_y && self.velocity > 0.) {
            self.velocity = 0.;
        }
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

    pub fn is_active(&self, id: Id) -> bool {
        self.plates.get(&id).is_some_and(|sp| sp.active)
    }

    /// Active plate's mass in kg, or `None` if `id` is not an active simulated spring plate.
    pub fn active_mass(&self, id: Id) -> Option<f32> {
        self.plates
            .get(&id)
            .filter(|sp| sp.active)
            .map(|sp| sp.spring.mass)
    }

    pub fn apply_impulse(&mut self, plate_id: Id, dv: f32, dy: f32) {
        if let Some(sp) = self.plates.get_mut(&plate_id) {
            sp.spring.velocity += dv;
            if sp.active {
                let clamped = sp.spring.clamp_height(sp.local.w_axis.y + dy);
                sp.local.w_axis.y = clamped;
                sp.spring.clamp_stop_velocity(clamped);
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
        spring.validate()?;
        crate::physics::register_scene_hooks();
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
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(TURNTABLE),
            after: &[],
        }
    }

    fn access(&self) -> SystemAccess<'_> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::{FixedDomain, Schedule},
        scene::Entity,
    };
    use std::{sync::Arc, time::Duration};

    #[test]
    fn spring_set_clamps_downward_velocity_at_travel_stop_without_accumulation() -> Result<()> {
        struct HeavyPress(Id);
        impl SimulationSystem for HeavyPress {
            fn access(&self) -> SystemAccess<'_> {
                SystemAccess {
                    name: "spring_stop_test",
                    reads: &[
                        Component(SPRING),
                        Component(MOTION_POLICY),
                        LocalTransformsById,
                    ],
                    writes: &[Component(SPRING), LocalTransformsById],
                }
            }
            fn transform_targets(
                &self,
                _bindings: &TransformBindings<'_>,
            ) -> Result<TransformTargets> {
                Ok(TransformTargets {
                    reads: vec![self.0],
                    writes: vec![self.0],
                })
            }
            fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
                let mut set = SpringSet::predict(cx, dt, true)?;
                set.apply_impulse(self.0, -1.8, -0.05);
                let sp = set.get(self.0).unwrap();
                assert!(
                    sp.local.w_axis.y >= 0.10 - 0.075 - 1e-6,
                    "spring height penetrated min_travel: {}",
                    sp.local.w_axis.y
                );
                if sp.local.w_axis.y <= 0.10 - 0.075 + 1e-6 {
                    assert!(
                        sp.spring.velocity >= 0.0,
                        "spring retained negative velocity into bottom stop: {}",
                        sp.spring.velocity
                    );
                }
                set.commit(cx)
            }
        }

        let mut world = World::default();
        let plate = world.spawn(Entity {
            local: Mat4::from_translation(glam::Vec3::new(0., 0.10, 0.)),
            ..Default::default()
        });
        world.set_motion_policy(plate, MotionPolicy::DYNAMIC)?;
        world.set_spring(plate, Spring::new(0.10))?;

        let mut schedule = Schedule::default();
        schedule.add_fixed_system(
            FixedDomain {
                name: "test-spring",
                step: Duration::from_secs_f64(1. / 60.),
                max_steps: 8,
            },
            Arc::new(HeavyPress(plate)),
        )?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let mut world = Arc::new(world);
        for _ in 0..30 {
            schedule.tick(&mut world, 1. / 60., &pool)?;
        }
        Ok(())
    }
}
