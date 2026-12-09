//! Rigid motion, collision geometry, shared collision BVH, crowd proxies, and pose constraints in SI units.
//! The caller owns the fixed clock.
mod angular;
pub mod articulation;
pub mod backend;
pub(crate) mod collision;
mod crowd;
mod heightfield;
pub use heightfield::{HEIGHTFIELD, HeightField};
pub mod kinematic;
mod platforms;
pub mod rigid;
pub mod snapshot;
pub mod solver;
mod support;
mod sweep;
pub mod world;
pub mod zones;

pub use angular::{ANGULAR_BODY, AngularBody};
pub use backend::PhysicsBackend;
pub use collision::{Bounds, BoxCollider, BoxSurface, CAPSULE, COLLIDER, Capsule};
pub use crowd::{
    CROWD_SNAPSHOT, CharacterProxy, CrowdSnapshot, PlanarGrid, SeparationBody, separate_capsules,
};
use glam::Vec3;
pub use platforms::{PredictedSpring, SPRING, Spring, SpringSet, TURNTABLE, Turntables};
use serde::{Deserialize, Serialize};
pub use snapshot::{
    ActorKinematicSnapshot, FixedPoseSnapshot, PHYSICS_SNAPSHOT, PhysicsSnapshot,
    PhysicsThreadMetrics, RigidBodySnapshot, interpolate_mat4,
};
pub use solver::{
    CELL_SIZE, CellCoord, DynamicRigidDesc, GravityVolumeDesc, PartitionedSpatialSnapshot,
    PhysicsCellPayload, PhysicsStorage, PhysicsStreamingMetrics, RigidControlDesc, SpringDesc,
    StaticBoxDesc, TerrainTileDesc, TurntableDesc, WarmContactCache, cell_of_point,
};
pub use support::SupportFace;
pub(crate) use sweep::{depenetrate_capsule, sweep_capsule};
pub use world::queries::{Hit, QueryFilter, SensorEvent, SensorPhase, SensorTracker};
pub use world::{
    CHARACTER_COLLISION, ColliderCandidate, CollisionPublisherSpec, CollisionWorld,
    LINEAR_COLLISION,
};
pub use zones::{
    GRAVITY_VOLUME, GravitySample, GravityVolume, sample_gravity_capsule, sample_gravity_point,
    sample_gravity_point_with, sample_gravity_with,
};

/// Register physics validation and floating-origin rebase hooks with `scene::hooks`
/// (idempotent, runs once per process).
pub fn register_scene_hooks() {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    REGISTERED.call_once(|| {
        crate::scene::hooks::register_default_validator(
            crate::scene::World::validate_physics_components,
        );
        crate::scene::hooks::register_default_region_rebase(rebase_physics_components);
    });
}

fn rebase_physics_components(
    world: &mut crate::scene::World,
    id: crate::scene::Id,
    shift: Vec3,
) -> anyhow::Result<()> {
    if let Some(spring) = world.typed_component::<Spring>(id, SPRING)? {
        let mut spring = *spring;
        spring.rest_y -= shift.y;
        world.set_spring(id, spring)?;
    }
    Ok(())
}

impl crate::scene::World {
    pub(crate) fn validate_physics_components(&self) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        for &id in self.entities.component_owners(COLLIDER) {
            self.typed_component::<BoxCollider>(id, COLLIDER)?
                .context("missing box shape")?
                .validate()?;
        }
        for &id in self.entities.component_owners(HEIGHTFIELD) {
            self.typed_component::<HeightField>(id, HEIGHTFIELD)?
                .context("missing heightfield")?
                .validate()?;
        }
        for &id in self.entities.component_owners(CAPSULE) {
            self.typed_component::<Capsule>(id, CAPSULE)?
                .context("missing capsule shape")?
                .validate()?;
        }
        for &id in self.entities.component_owners(SPRING) {
            self.typed_component::<Spring>(id, SPRING)?
                .context("missing spring state")?
                .validate()?;
        }
        for &id in self.entities.component_owners(GRAVITY_VOLUME) {
            self.typed_component::<GravityVolume>(id, GRAVITY_VOLUME)?
                .context("missing gravity volume")?
                .validate()?;
        }
        for &id in self.entities.component_owners(ANGULAR_BODY) {
            let body = self
                .typed_component::<AngularBody>(id, ANGULAR_BODY)?
                .context("missing angular body")?;
            ensure!(
                self.entities
                    .has_component(id, crate::scene::keys::LINEAR_BODY),
                "angular integration requires a linear body on entity {id}"
            );
            body.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Particle {
    pub position: Vec3,
    pub momentum: Vec3,
    pub mass: f32,
}
impl Particle {
    pub fn velocity(&self) -> Vec3 {
        self.momentum / self.mass
    }
    pub fn impulse(&mut self, j: Vec3) {
        self.momentum += j;
    }
    /// Exact free flight over a step with constant acceleration.
    pub fn advance(&mut self, acceleration: Vec3, dt: f32) {
        self.position += (self.velocity() + 0.5 * acceleration * dt) * dt;
        self.impulse(self.mass * acceleration * dt);
    }
    /// Inelastic normal impulse against a support, optionally free to move along world Y.
    /// Return the impulse on the particle. Apply its opposite to the support's free axis.
    pub fn contact(
        &mut self,
        normal: Vec3,
        support_velocity: Vec3,
        support_inv_mass: f32,
        friction: f32,
    ) -> Vec3 {
        self.contact_with_restitution(normal, support_velocity, support_inv_mass, friction, 0.)
    }

    /// Normal impulse with coefficient of restitution `e` in `[0, 1]` and Coulomb `friction`.
    /// Return the impulse on the particle. Apply its opposite to the support's free axis.
    pub fn contact_with_restitution(
        &mut self,
        normal: Vec3,
        support_velocity: Vec3,
        support_inv_mass: f32,
        friction: f32,
        restitution: f32,
    ) -> Vec3 {
        let relative = self.velocity() - support_velocity;
        let vn = relative.dot(normal);
        if vn >= 0. {
            return Vec3::ZERO;
        }
        let inv_mass = 1. / self.mass;
        let e = restitution.clamp(0., 1.);
        // Suppress micro-bounces below 0.35 m/s so resting bodies settle cleanly without jitter.
        let bounce = if -vn > 0.35 { e } else { 0. };
        let jn =
            (-(1. + bounce) * vn / (inv_mass + normal.y * normal.y * support_inv_mass)).max(0.);
        let mut impulse = jn * normal;
        let tangent = relative - normal * vn;
        if let Some(dir) = tangent.try_normalize() {
            let jt = tangent.length() / (inv_mass + dir.y * dir.y * support_inv_mass);
            impulse -= dir * jt.min(friction * jn);
        }
        self.impulse(impulse);
        impulse
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impact_conserves_vertical_momentum_and_limits_sliding_impulse() {
        let mut b = Particle {
            position: Vec3::ZERO,
            momentum: Vec3::new(200., -144., 0.),
            mass: 48.,
        };
        let (m, vy) = (22., 0.25);
        let before = b.momentum.y + m * vy;
        let impulse = b.contact(Vec3::Y, Vec3::Y * vy, 1. / m, 0.3);
        let out = vy - impulse.y / m;
        assert!((b.momentum.y + m * out - before).abs() < 1e-4);
        assert!((b.velocity().y - out).abs() < 1e-5);
        assert!((impulse.x.abs() - 0.3 * impulse.y).abs() < 1e-4);
        assert_eq!(
            b.contact(Vec3::Y, Vec3::Y * (out - 1.), 1. / m, 0.3),
            Vec3::ZERO
        );
    }
}
