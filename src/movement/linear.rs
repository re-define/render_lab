//! Translation in parent coordinates. Distance is measured in metres and time in seconds.
mod collide;
pub(crate) mod control;
mod integrate;
use crate::{
    movement::character::{CHARACTER_BODY, CharacterBody},
    physics::{ANGULAR_BODY, AngularBody},
    scene::{Id, MOTION_POLICY, MotionPolicy, PhysicsParticipation, World},
};
use anyhow::{Context, Result, ensure};
pub use control::{CONTROL, DRIVER, LinearControl};
use glam::Vec3;
pub use integrate::register;
use serde::{Deserialize, Serialize};

pub const CLOCK: &str = "movement";
pub use crate::scene::keys::LINEAR_BODY;

pub(super) fn validate_motion_hook(world: &World) -> Result<()> {
    world.validate_motion_components().map(|_| ())
}

pub(crate) fn transfer_velocity_on_policy_change(
    world: &mut World,
    id: Id,
    previous: MotionPolicy,
    policy: MotionPolicy,
) -> Result<()> {
    use crate::scene::Mobility;
    // Transfer the live parent-space velocity between the two movable linear solvers.
    // Initial authoring and a static interval preserve the explicitly authored command.
    if previous.mobility == Mobility::Movable
        && policy.mobility == Mobility::Movable
        && (previous.physics == PhysicsParticipation::Simulated)
            != (policy.physics == PhysicsParticipation::Simulated)
        && let Some(mut body) = world.linear_body(id)?
    {
        if policy.physics == PhysicsParticipation::Simulated {
            body.momentum = body.target_velocity * body.mass;
        } else {
            body.target_velocity = body.momentum / body.mass;
        }
        world.set_linear_body(id, body)?;
    }
    Ok(())
}

/// Parameters and current momentum survive save/load. Kinematic velocity and gravity are independent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearBody {
    pub mass: f32,
    pub momentum: Vec3,
    pub target_velocity: Vec3,
    pub acceleration: Vec3,
    /// Coefficient of restitution in `[0, 1]` on support impact (0 = inelastic).
    #[serde(default)]
    pub restitution: f32,
    /// Walkable support found by the previous simulated step. Planar control only has full
    /// authority while supported (or in zero gravity); see `LinearControl::air_control`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support: Option<Id>,
}
impl Default for LinearBody {
    fn default() -> Self {
        Self {
            mass: 1.,
            momentum: Vec3::ZERO,
            target_velocity: Vec3::ZERO,
            acceleration: Vec3::NEG_Y * crate::config::simulation::physics().gravity_m_s2,
            restitution: 0.,
            support: None,
        }
    }
}
impl LinearBody {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.mass.is_finite()
                && self.mass > 0.
                && self.momentum.is_finite()
                && self.target_velocity.is_finite()
                && self.acceleration.is_finite()
                && (0.0..=1.0).contains(&self.restitution),
            "invalid linear motion parameters"
        );
        Ok(())
    }
}

impl World {
    pub fn linear_body(&self, id: Id) -> Result<Option<LinearBody>> {
        Ok(self
            .typed_component::<LinearBody>(id, LINEAR_BODY)?
            .map(|body| *body))
    }

    pub fn set_linear_body(&mut self, id: Id, body: LinearBody) -> Result<()> {
        body.validate()?;
        ensure!(
            self.entities.contains_key(&id),
            "missing linear body entity"
        );
        ensure!(
            self.root_provider(id).is_none(),
            "entity {id} already has a root motion provider"
        );
        crate::movement::register_scene_hooks();
        self.set_typed_component(id, LINEAR_BODY, body);
        Ok(())
    }

    /// Resolve authored participation once on assembly, before any module claims a root.
    pub(crate) fn install_motion_providers(
        &mut self,
        providers: &'static [crate::scene::RootWriter],
    ) -> Result<()> {
        crate::movement::register_scene_hooks();
        crate::physics::register_scene_hooks();
        self.motion_writers = providers;
        self.check_conflicting_root_writers()?;
        // Stored JSON is decoded once before the policy and body validation passes.
        self.hydrate_components::<MotionPolicy>(MOTION_POLICY)?;
        self.hydrate_components::<crate::physics::BoxCollider>(crate::physics::COLLIDER)?;
        self.hydrate_components::<crate::physics::HeightField>(crate::physics::HEIGHTFIELD)?;
        self.hydrate_components::<crate::physics::Capsule>(crate::physics::CAPSULE)?;
        self.hydrate_components::<crate::physics::Spring>(crate::physics::SPRING)?;
        self.hydrate_components::<f32>(crate::physics::TURNTABLE)?;
        self.hydrate_components::<LinearBody>(LINEAR_BODY)?;
        self.hydrate_components::<CharacterBody>(CHARACTER_BODY)?;
        self.hydrate_components::<AngularBody>(ANGULAR_BODY)?;
        self.hydrate_components::<LinearControl>(CONTROL)?;
        for id in self.validate_motion_components()? {
            self.set_linear_body(id, LinearBody::default())?;
        }
        Ok(())
    }

    fn check_conflicting_root_writers(&self) -> Result<()> {
        let mut claimed = std::collections::BTreeMap::new();
        for writer in self.motion_writers {
            for &id in self.entities.component_owners(writer.component) {
                if writer.active(&self.entities, id)
                    && let Some(other) = claimed.insert(id, writer.component)
                {
                    anyhow::bail!(
                        "entity {id} has conflicting root motion providers {other} and {}",
                        writer.component
                    );
                }
            }
        }
        Ok(())
    }

    /// Return ordinary simulated roots which still need their implicit linear body.
    pub(crate) fn validate_motion_components(&self) -> Result<Vec<Id>> {
        self.check_conflicting_root_writers()?;
        for &id in self.entities.component_owners(LINEAR_BODY) {
            self.linear_body(id)?
                .context("missing linear body")?
                .validate()?;
            ensure!(
                self.root_provider(id).is_none()
                    && !self.entities.has_component(id, CHARACTER_BODY),
                "entity {id} has conflicting root motion providers"
            );
        }
        for &id in self.entities.component_owners(CHARACTER_BODY) {
            self.typed_component::<CharacterBody>(id, CHARACTER_BODY)?
                .context("missing character body")?
                .validate()?;
        }
        let mut ordinary = Vec::new();
        for &id in self.entities.component_owners(MOTION_POLICY) {
            let policy = self.motion_policy(id, MotionPolicy::STATIC)?;
            if policy.physics != PhysicsParticipation::Simulated {
                continue;
            }
            match self.root_provider(id) {
                Some(provider) => ensure!(
                    provider.physics == PhysicsParticipation::Simulated,
                    "entity {id} needs a physics solver for simulated root motion"
                ),
                None if !self.entities.has_component(id, LINEAR_BODY)
                    && !self.entities.has_component(id, CHARACTER_BODY) =>
                {
                    ordinary.push(id)
                }
                None => {}
            }
        }
        for &id in self.entities.component_owners(CONTROL) {
            let control = self
                .typed_component::<LinearControl>(id, CONTROL)?
                .context("missing linear control")?;
            ensure!(
                control.speed.is_finite()
                    && control.speed > 0.
                    && control.max_acceleration.is_finite()
                    && control.max_acceleration > 0.
                    && (0.0..=1.0).contains(&control.air_control),
                "invalid linear control speed on {id}"
            );
            ensure!(
                self.linear_body(id)?.is_some() || ordinary.binary_search(&id).is_ok(),
                "linear control on {id} requires a body"
            );
        }
        Ok(ordinary)
    }
}
