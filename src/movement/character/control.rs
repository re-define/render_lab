//! Camera-relative planar input for characters with no animation-specific root producer.
use super::{CHARACTER_BODY, CharacterPhysics, PROPOSED, ProposedMotion, RESOLVED, ResolvedMotion};
use crate::{
    engine::{
        FixedDomain, Schedule,
        SimulationData::{Component, LocalTransformsById},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
    movement::{MovementDriver, RootMotionRequest},
    scene::{Id, World},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Persistent, parent-space desired velocity authored by AI or gameplay instead of player input.
pub const PLANAR_INTENT: &str = "engine.character.planar_intent";
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct PlanarIntent {
    pub velocity: Vec2,
    pub facing: glam::Quat,
}

pub const CONTROL: &str = "engine.character.planar_control";
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct PlanarControl {
    speed: f32,
    velocity: Vec2,
}
impl World {
    pub fn enable_character_control(&mut self, actor: Id, speed: f32) -> Result<()> {
        ensure!(
            speed.is_finite() && speed > 0.,
            "invalid character control speed"
        );
        ensure!(
            self.entities.has_component(actor, CHARACTER_BODY),
            "planar control requires a character body"
        );
        self.set_typed_component(
            actor,
            CONTROL,
            PlanarControl {
                speed,
                velocity: Vec2::ZERO,
            },
        );
        Ok(())
    }
}
pub const DRIVER: MovementDriver = MovementDriver {
    component: CONTROL,
    camera_follows: |_, _| true,
    active: |world, actor| {
        Ok(world
            .typed_component::<PlanarControl>(actor, CONTROL)?
            .context("missing planar controller")?
            .velocity
            != Vec2::ZERO)
    },
    apply: |world, actor, input, context| {
        let mut c = *world
            .typed_component::<PlanarControl>(actor, CONTROL)?
            .context("missing planar controller")?;
        let (axis, _) = context.space.resolve_in_parent(world, actor, input)?;
        c.velocity = axis * c.speed;
        world.set_typed_component(actor, CONTROL, c);
        Ok(())
    },
};
struct Drive;
impl SimulationSystem for Drive {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(CONTROL),
            after: &[],
        }
    }
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Planar character input",
            reads: &[
                Component(CONTROL),
                Component(PLANAR_INTENT),
                Component(RESOLVED),
                LocalTransformsById,
            ],
            writes: &[Component(PROPOSED)],
        }
    }
    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        Ok(TransformTargets {
            reads: bindings
                .component_owners(CONTROL)?
                .iter()
                .chain(bindings.component_owners(PLANAR_INTENT)?)
                .copied()
                .collect(),
            writes: vec![],
        })
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        let players = cx.component_owners(CONTROL)?;
        let autonomous = cx.component_owners(PLANAR_INTENT)?;
        for &id in players.iter().chain(
            autonomous
                .iter()
                .filter(|id| players.binary_search(id).is_err()),
        ) {
            if !cx.region_contact_ready(id) {
                continue;
            }
            let local = cx.local(id)?.context("missing character root")?;
            let target = if let Some(c) = cx.component::<PlanarControl>(id, CONTROL)? {
                let v = c.velocity;
                Mat4::from_translation(Vec3::new(v.x, 0., v.y) * dt) * local
            } else {
                let ai = cx
                    .component::<PlanarIntent>(id, PLANAR_INTENT)?
                    .context("missing planar intent")?;
                let (scale, _, position) = local.to_scale_rotation_translation();
                Mat4::from_scale_rotation_translation(
                    scale,
                    ai.facing,
                    position + Vec3::new(ai.velocity.x, 0., ai.velocity.y) * dt,
                )
            };
            let previous = cx.component::<ResolvedMotion>(id, RESOLVED)?;
            let proposal = ProposedMotion::next(
                previous.as_deref(),
                RootMotionRequest::new(target)?,
                None,
                None,
            )?;
            cx.set_typed_component(id, PROPOSED, proposal)?;
        }
        Ok(())
    }
}
/// Default fixed domain for the planar producer, its mover, and consumers of the result.
pub fn clock() -> FixedDomain {
    crate::engine::FixedDomain::from_movement_config(CONTROL, crate::config::simulation::movement())
}

pub fn install(world: &World, schedule: &mut Schedule, domain: FixedDomain) -> Result<()> {
    schedule.add_fixed_system(domain, Arc::new(Drive))?;
    super::install(world, schedule, CharacterPhysics::new(domain, &[CONTROL]))
}
