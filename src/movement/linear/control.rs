//! Convert player input to parent-space planar velocity for a selected ordinary body.
//! On simulated bodies, input sets `target_velocity` and `Integrate` applies bounded
//! horizontal traction so external physical impulses are preserved rather than overwritten.
use crate::movement::{MoveContext, MovementDriver, MovementInput};
use crate::scene::{Id, World};
use anyhow::{Context, Result, ensure};
use glam::Vec2;
use serde::{Deserialize, Serialize};

fn default_max_acceleration() -> f32 {
    24.0
}

/// Opt-in planar controls. Bodies with only `LINEAR_BODY` retain authored motion.
pub const CONTROL: &str = "engine.motion.linear_control";
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct LinearControl {
    pub speed: f32,
    /// Horizontal traction limit while supported (m/s²). Equivalent to `μ·g` for a friction drive.
    #[serde(default = "default_max_acceleration")]
    pub max_acceleration: f32,
    /// Fraction of `max_acceleration` available without support under gravity (0 = ballistic).
    #[serde(default)]
    pub air_control: f32,
    #[serde(default)]
    pub(super) engaged: bool,
}

impl LinearControl {
    /// Traction authority in `[0, 1]` for a body with the given support and constant acceleration.
    pub(super) fn authority(self, body: &super::LinearBody) -> f32 {
        if body.support.is_some() || body.acceleration == glam::Vec3::ZERO {
            1.
        } else {
            self.air_control.clamp(0., 1.)
        }
    }
}

pub const DRIVER: MovementDriver = MovementDriver {
    component: CONTROL,
    camera_follows: |_, _| true,
    active: |world, id| {
        Ok(world
            .typed_component::<LinearControl>(id, CONTROL)?
            .context("missing linear controller")?
            .engaged)
    },
    apply: drive,
};

fn drive(world: &mut World, id: Id, input: MovementInput, context: MoveContext) -> Result<()> {
    let mut controller = *world
        .typed_component::<LinearControl>(id, CONTROL)?
        .context("missing linear controller")?;
    let mut body = world
        .linear_body(id)?
        .context("linear control requires a body")?;
    let (planar, _) = context.space.resolve_in_parent(world, id, input.planar)?;
    let speed = controller.speed * if input.sprint { 1.5 } else { 1.0 };
    let velocity = planar * speed;
    body.target_velocity.x = velocity.x;
    body.target_velocity.z = velocity.y;
    if body.acceleration == glam::Vec3::ZERO {
        body.target_velocity.y = input.vertical * speed;
    }
    controller.engaged = velocity != Vec2::ZERO || input.vertical.abs() > 1e-6;
    world.set_linear_body(id, body)?;
    world.set_typed_component(id, CONTROL, controller);
    Ok(())
}

impl World {
    pub fn disable_linear_control(&mut self, id: Id) -> Result<()> {
        if let Some(control) = self.typed_component::<LinearControl>(id, CONTROL)? {
            if control.engaged {
                drive(self, id, MovementInput::default(), MoveContext::default())?;
            }
            self.remove_typed_component(id, CONTROL);
            if self.control_selection() == Some(Some(id)) {
                self.select_control_target(None);
            }
        }
        Ok(())
    }

    pub fn enable_linear_control(&mut self, id: Id, speed: f32) -> Result<()> {
        ensure!(
            speed.is_finite() && speed > 0.,
            "control speed must be finite and positive"
        );
        self.linear_body(id)?
            .context("linear control requires a body")?;
        let (engaged, max_acceleration, air_control) = self
            .typed_component::<LinearControl>(id, CONTROL)?
            .map_or((false, default_max_acceleration(), 0.), |c| {
                (c.engaged, c.max_acceleration, c.air_control)
            });
        self.set_typed_component(
            id,
            CONTROL,
            LinearControl {
                speed,
                max_acceleration,
                air_control,
                engaged,
            },
        );
        Ok(())
    }
}
