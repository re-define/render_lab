//! Convert player input to parent-space planar velocity for a selected ordinary body.
//! On simulated bodies, input sets `target_velocity` and `Integrate` applies bounded
//! horizontal traction so external physical impulses are preserved rather than overwritten.
use crate::movement::{AnalogMove, MoveContext, MovementDriver};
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
    #[serde(default = "default_max_acceleration")]
    pub max_acceleration: f32,
    #[serde(default)]
    pub(super) engaged: bool,
}

impl LinearControl {
    pub fn is_engaged(self) -> bool {
        self.engaged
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

fn drive(world: &mut World, id: Id, input: AnalogMove, context: MoveContext) -> Result<()> {
    let mut controller = *world
        .typed_component::<LinearControl>(id, CONTROL)?
        .context("missing linear controller")?;
    let mut body = world
        .linear_body(id)?
        .context("linear control requires a body")?;
    let (planar, _) = context.space.resolve_in_parent(world, id, input)?;
    let velocity = planar * controller.speed;
    body.target_velocity.x = velocity.x;
    body.target_velocity.z = velocity.y;
    controller.engaged = velocity != Vec2::ZERO;
    world.set_linear_body(id, body)?;
    world.set_typed_component(id, CONTROL, controller);
    Ok(())
}

impl World {
    pub fn disable_linear_control(&mut self, id: Id) -> Result<()> {
        if let Some(control) = self.typed_component::<LinearControl>(id, CONTROL)? {
            if control.engaged {
                drive(self, id, AnalogMove::default(), MoveContext::default())?;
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
        let (engaged, max_acceleration) = self
            .typed_component::<LinearControl>(id, CONTROL)?
            .map_or((false, default_max_acceleration()), |c| {
                (c.engaged, c.max_acceleration)
            });
        self.set_typed_component(
            id,
            CONTROL,
            LinearControl {
                speed,
                max_acceleration,
                engaged,
            },
        );
        Ok(())
    }
}
