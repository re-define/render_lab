//! Persistent state and tuning of a simulated character root (translation-only body).
use crate::{
    physics::{Capsule, Particle, SupportFace},
    scene::{Id, World},
};
use anyhow::{Result, ensure};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

pub use crate::scene::keys::CHARACTER_BODY;

/// Tuning shared by every character mover. All values are SI and configurable per character.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MoverSettings {
    /// Highest ledge (m) a grounded body steps onto or down from without becoming airborne.
    pub max_step: f32,
    /// Ground drive limit as a multiple of the supported weight (`μ` of the shoe/ground pair).
    /// Slopes reduce the normal force and therefore the available traction.
    pub traction: f32,
    /// Fraction of `traction` available while airborne (0 = purely ballistic flight).
    pub air_control: f32,
    /// Coulomb friction applied by the landing impulse.
    pub landing_friction: f32,
    /// Coulomb friction against blocking walls and ceilings.
    pub wall_friction: f32,
    /// Minimum world-up component of a walkable support normal (`0.65` ≈ 49.5°; realistic human walking ≈ `0.82` / 35°).
    pub walkable_normal_y: f32,
    /// Grace window (seconds) after walking off a ledge during which jumps are still honoured.
    /// Defaults to `0.0` (strictly grounded launches); interactive platforming scenes can set `~0.12`.
    pub coyote_window: f32,
}

impl Default for MoverSettings {
    fn default() -> Self {
        let cfg = crate::config::simulation::movement();
        Self {
            max_step: cfg.max_step_m,
            traction: cfg.traction,
            air_control: cfg.air_control,
            landing_friction: cfg.landing_friction,
            wall_friction: cfg.wall_friction,
            walkable_normal_y: cfg.walkable_normal_y,
            coyote_window: 0.0,
        }
    }
}

impl MoverSettings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.max_step)
                && self.traction.is_finite()
                && self.traction >= 0.
                && (0.0..=1.0).contains(&self.air_control)
                && (0.0..=2.0).contains(&self.landing_friction)
                && (0.0..=2.0).contains(&self.wall_friction)
                && (0.0..=1.0).contains(&self.walkable_normal_y)
                && (0.0..=0.5).contains(&self.coyote_window),
            "invalid character mover settings"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct PreviousFace {
    center: Vec3,
    rotation: Quat,
}

impl PreviousFace {
    pub fn of(face: SupportFace) -> Self {
        Self {
            center: face.center,
            rotation: face.rotation,
        }
    }

    pub fn pose(self) -> (Vec3, Quat) {
        (self.center, self.rotation)
    }
}

/// A character root simulated as a point mass with a vertical capsule proxy. Posed limbs
/// supply contact intents (grip load, launches) through `ProposedMotion`.
#[derive(Clone, Serialize, Deserialize)]
pub struct CharacterBody {
    pub particle: Particle,
    #[serde(default)]
    pub mode: Option<super::modes::ModeState>,
    /// Opt in to enter/stay/exit events for authored sensor volumes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensors: Option<crate::physics::SensorTracker>,
    /// Gravitational acceleration magnitude (m/s², acting along parent −Y).
    pub gravity: f32,
    /// Vertical takeoff impulse (N·s) for a launch with `vertical_scale = 1`.
    pub jump_impulse: f32,
    pub support: Option<Id>,
    pub flight_time: f32,
    pub landing_impulse: f32,
    pub palm_impulse: f32,
    #[serde(default)]
    pub capsule: Capsule,
    #[serde(default = "default_crowd_separation")]
    pub crowd_separation: bool,
    #[serde(default)]
    pub settings: MoverSettings,
    /// Remaining coyote-time grace window (seconds) after stepping off a ledge.
    #[serde(default)]
    pub coyote_time: f32,
    /// Buffered jump window (seconds) so slightly early jump presses launch on touchdown.
    #[serde(default)]
    pub jump_buffer: f32,
    #[serde(default)]
    pub(super) previous_faces: Vec<(Id, PreviousFace)>,
    #[serde(default)]
    pub(super) base_velocity: Vec3,
}

fn default_crowd_separation() -> bool {
    true
}

impl CharacterBody {
    /// Construct a root at rest using the project's movement and physics tuning.
    pub fn new(at: Vec3) -> Self {
        let movement = crate::config::simulation::movement();
        Self {
            mode: None,
            sensors: None,
            particle: Particle {
                position: at,
                momentum: Vec3::ZERO,
                mass: movement.character_mass_kg,
            },
            gravity: crate::config::simulation::physics().gravity_m_s2,
            jump_impulse: movement.jump_impulse_ns,
            support: None,
            flight_time: 0.,
            landing_impulse: 0.,
            palm_impulse: 0.,
            capsule: Capsule::default(),
            crowd_separation: true,
            settings: MoverSettings::default(),
            coyote_time: 0.,
            jump_buffer: 0.,
            previous_faces: Vec::new(),
            base_velocity: Vec3::ZERO,
        }
    }

    pub(crate) fn rebase(&mut self, shift: Vec3) {
        self.particle.position -= shift;
        if let Some(mode) = &mut self.mode {
            mode.rebase(shift);
        }
        for (_, face) in &mut self.previous_faces {
            face.center -= shift;
        }
    }

    pub fn remap_supports(&mut self, map: impl Fn(Id) -> Id) {
        self.support = self.support.map(&map);
        if let Some(sensors) = &mut self.sensors {
            sensors.remap(&map);
        }
        if let Some(mode) = &mut self.mode {
            mode.attachment = mode.attachment.map(&map);
        }
        for (id, _) in &mut self.previous_faces {
            *id = map(*id);
        }
    }

    pub fn forget_support(&mut self, removed: Id) {
        if self.mode.is_some_and(|m| m.attachment == Some(removed)) {
            self.mode = None;
        }
        if self.support == Some(removed) {
            self.support = None;
            self.base_velocity = Vec3::ZERO;
        }
        self.previous_faces.retain(|(id, _)| *id != removed);
    }

    pub fn reset_motion(&mut self, at: Vec3) {
        self.mode = None;
        self.particle.position = at;
        self.particle.momentum = Vec3::ZERO;
        self.support = None;
        self.flight_time = 0.;
        self.landing_impulse = 0.;
        self.palm_impulse = 0.;
        self.base_velocity = Vec3::ZERO;
        self.previous_faces.clear();
    }

    pub fn validate(&self) -> Result<()> {
        self.capsule.validate()?;
        self.settings.validate()?;
        ensure!(
            self.mode.is_none_or(|m| m.valid())
                && self.particle.position.is_finite()
                && self.particle.momentum.is_finite()
                && self.particle.mass.is_finite()
                && self.particle.mass > 0.
                && self.base_velocity.is_finite()
                && self.previous_faces.iter().all(|(_, prior)| {
                    let (p, q) = prior.pose();
                    p.is_finite() && q.is_finite() && q.is_normalized()
                })
                && self.gravity.is_finite()
                && self.gravity > 0.
                && self.jump_impulse.is_finite()
                && self.jump_impulse > 0.,
            "invalid character dynamics"
        );
        Ok(())
    }
}

impl World {
    pub fn character_body(&self, id: Id) -> Result<Option<CharacterBody>> {
        Ok(self
            .typed_component::<CharacterBody>(id, CHARACTER_BODY)?
            .map(|body| body.into_owned()))
    }

    pub fn set_character_body(&mut self, id: Id, body: CharacterBody) -> Result<()> {
        body.validate()?;
        ensure!(
            self.entities.contains_key(&id),
            "missing character body entity {id}"
        );
        ensure!(
            !self
                .entities
                .has_component(id, crate::movement::linear::LINEAR_BODY),
            "entity {id} already has a linear body"
        );
        crate::movement::register_scene_hooks();
        self.set_typed_component(id, CHARACTER_BODY, body);
        Ok(())
    }

    pub fn resolved_motion(&self, id: Id) -> Result<Option<super::ResolvedMotion>> {
        Ok(self
            .typed_component::<super::ResolvedMotion>(id, super::RESOLVED)?
            .map(|m| m.into_owned()))
    }
}
