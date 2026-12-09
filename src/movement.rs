//! Per-entity control input, reference-frame projection, and the handoff from proposed to resolved root motion.
pub mod character;
pub mod linear;
pub mod physics_scene;
pub mod traversal;
use crate::scene::{Id, Mobility, MotionPolicy, PhysicsParticipation, World};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec2, Vec3};
pub use physics_scene::{
    CharacterSoA, CharacterSpawnDesc, PhysicsScene, PhysicsSceneDelta, PhysicsSimCallback,
};

/// Remap local prefab entity IDs stored inside movement components on placement activation.
pub(crate) fn remap_prefab_references(
    entity: &mut crate::scene::Entity,
    map: &dyn Fn(Id) -> Id,
) -> Result<()> {
    macro_rules! component {
        ($key:expr, $ty:ty, $remap:expr) => {
            if let Some(raw) = entity.components.get_mut($key) {
                let mut value: $ty = serde_json::from_value(raw.clone())?;
                $remap(&mut value);
                *raw = serde_json::to_value(value)?;
            }
        };
    }
    component!(
        character::CHARACTER_BODY,
        character::CharacterBody,
        |v: &mut character::CharacterBody| v.remap_supports(map)
    );
    component!(
        linear::LINEAR_BODY,
        linear::LinearBody,
        |v: &mut linear::LinearBody| v.support = v.support.map(map)
    );
    component!(
        character::PROPOSED,
        character::ProposedMotion,
        |v: &mut character::ProposedMotion| v.remap_attachments(map)
    );
    component!(
        character::RESOLVED,
        character::ResolvedMotion,
        |v: &mut character::ResolvedMotion| v.support = v.support.map(map)
    );
    Ok(())
}

fn ragdoll_read_velocity(world: &World, actor: Id) -> Result<Option<Vec3>> {
    Ok(world.character_body(actor)?.map(|b| b.particle.velocity()))
}

fn ragdoll_handoff(world: &mut World, actor: Id, local: Mat4, velocity: Vec3) -> Result<()> {
    let motion = character::ProposedMotion::next(
        world.resolved_motion(actor)?.as_ref(),
        RootMotionRequest::new(local)?,
        Some(velocity),
        None,
    )?;
    if let Some(mut b) = world.character_body(actor)? {
        b.reset_motion(local.w_axis.truncate());
        b.particle.momentum = velocity * b.particle.mass;
        b.validate()?;
        world.set_character_body(actor, b)?;
        world.set_typed_component(actor, character::PROPOSED, motion);
    }
    Ok(())
}

/// Register movement validation, policy-transition, prefab-remapping, ragdoll-handoff, and
/// floating-origin rebase hooks with `scene::hooks` & `animation::playback::ragdoll` (once).
pub fn register_scene_hooks() {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    REGISTERED.call_once(|| {
        crate::scene::hooks::register_default_region_rebase(rebase_root_motion);
        crate::scene::hooks::register_default_validator(linear::validate_motion_hook);
        crate::scene::hooks::register_default_motion_policy_hook(
            linear::transfer_velocity_on_policy_change,
        );
        crate::scene::hooks::register_default_prefab_references(remap_prefab_references);
        crate::scene::hooks::register_root_motion_adapter(crate::scene::hooks::RootMotionAdapter {
            read_velocity: ragdoll_read_velocity,
            handoff: ragdoll_handoff,
        });
    });
}

/// Shift persistent parent-space positions for a root entity during a floating-origin change.
pub(crate) fn rebase_root_motion(world: &mut World, id: Id, shift: Vec3) -> Result<()> {
    if let Some(mut body) = world.character_body(id)? {
        body.rebase(shift);
        world.set_typed_component(id, character::CHARACTER_BODY, body);
    }
    if let Some(proposed) =
        world.typed_component::<character::ProposedMotion>(id, character::PROPOSED)?
    {
        let mut proposed = *proposed;
        proposed.root.0.w_axis -= shift.extend(0.);
        world.set_typed_component(id, character::PROPOSED, proposed);
    }
    if let Some(mut resolved) = world.resolved_motion(id)? {
        resolved.root_local.w_axis -= shift.extend(0.);
        if let Some(at) = &mut resolved.events.landed_at {
            *at -= shift;
        }
        for face in std::sync::Arc::make_mut(&mut resolved.surfaces) {
            face.rebase(shift);
        }
        world.set_typed_component(id, character::RESOLVED, resolved);
    }
    Ok(())
}

/// Resolve and validate project-wide physics, movement and animation tuning at startup.
pub fn validate_configuration() -> Result<()> {
    crate::config::simulation::validate()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoveIntent {
    pub side: i8,
    pub forward: i8,
}

/// Normalized input axes supplied by replay, gamepad, AI, or the keyboard adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnalogMove {
    pub side: f32,
    pub forward: f32,
}
impl From<MoveIntent> for AnalogMove {
    fn from(keys: MoveIntent) -> Self {
        Self {
            side: f32::from(keys.side),
            forward: f32::from(keys.forward),
        }
    }
}

/// Structured multi-axis & action movement command for generalized controllers (characters,
/// vehicles, flying drones, AI agents).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MovementInput {
    pub planar: AnalogMove,
    pub vertical: f32,
    pub jump: bool,
    pub sprint: bool,
    pub actions: u32,
}

impl From<AnalogMove> for MovementInput {
    fn from(planar: AnalogMove) -> Self {
        Self {
            planar,
            ..Default::default()
        }
    }
}

impl From<MoveIntent> for MovementInput {
    fn from(keys: MoveIntent) -> Self {
        Self::from(AnalogMove::from(keys))
    }
}

/// Reference frame in which planar `(side, forward)` movement axes are expressed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum InputSpace {
    /// Interpret `(side, forward)` directly in the controlled entity's parent frame.
    #[default]
    ParentLocal,
    /// Interpret `(side, forward)` relative to the horizontal camera azimuth `yaw` (radians).
    CameraRelative { yaw: f32 },
}

/// Character heading policy when responding to planar movement commands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FacingMode {
    /// Turn the character root toward the desired movement direction.
    #[default]
    OrientToMovement,
    /// Lock character facing (to camera forward in `CameraRelative`, or current heading in `ParentLocal`) and strafe/backpedal.
    Strafe,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoveContext {
    pub space: InputSpace,
    pub facing: FacingMode,
}

impl InputSpace {
    /// Resolve `(side, forward)` into a parent-space planar vector `(x, z)` and optional
    /// parent-space camera forward vector `(fx, fz)` for `FacingMode::Strafe`.
    pub fn resolve_in_parent(
        self,
        world: &World,
        entity: Id,
        intent: AnalogMove,
    ) -> Result<(Vec2, Option<Vec2>)> {
        let clamped = Vec2::new(intent.side, intent.forward).clamp_length_max(1.0);
        match self {
            Self::ParentLocal => Ok((clamped, None)),
            Self::CameraRelative { yaw } => {
                ensure!(yaw.is_finite(), "non-finite camera yaw");
                // Camera::eye sits at +distance * (sin(yaw), .., cos(yaw)), so view forward is (-sin(yaw), 0, -cos(yaw)).
                let cam_fwd = Vec3::new(-yaw.sin(), 0., -yaw.cos());
                let cam_right = Vec3::new(yaw.cos(), 0., -yaw.sin());
                let world_vec = cam_right * clamped.x + cam_fwd * clamped.y;
                let mut parent_world = Mat4::IDENTITY;
                let mut cursor = world.entities.get(&entity).and_then(|e| e.parent);
                while let Some(p) = cursor {
                    let row = world
                        .entities
                        .get(&p)
                        .context("missing movement ancestor")?;
                    parent_world = row.local * parent_world;
                    cursor = row.parent;
                }
                ensure!(
                    parent_world.determinant().abs() > 1e-12,
                    "singular movement parent frame"
                );
                let inv = parent_world.inverse();
                let local_vec = inv.transform_vector3(world_vec);
                let local_fwd = inv.transform_vector3(cam_fwd);
                let planar = Vec2::new(local_vec.x, local_vec.z);
                let planar = if planar.length_squared() > 1e-8 {
                    planar.normalize() * clamped.length()
                } else {
                    Vec2::ZERO
                };
                let fwd_2d = Vec2::new(local_fwd.x, local_fwd.z).try_normalize();
                Ok((planar, fwd_2d))
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct MovementDriver {
    pub component: &'static str,
    pub camera_follows: fn(&World, Id) -> bool,
    pub active: fn(&World, Id) -> Result<bool>,
    pub apply: fn(&mut World, Id, MovementInput, MoveContext) -> Result<()>,
}

#[derive(Clone, Default)]
pub struct MovementControls {
    drivers: Vec<MovementDriver>,
    facing_mode: FacingMode,
}
impl MovementControls {
    pub fn new(driver: Option<MovementDriver>) -> Self {
        Self {
            drivers: driver.into_iter().collect(),
            facing_mode: FacingMode::OrientToMovement,
        }
    }
    pub fn facing_mode(&self) -> FacingMode {
        self.facing_mode
    }
    pub fn set_facing_mode(&mut self, mode: FacingMode) {
        self.facing_mode = mode;
    }
    pub fn register(&mut self, driver: MovementDriver) -> Result<()> {
        ensure!(
            !self
                .drivers
                .iter()
                .any(|other| other.component == driver.component),
            "duplicate movement driver for {}",
            driver.component
        );
        self.drivers.push(driver);
        Ok(())
    }
    pub fn target(&self, world: &World) -> Option<Id> {
        if let Some(target) = world.control_selection() {
            return target.filter(|&id| self.driver(world, id).is_ok());
        }
        self.drivers
            .iter()
            .filter_map(|d| {
                world
                    .entities
                    .component_owners(d.component)
                    .first()
                    .copied()
            })
            .min()
    }
    pub fn candidates(&self, world: &World) -> Vec<Id> {
        let mut ids: Vec<_> = self
            .drivers
            .iter()
            .flat_map(|d| world.entities.component_owners(d.component).iter().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

impl crate::scene::regions::ActorDrivers for MovementControls {
    fn candidates(&self, world: &World) -> Vec<Id> {
        MovementControls::candidates(self, world)
    }
    fn target(&self, world: &World) -> Option<Id> {
        MovementControls::target(self, world)
    }
}

impl MovementControls {
    pub(crate) fn validate(&self, world: &World) -> Result<()> {
        if self.drivers.len() > 1 {
            for id in self.candidates(world) {
                self.driver(world, id)?;
            }
        }
        Ok(())
    }
    fn driver(&self, world: &World, id: Id) -> Result<&MovementDriver> {
        ensure!(
            world.entities.contains_key(&id),
            "missing controlled entity"
        );
        let mut matching = self
            .drivers
            .iter()
            .filter(|d| world.entities.has_component(id, d.component));
        let driver = matching
            .next()
            .with_context(|| format!("entity {id} has no registered movement driver"))?;
        ensure!(
            matching.next().is_none(),
            "entity {id} has ambiguous movement drivers"
        );
        Ok(driver)
    }
    pub fn select(&mut self, world: &mut World, id: Id) -> Result<()> {
        self.driver(world, id)?;
        if let Some(old) = self.target(world)
            && old != id
            && self.active(world, old)?
        {
            self.apply_analog(world, old, AnalogMove::default())?;
        }
        world.select_control_target(Some(id));
        Ok(())
    }
    pub fn camera_follows(&self, world: &World, id: Id) -> bool {
        self.driver(world, id)
            .is_ok_and(|d| (d.camera_follows)(world, id))
    }
    pub fn active(&self, world: &World, id: Id) -> Result<bool> {
        (self.driver(world, id)?.active)(world, id)
    }
    pub fn apply(&self, world: &mut World, id: Id, keys: MoveIntent) -> Result<()> {
        self.apply_analog(world, id, keys.into())
    }
    /// Route a structured [`MovementInput`] (planar + vertical + jump/sprint/actions) to entity `id`.
    pub fn apply_input(
        &self,
        world: &mut World,
        id: Id,
        input: MovementInput,
        context: MoveContext,
    ) -> Result<()> {
        ensure!(
            (-1.0..=1.0).contains(&input.planar.side)
                && (-1.0..=1.0).contains(&input.planar.forward)
                && (-1.0..=1.0).contains(&input.vertical),
            "movement axes must be finite and in -1..=1"
        );
        (self.driver(world, id)?.apply)(world, id, input, context)?;
        if input.jump
            && let Some(mut body) = world.character_body(id)?
        {
            if body.support.is_some()
                || (body.settings.coyote_window > 0.0 && body.coyote_time > 0.0)
            {
                body.particle.momentum.y += body.jump_impulse;
                body.support = None;
                body.coyote_time = 0.0;
                body.jump_buffer = 0.0;
                world.set_character_body(id, body)?;
            } else if body.settings.coyote_window > 0.0 {
                body.jump_buffer = 0.12;
                world.set_character_body(id, body)?;
            }
        }
        Ok(())
    }
    /// Route a structured [`MovementInput`] to the currently selected control target, if any.
    pub fn apply_input_to_target(
        &self,
        world: &mut World,
        input: MovementInput,
        context: MoveContext,
    ) -> Result<Option<Id>> {
        let Some(id) = self.target(world) else {
            return Ok(None);
        };
        self.apply_input(world, id, input, context)?;
        Ok(Some(id))
    }
    pub fn apply_in_camera(
        &self,
        world: &mut World,
        id: Id,
        keys: MoveIntent,
        camera_yaw: f32,
    ) -> Result<()> {
        self.apply_analog_with_context(
            world,
            id,
            keys.into(),
            MoveContext {
                space: InputSpace::CameraRelative { yaw: camera_yaw },
                facing: self.facing_mode,
            },
        )
    }
    pub fn apply_analog(&self, world: &mut World, id: Id, intent: AnalogMove) -> Result<()> {
        self.apply_analog_with_context(
            world,
            id,
            intent,
            MoveContext {
                space: InputSpace::ParentLocal,
                facing: self.facing_mode,
            },
        )
    }
    pub fn apply_analog_with_context(
        &self,
        world: &mut World,
        id: Id,
        intent: AnalogMove,
        context: MoveContext,
    ) -> Result<()> {
        ensure!(
            (-1.0..=1.0).contains(&intent.side) && (-1.0..=1.0).contains(&intent.forward),
            "movement axes must be finite and in -1..=1"
        );
        (self.driver(world, id)?.apply)(world, id, MovementInput::from(intent), context)
    }
}

/// Desired end-of-substep transform in the parent frame (metres). Producers do not write
/// the entity transform. A simulated translation must come from that substep's solver.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct RootMotionRequest(Mat4);

/// Physical translation in parent space and optional rotation from an angular solver.
#[derive(Clone, Copy)]
pub struct SolvedRoot {
    pub position: Vec3,
    pub rotation: Option<Quat>,
}

impl RootMotionRequest {
    pub fn new(target_local: Mat4) -> Result<Self> {
        ensure!(target_local.is_finite(), "non-finite root motion target");
        Ok(Self(target_local))
    }

    pub fn target_local(self) -> Mat4 {
        self.0
    }

    pub fn resolve(
        self,
        policy: MotionPolicy,
        current_local: Mat4,
        simulated_position: Option<Vec3>,
    ) -> Result<Mat4> {
        self.resolve_body(
            policy,
            current_local,
            simulated_position.map(|position| SolvedRoot {
                position,
                rotation: None,
            }),
        )
    }
    pub fn resolve_body(
        self,
        policy: MotionPolicy,
        current_local: Mat4,
        solved: Option<SolvedRoot>,
    ) -> Result<Mat4> {
        ensure!(current_local.is_finite(), "non-finite current root");
        policy.validate()?;
        if policy.physics == PhysicsParticipation::Simulated {
            let solved = solved.context("simulated root motion requires a physics solver")?;
            ensure!(
                solved.position.is_finite(),
                "non-finite simulated root position"
            );
            if let Some(rotation) = solved.rotation {
                ensure!(
                    rotation.is_finite() && rotation.is_normalized(),
                    "invalid simulated root rotation"
                );
                let determinant = self.0.determinant();
                ensure!(
                    determinant.is_finite() && determinant != 0.,
                    "singular rigid root transform"
                );
                let (scale, _, _) = self.0.to_scale_rotation_translation();
                ensure!(scale.is_finite(), "invalid rigid root scale");
                return Ok(Mat4::from_scale_rotation_translation(
                    scale,
                    rotation,
                    solved.position,
                ));
            }
            let mut resolved = self.0;
            resolved.w_axis = solved.position.extend(1.);
            Ok(resolved)
        } else {
            ensure!(
                solved.is_none(),
                "physics cannot submit a translation for a nonsimulated root"
            );
            Ok(if policy.mobility == Mobility::Static {
                current_local
            } else {
                self.0
            })
        }
    }
}
