//! Physics-thread Mover controller and Motion Warping state machine for `motion-gym`.
//!
//! Runs inside `lab-physics` at fixed 60 Hz:
//! - Drives player & demo NPCs through grounded locomotion, Coyote/Buffered jumping,
//!   low-gravity flight, and geometry-probed Motion-Warped Vault/Mantle (`modes::VAULT_MANTLE`).
//! - Publishes a lightweight read-only [`GymSharedState`] snapshot (`Arc<RwLock<...>>`)
//!   consumed lock-lightly by off-main-thread UAF animation workers and the 3D debug overlay.

use crate::{
    animation::{MotionWarpSolver, MotionWarpState, WarpMode, WarpTarget, WarpWindow},
    movement::{
        FacingMode, InputSpace, MoveContext, MovementDriver, MovementInput, PhysicsScene,
        PhysicsSimCallback, RootMotionRequest,
        character::{
            CHARACTER_BODY, CharacterBody, Launch, PROPOSED, ProposedMotion, RESOLVED,
            ResolvedMotion, modes,
        },
        traversal::{ProbeRay, TraversalKind, TraversalProbeConfig, scan_obstacle},
    },
    physics::{CHARACTER_COLLISION, CollisionWorld, PartitionedSpatialSnapshot, PhysicsBackend},
    scene::{Id, World},
    sim::{
        FixedDomain,
        SimulationData::{Component, LocalTransformsById, Resource as SimResource},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
};
use anyhow::{Context, Result};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
    time::Duration,
};

pub const GYM_ACTOR: &str = "lab.motion_gym.actor";
pub const GYM_CLOCK: &str = "motion-gym";
pub const ACTION_VAULT_BIT: u32 = 1 << 0;

pub fn clock() -> FixedDomain {
    FixedDomain {
        name: GYM_CLOCK,
        step: Duration::from_secs_f64(1.0 / 60.0),
        max_steps: 8,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GymRole {
    #[default]
    Player,
    /// Continuously patrols and Motion-Warps over the 3 height-varied Vault barriers.
    VaultDemo,
    /// Continuously approaches and Mantles up the stepped ledge tower, then drops and repeats.
    MantleDemo,
    /// Continuously jumps and arcs inside the 0.25g Low-Gravity Zone.
    LowGDemo,
    /// Walks the slopes and spring/turntable deck to show foot IK & carrier tracking.
    SlopeDemo,
    /// Additional crowd actors patrolling rings for UAF multi-thread stress testing.
    CrowdRunner { lane: u32 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GymAction {
    #[default]
    Locomotion,
    Airborne,
    Vaulting,
    Mantling,
}

impl GymAction {
    pub fn label(self) -> &'static str {
        match self {
            Self::Locomotion => "Locomotion",
            Self::Airborne => "Airborne",
            Self::Vaulting => "Vault (Motion Warp)",
            Self::Mantling => "Mantle (Motion Warp)",
        }
    }
}

/// Per-actor physics-side state component owned by `lab-physics`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GymActor {
    pub role: GymRole,
    pub bones: Vec<Id>,
    pub spawn_pos: Vec3,
    pub walk_speed: f32,
    pub sprint_speed: f32,
    pub facing_yaw: f32,
    pub yaw_rate: f32,
    /// Latest planar input direction in world XZ (`length <= 1`).
    pub input_world_xz: Vec2,
    pub sprint: bool,
    pub jump_queued: bool,
    pub vault_queued: bool,
    pub action: GymAction,
    pub action_progress: f32,
    pub action_duration: f32,
    pub action_clip_start_rot: Quat,
    pub warp: MotionWarpState,
    pub apex_target: Option<Vec3>,
    pub land_target: Option<Vec3>,
    pub obstacle_height: f32,
    pub cooldown: f32,
    pub demo_timer: f32,
    pub demo_phase: u32,
}

impl GymActor {
    pub fn new(role: GymRole, bones: Vec<Id>, spawn_pos: Vec3, facing_yaw: f32) -> Self {
        Self {
            role,
            bones,
            spawn_pos,
            walk_speed: 3.4,
            sprint_speed: 5.6,
            facing_yaw,
            yaw_rate: 0.0,
            input_world_xz: Vec2::ZERO,
            sprint: false,
            jump_queued: false,
            vault_queued: false,
            action: GymAction::Locomotion,
            action_progress: 0.0,
            action_duration: 0.8,
            action_clip_start_rot: Quat::from_rotation_y(facing_yaw),
            warp: MotionWarpState::default(),
            apex_target: None,
            land_target: None,
            obstacle_height: 0.0,
            cooldown: 0.0,
            demo_timer: 0.0,
            demo_phase: 0,
        }
    }
}

/// Lightweight per-actor animation & debug telemetry published from `lab-physics` to UAF & Overlay.
#[derive(Clone, Debug)]
pub struct GymActorTelemetry {
    pub actor: Id,
    pub role: GymRole,
    pub action: GymAction,
    pub action_progress: f32,
    pub facing_yaw: f32,
    pub yaw_rate: f32,
    pub position: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    pub gravity_scale: f32,
    pub apex_target: Option<Vec3>,
    pub land_target: Option<Vec3>,
    pub obstacle_height: f32,
    pub active_warp_name: Option<String>,
    pub probe_rays: Vec<ProbeRay>,
}

/// Shared read-mostly snapshot linking `lab-physics` controller state to off-main-thread
/// UAF workers, the 3D debug overlay, and Inspector telemetry.
#[derive(Default)]
pub struct GymSharedState {
    pub debug_overlay: bool,
    pub focus_actor: Option<Id>,
    pub actors: BTreeMap<Id, GymActorTelemetry>,
}

pub type SharedGymState = Arc<RwLock<GymSharedState>>;

/// Global process-local registry of active `motion-gym` shared state so `VisibilityOverlay`
/// and `Inspector` can read live telemetry without coupling through `World` JSON writes.
pub fn shared_state() -> SharedGymState {
    static STATE: std::sync::OnceLock<SharedGymState> = std::sync::OnceLock::new();
    STATE
        .get_or_init(|| {
            Arc::new(RwLock::new(GymSharedState {
                debug_overlay: true,
                focus_actor: None,
                actors: BTreeMap::new(),
            }))
        })
        .clone()
}

pub const GYM_DRIVER: MovementDriver = MovementDriver {
    component: GYM_ACTOR,
    camera_follows: |world, id| {
        world
            .typed_component::<GymActor>(id, GYM_ACTOR)
            .ok()
            .flatten()
            .is_some_and(|a| a.role == GymRole::Player)
    },
    active: |world, id| {
        Ok(world
            .typed_component::<GymActor>(id, GYM_ACTOR)?
            .is_some_and(|a| a.input_world_xz.length_squared() > 1e-4))
    },
    apply: apply_gym_input,
};

fn apply_gym_input(
    world: &mut World,
    id: Id,
    input: MovementInput,
    context: MoveContext,
) -> Result<()> {
    let mut actor = world
        .typed_component::<GymActor>(id, GYM_ACTOR)?
        .context("missing GymActor")?
        .into_owned();
    let (planar, cam_fwd) = context.space.resolve_in_parent(world, id, input.planar)?;
    actor.input_world_xz = planar;
    actor.sprint = input.sprint;
    if input.jump {
        actor.jump_queued = true;
    }
    if (input.actions & ACTION_VAULT_BIT) != 0 {
        actor.vault_queued = true;
    }
    if context.facing == FacingMode::Strafe
        && let Some(fwd) = cam_fwd
        && fwd.length_squared() > 1e-6
    {
        // Silver Wolf mesh faces +Z local -> yaw = atan2(fwd.x, fwd.y).
        actor.facing_yaw = fwd.x.atan2(fwd.y);
    }
    world.set_typed_component(id, GYM_ACTOR, actor);
    Ok(())
}

/// Fixed 60 Hz simulation producer running inside `lab-physics` before `CharacterMover`.
pub struct GymController {
    pub shared: SharedGymState,
}

impl SimulationSystem for GymController {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(GYM_ACTOR),
            after: &[CHARACTER_COLLISION],
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Motion Gym controller",
            reads: &[
                Component(GYM_ACTOR),
                Component(CHARACTER_BODY),
                Component(RESOLVED),
                SimResource(CHARACTER_COLLISION),
                LocalTransformsById,
            ],
            writes: &[Component(GYM_ACTOR), Component(PROPOSED)],
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let ids = bindings.component_owners(GYM_ACTOR)?.to_vec();
        Ok(TransformTargets {
            reads: ids,
            writes: Vec::new(),
        })
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        if dt <= 0.0 {
            return Ok(());
        }
        let ids = cx.component_owners(GYM_ACTOR)?;
        if ids.is_empty() {
            return Ok(());
        }
        let query = cx
            .resource::<CollisionWorld>(CHARACTER_COLLISION)?
            .context("missing character collision world for motion-gym")?;

        let mut telemetries = Vec::with_capacity(ids.len());
        let mut focus_player = None;

        for &id in ids {
            let mut actor = cx
                .component::<GymActor>(id, GYM_ACTOR)?
                .context("missing GymActor")?
                .into_owned();
            let body = cx
                .component::<CharacterBody>(id, CHARACTER_BODY)?
                .context("missing CharacterBody")?;
            let resolved = cx.component::<ResolvedMotion>(id, RESOLVED)?;
            let current_local = cx.local(id)?.unwrap_or(Mat4::IDENTITY);
            let current_pos = current_local.w_axis.truncate();
            if actor.role == GymRole::Player {
                focus_player = Some(id);
            }
            let (proposal, telemetry) = step_one_gym_actor(
                id,
                &mut actor,
                &body,
                resolved.as_deref(),
                current_pos,
                query,
                dt,
            )?;
            telemetries.push(telemetry);
            cx.set_typed_component(id, GYM_ACTOR, actor)?;
            cx.set_typed_component(id, PROPOSED, proposal)?;
        }

        if let Ok(mut shared) = self.shared.write() {
            shared.focus_actor = focus_player;
            shared.actors.clear();
            for t in telemetries {
                shared.actors.insert(t.actor, t);
            }
        }
        Ok(())
    }
}

/// Dedicated Chaos-style `PhysicsSimCallback` (`ISimCallbackObject`) executing `motion-gym`'s
/// Motion Warping Vault/Mantle state machine directly on `lab-physics`'s [`PhysicsScene`] SoA
/// and [`PartitionedSpatialSnapshot`] with **ZERO `World` on the physics thread**.
pub struct GymPhysicsCallback {
    actors: Vec<(Id, GymActor)>,
    shared: SharedGymState,
}

impl GymPhysicsCallback {
    pub fn from_world(world: &World, shared: SharedGymState) -> Result<Self> {
        let mut actors = Vec::new();
        for &id in world.entities.component_owners(GYM_ACTOR) {
            if let Some(a) = world.typed_component::<GymActor>(id, GYM_ACTOR)? {
                actors.push((id, a.into_owned()));
            }
        }
        Ok(Self { actors, shared })
    }
}

impl PhysicsSimCallback for GymPhysicsCallback {
    fn name(&self) -> &'static str {
        "Motion Gym Native Callback"
    }

    fn on_input(
        &mut self,
        _scene: &mut PhysicsScene,
        actor_id: Id,
        input: MovementInput,
        context: MoveContext,
    ) -> bool {
        let Some((_, actor)) = self.actors.iter_mut().find(|(id, _)| *id == actor_id) else {
            return false;
        };
        let clamped = Vec2::new(input.planar.side, input.planar.forward).clamp_length_max(1.0);
        let (planar, cam_fwd) = match context.space {
            InputSpace::ParentLocal => (clamped, None),
            InputSpace::CameraRelative { yaw } => {
                let cam_fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
                let cam_right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
                let w = cam_right * clamped.x + cam_fwd * clamped.y;
                (Vec2::new(w.x, w.z), Some(Vec2::new(cam_fwd.x, cam_fwd.z)))
            }
        };
        actor.input_world_xz = planar;
        actor.sprint = input.sprint;
        if input.jump {
            actor.jump_queued = true;
        }
        if (input.actions & ACTION_VAULT_BIT) != 0 {
            actor.vault_queued = true;
        }
        if context.facing == FacingMode::Strafe
            && let Some(fwd) = cam_fwd
            && fwd.length_squared() > 1e-6
        {
            actor.facing_yaw = fwd.x.atan2(fwd.y);
        }
        true
    }

    fn pre_step(
        &mut self,
        scene: &mut PhysicsScene,
        spatial: &PartitionedSpatialSnapshot,
        dt: f32,
    ) {
        if dt <= 0.0 || self.actors.is_empty() {
            return;
        }
        let mut telemetries = Vec::with_capacity(self.actors.len());
        let mut focus_player = None;
        for (id, actor) in &mut self.actors {
            let Some(slot) = scene.characters.slot_of(*id) else {
                continue;
            };
            if actor.role == GymRole::Player {
                focus_player = Some(*id);
            }
            let current_pos = scene.characters.positions[slot];
            let body = &scene.characters.bodies[slot];
            let resolved = scene.characters.resolved[slot].as_ref();
            if let Ok((proposal, telemetry)) =
                step_one_gym_actor(*id, actor, body, resolved, current_pos, spatial, dt)
            {
                scene.characters.proposed[slot] = Some(proposal);
                telemetries.push(telemetry);
            }
        }
        if let Ok(mut shared) = self.shared.write() {
            shared.focus_actor = focus_player;
            shared.actors.clear();
            for t in telemetries {
                shared.actors.insert(t.actor, t);
            }
        }
    }

    fn on_rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        for (_, actor) in &mut self.actors {
            actor.warp.rebase(shift);
            if let Some(p) = &mut actor.apex_target {
                *p += delta;
            }
            if let Some(p) = &mut actor.land_target {
                *p += delta;
            }
        }
    }

    fn sync_back_to_world(&self, world: &mut World) {
        for (id, actor) in &self.actors {
            if world.entities.contains_key(id) {
                world.set_typed_component(*id, GYM_ACTOR, actor.clone());
            }
        }
    }
}

fn step_one_gym_actor(
    id: Id,
    actor: &mut GymActor,
    body: &CharacterBody,
    resolved: Option<&ResolvedMotion>,
    current_pos: Vec3,
    query: &(impl PhysicsBackend + ?Sized),
    dt: f32,
) -> Result<(ProposedMotion, GymActorTelemetry)> {
    let grounded = resolved.map_or(body.support.is_some(), |r| r.support.is_some());
    let cur_vel = resolved.map_or(body.particle.velocity(), |r| r.velocity);
    let grav_scale = resolved.map_or(1.0, |r| {
        (r.gravity.length() / body.gravity.max(1e-4)).clamp(0.0, 5.0)
    });
    actor.cooldown = (actor.cooldown - dt).max(0.0);

    // Generate autonomous showcase behavior for demo NPCs.
    drive_demo_role(actor, current_pos, grounded, dt);

    let mut probe_rays = Vec::new();
    let mut active_warp_name = None;

    // Update active Motion Warping Vault / Mantle trajectory if currently traversing.
    let mut proposal = if matches!(actor.action, GymAction::Vaulting | GymAction::Mantling) {
        let prev_a = actor.action_progress;
        let dur = actor.action_duration.max(0.35);
        let next_a = (prev_a + dt / dur).min(1.0);
        actor.action_progress = next_a;

        let authored = |a: f32| -> (Vec3, Quat) {
            match actor.action {
                GymAction::Vaulting => {
                    let z = 1.8 * a;
                    let y = 0.85 * (std::f32::consts::PI * a).sin();
                    (Vec3::new(0.0, y, z), Quat::IDENTITY)
                }
                _ => {
                    let z = 0.75 * a;
                    let y = 1.4 * a;
                    (Vec3::new(0.0, y, z), Quat::IDENTITY)
                }
            }
        };
        let cur_rot = Quat::from_rotation_y(actor.facing_yaw);
        let step = MotionWarpSolver::step(
            &mut actor.warp,
            current_pos,
            cur_rot,
            actor.action_clip_start_rot,
            prev_a,
            next_a,
            dt,
            authored,
            |_| None,
        );
        let (_, ry, _) = step.root_rotation.to_euler(glam::EulerRot::YXZ);
        actor.yaw_rate = wrap_angle(ry - actor.facing_yaw) / dt;
        actor.facing_yaw = ry;
        active_warp_name = step.active_target.clone();

        let target_root = Mat4::from_rotation_translation(
            Quat::from_rotation_y(actor.facing_yaw),
            step.root_position,
        );
        let mut prop =
            ProposedMotion::next(resolved, RootMotionRequest::new(target_root)?, None, None)?;
        prop.mode_velocity = step.root_velocity;
        if next_a >= 1.0 - 1e-4 {
            prop.mode_change = Some(modes::ModeChange::Release);
            actor.action = GymAction::Locomotion;
            actor.action_progress = 0.0;
            actor.cooldown = 0.25;
            actor.warp.clear();
        }
        actor.jump_queued = false;
        actor.vault_queued = false;
        prop
    } else {
        // Normal Locomotion / Airborne: check if Vault/Mantle should trigger!
        let fwd = Vec3::new(actor.facing_yaw.sin(), 0.0, actor.facing_yaw.cos());
        let try_vault = actor.cooldown <= 0.0
            && (actor.vault_queued
                || (actor.jump_queued && actor.input_world_xz.length_squared() > 0.15));

        let mut started_traversal = None;
        if try_vault {
            let probe_dir = if actor.input_world_xz.length_squared() > 0.04 {
                Vec3::new(actor.input_world_xz.x, 0.0, actor.input_world_xz.y).normalize()
            } else {
                fwd
            };
            if let Some(plan) = scan_obstacle(
                query,
                id,
                body.capsule,
                current_pos,
                probe_dir,
                TraversalProbeConfig::default(),
            ) {
                probe_rays = plan.probe_rays.clone();
                started_traversal = Some(plan);
            }
        } else if actor.role == GymRole::Player {
            // Always run a lightweight preview probe for the Player so 3D debug gizmos
            // show valid vault/mantle targets before pressing Space/V!
            if let Some(plan) = scan_obstacle(
                query,
                id,
                body.capsule,
                current_pos,
                fwd,
                TraversalProbeConfig::default(),
            ) {
                probe_rays = plan.probe_rays;
                actor.apex_target = Some(plan.apex_target);
                actor.land_target = Some(plan.land_target);
                actor.obstacle_height = plan.obstacle_height;
            } else {
                actor.apex_target = None;
                actor.land_target = None;
                actor.obstacle_height = 0.0;
            }
        }

        if let Some(plan) = started_traversal {
            // Convert `-Z` facing_rotation from scanner to Silver Wolf's `+Z` forward convention.
            let into = Vec3::new(-plan.wall_normal.x, 0.0, -plan.wall_normal.z).normalize_or(fwd);
            let target_yaw = into.x.atan2(into.z);
            let target_rot = Quat::from_rotation_y(target_yaw);

            actor.warp.clear();
            match plan.kind {
                TraversalKind::Vault => {
                    actor.action = GymAction::Vaulting;
                    actor.action_duration = (0.62 + plan.obstacle_depth * 0.28).clamp(0.64, 0.95);
                    actor.warp.set_target(WarpTarget::world(
                        "vault_apex",
                        plan.apex_target,
                        target_rot,
                    ));
                    actor.warp.set_target(WarpTarget::world(
                        "vault_land",
                        plan.land_target,
                        target_rot,
                    ));
                    actor.warp.windows = vec![
                        WarpWindow {
                            target_name: "vault_apex".into(),
                            start_alpha: 0.0,
                            end_alpha: 0.48,
                            mode: WarpMode::SkewWarp,
                            warp_translation: true,
                            warp_vertical: true,
                            warp_rotation: true,
                            arch_height_m: 0.14,
                        },
                        WarpWindow {
                            target_name: "vault_land".into(),
                            start_alpha: 0.48,
                            end_alpha: 1.0,
                            mode: WarpMode::SkewWarp,
                            warp_translation: true,
                            warp_vertical: true,
                            warp_rotation: true,
                            arch_height_m: 0.08,
                        },
                    ];
                    active_warp_name = Some("vault_apex".into());
                }
                TraversalKind::Mantle => {
                    actor.action = GymAction::Mantling;
                    actor.action_duration = (0.70 + plan.obstacle_height * 0.22).clamp(0.75, 1.18);
                    actor.warp.set_target(WarpTarget::world(
                        "mantle_edge",
                        plan.apex_target,
                        target_rot,
                    ));
                    actor.warp.set_target(WarpTarget::world(
                        "mantle_stand",
                        plan.land_target,
                        target_rot,
                    ));
                    actor.warp.windows = vec![
                        WarpWindow {
                            target_name: "mantle_edge".into(),
                            start_alpha: 0.0,
                            end_alpha: 0.54,
                            mode: WarpMode::DirectBlend,
                            warp_translation: true,
                            warp_vertical: true,
                            warp_rotation: true,
                            arch_height_m: 0.06,
                        },
                        WarpWindow {
                            target_name: "mantle_stand".into(),
                            start_alpha: 0.54,
                            end_alpha: 1.0,
                            mode: WarpMode::DirectBlend,
                            warp_translation: true,
                            warp_vertical: true,
                            warp_rotation: true,
                            arch_height_m: 0.10,
                        },
                    ];
                    active_warp_name = Some("mantle_edge".into());
                }
            }
            actor.action_progress = 0.0;
            actor.action_clip_start_rot = Quat::from_rotation_y(actor.facing_yaw);
            actor.apex_target = Some(plan.apex_target);
            actor.land_target = Some(plan.land_target);
            actor.obstacle_height = plan.obstacle_height;
            actor.jump_queued = false;
            actor.vault_queued = false;

            let target_root = Mat4::from_rotation_translation(
                Quat::from_rotation_y(actor.facing_yaw),
                current_pos,
            );
            let mut prop =
                ProposedMotion::next(resolved, RootMotionRequest::new(target_root)?, None, None)?;
            prop.mode_change = Some(modes::ModeChange::Enter {
                key: modes::VAULT_MANTLE,
                attachment: None,
                axis: Vec3::Y,
            });
            prop.mode_velocity = Vec3::ZERO;
            prop
        } else {
            // Standard planar locomotion & jumping!
            actor.action = if grounded {
                GymAction::Locomotion
            } else {
                GymAction::Airborne
            };
            let max_speed = if actor.sprint {
                actor.sprint_speed
            } else {
                actor.walk_speed
            };
            let desired_xz = actor.input_world_xz * max_speed;
            if desired_xz.length_squared() > 1e-4 {
                let desired_yaw = desired_xz.x.atan2(desired_xz.y);
                let diff = wrap_angle(desired_yaw - actor.facing_yaw);
                let turn_rate = 10.0 * dt;
                let step_yaw = diff.clamp(-turn_rate, turn_rate);
                actor.facing_yaw = wrap_angle(actor.facing_yaw + step_yaw);
                actor.yaw_rate = step_yaw / dt;
            } else {
                actor.yaw_rate = 0.0;
            }
            let next_pos = current_pos + Vec3::new(desired_xz.x * dt, 0.0, desired_xz.y * dt);
            let target_root =
                Mat4::from_rotation_translation(Quat::from_rotation_y(actor.facing_yaw), next_pos);
            let mut prop =
                ProposedMotion::next(resolved, RootMotionRequest::new(target_root)?, None, None)?;
            prop.track_landing = true;
            if actor.jump_queued {
                let horiz = if desired_xz.length_squared() > 0.05 {
                    Vec3::new(desired_xz.x, 0.0, desired_xz.y)
                } else {
                    Vec3::new(cur_vel.x, 0.0, cur_vel.z)
                };
                prop.launch = Some(Launch {
                    horizontal_velocity: horiz,
                    vertical_scale: 1.0,
                });
            }
            actor.jump_queued = false;
            actor.vault_queued = false;
            prop
        }
    };

    // Always request landing ETA when airborne for smooth low-G landing prep.
    if !grounded {
        proposal.track_landing = true;
    }

    let telemetry = GymActorTelemetry {
        actor: id,
        role: actor.role,
        action: actor.action,
        action_progress: actor.action_progress,
        facing_yaw: actor.facing_yaw,
        yaw_rate: actor.yaw_rate,
        position: current_pos,
        velocity: cur_vel,
        grounded,
        gravity_scale: grav_scale,
        apex_target: actor.apex_target,
        land_target: actor.land_target,
        obstacle_height: actor.obstacle_height,
        active_warp_name,
        probe_rays,
    };
    Ok((proposal, telemetry))
}

/// Autonomous showcase AI driving demo NPCs cleanly through Vaults, Mantles, Low-G jumps, and Slopes.
fn drive_demo_role(actor: &mut GymActor, pos: Vec3, grounded: bool, dt: f32) {
    actor.demo_timer += dt;
    match actor.role {
        GymRole::Player => {}
        GymRole::VaultDemo => {
            // Shuttle back and forth across the 3 East Vault barriers (x = 7.0, 10.5, 14.0 along z = 0).
            let target_x = if actor.demo_phase.is_multiple_of(2) {
                16.5
            } else {
                4.8
            };
            let dx = target_x - pos.x;
            let dz = 0.0 - pos.z;
            if dx.abs() < 0.7 {
                actor.demo_phase = actor.demo_phase.wrapping_add(1);
            }
            let dir = Vec2::new(dx, dz).normalize_or_zero();
            actor.input_world_xz = dir * 0.85;
            actor.sprint = false;
            if grounded && actor.cooldown <= 0.0 && actor.action == GymAction::Locomotion {
                actor.vault_queued = true;
            }
        }
        GymRole::MantleDemo => {
            // Approach the NE Mantle tower (z = -9.5 -> -12.5 along x = 8.0), climb up, then hop down.
            let target = match actor.demo_phase % 3 {
                0 => Vec2::new(8.0, -13.0),
                1 => Vec2::new(11.5, -10.0),
                _ => Vec2::new(8.0, -6.5),
            };
            let delta = target - Vec2::new(pos.x, pos.z);
            if delta.length() < 0.85 {
                actor.demo_phase = actor.demo_phase.wrapping_add(1);
            }
            actor.input_world_xz = delta.normalize_or_zero() * 0.8;
            if grounded
                && actor.action == GymAction::Locomotion
                && actor.demo_phase.is_multiple_of(3)
            {
                actor.vault_queued = true;
            }
        }
        GymRole::LowGDemo => {
            // Patrol inside the West 0.25g Low-Gravity Zone (x = -9.5, z in [-3.5, +3.5]) and jump periodically!
            let target_z = if actor.demo_phase.is_multiple_of(2) {
                3.2
            } else {
                -3.2
            };
            let delta = Vec2::new(-9.5 - pos.x, target_z - pos.z);
            if delta.length() < 0.8 {
                actor.demo_phase = actor.demo_phase.wrapping_add(1);
            }
            actor.input_world_xz = delta.normalize_or_zero() * 0.75;
            if grounded && actor.demo_timer >= 0.65 {
                actor.jump_queued = true;
                actor.demo_timer = 0.0;
            }
        }
        GymRole::SlopeDemo => {
            // Walk up and down the South 30-degree slope (x = 0.5, z in [5.5, 12.0]).
            let target_z = if actor.demo_phase.is_multiple_of(2) {
                11.8
            } else {
                5.2
            };
            let delta = Vec2::new(0.5 - pos.x, target_z - pos.z);
            if delta.length() < 0.8 {
                actor.demo_phase = actor.demo_phase.wrapping_add(1);
            }
            actor.input_world_xz = delta.normalize_or_zero() * 0.8;
        }
        GymRole::CrowdRunner { lane } => {
            // Circular / rectangular perimeter jog for UAF multi-threaded scalability testing.
            let angle = actor.demo_timer * (0.45 + (lane % 5) as f32 * 0.08) + lane as f32 * 0.71;
            let radius = 15.5 + (lane % 4) as f32 * 1.4;
            let goal = Vec2::new(angle.cos() * radius, angle.sin() * radius);
            let delta = goal - Vec2::new(pos.x, pos.z);
            actor.input_world_xz = delta.normalize_or_zero() * 0.9;
            actor.sprint = (lane % 3) == 0;
            if grounded && ((actor.demo_timer * 10.0) as u32 + lane * 7).is_multiple_of(190) {
                actor.jump_queued = true;
            }
        }
    }
}

fn wrap_angle(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}
