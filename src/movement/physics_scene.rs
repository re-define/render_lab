//! Dedicated Chaos-inspired physics solver world (`PhysicsScene`) owned exclusively by the
//! `lab-physics` thread.
//!
//! Unlike the legacy ECS-coupled `Schedule::tick(&mut World)`, `PhysicsScene` stores ZERO meshes,
//! textures, materials, lights, or render metadata — only Structure-of-Arrays (SoA) physics
//! particles (`PhysicsStorage` + `CharacterSoA`), a two-tier cell-partitioned spatial acceleration
//! (`PartitionedSpatialSnapshot`), and pluggable fixed-step [`PhysicsSimCallback`] hooks
//! (analogous to Unreal Chaos `FPBDRigidsSolver` + `ISimCallbackObject`).
//!
//! World Partition cells stream in and out incrementally via [`PhysicsSceneDelta`] over wait-free
//! command buffers without stopping or respawning `lab-physics`.

use super::{
    FacingMode, InputSpace, MoveContext, MovementInput, RootMotionRequest,
    character::{
        CHARACTER_BODY, CharacterBody, MotionEvents, PROPOSED, ProposedMotion, RESOLVED,
        ResolvedMotion,
        control::{CONTROL as PLANAR_CONTROL, PLANAR_INTENT, PlanarControl, PlanarIntent},
        modes::{ModeChange, ModeState, VAULT_MANTLE},
    },
    linear::{
        LINEAR_BODY, LinearBody,
        control::{CONTROL as LINEAR_CONTROL, LinearControl},
    },
};
use crate::{
    physics::{
        ANGULAR_BODY, ActorKinematicSnapshot, AngularBody, Bounds, BoxCollider, CAPSULE, COLLIDER,
        Capsule, CellCoord, CharacterProxy, ColliderCandidate, CrowdSnapshot, DynamicRigidDesc,
        GRAVITY_VOLUME, GravitySample, GravityVolume, GravityVolumeDesc, HEIGHTFIELD, HeightField,
        Particle, PartitionedSpatialSnapshot, PhysicsCellPayload, PhysicsSnapshot, PhysicsStorage,
        PhysicsThreadMetrics, RigidBodySnapshot, RigidControlDesc, SPRING, SeparationBody, Spring,
        SpringDesc, StaticBoxDesc, SupportFace, TURNTABLE, TerrainTileDesc, TurntableDesc,
        cell_of_point,
        kinematic::{SlideQuery, slide_capsule, slide_with_contacts},
        rigid::{
            RigidShape, RigidSolverBody, SLEEP_LINEAR_SPEED, box_contact_manifold,
            solve_rigid_pairs_warm,
        },
        separate_capsules,
        solver::SLEEP_CONFIRM_FRAMES,
    },
    scene::{Id, IdMap, MOTION_POLICY, MotionPolicy, PhysicsParticipation, World},
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec2, Vec3};
use rayon::{ThreadPool, prelude::*};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Instant,
};

/// Self-contained descriptor for spawning or updating one character actor in [`PhysicsScene`].
#[derive(Clone)]
pub struct CharacterSpawnDesc {
    pub id: Id,
    pub cell: CellCoord,
    pub position: Vec3,
    pub orientation: Quat,
    pub scale: Vec3,
    pub parent_world: Mat4,
    pub body: CharacterBody,
    pub proposed: Option<ProposedMotion>,
    pub resolved: Option<ResolvedMotion>,
    pub planar_control: Option<PlanarControl>,
    pub planar_intent: Option<PlanarIntent>,
    pub contact_ready: bool,
    pub active: bool,
}

/// Asynchronous marshalling delta sent from Game/Main Thread into `lab-physics`'s [`PhysicsScene`].
#[derive(Clone)]
pub enum PhysicsSceneDelta {
    /// Stream in a World Partition cell (static colliders, terrain, gravity volumes, platforms, rigids, characters).
    StreamInCell {
        payload: PhysicsCellPayload,
        characters: Vec<CharacterSpawnDesc>,
    },
    /// Evict a hibernated World Partition cell while keeping any actors/bodies that migrated elsewhere.
    StreamOutCell { cell: CellCoord, keep_ids: Vec<Id> },
    /// Incrementally insert or update individual physics entities (dynamic spawn / console edit).
    UpsertEntities {
        payload: PhysicsCellPayload,
        characters: Vec<CharacterSpawnDesc>,
    },
    /// Incrementally remove individual physics entities (hibernated or destroyed placements).
    RemoveEntities(Vec<Id>),
    /// Update World Partition contact-readiness gating for streamed actors and bodies.
    SetContactBlocked {
        blocked: BTreeSet<Id>,
        global_waiting: bool,
    },
    /// Apply a world-space linear (+ optional eccentric angular) impulse to a dynamic rigid body.
    ApplyImpulse {
        body: Id,
        impulse: Vec3,
        world_point: Option<Vec3>,
    },
    /// Adjust global gravity scale at runtime without restarting `lab-physics`.
    SetGlobalGravityScale(f32),
    /// In-place floating-origin rebase without stopping or respawning `lab-physics`.
    RebaseOrigin { new_origin: CellCoord, shift: Vec3 },
}

/// Dense Chaos-style Structure-of-Arrays container for all simulated character movers.
#[derive(Default)]
pub struct CharacterSoA {
    pub ids: Vec<Id>,
    pub cells: Vec<CellCoord>,
    pub positions: Vec<Vec3>,
    pub prev_positions: Vec<Vec3>,
    pub orientations: Vec<Quat>,
    pub prev_orientations: Vec<Quat>,
    pub scales: Vec<Vec3>,
    pub parent_worlds: Vec<Mat4>,
    pub bodies: Vec<CharacterBody>,
    pub proposed: Vec<Option<ProposedMotion>>,
    pub resolved: Vec<Option<ResolvedMotion>>,
    pub planar_controls: Vec<Option<PlanarControl>>,
    pub planar_intents: Vec<Option<PlanarIntent>>,
    pub gravity_samples: Vec<GravitySample>,
    pub contact_ready: Vec<bool>,
    pub active: Vec<bool>,
    pub(crate) id_to_slot: IdMap<usize>,
}

impl CharacterSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    pub fn slot_of(&self, id: Id) -> Option<usize> {
        self.id_to_slot.get(&id).copied()
    }

    #[inline]
    pub fn local_mat(&self, slot: usize) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scales[slot],
            self.orientations[slot],
            self.positions[slot],
        )
    }

    #[inline]
    pub fn prev_local_mat(&self, slot: usize) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scales[slot],
            self.prev_orientations[slot],
            self.prev_positions[slot],
        )
    }

    pub fn upsert(&mut self, desc: CharacterSpawnDesc) {
        let base_g = Vec3::NEG_Y * desc.body.gravity;
        let q = desc.orientation.normalize();
        if let Some(&slot) = self.id_to_slot.get(&desc.id) {
            self.cells[slot] = desc.cell;
            self.prev_positions[slot] = desc.position;
            self.positions[slot] = desc.position;
            self.prev_orientations[slot] = q;
            self.orientations[slot] = q;
            self.scales[slot] = desc.scale;
            self.parent_worlds[slot] = desc.parent_world;
            self.bodies[slot] = desc.body;
            self.proposed[slot] = desc.proposed;
            self.resolved[slot] = desc.resolved;
            self.planar_controls[slot] = desc.planar_control;
            self.planar_intents[slot] = desc.planar_intent;
            self.gravity_samples[slot] = GravitySample::baseline(base_g);
            self.contact_ready[slot] = desc.contact_ready;
            self.active[slot] = desc.active;
            return;
        }
        let slot = self.ids.len();
        self.ids.push(desc.id);
        self.cells.push(desc.cell);
        self.positions.push(desc.position);
        self.prev_positions.push(desc.position);
        self.orientations.push(q);
        self.prev_orientations.push(q);
        self.scales.push(desc.scale);
        self.parent_worlds.push(desc.parent_world);
        self.bodies.push(desc.body);
        self.proposed.push(desc.proposed);
        self.resolved.push(desc.resolved);
        self.planar_controls.push(desc.planar_control);
        self.planar_intents.push(desc.planar_intent);
        self.gravity_samples.push(GravitySample::baseline(base_g));
        self.contact_ready.push(desc.contact_ready);
        self.active.push(desc.active);
        self.id_to_slot.insert(desc.id, slot);
    }

    pub fn remove(&mut self, id: Id) -> bool {
        let Some(slot) = self.id_to_slot.remove(&id) else {
            return false;
        };
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.cells.swap_remove(slot);
        self.positions.swap_remove(slot);
        self.prev_positions.swap_remove(slot);
        self.orientations.swap_remove(slot);
        self.prev_orientations.swap_remove(slot);
        self.scales.swap_remove(slot);
        self.parent_worlds.swap_remove(slot);
        self.bodies.swap_remove(slot);
        self.proposed.swap_remove(slot);
        self.resolved.swap_remove(slot);
        self.planar_controls.swap_remove(slot);
        self.planar_intents.swap_remove(slot);
        self.gravity_samples.swap_remove(slot);
        self.contact_ready.swap_remove(slot);
        self.active.swap_remove(slot);
        if slot < last {
            let moved_id = self.ids[slot];
            self.id_to_slot.insert(moved_id, slot);
        }
        true
    }

    pub fn remove_cell(&mut self, cell: CellCoord, keep: &[Id]) -> usize {
        let mut removed = 0;
        let mut i = 0;
        while i < self.ids.len() {
            if self.cells[i] == cell && !keep.contains(&self.ids[i]) {
                let id = self.ids[i];
                if self.remove(id) {
                    removed += 1;
                }
            } else {
                i += 1;
            }
        }
        removed
    }

    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        for i in 0..self.ids.len() {
            self.positions[i] += delta;
            self.prev_positions[i] += delta;
            self.bodies[i].particle.position += delta;
            if let Some(res) = &mut self.resolved[i] {
                res.root_local.w_axis += delta.extend(0.0);
                if let Some(landed) = &mut res.events.landed_at {
                    *landed += delta;
                }
            }
            if let Some(prop) = &mut self.proposed[i] {
                prop.root.0.w_axis += delta.extend(0.0);
            }
        }
    }
}

/// Pluggable fixed-step physics callback executed directly inside `lab-physics`'s [`PhysicsScene`]
/// (analogous to Unreal Chaos `ISimCallbackObject`).
///
/// Allows gameplay controllers (such as `motion-gym`'s obstacle-scanning Vault/Mantle Motion
/// Warping controller) to run at fixed physics frequency directly against `PhysicsScene` SoA and
/// `PartitionedSpatialSnapshot` without requiring an ECS `World` on the physics thread.
pub trait PhysicsSimCallback: Send {
    fn name(&self) -> &'static str;

    fn pre_step(
        &mut self,
        _scene: &mut PhysicsScene,
        _spatial: &PartitionedSpatialSnapshot,
        _dt: f32,
    ) {
    }

    fn post_step(
        &mut self,
        _scene: &mut PhysicsScene,
        _spatial: &PartitionedSpatialSnapshot,
        _dt: f32,
    ) {
    }

    /// Optional custom input handler; return `true` if the callback consumed `input` for `actor`.
    fn on_input(
        &mut self,
        _scene: &mut PhysicsScene,
        _actor: Id,
        _input: MovementInput,
        _context: MoveContext,
    ) -> bool {
        false
    }

    fn on_rebase(&mut self, _shift: Vec3) {}

    fn on_stream_in(&mut self, _cell: CellCoord, _ids: &[Id]) {}

    fn on_stream_out(&mut self, _cell: CellCoord, _ids: &[Id]) {}

    /// Write callback-owned gameplay state back into GT `World` before saving or Lockstep handoff.
    fn sync_back_to_world(&self, _world: &mut World) {}
}

/// Dedicated Chaos-inspired physics solver world owned exclusively by `lab-physics`.
pub struct PhysicsScene {
    pub storage: PhysicsStorage,
    pub characters: CharacterSoA,
    pub crowd: Option<Arc<CrowdSnapshot>>,
    callbacks: Vec<Box<dyn PhysicsSimCallback>>,
    pub global_gravity_scale: f32,
    pub sim_time: f64,
    pub tick: u64,
    pub epoch: u64,
}

impl PhysicsScene {
    /// Construct an empty physics solver world anchored at `origin`.
    pub fn new(origin: CellCoord, epoch: u64) -> Self {
        Self {
            storage: PhysicsStorage::new(origin),
            characters: CharacterSoA::default(),
            crowd: None,
            callbacks: Vec::new(),
            global_gravity_scale: 1.0,
            sim_time: 0.0,
            tick: 0,
            epoch,
        }
    }

    /// Attach a [`PhysicsSimCallback`] (`ISimCallbackObject`) to run every fixed physics substep.
    pub fn add_callback(&mut self, cb: Box<dyn PhysicsSimCallback>) {
        self.callbacks.push(cb);
    }

    /// Extract ONLY physics entities from an authored Game Thread [`World`] into dedicated SoA +
    /// cell-partitioned spatial acceleration structures (zero meshes, materials, or lights copied).
    pub fn from_world(
        world: &World,
        epoch: u64,
        callbacks: Vec<Box<dyn PhysicsSimCallback>>,
    ) -> Result<Self> {
        let mut scene = Self::new(world.region_origin, epoch);
        scene.sim_time = world.time_seconds();
        scene.callbacks = callbacks;

        // Collect all unique entity IDs that carry any physics or mover component.
        let mut phys_ids: BTreeSet<Id> = BTreeSet::new();
        for key in [
            COLLIDER,
            HEIGHTFIELD,
            GRAVITY_VOLUME,
            TURNTABLE,
            SPRING,
            LINEAR_BODY,
            CHARACTER_BODY,
        ] {
            for &id in world.entities.component_owners(key) {
                phys_ids.insert(id);
            }
        }
        let ids: Vec<Id> = phys_ids.into_iter().collect();
        let (payload, characters) = extract_physics_entities(world, None, &ids)?;
        scene.storage.upsert_payload(payload);
        for c in characters {
            scene.characters.upsert(c);
        }
        scene.storage.flush_dirty_cells(None);
        scene.storage.metrics.characters = scene.characters.len() as u32;
        scene.storage.metrics.native_solver = true;
        let char_caps = scene.active_character_capsules();
        scene.storage.rebuild_dynamic_bucket(&char_caps);
        Ok(scene)
    }

    /// Extract a self-contained [`PhysicsSceneDelta::StreamInCell`] payload for a set of newly
    /// activated World Partition entities on the Game Thread.
    pub fn extract_stream_in_delta(
        world: &World,
        cell: CellCoord,
        ids: &[Id],
    ) -> Result<PhysicsSceneDelta> {
        let (payload, characters) = extract_physics_entities(world, Some(cell), ids)?;
        Ok(PhysicsSceneDelta::StreamInCell {
            payload,
            characters,
        })
    }

    /// Apply a marshalled [`PhysicsSceneDelta`] incrementally on `lab-physics`.
    pub fn apply_delta(&mut self, delta: PhysicsSceneDelta) {
        match delta {
            PhysicsSceneDelta::StreamInCell {
                payload,
                characters,
            } => {
                let cell = payload.cell;
                let mut ids = Vec::new();
                ids.extend(payload.static_boxes.iter().map(|b| b.id));
                ids.extend(payload.terrains.iter().map(|t| t.id));
                ids.extend(payload.gravity_volumes.iter().map(|v| v.id));
                ids.extend(payload.turntables.iter().map(|t| t.id));
                ids.extend(payload.springs.iter().map(|s| s.id));
                ids.extend(payload.dynamic_bodies.iter().map(|b| b.id));
                ids.extend(characters.iter().map(|c| c.id));
                self.storage.stream_in_cell(payload);
                for c in characters {
                    self.characters.upsert(c);
                }
                self.storage.metrics.characters = self.characters.len() as u32;
                for cb in &mut self.callbacks {
                    cb.on_stream_in(cell, &ids);
                }
            }
            PhysicsSceneDelta::StreamOutCell { cell, keep_ids } => {
                let mut evicted = Vec::new();
                for i in 0..self.characters.len() {
                    if self.characters.cells[i] == cell
                        && !keep_ids.contains(&self.characters.ids[i])
                    {
                        evicted.push(self.characters.ids[i]);
                    }
                }
                self.storage.stream_out_cell(cell, &keep_ids);
                self.characters.remove_cell(cell, &keep_ids);
                self.storage.metrics.characters = self.characters.len() as u32;
                for cb in &mut self.callbacks {
                    cb.on_stream_out(cell, &evicted);
                }
            }
            PhysicsSceneDelta::UpsertEntities {
                payload,
                characters,
            } => {
                self.storage.upsert_payload(payload);
                for c in characters {
                    self.characters.upsert(c);
                }
                self.storage.metrics.characters = self.characters.len() as u32;
            }
            PhysicsSceneDelta::RemoveEntities(ids) => {
                self.storage.remove_entities(&ids);
                for &id in &ids {
                    self.characters.remove(id);
                }
                self.storage.metrics.characters = self.characters.len() as u32;
            }
            PhysicsSceneDelta::SetContactBlocked {
                blocked,
                global_waiting,
            } => {
                for i in 0..self.characters.len() {
                    let id = self.characters.ids[i];
                    self.characters.contact_ready[i] = !global_waiting && !blocked.contains(&id);
                }
                for i in 0..self.storage.rigids.len() {
                    let id = self.storage.rigids.ids[i];
                    self.storage.rigids.contact_ready[i] =
                        !global_waiting && !blocked.contains(&id);
                }
            }
            PhysicsSceneDelta::ApplyImpulse {
                body,
                impulse,
                world_point,
            } => {
                self.storage
                    .rigids
                    .apply_impulse(body, impulse, world_point);
            }
            PhysicsSceneDelta::SetGlobalGravityScale(scale) => {
                if scale.is_finite() && (0.05..=5.0).contains(&scale) {
                    self.global_gravity_scale = scale;
                    // Wake sleeping rigid bodies when global gravity changes so low-G floats react.
                    for i in 0..self.storage.rigids.len() {
                        self.storage.rigids.sleeping[i] = false;
                        self.storage.rigids.sleep_frames[i] = 0;
                    }
                }
            }
            PhysicsSceneDelta::RebaseOrigin { new_origin, shift } => {
                self.storage.rebase(new_origin, shift);
                self.characters.rebase(shift);
                if let Some(crowd) = &self.crowd {
                    self.crowd = Some(Arc::new(crowd.rebased(shift)));
                }
                for cb in &mut self.callbacks {
                    cb.on_rebase(shift);
                }
            }
        }
    }

    /// Route real-time player/AI movement input directly into callbacks or character/rigid SoA.
    pub fn apply_input(&mut self, actor: Id, input: MovementInput, context: MoveContext) {
        let mut callbacks = std::mem::take(&mut self.callbacks);
        let mut handled = false;
        for cb in &mut callbacks {
            if cb.on_input(self, actor, input, context) {
                handled = true;
                break;
            }
        }
        self.callbacks = callbacks;
        if handled {
            return;
        }

        // Built-in PlanarControl character input directly on CharacterSoA.
        if let Some(slot) = self.characters.slot_of(actor)
            && let Some(ctrl) = &mut self.characters.planar_controls[slot]
        {
            let (world_dir, cam_fwd) = resolve_planar_input(input, context);
            let vel = Vec2::new(world_dir.x, world_dir.z) * ctrl.speed;
            ctrl.velocity = vel;
            ctrl.facing = match context.facing {
                FacingMode::OrientToMovement if vel.length_squared() > 1e-6 => {
                    Some(Quat::from_rotation_y(vel.x.atan2(vel.y)))
                }
                FacingMode::Strafe => cam_fwd.map(|f| Quat::from_rotation_y(f.x.atan2(f.y))),
                _ => None,
            };
            if input.jump {
                let body = &mut self.characters.bodies[slot];
                body.jump_buffer = body.jump_buffer.max(0.14);
            }
            return;
        }

        // Built-in LinearControl rigid body input directly on DynamicRigidSoA.
        if let Some(&slot) = self.storage.rigids.id_to_slot.get(&actor)
            && let Some(ctrl) = &mut self.storage.rigids.controls[slot]
        {
            let (world_dir, _) = resolve_planar_input(input, context);
            let target = world_dir * ctrl.speed;
            self.storage.rigids.target_velocities[slot] = target;
            ctrl.engaged = target.length_squared() > 1e-6;
            if ctrl.engaged {
                self.storage.rigids.sleeping[slot] = false;
                self.storage.rigids.sleep_frames[slot] = 0;
            }
        }
    }

    fn active_character_capsules(&self) -> Vec<(Id, Vec3, Capsule)> {
        let mut out = Vec::with_capacity(self.characters.len());
        for i in 0..self.characters.len() {
            if self.characters.active[i] {
                out.push((
                    self.characters.ids[i],
                    self.characters.positions[i],
                    self.characters.bodies[i].capsule,
                ));
            }
        }
        out
    }

    /// Execute one fixed-step Chaos-style physics tick directly on SoA + Partitioned Spatial BVHs
    /// and publish an immutable [`PhysicsSnapshot`].
    pub fn step(
        &mut self,
        dt: f32,
        tasks: &ThreadPool,
        metrics_template: PhysicsThreadMetrics,
    ) -> Arc<PhysicsSnapshot> {
        let dt = dt.clamp(1e-4, 0.05);
        self.tick = self.tick.saturating_add(1);
        self.sim_time += dt as f64;

        // 1. Flush dirty static cells (incremental per-cell BVH build ONLY for streamed/edited cells).
        self.storage.flush_dirty_cells(Some(tasks));

        // 2. Refresh compact dynamic tier before callbacks so obstacle probes see moving platforms.
        let char_caps = self.active_character_capsules();
        self.storage.rebuild_dynamic_bucket(&char_caps);
        let pre_spatial = self.storage.snapshot_spatial();

        // 3. Execute PhysicsSimCallback::pre_step (e.g. GymController Vault/Mantle & Motion Warping).
        let mut callbacks = std::mem::take(&mut self.callbacks);
        for cb in &mut callbacks {
            cb.pre_step(self, &pre_spatial, dt);
        }
        self.callbacks = callbacks;

        // 4. Synthesize ProposedMotion for built-in PlanarControl / PlanarIntent characters.
        self.drive_planar_characters(dt);

        // 5. Advance kinematic platforms (Turntables & Spring ODE prediction) and update dynamic tier.
        self.storage.turntables.step(dt);
        self.storage.springs.predict(dt);
        if !self.storage.turntables.is_empty() || !self.storage.springs.is_empty() {
            self.storage.rebuild_dynamic_bucket(&char_caps);
        }
        let spatial = self.storage.snapshot_spatial();

        // 6. Parallel CharacterMover solve directly on CharacterSoA + PartitionedSpatialSnapshot.
        self.step_characters(&spatial, dt, tasks);

        // 7. Parallel DynamicRigidSoA integration + Sleeping + Warm-Started 4-iter Pair Solver.
        self.step_dynamic_rigids(&spatial, dt, tasks);

        // 8. Refresh dynamic tier post-step & run post_step callbacks.
        let post_caps = self.active_character_capsules();
        self.storage.rebuild_dynamic_bucket(&post_caps);
        let post_spatial = self.storage.snapshot_spatial();
        let mut callbacks = std::mem::take(&mut self.callbacks);
        for cb in &mut callbacks {
            cb.post_step(self, &post_spatial, dt);
        }
        self.callbacks = callbacks;

        // 9. Refresh streaming/SoA telemetry & build zero-World PhysicsSnapshot.
        self.storage.refresh_counts();
        self.storage.metrics.characters = self.characters.len() as u32;
        self.storage.metrics.native_solver = true;
        let mut metrics = metrics_template;
        metrics.streaming = self.storage.metrics;
        self.capture_snapshot(&post_spatial, dt, metrics)
    }

    fn drive_planar_characters(&mut self, dt: f32) {
        for i in 0..self.characters.len() {
            if !self.characters.active[i] {
                continue;
            }
            let prev_step = self.characters.resolved[i].as_ref().map_or(0, |r| r.step);
            if self.characters.proposed[i]
                .as_ref()
                .is_some_and(|p| p.step > prev_step)
            {
                continue;
            }
            let (vel2, facing) = if let Some(ctrl) = self.characters.planar_controls[i] {
                (ctrl.velocity, ctrl.facing)
            } else if let Some(intent) = self.characters.planar_intents[i] {
                (intent.velocity, Some(intent.facing))
            } else {
                continue;
            };
            let pos = self.characters.positions[i];
            let rot = facing.unwrap_or(self.characters.orientations[i]);
            let next_pos = pos + Vec3::new(vel2.x, 0.0, vel2.y) * dt;
            let root = RootMotionRequest(Mat4::from_scale_rotation_translation(
                self.characters.scales[i],
                rot,
                next_pos,
            ));
            let Ok(mut prop) =
                ProposedMotion::next(self.characters.resolved[i].as_ref(), root, None, None)
            else {
                continue;
            };
            if self.characters.bodies[i].jump_buffer > 0.0 {
                prop.launch = Some(super::character::Launch {
                    horizontal_velocity: Vec3::new(vel2.x, 0.0, vel2.y),
                    vertical_scale: 1.0,
                });
            }
            self.characters.proposed[i] = Some(prop);
        }
    }

    fn step_characters(
        &mut self,
        spatial: &PartitionedSpatialSnapshot,
        dt: f32,
        tasks: &ThreadPool,
    ) {
        let count = self.characters.len();
        if count == 0 {
            return;
        }
        let cfg = crate::config::simulation::movement();
        let walkable_normal_y = cfg.walkable_normal_y;
        let global_grav_scale = self.global_gravity_scale;
        let springs = &self.storage.springs;
        let rigids = &self.storage.rigids;

        struct CharOutcome {
            slot: usize,
            new_pos: Vec3,
            new_rot: Quat,
            body: CharacterBody,
            resolved: ResolvedMotion,
            gravity_sample: GravitySample,
            spring_impulses: Vec<(Id, f32)>,
            rigid_impulses: Vec<(Id, Vec3, Vec3)>,
        }

        let solve_one = |slot: usize| -> Option<CharOutcome> {
            if !self.characters.active[slot] {
                return None;
            }
            let id = self.characters.ids[slot];
            let cur_pos = self.characters.positions[slot];
            let cur_rot = self.characters.orientations[slot];
            let scale = self.characters.scales[slot];
            let mut body = self.characters.bodies[slot].clone();
            if !self.characters.contact_ready[slot] {
                let g = GravitySample::baseline(Vec3::NEG_Y * body.gravity * global_grav_scale);
                let resolved = ResolvedMotion {
                    step: self.characters.resolved[slot]
                        .as_ref()
                        .map_or(0, |r| r.step),
                    root_local: Mat4::from_scale_rotation_translation(scale, cur_rot, cur_pos),
                    velocity: Vec3::ZERO,
                    gravity: g.acceleration,
                    support: body.support,
                    support_velocity: Vec3::ZERO,
                    blocking_normal: None,
                    surfaces: Arc::from([]),
                    events: MotionEvents::default(),
                };
                return Some(CharOutcome {
                    slot,
                    new_pos: cur_pos,
                    new_rot: cur_rot,
                    body,
                    resolved,
                    gravity_sample: g,
                    spring_impulses: Vec::new(),
                    rigid_impulses: Vec::new(),
                });
            }

            let proposed = self.characters.proposed[slot];
            let next_step = proposed.map_or_else(
                || {
                    self.characters.resolved[slot]
                        .as_ref()
                        .map_or(1, |r| r.step + 1)
                },
                |p| p.step,
            );

            // Sample spatial GravityVolume directly from PartitionedSpatialSnapshot (zero World access!).
            let base_gravity = Vec3::NEG_Y * (body.gravity * global_grav_scale);
            let grav = spatial.sample_gravity_capsule(cur_pos, body.capsule, base_gravity);

            // Process mode transitions (e.g., VAULT_MANTLE enter/release).
            if let Some(change) = proposed.and_then(|p| p.mode_change) {
                match change {
                    ModeChange::Enter {
                        key,
                        attachment,
                        axis,
                    } => {
                        body.mode = Some(ModeState::new(key, attachment, axis));
                        body.support = None;
                        body.flight_time = 0.0;
                    }
                    ModeChange::Release => {
                        body.mode = None;
                    }
                }
            }

            let in_vault = body.mode.is_some_and(|m| m.key == VAULT_MANTLE);

            // Determine desired root position & facing.
            let (target_pos, target_rot) = if let Some(prop) = proposed {
                let (_, r, t) = prop.root.0.to_scale_rotation_translation();
                (t, r.normalize())
            } else {
                (cur_pos, cur_rot)
            };

            let mut spring_impulses = Vec::new();
            let mut rigid_impulses = Vec::new();
            let was_grounded = body.support.is_some();

            // Coyote time & jump buffer bookkeeping.
            if was_grounded {
                body.coyote_time = body.settings.coyote_window;
            } else {
                body.coyote_time = (body.coyote_time - dt).max(0.0);
            }
            if proposed.and_then(|p| p.launch).is_some() {
                body.jump_buffer = body.jump_buffer.max(0.12);
            } else {
                body.jump_buffer = (body.jump_buffer - dt).max(0.0);
            }

            let mut events = MotionEvents {
                was_grounded,
                ..Default::default()
            };

            if in_vault {
                // Motion-warped VAULT_MANTLE bypasses wall slide and tracks warped root directly.
                let vel = if let Some(prop) = proposed {
                    if prop.mode_velocity.length_squared() > 1e-6 {
                        prop.mode_velocity
                    } else {
                        (target_pos - cur_pos) / dt
                    }
                } else {
                    (target_pos - cur_pos) / dt
                };
                body.particle.position = target_pos;
                body.particle.momentum = vel * body.particle.mass;
                body.support = None;
                body.flight_time = 0.0;
                body.coyote_time = 0.0;
                body.jump_buffer = 0.0;
                let surfaces = collect_nearby_faces(
                    spatial,
                    springs,
                    target_pos,
                    body.capsule,
                    id,
                    walkable_normal_y,
                    dt,
                );
                update_sensors(&mut body, spatial, target_pos, id);
                let resolved = ResolvedMotion {
                    step: next_step,
                    root_local: Mat4::from_scale_rotation_translation(
                        scale, target_rot, target_pos,
                    ),
                    velocity: vel,
                    gravity: grav.acceleration,
                    support: None,
                    support_velocity: Vec3::ZERO,
                    blocking_normal: None,
                    surfaces: Arc::from(surfaces),
                    events,
                };
                return Some(CharOutcome {
                    slot,
                    new_pos: target_pos,
                    new_rot: target_rot,
                    body,
                    resolved,
                    gravity_sample: grav,
                    spring_impulses,
                    rigid_impulses,
                });
            }

            // Standard grounded/airborne CharacterMover solve using PartitionedSpatialSnapshot.
            let desired_delta = target_pos - cur_pos;
            let desired_horiz_vel = Vec3::new(desired_delta.x, 0.0, desired_delta.z) / dt;
            let cur_vel = body.particle.velocity();

            let mut carrier_vel = Vec3::ZERO;
            if let Some(sup_id) = body.support {
                if let Some((vy, _)) = springs.velocity_and_inv_mass(sup_id) {
                    carrier_vel.y = vy;
                }
                if let Some(&t_slot) = self.storage.turntables.id_to_slot.get(&sup_id) {
                    let rate = self.storage.turntables.rates[t_slot];
                    let pivot = self.storage.turntables.worlds[t_slot].w_axis.truncate();
                    let r = cur_pos - pivot;
                    carrier_vel += Vec3::new(0.0, rate, 0.0).cross(r);
                }
            }
            events.carrier_velocity = carrier_vel;

            // Check launch (grounded OR coyote time).
            let can_launch = was_grounded || body.coyote_time > 0.0;
            let mut launched = false;
            if let Some(launch) = proposed.and_then(|p| p.launch)
                && can_launch
            {
                let v_scale = launch.vertical_scale * grav.jump_impulse_scale;
                let jump_vy = (body.jump_impulse * v_scale) / body.particle.mass.max(1e-4);
                let hv = launch.horizontal_velocity + Vec3::new(carrier_vel.x, 0.0, carrier_vel.z);
                body.particle.momentum = Vec3::new(hv.x, jump_vy, hv.z) * body.particle.mass;
                body.support = None;
                body.coyote_time = 0.0;
                body.jump_buffer = 0.0;
                body.flight_time = 0.0;
                launched = true;
                events.launched = true;
            } else if body.jump_buffer > 0.0 && was_grounded {
                let jump_vy =
                    (body.jump_impulse * grav.jump_impulse_scale) / body.particle.mass.max(1e-4);
                let hv = desired_horiz_vel + Vec3::new(carrier_vel.x, 0.0, carrier_vel.z);
                body.particle.momentum = Vec3::new(hv.x, jump_vy, hv.z) * body.particle.mass;
                body.support = None;
                body.coyote_time = 0.0;
                body.jump_buffer = 0.0;
                body.flight_time = 0.0;
                launched = true;
                events.launched = true;
            } else if was_grounded {
                let target_v = desired_horiz_vel + Vec3::new(carrier_vel.x, 0.0, carrier_vel.z);
                body.particle.momentum =
                    Vec3::new(target_v.x, cur_vel.y.min(0.0), target_v.z) * body.particle.mass;
            } else {
                // Airborne horizontal air control + air drag.
                let air_ctrl = grav
                    .air_control_override
                    .unwrap_or(body.settings.air_control)
                    .clamp(0.0, 1.0);
                let mut v = cur_vel;
                if air_ctrl > 0.0 && desired_horiz_vel.length_squared() > 1e-6 {
                    let blend = (air_ctrl * 8.0 * dt).min(1.0);
                    v.x += (desired_horiz_vel.x - v.x) * blend;
                    v.z += (desired_horiz_vel.z - v.z) * blend;
                }
                if grav.air_drag > 0.0 {
                    let damp = (-grav.air_drag * dt).exp();
                    v *= damp;
                }
                body.particle.momentum = v * body.particle.mass;
            }

            // Advance ballistic position under effective spatial gravity.
            body.particle.position = cur_pos;
            if !was_grounded || launched {
                body.particle.advance(grav.acceleration, dt);
            } else {
                body.particle.position +=
                    body.particle.velocity() * dt + Vec3::new(0.0, carrier_vel.y * dt, 0.0);
            }

            let end_pos = body.particle.position;
            let margin = Vec3::new(
                body.capsule.radius.max(0.6),
                0.75 + body.settings.max_step,
                body.capsule.radius.max(0.6),
            );
            let query_area = Bounds {
                lo: cur_pos.min(end_pos) - margin,
                hi: cur_pos.max(end_pos) + margin + Vec3::Y * body.capsule.height,
            };
            let candidates = spatial.near_candidates(
                query_area,
                body.capsule.mask,
                Some(id),
                false,
                walkable_normal_y,
            );

            // Slide against walls and push dynamic rigid bodies on contact!
            let slide = slide_with_contacts(
                SlideQuery {
                    shape: body.capsule,
                    start: cur_pos,
                    end: end_pos,
                    dt,
                    friction: body.settings.wall_friction,
                    walkable_normal_y,
                },
                &candidates,
                |c| {
                    // Auto-step low stairs below max_step when grounded.
                    if was_grounded && !launched {
                        let top_y = c.face.center.y;
                        if top_y > cur_pos.y && top_y - cur_pos.y <= body.settings.max_step + 0.02 {
                            return false;
                        }
                    }
                    true
                },
                &mut body.particle,
                |hit_id, particle, witness, n, carrier_v| {
                    if let Some(&r_slot) = rigids.id_to_slot.get(&hit_id) {
                        let r_inv_mass = rigids.inv_masses[r_slot];
                        let r_vel = rigids.linear_velocities[r_slot];
                        let imp =
                            particle.contact(n, r_vel, r_inv_mass, body.settings.wall_friction);
                        if imp.length_squared() > 1e-8 {
                            rigid_impulses.push((hit_id, -imp, witness));
                        }
                    } else {
                        particle.contact(n, carrier_v, 0.0, body.settings.wall_friction);
                    }
                },
            );
            let mut resolved_pos = slide.end;
            let floors = build_support_faces(&candidates, springs, walkable_normal_y, dt);

            // Resolve walkable ground/step/landing support.
            let mut new_support: Option<Id> = None;
            let mut support_vel = Vec3::ZERO;
            let mut landed_at = None;
            if !launched {
                let max_step_up = if was_grounded {
                    body.settings.max_step + 0.05
                } else {
                    0.06
                };
                let max_snap_down = if was_grounded {
                    body.settings.max_step + 0.05
                } else {
                    0.04
                };
                if let Some((surf, at)) =
                    SupportFace::highest_below(resolved_pos, &floors, resolved_pos.y + max_step_up)
                {
                    let dy = at.y - resolved_pos.y;
                    let falling_onto = body.particle.velocity().y <= 0.25 && dy >= -max_snap_down;
                    if falling_onto {
                        resolved_pos.y = at.y;
                        new_support = Some(surf.id);
                        support_vel = surf.velocity_at(at);
                        let inv_mass = springs
                            .velocity_and_inv_mass(surf.id)
                            .map_or(0.0, |(_, im)| im);
                        let imp = body.particle.contact(
                            surf.normal,
                            support_vel,
                            inv_mass,
                            body.settings.landing_friction,
                        );
                        if inv_mass > 0.0 && imp.y > 0.0 {
                            spring_impulses.push((surf.id, -imp.y));
                        }
                        if !was_grounded {
                            landed_at = Some(resolved_pos);
                            body.landing_impulse = imp.length();
                        }
                    }
                }
            }

            if new_support.is_some() {
                body.support = new_support;
                body.flight_time = 0.0;
            } else {
                body.support = None;
                body.flight_time += dt;
            }
            events.landed_at = landed_at;

            // Compute ballistic landing_eta while airborne when requested.
            if body.support.is_none() && proposed.is_some_and(|p| p.track_landing) {
                let g_down = grav.downward_magnitude();
                let vy = body.particle.velocity().y;
                if g_down > 1e-4 {
                    let wider = Bounds {
                        lo: resolved_pos - Vec3::new(1.5, 24.0, 1.5),
                        hi: resolved_pos + Vec3::new(1.5, 1.0, 1.5),
                    };
                    let wide_cands = spatial.near_candidates(
                        wider,
                        body.capsule.mask,
                        Some(id),
                        true,
                        walkable_normal_y,
                    );
                    let wide_faces =
                        build_support_faces(&wide_cands, springs, walkable_normal_y, dt);
                    if let Some((_, at)) =
                        SupportFace::highest_below(resolved_pos, &wide_faces, resolved_pos.y + 0.1)
                    {
                        let h = (resolved_pos.y - at.y).max(0.0);
                        let disc = vy * vy + 2.0 * g_down * h;
                        if disc >= 0.0 {
                            let eta = (vy + disc.sqrt()) / g_down;
                            if eta.is_finite() && eta >= 0.0 {
                                events.landing_eta = Some(eta);
                            }
                        }
                    }
                }
            }

            body.particle.position = resolved_pos;
            update_sensors(&mut body, spatial, resolved_pos, id);

            let achieved_vel = (resolved_pos - cur_pos) / dt;
            let resolved = ResolvedMotion {
                step: next_step,
                root_local: Mat4::from_scale_rotation_translation(scale, target_rot, resolved_pos),
                velocity: achieved_vel,
                gravity: grav.acceleration,
                support: body.support,
                support_velocity: support_vel,
                blocking_normal: slide.blocking,
                surfaces: Arc::from(floors),
                events,
            };

            Some(CharOutcome {
                slot,
                new_pos: resolved_pos,
                new_rot: target_rot,
                body,
                resolved,
                gravity_sample: grav,
                spring_impulses,
                rigid_impulses,
            })
        };

        let outcomes: Vec<CharOutcome> = if count >= 8 {
            tasks.install(|| (0..count).into_par_iter().filter_map(solve_one).collect())
        } else {
            (0..count).filter_map(solve_one).collect()
        };

        // Deterministic commit of character outcomes, spring impulses, and dynamic rigid pushes.
        for o in outcomes {
            self.characters.prev_positions[o.slot] = self.characters.positions[o.slot];
            self.characters.prev_orientations[o.slot] = self.characters.orientations[o.slot];
            self.characters.positions[o.slot] = o.new_pos;
            self.characters.orientations[o.slot] = o.new_rot;
            self.characters.cells[o.slot] = cell_of_point(self.storage.origin, o.new_pos);
            self.characters.bodies[o.slot] = o.body;
            self.characters.resolved[o.slot] = Some(o.resolved);
            self.characters.gravity_samples[o.slot] = o.gravity_sample;
            for (sp_id, imp_y) in o.spring_impulses {
                self.storage.springs.apply_impulse(sp_id, imp_y, dt);
            }
            for (rb_id, imp, pt) in o.rigid_impulses {
                self.storage.rigids.apply_impulse(rb_id, imp, Some(pt));
            }
        }

        // Apply post-impulse spring snap delta to characters standing on springs.
        for i in 0..self.characters.len() {
            if let Some(sup) = self.characters.bodies[i].support {
                let dy = self.storage.springs.snap_delta(sup);
                if dy.abs() > 1e-6 {
                    self.characters.positions[i].y += dy;
                    self.characters.bodies[i].particle.position.y += dy;
                    if let Some(res) = &mut self.characters.resolved[i] {
                        res.root_local.w_axis.y += dy;
                    }
                }
            }
        }

        // Mass-weighted crowd capsule separation + CrowdSnapshot publication.
        if self.characters.len() >= 2 {
            let sep: Vec<SeparationBody> = (0..self.characters.len())
                .map(|i| SeparationBody {
                    position: self.characters.positions[i],
                    radius: self.characters.bodies[i].capsule.radius,
                    height: self.characters.bodies[i].capsule.height,
                    mass: self.characters.bodies[i].particle.mass,
                    enabled: self.characters.active[i]
                        && self.characters.contact_ready[i]
                        && self.characters.bodies[i].crowd_separation
                        && self.characters.bodies[i]
                            .mode
                            .is_none_or(|m| m.key != VAULT_MANTLE),
                })
                .collect();
            let pushed = separate_capsules(&sep);
            for (i, delta) in pushed.into_iter().enumerate() {
                if sep[i].enabled && delta.length_squared() > 1e-10 {
                    let next_pos = self.characters.positions[i] + delta;
                    self.characters.positions[i] = next_pos;
                    self.characters.bodies[i].particle.position = next_pos;
                    if let Some(res) = &mut self.characters.resolved[i] {
                        res.root_local.w_axis = next_pos.extend(1.0);
                    }
                }
            }
        }

        let proxies: Vec<CharacterProxy> = (0..self.characters.len())
            .filter(|&i| self.characters.active[i])
            .map(|i| CharacterProxy {
                id: self.characters.ids[i],
                world_pos: self.characters.positions[i],
                world_vel: self.characters.bodies[i].particle.velocity(),
                radius: self.characters.bodies[i].capsule.radius,
                height: self.characters.bodies[i].capsule.height,
                crowd_separation: self.characters.bodies[i].crowd_separation,
            })
            .collect();
        self.crowd = Some(Arc::new(CrowdSnapshot::new(proxies)));
    }

    fn step_dynamic_rigids(
        &mut self,
        spatial: &PartitionedSpatialSnapshot,
        dt: f32,
        tasks: &ThreadPool,
    ) {
        let count = self.storage.rigids.len();
        if count == 0 {
            return;
        }
        let cfg = crate::config::simulation::movement();
        let walkable_normal_y = cfg.walkable_normal_y;
        let global_grav_scale = self.global_gravity_scale;
        let springs = &self.storage.springs;

        struct RigidStepOut {
            slot: usize,
            slept_skipped: bool,
            position: Vec3,
            orientation: Quat,
            velocity: Vec3,
            angular: Option<AngularBody>,
            support: Option<Id>,
            gravity_scale: f32,
            spring_impulse: Option<(Id, f32)>,
        }

        let integrate_one = |slot: usize| -> Option<RigidStepOut> {
            if !self.storage.rigids.active[slot] || !self.storage.rigids.contact_ready[slot] {
                return None;
            }
            let pos0 = self.storage.rigids.positions[slot];
            let rot0 = self.storage.rigids.orientations[slot];
            let scale = self.storage.rigids.scales[slot];
            let ctrl = self.storage.rigids.controls[slot];
            let base_accel = self.storage.rigids.accelerations[slot] * global_grav_scale;
            let grav = spatial.sample_gravity_point(pos0, base_accel);

            // Genuine Chaos sleeping skip: asleep body with unchanged gravity & no input skips integration!
            if self.storage.rigids.sleeping[slot]
                && ctrl.is_none_or(|c| !c.engaged)
                && (grav.gravity_scale - self.storage.rigids.gravity_scales[slot]).abs() < 1e-3
            {
                return Some(RigidStepOut {
                    slot,
                    slept_skipped: true,
                    position: pos0,
                    orientation: rot0,
                    velocity: Vec3::ZERO,
                    angular: self.storage.rigids.angular[slot],
                    support: self.storage.rigids.supports[slot],
                    gravity_scale: grav.gravity_scale,
                    spring_impulse: None,
                });
            }

            let id = self.storage.rigids.ids[slot];
            let mass = self.storage.rigids.masses[slot];
            let restitution = self.storage.rigids.restitutions[slot];
            let mut vel = self.storage.rigids.linear_velocities[slot];
            let mut support = self.storage.rigids.supports[slot];

            // Bounded horizontal traction when LinearControl is engaged.
            if let Some(c) = ctrl
                && c.engaged
            {
                let auth = if support.is_some() || base_accel == Vec3::ZERO {
                    1.0
                } else {
                    grav.air_control_override
                        .unwrap_or(c.air_control)
                        .clamp(0.0, 1.0)
                };
                let target = self.storage.rigids.target_velocities[slot];
                let diff = Vec3::new(target.x - vel.x, 0.0, target.z - vel.z);
                let max_dv = c.max_acceleration * auth * dt;
                vel += diff.clamp_length_max(max_dv);
            }

            // Air drag from spatial gravity volume.
            if grav.air_drag > 0.0 {
                vel *= (-grav.air_drag * dt).exp();
            }

            let mut particle = Particle {
                position: pos0,
                momentum: vel * mass,
                mass,
            };
            particle.advance(grav.acceleration, dt);

            let mut angular = self.storage.rigids.angular[slot];
            let mut rot = rot0;
            if let Some(ang) = &mut angular
                && let Ok(next_q) = ang.advance(rot, dt)
            {
                rot = next_q;
            }

            let mut spring_impulse = None;
            support = None;

            // Static/platform world collision (capsule or OBB against PartitionedSpatialSnapshot).
            if let Some(box_col) = self.storage.rigids.colliders[slot] {
                let local = Mat4::from_scale_rotation_translation(scale, rot, particle.position);
                let body_obb = box_col.box_transform(local);
                let area = Bounds::for_box(body_obb);
                let pad = Vec3::splat(0.08);
                let cands = spatial.near_candidates(
                    Bounds {
                        lo: area.lo - pad,
                        hi: area.hi + pad,
                    },
                    box_col.layers,
                    Some(id),
                    true,
                    walkable_normal_y,
                );

                // Resolve multi-point OBB-vs-static-box contacts (exact tumbling + stable stacking on floors!).
                let inv_mass = 1.0 / mass;
                for cand in &cands {
                    if cand.triangle.is_some() || !cand.surface.physical() {
                        continue;
                    }
                    let cur_obb = box_col.box_transform(Mat4::from_scale_rotation_translation(
                        scale,
                        rot,
                        particle.position,
                    ));
                    let Some(manifold) = box_contact_manifold(cur_obb, cand.transform) else {
                        continue;
                    };
                    let n = -manifold.normal;
                    let max_depth = manifold
                        .slice()
                        .iter()
                        .map(|p| p.depth)
                        .fold(0.0f32, f32::max);
                    if max_depth > 1e-5 {
                        particle.position += n * max_depth;
                    }
                    if n.y >= walkable_normal_y {
                        support = Some(cand.id);
                    }
                    let friction = if n.y >= walkable_normal_y {
                        cfg.linear_support_friction
                    } else {
                        cfg.linear_wall_friction
                    };
                    let sp_inv_mass = springs
                        .velocity_and_inv_mass(cand.id)
                        .map_or(0.0, |(_, im)| im);
                    let sp_vel_y = springs
                        .velocity_and_inv_mass(cand.id)
                        .map_or(0.0, |(vy, _)| vy);
                    let count = manifold.count;
                    let weight = (2.0 / (count as f32)).min(1.0);
                    let mut acc_jn = [0.0f32; 4];
                    let mut acc_jt = [Vec3::ZERO; 4];
                    for iter in 0..4usize {
                        let rev = (iter & 1) == 1;
                        let e_pass = if iter == 0 { restitution } else { 0.0 };
                        for pt_step in 0..count {
                            let idx = if rev { count - 1 - pt_step } else { pt_step };
                            let cp = manifold.points[idx];
                            let r = cp.point - particle.position;
                            let omega = angular.map_or(Vec3::ZERO, |a| a.angular_velocity(rot));
                            let vel_pt = particle.velocity() + omega.cross(r) - Vec3::Y * sp_vel_y;
                            let vn = vel_pt.dot(n);
                            let ang_term = angular.map_or(0.0, |a| {
                                let inv_i = rot * ((rot.conjugate() * r.cross(n)) / a.inertia);
                                inv_i.cross(r).dot(n)
                            });
                            let eff = inv_mass + sp_inv_mass * n.y * n.y + ang_term;
                            if eff <= 1e-10 {
                                continue;
                            }
                            let e = if -vn > 0.35 { e_pass } else { 0.0 };
                            let raw_delta = -(1.0 + e) * vn * weight / eff;
                            let prev = acc_jn[idx];
                            let next = (prev + raw_delta).max(0.0);
                            let jn = next - prev;
                            acc_jn[idx] = next;
                            if jn.abs() > 0.0 {
                                let j_vec = n * jn;
                                particle.momentum += j_vec;
                                if let Some(a) = &mut angular {
                                    a.momentum += r.cross(j_vec);
                                }
                                if sp_inv_mass > 0.0 && j_vec.y > 0.0 {
                                    let prev_y = spring_impulse.map_or(0.0, |(_, y)| y);
                                    spring_impulse = Some((cand.id, prev_y - j_vec.y));
                                }
                            }
                            if next > 0.0 {
                                let omega2 =
                                    angular.map_or(Vec3::ZERO, |a| a.angular_velocity(rot));
                                let vel2 =
                                    particle.velocity() + omega2.cross(r) - Vec3::Y * sp_vel_y;
                                let vt = vel2 - n * vel2.dot(n);
                                if let Some(t) = vt.try_normalize() {
                                    let t_ang = angular.map_or(0.0, |a| {
                                        let inv_i =
                                            rot * ((rot.conjugate() * r.cross(t)) / a.inertia);
                                        inv_i.cross(r).dot(t)
                                    });
                                    let t_eff = inv_mass + t_ang;
                                    if t_eff > 1e-10 {
                                        let delta_jt = -t * (vt.dot(t) * weight / t_eff);
                                        let max_jt = next * friction;
                                        let prev_jt = acc_jt[idx];
                                        let next_jt = (prev_jt + delta_jt).clamp_length_max(max_jt);
                                        let applied_jt = next_jt - prev_jt;
                                        acc_jt[idx] = next_jt;
                                        if applied_jt.length_squared() > 0.0 {
                                            particle.momentum += applied_jt;
                                            if let Some(a) = &mut angular {
                                                a.momentum += r.cross(applied_jt);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Heightfield terrain triangle contacts for dynamic boxes.
                let half = (area.hi - area.lo) * 0.5;
                let sole_off = Vec3::new(0.0, -half.y, 0.0);
                let tri_cands: Vec<ColliderCandidate> =
                    cands.into_iter().filter(|c| c.triangle.is_some()).collect();
                if !tri_cands.is_empty() {
                    let faces = build_support_faces(&tri_cands, springs, walkable_normal_y, dt);
                    let sole = particle.position + sole_off;
                    if let Some((surf, at)) =
                        SupportFace::highest_below(sole, &faces, sole.y + 0.08)
                        && sole.y <= at.y + 1e-4
                    {
                        particle.position.y = at.y - sole_off.y;
                        particle.contact_with_restitution(
                            surf.normal,
                            surf.velocity_at(at),
                            0.0,
                            cfg.linear_support_friction,
                            restitution,
                        );
                        support = Some(surf.id);
                    }
                }
            } else if let Some(cap) = self.storage.rigids.capsules[slot] {
                let sole_off = Vec3::new(0.0, -0.5 * cap.height, 0.0);
                let start = pos0 + sole_off;
                let end = particle.position + sole_off;
                let margin = Vec3::new(cap.radius.max(0.4), 0.35, cap.radius.max(0.4));
                let area = Bounds {
                    lo: start.min(end) - margin,
                    hi: start.max(end) + margin + Vec3::Y * cap.height,
                };
                let cands =
                    spatial.near_candidates(area, cap.mask, Some(id), true, walkable_normal_y);
                let slide = slide_capsule(
                    SlideQuery {
                        shape: cap,
                        start,
                        end,
                        dt,
                        friction: cfg.linear_wall_friction,
                        walkable_normal_y,
                    },
                    &cands,
                    |_| true,
                    &mut particle,
                );
                let mut sole_end = slide.end;
                let faces = build_support_faces(&cands, springs, walkable_normal_y, dt);
                if let Some((surf, at)) =
                    SupportFace::highest_below(sole_end, &faces, start.y + 0.08)
                    && sole_end.y <= at.y + 0.04
                {
                    sole_end.y = at.y;
                    let sp_inv = springs
                        .velocity_and_inv_mass(surf.id)
                        .map_or(0.0, |(_, im)| im);
                    let imp = particle.contact_with_restitution(
                        surf.normal,
                        surf.velocity_at(at),
                        sp_inv,
                        cfg.linear_support_friction,
                        restitution,
                    );
                    if sp_inv > 0.0 && imp.y > 0.0 {
                        spring_impulse = Some((surf.id, -imp.y));
                    }
                    support = Some(surf.id);
                }
                particle.position = sole_end - sole_off;
            }

            Some(RigidStepOut {
                slot,
                slept_skipped: false,
                position: particle.position,
                orientation: rot,
                velocity: particle.velocity(),
                angular,
                support,
                gravity_scale: grav.gravity_scale,
                spring_impulse,
            })
        };

        let outcomes: Vec<RigidStepOut> = if count >= 16 {
            tasks.install(|| {
                (0..count)
                    .into_par_iter()
                    .filter_map(integrate_one)
                    .collect()
            })
        } else {
            (0..count).filter_map(integrate_one).collect()
        };

        // Write pre-pair outcomes into SoA and prepare RigidSolverBodies for warm-started pair solving.
        let mut solver_bodies = Vec::with_capacity(outcomes.len());
        let mut was_sleeping = Vec::with_capacity(outcomes.len());
        for o in &outcomes {
            let s = o.slot;
            self.storage.rigids.prev_positions[s] = self.storage.rigids.positions[s];
            self.storage.rigids.prev_orientations[s] = self.storage.rigids.orientations[s];
            self.storage.rigids.positions[s] = o.position;
            self.storage.rigids.orientations[s] = o.orientation;
            self.storage.rigids.linear_velocities[s] = o.velocity;
            self.storage.rigids.angular[s] = o.angular;
            self.storage.rigids.supports[s] = o.support;
            self.storage.rigids.gravity_scales[s] = o.gravity_scale;
            self.storage.rigids.bounds[s] = self.storage.rigids.compute_bounds(s);
            if let Some((sp_id, imp_y)) = o.spring_impulse {
                self.storage.springs.apply_impulse(sp_id, imp_y, dt);
            }

            let shape = if let Some(col) = self.storage.rigids.colliders[s] {
                Some((
                    RigidShape::Box(col.box_transform(self.storage.rigids.world_mat(s))),
                    col.layers,
                ))
            } else if let Some(cap) = self.storage.rigids.capsules[s] {
                let sole = o.position - Vec3::Y * (0.5 * cap.height);
                Some((RigidShape::Capsule { sole, shape: cap }, cap.mask))
            } else {
                None
            };
            if let Some((shape, mask)) = shape {
                let bounds = shape.bounds();
                let world = self.storage.rigids.world_mat(s);
                let parent_rot = self.storage.rigids.parent_worlds[s]
                    .to_scale_rotation_translation()
                    .1
                    .normalize();
                solver_bodies.push(RigidSolverBody {
                    index: s,
                    id: self.storage.rigids.ids[s],
                    mask,
                    shape,
                    bounds,
                    position: o.position,
                    frame: world,
                    orientation: o.orientation,
                    parent_rotation: parent_rot,
                    angular: o.angular,
                    spin_changed: false,
                    inverse_mass: self.storage.rigids.inv_masses[s],
                    velocity: o.velocity,
                    restitution: self.storage.rigids.restitutions[s],
                    correction: Vec3::ZERO,
                    support: o.support,
                });
                was_sleeping.push((s, o.slept_skipped));
            }
        }

        // Warm-started 4-iteration sequential impulse pair solver (Chaos persistent manifold cache).
        if solver_bodies.len() >= 2 {
            solve_rigid_pairs_warm(
                &mut solver_bodies,
                cfg.linear_support_friction,
                walkable_normal_y,
                &mut self.storage.rigids.warm_contacts,
                self.tick,
            );
            for sb in &solver_bodies {
                let s = sb.index;
                self.storage.rigids.positions[s] += sb.correction;
                self.storage.rigids.linear_velocities[s] = sb.velocity;
                self.storage.rigids.angular[s] = sb.angular;
                self.storage.rigids.supports[s] = sb.support;
                self.storage.rigids.bounds[s] = self.storage.rigids.compute_bounds(s);
                self.storage.rigids.cells[s] =
                    cell_of_point(self.storage.origin, self.storage.rigids.positions[s]);

                // Wake any sleeping body that received a real impulse or deep overlap (> 2.5 cm),
                // ignoring ordinary ~1.4 mm single-substep gravity settling on resting stacks.
                let woke = sb.velocity.length() > SLEEP_LINEAR_SPEED * 1.5
                    || sb.correction.length() > 0.025;
                if woke {
                    self.storage.rigids.sleeping[s] = false;
                    self.storage.rigids.sleep_frames[s] = 0;
                } else if sb.should_sleep() {
                    self.storage.rigids.sleep_frames[s] =
                        self.storage.rigids.sleep_frames[s].saturating_add(1);
                    if self.storage.rigids.sleep_frames[s] >= SLEEP_CONFIRM_FRAMES {
                        self.storage.rigids.sleeping[s] = true;
                        self.storage.rigids.linear_velocities[s] = Vec3::ZERO;
                        if let Some(a) = &mut self.storage.rigids.angular[s] {
                            a.momentum = Vec3::ZERO;
                        }
                    }
                } else {
                    self.storage.rigids.sleep_frames[s] = 0;
                    self.storage.rigids.sleeping[s] = false;
                }
            }
        } else {
            // Single rigid body sleep check.
            for o in &outcomes {
                let s = o.slot;
                self.storage.rigids.cells[s] =
                    cell_of_point(self.storage.origin, self.storage.rigids.positions[s]);
                let lin_calm =
                    self.storage.rigids.linear_velocities[s].length() <= SLEEP_LINEAR_SPEED;
                let ang_calm = self.storage.rigids.angular[s].is_none_or(|a| {
                    a.angular_velocity(self.storage.rigids.orientations[s])
                        .length()
                        <= 0.02
                });
                if self.storage.rigids.supports[s].is_some() && lin_calm && ang_calm {
                    self.storage.rigids.sleep_frames[s] =
                        self.storage.rigids.sleep_frames[s].saturating_add(1);
                    if self.storage.rigids.sleep_frames[s] >= SLEEP_CONFIRM_FRAMES {
                        self.storage.rigids.sleeping[s] = true;
                        self.storage.rigids.linear_velocities[s] = Vec3::ZERO;
                        if let Some(a) = &mut self.storage.rigids.angular[s] {
                            a.momentum = Vec3::ZERO;
                        }
                    }
                } else {
                    self.storage.rigids.sleep_frames[s] = 0;
                    self.storage.rigids.sleeping[s] = false;
                }
            }
        }
        self.storage.rigids.warm_contacts.prune(self.tick);
    }

    /// Capture an immutable [`PhysicsSnapshot`] directly from SoA arrays (ZERO `World` access,
    /// `O(1)` Arc structural sharing for static cell BVHs).
    pub fn capture_snapshot(
        &self,
        spatial: &Arc<PartitionedSpatialSnapshot>,
        step_seconds: f32,
        metrics: PhysicsThreadMetrics,
    ) -> Arc<PhysicsSnapshot> {
        let mut actors = Vec::with_capacity(self.characters.len());
        for i in 0..self.characters.len() {
            let id = self.characters.ids[i];
            let body = &self.characters.bodies[i];
            let res = self.characters.resolved[i].as_ref();
            let grav = self.characters.gravity_samples[i];
            let prev_local = self.characters.prev_local_mat(i);
            let curr_local = self.characters.local_mat(i);
            let velocity = res.map_or_else(|| body.particle.velocity(), |r| r.velocity);
            let support = res.map_or(body.support, |r| r.support);
            let support_velocity = res.map_or(Vec3::ZERO, |r| r.support_velocity);
            let blocking_normal = res.and_then(|r| r.blocking_normal);
            let surfaces = res.map_or_else(|| Arc::from([]), |r| r.surfaces.clone());
            let events = res.map_or_else(MotionEvents::default, |r| r.events);
            let sensor_events = body
                .sensors
                .as_ref()
                .map_or_else(Vec::new, |s| s.events.clone());

            actors.push(ActorKinematicSnapshot {
                id,
                step: res.map_or(self.tick, |r| r.step),
                prev_local,
                curr_local,
                velocity,
                gravity: grav.acceleration,
                gravity_scale: grav.gravity_scale,
                gravity_volume: grav.volume,
                support,
                support_velocity,
                blocking_normal,
                surfaces,
                grounded: support.is_some(),
                was_grounded: events.was_grounded,
                launched: events.launched,
                landed_at: events.landed_at,
                landing_eta: events.landing_eta,
                flight_time: body.flight_time,
                landing_impulse: body.landing_impulse,
                active_mode: body.mode.map(|m| m.key),
                sensor_events,
            });
        }
        actors.sort_unstable_by_key(|a| a.id);

        let body_cap =
            self.storage.rigids.len() + self.storage.springs.len() + self.storage.turntables.len();
        let mut bodies = Vec::with_capacity(body_cap);
        for i in 0..self.storage.rigids.len() {
            let rot = self.storage.rigids.orientations[i];
            let ang_vel =
                self.storage.rigids.angular[i].map_or(Vec3::ZERO, |a| a.angular_velocity(rot));
            bodies.push(RigidBodySnapshot {
                id: self.storage.rigids.ids[i],
                prev_local: self.storage.rigids.prev_local_mat(i),
                curr_local: self.storage.rigids.local_mat(i),
                velocity: self.storage.rigids.linear_velocities[i],
                angular_velocity: ang_vel,
                gravity_scale: self.storage.rigids.gravity_scales[i],
            });
        }
        for i in 0..self.storage.springs.len() {
            bodies.push(RigidBodySnapshot {
                id: self.storage.springs.ids[i],
                prev_local: self.storage.springs.prev_locals[i],
                curr_local: self.storage.springs.locals[i],
                velocity: Vec3::Y * self.storage.springs.springs[i].velocity,
                angular_velocity: Vec3::ZERO,
                gravity_scale: 1.0,
            });
        }
        for i in 0..self.storage.turntables.len() {
            bodies.push(RigidBodySnapshot {
                id: self.storage.turntables.ids[i],
                prev_local: self.storage.turntables.prev_locals[i],
                curr_local: self.storage.turntables.locals[i],
                velocity: Vec3::ZERO,
                angular_velocity: Vec3::Y * self.storage.turntables.rates[i],
                gravity_scale: 1.0,
            });
        }
        bodies.sort_unstable_by_key(|b| b.id);

        Arc::new(PhysicsSnapshot {
            epoch: self.epoch,
            tick: self.tick,
            sim_time: self.sim_time,
            step_seconds,
            captured_at: Instant::now(),
            collision: None,
            spatial: Some(spatial.clone()),
            crowd: self.crowd.clone(),
            actors: Arc::from(actors),
            bodies: Arc::from(bodies),
            fixed_poses: Arc::from([]),
            metrics,
        })
    }

    /// Synchronize authoritative physics transforms and components back into the Game Thread
    /// [`World`] (invoked when saving to disk or switching back to Lockstep mode).
    pub fn sync_back_to_world(&self, world: &mut World) -> Result<()> {
        for i in 0..self.characters.len() {
            let id = self.characters.ids[i];
            if !world.entities.contains_key(&id) {
                continue;
            }
            world
                .entities
                .set_local_if_present(id, self.characters.local_mat(i));
            world.set_typed_component(id, CHARACTER_BODY, self.characters.bodies[i].clone());
            if let Some(res) = &self.characters.resolved[i] {
                world.set_typed_component(id, RESOLVED, res.clone());
            }
            if let Some(ctrl) = self.characters.planar_controls[i] {
                world.set_typed_component(id, PLANAR_CONTROL, ctrl);
            }
        }
        for i in 0..self.storage.rigids.len() {
            let id = self.storage.rigids.ids[i];
            if !world.entities.contains_key(&id) {
                continue;
            }
            world
                .entities
                .set_local_if_present(id, self.storage.rigids.local_mat(i));
            let mass = self.storage.rigids.masses[i];
            world.set_typed_component(
                id,
                LINEAR_BODY,
                LinearBody {
                    mass,
                    momentum: self.storage.rigids.linear_velocities[i] * mass,
                    target_velocity: self.storage.rigids.target_velocities[i],
                    acceleration: self.storage.rigids.accelerations[i],
                    restitution: self.storage.rigids.restitutions[i],
                    support: self.storage.rigids.supports[i],
                },
            );
            if let Some(ang) = self.storage.rigids.angular[i] {
                world.set_typed_component(id, ANGULAR_BODY, ang);
            }
        }
        for i in 0..self.storage.springs.len() {
            let id = self.storage.springs.ids[i];
            if !world.entities.contains_key(&id) {
                continue;
            }
            world
                .entities
                .set_local_if_present(id, self.storage.springs.locals[i]);
            world.set_typed_component(id, SPRING, self.storage.springs.springs[i]);
        }
        for i in 0..self.storage.turntables.len() {
            let id = self.storage.turntables.ids[i];
            if !world.entities.contains_key(&id) {
                continue;
            }
            world
                .entities
                .set_local_if_present(id, self.storage.turntables.locals[i]);
        }
        for cb in &self.callbacks {
            cb.sync_back_to_world(world);
        }
        Ok(())
    }
}

fn world_transform_of(world: &World, mut id: Id) -> (Mat4, Mat4) {
    let Some(e) = world.entities.get(&id) else {
        return (Mat4::IDENTITY, Mat4::IDENTITY);
    };
    let local = e.local;
    let mut parent_chain = Vec::new();
    while let Some(p) = world.entities.get(&id).and_then(|row| row.parent) {
        if let Some(pe) = world.entities.get(&p) {
            parent_chain.push(pe.local);
            id = p;
        } else {
            break;
        }
    }
    let mut parent_world = Mat4::IDENTITY;
    for m in parent_chain.into_iter().rev() {
        parent_world *= m;
    }
    (parent_world, parent_world * local)
}

fn extract_physics_entities(
    world: &World,
    override_cell: Option<CellCoord>,
    ids: &[Id],
) -> Result<(PhysicsCellPayload, Vec<CharacterSpawnDesc>)> {
    let mut payload = PhysicsCellPayload::new(override_cell.unwrap_or(world.region_origin));
    let mut characters = Vec::new();

    for &id in ids {
        let Some(entity) = world.entities.get(&id) else {
            continue;
        };
        let (parent_world, full_world) = world_transform_of(world, id);
        let world_pos = full_world.w_axis.truncate();
        let cell = override_cell.unwrap_or_else(|| cell_of_point(world.region_origin, world_pos));
        let policy = world
            .typed_component::<MotionPolicy>(id, MOTION_POLICY)?
            .as_deref()
            .copied()
            .unwrap_or(MotionPolicy::FIXED_COLLIDER);
        let active = policy.physics != PhysicsParticipation::Off;
        let contact_ready = world.region_contact_ready(id);

        if let Some(body) = world.typed_component::<CharacterBody>(id, CHARACTER_BODY)? {
            let (scale, orientation, position) = entity.local.to_scale_rotation_translation();
            characters.push(CharacterSpawnDesc {
                id,
                cell,
                position,
                orientation: orientation.normalize(),
                scale,
                parent_world,
                body: body.into_owned(),
                proposed: world
                    .typed_component::<ProposedMotion>(id, PROPOSED)?
                    .as_deref()
                    .copied(),
                resolved: world
                    .typed_component::<ResolvedMotion>(id, RESOLVED)?
                    .map(|v| v.into_owned()),
                planar_control: world
                    .typed_component::<PlanarControl>(id, PLANAR_CONTROL)?
                    .as_deref()
                    .copied(),
                planar_intent: world
                    .typed_component::<PlanarIntent>(id, PLANAR_INTENT)?
                    .as_deref()
                    .copied(),
                contact_ready,
                active,
            });
            continue;
        }

        if let Some(lb) = world.typed_component::<LinearBody>(id, LINEAR_BODY)? {
            let (scale, orientation, position) = entity.local.to_scale_rotation_translation();
            let angular = world
                .typed_component::<AngularBody>(id, ANGULAR_BODY)?
                .as_deref()
                .copied();
            let collider = world
                .typed_component::<BoxCollider>(id, COLLIDER)?
                .as_deref()
                .copied();
            let capsule = world
                .typed_component::<Capsule>(id, CAPSULE)?
                .as_deref()
                .copied();
            let control = world
                .typed_component::<LinearControl>(id, LINEAR_CONTROL)?
                .as_deref()
                .map(|c| RigidControlDesc {
                    speed: c.speed,
                    max_acceleration: c.max_acceleration,
                    air_control: c.air_control,
                    engaged: c.engaged,
                });
            payload.dynamic_bodies.push(DynamicRigidDesc {
                id,
                cell,
                position,
                orientation: orientation.normalize(),
                scale,
                parent_world,
                mass: lb.mass,
                velocity: lb.momentum / lb.mass.max(1e-6),
                target_velocity: lb.target_velocity,
                acceleration: lb.acceleration,
                restitution: lb.restitution,
                support: lb.support,
                angular,
                collider,
                capsule,
                control,
                active,
                contact_ready,
            });
            continue;
        }

        if let Some(rate) = world
            .typed_component::<f32>(id, TURNTABLE)?
            .as_deref()
            .copied()
        {
            let collider = world
                .typed_component::<BoxCollider>(id, COLLIDER)?
                .as_deref()
                .copied();
            payload.turntables.push(TurntableDesc {
                id,
                cell,
                local: entity.local,
                parent_world,
                rate,
                collider,
                active,
            });
            continue;
        }

        if let Some(spring) = world
            .typed_component::<Spring>(id, SPRING)?
            .as_deref()
            .copied()
        {
            let collider = world
                .typed_component::<BoxCollider>(id, COLLIDER)?
                .as_deref()
                .copied();
            payload.springs.push(SpringDesc {
                id,
                cell,
                local: entity.local,
                parent_world,
                spring,
                collider,
                active,
            });
            continue;
        }

        if let Some(vol) = world
            .typed_component::<GravityVolume>(id, GRAVITY_VOLUME)?
            .as_deref()
            .copied()
            && let Some(collider) = world
                .typed_component::<BoxCollider>(id, COLLIDER)?
                .as_deref()
                .copied()
        {
            payload.gravity_volumes.push(GravityVolumeDesc {
                id,
                cell,
                world: full_world,
                collider,
                volume: vol,
                active,
            });
            continue;
        }

        if let Some(field) = world.typed_component::<HeightField>(id, HEIGHTFIELD)? {
            payload.terrains.push(TerrainTileDesc {
                id,
                cell,
                world: full_world,
                field: field.into_owned(),
                active,
            });
        }

        if let Some(collider) = world
            .typed_component::<BoxCollider>(id, COLLIDER)?
            .as_deref()
            .copied()
        {
            payload.static_boxes.push(StaticBoxDesc {
                id,
                cell,
                local: entity.local,
                world: full_world,
                collider,
                active,
            });
        }
    }

    Ok((payload, characters))
}

fn resolve_planar_input(input: MovementInput, context: MoveContext) -> (Vec3, Option<Vec2>) {
    let clamped = Vec2::new(input.planar.side, input.planar.forward).clamp_length_max(1.0);
    match context.space {
        InputSpace::ParentLocal => (Vec3::new(clamped.x, 0.0, clamped.y), None),
        InputSpace::CameraRelative { yaw } => {
            let cam_fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
            let cam_right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
            let world_vec = cam_right * clamped.x + cam_fwd * clamped.y;
            (world_vec, Some(Vec2::new(cam_fwd.x, cam_fwd.z)))
        }
    }
}

fn build_support_faces(
    candidates: &[ColliderCandidate],
    springs: &crate::physics::solver::SpringSoA,
    walkable_normal_y: f32,
    dt: f32,
) -> Vec<SupportFace> {
    let mut floors = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let mut face = cand.face.with_min_normal_y(walkable_normal_y);
        if let Some((rate, pivot, _)) = cand.drive {
            face.set_driven_rotation(rate, pivot, Vec3::ZERO);
        }
        if let Some((vy, _)) = springs.velocity_and_inv_mass(cand.id) {
            face.velocity.y = vy;
        } else if let Some(prev) = cand.previous
            && prev != cand.transform
            && cand.drive.is_none()
        {
            let (_, pr, _) = prev.to_scale_rotation_translation();
            let prev_center = prev.transform_point3(0.5 * face.local_normal);
            face.set_previous(prev_center, pr.normalize(), dt);
        }
        floors.push(face);
    }
    floors
}

fn collect_nearby_faces(
    spatial: &PartitionedSpatialSnapshot,
    springs: &crate::physics::solver::SpringSoA,
    pos: Vec3,
    capsule: Capsule,
    actor: Id,
    walkable_normal_y: f32,
    dt: f32,
) -> Vec<SupportFace> {
    let area = Bounds {
        lo: pos - Vec3::new(1.5, 1.5, 1.5),
        hi: pos + Vec3::new(1.5, capsule.height + 1.0, 1.5),
    };
    let cands = spatial.near_candidates(area, capsule.mask, Some(actor), false, walkable_normal_y);
    build_support_faces(&cands, springs, walkable_normal_y, dt)
}

fn update_sensors(
    body: &mut CharacterBody,
    spatial: &PartitionedSpatialSnapshot,
    sole: Vec3,
    actor: Id,
) {
    if let Some(tracker) = &mut body.sensors {
        tracker.update(spatial, actor, body.capsule, sole);
    }
}

/// Helper to build a [`BTreeMap`] of latest physics positions for quick tests.
pub fn snapshot_actor_positions(snap: &PhysicsSnapshot) -> BTreeMap<Id, Vec3> {
    snap.actors
        .iter()
        .map(|a| (a.id, a.curr_local.w_axis.truncate()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{BoxSurface, GravityVolume};
    use rayon::ThreadPoolBuilder;

    fn test_pool() -> ThreadPool {
        ThreadPoolBuilder::new().num_threads(2).build().unwrap()
    }

    #[test]
    fn stacked_rigid_boxes_warm_start_settle_sleep_and_wake_on_impulse() {
        let pool = test_pool();
        let mut scene = PhysicsScene::new([0, 0], 1);
        let mut cell0 = PhysicsCellPayload::new([0, 0]);
        // Static floor slab top at y = 0.0
        cell0.static_boxes.push(StaticBoxDesc {
            id: 1,
            cell: [0, 0],
            local: Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)),
            world: Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)),
            collider: BoxCollider {
                surface: BoxSurface::Solid,
                half_extents: Vec3::new(10.0, 0.5, 10.0),
                ..Default::default()
            },
            active: true,
        });
        // Stack 3 dynamic 1 m cubes at y = 0.52, 1.56, 2.60
        for idx in 0..3u64 {
            cell0.dynamic_bodies.push(DynamicRigidDesc {
                id: 100 + idx,
                cell: [0, 0],
                position: Vec3::new(0.0, 0.52 + idx as f32 * 1.04, 0.0),
                orientation: Quat::IDENTITY,
                scale: Vec3::ONE,
                parent_world: Mat4::IDENTITY,
                mass: 10.0,
                velocity: Vec3::ZERO,
                target_velocity: Vec3::ZERO,
                acceleration: Vec3::new(0.0, -9.81, 0.0),
                restitution: 0.0,
                support: None,
                angular: Some(AngularBody {
                    inertia: Vec3::splat(1.67),
                    momentum: Vec3::ZERO,
                    torque: Vec3::ZERO,
                }),
                collider: Some(BoxCollider {
                    surface: BoxSurface::Solid,
                    half_extents: Vec3::splat(0.5),
                    ..Default::default()
                }),
                capsule: None,
                control: None,
                active: true,
                contact_ready: true,
            });
        }
        scene.apply_delta(PhysicsSceneDelta::StreamInCell {
            payload: cell0,
            characters: Vec::new(),
        });

        let mut last_snap = Arc::new(PhysicsSnapshot::default());
        for _ in 0..180 {
            last_snap = scene.step(1.0 / 60.0, &pool, PhysicsThreadMetrics::default());
        }
        // All 3 boxes should be settled in stack order and sleeping!
        let y0 = last_snap.body(100).unwrap().curr_local.w_axis.y;
        let y1 = last_snap.body(101).unwrap().curr_local.w_axis.y;
        let y2 = last_snap.body(102).unwrap().curr_local.w_axis.y;
        assert!(y0 > 0.45 && y0 < 0.56, "bottom box y={y0}");
        assert!(y1 > 1.42 && y1 < 1.60, "mid box y={y1}");
        assert!(y2 > 2.38 && y2 < 2.65, "top box y={y2}");
        assert_eq!(
            last_snap.metrics.streaming.sleeping_bodies,
            3,
            "all 3 settled stacked cubes must enter sleep; v0={:?} v1={:?} v2={:?} w0={:?} w1={:?} w2={:?} sf={:?}",
            last_snap.body(100).unwrap().velocity,
            last_snap.body(101).unwrap().velocity,
            last_snap.body(102).unwrap().velocity,
            last_snap.body(100).unwrap().angular_velocity,
            last_snap.body(101).unwrap().angular_velocity,
            last_snap.body(102).unwrap().angular_velocity,
            scene.storage.rigids.sleep_frames,
        );

        // Apply a lateral impulse to the top box -> wakes immediately and moves!
        scene.apply_delta(PhysicsSceneDelta::ApplyImpulse {
            body: 102,
            impulse: Vec3::new(60.0, 0.0, 0.0),
            world_point: None,
        });
        for _ in 0..20 {
            last_snap = scene.step(1.0 / 60.0, &pool, PhysicsThreadMetrics::default());
        }
        let x2 = last_snap.body(102).unwrap().curr_local.w_axis.x;
        assert!(
            x2 > 0.5,
            "woken box must translate under impulse, got x={x2}"
        );
    }

    #[test]
    fn streamed_low_gravity_cell_scales_jump_and_eviction_wakes_resting_body() {
        let pool = test_pool();
        let mut scene = PhysicsScene::new([0, 0], 1);

        // Stream in Cell [0, 0] with floor + 0.25g Low-G volume + character + dynamic crate.
        let mut payload = PhysicsCellPayload::new([0, 0]);
        payload.static_boxes.push(StaticBoxDesc {
            id: 1,
            cell: [0, 0],
            local: Mat4::from_translation(Vec3::new(8.0, -0.5, 8.0)),
            world: Mat4::from_translation(Vec3::new(8.0, -0.5, 8.0)),
            collider: BoxCollider {
                surface: BoxSurface::Solid,
                half_extents: Vec3::new(12.0, 0.5, 12.0),
                ..Default::default()
            },
            active: true,
        });
        payload.gravity_volumes.push(GravityVolumeDesc {
            id: 2,
            cell: [0, 0],
            world: Mat4::from_translation(Vec3::new(8.0, 4.0, 8.0)),
            collider: BoxCollider {
                surface: BoxSurface::Sensor,
                half_extents: Vec3::new(8.0, 6.0, 8.0),
                ..Default::default()
            },
            volume: GravityVolume::scaled(0.25),
            active: true,
        });
        payload.dynamic_bodies.push(DynamicRigidDesc {
            id: 50,
            cell: [1, 0], // Owned by a neighboring cell so it stays when cell [0,0] streams out
            position: Vec3::new(10.0, 0.51, 10.0),
            orientation: Quat::IDENTITY,
            scale: Vec3::ONE,
            parent_world: Mat4::IDENTITY,
            mass: 5.0,
            velocity: Vec3::ZERO,
            target_velocity: Vec3::ZERO,
            acceleration: Vec3::new(0.0, -9.81, 0.0),
            restitution: 0.0,
            support: None,
            angular: None,
            collider: Some(BoxCollider {
                surface: BoxSurface::Solid,
                half_extents: Vec3::splat(0.5),
                ..Default::default()
            }),
            capsule: None,
            control: None,
            active: true,
            contact_ready: true,
        });
        let mut body = CharacterBody::new(Vec3::new(6.0, 0.02, 6.0));
        body.jump_impulse = 420.0;
        body.support = Some(1);
        let actor_desc = CharacterSpawnDesc {
            id: 20,
            cell: [1, 0],
            position: Vec3::new(6.0, 0.02, 6.0),
            orientation: Quat::IDENTITY,
            scale: Vec3::ONE,
            parent_world: Mat4::IDENTITY,
            body,
            proposed: None,
            resolved: None,
            planar_control: Some(PlanarControl {
                speed: 5.0,
                velocity: Vec2::ZERO,
                facing: None,
            }),
            planar_intent: None,
            contact_ready: true,
            active: true,
        };
        scene.apply_delta(PhysicsSceneDelta::StreamInCell {
            payload,
            characters: vec![actor_desc],
        });

        // Settle crate to sleep on cell [0, 0] floor.
        let mut snap = Arc::new(PhysicsSnapshot::default());
        for _ in 0..45 {
            snap = scene.step(1.0 / 60.0, &pool, PhysicsThreadMetrics::default());
        }
        assert_eq!(snap.metrics.streaming.sleeping_bodies, 1);
        let a = snap.actor(20).unwrap();
        assert!((a.gravity_scale - 0.25).abs() < 1e-3);

        // Jump in 0.25g -> apex should exceed 3.5 m!
        scene.apply_input(
            20,
            MovementInput {
                jump: true,
                ..Default::default()
            },
            MoveContext::default(),
        );
        let mut max_y = 0.0f32;
        for _ in 0..90 {
            snap = scene.step(1.0 / 60.0, &pool, PhysicsThreadMetrics::default());
            max_y = max_y.max(snap.actor(20).unwrap().curr_local.w_axis.y);
        }
        assert!(
            max_y > 3.5,
            "0.25g jump apex must exceed 3.5 m, got {max_y}"
        );

        // Stream out cell [0, 0]: floor & Low-G volume vanish, sleeping crate wakes & falls under 1.0g!
        scene.apply_delta(PhysicsSceneDelta::StreamOutCell {
            cell: [0, 0],
            keep_ids: vec![20, 50],
        });
        for _ in 0..30 {
            snap = scene.step(1.0 / 60.0, &pool, PhysicsThreadMetrics::default());
        }
        let crate_y = snap.body(50).unwrap().curr_local.w_axis.y;
        assert!(
            crate_y < -0.5,
            "evicting supporting floor cell must wake sleeping crate and let it fall, y={crate_y}"
        );
        assert!((snap.body(50).unwrap().gravity_scale - 1.0).abs() < 1e-3);
    }
}
