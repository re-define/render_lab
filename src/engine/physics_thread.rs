//! Dedicated Physics Thread (`lab-physics`) and wait-free snapshot/command bridge.
//!
//! Modeled after Unreal Engine's Chaos Physics Thread (`FPBDRigidsSolver` +
//! `FChaosMarshallingManager`):
//! - In **Native Chaos mode** (`AsyncPhysicsHandle::spawn_native`), `"lab-physics"` owns **ONLY**
//!   a dedicated [`PhysicsScene`] (Structure-of-Arrays particles + two-tier 32 m cell-partitioned
//!   spatial acceleration + [`crate::movement::PhysicsSimCallback`] hooks) and holds **ZERO**
//!   `crate::scene::World`, meshes, materials, textures, or lights. World Partition cells stream in
//!   and out incrementally via [`PhysicsSceneDelta`] without stopping the thread, and floating-origin
//!   rebases execute in-place with zero thread teardown.
//! - In **Legacy Bridge mode** (`AsyncPhysicsHandle::spawn_legacy`), scenes that still rely on
//!   ECS-coupled fixed animation systems (`silver::contact`, `RagdollSystem`) run ONLY their fixed
//!   phases off the Main Thread while variable-rate frame systems (`DayNightSystem`, `WindSystem`,
//!   `SurfaceEffects`, `Players`, `Morphs`) remain on the Main Thread.

use crate::{
    animation::SimLodConfig,
    movement::{
        MoveContext, MovementControls, MovementInput, PhysicsScene, PhysicsSceneDelta,
        character::{CHARACTER_BODY, CharacterBody, RESOLVED, ResolvedMotion},
        linear::{LINEAR_BODY, LinearBody},
    },
    physics::{
        ANGULAR_BODY, ActorKinematicSnapshot, AngularBody, CHARACTER_COLLISION, CROWD_SNAPSHOT,
        CollisionWorld, CrowdSnapshot, FixedPoseSnapshot, LINEAR_COLLISION, PhysicsSnapshot,
        PhysicsThreadMetrics, RigidBodySnapshot, SPRING, TURNTABLE, sample_gravity_capsule,
        sample_gravity_point, world::queries::WORLD_QUERY,
    },
    scene::{ChangeCursor, Id, PoseLayout, World},
    sim::{
        Schedule,
        exchange::{
            CommandReceiver, CommandSender, SnapshotBroadcast, TripleReader, command_buffer,
        },
    },
};
use anyhow::{Context, Result};
use glam::Vec3;
use rayon::ThreadPool;
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// Selects whether fixed-step physics runs asynchronously on `lab-physics` or lockstep
/// on the calling thread (used for deterministic tests, captures, and offline recording).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimulationThreadingMode {
    /// Dedicated `lab-physics` OS thread + wait-free triple-buffered snapshot exchange.
    Async,
    /// Deterministic lockstep advancement on the calling thread through the exact same
    /// snapshot representation.
    #[default]
    Lockstep,
}

/// Authoritative state handed back to Main Thread across a clean shutdown barrier.
pub enum PhysicsSyncState {
    /// Dedicated Chaos-style SoA solver state (no `World` was ever owned by `lab-physics`).
    Native {
        scene: Box<PhysicsScene>,
        snapshot: Arc<PhysicsSnapshot>,
        tick: u64,
    },
    /// Legacy ECS-coupled fixed-step state handed back from the compatibility bridge.
    Legacy {
        world: Arc<World>,
        fixed_schedule: Box<Schedule>,
        movement: MovementControls,
        snapshot: Arc<PhysicsSnapshot>,
        tick: u64,
    },
}

impl PhysicsSyncState {
    pub fn tick(&self) -> u64 {
        match self {
            Self::Native { tick, .. } | Self::Legacy { tick, .. } => *tick,
        }
    }

    pub fn snapshot(&self) -> &Arc<PhysicsSnapshot> {
        match self {
            Self::Native { snapshot, .. } | Self::Legacy { snapshot, .. } => snapshot,
        }
    }
}

/// Commands sent asynchronously from Main Thread or UAF Workers into `lab-physics`.
pub enum PhysicsCommand {
    ApplyInput {
        actor: Id,
        input: MovementInput,
        context: MoveContext,
    },
    /// Stream in/out World Partition cells, upsert/remove entities, update contact gating,
    /// adjust gravity scale, or rebase origin in-place on `PhysicsScene`.
    ApplyDelta(PhysicsSceneDelta),
    ApplyImpulse {
        body: Id,
        impulse: Vec3,
        world_point: Option<Vec3>,
    },
    SetSimLod(SimLodConfig),
    SetPaused(bool),
    SetTargetHz(f32),
    RebaseOrigin {
        new_origin: [i64; 2],
        shift: Vec3,
    },
    /// Non-blocking save helper: apply authoritative physics state into a cloned GT `World`
    /// without stopping or restarting `lab-physics`.
    SyncIntoWorld {
        world: Box<World>,
        reply: mpsc::SyncSender<Result<World>>,
    },
    /// Stop `lab-physics` cleanly and return authoritative state.
    Shutdown {
        reply: mpsc::SyncSender<PhysicsSyncState>,
    },
}

struct WakeSignal {
    notified: Mutex<bool>,
    cv: Condvar,
}

impl WakeSignal {
    fn new() -> Self {
        Self {
            notified: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn notify(&self) {
        let mut flag = self.notified.lock().unwrap_or_else(|e| e.into_inner());
        *flag = true;
        self.cv.notify_one();
    }

    fn wait_timeout(&self, timeout: Duration) {
        let mut flag = self.notified.lock().unwrap_or_else(|e| e.into_inner());
        if *flag {
            *flag = false;
            return;
        }
        let (mut guard, _) = self
            .cv
            .wait_timeout(flag, timeout)
            .unwrap_or_else(|e| e.into_inner());
        *guard = false;
    }
}

/// Handle held by [`crate::engine::Engine`] while [`SimulationThreadingMode::Async`] is active.
pub struct AsyncPhysicsHandle {
    native: bool,
    commands: CommandSender<PhysicsCommand>,
    wake: Arc<WakeSignal>,
    main_reader: TripleReader<Arc<PhysicsSnapshot>>,
    anim_reader: Option<TripleReader<Arc<PhysicsSnapshot>>>,
    paused: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl AsyncPhysicsHandle {
    /// Spawn the dedicated `lab-physics` OS thread owning **ONLY** [`PhysicsScene`]
    /// (Chaos-style SoA particles + 32 m cell-partitioned spatial acceleration — ZERO `World`).
    pub fn spawn_native(scene: PhysicsScene, tasks: Arc<ThreadPool>, step_hz: f32) -> Result<Self> {
        let step_hz = step_hz.clamp(15.0, 240.0);
        let step_seconds = 1.0 / step_hz;
        let spatial = scene.storage.snapshot_spatial();
        let initial_snap = scene.capture_snapshot(
            &spatial,
            step_seconds,
            PhysicsThreadMetrics {
                actual_hz: step_hz,
                async_mode: true,
                streaming: scene.storage.metrics,
                ..Default::default()
            },
        );
        let mut broadcast = SnapshotBroadcast::new(initial_snap);
        let main_reader = broadcast.subscribe();
        let anim_reader = broadcast.subscribe();
        let (tx, rx) = command_buffer::<PhysicsCommand>();
        let wake = Arc::new(WakeSignal::new());
        let wake_thread = wake.clone();
        let paused = Arc::new(AtomicBool::new(false));
        let paused_thread = paused.clone();

        let join = thread::Builder::new()
            .name("lab-physics".into())
            .spawn(move || {
                native_physics_thread_main(
                    Box::new(scene),
                    tasks,
                    step_hz,
                    rx,
                    broadcast,
                    wake_thread,
                    paused_thread,
                );
            })
            .context("failed to spawn native lab-physics thread")?;

        Ok(Self {
            native: true,
            commands: tx,
            wake,
            main_reader,
            anim_reader: Some(anim_reader),
            paused,
            join: Some(join),
        })
    }

    /// Spawn `lab-physics` in Legacy Bridge mode for scenes whose `Schedule` still carries
    /// ECS-coupled fixed animation systems (`silver::contact`, `RagdollSystem`, etc.).
    pub fn spawn_legacy(
        world: Arc<World>,
        fixed_schedule: Schedule,
        movement: MovementControls,
        tasks: Arc<ThreadPool>,
        epoch: u64,
        step_hz: f32,
    ) -> Result<Self> {
        let step_hz = step_hz.clamp(15.0, 240.0);
        let step_seconds = 1.0 / step_hz;
        let initial_snap = capture_physics_snapshot(
            &world,
            epoch,
            0,
            step_seconds,
            PhysicsThreadMetrics {
                async_mode: true,
                actual_hz: step_hz,
                ..Default::default()
            },
            &BTreeMap::new(),
        );
        let mut broadcast = SnapshotBroadcast::new(initial_snap);
        let main_reader = broadcast.subscribe();
        let anim_reader = broadcast.subscribe();
        let (tx, rx) = command_buffer::<PhysicsCommand>();
        let wake = Arc::new(WakeSignal::new());
        let wake_thread = wake.clone();
        let paused = Arc::new(AtomicBool::new(false));
        let paused_thread = paused.clone();

        let join = thread::Builder::new()
            .name("lab-physics".into())
            .spawn(move || {
                legacy_physics_thread_main(
                    world,
                    fixed_schedule,
                    movement,
                    tasks,
                    epoch,
                    step_hz,
                    rx,
                    broadcast,
                    wake_thread,
                    paused_thread,
                );
            })
            .context("failed to spawn legacy lab-physics thread")?;

        Ok(Self {
            native: false,
            commands: tx,
            wake,
            main_reader,
            anim_reader: Some(anim_reader),
            paused,
            join: Some(join),
        })
    }

    /// True when `lab-physics` is executing on the dedicated SoA [`PhysicsScene`] (zero `World`).
    #[inline]
    pub fn is_native(&self) -> bool {
        self.native
    }

    /// Take the dedicated wait-free [`TripleReader`] reserved for UAF Animation Workers.
    pub fn take_animation_reader(&mut self) -> Option<TripleReader<Arc<PhysicsSnapshot>>> {
        self.anim_reader.take()
    }

    /// Enqueue a non-blocking command for `lab-physics`.
    pub fn send(&self, cmd: PhysicsCommand) {
        self.commands.push(cmd);
    }

    /// Enqueue a high-priority command and wake `lab-physics` immediately.
    pub fn send_urgent(&self, cmd: PhysicsCommand) {
        self.commands.push(cmd);
        self.wake.notify();
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
        self.send_urgent(PhysicsCommand::SetPaused(paused));
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Wait-free O(1) read of the latest [`PhysicsSnapshot`] published by `lab-physics`.
    pub fn latest_snapshot(&mut self) -> Arc<PhysicsSnapshot> {
        self.main_reader.read_cloned()
    }

    /// Produce an authoritative `World` copy containing the latest physics state without stopping
    /// or restarting `lab-physics` (used for non-disruptive `Engine::save_scene`).
    pub fn sync_world_copy(&self, gt_world: &World) -> Result<World> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_urgent(PhysicsCommand::SyncIntoWorld {
            world: Box::new(gt_world.clone()),
            reply: tx,
        });
        rx.recv_timeout(Duration::from_secs(10))
            .context("lab-physics sync_world_copy timed out")?
    }

    /// Stop `lab-physics` cleanly and recover authoritative state.
    pub fn shutdown(mut self) -> Result<PhysicsSyncState> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_urgent(PhysicsCommand::Shutdown { reply: tx });
        let state = rx
            .recv_timeout(Duration::from_secs(10))
            .context("lab-physics shutdown timed out")?;
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
        Ok(state)
    }

    /// Stop `lab-physics` and discard its state without merging back (used on whole-world swap).
    pub fn discard(self) {
        let _ = self.shutdown();
    }
}

impl Drop for AsyncPhysicsHandle {
    fn drop(&mut self) {
        if let Some(join) = self.join.take() {
            let (tx, rx) = mpsc::sync_channel(1);
            self.send_urgent(PhysicsCommand::Shutdown { reply: tx });
            let _ = rx.recv_timeout(Duration::from_secs(5));
            let _ = join.join();
        }
    }
}

/// Dedicated Chaos-style physics thread main loop owning ONLY `Box<PhysicsScene>` (ZERO `World`).
fn native_physics_thread_main(
    mut scene: Box<PhysicsScene>,
    tasks: Arc<ThreadPool>,
    mut target_hz: f32,
    mut rx: CommandReceiver<PhysicsCommand>,
    mut broadcast: SnapshotBroadcast<PhysicsSnapshot>,
    wake: Arc<WakeSignal>,
    paused_flag: Arc<AtomicBool>,
) {
    let mut paused = paused_flag.load(Ordering::Acquire);
    let mut last_step = Instant::now();
    let mut ema_hz = target_hz;
    let mut pending = Vec::with_capacity(64);

    loop {
        let step_seconds = 1.0 / target_hz.clamp(15.0, 240.0);
        rx.drain_into(&mut pending);
        let commands_drained = pending.len() as u32;
        let mut shutdown_reply: Option<mpsc::SyncSender<PhysicsSyncState>> = None;
        let mut structural_dirty = false;

        for cmd in pending.drain(..) {
            match cmd {
                PhysicsCommand::ApplyInput {
                    actor,
                    input,
                    context,
                } => {
                    scene.apply_input(actor, input, context);
                }
                PhysicsCommand::ApplyDelta(delta) => {
                    scene.apply_delta(delta);
                    structural_dirty = true;
                }
                PhysicsCommand::ApplyImpulse {
                    body,
                    impulse,
                    world_point,
                } => {
                    scene.apply_delta(PhysicsSceneDelta::ApplyImpulse {
                        body,
                        impulse,
                        world_point,
                    });
                }
                PhysicsCommand::SetSimLod(_) => {}
                PhysicsCommand::SetPaused(p) => {
                    paused = p;
                    paused_flag.store(p, Ordering::Release);
                    if !p {
                        last_step = Instant::now();
                    }
                }
                PhysicsCommand::SetTargetHz(hz) => {
                    target_hz = hz.clamp(15.0, 240.0);
                }
                PhysicsCommand::RebaseOrigin { new_origin, shift } => {
                    scene.apply_delta(PhysicsSceneDelta::RebaseOrigin { new_origin, shift });
                    structural_dirty = true;
                }
                PhysicsCommand::SyncIntoWorld { mut world, reply } => {
                    let res = scene.sync_back_to_world(&mut world).map(|()| *world);
                    let _ = reply.send(res);
                }
                PhysicsCommand::Shutdown { reply } => {
                    shutdown_reply = Some(reply);
                    break;
                }
            }
        }

        if let Some(reply) = shutdown_reply {
            let tick = scene.tick;
            let snap = broadcast.latest().clone();
            let _ = reply.send(PhysicsSyncState::Native {
                scene,
                snapshot: snap,
                tick,
            });
            return;
        }

        // Flush streamed/rebased static cells immediately even while paused so queries stay current.
        if structural_dirty && paused {
            scene.storage.flush_dirty_cells(Some(&tasks));
            let spatial = scene.storage.snapshot_spatial();
            let mut metrics = broadcast.latest().metrics;
            metrics.commands_drained = commands_drained;
            metrics.streaming = scene.storage.metrics;
            broadcast.publish(scene.capture_snapshot(&spatial, step_seconds, metrics));
        }

        let now = Instant::now();
        let elapsed = now.saturating_duration_since(last_step).as_secs_f32();
        if !paused && elapsed >= step_seconds * 0.85 {
            let step_start = Instant::now();
            let clamped_dt = elapsed.min(0.05);
            last_step = now;
            // Fixed-step sub-stepping on `PhysicsScene` (capped at 4 substeps per wakeup).
            let substeps = ((clamped_dt / step_seconds).round() as u32).clamp(1, 4);
            let sub_dt = step_seconds;
            let inst_hz = (1.0 / elapsed.max(1e-4)).clamp(1.0, 500.0);
            ema_hz = ema_hz * 0.85 + inst_hz * 0.15;
            let mut snap = broadcast.latest().clone();
            for s in 0..substeps {
                let is_last = s + 1 == substeps;
                let step_us = if is_last {
                    step_start.elapsed().as_micros() as u64
                } else {
                    0
                };
                let metrics = PhysicsThreadMetrics {
                    step_us,
                    actual_hz: ema_hz,
                    substeps_last_wakeup: substeps,
                    total_substeps: scene.tick.saturating_add(1),
                    commands_drained: if s == 0 { commands_drained } else { 0 },
                    async_mode: true,
                    streaming: scene.storage.metrics,
                };
                snap = scene.step(sub_dt, &tasks, metrics);
            }
            // Measure total wakeup step time cleanly in the published snapshot metrics.
            let total_us = step_start.elapsed().as_micros() as u64;
            if snap.metrics.step_us != total_us {
                let mut updated = (*snap).clone();
                updated.metrics.step_us = total_us;
                snap = Arc::new(updated);
            }
            broadcast.publish(snap);
        }

        let sleep_for = if paused {
            Duration::from_millis(8)
        } else {
            let spent = Instant::now()
                .saturating_duration_since(last_step)
                .as_secs_f32();
            let rem = (step_seconds - spent).clamp(0.0005, 0.016);
            Duration::from_secs_f32(rem)
        };
        wake.wait_timeout(sleep_for);
    }
}

/// Compatibility bridge thread for legacy scenes whose fixed phases still mutate ECS `World`
/// (e.g., `silver::contact::DisplayPose`). Runs ONLY fixed phases while Main Thread runs frame phases.
#[allow(clippy::too_many_arguments)]
fn legacy_physics_thread_main(
    mut world: Arc<World>,
    mut fixed_schedule: Schedule,
    movement: MovementControls,
    tasks: Arc<ThreadPool>,
    epoch: u64,
    mut target_hz: f32,
    mut rx: CommandReceiver<PhysicsCommand>,
    mut broadcast: SnapshotBroadcast<PhysicsSnapshot>,
    wake: Arc<WakeSignal>,
    paused_flag: Arc<AtomicBool>,
) {
    let mut paused = paused_flag.load(Ordering::Acquire);
    let mut tick: u64 = 0;
    let mut last_step = Instant::now();
    let mut ema_hz = target_hz;
    let mut pending = Vec::with_capacity(32);
    let mut pose_cursor: ChangeCursor = world.entities.cursor();
    let mut latest_poses: BTreeMap<Id, FixedPoseSnapshot> = BTreeMap::new();

    loop {
        let step_seconds = 1.0 / target_hz.clamp(15.0, 240.0);
        rx.drain_into(&mut pending);
        let commands_drained = pending.len() as u32;
        let mut shutdown_reply: Option<mpsc::SyncSender<PhysicsSyncState>> = None;

        for cmd in pending.drain(..) {
            match cmd {
                PhysicsCommand::ApplyInput {
                    actor,
                    input,
                    context,
                } => {
                    let _ = movement.apply_input(Arc::make_mut(&mut world), actor, input, context);
                }
                PhysicsCommand::ApplyDelta(PhysicsSceneDelta::ApplyImpulse {
                    body,
                    impulse,
                    world_point,
                })
                | PhysicsCommand::ApplyImpulse {
                    body,
                    impulse,
                    world_point,
                } => {
                    let _ =
                        Arc::make_mut(&mut world).apply_body_impulse(body, impulse, world_point);
                }
                PhysicsCommand::ApplyDelta(PhysicsSceneDelta::RebaseOrigin {
                    new_origin, ..
                })
                | PhysicsCommand::RebaseOrigin { new_origin, .. } => {
                    let _ = Arc::make_mut(&mut world).rebase_regions(new_origin);
                }
                PhysicsCommand::ApplyDelta(_) => {}
                PhysicsCommand::SetSimLod(cfg) => {
                    let changed = world
                        .simulation_resources
                        .get(crate::animation::SIM_LOD_CONFIG)
                        .and_then(|v| v.downcast_ref::<SimLodConfig>())
                        .is_none_or(|cur| *cur != cfg);
                    if changed {
                        Arc::make_mut(&mut world)
                            .simulation_resources
                            .insert(crate::animation::SIM_LOD_CONFIG, Arc::new(cfg));
                    }
                }
                PhysicsCommand::SetPaused(p) => {
                    paused = p;
                    paused_flag.store(p, Ordering::Release);
                    if !p {
                        last_step = Instant::now();
                    }
                }
                PhysicsCommand::SetTargetHz(hz) => {
                    target_hz = hz.clamp(15.0, 240.0);
                }
                PhysicsCommand::SyncIntoWorld { reply, .. } => {
                    let _ = reply.send(Ok((*world).clone()));
                }
                PhysicsCommand::Shutdown { reply } => {
                    shutdown_reply = Some(reply);
                    break;
                }
            }
        }

        if let Some(reply) = shutdown_reply {
            let snap = broadcast.latest().clone();
            let _ = reply.send(PhysicsSyncState::Legacy {
                world,
                fixed_schedule: Box::new(fixed_schedule),
                movement,
                snapshot: snap,
                tick,
            });
            return;
        }

        let now = Instant::now();
        let elapsed = now.saturating_duration_since(last_step).as_secs_f32();
        if !paused && elapsed >= step_seconds * 0.85 {
            let step_start = Instant::now();
            let clamped_dt = elapsed.min(0.05);
            last_step = now;
            if fixed_schedule
                .tick_fixed_only(&mut world, clamped_dt, &tasks)
                .is_ok()
            {
                tick = tick.saturating_add(1);
                collect_published_poses(&world, &mut pose_cursor, &mut latest_poses);
                let step_us = step_start.elapsed().as_micros() as u64;
                let inst_hz = (1.0 / elapsed.max(1e-4)).clamp(1.0, 500.0);
                ema_hz = ema_hz * 0.85 + inst_hz * 0.15;
                let metrics = PhysicsThreadMetrics {
                    step_us,
                    actual_hz: ema_hz,
                    substeps_last_wakeup: ((clamped_dt / step_seconds).round() as u32).max(1),
                    total_substeps: tick,
                    commands_drained,
                    async_mode: true,
                    streaming: Default::default(),
                };
                let snap = capture_physics_snapshot(
                    &world,
                    epoch,
                    tick,
                    step_seconds,
                    metrics,
                    &latest_poses,
                );
                broadcast.publish(snap);
            }
        }

        let sleep_for = if paused {
            Duration::from_millis(8)
        } else {
            let spent = Instant::now()
                .saturating_duration_since(last_step)
                .as_secs_f32();
            let rem = (step_seconds - spent).clamp(0.0005, 0.016);
            Duration::from_secs_f32(rem)
        };
        wake.wait_timeout(sleep_for);
    }
}

fn collect_published_poses(
    world: &World,
    cursor: &mut ChangeCursor,
    out: &mut BTreeMap<Id, FixedPoseSnapshot>,
) {
    if let Some(edits) = world.entities.changes(cursor) {
        for pose in edits.poses() {
            let Some(&actor) = pose.joints.first() else {
                continue;
            };
            let Ok(layout) = PoseLayout::new(pose.joints.iter().copied()) else {
                continue;
            };
            out.insert(
                actor,
                FixedPoseSnapshot {
                    actor,
                    revision: pose.revision,
                    layout,
                    locals: Arc::from(pose.locals.clone()),
                },
            );
        }
    }
    *cursor = world.entities.cursor();
}

/// Capture an immutable [`PhysicsSnapshot`] from a stepped `World` (used by Lockstep & LegacyBridge).
pub fn capture_physics_snapshot(
    world: &World,
    epoch: u64,
    tick: u64,
    step_seconds: f32,
    metrics: PhysicsThreadMetrics,
    fixed_poses: &BTreeMap<Id, FixedPoseSnapshot>,
) -> Arc<PhysicsSnapshot> {
    let collision = world
        .simulation_resources
        .get(CHARACTER_COLLISION)
        .or_else(|| world.simulation_resources.get(LINEAR_COLLISION))
        .or_else(|| world.simulation_resources.get(WORLD_QUERY))
        .and_then(|res| res.clone().downcast::<CollisionWorld>().ok());
    let crowd = world
        .simulation_resources
        .get(CROWD_SNAPSHOT)
        .and_then(|res| res.clone().downcast::<CrowdSnapshot>().ok());

    let char_ids = world.entities.component_owners(CHARACTER_BODY);
    let mut actors = Vec::with_capacity(char_ids.len());
    for &id in char_ids {
        let Some(entity) = world.entities.get(&id) else {
            continue;
        };
        let Ok(Some(body)) = world.typed_component::<CharacterBody>(id, CHARACTER_BODY) else {
            continue;
        };
        let resolved = world
            .typed_component::<ResolvedMotion>(id, RESOLVED)
            .ok()
            .flatten();
        let curr_local = entity.local;
        let prev_local = world.substep_history.get(&id).map_or(curr_local, |h| h.1);

        let base_gravity = Vec3::NEG_Y * body.gravity;
        let gravity_sample = if let Some(col) = &collision {
            let sole = curr_local.w_axis.truncate();
            sample_gravity_capsule(
                world,
                col,
                body.capsule,
                sole,
                base_gravity,
                body.capsule.mask,
            )
        } else {
            crate::physics::GravitySample::baseline(base_gravity)
        };

        let (
            step,
            velocity,
            gravity,
            support,
            support_velocity,
            blocking_normal,
            surfaces,
            was_grounded,
            launched,
            landed_at,
            landing_eta,
        ) = if let Some(res) = resolved {
            (
                res.step,
                res.velocity,
                res.gravity,
                res.support,
                res.support_velocity,
                res.blocking_normal,
                res.surfaces.clone(),
                res.events.was_grounded,
                res.events.launched,
                res.events.landed_at,
                res.events.landing_eta,
            )
        } else {
            (
                tick,
                body.particle.velocity(),
                gravity_sample.acceleration,
                body.support,
                Vec3::ZERO,
                None,
                Arc::from([]),
                body.support.is_some(),
                false,
                None,
                None,
            )
        };

        let sensor_events = body
            .sensors
            .as_ref()
            .map(|s| s.events.clone())
            .unwrap_or_default();

        actors.push(ActorKinematicSnapshot {
            id,
            step,
            prev_local,
            curr_local,
            velocity,
            gravity,
            gravity_scale: gravity_sample.gravity_scale,
            gravity_volume: gravity_sample.volume,
            support,
            support_velocity,
            blocking_normal,
            surfaces,
            grounded: support.is_some(),
            was_grounded,
            launched,
            landed_at,
            landing_eta,
            flight_time: body.flight_time,
            landing_impulse: body.landing_impulse,
            active_mode: body.mode.map(|m| m.key),
            sensor_events,
        });
    }
    actors.sort_unstable_by_key(|a| a.id);

    let mut body_ids: Vec<Id> = Vec::new();
    for key in [LINEAR_BODY, SPRING, TURNTABLE] {
        body_ids.extend_from_slice(world.entities.component_owners(key));
    }
    body_ids.sort_unstable();
    body_ids.dedup();

    let mut bodies = Vec::with_capacity(body_ids.len());
    for id in body_ids {
        let Some(entity) = world.entities.get(&id) else {
            continue;
        };
        let curr_local = entity.local;
        let prev_local = world.substep_history.get(&id).map_or(curr_local, |h| h.1);
        let (velocity, base_accel) =
            if let Ok(Some(lb)) = world.typed_component::<LinearBody>(id, LINEAR_BODY) {
                (lb.momentum / lb.mass.max(1e-6), lb.acceleration)
            } else {
                (
                    Vec3::ZERO,
                    Vec3::NEG_Y * crate::config::simulation::physics().gravity_m_s2,
                )
            };
        let angular_velocity =
            if let Ok(Some(ab)) = world.typed_component::<AngularBody>(id, ANGULAR_BODY) {
                let (_, q, _) = curr_local.to_scale_rotation_translation();
                ab.angular_velocity(q.normalize())
            } else {
                Vec3::ZERO
            };
        let gravity_scale = if let Some(col) = &collision {
            let center = curr_local.w_axis.truncate();
            sample_gravity_point(world, col, center, 0.25, base_accel, u32::MAX).gravity_scale
        } else {
            1.0
        };
        bodies.push(RigidBodySnapshot {
            id,
            prev_local,
            curr_local,
            velocity,
            angular_velocity,
            gravity_scale,
        });
    }

    let poses: Vec<FixedPoseSnapshot> = fixed_poses.values().cloned().collect();
    Arc::new(PhysicsSnapshot {
        epoch,
        tick,
        sim_time: world.time_seconds(),
        step_seconds,
        captured_at: Instant::now(),
        collision,
        spatial: None,
        crowd,
        actors: Arc::from(actors),
        bodies: Arc::from(bodies),
        fixed_poses: Arc::from(poses),
        metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        assets::primitives,
        physics::{BoxCollider, BoxSurface, GravityVolume, PhysicsCellPayload, StaticBoxDesc},
        scene::{Entity, MotionPolicy},
    };
    use glam::Mat4;
    use rayon::ThreadPoolBuilder;

    #[test]
    fn native_physics_thread_runs_zero_world_soa_with_async_streaming_and_rebase() -> Result<()> {
        let mut world = World::default();
        let cube = primitives::spawn_mesh(&mut world, "cube", primitives::cube());
        let floor = world.spawn(Entity {
            name: "floor".into(),
            local: primitives::model(Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 1.0, 20.0)),
            instance: Some(crate::scene::Instance::new(cube, None)),
            ..Default::default()
        });
        world.set_motion_policy(floor, MotionPolicy::FIXED_COLLIDER)?;
        world.set_box_collider(floor, BoxCollider::default())?;

        let zone = world.spawn(Entity {
            name: "low_g".into(),
            local: primitives::model(Vec3::new(0.0, 2.0, 0.0), Vec3::new(10.0, 4.0, 10.0)),
            ..Default::default()
        });
        world.set_motion_policy(zone, MotionPolicy::FIXED_COLLIDER)?;
        world.set_box_collider(
            zone,
            BoxCollider {
                surface: BoxSurface::Sensor,
                ..Default::default()
            },
        )?;
        world.set_gravity_volume(zone, GravityVolume::scaled(0.25))?;

        let actor = world.spawn(Entity {
            name: "hero".into(),
            local: Mat4::from_translation(Vec3::new(0.0, 0.05, 0.0)),
            ..Default::default()
        });
        world.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
        world.set_character_body(actor, CharacterBody::new(Vec3::new(0.0, 0.05, 0.0)))?;
        world.enable_character_control(actor, 4.0)?;

        // Extract dedicated Chaos-style PhysicsScene — `lab-physics` NEVER receives `world`!
        let scene = PhysicsScene::from_world(&world, 1, Vec::new())?;
        let pool = Arc::new(ThreadPoolBuilder::new().num_threads(2).build()?);
        let mut handle = AsyncPhysicsHandle::spawn_native(scene, pool, 120.0)?;
        assert!(handle.is_native());

        // Wait until lab-physics settles the actor onto the floor.
        let settle_start = Instant::now();
        loop {
            let s = handle.latest_snapshot();
            if s.actor(actor).is_some_and(|a| a.grounded) {
                break;
            }
            anyhow::ensure!(
                settle_start.elapsed() < Duration::from_secs(5),
                "native lab-physics failed to settle actor onto floor"
            );
            thread::sleep(Duration::from_millis(2));
        }

        // Stream in an extra cell [2, 0] asynchronously while the thread is running!
        let mut extra_cell = PhysicsCellPayload::new([2, 0]);
        extra_cell.static_boxes.push(StaticBoxDesc {
            id: 90_001,
            cell: [2, 0],
            local: Mat4::from_translation(Vec3::new(70.0, 1.0, 4.0)),
            world: Mat4::from_translation(Vec3::new(70.0, 1.0, 4.0)),
            collider: BoxCollider {
                surface: BoxSurface::Solid,
                half_extents: Vec3::splat(1.0),
                ..Default::default()
            },
            active: true,
        });
        handle.send_urgent(PhysicsCommand::ApplyDelta(
            PhysicsSceneDelta::StreamInCell {
                payload: extra_cell,
                characters: Vec::new(),
            },
        ));

        // Send movement + jump input from main thread asynchronously.
        handle.send_urgent(PhysicsCommand::ApplyInput {
            actor,
            input: MovementInput {
                planar: crate::movement::AnalogMove {
                    side: 0.0,
                    forward: 1.0,
                },
                vertical: 0.0,
                jump: true,
                sprint: false,
                actions: 0,
            },
            context: MoveContext::default(),
        });

        let start = Instant::now();
        let snap = loop {
            let s = handle.latest_snapshot();
            if s.metrics.streaming.cells_streamed_in >= 1
                && let Some(a) = s.actor(actor)
                && (a.curr_local.w_axis.z.abs() > 0.01 || a.curr_local.w_axis.y > 0.06)
            {
                break s;
            }
            anyhow::ensure!(
                start.elapsed() < Duration::from_secs(5),
                "native lab-physics failed to stream cell and advance asynchronously"
            );
            thread::sleep(Duration::from_millis(2));
        };

        assert!(snap.metrics.async_mode);
        assert!(snap.metrics.streaming.native_solver);
        assert!(snap.spatial.is_some());
        let a = snap
            .actor(actor)
            .context("actor missing in PhysicsSnapshot")?;
        assert!((a.gravity_scale - 0.25).abs() < 1e-3);

        // Zero-restart floating-origin rebase while thread stays live!
        handle.send_urgent(PhysicsCommand::RebaseOrigin {
            new_origin: [1, 0],
            shift: Vec3::new(32.0, 0.0, 0.0),
        });
        let rb_start = Instant::now();
        loop {
            let s = handle.latest_snapshot();
            if s.metrics.streaming.rebases >= 1 {
                break;
            }
            anyhow::ensure!(
                rb_start.elapsed() < Duration::from_secs(5),
                "native lab-physics failed to rebase in-place"
            );
            thread::sleep(Duration::from_millis(2));
        }

        let synced = handle.shutdown()?;
        assert!(synced.tick() >= 2);
        match synced {
            PhysicsSyncState::Native { scene, .. } => {
                scene.sync_back_to_world(&mut world)?;
            }
            PhysicsSyncState::Legacy { .. } => anyhow::bail!("expected Native sync state"),
        }
        Ok(())
    }
}
