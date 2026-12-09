//! Dedicated Physics Thread (`lab-physics`) and wait-free snapshot/command bridge.
//!
//! Runs fixed-step physics and Mover domains asynchronously off the Main Thread,
//! exchanging commands via [`crate::sim::exchange::CommandBuffer`] and publishing
//! immutable [`PhysicsSnapshot`]s via [`crate::sim::exchange::SnapshotBroadcast`]
//! (`TripleBuffer` per subscriber — Main Thread and UAF Animation Workers).

use crate::{
    animation::SimLodConfig,
    movement::{
        MoveContext, MovementControls, MovementInput,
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

/// Authoritative state handed back to Main Thread across a synchronization barrier or shutdown.
pub struct PhysicsSyncState {
    pub world: Arc<World>,
    pub schedule: Schedule,
    pub movement: MovementControls,
    pub snapshot: Arc<PhysicsSnapshot>,
    pub tick: u64,
}

type WorldEditFn =
    Box<dyn FnOnce(&mut World, &mut Schedule, &mut MovementControls) -> Result<()> + Send>;

/// Commands sent asynchronously from Main Thread or UAF Workers into `lab-physics`.
pub enum PhysicsCommand {
    ApplyInput {
        actor: Id,
        input: MovementInput,
        context: MoveContext,
    },
    ApplyImpulse {
        body: Id,
        impulse: Vec3,
        world_point: Option<Vec3>,
    },
    SetSimLod(SimLodConfig),
    SetPaused(bool),
    SetTargetHz(f32),
    RebaseOrigin([i64; 2]),
    MutateWorld {
        edit: WorldEditFn,
        reply: Option<mpsc::SyncSender<Result<()>>>,
    },
    ReplaceWorld {
        world: Arc<World>,
        schedule: Box<Schedule>,
        movement: MovementControls,
        epoch: u64,
    },
    /// Return a cloned authoritative snapshot of the physics world/clocks without stopping the thread.
    SnapshotWorld {
        reply: mpsc::SyncSender<Arc<World>>,
    },
    /// Stop `lab-physics` and return ownership of `(World, Schedule, MovementControls)`.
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
    commands: CommandSender<PhysicsCommand>,
    wake: Arc<WakeSignal>,
    main_reader: TripleReader<Arc<PhysicsSnapshot>>,
    anim_reader: Option<TripleReader<Arc<PhysicsSnapshot>>>,
    paused: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl AsyncPhysicsHandle {
    /// Spawn the dedicated `lab-physics` OS thread owning `(world, schedule, movement)`.
    pub fn spawn(
        world: Arc<World>,
        schedule: Schedule,
        movement: MovementControls,
        tasks: Arc<ThreadPool>,
        epoch: u64,
        step_hz: f32,
    ) -> Result<Self> {
        let step_seconds = 1.0 / step_hz.clamp(15.0, 240.0);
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
                physics_thread_main(
                    world,
                    schedule,
                    movement,
                    tasks,
                    epoch,
                    step_hz.clamp(15.0, 240.0),
                    rx,
                    broadcast,
                    wake_thread,
                    paused_thread,
                );
            })
            .context("failed to spawn lab-physics thread")?;

        Ok(Self {
            commands: tx,
            wake,
            main_reader,
            anim_reader: Some(anim_reader),
            paused,
            join: Some(join),
        })
    }

    pub fn command_sender(&self) -> CommandSender<PhysicsCommand> {
        self.commands.clone()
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

    /// Execute a synchronized closure on the authoritative physics `(World, Schedule, MovementControls)`.
    pub fn mutate_sync(
        &self,
        edit: impl FnOnce(&mut World, &mut Schedule, &mut MovementControls) -> Result<()>
        + Send
        + 'static,
    ) -> Result<()> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_urgent(PhysicsCommand::MutateWorld {
            edit: Box::new(edit),
            reply: Some(tx),
        });
        rx.recv_timeout(Duration::from_secs(10))
            .context("lab-physics mutate_sync timed out")?
    }

    /// Fetch a consistent cloned `Arc<World>` snapshot from `lab-physics` (e.g. for Save / Inspect).
    pub fn snapshot_world(&self) -> Result<Arc<World>> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_urgent(PhysicsCommand::SnapshotWorld { reply: tx });
        rx.recv_timeout(Duration::from_secs(10))
            .context("lab-physics snapshot_world timed out")
    }

    /// Stop `lab-physics` cleanly and recover authoritative `(World, Schedule, MovementControls)`.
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

#[allow(clippy::too_many_arguments)]
fn physics_thread_main(
    mut world: Arc<World>,
    mut schedule: Schedule,
    mut movement: MovementControls,
    tasks: Arc<ThreadPool>,
    mut epoch: u64,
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
                PhysicsCommand::ApplyImpulse {
                    body,
                    impulse,
                    world_point,
                } => {
                    let _ =
                        Arc::make_mut(&mut world).apply_body_impulse(body, impulse, world_point);
                }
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
                PhysicsCommand::RebaseOrigin(origin) => {
                    let _ = Arc::make_mut(&mut world).rebase_regions(origin);
                }
                PhysicsCommand::MutateWorld { edit, reply } => {
                    let res = edit(Arc::make_mut(&mut world), &mut schedule, &mut movement);
                    if let Some(reply) = reply {
                        let _ = reply.send(res);
                    }
                }
                PhysicsCommand::ReplaceWorld {
                    world: next_world,
                    schedule: next_schedule,
                    movement: next_movement,
                    epoch: next_epoch,
                } => {
                    world = next_world;
                    schedule = *next_schedule;
                    movement = next_movement;
                    epoch = next_epoch;
                    tick = 0;
                    pose_cursor = world.entities.cursor();
                    latest_poses.clear();
                    last_step = Instant::now();
                }
                PhysicsCommand::SnapshotWorld { reply } => {
                    let _ = reply.send(world.clone());
                }
                PhysicsCommand::Shutdown { reply } => {
                    shutdown_reply = Some(reply);
                    break;
                }
            }
        }

        if let Some(reply) = shutdown_reply {
            let snap = broadcast.latest().clone();
            let _ = reply.send(PhysicsSyncState {
                world,
                schedule,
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
            if schedule.tick(&mut world, clamped_dt, &tasks).is_ok() {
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
    latest: &mut BTreeMap<Id, FixedPoseSnapshot>,
) {
    if let Some(edits) = world.entities.changes(cursor) {
        for pose in edits.poses() {
            if let Some(&first_joint) = pose.joints.first()
                && let Ok(layout) = PoseLayout::new(pose.joints.iter().copied())
            {
                latest.insert(
                    first_joint,
                    FixedPoseSnapshot {
                        actor: first_joint,
                        revision: pose.revision,
                        layout,
                        locals: Arc::from(pose.locals.as_slice()),
                    },
                );
            }
        }
    }
    *cursor = world.entities.cursor();
}

/// Extract an immutable [`PhysicsSnapshot`] from a committed `World` (used by both
/// `lab-physics` Async mode and deterministic Lockstep mode).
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

    let mut actors = Vec::new();
    for &id in world.entities.component_owners(CHARACTER_BODY) {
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
        let prev_local = world
            .substep_history
            .get(&id)
            .map_or(curr_local, |&(_, prev)| prev);
        let base_accel = Vec3::NEG_Y * body.gravity;
        let grav_sample = if let Some(col) = &collision {
            let parent_world = col.parent_world(id);
            let world_sole = parent_world.transform_point3(body.particle.position);
            sample_gravity_capsule(
                world,
                col,
                body.capsule,
                world_sole,
                base_accel,
                body.capsule.mask,
            )
        } else {
            crate::physics::GravitySample::baseline(base_accel)
        };
        let sensor_events = body
            .sensors
            .as_ref()
            .map(|s| s.events.clone())
            .unwrap_or_default();
        let snap = if let Some(res) = resolved {
            ActorKinematicSnapshot {
                id,
                step: res.step,
                prev_local,
                curr_local,
                velocity: res.velocity,
                gravity: res.gravity,
                gravity_scale: grav_sample.gravity_scale,
                gravity_volume: grav_sample.volume,
                support: res.support,
                support_velocity: res.support_velocity,
                blocking_normal: res.blocking_normal,
                surfaces: res.surfaces.clone(),
                grounded: res.support.is_some(),
                was_grounded: res.events.was_grounded,
                launched: res.events.launched,
                landed_at: res.events.landed_at,
                landing_eta: res.events.landing_eta,
                flight_time: body.flight_time,
                landing_impulse: body.landing_impulse,
                active_mode: body.mode.map(|m| m.key),
                sensor_events,
            }
        } else {
            ActorKinematicSnapshot {
                id,
                step: tick,
                prev_local,
                curr_local,
                velocity: body.particle.velocity(),
                gravity: grav_sample.acceleration,
                gravity_scale: grav_sample.gravity_scale,
                gravity_volume: grav_sample.volume,
                support: body.support,
                support_velocity: Vec3::ZERO,
                blocking_normal: None,
                surfaces: Arc::from([]),
                grounded: body.support.is_some(),
                was_grounded: body.support.is_some(),
                launched: false,
                landed_at: None,
                landing_eta: None,
                flight_time: body.flight_time,
                landing_impulse: body.landing_impulse,
                active_mode: body.mode.map(|m| m.key),
                sensor_events,
            }
        };
        actors.push(snap);
    }
    actors.sort_unstable_by_key(|a| a.id);

    let mut body_ids: Vec<Id> = Vec::new();
    body_ids.extend_from_slice(world.entities.component_owners(LINEAR_BODY));
    body_ids.extend_from_slice(world.entities.component_owners(SPRING));
    body_ids.extend_from_slice(world.entities.component_owners(TURNTABLE));
    body_ids.sort_unstable();
    body_ids.dedup();

    let mut bodies = Vec::with_capacity(body_ids.len());
    for id in body_ids {
        let Some(entity) = world.entities.get(&id) else {
            continue;
        };
        let curr_local = entity.local;
        let prev_local = world
            .substep_history
            .get(&id)
            .map_or(curr_local, |&(_, prev)| prev);
        let (velocity, base_accel) = match world.typed_component::<LinearBody>(id, LINEAR_BODY) {
            Ok(Some(lb)) => (lb.momentum / lb.mass.max(1e-6), lb.acceleration),
            _ => (Vec3::ZERO, Vec3::NEG_Y * 9.81),
        };
        let angular_velocity = match world.typed_component::<AngularBody>(id, ANGULAR_BODY) {
            Ok(Some(ab)) => {
                let (_, rot, _) = curr_local.to_scale_rotation_translation();
                ab.angular_velocity(rot)
            }
            _ => Vec3::ZERO,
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
        movement::character::control,
        physics::{BoxCollider, GravityVolume},
        scene::{Entity, MotionPolicy},
    };
    use glam::Mat4;
    use rayon::ThreadPoolBuilder;

    #[test]
    fn dedicated_physics_thread_steps_asynchronously_and_syncs_cleanly() -> Result<()> {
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
                surface: crate::physics::BoxSurface::Sensor,
                ..Default::default()
            },
        )?;
        world.set_gravity_volume(zone, GravityVolume::scaled(0.25))?;

        let actor = world.spawn(Entity {
            name: "hero".into(),
            local: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            ..Default::default()
        });
        world.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
        world.set_character_body(actor, CharacterBody::new(Vec3::ZERO))?;
        world.enable_character_control(actor, 4.0)?;

        let mut schedule = Schedule::default();
        let mut movement = MovementControls::default();
        movement.register(control::DRIVER)?;
        control::install(&world, &mut schedule, control::clock())?;

        let pool = Arc::new(ThreadPoolBuilder::new().num_threads(2).build()?);
        let mut handle =
            AsyncPhysicsHandle::spawn(Arc::new(world), schedule, movement, pool, 1, 120.0)?;

        // Wait until lab-physics settles the actor onto the floor.
        let settle_start = Instant::now();
        loop {
            let s = handle.latest_snapshot();
            if s.actor(actor).is_some_and(|a| a.grounded) {
                break;
            }
            anyhow::ensure!(
                settle_start.elapsed() < Duration::from_secs(5),
                "lab-physics failed to settle actor onto floor"
            );
            thread::sleep(Duration::from_millis(2));
        }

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
            if let Some(a) = s.actor(actor)
                && (a.curr_local.w_axis.z.abs() > 0.01 || a.curr_local.w_axis.y > 0.01)
            {
                break s;
            }
            anyhow::ensure!(
                start.elapsed() < Duration::from_secs(5),
                "lab-physics failed to advance asynchronously"
            );
            thread::sleep(Duration::from_millis(2));
        };

        assert!(snap.metrics.async_mode);
        let a = snap
            .actor(actor)
            .context("actor missing in PhysicsSnapshot")?;
        assert!(
            (a.gravity_scale - 0.25).abs() < 1e-3,
            "expected low-gravity volume 0.25g, got {}",
            a.gravity_scale
        );
        assert!(a.curr_local.w_axis.z.abs() > 0.01 || a.curr_local.w_axis.y > 0.01);

        let synced = handle.shutdown()?;
        assert!(synced.tick >= 2);
        Ok(())
    }
}
