//! Off-Main-Thread UAF (`AnimNext`) Worker Evaluation Runtime & Direct-to-Extract Pose Buffer.
//!
//! Decouples character pose-graph evaluation, Motion Warping, Foot/Hand IK, and physical limbs
//! completely off the Main Thread:
//! - Main Thread submits an O(1) immutable `UafEvalFrame` (`Arc<PhysicsSnapshot>` + `SimLodConfig`)
//!   and never blocks on pose evaluation.
//! - `lab-task-*` Rayon worker threads evaluate all registered [`UafActorEvaluator`]s in parallel
//!   reading only immutable [`PhysicsSnapshot`] data (zero `&World` lock).
//! - Results publish into a wait-free, zero-`unsafe` [`TripleBuffer<Arc<PoseOutputBatch>>`]
//!   consumed directly by `SceneExtractor` without mutating hundreds of skeletal `Entity` rows
//!   on the Main Thread.

use crate::{
    animation::{
        FootAnchor, FootPlacement, FootPlacementConfig, HumanoidRig, MoverDataInterface,
        PhysicalLimbs, RigPose, SimLod, SimLodConfig, ik,
    },
    physics::{ActorKinematicSnapshot, CollisionWorld, PhysicsBackend, PhysicsSnapshot},
    scene::{Id, PoseLayout},
    sim::exchange::{TripleReader, TripleWriter, triple_buffer},
};
use anyhow::Result;
use glam::{Mat4, Vec3};
use rayon::{ThreadPool, prelude::*};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

/// Optional root-motion / warp feedback emitted by a UAF evaluator for Mover/Physics consumption.
#[derive(Clone, Debug)]
pub struct RootMotionFeedback {
    pub actor: Id,
    pub desired_local: Mat4,
    pub desired_velocity: Vec3,
    pub active_mode: Option<u32>,
    pub warp_target: Option<String>,
    pub warp_progress: f32,
    pub hand_contact: Option<Vec3>,
}

/// Evaluated skeletal pose for one actor ready for Direct-to-Extract rendering.
#[derive(Clone)]
pub struct ActorPoseOutput {
    pub actor: Id,
    pub revision: u64,
    pub layout: PoseLayout,
    pub locals: Arc<[Mat4]>,
    pub root_feedback: Option<RootMotionFeedback>,
    pub sim_lod: SimLod,
    pub eval_us: u64,
}

/// Immutable batch of evaluated UAF poses published via [`TripleBuffer`] straight to `SceneExtractor`.
#[derive(Clone, Default)]
pub struct PoseOutputBatch {
    pub epoch: u64,
    pub revision: u64,
    pub physics_tick: u64,
    /// Sorted by `actor` ID for deterministic ordering.
    pub poses: Arc<[ActorPoseOutput]>,
    pub worker_total_us: u64,
    pub actors_evaluated: usize,
}

/// Real-time performance metrics separating Main Thread submit cost from Worker evaluation cost.
#[derive(Clone, Copy, Debug, Default)]
pub struct UafAsyncMetrics {
    pub main_submit_us: u64,
    pub worker_eval_us: u64,
    pub actors_evaluated: usize,
    pub completed_batches: u64,
    pub skipped_kicks: u64,
}

/// Read-only per-frame context handed to each [`UafActorEvaluator`] on worker threads.
pub struct UafEvalContext<'a> {
    pub snapshot: &'a PhysicsSnapshot,
    pub sim_lod: SimLodConfig,
    pub dt: f32,
    pub revision: u64,
}

impl<'a> UafEvalContext<'a> {
    pub fn actor_physics(&self, id: Id) -> Option<&'a ActorKinematicSnapshot> {
        self.snapshot.actor(id)
    }

    pub fn collision(&self) -> Option<&'a CollisionWorld> {
        self.snapshot.collision.as_deref()
    }

    /// Unified read-only collision query backend (prefers the partitioned spatial acceleration
    /// snapshot from the dedicated Chaos-style solver, falling back to legacy `CollisionWorld`).
    pub fn backend(&self) -> Option<&'a dyn PhysicsBackend> {
        self.snapshot.backend()
    }
}

/// Pluggable thread-safe UAF actor evaluator executed in parallel on worker threads.
pub trait UafActorEvaluator: Send + Sync {
    fn actor_id(&self) -> Id;
    fn evaluate(&mut self, ctx: &UafEvalContext<'_>) -> Result<ActorPoseOutput>;
}

/// Built-in core humanoid procedural hooks (`FootPlacement`, `HandIk`, `PhysicalLimbs`)
/// so any core [`HumanoidRig`] UAF actor can execute full contact IK without depending on `experiments/`.
pub struct CoreHumanoidHooks<'a> {
    pub rig: &'a HumanoidRig,
    pub mover: &'a MoverDataInterface,
    pub foot_config: FootPlacementConfig,
    pub feet: &'a mut [FootAnchor; 2],
    pub pelvis_offset: &'a mut f32,
    pub foot_ik_enabled: bool,
    pub hand_target: Option<Vec3>,
    pub hand_reach: &'a mut f32,
    pub hand_active: bool,
    pub limbs: Option<&'a mut PhysicalLimbs>,
    pub collision: Option<&'a dyn PhysicsBackend>,
}

impl crate::animation::runtime::UafProceduralHooks for CoreHumanoidHooks<'_> {
    fn run_physical_limbs(&mut self, pose: &mut RigPose<'_>, dt: f32) -> Result<()> {
        let Some(limbs) = self.limbs.as_deref_mut() else {
            return Ok(());
        };
        if limbs.weight <= 0.0 {
            return Ok(());
        }
        let boxes = self
            .collision
            .map(|c| {
                let pos = pose.position(0);
                c.nearby_solid_boxes(pos, 1.5)
            })
            .unwrap_or_default();
        limbs.apply(
            self.rig,
            pose,
            self.mover.gravity,
            &self.mover.surfaces,
            &boxes,
            dt,
        )
    }

    fn run_foot_placement(&mut self, pose: &mut RigPose<'_>, dt: f32) {
        let mut state = FootPlacement {
            feet: self.feet,
            pelvis: self.pelvis_offset,
            enabled: self.foot_ik_enabled,
            config: self.foot_config,
        };
        let _ = ik::place_feet(self.rig, &mut state, pose, self.mover, dt);
    }

    fn run_hand_ik(&mut self, pose: &mut RigPose<'_>, dt: f32) {
        if let Some(target) = self.hand_target {
            ik::reach_hand(
                self.rig,
                self.hand_reach,
                pose,
                target,
                self.hand_active,
                dt,
            );
        }
    }
}

struct WorkerState {
    evaluators: Vec<Box<dyn UafActorEvaluator>>,
    writer: TripleWriter<Arc<PoseOutputBatch>>,
    next_revision: u64,
}

/// Off-Main-Thread UAF execution coordinator owned by `Engine`.
///
/// Main Thread interacts solely through O(1) atomic flags and a wait-free [`TripleReader`].
pub struct UafAsyncRuntime {
    state: Arc<Mutex<WorkerState>>,
    reader: TripleReader<Arc<PoseOutputBatch>>,
    in_flight: Arc<AtomicBool>,
    main_submit_us: AtomicU64,
    worker_eval_us: Arc<AtomicU64>,
    actors_evaluated: Arc<AtomicU64>,
    completed_batches: Arc<AtomicU64>,
    skipped_kicks: AtomicU64,
    last_kicked_tick: u64,
}

impl UafAsyncRuntime {
    pub fn new() -> Self {
        let (writer, reader) = triple_buffer(Arc::new(PoseOutputBatch::default()));
        Self {
            state: Arc::new(Mutex::new(WorkerState {
                evaluators: Vec::new(),
                writer,
                next_revision: 1,
            })),
            reader,
            in_flight: Arc::new(AtomicBool::new(false)),
            main_submit_us: AtomicU64::new(0),
            worker_eval_us: Arc::new(AtomicU64::new(0)),
            actors_evaluated: Arc::new(AtomicU64::new(0)),
            completed_batches: Arc::new(AtomicU64::new(0)),
            skipped_kicks: AtomicU64::new(0),
            last_kicked_tick: 0,
        }
    }

    /// Replace the registered UAF evaluators (must be called when no async batch is in flight,
    /// or blocks briefly until the active worker finishes).
    pub fn set_evaluators(&mut self, evaluators: Vec<Box<dyn UafActorEvaluator>>) {
        self.wait_idle();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.evaluators = evaluators;
        self.last_kicked_tick = 0;
    }

    pub fn has_evaluators(&self) -> bool {
        if self.in_flight.load(Ordering::Acquire) {
            return true;
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        !st.evaluators.is_empty()
    }

    /// Wait until any in-flight Rayon evaluation finishes (used on shutdown/reconfigure/Lockstep).
    pub fn wait_idle(&self) {
        while self.in_flight.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }

    /// Non-blocking Main Thread submission: launches parallel UAF evaluation on `pool`
    /// if a newer physics snapshot arrived and workers are idle. Returns immediately (~1–5 µs).
    pub fn kick_async(
        &mut self,
        snapshot: Arc<PhysicsSnapshot>,
        sim_lod: SimLodConfig,
        dt: f32,
        pool: &ThreadPool,
    ) -> bool {
        let submit_start = Instant::now();
        if snapshot.tick > 0 && snapshot.tick == self.last_kicked_tick {
            self.main_submit_us
                .store(submit_start.elapsed().as_micros() as u64, Ordering::Relaxed);
            return false;
        }
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.skipped_kicks.fetch_add(1, Ordering::Relaxed);
            self.main_submit_us
                .store(submit_start.elapsed().as_micros() as u64, Ordering::Relaxed);
            return false;
        }
        self.last_kicked_tick = snapshot.tick;

        let state = self.state.clone();
        let in_flight = self.in_flight.clone();
        let worker_us_stat = self.worker_eval_us.clone();
        let actors_stat = self.actors_evaluated.clone();
        let batches_stat = self.completed_batches.clone();

        pool.spawn(move || {
            evaluate_batch_locked(
                &state,
                &snapshot,
                sim_lod,
                dt,
                &worker_us_stat,
                &actors_stat,
                &batches_stat,
            );
            in_flight.store(false, Ordering::Release);
        });

        self.main_submit_us
            .store(submit_start.elapsed().as_micros() as u64, Ordering::Relaxed);
        true
    }

    /// Deterministic synchronous evaluation (runs parallel inside `pool.install`) for Lockstep mode.
    pub fn evaluate_sync(
        &mut self,
        snapshot: &PhysicsSnapshot,
        sim_lod: SimLodConfig,
        dt: f32,
        pool: &ThreadPool,
    ) -> Arc<PoseOutputBatch> {
        self.wait_idle();
        let submit_start = Instant::now();
        let state = &self.state;
        let worker_us_stat = &self.worker_eval_us;
        let actors_stat = &self.actors_evaluated;
        let batches_stat = &self.completed_batches;
        pool.install(|| {
            evaluate_batch_locked(
                state,
                snapshot,
                sim_lod,
                dt,
                worker_us_stat,
                actors_stat,
                batches_stat,
            );
        });
        self.last_kicked_tick = snapshot.tick;
        self.main_submit_us
            .store(submit_start.elapsed().as_micros() as u64, Ordering::Relaxed);
        self.latest_batch()
    }

    /// Wait-free O(1) read of the latest completed [`PoseOutputBatch`].
    pub fn latest_batch(&mut self) -> Arc<PoseOutputBatch> {
        self.reader.read_cloned()
    }

    pub fn metrics(&self) -> UafAsyncMetrics {
        UafAsyncMetrics {
            main_submit_us: self.main_submit_us.load(Ordering::Relaxed),
            worker_eval_us: self.worker_eval_us.load(Ordering::Relaxed),
            actors_evaluated: self.actors_evaluated.load(Ordering::Relaxed) as usize,
            completed_batches: self.completed_batches.load(Ordering::Relaxed),
            skipped_kicks: self.skipped_kicks.load(Ordering::Relaxed),
        }
    }
}

impl Default for UafAsyncRuntime {
    fn default() -> Self {
        Self::new()
    }
}

fn evaluate_batch_locked(
    state: &Mutex<WorkerState>,
    snapshot: &PhysicsSnapshot,
    sim_lod: SimLodConfig,
    dt: f32,
    worker_us_stat: &AtomicU64,
    actors_stat: &AtomicU64,
    batches_stat: &AtomicU64,
) {
    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
    if st.evaluators.is_empty() {
        return;
    }
    let start = Instant::now();
    let rev = st.next_revision;
    st.next_revision = st.next_revision.saturating_add(1);
    let ctx = UafEvalContext {
        snapshot,
        sim_lod,
        dt,
        revision: rev,
    };

    let mut poses: Vec<ActorPoseOutput> = st
        .evaluators
        .par_iter_mut()
        .filter_map(|eval| eval.evaluate(&ctx).ok())
        .collect();
    poses.sort_unstable_by_key(|p| p.actor);

    let elapsed_us = start.elapsed().as_micros() as u64;
    let count = poses.len();
    let batch = Arc::new(PoseOutputBatch {
        epoch: snapshot.epoch,
        revision: rev,
        physics_tick: snapshot.tick,
        poses: Arc::from(poses),
        worker_total_us: elapsed_us,
        actors_evaluated: count,
    });
    st.writer.write(batch);
    worker_us_stat.store(elapsed_us, Ordering::Relaxed);
    actors_stat.store(count as u64, Ordering::Relaxed);
    batches_stat.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::ThreadPoolBuilder;

    struct DummyActor {
        id: Id,
        layout: PoseLayout,
    }

    impl UafActorEvaluator for DummyActor {
        fn actor_id(&self) -> Id {
            self.id
        }

        fn evaluate(&mut self, ctx: &UafEvalContext<'_>) -> Result<ActorPoseOutput> {
            let locals: Vec<Mat4> = self
                .layout
                .joints()
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    Mat4::from_translation(Vec3::new(
                        0.0,
                        (ctx.revision as f32) * 0.01 + i as f32,
                        0.0,
                    ))
                })
                .collect();
            Ok(ActorPoseOutput {
                actor: self.id,
                revision: ctx.revision,
                layout: self.layout.clone(),
                locals: Arc::from(locals),
                root_feedback: None,
                sim_lod: SimLod::Full,
                eval_us: 1,
            })
        }
    }

    #[test]
    fn uaf_async_runtime_evaluates_64_actors_off_main_thread_and_publishes_via_triple_buffer()
    -> Result<()> {
        let pool = ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut runtime = UafAsyncRuntime::new();
        let evaluators: Vec<Box<dyn UafActorEvaluator>> = (1..=64u64)
            .map(|i| {
                let layout = PoseLayout::new([i * 100 + 1, i * 100 + 2, i * 100 + 3]).unwrap();
                Box::new(DummyActor { id: i, layout }) as Box<dyn UafActorEvaluator>
            })
            .collect();
        runtime.set_evaluators(evaluators);

        let snap = Arc::new(PhysicsSnapshot {
            epoch: 1,
            tick: 1,
            ..Default::default()
        });
        assert!(runtime.kick_async(snap, SimLodConfig::default(), 1.0 / 60.0, &pool));
        runtime.wait_idle();

        let batch = runtime.latest_batch();
        assert_eq!(batch.actors_evaluated, 64);
        assert_eq!(batch.poses.len(), 64);
        assert_eq!(batch.poses[0].actor, 1);
        assert_eq!(batch.poses[63].actor, 64);
        assert_eq!(runtime.metrics().completed_batches, 1);
        Ok(())
    }
}
