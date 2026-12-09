//! Immutable cross-thread physics snapshot published by the dedicated physics thread
//! (`lab-physics`) and consumed wait-free by the Main Thread, UAF Animation Workers,
//! and `SceneExtractor`.

use crate::{
    physics::{
        CollisionWorld, CrowdSnapshot, PartitionedSpatialSnapshot, PhysicsBackend,
        PhysicsStreamingMetrics, SensorEvent, SupportFace,
    },
    scene::{Id, PoseLayout},
};
use glam::{Mat4, Quat, Vec3};
use std::{sync::Arc, time::Instant};

/// Simulation resource key for the latest immutable [`PhysicsSnapshot`] inside `World`.
pub const PHYSICS_SNAPSHOT: &str = "engine.physics.snapshot";

/// Telemetry reported by the physics thread / runtime each tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicsThreadMetrics {
    /// Execution time of the last physics fixed step (microseconds).
    pub step_us: u64,
    /// Measured physics step frequency (Hz).
    pub actual_hz: f32,
    /// Fixed substeps executed in the latest frame/wakeup.
    pub substeps_last_wakeup: u32,
    /// Monotonic count of total physics substeps executed in this world epoch.
    pub total_substeps: u64,
    /// Commands drained from the Main/Anim command buffer on the last wakeup.
    pub commands_drained: u32,
    /// True when running asynchronously on the dedicated `lab-physics` thread.
    pub async_mode: bool,
    /// Dedicated Chaos-style SoA + cell-partitioned streaming telemetry.
    pub streaming: PhysicsStreamingMetrics,
}

/// Read-only kinematic & contact snapshot for one simulated character actor.
///
/// Placed in `physics` (L2) so `animation` (L2) and `render` (L2) can consume it directly
/// without introducing any upward dependency on `movement` or `engine`.
#[derive(Clone, Debug)]
pub struct ActorKinematicSnapshot {
    pub id: Id,
    pub step: u64,
    pub prev_local: Mat4,
    pub curr_local: Mat4,
    pub velocity: Vec3,
    pub gravity: Vec3,
    pub gravity_scale: f32,
    pub gravity_volume: Option<Id>,
    pub support: Option<Id>,
    pub support_velocity: Vec3,
    pub blocking_normal: Option<Vec3>,
    pub surfaces: Arc<[SupportFace]>,
    pub grounded: bool,
    pub was_grounded: bool,
    pub launched: bool,
    pub landed_at: Option<Vec3>,
    pub landing_eta: Option<f32>,
    pub flight_time: f32,
    pub landing_impulse: f32,
    pub active_mode: Option<u32>,
    pub sensor_events: Vec<SensorEvent>,
}

/// Read-only kinematic snapshot for a simulated rigid body, spring plate, or moving platform.
#[derive(Clone, Copy, Debug)]
pub struct RigidBodySnapshot {
    pub id: Id,
    pub prev_local: Mat4,
    pub curr_local: Mat4,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub gravity_scale: f32,
}

/// Skeletal joint pose batch published from a fixed simulation step on `lab-physics`
/// so `SceneExtractor` can update skin palettes directly without cloning `World`.
#[derive(Clone)]
pub struct FixedPoseSnapshot {
    pub actor: Id,
    pub revision: u64,
    pub layout: PoseLayout,
    pub locals: Arc<[Mat4]>,
}

/// Complete immutable snapshot exchanged via [`crate::sim::exchange::TripleBuffer`].
#[derive(Clone)]
pub struct PhysicsSnapshot {
    pub epoch: u64,
    pub tick: u64,
    pub sim_time: f64,
    pub step_seconds: f32,
    pub captured_at: Instant,
    pub collision: Option<Arc<CollisionWorld>>,
    /// Dedicated Chaos-style two-tier cell-partitioned spatial acceleration snapshot
    /// (structurally shared via `Arc<StaticCellBucket>` — zero global static copies).
    pub spatial: Option<Arc<PartitionedSpatialSnapshot>>,
    pub crowd: Option<Arc<CrowdSnapshot>>,
    /// Sorted by `id` for O(log N) binary search.
    pub actors: Arc<[ActorKinematicSnapshot]>,
    /// Sorted by `id` for O(log N) binary search.
    pub bodies: Arc<[RigidBodySnapshot]>,
    /// Fixed-step skeletal poses produced inside `Schedule` (e.g., legacy contact actors).
    pub fixed_poses: Arc<[FixedPoseSnapshot]>,
    pub metrics: PhysicsThreadMetrics,
}

impl Default for PhysicsSnapshot {
    fn default() -> Self {
        Self {
            epoch: 0,
            tick: 0,
            sim_time: 0.0,
            step_seconds: 1.0 / 60.0,
            captured_at: Instant::now(),
            collision: None,
            spatial: None,
            crowd: None,
            actors: Arc::from([]),
            bodies: Arc::from([]),
            fixed_poses: Arc::from([]),
            metrics: PhysicsThreadMetrics::default(),
        }
    }
}

impl PhysicsSnapshot {
    /// Look up one character actor snapshot in O(log N) time.
    pub fn actor(&self, id: Id) -> Option<&ActorKinematicSnapshot> {
        self.actors
            .binary_search_by_key(&id, |a| a.id)
            .ok()
            .map(|idx| &self.actors[idx])
    }

    /// Look up one rigid body / platform snapshot in O(log N) time.
    pub fn body(&self, id: Id) -> Option<&RigidBodySnapshot> {
        self.bodies
            .binary_search_by_key(&id, |b| b.id)
            .ok()
            .map(|idx| &self.bodies[idx])
    }

    /// Compute smooth `[0, 1]` render interpolation fraction from wall-clock elapsed time
    /// since this snapshot was published by `lab-physics`.
    pub fn interpolation_alpha(&self, now: Instant) -> f32 {
        if self.step_seconds <= 1e-6 {
            return 1.0;
        }
        let elapsed = now
            .saturating_duration_since(self.captured_at)
            .as_secs_f32();
        (elapsed / self.step_seconds).clamp(0.0, 1.0)
    }

    /// Look up the active collision query backend (prefers the Chaos-style partitioned spatial
    /// snapshot, falling back to legacy `CollisionWorld` in Lockstep/legacy scenes).
    pub fn backend(&self) -> Option<&dyn PhysicsBackend> {
        if let Some(spatial) = self.spatial.as_deref() {
            Some(spatial)
        } else {
            self.collision.as_deref().map(|c| c as &dyn PhysicsBackend)
        }
    }

    /// Look up the latest world-space position of any simulated actor or rigid body in O(log N).
    pub fn world_position(&self, id: Id) -> Option<Vec3> {
        if let Some(a) = self.actor(id) {
            return Some(a.curr_local.w_axis.truncate());
        }
        if let Some(b) = self.body(id) {
            return Some(b.curr_local.w_axis.truncate());
        }
        None
    }

    /// Look up the interpolated local transform for an entity covered by this snapshot.
    pub fn interpolated_local(&self, id: Id, alpha: f32) -> Option<Mat4> {
        if let Some(a) = self.actor(id) {
            return Some(interpolate_mat4(a.prev_local, a.curr_local, alpha));
        }
        if let Some(b) = self.body(id) {
            return Some(interpolate_mat4(b.prev_local, b.curr_local, alpha));
        }
        None
    }
}

/// Shortest-arc TRS interpolation between two affine local transforms.
pub fn interpolate_mat4(prev: Mat4, curr: Mat4, alpha: f32) -> Mat4 {
    let t = alpha.clamp(0.0, 1.0);
    if t >= 1.0 - 1e-5 {
        return curr;
    }
    if t <= 1e-5 {
        return prev;
    }
    let (ps, pr, pt) = prev.to_scale_rotation_translation();
    let (cs, mut cr, ct) = curr.to_scale_rotation_translation();
    if pr.dot(cr) < 0.0 {
        cr = Quat::from_xyzw(-cr.x, -cr.y, -cr.z, -cr.w);
    }
    Mat4::from_scale_rotation_translation(ps.lerp(cs, t), pr.slerp(cr, t), pt.lerp(ct, t))
}
