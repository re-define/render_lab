//! World Partition cell streaming payloads and telemetry for the dedicated Chaos-style
//! physics solver world (`PhysicsStorage` / `PhysicsScene`).
//!
//! All payload descriptors are plain self-contained data (`Send + Sync`, zero references to
//! `crate::scene::World` or render/asset types) so the Game/Main Thread can marshal streamed
//! cells and incremental edits asynchronously onto `lab-physics` over lock-free buffers.

use crate::{
    physics::{AngularBody, BoxCollider, Capsule, GravityVolume, HeightField, Spring},
    scene::{Id, regions::CELL},
};
use glam::{Mat4, Quat, Vec3};

/// Integer `[cx, cz]` streaming cell coordinate aligned to [`crate::scene::regions::CELL`] (32 m).
pub type CellCoord = [i64; 2];

/// Side length of one physics spatial partition cell in metres (matches `scene::regions::CELL`).
pub const CELL_SIZE: f32 = CELL;

/// Convert a world-space point (relative to `region_origin`) into its integer `[cx, cz]` cell.
#[inline]
pub fn cell_of_point(origin: CellCoord, world_pos: Vec3) -> CellCoord {
    [
        origin[0] + (world_pos.x / CELL_SIZE).floor() as i64,
        origin[1] + (world_pos.z / CELL_SIZE).floor() as i64,
    ]
}

/// Telemetry emitted by the dedicated physics solver world each tick for HUD, console, and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhysicsStreamingMetrics {
    /// Active static spatial cells currently loaded in `PartitionedSpatialIndex`.
    pub resident_cells: u32,
    /// Static/platform/anchor box colliders stored in `StaticBoxSoA`.
    pub static_boxes: u32,
    /// Large static box colliders (> 1.5 cells wide) stored in the oversized bucket.
    pub oversized_boxes: u32,
    /// Resident heightfield terrain tiles in `TerrainTileSoA`.
    pub terrain_tiles: u32,
    /// Resident spatial gravity volumes in `GravityVolumeSoA`.
    pub gravity_volumes: u32,
    /// Kinematic turntables in `TurntableSoA`.
    pub turntables: u32,
    /// Spring plates in `SpringSoA`.
    pub springs: u32,
    /// Dynamic rigid bodies in `DynamicRigidSoA`.
    pub dynamic_bodies: u32,
    /// Dynamic rigid bodies currently asleep (zero solver/integration cost until woken).
    pub sleeping_bodies: u32,
    /// Active character movers in `CharacterSoA`.
    pub characters: u32,
    /// Cumulative count of streaming cells added since world epoch start.
    pub cells_streamed_in: u64,
    /// Cumulative count of streaming cells evicted since world epoch start.
    pub cells_streamed_out: u64,
    /// Cumulative count of individual per-cell static BVH rebuilds (incremental, not global).
    pub dirty_cell_rebuilds: u64,
    /// Cumulative count of dynamic spatial acceleration updates.
    pub dynamic_refits: u64,
    /// Cumulative count of zero-restart floating-origin rebases performed on `lab-physics`.
    pub rebases: u64,
    /// True when `lab-physics` is executing on the dedicated SoA `PhysicsScene` (zero `World`).
    pub native_solver: bool,
}

/// Self-contained descriptor for one static / platform / anchor box collider streamed into physics.
#[derive(Clone, Debug)]
pub struct StaticBoxDesc {
    pub id: Id,
    pub cell: CellCoord,
    pub local: Mat4,
    pub world: Mat4,
    pub collider: BoxCollider,
    pub active: bool,
}

/// Self-contained descriptor for one streamed terrain heightfield tile (`Arc<[f32]>` zero-copy).
#[derive(Clone, Debug)]
pub struct TerrainTileDesc {
    pub id: Id,
    pub cell: CellCoord,
    pub world: Mat4,
    pub field: HeightField,
    pub active: bool,
}

/// Self-contained descriptor for one streamed spatial gravity volume (`BoxSurface::Sensor`).
#[derive(Clone, Debug)]
pub struct GravityVolumeDesc {
    pub id: Id,
    pub cell: CellCoord,
    pub world: Mat4,
    pub collider: BoxCollider,
    pub volume: GravityVolume,
    pub active: bool,
}

/// Self-contained descriptor for a kinematic turntable platform.
#[derive(Clone, Debug)]
pub struct TurntableDesc {
    pub id: Id,
    pub cell: CellCoord,
    pub local: Mat4,
    pub parent_world: Mat4,
    pub rate: f32,
    pub collider: Option<BoxCollider>,
    pub active: bool,
}

/// Self-contained descriptor for a spring-loaded platform.
#[derive(Clone, Debug)]
pub struct SpringDesc {
    pub id: Id,
    pub cell: CellCoord,
    pub local: Mat4,
    pub parent_world: Mat4,
    pub spring: Spring,
    pub collider: Option<BoxCollider>,
    pub active: bool,
}

/// POD mirror of player/AI traction parameters for a dynamic rigid body (keeps `physics` cycle-free).
#[derive(Clone, Copy, Debug)]
pub struct RigidControlDesc {
    pub speed: f32,
    pub max_acceleration: f32,
    pub air_control: f32,
    pub engaged: bool,
}

/// Self-contained descriptor for a simulated dynamic rigid body streamed into `DynamicRigidSoA`.
#[derive(Clone, Debug)]
pub struct DynamicRigidDesc {
    pub id: Id,
    pub cell: CellCoord,
    pub position: Vec3,
    pub orientation: Quat,
    pub scale: Vec3,
    pub parent_world: Mat4,
    pub mass: f32,
    pub velocity: Vec3,
    pub target_velocity: Vec3,
    pub acceleration: Vec3,
    pub restitution: f32,
    pub support: Option<Id>,
    pub angular: Option<AngularBody>,
    pub collider: Option<BoxCollider>,
    pub capsule: Option<Capsule>,
    pub control: Option<RigidControlDesc>,
    pub active: bool,
    pub contact_ready: bool,
}

/// Batch of physics-only bodies belonging to a streamed World Partition cell or incremental edit.
#[derive(Clone, Debug, Default)]
pub struct PhysicsCellPayload {
    pub cell: CellCoord,
    pub static_boxes: Vec<StaticBoxDesc>,
    pub terrains: Vec<TerrainTileDesc>,
    pub gravity_volumes: Vec<GravityVolumeDesc>,
    pub turntables: Vec<TurntableDesc>,
    pub springs: Vec<SpringDesc>,
    pub dynamic_bodies: Vec<DynamicRigidDesc>,
}

impl PhysicsCellPayload {
    pub fn new(cell: CellCoord) -> Self {
        Self {
            cell,
            ..Default::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.static_boxes.is_empty()
            && self.terrains.is_empty()
            && self.gravity_volumes.is_empty()
            && self.turntables.is_empty()
            && self.springs.is_empty()
            && self.dynamic_bodies.is_empty()
    }
}
