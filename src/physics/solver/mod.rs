//! Dedicated Chaos-inspired physics solver data structures:
//! - [`soa`]: Structure-of-Arrays (SoA) static, dynamic rigid, terrain, gravity volume, turntable,
//!   and spring particle containers with O(1) swap-remove, sleep tracking, and warm-start contact cache.
//! - [`spatial`]: Two-tier cell-partitioned spatial acceleration (`PartitionedSpatialSnapshot` &
//!   `PhysicsStorage`) supporting incremental per-cell World Partition streaming with structural sharing.
//! - [`streaming`]: Self-contained zero-`World` streaming payloads and solver telemetry.

pub mod soa;
pub mod spatial;
pub mod streaming;

pub use soa::{
    DynamicRigidSoA, GravityVolumeSoA, SLEEP_CONFIRM_FRAMES, SpringSoA, StaticBoxSoA,
    TerrainTileSoA, TurntableSoA, WarmContactCache, WarmContactEntry,
};
pub use spatial::{
    DynamicBoxEntry, DynamicCapsuleEntry, DynamicSpatialBucket, PartitionedSpatialSnapshot,
    PhysicsStorage, StaticBoxEntry, StaticCellBucket, TerrainEntry, VolumeEntry,
};
pub use streaming::{
    CELL_SIZE, CellCoord, DynamicRigidDesc, GravityVolumeDesc, PhysicsCellPayload,
    PhysicsStreamingMetrics, RigidControlDesc, SpringDesc, StaticBoxDesc, TerrainTileDesc,
    TurntableDesc, cell_of_point,
};
