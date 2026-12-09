//! Two-tier Chaos-style cell-partitioned spatial acceleration (`ISpatialAccelerationCollection`):
//!
//! - **Tier 1A (`cell_buckets`)**: Immutable per-cell static BVHs (`Arc<StaticCellBucket>`) indexed
//!   by `[i64; 2]` 32 m World Partition cells. Streaming a cell in or out builds/drops ONLY that
//!   cell's local BVH (`O(k log k)`) while all other resident cells are structurally shared via
//!   `Arc` pointer bumps (zero global BVH rebuilds).
//! - **Tier 1B (`oversized_bucket`)**: Large static geometry (> 1.5 cells wide, e.g. arena floors)
//!   stored separately so huge slabs do not duplicate across dozens of cells (`FChaosLargeObjects`).
//! - **Tier 2 (`dynamic_bucket`)**: Compact BVH covering ONLY moving bodies (dynamic rigid boxes,
//!   kinematic turntables, spring plates, and character/rigid capsules), refreshed per substep
//!   without ever touching the static world cells.

use super::{
    soa::{
        DynamicRigidSoA, GravityVolumeSoA, SpringSoA, StaticBoxSoA, TerrainTileSoA, TurntableSoA,
    },
    streaming::{CellCoord, PhysicsCellPayload, PhysicsStreamingMetrics},
};
use crate::{
    physics::{
        Bounds, BoxCollider, BoxSurface, Capsule, ColliderCandidate, GravitySample, GravityVolume,
        HeightField, Hit, PhysicsBackend, QueryFilter, SupportFace,
        collision::BoxIndex,
        depenetrate_capsule, heightfield, sweep_capsule,
        world::queries::{
            capsule_bounds, capsule_capsule_contact, ray, ray_capsule, surface_point,
        },
    },
    scene::Id,
};
use glam::{Mat4, Vec3};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

/// One static box entry baked into an immutable [`StaticCellBucket`].
#[derive(Clone, Copy)]
pub struct StaticBoxEntry {
    pub id: Id,
    pub world: Mat4,
    pub collider: BoxCollider,
    pub bounds: Bounds,
    pub face: Option<SupportFace>,
}

/// One terrain heightfield tile baked into a [`StaticCellBucket`].
#[derive(Clone)]
pub struct TerrainEntry {
    pub id: Id,
    pub world: Mat4,
    pub field: HeightField,
    pub world_bounds: Bounds,
}

/// One gravity volume baked into a [`StaticCellBucket`].
#[derive(Clone, Copy)]
pub struct VolumeEntry {
    pub id: Id,
    pub world: Mat4,
    pub inverse: Mat4,
    pub collider: BoxCollider,
    pub bounds: Bounds,
    pub volume: GravityVolume,
}

/// Immutable per-cell static spatial acceleration bucket shared structurally across snapshots.
pub struct StaticCellBucket {
    pub cell: CellCoord,
    pub bounds: Bounds,
    pub boxes: Vec<StaticBoxEntry>,
    pub(crate) box_bvh: BoxIndex,
    pub terrains: Vec<TerrainEntry>,
    pub(crate) terrain_bvh: BoxIndex,
    pub volumes: Vec<VolumeEntry>,
}

impl StaticCellBucket {
    pub fn empty(cell: CellCoord) -> Arc<Self> {
        Arc::new(Self {
            cell,
            bounds: Bounds {
                lo: Vec3::ZERO,
                hi: Vec3::ZERO,
            },
            boxes: Vec::new(),
            box_bvh: BoxIndex::default(),
            terrains: Vec::new(),
            terrain_bvh: BoxIndex::default(),
            volumes: Vec::new(),
        })
    }

    pub fn build(
        cell: CellCoord,
        boxes: Vec<StaticBoxEntry>,
        terrains: Vec<TerrainEntry>,
        volumes: Vec<VolumeEntry>,
    ) -> Option<Arc<Self>> {
        if boxes.is_empty() && terrains.is_empty() && volumes.is_empty() {
            return None;
        }
        let box_bounds: Vec<Bounds> = boxes.iter().map(|b| b.bounds).collect();
        let terrain_bounds: Vec<Bounds> = terrains.iter().map(|t| t.world_bounds).collect();
        let box_bvh = BoxIndex::build(&box_bounds);
        let terrain_bvh = BoxIndex::build(&terrain_bounds);

        let mut total_bounds: Option<Bounds> = None;
        for b in box_bounds
            .iter()
            .copied()
            .chain(terrain_bounds.iter().copied())
            .chain(volumes.iter().map(|v| v.bounds))
        {
            total_bounds = Some(match total_bounds {
                Some(acc) => acc.union(b),
                None => b,
            });
        }
        let bounds = total_bounds.unwrap_or(Bounds {
            lo: Vec3::ZERO,
            hi: Vec3::ZERO,
        });
        Some(Arc::new(Self {
            cell,
            bounds,
            boxes,
            box_bvh,
            terrains,
            terrain_bvh,
            volumes,
        }))
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty() && self.terrains.is_empty() && self.volumes.is_empty()
    }

    /// Translate every transform, bound, support face, and BVH node in-place without rebuilding BVH topology.
    pub fn translated(&self, delta: Vec3, walkable_normal_y: f32) -> Arc<Self> {
        let translate = Mat4::from_translation(delta);
        let boxes = self
            .boxes
            .iter()
            .map(|b| {
                let world = translate * b.world;
                StaticBoxEntry {
                    id: b.id,
                    world,
                    collider: b.collider,
                    bounds: Bounds {
                        lo: b.bounds.lo + delta,
                        hi: b.bounds.hi + delta,
                    },
                    face: SupportFace::from_box(b.id, world, walkable_normal_y),
                }
            })
            .collect();
        let terrains = self
            .terrains
            .iter()
            .map(|t| TerrainEntry {
                id: t.id,
                world: translate * t.world,
                field: t.field.clone(),
                world_bounds: Bounds {
                    lo: t.world_bounds.lo + delta,
                    hi: t.world_bounds.hi + delta,
                },
            })
            .collect();
        let volumes = self
            .volumes
            .iter()
            .map(|v| {
                let world = translate * v.world;
                let inverse = if world.determinant().abs() > 1e-12 {
                    world.inverse()
                } else {
                    Mat4::IDENTITY
                };
                VolumeEntry {
                    id: v.id,
                    world,
                    inverse,
                    collider: v.collider,
                    bounds: Bounds {
                        lo: v.bounds.lo + delta,
                        hi: v.bounds.hi + delta,
                    },
                    volume: v.volume,
                }
            })
            .collect();
        let mut box_bvh = self.box_bvh.clone();
        box_bvh.translate(delta);
        let mut terrain_bvh = self.terrain_bvh.clone();
        terrain_bvh.translate(delta);
        Arc::new(Self {
            cell: self.cell,
            bounds: Bounds {
                lo: self.bounds.lo + delta,
                hi: self.bounds.hi + delta,
            },
            boxes,
            box_bvh,
            terrains,
            terrain_bvh,
            volumes,
        })
    }
}

/// One moving box entry in the dynamic acceleration tier (dynamic rigid box, turntable, or spring plate).
#[derive(Clone, Copy)]
pub struct DynamicBoxEntry {
    pub id: Id,
    pub world: Mat4,
    pub prev_world: Mat4,
    pub collider: BoxCollider,
    pub bounds: Bounds,
    pub face: Option<SupportFace>,
    pub angular_drive: Option<(f32, Vec3)>,
    pub is_dynamic_rigid: bool,
}

/// One dynamic or character capsule entry in the dynamic acceleration tier.
#[derive(Clone, Copy)]
pub struct DynamicCapsuleEntry {
    pub id: Id,
    pub sole: Vec3,
    pub capsule: Capsule,
    pub bounds: Bounds,
}

/// Per-substep dynamic acceleration tier covering ONLY moving bodies and capsules.
#[derive(Default)]
pub struct DynamicSpatialBucket {
    pub boxes: Vec<DynamicBoxEntry>,
    pub(crate) box_bvh: BoxIndex,
    pub capsules: Vec<DynamicCapsuleEntry>,
    pub(crate) capsule_bvh: BoxIndex,
}

enum QueryGeom {
    Box(Mat4),
    Capsule { sole: Vec3, shape: Capsule },
    Triangle([Vec3; 3]),
}

/// Immutable, structurally-shared read-only snapshot of the entire two-tier spatial acceleration.
///
/// Published inside [`crate::physics::PhysicsSnapshot`] for zero-lock consumption by UAF Animation
/// Workers (`FootPlacement`, `HandIk`, `PhysicalLimbs`) and Main Thread / Gameplay obstacle probes.
pub struct PartitionedSpatialSnapshot {
    pub(crate) cell_bvh: Arc<BoxIndex>,
    pub cells: Arc<[Arc<StaticCellBucket>]>,
    pub oversized: Arc<StaticCellBucket>,
    pub dynamic: Arc<DynamicSpatialBucket>,
    pub origin: CellCoord,
}

impl Default for PartitionedSpatialSnapshot {
    fn default() -> Self {
        Self {
            cell_bvh: Arc::new(BoxIndex::default()),
            cells: Arc::from([]),
            oversized: StaticCellBucket::empty([0, 0]),
            dynamic: Arc::new(DynamicSpatialBucket::default()),
            origin: [0, 0],
        }
    }
}

impl PartitionedSpatialSnapshot {
    /// Visit every static bucket (`oversized` + overlapping resident cells) intersecting `area`.
    #[inline]
    fn visit_static_buckets(&self, area: Bounds, mut f: impl FnMut(&StaticCellBucket)) {
        if !self.oversized.is_empty() && self.oversized.bounds.overlaps(area) {
            f(&self.oversized);
        }
        self.cell_bvh.query(area, |idx| {
            f(&self.cells[idx]);
        });
    }

    fn hits(
        &self,
        area: Bounds,
        filter: QueryFilter,
        mut test: impl FnMut(Id, QueryGeom) -> Option<Hit>,
    ) -> Vec<Hit> {
        let mut out = Vec::new();
        // 1. Static partitioned cells + oversized static bucket.
        self.visit_static_buckets(area, |bucket| {
            bucket.box_bvh.query(area, |i| {
                let b = &bucket.boxes[i];
                if filter.exclude == Some(b.id) || b.collider.layers & filter.layers == 0 {
                    return;
                }
                if !(filter.solids && b.collider.surface.physical()
                    || filter.sensors && b.collider.surface == BoxSurface::Sensor)
                {
                    return;
                }
                if let Some(h) = test(b.id, QueryGeom::Box(b.world)) {
                    out.push(h);
                }
            });
            if filter.sensors {
                for v in &bucket.volumes {
                    if filter.exclude == Some(v.id)
                        || v.collider.layers & filter.layers == 0
                        || !v.bounds.overlaps(area)
                    {
                        continue;
                    }
                    if let Some(h) = test(v.id, QueryGeom::Box(v.world)) {
                        out.push(h);
                    }
                }
            }
            if filter.solids {
                bucket.terrain_bvh.query(area, |i| {
                    let t = &bucket.terrains[i];
                    if filter.exclude == Some(t.id) || t.field.layers & filter.layers == 0 {
                        return;
                    }
                    t.field.visit(t.world, area, |tri| {
                        if let Some(h) = test(t.id, QueryGeom::Triangle(tri)) {
                            out.push(h);
                        }
                    });
                });
            }
        });

        // 2. Dynamic / kinematic tier (moving platforms, springs, dynamic boxes, capsules).
        self.dynamic.box_bvh.query(area, |i| {
            let b = &self.dynamic.boxes[i];
            if filter.exclude == Some(b.id) || b.collider.layers & filter.layers == 0 {
                return;
            }
            if !(filter.solids && b.collider.surface.physical()
                || filter.sensors && b.collider.surface == BoxSurface::Sensor)
            {
                return;
            }
            if let Some(h) = test(b.id, QueryGeom::Box(b.world)) {
                out.push(h);
            }
        });
        if filter.solids {
            self.dynamic.capsule_bvh.query(area, |i| {
                let c = &self.dynamic.capsules[i];
                if filter.exclude == Some(c.id) || c.capsule.mask & filter.layers == 0 {
                    return;
                }
                if let Some(h) = test(
                    c.id,
                    QueryGeom::Capsule {
                        sole: c.sole,
                        shape: c.capsule,
                    },
                ) {
                    out.push(h);
                }
            });
        }

        out.sort_by(|a, b| {
            a.fraction
                .total_cmp(&b.fraction)
                .then(a.entity.cmp(&b.entity))
        });
        out
    }

    /// Collect all walkable/blocking `ColliderCandidate`s intersecting `area` for character/rigid
    /// narrow-phase sweeping and sliding (reusing `physics::kinematic` & `physics::sweep`).
    pub fn near_candidates(
        &self,
        area: Bounds,
        layers: u32,
        exclude: Option<Id>,
        exclude_dynamic_rigids: bool,
        walkable_normal_y: f32,
    ) -> Vec<ColliderCandidate> {
        let mut out = Vec::new();
        self.visit_static_buckets(area, |bucket| {
            bucket.box_bvh.query(area, |i| {
                let b = &bucket.boxes[i];
                if exclude == Some(b.id)
                    || !b.collider.surface.physical()
                    || b.collider.layers & layers == 0
                {
                    return;
                }
                let Some(face) = b.face else {
                    return;
                };
                out.push(ColliderCandidate {
                    id: b.id,
                    surface: b.collider.surface,
                    pivot_local: -b.collider.center,
                    triangle: None,
                    transform: b.world,
                    previous: Some(b.world),
                    drive: None,
                    face,
                    prior_face: None,
                });
            });
            bucket.terrain_bvh.query(area, |i| {
                let t = &bucket.terrains[i];
                if exclude == Some(t.id) || t.field.layers & layers == 0 {
                    return;
                }
                t.field.visit(t.world, area, |tri| {
                    let Some(face) =
                        SupportFace::from_triangle(t.id, t.world, tri, walkable_normal_y)
                    else {
                        return;
                    };
                    out.push(ColliderCandidate {
                        id: t.id,
                        surface: BoxSurface::Solid,
                        pivot_local: Vec3::ZERO,
                        triangle: Some(tri),
                        transform: t.world,
                        previous: Some(t.world),
                        drive: None,
                        face,
                        prior_face: None,
                    });
                });
            });
        });

        self.dynamic.box_bvh.query(area, |i| {
            let b = &self.dynamic.boxes[i];
            if exclude == Some(b.id)
                || (exclude_dynamic_rigids && b.is_dynamic_rigid)
                || !b.collider.surface.physical()
                || b.collider.layers & layers == 0
            {
                return;
            }
            let Some(face) = b.face else {
                return;
            };
            let drive = b
                .angular_drive
                .map(|(rate, pivot)| (rate, pivot, Some(Vec3::Y)));
            out.push(ColliderCandidate {
                id: b.id,
                surface: b.collider.surface,
                pivot_local: -b.collider.center,
                triangle: None,
                transform: b.world,
                previous: Some(b.prev_world),
                drive,
                face,
                prior_face: None,
            });
        });
        out
    }

    /// Sample the highest-priority gravity volume overlapping a capsule directly from cell buckets.
    pub fn sample_gravity_capsule(
        &self,
        sole: Vec3,
        capsule: Capsule,
        base_gravity: Vec3,
    ) -> GravitySample {
        let area = capsule_bounds(capsule, sole, sole);
        let mut best: Option<(i32, Id, GravityVolume)> = None;
        self.visit_static_buckets(area, |bucket| {
            for v in &bucket.volumes {
                if v.collider.layers & capsule.mask == 0 || !v.bounds.overlaps(area) {
                    continue;
                }
                if depenetrate_capsule(capsule, sole, v.world).is_some() {
                    let better = best.is_none_or(|(prio, bid, _)| {
                        v.volume.priority > prio || (v.volume.priority == prio && v.id < bid)
                    });
                    if better {
                        best = Some((v.volume.priority, v.id, v.volume));
                    }
                }
            }
        });
        resolve_sample(best, base_gravity)
    }

    /// Sample the highest-priority gravity volume overlapping a world-space point from cell buckets.
    pub fn sample_gravity_point(&self, point: Vec3, base_gravity: Vec3) -> GravitySample {
        let area = Bounds {
            lo: point,
            hi: point,
        };
        let mut best: Option<(i32, Id, GravityVolume)> = None;
        self.visit_static_buckets(area, |bucket| {
            for v in &bucket.volumes {
                if !v.bounds.overlaps(area) {
                    continue;
                }
                let local = v.inverse.transform_point3(point);
                if local.x.abs() <= 0.5 && local.y.abs() <= 0.5 && local.z.abs() <= 0.5 {
                    let better = best.is_none_or(|(prio, bid, _)| {
                        v.volume.priority > prio || (v.volume.priority == prio && v.id < bid)
                    });
                    if better {
                        best = Some((v.volume.priority, v.id, v.volume));
                    }
                }
            }
        });
        resolve_sample(best, base_gravity)
    }

    /// Return sorted unique entity IDs of sensor colliders overlapping a character capsule.
    pub fn overlap_sensors(&self, shape: Capsule, sole: Vec3, exclude: Option<Id>) -> Vec<Id> {
        let hits = self.overlap_capsule(
            shape,
            sole,
            QueryFilter {
                layers: shape.mask,
                exclude,
                sensors: true,
                solids: false,
            },
        );
        let mut ids: Vec<Id> = hits.into_iter().map(|h| h.entity).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

fn resolve_sample(winner: Option<(i32, Id, GravityVolume)>, base_gravity: Vec3) -> GravitySample {
    if let Some((_, id, vol)) = winner {
        let acceleration = vol
            .gravity_override
            .unwrap_or(base_gravity * vol.gravity_scale);
        let base_mag = base_gravity.length();
        let gravity_scale = if let Some(override_g) = vol.gravity_override {
            if base_mag > 1e-5 {
                override_g.length() / base_mag
            } else {
                vol.gravity_scale
            }
        } else {
            vol.gravity_scale
        };
        GravitySample {
            acceleration,
            gravity_scale,
            air_drag: vol.air_drag,
            air_control_override: vol.air_control_override,
            jump_impulse_scale: vol.jump_impulse_scale,
            volume: Some(id),
        }
    } else {
        GravitySample::baseline(base_gravity)
    }
}

impl PhysicsBackend for PartitionedSpatialSnapshot {
    fn ray_cast(&self, start: Vec3, end: Vec3, filter: QueryFilter) -> Option<Hit> {
        if !start.is_finite() || !end.is_finite() {
            return None;
        }
        self.hits(
            Bounds {
                lo: start.min(end),
                hi: start.max(end),
            },
            filter,
            |entity, geom| {
                let (fraction, normal) = match geom {
                    QueryGeom::Box(m) => ray(start, end, m),
                    QueryGeom::Capsule { sole, shape } => ray_capsule(start, end, sole, shape),
                    QueryGeom::Triangle(tri) => heightfield::cast_ray(start, end, tri),
                }?;
                Some(Hit {
                    entity,
                    point: start.lerp(end, fraction),
                    normal,
                    fraction,
                    depth: 0.0,
                })
            },
        )
        .into_iter()
        .next()
    }

    fn capsule_cast(
        &self,
        shape: Capsule,
        start: Vec3,
        end: Vec3,
        mut filter: QueryFilter,
    ) -> Option<Hit> {
        if shape.validate().is_err() || !start.is_finite() || !end.is_finite() {
            return None;
        }
        filter.layers &= shape.mask;
        self.hits(capsule_bounds(shape, start, end), filter, |entity, geom| {
            let m = match geom {
                QueryGeom::Box(m) => m,
                QueryGeom::Capsule { sole, shape: other } => {
                    if let Some((normal, depth, point)) =
                        capsule_capsule_contact(start, shape, sole, other)
                    {
                        return Some(Hit {
                            entity,
                            point,
                            normal,
                            fraction: 0.0,
                            depth,
                        });
                    }
                    let inflated = Capsule {
                        radius: shape.radius + other.radius,
                        height: shape.height + other.height - 2.0 * shape.radius,
                        mask: other.mask,
                    };
                    let shifted_sole =
                        Vec3::new(sole.x, sole.y - (shape.height - 2.0 * shape.radius), sole.z);
                    let (fraction, normal) = ray_capsule(
                        start + Vec3::Y * shape.radius,
                        end + Vec3::Y * shape.radius,
                        shifted_sole,
                        inflated,
                    )?;
                    let hit_sole = start.lerp(end, fraction);
                    return Some(Hit {
                        entity,
                        point: hit_sole + Vec3::Y * shape.radius - normal * shape.radius,
                        normal,
                        fraction,
                        depth: 0.0,
                    });
                }
                QueryGeom::Triangle(tri) => {
                    let (fraction, normal, point, depth) =
                        heightfield::sweep_triangle(shape, start, end, tri)?;
                    return Some(Hit {
                        entity,
                        point,
                        normal,
                        fraction,
                        depth,
                    });
                }
            };
            let (fraction, normal, depth) =
                if let Some((n, d)) = depenetrate_capsule(shape, start, m) {
                    (0.0, n, d)
                } else {
                    let (f, n) = sweep_capsule(shape, start, end, m, Vec3::ZERO)?;
                    (f, n, 0.0)
                };
            let point = surface_point(shape, start.lerp(end, fraction), normal, depth, m);
            Some(Hit {
                entity,
                point,
                normal,
                fraction,
                depth,
            })
        })
        .into_iter()
        .next()
    }

    fn overlap_capsule(&self, shape: Capsule, sole: Vec3, mut filter: QueryFilter) -> Vec<Hit> {
        if shape.validate().is_err() || !sole.is_finite() {
            return Vec::new();
        }
        filter.layers &= shape.mask;
        self.hits(capsule_bounds(shape, sole, sole), filter, |entity, geom| {
            let m = match geom {
                QueryGeom::Box(m) => m,
                QueryGeom::Capsule {
                    sole: other_sole,
                    shape: other,
                } => {
                    let (normal, depth, point) =
                        capsule_capsule_contact(sole, shape, other_sole, other)?;
                    return Some(Hit {
                        entity,
                        point,
                        normal,
                        fraction: 0.0,
                        depth,
                    });
                }
                QueryGeom::Triangle(tri) => {
                    let (gap, normal, point) = heightfield::capsule_contact(shape, sole, tri);
                    return (gap < -1e-5).then_some(Hit {
                        entity,
                        point,
                        normal,
                        depth: -gap,
                        fraction: 0.0,
                    });
                }
            };
            let (normal, depth) = depenetrate_capsule(shape, sole, m)?;
            Some(Hit {
                entity,
                point: surface_point(shape, sole, normal, depth, m),
                normal,
                fraction: 0.0,
                depth,
            })
        })
    }

    fn parent_world(&self, _actor: Id) -> Mat4 {
        Mat4::IDENTITY
    }

    fn nearby_solid_boxes(&self, center: Vec3, radius: f32) -> Vec<Mat4> {
        let r = radius.max(0.0);
        let area = Bounds {
            lo: center - Vec3::splat(r),
            hi: center + Vec3::splat(r),
        };
        let mut out = Vec::new();
        self.visit_static_buckets(area, |bucket| {
            bucket.box_bvh.query(area, |i| {
                let b = &bucket.boxes[i];
                if b.collider.surface == BoxSurface::Solid {
                    out.push(b.world);
                }
            });
        });
        self.dynamic.box_bvh.query(area, |i| {
            let b = &self.dynamic.boxes[i];
            if b.collider.surface == BoxSurface::Solid {
                out.push(b.world);
            }
        });
        out
    }
}

/// Complete dedicated Chaos-style physics data store owned exclusively by the physics thread.
pub struct PhysicsStorage {
    pub static_boxes: StaticBoxSoA,
    pub terrains: TerrainTileSoA,
    pub volumes: GravityVolumeSoA,
    pub turntables: TurntableSoA,
    pub springs: SpringSoA,
    pub rigids: DynamicRigidSoA,
    pub cell_buckets: BTreeMap<CellCoord, Arc<StaticCellBucket>>,
    pub oversized_bucket: Arc<StaticCellBucket>,
    pub(crate) cell_bvh: Arc<BoxIndex>,
    pub cell_list: Arc<[Arc<StaticCellBucket>]>,
    pub dynamic_bucket: Arc<DynamicSpatialBucket>,
    dirty_cells: BTreeSet<CellCoord>,
    dirty_oversized: bool,
    dirty_cell_bvh: bool,
    pub origin: CellCoord,
    pub walkable_normal_y: f32,
    pub metrics: PhysicsStreamingMetrics,
}

impl Default for PhysicsStorage {
    fn default() -> Self {
        Self::new([0, 0])
    }
}

impl PhysicsStorage {
    pub fn new(origin: CellCoord) -> Self {
        Self {
            static_boxes: StaticBoxSoA::default(),
            terrains: TerrainTileSoA::default(),
            volumes: GravityVolumeSoA::default(),
            turntables: TurntableSoA::default(),
            springs: SpringSoA::default(),
            rigids: DynamicRigidSoA::default(),
            cell_buckets: BTreeMap::new(),
            oversized_bucket: StaticCellBucket::empty([0, 0]),
            cell_bvh: Arc::new(BoxIndex::default()),
            cell_list: Arc::from([]),
            dynamic_bucket: Arc::new(DynamicSpatialBucket::default()),
            dirty_cells: BTreeSet::new(),
            dirty_oversized: false,
            dirty_cell_bvh: false,
            origin,
            walkable_normal_y: crate::config::simulation::movement().walkable_normal_y,
            metrics: PhysicsStreamingMetrics {
                native_solver: true,
                ..Default::default()
            },
        }
    }

    /// Stream in a World Partition physics cell payload, marking ONLY touched cells dirty.
    pub fn stream_in_cell(&mut self, payload: PhysicsCellPayload) {
        let cell = payload.cell;
        let had_cell = self.cell_buckets.contains_key(&cell);
        self.upsert_payload(payload);
        if !had_cell {
            self.metrics.cells_streamed_in = self.metrics.cells_streamed_in.saturating_add(1);
        }
    }

    /// Incrementally upsert static, terrain, gravity volume, platform, and dynamic bodies.
    pub fn upsert_payload(&mut self, payload: PhysicsCellPayload) {
        let walkable = self.walkable_normal_y;
        for b in payload.static_boxes {
            let cell = b.cell;
            let id = b.id;
            if let Some((old_cell, was_over)) = self.static_boxes.upsert(b, walkable) {
                if was_over {
                    self.dirty_oversized = true;
                } else {
                    self.dirty_cells.insert(old_cell);
                }
            }
            if let Some(&slot) = self.static_boxes.id_to_slot.get(&id) {
                if self.static_boxes.oversized[slot] {
                    self.dirty_oversized = true;
                } else {
                    self.dirty_cells.insert(cell);
                }
            }
        }
        for t in payload.terrains {
            let cell = t.cell;
            if let Some(old_cell) = self.terrains.upsert(t) {
                self.dirty_cells.insert(old_cell);
            }
            self.dirty_cells.insert(cell);
        }
        for v in payload.gravity_volumes {
            let cell = v.cell;
            if let Some(old_cell) = self.volumes.upsert(v) {
                self.dirty_cells.insert(old_cell);
            }
            self.dirty_cells.insert(cell);
        }
        for tt in payload.turntables {
            self.turntables.upsert(tt);
        }
        for sp in payload.springs {
            self.springs.upsert(sp);
        }
        for rb in payload.dynamic_bodies {
            self.rigids.upsert(rb);
        }
        self.refresh_counts();
    }

    /// Stream out an entire World Partition cell in O(1) bucket drop + SoA swap-remove.
    /// Any sleeping rigid bodies overlapping the evicted cell's bounds are automatically woken.
    pub fn stream_out_cell(&mut self, cell: CellCoord, keep_dynamic: &[Id]) {
        let evicted_bounds = self.cell_buckets.get(&cell).map(|b| b.bounds);
        let (removed_boxes, touched_oversized) = self.static_boxes.remove_cell(cell);
        let removed_terrains = self.terrains.remove_cell(cell);
        let removed_volumes = self.volumes.remove_cell(cell);
        let removed_tt = self.turntables.remove_cell(cell);
        let removed_sp = self.springs.remove_cell(cell);
        let removed_rb = self.rigids.remove_cell(cell, keep_dynamic);

        if touched_oversized {
            self.dirty_oversized = true;
        }
        self.dirty_cells.remove(&cell);
        let had_bucket = self.cell_buckets.remove(&cell).is_some();
        if had_bucket {
            self.dirty_cell_bvh = true;
            self.metrics.cells_streamed_out = self.metrics.cells_streamed_out.saturating_add(1);
        } else if removed_boxes
            + removed_terrains
            + removed_volumes
            + removed_tt
            + removed_sp
            + removed_rb
            > 0
        {
            self.metrics.cells_streamed_out = self.metrics.cells_streamed_out.saturating_add(1);
        }
        if let Some(area) = evicted_bounds {
            self.rigids.wake_in_bounds(area);
        }
        self.refresh_counts();
    }

    /// Incrementally remove arbitrary entities across all SoAs, marking ONLY their cells dirty.
    pub fn remove_entities(&mut self, ids: &[Id]) {
        for &id in ids {
            if let Some((cell, was_over)) = self.static_boxes.remove(id) {
                if was_over {
                    self.dirty_oversized = true;
                } else {
                    self.dirty_cells.insert(cell);
                }
            }
            if let Some(cell) = self.terrains.remove(id) {
                self.dirty_cells.insert(cell);
            }
            if let Some(cell) = self.volumes.remove(id) {
                self.dirty_cells.insert(cell);
            }
            self.turntables.remove(id);
            self.springs.remove(id);
            self.rigids.remove(id);
        }
        self.refresh_counts();
    }

    /// Incrementally rebuild ONLY dirty static cell buckets (optionally in parallel via Rayon)
    /// and update the tiny top-level `cell_bvh` if cell set/bounds changed.
    pub fn flush_dirty_cells(&mut self, tasks: Option<&rayon::ThreadPool>) {
        if self.dirty_oversized {
            let mut boxes = Vec::new();
            for i in 0..self.static_boxes.len() {
                if self.static_boxes.active[i] && self.static_boxes.oversized[i] {
                    boxes.push(StaticBoxEntry {
                        id: self.static_boxes.ids[i],
                        world: self.static_boxes.worlds[i],
                        collider: self.static_boxes.colliders[i],
                        bounds: self.static_boxes.bounds[i],
                        face: self.static_boxes.faces[i],
                    });
                }
            }
            self.oversized_bucket = StaticCellBucket::build([0, 0], boxes, Vec::new(), Vec::new())
                .unwrap_or_else(|| StaticCellBucket::empty([0, 0]));
            self.dirty_oversized = false;
            self.metrics.dirty_cell_rebuilds = self.metrics.dirty_cell_rebuilds.saturating_add(1);
        }

        if !self.dirty_cells.is_empty() {
            let dirty: Vec<CellCoord> = std::mem::take(&mut self.dirty_cells).into_iter().collect();
            let mut per_cell_boxes: BTreeMap<CellCoord, Vec<StaticBoxEntry>> = BTreeMap::new();
            let mut per_cell_terrains: BTreeMap<CellCoord, Vec<TerrainEntry>> = BTreeMap::new();
            let mut per_cell_volumes: BTreeMap<CellCoord, Vec<VolumeEntry>> = BTreeMap::new();
            let dirty_set: BTreeSet<CellCoord> = dirty.iter().copied().collect();

            for i in 0..self.static_boxes.len() {
                if !self.static_boxes.active[i] || self.static_boxes.oversized[i] {
                    continue;
                }
                let c = self.static_boxes.cells[i];
                if dirty_set.contains(&c) {
                    per_cell_boxes.entry(c).or_default().push(StaticBoxEntry {
                        id: self.static_boxes.ids[i],
                        world: self.static_boxes.worlds[i],
                        collider: self.static_boxes.colliders[i],
                        bounds: self.static_boxes.bounds[i],
                        face: self.static_boxes.faces[i],
                    });
                }
            }
            for i in 0..self.terrains.len() {
                if !self.terrains.active[i] {
                    continue;
                }
                let c = self.terrains.cells[i];
                if dirty_set.contains(&c) {
                    per_cell_terrains.entry(c).or_default().push(TerrainEntry {
                        id: self.terrains.ids[i],
                        world: self.terrains.worlds[i],
                        field: self.terrains.fields[i].clone(),
                        world_bounds: self.terrains.world_bounds[i],
                    });
                }
            }
            for i in 0..self.volumes.len() {
                if !self.volumes.active[i] {
                    continue;
                }
                let c = self.volumes.cells[i];
                if dirty_set.contains(&c) {
                    per_cell_volumes.entry(c).or_default().push(VolumeEntry {
                        id: self.volumes.ids[i],
                        world: self.volumes.worlds[i],
                        inverse: self.volumes.inverses[i],
                        collider: self.volumes.colliders[i],
                        bounds: self.volumes.bounds[i],
                        volume: self.volumes.volumes[i],
                    });
                }
            }

            let jobs: Vec<_> = dirty
                .into_iter()
                .map(|c| {
                    (
                        c,
                        per_cell_boxes.remove(&c).unwrap_or_default(),
                        per_cell_terrains.remove(&c).unwrap_or_default(),
                        per_cell_volumes.remove(&c).unwrap_or_default(),
                    )
                })
                .collect();

            let built: Vec<(CellCoord, Option<Arc<StaticCellBucket>>)> = match tasks {
                Some(pool) if jobs.len() >= 4 => pool.install(|| {
                    jobs.into_par_iter()
                        .map(|(c, b, t, v)| (c, StaticCellBucket::build(c, b, t, v)))
                        .collect()
                }),
                _ => jobs
                    .into_iter()
                    .map(|(c, b, t, v)| (c, StaticCellBucket::build(c, b, t, v)))
                    .collect(),
            };

            self.metrics.dirty_cell_rebuilds = self
                .metrics
                .dirty_cell_rebuilds
                .saturating_add(built.len() as u64);

            for (c, bucket) in built {
                match bucket {
                    Some(b) => {
                        self.cell_buckets.insert(c, b);
                    }
                    None => {
                        self.cell_buckets.remove(&c);
                    }
                }
            }
            self.dirty_cell_bvh = true;
        }

        if self.dirty_cell_bvh {
            let list: Vec<Arc<StaticCellBucket>> = self.cell_buckets.values().cloned().collect();
            let bounds: Vec<Bounds> = list.iter().map(|b| b.bounds).collect();
            self.cell_bvh = Arc::new(BoxIndex::build(&bounds));
            self.cell_list = Arc::from(list);
            self.dirty_cell_bvh = false;
        }
        self.refresh_counts();
    }

    /// Rebuild ONLY the compact dynamic acceleration tier (turntables, springs, rigid bodies,
    /// and active character capsules). Never touches static cells.
    pub fn rebuild_dynamic_bucket(&mut self, extra_capsules: &[(Id, Vec3, Capsule)]) {
        let walkable = self.walkable_normal_y;
        let cap_boxes = self.turntables.len() + self.springs.len() + self.rigids.len();
        let mut boxes = Vec::with_capacity(cap_boxes);
        let mut box_bounds = Vec::with_capacity(cap_boxes);

        for i in 0..self.turntables.len() {
            if !self.turntables.active[i] {
                continue;
            }
            let Some(col) = self.turntables.colliders[i] else {
                continue;
            };
            let world = col.box_transform(self.turntables.worlds[i]);
            let prev_world = col.box_transform(self.turntables.prev_worlds[i]);
            let b = Bounds::for_box(world).union(Bounds::for_box(prev_world));
            let face = SupportFace::from_box(self.turntables.ids[i], world, walkable);
            let pivot = self.turntables.worlds[i].w_axis.truncate();
            let rate = self.turntables.rates[i];
            boxes.push(DynamicBoxEntry {
                id: self.turntables.ids[i],
                world,
                prev_world,
                collider: col,
                bounds: b,
                face,
                angular_drive: (rate != 0.0).then_some((rate, pivot)),
                is_dynamic_rigid: false,
            });
            box_bounds.push(b);
        }

        for i in 0..self.springs.len() {
            if !self.springs.active[i] {
                continue;
            }
            let Some(col) = self.springs.colliders[i] else {
                continue;
            };
            let world = col.box_transform(self.springs.worlds[i]);
            let prev_world = col.box_transform(self.springs.prev_worlds[i]);
            let b = Bounds::for_box(world).union(Bounds::for_box(prev_world));
            let face = SupportFace::from_box(self.springs.ids[i], world, walkable);
            boxes.push(DynamicBoxEntry {
                id: self.springs.ids[i],
                world,
                prev_world,
                collider: col,
                bounds: b,
                face,
                angular_drive: None,
                is_dynamic_rigid: false,
            });
            box_bounds.push(b);
        }

        let mut capsules = Vec::with_capacity(extra_capsules.len() + self.rigids.len());
        let mut cap_bounds = Vec::with_capacity(extra_capsules.len() + self.rigids.len());

        for i in 0..self.rigids.len() {
            if !self.rigids.active[i] {
                continue;
            }
            let world = self.rigids.world_mat(i);
            let prev_world = self.rigids.parent_worlds[i] * self.rigids.prev_local_mat(i);
            if let Some(col) = self.rigids.colliders[i] {
                let w = col.box_transform(world);
                let pw = col.box_transform(prev_world);
                let b = Bounds::for_box(w).union(Bounds::for_box(pw));
                self.rigids.bounds[i] = Bounds::for_box(w);
                let face = SupportFace::from_box(self.rigids.ids[i], w, walkable);
                boxes.push(DynamicBoxEntry {
                    id: self.rigids.ids[i],
                    world: w,
                    prev_world: pw,
                    collider: col,
                    bounds: b,
                    face,
                    angular_drive: None,
                    is_dynamic_rigid: true,
                });
                box_bounds.push(b);
            } else if let Some(cap) = self.rigids.capsules[i] {
                let sole = world.w_axis.truncate();
                let b = capsule_bounds(cap, sole, sole);
                self.rigids.bounds[i] = b;
                capsules.push(DynamicCapsuleEntry {
                    id: self.rigids.ids[i],
                    sole,
                    capsule: cap,
                    bounds: b,
                });
                cap_bounds.push(b);
            }
        }

        for &(id, sole, capsule) in extra_capsules {
            let b = capsule_bounds(capsule, sole, sole);
            capsules.push(DynamicCapsuleEntry {
                id,
                sole,
                capsule,
                bounds: b,
            });
            cap_bounds.push(b);
        }

        let box_bvh = BoxIndex::build(&box_bounds);
        let capsule_bvh = BoxIndex::build(&cap_bounds);
        self.dynamic_bucket = Arc::new(DynamicSpatialBucket {
            boxes,
            box_bvh,
            capsules,
            capsule_bvh,
        });
        self.metrics.dynamic_refits = self.metrics.dynamic_refits.saturating_add(1);
    }

    /// Produce a lock-free structurally-shared spatial snapshot in `O(1)` Arc clones.
    pub fn snapshot_spatial(&self) -> Arc<PartitionedSpatialSnapshot> {
        Arc::new(PartitionedSpatialSnapshot {
            cell_bvh: self.cell_bvh.clone(),
            cells: self.cell_list.clone(),
            oversized: self.oversized_bucket.clone(),
            dynamic: self.dynamic_bucket.clone(),
            origin: self.origin,
        })
    }

    /// Shift every SoA array and cached BVH in-place during floating-origin rebase
    /// (zero thread restart, zero static BVH re-partitioning).
    pub fn rebase(&mut self, new_origin: CellCoord, shift: Vec3) {
        if shift == Vec3::ZERO && new_origin == self.origin {
            return;
        }
        let delta = -shift;
        let walkable = self.walkable_normal_y;
        self.static_boxes.rebase(shift);
        self.terrains.rebase(shift);
        self.volumes.rebase(shift);
        self.turntables.rebase(shift);
        self.springs.rebase(shift);
        self.rigids.rebase(shift);
        for bucket in self.cell_buckets.values_mut() {
            *bucket = bucket.translated(delta, walkable);
        }
        self.oversized_bucket = self.oversized_bucket.translated(delta, walkable);
        let mut cell_bvh = (*self.cell_bvh).clone();
        cell_bvh.translate(delta);
        self.cell_bvh = Arc::new(cell_bvh);
        self.cell_list = Arc::from(self.cell_buckets.values().cloned().collect::<Vec<_>>());
        self.origin = new_origin;
        self.metrics.rebases = self.metrics.rebases.saturating_add(1);
        self.refresh_counts();
    }

    pub fn refresh_counts(&mut self) {
        self.metrics.resident_cells = self.cell_buckets.len() as u32;
        self.metrics.static_boxes = self.static_boxes.len() as u32;
        self.metrics.oversized_boxes = self.static_boxes.oversized_count() as u32;
        self.metrics.terrain_tiles = self.terrains.len() as u32;
        self.metrics.gravity_volumes = self.volumes.len() as u32;
        self.metrics.turntables = self.turntables.len() as u32;
        self.metrics.springs = self.springs.len() as u32;
        self.metrics.dynamic_bodies = self.rigids.len() as u32;
        self.metrics.sleeping_bodies = self.rigids.sleeping_count() as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::solver::streaming::{GravityVolumeDesc, StaticBoxDesc, TerrainTileDesc};

    fn make_cell_payload(cell: CellCoord, base_id: Id, count: usize) -> PhysicsCellPayload {
        let mut p = PhysicsCellPayload::new(cell);
        let origin_x = cell[0] as f32 * 32.0;
        let origin_z = cell[1] as f32 * 32.0;
        for i in 0..count {
            let x = origin_x + 2.0 + (i % 5) as f32 * 5.0;
            let z = origin_z + 2.0 + (i / 5) as f32 * 5.0;
            let xf = Mat4::from_translation(Vec3::new(x, 0.5, z));
            p.static_boxes.push(StaticBoxDesc {
                id: base_id + i as u64,
                cell,
                local: xf,
                world: xf,
                collider: BoxCollider {
                    surface: BoxSurface::Solid,
                    half_extents: Vec3::splat(0.5),
                    ..Default::default()
                },
                active: true,
            });
        }
        p
    }

    #[test]
    fn incremental_cell_streaming_rebuilds_only_dirty_cells_and_shares_untouched_arcs() {
        let mut store = PhysicsStorage::new([0, 0]);
        // Stream in 8x8 = 64 cells (1,280 static boxes).
        for cx in 0..8i64 {
            for cz in 0..8i64 {
                let id_base = ((cx * 8 + cz) as u64 + 1) * 1000;
                store.stream_in_cell(make_cell_payload([cx, cz], id_base, 20));
            }
        }
        store.flush_dirty_cells(None);
        assert_eq!(store.metrics.resident_cells, 64);
        assert_eq!(store.metrics.static_boxes, 1280);
        assert_eq!(store.metrics.dirty_cell_rebuilds, 64);

        let snap_before = store.snapshot_spatial();
        let untouched_before = store.cell_buckets.get(&[3, 3]).unwrap().clone();

        // Stream in 1 brand-new cell [8, 0] with a gravity volume and heightfield.
        let mut new_cell = make_cell_payload([8, 0], 900_000, 12);
        new_cell.gravity_volumes.push(GravityVolumeDesc {
            id: 900_500,
            cell: [8, 0],
            world: Mat4::from_translation(Vec3::new(8.0 * 32.0 + 10.0, 2.0, 10.0)),
            collider: BoxCollider {
                surface: BoxSurface::Sensor,
                half_extents: Vec3::new(6.0, 4.0, 6.0),
                ..Default::default()
            },
            volume: GravityVolume::scaled(0.25),
            active: true,
        });
        new_cell.terrains.push(TerrainTileDesc {
            id: 900_600,
            cell: [8, 0],
            world: Mat4::from_translation(Vec3::new(8.0 * 32.0, 0.0, 0.0)),
            field: HeightField {
                size: [3, 3],
                spacing: glam::Vec2::splat(4.0),
                heights: Arc::from(vec![0.0; 9]),
                layers: u32::MAX,
            },
            active: true,
        });
        store.stream_in_cell(new_cell);
        store.flush_dirty_cells(None);

        // ONLY 1 additional cell rebuilt!
        assert_eq!(store.metrics.resident_cells, 65);
        assert_eq!(store.metrics.dirty_cell_rebuilds, 65);
        let untouched_after = store.cell_buckets.get(&[3, 3]).unwrap().clone();
        assert!(
            Arc::ptr_eq(&untouched_before, &untouched_after),
            "untouched resident cell BVH must be structurally shared with zero copy/rebuild"
        );

        // Verify raycast hits the newly streamed box and gravity volume samples 0.25g!
        let snap_after = store.snapshot_spatial();
        let hit = snap_after
            .ray_cast(
                Vec3::new(8.0 * 32.0 + 2.0, 5.0, 2.0),
                Vec3::new(8.0 * 32.0 + 2.0, -1.0, 2.0),
                QueryFilter::default(),
            )
            .expect("ray must hit newly streamed box in cell [8, 0]");
        assert_eq!(hit.entity, 900_000);
        let g = snap_after.sample_gravity_point(
            Vec3::new(8.0 * 32.0 + 10.0, 2.0, 10.0),
            Vec3::new(0.0, -9.81, 0.0),
        );
        assert!((g.gravity_scale - 0.25).abs() < 1e-4);
        assert_eq!(g.volume, Some(900_500));

        // Stream out cell [8, 0]: O(1) drop, zero dirty cell rebuilds!
        let rebuilds_before_evict = store.metrics.dirty_cell_rebuilds;
        store.stream_out_cell([8, 0], &[]);
        store.flush_dirty_cells(None);
        assert_eq!(store.metrics.resident_cells, 64);
        assert_eq!(store.metrics.dirty_cell_rebuilds, rebuilds_before_evict);
        assert_eq!(store.metrics.cells_streamed_out, 1);

        let snap_evicted = store.snapshot_spatial();
        assert!(
            snap_evicted
                .ray_cast(
                    Vec3::new(8.0 * 32.0 + 2.0, 5.0, 2.0),
                    Vec3::new(8.0 * 32.0 + 2.0, -1.0, 2.0),
                    QueryFilter::default(),
                )
                .is_none(),
            "evicted cell colliders must disappear immediately"
        );
        let g_after = snap_evicted.sample_gravity_point(
            Vec3::new(8.0 * 32.0 + 10.0, 2.0, 10.0),
            Vec3::new(0.0, -9.81, 0.0),
        );
        assert!((g_after.gravity_scale - 1.0).abs() < 1e-4);
        assert_eq!(g_after.volume, None);
        drop(snap_before);
    }

    #[test]
    fn rebase_shifts_all_cells_in_place_preserving_raycast_and_bounds() {
        let mut store = PhysicsStorage::new([0, 0]);
        store.stream_in_cell(make_cell_payload([2, 1], 10_000, 5));
        store.flush_dirty_cells(None);

        // Rebase origin by +[2, 1] => shift = (+64, 0, +32), so world coordinates subtract (64, 0, 32).
        let shift = Vec3::new(64.0, 0.0, 32.0);
        store.rebase([2, 1], shift);
        assert_eq!(store.metrics.rebases, 1);

        let snap = store.snapshot_spatial();
        let hit = snap
            .ray_cast(
                Vec3::new(2.0, 5.0, 2.0),
                Vec3::new(2.0, -1.0, 2.0),
                QueryFilter::default(),
            )
            .expect("rebased box should now sit at local (2, 0.5, 2)");
        assert_eq!(hit.entity, 10_000);
        assert!((hit.point.y - 1.0).abs() < 1e-3);
    }
}
