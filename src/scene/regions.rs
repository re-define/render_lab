//! File-backed world directory. Only interactive rows enter the simulation.
use super::{Entity, Id, World};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

mod actors;
pub use actors::ActorDrivers;
mod archive;
mod catalog;
mod coarse;
mod interest;
mod io;
mod lifecycle;
pub mod pack;
mod staging;
pub use lifecycle::PlacementState;
pub(super) mod origin;
mod overlays;
mod proxy_membership;
mod publication;
use proxy_membership::{ProxyMembership, key_bounds};
mod prefab;
pub use prefab::{PlacementLease, PrefabReferences, WeakPlacement, member_ref, placement_member};
mod terrain;
mod visual;
pub use archive::{Placement, Prototype, WorldIndex};
pub use origin::RebaseRoot;
pub use overlays::{Changes, Override};
use terrain::DecodedPage;
pub use visual::{ClusterLoader, VisualAsset, VisualPart, VisualSector, register_cluster_loader};

pub(crate) const FIRST: Id = crate::scene::id::REGION_PLACEMENT_FIRST;
const PAGE_ROWS: usize = 128;
/// Delta emitted by World Partition (`Residency`) whenever regional placements stream in,
/// hibernate, or are destroyed, allowing the dedicated physics thread to incrementally update
/// its cell-partitioned spatial acceleration without stopping or cloning `World`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionStreamDelta {
    Activated { cell: [i64; 2], ids: Vec<Id> },
    Hibernated { ids: Vec<Id> },
    Destroyed { ids: Vec<Id> },
}

pub const CELL: f32 = 32.;
/// Opt-out tag for self-contained persistent rigid bodies inside walled persistent arenas
/// that do not roam across regional cells or require `actor_radius` NPC/contact promotion.
pub const LOCAL_SIMULATION: &str = "engine.regions.local_simulation";
/// Per-instance horizon cull & 2D cell-coverage cutover setting for distant regional HLOD meshes
/// whose vertex `uv.y` carries [`pack_hlod_cell`].
pub const REGIONAL_HLOD: &str = "engine.regions.hlod";
/// Width inside the visual radius over which cell-owned cluster detail replaces the district mesh.
pub const HLOD_HANDOFF: &str = "engine.regions.hlod_handoff_m";

pub(crate) fn cell_pattern([x, z]: [i64; 2]) -> u32 {
    (x as u32)
        .wrapping_mul(73856093)
        .wrapping_add((z as u32).wrapping_mul(19349663))
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionalHlod {
    pub horizon: f32,
}

/// Pack 2D cell coordinates `(dx, dz)` relative to an HLOD mesh's local origin (`[-2048, 2047]`,
/// i.e. `±65.5 km` at `32 m` cells) into an exact non-negative 24-bit integer float for `uv.y`.
pub const fn pack_hlod_cell(dx: i32, dz: i32) -> f32 {
    debug_assert!(dx >= -2048 && dx < 2048 && dz >= -2048 && dz < 2048);
    (((dx + 2048) << 12) | ((dz + 2048) & 0xfff)) as f32
}
use crate::config::regions::{self as settings, Regions};

pub fn cell_offset(cell: [i64; 2], origin: [i64; 2]) -> Vec3 {
    Vec3::new(
        (cell[0] as i128 - origin[0] as i128) as f32 * CELL,
        0.,
        (cell[1] as i128 - origin[1] as i128) as f32 * CELL,
    )
}
fn absolute(origin: [i64; 2], relative: [i64; 2]) -> [i64; 2] {
    [
        origin[0].saturating_add(relative[0]),
        origin[1].saturating_add(relative[1]),
    ]
}
fn tile(p: Vec3) -> [i64; 2] {
    [(p.x / CELL).floor() as i64, (p.z / CELL).floor() as i64]
}
fn distance2(a: Vec3, b: Vec3) -> f32 {
    (a.x - b.x).powi(2) + (a.z - b.z).powi(2)
}
pub(crate) fn within_visual_radius(eye: Vec3, position: Vec3, radius: f32) -> bool {
    distance2(eye, position) <= radius * radius
}
/// Local-space contact bounding box used by region spatial indexing without importing `physics`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ContactBox {
    pub center: Vec3,
    pub half_extents: Vec3,
}

impl ContactBox {
    pub(super) fn box_transform(self, model: Mat4) -> Mat4 {
        model
            * Mat4::from_scale_rotation_translation(
                self.half_extents * 2.,
                glam::Quat::IDENTITY,
                self.center,
            )
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct RawBoxCollider {
    center: Vec3,
    half_extents: Vec3,
}
impl Default for RawBoxCollider {
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
        }
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct RawCapsule {
    radius: f32,
    height: f32,
}
impl Default for RawCapsule {
    fn default() -> Self {
        Self {
            radius: 0.35,
            height: 1.8,
        }
    }
}

/// Union supported contact shapes in the entity frame before projecting into the page.
pub(super) fn contact_shape(e: &Entity) -> Result<Option<ContactBox>> {
    use crate::scene::keys::{CAPSULE, COLLIDER, HEIGHTFIELD};
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    if let Some(v) = e.components.get(COLLIDER) {
        let shape = RawBoxCollider::deserialize(v)?;
        ensure!(
            shape.center.is_finite()
                && shape.half_extents.is_finite()
                && shape.half_extents.min_element() > 0.,
            "invalid collider bounds"
        );
        lo = shape.center - shape.half_extents;
        hi = shape.center + shape.half_extents;
    }
    if let Some(v) = e.components.get(CAPSULE) {
        let capsule = RawCapsule::deserialize(v)?;
        ensure!(
            capsule.radius.is_finite()
                && capsule.radius > 0.
                && capsule.height.is_finite()
                && capsule.height >= 2. * capsule.radius,
            "invalid upright capsule"
        );
        lo = lo.min(Vec3::new(-capsule.radius, 0., -capsule.radius));
        hi = hi.max(Vec3::new(capsule.radius, capsule.height, capsule.radius));
    }
    if let Some(v) = e.components.get(HEIGHTFIELD) {
        let h = terrain::RegionHeightField::deserialize(v)?;
        h.validate()?;
        let (h_lo, h_hi) = h.local_bounds();
        lo = lo.min(h_lo);
        hi = hi.max(h_hi);
    }
    if let Some(source) = e.components.get(terrain::SOURCE) {
        let source: terrain::FieldSource = serde_json::from_value(source.clone())?;
        let extent = source.extent()?;
        lo = lo.min(Vec3::new(0., source.height_range[0], 0.));
        hi = hi.max(Vec3::new(extent.x, source.height_range[1], extent.y));
    }
    Ok(lo.is_finite().then(|| ContactBox {
        center: (lo + hi) * 0.5,
        half_extents: (hi - lo) * 0.5,
    }))
}
/// Mark an interactive placement as an independently migrating simulation actor.
pub const REGIONAL_ACTOR: &str = "engine.regions.actor";

fn actor_template(entity: &Entity) -> bool {
    if entity
        .components
        .get(REGIONAL_ACTOR)
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return true;
    }
    [
        crate::scene::keys::CHARACTER_BODY,
        crate::scene::keys::LINEAR_BODY,
    ]
    .iter()
    .any(|&key| entity.components.contains_key(key))
}
fn regional_actor(p: &Prototype) -> bool {
    actor_template(&p.entity)
}
/// Optional render binding for an actor drawn by the region instance batch.
/// Stored alongside simulation state so its last pose survives demotion and migration.
pub const PROXY_MESH: &str = "engine.regions.proxy_mesh";
fn prototype_shapes(prototypes: &[Prototype]) -> Result<Vec<Option<ContactBox>>> {
    prototypes
        .iter()
        .map(|p| contact_shape(&p.entity))
        .collect()
}
fn footprint(shape: Option<ContactBox>, model: Mat4) -> [f32; 4] {
    let (center, ext) = if let Some(shape) = shape {
        let m = shape.box_transform(model);
        (
            m.w_axis.truncate(),
            (m.x_axis.abs() + m.y_axis.abs() + m.z_axis.abs()).truncate() * 0.5,
        )
    } else {
        (model.w_axis.truncate(), Vec3::ZERO)
    };
    [
        center.x - ext.x,
        center.z - ext.z,
        center.x + ext.x,
        center.z + ext.z,
    ]
}
fn bounds_distance2(bounds: [f32; 4], source: Vec3) -> f32 {
    let dx = source.x - source.x.clamp(bounds[0], bounds[2]);
    let dz = source.z - source.z.clamp(bounds[1], bounds[3]);
    dx * dx + dz * dz
}
fn intersects(bounds: [f32; 4], source: Vec3, radius: f32) -> bool {
    bounds_distance2(bounds, source) <= radius * radius
}
fn spatial_cells(b: [f32; 4]) -> Option<Vec<[i64; 2]>> {
    let lo = tile(Vec3::new(b[0], 0., b[1]));
    let hi = tile(Vec3::new(b[2], 0., b[3]));
    let width = (hi[0] as i128 - lo[0] as i128) + 1;
    let height = (hi[1] as i128 - lo[1] as i128) + 1;
    // Very broad shapes use a bounded secondary list instead of expanding every touched tile.
    if width > 64 || height > 64 || width * height > 64 {
        return None;
    }
    Some(
        (lo[0]..=hi[0])
            .flat_map(|x| (lo[1]..=hi[1]).map(move |z| [x, z]))
            .collect(),
    )
}
fn visit(p: Vec3, radius: f32, origin: [i64; 2], mut f: impl FnMut([i64; 2])) {
    let lo = absolute(origin, tile(p - Vec3::splat(radius)));
    let hi = absolute(origin, tile(p + Vec3::splat(radius)));
    for x in lo[0]..=hi[0] {
        for z in lo[1]..=hi[1] {
            f([x, z]);
        }
    }
}

#[derive(Clone)]
pub(super) struct LiveRow {
    birth: u64,
    prototype: u32,
    original: Entity,
    shape: Option<ContactBox>,
    members: Vec<(Id, Entity)>,
}
#[derive(Clone, Copy, PartialEq)]
pub struct Proxy {
    /// Lower XZ corner of a cell whose entire representation shares a distance cut.
    pub interest_cell: Option<[f32; 2]>,
    pub appearance: crate::scene::Appearance,
    pub id: Id,
    pub mesh: Id,
    pub model: Mat4,
}
impl Proxy {
    pub(crate) fn visible_from(&self, eye: Vec3, radius: f32) -> bool {
        if let Some([x, z]) = self.interest_cell {
            intersects([x, z, x + CELL, z + CELL], eye, radius)
        } else {
            within_visual_radius(eye, self.model.w_axis.truncate(), radius)
        }
    }
}
/// Published placement rows share an integer anchor, independently of the current simulation origin.
#[derive(Default)]
pub struct ProxyBlock {
    pub cell: [i64; 2],
    rows: Box<[Proxy]>,
    pub(crate) image_ink: bool,
    identities: std::sync::OnceLock<ProxyIdentities>,
}

// The coarse identity directory in each temporal snapshot references these immutable page indices.
struct ProxyIdentities {
    rows: Vec<usize>,
    buckets: Vec<Id>,
}
impl ProxyBlock {
    pub fn new(cell: [i64; 2], rows: impl Into<Box<[Proxy]>>) -> Arc<Self> {
        let rows = rows.into();
        Arc::new(Self {
            cell,
            image_ink: rows.iter().any(|r| r.appearance.image_ink()),
            rows,
            identities: Default::default(),
        })
    }
    pub(crate) fn identity_bucket(id: Id) -> Id {
        id >> 8
    }
    fn identities(&self) -> &ProxyIdentities {
        self.identities.get_or_init(|| {
            let mut rows: Vec<_> = (0..self.len()).collect();
            rows.sort_unstable_by_key(|&i| (self[i].id, i));
            let mut buckets = Vec::new();
            for &row in &rows {
                let bucket = Self::identity_bucket(self[row].id);
                if buckets.last() != Some(&bucket) {
                    buckets.push(bucket);
                }
            }
            ProxyIdentities { rows, buckets }
        })
    }
    pub(crate) fn identity_buckets(&self) -> &[Id] {
        &self.identities().buckets
    }
    pub(crate) fn find_row(&self, id: Id, mesh: Option<Id>) -> Option<usize> {
        let rows = &self.identities().rows;
        let end = rows.partition_point(|&row| self[row].id <= id);
        rows[..end]
            .iter()
            .rev()
            .copied()
            .take_while(|&row| self[row].id == id)
            .find(|&row| mesh.is_none_or(|tag| self[row].mesh == tag))
    }
    pub fn in_frame(&self, origin: [i64; 2]) -> impl Iterator<Item = Proxy> + '_ {
        let offset = cell_offset(self.cell, origin);
        self.iter().map(move |proxy| proxy.translated(offset))
    }
}
impl std::ops::Deref for ProxyBlock {
    type Target = [Proxy];
    fn deref(&self) -> &[Proxy] {
        &self.rows
    }
}
impl Proxy {
    fn translated(mut self, offset: Vec3) -> Self {
        self.model.w_axis += offset.extend(0.);
        if let Some(cell) = &mut self.interest_cell {
            cell[0] += offset.x;
            cell[1] += offset.z;
        }
        self
    }
}
pub type ProxySet = Arc<Vec<Arc<ProxyBlock>>>;
/// Lightweight motion for distant render representatives. The callback receives clock
/// seconds and distance beyond the simulation retention radius; live actors use their solver.
#[derive(Clone, Copy)]
pub struct ProxyMotion {
    pub key: &'static str,
    pub accepts: fn(Id) -> bool,
    pub sample: fn(&mut Proxy, f64, f32),
}
impl World {
    /// Register a policy when building or restoring a world, before opening residency.
    pub fn register_proxy_motion(&mut self, policy: ProxyMotion) {
        if !self
            .partition
            .proxy_motion
            .iter()
            .any(|p| p.key == policy.key)
        {
            self.partition.proxy_motion.push(policy);
        }
    }
}
/// Exclusive wall-clock stages of one residency update, in microseconds.
#[derive(Default, Clone, Copy, Debug, Serialize)]
pub struct ResidencyTimings {
    pub catalog: u64,
    pub visual_interest: u64,
    pub contact_interest: u64,
    pub page_io: u64,
    pub candidates: u64,
    pub activate: u64,
    pub hibernate: u64,
    pub readiness: u64,
    pub proxy_pages: u64,
    pub proxy_motion: u64,
    pub coverage: u64,
    pub visual_packages: u64,
}
#[derive(Default, Clone, Copy, Debug, Serialize)]
pub struct Counts {
    /// Cells intersecting camera interest in the horizontal plane, including the boundary.
    pub visual_cells: usize,
    pub detailed_cells: usize,
    /// Some visible cells have only a subset of fine pages and no usable aggregate.
    pub partial_cells: usize,
    /// Camera-interest cells without a ready placement page or a coarse representation.
    pub uncovered_cells: usize,
    /// Eligible activation and hibernation work left by this tick’s row/time limits.
    pub deferred_rows: usize,
    pub pages_dispatched: usize,
    pub pages_published: usize,
    pub published_bytes: usize,
    pub actor_migrations: usize,
    pub blocked_actors: usize,
    pub coarse_cells: usize,
    pub pages: usize,
    pub pending: usize,
    pub failed_pages: usize,
    pub missing_visual: usize,
    pub active: usize,
    pub proxies: usize,
    pub payload_bytes: usize,
    pub visual_sectors: usize,
    pub missing_visual_sectors: usize,
    /// Raw position, normal, UV and index bytes in active visual packages.
    pub visual_sector_bytes: usize,
    /// Number of decoded coarse proxy rows in resident packages.
    pub coarse_package_rows: usize,
    pub page_descriptors: usize,
    pub missing_page_sectors: usize,
    pub cpu_staging_bytes: usize,
    pub cpu_staging_peak_bytes: usize,
    pub cpu_staging_deferred: usize,
    pub prefetched_contact_pages: usize,
    /// Visible proxy pages whose authored rows were checked against live and saved entities this tick.
    pub proxy_pages_checked: usize,
    pub advance_us: u64,
    pub stages_us: ResidencyTimings,
    pub activated: usize,
    pub hibernated: usize,
}
struct ProxyPage {
    // Only keyed placements can disappear in response to a live entity or saved override.
    keys: Option<[Id; 2]>,
    omitted: Vec<Id>,
    rows: Arc<ProxyBlock>,
    animated: Vec<(Proxy, ProxyMotion)>,
}
#[derive(Default)]
struct SectorGrid {
    sectors: BTreeMap<[i64; 2], BTreeMap<[i64; 2], Vec<usize>>>,
}
impl SectorGrid {
    // Spatial query buckets are independent of a world's on-disk pack dimensions.
    const BUCKET_CELLS: i64 = 8;
    fn insert(&mut self, tile: [i64; 2], page: usize) {
        self.sectors
            .entry(tile.map(|a| a.div_euclid(Self::BUCKET_CELLS)))
            .or_default()
            .entry(tile)
            .or_default()
            .push(page);
    }
    fn set(&mut self, tile: [i64; 2], page: usize, add: bool) {
        if add {
            self.insert(tile, page);
            return;
        }
        let key = tile.map(|a| a.div_euclid(Self::BUCKET_CELLS));
        if let Some(bucket) = self.sectors.get_mut(&key) {
            if let Some(rows) = bucket.get_mut(&tile) {
                rows.retain(|&i| i != page);
                if rows.is_empty() {
                    bucket.remove(&tile);
                }
            }
            if bucket.is_empty() {
                self.sectors.remove(&key);
            }
        }
    }
    fn pages(&self, tile: [i64; 2]) -> &[usize] {
        self.sectors
            .get(&tile.map(|a| a.div_euclid(Self::BUCKET_CELLS)))
            .and_then(|s| s.get(&tile))
            .map_or(&[], Vec::as_slice)
    }
    fn within(&self, p: Vec3, radius: f32, origin: [i64; 2], mut emit: impl FnMut(&[usize])) {
        let lo = absolute(origin, tile(p - Vec3::splat(radius)));
        let hi = absolute(origin, tile(p + Vec3::splat(radius)));
        self.within_cells(lo, hi, |_, pages| emit(pages));
    }
    fn within_cells(&self, lo: [i64; 2], hi: [i64; 2], mut emit: impl FnMut([i64; 2], &[usize])) {
        let a = lo.map(|v| v.div_euclid(Self::BUCKET_CELLS));
        let b = hi.map(|v| v.div_euclid(Self::BUCKET_CELLS));
        for x in a[0]..=b[0] {
            for (_, sector) in self.sectors.range([x, a[1]]..=[x, b[1]]) {
                for (cell, pages) in sector.range([lo[0], i64::MIN]..=[hi[0], i64::MAX]) {
                    if (lo[1]..=hi[1]).contains(&cell[1]) {
                        emit(*cell, pages);
                    }
                }
            }
        }
    }
}
struct PageInterest<'a> {
    views: &'a [Vec3],
    actors: &'a [Vec3],
    wanted: &'a BTreeSet<usize>,
    current_contact: &'a BTreeSet<usize>,
    contact: &'a BTreeSet<usize>,
    visual: &'a std::collections::HashSet<usize>,
}

pub struct Residency {
    policy: Regions,
    index: Arc<WorldIndex>,
    scenery: visual::VisualStream,
    coarse_stream: coarse::CoarseStream,
    catalog: catalog::Catalog,
    staging: staging::Budget,
    shapes: BTreeMap<u32, Option<ContactBox>>,
    leases: BTreeMap<Id, std::sync::Weak<()>>,
    previous_actors: actors::ActorContacts,
    actor_scratch: actors::ActorContacts,
    previous_views: Vec<Vec3>,
    predicted_views: Vec<Vec3>,
    predicted_contacts: Vec<Vec3>,
    origin: [i64; 2],
    jobs: io::Loader<Vec<(usize, Arc<archive::Region>)>, DecodedPage>,
    requests: staging::Requests,
    dep_manager: pack::PackageDependencyManager,
    dep_tickets: BTreeMap<usize, pack::LoadTicket>,
    pages: BTreeMap<usize, DecodedPage>,
    proxy_pages: BTreeMap<usize, ProxyPage>,
    proxy_membership: ProxyMembership,
    coarse_pages: BTreeMap<[i64; 2], ProxyPage>,
    overrides: Arc<ProxyBlock>,
    proxies: ProxySet,
    counts: Counts,
    coverage_holes: Arc<[[i32; 2]]>,
    visible_cells: BTreeSet<[i64; 2]>,
}
fn unchanged_fields(e: &Entity, orig: &Entity) -> bool {
    fn same_asset<T>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
    // Exhaustive: every new entity field must participate before skipping a durable comparison.
    let Entity {
        name,
        parent,
        local,
        instance,
        mesh,
        surface_vertices,
        geometry_assets,
        texture,
        texture_pages,
        material,
        material_instance,
        light,
        skin,
        skin_binding,
        animation,
        meshlets,
        hierarchy,
        topology,
        plant,
        components: _,
    } = e;
    name == &orig.name
        && parent == &orig.parent
        && local == &orig.local
        && instance == &orig.instance
        && same_asset(mesh, &orig.mesh)
        && same_asset(surface_vertices, &orig.surface_vertices)
        && same_asset(geometry_assets, &orig.geometry_assets)
        && same_asset(texture, &orig.texture)
        && same_asset(texture_pages, &orig.texture_pages)
        && material == &orig.material
        && material_instance == &orig.material_instance
        && light == &orig.light
        && skin == &orig.skin
        && skin_binding == &orig.skin_binding
        && same_asset(animation, &orig.animation)
        && same_asset(meshlets, &orig.meshlets)
        && same_asset(hierarchy, &orig.hierarchy)
        && same_asset(topology, &orig.topology)
        && same_asset(plant, &orig.plant)
}

fn unchanged_with_pool(
    id: Id,
    e: &Entity,
    orig: &Entity,
    pool: &super::pool::TypedPool,
) -> Result<bool> {
    if !unchanged_fields(e, orig) {
        return Ok(false);
    }
    if !pool.has_any_for_entity(id) {
        return Ok(e.components == orig.components);
    }
    for key in orig.components.keys() {
        let expected = orig.components.get(key);
        let current = match pool.raw_json(key, id)? {
            Some(v) => Some(v),
            None => e.components.get(key),
        };
        if current != expected {
            return Ok(false);
        }
    }
    for key in e.components.keys() {
        if !orig.components.contains_key(key) {
            return Ok(false);
        }
    }
    for key in pool.entity_keys(id) {
        if !orig.components.contains_key(key) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn changed(id: Id, row: &LiveRow, world: &World) -> Result<Option<Option<Override>>> {
    let Some(e) = world.entities.get(&id) else {
        return Ok(Some(None));
    };
    let members = prefab::checkpoint(world, &row.members)?;
    if members.is_empty() && unchanged_with_pool(id, e, &row.original, &world.entities.pool)? {
        return Ok(None);
    }
    let exported = world
        .entities
        .export_entity(id)?
        .unwrap_or_else(|| e.clone());
    Ok(Some(Some(Override {
        origin: world.region_origin,
        prototype: row.prototype,
        authored: row.original.local,
        contact_original: world
            .regions
            .as_ref()
            .is_some_and(|i| i.shared(row.prototype).is_none_or(Prototype::contact_only))
            .then(|| row.original.clone()),
        entity: exported,
        members,
    })))
}
impl World {
    /// Current ownership, including a migrated placement whose simulated entity is dormant.
    pub fn region_actor_cell(&self, actor: Id) -> Option<[i64; 2]> {
        self.partition
            .actor_owners
            .get(&actor)
            .copied()
            .or_else(|| {
                let delta = self.region_changes.records.get(&actor)?.as_ref()?;
                self.regions
                    .as_ref()?
                    .is_actor(delta.prototype)
                    .then(|| absolute(delta.origin, tile(delta.entity.local.w_axis.truncate())))
            })
    }
    /// Inspect live or dormant component state in its saved local frame, including its integer origin.
    /// Copies typed component values only when a caller requests a diagnostic snapshot.
    pub fn inspect_region_actor(&self, id: Id) -> Result<Option<([i64; 2], Entity)>> {
        if let Some(live) = self.partition.live.get(&id)
            && self
                .regions
                .as_ref()
                .context("missing region directory")?
                .is_actor(live.prototype)
        {
            return Ok(self
                .entities
                .export_entity(id)?
                .map(|e| (self.region_origin, e)));
        }
        Ok(self
            .region_changes
            .records
            .get(&id)
            .and_then(Option::as_ref)
            .and_then(|d| {
                self.regions
                    .as_ref()?
                    .is_actor(d.prototype)
                    .then(|| (d.origin, d.entity.clone()))
            }))
    }
    pub fn active_region_actors(&self) -> impl Iterator<Item = Id> + '_ {
        self.partition
            .actor_owners
            .keys()
            .copied()
            .filter(|id| self.partition.live.contains_key(id))
    }
    pub fn live_actors_in_cell(&self, cell: [i64; 2]) -> impl Iterator<Item = Id> + '_ {
        self.partition
            .actor_members
            .get(&cell)
            .into_iter()
            .flat_map(|ids| ids.iter().copied())
    }
    fn set_actor_cell(&mut self, id: Id, cell: Option<[i64; 2]>) -> bool {
        let old = self.partition.actor_owners.get(&id).copied();
        if old == cell {
            return false;
        }
        if let Some(old) = old {
            self.partition.actor_owners.remove(&id);
            if let Some(members) = self.partition.actor_members.get_mut(&old) {
                members.remove(&id);
                if members.is_empty() {
                    self.partition.actor_members.remove(&old);
                }
            }
        }
        if let Some(new) = cell {
            self.partition.actor_owners.insert(id, new);
            self.partition
                .actor_members
                .entry(new)
                .or_default()
                .insert(id);
            self.entities.relocate_region(id, Some(new));
            if let Some(group) = self.partition.live.group_of(id) {
                self.partition.live.relocate(
                    id,
                    super::StorageGroup {
                        region: Some(new),
                        signature: group.signature,
                    },
                );
            }
            let members: Vec<Id> = self.placement_members(id).collect();
            for member in members {
                self.entities.relocate_region(member, Some(new));
            }
        }
        old.is_some() && cell.is_some()
    }
    pub fn region_cell_at(&self, position: Vec3) -> [i64; 2] {
        absolute(self.region_origin, tile(position))
    }
    pub fn region_contact_ready(&self, actor: Id) -> bool {
        !self.partition.waiting
            && !self
                .partition
                .blocked
                .contains(&prefab::owner(actor).unwrap_or(actor))
    }
    /// Enable or disable recording [`RegionStreamDelta`] entries during placement activation,
    /// hibernation, and destruction for asynchronous physics streaming synchronization.
    pub fn set_track_region_stream_deltas(&mut self, enabled: bool) {
        self.partition.track_stream_deltas = enabled;
        if !enabled {
            self.partition.stream_deltas.clear();
        }
    }
    /// Drain accumulated World Partition placement deltas recorded since the previous call.
    pub fn drain_region_stream_deltas(&mut self) -> Vec<RegionStreamDelta> {
        std::mem::take(&mut self.partition.stream_deltas)
    }
    /// Actors currently gated on surrounding contact-page readiness.
    pub fn region_blocked_actors(&self) -> &std::collections::BTreeSet<Id> {
        &self.partition.blocked
    }
    /// True when global region contact loading is waiting for contact pages.
    pub fn region_waiting(&self) -> bool {
        self.partition.waiting
    }
    pub(super) fn saved_region_changes(&self) -> Result<Changes> {
        let mut changes = (*self.region_changes).clone();
        for (&id, live) in &self.partition.live {
            if let Some(value) = changed(id, live, self)? {
                changes.insert(id, value);
            } else {
                changes.remove(&id);
            }
        }
        Ok(changes)
    }
    fn invalidate_region_bindings(&mut self, id: Id) {
        for key in [
            crate::scene::keys::COLLIDER,
            crate::scene::keys::HEIGHTFIELD,
            crate::scene::keys::CAPSULE,
            crate::scene::keys::GRAVITY_VOLUME,
        ] {
            if self.entities.has_component(id, key) {
                self.binding_changed(key);
            }
        }
    }
    pub(super) fn validate_regions(&self) -> Result<()> {
        if let Some(index) = &self.regions {
            index.validate()?;

            ensure!(
                self.entities.keys().all(|id| *id < FIRST
                    || self.partition.live.contains_key(id)
                    || prefab::owner(*id)
                        .is_some_and(|root| self.partition.live.contains_key(&root))
                    || self.partition.visual_rows.contains(id)),
                "persistent entity overlaps placement ID range"
            );
            for (&id, v) in &self.region_changes.records {
                ensure!(
                    (FIRST..(1u64 << 63)).contains(&id)
                        && v.as_ref().is_none_or(|d| (d.prototype as usize)
                            < index.prototype_count
                            && d.members.keys().all(|&slot| slot > 0
                                && index
                                    .prefabs
                                    .get(&d.prototype)
                                    .is_some_and(|m| usize::from(slot) <= m.len()))
                            && d.entity.local.is_finite()
                            && d.authored.is_finite()),
                    "invalid region override"
                );
            }
        } else {
            ensure!(self.region_changes.is_empty(), "missing region index");
        }
        Ok(())
    }
}
fn actor_position(world: &World, mut id: Id) -> Vec3 {
    let mut p = Vec3::ZERO;
    loop {
        let e = &world.entities[&id];
        p = e.local.transform_point3(p);
        let Some(parent) = e.parent else { return p };
        id = parent;
    }
}
impl Residency {
    /// Mandatory CPU representation and the controlled traveler's declared contacts.
    pub(crate) fn open_runtime(world: &mut World) -> Result<Option<Self>> {
        if let Some(index) = &mut world.regions
            && index.has_inline_pages()
        {
            Arc::make_mut(index).package_page_directory()?;
        }
        Self::open(world)
    }
    /// Coarse coverage allows decoration and simulation outside the interaction area to arrive later.
    pub(crate) fn spawn_ready(&self, world: &World, traveler: Option<Id>) -> bool {
        self.counts.missing_page_sectors == 0
            && self.counts.missing_visual_sectors == 0
            && self.counts.partial_cells == 0
            && self.counts.uncovered_cells == 0
            && !world.partition.waiting
            && traveler.is_none_or(|id| world.region_contact_ready(id))
    }

    pub fn open(world: &World) -> Result<Option<Self>> {
        let Some(index) = world.regions.clone() else {
            return Ok(None);
        };
        index.validate()?;
        let catalog = catalog::Catalog::open(index.clone())?;
        let shapes = index
            .prototypes
            .iter()
            .enumerate()
            .map(|(i, p)| (i as u32, p))
            .chain(index.extra_prototypes.iter().map(|(&i, p)| (i, p)))
            .map(|(i, p)| Ok((i, contact_shape(&p.entity)?)))
            .collect::<Result<_>>()?;
        let policy = Regions::load()?;
        let files = index.clone();
        let jobs = io::Loader::new(move |batch, out| files.read_batch(batch, out))?;
        Ok(Some(Self {
            policy,
            catalog,
            staging: staging::Budget {
                limit: policy.cpu_staging_mib << 20,
                ..Default::default()
            },
            shapes,
            leases: Default::default(),
            previous_actors: Default::default(),
            actor_scratch: Default::default(),
            previous_views: Vec::new(),
            predicted_views: Vec::new(),
            predicted_contacts: Vec::new(),
            origin: world.region_origin,
            coarse_stream: coarse::CoarseStream::open(index.clone())?,
            scenery: visual::VisualStream::open(index.clone())?,
            index,
            jobs,
            requests: Default::default(),
            dep_manager: Default::default(),
            dep_tickets: Default::default(),
            pages: Default::default(),
            proxy_pages: Default::default(),
            proxy_membership: Default::default(),
            coarse_pages: Default::default(),
            overrides: Default::default(),
            proxies: Default::default(),
            counts: Default::default(),
            coverage_holes: Default::default(),
            visible_cells: Default::default(),
        }))
    }
    pub fn proxies(&self) -> ProxySet {
        self.proxies.clone()
    }
    pub(crate) fn coverage_holes(&self) -> Arc<[[i32; 2]]> {
        self.coverage_holes.clone()
    }
    pub fn visible_cells(&self) -> &BTreeSet<[i64; 2]> {
        &self.visible_cells
    }
    pub fn counts(&self) -> Counts {
        self.counts
    }
    /// Page digests and the last read error for currently wanted pages awaiting recovery.
    pub fn page_errors(&self) -> impl Iterator<Item = (&str, &anyhow::Error)> {
        self.requests
            .failures
            .iter()
            .map(|(&id, (_, error))| (self.catalog.descriptors[&id].digest.as_str(), error))
            .chain(
                self.catalog
                    .requests
                    .failures
                    .iter()
                    .map(|(&i, (_, e))| (self.index.shards[i].key.as_str(), e)),
            )
            .chain(self.scenery.errors())
            .chain(
                self.coarse_stream
                    .requests
                    .failures
                    .iter()
                    .map(|(&i, (_, e))| (self.index.packages[i].key.as_str(), e)),
            )
    }
    pub(crate) fn rebase(&mut self, origin: [i64; 2]) {
        if origin == self.origin {
            return;
        }
        let shift = cell_offset(origin, self.origin);
        for p in &mut self.previous_actors.points {
            *p -= shift;
        }
        for p in &mut self.previous_views {
            *p -= shift;
        }
        self.origin = origin;
    }
    fn publish_proxy_blocks(&mut self) {
        let mut blocks: Vec<_> = self
            .proxy_pages
            .values()
            .chain(self.coarse_pages.values())
            .map(|page| page.rows.clone())
            .collect();
        if !self.overrides.is_empty() {
            blocks.push(self.overrides.clone());
        }
        self.proxies = Arc::new(blocks);
    }
    /// Camera and simulation sources are independent. This operation never waits for disk or GPU.
    pub fn advance(&mut self, world: &mut World, views: &[Vec3], actors: &[Vec3]) -> Result<()> {
        self.advance_at(world, views, actors, Instant::now())
    }
    fn advance_at(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[Vec3],
        now: Instant,
    ) -> Result<()> {
        ensure!(
            views.iter().chain(actors).all(|p| p.is_finite()),
            "non-finite world interest"
        );
        self.previous_actors.clear();
        self.previous_views.clear();
        self.predicted_views.clear();
        self.predicted_contacts.clear();
        let mut focus = self.focus_sources(world, views);
        focus.points.extend_from_slice(actors);
        self.update(
            world,
            views,
            actors,
            &actors::ActorContacts::default(),
            &focus,
            now,
        )
    }
    fn service_pages(
        &mut self,
        world: &mut World,
        interest: PageInterest<'_>,
        now: Instant,
    ) -> Result<(usize, usize, usize)> {
        let PageInterest {
            views,
            actors,
            wanted,
            current_contact,
            contact,
            visual,
        } = interest;
        let (mut pages_published, mut published_bytes) = (0, 0);
        self.requests.failures.retain(|id, _| wanted.contains(id));
        for (id, result) in self.jobs.replies.try_iter() {
            self.requests.complete(&mut self.staging, id);
            let ticket = self.dep_tickets.remove(&id);
            if wanted.contains(&id) {
                let committed = result.and_then(|rows| {
                    if let Some(ticket) = ticket {
                        let accepted = self.dep_manager.commit_load(
                            ticket,
                            &rows.dependencies,
                            &rows.payloads,
                            world.assets_mut(),
                        )?;
                        ensure!(accepted, "stale region package ticket");
                    }
                    Ok(rows)
                });
                match committed {
                    Ok(rows) => {
                        pages_published += 1;
                        published_bytes += rows.bytes();
                        self.requests.failures.remove(&id);
                        self.pages.insert(id, rows);
                    }
                    Err(error) => {
                        self.dep_manager.cancel_load(id);
                        self.requests.failures.insert(
                            id,
                            (
                                now.checked_add(Duration::from_millis(self.policy.retry_ms))
                                    .context("region retry deadline overflow")?,
                                error,
                            ),
                        );
                    }
                }
            } else {
                self.dep_manager.cancel_load(id);
            }
        }
        let dep_manager = &mut self.dep_manager;
        self.pages.retain(|&k, _| {
            if wanted.contains(&k) {
                true
            } else {
                dep_manager.unload(k, world.assets_mut());
                false
            }
        });
        // A cold view fills from its nearest cells first. Already resident prefetch pages
        // become drawable when the view moves without another file read.
        let mut requests: Vec<_> = wanted
            .iter()
            .copied()
            .filter(|i| !self.pages.contains_key(i) && self.requests.eligible(*i, now))
            .collect();
        requests.sort_by_cached_key(|&i| {
            let center = cell_offset(self.catalog.descriptors[&i].tile, self.origin)
                + Vec3::new(CELL / 2., 0., CELL / 2.);
            let interactive = contact.contains(&i);
            let d = (if interactive { actors } else { views })
                .iter()
                .map(|p| distance2(*p, center))
                .fold(f32::INFINITY, f32::min);
            (
                !current_contact.contains(&i),
                !interactive,
                !visual.contains(&i),
                d.to_bits(),
            )
        });
        let mut jobs: [Vec<_>; 3] = Default::default();
        for id in requests {
            if self.requests.pending.len() >= self.policy.max_pending_pages {
                break;
            }
            let r = &self.catalog.descriptors[&id];
            let bytes = r.decode_bytes(&self.index)?;
            if self
                .requests
                .admit(&mut self.staging, id, bytes, now, self.policy.retry_ms)
            {
                let rank = if contact.contains(&id) {
                    0
                } else if visual.contains(&id) {
                    1
                } else {
                    2
                };
                self.dep_tickets.insert(id, self.dep_manager.begin_load(id));
                jobs[rank].push((id, r.clone()));
            }
        }
        let pages_dispatched = jobs.iter().map(Vec::len).sum();
        for (priority, batch) in [
            io::Priority::Contact,
            io::Priority::Visible,
            io::Priority::Fine,
        ]
        .into_iter()
        .zip(jobs)
        {
            if !batch.is_empty() {
                self.jobs.submit(priority, batch);
            }
        }
        Ok((pages_published, published_bytes, pages_dispatched))
    }
    fn update(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[Vec3],
        keyed: &actors::ActorContacts,
        focus: &actors::Focus,
        now: Instant,
    ) -> Result<()> {
        let mut stages = ResidencyTimings::default();
        let mut mark = Instant::now();
        let mut lap = || {
            let now = Instant::now();
            let elapsed = now.duration_since(mark).as_micros() as u64;
            mark = now;
            elapsed
        };
        self.rebase(world.region_origin);
        ensure!(
            views.iter().chain(actors).all(|p| p.is_finite()),
            "non-finite world interest"
        );
        let mut pinned_contacts = Vec::new();
        let actors = if focus.leased().is_empty() {
            actors
        } else {
            pinned_contacts.extend_from_slice(actors);
            pinned_contacts.extend_from_slice(focus.leased());
            &pinned_contacts
        };
        let focus = &focus.points[..];
        self.staging.deferred = 0;
        let reach = self.index.visual_radius + self.index.prefetch_margin;
        use catalog::Interest;
        self.catalog.advance(
            &self.index,
            self.origin,
            &[
                (Interest::ViewPrefetch, views, reach),
                (Interest::ViewPrefetch, &self.predicted_views, reach),
                (Interest::Visible, views, self.index.visual_radius),
                (
                    Interest::ContactPrefetch,
                    focus,
                    self.policy.actor_radius
                        + self.policy.contact_prefetch_m
                        + self.policy.retain_radius,
                ),
                (Interest::Contact, actors, self.policy.retain_radius),
                (
                    Interest::ContactPrefetch,
                    &self.predicted_contacts,
                    self.policy.retain_radius,
                ),
            ],
            now,
            &self.policy,
            &mut self.staging,
        )?;
        self.catalog.refresh_view_pages(
            &self.index,
            self.origin,
            views,
            &self.predicted_views,
            reach,
        );
        let changed_cells = self.changed_visual_cells(world);
        self.coarse_stream.advance(
            self.origin,
            views,
            &self.predicted_views,
            now,
            &self.policy,
            &mut self.staging,
        )?;
        stages.catalog = lap();
        let interest::VisualPages {
            visual,
            preload,
            visible_cells,
            visible,
        } = self.visual_interest(world, views, &changed_cells);
        stages.visual_interest = lap();
        let required_sources = actors;
        let interest::ContactPages {
            npc_pages,
            prepared_actors,
            anticipated,
            current_contact,
            contact,
        } = self.contact_interest(world, actors, focus);
        let prefetched_contact_pages = contact.len() - current_contact.len();
        let mut all_sources = Vec::new();
        let actors = if anticipated.is_empty() {
            actors
        } else {
            all_sources.extend_from_slice(actors);
            all_sources.extend(anticipated);
            &all_sources
        };
        let wanted: BTreeSet<_> = contact
            .union(&preload)
            .copied()
            .chain(npc_pages.iter().copied())
            .collect();
        stages.contact_interest = lap();
        let (pages_published, published_bytes, pages_dispatched) = self.service_pages(
            world,
            PageInterest {
                views,
                actors,
                wanted: &wanted,
                current_contact: &current_contact,
                contact: &contact,
                visual: &visual,
            },
            now,
        )?;
        stages.page_io = lap();
        let transitions =
            self.advance_placements(world, actors, focus, npc_pages, &mut stages, &mut lap)?;
        self.update_actor_readiness(
            world,
            required_sources,
            keyed,
            &contact,
            &prepared_actors,
            &transitions,
        );
        stages.readiness = lap();
        let publication::Report {
            missing_visual,
            detailed_cells,
            partial_cells,
            uncovered_cells,
            coarse_cells,
            proxy_pages_checked,
            proxy_pages,
            proxy_motion,
            coverage,
        } = self.publish_proxies(
            world,
            publication::Interest {
                views,
                focus,
                visible,
                visible_cells: &visible_cells,
                changed_cells: &changed_cells,
            },
            &mut lap,
        )?;
        let scenery = self
            .scenery
            .advance(world, views, now, &self.policy, &mut self.staging)?;
        stages.visual_packages = lap();
        self.counts = Counts {
            visual_sectors: scenery.resident,
            missing_visual_sectors: scenery.missing,
            visual_sector_bytes: scenery.bytes,
            coarse_package_rows: self.coarse_stream.resident_rows(),
            visual_cells: visible_cells.len(),
            page_descriptors: self.catalog.descriptors.len(),
            missing_page_sectors: self
                .catalog
                .missing
                .iter()
                .filter(|&&i| {
                    let s = &self.index.shards[i];
                    views.iter().any(|&p| {
                        intersects(
                            s.bounds,
                            p - cell_offset(s.origin, self.origin),
                            self.index.visual_radius,
                        )
                    })
                })
                .count(),
            cpu_staging_bytes: self.staging.used,
            cpu_staging_peak_bytes: self.staging.peak,
            cpu_staging_deferred: self.staging.deferred,
            prefetched_contact_pages,
            deferred_rows: transitions.deferred,
            proxy_pages_checked,
            advance_us: 0,
            stages_us: ResidencyTimings {
                proxy_pages,
                proxy_motion,
                coverage,
                ..stages
            },
            activated: transitions.activated,
            hibernated: transitions.hibernated,
            detailed_cells,
            partial_cells,
            uncovered_cells,
            pages_dispatched,
            pages_published,
            published_bytes,
            actor_migrations: 0,
            blocked_actors: world.partition.blocked.len(),
            coarse_cells,
            pages: self.pages.len(),
            pending: self.catalog.requests.pending.len()
                + self.requests.pending.len()
                + scenery.pending
                + self.coarse_stream.requests.pending.len(),
            failed_pages: self.catalog.requests.failures.len()
                + self.requests.failures.len()
                + scenery.failures
                + self.coarse_stream.requests.failures.len(),
            missing_visual,
            active: world.partition.live.len(),
            proxies: self.proxies.iter().map(|p| p.len()).sum(),
            payload_bytes: self.pages.values().map(DecodedPage::bytes).sum(),
        };
        self.visible_cells = visible_cells;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
