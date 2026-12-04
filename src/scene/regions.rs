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

mod archive;
mod catalog;
mod coarse;
mod lifecycle;
mod staging;
use lifecycle::Activation;
pub use lifecycle::PlacementState;
mod origin;
mod overlays;
mod proxy_membership;
use proxy_membership::{ProxyMembership, key_bounds};
mod prefab;
pub use prefab::{PlacementLease, PrefabReferences, WeakPlacement, member_ref, placement_member};
mod terrain;
mod visual;
pub use archive::{Placement, Prototype, WorldIndex};
pub use origin::RebaseRoot;
pub use overlays::{Changes, Override};
use terrain::DecodedPage;
pub use visual::{VisualAsset, VisualPart, VisualSector};

pub(crate) const FIRST: Id = 1 << 48;
const PAGE_ROWS: usize = 128;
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
use crate::streaming::settings::{self, Regions};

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
/// Union supported contact shapes in the entity frame before projecting into the page.
fn contact_shape(e: &Entity) -> Result<Option<crate::physics::BoxCollider>> {
    use crate::physics::{BoxCollider, CAPSULE, COLLIDER, Capsule, HEIGHTFIELD, HeightField};
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    if let Some(v) = e.components.get(COLLIDER) {
        let shape = BoxCollider::deserialize(v)?;
        shape.validate()?;
        lo = shape.center - shape.half_extents;
        hi = shape.center + shape.half_extents;
    }
    if let Some(v) = e.components.get(CAPSULE) {
        let capsule = Capsule::deserialize(v)?;
        capsule.validate()?;
        lo = lo.min(Vec3::new(-capsule.radius, 0., -capsule.radius));
        hi = hi.max(Vec3::new(capsule.radius, capsule.height, capsule.radius));
    }
    if let Some(v) = e.components.get(HEIGHTFIELD) {
        let h = HeightField::deserialize(v)?;
        h.validate()?;
        let bounds = h.local_bounds();
        lo = lo.min(bounds.lo);
        hi = hi.max(bounds.hi);
    }
    if let Some(source) = e.components.get(terrain::SOURCE) {
        let source: terrain::FieldSource = serde_json::from_value(source.clone())?;
        let extent = source.extent()?;
        lo = lo.min(Vec3::new(0., source.height_range[0], 0.));
        hi = hi.max(Vec3::new(extent.x, source.height_range[1], extent.y));
    }
    Ok(lo.is_finite().then(|| BoxCollider {
        center: (lo + hi) * 0.5,
        half_extents: (hi - lo) * 0.5,
        ..Default::default()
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
        crate::movement::character::CHARACTER_BODY,
        crate::movement::linear::LINEAR_BODY,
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
fn prototype_shapes(prototypes: &[Prototype]) -> Result<Vec<Option<crate::physics::BoxCollider>>> {
    prototypes
        .iter()
        .map(|p| contact_shape(&p.entity))
        .collect()
}
fn footprint(shape: Option<crate::physics::BoxCollider>, model: Mat4) -> [f32; 4] {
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
    shape: Option<crate::physics::BoxCollider>,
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
        if !self.region_proxy_motion.iter().any(|p| p.key == policy.key) {
            self.region_proxy_motion.push(policy);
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
pub struct Residency {
    policy: Regions,
    index: Arc<WorldIndex>,
    scenery: visual::VisualStream,
    coarse_stream: coarse::CoarseStream,
    catalog: catalog::Catalog,
    staging: staging::Budget,
    shapes: BTreeMap<u32, Option<crate::physics::BoxCollider>>,
    leases: BTreeMap<Id, std::sync::Weak<()>>,
    previous: BTreeMap<Id, Vec3>,
    previous_views: Vec<Vec3>,
    predicted_views: Vec<Vec3>,
    predicted_contacts: Vec<Vec3>,
    origin: [i64; 2],
    jobs: mpsc::SyncSender<Vec<(usize, Arc<archive::Region>)>>,
    replies: mpsc::Receiver<(usize, Result<DecodedPage>)>,
    pending: BTreeMap<usize, usize>,
    failures: BTreeMap<usize, (Instant, anyhow::Error)>,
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
fn unchanged_static(e: &Entity, orig: &Entity) -> bool {
    e.local == orig.local
        && e.parent == orig.parent
        && e.name == orig.name
        && e.skin_binding == orig.skin_binding
        && e.instance.is_none()
        && orig.instance.is_none()
        && e.mesh.is_none()
        && orig.mesh.is_none()
        && e.geometry_assets.is_none()
        && orig.geometry_assets.is_none()
        && e.texture.is_none()
        && orig.texture.is_none()
        && e.gaussian_payload.is_none()
        && orig.gaussian_payload.is_none()
        && e.material.is_none()
        && orig.material.is_none()
        && e.light.is_none()
        && orig.light.is_none()
        && e.skin.is_none()
        && orig.skin.is_none()
        && e.animation.is_none()
        && orig.animation.is_none()
        && e.meshlets.is_none()
        && orig.meshlets.is_none()
        && e.hierarchy.is_none()
        && orig.hierarchy.is_none()
        && e.topology.is_none()
        && orig.topology.is_none()
        && e.plant.is_none()
        && orig.plant.is_none()
        && e.components == orig.components
}

fn changed(id: Id, row: &LiveRow, world: &World) -> Result<Option<Option<Override>>> {
    let Some(e) = world.entities.get(&id) else {
        return Ok(Some(None));
    };
    let members = prefab::checkpoint(world, &row.members)?;
    if members.is_empty()
        && !world.entities.pool.has_any_for_entity(id)
        && unchanged_static(e, &row.original)
    {
        return Ok(None);
    }
    let projected = super::pool::EntityWithPool {
        id,
        entity: e,
        pool: &world.entities.pool,
    };
    if members.is_empty() && serde_json::to_vec(&projected)? == serde_json::to_vec(&row.original)? {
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
        self.region_actor_owners.get(&actor).copied().or_else(|| {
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
        if let Some(live) = self.region_live.get(&id)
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
        self.region_actor_owners
            .keys()
            .copied()
            .filter(|id| self.region_live.contains_key(id))
    }
    pub fn live_actors_in_cell(&self, cell: [i64; 2]) -> impl Iterator<Item = Id> + '_ {
        self.region_actor_members
            .get(&cell)
            .into_iter()
            .flat_map(|ids| ids.iter().copied())
    }
    fn set_actor_cell(&mut self, id: Id, cell: Option<[i64; 2]>) -> bool {
        let old = self.region_actor_owners.get(&id).copied();
        if old == cell {
            return false;
        }
        if let Some(old) = old {
            self.region_actor_owners.remove(&id);
            if let Some(members) = self.region_actor_members.get_mut(&old) {
                members.remove(&id);
                if members.is_empty() {
                    self.region_actor_members.remove(&old);
                }
            }
        }
        if let Some(new) = cell {
            self.region_actor_owners.insert(id, new);
            self.region_actor_members.entry(new).or_default().insert(id);
        }
        old.is_some() && cell.is_some()
    }
    pub fn region_cell_at(&self, position: Vec3) -> [i64; 2] {
        absolute(self.region_origin, tile(position))
    }
    pub fn region_contact_ready(&self, actor: Id) -> bool {
        !self.region_waiting
            && !self
                .region_blocked
                .contains(&prefab::owner(actor).unwrap_or(actor))
    }
    pub(super) fn saved_region_changes(&self) -> Result<Changes> {
        let mut changes = (*self.region_changes).clone();
        for (&id, live) in &self.region_live {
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
            crate::physics::COLLIDER,
            crate::physics::HEIGHTFIELD,
            crate::physics::CAPSULE,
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
                    || self.region_live.contains_key(id)
                    || prefab::owner(*id).is_some_and(|root| self.region_live.contains_key(&root))
                    || self.visual_rows.contains(id)),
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
            && !world.region_waiting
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
        let policy = settings::Settings::load()?.regions;
        let (jobs, worker) =
            mpsc::sync_channel::<Vec<(usize, Arc<archive::Region>)>>(policy.max_pending_pages);
        let (out, replies) = mpsc::channel();
        let files = index.clone();
        std::thread::Builder::new()
            .name("lab-world-pages".into())
            .spawn(move || {
                for batch in worker {
                    files.read_batch(batch, &out);
                }
            })?;
        Ok(Some(Self {
            policy,
            catalog,
            staging: staging::Budget {
                limit: policy.cpu_staging_mib << 20,
                ..Default::default()
            },
            shapes,
            leases: Default::default(),
            previous: Default::default(),
            previous_views: Vec::new(),
            predicted_views: Vec::new(),
            predicted_contacts: Vec::new(),
            origin: world.region_origin,
            coarse_stream: coarse::CoarseStream::open(
                index.clone(),
                policy.visual_pending_sectors,
            )?,
            scenery: visual::VisualStream::open(index.clone(), policy.visual_pending_sectors)?,
            index,
            jobs,
            replies,
            pending: Default::default(),
            failures: Default::default(),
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
        self.failures
            .iter()
            .map(|(&id, (_, error))| (self.catalog.descriptors[&id].digest.as_str(), error))
            .chain(
                self.catalog
                    .errors
                    .iter()
                    .map(|(&i, (_, e))| (self.index.shards[i].key.as_str(), e)),
            )
            .chain(self.scenery.errors())
            .chain(
                self.coarse_stream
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
        for p in self.previous.values_mut() {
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
    fn contact_pages(&self, sources: &[Vec3], radius: f32) -> BTreeSet<usize> {
        let mut pages = BTreeSet::new();
        for &p in sources {
            let mut consider = |&i: &usize| {
                if !pages.contains(&i) {
                    let r = &self.catalog.descriptors[&i];
                    if intersects(r.bounds, p - cell_offset(r.tile, self.origin), radius) {
                        pages.insert(i);
                    }
                }
            };
            self.catalog.broad.iter().for_each(&mut consider);
            self.catalog
                .contacts
                .within(p, radius, self.origin, |items| {
                    items.iter().for_each(&mut consider)
                });
        }
        pages
    }
    /// Collect world-space positions through the live parent hierarchy, including bodies without input drivers.
    pub fn advance_drivers(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        movement: &crate::movement::MovementControls,
        dt: f32,
    ) -> Result<()> {
        let started = Instant::now();
        let mut ids = movement.candidates(world);
        ids.extend(world.active_region_actors());
        ids.extend_from_slice(
            world
                .entities
                .component_owners(crate::movement::linear::LINEAR_BODY),
        );
        ids.extend_from_slice(
            world
                .entities
                .component_owners(crate::movement::character::CHARACTER_BODY),
        );
        ids.sort_unstable();
        ids.dedup();
        ids.retain(|&id| {
            prefab::owner(id).is_none()
                && !world
                    .raw_component(id, LOCAL_SIMULATION)
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
        });
        let sources = ids
            .into_iter()
            .map(|id| (id, actor_position(world, id)))
            .collect::<Vec<_>>();
        let controlled = movement.target(world);
        self.advance_actors_with_focus(world, views, &sources, controlled, dt)?;
        self.counts.advance_us = started.elapsed().as_micros() as u64;
        Ok(())
    }
    /// Commit cell membership after movement, so position, ownership and the extracted frame agree.
    pub fn complete_actor_step(&mut self, world: &mut World) {
        let ids: Vec<_> = world.region_actor_owners.keys().copied().collect();
        for id in ids {
            let cell = world
                .entities
                .contains_key(&id)
                .then(|| absolute(self.origin, tile(actor_position(world, id))));
            self.counts.actor_migrations += usize::from(world.set_actor_cell(id, cell));
        }
    }
    /// Track separately identified actors, prefetching their bounded velocity projection.
    pub fn advance_actors(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[(Id, Vec3)],
        dt: f32,
    ) -> Result<()> {
        let controlled = world.control_selection().flatten();
        self.advance_actors_with_focus(world, views, actors, controlled, dt)
    }
    fn advance_actors_with_focus(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[(Id, Vec3)],
        controlled: Option<Id>,
        dt: f32,
    ) -> Result<()> {
        ensure!(dt.is_finite() && dt >= 0., "invalid interest interval");
        self.rebase(world.region_origin);
        self.predicted_views.clear();
        self.predicted_contacts.clear();
        if dt > 0. && views.len() == self.previous_views.len() && self.index.prefetch_margin > 0. {
            for (&view, &old) in views.iter().zip(&self.previous_views) {
                let offset = (view - old) * Vec3::new(1., 0., 1.);
                if offset != Vec3::ZERO && offset.length() <= self.index.prefetch_margin {
                    let ahead = (offset * (self.policy.prediction_seconds / dt))
                        .clamp_length_max(self.index.prefetch_margin);
                    self.predicted_views.push(view + ahead);
                }
            }
        }
        self.previous_views.clear();
        self.previous_views.extend_from_slice(views);
        let mut keyed = Vec::with_capacity(actors.len());
        let mut next = BTreeMap::new();
        let mut focus = views.to_vec();
        focus.extend(
            self.leases
                .iter()
                .filter(|(id, lease)| lease.strong_count() > 0 && world.entities.contains_key(id))
                .map(|(id, _)| actor_position(world, *id)),
        );
        focus.extend(
            actors
                .iter()
                .filter(|(id, _)| !world.region_live.contains_key(id) || Some(*id) == controlled)
                .map(|p| p.1),
        );
        let mut dormant = Vec::new();
        let retain =
            self.policy.actor_radius + self.policy.retain_radius - self.policy.activate_radius;
        let mut migrations = 0;
        for &(id, p) in actors {
            migrations +=
                usize::from(world.set_actor_cell(id, Some(absolute(self.origin, tile(p)))));
            if world.region_live.contains_key(&id)
                && !focus.iter().any(|&v| distance2(v, p) <= retain * retain)
            {
                dormant.push(id);
                continue;
            }
            ensure!(
                next.insert(id, p).is_none() && p.is_finite(),
                "invalid actor interest"
            );
            let mut samples = vec![p];
            if dt > 0.
                && let Some(previous) = self.previous.get(&id)
            {
                let moved = p - *previous;
                if moved != Vec3::ZERO && moved.length() <= self.policy.retain_radius {
                    let ahead = (moved / dt * self.policy.prediction_seconds)
                        .clamp_length_max(self.policy.contact_prefetch_m);
                    self.predicted_contacts.push(p + ahead);
                    samples.push(p + moved);
                }
            }
            keyed.push((id, samples));
        }
        self.previous = next;
        let sources: Vec<_> = keyed.iter().flat_map(|(_, s)| s.iter().copied()).collect();
        self.update(world, views, &sources, &keyed, &focus, Instant::now())?;
        world.region_blocked.extend(
            dormant
                .into_iter()
                .filter(|id| world.entities.contains_key(id)),
        );
        self.counts.actor_migrations = migrations;
        self.counts.blocked_actors = world.region_blocked.len();
        Ok(())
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
        self.previous_views.clear();
        self.predicted_views.clear();
        self.predicted_contacts.clear();
        let focus: Vec<_> = views.iter().chain(actors).copied().collect();
        self.update(world, views, actors, &[], &focus, now)
    }
    fn update(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[Vec3],
        keyed: &[(Id, Vec<Vec3>)],
        focus: &[Vec3],
        now: Instant,
    ) -> Result<()> {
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
        self.leases
            .retain(|id, lease| lease.strong_count() > 0 && world.entities.contains_key(id));
        let leased: Vec<_> = self
            .leases
            .keys()
            .map(|id| actor_position(world, *id))
            .collect();
        let (mut pinned_focus, mut pinned_contacts) = (Vec::new(), Vec::new());
        let (focus, actors) = if leased.is_empty() {
            (focus, actors)
        } else {
            pinned_focus.extend_from_slice(focus);
            pinned_focus.extend_from_slice(&leased);
            pinned_contacts.extend_from_slice(actors);
            pinned_contacts.extend_from_slice(&leased);
            (&pinned_focus[..], &pinned_contacts[..])
        };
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
        let mut changed_cells = BTreeSet::new();
        for (&id, live) in &world.region_live {
            if self.index.is_actor(live.prototype) {
                continue;
            }
            let current = world.entities.get(&id).map(|e| e.local);
            if current != Some(live.original.local)
                || world
                    .entities
                    .get(&id)
                    .is_some_and(|e| e.instance.is_some())
            {
                changed_cells.insert(absolute(
                    self.origin,
                    tile(live.original.local.w_axis.truncate()),
                ));
                if let Some(m) = current {
                    changed_cells.insert(absolute(self.origin, tile(m.w_axis.truncate())));
                }
            }
        }
        let dirty = |tile: &[i64; 2]| {
            world.region_dirty_cells.contains(tile)
                || world.region_changes.displaced.contains_key(tile)
                || changed_cells.contains(tile)
        };
        self.coarse_stream.advance(
            self.origin,
            views,
            &self.predicted_views,
            now,
            &self.policy,
            &mut self.staging,
        )?;
        let catalog = lap();
        let detail_radius = self.index.visual_radius * self.policy.detail_radius_fraction;
        let mut visual = std::collections::HashSet::new();
        let mut preload = BTreeSet::new();
        let mut visible_cells = BTreeSet::new();
        let mut visible = Vec::new();
        for (slot, r) in self.catalog.view_cells.iter().enumerate() {
            let pages = &self.catalog.view_pages[r.pages.clone()];
            let local = cell_offset(r.tile, self.origin);
            let cell_distance = |p: Vec3| {
                let d = p - local;
                let x = d.x - d.x.clamp(0., CELL);
                let z = d.z - d.z.clamp(0., CELL);
                x * x + z * z
            };
            let dist = views
                .iter()
                .copied()
                .map(cell_distance)
                .fold(f32::INFINITY, f32::min);
            let in_view = dist <= self.index.visual_radius * self.index.visual_radius;
            let fine = !r.has_coarse || dirty(&r.tile) || self.coarse_stream.failed(r.tile);
            let selected = fine || dist <= detail_radius * detail_radius;
            if in_view {
                visible_cells.insert(r.tile);
                visible.push((slot, selected));
                if selected {
                    visual.extend(pages.iter().copied());
                }
            }
            let finer = detail_radius + self.index.prefetch_margin;
            if fine
                || dist <= finer * finer
                || self
                    .predicted_views
                    .iter()
                    .any(|&p| cell_distance(p) <= finer * finer)
            {
                preload.extend(pages.iter().copied());
            }
        }
        let visual_interest = lap();
        let mut npc_pages = BTreeSet::new();
        for &p in focus {
            self.catalog.actors.within(
                p,
                self.policy.actor_radius + self.policy.contact_prefetch_m,
                self.origin,
                |ids| npc_pages.extend(ids),
            );
        }
        let required_sources = actors;
        let mut anticipated = Vec::new();
        let mut prepared_actors = BTreeSet::new();
        for i in &npc_pages {
            if let Some(rows) = self.pages.get(i) {
                for row in rows.iter() {
                    if !world.region_live.contains_key(&row.id())
                        && !world.region_changes.records.contains_key(&row.id())
                    {
                        let p = row.model(self.origin).w_axis.truncate();
                        if focus.iter().any(|&f| {
                            distance2(p, f)
                                <= (self.policy.actor_radius + self.policy.contact_prefetch_m)
                                    .powi(2)
                        }) {
                            anticipated.push(p);
                            prepared_actors.insert(row.id());
                        }
                    }
                }
            }
        }
        for id in world.region_changes.near(
            focus,
            self.policy.actor_radius + self.policy.contact_prefetch_m,
            self.origin,
        ) {
            if !world.region_live.contains_key(&id)
                && let Some(d) = &world.region_changes.records[&id]
                && self.index.is_actor(d.prototype)
            {
                prepared_actors.insert(id);
                anticipated
                    .push(cell_offset(d.origin, self.origin) + d.entity.local.w_axis.truncate());
            }
        }
        let current_contact = self.contact_pages(actors, self.policy.retain_radius);
        let mut contact = current_contact.clone();
        contact.extend(self.contact_pages(&anticipated, self.policy.retain_radius));
        contact.extend(self.contact_pages(&self.predicted_contacts, self.policy.retain_radius));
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
        let contact_interest = lap();
        let (mut pages_published, mut published_bytes) = (0, 0);
        self.failures.retain(|id, _| wanted.contains(id));
        for (id, result) in self.replies.try_iter() {
            self.staging.release(self.pending.remove(&id).unwrap());
            if wanted.contains(&id) {
                match result {
                    Ok(rows) => {
                        pages_published += 1;
                        published_bytes += rows.bytes();
                        self.failures.remove(&id);
                        self.pages.insert(id, rows);
                    }
                    Err(error) => {
                        self.failures.insert(
                            id,
                            (
                                now.checked_add(Duration::from_millis(self.policy.retry_ms))
                                    .context("region retry deadline overflow")?,
                                error,
                            ),
                        );
                    }
                }
            }
        }
        self.pages.retain(|k, _| wanted.contains(k));
        // A cold view fills from its nearest cells first. Already resident prefetch pages
        // become drawable when the view moves without another file read.
        let mut requests: Vec<_> = wanted
            .iter()
            .copied()
            .filter(|i| !self.pages.contains_key(i) && !self.pending.contains_key(i))
            .filter(|i| self.failures.get(i).is_none_or(|(retry, _)| *retry <= now))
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
        let mut jobs = Vec::new();
        for id in requests {
            if self.pending.len() >= self.policy.max_pending_pages {
                break;
            }
            let r = &self.catalog.descriptors[&id];
            let bytes = r.decode_bytes(&self.index)?;
            match self.staging.reserve(bytes) {
                Ok(true) => {
                    self.pending.insert(id, bytes);
                    jobs.push((id, r.clone()));
                }
                Ok(false) => continue,
                Err(e) => {
                    self.failures
                        .insert(id, (now + Duration::from_millis(self.policy.retry_ms), e));
                }
            }
        }
        let mut pages_dispatched = jobs.len();
        if !jobs.is_empty()
            && let Err(e) = self.jobs.try_send(jobs)
        {
            match e {
                mpsc::TrySendError::Disconnected(_) => anyhow::bail!("world loader stopped"),
                mpsc::TrySendError::Full(batch) => {
                    pages_dispatched = 0;
                    for (id, _) in batch {
                        self.staging.release(self.pending.remove(&id).unwrap());
                    }
                }
            }
        }
        let page_io = lap();
        let near = |model: Mat4, shape, r: f32| {
            let b = footprint(shape, model);
            actors.iter().any(|&a| intersects(b, a, r))
        };
        let keep = |model: Mat4, proto: u32, shape, r: f32| {
            if self.index.is_actor(proto) {
                let radius = self.policy.actor_radius + r - self.policy.activate_radius;
                focus
                    .iter()
                    .any(|&p| distance2(model.w_axis.truncate(), p) <= radius * radius)
            } else {
                near(model, shape, r)
            }
        };
        let mut required = Vec::new();
        let spawn_cap = self.policy.rows_per_tick;
        let mut spawn_budget = spawn_cap;
        let start = Instant::now();
        let mut departing = Vec::new();
        for (&id, live) in &world.region_live {
            if world.entities.get(&id).is_none_or(|e| {
                !keep(
                    e.local,
                    live.prototype,
                    live.shape,
                    self.policy.retain_radius,
                )
            }) {
                departing.push(id);
            }
        }
        let mut spawn = Vec::new();
        let mut requested_activations = 0;
        let mut close = self.contact_pages(actors, self.policy.activate_radius);
        close.extend(npc_pages);
        for i in close {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
            for row in rows.iter() {
                let id = row.id();
                let model = row.model(self.origin);
                let local = self.catalog.descriptors[&i]
                    .local_templates
                    .get(&row.prototype);
                let prototype = self
                    .index
                    .shared(row.prototype)
                    .or_else(|| local.map(|p| &p.template))
                    .context("missing placement template")?;
                let shape = local
                    .map(|p| p.shape)
                    .or_else(|| self.shapes.get(&row.prototype).copied())
                    .flatten();
                if !prototype.interactive
                    || world.region_changes.records.contains_key(&id)
                    || !keep(model, row.prototype, shape, self.policy.activate_radius)
                {
                    continue;
                }
                if !regional_actor(prototype) || near(model, shape, self.policy.activate_radius) {
                    required.push((id, footprint(shape, model)));
                }
                if !world.region_live.contains_key(&id) {
                    requested_activations += 1;
                    if spawn.len() == spawn_cap {
                        continue;
                    }
                    let mut e = prototype.entity.clone();
                    if let Some(field) = rows.fields.get(&row.prototype) {
                        e.components.insert(
                            crate::physics::HEIGHTFIELD.into(),
                            serde_json::to_value(field)?,
                        );
                    }
                    let shift = e.local.w_axis.truncate() - model.w_axis.truncate();
                    e.local = model;
                    spawn.push(Activation {
                        id,
                        prototype: row.prototype,
                        entity: e.clone(),
                        original: e,
                        shift,
                        fresh: true,
                    });
                }
            }
        }
        let mut nearby =
            world
                .region_changes
                .near(actors, self.policy.activate_radius, self.origin);
        nearby.extend(
            world
                .region_changes
                .near(focus, self.policy.actor_radius, self.origin)
                .into_iter()
                .filter(|id| {
                    world.region_changes.records[id]
                        .as_ref()
                        .is_some_and(|d| self.index.is_actor(d.prototype))
                }),
        );
        for id in nearby {
            let Some(d) = &world.region_changes.records[&id] else {
                continue;
            };
            let shift = cell_offset(self.origin, d.origin);
            let rebase = Mat4::from_translation(-shift);
            let model = rebase * d.entity.local;
            let bounds = footprint(
                world.region_changes.shapes.get(&id).copied().flatten(),
                model,
            );
            let interactive = actors
                .iter()
                .any(|&a| intersects(bounds, a, self.policy.activate_radius));
            let wanted = if self.index.is_actor(d.prototype) {
                keep(
                    model,
                    d.prototype,
                    world.region_changes.shapes.get(&id).copied().flatten(),
                    self.policy.activate_radius,
                )
            } else {
                interactive
            };
            if world.region_live.contains_key(&id) || !wanted {
                continue;
            }
            required.push((id, bounds));
            requested_activations += 1;
            if spawn.len() < spawn_cap {
                let mut original = d
                    .contact_original
                    .as_ref()
                    .or_else(|| self.index.shared(d.prototype).map(|p| &p.entity))
                    .context("missing original contact prototype")?
                    .clone();
                original.local = rebase * d.authored;
                let mut entity = d.entity.clone();
                entity.local = model;
                spawn.push(Activation {
                    id,
                    prototype: d.prototype,
                    entity,
                    original,
                    shift,
                    fresh: false,
                });
            }
        }

        let candidates = lap();
        let mut just_activated = BTreeSet::new();
        for activation in spawn {
            if spawn_budget == 0
                || (start.elapsed() > Duration::from_millis(self.policy.row_budget_ms)
                    && spawn_budget < spawn_cap)
            {
                break;
            }
            let id = activation.id;
            if world.activate_placement(activation, &self.index)? {
                just_activated.insert(id);
            }
            spawn_budget -= 1;
        }
        let activate = lap();
        let requested_departures = departing.len();
        let mut demote_budget = self.policy.rows_per_tick;
        for id in departing {
            if demote_budget == 0
                || (start.elapsed() > Duration::from_millis(self.policy.row_budget_ms)
                    && demote_budget < self.policy.rows_per_tick)
            {
                break;
            }
            world.hibernate_placement(id)?;
            demote_budget -= 1;
        }
        let hibernate = lap();
        required.retain(|(id, _)| !world.region_live.contains_key(id));
        let missing_contact: Vec<_> = contact
            .iter()
            .filter(|i| !self.pages.contains_key(i))
            .map(|&i| &self.catalog.descriptors[&i])
            .collect();
        let activated_shapes_ready = |sources: &[Vec3]| {
            required.iter().all(|(_, bounds)| {
                sources
                    .iter()
                    .all(|&p| !intersects(*bounds, p, self.policy.activate_radius))
            })
        };
        let ready = |sources: &[Vec3]| {
            sources.iter().all(|&p| {
                self.catalog
                    .ready(&self.index, self.origin, p, self.policy.activate_radius)
            }) && activated_shapes_ready(sources)
                && missing_contact.iter().all(|r| {
                    let offset = cell_offset(r.tile, self.origin);
                    sources
                        .iter()
                        .all(|&p| !intersects(r.bounds, p - offset, self.policy.activate_radius))
                })
        };
        world.region_blocked.clear();
        world.region_waiting = keyed.is_empty() && !ready(required_sources);
        let tracked: BTreeSet<_> = keyed.iter().map(|(id, _)| *id).collect();
        for (&id, live) in &world.region_live {
            if self.index.is_actor(live.prototype) && !tracked.contains(&id) && {
                let pos = world.entities[&id].local.w_axis.truncate();
                (just_activated.contains(&id) && !prepared_actors.contains(&id))
                    || !self.catalog.ready(
                        &self.index,
                        self.origin,
                        pos,
                        self.policy.activate_radius,
                    )
                    || !activated_shapes_ready(&[pos])
                    || self
                        .contact_pages(&[pos], self.policy.activate_radius)
                        .iter()
                        .any(|i| !self.pages.contains_key(i))
            } {
                world.region_blocked.insert(id);
            }
        }
        for (id, sources) in keyed {
            if !ready(sources) {
                world.region_blocked.insert(*id);
            }
        }
        let readiness = lap();
        let mut missing_visual = 0;
        let mut coarse = BTreeSet::new();
        let mut fine_pages = BTreeSet::new();
        let motions = &world.region_proxy_motion;
        let now_s = world.time_seconds();
        let simulation_radius =
            self.policy.actor_radius + self.policy.retain_radius - self.policy.activate_radius;
        let sample = |mut p: Proxy, policy: ProxyMotion| {
            let origin = p.model.w_axis.truncate();
            let distance = focus
                .iter()
                .map(|at| distance2(*at, origin))
                .fold(f32::INFINITY, f32::min)
                .sqrt();
            if distance > simulation_radius {
                (policy.sample)(&mut p, now_s, distance - simulation_radius);
            }
            p
        };
        let sample_dormant = |p: Proxy| {
            motions
                .iter()
                .find(|m| (m.accepts)(p.mesh))
                .map_or(p, |&m| sample(p, m))
        };
        let (mut detailed_cells, mut partial_cells, mut uncovered_cells) = (0, 0, 0);
        let mut holes = Vec::new();
        for (slot, selected) in visible {
            let cell = &self.catalog.view_cells[slot];
            let pages = &self.catalog.view_pages[cell.pages.clone()];
            let ready = pages.iter().filter(|i| self.pages.contains_key(i)).count();
            if selected {
                missing_visual += pages.len() - ready;
            }
            let tile = cell.tile;
            if (!selected || ready != pages.len())
                && !world.region_dirty_cells.contains(&tile)
                && !world.region_changes.displaced.contains_key(&tile)
                && !changed_cells.contains(&tile)
                && self.coarse_stream.available(cell.coarse)
            {
                coarse.insert(tile);
                continue;
            }
            if selected {
                fine_pages.extend(pages.iter().copied());
            }
            if ready != pages.len()
                && !world.region_dirty_cells.contains(&tile)
                && !world.region_changes.displaced.contains_key(&tile)
            {
                let [x, z] = tile;
                if let (Ok(x), Ok(z)) = (
                    i32::try_from(i128::from(x) - i128::from(self.origin[0])),
                    i32::try_from(i128::from(z) - i128::from(self.origin[1])),
                ) {
                    holes.push([x, z]);
                }
            }
            if ready == pages.len() {
                detailed_cells += 1;
            } else if ready == 0 {
                uncovered_cells += 1;
            } else {
                partial_cells += 1;
            }
        }
        let before_coarse = self.coarse_pages.len();
        self.coarse_pages.retain(|t, _| coarse.contains(t));
        let mut coarse_rebuild = before_coarse != self.coarse_pages.len();
        let (next_membership, full_check, changed_ids) = self.proxy_membership.changes(world);
        let mut proxy_pages_checked = 0;
        for &tile in &coarse {
            if self
                .coarse_pages
                .get(&tile)
                .is_some_and(|p| !p.needs_membership_check(full_check, &changed_ids))
            {
                continue;
            }
            proxy_pages_checked += 1;
            let (first, rows) = self.coarse_stream.rows(tile);
            let omitted_coarse = |id: Id, key_present: bool| {
                key_present
                    && (world.region_changes.records.get(&id).is_some_and(|delta| {
                        delta
                            .as_ref()
                            .is_none_or(|d| self.index.is_actor(d.prototype))
                    }) || world.region_live.get(&id).is_some_and(|live| {
                        self.index.is_actor(live.prototype)
                            || world
                                .entities
                                .get(&id)
                                .is_some_and(|e| e.instance.is_some())
                    }))
            };
            let mut omitted: Vec<_> = rows
                .iter()
                .enumerate()
                .filter_map(|(n, proxy)| {
                    let id = proxy
                        .key
                        .map_or((1u64 << 63) + (first + n) as u64, |key| FIRST + key);
                    omitted_coarse(id, proxy.key.is_some()).then_some(id)
                })
                .collect();
            omitted.sort_unstable();
            if self
                .coarse_pages
                .get(&tile)
                .is_some_and(|p| p.omitted == omitted)
            {
                continue;
            }
            let interest_cell = Some([0.; 2]);
            let mut proxies = Vec::new();
            let mut animated = Vec::new();
            for (n, proxy) in rows.iter().enumerate() {
                let id = proxy
                    .key
                    .map_or((1u64 << 63) + (first + n) as u64, |key| FIRST + key);
                if omitted.binary_search(&id).is_ok() {
                    continue;
                }
                let p = Proxy {
                    appearance: Default::default(),
                    interest_cell,
                    id,
                    mesh: proxy.mesh,
                    model: proxy.local,
                };
                if let Some(&motion) = motions.iter().find(|m| (m.accepts)(p.mesh)) {
                    animated.push((p, motion));
                } else {
                    proxies.push(p);
                }
            }
            self.coarse_pages.insert(
                tile,
                ProxyPage {
                    keys: key_bounds(rows.iter().filter_map(|p| p.key.map(|key| FIRST + key))),
                    omitted,
                    rows: ProxyBlock::new(tile, proxies),
                    animated,
                },
            );
            coarse_rebuild = true;
        }
        let before = self.proxy_pages.len();
        self.proxy_pages.retain(|i, _| fine_pages.contains(i));
        let mut rebuild = coarse_rebuild || before != self.proxy_pages.len();
        for i in fine_pages {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
            if self
                .proxy_pages
                .get(&i)
                .is_some_and(|p| !p.needs_membership_check(full_check, &changed_ids))
            {
                continue;
            }
            proxy_pages_checked += 1;
            let omitted: Vec<_> = rows
                .iter()
                .map(Placement::id)
                .filter(|id| {
                    world.region_changes.records.contains_key(id)
                        || world.region_live.contains_key(id)
                })
                .collect();
            if self
                .proxy_pages
                .get(&i)
                .is_some_and(|p| p.omitted == omitted)
            {
                continue;
            }
            let tile = self.catalog.descriptors[&i].tile;
            let interest_cell = self.index.has_coarse(tile).then_some([0.; 2]);
            let mut proxies = Vec::new();
            let mut animated = Vec::new();
            for row in rows.iter() {
                let id = row.id();
                if world.region_changes.records.contains_key(&id)
                    || world.region_live.contains_key(&id)
                {
                    continue;
                }
                let local = row.model(tile);
                let p = Proxy {
                    appearance: self
                        .index
                        .shared(row.prototype)
                        .and_then(|p| p.entity.instance.as_ref())
                        .map(|i| i.appearance)
                        .unwrap_or_default(),
                    interest_cell,
                    id,
                    mesh: self
                        .index
                        .shared(row.prototype)
                        .context("missing visual prototype")?
                        .mesh,
                    model: local,
                };
                if let Some(&motion) = motions.iter().find(|m| (m.accepts)(p.mesh)) {
                    animated.push((p, motion));
                } else {
                    proxies.push(p);
                }
            }
            self.proxy_pages.insert(
                i,
                ProxyPage {
                    keys: key_bounds(rows.iter().map(Placement::id)),
                    omitted,
                    rows: ProxyBlock::new(tile, proxies),
                    animated,
                },
            );
            rebuild = true;
        }
        let proxy_pages = lap();
        let dynamic_proxy =
            |id: Id, prototype: u32, model: Mat4, mesh: Option<Id>, entity: &Entity| {
                if self.index.shared(prototype)?.contact_only() {
                    return None;
                }
                let pos = model.w_axis.truncate();
                let cell = absolute(self.origin, tile(pos));
                let actor = self.index.is_actor(prototype);
                if !actor && coarse.contains(&cell) {
                    return None;
                }
                let interest_cell = (!actor && self.index.has_coarse(cell)).then(|| {
                    let c = cell_offset(cell, self.origin);
                    [c.x, c.z]
                });
                let p = Proxy {
                    appearance: entity
                        .instance
                        .as_ref()
                        .map(|i| i.appearance)
                        .unwrap_or_default(),
                    id,
                    mesh: mesh.unwrap_or(self.index.shared(prototype)?.mesh),
                    model,
                    interest_cell,
                };
                views
                    .iter()
                    .any(|&eye| p.visible_from(eye, self.index.visual_radius))
                    .then_some(p)
            };
        let mut overrides: Vec<_> = world
            .region_changes
            .near(views, self.index.visual_radius + CELL, self.origin)
            .into_iter()
            .filter_map(|id| {
                if world.region_live.contains_key(&id) {
                    return None;
                }
                let d = world.region_changes.records[&id].as_ref()?;
                let model =
                    Mat4::from_translation(cell_offset(d.origin, self.origin)) * d.entity.local;
                dynamic_proxy(
                    id,
                    d.prototype,
                    model,
                    d.entity.components.get(PROXY_MESH).and_then(|m| m.as_u64()),
                    &d.entity,
                )
                .map(sample_dormant)
            })
            .collect();
        for page in self.proxy_pages.values().chain(self.coarse_pages.values()) {
            let offset = cell_offset(page.rows.cell, self.origin);
            overrides.extend(
                page.animated
                    .iter()
                    .map(|&(p, m)| sample(p.translated(offset), m)),
            );
        }
        for (&id, row) in &world.region_live {
            if let Some(e) = world.entities.get(&id)
                && e.instance.is_none()
                && let Some(proxy) = dynamic_proxy(
                    id,
                    row.prototype,
                    e.local,
                    world.raw_component(id, PROXY_MESH).and_then(|m| m.as_u64()),
                    e,
                )
            {
                overrides.push(proxy);
            }
        }
        if self.overrides[..] != overrides[..]
            || (!overrides.is_empty() && self.overrides.cell != self.origin)
        {
            self.overrides = ProxyBlock::new(self.origin, overrides);
            rebuild = true;
        }
        if rebuild {
            self.publish_proxy_blocks();
        }
        self.proxy_membership = next_membership;
        let proxy_motion = lap();
        if !self.catalog.missing.is_empty() {
            for &eye in views {
                visit(eye, self.index.visual_radius, self.origin, |cell| {
                    let p = cell_offset(cell, self.origin);
                    if !visible_cells.contains(&cell)
                        && !world.region_dirty_cells.contains(&cell)
                        && !world.region_changes.displaced.contains_key(&cell)
                        && !changed_cells.contains(&cell)
                        && !self.catalog.ready(
                            &self.index,
                            self.origin,
                            p + Vec3::new(CELL / 2., 0., CELL / 2.),
                            CELL,
                        )
                        && let (Ok(x), Ok(z)) = (
                            i32::try_from(i128::from(cell[0]) - i128::from(self.origin[0])),
                            i32::try_from(i128::from(cell[1]) - i128::from(self.origin[1])),
                        )
                    {
                        holes.push([x, z]);
                    }
                });
            }
            holes.sort_unstable();
            holes.dedup();
        }
        if self.coverage_holes.as_ref() != holes {
            self.coverage_holes = holes.into();
        }
        let coverage = lap();
        let scenery = self
            .scenery
            .advance(world, views, now, &self.policy, &mut self.staging)?;
        let visual_packages = lap();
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
            deferred_rows: requested_activations - (spawn_cap - spawn_budget)
                + requested_departures
                - (self.policy.rows_per_tick - demote_budget),
            proxy_pages_checked,
            advance_us: 0,
            stages_us: ResidencyTimings {
                catalog,
                visual_interest,
                contact_interest,
                page_io,
                candidates,
                activate,
                hibernate,
                readiness,
                proxy_pages,
                proxy_motion,
                coverage,
                visual_packages,
            },
            activated: spawn_cap - spawn_budget,
            hibernated: self.policy.rows_per_tick - demote_budget,
            detailed_cells,
            partial_cells,
            uncovered_cells,
            pages_dispatched,
            pages_published,
            published_bytes,
            actor_migrations: 0,
            blocked_actors: world.region_blocked.len(),
            coarse_cells: coarse.len(),
            pages: self.pages.len(),
            pending: self.catalog.pending.len()
                + self.pending.len()
                + scenery.pending
                + self.coarse_stream.pending.len(),
            failed_pages: self.catalog.errors.len()
                + self.failures.len()
                + scenery.failures
                + self.coarse_stream.failures.len(),
            missing_visual,
            active: world.region_live.len(),
            proxies: self.proxies.iter().map(|p| p.len()).sum(),
            payload_bytes: self.pages.values().map(DecodedPage::bytes).sum(),
        };
        self.visible_cells = visible_cells;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
