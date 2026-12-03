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
mod origin;
mod overlays;
pub use archive::{Placement, Prototype, WorldIndex};
pub use origin::RebaseRoot;
pub use overlays::{Changes, Override};

pub(super) const FIRST: Id = 1 << 48;
const PAGE_ROWS: usize = 128;
pub const CELL: f32 = 32.;
/// Opt-out tag for self-contained persistent rigid bodies inside walled persistent arenas
/// that do not roam across regional cells or require `actor_radius` NPC/contact promotion.
pub const LOCAL_SIMULATION: &str = "engine.regions.local_simulation";
/// Per-instance horizon cull & 2D cell-coverage cutover setting for distant regional HLOD meshes
/// whose vertex `uv.y` carries [`pack_hlod_cell`].
pub const REGIONAL_HLOD: &str = "engine.regions.hlod";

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
        let shape: BoxCollider = serde_json::from_value(v.clone())?;
        shape.validate()?;
        lo = shape.center - shape.half_extents;
        hi = shape.center + shape.half_extents;
    }
    if let Some(v) = e.components.get(CAPSULE) {
        let capsule: Capsule = serde_json::from_value(v.clone())?;
        capsule.validate()?;
        lo = lo.min(Vec3::new(-capsule.radius, 0., -capsule.radius));
        hi = hi.max(Vec3::new(capsule.radius, capsule.height, capsule.radius));
    }
    if let Some(v) = e.components.get(HEIGHTFIELD) {
        let h: HeightField = serde_json::from_value(v.clone())?;
        h.validate()?;
        let min = h.heights.iter().copied().fold(f32::INFINITY, f32::min);
        let max = h.heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        lo = lo.min(Vec3::new(0., min, 0.));
        hi = hi.max(Vec3::new(
            (h.size[0] - 1) as f32 * h.spacing.x,
            max,
            (h.size[1] - 1) as f32 * h.spacing.y,
        ));
    }
    Ok(lo.is_finite().then(|| BoxCollider {
        center: (lo + hi) * 0.5,
        half_extents: (hi - lo) * 0.5,
        ..Default::default()
    }))
}
fn regional_actor(p: &Prototype) -> bool {
    [
        crate::movement::character::CHARACTER_BODY,
        crate::movement::linear::LINEAR_BODY,
    ]
    .iter()
    .any(|&key| p.entity.components.contains_key(key))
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
fn intersects(bounds: [f32; 4], source: Vec3, radius: f32) -> bool {
    let dx = source.x - source.x.clamp(bounds[0], bounds[2]);
    let dz = source.z - source.z.clamp(bounds[1], bounds[3]);
    dx * dx + dz * dz <= radius * radius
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
    prototype: u32,
    original: Entity,
}
#[derive(Clone, Copy, PartialEq)]
pub struct Proxy {
    /// Lower XZ corner of a cell whose entire representation shares a distance cut.
    pub interest_cell: Option<[f32; 2]>,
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
pub type ProxySet = Arc<Vec<Arc<[Proxy]>>>;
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
#[derive(Default, Clone, Copy, Debug, Serialize)]
pub struct Counts {
    /// Cells intersecting camera interest in the horizontal plane, including the boundary.
    pub visual_cells: usize,
    pub detailed_cells: usize,
    /// Some visible cells have only a subset of fine pages and no usable aggregate.
    pub partial_cells: usize,
    /// Camera-interest cells without a ready placement page or a coarse representation.
    pub uncovered_cells: usize,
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
}
struct ProxyPage {
    omitted: Vec<Id>,
    rows: Arc<[Proxy]>,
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
    fn pages(&self, tile: [i64; 2]) -> &[usize] {
        self.sectors
            .get(&tile.map(|a| a.div_euclid(Self::BUCKET_CELLS)))
            .and_then(|s| s.get(&tile))
            .map_or(&[], Vec::as_slice)
    }
    fn within(&self, p: Vec3, radius: f32, origin: [i64; 2], mut emit: impl FnMut(&[usize])) {
        let lo = absolute(origin, tile(p - Vec3::splat(radius)));
        let hi = absolute(origin, tile(p + Vec3::splat(radius)));
        let a = lo.map(|v| v.div_euclid(Self::BUCKET_CELLS));
        let b = hi.map(|v| v.div_euclid(Self::BUCKET_CELLS));
        for x in a[0]..=b[0] {
            for (_, sector) in self.sectors.range([x, a[1]]..=[x, b[1]]) {
                for (cell, pages) in sector.range([lo[0], i64::MIN]..=[hi[0], i64::MAX]) {
                    if (lo[1]..=hi[1]).contains(&cell[1]) {
                        emit(pages);
                    }
                }
            }
        }
    }
}
pub struct Residency {
    policy: Regions,
    index: Arc<WorldIndex>,
    grid: SectorGrid,
    contacts: SectorGrid,
    actors: SectorGrid,
    broad: Vec<usize>,
    shapes: Vec<Option<crate::physics::BoxCollider>>,
    previous: BTreeMap<Id, Vec3>,
    previous_views: Vec<Vec3>,
    predicted_views: Vec<Vec3>,
    origin: [i64; 2],
    jobs: mpsc::SyncSender<Vec<usize>>,
    replies: mpsc::Receiver<(usize, Result<Arc<[Placement]>>)>,
    pending: BTreeSet<usize>,
    failures: BTreeMap<usize, (Instant, anyhow::Error)>,
    pages: BTreeMap<usize, Arc<[Placement]>>,
    proxy_pages: BTreeMap<usize, ProxyPage>,
    coarse_pages: BTreeMap<[i64; 2], ProxyPage>,
    overrides: Arc<[Proxy]>,
    proxies: ProxySet,
    counts: Counts,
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
    if !world.entities.pool.has_any_for_entity(id) && unchanged_static(e, &row.original) {
        return Ok(None);
    }
    let projected = super::pool::EntityWithPool {
        id,
        entity: e,
        pool: &world.entities.pool,
    };
    if serde_json::to_vec(&projected)? == serde_json::to_vec(&row.original)? {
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
        entity: exported,
    })))
}
impl World {
    /// Current ownership, including a migrated placement whose simulated entity is dormant.
    pub fn region_actor_cell(&self, actor: Id) -> Option<[i64; 2]> {
        self.region_actor_owners.get(&actor).copied().or_else(|| {
            let delta = self.region_changes.records.get(&actor)?.as_ref()?;
            regional_actor(&self.regions.as_ref()?.prototypes[delta.prototype as usize])
                .then(|| absolute(delta.origin, tile(delta.entity.local.w_axis.truncate())))
        })
    }
    /// Inspect live or dormant component state in its saved local frame, including its integer origin.
    /// Copies typed component values only when a caller requests a diagnostic snapshot.
    pub fn inspect_region_actor(&self, id: Id) -> Result<Option<([i64; 2], Entity)>> {
        if let Some(live) = self.region_live.get(&id)
            && regional_actor(
                &self
                    .regions
                    .as_ref()
                    .context("missing region directory")?
                    .prototypes[live.prototype as usize],
            )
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
                regional_actor(&self.regions.as_ref()?.prototypes[d.prototype as usize])
                    .then(|| (d.origin, d.entity.clone()))
            }))
    }
    pub fn active_region_actors(&self) -> impl Iterator<Item = Id> + '_ {
        self.region_live.iter().filter_map(|(&id, row)| {
            regional_actor(&self.regions.as_ref()?.prototypes[row.prototype as usize]).then_some(id)
        })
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
        !self.region_waiting && !self.region_blocked.contains(&actor)
    }
    pub(super) fn saved_region_changes(&self) -> Result<Changes> {
        let mut changes = self.region_changes.clone();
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
                self.entities
                    .keys()
                    .all(|id| *id < FIRST || self.region_live.contains_key(id)),
                "persistent entity overlaps placement ID range"
            );
            for (&id, v) in &self.region_changes.records {
                ensure!(
                    (FIRST..(1u64 << 63)).contains(&id)
                        && v.as_ref()
                            .is_none_or(|d| (d.prototype as usize) < index.prototypes.len()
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
    pub fn destroy_placement(&mut self, id: Id) -> Result<()> {
        let index = self.regions.as_ref().context("no region directory")?;
        let cell = index.object_cell(id)?.context("unknown placement")?;
        if !index.coarse.is_empty() {
            if let Some(cell) = cell {
                self.region_dirty_cells.insert(cell);
            } else {
                self.region_dirty_cells
                    .extend(index.coarse.iter().map(|p| p.tile));
            }
        }
        self.invalidate_region_bindings(id);
        self.set_actor_cell(id, None);
        self.entities.remove(&id);
        self.region_live.remove(&id);
        self.region_changes.insert(id, None);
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
    pub fn open(world: &World) -> Result<Option<Self>> {
        let Some(index) = world.regions.clone() else {
            return Ok(None);
        };
        index.validate()?;
        let mut grid = SectorGrid::default();
        let mut contacts = SectorGrid::default();
        let mut actors = SectorGrid::default();
        let mut broad = Vec::new();
        for (i, r) in index.regions.iter().enumerate() {
            grid.insert(r.tile, i);
            if r.actors {
                actors.insert(r.tile, i);
            }
            if r.contact {
                if let Some(cells) = spatial_cells(r.bounds) {
                    for c in cells {
                        contacts.insert(absolute(r.tile, c), i);
                    }
                } else {
                    broad.push(i);
                }
            }
        }
        let shapes = prototype_shapes(&index.prototypes)?;
        let policy = settings::Settings::load()?.regions;
        let (jobs, worker) = mpsc::sync_channel::<Vec<usize>>(policy.max_pending_pages);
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
            contacts,
            actors,
            broad,
            shapes,
            previous: Default::default(),
            previous_views: Vec::new(),
            predicted_views: Vec::new(),
            origin: world.region_origin,
            index,
            grid,
            jobs,
            replies,
            pending: Default::default(),
            failures: Default::default(),
            pages: Default::default(),
            proxy_pages: Default::default(),
            coarse_pages: Default::default(),
            overrides: Default::default(),
            proxies: Default::default(),
            counts: Default::default(),
            visible_cells: Default::default(),
        }))
    }
    pub fn proxies(&self) -> ProxySet {
        self.proxies.clone()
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
            .map(|(&id, (_, error))| (self.index.regions[id].digest.as_str(), error))
    }
    pub(crate) fn rebase(&mut self, origin: [i64; 2]) {
        if origin == self.origin {
            return;
        }
        let shift = cell_offset(origin, self.origin);
        let shift_proxy = |p: &mut Proxy| {
            p.model.w_axis -= shift.extend(0.);
            if let Some(cell) = &mut p.interest_cell {
                cell[0] -= shift.x;
                cell[1] -= shift.z;
            }
        };
        for p in self.previous.values_mut() {
            *p -= shift;
        }
        for p in &mut self.previous_views {
            *p -= shift;
        }
        self.origin = origin;
        for page in self
            .proxy_pages
            .values_mut()
            .chain(self.coarse_pages.values_mut())
        {
            let mut rows: Vec<Proxy> = page.rows.iter().copied().collect();
            for p in &mut rows {
                shift_proxy(p);
            }
            page.rows = rows.into();
            for (p, _) in &mut page.animated {
                shift_proxy(p);
            }
        }
        let mut overrides: Vec<Proxy> = self.overrides.iter().copied().collect();
        for p in &mut overrides {
            shift_proxy(p);
        }
        self.overrides = overrides.into();
        let translated_sets: Vec<Arc<[Proxy]>> = self
            .proxies
            .iter()
            .map(|block| {
                let mut v: Vec<Proxy> = block.iter().copied().collect();
                for p in &mut v {
                    shift_proxy(p);
                }
                v.into()
            })
            .collect();
        self.proxies = Arc::new(translated_sets);
    }
    fn interested(&self, sources: &[Vec3], radius: f32, set: &mut BTreeSet<usize>) {
        for &p in sources {
            self.grid
                .within(p, radius, self.origin, |items| set.extend(items));
        }
    }
    fn contact_pages(&self, sources: &[Vec3], radius: f32) -> BTreeSet<usize> {
        let mut pages = BTreeSet::new();
        for &p in sources {
            let mut candidates = BTreeSet::new();
            candidates.extend(self.broad.iter().copied());
            self.contacts
                .within(p, radius, self.origin, |items| candidates.extend(items));
            for i in candidates {
                let r = &self.index.regions[i];
                if intersects(r.bounds, p - cell_offset(r.tile, self.origin), radius) {
                    pages.insert(i);
                }
            }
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
        let mut ids = movement.candidates(world);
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
            !world
                .raw_component(id, LOCAL_SIMULATION)
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        });
        let sources = ids
            .into_iter()
            .map(|id| (id, actor_position(world, id)))
            .collect::<Vec<_>>();
        let controlled = movement.target(world);
        self.advance_actors_with_focus(world, views, &sources, controlled, dt)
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
                if moved.length() <= self.policy.retain_radius {
                    let ahead = (moved / dt * self.policy.prediction_seconds)
                        .clamp_length_max(self.policy.retain_radius);
                    samples.push(p + ahead);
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
        self.rebase(world.region_origin);
        ensure!(
            views.iter().chain(actors).all(|p| p.is_finite()),
            "non-finite world interest"
        );
        let mut visual = BTreeSet::new();
        self.interested(views, self.index.visual_radius, &mut visual);
        let mut preload = visual.clone();
        if self.index.prefetch_margin > 0. {
            self.interested(
                views,
                self.index.visual_radius + self.index.prefetch_margin,
                &mut preload,
            );
            self.interested(
                &self.predicted_views,
                self.index.visual_radius + self.index.prefetch_margin,
                &mut preload,
            );
        }
        let mut changed_cells = BTreeSet::new();
        for (&id, live) in &world.region_live {
            if regional_actor(&self.index.prototypes[live.prototype as usize]) {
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
        visual.retain(|&i| {
            views.iter().any(|&p| {
                intersects(
                    [0., 0., CELL, CELL],
                    p - cell_offset(self.index.regions[i].tile, self.origin),
                    self.index.visual_radius,
                )
            })
        });
        let visible_all = visual.clone();
        let detail_radius = self.index.visual_radius * self.policy.detail_radius_fraction;
        let fine = |i: usize, margin: f32, predicted: &[Vec3]| {
            let tile = self.index.regions[i].tile;
            if dirty(&tile)
                || self
                    .index
                    .coarse
                    .binary_search_by_key(&tile, |p| p.tile)
                    .is_err()
            {
                return true;
            }
            views.iter().chain(predicted).any(|&p| {
                intersects(
                    [0., 0., CELL, CELL],
                    p - cell_offset(tile, self.origin),
                    detail_radius + margin,
                )
            })
        };
        visual.retain(|&i| fine(i, 0., &[]));
        preload.retain(|&i| fine(i, self.index.prefetch_margin, &self.predicted_views));
        let contact = self.contact_pages(actors, self.policy.retain_radius);
        let mut npc_pages = BTreeSet::new();
        for &p in focus {
            self.actors
                .within(p, self.policy.actor_radius, self.origin, |ids| {
                    npc_pages.extend(ids)
                });
        }
        let wanted: BTreeSet<_> = contact
            .union(&preload)
            .copied()
            .chain(npc_pages.iter().copied())
            .collect();
        let (mut pages_published, mut published_bytes) = (0, 0);
        self.failures.retain(|id, _| wanted.contains(id));
        for (id, result) in self.replies.try_iter() {
            self.pending.remove(&id);
            if wanted.contains(&id) {
                match result {
                    Ok(rows) => {
                        pages_published += 1;
                        published_bytes += std::mem::size_of_val(&rows[..]);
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
            .filter(|i| !self.pages.contains_key(i) && !self.pending.contains(i))
            .filter(|i| self.failures.get(i).is_none_or(|(retry, _)| *retry <= now))
            .collect();
        requests.sort_by_cached_key(|&i| {
            let center = cell_offset(self.index.regions[i].tile, self.origin)
                + Vec3::new(CELL / 2., 0., CELL / 2.);
            let interactive = contact.contains(&i);
            let d = (if interactive { actors } else { views })
                .iter()
                .map(|p| distance2(*p, center))
                .fold(f32::INFINITY, f32::min);
            (!interactive, !visual.contains(&i), d.to_bits())
        });
        requests.truncate(
            self.policy
                .max_pending_pages
                .saturating_sub(self.pending.len()),
        );
        let mut pages_dispatched = requests.len();
        if !requests.is_empty() {
            // Backpressure counts in-flight pages, including all requests in the batch.
            self.pending.extend(&requests);
            if let Err(e) = self.jobs.try_send(requests) {
                let pages = match e {
                    mpsc::TrySendError::Full(p) => p,
                    mpsc::TrySendError::Disconnected(_) => anyhow::bail!("world loader stopped"),
                };
                pages_dispatched = 0;
                for id in pages {
                    self.pending.remove(&id);
                }
            }
        }
        let near = |model: Mat4, proto: u32, r: f32| {
            let b = footprint(self.shapes[proto as usize], model);
            actors.iter().any(|&a| intersects(b, a, r))
        };
        let keep = |model: Mat4, proto: u32, r: f32| {
            if regional_actor(&self.index.prototypes[proto as usize]) {
                let radius = self.policy.actor_radius + r - self.policy.activate_radius;
                focus
                    .iter()
                    .any(|&p| distance2(model.w_axis.truncate(), p) <= radius * radius)
            } else {
                near(model, proto, r)
            }
        };
        let mut required = Vec::new();
        let spawn_cap = self.policy.rows_per_tick;
        let mut spawn_budget = spawn_cap;
        let start = Instant::now();
        let mut departing = Vec::new();
        for (&id, live) in &world.region_live {
            if world
                .entities
                .get(&id)
                .is_none_or(|e| !keep(e.local, live.prototype, self.policy.retain_radius))
            {
                departing.push(id);
            }
        }
        let mut spawn = Vec::new();
        let mut close = self.contact_pages(actors, self.policy.activate_radius);
        close.extend(npc_pages);
        for i in close {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
            for row in rows.iter() {
                let id = row.id();
                let model = row.model(self.origin);
                if self.index.prototypes[row.prototype as usize].interactive
                    && !world.region_changes.records.contains_key(&id)
                    && near(model, row.prototype, self.policy.activate_radius)
                {
                    required.push((id, footprint(self.shapes[row.prototype as usize], model)));
                }
                if !self.index.prototypes[row.prototype as usize].interactive
                    || world.region_live.contains_key(&id)
                    || world.region_changes.records.contains_key(&id)
                {
                    continue;
                }
                if keep(model, row.prototype, self.policy.activate_radius)
                    && spawn.len() < spawn_cap
                {
                    let mut e = self.index.prototypes[row.prototype as usize].entity.clone();
                    let shift = e.local.w_axis.truncate() - model.w_axis.truncate();
                    e.local = model;
                    spawn.push((id, row.prototype, e.clone(), e, shift, true));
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
                    world.region_changes.records[id].as_ref().is_some_and(|d| {
                        regional_actor(&self.index.prototypes[d.prototype as usize])
                    })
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
            let npc = regional_actor(&self.index.prototypes[d.prototype as usize])
                && keep(model, d.prototype, self.policy.activate_radius);
            if world.region_live.contains_key(&id) || !(interactive || npc) {
                continue;
            }
            required.push((id, bounds));
            if spawn.len() < spawn_cap {
                let mut original = self.index.prototypes[d.prototype as usize].entity.clone();
                original.local = rebase * d.authored;
                let mut entity = d.entity.clone();
                entity.local = model;
                spawn.push((id, d.prototype, entity, original, shift, false));
            }
        }
        let mut activated = BTreeSet::new();
        for (id, prototype, e, mut original, shift, fresh) in spawn {
            if spawn_budget == 0
                || (start.elapsed() > Duration::from_millis(self.policy.row_budget_ms)
                    && spawn_budget < spawn_cap)
            {
                break;
            }
            ensure!(
                !world.entities.contains_key(&id),
                "world placement ID collision"
            );
            let has_spring = e.components.contains_key(crate::physics::SPRING);
            world.entities.insert(id, e);
            let needs_rebase = regional_actor(&self.index.prototypes[prototype as usize])
                || has_spring
                || !world.region_rebase_hooks.is_empty();
            if shift != Vec3::ZERO
                && needs_rebase
                && let Err(error) = world.rebase_root_components(id, shift)
            {
                world.entities.remove(&id);
                return Err(error);
            }
            if fresh
                && shift != Vec3::ZERO
                && (regional_actor(&self.index.prototypes[prototype as usize])
                    || has_spring
                    || world.entities.pool.has_any_for_entity(id)
                    || world.entities[&id].components != original.components)
            {
                original = world
                    .entities
                    .export_entity(id)?
                    .context("missing regional entity")?;
            }
            if regional_actor(&self.index.prototypes[prototype as usize]) {
                activated.insert(id);
                world.set_actor_cell(
                    id,
                    Some(absolute(
                        self.origin,
                        tile(world.entities[&id].local.w_axis.truncate()),
                    )),
                );
            }
            world.invalidate_region_bindings(id);
            world.region_live.insert(
                id,
                LiveRow {
                    prototype,
                    original,
                },
            );
            spawn_budget -= 1;
        }
        let mut demote_budget = self.policy.rows_per_tick;
        for id in departing {
            if demote_budget == 0
                || (start.elapsed() > Duration::from_millis(self.policy.row_budget_ms)
                    && demote_budget < self.policy.rows_per_tick)
            {
                break;
            }
            let live = world.region_live.remove(&id).unwrap();
            if let Some(value) = changed(id, &live, world)? {
                world.region_changes.insert(id, value);
            } else {
                world.region_changes.remove(&id);
            }
            world.invalidate_region_bindings(id);
            world.entities.remove(&id);
            world.set_actor_cell(id, None);
            demote_budget -= 1;
        }
        required.retain(|(id, _)| !world.region_live.contains_key(id));
        let ready = |sources: &[Vec3]| {
            self.contact_pages(sources, self.policy.activate_radius)
                .iter()
                .all(|i| self.pages.contains_key(i))
                && required.iter().all(|(_, b)| {
                    sources
                        .iter()
                        .all(|&p| !intersects(*b, p, self.policy.activate_radius))
                })
        };
        world.region_blocked.clear();
        world.region_waiting = keyed.is_empty() && !ready(actors);
        let tracked: BTreeSet<_> = keyed.iter().map(|(id, _)| *id).collect();
        for (&id, live) in &world.region_live {
            if regional_actor(&self.index.prototypes[live.prototype as usize])
                && !tracked.contains(&id)
                && (activated.contains(&id)
                    || !ready(&[world.entities[&id].local.w_axis.truncate()]))
            {
                world.region_blocked.insert(id);
            }
        }
        for (id, sources) in keyed {
            if !ready(sources) {
                world.region_blocked.insert(*id);
            }
        }
        let visible_cells: BTreeSet<_> = visible_all
            .iter()
            .map(|&i| self.index.regions[i].tile)
            .collect();
        let missing_visual = visual
            .iter()
            .filter(|i| !self.pages.contains_key(i))
            .count();
        let mut coarse = BTreeSet::new();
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
        for &tile in &visible_cells {
            if world.region_dirty_cells.contains(&tile)
                || world.region_changes.displaced.contains_key(&tile)
                || changed_cells.contains(&tile)
            {
                continue;
            }
            let first = self.index.coarse.partition_point(|p| p.tile < tile);
            if self.index.coarse.get(first).is_none_or(|p| p.tile != tile) {
                continue;
            }
            if self
                .grid
                .pages(tile)
                .iter()
                .all(|i| visual.contains(i) && self.pages.contains_key(i))
            {
                continue;
            }
            coarse.insert(tile);
        }
        let before_coarse = self.coarse_pages.len();
        self.coarse_pages.retain(|t, _| coarse.contains(t));
        let mut coarse_rebuild = before_coarse != self.coarse_pages.len();
        for &tile in &coarse {
            let first = self.index.coarse.partition_point(|p| p.tile < tile);
            let omitted_coarse = |id: Id, key_present: bool| {
                key_present
                    && (world.region_changes.records.get(&id).is_some_and(|delta| {
                        delta.as_ref().is_none_or(|d| {
                            regional_actor(&self.index.prototypes[d.prototype as usize])
                        })
                    }) || world.region_live.get(&id).is_some_and(|live| {
                        regional_actor(&self.index.prototypes[live.prototype as usize])
                            || world
                                .entities
                                .get(&id)
                                .is_some_and(|e| e.instance.is_some())
                    }))
            };
            let mut omitted: Vec<_> = self.index.coarse[first..]
                .iter()
                .take_while(|p| p.tile == tile)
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
            let c = cell_offset(tile, self.origin);
            let interest_cell = Some([c.x, c.z]);
            let cell_xf = Mat4::from_translation(c);
            let mut proxies = Vec::new();
            let mut animated = Vec::new();
            for (n, proxy) in self.index.coarse[first..]
                .iter()
                .take_while(|p| p.tile == tile)
                .enumerate()
            {
                let id = proxy
                    .key
                    .map_or((1u64 << 63) + (first + n) as u64, |key| FIRST + key);
                if omitted.binary_search(&id).is_ok() {
                    continue;
                }
                let p = Proxy {
                    interest_cell,
                    id,
                    mesh: proxy.mesh,
                    model: cell_xf * proxy.local,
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
                    omitted,
                    rows: proxies.into(),
                    animated,
                },
            );
            coarse_rebuild = true;
        }
        visual.retain(|&i| !coarse.contains(&self.index.regions[i].tile));
        let before = self.proxy_pages.len();
        self.proxy_pages.retain(|i, _| visual.contains(i));
        let mut rebuild = coarse_rebuild || before != self.proxy_pages.len();
        for &i in &visual {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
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
            let tile = self.index.regions[i].tile;
            let interest_cell = self
                .index
                .coarse
                .binary_search_by_key(&tile, |p| p.tile)
                .ok()
                .map(|_| {
                    let c = cell_offset(tile, self.origin);
                    [c.x, c.z]
                });
            let mut proxies = Vec::new();
            let mut animated = Vec::new();
            for row in rows.iter() {
                let id = row.id();
                if world.region_changes.records.contains_key(&id)
                    || world.region_live.contains_key(&id)
                {
                    continue;
                }
                let local = row.model(self.origin);
                let p = Proxy {
                    interest_cell,
                    id,
                    mesh: self.index.prototypes[row.prototype as usize].mesh,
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
                    omitted,
                    rows: proxies.into(),
                    animated,
                },
            );
            rebuild = true;
        }
        let dynamic_proxy = |id: Id, prototype: u32, model: Mat4, mesh: Option<Id>| {
            let pos = model.w_axis.truncate();
            let cell = absolute(self.origin, tile(pos));
            let actor = regional_actor(&self.index.prototypes[prototype as usize]);
            if !actor && coarse.contains(&cell) {
                return None;
            }
            let interest_cell = (!actor
                && self
                    .index
                    .coarse
                    .binary_search_by_key(&cell, |v| v.tile)
                    .is_ok())
            .then(|| {
                let c = cell_offset(cell, self.origin);
                [c.x, c.z]
            });
            let p = Proxy {
                id,
                mesh: mesh.unwrap_or(self.index.prototypes[prototype as usize].mesh),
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
                )
                .map(sample_dormant)
            })
            .collect();
        for page in self.proxy_pages.values().chain(self.coarse_pages.values()) {
            overrides.extend(page.animated.iter().map(|&(p, m)| sample(p, m)));
        }
        for (&id, row) in &world.region_live {
            if let Some(e) = world.entities.get(&id)
                && e.instance.is_none()
                && let Some(proxy) = dynamic_proxy(
                    id,
                    row.prototype,
                    e.local,
                    world.raw_component(id, PROXY_MESH).and_then(|m| m.as_u64()),
                )
            {
                overrides.push(proxy);
            }
        }
        if self.overrides.as_ref() != overrides.as_slice() {
            self.overrides = overrides.into();
            rebuild = true;
        }
        if rebuild {
            let mut blocks: Vec<_> = self
                .proxy_pages
                .values()
                .chain(self.coarse_pages.values())
                .map(|p| p.rows.clone())
                .collect();
            if !self.overrides.is_empty() {
                blocks.push(self.overrides.clone());
            }
            self.proxies = Arc::new(blocks);
        }
        let (mut detailed_cells, mut partial_cells, mut uncovered_cells) = (0, 0, 0);
        for cell in &visible_cells {
            if coarse.contains(cell) {
                continue;
            }
            let pages = self.grid.pages(*cell);
            let ready = pages.iter().filter(|i| self.pages.contains_key(i)).count();
            if ready == pages.len() {
                detailed_cells += 1;
            } else if ready == 0 {
                uncovered_cells += 1;
            } else {
                partial_cells += 1;
            }
        }
        self.counts = Counts {
            visual_cells: visible_cells.len(),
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
            pending: self.pending.len(),
            failed_pages: self.failures.len(),
            missing_visual,
            active: world.region_live.len(),
            proxies: self.proxies.iter().map(|p| p.len()).sum(),
            payload_bytes: self
                .pages
                .values()
                .map(|r| std::mem::size_of_val(&r[..]))
                .sum(),
        };
        self.visible_cells = visible_cells;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
