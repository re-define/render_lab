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
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

pub(super) const FIRST: Id = 1 << 48;
const PAGE_ROWS: usize = 128;
const CELL: f32 = 32.;
const JOBS: usize = 8;
const ROW_BUDGET: usize = 32;

#[derive(Clone, Serialize, Deserialize)]
pub struct Prototype {
    pub entity: Entity,
    pub interactive: bool,
    pub mesh: Id,
}
#[repr(C)]
#[derive(Pod, Zeroable, Copy, Clone)]
pub struct Placement {
    prototype: u32,
    matrix: [f32; 16],
}
impl Placement {
    pub fn new(prototype: u32, local: Mat4) -> Self {
        Self {
            prototype,
            matrix: local.to_cols_array(),
        }
    }
    fn local(&self) -> Mat4 {
        Mat4::from_cols_array(&self.matrix)
    }
}
#[derive(Clone, Serialize, Deserialize)]
struct Region {
    tile: [i32; 2],
    first: Id,
    count: usize,
    digest: String,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct WorldIndex {
    format: u32,
    pub prototypes: Vec<Prototype>,
    #[serde(default)]
    pub contact_clocks: Vec<String>,
    #[serde(default = "default_visual_radius")]
    pub visual_radius: f32,
    #[serde(default)]
    pub prefetch_margin: f32,
    regions: Vec<Region>,
    #[serde(skip)]
    directory: PathBuf,
}
fn default_visual_radius() -> f32 {
    48.
}
fn tile(p: Vec3) -> [i32; 2] {
    [(p.x / CELL).floor() as i32, (p.z / CELL).floor() as i32]
}
fn distance2(a: Vec3, b: Vec3) -> f32 {
    (a.x - b.x).powi(2) + (a.z - b.z).powi(2)
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn publish(dir: &Path, key: &str, bytes: &[u8]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join(key);
    if path.exists() {
        ensure!(fs::read(&path)? == bytes, "world page content mismatch");
        return Ok(());
    }
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(bytes)?;
    if let Err(err) = file.persist_noclobber(&path) {
        if err.error.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(err.into());
        }
        ensure!(fs::read(path)? == bytes, "world page content mismatch");
    }
    Ok(())
}
impl WorldIndex {
    /// Cook once; subsequent openings read the directory without touching any placement payload.
    pub fn open_or_cook(
        directory: &Path,
        build: impl FnOnce(&Path) -> Result<Self>,
    ) -> Result<Self> {
        let manifest = directory.join("directory.json");
        if let Ok(file) = fs::File::open(&manifest) {
            ensure!(
                file.metadata()?.len() <= 64 << 20,
                "oversized world directory"
            );
            let mut index: Self = serde_json::from_reader(std::io::BufReader::new(file))?;
            index.validate()?;
            index.directory = directory.to_owned();
            return Ok(index);
        }
        let index = build(directory)?;
        publish(directory, "directory.json", &serde_json::to_vec(&index)?)?;
        Ok(index)
    }
    pub fn cook(
        directory: &Path,
        prototypes: Vec<Prototype>,
        rows: impl IntoIterator<Item = Placement>,
    ) -> Result<Self> {
        let mut cells = BTreeMap::<[i32; 2], Vec<Placement>>::new();
        for row in rows {
            ensure!(
                row.local().is_finite() && (row.prototype as usize) < prototypes.len(),
                "invalid world placement"
            );
            cells
                .entry(tile(row.local().w_axis.truncate()))
                .or_default()
                .push(row);
        }
        let mut regions = Vec::new();
        let mut first = FIRST;
        for (tile, items) in cells {
            for page in items.chunks(PAGE_ROWS) {
                let bytes = bytemuck::cast_slice(page);
                let key = digest(bytes);
                publish(directory, &key, bytes)?;
                regions.push(Region {
                    tile,
                    first,
                    count: page.len(),
                    digest: key,
                });
                first += page.len() as u64;
            }
        }
        let index = Self {
            format: 1,
            visual_radius: default_visual_radius(),
            prefetch_margin: 0.,
            contact_clocks: vec![],
            prototypes,
            regions,
            directory: directory.to_owned(),
        };
        index.validate()?;
        Ok(index)
    }
    pub fn placements(&self) -> usize {
        self.regions.iter().map(|r| r.count).sum()
    }
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(self.format == 1, "unsupported world index");
        ensure!(
            self.visual_radius.is_finite()
                && self.visual_radius > 0.
                && self.prefetch_margin.is_finite()
                && self.prefetch_margin >= 0.
                && self.visual_radius + self.prefetch_margin <= 1024.,
            "invalid region view range"
        );
        let mut first = FIRST;
        for r in &self.regions {
            ensure!(
                r.first == first
                    && (1..=PAGE_ROWS).contains(&r.count)
                    && r.digest.len() == 64
                    && r.digest.bytes().all(|c| c.is_ascii_hexdigit()),
                "invalid region directory"
            );
            first = first
                .checked_add(r.count as u64)
                .context("world ID overflow")?;
        }
        for p in &self.prototypes {
            ensure!(
                p.entity.parent.is_none() && p.entity.instance.is_none(),
                "world prototype must be a local simulation template"
            );
            if let Some(c) = p.entity.components.get(crate::physics::COLLIDER) {
                serde_json::from_value::<crate::physics::BoxCollider>(c.clone())?.validate()?;
            }
        }
        Ok(())
    }
    fn payload(&self, i: usize) -> Result<Vec<u8>> {
        let r = &self.regions[i];
        let mut data = Vec::new();
        fs::File::open(self.directory.join(&r.digest))?
            .take((r.count * size_of::<Placement>() + 1) as u64)
            .read_to_end(&mut data)?;
        ensure!(
            data.len() == r.count * size_of::<Placement>() && digest(&data) == r.digest,
            "corrupt world region"
        );
        Ok(data)
    }
    pub(super) fn export(&self, dir: &Path) -> Result<()> {
        self.validate()?;
        let dest = dir.join("regions");
        for (i, r) in self.regions.iter().enumerate() {
            let path = dest.join(&r.digest);
            if path == self.directory.join(&r.digest) {
                continue;
            }
            publish(&dest, &r.digest, &self.payload(i)?)?;
        }
        Ok(())
    }
    pub(super) fn relocate(&mut self, dir: &Path) -> Result<()> {
        self.validate()?;
        self.directory = dir.join("regions");
        Ok(())
    }
    fn read(&self, i: usize) -> Result<Arc<[Placement]>> {
        let data = self.payload(i)?;
        let mut rows = Vec::new();
        for bytes in data.chunks_exact(size_of::<Placement>()) {
            let row: Placement = bytemuck::pod_read_unaligned(bytes);
            ensure!(
                (row.prototype as usize) < self.prototypes.len()
                    && row.local().is_finite()
                    && tile(row.local().w_axis.truncate()) == self.regions[i].tile,
                "invalid world page row"
            );
            rows.push(row);
        }
        Ok(rows.into())
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Override {
    prototype: u32,
    authored: Mat4,
    entity: Entity,
}
pub type Changes = BTreeMap<Id, Option<Override>>;
#[derive(Clone)]
pub(super) struct LiveRow {
    prototype: u32,
    original: Entity,
}
#[derive(Clone, Copy, PartialEq)]
pub struct Proxy {
    pub id: Id,
    pub mesh: Id,
    pub model: Mat4,
}
pub type ProxySet = Arc<Vec<Arc<[Proxy]>>>;
#[derive(Default, Clone, Copy, Debug)]
pub struct Counts {
    pub pages: usize,
    pub pending: usize,
    pub missing_visual: usize,
    pub active: usize,
    pub proxies: usize,
    pub payload_bytes: usize,
}
struct ProxyPage {
    omitted: Vec<Id>,
    rows: Arc<[Proxy]>,
}
pub struct Residency {
    index: Arc<WorldIndex>,
    grid: BTreeMap<[i32; 2], Vec<usize>>,
    jobs: mpsc::SyncSender<usize>,
    replies: mpsc::Receiver<(usize, Result<Arc<[Placement]>>)>,
    pending: BTreeSet<usize>,
    pages: BTreeMap<usize, Arc<[Placement]>>,
    proxy_pages: BTreeMap<usize, ProxyPage>,
    overrides: Arc<[Proxy]>,
    proxies: ProxySet,
    counts: Counts,
}
fn changed(id: Id, row: &LiveRow, world: &World) -> Result<Option<Option<Override>>> {
    let Some(e) = world.entities.get(&id) else {
        return Ok(Some(None));
    };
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
        prototype: row.prototype,
        authored: row.original.local,
        entity: exported,
    })))
}
impl World {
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
        if self.entities.has_component(id, crate::physics::COLLIDER) {
            self.binding_changed(crate::physics::COLLIDER);
        }
    }
    pub(super) fn validate_regions(&self) -> Result<()> {
        if let Some(index) = &self.regions {
            index.validate()?;
            let end = index
                .regions
                .last()
                .map_or(FIRST, |r| r.first + r.count as u64);
            ensure!(
                self.entities
                    .keys()
                    .all(|id| *id < FIRST || self.region_live.contains_key(id)),
                "persistent entity overlaps placement ID range"
            );
            for (&id, v) in &self.region_changes {
                ensure!(
                    (FIRST..end).contains(&id)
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
        ensure!(
            id >= FIRST
                && index
                    .regions
                    .last()
                    .is_some_and(|r| id < r.first + r.count as u64),
            "unknown placement"
        );
        self.invalidate_region_bindings(id);
        self.entities.remove(&id);
        self.region_live.remove(&id);
        self.region_changes.insert(id, None);
        Ok(())
    }
}
impl Residency {
    pub fn open(world: &World) -> Result<Option<Self>> {
        let Some(index) = world.regions.clone() else {
            return Ok(None);
        };
        index.validate()?;
        let mut grid = BTreeMap::<_, Vec<_>>::new();
        for (i, r) in index.regions.iter().enumerate() {
            grid.entry(r.tile).or_default().push(i);
        }
        let (jobs, worker) = mpsc::sync_channel::<usize>(JOBS);
        let (out, replies) = mpsc::channel();
        let files = index.clone();
        std::thread::Builder::new()
            .name("lab-world-pages".into())
            .spawn(move || {
                for id in worker {
                    if out.send((id, files.read(id))).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Some(Self {
            index,
            grid,
            jobs,
            replies,
            pending: Default::default(),
            pages: Default::default(),
            proxy_pages: Default::default(),
            overrides: Default::default(),
            proxies: Default::default(),
            counts: Default::default(),
        }))
    }
    pub fn proxies(&self) -> ProxySet {
        self.proxies.clone()
    }
    pub fn counts(&self) -> Counts {
        self.counts
    }
    fn interested(&self, sources: &[Vec3], radius: f32, set: &mut BTreeSet<usize>) {
        for &p in sources {
            let lo = tile(p - Vec3::splat(radius));
            let hi = tile(p + Vec3::splat(radius));
            for x in lo[0]..=hi[0] {
                for z in lo[1]..=hi[1] {
                    if let Some(v) = self.grid.get(&[x, z]) {
                        set.extend(v)
                    }
                }
            }
        }
    }
    /// Camera and simulation sources are independent. This operation never waits for disk or GPU.
    pub fn advance(&mut self, world: &mut World, views: &[Vec3], actors: &[Vec3]) -> Result<()> {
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
        }
        let mut contact = BTreeSet::new();
        self.interested(actors, 10., &mut contact);
        let wanted: BTreeSet<_> = contact.union(&preload).copied().collect();
        for (id, result) in self.replies.try_iter() {
            self.pending.remove(&id);
            if wanted.contains(&id) {
                self.pages.insert(id, result?);
            }
        }
        self.pages.retain(|k, _| wanted.contains(k));
        // A cold view fills from its nearest cells first. Already resident prefetch pages
        // become drawable when the view moves without another file read.
        let mut requests: Vec<_> = wanted
            .iter()
            .copied()
            .filter(|i| !self.pages.contains_key(i) && !self.pending.contains(i))
            .collect();
        requests.sort_by_cached_key(|&i| {
            let [x, z] = self.index.regions[i].tile;
            let center = Vec3::new((x as f32 + 0.5) * CELL, 0., (z as f32 + 0.5) * CELL);
            let interactive = contact.contains(&i);
            let d = (if interactive { actors } else { views })
                .iter()
                .map(|p| distance2(*p, center))
                .fold(f32::INFINITY, f32::min);
            (!interactive, !visual.contains(&i), d.to_bits())
        });
        for i in requests {
            if self.pending.len() >= JOBS {
                break;
            }
            if self.jobs.try_send(i).is_ok() {
                self.pending.insert(i);
            }
        }
        let near = |pos: Vec3, r: f32| actors.iter().any(|&a| distance2(a, pos) <= r * r);
        let mut required = BTreeSet::new();
        let mut budget = ROW_BUDGET;
        let start = Instant::now();
        let mut departing = Vec::new();
        for &id in world.region_live.keys() {
            if world
                .entities
                .get(&id)
                .is_none_or(|e| !near(e.local.w_axis.truncate(), 10.))
            {
                departing.push(id);
            }
        }
        for id in departing {
            if budget == 0 || start.elapsed() > Duration::from_millis(1) {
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
            budget -= 1;
        }
        let mut spawn = Vec::new();
        let mut close = BTreeSet::new();
        self.interested(actors, 7., &mut close);
        for i in close {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
            for (n, row) in rows.iter().enumerate() {
                let id = self.index.regions[i].first + n as u64;
                if self.index.prototypes[row.prototype as usize].interactive
                    && !world.region_changes.contains_key(&id)
                    && near(row.local().w_axis.truncate(), 7.)
                {
                    required.insert(id);
                }
                if !self.index.prototypes[row.prototype as usize].interactive
                    || world.region_live.contains_key(&id)
                    || world.region_changes.contains_key(&id)
                {
                    continue;
                }
                if near(row.local().w_axis.truncate(), 7.) && spawn.len() < budget {
                    let mut e = self.index.prototypes[row.prototype as usize].entity.clone();
                    e.local = row.local();
                    spawn.push((id, row.prototype, e.clone(), e));
                }
            }
        }
        for (&id, delta) in &world.region_changes {
            if spawn.len() >= budget {
                break;
            }
            if let Some(d) = delta
                && !world.region_live.contains_key(&id)
                && near(d.entity.local.w_axis.truncate(), 7.)
            {
                let mut original = self.index.prototypes[d.prototype as usize].entity.clone();
                original.local = d.authored;
                spawn.push((id, d.prototype, d.entity.clone(), original));
            }
        }
        for (id, prototype, e, original) in spawn {
            if start.elapsed() > Duration::from_millis(1) && budget < ROW_BUDGET {
                break;
            }
            ensure!(
                !world.entities.contains_key(&id),
                "world placement ID collision"
            );
            world.entities.insert(id, e);
            world.invalidate_region_bindings(id);
            world.region_live.insert(
                id,
                LiveRow {
                    prototype,
                    original,
                },
            );
            budget -= 1;
        }
        let overrides_ready = world.region_changes.iter().all(|(id, v)| {
            v.as_ref().is_none_or(|d| {
                !near(d.entity.local.w_axis.truncate(), 7.) || world.region_live.contains_key(id)
            })
        });
        world.region_waiting = !overrides_ready
            || contact.iter().any(|i| !self.pages.contains_key(i))
            || required
                .iter()
                .any(|id| !world.region_live.contains_key(id));
        let before = self.proxy_pages.len();
        self.proxy_pages.retain(|i, _| visual.contains(i));
        let mut rebuild = before != self.proxy_pages.len();
        for &i in &visual {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
            let first = self.index.regions[i].first;
            let range = first..first + rows.len() as u64;
            let mut omitted: Vec<_> = world
                .region_changes
                .range(range.clone())
                .map(|(&id, _)| id)
                .chain(world.region_live.range(range).map(|(&id, _)| id))
                .collect();
            omitted.sort_unstable();
            omitted.dedup();
            if self
                .proxy_pages
                .get(&i)
                .is_some_and(|p| p.omitted == omitted)
            {
                continue;
            }
            let mut proxies = Vec::new();
            for (n, row) in rows.iter().enumerate() {
                let id = first + n as u64;
                if world.region_changes.contains_key(&id) || world.region_live.contains_key(&id) {
                    continue;
                }
                let local = row.local();
                proxies.push(Proxy {
                    id,
                    mesh: self.index.prototypes[row.prototype as usize].mesh,
                    model: local,
                });
            }
            self.proxy_pages.insert(
                i,
                ProxyPage {
                    omitted,
                    rows: proxies.into(),
                },
            );
            rebuild = true;
        }
        let mut overrides: Vec<_> = world
            .region_changes
            .iter()
            .filter_map(|(&id, v)| {
                if world.region_live.contains_key(&id) {
                    return None;
                }
                let d = v.as_ref()?;
                let m = world.entities.get(&id).map_or(d.entity.local, |e| e.local);
                views
                    .iter()
                    .any(|&p| distance2(p, m.w_axis.truncate()) <= self.index.visual_radius.powi(2))
                    .then_some(Proxy {
                        id,
                        mesh: self.index.prototypes[d.prototype as usize].mesh,
                        model: m,
                    })
            })
            .collect();
        for (&id, row) in &world.region_live {
            if let Some(e) = world.entities.get(&id)
                && views.iter().any(|&p| {
                    distance2(p, e.local.w_axis.truncate()) <= self.index.visual_radius.powi(2)
                })
            {
                overrides.push(Proxy {
                    id,
                    mesh: self.index.prototypes[row.prototype as usize].mesh,
                    model: e.local,
                });
            }
        }
        if self.overrides.as_ref() != overrides.as_slice() {
            self.overrides = overrides.into();
            rebuild = true;
        }
        if rebuild {
            let mut blocks: Vec<_> = self.proxy_pages.values().map(|p| p.rows.clone()).collect();
            if !self.overrides.is_empty() {
                blocks.push(self.overrides.clone());
            }
            self.proxies = Arc::new(blocks);
        }
        self.counts = Counts {
            pages: self.pages.len(),
            pending: self.pending.len(),
            missing_visual: visual
                .iter()
                .filter(|i| !self.pages.contains_key(i))
                .count(),
            active: world.region_live.len(),
            proxies: self.proxies.iter().map(|p| p.len()).sum(),
            payload_bytes: self
                .pages
                .values()
                .map(|r| std::mem::size_of_val(&r[..]))
                .sum(),
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests;
