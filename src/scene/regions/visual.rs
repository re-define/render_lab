//! Immutable visual sectors have their own camera interest, independent of simulation activation.
use super::*;
use crate::assets::registry::{
    ASSET_CLUSTER_BASE, ASSET_MESH_BASE, AssetDigest, AssetHandle, ClusterMesh,
};
use crate::config::regions::Regions;
use crate::scene::{Instance, Mesh};
use std::sync::OnceLock;
const VISUAL_BASE: Id = crate::scene::id::VISUAL_BASE;

/// Injectable loader decoding a cooked `.clod` cluster archive into a [`ClusterMesh`].
/// Registered by `render::clusters::archive` so `scene` never imports `render`.
pub type ClusterLoader = fn(&Path) -> Result<ClusterMesh>;

static CLUSTER_LOADER: OnceLock<ClusterLoader> = OnceLock::new();

/// Register the backend loader used when streaming `VisualAsset::Cluster` sectors.
pub fn register_cluster_loader(loader: ClusterLoader) {
    let _ = CLUSTER_LOADER.set(loader);
}

pub(super) fn load_cluster_file(path: &Path) -> Result<ClusterMesh> {
    let loader = CLUSTER_LOADER
        .get()
        .context("missing visual cluster loader; register via render::clusters::archive")?;
    loader(path)
}

fn parse_digest(hex: &str) -> Result<AssetDigest> {
    ensure!(hex.len() == 64, "invalid visual asset digest length");
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(hex.as_bytes().chunks_exact(2)) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .context("invalid hex in asset digest")?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .context("invalid hex in asset digest")?;
        *slot = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

#[derive(Clone)]
enum VisualPayload {
    Mesh(Arc<Mesh>),
    Cluster(Arc<ClusterMesh>),
}

impl VisualPayload {
    fn bytes(&self) -> usize {
        let mesh = match self {
            Self::Mesh(m) => m,
            Self::Cluster(c) => &c.mesh,
        };
        mesh.positions.len() * 32 + mesh.indices.len() * 4
    }
}

#[derive(Clone, Copy)]
enum VisualHandle {
    Mesh(AssetHandle<Mesh>, usize),
    Cluster(AssetHandle<ClusterMesh>, usize),
}

impl VisualHandle {
    fn mesh_id(self) -> Id {
        match self {
            Self::Mesh(h, _) => ASSET_MESH_BASE | h.bits(),
            Self::Cluster(h, _) => ASSET_CLUSTER_BASE | h.bits(),
        }
    }
    fn release(self, world: &mut World) -> usize {
        let assets = world.assets_mut();
        match self {
            Self::Mesh(h, bytes) => usize::from(assets.meshes_mut().release(h)) * bytes,
            Self::Cluster(h, bytes) => usize::from(assets.clusters_mut().release(h)) * bytes,
        }
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VisualAsset {
    Shared(Id),
    Mesh(String),
    Cluster(String),
}
#[derive(Clone, Serialize, Deserialize)]
pub struct VisualPart {
    pub name: String,
    pub asset: VisualAsset,
    pub material: Id,
    pub local: Mat4,
    #[serde(default)]
    pub components: crate::scene::ComponentSet,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct VisualSector {
    pub cell: [i64; 2],
    pub bounds: [f32; 4],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<VisualPart>,
}
#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct VisualDirectory {
    horizon: f32,
    sectors: Vec<VisualSector>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    manifests: Vec<String>,
    #[serde(default)]
    staging_bytes: Vec<usize>,
}

fn clod_files(path: &Path) -> Vec<PathBuf> {
    ["clod", "pages", "index"]
        .into_iter()
        .map(|e| path.with_extension(e))
        .collect()
}
fn install_file(from: &Path, to: &Path) -> Result<()> {
    if to.is_file() {
        return Ok(());
    }
    let dir = to.parent().context("missing visual archive directory")?;
    fs::create_dir_all(dir)?;
    if fs::hard_link(from, to).is_err() && !to.is_file() {
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        std::io::copy(&mut fs::File::open(from)?, tmp.as_file_mut())?;
        if let Err(e) = tmp.persist_noclobber(to)
            && !to.is_file()
        {
            return Err(e.error.into());
        }
    }
    Ok(())
}

impl VisualAsset {
    pub fn cook_cluster(dir: &Path, path: &Path) -> Result<Self> {
        let files = clod_files(path);
        let mut hash = Sha256::new();
        // Include page and object tables in the package identity. Copies remain independently loadable.
        for (i, f) in files.iter().enumerate() {
            if i > 0 && !f.is_file() {
                continue;
            }
            hash.update([i as u8]);
            hash.update(Sha256::digest(fs::read(f)?));
        }
        let key = format!("{:x}", hash.finalize());
        for (i, (from, to)) in files.iter().zip(clod_files(&dir.join(&key))).enumerate() {
            if i == 0 || from.is_file() {
                install_file(from, &to)?;
            }
        }
        Ok(Self::Cluster(key))
    }
    pub fn cook_mesh(dir: &Path, mesh: &Mesh) -> Result<Self> {
        let n = mesh.positions.len();
        ensure!(
            n == mesh.normals.len()
                && n == mesh.uv.len()
                && mesh.joints.is_empty()
                && mesh.weights.is_empty(),
            "visual mesh requires static vertex streams"
        );
        let mut data = Vec::with_capacity(8 + n * 32 + mesh.indices.len() * 4);
        data.extend(u32::try_from(n)?.to_le_bytes());
        data.extend(u32::try_from(mesh.indices.len())?.to_le_bytes());
        data.extend(bytemuck::cast_slice::<_, u8>(&mesh.positions));
        data.extend(bytemuck::cast_slice::<_, u8>(&mesh.normals));
        data.extend(bytemuck::cast_slice::<_, u8>(&mesh.uv));
        data.extend(bytemuck::cast_slice::<_, u8>(&mesh.indices));
        let key = archive::digest(&data);
        archive::publish(dir, &key, &data)?;
        Ok(Self::Mesh(key))
    }
    fn staging_bytes(&self, dir: &Path) -> Result<usize> {
        let file_bytes =
            |p: &Path| -> Result<usize> { Ok(usize::try_from(fs::metadata(p)?.len())?) };
        match self {
            Self::Shared(_) => Ok(0),
            Self::Mesh(k) => Ok(file_bytes(&dir.join(k))?
                .checked_mul(3)
                .context("visual mesh size overflow")?),
            Self::Cluster(k) => {
                let path = dir.join(k);
                let mut n = file_bytes(&path.with_extension("clod"))?;
                let table = path.with_extension("index");
                if table.is_file() {
                    n = n
                        .checked_add(file_bytes(&table)?)
                        .context("cluster directory too large")?;
                }
                n.checked_mul(4).context("cluster staging size overflow")
            }
        }
    }
    fn load(&self, dir: &Path) -> Result<Option<VisualPayload>> {
        match self {
            Self::Shared(_) => Ok(None),
            Self::Cluster(key) => {
                let path = dir.join(key).with_extension("clod");
                let loader = CLUSTER_LOADER.get().context(
                    "missing visual cluster loader; register via render::clusters::archive",
                )?;
                let cluster = loader(&path)?;
                Ok(Some(VisualPayload::Cluster(Arc::new(cluster))))
            }
            Self::Mesh(key) => {
                let data = fs::read(dir.join(key))?;
                ensure!(
                    data.len() >= 8 && archive::digest(&data) == *key,
                    "corrupt visual mesh {key}"
                );
                let n = u32::from_le_bytes(data[..4].try_into()?) as usize;
                let faces = u32::from_le_bytes(data[4..8].try_into()?) as usize;
                ensure!(
                    8 + n * 32 + faces * 4 == data.len() && faces.is_multiple_of(3),
                    "invalid visual mesh streams"
                );
                let mut cursor = &data[8..];
                fn read<T: Pod>(src: &mut &[u8], n: usize) -> Vec<T> {
                    let (bytes, tail) = src.split_at(n * size_of::<T>());
                    *src = tail;
                    bytes
                        .chunks_exact(size_of::<T>())
                        .map(bytemuck::pod_read_unaligned)
                        .collect()
                }
                let mesh = Mesh {
                    positions: read(&mut cursor, n),
                    normals: read(&mut cursor, n),
                    uv: read(&mut cursor, n),
                    indices: read(&mut cursor, faces),
                    joints: vec![],
                    weights: vec![],
                };
                ensure!(
                    mesh.indices.iter().all(|&i| (i as usize) < n),
                    "invalid visual mesh indices"
                );
                Ok(Some(VisualPayload::Mesh(Arc::new(mesh))))
            }
        }
    }
}
impl WorldIndex {
    pub fn set_visual_sectors(&mut self, horizon: f32, sectors: Vec<VisualSector>) -> Result<()> {
        let mut directory = VisualDirectory {
            horizon,
            sectors,
            manifests: Vec::new(),
            staging_bytes: Vec::new(),
        };
        directory.validate()?;
        for s in &mut directory.sectors {
            let data = rmp_serde::to_vec_named(&s.parts)?;
            let key = archive::digest(&data);
            archive::publish(&self.directory, &key, &data)?;
            let mut bytes = data.len() * 4;
            for asset in s.parts.iter().map(|p| &p.asset).collect::<BTreeSet<_>>() {
                bytes = bytes
                    .checked_add(asset.staging_bytes(&self.directory)?)
                    .context("visual staging size overflow")?;
            }
            directory.staging_bytes.push(bytes);
            directory.manifests.push(key);
            s.parts = Vec::new();
        }
        self.scenery = directory;
        Ok(())
    }
    pub fn visual_sector_count(&self) -> usize {
        self.scenery.sectors.len()
    }
}
impl VisualDirectory {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.sectors.is_empty()
                || self.horizon.is_finite()
                    && (0.0..=65_536.0).contains(&self.horizon)
                    && self.horizon > 0.,
            "invalid visual horizon"
        );
        ensure!(
            self.manifests.is_empty()
                || self.manifests.len() == self.sectors.len()
                    && self.manifests.iter().all(|k| super::archive::valid_key(k)),
            "invalid visual sector manifest table"
        );
        ensure!(
            self.staging_bytes.is_empty() || self.staging_bytes.len() == self.sectors.len(),
            "invalid visual staging table"
        );
        for sector in &self.sectors {
            let [x, z, ex, ez] = sector.bounds;
            ensure!(
                sector.bounds.iter().all(|v| v.is_finite())
                    && sector.bounds.iter().all(|v| v.abs() <= 65_536.)
                    && x <= ex
                    && z <= ez
                    && (self.manifests.is_empty() != sector.parts.is_empty()),
                "invalid visual sector"
            );
            if !sector.parts.is_empty() {
                Self::check_parts(&sector.parts)?;
            }
        }
        Ok(())
    }
    fn check_parts(parts: &[VisualPart]) -> Result<()> {
        ensure!(
            (1..=256).contains(&parts.len()),
            "invalid visual part count"
        );
        for part in parts {
            ensure!(part.local.is_finite(), "invalid visual transform");
            if let VisualAsset::Mesh(k) | VisualAsset::Cluster(k) = &part.asset {
                ensure!(super::archive::valid_key(k), "invalid visual asset key");
            }
        }
        Ok(())
    }
    pub(super) fn parts(&self, dir: &Path, i: usize) -> Result<Vec<VisualPart>> {
        let Some(key) = self.manifests.get(i) else {
            return Ok(self.sectors[i].parts.clone());
        };
        let data = fs::read(dir.join(key))?;
        ensure!(
            archive::digest(&data) == *key,
            "corrupt visual sector manifest {key}"
        );
        let parts: Vec<_> = if data.first() == Some(&b'[') {
            serde_json::from_slice(&data)?
        } else {
            rmp_serde::from_slice(&data)?
        };
        Self::check_parts(&parts)?;
        Ok(parts)
    }
    pub(super) fn export(&self, dir: &Path, dest: &Path) -> Result<()> {
        if dir == dest {
            return Ok(());
        }
        for i in 0..self.sectors.len() {
            let parts = self.parts(dir, i)?;
            if let Some(k) = self.manifests.get(i) {
                install_file(&dir.join(k), &dest.join(k))?;
            }
            for part in parts {
                match &part.asset {
                    VisualAsset::Shared(_) => {}
                    VisualAsset::Mesh(k) => install_file(&dir.join(k), &dest.join(k))?,
                    VisualAsset::Cluster(k) => {
                        for (i, (a, b)) in clod_files(&dir.join(k))
                            .iter()
                            .zip(clod_files(&dest.join(k)))
                            .enumerate()
                        {
                            if i == 0 || a.exists() {
                                install_file(a, &b)?
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
struct Loaded {
    parts: Vec<VisualPart>,
    assets: BTreeMap<VisualAsset, Arc<VisualPayload>>,
}
impl Loaded {
    fn read(
        index: &WorldIndex,
        i: usize,
        allowance: usize,
        cache: &crate::assets::SharedAssets<VisualAsset, VisualPayload>,
    ) -> Result<Self> {
        let mut assets = BTreeMap::new();
        let manifest_cost = if let Some(key) = index.scenery.manifests.get(i) {
            usize::try_from(fs::metadata(index.directory.join(key))?.len())?
                .checked_mul(4)
                .context("visual manifest too large")?
        } else {
            0
        };
        let mut remaining = allowance
            .checked_sub(manifest_cost)
            .context("visual manifest exceeds its staging reservation")?;
        let parts = index.scenery.parts(&index.directory, i)?;
        for p in &parts {
            if matches!(p.asset, VisualAsset::Shared(_)) || assets.contains_key(&p.asset) {
                continue;
            }
            let cost = p.asset.staging_bytes(&index.directory)?;
            remaining = remaining
                .checked_sub(cost)
                .context("visual asset exceeds its cooked staging reservation")?;
            let value = cache.acquire(&p.asset, || {
                p.asset
                    .load(&index.directory)?
                    .map(Arc::new)
                    .context("missing visual asset data")
            })?;
            assets.insert(p.asset.clone(), value);
        }
        Ok(Self { parts, assets })
    }

    fn publish(
        self,
        world: &mut World,
        sector: usize,
        cell: [i64; 2],
    ) -> Result<(ActiveSector, usize)> {
        for (n, p) in self.parts.iter().enumerate() {
            let id = visual_id(sector, n);
            ensure!(
                !world.entities.contains_key(&(id + 1)),
                "visual sector ID collision"
            );
            ensure!(
                world
                    .entities
                    .get(&p.material)
                    .is_some_and(Entity::has_material),
                "missing visual material {}",
                p.material
            );
            if let VisualAsset::Shared(mesh) = p.asset {
                ensure!(
                    world.resolve_mesh(mesh).is_some(),
                    "missing shared visual mesh"
                );
            }
        }
        // Acquire each distinct content key in `WorldAssets` without injecting fake mesh rows
        // into `world.entities`, keeping the ECS change journal intact across sector churn.
        let mut handles = BTreeMap::new();
        let mut added_bytes = 0;
        for (key, payload) in &self.assets {
            let digest = match key {
                VisualAsset::Mesh(hex) | VisualAsset::Cluster(hex) => parse_digest(hex)?,
                VisualAsset::Shared(_) => continue,
            };
            let bytes = payload.bytes();
            let (handle, fresh) = match payload.as_ref() {
                VisualPayload::Mesh(mesh) => {
                    let (h, fresh) = world.assets_mut().meshes_mut().acquire(&digest, mesh);
                    (VisualHandle::Mesh(h, bytes), fresh)
                }
                VisualPayload::Cluster(cluster) => {
                    let (h, fresh) = world.assets_mut().clusters_mut().acquire(&digest, cluster);
                    (VisualHandle::Cluster(h, bytes), fresh)
                }
            };
            if fresh {
                added_bytes += bytes;
            }
            handles.insert(key.clone(), handle);
        }
        let parts = self.parts.len();
        for (n, p) in self.parts.into_iter().enumerate() {
            let id = visual_id(sector, n);
            let mesh = match &p.asset {
                VisualAsset::Shared(id) => *id,
                key => handles[key].mesh_id(),
            };
            world.entities.insert(
                id + 1,
                Entity {
                    name: p.name,
                    local: Mat4::from_translation(cell_offset(cell, world.region_origin)) * p.local,
                    instance: Some(Instance::new(mesh, Some(p.material))),
                    components: p.components,
                    ..Default::default()
                },
            );
            world.partition.visual_rows.insert(id + 1);
        }
        Ok((
            ActiveSector {
                parts,
                handles: handles.into_values().collect(),
            },
            added_bytes,
        ))
    }
}
struct ActiveSector {
    parts: usize,
    handles: Vec<VisualHandle>,
}
pub(super) struct VisualStream {
    resident_bytes: usize,
    index: Arc<WorldIndex>,
    bins: BTreeMap<[i64; 2], Vec<usize>>,
    jobs: Option<io::Loader<(usize, usize), Loaded>>,
    pub(super) requests: staging::Requests,
    active: BTreeMap<usize, ActiveSector>,
}
pub(super) struct Stats {
    pub pending: usize,
    pub failures: usize,
    pub resident: usize,
    pub missing: usize,
    pub bytes: usize,
}
fn visual_id(sector: usize, part: usize) -> Id {
    VISUAL_BASE | (sector as u64) << 9 | (part as u64) << 1
}
impl VisualStream {
    pub(super) fn open(index: Arc<WorldIndex>) -> Result<Self> {
        let mut bins = BTreeMap::<_, Vec<_>>::new();
        for (i, s) in index.scenery.sectors.iter().enumerate() {
            let lo = absolute(s.cell, tile(Vec3::new(s.bounds[0], 0., s.bounds[1])));
            let hi = absolute(s.cell, tile(Vec3::new(s.bounds[2], 0., s.bounds[3])));
            let [x, z] = index.sector_of(lo);
            let [ex, ez] = index.sector_of(hi);
            for a in x..=ex {
                for b in z..=ez {
                    bins.entry([a, b]).or_default().push(i);
                }
            }
        }
        let jobs = if bins.is_empty() {
            None
        } else {
            let files = index.clone();
            let cache = crate::assets::SharedAssets::default();
            Some(io::Loader::new(move |(i, allowance), out| {
                let _ = out.send((i, Loaded::read(&files, i, allowance, &cache)));
            })?)
        };
        Ok(Self {
            index,
            bins,
            jobs,
            requests: Default::default(),
            active: Default::default(),
            resident_bytes: 0,
        })
    }
    pub(super) fn errors(&self) -> impl Iterator<Item = (&str, &anyhow::Error)> {
        self.requests.failures.iter().map(|(i, (_, e))| {
            (
                self.index
                    .scenery
                    .manifests
                    .get(*i)
                    .map(String::as_str)
                    .unwrap_or("inline visual sector"),
                e,
            )
        })
    }
    pub(super) fn advance(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        now: Instant,
        policy: &Regions,
        budget: &mut staging::Budget,
    ) -> Result<Stats> {
        let Some(jobs) = &self.jobs else {
            return Ok(Stats {
                pending: 0,
                failures: 0,
                resident: 0,
                missing: 0,
                bytes: 0,
            });
        };
        let r = self.index.scenery.horizon;
        let reach = r + self.index.prefetch_margin;
        let retain = reach + CELL;
        let mut wanted = BTreeMap::<usize, f32>::new();
        let mut visited = BTreeSet::new();
        for &eye in views {
            visited.clear();
            let low = self
                .index
                .sector_of(world.region_cell_at(eye - Vec3::splat(retain)));
            let high = self
                .index
                .sector_of(world.region_cell_at(eye + Vec3::splat(retain)));
            for x in low[0]..=high[0] {
                for z in low[1]..=high[1] {
                    for &i in self.bins.get(&[x, z]).into_iter().flatten() {
                        if !visited.insert(i) {
                            continue;
                        }
                        let s = &self.index.scenery.sectors[i];
                        let p = eye - cell_offset(s.cell, world.region_origin);
                        let [x, z, ex, ez] = s.bounds;
                        let d = (p.x - p.x.clamp(x, ex)).hypot(p.z - p.z.clamp(z, ez));
                        if d <= reach || self.active.contains_key(&i) && d <= retain {
                            wanted.entry(i).and_modify(|v| *v = v.min(d)).or_insert(d);
                        }
                    }
                }
            }
        }
        self.requests.failures.retain(|i, _| wanted.contains_key(i));
        self.requests.cancel_unwanted(|i| wanted.contains_key(&i));
        let mut evicted_rows = Vec::new();
        self.active.retain(|&i, active| {
            if wanted.contains_key(&i) {
                return true;
            }
            for n in 0..active.parts {
                let id = visual_id(i, n) + 1;
                world.partition.visual_rows.remove(&id);
                evicted_rows.push(id);
            }
            for &h in &active.handles {
                self.resident_bytes = self.resident_bytes.saturating_sub(h.release(world));
            }
            false
        });
        if !evicted_rows.is_empty() {
            world.entities.discard_batch(&evicted_rows);
        }
        let start = Instant::now();
        while let Ok((i, result)) = jobs.replies.try_recv() {
            self.requests.complete(budget, i);
            if !wanted.contains_key(&i) {
                continue;
            }
            match result
                .and_then(|loaded| loaded.publish(world, i, self.index.scenery.sectors[i].cell))
            {
                Ok((active, added_bytes)) => {
                    self.resident_bytes += added_bytes;
                    self.active.insert(i, active);
                    self.requests.failures.remove(&i);
                }
                Err(e) => {
                    self.requests
                        .failures
                        .insert(i, (now + Duration::from_millis(policy.retry_ms), e));
                }
            }
            if start.elapsed() >= Duration::from_millis(policy.row_budget_ms) {
                break;
            }
        }
        let mut requests: Vec<_> = wanted
            .iter()
            .filter(|(i, _)| {
                !self.active.contains_key(i)
                    && !self.requests.pending.contains_key(i)
                    && self
                        .requests
                        .failures
                        .get(i)
                        .is_none_or(|(retry, _)| *retry <= now)
            })
            .collect();
        requests.sort_by(|a, b| a.1.total_cmp(b.1));
        for (&i, _) in requests.into_iter().take(
            policy
                .visual_pending_sectors
                .saturating_sub(self.requests.pending.len()),
        ) {
            let bytes = self
                .index
                .scenery
                .staging_bytes
                .get(i)
                .copied()
                .unwrap_or(budget.limit);
            if let Some(cancel) =
                self.requests
                    .admit_cancellable(budget, i, bytes, now, policy.retry_ms)
            {
                jobs.submit_cancellable(io::Priority::Visible, i, cancel, (i, bytes));
            }
        }
        Ok(Stats {
            pending: self.requests.pending.len(),
            failures: self.requests.failures.len(),
            resident: self.active.len(),
            missing: wanted
                .iter()
                .filter(|(i, d)| **d <= r && !self.active.contains_key(i))
                .count(),
            bytes: self.resident_bytes,
        })
    }
}
