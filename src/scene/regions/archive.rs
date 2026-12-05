//! Stable authored placements and immutable, range-addressed sector packs.
use super::*;
#[path = "directory.rs"]
mod directory;
#[derive(Clone, Serialize, Deserialize)]
pub struct Prototype {
    pub entity: Entity,
    pub interactive: bool,
    pub mesh: Id,
}
impl Prototype {
    pub(super) fn contact_only(&self) -> bool {
        let c = &self.entity.components;
        c.contains_key(terrain::SOURCE)
            || self.interactive
                && self.mesh == 0
                && !regional_actor(self)
                && self.entity.instance.is_none()
                && self.entity.animation.is_none()
                && self.entity.light.is_none()
                && [
                    crate::physics::COLLIDER,
                    crate::physics::CAPSULE,
                    crate::physics::HEIGHTFIELD,
                ]
                .iter()
                .any(|&k| c.contains_key(k))
    }
}
/// An authored identity is independent of page order, position and prototype.
#[repr(C)]
#[derive(Pod, Zeroable, Copy, Clone)]
pub struct Placement {
    pub(super) key: u64,
    pub(super) cell: [i64; 2],
    pub(super) matrix: [f32; 16],
    pub(super) prototype: u32,
    pub(super) reserved: u32,
}
impl Placement {
    pub fn identified(key: u64, prototype: u32, model: Mat4) -> Self {
        let snap_axis = |v: f32| -> (i64, f32) {
            let d = f64::from(v);
            let c = (d / f64::from(CELL)).floor();
            let mut cell = c as i64;
            let mut rem = (d - c * f64::from(CELL)) as f32;
            if rem >= CELL {
                cell = cell.saturating_add(1);
                rem = 0.;
            } else if rem < 0. {
                rem = 0.;
            }
            (cell, rem)
        };
        let p = model.w_axis.truncate();
        let (cx, lx) = snap_axis(p.x);
        let (cz, lz) = snap_axis(p.z);
        let mut local = model;
        local.w_axis.x = lx;
        local.w_axis.z = lz;
        Self::in_cell(key, prototype, [cx, cz], local)
    }
    /// Author in integer world cells to preserve sub-metre precision far from the origin.
    pub fn in_cell(key: u64, prototype: u32, cell: [i64; 2], local: Mat4) -> Self {
        Self {
            key,
            cell,
            prototype,
            matrix: local.to_cols_array(),
            reserved: 0,
        }
    }
    pub(super) fn local(&self) -> Mat4 {
        Mat4::from_cols_array(&self.matrix)
    }
    pub(super) fn model(&self, origin: [i64; 2]) -> Mat4 {
        Mat4::from_translation(cell_offset(self.cell, origin)) * self.local()
    }
    pub(super) fn id(&self) -> Id {
        FIRST + self.key
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Region {
    pub(super) tile: [i64; 2],
    pub(super) count: usize,
    pub(super) contact: bool,
    #[serde(default)]
    pub(super) actors: bool,
    #[serde(default)]
    pub(super) contact_only: bool,
    // Cell-relative XZ bounds include transformed contact shapes that cross cell borders.
    pub(super) bounds: [f32; 4],
    pub(super) pack: String,
    pub(super) offset: u64,
    #[serde(default)]
    pub(super) stored_bytes: usize,
    pub(super) digest: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(alias = "terrain_ids")]
    pub(super) contact_ids: Vec<u32>,
    #[serde(skip)]
    pub(super) local_templates: Arc<BTreeMap<u32, catalog::ContactTemplate>>,
}
impl Region {
    pub(super) fn file_bytes(&self) -> usize {
        if self.stored_bytes == 0 {
            self.count * size_of::<Placement>()
        } else {
            self.stored_bytes
        }
    }
    pub(super) fn decode_bytes(&self, index: &WorldIndex) -> Result<usize> {
        let mut n = 3 * self.count * size_of::<Placement>();
        for &id in &self.contact_ids {
            let p = index
                .shared(id)
                .or_else(|| self.local_templates.get(&id).map(|p| &p.template))
                .context("missing contact budget descriptor")?;
            if let Some(source) = terrain::source(p)? {
                n += 3 * source.bytes();
            }
        }
        Ok(n)
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct CellProxy {
    pub(super) tile: [i64; 2],
    pub(super) mesh: Id,
    pub(super) local: Mat4,
    /// Placement key shared by both representations, independent of mesh and page order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) key: Option<u64>,
}
const fn default_sector_cells() -> u16 {
    8
}
fn check_sector_size(width: u16) -> Result<()> {
    ensure!(
        (1..=256).contains(&width),
        "sector size must fit an 8-bit local cell coordinate"
    );
    Ok(())
}
#[derive(Clone)]
pub struct WorldIndex {
    pub(super) format: u32,
    pub prototypes: Vec<Prototype>,
    pub(super) extra_prototypes: BTreeMap<u32, Prototype>,
    pub(super) prototype_count: usize,
    pub(super) shards: Vec<catalog::Shard>,
    pub(super) prefabs: BTreeMap<u32, Vec<Entity>>,
    pub(super) scenery: visual::VisualDirectory,
    pub contact_clocks: Vec<String>,
    pub visual_radius: f32,
    pub prefetch_margin: f32,
    /// Maximum feedback iterations before exposing a new world's starting viewpoint. Zero draws immediately.
    pub startup_refinement_frames: u16,
    sector_cells: u16,
    pub(super) regions: Vec<Region>,
    pub(super) objects: String,
    spatial_object_table: bool,
    pub(super) packages: Vec<coarse::Package>,
    pub(super) coarse: Vec<CellProxy>,
    pub(super) directory: PathBuf,
    object_table: Arc<std::sync::Mutex<Option<(PathBuf, fs::File, u64)>>>,
}
impl Serialize for WorldIndex {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut out = serializer.serialize_struct("WorldIndex", 11)?;
        out.serialize_field("startup_refinement_frames", &self.startup_refinement_frames)?;
        out.serialize_field("format", &self.format)?;
        out.serialize_field("scenery", &self.scenery)?;
        out.serialize_field("prototypes", &self.prototypes)?;
        if !self.shards.is_empty() {
            out.serialize_field("page_sectors", &self.shards)?;
            out.serialize_field("prototype_count", &self.prototype_count)?;
            out.serialize_field("extra_prototypes", &self.extra_prototypes)?;
        }
        if !self.prefabs.is_empty() {
            out.serialize_field("prefabs", &self.prefabs)?;
        }
        out.serialize_field("contact_clocks", &self.contact_clocks)?;
        out.serialize_field("visual_radius", &self.visual_radius)?;
        out.serialize_field("prefetch_margin", &self.prefetch_margin)?;
        out.serialize_field("sector_cells", &self.sector_cells)?;
        out.serialize_field(
            "sectors",
            &directory::Packed(&self.regions, self.sector_cells),
        )?;
        out.serialize_field("objects", &self.objects)?;
        out.serialize_field("spatial_object_table", &self.spatial_object_table)?;
        if !self.packages.is_empty() {
            out.serialize_field("coarse_sectors", &self.packages)?;
        }
        out.serialize_field("coarse", &self.coarse)?;
        out.end()
    }
}
impl<'de> Deserialize<'de> for WorldIndex {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Directory {
            format: u32,
            #[serde(default)]
            scenery: visual::VisualDirectory,
            prototypes: Vec<Prototype>,
            #[serde(default)]
            extra_prototypes: BTreeMap<u32, Prototype>,
            #[serde(default)]
            prototype_count: usize,
            #[serde(default)]
            page_sectors: Vec<catalog::Shard>,
            #[serde(default)]
            prefabs: BTreeMap<u32, Vec<Entity>>,
            #[serde(default)]
            contact_clocks: Vec<String>,
            visual_radius: Option<f32>,
            prefetch_margin: Option<f32>,
            #[serde(default)]
            startup_refinement_frames: u16,
            #[serde(default = "default_sector_cells")]
            sector_cells: u16,
            #[serde(rename = "sectors", alias = "regions")]
            regions: directory::Directory,
            objects: String,
            #[serde(default)]
            spatial_object_table: bool,
            #[serde(default)]
            coarse: Vec<CellProxy>,
            #[serde(default)]
            coarse_sectors: Vec<coarse::Package>,
        }
        let data = Directory::deserialize(deserializer)?;
        check_sector_size(data.sector_cells).map_err(serde::de::Error::custom)?;
        // An omitted interest override inherits the project setting.
        let (visual_radius, prefetch_margin) = match (data.visual_radius, data.prefetch_margin) {
            (Some(radius), Some(margin)) => (radius, margin),
            (radius, margin) => {
                let r = settings::Settings::load()
                    .map_err(serde::de::Error::custom)?
                    .regions;
                (
                    radius.unwrap_or(r.visual_radius),
                    margin.unwrap_or(r.prefetch_margin),
                )
            }
        };
        Ok(Self {
            format: data.format,
            scenery: data.scenery,
            prototype_count: data.prototype_count.max(data.prototypes.len()),
            prototypes: data.prototypes,
            extra_prototypes: data.extra_prototypes,
            shards: data.page_sectors,
            prefabs: data.prefabs,
            contact_clocks: data.contact_clocks,
            visual_radius,
            prefetch_margin,
            startup_refinement_frames: data.startup_refinement_frames,
            sector_cells: data.sector_cells,
            regions: data
                .regions
                .unpack(data.sector_cells)
                .map_err(serde::de::Error::custom)?,
            objects: data.objects,
            spatial_object_table: data.spatial_object_table,
            packages: data.coarse_sectors,
            coarse: data.coarse,
            directory: PathBuf::new(),
            object_table: Default::default(),
        })
    }
}
pub(super) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub(super) fn publish(dir: &Path, key: &str, bytes: &[u8]) -> Result<()> {
    fs::create_dir_all(dir)
        .with_context(|| format!("creating region directory {}", dir.display()))?;
    // tempfile passes both paths directly to SetFileAttributesW/MoveFileExW. Rust's Windows
    // canonicalize returns an extended-length absolute directory for the source AND destination.
    #[cfg(windows)]
    let dir = fs::canonicalize(dir)
        .with_context(|| format!("resolving region directory {}", dir.display()))?;
    let path = dir.join(key);
    let verify = || -> Result<()> {
        let stored = fs::read(&path)
            .with_context(|| format!("reading published region file {}", path.display()))?;
        ensure!(
            stored == bytes,
            "region file content mismatch at {}",
            path.display()
        );
        Ok(())
    };
    if path
        .try_exists()
        .with_context(|| format!("checking region file {}", path.display()))?
    {
        return verify();
    }
    let mut file = tempfile::NamedTempFile::new_in(&dir)
        .with_context(|| format!("creating temporary file for {}", path.display()))?;
    file.write_all(bytes)
        .with_context(|| format!("writing {} for {}", file.path().display(), path.display()))?;
    if let Err(err) = file.persist_noclobber(&path) {
        if err.error.kind() == std::io::ErrorKind::AlreadyExists {
            return verify();
        }
        let source = err.file.path().to_owned();
        return Err(err.error)
            .with_context(|| format!("publishing {} to {}", source.display(), path.display()));
    }
    Ok(())
}
pub(super) fn valid_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|c| c.is_ascii_hexdigit())
}

impl WorldIndex {
    /// Apply the scene's interest policy both to a freshly published manifest and to a reused layout.
    pub(crate) fn open_or_cook_with_interest(
        directory: &Path,
        visual_radius: f32,
        prefetch_margin: f32,
        build: impl FnOnce(&Path) -> Result<Self>,
    ) -> Result<Self> {
        settings::view_range(visual_radius, prefetch_margin)?;
        let apply = |mut index: Self| {
            index.visual_radius = visual_radius;
            index.prefetch_margin = prefetch_margin;
            index
        };
        Self::open_or_cook(directory, |dir| build(dir).map(apply)).map(apply)
    }

    /// Cook once; subsequent openings read the directory without touching any placement payload.
    pub fn open_or_cook(
        directory: &Path,
        build: impl FnOnce(&Path) -> Result<Self>,
    ) -> Result<Self> {
        let manifest = directory.join("directory-v4.json");
        let existing = match fs::File::open(&manifest) {
            Ok(file) => Some(file),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("opening region manifest {}", manifest.display()));
            }
        };
        if let Some(file) = existing {
            ensure!(
                file.metadata()?.len() <= 64 << 20,
                "oversized world directory {}",
                manifest.display()
            );
            let mut index: Self = serde_json::from_reader(std::io::BufReader::new(file))
                .with_context(|| format!("reading region manifest {}", manifest.display()))?;
            index
                .validate()
                .with_context(|| format!("validating region manifest {}", manifest.display()))?;
            index.directory = directory.to_owned();
            return Ok(index);
        }
        let mut index = build(directory)?;
        index.package_page_directory()?;
        index
            .validate()
            .context("validating authored world directory")?;
        publish(directory, "directory-v4.json", &serde_json::to_vec(&index)?)?;
        Ok(index)
    }
    pub fn cook(
        directory: &Path,
        prototypes: Vec<Prototype>,
        rows: impl IntoIterator<Item = Placement>,
    ) -> Result<Self> {
        Self::cook_with_sector_size(directory, prototypes, rows, default_sector_cells())
    }
    pub fn sector_cells(&self) -> u16 {
        self.sector_cells
    }
    pub fn sector_of(&self, cell: [i64; 2]) -> [i64; 2] {
        cell.map(|v| v.div_euclid(i64::from(self.sector_cells)))
    }
    /// Pack nearby cells into a shared file; individual pages remain independently addressable.
    pub fn cook_with_sector_size(
        directory: &Path,
        prototypes: Vec<Prototype>,
        rows: impl IntoIterator<Item = Placement>,
        sector_cells: u16,
    ) -> Result<Self> {
        check_sector_size(sector_cells)?;
        let mut groups = BTreeMap::<([i64; 2], [i64; 2], bool, bool, bool), Vec<Placement>>::new();
        let shapes = prototype_shapes(&prototypes)?;
        let mut ids = BTreeMap::new();
        for row in rows {
            ensure!(
                row.key < (1u64 << 63) - FIRST
                    && row.local().is_finite()
                    && (row.prototype as usize) < prototypes.len()
                    && tile(row.local().w_axis.truncate()) == [0, 0],
                "invalid world placement"
            );
            ensure!(
                ids.insert(row.id(), row.cell).is_none(),
                "duplicate authored placement key {}",
                row.key
            );
            let group = row
                .cell
                .map(|axis| axis.div_euclid(i64::from(sector_cells)));
            groups
                .entry((
                    group,
                    row.cell,
                    prototypes[row.prototype as usize].interactive,
                    regional_actor(&prototypes[row.prototype as usize]),
                    prototypes[row.prototype as usize].contact_only(),
                ))
                .or_default()
                .push(row);
        }
        let mut object_bytes = Vec::with_capacity(ids.len() * 24);
        for (id, cell) in ids {
            object_bytes.extend(id.to_le_bytes());
            for axis in cell {
                object_bytes.extend(axis.to_le_bytes());
            }
        }
        let objects = digest(&object_bytes);
        publish(directory, &objects, &object_bytes)?;
        let mut regions = Vec::new();
        let mut packs = BTreeMap::<[i64; 2], (Vec<u8>, Vec<usize>)>::new();
        for ((macro_cell, tile, contact, actors, contact_only), mut items) in groups {
            items.sort_unstable_by_key(|r| r.key);
            let (pack, members) = packs.entry(macro_cell).or_default();
            for page in items.chunks(PAGE_ROWS) {
                let bytes = super::pack::encode(page);
                let mut bounds = [
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ];
                for row in page {
                    let b = footprint(shapes[row.prototype as usize], row.local());
                    bounds = [
                        bounds[0].min(b[0]),
                        bounds[1].min(b[1]),
                        bounds[2].max(b[2]),
                        bounds[3].max(b[3]),
                    ];
                }
                members.push(regions.len());
                regions.push(Region {
                    tile,
                    contact,
                    actors,
                    contact_only,
                    bounds,
                    offset: pack.len() as u64,
                    count: page.len(),
                    digest: digest(&bytes),
                    stored_bytes: bytes.len(),
                    contact_ids: page
                        .iter()
                        .filter(|row| prototypes[row.prototype as usize].contact_only())
                        .map(|row| row.prototype)
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect(),
                    local_templates: Default::default(),
                    pack: String::new(),
                });
                pack.extend_from_slice(&bytes);
            }
        }
        for (_, (bytes, members)) in packs {
            let key = digest(&bytes);
            publish(directory, &key, &bytes)?;
            for index in members {
                regions[index].pack.clone_from(&key);
            }
        }
        let policy = settings::Settings::load()?.regions;
        let index = Self {
            format: 2,
            spatial_object_table: true,
            objects,
            packages: Vec::new(),
            coarse: Vec::new(),
            visual_radius: policy.visual_radius,
            prefetch_margin: policy.prefetch_margin,
            startup_refinement_frames: 0,
            contact_clocks: vec![],
            sector_cells,
            prototype_count: prototypes.len(),
            extra_prototypes: Default::default(),
            shards: Vec::new(),
            prototypes,
            prefabs: Default::default(),
            scenery: Default::default(),
            regions,
            directory: directory.to_owned(),
            object_table: Default::default(),
        };
        index.validate()?;
        Ok(index)
    }
    /// Assign a cell-local, premerged mesh. Its fine pages take visibility as one group.
    pub fn set_cell_proxy(&mut self, tile: [i64; 2], mesh: Id, local: Mat4) -> Result<()> {
        self.set_cell_proxies_identified(tile, vec![(mesh, local, None)])
    }
    /// A one-to-one coarse part can retain its authored placement ID across page handovers.
    /// Authored coarse geometry in the local coordinates of one cell, including its stable key.
    pub(crate) fn authored_coarse_cell(
        &self,
        tile: [i64; 2],
    ) -> impl Iterator<Item = (Id, Mat4, Option<u64>)> + '_ {
        let start = self.coarse.partition_point(|p| p.tile < tile);
        self.coarse[start..]
            .iter()
            .take_while(move |p| p.tile == tile)
            .map(|p| (p.mesh, p.local, p.key))
    }

    pub fn set_cell_proxies_identified(
        &mut self,
        tile: [i64; 2],
        parts: Vec<(Id, Mat4, Option<u64>)>,
    ) -> Result<()> {
        ensure!(
            self.packages.is_empty(),
            "coarse geometry has already been packaged"
        );
        let start = self.coarse.partition_point(|p| p.tile < tile);
        let end = self.coarse.partition_point(|p| p.tile <= tile);
        self.coarse.splice(
            start..end,
            parts.into_iter().map(|(mesh, local, key)| CellProxy {
                tile,
                mesh,
                local,
                key,
            }),
        );
        Ok(())
    }
    // The id index stays on disk; a deletion can locate the authored aggregate even if no pages are live.
    pub(super) fn object_cell(&self, id: Id) -> Result<Option<Option<[i64; 2]>>> {
        let path = self.directory.join(&self.objects);
        let mut guard = self.object_table.lock().unwrap();
        let needs_open = guard.as_ref().is_none_or(|(cached, _, _)| cached != &path);
        if needs_open {
            let f = fs::File::open(&path)
                .with_context(|| format!("opening region object index {}", path.display()))?;
            let size = f.metadata()?.len();
            *guard = Some((path.clone(), f, size));
        }
        let (_, f, size) = guard.as_mut().unwrap();
        let stride = if self.spatial_object_table { 24 } else { 8 };
        let size = *size;
        ensure!(size % stride == 0, "invalid object table length");
        let (mut lo, mut hi) = (0, size / stride);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            f.seek(SeekFrom::Start(mid * stride))?;
            let mut bytes = [0; 8];
            f.read_exact(&mut bytes)?;
            match u64::from_le_bytes(bytes).cmp(&id) {
                std::cmp::Ordering::Equal => {
                    let cell = if self.spatial_object_table {
                        let mut c = [0; 2];
                        for axis in &mut c {
                            f.read_exact(&mut bytes)?;
                            *axis = i64::from_le_bytes(bytes);
                        }
                        Some(c)
                    } else {
                        None
                    };
                    return Ok(Some(cell));
                }
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }
    pub(in crate::scene) fn can_spawn_component(&self, key: &str) -> bool {
        self.templates()
            .any(|p| p.interactive && p.entity.components.contains_key(key))
            || self
                .prefabs
                .values()
                .flatten()
                .any(|member| member.components.contains_key(key))
    }
    pub fn templates(&self) -> impl Iterator<Item = &Prototype> {
        self.prototypes.iter().chain(self.extra_prototypes.values())
    }
    pub(super) fn shared(&self, id: u32) -> Option<&Prototype> {
        self.prototypes
            .get(id as usize)
            .or_else(|| self.extra_prototypes.get(&id))
    }
    pub(super) fn is_actor(&self, id: u32) -> bool {
        self.shared(id).is_some_and(regional_actor)
    }
    pub fn placements(&self) -> usize {
        self.regions.iter().map(|r| r.count).sum::<usize>()
            + self.shards.iter().map(|s| s.placements).sum::<usize>()
    }
    /// Describe authored storage without opening any placement pack.
    pub fn layout_counts(&self) -> (usize, usize, usize) {
        let packs: BTreeSet<_> = self.regions.iter().map(|r| r.pack.as_str()).collect();
        let cells = self.regions.chunk_by(|a, b| a.tile == b.tile).count();
        (
            packs.len() + self.shards.len(),
            cells + self.shards.iter().map(|s| s.cells).sum::<usize>(),
            self.placements(),
        )
    }
    pub(in crate::scene) fn validate(&self) -> Result<()> {
        ensure!(self.format == 2, "unsupported world index");
        settings::view_range(self.visual_radius, self.prefetch_margin)?;
        ensure!(valid_key(&self.objects), "invalid object directory");
        for r in &self.regions {
            ensure!(
                (1..=PAGE_ROWS).contains(&r.count)
                    && (r.stored_bytes == 0 || super::pack::valid_len(r.count, r.stored_bytes))
                    && valid_key(&r.digest)
                    && valid_key(&r.pack)
                    && r.offset.checked_add(r.file_bytes() as u64).is_some()
                    && r.bounds.iter().all(|v| v.is_finite())
                    && r.bounds[0] <= r.bounds[2]
                    && r.bounds[1] <= r.bounds[3],
                "invalid region directory"
            );
        }
        catalog::validate_index(self)?;
        self.check_packages()?;
        self.scenery.validate()?;
        self.validate_prefabs()?;
        let mut proxy_keys = BTreeSet::new();
        ensure!(
            self.coarse.iter().all(|p| p.local.is_finite()
                && p.key
                    .is_none_or(|key| key < (1u64 << 63) - FIRST && proxy_keys.insert(key))),
            "invalid cell proxy"
        );
        for p in self.templates() {
            if let Some(tag) = p.entity.components.get(REGIONAL_ACTOR) {
                ensure!(tag.is_boolean(), "regional actor marker must be a boolean");
            }
            if let Some(s) = terrain::source(p)? {
                s.extent()?;
                ensure!(
                    p.interactive && !regional_actor(p),
                    "archived heightfield requires an interactive static prototype"
                );
            }
            ensure!(
                !regional_actor(p) || p.interactive,
                "body prototypes must enable simulation"
            );
            ensure!(
                p.entity.parent.is_none(),
                "world prototype must be a local simulation template"
            );
            if let Some(c) = p.entity.components.get(crate::physics::COLLIDER) {
                serde_json::from_value::<crate::physics::BoxCollider>(c.clone())?.validate()?;
            }
            if let Some(h) = p.entity.components.get(crate::physics::HEIGHTFIELD) {
                serde_json::from_value::<crate::physics::HeightField>(h.clone())?.validate()?;
            }
            if let Some(c) = p.entity.components.get(crate::physics::CAPSULE) {
                serde_json::from_value::<crate::physics::Capsule>(c.clone())?.validate()?;
            }
        }
        Ok(())
    }
    // Open each pack once per dispatch. Adjacent requested pages share a single range read.
    pub(super) fn read_batch(
        &self,
        mut jobs: Vec<(usize, Arc<Region>)>,
        send: &mpsc::Sender<io::Reply<DecodedPage>>,
    ) {
        jobs.sort_unstable_by(|a, b| (&a.1.pack, a.1.offset).cmp(&(&b.1.pack, b.1.offset)));
        for group in jobs.chunk_by(|a, b| a.1.pack == b.1.pack) {
            let path = self.directory.join(&group[0].1.pack);
            let file = fs::File::open(&path);
            let mut file = match file {
                Ok(f) => f,
                Err(e) => {
                    for (i, _) in group {
                        let _ = send.send((
                            *i,
                            Err(anyhow::anyhow!(
                                "opening region pack {}: {e}",
                                path.display()
                            )),
                        ));
                    }
                    continue;
                }
            };
            for run in group.chunk_by(|a, b| {
                let r = &a.1;
                r.offset + r.file_bytes() as u64 == b.1.offset
            }) {
                let start = run[0].1.offset;
                let length: usize = run.iter().map(|(_, r)| r.file_bytes()).sum();
                let mut data = Vec::with_capacity(length);
                let read = file.seek(SeekFrom::Start(start)).and_then(|_| {
                    Read::by_ref(&mut file)
                        .take(length as u64)
                        .read_to_end(&mut data)
                });
                for (i, r) in run {
                    let offset = (r.offset - start) as usize;
                    let result = match &read {
                        Err(e) => Err(anyhow::anyhow!("{e}")),
                        Ok(_) => data
                            .get(offset..offset + r.file_bytes())
                            .context("truncated world page")
                            .and_then(|bytes| self.decode(r, bytes))
                            .and_then(|(rows, deps)| DecodedPage::load(self, rows, deps, r)),
                    };
                    let result = result.with_context(|| {
                        format!(
                            "reading page {} from {} at offset {}",
                            r.digest,
                            path.display(),
                            r.offset
                        )
                    });
                    if send.send((*i, result)).is_err() {
                        return;
                    }
                }
            }
        }
    }
    pub(in crate::scene) fn export(&self, dir: &Path) -> Result<()> {
        self.validate()?;
        let dest = dir.join("regions");
        if dest == self.directory {
            return Ok(());
        }
        self.scenery.export(&self.directory, &dest)?;
        let mut keys: BTreeSet<_> = self
            .regions
            .iter()
            .map(|r| r.pack.clone())
            .chain(self.packages.iter().map(|p| p.key.clone()))
            .chain(std::iter::once(self.objects.clone()))
            .collect();
        for prototype in self.templates() {
            if let Some(source) = terrain::source(prototype)? {
                keys.insert(source.digest);
            }
        }
        catalog::export_keys(self, &mut keys)?;
        for key in &keys {
            if dest.join(key) == self.directory.join(key) {
                continue;
            }
            let source = self.directory.join(key);
            let bytes = fs::read(&source)
                .with_context(|| format!("exporting region file {}", source.display()))?;
            ensure!(
                digest(&bytes) == *key,
                "corrupt region file {}",
                source.display()
            );
            publish(&dest, key, &bytes)?;
        }
        Ok(())
    }
    pub(in crate::scene) fn relocate(&mut self, dir: &Path) -> Result<()> {
        self.validate()?;
        self.directory = dir.join("regions");
        Ok(())
    }
    fn decode(
        &self,
        region: &Region,
        data: &[u8],
    ) -> Result<(Arc<[Placement]>, Vec<super::pack::PackDependency>)> {
        ensure!(digest(data) == region.digest, "corrupt world region");
        ensure!(
            data.len() == region.file_bytes(),
            "invalid placement payload length"
        );
        let (rows, dependencies) = if region.stored_bytes == 0 {
            (
                data.chunks_exact(size_of::<Placement>())
                    .map(bytemuck::pod_read_unaligned)
                    .collect(),
                Vec::new(),
            )
        } else {
            let decoded = super::pack::decode_with_deps(data, region.tile, region.count)?;
            (decoded.rows, decoded.dependencies)
        };
        for row in &rows {
            ensure!(
                (row.prototype as usize) < self.prototype_count
                    && row.local().is_finite()
                    && row.cell == region.tile
                    && tile(row.local().w_axis.truncate()) == [0, 0]
                    && row.key < (1u64 << 63) - FIRST
                    && (!self.prefabs.contains_key(&row.prototype) || row.key < (1u64 << 53))
                    && self
                        .shared(row.prototype)
                        .or_else(|| region
                            .local_templates
                            .get(&row.prototype)
                            .map(|p| &p.template))
                        .is_some_and(|p| p.interactive == region.contact),
                "invalid world page row"
            );
        }
        Ok((rows.into(), dependencies))
    }
}
