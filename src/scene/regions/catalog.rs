//! Content-addressed page directories. A shard's bounds include support shapes that extend
//! beyond its owning sector. Page IDs are stable across eviction and late worker replies.
use super::*;
use archive::Region;
use staging::Budget;

pub(super) struct ContactTemplate {
    pub template: Prototype,
    pub shape: Option<crate::physics::BoxCollider>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Shard {
    pub origin: [i64; 2],
    pub bounds: [f32; 4],
    pub key: String,
    pub bytes: usize,
    pub base: usize,
    pub pages: usize,
    pub cells: usize,
    pub placements: usize,
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    pages: Vec<Region>,
    #[serde(alias = "terrain")]
    contact_templates: BTreeMap<u32, Prototype>,
}
impl WorldIndex {
    pub(crate) fn has_inline_pages(&self) -> bool {
        !self.regions.is_empty()
    }
    pub(crate) fn package_page_directory(&mut self) -> Result<()> {
        if self.regions.is_empty() {
            return Ok(());
        }
        let mut shards = Vec::new();
        let mut detached = BTreeSet::new();
        let mut base = 0;
        for pages in self
            .regions
            .chunk_by(|a, b| self.sector_of(a.tile) == self.sector_of(b.tile))
        {
            let origin = pages[0].tile;
            let mut bounds = [0., 0., CELL, CELL];
            let mut contact_templates = BTreeMap::new();
            for page in pages {
                let p = cell_offset(page.tile, origin);
                bounds[0] = bounds[0].min(p.x + page.bounds[0].min(0.));
                bounds[1] = bounds[1].min(p.z + page.bounds[1].min(0.));
                bounds[2] = bounds[2].max(p.x + page.bounds[2].max(CELL));
                bounds[3] = bounds[3].max(p.z + page.bounds[3].max(CELL));
                for &id in &page.contact_ids {
                    if !self.prefabs.contains_key(&id) {
                        contact_templates
                            .entry(id)
                            .or_insert_with(|| self.prototypes[id as usize].clone());
                        detached.insert(id);
                    }
                }
            }
            let data = serde_json::to_vec(&Manifest {
                pages: pages.to_vec(),
                contact_templates,
            })?;
            let key = archive::digest(&data);
            archive::publish(&self.directory, &key, &data)?;
            shards.push(Shard {
                origin,
                bounds,
                key,
                bytes: data.len(),
                base,
                pages: pages.len(),
                cells: pages.chunk_by(|a, b| a.tile == b.tile).count(),
                placements: pages.iter().map(|p| p.count).sum(),
            });
            base += pages.len();
        }
        if let Some(&first) = detached.first() {
            for (i, p) in self.prototypes.drain(first as usize..).enumerate() {
                let id = first + i as u32;
                if !detached.contains(&id) {
                    self.extra_prototypes.insert(id, p);
                }
            }
        }
        self.shards = shards;
        self.regions = Vec::new();
        Ok(())
    }
}
pub(super) fn validate_index(index: &WorldIndex) -> Result<()> {
    let mut base = 0;
    for s in &index.shards {
        ensure!(
            index.regions.is_empty()
                && s.base == base
                && s.pages > 0
                && s.cells > 0
                && s.cells <= s.pages
                && s.placements >= s.pages
                && (1..=64 << 20).contains(&s.bytes)
                && s.key.len() == 64
                && s.key.bytes().all(|c| c.is_ascii_hexdigit())
                && s.bounds.iter().all(|p| p.is_finite())
                && s.bounds[0] <= s.bounds[2]
                && s.bounds[1] <= s.bounds[3],
            "invalid page sector header"
        );
        base = base.checked_add(s.pages).context("page index overflow")?;
    }
    ensure!(
        index
            .extra_prototypes
            .keys()
            .all(|&id| (index.prototypes.len()..index.prototype_count).contains(&(id as usize))),
        "invalid shared prototype slot"
    );
    Ok(())
}
fn read(index: &WorldIndex, s: &Shard) -> Result<Manifest> {
    let mut data = Vec::with_capacity(s.bytes);
    fs::File::open(index.directory.join(&s.key))?
        .take(s.bytes as u64 + 1)
        .read_to_end(&mut data)?;
    ensure!(
        data.len() == s.bytes && archive::digest(&data) == s.key,
        "corrupt page sector {}",
        s.key
    );
    let m: Manifest = serde_json::from_slice(&data)?;
    ensure!(
        m.pages.len() == s.pages
            && m.pages
                .iter()
                .all(|r| index.sector_of(r.tile) == index.sector_of(s.origin)
                    && (1..=PAGE_ROWS).contains(&r.count)
                    && r.pack.len() == 64
                    && r.pack.bytes().all(|c| c.is_ascii_hexdigit())
                    && r.digest.len() == 64
                    && r.digest.bytes().all(|c| c.is_ascii_hexdigit())
                    && r.bounds.iter().all(|v| v.is_finite())
                    && r.bounds[0] <= r.bounds[2]
                    && r.bounds[1] <= r.bounds[3]
                    && r.offset
                        .checked_add((r.count * size_of::<Placement>()) as u64)
                        .is_some()),
        "invalid page sector payload"
    );
    Ok(m)
}
pub(super) fn export_keys(index: &WorldIndex, keys: &mut BTreeSet<String>) -> Result<()> {
    for s in &index.shards {
        let m = read(index, s)?;
        keys.insert(s.key.clone());
        keys.extend(m.pages.into_iter().map(|r| r.pack));
        for p in m.contact_templates.values() {
            if let Some(source) = terrain::source(p)? {
                keys.insert(source.digest);
            }
        }
    }
    Ok(())
}
fn load(index: &WorldIndex, i: usize) -> Result<Vec<Arc<Region>>> {
    let m = read(index, &index.shards[i])?;
    let mut templates = BTreeMap::new();
    for (id, p) in m.contact_templates {
        ensure!(
            (id as usize) < index.prototype_count
                && index.shared(id).is_none()
                && p.interactive
                && !regional_actor(&p)
                && p.contact_only()
                && p.entity.parent.is_none(),
            "invalid sector contact prototype"
        );
        templates.insert(
            id,
            ContactTemplate {
                shape: contact_shape(&p.entity)?,
                template: p,
            },
        );
    }
    let templates = Arc::new(templates);
    Ok(m.pages
        .into_iter()
        .map(|mut r| {
            r.local_templates = templates.clone();
            Arc::new(r)
        })
        .collect())
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Interest {
    Contact,
    Visible,
    ContactPrefetch,
    ViewPrefetch,
}
type Sources<'a> = (Interest, &'a [Vec3], f32);

fn request_rank(
    bounds: [f32; 4],
    offset: Vec3,
    sources: &[Sources<'_>],
) -> Option<(Interest, u32)> {
    sources
        .iter()
        .filter_map(|&(class, points, radius)| {
            let distance = points
                .iter()
                .map(|&p| bounds_distance2(bounds, p - offset))
                .fold(f32::INFINITY, f32::min);
            (distance <= radius * radius).then_some((class, distance.to_bits()))
        })
        .min()
}

pub(super) struct ViewCell {
    pub tile: [i64; 2],
    pub pages: std::ops::Range<usize>,
    pub has_coarse: bool,
    pub coarse: Option<coarse::CellSource>,
}
pub(super) struct Catalog {
    view_ranges: Vec<([i64; 2], [i64; 2])>,
    pub view_pages: Vec<usize>,
    pub view_cells: Vec<ViewCell>,
    pub descriptors: std::collections::HashMap<usize, Arc<Region>>,
    pub grid: SectorGrid,
    pub actors: SectorGrid,
    pub contacts: SectorGrid,
    pub broad: BTreeSet<usize>,
    bins: BTreeMap<[i64; 2], Vec<usize>>,
    wide: Vec<usize>,
    jobs: mpsc::Sender<usize>,
    replies: mpsc::Receiver<(usize, Result<Vec<Arc<Region>>>)>,
    pub pending: BTreeMap<usize, usize>,
    pub errors: BTreeMap<usize, (Instant, anyhow::Error)>,
    active: BTreeSet<usize>,
    pub missing: Vec<usize>,
}
impl Catalog {
    pub fn open(index: Arc<WorldIndex>) -> Result<Self> {
        let (jobs, input) = mpsc::channel();
        let (done, replies) = mpsc::channel();
        let files = index.clone();
        if !index.shards.is_empty() {
            std::thread::Builder::new()
                .name("lab-page-directories".into())
                .spawn(move || {
                    for i in input {
                        if done.send((i, load(&files, i))).is_err() {
                            break;
                        }
                    }
                })?;
        }
        let mut c = Self {
            view_ranges: vec![],
            view_pages: vec![],
            view_cells: vec![],
            descriptors: Default::default(),
            grid: Default::default(),
            contacts: Default::default(),
            actors: Default::default(),
            broad: Default::default(),
            bins: Default::default(),
            wide: vec![],
            jobs,
            replies,
            pending: Default::default(),
            errors: Default::default(),
            active: Default::default(),
            missing: vec![],
        };
        for (i, r) in index.regions.iter().enumerate() {
            c.install(i, Arc::new(r.clone()));
        }
        for (i, s) in index.shards.iter().enumerate() {
            let lo = index.sector_of(absolute(
                s.origin,
                tile(Vec3::new(s.bounds[0], 0., s.bounds[1])),
            ));
            let hi = index.sector_of(absolute(
                s.origin,
                tile(Vec3::new(s.bounds[2], 0., s.bounds[3])),
            ));
            if (hi[0] as i128 - lo[0] as i128 + 1) * (hi[1] as i128 - lo[1] as i128 + 1) > 64 {
                c.wide.push(i);
                continue;
            }
            for x in lo[0]..=hi[0] {
                for z in lo[1]..=hi[1] {
                    c.bins.entry([x, z]).or_default().push(i);
                }
            }
        }
        Ok(c)
    }
    fn index_page(&mut self, id: usize, r: &Region, add: bool) {
        if !r.contact_only {
            self.grid.set(r.tile, id, add);
        }
        if r.actors {
            self.actors.set(r.tile, id, add);
        }
        if r.contact {
            if let Some(cells) = spatial_cells(r.bounds) {
                for c in cells {
                    self.contacts.set(absolute(r.tile, c), id, add);
                }
            } else if add {
                self.broad.insert(id);
            } else {
                self.broad.remove(&id);
            }
        }
    }
    fn install(&mut self, id: usize, r: Arc<Region>) {
        self.view_ranges.clear();
        self.index_page(id, &r, true);
        self.descriptors.insert(id, r);
    }
    pub fn refresh_view_pages(
        &mut self,
        index: &WorldIndex,
        origin: [i64; 2],
        views: &[Vec3],
        predictions: &[Vec3],
        reach: f32,
    ) {
        let mut ranges = views
            .iter()
            .chain(predictions)
            .map(|&p| {
                (
                    absolute(origin, tile(p - Vec3::splat(reach))),
                    absolute(origin, tile(p + Vec3::splat(reach))),
                )
            })
            .collect::<Vec<_>>();
        ranges.sort_unstable();
        ranges.dedup();
        if !ranges.is_empty() && ranges == self.view_ranges {
            return;
        }
        let mut tiles = Vec::new();
        for &(lo, hi) in &ranges {
            self.grid.within_cells(lo, hi, |cell, _| tiles.push(cell));
        }
        tiles.sort_unstable();
        tiles.dedup();
        self.view_cells.clear();
        self.view_pages.clear();
        for tile in tiles {
            let pages = self.grid.pages(tile);
            let start = self.view_pages.len();
            self.view_pages.extend_from_slice(pages);
            self.view_cells.push(ViewCell {
                tile,
                pages: start..self.view_pages.len(),
                has_coarse: index.has_coarse(tile),
                coarse: index.coarse_source(tile),
            });
        }
        self.view_ranges = ranges;
    }
    pub fn advance(
        &mut self,
        index: &WorldIndex,
        origin: [i64; 2],
        interests: &[Sources<'_>],
        now: Instant,
        policy: &Regions,
        budget: &mut Budget,
    ) -> Result<()> {
        if index.shards.is_empty() {
            return Ok(());
        }
        let mut wanted = BTreeSet::new();
        for (n, &(_, points, rad)) in interests.iter().enumerate() {
            for &p in points {
                if interests[..n].iter().any(|&(_, previous, r)| {
                    r > rad
                        && previous
                            .iter()
                            .any(|&q| distance2(p, q) <= (r - rad) * (r - rad))
                }) {
                    continue;
                }
                let lo = index.sector_of(absolute(origin, tile(p - Vec3::splat(rad))));
                let hi = index.sector_of(absolute(origin, tile(p + Vec3::splat(rad))));
                let mut consider = |&i: &usize| {
                    let s = &index.shards[i];
                    if intersects(s.bounds, p - cell_offset(s.origin, origin), rad) {
                        wanted.insert(i);
                    }
                };
                for x in lo[0]..=hi[0] {
                    for (_, ids) in self.bins.range([x, lo[1]]..=[x, hi[1]]) {
                        ids.iter().for_each(&mut consider);
                    }
                }
                self.wide.iter().for_each(consider);
            }
        }
        for i in self.active.difference(&wanted).copied().collect::<Vec<_>>() {
            let s = &index.shards[i];
            for id in s.base..s.base + s.pages {
                if let Some(r) = self.descriptors.remove(&id) {
                    self.view_ranges.clear();
                    self.index_page(id, &r, false);
                }
            }
            self.active.remove(&i);
        }
        self.errors.retain(|i, _| wanted.contains(i));
        for (i, result) in self.replies.try_iter().collect::<Vec<_>>() {
            budget.release(self.pending.remove(&i).unwrap());
            if !wanted.contains(&i) {
                continue;
            }
            match result {
                Ok(pages) => {
                    for (n, r) in pages.into_iter().enumerate() {
                        self.install(index.shards[i].base + n, r);
                    }
                    self.active.insert(i);
                    self.errors.remove(&i);
                }
                Err(e) => {
                    self.errors
                        .insert(i, (now + Duration::from_millis(policy.retry_ms), e));
                }
            }
        }
        self.missing.clear();
        self.missing
            .extend(wanted.difference(&self.active).copied());
        // Only missing directories compete for IO. Many NPCs can share one shard;
        // rank it by the strongest source, then distance, independent of archive order.
        self.missing.sort_by_cached_key(|&i| {
            let shard = &index.shards[i];
            (
                request_rank(shard.bounds, cell_offset(shard.origin, origin), interests),
                i,
            )
        });
        for &i in &self.missing {
            if self.pending.len() >= policy.visual_pending_sectors
                || self.pending.contains_key(&i)
                || self.errors.get(&i).is_some_and(|(t, _)| *t > now)
            {
                continue;
            }
            let bytes = index.shards[i].bytes * 4;
            match budget.reserve(bytes) {
                Ok(true) => {
                    if let Err(error) = self.jobs.send(i) {
                        budget.release(bytes);
                        return Err(error.into());
                    }
                    self.pending.insert(i, bytes);
                }
                Ok(false) => {}
                Err(e) => {
                    self.errors
                        .insert(i, (now + Duration::from_millis(policy.retry_ms), e));
                }
            }
        }
        Ok(())
    }
    pub fn ready(&self, index: &WorldIndex, origin: [i64; 2], p: Vec3, r: f32) -> bool {
        self.missing.iter().all(|&i| {
            let s = &index.shards[i];
            !intersects(s.bounds, p - cell_offset(s.origin, origin), r)
        })
    }
}

#[cfg(test)]
mod priority_tests {
    use super::*;
    #[test]
    fn overlapping_sources_choose_contact_then_distance_in_world_coordinates() {
        let view = [Vec3::ZERO];
        let actor = [Vec3::X * 21.];
        let sources = [
            (Interest::ViewPrefetch, view.as_slice(), 80.),
            (Interest::Visible, &view, 12.),
            (Interest::Contact, &actor, 3.),
        ];
        let bounds = [0., 0., 1., 1.];
        let contact = request_rank(bounds, Vec3::X * 23., &sources).unwrap();
        let visible = request_rank(bounds, Vec3::X * 3., &sources).unwrap();
        let prefetched = request_rank(bounds, Vec3::X * -30., &sources).unwrap();
        assert!(contact < visible && visible < prefetched);
        assert!(request_rank(bounds, Vec3::X * 22., &sources).unwrap() < contact);
        assert!(request_rank(bounds, Vec3::X * 100., &sources).is_none());
    }
}
