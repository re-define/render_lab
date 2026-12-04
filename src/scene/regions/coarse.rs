//! Sector packages for coarse placement geometry. Only the populated cell codes live in the manifest.
use super::archive::CellProxy;
use super::*;

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Package {
    pub tile: [i64; 2],
    pub key: String,
    pub base: usize,
    pub count: usize,
    cells: Vec<u16>,
}
fn code(tile: [i64; 2], width: u16) -> u16 {
    let [x, z] = tile.map(|i| i.rem_euclid(i64::from(width)) as u16);
    (x << 8) | z
}
const ROW_BYTES: usize = 82;

/// Immutable manifest lookup; residency of a package is checked again each tick.
#[derive(Clone, Copy)]
pub(super) enum CellSource {
    Inline,
    Package(usize),
}
impl WorldIndex {
    pub fn package_coarse_geometry(&mut self) -> Result<()> {
        if self.coarse.is_empty() {
            return Ok(());
        }
        ensure!(
            self.packages.is_empty(),
            "coarse directory already packaged"
        );
        self.validate()?;
        let mut sectors = BTreeMap::<_, Vec<_>>::new();
        for row in &self.coarse {
            sectors
                .entry(self.sector_of(row.tile))
                .or_default()
                .push(row);
        }
        let mut packages = Vec::with_capacity(sectors.len());
        let mut base = 0;
        for (tile, rows) in sectors {
            let mut bytes = Vec::with_capacity(rows.len() * ROW_BYTES);
            let mut cells = Vec::new();
            for p in &rows {
                let c = code(p.tile, self.sector_cells());
                if cells.last() != Some(&c) {
                    cells.push(c);
                }
                bytes.extend(c.to_le_bytes());
                bytes.extend(p.mesh.to_le_bytes());
                bytes.extend(p.key.unwrap_or(u64::MAX).to_le_bytes());
                bytes.extend(bytemuck::bytes_of(&p.local.to_cols_array()));
            }
            let key = archive::digest(&bytes);
            archive::publish(&self.directory, &key, &bytes)?;
            packages.push(Package {
                tile,
                key,
                base,
                count: rows.len(),
                cells,
            });
            base += rows.len();
        }
        self.packages = packages;
        self.coarse = Vec::new();
        Ok(())
    }
    fn package(&self, tile: [i64; 2]) -> Option<usize> {
        self.packages
            .binary_search_by_key(&self.sector_of(tile), |p| p.tile)
            .ok()
    }
    pub(super) fn coarse_source(&self, tile: [i64; 2]) -> Option<CellSource> {
        if let Some(i) = self.package(tile) {
            self.packages[i]
                .cells
                .binary_search(&code(tile, self.sector_cells()))
                .ok()?;
            return Some(CellSource::Package(i));
        }
        self.coarse.binary_search_by_key(&tile, |p| p.tile).ok()?;
        Some(CellSource::Inline)
    }
    pub(super) fn has_coarse(&self, tile: [i64; 2]) -> bool {
        self.coarse.binary_search_by_key(&tile, |p| p.tile).is_ok()
            || self.package(tile).is_some_and(|i| {
                self.packages[i]
                    .cells
                    .binary_search(&code(tile, self.sector_cells()))
                    .is_ok()
            })
    }
    pub(super) fn check_packages(&self) -> Result<()> {
        let mut end = 0usize;
        for (i, p) in self.packages.iter().enumerate() {
            ensure!(
                p.key.len() == 64
                    && p.key.bytes().all(|c| c.is_ascii_hexdigit())
                    && p.count > 0
                    && !p.cells.is_empty()
                    && p.count >= p.cells.len()
                    && p.base == end
                    && p.count.checked_mul(ROW_BYTES).is_some()
                    && (i == 0 || self.packages[i - 1].tile < p.tile)
                    && p.cells.windows(2).all(|w| w[0] < w[1])
                    && p.cells
                        .iter()
                        .all(|c| c >> 8 < self.sector_cells() && (c & 255) < self.sector_cells()),
                "invalid coarse sector"
            );
            end = end
                .checked_add(p.count)
                .context("coarse ID range overflow")?;
            for axis in p.tile {
                axis.checked_mul(i64::from(self.sector_cells()))
                    .context("coarse coordinate overflow")?;
            }
        }
        ensure!(
            (end as u64) < (1u64 << 61),
            "coarse directory exceeds ID range"
        );
        Ok(())
    }
    fn read_package(&self, i: usize) -> Result<Vec<CellProxy>> {
        let p = &self.packages[i];
        let file = fs::File::open(self.directory.join(&p.key))?;
        ensure!(
            file.metadata()?.len() == (p.count * ROW_BYTES) as u64,
            "invalid coarse sector length"
        );
        let mut bytes = Vec::with_capacity(p.count * ROW_BYTES);
        file.take((p.count * ROW_BYTES) as u64)
            .read_to_end(&mut bytes)?;
        ensure!(archive::digest(&bytes) == p.key, "corrupt coarse sector");
        let width = i64::from(self.sector_cells());
        let mut rows = Vec::with_capacity(p.count);
        let mut cells = Vec::new();
        for row in bytes.chunks_exact(ROW_BYTES) {
            let c = u16::from_le_bytes(row[..2].try_into()?);
            let mesh = u64::from_le_bytes(row[2..10].try_into()?);
            let key = u64::from_le_bytes(row[10..18].try_into()?);
            let local = Mat4::from_cols_array(&bytemuck::pod_read_unaligned(row[18..].as_ref()));
            ensure!(
                local.is_finite() && (key == u64::MAX || key < (1u64 << 63) - FIRST),
                "invalid coarse row"
            );
            let tile = [
                p.tile[0] * width + i64::from(c >> 8),
                p.tile[1] * width + i64::from(c & 255),
            ];
            if cells.last() != Some(&c) {
                cells.push(c);
            }
            rows.push(CellProxy {
                tile,
                mesh,
                local,
                key: (key != u64::MAX).then_some(key),
            });
        }
        ensure!(cells == p.cells, "coarse cells differ from manifest");
        Ok(rows)
    }
}
fn cell_rows(rows: &[CellProxy], tile: [i64; 2]) -> (usize, &[CellProxy]) {
    let i = rows.partition_point(|p| p.tile < tile);
    let rest = &rows[i..];
    (i, &rest[..rest.partition_point(|p| p.tile == tile)])
}
pub(super) struct CoarseStream {
    index: Arc<WorldIndex>,
    worker: Option<mpsc::SyncSender<usize>>,
    done: mpsc::Receiver<(usize, Result<Vec<CellProxy>>)>,
    pub pending: BTreeMap<usize, usize>,
    pub failures: BTreeMap<usize, (Instant, anyhow::Error)>,
    ready: BTreeMap<usize, Vec<CellProxy>>,
}
impl CoarseStream {
    pub fn open(index: Arc<WorldIndex>, limit: usize) -> Result<Self> {
        let (send, recv) = mpsc::sync_channel(limit);
        let (out, done) = mpsc::channel();
        let worker = if index.packages.is_empty() {
            None
        } else {
            let index = index.clone();
            std::thread::Builder::new()
                .name("lab-coarse-sectors".into())
                .spawn(move || {
                    for i in recv {
                        if out.send((i, index.read_package(i))).is_err() {
                            break;
                        }
                    }
                })?;
            Some(send)
        };
        Ok(Self {
            index,
            worker,
            done,
            pending: Default::default(),
            failures: Default::default(),
            ready: Default::default(),
        })
    }
    pub fn resident_rows(&self) -> usize {
        self.ready.values().map(Vec::len).sum()
    }
    pub fn failed(&self, tile: [i64; 2]) -> bool {
        !self.failures.is_empty()
            && self
                .index
                .package(tile)
                .is_some_and(|i| self.failures.contains_key(&i))
    }
    pub fn available(&self, source: Option<CellSource>) -> bool {
        match source {
            Some(CellSource::Inline) => true,
            Some(CellSource::Package(i)) => self.ready.contains_key(&i),
            None => false,
        }
    }
    pub fn rows(&self, tile: [i64; 2]) -> (usize, &[CellProxy]) {
        let index = &self.index;
        if let Some(i) = index.package(tile) {
            if let Some(rows) = self.ready.get(&i) {
                let (n, s) = cell_rows(rows, tile);
                return (index.packages[i].base + n, s);
            }
            return (0, &[]);
        }
        cell_rows(&index.coarse, tile)
    }
    pub fn advance(
        &mut self,
        origin: [i64; 2],
        views: &[Vec3],
        predictions: &[Vec3],
        now: Instant,
        policy: &settings::Regions,
        budget: &mut staging::Budget,
    ) -> Result<()> {
        let index = &self.index;
        let Some(worker) = &self.worker else {
            return Ok(());
        };
        // Enumerate nearby packages directly. A camera can cover thousands of fine pages in a handful of sectors.
        let mut wanted = BTreeMap::<usize, bool>::new();
        let width = i64::from(index.sector_cells());
        let span = width as f32 * CELL;
        let reach = index.visual_radius + index.prefetch_margin;
        let predicted = predictions
            .iter()
            .filter(|_| index.prefetch_margin > 0.)
            .map(|eye| (eye, false));
        for (&eye, primary) in views.iter().map(|eye| (eye, true)).chain(predicted) {
            let lo = index.sector_of(absolute(origin, tile(eye - Vec3::splat(reach))));
            let hi = index.sector_of(absolute(origin, tile(eye + Vec3::splat(reach))));
            for x in lo[0]..=hi[0] {
                let start = index.packages.partition_point(|p| p.tile < [x, lo[1]]);
                for (offset, p) in index.packages[start..]
                    .iter()
                    .take_while(|p| p.tile <= [x, hi[1]])
                    .enumerate()
                {
                    let local = eye - cell_offset(p.tile.map(|a| a * width), origin);
                    let bounds = [0., 0., span, span];
                    if intersects(bounds, local, reach) {
                        *wanted.entry(start + offset).or_default() |=
                            primary && intersects(bounds, local, index.visual_radius);
                    }
                }
            }
        }
        self.ready.retain(|i, _| wanted.contains_key(i));
        self.failures.retain(|i, _| wanted.contains_key(i));
        while let Ok((i, r)) = self.done.try_recv() {
            budget.release(self.pending.remove(&i).unwrap());
            if wanted.contains_key(&i) {
                match r {
                    Ok(rows) => {
                        self.ready.insert(i, rows);
                        self.failures.remove(&i);
                    }
                    Err(err) => {
                        self.failures
                            .insert(i, (now + Duration::from_millis(policy.retry_ms), err));
                    }
                }
            }
        }
        for priority in [true, false] {
            for (&i, &visible) in &wanted {
                if self.pending.len() >= policy.visual_pending_sectors {
                    return Ok(());
                }
                if visible != priority
                    || self.pending.contains_key(&i)
                    || self.ready.contains_key(&i)
                    || self.failures.get(&i).is_some_and(|(at, _)| *at > now)
                {
                    continue;
                }
                let bytes = index.packages[i]
                    .count
                    .checked_mul(ROW_BYTES * 2 + size_of::<CellProxy>())
                    .context("coarse staging size overflow")?;
                match budget.reserve(bytes) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        self.failures
                            .insert(i, (now + Duration::from_millis(policy.retry_ms), e));
                        continue;
                    }
                }
                worker
                    .try_send(i)
                    .context("sending coarse sector request")?;
                self.pending.insert(i, bytes);
            }
        }
        Ok(())
    }
}
