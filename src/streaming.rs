//! Shader feedback selects detail. A file worker and immutable frame leases decouple I/O from drawing.
#[cfg(lab_directstorage)]
pub(crate) mod directstorage;
mod disk;
mod feedback;
mod policy;
pub(crate) mod settings;
pub(crate) use feedback::FeedbackSink;
#[cfg(test)]
use feedback::PRIORITY_MASK;
use feedback::Reports;
pub use policy::StreamStats;
use policy::{Admission, Metrics, RefinementDependencies};
mod package;
pub mod texture;

use anyhow::{Context, Result, ensure};
pub(crate) use disk::Upload;
pub use package::{Level, Package, Part, RootId};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::Instant,
};

pub const PAGE_BYTES: usize = 64 * 1024;
pub(crate) use feedback::MAX_UNITS;
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub requests: usize,
    pub upload_pages: usize,
    pub in_flight: usize,
    pub pool_pages: usize,
}
impl Default for Budget {
    fn default() -> Self {
        settings::EMBEDDED.pages
    }
}
impl Budget {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            self.requests > 0 && self.upload_pages > 0 && self.pool_pages > 0,
            "invalid stream budget"
        );
        self.validate_refinement()
    }
    pub(crate) fn validate_refinement(self) -> Result<()> {
        ensure!(
            self.in_flight > 0 && self.pool_pages <= 16384,
            "invalid stream budget"
        );
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StreamBudgetConfig {
    pub requests: usize,
    pub upload_pages: usize,
    pub in_flight: usize,
    pub pool_pages: usize,
    #[serde(default = "default_cache_frames")]
    pub cache_frames: u64,
}

fn default_cache_frames() -> u64 {
    12
}

impl Default for StreamBudgetConfig {
    fn default() -> Self {
        settings::EMBEDDED.cluster_pages
    }
}

impl StreamBudgetConfig {
    pub(crate) fn validate(self) -> Result<()> {
        // Zero physical pages keeps the pinned root cut. Either transfer budget may
        // also be paused independently without invalidating already resident units.
        Budget::from(self).validate_refinement()
    }
}

impl From<StreamBudgetConfig> for Budget {
    fn from(cfg: StreamBudgetConfig) -> Self {
        Self {
            requests: cfg.requests,
            upload_pages: cfg.upload_pages,
            in_flight: cfg.in_flight,
            pool_pages: cfg.pool_pages,
        }
    }
}

type Key = (usize, usize, usize); // part, detail level, page within level
pub(crate) enum UploadFailure {
    #[cfg(lab_directstorage)]
    Import(String),
    Capacity(String),
}
pub(crate) struct Lease {
    failure: std::sync::OnceLock<UploadFailure>,
    pool: u64,
    retirement: std::sync::OnceLock<Arc<mpsc::Sender<(u64, usize)>>>,
    slot: usize,
    complete: AtomicBool,
    cold: AtomicBool,
    evict: AtomicBool,
    detached: AtomicBool,
    ready: std::sync::OnceLock<(u64, usize, u64)>,
}
impl Lease {
    pub(crate) fn key(&self) -> (u64, usize) {
        (self.pool, self.slot)
    }
    pub(crate) fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }
    pub(crate) fn failed(&self) -> bool {
        self.failure.get().is_some()
    }
    pub(crate) fn fail(&self, error: UploadFailure) {
        let _ = self.failure.set(error);
    }
    pub(crate) fn is_detached(&self) -> bool {
        self.detached.load(Ordering::Acquire)
    }
    pub(crate) fn eviction_candidate(&self) -> bool {
        self.cold.load(Ordering::Acquire) && !self.evict.load(Ordering::Acquire)
    }
    pub(crate) fn request_eviction(&self) {
        self.evict.store(true, Ordering::Release);
    }

    pub(crate) fn bind_device(&self, retirement: &Arc<mpsc::Sender<(u64, usize)>>) -> Result<()> {
        let owner = self.retirement.get_or_init(|| retirement.clone());
        ensure!(
            Arc::ptr_eq(owner, retirement),
            "stream page belongs to another Vulkan device"
        );
        Ok(())
    }
    pub(crate) fn wait_point(&self, generation: u64) -> Option<(usize, u64)> {
        self.ready
            .get()
            .filter(|(owner, _, _)| *owner == generation)
            .map(|&(_, q, point)| (q, point))
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(events) = self.retirement.get() {
            let _ = events.send((self.pool, self.slot));
        }
    }
}
struct Page {
    lease: Arc<Lease>,
    stage: Option<Staged>,
}
impl Drop for Page {
    fn drop(&mut self) {
        self.lease.detached.store(true, Ordering::Release);
    }
}
/// One owner reference per admitted page, including evicted uploads still held by a GPU frame.
struct Permit {
    _owner: Arc<()>,
    slabs: Arc<disk::PageSlabPool>,
}
struct Staged {
    upload: Upload,
    permit: Arc<Permit>,
}
type ReadJob = (Key, Level, Option<[u8; 8]>, Arc<Permit>);
pub(crate) struct CopyTicket {
    pub lease: Arc<Lease>,
    _permit: Arc<Permit>,
}
impl CopyTicket {
    pub(crate) fn submitted(&self, generation: u64, queue: usize, point: u64) {
        let _ = self.lease.ready.set((generation, queue, point));
    }

    /// The device has observed completion of this copy or the whole submitted frame.
    pub(crate) fn finish(&self) {
        if self.lease.ready.get().is_some() && self.lease.failure.get().is_none() {
            self.lease.complete.store(true, Ordering::Release);
        }
    }
}
struct Pending {
    page: Page,
    ticket: Option<Weak<CopyTicket>>,
    last_used: u64,
}
#[derive(Clone, Copy)]
pub struct Binding {
    pub level: usize,
    pub first_page: u32,
    pub word_offset: u32,
    pub payload_words: usize,
}
pub(crate) enum PageBinding {
    Root {
        id: RootId,
        owner: Arc<()>,
        data: Arc<[u8]>,
    },
    Page(Arc<Lease>),
}

/// Immutable selection. Dropping a selection or unsubmitted frame releases its copy permits.
pub(crate) struct Selection {
    pub issued_reads: usize,
    #[cfg(test)]
    pub generation: u64,
    pub parts: Vec<Option<Binding>>,
    pub bindings: Vec<PageBinding>,
    pub copies: Vec<(Upload, Arc<CopyTicket>)>,
    pub stats: StreamStats,
}

/// Consumers use a streaming unit as the smallest representation they can publish
/// atomically (e.g. one texture tile or all payload pages for one cluster group).
pub struct Streamer {
    parts: Vec<Option<Part>>,
    // Disk results keep their original identifiers while GPU feedback uses a compact per-view table.
    sources: Vec<(Arc<disk::Source>, usize)>,
    io_rows: BTreeMap<usize, usize>,
    next_io: usize,
    pool: u64,
    budget: Budget,
    slots: Vec<Weak<Lease>>,
    pages: BTreeMap<Key, Pending>,
    pending: std::collections::BTreeSet<Key>,
    cache_frames: u64,
    frame_budget_ms: f64,
    retry_frames: u64,
    metrics: Metrics,
    waiting: BTreeMap<usize, (usize, u64, Instant)>,
    last_visible: Vec<usize>,
    minimum: BTreeMap<usize, u32>,
    permits: Arc<()>,
    slabs: Arc<disk::PageSlabPool>,
    jobs: mpsc::SyncSender<disk::DiskBatch>,
    reply: mpsc::Sender<(Key, Result<Staged, String>)>,
    results: mpsc::Receiver<(Key, Result<Staged, String>)>,
    host_only: bool,
    retry_after: BTreeMap<Key, u64>,
    frame: u64,
    cancelled: Arc<AtomicBool>,
    feedback: Arc<Mutex<Reports>>,
    admission: Option<(BTreeMap<usize, u32>, Admission)>,
    dependencies: Option<RefinementDependencies>,
    next_balance_frame: u64,
    pub last_error: Option<String>,
}
impl Streamer {
    #[cfg(test)]
    pub fn new(package: Package, budget: Budget) -> Result<Self> {
        Self::from_packages(vec![package], budget)
    }
    /// A scene admits all registered packages against one pool and per-frame budget.
    #[cfg(test)]
    pub fn from_packages(packages: Vec<Package>, budget: Budget) -> Result<Self> {
        Self::with_policy(packages, budget, settings::Settings::load()?)
    }
    pub(crate) fn with_policy(
        packages: Vec<Package>,
        budget: Budget,
        policy: settings::Settings,
    ) -> Result<Self> {
        budget.validate()?;
        Self::open(packages, budget, policy, None)
    }
    pub(crate) fn for_refinements(
        packages: Vec<Package>,
        cfg: StreamBudgetConfig,
        policy: settings::Settings,
        parents: Vec<Vec<usize>>,
    ) -> Result<Self> {
        cfg.validate()?;
        ensure!(
            parents.len() == packages.iter().map(|p| p.parts.len()).sum::<usize>(),
            "refinement dependency count mismatch"
        );
        Self::open(
            packages,
            cfg.into(),
            settings::Settings {
                cache_frames: cfg.cache_frames,
                ..policy
            },
            Some(RefinementDependencies::new(parents)?),
        )
    }
    fn open(
        packages: Vec<Package>,
        budget: Budget,
        policy: settings::Settings,
        dependencies: Option<RefinementDependencies>,
    ) -> Result<Self> {
        let mut sources = Vec::new();
        let mut parts = Vec::new();
        let mut roots = std::collections::HashMap::<Arc<[u8]>, (RootId, Arc<()>, Arc<[u8]>)>::new();
        for mut package in packages {
            for part in &mut package.parts {
                if let Some((id, owner, shared)) = roots.get(&part.root) {
                    part.root_id = *id;
                    part.root_owner = owner.clone();
                    part.root = shared.clone();
                } else {
                    roots.insert(
                        part.root.clone(),
                        (part.root_id, part.root_owner.clone(), part.root.clone()),
                    );
                }
            }
            let file = Arc::new(disk::Source::new(parts.len(), package.path));
            sources.extend((0..package.parts.len()).map(|i| (file.clone(), file.first + i)));
            parts.extend(package.parts.into_iter().map(Some));
        }
        ensure!(
            (1..=feedback::MAX_UNITS).contains(&parts.len()),
            "invalid stream part count"
        );
        let io = disk::DiskIoService::shared();
        let (reply, results) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Ok(Self {
            io_rows: (0..parts.len()).map(|i| (i, i)).collect(),
            next_io: parts.len(),
            sources,
            permits: Arc::new(()),
            slabs: io.slabs(),
            host_only: false,
            retry_after: Default::default(),
            frame: 0,
            cancelled,
            last_visible: vec![0; parts.len()],
            parts,
            admission: None,
            dependencies,
            next_balance_frame: 0,
            pool: NEXT.fetch_add(1, Ordering::Relaxed),
            slots: (0..budget.pool_pages).map(|_| Weak::new()).collect(),
            budget,
            pages: Default::default(),
            pending: Default::default(),
            cache_frames: policy.cache_frames,
            frame_budget_ms: 1000. / policy.target_fps,
            retry_frames: policy.retry_frames,
            metrics: Default::default(),
            waiting: Default::default(),
            minimum: Default::default(),
            jobs: io.sender(),
            reply,
            results,
            feedback: Default::default(),
            last_error: None,
        })
    }
    pub(crate) fn frame_index(&self) -> u64 {
        self.frame
    }

    /// Change the shader-visible unit directory in place. Old frame graphs own their feedback
    /// epoch and leases. Reads completing after the change resolve by immutable package ID.
    pub(crate) fn replace_refinements(
        &mut self,
        packages: &[(&Package, Option<usize>)],
        parents: Vec<Vec<usize>>,
    ) -> Result<()> {
        self.replace_packages(packages, Some(parents))
    }

    pub(crate) fn replace_packages(
        &mut self,
        packages: &[(&Package, Option<usize>)],
        parents: Option<Vec<Vec<usize>>>,
    ) -> Result<()> {
        let count = packages.iter().map(|(p, _)| p.parts.len()).sum::<usize>();
        ensure!(count <= feedback::MAX_UNITS, "invalid stream directory");
        let deps = match parents {
            Some(parents) => {
                ensure!(parents.len() == count, "invalid refinement directory");
                Some(RefinementDependencies::new(parents)?)
            }
            None => None,
        };
        let mut parts = Vec::with_capacity(count);
        let mut sources = Vec::with_capacity(count);
        let mut rows = BTreeMap::new();
        let mut next_io = self.next_io;
        let mut roots = std::collections::HashMap::<Arc<[u8]>, (RootId, Arc<()>, Arc<[u8]>)>::new();
        for &(package, base) in packages {
            if let Some(base) = base {
                for old in base..base + package.parts.len() {
                    let part = self.parts[old].as_ref().unwrap();
                    roots.entry(part.root.clone()).or_insert_with(|| {
                        (part.root_id, part.root_owner.clone(), part.root.clone())
                    });
                    rows.insert(old, parts.len());
                    parts.push(Some(part.clone()));
                    sources.push(self.sources[old].clone());
                }
            } else {
                let file = Arc::new(disk::Source::new(next_io, package.path.clone()));
                next_io = next_io
                    .checked_add(package.parts.len())
                    .context("stream source identifier overflow")?;
                for (i, mut part) in package.parts.iter().cloned().enumerate() {
                    if let Some((id, owner, root)) = roots.get(&part.root) {
                        part.root_id = *id;
                        part.root_owner = owner.clone();
                        part.root = root.clone();
                    } else {
                        roots.insert(
                            part.root.clone(),
                            (part.root_id, part.root_owner.clone(), part.root.clone()),
                        );
                    }
                    parts.push(Some(part));
                    sources.push((file.clone(), file.first + i));
                }
            }
        }
        let remap = |(i, l, p): Key| Some((*rows.get(&i)?, l, p));
        self.pages = std::mem::take(&mut self.pages)
            .into_iter()
            .filter_map(|(k, v)| Some((remap(k)?, v)))
            .collect();
        self.pending = self.pending.iter().copied().filter_map(remap).collect();
        self.retry_after = self
            .retry_after
            .iter()
            .filter_map(|(k, v)| Some((remap(*k)?, *v)))
            .collect();
        self.waiting = self
            .waiting
            .iter()
            .filter_map(|(i, v)| Some((*rows.get(i)?, *v)))
            .collect();
        self.minimum = self
            .minimum
            .iter()
            .filter_map(|(i, v)| Some((*rows.get(i)?, *v)))
            .collect();
        let mut visible = vec![0; count];
        for (&old, &new) in &rows {
            visible[new] = self.last_visible[old];
        }
        self.last_visible = visible;
        self.metrics.remap(&rows);
        let reports = self.feedback.lock().unwrap().remap(&rows);
        self.feedback = Arc::new(Mutex::new(reports));
        self.io_rows = sources
            .iter()
            .enumerate()
            .map(|(row, (_, io))| (*io, row))
            .collect();
        self.sources = sources;
        self.next_io = next_io;
        self.parts = parts;
        self.dependencies = deps;
        self.admission = None;
        Ok(())
    }
    pub(crate) fn staged_copy_count(&self) -> usize {
        self.pages
            .values()
            .filter(|p| {
                p.page.stage.is_some() && p.ticket.as_ref().and_then(Weak::upgrade).is_none()
            })
            .count()
    }
    pub(crate) fn select(
        &mut self,
        adapter: Option<[u8; 8]>,
        dispatch: bool,
        reads_left: usize,
        copies_left: usize,
    ) -> Selection {
        let prior_reads = self.metrics.stats.reads;
        let requests = self.budget.requests.min(reads_left);
        let upload_pages = self.budget.upload_pages.min(copies_left);
        if dispatch {
            self.frame = self.frame.saturating_add(1);
        }
        self.pages
            .retain(|key, p| match p.page.lease.failure.get() {
                #[cfg(lab_directstorage)]
                Some(UploadFailure::Import(e)) => {
                    self.host_only = true;
                    self.last_error = Some(e.clone());
                    false
                }
                Some(UploadFailure::Capacity(e)) => {
                    self.last_error = Some(e.clone());
                    self.retry_after
                        .insert(*key, self.frame.saturating_add(self.retry_frames));
                    false
                }
                None => true,
            });
        let adapter = if self.host_only { None } else { adapter };
        let mut demand = self.minimum.clone();
        let reports = self.feedback.lock().unwrap();
        reports.merge(&mut demand);
        let slow = reports.gpu_ms.is_some_and(|ms| ms > self.frame_budget_ms);
        drop(reports);
        for (&unit, &word) in &demand {
            let desired = (word >> 24) as usize;
            if self.parts.get(unit).is_some_and(Option::is_some)
                && self.last_visible[unit] < desired
                && self.waiting.get(&unit).is_none_or(|w| w.0 != desired)
            {
                self.waiting
                    .insert(unit, (desired, self.frame, Instant::now()));
            }
        }
        self.waiting.retain(|id, _| demand.contains_key(id));
        if let Some(deps) = &self.dependencies {
            self.retry_after.retain(|_, resume| self.frame < *resume);
            if !self.retry_after.is_empty() {
                // A missing page suspends the complete geometry unit and its finer cut
                // during backoff. Other drawable branches can use its reserved slots.
                deps.suspend_failed(&mut demand, self.retry_after.keys().map(|key| key.0));
            }
        }
        // Under sustained equal-priority pressure, give waiting units another turn
        // after the current selection was actually published and held for a cache interval.
        let reconsider = self.dependencies.is_some()
            && dispatch
            && requests != 0
            && upload_pages != 0
            && self.frame >= self.next_balance_frame
            && self.admission.as_ref().is_some_and(|(_, selection)| {
                self.waiting.iter().any(|(&i, w)| selection.levels[i] < w.0)
                    && selection
                        .levels
                        .iter()
                        .zip(&self.last_visible)
                        .all(|(want, got)| want <= got)
            });
        if reconsider
            || self
                .admission
                .as_ref()
                .is_none_or(|(last, _)| last != &demand)
        {
            let selection = Admission::new(
                &self.parts,
                &demand,
                self.budget.pool_pages,
                &self.waiting,
                self.frame,
                self.dependencies.as_ref(),
            );
            self.next_balance_frame = self.frame.saturating_add(self.cache_frames.max(1));
            self.admission = Some((demand, selection));
        }
        let admission = &self.admission.as_ref().unwrap().1;
        let wanted = &admission.wanted;
        if self.dependencies.is_none() {
            self.retry_after.retain(|k, _| wanted.contains(k));
        }
        // Drop unwanted pending uploads immediately. Keep completed cold pages briefly while
        // spare capacity exists. Immutable old frame tables independently retain their leases.
        self.pages.retain(|key, p| {
            let cold = !wanted.contains(key);
            p.page.lease.cold.store(cold, Ordering::Release);
            if p.page.lease.evict.swap(false, Ordering::AcqRel) && cold {
                return false;
            }
            if !cold {
                p.last_used = self.frame;
                return true;
            }
            p.page.lease.is_complete()
                && self.frame.saturating_sub(p.last_used) <= self.cache_frames
        });
        let mut cold: Vec<_> = self
            .pages
            .iter()
            .filter(|(k, _)| !wanted.contains(k))
            .map(|(k, p)| (p.page.lease.slot < self.budget.pool_pages, p.last_used, *k))
            .collect();
        let high_slot_cold = cold.iter().filter(|(in_range, ..)| !in_range).count();
        let discard = cold
            .len()
            .saturating_sub(self.budget.pool_pages.saturating_sub(wanted.len()))
            .max(high_slot_cold);
        if discard > 0 {
            cold.sort_unstable();
            for (_, _, key) in cold.into_iter().take(discard) {
                self.pages.remove(&key);
            }
        }
        let allowed = &admission.levels;
        let upload_limit = if slow {
            upload_pages.min(1)
        } else {
            upload_pages
        };
        // Completed copies release CPU staging immediately; failed/dropped plans may retry.
        for p in self.pages.values_mut() {
            if p.page.lease.is_complete() {
                p.page.stage = None;
            }
        }
        while self.slots.len() > self.budget.pool_pages
            && self.slots.last().is_some_and(|w| w.strong_count() == 0)
        {
            self.slots.pop();
        }
        let mut copies = Vec::new();
        if dispatch {
            let limit = self.budget.pool_pages.min(self.slots.len());
            let mut live_slots = 0usize;
            let mut free_in_range = Vec::new();
            let mut free_above = Vec::new();
            for (idx, weak) in self.slots.iter().enumerate() {
                if weak.strong_count() > 0 {
                    live_slots += 1;
                } else if idx < limit {
                    free_in_range.push(idx);
                } else {
                    free_above.push(idx);
                }
            }
            // Pop lowest free indices first to match the original linear-scan allocation order.
            free_in_range.reverse();
            free_above.reverse();
            while live_slots < self.budget.pool_pages {
                let Some(slot) = free_in_range.pop().or_else(|| free_above.pop()) else {
                    break;
                };
                let Ok(((io, level, page), result)) = self.results.try_recv() else {
                    break;
                };
                let Some(&row) = self.io_rows.get(&io) else {
                    if slot < limit {
                        free_in_range.push(slot);
                    } else {
                        free_above.push(slot);
                    }
                    continue;
                };
                let key = (row, level, page);
                self.pending.remove(&key);
                if !wanted.contains(&key) {
                    if slot < limit {
                        free_in_range.push(slot);
                    } else {
                        free_above.push(slot);
                    }
                    continue;
                }
                let stage = match result {
                    Ok(v) => v,
                    Err(e) => {
                        self.retry_after
                            .insert(key, self.frame.saturating_add(self.retry_frames));
                        self.last_error = Some(e);
                        if slot < limit {
                            free_in_range.push(slot);
                        } else {
                            free_above.push(slot);
                        }
                        continue;
                    }
                };
                let lease = Arc::new(Lease {
                    pool: self.pool,
                    retirement: Default::default(),
                    slot,
                    failure: Default::default(),
                    complete: AtomicBool::new(false),
                    cold: Default::default(),
                    evict: Default::default(),
                    detached: Default::default(),
                    ready: Default::default(),
                });
                self.slots[slot] = Arc::downgrade(&lease);
                live_slots += 1;
                self.pages.insert(
                    key,
                    Pending {
                        page: Page {
                            lease,
                            stage: Some(stage),
                        },
                        ticket: None,
                        last_used: self.frame,
                    },
                );
            }
        }
        let mut jobs = Vec::new();
        for &k in &admission.requests {
            if !dispatch
                || jobs.len() >= requests
                || Arc::strong_count(&self.permits) > self.budget.in_flight
                || self.pending.len() + jobs.len() >= self.budget.in_flight
            {
                break;
            }
            if self
                .retry_after
                .get(&k)
                .is_some_and(|frame| *frame > self.frame)
                || self.pending.contains(&k)
                || self.pages.contains_key(&k)
            {
                continue;
            }
            let (i, l, n) = k;
            let level = self.parts[i].as_ref().unwrap().levels[l - 1];
            let start = n * PAGE_BYTES;
            let bytes = (level.bytes - start).min(PAGE_BYTES);
            let range = Level {
                offset: level.offset + start as u64,
                bytes,
                crc32: (start == 0 && bytes == level.bytes)
                    .then_some(level.crc32)
                    .flatten(),
            };
            jobs.push((
                k,
                range,
                adapter,
                Arc::new(Permit {
                    _owner: self.permits.clone(),
                    slabs: self.slabs.clone(),
                }),
            ));
        }
        if !jobs.is_empty() {
            let submitted: Vec<_> = jobs.iter().map(|(k, l, _, _)| (*k, l.bytes)).collect();
            let batch = jobs
                .into_iter()
                .map(|(key, range, adapter, permit)| {
                    let (file, io) = &self.sources[key.0];
                    (file.clone(), ((*io, key.1, key.2), range, adapter, permit))
                })
                .collect();
            match self.jobs.try_send(disk::DiskBatch {
                jobs: batch,
                reply: self.reply.clone(),
                cancel: self.cancelled.clone(),
            }) {
                Ok(()) => {
                    for (k, n) in submitted {
                        self.pending.insert(k);
                        self.metrics.read(k, n);
                    }
                }
                Err(mpsc::TrySendError::Full(_)) => {
                    self.metrics.stats.backpressure_drops += 1;
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    self.last_error = Some("page I/O worker disconnected".into());
                }
            }
        }
        for key in &admission.requests {
            if !dispatch || copies.len() >= upload_limit {
                break;
            }
            let Some(pending) = self.pages.get_mut(key) else {
                continue;
            };
            let page = &pending.page;
            let Some(stage) = page.stage.as_ref() else {
                continue;
            };
            if pending.ticket.as_ref().and_then(Weak::upgrade).is_some() {
                continue;
            }
            let t = Arc::new(CopyTicket {
                lease: page.lease.clone(),
                _permit: stage.permit.clone(),
            });
            pending.ticket = Some(Arc::downgrade(&t));
            copies.push((stage.upload.clone(), t));
        }
        let mut parts = vec![];
        let mut bindings = vec![];
        for (i, p) in self.parts.iter().enumerate() {
            let Some(p) = p else {
                parts.push(None);
                continue;
            };
            let mut selected = allowed[i];
            while p.root_offset(selected).is_none() {
                let n = p.levels[selected - 1].bytes.div_ceil(PAGE_BYTES);
                if (0..n).all(|j| {
                    self.pages
                        .get(&(i, selected, j))
                        .is_some_and(|p| p.page.lease.is_complete())
                }) {
                    break;
                }
                selected -= 1;
            }
            parts.push(Some(Binding {
                level: selected,
                payload_words: if selected == 0 {
                    p.root.len() / 4
                } else {
                    p.levels[selected - 1].bytes / 4
                },
                first_page: bindings.len() as u32,
                word_offset: p.root_offset(selected).unwrap_or(0) as u32,
            }));
            if dispatch {
                if selected > self.last_visible[i] {
                    self.next_balance_frame = self.frame.saturating_add(self.cache_frames.max(1));
                }
                self.last_visible[i] = selected;
                if self.waiting.get(&i).is_some_and(|v| v.0 <= selected)
                    && let Some((_, _, start)) = self.waiting.remove(&i)
                {
                    self.metrics.available(start);
                }
            }
            if p.root_offset(selected).is_some() {
                bindings.push(PageBinding::Root {
                    id: p.root_id,
                    owner: p.root_owner.clone(),
                    data: p.root.clone(),
                });
            } else {
                for j in 0..p.levels[selected - 1].bytes.div_ceil(PAGE_BYTES) {
                    bindings.push(PageBinding::Page(
                        self.pages[&(i, selected, j)].page.lease.clone(),
                    ))
                }
            }
        }
        self.metrics.stats.deferred_units = self.waiting.len();
        self.metrics.finish();
        Selection {
            issued_reads: (self.metrics.stats.reads - prior_reads) as usize,
            #[cfg(test)]
            generation: self.pool,
            bindings,
            parts,
            copies,
            stats: self.metrics.stats,
        }
    }
    /// Detach an asset now. Existing frame graphs keep their immutable binding and GPU leases.
    #[cfg(test)]
    pub(crate) fn unload_part(&mut self, part: usize) -> Result<()> {
        let entry = self
            .parts
            .get_mut(part)
            .ok_or_else(|| anyhow::anyhow!("unknown stream part"))?;
        entry.take();
        self.minimum.remove(&part);
        self.waiting.remove(&part);
        self.pages.retain(|key, _| key.0 != part);
        self.admission = None;
        Ok(())
    }
    pub(crate) fn feedback_buffer(&self) -> Vec<u8> {
        feedback::buffer(self.parts.len())
    }

    pub(crate) fn feedback_sink(&self, view_id: u32) -> FeedbackSink {
        FeedbackSink {
            reports: self.feedback.clone(),
            frame: self.frame,
            view_id,
            units: self.parts.len(),
        }
    }

    pub fn set_cache_frames(&mut self, frames: u64) {
        self.cache_frames = frames;
    }
    pub(crate) fn set_frame_limits(&mut self, requests: usize, upload_pages: usize) {
        self.budget.requests = requests;
        self.budget.upload_pages = upload_pages;
    }
    pub(crate) fn set_pool_limits(&mut self, pool_pages: usize, in_flight: usize) {
        self.budget.in_flight = in_flight;
        if self.budget.pool_pages != pool_pages {
            self.budget.pool_pages = pool_pages;
            self.admission = None;
            if pool_pages > self.slots.len() {
                self.slots.resize_with(pool_pages, Weak::new);
            } else {
                while self.slots.len() > pool_pages
                    && self.slots.last().is_some_and(|w| w.strong_count() == 0)
                {
                    self.slots.pop();
                }
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn pool_id(&self) -> u64 {
        self.pool
    }
    #[cfg(test)]
    pub(crate) fn resident_page_count(&self) -> usize {
        self.pages
            .values()
            .filter(|p| p.page.lease.is_complete())
            .count()
    }
    /// A world/physics consumer can pin the minimum detail of a unit. Zero removes its vote.
    #[cfg(test)]
    pub(crate) fn set_minimum(&mut self, unit: usize, level: usize) -> Result<()> {
        let part = self
            .parts
            .get(unit)
            .and_then(Option::as_ref)
            .ok_or_else(|| anyhow::anyhow!("unknown streaming unit"))?;
        ensure!(level <= part.levels.len(), "invalid minimum stream level");
        if level == 0 {
            self.minimum.remove(&unit);
        } else {
            self.minimum
                .insert(unit, ((level as u32) << 24) | PRIORITY_MASK);
        }
        Ok(())
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rdg::Op, render::FrameGraph};
    fn select(stream: &mut Streamer) -> Selection {
        stream.select(None, true, usize::MAX, usize::MAX)
    }

    fn make(path: &std::path::Path, byte: u8) -> Result<Package> {
        Package::cook(path, vec![vec![vec![byte; 4], vec![byte; PAGE_BYTES]]])
    }

    #[test]
    fn abandoned_selection_retries_without_publishing_and_cannot_bind_two_devices() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut stream =
            Streamer::new(make(&dir.path().join("retry.pages"), 7)?, Budget::default())?;
        stream.set_minimum(0, 1)?;
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let select = |stream: &mut Streamer| stream.select(None, true, 1, 1);
        let first = loop {
            let v = select(&mut stream);
            if !v.copies.is_empty() {
                break v;
            }
            ensure!(Instant::now() < deadline, "no upload");
            std::thread::yield_now();
        };
        let page = first.copies[0].1.lease.clone();
        assert!(select(&mut stream).copies.is_empty());
        first.copies[0].1.finish();
        assert!(!page.complete.load(Ordering::Acquire));
        drop(first);
        let retry = select(&mut stream);
        assert_eq!(retry.parts[0].unwrap().level, 0);
        assert!(Arc::ptr_eq(&retry.copies[0].1.lease, &page));
        let owner = Arc::new(mpsc::channel().0);
        page.bind_device(&owner)?;
        page.bind_device(&owner)?;
        assert!(page.bind_device(&Arc::new(mpsc::channel().0)).is_err());
        retry.copies[0].1.submitted(1, 0, 7);
        assert_eq!(page.wait_point(2), None);
        retry.copies[0].1.finish();
        assert_eq!(select(&mut stream).parts[0].unwrap().level, 1);
        Ok(())
    }

    #[test]
    fn shared_refinement_survives_directory_changes_even_during_io() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let a = make(&dir.path().join("a.pages"), 1)?;
        let b = make(&dir.path().join("b.pages"), 2)?;
        let c = make(&dir.path().join("c.pages"), 3)?;
        let mut s = Streamer::for_refinements(
            vec![a.fresh_root_owners(), b.fresh_root_owners()],
            StreamBudgetConfig {
                requests: 1,
                upload_pages: 1,
                in_flight: 2,
                pool_pages: 2,
                cache_frames: 4,
            },
            *settings::EMBEDDED,
            vec![vec![], vec![]],
        )?;

        s.set_minimum(1, 1)?;
        let pool = select(&mut s).generation;
        assert!(s.pending.contains(&(1, 1, 0)));
        let retired = s.feedback.clone();
        s.replace_refinements(&[(&b, Some(1)), (&c, None)], vec![vec![], vec![]])?;
        assert!(!Arc::ptr_eq(&retired, &s.feedback));
        let start = Instant::now();
        let lease = loop {
            let view = select(&mut s);
            assert_eq!(view.generation, pool);
            assert_eq!(view.stats.reads, 1);
            if let Some((_, copy)) = view.copies.first() {
                copy.lease.complete.store(true, Ordering::Release);
                break copy.lease.clone();
            }
            ensure!(start.elapsed().as_secs() < 5, "shared page did not arrive");
            std::thread::yield_now();
        };
        s.replace_refinements(&[(&a, None), (&b, Some(0))], vec![vec![], vec![]])?;
        let view = select(&mut s);
        assert_eq!(view.parts[1].unwrap().level, 1);
        assert_eq!(
            (view.generation, view.stats.reads, view.copies.len()),
            (pool, 1, 0)
        );
        assert!(Arc::ptr_eq(&lease, &s.pages[&(1, 1, 0)].page.lease));
        Ok(())
    }

    #[test]
    fn two_streamers_consume_one_render_frame_transfer_allowance() -> Result<()> {
        use crate::render::{Camera, FrameGraph, Snapshot};
        let dir = tempfile::tempdir()?;
        let mut a = Streamer::new(make(&dir.path().join("a.pages"), 1)?, Budget::default())?;
        let mut b = Streamer::new(make(&dir.path().join("b.pages"), 2)?, Budget::default())?;
        a.set_minimum(0, 1)?;
        b.set_minimum(0, 1)?;
        let mut s = Snapshot::new(
            &crate::scene::World::demo(),
            Camera::default(),
            [1, 1],
            Default::default(),
        )?;
        s.stream_limits.read_pages = 1;
        s.stream_limits.copy_pages = 1;
        let start = Instant::now();
        loop {
            let mut g = FrameGraph::new([1, 1]);
            let a_view = g.bind_stream(&mut a, &s);
            let b_view = g.bind_stream(&mut b, &s);
            assert!(g.residency.stream_reads <= 1 && a_view.uploads + b_view.uploads <= 1);
            for (_, ticket) in g.residency.upload_sources.values() {
                ticket.lease.complete.store(true, Ordering::Release);
            }
            if a_view.parts[0].unwrap().level == 1 && b_view.parts[0].unwrap().level == 1 {
                break;
            }
            ensure!(
                start.elapsed().as_secs() < 5,
                "one consumer did not become resident"
            );
            std::thread::yield_now();
        }
        Ok(())
    }

    #[test]
    fn culled_predecessor_preserves_upload_completion_pass() -> Result<()> {
        use crate::rdg::{Dispatch, Shader};
        let dir = tempfile::tempdir()?;
        let mut s = Streamer::new(
            make(&dir.path().join("upload.pages"), 1)?,
            Default::default(),
        )?;
        s.set_minimum(0, 1)?;
        let start = Instant::now();
        loop {
            let mut graph = FrameGraph::new([1, 1]);
            graph.pass(
                "unused branch",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![],
                        push: vec![],
                    },
                    groups: [1; 3],
                },
            );
            graph.bind_stream_for_test(&mut s, None);
            if !graph.residency.upload_sources.is_empty() {
                let out = graph.input("output", vec![0; 4]);
                graph.set_output(out);
                let plan = graph.compile()?;
                assert!(plan.culled_passes > 0);
                let (src, dst) = plan
                    .graph()
                    .passes
                    .iter()
                    .find_map(|pass| match &pass.op {
                        Op::CopyImportedBuffers { copies } => {
                            copies.first().map(|c| (c.src, c.dst))
                        }
                        _ => None,
                    })
                    .context("missing upload after culling")?;
                assert!(Arc::ptr_eq(
                    &plan.residency.upload_sources[&src].1.lease,
                    &plan.residency.physical_pages[&dst]
                ));
                return Ok(());
            }
            ensure!(start.elapsed().as_secs() < 5, "no page upload");
            std::thread::yield_now();
        }
    }
    #[test]
    fn independent_packages_share_budget_and_explicit_unload_discards_late_io() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path().join("a.pages");
        let a = make(&p, 1)?;
        assert!(make(&p, 9).is_err());
        assert_eq!(Package::open(&p)?.parts[0].root[0], 1);
        let b = make(&dir.path().join("b.pages"), 2)?;
        let mut s = Streamer::from_packages(
            vec![a, b],
            Budget {
                requests: 1,
                upload_pages: 1,
                in_flight: 1,
                pool_pages: 1,
            },
        )?;
        s.set_minimum(0, 1)?;
        s.set_minimum(1, 1)?;
        let mut old = FrameGraph::new([1, 1]);
        let v = old.bind_stream_for_test(&mut s, None);
        assert_eq!(s.pending.len(), 1);
        assert!(v.parts[0].is_some());
        s.unload_part(0)?;
        let start = std::time::Instant::now();
        loop {
            let mut g = FrameGraph::new([1, 1]);
            let v = g.bind_stream_for_test(&mut s, None);
            assert!(v.parts[0].is_none());
            assert!(v.uploads <= 1 && s.pending.len() <= 1);
            if let Some((_, ticket)) = g.residency.upload_sources.values().next() {
                assert_eq!(s.pages.keys().next().unwrap().0, 1);
                ticket.lease.complete.store(true, Ordering::Release);
                break;
            }
            ensure!(start.elapsed().as_secs() < 4, "no second package upload");
            std::thread::yield_now();
        }
        let mut g = FrameGraph::new([1, 1]);
        assert_eq!(
            g.bind_stream_for_test(&mut s, None).parts[1].unwrap().level,
            1
        );
        s.unload_part(1)?;
        let mut next = FrameGraph::new([1, 1]);
        assert!(
            next.bind_stream_for_test(&mut s, None)
                .parts
                .iter()
                .all(Option::is_none)
        );
        assert_eq!(g.residency.physical_pages.len(), 1);
        assert!(next.residency.physical_pages.is_empty());
        Ok(())
    }

    #[test]
    fn admission_reserves_high_benefit_complete_groups_and_keeps_a_reachable_fallback() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("groups.pages");
        let mut payloads = vec![vec![
            vec![0; 4],
            vec![1; PAGE_BYTES],
            vec![2; PAGE_BYTES * 4],
        ]];
        payloads.push(vec![vec![0; 4], vec![5; PAGE_BYTES * 2]]);
        let p = Package::cook(&path, payloads)?;
        let parts = p.parts.into_iter().map(Some).collect::<Vec<_>>();
        let demand = BTreeMap::from([(0, 2 << 24 | 4), (1, 1 << 24 | 15)]);
        let selection = Admission::new(&parts, &demand, 3, &Default::default(), 33, None);
        assert_eq!(selection.levels, [1, 1]);
        assert_eq!(selection.requests, [(1, 1, 0), (1, 1, 1), (0, 1, 0)]);
        let small = Admission::new(&parts, &demand, 1, &Default::default(), 34, None);
        assert_eq!(small.levels, [1, 0]); // Never reserve an undrawable half group.
        Ok(())
    }
    #[test]
    fn refinement_admission_inherits_priority_and_cannot_displace_required_ancestors() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let package = Package::cook(
            &dir.path().join("dag.pages"),
            vec![vec![vec![0; 4], vec![1; PAGE_BYTES]]; 4],
        )?;
        let parts: Vec<_> = package.parts.into_iter().map(Some).collect();
        // Two coarse units are required to display unit 0. Unit 1 is a lower priority leaf.
        let deps = RefinementDependencies::new(vec![vec![2, 3], vec![2], vec![], vec![]])?;
        let demand = BTreeMap::from([(0, 1 << 24 | 100), (1, 1 << 24 | 10)]);
        for (pages, expected) in [
            (0, vec![]),
            (1, vec![2]),
            (2, vec![2, 3]),
            (3, vec![2, 3, 0]),
            (4, vec![2, 3, 0, 1]),
        ] {
            let plan = Admission::new(&parts, &demand, pages, &Default::default(), 1, Some(&deps));
            assert_eq!(
                plan.requests.iter().map(|k| k.0).collect::<Vec<_>>(),
                expected
            );
        }
        assert!(RefinementDependencies::new(vec![vec![1], vec![0]]).is_err());
        let mut failed_fine = demand.clone();
        deps.suspend_failed(&mut failed_fine, [0].into_iter());
        assert_eq!(
            failed_fine,
            BTreeMap::from([(1, 1 << 24 | 10), (2, 1 << 24 | 100), (3, 1 << 24 | 100)])
        );
        Ok(())
    }
    #[test]
    fn sustained_equal_refinements_take_turns_after_an_atomic_upload_and_can_pause() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let pkg = Package::cook(
            &dir.path().join("refinements.pages"),
            vec![vec![vec![0; 4], vec![1; PAGE_BYTES * 2]]; 2],
        )?;
        let cfg = StreamBudgetConfig {
            requests: 1,
            upload_pages: 1,
            in_flight: 1,
            pool_pages: 2,
            cache_frames: 3,
        };
        let policy = *settings::EMBEDDED;
        let mut coarse = Streamer::for_refinements(
            vec![pkg.fresh_root_owners()],
            StreamBudgetConfig {
                pool_pages: 0,
                ..cfg
            },
            policy,
            vec![vec![]; 2],
        )?;
        coarse.set_minimum(0, 1)?;
        let root = select(&mut coarse);
        assert_eq!(
            (
                root.parts[0].unwrap().level,
                root.copies.len(),
                root.stats.reads
            ),
            (0, 0, 0)
        );
        let mut s = Streamer::for_refinements(vec![pkg], cfg, policy, vec![vec![]; 2])?;
        s.set_cache_frames(cfg.cache_frames);
        s.set_minimum(0, 1)?;
        s.set_minimum(1, 1)?;
        s.set_frame_limits(0, 0);
        assert_eq!(select(&mut s).stats.reads, 0);
        s.set_frame_limits(1, 0);
        let start = Instant::now();
        let mut served = vec![];
        let mut copies = [0, 0];
        while served.len() < 3 {
            let view = select(&mut s);
            if s.budget.upload_pages == 0 {
                assert_eq!(view.copies.len(), 0);
                if !s.pages.is_empty() {
                    s.set_frame_limits(1, 1);
                }
            }
            assert!(view.copies.len() <= 1 && s.pending.len() <= 1 && s.pages.len() <= 2);
            for (i, binding) in view.parts.iter().enumerate() {
                if binding.unwrap().level == 1 && served.last() != Some(&i) {
                    assert!(copies[i] >= 2, "partial unit published");
                    served.push(i);
                }
            }
            for (_, ticket) in &view.copies {
                let key = s
                    .pages
                    .iter()
                    .find(|(_, p)| Arc::ptr_eq(&p.page.lease, &ticket.lease))
                    .unwrap()
                    .0;
                copies[key.0] += 1;
                ticket.lease.complete.store(true, Ordering::Release);
            }
            ensure!(
                start.elapsed().as_secs() < 5,
                "stable feedback starved a peer"
            );
            std::thread::yield_now();
        }
        assert_eq!(served, [0, 1, 0]);
        Ok(())
    }
    #[test]
    fn failed_refinement_branch_yields_capacity_until_retry_even_with_unchanged_feedback()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let pkg = Package::cook(
            &dir.path().join("retry.pages"),
            vec![vec![vec![0; 4], vec![1; PAGE_BYTES]]; 3],
        )?;
        let cfg = StreamBudgetConfig {
            requests: 0,
            upload_pages: 0,
            in_flight: 1,
            pool_pages: 2,
            cache_frames: 8,
        };
        let mut s = Streamer::for_refinements(
            vec![pkg],
            cfg,
            *settings::EMBEDDED,
            vec![vec![2], vec![], vec![]],
        )?;
        s.minimum = BTreeMap::from([(0, 1 << 24 | 90), (1, 1 << 24 | 10)]);
        s.retry_after.insert((2, 1, 0), 3); // parent 2 failed its page read
        for expected in [[0, 1, 0], [0, 1, 0], [1, 0, 1]] {
            let view = select(&mut s);
            assert_eq!(s.admission.as_ref().unwrap().1.levels, expected);
            assert!(view.parts.iter().flatten().all(|b| b.level == 0));
        }
        Ok(())
    }
    #[test]
    fn packed_levels_keep_word_offsets_and_independent_units_exceed_eight() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("joint.pages");
        let data = (0..40)
            .map(|_| vec![vec![0; 4], vec![3; 16], vec![7; 64]])
            .collect();
        Package::cook(&path, data)?;
        assert_eq!(path.metadata()?.len(), 0);
        let package = Package::open(&path)?;
        assert_eq!(&package.parts[39].root[20..24], &[7; 4]);
        let mut s = Streamer::new(package, Default::default())?;
        s.set_minimum(39, 2)?;
        let mut g = FrameGraph::new([1, 1]);
        let view = g.bind_stream_for_test(&mut s, None);
        assert_eq!(view.parts[39].unwrap().word_offset, 5);
        assert_eq!(view.parts[0].unwrap().level, 0);
        assert_eq!(view.stats.reads, 0);
        assert_eq!(g.residency.roots.len(), 1);
        Ok(())
    }
    #[test]
    fn cached_pages_survive_a_short_reversal_and_retry_after_an_io_error() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("cold.pages");
        let mut s = Streamer::new(make(&path, 3)?, Default::default())?;
        s.set_cache_frames(3);
        s.set_minimum(0, 1)?;
        std::fs::File::create(&path)?;
        let started = Instant::now();
        loop {
            select(&mut s);
            if s.last_error.is_some() {
                break;
            }
            ensure!(started.elapsed().as_secs() < 5, "missing failure");
            std::thread::yield_now();
        }
        std::fs::write(&path, vec![3; PAGE_BYTES])?;
        loop {
            let view = select(&mut s);
            if let Some((_, ticket)) = view.copies.first() {
                ticket.lease.complete.store(true, Ordering::Release);
                break;
            }
            ensure!(started.elapsed().as_secs() < 5, "retry did not recover");
            std::thread::yield_now();
        }

        let read = select(&mut s).stats.reads;
        s.set_minimum(0, 0)?;

        assert_eq!(select(&mut s).parts[0].unwrap().level, 0);
        s.set_minimum(0, 1)?;

        let v = select(&mut s);
        assert_eq!(v.parts[0].unwrap().level, 1);
        assert_eq!(v.stats.reads, read);
        s.set_minimum(0, 0)?;
        for _ in 0..5 {
            select(&mut s);
        }
        assert!(s.pages.is_empty());
        Ok(())
    }
    #[test]
    fn short_disk_read_keeps_rendering_root() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path().join("missing.pages");
        let package = make(&p, 3)?;
        std::fs::File::create(p)?;
        let mut s = Streamer::new(package, Default::default())?;
        s.set_minimum(0, 1)?;
        let start = std::time::Instant::now();
        loop {
            let v = select(&mut s);
            assert_eq!(v.parts[0].unwrap().level, 0);
            assert_eq!(v.copies.len(), 0);
            if s.last_error.is_some() {
                break;
            }
            ensure!(start.elapsed().as_secs() < 4, "no I/O error");
            std::thread::yield_now();
        }
        Ok(())
    }

    #[test]
    fn replace_packages_preserves_resident_leases_across_incremental_add() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let a = make(&dir.path().join("vt_a.pages"), 11)?;
        let b = make(&dir.path().join("vt_b.pages"), 22)?;
        let mut s = Streamer::new(a.clone(), Budget::default())?;
        s.set_minimum(0, 1)?;
        let pool = select(&mut s).generation;
        let start = Instant::now();
        let lease = loop {
            let v = select(&mut s);
            if let Some((_, ticket)) = v.copies.first() {
                ticket.lease.complete.store(true, Ordering::Release);
                break ticket.lease.clone();
            }
            ensure!(start.elapsed().as_secs() < 5, "initial page did not arrive");
            std::thread::yield_now();
        };
        // Incrementally append package b while preserving package a at index 0.
        s.replace_packages(&[(&a, Some(0)), (&b, None)], None)?;
        let v = select(&mut s);
        assert_eq!(v.generation, pool);
        assert_eq!(v.parts.len(), 2);
        assert_eq!(v.parts[0].unwrap().level, 1);
        assert_eq!(v.copies.len(), 0);
        assert!(Arc::ptr_eq(&lease, &s.pages[&(0, 1, 0)].page.lease));
        Ok(())
    }

    #[test]
    fn fair_budget_arbitration_prevents_vt_starvation_under_unit_budget() -> Result<()> {
        use crate::render::{Camera, FrameGraph, Snapshot};
        let dir = tempfile::tempdir()?;
        let mut cluster = Streamer::new(
            make(&dir.path().join("cluster.pages"), 1)?,
            Budget::default(),
        )?;
        let mut vt = Streamer::new(make(&dir.path().join("vt.pages"), 2)?, Budget::default())?;
        cluster.set_minimum(0, 1)?;
        vt.set_minimum(0, 1)?;
        let mut s = Snapshot::new(
            &crate::scene::World::demo(),
            Camera::default(),
            [1, 1],
            Default::default(),
        )?;
        s.stream_limits.read_pages = 1;
        s.stream_limits.copy_pages = 1;
        // Simulate pending VT demand so select_stream reserves a fair turn for the second streamer.
        let mut cluster_got = false;
        let mut vt_got = false;
        let start = Instant::now();
        loop {
            let mut g = FrameGraph::new([1, 1]);
            let c_view = g.bind_stream(&mut cluster, &s);
            let v_view = g.bind_stream(&mut vt, &s);
            assert!(g.residency.stream_reads <= 1 && c_view.uploads + v_view.uploads <= 1);
            for (_, ticket) in g.residency.upload_sources.values() {
                ticket.lease.complete.store(true, Ordering::Release);
            }
            cluster_got |= c_view.parts[0].unwrap().level == 1;
            vt_got |= v_view.parts[0].unwrap().level == 1;
            if cluster_got && vt_got {
                break;
            }
            ensure!(start.elapsed().as_secs() < 5, "starved under unit budget");
            std::thread::yield_now();
        }
        Ok(())
    }
}
