//! Unified virtual-geometry paging for `ClusterLod`: partitions fine DAG groups
//! (triangles and 4x4x4 voxel bricks) into 64 KiB `Streamer` pages while keeping
//! the coarsest root DAG cut permanently resident for zero-hole cold starts.
mod cook;

pub(super) use cook::virtualize_streams;

use super::bvh::{GROUP_RESIDENT, Group, Streams};
use crate::{
    rdg::{Op, Resource},
    render::{FrameGraph, Snapshot},
    scene::{Id, World},
    streaming::{Budget, Package, Streamer},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
};

pub const STREAM_BUDGET_SETTING: &str = "lab.cluster_lod.stream_budget";
pub const REGION_BINDINGS_SETTING: &str = "lab.cluster_lod.region_bindings";

const STREAM_COUNTER_LABELS: &[&str] = &[
    "Virtual cluster units resident",
    "Virtual cluster page uploads",
    "Virtual cluster disk reads",
    "Virtual cluster disk rereads",
    "Virtual cluster deferred units",
    "Virtual cluster drawable streamed groups",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
        crate::streaming::settings::Settings::load()
            .unwrap_or(*crate::streaming::settings::EMBEDDED)
            .cluster_pages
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

fn default_cast_shadows() -> bool {
    true
}

/// Binds a `WorldIndex` regional prototype tag (`u64`) directly to a `ClusterLod` mesh & material entity.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RegionClusterBinding {
    pub tag: u64,
    pub mesh: Id,
    pub material: Id,
    #[serde(default = "default_cast_shadows")]
    pub cast_shadows: bool,
}

impl RegionClusterBinding {
    pub const fn new(tag: u64, mesh: Id, material: Id) -> Self {
        Self {
            tag,
            mesh,
            material,
            cast_shadows: true,
        }
    }

    pub const fn receiver_only(tag: u64, mesh: Id, material: Id) -> Self {
        Self {
            tag,
            mesh,
            material,
            cast_shadows: false,
        }
    }
}

/// Serializable manifest stored inside `.clod` v2 files so `archive::load` can bind `.pages` + `.index`
/// without rebuilding any geometry on the CPU.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PagingMeta {
    pub unit_page_counts: Vec<u32>,
    pub group_local_unit: Vec<Option<u32>>,
    pub group_parents: Vec<Vec<u32>>,
}
impl PagingMeta {
    fn append_unit_parents(&self, units: &mut Vec<Vec<usize>>) {
        // Multiple DAG groups can share one indivisible physical unit. Only
        // dependencies crossing the unit boundary consume additional pool pages.
        let base = units.len();
        units.resize_with(base + self.unit_page_counts.len(), Vec::new);
        for (g, local) in self.group_local_unit.iter().enumerate() {
            if let Some(local) = local {
                for &parent in &self.group_parents[g] {
                    if let Some(p) = self.group_local_unit[parent as usize]
                        && p != *local
                    {
                        units[base + *local as usize].push(base + p as usize);
                    }
                }
            }
        }
        for deps in &mut units[base..] {
            deps.sort_unstable();
            deps.dedup();
        }
    }
}

type GroupVariant = ((u32, Vec<bool>), (Arc<[u8]>, u32));
pub(super) type VirtualizedStreams = (Streams, Option<(Arc<VirtualPaging>, PagingMeta)>);

pub(crate) struct VirtualPaging {
    pub path: PathBuf,
    pub package: Arc<Package>,
    pub meta: PagingMeta,
    pub total_pages: u32,
    base_groups: Vec<Group>,
    group_variants: Mutex<Option<GroupVariant>>,
}

impl VirtualPaging {
    pub fn open(path: PathBuf, base_groups: &[u8], meta: PagingMeta) -> Result<Arc<Self>> {
        let package = Arc::new(Package::open(&path)?);
        ensure!(
            package.parts.len() == meta.unit_page_counts.len(),
            "virtual cluster package unit count mismatch in {}",
            path.display()
        );
        let groups: Vec<Group> = bytemuck::try_cast_slice(base_groups)
            .map_err(|_| {
                anyhow::anyhow!("invalid virtual cluster group bytes in {}", path.display())
            })?
            .to_vec();
        ensure!(
            groups.len() == meta.group_local_unit.len() && groups.len() == meta.group_parents.len(),
            "virtual cluster group table mismatch in {}",
            path.display()
        );
        for (g, unit) in meta.group_local_unit.iter().enumerate() {
            ensure!(
                unit.is_none_or(|u| (u as usize) < package.parts.len())
                    && meta.group_parents[g]
                        .iter()
                        .all(|&p| (g + 1..groups.len()).contains(&(p as usize))),
                "invalid virtual cluster ancestry in {}",
                path.display()
            );
        }
        for (&pages, part) in meta.unit_page_counts.iter().zip(&package.parts) {
            ensure!(
                part.levels.len() == 1
                    && pages as usize
                        == part.levels[0].bytes.div_ceil(crate::streaming::PAGE_BYTES),
                "virtual cluster page count mismatch in {}",
                path.display()
            );
        }
        let total_pages = meta.unit_page_counts.iter().copied().sum();
        Ok(Arc::new(Self {
            path,
            package,
            meta,
            total_pages,
            base_groups: groups,
            group_variants: Mutex::default(),
        }))
    }

    pub fn num_units(&self) -> usize {
        self.meta.unit_page_counts.len()
    }

    pub fn same_source(&self, other: &Self) -> bool {
        self.path == other.path
            && self.meta == other.meta
            && self.package.parts == other.package.parts
    }

    /// Resolve upward-closed `GROUP_RESIDENT` flags and global `Streamer` unit IDs for every DAG group.
    /// Frames with identical unit masks reuse the immutable group table.
    pub fn groups_buffer(&self, global_unit_base: u32, unit_loaded: &[bool]) -> (Arc<[u8]>, u32) {
        let key = (global_unit_base, unit_loaded.to_vec());
        if let Some((_, existing)) = self
            .group_variants
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(k, _)| k == &key)
        {
            return existing.clone();
        }
        let n = self.base_groups.len();
        let mut effective = vec![false; n];
        let mut drawable_streamed = 0;
        // DAG groups are topologically ordered fine-to-coarse (`child < owner`), so reverse iteration
        // visits every coarse parent before all finer groups it refines into.
        for g in (0..n).rev() {
            let raw_ok = self.meta.group_local_unit[g].is_none_or(|lu| unit_loaded[lu as usize]);
            let parents_ok = self.meta.group_parents[g]
                .iter()
                .all(|&p| effective[p as usize]);
            effective[g] = raw_ok && parents_ok;
            drawable_streamed += u32::from(effective[g] && self.meta.group_local_unit[g].is_some());
        }
        let mut patched = self.base_groups.clone();
        for (g, group) in patched.iter_mut().enumerate() {
            let depth = group.level & 0xff;
            let res_bit = if effective[g] { GROUP_RESIDENT } else { 0 };
            let stream_unit_plus_one =
                self.meta.group_local_unit[g].map_or(0, |lu| global_unit_base + lu + 1);
            group.level = depth | res_bit | (stream_unit_plus_one << 9);
        }
        let bytes: Arc<[u8]> = bytemuck::cast_slice(&patched).into();
        let variant = (bytes, drawable_streamed);
        *self.group_variants.lock().unwrap() = Some((key, variant.clone()));
        variant
    }
}

/// Scene-wide GPU 64 KiB page pool shared across all virtual-paged `ClusterLod` assets.
pub(crate) struct ScenePagePool {
    placeholder: Arc<[u8]>,
    active: Option<ActivePool>,
    frame: u64,
    policy: crate::streaming::settings::Settings,
}

impl ScenePagePool {
    /// No clusters contribute feedback in this view. Age the bounded cache without issuing I/O.
    pub(super) fn idle(&mut self, secondary: bool) {
        if secondary {
            return;
        }
        self.frame = self.frame.saturating_add(1);
        if self.active.as_ref().is_some_and(|a| {
            a.assets
                .values()
                .all(|(_, last)| self.frame.saturating_sub(*last) > a.cfg.cache_frames)
        }) {
            self.active = None;
        }
    }
    pub(super) fn new(policy: crate::streaming::settings::Settings) -> Self {
        Self {
            placeholder: Arc::from([0u8; 16]),
            active: None,
            frame: 0,
            policy,
        }
    }
    #[cfg(test)]
    pub(crate) fn pool_generation(&self) -> Option<u64> {
        self.active.as_ref().map(|a| a.streamer.pool_id())
    }
    #[cfg(test)]
    pub(crate) fn resident_pages(&self) -> usize {
        self.active
            .as_ref()
            .map_or(0, |a| a.streamer.resident_page_count())
    }
}

struct ActivePool {
    assets: BTreeMap<PathBuf, (Arc<VirtualPaging>, u64)>,
    cfg: StreamBudgetConfig,
    streamer: Streamer,
    unit_bases: BTreeMap<PathBuf, u32>,
}

pub(crate) struct FramePaging {
    pub feedback: Resource,
    pub placeholder: Resource,
    asset_tables: BTreeMap<PathBuf, (Resource, Arc<[u8]>)>,
    active_streamer: bool,
    stats_words: [u32; 6],
}

impl FramePaging {
    pub fn asset_binding(&self, paging: &VirtualPaging) -> Option<(Resource, Arc<[u8]>)> {
        self.asset_tables.get(&paging.path).cloned()
    }

    pub fn finish(self, pool: &mut ScenePagePool, g: &mut FrameGraph, secondary: bool) {
        if !self.active_streamer {
            return;
        }
        if let Some(active) = &pool.active {
            active
                .streamer
                .observe_requests(g, self.feedback, secondary);
        }
        let counters = g.input(
            "Virtual cluster streaming counters",
            bytemuck::bytes_of(&self.stats_words).to_vec(),
        );
        g.pass(
            "Virtual cluster streaming statistics",
            Op::Counters {
                buffer: counters,
                first: 0,
                labels: STREAM_COUNTER_LABELS.to_vec(),
            },
        );
    }
}

impl ScenePagePool {
    pub fn begin_frame(
        &mut self,
        g: &mut FrameGraph,
        s: &Snapshot,
        paged_assets: &[Arc<VirtualPaging>],
    ) -> Result<FramePaging> {
        let placeholder = g.resident_input(
            "Unpaged virtual cluster placeholder",
            self.placeholder.clone(),
        );
        if !s.secondary_view {
            self.frame = self.frame.saturating_add(1);
        }
        if paged_assets.is_empty() && self.active.is_none() {
            let dummy_feedback = g.input("Empty stream feedback", vec![0u8; 16]);
            return Ok(FramePaging {
                feedback: dummy_feedback,
                placeholder,
                asset_tables: BTreeMap::new(),
                active_streamer: false,
                stats_words: [0; 6],
            });
        }

        let mut dedup: BTreeMap<PathBuf, Arc<VirtualPaging>> = BTreeMap::new();
        for p in paged_assets {
            dedup.entry(p.path.clone()).or_insert_with(|| {
                self.active
                    .as_ref()
                    .and_then(|old| old.assets.get(&p.path))
                    .map(|(existing, _)| existing)
                    .filter(|existing| Arc::ptr_eq(existing, p) || existing.same_source(p))
                    .cloned()
                    .unwrap_or_else(|| p.clone())
            });
        }
        let cfg = s
            .scene
            .setting(STREAM_BUDGET_SETTING)
            .map(StreamBudgetConfig::deserialize)
            .transpose()?
            .unwrap_or(self.policy.cluster_pages);
        cfg.validate()?;
        let mut assets: BTreeMap<_, _> = dedup
            .iter()
            .map(|(k, v)| (k.clone(), (v.clone(), self.frame)))
            .collect();
        let mut units = dedup.values().map(|a| a.num_units()).sum::<usize>();
        if let Some(old) = &self.active {
            let mut cold: Vec<_> = old
                .assets
                .iter()
                .filter(|(path, (_, seen))| {
                    !dedup.contains_key(*path)
                        && self.frame.saturating_sub(*seen) <= cfg.cache_frames
                })
                .collect();
            cold.sort_by_key(|(_, (_, seen))| std::cmp::Reverse(*seen));
            for (path, (asset, seen)) in cold {
                if units + asset.num_units() <= crate::streaming::MAX_UNITS {
                    units += asset.num_units();
                    assets.insert(path.clone(), (asset.clone(), *seen));
                }
            }
        }
        if assets.is_empty() {
            self.active = None;
            return Ok(FramePaging {
                feedback: g.input("Empty stream feedback", vec![0u8; 16]),
                placeholder,
                asset_tables: BTreeMap::new(),
                active_streamer: false,
                stats_words: [0; 6],
            });
        }
        let recreate = self.active.is_none();
        let rebuild = recreate
            || self.active.as_ref().is_some_and(|old| {
                old.assets.len() != assets.len()
                    || assets.iter().any(|(path, (asset, _))| {
                        old.assets
                            .get(path)
                            .is_none_or(|(last, _)| !Arc::ptr_eq(asset, last))
                    })
            });

        if rebuild {
            let mut packages = Vec::with_capacity(assets.len());
            let mut unit_bases = BTreeMap::new();
            let mut parents = Vec::new();
            let mut cursor = 0u32;
            for (path, (vp, _)) in &assets {
                unit_bases.insert(path.clone(), cursor);
                vp.meta.append_unit_parents(&mut parents);
                cursor = cursor
                    .checked_add(u32::try_from(vp.num_units())?)
                    .context("virtual cluster unit overflow")?;
                let old = self.active.as_ref().and_then(|a| {
                    a.assets
                        .get(path)
                        .filter(|(other, _)| Arc::ptr_eq(other, vp) || other.same_source(vp))
                        .map(|_| a.unit_bases[path] as usize)
                });
                packages.push((vp.package.as_ref(), old));
            }
            if recreate {
                let streamer = Streamer::for_refinements(
                    packages
                        .into_iter()
                        .map(|(p, _)| p.fresh_root_owners())
                        .collect(),
                    cfg,
                    self.policy,
                    parents,
                )?;
                self.active = Some(ActivePool {
                    assets,
                    cfg,
                    streamer,
                    unit_bases,
                });
            } else {
                let a = self.active.as_mut().unwrap();
                a.streamer.replace_refinements(&packages, parents)?;
                a.assets = assets;
                a.unit_bases = unit_bases;
            }
        } else {
            self.active.as_mut().unwrap().assets = assets;
        }

        let active = self.active.as_mut().unwrap();
        active.cfg = cfg;
        active
            .streamer
            .set_pool_limits(cfg.pool_pages, cfg.in_flight);
        active
            .streamer
            .set_frame_limits(cfg.requests, cfg.upload_pages);
        active.streamer.set_cache_frames(cfg.cache_frames);
        let view = active.streamer.bind_frame(g, s)?;
        let feedback = active.streamer.request_buffer(g);

        let mut resident_units = 0u32;
        let mut drawable_streamed_groups = 0u32;
        let mut asset_tables = BTreeMap::new();
        for (path, vp) in &dedup {
            let base = active.unit_bases[path];
            let mut loaded = Vec::with_capacity(vp.num_units());
            let mut page_refs = Vec::with_capacity(vp.total_pages as usize);
            for (lu, &page_count) in vp.meta.unit_page_counts.iter().enumerate() {
                let gu = base as usize + lu;
                if let Some(binding) = view.parts.get(gu).and_then(|b| *b).filter(|b| b.level >= 1)
                {
                    loaded.push(true);
                    resident_units += 1;
                    let first = binding.first_page as usize;
                    let entries = &g.addresses[&view.table];
                    for p_idx in 0..page_count as usize {
                        page_refs.push(entries[first + p_idx].resource);
                    }
                } else {
                    loaded.push(false);
                    page_refs.extend(std::iter::repeat_n(placeholder, page_count as usize));
                }
            }
            let page_table = g.address_table(page_refs);
            let (groups_bytes, drawable) = vp.groups_buffer(base, &loaded);
            drawable_streamed_groups += drawable;
            asset_tables.insert(path.clone(), (page_table, groups_bytes));
        }

        let stats_words = [
            resident_units,
            view.uploads as u32,
            view.stats.reads as u32,
            view.stats.rereads as u32,
            view.stats.deferred_units as u32,
            drawable_streamed_groups,
        ];
        Ok(FramePaging {
            feedback,
            placeholder,
            asset_tables,
            active_streamer: true,
            stats_words,
        })
    }
}

fn upsert_setting(world: &mut World, name: &str, key: &str, value: serde_json::Value) {
    if let Some(entity) = world
        .entities
        .values_mut()
        .find(|e| e.components.contains_key(key))
    {
        entity.components.insert(key.into(), value);
        return;
    }
    let id = world.spawn(crate::scene::Entity {
        name: name.into(),
        ..Default::default()
    });
    world
        .entities
        .get_mut(&id)
        .unwrap()
        .components
        .insert(key.into(), value);
}

/// Helper to register `WorldIndex` regional prototype bindings on a `World` so `ClusterLod`
/// renders streamed regional placements directly through the unified virtual geometry pipeline.
pub fn set_region_bindings(world: &mut World, bindings: &[RegionClusterBinding]) -> Result<()> {
    upsert_setting(
        world,
        "Cluster LOD region bindings",
        REGION_BINDINGS_SETTING,
        serde_json::to_value(bindings)?,
    );
    Ok(())
}

pub fn set_stream_budget(world: &mut World, budget: StreamBudgetConfig) -> Result<()> {
    budget.validate()?;
    upsert_setting(
        world,
        "Cluster LOD stream budget",
        STREAM_BUDGET_SETTING,
        serde_json::to_value(budget)?,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn fine_groups_need_their_whole_parent_cut_and_pinned_roots_always_draw() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dag.pages");
        Package::cook(&path, vec![vec![vec![0; 16], vec![1; 512]]; 3])?;
        // Groups 0 and 1 share a unit. The two other streamed units both lead to root 4.
        let meta = PagingMeta {
            unit_page_counts: vec![1; 3],
            group_local_unit: vec![Some(2), Some(2), Some(0), Some(1), None],
            group_parents: vec![vec![1, 2], vec![2, 3], vec![4], vec![4], vec![]],
        };
        let mut parents = vec![vec![]]; // another pre-existing package
        meta.append_unit_parents(&mut parents);
        assert_eq!(parents, [vec![], vec![], vec![], vec![1, 2]]);
        let paging = VirtualPaging::open(path, bytemuck::cast_slice(&[Group::zeroed(); 5]), meta)?;
        for (loaded, draw, count) in [
            ([false, false, false], [false, false, false, false, true], 0),
            ([true, false, true], [false, false, true, false, true], 1),
            ([true, true, false], [false, false, true, true, true], 2),
            ([true, true, true], [true, true, true, true, true], 4),
        ] {
            let (bytes, drawable) = paging.groups_buffer(1, &loaded);
            let flags: Vec<_> = bytemuck::cast_slice::<u8, Group>(&bytes)
                .iter()
                .map(|g| g.level & GROUP_RESIDENT != 0)
                .collect();
            assert_eq!(flags, draw);
            assert_eq!(drawable, count);
        }
        Ok(())
    }

    #[test]
    fn shared_page_pool_retains_generation_and_resident_pages_across_budget_and_asset_switches()
    -> Result<()> {
        use crate::render::{Camera, MaterialPrograms};
        use std::sync::atomic::Ordering;
        use std::time::Instant;

        let dir = tempfile::tempdir()?;
        let path_a = dir.path().join("shared.pages");
        let path_b = dir.path().join("coast.pages");
        Package::cook(
            &path_a,
            vec![vec![vec![1; 16], vec![7; crate::streaming::PAGE_BYTES]]],
        )?;
        Package::cook(
            &path_b,
            vec![vec![vec![2; 16], vec![9; crate::streaming::PAGE_BYTES]]],
        )?;
        let meta = PagingMeta {
            unit_page_counts: vec![1],
            group_local_unit: vec![Some(0), None],
            group_parents: vec![vec![1], vec![]],
        };
        let asset_a1 = VirtualPaging::open(
            path_a.clone(),
            bytemuck::cast_slice(&[Group::zeroed(); 2]),
            meta.clone(),
        )?;
        // Simulate a second map reopening the same `.clod`/`.pages` asset with a fresh Arc.
        let asset_a2 = VirtualPaging::open(
            path_a,
            bytemuck::cast_slice(&[Group::zeroed(); 2]),
            meta.clone(),
        )?;
        let asset_b =
            VirtualPaging::open(path_b, bytemuck::cast_slice(&[Group::zeroed(); 2]), meta)?;

        let mut world_map1 = World::default();
        set_stream_budget(
            &mut world_map1,
            StreamBudgetConfig {
                requests: 4,
                upload_pages: 4,
                in_flight: 4,
                pool_pages: 8,
                cache_frames: 16,
            },
        )?;
        let mut world_map2 = World::default();
        set_stream_budget(
            &mut world_map2,
            StreamBudgetConfig {
                requests: 8,
                upload_pages: 8,
                in_flight: 16,
                pool_pages: 32,
                cache_frames: 16,
            },
        )?;

        let mut pool = ScenePagePool::new(*crate::streaming::settings::EMBEDDED);
        let snap1 = Snapshot::new(
            &world_map1,
            Camera::default(),
            [16, 16],
            Arc::new(MaterialPrograms::default()),
        )?;
        let mut g = FrameGraph::new([16, 16]);
        let fp = pool.begin_frame(&mut g, &snap1, std::slice::from_ref(&asset_a1))?;
        fp.finish(&mut pool, &mut g, false);
        let generation = pool.pool_generation().expect("pool initialized");

        // Pin unit 0 to level 1 and pump until the 64 KiB page upload is scheduled and completed.
        pool.active.as_mut().unwrap().streamer.set_minimum(0, 1)?;
        let start = Instant::now();
        loop {
            let mut g = FrameGraph::new([16, 16]);
            let fp = pool.begin_frame(&mut g, &snap1, std::slice::from_ref(&asset_a1))?;
            fp.finish(&mut pool, &mut g, false);
            for (_, copy) in &g.graph.page_copies {
                copy.lease.complete.store(true, Ordering::Release);
            }
            if pool.resident_pages() == 1 {
                break;
            }
            anyhow::ensure!(
                start.elapsed().as_secs() < 5,
                "page upload did not complete"
            );
            std::thread::yield_now();
        }
        assert_eq!(pool.pool_generation(), Some(generation));
        assert_eq!(pool.resident_pages(), 1);

        // Switch to map 2 with larger pool_pages/in_flight AND a freshly opened Arc of shared.pages + coast.pages.
        let snap2 = Snapshot::new(
            &world_map2,
            Camera::default(),
            [16, 16],
            Arc::new(MaterialPrograms::default()),
        )?;
        let mut g2 = FrameGraph::new([16, 16]);
        let fp2 = pool.begin_frame(&mut g2, &snap2, &[asset_a2.clone(), asset_b])?;
        let (_, groups_a) = fp2
            .asset_binding(&asset_a2)
            .expect("shared asset bound in map 2");
        let flags_a: Vec<_> = bytemuck::cast_slice::<u8, Group>(&groups_a)
            .iter()
            .map(|grp| grp.level & GROUP_RESIDENT != 0)
            .collect();
        fp2.finish(&mut pool, &mut g2, false);

        assert_eq!(
            pool.pool_generation(),
            Some(generation),
            "changing map stream budgets must resize slots in-place without recreating the GPU page pool"
        );
        assert_eq!(
            pool.resident_pages(),
            1,
            "shared 64 KiB page lease must stay resident across map switch"
        );
        assert_eq!(
            flags_a,
            vec![true, true],
            "reopened shared asset must stay immediately drawable at fine level across map switch"
        );
        Ok(())
    }
}
