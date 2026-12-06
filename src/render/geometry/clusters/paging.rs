//! Unified virtual-geometry paging for `ClusterLod`: partitions fine DAG groups
//! (triangles and 4x4x4 voxel bricks) into 64 KiB `Streamer` pages while keeping
//! the coarsest root DAG cut permanently resident for zero-hole cold starts.
mod catalog;
mod cook;

pub(super) use cook::virtualize_streams;

use super::bvh::{Cluster, GROUP_RESIDENT, Group, Streams};
use crate::{
    rdg::{AddressEntry, Op, Resource},
    render::{FrameGraph, Snapshot},
    scene::{Id, World},
    streaming::{Package, Streamer},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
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

pub use crate::streaming::StreamBudgetConfig;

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

#[derive(Clone, Copy, Default)]
pub(super) struct GroupWork {
    pub clusters: u32,
    pub voxels: u32,
    pub brick_jobs: u32,
}

impl GroupWork {
    pub(super) fn add_instances(&mut self, work: Self, count: u32) -> Result<()> {
        let add = |value: u32, per: u32| {
            per.checked_mul(count)
                .and_then(|n| value.checked_add(n))
                .context("cluster work list exceeds 32-bit indexing")
        };
        self.clusters = add(self.clusters, work.clusters)?;
        self.voxels = add(self.voxels, work.voxels)?;
        self.brick_jobs = add(self.brick_jobs, work.brick_jobs)?;
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct ResidentGroups {
    pub bytes: Arc<[u8]>,
    pub work: GroupWork,
    pub projection_reach: f32,
    // Descending leaf error and inclusive cumulative work of resident BVH leaves.
    work_by_error: Arc<[(f32, GroupWork)]>,
    streamed: u32,
}

impl ResidentGroups {
    pub(super) fn work_above(&self, min_error: f32) -> GroupWork {
        if min_error <= 0. || min_error.is_nan() {
            return self.work;
        }
        let n = self
            .work_by_error
            .partition_point(|(error, _)| *error >= min_error);
        n.checked_sub(1)
            .map_or(GroupWork::default(), |i| self.work_by_error[i].1)
    }
}

type GroupVariant = ((u32, Vec<bool>), ResidentGroups);
pub(super) type VirtualizedStreams = (Streams, Option<(Arc<VirtualPaging>, PagingMeta)>);

pub(crate) struct VirtualPaging {
    path: Arc<Path>,
    pub package: Arc<Package>,
    pub meta: PagingMeta,
    pub total_pages: u32,
    base_groups: Vec<(Group, GroupWork)>,
    group_variants: Mutex<Option<GroupVariant>>,
}

fn group_work(groups: &[Group], clusters: &[Cluster]) -> Result<Vec<(Group, GroupWork)>> {
    let mut group_work = Vec::with_capacity(groups.len());
    let mut end = 0;
    let mut total_bricks = 0u32;
    for &group in groups {
        let mut work = GroupWork {
            clusters: group.cluster_count,
            ..Default::default()
        };
        if work.clusters != 0 {
            let first = group.first_cluster as usize;
            ensure!(
                first == end,
                "virtual cluster ranges must be disjoint and contiguous"
            );
            end = first
                .checked_add(work.clusters as usize)
                .context("cluster range overflow")?;
            let prior = total_bricks;
            for cluster in clusters
                .get(first..end)
                .context("virtual cluster group range")?
            {
                if cluster.meta[3] & 1 != 0 {
                    work.voxels += 1;
                    total_bricks = total_bricks
                        .checked_add((cluster.meta[3] >> 1).div_ceil(8))
                        .context("virtual cluster brick job count overflow")?;
                }
            }
            work.brick_jobs = total_bricks - prior;
        }
        group_work.push((group, work));
    }
    ensure!(u32::try_from(end).is_ok(), "virtual cluster count overflow");
    Ok(group_work)
}

impl VirtualPaging {
    pub fn open(
        path: PathBuf,
        base_groups: &[u8],
        cluster_bytes: &[u8],
        meta: PagingMeta,
    ) -> Result<Arc<Self>> {
        let package = Arc::new(Package::open(&path)?);
        ensure!(
            package.parts.len() == meta.unit_page_counts.len(),
            "virtual cluster package unit count mismatch in {}",
            path.display()
        );
        let groups: &[Group] = bytemuck::try_cast_slice(base_groups).map_err(|_| {
            anyhow::anyhow!("invalid virtual cluster group bytes in {}", path.display())
        })?;
        let clusters: &[Cluster] = bytemuck::try_cast_slice(cluster_bytes)
            .map_err(|_| anyhow::anyhow!("invalid virtual cluster table in {}", path.display()))?;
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
            path: path.into(),
            package,
            meta,
            total_pages,
            base_groups: group_work(groups, clusters)?,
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
    fn groups_buffer(&self, global_unit_base: u32, unit_loaded: &[bool]) -> ResidentGroups {
        let mut variants = self.group_variants.lock().unwrap();
        if let Some(((base, loaded), existing)) = variants.as_ref()
            && *base == global_unit_base
            && loaded == unit_loaded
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
        let mut patched = Vec::with_capacity(n);
        let mut sorted = Vec::new();
        let mut projection_reach = 0.0f32;
        for (g, &(mut group, size)) in self.base_groups.iter().enumerate() {
            let depth = group.level & 0xff;
            let res_bit = if effective[g] { GROUP_RESIDENT } else { 0 };
            let stream_unit_plus_one =
                self.meta.group_local_unit[g].map_or(0, |lu| global_unit_base + lu + 1);
            group.level = depth | res_bit | (stream_unit_plus_one << 9);
            if effective[g] && size.clusters != 0 {
                let [x, y, z, r] = group.sphere;
                let reach = glam::Vec3::new(x, y, z).length() + r;
                projection_reach = if reach.is_finite() {
                    projection_reach.max(reach)
                } else {
                    f32::INFINITY
                };
                sorted.push((
                    if group.error.is_nan() {
                        f32::INFINITY
                    } else {
                        group.error
                    },
                    size,
                ));
            }
            patched.push(group);
        }
        sorted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut work = GroupWork::default();
        for (_, size) in &mut sorted {
            // group_work validated disjoint ranges and the total brick count at import.
            work.clusters += size.clusters;
            work.voxels += size.voxels;
            work.brick_jobs += size.brick_jobs;
            *size = work;
        }
        let variant = ResidentGroups {
            bytes: bytemuck::cast_slice(&patched).into(),
            work,
            projection_reach,
            work_by_error: sorted.into(),
            streamed: drawable_streamed,
        };
        *variants = Some(((global_unit_base, unit_loaded.to_vec()), variant.clone()));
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
    /// Drop active page state when switching or reconfiguring worlds while preserving the shared `Arc`.
    pub(crate) fn reset(&mut self) {
        self.active = None;
    }

    /// No clusters contribute feedback in this view. Age the bounded cache without issuing I/O.
    pub(super) fn idle(&mut self, view_id: crate::render::ViewId) {
        if !view_id.is_primary() {
            return;
        }
        self.frame = self.frame.saturating_add(1);
        if self.active.as_ref().is_some_and(|a| {
            (a.visible.assets.is_empty()
                || self.frame.saturating_sub(a.visible.last_frame) > a.cfg.cache_frames)
                && a.assets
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

/// Stable binding order and offsets for consecutive frames with the same draw inputs.
#[derive(Default)]
struct VisibleCatalog {
    inputs: Vec<Arc<VirtualPaging>>,
    assets: Vec<(Arc<VirtualPaging>, u32)>,
    indices: Arc<HashMap<Arc<Path>, usize>>,
    last_frame: u64,
    next_expiry: Option<u64>,
}

struct ActivePool {
    visible: VisibleCatalog,
    assets: HashMap<Arc<Path>, (Arc<VirtualPaging>, u64)>,
    cfg: StreamBudgetConfig,
    streamer: Streamer,
    unit_bases: HashMap<Arc<Path>, u32>,
}

pub(crate) struct FramePaging {
    pub feedback: Resource,
    pub placeholder: Resource,
    indices: Arc<HashMap<Arc<Path>, usize>>,
    asset_tables: Vec<(Resource, ResidentGroups)>,
    active_streamer: bool,
    stats_words: [u32; 6],
}

impl FramePaging {
    pub(super) fn asset_binding(
        &self,
        paging: &VirtualPaging,
    ) -> Option<&(Resource, ResidentGroups)> {
        self.asset_tables.get(*self.indices.get(&paging.path)?)
    }

    pub fn finish(
        self,
        pool: &mut ScenePagePool,
        g: &mut FrameGraph,
        view_id: crate::render::ViewId,
    ) {
        if !self.active_streamer {
            return;
        }
        if let Some(active) = &pool.active {
            g.observe_stream_requests(&active.streamer, self.feedback, view_id);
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
        if s.view_id.is_primary() {
            self.frame = self.frame.saturating_add(1);
        }
        let catalog_start = FrameGraph::profile_start();
        let cfg = s
            .scene
            .setting(STREAM_BUDGET_SETTING)
            .map(StreamBudgetConfig::deserialize)
            .transpose()?
            .unwrap_or(self.policy.cluster_pages);
        cfg.validate()?;
        self.refresh_catalog(paged_assets, cfg)?;
        g.profile_end("cluster_pool_catalog", catalog_start);
        let Some(active) = &mut self.active else {
            let dummy_feedback = g.input("Empty stream feedback", vec![0u8; 16]);
            return Ok(FramePaging {
                feedback: dummy_feedback,
                placeholder,
                indices: Default::default(),
                asset_tables: Vec::new(),
                active_streamer: false,
                stats_words: [0; 6],
            });
        };
        active.cfg = cfg;
        active
            .streamer
            .set_pool_limits(cfg.pool_pages, cfg.in_flight);
        active
            .streamer
            .set_frame_limits(cfg.requests, cfg.upload_pages);
        active.streamer.set_cache_frames(cfg.cache_frames);
        let mut view = g.select_stream(&mut active.streamer, s);
        let feedback = g.stream_request_buffer(&active.streamer);

        let tables_start = FrameGraph::profile_start();
        let mut resident_units = 0u32;
        let mut drawable_streamed_groups = 0u32;
        let mut asset_tables = Vec::with_capacity(active.visible.assets.len());
        let mut loaded = Vec::new();
        for (vp, base) in &active.visible.assets {
            loaded.clear();
            let mut page_refs = Vec::with_capacity(vp.total_pages as usize);
            for (lu, &page_count) in vp.meta.unit_page_counts.iter().enumerate() {
                let gu = *base as usize + lu;
                if let Some(binding) = view.detail(gu) {
                    loaded.push(true);
                    resident_units += 1;
                    view.append_pages(g, binding, page_count as usize, &mut page_refs);
                } else {
                    loaded.push(false);
                    page_refs.extend(std::iter::repeat_n(
                        AddressEntry::from(placeholder),
                        page_count as usize,
                    ));
                }
            }
            let page_table = g.address_slice_table(page_refs);
            let groups = vp.groups_buffer(*base, &loaded);
            drawable_streamed_groups += groups.streamed;
            asset_tables.push((page_table, groups));
        }

        g.profile_end("cluster_asset_page_tables", tables_start);
        let (stats, uploads) = view.stats();
        let stats_words = [
            resident_units,
            uploads as u32,
            stats.reads as u32,
            stats.rereads as u32,
            stats.deferred_units as u32,
            drawable_streamed_groups,
        ];
        Ok(FramePaging {
            feedback,
            placeholder,
            indices: active.visible.indices.clone(),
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
        let groups = std::array::from_fn::<_, 5, _>(|i| Group {
            first_cluster: i as u32,
            cluster_count: 1,
            error: [0.1, 1., 1., 2., f32::MAX][i],
            sphere: [i as f32, 0., 0., 1.],
            ..Group::zeroed()
        });
        let mut clusters = [Cluster::zeroed(); 5];
        clusters[0].meta[3] = 1 | (8 << 1);
        clusters[2].meta[3] = 1 | (9 << 1);
        clusters[4].meta[3] = 1 | (17 << 1);
        let paging = VirtualPaging::open(
            path,
            bytemuck::cast_slice(&groups),
            bytemuck::cast_slice(&clusters),
            meta,
        )?;
        for (loaded, draw, streamed, work) in [
            (
                [false, false, false],
                [false, false, false, false, true],
                0,
                [1, 1, 3],
            ),
            (
                [true, false, true],
                [false, false, true, false, true],
                1,
                [2, 2, 5],
            ),
            (
                [true, true, false],
                [false, false, true, true, true],
                2,
                [3, 2, 5],
            ),
            (
                [true, true, true],
                [true, true, true, true, true],
                4,
                [5, 3, 6],
            ),
        ] {
            let binding = paging.groups_buffer(1, &loaded);
            let flags: Vec<_> = bytemuck::cast_slice::<u8, Group>(&binding.bytes)
                .iter()
                .map(|g| g.level & GROUP_RESIDENT != 0)
                .collect();
            assert_eq!(flags, draw);
            assert_eq!(binding.streamed, streamed);
            assert_eq!(binding.projection_reach, 5.);
            for threshold in [0., 0.1, 1., 1.01, f32::MAX] {
                let bounded = binding.work_above(threshold);
                let eligible = (0..5).filter(|&i| draw[i] && groups[i].error >= threshold);
                assert_eq!(bounded.clusters, eligible.clone().count() as u32);
                assert_eq!(
                    bounded.voxels,
                    eligible
                        .clone()
                        .filter(|&i| clusters[i].meta[3] & 1 != 0)
                        .count() as u32
                );
                assert_eq!(
                    bounded.brick_jobs,
                    eligible
                        .map(|i| (clusters[i].meta[3] >> 1).div_ceil(8))
                        .sum::<u32>()
                );
            }
            assert_eq!(
                [
                    binding.work.clusters,
                    binding.work.voxels,
                    binding.work.brick_jobs
                ],
                work
            );
        }
        Ok(())
    }

    #[test]
    fn unused_roots_stay_out_of_the_graph_and_inline_detail_preserves_its_offset() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("inline.pages");
        Package::cook(&path, vec![vec![vec![0; 16], vec![42; 64]]])?;
        let asset = VirtualPaging::open(
            path,
            bytemuck::bytes_of(&Group::zeroed()),
            bytemuck::cast_slice::<Cluster, u8>(&[]),
            PagingMeta {
                unit_page_counts: vec![1],
                group_local_unit: vec![Some(0)],
                group_parents: vec![vec![]],
            },
        )?;
        let snap = Snapshot::new(
            &World::default(),
            Default::default(),
            [16, 16],
            Default::default(),
        )?;
        let mut pool = ScenePagePool::new(*crate::streaming::settings::EMBEDDED);
        let mut cold = FrameGraph::new([16, 16]);
        let cold_frame = pool.begin_frame(&mut cold, &snap, std::slice::from_ref(&asset))?;
        assert!(cold.residency.roots.is_empty());
        let &(table, _) = cold_frame.asset_binding(&asset).unwrap();
        assert_eq!(
            cold.address_entries(table).unwrap()[0].resource,
            cold_frame.placeholder
        );
        pool.active.as_mut().unwrap().streamer.set_minimum(0, 1)?;
        let mut hot = FrameGraph::new([16, 16]);
        let hot_frame = pool.begin_frame(&mut hot, &snap, std::slice::from_ref(&asset))?;
        let &(table, _) = hot_frame.asset_binding(&asset).unwrap();
        let page = &hot.address_entries(table).unwrap()[0];
        assert!(hot.residency.roots.contains(&page.resource));
        assert_eq!(page.byte_offset, 16);
        Ok(())
    }

    #[test]
    fn shared_page_pool_retains_generation_and_resident_pages_across_budget_and_asset_switches()
    -> Result<()> {
        use crate::render::{Camera, MaterialPrograms};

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
            bytemuck::cast_slice::<Cluster, u8>(&[]),
            meta.clone(),
        )?;
        // Simulate a second map reopening the same `.clod`/`.pages` asset with a fresh Arc.
        let asset_a2 = VirtualPaging::open(
            path_a,
            bytemuck::cast_slice(&[Group::zeroed(); 2]),
            bytemuck::cast_slice::<Cluster, u8>(&[]),
            meta.clone(),
        )?;
        let asset_b = VirtualPaging::open(
            path_b,
            bytemuck::cast_slice(&[Group::zeroed(); 2]),
            bytemuck::cast_slice::<Cluster, u8>(&[]),
            meta,
        )?;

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
        fp.finish(&mut pool, &mut g, crate::render::ViewId::PRIMARY);
        let generation = pool.pool_generation().expect("pool initialized");

        // Pin unit 0 to level 1 and pump until the 64 KiB page upload is scheduled and completed.
        pool.active.as_mut().unwrap().streamer.set_minimum(0, 1)?;
        let start = Instant::now();
        loop {
            let mut g = FrameGraph::new([16, 16]);
            let fp = pool.begin_frame(&mut g, &snap1, std::slice::from_ref(&asset_a1))?;
            fp.finish(&mut pool, &mut g, crate::render::ViewId::PRIMARY);
            for (_, copy) in g.residency.upload_sources.values() {
                copy.submitted(1, 0, 1);
                copy.finish();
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
        let flags_a: Vec<_> = bytemuck::cast_slice::<u8, Group>(&groups_a.bytes)
            .iter()
            .map(|grp| grp.level & GROUP_RESIDENT != 0)
            .collect();
        fp2.finish(&mut pool, &mut g2, crate::render::ViewId::PRIMARY);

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
        // An unchanged visible catalog may span several cache intervals before it goes cold.
        let cache_frames = pool.active.as_ref().unwrap().cfg.cache_frames;
        for _ in 0..=cache_frames {
            pool.begin_frame(
                &mut FrameGraph::new([16, 16]),
                &snap2,
                std::slice::from_ref(&asset_a2),
            )?;
        }
        assert_eq!(
            pool.active.as_ref().unwrap().assets.len(),
            1,
            "the cold archive expired while its neighbor remained visible"
        );
        for _ in 0..cache_frames {
            pool.idle(crate::render::ViewId::PRIMARY);
        }
        assert_eq!(pool.pool_generation(), Some(generation));
        pool.idle(crate::render::ViewId::PRIMARY);
        assert!(
            pool.active.is_none(),
            "last visible archive outlived its cache deadline"
        );
        Ok(())
    }
}
