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
];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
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
        Self {
            requests: 64,
            upload_pages: 32,
            in_flight: 64,
            pool_pages: 512,
            cache_frames: 24,
        }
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

/// Binds a `WorldIndex` regional prototype tag (`u64`) directly to a `ClusterLod` mesh & material entity.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RegionClusterBinding {
    pub tag: u64,
    pub mesh: Id,
    pub material: Id,
}

/// Serializable manifest stored inside `.clod` v2 files so `archive::load` can bind `.pages` + `.index`
/// without rebuilding any geometry on the CPU.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct PagingMeta {
    pub unit_page_counts: Vec<u32>,
    pub group_local_unit: Vec<Option<u32>>,
    pub group_parents: Vec<Vec<u32>>,
}

type GroupVariantMap = BTreeMap<(u32, Vec<bool>), Arc<[u8]>>;
pub(super) type VirtualizedStreams = (Streams, Option<(Arc<VirtualPaging>, PagingMeta)>);

pub(crate) struct VirtualPaging {
    pub path: PathBuf,
    pub package: Arc<Package>,
    pub meta: PagingMeta,
    pub total_pages: u32,
    base_groups: Vec<Group>,
    group_variants: Mutex<GroupVariantMap>,
}

impl VirtualPaging {
    pub fn open(path: PathBuf, base_groups: &[u8], meta: PagingMeta) -> Result<Arc<Self>> {
        let package = Arc::new(Package::open(&path)?);
        ensure!(
            package.parts.len() == meta.unit_page_counts.len(),
            "virtual cluster package unit count mismatch in {}",
            path.display()
        );
        let groups: Vec<Group> = bytemuck::cast_slice(base_groups).to_vec();
        ensure!(
            groups.len() == meta.group_local_unit.len() && groups.len() == meta.group_parents.len(),
            "virtual cluster group table mismatch in {}",
            path.display()
        );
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

    /// Resolve upward-closed `GROUP_RESIDENT` flags and global `Streamer` unit IDs for every DAG group.
    /// Cached by `(global_unit_base, unit_loaded)` so steady-state frames perform zero allocations or uploads.
    pub fn groups_buffer(&self, global_unit_base: u32, unit_loaded: &[bool]) -> Arc<[u8]> {
        let key = (global_unit_base, unit_loaded.to_vec());
        if let Some(existing) = self.group_variants.lock().unwrap().get(&key) {
            return existing.clone();
        }
        let n = self.base_groups.len();
        let mut effective = vec![false; n];
        // DAG groups are topologically ordered fine-to-coarse (`child < owner`), so reverse iteration
        // visits every coarse parent before all finer groups it refines into.
        for g in (0..n).rev() {
            let raw_ok = self.meta.group_local_unit[g].is_none_or(|lu| unit_loaded[lu as usize]);
            let parents_ok = self.meta.group_parents[g]
                .iter()
                .all(|&p| effective[p as usize]);
            effective[g] = raw_ok && parents_ok;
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
        self.group_variants
            .lock()
            .unwrap()
            .insert(key, bytes.clone());
        bytes
    }
}

/// Scene-wide GPU 64 KiB page pool shared across all virtual-paged `ClusterLod` assets.
pub(crate) struct ScenePagePool {
    placeholder: Arc<[u8]>,
    active: Option<ActivePool>,
}

impl Default for ScenePagePool {
    fn default() -> Self {
        Self {
            placeholder: Arc::from([0u8; 16]),
            active: None,
        }
    }
}

struct ActivePool {
    paths: Vec<PathBuf>,
    cfg: StreamBudgetConfig,
    streamer: Streamer,
    unit_bases: BTreeMap<PathBuf, u32>,
}

pub(crate) struct FramePaging {
    pub feedback: Resource,
    pub placeholder: Resource,
    asset_tables: BTreeMap<PathBuf, (Resource, Arc<[u8]>)>,
    active_streamer: bool,
    stats_words: [u32; 5],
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
        if paged_assets.is_empty() {
            self.active = None;
            let dummy_feedback = g.input("Empty stream feedback", vec![0u8; 16]);
            return Ok(FramePaging {
                feedback: dummy_feedback,
                placeholder,
                asset_tables: BTreeMap::new(),
                active_streamer: false,
                stats_words: [0; 5],
            });
        }

        let mut dedup: BTreeMap<PathBuf, Arc<VirtualPaging>> = BTreeMap::new();
        for p in paged_assets {
            dedup.entry(p.path.clone()).or_insert_with(|| p.clone());
        }
        let paths: Vec<PathBuf> = dedup.keys().cloned().collect();
        let cfg = s
            .scene
            .setting(STREAM_BUDGET_SETTING)
            .map(|v| serde_json::from_value::<StreamBudgetConfig>(v.clone()))
            .transpose()?
            .unwrap_or_default();

        let rebuild = self.active.as_ref().is_none_or(|a| {
            a.paths != paths
                || a.cfg.pool_pages != cfg.pool_pages
                || a.cfg.upload_pages != cfg.upload_pages
                || a.cfg.requests != cfg.requests
                || a.cfg.in_flight != cfg.in_flight
                || a.cfg.cache_frames != cfg.cache_frames
        });

        if rebuild {
            let mut packages = Vec::with_capacity(dedup.len());
            let mut unit_bases = BTreeMap::new();
            let mut cursor = 0u32;
            for (path, vp) in &dedup {
                unit_bases.insert(path.clone(), cursor);
                cursor = cursor
                    .checked_add(u32::try_from(vp.num_units())?)
                    .context("virtual cluster unit overflow")?;
                // Clone root Arcs freshly so RHI can retire any prior pool cleanly.
                let cloned_parts = vp
                    .package
                    .parts
                    .iter()
                    .cloned()
                    .map(|mut p| {
                        p.root = Arc::from(p.root.as_ref());
                        p
                    })
                    .collect();
                packages.push(Package {
                    path: path.clone(),
                    parts: cloned_parts,
                });
            }
            let mut streamer = Streamer::from_packages(packages, cfg.into())?;
            streamer.set_cache_frames(cfg.cache_frames);
            self.active = Some(ActivePool {
                paths,
                cfg,
                streamer,
                unit_bases,
            });
        }

        let active = self.active.as_mut().unwrap();
        let view = active
            .streamer
            .bind_view(g, s.stream_adapter, !s.secondary_view)?;
        let feedback = active.streamer.request_buffer(g);

        let mut resident_units = 0u32;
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
            let groups_bytes = vp.groups_buffer(base, &loaded);
            asset_tables.insert(path.clone(), (page_table, groups_bytes));
        }

        let stats_words = [
            resident_units,
            view.uploads as u32,
            view.stats.reads as u32,
            view.stats.rereads as u32,
            view.stats.deferred_units as u32,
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
    upsert_setting(
        world,
        "Cluster LOD stream budget",
        STREAM_BUDGET_SETTING,
        serde_json::to_value(budget)?,
    );
    Ok(())
}
