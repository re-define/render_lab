//! Render dependency graph declaration and resource metadata builder.
mod compile;
mod execution;
mod liveness;
mod ranges;
pub(crate) mod rows;
mod schedule_cache;
mod spirv;
mod types;
mod validate;

pub(crate) use compile::ImageUsage;
pub use compile::Plan;
pub use execution::*;
use rows::Rows;
pub(crate) use schedule_cache::Compiler;
pub use spirv::{RuntimeArrayLayout, ScalarKind, StageReflection, reflect_spirv};
pub use types::*;

use anyhow::{Context, Result, ensure};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub(crate) struct ClusterCache {
    pub output: Resource,
    pub parameters: Resource,
    pub sources: Vec<Arc<[u8]>>,
    pub force_rebuild: bool,
}

#[derive(Clone)]
pub(crate) struct AddressTable<T> {
    pub entries: Vec<T>,
    /// False for native commands that only copy addresses. The eventual consumer declares access.
    pub follow_pointees: bool,
}
impl<T> std::ops::Deref for AddressTable<T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

/// Consolidated per-resource boolean placement and residency flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceFlags {
    pub prefer_local: bool,
    pub resident_input: bool,
    pub append_list: bool,
    pub imported_buffer: bool,
    pub extent_independent: bool,
    pub is_asset_table: bool,
    pub allow_table_growth: bool,
}

/// Unified per-resource metadata stored 1:1 with `Graph::resources` (replacing 14 scattered maps/sets).
#[derive(Clone, Default)]
pub struct ResourceMeta {
    pub flags: ResourceFlags,
    /// Optional explicit structural slot key for physical recycling independent of debug labels.
    pub explicit_key: Option<u64>,
    /// Persistent history key if this resource survives across frames.
    pub history_key: Option<u64>,
    /// Stable owner for matching scratch/work resources when graph layout shifts.
    pub scratch_owner: Option<u64>,
    /// Destination imported buffer if this resource is a transfer-only staging source.
    pub upload_target: Option<Resource>,
    /// Associated CLAS child pool(s) for a cluster BLAS or instantiated cluster resource.
    pub cluster_children: [Option<Resource>; 2],
    pub(crate) table: Option<Rows>,
    pub(crate) addresses: Option<AddressTable<AddressEntry>>,
    pub(crate) cluster_cache: Option<ClusterCache>,
}

/// Compact sorted indices of special resource subsets so iteration is O(K) instead of O(N).
#[derive(Default)]
pub(crate) struct ResourceIndex {
    pub histories: Vec<Resource>,
    pub addresses: Vec<Resource>,
    pub cluster_caches: Vec<Resource>,
    pub cluster_children: Vec<(Resource, Resource)>,
    pub tables: Vec<Resource>,
    pub upload_sources: Vec<Resource>,
    pub imported_buffers: Vec<Resource>,
    pub resident_inputs: Vec<Resource>,
}

impl ResourceIndex {
    fn insert_sorted(list: &mut Vec<Resource>, r: Resource) {
        if let Err(pos) = list.binary_search(&r) {
            list.insert(pos, r);
        }
    }

    #[cfg(test)]
    fn truncate(&mut self, len: usize) {
        self.histories.retain(|r| r.0 < len);
        self.addresses.retain(|r| r.0 < len);
        self.cluster_caches.retain(|r| r.0 < len);
        self.cluster_children
            .retain(|(a, b)| a.0 < len && b.0 < len);
        self.tables.retain(|r| r.0 < len);
        self.upload_sources.retain(|r| r.0 < len);
        self.imported_buffers.retain(|r| r.0 < len);
        self.resident_inputs.retain(|r| r.0 < len);
    }
}

pub struct Graph {
    graph_id: u64,
    pub extent: [u32; 2],
    pub(crate) display_extent: Option<[u32; 2]>,
    pub resources: Vec<(String, Storage)>,
    pub(crate) resource_meta: Vec<ResourceMeta>,
    pub(crate) index: ResourceIndex,
    pub passes: Vec<Pass>,
    scope_stack: Vec<String>,
    validators: Vec<GraphValidator>,
    subranges: ranges::Declarations,
}

impl Graph {
    /// Monotonic identifier distinguishing this graph instance from any other built graph.
    pub fn id(&self) -> u64 {
        self.graph_id
    }

    /// Look up the unified metadata descriptor for `resource` in O(1).
    pub fn resource_meta(&self, resource: Resource) -> Option<&ResourceMeta> {
        self.resource_meta.get(resource.0)
    }

    /// Push a hierarchical debug/profiling scope onto the pass stack (e.g. an algorithm ID).
    pub fn begin_scope(&mut self, scope: impl Into<String>) {
        self.scope_stack.push(scope.into());
    }

    /// Pop the innermost hierarchical pass scope.
    pub fn end_scope(&mut self) {
        self.scope_stack.pop();
    }

    /// Register a domain-specific validation hook executed during `Graph::compile`.
    pub fn add_validator(&mut self, validator: GraphValidator) {
        self.validators.push(validator);
    }

    /// Attach explicit graphics pipeline state (formats, culling, blending, depth test) to a draw pass.
    pub fn set_pass_pipeline(&mut self, pass: usize, desc: GraphicsPipelineDesc) {
        if let Some(p) = self.passes.get_mut(pass) {
            p.pipeline_desc = Some(desc);
        }
    }

    pub fn output_extent(&self) -> [u32; 2] {
        self.display_extent.unwrap_or(self.extent)
    }

    pub(crate) fn image_desc(&self, resource: Resource) -> Option<ImageDesc> {
        self.resources.get(resource.0)?.1.image(self.extent)
    }

    pub fn new(extent: [u32; 2]) -> Self {
        Self {
            graph_id: NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed),
            extent,
            display_extent: None,
            resources: vec![],
            resource_meta: vec![],
            index: Default::default(),
            passes: vec![],
            scope_stack: vec![],
            validators: vec![],
            subranges: Default::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn history_key(&self, resource: Resource) -> Option<u64> {
        self.resource_meta.get(resource.0)?.history_key
    }

    pub(crate) fn is_resident_input(&self, resource: Resource) -> bool {
        self.resource_meta
            .get(resource.0)
            .is_some_and(|m| m.flags.resident_input)
    }

    pub(crate) fn set_scratch_owner(&mut self, resource: Resource, owner: u64) {
        if let Some(meta) = self.resource_meta.get_mut(resource.0) {
            meta.scratch_owner = Some(owner);
        }
    }

    pub(crate) fn set_cluster_cache(&mut self, resource: Resource, cache: ClusterCache) {
        if let Some(meta) = self.resource_meta.get_mut(resource.0) {
            meta.cluster_cache = Some(cache);
            ResourceIndex::insert_sorted(&mut self.index.cluster_caches, resource);
        }
    }

    #[cfg(test)]
    pub(crate) fn address_entries(&self, resource: Resource) -> Option<&[AddressEntry]> {
        self.resource_meta.get(resource.0)?.addresses.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn table_rows(&self, resource: Resource) -> Option<&Rows> {
        self.resource_meta.get(resource.0)?.table.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn truncate_resources(&mut self, len: usize) {
        self.resources.truncate(len);
        self.resource_meta.truncate(len);
        self.index.truncate(len);
    }

    pub(crate) fn host_readable_buffer(&self, resource: Resource) -> bool {
        matches!(
            self.resources.get(resource.0),
            Some((_, Storage::Buffer { .. }))
        ) && self.resource_meta.get(resource.0).is_some_and(|m| {
            !m.flags.imported_buffer
                && m.upload_target.is_none()
                && m.history_key.is_none()
                && !m.flags.resident_input
                && m.table.is_none()
                && m.cluster_cache.is_none()
                && m.scratch_owner.is_none()
        })
    }

    /// Each immutable page owns an independent GPU binding. An older submitted
    /// snapshot keeps its page identities when later tables grow or replace a row.
    pub(crate) fn paged_table(&mut self, name: &str, rows: &Rows) -> Resource {
        let pages = rows
            .pages()
            .iter()
            .map(|page| self.resident_input(name, page.clone()))
            .collect();
        self.address_table(pages)
    }

    pub(crate) fn table(&mut self, name: &str, rows: &Rows) -> Resource {
        let r = self.resource(
            name,
            Storage::Buffer {
                bytes: rows.bytes().max(16),
                initial: Some(Arc::from([])),
            },
        );
        self.resource_meta[r.0].table = Some(rows.clone());
        self.index.tables.push(r);
        self.prefer_local_buffer(r);
        r
    }

    pub(crate) fn asset_table(&mut self, name: &str, rows: &Rows, allow_growth: bool) -> Resource {
        let r = self.resource(
            name,
            Storage::Buffer {
                bytes: rows.bytes().max(4),
                initial: Some(Arc::from([])),
            },
        );
        let meta = &mut self.resource_meta[r.0];
        meta.table = Some(rows.clone());
        meta.flags.is_asset_table = true;
        meta.flags.allow_table_growth = allow_growth;
        self.index.tables.push(r);
        self.prefer_local_buffer(r);
        r
    }

    pub fn resource(&mut self, name: &str, storage: Storage) -> Resource {
        let r = Resource(self.resources.len());
        self.resources.push((name.into(), storage));
        self.resource_meta.push(ResourceMeta::default());
        r
    }

    /// Declare a logical resource with an explicit stable structural key for physical slot recycling.
    pub fn keyed_resource(&mut self, key: u64, name: &str, storage: Storage) -> Resource {
        let r = self.resource(name, storage);
        self.resource_meta[r.0].explicit_key = Some(key);
        r
    }

    pub(crate) fn imported_buffer(&mut self, name: &str, bytes: usize) -> Resource {
        let r = self.resource(
            name,
            Storage::Buffer {
                bytes,
                initial: Some(Arc::from([])),
            },
        );
        self.resource_meta[r.0].flags.imported_buffer = true;
        self.index.imported_buffers.push(r);
        r
    }

    pub(crate) fn upload_source(&mut self, dst: Resource, bytes: usize) -> Resource {
        let r = self.resource(
            "Stream upload",
            Storage::Buffer {
                bytes,
                initial: Some(Arc::from([])),
            },
        );
        self.resource_meta[r.0].upload_target = Some(dst);
        self.index.upload_sources.push(r);
        r
    }

    pub fn input(&mut self, name: &str, data: Vec<u8>) -> Resource {
        self.frame_input(name, data.into())
    }

    pub(crate) fn frame_input(&mut self, name: &str, data: Arc<[u8]>) -> Resource {
        self.resource(
            name,
            Storage::Buffer {
                bytes: data.len().max(16),
                initial: Some(data),
            },
        )
    }

    /// Allocate an uninitialized logical buffer and prefer mapped device-local memory.
    pub(crate) fn local_buffer(&mut self, name: &str, bytes: usize) -> Resource {
        let r = self.resource(
            name,
            Storage::Buffer {
                bytes,
                initial: None,
            },
        );
        self.prefer_local_buffer(r);
        r
    }

    /// Finalize an uninitialized table size after its consumers have registered frame-local rows.
    pub(crate) fn grow_local_buffer(&mut self, id: Resource, required: usize) {
        let Storage::Buffer {
            bytes,
            initial: None,
        } = &mut self.resources[id.0].1
        else {
            unreachable!("expected a frame-local table")
        };
        *bytes = (*bytes).max(required);
    }

    /// Only the declared byte range is visible to shaders. The contents start undefined each frame.
    pub(crate) fn scratch_buffer(&mut self, name: &str, owner: u64, bytes: usize) -> Resource {
        let r = self.local_buffer(name, bytes.max(16));
        self.resource_meta[r.0].scratch_owner = Some(owner);
        r
    }

    /// Prefer mapped device-local memory for buffers that receive many GPU accesses.
    pub(crate) fn prefer_local_buffer(&mut self, buffer: Resource) {
        if let Some(meta) = self.resource_meta.get_mut(buffer.0) {
            meta.flags.prefer_local = true;
        }
    }

    pub(crate) fn resident_input(&mut self, name: &str, data: Arc<[u8]>) -> Resource {
        let resource = self.frame_input(name, data);
        self.resource_meta[resource.0].flags.resident_input = true;
        self.index.resident_inputs.push(resource);
        resource
    }

    /// The first four words are reset each frame. A consumer may only read
    /// entries emitted by the producer up to the count in that header.
    pub fn append_list(&mut self, name: &str, payload_bytes: usize) -> Resource {
        let r = self.resource(
            name,
            Storage::Buffer {
                bytes: 16 + payload_bytes,
                initial: Some(vec![0; 16].into()),
            },
        );
        self.resource_meta[r.0].flags.append_list = true;
        r
    }

    pub fn address_table(&mut self, refs: Vec<Resource>) -> Resource {
        self.address_slice_table(refs.into_iter().map(AddressEntry::from).collect())
    }

    pub fn address_slice_table(&mut self, refs: Vec<AddressEntry>) -> Resource {
        let r = self.resource(
            "Geometry addresses",
            Storage::Buffer {
                bytes: 8 * refs.len().max(1),
                // RHI fills every entry after physical addresses are known.
                initial: Some(Arc::from([])),
            },
        );
        self.prefer_local_buffer(r);
        self.resource_meta[r.0].addresses = Some(AddressTable {
            entries: refs,
            follow_pointees: true,
        });
        self.index.addresses.push(r);
        r
    }

    /// This pass copies address values into native indirect records. Consumers declare the eventual accesses.
    pub(crate) fn build_addresses(&mut self, refs: Vec<Resource>) -> Resource {
        let table = self.address_table(refs);
        self.resource_meta[table.0]
            .addresses
            .as_mut()
            .unwrap()
            .follow_pointees = false;
        table
    }

    /// Expand nested address tables once in binding order. Marks are cleared only for
    /// touched handles; repeated page references do not allocate hash sets per pass.
    fn expanded_uses(&self) -> Result<Vec<Vec<(Resource, Access)>>> {
        let mut marks = vec![0_u64; self.resources.len()];
        self.passes
            .iter()
            .map(|pass| {
                let mut uses = pass.op.uses();
                for &(r, access) in &uses {
                    *marks.get_mut(r.0).context("unknown resource")? |= 1 << access as u32;
                }
                let mut index = 0;
                while index < uses.len() {
                    let (r, access) = uses[index];
                    index += 1;
                    let mut append = |resource: Resource, mode: Access| -> Result<()> {
                        let bit = 1 << mode as u32;
                        let seen = marks.get_mut(resource.0).context("unknown resource")?;
                        if *seen & bit == 0 {
                            *seen |= bit;
                            uses.push((resource, mode));
                        }
                        Ok(())
                    };
                    if let Some(meta) = self.resource_meta.get(r.0) {
                        if access == Access::RayAcceleration {
                            for child in meta.cluster_children.into_iter().flatten() {
                                append(child, access)?;
                            }
                        }
                        if let Some(refs) = &meta.addresses
                            && refs.follow_pointees
                        {
                            for entry in &refs.entries {
                                append(entry.resource, access)?;
                            }
                        }
                    }
                }
                for &(r, _) in &uses {
                    marks[r.0] = 0;
                }
                Ok(uses)
            })
            .collect()
    }

    /// Particle and geometry state survives viewport resolution changes.
    pub fn geometry_history(&mut self, name: &str, key: u64, bytes: usize) -> Resource {
        let r = self.history_buffer(name, key, bytes);
        self.resource_meta[r.0].flags.extent_independent = true;
        r
    }

    pub(crate) fn history_extent(&self, r: Resource) -> [u32; 2] {
        if self
            .resource_meta
            .get(r.0)
            .is_some_and(|m| m.flags.extent_independent)
        {
            [0; 2]
        } else {
            self.extent
        }
    }

    pub fn history_buffer(&mut self, name: &str, key: u64, bytes: usize) -> Resource {
        let r = self.resource(
            name,
            Storage::Buffer {
                bytes,
                initial: None,
            },
        );
        self.prefer_local_buffer(r);
        self.resource_meta[r.0].history_key = Some(key);
        self.index.histories.push(r);
        r
    }

    pub fn pass(&mut self, name: &str, op: Op) -> usize {
        let phase = match &op {
            Op::Draw { .. } => PassPhase::Raster,
            Op::Compute { .. } | Op::ComputeIndirect { .. } => PassPhase::Compute,
            Op::BuildClusters { .. }
            | Op::InstantiateClusters { .. }
            | Op::MoveClusters { .. }
            | Op::BuildClusterBottom { .. }
            | Op::BuildBlas { .. }
            | Op::BuildTlas { .. }
            | Op::RayQuery { .. }
            | Op::TraceRays { .. } => PassPhase::RayTracing,
            Op::Counters { .. } => PassPhase::Counters,
            Op::Present(_) => PassPhase::Present,
            Op::Dlss(_) => PassPhase::Post,
            Op::UploadAtlas { .. }
            | Op::CopyImportedBuffers { .. }
            | Op::HostRead(_)
            | Op::ExportBuffer(_)
            | Op::WritePixels { .. }
            | Op::ReadPixels { .. } => PassPhase::Transfer,
        };
        self.pass_in(phase, name, op)
    }

    pub fn pass_in(&mut self, phase: PassPhase, name: &str, op: Op) -> usize {
        let i = self.passes.len();
        let cluster_deps = match op {
            Op::BuildClusterBottom {
                output,
                clusters,
                extra_clusters,
                ..
            } => Some((output, [Some(clusters), extra_clusters])),
            Op::InstantiateClusters {
                output, templates, ..
            } => Some((output, [Some(templates), None])),
            _ => None,
        };
        if let Some((output, children)) = cluster_deps
            && let Some(meta) = self.resource_meta.get_mut(output.0)
        {
            meta.cluster_children = children;
            self.index.cluster_children.retain(|(k, _)| *k != output);
            for child in children.into_iter().flatten() {
                let pos = self
                    .index
                    .cluster_children
                    .partition_point(|&(k, c)| (k, c) < (output, child));
                self.index.cluster_children.insert(pos, (output, child));
            }
        }
        let queue = match &op {
            Op::Draw { .. } | Op::Present(..) | Op::ExportBuffer(_) | Op::Dlss(_) => {
                Queue::Graphics
            }
            Op::Compute { .. }
            | Op::ComputeIndirect { .. }
            | Op::Counters { .. }
            | Op::BuildClusters { .. }
            | Op::InstantiateClusters { .. }
            | Op::MoveClusters { .. }
            | Op::BuildClusterBottom { .. }
            | Op::BuildBlas { .. }
            | Op::BuildTlas { .. }
            | Op::RayQuery { .. }
            | Op::TraceRays { .. } => Queue::Compute,
            _ => Queue::Transfer,
        };
        self.passes.push(Pass {
            phase,
            queue,
            name: name.into(),
            scope: self.scope_stack.clone(),
            pipeline_desc: None,
            op,
            after: vec![],
        });
        i
    }
}
