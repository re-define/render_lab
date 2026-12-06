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
pub(crate) use spirv::validate_material_spirv;
pub use types::*;

use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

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
pub struct Graph {
    pub(crate) cluster_caches: BTreeMap<Resource, ClusterCache>,
    cluster_children: BTreeMap<Resource, Resource>,
    pub(crate) tables: BTreeMap<Resource, Rows>,
    pub(crate) asset_tables: BTreeMap<Resource, bool>,
    pub extent: [u32; 2],
    pub(crate) display_extent: Option<[u32; 2]>,
    pub(crate) local_buffers: BTreeSet<Resource>,
    /// Stable owner for matching work resources when a graph changes layout.
    pub(crate) scratch_owners: BTreeMap<Resource, u64>,
    /// Optional explicit structural slot keys for physical resource recycling independent of debug labels.
    pub(crate) resource_keys: BTreeMap<Resource, u64>,
    // Imported buffers can only be initialized from their designated transfer source.
    imported_buffers: BTreeSet<Resource>,
    upload_targets: BTreeMap<Resource, Resource>,
    pub(crate) resident_inputs: BTreeSet<Resource>,
    pub resources: Vec<(String, Storage)>,
    pub passes: Vec<Pass>,
    pub(crate) addresses: BTreeMap<Resource, AddressTable<AddressEntry>>,
    pub(crate) append_lists: BTreeSet<Resource>,
    pub(crate) histories: BTreeMap<Resource, u64>,
    extent_independent: BTreeSet<Resource>,
    subranges: ranges::Declarations,
}

impl Graph {
    pub fn output_extent(&self) -> [u32; 2] {
        self.display_extent.unwrap_or(self.extent)
    }

    pub(crate) fn image_desc(&self, resource: Resource) -> Option<ImageDesc> {
        self.resources.get(resource.0)?.1.image(self.extent)
    }

    pub fn new(extent: [u32; 2]) -> Self {
        Self {
            extent,
            cluster_children: Default::default(),
            cluster_caches: Default::default(),
            tables: Default::default(),
            asset_tables: Default::default(),
            display_extent: None,
            local_buffers: Default::default(),
            scratch_owners: Default::default(),
            resource_keys: Default::default(),
            imported_buffers: Default::default(),
            upload_targets: Default::default(),
            resident_inputs: Default::default(),
            resources: vec![],
            passes: vec![],
            histories: Default::default(),
            extent_independent: Default::default(),
            subranges: Default::default(),
            append_lists: Default::default(),
            addresses: Default::default(),
        }
    }

    pub(crate) fn host_readable_buffer(&self, resource: Resource) -> bool {
        matches!(
            self.resources.get(resource.0),
            Some((_, Storage::Buffer { .. }))
        ) && !self.imported_buffers.contains(&resource)
            && !self.upload_targets.contains_key(&resource)
            && !self.histories.contains_key(&resource)
            && !self.resident_inputs.contains(&resource)
            && !self.tables.contains_key(&resource)
            && !self.cluster_caches.contains_key(&resource)
            && !self.scratch_owners.contains_key(&resource)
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
        self.tables.insert(r, rows.clone());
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
        self.tables.insert(r, rows.clone());
        self.asset_tables.insert(r, allow_growth);
        self.prefer_local_buffer(r);
        r
    }

    pub fn resource(&mut self, name: &str, storage: Storage) -> Resource {
        let r = Resource(self.resources.len());
        self.resources.push((name.into(), storage));
        r
    }

    /// Declare a logical resource with an explicit stable structural key for physical slot recycling.
    pub fn keyed_resource(&mut self, key: u64, name: &str, storage: Storage) -> Resource {
        let r = self.resource(name, storage);
        self.resource_keys.insert(r, key);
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
        self.imported_buffers.insert(r);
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
        self.upload_targets.insert(r, dst);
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
        self.scratch_owners.insert(r, owner);
        r
    }

    /// Prefer mapped device-local memory for buffers that receive many GPU accesses.
    pub(crate) fn prefer_local_buffer(&mut self, buffer: Resource) {
        self.local_buffers.insert(buffer);
    }

    pub(crate) fn resident_input(&mut self, name: &str, data: Arc<[u8]>) -> Resource {
        let resource = self.frame_input(name, data);
        self.resident_inputs.insert(resource);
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
        self.append_lists.insert(r);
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
        self.addresses.insert(
            r,
            AddressTable {
                entries: refs,
                follow_pointees: true,
            },
        );
        r
    }

    /// This pass copies address values into native indirect records. Consumers declare the eventual accesses.
    pub(crate) fn build_addresses(&mut self, refs: Vec<Resource>) -> Resource {
        let table = self.address_table(refs);
        self.addresses.get_mut(&table).unwrap().follow_pointees = false;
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
                    if access == Access::RayAcceleration
                        && let Some(&child) = self.cluster_children.get(&r)
                    {
                        append(child, access)?;
                    }
                    if let Some(refs) = self.addresses.get(&r)
                        && refs.follow_pointees
                    {
                        for entry in &refs.entries {
                            append(entry.resource, access)?;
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
        self.extent_independent.insert(r);
        r
    }

    pub(crate) fn history_extent(&self, r: Resource) -> [u32; 2] {
        if self.extent_independent.contains(&r) {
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
        self.histories.insert(r, key);
        r
    }

    pub fn pass(&mut self, name: &str, op: Op) -> usize {
        let phase = match &op {
            Op::Draw { .. } => PassPhase::Raster,
            Op::Compute { .. } | Op::ComputeIndirect { .. } => PassPhase::Compute,
            Op::BuildClusters { .. }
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
        if let Op::BuildClusterBottom {
            output, clusters, ..
        } = op
        {
            self.cluster_children.insert(output, clusters);
        }
        let queue = match &op {
            Op::Draw { .. } | Op::Present(..) | Op::ExportBuffer(_) | Op::Dlss(_) => {
                Queue::Graphics
            }
            Op::Compute { .. }
            | Op::ComputeIndirect { .. }
            | Op::Counters { .. }
            | Op::BuildClusters { .. }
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
            op,
            after: vec![],
        });
        i
    }
}
