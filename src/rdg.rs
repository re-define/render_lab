//! Render dependency graph declaration and resource metadata builder.
mod compile;
mod liveness;
mod range_cache;
mod ranges;
pub(crate) mod rows;
mod schedule_cache;
mod spirv;
mod types;
mod validate;

pub(crate) use compile::ImageUsage;
pub use compile::Plan;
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

pub struct Graph {
    pub(crate) cluster_caches: BTreeMap<Resource, ClusterCache>,
    // Unlisted tables inherit the use of their binding. None exposes addresses without
    // touching pointees; Some(access) declares a different pointee access than the table read.
    address_overrides: BTreeMap<Resource, Option<Access>>,
    cluster_children: BTreeMap<Resource, Resource>,
    pub(crate) tables: BTreeMap<Resource, Rows>,
    pub(crate) asset_tables: BTreeMap<Resource, bool>,
    pub extent: [u32; 2],
    pub(crate) display_extent: Option<[u32; 2]>,
    pub(crate) local_buffers: BTreeSet<Resource>,
    /// Ordinary frame buffers whose private physical allocation may outlive their logical size.
    pub(crate) retained_capacity: BTreeSet<Resource>,
    /// A frame-local work buffer keeps its allocation by name and owner across retired frames.
    pub(crate) scratch_owners: BTreeMap<Resource, u64>,
    pub(crate) stream_roots: BTreeSet<Resource>,
    pub(crate) physical_pages: BTreeMap<Resource, Arc<crate::streaming::Lease>>,
    pub(crate) upload_sources:
        BTreeMap<Resource, (crate::streaming::Upload, Arc<crate::streaming::Lease>)>,
    pub(crate) page_copies: Vec<(usize, Arc<crate::streaming::CopyTicket>)>,
    pub(crate) stream_feedback: BTreeMap<Resource, crate::streaming::FeedbackSink>,
    pub(crate) resident_inputs: BTreeSet<Resource>,
    pub resources: Vec<(String, Storage)>,
    pub passes: Vec<Pass>,
    pub(crate) addresses: BTreeMap<Resource, Vec<AddressEntry>>,
    pub(crate) append_lists: BTreeSet<Resource>,
    pub(crate) histories: BTreeMap<Resource, u64>,
    extent_independent: BTreeSet<Resource>,
    external_effects: BTreeSet<usize>,
    subranges: ranges::Declarations,
}

impl Graph {
    pub fn output_extent(&self) -> [u32; 2] {
        self.display_extent.unwrap_or(self.extent)
    }

    pub fn root_resource(&self, resource: Resource) -> Resource {
        match self.resources.get(resource.0) {
            Some((_, Storage::ImageView { parent, .. })) => *parent,
            _ => resource,
        }
    }

    pub(crate) fn image_desc(&self, resource: Resource) -> Option<ImageDesc> {
        match &self.resources.get(resource.0)?.1 {
            Storage::ImageView { parent, range } => {
                let base = self.resources.get(parent.0)?.1.image(self.extent)?;
                Some(ImageDesc {
                    extent: base.mip_extent(range.base_mip),
                    format: base.format,
                    mip_levels: range.mip_count,
                    array_layers: range.layer_count,
                })
            }
            s => s.image(self.extent),
        }
    }

    pub fn new(extent: [u32; 2]) -> Self {
        Self {
            extent,
            address_overrides: Default::default(),
            cluster_children: Default::default(),
            cluster_caches: Default::default(),
            tables: Default::default(),
            asset_tables: Default::default(),
            display_extent: None,
            local_buffers: Default::default(),
            retained_capacity: Default::default(),
            scratch_owners: Default::default(),
            stream_roots: Default::default(),
            physical_pages: Default::default(),
            upload_sources: Default::default(),
            page_copies: vec![],
            stream_feedback: Default::default(),
            resident_inputs: Default::default(),
            resources: vec![],
            passes: vec![],
            histories: Default::default(),
            extent_independent: Default::default(),
            external_effects: Default::default(),
            subranges: Default::default(),
            append_lists: Default::default(),
            addresses: Default::default(),
        }
    }

    pub(crate) fn host_readable_buffer(&self, resource: Resource) -> bool {
        matches!(
            self.resources.get(resource.0),
            Some((_, Storage::Buffer { .. }))
        ) && !self.physical_pages.contains_key(&resource)
            && !self.upload_sources.contains_key(&resource)
            && !self.histories.contains_key(&resource)
            && !self.resident_inputs.contains(&resource)
            && !self.tables.contains_key(&resource)
            && !self.cluster_caches.contains_key(&resource)
            && !self.scratch_owners.contains_key(&resource)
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
        if let Storage::ImageView { parent, .. } = &storage {
            self.subranges.split.insert(*parent);
        }
        let r = Resource(self.resources.len());
        self.resources.push((name.into(), storage));
        r
    }

    pub fn image_view(
        &mut self,
        name: &str,
        parent: Resource,
        range: ImageRange,
    ) -> Result<Resource> {
        let root = self.root_resource(parent);
        let final_range = match self.resources.get(parent.0) {
            Some((_, Storage::ImageView { range: outer, .. })) => {
                ensure!(
                    range.mip_count > 0
                        && range.layer_count > 0
                        && range
                            .base_mip
                            .checked_add(range.mip_count)
                            .is_some_and(|end| end <= outer.mip_count)
                        && range
                            .base_layer
                            .checked_add(range.layer_count)
                            .is_some_and(|end| end <= outer.layer_count),
                    "nested image view exceeds parent view range"
                );
                ImageRange {
                    base_mip: outer.base_mip + range.base_mip,
                    mip_count: range.mip_count,
                    base_layer: outer.base_layer + range.base_layer,
                    layer_count: range.layer_count,
                }
            }
            _ => range,
        };
        let desc = self
            .resources
            .get(root.0)
            .and_then(|(_, s)| s.image(self.extent))
            .context("image_view parent must be an image")?;
        ensure!(
            desc.mip_levels > 0 && desc.mip_levels <= desc.max_mips() && desc.array_layers > 0,
            "invalid parent image mip or layer count"
        );
        ensure!(
            final_range.in_bounds(desc),
            "image view subresource range out of bounds"
        );
        Ok(self.resource(
            name,
            Storage::ImageView {
                parent: root,
                range: final_range,
            },
        ))
    }

    pub(crate) fn physical_page(&mut self, lease: Arc<crate::streaming::Lease>) -> Resource {
        if let Some((r, _)) = self
            .physical_pages
            .iter()
            .find(|(_, l)| Arc::ptr_eq(l, &lease))
        {
            return *r;
        }
        let r = self.resource(
            "Stream page",
            Storage::Buffer {
                bytes: crate::streaming::PAGE_BYTES,
                initial: Some(Arc::from([])),
            },
        );
        self.physical_pages.insert(r, lease);
        r
    }

    pub(crate) fn upload_page(
        &mut self,
        source: crate::streaming::Upload,
        page: Arc<crate::streaming::Lease>,
    ) -> Resource {
        let r = self.resource(
            "Stream upload",
            Storage::Buffer {
                bytes: source.bytes(),
                initial: Some(Arc::from([])),
            },
        );
        self.upload_sources.insert(r, (source, page));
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

    /// Allow a frame slot to keep a private allocation when the logical buffer shrinks.
    /// Bindings, initialization and host reads still use this frame's declared byte range.
    /// Contents do not become history. Dedicated resources such as histories, resident
    /// inputs, address tables and owner-scoped scratch cannot use this policy.
    pub fn retain_buffer_capacity(&mut self, buffer: Resource) {
        self.retained_capacity.insert(buffer);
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
        let r = self.input("Geometry addresses", vec![0; 8 * refs.len().max(1)]);
        self.prefer_local_buffer(r);
        self.addresses.insert(r, refs);
        r
    }

    /// This pass copies address values into native indirect records. Consumers declare the eventual accesses.
    pub(crate) fn build_addresses(&mut self, refs: Vec<Resource>) -> Resource {
        let table = self.address_table(refs);
        self.address_overrides.insert(table, None);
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
                        && let Some(mode) = self
                            .address_overrides
                            .get(&r)
                            .copied()
                            .unwrap_or(Some(access))
                    {
                        for entry in refs {
                            append(entry.resource, mode)?;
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
    pub(crate) fn geometry_history(&mut self, name: &str, key: u64, bytes: usize) -> Resource {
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
            | Op::CopyStreamPage { .. }
            | Op::HostRead(_)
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
            Op::Draw { .. } | Op::Present(..) | Op::Dlss(_) => Queue::Graphics,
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
