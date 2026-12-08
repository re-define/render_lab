//! Physical allocations owned by one timeline-retired frame slot.
use super::*;
use std::hash::{DefaultHasher, Hash, Hasher};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum StorageKind {
    Buffer {
        prefer_local: bool,
        is_table: bool,
        is_resident: bool,
        is_address_table: bool,
        is_append_list: bool,
    },
    Color,
    Depth,
    Image(ImageFormat),
    Acceleration(u8),
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum ResourceIdentity {
    Explicit(u64),
    History(u64),
    Scratch(u64),
    ClusterCache(u64),
    Structural {
        storage: StorageKind,
        role_hash: u64,
    },
}

/// Typed, allocation-free structural key used to recycle physical slot bindings across frames
/// independent of human-readable debug labels or pass insertion index shifts.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct SlotKey {
    identity: ResourceIdentity,
    occurrence: usize,
}

fn hash_slice_ptr(slice: &'static [u8], h: &mut DefaultHasher) {
    (slice.as_ptr() as usize, slice.len()).hash(h);
}

fn shader_fingerprint(shader: Shader) -> u64 {
    let mut h = DefaultHasher::new();
    match shader {
        Shader::Compute(s) => {
            1u8.hash(&mut h);
            hash_slice_ptr(s, &mut h);
        }
        Shader::Mesh(m, f) => {
            2u8.hash(&mut h);
            hash_slice_ptr(m, &mut h);
            hash_slice_ptr(f, &mut h);
        }
        Shader::VertexFragment(v, f) => {
            6u8.hash(&mut h);
            hash_slice_ptr(v, &mut h);
            hash_slice_ptr(f, &mut h);
        }
        Shader::TaskMesh(t, m, f) => {
            7u8.hash(&mut h);
            hash_slice_ptr(t, &mut h);
            hash_slice_ptr(m, &mut h);
            hash_slice_ptr(f, &mut h);
        }
        Shader::ClusterShadows(g, m, a) => {
            3u8.hash(&mut h);
            hash_slice_ptr(g, &mut h);
            hash_slice_ptr(m, &mut h);
            hash_slice_ptr(a, &mut h);
        }
        Shader::ClusterRays(g, m, a, c) => {
            4u8.hash(&mut h);
            hash_slice_ptr(g, &mut h);
            hash_slice_ptr(m, &mut h);
            hash_slice_ptr(a, &mut h);
            hash_slice_ptr(c, &mut h);
        }
        Shader::RayTracing(g, m, c) => {
            5u8.hash(&mut h);
            hash_slice_ptr(g, &mut h);
            hash_slice_ptr(m, &mut h);
            hash_slice_ptr(c, &mut h);
        }
    }
    h.finish()
}

fn storage_kind(graph: &Graph, resource: Resource, storage: &Storage) -> StorageKind {
    match storage {
        Storage::Buffer { .. } => {
            let meta = &graph.resource_meta[resource.0];
            StorageKind::Buffer {
                prefer_local: meta.flags.prefer_local,
                is_table: meta.table.is_some(),
                is_resident: meta.flags.resident_input,
                is_address_table: meta.addresses.is_some(),
                is_append_list: meta.flags.append_list,
            }
        }
        Storage::Color => StorageKind::Color,
        Storage::Depth => StorageKind::Depth,
        Storage::Image(desc) => StorageKind::Image(desc.format),
        Storage::Acceleration(shape) => StorageKind::Acceleration(match shape {
            AccelerationShape::Triangles { .. } => 0,
            AccelerationShape::Instances { .. } => 1,
            AccelerationShape::TriangleClusters { .. } => 2,
            AccelerationShape::ClusterBottom { .. } => 3,
            AccelerationShape::TriangleClusterTemplates { .. } => 4,
            AccelerationShape::InstantiatedClusters { .. } => 5,
            AccelerationShape::PartitionedInstances { .. } => 6,
        }),
    }
}

type RoleBinding = Option<(u64, u32)>;
type ResourceRoles = (RoleBinding, RoleBinding);

/// Compute structural producer/consumer role hashes for every resource without inspecting debug strings.
fn compute_identities(graph: &Graph) -> Vec<ResourceIdentity> {
    let count = graph.resources.len();
    // (first_write_fp, first_read_fp) per logical resource.
    let mut roles: Vec<ResourceRoles> = vec![(None, None); count];
    let record = |roles: &mut [ResourceRoles], r: Resource, writes: bool, op_fp: u64, slot: u32| {
        if let Some(entry) = roles.get_mut(r.0) {
            if writes {
                entry.0.get_or_insert((op_fp, slot));
            } else {
                entry.1.get_or_insert((op_fp, slot));
            }
        }
    };

    for pass in &graph.passes {
        match &pass.op {
            Op::Draw {
                program,
                color,
                depth,
                count,
                ..
            } => {
                let fp = shader_fingerprint(program.shader);
                record(&mut roles, *color, true, fp, u32::MAX - 1);
                record(&mut roles, *depth, true, fp, u32::MAX - 2);
                if let DrawCount::MeshIndirect { args, .. } = count {
                    record(&mut roles, *args, false, fp, u32::MAX - 3);
                }
                for (slot, &(r, access)) in program.bindings.iter().enumerate() {
                    record(&mut roles, r, access.writes(), fp, slot as u32);
                }
            }
            Op::Compute { program, .. } => {
                let fp = shader_fingerprint(program.shader);
                for (slot, &(r, access)) in program.bindings.iter().enumerate() {
                    record(&mut roles, r, access.writes(), fp, slot as u32);
                }
            }
            Op::ComputeIndirect { program, args, .. } => {
                let fp = shader_fingerprint(program.shader);
                record(&mut roles, *args, false, fp, u32::MAX - 1);
                for (slot, &(r, access)) in program.bindings.iter().enumerate() {
                    record(&mut roles, r, access.writes(), fp, slot as u32);
                }
            }
            Op::RayQuery {
                program,
                tlas,
                blases,
                ..
            }
            | Op::TraceRays {
                program,
                tlas,
                blases,
                ..
            } => {
                let fp = shader_fingerprint(program.shader);
                record(&mut roles, *tlas, false, fp, u32::MAX - 1);
                for &b in blases {
                    record(&mut roles, b, false, fp, u32::MAX - 2);
                }
                for (slot, &(r, access)) in program.bindings.iter().enumerate() {
                    record(&mut roles, r, access.writes(), fp, slot as u32);
                }
            }
            Op::UploadAtlas { image, spans, .. } => {
                const OP_UPLOAD_ATLAS: u64 = 0xA71A_5001;
                record(&mut roles, *image, true, OP_UPLOAD_ATLAS, 0);
                for span in spans.iter() {
                    record(&mut roles, span.source, false, OP_UPLOAD_ATLAS, 1);
                }
            }
            Op::CopyImportedBuffers { copies } => {
                const OP_COPY_IMPORTED: u64 = 0xC091_5002;
                for copy in copies {
                    record(&mut roles, copy.src, false, OP_COPY_IMPORTED, 0);
                    record(&mut roles, copy.dst, true, OP_COPY_IMPORTED, 1);
                }
            }
            Op::ReadPixels { image, buffer } => {
                const OP_READ_PIXELS: u64 = 0x5EAD_5003;
                record(&mut roles, *image, false, OP_READ_PIXELS, 0);
                record(&mut roles, *buffer, true, OP_READ_PIXELS, 1);
            }
            Op::WritePixels { buffer, image } => {
                const OP_WRITE_PIXELS: u64 = 0x4517_5004;
                record(&mut roles, *buffer, false, OP_WRITE_PIXELS, 0);
                record(&mut roles, *image, true, OP_WRITE_PIXELS, 1);
            }
            Op::Dlss(d) => {
                const OP_DLSS: u64 = 0xD155_5005;
                record(&mut roles, d.color, false, OP_DLSS, 0);
                record(&mut roles, d.depth, false, OP_DLSS, 1);
                record(&mut roles, d.motion, false, OP_DLSS, 2);
                record(&mut roles, d.bias_mask, false, OP_DLSS, 3);
                record(&mut roles, d.output, true, OP_DLSS, 4);
            }
            Op::BuildClusters {
                records,
                count,
                vertices,
                indices,
                addresses,
                output,
                ..
            } => {
                const OP_CLUSTERS: u64 = 0xC105_5006;
                record(&mut roles, *records, false, OP_CLUSTERS, 0);
                record(&mut roles, *count, false, OP_CLUSTERS, 1);
                record(&mut roles, *vertices, false, OP_CLUSTERS, 2);
                record(&mut roles, *indices, false, OP_CLUSTERS, 3);
                record(&mut roles, *addresses, false, OP_CLUSTERS, 4);
                record(&mut roles, *output, true, OP_CLUSTERS, 5);
            }
            Op::InstantiateClusters {
                records,
                count,
                vertices,
                templates,
                addresses,
                output,
                ..
            } => {
                const OP_INST_CLUSTERS: u64 = 0xC105_5010;
                record(&mut roles, *records, false, OP_INST_CLUSTERS, 0);
                record(&mut roles, *count, false, OP_INST_CLUSTERS, 1);
                record(&mut roles, *vertices, false, OP_INST_CLUSTERS, 2);
                record(&mut roles, *templates, false, OP_INST_CLUSTERS, 3);
                record(&mut roles, *addresses, false, OP_INST_CLUSTERS, 4);
                record(&mut roles, *output, true, OP_INST_CLUSTERS, 5);
            }
            Op::MoveClusters {
                records,
                count,
                src,
                addresses,
                output,
                ..
            } => {
                const OP_MOVE_CLUSTERS: u64 = 0xC105_5011;
                record(&mut roles, *records, false, OP_MOVE_CLUSTERS, 0);
                record(&mut roles, *count, false, OP_MOVE_CLUSTERS, 1);
                record(&mut roles, *src, false, OP_MOVE_CLUSTERS, 2);
                record(&mut roles, *addresses, false, OP_MOVE_CLUSTERS, 3);
                record(&mut roles, *output, true, OP_MOVE_CLUSTERS, 4);
            }
            Op::BuildClusterBottom {
                record: rec,
                count,
                addresses,
                clusters,
                extra_clusters,
                output,
            } => {
                const OP_CLUSTER_BOTTOM: u64 = 0xC10B_5007;
                record(&mut roles, *rec, false, OP_CLUSTER_BOTTOM, 0);
                record(&mut roles, *addresses, false, OP_CLUSTER_BOTTOM, 1);
                record(&mut roles, *clusters, false, OP_CLUSTER_BOTTOM, 2);
                record(&mut roles, *output, true, OP_CLUSTER_BOTTOM, 3);
                if let Some(c) = count {
                    record(&mut roles, *c, false, OP_CLUSTER_BOTTOM, 4);
                }
                if let Some(extra) = extra_clusters {
                    record(&mut roles, *extra, false, OP_CLUSTER_BOTTOM, 5);
                }
            }
            Op::BuildBlas { builds } => {
                const OP_BLAS: u64 = 0xB1A5_5008;
                for b in builds {
                    record(&mut roles, b.vertices, false, OP_BLAS, 0);
                    record(&mut roles, b.indices, false, OP_BLAS, 1);
                    record(&mut roles, b.topology, false, OP_BLAS, 2);
                    record(&mut roles, b.output, true, OP_BLAS, 3);
                }
            }
            Op::BuildTlas { instances, output } => {
                const OP_TLAS: u64 = 0x71A5_5009;
                for inst in instances {
                    record(&mut roles, inst.blas, false, OP_TLAS, 0);
                }
                record(&mut roles, *output, true, OP_TLAS, 1);
            }
            Op::HostRead(r) => {
                const OP_HOST_READ: u64 = 0x4057_500A;
                record(&mut roles, *r, false, OP_HOST_READ, 0);
            }
            Op::ExportBuffer(r) => {
                const OP_EXPORT: u64 = 0xE790_500B;
                record(&mut roles, *r, false, OP_EXPORT, 0);
            }
            Op::Present(r) => {
                const OP_PRESENT: u64 = 0x95E5_500C;
                record(&mut roles, *r, false, OP_PRESENT, 0);
            }
            Op::Counters { buffer, first, .. } => {
                const OP_COUNTERS: u64 = 0xC007_500D;
                record(&mut roles, *buffer, false, OP_COUNTERS, *first as u32);
            }
        }
    }

    graph
        .resources
        .iter()
        .enumerate()
        .map(|(i, (_, storage))| {
            let r = Resource(i);
            let meta = &graph.resource_meta[i];
            if let Some(key) = meta.explicit_key {
                return ResourceIdentity::Explicit(key);
            }
            if let Some(key) = meta.history_key {
                return ResourceIdentity::History(key);
            }
            if let Some(owner) = meta.scratch_owner {
                return ResourceIdentity::Scratch(owner);
            }
            if let Some(cache) = meta.cluster_cache.as_ref() {
                let mut h = DefaultHasher::new();
                storage_kind(graph, cache.output, &graph.resources[cache.output.0].1).hash(&mut h);
                for src in &cache.sources {
                    (src.as_ptr() as usize, src.len()).hash(&mut h);
                }
                return ResourceIdentity::ClusterCache(h.finish());
            }
            let kind = storage_kind(graph, r, storage);
            let mut h = DefaultHasher::new();
            roles[i].hash(&mut h);
            ResourceIdentity::Structural {
                storage: kind,
                role_hash: h.finish(),
            }
        })
        .collect()
}

pub(super) struct FrameSlot {
    gpu: Arc<Gpu>,
    // Drop command buffers before releasing the descriptor heap address.
    pub recorders: Vec<Recorder>,
    recorder_pool: [Vec<Recorder>; 3],
    pub heap: Heap,
    pub query_pool: vk::QueryPool,
    query_capacity: u32,
    pub resources: Vec<Physical>,
    /// Compact descriptor heap index for primary (buffer / sampled image) bindings of each resource,
    /// or `u32::MAX` when the resource is never bound in a shader descriptor.
    pub descriptor_slots: Vec<u32>,
    /// Compact descriptor heap index for `STORAGE_IMAGE` bindings of each resource,
    /// or `u32::MAX` when the resource is never bound as a storage image.
    pub storage_slots: Vec<u32>,
    /// Pooled per-frame-slot device-local scratch buffer shared by all dynamic BLAS/TLAS builds.
    pub as_scratch: Option<Buffer>,
    /// Assigned device scratch address per dynamic acceleration resource in this frame.
    pub as_scratch_addrs: HashMap<usize, u64>,
    pub image_arenas: Vec<Arc<device::ImageArena>>,
    pub address_scratch: Vec<u64>,
    layout: Vec<SlotKey>,
}

impl FrameSlot {
    pub fn new(g: &Arc<Gpu>, index: usize) -> Result<Self> {
        Ok(Self {
            gpu: g.clone(),
            heap: Heap::new(g, 16, index)?,
            query_pool: vk::QueryPool::null(),
            query_capacity: 0,
            resources: Vec::new(),
            descriptor_slots: Vec::new(),
            storage_slots: Vec::new(),
            as_scratch: None,
            as_scratch_addrs: HashMap::new(),
            image_arenas: Vec::new(),
            recorders: Vec::new(),
            recorder_pool: Default::default(),
            address_scratch: Vec::new(),
            layout: Vec::new(),
        })
    }

    /// Assign one command buffer recorder per recording chunk from the matching queue family pool.
    pub fn acquire_recorders(&mut self, chunk_queues: &[usize]) -> Result<()> {
        for rec in self.recorders.drain(..) {
            self.recorder_pool[rec.physical_queue].push(rec);
        }
        self.recorders.reserve(chunk_queues.len());
        for &q in chunk_queues {
            let rec = match self.recorder_pool[q].pop() {
                Some(existing) => existing,
                None => Recorder::new_for_queue(&self.gpu, q)?,
            };
            self.recorders.push(rec);
        }
        Ok(())
    }

    pub fn prepare_queries(&mut self, steps: usize) -> Result<vk::QueryPool> {
        let needed = u32::try_from(steps.saturating_mul(2))?;
        if needed > self.query_capacity {
            let capacity = needed.max(64).next_power_of_two();
            unsafe {
                if !self.query_pool.is_null() {
                    self.gpu.dev.destroy_query_pool(self.query_pool, None);
                    self.query_pool = vk::QueryPool::null();
                    self.query_capacity = 0;
                }
                self.query_pool = self.gpu.dev.create_query_pool(
                    &vk::QueryPoolCreateInfo::builder()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(capacity),
                    None,
                )?;
            }
            self.query_capacity = capacity;
        }
        if needed > 0 {
            unsafe {
                self.gpu.dev.reset_query_pool(self.query_pool, 0, needed);
            }
        }
        Ok(self.query_pool)
    }

    pub fn clear(&mut self) {
        self.resources.clear();
        self.descriptor_slots.clear();
        self.storage_slots.clear();
        self.as_scratch = None;
        self.as_scratch_addrs.clear();
        self.image_arenas.clear();
        self.layout.clear();
        self.heap.clear();
    }

    /// Assign compact descriptor heap slots strictly for shader-bound resources (skipping
    /// acceleration structures, copy/staging-only buffers, indirect-only args, and unused items).
    pub fn prepare_layout(
        &mut self,
        g: &Arc<Gpu>,
        plan: &FrameSubmission,
        index: usize,
    ) -> Result<()> {
        let graph = &plan.graph;
        let count = graph.resources.len();
        let mut needs_primary = vec![false; count];
        let mut needs_storage = vec![false; count];
        for pass in &graph.passes {
            if let Some(program) = pass.op.program() {
                for &(r, access) in &program.bindings {
                    if access.is_storage_image() {
                        needs_storage[r.0] = true;
                    } else {
                        needs_primary[r.0] = true;
                    }
                }
            }
        }
        self.descriptor_slots.clear();
        self.storage_slots.clear();
        self.descriptor_slots.resize(count, u32::MAX);
        self.storage_slots.resize(count, u32::MAX);
        let mut next_slot = 0u32;
        for (i, &needed) in needs_primary.iter().enumerate() {
            if !needed || plan.unused.contains(&Resource(i)) {
                continue;
            }
            self.descriptor_slots[i] = next_slot;
            next_slot += 1;
        }
        for (i, &needed) in needs_storage.iter().enumerate() {
            if !needed || plan.unused.contains(&Resource(i)) {
                continue;
            }
            self.storage_slots[i] = next_slot;
            next_slot += 1;
        }
        let needed = (next_slot as usize).max(1);
        if self.heap.slots.len() < needed {
            // A descriptor heap reservation stays bound even after timeline retirement.
            // Release every recording, including passes absent from the new graph,
            // before the allocator can reuse the old heap's address for either self.
            for recorder in &self.recorders {
                unsafe {
                    g.dev
                        .reset_command_pool(recorder.pool, vk::CommandPoolResetFlags::empty())?;
                }
            }
            // Streaming changes the resource count near every upload. Grow in tiers so
            // adding one page does not replace the slot's hardware heap each time.
            let capacity = needed.checked_next_power_of_two().unwrap_or(needed);
            self.heap = Heap::new(g, capacity, index).or_else(|err| {
                if capacity == needed {
                    Err(err)
                } else {
                    Heap::new(g, needed, index)
                }
            })?;
        }
        if (next_slot as usize) < self.heap.slots.len() {
            self.heap.slots[next_slot as usize..].fill(None);
        }
        self.bind_layout(graph);
        Ok(())
    }

    /// Clear any cached descriptor heap entries belonging to logical resource `resource`.
    pub(super) fn invalidate_descriptor(&mut self, resource: usize) {
        if let Some(&slot) = self.descriptor_slots.get(resource)
            && slot != u32::MAX
            && let Some(entry) = self.heap.slots.get_mut(slot as usize)
        {
            *entry = None;
        }
        if let Some(&slot) = self.storage_slots.get(resource)
            && slot != u32::MAX
            && let Some(entry) = self.heap.slots.get_mut(slot as usize)
        {
            *entry = None;
        }
    }

    fn bind_layout(&mut self, graph: &Graph) {
        let identities = compute_identities(graph);
        let prefix = self
            .layout
            .iter()
            .zip(&identities)
            .take_while(|(key, id)| key.identity == **id)
            .count();
        if prefix == self.layout.len() && prefix == identities.len() {
            return;
        }

        // An inserted pass may shift every following descriptor index. Rebind by structural
        // identity before checking Vulkan usage, storage shape, and byte range in Backend::prepare.
        let mut available: HashMap<_, _> = self
            .layout
            .drain(prefix..)
            .zip(self.resources.drain(prefix..))
            .collect();
        let mut occurrences = HashMap::new();
        // Count duplicate identities in the retained prefix so suffix identities remain stable.
        for &id in identities.iter().take(prefix) {
            *occurrences.entry(id).or_insert(0) += 1;
        }
        for id in identities.into_iter().skip(prefix) {
            let next = occurrences.entry(id).or_insert(0);
            let key = SlotKey {
                identity: id,
                occurrence: *next,
            };
            *next += 1;
            let item = available.remove(&key).unwrap_or(Physical::Vacant);
            self.resources.push(item);
            self.layout.push(key);
        }
    }
}

impl Drop for FrameSlot {
    fn drop(&mut self) {
        if !self.query_pool.is_null() {
            unsafe {
                self.gpu.dev.destroy_query_pool(self.query_pool, None);
            }
        }
    }
}

pub(super) fn memory_pressure(error: &anyhow::Error) -> bool {
    error.is::<memory::BudgetExceeded>()
        || matches!(
            error.downcast_ref::<vk::ErrorCode>(),
            Some(&vk::ErrorCode::OUT_OF_DEVICE_MEMORY | &vk::ErrorCode::OUT_OF_HOST_MEMORY)
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    static SHADER_A: [u8; 4] = [1, 2, 3, 4];
    static SHADER_B: [u8; 4] = [5, 6, 7, 8];

    #[test]
    fn structural_slot_keys_are_immune_to_debug_label_renames_and_pass_insertions() {
        let mut g1 = Graph::new([32, 32]);
        let a1 = g1.local_buffer("old debug name A", 1024);
        let b1 = g1.resource(
            "old debug name B",
            Storage::Image(ImageDesc::new([32, 32], ImageFormat::Rgba8)),
        );
        g1.pass(
            "old pass name",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&SHADER_A),
                    bindings: vec![(a1, Access::ComputeWrite), (b1, Access::ComputeSample)],
                    push: vec![],
                },
                groups: [1, 1, 1],
            },
        );

        let mut g2 = Graph::new([32, 32]);
        // Insert an unrelated leading pass + resource AND rename every debug label.
        let inserted = g2.local_buffer("unrelated prefix pass", 256);
        g2.pass(
            "prefix pass",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&SHADER_B),
                    bindings: vec![(inserted, Access::ComputeWrite)],
                    push: vec![],
                },
                groups: [1, 1, 1],
            },
        );
        let a2 = g2.local_buffer("completely renamed buffer", 1024);
        let b2 = g2.resource(
            "completely renamed image",
            Storage::Image(ImageDesc::new([32, 32], ImageFormat::Rgba8)),
        );
        g2.pass(
            "renamed pass",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&SHADER_A),
                    bindings: vec![(a2, Access::ComputeWrite), (b2, Access::ComputeSample)],
                    push: vec![],
                },
                groups: [1, 1, 1],
            },
        );

        let ids1 = compute_identities(&g1);
        let ids2 = compute_identities(&g2);
        assert_eq!(
            ids1[a1.0], ids2[a2.0],
            "renamed buffer must keep identical structural identity"
        );
        assert_eq!(
            ids1[b1.0], ids2[b2.0],
            "renamed image must keep identical structural identity"
        );
        assert_ne!(
            ids1[a1.0], ids1[b1.0],
            "distinct bindings/storage classes must never collide"
        );
    }

    #[test]
    fn explicit_and_history_keys_override_structural_and_storage_identities() {
        let mut g = Graph::new([16, 16]);
        let h = g.history_buffer("history A", 0xDEAD_BEEF, 64);
        let k = g.keyed_resource(0xCAFE_BABE, "explicit key", Storage::Color);
        let s = g.scratch_buffer("scratch", 0x1234, 64);
        let ids = compute_identities(&g);
        assert_eq!(ids[h.0], ResourceIdentity::History(0xDEAD_BEEF));
        assert_eq!(ids[k.0], ResourceIdentity::Explicit(0xCAFE_BABE));
        assert_eq!(ids[s.0], ResourceIdentity::Scratch(0x1234));
    }
}
