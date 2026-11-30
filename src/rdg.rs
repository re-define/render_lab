mod liveness;
mod range_cache;
mod schedule_cache;
pub(crate) use schedule_cache::Compiler;
use schedule_cache::Order;
mod ranges;
mod validate;
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeSet, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Resource(pub usize);
#[derive(Clone, Debug)]
pub enum Storage {
    Buffer {
        bytes: usize,
        initial: Option<Arc<[u8]>>,
    },
    Color,
    Depth,
    Image(ImageDesc),
    Acceleration(AccelerationShape),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelerationShape {
    Triangles {
        count: u32,
        vertices: u32,
    },
    Instances {
        count: u32,
    },
    TriangleClusters {
        count: u32,
        vertices: u32,
        triangles: u32,
    },
    ClusterBottom {
        count: u32,
    },
}
impl AccelerationShape {
    pub(crate) fn count(self) -> u32 {
        match self {
            Self::TriangleClusters { count, .. }
            | Self::ClusterBottom { count }
            | Self::Triangles { count, .. }
            | Self::Instances { count } => count,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct RayInstance {
    pub blas: Resource,
    pub transform: [f32; 12],
    pub first_triangle: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Visibility,
    Depth,
    Rgba8,
    Rgba32Float,
    Rg16Float,
}

impl ImageFormat {
    fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::Depth | Self::Rg16Float | Self::Rgba8 => 4,
            Self::Visibility => 8,
            Self::Rgba32Float => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageDesc {
    pub extent: [u32; 2],
    pub format: ImageFormat,
}

impl Storage {
    pub(crate) fn image(&self, extent: [u32; 2]) -> Option<ImageDesc> {
        match self {
            Self::Color => Some(ImageDesc {
                extent,
                format: ImageFormat::Visibility,
            }),
            Self::Depth => Some(ImageDesc {
                extent,
                format: ImageFormat::Depth,
            }),
            Self::Image(image) => Some(*image),
            _ => None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    Vertex,
    Mesh,
    MeshFragment,
    Fragment,
    ComputeRead,
    ComputeSample,
    ComputeWrite,
    ComputeReadWrite,
    SdkImageRead,
    SdkImageWrite,
    Indirect,
    ColorClear,
    ColorLoad,
    DepthClear,
    DepthLoad,
    CopySrc,
    CopyDst,
    HostRead,
    AccelerationInput,
    ClusterBuildInput,
    AccelerationRead,
    AccelerationWrite,
    RayAcceleration,
    ComputeAcceleration,
    RayRead,
    RayWrite,
    RayReadWrite,
}
impl Access {
    pub fn writes(self) -> bool {
        matches!(
            self,
            Self::ComputeWrite
                | Self::ComputeReadWrite
                | Self::SdkImageWrite
                | Self::ColorClear
                | Self::ColorLoad
                | Self::DepthClear
                | Self::DepthLoad
                | Self::CopyDst
                | Self::AccelerationWrite
                | Self::RayWrite
                | Self::RayReadWrite
        )
    }
    fn reads(self) -> bool {
        !matches!(
            self,
            Self::ComputeWrite
                | Self::SdkImageWrite
                | Self::ColorClear
                | Self::DepthClear
                | Self::CopyDst
                | Self::AccelerationWrite
                | Self::RayWrite
        )
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shader {
    Graphics(&'static [u8], &'static [u8]),
    Compute(&'static [u8]),
    Mesh(&'static [u8], &'static [u8]),
    ClusterShadows(&'static [u8], &'static [u8], &'static [u8]),
    /// Generation, miss, cluster coverage any-hit, and material closest-hit.
    ClusterRays(&'static [u8], &'static [u8], &'static [u8], &'static [u8]),
    RayTracing(&'static [u8], &'static [u8], &'static [u8]),
}
impl Shader {
    pub(crate) fn supports_clusters(self) -> bool {
        matches!(self, Self::ClusterShadows(..) | Self::ClusterRays(..))
    }
}
/// Binding n maps to the heap slot in word n of push data. User bytes follow the slots.
#[derive(Clone, Debug)]
pub struct Dispatch {
    pub shader: Shader,
    pub bindings: Vec<(Resource, Access)>,
    pub push: Vec<u8>,
}
#[derive(Clone, Copy, Debug)]
pub enum DrawCount {
    Vertices(u32),
    Mesh([u32; 3]),
    Indirect(Resource),
    MeshIndirect { args: Resource, offset: u64 },
}
/// Each entry identifies the immutable virtual tile occupying one physical rectangle.
#[derive(Clone, Debug)]
pub struct AtlasMapping {
    /// A retired image may release its storage as soon as the streaming owner leaves the scene.
    pub owner: std::sync::Weak<()>,
    pub generation: u64,
    pub tiles: Vec<Option<u32>>,
}
#[derive(Clone, Copy, Debug)]
pub struct TileCopy {
    pub slot: usize,
    pub source: Resource,
    pub byte_offset: u64,
    pub origin: [u32; 2],
    pub extent: [u32; 2],
}
#[derive(Clone, Debug)]
pub enum Op {
    Draw {
        program: Dispatch,
        color: Resource,
        depth: Resource,
        clear: bool,
        count: DrawCount,
    },
    Compute {
        program: Dispatch,
        groups: [u32; 3],
    },
    ComputeIndirect {
        program: Dispatch,
        args: Resource,
        offset: u64,
    },
    UploadAtlas {
        mapping: AtlasMapping,
        /// Filled by the backend only after checking the last use of this physical image.
        preserve: bool,
        image: Resource,
        spans: Vec<TileCopy>,
    },
    CopyStreamPage {
        src: Resource,
        dst: Resource,
        bytes: usize,
    },
    ReadPixels {
        image: Resource,
        buffer: Resource,
    },
    WritePixels {
        buffer: Resource,
        image: Resource,
    },
    Dlss(Dlss),
    BuildClusters {
        records: Resource,
        count: Resource,
        vertices: Resource,
        indices: Resource,
        addresses: Resource,
        output: Resource,
    },
    BuildClusterBottom {
        record: Resource,
        addresses: Resource,
        clusters: Resource,
        output: Resource,
    },
    BuildBlas {
        vertices: Resource,
        indices: Resource,
        topology: Resource,
        output: Resource,
    },
    BuildTlas {
        instances: Vec<RayInstance>,
        output: Resource,
    },
    RayQuery {
        groups: [u32; 3],
        program: Dispatch,
        tlas: Resource,
        blases: Vec<Resource>,
    },
    TraceRays {
        extent: [u32; 2],
        program: Dispatch,
        tlas: Resource,
        blases: Vec<Resource>,
    },
    HostRead(Resource),
    Present(Resource),
    Counters {
        buffer: Resource,
        first: usize,
        labels: Vec<&'static str>,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Dlss {
    pub color: Resource,
    pub depth: Resource,
    pub motion: Resource,
    pub output: Resource,
    pub jitter: [f32; 2],
    pub hdr: bool,
    pub reset: bool,
}
impl Op {
    pub fn program(&self) -> Option<&Dispatch> {
        match self {
            Self::Draw { program, .. }
            | Self::Compute { program, .. }
            | Self::ComputeIndirect { program, .. }
            | Self::RayQuery { program, .. }
            | Self::TraceRays { program, .. } => Some(program),
            _ => None,
        }
    }
    fn uses(&self) -> Vec<(Resource, Access)> {
        let mut out = self.program().map_or_else(Vec::new, |p| p.bindings.clone());
        match *self {
            Self::Draw {
                color,
                depth,
                clear,
                count,
                ..
            } => {
                out.push((
                    color,
                    if clear {
                        Access::ColorClear
                    } else {
                        Access::ColorLoad
                    },
                ));
                out.push((
                    depth,
                    if clear {
                        Access::DepthClear
                    } else {
                        Access::DepthLoad
                    },
                ));
                if let DrawCount::Indirect(r) | DrawCount::MeshIndirect { args: r, .. } = count {
                    out.push((r, Access::Indirect));
                }
            }
            Self::ComputeIndirect { args, .. } => out.push((args, Access::Indirect)),
            Self::UploadAtlas {
                image, ref spans, ..
            } => {
                out.push((image, Access::CopyDst));
                let sources: BTreeSet<_> = spans.iter().map(|s| s.source).collect();
                out.extend(sources.into_iter().map(|r| (r, Access::CopySrc)));
            }
            Self::CopyStreamPage { src, dst, .. } => {
                out.extend([(src, Access::CopySrc), (dst, Access::CopyDst)])
            }
            Self::ReadPixels { image, buffer } => {
                out.extend([(image, Access::CopySrc), (buffer, Access::CopyDst)])
            }
            Self::WritePixels { buffer, image } => {
                out.extend([(buffer, Access::CopySrc), (image, Access::CopyDst)])
            }
            Self::Dlss(dlss) => out.extend([
                (dlss.color, Access::SdkImageRead),
                (dlss.depth, Access::SdkImageRead),
                (dlss.motion, Access::SdkImageRead),
                (dlss.output, Access::SdkImageWrite),
            ]),
            Self::BuildClusters {
                records,
                count,
                vertices,
                indices,
                addresses,
                output,
            } => out.extend([
                (records, Access::ClusterBuildInput),
                (count, Access::ClusterBuildInput),
                (vertices, Access::AccelerationInput),
                (indices, Access::AccelerationInput),
                (addresses, Access::ClusterBuildInput),
                (output, Access::AccelerationWrite),
            ]),
            Self::BuildClusterBottom {
                record,
                addresses,
                clusters,
                output,
            } => out.extend([
                (record, Access::ClusterBuildInput),
                (addresses, Access::ClusterBuildInput),
                (clusters, Access::AccelerationRead),
                (output, Access::AccelerationWrite),
            ]),
            Self::BuildBlas {
                vertices,
                indices,
                output,
                ..
            } => out.extend([
                (vertices, Access::AccelerationInput),
                (indices, Access::AccelerationInput),
                (output, Access::AccelerationWrite),
            ]),
            Self::BuildTlas {
                ref instances,
                output,
            } => {
                out.extend(
                    instances
                        .iter()
                        .map(|i| i.blas)
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .map(|r| (r, Access::AccelerationRead)),
                );
                out.push((output, Access::AccelerationWrite));
            }
            Self::TraceRays {
                tlas, ref blases, ..
            } => {
                out.push((tlas, Access::RayAcceleration));
                out.extend(blases.iter().map(|r| (*r, Access::RayAcceleration)));
            }
            Self::RayQuery {
                tlas, ref blases, ..
            } => {
                out.push((tlas, Access::ComputeAcceleration));
                out.extend(blases.iter().map(|r| (*r, Access::ComputeAcceleration)));
            }
            Self::Present(r) => out.push((r, Access::CopySrc)),
            Self::HostRead(r) | Self::Counters { buffer: r, .. } => out.push((r, Access::HostRead)),
            _ => (),
        }
        out
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Queue {
    Graphics,
    Compute,
    Transfer,
}
/// Stable profiling category, independent of queue, command type and display name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PassPhase {
    Culling,
    Pyramids,
    Raster,
    Bins,
    Shade,
    Lighting,
    Denoise,
    Motion,
    Animation,
    Post,
    Overlay,
    RayTracing,
    Transfer,
    Counters,
    Present,
    Compute,
}
impl PassPhase {
    pub fn key(self) -> &'static str {
        match self {
            Self::Culling => "culling",
            Self::Pyramids => "pyramids",
            Self::Raster => "raster",
            Self::Bins => "bins",
            Self::Shade => "shade",
            Self::Lighting => "lighting",
            Self::Denoise => "denoise",
            Self::Motion => "motion",
            Self::Animation => "animation",
            Self::Post => "post",
            Self::Overlay => "overlay",
            Self::RayTracing => "ray_tracing",
            Self::Transfer => "transfer",
            Self::Counters => "counters",
            Self::Present => "present",
            Self::Compute => "compute",
        }
    }
}
pub struct Pass {
    pub phase: PassPhase,
    pub queue: Queue,
    pub name: String,
    pub op: Op,
    pub after: Vec<usize>,
}
pub(crate) mod rows;
use rows::Rows;
pub(crate) struct ClusterCache {
    pub output: Resource,
    pub parameters: Resource,
    pub sources: Vec<Arc<[u8]>>,
    pub force_rebuild: bool,
}
pub struct Graph {
    pub(crate) cluster_caches: std::collections::BTreeMap<Resource, ClusterCache>,
    // Unlisted tables inherit the use of their binding. None exposes addresses without
    // touching pointees; Some(access) declares a different pointee access than the table read.
    address_overrides: std::collections::BTreeMap<Resource, Option<Access>>,
    cluster_children: std::collections::BTreeMap<Resource, Resource>,
    pub(crate) tables: std::collections::BTreeMap<Resource, Rows>,
    pub(crate) asset_tables: std::collections::BTreeMap<Resource, bool>,
    pub extent: [u32; 2],
    pub(crate) display_extent: Option<[u32; 2]>,
    pub(crate) local_buffers: BTreeSet<Resource>,
    /// A frame-local work buffer keeps its allocation by name and owner across retired frames.
    pub(crate) scratch_owners: std::collections::BTreeMap<Resource, u64>,
    pub(crate) stream_roots: BTreeSet<Resource>,
    pub(crate) physical_pages: std::collections::BTreeMap<Resource, Arc<crate::streaming::Lease>>,
    pub(crate) upload_sources: std::collections::BTreeMap<
        Resource,
        (crate::streaming::Upload, Arc<crate::streaming::Lease>),
    >,
    pub(crate) page_copies: Vec<(usize, Arc<crate::streaming::CopyTicket>)>,
    pub(crate) stream_feedback:
        std::collections::BTreeMap<Resource, crate::streaming::FeedbackSink>,
    pub(crate) resident_inputs: BTreeSet<Resource>,
    pub resources: Vec<(String, Storage)>,
    pub passes: Vec<Pass>,
    pub(crate) addresses: std::collections::BTreeMap<Resource, Vec<Resource>>,
    pub(crate) append_lists: BTreeSet<Resource>,
    pub(crate) histories: std::collections::BTreeMap<Resource, u64>,
    extent_independent: BTreeSet<Resource>,
    external_effects: BTreeSet<usize>,
    subranges: ranges::Declarations,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Barrier {
    pub resource: Resource,
    pub from: Vec<Access>,
    pub to: Access,
}
#[derive(Default)]
struct AccessHistory {
    // None denotes a producer from an earlier frame or a persistent allocation.
    uses: Vec<(Access, Option<Queue>)>,
}

impl AccessHistory {
    fn dependency(
        &mut self,
        resource: Resource,
        access: Access,
        queue: Queue,
        image: bool,
    ) -> Option<Barrier> {
        let current = (access, Some(queue));
        let seen = self.uses.contains(&current);
        let transition = image && self.uses.last().map(|u| u.0) != Some(access);
        let hazard = !self.uses.is_empty()
            && (access.writes() || !seen && self.uses.iter().any(|(a, _)| a.writes()));
        let barrier = (transition || hazard).then(|| {
            let mut from = Vec::new();
            for &(prior, _) in &self.uses {
                // A new buffer reader needs visibility of writes, independently on each queue.
                if (image || access.writes() || prior.writes()) && !from.contains(&prior) {
                    from.push(prior);
                }
            }
            Barrier {
                resource,
                from,
                to: access,
            }
        });
        if access.writes() || image {
            self.uses.clear();
        }
        if self.uses.is_empty() || !seen {
            self.uses.push(current);
        }
        barrier
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub index: usize,
    pub parents: Vec<usize>,
    pub barriers: Vec<Barrier>,
}
pub struct Plan {
    pub(crate) template_hit: bool,
    pub(crate) compile_ms: f64,
    pub(crate) queue_limit: usize,
    pub(crate) graph: Graph,
    pub(crate) steps: Vec<Step>,
    pub(crate) written: Vec<bool>,
    pub(crate) image_usage: Vec<ImageUsage>,
    /// Expanded descriptor and address-table uses in original pass order.
    pub(crate) pass_uses: Vec<Vec<(Resource, Access)>>,
    pub(crate) unused: BTreeSet<Resource>,
    pub(crate) culled_passes: usize,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ImageUsage {
    pub sampled: bool,
    pub copy_source: bool,
    pub copy_destination: bool,
    pub storage: bool,
}
impl Plan {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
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
            address_overrides: Default::default(),
            cluster_children: Default::default(),
            cluster_caches: Default::default(),
            tables: Default::default(),
            asset_tables: Default::default(),
            display_extent: None,
            local_buffers: Default::default(),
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
        let r = Resource(self.resources.len());
        self.resources.push((name.into(), storage));
        r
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
        let r = self.input("Geometry addresses", vec![0; 8 * refs.len().max(1)]);
        self.addresses.insert(r, refs);
        r
    }
    /// The compute shader reads the table but writes each buffer it points at.
    pub(crate) fn compute_output_table(&mut self, refs: Vec<Resource>) -> Resource {
        let table = self.address_table(refs);
        self.address_overrides
            .insert(table, Some(Access::ComputeWrite));
        table
    }
    /// This pass copies address values into native indirect records. Consumers declare the eventual accesses.
    pub(crate) fn build_addresses(&mut self, refs: Vec<Resource>) -> Resource {
        let table = self.address_table(refs);
        self.address_overrides.insert(table, None);
        table
    }
    fn uses(&self, op: &Op) -> Vec<(Resource, Access)> {
        let mut uses = op.uses();
        let mut seen: Option<std::collections::HashSet<(Resource, Access)>> = None;
        for index in 0..uses.len() {
            let (r, a) = uses[index];
            let mut append = |item| {
                let seen = seen.get_or_insert_with(|| uses.iter().copied().collect());
                if seen.insert(item) {
                    uses.push(item);
                }
            };
            if a == Access::RayAcceleration
                && let Some(&child) = self.cluster_children.get(&r)
            {
                append((child, a));
            }
            if let Some(refs) = self.addresses.get(&r)
                && let Some(pointee) = self.address_overrides.get(&r).copied().unwrap_or(Some(a))
            {
                for &src in refs {
                    append((src, pointee));
                }
            }
        }
        uses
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
    pub fn compile(self) -> Result<Plan> {
        self.compile_with(None)
    }
    fn compile_with(self, compiler: Option<&mut Compiler>) -> Result<Plan> {
        let use_cache = !self.subranges.split.is_empty()
            && std::env::var_os("RENDER_LAB_RDG_RANGE_CACHE").is_some_and(|v| v == "1");
        self.compile_plan(use_cache.then_some(&range_cache::CACHE), compiler)
    }

    #[cfg(test)]
    fn compile_with_ranges(self, cache: Option<&range_cache::Cache>) -> Result<Plan> {
        self.compile_plan(cache, None)
    }
    fn compile_plan(
        self,
        cache: Option<&range_cache::Cache>,
        compiler: Option<&mut Compiler>,
    ) -> Result<Plan> {
        let started = std::time::Instant::now();
        ensure!(
            self.extent
                .iter()
                .chain(&self.output_extent())
                .all(|&v| v > 0),
            "empty viewport"
        );
        ensure!(
            self.histories
                .values()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                == self.histories.len(),
            "a history key may be declared only once per graph"
        );
        ensure!(
            self.local_buffers
                .iter()
                .all(|r| { matches!(self.resources.get(r.0), Some((_, Storage::Buffer { .. }))) }),
            "only buffers can request device-local placement"
        );
        let mut defined = self
            .resources
            .iter()
            .map(|(_, s)| {
                matches!(
                    s,
                    Storage::Buffer {
                        initial: Some(_),
                        ..
                    }
                )
            })
            .collect::<Vec<_>>();
        for r in self.histories.keys().chain(self.cluster_caches.keys()) {
            defined[r.0] = true;
        }
        for refs in self.addresses.values() {
            for r in refs {
                ensure!(
                    matches!(self.resources.get(r.0), Some((_, Storage::Buffer { .. }))),
                    "invalid geometry address"
                );
            }
        }
        for (_, s) in &self.resources {
            if let Storage::Buffer { bytes, initial } = s {
                ensure!(
                    *bytes > 0 && initial.as_ref().is_none_or(|v| v.len() <= *bytes),
                    "invalid buffer size"
                );
            }
        }
        if let Some(template) = compiler.as_ref().and_then(|c| c.lookup(&self)) {
            // Dispatch parameters, shader kinds and AS inputs belong to this frame even
            // when its order and barriers are identical. Never skip their validation.
            let mut tlas = std::collections::BTreeMap::new();
            for (p, uses) in self.passes.iter().zip(&template.uses) {
                self.validate_pass(p, &defined, &mut tlas)?;
                for &(r, a) in uses {
                    if a.writes() {
                        defined[r.0] = true;
                    }
                }
            }
            let mut plan = Plan {
                template_hit: true,
                queue_limit: usize::MAX,
                graph: self,
                steps: template.steps.clone(),
                written: template.written.clone(),
                image_usage: template.images.clone(),
                pass_uses: template.uses.clone(),
                unused: Default::default(),
                culled_passes: 0,
                compile_ms: 0.,
            };
            plan.compile_ms = started.elapsed().as_secs_f64() * 1000.;
            return Ok(plan);
        }
        let pass_uses: Vec<_> = self.passes.iter().map(|pass| self.uses(&pass.op)).collect();
        ensure!(
            pass_uses
                .iter()
                .flatten()
                .all(|(r, _)| r.0 < self.resources.len()),
            "unknown resource"
        );
        let expanded = range_cache::expand(&self, &pass_uses, cache);
        let unpartitioned;
        let (physical, track_uses) = match expanded.as_deref() {
            Some(ranges) => (&ranges.physical, &ranges.uses),
            None => {
                unpartitioned = (0..self.resources.len()).map(Resource).collect();
                (&unpartitioned, &pass_uses)
            }
        };
        let mut deps = vec![BTreeSet::new(); self.passes.len()];
        let mut writers = vec![None; physical.len()];
        let mut readers = vec![BTreeSet::new(); physical.len()];
        for r in &physical[self.resources.len()..] {
            defined.push(defined[r.0]);
        }
        let mut tlas_sources = std::collections::BTreeMap::new();
        let mut image_read_epoch: Vec<Option<(Access, Vec<usize>)>> =
            vec![None; self.resources.len()];
        let mut image_usage = vec![ImageUsage::default(); self.resources.len()];
        for (i, p) in self.passes.iter().enumerate() {
            self.validate_pass(p, &defined, &mut tlas_sources)?;
            let mut seen = BTreeSet::new();
            for &(r, a) in &track_uses[i] {
                let physical = *physical.get(r.0).context("unknown resource")?;
                let (name, s) = &self.resources[physical.0];
                ensure!(
                    seen.insert(r),
                    "{}: duplicate access to {name}, declare one read/write use",
                    p.name
                );
                ensure!(s.permits(a), "incompatible access to {name}");
                ensure!(
                    !a.writes() || !self.tables.contains_key(&physical),
                    "write to read-only scene table {name}"
                );
                ensure!(
                    !a.reads() || defined[r.0],
                    "{} reads uninitialized {name}",
                    p.name
                );
                if s.image(self.extent).is_some() {
                    image_usage[r.0].sampled |=
                        matches!(a, Access::ComputeSample | Access::SdkImageRead);
                    image_usage[r.0].copy_source |= a == Access::CopySrc;
                    image_usage[r.0].copy_destination |=
                        matches!(a, Access::CopyDst | Access::SdkImageWrite);
                    image_usage[r.0].storage |= a == Access::SdkImageWrite;
                    let epoch = &mut image_read_epoch[r.0];
                    if a.writes() {
                        *epoch = None;
                    } else {
                        // Every reader in this layout must follow the preceding incompatible
                        // readers. An explicit edge may reorder readers within the same layout.
                        if epoch.as_ref().is_none_or(|(usage, _)| *usage != a) {
                            *epoch = Some((a, readers[r.0].iter().copied().collect()));
                        }
                        deps[i].extend(&epoch.as_ref().unwrap().1);
                    }
                }
                if (!a.writes() || readers[r.0].is_empty())
                    && let Some(w) = writers[r.0]
                {
                    deps[i].insert(w);
                }
                if a.writes() {
                    deps[i].append(&mut readers[r.0]);
                    writers[r.0] = Some(i);
                    defined[r.0] = true;
                } else {
                    readers[r.0].insert(i);
                }
            }
            for &j in &p.after {
                ensure!(j < self.passes.len(), "unknown pass");
                deps[i].insert(j);
            }
        }
        // Host writes to mapped inputs are flushed before queue submission. Submission
        // makes these writes visible to the device. GPU-persistent resources have separate provenance.
        let mut history: Vec<AccessHistory> = (0..physical.len())
            .map(|_| AccessHistory::default())
            .collect();
        for r in self.histories.keys() {
            history[r.0].uses = vec![(Access::CopyDst, None), (Access::ComputeWrite, None)];
        }
        // Each version table belongs to its retired frame-slot CLAS allocation.
        for (versions, cache) in &self.cluster_caches {
            history[versions.0].uses = vec![(Access::ComputeWrite, None)];
            history[cache.output.0].uses = vec![
                (Access::AccelerationWrite, None),
                (Access::RayAcceleration, None),
            ];
        }
        for (i, source) in physical.iter().enumerate().skip(self.resources.len()) {
            history[i].uses = history[source.0].uses.clone();
        }
        let mut dependents = vec![Vec::new(); deps.len()];
        let mut remaining = Vec::with_capacity(deps.len());
        for (id, parents) in deps.iter().enumerate() {
            remaining.push(parents.len());
            for &parent in parents {
                dependents[parent].push(id);
            }
        }
        let mut steps = Vec::with_capacity(deps.len());
        let mut layout_owner: Vec<Option<(Access, usize)>> = vec![None; self.resources.len()];
        let heights = if compiler
            .as_ref()
            .is_some_and(|c| c.order == Order::Critical)
        {
            schedule_cache::heights(&deps, &dependents)
        } else {
            vec![0; deps.len()]
        };
        // Three ordered ready sets avoid rescanning all independent passes to find the next queue.
        use std::cmp::Reverse;
        let key = |i: usize| (Reverse(heights[i]), i);
        let mut ready: [BTreeSet<_>; 3] = Default::default();
        for (i, &n) in remaining.iter().enumerate() {
            if n == 0 {
                ready[self.passes[i].queue as usize].insert(key(i));
            }
        }
        let mut previous_queue = None;
        while let Some((q, (_, i))) = ready
            .iter()
            .enumerate()
            .filter_map(|(q, set)| Some((q, *set.first()?)))
            .min_by_key(|&(q, (priority, i))| (priority, Some(q) != previous_queue, i))
        {
            ready[q].remove(&key(i));
            previous_queue = Some(q);
            let mut barriers = Vec::new();
            for &(track, a) in &track_uses[i] {
                let r = physical[track.0];
                let image = self.image_desc(r).is_some();
                if image {
                    match layout_owner[r.0] {
                        Some((access, owner)) if access == a && !a.writes() => {
                            // The first scheduled reader performed the transition. Consumers
                            // on another queue also need that edge even for read-only fanout.
                            if self.passes[owner].queue != self.passes[i].queue {
                                deps[i].insert(owner);
                            }
                        }
                        _ => layout_owner[r.0] = Some((a, i)),
                    }
                }
                if let Some(barrier) =
                    history[track.0].dependency(r, a, self.passes[i].queue, image)
                {
                    if self.split_buffer(r)
                        && let Some(same) = barriers
                            .iter_mut()
                            .find(|b: &&mut Barrier| b.resource == r && b.to == a)
                    {
                        for prior in barrier.from {
                            if !same.from.contains(&prior) {
                                same.from.push(prior);
                            }
                        }
                    } else {
                        barriers.push(barrier);
                    }
                }
            }
            for &child in &dependents[i] {
                remaining[child] -= 1;
                if remaining[child] == 0 {
                    ready[self.passes[child].queue as usize].insert(key(child));
                }
            }
            steps.push(Step {
                index: i,
                parents: deps[i].iter().copied().collect(),
                barriers,
            });
        }
        ensure!(steps.len() == self.passes.len(), "cyclic pass dependencies");
        let mut written = vec![false; self.resources.len()];
        for (track, writer) in writers.iter().enumerate() {
            written[physical[track].0] |= writer.is_some();
        }
        ensure!(
            self.resident_inputs.iter().all(|r| !written[r.0]),
            "resident input may not be written by a pass"
        );
        let mut plan = Plan {
            template_hit: false,
            queue_limit: usize::MAX,
            compile_ms: 0.,
            graph: self,
            steps,
            written,
            image_usage,
            pass_uses,
            unused: Default::default(),
            culled_passes: 0,
        };
        if let Some(c) = compiler {
            c.remember(&plan);
        }
        plan.compile_ms = started.elapsed().as_secs_f64() * 1000.;
        Ok(plan)
    }
}
