//! Render graph resource, access, operation, and scheduled step representations.
use std::{collections::BTreeSet, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Resource(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AddressEntry {
    pub resource: Resource,
    pub byte_offset: u64,
}

impl AddressEntry {
    pub const fn new(resource: Resource, byte_offset: u64) -> Self {
        Self {
            resource,
            byte_offset,
        }
    }
}

impl From<Resource> for AddressEntry {
    fn from(resource: Resource) -> Self {
        Self {
            resource,
            byte_offset: 0,
        }
    }
}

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

/// Hardware build options for `VK_NV_cluster_acceleration_structure` allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClusterBuildOptions {
    /// Mantissa bits truncated from vertex positions (0 = full f32 precision).
    pub position_truncate_bits: u8,
    /// Use driver-managed `IMPLICIT_DESTINATIONS` instead of fixed-stride `EXPLICIT_DESTINATIONS`.
    pub implicit: bool,
    /// Prefer `PREFER_FAST_BUILD` (dynamic per-frame rebuilds) over `PREFER_FAST_TRACE`.
    pub fast_build: bool,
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
    PartitionedInstances {
        count: u32,
        partitions: u32,
        max_per_partition: u32,
        max_global: u32,
    },
    TriangleClusters {
        count: u32,
        vertices: u32,
        triangles: u32,
        options: ClusterBuildOptions,
    },
    TriangleClusterTemplates {
        count: u32,
        vertices: u32,
        triangles: u32,
        position_truncate_bits: u8,
        implicit: bool,
    },
    InstantiatedClusters {
        count: u32,
        vertices: u32,
        triangles: u32,
        options: ClusterBuildOptions,
    },
    ClusterBottom {
        count: u32,
        bottom_count: u32,
        max_per_bottom: u32,
        fast_build: bool,
    },
}

impl AccelerationShape {
    pub const fn triangle_clusters(count: u32, vertices: u32, triangles: u32) -> Self {
        Self::TriangleClusters {
            count,
            vertices,
            triangles,
            options: ClusterBuildOptions {
                position_truncate_bits: 0,
                implicit: false,
                fast_build: false,
            },
        }
    }

    pub const fn cluster_bottom(count: u32, fast_build: bool) -> Self {
        Self::ClusterBottom {
            count,
            bottom_count: 1,
            max_per_bottom: count,
            fast_build,
        }
    }

    pub const fn multi_cluster_bottom(
        total_clusters: u32,
        bottom_count: u32,
        max_per_bottom: u32,
        fast_build: bool,
    ) -> Self {
        Self::ClusterBottom {
            count: total_clusters,
            bottom_count,
            max_per_bottom,
            fast_build,
        }
    }

    pub const fn is_cluster(self) -> bool {
        matches!(
            self,
            Self::TriangleClusters { .. }
                | Self::TriangleClusterTemplates { .. }
                | Self::InstantiatedClusters { .. }
                | Self::ClusterBottom { .. }
        )
    }

    pub const fn is_implicit(self) -> bool {
        match self {
            Self::TriangleClusters { options, .. } | Self::InstantiatedClusters { options, .. } => {
                options.implicit
            }
            Self::TriangleClusterTemplates { implicit, .. } => implicit,
            _ => false,
        }
    }

    pub(crate) fn count(self) -> u32 {
        match self {
            Self::TriangleClusters { count, .. }
            | Self::TriangleClusterTemplates { count, .. }
            | Self::InstantiatedClusters { count, .. }
            | Self::ClusterBottom { count, .. }
            | Self::Triangles { count, .. }
            | Self::Instances { count }
            | Self::PartitionedInstances { count, .. } => count,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RayInstance {
    pub blas: Resource,
    /// Index within a multi-bottom `ClusterBottom` allocation (0 for single BLAS/CBLAS).
    pub blas_index: u32,
    pub transform: [f32; 12],
    pub first_triangle: u32,
    /// 8-bit visibility mask for `TraceRay`/`RayQuery` instance culling.
    pub mask: u8,
    /// Partition index for `VK_NV_partitioned_acceleration_structure` (`u32::MAX` = global dynamic partition).
    pub partition: u32,
}

impl RayInstance {
    pub const GLOBAL_PARTITION: u32 = u32::MAX;

    pub const fn new(blas: Resource, transform: [f32; 12], first_triangle: u32) -> Self {
        Self {
            blas,
            blas_index: 0,
            transform,
            first_triangle,
            mask: 0xff,
            partition: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BlasBuild {
    pub vertices: Resource,
    pub vertex_offset: u64,
    pub indices: Resource,
    pub topology: Resource,
    pub output: Resource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    Visibility,
    Depth,
    Rgba8,
    Rgba32Float,
    Rg16Float,
}

impl ImageFormat {
    pub(crate) fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::Depth | Self::Rg16Float | Self::Rgba8 => 4,
            Self::Visibility => 8,
            Self::Rgba32Float => 16,
        }
    }

    pub(crate) fn short_name(self) -> &'static str {
        match self {
            Self::Visibility => "RG32U",
            Self::Depth => "D32F",
            Self::Rgba8 => "RGBA8",
            Self::Rgba32Float => "RGBA32F",
            Self::Rg16Float => "RG16F",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImageViewDimension {
    #[default]
    D2,
    D2Array,
    D3,
    Cube,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub extent: [u32; 2],
    pub format: ImageFormat,
    pub dimension: ImageViewDimension,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
}

impl ImageDesc {
    pub const fn new(extent: [u32; 2], format: ImageFormat) -> Self {
        Self {
            extent,
            format,
            dimension: ImageViewDimension::D2,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    pub const fn with_mip_levels(mut self, mip_levels: u32) -> Self {
        self.mip_levels = mip_levels;
        self
    }

    pub const fn with_array_layers(mut self, array_layers: u32) -> Self {
        self.array_layers = array_layers;
        if array_layers > 1 && matches!(self.dimension, ImageViewDimension::D2) {
            self.dimension = ImageViewDimension::D2Array;
        }
        self
    }

    pub const fn with_dimension(mut self, dimension: ImageViewDimension) -> Self {
        self.dimension = dimension;
        if matches!(dimension, ImageViewDimension::Cube) && self.array_layers < 6 {
            self.array_layers = 6;
        }
        self
    }

    pub const fn with_depth(mut self, depth: u32) -> Self {
        self.depth = depth;
        if depth > 1 {
            self.dimension = ImageViewDimension::D3;
        }
        self
    }
}

impl Storage {
    pub(crate) fn image(&self, extent: [u32; 2]) -> Option<ImageDesc> {
        match self {
            Self::Color => Some(ImageDesc::new(extent, ImageFormat::Visibility)),
            Self::Depth => Some(ImageDesc::new(extent, ImageFormat::Depth)),
            Self::Image(image) => Some(*image),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    Vertex,
    Task,
    Mesh,
    MeshFragment,
    Fragment,
    FragmentSample,
    ComputeRead,
    ComputeSample,
    ComputeWrite,
    /// The dispatch initializes each location before it reads it. No prior contents are consumed.
    ComputeWriteThenRead,
    ComputeReadWrite,
    /// Compute shader overwrites storage image texels without reading prior contents.
    ComputeImageWrite,
    /// Compute shader reads and/or partially updates storage image texels, preserving untouched pixels.
    ComputeImageReadWrite,
    SdkImageRead,
    SdkImageWrite,
    Indirect,
    ColorClear,
    ColorLoad,
    DepthClear,
    DepthLoad,
    /// Test against an existing depth attachment while preserving its contents.
    CopySrc,
    CopyDst,
    HostRead,
    AccelerationInput,
    ClusterBuildInput,
    /// Destination address table written by an implicit/move cluster acceleration build.
    ClusterBuildOutput,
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
                | Self::ComputeWriteThenRead
                | Self::ComputeReadWrite
                | Self::ComputeImageWrite
                | Self::ComputeImageReadWrite
                | Self::SdkImageWrite
                | Self::ColorClear
                | Self::ColorLoad
                | Self::DepthClear
                | Self::DepthLoad
                | Self::CopyDst
                | Self::ClusterBuildOutput
                | Self::AccelerationWrite
                | Self::RayWrite
                | Self::RayReadWrite
        )
    }

    pub fn reads(self) -> bool {
        !matches!(
            self,
            Self::ComputeWrite
                | Self::ComputeWriteThenRead
                | Self::ComputeImageWrite
                | Self::SdkImageWrite
                | Self::ColorClear
                | Self::DepthClear
                | Self::CopyDst
                | Self::ClusterBuildOutput
                | Self::AccelerationWrite
                | Self::RayWrite
        )
    }

    pub const fn is_storage_image(self) -> bool {
        matches!(self, Self::ComputeImageWrite | Self::ComputeImageReadWrite)
    }

    pub const fn is_sampled_image(self) -> bool {
        matches!(self, Self::ComputeSample | Self::FragmentSample)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PolygonMode {
    #[default]
    Fill,
    Line,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CullMode {
    #[default]
    None,
    Front,
    Back,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    #[default]
    Opaque,
    AlphaBlend,
    Additive,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    #[default]
    GreaterOrEqual,
    Always,
}

/// Declarative graphics pipeline state carried by `Op::Draw` passes so RHI can key
/// pipelines by attachment formats, rasterization, depth, and blending rather than
/// hardcoding visibility-buffer state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphicsPipelineDesc {
    pub color_format: ImageFormat,
    pub depth_format: Option<ImageFormat>,
    pub polygon_mode: PolygonMode,
    pub cull_mode: CullMode,
    pub blend_mode: BlendMode,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: CompareOp,
}

impl Default for GraphicsPipelineDesc {
    fn default() -> Self {
        Self {
            color_format: ImageFormat::Visibility,
            depth_format: Some(ImageFormat::Depth),
            polygon_mode: PolygonMode::Fill,
            cull_mode: CullMode::None,
            blend_mode: BlendMode::Opaque,
            depth_test: true,
            depth_write: true,
            depth_compare: CompareOp::GreaterOrEqual,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shader {
    Compute(&'static [u8]),
    VertexFragment(&'static [u8], &'static [u8]),
    TaskMesh(&'static [u8], &'static [u8], &'static [u8]),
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

    pub const fn is_graphics(self) -> bool {
        matches!(
            self,
            Self::VertexFragment(..) | Self::TaskMesh(..) | Self::Mesh(..)
        )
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
    Vertices {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Mesh([u32; 3]),
    MeshIndirect {
        args: Resource,
        offset: u64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct TileCopy {
    pub source: Resource,
    pub byte_offset: u64,
    pub origin: [u32; 2],
    pub extent: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportedBufferCopy {
    pub src: Resource,
    pub dst: Resource,
    pub bytes: usize,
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
        /// Filled by the backend only after checking the last use of this physical image.
        preserve: bool,
        image: Resource,
        spans: Arc<[TileCopy]>,
    },
    CopyImportedBuffers {
        copies: Vec<ImportedBufferCopy>,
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
        implicit: bool,
    },
    InstantiateClusters {
        records: Resource,
        count: Resource,
        vertices: Resource,
        templates: Resource,
        addresses: Resource,
        output: Resource,
        implicit: bool,
    },
    MoveClusters {
        records: Resource,
        count: Resource,
        src: Resource,
        addresses: Resource,
        output: Resource,
        implicit: bool,
    },
    BuildClusterBottom {
        record: Resource,
        count: Option<Resource>,
        addresses: Resource,
        clusters: Resource,
        output: Resource,
    },
    BuildBlas {
        builds: Vec<BlasBuild>,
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
    /// Keep a produced buffer available for device use without transferring it to the host.
    ExportBuffer(Resource),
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
    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::Draw {
                count: DrawCount::MeshIndirect { .. },
                ..
            } => "DrawIndirect",
            Self::Draw { .. } => "Draw",
            Self::Compute { .. } => "Compute",
            Self::ComputeIndirect { .. } => "ComputeInd",
            Self::UploadAtlas { .. } => "UploadAtlas",
            Self::CopyImportedBuffers { .. } => "StreamCopy",
            Self::ReadPixels { .. } => "ReadPixels",
            Self::WritePixels { .. } => "WritePixels",
            Self::Dlss(_) => "DLSS",
            Self::BuildClusters { .. } => "BuildCLAS",
            Self::InstantiateClusters { .. } => "InstCLAS",
            Self::MoveClusters { .. } => "MoveCLAS",
            Self::BuildClusterBottom { .. } => "BuildCBLAS",
            Self::BuildBlas { .. } => "BuildBLAS",
            Self::BuildTlas { .. } => "BuildTLAS",
            Self::RayQuery { .. } => "RayQuery",
            Self::TraceRays { .. } => "TraceRays",
            Self::HostRead(_) => "HostRead",
            Self::ExportBuffer(_) => "Export",
            Self::Present(_) => "Present",
            Self::Counters { .. } => "Counters",
        }
    }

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

    pub(crate) fn uses(&self) -> Vec<(Resource, Access)> {
        let mut out = self.program().map_or_else(Vec::new, |p| p.bindings.clone());
        match *self {
            Self::Draw {
                program: _,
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
                if let DrawCount::MeshIndirect { args: r, .. } = count {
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
            Self::CopyImportedBuffers { ref copies } => {
                for c in copies {
                    out.push((c.src, Access::CopySrc));
                    out.push((c.dst, Access::CopyDst));
                }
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
                implicit,
            } => out.extend([
                (records, Access::ClusterBuildInput),
                (count, Access::ClusterBuildInput),
                (vertices, Access::AccelerationInput),
                (indices, Access::AccelerationInput),
                (
                    addresses,
                    if implicit {
                        Access::ClusterBuildOutput
                    } else {
                        Access::ClusterBuildInput
                    },
                ),
                (output, Access::AccelerationWrite),
            ]),
            Self::InstantiateClusters {
                records,
                count,
                vertices,
                templates,
                addresses,
                output,
                implicit,
            } => out.extend([
                (records, Access::ClusterBuildInput),
                (count, Access::ClusterBuildInput),
                (vertices, Access::AccelerationInput),
                (templates, Access::AccelerationRead),
                (
                    addresses,
                    if implicit {
                        Access::ClusterBuildOutput
                    } else {
                        Access::ClusterBuildInput
                    },
                ),
                (output, Access::AccelerationWrite),
            ]),
            Self::MoveClusters {
                records,
                count,
                src,
                addresses,
                output,
                implicit,
            } => out.extend([
                (records, Access::ClusterBuildInput),
                (count, Access::ClusterBuildInput),
                (src, Access::AccelerationRead),
                (
                    addresses,
                    if implicit {
                        Access::ClusterBuildOutput
                    } else {
                        Access::ClusterBuildInput
                    },
                ),
                (output, Access::AccelerationWrite),
            ]),
            Self::BuildClusterBottom {
                record,
                count,
                addresses,
                clusters,
                output,
            } => {
                out.extend([
                    (record, Access::ClusterBuildInput),
                    (addresses, Access::ClusterBuildInput),
                    (clusters, Access::AccelerationRead),
                    (output, Access::AccelerationWrite),
                ]);
                if let Some(count) = count {
                    out.push((count, Access::ClusterBuildInput));
                }
            }
            Self::BuildBlas { ref builds } => {
                let mut inputs = BTreeSet::new();
                for b in builds {
                    inputs.insert(b.vertices);
                    inputs.insert(b.indices);
                }
                out.extend(inputs.into_iter().map(|r| (r, Access::AccelerationInput)));
                out.extend(builds.iter().map(|b| (b.output, Access::AccelerationWrite)));
            }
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
            Self::Present(r) | Self::ExportBuffer(r) => out.push((r, Access::CopySrc)),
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    pub scope: Vec<String>,
    pub pipeline_desc: Option<GraphicsPipelineDesc>,
    pub op: Op,
    pub after: Vec<usize>,
}

/// Custom validation hook invoked during `Graph::compile` so higher layers (e.g. `render`)
/// can enforce domain-specific contracts without embedding them inside `rdg`.
pub type GraphValidator = fn(&super::Graph) -> anyhow::Result<()>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Barrier {
    pub resource: Resource,
    pub from: Vec<Access>,
    pub to: Access,
    pub discard: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub index: usize,
    pub parents: Vec<usize>,
    pub barriers: Vec<Barrier>,
}
