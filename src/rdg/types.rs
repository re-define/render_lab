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
    ImageView {
        parent: Resource,
        range: ImageRange,
    },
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
    pub(super) fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::Depth | Self::Rg16Float | Self::Rgba8 => 4,
            Self::Visibility => 8,
            Self::Rgba32Float => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub extent: [u32; 2],
    pub format: ImageFormat,
    pub mip_levels: u32,
    pub array_layers: u32,
}

impl ImageDesc {
    pub const fn new(extent: [u32; 2], format: ImageFormat) -> Self {
        Self {
            extent,
            format,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    pub const fn with_mips(mut self, mip_levels: u32) -> Self {
        self.mip_levels = mip_levels;
        self
    }

    pub fn max_mips(self) -> u32 {
        let max_dim = self.extent[0].max(self.extent[1]);
        if max_dim == 0 {
            0
        } else {
            32 - max_dim.leading_zeros()
        }
    }

    pub const fn mip_extent(self, mip: u32) -> [u32; 2] {
        if mip >= 32 {
            [1, 1]
        } else {
            let w = self.extent[0] >> mip;
            let h = self.extent[1] >> mip;
            [if w > 1 { w } else { 1 }, if h > 1 { h } else { 1 }]
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageRange {
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

impl ImageRange {
    pub const fn full(desc: ImageDesc) -> Self {
        Self {
            base_mip: 0,
            mip_count: desc.mip_levels,
            base_layer: 0,
            layer_count: desc.array_layers,
        }
    }

    pub const fn mip(mip: u32) -> Self {
        Self {
            base_mip: mip,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        }
    }

    pub fn in_bounds(self, desc: ImageDesc) -> bool {
        self.mip_count > 0
            && self.layer_count > 0
            && self
                .base_mip
                .checked_add(self.mip_count)
                .is_some_and(|end| end <= desc.mip_levels)
            && self
                .base_layer
                .checked_add(self.layer_count)
                .is_some_and(|end| end <= desc.array_layers)
    }

    pub fn overlaps(self, other: Self) -> bool {
        let mip_end = self.base_mip.saturating_add(self.mip_count);
        let other_mip_end = other.base_mip.saturating_add(other.mip_count);
        let layer_end = self.base_layer.saturating_add(self.layer_count);
        let other_layer_end = other.base_layer.saturating_add(other.layer_count);
        self.base_mip < other_mip_end
            && other.base_mip < mip_end
            && self.base_layer < other_layer_end
            && other.base_layer < layer_end
    }

    pub(crate) fn coalesce(self, other: Self) -> Option<Self> {
        if self.base_layer == other.base_layer && self.layer_count == other.layer_count {
            if self.base_mip.saturating_add(self.mip_count) == other.base_mip {
                return Some(Self {
                    mip_count: self.mip_count + other.mip_count,
                    ..self
                });
            }
            if other.base_mip.saturating_add(other.mip_count) == self.base_mip {
                return Some(Self {
                    base_mip: other.base_mip,
                    mip_count: self.mip_count + other.mip_count,
                    ..self
                });
            }
        }
        if self.base_mip == other.base_mip && self.mip_count == other.mip_count {
            if self.base_layer.saturating_add(self.layer_count) == other.base_layer {
                return Some(Self {
                    layer_count: self.layer_count + other.layer_count,
                    ..self
                });
            }
            if other.base_layer.saturating_add(other.layer_count) == self.base_layer {
                return Some(Self {
                    base_layer: other.base_layer,
                    layer_count: self.layer_count + other.layer_count,
                    ..self
                });
            }
        }
        None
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
    Mesh,
    MeshFragment,
    Fragment,
    ComputeRead,
    ComputeSample,
    ComputeWrite,
    /// The dispatch initializes each location before it reads it. No prior contents are consumed.
    ComputeWriteThenRead,
    ComputeReadWrite,
    ImageRead,
    ImageWrite,
    ImageReadWrite,
    SdkImageRead,
    SdkImageWrite,
    Indirect,
    ColorClear,
    ColorLoad,
    DepthClear,
    DepthLoad,
    /// Test against an existing depth attachment while preserving its contents.
    DepthRead,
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
                | Self::ComputeWriteThenRead
                | Self::ComputeReadWrite
                | Self::ImageWrite
                | Self::ImageReadWrite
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

    pub(super) fn reads(self) -> bool {
        !matches!(
            self,
            Self::ComputeWrite
                | Self::ComputeWriteThenRead
                | Self::ImageWrite
                | Self::SdkImageWrite
                | Self::ColorClear
                | Self::DepthClear
                | Self::CopyDst
                | Self::AccelerationWrite
                | Self::RayWrite
        )
    }
}

/// Color attachment formats supported by a programmable mesh raster pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RasterColor {
    #[default]
    Rgba8,
    Rgba32Float,
}

impl From<RasterColor> for ImageFormat {
    fn from(color: RasterColor) -> Self {
        match color {
            RasterColor::Rgba8 => Self::Rgba8,
            RasterColor::Rgba32Float => Self::Rgba32Float,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RasterBlend {
    #[default]
    Replace,
    /// Straight-alpha source over destination, including the destination alpha.
    SourceOver,
    /// Add source and destination component-wise (ONE, ONE).
    Additive,
}

/// Single-color, single-sample rasterization with a D32 reverse-Z depth test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RasterState {
    pub color: RasterColor,
    pub blend: RasterBlend,
    pub depth_write: bool,
}

impl Default for RasterState {
    fn default() -> Self {
        Self {
            color: RasterColor::Rgba8,
            blend: RasterBlend::Replace,
            depth_write: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shader {
    Compute(&'static [u8]),
    Mesh(&'static [u8], &'static [u8]),
    /// Mesh / fragment stages producing a floating-point color at location zero.
    MeshRaster(&'static [u8], &'static [u8], RasterState),
    ClusterShadows(&'static [u8], &'static [u8], &'static [u8]),
    /// Generation, miss, cluster coverage any-hit, and material closest-hit.
    ClusterRays(&'static [u8], &'static [u8], &'static [u8], &'static [u8]),
    RayTracing(&'static [u8], &'static [u8], &'static [u8]),
}

impl Shader {
    pub(crate) fn depth_writes(self) -> bool {
        !matches!(
            self,
            Self::MeshRaster(
                _,
                _,
                RasterState {
                    depth_write: false,
                    ..
                }
            )
        )
    }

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
    Mesh([u32; 3]),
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

    pub(super) fn uses(&self) -> Vec<(Resource, Access)> {
        let mut out = self.program().map_or_else(Vec::new, |p| p.bindings.clone());
        match *self {
            Self::Draw {
                ref program,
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
                    } else if program.shader.depth_writes() {
                        Access::DepthLoad
                    } else {
                        Access::DepthRead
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
    pub op: Op,
    pub after: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Barrier {
    pub resource: Resource,
    pub from: Vec<Access>,
    pub to: Access,
    pub range: Option<ImageRange>,
    pub discard: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub index: usize,
    pub parents: Vec<usize>,
    pub barriers: Vec<Barrier>,
}
