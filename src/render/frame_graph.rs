//! Render-owned frame products. Logical graph resources carry no scene or viewport semantics.
use super::{ExtractionStats, geometry::SkinBatches, rays};
use crate::rdg::{Graph, Op, Plan, Resource, Storage};
use anyhow::{Context, Result, ensure};
use std::ops::{Deref, DerefMut};

#[derive(Clone, Copy, Default)]
pub(crate) struct RayShadowHints {
    pub indirect: bool,
    pub scene_lights: bool,
    pub pipeline_rays: bool,
}

#[derive(Default)]
pub struct FrameProducts {
    pub(crate) district_holes: Option<Resource>,
    pub(crate) stream_reads: usize,
    pub(crate) stream_copies: usize,
    pub(crate) shadow_updates_reserved: u32,
    pub(crate) counted_region_surfaces: Option<super::clusters::count_visible::CountedSurfaces>,
    pub final_color: Option<Resource>,
    pub visibility: Option<Resource>,
    pub depth: Option<Resource>,
    pub motion: Option<Resource>,
    /// Final posed triangle inputs, in draw order, before optional acceleration builds.
    pub ray_surfaces: Vec<super::RaySurface>,
    /// Already-posed GPU-skinned `SurfaceBuffers` keyed by `RenderInstance::id` for GPU VSM shadow casters.
    pub(crate) skinned_surfaces:
        std::collections::BTreeMap<crate::scene::Id, super::SurfaceBuffers>,
    /// None preserves current poses for callers that have not declared shadow coverage.
    pub(crate) skinned_shadow_views: Option<Vec<super::vsm::VsmConfig>>,
    pub(crate) culled_skinned: std::collections::BTreeSet<crate::scene::Id>,
    /// Shared packed `[u32; 3]` ray index buffers within a frame keyed by `(faces_resource, tri_count)`.
    pub(crate) ray_indices: std::collections::BTreeMap<(Resource, u32), Resource>,
    /// Visual and occlusion TLAS may reference the same BLAS within a frame.
    pub(crate) ray_meshes:
        std::collections::BTreeMap<(Resource, u32, Resource, Resource, u32), Resource>,
    pub(crate) request_ray_proxies: bool,
    pub(crate) ray_shadow_hints: Option<RayShadowHints>,
    pub(crate) cluster_shadow: Option<rays::ClusterShadow>,
    pub(crate) material_atlas: Option<Resource>,
    pub(crate) atlas_build: (u64, usize),
    pub(crate) region_model_rows: usize,
    pub(crate) shadow_proxy_pages: usize,
    pub(crate) instance_visits: usize,
}

pub struct FrameGraph {
    pub(crate) residency: super::stream_resources::FrameResidency,
    pub(super) page_refs: std::collections::HashMap<(u64, usize), Resource>,
    pub(crate) graph: Graph,
    pub(super) skins: SkinBatches,
    pub(crate) products: FrameProducts,
    pub(crate) gpu_poses: std::collections::BTreeMap<crate::scene::Id, [Option<Resource>; 2]>,
    present: Option<Resource>,
}
impl FrameGraph {
    pub fn new(extent: [u32; 2]) -> Self {
        Self {
            graph: Graph::new(extent),
            residency: Default::default(),
            page_refs: Default::default(),
            skins: SkinBatches::default(),
            products: FrameProducts::default(),
            gpu_poses: Default::default(),
            present: None,
        }
    }
    /// Create a scene graph and prepare the geometry deformations carried by its snapshot.
    pub fn for_scene(s: &super::Snapshot) -> Result<Self> {
        let mut g = Self::new(s.extent);
        for prepare in s.scene.components.deformers.values() {
            prepare(&mut g, s)?;
        }
        Ok(g)
    }
    pub fn products(&self) -> &FrameProducts {
        &self.products
    }
    /// Select the BGRA display buffer or the explicit byte buffer of an offscreen probe.
    pub fn set_output(&mut self, resource: Resource) {
        self.products.final_color = Some(resource);
    }
    pub fn present(&mut self) -> Result<Resource> {
        let output = self
            .products
            .final_color
            .context("frame has no final color")?;
        self.present = Some(output);
        Ok(output)
    }
    pub fn compile(self) -> Result<FramePlan> {
        self.compile_with(None)
    }
    pub(crate) fn compile_with(
        mut self,
        compiler: Option<&mut crate::rdg::Compiler>,
    ) -> Result<FramePlan> {
        let skin_pages = std::mem::take(&mut self.skins).finish(&mut self.graph);
        let output = self
            .products
            .final_color
            .context("frame has no explicit output")?;
        let [w, h] = self.output_extent();
        let bytes = u64::from(w) * u64::from(h);
        ensure!(
            matches!(self.resources.get(output.0), Some((_, Storage::Buffer{bytes:size,..})) if (*size as u64)/4>=bytes),
            "frame output must be a buffer covering the output extent"
        );
        ensure!(
            self.graph.host_readable_buffer(output),
            "select an owned output buffer for the frame"
        );
        ensure!(
            !self
                .graph
                .passes
                .iter()
                .any(|pass| matches!(pass.op, Op::Present(_))),
            "select presentation through FrameGraph::present"
        );
        if let Some(selected) = self.present {
            ensure!(
                selected == output,
                "final output changed after selection for presentation"
            );
            self.graph
                .pass("Present swapchain image", Op::Present(output));
        } else {
            self.graph.pass("Capture viewport", Op::HostRead(output));
        }
        if let Some(atlas) = self.products.material_atlas {
            self.graph.prefer_local_buffer(atlas);
        }
        self.residency.validate(&self.graph)?;
        Ok(FramePlan {
            residency: self.residency,
            stamp: Default::default(),
            pipeline_warmup: None,
            commands: self.graph.compile_frame_with(compiler)?,
            output,
            skin_pages,
            region_model_rows: self.products.region_model_rows,
            shadow_proxy_pages: self.products.shadow_proxy_pages,
            instance_visits: self.products.instance_visits,
            material_atlas: self.products.material_atlas,
            atlas_build: self.products.atlas_build,
            build_ms: 0.,
            main_ms: 0.,
            extract_ms: 0.,
            extraction: Default::default(),
        })
    }
}
impl Deref for FrameGraph {
    type Target = Graph;
    fn deref(&self) -> &Graph {
        &self.graph
    }
}
impl DerefMut for FrameGraph {
    fn deref_mut(&mut self) -> &mut Graph {
        &mut self.graph
    }
}
/// Monotonic CPU timestamps travel with their admitted render snapshot.
#[derive(Default, Clone, Copy)]
pub(crate) struct FrameStamp {
    pub tick_id: u64,
    pub snapshot_id: u64,
    pub skipped_ticks: u64,
    pub has_secondary: bool,
    pub generation: u64,
    pub origin: Option<std::time::Instant>,
    pub tick_started: Option<std::time::Instant>,
    pub snapshot_ready: Option<std::time::Instant>,
    pub render_dequeued: Option<std::time::Instant>,
    pub plan_ready: Option<std::time::Instant>,
}
pub struct FramePlan {
    pub(crate) residency: super::stream_resources::FrameResidency,
    pub(crate) stamp: FrameStamp,
    pub(crate) pipeline_warmup: Option<crate::rhi::PipelineWarmup>,
    pub(crate) commands: Plan,
    pub(crate) output: Resource,
    pub(crate) skin_pages: Vec<Resource>,
    pub(crate) region_model_rows: usize,
    pub(crate) shadow_proxy_pages: usize,
    pub(crate) instance_visits: usize,
    pub(crate) material_atlas: Option<Resource>,
    pub(crate) atlas_build: (u64, usize),
    pub(crate) build_ms: f64,
    pub(crate) main_ms: f64,
    pub(crate) extract_ms: f64,
    pub(crate) extraction: ExtractionStats,
}
impl Deref for FramePlan {
    type Target = Plan;
    fn deref(&self) -> &Plan {
        &self.commands
    }
}
