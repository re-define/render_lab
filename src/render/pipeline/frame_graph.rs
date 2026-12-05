//! Render-owned frame products. Logical graph resources carry no scene or viewport semantics.
use crate::rdg::{Graph, Op, Plan, Resource, Storage};
use crate::render::{ExtractionStats, accel::AccelerationFrame, geometry::GeometryFrame};
use anyhow::{Context, Result, ensure};
use std::ops::{Deref, DerefMut};

#[derive(Default)]
pub struct FrameProducts {
    pub final_color: Option<Resource>,
    /// Foreground composited separately from the primary visibility buffer.
    pub(crate) occluding_depth: Option<Resource>,
    pub visibility: Option<Resource>,
    pub depth: Option<Resource>,
    pub motion: Option<Resource>,
}

pub struct FrameGraph {
    pub(crate) material: crate::render::material::bindings::FrameAtlas,
    pub(crate) shadows: crate::render::lighting::shadows::ShadowFrame,
    pub(crate) lights: crate::render::lights::LightBindings,
    pub(crate) residency: crate::render::pipeline::stream_resources::FrameResidency,
    pub(in crate::render) page_refs: std::collections::HashMap<(u64, usize), Resource>,
    pub(crate) graph: Graph,
    pub(crate) geometry: GeometryFrame,
    pub(crate) accel: AccelerationFrame,
    pub(crate) products: FrameProducts,
    pub(crate) build_stages_us: std::collections::BTreeMap<&'static str, u64>,
    present: Option<Resource>,
}
impl FrameGraph {
    pub(crate) fn profile_start() -> Option<std::time::Instant> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        ENABLED
            .get_or_init(|| std::env::var_os("RENDER_LAB_PROFILE_GRAPH").is_some())
            .then(std::time::Instant::now)
    }
    pub(crate) fn profile_end(&mut self, name: &'static str, start: Option<std::time::Instant>) {
        if let Some(start) = start {
            *self.build_stages_us.entry(name).or_default() += start.elapsed().as_micros() as u64;
        }
    }
    pub fn new(extent: [u32; 2]) -> Self {
        Self {
            shadows: Default::default(),
            material: Default::default(),
            graph: Graph::new(extent),
            lights: Default::default(),
            residency: Default::default(),
            page_refs: Default::default(),
            geometry: Default::default(),
            accel: Default::default(),
            products: FrameProducts::default(),
            build_stages_us: Default::default(),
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
        self.compile_with(None, false)
    }
    pub(crate) fn compile_with(
        mut self,
        compiler: Option<&mut crate::rdg::Compiler>,
        gpu_only: bool,
    ) -> Result<FramePlan> {
        let skin_pages = std::mem::take(&mut self.geometry.skins).finish(&mut self.graph);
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
            ensure!(!gpu_only, "a headless frame cannot request presentation");
            ensure!(
                selected == output,
                "final output changed after selection for presentation"
            );
            self.graph
                .pass("Present swapchain image", Op::Present(output));
        } else if gpu_only {
            self.graph
                .pass("Export final color", Op::ExportBuffer(output));
        } else {
            self.graph.pass("Capture viewport", Op::HostRead(output));
        }
        let capture_output = self
            .graph
            .passes
            .iter()
            .any(|p| matches!(p.op, Op::HostRead(r) if r == output));
        ensure!(
            !(gpu_only && capture_output),
            "a GPU-only output cannot request pixel readback"
        );
        if let Some(atlas) = self.material.material_atlas {
            self.graph.prefer_local_buffer(atlas);
        }
        self.residency.validate(&self.graph)?;
        Ok(FramePlan {
            residency: self.residency,
            stamp: Default::default(),
            pipeline_warmup: None,
            commands: self.graph.compile_frame_with(compiler)?,
            output,
            capture_output,
            skin_pages,
            region_model_rows: self.geometry.region_model_rows,
            shadow_proxy_pages: self.shadows.shadow_proxy_pages,
            instance_visits: self.geometry.instance_visits,
            material_atlas: self.material.material_atlas,
            atlas_build: self.material.atlas_build,
            build_stages_us: self.build_stages_us,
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
    pub(crate) residency: crate::render::pipeline::stream_resources::FrameResidency,
    pub(crate) stamp: FrameStamp,
    pub(crate) pipeline_warmup: Option<crate::rhi::PipelineWarmup>,
    pub(crate) commands: Plan,
    pub(crate) output: Resource,
    pub(crate) capture_output: bool,
    pub(crate) skin_pages: Vec<Resource>,
    pub(crate) region_model_rows: usize,
    pub(crate) shadow_proxy_pages: usize,
    pub(crate) instance_visits: usize,
    pub(crate) material_atlas: Option<Resource>,
    pub(crate) atlas_build: (u64, usize),
    pub(crate) build_stages_us: std::collections::BTreeMap<&'static str, u64>,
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
