pub(crate) mod composition;
pub(in crate::render) mod frame_graph;
pub(crate) mod stream_resources;
pub(in crate::render) mod transparency;
use crate::render::lighting::{AddLight, OverlayFn};
use crate::{
    rdg::{Resource, Shader, Storage},
    render::{
        accel,
        geometry::{self, AllTriangles, GeometrySelection, PosedSurface, SurfaceBuffers},
        lighting::{self, FrameLighting},
        material::{self, MaterialBindings, atlas::Atlas},
        post,
        scene::{Camera, RenderScene, Snapshot},
        visibility::{self, ResolveInputs, SurfaceRecords, VisibilityTargets, raster_plain},
    },
};
use anyhow::Result;
pub use frame_graph::{FrameGraph, FramePlan, FrameProducts};
use glam::{Mat4, Vec3};
use std::cell::Cell;
use std::sync::Arc;

/// Mutable inputs used together only while submitting geometry.
pub(crate) struct DrawContext {
    pub(crate) targets: VisibilityTargets,
    pub(crate) records: SurfaceRecords,
    pub(crate) materials: MaterialBindings,
    pub(crate) background: u32,
    pub(in crate::render) blended: Vec<transparency::BlendSurface>,
}

pub trait Technique: Send + Sync {
    fn build(&self, snapshot: &Snapshot) -> Result<FrameGraph>;
    /// Variants known at scene load, including passes that appear only after streaming.
    fn prewarm_shaders(&self, _shaders: &mut Vec<crate::rdg::Shader>) {}
    fn residency_views(&self, camera: Camera, sources: &mut Vec<Vec3>) {
        sources.push(camera.eye());
    }
    /// Prepare an optional feature before publishing the scene setting that makes it visible.
    fn prepare_feature(
        &self,
        _feature: &str,
        _world: &crate::scene::World,
        _tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        Ok(())
    }
    /// Version of accumulated final color. A color-only change preserves geometry motion history.
    fn color_revision(&self, _scene: &RenderScene) -> u64 {
        0
    }
    /// Request surface motion even when the post-processing backend is disabled.
    fn needs_surface_motion(&self, _snapshot: &Snapshot) -> bool {
        false
    }
    fn accepts_temporal_inputs(&self, _snapshot: &Snapshot) -> bool {
        true
    }
}
/// Ordinary geometry front end for the visibility renderer.
pub type Forward = VisibilityRenderer;
pub struct VisibilityRenderer {
    pub selection: Arc<dyn GeometrySelection>,
}
impl Default for VisibilityRenderer {
    fn default() -> Self {
        Self {
            selection: Arc::new(AllTriangles),
        }
    }
}
impl VisibilityRenderer {
    pub(crate) fn build_with_atlas(&self, s: &Snapshot, atlas: Arc<Atlas>) -> Result<FrameGraph> {
        build_frame_with_post(
            s,
            atlas,
            |g, t| self.draw_subset(g, t, s, |_| true),
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
    }
}

impl VisibilityRenderer {
    pub(crate) fn prewarm_visibility_shaders(shaders: &mut Vec<Shader>) {
        visibility::prewarm(shaders);
        transparency::prewarm(shaders);
        geometry::prewarm(shaders);
        material::prewarm(shaders);
        post::prewarm(shaders);
        lighting::shadows::prewarm(shaders);
    }
}

impl Technique for VisibilityRenderer {
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        Self::prewarm_visibility_shaders(shaders);
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        self.build_with_atlas(s, Atlas::cached(&s.scene)?)
    }
}

/// Scene-space effects operate at render resolution and must honor the color encoding.
#[derive(Clone, Copy)]
pub(crate) struct SceneLayers {
    pub ids: Resource,
    pub depth: Resource,
    pub color: post::ColorInput,
    pub has_backdrop: bool,
}
/// Display-space effects operate on packed output after reconstruction and tone mapping.
/// Visibility and depth keep their original render resolution.
#[derive(Clone, Copy)]
pub(crate) struct DisplayLayers {
    pub ids: Resource,
    pub depth: Resource,
    pub color: Resource,
}
pub(crate) fn build_frame_with_post(
    s: &Snapshot,
    atlas: Arc<Atlas>,
    build: impl FnOnce(&mut FrameGraph, &mut DrawContext) -> Result<()>,
    scene: impl FnOnce(&mut FrameGraph, SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    build_frame_with_lighting(
        s,
        atlas,
        build,
        |_, _| Ok(FrameLighting::default()),
        scene,
        display,
    )
}

pub(crate) fn build_frame_with_lighting(
    s: &Snapshot,
    atlas: Arc<Atlas>,
    build: impl FnOnce(&mut FrameGraph, &mut DrawContext) -> Result<()>,
    lighting: impl FnOnce(&mut FrameGraph, ResolveInputs) -> Result<FrameLighting>,
    scene: impl FnOnce(&mut FrameGraph, SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    let mut g = FrameGraph::for_scene(s)?;
    g.display_extent = (s.output_extent() != s.extent).then(|| s.output_extent());
    let mut t = DrawContext {
        targets: VisibilityTargets {
            ids: g.resource("Visibility IDs", Storage::Color),
            depth: g.resource("Scene depth", Storage::Depth),
            clear: true,
        },
        materials: MaterialBindings::new(&mut g, atlas),
        records: SurfaceRecords::new(s),
        background: 0xff090d13,
        blended: Vec::new(),
    };
    let ray_view = accel::view(s);
    g.accel.request_ray_proxies = ray_view.is_some();
    build(&mut g, &mut t)?;
    if let Some(mode) = ray_view {
        let output = accel::inspect(&mut g, s, mode)?;
        g.set_output(output);
        return Ok(g);
    }
    if t.targets.clear {
        let empty = g.input("Empty vertices", vec![]);
        let idx = g.input("Empty indices", vec![]);
        raster_plain(
            &mut g,
            &mut t.targets,
            s,
            &SurfaceBuffers::new(empty, idx, 0, Mat4::IDENTITY),
            0,
        );
    }
    let depth = t.targets.depth;
    let atlas = t.materials.texture;
    let blended = std::mem::take(&mut t.blended);
    let inputs = visibility::resolve(&mut g, t.records, &t.targets, &mut t.materials, s)?;
    let lighting = lighting(&mut g, inputs)?;
    let color = material::shade(&mut g, s, inputs, atlas, t.background, &lighting)?;
    g.products.visibility = Some(inputs.ids);
    if let Some(counted) = g.geometry.counted_region_surfaces.take() {
        counted.count(&mut g, inputs.ids);
    }
    g.products.depth = Some(depth);
    g.products.motion = inputs.motion;
    let mut color = post::ColorInput {
        resource: color,
        encoding: if lighting.linear_hdr {
            post::ColorEncoding::LinearRgba32
        } else {
            post::ColorEncoding::Bgra8
        },
    };
    scene(
        &mut g,
        SceneLayers {
            ids: inputs.ids,
            depth,
            color,
            has_backdrop: false,
        },
    )?;
    transparency::composite(&mut g, s, inputs, color, atlas, &blended)?;
    if let Some((motion, frame)) = inputs
        .motion
        .zip(s.temporal.as_ref())
        .filter(|(_, f)| f.has_post())
    {
        color = post::resolve(
            &mut g,
            frame,
            post::Inputs {
                color,
                depth,
                motion,
            },
        )?;
    }
    let color = if color.encoding == post::ColorEncoding::LinearRgba32 {
        post::tone_map(&mut g, color.resource)
    } else {
        color.resource
    };
    display(
        &mut g,
        DisplayLayers {
            ids: inputs.ids,
            depth,
            color,
        },
    )?;
    g.set_output(color);
    Ok(g)
}

pub(crate) fn build_lit_surfaces(
    s: &Snapshot,
    surfaces: Vec<PosedSurface<'_>>,
    layers: Vec<AddLight<'_>>,
    hdr: bool,
    shadow_rays: bool,
    overlay: OverlayFn,
) -> Result<FrameGraph> {
    build_modules(
        s,
        |g, t| {
            g.accel.request_ray_proxies |= shadow_rays;
            g.geometry.instance_visits += surfaces.len();
            geometry::draw_surfaces(g, t, s, surfaces)
        },
        layers,
        hdr,
        |_, _| Ok(()),
        |g, view| overlay(g, s, view.ids, view.color),
    )
}
pub(crate) fn build_modules(
    s: &Snapshot,
    geometry: impl FnOnce(&mut FrameGraph, &mut crate::render::DrawContext) -> Result<()>,
    layers: Vec<AddLight<'_>>,
    hdr: bool,
    scene: impl FnOnce(&mut FrameGraph, crate::render::SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, crate::render::DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    let layers = lighting::order(layers, &s.materials)?;
    let sky = Cell::new(None);
    build_frame_with_lighting(
        s,
        Atlas::cached(&s.scene)?,
        geometry,
        |g, inputs| {
            let (light, environment) = lighting::evaluate(g, inputs, s, layers, hdr)?;
            if let Some((resources, Some(draw))) = environment {
                sky.set(Some((draw, resources)));
            }
            Ok(light)
        },
        |g, mut inputs| {
            if let Some((draw, resources)) = sky.get() {
                draw(g, inputs.ids, inputs.color.resource, resources, hdr);
                inputs.has_backdrop = true;
            }
            scene(g, inputs)
        },
        display,
    )
}
