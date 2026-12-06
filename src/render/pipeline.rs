pub(crate) mod composition;
pub(in crate::render) mod frame_graph;
pub mod modules;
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
        particles, post,
        scene::{Camera, RenderScene, Snapshot},
        visibility::{self, ResolveInputs, SurfaceRecords, VisibilityTargets, raster_plain},
    },
};
use anyhow::Result;
pub use frame_graph::{FrameGraph, FramePlan, FrameProducts};
use glam::{Mat4, Vec3};
pub use modules::{
    AlgorithmMeta, BackdropSlot, BlackboardSlot, DepthSlot, DisplayColorSlot, EffectAlgorithm,
    EffectStage, FrameBlackboard, HdrColorSlot, MotionSlot, NullParticleAlgorithm,
    ParticleAlgorithm, ParticleEffectAdapter, ParticleStatsSlot, PipelineModules, RenderAlgorithm,
    RenderModuleKind, VisibilitySlot,
};
use std::cell::Cell;
use std::sync::Arc;

/// Mutable inputs used together only while submitting geometry.
pub struct DrawContext {
    pub(in crate::render) outlines: Vec<(super::MeshId, SurfaceBuffers, crate::scene::InkStyle)>,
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
    pub modules: PipelineModules,
}
impl Default for VisibilityRenderer {
    fn default() -> Self {
        Self {
            selection: Arc::new(AllTriangles),
            modules: PipelineModules::default(),
        }
    }
}
impl VisibilityRenderer {
    pub fn with_modules(mut self, modules: PipelineModules) -> Self {
        self.modules = modules;
        self
    }

    pub(crate) fn build_with_atlas(&self, s: &Snapshot, atlas: Arc<Atlas>) -> Result<FrameGraph> {
        build_frame_with_modules(
            s,
            atlas,
            &self.modules,
            |g, t| self.draw_subset(g, t, s, |_| true),
            |_, _| Ok(FrameLighting::default()),
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
    }

    pub(crate) fn prewarm_base_shaders(shaders: &mut Vec<Shader>) {
        visibility::prewarm(shaders);
        transparency::prewarm(shaders);
        geometry::prewarm(shaders);
        post::prewarm(shaders);
    }

    pub(crate) fn prewarm_visibility_shaders(shaders: &mut Vec<Shader>) {
        Self::prewarm_base_shaders(shaders);
        material::prewarm(shaders);
        lighting::shadows::prewarm(shaders);
        particles::prewarm(shaders);
    }
}

impl Technique for VisibilityRenderer {
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        Self::prewarm_base_shaders(shaders);
        self.modules.prewarm_shaders(shaders);
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        self.build_with_atlas(s, Atlas::cached(&s.scene)?)
    }
}

/// Scene-space effects operate at render resolution and must honor the color encoding.
#[derive(Clone, Copy)]
pub struct SceneLayers {
    pub ids: Resource,
    pub depth: Resource,
    pub color: Resource,
    pub has_backdrop: bool,
}
/// Display-space effects operate on packed output after reconstruction and tone mapping.
/// Visibility and depth keep their original render resolution.
#[derive(Clone, Copy)]
pub(crate) struct DisplayLayers {
    pub objects: Resource,
    pub ids: Resource,
    pub depth: Resource,
    pub color: Resource,
}
pub(crate) enum InkFilter {
    Scene,
    Selection(crate::scene::Id),
    Explicit,
    Authored,
}
impl DisplayLayers {
    pub(crate) fn ink(
        self,
        g: &mut FrameGraph,
        width: f32,
        relative_depth: f32,
        filter: InkFilter,
    ) {
        use crate::rdg::{Access, Dispatch, Op, PassPhase};
        let [w, h] = g.output_extent();
        let (mode, id) = match filter {
            InkFilter::Scene => (0, 0),
            InkFilter::Selection(id) => (1, id),
            InkFilter::Explicit => (2, 0),
            InkFilter::Authored => (3, 0),
        };
        let bindings = vec![
            (self.ids, Access::ComputeSample),
            (self.depth, Access::ComputeSample),
            (self.color, Access::ComputeReadWrite),
            (self.objects, Access::ComputeRead),
        ];
        let shader: &'static [u8] = crate::render::spirv!("outline_image.comp");
        let params = [
            w,
            h,
            width.to_bits(),
            relative_depth.to_bits(),
            id as u32,
            (id >> 32) as u32,
            mode,
        ];
        g.pass_in(
            PassPhase::Overlay,
            if mode == 1 {
                "Selection outline"
            } else {
                "Image-space outlines"
            },
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(shader),
                    bindings,
                    push: bytemuck::cast_slice(&params).to_vec(),
                },
                groups: [w.div_ceil(8), h.div_ceil(8), 1],
            },
        );
    }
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
    let modules = PipelineModules::default();
    build_frame_with_modules(s, atlas, &modules, build, lighting, scene, display)
}

pub(crate) fn build_frame_with_modules(
    s: &Snapshot,
    atlas: Arc<Atlas>,
    modules: &PipelineModules,
    build: impl FnOnce(&mut FrameGraph, &mut DrawContext) -> Result<()>,
    lighting: impl FnOnce(&mut FrameGraph, ResolveInputs) -> Result<FrameLighting>,
    scene: impl FnOnce(&mut FrameGraph, SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    build_frame_with_staged_modules(s, atlas, modules, build, lighting, None, scene, display)
}

type BackdropDraw = Box<dyn FnOnce(&mut FrameGraph, SceneLayers) -> bool>;
type SkyBackdrop = (lighting::Backdrop, (Resource, Resource));

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_frame_with_staged_modules(
    s: &Snapshot,
    atlas: Arc<Atlas>,
    modules: &PipelineModules,
    build: impl FnOnce(&mut FrameGraph, &mut DrawContext) -> Result<()>,
    lighting: impl FnOnce(&mut FrameGraph, ResolveInputs) -> Result<FrameLighting>,
    backdrop: Option<BackdropDraw>,
    scene: impl FnOnce(&mut FrameGraph, SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    let mut g = FrameGraph::for_scene(s)?;
    g.display_extent = (s.output_extent() != s.extent).then(|| s.output_extent());
    let mut t = DrawContext {
        outlines: Vec::new(),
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
    if !t.outlines.is_empty() {
        let defaults = super::outline::Settings::configured()?;
        let view =
            super::outline::view(&mut g, s, defaults.width_pixels, defaults.geometry_bias_ndc);
        for (mesh, surface, mode) in t.outlines.drain(..) {
            super::outline::draw(&mut g, &t.targets, view, s, (mesh, surface), mode)?;
        }
    }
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
    g.blackboard.publish::<VisibilitySlot>(inputs);
    g.blackboard.publish::<DepthSlot>(depth);
    if let Some(motion) = inputs.motion {
        g.blackboard.publish::<MotionSlot>(motion);
    }
    let lighting = lighting(&mut g, inputs)?;
    let color = modules
        .material
        .shade(&mut g, s, inputs, atlas, t.background, &lighting)?;
    g.blackboard.publish::<HdrColorSlot>(color);
    g.products.visibility = Some(inputs.ids);
    if let Some(counted) = g.geometry.counted_region_surfaces.take() {
        counted.count(&mut g, inputs.ids);
    }
    g.products.depth = Some(depth);
    g.products.motion = inputs.motion;
    let mut scene_layers = SceneLayers {
        ids: inputs.ids,
        depth,
        color,
        has_backdrop: false,
    };
    // Canonical ordered scene stages:
    // 1. Shadows -> 2. Sky backdrop -> 3. Reflections -> 4. Particles -> 5. Atmosphere -> 6. Transparency
    for shadow in &modules.shadows {
        shadow.apply(&mut g, s, scene_layers)?;
    }
    for effect in modules
        .effects
        .iter()
        .filter(|e| e.stage() == EffectStage::Shadows)
    {
        effect.execute(&mut g, s, scene_layers)?;
    }
    if let Some(draw_backdrop) = backdrop {
        scene_layers.has_backdrop = draw_backdrop(&mut g, scene_layers);
    }
    g.blackboard
        .publish::<BackdropSlot>(scene_layers.has_backdrop);
    for effect in modules
        .effects
        .iter()
        .filter(|e| e.stage() == EffectStage::Reflections)
    {
        effect.execute(&mut g, s, scene_layers)?;
    }
    scene(&mut g, scene_layers)?;
    let has_particle_effect = modules
        .effects
        .iter()
        .any(|e| e.stage() == EffectStage::Particles);
    for effect in modules
        .effects
        .iter()
        .filter(|e| e.stage() == EffectStage::Particles)
    {
        effect.execute(&mut g, s, scene_layers)?;
    }
    if !has_particle_effect {
        modules
            .particles
            .render_particles(&mut g, s, scene_layers)?;
    }
    for effect in modules
        .effects
        .iter()
        .filter(|e| e.stage() == EffectStage::Atmosphere)
    {
        effect.execute(&mut g, s, scene_layers)?;
    }
    transparency::composite(&mut g, s, inputs, color, atlas, &blended)?;
    let reconstructed = if let Some(post_algo) = &modules.post_override {
        anyhow::ensure!(
            s.extent == s.output_extent() || post_algo.supports_upscaling(),
            "post_override '{}' does not support upscaling from {:?} to {:?}",
            post_algo.meta().id,
            s.extent,
            s.output_extent()
        );
        if let Some((motion, frame)) = inputs.motion.zip(s.temporal.as_ref()) {
            let post_inputs = post::Inputs {
                color,
                depth,
                motion,
            };
            post_algo.resolve(&mut g, frame, post_inputs)?
        } else {
            post::Output::SceneRadiance(color)
        }
    } else if let Some((motion, frame)) = inputs
        .motion
        .zip(s.temporal.as_ref())
        .filter(|(_, f)| f.has_post())
    {
        let post_inputs = post::Inputs {
            color,
            depth,
            motion,
        };
        post::resolve(&mut g, frame, post_inputs)?
    } else {
        post::Output::SceneRadiance(color)
    };
    let color = match reconstructed {
        post::Output::SceneRadiance(radiance) => modules.tone_map.apply(&mut g, s, radiance),
        post::Output::DisplayDebug(packed) => packed,
    };
    g.blackboard.publish::<DisplayColorSlot>(color);
    let output = DisplayLayers {
        ids: inputs.ids,
        objects: inputs.objects,
        depth,
        color,
    };
    display(&mut g, output)?;
    let object_ink = s.scene.image_inks != 0 || s.region_proxies.iter().any(|b| b.image_ink);
    if object_ink || (g.material.default_ink && !g.material.scene_ink) {
        let filter = if g.material.scene_ink {
            InkFilter::Explicit
        } else {
            InkFilter::Authored
        };
        let defaults = super::outline::Settings::configured()?;
        output.ink(
            &mut g,
            defaults.width_pixels,
            defaults.relative_depth_step,
            filter,
        );
    }
    if let Some(id) = s.selected {
        let defaults = super::outline::Settings::configured()?;
        output.ink(
            &mut g,
            defaults.width_pixels,
            defaults.relative_depth_step,
            InkFilter::Selection(id),
        );
    }
    g.set_output(color);
    Ok(g)
}

#[cfg(test)]
pub(crate) fn build_lit_surfaces(
    s: &Snapshot,
    surfaces: Vec<PosedSurface<'_>>,
    layers: Vec<AddLight<'_>>,
    shadow_rays: bool,
    overlay: OverlayFn,
) -> Result<FrameGraph> {
    let modules = PipelineModules::default();
    build_lit_surfaces_with_pipeline(s, &modules, surfaces, layers, shadow_rays, overlay)
}

pub(crate) fn build_lit_surfaces_with_pipeline(
    s: &Snapshot,
    modules: &PipelineModules,
    surfaces: Vec<PosedSurface<'_>>,
    layers: Vec<AddLight<'_>>,
    shadow_rays: bool,
    overlay: OverlayFn,
) -> Result<FrameGraph> {
    build_modules_with_pipeline(
        s,
        modules,
        |g, t| {
            g.accel.request_ray_proxies |= shadow_rays;
            g.geometry.instance_visits += surfaces.len();
            geometry::draw_surfaces(g, t, s, surfaces)
        },
        layers,
        |_, _| Ok(()),
        |g, view| overlay(g, s, view.ids, view.color),
    )
}
pub(crate) fn build_modules_with_pipeline(
    s: &Snapshot,
    modules: &PipelineModules,
    geometry: impl FnOnce(&mut FrameGraph, &mut crate::render::DrawContext) -> Result<()>,
    layers: Vec<AddLight<'_>>,
    scene: impl FnOnce(&mut FrameGraph, crate::render::SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, crate::render::DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    let layers = lighting::order(layers, &s.materials)?;
    let sky: std::rc::Rc<Cell<Option<SkyBackdrop>>> = std::rc::Rc::new(Cell::new(None));
    let sky_read = sky.clone();
    build_frame_with_staged_modules(
        s,
        Atlas::cached(&s.scene)?,
        modules,
        geometry,
        move |g, inputs| {
            let (light, environment) = lighting::evaluate(g, inputs, s, layers)?;
            if let Some((resources, Some(draw))) = environment {
                sky.set(Some((draw, resources)));
            }
            Ok(light)
        },
        Some(Box::new(move |g, layers| {
            if let Some((draw, resources)) = sky_read.get() {
                draw(g, layers.ids, layers.color, resources);
                true
            } else {
                false
            }
        })),
        scene,
        display,
    )
}

#[cfg(test)]
pub(crate) fn build_modules(
    s: &Snapshot,
    geometry: impl FnOnce(&mut FrameGraph, &mut crate::render::DrawContext) -> Result<()>,
    layers: Vec<AddLight<'_>>,
    scene: impl FnOnce(&mut FrameGraph, crate::render::SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, crate::render::DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    let modules = PipelineModules::default();
    build_modules_with_pipeline(s, &modules, geometry, layers, scene, display)
}
