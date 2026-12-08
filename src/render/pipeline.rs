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
    ParticleAlgorithm, ParticleStatsSlot, PipelineModules, RenderAlgorithm, RenderModuleKind,
    ShadowMaskSlot, SurfaceViewSlot, VisibilitySlot,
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
    /// GPU counter labels that must read zero before initial opening-view streaming is considered settled.
    fn convergence_counters(&self) -> &'static [&'static str] {
        &[]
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
        let submit = |g: &mut FrameGraph, t: &mut DrawContext| -> Result<()> {
            if !self.modules.geometry.is_empty() {
                geometry::interface::submit_contributors(&self.modules.geometry, g, t, s)
            } else {
                self.draw_subset(g, t, s, |_| true)
            }
        };
        if self.modules.has_lighting() {
            let need_rays = self.modules.uses_shadow_rays(s);
            let accel = self.modules.accel.as_deref();
            build_modules_with_pipeline_and_atlas(
                s,
                atlas,
                &self.modules,
                |g, t| {
                    g.accel.request_ray_proxies |= need_rays;
                    composition::prepare_core_ray_hints_with_accel(g, s, accel)?;
                    submit(g, t)
                },
                &[],
                Vec::new(),
                |_, _| Ok(()),
                |_, _| Ok(()),
            )
        } else {
            build_frame_with_modules(
                s,
                atlas,
                &self.modules,
                submit,
                |_, _| Ok(FrameLighting::default()),
                |_, _| Ok(()),
                |_, _| Ok(()),
            )
        }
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
    fn needs_surface_motion(&self, snapshot: &Snapshot) -> bool {
        self.modules.needs_surface_motion(snapshot)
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
pub struct DisplayLayers {
    pub objects: Resource,
    pub ids: Resource,
    pub depth: Resource,
    pub color: Resource,
    pub jitter: [f32; 2],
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
            self.jitter[0].to_bits(),
            self.jitter[1].to_bits(),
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
    let modules = PipelineModules::default();
    build_frame_with_modules(
        s,
        atlas,
        &modules,
        build,
        |_, _| Ok(FrameLighting::default()),
        scene,
        display,
    )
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
    let shadow_views: Vec<_> = modules
        .shadows
        .iter()
        .filter_map(|shadow| shadow.caster_coverage())
        .collect();
    if !shadow_views.is_empty() {
        g.geometry.skinned_shadow_views = Some(shadow_views);
    }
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
    // Pre-shade directional shadow mask: compose all pre-shade shadow algorithms into one
    // per-pixel `[0, 1]` ShadowMaskSlot via `min(existing, local)` so multiple shadow sources
    // (e.g. regional static VSM + dynamic skinned VSM) coexist cleanly without darkening GI/IBL.
    let mut pre_shaded_shadows = Vec::new();
    for (idx, shadow) in modules.shadows.iter().enumerate() {
        if let Some(mask) = shadow.build_shadow_mask(&mut g, s, inputs, depth)? {
            if let Some(&existing) = g.blackboard.get::<ShadowMaskSlot>() {
                lighting::shadows::interface::combine_shadow_masks(
                    &mut g, existing, mask, s.extent,
                );
            } else {
                g.blackboard.publish::<ShadowMaskSlot>(mask);
            }
            pre_shaded_shadows.push(idx);
        }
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
    // 1. Post-shade shadows -> 2. Sky backdrop -> 3. Reflections -> 4. Scene hooks -> 5. Particles -> 6. Atmosphere -> 7. Transparency
    for (idx, shadow) in modules.shadows.iter().enumerate() {
        if !pre_shaded_shadows.contains(&idx) {
            shadow.apply(&mut g, s, scene_layers)?;
        }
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
    modules
        .particles
        .render_particles(&mut g, s, scene_layers)?;
    for effect in modules
        .effects
        .iter()
        .filter(|e| e.stage() == EffectStage::Atmosphere)
    {
        effect.execute(&mut g, s, scene_layers)?;
    }
    let resolved_inputs = g
        .blackboard
        .get::<VisibilitySlot>()
        .copied()
        .unwrap_or(inputs);
    let hdr_color = g.blackboard.get::<HdrColorSlot>().copied().unwrap_or(color);
    let depth_buf = g.blackboard.get::<DepthSlot>().copied().unwrap_or(depth);
    transparency::composite(&mut g, s, resolved_inputs, hdr_color, atlas, &blended)?;
    let reconstructed = if let Some(post_algo) = &modules.post_override {
        anyhow::ensure!(
            s.extent == s.output_extent() || post_algo.supports_upscaling(),
            "post_override '{}' does not support upscaling from {:?} to {:?}",
            post_algo.meta().id,
            s.extent,
            s.output_extent()
        );
        if let Some((motion, frame)) = g
            .blackboard
            .get::<MotionSlot>()
            .copied()
            .or(resolved_inputs.motion)
            .zip(s.temporal.as_ref())
        {
            let post_inputs = post::Inputs {
                color: hdr_color,
                depth: depth_buf,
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
        jitter: s.temporal.as_ref().map_or([0.; 2], |f| f.jitter),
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

pub(crate) fn build_lit_surfaces_with_pipeline<'a>(
    s: &'a Snapshot,
    modules: &'a PipelineModules,
    surfaces: Vec<PosedSurface<'a>>,
    layers: Vec<AddLight<'a>>,
    shadow_rays: bool,
    overlay: OverlayFn,
) -> Result<FrameGraph> {
    let mut layers = layers;
    lighting::collect_module_stages(s, modules, &surfaces, &mut layers)?;
    build_modules_with_pipeline(
        s,
        modules,
        |g, t| {
            g.accel.request_ray_proxies |= shadow_rays || modules.uses_shadow_rays(s);
            composition::prepare_core_ray_hints_with_accel(g, s, modules.accel.as_deref())?;
            if !modules.geometry.is_empty() {
                geometry::interface::submit_contributors(&modules.geometry, g, t, s)
            } else {
                g.geometry.instance_visits += surfaces.len();
                geometry::draw_surfaces(g, t, s, surfaces)
            }
        },
        &[],
        layers,
        |_, _| Ok(()),
        |g, view| overlay(g, s, view.ids, view.color),
    )
}
pub(crate) fn build_modules_with_pipeline<'a>(
    s: &'a Snapshot,
    modules: &'a PipelineModules,
    geometry: impl FnOnce(&mut FrameGraph, &mut crate::render::DrawContext) -> Result<()>,
    software_surfaces: &[PosedSurface<'_>],
    layers: Vec<AddLight<'a>>,
    scene: impl FnOnce(&mut FrameGraph, crate::render::SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, crate::render::DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    build_modules_with_pipeline_and_atlas(
        s,
        Atlas::cached(&s.scene)?,
        modules,
        geometry,
        software_surfaces,
        layers,
        scene,
        display,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_modules_with_pipeline_and_atlas<'a>(
    s: &'a Snapshot,
    atlas: Arc<Atlas>,
    modules: &'a PipelineModules,
    geometry: impl FnOnce(&mut FrameGraph, &mut crate::render::DrawContext) -> Result<()>,
    software_surfaces: &[PosedSurface<'_>],
    mut layers: Vec<AddLight<'a>>,
    scene: impl FnOnce(&mut FrameGraph, crate::render::SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, crate::render::DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    lighting::collect_module_stages(s, modules, software_surfaces, &mut layers)?;
    let deferred_stack = modules.has_lighting()
        || layers.iter().any(|l| {
            matches!(
                l.output(),
                lighting::Signal::Direct
                    | lighting::Signal::RawDirect
                    | lighting::Signal::IndirectDiffuse
                    | lighting::Signal::Environment
            )
        });
    let layers = lighting::order(layers, &s.materials)?;
    let sky: std::rc::Rc<Cell<Option<SkyBackdrop>>> = std::rc::Rc::new(Cell::new(None));
    let sky_read = sky.clone();
    build_frame_with_staged_modules(
        s,
        atlas,
        modules,
        geometry,
        move |g, inputs| {
            let (light, environment) = lighting::evaluate(g, inputs, s, layers, deferred_stack)?;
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
