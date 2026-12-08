//! Independent light producers attach named inputs to material bins after visibility.
pub mod direct;
pub mod ibl;
pub mod restir;
pub mod shadows;
use crate::render::FrameGraph;
use crate::{
    rdg::{Access, Resource},
    render::{
        Camera, Forward, LightingInput, MaterialPrograms, PosedSurface, RenderScene, ResolveInputs,
        Snapshot, Technique,
    },
    scene::{Shading, World},
};
use anyhow::Result;
use std::sync::{Arc, OnceLock};

pub const COMPOSITION_SETTING: &str = "lab.composition";

pub fn layer_enabled(settings: Option<&serde_json::Value>, layer: &str) -> bool {
    settings
        .and_then(|v| v.get(layer))
        .and_then(|v| v.as_bool())
        .unwrap_or(true)
}

pub fn enabled_in_world(world: &World, layer: &str) -> bool {
    layer_enabled(
        world
            .first_raw_component(COMPOSITION_SETTING)
            .map(|(_, v)| v),
        layer,
    )
}

pub fn light_revision(scene: &RenderScene, layer: &str) -> u64 {
    scene
        .setting(COMPOSITION_SETTING)
        .and_then(|cfg| cfg["light_revisions"][layer].as_u64())
        .unwrap_or(0)
}

/// Default color revision combining `lab.composition["color_revision"]` with `lab.restir`.
pub fn default_color_revision(scene: &RenderScene) -> u64 {
    let layout = scene
        .setting(COMPOSITION_SETTING)
        .and_then(|cfg| cfg["color_revision"].as_u64())
        .unwrap_or(0);
    scene
        .setting(restir::SETTING)
        .map_or(layout, |raw| restir::color_revision(raw, layout))
}

/// Core lighting producers available to every world without experiment-host wiring.
pub const BUILTIN_LIGHT_REGISTRY: &[Registration] = &[restir::REGISTRATION, ibl::REGISTRATION];

pub type DeviceCheck = fn(&World, crate::rhi::RayCapabilities) -> Result<()>;

pub struct Registration {
    pub key: &'static str,
    pub feature: &'static str,
    pub open: fn(&World, &rayon::ThreadPool) -> Result<Box<dyn Producer>>,
    pub camera: fn() -> Result<Camera>,
    pub validate_device: Option<DeviceCheck>,
}

pub type Backdrop = fn(&mut FrameGraph, Resource, Resource, (Resource, Resource));
pub type ColorRevisionFn = fn(&RenderScene) -> u64;
pub type OverlayFn = fn(&mut FrameGraph, &Snapshot, Resource, Resource) -> Result<()>;

pub mod denoise;
pub mod diffuse_gi;
mod stages;
pub(in crate::render) use stages::order;
pub use stages::{
    AddLight, Contribution, Samples, Signal, SurfaceLighting, SurfaceView, pass, pixel_buffer,
};

pub trait Producer: Send + Sync {
    fn uses_shadow_rays(&self) -> bool {
        false
    }
    fn needs_motion(&self, _: &Snapshot) -> bool {
        false
    }
    fn as_environment(&self) -> Option<&dyn ibl::EnvironmentAlgorithm> {
        None
    }
    fn prewarm_shaders(&self, _shaders: &mut Vec<crate::rdg::Shader>) {}
    fn prepare_surfaces<'a>(
        &'a self,
        _s: &'a Snapshot,
        _surfaces: &[PosedSurface<'_>],
        _accel: Arc<dyn crate::render::accel::AccelAlgorithm>,
        _indirect: bool,
        _uses_history: bool,
    ) -> Result<Option<AddLight<'a>>> {
        Ok(None)
    }
    fn prepare<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
    ) -> Result<Vec<AddLight<'a>>>;
}
pub struct LightStack {
    producers: Vec<Layer>,
    pub(crate) modules: crate::render::pipeline::PipelineModules,
    color_revision: ColorRevisionFn,
    overlay: OverlayFn,
}
struct Layer {
    registration: &'static Registration,
    producer: Arc<OnceLock<Box<dyn Producer>>>,
}
impl Layer {
    fn prepare(&self, world: &World, tasks: &rayon::ThreadPool) -> Result<()> {
        if self.producer.get().is_none() {
            let producer = (self.registration.open)(world, tasks)?;
            let _ = self.producer.set(producer);
        }
        Ok(())
    }
}

/// Lazy scene-backed [`ibl::EnvironmentAlgorithm`] installed into [`PipelineModules::environment`].
/// Honors live `lab.composition["ibl"]` feature toggling and lazy `prepare_feature` initialization.
struct SceneLayerEnvironment {
    feature: &'static str,
    producer: Arc<OnceLock<Box<dyn Producer>>>,
}

impl crate::render::pipeline::RenderAlgorithm for SceneLayerEnvironment {
    fn meta(&self) -> crate::render::pipeline::AlgorithmMeta {
        crate::render::pipeline::AlgorithmMeta {
            id: "environment.scene_ibl",
            label: "Scene Split-Sum HDR IBL",
            module: crate::render::pipeline::RenderModuleKind::Environment,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        if let Some(producer) = self.producer.get() {
            producer.prewarm_shaders(shaders);
        } else {
            shaders.push(crate::rdg::Shader::Compute(super::spirv!("ibl_sky.comp")));
        }
    }
}

impl ibl::EnvironmentAlgorithm for SceneLayerEnvironment {
    fn stage<'a>(&'a self, s: &'a Snapshot) -> Result<AddLight<'a>> {
        self.stage_for(s)?
            .ok_or_else(|| anyhow::anyhow!("environment feature '{}' is inactive", self.feature))
    }

    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        if !layer_enabled(s.scene.setting(COMPOSITION_SETTING), self.feature) {
            return Ok(None);
        }
        let Some(env) = self.producer.get().and_then(|p| p.as_environment()) else {
            return Ok(None);
        };
        env.stage_for(s)
    }
}
impl LightStack {
    fn active<'a>(&'a self, s: &'a Snapshot) -> impl Iterator<Item = &'a dyn Producer> {
        self.producers.iter().filter_map(|layer| {
            let enabled = layer_enabled(
                s.scene.setting(COMPOSITION_SETTING),
                layer.registration.feature,
            );
            enabled
                .then(|| layer.producer.get().map(Box::as_ref))
                .flatten()
        })
    }
    #[cfg(test)]
    pub fn open_with(
        world: &World,
        programs: &mut MaterialPrograms,
        tasks: &rayon::ThreadPool,
        registry: &'static [Registration],
    ) -> Result<Option<(Arc<dyn Technique>, Camera)>> {
        Ok(
            Self::open_modules(world, programs, tasks, registry, |_| 0, |_, _, _, _| Ok(()))?
                .map(|(stack, camera)| (Arc::new(stack) as Arc<dyn Technique>, camera)),
        )
    }
    pub fn open_modules(
        world: &World,
        programs: &mut MaterialPrograms,
        tasks: &rayon::ThreadPool,
        registry: &'static [Registration],
        color_revision: ColorRevisionFn,
        overlay: OverlayFn,
    ) -> Result<Option<(Self, Camera)>> {
        let registrations = registry
            .iter()
            .filter(|r| world.first_raw_component(r.key).is_some());
        let is_composed = world.first_raw_component(COMPOSITION_SETTING).is_some();
        let camera = if let Some(first) = registrations.clone().next() {
            (first.camera)()?
        } else if is_composed {
            Camera::default()
        } else {
            return Ok(None);
        };
        let mut producers = Vec::new();
        let mut modules = crate::render::pipeline::PipelineModules::default();
        let builtin_lighting = world.entities.values().any(|e| {
            e.material
                .as_ref()
                .is_some_and(|m| matches!(m.shading, Shading::Pbr | Shading::Toon))
                || e.instance.as_ref().is_some_and(|i| i.material.is_none())
        });
        for registration in registrations {
            let producer = Layer {
                registration,
                producer: Arc::new(OnceLock::new()),
            };
            if enabled_in_world(world, registration.feature) {
                producer.prepare(world, tasks)?;
            }
            if registration.key == ibl::SETTING {
                modules.environment = Some(Arc::new(SceneLayerEnvironment {
                    feature: registration.feature,
                    producer: producer.producer.clone(),
                }));
            } else if registration.key == restir::SETTING {
                modules.accel = Some(Arc::new(restir::SceneRayAccel));
                modules.direct_lighting = Some(Arc::new(restir::SceneDirectLighting));
                modules.denoiser = Some(Arc::new(restir::SceneDenoiser));
                modules.global_illumination = Some(Arc::new(restir::SceneDiffuseGi));
            }
            producers.push(producer);
        }
        for material in world.entities.values().filter_map(|e| e.material.as_ref()) {
            programs.bin(&material.shading)?;
        }
        if builtin_lighting {
            Self::register_builtin(programs);
        }
        Ok(Some((
            Self {
                producers,
                modules,
                color_revision,
                overlay,
            },
            camera,
        )))
    }

    pub fn with_modules(mut self, modules: crate::render::pipeline::PipelineModules) -> Self {
        self.modules = modules;
        self
    }

    pub fn modules(&self) -> &crate::render::pipeline::PipelineModules {
        &self.modules
    }

    pub fn register_builtin(programs: &mut MaterialPrograms) {
        programs.replace_builtin(
            super::spirv!("mixed_material.comp"),
            super::spirv!("mixed_toon.comp"),
        );
    }
}
impl Technique for LightStack {
    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        super::Forward::prewarm_base_shaders(shaders);
        self.modules.prewarm_shaders(shaders);
        self.prewarm_custom_producers(shaders);
    }
    fn prepare_feature(
        &self,
        feature: &str,
        world: &World,
        tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        if let Some(layer) = self
            .producers
            .iter()
            .find(|l| l.registration.feature == feature)
        {
            layer.prepare(world, tasks)?;
        }
        Ok(())
    }
    fn color_revision(&self, scene: &crate::render::RenderScene) -> u64 {
        (self.color_revision)(scene)
    }
    fn needs_surface_motion(&self, s: &Snapshot) -> bool {
        self.modules.needs_surface_motion(s)
            || self.active(s).any(|p| {
                p.as_environment().is_none() && !self.modules.has_lighting() && p.needs_motion(s)
            })
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        let need_software_surfaces = self.modules.geometry.is_none()
            || self.modules.accel.as_ref().is_some_and(|a| {
                a.resolve_traversal(s).ok() == Some(crate::render::accel::Traversal::Software)
            });
        let surfaces = if need_software_surfaces {
            Forward::default().posed_surfaces(s, |_| true)?
        } else {
            Vec::new()
        };
        let layers = self.layers_for_modules(s, &surfaces, &self.modules)?;
        crate::render::pipeline::build_lit_surfaces_with_pipeline(
            s,
            &self.modules,
            surfaces,
            layers,
            self.uses_shadow_rays(s),
            self.overlay,
        )
    }
}
impl LightStack {
    pub(in crate::render) fn prewarm_custom_producers(
        &self,
        shaders: &mut Vec<crate::rdg::Shader>,
    ) {
        for layer in &self.producers {
            if layer.registration.key == ibl::SETTING || layer.registration.key == restir::SETTING {
                continue;
            }
            if let Some(producer) = layer.producer.get() {
                producer.prewarm_shaders(shaders);
            }
        }
    }

    pub fn uses_shadow_rays(&self, s: &Snapshot) -> bool {
        self.modules.uses_shadow_rays(s)
            || (!self.modules.has_lighting() && self.active(s).any(|p| p.uses_shadow_rays()))
    }

    /// Collect producer-owned surface/custom lighting stages while delegating
    /// `environment`, `direct_lighting`, `denoiser`, `global_illumination`, and `accel`
    /// execution to [`PipelineModules`].
    pub(in crate::render) fn layers_for_modules<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
        modules: &crate::render::pipeline::PipelineModules,
    ) -> Result<Vec<AddLight<'a>>> {
        let accel: Arc<dyn crate::render::accel::AccelAlgorithm> = modules
            .accel
            .clone()
            .unwrap_or_else(|| Arc::new(restir::SceneRayAccel));
        let indirect = modules
            .global_illumination
            .as_ref()
            .is_some_and(|gi| gi.uses_shadow_rays_for(s));
        let uses_history = modules.needs_surface_motion(s);
        let mut layers = Vec::new();
        for producer in self.active(s) {
            if producer.as_environment().is_some() {
                // Driven through `modules.environment`.
                continue;
            }
            if let Some(surface_stage) =
                producer.prepare_surfaces(s, surfaces, accel.clone(), indirect, uses_history)?
            {
                layers.push(surface_stage);
                continue;
            }
            layers.extend(producer.prepare(s, surfaces)?);
        }
        Ok(layers)
    }
}

/// Populate lighting DAG stages directly from [`PipelineModules`] (`environment`,
/// `direct_lighting`, `denoiser`, `global_illumination`) and auto-provision or prune
/// `Signal::Surfaces` + `modules.accel` based on declared stage inputs.
pub(in crate::render) fn collect_module_stages<'a>(
    s: &'a Snapshot,
    modules: &'a crate::render::pipeline::PipelineModules,
    layers: &mut Vec<AddLight<'a>>,
) -> Result<()> {
    let has_output =
        |stages: &[AddLight<'_>], signal: Signal| stages.iter().any(|st| st.output() == signal);

    if let Some(env) = &modules.environment
        && !has_output(layers, Signal::Environment)
        && let Some(stage) = env.stage_for(s)?
    {
        layers.push(stage);
    }
    if let Some(direct) = &modules.direct_lighting
        && !has_output(layers, Signal::RawDirect)
        && !has_output(layers, Signal::Direct)
        && let Some(stage) = direct.stage_for(s)?
    {
        layers.push(stage);
    }
    if let Some(denoiser) = &modules.denoiser
        && has_output(layers, Signal::RawDirect)
        && !has_output(layers, Signal::Direct)
        && let Some(stage) = denoiser.stage_for(s)?
    {
        layers.push(stage);
    }
    if let Some(gi) = &modules.global_illumination
        && !has_output(layers, Signal::IndirectDiffuse)
        && let Some(stage) = gi.stage_for(s)?
    {
        layers.push(stage);
    }

    let needs_surfaces = layers
        .iter()
        .any(|st| st.inputs().contains(&Signal::Surfaces));
    if needs_surfaces && !has_output(layers, Signal::Surfaces) {
        let accel: Arc<dyn crate::render::accel::AccelAlgorithm> = modules
            .accel
            .clone()
            .unwrap_or_else(|| Arc::new(restir::SceneRayAccel));
        let indirect = modules
            .global_illumination
            .as_ref()
            .is_some_and(|gi| gi.uses_shadow_rays_for(s));
        let uses_history = modules.needs_surface_motion(s);
        layers.push(restir::standalone_surfaces_stage(
            s,
            accel,
            indirect,
            uses_history,
        )?);
    } else if !needs_surfaces {
        layers.retain(|st| st.output() != Signal::Surfaces);
    }
    Ok(())
}
pub(super) type Environment = ((Resource, Resource), Option<Backdrop>);

const NEUTRAL_LIGHT_CONTROLS_BYTES: usize = 144;

pub(in crate::render) fn evaluate(
    g: &mut FrameGraph,
    inputs: ResolveInputs,
    s: &Snapshot,
    layers: Vec<AddLight<'_>>,
) -> Result<(FrameLighting, Option<Environment>)> {
    let mut materials = Vec::new();
    let mut signals = stages::Products::default();
    if let Some(&mask) = g
        .blackboard
        .get::<crate::render::pipeline::modules::ShadowMaskSlot>()
    {
        signals.seed_shadow_mask(mask);
    }
    for layer in layers {
        signals.run(layer, g, inputs)?;
    }
    let mut neutral = std::collections::HashMap::new();
    if s.materials
        .lighting()
        .any(|(_, _, inputs, _)| inputs.contains(&LightingInput::SceneLights))
    {
        signals.scene_lights = Some(s.scene.lights.bind(g));
    }
    for (bin, name, inputs, optional) in s.materials.lighting() {
        let mut bindings = Vec::with_capacity(inputs.len());
        for &input in inputs {
            let resource = signals.material_input(input);
            let resource = match resource {
                Some(resource) => resource,
                // Mixed kernels detect disabled controls, empty irradiance, or an unshadowed mask.
                None if optional => *neutral.entry(input).or_insert_with(|| {
                    let bytes = if input == LightingInput::ShadowMask {
                        bytemuck::cast_slice(&[1.0f32; 4]).to_vec()
                    } else {
                        vec![0; NEUTRAL_LIGHT_CONTROLS_BYTES]
                    };
                    g.input(&format!("Disabled {input:?}"), bytes)
                }),
                None => anyhow::bail!("{name} requires a producer for {input:?}"),
            };
            bindings.push((resource, Access::ComputeRead));
        }
        materials.push(MaterialInputs { bin, bindings });
    }
    Ok((FrameLighting { materials }, signals.environment))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::pipeline::{PipelineModules, build_modules_with_pipeline};

    #[test]
    fn custom_bin_uses_its_declared_resources_in_shader_order() -> Result<()> {
        let mut world = World::demo();
        let mut programs = MaterialPrograms::default();
        let shader = crate::render::spirv!("character_gi.comp");
        let id =
            programs.register_lighting("Independent material", shader, LightingInput::INDIRECT)?;
        world.spawn(crate::scene::Entity {
            material: Some(Box::new(crate::scene::Material {
                shading: id,
                ..Default::default()
            })),
            ..Default::default()
        });
        let view = Snapshot::new(&world, Camera::fit(&world)?, [32, 32], Arc::new(programs))?;
        let modules = PipelineModules::default();
        let build = |layers| {
            build_modules_with_pipeline(
                &view,
                &modules,
                |_, _| Ok(()),
                layers,
                |_, _| Ok(()),
                |_, _| Ok(()),
            )
        };
        let error = build(Vec::new()).err().expect("missing producer");
        assert!(
            error
                .to_string()
                .contains("Independent material requires a producer for DirectControls")
        );
        let direct = AddLight::new("test direct", &[], Signal::Direct, |g, _, _| {
            Ok(Contribution::Direct(
                g.input("Direct radiance", vec![0; 16]),
                g.input("Direct controls", vec![0; 16]),
            ))
        });
        let indirect = AddLight::new("test diffuse", &[], Signal::IndirectDiffuse, |g, _, _| {
            Ok(Contribution::IndirectDiffuse(
                g.input("Custom irradiance", vec![0; 16]),
            ))
        });
        let graph = build(vec![direct, indirect])?;
        let pass = graph
            .passes
            .iter()
            .find(|p| p.name == "Shade Independent material")
            .expect("registered bin");
        let bindings = &pass.op.program().unwrap().bindings;
        let len = bindings.len();
        assert_eq!(
            graph.resources[bindings[len - 2].0.0].0.as_str(),
            "Direct controls"
        );
        assert_eq!(
            graph.resources[bindings[len - 1].0.0].0.as_str(),
            "Custom irradiance"
        );
        Ok(())
    }
}

pub(crate) struct MaterialInputs {
    pub bin: u32,
    pub bindings: Vec<(Resource, Access)>,
}

#[derive(Default)]
pub struct FrameLighting {
    pub(crate) materials: Vec<MaterialInputs>,
}
