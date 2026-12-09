//! Single-track lighting orchestration directly backed by [`PipelineModules`].
pub mod diffuse_gi;
pub mod direct;
pub mod ibl;
pub mod restir;
pub mod shadows;
mod stages;

use crate::render::FrameGraph;
use crate::{
    rdg::Resource,
    render::{
        Camera, Forward, MaterialPrograms, PosedSurface, RenderScene, ResolveInputs, Snapshot,
        Technique, accel, denoise, lights::LightTable, pipeline::PipelineModules,
    },
    rhi::RayCapabilities,
    scene::World,
};
use anyhow::{Result, ensure};
use std::sync::Arc;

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

/// Default color revision combining `lab.composition["color_revision"]`, `lab.restir`,
/// and independent `engine.lighting.{accel,direct,denoiser,gi}` settings.
pub fn default_color_revision(scene: &RenderScene) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let layout = scene
        .setting(COMPOSITION_SETTING)
        .and_then(|cfg| cfg["color_revision"].as_u64())
        .unwrap_or(0);
    let base = scene
        .setting(restir::SETTING)
        .map_or(layout, |raw| restir::color_revision(raw, layout));
    let has_independent = [
        accel::interface::SETTING,
        direct::SETTING,
        denoise::SETTING,
        diffuse_gi::SETTING,
    ]
    .iter()
    .any(|key| scene.setting(key).is_some());
    if !has_independent {
        return base;
    }
    let mut hash = DefaultHasher::new();
    base.hash(&mut hash);
    for key in [
        accel::interface::SETTING,
        direct::SETTING,
        denoise::SETTING,
        diffuse_gi::SETTING,
    ] {
        if let Some(raw) = scene.setting(key) {
            raw.to_string().hash(&mut hash);
        }
    }
    hash.finish()
}

pub type Backdrop = fn(&mut FrameGraph, Resource, Resource, (Resource, Resource));
pub type ColorRevisionFn = fn(&RenderScene) -> u64;
pub type OverlayFn = fn(&mut FrameGraph, &Snapshot, Resource, Resource) -> Result<()>;

pub(in crate::render) use stages::order;
pub use stages::{
    AddLight, Contribution, Samples, Signal, SurfaceLighting, SurfaceView, pass, pixel_buffer,
};

/// Options passed when populating lighting slots in [`PipelineModules`].
#[derive(Clone, Copy, Default)]
pub struct LightingInstallOptions {
    /// Optional synthetic fallback light bank (used by the ReSTIR 65k hall benchmark).
    pub(crate) light_bank: Option<fn() -> LightTable>,
}

impl LightingInstallOptions {
    pub(crate) const fn with_light_bank(bank: fn() -> LightTable) -> Self {
        Self {
            light_bank: Some(bank),
        }
    }
}

/// Validate device ray capabilities for whichever lighting components are enabled in `world`.
pub fn validate_device(world: &World, caps: RayCapabilities) -> Result<()> {
    restir::validate_device(world, caps)
}

/// True when `layer` can be hot-toggled in `lab.composition` without rebuilding the world.
pub fn is_hot_switchable_feature(layer: &str) -> bool {
    matches!(
        layer,
        "ibl" | "restir" | "direct" | "denoiser" | "gi" | "accel"
    )
}

/// Validate that `world` has the setting required to hot-enable `layer` and satisfies `caps`.
pub fn validate_hot_feature(layer: &str, world: &World, caps: RayCapabilities) -> Result<()> {
    match layer {
        "ibl" => {
            ensure!(
                world.first_raw_component(ibl::SETTING).is_some(),
                "scene is missing {} for {layer}",
                ibl::SETTING
            );
            ibl::read(world)?;
        }
        "restir" => {
            ensure!(
                world.first_raw_component(restir::SETTING).is_some(),
                "scene is missing {} for {layer}",
                restir::SETTING
            );
            restir::validate_device(world, caps)?;
        }
        "accel" => {
            ensure!(
                world
                    .first_raw_component(accel::interface::SETTING)
                    .is_some()
                    || world.first_raw_component(restir::SETTING).is_some(),
                "scene is missing {} for {layer}",
                accel::interface::SETTING
            );
            restir::validate_device(world, caps)?;
        }
        "direct" => {
            ensure!(
                world.first_raw_component(direct::SETTING).is_some()
                    || world.first_raw_component(restir::SETTING).is_some(),
                "scene is missing {} for {layer}",
                direct::SETTING
            );
        }
        "denoiser" => {
            ensure!(
                world.first_raw_component(denoise::SETTING).is_some()
                    || world.first_raw_component(restir::SETTING).is_some(),
                "scene is missing {} for {layer}",
                denoise::SETTING
            );
        }
        "gi" => {
            ensure!(
                world.first_raw_component(diffuse_gi::SETTING).is_some()
                    || world.first_raw_component(restir::SETTING).is_some(),
                "scene is missing {} for {layer}",
                diffuse_gi::SETTING
            );
            restir::validate_device(world, caps)?;
        }
        _ => anyhow::bail!("unknown lighting feature '{layer}'"),
    }
    Ok(())
}

/// Inspect world components and install independent lighting modules directly into `modules`
/// without overriding any slot already customized by the caller.
///
/// Supports both decoupled `engine.lighting.{accel,direct,denoiser,gi}` components and legacy
/// `lab.restir` / `lab.ibl` / `lab.composition` worlds. Returns a suggested camera when lighting
/// settings are present.
pub fn install_into_modules(
    world: &World,
    programs: &MaterialPrograms,
    tasks: &rayon::ThreadPool,
    options: LightingInstallOptions,
    modules: &mut PipelineModules,
) -> Result<Option<Camera>> {
    let has_ibl = world.first_raw_component(ibl::SETTING).is_some();
    let has_restir = world.first_raw_component(restir::SETTING).is_some();
    let has_accel = world
        .first_raw_component(accel::interface::SETTING)
        .is_some();
    let has_direct = world.first_raw_component(direct::SETTING).is_some();
    let has_denoiser = world.first_raw_component(denoise::SETTING).is_some();
    let has_gi = world.first_raw_component(diffuse_gi::SETTING).is_some();
    let is_composed = world.first_raw_component(COMPOSITION_SETTING).is_some();

    let any_lighting =
        has_ibl || has_restir || has_accel || has_direct || has_denoiser || has_gi || is_composed;
    if !any_lighting {
        return Ok(None);
    }

    if has_ibl && modules.environment.is_none() {
        modules.environment = Some(Arc::new(ibl::SceneLayerEnvironment::open(
            world, tasks, "ibl",
        )?));
    }
    if has_restir {
        restir::read(world)?;
    }
    if has_accel {
        let (_, raw) = world
            .first_raw_component(accel::interface::SETTING)
            .unwrap();
        accel::interface::decode_settings(raw)?;
    }
    if has_direct {
        let (_, raw) = world.first_raw_component(direct::SETTING).unwrap();
        direct::decode_settings(raw)?;
    }
    if has_denoiser {
        let (_, raw) = world.first_raw_component(denoise::SETTING).unwrap();
        denoise::decode_settings(raw)?;
    }
    if has_gi {
        let (_, raw) = world.first_raw_component(diffuse_gi::SETTING).unwrap();
        diffuse_gi::decode_settings(raw)?;
    }

    if (has_restir || has_accel || has_direct || has_gi) && modules.accel.is_none() {
        let accel = match options.light_bank {
            Some(bank) => restir::SceneRayAccel::with_light_bank(bank()),
            None => restir::SceneRayAccel::new(),
        };
        modules.accel = Some(Arc::new(accel));
    }
    if (has_restir || has_direct) && modules.direct_lighting.is_none() {
        modules.direct_lighting = Some(Arc::new(restir::SceneDirectLighting));
    }
    if (has_restir || has_denoiser) && modules.denoiser.is_none() {
        modules.denoiser = Some(Arc::new(restir::SceneDenoiser));
    }
    if (has_restir || has_gi) && modules.global_illumination.is_none() {
        modules.global_illumination = Some(Arc::new(restir::SceneDiffuseGi));
    }

    for material in world.entities.values().filter_map(|e| e.material.as_ref()) {
        programs.bin(&material.shading)?;
    }

    let camera = if has_restir || has_direct || has_gi {
        restir::camera("overview")?
    } else if has_ibl {
        ibl::CAMERA
    } else {
        Camera::default()
    };
    Ok(Some(camera))
}

/// Standalone [`Technique`] backed purely by [`PipelineModules`] for worlds driven solely by
/// lighting modules without extra geometry/effect composition.
pub struct LightStack {
    pub(crate) modules: PipelineModules,
    color_revision: ColorRevisionFn,
    overlay: OverlayFn,
}

impl LightStack {
    #[cfg(test)]
    pub fn open_with(
        world: &World,
        programs: &MaterialPrograms,
        tasks: &rayon::ThreadPool,
        options: LightingInstallOptions,
    ) -> Result<Option<(Arc<dyn Technique>, Camera)>> {
        Ok(Self::open_modules(
            world,
            programs,
            tasks,
            options,
            default_color_revision,
            |_, _, _, _| Ok(()),
        )?
        .map(|(stack, camera)| (Arc::new(stack) as Arc<dyn Technique>, camera)))
    }

    pub fn open_modules(
        world: &World,
        programs: &MaterialPrograms,
        tasks: &rayon::ThreadPool,
        options: LightingInstallOptions,
        color_revision: ColorRevisionFn,
        overlay: OverlayFn,
    ) -> Result<Option<(Self, Camera)>> {
        let mut modules = PipelineModules::default();
        let Some(camera) = install_into_modules(world, programs, tasks, options, &mut modules)?
        else {
            return Ok(None);
        };
        Ok(Some((
            Self {
                modules,
                color_revision,
                overlay,
            },
            camera,
        )))
    }

    pub fn with_modules(mut self, modules: PipelineModules) -> Self {
        self.modules = modules;
        self
    }

    pub fn modules(&self) -> &PipelineModules {
        &self.modules
    }

    pub fn uses_shadow_rays(&self, s: &Snapshot) -> bool {
        self.modules.uses_shadow_rays(s)
    }
}

impl Technique for LightStack {
    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        super::Forward::prewarm_base_shaders(shaders);
        self.modules.prewarm_shaders(shaders);
    }
    fn prepare_feature(
        &self,
        feature: &str,
        world: &World,
        tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        self.modules.prepare_feature(feature, world, tasks)
    }
    fn color_revision(&self, scene: &crate::render::RenderScene) -> u64 {
        (self.color_revision)(scene)
    }
    fn needs_surface_motion(&self, s: &Snapshot) -> bool {
        self.modules.needs_surface_motion(s)
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        let need_software_surfaces = self.modules.geometry.is_empty()
            || self.modules.accel.as_ref().is_some_and(|a| {
                a.resolve_traversal(s).ok() == Some(crate::render::accel::Traversal::Software)
            });
        let surfaces = if need_software_surfaces {
            Forward::default().posed_surfaces(s, |_| true)?
        } else {
            Vec::new()
        };
        crate::render::pipeline::build_lit_surfaces_with_pipeline(
            s,
            &self.modules,
            surfaces,
            Vec::new(),
            self.uses_shadow_rays(s),
            self.overlay,
        )
    }
}

fn direct_denoise_stage<'a>(
    s: &'a Snapshot,
    denoiser: Arc<dyn denoise::DenoiserAlgorithm>,
) -> AddLight<'a> {
    AddLight::new(
        denoiser.meta().label,
        &[Signal::Surfaces, Signal::RawDirect],
        Signal::Direct,
        move |g, _, products| {
            let samples = products.samples()?;
            let scene = products.surfaces()?;
            let output = denoiser.denoise_direct_for(
                s,
                g,
                &scene.denoise_surface(),
                denoise::DirectDenoiseInput {
                    raw: samples.raw,
                    initial_reservoirs: samples.initial,
                    restir_history: scene.history,
                    sun_shadow: samples.sun_shadow,
                },
            )?;
            Ok(Contribution::Direct(output, scene.config))
        },
    )
}

fn indirect_denoise_stage<'a>(
    s: &'a Snapshot,
    denoiser: Arc<dyn denoise::DenoiserAlgorithm>,
) -> AddLight<'a> {
    AddLight::new(
        "Denoise indirect diffuse",
        &[Signal::Surfaces, Signal::RawIndirectDiffuse],
        Signal::IndirectDiffuse,
        move |g, _, products| {
            let raw_indirect = products.raw_indirect()?;
            let scene = products.surfaces()?;
            let output =
                denoiser.denoise_indirect_for(s, g, &scene.denoise_surface(), raw_indirect)?;
            Ok(Contribution::IndirectDiffuse(output))
        },
    )
}

fn passthrough_indirect_stage<'a>() -> AddLight<'a> {
    AddLight::new(
        "Indirect diffuse passthrough",
        &[Signal::RawIndirectDiffuse],
        Signal::IndirectDiffuse,
        |_, _, products| Ok(Contribution::IndirectDiffuse(products.raw_indirect()?)),
    )
}

/// Populate lighting DAG stages directly from [`PipelineModules`] (`environment`,
/// `direct_lighting`, `denoiser`, `global_illumination`) and auto-provision or prune
/// `Signal::Surfaces` via `modules.accel` based on declared stage inputs.
pub(in crate::render) fn collect_module_stages<'a>(
    s: &'a Snapshot,
    modules: &'a PipelineModules,
    software_surfaces: &[PosedSurface<'_>],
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
    if has_output(layers, Signal::RawDirect) && !has_output(layers, Signal::Direct) {
        let active_denoiser = match &modules.denoiser {
            Some(denoiser) if denoiser.mode_for(s)?.is_some() => denoiser.clone(),
            _ => Arc::new(denoise::PassthroughDenoiser),
        };
        layers.push(direct_denoise_stage(s, active_denoiser));
    }
    if let Some(gi) = &modules.global_illumination
        && !has_output(layers, Signal::RawIndirectDiffuse)
        && !has_output(layers, Signal::IndirectDiffuse)
        && let Some(stage) = gi.stage_for(s)?
    {
        layers.push(stage);
    }
    if has_output(layers, Signal::RawIndirectDiffuse)
        && !has_output(layers, Signal::IndirectDiffuse)
    {
        if let Some(denoiser) = &modules.denoiser
            && denoiser.mode_for(s)?.is_some()
            && denoiser.filters_indirect(s)
        {
            layers.push(indirect_denoise_stage(s, denoiser.clone()));
        } else {
            layers.push(passthrough_indirect_stage());
        }
    }

    let needs_surfaces = layers
        .iter()
        .any(|st| st.inputs().contains(&Signal::Surfaces));
    if needs_surfaces && !has_output(layers, Signal::Surfaces) {
        let indirect = modules
            .global_illumination
            .as_ref()
            .is_some_and(|gi| gi.uses_shadow_rays_for(s));
        let uses_history = modules.needs_surface_motion(s);
        let stage = if let Some(accel) = &modules.accel {
            if let Some(stage) =
                accel.surface_stage(s, software_surfaces, indirect, uses_history)?
            {
                stage
            } else {
                restir::standalone_surfaces_stage(
                    s,
                    accel.clone(),
                    software_surfaces,
                    indirect,
                    uses_history,
                )?
            }
        } else {
            restir::standalone_surfaces_stage(
                s,
                Arc::new(restir::SceneRayAccel::new()),
                software_surfaces,
                indirect,
                uses_history,
            )?
        };
        layers.push(stage);
    } else if !needs_surfaces {
        layers.retain(|st| st.output() != Signal::Surfaces);
    }
    Ok(())
}

pub(super) type Environment = ((Resource, Resource), Option<Backdrop>);

pub(in crate::render) fn evaluate(
    g: &mut FrameGraph,
    inputs: ResolveInputs,
    s: &Snapshot,
    layers: Vec<AddLight<'_>>,
    deferred_stack: bool,
) -> Result<(FrameLighting, Option<Environment>)> {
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
    let scene_lights = s.scene.lights.bind(g);
    signals.scene_lights = Some(scene_lights);
    for (_bin, name, required_inputs) in s.materials.lighting() {
        for &input in required_inputs {
            if signals.material_input(input).is_none() {
                anyhow::bail!("{name} requires a producer for {input:?}");
            }
        }
    }
    let environment_backdrop = signals.environment;
    Ok((
        FrameLighting {
            environment: signals.environment.map(|(resources, _)| resources),
            direct: signals.direct,
            indirect: signals.indirect,
            scene_lights: Some(scene_lights),
            shadow_mask: signals.shadow_mask,
            deferred_stack,
        },
        environment_backdrop,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{
        LightingInput,
        pipeline::{PipelineModules, build_modules_with_pipeline},
    };

    #[test]
    fn custom_bin_uses_its_declared_resources_in_shader_order() -> Result<()> {
        let mut world = World::demo();
        let mut programs = MaterialPrograms::default();
        let shader = crate::render::spirv!("character.comp");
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
                &[],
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
        assert_eq!(bindings.len(), 15);
        assert_eq!(
            graph.resources[bindings[11].0.0].0.as_str(),
            "Direct controls"
        );
        assert_eq!(
            graph.resources[bindings[12].0.0].0.as_str(),
            "Custom irradiance"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
pub struct FrameLighting {
    pub(crate) environment: Option<(Resource, Resource)>,
    pub(crate) direct: Option<(Resource, Resource)>,
    pub(crate) indirect: Option<Resource>,
    pub(crate) scene_lights: Option<Resource>,
    pub(crate) shadow_mask: Option<Resource>,
    pub(crate) deferred_stack: bool,
}
