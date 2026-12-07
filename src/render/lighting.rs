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
#[cfg(test)]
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
    fn prewarm_shaders(&self, _shaders: &mut Vec<crate::rdg::Shader>) {}
    fn prepare<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
    ) -> Result<Vec<AddLight<'a>>>;
}
pub struct LightStack {
    producers: Vec<Layer>,
    modules: crate::render::pipeline::PipelineModules,
    color_revision: ColorRevisionFn,
    overlay: OverlayFn,
}
struct Layer {
    registration: &'static Registration,
    producer: std::sync::OnceLock<Box<dyn Producer>>,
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
        let builtin_lighting = world.entities.values().any(|e| {
            e.material
                .as_ref()
                .is_some_and(|m| matches!(m.shading, Shading::Pbr | Shading::Toon))
                || e.instance.as_ref().is_some_and(|i| i.material.is_none())
        });
        for registration in registrations {
            let producer = Layer {
                registration,
                producer: Default::default(),
            };
            if enabled_in_world(world, registration.feature) {
                producer.prepare(world, tasks)?;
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
                modules: crate::render::pipeline::PipelineModules::default(),
                color_revision,
                overlay,
            },
            camera,
        )))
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
        for layer in &self.producers {
            if let Some(producer) = layer.producer.get() {
                producer.prewarm_shaders(shaders);
            }
        }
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
        self.modules.post_override.is_some() || self.active(s).any(|p| p.needs_motion(s))
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        let surfaces = Forward::default().posed_surfaces(s, |_| true)?;
        let layers = self.layers(s, &surfaces)?;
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
    pub fn uses_shadow_rays(&self, s: &Snapshot) -> bool {
        self.active(s).any(|p| p.uses_shadow_rays())
    }
    pub fn layers<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
    ) -> Result<Vec<AddLight<'a>>> {
        let mut layers = Vec::new();
        for producer in self.active(s) {
            layers.extend(producer.prepare(s, surfaces)?);
        }
        Ok(layers)
    }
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
        let shader = include_bytes!(concat!(env!("OUT_DIR"), "/character_gi.comp.spv"));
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
