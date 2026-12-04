//! Independent light producers attach named inputs to material bins after visibility.
use crate::render::FrameGraph;
use crate::{
    rdg::{Access, Resource},
    render::{
        Atlas, Camera, Forward, FrameLighting, LightingInput, MaterialInputs, MaterialPrograms,
        PosedSurface, RenderScene, ResolveInputs, Snapshot, Technique, build_frame_with_lighting,
    },
    scene::{Shading, World},
};
use anyhow::Result;
use glam::Mat4;
use std::cell::Cell;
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

pub type DeviceCheck = fn(&World, crate::rhi::RayCapabilities) -> Result<()>;

pub struct Registration {
    pub key: &'static str,
    pub feature: &'static str,
    pub open: fn(&World, &rayon::ThreadPool) -> Result<Box<dyn Producer>>,
    pub camera: fn() -> Result<Camera>,
    pub validate_device: Option<DeviceCheck>,
}

pub type Backdrop = fn(&mut FrameGraph, Resource, Resource, (Resource, Resource), bool);
pub type ColorRevisionFn = fn(&RenderScene) -> u64;
pub type OverlayFn = fn(&mut FrameGraph, &Snapshot, Resource, Resource) -> Result<()>;

pub mod denoise;
pub mod diffuse_gi;
mod stages;
pub use stages::{AddLight, Contribution, Samples, Signal, SurfaceLighting, pass, pixel_buffer};

pub trait Producer: Send + Sync {
    fn uses_shadow_rays(&self) -> bool {
        false
    }
    fn needs_motion(&self, _: &Snapshot) -> bool {
        false
    }
    fn prepare<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
    ) -> Result<Vec<AddLight<'a>>>;
}
pub struct LightStack {
    producers: Vec<Layer>,
    pub hdr: bool,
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
        Ok(Self::open_modules(
            world,
            programs,
            tasks,
            false,
            registry,
            |_| 0,
            |_, _, _, _| Ok(()),
        )?
        .map(|(stack, camera)| (Arc::new(stack) as Arc<dyn Technique>, camera)))
    }
    pub fn open_modules(
        world: &World,
        programs: &mut MaterialPrograms,
        tasks: &rayon::ThreadPool,
        mixed_geometry: bool,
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
        let hdr = builtin_lighting || mixed_geometry || is_composed;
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
                hdr,
                color_revision,
                overlay,
            },
            camera,
        )))
    }

    pub fn register_builtin(programs: &mut MaterialPrograms) {
        programs.replace_builtin(
            crate::render::MaterialCode {
                display: include_bytes!(concat!(env!("OUT_DIR"), "/mixed_material_ldr.comp.spv")),
                linear: Some(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/mixed_material.comp.spv"
                ))),
            },
            crate::render::MaterialCode {
                display: include_bytes!(concat!(env!("OUT_DIR"), "/mixed_toon_ldr.comp.spv")),
                linear: Some(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/mixed_toon.comp.spv"
                ))),
            },
        );
    }
}
impl Technique for LightStack {
    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        super::Forward::prewarm_visibility_shaders(shaders);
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
        self.active(s).any(|p| p.needs_motion(s))
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        let surfaces = Forward::default().posed_surfaces(s, |_| true)?;
        let layers = self.layers(s, &surfaces)?;
        build(
            s,
            surfaces,
            layers,
            self.hdr,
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
pub fn draw_surfaces(
    g: &mut FrameGraph,
    t: &mut crate::render::Targets,
    s: &Snapshot,
    surfaces: Vec<PosedSurface<'_>>,
) -> Result<()> {
    let mut draws = crate::render::OrdinaryDrawList::default();
    for surface in surfaces {
        let item = t.material(s, surface.instance, Mat4::IDENTITY)?;
        surface.draw(g, t, s, item, &mut draws)?;
    }
    draws.emit(g, t, s)
}
pub(crate) fn build(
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
            g.products.request_ray_proxies |= shadow_rays;
            g.products.instance_visits += surfaces.len();
            draw_surfaces(g, t, s, surfaces)
        },
        layers,
        hdr,
        |_, _| Ok(()),
        |g, view| overlay(g, s, view.ids, view.color),
    )
}
pub fn build_modules(
    s: &Snapshot,
    geometry: impl FnOnce(&mut FrameGraph, &mut crate::render::Targets) -> Result<()>,
    layers: Vec<AddLight<'_>>,
    hdr: bool,
    scene: impl FnOnce(&mut FrameGraph, crate::render::SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, crate::render::DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    let layers = stages::order(layers, &s.materials)?;
    let sky = Cell::new(None);
    build_frame_with_lighting(
        s,
        Atlas::cached(&s.scene)?,
        geometry,
        |g, inputs| {
            let mut materials = Vec::new();
            let mut signals = stages::Products::default();
            for layer in layers {
                signals.run(layer, g, inputs)?;
            }
            if let Some((resources, Some(draw))) = signals.environment {
                sky.set(Some((draw, resources)));
            }
            let mut neutral = std::collections::HashMap::new();
            for (bin, name, inputs, optional) in s.materials.lighting() {
                let mut bindings = Vec::with_capacity(inputs.len());
                for &input in inputs {
                    let resource = signals.material_input(input);
                    let resource = match resource {
                        Some(resource) => resource,
                        // Mixed kernels detect disabled controls or an empty irradiance buffer.
                        None if optional => *neutral.entry(input).or_insert_with(|| {
                            g.input(&format!("Disabled {input:?}"), vec![0; 144])
                        }),
                        None => anyhow::bail!("{name} requires a producer for {input:?}"),
                    };
                    bindings.push((resource, Access::ComputeRead));
                }
                materials.push(MaterialInputs { bin, bindings });
            }
            Ok(FrameLighting {
                materials,
                linear_hdr: hdr,
            })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_display_only_material_in_a_linear_composition() -> Result<()> {
        let world = World::demo();
        let mut materials = MaterialPrograms::default();
        materials.register(
            "Packed-only shader",
            include_bytes!(concat!(env!("OUT_DIR"), "/texture_grid.comp.spv")),
        )?;
        let view = Snapshot::new(&world, Camera::default(), [16, 16], Arc::new(materials))?;
        let error = build_modules(
            &view,
            |_, _| Ok(()),
            Vec::new(),
            true,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .err()
        .expect("incompatible output format");
        assert!(
            error
                .to_string()
                .contains("Packed-only shader has no linear HDR material kernel")
        );
        Ok(())
    }

    #[test]
    fn custom_bin_uses_its_declared_resources_in_shader_order() -> Result<()> {
        let world = World::demo();
        let mut programs = MaterialPrograms::default();
        let shader = include_bytes!(concat!(env!("OUT_DIR"), "/character_gi.comp.spv"));
        programs.register_lighting("Independent material", shader, LightingInput::INDIRECT)?;
        let view = Snapshot::new(&world, Camera::fit(&world)?, [32, 32], Arc::new(programs))?;
        let build = |layers| {
            build_modules(
                &view,
                |_, _| Ok(()),
                layers,
                false,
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
