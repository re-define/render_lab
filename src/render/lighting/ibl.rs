use crate::rdg::PassPhase;
use crate::render::FrameGraph;
use crate::render::lighting::{AddLight, Contribution, Producer, Registration, Signal};
use crate::render::pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind};
mod bake;

use crate::{
    engine::Engine,
    rdg::{Access, Dispatch, Op, Resource, Shader},
    render::{Camera, PosedSurface, Snapshot},
    scene::World,
};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const SETTING: &str = "lab.ibl";
pub const CAMERA: Camera = Camera {
    target: Vec3::ZERO,
    distance: 8.1,
    yaw: 0.,
    pitch: 0.01,
    near_floor: 0.,
};

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
#[repr(u32)]
#[serde(rename_all = "lowercase")]
pub enum View {
    #[default]
    Combined,
    Diffuse,
    Specular,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Settings {
    pub exposure: f32,
    pub yaw: f32,
    pub sky: bool,
    pub view: View,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            exposure: 0.,
            yaw: 0.,
            sky: false,
            view: View::Combined,
        }
    }
}

pub fn read(world: &World) -> Result<(crate::scene::Id, Settings)> {
    let (id, raw) = world
        .first_raw_component(SETTING)
        .context("scene has no IBL settings")?;
    Ok((id, decode(raw)?))
}

pub fn decode(raw: &serde_json::Value) -> Result<Settings> {
    let settings = Settings::deserialize(raw)?;
    ensure!(
        (-8. ..=8.).contains(&settings.exposure) && settings.yaw.is_finite(),
        "invalid IBL exposure or rotation"
    );
    Ok(settings)
}

pub(crate) fn open_producer(world: &World, tasks: &rayon::ThreadPool) -> Result<Box<dyn Producer>> {
    read(world)?;
    Ok(Box::new(Ibl::new(tasks)?))
}

pub fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let (id, mut cfg) = read(&engine.world)?;
    let args: Vec<_> = args.split_whitespace().collect();
    match args.as_slice() {
        ["ev", ev] => {
            cfg.exposure = ev.parse()?;
            ensure!(
                (-8. ..=8.).contains(&cfg.exposure),
                "ibl ev expects [-8, 8]"
            );
        }
        ["yaw", yaw] => {
            let degrees: f32 = yaw.parse()?;
            ensure!(degrees.is_finite(), "ibl yaw expects finite degrees");
            cfg.yaw = degrees.rem_euclid(360.).to_radians();
        }
        ["view", mode] => {
            cfg.view = match *mode {
                "combined" => View::Combined,
                "diffuse" => View::Diffuse,
                "specular" => View::Specular,
                _ => bail!("ibl view combined/diffuse/specular"),
            }
        }
        ["sky", "on"] => cfg.sky = true,
        ["sky", "off"] => cfg.sky = false,
        _ => bail!(
            "ibl ev EV · ibl yaw DEGREES · ibl view combined/diffuse/specular · ibl sky on/off"
        ),
    }
    Arc::make_mut(&mut engine.world)
        .entities
        .get_mut(&id)
        .unwrap()
        .components
        .insert(SETTING.into(), serde_json::to_value(cfg)?);
    Ok(format!("ibl {}", args.join(" ")))
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Uniform {
    inverse_vp: [f32; 16],
    eye: [f32; 4],
    controls: [f32; 4],
    screen: [u32; 4],
}

pub(super) struct Ibl(Arc<[u8]>);
impl Ibl {
    pub(super) fn new(tasks: &rayon::ThreadPool) -> Result<Self> {
        Ok(Self(crate::assets::cooked_bytes(
            "ibl-studio",
            1,
            bake::HDR,
            || tasks.install(bake::tables),
        )?))
    }

    pub(super) fn resources(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        cfg: Settings,
    ) -> (Resource, Resource) {
        let tables = g.resident_input(
            "HDR environment, diffuse irradiance, GGX prefilter and BRDF LUT",
            self.0.clone(),
        );
        let [w, h] = s.extent;
        let uniform = Uniform {
            inverse_vp: s.view_projection().inverse().to_cols_array(),
            eye: s.camera.eye().extend(1.).to_array(),
            controls: [cfg.exposure.exp2(), cfg.yaw, cfg.view as u32 as f32, 0.],
            screen: [w, h, 0, 0],
        };
        let uniform = g.input(
            "IBL camera, exposure and rotation",
            bytemuck::bytes_of(&uniform).to_vec(),
        );
        (tables, uniform)
    }
}

fn backdrop(
    g: &mut FrameGraph,
    ids: Resource,
    color: Resource,
    (tables, uniform): (Resource, Resource),
) {
    use Access::{ComputeRead as R, ComputeReadWrite as RW};
    let [w, h] = g.extent;
    g.pass_in(
        PassPhase::Lighting,
        "Environment backdrop",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/ibl_sky.comp.spv"
                ))),
                bindings: vec![
                    (ids, Access::ComputeSample),
                    (color, RW),
                    (tables, R),
                    (uniform, R),
                ],
                push: vec![],
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
}

/// Pluggable environment/sky lighting algorithm publishing [`Signal::Environment`].
pub trait EnvironmentAlgorithm: RenderAlgorithm {
    fn stage<'a>(&'a self, s: &'a Snapshot) -> Result<AddLight<'a>>;
}

/// Cooked HDR cubemap diffuse irradiance + GGX prefilter + BRDF LUT environment.
pub struct BakedIblEnvironment(Ibl);

impl BakedIblEnvironment {
    pub fn new(tasks: &rayon::ThreadPool) -> Result<Self> {
        Ok(Self(Ibl::new(tasks)?))
    }
}

impl RenderAlgorithm for BakedIblEnvironment {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "environment.baked_ibl",
            label: "Baked Split-Sum HDR IBL",
            module: RenderModuleKind::Environment,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.push(Shader::Compute(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/ibl_sky.comp.spv"
        ))));
    }
}

impl EnvironmentAlgorithm for BakedIblEnvironment {
    fn stage<'a>(&'a self, s: &'a Snapshot) -> Result<AddLight<'a>> {
        let cfg = decode(
            s.scene
                .setting(SETTING)
                .context("scene has no IBL settings")?,
        )?;
        Ok(AddLight::new(
            "IBL",
            &[],
            Signal::Environment,
            move |g, _, _| {
                Ok(Contribution::Environment(
                    self.0.resources(g, s, cfg),
                    cfg.sky.then_some(backdrop),
                ))
            },
        ))
    }
}

/// Neutral disabled environment algorithm.
#[derive(Default)]
pub struct DisabledEnvironment;

impl RenderAlgorithm for DisabledEnvironment {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "environment.disabled",
            label: "Disabled Environment",
            module: RenderModuleKind::Environment,
        }
    }
}

impl EnvironmentAlgorithm for DisabledEnvironment {
    fn stage<'a>(&'a self, _s: &'a Snapshot) -> Result<AddLight<'a>> {
        Ok(AddLight::new(
            "Disabled environment",
            &[],
            Signal::Environment,
            |g, _, _| {
                Ok(Contribution::Environment(
                    (
                        g.input("Disabled environment tables", vec![0; 16]),
                        g.input("Disabled environment controls", vec![0; 144]),
                    ),
                    None,
                ))
            },
        ))
    }
}

pub(crate) const REGISTRATION: Registration = Registration {
    validate_device: None,
    key: SETTING,
    feature: "ibl",
    open: open_producer,
    camera: || Ok(CAMERA),
};
impl Producer for Ibl {
    fn prepare<'a>(&'a self, s: &'a Snapshot, _: &[PosedSurface<'_>]) -> Result<Vec<AddLight<'a>>> {
        let cfg = decode(
            s.scene
                .setting(SETTING)
                .context("scene has no IBL settings")?,
        )?;
        Ok(vec![AddLight::new(
            "IBL",
            &[],
            Signal::Environment,
            move |g, _, _| {
                Ok(Contribution::Environment(
                    self.resources(g, s, cfg),
                    cfg.sky.then_some(backdrop),
                ))
            },
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        assets::primitives::sphere,
        render::MaterialPrograms,
        rhi::Backend,
        scene::{Entity, Instance, Material, Shading},
    };
    use glam::{Mat4, Quat};

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn environment_lights_dielectric_diffuse_and_metal_reflection() -> Result<()> {
        let mut world = World::default();
        let mesh = world.spawn(Entity {
            mesh: Some(Arc::new(sphere(48, 24))),
            ..Default::default()
        });
        for (y, metallic, roughness) in [(1.69, 0.0, 0.25), (-1.69, 1.0, 0.08)] {
            let mat = world.spawn(Entity {
                material: Some(Box::new(Material {
                    shading: Shading::Pbr,
                    base_color: [0.83, 0.38, 0.16, 1.],
                    metallic,
                    roughness,
                    ..Default::default()
                })),
                ..Default::default()
            });
            world.spawn(Entity {
                local: Mat4::from_scale_rotation_translation(
                    Vec3::splat(1.42),
                    Quat::IDENTITY,
                    Vec3::new(-4.15, y, 0.),
                ),
                instance: Some(Instance::new(mesh, Some(mat))),
                ..Default::default()
            });
        }
        let id = world.spawn(Entity {
            components: [(SETTING.into(), serde_json::to_value(Settings::default())?)].into(),
            ..Default::default()
        });
        world.validate()?;
        let mut materials = MaterialPrograms::default();
        crate::render::lighting::LightStack::register_builtin(&mut materials);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let ibl = Ibl(pool.install(bake::tables)?);
        let mut gpu = Backend::open()?;
        let camera = CAMERA;
        let extent = [320, 200];
        let mut settings = Settings::default();
        let mut frame = |cfg: Settings| {
            world
                .entities
                .get_mut(&id)
                .unwrap()
                .components
                .insert(SETTING.into(), serde_json::to_value(cfg)?);
            let view = Snapshot::new(&world, camera, extent, Arc::new(materials.clone()))?;
            let surfaces = crate::render::Forward::default().posed_surfaces(&view, |_| true)?;
            let layer = ibl.prepare(&view, &surfaces)?;
            gpu.execute(
                crate::render::pipeline::build_lit_surfaces(
                    &view,
                    surfaces,
                    layer,
                    ibl.uses_shadow_rays(),
                    |_, _, _, _| Ok(()),
                )?
                .compile()?,
                &pool,
            )
        };
        let center = |point: Vec3| {
            let clip = camera.view_projection(extent) * point.extend(1.);
            let p = (clip.truncate().truncate() / clip.w * 0.5 + 0.5)
                * glam::Vec2::new(extent[0] as f32, extent[1] as f32);
            (4 * (p.y as u32 * extent[0] + p.x as u32)) as usize
        };
        let dielectric = center(Vec3::new(-4.15, 1.69, 0.));
        let metal = center(Vec3::new(-4.15, -1.69, 0.));
        settings.view = View::Diffuse;
        let diffuse = frame(settings)?;
        assert_ne!(&diffuse.pixels[dielectric..dielectric + 3], &[0; 3]);
        assert_eq!(&diffuse.pixels[metal..metal + 3], &[0; 3]);
        settings.view = View::Specular;
        let specular = frame(settings)?;
        assert_ne!(&specular.pixels[metal..metal + 3], &[0; 3]);
        settings.yaw = std::f32::consts::FRAC_PI_2;
        let rotated = frame(settings)?;
        assert_ne!(specular.pixels, rotated.pixels);
        Ok(())
    }
}
