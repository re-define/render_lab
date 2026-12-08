use crate::rdg::{ImageDesc, ImageFormat, ImageViewDimension, PassPhase, Storage};
use crate::render::FrameGraph;
use crate::render::lighting::{
    AddLight, COMPOSITION_SETTING, Contribution, Signal, enabled_in_world, layer_enabled,
};
use crate::render::pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind};
mod bake;

use crate::{
    rdg::{Access, Dispatch, Op, Resource, Shader},
    render::{Camera, Snapshot},
    scene::{LightKind, World},
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

pub const SETTING: &str = "lab.ibl";
pub const CONTROLS_BYTES: usize = std::mem::size_of::<Uniform>();
pub const CAMERA: Camera = Camera {
    target: Vec3::ZERO,
    distance: 8.1,
    yaw: 0.,
    pitch: 0.01,
    near_floor: 0.,
};

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
#[serde(rename_all = "lowercase")]
pub enum View {
    #[default]
    Combined,
    Diffuse,
    Specular,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// Embedded studio HDR equirectangular image baked to a hardware Cubemap + L2 SH.
    #[default]
    Studio,
    /// Physically-inspired Rayleigh + Mie + Ground-Bounce atmospheric sky Cubemap + L2 SH.
    Sky,
}

fn default_turbidity() -> f32 {
    2.5
}

fn default_ground_albedo() -> [f32; 3] {
    [0.18, 0.17, 0.15]
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Settings {
    pub exposure: f32,
    pub yaw: f32,
    pub sky: bool,
    pub view: View,
    #[serde(default)]
    pub source: Source,
    /// Optional external `.hdr` equirectangular asset path (overrides `source` when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_path: Option<String>,
    /// Optional explicit direction *toward* the sun for `Source::Sky` (auto-inherited from
    /// the scene's primary directional light when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_direction: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_color: Option<[f32; 3]>,
    #[serde(default = "default_turbidity")]
    pub turbidity: f32,
    #[serde(default = "default_ground_albedo")]
    pub ground_albedo: [f32; 3],
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            exposure: 0.,
            yaw: 0.,
            sky: false,
            view: View::Combined,
            source: Source::Studio,
            hdr_path: None,
            sun_direction: None,
            sun_color: None,
            turbidity: default_turbidity(),
            ground_albedo: default_ground_albedo(),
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
        (-8. ..=8.).contains(&settings.exposure)
            && settings.yaw.is_finite()
            && (1.0..=10.0).contains(&settings.turbidity),
        "invalid IBL exposure, rotation, or turbidity"
    );
    Ok(settings)
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Uniform {
    inverse_vp: [f32; 16],
    eye: [f32; 4],
    controls: [f32; 4], // exposure, yaw, display channel, maxMip
    screen: [u32; 4],
    sh: [[f32; 4]; 9], // cosine-convolved L2 spherical harmonics / PI
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum BakeKey {
    HdrFile(String),
    Sky {
        sun_dir: [i32; 3],
        sun_color: [i32; 3],
        turbidity: i32,
        ground: [i32; 3],
    },
}

fn quantize3(v: Vec3) -> [i32; 3] {
    [
        (v.x * 1000.0).round() as i32,
        (v.y * 1000.0).round() as i32,
        (v.z * 1000.0).round() as i32,
    ]
}

/// Allocate a neutral 1x1x6 black hardware cubemap + zeroed controls for scenes without active IBL.
pub(in crate::render) fn disabled_environment_resources(
    g: &mut FrameGraph,
) -> (Resource, Resource) {
    let staging = g.input("Disabled environment cube staging", vec![0u8; 6 * 8]);
    let cube = g.resource(
        "Disabled environment cubemap",
        Storage::Image(
            ImageDesc::new([1, 1], ImageFormat::Rgba16Float)
                .with_dimension(ImageViewDimension::Cube),
        ),
    );
    g.pass_in(
        PassPhase::Lighting,
        "Upload disabled environment cubemap",
        Op::WritePixels {
            buffer: staging,
            image: cube,
        },
    );
    let controls = g.input("Disabled environment controls", vec![0u8; CONTROLS_BYTES]);
    (cube, controls)
}

pub(super) struct Ibl {
    studio: Arc<bake::BakedCube>,
    cache: Mutex<HashMap<BakeKey, Arc<bake::BakedCube>>>,
}

impl Ibl {
    pub(super) fn new(tasks: &rayon::ThreadPool) -> Result<Self> {
        let packed = crate::assets::cooked_bytes("ibl-studio-cube", 2, bake::HDR, || {
            tasks.install(bake::bake_studio)
        })?;
        let studio = Arc::new(bake::BakedCube::from_packed(&packed)?);
        Ok(Self {
            studio,
            cache: Mutex::default(),
        })
    }

    fn resolve_cube(&self, s: &Snapshot, cfg: &Settings) -> Result<Arc<bake::BakedCube>> {
        if let Some(path) = cfg.hdr_path.as_deref().filter(|p| !p.is_empty()) {
            let key = BakeKey::HdrFile(path.to_owned());
            if let Some(hit) = self.cache.lock().unwrap().get(&key).cloned() {
                return Ok(hit);
            }
            let packed = bake::bake_hdr_file(Path::new(path))?;
            let baked = Arc::new(bake::BakedCube::from_packed(&packed)?);
            self.cache.lock().unwrap().insert(key, baked.clone());
            return Ok(baked);
        }
        match cfg.source {
            Source::Studio => Ok(self.studio.clone()),
            Source::Sky => {
                let primary_sun = s
                    .scene
                    .lights()
                    .iter()
                    .filter(|l| l.kind == LightKind::Directional && l.sky_fraction < 0.5)
                    .max_by(|a, b| {
                        a.radiance
                            .iter()
                            .sum::<f32>()
                            .total_cmp(&b.radiance.iter().sum::<f32>())
                    });
                let sun_dir = cfg
                    .sun_direction
                    .map(Vec3::from)
                    .or_else(|| primary_sun.map(|l| -l.direction))
                    .unwrap_or_else(|| Vec3::new(-0.42, 0.55, 0.72))
                    .normalize_or_zero();
                let sun_color = cfg
                    .sun_color
                    .map(Vec3::from)
                    .or_else(|| {
                        primary_sun.map(|l| {
                            let c = Vec3::from(l.radiance);
                            let peak = c.max_element().max(1e-3);
                            (c / peak).max(Vec3::splat(0.1))
                        })
                    })
                    .unwrap_or_else(|| Vec3::new(1.0, 0.92, 0.80));
                let ground = Vec3::from(cfg.ground_albedo);
                let key = BakeKey::Sky {
                    sun_dir: quantize3(sun_dir),
                    sun_color: quantize3(sun_color),
                    turbidity: (cfg.turbidity * 100.0).round() as i32,
                    ground: quantize3(ground),
                };
                if let Some(hit) = self.cache.lock().unwrap().get(&key).cloned() {
                    return Ok(hit);
                }
                let packed = bake::bake_procedural_sky(sun_dir, sun_color, cfg.turbidity, ground);
                let baked = Arc::new(bake::BakedCube::from_packed(&packed)?);
                let mut cache = self.cache.lock().unwrap();
                if cache.len() > 8 {
                    cache.clear();
                }
                cache.insert(key, baked.clone());
                Ok(baked)
            }
        }
    }

    pub(super) fn resources(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        cfg: &Settings,
    ) -> Result<(Resource, Resource)> {
        let baked = self.resolve_cube(s, cfg)?;
        let staging = g.resident_input("HDR environment cubemap mip chain", baked.texels.clone());
        let cube = g.resource(
            "HDR environment cubemap",
            Storage::Image(
                ImageDesc::new([bake::CUBE_SIZE, bake::CUBE_SIZE], ImageFormat::Rgba16Float)
                    .with_dimension(ImageViewDimension::Cube)
                    .with_mip_levels(bake::CUBE_MIPS),
            ),
        );
        g.pass_in(
            PassPhase::Lighting,
            "Upload HDR environment cubemap",
            Op::WritePixels {
                buffer: staging,
                image: cube,
            },
        );
        let [w, h] = s.extent;
        let uniform = Uniform {
            inverse_vp: s.view_projection().inverse().to_cols_array(),
            eye: s.camera.eye().extend(1.).to_array(),
            controls: [
                cfg.exposure.exp2(),
                cfg.yaw,
                cfg.view as u32 as f32,
                (bake::CUBE_MIPS - 1) as f32,
            ],
            screen: [w, h, 0, 0],
            sh: baked.sh,
        };
        let uniform = g.input(
            "IBL camera, exposure and rotation",
            bytemuck::bytes_of(&uniform).to_vec(),
        );
        Ok((cube, uniform))
    }
}

fn backdrop(
    g: &mut FrameGraph,
    ids: Resource,
    color: Resource,
    (cube, uniform): (Resource, Resource),
) {
    use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeSample as S};
    let [w, h] = g.extent;
    g.pass_in(
        PassPhase::Lighting,
        "Environment backdrop",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(crate::render::spirv!("ibl_sky.comp")),
                bindings: vec![(ids, S), (color, RW), (cube, S), (uniform, R)],
                push: vec![],
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
}

/// Pluggable environment/sky lighting algorithm publishing [`Signal::Environment`].
pub trait EnvironmentAlgorithm: RenderAlgorithm {
    fn stage<'a>(&'a self, s: &'a Snapshot) -> Result<AddLight<'a>>;
    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        self.stage(s).map(Some)
    }
}

/// Cooked hardware cubemap (GGX specular mip chain + L2 spherical harmonics) environment.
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
            label: "Hardware Cubemap IBL (Multi-Scattering GGX + L2 SH)",
            module: RenderModuleKind::Environment,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.push(Shader::Compute(crate::render::spirv!("ibl_sky.comp")));
    }
}

impl EnvironmentAlgorithm for BakedIblEnvironment {
    fn stage<'a>(&'a self, s: &'a Snapshot) -> Result<AddLight<'a>> {
        let cfg = decode(
            s.scene
                .setting(SETTING)
                .context("scene has no IBL settings")?,
        )?;
        let draw_sky = cfg.sky;
        Ok(AddLight::new(
            "IBL",
            &[],
            Signal::Environment,
            move |g, _, _| {
                Ok(Contribution::Environment(
                    self.0.resources(g, s, &cfg)?,
                    draw_sky.then_some(backdrop),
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
                    disabled_environment_resources(g),
                    None,
                ))
            },
        ))
    }
}

/// Lazy scene-backed [`EnvironmentAlgorithm`] installed directly into `PipelineModules::environment`.
/// Honors live `lab.composition["ibl"]` hot-toggling and lazy [`RenderAlgorithm::prepare_feature`].
pub struct SceneLayerEnvironment {
    feature: &'static str,
    baked: OnceLock<BakedIblEnvironment>,
}

impl SceneLayerEnvironment {
    pub fn open(world: &World, tasks: &rayon::ThreadPool, feature: &'static str) -> Result<Self> {
        read(world)?;
        let baked = OnceLock::new();
        if enabled_in_world(world, feature) {
            let _ = baked.set(BakedIblEnvironment::new(tasks)?);
        }
        Ok(Self { feature, baked })
    }
}

impl RenderAlgorithm for SceneLayerEnvironment {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "environment.scene_ibl",
            label: "Scene Hardware Cubemap IBL",
            module: RenderModuleKind::Environment,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.push(Shader::Compute(crate::render::spirv!("ibl_sky.comp")));
    }

    fn prepare_feature(
        &self,
        feature: &str,
        world: &World,
        tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        if feature == self.feature && self.baked.get().is_none() {
            read(world)?;
            let _ = self.baked.set(BakedIblEnvironment::new(tasks)?);
        }
        Ok(())
    }
}

impl EnvironmentAlgorithm for SceneLayerEnvironment {
    fn stage<'a>(&'a self, s: &'a Snapshot) -> Result<AddLight<'a>> {
        self.stage_for(s)?
            .ok_or_else(|| anyhow::anyhow!("environment feature '{}' is inactive", self.feature))
    }

    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        if !layer_enabled(s.scene.setting(COMPOSITION_SETTING), self.feature) {
            return Ok(None);
        }
        let Some(env) = self.baked.get() else {
            return Ok(None);
        };
        env.stage_for(s)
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
        let materials = MaterialPrograms::default();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let ibl = Arc::new(BakedIblEnvironment::new(&pool)?);
        let renderer = crate::render::Forward::default().with_modules(
            crate::render::pipeline::PipelineModules::default().with_environment(ibl),
        );
        let mut gpu = Backend::open()?;
        let camera = CAMERA;
        let extent = [320, 200];
        let mut settings = Settings::default();
        let mut frame = |cfg: &Settings| {
            world
                .entities
                .get_mut(&id)
                .unwrap()
                .components
                .insert(SETTING.into(), serde_json::to_value(cfg)?);
            let view = Snapshot::new(&world, camera, extent, Arc::new(materials.clone()))?;
            gpu.execute(
                crate::render::Technique::build(&renderer, &view)?.compile()?,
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
        let diffuse = frame(&settings)?;
        assert_ne!(&diffuse.pixels[dielectric..dielectric + 3], &[0; 3]);
        assert_eq!(&diffuse.pixels[metal..metal + 3], &[0; 3]);
        settings.view = View::Specular;
        let specular = frame(&settings)?;
        assert_ne!(&specular.pixels[metal..metal + 3], &[0; 3]);
        settings.yaw = std::f32::consts::FRAC_PI_2;
        let rotated = frame(&settings)?;
        assert_ne!(specular.pixels, rotated.pixels);
        // Also verify procedural atmospheric sky cubemap + backdrop on the RTX GPU.
        settings.source = Source::Sky;
        settings.view = View::Combined;
        settings.sky = true;
        settings.yaw = 0.0;
        let sky_frame = frame(&settings)?;
        assert_ne!(
            &sky_frame.pixels[metal..metal + 3],
            &[0; 3],
            "procedural sky cubemap must reflect on metal sphere"
        );
        Ok(())
    }
}
