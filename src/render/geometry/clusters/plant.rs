//! Plant wind simulation, hybrid triangle/voxel LOD controls, and aerial perspective pass.
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Shader},
    render::{FrameGraph, SceneLayers, Snapshot},
    scene::{Id, LightKind, World},
    sim::{SimulationData, SimulationSystem, SystemAccess, SystemContext, SystemOrder},
};
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde::{Deserialize, Serialize};

pub const PLANT_SETTING: &str = "lab.vegetation";
pub const DEFAULT_SUN_DIRECTION: Vec3 = Vec3::new(0.42, -0.73, -0.55);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[repr(u32)]
#[serde(rename_all = "lowercase")]
pub enum FoliageMode {
    #[default]
    Auto,
    Triangles,
    Voxels,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BrickRaster {
    #[default]
    Auto,
    Compute,
    Mesh,
    Compare,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AtmospherePreset {
    #[default]
    Meadow,
    River,
    Citadel,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct DistanceHaze {
    pub start_m: f32,
    pub end_m: f32,
    pub max_opacity: f32,
}
impl DistanceHaze {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.start_m.is_finite()
                && self.end_m.is_finite()
                && self.start_m >= 0.
                && self.end_m > self.start_m
                && (0. ..=1.).contains(&self.max_opacity),
            "invalid aerial perspective distances or opacity"
        );
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct PlantSettings {
    pub time: f32,
    pub wind: f32,
    pub pixels: f32,
    pub mode: FoliageMode,
    #[serde(default)]
    pub raster: BrickRaster,
    pub visualize: bool,
    #[serde(default)]
    pub coarse_shadows: bool,
    #[serde(default)]
    pub mega_shadows: bool,
    #[serde(default)]
    pub prefer_mega_shadows: bool,
    #[serde(default)]
    pub rebuild_clusters: bool,
    #[serde(default)]
    pub preset: AtmospherePreset,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub haze: Option<DistanceHaze>,
    /// Optional explicit true 3D sun direction (pointing toward the sun, may have `y < 0` at night)
    /// driving continuous 24-hour day/twilight/night sky, moon, stars, and dynamic horizon haze.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_sun_dir: Option<[f32; 3]>,
}

impl Default for PlantSettings {
    fn default() -> Self {
        Self {
            time: 0.,
            wind: 1.,
            pixels: 1.45,
            mode: FoliageMode::Auto,
            raster: BrickRaster::Auto,
            visualize: false,
            coarse_shadows: false,
            mega_shadows: false,
            prefer_mega_shadows: false,
            rebuild_clusters: false,
            preset: AtmospherePreset::Meadow,
            haze: None,
            sky_sun_dir: None,
        }
    }
}

impl PlantSettings {
    pub fn decode(raw: &serde_json::Value) -> Result<Self> {
        let s = Self::deserialize(raw)?;
        if let Some(haze) = s.haze {
            haze.validate()?;
        }
        ensure!(
            (0. ..=4096.).contains(&s.time)
                && (0. ..=2.).contains(&s.wind)
                && (0.1..=16.).contains(&s.pixels),
            "invalid vegetation time, wind or pixel threshold"
        );
        Ok(s)
    }

    pub fn read(world: &World) -> Result<(Id, Self)> {
        let (id, raw) = world
            .first_raw_component(PLANT_SETTING)
            .context("open a scene with vegetation settings first")?;
        Ok((id, Self::decode(raw)?))
    }
}

/// Frame-rate wind phase driver for GPU-skinned `PlantGeometry` hierarchies.
pub struct WindSystem;

impl SimulationSystem for WindSystem {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(PLANT_SETTING),
            after: &[],
        }
    }
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Vegetation wind",
            reads: &[SimulationData::Component(PLANT_SETTING)],
            writes: &[SimulationData::Component(PLANT_SETTING)],
        }
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        if dt == 0. {
            return Ok(());
        }
        let Some((id, raw)) = cx.first_raw_component(PLANT_SETTING)? else {
            return Ok(());
        };
        let mut settings = PlantSettings::decode(raw)?;
        settings.time = (settings.time + dt).rem_euclid(4096.);
        cx.set_component(id, PLANT_SETTING, serde_json::to_value(settings)?)
    }
}

pub(crate) fn render_atmosphere(
    graph: &mut FrameGraph,
    snapshot: &Snapshot,
    inputs: SceneLayers,
    debug: bool,
    settings: PlantSettings,
) {
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Atmosphere {
        inverse_vp: [f32; 16],
        eye: [f32; 4],
        sun: [f32; 4],
        params: [u32; 4],
        vp: [f32; 16],
        haze: [f32; 4],
    }
    let [width, height] = snapshot.extent;
    let dynamic_sky = settings.sky_sun_dir.is_some();
    let (sun_direction, strength) = if let Some(explicit) = settings.sky_sun_dir {
        let dir = Vec3::from_array(explicit).normalize_or_zero();
        let elev = ((dir.y + 0.08) / 0.36).clamp(0.0, 1.0);
        (dir, elev * elev * (3.0 - 2.0 * elev))
    } else {
        let sun = snapshot
            .scene
            .lights()
            .iter()
            .filter(|light| light.kind == LightKind::Directional)
            .map(|light| {
                (
                    -light.direction,
                    light.radiance.iter().sum::<f32>() * (1. - light.sky_fraction),
                )
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let (dir, s) = sun.unwrap_or((
            -DEFAULT_SUN_DIRECTION.normalize(),
            if snapshot.scene.lights.present {
                0.
            } else {
                3.
            },
        ));
        (dir, (s / 3.).min(1.))
    };
    let deferred_lighting = snapshot.scene.setting("lab.restir").is_some()
        || snapshot.scene.setting("engine.lighting.direct").is_some()
        || snapshot.scene.setting("engine.lighting.gi").is_some();
    let view = Atmosphere {
        inverse_vp: snapshot.view_projection().inverse().to_cols_array(),
        eye: snapshot.camera.eye().extend(0.).into(),
        sun: sun_direction.extend(strength).into(),
        params: [
            width,
            height,
            u32::from(debug)
                | (u32::from(inputs.has_backdrop) << 1)
                | (u32::from(deferred_lighting) << 2)
                | (u32::from(dynamic_sky) << 3),
            match settings.preset {
                AtmospherePreset::River => 1,
                AtmospherePreset::Citadel => 2,
                _ => 0,
            },
        ],
        vp: snapshot.view_projection().to_cols_array(),
        haze: settings
            .haze
            .map_or([0.; 4], |h| [h.start_m, h.end_m, h.max_opacity, 1.]),
    };
    let view = graph.input(
        "Vegetation atmosphere view",
        bytemuck::bytes_of(&view).to_vec(),
    );
    graph.pass_in(
        PassPhase::Lighting,
        "Vegetation atmosphere",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/vegetation_sky.comp.spv"
                ))),
                bindings: vec![
                    (inputs.ids, Access::ComputeSample),
                    (inputs.depth, Access::ComputeSample),
                    (inputs.color, Access::ComputeReadWrite),
                    (view, Access::ComputeRead),
                ],
                push: vec![],
            },
            groups: [width.div_ceil(8), height.div_ceil(8), 1],
        },
    );
}
