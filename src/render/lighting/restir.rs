//! Core ReSTIR Direct Illumination (DI) + GI-1.2 + SVGF lighting producer.
//!
//! Promotes ReSTIR DI out of `experiments/` into `render::lighting` so any core
//! world with `"lab.restir"` settings can run reservoir-resampled direct lighting,
//! hardware/inline/software ray occlusion, SVGF denoising, and GI-1.2 diffuse probes
//! without depending on experiment scene packages.
pub(crate) mod geometry;
pub(crate) mod graph;
mod ray_scene;

use crate::{
    rdg::Shader,
    render::{
        Camera, PosedSurface, Snapshot,
        accel::Traversal,
        lighting::{
            AddLight, Contribution, Producer, Registration, Signal,
            denoise::{self, Denoise},
            diffuse_gi::{self, DiffuseGi, Gi12ScreenProbeGi},
            direct::DirectLightAlgorithm,
        },
        lights::LightTable,
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        spirv as shader_bytes,
    },
    scene::{Id, World},
};
use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub const SETTING: &str = "lab.restir";
pub(crate) const VEGETATION_SETTING: &str = "lab.vegetation";
pub const LIGHT_MAX: u32 = 65536;
static GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u32)]
pub enum Sampling {
    Uniform,
    Ris,
    Restir,
    Reference,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LightSource {
    #[default]
    Auto,
    Scene,
    Bank,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RayBackend {
    #[default]
    Auto,
    Hardware,
    Inline,
    Software,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default)]
    pub gi: DiffuseGi,
    #[serde(default)]
    pub gi_revision: u64,
    pub lights: u32,
    pub candidates: u32,
    pub reference_samples: u32,
    pub ev: f32,
    pub sampling: Sampling,
    pub denoise: Denoise,
    #[serde(default)]
    pub light_source: LightSource,
    #[serde(default)]
    pub history_stats: bool,
    #[serde(default)]
    pub rays: RayBackend,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gi: DiffuseGi::Direct,
            gi_revision: 0,
            lights: 16384,
            candidates: 16,
            reference_samples: 256,
            ev: 0.,
            sampling: Sampling::Restir,
            denoise: Denoise::Svgf,
            light_source: LightSource::Auto,
            history_stats: false,
            rays: RayBackend::Auto,
        }
    }
}

impl Settings {
    pub fn resolve_rays(self, caps: crate::rhi::RayCapabilities, mega: bool) -> Result<Traversal> {
        if mega {
            ensure!(
                caps.pipeline && caps.clusters,
                "selected forest clusters require VK_NV_cluster_acceleration_structure and a KHR ray pipeline"
            );
            ensure!(
                matches!(self.rays, RayBackend::Auto | RayBackend::Hardware),
                "selected forest clusters require pipeline traversal; select adaptive geometry for inline or software queries"
            );
            return Ok(Traversal::Pipeline);
        }
        match self.rays {
            // Closest-hit GI uses the pipeline when available; ray queries remain
            // useful for direct occlusion and adapters without a ray pipeline.
            RayBackend::Auto if self.indirect() && caps.pipeline => Ok(Traversal::Pipeline),
            RayBackend::Auto if caps.inline => Ok(Traversal::Inline),
            RayBackend::Auto if caps.pipeline => Ok(Traversal::Pipeline),
            RayBackend::Auto => Ok(Traversal::Software),
            RayBackend::Hardware if !caps.pipeline => {
                bail!("hardware pipeline requires VK_KHR_ray_tracing_pipeline")
            }
            RayBackend::Inline if !caps.inline => {
                bail!("inline traversal requires VK_KHR_ray_query")
            }
            RayBackend::Hardware => Ok(Traversal::Pipeline),
            RayBackend::Inline => Ok(Traversal::Inline),
            RayBackend::Software => Ok(Traversal::Software),
        }
    }

    pub fn selected_rays(
        self,
        caps: crate::rhi::RayCapabilities,
        vegetation: Option<&serde_json::Value>,
    ) -> Result<Traversal> {
        let force_mega = vegetation
            .and_then(|v| v.get("mega_shadows"))
            .and_then(|v| v.as_bool())
            == Some(true);
        let prefer_mega = !force_mega
            && vegetation
                .and_then(|v| v.get("prefer_mega_shadows"))
                .and_then(|v| v.as_bool())
                == Some(true)
            && caps.pipeline
            && caps.clusters
            && matches!(self.rays, RayBackend::Auto | RayBackend::Hardware);
        self.resolve_rays(caps, force_mega || prefer_mega)
    }

    pub fn indirect(self) -> bool {
        self.gi != DiffuseGi::Direct
    }

    pub fn scene_lights(self, s: &Snapshot) -> bool {
        match self.light_source {
            LightSource::Auto => s.scene.lights.present,
            LightSource::Scene => true,
            LightSource::Bank => false,
        }
    }

    pub fn uses_history(self) -> bool {
        self.sampling == Sampling::Restir
            || self.denoise == Denoise::Svgf
            || matches!(self.gi, DiffuseGi::Single | DiffuseGi::Multi)
    }

    pub fn validate(self) -> Result<()> {
        ensure!(
            (1..=LIGHT_MAX).contains(&self.lights),
            "lights must be in 1..={LIGHT_MAX}"
        );
        ensure!(
            (1..=64).contains(&self.candidates),
            "candidates must be in 1..=64"
        );
        ensure!(
            (32..=512).contains(&self.reference_samples),
            "reference samples must be in 32..=512"
        );
        ensure!((-6. ..=6.).contains(&self.ev), "EV must be in [-6, 6]");
        Ok(())
    }
}

pub fn color_revision(raw: &serde_json::Value, composition: u64) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    composition.hash(&mut hash);
    for key in [
        "gi",
        "sampling",
        "denoise",
        "rays",
        "ev",
        "lights",
        "candidates",
        "reference_samples",
        "light_source",
    ] {
        raw.get(key).hash(&mut hash);
    }
    hash.finish()
}

pub fn read(world: &World) -> Result<(Id, Settings)> {
    let (id, raw) = world
        .first_raw_component(SETTING)
        .context("scene has no ReSTIR lighting settings")?;
    Ok((id, decode(raw)?))
}

pub fn decode(raw: &serde_json::Value) -> Result<Settings> {
    let cfg = Settings::deserialize(raw)?;
    cfg.validate()?;
    Ok(cfg)
}

pub fn camera(view: &str) -> Result<Camera> {
    let (target, distance, yaw, pitch) = match view {
        "overview" => ([0., 1.48, -4.25], 13.6, 0.075, 0.14),
        "contact" => ([0.2, 0.85, -1.6], 7.4, 0.48, 0.29),
        _ => bail!("restir camera overview/contact"),
    };
    Ok(Camera {
        target: Vec3::from_array(target),
        distance,
        yaw,
        pitch,
        near_floor: 0.,
    })
}

pub fn check_cluster_mode(
    raw: &serde_json::Value,
    caps: crate::rhi::RayCapabilities,
) -> Result<()> {
    decode(raw)?.resolve_rays(caps, true)?;
    Ok(())
}

pub fn validate_device(world: &World, caps: crate::rhi::RayCapabilities) -> Result<()> {
    read(world)?.1.selected_rays(
        caps,
        world
            .first_raw_component(VEGETATION_SETTING)
            .map(|(_, v)| v),
    )?;
    Ok(())
}

pub fn open_producer(world: &World, _: &rayon::ThreadPool) -> Result<Box<dyn Producer>> {
    read(world)?;
    Ok(Box::new(Restir::new()))
}

/// Core ReSTIR direct-illumination runtime with optional synthetic fallback light bank.
pub struct Restir {
    pub(crate) lights: LightTable,
    pub(crate) generation: u64,
    pub(crate) shadow: graph::ShadowCache,
}

impl Default for Restir {
    fn default() -> Self {
        Self::new()
    }
}

impl Restir {
    /// Construct a ReSTIR producer driven by authored scene lights.
    pub fn new() -> Self {
        Self::with_light_bank(LightTable::points(std::iter::empty()))
    }

    /// Construct a ReSTIR producer with an explicit fallback synthetic light bank.
    pub(crate) fn with_light_bank(lights: LightTable) -> Self {
        Self {
            lights,
            generation: GENERATION.fetch_add(1, Ordering::Relaxed),
            shadow: Default::default(),
        }
    }

    /// Construct a ReSTIR producer with an explicit history generation (used in tests).
    #[cfg(test)]
    pub(crate) fn with_generation(lights: LightTable, generation: u64) -> Self {
        Self {
            lights,
            generation,
            shadow: Default::default(),
        }
    }

    /// Composable RDG stage publishing visibility-resolved receiver surfaces & ray acceleration.
    pub fn surfaces_stage<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
        cfg: Settings,
    ) -> Result<AddLight<'a>> {
        let backend = cfg.selected_rays(s.ray_caps, s.scene.setting(VEGETATION_SETTING))?;
        let rigid = (backend == Traversal::Software)
            .then(|| self.shadow.get(&s.scene, surfaces, cfg.indirect()))
            .transpose()?
            .unwrap_or_default();
        Ok(AddLight::new(
            "Lighting surfaces",
            &[],
            Signal::Surfaces,
            move |g, inputs, _| {
                Ok(Contribution::Surfaces(Box::new(graph::receivers(
                    g, s, self, cfg, backend, inputs, rigid,
                )?)))
            },
        ))
    }

    /// Composable direct-lighting sampling stage (ReSTIR / RIS / Uniform / Reference).
    pub fn direct_stage<'a>(cfg: Settings) -> AddLight<'a> {
        RestirDirectAlgorithm::new(cfg).stage_owned()
    }

    /// Composable direct-illumination denoiser stage (SVGF / spatial A-Trous / passthrough).
    pub fn denoise_stage<'a>(cfg: Settings) -> AddLight<'a> {
        denoise::stage(cfg.denoise)
    }

    /// Composable indirect diffuse GI stage (GI-1.2 screen probes / disabled).
    pub fn diffuse_gi_stage<'a>(s: &'a Snapshot, cfg: Settings) -> AddLight<'a> {
        diffuse_gi::stage(s, cfg.gi)
    }

    pub fn prepare_with<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
        cfg: Settings,
    ) -> Result<Vec<AddLight<'a>>> {
        Ok(vec![
            self.surfaces_stage(s, surfaces, cfg)?,
            Self::direct_stage(cfg),
            Self::denoise_stage(cfg),
            Self::diffuse_gi_stage(s, cfg),
        ])
    }
}

/// Pluggable [`DirectLightAlgorithm`] implementing ReSTIR / RIS / Uniform / Reference direct sampling.
#[derive(Clone, Copy, Debug)]
pub struct RestirDirectAlgorithm {
    pub settings: Settings,
}

impl RestirDirectAlgorithm {
    pub const fn new(settings: Settings) -> Self {
        Self { settings }
    }

    pub(crate) fn stage_owned<'a>(self) -> AddLight<'a> {
        let cfg = self.settings;
        AddLight::new(
            "Many-light sampling",
            &[Signal::Surfaces],
            Signal::RawDirect,
            move |g, _, products| {
                Ok(Contribution::RawDirect(graph::sample_direct(
                    g,
                    products.surfaces()?,
                    cfg,
                )))
            },
        )
    }
}

impl RenderAlgorithm for RestirDirectAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: match self.settings.sampling {
                Sampling::Restir => "lighting.direct.restir",
                Sampling::Ris => "lighting.direct.ris",
                Sampling::Uniform => "lighting.direct.uniform",
                Sampling::Reference => "lighting.direct.reference",
            },
            label: "ReSTIR Many-Light Direct Illumination",
            module: RenderModuleKind::DirectLighting,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(shader_bytes!("restir_surface.comp")),
            Shader::Compute(shader_bytes!("restir_reproject.comp")),
            Shader::Compute(shader_bytes!("restir_reproject_stats.comp")),
            Shader::Compute(shader_bytes!("restir_initial.comp")),
            Shader::Compute(shader_bytes!("restir_spatial.comp")),
            Shader::Compute(shader_bytes!("restir_light.comp")),
            Shader::RayTracing(
                shader_bytes!("proxy_shadow.rgen"),
                shader_bytes!("mega_shadow.rmiss"),
                shader_bytes!("opaque_shadow.rchit"),
            ),
            Shader::ClusterShadows(
                shader_bytes!("mega_shadow.rgen"),
                shader_bytes!("mega_shadow.rmiss"),
                shader_bytes!("mega_shadow.rahit"),
            ),
        ]);
    }
}

impl DirectLightAlgorithm for RestirDirectAlgorithm {
    fn uses_shadow_rays(&self) -> bool {
        true
    }

    fn needs_motion(&self, _s: &Snapshot) -> bool {
        self.settings.uses_history()
    }

    fn stage<'a>(&'a self, _s: &'a Snapshot) -> AddLight<'a> {
        self.stage_owned()
    }
}

pub const REGISTRATION: Registration = Registration {
    validate_device: Some(validate_device),
    key: SETTING,
    feature: "restir",
    open: open_producer,
    camera: || camera("overview"),
};

impl Producer for Restir {
    fn uses_shadow_rays(&self) -> bool {
        true
    }

    fn needs_motion(&self, s: &Snapshot) -> bool {
        s.scene
            .setting(SETTING)
            .and_then(|v| decode(v).ok())
            .is_some_and(Settings::uses_history)
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        RestirDirectAlgorithm::new(Settings::default()).prewarm_shaders(shaders);
        denoise::SvgfDenoiser.prewarm_shaders(shaders);
        Gi12ScreenProbeGi::new(DiffuseGi::Multi).prewarm_shaders(shaders);
    }

    fn prepare<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
    ) -> Result<Vec<AddLight<'a>>> {
        let cfg = decode(
            s.scene
                .setting(SETTING)
                .context("missing ReSTIR settings")?,
        )?;
        self.prepare_with(s, surfaces, cfg)
    }
}
