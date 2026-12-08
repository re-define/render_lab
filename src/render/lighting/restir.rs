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

    /// Composable RDG stage publishing visibility-resolved receiver surfaces & ray acceleration
    /// using an explicit [`AccelAlgorithm`] from [`PipelineModules::accel`].
    pub(crate) fn surfaces_stage_with<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
        cfg: Settings,
        accel: Arc<dyn crate::render::accel::AccelAlgorithm>,
        indirect: bool,
        uses_history: bool,
    ) -> Result<AddLight<'a>> {
        let backend = accel.resolve_traversal(s)?;
        let rigid = (backend == Traversal::Software)
            .then(|| self.shadow.get(&s.scene, surfaces, indirect))
            .transpose()?
            .unwrap_or_default();
        Ok(AddLight::new(
            "Lighting surfaces",
            &[],
            Signal::Surfaces,
            move |g, inputs, _| {
                Ok(Contribution::Surfaces(Box::new(graph::receivers(
                    g,
                    s,
                    self,
                    cfg,
                    accel,
                    indirect,
                    uses_history,
                    inputs,
                    rigid,
                )?)))
            },
        ))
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

/// Scene-configured [`AccelAlgorithm`] installed in [`PipelineModules::accel`] for live worlds.
/// Resolves hardware pipeline / inline query / software BVH per snapshot so live ray-mode switches
/// keep working while respecting explicit [`PipelineModules::with_accel`] overrides.
#[derive(Default)]
pub struct SceneRayAccel;

impl RenderAlgorithm for SceneRayAccel {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "accel.scene_auto",
            label: "Scene Auto Ray Acceleration",
            module: RenderModuleKind::Acceleration,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        crate::render::accel::HardwareRayPipelineAccel.prewarm_shaders(shaders);
        crate::render::accel::SoftwareBvhAccel.prewarm_shaders(shaders);
    }
}

impl crate::render::accel::AccelAlgorithm for SceneRayAccel {
    fn traversal(&self) -> Traversal {
        Traversal::Pipeline
    }

    fn resolve_traversal(&self, s: &Snapshot) -> Result<Traversal> {
        let cfg = s
            .scene
            .setting(SETTING)
            .map(decode)
            .transpose()?
            .unwrap_or_default();
        cfg.selected_rays(s.ray_caps, s.scene.setting(VEGETATION_SETTING))
    }

    fn build_ray_scene(
        &self,
        g: &mut crate::render::FrameGraph,
        request: &crate::render::accel::RaySceneRequest,
    ) -> Result<crate::render::accel::RayScene> {
        crate::render::accel::HardwareRayPipelineAccel.build_ray_scene(g, request)
    }

    fn build_ray_scene_for(
        &self,
        g: &mut crate::render::FrameGraph,
        s: &Snapshot,
        request: &crate::render::accel::RaySceneRequest,
    ) -> Result<crate::render::accel::RayScene> {
        crate::render::accel::accel_algorithm(self.resolve_traversal(s)?)
            .build_ray_scene(g, request)
    }

    fn build_material_hits_for(
        &self,
        g: &mut crate::render::FrameGraph,
        s: &Snapshot,
        occluders: &crate::render::accel::RayScene,
        request: &crate::render::accel::RaySceneRequest,
    ) -> Result<crate::render::accel::RayScene> {
        crate::render::accel::accel_algorithm(self.resolve_traversal(s)?)
            .build_material_hits(g, occluders, request)
    }
}

fn active_scene_settings(s: &Snapshot) -> Result<Option<Settings>> {
    if !super::layer_enabled(s.scene.setting(super::COMPOSITION_SETTING), "restir") {
        return Ok(None);
    }
    s.scene.setting(SETTING).map(decode).transpose()
}

/// Scene-configured [`DirectLightAlgorithm`] installed in [`PipelineModules::direct_lighting`].
#[derive(Default)]
pub struct SceneDirectLighting;

impl RenderAlgorithm for SceneDirectLighting {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "lighting.direct.scene_restir",
            label: "Scene ReSTIR Direct Illumination",
            module: RenderModuleKind::DirectLighting,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        RestirDirectAlgorithm::new(Settings::default()).prewarm_shaders(shaders);
    }
}

impl DirectLightAlgorithm for SceneDirectLighting {
    fn uses_shadow_rays(&self) -> bool {
        true
    }

    fn uses_shadow_rays_for(&self, s: &Snapshot) -> bool {
        active_scene_settings(s).ok().flatten().is_some()
    }

    fn needs_motion(&self, s: &Snapshot) -> bool {
        active_scene_settings(s)
            .ok()
            .flatten()
            .is_some_and(|cfg| cfg.sampling == Sampling::Restir)
    }

    fn stage<'a>(&'a self, _s: &'a Snapshot) -> AddLight<'a> {
        RestirDirectAlgorithm::new(Settings::default()).stage_owned()
    }

    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        Ok(active_scene_settings(s)?.map(|cfg| RestirDirectAlgorithm::new(cfg).stage_owned()))
    }
}

/// Scene-configured [`DenoiserAlgorithm`] installed in [`PipelineModules::denoiser`].
#[derive(Default)]
pub struct SceneDenoiser;

impl RenderAlgorithm for SceneDenoiser {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "denoise.scene_restir",
            label: "Scene Direct-Light Denoiser",
            module: RenderModuleKind::Denoiser,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        denoise::SvgfDenoiser.prewarm_shaders(shaders);
    }
}

impl denoise::DenoiserAlgorithm for SceneDenoiser {
    fn needs_motion(&self, s: &Snapshot) -> bool {
        active_scene_settings(s)
            .ok()
            .flatten()
            .is_some_and(|cfg| cfg.denoise == Denoise::Svgf)
    }

    fn denoise(
        &self,
        g: &mut crate::render::FrameGraph,
        scene: &super::SurfaceLighting,
        samples: super::Samples,
    ) -> crate::rdg::Resource {
        denoise::SvgfDenoiser.denoise(g, scene, samples)
    }

    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        Ok(active_scene_settings(s)?.map(|cfg| denoise::stage(cfg.denoise)))
    }
}

/// Scene-configured [`GlobalIlluminationAlgorithm`] installed in [`PipelineModules::global_illumination`].
#[derive(Default)]
pub struct SceneDiffuseGi;

impl RenderAlgorithm for SceneDiffuseGi {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "gi.scene_gi12",
            label: "Scene GI-1.2 Diffuse Global Illumination",
            module: RenderModuleKind::GlobalIllumination,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        Gi12ScreenProbeGi::new(DiffuseGi::Multi).prewarm_shaders(shaders);
    }
}

impl diffuse_gi::GlobalIlluminationAlgorithm for SceneDiffuseGi {
    fn mode(&self) -> DiffuseGi {
        DiffuseGi::Multi
    }

    fn uses_shadow_rays_for(&self, s: &Snapshot) -> bool {
        active_scene_settings(s)
            .ok()
            .flatten()
            .is_some_and(Settings::indirect)
    }

    fn needs_motion(&self, s: &Snapshot) -> bool {
        active_scene_settings(s)
            .ok()
            .flatten()
            .is_some_and(|cfg| matches!(cfg.gi, DiffuseGi::Single | DiffuseGi::Multi))
    }

    fn stage<'a>(&'a self, s: &'a Snapshot) -> AddLight<'a> {
        diffuse_gi::stage(s, DiffuseGi::Multi)
    }

    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        Ok(active_scene_settings(s)?.map(|cfg| diffuse_gi::stage(s, cfg.gi)))
    }
}

/// Auto-provisioned `Signal::Surfaces` + ray acceleration stage when a lighting module in
/// [`PipelineModules`] (e.g. standalone [`Gi12ScreenProbeGi`] or [`RestirDirectAlgorithm`])
/// requires reconstructed receiver surfaces without a [`Restir`] producer in [`LightStack`].
pub(in crate::render) fn standalone_surfaces_stage<'a>(
    s: &'a Snapshot,
    accel: Arc<dyn crate::render::accel::AccelAlgorithm>,
    indirect: bool,
    uses_history: bool,
) -> Result<AddLight<'a>> {
    let cfg = s
        .scene
        .setting(SETTING)
        .map(decode)
        .transpose()?
        .unwrap_or_default();
    let backend = accel.resolve_traversal(s)?;
    let technique = Restir::new();
    let rigid = if backend == Traversal::Software {
        let surfaces = crate::render::Forward::default().posed_surfaces(s, |_| true)?;
        technique.shadow.get(&s.scene, &surfaces, indirect)?
    } else {
        Default::default()
    };
    Ok(AddLight::new(
        "Lighting surfaces",
        &[],
        Signal::Surfaces,
        move |g, inputs, _| {
            Ok(Contribution::Surfaces(Box::new(graph::receivers(
                g,
                s,
                &technique,
                cfg,
                accel,
                indirect,
                uses_history,
                inputs,
                rigid,
            )?)))
        },
    ))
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

    fn prepare_surfaces<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
        accel: Arc<dyn crate::render::accel::AccelAlgorithm>,
        indirect: bool,
        uses_history: bool,
    ) -> Result<Option<AddLight<'a>>> {
        let cfg = decode(
            s.scene
                .setting(SETTING)
                .context("missing ReSTIR settings")?,
        )?;
        Ok(Some(self.surfaces_stage_with(
            s,
            surfaces,
            cfg,
            accel,
            indirect,
            uses_history,
        )?))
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
        let backend = cfg.selected_rays(s.ray_caps, s.scene.setting(VEGETATION_SETTING))?;
        let accel: Arc<dyn crate::render::accel::AccelAlgorithm> =
            Arc::from(crate::render::accel::accel_algorithm(backend));
        Ok(vec![
            self.surfaces_stage_with(s, surfaces, cfg, accel, cfg.indirect(), cfg.uses_history())?,
            RestirDirectAlgorithm::new(cfg).stage_owned(),
            denoise::stage(cfg.denoise),
            diffuse_gi::stage(s, cfg.gi),
        ])
    }
}
