//! Core ReSTIR Direct Illumination (DI) + GI-1.2 + SVGF lighting producer.
//!
//! Promotes ReSTIR DI out of `experiments/` into `render::lighting` so any core
//! world with `"lab.restir"` settings can run reservoir-resampled direct lighting,
//! hardware/inline/software ray occlusion, SVGF denoising, and GI-1.2 diffuse probes
//! without depending on experiment scene packages.
pub(crate) mod geometry;
pub(crate) mod graph;
pub mod math;
mod ray_scene;

use crate::{
    rdg::Shader,
    render::{
        Camera, PosedSurface, Snapshot,
        accel::Traversal,
        denoise::{self, Denoise},
        lighting::{
            AddLight, Contribution, Signal,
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
            denoise: Denoise::Relax,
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
            || self.denoise.uses_temporal_history()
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
    let comp = world
        .first_raw_component(super::COMPOSITION_SETTING)
        .map(|(_, v)| v);
    let veg = world
        .first_raw_component(VEGETATION_SETTING)
        .map(|(_, v)| v);
    let indirect = world
        .first_raw_component(diffuse_gi::SETTING)
        .map(|(_, v)| diffuse_gi::decode_settings(v))
        .transpose()?
        .filter(|_| super::layer_enabled(comp, "gi"))
        .map(|g| g.mode != DiffuseGi::Direct);
    if let Some((_, raw)) = world.first_raw_component(crate::render::accel::interface::SETTING)
        && super::layer_enabled(comp, "accel")
    {
        let accel_cfg = crate::render::accel::interface::decode_settings(raw)?;
        let cfg = Settings {
            rays: accel_cfg.rays,
            gi: if indirect.unwrap_or(false) {
                DiffuseGi::Multi
            } else {
                DiffuseGi::Direct
            },
            ..Default::default()
        };
        let mega = accel_cfg.mega_shadows
            || (accel_cfg.prefer_mega_shadows
                && caps.pipeline
                && caps.clusters
                && matches!(accel_cfg.rays, RayBackend::Auto | RayBackend::Hardware));
        cfg.resolve_rays(caps, mega)?;
        return Ok(());
    }
    if let Some((_, raw)) = world.first_raw_component(SETTING)
        && super::layer_enabled(comp, "restir")
    {
        let mut cfg = decode(raw)?;
        if let Some(ind) = indirect {
            cfg.gi = if ind {
                DiffuseGi::Multi
            } else {
                DiffuseGi::Direct
            };
        }
        cfg.selected_rays(caps, veg)?;
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct CachedAliasTables {
    pub global: Arc<[u8]>,
    pub unbounded: Arc<[u8]>,
    pub cell_size: f32,
    pub has_unbounded: bool,
}

type AliasTableCache =
    std::sync::Mutex<Option<((bool, u64, u32, math::DirectionalSplit), CachedAliasTables)>>;

/// Core ReSTIR direct-illumination runtime with optional synthetic fallback light bank.
pub struct Restir {
    pub(crate) lights: LightTable,
    pub(crate) generation: u64,
    pub(crate) shadow: graph::ShadowCache,
    frame_clock: std::sync::Mutex<std::collections::HashMap<crate::rdg::ViewId, u32>>,
    last_region_origin: std::sync::Mutex<std::collections::HashMap<crate::rdg::ViewId, [i64; 2]>>,
    alias_cache: AliasTableCache,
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
            frame_clock: Default::default(),
            last_region_origin: Default::default(),
            alias_cache: Default::default(),
        }
    }

    pub(crate) fn alias_tables(
        &self,
        authored: bool,
        signature: u64,
        bytes: &[u8],
        active_count: u32,
        split: math::DirectionalSplit,
    ) -> CachedAliasTables {
        let key = (authored, signature, active_count, split);
        let mut cache = self.alias_cache.lock().unwrap();
        if let Some((cached_key, cached)) = cache.as_ref()
            && *cached_key == key
        {
            return cached.clone();
        }
        let global = math::AliasTable::from_gpu_light_bytes_for_split(bytes, active_count, split)
            .gpu_bytes();
        let part = math::partition_gpu_light_bytes(bytes, active_count, split);
        let entry = CachedAliasTables {
            global,
            unbounded: part.unbounded_alias.gpu_bytes(),
            cell_size: part.cell_size,
            has_unbounded: part.has_unbounded,
        };
        *cache = Some((key, entry.clone()));
        entry
    }

    pub(crate) fn next_clock(&self, view: crate::rdg::ViewId) -> u32 {
        let mut map = self.frame_clock.lock().unwrap();
        let entry = map.entry(view).or_insert(0);
        *entry = entry.wrapping_add(1).max(1);
        *entry
    }

    pub(crate) fn region_rebase_shift(
        &self,
        view: crate::rdg::ViewId,
        origin: [i64; 2],
    ) -> [f32; 4] {
        let mut map = self.last_region_origin.lock().unwrap();
        let shift = match map.insert(view, origin) {
            Some(prev) if prev != origin => crate::scene::regions::cell_offset(prev, origin),
            _ => glam::Vec3::ZERO,
        };
        [shift.x, shift.y, shift.z, 0.0]
    }

    /// Construct a ReSTIR producer with an explicit history generation (used in tests).
    #[cfg(test)]
    pub(crate) fn with_generation(lights: LightTable, generation: u64) -> Self {
        Self {
            lights,
            generation,
            shadow: Default::default(),
            frame_clock: Default::default(),
            last_region_origin: Default::default(),
            alias_cache: Default::default(),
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
        let rigid = if backend == Traversal::Software {
            if surfaces.is_empty() {
                let owned = crate::render::Forward::default().posed_surfaces(s, |_| true)?;
                self.shadow.get(&s.scene, &owned, indirect)?
            } else {
                self.shadow.get(&s.scene, surfaces, indirect)?
            }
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
            Shader::Compute(shader_bytes!("restir_light_grid_clear.comp")),
            Shader::Compute(shader_bytes!("restir_light_grid_build.comp")),
            Shader::Compute(shader_bytes!("restir_initial.comp")),
            Shader::Compute(shader_bytes!("restir_initial_vis.comp")),
            Shader::Compute(shader_bytes!("restir_temporal.comp")),
            Shader::Compute(shader_bytes!("restir_spatial.comp")),
            Shader::Compute(shader_bytes!("restir_light.comp")),
            Shader::Compute(shader_bytes!("inline_shadow.comp")),
            Shader::Compute(shader_bytes!("inline_initial_vis.comp")),
            Shader::RayTracing(
                shader_bytes!("proxy_shadow.rgen"),
                shader_bytes!("mega_shadow.rmiss"),
                shader_bytes!("opaque_shadow.rchit"),
            ),
            Shader::RayTracing(
                shader_bytes!("proxy_initial_vis.rgen"),
                shader_bytes!("mega_shadow.rmiss"),
                shader_bytes!("opaque_shadow.rchit"),
            ),
            Shader::ClusterRays(
                shader_bytes!("mega_shadow.rgen"),
                shader_bytes!("mega_shadow.rmiss"),
                shader_bytes!("mega_shadow.rahit"),
                shader_bytes!("opaque_shadow.rchit"),
            ),
            Shader::ClusterShadows(
                shader_bytes!("mega_initial_vis.rgen"),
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
/// Owns the software rigid-BVH cache and optional fallback synthetic light bank directly inside
/// `PipelineModules`, eliminating the legacy `LightStack` / `Producer` dual track.
/// Reads `engine.lighting.accel` independently and falls back to `lab.restir` when absent.
#[derive(Clone)]
pub struct SceneRayAccel {
    state: Arc<Restir>,
}

impl Default for SceneRayAccel {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneRayAccel {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Restir::new()),
        }
    }

    pub(crate) fn with_light_bank(lights: LightTable) -> Self {
        Self {
            state: Arc::new(Restir::with_light_bank(lights)),
        }
    }
}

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
        resolve_accel_traversal(s)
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

    fn surface_stage<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
        indirect: bool,
        uses_history: bool,
    ) -> Result<Option<AddLight<'a>>> {
        let cfg = resolve_surface_settings(s, indirect)?;
        let accel: Arc<dyn crate::render::accel::AccelAlgorithm> = Arc::new(self.clone());
        Ok(Some(self.state.surfaces_stage_with(
            s,
            surfaces,
            cfg,
            accel,
            indirect,
            uses_history,
        )?))
    }
}

fn legacy_restir_settings(s: &Snapshot) -> Result<Option<Settings>> {
    if !super::layer_enabled(s.scene.setting(super::COMPOSITION_SETTING), "restir") {
        return Ok(None);
    }
    s.scene.setting(SETTING).map(decode).transpose()
}

pub(in crate::render) fn resolve_gi_mode(s: &Snapshot) -> Result<Option<DiffuseGi>> {
    let comp = s.scene.setting(super::COMPOSITION_SETTING);
    if let Some(raw) = s.scene.setting(diffuse_gi::SETTING) {
        if !super::layer_enabled(comp, "gi") {
            return Ok(None);
        }
        return Ok(Some(diffuse_gi::decode_settings(raw)?.mode));
    }
    Ok(legacy_restir_settings(s)?.map(|cfg| cfg.gi))
}

pub(in crate::render) fn resolve_direct_settings(s: &Snapshot) -> Result<Option<Settings>> {
    let comp = s.scene.setting(super::COMPOSITION_SETTING);
    if let Some(raw) = s.scene.setting(super::direct::SETTING) {
        if !super::layer_enabled(comp, "direct") {
            return Ok(None);
        }
        let d = super::direct::decode_settings(raw)?;
        if !d.enabled {
            return Ok(None);
        }
        return Ok(Some(Settings {
            lights: d.lights,
            candidates: d.candidates,
            reference_samples: d.reference_samples,
            ev: d.ev,
            sampling: d.sampling,
            light_source: d.light_source,
            history_stats: d.history_stats,
            ..Default::default()
        }));
    }
    legacy_restir_settings(s)
}

pub(in crate::render) fn resolve_denoise_mode(s: &Snapshot) -> Result<Option<Denoise>> {
    let comp = s.scene.setting(super::COMPOSITION_SETTING);
    if let Some(raw) = s.scene.setting(denoise::SETTING) {
        if !super::layer_enabled(comp, "denoiser") {
            return Ok(None);
        }
        return Ok(Some(denoise::decode_settings(raw)?.mode));
    }
    Ok(legacy_restir_settings(s)?.map(|cfg| cfg.denoise))
}

pub(in crate::render) fn resolve_accel_traversal(s: &Snapshot) -> Result<Traversal> {
    let comp = s.scene.setting(super::COMPOSITION_SETTING);
    let gi_indirect = resolve_gi_mode(s)?.is_some_and(|m| m != DiffuseGi::Direct);
    if let Some(raw) = s.scene.setting(crate::render::accel::interface::SETTING)
        && super::layer_enabled(comp, "accel")
    {
        let accel_cfg = crate::render::accel::interface::decode_settings(raw)?;
        let cfg = Settings {
            rays: accel_cfg.rays,
            gi: if gi_indirect {
                DiffuseGi::Multi
            } else {
                DiffuseGi::Direct
            },
            ..Default::default()
        };
        let mega = accel_cfg.mega_shadows
            || (accel_cfg.prefer_mega_shadows
                && s.ray_caps.pipeline
                && s.ray_caps.clusters
                && matches!(accel_cfg.rays, RayBackend::Auto | RayBackend::Hardware));
        return cfg.resolve_rays(s.ray_caps, mega);
    }
    let mut cfg = s
        .scene
        .setting(SETTING)
        .map(decode)
        .transpose()?
        .unwrap_or_default();
    if s.scene.setting(diffuse_gi::SETTING).is_some() {
        cfg.gi = if gi_indirect {
            DiffuseGi::Multi
        } else {
            DiffuseGi::Direct
        };
    }
    cfg.selected_rays(s.ray_caps, s.scene.setting(VEGETATION_SETTING))
}

/// Resolve combined surface/control settings from independent `engine.lighting.*` components
/// with seamless fallback to legacy `lab.restir`.
pub(in crate::render) fn resolve_surface_settings(
    s: &Snapshot,
    indirect: bool,
) -> Result<Settings> {
    let mut cfg = s
        .scene
        .setting(SETTING)
        .map(decode)
        .transpose()?
        .unwrap_or_default();
    if let Some(direct) = resolve_direct_settings(s)? {
        cfg.sampling = direct.sampling;
        cfg.lights = direct.lights;
        cfg.candidates = direct.candidates;
        cfg.reference_samples = direct.reference_samples;
        cfg.ev = direct.ev;
        cfg.light_source = direct.light_source;
        cfg.history_stats = direct.history_stats;
    }
    if let Some(denoise) = resolve_denoise_mode(s)? {
        cfg.denoise = denoise;
    }
    if let Some(gi) = resolve_gi_mode(s)? {
        cfg.gi = gi;
    } else if indirect && cfg.gi == DiffuseGi::Direct {
        cfg.gi = DiffuseGi::Uncached;
    }
    if let Some(raw) = s.scene.setting(diffuse_gi::SETTING) {
        cfg.gi_revision = diffuse_gi::decode_settings(raw)?.gi_revision;
    }
    if let Some(raw) = s.scene.setting(crate::render::accel::interface::SETTING) {
        cfg.rays = crate::render::accel::interface::decode_settings(raw)?.rays;
    }
    Ok(cfg)
}

/// Scene-configured [`DirectLightAlgorithm`] installed in [`PipelineModules::direct_lighting`].
/// Reads `engine.lighting.direct` independently and falls back to `lab.restir` when absent.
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
        resolve_direct_settings(s).ok().flatten().is_some()
    }

    fn needs_motion(&self, s: &Snapshot) -> bool {
        resolve_direct_settings(s)
            .ok()
            .flatten()
            .is_some_and(|cfg| cfg.sampling == Sampling::Restir)
    }

    fn stage<'a>(&'a self, _s: &'a Snapshot) -> AddLight<'a> {
        RestirDirectAlgorithm::new(Settings::default()).stage_owned()
    }

    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        Ok(resolve_direct_settings(s)?.map(|cfg| RestirDirectAlgorithm::new(cfg).stage_owned()))
    }
}

/// Scene-configured [`DenoiserAlgorithm`] installed in [`PipelineModules::denoiser`].
/// Reads `engine.lighting.denoiser` independently and falls back to `lab.restir` when absent.
#[derive(Default)]
pub struct SceneDenoiser;

impl RenderAlgorithm for SceneDenoiser {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "denoise.scene_restir",
            label: "Scene Lighting Denoiser",
            module: RenderModuleKind::Denoiser,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        denoise::RelaxDenoiser.prewarm_shaders(shaders);
        denoise::SvgfDenoiser.prewarm_shaders(shaders);
    }
}

impl denoise::DenoiserAlgorithm for SceneDenoiser {
    fn mode(&self) -> Denoise {
        Denoise::Relax
    }

    fn needs_motion(&self, s: &Snapshot) -> bool {
        resolve_denoise_mode(s)
            .ok()
            .flatten()
            .is_some_and(Denoise::uses_temporal_history)
    }

    fn filters_indirect(&self, s: &Snapshot) -> bool {
        resolve_denoise_mode(s)
            .ok()
            .flatten()
            .is_some_and(Denoise::filters_indirect)
    }

    fn mode_for(&self, s: &Snapshot) -> Result<Option<Denoise>> {
        resolve_denoise_mode(s)
    }

    fn denoise_direct(
        &self,
        g: &mut crate::render::FrameGraph,
        surface: &denoise::DenoiseSurface,
        input: denoise::DirectDenoiseInput,
    ) -> crate::rdg::Resource {
        denoise::RelaxDenoiser.denoise_direct(g, surface, input)
    }

    fn denoise_direct_for(
        &self,
        s: &Snapshot,
        g: &mut crate::render::FrameGraph,
        surface: &denoise::DenoiseSurface,
        input: denoise::DirectDenoiseInput,
    ) -> Result<crate::rdg::Resource> {
        let mode = resolve_denoise_mode(s)?.unwrap_or(Denoise::Off);
        Ok(denoise::algorithm(mode).denoise_direct(g, surface, input))
    }

    fn denoise_indirect(
        &self,
        g: &mut crate::render::FrameGraph,
        surface: &denoise::DenoiseSurface,
        raw_indirect: crate::rdg::Resource,
    ) -> crate::rdg::Resource {
        denoise::RelaxDenoiser.denoise_indirect(g, surface, raw_indirect)
    }

    fn denoise_indirect_for(
        &self,
        s: &Snapshot,
        g: &mut crate::render::FrameGraph,
        surface: &denoise::DenoiseSurface,
        raw_indirect: crate::rdg::Resource,
    ) -> Result<crate::rdg::Resource> {
        let mode = resolve_denoise_mode(s)?.unwrap_or(Denoise::Off);
        Ok(denoise::algorithm(mode).denoise_indirect(g, surface, raw_indirect))
    }
}

/// Scene-configured [`GlobalIlluminationAlgorithm`] installed in [`PipelineModules::global_illumination`].
/// Reads `engine.lighting.gi` independently and falls back to `lab.restir` when absent.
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
        resolve_gi_mode(s)
            .ok()
            .flatten()
            .is_some_and(|mode| mode != DiffuseGi::Direct)
    }

    fn needs_motion(&self, s: &Snapshot) -> bool {
        resolve_gi_mode(s)
            .ok()
            .flatten()
            .is_some_and(|mode| matches!(mode, DiffuseGi::Single | DiffuseGi::Multi))
    }

    fn stage<'a>(&'a self, s: &'a Snapshot) -> AddLight<'a> {
        diffuse_gi::stage(s, DiffuseGi::Multi)
    }

    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        Ok(resolve_gi_mode(s)?.map(|mode| diffuse_gi::stage(s, mode)))
    }
}

/// Auto-provisioned `Signal::Surfaces` + ray acceleration stage when a lighting module in
/// [`PipelineModules`] (e.g. standalone [`Gi12ScreenProbeGi`] or [`RestirDirectAlgorithm`])
/// requires reconstructed receiver surfaces with a custom [`AccelAlgorithm`] that does not
/// implement [`AccelAlgorithm::surface_stage`].
pub(in crate::render) fn standalone_surfaces_stage<'a>(
    s: &'a Snapshot,
    accel: Arc<dyn crate::render::accel::AccelAlgorithm>,
    surfaces: &[PosedSurface<'_>],
    indirect: bool,
    uses_history: bool,
) -> Result<AddLight<'a>> {
    let cfg = resolve_surface_settings(s, indirect)?;
    let backend = accel.resolve_traversal(s)?;
    static STANDALONE_STATE: std::sync::OnceLock<Arc<Restir>> = std::sync::OnceLock::new();
    let technique = STANDALONE_STATE
        .get_or_init(|| Arc::new(Restir::new()))
        .clone();
    let rigid = if backend == Traversal::Software {
        if surfaces.is_empty() {
            let owned = crate::render::Forward::default().posed_surfaces(s, |_| true)?;
            technique.shadow.get(&s.scene, &owned, indirect)?
        } else {
            technique.shadow.get(&s.scene, surfaces, indirect)?
        }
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
