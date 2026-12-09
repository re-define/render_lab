//! RDG-native modular algorithm interfaces and typed frame resource blackboard.
//!
//! Every rendering subsystem encapsulates its concrete GPU passes, histories, and
//! shaders behind a trait implementing [`RenderAlgorithm`]. Algorithms exchange
//! RDG [`Resource`] handles through [`FrameBlackboard`] (attached to [`FrameGraph`])
//! or typed stage inputs so barriers, lifetime aliasing, and dead-pass culling
//! remain 100% RDG-managed while allowing algorithms (GI, shadows, direct lighting,
//! denoisers, environment, geometry, acceleration, material, post, tone map,
//! particles, and scene effects) to be swapped cleanly.

use crate::{
    rdg::{Resource, Shader},
    render::{
        FrameGraph, SceneLayers, Snapshot,
        accel::interface::AccelAlgorithm,
        denoise::DenoiserAlgorithm,
        geometry::interface::{GeometryAlgorithm, GeometryAlgorithmAdapter, GeometryContributor},
        lighting::{
            diffuse_gi::GlobalIlluminationAlgorithm, direct::DirectLightAlgorithm,
            ibl::EnvironmentAlgorithm, shadows::ShadowAlgorithm,
        },
        material::interface::{MaterialAlgorithm, VisibilityBinMaterialShading},
        post::{AcesToneMapAlgorithm, PostProcessAlgorithm, ToneMapAlgorithm},
        visibility::ResolveInputs,
    },
};
use anyhow::{Context, Result};
use std::{
    any::{Any, TypeId},
    collections::HashMap,
    sync::Arc,
};

/// Subsystem category for a pluggable rendering algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderModuleKind {
    Geometry,
    Acceleration,
    Material,
    Shadow,
    DirectLighting,
    GlobalIllumination,
    Denoiser,
    Environment,
    PostProcess,
    ToneMap,
    Particles,
    Effect,
}

/// Descriptive metadata exposed by every rendering algorithm for diagnostics,
/// RDG inspection, and runtime registry selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlgorithmMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub module: RenderModuleKind,
}

/// Base contract shared by all pluggable rendering algorithms across modules.
pub trait RenderAlgorithm: Send + Sync {
    fn meta(&self) -> AlgorithmMeta;

    /// Register all SPIR-V shader variants that may be dispatched by this algorithm
    /// so the pipeline library can pre-warm them before frame submission.
    fn prewarm_shaders(&self, _shaders: &mut Vec<Shader>) {}

    /// Lazily prepare an optional runtime feature before toggling it visible (e.g. baking IBL tables).
    fn prepare_feature(
        &self,
        _feature: &str,
        _world: &crate::scene::World,
        _tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        Ok(())
    }
}

/// Typed key for publishing and retrieving RDG resources on [`FrameBlackboard`].
pub trait BlackboardSlot: 'static {
    type Value: Send + Sync + 'static;
    const NAME: &'static str;
}

/// Type-indexed RDG resource bus carried inside [`FrameGraph`].
///
/// Storing RDG [`Resource`] handles (and lightweight descriptors of them) lets
/// independently developed algorithm modules share intermediate frame products
/// without hardcoding concrete pass structs into the frame builder.
#[derive(Default)]
pub struct FrameBlackboard {
    slots: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
}

impl FrameBlackboard {
    pub fn publish<S: BlackboardSlot>(&mut self, value: S::Value) {
        self.slots.insert(TypeId::of::<S>(), Box::new(value));
    }

    pub fn get_mut_or_default<S: BlackboardSlot>(&mut self) -> &mut S::Value
    where
        S::Value: Default,
    {
        self.slots
            .entry(TypeId::of::<S>())
            .or_insert_with(|| Box::new(S::Value::default()))
            .downcast_mut::<S::Value>()
            .expect("blackboard slot type mismatch")
    }

    pub fn get<S: BlackboardSlot>(&self) -> Option<&S::Value> {
        self.slots
            .get(&TypeId::of::<S>())
            .and_then(|v| v.downcast_ref::<S::Value>())
    }

    pub fn require<S: BlackboardSlot>(&self) -> Result<&S::Value> {
        self.get::<S>()
            .with_context(|| format!("FrameBlackboard missing required slot '{}'", S::NAME))
    }

    pub fn contains<S: BlackboardSlot>(&self) -> bool {
        self.slots.contains_key(&TypeId::of::<S>())
    }
}

/// Standard RDG blackboard slots published during frame construction.
pub struct VisibilitySlot;
impl BlackboardSlot for VisibilitySlot {
    type Value = ResolveInputs;
    const NAME: &'static str = "visibility";
}

pub struct DepthSlot;
impl BlackboardSlot for DepthSlot {
    type Value = Resource;
    const NAME: &'static str = "depth";
}

pub struct MotionSlot;
impl BlackboardSlot for MotionSlot {
    type Value = Resource;
    const NAME: &'static str = "motion";
}

pub struct HdrColorSlot;
impl BlackboardSlot for HdrColorSlot {
    type Value = Resource;
    const NAME: &'static str = "hdr_color";
}

pub struct DisplayColorSlot;
impl BlackboardSlot for DisplayColorSlot {
    type Value = Resource;
    const NAME: &'static str = "display_color";
}

pub struct ParticleStatsSlot;
impl BlackboardSlot for ParticleStatsSlot {
    type Value = Resource;
    const NAME: &'static str = "particle_stats";
}

pub struct BackdropSlot;
impl BlackboardSlot for BackdropSlot {
    type Value = bool;
    const NAME: &'static str = "has_backdrop";
}

pub struct ShadowMaskSlot;
impl BlackboardSlot for ShadowMaskSlot {
    type Value = Resource;
    const NAME: &'static str = "shadow_mask";
}

pub struct SurfaceViewSlot;
impl BlackboardSlot for SurfaceViewSlot {
    type Value = crate::render::lighting::SurfaceView;
    const NAME: &'static str = "surface_view";
}

/// Ordered execution stage for scene-space RDG effects.
/// Shadows and particles have dedicated first-class [`ShadowAlgorithm`] and [`ParticleAlgorithm`]
/// pipeline module slots and are no longer duplicated in `EffectStage`.
#[derive(Clone, Copy, Debug, PartialOrd, Ord, PartialEq, Eq, Hash)]
pub enum EffectStage {
    Reflections,
    Atmosphere,
}

/// Generic RDG scene-effect plugin interface (reflections, atmosphere, particles, etc.).
pub trait EffectAlgorithm: RenderAlgorithm {
    fn stage(&self) -> EffectStage;
    fn execute(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()>;
}

/// Pluggable GPU particle simulation & rendering algorithm interface.
pub trait ParticleAlgorithm: RenderAlgorithm {
    /// Emit, simulate, and composite particles into `layers.color` (linear HDR)
    /// using `layers.depth` for soft occlusion and optional depth collision.
    fn render_particles(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers)
    -> Result<()>;
}

/// No-op particle algorithm used when particles are disabled or swapped out in tests.
#[derive(Default)]
pub struct NullParticleAlgorithm;

impl RenderAlgorithm for NullParticleAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "particles.null",
            label: "Disabled Particles",
            module: RenderModuleKind::Particles,
        }
    }
}

impl ParticleAlgorithm for NullParticleAlgorithm {
    fn render_particles(
        &self,
        _g: &mut FrameGraph,
        _s: &Snapshot,
        _layers: SceneLayers,
    ) -> Result<()> {
        Ok(())
    }
}

/// Declarative bundle of pluggable per-module algorithms used by the frame builder.
///
/// Any subsystem algorithm can be replaced individually (e.g., swapping the tone
/// mapper, post-processing backend, shadow algorithm, material resolver, or GPU
/// particle algorithm) without modifying the frame orchestration logic.
#[derive(Clone)]
pub struct PipelineModules {
    pub geometry: Vec<Arc<dyn GeometryContributor>>,
    pub accel: Option<Arc<dyn AccelAlgorithm>>,
    pub material: Arc<dyn MaterialAlgorithm>,
    pub environment: Option<Arc<dyn EnvironmentAlgorithm>>,
    pub direct_lighting: Option<Arc<dyn DirectLightAlgorithm>>,
    pub global_illumination: Option<Arc<dyn GlobalIlluminationAlgorithm>>,
    pub denoiser: Option<Arc<dyn DenoiserAlgorithm>>,
    pub post_override: Option<Arc<dyn PostProcessAlgorithm>>,
    pub tone_map: Arc<dyn ToneMapAlgorithm>,
    pub particles: Arc<dyn ParticleAlgorithm>,
    pub shadows: Vec<Arc<dyn ShadowAlgorithm>>,
    pub effects: Vec<Arc<dyn EffectAlgorithm>>,
}

impl Default for PipelineModules {
    fn default() -> Self {
        Self {
            geometry: Vec::new(),
            accel: None,
            material: Arc::new(VisibilityBinMaterialShading),
            environment: None,
            direct_lighting: None,
            global_illumination: None,
            denoiser: None,
            post_override: None,
            tone_map: Arc::new(AcesToneMapAlgorithm),
            particles: crate::render::particles::default_algorithm(),
            shadows: Vec::new(),
            effects: Vec::new(),
        }
    }
}

impl PipelineModules {
    /// Install an exclusive single-pass [`GeometryAlgorithm`], replacing any prior geometry contributors.
    pub fn with_geometry(mut self, geometry: Arc<dyn GeometryAlgorithm>) -> Self {
        self.geometry = vec![Arc::new(GeometryAlgorithmAdapter(geometry))];
        self
    }

    /// Append a composable [`GeometryContributor`] in deterministic priority order.
    pub fn add_geometry(&mut self, contributor: Arc<dyn GeometryContributor>) {
        self.geometry.push(contributor);
        self.geometry.sort_by_key(|c| c.priority());
    }

    /// Builder variant of [`Self::add_geometry`].
    pub fn with_geometry_contributor(mut self, contributor: Arc<dyn GeometryContributor>) -> Self {
        self.add_geometry(contributor);
        self
    }

    /// True when any installed geometry contributor drives Cluster LOD / voxel bricks.
    pub fn has_cluster_geometry(&self) -> bool {
        self.geometry.iter().any(|c| c.handles_clusters())
    }

    pub fn with_accel(mut self, accel: Arc<dyn AccelAlgorithm>) -> Self {
        self.accel = Some(accel);
        self
    }

    pub fn with_material(mut self, material: Arc<dyn MaterialAlgorithm>) -> Self {
        self.material = material;
        self
    }

    pub fn with_environment(mut self, environment: Arc<dyn EnvironmentAlgorithm>) -> Self {
        self.environment = Some(environment);
        self
    }

    pub fn with_direct_lighting(mut self, direct: Arc<dyn DirectLightAlgorithm>) -> Self {
        self.direct_lighting = Some(direct);
        self
    }

    pub fn with_global_illumination(mut self, gi: Arc<dyn GlobalIlluminationAlgorithm>) -> Self {
        self.global_illumination = Some(gi);
        self
    }

    pub fn with_denoiser(mut self, denoiser: Arc<dyn DenoiserAlgorithm>) -> Self {
        self.denoiser = Some(denoiser);
        self
    }

    pub fn with_post(mut self, post: Arc<dyn PostProcessAlgorithm>) -> Self {
        self.post_override = Some(post);
        self
    }

    pub fn with_tone_map(mut self, tone_map: Arc<dyn ToneMapAlgorithm>) -> Self {
        self.tone_map = tone_map;
        self
    }

    pub fn with_particles(mut self, particles: Arc<dyn ParticleAlgorithm>) -> Self {
        self.particles = particles;
        self
    }

    pub fn add_shadow(&mut self, shadow: Arc<dyn ShadowAlgorithm>) {
        self.shadows.push(shadow);
    }

    pub fn add_effect(&mut self, effect: Arc<dyn EffectAlgorithm>) {
        let id = effect.meta().id;
        if !self.effects.iter().any(|e| e.meta().id == id) {
            self.effects.push(effect);
            self.effects.sort_by_key(|e| e.stage());
        }
    }

    /// True when any lighting stage slot is configured on this pipeline bundle.
    pub fn has_lighting(&self) -> bool {
        self.environment.is_some()
            || self.direct_lighting.is_some()
            || self.global_illumination.is_some()
            || self.denoiser.is_some()
    }

    /// True when any configured direct-lighting or GI algorithm requires ray tracing / proxies.
    pub fn uses_shadow_rays(&self, s: &Snapshot) -> bool {
        self.direct_lighting
            .as_ref()
            .is_some_and(|d| d.uses_shadow_rays_for(s))
            || self
                .global_illumination
                .as_ref()
                .is_some_and(|gi| gi.uses_shadow_rays_for(s))
    }

    /// True when any configured post-process, direct-light, denoiser, or GI module needs motion.
    pub fn needs_surface_motion(&self, s: &Snapshot) -> bool {
        self.post_override.is_some()
            || self
                .direct_lighting
                .as_ref()
                .is_some_and(|d| d.needs_motion(s))
            || self.denoiser.as_ref().is_some_and(|d| d.needs_motion(s))
            || self
                .global_illumination
                .as_ref()
                .is_some_and(|gi| gi.needs_motion(s))
    }

    /// Fill unset optional algorithm slots from `defaults` without overriding caller choices.
    pub(in crate::render) fn merge_defaults_from(&mut self, defaults: &Self) {
        if self.geometry.is_empty() && !defaults.geometry.is_empty() {
            self.geometry = defaults.geometry.clone();
        }
        if self.accel.is_none() {
            self.accel = defaults.accel.clone();
        }
        if self.environment.is_none() {
            self.environment = defaults.environment.clone();
        }
        if self.direct_lighting.is_none() {
            self.direct_lighting = defaults.direct_lighting.clone();
        }
        if self.global_illumination.is_none() {
            self.global_illumination = defaults.global_illumination.clone();
        }
        if self.denoiser.is_none() {
            self.denoiser = defaults.denoiser.clone();
        }
    }

    pub fn prepare_feature(
        &self,
        feature: &str,
        world: &crate::scene::World,
        tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        for geometry in &self.geometry {
            geometry.prepare_feature(feature, world, tasks)?;
        }
        if let Some(accel) = &self.accel {
            accel.prepare_feature(feature, world, tasks)?;
        }
        self.material.prepare_feature(feature, world, tasks)?;
        if let Some(env) = &self.environment {
            env.prepare_feature(feature, world, tasks)?;
        }
        if let Some(direct) = &self.direct_lighting {
            direct.prepare_feature(feature, world, tasks)?;
        }
        if let Some(gi) = &self.global_illumination {
            gi.prepare_feature(feature, world, tasks)?;
        }
        if let Some(denoiser) = &self.denoiser {
            denoiser.prepare_feature(feature, world, tasks)?;
        }
        if let Some(post) = &self.post_override {
            post.prepare_feature(feature, world, tasks)?;
        }
        self.tone_map.prepare_feature(feature, world, tasks)?;
        self.particles.prepare_feature(feature, world, tasks)?;
        for shadow in &self.shadows {
            shadow.prepare_feature(feature, world, tasks)?;
        }
        for effect in &self.effects {
            effect.prepare_feature(feature, world, tasks)?;
        }
        Ok(())
    }

    pub fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        for geometry in &self.geometry {
            geometry.prewarm_shaders(shaders);
        }
        if let Some(accel) = &self.accel {
            accel.prewarm_shaders(shaders);
        }
        self.material.prewarm_shaders(shaders);
        if let Some(env) = &self.environment {
            env.prewarm_shaders(shaders);
        }
        if let Some(direct) = &self.direct_lighting {
            direct.prewarm_shaders(shaders);
        }
        if let Some(gi) = &self.global_illumination {
            gi.prewarm_shaders(shaders);
        }
        if let Some(denoiser) = &self.denoiser {
            denoiser.prewarm_shaders(shaders);
        }
        if let Some(post) = &self.post_override {
            post.prewarm_shaders(shaders);
        }
        self.tone_map.prewarm_shaders(shaders);
        self.particles.prewarm_shaders(shaders);
        for shadow in &self.shadows {
            shadow.prewarm_shaders(shaders);
        }
        for effect in &self.effects {
            effect.prewarm_shaders(shaders);
        }
    }

    /// Return metadata for all configured algorithms in this pipeline bundle.
    pub fn catalog(&self) -> Vec<AlgorithmMeta> {
        let mut items = Vec::new();
        items.extend(self.geometry.iter().map(|g| g.meta()));
        if let Some(accel) = &self.accel {
            items.push(accel.meta());
        }
        items.push(self.material.meta());
        if let Some(env) = &self.environment {
            items.push(env.meta());
        }
        if let Some(direct) = &self.direct_lighting {
            items.push(direct.meta());
        }
        if let Some(gi) = &self.global_illumination {
            items.push(gi.meta());
        }
        if let Some(denoiser) = &self.denoiser {
            items.push(denoiser.meta());
        }
        items.push(self.tone_map.meta());
        items.push(self.particles.meta());
        if let Some(post) = &self.post_override {
            items.push(post.meta());
        }
        items.extend(self.shadows.iter().map(|s| s.meta()));
        items.extend(self.effects.iter().map(|e| e.meta()));
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{
        accel::{Traversal, interface::accel_algorithm},
        denoise::{self, Denoise},
        geometry::interface::{GeometryAlgorithm, OrdinaryMeshGeometry},
        lighting::{
            diffuse_gi::{self, DiffuseGi},
            direct::{DirectLightAlgorithm, DisabledDirectAlgorithm},
            ibl::{DisabledEnvironment, EnvironmentAlgorithm},
            shadows::NullShadowAlgorithm,
        },
        post::{self, Mode, PassthroughPostAlgorithm},
    };

    #[test]
    fn all_module_algorithms_expose_metadata_and_swap_cleanly() {
        let mut modules = PipelineModules::default()
            .with_post(Arc::new(PassthroughPostAlgorithm))
            .with_particles(Arc::new(NullParticleAlgorithm));
        modules.add_shadow(Arc::new(NullShadowAlgorithm));
        let catalog = modules.catalog();
        assert!(catalog.iter().any(|m| m.id == "material.visibility_bins"));
        assert!(catalog.iter().any(|m| m.id == "tonemap.aces"));
        assert!(catalog.iter().any(|m| m.id == "post.passthrough"));
        assert!(catalog.iter().any(|m| m.id == "particles.null"));
        assert!(catalog.iter().any(|m| m.id == "shadow.null"));

        assert_eq!(
            diffuse_gi::algorithm(DiffuseGi::Multi).meta().module,
            RenderModuleKind::GlobalIllumination
        );
        assert_eq!(
            diffuse_gi::algorithm(DiffuseGi::Direct).meta().id,
            "gi.disabled"
        );
        assert_eq!(
            denoise::algorithm(Denoise::Relax).meta().id,
            "denoise.nrd_relax"
        );
        assert_eq!(denoise::algorithm(Denoise::Svgf).meta().id, "denoise.svgf");
        assert_eq!(
            denoise::algorithm(Denoise::Spatial).meta().id,
            "denoise.spatial_atrous"
        );
        assert_eq!(
            denoise::algorithm(Denoise::Off).meta().id,
            "denoise.passthrough"
        );
        assert_eq!(
            accel_algorithm(Traversal::Pipeline).meta().module,
            RenderModuleKind::Acceleration
        );
        assert_eq!(
            accel_algorithm(Traversal::Inline).traversal(),
            Traversal::Inline
        );
        assert_eq!(
            accel_algorithm(Traversal::Software).traversal(),
            Traversal::Software
        );
        assert_eq!(post::algorithm(Mode::Taa).meta().id, "post.taa");
        assert_eq!(post::algorithm(Mode::Dlss).meta().id, "post.dlss");
        let geom: Box<dyn GeometryAlgorithm> = Box::new(OrdinaryMeshGeometry);
        assert_eq!(geom.meta().module, RenderModuleKind::Geometry);
        let direct: Box<dyn DirectLightAlgorithm> = Box::new(DisabledDirectAlgorithm);
        assert_eq!(direct.meta().module, RenderModuleKind::DirectLighting);
        let env: Box<dyn EnvironmentAlgorithm> = Box::new(DisabledEnvironment);
        assert_eq!(env.meta().module, RenderModuleKind::Environment);
    }

    #[test]
    fn frame_blackboard_publishes_and_retrieves_typed_rdg_slots() -> Result<()> {
        let mut bb = FrameBlackboard::default();
        assert!(!bb.contains::<DepthSlot>());
        assert!(bb.require::<DepthSlot>().is_err());
        bb.publish::<DepthSlot>(Resource(7));
        bb.publish::<HdrColorSlot>(Resource(11));
        assert_eq!(bb.require::<DepthSlot>()?, &Resource(7));
        assert_eq!(bb.get::<HdrColorSlot>(), Some(&Resource(11)));
        Ok(())
    }

    #[test]
    fn all_six_newly_wired_slots_execute_in_standalone_and_production_light_stack() -> Result<()> {
        use crate::render::{
            Camera, DrawContext, Forward, MaterialPrograms, SceneExtractor, Technique,
            accel::{RayScene, RaySceneRequest, SoftwareBvhAccel},
            denoise::{Denoise, DenoiseSurface, DenoiserAlgorithm, DirectDenoiseInput},
            lighting::{
                AddLight, Contribution, LightStack, Samples, Signal,
                diffuse_gi::{DiffuseGi, Gi12ScreenProbeGi, GlobalIlluminationAlgorithm},
                ibl, restir,
            },
        };
        use crate::scene::{Entity, World};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingGeometry(Arc<AtomicUsize>);
        impl RenderAlgorithm for CountingGeometry {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: "test.geometry",
                    label: "Test Geometry",
                    module: RenderModuleKind::Geometry,
                }
            }
        }
        impl GeometryAlgorithm for CountingGeometry {
            fn submit(
                &self,
                g: &mut FrameGraph,
                ctx: &mut DrawContext,
                s: &Snapshot,
            ) -> Result<()> {
                self.0.fetch_add(1, Ordering::Relaxed);
                OrdinaryMeshGeometry.submit(g, ctx, s)
            }
        }

        struct CountingAccel(Arc<AtomicUsize>);
        impl RenderAlgorithm for CountingAccel {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: "test.accel",
                    label: "Test Accel",
                    module: RenderModuleKind::Acceleration,
                }
            }
        }
        impl AccelAlgorithm for CountingAccel {
            fn traversal(&self) -> Traversal {
                Traversal::Software
            }
            fn build_ray_scene(
                &self,
                g: &mut FrameGraph,
                request: &RaySceneRequest,
            ) -> Result<RayScene> {
                self.0.fetch_add(1, Ordering::Relaxed);
                SoftwareBvhAccel.build_ray_scene(g, request)
            }
        }

        struct CountingEnvironment(Arc<AtomicUsize>);
        impl RenderAlgorithm for CountingEnvironment {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: "test.environment",
                    label: "Test Environment",
                    module: RenderModuleKind::Environment,
                }
            }
        }
        impl EnvironmentAlgorithm for CountingEnvironment {
            fn stage<'a>(&'a self, s: &'a Snapshot) -> Result<AddLight<'a>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                DisabledEnvironment.stage(s)
            }
        }

        struct CountingDirect(Arc<AtomicUsize>);
        impl RenderAlgorithm for CountingDirect {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: "test.direct",
                    label: "Test Direct",
                    module: RenderModuleKind::DirectLighting,
                }
            }
        }
        impl DirectLightAlgorithm for CountingDirect {
            fn uses_shadow_rays(&self) -> bool {
                true
            }
            fn stage<'a>(&'a self, _s: &'a Snapshot) -> AddLight<'a> {
                let hits = self.0.clone();
                AddLight::new(
                    "Test direct",
                    &[Signal::Surfaces],
                    Signal::RawDirect,
                    move |g, _, _| {
                        hits.fetch_add(1, Ordering::Relaxed);
                        Ok(Contribution::RawDirect(Samples {
                            raw: g.input("Test raw direct", vec![0; 32]),
                            initial: g.input("Test initial reservoirs", vec![0; 16]),
                            sun_shadow: None,
                        }))
                    },
                )
            }
        }

        struct CountingDenoiser(Arc<AtomicUsize>);
        impl RenderAlgorithm for CountingDenoiser {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: "test.denoiser",
                    label: "Test Denoiser",
                    module: RenderModuleKind::Denoiser,
                }
            }
        }
        impl DenoiserAlgorithm for CountingDenoiser {
            fn mode(&self) -> Denoise {
                Denoise::Off
            }
            fn denoise_direct(
                &self,
                g: &mut FrameGraph,
                _surface: &DenoiseSurface,
                _input: DirectDenoiseInput,
            ) -> Resource {
                self.0.fetch_add(1, Ordering::Relaxed);
                g.input("Test denoised direct", vec![0; 32])
            }
        }

        struct CountingGi(Arc<AtomicUsize>);
        impl RenderAlgorithm for CountingGi {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: "test.gi",
                    label: "Test GI",
                    module: RenderModuleKind::GlobalIllumination,
                }
            }
        }
        impl GlobalIlluminationAlgorithm for CountingGi {
            fn mode(&self) -> DiffuseGi {
                DiffuseGi::Uncached
            }
            fn stage<'a>(&'a self, _s: &'a Snapshot) -> AddLight<'a> {
                let hits = self.0.clone();
                AddLight::new(
                    "Test GI",
                    &[Signal::Surfaces],
                    Signal::IndirectDiffuse,
                    move |g, _, _| {
                        hits.fetch_add(1, Ordering::Relaxed);
                        Ok(Contribution::IndirectDiffuse(
                            g.input("Test GI output", vec![0; 16]),
                        ))
                    },
                )
            }
        }

        // 1. Standalone Forward + PipelineModules without any LightStack or lab.restir component:
        //    proves geometry, accel, environment, direct_lighting, denoiser, and GI all run live.
        let mut world = World::demo();
        let materials = MaterialPrograms::default();
        let snap = SceneExtractor::default().snapshot(
            &world,
            Camera::fit(&world)?,
            [64, 64],
            Arc::new(materials.clone()),
        )?;

        let geom_hits = Arc::new(AtomicUsize::new(0));
        let accel_hits = Arc::new(AtomicUsize::new(0));
        let env_hits = Arc::new(AtomicUsize::new(0));
        let direct_hits = Arc::new(AtomicUsize::new(0));
        let denoise_hits = Arc::new(AtomicUsize::new(0));
        let gi_hits = Arc::new(AtomicUsize::new(0));

        let custom_modules = PipelineModules::default()
            .with_geometry(Arc::new(CountingGeometry(geom_hits.clone())))
            .with_accel(Arc::new(CountingAccel(accel_hits.clone())))
            .with_environment(Arc::new(CountingEnvironment(env_hits.clone())))
            .with_direct_lighting(Arc::new(CountingDirect(direct_hits.clone())))
            .with_denoiser(Arc::new(CountingDenoiser(denoise_hits.clone())))
            .with_global_illumination(Arc::new(CountingGi(gi_hits.clone())));

        let _plan = Forward::default()
            .with_modules(custom_modules.clone())
            .build(&snap)?
            .compile()?;
        assert_eq!(geom_hits.load(Ordering::Relaxed), 1, "geometry slot");
        assert_eq!(accel_hits.load(Ordering::Relaxed), 1, "accel slot");
        assert_eq!(env_hits.load(Ordering::Relaxed), 1, "environment slot");
        assert_eq!(direct_hits.load(Ordering::Relaxed), 1, "direct slot");
        assert_eq!(denoise_hits.load(Ordering::Relaxed), 1, "denoiser slot");
        assert_eq!(gi_hits.load(Ordering::Relaxed), 1, "GI slot");

        // 2. Standalone GI-1.2 without ReSTIR DI (auto-provisions surfaces via modules.accel).
        let gi_only_accel = Arc::new(AtomicUsize::new(0));
        let gi_only = PipelineModules::default()
            .with_accel(Arc::new(CountingAccel(gi_only_accel.clone())))
            .with_global_illumination(Arc::new(Gi12ScreenProbeGi::new(DiffuseGi::Uncached)));
        let gi_plan = Forward::default()
            .with_modules(gi_only)
            .build(&snap)?
            .compile()?;
        assert_eq!(gi_only_accel.load(Ordering::Relaxed), 1);
        assert!(
            gi_plan
                .graph()
                .passes
                .iter()
                .any(|p| p.name.contains("Uncached GI")),
            "standalone GI-1.2 pass should compile without Restir"
        );

        // 3. Real production LightStack (lab.restir + lab.ibl) populates all 5 lighting/accel slots
        //    AND honors explicit overrides via with_modules(...).
        world.spawn(Entity {
            name: "Lighting settings".into(),
            components: [
                (
                    restir::SETTING.into(),
                    serde_json::to_value(restir::Settings::default())?,
                ),
                (
                    ibl::SETTING.into(),
                    serde_json::to_value(ibl::Settings::default())?,
                ),
            ]
            .into(),
            ..Default::default()
        });
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let stack_mats = MaterialPrograms::default();
        let (stack, _) = LightStack::open_modules(
            &world,
            &stack_mats,
            &pool,
            Default::default(),
            |_| 0,
            |_, _, _, _| Ok(()),
        )?
        .expect("light stack");
        let ids: Vec<_> = stack
            .modules()
            .catalog()
            .into_iter()
            .map(|m| m.id)
            .collect();
        for expected in [
            "accel.scene_auto",
            "environment.scene_ibl",
            "lighting.direct.scene_restir",
            "denoise.scene_restir",
            "gi.scene_gi12",
        ] {
            assert!(
                ids.contains(&expected),
                "LightStack should populate {expected} in PipelineModules, got {ids:?}"
            );
        }
        let stack_snap = SceneExtractor::default().snapshot(
            &world,
            Camera::fit(&world)?,
            [64, 64],
            Arc::new(stack_mats),
        )?;
        let _override_plan = stack
            .with_modules(custom_modules)
            .build(&stack_snap)?
            .compile()?;
        assert_eq!(geom_hits.load(Ordering::Relaxed), 2);
        assert_eq!(accel_hits.load(Ordering::Relaxed), 2);
        assert_eq!(env_hits.load(Ordering::Relaxed), 2);
        assert_eq!(direct_hits.load(Ordering::Relaxed), 2);
        assert_eq!(denoise_hits.load(Ordering::Relaxed), 2);
        assert_eq!(gi_hits.load(Ordering::Relaxed), 2);

        // 4. Independent `engine.lighting.gi` + `engine.lighting.accel` without `lab.restir`:
        let mut gi_world = World::demo();
        gi_world.spawn(Entity {
            name: "Independent GI".into(),
            components: [
                (
                    diffuse_gi::SETTING.into(),
                    serde_json::to_value(diffuse_gi::DiffuseGiSettings {
                        mode: DiffuseGi::Uncached,
                        gi_revision: 0,
                    })?,
                ),
                (
                    crate::render::accel::interface::SETTING.into(),
                    serde_json::to_value(crate::render::accel::interface::AccelSettings {
                        rays: restir::RayBackend::Software,
                        mega_shadows: false,
                        prefer_mega_shadows: false,
                    })?,
                ),
            ]
            .into(),
            ..Default::default()
        });
        let gi_mats = MaterialPrograms::default();
        let (indep_stack, _) = LightStack::open_modules(
            &gi_world,
            &gi_mats,
            &pool,
            Default::default(),
            |_| 0,
            |_, _, _, _| Ok(()),
        )?
        .expect("independent GI world opens without lab.restir");
        assert!(indep_stack.modules().accel.is_some());
        assert!(indep_stack.modules().global_illumination.is_some());
        assert!(indep_stack.modules().direct_lighting.is_none());
        assert!(indep_stack.modules().denoiser.is_none());
        let indep_snap = SceneExtractor::default().snapshot(
            &gi_world,
            Camera::fit(&gi_world)?,
            [32, 32],
            Arc::new(gi_mats),
        )?;
        let indep_plan = indep_stack.build(&indep_snap)?.compile()?;
        assert!(
            indep_plan
                .graph()
                .passes
                .iter()
                .any(|p| p.name.contains("Uncached GI")),
            "independent engine.lighting.gi must execute without lab.restir"
        );

        // 5. Multiple pre-shade ShadowAlgorithms compose into one ShadowMaskSlot via min-combine:
        struct StubMaskShadow(&'static str);
        impl RenderAlgorithm for StubMaskShadow {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: self.0,
                    label: self.0,
                    module: RenderModuleKind::Shadow,
                }
            }
        }
        impl crate::render::lighting::shadows::ShadowAlgorithm for StubMaskShadow {
            fn build_shadow_mask(
                &self,
                g: &mut FrameGraph,
                s: &Snapshot,
                _inputs: ResolveInputs,
                _depth: Resource,
            ) -> Result<Option<Resource>> {
                let count = (s.extent[0] * s.extent[1]) as usize;
                Ok(Some(g.input(self.0, vec![0u8; count * 4])))
            }
            fn apply(&self, _g: &mut FrameGraph, _s: &Snapshot, _l: SceneLayers) -> Result<()> {
                anyhow::bail!("pre-shade shadow mask must not fall back to post-shade apply")
            }
        }
        let mut multi_shadow = PipelineModules::default();
        multi_shadow.add_shadow(Arc::new(StubMaskShadow("shadow.stub_a")));
        multi_shadow.add_shadow(Arc::new(StubMaskShadow("shadow.stub_b")));
        let multi_plan = Forward::default()
            .with_modules(multi_shadow)
            .build(&snap)?
            .compile()?;
        assert!(
            multi_plan
                .graph()
                .passes
                .iter()
                .any(|p| p.name == "Combine directional shadow masks"),
            "multiple pre-shade shadow masks must be combined into ShadowMaskSlot"
        );

        // 6. Multiple GeometryContributors execute in deterministic priority order and reject conflicts:
        struct OrderedContributor {
            id: &'static str,
            priority: i32,
            claim_all: bool,
            log: Arc<std::sync::Mutex<Vec<&'static str>>>,
        }
        impl RenderAlgorithm for OrderedContributor {
            fn meta(&self) -> AlgorithmMeta {
                AlgorithmMeta {
                    id: self.id,
                    label: self.id,
                    module: RenderModuleKind::Geometry,
                }
            }
        }
        impl GeometryContributor for OrderedContributor {
            fn priority(&self) -> i32 {
                self.priority
            }
            fn claims_instance(
                &self,
                _s: &Snapshot,
                _inst: &crate::render::RenderInstance,
            ) -> bool {
                self.claim_all
            }
            fn submit_contributor(
                &self,
                _g: &mut FrameGraph,
                _ctx: &mut crate::render::DrawContext,
                _s: &Snapshot,
                _instances: &[&Arc<crate::render::RenderInstance>],
            ) -> Result<()> {
                self.log.lock().unwrap().push(self.id);
                Ok(())
            }
        }
        let order_log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let multi_geom = PipelineModules::default()
            .with_geometry_contributor(Arc::new(OrderedContributor {
                id: "geom.late",
                priority: 40,
                claim_all: false,
                log: order_log.clone(),
            }))
            .with_geometry_contributor(Arc::new(OrderedContributor {
                id: "geom.early",
                priority: 15,
                claim_all: false,
                log: order_log.clone(),
            }));
        Forward::default()
            .with_modules(multi_geom)
            .build(&snap)?
            .compile()?;
        assert_eq!(*order_log.lock().unwrap(), vec!["geom.early", "geom.late"]);

        let conflict_geom = PipelineModules::default()
            .with_geometry_contributor(Arc::new(OrderedContributor {
                id: "geom.claim_a",
                priority: 20,
                claim_all: true,
                log: order_log.clone(),
            }))
            .with_geometry_contributor(Arc::new(OrderedContributor {
                id: "geom.claim_b",
                priority: 25,
                claim_all: true,
                log: order_log,
            }));
        let conflict_err = Forward::default()
            .with_modules(conflict_geom)
            .build(&snap)
            .err()
            .expect("conflicting geometry claims must fail");
        assert!(conflict_err.to_string().contains("claim instance"));
        Ok(())
    }
}
