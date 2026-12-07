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
        geometry::interface::GeometryAlgorithm,
        lighting::{
            denoise::DenoiserAlgorithm, diffuse_gi::GlobalIlluminationAlgorithm,
            direct::DirectLightAlgorithm, ibl::EnvironmentAlgorithm, shadows::ShadowAlgorithm,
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
    pub geometry: Option<Arc<dyn GeometryAlgorithm>>,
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
            geometry: None,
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
    pub fn with_geometry(mut self, geometry: Arc<dyn GeometryAlgorithm>) -> Self {
        self.geometry = Some(geometry);
        self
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

    pub fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        if let Some(geometry) = &self.geometry {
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
        if let Some(geometry) = &self.geometry {
            items.push(geometry.meta());
        }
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
        geometry::interface::{GeometryAlgorithm, OrdinaryMeshGeometry},
        lighting::{
            denoise::{self, Denoise},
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
}
