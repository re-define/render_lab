//! Composition of geometry providers, lighting, effects and display contributions.
use crate::render::{
    DrawContext, Forward, FrameGraph, PosedSurface, RenderInstance, SceneLayers, Snapshot,
    Technique, clusters,
    lighting::{self as light_stack, LightStack, shadows::ShadowAlgorithm},
    pipeline::modules::{
        AlgorithmMeta, EffectAlgorithm, EffectStage, PipelineModules, RenderAlgorithm,
        RenderModuleKind,
    },
};
use crate::scene::World;
use anyhow::{Result, bail, ensure};
use std::sync::Arc;

/// Built-in aerial perspective effect for clustered / landscape scenes.
#[derive(Default)]
pub struct AerialPerspectiveEffect;

impl RenderAlgorithm for AerialPerspectiveEffect {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "effect.aerial_perspective",
            label: "Cluster Aerial Perspective",
            module: RenderModuleKind::Effect,
        }
    }
}

impl EffectAlgorithm for AerialPerspectiveEffect {
    fn stage(&self) -> EffectStage {
        EffectStage::Atmosphere
    }

    fn execute(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()> {
        clusters::ClusterLod::atmosphere(g, s, layers)
    }
}

/// Custom geometry route claiming a subset of instances during visibility rendering.
/// Routes exchange per-frame auxiliary outputs with downstream effects via [`FrameBlackboard`](crate::render::pipeline::FrameBlackboard).
pub(crate) struct SurfaceRoute {
    pub name: &'static str,
    pub owns: fn(&Snapshot, &RenderInstance) -> bool,
    pub draw: fn(&mut FrameGraph, &mut DrawContext, &Snapshot, &RenderInstance) -> Result<()>,
}
type OrdinaryDraw = dyn Fn(&mut FrameGraph, &mut DrawContext, &Snapshot, Vec<PosedSurface<'_>>) -> Result<()>
    + Send
    + Sync;

#[derive(Default)]
pub(crate) struct GeometryModules {
    shared_pager: Option<clusters::SharedPagePool>,
    cluster: Option<Arc<clusters::ClusterLod>>,
    routes: Vec<SurfaceRoute>,
    ordinary: Option<Box<OrdinaryDraw>>,
    providers: Vec<Arc<dyn Technique>>,
    pub modules: PipelineModules,
    modules_customized: bool,
    pub layers: Contributors,
    pub scene_shaders: Vec<crate::rdg::Shader>,
}

impl GeometryModules {
    pub(crate) fn with_pager(shared_pager: Option<clusters::SharedPagePool>) -> Self {
        Self {
            shared_pager,
            ..Default::default()
        }
    }

    /// Assemble core engine geometry & shadow modules (Cluster LOD + Regional VSM + aerial perspective)
    /// directly from authored world components without any experiment host.
    pub(crate) fn from_world_core(
        world: &World,
        pager: Option<clusters::SharedPagePool>,
    ) -> Result<Self> {
        let mut modules = Self::with_pager(pager);
        let has_clusters = world.first_raw_component(clusters::SETTING).is_some()
            || world.entities.values().any(|e| e.hierarchy.is_some());
        if has_clusters && light_stack::enabled_in_world(world, "forest") {
            modules.clustered()?;
            if world
                .first_raw_component(clusters::plant::PLANT_SETTING)
                .is_some()
            {
                modules.install_effect(Arc::new(AerialPerspectiveEffect));
            }
        }
        if let Some((_, raw)) =
            world.first_raw_component(crate::render::lighting::shadows::REGIONAL_VSM)
        {
            let settings: crate::render::lighting::shadows::RegionalVsmSettings =
                serde_json::from_value(raw.clone())?;
            let casters =
                crate::render::lighting::shadows::ShadowCasters::from_world(world, settings)?;
            let shadow = crate::render::lighting::shadows::RegionalVsmShadowAlgorithm::new(casters);
            modules.install_shadow(Arc::new(shadow));
        }
        Ok(modules)
    }

    pub fn clustered(&mut self) -> Result<()> {
        if self.cluster.is_none() {
            let clusters = Arc::new(match &self.shared_pager {
                Some(pager) => clusters::ClusterLod::configured_with_pager(pager.clone())?,
                None => clusters::ClusterLod::configured()?,
            });
            self.providers.push(clusters.clone());
            self.cluster = Some(clusters);
        }
        Ok(())
    }

    pub fn route(&mut self, technique: Arc<dyn Technique>, route: SurfaceRoute) {
        self.providers.push(technique);
        self.routes.push(route);
    }

    pub fn ordinary(
        &mut self,
        technique: Arc<dyn Technique>,
        draw: Box<OrdinaryDraw>,
    ) -> Result<()> {
        ensure!(
            self.ordinary.is_none(),
            "multiple renderers for ordinary surfaces"
        );
        self.providers.push(technique);
        self.ordinary = Some(draw);
        Ok(())
    }

    /// Register any pluggable [`ShadowAlgorithm`] (VSM, ray-traced, etc.) into this pipeline.
    pub(crate) fn install_shadow(&mut self, shadow: Arc<dyn ShadowAlgorithm>) {
        if let Some(coverage) = shadow.caster_coverage() {
            self.layers.skinned_shadow_views.push(coverage);
        }
        self.modules.add_shadow(shadow);
        self.modules_customized = true;
    }

    /// Register a staged [`EffectAlgorithm`] executed in deterministic [`EffectStage`] order.
    pub(crate) fn install_effect(&mut self, effect: Arc<dyn EffectAlgorithm>) {
        self.modules.add_effect(effect);
        self.modules_customized = true;
    }

    pub(crate) fn install_skinned_vsm(
        &mut self,
        cfg: crate::render::lighting::shadows::VsmConfig,
        height_range: Option<[f32; 2]>,
    ) -> Result<()> {
        let algo =
            crate::render::lighting::shadows::SkinnedVsmShadowAlgorithm::new(cfg, height_range)?;
        self.install_shadow(Arc::new(algo));
        Ok(())
    }

    pub(crate) fn finish(
        self,
        lights: Option<LightStack>,
        hooks: RenderHooks,
    ) -> Arc<dyn Technique> {
        let GeometryModules {
            cluster,
            routes,
            ordinary,
            modules,
            modules_customized,
            layers,
            mut providers,
            scene_shaders,
            shared_pager: _,
        } = self;
        let has_contributors = modules_customized
            || !layers.geometry.is_empty()
            || !layers.display.is_empty()
            || !modules.shadows.is_empty()
            || !modules.effects.is_empty()
            || modules.post_override.is_some();
        match (providers.len(), lights) {
            (0, Some(lights)) if !has_contributors => Arc::new(lights),
            (0, None) if !has_contributors => Arc::new(Forward::default().with_modules(modules)),
            (1, None) if !has_contributors => providers.pop().unwrap(),
            (_, lights) => {
                let mut shaders = scene_shaders;
                Forward::prewarm_base_shaders(&mut shaders);
                modules.prewarm_shaders(&mut shaders);
                for provider in &providers {
                    provider.prewarm_shaders(&mut shaders);
                }
                if let Some(stack) = &lights {
                    stack.prewarm_shaders(&mut shaders);
                }
                Arc::new(SceneRenderer {
                    hooks,
                    cluster,
                    routes,
                    ordinary,
                    modules,
                    lights,
                    layers,
                    shaders,
                })
            }
        }
    }
}

/// Populate ray-shadow hints for core ReSTIR lighting from snapshot settings.
pub(crate) fn prepare_core_ray_hints(g: &mut FrameGraph, s: &Snapshot) -> Result<()> {
    if let Some(cfg) = s
        .scene
        .setting(light_stack::restir::SETTING)
        .map(light_stack::restir::decode)
        .transpose()?
    {
        let traversal =
            cfg.selected_rays(s.ray_caps, s.scene.setting(clusters::plant::PLANT_SETTING))?;
        g.accel.ray_shadow_hints = Some(crate::render::RayShadowHints {
            indirect: cfg.indirect(),
            scene_lights: cfg.scene_lights(s),
            pipeline_rays: traversal == crate::render::accel::Traversal::Pipeline,
        });
    }
    Ok(())
}

type DisplayPass = fn(&mut FrameGraph, &Snapshot, crate::render::DisplayLayers) -> Result<()>;
type SupplementalGeometry =
    dyn Fn(&mut FrameGraph, &mut DrawContext, &Snapshot) -> Result<()> + Send + Sync;

#[derive(Default)]
pub(crate) struct Contributors {
    pub(crate) skinned_shadow_views: Vec<crate::render::geometry::CasterCoverage>,
    pub geometry: Vec<Box<SupplementalGeometry>>,
    pub display: Vec<DisplayPass>,
}

pub(crate) struct RenderHooks {
    pub color_revision: light_stack::ColorRevisionFn,
    pub prepare_rays: fn(&mut FrameGraph, &Snapshot) -> Result<()>,
    pub overlays: light_stack::OverlayFn,
}

struct SceneRenderer {
    hooks: RenderHooks,
    shaders: Vec<crate::rdg::Shader>,
    cluster: Option<Arc<clusters::ClusterLod>>,
    routes: Vec<SurfaceRoute>,
    ordinary: Option<Box<OrdinaryDraw>>,
    modules: PipelineModules,
    lights: Option<LightStack>,
    layers: Contributors,
}

impl Technique for SceneRenderer {
    fn convergence_counters(&self) -> &'static [&'static str] {
        const CLUSTER_AND_SHADOW: &[&str] = &[
            "Virtual cluster deferred units",
            "Virtual cluster page uploads",
            "Sun shadow uncovered interior pixels",
            "Sun shadow deferred pages",
        ];
        const SHADOW_ONLY: &[&str] = &[
            "Sun shadow uncovered interior pixels",
            "Sun shadow deferred pages",
        ];
        let has_vsm_shadow = self
            .modules
            .shadows
            .iter()
            .any(|s| s.meta().id.starts_with("shadow.vsm"));
        match (self.cluster.is_some(), has_vsm_shadow) {
            (true, true) => CLUSTER_AND_SHADOW,
            (true, false) => &[
                "Virtual cluster deferred units",
                "Virtual cluster page uploads",
            ],
            (false, true) => SHADOW_ONLY,
            (false, false) => &[],
        }
    }
    fn residency_views(&self, camera: crate::render::Camera, sources: &mut Vec<glam::Vec3>) {
        sources.push(camera.eye());
        if self.cluster.is_some()
            || self
                .modules
                .shadows
                .iter()
                .any(|s| s.caster_coverage().is_some())
        {
            let target = camera.target;
            if target.distance_squared(camera.eye()) > 1.0 {
                sources.push(target);
            }
        }
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        shaders.extend_from_slice(&self.shaders);
        self.modules.prewarm_shaders(shaders);
    }
    fn color_revision(&self, scene: &crate::render::RenderScene) -> u64 {
        (self.hooks.color_revision)(scene)
    }
    fn prepare_feature(
        &self,
        feature: &str,
        world: &World,
        tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        if let Some(stack) = &self.lights {
            stack.prepare_feature(feature, world, tasks)?;
        }
        Ok(())
    }
    fn accepts_temporal_inputs(&self, _: &Snapshot) -> bool {
        true
    }
    fn needs_surface_motion(&self, s: &Snapshot) -> bool {
        self.lights
            .as_ref()
            .is_some_and(|l| l.needs_surface_motion(s))
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        use rayon::iter::Either;
        let candidates = if self.cluster.is_some() {
            Either::Left(
                s.scene
                    .routes
                    .ordinary
                    .iter()
                    .map(|&slot| &s.scene.instances[slot]),
            )
        } else {
            Either::Right(s.scene.instances.iter())
        };
        let mut custom = Vec::new();
        let mut ordinary = Vec::new();
        for instance in candidates {
            let mut routes = self.routes.iter().filter(|route| (route.owns)(s, instance));
            if let Some(route) = routes.next() {
                if let Some(other) = routes.next() {
                    bail!(
                        "both {} and {} claim instance {:?}",
                        route.name,
                        other.name,
                        instance.id
                    );
                }
                custom.push((route, instance));
            } else {
                ordinary.push(instance);
            }
        }
        let visits = custom.len() + ordinary.len();
        let ordinary = Forward::default().prepare_surfaces(s, ordinary)?;
        let layers = self
            .lights
            .as_ref()
            .map(|l| l.layers(s, &ordinary))
            .transpose()?
            .unwrap_or_default();
        super::build_modules_with_pipeline(
            s,
            &self.modules,
            |g, t| {
                g.geometry.skinned_shadow_views = Some(self.layers.skinned_shadow_views.clone());
                g.accel.request_ray_proxies |=
                    self.lights.as_ref().is_some_and(|l| l.uses_shadow_rays(s));
                (self.hooks.prepare_rays)(g, s)?;
                g.geometry.instance_visits += visits;
                let draw = |g: &mut FrameGraph, t: &mut crate::render::DrawContext| {
                    if let Some(draw) = &self.ordinary {
                        draw(g, t, s, ordinary)?;
                    } else {
                        crate::render::geometry::draw_surfaces(g, t, s, ordinary)?;
                    }
                    for draw in &self.layers.geometry {
                        draw(g, t, s)?;
                    }
                    for (route, instance) in custom {
                        (route.draw)(g, t, s, instance)?;
                    }
                    Ok(())
                };
                if let Some(clusters) = &self.cluster {
                    clusters.draw_with(g, t, s, draw)
                } else {
                    draw(g, t)
                }
            },
            layers,
            |_, _| Ok(()),
            |g, inputs| {
                for draw in &self.layers.display {
                    draw(g, s, inputs)?;
                }
                (self.hooks.overlays)(g, s, inputs.ids, inputs.color)
            },
        )
    }
}
