//! Composition of multi-contributor geometry, lighting, effects and display contributions.
use crate::render::{
    DrawContext, Forward, FrameGraph, PosedSurface, RenderInstance, SceneLayers, Snapshot,
    Technique, clusters,
    geometry::interface::{
        ClusterLodGeometry, GeometryContributor, prepare_software_surfaces, submit_contributors,
    },
    lighting::{self as light_stack, LightStack, shadows::ShadowAlgorithm},
    pipeline::modules::{
        AlgorithmMeta, EffectAlgorithm, EffectStage, PipelineModules, RenderAlgorithm,
        RenderModuleKind,
    },
};
use crate::scene::World;
use anyhow::{Result, ensure};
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
pub struct SurfaceRoute {
    pub name: &'static str,
    pub owns: fn(&Snapshot, &RenderInstance) -> bool,
    pub draw: fn(&mut FrameGraph, &mut DrawContext, &Snapshot, &RenderInstance) -> Result<()>,
}

pub(crate) type OrdinaryDraw = dyn Fn(&mut FrameGraph, &mut DrawContext, &Snapshot, Vec<PosedSurface<'_>>) -> Result<()>
    + Send
    + Sync;
pub type DisplayPass = fn(&mut FrameGraph, &Snapshot, crate::render::DisplayLayers) -> Result<()>;

struct SurfaceRouteContributor {
    technique: Arc<dyn Technique>,
    route: SurfaceRoute,
}

impl RenderAlgorithm for SurfaceRouteContributor {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "geometry.surface_route",
            label: self.route.name,
            module: RenderModuleKind::Geometry,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        self.technique.prewarm_shaders(shaders);
    }
}

impl GeometryContributor for SurfaceRouteContributor {
    fn priority(&self) -> i32 {
        20
    }

    fn claims_instance(&self, s: &Snapshot, instance: &RenderInstance) -> bool {
        (self.route.owns)(s, instance)
    }

    fn submit_contributor(
        &self,
        g: &mut FrameGraph,
        ctx: &mut DrawContext,
        s: &Snapshot,
        instances: &[&Arc<RenderInstance>],
    ) -> Result<()> {
        for instance in instances {
            (self.route.draw)(g, ctx, s, instance)?;
        }
        Ok(())
    }
}

struct OrdinaryOverrideContributor {
    technique: Arc<dyn Technique>,
    draw: Box<OrdinaryDraw>,
}

impl RenderAlgorithm for OrdinaryOverrideContributor {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "geometry.ordinary_override",
            label: "Custom Ordinary Geometry",
            module: RenderModuleKind::Geometry,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        self.technique.prewarm_shaders(shaders);
    }
}

impl GeometryContributor for OrdinaryOverrideContributor {
    fn priority(&self) -> i32 {
        30
    }

    fn handles_ordinary(&self) -> bool {
        true
    }

    fn submit_contributor(
        &self,
        g: &mut FrameGraph,
        ctx: &mut DrawContext,
        s: &Snapshot,
        instances: &[&Arc<RenderInstance>],
    ) -> Result<()> {
        let ordinary = Forward::default().prepare_surfaces(s, instances.to_vec())?;
        g.geometry.instance_visits += instances.len();
        (self.draw)(g, ctx, s, ordinary)
    }
}

#[derive(Default)]
pub struct Contributors {
    pub display: Vec<DisplayPass>,
}

#[derive(Default)]
pub struct GeometryModules {
    shared_pager: Option<clusters::SharedPagePool>,
    providers: Vec<Arc<dyn Technique>>,
    has_ordinary_override: bool,
    pub modules: PipelineModules,
    pub layers: Contributors,
}

impl GeometryModules {
    pub(crate) fn with_pager(shared_pager: Option<clusters::SharedPagePool>) -> Self {
        Self {
            shared_pager,
            ..Default::default()
        }
    }

    pub fn clustered(&mut self) -> Result<()> {
        if !self.modules.has_cluster_geometry() {
            let clusters = Arc::new(match &self.shared_pager {
                Some(pager) => clusters::ClusterLod::configured_with_pager(pager.clone())?,
                None => clusters::ClusterLod::configured()?,
            });
            self.providers.push(clusters.clone());
            self.modules
                .add_geometry(Arc::new(ClusterLodGeometry(clusters)));
        }
        Ok(())
    }

    pub fn route(&mut self, technique: Arc<dyn Technique>, route: SurfaceRoute) {
        self.providers.push(technique.clone());
        self.modules
            .add_geometry(Arc::new(SurfaceRouteContributor { technique, route }));
    }

    pub(crate) fn ordinary(
        &mut self,
        technique: Arc<dyn Technique>,
        draw: Box<OrdinaryDraw>,
    ) -> Result<()> {
        ensure!(
            !self.has_ordinary_override,
            "multiple renderers for ordinary surfaces"
        );
        self.has_ordinary_override = true;
        self.providers.push(technique.clone());
        self.modules
            .add_geometry(Arc::new(OrdinaryOverrideContributor { technique, draw }));
        Ok(())
    }

    pub fn add_display_overlay(&mut self, draw: DisplayPass) {
        if !self.layers.display.contains(&draw) {
            self.layers.display.push(draw);
        }
    }

    /// Register any pluggable [`ShadowAlgorithm`] (VSM, ray-traced, etc.) into this pipeline.
    pub fn install_shadow(&mut self, shadow: Arc<dyn ShadowAlgorithm>) {
        self.modules.add_shadow(shadow);
    }

    /// Register a staged [`EffectAlgorithm`] executed in deterministic [`EffectStage`] order.
    pub fn install_effect(&mut self, effect: Arc<dyn EffectAlgorithm>) {
        self.modules.add_effect(effect);
    }

    pub fn install_skinned_vsm(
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
            mut modules,
            layers,
            mut providers,
            shared_pager: _,
            has_ordinary_override: _,
        } = self;
        let has_extra_geometry = modules.geometry.len() > providers.len();
        let has_contributors = has_extra_geometry
            || !layers.display.is_empty()
            || !modules.shadows.is_empty()
            || !modules.effects.is_empty()
            || modules.accel.is_some()
            || modules.has_lighting()
            || modules.post_override.is_some();
        match (providers.len(), lights) {
            (0, Some(lights)) if !has_contributors => Arc::new(lights),
            (0, None) if !has_contributors => Arc::new(Forward::default().with_modules(modules)),
            (1, None) if !has_contributors => providers.pop().unwrap(),
            (_, lights) => {
                if let Some(stack) = lights {
                    modules.merge_defaults_from(stack.modules());
                }
                Arc::new(SceneRenderer {
                    hooks,
                    modules,
                    display: layers.display,
                })
            }
        }
    }
}

/// Populate ray-shadow hints while honoring independent `engine.lighting.*` settings,
/// legacy `lab.restir`, and any explicit [`AccelAlgorithm`] in [`PipelineModules::accel`].
pub(crate) fn prepare_core_ray_hints_with_accel(
    g: &mut FrameGraph,
    s: &Snapshot,
    accel: Option<&dyn crate::render::accel::AccelAlgorithm>,
) -> Result<()> {
    let has_lighting_cfg = s.scene.setting(light_stack::restir::SETTING).is_some()
        || s.scene.setting(light_stack::direct::SETTING).is_some()
        || s.scene.setting(light_stack::diffuse_gi::SETTING).is_some()
        || s.scene
            .setting(crate::render::accel::interface::SETTING)
            .is_some();
    if has_lighting_cfg {
        let indirect = light_stack::restir::resolve_gi_mode(s)?
            .is_some_and(|m| m != light_stack::diffuse_gi::DiffuseGi::Direct);
        let cfg = light_stack::restir::resolve_surface_settings(s, indirect)?;
        let traversal = match accel {
            Some(a) => a.resolve_traversal(s)?,
            None => light_stack::restir::resolve_accel_traversal(s)?,
        };
        g.accel.ray_shadow_hints = Some(crate::render::RayShadowHints {
            indirect: cfg.indirect(),
            scene_lights: cfg.scene_lights(s),
            pipeline_rays: traversal == crate::render::accel::Traversal::Pipeline,
        });
    } else if let Some(a) = accel
        && g.accel.request_ray_proxies
    {
        let traversal = a.resolve_traversal(s)?;
        g.accel.ray_shadow_hints = Some(crate::render::RayShadowHints {
            indirect: true,
            scene_lights: s.scene.lights.present,
            pipeline_rays: traversal == crate::render::accel::Traversal::Pipeline,
        });
    }
    Ok(())
}

pub(crate) struct RenderHooks {
    pub color_revision: light_stack::ColorRevisionFn,
    pub overlays: light_stack::OverlayFn,
}

struct SceneRenderer {
    hooks: RenderHooks,
    modules: PipelineModules,
    display: Vec<DisplayPass>,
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
        let has_cluster = self.modules.has_cluster_geometry();
        let has_vsm_shadow = self
            .modules
            .shadows
            .iter()
            .any(|s| s.meta().id.contains("vsm"));
        match (has_cluster, has_vsm_shadow) {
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
        if self.modules.has_cluster_geometry()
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
        Forward::prewarm_base_shaders(shaders);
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
        self.modules.prepare_feature(feature, world, tasks)
    }
    fn accepts_temporal_inputs(&self, _: &Snapshot) -> bool {
        true
    }
    fn needs_surface_motion(&self, s: &Snapshot) -> bool {
        self.modules.needs_surface_motion(s)
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        let need_software_rigid = self.modules.has_lighting()
            && self.modules.accel.as_ref().is_some_and(|a| {
                a.resolve_traversal(s).ok() == Some(crate::render::accel::Traversal::Software)
            });
        let software_surfaces = if need_software_rigid {
            prepare_software_surfaces(&self.modules.geometry, s)?
        } else {
            Vec::new()
        };
        super::build_modules_with_pipeline(
            s,
            &self.modules,
            |g, t| {
                g.accel.request_ray_proxies |= self.modules.uses_shadow_rays(s);
                prepare_core_ray_hints_with_accel(g, s, self.modules.accel.as_deref())?;
                submit_contributors(&self.modules.geometry, g, t, s)
            },
            &software_surfaces,
            Vec::new(),
            |_, _| Ok(()),
            |g, inputs| {
                for draw in &self.display {
                    draw(g, s, inputs)?;
                }
                (self.hooks.overlays)(g, s, inputs.ids, inputs.color)
            },
        )
    }
}
