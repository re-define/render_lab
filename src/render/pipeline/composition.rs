//! Composition of geometry providers, lighting and ordered scene/display contributions.
use crate::render::{
    DrawContext, Forward, FrameGraph, PosedSurface, RenderInstance, Snapshot, Technique, clusters,
    lighting::{self as light_stack, LightStack, shadows::ShadowAlgorithm},
    pipeline::modules::{EffectAlgorithm, ParticleAlgorithm, PipelineModules},
};
use crate::scene::World;
use anyhow::{Result, bail, ensure};
use std::sync::Arc;

pub(crate) struct SurfaceRoute<O> {
    pub name: &'static str,
    pub owns: fn(&Snapshot, &RenderInstance) -> bool,
    pub draw:
        fn(&mut FrameGraph, &mut DrawContext, &Snapshot, &RenderInstance, &mut O) -> Result<()>,
}
type OrdinaryDraw = dyn Fn(&mut FrameGraph, &mut DrawContext, &Snapshot, Vec<PosedSurface<'_>>) -> Result<()>
    + Send
    + Sync;

#[derive(Default)]
pub(crate) struct GeometryModules<O> {
    shared_pager: Option<clusters::SharedPagePool>,
    cluster: Option<Arc<clusters::ClusterLod>>,
    routes: Vec<SurfaceRoute<O>>,
    ordinary: Option<Box<OrdinaryDraw>>,
    providers: Vec<Arc<dyn Technique>>,
    pub modules: PipelineModules,
    modules_customized: bool,
    pub layers: Contributors<O>,
    pub scene_shaders: Vec<crate::rdg::Shader>,
}
impl<O: Default> GeometryModules<O> {
    pub(crate) fn with_pager(shared_pager: Option<clusters::SharedPagePool>) -> Self {
        Self {
            shared_pager,
            ..Default::default()
        }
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
    pub fn route(&mut self, technique: Arc<dyn Technique>, route: SurfaceRoute<O>) {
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
}
#[derive(Clone, Copy, PartialOrd, Ord, PartialEq, Eq)]
pub(crate) enum SceneStage {
    Reflections,
    Atmosphere,
}
type ScenePass<O> = Box<
    dyn Fn(&mut FrameGraph, &Snapshot, crate::render::SceneLayers, &O) -> Result<()> + Send + Sync,
>;
type DisplayPass = fn(&mut FrameGraph, &Snapshot, crate::render::DisplayLayers) -> Result<()>;
type SupplementalGeometry =
    dyn Fn(&mut FrameGraph, &mut DrawContext, &Snapshot) -> Result<()> + Send + Sync;
#[derive(Default)]
pub(crate) struct Contributors<O> {
    pub(crate) skinned_shadow_views: Vec<crate::render::geometry::CasterCoverage>,
    pub geometry: Vec<Box<SupplementalGeometry>>,
    pub scene: Vec<(SceneStage, ScenePass<O>)>,
    pub display: Vec<DisplayPass>,
}

pub(crate) struct RenderHooks {
    pub color_revision: light_stack::ColorRevisionFn,
    pub prepare_rays: fn(&mut FrameGraph, &Snapshot) -> Result<()>,
    pub overlays: light_stack::OverlayFn,
}

impl<O: Default + 'static> GeometryModules<O> {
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
            mut layers,
            mut providers,
            scene_shaders,
            shared_pager: _,
        } = self;
        layers.scene.sort_by_key(|(stage, _)| *stage);
        let has_contributors = modules_customized
            || !layers.geometry.is_empty()
            || !layers.scene.is_empty()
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
struct SceneRenderer<O> {
    hooks: RenderHooks,
    shaders: Vec<crate::rdg::Shader>,
    cluster: Option<Arc<clusters::ClusterLod>>,
    routes: Vec<SurfaceRoute<O>>,
    ordinary: Option<Box<OrdinaryDraw>>,
    modules: PipelineModules,
    lights: Option<LightStack>,
    layers: Contributors<O>,
}
impl<O: Default + 'static> Technique for SceneRenderer<O> {
    fn prewarm_shaders(&self, shaders: &mut Vec<crate::rdg::Shader>) {
        shaders.extend_from_slice(&self.shaders);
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
        let outputs = std::cell::RefCell::new(O::default());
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
                    let mut outputs = outputs.borrow_mut();
                    for (route, instance) in custom {
                        (route.draw)(g, t, s, instance, &mut outputs)?;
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
            |g, inputs| {
                let products = outputs.borrow();
                for (_, draw) in &self.layers.scene {
                    draw(g, s, inputs, &products)?;
                }
                Ok(())
            },
            |g, inputs| {
                for draw in &self.layers.display {
                    draw(g, s, inputs)?;
                }
                (self.hooks.overlays)(g, s, inputs.ids, inputs.color)
            },
        )
    }
}
impl<O: 'static> GeometryModules<O> {
    /// Register any pluggable [`ShadowAlgorithm`] (VSM, ray-traced, etc.) into this pipeline.
    pub(crate) fn install_shadow(&mut self, shadow: Arc<dyn ShadowAlgorithm>) {
        if let Some(coverage) = shadow.caster_coverage() {
            self.layers.skinned_shadow_views.push(coverage);
        }
        self.modules.add_shadow(shadow);
        self.modules_customized = true;
    }

    #[allow(dead_code)]
    pub(crate) fn install_effect(&mut self, effect: Arc<dyn EffectAlgorithm>) {
        self.modules.add_effect(effect);
        self.modules_customized = true;
    }

    #[allow(dead_code)]
    pub(crate) fn set_particles(&mut self, particles: Arc<dyn ParticleAlgorithm>) {
        self.modules.particles = particles;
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
}
