//! Composition of geometry providers, lighting and ordered scene/display contributions.
use crate::render::{
    DrawContext, Forward, FrameGraph, PosedSurface, RenderInstance, Snapshot, Technique, clusters,
    lighting::{self as light_stack, LightStack},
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

pub(crate) type RenderLayer = Box<dyn FnOnce(Arc<dyn Technique>) -> Arc<dyn Technique>>;
#[derive(Default)]
pub(crate) struct GeometryModules<O> {
    shared_pager: Option<clusters::SharedPagePool>,
    cluster: Option<Arc<clusters::ClusterLod>>,
    routes: Vec<SurfaceRoute<O>>,
    ordinary: Option<Box<OrdinaryDraw>>,
    providers: Vec<Arc<dyn Technique>>,
    pub layers: Contributors<O>,
    pub wrapper: Option<RenderLayer>,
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
    Shadows,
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
    skinned_shadow_views: Vec<crate::render::geometry::CasterCoverage>,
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
    pub(crate) fn has_providers(&self) -> bool {
        !self.providers.is_empty()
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
            mut layers,
            mut providers,
            wrapper,
            shared_pager: _,
        } = self;
        layers.scene.sort_by_key(|(stage, _)| *stage);
        let has_contributors =
            !layers.geometry.is_empty() || !layers.scene.is_empty() || !layers.display.is_empty();
        let technique: Arc<dyn Technique> = match (providers.len(), lights) {
            (0, Some(lights)) if !has_contributors => Arc::new(lights),
            (0, None) if !has_contributors => Arc::new(Forward::default()),
            (1, None) if !has_contributors => providers.pop().unwrap(),
            (_, lights) => {
                let mut shaders = Vec::new();
                Forward::prewarm_visibility_shaders(&mut shaders);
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
                    lights,
                    layers,
                    shaders,
                })
            }
        };
        match wrapper {
            Some(wrap) => wrap(technique),
            None => technique,
        }
    }
}
struct SceneRenderer<O> {
    hooks: RenderHooks,
    shaders: Vec<crate::rdg::Shader>,
    cluster: Option<Arc<clusters::ClusterLod>>,
    routes: Vec<SurfaceRoute<O>>,
    ordinary: Option<Box<OrdinaryDraw>>,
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
        super::build_modules(
            s,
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
            self.lights.as_ref().is_none_or(|lights| lights.hdr),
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
    pub(crate) fn install_skinned_vsm(&mut self, cfg: crate::render::lighting::shadows::VsmConfig) {
        use crate::render::lighting::shadows;
        static NEXT_SKINNED_VSM: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);
        let generation = NEXT_SKINNED_VSM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let casters = std::sync::Mutex::new(shadows::TriangleCasters::new(cfg));
        self.layers.skinned_shadow_views.push(cfg.caster_coverage());
        self.layers.scene.push((
            SceneStage::Shadows,
            Box::new(move |g, s, layers, _| {
                if !s.scene.instances.iter().any(|inst| inst.is_skinned()) {
                    return Ok(());
                }
                let map = casters.lock().unwrap().install(
                    g,
                    s,
                    generation,
                    |inst| inst.is_skinned(),
                    (layers.depth, None),
                    None,
                )?;
                map.resolve(g, s, layers, shadows::SunReceivers::Skinned);
                Ok(())
            }),
        ));
    }
}
