//! Self-contained core rendering features and unified [`RenderFeatureRegistry`] shared by
//! both `DefaultWorldLoader` and experiment loaders.
pub mod cartoon;
pub mod effects;
pub mod vegetation;

use crate::{
    render::{
        MaterialPrograms, SnapshotComponent, SnapshotRegistry, accel, clusters, lighting,
        lighting::shadows::{
            REGIONAL_VSM, RegionalVsmSettings, RegionalVsmShadowAlgorithm, SKINNED_VSM,
            ShadowCasters, SkinnedVsmSettings,
        },
        pipeline::composition::GeometryModules,
    },
    rhi::RayCapabilities,
    scene::World,
    sim::Schedule,
};
use anyhow::{Result, ensure};
use std::sync::Arc;

/// Mutable assembly context passed to each [`RenderFeature`] when opening a world.
pub struct RenderFeatureContext<'a> {
    pub materials: &'a mut MaterialPrograms,
    pub schedule: &'a mut Schedule,
    pub geometry: &'a mut GeometryModules,
    pub ray_caps: RayCapabilities,
}

/// Self-contained rendering technique plugin (snapshot extraction, device checks, materials,
/// simulation clocks, geometry contributors, shadows, effects, and display overlays).
pub trait RenderFeature: Send + Sync {
    fn id(&self) -> &'static str;

    fn snapshot_components(&self) -> &'static [SnapshotComponent] {
        &[]
    }

    fn validate_device(&self, _world: &World, _ray_caps: RayCapabilities) -> Result<()> {
        Ok(())
    }

    /// Always runs before active installation so material validation succeeds even when
    /// a composition layer hides entities temporarily.
    fn register_materials(&self, _world: &World, _materials: &mut MaterialPrograms) -> Result<()> {
        Ok(())
    }

    fn install(&self, _world: &World, _ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        Ok(())
    }
}

/// Core [`RenderFeature`] activating Cluster LOD geometry and ray-inspection capability checks.
pub struct ClusterLodFeature;

impl RenderFeature for ClusterLodFeature {
    fn id(&self) -> &'static str {
        "feature.cluster_lod"
    }

    fn snapshot_components(&self) -> &'static [SnapshotComponent] {
        const COMPONENTS: &[SnapshotComponent] = &[clusters::SNAPSHOT];
        COMPONENTS
    }

    fn validate_device(&self, world: &World, ray_caps: RayCapabilities) -> Result<()> {
        if let Some((_, view)) = world.first_raw_component(accel::VIEW) {
            ensure!(
                view.as_str() != Some("hardware") || ray_caps.pipeline,
                "hardware inspection requires VK_KHR_ray_tracing_pipeline"
            );
        }
        Ok(())
    }

    fn install(&self, world: &World, ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        let has_clusters = world.first_raw_component(clusters::SETTING).is_some()
            || world.entities.values().any(|e| e.hierarchy.is_some());
        if has_clusters && lighting::enabled_in_world(world, "forest") {
            ctx.geometry.clustered()?;
        }
        Ok(())
    }
}

/// Core [`RenderFeature`] installing [`RegionalVsmShadowAlgorithm`] from `engine.vsm.regional`.
pub struct RegionalVsmFeature;

impl RenderFeature for RegionalVsmFeature {
    fn id(&self) -> &'static str {
        "feature.regional_vsm"
    }

    fn install(&self, world: &World, ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        if let Some((_, raw)) = world.first_raw_component(REGIONAL_VSM) {
            let settings: RegionalVsmSettings = serde_json::from_value(raw.clone())?;
            let casters = ShadowCasters::from_world(world, settings)?;
            ctx.geometry
                .install_shadow(Arc::new(RegionalVsmShadowAlgorithm::new(casters)));
        }
        Ok(())
    }
}

/// Core [`RenderFeature`] installing [`SkinnedVsmShadowAlgorithm`] from `engine.vsm.skinned`.
pub struct SkinnedVsmFeature;

impl RenderFeature for SkinnedVsmFeature {
    fn id(&self) -> &'static str {
        "feature.skinned_vsm"
    }

    fn install(&self, world: &World, ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        if let Some((_, raw)) = world.first_raw_component(SKINNED_VSM) {
            let settings: SkinnedVsmSettings = serde_json::from_value(raw.clone())?;
            let cfg = settings.to_vsm_config(world)?;
            ctx.geometry
                .install_skinned_vsm(cfg, settings.receiver_height_m)?;
        }
        Ok(())
    }
}

/// Ordered registry of core & custom [`RenderFeature`] plugins used by every world loader.
#[derive(Default, Clone)]
pub struct RenderFeatureRegistry {
    features: Vec<Arc<dyn RenderFeature>>,
}

impl RenderFeatureRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Standard built-in rendering features available to every scene and loader without experiments.
    /// Ordering keeps `"wind"` and `"effects"` as adjacent frame phases for stage-0 coalescing.
    pub fn builtin() -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(ClusterLodFeature))
            .register(Arc::new(vegetation::VegetationFeature))
            .register(Arc::new(effects::SurfaceEffectsFeature))
            .register(Arc::new(cartoon::CartoonFeature))
            .register(Arc::new(RegionalVsmFeature))
            .register(Arc::new(SkinnedVsmFeature));
        reg
    }

    pub fn register(&mut self, feature: Arc<dyn RenderFeature>) -> &mut Self {
        self.features.push(feature);
        self
    }

    pub fn features(&self) -> &[Arc<dyn RenderFeature>] {
        &self.features
    }

    pub fn snapshot_components(&self) -> impl Iterator<Item = SnapshotComponent> + '_ {
        self.features
            .iter()
            .flat_map(|f| f.snapshot_components().iter().copied())
    }

    pub fn snapshot_registry(&self) -> Result<SnapshotRegistry> {
        self.snapshot_registry_with([])
    }

    pub fn snapshot_registry_with(
        &self,
        extra: impl IntoIterator<Item = SnapshotComponent>,
    ) -> Result<SnapshotRegistry> {
        SnapshotRegistry::from_features(self, extra)
    }

    pub fn validate_device(&self, world: &World, ray_caps: RayCapabilities) -> Result<()> {
        for feature in &self.features {
            feature.validate_device(world, ray_caps)?;
        }
        Ok(())
    }

    pub fn install_all(&self, world: &World, ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        for feature in &self.features {
            feature.register_materials(world, ctx.materials)?;
        }
        for feature in &self.features {
            feature.install(world, ctx)?;
        }
        Ok(())
    }
}
