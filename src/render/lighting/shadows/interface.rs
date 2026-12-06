//! Pluggable shadow-algorithm interface (VSM clipmaps, ray-traced shadows, or disabled).

use crate::{
    rdg::Shader,
    render::{
        FrameGraph, SceneLayers, Snapshot,
        geometry::CasterCoverage,
        lighting::shadows::{self, Casters, ShadowCasters, SunReceivers, VsmConfig},
        pipeline::modules::{
            AlgorithmMeta, EffectAlgorithm, EffectStage, RenderAlgorithm, RenderModuleKind,
        },
    },
};
use anyhow::Result;
use std::sync::Arc;

/// Encapsulates a concrete shadow generation & application pipeline over RDG.
///
/// Implementations may build Virtual Shadow Map clipmaps, trace ray-traced sun
/// shadows, or apply cascaded shadow maps while presenting one uniform contract
/// to [`GeometryModules`](crate::render::pipeline::composition::GeometryModules)
/// and [`PipelineModules`](crate::render::pipeline::modules::PipelineModules).
pub trait ShadowAlgorithm: RenderAlgorithm {
    /// Optional world-space caster coverage requested during geometry preparation
    /// (e.g. so off-screen skinned characters still animate and cast shadows).
    fn caster_coverage(&self) -> Option<CasterCoverage> {
        None
    }

    /// Emit all RDG shadow-building and shadow-resolve passes for the current frame.
    fn apply(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()>;
}

/// Regional + streamed proxy Virtual Shadow Map clipmap algorithm.
pub struct RegionalVsmShadowAlgorithm {
    casters: ShadowCasters,
}

impl RegionalVsmShadowAlgorithm {
    pub fn new(casters: ShadowCasters) -> Self {
        Self { casters }
    }
}

impl RenderAlgorithm for RegionalVsmShadowAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "shadow.regional_vsm",
            label: "Regional Virtual Shadow Maps (VSM)",
            module: RenderModuleKind::Shadow,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shadows::prewarm(shaders);
    }
}

impl ShadowAlgorithm for RegionalVsmShadowAlgorithm {
    fn caster_coverage(&self) -> Option<CasterCoverage> {
        Some(self.casters.coverage())
    }

    fn apply(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()> {
        self.casters.draw(g, s, layers)
    }
}

/// Dynamic skinned-actor Virtual Shadow Map algorithm.
pub struct SkinnedVsmShadowAlgorithm {
    cfg: VsmConfig,
    casters: ShadowCasters,
    height_range: [f32; 2],
}

impl SkinnedVsmShadowAlgorithm {
    pub fn new(cfg: VsmConfig, height_range: Option<[f32; 2]>) -> Result<Self> {
        let casters = ShadowCasters::new(cfg, Default::default(), Default::default(), 256)?;
        Ok(Self {
            cfg,
            casters,
            height_range: height_range.unwrap_or([f32::MIN, f32::MAX]),
        })
    }
}

impl RenderAlgorithm for SkinnedVsmShadowAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "shadow.skinned_vsm",
            label: "Skinned Dynamic Virtual Shadow Maps (VSM)",
            module: RenderModuleKind::Shadow,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shadows::prewarm(shaders);
    }
}

impl ShadowAlgorithm for SkinnedVsmShadowAlgorithm {
    fn caster_coverage(&self) -> Option<CasterCoverage> {
        Some(self.cfg.caster_coverage())
    }

    fn apply(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()> {
        if !s.scene.instances.iter().any(|inst| inst.is_skinned()) {
            return Ok(());
        }
        let map = self
            .casters
            .project_map(g, s, (layers.depth, None), None, Casters::Skinned)?;
        map.resolve(
            g,
            s,
            layers,
            SunReceivers::Skinned {
                height_range: self.height_range,
            },
        );
        Ok(())
    }
}

/// No-op shadow algorithm for disabling sun shadows or running shadow-free comparisons.
#[derive(Default)]
pub struct NullShadowAlgorithm;

impl RenderAlgorithm for NullShadowAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "shadow.null",
            label: "Disabled Shadows",
            module: RenderModuleKind::Shadow,
        }
    }
}

impl ShadowAlgorithm for NullShadowAlgorithm {
    fn apply(&self, _g: &mut FrameGraph, _s: &Snapshot, _layers: SceneLayers) -> Result<()> {
        Ok(())
    }
}

/// Adapts any [`ShadowAlgorithm`] into an [`EffectAlgorithm`] executing at [`EffectStage::Shadows`].
pub struct ShadowEffectAdapter(pub Arc<dyn ShadowAlgorithm>);

impl RenderAlgorithm for ShadowEffectAdapter {
    fn meta(&self) -> AlgorithmMeta {
        self.0.meta()
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        self.0.prewarm_shaders(shaders);
    }
}

impl EffectAlgorithm for ShadowEffectAdapter {
    fn stage(&self) -> EffectStage {
        EffectStage::Shadows
    }
    fn execute(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()> {
        self.0.apply(g, s, layers)
    }
}
