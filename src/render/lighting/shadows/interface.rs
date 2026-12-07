//! Pluggable shadow-algorithm interface (VSM clipmaps, ray-traced shadows, or disabled).

use crate::{
    rdg::{Resource, Shader},
    render::{
        FrameGraph, SceneLayers, Snapshot,
        geometry::CasterCoverage,
        lighting::shadows::{self, Casters, ShadowCasters, SunReceivers, VsmConfig},
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        visibility::ResolveInputs,
    },
};
use anyhow::Result;

/// True when every active scene material consumes a pre-shading [`LightingInput::ShadowMask`]
/// (either via `LightingInput::MIXED` / custom `ShadowMask` inputs, or scene-lit built-in PBR/Toon).
fn scene_consumes_shadow_mask(s: &Snapshot) -> bool {
    let kernels = &s.materials.kernels;
    let scene_lit_active = s.scene.lights.present;
    let mut any_checked = false;
    for mat in s.scene.materials.values() {
        if let Ok(bin) = s.materials.bin(&mat.shading)
            && let Some(kernel) = kernels.get(bin as usize)
        {
            any_checked = true;
            if !kernel.consumes_shadow_mask(scene_lit_active) {
                return false;
            }
        }
    }
    if !any_checked {
        return kernels
            .first()
            .is_some_and(|k| k.consumes_shadow_mask(scene_lit_active));
    }
    true
}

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

    /// Optional pre-shading directional shadow mask producer returning a per-pixel `[0, 1]`
    /// visibility buffer (`f32[]`) published to [`ShadowMaskSlot`] so material shaders modulate
    /// direct sunlight only. Returns `Ok(None)` to fall back to post-shading [`Self::apply`].
    fn build_shadow_mask(
        &self,
        _g: &mut FrameGraph,
        _s: &Snapshot,
        _inputs: ResolveInputs,
        _depth: Resource,
    ) -> Result<Option<Resource>> {
        Ok(None)
    }

    /// Emit post-shading RDG shadow-building and shadow-resolve passes when pre-shading
    /// [`Self::build_shadow_mask`] is not active.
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

    fn build_shadow_mask(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        inputs: ResolveInputs,
        depth: Resource,
    ) -> Result<Option<Resource>> {
        if !scene_consumes_shadow_mask(s) {
            return Ok(None);
        }
        Ok(Some(self.casters.build_mask(g, s, inputs.ids, depth)?))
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

    fn build_shadow_mask(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        inputs: ResolveInputs,
        depth: Resource,
    ) -> Result<Option<Resource>> {
        if !scene_consumes_shadow_mask(s) || !s.scene.instances.iter().any(|inst| inst.is_skinned())
        {
            return Ok(None);
        }
        let map = self
            .casters
            .project_map(g, s, (depth, None), None, Casters::Skinned)?;
        let mask = map.resolve_mask(
            g,
            s,
            inputs.ids,
            depth,
            SunReceivers::Skinned {
                height_range: self.height_range,
            },
        );
        Ok(Some(mask))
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
