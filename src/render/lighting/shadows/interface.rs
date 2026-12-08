//! Pluggable shadow-algorithm interface (VSM clipmaps, ray-traced shadows, or disabled).

use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{
        FrameGraph, SceneLayers, Snapshot,
        geometry::CasterCoverage,
        lighting::shadows::{self, Casters, ShadowCasters, SunReceivers, VsmConfig},
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        spirv,
        visibility::ResolveInputs,
    },
};
use anyhow::Result;

/// Combine two per-pixel `[0, 1]` directional shadow masks in-place (`dst[i] = min(dst[i], src[i])`)
/// so multiple pre-shading [`ShadowAlgorithm`]s (e.g. regional VSM + skinned VSM) coexist cleanly.
pub(in crate::render) fn combine_shadow_masks(
    g: &mut FrameGraph,
    dst: Resource,
    src: Resource,
    extent: [u32; 2],
) {
    let count = extent[0].saturating_mul(extent[1]);
    if count == 0 {
        return;
    }
    g.pass_in(
        PassPhase::Lighting,
        "Combine directional shadow masks",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(spirv!("shadow_mask_combine.comp")),
                bindings: vec![(dst, Access::ComputeReadWrite), (src, Access::ComputeRead)],
                push: count.to_ne_bytes().to_vec(),
            },
            groups: [count.div_ceil(64), 1, 1],
        },
    );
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
        if !s.scene.instances.iter().any(|inst| inst.is_skinned()) {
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
