//! Pluggable visibility-buffer material shading interface.

use crate::{
    rdg::{Resource, Shader},
    render::{
        FrameGraph, Snapshot,
        lighting::FrameLighting,
        material,
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        visibility::ResolveInputs,
    },
};
use anyhow::Result;

/// Encapsulates how visible pixels are classified and shaded into linear HDR radiance.
pub trait MaterialAlgorithm: RenderAlgorithm {
    fn shade(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        inputs: ResolveInputs,
        atlas: Resource,
        background: u32,
        lighting: &FrameLighting,
    ) -> Result<Resource>;
}

/// Standard visibility-buffer bin classification, prefix allocation, pixel scatter,
/// and indirect per-material compute shading pipeline.
#[derive(Default)]
pub struct VisibilityBinMaterialShading;

impl RenderAlgorithm for VisibilityBinMaterialShading {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "material.visibility_bins",
            label: "Visibility-Buffer Binned Material Shading",
            module: RenderModuleKind::Material,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        material::prewarm(shaders);
    }
}

impl MaterialAlgorithm for VisibilityBinMaterialShading {
    fn shade(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        inputs: ResolveInputs,
        atlas: Resource,
        background: u32,
        lighting: &FrameLighting,
    ) -> Result<Resource> {
        material::shade(g, s, inputs, atlas, background, lighting)
    }
}
