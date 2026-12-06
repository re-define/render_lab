//! Pluggable geometry-frontend interface for visibility-buffer submission.

use crate::{
    rdg::Shader,
    render::{
        DrawContext, Forward, FrameGraph, Snapshot,
        geometry::{self, clusters},
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
    },
};
use anyhow::Result;
use std::sync::Arc;

/// Encapsulates a visibility-buffer geometry algorithm (ordinary/skinned meshlets,
/// cluster LOD + voxel bricks, procedural surfaces, etc.) behind a uniform RDG contract.
pub trait GeometryAlgorithm: RenderAlgorithm {
    fn submit(&self, g: &mut FrameGraph, ctx: &mut DrawContext, s: &Snapshot) -> Result<()>;
}

/// Ordinary and GPU-skinned visibility-buffer meshlet pipeline.
#[derive(Default)]
pub struct OrdinaryMeshGeometry;

impl RenderAlgorithm for OrdinaryMeshGeometry {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "geometry.ordinary_mesh",
            label: "Ordinary & Skinned Mesh Shader",
            module: RenderModuleKind::Geometry,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        geometry::prewarm(shaders);
    }
}

impl GeometryAlgorithm for OrdinaryMeshGeometry {
    fn submit(&self, g: &mut FrameGraph, ctx: &mut DrawContext, s: &Snapshot) -> Result<()> {
        Forward::default().draw_subset(g, ctx, s, |_| true)
    }
}

/// Two-phase Hi-Z cluster LOD + voxel brick geometry algorithm.
pub struct ClusterLodGeometry(pub Arc<clusters::ClusterLod>);

impl RenderAlgorithm for ClusterLodGeometry {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "geometry.cluster_lod",
            label: "Cluster LOD & Voxel Bricks",
            module: RenderModuleKind::Geometry,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        crate::render::Technique::prewarm_shaders(self.0.as_ref(), shaders);
    }
}

impl GeometryAlgorithm for ClusterLodGeometry {
    fn submit(&self, g: &mut FrameGraph, ctx: &mut DrawContext, s: &Snapshot) -> Result<()> {
        self.0.draw_with(g, ctx, s, |_, _| Ok(()))
    }
}
