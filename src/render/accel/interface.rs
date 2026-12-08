//! Pluggable acceleration-structure and ray-scene construction interface.

use crate::{
    rdg::Shader,
    render::{
        FrameGraph, Snapshot,
        accel::{RayScene, Traversal},
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        spirv,
    },
};
use anyhow::Result;
use std::sync::Arc;

/// Describes what kind of ray scene a lighting or GI algorithm needs from RDG.
#[derive(Clone, Default)]
pub struct RaySceneRequest {
    pub hit_attributes: bool,
    pub occlusion_only: bool,
    pub combined_masked: bool,
    pub rigid_bvh: Option<[Arc<[u8]>; 2]>,
}

/// Encapsulates how a ray-traceable scene representation is constructed in RDG
/// (hardware RT pipeline TLAS/BLAS/CLAS, inline ray-query TLAS/BLAS, or GPU software BVH).
pub trait AccelAlgorithm: RenderAlgorithm {
    fn traversal(&self) -> Traversal;
    fn resolve_traversal(&self, _s: &Snapshot) -> Result<Traversal> {
        Ok(self.traversal())
    }
    fn build_ray_scene(&self, g: &mut FrameGraph, request: &RaySceneRequest) -> Result<RayScene>;
    fn build_ray_scene_for(
        &self,
        g: &mut FrameGraph,
        _s: &Snapshot,
        request: &RaySceneRequest,
    ) -> Result<RayScene> {
        self.build_ray_scene(g, request)
    }
    fn build_material_hits(
        &self,
        g: &mut FrameGraph,
        occluders: &RayScene,
        request: &RaySceneRequest,
    ) -> Result<RayScene> {
        occluders.material_hits(g, self.traversal(), request.rigid_bvh.clone())
    }
    fn build_material_hits_for(
        &self,
        g: &mut FrameGraph,
        _s: &Snapshot,
        occluders: &RayScene,
        request: &RaySceneRequest,
    ) -> Result<RayScene> {
        self.build_material_hits(g, occluders, request)
    }
}

/// Hardware ray-tracing pipeline acceleration builder (`VK_KHR_ray_tracing_pipeline` + optional CLAS).
#[derive(Default)]
pub struct HardwareRayPipelineAccel;

impl RenderAlgorithm for HardwareRayPipelineAccel {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "accel.hardware_pipeline",
            label: "Hardware RT Pipeline (TLAS/BLAS/CLAS)",
            module: RenderModuleKind::Acceleration,
        }
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("ray_indices.comp")),
            Shader::Compute(spirv!("skinned_templates.comp")),
            Shader::Compute(spirv!("skinned_instantiate.comp")),
        ]);
    }
}

impl AccelAlgorithm for HardwareRayPipelineAccel {
    fn traversal(&self) -> Traversal {
        Traversal::Pipeline
    }
    fn build_ray_scene(&self, g: &mut FrameGraph, request: &RaySceneRequest) -> Result<RayScene> {
        if request.combined_masked {
            RayScene::build_combined_masked(g, Traversal::Pipeline, request.rigid_bvh.clone())
        } else if request.occlusion_only {
            RayScene::occluders(g, Traversal::Pipeline, request.rigid_bvh.clone())
        } else {
            RayScene::build(
                g,
                Traversal::Pipeline,
                request.hit_attributes,
                request.rigid_bvh.clone(),
            )
        }
    }
}

/// Inline compute ray-query acceleration builder (`VK_KHR_ray_query`).
#[derive(Default)]
pub struct InlineRayQueryAccel;

impl RenderAlgorithm for InlineRayQueryAccel {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "accel.inline_query",
            label: "Inline Compute Ray Query (TLAS/BLAS)",
            module: RenderModuleKind::Acceleration,
        }
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("ray_indices.comp")),
            Shader::Compute(spirv!("skinned_templates.comp")),
            Shader::Compute(spirv!("skinned_instantiate.comp")),
        ]);
    }
}

impl AccelAlgorithm for InlineRayQueryAccel {
    fn traversal(&self) -> Traversal {
        Traversal::Inline
    }
    fn build_ray_scene(&self, g: &mut FrameGraph, request: &RaySceneRequest) -> Result<RayScene> {
        if request.combined_masked {
            RayScene::build_combined_masked(g, Traversal::Inline, request.rigid_bvh.clone())
        } else if request.occlusion_only {
            RayScene::occluders(g, Traversal::Inline, request.rigid_bvh.clone())
        } else {
            RayScene::build(
                g,
                Traversal::Inline,
                request.hit_attributes,
                request.rigid_bvh.clone(),
            )
        }
    }
}

/// GPU-refitted software BVH acceleration builder (portable fallback).
#[derive(Default)]
pub struct SoftwareBvhAccel;

impl RenderAlgorithm for SoftwareBvhAccel {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "accel.software_bvh",
            label: "Software Compute BVH",
            module: RenderModuleKind::Acceleration,
        }
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("ray_gather.comp")),
            Shader::Compute(spirv!("ray_refit.comp")),
        ]);
    }
}

impl AccelAlgorithm for SoftwareBvhAccel {
    fn traversal(&self) -> Traversal {
        Traversal::Software
    }
    fn build_ray_scene(&self, g: &mut FrameGraph, request: &RaySceneRequest) -> Result<RayScene> {
        if request.occlusion_only {
            RayScene::occluders(g, Traversal::Software, request.rigid_bvh.clone())
        } else {
            RayScene::build(
                g,
                Traversal::Software,
                request.hit_attributes,
                request.rigid_bvh.clone(),
            )
        }
    }
}

/// Construct the concrete [`AccelAlgorithm`] matching a selected [`Traversal`] mode.
pub fn accel_algorithm(traversal: Traversal) -> Box<dyn AccelAlgorithm> {
    match traversal {
        Traversal::Pipeline => Box::new(HardwareRayPipelineAccel),
        Traversal::Inline => Box::new(InlineRayQueryAccel),
        Traversal::Software => Box::new(SoftwareBvhAccel),
    }
}
