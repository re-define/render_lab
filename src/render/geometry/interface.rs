//! Pluggable multi-contributor geometry-frontend interface for visibility-buffer submission.

use crate::{
    rdg::Shader,
    render::{
        DrawContext, Forward, FrameGraph, PosedSurface, RenderInstance, Snapshot, Technique,
        geometry::{self, clusters},
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
    },
};
use anyhow::{Result, bail};
use std::sync::Arc;

/// Simple single-pass visibility-buffer geometry algorithm contract.
/// Can be installed exclusively via [`PipelineModules::with_geometry`](crate::render::pipeline::PipelineModules::with_geometry).
pub trait GeometryAlgorithm: RenderAlgorithm {
    fn submit(&self, g: &mut FrameGraph, ctx: &mut DrawContext, s: &Snapshot) -> Result<()>;
}

/// Composable visibility-buffer geometry contributor supporting deterministic ordering,
/// conflict-checked instance routing, Hi-Z cluster wrapping, and frame-graph hints.
pub trait GeometryContributor: RenderAlgorithm {
    /// Deterministic execution priority (lower runs first:
    /// ClusterLod = 10, SurfaceRoute = 20, Ordinary = 30, Supplemental = 40).
    fn priority(&self) -> i32 {
        30
    }

    /// True when this contributor handles cluster-routed instances (`s.scene.routes.cluster`).
    fn handles_clusters(&self) -> bool {
        false
    }

    /// True when this contributor claims `instance` (mutually exclusive across contributors).
    fn claims_instance(&self, _s: &Snapshot, _instance: &RenderInstance) -> bool {
        false
    }

    /// True when this contributor owns unclaimed ordinary/skinned instances.
    fn handles_ordinary(&self) -> bool {
        false
    }

    /// True when this contributor wraps the whole frame directly (e.g. an exclusive `GeometryAlgorithm`).
    fn is_exclusive(&self) -> bool {
        false
    }

    /// Optional pre-submission frame-graph hints.
    fn prepare_hints(&self, _g: &mut FrameGraph, _s: &Snapshot) -> Result<()> {
        Ok(())
    }

    /// Submit geometry into `ctx`. Receives claimed instances when `claims_instance` is true,
    /// or unclaimed ordinary instances when `handles_ordinary` is true.
    fn submit_contributor(
        &self,
        g: &mut FrameGraph,
        ctx: &mut DrawContext,
        s: &Snapshot,
        instances: &[&Arc<RenderInstance>],
    ) -> Result<()>;

    /// Optional outer pass wrapper (used by Cluster LOD two-phase Hi-Z occlusion culling).
    fn wrap_submit(
        &self,
        g: &mut FrameGraph,
        ctx: &mut DrawContext,
        _s: &Snapshot,
        inner: &mut dyn FnMut(&mut FrameGraph, &mut DrawContext) -> Result<()>,
    ) -> Result<()> {
        inner(g, ctx)
    }
}

/// Adapter letting any [`GeometryAlgorithm`] participate in `PipelineModules::geometry`.
pub struct GeometryAlgorithmAdapter(pub Arc<dyn GeometryAlgorithm>);

impl RenderAlgorithm for GeometryAlgorithmAdapter {
    fn meta(&self) -> AlgorithmMeta {
        self.0.meta()
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        self.0.prewarm_shaders(shaders);
    }
}

impl GeometryContributor for GeometryAlgorithmAdapter {
    fn is_exclusive(&self) -> bool {
        true
    }

    fn submit_contributor(
        &self,
        g: &mut FrameGraph,
        ctx: &mut DrawContext,
        s: &Snapshot,
        _instances: &[&Arc<RenderInstance>],
    ) -> Result<()> {
        self.0.submit(g, ctx, s)
    }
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

impl GeometryContributor for OrdinaryMeshGeometry {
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
        geometry::draw_surfaces(g, ctx, s, ordinary)
    }
}

/// Two-phase Hi-Z cluster LOD + voxel brick geometry contributor.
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
        Technique::prewarm_shaders(self.0.as_ref(), shaders);
    }
}

impl GeometryAlgorithm for ClusterLodGeometry {
    fn submit(&self, g: &mut FrameGraph, ctx: &mut DrawContext, s: &Snapshot) -> Result<()> {
        self.0.draw_with(g, ctx, s, |_, _| Ok(()))
    }
}

impl GeometryContributor for ClusterLodGeometry {
    fn priority(&self) -> i32 {
        10
    }

    fn handles_clusters(&self) -> bool {
        true
    }

    fn submit_contributor(
        &self,
        _g: &mut FrameGraph,
        _ctx: &mut DrawContext,
        _s: &Snapshot,
        _instances: &[&Arc<RenderInstance>],
    ) -> Result<()> {
        Ok(())
    }

    fn wrap_submit(
        &self,
        g: &mut FrameGraph,
        ctx: &mut DrawContext,
        s: &Snapshot,
        inner: &mut dyn FnMut(&mut FrameGraph, &mut DrawContext) -> Result<()>,
    ) -> Result<()> {
        self.0.draw_with(g, ctx, s, inner)
    }
}

pub(in crate::render) struct PartitionedInstances<'a> {
    claimed: Vec<Vec<&'a Arc<RenderInstance>>>,
    ordinary: Vec<&'a Arc<RenderInstance>>,
}

/// Partition ordinary/route candidate instances across claiming contributors, detecting conflicts.
pub(in crate::render) fn partition_instances<'a>(
    contributors: &[Arc<dyn GeometryContributor>],
    s: &'a Snapshot,
) -> Result<PartitionedInstances<'a>> {
    use rayon::iter::Either;
    let has_clusters = contributors.iter().any(|c| c.handles_clusters());
    let candidates = if has_clusters {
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
    let mut claimed: Vec<Vec<&'a Arc<RenderInstance>>> = vec![Vec::new(); contributors.len()];
    let mut ordinary = Vec::new();
    for instance in candidates {
        let mut owner: Option<usize> = None;
        for (idx, contributor) in contributors.iter().enumerate() {
            if contributor.claims_instance(s, instance) {
                if let Some(prev) = owner {
                    bail!(
                        "both {} and {} claim instance {:?}",
                        contributors[prev].meta().label,
                        contributor.meta().label,
                        instance.id
                    );
                }
                owner = Some(idx);
            }
        }
        if let Some(idx) = owner {
            claimed[idx].push(instance);
        } else {
            ordinary.push(instance);
        }
    }
    Ok(PartitionedInstances { claimed, ordinary })
}

/// Prepare ordinary/unclaimed surfaces for software ray-tracing BVH construction.
pub(in crate::render) fn prepare_software_surfaces<'a>(
    contributors: &[Arc<dyn GeometryContributor>],
    s: &'a Snapshot,
) -> Result<Vec<PosedSurface<'a>>> {
    let PartitionedInstances { ordinary, .. } = partition_instances(contributors, s)?;
    Forward::default().prepare_surfaces(s, ordinary)
}

/// Execute all registered [`GeometryContributor`]s in priority order with cluster Hi-Z wrapping,
/// conflict-checked routing, and automatic default ordinary-mesh fallback for unclaimed instances.
pub(in crate::render) fn submit_contributors(
    contributors: &[Arc<dyn GeometryContributor>],
    g: &mut FrameGraph,
    ctx: &mut DrawContext,
    s: &Snapshot,
) -> Result<()> {
    for contributor in contributors {
        contributor.prepare_hints(g, s)?;
    }
    if contributors.len() == 1 && contributors[0].is_exclusive() {
        return contributors[0].submit_contributor(g, ctx, s, &[]);
    }
    let PartitionedInstances { claimed, ordinary } = partition_instances(contributors, s)?;
    let has_ordinary = contributors.iter().any(|c| c.handles_ordinary());
    let mut run_inner = |g: &mut FrameGraph, ctx: &mut DrawContext| -> Result<()> {
        if !has_ordinary {
            OrdinaryMeshGeometry.submit_contributor(g, ctx, s, &ordinary)?;
        }
        for (idx, contributor) in contributors.iter().enumerate() {
            if contributor.handles_clusters() {
                continue;
            }
            if contributor.handles_ordinary() {
                contributor.submit_contributor(g, ctx, s, &ordinary)?;
            } else {
                if !claimed[idx].is_empty() {
                    g.geometry.instance_visits += claimed[idx].len();
                }
                contributor.submit_contributor(g, ctx, s, &claimed[idx])?;
            }
        }
        Ok(())
    };
    let wrappers: Vec<&Arc<dyn GeometryContributor>> = contributors
        .iter()
        .filter(|c| c.handles_clusters())
        .collect();
    wrap_recursive(&wrappers, g, ctx, s, &mut run_inner)
}

fn wrap_recursive(
    wrappers: &[&Arc<dyn GeometryContributor>],
    g: &mut FrameGraph,
    ctx: &mut DrawContext,
    s: &Snapshot,
    inner: &mut dyn FnMut(&mut FrameGraph, &mut DrawContext) -> Result<()>,
) -> Result<()> {
    let Some((first, rest)) = wrappers.split_first() else {
        return inner(g, ctx);
    };
    let mut nested = |g: &mut FrameGraph, ctx: &mut DrawContext| -> Result<()> {
        wrap_recursive(rest, g, ctx, s, inner)
    };
    first.wrap_submit(g, ctx, s, &mut nested)
}
