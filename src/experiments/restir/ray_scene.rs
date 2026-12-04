use crate::rdg::{Access, PassPhase, Resource, Shader};
use crate::render::{FrameGraph, accel::NativeScene, spirv as shader};

pub(super) fn shadows(
    scene: &NativeScene,
    g: &mut FrameGraph,
    mut bindings: Vec<(Resource, Access)>,
) {
    let miss = shader!("mega_shadow.rmiss");
    let (name, shader) = if let Some(cluster) = scene.cluster {
        bindings.extend([
            (cluster.metadata, Access::RayRead),
            (cluster.view, Access::RayRead),
        ]);
        (
            "Trace Mega Geometry shadow rays",
            Shader::ClusterShadows(
                shader!("mega_shadow.rgen"),
                miss,
                shader!("mega_shadow.rahit"),
            ),
        )
    } else {
        (
            "Trace hardware proxy shadow rays",
            Shader::RayTracing(
                shader!("proxy_shadow.rgen"),
                miss,
                shader!("opaque_shadow.rchit"),
            ),
        )
    };
    let trace = scene.trace(g.extent, shader, bindings);
    g.pass_in(PassPhase::Lighting, name, trace);
}
