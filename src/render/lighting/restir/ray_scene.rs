use crate::rdg::{Access, PassPhase, Resource, Shader};
use crate::render::{FrameGraph, accel::NativeScene, spirv as shader};

fn dispatch_ray_pass(
    scene: &NativeScene,
    g: &mut FrameGraph,
    mut bindings: Vec<(Resource, Access)>,
    initial_vis: bool,
    final_sun: Option<(Resource, Resource)>,
) {
    let miss = shader!("mega_shadow.rmiss");
    let (name, shader) = if let Some(cluster) = scene.cluster {
        bindings.extend([
            (cluster.metadata, Access::RayRead),
            (cluster.view, Access::RayRead),
        ]);
        if let Some((mask, sun_out)) = final_sun {
            bindings.push((mask, Access::RayRead));
            bindings.push((sun_out, Access::RayWrite));
        }
        if initial_vis {
            (
                "ReSTIR: trace Mega Geometry initial visibility rays",
                Shader::ClusterShadows(
                    shader!("mega_initial_vis.rgen"),
                    miss,
                    shader!("mega_shadow.rahit"),
                ),
            )
        } else {
            (
                "Trace Mega Geometry shadow rays",
                Shader::ClusterRays(
                    shader!("mega_shadow.rgen"),
                    miss,
                    shader!("mega_shadow.rahit"),
                    shader!("opaque_shadow.rchit"),
                ),
            )
        }
    } else {
        if let Some((mask, sun_out)) = final_sun {
            bindings.push((mask, Access::RayRead));
            bindings.push((sun_out, Access::RayWrite));
        }
        if initial_vis {
            (
                "ReSTIR: trace hardware proxy initial visibility rays",
                Shader::RayTracing(
                    shader!("proxy_initial_vis.rgen"),
                    miss,
                    shader!("opaque_shadow.rchit"),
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
        }
    };
    let trace = scene.trace(g.extent, shader, bindings);
    g.pass_in(PassPhase::Lighting, name, trace);
}

pub(super) fn initial_visibility(
    scene: &NativeScene,
    g: &mut FrameGraph,
    bindings: Vec<(Resource, Access)>,
) {
    dispatch_ray_pass(scene, g, bindings, true, None);
}

pub(super) fn shadows(
    scene: &NativeScene,
    g: &mut FrameGraph,
    bindings: Vec<(Resource, Access)>,
    sun_mask: Resource,
    raw_sun_shadow: Resource,
) {
    dispatch_ray_pass(scene, g, bindings, false, Some((sun_mask, raw_sun_shadow)));
}
