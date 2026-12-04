use crate::rdg::{Access, PassPhase, Resource, Shader};
use crate::render::{
    FrameGraph,
    accel::{NativeScene, RayScene},
    spirv as shader,
};
use anyhow::{Context, Result};

pub(super) fn probe_inputs(scene: &RayScene, atlas: Resource) -> Result<Vec<Resource>> {
    Ok(match scene {
        RayScene::Software {
            nodes,
            triangles,
            deformed,
        } => vec![
            *nodes,
            *triangles,
            atlas,
            deformed.nodes,
            deformed.triangles,
        ],
        RayScene::Hardware(scene) => {
            let [streams, slots] = scene
                .hit_streams
                .context("closest-hit queries need the published surface streams")?;
            vec![streams, slots, atlas]
        }
    })
}

pub(super) fn trace_probes(
    scene: &NativeScene,
    g: &mut FrameGraph,
    extent: [u32; 2],
    mut bindings: Vec<(Resource, Access)>,
    raster: [Resource; 3],
    surface_hits: Resource,
) {
    let miss = shader!("gi12_hit.rmiss");
    let (name, shader) = if let Some(cluster) = scene.cluster {
        bindings.extend(
            [cluster.metadata, cluster.view]
                .into_iter()
                .chain(raster)
                .chain([surface_hits])
                .map(|r| (r, Access::RayRead)),
        );
        (
            "GI-1.2 trace hardware cluster probe paths",
            Shader::ClusterRays(
                shader!("gi12_mega.rgen"),
                miss,
                shader!("mega_gi.rahit"),
                shader!("gi12_cluster.rchit"),
            ),
        )
    } else {
        bindings.push((surface_hits, Access::RayRead));
        (
            "GI-1.2 trace hardware probe paths",
            Shader::RayTracing(shader!("gi12_proxy.rgen"), miss, shader!("gi12_hit.rchit")),
        )
    };
    g.pass_in(
        PassPhase::Lighting,
        name,
        scene.trace(extent, shader, bindings),
    );
}
