//! Shared geometry ink passes over the posed surface selected for this view.
use super::{FrameGraph, MeshId, Snapshot, SurfaceBuffers, spirv};
use crate::{
    rdg::*,
    scene::{Edge, InkStyle},
};
use anyhow::Result;
use std::sync::Arc;
#[derive(Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::render) struct Settings {
    pub width_pixels: f32,
    pub relative_depth_step: f32,
    pub geometry_bias_ndc: f32,
}
impl Settings {
    pub(in crate::render) fn configured() -> Result<Self> {
        static CONFIG: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
        if let Some(&s) = CONFIG.get() {
            return Ok(s);
        }
        let s: Self =
            crate::config::module("outline.json", include_str!("../../config/outline.json"))?;
        anyhow::ensure!(
            (0.1..=16.).contains(&s.width_pixels)
                && (0.0..=1.).contains(&s.relative_depth_step)
                && (0.0..=1.).contains(&s.geometry_bias_ndc),
            "invalid outline settings"
        );
        Ok(*CONFIG.get_or_init(|| s))
    }
}

pub(in crate::render) struct UploadedEdges {
    edges: Arc<[u8]>,
    incidence: Arc<[u8]>,
}
impl UploadedEdges {
    fn new(source: &[Edge]) -> Result<Self> {
        let mut records = Vec::with_capacity(source.len());
        let mut incidence = Vec::new();
        for e in source.iter() {
            records.push([
                e.vertices[0],
                e.vertices[1],
                incidence.len().try_into()?,
                e.faces.len().try_into()?,
            ]);
            incidence.extend_from_slice(&e.faces);
        }
        Ok(Self {
            edges: bytemuck::cast_slice(&records).into(),
            incidence: bytemuck::cast_slice(&incidence).into(),
        })
    }
}

pub(crate) fn draw(
    g: &mut FrameGraph,
    t: &crate::render::visibility::VisibilityTargets,
    view: Resource,
    s: &Snapshot,
    (mesh, surface): (MeshId, SurfaceBuffers),
    mode: InkStyle,
) -> Result<()> {
    use Access::Mesh as M;
    let model = g.input(
        "Outline instance transform",
        bytemuck::bytes_of(&surface.model.to_cols_array()).to_vec(),
    );
    let mut bindings = vec![
        (surface.vertices, M),
        (surface.faces, M),
        (view, M),
        (model, M),
    ];
    let (name, shader, count): (&str, &'static [u8], u32) = match mode {
        InkStyle::Hull => (
            "Normal-extruded backfaces",
            spirv!("outline_hull.mesh"),
            surface.count,
        ),
        InkStyle::Quad => {
            let topology = s.scene.meshes[&mesh].outline_topology();
            if topology.is_empty() {
                return Ok(());
            }
            let cache = &s.scene.meshes[&mesh].ink_edges;
            if cache.get().is_none() {
                let _ = cache.set(UploadedEdges::new(topology)?);
            }
            let entry = cache.get().unwrap();
            for (name, data) in [
                ("Silhouette edges", &entry.edges),
                ("Incident faces", &entry.incidence),
            ] {
                bindings.push((
                    g.resource(
                        name,
                        Storage::Buffer {
                            bytes: data.len(),
                            initial: Some(data.clone()),
                        },
                    ),
                    M,
                ));
            }
            (
                "Degenerate edge quads",
                spirv!("outline_quad.mesh"),
                topology.len().try_into()?,
            )
        }
        _ => return Ok(()),
    };
    let groups = count.div_ceil(32);
    g.pass_in(
        PassPhase::Overlay,
        name,
        Op::Draw {
            program: Dispatch {
                shader: Shader::Mesh(shader, spirv!("visibility.frag")),
                bindings,
                push: bytemuck::bytes_of(&[count, surface.vertex_offset]).to_vec(),
            },
            color: t.ids,
            depth: t.depth,
            clear: false,
            count: DrawCount::Mesh([groups.min(32768), groups.div_ceil(32768), 1]),
        },
    );
    Ok(())
}
pub(crate) fn view(g: &mut FrameGraph, s: &Snapshot, width: f32, bias: f32) -> Resource {
    let mut camera = s.view_projection().to_cols_array().to_vec();
    camera.extend(s.camera.eye().extend(1.).to_array());
    camera.extend([s.extent[0] as f32, s.extent[1] as f32, width, bias]);
    g.input("Outline view", bytemuck::cast_slice(&camera).to_vec())
}
