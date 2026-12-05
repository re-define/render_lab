pub(in crate::render) mod motion;
mod tables;
use crate::rdg::PassPhase;
use crate::{
    rdg::{Access, AddressEntry, Dispatch, DrawCount, Op, Resource, Shader},
    render::{
        FrameGraph, Snapshot,
        geometry::{Geometry, SurfaceBuffers},
        material::MaterialBindings,
        spirv,
    },
};
use Access::{ComputeRead as R, ComputeReadWrite as RW};
use anyhow::Result;
#[derive(Clone, Copy)]
pub(crate) struct ResolveInputs {
    pub ids: Resource,
    pub objects: Resource,
    pub addresses: Resource,
    pub camera: Resource,
    pub depth: Resource,
    pub motion: Option<Resource>,
}

pub(super) fn surface_table<T: bytemuck::Pod>(
    g: &mut FrameGraph,
    name: &str,
    tail: &[T],
    prefix: Option<(Resource, u32)>,
) -> Resource {
    let Some((buffer, count)) = prefix else {
        return g.input(name, bytemuck::cast_slice(tail).to_vec());
    };
    if !tail.is_empty() {
        g.grow_local_buffer(buffer, (count as usize + tail.len()) * size_of::<T>());
        let data = g.input(name, bytemuck::cast_slice(tail).to_vec());
        let words = (size_of::<T>() / 4) as u32;
        let n = tail.len() as u32 * words;
        g.pass_in(
            PassPhase::Bins,
            "Append ordinary surface records",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(spirv!("surface_tail.comp")),
                    bindings: vec![(data, R), (buffer, RW)],
                    push: bytemuck::bytes_of(&[count * words, n]).to_vec(),
                },
                groups: [n.div_ceil(64).min(32768), n.div_ceil(64).div_ceil(32768), 1],
            },
        );
    }
    buffer
}
pub(in crate::render) fn resolve(
    g: &mut FrameGraph,
    mut records: SurfaceRecords,
    targets: &VisibilityTargets,
    materials: &mut MaterialBindings,
    s: &Snapshot,
) -> Result<ResolveInputs> {
    let ids = targets.ids;
    let objects = records.shading_table(g, materials, s)?;
    let surface_table = materials
        .surface_table(g, s)?
        .map(|r| records.address(r))
        .transpose()?
        .unwrap_or(u32::MAX);
    let virtual_pages = s.scene.texture_pages.bind(g, s, &mut records.addresses)?;
    let addresses = g.address_slice_table(records.addresses);
    let mut camera = s.view_projection().to_cols_array().to_vec();
    camera.extend(s.camera.eye().extend(1.).to_array());
    let mut view = bytemuck::cast_slice(&camera).to_vec();
    view.extend(bytemuck::cast_slice(&s.extent));
    view.extend_from_slice(&virtual_pages.map_or(u32::MAX, |p| p.0).to_ne_bytes());
    view.extend_from_slice(&surface_table.to_ne_bytes());
    let view = g.input("Resolve camera", view);
    let mut inputs = ResolveInputs {
        ids,
        objects,
        addresses,
        camera: view,
        depth: targets.depth,
        motion: None,
    };
    if let Some((_, requests)) = virtual_pages {
        s.scene.texture_pages.feedback(g, s, inputs, requests);
    }
    if let Some((table, frame)) = records.motion.take().zip(s.temporal.as_ref()) {
        inputs.motion = Some(
            table.resolve(
                g,
                s,
                frame,
                inputs,
                records
                    .prefix
                    .as_ref()
                    .and_then(|p| p.motion.map(|r| (r, p.count))),
            ),
        );
    }
    Ok(inputs)
}

pub(crate) struct SurfacePrefix {
    pub count: u32,
    pub shade: Resource,
    pub motion: Option<Resource>,
}
/// Shared surface registration and visibility attachments for geometry submissions.
pub(crate) struct VisibilityTargets {
    pub ids: Resource,
    pub depth: Resource,
    pub clear: bool,
}
pub(crate) struct SurfaceRecords {
    ordinary: tables::OrdinarySlots,
    pub(in crate::render) prefix: Option<SurfacePrefix>,
    pub(in crate::render) motion: Option<motion::Table>,
    addresses: Vec<AddressEntry>,
    address_map: std::collections::HashMap<AddressEntry, u32>,
}
impl SurfaceRecords {
    pub(in crate::render) fn new(s: &Snapshot) -> Self {
        Self {
            ordinary: Default::default(),
            prefix: None,
            motion: s.temporal.as_ref().map(|_| motion::Table::default()),
            addresses: Vec::new(),
            address_map: std::collections::HashMap::new(),
        }
    }
    pub(in crate::render) fn geometry_addresses(&mut self, geometry: Geometry) -> Result<[u32; 4]> {
        let cluster_word = match (geometry.clusters, geometry.pages) {
            (None, _) => 0,
            (Some(_), None) => 1,
            (Some(_), Some(pages)) => 2u32
                .checked_add(self.address(pages)?)
                .ok_or_else(|| anyhow::anyhow!("page table address slot overflow"))?,
        };
        Ok([
            self.address(geometry.vertices)?,
            self.address(geometry.indices)?,
            geometry
                .clusters
                .map(|r| self.address(r))
                .transpose()?
                .unwrap_or(0),
            cluster_word,
        ])
    }
    pub(crate) fn motion_address(&mut self, r: impl Into<AddressEntry>) -> Result<u32> {
        self.motion.as_mut().expect("temporal geometry").address(r)
    }
    pub(crate) fn address(&mut self, r: impl Into<AddressEntry>) -> Result<u32> {
        let entry = r.into();
        if let Some(&i) = self.address_map.get(&entry) {
            return Ok(i);
        }
        let i: u32 = self.addresses.len().try_into()?;
        self.addresses.push(entry);
        self.address_map.insert(entry, i);
        Ok(i)
    }
}
pub(crate) fn raster_plain(
    g: &mut FrameGraph,
    t: &mut VisibilityTargets,
    s: &Snapshot,
    surface: &SurfaceBuffers,
    item: u32,
) {
    raster_surface(
        g,
        t,
        s,
        surface,
        item,
        (
            Shader::Mesh(
                include_bytes!(concat!(env!("OUT_DIR"), "/plain.mesh.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/visibility.frag.spv")),
            ),
            &[],
            None,
        ),
    );
}

pub(crate) fn raster_surface(
    g: &mut FrameGraph,
    t: &mut VisibilityTargets,
    s: &Snapshot,
    surface: &SurfaceBuffers,
    item: u32,
    (shader, parameters, extra): (Shader, &[u8], Option<Resource>),
) {
    let mut bindings = vec![
        (surface.vertices, Access::Mesh),
        (surface.faces, Access::Mesh),
    ];
    bindings.extend(extra.map(|r| (r, Access::Mesh)));
    let mut push = vec![0; 16 - bindings.len() * 4];
    push.extend(bytemuck::bytes_of(
        &(s.view_projection() * surface.model).to_cols_array(),
    ));
    push.extend(item.to_ne_bytes());
    push.extend(surface.count.to_ne_bytes());
    push.extend(surface.vertex_offset.to_ne_bytes());
    push.extend_from_slice(parameters);
    let groups = surface.count.div_ceil(32);
    let program = Dispatch {
        shader,
        bindings,
        push,
    };
    g.pass(
        "Ordinary mesh visibility",
        Op::Draw {
            program,
            color: t.ids,
            depth: t.depth,
            clear: t.clear,
            count: DrawCount::Mesh([groups.min(32768), groups.div_ceil(32768), 1]),
        },
    );
    t.clear = false;
}

pub(in crate::render) fn prewarm(shaders: &mut Vec<crate::rdg::Shader>) {
    use crate::{rdg::Shader, render::spirv};
    shaders.extend([
        Shader::Mesh(spirv!("plain.mesh"), spirv!("visibility.frag")),
        Shader::Compute(spirv!("ordinary_slots.comp")),
        Shader::Compute(spirv!("ordinary_placed.comp")),
        Shader::Compute(spirv!("surface_tail.comp")),
        Shader::Compute(spirv!("surface_motion.comp")),
        Shader::Compute(spirv!("motion_view.comp")),
    ]);
}
