use super::{MaterialPrograms, atlas::Atlas};
use crate::rdg::rows::Rows;
use crate::{
    rdg::Resource,
    render::{
        FrameGraph, Snapshot,
        scene::{self, MaterialId, RenderInstance},
    },
    scene::{Id, Material},
};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use std::sync::Weak;
use std::{collections::BTreeMap, sync::Arc};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct SurfaceInstance {
    pub model: [f32; 16],
    pub color: [f32; 4],
    pub params: [f32; 4],
    pub tex: [u32; 4],
    pub routing: [u32; 4],
    pub metallic_roughness: [u32; 4],
}
impl SurfaceInstance {
    pub(in crate::render) const MATERIAL_OFFSET: usize = std::mem::offset_of!(Self, color);
    /// Bit in tex.w shared with shaders/cluster.glsl.
    pub(crate) const TEMPORAL_REACTIVE: u32 = 1024;
    pub(crate) const LIGHT_EMITTER: u32 = 8192;
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct ShadeItem {
    pub(in crate::render) instance: SurfaceInstance,
    pub(in crate::render) refs: [u32; 4],
}
pub(in crate::render) struct MaterialTable {
    layout: Weak<scene::GeometryRoutes>,
    programs: Weak<MaterialPrograms>,
    sources: Weak<BTreeMap<MaterialId, Arc<Material>>>,
    rows: Rows,
}

pub(crate) struct MaterialBindings {
    pub(in crate::render) texture: Resource,
    atlas: Arc<Atlas>,
    shared_materials: Option<Rows>,
    tables: Option<(Resource, Resource)>,
}

impl MaterialBindings {
    pub(in crate::render) fn new(g: &mut FrameGraph, atlas: Arc<Atlas>) -> Self {
        let texture = g.asset_table(atlas.label, &atlas.pixels, atlas.editable);
        g.material.material_atlas = Some(texture);
        g.material.atlas_build = (atlas.revision, atlas.repacked);
        Self {
            texture,
            atlas,
            shared_materials: None,
            tables: None,
        }
    }
    pub(in crate::render) fn material_rows(&mut self, s: &Snapshot) -> Result<&Rows> {
        if self.shared_materials.is_none() {
            let mut cache = self.atlas.materials.lock().unwrap();
            let layout = Arc::downgrade(&s.scene.routes);
            let sources = Arc::downgrade(&s.scene.materials);
            let programs = Arc::downgrade(&s.materials);
            if !cache.as_ref().is_some_and(|c| {
                c.layout.ptr_eq(&layout)
                    && c.sources.ptr_eq(&sources)
                    && c.programs.ptr_eq(&programs)
            }) {
                let ids = &s.scene.routes.materials;
                let mut rows = cache
                    .as_ref()
                    .filter(|c| c.rows.bytes() == ids.len() * size_of::<[u32; 20]>())
                    .map_or_else(
                        || Rows::new(&vec![[0u32; 20]; ids.len()]),
                        |c| c.rows.clone(),
                    );
                let fallback = Material::default();
                let prior = cache
                    .as_ref()
                    .filter(|c| c.layout.ptr_eq(&layout) && c.programs.ptr_eq(&programs))
                    .and_then(|c| c.sources.upgrade());
                for (slot, id) in ids.iter().enumerate() {
                    let m = id.and_then(|id| s.scene.materials.get(&id));
                    if let Some(old) = &prior
                        && id.is_none_or(|id| {
                            old.get(&id).zip(m).is_some_and(|(a, b)| Arc::ptr_eq(a, b))
                        })
                    {
                        continue;
                    }
                    let value = self.material_value(s, m.map_or(&fallback, Arc::as_ref), slot)?;
                    let row: [u32; 20] = bytemuck::pod_read_unaligned(
                        &bytemuck::bytes_of(&value)[SurfaceInstance::MATERIAL_OFFSET..],
                    );
                    rows.set(slot, &row);
                }
                *cache = Some(MaterialTable {
                    layout,
                    programs,
                    sources,
                    rows,
                });
            }
            self.shared_materials = Some(cache.as_ref().unwrap().rows.clone());
        }
        Ok(self.shared_materials.as_ref().unwrap())
    }
    pub(crate) fn scene_tables(
        &mut self,
        g: &mut FrameGraph,
        s: &Snapshot,
    ) -> Result<(Resource, Resource)> {
        if let Some(tables) = self.tables {
            return Ok(tables);
        }
        let materials = g.table("Shared material slots", self.material_rows(s)?);
        let models = g.table("Current instance slots", &s.scene.models);
        self.tables = Some((models, materials));
        Ok((models, materials))
    }
    pub fn material(
        &self,
        s: &Snapshot,
        i: &RenderInstance,
        model: Mat4,
    ) -> Result<SurfaceInstance> {
        let reactive = s
            .temporal
            .as_ref()
            .is_some_and(|frame| i.is_skinned() || frame.moved(i.id));
        let slot = i
            .material
            .map_or(0, |id| s.scene.routes.material_slots[&id]);
        let mut result = if let Some(rows) = &self.shared_materials {
            let mut result = SurfaceInstance::zeroed();
            bytemuck::bytes_of_mut(&mut result)[SurfaceInstance::MATERIAL_OFFSET..]
                .copy_from_slice(rows.record(slot));
            result
        } else {
            let fallback = Material::default();
            let m = i
                .material
                .and_then(|id| s.scene.materials.get(&id))
                .map(Arc::as_ref)
                .unwrap_or(&fallback);
            self.material_value(s, m, slot)?
        };
        result.model = model.to_cols_array();
        result.tex[3] = i.surface_flags()
            | if reactive {
                SurfaceInstance::TEMPORAL_REACTIVE
            } else {
                0
            };
        Ok(result)
    }
    pub(crate) fn material_value(
        &self,
        s: &Snapshot,
        m: &Material,
        slot: usize,
    ) -> Result<SurfaceInstance> {
        let tex = m.texture.map_or([0, 1, 1], |k| self.atlas.locations[&k]);
        Ok(SurfaceInstance {
            model: Mat4::IDENTITY.to_cols_array(),
            color: m.base_color,
            params: [m.metallic, m.roughness, 1., 0.],
            tex: [tex[0], tex[1], tex[2], 0],
            metallic_roughness: {
                let [offset, w, h] = self.atlas.pbr_region(m);
                [offset, w, h, u32::try_from(slot)?]
            },
            routing: [s.materials.bin(&m.shading)?, 0, 0, 0],
        })
    }
    pub(crate) fn texture_region(&self, id: Id) -> Option<[u32; 3]> {
        self.atlas.locations.get(&id).copied()
    }
}

#[derive(Default)]
pub(crate) struct FrameAtlas {
    pub(crate) material_atlas: Option<Resource>,
    pub(crate) atlas_build: (u64, usize),
}
