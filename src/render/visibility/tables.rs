use super::SurfaceRecords;
use crate::rdg::{PassPhase, rows::Rows};
use crate::{
    rdg::{Access, Dispatch, Op, Resource, Shader},
    render::{
        FrameGraph, MotionSource, Snapshot,
        geometry::Geometry,
        material::{MaterialBindings, ShadeItem, SurfaceInstance},
        scene::RenderInstance,
        visibility::motion,
    },
};
use anyhow::Context;
use anyhow::{Result, ensure};
use glam::Mat4;
#[derive(Default)]
pub(super) struct OrdinarySlots {
    // [model slot, material slot, flags, override index], followed by geometry addresses.
    draws: Vec<[[u32; 4]; 3]>,
    overrides: Vec<[u32; 20]>,
    placed_models: Vec<[f32; 16]>,
}

impl SurfaceRecords {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_scene(
        &mut self,
        g: &mut FrameGraph,
        materials: &mut MaterialBindings,
        s: &Snapshot,
        i: &RenderInstance,
        mut instance: SurfaceInstance,
        geometry: Geometry,
        motion: Option<(motion::SurfaceHistory<'_>, MotionSource)>,
    ) -> Result<u32> {
        let slot = i.material.map_or(0, |m| s.scene.routes.material_slots[&m]);
        let model_slot = if instance.model == Mat4::IDENTITY.to_cols_array() && i.palette.is_some()
        {
            u32::MAX // The skinning pass already produced world-space vertices.
        } else if instance.model == i.model.to_cols_array() {
            let slot = u32::try_from(s.scene.routes.model_slots[&i.id])?;
            ensure!(slot < (1 << 31), "scene model slot overflow");
            slot
        } else {
            // Repeated submeshes use the owner's material and a separate world transform.
            self.placed_model(instance.model)?
        };
        let refs = self.geometry_addresses(geometry)?;
        let flags = instance.tex[3];
        instance.tex[3] &= 0xffff0000;
        let payload = &bytemuck::bytes_of(&instance)[SurfaceInstance::MATERIAL_OFFSET..];
        let extra = if payload == materials.material_rows(s)?.record(slot) {
            u32::MAX
        } else {
            let extra = self.ordinary.overrides.len().try_into()?;
            self.ordinary
                .overrides
                .push(bytemuck::pod_read_unaligned(payload));
            extra
        };
        let id = u32::try_from(self.ordinary.draws.len())?
            .checked_add(self.prefix.as_ref().map_or(0, |p| p.count))
            .context("surface ID overflow")?;
        if let Some(table) = &mut self.motion {
            let (history, source) = motion.context("missing temporal surface registration")?;
            table.register(history, source)?;
        }
        let mut appearance = i.appearance.gpu(i.id);
        let mesh = &s.scene.meshes[&i.mesh];
        if let Some(buffer) = mesh.surface_buffer(g) {
            let slot = self.address(buffer)? + 1;
            ensure!(slot < 1 << 26, "surface attribute address overflow");
            appearance[3] |= slot << 5 | (u32::from(i.is_skinned()) << 31);
        }
        self.ordinary.draws.push([
            [model_slot, slot.try_into()?, flags, extra],
            refs,
            appearance,
        ]);
        Ok(id)
    }
    fn placed_model(&mut self, model: [f32; 16]) -> Result<u32> {
        let slot = u32::try_from(self.ordinary.placed_models.len())?;
        ensure!(slot < (1 << 31) - 1, "placed model slot overflow");
        self.ordinary.placed_models.push(model);
        Ok(slot | (1 << 31))
    }
    pub(super) fn shading_table(
        &mut self,
        g: &mut FrameGraph,
        materials: &mut MaterialBindings,
        s: &Snapshot,
    ) -> Result<Resource> {
        if self.ordinary.draws.is_empty() {
            return Ok(self
                .prefix
                .as_ref()
                .map(|p| p.shade)
                .unwrap_or_else(|| g.input("Surface instances", vec![])));
        }
        let (models, materials) = materials.scene_tables(g, s)?;
        let slots = g.table("Ordinary draw slots", &Rows::new(&self.ordinary.draws));
        let overrides = g.table(
            "Ordinary material overrides",
            &Rows::new(&self.ordinary.overrides),
        );
        let count = u32::try_from(self.ordinary.draws.len())?;
        let (output, base) = self
            .prefix
            .as_ref()
            .map(|p| (p.shade, p.count))
            .unwrap_or_else(|| {
                (
                    g.local_buffer("Surface instances", count as usize * size_of::<ShadeItem>()),
                    0,
                )
            });
        if base > 0 {
            g.grow_local_buffer(
                output,
                (base as usize + count as usize) * size_of::<ShadeItem>(),
            );
        }
        let mut bindings = vec![
            (slots, Access::ComputeRead),
            (models, Access::ComputeRead),
            (materials, Access::ComputeRead),
            (overrides, Access::ComputeRead),
        ];
        let access = if base == 0 {
            Access::ComputeWrite
        } else {
            Access::ComputeReadWrite
        };
        bindings.push((output, access));
        let shader: &'static [u8] = if self.ordinary.placed_models.is_empty() {
            include_bytes!(concat!(env!("OUT_DIR"), "/ordinary_slots.comp.spv"))
        } else {
            let placed = g.table(
                "Placed surface transforms",
                &Rows::new(&self.ordinary.placed_models),
            );
            bindings.push((placed, Access::ComputeRead));
            include_bytes!(concat!(env!("OUT_DIR"), "/ordinary_placed.comp.spv"))
        };
        let groups = count.div_ceil(64);
        g.pass_in(
            PassPhase::Bins,
            "Resolve ordinary scene slots",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(shader),
                    bindings,
                    push: bytemuck::bytes_of(&[base, count]).to_vec(),
                },
                groups: [groups.min(32768), groups.div_ceil(32768), 1],
            },
        );
        Ok(output)
    }
}
