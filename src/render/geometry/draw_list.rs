//! Compatible opaque surfaces retain their original order while sharing a mesh draw.
//! Compute writes an ordered interval of mesh workgroups for each surviving surface.
use crate::render::*;

#[derive(Clone, Copy)]
pub(crate) struct MeshTemplate {
    vertices: usize,
    pub(crate) min: Vec3,
    pub(crate) max: Vec3,
}

impl MeshTemplate {
    pub(in crate::render) fn authored(vertices: usize, bounds: crate::scene::LocalBounds) -> Self {
        Self {
            vertices,
            min: bounds.min.into(),
            max: bounds.max.into(),
        }
    }

    /// Conservative homogeneous clip test for rigid, undeformed geometry.
    pub(crate) fn intersects_view(&self, clip: Mat4) -> bool {
        let [x, y, z, w] = clip
            .transpose()
            .to_cols_array_2d()
            .map(glam::Vec4::from_array);
        let center = (self.min + self.max) * 0.5;
        let half = (self.max - self.min) * 0.5;
        [w + x, w - x, w + y, w - y, z, w - z].into_iter().all(|p| {
            let normal = p.truncate();
            normal.dot(center) + p.w + normal.abs().dot(half) >= -0.001
        })
    }

    pub(crate) fn new(mesh: &Mesh) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for &position in &mesh.positions {
            let point = Vec3::from(position);
            min = min.min(point);
            max = max.max(point);
        }
        Self {
            vertices: mesh.positions.len(),
            min,
            max,
        }
    }
}

struct Draw {
    surface: SurfaceBuffers,
    item: u32,
    template: MeshTemplate,
    skinned: bool,
}

#[derive(Default)]
pub(crate) struct OrdinaryDrawList(Vec<Draw>);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDraw {
    clip_from_vertex: [f32; 16],
    min: [f32; 4],
    max: [f32; 4],
    info: [u32; 4], // stable surface, triangles, vertex count, world-space skinned stream
}

/// A surface exceeding one dispatch row stays in its original position and uses
/// the direct shader's 2D workgroup index. Split before it when a packet is open.
fn packet_len(triangles: impl Iterator<Item = u32>) -> usize {
    const MAX_SURFACES: usize = 256;
    const MAX_GROUPS: u32 = 32768;
    let mut groups = 0;
    let mut count = 0;
    for triangles in triangles.take(MAX_SURFACES) {
        let additional = triangles.div_ceil(32);
        if additional > MAX_GROUPS - groups {
            return count.max(1);
        }
        groups += additional;
        count += 1;
    }
    count
}

impl OrdinaryDrawList {
    pub(crate) fn push(
        &mut self,
        surface: SurfaceBuffers,
        item: u32,
        template: &MeshTemplate,
        skinned: bool,
    ) {
        self.0.push(Draw {
            surface,
            item,
            template: *template,
            skinned,
        });
    }

    pub(crate) fn emit(
        self,
        g: &mut FrameGraph,
        t: &mut VisibilityTargets,
        s: &Snapshot,
    ) -> Result<()> {
        const MIN_SURFACES: usize = 16;
        let mut rest = self.0.as_slice();
        while !rest.is_empty() {
            let count = packet_len(rest.iter().map(|d| d.surface.count));
            let (batch, tail) = rest.split_at(count);
            if s.reference_draws || batch.len() < MIN_SURFACES {
                for draw in batch {
                    raster_plain(g, t, s, &draw.surface, draw.item);
                }
            } else {
                Self::packet(g, t, s.view_projection(), batch)?;
            }
            rest = tail;
        }
        Ok(())
    }

    fn packet(
        g: &mut FrameGraph,
        t: &mut VisibilityTargets,
        vp: Mat4,
        batch: &[Draw],
    ) -> Result<()> {
        let mut vertices = Vec::with_capacity(batch.len());
        let mut faces = Vec::with_capacity(batch.len());
        let mut records = Vec::with_capacity(batch.len());
        for draw in batch {
            vertices.push(draw.surface.vertex_address());
            faces.push(draw.surface.faces);
            records.push(GpuDraw {
                clip_from_vertex: (vp * draw.surface.model).to_cols_array(),
                min: draw.template.min.extend(0.).to_array(),
                max: draw.template.max.extend(0.).to_array(),
                info: [
                    draw.item,
                    draw.surface.count,
                    if draw.skinned {
                        draw.surface.vertex_count
                    } else {
                        draw.template.vertices.try_into()?
                    },
                    u32::from(draw.skinned),
                ],
            });
        }
        let vertices = g.address_slice_table(vertices);
        let faces = g.address_table(faces);
        let records = g.input(
            "Ordinary draw transforms and bounds",
            bytemuck::cast_slice(&records).to_vec(),
        );
        let counts = g.local_buffer("Ordinary visible group counts", batch.len() * 4);
        let ends = g.local_buffer("Ordered ordinary group ends", batch.len() * 4);
        let args = g.local_buffer("Ordinary indirect mesh arguments", 12);
        let count = batch.len() as u32;
        use Access::{ComputeRead as R, ComputeWrite as W, Mesh as M};
        g.pass_in(
            PassPhase::Culling,
            "Cull ordinary surfaces",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(spirv!("ordinary_cull.comp")),
                    bindings: vec![(records, R), (vertices, R), (counts, W)],
                    push: vec![],
                },
                groups: [count, 1, 1],
            },
        );
        g.pass_in(
            PassPhase::Culling,
            "Build ordered ordinary mesh work",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(spirv!("ordinary_work.comp")),
                    bindings: vec![(counts, R), (ends, W), (args, W)],
                    push: count.to_ne_bytes().to_vec(),
                },
                groups: [1; 3],
            },
        );
        g.pass(
            "Batched ordinary mesh visibility",
            Op::Draw {
                program: Dispatch {
                    shader: Shader::Mesh(spirv!("ordinary.mesh"), spirv!("visibility.frag")),
                    bindings: vec![(records, M), (vertices, M), (faces, M), (ends, M)],
                    push: count.to_ne_bytes().to_vec(),
                },
                color: t.ids,
                depth: t.depth,
                clear: t.clear,
                count: DrawCount::MeshIndirect { args, offset: 0 },
            },
        );
        t.clear = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        render::{Camera, Forward, Snapshot, Technique},
        rhi::Backend,
        scene::{Entity, GeometryAssets, Instance, LocalBounds, Mesh, World},
    };
    use anyhow::Context;
    use glam::{Mat4, Vec3};
    use std::{collections::BTreeSet, sync::Arc};

    #[test]
    fn packet_limits_preserve_oversized_surfaces_and_keep_the_complete_tail() {
        let row = 32768 * 32;
        assert_eq!(packet_len([row - 32, 1, 1].into_iter()), 2);
        assert_eq!(packet_len([row + 1, 1].into_iter()), 1);
        assert_eq!(packet_len([1, 1, u32::MAX].into_iter()), 2);
        assert_eq!(packet_len([0, 0, 1].into_iter()), 3);
        assert_eq!(packet_len(std::iter::repeat_n(1, 257)), 256);
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 mesh shaders and descriptor heaps"]
    fn coplanar_draws_preserve_order_and_offscreen_shadow_geometry() -> Result<()> {
        let mut world = World::default();
        let mesh = world.spawn(Entity {
            mesh: Some(Arc::new(Mesh {
                positions: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
                indices: vec![0, 1, 2],
                normals: vec![[0., 0., 1.]; 3],
                uv: vec![],
                joints: vec![],
                weights: vec![],
            })),
            ..Default::default()
        });
        for i in 0..24 {
            world.spawn(Entity {
                instance: Some(Instance::new(mesh, None)),
                local: Mat4::from_translation(if i % 6 == 0 {
                    Vec3::X * 1000.
                } else if i == 4 {
                    Vec3::new(0.4, 0., 0.25)
                } else {
                    Vec3::ZERO
                }),
                ..Default::default()
            });
        }
        let extent = [96, 64];
        let mut view = Snapshot::new(
            &world,
            Camera {
                target: Vec3::ZERO,
                distance: 4.,
                yaw: 0.,
                pitch: 0.,
                near_floor: 0.,
            },
            extent,
            Default::default(),
        )?;
        let tech = Forward::default();
        let mut gpu = Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let ids = |mut g: FrameGraph, gpu: &mut Backend| -> Result<Vec<u8>> {
            let src = g.products().visibility.context("no visibility")?;
            assert_eq!(g.ray_surfaces().len(), 24);
            let out = g.resource(
                "Overlapping triangles",
                Storage::Buffer {
                    bytes: 96 * 64 * 8,
                    initial: None,
                },
            );
            g.pass(
                "Read overlapping triangle IDs",
                Op::ReadPixels {
                    image: src,
                    buffer: out,
                },
            );
            g.display_extent = Some([192, 64]);
            g.set_output(out);
            Ok(gpu.execute(g.compile()?, &pool)?.pixels)
        };
        view.reference_draws = true;
        let reference = ids(tech.build(&view)?, &mut gpu)?;
        view.reference_draws = false;
        let visible: BTreeSet<_> = reference
            .chunks_exact(8)
            .map(|p| u32::from_le_bytes(p[..4].try_into().unwrap()))
            .filter(|&id| id != 0)
            .collect();
        assert_eq!(
            visible.len(),
            2,
            "near triangle must only occlude part of the coplanar stack"
        );
        assert!(
            reference == ids(tech.build(&view)?, &mut gpu)?,
            "depth ties changed owners"
        );

        let groups = |view: &Snapshot, gpu: &mut Backend| -> Result<Vec<u8>> {
            let mut g = tech.build(view)?;
            let args = g
                .passes
                .iter()
                .find_map(|pass| {
                    if pass.name == "Build ordered ordinary mesh work" {
                        return pass
                            .op
                            .program()
                            .and_then(|op| op.bindings.last())
                            .map(|(r, _)| *r);
                    }
                    None
                })
                .context("missing indirect command")?;
            let out = g.resource(
                "Read indirect work",
                Storage::Buffer {
                    bytes: 12,
                    initial: None,
                },
            );
            g.pass(
                "Copy argument slots",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(spirv!("surface_tail.comp")),
                        bindings: vec![(args, Access::ComputeRead), (out, Access::ComputeWrite)],
                        push: bytemuck::bytes_of(&[0u32, 3]).to_vec(),
                    },
                    groups: [1; 3],
                },
            );
            g.display_extent = Some([3, 1]);
            g.set_output(out);
            Ok(gpu.execute(g.compile()?, &pool)?.pixels)
        };
        assert_eq!(
            &groups(&view, &mut gpu)?[..],
            bytemuck::bytes_of(&[20u32, 1, 1])
        );
        let offscreen = *world
            .entities
            .iter()
            .find(|(_, e)| e.local.w_axis.x > 999.)
            .unwrap()
            .0;
        let baked = world.spawn(Entity {
            geometry_assets: Some(Arc::new(GeometryAssets {
                source_mesh: mesh,
                shadow_mesh: None,
                local_bounds: Some(LocalBounds {
                    min: [-1001., -1., 0.],
                    max: [1., 1., 0.],
                }),
            })),
            ..Default::default()
        });
        world.bind_geometry_assets(offscreen, Some(baked))?;
        let with_bound = Snapshot::new(&world, view.camera, extent, Default::default())?;
        assert_eq!(
            &groups(&with_bound, &mut gpu)?[..],
            bytemuck::bytes_of(&[21u32, 1, 1])
        );
        assert_eq!(ids(tech.build(&with_bound)?, &mut gpu)?, reference);
        Ok(())
    }
}
