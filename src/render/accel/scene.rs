//! Frame-local acceleration and hit data shared by visibility and closest-hit queries.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Traversal {
    Software,
    Pipeline,
    Inline,
}
pub enum RayScene {
    Software {
        nodes: Resource,
        triangles: Resource,
        deformed: Software,
    },
    Hardware(NativeScene),
}

pub struct NativeScene {
    pub(crate) inline_queries: bool,
    tlas: Resource,
    blases: Vec<Resource>,
    pub(crate) cluster: Option<ClusterShadow>,
    // Vertex/index addresses and material slots in TLAS instance order.
    pub(crate) hit_streams: Option<[Resource; 2]>,
}

impl RayScene {
    pub(crate) fn build(
        g: &mut FrameGraph,
        traversal: Traversal,
        hit_attributes: bool,
        rigid: Option<[Arc<[u8]>; 2]>,
    ) -> Result<Self> {
        Self::build_geometry(g, traversal, hit_attributes, rigid, false)
    }

    /// Purely rigid proxies leave the GPU-deformed geometry identical for both ray purposes.
    pub(crate) fn material_hits(
        &self,
        g: &mut FrameGraph,
        traversal: Traversal,
        rigid: Option<[Arc<[u8]>; 2]>,
    ) -> Result<Self> {
        if let Self::Software { deformed, .. } = self {
            let [nodes, triangles] = rigid.unwrap_or_default();
            Ok(Self::Software {
                nodes: g.resident_input("GI visual BVH", nodes),
                triangles: g.resident_input("GI visual triangles", triangles),
                deformed: *deformed,
            })
        } else {
            Self::build(g, traversal, true, rigid)
        }
    }

    /// Build a single shared hardware TLAS/PTLAS that uses 8-bit `cullMask` (`0x01` = visual,
    /// `0x02` = occlusion proxy, `0x03` = shared) so scenes with shadow proxies + GI never emit
    /// duplicate `Op::BuildTlas` passes.
    pub(crate) fn build_combined_masked(
        g: &mut FrameGraph,
        traversal: Traversal,
        rigid: Option<[Arc<[u8]>; 2]>,
    ) -> Result<Self> {
        if traversal == Traversal::Software {
            return Self::occluders(g, traversal, rigid);
        }
        let cluster = g.accel.cluster_shadow;
        let mut visual_surfaces = Vec::new();
        let mut visual_masks = Vec::new();
        let mut extra_proxies = Vec::new();
        for (i, s) in g.ray_surfaces().iter().enumerate() {
            if s.geometry.count == 0
                || cluster.is_some_and(|c| (c.proxy_start..c.proxy_end).contains(&i))
            {
                continue;
            }
            if s.shadow_proxy.is_some() {
                visual_surfaces.push(*s);
                visual_masks.push(0x01);
                extra_proxies.push(s.occluder());
            } else {
                visual_surfaces.push(*s);
                visual_masks.push(0x03);
            }
        }
        if !visual_surfaces.is_empty() || cluster.is_some() {
            let (tlas, blases, _) = native_scene_masked(
                g,
                &visual_surfaces,
                &visual_masks,
                &extra_proxies,
                cluster.map(|c| c.blas),
                RayHits::InstanceGeometry,
            )?;
            let pointers = visual_surfaces
                .iter()
                .flat_map(|s| {
                    [
                        s.geometry.vertex_address(),
                        s.geometry.faces.into(),
                        s.surface_attributes.unwrap_or(s.geometry.faces).into(),
                    ]
                })
                .collect();
            let mut slots = vec![u32::try_from(visual_surfaces.len())?];
            slots.extend(visual_surfaces.iter().flat_map(|s| {
                [
                    s.material_slot,
                    u32::from(s.surface_attributes.is_some()),
                    u32::from_le_bytes([s.tint[0], s.tint[1], s.tint[2], 255]),
                ]
            }));
            let hit_streams = Some([
                g.address_slice_table(pointers),
                g.input(
                    "GI ray instance material slots",
                    bytemuck::cast_slice(&slots).to_vec(),
                ),
            ]);
            return Ok(Self::Hardware(NativeScene {
                inline_queries: traversal == Traversal::Inline,
                tlas,
                blases,
                cluster,
                hit_streams,
            }));
        }
        Self::build_geometry(g, traversal, true, rigid, false)
    }

    pub(crate) fn occluders(
        g: &mut FrameGraph,
        traversal: Traversal,
        rigid: Option<[Arc<[u8]>; 2]>,
    ) -> Result<Self> {
        Self::build_geometry(g, traversal, false, rigid, true)
    }

    fn build_geometry(
        g: &mut FrameGraph,
        traversal: Traversal,
        hit_attributes: bool,
        rigid: Option<[Arc<[u8]>; 2]>,
        occlusion: bool,
    ) -> Result<Self> {
        if traversal != Traversal::Software {
            let cluster = g.accel.cluster_shadow;
            let surfaces: Vec<_> = g
                .ray_surfaces()
                .iter()
                .enumerate()
                .filter(|(i, s)| {
                    s.geometry.count > 0
                        && !cluster.is_some_and(|c| (c.proxy_start..c.proxy_end).contains(i))
                })
                .map(|(_, s)| if occlusion { s.occluder() } else { *s })
                .collect();
            if !surfaces.is_empty() || cluster.is_some() {
                let (tlas, blases, _) = native_scene(
                    g,
                    &surfaces,
                    cluster.map(|c| c.blas),
                    RayHits::InstanceGeometry,
                )?;
                let hit_streams = if hit_attributes {
                    let pointers = surfaces
                        .iter()
                        .flat_map(|s| {
                            [
                                s.geometry.vertex_address(),
                                s.geometry.faces.into(),
                                s.surface_attributes.unwrap_or(s.geometry.faces).into(),
                            ]
                        })
                        .collect();
                    let mut slots = vec![u32::try_from(surfaces.len())?];
                    slots.extend(surfaces.iter().flat_map(|s| {
                        [
                            s.material_slot,
                            u32::from(s.surface_attributes.is_some()),
                            u32::from_le_bytes([s.tint[0], s.tint[1], s.tint[2], 255]),
                        ]
                    }));
                    Some([
                        g.address_slice_table(pointers),
                        g.input(
                            "GI ray instance material slots",
                            bytemuck::cast_slice(&slots).to_vec(),
                        ),
                    ])
                } else {
                    None
                };
                return Ok(Self::Hardware(NativeScene {
                    inline_queries: traversal == Traversal::Inline,
                    tlas,
                    blases,
                    cluster,
                    hit_streams,
                }));
            }
        }
        // An empty scene needs no TLAS. Zero-length node arrays make every ray miss.
        let [nodes, triangles] = rigid.unwrap_or_default();
        Ok(Self::Software {
            nodes: g.resident_input("Many-light shadow BVH", nodes),
            triangles: g.resident_input("Shadow caster triangles", triangles),
            deformed: software(g, true)?,
        })
    }
}

impl NativeScene {
    pub(crate) fn inline(
        &self,
        groups: [u32; 3],
        shader: &'static [u8],
        bindings: Vec<(Resource, Access)>,
    ) -> Op {
        Op::RayQuery {
            groups,
            tlas: self.tlas,
            blases: self.blases.clone(),
            program: Dispatch {
                shader: Shader::Compute(shader),
                push: vec![0; 4 * (bindings.len() % 2)],
                bindings,
            },
        }
    }
    pub(crate) fn trace(
        &self,
        extent: [u32; 2],
        shader: Shader,
        bindings: Vec<(Resource, Access)>,
    ) -> Op {
        // The TLAS device address follows the heap indices at an eight-byte boundary.
        let push = vec![0; 4 * (bindings.len() % 2)];
        Op::TraceRays {
            extent,
            tlas: self.tlas,
            blases: self.blases.clone(),
            program: Dispatch {
                shader,
                bindings,
                push,
            },
        }
    }
}
