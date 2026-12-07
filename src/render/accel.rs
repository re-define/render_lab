//! GPU geometry after skinning, procedural simulation or proxy deformation.
//! The model transforms the published vertex positions to world space exactly once.
use crate::rdg::PassPhase;
use crate::render::*;
use anyhow::Context;
pub mod interface;
mod scene;
mod templates;
pub use interface::{
    AccelAlgorithm, HardwareRayPipelineAccel, InlineRayQueryAccel, RaySceneRequest,
    SoftwareBvhAccel, accel_algorithm,
};
pub use scene::Traversal;
pub(crate) use scene::{NativeScene, RayScene};
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub geometry: SurfaceBuffers,
    /// Rigid local-space approximation used only by occlusion queries.
    pub(crate) shadow_proxy: Option<SurfaceBuffers>,
    /// Immutable source identifying the triangle indices, independent of vertex pose.
    pub(crate) topology: Resource,
    /// Optional stable identity across frames so dynamic deformed BLASes refit in-place.
    pub(crate) owner: Option<u64>,
    pub color: [f32; 4],
    pub dynamic: bool,
    pub material_slot: u32,
    pub(crate) surface_attributes: Option<Resource>,
    pub(crate) tint: [u8; 3],
}
impl Surface {
    pub(crate) fn occluder(self) -> Self {
        match self.shadow_proxy {
            Some(proxy) => Self {
                geometry: proxy,
                topology: proxy.faces,
                surface_attributes: None,
                shadow_proxy: None,
                ..self
            },
            None => self,
        }
    }
    pub fn new(
        geometry: SurfaceBuffers,
        mut color: [f32; 4],
        metallic: f32,
        dynamic: bool,
        material_slot: u32,
    ) -> Self {
        color[3] = metallic;
        Self {
            shadow_proxy: None,
            surface_attributes: None,
            tint: [255; 3],
            topology: geometry.faces,
            owner: None,
            geometry,
            color,
            dynamic,
            material_slot,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterShadow {
    pub blas: Resource,
    pub metadata: Resource,
    pub view: Resource,
    pub proxy_start: usize,
    pub proxy_end: usize,
}
#[derive(Clone, Copy)]
pub struct Software {
    pub(crate) triangles: Resource,
    pub(crate) nodes: Resource,
    pub(crate) count: u32,
}
pub(crate) fn buffer(g: &mut FrameGraph, name: &str, bytes: usize) -> Resource {
    g.local_buffer(name, bytes.max(16))
}
pub(crate) fn dispatch(
    g: &mut FrameGraph,
    name: &str,
    shader: &'static [u8],
    bindings: Vec<(Resource, Access)>,
    push: Vec<u8>,
    count: u32,
) -> usize {
    let groups = count.div_ceil(64);
    g.pass_in(
        PassPhase::Lighting,
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings,
                push,
            },
            groups: [groups.min(32768), groups.div_ceil(32768), 1],
        },
    )
}
pub(crate) fn software(g: &mut FrameGraph, dynamic_only: bool) -> Result<Software> {
    let surfaces: Vec<_> = g
        .ray_surfaces()
        .iter()
        .copied()
        .filter(|s| !dynamic_only || s.dynamic)
        .collect();
    let count = surfaces
        .iter()
        .try_fold(0u32, |n, s| n.checked_add(s.geometry.count))
        .context("ray primitive count overflow")?;
    if count == 0 {
        return Ok(Software {
            triangles: g.input("Empty ray triangles", vec![]),
            nodes: g.input("Empty ray nodes", vec![]),
            count,
        });
    }
    let (triangles_name, nodes_name) = if dynamic_only {
        ("Deformed ray triangles", "Deformed shadow BVH")
    } else {
        ("Scene ray triangles", "Scene ray BVH")
    };
    let triangles = gather(g, &surfaces, count, triangles_name);
    let leaves = count
        .div_ceil(8)
        .checked_next_power_of_two()
        .context("ray BVH exceeds capacity")?;
    let nodes = g.scratch_buffer(nodes_name, 0, (2 * leaves as usize - 1) * 32);
    let height = leaves.ilog2();
    for depth in (0..=height).rev() {
        let width = 1u32 << depth;
        dispatch(
            g,
            if depth == height {
                "Bound deformed triangles"
            } else {
                "Refit ray BVH level"
            },
            include_bytes!(concat!(env!("OUT_DIR"), "/ray_refit.comp.spv")),
            vec![
                (triangles, Access::ComputeRead),
                (
                    nodes,
                    if depth == height {
                        // The leaf branch initializes bounds directly from the triangles.
                        Access::ComputeWriteThenRead
                    } else {
                        Access::ComputeReadWrite
                    },
                ),
            ],
            bytemuck::bytes_of(&[depth, height, count]).to_vec(),
            width,
        );
    }
    Ok(Software {
        triangles,
        nodes,
        count,
    })
}

fn gather(g: &mut FrameGraph, surfaces: &[Surface], count: u32, name: &str) -> Resource {
    let triangles = g.scratch_buffer(name, 0, count as usize * 128);
    let non_empty = surfaces.iter().filter(|s| s.geometry.count > 0).count();
    let split = non_empty > 1;
    let mut empty_attributes = None;
    let mut first = 0;
    for source in surfaces {
        let s = source.geometry;
        if s.count == 0 {
            continue;
        }
        let attributes = source.surface_attributes.unwrap_or_else(|| {
            *empty_attributes
                .get_or_insert_with(|| g.input("Absent ray surface attributes", vec![0; 16]))
        });
        let mut push = Vec::new(); // Four descriptor indices precede the matrix.
        push.extend(bytemuck::bytes_of(&s.model.to_cols_array()));
        push.extend(bytemuck::bytes_of(&source.color));
        push.extend(bytemuck::bytes_of(&[
            first,
            s.count,
            source.material_slot,
            s.vertex_offset,
            u32::from(source.surface_attributes.is_some()),
            u32::from_le_bytes([source.tint[0], source.tint[1], source.tint[2], 255]),
        ]));
        let pass = dispatch(
            g,
            "Gather shared ray triangles",
            include_bytes!(concat!(env!("OUT_DIR"), "/ray_gather.comp.spv")),
            vec![
                (s.vertices, Access::ComputeRead),
                (s.faces, Access::ComputeRead),
                (
                    triangles,
                    if split || first == 0 {
                        Access::ComputeWrite
                    } else {
                        Access::ComputeReadWrite
                    },
                ),
                (attributes, Access::ComputeRead),
            ],
            push,
            s.count,
        );
        if split {
            let start = first as usize * 128;
            let end = (first + s.count) as usize * 128;
            g.buffer_ranges(pass, triangles, vec![(start..end, Access::ComputeWrite)])
                .expect("disjoint ray triangle gather byte ranges");
        }
        first += s.count;
    }
    triangles
}

pub(crate) enum RayHits {
    /// Keep the native instance and primitive IDs for geometry lookup.
    InstanceGeometry,
    IndexedTriangles,
}

type PackedIndexCache = std::collections::HashMap<(usize, u32), (std::sync::Weak<[u8]>, Arc<[u8]>)>;

static RESIDENT_RAY_INDICES: std::sync::LazyLock<std::sync::Mutex<PackedIndexCache>> =
    std::sync::LazyLock::new(Default::default);

fn packed_resident_indices(faces_bytes: &Arc<[u8]>, count: u32) -> Option<Arc<[u8]>> {
    let needed = (count as usize).checked_mul(16)?;
    if faces_bytes.len() < needed {
        return None;
    }
    let key = (faces_bytes.as_ptr() as usize, count);
    let weak = Arc::downgrade(faces_bytes);
    {
        let cache = RESIDENT_RAY_INDICES.lock().unwrap();
        if let Some((w, packed)) = cache.get(&key)
            && w.ptr_eq(&weak)
        {
            return Some(packed.clone());
        }
    }
    let mut out = Vec::with_capacity(count as usize * 12);
    for tri in faces_bytes[..needed].chunks_exact(16) {
        out.extend_from_slice(&tri[..12]);
    }
    let packed: Arc<[u8]> = out.into();
    let mut cache = RESIDENT_RAY_INDICES.lock().unwrap();
    cache.retain(|_, (w, _)| w.strong_count() > 0);
    cache.insert(key, (weak, packed.clone()));
    Some(packed)
}

pub(crate) fn native_scene(
    g: &mut FrameGraph,
    surfaces: &[Surface],
    cluster: Option<Resource>,
    hits: RayHits,
) -> Result<(Resource, Vec<Resource>, u32)> {
    native_scene_masked(g, surfaces, &[], &[], cluster, hits)
}

/// Build a single TLAS/PTLAS supporting optional per-surface 8-bit visibility masks and extra
/// occlusion-only proxy instances placed after the visual + cluster-shadow range so visual
/// `InstanceIndex()` and `rayRegularCount()` remain unchanged.
pub(crate) fn native_scene_masked(
    g: &mut FrameGraph,
    surfaces: &[Surface],
    masks: &[u8],
    extra_occluders: &[Surface],
    cluster: Option<Resource>,
    hits: RayHits,
) -> Result<(Resource, Vec<Resource>, u32)> {
    let mut meshes = std::collections::BTreeSet::new();
    let mut instances = Vec::new();
    let mut pending_builds = Vec::new();
    let mut first = 0u32;
    let dynamic_clusters = if g.accel.ray_caps.clusters && cluster.is_some() {
        templates::build_dynamic_cluster_batch(g, surfaces)?
    } else {
        None
    };
    if let Some(batch) = &dynamic_clusters {
        meshes.insert(batch.cblas);
    }
    for (surf_idx, source) in surfaces.iter().enumerate() {
        let surface = source.geometry;
        let (blas, blas_index) = if let Some(batch) = &dynamic_clusters
            && let Some(bottom_idx) = batch.surface_to_bottom[surf_idx]
        {
            (batch.cblas, bottom_idx)
        } else {
            let key = (
                surface.vertices,
                surface.vertex_offset,
                surface.faces,
                source.topology,
                surface.count,
            );
            let blas = if let Some(&blas) = g.accel.ray_meshes.get(&key) {
                blas
            } else {
                let Storage::Buffer { bytes, .. } = g.resources[surface.vertices.0].1 else {
                    anyhow::bail!("ray surface needs vertex buffer")
                };
                let idx_key = (surface.faces, surface.count);
                let indices = if let Some(&cached) = g.accel.ray_indices.get(&idx_key) {
                    cached
                } else {
                    let resident_faces = g
                        .is_resident_input(surface.faces)
                        .then(|| match &g.resources[surface.faces.0].1 {
                            Storage::Buffer {
                                initial: Some(raw), ..
                            } => packed_resident_indices(raw, surface.count),
                            _ => None,
                        })
                        .flatten();
                    let indices = if let Some(packed_bytes) = resident_faces {
                        g.resident_input("Packed native ray indices", packed_bytes)
                    } else {
                        let indices =
                            buffer(g, "Packed native ray indices", surface.count as usize * 12);
                        dispatch(
                            g,
                            "Pack native ray indices",
                            include_bytes!(concat!(env!("OUT_DIR"), "/ray_indices.comp.spv")),
                            vec![
                                (surface.faces, Access::ComputeRead),
                                (indices, Access::ComputeWrite),
                            ],
                            surface.count.to_ne_bytes().to_vec(),
                            surface.count,
                        );
                        indices
                    };
                    g.accel.ray_indices.insert(idx_key, indices);
                    indices
                };
                let vertex_count = if surface.vertex_count != 0 {
                    surface.vertex_count
                } else {
                    u32::try_from(bytes / 32)?.saturating_sub(surface.vertex_offset)
                };
                let blas = g.resource(
                    "Mesh BLAS",
                    Storage::Acceleration(AccelerationShape::Triangles {
                        count: surface.count,
                        vertices: vertex_count,
                    }),
                );
                if let Some(owner) = source.owner {
                    g.set_scratch_owner(blas, owner);
                }
                pending_builds.push(crate::rdg::BlasBuild {
                    vertices: surface.vertices,
                    vertex_offset: u64::from(surface.vertex_offset) * 32,
                    indices,
                    topology: source.topology,
                    output: blas,
                });
                g.accel.ray_meshes.insert(key, blas);
                blas
            };
            meshes.insert(blas);
            (blas, 0u32)
        };
        let transform = surface.model.transpose().to_cols_array()[..12].try_into()?;
        let first_triangle = match hits {
            RayHits::InstanceGeometry => 0,
            RayHits::IndexedTriangles => {
                ensure!(
                    first <= 0x00ff_ffff,
                    "ray hit table exceeds 24-bit instance custom index"
                );
                let base = first;
                first = first
                    .checked_add(surface.count)
                    .context("ray hit table overflow")?;
                base
            }
        };
        let mut inst = RayInstance::new(blas, transform, first_triangle);
        inst.blas_index = blas_index;
        inst.mask = masks.get(surf_idx).copied().unwrap_or(0xff);
        if source.dynamic {
            inst.partition = RayInstance::GLOBAL_PARTITION;
        }
        instances.push(inst);
    }
    let mut blases: Vec<_> = meshes.iter().copied().collect();
    if let Some(blas) = cluster {
        let mut inst = RayInstance::new(
            blas,
            Mat4::IDENTITY.transpose().to_cols_array()[..12].try_into()?,
            0,
        );
        inst.mask = 0x03;
        inst.partition = RayInstance::GLOBAL_PARTITION;
        instances.push(inst);
        blases.push(blas);
    }
    for source in extra_occluders {
        let surface = source.geometry;
        let key = (
            surface.vertices,
            surface.vertex_offset,
            surface.faces,
            source.topology,
            surface.count,
        );
        let blas = if let Some(&blas) = g.accel.ray_meshes.get(&key) {
            blas
        } else {
            let Storage::Buffer { bytes, .. } = g.resources[surface.vertices.0].1 else {
                anyhow::bail!("ray surface needs vertex buffer")
            };
            let idx_key = (surface.faces, surface.count);
            let indices = if let Some(&cached) = g.accel.ray_indices.get(&idx_key) {
                cached
            } else {
                let resident_faces = g
                    .is_resident_input(surface.faces)
                    .then(|| match &g.resources[surface.faces.0].1 {
                        Storage::Buffer {
                            initial: Some(raw), ..
                        } => packed_resident_indices(raw, surface.count),
                        _ => None,
                    })
                    .flatten();
                let indices = if let Some(packed_bytes) = resident_faces {
                    g.resident_input("Packed native ray indices", packed_bytes)
                } else {
                    let indices =
                        buffer(g, "Packed native ray indices", surface.count as usize * 12);
                    dispatch(
                        g,
                        "Pack native ray indices",
                        include_bytes!(concat!(env!("OUT_DIR"), "/ray_indices.comp.spv")),
                        vec![
                            (surface.faces, Access::ComputeRead),
                            (indices, Access::ComputeWrite),
                        ],
                        surface.count.to_ne_bytes().to_vec(),
                        surface.count,
                    );
                    indices
                };
                g.accel.ray_indices.insert(idx_key, indices);
                indices
            };
            let vertex_count = if surface.vertex_count != 0 {
                surface.vertex_count
            } else {
                u32::try_from(bytes / 32)?.saturating_sub(surface.vertex_offset)
            };
            let blas = g.resource(
                "Mesh BLAS",
                Storage::Acceleration(AccelerationShape::Triangles {
                    count: surface.count,
                    vertices: vertex_count,
                }),
            );
            if let Some(owner) = source.owner {
                g.set_scratch_owner(blas, owner);
            }
            pending_builds.push(crate::rdg::BlasBuild {
                vertices: surface.vertices,
                vertex_offset: u64::from(surface.vertex_offset) * 32,
                indices,
                topology: source.topology,
                output: blas,
            });
            g.accel.ray_meshes.insert(key, blas);
            blas
        };
        if meshes.insert(blas) {
            blases.push(blas);
        }
        let transform = surface.model.transpose().to_cols_array()[..12].try_into()?;
        let mut inst = RayInstance::new(blas, transform, 0);
        inst.mask = 0x02;
        if source.dynamic {
            inst.partition = RayInstance::GLOBAL_PARTITION;
        }
        instances.push(inst);
    }
    if !pending_builds.is_empty() {
        g.pass(
            "Build triangle BLAS",
            Op::BuildBlas {
                builds: pending_builds,
            },
        );
    }
    ensure!(!instances.is_empty(), "native rays require geometry");
    let inst_count = u32::try_from(instances.len())?;
    let static_count = instances
        .iter()
        .filter(|i| i.partition != RayInstance::GLOBAL_PARTITION)
        .count() as u32;
    let global_count = inst_count - static_count;
    // PTLAS pays an extra partition-indirection level per ray and shines when a scene has
    // thousands of static instances partitioned spatially (with a smaller dynamic global set).
    let use_ptlas =
        g.accel.ray_caps.partitioned_tlas && static_count >= 2048 && static_count > global_count;
    let tlas_shape = if use_ptlas {
        const GRID: u32 = 8;
        const PARTITIONS: u32 = GRID * GRID;
        let mut counts = [0u32; PARTITIONS as usize];
        for inst in &mut instances {
            if inst.partition != RayInstance::GLOBAL_PARTITION {
                let cx = ((inst.transform[3] / 64.0).floor() as i32).rem_euclid(GRID as i32) as u32;
                let cz =
                    ((inst.transform[11] / 64.0).floor() as i32).rem_euclid(GRID as i32) as u32;
                let part = cx * GRID + cz;
                inst.partition = part;
                counts[part as usize] += 1;
            }
        }
        let max_part = counts.into_iter().max().unwrap_or(1);
        let cap = inst_count.next_power_of_two().max(64);
        let static_cap = max_part.next_power_of_two().max(32).min(cap);
        let global_needed = global_count.saturating_add(cap - inst_count);
        let global_cap = global_needed.next_power_of_two().max(32).min(cap);
        AccelerationShape::PartitionedInstances {
            count: cap,
            partitions: PARTITIONS,
            max_per_partition: static_cap,
            max_global: global_cap,
        }
    } else {
        AccelerationShape::Instances { count: inst_count }
    };
    let tlas = g.resource("Scene TLAS", Storage::Acceleration(tlas_shape));
    g.pass(
        "Build scene TLAS",
        Op::BuildTlas {
            instances,
            output: tlas,
        },
    );
    Ok((tlas, blases, first))
}

/// The index stream used by mesh draws contains an extra outline word per triangle.
/// Keep the shared vertex buffer intact, adapting only these indices for native BLAS.
pub(crate) fn hardware(g: &mut FrameGraph, s: &Snapshot, view: u32) -> Result<Resource> {
    let surfaces: Vec<_> = g
        .ray_surfaces()
        .iter()
        .copied()
        .filter(|s| s.geometry.count > 0)
        .collect();
    let (tlas, blases, first) = native_scene(g, &surfaces, None, RayHits::IndexedTriangles)?;
    let triangles = gather(g, &surfaces, first, "Hardware inspection triangles");
    let mut camera = bytemuck::bytes_of(&s.view_projection().inverse().to_cols_array()).to_vec();
    camera.extend(bytemuck::bytes_of(&s.camera.eye().extend(1.).to_array()));
    camera.extend(bytemuck::bytes_of(&[view, 0, 0, 0]));
    let camera = g.input("Ray camera and view mode", camera);
    let color = buffer(
        g,
        "Ray-traced BGRA pixels",
        g.extent[0] as usize * g.extent[1] as usize * 4,
    );
    let extent = g.extent;
    g.pass(
        "Trace primary, shadow and reflection rays",
        Op::TraceRays {
            extent,
            program: Dispatch {
                shader: Shader::RayTracing(
                    include_bytes!(concat!(env!("OUT_DIR"), "/ray_preview.rgen.spv")),
                    include_bytes!(concat!(env!("OUT_DIR"), "/ray_preview.rmiss.spv")),
                    include_bytes!(concat!(env!("OUT_DIR"), "/ray_preview.rchit.spv")),
                ),
                bindings: vec![
                    (triangles, Access::RayRead),
                    (camera, Access::RayRead),
                    (color, Access::RayWrite),
                ],
                push: vec![0; 4],
            },
            tlas,
            blases,
        },
    );
    Ok(color)
}

pub(crate) const VIEW: &str = "lab.rays.view";
pub(crate) fn view(s: &Snapshot) -> Option<&str> {
    s.scene
        .setting(VIEW)?
        .as_str()
        .filter(|&v| matches!(v, "hardware" | "software" | "normals" | "distance"))
}
pub(crate) fn inspect(g: &mut FrameGraph, s: &Snapshot, mode: &str) -> Result<Resource> {
    if mode != "software" {
        return hardware(
            g,
            s,
            match mode {
                "normals" => 1,
                "distance" => 2,
                _ => 4,
            },
        );
    }
    let scene = software(g, false)?;
    let [w, h] = g.extent;
    let output = buffer(g, "Software ray inspection", w as usize * h as usize * 4);
    let mut params = s.view_projection().inverse().to_cols_array().to_vec();
    params.extend(s.camera.eye().extend(1.).to_array());
    let cam = g.input("Inspection camera", bytemuck::cast_slice(&params).to_vec());
    dispatch(
        g,
        "Trace software inspection rays",
        include_bytes!(concat!(env!("OUT_DIR"), "/ray_inspect.comp.spv")),
        vec![
            (scene.nodes, Access::ComputeRead),
            (scene.triangles, Access::ComputeRead),
            (cam, Access::ComputeRead),
            (output, Access::ComputeWrite),
        ],
        bytemuck::bytes_of(&[w, h]).to_vec(),
        w.checked_mul(h).context("inspection extent overflow")?,
    );
    Ok(output)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RayShadowHints {
    pub indirect: bool,
    pub scene_lights: bool,
    pub pipeline_rays: bool,
}

#[derive(Default)]
pub(crate) struct AccelerationFrame {
    /// Final posed triangle inputs, in draw order, before optional acceleration builds.
    ray_surfaces: Vec<Surface>,
    /// Shared packed `[u32; 3]` ray index buffers within a frame keyed by `(faces_resource, tri_count)`.
    ray_indices: std::collections::BTreeMap<(Resource, u32), Resource>,
    /// Visual and occlusion TLAS may reference the same BLAS within a frame.
    ray_meshes: std::collections::BTreeMap<(Resource, u32, Resource, Resource, u32), Resource>,
    pub(crate) ray_caps: crate::rhi::RayCapabilities,
    pub(crate) request_ray_proxies: bool,
    pub(crate) ray_shadow_hints: Option<RayShadowHints>,
    pub(crate) cluster_shadow: Option<ClusterShadow>,
}

impl FrameGraph {
    /// Posed ray inputs in draw order, including any explicitly published occlusion proxies.
    pub fn ray_surfaces(&self) -> &[Surface] {
        &self.accel.ray_surfaces
    }

    pub(crate) fn publish_ray_surface(&mut self, surface: Surface) {
        self.accel.ray_surfaces.push(surface);
    }
}
