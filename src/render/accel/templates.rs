//! Native `vk_animated_clusters` dynamic cluster template partitioning and GPU instantiation.
//! Partitions dynamic triangle meshes into contiguous ≤ 64v / ≤ 64t clusters (preserving original
//! triangle indices so `global_tri = GetClusterID() + PrimitiveIndex()`), builds immutable
//! `TriangleClusterTemplates`, and instantiates all dynamic surfaces into one Multi-CBLAS batch.
use crate::{
    rdg::{
        AccelerationShape, Access, AddressEntry, ClusterBuildOptions, Dispatch, Op, PassPhase,
        Resource, Shader, Storage,
    },
    render::{FrameGraph, accel::Surface},
};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex, Weak},
};

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct ClusterDesc {
    first_tri: u32,
    tri_count: u32,
    vert_count: u32,
    remap_offset: u32,
    idx_word_offset: u32,
    pad: [u32; 3],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct InstJob {
    surface_index: u32,
    template_index: u32,
    dst_vertex_offset: u32,
    pad: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct BottomDesc {
    first_cluster: u32,
    cluster_count: u32,
    pad: [u32; 2],
}

pub(crate) struct MeshClusters {
    clusters: Vec<ClusterDesc>,
    local_indices: Vec<u32>,
    vertex_remap: Vec<u32>,
    total_triangles: u32,
    total_vertices: u32,
}

type ClusterCacheMap = HashMap<(usize, u32), (Weak<[u8]>, Arc<MeshClusters>)>;

static MESH_CLUSTER_CACHE: LazyLock<Mutex<ClusterCacheMap>> = LazyLock::new(Default::default);

/// Greedily partition contiguous triangles into clusters of ≤ 64 triangles and ≤ 64 unique vertices.
/// Original triangle order is preserved so `first_tri + PrimitiveIndex()` equals the source face index.
fn partition_mesh(faces_bytes: &[u8], tri_count: u32) -> Option<MeshClusters> {
    let needed = (tri_count as usize).checked_mul(16)?;
    if faces_bytes.len() < needed || tri_count == 0 {
        return None;
    }
    let mut clusters = Vec::new();
    let mut local_indices = Vec::new();
    let mut vertex_remap = Vec::new();

    let mut cur_verts: Vec<u32> = Vec::with_capacity(64);
    let mut cur_tris: Vec<[u8; 3]> = Vec::with_capacity(64);
    let mut first_tri = 0u32;

    let flush = |clusters: &mut Vec<ClusterDesc>,
                 local_indices: &mut Vec<u32>,
                 vertex_remap: &mut Vec<u32>,
                 cur_verts: &mut Vec<u32>,
                 cur_tris: &mut Vec<[u8; 3]>,
                 first_tri: u32| {
        if cur_tris.is_empty() {
            return;
        }
        let remap_offset = vertex_remap.len() as u32;
        vertex_remap.extend_from_slice(cur_verts);
        let idx_word_offset = local_indices.len() as u32;
        let mut word = 0u32;
        let mut shift = 0u32;
        for tri in cur_tris.iter() {
            for &idx in tri {
                word |= u32::from(idx) << shift;
                shift += 8;
                if shift == 32 {
                    local_indices.push(word);
                    word = 0;
                    shift = 0;
                }
            }
        }
        if shift != 0 {
            local_indices.push(word);
        }
        clusters.push(ClusterDesc {
            first_tri,
            tri_count: cur_tris.len() as u32,
            vert_count: cur_verts.len() as u32,
            remap_offset,
            idx_word_offset,
            pad: [0; 3],
        });
        cur_verts.clear();
        cur_tris.clear();
    };

    for t in 0..tri_count {
        let base = t as usize * 16;
        let tri = [
            u32::from_le_bytes(faces_bytes[base..base + 4].try_into().unwrap()),
            u32::from_le_bytes(faces_bytes[base + 4..base + 8].try_into().unwrap()),
            u32::from_le_bytes(faces_bytes[base + 8..base + 12].try_into().unwrap()),
        ];
        let mut new_verts = 0usize;
        for (i, &v) in tri.iter().enumerate() {
            let dup_in_tri = tri[..i].contains(&v);
            if !dup_in_tri && !cur_verts.contains(&v) {
                new_verts += 1;
            }
        }
        if !cur_tris.is_empty() && (cur_tris.len() == 64 || cur_verts.len() + new_verts > 64) {
            flush(
                &mut clusters,
                &mut local_indices,
                &mut vertex_remap,
                &mut cur_verts,
                &mut cur_tris,
                first_tri,
            );
            first_tri = t;
        }
        let mut local = [0u8; 3];
        for (k, &v) in tri.iter().enumerate() {
            let pos = if let Some(p) = cur_verts.iter().position(|&x| x == v) {
                p
            } else {
                let p = cur_verts.len();
                cur_verts.push(v);
                p
            };
            local[k] = pos as u8;
        }
        cur_tris.push(local);
    }
    flush(
        &mut clusters,
        &mut local_indices,
        &mut vertex_remap,
        &mut cur_verts,
        &mut cur_tris,
        first_tri,
    );
    let total_vertices = vertex_remap.len() as u32;
    Some(MeshClusters {
        clusters,
        local_indices,
        vertex_remap,
        total_triangles: tri_count,
        total_vertices,
    })
}

fn cached_mesh_clusters(faces_bytes: &Arc<[u8]>, tri_count: u32) -> Option<Arc<MeshClusters>> {
    let key = (faces_bytes.as_ptr() as usize, tri_count);
    let weak = Arc::downgrade(faces_bytes);
    {
        let cache = MESH_CLUSTER_CACHE.lock().unwrap();
        if let Some((w, packed)) = cache.get(&key)
            && w.ptr_eq(&weak)
        {
            return Some(packed.clone());
        }
    }
    let built = Arc::new(partition_mesh(faces_bytes, tri_count)?);
    let mut cache = MESH_CLUSTER_CACHE.lock().unwrap();
    cache.retain(|_, (w, _)| w.strong_count() > 0);
    cache.insert(key, (weak, built.clone()));
    Some(built)
}

pub(crate) struct DynamicClusterBatch {
    /// Multi-CBLAS resource containing `surface_to_bottom.len()` bottom-level structures.
    pub cblas: Resource,
    /// Maps each original index in `surfaces` to `Some(blas_index)` if handled by this batch.
    pub surface_to_bottom: Vec<Option<u32>>,
}

/// Round `n` up to a coarse geometric step (at most +25% headroom) so small per-frame changes
/// in visible dynamic surface counts never trigger acceleration-structure reallocation churn.
fn bucket_cap(n: u32, floor: u32) -> u32 {
    let v = n.max(floor);
    let step = (v.checked_next_power_of_two().unwrap_or(v) >> 2).max(floor);
    v.checked_next_multiple_of(step).unwrap_or(v)
}

/// Build `TriangleClusterTemplates` + `INSTANTIATE_TRIANGLE_CLUSTER` + Multi-`ClusterBottom`
/// for all GPU-deformed dynamic meshes in `surfaces`, collapsing hundreds of per-part dynamic
/// BLASes into 3 RDG resources and 2 indirect hardware cluster passes. Rigid moving meshes keep
/// their shared immutable `StaticBlas`.
pub(crate) fn build_dynamic_cluster_batch(
    g: &mut FrameGraph,
    surfaces: &[Surface],
) -> Result<Option<DynamicClusterBatch>> {
    let mut surface_to_bottom = vec![None; surfaces.len()];
    let mut unique_map: HashMap<(usize, u32), (u32, Arc<MeshClusters>)> = HashMap::new();
    let mut all_descs: Vec<ClusterDesc> = Vec::new();
    let mut all_indices: Vec<u32> = Vec::new();
    let mut all_remap: Vec<u32> = Vec::new();
    let mut template_total_tris = 0u32;
    let mut template_total_verts = 0u32;

    let mut inst_jobs: Vec<InstJob> = Vec::new();
    let mut bottom_descs: Vec<BottomDesc> = Vec::new();
    let mut surface_vertex_entries: Vec<AddressEntry> = Vec::new();
    let mut inst_total_verts = 0u32;
    let mut inst_total_tris = 0u32;
    let mut max_per_bottom = 0u32;

    for (surf_idx, source) in surfaces.iter().enumerate() {
        if !source.dynamic
            || source.geometry.count == 0
            || g.is_resident_input(source.geometry.vertices)
        {
            continue;
        }
        let faces_raw = match &g.resources[source.geometry.faces.0].1 {
            Storage::Buffer {
                initial: Some(raw), ..
            } => raw.clone(),
            _ => continue,
        };
        let Some(mc) = cached_mesh_clusters(&faces_raw, source.geometry.count) else {
            continue;
        };
        let key = (faces_raw.as_ptr() as usize, source.geometry.count);
        let topo_first_cluster = if let Some(&(first, _)) = unique_map.get(&key) {
            first
        } else {
            let first = all_descs.len() as u32;
            let remap_base = all_remap.len() as u32;
            let idx_base = all_indices.len() as u32;
            for d in &mc.clusters {
                all_descs.push(ClusterDesc {
                    remap_offset: d.remap_offset + remap_base,
                    idx_word_offset: d.idx_word_offset + idx_base,
                    ..*d
                });
            }
            all_remap.extend_from_slice(&mc.vertex_remap);
            all_indices.extend_from_slice(&mc.local_indices);
            template_total_tris = template_total_tris
                .checked_add(mc.total_triangles)
                .ok_or_else(|| anyhow::anyhow!("dynamic template triangle overflow"))?;
            template_total_verts = template_total_verts
                .checked_add(mc.total_vertices)
                .ok_or_else(|| anyhow::anyhow!("dynamic template vertex overflow"))?;
            unique_map.insert(key, (first, mc.clone()));
            first
        };

        let bottom_idx = bottom_descs.len() as u32;
        let first_inst_cluster = inst_jobs.len() as u32;
        let cluster_count = mc.clusters.len() as u32;
        for (local_c, d) in mc.clusters.iter().enumerate() {
            inst_jobs.push(InstJob {
                surface_index: bottom_idx,
                template_index: topo_first_cluster + local_c as u32,
                dst_vertex_offset: inst_total_verts,
                pad: 0,
            });
            inst_total_verts = inst_total_verts
                .checked_add(d.vert_count)
                .ok_or_else(|| anyhow::anyhow!("dynamic cluster vertex overflow"))?;
            inst_total_tris = inst_total_tris
                .checked_add(d.tri_count)
                .ok_or_else(|| anyhow::anyhow!("dynamic cluster triangle overflow"))?;
        }
        bottom_descs.push(BottomDesc {
            first_cluster: first_inst_cluster,
            cluster_count,
            pad: [0; 2],
        });
        max_per_bottom = max_per_bottom.max(cluster_count);
        surface_vertex_entries.push(source.geometry.vertex_address());
        surface_to_bottom[surf_idx] = Some(bottom_idx);
    }

    if bottom_descs.is_empty() {
        return Ok(None);
    }

    let template_count = all_descs.len() as u32;
    let inst_count = inst_jobs.len() as u32;
    let bottom_count = bottom_descs.len() as u32;
    let tpl_cap = bucket_cap(template_count, 64);
    let tpl_v_cap = bucket_cap(template_total_verts, 4096);
    let tpl_t_cap = bucket_cap(template_total_tris, 4096);
    let inst_cap = bucket_cap(inst_count, 256);
    let inst_v_cap = bucket_cap(inst_total_verts, 16384);
    let inst_t_cap = bucket_cap(inst_total_tris, 16384);
    let bottom_cap = bucket_cap(bottom_count, 64);
    let max_per_bottom_cap = bucket_cap(max_per_bottom, 64).min(inst_cap);
    ensure!(
        u64::from(inst_v_cap) * 12 <= u64::from(u32::MAX),
        "dynamic instantiated cluster vertices exceed address range"
    );

    let descs_buf = g.input(
        "Dynamic cluster template descs",
        bytemuck::cast_slice(&all_descs).to_vec(),
    );
    let mut indices_bytes = bytemuck::cast_slice(&all_indices).to_vec();
    let min_indices_bytes = (tpl_t_cap as usize * 3).next_multiple_of(4);
    if indices_bytes.len() < min_indices_bytes {
        indices_bytes.resize(min_indices_bytes, 0);
    }
    let indices_buf = g.input("Dynamic cluster template indices", indices_bytes);
    let remap_buf = g.input(
        "Dynamic cluster vertex remap",
        bytemuck::cast_slice(&all_remap).to_vec(),
    );
    let jobs_buf = g.input(
        "Dynamic cluster instantiate jobs",
        bytemuck::cast_slice(&inst_jobs).to_vec(),
    );
    let bottoms_buf = g.input(
        "Dynamic cluster bottom descs",
        bytemuck::cast_slice(&bottom_descs).to_vec(),
    );
    let tpl_count_buf = g.input(
        "Dynamic cluster template count",
        template_count.to_ne_bytes().to_vec(),
    );
    let inst_count_buf = g.input(
        "Dynamic cluster instantiate count",
        inst_count.to_ne_bytes().to_vec(),
    );
    let bottom_count_buf = g.input(
        "Dynamic cluster bottom count",
        bottom_count.to_ne_bytes().to_vec(),
    );
    for buf in [
        descs_buf,
        indices_buf,
        remap_buf,
        jobs_buf,
        bottoms_buf,
        tpl_count_buf,
        inst_count_buf,
        bottom_count_buf,
    ] {
        g.prefer_local_buffer(buf);
    }

    // Phase 1: Emit and build immutable TriangleClusterTemplates (implicit destinations).
    let tpl_ptr = g.build_addresses(vec![indices_buf]);
    let tpl_records = crate::render::accel::buffer(
        g,
        "Dynamic cluster template build records",
        tpl_cap as usize * 72,
    );
    let tpl_addresses = crate::render::accel::buffer(
        g,
        "Dynamic cluster template addresses",
        tpl_cap as usize * 8,
    );
    let tpl_dummy_verts = g.input("Dynamic template vertex placeholder", vec![0u8; 16]);
    g.prefer_local_buffer(tpl_dummy_verts);
    let templates = g.resource(
        "Dynamic triangle cluster templates",
        Storage::Acceleration(AccelerationShape::TriangleClusterTemplates {
            count: tpl_cap,
            vertices: tpl_v_cap,
            triangles: tpl_t_cap,
            position_truncate_bits: 8,
            implicit: true,
        }),
    );
    g.pass_in(
        PassPhase::Lighting,
        "Prepare dynamic cluster templates",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(crate::render::spirv!("skinned_templates.comp")),
                bindings: vec![
                    (descs_buf, Access::ComputeRead),
                    (tpl_ptr, Access::ComputeRead),
                    (tpl_records, Access::ComputeWrite),
                ],
                push: template_count.to_ne_bytes().to_vec(),
            },
            groups: [template_count.div_ceil(64), 1, 1],
        },
    );
    g.pass(
        "Build dynamic cluster templates",
        Op::BuildClusters {
            records: tpl_records,
            count: tpl_count_buf,
            vertices: tpl_dummy_verts,
            indices: indices_buf,
            addresses: tpl_addresses,
            output: templates,
            implicit: true,
        },
    );

    // Phase 2: Gather deformed skinned vertices and emit INSTANTIATE_TRIANGLE_CLUSTER + Multi-CBLAS records.
    let surface_vertex_ptrs = g.address_slice_table(surface_vertex_entries);
    let inst_vertices = crate::render::accel::buffer(
        g,
        "Instantiated dynamic cluster vertices",
        inst_v_cap as usize * 12,
    );
    let inst_records = crate::render::accel::buffer(
        g,
        "Dynamic cluster instantiate records",
        inst_cap as usize * 32,
    );
    let inst_addresses = crate::render::accel::buffer(
        g,
        "Instantiated dynamic cluster addresses",
        inst_cap as usize * 8,
    );
    let bottom_records = crate::render::accel::buffer(
        g,
        "Dynamic cluster bottom records",
        bottom_cap as usize * 16,
    );
    let build_ptr = g.build_addresses(vec![inst_vertices, inst_addresses]);

    let dispatch_threads = inst_count.max(bottom_count);
    g.pass_in(
        PassPhase::Lighting,
        "Pose and prepare dynamic cluster instantiations",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(crate::render::spirv!("skinned_instantiate.comp")),
                bindings: vec![
                    (descs_buf, Access::ComputeRead),
                    (remap_buf, Access::ComputeRead),
                    (jobs_buf, Access::ComputeRead),
                    (bottoms_buf, Access::ComputeRead),
                    (surface_vertex_ptrs, Access::ComputeRead),
                    (tpl_addresses, Access::ComputeRead),
                    (build_ptr, Access::ComputeRead),
                    (inst_vertices, Access::ComputeWrite),
                    (inst_records, Access::ComputeWrite),
                    (bottom_records, Access::ComputeWrite),
                ],
                push: bytemuck::bytes_of(&[inst_count, bottom_count]).to_vec(),
            },
            groups: [dispatch_threads.div_ceil(64), 1, 1],
        },
    );

    let instantiated = g.resource(
        "Instantiated dynamic CLAS",
        Storage::Acceleration(AccelerationShape::InstantiatedClusters {
            count: inst_cap,
            vertices: inst_v_cap,
            triangles: inst_t_cap,
            options: ClusterBuildOptions {
                position_truncate_bits: 8,
                implicit: true,
                fast_build: true,
            },
        }),
    );
    g.pass(
        "Instantiate dynamic triangle CLAS",
        Op::InstantiateClusters {
            records: inst_records,
            count: inst_count_buf,
            vertices: inst_vertices,
            templates,
            addresses: inst_addresses,
            output: instantiated,
            implicit: true,
        },
    );

    let cblas = g.resource(
        "Dynamic skinned Cluster BLAS",
        Storage::Acceleration(AccelerationShape::multi_cluster_bottom(
            inst_cap,
            bottom_cap,
            max_per_bottom_cap,
            false,
        )),
    );
    g.pass(
        "Build dynamic skinned Cluster BLAS",
        Op::BuildClusterBottom {
            record: bottom_records,
            count: Some(bottom_count_buf),
            addresses: inst_addresses,
            clusters: instantiated,
            extra_clusters: None,
            output: cblas,
        },
    );

    Ok(Some(DynamicClusterBatch {
        cblas,
        surface_to_bottom,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_mesh_preserves_contiguous_triangle_order_and_cluster_limits() {
        // Build a 140-triangle strip (exceeds both 64-tri and 64-vertex single-cluster limits).
        let tri_count = 140u32;
        let mut faces = Vec::with_capacity(tri_count as usize * 16);
        for t in 0..tri_count {
            let v = [t, t + 1, t + 2, 0u32];
            for x in v {
                faces.extend_from_slice(&x.to_le_bytes());
            }
        }
        let mc = partition_mesh(&faces, tri_count).expect("valid mesh partition");
        assert_eq!(mc.total_triangles, tri_count);
        assert!(mc.clusters.len() >= 3);
        let mut cursor = 0u32;
        for c in &mc.clusters {
            assert_eq!(c.first_tri, cursor);
            assert!((1..=64).contains(&c.tri_count));
            assert!((3..=64).contains(&c.vert_count));
            cursor += c.tri_count;
        }
        assert_eq!(cursor, tri_count);
    }
}
