//! An eight-way spatial BVH whose leaves reference complete cluster groups.
//! Geometry bounds answer visibility queries; nested error spheres answer LOD queries.
use crate::{render::MeshAsset, scene::*};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use meshoptimizer_rs::clusterlod::{self as cl, cut};
use std::{collections::HashMap, sync::Arc};

pub(super) const NONE: u32 = u32::MAX;
pub(super) const GROUP_RESIDENT: u32 = 256;
mod shadow_roots;
mod voxels;

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Group {
    pub sphere: [f32; 4],
    pub error: f32,
    pub level: u32,
    pub first_cluster: u32,
    pub cluster_count: u32,
}
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Cluster {
    pub span: [u32; 4],
    pub sphere: [f32; 4],
    pub meta: [u32; 4],
}
#[derive(Copy, Clone, Pod, Zeroable, Default)]
#[repr(C)]
struct Node {
    geometry: [f32; 4],
    projection: [f32; 4],
    children: u32,
    first: u32,
    group: u32,
    max_error: f32,
}

#[derive(Clone)]
pub(super) struct Streams {
    pub tree: Arc<[u8]>,
    pub groups: Arc<[u8]>,
    pub clusters: Arc<[u8]>,
    pub vertices: Arc<[u8]>,
    pub indices: Arc<[u8]>,
    pub level_widths: Vec<u32>,
    pub shadow_elements: [u64; 2],
    pub count: u32,
    pub voxel_count: u32,
    pub brick_draws: u32,
    pub shadow_count: u32,
}
pub(super) struct Packed {
    pub proxy: std::sync::OnceLock<Arc<[u8]>>,
    pub shadow_roots: std::sync::OnceLock<ShadowRoots>,
    source_shadow: std::sync::OnceLock<Option<shadow_roots::SourceGeometry>>,
    pub shadow_detail: std::sync::OnceLock<super::gpu::proxy::Detail>,
    pub streams: Streams,
    pub paging: Option<Arc<super::paging::VirtualPaging>>,
    pub voxel_replacements: u32,
    pub bones: Option<Arc<[u8]>>,
    // Holding the source Arcs makes cache identity safe across scene edits.
    mesh: Arc<Mesh>,
    meshlets: Arc<Vec<Meshlet>>,
    dag: Arc<Vec<ClusterNode>>,
    plant: Option<Arc<PlantGeometry>>,
    mixed: bool,
}
#[derive(Default)]
pub(super) struct ShadowRoots {
    pub ids: Vec<u32>,
    /// Physical CLAS pages, vertices and triangles in the entire coarsest cut.
    pub cost: [u32; 3],
}
impl Streams {
    /// Radius about the prototype origin enclosing the same padded root sphere used by GPU culling.
    pub(super) fn root_reach(&self) -> f32 {
        self.tree.get(..16).map_or(f32::INFINITY, |src| {
            let sphere: [f32; 4] = bytemuck::pod_read_unaligned(src);
            Vec3::from_array([sphere[0], sphere[1], sphere[2]]).length() + sphere[3]
        })
    }

    pub(super) fn shadow_roots(&self) -> Result<ShadowRoots> {
        let clusters: &[Cluster] = bytemuck::try_cast_slice(&self.clusters)
            .map_err(|_| anyhow::anyhow!("invalid shadow cluster table"))?;
        let groups: &[Group] = bytemuck::try_cast_slice(&self.groups)
            .map_err(|_| anyhow::anyhow!("invalid shadow group table"))?;
        let logical = clusters
            .get(..self.count as usize)
            .context("invalid logical shadow cluster count")?;
        let mut root = vec![true; groups.len()];
        for c in logical {
            if c.meta[1] != NONE {
                *root
                    .get_mut(c.meta[1] as usize)
                    .context("invalid shadow refinement group")? = false;
            }
        }
        let mut result = ShadowRoots::default();
        for (i, c) in logical.iter().enumerate() {
            if !*root
                .get(c.meta[0] as usize)
                .context("invalid shadow owner group")?
            {
                continue;
            }
            result.ids.push(i as u32);
            let (start, len) = if c.meta[3] & 1 == 0 {
                (i, 1)
            } else {
                (c.span[2] as usize, c.span[1] as usize)
            };
            result.cost[0] = result.cost[0].saturating_add(len as u32);
            for page in clusters
                .get(start..start + len)
                .context("invalid shadow root page range")?
            {
                result.cost[1] = result.cost[1].saturating_add(page.span[1]);
                result.cost[2] = result.cost[2].saturating_add(page.span[3]);
            }
        }
        ensure!(
            logical.is_empty() || !result.ids.is_empty(),
            "shadow DAG has no root cut"
        );
        Ok(result)
    }
}
fn bytes<T: Pod>(v: &[T]) -> Arc<[u8]> {
    bytemuck::cast_slice(v).into()
}

fn append_vertex(words: &mut Vec<u32>, mesh: &Mesh, i: usize, weighted: bool) -> Result<()> {
    let p = mesh
        .positions
        .get(i)
        .context("cluster vertex out of range")?;
    let n = mesh.normals.get(i).copied().unwrap_or_default();
    let uv = mesh.uv.get(i).copied().unwrap_or_default();
    words.extend([p[0], p[1], p[2], uv[0], n[0], n[1], n[2], uv[1]].map(f32::to_bits));
    if weighted {
        words.extend(
            mesh.joints
                .get(i)
                .context("missing cluster joint indices")?
                .map(u32::from),
        );
        words.extend(
            mesh.weights
                .get(i)
                .context("missing cluster joint weights")?
                .map(f32::to_bits),
        );
    }
    Ok(())
}

/// Tight conservative wind displacement reach for one rest-pose vertex from its referenced bones.
fn vertex_bone_displacement(mesh: &Mesh, v: usize, p: Vec3, bones: &[PlantBone]) -> f32 {
    let (Some(joints), Some(weights)) = (mesh.joints.get(v), mesh.weights.get(v)) else {
        return 0.;
    };
    let mut disp = 0f32;
    for (&j, &w) in joints.iter().zip(weights) {
        if w == 0. {
            continue;
        }
        let mut d = 0f32;
        let mut next = Some(usize::from(j));
        while let Some(id) = next {
            let Some(&b) = bones.get(id) else {
                break;
            };
            // Max chord displacement of this bone at peak wind (wind = 2.0 -> |angle| <= 2*bend).
            d += 2. * b.bend.sin() * p.distance(Vec3::from(b.pivot));
            next = b.parent.map(usize::from);
        }
        disp = disp.max(d);
    }
    disp
}

/// Emit complete triangles in native 64-vertex, 64-triangle pages with tight per-cluster bone bounds.
fn pack_triangles(
    mesh: &Mesh,
    faces: &[u32],
    meta: [u32; 4],
    bones: Option<&[PlantBone]>,
    extra_padding: f32,
    indices: &mut Vec<u32>,
    packed: &mut Vec<Cluster>,
) -> Result<()> {
    let mut faces = faces.iter().peekable();
    while faces.peek().is_some() {
        let mut local = HashMap::<u32, u32>::new();
        let mut verts = vec![];
        let mut tris = vec![];
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        while let Some(&&t) = faces.peek() {
            let start = t as usize * 3;
            let ids = mesh
                .indices
                .get(start..start + 3)
                .context("cluster triangle out of range")?;
            if tris.len() == 64
                || local.len() + ids.iter().filter(|v| !local.contains_key(*v)).count() > 64
            {
                break;
            }
            let mut tri = 0;
            for (j, &v) in ids.iter().enumerate() {
                let p = Vec3::from(
                    *mesh
                        .positions
                        .get(v as usize)
                        .context("cluster vertex out of range")?,
                );
                let ix = *local.entry(v).or_insert_with(|| {
                    let pad = bones
                        .map_or(0., |b| vertex_bone_displacement(mesh, v as usize, p, b))
                        + extra_padding;
                    lo = lo.min(p - pad);
                    hi = hi.max(p + pad);
                    verts.push(v);
                    verts.len() as u32 - 1
                });
                tri |= ix << (8 * j);
            }
            tris.push(tri);
            faces.next();
        }
        let start: u32 = indices.len().try_into()?;
        let nv = verts.len() as u32;
        let nt = tris.len() as u32;
        indices.extend(verts);
        indices.extend(tris);
        let bounds = sphere(lo, hi);
        packed.push(Cluster {
            span: [
                start,
                nv,
                start.checked_add(nv).context("cluster index overflow")?,
                nt,
            ],
            sphere: bounds,
            meta,
        });
    }
    Ok(())
}
fn sphere(lo: Vec3, hi: Vec3) -> [f32; 4] {
    let c = (lo + hi) * 0.5;
    c.extend(
        (hi - c)
            .length()
            .max((lo - c).length())
            .mul_add(1.000002, 1e-6),
    )
    .into()
}
fn extend(lo: &mut Vec3, hi: &mut Vec3, s: [f32; 4]) {
    let c = Vec3::new(s[0], s[1], s[2]);
    *lo = lo.min(c - s[3]);
    *hi = hi.max(c + s[3]);
}
/// Siblings occupy one consecutive range. Partition group leaves, keeping the
/// cluster ranges and group IDs from the LOD DAG stable.
fn spatial_node(
    leaves: &mut [Node],
    groups: &[Group],
    nodes: &mut Vec<Node>,
    id: usize,
    depth: usize,
    widths: &mut Vec<u32>,
) {
    // Only roots and internal children become candidate-node jobs. A visiting
    // lane emits a leaf's clusters immediately.
    if depth == 0 || leaves.len() > 1 {
        if widths.len() == depth {
            widths.push(0);
        }
        widths[depth] += 1;
    }
    if leaves.len() == 1 {
        nodes[id] = leaves[0];
        return;
    }

    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    let (mut elo, mut ehi) = (lo, hi);
    let mut max_error = 0f32;
    for leaf in leaves.iter() {
        extend(&mut lo, &mut hi, leaf.geometry);
        extend(&mut elo, &mut ehi, leaf.projection);
        max_error = max_error.max(leaf.max_error);
    }
    let size = hi - lo;
    let axis = if size.x >= size.y && size.x >= size.z {
        0
    } else if size.y >= size.z {
        1
    } else {
        2
    };
    leaves.sort_unstable_by(|a, b| {
        (groups[a.group as usize].level & 0xff)
            .cmp(&(groups[b.group as usize].level & 0xff))
            .then_with(|| a.geometry[axis].total_cmp(&b.geometry[axis]))
    });
    let chunk = leaves.len().div_ceil(8);
    let children = leaves.len().div_ceil(chunk);
    let base = nodes.len();
    nodes[id] = Node {
        geometry: sphere(lo, hi),
        projection: sphere(elo, ehi),
        max_error,
        first: base as u32,
        children: children as u32,
        group: NONE,
    };
    nodes.resize(base + children, Node::default());
    for (i, sub) in leaves.chunks_mut(chunk).enumerate() {
        spatial_node(sub, groups, nodes, base + i, depth + 1, widths);
    }
}

fn foliage_coverage_errors(mesh: &Mesh, dag: &[ClusterNode], clusters: &[Meshlet]) -> Vec<f32> {
    let area = clusters
        .iter()
        .map(|cluster| {
            cluster
                .triangles
                .iter()
                .map(|&face| {
                    let start = face as usize * 3;
                    let [a, b, c] = std::array::from_fn(|corner| {
                        let vertex = mesh.indices[start + corner] as usize;
                        Vec3::from(mesh.positions[vertex])
                    });
                    (b - a).cross(c - a).abs() * 0.5
                })
                .sum::<Vec3>()
        })
        .collect::<Vec<_>>();
    let mut parents = vec![None; dag.len()];
    for (cluster, projected_area) in clusters.iter().zip(&area) {
        if let Some(finer) = cluster.refined_group {
            *parents[finer as usize].get_or_insert(Vec3::ZERO) += *projected_area;
        }
    }
    parents
        .into_iter()
        .zip(dag)
        .map(|(coarse, fine)| {
            coarse.map_or(0., |coarse| {
                let fine = fine
                    .meshlets
                    .iter()
                    .map(|&id| area[id as usize])
                    .sum::<Vec3>();
                let missing = (fine - coarse).max(Vec3::ZERO);
                // The square root expresses significant projected area loss as a
                // length in the same units as the simplifier's positional error.
                let significant = Vec3::select(missing.cmpgt(fine * 0.15), missing, Vec3::ZERO);
                0.55 * significant.max_element().sqrt()
            })
        })
        .collect()
}

/// Shared by preprocessing and the lazy upgrade of previously saved DAGs.
pub(super) fn repaired(
    dag: &[ClusterNode],
    clusters: &[Meshlet],
    errors: Option<&[f32]>,
) -> Result<Vec<cl::FlatDagGroup>> {
    let mut flat: Vec<cl::FlatDagGroup> = vec![];
    let mut entries = vec![];
    for (id, node) in dag.iter().enumerate() {
        let mut g = cl::FlatDagGroup::default();
        g.center = node.center;
        g.radius = node.radius;
        g.error = errors.map_or(node.error, |errors| errors[id]);
        g.first_cluster = entries.len().try_into()?;
        g.cluster_count = node.meshlets.len().try_into()?;
        for &c in &node.meshlets {
            let child = clusters[c as usize].refined_group;
            let mut cluster = cl::FlatDagCluster::default();
            cluster.group = id.try_into()?;
            cluster.refined = child.map_or(-1, |v| v as i32);
            if let Some(i) = child {
                g.depth = g
                    .depth
                    .max(flat.get(i as usize).context("unordered cluster DAG")?.depth + 1);
            }
            entries.push(cluster);
        }
        flat.push(g);
    }
    cut::enforce_monotonic(&mut flat, &entries)?;
    Ok(flat)
}

fn encode_plant_bones(plant: &Option<Arc<PlantGeometry>>) -> Option<Arc<[u8]>> {
    plant.as_ref().map(|p| {
        let mut words = vec![p.bones.len() as u32, 0, 0, 0];
        for b in &p.bones {
            words.extend(b.pivot.map(f32::to_bits));
            words.push(b.parent.map_or(NONE, u32::from));
            words.extend([b.bend.to_bits(), 0, 0, 0]);
        }
        bytes(&words)
    })
}

// Holds `.clod`-loaded `Packed` entries keyed by `(Arc::as_ptr(mesh), mixed)` for as long as their `Arc<Mesh>` lives.
type PrebuiltMap = HashMap<(usize, bool), (std::sync::Weak<Mesh>, Arc<Packed>)>;

static PREBUILT: std::sync::LazyLock<std::sync::Mutex<PrebuiltMap>> =
    std::sync::LazyLock::new(Default::default);

#[allow(clippy::too_many_arguments)]
pub(super) fn register_prebuilt(
    mesh: &Arc<Mesh>,
    meshlets: &Arc<Vec<Meshlet>>,
    dag: &Arc<Vec<ClusterNode>>,
    plant: Option<&Arc<PlantGeometry>>,
    mixed: bool,
    streams: Streams,
    paging: Option<Arc<super::paging::VirtualPaging>>,
    voxel_replacements: u32,
) -> Arc<Packed> {
    let plant = plant.cloned();
    let bones = encode_plant_bones(&plant);
    let packed = Arc::new(Packed {
        proxy: Default::default(),
        shadow_roots: Default::default(),
        source_shadow: Default::default(),
        shadow_detail: Default::default(),
        streams,
        paging,
        voxel_replacements,
        bones,
        mesh: mesh.clone(),
        meshlets: meshlets.clone(),
        dag: dag.clone(),
        plant,
        mixed,
    });
    let mut map = PREBUILT.lock().unwrap();
    map.retain(|_, (w, _)| w.strong_count() > 0);
    map.insert(
        (Arc::as_ptr(mesh) as usize, mixed),
        (Arc::downgrade(mesh), packed.clone()),
    );
    packed
}

impl Packed {
    pub fn acquire(e: &MeshAsset, mixed: bool) -> Result<Arc<Self>> {
        {
            let mut map = PREBUILT.lock().unwrap();
            map.retain(|_, (w, _)| w.strong_count() > 0);
            if let Some((_, existing)) = map
                .get(&(Arc::as_ptr(&e.mesh) as usize, mixed))
                .filter(|(_, p)| p.matches(e, mixed))
            {
                return Ok(existing.clone());
            }
        }
        Ok(Arc::new(Self::build(e, mixed)?))
    }

    pub fn matches(&self, e: &MeshAsset, mixed: bool) -> bool {
        self.mixed == mixed
            && Arc::ptr_eq(&self.mesh, &e.mesh)
            && e.meshlets
                .as_ref()
                .is_some_and(|m| Arc::ptr_eq(&self.meshlets, m))
            && e.hierarchy
                .as_ref()
                .is_some_and(|h| Arc::ptr_eq(&self.dag, h))
            && match (&self.plant, &e.plant) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
    pub fn build(e: &MeshAsset, mixed: bool) -> Result<Self> {
        let source_mesh = &e.mesh;
        let source_meshlets = e.meshlets.as_ref().context("missing meshlets")?;
        let source_dag = e.hierarchy.as_ref().context("missing DAG")?;
        let size = e.plant.as_ref().and_then(|plant| plant.voxel_cell_size);
        let generated = if let (true, Some(size)) = (mixed, size) {
            Some(voxels::Hierarchy::build(
                source_mesh,
                source_meshlets,
                source_dag,
                size,
            )?)
        } else {
            None
        };
        let (mesh, meshlets, dag) = match &generated {
            Some(tree) => (&tree.mesh, tree.meshlets.as_slice(), tree.nodes.as_slice()),
            None => (
                source_mesh.as_ref(),
                source_meshlets.as_slice(),
                source_dag.as_slice(),
            ),
        };
        let replacements = generated
            .as_ref()
            .map_or(&[][..], |tree| tree.choices.as_slice());
        let errors = if size.is_some() && !mixed {
            Some(
                foliage_coverage_errors(mesh, dag, meshlets)
                    .into_iter()
                    .zip(dag)
                    .map(|(coverage, group)| coverage.max(group.error))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let flat = repaired(dag, meshlets, errors.as_deref())?;
        let mut groups = flat
            .iter()
            .map(|g| Group {
                sphere: [g.center[0], g.center[1], g.center[2], g.radius],
                error: g.error,
                level: (g.depth as u32 & 0xff) | GROUP_RESIDENT,
                first_cluster: 0,
                cluster_count: 0,
            })
            .collect::<Vec<_>>();
        let weighted = e.plant.is_some() || !mesh.weights.is_empty();
        let mut vertices =
            Vec::<u32>::with_capacity(mesh.positions.len() * if weighted { 16 } else { 8 });
        for i in 0..mesh.positions.len() {
            append_vertex(&mut vertices, mesh, i, weighted)?;
        }
        let plant_bones = e.plant.as_ref().map(|plant| plant.bones.as_slice());
        // Preserve any extra non-bone expansion (e.g., foliage area preservation) above raw bone reach.
        let extra_padding = e
            .plant
            .as_ref()
            .filter(|plant| plant.voxel_cell_size.is_some())
            .map_or(0., |_| 0.0002);
        let mut indices = vec![];
        let mut packed = vec![];
        let mut voxel_pages = vec![];
        let mut leaves = vec![];
        for (owner, g) in dag.iter().enumerate() {
            let first = packed.len();
            for &id in &g.meshlets {
                let c = &meshlets[id as usize];
                let level = c
                    .refined_group
                    .map_or(0, |i| (groups[i as usize].level & 0xff) + 1);
                if let Some(child) = c.refined_group
                    && let Some(Some(voxel)) = replacements.get(child as usize)
                {
                    packed.extend(
                        voxel.emit(
                            &mut vertices,
                            &mut indices,
                            &mut voxel_pages,
                            [owner.try_into()?, child, level, 1],
                            &e.plant
                                .as_ref()
                                .expect("voxel cluster requires a plant rig")
                                .bones,
                        )?,
                    );
                    continue;
                }
                pack_triangles(
                    mesh,
                    &c.triangles,
                    [owner as u32, c.refined_group.unwrap_or(NONE), level, 0],
                    plant_bones,
                    extra_padding,
                    &mut indices,
                    &mut packed,
                )?;
            }
            let members = &packed[first..];
            if !members.is_empty() {
                let group = &mut groups[owner];
                group.first_cluster = first.try_into()?;
                group.cluster_count = members.len().try_into()?;
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = -lo;
                for c in members {
                    extend(&mut lo, &mut hi, c.sphere);
                }
                leaves.push(Node {
                    geometry: sphere(lo, hi),
                    projection: group.sphere,
                    group: owner.try_into()?,
                    max_error: group.error,
                    ..Default::default()
                });
            }
        }
        ensure!(!packed.is_empty(), "empty cluster geometry");
        let count = packed.len().try_into()?;
        let voxel_count = packed
            .iter()
            .filter(|c| c.meta[3] & 1 != 0)
            .count()
            .try_into()?;
        let brick_draws = packed
            .iter()
            .filter(|c| c.meta[3] & 1 != 0)
            .map(|c| u64::from((c.meta[3] >> 1).div_ceil(8)))
            .sum::<u64>()
            .try_into()?;
        let shadow_count: u32 = packed
            .len()
            .checked_add(voxel_pages.len())
            .context("cluster and hit page count overflow")?
            .try_into()?;
        ensure!(
            shadow_count <= 1 << 26,
            "cluster ID exceeds visibility buffer encoding"
        );
        let shadow_elements = [1, 3].map(|i| {
            packed
                .iter()
                .filter(|c| c.meta[3] == 0)
                .chain(&voxel_pages)
                .map(|c| u64::from(c.span[i]))
                .sum()
        });
        for cluster in packed.iter_mut().filter(|c| c.meta[3] & 1 != 0) {
            cluster.span[2] += count;
        }
        // Only the prefix is referenced by BVH leaves. The suffix gives raster
        // hits and hardware triangles identical 26+6-bit visibility IDs.
        packed.extend(voxel_pages);
        let mut nodes = vec![Node::default()];
        let mut level_widths = vec![];
        spatial_node(&mut leaves, &groups, &mut nodes, 0, 0, &mut level_widths);
        let plant = e.plant.clone();
        let bones = encode_plant_bones(&plant);
        Ok(Self {
            proxy: Default::default(),
            shadow_roots: Default::default(),
            source_shadow: Default::default(),
            shadow_detail: Default::default(),
            streams: Streams {
                tree: bytes(&nodes),
                level_widths,
                shadow_elements,
                count,
                voxel_count,
                brick_draws,
                shadow_count,
                groups: bytes(&groups),
                clusters: bytes(&packed),
                vertices: bytes(&vertices),
                indices: bytes(&indices),
            },
            paging: None,
            voxel_replacements: replacements.iter().flatten().count().try_into()?,
            bones,
            mesh: source_mesh.clone(),
            meshlets: source_meshlets.clone(),
            dag: source_dag.clone(),
            plant,
            mixed,
        })
    }
}

#[cfg(test)]
mod tests;
