//! Resident cluster LOD with GPU spatial traversal, hybrid 4x4x4 voxel bricks, and two-phase Hi-Z rasterization.
use crate::render::*;
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use meshoptimizer_rs::{Workspace, clusterlod as cl};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
pub mod archive;
mod bvh;
pub(crate) mod count_visible;
mod foliage;
mod gpu;
pub mod paging;
pub mod plant;
mod shadow_budget;
pub use crate::scene::ORDINARY;
pub use paging::{
    REGION_BINDINGS_SETTING, RegionClusterBinding, STREAM_BUDGET_SETTING, StreamBudgetConfig,
    set_region_bindings, set_stream_budget,
};
pub const VISUALIZE: &str = "lab.cluster_lod.visualize";
/// Optional per-scene override for the ray geometry page budget.
pub const SHADOW_PAGE_BUDGET: &str = "lab.cluster_lod.shadow_page_budget";
/// RGB colors of the meshlet generation shown in the viewport legend.
pub const LOD_COLORS: [u32; 10] = [
    0x39d49b, 0x4ea5ff, 0xffce4b, 0xfa7645, 0xcc6ff6, 0x20cfd9, 0xf46ea5, 0x8ad24a, 0xaa91fa,
    0xf9eed5,
];
pub const SETTING: &str = "lab.cluster_lod.pixel_error";
/// Half-open [first, end) range of regional mesh tags whose final opaque pixels are counted.
pub const COUNTED_REGION_TAGS: &str = "engine.clusters.counted_region_tags";
pub(crate) const SNAPSHOT: crate::render::SnapshotComponent = crate::render::SnapshotComponent {
    related_settings: &[VISUALIZE, SHADOW_PAGE_BUDGET],
    ..crate::render::SnapshotComponent::setting(SETTING)
};

pub fn prepare(world: &mut World) -> Result<()> {
    prepare_selected(world, |_, _| true)
}

/// Weights are comparable along an edge only when their lanes name the same bones.
/// Canonicalize the influences, then pin endpoints at a change of bone set.
fn skin_attributes(
    mesh: &crate::scene::Mesh,
) -> Result<(Vec<[f32; 4]>, Vec<meshoptimizer_rs::VertexFlags>)> {
    use meshoptimizer_rs::VertexFlags;
    ensure!(
        mesh.joints.len() == mesh.positions.len() && mesh.weights.len() == mesh.positions.len(),
        "incomplete cluster skin"
    );
    let mut sets = Vec::with_capacity(mesh.positions.len());
    let mut weights = Vec::with_capacity(mesh.positions.len());
    for (js, ws) in mesh.joints.iter().zip(&mesh.weights) {
        ensure!(
            ws.iter().all(|w| w.is_finite() && *w >= 0.),
            "invalid cluster skin weight"
        );
        let mut lanes = std::array::from_fn::<_, 4, _>(|i| {
            (
                if ws[i] > 0. {
                    u32::from(js[i])
                } else {
                    u32::MAX
                },
                ws[i],
            )
        });
        lanes.sort_by_key(|v| v.0);
        let total: f32 = ws.iter().sum();
        sets.push(lanes.map(|v| v.0));
        weights.push(lanes.map(|v| if total > 0. { v.1 / total } else { 0. }));
    }
    let mut locks = vec![VertexFlags::EMPTY; sets.len()];
    // Preserve the extent of every articulated region even in the coarsest resident cut.
    // A small hand or foot may otherwise vanish entirely in a disconnected costume mesh.
    let mut extrema = BTreeMap::<u32, [usize; 6]>::new();
    for (i, set) in sets.iter().enumerate() {
        for &joint in set.iter().take_while(|&&j| j != u32::MAX) {
            let ends = extrema.entry(joint).or_insert([i; 6]);
            for axis in 0..3 {
                if mesh.positions[i][axis] < mesh.positions[ends[axis * 2]][axis] {
                    ends[axis * 2] = i;
                }
                if mesh.positions[i][axis] > mesh.positions[ends[axis * 2 + 1]][axis] {
                    ends[axis * 2 + 1] = i;
                }
            }
        }
    }
    for ends in extrema.values() {
        for &i in ends {
            locks[i] = VertexFlags::LOCK;
        }
    }
    for tri in mesh.indices.chunks_exact(3) {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let (a, b) = (a as usize, b as usize);
            ensure!(
                a < sets.len() && b < sets.len(),
                "cluster skin index out of range"
            );
            if sets[a] != sets[b] {
                locks[a] = VertexFlags::LOCK;
                locks[b] = VertexFlags::LOCK;
            }
        }
    }
    Ok((weights, locks))
}

pub fn prepare_selected(world: &mut World, select: impl Fn(Id, &Entity) -> bool) -> Result<()> {
    let mut staged = world.clone();
    let mut palette_meshes: std::collections::BTreeSet<Id> = staged
        .entities
        .values()
        .filter_map(|e| e.instance.as_ref())
        .filter(|inst| {
            inst.material
                .and_then(|m| staged.entities.get(&m))
                .and_then(|e| e.resolved_material(&staged).ok().flatten())
                .is_some_and(|m| matches!(m.pbr_map, Some(PbrMap::SurfacePalette(_))))
        })
        .map(|inst| inst.mesh)
        .collect();
    // A streamed prototype might have no ordinary Instance at cook time. Its integer
    // surface tags must survive simplification just like those of directly placed meshes.
    if let Some((_, bindings)) = staged.first_raw_component(REGION_BINDINGS_SETTING) {
        for binding in serde_json::from_value::<Vec<RegionClusterBinding>>(bindings.clone())? {
            if staged
                .entities
                .get(&binding.material)
                .and_then(|e| e.resolved_material(&staged).ok().flatten())
                .is_some_and(|m| matches!(m.pbr_map, Some(PbrMap::SurfacePalette(_))))
            {
                palette_meshes.insert(binding.mesh);
            }
        }
    }
    for (id, e) in staged.entities.iter_mut().filter(|(id, e)| {
        e.mesh.is_some()
            && e.surface_vertices.is_none()
            && select(**id, e)
            && e.hierarchy.is_none()
            && !e
                .components
                .get(ORDINARY)
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
    }) {
        let mesh = Arc::make_mut(e.mesh.as_mut().unwrap());
        if mesh.indices.is_empty() {
            continue;
        }
        let source_faces = mesh.indices.len() / 3;
        let config = cl::default_config(64)?;
        let use_palette_attrs = palette_meshes.contains(id)
            && e.plant.is_none()
            && mesh.normals.len() == mesh.positions.len()
            && mesh.uv.len() == mesh.positions.len();
        let skin = (e.plant.as_ref().is_none_or(|p| p.voxel_cell_size.is_none())
            && !mesh.weights.is_empty())
        .then(|| skin_attributes(mesh))
        .transpose()?;
        let mut weights = Vec::new();
        if use_palette_attrs {
            weights.extend([0.5, 0.5, 0.5, 1.5, 0.6]);
        }
        if skin.is_some() {
            weights.extend([1.; 4]);
        }
        let mut interleaved = Vec::with_capacity(mesh.positions.len() * weights.len());
        for i in 0..mesh.positions.len() {
            if use_palette_attrs {
                interleaved.extend(mesh.normals[i]);
                interleaved.extend(mesh.uv[i]);
            }
            if let Some((values, _)) = &skin {
                interleaved.extend(values[i]);
            }
        }
        let attributes = (!weights.is_empty())
            .then(|| {
                meshoptimizer_rs::Attributes::from_interleaved(
                    &interleaved,
                    mesh.positions.len(),
                    weights.len(),
                    weights.len(),
                    0,
                )
            })
            .transpose()?;
        let groups = cl::build(
            config,
            cl::Mesh {
                indices: &mesh.indices,
                positions: &mut mesh.positions,
                attributes,
                vertex_lock: skin.as_ref().map(|(_, locks)| locks.as_slice()),
                attribute_weights: &weights,
                attribute_protect_mask: if use_palette_attrs { 1 << 3 } else { 0 },
            },
            &mut Workspace::default(),
        )?;
        // Leaf clusters reuse source face IDs so adjacency components survive preprocessing.
        let mut faces = std::collections::HashMap::<[u32; 3], Vec<u32>>::new();
        let key = |a: u32, b: u32, c: u32| [a, b, c].min([b, c, a]).min([c, a, b]);
        for (i, t) in mesh.indices.chunks_exact(3).enumerate() {
            faces
                .entry(key(t[0], t[1], t[2]))
                .or_default()
                .push(i as u32);
        }
        let mut clusters = vec![];
        let mut nodes = vec![];
        for g in groups {
            let b = g.group.simplified;
            let mut node = ClusterNode {
                meshlets: vec![],
                center: b.center,
                radius: b.radius,
                error: b.error,
            };
            for c in g.clusters {
                let mut triangles = Vec::with_capacity(c.indices.len() / 3);
                for t in c.indices.chunks_exact(3) {
                    let source = (c.refined < 0)
                        .then(|| faces.get_mut(&key(t[0], t[1], t[2])).and_then(Vec::pop))
                        .flatten();
                    let face = match source {
                        Some(i) => i,
                        None => {
                            let i = (mesh.indices.len() / 3).try_into()?;
                            mesh.indices.extend_from_slice(t);
                            i
                        }
                    };
                    triangles.push(face);
                }
                node.meshlets.push(clusters.len() as u32);
                clusters.push(Meshlet {
                    triangles,
                    refined_group: c.refined.try_into().ok(),
                });
            }
            nodes.push(node);
        }
        if let Some(plant) = e
            .plant
            .as_mut()
            .filter(|plant| plant.voxel_cell_size.is_some())
        {
            let expansion = foliage::preserve_area(mesh, source_faces, &mut nodes, &clusters)?;
            // Any additional rest-space offset can move by at most twice its length when posed.
            Arc::make_mut(plant).displacement_bound += 2. * expansion;
        }
        let fixed = bvh::repaired(&nodes, &clusters, None)?;
        for (node, fixed) in nodes.iter_mut().zip(fixed) {
            node.center = fixed.center;
            node.radius = fixed.radius;
            node.error = fixed.error;
        }
        e.meshlets = Some(Arc::new(clusters));
        e.hierarchy = Some(Arc::new(nodes));
    }
    if staged.first_raw_component(SETTING).is_none() {
        let mut settings = Entity {
            name: "Cluster LOD".into(),
            ..Default::default()
        };
        settings.components.insert(
            SETTING.into(),
            crate::streaming::settings::Settings::load()?
                .cluster_pixel_error
                .into(),
        );
        staged.spawn(settings);
    }
    staged.validate()?;
    *world = staged;
    Ok(())
}
pub(crate) type SharedPagePool = Arc<Mutex<paging::ScenePagePool>>;

pub(crate) fn new_shared_page_pool() -> Result<SharedPagePool> {
    Ok(Arc::new(Mutex::new(paging::ScenePagePool::new(
        crate::streaming::settings::Settings::load()?,
    ))))
}

type WindBankHistory = Mutex<std::collections::HashMap<crate::render::ViewId, (u64, u64, u8)>>;

pub struct ClusterLod {
    default_pixel_error: f32,
    shadow_budget: shadow_budget::Settings,
    cache: Mutex<BTreeMap<MeshId, Arc<bvh::Packed>>>,
    pager: SharedPagePool,
    region_tables: Mutex<std::collections::HashMap<crate::render::ViewId, gpu::RegionTables>>,
    hiz_origin: Mutex<std::collections::HashMap<crate::render::ViewId, [i64; 2]>>,
    wind_bank_state: WindBankHistory,
    history: u64,
}
impl Default for ClusterLod {
    fn default() -> Self {
        Self::configured().unwrap_or_else(|_| {
            let policy = *crate::streaming::settings::EMBEDDED;
            Self::with_policy_and_pager(
                policy,
                shadow_budget::Settings::embedded(),
                Arc::new(Mutex::new(paging::ScenePagePool::new(policy))),
            )
        })
    }
}
impl ClusterLod {
    fn pixel_error(&self, s: &Snapshot) -> Result<f32> {
        let threshold = s
            .scene
            .setting(SETTING)
            .map(|v| v.as_f64().context("cluster pixel error must be numeric"))
            .transpose()?
            .map_or(self.default_pixel_error, |v| v as f32);
        ensure!(
            threshold.is_finite() && threshold >= 0.,
            "pixel error must be finite and non-negative"
        );
        Ok(threshold)
    }
    pub fn configured() -> Result<Self> {
        let policy = crate::streaming::settings::Settings::load()?;
        Ok(Self::with_policy_and_pager(
            policy,
            shadow_budget::Settings::load()?,
            Arc::new(Mutex::new(paging::ScenePagePool::new(policy))),
        ))
    }
    pub(crate) fn configured_with_pager(pager: SharedPagePool) -> Result<Self> {
        Ok(Self::with_policy_and_pager(
            crate::streaming::settings::Settings::load()?,
            shadow_budget::Settings::load()?,
            pager,
        ))
    }
    fn with_policy_and_pager(
        policy: crate::streaming::settings::Settings,
        shadow_budget: shadow_budget::Settings,
        pager: SharedPagePool,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            cache: Mutex::default(),
            region_tables: Default::default(),
            hiz_origin: Default::default(),
            wind_bank_state: Default::default(),
            pager,
            default_pixel_error: policy.cluster_pixel_error,
            shadow_budget,
            history: NEXT.fetch_add(1, Ordering::Relaxed),
        }
    }
}
impl GeometrySelection for ClusterLod {
    fn triangles(&self, e: &MeshAsset, model: Mat4, s: &Snapshot) -> Result<Vec<u32>> {
        let (Some(groups), Some(clusters)) = (&e.hierarchy, &e.meshlets) else {
            return AllTriangles.triangles(e, model, s);
        };
        let threshold = self.pixel_error(s)?;
        let scale = cl::cut::max_scale(glam::Mat3::from_mat4(model).transpose().to_cols_array_2d());
        let focal = s.extent[1] as f32 * 0.5 / 25f32.to_radians().tan();
        let mut refine = vec![true; groups.len()];
        for (index, g) in groups.iter().enumerate().rev() {
            let center = model.transform_point3(Vec3::from(g.center));
            let distance =
                (s.camera.eye().distance(center) - g.radius * scale).max(s.camera.near_plane());
            refine[index] &= threshold == 0.
                || g.error == f32::MAX
                || g.error * scale * focal / distance > threshold;
            if !refine[index] {
                for &c in &g.meshlets {
                    if let Some(child) = clusters[c as usize].refined_group {
                        refine[child as usize] = false;
                    }
                }
            }
        }
        Ok(groups
            .iter()
            .enumerate()
            .filter(|(i, _)| refine[*i])
            .flat_map(|(_, g)| &g.meshlets)
            .map(|&c| &clusters[c as usize])
            .filter(|c| c.refined_group.is_none_or(|g| !refine[g as usize]))
            .flat_map(|c| c.triangles.iter().copied())
            .collect())
    }
}
