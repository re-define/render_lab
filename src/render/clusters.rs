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
pub(crate) use bvh::MixedHierarchy;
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

pub fn prepare_selected(world: &mut World, select: impl Fn(Id, &Entity) -> bool) -> Result<()> {
    let mut staged = world.clone();
    let mut palette_meshes: std::collections::BTreeSet<Id> = staged
        .entities
        .values()
        .filter_map(|e| e.instance.as_ref())
        .filter(|inst| {
            inst.material
                .and_then(|m| staged.entities.get(&m))
                .and_then(|m| m.material.as_ref())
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
                .and_then(|e| e.material.as_ref())
                .is_some_and(|m| matches!(m.pbr_map, Some(PbrMap::SurfacePalette(_))))
            {
                palette_meshes.insert(binding.mesh);
            }
        }
    }
    for (id, e) in staged.entities.iter_mut().filter(|(id, e)| {
        e.mesh.is_some()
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
        let interleaved = if use_palette_attrs {
            let mut buf = Vec::with_capacity(mesh.positions.len() * 5);
            for (n, uv) in mesh.normals.iter().zip(&mesh.uv) {
                buf.extend_from_slice(&[n[0], n[1], n[2], uv[0], uv[1]]);
            }
            buf
        } else {
            Vec::new()
        };
        let attributes = use_palette_attrs
            .then(|| {
                meshoptimizer_rs::Attributes::from_interleaved(
                    &interleaved,
                    mesh.positions.len(),
                    5,
                    5,
                    0,
                )
            })
            .transpose()?;
        let weights: &[f32] = if use_palette_attrs {
            &[0.5, 0.5, 0.5, 1.5, 0.6]
        } else {
            &[]
        };
        let groups = cl::build(
            config,
            cl::Mesh {
                indices: &mesh.indices,
                positions: &mut mesh.positions,
                attributes,
                vertex_lock: None,
                attribute_weights: weights,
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

pub struct ClusterLod {
    default_pixel_error: f32,
    shadow_budget: shadow_budget::Settings,
    cache: Mutex<BTreeMap<MeshId, Arc<bvh::Packed>>>,
    pager: SharedPagePool,
    region_tables: [Mutex<gpu::RegionTables>; 2],
    hiz_origin: [Mutex<Option<[i64; 2]>>; 2],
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
