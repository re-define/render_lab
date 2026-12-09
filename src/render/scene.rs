mod view;
pub use view::{
    Camera, CameraControl, CameraInput, CameraMode, CameraRoute, Snapshot, ViewId,
    perspective_reverse_rh,
};
mod components;
use components::{ComponentOutputs, ComponentOwner};
pub use components::{SnapshotComponent, SnapshotContext, SnapshotRegistry, SnapshotValue};
mod incremental;
mod leaf_edits;
mod pose_space;
use pose_space::PoseSpace;
mod transforms;
use transforms::TransformCache;
mod pages;
mod routes;
use super::lights::{RenderLight, SceneLights};
use super::{AtlasCache, MaterialPrograms, MeshCache};
use crate::scene::*;
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use incremental::{Dependencies, SkinDependency};
pub(crate) use pages::InstancePages;
pub(crate) use routes::GeometryRoutes;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MeshId(pub Id);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MaterialId(pub Id);

pub struct MeshAsset {
    ordinary: bool,
    weighted_clusters: bool,
    pub(super) skinned_lods: std::sync::OnceLock<Option<super::geometry::SkinnedLods>>,
    draw_template: std::sync::OnceLock<super::draw_list::MeshTemplate>,
    pub mesh: Arc<Mesh>,
    pub(crate) surface_vertices: Option<Arc<SurfaceVertices>>,
    generated_edges: std::sync::OnceLock<Vec<Edge>>,
    pub(in crate::render) ink_edges: std::sync::OnceLock<super::outline::UploadedEdges>,
    pub(crate) surface_bytes: std::sync::OnceLock<Arc<[u8]>>,
    pub meshlets: Option<Arc<Vec<Meshlet>>>,
    pub hierarchy: Option<Arc<Vec<ClusterNode>>>,
    pub topology: Option<Arc<Vec<Edge>>>,
    pub plant: Option<Arc<PlantGeometry>>,
}

fn same_arc<T: ?Sized>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

impl MeshAsset {
    pub(in crate::render) fn outline_topology(&self) -> &[Edge] {
        self.topology
            .as_deref()
            .unwrap_or_else(|| self.generated_edges.get_or_init(|| self.mesh.edges()))
    }

    pub(in crate::render) fn surface_buffer(
        &self,
        g: &mut super::FrameGraph,
    ) -> Option<crate::rdg::Resource> {
        let vertices = self.surface_vertices.as_ref()?;
        let bytes = self.surface_bytes.get_or_init(|| {
            let mut data = Vec::with_capacity(self.mesh.positions.len());
            for v in 0..self.mesh.positions.len() {
                let uv = vertices.secondary_uv.get(v).copied().unwrap_or_default();
                let t = vertices.tangents.get(v).copied().unwrap_or_default();
                data.push([uv[0], uv[1], t[0], t[1], t[2], t[3]]);
            }
            bytemuck::cast_slice(&data).into()
        });
        let buffer = g.resident_input("Mesh surface attributes", bytes.clone());
        Some(buffer)
    }

    /// Geometry indices for the resident root cut of a cooked triangle DAG.
    pub(crate) fn root_triangle_indices(&self) -> Result<Option<Vec<u32>>> {
        let (Some(groups), Some(meshlets)) = (&self.hierarchy, &self.meshlets) else {
            return Ok(None);
        };
        let mut roots = vec![true; groups.len()];
        for child in meshlets.iter().filter_map(|m| m.refined_group) {
            *roots
                .get_mut(child as usize)
                .context("invalid root group reference")? = false;
        }
        let mut indices = Vec::new();
        for (group, is_root) in groups.iter().zip(roots) {
            if is_root {
                for &meshlet in &group.meshlets {
                    for &face in &meshlets
                        .get(meshlet as usize)
                        .context("invalid root meshlet")?
                        .triangles
                    {
                        let first = face as usize * 3;
                        indices.extend_from_slice(
                            self.mesh
                                .indices
                                .get(first..first + 3)
                                .context("invalid root triangle")?,
                        );
                    }
                }
            }
        }
        Ok((!indices.is_empty()).then_some(indices))
    }
    fn weighted_clusters(entity: &Entity) -> bool {
        entity
            .components
            .get(super::clusters::archive::WEIGHTED)
            .and_then(Value::as_bool)
            == Some(true)
    }
    fn clustered(&self, outline: bool) -> bool {
        !self.ordinary
            && self.surface_vertices.is_none()
            && self.meshlets.is_some()
            && self.hierarchy.is_some()
            && !(outline && self.topology.is_some())
    }
    pub(super) fn ordinary_draw_template(
        &self,
        bounds: Option<LocalBounds>,
    ) -> super::draw_list::MeshTemplate {
        match bounds {
            Some(bounds) => {
                super::draw_list::MeshTemplate::authored(self.mesh.positions.len(), bounds)
            }
            None => *self
                .draw_template
                .get_or_init(|| super::draw_list::MeshTemplate::new(&self.mesh)),
        }
    }

    pub(super) fn same_motion_geometry(&self, previous: &Self) -> bool {
        Arc::ptr_eq(&self.mesh, &previous.mesh)
            && same_arc(&self.meshlets, &previous.meshlets)
            && same_arc(&self.hierarchy, &previous.hierarchy)
            && same_arc(&self.plant, &previous.plant)
    }

    pub fn from_mesh(mesh: Arc<Mesh>) -> Self {
        Self {
            surface_vertices: None,
            surface_bytes: Default::default(),
            ink_edges: Default::default(),
            generated_edges: Default::default(),
            ordinary: false,
            weighted_clusters: false,
            skinned_lods: Default::default(),
            draw_template: Default::default(),
            mesh,
            meshlets: None,
            hierarchy: None,
            topology: None,
            plant: None,
        }
    }

    pub fn from_cluster(cluster: &crate::assets::registry::ClusterMesh) -> Self {
        Self {
            surface_vertices: None,
            surface_bytes: Default::default(),
            ink_edges: Default::default(),
            generated_edges: Default::default(),
            ordinary: false,
            weighted_clusters: cluster.weighted,
            skinned_lods: Default::default(),
            draw_template: Default::default(),
            mesh: cluster.mesh.clone(),
            meshlets: Some(cluster.meshlets.clone()),
            hierarchy: Some(cluster.hierarchy.clone()),
            topology: None,
            plant: cluster.plant.clone(),
        }
    }

    pub fn from_entity(entity: &Entity) -> Option<Self> {
        let mesh = entity.mesh.clone()?;
        Some(Self {
            surface_vertices: entity.surface_vertices.clone(),
            surface_bytes: Default::default(),
            ink_edges: Default::default(),
            generated_edges: Default::default(),
            ordinary: Self::ordinary(entity),
            weighted_clusters: Self::weighted_clusters(entity),
            skinned_lods: Default::default(),
            draw_template: Default::default(),
            mesh,
            meshlets: entity.meshlets.clone(),
            hierarchy: entity.hierarchy.clone(),
            topology: entity.topology.clone(),
            plant: entity.plant.clone(),
        })
    }

    fn ordinary(entity: &Entity) -> bool {
        entity
            .components
            .get(crate::scene::ORDINARY)
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    fn matches(&self, mesh: &Arc<Mesh>, entity: &Entity) -> bool {
        same_arc(&self.surface_vertices, &entity.surface_vertices)
            && Arc::ptr_eq(&self.mesh, mesh)
            && self.ordinary == Self::ordinary(entity)
            && self.weighted_clusters == Self::weighted_clusters(entity)
            && same_arc(&self.meshlets, &entity.meshlets)
            && same_arc(&self.hierarchy, &entity.hierarchy)
            && same_arc(&self.topology, &entity.topology)
            && same_arc(&self.plant, &entity.plant)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryPath {
    Ordinary,
    ClusterLod,
}

pub(super) fn parse_regional_hlod(entity: &Entity) -> Option<f32> {
    entity
        .components
        .get(crate::scene::regions::REGIONAL_HLOD)
        .and_then(|v| {
            v.get("horizon")
                .and_then(Value::as_f64)
                .or_else(|| v.as_f64())
        })
        .map(|h| h as f32)
        .filter(|h| h.is_finite() && *h > 0.)
}

#[derive(Clone)]
pub struct RenderInstance {
    pub id: Id,
    pub mesh: MeshId,
    pub material: Option<MaterialId>,
    pub model: Mat4,
    pub geometry_assets: Option<Id>,
    pub outline: bool,
    pub appearance: Appearance,
    /// Weighted matrices are expressed in palette_root space; unweighted vertices use model.
    pub palette: Option<Arc<[Mat4]>>,
    pub palette_root: Mat4,
    pub(crate) emitter: bool,
    pub(crate) receiver_only: bool,
    pub(crate) regional_hlod: Option<f32>,
    pub(super) skin: Option<Id>,
    /// Revision of the resolved world matrix as seen by this extractor.
    pub transform_version: u64,
    pub(super) incarnation: u64,
}

impl RenderInstance {
    fn from_entity(
        entities: &Entities,
        entity: &Entity,
        transform: &transforms::Transform,
        incarnation: u64,
        palette: Option<Arc<[Mat4]>>,
        palette_root: Mat4,
    ) -> Self {
        let instance = entity.instance.as_ref().expect("instance entity");
        Self {
            geometry_assets: instance.geometry_assets,
            id: transform.id,
            incarnation,
            mesh: MeshId(instance.mesh),
            material: instance.material.map(MaterialId),
            model: transform.world,
            outline: instance.outline,
            appearance: instance.appearance,
            palette,
            palette_root,
            emitter: entities.has_component(transform.id, crate::scene::EMITTER),
            regional_hlod: parse_regional_hlod(entity),
            receiver_only: super::lighting::shadows::receiver_only(entity),
            skin: entity.skin_binding,
            transform_version: transform.version,
        }
    }
    pub(crate) fn edge_ink(&self) -> bool {
        self.appearance.ink != Ink::Off
            && self
                .appearance
                .style
                .map_or(self.outline, |s| s == InkStyle::Edges)
    }
    pub fn is_skinned(&self) -> bool {
        self.skin.is_some()
    }

    pub fn geometry_path(&self, asset: &MeshAsset, cluster_lod: bool) -> GeometryPath {
        if cluster_lod
            && (self.skin.is_none()
                || (self.palette.is_some() && asset.weighted_clusters && asset.plant.is_none()))
            && self.regional_hlod.is_none()
            && !(self.appearance.ink != Ink::Off
                && matches!(
                    self.appearance.style,
                    Some(InkStyle::Edges | InkStyle::Hull | InkStyle::Quad)
                ))
            && asset.clustered(self.edge_ink())
        {
            GeometryPath::ClusterLod
        } else {
            GeometryPath::Ordinary
        }
    }
}

pub use crate::rdg::ExtractionStats;

#[derive(Clone)]
pub struct RenderScene {
    pub(in crate::render) image_inks: usize,
    pub(super) registry: SnapshotRegistry,
    pub(crate) instances: Arc<InstancePages>,
    pub(crate) routes: Arc<GeometryRoutes>,
    pub(crate) models: crate::rdg::rows::Rows,
    pub(crate) meshes: Arc<BTreeMap<MeshId, Arc<MeshAsset>>>,
    geometry_assets: Arc<BTreeMap<Id, Arc<GeometryAssets>>>,
    pub(crate) geometry_revision: u64,
    pub(crate) materials: Arc<BTreeMap<MaterialId, Arc<Material>>>,
    pub(super) texture_pages: Arc<super::material::streamed::Library>,
    pub(crate) textures: Arc<BTreeMap<Id, Arc<Texture>>>,
    pub(crate) mesh_cache: Arc<MeshCache>,
    pub(crate) atlas_cache: Arc<AtlasCache>,
    pub(crate) lights: Arc<SceneLights>,
    pub stats: ExtractionStats,
    pub(super) components: Arc<ComponentOutputs>,
}

fn next_geometry_revision() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static REVISION: AtomicU64 = AtomicU64::new(1);
    REVISION.fetch_add(1, Ordering::Relaxed)
}

impl RenderScene {
    pub(in crate::render) fn shadow_mesh(&self, i: &RenderInstance) -> Option<MeshId> {
        if let Some(proxy) = self.products_for(i).and_then(|p| p.occlusion_override()) {
            return Some(MeshId(proxy));
        }
        i.material
            .is_none_or(|id| self.materials[&id].solid_caster())
            .then_some(i.mesh)
    }
    pub fn products_for(&self, instance: &RenderInstance) -> Option<&GeometryAssets> {
        self.geometry_assets
            .get(&instance.geometry_assets?)
            .map(AsRef::as_ref)
    }
    pub fn instances(&self) -> &[Arc<RenderInstance>] {
        self.instances.flat()
    }

    pub fn meshes(&self) -> &BTreeMap<MeshId, Arc<MeshAsset>> {
        &self.meshes
    }

    pub fn materials(&self) -> &BTreeMap<MaterialId, Arc<Material>> {
        &self.materials
    }

    pub fn lights(&self) -> &[RenderLight] {
        &self.lights.entries
    }

    pub(crate) fn rebased(&self, shift: glam::Vec3) -> Arc<Self> {
        let instances = Arc::new(self.instances.rebased(shift));
        let mut model_records = vec![[0; 24]; self.routes.model_capacity];
        for i in instances.iter() {
            model_records[self.routes.model_slots[&i.id]] = i.gpu_model();
        }
        let mut next = self.clone();
        next.instances = instances;
        next.models = crate::rdg::rows::Rows::new(&model_records);
        next.lights = Arc::new(self.lights.rebased(shift));
        next.components = Arc::new(self.components.rebased(shift));
        Arc::new(next)
    }
}

pub struct SceneExtractor {
    stream_limits: Option<crate::streaming::settings::SharedLimits>,
    pose_tasks: Option<Arc<rayon::ThreadPool>>,
    registry: Arc<BTreeMap<&'static str, SnapshotComponent>>,
    transforms: TransformCache,
    palettes: BTreeMap<Id, Palette>,
    pose_budget: Option<pose_space::VisualBudget>,
    pub(crate) focused_actor: Option<Id>,
    pending_visual: bool,
    substep_interpolation: bool,
    last_interpolated: BTreeSet<Id>,
    last_clock_alpha: BTreeMap<&'static str, f32>,
    last_override_revision: u64,
    previous: Option<Arc<RenderScene>>,
    cursor: Option<ChangeCursor>,
    last_asset_meshes:
        Arc<crate::assets::registry::AssetRegistry<crate::assets::registry::AssetDigest, Mesh>>,
    last_asset_clusters: Arc<
        crate::assets::registry::AssetRegistry<
            crate::assets::registry::AssetDigest,
            crate::assets::registry::ClusterMesh,
        >,
    >,
    last_asset_textures:
        Arc<crate::assets::registry::AssetRegistry<crate::assets::registry::AssetDigest, Texture>>,
    last_asset_materials: Arc<
        crate::assets::registry::AssetRegistry<
            crate::assets::registry::AssetDigest,
            crate::scene::MaterialDefinition,
        >,
    >,
    dependencies: Dependencies,
}

/// Direct-to-Extract transform and skeletal pose overrides supplied by the dedicated
/// `lab-physics` thread and off-main-thread UAF animation workers — bypasses Main Thread
/// ECS `Arc::make_mut(world)` mutations completely.
#[derive(Clone, Default)]
pub struct RenderPoseOverrides {
    pub revision: u64,
    pub locals: Vec<(Id, Mat4)>,
    pub poses: Vec<(u64, crate::scene::PoseLayout, Arc<[Mat4]>)>,
}

impl RenderPoseOverrides {
    pub fn is_empty(&self) -> bool {
        self.locals.is_empty() && self.poses.is_empty()
    }
}

struct Palette {
    dependency: usize,
    space: Option<PoseSpace>,
    slots: Vec<usize>,
    joints: Vec<(Id, u64)>,
    inverse_bind: Vec<Mat4>,
    matrices: Arc<[Mat4]>,
}

impl SceneExtractor {
    pub fn with_pose_workers(mut self, pool: Arc<rayon::ThreadPool>) -> Self {
        self.pose_tasks = Some(pool);
        self
    }

    /// Enable or disable fractional fixed-substep TRS interpolation (`alpha = remainder / step`).
    pub fn set_substep_interpolation(&mut self, enabled: bool) {
        if self.substep_interpolation != enabled {
            self.substep_interpolation = enabled;
            self.last_interpolated.clear();
            self.last_clock_alpha.clear();
            self.cursor = None;
        }
    }

    pub fn substep_interpolation(&self) -> bool {
        self.substep_interpolation
    }
    /// Clear cached scene/entity/pose tables when replacing the world with an unrelated map.
    pub(crate) fn reset(&mut self) {
        self.transforms = TransformCache::default();
        self.palettes.clear();
        self.pose_budget = None;
        self.focused_actor = None;
        self.pending_visual = false;
        self.last_interpolated.clear();
        self.last_clock_alpha.clear();
        self.last_override_revision = 0;
        self.previous = None;
        self.cursor = None;
        self.last_asset_meshes = Default::default();
        self.last_asset_clusters = Default::default();
        self.last_asset_textures = Default::default();
        self.last_asset_materials = Default::default();
        self.dependencies = Dependencies::default();
    }
    pub fn snapshot(
        &mut self,
        world: &World,
        camera: Camera,
        extent: [u32; 2],
        materials: Arc<MaterialPrograms>,
    ) -> Result<Snapshot> {
        self.snapshot_with_overrides(world, camera, extent, materials, None)
    }

    /// Extract a render snapshot, optionally applying Direct-to-Extract transform and skeletal
    /// pose overrides from `lab-physics` and off-main-thread UAF workers without mutating `World`.
    pub fn snapshot_with_overrides(
        &mut self,
        world: &World,
        camera: Camera,
        extent: [u32; 2],
        materials: Arc<MaterialPrograms>,
        overrides: Option<&RenderPoseOverrides>,
    ) -> Result<Snapshot> {
        super::SkinnedLodSettings::configured()?;
        // Take the cursor before trying an edit. A failed extraction is reconciled in full on retry.
        let cursor = self.cursor.take();
        let edits = cursor
            .as_ref()
            .and_then(|cursor| world.entities.changes(cursor));
        let partial = match edits {
            Some(edits) => self.incremental(world, edits.writes(), edits.poses(), overrides)?,
            None => None,
        };
        let scene = match partial {
            Some(scene) => scene,
            None => {
                let rebuilt = self.rebuild(world)?;
                self.previous = Some(rebuilt.clone());
                if overrides.is_some_and(|o| !o.is_empty()) {
                    self.incremental(world, std::iter::empty(), std::iter::empty(), overrides)?
                        .unwrap_or(rebuilt)
                } else {
                    rebuilt
                }
            }
        };
        self.cursor = Some(world.entities.cursor());
        self.previous = Some(scene.clone());
        let stream_limits = match self.stream_limits {
            Some(limits) => limits,
            None => {
                let limits = crate::streaming::settings::Settings::load()?.shared;
                self.stream_limits = Some(limits);
                limits
            }
        };
        Ok(Snapshot {
            region_origin: world.region_origin,
            view_id: ViewId::PRIMARY,
            world_epoch: 0,
            delta_time: 1.0 / 60.0,
            world_time: 0.0,
            stream_limits,
            selected: None,
            stream_adapter: None,
            region_proxies: Default::default(),
            region_holes: Default::default(),
            region_visual_radius: world.regions.as_ref().map(|index| index.visual_radius),
            buffer_atomic64: false,
            reference_draws: {
                static REFERENCE_DRAWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *REFERENCE_DRAWS
                    .get_or_init(|| std::env::var_os("RENDER_LAB_REFERENCE_DRAWS").is_some())
            },
            ray_caps: Default::default(),
            scene,
            materials,
            camera,
            extent,
            temporal: None,
            previous_deformation: None,
        })
    }

    fn rebuild(&mut self, world: &World) -> Result<Arc<RenderScene>> {
        let mut dependencies = Dependencies::default();
        let mut stats = ExtractionStats {
            full_rebuild: true,
            transforms_updated: self.transforms.update(world, self.substep_interpolation)?,
            ..Default::default()
        };
        if self.substep_interpolation {
            self.last_interpolated = world.substep_history.keys().copied().collect();
            self.last_clock_alpha = world.clock_alpha.clone();
        } else {
            self.last_interpolated.clear();
            self.last_clock_alpha.clear();
        }
        let mut meshes = BTreeMap::new();
        for (h, mesh) in world.assets.meshes.iter() {
            let key = MeshId(crate::assets::registry::ASSET_MESH_BASE | h.bits());
            let existing = self
                .previous
                .as_deref()
                .and_then(|scene| scene.meshes.get(&key))
                .filter(|asset| Arc::ptr_eq(&asset.mesh, mesh));
            meshes.insert(
                key,
                existing
                    .cloned()
                    .unwrap_or_else(|| Arc::new(MeshAsset::from_mesh(mesh.clone()))),
            );
        }
        for (h, cluster) in world.assets.clusters.iter() {
            let key = MeshId(crate::assets::registry::ASSET_CLUSTER_BASE | h.bits());
            let existing = self
                .previous
                .as_deref()
                .and_then(|scene| scene.meshes.get(&key))
                .filter(|asset| Arc::ptr_eq(&asset.mesh, &cluster.mesh));
            meshes.insert(
                key,
                existing
                    .cloned()
                    .unwrap_or_else(|| Arc::new(MeshAsset::from_cluster(cluster))),
            );
        }
        self.last_asset_meshes = world.assets.meshes.clone();
        self.last_asset_clusters = world.assets.clusters.clone();
        self.last_asset_textures = world.assets.textures.clone();
        self.last_asset_materials = world.assets.materials.clone();
        let mut geometry_assets = BTreeMap::new();
        let mut render_materials = BTreeMap::new();
        for (h, mat) in world.assets.materials.iter() {
            let key = MaterialId(crate::assets::registry::ASSET_MATERIAL_BASE | h.bits());
            render_materials.insert(key, mat.clone());
        }
        let mut texture_pages = BTreeMap::new();
        let mut textures = BTreeMap::new();
        for (h, tex) in world.assets.textures.iter() {
            let key = crate::assets::registry::ASSET_TEXTURE_BASE | h.bits();
            textures.insert(key, tex.clone());
        }
        let mut skin_indices = BTreeMap::new();
        let mut lights = vec![];
        let mut light_count = 0;
        let previous_scene = self.previous.clone();
        let previous = previous_scene.as_deref();
        let mut instances = Vec::with_capacity(previous.map_or(0, |scene| scene.instances.len()));
        let mut prior_instances = previous
            .into_iter()
            .flat_map(|scene| scene.instances.iter())
            .peekable();
        let mut ordered_ids: Vec<Id> = world.entities.keys().copied().collect();
        ordered_ids.sort_unstable();
        for id in ordered_ids {
            let entity = &world.entities[&id];
            stats.entities_visited += 1;
            if let Some(light) = entity.light.as_deref() {
                light_count += 1;
                self.transforms.row_mut(id).light = true;
                if let Some(render_light) = self.light(id, *light)? {
                    lights.push(render_light);
                }
            }
            if let Some(products) = &entity.geometry_assets {
                products.validate(world)?;
                geometry_assets.insert(id, products.clone());
            }
            if let Some(mesh) = &entity.mesh {
                let key = MeshId(id);
                let existing = previous
                    .and_then(|scene| scene.meshes.get(&key))
                    .filter(|asset| asset.matches(mesh, entity));
                meshes.insert(
                    key,
                    existing
                        .cloned()
                        .unwrap_or_else(|| Arc::new(MeshAsset::from_entity(entity).unwrap())),
                );
            }
            if let Some(material) = entity.resolved_material(world)? {
                if let Some(i) = &entity.material_instance {
                    dependencies
                        .material_users
                        .entry(i.definition)
                        .or_default()
                        .push(id);
                }
                let key = MaterialId(id);
                let prior = previous
                    .and_then(|scene| scene.materials.get(&key))
                    .filter(|old| old.as_ref() == material.as_ref());
                render_materials.insert(
                    key,
                    prior
                        .cloned()
                        .unwrap_or_else(|| Arc::new(material.into_owned())),
                );
            }
            if let Some(texture) = &entity.texture {
                textures.insert(id, texture.clone());
                if let Some(spec) = &entity.texture_pages {
                    spec.validate_tail(texture)?;
                    texture_pages.insert(id, spec.clone());
                }
            }
            let Some(instance) = entity
                .instance
                .as_ref()
                .filter(|_| !world.entities.has_component(id, crate::scene::HIDDEN))
            else {
                continue;
            };
            let mesh = world
                .resolve_mesh(instance.mesh)
                .context("missing render instance mesh")?;
            if let Some(id) = instance.material {
                ensure!(
                    world.resolve_has_material(id),
                    "missing render instance material {id}"
                );
            }
            let (palette, palette_root) =
                if let Some(skin) = entity.skin_binding.filter(|_| !mesh.weights.is_empty()) {
                    let index = if let Some(&index) = skin_indices.get(&skin) {
                        index
                    } else {
                        stats.palettes_updated += usize::from(self.update_palette(world, skin)?);
                        let palette = self.palettes.get_mut(&skin).unwrap();
                        palette.dependency = dependencies.skins.len();
                        stats.palette_joints_examined += palette.slots.len();
                        let index = dependencies.skins.len();
                        if let Some(space) = &palette.space {
                            for (node, row) in space.rows().enumerate() {
                                dependencies
                                    .pose_nodes
                                    .entry(row)
                                    .or_default()
                                    .add((index, node));
                            }
                        } else {
                            for (joint, &slot) in palette.slots.iter().enumerate() {
                                self.transforms.rows[slot].skins.add((index, joint));
                            }
                        }
                        dependencies.skins.push(SkinDependency {
                            id: skin,
                            joint_count: palette.slots.len(),
                            instances: Vec::new(),
                        });
                        skin_indices.insert(skin, index);
                        index
                    };
                    dependencies.skins[index].instances.push(instances.len());
                    let palette = &self.palettes[&skin];
                    (
                        Some(palette.matrices.clone()),
                        palette.space.as_ref().map_or(Mat4::IDENTITY, |space| {
                            self.transforms.rows[space.root].world
                        }),
                    )
                } else {
                    (None, Mat4::IDENTITY)
                };
            let transform = self.transforms.row_mut(id);
            transform.instance = Some(instances.len());
            world.validate_geometry_binding(entity, instance.geometry_assets)?;
            let next = RenderInstance::from_entity(
                &world.entities,
                entity,
                transform,
                world.entities.incarnation(id),
                palette,
                palette_root,
            );
            while prior_instances.peek().is_some_and(|prior| prior.id < id) {
                prior_instances.next();
            }
            let match_prior = prior_instances
                .next_if(|prior| prior.id == id)
                .filter(|prior| {
                    prior.geometry_assets == next.geometry_assets
                        && prior.mesh == next.mesh
                        && prior.material == next.material
                        && prior.incarnation == next.incarnation
                        && prior.transform_version == next.transform_version
                        && prior.appearance == next.appearance
                        && prior.outline == next.outline
                        && prior.emitter == next.emitter
                        && prior.regional_hlod == next.regional_hlod
                        && prior.receiver_only == next.receiver_only
                        && prior.skin == next.skin
                        && prior.palette_root == next.palette_root
                        && same_arc(&prior.palette, &next.palette)
                });
            instances.push(match_prior.cloned().unwrap_or_else(|| {
                stats.instances_updated += 1;
                Arc::new(next)
            }));
        }
        self.palettes.retain(|id, _| skin_indices.contains_key(id));
        for (&key, spec) in self.registry.iter() {
            if spec.key == key
                && let Some(&id) = world.entities.component_owners(key).first()
            {
                dependencies
                    .components
                    .insert(spec.key, ComponentOwner::new(id));
            }
        }
        let mut components = ComponentOutputs::default();
        for (key, owner) in &mut dependencies.components {
            owner.refresh(self.registry[key], world, &self.transforms, &mut components)?;
        }
        let region_bindings: Vec<crate::render::clusters::RegionClusterBinding> = world
            .first_raw_component(crate::render::clusters::REGION_BINDINGS_SETTING)
            .map(|(_, v)| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        let routes = Arc::new(GeometryRoutes::new(
            &instances,
            &meshes,
            &render_materials,
            &region_bindings,
            previous.map(|p| p.routes.as_ref()),
        )?);
        let mut model_records = vec![[0; 24]; routes.model_capacity];
        for i in &instances {
            model_records[routes.model_slots[&i.id]] = i.gpu_model();
        }
        let models = crate::rdg::rows::Rows::new(&model_records);
        dependencies.light_count = light_count;
        let has_lights = light_count != 0;
        let scene = Arc::new(RenderScene {
            image_inks: instances
                .iter()
                .filter(|i| i.appearance.image_ink())
                .count(),
            registry: SnapshotRegistry(self.registry.clone()),
            routes,
            models,
            geometry_revision: if geometry_assets.is_empty() {
                0
            } else {
                next_geometry_revision()
            },
            geometry_assets: Arc::new(geometry_assets),
            meshes: Arc::new(meshes),
            materials: Arc::new(render_materials),
            texture_pages: super::material::streamed::Library::reuse(
                texture_pages,
                previous.map(|s| &s.texture_pages),
            ),
            textures: Arc::new(textures),
            instances: Arc::new(InstancePages::new(instances)),
            lights: previous
                .filter(|s| s.lights.present == has_lights && s.lights.entries == lights)
                .map(|s| s.lights.clone())
                .unwrap_or_else(|| Arc::new(SceneLights::new(has_lights, lights))),
            components: Arc::new(components),
            stats,
            mesh_cache: previous
                .map(|scene| scene.mesh_cache.clone())
                .unwrap_or_default(),
            atlas_cache: previous
                .map(|scene| scene.atlas_cache.clone())
                .unwrap_or_default(),
        });
        let roots = dependencies
            .skins
            .iter()
            .filter_map(|s| self.palettes[&s.id].space.as_ref().map(|space| space.root))
            .collect::<Vec<_>>();
        self.transforms.configure_pose_interiors(&roots);
        self.pending_visual = false;
        self.dependencies = dependencies;
        Ok(scene)
    }

    fn light(&self, id: Id, light: Light) -> Result<Option<RenderLight>> {
        let world = self.transforms.get(id).unwrap().world;
        light
            .validate(world)
            .with_context(|| format!("light entity {id}"))?;
        Ok(
            (light.enabled && light.intensity > 0. && light.color.iter().any(|&c| c > 0.))
                .then(|| RenderLight::extract(id, light, world)),
        )
    }

    fn update_palette(&mut self, world: &World, id: Id) -> Result<bool> {
        let skin = world.resolve_skin(id).context("missing skin binding")?;
        ensure!(
            skin.joints.len() == skin.inverse_bind.len(),
            "invalid skin palette"
        );
        let mut slots = Vec::with_capacity(skin.joints.len());
        let mut joints = Vec::with_capacity(skin.joints.len());
        for joint in &skin.joints {
            let &slot = self
                .transforms
                .slots
                .get(joint)
                .context("missing skin joint")?;
            slots.push(slot);
            joints.push((*joint, self.transforms.rows[slot].version));
        }
        let space = PoseSpace::bind(world, &self.transforms, &slots);
        let matrices: Arc<[Mat4]> = if let Some(space) = &space {
            space.initial(&skin.inverse_bind)
        } else {
            slots
                .iter()
                .zip(&skin.inverse_bind)
                .map(|(&slot, &inverse)| self.transforms.rows[slot].world * inverse)
                .collect()
        };
        let prior = self.palettes.get(&id).filter(|p| *p.matrices == *matrices);
        let changed = prior.is_none();
        let matrices = prior.map_or(matrices, |p| p.matrices.clone());
        self.palettes.insert(
            id,
            Palette {
                dependency: 0,
                space,
                slots,
                joints,
                inverse_bind: skin.inverse_bind.clone(),
                matrices,
            },
        );
        Ok(changed)
    }
}
