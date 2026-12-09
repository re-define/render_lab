use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};
pub mod assets;
mod changes;
mod entity_rows;
pub mod hooks;
pub mod id;
pub mod keys;
pub(crate) use changes::{
    Cursor as ChangeCursor, PreviousTyped, PublishedPose, Write as EntityWrite,
};
pub use changes::{Entities, LocalPose, PoseLayout};
pub use entity_rows::{EntityRows, EntitySlot, SlotMeta, StorageGroup};
pub use hooks::{
    MotionPolicyHook, PlacementRebaseHook, ResourceRebaser, SpatialResource, WorldRebaseHook,
    WorldValidator,
};
mod component_set;
pub use component_set::ComponentSet;
mod components;
mod geometry_assets;
pub(crate) mod pool;
pub mod regions;
mod texture;
pub use geometry_assets::{GeometryAssets, LocalBounds};
pub use texture::{TAIL, TILE, TexturePages, TileFormat};
mod gi;
mod material;
pub use material::{
    AlphaMode, Material, MaterialDefinition, MaterialInstance, MaterialParameters, PbrMap, Shading,
    SurfaceMaps,
};
mod light;
mod motion_policy;
pub use gi::{GiHitMaterial, GiHitModel, GiNode, GiTexture};
pub use light::{Light, LightKind};
pub(crate) use motion_policy::RootWriter;
pub use motion_policy::{MOTION_POLICY, Mobility, MotionPolicy, PhysicsParticipation};

mod tick;
pub use tick::{ClockCheckpoint, TickRate};
pub type Id = u64;
pub const EMITTER: &str = "lab.lighting.emitter";
pub const ORDINARY: &str = "lab.cluster_lod.ordinary";
pub const HIDDEN: &str = "lab.render.hidden";

/// Multiplicative (Fibonacci) hasher for dense `u64` entity IDs. Not DoS resistant; only
/// used for transient per-substep maps whose keys come from the simulation itself.
#[derive(Default, Clone, Copy)]
pub(crate) struct IdHasher(u64);
impl std::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u64(&mut self, id: u64) {
        self.0 = (self.0 ^ id).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
pub(crate) type IdMap<V> =
    std::collections::HashMap<Id, V, std::hash::BuildHasherDefault<IdHasher>>;
/// Transform at the start of the latest fixed substep for entities written during it, keyed by
/// the clock that wrote them. Stored as raw `Mat4` so simulation commits never pay for TRS
/// decomposition unless render interpolation actually samples the entity.
pub(crate) type SubstepHistory = IdMap<(&'static str, Mat4)>;

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct SurfaceVertices {
    pub secondary_uv: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
}
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub normals: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

impl Mesh {
    pub(crate) fn validate_streams(&self, id: Id) -> Result<()> {
        let n = self.positions.len();
        ensure!(
            self.indices.len().is_multiple_of(3) && self.indices.iter().all(|&i| (i as usize) < n),
            "entity {id}: invalid triangle indices"
        );
        ensure!(
            [
                self.normals.len(),
                self.uv.len(),
                self.joints.len(),
                self.weights.len()
            ]
            .iter()
            .all(|&l| l == 0 || l == n)
                && self.joints.len() == self.weights.len(),
            "entity {id}: inconsistent vertex streams"
        );
        Ok(())
    }
    pub fn edges(&self) -> Vec<Edge> {
        let mut edges: BTreeMap<[u32; 2], Vec<u32>> = BTreeMap::new();
        for (face, tri) in self.indices.chunks_exact(3).enumerate() {
            for j in 0..3 {
                let mut edge = [tri[j], tri[(j + 1) % 3]];
                edge.sort();
                edges.entry(edge).or_default().push(face as u32);
            }
        }
        edges
            .into_iter()
            .map(|(vertices, faces)| Edge { vertices, faces })
            .collect()
    }
}
// Each cluster indexes the base mesh. Optional hierarchy and adjacency are independent components.
#[derive(Clone, Serialize, Deserialize)]
pub struct Meshlet {
    pub triangles: Vec<u32>,
    pub refined_group: Option<u32>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct ClusterNode {
    pub meshlets: Vec<u32>,
    pub center: [f32; 3],
    pub radius: f32,
    pub error: f32,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Edge {
    pub vertices: [u32; 2],
    pub faces: Vec<u32>,
}
/// Rest-space rig for procedural foliage and its optional distant representation.
#[derive(Clone, Serialize, Deserialize)]
pub struct PlantGeometry {
    pub bones: Vec<PlantBone>,
    pub displacement_bound: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voxel_cell_size: Option<f32>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct PlantBone {
    pub parent: Option<u16>,
    pub pivot: [f32; 3],
    pub bend: f32,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
impl Texture {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.width > 0
                && self.height > 0
                && (self.width as usize)
                    .checked_mul(self.height as usize)
                    .and_then(|n| n.checked_mul(4))
                    == Some(self.rgba.len()),
            "invalid texture extent"
        );
        Ok(())
    }
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Skin {
    pub joints: Vec<Id>,
    pub inverse_bind: Vec<Mat4>,
}
#[derive(Clone, Serialize, Deserialize)]
pub enum Interpolation {
    Step,
    Linear,
    CubicSpline,
}
#[derive(Clone, Serialize, Deserialize)]
pub enum TrackValues {
    Translation(Vec<[f32; 3]>),
    Rotation(Vec<[f32; 4]>),
    Scale(Vec<[f32; 3]>),
    MorphWeights(Vec<f32>),
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Track {
    pub target: Id,
    pub times: Vec<f32>,
    pub values: TrackValues,
    pub interpolation: Interpolation,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ink {
    #[default]
    Inherit,
    On,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum InkStyle {
    Edges = 1,
    Hull = 2,
    Quad = 3,
    Image = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Appearance {
    /// Linear RGB multiplier, stored independently from the shared material.
    pub tint: [u8; 3],
    pub ink: Ink,
    pub style: Option<InkStyle>,
}
impl Default for Appearance {
    fn default() -> Self {
        Self {
            tint: [255; 3],
            ink: Ink::Inherit,
            style: None,
        }
    }
}
impl Appearance {
    pub fn ink_enabled(self, inherited: bool) -> bool {
        match self.ink {
            Ink::Inherit => inherited,
            Ink::On => true,
            Ink::Off => false,
        }
    }
    pub(crate) fn image_ink(self) -> bool {
        (self.style == Some(InkStyle::Image) && self.ink != Ink::Off)
            || (self.style.is_none() && self.ink == Ink::On)
    }
    pub(crate) fn gpu(self, id: Id) -> [u32; 4] {
        let [r, g, b] = self.tint;
        [
            u32::from_le_bytes([r, g, b, 255]),
            id as u32,
            (id >> 32) as u32,
            (match self.ink {
                Ink::Inherit => 0,
                Ink::On => 1,
                Ink::Off => 2,
            }) | (self.style.map_or(0, |s| s as u32) << 2),
        ]
    }
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Instance {
    pub mesh: Id,
    /// Entity containing the shared geometry-derived products for this instance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry_assets: Option<Id>,
    pub material: Option<Id>,
    pub outline: bool,
    #[serde(default, skip_serializing_if = "Appearance::is_default")]
    pub appearance: Appearance,
}
// Save a row with either its raw components or a borrowed view of its typed columns.
// Both paths must have exactly the same fields, order and omission rules.
macro_rules! entity_fields {
    ($( $(#[$attr:meta])* $name:ident: $ty:ty, )*) => {
        #[derive(Clone, Default, Serialize, Deserialize)]
        #[serde(default)]
        pub struct Entity {
            $( $(#[$attr])* pub $name: $ty, )*
            pub components: ComponentSet,
        }

        impl Entity {
            fn serialize_with_components<S: serde::Serializer>(
                &self, components: impl Serialize, serializer: S,
            ) -> Result<S::Ok, S::Error> {
                #[derive(Serialize)]
                struct Row<'a, C> {
                    $( $(#[$attr])* $name: &'a $ty, )*
                    components: C,
                }
                Row { $( $name: &self.$name, )* components }.serialize(serializer)
            }
        }
    };
}
entity_fields! {
    name: String,
    parent: Option<Id>,
    local: Mat4,
    instance: Option<Instance>,
    mesh: Option<Arc<Mesh>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    surface_vertices: Option<Arc<SurfaceVertices>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    geometry_assets: Option<Arc<GeometryAssets>>,
    texture: Option<Arc<Texture>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    texture_pages: Option<Arc<TexturePages>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    material: Option<Box<MaterialDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    material_instance: Option<Box<MaterialInstance>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    light: Option<Box<Light>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skin: Option<Box<Skin>>,
    skin_binding: Option<Id>,
    animation: Option<Arc<Vec<Track>>>,
    meshlets: Option<Arc<Vec<Meshlet>>>,
    hierarchy: Option<Arc<Vec<ClusterNode>>>,
    topology: Option<Arc<Vec<Edge>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    plant: Option<Arc<PlantGeometry>>,
}
impl Entity {
    /// Remap all internal entity and asset ID references on this entity using `map`,
    /// then invoke registered default prefab/reference hooks (e.g. animation playback bindings).
    pub fn remap_ids(&mut self, map: &dyn Fn(Id) -> Id) -> Result<()> {
        self.parent = self.parent.map(map);
        self.skin_binding = self.skin_binding.map(map);
        if let Some(g) = &mut self.geometry_assets {
            let g = Arc::make_mut(g);
            g.source_mesh = map(g.source_mesh);
            g.shadow_mesh = g.shadow_mesh.map(map);
        }
        if let Some(i) = &mut self.material_instance {
            i.definition = map(i.definition);
            i.parameters.texture = i.parameters.texture.map(map);
            i.parameters.emissive = i.parameters.emissive.map(map);
            i.parameters.normal = i.parameters.normal.map(map);
            if let Some(p) = &mut i.parameters.pbr_map {
                p.remap(map);
            }
        }
        if let Some(m) = &mut self.material {
            m.texture = m.texture.map(map);
            m.surface.normal = m.surface.normal.map(map);
            m.surface.emissive = m.surface.emissive.map(map);
            if let Some(p) = &mut m.pbr_map {
                p.remap(map);
            }
            m.gi_hit.remap_textures(map);
        }
        if let Some(s) = &mut self.skin {
            for j in &mut s.joints {
                *j = map(*j);
            }
        }
        if let Some(tracks) = &mut self.animation {
            for t in Arc::make_mut(tracks) {
                t.target = map(t.target);
            }
        }
        if let Some(i) = &mut self.instance {
            i.mesh = map(i.mesh);
            i.material = i.material.map(map);
            i.geometry_assets = i.geometry_assets.map(map);
        }
        crate::scene::hooks::run_default_prefab_references(self, map)
    }
}

impl Instance {
    pub fn new(mesh: Id, material: Option<Id>) -> Self {
        Self {
            mesh,
            geometry_assets: None,
            material,
            outline: false,
            appearance: Default::default(),
        }
    }
}
/// Semantic IDs survive an archive. Within a running world a reused ID denotes a new entity.
#[derive(Clone, Copy, Default)]
enum ControlTarget {
    #[default]
    Automatic,
    Released,
    Entity {
        id: Id,
        incarnation: u64,
    },
}

impl<'de> Deserialize<'de> for ControlTarget {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Ok(Option::<Id>::deserialize(d)?
            .map_or(Self::Released, |id| Self::Entity { id, incarnation: 0 }))
    }
}

#[derive(Clone, Default)]
pub(crate) struct RegionRuntime {
    blocked: std::collections::BTreeSet<Id>,
    actor_owners: BTreeMap<Id, [i64; 2]>,
    actor_members: BTreeMap<[i64; 2], std::collections::BTreeSet<Id>>,
    rebase_hooks: Vec<regions::RebaseRoot>,
    prefab_references: Vec<regions::PrefabReferences>,
    proxy_motion: Vec<regions::ProxyMotion>,
    live: entity_rows::IdRows<regions::LiveRow>,
    visual_rows: std::collections::BTreeSet<Id>,
    pub(crate) waiting: bool,
    pub(crate) track_stream_deltas: bool,
    pub(crate) stream_deltas: Vec<regions::RegionStreamDelta>,
}

#[derive(Clone, Deserialize)]
pub struct World {
    version: u32,
    #[serde(default)]
    pub regions: Option<Arc<regions::WorldIndex>>,
    #[serde(default)]
    pub region_origin: [i64; 2],
    #[serde(default)]
    region_changes: Arc<regions::Changes>,
    #[serde(default)]
    region_dirty_cells: std::collections::BTreeSet<[i64; 2]>,
    #[serde(skip)]
    pub(crate) partition: RegionRuntime,
    /// Simulation seconds at the current dispatch, or the accepted boundary between ticks.
    #[serde(default)]
    pub(crate) time_seconds: f64,
    #[serde(default)]
    pub(crate) clocks: BTreeMap<String, ClockCheckpoint>,
    #[serde(default)]
    control_target: ControlTarget,
    /// Root providers installed by the application while restoring or configuring a scene.
    #[serde(skip)]
    pub(crate) motion_writers: &'static [RootWriter],
    pub entities: Entities,
    #[serde(skip)]
    binding_edits: BTreeMap<&'static str, u64>,
    #[serde(skip)]
    pub(crate) assets: Arc<assets::WorldAssets>,
    #[serde(skip)]
    pub(crate) substep_history: Arc<SubstepHistory>,
    #[serde(skip)]
    pub(crate) clock_alpha: BTreeMap<&'static str, f32>,
    #[serde(skip)]
    pub(crate) simulation_resources: BTreeMap<&'static str, Arc<dyn std::any::Any + Send + Sync>>,
    #[serde(skip)]
    pub(crate) resource_rebasers: BTreeMap<&'static str, ResourceRebaser>,
}
impl Default for World {
    fn default() -> Self {
        Self {
            version: 1,
            regions: None,
            region_origin: [0; 2],
            partition: Default::default(),
            region_changes: Default::default(),
            region_dirty_cells: Default::default(),
            time_seconds: 0.,
            motion_writers: &[],
            clocks: Default::default(),
            control_target: ControlTarget::Automatic,
            entities: Entities::default(),
            binding_edits: Default::default(),
            assets: Default::default(),
            substep_history: Default::default(),
            clock_alpha: Default::default(),
            simulation_resources: Default::default(),
            resource_rebasers: Default::default(),
        }
    }
}
impl World {
    pub fn time_seconds(&self) -> f64 {
        self.time_seconds
    }

    pub fn assets(&self) -> &assets::WorldAssets {
        &self.assets
    }

    pub fn assets_mut(&mut self) -> &mut assets::WorldAssets {
        Arc::make_mut(&mut self.assets)
    }
    /// True when regional partition handoff is waiting and `clock_name` is a paused contact clock.
    pub fn is_clock_paused(&self, clock_name: &str) -> bool {
        self.partition.waiting
            && self
                .regions
                .as_ref()
                .is_some_and(|i| i.contact_clocks.iter().any(|n| n == clock_name))
    }
    /// Resolve a mesh reference from either `WorldAssets` (streamed visual meshes/clusters)
    /// or a traditional mesh entity row.
    pub fn resolve_mesh(&self, id: Id) -> Option<&Arc<Mesh>> {
        use assets::{ASSET_CLUSTER_BASE, ASSET_MESH_BASE, ASSET_NAMESPACE_MASK, AssetHandle};
        match id & ASSET_NAMESPACE_MASK {
            ASSET_MESH_BASE => self.assets.meshes.get_arc(AssetHandle::from_bits(id)),
            ASSET_CLUSTER_BASE => self
                .assets
                .clusters
                .get_arc(AssetHandle::from_bits(id))
                .map(|c| &c.mesh),
            _ => self.entities.get(&id).and_then(|e| e.mesh.as_ref()),
        }
    }
    /// Resolve a texture reference from either `WorldAssets::textures` or an entity row.
    pub fn resolve_texture(&self, id: Id) -> Option<&Arc<Texture>> {
        use assets::{ASSET_SUBNAMESPACE_MASK, ASSET_TEXTURE_BASE, AssetHandle};
        if (id & ASSET_SUBNAMESPACE_MASK) == ASSET_TEXTURE_BASE {
            self.assets.textures.get_arc(AssetHandle::from_bits(id))
        } else {
            self.entities.get(&id).and_then(|e| e.texture.as_ref())
        }
    }
    /// Resolve a material definition from either `WorldAssets::materials` or an entity row.
    pub fn resolve_material(&self, id: Id) -> Option<&Material> {
        use assets::{ASSET_MATERIAL_BASE, ASSET_SUBNAMESPACE_MASK, AssetHandle};
        if (id & ASSET_SUBNAMESPACE_MASK) == ASSET_MATERIAL_BASE {
            self.assets.materials.get(AssetHandle::from_bits(id))
        } else {
            self.entities.get(&id).and_then(|e| e.material.as_deref())
        }
    }
    /// Whether `id` resolves to a valid material (pooled definition or entity material/instance).
    pub fn resolve_has_material(&self, id: Id) -> bool {
        use assets::{ASSET_MATERIAL_BASE, ASSET_SUBNAMESPACE_MASK, AssetHandle};
        if (id & ASSET_SUBNAMESPACE_MASK) == ASSET_MATERIAL_BASE {
            self.assets
                .materials
                .get(AssetHandle::from_bits(id))
                .is_some()
        } else {
            self.entities.get(&id).is_some_and(Entity::has_material)
        }
    }
    /// Resolve a skin definition from either `WorldAssets::skins` or an entity row.
    pub fn resolve_skin(&self, id: Id) -> Option<&Skin> {
        use assets::{ASSET_SKIN_BASE, ASSET_SUBNAMESPACE_MASK, AssetHandle};
        if (id & ASSET_SUBNAMESPACE_MASK) == ASSET_SKIN_BASE {
            self.assets.skins.get(AssetHandle::from_bits(id))
        } else {
            self.entities.get(&id).and_then(|e| e.skin.as_deref())
        }
    }
    /// Resolve an animation clip from either `WorldAssets::animations` or an entity row.
    pub fn resolve_animation(&self, id: Id) -> Option<&Arc<Vec<Track>>> {
        use assets::{ASSET_ANIMATION_BASE, ASSET_SUBNAMESPACE_MASK, AssetHandle};
        if (id & ASSET_SUBNAMESPACE_MASK) == ASSET_ANIMATION_BASE {
            self.assets.animations.get_arc(AssetHandle::from_bits(id))
        } else {
            self.entities.get(&id).and_then(|e| e.animation.as_ref())
        }
    }
    /// Dense typed query over all entities currently hydrated in typed column `key`.
    pub fn query_typed<'a, T: 'static>(
        &'a self,
        key: &'static str,
    ) -> Result<Box<dyn Iterator<Item = (Id, &'a T)> + 'a>> {
        self.entities.query_typed::<T>(key)
    }
    /// Dense typed join over all entities hydrated in both columns `key_a` and `key_b`.
    pub fn query_typed_pair<'a, A: 'static, B: 'static>(
        &'a self,
        key_a: &'static str,
        key_b: &'static str,
    ) -> Result<Box<dyn Iterator<Item = (Id, &'a A, &'a B)> + 'a>> {
        self.entities.query_typed_pair::<A, B>(key_a, key_b)
    }
    pub(crate) fn has_cluster_or_plant_mesh(&self, id: Id) -> bool {
        use assets::{ASSET_CLUSTER_BASE, ASSET_NAMESPACE_MASK};
        if (id & ASSET_NAMESPACE_MASK) == ASSET_CLUSTER_BASE {
            return true;
        }
        self.entities
            .get(&id)
            .is_some_and(|e| e.plant.is_some() || e.hierarchy.is_some())
    }

    pub(crate) fn interpolated_local(&self, id: Id, enabled: bool) -> Mat4 {
        let curr = self.entities[&id].local;
        if !enabled {
            return curr;
        }
        let Some(&(clock, prev_mat)) = self.substep_history.get(&id) else {
            return curr;
        };
        let Some(&alpha) = self.clock_alpha.get(clock) else {
            return curr;
        };
        blend_local_mat4(prev_mat, curr, alpha)
    }
}

fn blend_local_mat4(prev: Mat4, curr: Mat4, alpha: f32) -> Mat4 {
    let t = alpha.clamp(0., 1.);
    if t <= 0. {
        return prev;
    }
    if t >= 1. {
        return curr;
    }
    let (ps, pr, pt) = prev.to_scale_rotation_translation();
    let (cs, cr, ct) = curr.to_scale_rotation_translation();
    let pr = pr.normalize();
    let mut cr = cr.normalize();
    if pr.dot(cr) < 0. {
        cr = -cr;
    }
    Mat4::from_scale_rotation_translation(ps.lerp(cs, t), pr.slerp(cr, t), pt.lerp(ct, t))
}

impl World {
    /// Absent selects the default driver. Explicit null keeps input released, including in archives.
    pub(crate) fn control_selection(&self) -> Option<Option<Id>> {
        match self.control_target {
            ControlTarget::Automatic => None,
            ControlTarget::Released => Some(None),
            ControlTarget::Entity { id, incarnation } => Some(
                (self.entities.contains_key(&id) && self.entities.incarnation(id) == incarnation)
                    .then_some(id),
            ),
        }
    }
    pub(crate) fn select_control_target(&mut self, id: Option<Id>) {
        self.control_target = id.map_or(ControlTarget::Released, |id| ControlTarget::Entity {
            id,
            incarnation: self.entities.incarnation(id),
        });
    }
    pub fn spawn(&mut self, e: Entity) -> Id {
        let id = self
            .entities
            .max_global_id()
            .map_or(1, |k| k.checked_add(1).expect("entity IDs exhausted"));
        assert!(id < regions::FIRST, "persistent entity IDs exhausted");
        self.entities.insert(id, e);
        id
    }
    pub fn validate(&self) -> Result<()> {
        self.validate_regions()?;
        ensure!(
            self.version == 1,
            "unsupported scene version {}",
            self.version
        );
        ensure!(
            self.time_seconds.is_finite() && self.time_seconds >= 0.,
            "invalid world simulation time"
        );
        for (name, clock) in &self.clocks {
            ensure!(!name.is_empty(), "empty simulation clock name");
            clock.validate()?;
        }
        hooks::run_default_validators(self)?;
        let transforms = self.transforms()?;
        for (&id, e) in &self.entities {
            if let Some(spec) = &e.texture_pages {
                let tail = e
                    .texture
                    .as_ref()
                    .context("virtual texture requires resident tail")?;
                spec.validate_tail(tail)
                    .with_context(|| format!("entity {id} virtual texture"))?;
            }
            if let Some(v) = &e.surface_vertices {
                let n = e
                    .mesh
                    .as_ref()
                    .context("surface vertices require a mesh")?
                    .positions
                    .len();
                ensure!(
                    [v.secondary_uv.len(), v.tangents.len()]
                        .iter()
                        .all(|&l| l == 0 || l == n)
                        && v.secondary_uv
                            .iter()
                            .flatten()
                            .chain(v.tangents.iter().flatten())
                            .all(|v| v.is_finite()),
                    "invalid surface vertices on mesh {id}"
                );
            }
            if let Some(light) = e.light.as_deref() {
                light
                    .validate(transforms[&id])
                    .with_context(|| format!("light entity {id}"))?;
            }
            if let Some(asset) = &e.geometry_assets {
                asset
                    .validate(self)
                    .with_context(|| format!("geometry asset {id}"))?;
            }
            if let Some(i) = &e.instance {
                self.validate_geometry_binding(e, i.geometry_assets)?;
                ensure!(
                    self.resolve_mesh(i.mesh).is_some(),
                    "entity {id}: missing mesh"
                );
                if let Some(m) = i.material {
                    ensure!(
                        self.resolve_has_material(m),
                        "entity {id}: missing material"
                    );
                }
            }
            if let Some(m) = e.resolved_material(self)? {
                m.validate(self)
                    .with_context(|| format!("entity {id} material"))?;
            }
            if let Some(t) = &e.texture {
                t.validate().with_context(|| format!("entity {id}"))?;
            }
            if let Some(m) = &e.mesh {
                m.validate_streams(id)?;
            }
            if let Some(s) = &e.skin {
                ensure!(
                    s.joints.len() == s.inverse_bind.len()
                        && s.joints.iter().all(|j| self.entities.contains_key(j)),
                    "entity {id}: invalid skin"
                );
            }
            if let Some(plant) = &e.plant {
                let mesh = e.mesh.as_ref().context("plant rig requires a mesh")?;
                ensure!(
                    !plant.bones.is_empty()
                        && plant.bones.len() <= 64
                        && (0. ..=64.).contains(&plant.displacement_bound)
                        && plant.bones.iter().enumerate().all(|(i, b)| b
                            .parent
                            .is_none_or(|p| usize::from(p) < i)
                            && b.pivot.iter().all(|v| v.is_finite())
                            && (0. ..=0.5).contains(&b.bend)),
                    "entity {id}: invalid plant rig"
                );
                ensure!(
                    mesh.joints.len() == mesh.positions.len()
                        && mesh
                            .joints
                            .iter()
                            .zip(&mesh.weights)
                            .all(
                                |(j, w)| j.iter().zip(w).all(|(&joint, &weight)| weight == 0.
                                    || ((0. ..=1.).contains(&weight)
                                        && usize::from(joint) < plant.bones.len()))
                                    && (w.iter().sum::<f32>() - 1.).abs() < 0.0001
                            ),
                    "entity {id}: invalid plant weights"
                );
                ensure!(
                    plant
                        .voxel_cell_size
                        .is_none_or(|size| (0.001..=16.).contains(&size)),
                    "entity {id}: invalid plant voxel size"
                );
            }
            if let Some(s) = e.skin_binding {
                ensure!(self.resolve_skin(s).is_some(), "entity {id}: missing skin");
            }
            if let Some(tracks) = &e.animation {
                for track in tracks.iter() {
                    ensure!(
                        self.entities.contains_key(&track.target)
                            && !track.times.is_empty()
                            && track.times.iter().all(|t| t.is_finite() && *t >= 0.)
                            && track.times.windows(2).all(|t| t[1] > t[0]),
                        "invalid animation target or time"
                    );
                    let count = track.times.len()
                        * if matches!(track.interpolation, Interpolation::CubicSpline) {
                            3
                        } else {
                            1
                        };
                    ensure!(
                        match &track.values {
                            TrackValues::Rotation(v) => v.len() == count,
                            TrackValues::Translation(v) | TrackValues::Scale(v) => v.len() == count,
                            TrackValues::MorphWeights(v) =>
                                v.len() >= count && v.len() % count == 0,
                        },
                        "invalid keyframe count"
                    );
                }
            }
            if let Some(clusters) = &e.meshlets {
                let m = e.mesh.as_ref().context("meshlets require a base mesh")?;
                ensure!(
                    clusters
                        .iter()
                        .flat_map(|c| &c.triangles)
                        .all(|&t| (t as usize) < m.indices.len() / 3),
                    "invalid meshlet triangle"
                );
            }
            if let Some(nodes) = &e.hierarchy {
                let clusters = e
                    .meshlets
                    .as_ref()
                    .context("cluster hierarchy requires meshlets")?;
                let mut owned = vec![false; clusters.len()];
                for (index, node) in nodes.iter().enumerate() {
                    for &c in &node.meshlets {
                        let cluster = clusters.get(c as usize).context("invalid meshlet ID")?;
                        ensure!(
                            !std::mem::replace(&mut owned[c as usize], true)
                                && cluster.refined_group.is_none_or(|i| (i as usize) < index),
                            "invalid cluster DAG"
                        );
                    }
                }
                ensure!(owned.iter().all(|&v| v), "unowned meshlet");
            }
            if let Some(edges) = &e.topology {
                let m = e.mesh.as_ref().context("topology requires a mesh")?;
                ensure!(
                    edges.iter().all(|x| x
                        .vertices
                        .iter()
                        .all(|&v| (v as usize) < m.positions.len())
                        && x.faces.iter().all(|&f| (f as usize) < m.indices.len() / 3)),
                    "invalid edge adjacency"
                );
            }
        }
        Ok(())
    }
    /// Resolve one hierarchy chain without building the transform table for unrelated entities.
    pub fn world_transform(&self, id: Id) -> Result<Mat4> {
        let mut model = Mat4::IDENTITY;
        let mut at = Some(id);
        let mut count = 0;
        while let Some(id) = at {
            let entity = self.entities.get(&id).context("missing transform node")?;
            model = entity.local * model;
            at = entity.parent;
            count += 1;
            ensure!(
                count <= self.entities.len(),
                "transform hierarchy cycle at {id}"
            );
        }
        ensure!(model.is_finite(), "non-finite transform at entity {id}");
        Ok(model)
    }
    pub fn transforms(&self) -> Result<BTreeMap<Id, Mat4>> {
        let mut output = BTreeMap::new();
        for id in self.transform_order()? {
            let entity = &self.entities[&id];
            let parent = entity.parent.map_or(Mat4::IDENTITY, |p| output[&p]);
            let model = parent * entity.local;
            ensure!(model.is_finite(), "non-finite transform at entity {id}");
            output.insert(id, model);
        }
        Ok(output)
    }
    pub(crate) fn transform_order(&self) -> Result<Vec<Id>> {
        let mut order = Vec::with_capacity(self.entities.len());
        let mut placed = BTreeSet::new();
        for &id in self.entities.keys() {
            let mut path = Vec::new();
            let mut seen = BTreeSet::new();
            let mut at = Some(id);
            while let Some(i) = at {
                if placed.contains(&i) {
                    break;
                }
                ensure!(seen.insert(i), "transform hierarchy cycle at {i}");
                let e = self.entities.get(&i).context("missing parent")?;
                path.push(i);
                at = e.parent;
            }
            for i in path.into_iter().rev() {
                placed.insert(i);
                order.push(i);
            }
        }
        Ok(order)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        self.save_with_clocks(path, &self.clocks)
    }

    pub(crate) fn save_with_clocks(
        &self,
        path: &Path,
        clocks: &BTreeMap<String, ClockCheckpoint>,
    ) -> Result<()> {
        self.validate()?;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut regions = self.regions.clone();
        if let Some(index) = &mut regions {
            if index.has_inline_pages() {
                Arc::make_mut(index).package_page_directory()?;
            }
            index.export(dir)?;
        }
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        {
            let mut writer = std::io::BufWriter::new(file.as_file_mut());
            self.serialize_with_clocks(
                clocks,
                regions.as_deref(),
                &mut serde_json::Serializer::new(&mut writer),
            )?;
            std::io::Write::flush(&mut writer)?;
        }
        file.as_file().sync_all()?;
        file.persist(path)?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let mut world: Self =
            serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(path)?))?;
        if let Some(index) = &mut world.regions {
            Arc::make_mut(index).relocate(path.parent().unwrap_or(Path::new(".")))?;
        }
        world.validate()?;
        Ok(world)
    }
    pub fn demo() -> Self {
        let mut w = Self::default();
        let mesh = w.spawn(Entity {
            name: "Octahedron".into(),
            mesh: Some(Arc::new(Mesh {
                positions: vec![
                    [0., 1., 0.],
                    [1., 0., 0.],
                    [0., 0., 1.],
                    [-1., 0., 0.],
                    [0., 0., -1.],
                    [0., -1., 0.],
                ],
                indices: vec![
                    0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4, 5, 1, 2, 5, 2, 3, 5, 3, 4, 5, 4, 1,
                ],
                normals: vec![],
                uv: vec![],
                joints: vec![],
                weights: vec![],
            })),
            ..Default::default()
        });
        let geometry = w.entities.get_mut(&mesh).unwrap();
        geometry.topology = Some(Arc::new(geometry.mesh.as_ref().unwrap().edges()));
        for (x, shading, color) in [
            (-1.1, Shading::Pbr, [0.2, 0.57, 0.92, 1.]),
            (1.1, Shading::Toon, [0.95, 0.42, 0.15, 1.]),
        ] {
            let material = w.spawn(Entity {
                material: Some(Box::new(Material {
                    shading: shading.clone(),
                    base_color: color,
                    ..Default::default()
                })),
                ..Default::default()
            });
            w.spawn(Entity {
                name: "Specimen".into(),
                local: Mat4::from_translation(Vec3::X * x),
                instance: Some(Instance {
                    outline: shading == Shading::Toon,
                    ..Instance::new(mesh, Some(material))
                }),
                ..Default::default()
            });
        }
        w
    }
}

#[cfg(test)]
mod entity_layout_tests {
    use super::*;

    #[test]
    fn entity_is_compact_and_preserves_legacy_null_archive_round_trip() -> Result<()> {
        assert!(
            std::mem::size_of::<Entity>() <= 288,
            "Entity grew to {} bytes; keep cold payloads boxed",
            std::mem::size_of::<Entity>()
        );
        // Legacy archives emitted `"material": null` and `"skin": null`.
        let legacy = r#"{"name":"legacy","parent":null,"local":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],"instance":null,"mesh":null,"texture":null,"material":null,"skin":null,"skin_binding":null,"animation":null,"meshlets":null,"hierarchy":null,"topology":null,"components":{}}"#;
        let parsed: Entity = serde_json::from_str(legacy)?;
        assert_eq!(parsed.name, "legacy");
        assert!(parsed.material.is_none() && parsed.skin.is_none() && parsed.light.is_none());
        let reencoded = serde_json::to_string(&parsed)?;
        assert!(!reencoded.contains("\"material\""));
        assert!(!reencoded.contains("\"skin\""));
        Ok(())
    }
}
