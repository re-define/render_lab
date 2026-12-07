//! Content-keyed immutable assets shared by resident sectors, plus weak-ref deduplication
//! caches. Owned by `scene` so `assets` sits strictly above `scene` with zero cycles.
use crate::scene::{
    ClusterNode, MaterialDefinition, Mesh, Meshlet, PlantGeometry, Skin, Texture, Track,
};
use anyhow::Result;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, Weak},
};

pub use crate::scene::id::{
    ASSET_ANIMATION_BASE, ASSET_CLUSTER_BASE, ASSET_MATERIAL_BASE, ASSET_MESH_BASE,
    ASSET_NAMESPACE_MASK, ASSET_SKIN_BASE, ASSET_SUBNAMESPACE_MASK, ASSET_TEXTURE_BASE,
};
const GENERATION_MASK: u64 = 0x00ff_ffff;

pub struct SharedAsset<T: ?Sized>(Mutex<Option<Weak<T>>>);
impl<T: ?Sized> Default for SharedAsset<T> {
    fn default() -> Self {
        Self(Mutex::new(None))
    }
}
impl<T: ?Sized> SharedAsset<T> {
    pub fn acquire(&self, build: impl FnOnce() -> Result<Arc<T>>) -> Result<Arc<T>> {
        let mut weak = self.0.lock().unwrap();
        if let Some(asset) = weak.as_ref().and_then(Weak::upgrade) {
            return Ok(asset);
        }
        let asset = build()?;
        *weak = Some(Arc::downgrade(&asset));
        Ok(asset)
    }
}

struct AssetDirectory<K, T: ?Sized> {
    entries: BTreeMap<K, Arc<SharedAsset<T>>>,
    sweep_at: usize,
}
/// Decode each content key once while unrelated reads proceed independently.
pub(crate) struct SharedAssets<K, T: ?Sized>(Mutex<AssetDirectory<K, T>>);
impl<K, T: ?Sized> Default for SharedAssets<K, T> {
    fn default() -> Self {
        Self(Mutex::new(AssetDirectory {
            entries: BTreeMap::new(),
            sweep_at: 64,
        }))
    }
}
impl<K: Ord + Clone, T: ?Sized> SharedAssets<K, T> {
    pub(crate) fn acquire(
        &self,
        key: &K,
        build: impl FnOnce() -> Result<Arc<T>>,
    ) -> Result<Arc<T>> {
        let slot = {
            let mut all = self.0.lock().unwrap();
            if let Some(slot) = all.entries.get(key) {
                slot.clone()
            } else {
                if all.entries.len() >= all.sweep_at {
                    all.entries.retain(|_, slot| {
                        Arc::strong_count(slot) > 1
                            || slot
                                .0
                                .try_lock()
                                .map_or(true, |w| w.as_ref().is_some_and(|w| w.strong_count() > 0))
                    });
                    // Bound stale keys without scanning every live asset on each sector arrival.
                    all.sweep_at = all.entries.len().saturating_mul(2).max(64);
                }
                all.entries.entry(key.clone()).or_default().clone()
            }
        };
        slot.acquire(build)
    }
}

pub struct AssetHandle<T> {
    slot: u32,
    generation: u32,
    asset_type: std::marker::PhantomData<fn() -> T>,
}
impl<T> std::fmt::Debug for AssetHandle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssetHandle")
            .field("slot", &self.slot)
            .field("generation", &self.generation)
            .finish()
    }
}
impl<T> Copy for AssetHandle<T> {}
impl<T> Clone for AssetHandle<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> PartialEq for AssetHandle<T> {
    fn eq(&self, rhs: &Self) -> bool {
        self.bits() == rhs.bits()
    }
}
impl<T> Eq for AssetHandle<T> {}
impl<T> AssetHandle<T> {
    pub fn bits(self) -> u64 {
        u64::from(self.generation) << 32 | u64::from(self.slot)
    }
    pub fn from_bits(bits: u64) -> Self {
        Self {
            slot: bits as u32,
            generation: ((bits >> 32) & GENERATION_MASK) as u32,
            asset_type: std::marker::PhantomData,
        }
    }
    pub fn slot(self) -> u32 {
        self.slot
    }
    pub fn generation(self) -> u32 {
        self.generation
    }
}
struct Live<K, T> {
    key: K,
    value: Arc<T>,
    leases: usize,
}
impl<K: Clone, T> Clone for Live<K, T> {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
            value: self.value.clone(),
            leases: self.leases,
        }
    }
}
struct Slot<K, T> {
    generation: u32,
    live: Option<Live<K, T>>,
}
impl<K: Clone, T> Clone for Slot<K, T> {
    fn clone(&self) -> Self {
        Self {
            generation: self.generation,
            live: self.live.clone(),
        }
    }
}

pub struct AssetRegistry<K, T> {
    slots: Vec<Slot<K, T>>,
    by_key: BTreeMap<K, AssetHandle<T>>,
    free: Vec<u32>,
}
impl<K: Clone, T> Clone for AssetRegistry<K, T> {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            by_key: self.by_key.clone(),
            free: self.free.clone(),
        }
    }
}
impl<K, T> Default for AssetRegistry<K, T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            by_key: BTreeMap::new(),
            free: Vec::new(),
        }
    }
}
impl<K: Ord + Clone, T> AssetRegistry<K, T> {
    pub fn len(&self) -> usize {
        self.by_key.len()
    }
    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }
    pub fn acquire(&mut self, key: &K, value: &Arc<T>) -> (AssetHandle<T>, bool) {
        if let Some(&h) = self.by_key.get(key) {
            self.slots[h.slot as usize].live.as_mut().unwrap().leases += 1;
            return (h, false);
        }
        let i = self.free.pop().unwrap_or_else(|| {
            let i = u32::try_from(self.slots.len()).expect("asset slot capacity exceeded");
            self.slots.push(Slot {
                generation: 0,
                live: None,
            });
            i
        });
        let slot = &mut self.slots[i as usize];
        let h = AssetHandle {
            slot: i,
            generation: slot.generation,
            asset_type: std::marker::PhantomData,
        };
        slot.live = Some(Live {
            key: key.clone(),
            value: value.clone(),
            leases: 1,
        });
        self.by_key.insert(key.clone(), h);
        (h, true)
    }
    pub fn get(&self, h: AssetHandle<T>) -> Option<&T> {
        self.get_arc(h).map(Arc::as_ref)
    }
    pub fn get_arc(&self, h: AssetHandle<T>) -> Option<&Arc<T>> {
        let slot = self.slots.get(h.slot as usize)?;
        if slot.generation != h.generation {
            return None;
        }
        Some(&slot.live.as_ref()?.value)
    }
    pub fn iter(&self) -> impl Iterator<Item = (AssetHandle<T>, &Arc<T>)> + '_ {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            let live = slot.live.as_ref()?;
            Some((
                AssetHandle {
                    slot: i as u32,
                    generation: slot.generation,
                    asset_type: std::marker::PhantomData,
                },
                &live.value,
            ))
        })
    }
    pub fn leases(&self, h: AssetHandle<T>) -> usize {
        let Some(slot) = self.slots.get(h.slot as usize) else {
            return 0;
        };
        if slot.generation != h.generation {
            return 0;
        }
        slot.live.as_ref().map_or(0, |l| l.leases)
    }
    /// True when the last valid lease retired and the exported handle can be removed.
    pub fn release(&mut self, h: AssetHandle<T>) -> bool {
        let Some(slot) = self.slots.get_mut(h.slot as usize) else {
            return false;
        };
        if slot.generation != h.generation {
            return false;
        }
        let Some(item) = slot.live.as_mut() else {
            return false;
        };
        item.leases -= 1;
        if item.leases != 0 {
            return false;
        }
        self.by_key.remove(&item.key);
        slot.live = None;
        // The upper eight bits are reserved by the world's runtime resource namespaces.
        if u64::from(slot.generation) < GENERATION_MASK {
            slot.generation += 1;
            self.free.push(h.slot);
        }
        true
    }
}

/// SHA-256 content key for typed world asset pools.
pub type AssetDigest = [u8; 32];

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum AssetKind {
    Mesh = 1,
    Texture = 2,
    Material = 3,
    Skin = 4,
    Animation = 5,
    ClusterMesh = 6,
}
impl AssetKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Mesh),
            2 => Some(Self::Texture),
            3 => Some(Self::Material),
            4 => Some(Self::Skin),
            5 => Some(Self::Animation),
            6 => Some(Self::ClusterMesh),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TypedAssetHandle {
    Mesh(AssetHandle<Mesh>),
    Texture(AssetHandle<Texture>),
    Material(AssetHandle<MaterialDefinition>),
    Skin(AssetHandle<Skin>),
    Animation(AssetHandle<Vec<Track>>),
    ClusterMesh(AssetHandle<ClusterMesh>),
}

impl TypedAssetHandle {
    /// Encode this typed asset handle into the scene's unified 64-bit `Id` namespace.
    pub fn entity_id(self) -> u64 {
        match self {
            Self::Mesh(h) => ASSET_MESH_BASE | h.bits(),
            Self::Texture(h) => ASSET_TEXTURE_BASE | h.bits(),
            Self::Material(h) => ASSET_MATERIAL_BASE | h.bits(),
            Self::Skin(h) => ASSET_SKIN_BASE | h.bits(),
            Self::Animation(h) => ASSET_ANIMATION_BASE | h.bits(),
            Self::ClusterMesh(h) => ASSET_CLUSTER_BASE | h.bits(),
        }
    }
}

#[derive(Clone)]
pub enum TypedAssetPayload {
    Mesh(Arc<Mesh>),
    Texture(Arc<Texture>),
    Material(Arc<MaterialDefinition>),
    Skin(Arc<Skin>),
    Animation(Arc<Vec<Track>>),
    ClusterMesh(Arc<ClusterMesh>),
}
impl TypedAssetPayload {
    pub fn kind(&self) -> AssetKind {
        match self {
            Self::Mesh(_) => AssetKind::Mesh,
            Self::Texture(_) => AssetKind::Texture,
            Self::Material(_) => AssetKind::Material,
            Self::Skin(_) => AssetKind::Skin,
            Self::Animation(_) => AssetKind::Animation,
            Self::ClusterMesh(_) => AssetKind::ClusterMesh,
        }
    }
}

/// Immutable cooked Cluster-LOD geometry payload stored in `WorldAssets::clusters`.
#[derive(Clone)]
pub struct ClusterMesh {
    pub mesh: Arc<Mesh>,
    pub meshlets: Arc<Vec<Meshlet>>,
    pub hierarchy: Arc<Vec<ClusterNode>>,
    pub plant: Option<Arc<PlantGeometry>>,
    pub weighted: bool,
}

/// Generational, content-keyed asset pools separating shared geometry, cluster LOD assets,
/// textures, materials, skins, and animation clips from scene entities. Each pool is
/// independently `Arc`-wrapped so copy-on-write mutations only clone the modified pool.
#[derive(Clone, Default)]
pub struct WorldAssets {
    pub meshes: Arc<AssetRegistry<AssetDigest, Mesh>>,
    pub clusters: Arc<AssetRegistry<AssetDigest, ClusterMesh>>,
    pub textures: Arc<AssetRegistry<AssetDigest, Texture>>,
    pub materials: Arc<AssetRegistry<AssetDigest, MaterialDefinition>>,
    pub skins: Arc<AssetRegistry<AssetDigest, Skin>>,
    pub animations: Arc<AssetRegistry<AssetDigest, Vec<Track>>>,
}

impl WorldAssets {
    pub fn meshes_mut(&mut self) -> &mut AssetRegistry<AssetDigest, Mesh> {
        Arc::make_mut(&mut self.meshes)
    }

    pub fn clusters_mut(&mut self) -> &mut AssetRegistry<AssetDigest, ClusterMesh> {
        Arc::make_mut(&mut self.clusters)
    }

    pub fn textures_mut(&mut self) -> &mut AssetRegistry<AssetDigest, Texture> {
        Arc::make_mut(&mut self.textures)
    }

    pub fn materials_mut(&mut self) -> &mut AssetRegistry<AssetDigest, MaterialDefinition> {
        Arc::make_mut(&mut self.materials)
    }

    pub fn skins_mut(&mut self) -> &mut AssetRegistry<AssetDigest, Skin> {
        Arc::make_mut(&mut self.skins)
    }

    pub fn animations_mut(&mut self) -> &mut AssetRegistry<AssetDigest, Vec<Track>> {
        Arc::make_mut(&mut self.animations)
    }

    pub fn acquire_typed(
        &mut self,
        digest: &AssetDigest,
        payload: &TypedAssetPayload,
    ) -> (TypedAssetHandle, bool) {
        match payload {
            TypedAssetPayload::Mesh(v) => {
                let (h, fresh) = self.meshes_mut().acquire(digest, v);
                (TypedAssetHandle::Mesh(h), fresh)
            }
            TypedAssetPayload::Texture(v) => {
                let (h, fresh) = self.textures_mut().acquire(digest, v);
                (TypedAssetHandle::Texture(h), fresh)
            }
            TypedAssetPayload::Material(v) => {
                let (h, fresh) = self.materials_mut().acquire(digest, v);
                (TypedAssetHandle::Material(h), fresh)
            }
            TypedAssetPayload::Skin(v) => {
                let (h, fresh) = self.skins_mut().acquire(digest, v);
                (TypedAssetHandle::Skin(h), fresh)
            }
            TypedAssetPayload::Animation(v) => {
                let (h, fresh) = self.animations_mut().acquire(digest, v);
                (TypedAssetHandle::Animation(h), fresh)
            }
            TypedAssetPayload::ClusterMesh(v) => {
                let (h, fresh) = self.clusters_mut().acquire(digest, v);
                (TypedAssetHandle::ClusterMesh(h), fresh)
            }
        }
    }

    pub fn release_typed(&mut self, handle: TypedAssetHandle) -> bool {
        match handle {
            TypedAssetHandle::Mesh(h) => self.meshes_mut().release(h),
            TypedAssetHandle::Texture(h) => self.textures_mut().release(h),
            TypedAssetHandle::Material(h) => self.materials_mut().release(h),
            TypedAssetHandle::Skin(h) => self.skins_mut().release(h),
            TypedAssetHandle::Animation(h) => self.animations_mut().release(h),
            TypedAssetHandle::ClusterMesh(h) => self.clusters_mut().release(h),
        }
    }

    pub fn total_live(&self) -> usize {
        self.meshes.len()
            + self.clusters.len()
            + self.textures.len()
            + self.materials.len()
            + self.skins.len()
            + self.animations.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Entity, Instance, Material, Shading, World};

    #[test]
    fn old_handle_cannot_release_reused_slot() {
        let mut r = AssetRegistry::default();
        let a = Arc::new(42);
        let (h, new) = r.acquire(&1, &a);
        assert!(new);
        let (h2, new) = r.acquire(&1, &a);
        assert_eq!(h, h2);
        assert!(!new);
        assert!(!r.release(h));
        assert_eq!(r.get(h), Some(&42));
        assert!(r.release(h2));
        let (next, _) = r.acquire(&2, &a);
        assert_ne!(h, next);
        assert!(r.get(h).is_none());
        assert!(!r.release(h));
        assert_eq!(r.get(next), Some(&42));
    }

    #[test]
    fn two_sectors_share_typed_assets_recycle_slots_and_keep_snapshots_and_archives_intact()
    -> anyhow::Result<()> {
        let mut world = World::default();
        let mesh = Arc::new(Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            normals: vec![[0., 0., 1.]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        });
        let tex = Arc::new(Texture {
            width: 1,
            height: 1,
            rgba: vec![255, 255, 255, 255],
        });
        let mat = Arc::new(Material {
            base_color: [0.8, 0.3, 0.2, 1.],
            shading: Shading::Pbr,
            ..Default::default()
        });
        let skin = Arc::new(Skin {
            joints: vec![1],
            inverse_bind: vec![glam::Mat4::IDENTITY],
        });
        let clip = Arc::new(Vec::<Track>::new());

        let k_mesh = [1u8; 32];
        let k_tex = [2u8; 32];
        let k_mat = [3u8; 32];
        let k_skin = [4u8; 32];
        let k_anim = [5u8; 32];

        // Sector A acquires all 5 typed assets.
        let (hm_a, fresh_m) = Arc::make_mut(&mut world.assets)
            .meshes_mut()
            .acquire(&k_mesh, &mesh);
        let (ht_a, _) = Arc::make_mut(&mut world.assets)
            .textures_mut()
            .acquire(&k_tex, &tex);
        let (hmat_a, _) = Arc::make_mut(&mut world.assets)
            .materials_mut()
            .acquire(&k_mat, &mat);
        let (hs_a, _) = Arc::make_mut(&mut world.assets)
            .skins_mut()
            .acquire(&k_skin, &skin);
        let (ha_a, _) = Arc::make_mut(&mut world.assets)
            .animations_mut()
            .acquire(&k_anim, &clip);
        assert!(fresh_m);

        // Sector B shares the same 5 typed assets.
        let (hm_b, fresh_b) = Arc::make_mut(&mut world.assets)
            .meshes_mut()
            .acquire(&k_mesh, &mesh);
        let (ht_b, _) = Arc::make_mut(&mut world.assets)
            .textures_mut()
            .acquire(&k_tex, &tex);
        let (hmat_b, _) = Arc::make_mut(&mut world.assets)
            .materials_mut()
            .acquire(&k_mat, &mat);
        let (hs_b, _) = Arc::make_mut(&mut world.assets)
            .skins_mut()
            .acquire(&k_skin, &skin);
        let (ha_b, _) = Arc::make_mut(&mut world.assets)
            .animations_mut()
            .acquire(&k_anim, &clip);
        assert!(!fresh_b);
        assert_eq!(hm_a, hm_b);
        assert_eq!(world.assets.meshes.leases(hm_a), 2);

        // Hold an in-flight snapshot while both sectors unload and a new asset recycles the slot.
        let snapshot = world.clone();
        assert!(!Arc::make_mut(&mut world.assets).meshes_mut().release(hm_a));
        assert_eq!(world.assets.meshes.leases(hm_b), 1);
        assert!(Arc::make_mut(&mut world.assets).meshes_mut().release(hm_b));
        assert!(
            !Arc::make_mut(&mut world.assets)
                .textures_mut()
                .release(ht_a)
        );
        assert!(
            Arc::make_mut(&mut world.assets)
                .textures_mut()
                .release(ht_b)
        );
        assert!(
            !Arc::make_mut(&mut world.assets)
                .materials_mut()
                .release(hmat_a)
        );
        assert!(
            Arc::make_mut(&mut world.assets)
                .materials_mut()
                .release(hmat_b)
        );
        assert!(!Arc::make_mut(&mut world.assets).skins_mut().release(hs_a));
        assert!(Arc::make_mut(&mut world.assets).skins_mut().release(hs_b));
        assert!(
            !Arc::make_mut(&mut world.assets)
                .animations_mut()
                .release(ha_a)
        );
        assert!(
            Arc::make_mut(&mut world.assets)
                .animations_mut()
                .release(ha_b)
        );
        assert_eq!(world.assets.total_live(), 0);

        // Recycled slot gets a higher generation; old handles stay invalid, snapshot stays readable.
        let (hm_new, fresh_new) = Arc::make_mut(&mut world.assets)
            .meshes_mut()
            .acquire(&[9u8; 32], &mesh);
        assert!(fresh_new);
        assert_eq!(hm_new.slot(), hm_a.slot());
        assert_ne!(hm_new.generation(), hm_a.generation());
        assert!(world.assets.meshes.get(hm_a).is_none());
        assert!(!Arc::make_mut(&mut world.assets).meshes_mut().release(hm_a));
        assert!(snapshot.assets.meshes.get(hm_a).is_some());

        // Archive round-trip preserves material, pose, and outline identically.
        let mesh_id = world.spawn(Entity {
            mesh: Some(mesh),
            ..Default::default()
        });
        let mat_id = world.spawn(Entity {
            material: Some(Box::new((*mat).clone())),
            ..Default::default()
        });
        let mut inst = Instance::new(mesh_id, Some(mat_id));
        inst.outline = true;
        let pose = glam::Mat4::from_translation(glam::Vec3::new(3., 4., 5.));
        let actor_id = world.spawn(Entity {
            local: pose,
            instance: Some(inst),
            ..Default::default()
        });
        let bytes = serde_json::to_vec(&world)?;
        let restored: World = serde_json::from_slice(&bytes)?;
        assert_eq!(restored.entities[&actor_id].local, pose);
        assert!(
            restored.entities[&actor_id]
                .instance
                .as_ref()
                .unwrap()
                .outline
        );
        assert_eq!(
            restored.entities[&mat_id]
                .material
                .as_ref()
                .unwrap()
                .base_color,
            mat.base_color
        );
        Ok(())
    }
}
