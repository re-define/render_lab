//! Backwards-compatible re-export of `scene::assets` generational asset pools.
//! The canonical implementation lives in `crate::scene::assets` so `assets -> scene`
//! remains strictly acyclic.
pub use crate::scene::assets::{
    ASSET_ANIMATION_BASE, ASSET_CLUSTER_BASE, ASSET_MATERIAL_BASE, ASSET_MESH_BASE,
    ASSET_NAMESPACE_MASK, ASSET_SKIN_BASE, ASSET_SUBNAMESPACE_MASK, ASSET_TEXTURE_BASE,
    AssetDigest, AssetHandle, AssetKind, AssetRegistry, ClusterMesh, TypedAssetHandle,
    TypedAssetPayload, WorldAssets,
};
