//! Centralized 64-bit [`Id`](crate::scene::Id) bit-namespace allocations.
//!
//! All subsystems that mint synthetic or pooled 64-bit entity/asset IDs must allocate from a
//! disjoint prefix defined here so handles from different domains can never alias.

use crate::scene::Id;

/// Persistent authored entity IDs occupy `1 .. REGION_PLACEMENT_FIRST`.
pub const REGION_PLACEMENT_FIRST: Id = 1 << 48;

/// High 4-bit namespace mask (`bits 60..64`).
pub const ASSET_NAMESPACE_MASK: u64 = 0xf000_0000_0000_0000;
/// High 8-bit sub-namespace mask (`bits 56..64`).
pub const ASSET_SUBNAMESPACE_MASK: u64 = 0xff00_0000_0000_0000;

/// Pooled `WorldAssets` handles (`0x80..0x8f` prefix; generations occupy bits 32..56).
pub const ASSET_TEXTURE_BASE: u64 = 0x8000_0000_0000_0000;
pub const ASSET_MATERIAL_BASE: u64 = 0x8100_0000_0000_0000;
pub const ASSET_SKIN_BASE: u64 = 0x8200_0000_0000_0000;
pub const ASSET_ANIMATION_BASE: u64 = 0x8300_0000_0000_0000;

/// Keyless coarse regional proxy instances (`0x90..` prefix, strictly disjoint from `0x80..`).
pub const COARSE_PROXY_BASE: Id = 0x9000_0000_0000_0000;

/// Streamed visual-sector proxy instances (`0xa0..` prefix).
pub const VISUAL_BASE: Id = 0xa000_0000_0000_0000;

/// Pooled `WorldAssets::meshes` handles (`0xb0..` prefix).
pub const ASSET_MESH_BASE: u64 = 0xb000_0000_0000_0000;

/// Active prefab placement members (`0xc0..0xdf` prefix; 2 bits masked by `PREFAB_MEMBER_MASK`).
pub const PREFAB_MEMBER_BASE: Id = 0xc000_0000_0000_0000;
pub const PREFAB_MEMBER_MASK: Id = 0xe000_0000_0000_0000;

/// Pooled `WorldAssets::clusters` handles (`0xe0..0xef` prefix).
pub const ASSET_CLUSTER_BASE: u64 = 0xe000_0000_0000_0000;

/// Authored prefab-local member reference tokens (`u64::MAX - 255 ..= u64::MAX`).
pub const PREFAB_MEMBER_REF_MIN: Id = u64::MAX - u8::MAX as u64;

// Compile-time disjointness proofs across every allocated 64-bit ID namespace.
const _: () = {
    assert!(REGION_PLACEMENT_FIRST < ASSET_TEXTURE_BASE);
    assert!((ASSET_TEXTURE_BASE & ASSET_SUBNAMESPACE_MASK) == ASSET_TEXTURE_BASE);
    assert!((ASSET_MATERIAL_BASE & ASSET_SUBNAMESPACE_MASK) == ASSET_MATERIAL_BASE);
    assert!((ASSET_SKIN_BASE & ASSET_SUBNAMESPACE_MASK) == ASSET_SKIN_BASE);
    assert!((ASSET_ANIMATION_BASE & ASSET_SUBNAMESPACE_MASK) == ASSET_ANIMATION_BASE);
    assert!(ASSET_TEXTURE_BASE != ASSET_MATERIAL_BASE);
    assert!(ASSET_TEXTURE_BASE != ASSET_SKIN_BASE);
    assert!(ASSET_TEXTURE_BASE != ASSET_ANIMATION_BASE);
    assert!(ASSET_MATERIAL_BASE != ASSET_SKIN_BASE);
    assert!(ASSET_MATERIAL_BASE != ASSET_ANIMATION_BASE);
    assert!(ASSET_SKIN_BASE != ASSET_ANIMATION_BASE);

    assert!(
        (COARSE_PROXY_BASE & ASSET_NAMESPACE_MASK) != (ASSET_TEXTURE_BASE & ASSET_NAMESPACE_MASK)
    );
    assert!((VISUAL_BASE & ASSET_NAMESPACE_MASK) != (COARSE_PROXY_BASE & ASSET_NAMESPACE_MASK));
    assert!((ASSET_MESH_BASE & ASSET_NAMESPACE_MASK) != (VISUAL_BASE & ASSET_NAMESPACE_MASK));
    assert!(
        (PREFAB_MEMBER_BASE & ASSET_NAMESPACE_MASK) != (ASSET_MESH_BASE & ASSET_NAMESPACE_MASK)
    );
    assert!((ASSET_CLUSTER_BASE & PREFAB_MEMBER_MASK) != PREFAB_MEMBER_BASE);
    assert!(
        (ASSET_CLUSTER_BASE & ASSET_NAMESPACE_MASK)
            != (PREFAB_MEMBER_REF_MIN & ASSET_NAMESPACE_MASK)
    );
};
