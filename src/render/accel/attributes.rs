//! Canonical ray-scene instance and triangle attribute encoding shared by software BVH,
//! GPU triangle gather, hardware ray tracing pipelines, inline ray queries, and GI-1.2 hits.
//!
//! Layout matches `shaders/lighting/accel/ray_attributes.slang` and `ray_bindings.slang`.
use super::Surface;
use crate::rdg::Resource;
use crate::render::FrameGraph;
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

/// Instance has a secondary UV attribute buffer bound at stream `3 * instance + 2`.
pub(crate) const RAY_ATTR_HAS_SECONDARY_UV: u32 = 1 << 0;
/// Instance carries a non-white tint factor (`tint != [255, 255, 255]`).
pub(crate) const RAY_ATTR_TINTED: u32 = 1 << 1;
/// Software `Triangle.material.x` high bit indicating packed tint in `color.w`.
pub(crate) const RAY_TRI_TINTED_BIT: u32 = 0x8000_0000;
/// Software `Triangle.material.x` mask for the 31-bit material slot index.
pub(crate) const RAY_TRI_MATERIAL_MASK: u32 = 0x7fff_ffff;

/// Canonical per-instance hit attribute record (16 B = `uint4` in `ray_attributes.slang`).
///
/// Buffer element `0` is a 16-byte header whose `material_slot` field stores `regular_count`,
/// followed by one `RayInstanceAttr` per visual TLAS instance at index `1 + instance_index`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct RayInstanceAttr {
    pub material_slot: u32,
    pub flags: u32,
    pub tint_rgba: u32,
    pub reserved: u32,
}

impl RayInstanceAttr {
    pub(crate) const fn header(regular_count: u32) -> Self {
        Self {
            material_slot: regular_count,
            flags: 0,
            tint_rgba: 0,
            reserved: 0,
        }
    }

    pub(crate) fn from_surface(surface: &Surface) -> Self {
        let mut flags = 0u32;
        if surface.surface_attributes.is_some() {
            flags |= RAY_ATTR_HAS_SECONDARY_UV;
        }
        if surface.tint != [255; 3] {
            flags |= RAY_ATTR_TINTED;
        }
        Self {
            material_slot: surface.material_slot,
            flags,
            tint_rgba: pack_tint_rgba(surface.tint),
            reserved: 0,
        }
    }
}

/// Pack RGB byte tint with opaque alpha (`255`) into little-endian RGBA8 `u32`.
pub(crate) const fn pack_tint_rgba(tint: [u8; 3]) -> u32 {
    u32::from_le_bytes([tint[0], tint[1], tint[2], 255])
}

/// Pack software BVH `Triangle.material[0]` with canonical 31-bit material slot and tint bit.
pub(crate) const fn pack_triangle_material_word(material_slot: u32, tinted: bool) -> u32 {
    (material_slot & RAY_TRI_MATERIAL_MASK) | if tinted { RAY_TRI_TINTED_BIT } else { 0 }
}

/// Apply canonical RGB tint modulation and pack `[r, g, b, metallic_u8]` into `color[3]`
/// for software BVH triangles (`ray_gather.slang` & `restir::geometry::Cache`).
pub(crate) fn pack_triangle_tinted_color(
    mut color: [f32; 4],
    tint: [u8; 3],
    apply_tint: bool,
) -> ([f32; 4], bool) {
    let tinted = apply_tint && tint != [255; 3];
    if tinted {
        for (v, t) in color[..3].iter_mut().zip(tint) {
            *v *= f32::from(t) / 255.;
        }
        let metallic = (color[3].clamp(0., 1.) * 255.).round() as u8;
        color[3] = f32::from_bits(u32::from_le_bytes([tint[0], tint[1], tint[2], metallic]));
    }
    (color, tinted)
}

/// Compute the 8-byte-aligned push-constant byte offset of the TLAS device address
/// immediately following `binding_count` 4-byte descriptor heap indices.
/// Matches `RAY_TLAS_PUSH_OFFSET(N)` in `shaders/lighting/accel/ray_bindings.slang`.
pub(crate) const fn tlas_push_offset(binding_count: usize) -> usize {
    ((binding_count + 1) & !1) * 4
}

/// Build the unified hardware `RayScene` hit-stream pair:
/// - `[0]`: BDA address table `[vertices, faces, surface_attributes]` per TLAS instance;
/// - `[1]`: `RayInstanceAttr` buffer `[header(regular_count), attr_0, attr_1, ...]`.
pub(crate) fn build_hit_streams(g: &mut FrameGraph, surfaces: &[Surface]) -> Result<[Resource; 2]> {
    let pointers = surfaces
        .iter()
        .flat_map(|s| {
            [
                s.geometry.vertex_address(),
                s.geometry.faces.into(),
                s.surface_attributes.unwrap_or(s.geometry.faces).into(),
            ]
        })
        .collect();
    let mut attrs = Vec::with_capacity(surfaces.len() + 1);
    attrs.push(RayInstanceAttr::header(u32::try_from(surfaces.len())?));
    attrs.extend(surfaces.iter().map(RayInstanceAttr::from_surface));
    Ok([
        g.address_slice_table(pointers),
        g.input(
            "RayScene instance attributes",
            bytemuck::cast_slice(&attrs).to_vec(),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_instance_attr_layout_and_tlas_offsets_match_shader_abi() {
        assert_eq!(size_of::<RayInstanceAttr>(), 16);
        assert_eq!(pack_tint_rgba([255, 255, 255]), 0xffff_ffff);
        assert_eq!(
            pack_tint_rgba([12, 34, 56]),
            u32::from_le_bytes([12, 34, 56, 255])
        );

        // Matches RAY_SHADOW_PROXY(7)->32, RAY_SHADOW_MEGA(9)->40,
        // RAY_GI_PROXY(12)->48, RAY_GI_MEGA(17)->72, RAY_PREVIEW(3)->16.
        assert_eq!(tlas_push_offset(3), 16);
        assert_eq!(tlas_push_offset(7), 32);
        assert_eq!(tlas_push_offset(9), 40);
        assert_eq!(tlas_push_offset(12), 48);
        assert_eq!(tlas_push_offset(17), 72);
    }

    #[test]
    fn software_and_hardware_attribute_encoding_roundtrip_consistently() {
        let base = [0.8, 0.5, 0.25, 0.6];
        let tint = [128, 64, 255];
        let (packed, tinted) = pack_triangle_tinted_color(base, tint, true);
        assert!(tinted);
        let word = pack_triangle_material_word(42, tinted);
        assert_eq!(word & RAY_TRI_MATERIAL_MASK, 42);
        assert_ne!(word & RAY_TRI_TINTED_BIT, 0);
        let packed_bytes = packed[3].to_bits().to_le_bytes();
        assert_eq!(&packed_bytes[..3], &tint);
        assert_eq!(packed_bytes[3], (0.6f32 * 255.).round() as u8);

        let (untinted_color, untinted) = pack_triangle_tinted_color(base, [255; 3], true);
        assert!(!untinted);
        assert_eq!(untinted_color, base);
        assert_eq!(pack_triangle_material_word(42, untinted), 42);
    }
}
