#pragma once
#include "common/math.slang"
#include "lighting/accel/lighting_scene.slang"

// Canonical RayScene attribute encoding shared between software BVH gather,
// CPU-packed rigid BVH triangles, hardware ray tracing pipelines, inline ray
// queries, ray preview, and GI-1.2 closest-hit shading.
// Matches `src/render/accel/attributes.rs`.

static const uint RAY_ATTR_HAS_SECONDARY_UV = 1u << 0u;
static const uint RAY_ATTR_TINTED           = 1u << 1u;
static const uint RAY_TRI_TINTED_BIT        = 0x80000000u;
static const uint RAY_TRI_MATERIAL_MASK     = 0x7fffffffu;

struct RayInstanceAttr {
    uint materialSlot;
    uint flags;
    uint tintRgba;
    uint reserved;
};

inline uint rayResolveMaterialSlot(uint instanceSlot, uint faceSlot) {
    return instanceSlot == 0xffffffffu ? faceSlot : instanceSlot;
}

inline void rayEncodeTriangleAttributes(inout Triangle t, uint materialSlot, uint tintRgba) {
    t.material.x = materialSlot & RAY_TRI_MATERIAL_MASK;
    if (tintRgba != 0xffffffffu) {
        t.material.x |= RAY_TRI_TINTED_BIT;
        t.color.w = asfloat((tintRgba & 0xffffffu) | (uint(round(clamp(t.color.w, 0.0, 1.0) * 255.0)) << 24u));
        t.color.rgb *= unpackUnorm4x8(tintRgba).rgb;
    }
}

inline uint rayDecodeTriangleMaterial(Triangle t) {
    return t.material.x & RAY_TRI_MATERIAL_MASK;
}

inline uint rayDecodeTriangleTint(Triangle t) {
    return (t.material.x & RAY_TRI_TINTED_BIT) != 0u ? (asuint(t.color.w) | 0xff000000u) : 0xffffffffu;
}

inline float rayDecodeTrianglePreviewMetallic(Triangle t) {
    return (t.material.x & RAY_TRI_TINTED_BIT) != 0u ? unpackUnorm4x8(asuint(t.color.w)).a : t.color.w;
}
