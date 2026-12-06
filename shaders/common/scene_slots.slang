#pragma once
#include "common/math.slang"

// Shared with RenderInstance::gpu_model and Targets::material_rows. Both strides use std430.
struct SceneModel {
    float4x4 model;
    uint4 data;       // maximum scale, low/high transform revision, surface flags
    uint4 appearance; // packed tint, stable entity ID (lo, hi), ink policy
};

struct SceneMaterial {
    float4 color;
    float4 params;
    uint4 tex;
    uint4 routing;
    uint4 mr;
};

// Both geometry paths produce the same final object appearance.
inline void applyAppearance(inout float4 color, inout uint flags, uint4 value) {
    color.rgb *= unpackUnorm4x8(value.x).rgb;
    if ((value.w & 3u) == 1u) flags |= 65536u;
    if ((value.w & 3u) == 2u) flags &= ~65537u;
}
