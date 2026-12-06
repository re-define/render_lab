#pragma once
#include "common/math.slang"
#include "geometry/cluster.slang"
#include "geometry/plant_geometry.slang"
#include "geometry/brick_screen_bounds.slang"
#include "geometry/brick_ray.slang"

inline float3x3 brickRayBasis(View view, float3x3 toLocal, float size) {
    float4x4 inv = view.inverseVP;
    float3 eye = view.eyeFocal.xyz;
    float4 inv0 = matCol(inv, 0);
    float4 inv1 = matCol(inv, 1);
    float4 center = matCol(inv, 3);
    float3 x = mul(toLocal, inv0.xyz - eye * inv0.w) / size;
    float3 y = mul(toLocal, inv1.xyz - eye * inv1.w) / size;
    float3 z = mul(toLocal, center.xyz - eye * center.w) / size;
    float2 stepSize = 2.0 / float2(view.screen.xy);
    return mat3FromCols(
        x * stepSize.x,
        y * stepSize.y,
        z + x * (0.5 * stepSize.x - 1.0) + y * (0.5 * stepSize.y - 1.0)
    );
}

// Pixel-center bounds and conservative nearest depth shared by both rasterizers.
inline uint4 projectBrick(
    PlantBrick brick,
    Instance obj,
    View view,
    StructuredBuffer<float4x4> jointPalette,
    out float4x4 clip,
    out float3x3 toLocal,
    out float3 eyeGrid,
    out float nearest
) {
    float4x4 pose = (obj.tex.w & WIND_DEFORM) != 0u
        ? jointPalette[obj.routing.w + brick.joint]
        : float4x4(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        );
    float s = brick.originSize.w;
    float4x4 grid = mat4FromCols(
        float4(s, 0.0, 0.0, 0.0),
        float4(0.0, s, 0.0, 0.0),
        float4(0.0, 0.0, s, 0.0),
        float4(brick.originSize.xyz, 1.0)
    );
    float4x4 model = mul(obj.model, pose);
    clip = mul(mul(view.vp, model), grid);
    toLocal = inverse3x3(mat3FromMat4(model));
    eyeGrid = (mul(toLocal, view.eyeFocal.xyz - matCol(model, 3).xyz) - brick.originSize.xyz) / brick.originSize.w;
    uint3 lo = brickGrid(brick.bounds);
    uint3 hi = brickGrid(brick.bounds >> 6u) + 1u;
    return brickScreenBounds(clip, lo, hi, float2(view.screen.xy), nearest);
}
