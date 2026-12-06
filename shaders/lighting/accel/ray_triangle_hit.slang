#pragma once
#include "common/math.slang"
#include "lighting/accel/scene_ray_hit.slang"

struct RayVertex {
    float4 positionU;
    float4 normalV;
};

[[vk::binding(5, 0)]] StructuredBuffer<uint2> rayGeometryStreams;
// std430 layout: uint[0] = regularCount, uint[1 + i] = slots[i].
[[vk::binding(6, 0)]] StructuredBuffer<uint> rayMaterialsRaw;

inline uint rayRegularCount() {
    return rayMaterialsRaw[0];
}

inline uint rayMaterialSlot(uint index) {
    return rayMaterialsRaw[1u + index];
}

inline void triangleHit(
    uint instance,
    uint primitive,
    float3 b,
    float3x3 worldToObject,
    float3x3 toWorld,
    inout SceneRayHit result
) {
    uint4 face = ((uint4*)packU64(rayGeometryStreams[3u * instance + 1u]))[primitive];
    RayVertex* source = (RayVertex*)packU64(rayGeometryStreams[3u * instance]);
    float3x3 normalToWorld = transpose(worldToObject);
    float3 pos[3];
    float3 n = float3(0.0);
    float2 uv = float2(0.0);
    result.secondaryUv = float2(0.0);
    for (uint j = 0u; j < 3u; ++j) {
        if (rayMaterialSlot(3u * instance + 1u) != 0u) {
            float* extra = (float*)packU64(rayGeometryStreams[3u * instance + 2u]);
            uint k = 6u * face[j];
            result.secondaryUv += b[j] * float2(extra[k], extra[k + 1u]);
        }
        RayVertex v = source[face[j]];
        pos[j] = v.positionU.xyz;
        float3 transformed = mul(normalToWorld, v.normalV.xyz);
        if (dot(transformed, transformed) > 1e-16) {
            n += b[j] * normalize(transformed);
        }
        uv += b[j] * float2(v.positionU.w, v.normalV.w);
    }
    if (dot(n, n) <= 1e-10) {
        n = cross(mul(toWorld, pos[1] - pos[0]), mul(toWorld, pos[2] - pos[0]));
    }
    result.tint = rayMaterialSlot(3u * instance + 2u);
    result.normal = normalize(n);
    result.uv = uv;
    uint matSlot = rayMaterialSlot(3u * instance);
    result.material = matSlot == 0xffffffffu ? face.w : matSlot;
}
