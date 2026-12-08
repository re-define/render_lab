#pragma once
#include "common/math.slang"
#include "lighting/accel/ray_attributes.slang"
#include "lighting/accel/ray_bindings.slang"
#include "lighting/accel/scene_ray_hit.slang"

struct RayVertex {
    float4 positionU;
    float4 normalV;
};

[[vk::binding(RAY_GI_HW_GEOMETRY_STREAMS_BINDING, 0)]] StructuredBuffer<uint2> rayGeometryStreams;
// Element 0 is the 16-byte header (`materialSlot = regularCount`), followed by per-instance attrs.
[[vk::binding(RAY_GI_HW_INSTANCE_ATTRS_BINDING, 0)]] StructuredBuffer<RayInstanceAttr> rayInstanceAttrs;

inline uint rayRegularCount() {
    return rayInstanceAttrs[0].materialSlot;
}

inline RayInstanceAttr rayInstanceAttr(uint instance) {
    return rayInstanceAttrs[1u + instance];
}

inline void triangleHit(
    uint instance,
    uint primitive,
    float3 b,
    float3x3 worldToObject,
    float3x3 toWorld,
    inout SceneRayHit result
) {
    RayInstanceAttr attr = rayInstanceAttr(instance);
    bool hasSecondaryUv = (attr.flags & RAY_ATTR_HAS_SECONDARY_UV) != 0u;
    uint4 face = ((uint4*)packU64(rayGeometryStreams[3u * instance + 1u]))[primitive];
    RayVertex* source = (RayVertex*)packU64(rayGeometryStreams[3u * instance]);
    float3x3 normalToWorld = transpose(worldToObject);
    float3 pos[3];
    float3 n = float3(0.0);
    float2 uv = float2(0.0);
    result.secondaryUv = float2(0.0);
    for (uint j = 0u; j < 3u; ++j) {
        if (hasSecondaryUv) {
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
    result.tint = attr.tintRgba;
    result.normal = normalize(n);
    result.uv = uv;
    result.material = rayResolveMaterialSlot(attr.materialSlot, face.w);
}
