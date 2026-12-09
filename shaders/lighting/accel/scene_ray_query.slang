#pragma once
#include "common/math.slang"

// Both backends intersect the same ray interval. Shading and light sampling are the callers' work.
#ifdef SCENE_RAY_CLOSEST
#include "lighting/accel/scene_ray_hit.slang"
#endif

#ifdef SCENE_RAY_INLINE
struct RayScenePush {
    [[vk::offset(TLAS_OFFSET)]] uint2 tlas;
};
[[vk::push_constant]] RayScenePush rayScene;

inline RaytracingAccelerationStructure loadSceneTlas(uint64_t addr) {
    return spirv_asm {
        OpExtension "SPV_KHR_ray_query";
        OpCapability RayQueryKHR;
        OpCapability PhysicalStorageBufferAddresses;
        result = OpConvertUToAccelerationStructureKHR $$RaytracingAccelerationStructure $addr
    };
}

inline bool rayOccluded(float3 origin, float3 direction, float limit) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.0001;
    ray.Direction = direction;
    ray.TMax = limit;
    q.TraceRayInline(loadSceneTlas(packU64(rayScene.tlas)), RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 2u, ray);
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Closest-hit occluder distance in metres (< 0.0 = unoccluded) for NRD SIGMA contact-hardening shadows.
inline float rayShadowHitDist(float3 origin, float3 direction, float limit) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.0001;
    ray.Direction = direction;
    ray.TMax = limit;
    q.TraceRayInline(loadSceneTlas(packU64(rayScene.tlas)), RAY_FLAG_NONE, 2u, ray);
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1.0;
}

#ifdef SCENE_RAY_CLOSEST
#include "lighting/accel/ray_triangle_hit.slang"
inline bool rayClosest(float3 origin, float3 direction, float limit, out SceneRayHit hit) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.0001;
    ray.Direction = direction;
    ray.TMax = limit;
    q.TraceRayInline(loadSceneTlas(packU64(rayScene.tlas)), RAY_FLAG_NONE, 1u, ray);
    while (q.Proceed()) {}
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        hit = (SceneRayHit)0;
        return false;
    }
    float2 bary = q.CommittedTriangleBarycentrics();
    hit.distance = q.CommittedRayT();
    float3x4 w2o = q.CommittedWorldToObject3x4();
    float3x4 o2w = q.CommittedObjectToWorld3x4();
    float3x3 w2o3 = float3x3(w2o[0].xyz, w2o[1].xyz, w2o[2].xyz);
    float3x3 o2w3 = float3x3(o2w[0].xyz, o2w[1].xyz, o2w[2].xyz);
    triangleHit(
        q.CommittedInstanceIndex(),
        q.CommittedPrimitiveIndex(),
        float3(1.0 - bary.x - bary.y, bary),
        w2o3,
        o2w3,
        hit
    );
    return true;
}
#endif

#elif defined(SCENE_RAY_HARDWARE)
struct RayScenePush {
    [[vk::offset(TLAS_OFFSET)]] uint2 tlas;
};
[[vk::push_constant]] RayScenePush rayScene;

inline RaytracingAccelerationStructure loadSceneTlas(uint64_t addr) {
    return spirv_asm {
        OpExtension "SPV_KHR_ray_tracing";
        OpCapability RayTracingKHR;
        OpCapability PhysicalStorageBufferAddresses;
        result = OpConvertUToAccelerationStructureKHR $$RaytracingAccelerationStructure $addr
    };
}

#ifdef SCENE_RAY_CLOSEST
inline bool rayClosest(float3 origin, float3 direction, float limit, out SceneRayHit hit) {
    SceneRayHit rayResult = (SceneRayHit)0;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.0001;
    ray.Direction = direction;
    ray.TMax = limit;
    TraceRay(loadSceneTlas(packU64(rayScene.tlas)), RAY_FLAG_NONE, 1u, 0u, 0u, 0u, ray, rayResult);
    if (rayResult.material == 0xffffffffu) {
        hit = (SceneRayHit)0;
        return false;
    }
    hit = rayResult;
    return true;
}

inline bool rayOccluded(float3 origin, float3 direction, float limit) {
    SceneRayHit rayResult = (SceneRayHit)0;
    rayResult.material = 0u;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.0001;
    ray.Direction = direction;
    ray.TMax = limit;
    TraceRay(
        loadSceneTlas(packU64(rayScene.tlas)),
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
        2u, 0u, 0u, 0u, ray, rayResult
    );
    return rayResult.material == 0u;
}
#else
inline bool rayOccluded(float3 origin, float3 direction, float limit) {
    // Initialized >= 0.0; closest-hit is skipped for speed, while miss sets hitDist = -1.0.
    float hitDist = 0.0;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.0001;
    ray.Direction = direction;
    ray.TMax = limit;
    TraceRay(
        loadSceneTlas(packU64(rayScene.tlas)),
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
        2u, 0u, 0u, 0u, ray, hitDist
    );
    return hitDist >= 0.0;
}

// Closest-hit occluder distance in metres (< 0.0 = unoccluded) for NRD SIGMA contact-hardening shadows.
inline float rayShadowHitDist(float3 origin, float3 direction, float limit) {
    float hitDist = -1.0;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.0001;
    ray.Direction = direction;
    ray.TMax = limit;
    TraceRay(
        loadSceneTlas(packU64(rayScene.tlas)),
        RAY_FLAG_NONE,
        2u, 0u, 0u, 0u, ray, hitDist
    );
    return hitDist;
}
#endif

#else
#include "lighting/accel/ray_attributes.slang"
#include "lighting/accel/lighting_rays.slang"
#if defined(SKINNED_SHADOWS) && !defined(SCENE_HAS_DEFORMED)
#define SCENE_HAS_DEFORMED (skinnedNodesLength() != 0u)
#endif

inline bool rayOccluded(float3 origin, float3 direction, float limit) {
#ifdef SKINNED_SHADOWS
    return traceTree(origin, direction, limit, true, false).id != 0xffffffffu ||
        (SCENE_HAS_DEFORMED && traceTree(origin, direction, limit, true, true).id != 0xffffffffu);
#else
    return traceTree(origin, direction, limit, true, false).id != 0xffffffffu;
#endif
}

inline float rayShadowHitDist(float3 origin, float3 direction, float limit) {
    Hit h = traceTree(origin, direction, limit, false, false);
#ifdef SKINNED_SHADOWS
    if (SCENE_HAS_DEFORMED) {
        float bestLimit = h.id != 0xffffffffu ? h.distance : limit;
        Hit d = traceTree(origin, direction, bestLimit, false, true);
        if (d.id != 0xffffffffu) h = d;
    }
#endif
    return h.id != 0xffffffffu ? h.distance : -1.0;
}

#ifdef SCENE_RAY_CLOSEST
inline bool rayClosest(float3 origin, float3 direction, float limit, out SceneRayHit result) {
    Hit h = traceTree(origin, direction, limit, false, false);
    Triangle t;
#ifdef SKINNED_SHADOWS
    Hit deform;
    deform.distance = h.distance;
    deform.id = 0xffffffffu;
    deform.uv = float2(0.0);
    if (SCENE_HAS_DEFORMED) deform = traceTree(origin, direction, h.distance, false, true);
    if (deform.id != 0xffffffffu) {
        h = deform;
        t = skinnedTriangles[h.id];
    } else
#endif
    if (h.id != 0xffffffffu) {
        t = triangles[h.id];
    } else {
        result = (SceneRayHit)0;
        return false;
    }
    float3 b = float3(1.0 - h.uv.x - h.uv.y, h.uv);
    result.normal = triangleNormal(t, h.uv);
    result.distance = h.distance;
    result.uv = triangleUV(t, h.uv);
    result.material = rayDecodeTriangleMaterial(t);
    result.secondaryUv = unpackHalf2x16(t.material.y) * b.x
                       + unpackHalf2x16(t.material.z) * b.y
                       + unpackHalf2x16(t.material.w) * b.z;
    result.tint = rayDecodeTriangleTint(t);
    return true;
}
#endif
#endif
