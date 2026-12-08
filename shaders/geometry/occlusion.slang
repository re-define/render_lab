#include "geometry/cluster_scene.slang"
#ifdef BRICKS
#include "geometry/brick_bins.slang"
#endif

// Layout: [0..1] = uvec4 header, [2 + i] = uvec2 candidates[i]
[[vk::binding(2, 0)]] StructuredBuffer<uint2> candidatesBuf;
[[vk::binding(3, 0)]] StructuredBuffer<float> z;
[[vk::binding(4, 0)]] StructuredBuffer<View> cameraBuf;
// Layout: [0..3] = uvec4 visibleHead, [4 + 2*i .. 5 + 2*i] = uvec2 visible[i]
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> visibleBuf;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> drawArgs;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> counters;
#ifndef POST
// Layout: [0..3] = uvec4 deferredHead, [4 + 2*i .. 5 + 2*i] = uvec2 deferred[i]
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> deferredBuf;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> postArgs;
#endif
#ifdef BRICKS
#ifdef POST
#define BRICK_BASE 8
#else
#define BRICK_BASE 10
#endif
// Layout: [0..3] = uvec4 brickHead, [4 + 4*i .. 7 + 4*i] = uvec4 brickJobs[i]
[[vk::binding(BRICK_BASE, 0)]] RWStructuredBuffer<uint> brickJobsBuf;
[[vk::binding(BRICK_BASE + 1, 0)]] RWStructuredBuffer<uint> brickArgs;
[[vk::binding(BRICK_BASE + 2, 0)]] RWStructuredBuffer<uint> bins;
#endif

#ifndef POST
#ifdef BRICKS
#define REBASE_OFFSET 52
#else
#define REBASE_OFFSET 40
#endif
struct Rebase {
    [[vk::offset(REBASE_OFFSET)]] float shiftX;
    float shiftY;
    float shiftZ;
};
[[vk::push_constant]] Rebase hizRebase;
#endif

inline bool hidden(float4 sphere, float4x4 model, View view) {
    if (z[view.screen.z + 16u] != 1.0) return false;
#ifndef POST
    model[0][3] += hizRebase.shiftX;
    model[1][3] += hizRebase.shiftY;
    model[2][3] += hizRebase.shiftZ;
#endif
    float4x4 clip;
    for (uint i = 0u; i < 16u; ++i) {
        clip[i % 4u][i / 4u] = z[view.screen.z + i];
    }
    clip = mul(clip, model);
    float2 lo = float2(1.0, 1.0);
    float2 hi = float2(-1.0, -1.0);
    float nearest = 0.0;
    for (uint i = 0u; i < 8u; ++i) {
        float3 corner = float3(
            (i & 1u) != 0u ? 1.0 : -1.0,
            (i & 2u) != 0u ? 1.0 : -1.0,
            (i & 4u) != 0u ? 1.0 : -1.0
        );
        float4 v = mul(clip, float4(sphere.xyz + sphere.w * corner, 1.0));
        if (v.w <= 0.00001 || v.z >= v.w) return false;
        float3 ndc = v.xyz / v.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = max(nearest, ndc.z);
    }
    if (any(lo < float2(-1.0, -1.0)) || any(hi > float2(1.0, 1.0)) || any(lo > hi)) return false;
    uint2 size = view.screen.xy;
    uint2 a = min(uint2(floor((lo * 0.5 + 0.5) * float2(size))), size - 1u);
    uint2 b = min(uint2(ceil((hi * 0.5 + 0.5) * float2(size))), size - 1u);
    uint offset = 0u;
    while (any((b - a) > uint2(1u, 1u))) {
        offset += size.x * size.y;
        size = (size + 1u) / 2u;
        a /= 2u;
        b /= 2u;
    }
    float farthest = 1.0;
    for (uint y = a.y; y <= b.y; ++y) {
        for (uint x = a.x; x <= b.x; ++x) {
            farthest = min(farthest, z[offset + y * size.x + x]);
        }
    }
    return nearest + 0.000002 < farthest;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint idx = workIndex(groupID, groupThreadID);
    if (idx >= candidatesBuf[0].x) return;
    uint2 pair = candidatesBuf[2u + idx];
    Instance obj = instances[pair.x];
    Asset asset = assets[obj.routing.z];
    Cluster c = assetClusters(asset)[pair.y];
    float4x4 model = obj.model;
    float4 bounds = c.sphere;
    if (isActorSkeleton(obj)) {
        model = float4x4(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        );
        bounds = clusterTightWorldSphere(asset, obj, c.sphere);
    }
    View view = cameraBuf[0];
    if (view.foliage.y != 0.0 && outsideFrustum(mul(view.vp, model), bounds)) return;
    uint dummy;
    if (hidden(bounds, model, view)) {
#ifndef POST
        uint slot;
        InterlockedAdd(deferredBuf[0], 1u, slot);
        deferredBuf[4u + 2u * slot] = pair.x;
        deferredBuf[5u + 2u * slot] = pair.y;
        PUBLISH_WORK(postArgs, 0u, slot, 1u, 64u);
        InterlockedAdd(counters[4], 1u, dummy);
#elif defined(BRICKS)
        if ((c.meta.w & VOXEL_CLUSTER) != 0u) InterlockedAdd(counters[27], 1u, dummy);
#endif
        return;
    }
#ifdef POST
    InterlockedAdd(counters[5], 1u, dummy);
#else
    InterlockedAdd(counters[3], 1u, dummy);
#endif
    InterlockedAdd(counters[6u + min(c.meta.z & 0xffu, 9u)], c.span.w, dummy);
    if ((obj.tex.w & PLANT) != 0u) {
        InterlockedAdd(counters[(c.meta.w & VOXEL_CLUSTER) != 0u ? 19u : 18u], 1u, dummy);
    }
#ifdef BRICKS
    if ((c.meta.w & VOXEL_CLUSTER) != 0u) {
        uint groups = ((c.meta.w >> 1u) + 7u) / 8u;
        InterlockedAdd(counters[26], c.meta.w >> 1u, dummy);
        // Clip W is forward camera distance in the perspective projection.
        float viewZ = mul(mul(view.vp, model), float4(bounds.xyz, 1.0)).w;
        uint bucket = voxelDepthBucket(viewZ);
        InterlockedAdd(bins[bucket], groups, dummy);
        uint slot;
#ifdef POST
        InterlockedAdd(brickJobsBuf[1], groups, slot);
        uint base = brickJobsBuf[0] + slot;
#else
        InterlockedAdd(brickJobsBuf[0], groups, slot);
        uint base = slot;
#endif
        for (uint i = 0u; i < groups; ++i) {
            uint dst = 4u * (1u + base + i);
            brickJobsBuf[dst] = pair.x;
            brickJobsBuf[dst + 1u] = pair.y;
            brickJobsBuf[dst + 2u] = (bucket << 16u) | (8u * i);
            brickJobsBuf[dst + 3u] = 0u;
        }
        // Page only to bound indirect mesh workgroup counts. A reservation
        // can straddle a page even though all its jobs belong to one cluster.
        uint job = slot;
        uint remaining = groups;
        while (remaining > 0u) {
            uint page = job / view.screen.w;
            uint local = job % view.screen.w;
            uint n = min(remaining, view.screen.w - local);
            PUBLISH_WORK(brickArgs, 4u * page, local, n, 1u);
            job += n;
            remaining -= n;
        }
        return;
    }
#endif
    uint slot;
    InterlockedAdd(visibleBuf[0], 1u, slot);
    visibleBuf[4u + 2u * slot] = pair.x;
    visibleBuf[5u + 2u * slot] = pair.y;
    uint page = slot / view.screen.w;
    uint local = slot % view.screen.w;
    if (local < ROW_GROUPS) InterlockedMax(drawArgs[4u * page], local + 1u, dummy);
    if (local >= ROW_GROUPS && local % ROW_GROUPS == 0u) {
        InterlockedMax(drawArgs[4u * page + 1u], local / ROW_GROUPS + 1u, dummy);
    }
}
