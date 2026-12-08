#include "geometry/cluster_scene.slang"

struct CostEntry {
    uint x;
    uint y;
    uint z;
    uint w;
};

// Layout: [0..1] = uvec4 head, [2 + i] = uvec2 jobs[i]
[[vk::binding(2, 0)]] StructuredBuffer<uint2> desiredBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<CostEntry> costs;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> stats;

static const uint HASH_SIZE = 32u;
static const uint HASH_MASK = HASH_SIZE - 1u;
static const uint EMPTY_KEY = 0xffffffffu;

groupshared uint pages;
groupshared uint triangleClusters;
groupshared uint voxelClusters;
groupshared uint voxelPages;
groupshared uint vertices;
groupshared uint triangles;
groupshared uint activeInstances;
groupshared uint sSlotKey[HASH_SIZE];
groupshared uint sSlotP[HASH_SIZE];
groupshared uint sSlotV[HASH_SIZE];
groupshared uint sSlotT[HASH_SIZE];
groupshared uint sSlotOv[HASH_SIZE];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID, uint groupIndex : SV_GroupIndex) {
    if (groupIndex == 0u) {
        pages = 0u;
        triangleClusters = 0u;
        voxelClusters = 0u;
        voxelPages = 0u;
        vertices = 0u;
        triangles = 0u;
        activeInstances = 0u;
    }
    if (groupIndex < HASH_SIZE) {
        sSlotKey[groupIndex] = EMPTY_KEY;
        sSlotP[groupIndex] = 0u;
        sSlotV[groupIndex] = 0u;
        sSlotT[groupIndex] = 0u;
        sSlotOv[groupIndex] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint i = workIndex(groupID, groupThreadID);
    uint dummy;
    bool active = i < desiredBuf[0].x;
    uint2 job = uint2(0u, 0u);
    uint jobX = 0u;
    if (active) {
        job = desiredBuf[2u + i];
        jobX = job.x;
        // Light emitter shells (lamp globes, sconces, diffusers) must never self-shadow their own lights.
        if ((instances[jobX].tex.w & LIGHT_EMITTER) != 0u) active = false;
    }
    if (active) {
        Asset asset = assets[instances[jobX].routing.z];
        Cluster* clusters = assetClusters(asset);
        Cluster c = clusters[job.y];
        bool voxel = (c.meta.w & VOXEL_CLUSTER) != 0u;
        uint3 cost = uint3(1u, c.span.y, c.span.w);
        if (voxel) {
            cost = uint3(c.span.y, 0u, 0u);
            for (uint p = 0u; p < c.span.y; ++p) {
                cost.yz += clusters[c.span.z + p].span.yw;
            }
            InterlockedAdd(voxelClusters, 1u, dummy);
            InterlockedAdd(voxelPages, cost.x, dummy);
        } else {
            InterlockedAdd(triangleClusters, 1u, dummy);
        }
        InterlockedAdd(pages, cost.x, dummy);
        InterlockedAdd(vertices, cost.y, dummy);
        InterlockedAdd(triangles, cost.z, dummy);

        // Coalesce repeated instance IDs inside the 64-thread workgroup (even when interleaved).
        uint h = jobX & HASH_MASK;
        uint prevKey;
        InterlockedCompareExchange(sSlotKey[h], EMPTY_KEY, jobX, prevKey);
        if (prevKey == EMPTY_KEY || prevKey == jobX) {
            uint pv, pt;
            InterlockedAdd(sSlotP[h], cost.x, dummy);
            InterlockedAdd(sSlotV[h], cost.y, pv);
            InterlockedAdd(sSlotT[h], cost.z, pt);
            if (pv > 0xffffffffu - cost.y || pt > 0xffffffffu - cost.z) {
                InterlockedOr(sSlotOv[h], 1u, dummy);
            }
        } else {
            uint v, t, prevPages;
            InterlockedAdd(costs[jobX].y, cost.y, v);
            InterlockedAdd(costs[jobX].z, cost.z, t);
            if (v > 0xffffffffu - cost.y || t > 0xffffffffu - cost.z) {
                InterlockedOr(costs[jobX].w, 1u, dummy);
            }
            InterlockedAdd(costs[jobX].x, cost.x, prevPages);
            if (prevPages == 0u) InterlockedAdd(activeInstances, 1u, dummy);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupIndex < HASH_SIZE) {
        uint jobX = sSlotKey[groupIndex];
        if (jobX != EMPTY_KEY) {
            uint sumP = sSlotP[groupIndex];
            uint sumV = sSlotV[groupIndex];
            uint sumT = sSlotT[groupIndex];
            uint ov = sSlotOv[groupIndex];
            uint v, t, prevPages;
            InterlockedAdd(costs[jobX].y, sumV, v);
            InterlockedAdd(costs[jobX].z, sumT, t);
            if (ov != 0u || v > 0xffffffffu - sumV || t > 0xffffffffu - sumT) {
                InterlockedOr(costs[jobX].w, 1u, dummy);
            }
            InterlockedAdd(costs[jobX].x, sumP, prevPages);
            if (prevPages == 0u) InterlockedAdd(activeInstances, 1u, dummy);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupIndex == 0u) {
        InterlockedAdd(stats[10], pages, dummy);
        InterlockedAdd(stats[15], triangleClusters, dummy);
        InterlockedAdd(stats[16], voxelClusters, dummy);
        InterlockedAdd(stats[17], voxelPages, dummy);
        InterlockedAdd(stats[21], activeInstances, dummy);
        uint costLen, costStride;
        costs.GetDimensions(costLen, costStride);
        uint total = costLen - 2u;
        uint pp, vv, tt;
        InterlockedAdd(costs[total].x, pages, pp);
        InterlockedAdd(costs[total].y, vertices, vv);
        InterlockedAdd(costs[total].z, triangles, tt);
        if (pp > 0xffffffffu - pages || vv > 0xffffffffu - vertices || tt > 0xffffffffu - triangles) {
            InterlockedOr(costs[total].w, 1u, dummy);
        }
    }
}
