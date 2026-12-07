#include "geometry/cluster_scene.slang"
#include "lighting/shadows/shadow_cut.slang"

[[vk::binding(2, 0)]] StructuredBuffer<uint2> cutBuffer;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint2> pageBuffer;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> args;
[[vk::binding(5, 0)]] StructuredBuffer<uint> choices;
[[vk::binding(6, 0)]] StructuredBuffer<RootCut> roots;
[[vk::binding(7, 0)]] StructuredBuffer<uint> rootIds;

struct Params {
    [[vk::offset(32)]] uint count;
};
[[vk::push_constant]] Params p;

#ifdef ROOT_CUT
static const uint ROOT_BIT = 0x80000000u;

void emitJob(uint2 job, uint flags) {
    Cluster c = assetClusters(assets[instances[job.x].routing.z])[job.y];
    bool voxel = (c.meta.w & VOXEL_CLUSTER) != 0u;
    uint n = voxel ? c.span.y : 1u;
    uint base = voxel ? c.span.z : job.y;
    uint slot;
    InterlockedAdd(pageBuffer[0].x, n, slot);
    // Admission accounted for every page of this cut, including voxel expansions.
    if (voxel) InterlockedAdd(pageBuffer[1].y, n);
    for (uint i = 0u; i < n; ++i) {
        pageBuffer[2u + slot + i] = uint2(job.x, (base + i) | flags);
    }
    PUBLISH_WORK(args, 0u, slot, n, 64u);
}
#else
groupshared uint sPagePrefix[64];
groupshared uint sVoxelPrefix[64];
groupshared uint sBaseSlot;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint index = workIndex(groupID, groupThreadID);
#ifdef ROOT_CUT
    if (index >= p.count) return;
    uint choice = choices[index];
    if (choice != CUT_NATIVE && choice != CUT_SOURCE) return;
    RootCut root = roots[instances[index].routing.z];
    uint2 range = choice == CUT_NATIVE ? root.nativeIds.xy : root.sourceIds.xy;
    for (uint j = 0u; j < range.y; ++j) {
        emitJob(uint2(index, rootIds[range.x + j]), ROOT_BIT);
    }
#else
    uint tid = groupThreadID.x;
    uint headX = cutBuffer[0].x;
    uint2 job = uint2(0u, 0u);
    uint n = 0u;
    uint base = 0u;
    bool voxel = false;
    if (index < headX) {
        job = cutBuffer[2u + index];
        if (job.x < p.count && choices[job.x] == CUT_TARGET) {
            Cluster c = assetClusters(assets[instances[job.x].routing.z])[job.y];
            voxel = (c.meta.w & VOXEL_CLUSTER) != 0u;
            n = voxel ? c.span.y : 1u;
            base = voxel ? c.span.z : job.y;
        }
    }
    sPagePrefix[tid] = n;
    sVoxelPrefix[tid] = voxel ? n : 0u;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint offset = 1u; offset < 64u; offset <<= 1u) {
        uint addP = tid >= offset ? sPagePrefix[tid - offset] : 0u;
        uint addV = tid >= offset ? sVoxelPrefix[tid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sPagePrefix[tid] += addP;
        sVoxelPrefix[tid] += addV;
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 63u) {
        uint totalPages = sPagePrefix[63];
        uint totalVoxels = sVoxelPrefix[63];
        if (totalPages > 0u) {
            InterlockedAdd(pageBuffer[0].x, totalPages, sBaseSlot);
            PUBLISH_WORK(args, 0u, sBaseSlot, totalPages, 64u);
        } else {
            sBaseSlot = 0u;
        }
        if (totalVoxels > 0u) {
            uint dummy;
            InterlockedAdd(pageBuffer[1].y, totalVoxels, dummy);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (n > 0u) {
        uint slot = sBaseSlot + sPagePrefix[tid] - n;
        for (uint i = 0u; i < n; ++i) {
            pageBuffer[2u + slot + i] = uint2(job.x, base + i);
        }
    }
#endif
}
