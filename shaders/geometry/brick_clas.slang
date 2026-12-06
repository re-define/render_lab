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
    uint headX = cutBuffer[0].x;
    if (index < headX) {
        uint2 job = cutBuffer[2u + index];
        if (job.x < p.count && choices[job.x] == CUT_TARGET) emitJob(job, 0u);
    }
#endif
}
