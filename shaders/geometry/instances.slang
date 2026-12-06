#include "geometry/cluster_scene.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint2> roots;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> dispatchArgs;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> counters;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> counts;

struct Params {
    [[vk::offset(28)]] uint count;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint id = workIndex(groupID, groupThreadID);
    if (id >= p.count) return;
    Instance obj = instances[id];
    if (obj.routing.z == NONE) return;
    Asset asset = assets[obj.routing.z];
    float4 bounds = assetTree(asset)[0].geometry;
    if (clusterOutside(asset, obj, bounds, cameraBuf[0])) return;
    uint slot;
    InterlockedAdd(counts[0], 1u, slot);
    roots[slot] = uint2(id, 0u);
    uint dummy;
    InterlockedAdd(counters[0], 1u, dummy);
    PUBLISH_WORK(dispatchArgs, 0u, slot, 1u, NODES_PER_GROUP);
}
