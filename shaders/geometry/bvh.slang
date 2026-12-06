#include "geometry/cluster_scene.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint2> nodes;
// Layout: [0..3] = uvec4 clusterHead, [4 + 2*i .. 5 + 2*i] = uvec2 clusters[i]
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> leaves;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> clusterArgs;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> counters;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> counts;
#ifndef LAST_LEVEL
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> childArgs;
#define STREAM_REQUEST_BINDING 9
#define PARAM_OFFSET 40
#else
#define STREAM_REQUEST_BINDING 8
#define PARAM_OFFSET 36
#endif
#include "common/stream_requests.slang"
#include "geometry/cluster_feedback.slang"

struct Params {
    [[vk::offset(PARAM_OFFSET)]] uint level;
    uint inputBase;
    uint outputBase;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint index = linearGroup(groupID) * NODES_PER_GROUP + groupThreadID.x / NODE_FANOUT;
    uint lane = groupThreadID.x % NODE_FANOUT;
    uint count = counts[p.level];
    if (index >= count) return;
    uint2 job = nodes[p.inputBase + index];
    Instance obj = instances[job.x];
    Asset asset = assets[obj.routing.z];
    Node* tree = assetTree(asset);
    Node parent = tree[job.y];
    if (lane == 0u) {
        uint dummy;
        InterlockedAdd(counters[1], max(parent.children, 1u), dummy);
        if (index == 0u) InterlockedMax(counters[17], count, dummy);
    }
    // A one-group asset has a leaf at its root and uses just the first lane.
    if (lane >= max(parent.children, 1u)) return;
    uint child = parent.children == 0u ? job.y : parent.first + lane;
    Node node = tree[child];
    View view = cameraBuf[0];
    if (clusterOutside(asset, obj, node.geometry, view)
        || clusterRefinement(asset, node.error, node.projection, obj, view) <= 0.0) return;

#ifndef LAST_LEVEL
    if (node.children != 0u) {
        uint slot;
        InterlockedAdd(counts[p.level + 1u], 1u, slot);
        nodes[p.outputBase + slot] = uint2(job.x, child);
        PUBLISH_WORK(childArgs, 0u, slot, 1u, NODES_PER_GROUP);
        return;
    }
#endif
    Group group = assetGroups(asset)[node.group];
    requestClusterGroup(asset, obj, group, view);
    if ((group.level & GROUP_RESIDENT) == 0u) return;
    uint first;
    InterlockedAdd(leaves[0], group.clusterCount, first);
    for (uint i = 0u; i < group.clusterCount; ++i) {
        leaves[4u + 2u * (first + i)] = job.x;
        leaves[5u + 2u * (first + i)] = group.firstCluster + i;
    }
    PUBLISH_WORK(clusterArgs, 0u, first, group.clusterCount, 64u);
}
