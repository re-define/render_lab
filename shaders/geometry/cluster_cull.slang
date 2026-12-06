#include "geometry/cluster_scene.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
// Layout: [0..1] = uvec4 head, [2 + i] = uvec2 jobs[i]
[[vk::binding(3, 0)]] StructuredBuffer<uint2> candidatesBuf;
// Layout: [0..3] = uvec4 selectedHead, [4 + 2*i .. 5 + 2*i] = uvec2 selected[i]
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> selectedBuf;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> dispatchArgs;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> counters;
#define STREAM_REQUEST_BINDING 7
#include "common/stream_requests.slang"
#include "geometry/cluster_feedback.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint index = workIndex(groupID, groupThreadID);
    uint headX = candidatesBuf[0].x;
    if (index >= headX) return;
    if (index == 0u) counters[2] = headX;
    uint2 job = candidatesBuf[2u + index];
    Instance obj = instances[job.x];
    Asset asset = assets[obj.routing.z];
    Cluster cluster = assetClusters(asset)[job.y];
    View view = cameraBuf[0];
    if (clusterOutside(asset, obj, cluster.sphere, view)) return;
    float low = 0.0;
    Group* groups = assetGroups(asset);
    if (cluster.meta.y != NONE) {
        Group finer = groups[cluster.meta.y];
        requestClusterGroup(asset, obj, finer, view);
        if ((finer.level & GROUP_RESIDENT) != 0u) {
            low = clusterRefinement(asset, finer.error, finer.sphere, obj, view);
            if (low >= 1.0) return;
        }
    }
    if (foliageLod(obj)) {
        Group owner = groups[cluster.meta.x];
        float high = refinementWeight(owner.error, owner.sphere, obj, view);
        if (round(low * 65535.0) >= round(high * 65535.0)) return;
        if (low > 0.0 || high < 1.0) {
            uint dummy;
            InterlockedAdd(counters[20], 1u, dummy);
        }
    }
    uint slot;
    InterlockedAdd(selectedBuf[0], 1u, slot);
    selectedBuf[4u + 2u * slot] = job.x;
    selectedBuf[5u + 2u * slot] = job.y;
    PUBLISH_WORK(dispatchArgs, 0u, slot, 1u, 64u);
}
