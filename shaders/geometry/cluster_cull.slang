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

groupshared uint sKeepPrefix[64];
groupshared uint sTransPrefix[64];
groupshared uint sBaseSlot;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint tid = groupThreadID.x;
    uint index = workIndex(groupID, groupThreadID);
    uint headX = candidatesBuf[0].x;
    if (index == 0u && headX > 0u) counters[2] = headX;

    bool keep = false;
    bool inTransition = false;
    uint2 job = uint2(0u, 0u);

    if (index < headX) {
        job = candidatesBuf[2u + index];
        Instance obj = instances[job.x];
        Asset asset = assets[obj.routing.z];
        Cluster cluster = assetClusters(asset)[job.y];
        View view = cameraBuf[0];
        if (!clusterOutside(asset, obj, cluster.sphere, view)) {
            float low = 0.0;
            bool culled = false;
            Group* groups = assetGroups(asset);
            if (cluster.meta.y != NONE) {
                Group finer = groups[cluster.meta.y];
                requestClusterGroup(asset, obj, finer, view);
                if ((finer.level & GROUP_RESIDENT) != 0u) {
                    low = clusterRefinement(asset, finer.error, finer.sphere, obj, view);
                    if (low >= 1.0) culled = true;
                }
            }
            if (!culled && foliageLod(obj)) {
                Group owner = groups[cluster.meta.x];
                float high = refinementWeight(owner.error, owner.sphere, obj, view);
                if (round(low * 65535.0) >= round(high * 65535.0)) {
                    culled = true;
                } else if (low > 0.0 || high < 1.0) {
                    inTransition = true;
                }
            }
            keep = !culled;
        }
    }

    uint laneKeep = keep ? 1u : 0u;
    sKeepPrefix[tid] = laneKeep;
    sTransPrefix[tid] = inTransition ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint offset = 1u; offset < 64u; offset <<= 1u) {
        uint addK = tid >= offset ? sKeepPrefix[tid - offset] : 0u;
        uint addT = tid >= offset ? sTransPrefix[tid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sKeepPrefix[tid] += addK;
        sTransPrefix[tid] += addT;
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 63u) {
        uint totalKeep = sKeepPrefix[63];
        uint totalTrans = sTransPrefix[63];
        if (totalKeep > 0u) {
            InterlockedAdd(selectedBuf[0], totalKeep, sBaseSlot);
            PUBLISH_WORK(dispatchArgs, 0u, sBaseSlot, totalKeep, 64u);
        } else {
            sBaseSlot = 0u;
        }
        if (totalTrans > 0u) {
            uint dummy;
            InterlockedAdd(counters[20], totalTrans, dummy);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (keep) {
        uint slot = sBaseSlot + sKeepPrefix[tid] - 1u;
        selectedBuf[4u + 2u * slot] = job.x;
        selectedBuf[5u + 2u * slot] = job.y;
    }
}
