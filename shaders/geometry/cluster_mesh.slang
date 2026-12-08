#include "geometry/cluster_scene.slang"
#include "geometry/plant_geometry.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
// Layout: [0..1] = uvec4 head, [2 + i] = uvec2 visible[i]
[[vk::binding(3, 0)]] StructuredBuffer<uint2> visibleBuf;
[[vk::binding(4, 0)]] StructuredBuffer<BonePose> windBank;

#include "geometry/cluster_pose.slang"

struct Params {
    [[vk::offset(20)]] uint base;
};
[[vk::push_constant]] Params p;

struct VertOut {
    float4 position : SV_Position;
};

struct PrimOut {
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_OUT;
    [[vk::location(1)]] nointerpolation uint2 transition : TRANSITION_OUT;
};

// Single unified cluster mesh shader handling rigid clusters, Tier 1 UE5 foliage wind skeletons,
// and Tier 2 articulated character skeletons with zero shader permutations.
[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID,
    out vertices VertOut verts[64],
    out indices uint3 tris[64],
    out primitives PrimOut prims[64]
) {
    uint slot = p.base + groupID.x + groupID.y * ROW_GROUPS;
    bool valid = slot < visibleBuf[0].x;
    uint2 pair = uint2(0u, 0u);
    uint4 span = uint4(0u, 0u, 0u, 0u);
    if (valid) {
        pair = visibleBuf[2u + slot];
        span = assetClusters(assets[instances[pair.x].routing.z])[pair.y].span;
    }
    SetMeshOutputCounts(span.y, span.w);
    if (!valid) return;
    View view = cameraBuf[0];
    Instance obj = instances[pair.x];
    Asset asset = assets[obj.routing.z];
    float4x4 clip = mul(view.vp, obj.model);
    Cluster cluster = assetClusters(asset)[pair.y];
    uint2 fade = cameraCoverage(obj, clusterFade(asset, obj, cluster, view));
    for (uint i = groupThreadID.x; i < span.y; i += 32u) {
        verts[i].position = mul(clip, clusterPosition(asset, obj, cluster, i, windBank));
    }
    for (uint t = groupThreadID.x; t < span.w; t += 32u) {
        tris[t] = clusterIndices(asset, cluster, false, t);
        prims[t].id = uint2(obj.routing.y + 1u, (pair.y << 6u) | t);
        prims[t].transition = fade;
    }
}
