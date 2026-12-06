#include "geometry/cluster_scene.slang"
#ifdef PLANTS
#include "geometry/plant_geometry.slang"
[[vk::binding(4, 0)]] StructuredBuffer<float4x4> jointPalette;
#include "geometry/cluster_pose.slang"
#define BASE_OFFSET 20
#else
#define BASE_OFFSET 16
#endif

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
// Layout: [0..1] = uvec4 head, [2 + i] = uvec2 visible[i]
[[vk::binding(3, 0)]] StructuredBuffer<uint2> visibleBuf;

struct Params {
    [[vk::offset(BASE_OFFSET)]] uint base;
};
[[vk::push_constant]] Params p;

struct VertOut {
    float4 position : SV_Position;
};

struct PrimOut {
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_OUT;
    [[vk::location(1)]] nointerpolation uint2 transition : TRANSITION_OUT;
};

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
#ifdef PLANTS
    uint2 fade = cameraCoverage(obj, clusterFade(asset, obj, cluster, view));
#else
    uint2 fade = cameraCoverage(obj, uint2(0xffff0000u, 0u));
    uint pageSlot = cluster.meta.z >> 8u;
    float4* vBuf = (float4*)packU64(clusterVertPtr(asset, cluster));
    uint* iBuf = (uint*)packU64(clusterIdxPtr(asset, cluster));
#endif
    for (uint i = groupThreadID.x; i < span.y; i += 32u) {
        if ((obj.tex.w & WEIGHTED_VERTICES) != 0u) {
            verts[i].position = mul(view.vp, clusterWeightedPosition(asset, obj, cluster, i));
            continue;
        }
#ifdef PLANTS
        verts[i].position = mul(clip, clusterPosition(asset, obj, cluster, false, i, jointPalette));
#else
        uint vi = pageSlot == 0u ? iBuf[span.x + i] : (span.x + i);
        verts[i].position = mul(clip, float4(vBuf[2u * vi].xyz, 1.0));
#endif
    }
    for (uint t = groupThreadID.x; t < span.w; t += 32u) {
#ifdef PLANTS
        tris[t] = clusterIndices(asset, cluster, false, t);
#else
        uint packed = iBuf[span.z + t];
        tris[t] = (uint3(packed, packed, packed) >> uint3(0u, 8u, 16u)) & 255u;
#endif
        prims[t].id = uint2(obj.routing.y + 1u, (pair.y << 6u) | t);
        prims[t].transition = fade;
    }
}
