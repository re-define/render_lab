#pragma once
#include "geometry/cluster.slang"
#include "common/weighted_geometry.slang"

struct Bone {
    float4 pivotParent;
    float4 motion;
};

// Seven 64-bit device addresses per asset, in the order registered by ClusterScene.
struct Asset {
    uint2 tree;
    uint2 groups;
    uint2 clusters;
    uint2 vertices;
    uint2 indices;
    uint2 bones;
    uint2 pages;
};

[[vk::binding(0, 0)]] StructuredBuffer<Asset> assets;
[[vk::binding(1, 0)]] StructuredBuffer<Instance> instances;

inline Node* assetTree(Asset a) { return (Node*)packU64(a.tree); }
inline Group* assetGroups(Asset a) { return (Group*)packU64(a.groups); }
inline Cluster* assetClusters(Asset a) { return (Cluster*)packU64(a.clusters); }
inline float4* assetVertices(Asset a) { return (float4*)packU64(a.vertices); }
inline uint* assetIndices(Asset a) { return (uint*)packU64(a.indices); }
inline uint4 assetBoneCount(Asset a) { return *((uint4*)packU64(a.bones)); }
inline Bone* assetBones(Asset a) { return (Bone*)(packU64(a.bones) + 16ull); }
inline uint2* assetPages(Asset a) { return (uint2*)packU64(a.pages); }

inline uint2 clusterVertPtr(Asset asset, Cluster c) {
    uint pageSlot = c.meta.z >> 8u;
    return pageSlot == 0u ? asset.vertices : assetPages(asset)[pageSlot - 1u];
}

inline uint2 clusterIdxPtr(Asset asset, Cluster c) {
    uint pageSlot = c.meta.z >> 8u;
    return pageSlot == 0u ? asset.indices : assetPages(asset)[pageSlot - 1u];
}

inline float4 clusterWeightedPosition(Asset asset, Instance obj, Cluster c, uint local) {
    uint v = (c.meta.z >> 8u) == 0u ? assetIndices(asset)[c.span.x + local] : (c.span.x + local);
    WeightedVertex* verts = (WeightedVertex*)packU64(clusterVertPtr(asset, c));
    WeightedVertex vertex = verts[v];
    float4x4 transform = obj.model;
    if ((obj.tex.w & SKELETAL_POSE) != 0u) {
        transform = skeletalTransform(vertex, (float4x4*)packU64(asset.bones), obj.routing.w);
    }
    return mul(transform, float4(vertex.p.xyz, 1.0));
}

inline float4 actorSphere(Asset asset, Instance obj) {
    float4x4* pose = (float4x4*)packU64(asset.bones);
    return matCol(pose[obj.routing.w], 0);
}

// All groups of a posed actor use the same conservative distance. This keeps the
// parent/child LOD decision consistent when joints move away from the instance origin.
inline float clusterDistance(Asset asset, Instance obj, float4 bound, View view) {
    if ((obj.tex.w & SKELETAL_POSE) != 0u) {
        float4 world = actorSphere(asset, obj);
        return max(view.settings.y, length(world.xyz - view.eyeFocal.xyz) - world.w);
    }
    return max(view.settings.y, length(mul(obj.model, float4(bound.xyz, 1.0)).xyz - view.eyeFocal.xyz) - bound.w * obj.params.z);
}

inline float clusterRefinement(Asset asset, float error, float4 bound, Instance obj, View view) {
    if ((obj.tex.w & SKELETAL_POSE) == 0u) return refinementWeight(error, bound, obj, view);
    if (view.settings.x == 0.0 || error >= 3.4028234e38) return 1.0;
    float4x4* pose = (float4x4*)packU64(asset.bones);
    float scale = matCol(pose[obj.routing.w], 1).x;
    return float(error * scale * view.eyeFocal.w > view.settings.x * clusterDistance(asset, obj, bound, view));
}

inline bool clusterOutside(Asset asset, Instance obj, float4 bound, View view) {
    if ((obj.tex.w & SKELETAL_POSE) != 0u) {
        float4x4 ident = float4x4(
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1
        );
        return outsideCasterVolume(ident, actorSphere(asset, obj), view);
    }
    return outsideCasterVolume(obj.model, bound, view);
}

// Shared by palette generation and CLAS geometry-version selection.
inline float plantWindWeight(Instance obj, float4 bounds, View view) {
    float3 center = mul(obj.model, float4(bounds.xyz, 1.0)).xyz;
    float scale = obj.params.z;
    float distanceToSphere = max(view.settings.y, length(center - view.eyeFocal.xyz) - bounds.w * scale);
    float pixelsPerUnit = scale * view.eyeFocal.w / distanceToSphere;
    return view.settings.w * smoothstep(2.5, 7.5, bounds.w * pixelsPerUnit);
}

static const uint ROW_GROUPS = 32768u;
static const uint NODE_FANOUT = 8u;
static const uint NODES_PER_GROUP = 64u / NODE_FANOUT;

inline uint linearGroup(uint3 groupID) {
    return groupID.x + ROW_GROUPS * groupID.y;
}

inline uint workIndex(uint3 groupID, uint3 groupThreadID) {
    return linearGroup(groupID) * 64u + groupThreadID.x;
}

// Only the reservation containing the first item of a new workgroup publishes its extent.
// Argument buffers start at (0, 1, 1), so an empty list dispatches no work.
#define PUBLISH_WORK(argsBuf, baseOffset, first, count, width) { \
    uint _lastGroup = ((first) + (count) - 1u) / (width); \
    if (((first) % (width)) == 0u || _lastGroup != (first) / (width)) { \
        uint _dummy; \
        InterlockedMax((argsBuf)[(baseOffset)], min(_lastGroup + 1u, ROW_GROUPS), _dummy); \
        if (_lastGroup >= ROW_GROUPS) InterlockedMax((argsBuf)[(baseOffset) + 1u], _lastGroup / ROW_GROUPS + 1u, _dummy); \
    } \
}
