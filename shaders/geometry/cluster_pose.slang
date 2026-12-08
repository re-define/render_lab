#pragma once
#include "geometry/cluster_scene.slang"
#include "geometry/plant_geometry.slang"

// Unified cluster transition & object-space BonePose evaluation shared by cluster.mesh,
// brick rasterizers, and Mega Geometry CLAS shaders.
inline uint2 clusterFade(Asset asset, Instance obj, Cluster cluster, View view) {
    float low = 0.0;
    float high = 1.0;
    if (foliageLod(obj)) {
        Group* groups = assetGroups(asset);
        Group owner = groups[cluster.meta.x];
        high = refinementWeight(owner.error, owner.sphere, obj, view);
        if (cluster.meta.y != NONE) {
            Group finer = groups[cluster.meta.y];
            if ((finer.level & GROUP_RESIDENT) != 0u) {
                low = refinementWeight(finer.error, finer.sphere, obj, view);
            }
        }
    }
    return uint2(packUnorm2x16(float2(low, high)), obj.routing.y);
}

// Unified object-space vertex evaluation for rigid, Tier 1 foliage wind bank, and Tier 2 actor skeletons.
inline float4 clusterPosition(Asset asset, Instance obj, Cluster cluster, uint i, StructuredBuffer<BonePose> windBank) {
    uint4 span = cluster.span;
    uint2 vPtr = clusterVertPtr(asset, cluster);
    uint v = (cluster.meta.z >> 8u) == 0u ? assetIndices(asset)[span.x + i] : (span.x + i);
    if ((obj.tex.w & WEIGHTED_VERTICES) != 0u) {
        WeightedVertex vertex = ((WeightedVertex*)packU64(vPtr))[v];
        float3 p = vertex.p.xyz;
        if ((obj.tex.w & SKELETAL_POSE) != 0u) {
            BonePose pose = (obj.tex.w & PLANT) != 0u
                ? blendBonePoseBuf(vertex, windBank, obj.routing.w)
                : blendBonePose(vertex, assetPose(asset), obj.routing.w);
            p = mulBonePoint(pose, p);
        }
        return float4(p, 1.0);
    }
    return float4(((float4*)packU64(vPtr))[2u * v].xyz, 1.0);
}

inline uint3 clusterIndices(Asset asset, Cluster cluster, bool voxel, uint t) {
    uint4 span = cluster.span;
    uint* idx = (uint*)packU64(clusterIdxPtr(asset, cluster));
    if (voxel) return voxelIndices(idx[span.z + t / 2u] - 8u * (cluster.meta.w >> 1u), t);
    return (uint3(idx[span.z + t]) >> uint3(0u, 8u, 16u)) & 255u;
}
