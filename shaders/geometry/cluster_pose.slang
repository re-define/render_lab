#pragma once
#include "geometry/cluster_scene.slang"
#include "geometry/plant_geometry.slang"

// Callers declaring `StructuredBuffer<float4x4> jointPalette;` can use clusterPosition directly.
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

inline float4 clusterPosition(Asset asset, Instance obj, Cluster cluster, bool voxel, uint i, StructuredBuffer<float4x4> jointPalette) {
    uint4 span = cluster.span;
    bool deform = (obj.tex.w & WIND_DEFORM) != 0u;
    uint2 vPtr = clusterVertPtr(asset, cluster);
    if (voxel) {
        uint* words = (uint*)packU64(vPtr);
        uint location = words[cellAddress(words, span.x, (cluster.meta.w >> 1u) + i / 8u) + 5u];
        PlantBrick brick = loadBrick(words, span.x, (location >> 6u) & 127u);
        float4 p = float4(voxelCorner(cellBounds(brick, location), i & 7u), 1.0);
        return deform ? mul(jointPalette[obj.routing.w + brick.joint], p) : p;
    }
    uint v = (cluster.meta.z >> 8u) == 0u ? assetIndices(asset)[span.x + i] : (span.x + i);
    if ((obj.tex.w & PLANT) != 0u) {
        WeightedVertex vertex = ((WeightedVertex*)packU64(vPtr))[v];
        float4 p = float4(vertex.p.xyz, 1.0);
        if (deform) {
            float4x4 pose = float4x4(0.0);
            for (uint k = 0u; k < 4u; ++k) {
                if (vertex.weights[k] != 0.0) {
                    pose = pose + jointPalette[obj.routing.w + vertex.joints[k]] * vertex.weights[k];
                }
            }
            p = mul(pose, p);
        }
        return p;
    }
    return float4(((float4*)packU64(vPtr))[2u * v].xyz, 1.0);
}

inline uint3 clusterIndices(Asset asset, Cluster cluster, bool voxel, uint t) {
    uint4 span = cluster.span;
    uint* idx = (uint*)packU64(clusterIdxPtr(asset, cluster));
    if (voxel) return voxelIndices(idx[span.z + t / 2u] - 8u * (cluster.meta.w >> 1u), t);
    return (uint3(idx[span.z + t]) >> uint3(0u, 8u, 16u)) & 255u;
}
