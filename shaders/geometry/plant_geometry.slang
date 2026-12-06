#pragma once
#include "common/math.slang"
#include "common/weighted_geometry.slang"

// Mirrors voxels::write_bricks. A brick and all its occupied cells share one pose.
struct PlantBrick {
    float4 originSize;
    uint2 occupancy;
    uint first;
    uint joint;
    uint bounds;
};

struct PlantCell {
    float2 uv;
    uint3 lobes;
    uint location;
};

inline PlantBrick loadBrick(uint* data, uint stream, uint index) {
    uint i = stream + 1u + 8u * index;
    PlantBrick b;
    b.originSize = asfloat(uint4(data[i], data[i + 1u], data[i + 2u], data[i + 3u]));
    b.occupancy = uint2(data[i + 4u], data[i + 5u]);
    b.first = data[i + 6u] & 65535u;
    b.joint = data[i + 7u];
    b.bounds = data[i + 6u] >> 16u;
    return b;
}

inline uint cellAddress(uint* data, uint stream, uint slot) {
    return stream + 1u + 8u * data[stream] + 6u * slot;
}

inline PlantCell loadCell(uint* data, uint stream, uint slot) {
    uint i = cellAddress(data, stream, slot);
    PlantCell c;
    c.uv = asfloat(uint2(data[i], data[i + 1u]));
    c.lobes = uint3(data[i + 2u], data[i + 3u], data[i + 4u]);
    c.location = data[i + 5u];
    return c;
}

inline uint3 brickGrid(uint location) {
    return (uint3(location) >> uint3(0u, 2u, 4u)) & 3u;
}

inline float4 cellBounds(PlantBrick brick, uint location) {
    float size = brick.originSize.w;
    return float4(brick.originSize.xyz + (float3(brickGrid(location)) + 0.5) * size, 0.5 * size);
}

// Combine the cell's two-sided normal lobes in the hemisphere of the hit face.
inline float3 cellNormal(PlantCell cell, uint face) {
    uint axis = face / 2u;
    float signFace = (face % 2u == 0u) ? -1.0 : 1.0;
    float3 sum = float3(0.0);
    for (uint i = 0u; i < 3u; ++i) {
        uint packed = cell.lobes[i];
        float3 n = unpackSnorm4x8(packed).xyz;
        sum += float(packed >> 24u) * (n[axis] * signFace < 0.0 ? -n : n);
    }
    if (dot(sum, sum) > 1e-6) return normalize(sum);
    float3 fallback = float3(0.0);
    fallback[axis] = signFace;
    return fallback;
}

inline float4x4 plantMatrix(WeightedVertex vertex, float4x4* palette, uint base) {
    float4x4 matrix = float4x4(0.0);
    for (uint i = 0u; i < 4u; ++i) {
        if (vertex.weights[i] != 0.0) {
            matrix = matrix + palette[base + vertex.joints[i]] * vertex.weights[i];
        }
    }
    return matrix;
}

inline float3 voxelCorner(float4 cell, uint corner) {
    return cell.xyz + (float3(uint3(corner, corner >> 1u, corner >> 2u) & 1u) * 2.0 - 1.0) * cell.w;
}

inline uint3 voxelIndices(uint faceWord, uint triangle) {
    static const uint4 faces[6] = {
        uint4(0u, 4u, 6u, 2u), uint4(1u, 3u, 7u, 5u),
        uint4(0u, 1u, 5u, 4u), uint4(2u, 6u, 7u, 3u),
        uint4(0u, 2u, 3u, 1u), uint4(4u, 5u, 7u, 6u)
    };
    uint4 corners = faces[faceWord & 7u];
    uint3 indices = (triangle & 1u) == 0u ? corners.xyz : corners.xzw;
    return indices + 8u * (faceWord >> 3u);
}
