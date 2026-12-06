#pragma once
#include "common/math.slang"

struct DrawRecord {
    float4x4 clipFromVertex;
    float4 lo;
    float4 hi;
    uint4 info; // Stable surface ID (zero based), triangle count, vertex count, skinned flag.
};

[[vk::binding(0, 0)]] StructuredBuffer<DrawRecord> draws;
[[vk::binding(1, 0)]] StructuredBuffer<uint2> vertices;

inline float4* ordinaryVertices(uint slot) {
    return (float4*)packU64(vertices[slot]);
}
