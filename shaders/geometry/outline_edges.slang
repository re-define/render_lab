#include "common/math.slang"

struct OutlineView {
    float4x4 model;
    float4 eye;
};

[[vk::binding(0, 0)]] StructuredBuffer<float4> vertices;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> records;
[[vk::binding(2, 0)]] StructuredBuffer<OutlineView> viewBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint4> faces;

struct Params {
    [[vk::offset(16)]] uint count;
    uint vertexOffset;
};
[[vk::push_constant]] Params p;

inline float3 position(uint i) {
    return mul(viewBuf[0].model, float4(vertices[2u * (p.vertexOffset + i)].xyz, 1.0)).xyz;
}

inline float3 faceNormal(uint3 tri, out bool facing) {
    float3 a = position(tri.x);
    float3 b = position(tri.y);
    float3 c = position(tri.z);
    float3 n = cross(b - a, c - a);
    float square = dot(n, n);
    facing = dot(n, viewBuf[0].eye.xyz - a) >= 0.0;
    return square > 0.0 ? n * rsqrt(square) : float3(0.0, 0.0, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint i = (groupID.x + 32768u * groupID.y) * 64u + groupThreadID.x;
    if (i >= p.count) return;
    uint4 face = records[2u * i];
    uint4 neighbors = records[2u * i + 1u];
    if (neighbors.y > 0u) {
        bool a;
        float3 n = faceNormal(face.xyz, a);
        for (uint j = 0u; j < neighbors.y; ++j) {
            uint4 neighbor = records[neighbors.x + j];
            bool b;
            float3 m = faceNormal(neighbor.xyz, b);
            if (a != b || dot(n, m) <= 0.75) face.w |= neighbor.w;
        }
    }
    faces[i] = face;
}
