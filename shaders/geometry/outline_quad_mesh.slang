#include "geometry/outline.slang"

[[vk::binding(4, 0)]] StructuredBuffer<uint4> edges;
[[vk::binding(5, 0)]] StructuredBuffer<uint> faceIds;

struct Params {
    [[vk::offset(24)]] uint count;
    uint vertexOffset;
};
[[vk::push_constant]] Params p;

struct VertOut {
    float4 position : SV_Position;
};

struct PrimOut {
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_OUT;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID,
    out vertices VertOut verts[128],
    out indices uint3 tris[64],
    out primitives PrimOut prims[64]
) {
    uint first = 32u * groupIndex(groupID);
    uint n = min(p.count - min(first, p.count), 32u);
    SetMeshOutputCounts(4u * n, 2u * n);
    uint lane = groupThreadID.x;
    if (lane >= n) return;
    OutlineCamera cam = cameraBuf[0];
    uint4 edge = edges[first + lane];
    float4 a = mul(cam.vp, float4(position(p.vertexOffset + edge.x), 1.0));
    float4 b = mul(cam.vp, float4(position(p.vertexOffset + edge.y), 1.0));
    bool hasFront = false;
    bool hasBack = false;
    float3 inside = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < edge.w; ++i) {
        uint3 tri = faces[faceIds[edge.z + i]].xyz + uint3(p.vertexOffset, p.vertexOffset, p.vertexOffset);
        float3 v0 = position(tri.x);
        float3 v1 = position(tri.y);
        float3 v2 = position(tri.z);
        bool facing = front(v0, v1, v2);
        if (facing || i == 0u) inside = (v0 + v1 + v2) / 3.0;
        hasFront = hasFront || facing;
        hasBack = hasBack || !facing;
    }
    float4 c = mul(cam.vp, float4(inside, 1.0));
    float2 outward = float2(0.0, 0.0);
    if ((edge.w == 1u || (hasFront && hasBack)) && min(min(a.w, b.w), c.w) > 1e-6) {
        float2 ab = (b.xy / b.w - a.xy / a.w) * cam.screen;
        outward = unitOrZero(float2(-ab.y, ab.x));
        if (dot(outward, (c.xy / c.w - a.xy / a.w) * cam.screen) > 0.0) outward = -outward;
    }
    uint v = 4u * lane;
    uint t = 2u * lane;
    verts[v].position = expandPixel(a, float2(0.0, 0.0));
    verts[v + 1u].position = expandPixel(b, float2(0.0, 0.0));
    verts[v + 2u].position = expandPixel(a, outward);
    verts[v + 3u].position = expandPixel(b, outward);
    tris[t] = uint3(v, v + 1u, v + 2u);
    tris[t + 1u] = uint3(v + 2u, v + 1u, v + 3u);
    prims[t].id = uint2(0u, 1u);
    prims[t + 1u].id = uint2(0u, 1u);
}
