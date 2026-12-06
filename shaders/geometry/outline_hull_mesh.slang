#include "geometry/outline.slang"

struct Params {
    [[vk::offset(16)]] uint count;
    uint vertexOffset;
};
[[vk::push_constant]] Params p;

struct VertOut {
    float4 position : SV_Position;
};

struct PrimOut {
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_OUT;
    bool cull : SV_CullPrimitive;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID,
    out vertices VertOut verts[96],
    out indices uint3 tris[32],
    out primitives PrimOut prims[32]
) {
    uint first = 32u * groupIndex(groupID);
    uint n = min(p.count - min(first, p.count), 32u);
    SetMeshOutputCounts(3u * n, n);
    uint lane = groupThreadID.x;
    if (lane >= n) return;
    OutlineCamera cam = cameraBuf[0];
    float4x4 model = instanceModelBuf[0];
    float3x3 normalMat = transpose(inverse3x3(mat3FromMat4(model)));
    uint3 tri = faces[first + lane].xyz + uint3(p.vertexOffset, p.vertexOffset, p.vertexOffset);
    float3 a = position(tri.x);
    float3 b = position(tri.y);
    float3 c = position(tri.z);
    for (uint i = 0u; i < 3u; ++i) {
        float4 clip = mul(cam.vp, float4(position(tri[i]), 1.0));
        float3 normal = mul(normalMat, vertices[2u * tri[i] + 1u].xyz);
        if (dot(normal, normal) < 1e-10) normal = cross(b - a, c - a);
        float4 delta = mul(cam.vp, float4(normal, 0.0));
        float2 direction = unitOrZero((delta.xy * clip.w - clip.xy * delta.w) * cam.screen);
        verts[3u * lane + i].position = expandPixel(clip, direction);
    }
    tris[lane] = uint3(3u * lane, 3u * lane + 1u, 3u * lane + 2u);
    prims[lane].cull = front(a, b, c);
    prims[lane].id = uint2(0u, 1u);
}
