#include "common/math.slang"
#include "lighting/accel/lighting_scene.slang"

[[vk::binding(0, 0)]] StructuredBuffer<float4> vertices;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> faces;
[[vk::binding(2, 0)]] RWStructuredBuffer<Triangle> triangles;
[[vk::binding(3, 0)]] StructuredBuffer<float> attributes;

struct GatherParams {
    [[vk::offset(16)]] float4x4 model;
    float4 color;
    uint first;
    uint count;
    uint materialSlot;
    uint vertexOffset;
    uint hasAttributes;
    uint tint;
};
[[vk::push_constant]] GatherParams p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID) {
    uint i = dispatchThreadID.x + groupID.y * 32768u * 64u;
    if (i >= p.count) return;
    Triangle t;
    float3x3 normals = transpose(inverse3x3(mat3FromMat4(p.model)));
    t.material = uint4(p.materialSlot == 0xffffffffu ? faces[i].w : p.materialSlot, 0u, 0u, 0u);
    for (uint j = 0u; j < 3u; ++j) {
        uint index = faces[i][j];
        uint v = p.vertexOffset + index;
        if (p.hasAttributes != 0u) {
            t.material[1u + j] = packHalf2x16(float2(attributes[6u * index], attributes[6u * index + 1u]));
        }
        t.point[j] = mul(p.model, float4(vertices[2u * v].xyz, 1.0));
        float3 n = mul(normals, vertices[2u * v + 1u].xyz);
        t.point[j].w = vertices[2u * v].w;
        t.normal[j] = float4(dot(n, n) > 1e-16 ? normalize(n) : float3(0.0), vertices[2u * v + 1u].w);
    }
    t.color = p.color;
    if (p.tint != 0xffffffffu) {
        t.material.x |= 0x80000000u;
        t.color.w = asfloat((p.tint & 0xffffffu) | (uint(round(clamp(p.color.w, 0.0, 1.0) * 255.0)) << 24u));
        t.color.rgb *= unpackUnorm4x8(p.tint).rgb;
    }
    triangles[p.first + i] = t;
}
