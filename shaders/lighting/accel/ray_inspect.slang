#include "common/math.slang"
#include "lighting/accel/lighting_scene.slang"
#define LIGHTING_NODES 0
#define LIGHTING_TRIANGLES 1
#include "lighting/accel/lighting_rays.slang"

struct InspectCamera {
    float4x4 inverseVP;
    float4 eye;
};

[[vk::binding(2, 0)]] StructuredBuffer<InspectCamera> cameraBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> pixels;

struct InspectParams {
    [[vk::offset(16)]] uint w;
    uint h;
};
[[vk::push_constant]] InspectParams p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID) {
    uint i = dispatchThreadID.x + 32768u * 64u * groupID.y;
    if (i >= p.w * p.h) return;
    InspectCamera cam = cameraBuf[0];
    float2 uv = (float2(i % p.w, i / p.w) + 0.5) / float2(p.w, p.h) * 2.0 - 1.0;
    float4 farPoint = mul(cam.inverseVP, float4(uv, 0.01, 1.0));
    float3 dir = normalize(farPoint.xyz / farPoint.w - cam.eye.xyz);
    Hit hit = traceScene(cam.eye.xyz, dir, 90.0, false);
    float v = 0.02;
    if (hit.id != 0xffffffffu) {
        float3 pos = cam.eye.xyz + dir * hit.distance;
        float3 n = triangleNormal(triangles[hit.id], hit.uv);
        if (dot(n, dir) > 0.0) n = -n;
        float3 delta = float3(-3.6, 6.4, 3.5) - pos;
        v = traceScene(pos + n * 0.006, normalize(delta), length(delta) - 0.01, true).id != 0xffffffffu ? 0.13 : 0.85;
    }
    pixels[i] = packUnorm4x8(float4(float3(v), 1.0));
}
