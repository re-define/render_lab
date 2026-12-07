#include "common/math.slang"

#ifdef INPUT_IMAGE
[[vk::binding(0, 0)]] Texture2D<float4> lighting;
#else
[[vk::binding(0, 0)]] StructuredBuffer<float4> lighting;
#endif
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> pixels;

struct Params {
    [[vk::offset(8)]] uint2 extent;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pos = dispatchThreadID.xy;
    if (any(pos >= p.extent)) return;
    uint i = pos.y * p.extent.x + pos.x;
#ifdef INPUT_IMAGE
    float3 x = max(lighting.Load(int3(int2(pos), 0)).xyz, float3(0.0));
#else
    float3 x = max(lighting[i].xyz, float3(0.0));
#endif
    float3 tone = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), float3(0.0), float3(1.0));
    float3 srgb = select(
        tone <= float3(0.0031308),
        12.92 * tone,
        1.055 * pow(tone, float3(1.0 / 2.4)) - 0.055
    );
    pixels[i] = packUnorm4x8(float4(srgb.bgr, 1.0));
}
