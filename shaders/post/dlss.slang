#include "common/math.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<float4> color;
[[vk::binding(1, 0)]] StructuredBuffer<MotionSample> samples;
[[vk::binding(2, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> packed;
[[vk::binding(3, 0)]] [[vk::image_format("rg16f")]] RWTexture2D<float2> vectors;

struct Viewport {
    [[vk::offset(16)]] uint2 extent;
};
[[vk::push_constant]] Viewport vp;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= vp.extent)) return;
    uint i = xy.y * vp.extent.x + xy.x;
    float3 rgb = max(color[i].rgb, float3(0.0));
    packed[xy] = float4(rgb, 1.0);
    float2 velocity = samples[i].previousDepth >= 0.0 ? samples[i].offset : float2(0.0);
    vectors[xy] = velocity;
}
