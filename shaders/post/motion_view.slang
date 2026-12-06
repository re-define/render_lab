#include "common/math.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<MotionSample> samples;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> pixels;

struct Viewport {
    [[vk::offset(8)]] uint2 extent;
};
[[vk::push_constant]] Viewport vp;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= vp.extent)) return;
    uint i = xy.y * vp.extent.x + xy.x;
    MotionSample s = samples[i];
    float3 rgb = s.previousDepth < 0.0
        ? float3(1.0, 0.05, 0.65)
        : float3(0.5 + s.offset / 32.0, min(length(s.offset) / 16.0, 1.0));
    pixels[i] = packUnorm4x8(float4(rgb.bgr, 1.0));
}
