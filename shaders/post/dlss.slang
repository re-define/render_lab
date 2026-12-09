#include "common/math.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<float4> color;
[[vk::binding(1, 0)]] StructuredBuffer<MotionSample> samples;
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> packed;
[[vk::binding(3, 0)]] [[vk::image_format("rg16f")]] RWTexture2D<float2> vectors;
[[vk::binding(4, 0)]] [[vk::image_format("r8")]] RWTexture2D<float> biasMask;

struct Viewport {
    [[vk::offset(20)]] uint width;
    uint height;
};
[[vk::push_constant]] Viewport vp;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (xy.x >= vp.width || xy.y >= vp.height) return;
    uint i = xy.y * vp.width + xy.x;
    float3 rgb = clamp(max(color[i].rgb, float3(0.0)), float3(0.0), float3(65000.0));
    packed[xy] = float4(rgb, 1.0);
    MotionSample s = samples[i];
    bool valid = s.previousDepth >= 0.0;
    vectors[xy] = valid ? s.offset : float2(0.0);
    // Combine disoccluded/translucent/particle/SSR reactivity with NRD SIGMA + ReLAX
    // lighting-transition reactivity (encoded as `1.0 - color[i].a` by resolve.slang)
    // so NGX immediately drops stale shadow history at zero surface velocity.
    float lightReactive = saturate(1.0 - color[i].a);
    biasMask[xy] = valid ? max(motionReactiveWeight(s.flags), lightReactive) : 1.0;
}
