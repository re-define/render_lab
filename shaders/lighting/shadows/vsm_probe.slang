#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint> shadowPages;
[[vk::binding(2, 0)]] StructuredBuffer<uint> shadowDepths;
[[vk::binding(3, 0)]] StructuredBuffer<float4> receivers;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> samples;

#include "lighting/shadows/vsm_sample.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint i = dispatchThreadID.x;
    bool parent, covered;
    bool inside;
    float v = receivers[i].w != 0.0
        ? sampleShadow(receivers[i].xyz, parent, covered)
        : sampleContinuousShadow(receivers[i].xyz, parent, inside, covered);
    samples[i] = uint(round(v * 100.0)) | ((covered ? 1u : 0u) << 8u) | ((parent ? 1u : 0u) << 9u);
}
