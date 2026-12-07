#include "common/visibility_image.slang"

[[vk::binding(1, 0)]] Texture2D<float> sceneDepth;

#ifdef MASK_OUTPUT
[[vk::binding(2, 0)]] RWStructuredBuffer<float> shadowMask;
#else
#define SCENE_COLOR_BINDING 2
#include "common/effect_color.slang"
#endif

#define VSM_FRAME 3
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(4, 0)]] StructuredBuffer<uint> shadowPages;
[[vk::binding(5, 0)]] StructuredBuffer<uint> shadowDepths;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> stats;

#include "lighting/shadows/vsm_sample.slang"

groupshared uint shadowed;
groupshared uint missing;
groupshared uint fallback;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex) {
    if (groupIndex == 0u) {
        shadowed = 0u;
        missing = 0u;
        fallback = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint width, height;
    sceneDepth.GetDimensions(width, height);
    uint2 size = uint2(width, height);
    uint2 p = dispatchThreadID.xy;
    if (all(p < size)) {
        uint i = p.y * size.x + p.x;
        float outVis = 1.0;
        float z = sceneDepth.Load(int3(int2(p), 0));
        if (z > 0.0 && visibilityAt(p).x != 0u) {
            float3 w = worldPoint((float2(p) + 0.5) / float2(size), z);
            bool parent, inside, covered;
            float visibility = sampleContinuousShadow(w, parent, inside, covered);
            if (inside && !covered) InterlockedAdd(missing, 1u);
            if (covered && parent) InterlockedAdd(fallback, 1u);
            if (visibility < 0.999) {
                InterlockedAdd(shadowed, 1u);
                // Remap sampleContinuousShadow's [0.57, 1.0] post-shade range into [0.0, 1.0]
                // direct sun visibility when writing a pre-shade ShadowMask.
                outVis = clamp((visibility - 0.57) / 0.43, 0.0, 1.0);
#ifndef MASK_OUTPUT
                storeSceneColor(i, loadSceneColor(i) * visibility);
#endif
            }
        }
#ifdef MASK_OUTPUT
        shadowMask[i] = outVis;
#endif
    }

    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0u) {
        if (shadowed != 0u) InterlockedAdd(stats[26], shadowed);
        if (missing != 0u) InterlockedAdd(stats[27], missing);
        if (fallback != 0u) InterlockedAdd(stats[28], fallback);
    }
}
