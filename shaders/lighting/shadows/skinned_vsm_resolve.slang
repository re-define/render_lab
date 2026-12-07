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

#include "lighting/shadows/vsm_sample.slang"

struct Receiver {
    [[vk::offset(24)]] float2 heightRange;
};
[[vk::push_constant]] Receiver receiver;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint width, height;
    visibilityImage.GetDimensions(width, height);
    uint2 size = uint2(width, height);
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= size)) return;
    uint index = xy.y * size.x + xy.x;
    float outVis = 1.0;
    if (visibilityAt(xy).x != 0u) {
        float z = sceneDepth.Load(int3(int2(xy), 0));
        if (z > 0.0) {
            float2 uv = (float2(xy) + 0.5) / float2(size);
            float3 w = worldPoint(uv, z);
            if (w.y >= receiver.heightRange.x && w.y <= receiver.heightRange.y) {
                ShadowFrameData light = shadowFrameBuf[0];
                // Row 2 of worldToSun (light Z axis); in GLSL M[col][row] was (M[0][2], M[1][2], M[2][2]).
                float3 sunDir = light.worldToSun[2].xyz;
                float3 sampleW = w + sunDir * 0.025;
                float2 coarseP = mul(light.worldToSun, float4(sampleW, 1.0)).xy / pageWidth(VSM_LEVELS - 1u)
                    - float2(light.levels[VSM_LEVELS - 1u].xy);
                if (all(coarseP >= float2(0.0)) && all(coarseP < float2(float(light.limits.x)))) {
                    bool parent, covered;
                    float v = sampleShadow(sampleW, parent, covered);
                    if (covered && v < 0.999) {
                        outVis = clamp((v - 0.57) / 0.43, 0.0, 1.0);
#ifndef MASK_OUTPUT
                        float3 color = loadSceneColor(index);
                        float factor = lerp(0.46, 1.0, outVis);
                        storeSceneColor(index, color * factor);
#endif
                    }
                }
            }
        }
    }
#ifdef MASK_OUTPUT
    shadowMask[index] = outVis;
#endif
}
