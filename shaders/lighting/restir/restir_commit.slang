#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 1
#define RESTIR_HISTORY 4
#define WRITE_HISTORY
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<DiReservoir> reservoirs;
[[vk::binding(3, 0)]] StructuredBuffer<Radiance> raw;
[[vk::binding(5, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(6, 0)]] Texture2D<float> depthImage;
#ifndef RESERVOIR_ONLY
[[vk::binding(7, 0)]] Texture2D<float4> accumDiffVar;
[[vk::binding(8, 0)]] Texture2D<float4> accumSpecAge;
[[vk::binding(9, 0)]] StructuredBuffer<float4> accumMoments;
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    if (i == 0u) {
        uint cur = restirHistoryFrame().x;
        storeHistoryFrameX(cur == 0xffffffffu ? 1u : cur + 1u);
    }
    if (restirCfg.viewport.w != 0u) {
        // Store the PRE-SPATIAL temporal reservoir (R_temp) into next frame's history so spatial
        // neighbor correlation never cascades across frames.
        DiReservoir r = restirCfg.options.x == 2u ? reservoirs[i] : rtxdiEmptyReservoir();
        // Only invalidate cached temporal history when Final Shading proved the pixel's OWN
        // canonical R_temp sample became dynamically occluded (`moments.w < -1.5`). When reset,
        // clear M = 0 as well so the next frame adopts a freshly visible light without 21x darkening!
        if (raw[i].moments.w < -1.5) {
            r = rtxdiEmptyReservoir();
        } else if (rtxdiIsValid(r)) {
            r.flags |= RTXDI_RESERVOIR_VIS_VERIFIED;
        }
        Surface s = surfaces[i];
#ifdef RESERVOIR_ONLY
        float3 diff = float3(0.0);
        float3 spec = float3(0.0);
        float4 mom = float4(0.0);
#else
        float3 diff = accumDiffVar.Load(int3(int2(xy), 0)).rgb;
        float3 spec = accumSpecAge.Load(int3(int2(xy), 0)).rgb;
        float4 mom = accumMoments[i];
#endif

        PreviousHistory prev;
        prev.normal = surfaceNormal(s);
        prev.tag = s.id == 0u ? 0u : motion[i].currentTag;
        prev.reservoir = r;
        prev.diffColor = float4(diff, luma(diff));
        prev.specColor = float4(spec, luma(spec));
        prev.moments = mom.xyz;
        prev.depth = depthImage.Load(int3(int2(xy), 0));
        storePrevious(i, prev);
    }
}
