#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "lighting/restir/restir_rtxdi.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] StructuredBuffer<DiReservoir> initialVerified;
[[vk::binding(5, 0)]] StructuredBuffer<uint> oldPixels;
[[vk::binding(6, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(7, 0)]] RWStructuredBuffer<DiReservoir> temporalOut;

groupshared float gsWeights[64];
groupshared uint gsCounts[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
) {
    uint2 xy = dispatchThreadID.xy;
    bool inBounds = all(xy < screenSize);
    DiReservoir current = rtxdiEmptyReservoir();

    if (inBounds) {
        uint i = indexAt(xy);
        uint seed = rtxdiHash(i ^ rtxdiHash(restirHistoryFrame().x + 54721u));
        Surface surface = surfaces[i];
        current = initialVerified[i];
        uint lightCount = restirCfg.options.y;

        // Pass 3 (NVIDIA RTXDI Temporal Resampling):
        // Combines this frame's visibility-verified initial reservoir (M = 1) with the
        // previous frame's pre-spatial temporal reservoir (M <= 20) using exact Balance MIS.
        if (surface.id != 0u && lightCount != 0u && restirCfg.options.x == 2u && restirCfg.viewport.w != 0u) {
            uint oldIndex = oldPixels[i];
            if (oldIndex != 0xffffffffu) {
                PreviousHistory hist = loadPrevious(oldIndex);
                DiReservoir prev = hist.reservoir;
                if (prev.M > 0.0) {
                    SurfaceMaterial mat = surfaceMaterials[i];
                    float3 camEye = restirCfg.cameraEye.xyz;

                    float targetPrevAtCurr = 0.0;
                    if (rtxdiIsValid(prev)) {
                        uint prevLight = rtxdiLightIndex(prev);
                        if (prevLight < lightCount && int(prevLight) != restirPrimarySunIndex()) {
                            RtxdiLightEval prevEval = rtxdiEvaluateSample(
                                surface, mat, prevLight, rtxdiSampleUv(prev), camEye, 0.012
                            );
                            targetPrevAtCurr = prevEval.targetPdf;
                        } else {
                            prev.weightSum = 0.0;
                            prev.targetPdf = 0.0;
                            prev.lightData = 0u;
                        }
                    }

                    float targetCurrAtPrev = current.targetPdf;
                    if (rtxdiIsValid(current) && dot(hist.normal, surfaceNormal(surface)) < 0.995) {
                        Surface prevSurf = surface;
                        prevSurf.normalOct = encodeSurfaceNormal(hist.normal);
                        RtxdiLightEval currAtPrev = rtxdiEvaluateSample(
                            prevSurf, mat, rtxdiLightIndex(current), rtxdiSampleUv(current), camEye, 0.012
                        );
                        targetCurrAtPrev = currAtPrev.targetPdf;
                    }

                    current = rtxdiCombineTemporal(
                        current,
                        prev,
                        targetPrevAtCurr,
                        targetCurrAtPrev,
                        20.0,
                        seed
                    );
                }
            }
        }
    }

    // NVIDIA RTXDI Workgroup Boiling Filter:
    // Suppresses extreme temporal reservoir weight spikes (e.g. > 12x the 8x8 tile mean)
    // before they propagate into spatial reuse or next-frame temporal history.
    float myWeight = (inBounds && rtxdiIsValid(current)) ? (current.weightSum * current.targetPdf) : 0.0;
    gsWeights[groupIndex] = myWeight;
    gsCounts[groupIndex] = myWeight > 0.0 ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (groupIndex < stride) {
            gsWeights[groupIndex] += gsWeights[groupIndex + stride];
            gsCounts[groupIndex] += gsCounts[groupIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (inBounds) {
        uint validCount = gsCounts[0];
        float avgWeight = validCount > 0u ? (gsWeights[0] / float(validCount)) : 0.0;
        if (validCount >= 8u && current.M > 1.5 && avgWeight > 1e-4 && myWeight > avgWeight * 12.0) {
            current = rtxdiEmptyReservoir();
        }
        temporalOut[indexAt(xy)] = current;
    }
}
